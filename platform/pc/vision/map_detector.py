"""Automatic Tableturf map recognition AND zero-config unseen-map extraction.

Two-stage pipeline:
  Stage 1 (Fast known-map match, ~0.15 ms/map):
    Classifies each candidate map's 27x27 cell centers using an 8-class CIE Lab model
    (6 calibrated board classes + 2 Tableturf purple background tones: mid & dark vignette).
    A map scores high when its playable cells (~wall_mask) classify as board tiles and its
    immediate 1-2 cell outer border ring classifies as purple background.

  Stage 2 (Unseen-map online auto-extraction + auto-export, ~60-90 ms once per new map):
    When no known map scores >= min_score for N consecutive clean TURN_HAND frames,
    automatically segments the board foreground, detects exact horizontal/vertical gridline
    periodicity via a vectorized comb filter + outlier-trimmed linear fit, extracts the exact
    27x27 centered wall_mask, self-verifies the 8-class match score (>= 0.92), registers the
    new MapConfig into the live candidate pool, and auto-exports it to
    `configs/map_config_auto_<R>x<C>_<N>c_<hash6>.json` for instant 0.15 ms lookup next time.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from protocol import BOARD_MAX_SIZE
from vision.color_utils import bgr_to_lab, sample_points_mean_bgr
from vision.config import MapConfig

# Calibrated CIE Lab (OpenCV 0..255 scale) of the Splatoon 3 Tableturf purple background:
# mid-tone purple around the board + darker purple vignette near top-right/edges
DEFAULT_BG_LAB: Tuple[float, float, float] = (69.3, 155.2, 88.5)
DEFAULT_BG_DARK_LAB: Tuple[float, float, float] = (37.0, 139.0, 114.0)

# Safe 1080p viewport bounds for known-map scoring (clear of left hand UI & right deck UI)
_BOARD_VP_X_MIN = 740.0
_BOARD_VP_X_MAX = 1575.0
_BOARD_VP_Y_MIN = 6.0
_BOARD_VP_Y_MAX = 1074.0


@dataclass(frozen=True)
class MapMatchScore:
    """Single-frame match score for one candidate MapConfig."""

    map_name: str
    score: float
    playable_rate: float
    border_bg_rate: float
    config: MapConfig


@dataclass
class _PreparedMap:
    config: MapConfig
    grid_xs: np.ndarray        # (27, 27) float32
    grid_ys: np.ndarray        # (27, 27) float32
    play_mask: np.ndarray      # (27, 27) bool (playable cells inside board viewport)
    ring_mask: np.ndarray      # (27, 27) bool (1-2 cell outer static-wall border inside viewport)
    palette8_lab: np.ndarray   # (8, 3) float32 (6 board classes + 2 purple background tones)
    lab_weights: np.ndarray    # (3,) float32


def discover_map_configs(
    config_dir: str | Path,
    primary_config: Optional[MapConfig] = None,
    exclude_default: bool = True,
) -> List[MapConfig]:
    """Load all calibrated map_config_*.json files in config_dir.

    If primary_config is provided, it is always included (first) and deduplicated by map_name.
    `map_config_default.json` is excluded when at least one calibrated real map exists.
    """
    base_dir = Path(config_dir)
    loaded: List[MapConfig] = []
    seen_names: set[str] = set()

    if primary_config is not None:
        loaded.append(primary_config)
        seen_names.add(primary_config.map_name)

    if base_dir.is_dir():
        paths = sorted(base_dir.glob("map_config_*.json"))
        real_paths = [p for p in paths if p.name != "map_config_default.json"]
        candidate_paths = real_paths if (exclude_default and real_paths) else paths
        for p in candidate_paths:
            try:
                cfg = MapConfig.load(p)
            except Exception:
                continue
            if cfg.map_name not in seen_names:
                loaded.append(cfg)
                seen_names.add(cfg.map_name)

    return loaded


def _build_palette8(
    cfg: MapConfig,
    bg_lab: Tuple[float, float, float] = DEFAULT_BG_LAB,
    bg_dark_lab: Tuple[float, float, float] = DEFAULT_BG_DARK_LAB,
) -> np.ndarray:
    return np.vstack(
        [
            cfg.board_palette_array(),
            np.asarray(bg_lab, dtype=np.float32).reshape(1, 3),
            np.asarray(bg_dark_lab, dtype=np.float32).reshape(1, 3),
        ]
    ).astype(np.float32)


def _wall_mask_signature(crop_playable: np.ndarray) -> str:
    """Deterministic 6-hex-char SHA-1 signature of the cropped playable boolean grid."""
    packed = np.packbits(crop_playable.astype(np.uint8).ravel()).tobytes()
    header = f"{crop_playable.shape[0]}x{crop_playable.shape[1]}:".encode("ascii")
    return hashlib.sha1(header + packed).hexdigest()[:6]


def _fit_grid_axis(hp_prof: np.ndarray, start_coord: int) -> Optional[Tuple[float, float]]:
    """Estimate (gridline_intercept, cell_step) along one 1D high-pass gridline profile."""
    n = len(hp_prof)
    if n < 120:
        return None

    def _comb_search(steps: np.ndarray) -> Tuple[float, float, float]:
        best_val = -1e18
        best_step = 40.0
        best_phase = 0.0
        for st in steps:
            n_ph = max(1, int(round(float(st))))
            max_k = int(n / float(st)) + 1
            ks = (
                np.arange(max_k, dtype=np.float32)[None, :] * float(st)
                + np.arange(n_ph, dtype=np.float32)[:, None]
            )
            idx = np.rint(ks).astype(np.int32)
            valid = idx < n
            vals = np.sum(np.where(valid, hp_prof[np.where(valid, idx, 0)], 0.0), axis=1)
            j = int(np.argmax(vals))
            if float(vals[j]) > best_val:
                best_val = float(vals[j])
                best_step = float(st)
                best_phase = float(j)
        return best_val, best_step, best_phase

    # Coarse 0.5 px scan across all valid Tableturf cell sizes [28..62] px, then 0.1 px refinement
    _, st0, _ = _comb_search(np.arange(28.0, 62.1, 0.5))
    _, best_step, best_phase = _comb_search(
        np.arange(max(28.0, st0 - 1.0), min(62.0, st0 + 1.01), 0.1)
    )

    p0 = best_phase - best_step if best_phase > best_step * 0.5 else best_phase
    k_max = int(round((n - 1 - p0) / best_step))
    ks_fit: List[float] = []
    xs_fit: List[float] = []
    for k in range(0, k_max + 1):
        est = p0 + k * best_step
        lo = max(0, int(round(est - 5)))
        hi = min(n, int(round(est + 6)))
        if hi <= lo:
            continue
        seg = hp_prof[lo:hi]
        if float(seg.max()) < 4.0:
            continue
        idx = lo + int(np.argmax(seg))
        if 0 < idx < n - 1:
            y1v, y2v, y3v = float(hp_prof[idx - 1]), float(hp_prof[idx]), float(hp_prof[idx + 1])
            denom = y1v - 2.0 * y2v + y3v
            delta = float(np.clip(0.5 * (y1v - y3v) / denom, -0.5, 0.5)) if abs(denom) > 1e-6 else 0.0
        else:
            delta = 0.0
        ks_fit.append(float(k))
        xs_fit.append(float(start_coord + idx) + delta)

    if len(ks_fit) < 4:
        return None

    ka = np.asarray(ks_fit, dtype=np.float64)
    xa = np.asarray(xs_fit, dtype=np.float64)
    slope, intercept = np.polyfit(ka, xa, 1)
    inliers = np.abs(xa - (intercept + ka * slope)) <= 3.5
    if int(np.count_nonzero(inliers)) >= 4:
        slope, intercept = np.polyfit(ka[inliers], xa[inliers], 1)

    if not (28.0 <= slope <= 65.0):
        return None
    return float(intercept), float(slope)


def extract_unseen_map_config(
    frame_bgr: np.ndarray,
    template_config: MapConfig,
    bg_lab: Tuple[float, float, float] = DEFAULT_BG_LAB,
    bg_dark_lab: Tuple[float, float, float] = DEFAULT_BG_DARK_LAB,
    min_self_score: float = 0.92,
) -> Optional[MapConfig]:
    """Automatically extract a full calibrated MapConfig from an unseen 1080p Tableturf frame.

    Inherits all non-board UI/hand/turn/phase/palette calibration from `template_config` and
    solves for exact board `(origin_xy, cell_step_xy, center_row, center_col, wall_mask)`.
    Returns None if the frame does not contain a clean, high-confidence board.
    """
    h, w_img = frame_bgr.shape[:2]
    vx0 = max(0, int(_BOARD_VP_X_MIN))
    vx1 = min(w_img, int(_BOARD_VP_X_MAX))
    vy0 = max(0, int(_BOARD_VP_Y_MIN))
    vy1 = min(h, int(_BOARD_VP_Y_MAX))
    if vx1 - vx0 < 200 or vy1 - vy0 < 200:
        return None

    # 1. Fast half-res 8-class Lab foreground segmentation (board tiles vs 2 purple bg tones)
    roi_bgr = frame_bgr[vy0:vy1, vx0:vx1]
    roi_small = cv2.resize(
        roi_bgr, (roi_bgr.shape[1] // 2, roi_bgr.shape[0] // 2), interpolation=cv2.INTER_AREA
    )
    lab_small = cv2.cvtColor(roi_small, cv2.COLOR_BGR2LAB).astype(np.float32)

    pal8 = _build_palette8(template_config, bg_lab=bg_lab, bg_dark_lab=bg_dark_lab)
    weights = np.asarray(template_config.board.lab_weights, dtype=np.float32)
    diff = (lab_small[:, :, None, :] - pal8[None, None, :, :]) * weights[None, None, None, :]
    is_board_small = (np.argmin(np.sum(diff * diff, axis=-1), axis=-1) < 6).astype(np.uint8) * 255

    is_board_small = cv2.morphologyEx(is_board_small, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    is_board_small = cv2.morphologyEx(is_board_small, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))

    # Keep board islands intersecting the central board band (rejects Turn circle / score / deck)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(is_board_small, connectivity=8)
    keep = np.zeros_like(is_board_small)
    sm_w = roi_small.shape[1]
    for lbl in range(1, num_lbl):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        lx = int(stats[lbl, cv2.CC_STAT_LEFT])
        lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        if area >= 4000 and (lx + lw) > 40 and lx < (sm_w - 40):
            keep[labels == lbl] = 255

    mask_roi = cv2.resize(keep, (vx1 - vx0, vy1 - vy0), interpolation=cv2.INTER_NEAREST) > 0
    if int(np.count_nonzero(mask_roi)) < 20000:
        return None

    full_mask = np.zeros((h, w_img), dtype=bool)
    full_mask[vy0:vy1, vx0:vx1] = mask_roi
    ys, xs = np.where(full_mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    # 2. Build 1D high-pass gridline impulse profiles along X and Y
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = full_mask & (gray < 120.0)
    dark_ratio = float(np.count_nonzero(dark)) / max(1, int(np.count_nonzero(full_mask)))
    use_dark = dark_ratio >= 0.15
    gx = None if use_dark else np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = None if use_dark else np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    def _make_hp_profile(axis: int) -> np.ndarray:
        sub_mask = dark[y0 : y1 + 1, x0 : x1 + 1] if use_dark else full_mask[y0 : y1 + 1, x0 : x1 + 1]
        if axis == 0:
            sub_val = gray[y0 : y1 + 1, x0 : x1 + 1] if use_dark else gx[y0 : y1 + 1, x0 : x1 + 1]
            counts = sub_mask.sum(axis=0)
            sums = np.where(sub_mask, sub_val, 0.0).sum(axis=0)
        else:
            sub_val = gray[y0 : y1 + 1, x0 : x1 + 1] if use_dark else gy[y0 : y1 + 1, x0 : x1 + 1]
            counts = sub_mask.sum(axis=1)
            sums = np.where(sub_mask, sub_val, 0.0).sum(axis=1)
        valid = counts >= 25
        prof = np.full(len(counts), np.nan, dtype=np.float32)
        prof[valid] = (sums[valid] / counts[valid]).astype(np.float32)
        med = float(np.nanmedian(prof)) if np.any(valid) else 0.0
        prof = np.where(np.isnan(prof), med, prof)
        kernel = np.ones(11, dtype=np.float32) / 11.0
        smooth = np.convolve(np.pad(prof, 5, mode="edge"), kernel, mode="valid")
        return prof - smooth

    fit_x = _fit_grid_axis(_make_hp_profile(0), x0)
    fit_y = _fit_grid_axis(_make_hp_profile(1), y0)
    if fit_x is None or fit_y is None:
        return None
    bx0, sx = fit_x
    by0, sy = fit_y

    # Tableturf tiles are approximately square
    if abs(sx - sy) / max(sx, sy) > 0.08:
        return None

    # 3. Direct 8-class cell-center probing on extended grid (no morphological corner erosion)
    c_min = int(np.floor((x0 - bx0) / sx)) - 1
    c_max = int(np.ceil((x1 - bx0) / sx)) + 1
    r_min = int(np.floor((y0 - by0) / sy)) - 1
    r_max = int(np.ceil((y1 - by0) / sy)) + 1
    rs = np.arange(r_min, r_max + 1, dtype=np.float32)
    cs = np.arange(c_min, c_max + 1, dtype=np.float32)
    cc, rr = np.meshgrid(cs, rs, indexing="xy")
    px = bx0 + (cc + 0.5) * sx
    py = by0 + (rr + 0.5) * sy

    in_img = (px >= vx0) & (px <= vx1) & (py >= vy0) & (py <= vy1)
    cell_lab = bgr_to_lab(
        sample_points_mean_bgr(
            frame_bgr, np.clip(px, 2, w_img - 3), np.clip(py, 2, h - 3), radius=2
        )
    )
    d2 = np.sum(((cell_lab[:, :, None, :] - pal8[None, None, :, :]) * weights[None, None, None, :]) ** 2, axis=-1)
    is_tile = in_img & (np.argmin(d2, axis=-1) < 6)

    # Filter stray 1-5 cell flame projections sticking outside the board boundary
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(is_tile.astype(np.uint8), connectivity=4)
    clean_tile = np.zeros_like(is_tile)
    for lbl in range(1, n_cc):
        if int(cc_stats[lbl, cv2.CC_STAT_AREA]) >= 6:
            clean_tile[cc_lbl == lbl] = True

    if not np.any(clean_tile):
        return None
    tr, tc = np.where(clean_tile)
    lr0, lr1 = int(tr.min()), int(tr.max())
    lc0, lc1 = int(tc.min()), int(tc.max())
    nrows = lr1 - lr0 + 1
    ncols = lc1 - lc0 + 1
    playable_cnt = int(np.count_nonzero(clean_tile))

    if not (6 <= nrows <= BOARD_MAX_SIZE and 6 <= ncols <= BOARD_MAX_SIZE):
        return None
    if not (50 <= playable_cnt <= 600):
        return None

    bx = bx0 + (c_min + lc0) * sx
    by = by0 + (r_min + lr0) * sy
    # Balance slight vertical 3D perspective bow so row 0 top-edge probe stays cleanly inside row 0
    if by < y0 - 1.5 and abs((by + nrows * sy) - y1) < 8.0:
        by = 0.5 * (float(y0) + float(y1 - nrows * sy))

    pad_r = (BOARD_MAX_SIZE - nrows) // 2
    pad_c = (BOARD_MAX_SIZE - ncols) // 2
    ox = bx + (0.5 - pad_c) * sx
    oy = by + (0.5 - pad_r) * sy

    crop_playable = clean_tile[lr0 : lr1 + 1, lc0 : lc1 + 1]
    wall_mask = np.ones((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    wall_mask[pad_r : pad_r + nrows, pad_c : pad_c + ncols] = ~crop_playable

    sig6 = _wall_mask_signature(crop_playable)
    cfg = copy.deepcopy(template_config)
    cfg.map_name = f"auto_{nrows}x{ncols}_{playable_cnt}c_{sig6}"
    cfg.board.origin_xy = (round(ox, 2), round(oy, 2))
    cfg.board.cell_step_xy = (round(sx, 4), round(sy, 4))
    cfg.board.center_row = pad_r + nrows // 2
    cfg.board.center_col = pad_c + ncols // 2
    cfg.board.wall_mask = [[1 if wall_mask[r, c] else 0 for c in range(BOARD_MAX_SIZE)] for r in range(BOARD_MAX_SIZE)]

    # 4. Self-verification using the exact same 8-class MapAutoDetector scorer
    verifier = MapAutoDetector([cfg], bg_lab=bg_lab, bg_dark_lab=bg_dark_lab, enable_unseen_extraction=False)
    sc = verifier.score_all(frame_bgr)[0]
    if sc.score < min_self_score or sc.playable_rate < 0.95 or sc.border_bg_rate < 0.85:
        return None
    return cfg


class MapAutoDetector:
    """Identifies the active Tableturf map and optionally auto-extracts + exports unseen maps."""

    def __init__(
        self,
        candidates: Sequence[MapConfig],
        bg_lab: Tuple[float, float, float] = DEFAULT_BG_LAB,
        bg_dark_lab: Tuple[float, float, float] = DEFAULT_BG_DARK_LAB,
        min_score: float = 0.85,
        min_margin: float = 0.08,
        confirm_frames: int = 3,
        enable_unseen_extraction: bool = True,
        unknown_confirm_frames: int = 4,
        auto_export_dir: Optional[str | Path] = None,
    ) -> None:
        self.bg_lab = tuple(float(v) for v in bg_lab)
        self.bg_dark_lab = tuple(float(v) for v in bg_dark_lab)
        self.min_score = float(min_score)
        self.min_margin = float(min_margin)
        self.confirm_frames = max(1, int(confirm_frames))
        self.enable_unseen_extraction = bool(enable_unseen_extraction)
        self.unknown_confirm_frames = max(1, int(unknown_confirm_frames))
        self.auto_export_dir: Optional[Path] = Path(auto_export_dir) if auto_export_dir else None

        self._prepared: List[_PreparedMap] = [self._prepare(cfg) for cfg in candidates]
        self._pending_name: Optional[str] = None
        self._pending_count: int = 0
        self._unknown_count: int = 0
        self._extract_cooldown: int = 0
        self.last_scores: List[MapMatchScore] = []
        self.last_exported_path: Optional[Path] = None

    @property
    def candidates(self) -> List[MapConfig]:
        return [p.config for p in self._prepared]

    def add_candidate(self, cfg: MapConfig) -> None:
        if any(p.config.map_name == cfg.map_name for p in self._prepared):
            return
        self._prepared.append(self._prepare(cfg))

    def reset(self) -> None:
        self._pending_name = None
        self._pending_count = 0
        self._unknown_count = 0
        self._extract_cooldown = 0

    def _prepare(self, cfg: MapConfig) -> _PreparedMap:
        wall = cfg.wall_mask_array()
        ox, oy = cfg.board.origin_xy
        sx, sy = cfg.board.cell_step_xy
        rows = np.arange(BOARD_MAX_SIZE, dtype=np.float32)
        cols = np.arange(BOARD_MAX_SIZE, dtype=np.float32)
        cc, rr = np.meshgrid(cols, rows, indexing="xy")
        xs = ox + cc * sx
        ys = oy + rr * sy

        in_vp = (
            (xs >= _BOARD_VP_X_MIN)
            & (xs <= _BOARD_VP_X_MAX)
            & (ys >= _BOARD_VP_Y_MIN)
            & (ys <= _BOARD_VP_Y_MAX)
        )
        play_mask = (~wall) & in_vp
        dilated = cv2.dilate((~wall).astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
        ring_mask = wall & dilated & in_vp

        pal8 = _build_palette8(cfg, bg_lab=self.bg_lab, bg_dark_lab=self.bg_dark_lab)
        weights = np.asarray(cfg.board.lab_weights, dtype=np.float32)
        return _PreparedMap(
            config=cfg,
            grid_xs=xs,
            grid_ys=ys,
            play_mask=play_mask,
            ring_mask=ring_mask,
            palette8_lab=pal8,
            lab_weights=weights,
        )

    def _find_duplicate_candidate(self, cfg: MapConfig) -> Optional[MapConfig]:
        """Avoid exporting duplicate auto configs if an existing map has >= 98% identical wall_mask."""
        new_play = ~cfg.wall_mask_array()
        for pm in self._prepared:
            old_play = ~pm.config.wall_mask_array()
            union = int(np.count_nonzero(new_play | old_play))
            if union == 0:
                continue
            inter = int(np.count_nonzero(new_play & old_play))
            if (inter / union) >= 0.98:
                return pm.config
        return None

    def _try_extract_and_register(self, frame_bgr: np.ndarray) -> Optional[MapConfig]:
        if not self._prepared:
            return None
        template = self._prepared[0].config
        extracted = extract_unseen_map_config(
            frame_bgr, template, bg_lab=self.bg_lab, bg_dark_lab=self.bg_dark_lab
        )
        if extracted is None:
            return None

        dup = self._find_duplicate_candidate(extracted)
        if dup is not None:
            return dup

        self.add_candidate(extracted)
        if self.auto_export_dir is not None:
            self.auto_export_dir.mkdir(parents=True, exist_ok=True)
            out_path = self.auto_export_dir / f"map_config_{extracted.map_name}.json"
            extracted.save(out_path)
            self.last_exported_path = out_path
        return extracted

    def score_all(self, frame_bgr: np.ndarray) -> List[MapMatchScore]:
        """Score every candidate map against frame_bgr and return descending list."""
        results: List[MapMatchScore] = []
        for pm in self._prepared:
            means_bgr = sample_points_mean_bgr(frame_bgr, pm.grid_xs, pm.grid_ys, radius=2)
            lab = bgr_to_lab(means_bgr)
            diff = (lab[:, :, None, :] - pm.palette8_lab[None, None, :, :]) * pm.lab_weights[
                None, None, None, :
            ]
            cls8 = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)
            is_bg = cls8 >= 6

            play_rate = float(np.mean(~is_bg[pm.play_mask])) if np.any(pm.play_mask) else 0.0
            ring_rate = float(np.mean(is_bg[pm.ring_mask])) if np.any(pm.ring_mask) else 0.0
            score = 0.5 * play_rate + 0.5 * ring_rate
            results.append(
                MapMatchScore(
                    map_name=pm.config.map_name,
                    score=score,
                    playable_rate=play_rate,
                    border_bg_rate=ring_rate,
                    config=pm.config,
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        self.last_scores = results
        return results

    def detect_once(self, frame_bgr: np.ndarray) -> Optional[MapConfig]:
        """Single-frame best match; falls back to unseen-map extraction when enabled."""
        if not self._prepared:
            return None
        scores = self.score_all(frame_bgr)
        best = scores[0]
        second_score = scores[1].score if len(scores) >= 2 else 0.0
        if best.score >= self.min_score and (len(scores) == 1 or (best.score - second_score) >= self.min_margin):
            return best.config
        if self.enable_unseen_extraction:
            return self._try_extract_and_register(frame_bgr)
        return None

    def update(self, frame_bgr: np.ndarray, current_map_name: str) -> Optional[MapConfig]:
        """Score frame_bgr and return a new MapConfig once confirmed (known or auto-extracted)."""
        if not self._prepared:
            return None
        if self._extract_cooldown > 0:
            self._extract_cooldown -= 1

        scores = self.score_all(frame_bgr)
        best = scores[0]
        second_score = scores[1].score if len(scores) >= 2 else 0.0
        margin = best.score - second_score

        # Stage 1: High-confidence match against known maps
        if best.score >= self.min_score and (len(scores) == 1 or margin >= self.min_margin):
            self._unknown_count = 0
            if best.map_name == current_map_name:
                self._pending_name = None
                self._pending_count = 0
                return None

            if self._pending_name == best.map_name:
                self._pending_count += 1
            else:
                self._pending_name = best.map_name
                self._pending_count = 1

            if self._pending_count >= self.confirm_frames:
                self._pending_name = None
                self._pending_count = 0
                return best.config
            return None

        # Stage 2: No known map matches -> wait unknown_confirm_frames then auto-extract & export
        self._pending_name = None
        self._pending_count = 0
        if self.enable_unseen_extraction and best.score < self.min_score and self._extract_cooldown == 0:
            self._unknown_count += 1
            if self._unknown_count >= self.unknown_confirm_frames:
                self._unknown_count = 0
                extracted = self._try_extract_and_register(frame_bgr)
                if extracted is not None and extracted.map_name != current_map_name:
                    return extracted
                # Brief cooldown if extraction failed (e.g. obscured animation / late-game frame)
                self._extract_cooldown = 30
        return None
