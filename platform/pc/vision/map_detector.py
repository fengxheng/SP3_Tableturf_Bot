"""Automatic Tableturf map recognition across calibrated map_config_*.json files.

Classifies each candidate map's 27x27 cell centers using a 7-class CIE Lab model
(the 6 calibrated board cell classes + the Splatoon 3 Tableturf purple background).
A candidate map scores high when:
  1. Its playable cells (~wall_mask) classify as board tiles (not purple background), AND
  2. Its immediate 1-2 cell outer border ring (static walls adjacent to playable cells)
     classifies as purple background.

Requires only ~0.15 ms per candidate map in vectorized NumPy and uses 3-frame
confirmation debounce so map switches happen seamlessly on match start or mid-match
join without false triggers during animations or dimmed Special frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from protocol import BOARD_MAX_SIZE
from vision.color_utils import bgr_to_lab, sample_points_mean_bgr
from vision.config import MapConfig

# Calibrated CIE Lab (OpenCV 0..255 scale) of the Splatoon 3 Tableturf purple background
DEFAULT_BG_LAB: Tuple[float, float, float] = (69.3, 155.2, 88.5)

# Safe 1080p viewport bounds containing the board (clear of top HUD, left hand UI, right deck UI)
_BOARD_VP_X_MIN = 740.0
_BOARD_VP_X_MAX = 1550.0
_BOARD_VP_Y_MIN = 45.0
_BOARD_VP_Y_MAX = 1045.0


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
    palette7_lab: np.ndarray   # (7, 3) float32 (6 board classes + class 6 = purple background)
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


class MapAutoDetector:
    """Identifies the active Tableturf map from a 1080p BGR frame with N-frame debounce."""

    def __init__(
        self,
        candidates: Sequence[MapConfig],
        bg_lab: Tuple[float, float, float] = DEFAULT_BG_LAB,
        min_score: float = 0.85,
        min_margin: float = 0.08,
        confirm_frames: int = 3,
    ) -> None:
        self.bg_lab = np.asarray(bg_lab, dtype=np.float32).reshape(1, 3)
        self.min_score = float(min_score)
        self.min_margin = float(min_margin)
        self.confirm_frames = max(1, int(confirm_frames))

        self._prepared: List[_PreparedMap] = [self._prepare(cfg) for cfg in candidates]
        self._pending_name: Optional[str] = None
        self._pending_count: int = 0
        self.last_scores: List[MapMatchScore] = []

    @property
    def candidates(self) -> List[MapConfig]:
        return [p.config for p in self._prepared]

    def reset(self) -> None:
        self._pending_name = None
        self._pending_count = 0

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

        pal7 = np.vstack([cfg.board_palette_array(), self.bg_lab]).astype(np.float32)
        weights = np.asarray(cfg.board.lab_weights, dtype=np.float32)
        return _PreparedMap(
            config=cfg,
            grid_xs=xs,
            grid_ys=ys,
            play_mask=play_mask,
            ring_mask=ring_mask,
            palette7_lab=pal7,
            lab_weights=weights,
        )

    def score_all(self, frame_bgr: np.ndarray) -> List[MapMatchScore]:
        """Score every candidate map against frame_bgr and return descending list."""
        results: List[MapMatchScore] = []
        for pm in self._prepared:
            means_bgr = sample_points_mean_bgr(frame_bgr, pm.grid_xs, pm.grid_ys, radius=2)
            lab = bgr_to_lab(means_bgr)
            diff = (lab[:, :, None, :] - pm.palette7_lab[None, None, :, :]) * pm.lab_weights[
                None, None, None, :
            ]
            cls7 = np.argmin(np.sum(diff * diff, axis=-1), axis=-1)
            is_bg = cls7 == 6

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
        """Single-frame best match without multi-frame debounce (for static image inspection)."""
        if len(self._prepared) < 2:
            return None
        scores = self.score_all(frame_bgr)
        best, second = scores[0], scores[1]
        if best.score >= self.min_score and (best.score - second.score) >= self.min_margin:
            return best.config
        return None

    def update(self, frame_bgr: np.ndarray, current_map_name: str) -> Optional[MapConfig]:
        """Score frame_bgr and return a new MapConfig once confirmed for N consecutive frames."""
        if len(self._prepared) < 2:
            return None
        scores = self.score_all(frame_bgr)
        best, second = scores[0], scores[1]
        margin = best.score - second.score

        if best.score < self.min_score or margin < self.min_margin:
            self._pending_name = None
            self._pending_count = 0
            return None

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
