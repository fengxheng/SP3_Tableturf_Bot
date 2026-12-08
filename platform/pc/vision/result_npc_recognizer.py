"""Zero-dependency RESULT_SCORE top-left opponent nameplate recognizer.

Reads the horizontal pure-white opponent name rendered inside the top-left gray
score banner on RESULT_SCORE screens (1920x1080 ROI ``x=120..560, y=205..280``),
splits it into equal character slots, and matches against a pre-baked 32x32
CJK glyph bank (`platform/pc/configs/npc_char_glyphs.json`) with optional
stage-constrained candidate filtering via `StageCatalog`.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Ensure platform/pc is importable when executed directly as a script
_PC_DIR = Path(__file__).resolve().parent.parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from vision.stage_catalog import StageCatalog, get_default_stage_catalog

DEFAULT_NPC_GLYPHS_PATH: Path = _PC_DIR / "configs" / "npc_char_glyphs.json"
NAMEPLATE_ROI_1080: Tuple[int, int, int, int] = (215, 212, 540, 278)
GLYPH_SIZE: int = 32


def _ensure_1080(frame_bgr: np.ndarray) -> np.ndarray:
    fh, fw = frame_bgr.shape[:2]
    if fw == 1920 and fh == 1080:
        return frame_bgr
    return cv2.resize(frame_bgr, (1920, 1080), interpolation=cv2.INTER_LINEAR)


@dataclass(frozen=True)
class ResultNpcMatch:
    """Result of matching the RESULT_SCORE opponent nameplate."""

    npc_name: str = ""
    score: float = 0.0
    margin: float = 0.0
    stage_constrained: bool = False
    candidates_checked: int = 0


class ResultNpcRecognizer:
    """Per-character 32x32 template recognizer for RESULT_SCORE opponent names."""

    def __init__(
        self,
        glyphs: Dict[str, np.ndarray],
        catalog: Optional[StageCatalog] = None,
        *,
        glyph_size: int = GLYPH_SIZE,
    ) -> None:
        self.catalog = catalog if catalog is not None else get_default_stage_catalog()
        self._glyph_size = int(glyph_size)
        self._glyphs: Dict[str, np.ndarray] = {
            ch: np.asarray(arr, dtype=np.uint8) for ch, arr in glyphs.items()
        }
        self._glyphs_blur: Dict[str, np.ndarray] = {
            ch: cv2.GaussianBlur(arr.astype(np.float32), (3, 3), 0.9)
            for ch, arr in self._glyphs.items()
        }

    @property
    def glyphs(self) -> Dict[str, np.ndarray]:
        return self._glyphs

    @classmethod
    def load(
        cls,
        glyphs_path: str | Path = DEFAULT_NPC_GLYPHS_PATH,
        catalog: Optional[StageCatalog] = None,
    ) -> "ResultNpcRecognizer":
        """Load pre-baked character glyphs from JSON; returns empty recognizer if missing."""
        p = Path(glyphs_path)
        if not p.is_file():
            return cls(glyphs={}, catalog=catalog)
        raw = json.loads(p.read_text(encoding="utf-8"))
        size = int(raw.get("glyph_size", GLYPH_SIZE))
        glyphs: Dict[str, np.ndarray] = {}
        for ch, b64 in raw.get("chars", {}).items():
            blob = zlib.decompress(base64.b64decode(b64))
            arr = np.frombuffer(blob, dtype=np.uint8).reshape(size, size).copy()
            glyphs[str(ch)] = arr
        return cls(glyphs=glyphs, catalog=catalog, glyph_size=size)

    def extract_banner_gray(
        self,
        frame_bgr: Optional[np.ndarray],
        box_1080: Tuple[int, int, int, int],
        *,
        rot_deg: float = 0.0,
        shear_x: float = 0.0,
        peel_confetti: bool = True,
        drop_edge_touching: bool = False,
        center_cluster: bool = False,
        expected_center_x_1080: Optional[float] = None,
        max_cluster_gap: int = 10,
        min_h: int = 20,
        max_h: int = 62,
        min_w: int = 20,
        max_w: int = 380,
    ) -> Optional[np.ndarray]:
        """Extract a confetti-resistant continuous neutral-luminance nameplate crop."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        f1080 = _ensure_1080(frame_bgr)
        x1, y1, x2, y2 = box_1080
        rx1, ry1 = max(0, int(x1)), max(0, int(y1))
        rx2, ry2 = min(1920, int(x2)), min(1080, int(y2))
        roi = f1080[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            return None

        if abs(rot_deg) > 0.1 or abs(shear_x) > 1e-3:
            rh, rw = roi.shape[:2]
            if abs(rot_deg) > 0.1:
                mat = cv2.getRotationMatrix2D((rw * 0.5, rh * 0.5), rot_deg, 1.0)
            else:
                mat = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
            if abs(shear_x) > 1e-3:
                smat = np.array(
                    [[1.0, float(shear_x), -float(shear_x) * (rh * 0.5)], [0.0, 1.0, 0.0]],
                    dtype=np.float32,
                )
                mat3 = np.vstack([mat.astype(np.float32), [0.0, 0.0, 1.0]])
                mat = (smat @ mat3).astype(np.float32)
            roi = cv2.warpAffine(roi, mat, (rw, rh), borderValue=(40, 40, 40))

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        sat_w = np.clip((50.0 - hsv[:, :, 1].astype(np.float32)) / 25.0, 0.0, 1.0)
        val_w = np.clip((hsv[:, :, 2].astype(np.float32) - 160.0) / 95.0, 0.0, 1.0)
        fmap = (sat_w * val_w * 255.0).astype(np.uint8)
        bmask = ((hsv[:, :, 1] < 42) & (hsv[:, :, 2] > 195)).astype(np.uint8) * 255

        num, labels, stats, _ = cv2.connectedComponentsWithStats(bmask, connectivity=8)
        mh, mw = bmask.shape
        comps: List[Tuple[int, int, int, int, int, int]] = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            left = int(stats[i, cv2.CC_STAT_LEFT])
            top = int(stats[i, cv2.CC_STAT_TOP])
            cw = int(stats[i, cv2.CC_STAT_WIDTH])
            ch = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < 12:
                continue
            if drop_edge_touching:
                if top <= 1 or (top + ch) >= mh - 1:
                    continue
            else:
                if top > mh - 10 or (top + ch) < 12:
                    continue
            comps.append((i, left, top, left + cw, top + ch, area))

        if not comps:
            return None

        if center_cluster and peel_confetti:
            comps.sort(key=lambda c: c[1])
            clusters: List[Dict[str, object]] = []
            for c in comps:
                if not clusters or c[1] - int(clusters[-1]["x1"]) > max_cluster_gap:  # type: ignore[arg-type]
                    clusters.append(
                        {
                            "items": [c],
                            "x0": c[1],
                            "x1": c[3],
                            "y0": c[2],
                            "y1": c[4],
                            "area": c[5],
                        }
                    )
                else:
                    cl = clusters[-1]
                    cl_items: List[Tuple[int, int, int, int, int, int]] = cl["items"]  # type: ignore[assignment]
                    cl_items.append(c)
                    cl["x1"] = max(int(cl["x1"]), c[3])  # type: ignore[arg-type]
                    cl["y0"] = min(int(cl["y0"]), c[2])  # type: ignore[arg-type]
                    cl["y1"] = max(int(cl["y1"]), c[4])  # type: ignore[arg-type]
                    cl["area"] = int(cl["area"]) + c[5]  # type: ignore[arg-type]

            valid_cl = [
                cl
                for cl in clusters
                if min_h <= (int(cl["y1"]) - int(cl["y0"])) <= max_h  # type: ignore[arg-type]
                and min_w <= (int(cl["x1"]) - int(cl["x0"])) <= max_w  # type: ignore[arg-type]
            ]
            if not valid_cl:
                return None

            local_cx = (
                (float(expected_center_x_1080) - float(rx1))
                if expected_center_x_1080 is not None
                else (mw * 0.5)
            )
            best_cl = max(
                valid_cl,
                key=lambda cl: float(cl["area"])  # type: ignore[arg-type]
                - 25.0 * abs(0.5 * (int(cl["x0"]) + int(cl["x1"])) - local_cx),  # type: ignore[arg-type]
            )
            items: List[Tuple[int, int, int, int, int, int]] = list(best_cl["items"])  # type: ignore[arg-type]
        else:
            items = list(comps)

        clean = np.zeros_like(bmask)
        for c in items:
            clean[labels == c[0]] = 255

        if center_cluster and peel_confetti:
            # Peel small edge confetti specks that landed just within max_cluster_gap of text edges
            for _ in range(3):
                ys_p, xs_p = np.where(clean > 0)
                if len(xs_p) == 0:
                    return None
                bx0_p, bx1_p = int(xs_p.min()), int(xs_p.max()) + 1
                changed = False
                for side in ("left", "right"):
                    edge = [
                        c
                        for c in items
                        if (c[1] == bx0_p if side == "left" else c[3] == bx1_p)
                    ]
                    if (
                        len(edge) == 1
                        and (edge[0][4] - edge[0][2]) < 22
                        and (edge[0][3] - edge[0][1]) < 22
                        and len(items) > 2
                    ):
                        others = [c for c in items if c[0] != edge[0][0]]
                        ox0 = min(c[1] for c in others)
                        ox1 = max(c[3] for c in others)
                        gap = (ox0 - edge[0][3]) if side == "left" else (edge[0][1] - ox1)
                        if gap >= 2:
                            items = others
                            clean[labels == edge[0][0]] = 0
                            changed = True
                if not changed:
                    break

        ys, xs = np.where(clean > 0)
        if len(xs) == 0:
            return None
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        h = by1 - by0
        w = bx1 - bx0
        if not (min_h <= h <= max_h and min_w <= w <= max_w):
            return None

        keep_halo = cv2.dilate(clean, np.ones((5, 5), np.uint8), iterations=1) > 0
        out = np.where(keep_halo, fmap, 0).astype(np.uint8)
        return out[by0:by1, bx0:bx1]

    def extract_nameplate_mask(self, frame_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Extract tight grayscale white-text crop from the RESULT_SCORE opponent banner."""
        return self.extract_banner_gray(
            frame_bgr,
            NAMEPLATE_ROI_1080,
            rot_deg=0.0,
            drop_edge_touching=False,
            center_cluster=True,
            expected_center_x_1080=377.5,
            max_cluster_gap=10,
            min_h=24,
            max_h=56,
            min_w=30,
            max_w=310,
        )

    def score_candidate(
        self,
        crop_mask: np.ndarray,
        name: str,
        *,
        char_pitch_ratio: float = 1.12,
        char_offset_ratio: float = -0.12,
    ) -> Tuple[float, List[float]]:
        """Score a cropped grayscale/binary nameplate against a candidate NPC name."""
        h, w = crop_mask.shape[:2]
        n = len(name)
        if n == 0 or h < 12 or w < 12:
            return -1.0, []

        ratio = w / float(h)
        expected = n * float(char_pitch_ratio) + float(char_offset_ratio)
        len_sim = 1.0 - abs(ratio - expected) / max(expected, ratio, 1.0)
        if len_sim < 0.72:
            return float(len_sim * 0.2), []

        step = w / float(n)
        c_scores: List[float] = []
        for idx, ch in enumerate(name):
            g_blur = self._glyphs_blur.get(ch)
            if g_blur is None:
                c_scores.append(0.0)
                continue
            cx1 = max(0, int(round(idx * step - 0.03 * step)))
            cx2 = min(w, int(round((idx + 1) * step + 0.03 * step)))
            sub = crop_mask[:, cx1:cx2]
            sy, sx = np.where(sub > 40)
            if len(sx) == 0:
                c_scores.append(0.0)
                continue
            ch_crop = sub[int(sy.min()) : int(sy.max()) + 1, int(sx.min()) : int(sx.max()) + 1]
            ch_rs = cv2.resize(
                ch_crop,
                (self._glyph_size, self._glyph_size),
                interpolation=cv2.INTER_AREA,
            )
            ch_blur = cv2.GaussianBlur(ch_rs.astype(np.float32), (3, 3), 0.9)
            corr = float(cv2.matchTemplate(ch_blur, g_blur, cv2.TM_CCOEFF_NORMED)[0, 0])
            if not np.isfinite(corr):
                corr = 0.0
            c_scores.append(corr)

        score = (
            0.55 * float(np.mean(c_scores))
            + 0.25 * float(np.min(c_scores))
            + 0.20 * float(len_sim)
        )
        return score, c_scores

    def _match_crop(
        self,
        crop: Optional[np.ndarray],
        stage_code: str = "",
        *,
        char_pitch_ratio: float,
        char_offset_ratio: float,
        min_score: float,
        min_margin: float,
        unconstrained_min_score: float,
        unconstrained_min_margin: float,
    ) -> ResultNpcMatch:
        if crop is None or not self._glyphs:
            return ResultNpcMatch()

        constrained = False
        candidates: List[str] = []
        if stage_code and stage_code.strip():
            candidates = self.catalog.stage_npc_names(stage_code)
            constrained = bool(candidates)
        if not candidates:
            candidates = self.catalog.all_npc_display_names()
            constrained = False
        if not candidates:
            return ResultNpcMatch()

        scored: List[Tuple[float, str]] = []
        for name in candidates:
            sc, _ = self.score_candidate(
                crop,
                name,
                char_pitch_ratio=char_pitch_ratio,
                char_offset_ratio=char_offset_ratio,
            )
            scored.append((sc, name))
        scored.sort(key=lambda item: item[0], reverse=True)

        best_score, best_name = scored[0]
        if len(scored) == 1:
            accepted = best_name if best_score >= (min_score - 0.03) else ""
            return ResultNpcMatch(
                npc_name=accepted,
                score=float(best_score),
                margin=float(best_score),
                stage_constrained=constrained,
                candidates_checked=1,
            )

        second_score = scored[1][0]
        margin = float(best_score - second_score)
        req_score = min_score if constrained else unconstrained_min_score
        req_margin = min_margin if constrained else unconstrained_min_margin
        accepted = best_name if (best_score >= req_score and margin >= req_margin) else ""
        return ResultNpcMatch(
            npc_name=accepted,
            score=float(best_score),
            margin=margin,
            stage_constrained=constrained,
            candidates_checked=len(scored),
        )

    def recognize(
        self,
        frame_bgr: Optional[np.ndarray],
        stage_code: str = "",
        *,
        min_score: float = 0.42,
        min_margin: float = 0.05,
        unconstrained_min_score: float = 0.45,
        unconstrained_min_margin: float = 0.05,
    ) -> ResultNpcMatch:
        """Recognize the opponent NPC name on RESULT_SCORE, optionally constrained by stage."""
        if not self._glyphs:
            return ResultNpcMatch()
        crop = self.extract_nameplate_mask(frame_bgr)
        return self._match_crop(
            crop,
            stage_code=stage_code,
            char_pitch_ratio=1.12,
            char_offset_ratio=-0.12,
            min_score=min_score,
            min_margin=min_margin,
            unconstrained_min_score=unconstrained_min_score,
            unconstrained_min_margin=unconstrained_min_margin,
        )

    def recognize_banner(
        self,
        frame_bgr: Optional[np.ndarray],
        box_1080: Tuple[int, int, int, int],
        *,
        rot_deg: float = 0.0,
        shear_x: float = 0.0,
        peel_confetti: bool = False,
        stage_code: str = "",
        char_pitch_ratio: float = 0.86,
        char_offset_ratio: float = 0.0,
        drop_edge_touching: bool = True,
        center_cluster: bool = True,
        min_score: float = 0.44,
        min_margin: float = 0.05,
        unconstrained_min_score: float = 0.46,
        unconstrained_min_margin: float = 0.06,
    ) -> ResultNpcMatch:
        """Recognize an NPC name banner from any 1080p ROI (e.g. Dojo NPC_LIST / NPC_LEVEL_SELECT)."""
        if not self._glyphs:
            return ResultNpcMatch()
        crop = self.extract_banner_gray(
            frame_bgr,
            box_1080,
            rot_deg=rot_deg,
            shear_x=shear_x,
            peel_confetti=peel_confetti,
            drop_edge_touching=drop_edge_touching,
            center_cluster=center_cluster,
            expected_center_x_1080=None,
            max_cluster_gap=10,
            min_h=18,
            max_h=56,
            min_w=24,
            max_w=300,
        )
        return self._match_crop(
            crop,
            stage_code=stage_code,
            char_pitch_ratio=char_pitch_ratio,
            char_offset_ratio=char_offset_ratio,
            min_score=min_score,
            min_margin=min_margin,
            unconstrained_min_score=unconstrained_min_score,
            unconstrained_min_margin=unconstrained_min_margin,
        )


class ResultNpcVoter:
    """Multi-frame weighted voter accumulating accepted RESULT_SCORE NPC detections."""

    def __init__(self) -> None:
        self._weights: Dict[str, float] = {}
        self._votes: Dict[str, int] = {}
        self._best_match_by_name: Dict[str, ResultNpcMatch] = {}
        self._observations: int = 0

    @property
    def observations_count(self) -> int:
        return self._observations

    def reset(self) -> None:
        self._weights.clear()
        self._votes.clear()
        self._best_match_by_name.clear()
        self._observations = 0

    def observe(self, match: ResultNpcMatch) -> str:
        """Record one frame's match and return the current consensus NPC name."""
        self._observations += 1
        name = match.npc_name.strip()
        if name:
            w = float(match.score) * max(0.05, float(match.margin))
            self._weights[name] = self._weights.get(name, 0.0) + w
            self._votes[name] = self._votes.get(name, 0) + 1
            prev = self._best_match_by_name.get(name)
            if prev is None or match.score > prev.score:
                self._best_match_by_name[name] = match
        return self.best_npc_name()

    def best_match(self) -> ResultNpcMatch:
        if not self._weights:
            return ResultNpcMatch()
        best_name = max(
            self._weights,
            key=lambda nm: (
                self._weights[nm],
                self._votes.get(nm, 0),
                self._best_match_by_name[nm].score,
            ),
        )
        return self._best_match_by_name[best_name]

    def best_npc_name(self) -> str:
        return self.best_match().npc_name


def render_windows_cjk_glyph(
    ch: str,
    *,
    size: int = GLYPH_SIZE,
    font_name: str = "Microsoft YaHei",
) -> np.ndarray:
    """Render a bold white CJK character mask using Windows GDI32 for offline glyph baking."""
    import ctypes

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise RuntimeError("render_windows_cjk_glyph requires Windows GDI32")

    gdi32 = windll.gdi32
    user32 = windll.user32

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", ctypes.c_uint32),
            ("biWidth", ctypes.c_int32),
            ("biHeight", ctypes.c_int32),
            ("biPlanes", ctypes.c_uint16),
            ("biBitCount", ctypes.c_uint16),
            ("biCompression", ctypes.c_uint32),
            ("biSizeImage", ctypes.c_uint32),
            ("biXPelsPerMeter", ctypes.c_int32),
            ("biYPelsPerMeter", ctypes.c_int32),
            ("biClrUsed", ctypes.c_uint32),
            ("biClrImportant", ctypes.c_uint32),
        ]

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.c_long),
            ("top", ctypes.c_long),
            ("right", ctypes.c_long),
            ("bottom", ctypes.c_long),
        ]

    w = h = 96
    hdc = user32.GetDC(0)
    memdc = gdi32.CreateCompatibleDC(hdc)
    bmi = BITMAPINFOHEADER()
    bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.biWidth = w
    bmi.biHeight = -h
    bmi.biPlanes = 1
    bmi.biBitCount = 32
    bits = ctypes.c_void_p()
    hbmp = gdi32.CreateDIBSection(memdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
    old_bmp = gdi32.SelectObject(memdc, hbmp)
    hfont = gdi32.CreateFontW(-56, 0, 0, 0, 900, 0, 0, 0, 1, 0, 0, 4, 0, font_name)
    old_font = gdi32.SelectObject(memdc, hfont)
    try:
        gdi32.SetBkMode(memdc, 1)
        gdi32.SetTextColor(memdc, 0x00FFFFFF)
        rc = RECT(0, 0, w, h)
        user32.DrawTextW(memdc, ch, -1, ctypes.byref(rc), 0x25)
        buf = (ctypes.c_uint8 * (w * h * 4)).from_address(bits.value)
        img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[:, :, 0].copy()
    finally:
        gdi32.SelectObject(memdc, old_font)
        gdi32.SelectObject(memdc, old_bmp)
        gdi32.DeleteObject(hfont)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(memdc)
        user32.ReleaseDC(0, hdc)

    ys, xs = np.where(img > 40)
    if len(xs) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    crop = img[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def extract_real_glyphs_from_matches(
    matches_dir: str | Path,
    catalog: Optional[StageCatalog] = None,
    *,
    size: int = GLYPH_SIZE,
    min_aspect_tol: float = 0.08,
    fg_threshold: int = 80,
    verifier: Optional[ResultNpcRecognizer] = None,
) -> Dict[str, np.ndarray]:
    """Harvest clean in-game character glyphs from recorded RESULT_SCORE keyframes."""
    cat = catalog if catalog is not None else get_default_stage_catalog()
    root = Path(matches_dir)
    if not root.is_dir():
        return {}

    valid_names = set(cat.all_npc_display_names())
    extractor = ResultNpcRecognizer(glyphs={}, catalog=cat, glyph_size=size)
    samples: Dict[str, List[np.ndarray]] = {}

    try:
        match_dirs = sorted(root.iterdir())
    except OSError:
        return {}

    for mdir in match_dirs:
        if not mdir.is_dir():
            continue
        meta_path = mdir / "meta.json"
        kf_dir = mdir / "keyframes"
        if not meta_path.is_file() or not kf_dir.is_dir():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        npc_name = cat.normalize_npc_name(str(meta.get("npc_name", "")))
        if not npc_name or npc_name not in valid_names:
            continue
        st = cat.resolve_npc_stage(npc_name)
        st_code = st.code_name if st is not None else ""

        try:
            kf_files = sorted(kf_dir.iterdir())
        except OSError:
            continue

        for kf_path in kf_files:
            fn = kf_path.name
            if not (fn.startswith("result_") and fn.endswith("_raw.png")):
                continue
            try:
                img = cv2.imread(str(kf_path))
            except Exception:
                continue
            if img is None or img.size == 0:
                continue
            if verifier is not None:
                v_match = verifier.recognize(img, stage_code=st_code)
                if v_match.npc_name != npc_name:
                    continue
            crop = extractor.extract_nameplate_mask(img)
            if crop is None:
                continue
            h, w = crop.shape[:2]
            n = len(npc_name)
            exp = n * 1.12 - 0.12
            if n == 0 or h <= 0 or w <= 0:
                continue
            if abs((w / float(h)) - exp) / max(exp, 1.0) > min_aspect_tol:
                continue
            step = w / float(n)
            for idx, ch in enumerate(npc_name):
                cx1 = max(0, int(round(idx * step - 0.02 * step)))
                cx2 = min(w, int(round((idx + 1) * step + 0.02 * step)))
                sub = crop[:, cx1:cx2]
                sy, sx = np.where(sub > fg_threshold)
                if len(sx) == 0:
                    continue
                cc = sub[int(sy.min()) : int(sy.max()) + 1, int(sx.min()) : int(sx.max()) + 1]
                if cc.shape[0] < 24 and ch != "一":
                    continue
                rs = cv2.resize(cc, (size, size), interpolation=cv2.INTER_AREA)
                samples.setdefault(ch, []).append(rs)

    out: Dict[str, np.ndarray] = {}
    for ch, arrs in samples.items():
        if not arrs:
            continue
        st_arr = np.stack(arrs, axis=0)
        med0 = np.median(st_arr, axis=0).astype(np.float32)
        if len(arrs) >= 3:
            dists = np.mean(np.abs(st_arr.astype(np.float32) - med0), axis=(1, 2))
            keep = st_arr[dists <= np.percentile(dists, 75) + 1.0]
            out[ch] = np.median(keep, axis=0).astype(np.uint8)
        else:
            out[ch] = med0.astype(np.uint8)
    return out


def build_glyph_bank_file(
    out_path: str | Path = DEFAULT_NPC_GLYPHS_PATH,
    catalog: Optional[StageCatalog] = None,
    *,
    size: int = GLYPH_SIZE,
    font_name: str = "Microsoft YaHei",
    matches_dir: Optional[str | Path] = None,
) -> Path:
    """Render and persist all unique CJK glyphs needed by the official Dojo NPC roster."""
    cat = catalog if catalog is not None else get_default_stage_catalog()
    names: List[str] = list(cat.all_npc_display_names())
    names.extend(npc.name_zh for npc in cat.npcs if npc.name_zh)
    chars = sorted({ch for name in names for ch in name if not ch.isspace()})

    glyph_arrays: Dict[str, np.ndarray] = {
        ch: render_windows_cjk_glyph(ch, size=size, font_name=font_name) for ch in chars
    }
    real_chars: List[str] = []
    if matches_dir is not None and Path(matches_dir).is_dir():
        verifier = ResultNpcRecognizer(glyphs=glyph_arrays, catalog=cat, glyph_size=size)
        real_glyphs = extract_real_glyphs_from_matches(
            matches_dir, catalog=cat, size=size, verifier=verifier
        )
        for ch, arr in real_glyphs.items():
            if ch in glyph_arrays:
                glyph_arrays[ch] = arr
                real_chars.append(ch)
        real_chars.sort()

    encoded_chars: Dict[str, str] = {
        ch: base64.b64encode(zlib.compress(glyph_arrays[ch].tobytes(), level=9)).decode("ascii")
        for ch in chars
    }

    payload: Dict[str, object] = {
        "version": 3 if real_chars else 2,
        "glyph_size": int(size),
        "font": font_name,
        "char_count": len(encoded_chars),
        **({"real_char_count": len(real_chars), "real_chars": "".join(real_chars)} if real_chars else {}),
        "chars": encoded_chars,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build or test RESULT_SCORE NPC glyph bank.")
    parser.add_argument("--build", action="store_true", help="Rebuild npc_char_glyphs.json via Windows GDI32.")
    parser.add_argument("--out", default=str(DEFAULT_NPC_GLYPHS_PATH), help="Output/input glyph JSON path.")
    parser.add_argument("--matches-dir", default="", help="Optional recorded matches directory to harvest real glyphs.")
    parser.add_argument("--stage", default="", help="Optional stage code/name constraint for test images.")
    parser.add_argument("images", nargs="*", help="Optional RESULT_SCORE image paths to recognize.")
    args = parser.parse_args(argv)

    if args.build:
        out_p = build_glyph_bank_file(args.out, matches_dir=(args.matches_dir or None))
        data = json.loads(out_p.read_text(encoding="utf-8"))
        print(
            f"Built {data['char_count']} glyphs (v{data.get('version', 2)}, "
            f"real={data.get('real_char_count', 0)}, {out_p.stat().st_size} bytes) -> {out_p}"
        )

    if args.images:
        rec = ResultNpcRecognizer.load(args.out)
        for img_path in args.images:
            img = cv2.imread(img_path)
            m = rec.recognize(img, stage_code=args.stage)
            print(
                f"{img_path}: npc={m.npc_name or '-'} score={m.score:.3f} "
                f"margin={m.margin:.3f} stage_constrained={m.stage_constrained} "
                f"checked={m.candidates_checked}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
