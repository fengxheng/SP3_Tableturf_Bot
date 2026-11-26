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
NAMEPLATE_ROI_1080: Tuple[int, int, int, int] = (120, 205, 560, 280)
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
            ch: cv2.GaussianBlur(arr.astype(np.float32), (5, 5), 1.2)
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

    def extract_nameplate_mask(self, frame_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Extract tight binary white-text mask from the RESULT_SCORE opponent banner."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        f1080 = _ensure_1080(frame_bgr)
        x1, y1, x2, y2 = NAMEPLATE_ROI_1080
        roi = f1080[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 1] < 42) & (hsv[:, :, 2] > 195)).astype(np.uint8) * 255

        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        clean = np.zeros_like(mask)
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            top = int(stats[i, cv2.CC_STAT_TOP])
            height = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area >= 12 and top <= 66 and (top + height) >= 12:
                clean[labels == i] = 255

        ys, xs = np.where(clean > 0)
        if len(xs) == 0:
            return None
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        h = by1 - by0
        w = bx1 - bx0
        if not (20 <= h <= 62 and 20 <= w <= 380):
            return None
        return clean[by0:by1, bx0:bx1]

    def score_candidate(self, crop_mask: np.ndarray, name: str) -> Tuple[float, List[float]]:
        """Score a cropped binary nameplate mask against a candidate NPC name."""
        h, w = crop_mask.shape[:2]
        n = len(name)
        if n == 0 or h < 12 or w < 12:
            return -1.0, []

        ratio = w / float(h)
        expected = n * 1.02
        len_sim = 1.0 - abs(ratio - expected) / max(expected, ratio, 1.0)
        if len_sim < 0.70:
            return float(len_sim * 0.2), []

        step = w / float(n)
        c_scores: List[float] = []
        for idx, ch in enumerate(name):
            g_blur = self._glyphs_blur.get(ch)
            if g_blur is None:
                c_scores.append(0.0)
                continue
            cx1 = max(0, int(round(idx * step - 0.04 * step)))
            cx2 = min(w, int(round((idx + 1) * step + 0.04 * step)))
            sub = crop_mask[:, cx1:cx2]
            sy, sx = np.where(sub > 0)
            if len(sx) == 0:
                c_scores.append(0.0)
                continue
            ch_crop = sub[int(sy.min()) : int(sy.max()) + 1, int(sx.min()) : int(sx.max()) + 1]
            ch_rs = cv2.resize(
                ch_crop,
                (self._glyph_size, self._glyph_size),
                interpolation=cv2.INTER_AREA,
            )
            ch_blur = cv2.GaussianBlur(ch_rs.astype(np.float32), (5, 5), 1.2)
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

    def recognize(
        self,
        frame_bgr: Optional[np.ndarray],
        stage_code: str = "",
        *,
        min_score: float = 0.38,
        min_margin: float = 0.05,
        unconstrained_min_score: float = 0.42,
        unconstrained_min_margin: float = 0.06,
    ) -> ResultNpcMatch:
        """Recognize the opponent NPC name on RESULT_SCORE, optionally constrained by stage."""
        if not self._glyphs:
            return ResultNpcMatch()
        crop = self.extract_nameplate_mask(frame_bgr)
        if crop is None:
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
            sc, _ = self.score_candidate(crop, name)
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
    hfont = gdi32.CreateFontW(-56, 0, 0, 0, 800, 0, 0, 0, 1, 0, 0, 4, 0, font_name)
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

    mask = (img > 100).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return np.zeros((size, size), dtype=np.uint8)
    crop = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def build_glyph_bank_file(
    out_path: str | Path = DEFAULT_NPC_GLYPHS_PATH,
    catalog: Optional[StageCatalog] = None,
    *,
    size: int = GLYPH_SIZE,
    font_name: str = "Microsoft YaHei",
) -> Path:
    """Render and persist all unique CJK glyphs needed by the official Dojo NPC roster."""
    cat = catalog if catalog is not None else get_default_stage_catalog()
    names: List[str] = list(cat.all_npc_display_names())
    names.extend(npc.name_zh for npc in cat.npcs if npc.name_zh)
    chars = sorted({ch for name in names for ch in name if not ch.isspace()})

    encoded_chars: Dict[str, str] = {}
    for ch in chars:
        arr = render_windows_cjk_glyph(ch, size=size, font_name=font_name)
        encoded_chars[ch] = base64.b64encode(zlib.compress(arr.tobytes(), level=9)).decode("ascii")

    payload = {
        "version": 1,
        "glyph_size": int(size),
        "font": font_name,
        "char_count": len(encoded_chars),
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
    parser.add_argument("--stage", default="", help="Optional stage code/name constraint for test images.")
    parser.add_argument("images", nargs="*", help="Optional RESULT_SCORE image paths to recognize.")
    args = parser.parse_args(argv)

    if args.build:
        out_p = build_glyph_bank_file(args.out)
        data = json.loads(out_p.read_text(encoding="utf-8"))
        print(f"Built {data['char_count']} glyphs ({out_p.stat().st_size} bytes) -> {out_p}")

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
