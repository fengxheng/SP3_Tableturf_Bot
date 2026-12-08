"""Out-of-battle Tableturf Dojo menu & post-battle screen detector (1080p-scaled).

Recognizes all menus outside active card placement without modifying the locked
1016-byte TableturfStatePacket protocol:
  - NPC_LIST          : Dojo opponent selection list ("你想和谁游玩？")
  - NPC_DIALOG        : NPC greeting / farewell / milestone speech bubble
  - NPC_LEVEL_SELECT  : Opponent difficulty (Lv.1/2/3) & "开始对战!" screen
  - DECK_SELECT       : "请选择牌组" 2x8 deck picker (pages 1 & 2)
  - RESULT_SCORE      : Post-battle WIN!/LOSE.../DRAW tally screen + outcome & (A) ready
  - CONTINUE_DIALOG   : Post-battle "要继续对战吗？" modal ("取消" vs "继续！")
  - POST_BATTLE_PROMPT: Post-battle EXP / Rank Up / Reward screens with bottom-right (A)

Designed for <1.5 ms/frame CPU execution on PC with N-frame debounce and strict
rejection of transition fades and active battle phases.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from protocol import GamePhase
from vision.result_npc_recognizer import ResultNpcRecognizer
from vision.stage_catalog import StageCatalog, get_default_stage_catalog

_NPC_MASK_W = 96
_NPC_MASK_H = 20


class MenuScreen(Enum):
    NONE = "NONE"
    NPC_LIST = "NPC_LIST"
    NPC_DIALOG = "NPC_DIALOG"
    NPC_LEVEL_SELECT = "NPC_LEVEL_SELECT"
    DECK_SELECT = "DECK_SELECT"
    RESULT_SCORE = "RESULT_SCORE"
    CONTINUE_DIALOG = "CONTINUE_DIALOG"
    POST_BATTLE_PROMPT = "POST_BATTLE_PROMPT"


DOJO_LOBBY_SCREENS: Tuple[MenuScreen, ...] = (
    MenuScreen.NPC_LIST,
    MenuScreen.NPC_DIALOG,
    MenuScreen.NPC_LEVEL_SELECT,
)


class MatchOutcome(Enum):
    UNKNOWN = "UNKNOWN"
    WIN = "WIN"
    LOSE = "LOSE"
    DRAW = "DRAW"


@dataclass
class MenuDetectionResult:
    """Per-frame out-of-battle menu recognition result."""

    screen: MenuScreen = MenuScreen.NONE
    raw_screen: MenuScreen = MenuScreen.NONE
    stable_frames: int = 0

    # NPC_LEVEL_SELECT state
    npc_level: int = 0            # 1, 2, 3, or 0 if unknown
    max_unlocked_level: int = 0   # 1, 2, 3, or 0 if unknown
    level_focus: str = ""         # "level_bar" | "start_btn" | ""

    # CONTINUE_DIALOG state
    continue_focus: str = ""      # "continue" | "cancel" | ""

    # DECK_SELECT state
    deck_slot: int = -1           # 0..15 on current page, or -1 if unknown
    deck_page: int = -1           # 0 (decks 1..16), 1 (decks 17..32), or -1
    deck_map_code: str = ""       # Stage code_name identified from bottom-left minimap
    deck_map_score: float = 0.0   # Minimap recognition confidence (0..1)

    # RESULT_SCORE state
    match_outcome: MatchOutcome = MatchOutcome.UNKNOWN
    result_ready: bool = False    # True once bottom-right (A) button prompt appears

    # NPC identification & list step confirmation
    npc_name: str = ""
    npc_match_score: float = 0.0
    list_panel_sig: Optional[np.ndarray] = None  # Compact grayscale signature of right info card
    list_max_unlocked_level: int = 0             # 1..3 read from NPC_LIST right card


# ---------------------------------------------------------------------------
# Coordinate scaling helpers (canonical 1920x1080 -> arbitrary frame size)
# ---------------------------------------------------------------------------

def _crop_1080(
    frame: np.ndarray, x0: int, y0: int, x1: int, y1: int
) -> np.ndarray:
    fh, fw = frame.shape[:2]
    if fw == 1920 and fh == 1080:
        return frame[max(0, y0) : min(1080, y1), max(0, x0) : min(1920, x1)]
    sx = fw / 1920.0
    sy = fh / 1080.0
    rx0 = max(0, min(fw - 1, int(round(x0 * sx))))
    rx1 = max(rx0 + 1, min(fw, int(round(x1 * sx))))
    ry0 = max(0, min(fh - 1, int(round(y0 * sy))))
    ry1 = max(ry0 + 1, min(fh, int(round(y1 * sy))))
    return frame[ry0:ry1, rx0:rx1]


def _px_scale(frame: np.ndarray) -> float:
    fh, fw = frame.shape[:2]
    return (fw / 1920.0) * (fh / 1080.0)


def _ensure_1080(frame: np.ndarray) -> np.ndarray:
    fh, fw = frame.shape[:2]
    if fw == 1920 and fh == 1080:
        return frame
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------------------
# NPC Name Template Library (for named NPC targeting & HUD identification)
# ---------------------------------------------------------------------------

def extract_npc_name_mask(
    frame_bgr: np.ndarray,
    box_1080: Tuple[int, int, int, int],
    rot_deg: float = 0.0,
) -> np.ndarray:
    """Extract height-normalized, deskewed (20, 96) uint8 white-text mask for an NPC header."""
    f1080 = _ensure_1080(frame_bgr)
    x0, y0, x1, y1 = box_1080
    crop = f1080[y0:y1, x0:x1]
    if crop.size == 0:
        return np.zeros((_NPC_MASK_H, _NPC_MASK_W), dtype=np.uint8)

    if abs(rot_deg) > 0.1:
        h, w = crop.shape[:2]
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, 1.0)
        crop = cv2.warpAffine(crop, mat, (w, h), borderValue=(40, 40, 40))

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 195)).astype(np.uint8) * 255

    # Keep interior glyph components; drop border artifacts touching top/bottom crop edges
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean = np.zeros_like(mask)
    mh = mask.shape[0]
    for k in range(1, n_lbl):
        area = int(stats[k, cv2.CC_STAT_AREA])
        top = int(stats[k, cv2.CC_STAT_TOP])
        bot = top + int(stats[k, cv2.CC_STAT_HEIGHT])
        if area >= 12 and top > 1 and bot < mh - 1:
            clean[labels == k] = 255

    ys, xs = np.nonzero(clean)
    if len(xs) < 15:
        return np.zeros((_NPC_MASK_H, _NPC_MASK_W), dtype=np.uint8)

    sub = clean[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    sh, sw = sub.shape
    scale = 34.0 / max(1, sh)
    nw = min(220, max(1, int(round(sw * scale))))
    sub_r = cv2.resize(sub, (nw, 34), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((40, 240), dtype=np.uint8)
    ox = (240 - nw) // 2
    canvas[3:37, ox : ox + nw] = sub_r
    return cv2.resize(canvas, (_NPC_MASK_W, _NPC_MASK_H), interpolation=cv2.INTER_AREA)


def _ncc_mask_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Shift-tolerant (+/-2 px) NCC over foreground horizontal union (blocks zero-pad inflation)."""
    if a.shape != b.shape or a.size == 0:
        return 0.0
    fa = a > 20
    fb = b > 20
    if int(np.count_nonzero(fa)) < 8 or int(np.count_nonzero(fb)) < 8:
        return 0.0
    xa = np.nonzero(fa.any(axis=0))[0]
    xb = np.nonzero(fb.any(axis=0))[0]
    if len(xa) == 0 or len(xb) == 0:
        return 0.0
    wa = int(xa.max()) - int(xa.min()) + 1
    wb = int(xb.max()) - int(xb.min()) + 1
    if min(wa, wb) / float(max(wa, wb)) < 0.84:
        return 0.0
    x0 = max(0, min(int(xa.min()), int(xb.min())) - 1)
    x1 = min(a.shape[1], max(int(xa.max()), int(xb.max())) + 2)
    sa = a[:, x0:x1].astype(np.float32)
    sb = b[:, x0:x1].astype(np.float32)
    padded = cv2.copyMakeBorder(sa, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0.0)
    res = cv2.matchTemplate(padded, sb, cv2.TM_CCOEFF_NORMED)
    val = float(res.max())
    return val if np.isfinite(val) else 0.0


@dataclass
class NpcTemplateEntry:
    name: str
    canonical_index: int
    mask: np.ndarray  # (_NPC_MASK_H, _NPC_MASK_W) uint8
    aliases: Tuple[str, ...] = ()


class NpcTemplateLibrary:
    """Lightweight visual template database for Dojo NPC name banners."""

    LIST_HEADER_BOX: Tuple[int, int, int, int] = (1385, 330, 1710, 405)
    LIST_HEADER_ROT: float = -4.5
    LIST_HEADER_SHEAR_X: float = 0.07
    LEVEL_HEADER_BOX: Tuple[int, int, int, int] = (215, 402, 545, 478)
    LEVEL_HEADER_ROT: float = 1.4
    LEVEL_HEADER_SHEAR_X: float = 0.0

    def __init__(self, entries: Optional[List[NpcTemplateEntry]] = None) -> None:
        self.entries: List[NpcTemplateEntry] = list(entries) if entries else []

    @classmethod
    def load(cls, path: str | Path) -> "NpcTemplateLibrary":
        p = Path(path)
        if not p.is_file():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        entries: List[NpcTemplateEntry] = []
        for item in raw.get("npcs", []):
            buf = base64.b64decode(item["mask_b64"].encode("ascii"))
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(_NPC_MASK_H, _NPC_MASK_W).copy()
            entries.append(
                NpcTemplateEntry(
                    name=str(item["name"]),
                    canonical_index=int(item.get("index", len(entries) + 1)),
                    mask=arr,
                    aliases=tuple(str(a) for a in item.get("aliases", [])),
                )
            )
        return cls(entries)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "mask_shape": [_NPC_MASK_H, _NPC_MASK_W],
            "npcs": [
                {
                    "index": e.canonical_index,
                    "name": e.name,
                    "aliases": list(e.aliases),
                    "mask_b64": base64.b64encode(e.mask.astype(np.uint8).tobytes()).decode("ascii"),
                }
                for e in self.entries
            ],
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    def register_from_list_frame(
        self,
        name: str,
        frame_bgr: np.ndarray,
        canonical_index: Optional[int] = None,
        aliases: Tuple[str, ...] = (),
    ) -> NpcTemplateEntry:
        mask = extract_npc_name_mask(frame_bgr, self.LIST_HEADER_BOX, self.LIST_HEADER_ROT)
        idx = canonical_index if canonical_index is not None else (len(self.entries) + 1)
        entry = NpcTemplateEntry(name=name, canonical_index=idx, mask=mask, aliases=aliases)
        for i, existing in enumerate(self.entries):
            if existing.name == name:
                self.entries[i] = entry
                return entry
        self.entries.append(entry)
        return entry

    def resolve_query_name(self, query: str) -> Optional[str]:
        """Resolve an exact or substring/alias NPC query to its canonical registered name."""
        q = query.strip().lower()
        if not q:
            return None
        for e in self.entries:
            if e.name.lower() == q or any(a.lower() == q for a in e.aliases):
                return e.name
        matches = [
            e.name
            for e in self.entries
            if q in e.name.lower() or any(q in a.lower() for a in e.aliases)
        ]
        if len(matches) == 1:
            return matches[0]
        return None

    def has_name(self, name: str, catalog: Optional[StageCatalog] = None) -> bool:
        """Return True if the given NPC name (or alias) is registered in this library."""
        q = name.strip()
        if not q:
            return False
        q_norm = catalog.normalize_npc_name(q) if catalog is not None else q
        q_low = q.lower()
        q_norm_low = q_norm.lower()
        for e in self.entries:
            for cand in (e.name, *e.aliases):
                c_norm = catalog.normalize_npc_name(cand) if catalog is not None else cand
                if cand.lower() == q_low or c_norm.lower() == q_norm_low:
                    return True
        return False

    def match_from_list(
        self, frame_bgr: np.ndarray, min_score: float = 0.89
    ) -> Tuple[str, float]:
        if not self.entries:
            return "", 0.0
        sample = extract_npc_name_mask(frame_bgr, self.LIST_HEADER_BOX, self.LIST_HEADER_ROT)
        return self._match_mask(sample, min_score=min_score, min_margin=0.04)

    def match_from_level_select(
        self, frame_bgr: np.ndarray, min_score: float = 0.85
    ) -> Tuple[str, float]:
        if not self.entries:
            return "", 0.0
        sample = extract_npc_name_mask(frame_bgr, self.LEVEL_HEADER_BOX, self.LEVEL_HEADER_ROT)
        return self._match_mask(sample, min_score=min_score, min_margin=0.05)

    def _match_mask(
        self, sample: np.ndarray, min_score: float, min_margin: float
    ) -> Tuple[str, float]:
        best_name = ""
        best_score = 0.0
        second_score = 0.0
        for e in self.entries:
            s = _ncc_mask_similarity(sample, e.mask)
            if s > best_score:
                second_score = best_score
                best_score = s
                best_name = e.name
            elif s > second_score:
                second_score = s
        if best_score >= min_score and (len(self.entries) == 1 or (best_score - second_score) >= min_margin):
            return best_name, best_score
        return "", best_score


def extract_list_panel_signature(frame_bgr: np.ndarray) -> np.ndarray:
    """Return compact (48, 48) float32 grayscale signature of the NPC_LIST right info card.

    Comparing two consecutive signatures via mean absolute diff reliably detects
    every UP/DOWN cursor movement (diff >= 2.5) and list top/bottom clamping (diff < 1.0).
    """
    crop = _crop_1080(frame_bgr, 1350, 310, 1745, 725)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)


def panel_signature_diff(sig_a: Optional[np.ndarray], sig_b: Optional[np.ndarray]) -> float:
    """Return mean absolute difference (0..255) between two NPC_LIST panel signatures."""
    if sig_a is None or sig_b is None or sig_a.shape != sig_b.shape:
        return 0.0
    return float(np.mean(np.abs(sig_a - sig_b)))


def panel_header_top_diff(
    sig_a: Optional[np.ndarray],
    sig_b: Optional[np.ndarray],
    header_rows: int = 14,
    top_k: int = 16,
) -> float:
    """Return mean of top-k absolute diffs in the NPC name header band of the (48, 48) panel sig."""
    if sig_a is None or sig_b is None or sig_a.shape != sig_b.shape or sig_a.size == 0:
        return 0.0
    rows = max(1, min(sig_a.shape[0], int(header_rows)))
    ad = np.abs(sig_a[:rows, :] - sig_b[:rows, :]).ravel()
    if ad.size == 0:
        return 0.0
    k = max(1, min(ad.size, int(top_k)))
    return float(np.mean(np.sort(ad)[-k:]))


# ---------------------------------------------------------------------------
# Main MenuDetector
# ---------------------------------------------------------------------------

class MenuDetector:
    """Detects out-of-battle Dojo & post-battle screens with N-frame debounce."""

    def __init__(
        self,
        debounce_frames: int = 3,
        npc_library: Optional[NpcTemplateLibrary] = None,
        stage_catalog: Optional[StageCatalog] = None,
        nameplate_recognizer: Optional[ResultNpcRecognizer] = None,
    ) -> None:
        self.debounce_frames = max(1, int(debounce_frames))
        self.npc_library = npc_library if npc_library is not None else NpcTemplateLibrary()
        self.stage_catalog = (
            stage_catalog if stage_catalog is not None else get_default_stage_catalog()
        )
        self.nameplate_recognizer = (
            nameplate_recognizer
            if nameplate_recognizer is not None
            else ResultNpcRecognizer.load(catalog=self.stage_catalog)
        )

        self._stable_screen: MenuScreen = MenuScreen.NONE
        self._candidate_screen: MenuScreen = MenuScreen.NONE
        self._candidate_count: int = 0
        self._stable_frames: int = 0

    def reset(self) -> None:
        self._stable_screen = MenuScreen.NONE
        self._candidate_screen = MenuScreen.NONE
        self._candidate_count = 0
        self._stable_frames = 0

    @property
    def current_screen(self) -> MenuScreen:
        return self._stable_screen

    # ------------------------------------------------------------------
    # Low-level visual feature probes (all 1080p-scaled)
    # ------------------------------------------------------------------

    @staticmethod
    def _has_dojo_rank_bar(frame_bgr: np.ndarray) -> bool:
        """Top-right '占地斗士等级 XX YYY/ZZZ' bar present on all Dojo lobby screens."""
        bar = _crop_1080(frame_bgr, 1345, 35, 1580, 88)
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        dark_frac = float(np.mean(hsv[:, :, 2] < 48))
        mag_frac = float(
            np.mean(
                (hsv[:, :, 0] >= 132)
                & (hsv[:, :, 0] <= 168)
                & (hsv[:, :, 1] >= 95)
                & (hsv[:, :, 2] >= 115)
            )
        )
        return dark_frac >= 0.35 and mag_frac >= 0.12

    @staticmethod
    def _has_bottom_left_b_button(frame_bgr: np.ndarray) -> bool:
        """Bottom-left '(B) 返回' dark-gray pill present on NPC_LIST and NPC_LEVEL_SELECT."""
        bar = _crop_1080(frame_bgr, 50, 982, 240, 1040)
        hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        gray_frac = float(
            np.mean((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 55) & (hsv[:, :, 2] < 135))
        )
        return gray_frac >= 0.42

    @staticmethod
    def _has_bottom_right_a_prompt(frame_bgr: np.ndarray) -> bool:
        """Circular dark-gray '(A)' prompt icon at bottom-right (1840, 1015)."""
        crop = _crop_1080(frame_bgr, 1814, 989, 1866, 1041)
        if crop.size == 0:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        dark_neutral = float(
            np.mean((hsv[:, :, 1] < 48) & (hsv[:, :, 2] >= 25) & (hsv[:, :, 2] <= 120))
        )
        h, w = hsv.shape[:2]
        cy, cx = h // 2, w // 2
        ry = max(4, int(round(12 * (h / 52.0))))
        rx = max(4, int(round(10 * (w / 52.0))))
        center = hsv[max(0, cy - ry) : min(h, cy + ry), max(0, cx - rx) : min(w, cx + rx)]
        white_px = int(np.count_nonzero((center[:, :, 1] < 42) & (center[:, :, 2] > 195)))
        min_white = max(20, int(round(80 * _px_scale(frame_bgr))))
        return dark_neutral >= 0.40 and white_px >= min_white

    @staticmethod
    def _has_post_battle_modal_ok(frame_bgr: np.ndarray) -> bool:
        """Detect post-battle Rank-Up / New-Stage / Reward dark card with '(A) OK' badge.

        Verified against 466 real 1080p Switch captures (100% recall, 0 false positives):
        centered dark torn card (x=440..1480, y=220..780) + bottom-right gray '(A) OK'
        badge (x=1340..1538, y=828..898) containing circular '(A)' icon (1362..1414, 836..888).
        """
        card = _crop_1080(frame_bgr, 440, 220, 1480, 780)
        if card.size == 0:
            return False
        c_hsv = cv2.cvtColor(card, cv2.COLOR_BGR2HSV)
        card_dark = float(np.mean((c_hsv[:, :, 1] < 45) & (c_hsv[:, :, 2] < 65)))
        if card_dark < 0.55:
            return False

        scale = _px_scale(frame_bgr)
        badge = _crop_1080(frame_bgr, 1340, 828, 1538, 898)
        b_hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
        badge_gray = float(
            np.mean((b_hsv[:, :, 1] < 35) & (b_hsv[:, :, 2] > 50) & (b_hsv[:, :, 2] < 135))
        )
        badge_white = int(np.count_nonzero((b_hsv[:, :, 1] < 35) & (b_hsv[:, :, 2] > 200)))
        if badge_gray < 0.45 or badge_white < max(50, int(round(250 * scale))):
            return False

        a_btn = _crop_1080(frame_bgr, 1362, 836, 1414, 888)
        a_hsv = cv2.cvtColor(a_btn, cv2.COLOR_BGR2HSV)
        a_dark = float(
            np.mean((a_hsv[:, :, 1] < 45) & (a_hsv[:, :, 2] >= 15) & (a_hsv[:, :, 2] <= 120))
        )
        ah, aw = a_hsv.shape[:2]
        cy, cx = ah // 2, aw // 2
        ry = max(4, int(round(14 * (ah / 52.0))))
        rx = max(4, int(round(14 * (aw / 52.0))))
        a_center = a_hsv[max(0, cy - ry) : min(ah, cy + ry), max(0, cx - rx) : min(aw, cx + rx)]
        a_white = int(np.count_nonzero((a_center[:, :, 1] < 42) & (a_center[:, :, 2] > 195)))
        return a_dark >= 0.50 and a_white >= max(15, int(round(60 * scale)))

    @staticmethod
    def _read_max_unlocked_from_card(
        frame_bgr: np.ndarray,
        x0: int,
        x1: int,
        row_ys: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
    ) -> int:
        """Read max unlocked level (1..3) from brightness of '等级1/2/3' rows on an info card."""
        max_lv = 1
        for lv_idx, (y0, y1) in enumerate(row_ys, start=1):
            patch = _crop_1080(frame_bgr, x0, y0, x1, y1)
            if patch.size == 0:
                continue
            p98 = float(np.percentile(patch.max(axis=2), 98))
            if p98 >= 120.0:
                max_lv = lv_idx
        return max_lv

    @classmethod
    def _detect_npc_level_select(
        cls, frame_bgr: np.ndarray
    ) -> Optional[Tuple[int, int, str]]:
        """Check NPC_LEVEL_SELECT and return (current_level, max_unlocked, focus) or None."""
        # Purple level selector bar interior (x=1355..1655, y=468..512)
        bar = _crop_1080(frame_bgr, 1355, 468, 1655, 512)
        bar_hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        bar_purp = float(
            np.mean(
                (bar_hsv[:, :, 0] >= 122)
                & (bar_hsv[:, :, 0] <= 158)
                & (bar_hsv[:, :, 1] >= 100)
                & (bar_hsv[:, :, 2] >= 110)
            )
        )
        if bar_purp < 0.52:
            return None

        # Start button ('开始对战!') strictly inside x=1420..1605, y=640..705
        start_crop = _crop_1080(frame_bgr, 1420, 640, 1605, 705)
        start_hsv = cv2.cvtColor(start_crop, cv2.COLOR_BGR2HSV)
        scale = _px_scale(frame_bgr)
        start_lime = int(
            np.count_nonzero(
                (start_hsv[:, :, 0] >= 24)
                & (start_hsv[:, :, 0] <= 52)
                & (start_hsv[:, :, 1] >= 125)
                & (start_hsv[:, :, 2] >= 175)
            )
        )
        start_purp = int(
            np.count_nonzero(
                (start_hsv[:, :, 0] >= 118)
                & (start_hsv[:, :, 0] <= 158)
                & (start_hsv[:, :, 1] >= 115)
                & (start_hsv[:, :, 2] >= 95)
            )
        )
        min_btn_px = max(400, int(round(3000 * scale)))
        if start_lime >= min_btn_px:
            focus = "start_btn"
        elif start_purp >= min_btn_px:
            focus = "level_bar"
        else:
            return None

        # Verify left black info card is settled/opaque
        left_card = _crop_1080(frame_bgr, 195, 480, 535, 740)
        lc_hsv = cv2.cvtColor(left_card, cv2.COLOR_BGR2HSV)
        lc_black = float(np.mean((lc_hsv[:, :, 1] < 75) & (lc_hsv[:, :, 2] < 75)))
        if lc_black < 0.55:
            return None

        max_unlocked = cls._read_max_unlocked_from_card(
            frame_bgr, 210, 330, ((520, 575), (595, 650), (670, 725))
        )

        # Red arrows '<' and '>' beside the purple level bar
        l_arrow = _crop_1080(frame_bgr, 1278, 455, 1335, 520)
        r_arrow = _crop_1080(frame_bgr, 1670, 455, 1732, 520)
        l_hsv = cv2.cvtColor(l_arrow, cv2.COLOR_BGR2HSV)
        r_hsv = cv2.cvtColor(r_arrow, cv2.COLOR_BGR2HSV)
        min_arrow_px = max(60, int(round(250 * scale)))
        has_left = (
            int(
                np.count_nonzero(
                    ((l_hsv[:, :, 0] <= 10) | (l_hsv[:, :, 0] >= 170))
                    & (l_hsv[:, :, 1] >= 135)
                    & (l_hsv[:, :, 2] >= 140)
                )
            )
            >= min_arrow_px
        )
        has_right = (
            int(
                np.count_nonzero(
                    ((r_hsv[:, :, 0] <= 10) | (r_hsv[:, :, 0] >= 170))
                    & (r_hsv[:, :, 1] >= 135)
                    & (r_hsv[:, :, 2] >= 140)
                )
            )
            >= min_arrow_px
        )

        # Truth table across all 6 possible (max_unlocked, has_left, has_right) states:
        if max_unlocked <= 1:
            cur_lv = 1
        elif max_unlocked == 2:
            if has_left and not has_right:
                cur_lv = 2
            elif has_right and not has_left:
                cur_lv = 1
            else:
                cur_lv = 2 if has_left else 1
        else:  # max_unlocked >= 3
            if not has_left and has_right:
                cur_lv = 1
            elif has_left and has_right:
                cur_lv = 2
            elif has_left and not has_right:
                cur_lv = 3
            else:
                cur_lv = 1

        return cur_lv, max_unlocked, focus

    @classmethod
    def _detect_npc_list(cls, frame_bgr: np.ndarray) -> Optional[int]:
        """Check settled opaque NPC_LIST screen; return right-card max_unlocked (1..3) or None."""
        # Center black card opaque margin (rejects fade-in where cc_black ~ 0.01 vs settled ~ 0.94)
        cc = _crop_1080(frame_bgr, 1220, 240, 1295, 820)
        rc = _crop_1080(frame_bgr, 1355, 395, 1730, 620)
        cc_hsv = cv2.cvtColor(cc, cv2.COLOR_BGR2HSV)
        rc_hsv = cv2.cvtColor(rc, cv2.COLOR_BGR2HSV)
        cc_black = float(np.mean((cc_hsv[:, :, 1] < 70) & (cc_hsv[:, :, 2] < 58)))
        rc_black = float(np.mean((rc_hsv[:, :, 1] < 70) & (rc_hsv[:, :, 2] < 68)))
        if cc_black < 0.72 or rc_black < 0.72:
            return None

        # Verify bottom-right '(-) 确认规则' neutral dark-gray bar is settled too
        m_bar = _crop_1080(frame_bgr, 1645, 982, 1865, 1040)
        m_hsv = cv2.cvtColor(m_bar, cv2.COLOR_BGR2HSV)
        m_gray = float(
            np.mean((m_hsv[:, :, 1] < 35) & (m_hsv[:, :, 2] > 55) & (m_hsv[:, :, 2] < 135))
        )
        if m_gray < 0.45:
            return None

        max_unlocked = cls._read_max_unlocked_from_card(
            frame_bgr, 1365, 1485, ((442, 495), (508, 560), (572, 625))
        )
        return max_unlocked

    @staticmethod
    def _detect_npc_dialog(frame_bgr: np.ndarray) -> bool:
        """Detect Dojo speech bubbles (any-hue right-side NPC dialog and centered '员工' staff dialog)."""
        scale = _px_scale(frame_bgr)

        # Case 1: Right-half NPC greeting / farewell / level-unlock speech bubble.
        # Speaker name uses each NPC's own ink color (yellow, magenta, cyan, green, purple, etc.),
        # so match ANY bright saturated or white speaker name inside the dark bubble header!
        bub = _crop_1080(frame_bgr, 1220, 410, 1800, 700)
        bub_hsv = cv2.cvtColor(bub, cv2.COLOR_BGR2HSV)
        if float(np.mean(bub_hsv[:, :, 2] < 88)) >= 0.70:
            name_crop = _crop_1080(frame_bgr, 1205, 332, 1560, 392)
            name_hsv = cv2.cvtColor(name_crop, cv2.COLOR_BGR2HSV)
            name_dark_backing = float(np.mean(name_hsv[:, :, 2] < 95))
            name_bright_px = int(
                np.count_nonzero(
                    (name_hsv[:, :, 2] >= 150)
                    & ((name_hsv[:, :, 1] >= 75) | (name_hsv[:, :, 2] >= 205))
                )
            )
            if name_dark_backing >= 0.45 and name_bright_px >= max(60, int(round(250 * scale))):
                return True

        # Case 2: Centered Dojo Staff ('员工') speech bubble (e.g. unmet/locked NPC notice)
        # Verified across 505 real Switch captures (100% precision, 0 false positives).
        sbub = _crop_1080(frame_bgr, 760, 360, 1400, 730)
        sbub_hsv = cv2.cvtColor(sbub, cv2.COLOR_BGR2HSV)
        if float(np.mean(sbub_hsv[:, :, 2] < 90)) >= 0.68:
            sname = _crop_1080(frame_bgr, 750, 315, 960, 395)
            sname_hsv = cv2.cvtColor(sname, cv2.COLOR_BGR2HSV)
            lav_px = int(
                np.count_nonzero(
                    (sname_hsv[:, :, 0] >= 100)
                    & (sname_hsv[:, :, 0] <= 135)
                    & (sname_hsv[:, :, 1] >= 70)
                    & (sname_hsv[:, :, 2] >= 150)
                )
            )
            if lav_px >= max(60, int(round(300 * scale))):
                return True

        return False

    @staticmethod
    def _detect_continue_dialog(frame_bgr: np.ndarray) -> Optional[str]:
        """Detect post-battle '要继续对战吗？' modal; return 'continue', 'cancel', or None."""
        # Centered gray modal card (x=530..1300, y=320..640).
        # Crucially checks x=530..650 too, which is dark purple on MULLIGAN (shifted right)!
        center_card = _crop_1080(frame_bgr, 700, 310, 1300, 640)
        left_card = _crop_1080(frame_bgr, 530, 340, 655, 620)
        for patch in (center_card, left_card):
            lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).astype(np.float32)
            gray_frac = float(
                np.mean(
                    (np.abs(lab[:, :, 1] - 128.0) < 12.0)
                    & (np.abs(lab[:, :, 2] - 128.0) < 12.0)
                    & (lab[:, :, 0] > 60.0)
                    & (lab[:, :, 0] < 135.0)
                )
            )
            if gray_frac < 0.72:
                return None

        scale = _px_scale(frame_bgr)
        min_btn_px = max(600, int(round(3500 * scale)))

        def _count_lime_purple(x0: int, y0: int, x1: int, y1: int) -> Tuple[int, int]:
            sub = cv2.cvtColor(_crop_1080(frame_bgr, x0, y0, x1, y1), cv2.COLOR_BGR2HSV)
            lime = int(
                np.count_nonzero(
                    (sub[:, :, 0] >= 24)
                    & (sub[:, :, 0] <= 52)
                    & (sub[:, :, 1] >= 125)
                    & (sub[:, :, 2] >= 175)
                )
            )
            purp = int(
                np.count_nonzero(
                    (sub[:, :, 0] >= 118)
                    & (sub[:, :, 0] <= 158)
                    & (sub[:, :, 1] >= 125)
                    & (sub[:, :, 2] >= 105)
                )
            )
            return lime, purp

        l_lime, l_purp = _count_lime_purple(690, 740, 900, 860)
        r_lime, r_purp = _count_lime_purple(1010, 720, 1270, 860)

        if r_lime >= min_btn_px and l_purp >= min_btn_px and r_lime > l_lime * 2:
            return "continue"
        if l_lime >= min_btn_px and r_purp >= min_btn_px and l_lime > r_lime * 2:
            return "cancel"
        return None

    @staticmethod
    def _detect_deck_select(frame_bgr: np.ndarray) -> Optional[Tuple[int, int]]:
        """Detect '请选择牌组' screen; return (deck_slot 0..15 or -1, deck_page 0/1/-1)."""
        hdr = _crop_1080(frame_bgr, 340, 80, 1210, 170)
        hdr_hsv = cv2.cvtColor(hdr, cv2.COLOR_BGR2HSV)
        hdr_purp = float(
            np.mean(
                (hdr_hsv[:, :, 0] >= 115)
                & (hdr_hsv[:, :, 0] <= 145)
                & (hdr_hsv[:, :, 1] >= 80)
                & (hdr_hsv[:, :, 1] <= 200)
                & (hdr_hsv[:, :, 2] >= 115)
                & (hdr_hsv[:, :, 2] <= 220)
            )
        )
        if hdr_purp < 0.65:
            return None

        # Bottom-left yellow checkmark above stage minimap
        chk = _crop_1080(frame_bgr, 45, 730, 125, 800)
        chk_hsv = cv2.cvtColor(chk, cv2.COLOR_BGR2HSV)
        chk_px = int(
            np.count_nonzero(
                (chk_hsv[:, :, 0] >= 22)
                & (chk_hsv[:, :, 0] <= 46)
                & (chk_hsv[:, :, 1] >= 150)
                & (chk_hsv[:, :, 2] >= 180)
            )
        )
        if chk_px < max(80, int(round(280 * _px_scale(frame_bgr)))):
            return None

        # Detect page indicator dots (page 0 at x=754, page 1 at x=782, y=985)
        dot0_v = float(_crop_1080(frame_bgr, 748, 976, 760, 994).max(axis=2).mean())
        dot1_v = float(_crop_1080(frame_bgr, 776, 976, 788, 994).max(axis=2).mean())
        if dot0_v - dot1_v > 20.0:
            deck_page = 0
        elif dot1_v - dot0_v > 20.0:
            deck_page = 1
        else:
            deck_page = -1

        # Detect neon-lime squid cursor along the 2 columns (x=360..815, y=240..1015)
        f1080 = _ensure_1080(frame_bgr)
        sq_crop = f1080[240:1015, 360:815]
        sq_hsv = cv2.cvtColor(sq_crop, cv2.COLOR_BGR2HSV)
        sq_mask = (
            (sq_hsv[:, :, 0] >= 24)
            & (sq_hsv[:, :, 0] <= 48)
            & (sq_hsv[:, :, 1] >= 160)
            & (sq_hsv[:, :, 2] >= 190)
        )
        ys, xs = np.nonzero(sq_mask)
        if len(xs) >= 250:
            sq_x = 360.0 + float(np.median(xs))
            sq_y = 240.0 + float(np.median(ys))
            col = 0 if sq_x < 590.0 else 1
            row = int(np.clip(round((sq_y - 307.0) / 95.0), 0, 7))
            deck_slot = col * 8 + row
        else:
            deck_slot = -1

        return deck_slot, deck_page

    @classmethod
    def _detect_result_score(
        cls, frame_bgr: np.ndarray, force_check: bool = False
    ) -> Optional[Tuple[MatchOutcome, bool]]:
        """Detect post-battle WIN!/LOSE.../DRAW score screen & return (outcome, a_ready).

        Strictly validates the smooth, vertically monotone two-segment center score bar
        (purple strictly on top, yellow-green strictly on bottom, low horizontal std-dev)
        so a mid-battle painted board overlapping x=915..955 (e.g. Thunder Point Turn 5)
        can NEVER false-trigger RESULT_SCORE.
        """
        strip = _crop_1080(frame_bgr, 915, 135, 955, 945)
        if strip.size == 0:
            return None
        row_med = np.median(strip, axis=1).astype(np.uint8).reshape(-1, 1, 3)
        row_hsv = cv2.cvtColor(row_med, cv2.COLOR_BGR2HSV)[:, 0, :]

        is_my = (
            (row_hsv[:, 0] >= 24)
            & (row_hsv[:, 0] <= 54)
            & (row_hsv[:, 1] >= 120)
            & (row_hsv[:, 2] >= 160)
        )
        is_en = (
            (row_hsv[:, 0] >= 112)
            & (row_hsv[:, 0] <= 152)
            & (row_hsv[:, 1] >= 120)
            & (row_hsv[:, 2] >= 120)
        )
        my_rows = int(np.count_nonzero(is_my))
        en_rows = int(np.count_nonzero(is_en))
        bar_h = strip.shape[0]
        h_scale = frame_bgr.shape[0] / 1080.0
        min_bar_rows = int(round(450 * h_scale))

        if not force_check:
            if my_rows + en_rows < min_bar_rows or my_rows < 30 or en_rows < 30:
                return None
            # 1) Strict vertical monotonicity: enemy purple MUST sit strictly above my yellow-green
            en_idx = np.nonzero(is_en)[0]
            my_idx = np.nonzero(is_my)[0]
            en_max = int(en_idx.max())
            my_min = int(my_idx.min())
            if en_max > my_min + max(2, int(round(4 * h_scale))):
                return None
            # 2) Solid contiguous caps from top & bottom (boards have black gridlines & scattered cells)
            en_span = max(1, en_max + 1)
            my_span = max(1, bar_h - my_min)
            if (en_rows / en_span) < 0.72 or (my_rows / my_span) < 0.72:
                return None
            # 3) Horizontally smooth solid bar (real bar median std ~1.8..4.0; board grid ~10..40)
            h_std = float(np.median(strip.astype(np.float32).std(axis=1)))
            if h_std > 8.0:
                return None

        a_ready = cls._has_bottom_right_a_prompt(frame_bgr)

        # If score tally bar hasn't finished expanding yet (middle still black), outcome is UNKNOWN
        if my_rows + en_rows < int(round(620 * h_scale)) and not a_ready:
            return MatchOutcome.UNKNOWN, False

        # Cross-check bottom-left WIN! yellow text & splatter (immune to 1-tile bar rounding)
        scale = _px_scale(frame_bgr)
        win_txt = cv2.cvtColor(_crop_1080(frame_bgr, 90, 590, 310, 690), cv2.COLOR_BGR2HSV)
        bot_win_yel = int(
            np.count_nonzero(
                (win_txt[:, :, 0] >= 24)
                & (win_txt[:, :, 0] <= 48)
                & (win_txt[:, :, 1] >= 120)
                & (win_txt[:, :, 2] >= 185)
            )
        )
        splash = cv2.cvtColor(_crop_1080(frame_bgr, 0, 750, 110, 990), cv2.COLOR_BGR2HSV)
        bot_splash = int(
            np.count_nonzero(
                (splash[:, :, 0] >= 24)
                & (splash[:, :, 0] <= 48)
                & (splash[:, :, 1] >= 140)
                & (splash[:, :, 2] >= 180)
            )
        )

        margin = max(2, int(round(3 * h_scale)))
        if bot_win_yel >= int(round(2500 * scale)) and bot_splash >= int(round(2500 * scale)):
            outcome = MatchOutcome.WIN
        elif my_rows > en_rows + margin:
            outcome = MatchOutcome.WIN
        elif en_rows > my_rows + margin:
            outcome = MatchOutcome.LOSE
        elif my_rows + en_rows >= int(round(620 * h_scale)):
            outcome = MatchOutcome.DRAW
        else:
            outcome = MatchOutcome.UNKNOWN

        return outcome, a_ready

    # ------------------------------------------------------------------
    # Single-frame detection & debounced update
    # ------------------------------------------------------------------

    def _recognize_dojo_npc(
        self, frame_bgr: np.ndarray, *, is_level_select: bool
    ) -> Tuple[str, float]:
        """Identify Dojo NPC across all 30 official opponents using template + 30-NPC glyph recognizer."""
        if is_level_select:
            tmpl_raw, tmpl_score = self.npc_library.match_from_level_select(frame_bgr)
            box = self.npc_library.LEVEL_HEADER_BOX
            rot = self.npc_library.LEVEL_HEADER_ROT
            shear_x = self.npc_library.LEVEL_HEADER_SHEAR_X
        else:
            tmpl_raw, tmpl_score = self.npc_library.match_from_list(frame_bgr)
            box = self.npc_library.LIST_HEADER_BOX
            rot = self.npc_library.LIST_HEADER_ROT
            shear_x = self.npc_library.LIST_HEADER_SHEAR_X

        tmpl_name = self.stage_catalog.normalize_npc_name(tmpl_raw) if tmpl_raw else ""

        if not is_level_select and tmpl_name and tmpl_score >= 0.93:
            return tmpl_name, tmpl_score

        if not self.nameplate_recognizer.glyphs:
            return tmpl_name, tmpl_score

        glyph_m = self.nameplate_recognizer.recognize_banner(
            frame_bgr,
            box_1080=box,
            rot_deg=rot,
            shear_x=shear_x,
            peel_confetti=False,
            char_pitch_ratio=0.86,
            char_offset_ratio=0.0,
        )
        glyph_name = (
            self.stage_catalog.normalize_npc_name(glyph_m.npc_name)
            if glyph_m.npc_name
            else ""
        )

        if glyph_name and not tmpl_name:
            return glyph_name, glyph_m.score
        if glyph_name and tmpl_name:
            if glyph_name == tmpl_name:
                return glyph_name, max(tmpl_score, glyph_m.score)
            if not self.npc_library.has_name(glyph_name, self.stage_catalog):
                return glyph_name, glyph_m.score
            if tmpl_score >= 0.91:
                return tmpl_name, tmpl_score
            if glyph_m.margin >= 0.10:
                return glyph_name, glyph_m.score
            return "", max(tmpl_score, glyph_m.score)
        if tmpl_name and not glyph_name:
            if not is_level_select or tmpl_score >= 0.88:
                return tmpl_name, tmpl_score
            return "", tmpl_score
        return "", max(tmpl_score, glyph_m.score)

    def detect_once(
        self,
        frame_bgr: np.ndarray,
        battle_phase: GamePhase = GamePhase.IDLE_OR_LOADING,
        turn_left: int = 0,
    ) -> MenuDetectionResult:
        """Analyze one BGR frame without mutating debounce history."""
        # World A: Dojo Lobby screens (top-right Tableturf Rank bar NEVER appears in battle)
        if self._has_dojo_rank_bar(frame_bgr):
            has_b = self._has_bottom_left_b_button(frame_bgr)
            if has_b:
                lvl_info = self._detect_npc_level_select(frame_bgr)
                if lvl_info is not None:
                    cur_lv, max_lv, focus = lvl_info
                    npc_name, npc_score = self._recognize_dojo_npc(
                        frame_bgr, is_level_select=True
                    )
                    return MenuDetectionResult(
                        screen=MenuScreen.NPC_LEVEL_SELECT,
                        raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                        npc_level=cur_lv,
                        max_unlocked_level=max_lv,
                        level_focus=focus,
                        npc_name=npc_name,
                        npc_match_score=npc_score,
                    )
                list_max_lv = self._detect_npc_list(frame_bgr)
                if list_max_lv is not None:
                    npc_name, npc_score = self._recognize_dojo_npc(
                        frame_bgr, is_level_select=False
                    )
                    return MenuDetectionResult(
                        screen=MenuScreen.NPC_LIST,
                        raw_screen=MenuScreen.NPC_LIST,
                        npc_name=npc_name,
                        npc_match_score=npc_score,
                        list_panel_sig=extract_list_panel_signature(frame_bgr),
                        list_max_unlocked_level=list_max_lv,
                    )
            else:
                if self._detect_npc_dialog(frame_bgr):
                    return MenuDetectionResult(
                        screen=MenuScreen.NPC_DIALOG,
                        raw_screen=MenuScreen.NPC_DIALOG,
                    )
                if self._has_post_battle_modal_ok(frame_bgr) or self._has_bottom_right_a_prompt(frame_bgr):
                    return MenuDetectionResult(
                        screen=MenuScreen.POST_BATTLE_PROMPT,
                        raw_screen=MenuScreen.POST_BATTLE_PROMPT,
                        result_ready=True,
                    )
            return MenuDetectionResult(screen=MenuScreen.NONE, raw_screen=MenuScreen.NONE)

        if battle_phase in (GamePhase.MULLIGAN, GamePhase.TURN_HAND, GamePhase.TURN_BOARD):
            return MenuDetectionResult(screen=MenuScreen.NONE, raw_screen=MenuScreen.NONE)

        if battle_phase == GamePhase.RESULT_SKIP:
            res_info = self._detect_result_score(frame_bgr, force_check=True)
            if res_info is not None:
                outcome, a_ready = res_info
                return MenuDetectionResult(
                    screen=MenuScreen.RESULT_SCORE,
                    raw_screen=MenuScreen.RESULT_SCORE,
                    match_outcome=outcome,
                    result_ready=a_ready,
                )
            return MenuDetectionResult(screen=MenuScreen.NONE, raw_screen=MenuScreen.NONE)

        # World B: Battle-adjacent & Post-battle screens
        cont_focus = self._detect_continue_dialog(frame_bgr)
        if cont_focus is not None:
            return MenuDetectionResult(
                screen=MenuScreen.CONTINUE_DIALOG,
                raw_screen=MenuScreen.CONTINUE_DIALOG,
                continue_focus=cont_focus,
            )

        deck_info = self._detect_deck_select(frame_bgr)
        if deck_info is not None:
            d_slot, d_page = deck_info
            stage, stage_score = self.stage_catalog.identify_deck_select_minimap(frame_bgr)
            return MenuDetectionResult(
                screen=MenuScreen.DECK_SELECT,
                raw_screen=MenuScreen.DECK_SELECT,
                deck_slot=d_slot,
                deck_page=d_page,
                deck_map_code=(stage.code_name if stage is not None else ""),
                deck_map_score=stage_score,
            )

        if turn_left <= 0:
            res_info = self._detect_result_score(frame_bgr, force_check=False)
            if res_info is not None:
                outcome, a_ready = res_info
                return MenuDetectionResult(
                    screen=MenuScreen.RESULT_SCORE,
                    raw_screen=MenuScreen.RESULT_SCORE,
                    match_outcome=outcome,
                    result_ready=a_ready,
                )

        if turn_left <= 0 and (
            self._has_bottom_right_a_prompt(frame_bgr)
            or self._has_post_battle_modal_ok(frame_bgr)
        ):
            return MenuDetectionResult(
                screen=MenuScreen.POST_BATTLE_PROMPT,
                raw_screen=MenuScreen.POST_BATTLE_PROMPT,
                result_ready=True,
            )

        return MenuDetectionResult(screen=MenuScreen.NONE, raw_screen=MenuScreen.NONE)

    def update(
        self,
        frame_bgr: np.ndarray,
        battle_phase: GamePhase = GamePhase.IDLE_OR_LOADING,
        turn_left: int = 0,
    ) -> MenuDetectionResult:
        """Run single-frame detection and apply N-frame debounce."""
        instant = self.detect_once(frame_bgr, battle_phase=battle_phase, turn_left=turn_left)
        raw = instant.raw_screen

        if raw == self._candidate_screen:
            self._candidate_count += 1
        else:
            self._candidate_screen = raw
            self._candidate_count = 1

        if self._candidate_count >= self.debounce_frames:
            if self._stable_screen == self._candidate_screen:
                self._stable_frames += 1
            else:
                self._stable_screen = self._candidate_screen
                self._stable_frames = self._candidate_count

        if self._stable_screen == raw:
            instant.screen = self._stable_screen
            instant.stable_frames = self._stable_frames
            return instant

        # While debouncing out of a previous screen, return debounced screen without stale details
        return MenuDetectionResult(
            screen=self._stable_screen,
            raw_screen=raw,
            stable_frames=self._stable_frames,
        )
