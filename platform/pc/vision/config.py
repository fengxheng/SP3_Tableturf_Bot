"""Map and UI calibration configuration schema (map_config_<name>.json)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from protocol import BOARD_MAX_SIZE, BoardCell, CardCell

# Board cell palette keys in exact BoardCell enum order
BOARD_PALETTE_KEYS: Tuple[str, ...] = (
    "wall",           # 0: CELL_WALL
    "empty",          # 1: CELL_EMPTY
    "my_normal",      # 2: CELL_MY_NORMAL
    "my_special",     # 3: CELL_MY_SPECIAL
    "enemy_normal",   # 4: CELL_ENEMY_NORMAL
    "enemy_special",  # 5: CELL_ENEMY_SPECIAL
)

CARD_PALETTE_KEYS: Tuple[str, ...] = (
    "empty",    # 0: CARD_CELL_EMPTY
    "normal",   # 1: CARD_CELL_NORMAL
    "special",  # 2: CARD_CELL_SPECIAL
)


@dataclass
class AnchorCheck:
    """Single anchor point check for game phase detection."""
    xy: Tuple[int, int]
    target_lab: Tuple[float, float, float]
    tolerance: float = 18.0
    sample_radius: int = 2


@dataclass
class PhaseAnchorConfig:
    """Anchor definitions for each GamePhase (checked in priority order)."""
    debounce_frames: int = 3
    mulligan: List[AnchorCheck] = field(default_factory=list)
    result_skip: List[AnchorCheck] = field(default_factory=list)
    turn_hand: List[AnchorCheck] = field(default_factory=list)
    turn_board: List[AnchorCheck] = field(default_factory=list)


@dataclass
class TurnCounterConfig:
    """Fixed ROI binary template matching config for turn_left (1~12)."""
    roi: Tuple[int, int, int, int] = (88, 52, 64, 64)  # (x, y, w, h)
    binary_threshold: int = 180
    invert: bool = False
    max_hamming_distance: int = 180  # Out of 1024 bits (32x32)
    templates_file: str = ""  # Optional relative or absolute path to JSON/NPZ bitmaps


@dataclass
class HandSlotConfig:
    """Geometry for one of the 4 hand card slots in the 2x2 grid."""
    grid_origin_xy: Tuple[float, float]
    grid_step_xy: Tuple[float, float]
    sp_origin_xy: Tuple[float, float]
    sp_step_x: float = 14.0
    sp_count_max: int = 6
    border_points: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class ButtonConfig:
    """Geometry for Pass (slot 4) or Special (slot 5) button."""
    border_points: List[Tuple[int, int]] = field(default_factory=list)
    roi: Tuple[int, int, int, int] = (0, 0, 10, 10)  # (x, y, w, h)


@dataclass
class HandConfig:
    """Left-side 2x2 hand + Pass/Special buttons configuration."""
    # Slot 0: top-left (enlarged/selected when cursor at slot 0)
    # Slot 1: top-right, Slot 2: bottom-left, Slot 3: bottom-right
    slots: List[HandSlotConfig] = field(default_factory=list)
    pass_button: ButtonConfig = field(default_factory=ButtonConfig)
    special_button: ButtonConfig = field(default_factory=ButtonConfig)
    sample_radius: int = 2
    latch_stable_frames: int = 2
    cursor_v_threshold: float = 195.0
    # Card 8x8 cell Lab centroids: empty, normal, special
    card_palette_lab: Dict[str, List[float]] = field(default_factory=dict)
    # Bright orange SP cost pip HSV bounds (OpenCV H:0-179, S:0-255, V:0-255)
    sp_pip_hsv_low: Tuple[int, int, int] = (8, 130, 150)
    sp_pip_hsv_high: Tuple[int, int, int] = (28, 255, 255)
    # Special button active glow thresholds (mean S and mean V in special_button.roi)
    special_active_min_s: float = 130.0
    special_active_min_v: float = 185.0
    # Optional 6-slot neon-lime squid cursor anchor centers [(cx, cy), ...] for slots 0..5.
    # When non-empty, detect_cursor_slot uses squid pixel counting (zero button-color interference).
    cursor_squid_anchors: List[Tuple[int, int]] = field(default_factory=list)
    cursor_squid_radius: int = 30
    cursor_squid_min_pixels: int = 130
    cursor_squid_hsv_low: Tuple[int, int, int] = (30, 160, 190)
    cursor_squid_hsv_high: Tuple[int, int, int] = (46, 255, 255)


@dataclass
class SpGaugeConfig:
    """Bottom-left player available SP gauge (0~30 pips)."""
    pip_centers: List[Tuple[int, int]] = field(default_factory=list)
    sample_radius: int = 2
    active_hsv_low: Tuple[int, int, int] = (8, 120, 140)
    active_hsv_high: Tuple[int, int, int] = (32, 255, 255)


@dataclass
class BoardConfig:
    """Central 27x27 board grid, wall mask, color palette, and preview diff parameters."""
    origin_xy: Tuple[float, float] = (648.0, 108.0)  # Center of cell (0, 0)
    cell_step_xy: Tuple[float, float] = (32.0, 32.0)
    center_row: int = 13
    center_col: int = 13
    sample_radius: int = 2  # 5x5 tight center patch for 6-class tile classification
    preview_sample_radius: int = 6  # 13x13 stripe-invariant patch for preview diffing
    # 27x27 matrix: 1 = static wall (skip classification), 0 = playable cell
    wall_mask: List[List[int]] = field(default_factory=list)
    # 6-class CIE Lab centroids (OpenCV 8-bit Lab scale: L 0..255, a 0..255, b 0..255)
    palette_lab: Dict[str, List[float]] = field(default_factory=dict)
    # Weights for (L, a, b) channels in weighted Euclidean distance
    lab_weights: Tuple[float, float, float] = (0.7, 1.0, 1.0)
    # Consecutive clean TURN_HAND frames required to latch a new persistent_special cell
    special_latch_frames: int = 3
    # Collision-to-wall confirmation frames to clear persistent_special
    wall_clear_frames: int = 3
    # Stricter leaky-integrator latch threshold for cells sitting directly above a special tile
    # (rising flames periodically paint them orange / white -> must never latch from flicker)
    special_latch_frames_above_special: int = 15
    # Consecutive clean non-flame strong-rim frames to self-heal an unlatched special
    special_self_heal_frames: int = 12
    # Max NEW persistent_special latches per team per turn (1 card = 1 special cell)
    max_new_specials_per_turn: int = 1
    # Inconsistent-frame streak needed to clear a special that survived a turn boundary or sits
    # above a lit special (specials can never be overwritten; flame bursts last 2~4 frames)
    persistent_special_clear_frames: int = 45
    # Preview diff thresholds (Lab Euclidean distance against clean_board)
    diff_threshold: float = 22.0
    special_diff_threshold: float = 42.0
    preview_iou_threshold: float = 0.75


@dataclass
class MapConfig:
    """Complete 1080p calibration profile for a Tableturf map."""
    map_name: str = "default"
    resolution: Tuple[int, int] = (1920, 1080)
    board: BoardConfig = field(default_factory=BoardConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    sp_gauge: SpGaugeConfig = field(default_factory=SpGaugeConfig)
    phase_anchors: PhaseAnchorConfig = field(default_factory=PhaseAnchorConfig)
    turn_counter: TurnCounterConfig = field(default_factory=TurnCounterConfig)

    def wall_mask_array(self) -> np.ndarray:
        """Return (27, 27) bool numpy array where True means static wall."""
        if not self.board.wall_mask:
            return np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
        arr = np.asarray(self.board.wall_mask, dtype=np.uint8)
        if arr.shape != (BOARD_MAX_SIZE, BOARD_MAX_SIZE):
            raise ValueError(f"wall_mask must be (27, 27), got {arr.shape}")
        return arr != 0

    def board_palette_array(self) -> np.ndarray:
        """Return (6, 3) float32 array of Lab centroids in BoardCell enum order."""
        rows = [self.board.palette_lab[k] for k in BOARD_PALETTE_KEYS]
        return np.asarray(rows, dtype=np.float32)

    def card_palette_array(self) -> np.ndarray:
        """Return (3, 3) float32 array of Lab centroids in CardCell enum order."""
        rows = [self.hand.card_palette_lab[k] for k in CARD_PALETTE_KEYS]
        return np.asarray(rows, dtype=np.float32)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
        return p

    @classmethod
    def load(cls, path: str | Path) -> "MapConfig":
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict) -> "MapConfig":
        b_raw = raw.get("board", {})
        board = BoardConfig(
            origin_xy=tuple(b_raw.get("origin_xy", (648.0, 108.0))),
            cell_step_xy=tuple(b_raw.get("cell_step_xy", (32.0, 32.0))),
            center_row=int(b_raw.get("center_row", 13)),
            center_col=int(b_raw.get("center_col", 13)),
            sample_radius=int(b_raw.get("sample_radius", 2)),
            preview_sample_radius=int(b_raw.get("preview_sample_radius", 6)),
            wall_mask=b_raw.get("wall_mask", []),
            palette_lab=b_raw.get("palette_lab", _default_board_palette_lab()),
            lab_weights=tuple(b_raw.get("lab_weights", (0.7, 1.0, 1.0))),
            special_latch_frames=int(b_raw.get("special_latch_frames", 3)),
            wall_clear_frames=int(b_raw.get("wall_clear_frames", 3)),
            special_latch_frames_above_special=int(
                b_raw.get("special_latch_frames_above_special", 15)
            ),
            special_self_heal_frames=int(b_raw.get("special_self_heal_frames", 12)),
            max_new_specials_per_turn=int(b_raw.get("max_new_specials_per_turn", 1)),
            persistent_special_clear_frames=int(b_raw.get("persistent_special_clear_frames", 45)),
            diff_threshold=float(b_raw.get("diff_threshold", 22.0)),
            special_diff_threshold=float(b_raw.get("special_diff_threshold", 42.0)),
            preview_iou_threshold=float(b_raw.get("preview_iou_threshold", 0.75)),
        )

        h_raw = raw.get("hand", {})
        slots = [
            HandSlotConfig(
                grid_origin_xy=tuple(s["grid_origin_xy"]),
                grid_step_xy=tuple(s["grid_step_xy"]),
                sp_origin_xy=tuple(s["sp_origin_xy"]),
                sp_step_x=float(s.get("sp_step_x", 14.0)),
                sp_count_max=int(s.get("sp_count_max", 6)),
                border_points=[tuple(pt) for pt in s.get("border_points", [])],
            )
            for s in h_raw.get("slots", [])
        ]
        pass_raw = h_raw.get("pass_button", {})
        spec_raw = h_raw.get("special_button", {})
        hand = HandConfig(
            slots=slots,
            pass_button=ButtonConfig(
                border_points=[tuple(pt) for pt in pass_raw.get("border_points", [])],
                roi=tuple(pass_raw.get("roi", (0, 0, 10, 10))),
            ),
            special_button=ButtonConfig(
                border_points=[tuple(pt) for pt in spec_raw.get("border_points", [])],
                roi=tuple(spec_raw.get("roi", (0, 0, 10, 10))),
            ),
            sample_radius=int(h_raw.get("sample_radius", 2)),
            latch_stable_frames=int(h_raw.get("latch_stable_frames", 2)),
            cursor_v_threshold=float(h_raw.get("cursor_v_threshold", 195.0)),
            card_palette_lab=h_raw.get("card_palette_lab", _default_card_palette_lab()),
            sp_pip_hsv_low=tuple(h_raw.get("sp_pip_hsv_low", (8, 130, 150))),
            sp_pip_hsv_high=tuple(h_raw.get("sp_pip_hsv_high", (28, 255, 255))),
            special_active_min_s=float(h_raw.get("special_active_min_s", 130.0)),
            special_active_min_v=float(h_raw.get("special_active_min_v", 185.0)),
            cursor_squid_anchors=[tuple(pt) for pt in h_raw.get("cursor_squid_anchors", [])],
            cursor_squid_radius=int(h_raw.get("cursor_squid_radius", 30)),
            cursor_squid_min_pixels=int(h_raw.get("cursor_squid_min_pixels", 130)),
            cursor_squid_hsv_low=tuple(h_raw.get("cursor_squid_hsv_low", (30, 160, 190))),
            cursor_squid_hsv_high=tuple(h_raw.get("cursor_squid_hsv_high", (46, 255, 255))),
        )

        sp_raw = raw.get("sp_gauge", {})
        sp_gauge = SpGaugeConfig(
            pip_centers=[tuple(pt) for pt in sp_raw.get("pip_centers", [])],
            sample_radius=int(sp_raw.get("sample_radius", 2)),
            active_hsv_low=tuple(sp_raw.get("active_hsv_low", (8, 120, 140))),
            active_hsv_high=tuple(sp_raw.get("active_hsv_high", (32, 255, 255))),
        )

        pa_raw = raw.get("phase_anchors", {})
        def _parse_anchors(items: list) -> List[AnchorCheck]:
            return [
                AnchorCheck(
                    xy=tuple(a["xy"]),
                    target_lab=tuple(a["target_lab"]),
                    tolerance=float(a.get("tolerance", 18.0)),
                    sample_radius=int(a.get("sample_radius", 2)),
                )
                for a in items
            ]

        phase_anchors = PhaseAnchorConfig(
            debounce_frames=int(pa_raw.get("debounce_frames", 3)),
            mulligan=_parse_anchors(pa_raw.get("mulligan", [])),
            result_skip=_parse_anchors(pa_raw.get("result_skip", [])),
            turn_hand=_parse_anchors(pa_raw.get("turn_hand", [])),
            turn_board=_parse_anchors(pa_raw.get("turn_board", [])),
        )

        tc_raw = raw.get("turn_counter", {})
        turn_counter = TurnCounterConfig(
            roi=tuple(tc_raw.get("roi", (88, 52, 64, 64))),
            binary_threshold=int(tc_raw.get("binary_threshold", 180)),
            invert=bool(tc_raw.get("invert", False)),
            max_hamming_distance=int(tc_raw.get("max_hamming_distance", 180)),
            templates_file=str(tc_raw.get("templates_file", "")),
        )

        return cls(
            map_name=str(raw.get("map_name", "default")),
            resolution=tuple(raw.get("resolution", (1920, 1080))),
            board=board,
            hand=hand,
            sp_gauge=sp_gauge,
            phase_anchors=phase_anchors,
            turn_counter=turn_counter,
        )


def _default_board_palette_lab() -> Dict[str, List[float]]:
    """Default OpenCV 8-bit CIE Lab centroids for Color Lock mode (Yellow vs Blue-Purple)."""
    return {
        "wall": [30.0, 128.0, 128.0],           # Dark gray / black wall
        "empty": [78.0, 128.0, 126.0],          # Mid-dark slate empty tile
        "my_normal": [225.0, 118.0, 205.0],     # Bright yellow (Color Lock)
        "my_special": [175.0, 168.0, 195.0],    # Vivid orange-yellow special tile
        "enemy_normal": [115.0, 145.0, 68.0],   # Blue-purple enemy tile
        "enemy_special": [155.0, 178.0, 92.0],  # Bright magenta-cyan/violet enemy special
    }


def _default_card_palette_lab() -> Dict[str, List[float]]:
    """Default OpenCV 8-bit CIE Lab centroids for 8x8 hand card preview cells."""
    return {
        "empty": [45.0, 128.0, 128.0],
        "normal": [225.0, 118.0, 205.0],
        "special": [175.0, 168.0, 195.0],
    }


def create_default_config(map_name: str = "default") -> MapConfig:
    """Create a complete 1920x1080 default template config ready for calibration."""
    # Default playable area: 9x26 centered in 27x27 (e.g. Main Street style), walls outside
    wall_mask = [[1 for _ in range(BOARD_MAX_SIZE)] for _ in range(BOARD_MAX_SIZE)]
    for r in range(1, 26):
        for c in range(9, 18):
            wall_mask[r][c] = 0

    # 2x2 hand slots on the left side of 1080p screen
    slots = [
        # Slot 0: Top-left (selected/enlarged state when entering TURN_HAND)
        HandSlotConfig(
            grid_origin_xy=(120.0, 250.0),
            grid_step_xy=(15.0, 15.0),
            sp_origin_xy=(115.0, 415.0),
            sp_step_x=16.0,
            border_points=[(90, 210), (265, 210), (90, 440), (265, 440)],
        ),
        # Slot 1: Top-right
        HandSlotConfig(
            grid_origin_xy=(320.0, 260.0),
            grid_step_xy=(14.0, 14.0),
            sp_origin_xy=(315.0, 410.0),
            sp_step_x=15.0,
            border_points=[(295, 225), (455, 225), (295, 435), (455, 435)],
        ),
        # Slot 2: Bottom-left
        HandSlotConfig(
            grid_origin_xy=(125.0, 505.0),
            grid_step_xy=(14.0, 14.0),
            sp_origin_xy=(120.0, 655.0),
            sp_step_x=15.0,
            border_points=[(100, 470), (260, 470), (100, 680), (260, 680)],
        ),
        # Slot 3: Bottom-right
        HandSlotConfig(
            grid_origin_xy=(320.0, 505.0),
            grid_step_xy=(14.0, 14.0),
            sp_origin_xy=(315.0, 655.0),
            sp_step_x=15.0,
            border_points=[(295, 470), (455, 470), (295, 680), (455, 680)],
        ),
    ]

    pass_btn = ButtonConfig(
        border_points=[(105, 725), (255, 725), (105, 795), (255, 795)],
        roi=(115, 735, 130, 50),
    )
    special_btn = ButtonConfig(
        border_points=[(295, 725), (450, 725), (295, 795), (450, 795)],
        roi=(305, 735, 135, 50),
    )

    # Bottom-left SP gauge (e.g. 2 rows x 10 pips or 1 row x 15 pips; default 15 pips)
    sp_pips = [(105 + i * 24, 880) for i in range(15)]

    return MapConfig(
        map_name=map_name,
        resolution=(1920, 1080),
        board=BoardConfig(
            origin_xy=(648.0, 108.0),
            cell_step_xy=(32.0, 32.0),
            center_row=13,
            center_col=13,
            sample_radius=2,
            wall_mask=wall_mask,
            palette_lab=_default_board_palette_lab(),
        ),
        hand=HandConfig(
            slots=slots,
            pass_button=pass_btn,
            special_button=special_btn,
            card_palette_lab=_default_card_palette_lab(),
        ),
        sp_gauge=SpGaugeConfig(pip_centers=sp_pips),
        phase_anchors=PhaseAnchorConfig(debounce_frames=3),
        turn_counter=TurnCounterConfig(),
    )
