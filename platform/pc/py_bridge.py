"""Python ctypes bridge to the platform-independent C99 Tableturf Core (V2-03 §5).

Loads libtableturf_core.dll/.so/.dylib, mirrors AI_WeightsConfig_t & AI_Decision_t,
supports hot weight injection, and exports tuned weights to a C99 header for STM32 Flash.
"""

from __future__ import annotations

import ctypes
import json
import sys
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import List, Optional, Sequence, Union

from protocol import PACKET_SIZE, PREVIEW_NONE, TableturfStatePacket


class AIActionType(IntEnum):
    NONE = 0
    PLACE = 1
    PASS = 2
    MULLIGAN_KEEP = 3
    MULLIGAN_REDRAW = 4


# ---------------------------------------------------------------------------
# ctypes Structures (exact layout match to core/tableturf_types.h)
# ---------------------------------------------------------------------------

class _CStageWeights(ctypes.Structure):
    _fields_ = [
        ("w_area", ctypes.c_int32),
        ("w_sp_gain", ctypes.c_int32),
        ("w_near_sp", ctypes.c_int32),
        ("w_advance", ctypes.c_int32),
        ("w_block", ctypes.c_int32),
        ("p_sp_unit", ctypes.c_int32),
        ("p_dead_hole_1", ctypes.c_int32),
        ("p_dead_hole_2", ctypes.c_int32),
        ("pass_threshold", ctypes.c_int32),
    ]


class _CWeightsConfig(ctypes.Structure):
    _fields_ = [
        ("stages", _CStageWeights * 3),
        ("ply2_discount_pct", ctypes.c_int32),
        ("beam_width", ctypes.c_int32),
        ("mulligan_min_total_cells", ctypes.c_int32),
        ("mulligan_max_total_cells", ctypes.c_int32),
        ("mulligan_min_big_cards", ctypes.c_int32),
        ("mulligan_max_big_cards", ctypes.c_int32),
    ]


class _CScoreBreakdown(ctypes.Structure):
    _fields_ = [
        ("area_score", ctypes.c_int32),
        ("sp_gain_score", ctypes.c_int32),
        ("near_sp_score", ctypes.c_int32),
        ("advance_score", ctypes.c_int32),
        ("block_score", ctypes.c_int32),
        ("sp_cost_penalty", ctypes.c_int32),
        ("dead_hole_penalty", ctypes.c_int32),
        ("ply1_score", ctypes.c_int32),
        ("ply2_score", ctypes.c_int32),
    ]


class _CDecision(ctypes.Structure):
    _fields_ = [
        ("action_type", ctypes.c_uint8),
        ("card_slot", ctypes.c_uint8),
        ("rotation", ctypes.c_uint8),
        ("use_sp", ctypes.c_uint8),
        ("anchor_row", ctypes.c_int8),
        ("anchor_col", ctypes.c_int8),
        ("reserved", ctypes.c_uint8 * 2),
        ("total_score", ctypes.c_int32),
        ("breakdown", _CScoreBreakdown),
    ]


# ---------------------------------------------------------------------------
# Pythonic Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class StageWeights:
    w_area: int = 120
    w_sp_gain: int = 520
    w_near_sp: int = 65
    w_advance: int = 60
    w_block: int = 40
    p_sp_unit: int = 1600
    p_dead_hole_1: int = 500
    p_dead_hole_2: int = 240
    pass_threshold: int = -150

    def to_c(self) -> _CStageWeights:
        return _CStageWeights(
            int(self.w_area),
            int(self.w_sp_gain),
            int(self.w_near_sp),
            int(self.w_advance),
            int(self.w_block),
            int(self.p_sp_unit),
            int(self.p_dead_hole_1),
            int(self.p_dead_hole_2),
            int(self.pass_threshold),
        )

    @classmethod
    def from_c(cls, c_obj: _CStageWeights) -> "StageWeights":
        return cls(
            w_area=int(c_obj.w_area),
            w_sp_gain=int(c_obj.w_sp_gain),
            w_near_sp=int(c_obj.w_near_sp),
            w_advance=int(c_obj.w_advance),
            w_block=int(c_obj.w_block),
            p_sp_unit=int(c_obj.p_sp_unit),
            p_dead_hole_1=int(c_obj.p_dead_hole_1),
            p_dead_hole_2=int(c_obj.p_dead_hole_2),
            pass_threshold=int(c_obj.pass_threshold),
        )


@dataclass
class WeightsConfig:
    stages: List[StageWeights] = field(
        default_factory=lambda: [StageWeights(), StageWeights(), StageWeights()]
    )
    ply2_discount_pct: int = 45
    beam_width: int = 4
    mulligan_min_total_cells: int = 30
    mulligan_max_total_cells: int = 54
    mulligan_min_big_cards: int = 1
    mulligan_max_big_cards: int = 3

    def __post_init__(self) -> None:
        if len(self.stages) != 3:
            raise ValueError(f"WeightsConfig.stages must have 3 elements, got {len(self.stages)}")

    def to_c(self) -> _CWeightsConfig:
        arr = (_CStageWeights * 3)(*(s.to_c() for s in self.stages))
        return _CWeightsConfig(
            arr,
            int(self.ply2_discount_pct),
            int(self.beam_width),
            int(self.mulligan_min_total_cells),
            int(self.mulligan_max_total_cells),
            int(self.mulligan_min_big_cards),
            int(self.mulligan_max_big_cards),
        )

    @classmethod
    def from_c(cls, c_obj: _CWeightsConfig) -> "WeightsConfig":
        return cls(
            stages=[StageWeights.from_c(c_obj.stages[i]) for i in range(3)],
            ply2_discount_pct=int(c_obj.ply2_discount_pct),
            beam_width=int(c_obj.beam_width),
            mulligan_min_total_cells=int(c_obj.mulligan_min_total_cells),
            mulligan_max_total_cells=int(c_obj.mulligan_max_total_cells),
            mulligan_min_big_cards=int(c_obj.mulligan_min_big_cards),
            mulligan_max_big_cards=int(c_obj.mulligan_max_big_cards),
        )

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "WeightsConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        stages = [StageWeights(**s) for s in raw["stages"]]
        return cls(
            stages=stages,
            ply2_discount_pct=int(raw.get("ply2_discount_pct", 45)),
            beam_width=int(raw.get("beam_width", 4)),
            mulligan_min_total_cells=int(raw.get("mulligan_min_total_cells", 30)),
            mulligan_max_total_cells=int(raw.get("mulligan_max_total_cells", 54)),
            mulligan_min_big_cards=int(raw.get("mulligan_min_big_cards", 1)),
            mulligan_max_big_cards=int(raw.get("mulligan_max_big_cards", 3)),
        )

    def to_c_header(self, symbol_name: str = "g_tuned_ai_weights") -> str:
        """Render a valid C99 header snippet ready to compile into STM32 Flash (V2-03 §5.3)."""
        stage_labels = [
            "Stage 0: Early game (turns 12..9)",
            "Stage 1: Mid game (turns 8..3)",
            "Stage 2: Late game (turns 2..1)",
        ]
        lines = [
            "/* Auto-generated by platform/pc/py_bridge.py — DO NOT EDIT MANUALLY */",
            "#ifndef TABLETURF_DEFAULT_WEIGHTS_H",
            "#define TABLETURF_DEFAULT_WEIGHTS_H",
            "",
            '#include "tableturf_types.h"',
            "",
            f"static const AI_WeightsConfig_t {symbol_name} = {{",
            "    .stages = {",
        ]
        for i, st in enumerate(self.stages):
            comma = "," if i < 2 else ""
            lines.extend([
                f"        /* {stage_labels[i]} */",
                "        {",
                f"            .w_area         = {int(st.w_area)},",
                f"            .w_sp_gain      = {int(st.w_sp_gain)},",
                f"            .w_near_sp      = {int(st.w_near_sp)},",
                f"            .w_advance      = {int(st.w_advance)},",
                f"            .w_block        = {int(st.w_block)},",
                f"            .p_sp_unit      = {int(st.p_sp_unit)},",
                f"            .p_dead_hole_1  = {int(st.p_dead_hole_1)},",
                f"            .p_dead_hole_2  = {int(st.p_dead_hole_2)},",
                f"            .pass_threshold = {int(st.pass_threshold)}",
                f"        }}{comma}",
            ])
        lines.extend([
            "    },",
            f"    .ply2_discount_pct        = {int(self.ply2_discount_pct)},",
            f"    .beam_width               = {int(self.beam_width)},",
            f"    .mulligan_min_total_cells = {int(self.mulligan_min_total_cells)},",
            f"    .mulligan_max_total_cells = {int(self.mulligan_max_total_cells)},",
            f"    .mulligan_min_big_cards   = {int(self.mulligan_min_big_cards)},",
            f"    .mulligan_max_big_cards   = {int(self.mulligan_max_big_cards)}",
            "};",
            "",
            "#endif /* TABLETURF_DEFAULT_WEIGHTS_H */",
            "",
        ])
        return "\n".join(lines)

    def export_c_header(self, path: str | Path, symbol_name: str = "g_tuned_ai_weights") -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_c_header(symbol_name=symbol_name), encoding="utf-8")
        return p


@dataclass
class ScoreBreakdown:
    area_score: int = 0
    sp_gain_score: int = 0
    near_sp_score: int = 0
    advance_score: int = 0
    block_score: int = 0
    sp_cost_penalty: int = 0
    dead_hole_penalty: int = 0
    ply1_score: int = 0
    ply2_score: int = 0

    @classmethod
    def from_c(cls, c_obj: _CScoreBreakdown) -> "ScoreBreakdown":
        return cls(
            area_score=int(c_obj.area_score),
            sp_gain_score=int(c_obj.sp_gain_score),
            near_sp_score=int(c_obj.near_sp_score),
            advance_score=int(c_obj.advance_score),
            block_score=int(c_obj.block_score),
            sp_cost_penalty=int(c_obj.sp_cost_penalty),
            dead_hole_penalty=int(c_obj.dead_hole_penalty),
            ply1_score=int(c_obj.ply1_score),
            ply2_score=int(c_obj.ply2_score),
        )


@dataclass
class AIDecision:
    action_type: AIActionType = AIActionType.NONE
    card_slot: int = 0
    rotation: int = 0
    use_sp: int = 0
    anchor_row: int = PREVIEW_NONE
    anchor_col: int = PREVIEW_NONE
    total_score: int = 0
    breakdown: ScoreBreakdown = field(default_factory=ScoreBreakdown)

    @classmethod
    def from_c(cls, c_obj: _CDecision) -> "AIDecision":
        return cls(
            action_type=AIActionType(int(c_obj.action_type)),
            card_slot=int(c_obj.card_slot),
            rotation=int(c_obj.rotation),
            use_sp=int(c_obj.use_sp),
            anchor_row=int(c_obj.anchor_row),
            anchor_col=int(c_obj.anchor_col),
            total_score=int(c_obj.total_score),
            breakdown=ScoreBreakdown.from_c(c_obj.breakdown),
        )


# ---------------------------------------------------------------------------
# Shared Library Loader & Bridge
# ---------------------------------------------------------------------------

def find_core_library(explicit_path: Optional[str | Path] = None) -> Path:
    """Locate libtableturf_core shared library across standard build locations."""
    if explicit_path:
        p = Path(explicit_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified core library not found: {p}")

    repo_root = Path(__file__).resolve().parent.parent.parent
    if sys.platform == "win32":
        names = ("libtableturf_core.dll", "tableturf_core.dll")
    elif sys.platform == "darwin":
        names = ("libtableturf_core.dylib",)
    else:
        names = ("libtableturf_core.so",)

    search_dirs = (
        repo_root / "build",
        repo_root / "build" / "Release",
        repo_root / "build" / "Debug",
        repo_root / "platform" / "pc" / "build",
    )
    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return cand

    raise FileNotFoundError(
        "Could not locate libtableturf_core shared library. Build it first with:\n"
        "  cmake -S platform/pc -B build -G Ninja && cmake --build build"
    )


def _ensure_packet_bytes(packet: Union[TableturfStatePacket, bytes, bytearray]) -> bytes:
    if isinstance(packet, TableturfStatePacket):
        return packet.pack()
    raw = bytes(packet)
    if len(raw) != PACKET_SIZE:
        raise ValueError(f"Expected {PACKET_SIZE}-byte packet, got {len(raw)}")
    return raw


class TableturfCoreBridge:
    """High-level Python interface to libtableturf_core.dll/.so."""

    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        self.lib_path = find_core_library(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        lib = self._lib

        lib.Tableturf_CRC16_CCITT.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.Tableturf_CRC16_CCITT.restype = ctypes.c_uint16

        lib.Tableturf_ValidatePacket.argtypes = [ctypes.c_char_p]
        lib.Tableturf_ValidatePacket.restype = ctypes.c_bool

        lib.Tableturf_AI_GetDefaultWeights.argtypes = []
        lib.Tableturf_AI_GetDefaultWeights.restype = ctypes.POINTER(_CWeightsConfig)

        lib.Tableturf_AI_IsPlacementLegal.argtypes = [
            ctypes.c_char_p,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.c_int8,
            ctypes.c_int8,
        ]
        lib.Tableturf_AI_IsPlacementLegal.restype = ctypes.c_bool

        lib.Tableturf_AI_ComputeBestMove.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(_CWeightsConfig),
        ]
        lib.Tableturf_AI_ComputeBestMove.restype = _CDecision

        lib.Tableturf_AI_ComputeTopMoves.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(_CWeightsConfig),
            ctypes.POINTER(_CDecision),
            ctypes.c_int32,
        ]
        lib.Tableturf_AI_ComputeTopMoves.restype = ctypes.c_int32

    def crc16_ccitt(self, data: bytes) -> int:
        return int(self._lib.Tableturf_CRC16_CCITT(data, len(data)))

    def validate_packet(self, packet: Union[TableturfStatePacket, bytes, bytearray]) -> bool:
        raw = _ensure_packet_bytes(packet)
        return bool(self._lib.Tableturf_ValidatePacket(raw))

    def get_default_weights(self) -> WeightsConfig:
        ptr = self._lib.Tableturf_AI_GetDefaultWeights()
        return WeightsConfig.from_c(ptr.contents)

    def is_placement_legal(
        self,
        packet: Union[TableturfStatePacket, bytes, bytearray],
        card_slot: int,
        rotation: int,
        use_sp: int,
        anchor_row: int,
        anchor_col: int,
    ) -> bool:
        raw = _ensure_packet_bytes(packet)
        return bool(
            self._lib.Tableturf_AI_IsPlacementLegal(
                raw,
                int(card_slot),
                int(rotation),
                int(use_sp),
                int(anchor_row),
                int(anchor_col),
            )
        )

    def compute_best_move(
        self,
        packet: Union[TableturfStatePacket, bytes, bytearray],
        weights: Optional[WeightsConfig] = None,
    ) -> AIDecision:
        raw = _ensure_packet_bytes(packet)
        if weights is not None:
            c_w = weights.to_c()
            w_ptr = ctypes.byref(c_w)
        else:
            w_ptr = None
        c_dec = self._lib.Tableturf_AI_ComputeBestMove(raw, w_ptr)
        return AIDecision.from_c(c_dec)

    def compute_top_moves(
        self,
        packet: Union[TableturfStatePacket, bytes, bytearray],
        weights: Optional[WeightsConfig] = None,
        max_moves: int = 4,
    ) -> List[AIDecision]:
        if max_moves <= 0:
            return []
        raw = _ensure_packet_bytes(packet)
        if weights is not None:
            c_w = weights.to_c()
            w_ptr = ctypes.byref(c_w)
        else:
            w_ptr = None

        out_arr = (_CDecision * max_moves)()
        n = int(self._lib.Tableturf_AI_ComputeTopMoves(raw, w_ptr, out_arr, int(max_moves)))
        return [AIDecision.from_c(out_arr[i]) for i in range(max(0, min(n, max_moves)))]
