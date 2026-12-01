"""Python ctypes bridge to the platform-independent C99 Tableturf Core (V2-03 §5).

Loads libtableturf_core.dll/.so/.dylib, mirrors AI_WeightsConfig_t & AI_Decision_t,
supports hot weight injection, and exports tuned weights to a C99 header for STM32 Flash.
"""

from __future__ import annotations

import ctypes
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Union

import numpy as np

from protocol import PACKET_SIZE, PREVIEW_NONE, TableturfStatePacket


class AIActionType(IntEnum):
    NONE = 0
    PLACE = 1
    PASS = 2
    MULLIGAN_KEEP = 3
    MULLIGAN_REDRAW = 4


class CtrlState(IntEnum):
    """Two-stage visual closed-loop FSM states (mirrors core/tableturf_fsm.h)."""

    IDLE = 0
    WAIT_SPECIAL_ACK = 1
    EXEC_MACRO = 2
    WAIT_SETTLE = 3
    VISUAL_VERIFY = 4
    WAIT_NEXT_TURN = 5


class AIEnemyMode(IntEnum):
    """Opponent modeling regime (mirrors AI_EnemyMode_e in core/tableturf_types.h)."""

    UNKNOWN_PASSERBY = 0
    OFFICIAL_NPC = 1
    MIRROR = 2


class AINpcStyle(IntEnum):
    """Official NPC tactical style (mirrors AI_NpcStyle_e in core/tableturf_types.h)."""

    BALANCE = 0
    AGGRESSIVE = 1
    ACCUMULATE_SPECIAL = 2


TT_ROM_CARD_COUNT = 266
TT_ROM_NPC_COUNT = 30
TT_ROM_NO_SP_POS = 0xFF
TT_ROM_NPC_UNKNOWN = 0xFF
TT_ROM_CARD_INVALID = 0xFFFF
TT_ROM_MIRROR_NPC_IDX = 18

TT_FEAT_REAL_ENEMY_THREATS = 1 << 0
TT_FEAT_BILATERAL_ENDGAME = 1 << 1
TT_FEAT_PASSERBY_WORSTCASE = 1 << 2
TT_FEAT_EXP_MAP_TOPO = 1 << 3
TT_FEAT_PHASE1_DEFAULT = TT_FEAT_REAL_ENEMY_THREATS | TT_FEAT_BILATERAL_ENDGAME
TT_FEAT_NONE_EXPLICIT = 1 << 31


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
        ("w_frontier", ctypes.c_int32),
        ("w_territory", ctypes.c_int32),
        ("p_enemy_sp", ctypes.c_int32),
        ("w_sp_anchor", ctypes.c_int32),
        ("w_enemy_overwrite", ctypes.c_int32),
        ("w_big_card", ctypes.c_int32),
        ("w_mobility", ctypes.c_int32),
        ("w_adversarial", ctypes.c_int32),
        ("p_sp_waste", ctypes.c_int32),
        ("w_nnue", ctypes.c_int32),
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
        ("frontier_score", ctypes.c_int32),
        ("territory_score", ctypes.c_int32),
        ("enemy_sp_penalty", ctypes.c_int32),
        ("sp_anchor_score", ctypes.c_int32),
        ("ply1_score", ctypes.c_int32),
        ("ply2_score", ctypes.c_int32),
        ("mobility_score", ctypes.c_int32),
        ("adversarial_score", ctypes.c_int32),
        ("nnue_score", ctypes.c_int32),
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


_HALGetTickFn = ctypes.CFUNCTYPE(ctypes.c_uint32)
_HALPushBtnFn = ctypes.CFUNCTYPE(
    ctypes.c_bool, ctypes.c_uint16, ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint16
)
_HALIsQueueEmptyFn = ctypes.CFUNCTYPE(ctypes.c_bool)
_HALClearQueueFn = ctypes.CFUNCTYPE(None)
_HALOnLogFn = ctypes.CFUNCTYPE(None, ctypes.c_char_p)


class _CHAL(ctypes.Structure):
    _fields_ = [
        ("get_tick_ms", _HALGetTickFn),
        ("push_btn", _HALPushBtnFn),
        ("is_queue_empty", _HALIsQueueEmptyFn),
        ("clear_queue", _HALClearQueueFn),
        ("on_log", _HALOnLogFn),
    ]


_FSM_MAX_RELOCATE_HISTORY = 4
_FSM_MAX_REJECTED_MOVES = 8


class _CFSMRejectedMove(ctypes.Structure):
    _fields_ = [
        ("card_slot", ctypes.c_uint8),
        ("rotation", ctypes.c_uint8),
        ("use_sp", ctypes.c_uint8),
        ("reserved", ctypes.c_uint8),
        ("anchor_row", ctypes.c_int8),
        ("anchor_col", ctypes.c_int8),
        ("pad", ctypes.c_uint8 * 2),
    ]


class _CFSMTimingConfig(ctypes.Structure):
    _fields_ = [
        ("btn_hold_ms", ctypes.c_uint16),
        ("btn_release_ms", ctypes.c_uint16),
        ("ui_menu_wait_ms", ctypes.c_uint16),
        ("settle_wait_ms", ctypes.c_uint16),
        ("preview_timeout_ms", ctypes.c_uint16),
        ("special_ack_timeout_ms", ctypes.c_uint16),
        ("next_turn_timeout_ms", ctypes.c_uint32),
        ("modal_cooldown_ms", ctypes.c_uint16),
        ("max_verify_retries", ctypes.c_uint8),
        ("max_relocate_retries", ctypes.c_uint8),
    ]


class _CRomCard(ctypes.Structure):
    _fields_ = [
        ("norm_mask", ctypes.c_uint64),
        ("sp_pos", ctypes.c_uint8),
        ("sp_cost", ctypes.c_uint8),
        ("cell_count", ctypes.c_uint8),
        ("reach", ctypes.c_uint8),
        ("card_number", ctypes.c_uint16),
    ]


class _CRomNpc(ctypes.Structure):
    _fields_ = [
        ("card_indices", ctypes.c_uint16 * 15),
        ("npc_order", ctypes.c_uint8),
        ("lv3_ai_style", ctypes.c_uint8),
    ]


class _COwnDeckContext(ctypes.Structure):
    _fields_ = [
        ("valid", ctypes.c_uint8),
        ("card_indices", ctypes.c_uint16 * 15),
        ("played_mask", ctypes.c_uint16),
        ("hand_mask", ctypes.c_uint16),
    ]


class _CEnemyDeckBelief(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint8),
        ("official_npc_idx", ctypes.c_uint8),
        ("ai_style_prior", ctypes.c_uint8),
        ("aggression_est", ctypes.c_uint8),
        ("played_mask", ctypes.c_uint16),
        ("obs_turns", ctypes.c_uint8),
        ("obs_avg_cells_x10", ctypes.c_uint8),
        ("obs_heavy_12c_cnt", ctypes.c_uint8),
        ("obs_micro_5c_cnt", ctypes.c_uint8),
        ("obs_nosp_3sp_cnt", ctypes.c_uint8),
        ("obs_max_reach", ctypes.c_uint8),
        ("obs_sp_attacks_used", ctypes.c_uint8),
    ]


class _CSearchBudget(ctypes.Structure):
    _fields_ = [
        ("rollout_budget", ctypes.c_uint16),
        ("time_limit_ms", ctypes.c_uint16),
        ("top_k", ctypes.c_uint8),
        ("halving_keep_k", ctypes.c_uint8),
        ("reserved_mode", ctypes.c_uint8),
        ("feature_flags", ctypes.c_uint32),
        ("rng_seed", ctypes.c_uint32),
    ]


class _CMatchContext(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("own_deck", _COwnDeckContext),
        ("enemy_belief", _CEnemyDeckBelief),
        ("budget", _CSearchBudget),
    ]


class _CFSM(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_int),
        ("hal", _CHAL),
        ("timing", _CFSMTimingConfig),
        ("weights", ctypes.POINTER(_CWeightsConfig)),
        ("active_decision", _CDecision),
        ("active_turn", ctypes.c_uint8),
        ("baseline_seq", ctypes.c_uint16),
        ("state_enter_ms", ctypes.c_uint32),
        ("preview_none_since_ms", ctypes.c_uint32),
        ("last_modal_action_ms", ctypes.c_uint32),
        ("verify_retries", ctypes.c_uint8),
        ("relocate_retries", ctypes.c_uint8),
        ("est_anchor_row", ctypes.c_int8),
        ("est_anchor_col", ctypes.c_int8),
        ("relocate_hist_r", ctypes.c_int8 * _FSM_MAX_RELOCATE_HISTORY),
        ("relocate_hist_c", ctypes.c_int8 * _FSM_MAX_RELOCATE_HISTORY),
        ("preview_none_tracking", ctypes.c_bool),
        ("rejected_turn", ctypes.c_uint8),
        ("rejected_count", ctypes.c_uint8),
        ("rejected_moves", _CFSMRejectedMove * _FSM_MAX_REJECTED_MOVES),
        ("match_ctx", ctypes.POINTER(_CMatchContext)),
    ]


# ---------------------------------------------------------------------------
# Pythonic Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class StageWeights:
    w_area: int = 125
    w_sp_gain: int = 480
    w_near_sp: int = 65
    w_advance: int = 45
    w_block: int = 45
    p_sp_unit: int = 1800
    p_dead_hole_1: int = 420
    p_dead_hole_2: int = 200
    pass_threshold: int = -220
    w_frontier: int = 75
    w_territory: int = 85
    p_enemy_sp: int = 650
    w_sp_anchor: int = 60
    w_enemy_overwrite: int = 40
    w_big_card: int = 28
    w_mobility: int = 0
    w_adversarial: int = 0
    p_sp_waste: int = 0
    w_nnue: int = 0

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
            int(self.w_frontier),
            int(self.w_territory),
            int(self.p_enemy_sp),
            int(self.w_sp_anchor),
            int(self.w_enemy_overwrite),
            int(self.w_big_card),
            int(self.w_mobility),
            int(self.w_adversarial),
            int(self.p_sp_waste),
            int(self.w_nnue),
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
            w_frontier=int(c_obj.w_frontier),
            w_territory=int(c_obj.w_territory),
            p_enemy_sp=int(c_obj.p_enemy_sp),
            w_sp_anchor=int(c_obj.w_sp_anchor),
            w_enemy_overwrite=int(c_obj.w_enemy_overwrite),
            w_big_card=int(c_obj.w_big_card),
            w_mobility=int(c_obj.w_mobility),
            w_adversarial=int(c_obj.w_adversarial),
            p_sp_waste=int(c_obj.p_sp_waste),
            w_nnue=int(c_obj.w_nnue),
        )


@dataclass
class WeightsConfig:
    stages: List[StageWeights] = field(
        default_factory=lambda: [StageWeights(), StageWeights(), StageWeights()]
    )
    ply2_discount_pct: int = 45
    beam_width: int = 8
    mulligan_min_total_cells: int = 40
    mulligan_max_total_cells: int = 99
    mulligan_min_big_cards: int = 1
    mulligan_max_big_cards: int = 4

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
        valid_fields = set(StageWeights.__dataclass_fields__.keys())
        stages = [
            StageWeights(**{k: int(v) for k, v in s.items() if k in valid_fields})
            for s in raw["stages"]
        ]
        return cls(
            stages=stages,
            ply2_discount_pct=int(raw.get("ply2_discount_pct", 45)),
            beam_width=int(raw.get("beam_width", 8)),
            mulligan_min_total_cells=int(raw.get("mulligan_min_total_cells", 40)),
            mulligan_max_total_cells=int(raw.get("mulligan_max_total_cells", 99)),
            mulligan_min_big_cards=int(raw.get("mulligan_min_big_cards", 1)),
            mulligan_max_big_cards=int(raw.get("mulligan_max_big_cards", 4)),
        )

    def to_c_header(self, symbol_name: str = "g_tuned_ai_weights") -> str:
        """Render a valid C99 header snippet ready to compile into STM32 Flash (V2-03 §5.3)."""
        lines = [
            "/* Auto-generated by platform/pc/py_bridge.py — DO NOT EDIT MANUALLY */",
            "#ifndef TABLETURF_DEFAULT_WEIGHTS_H",
            "#define TABLETURF_DEFAULT_WEIGHTS_H",
            "",
            '#include "tableturf_types.h"',
            "",
            "#define TT_DEFAULT_AI_WEIGHTS_INIT { \\",
            "    .stages = { \\",
        ]
        for i, st in enumerate(self.stages):
            comma = "," if i < 2 else ""
            lines.extend([
                "        { \\",
                f"            .w_area            = {int(st.w_area)}, \\",
                f"            .w_sp_gain         = {int(st.w_sp_gain)}, \\",
                f"            .w_near_sp         = {int(st.w_near_sp)}, \\",
                f"            .w_advance         = {int(st.w_advance)}, \\",
                f"            .w_block           = {int(st.w_block)}, \\",
                f"            .p_sp_unit         = {int(st.p_sp_unit)}, \\",
                f"            .p_dead_hole_1     = {int(st.p_dead_hole_1)}, \\",
                f"            .p_dead_hole_2     = {int(st.p_dead_hole_2)}, \\",
                f"            .pass_threshold    = {int(st.pass_threshold)}, \\",
                f"            .w_frontier        = {int(st.w_frontier)}, \\",
                f"            .w_territory       = {int(st.w_territory)}, \\",
                f"            .p_enemy_sp        = {int(st.p_enemy_sp)}, \\",
                f"            .w_sp_anchor       = {int(st.w_sp_anchor)}, \\",
                f"            .w_enemy_overwrite = {int(st.w_enemy_overwrite)}, \\",
                f"            .w_big_card        = {int(st.w_big_card)}, \\",
                f"            .w_mobility        = {int(st.w_mobility)}, \\",
                f"            .w_adversarial     = {int(st.w_adversarial)}, \\",
                f"            .p_sp_waste        = {int(st.p_sp_waste)}, \\",
                f"            .w_nnue            = {int(st.w_nnue)} \\",
                f"        }}{comma} \\",
            ])
        lines.extend([
            "    }, \\",
            f"    .ply2_discount_pct        = {int(self.ply2_discount_pct)}, \\",
            f"    .beam_width               = {int(self.beam_width)}, \\",
            f"    .mulligan_min_total_cells = {int(self.mulligan_min_total_cells)}, \\",
            f"    .mulligan_max_total_cells = {int(self.mulligan_max_total_cells)}, \\",
            f"    .mulligan_min_big_cards   = {int(self.mulligan_min_big_cards)}, \\",
            f"    .mulligan_max_big_cards   = {int(self.mulligan_max_big_cards)} \\",
            "}",
            "",
            "#ifdef TT_DEFINE_GLOBAL_DEFAULT_WEIGHTS",
            "const AI_WeightsConfig_t g_default_ai_weights = TT_DEFAULT_AI_WEIGHTS_INIT;",
            "#else",
            f"static const AI_WeightsConfig_t {symbol_name} = TT_DEFAULT_AI_WEIGHTS_INIT;",
            "#endif",
            "",
            "#endif /* TABLETURF_DEFAULT_WEIGHTS_H */",
            "",
        ])
        return "\n".join(lines)

    def export_c_header(self, path: str | Path, symbol_name: str = "g_tuned_ai_weights") -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_c_header(symbol_name=symbol_name).encode("utf-8"))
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
    frontier_score: int = 0
    territory_score: int = 0
    enemy_sp_penalty: int = 0
    sp_anchor_score: int = 0
    ply1_score: int = 0
    ply2_score: int = 0
    mobility_score: int = 0
    adversarial_score: int = 0
    nnue_score: int = 0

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
            frontier_score=int(c_obj.frontier_score),
            territory_score=int(c_obj.territory_score),
            enemy_sp_penalty=int(c_obj.enemy_sp_penalty),
            sp_anchor_score=int(c_obj.sp_anchor_score),
            ply1_score=int(c_obj.ply1_score),
            ply2_score=int(c_obj.ply2_score),
            mobility_score=int(c_obj.mobility_score),
            adversarial_score=int(c_obj.adversarial_score),
            nnue_score=int(c_obj.nnue_score),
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


@dataclass
class RomCard:
    norm_mask: int
    sp_pos: int
    sp_cost: int
    cell_count: int
    reach: int
    card_number: int

    @classmethod
    def from_c(cls, c_obj: _CRomCard) -> "RomCard":
        return cls(
            norm_mask=int(c_obj.norm_mask),
            sp_pos=int(c_obj.sp_pos),
            sp_cost=int(c_obj.sp_cost),
            cell_count=int(c_obj.cell_count),
            reach=int(c_obj.reach),
            card_number=int(c_obj.card_number),
        )


@dataclass
class RomNpc:
    card_indices: tuple[int, ...]
    npc_order: int
    lv3_ai_style: AINpcStyle

    @classmethod
    def from_c(cls, c_obj: _CRomNpc) -> "RomNpc":
        return cls(
            card_indices=tuple(int(c_obj.card_indices[i]) for i in range(15)),
            npc_order=int(c_obj.npc_order),
            lv3_ai_style=AINpcStyle(int(c_obj.lv3_ai_style)),
        )


@dataclass
class OwnDeckContext:
    valid: bool = False
    card_indices: List[int] = field(default_factory=lambda: [TT_ROM_CARD_INVALID] * 15)
    played_mask: int = 0
    hand_mask: int = 0

    def to_c(self) -> _COwnDeckContext:
        arr = (ctypes.c_uint16 * 15)()
        for i in range(15):
            val = int(self.card_indices[i]) if i < len(self.card_indices) else TT_ROM_CARD_INVALID
            arr[i] = val & 0xFFFF
        return _COwnDeckContext(
            1 if self.valid else 0,
            arr,
            int(self.played_mask) & 0x7FFF,
            int(self.hand_mask) & 0x7FFF,
        )


@dataclass
class EnemyDeckBelief:
    mode: int = int(AIEnemyMode.UNKNOWN_PASSERBY)
    official_npc_idx: int = TT_ROM_NPC_UNKNOWN
    ai_style_prior: int = int(AINpcStyle.BALANCE)
    aggression_est: int = 50
    played_mask: int = 0
    obs_turns: int = 0
    obs_avg_cells_x10: int = 0
    obs_heavy_12c_cnt: int = 0
    obs_micro_5c_cnt: int = 0
    obs_nosp_3sp_cnt: int = 0
    obs_max_reach: int = 0
    obs_sp_attacks_used: int = 0

    def to_c(self) -> _CEnemyDeckBelief:
        return _CEnemyDeckBelief(
            int(self.mode) & 0xFF,
            int(self.official_npc_idx) & 0xFF,
            int(self.ai_style_prior) & 0xFF,
            min(100, max(0, int(self.aggression_est))) & 0xFF,
            int(self.played_mask) & 0x7FFF,
            min(255, max(0, int(self.obs_turns))) & 0xFF,
            min(255, max(0, int(self.obs_avg_cells_x10))) & 0xFF,
            min(255, max(0, int(self.obs_heavy_12c_cnt))) & 0xFF,
            min(255, max(0, int(self.obs_micro_5c_cnt))) & 0xFF,
            min(255, max(0, int(self.obs_nosp_3sp_cnt))) & 0xFF,
            min(255, max(0, int(self.obs_max_reach))) & 0xFF,
            min(255, max(0, int(self.obs_sp_attacks_used))) & 0xFF,
        )


@dataclass
class SearchBudget:
    rollout_budget: int = 0
    time_limit_ms: int = 0
    top_k: int = 0
    halving_keep_k: int = 0
    reserved_mode: int = 0
    feature_flags: int = 0
    rng_seed: int = 0

    def to_c(self) -> _CSearchBudget:
        return _CSearchBudget(
            int(self.rollout_budget) & 0xFFFF,
            int(self.time_limit_ms) & 0xFFFF,
            int(self.top_k) & 0xFF,
            int(self.halving_keep_k) & 0xFF,
            int(self.reserved_mode) & 0xFF,
            int(self.feature_flags) & 0xFFFFFFFF,
            int(self.rng_seed) & 0xFFFFFFFF,
        )


@dataclass
class MatchContext:
    own_deck: OwnDeckContext = field(default_factory=OwnDeckContext)
    enemy_belief: EnemyDeckBelief = field(default_factory=EnemyDeckBelief)
    budget: SearchBudget = field(default_factory=SearchBudget)

    def to_c(self) -> _CMatchContext:
        return _CMatchContext(
            ctypes.sizeof(_CMatchContext),
            self.own_deck.to_c(),
            self.enemy_belief.to_c(),
            self.budget.to_c(),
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
        c_ctx_size = int(self._lib.Tableturf_AI_MatchContextSize())
        py_ctx_size = ctypes.sizeof(_CMatchContext)
        if c_ctx_size != py_ctx_size:
            raise RuntimeError(
                f"ABI mismatch: C sizeof(AI_MatchContext_t)={c_ctx_size} != ctypes {py_ctx_size}"
            )

    def _bind_signatures(self) -> None:
        lib = self._lib

        lib.Tableturf_CRC16_CCITT.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.Tableturf_CRC16_CCITT.restype = ctypes.c_uint16

        lib.Tableturf_ValidatePacket.argtypes = [ctypes.c_char_p]
        lib.Tableturf_ValidatePacket.restype = ctypes.c_bool

        lib.Tableturf_AI_GetDefaultWeights.argtypes = []
        lib.Tableturf_AI_GetDefaultWeights.restype = ctypes.POINTER(_CWeightsConfig)

        lib.Tableturf_AI_MatchContextSize.argtypes = []
        lib.Tableturf_AI_MatchContextSize.restype = ctypes.c_size_t

        lib.Tableturf_AI_InitMatchContext.argtypes = [ctypes.POINTER(_CMatchContext)]
        lib.Tableturf_AI_InitMatchContext.restype = None

        lib.Tableturf_AI_GetRomCard.argtypes = [ctypes.c_uint16]
        lib.Tableturf_AI_GetRomCard.restype = ctypes.POINTER(_CRomCard)

        lib.Tableturf_AI_GetRomNpc.argtypes = [ctypes.c_uint8]
        lib.Tableturf_AI_GetRomNpc.restype = ctypes.POINTER(_CRomNpc)

        lib.Tableturf_AI_GetRomCatalogCrc32.argtypes = []
        lib.Tableturf_AI_GetRomCatalogCrc32.restype = ctypes.c_uint32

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

        lib.Tableturf_AI_ComputeBestMoveEx.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(_CWeightsConfig),
            ctypes.POINTER(_CMatchContext),
        ]
        lib.Tableturf_AI_ComputeBestMoveEx.restype = _CDecision

        lib.Tableturf_AI_ComputeTopMoves.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(_CWeightsConfig),
            ctypes.POINTER(_CDecision),
            ctypes.c_int32,
        ]
        lib.Tableturf_AI_ComputeTopMoves.restype = ctypes.c_int32

        lib.Tableturf_AI_ComputeTopMovesEx.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(_CWeightsConfig),
            ctypes.POINTER(_CMatchContext),
            ctypes.POINTER(_CDecision),
            ctypes.c_int32,
        ]
        lib.Tableturf_AI_ComputeTopMovesEx.restype = ctypes.c_int32

        lib.Tableturf_FSM_GetDefaultTiming.argtypes = [ctypes.POINTER(_CFSMTimingConfig)]
        lib.Tableturf_FSM_GetDefaultTiming.restype = None

        lib.Tableturf_FSM_Init.argtypes = [
            ctypes.POINTER(_CFSM),
            ctypes.POINTER(_CHAL),
            ctypes.POINTER(_CWeightsConfig),
            ctypes.POINTER(_CFSMTimingConfig),
        ]
        lib.Tableturf_FSM_Init.restype = None

        lib.Tableturf_FSM_SetMatchContext.argtypes = [
            ctypes.POINTER(_CFSM),
            ctypes.POINTER(_CMatchContext),
        ]
        lib.Tableturf_FSM_SetMatchContext.restype = None

        lib.Tableturf_FSM_Reset.argtypes = [ctypes.POINTER(_CFSM)]
        lib.Tableturf_FSM_Reset.restype = None

        lib.Tableturf_FSM_Step.argtypes = [ctypes.POINTER(_CFSM), ctypes.c_char_p]
        lib.Tableturf_FSM_Step.restype = None

        lib.Tableturf_FSM_NotifyMoveRejected.argtypes = [ctypes.POINTER(_CFSM)]
        lib.Tableturf_FSM_NotifyMoveRejected.restype = None

        lib.Tableturf_NNUE_EvaluateFeatures.argtypes = [
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_uint8,
        ]
        lib.Tableturf_NNUE_EvaluateFeatures.restype = ctypes.c_int32

        lib.Tableturf_NNUE_ExtractFeatures.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int16),
        ]
        lib.Tableturf_NNUE_ExtractFeatures.restype = None

        lib.Tableturf_NNUE_EvaluateState.argtypes = [ctypes.c_char_p]
        lib.Tableturf_NNUE_EvaluateState.restype = ctypes.c_int32

    def crc16_ccitt(self, data: bytes) -> int:
        return int(self._lib.Tableturf_CRC16_CCITT(data, len(data)))

    def validate_packet(self, packet: Union[TableturfStatePacket, bytes, bytearray]) -> bool:
        raw = _ensure_packet_bytes(packet)
        return bool(self._lib.Tableturf_ValidatePacket(raw))

    def get_default_weights(self) -> WeightsConfig:
        ptr = self._lib.Tableturf_AI_GetDefaultWeights()
        return WeightsConfig.from_c(ptr.contents)

    def match_context_size(self) -> int:
        return int(self._lib.Tableturf_AI_MatchContextSize())

    def get_rom_catalog_crc32(self) -> int:
        return int(self._lib.Tableturf_AI_GetRomCatalogCrc32())

    def get_rom_card(self, card_idx: int) -> Optional[RomCard]:
        ptr = self._lib.Tableturf_AI_GetRomCard(int(card_idx))
        return RomCard.from_c(ptr.contents) if bool(ptr) else None

    def get_rom_npc(self, npc_idx: int) -> Optional[RomNpc]:
        ptr = self._lib.Tableturf_AI_GetRomNpc(int(npc_idx))
        return RomNpc.from_c(ptr.contents) if bool(ptr) else None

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
        match_ctx: Optional[MatchContext] = None,
    ) -> AIDecision:
        raw = _ensure_packet_bytes(packet)
        if weights is not None:
            c_w = weights.to_c()
            w_ptr = ctypes.byref(c_w)
        else:
            w_ptr = None
        if match_ctx is not None:
            c_ctx = match_ctx.to_c()
            ctx_ptr = ctypes.byref(c_ctx)
        else:
            ctx_ptr = None
        c_dec = self._lib.Tableturf_AI_ComputeBestMoveEx(raw, w_ptr, ctx_ptr)
        return AIDecision.from_c(c_dec)

    def compute_top_moves(
        self,
        packet: Union[TableturfStatePacket, bytes, bytearray],
        weights: Optional[WeightsConfig] = None,
        max_moves: int = 4,
        match_ctx: Optional[MatchContext] = None,
    ) -> List[AIDecision]:
        if max_moves <= 0:
            return []
        raw = _ensure_packet_bytes(packet)
        if weights is not None:
            c_w = weights.to_c()
            w_ptr = ctypes.byref(c_w)
        else:
            w_ptr = None
        if match_ctx is not None:
            c_ctx = match_ctx.to_c()
            ctx_ptr = ctypes.byref(c_ctx)
        else:
            ctx_ptr = None

        out_arr = (_CDecision * max_moves)()
        n = int(self._lib.Tableturf_AI_ComputeTopMovesEx(raw, w_ptr, ctx_ptr, out_arr, int(max_moves)))
        return [AIDecision.from_c(out_arr[i]) for i in range(max(0, min(n, max_moves)))]

    def extract_nnue_features(
        self, packet: Union[TableturfStatePacket, bytes, bytearray]
    ) -> np.ndarray:
        raw = _ensure_packet_bytes(packet)
        arr = (ctypes.c_int16 * 64)()
        self._lib.Tableturf_NNUE_ExtractFeatures(raw, arr)
        return np.ctypeslib.as_array(arr).copy()

    def evaluate_nnue_features(self, features: Union[Sequence[int], np.ndarray], turn_left: int) -> int:
        feat_arr = np.ascontiguousarray(features, dtype=np.int16)
        if feat_arr.shape != (64,):
            raise ValueError(f"Expected 64 NNUE features, got {feat_arr.shape}")
        ptr = feat_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
        return int(self._lib.Tableturf_NNUE_EvaluateFeatures(ptr, int(turn_left) & 0xFF))

    def evaluate_nnue_state(self, packet: Union[TableturfStatePacket, bytes, bytearray]) -> int:
        raw = _ensure_packet_bytes(packet)
        return int(self._lib.Tableturf_NNUE_EvaluateState(raw))


@dataclass
class FSMTimingConfig:
    """Timing parameters for core/tableturf_fsm.c (mirrors FSM_TimingConfig_t)."""

    btn_hold_ms: int = 40
    btn_release_ms: int = 48
    ui_menu_wait_ms: int = 120
    settle_wait_ms: int = 150
    preview_timeout_ms: int = 300
    special_ack_timeout_ms: int = 800
    next_turn_timeout_ms: int = 8000
    modal_cooldown_ms: int = 500
    max_verify_retries: int = 5
    max_relocate_retries: int = 3

    @classmethod
    def for_capture_card(cls) -> "FSMTimingConfig":
        """Recommended defaults for real Switch + USB HDMI capture card closed-loop play."""
        return cls(
            btn_hold_ms=48,
            btn_release_ms=56,
            ui_menu_wait_ms=180,
            settle_wait_ms=220,
            preview_timeout_ms=600,
            special_ack_timeout_ms=1000,
            next_turn_timeout_ms=10000,
            modal_cooldown_ms=700,
            max_verify_retries=6,
            max_relocate_retries=3,
        )

    def to_c(self) -> _CFSMTimingConfig:
        return _CFSMTimingConfig(
            int(self.btn_hold_ms),
            int(self.btn_release_ms),
            int(self.ui_menu_wait_ms),
            int(self.settle_wait_ms),
            int(self.preview_timeout_ms),
            int(self.special_ack_timeout_ms),
            int(self.next_turn_timeout_ms),
            int(self.modal_cooldown_ms),
            int(self.max_verify_retries),
            int(self.max_relocate_retries),
        )


class TableturfCoreFSM:
    """Python ctypes wrapper driving the exact C99 Tableturf_FSM_t state machine."""

    def __init__(
        self,
        bridge: TableturfCoreBridge,
        *,
        push_btn: Callable[[int, int, int, int], bool],
        is_queue_empty: Callable[[], bool],
        clear_queue: Callable[[], None],
        get_tick_ms: Optional[Callable[[], int]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        weights: Optional[WeightsConfig] = None,
        timing: Optional[FSMTimingConfig] = None,
        match_ctx: Optional[MatchContext] = None,
    ) -> None:
        self._bridge = bridge
        self._lib = bridge._lib
        self.last_log: str = ""

        tick_fn = get_tick_ms or (lambda: int(time.monotonic_ns() // 1_000_000) & 0xFFFFFFFF)

        def _cb_tick() -> int:
            return int(tick_fn()) & 0xFFFFFFFF

        def _cb_push(btns: int, hat: int, hold_ms: int, rel_ms: int) -> bool:
            return bool(push_btn(int(btns), int(hat), int(hold_ms), int(rel_ms)))

        def _cb_empty() -> bool:
            return bool(is_queue_empty())

        def _cb_clear() -> None:
            clear_queue()

        def _cb_log(raw_msg: bytes) -> None:
            msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else ""
            self.last_log = msg
            if on_log is not None:
                on_log(msg)

        # Pin CFUNCTYPE trampolines for the lifetime of this FSM instance
        self._c_cb_tick = _HALGetTickFn(_cb_tick)
        self._c_cb_push = _HALPushBtnFn(_cb_push)
        self._c_cb_empty = _HALIsQueueEmptyFn(_cb_empty)
        self._c_cb_clear = _HALClearQueueFn(_cb_clear)
        self._c_cb_log = _HALOnLogFn(_cb_log)

        self._c_hal = _CHAL(
            self._c_cb_tick,
            self._c_cb_push,
            self._c_cb_empty,
            self._c_cb_clear,
            self._c_cb_log,
        )

        self._c_weights: Optional[_CWeightsConfig] = weights.to_c() if weights is not None else None
        w_ptr = ctypes.pointer(self._c_weights) if self._c_weights is not None else None

        self._c_timing: Optional[_CFSMTimingConfig] = timing.to_c() if timing is not None else None
        t_ptr = ctypes.byref(self._c_timing) if self._c_timing is not None else None

        self._c_fsm = _CFSM()
        self._lib.Tableturf_FSM_Init(ctypes.byref(self._c_fsm), ctypes.byref(self._c_hal), w_ptr, t_ptr)
        self._c_match_ctx: Optional[_CMatchContext] = None
        if match_ctx is not None:
            self.set_match_context(match_ctx)

    @property
    def state(self) -> CtrlState:
        return CtrlState(int(self._c_fsm.state))

    @property
    def active_decision(self) -> AIDecision:
        return AIDecision.from_c(self._c_fsm.active_decision)

    @property
    def active_turn(self) -> int:
        return int(self._c_fsm.active_turn)

    @property
    def verify_retries(self) -> int:
        return int(self._c_fsm.verify_retries)

    @property
    def relocate_retries(self) -> int:
        return int(self._c_fsm.relocate_retries)

    @property
    def rejected_count(self) -> int:
        return int(self._c_fsm.rejected_count)

    def notify_move_rejected(self) -> None:
        """Notify the C99 FSM that the active move triggered an on-screen rejection banner."""
        self._lib.Tableturf_FSM_NotifyMoveRejected(ctypes.byref(self._c_fsm))

    def set_weights(self, weights: Optional[WeightsConfig]) -> None:
        """Hot-swap the AI weights pointer used by the C99 FSM."""
        if weights is None:
            self._c_weights = None
            self._c_fsm.weights = ctypes.POINTER(_CWeightsConfig)()
        else:
            self._c_weights = weights.to_c()
            self._c_fsm.weights = ctypes.pointer(self._c_weights)

    def set_timing(self, timing: FSMTimingConfig) -> None:
        """Hot-swap the FSM button/verify timing configuration."""
        self._c_timing = timing.to_c()
        self._c_fsm.timing = self._c_timing

    def set_match_context(self, match_ctx: Optional[MatchContext]) -> None:
        """Hot-swap the optional AI_MatchContext_t pointer used by the C99 FSM."""
        if match_ctx is None:
            self._c_match_ctx = None
            self._lib.Tableturf_FSM_SetMatchContext(ctypes.byref(self._c_fsm), None)
        else:
            self._c_match_ctx = match_ctx.to_c()
            self._lib.Tableturf_FSM_SetMatchContext(
                ctypes.byref(self._c_fsm), ctypes.byref(self._c_match_ctx)
            )

    def reset(self) -> None:
        """Reset C99 FSM to CTRL_IDLE and invoke HAL clear_queue()."""
        self._lib.Tableturf_FSM_Reset(ctypes.byref(self._c_fsm))

    def step(self, packet: Union[TableturfStatePacket, bytes, bytearray]) -> CtrlState:
        """Advance the C99 FSM by one tick using the latest 1016-byte state snapshot."""
        raw = _ensure_packet_bytes(packet)
        self._lib.Tableturf_FSM_Step(ctypes.byref(self._c_fsm), raw)
        return self.state
