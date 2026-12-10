"""Pure-NumPy Self-Play Generator & Quantization-Aware Trainer for STM32F407 L3-NNUE (V3.0).

Trains a flash-resident (11,484 B ROM, 0 B extra BSS) 64 -> 96 -> 48 -> 3 phase-blended
Clipped-ReLU network with C99 bit-exact integer parity, exported directly to
`core/nnue_weights.h`.

Usage:
    # 1) Generate multi-map/multi-deck/random-deck self-play training corpus:
    uv run python platform/pc/nnue_trainer.py --mode generate --games 6000 --workers 16 --seed 500000 --include-real-matches --out debug_output/nnue_train/gen0.npz

    # 2) Train & quantize to core/nnue_weights.h (zero PyTorch dependency):
    uv run python platform/pc/nnue_trainer.py --mode train --data debug_output/nnue_train/gen0.npz --epochs 50 --export-header core/nnue_weights.h

    # 3) Verify bit-exact parity between Python quantized eval and rebuilt C99 DLL:
    uv run python platform/pc/nnue_trainer.py --mode verify-parity --header core/nnue_weights.h

    # 4) Sweep stage blend weights w_nnue vs frozen V2.5 DLL:
    uv run python platform/pc/nnue_trainer.py --mode sweep-blend --games 72 --workers 8 --seed 5100000
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

_PC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PC_DIR.parent.parent
_CONFIGS_DIR = _PC_DIR / "configs"
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import (
    BOARD_MAX_SIZE,
    DECK_UNKNOWN,
    PACKET_SIZE,
    BoardCell,
    CardCell,
    DeckSummary,
    GamePhase,
    HandCardInfo,
    TableturfStatePacket,
)
from py_bridge import (
    AIActionType,
    AIEnemyMode,
    MatchContext,
    RolloutMode,
    TT_FEAT_PHASE1_DEFAULT,
    TableturfCoreBridge,
    WeightsConfig,
)
from tableturf_db import card_to_hand_info, load_official_db, stage_to_map_spec
import tuner_sim as ts
from vision.deck_config import DeckMapConfig
from vision.deck_tracker import (
    MatchDeckTracker,
    card_signature,
    resolve_live_enemy_identity,
    sync_tracker_match_context,
)
from vision.stage_catalog import get_default_stage_catalog
import winloss_report as wl

NNUE_INPUT_DIM = 64
NNUE_H1 = 96
NNUE_H2 = 48
NNUE_BUCKETS = 3
NNUE_Q_SCALE = 64


# ---------------------------------------------------------------------------
# Extended Map & Card Pools (Real Auto-Extracted Switch Maps + Random Decks)
# ---------------------------------------------------------------------------

def load_extended_maps() -> Dict[str, ts.MapSpec]:
    """Load all 6 arena maps, auto_16x16, and all 15 official Splatoon 3 stages."""
    maps = ts.build_arena_maps()
    auto_16 = ts._load_playable_mask_from_json(_CONFIGS_DIR / "map_config_lakefront_property.json")
    if auto_16 is not None and "auto_16x16" not in maps:
        rs, cs = np.where(auto_16)
        r_min, r_max = int(rs.min()), int(rs.max())
        c_min, c_max = int(cs.min()), int(cs.max())
        c_mid = (c_min + c_max) // 2
        spawn_r = max(r_min, r_max - 2)
        if not auto_16[spawn_r, c_mid]:
            cands = [(abs(int(r) - spawn_r) + abs(int(c) - c_mid), int(r), int(c)) for r, c in zip(rs, cs) if int(r) > (r_min + r_max) // 2]
            if cands:
                cands.sort()
                _, spawn_r, c_mid = cands[0]
        maps["auto_16x16"] = ts._make_map_spec("auto_16x16", auto_16, spawn_a=(spawn_r, c_mid))

    off_db_path = _CONFIGS_DIR / "tableturf_official_db.json"
    if off_db_path.is_file():
        db = load_official_db(off_db_path)
        for st in db.get("stages", []):
            code = str(st["code_name"])
            if code not in maps:
                maps[code] = stage_to_map_spec(st)
    return maps


def build_card_catalog() -> List[HandCardInfo]:
    """Collect deduplicated master card pool across official 266 cards + archetypes + titan_heavy."""
    pool = ts.build_deck_pool()
    pool["titan_heavy"] = ts.build_titan_heavy_deck()
    seen: set[Tuple[int, int, bytes]] = set()
    catalog: List[HandCardInfo] = []

    off_db_path = _CONFIGS_DIR / "tableturf_official_db.json"
    if off_db_path.is_file():
        db = load_official_db(off_db_path)
        for card_d in db.get("cards", []):
            card = card_to_hand_info(card_d)
            key = (int(card.sp_cost), int(card.cell_count), card.grid.tobytes())
            if key not in seen:
                seen.add(key)
                catalog.append(card)

    for cards in pool.values():
        for card in cards:
            key = (int(card.sp_cost), int(card.cell_count), card.grid.tobytes())
            if key not in seen:
                seen.add(key)
                catalog.append(copy.deepcopy(card))
    return catalog


def sample_balanced_deck(catalog: Sequence[HandCardInfo], rng: random.Random) -> List[HandCardInfo]:
    """Sample a realistic 15-card deck (micro + medium + heavy mix) from the catalog."""
    small = [i for i, c in enumerate(catalog) if c.cell_count <= 5]
    med = [i for i, c in enumerate(catalog) if 6 <= c.cell_count <= 9]
    big = [i for i, c in enumerate(catalog) if c.cell_count >= 10]
    chosen_idx: List[int] = []
    if len(small) >= 4 and len(med) >= 6 and len(big) >= 5:
        n_small = rng.randint(3, 5)
        n_big = rng.randint(3, 5)
        n_med = 15 - n_small - n_big
        chosen_idx.extend(rng.sample(small, min(n_small, len(small))))
        chosen_idx.extend(rng.sample(med, min(n_med, len(med))))
        chosen_idx.extend(rng.sample(big, min(n_big, len(big))))
    chosen_set = set(chosen_idx)
    while len(chosen_idx) < 15:
        idx = rng.randrange(len(catalog))
        if idx not in chosen_set:
            chosen_idx.append(idx)
            chosen_set.add(idx)
    return [copy.deepcopy(catalog[idx]) for idx in chosen_idx[:15]]


# ---------------------------------------------------------------------------
# Phase Blending & Exact C99 Integer Forward Pass Parity
# ---------------------------------------------------------------------------

def phase_blend_weights(turn_left: np.ndarray) -> np.ndarray:
    """Return integer blend weights shape (N, 3) summing to 16, matching tableturf_nnue.c."""
    t = np.asarray(turn_left, dtype=np.int32)
    pw = np.zeros((t.shape[0], 3), dtype=np.int32)
    m10 = t >= 10
    pw[m10] = [16, 0, 0]
    pw[t == 9] = [12, 4, 0]
    pw[t == 8] = [8, 8, 0]
    pw[t == 7] = [4, 12, 0]
    pw[t == 6] = [0, 16, 0]
    pw[t == 5] = [0, 12, 4]
    pw[t == 4] = [0, 8, 8]
    pw[t == 3] = [0, 4, 12]
    pw[t <= 2] = [0, 0, 16]
    return pw


def _c_div_trunc(num: np.ndarray, den: int) -> np.ndarray:
    """Exact C99 integer division (truncation toward zero) for positive den."""
    n = np.asarray(num, dtype=np.int64)
    return (np.sign(n) * (np.abs(n) // den)).astype(np.int32)


def nnue_forward_quantized_c_exact(
    features: np.ndarray,
    turn_left: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
) -> np.ndarray:
    """Execute exact int8/int32 C99 fixed-point forward pass (bit-identical to tableturf_nnue.c)."""
    x = np.asarray(features, dtype=np.int32)
    if x.ndim == 1:
        x = x[None, :]
        t_arr = np.asarray([int(turn_left)], dtype=np.int32)
        squeeze = True
    else:
        t_arr = np.asarray(turn_left, dtype=np.int32)
        squeeze = False

    acc1 = x @ w1.astype(np.int32).T + b1.astype(np.int32)[None, :]
    h1 = np.where(acc1 <= 0, 0, np.minimum(127, acc1 // NNUE_Q_SCALE)).astype(np.int32)

    acc2 = h1 @ w2.astype(np.int32).T + b2.astype(np.int32)[None, :]
    h2 = np.where(acc2 <= 0, 0, np.minimum(127, acc2 // NNUE_Q_SCALE)).astype(np.int32)

    out3 = h2 @ w3.astype(np.int32).T + b3.astype(np.int32)[None, :]
    pw = phase_blend_weights(t_arr)
    num = np.sum(out3.astype(np.int64) * pw.astype(np.int64), axis=1)
    blended = _c_div_trunc(num, 16)
    score = np.where(
        blended > 32768,
        4000,
        np.where(blended < -32768, -4000, _c_div_trunc(blended * 250, 1024)),
    )
    score = np.clip(score, -4000, 4000).astype(np.int32)
    return int(score[0]) if squeeze else score


def parse_nnue_header(header_path: Union[str, Path]) -> Tuple[np.ndarray, ...]:
    """Parse int8/int32 NNUE arrays back from core/nnue_weights.h for verification."""
    text = Path(header_path).read_text(encoding="utf-8")

    def _extract(name: str, dtype, shape: Tuple[int, ...]) -> np.ndarray:
        m = re.search(rf"{name}\[[^\]]+\](?:\[[^\]]+\])?\s*=\s*(\{{.*?\}});", text, re.S)
        if not m:
            raise ValueError(f"Could not find {name} in {header_path}")
        nums = [int(tok) for tok in re.findall(r"-?\d+", m.group(1))]
        if len(nums) == 1 and int(np.prod(shape)) > 1:
            return np.full(shape, nums[0], dtype=dtype)
        return np.array(nums, dtype=dtype).reshape(shape)

    w1 = _extract("g_nnue_w1", np.int8, (NNUE_H1, NNUE_INPUT_DIM))
    b1 = _extract("g_nnue_b1", np.int32, (NNUE_H1,))
    w2 = _extract("g_nnue_w2", np.int8, (NNUE_H2, NNUE_H1))
    b2 = _extract("g_nnue_b2", np.int32, (NNUE_H2,))
    w3 = _extract("g_nnue_w3", np.int8, (NNUE_BUCKETS, NNUE_H2))
    b3 = _extract("g_nnue_b3", np.int32, (NNUE_BUCKETS,))
    return w1, b1, w2, b2, w3, b3


def export_nnue_header(
    out_path: Union[str, Path],
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: np.ndarray,
) -> Path:
    """Format quantized int8/int32 arrays into ISO C99 header core/nnue_weights.h."""
    def _fmt_2d(name: str, ctype: str, arr: np.ndarray) -> List[str]:
        rows, cols = arr.shape
        out = [f"static const {ctype} {name}[{rows}][{cols}] = {{"]
        for r in range(rows):
            vals = ", ".join(str(int(v)) for v in arr[r])
            comma = "," if r < rows - 1 else ""
            out.append(f"    {{ {vals} }}{comma}")
        out.append("};")
        return out

    def _fmt_1d(name: str, ctype: str, arr: np.ndarray) -> List[str]:
        vals = ", ".join(str(int(v)) for v in arr)
        return [f"static const {ctype} {name}[{arr.shape[0]}] = {{ {vals} }};"]

    lines = [
        f"/* Auto-generated by platform/pc/nnue_trainer.py (input_dim={int(w1.shape[1])}) — DO NOT EDIT MANUALLY */",
        "#ifndef TABLETURF_NNUE_WEIGHTS_H",
        "#define TABLETURF_NNUE_WEIGHTS_H",
        "",
        "#include <stdint.h>",
        "",
    ]
    lines.extend(_fmt_2d("g_nnue_w1", "int8_t", w1))
    lines.append("")
    lines.extend(_fmt_1d("g_nnue_b1", "int32_t", b1))
    lines.append("")
    lines.extend(_fmt_2d("g_nnue_w2", "int8_t", w2))
    lines.append("")
    lines.extend(_fmt_1d("g_nnue_b2", "int32_t", b2))
    lines.append("")
    lines.extend(_fmt_2d("g_nnue_w3", "int8_t", w3))
    lines.append("")
    lines.extend(_fmt_1d("g_nnue_b3", "int32_t", b3))
    lines.extend(["", "#endif /* TABLETURF_NNUE_WEIGHTS_H */", ""])
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


# ---------------------------------------------------------------------------
# Parallel Diverse Self-Play Dataset Generator
# ---------------------------------------------------------------------------

_GEN_BRIDGE: Optional[TableturfCoreBridge] = None
_GEN_TEACHER: Optional[TableturfCoreBridge] = None
_GEN_MAPS: Optional[Dict[str, ts.MapSpec]] = None
_GEN_WEIGHTED_MAP_NAMES: Optional[List[str]] = None
_GEN_DECKS: Optional[Dict[str, List[HandCardInfo]]] = None
_GEN_OPT_DECKS: Optional[Dict[str, List[HandCardInfo]]] = None
_GEN_NPC_PRESETS: Optional[Dict[str, List[HandCardInfo]]] = None
_GEN_STAGE_NPCS: Optional[Dict[str, List[str]]] = None
_GEN_PRESET_KEYS: Optional[List[str]] = None
_GEN_CATALOG: Optional[List[HandCardInfo]] = None
_GEN_OFFICIAL_CARDS: Optional[List[HandCardInfo]] = None
_GEN_SIG_TO_NUM: Optional[Dict[Any, int]] = None
_GEN_OFFICIAL_NPCS: Optional[List[Tuple[int, str, str, str]]] = None
_GEN_CALIBRATED_NPCS: Optional[Dict[str, Tuple[WeightsConfig, float]]] = None
_GEN_SUITE: Optional[List[WeightsConfig]] = None


def _gen_worker_init(teacher_dll: str = "", calibrated_npc_json: str = "") -> None:
    global _GEN_BRIDGE, _GEN_TEACHER, _GEN_MAPS, _GEN_WEIGHTED_MAP_NAMES, _GEN_DECKS
    global _GEN_OPT_DECKS, _GEN_NPC_PRESETS, _GEN_STAGE_NPCS, _GEN_PRESET_KEYS
    global _GEN_CATALOG, _GEN_OFFICIAL_CARDS, _GEN_SIG_TO_NUM, _GEN_OFFICIAL_NPCS
    global _GEN_CALIBRATED_NPCS, _GEN_SUITE
    _GEN_BRIDGE = TableturfCoreBridge()
    if _GEN_BRIDGE.nnue_input_dim != NNUE_INPUT_DIM:
        raise RuntimeError(
            f"Expected V4.1 core nnue_input_dim={NNUE_INPUT_DIM}, got {_GEN_BRIDGE.nnue_input_dim}"
        )
    _GEN_TEACHER = TableturfCoreBridge(teacher_dll) if teacher_dll else _GEN_BRIDGE
    _GEN_MAPS = load_extended_maps()
    heavy_focus = {"WDiamond", "Cross", "Square", "SmallSquare", "IShape"}
    w_names: List[str] = []

    _GEN_DECKS = ts.build_deck_pool()
    _GEN_DECKS["titan_heavy"] = ts.build_titan_heavy_deck()
    _GEN_OPT_DECKS = {}
    _GEN_NPC_PRESETS = {}
    _GEN_STAGE_NPCS = {}
    _GEN_OFFICIAL_CARDS = []
    _GEN_SIG_TO_NUM = {}
    _GEN_OFFICIAL_NPCS = []

    off_db_path = _CONFIGS_DIR / "tableturf_official_db.json"
    opt_path = _CONFIGS_DIR / "optimal_decks.json"
    if off_db_path.is_file():
        db = load_official_db(off_db_path)
        for st in db.get("stages", []):
            m_name = str(st["code_name"])
            if m_name in _GEN_MAPS:
                w_names.extend([m_name] * (2 if m_name in heavy_focus else 1))
        by_num: Dict[int, HandCardInfo] = {}
        for c in sorted(db.get("cards", []), key=lambda x: int(x["number"])):
            num = int(c["number"])
            hc = card_to_hand_info(c)
            by_num[num] = hc
            _GEN_OFFICIAL_CARDS.append(hc)
            sig = card_signature(hc)
            if sig is not None:
                _GEN_SIG_TO_NUM[sig] = num
        for pname, cids in db.get("preset_decks", {}).items():
            if len(cids) == 15 and all(int(cid) in by_num for cid in cids):
                _GEN_NPC_PRESETS[str(pname)] = [copy.deepcopy(by_num[int(cid)]) for cid in cids]
        for pos_idx, npc in enumerate(db.get("npcs", [])):
            lv3_m = str(npc.get("lv3_map", ""))
            lv3_d = str(npc.get("lv3_deck", ""))
            ai3 = str(npc.get("lv3_ai_type") or npc["ai_types"][2])
            zname = str(npc.get("name_zh") or npc.get("name_en") or f"npc_{pos_idx}")
            if lv3_m and lv3_d in _GEN_NPC_PRESETS:
                _GEN_STAGE_NPCS.setdefault(lv3_m, []).append(lv3_d)
            if pos_idx != 18 and lv3_d in _GEN_NPC_PRESETS:
                _GEN_OFFICIAL_NPCS.append((pos_idx, lv3_d, zname, ai3))
        if opt_path.is_file():
            opt = json.loads(opt_path.read_text(encoding="utf-8"))
            u_ids = opt.get("universal_deck", {}).get("card_ids", [])
            if len(u_ids) == 15 and all(int(cid) in by_num for cid in u_ids):
                _GEN_OPT_DECKS["universal"] = [copy.deepcopy(by_num[int(cid)]) for cid in u_ids]
            for sp_k, sp_v in opt.get("specialist_decks", {}).items():
                s_ids = sp_v.get("card_ids", [])
                if len(s_ids) == 15 and all(int(cid) in by_num for cid in s_ids):
                    _GEN_OPT_DECKS[str(sp_k)] = [copy.deepcopy(by_num[int(cid)]) for cid in s_ids]

    if not w_names:
        w_names = sorted(_GEN_MAPS.keys())
    _GEN_WEIGHTED_MAP_NAMES = w_names
    _GEN_PRESET_KEYS = sorted(_GEN_NPC_PRESETS.keys())
    _GEN_CATALOG = build_card_catalog()
    _GEN_CALIBRATED_NPCS = (
        ts.load_calibrated_npc_weights(calibrated_npc_json) if calibrated_npc_json else None
    )
    _GEN_SUITE = list(ts.get_full_league_suite().values())


def _sample_official_266_deck(
    map_name: str,
    rng: random.Random,
    allow_stage_opt: bool = True,
) -> List[HandCardInfo]:
    assert _GEN_OPT_DECKS is not None and _GEN_NPC_PRESETS is not None
    assert _GEN_STAGE_NPCS is not None and _GEN_PRESET_KEYS is not None
    assert _GEN_OFFICIAL_CARDS is not None
    roll = rng.random()
    if allow_stage_opt and map_name in _GEN_OPT_DECKS and roll < 0.30:
        return [copy.deepcopy(c) for c in _GEN_OPT_DECKS[map_name]]
    if "universal" in _GEN_OPT_DECKS and roll < 0.45:
        return [copy.deepcopy(c) for c in _GEN_OPT_DECKS["universal"]]
    if _GEN_STAGE_NPCS.get(map_name) and roll < 0.62:
        dname = rng.choice(_GEN_STAGE_NPCS[map_name])
        return [copy.deepcopy(c) for c in _GEN_NPC_PRESETS[dname]]
    if _GEN_PRESET_KEYS and roll < 0.72:
        dname = rng.choice(_GEN_PRESET_KEYS)
        return [copy.deepcopy(c) for c in _GEN_NPC_PRESETS[dname]]
    return sample_balanced_deck(_GEN_OFFICIAL_CARDS, rng)


def _deck_card_nums(deck: Sequence[HandCardInfo]) -> List[int]:
    assert _GEN_SIG_TO_NUM is not None
    nums: List[int] = []
    for c in deck:
        sig = card_signature(c)
        if sig is not None and sig in _GEN_SIG_TO_NUM:
            nums.append(_GEN_SIG_TO_NUM[sig])
    return nums if len(nums) == 15 else []


def _sample_softmax_move(
    bridge: TableturfCoreBridge,
    pkt: TableturfStatePacket,
    w: WeightsConfig,
    rng: random.Random,
    temp: float,
    match_ctx: Optional[MatchContext] = None,
    k: int = 6,
):
    if temp > 0.0:
        topk = bridge.compute_top_moves(pkt, w, max_moves=k, match_ctx=match_ctx)
        if len(topk) >= 2:
            scores = np.array([m.total_score for m in topk], dtype=np.float64)
            probs = np.exp(np.clip((scores - scores[0]) / max(temp, 1.0), -20.0, 0.0))
            probs /= probs.sum()
            r = rng.random()
            acc = 0.0
            for idx, p in enumerate(probs):
                acc += float(p)
                if r <= acc:
                    return topk[idx]
            return topk[-1]
        if topk:
            return topk[0]
    return bridge.compute_best_move(pkt, w, match_ctx=match_ctx)


def _choose_exploratory_move(
    bridge: TableturfCoreBridge,
    pkt: TableturfStatePacket,
    w: WeightsConfig,
    rng: random.Random,
    explore_prob: float,
    temp: float,
    match_ctx: Optional[MatchContext] = None,
):
    if pkt.turn_left >= 4 and explore_prob > 0.0:
        stage_idx = 0 if pkt.turn_left >= 9 else (1 if pkt.turn_left >= 3 else 2)
        p_draw = rng.random()
        if p_draw < min(0.14, explore_prob):
            top12 = bridge.compute_top_moves(pkt, w, max_moves=12, match_ctx=match_ctx)
            if top12 and top12[0].breakdown.ply1_score >= w.stages[stage_idx].pass_threshold:
                best_by_slot: Dict[int, object] = {}
                for m in top12:
                    if m.card_slot not in best_by_slot:
                        best_by_slot[m.card_slot] = m
                if len(best_by_slot) >= 2:
                    return rng.choice(list(best_by_slot.values()))
        elif p_draw < explore_prob:
            top6 = bridge.compute_top_moves(pkt, w, max_moves=6, match_ctx=match_ctx)
            if len(top6) >= 2 and top6[0].breakdown.ply1_score >= w.stages[stage_idx].pass_threshold:
                scores = np.array([m.total_score for m in top6], dtype=np.float64)
                probs = np.exp(np.clip((scores - scores[0]) / max(temp, 1.0), -20.0, 0.0))
                probs /= probs.sum()
                r = rng.random()
                acc = 0.0
                for idx, p in enumerate(probs):
                    acc += float(p)
                    if r <= acc:
                        return top6[idx]
                return top6[-1]
    return bridge.compute_best_move(pkt, w, match_ctx=match_ctx)


def _gen_play_chunk(payload: Tuple[Optional[dict], int, int, int, float, float, int, bool, float]):
    """Play self-play / teacher-distilled games emitting 80-dim post-move + post-draw states."""
    assert _GEN_BRIDGE is not None and _GEN_TEACHER is not None
    assert _GEN_MAPS is not None and _GEN_WEIGHTED_MAP_NAMES is not None
    assert _GEN_OPT_DECKS is not None and _GEN_NPC_PRESETS is not None
    assert _GEN_OFFICIAL_CARDS is not None and _GEN_SUITE is not None
    w_chal_d, start_gid, num_games, base_seed, explore_prob, temp, teacher_budget, include_post_draw, sample_weight = payload
    w_chal = ts._weights_from_dict(w_chal_d) if w_chal_d is not None else _GEN_TEACHER.get_default_weights()

    feats_list: List[np.ndarray] = []
    turns_list: List[int] = []
    wins_list: List[float] = []
    margins_list: List[float] = []
    gids_list: List[int] = []
    t_wins_list: List[float] = []
    t_margins_list: List[float] = []
    t_valid_list: List[int] = []
    sw_list: List[float] = []

    for k in range(num_games):
        gid = start_gid + k
        rng = random.Random(base_seed + gid * 97)
        map_name = _GEN_WEIGHTED_MAP_NAMES[gid % len(_GEN_WEIGHTED_MAP_NAMES)]
        mspec = _GEN_MAPS[map_name]
        board = mspec.create_initial_board()
        r_sum, c_sum = mspec.r_sum, mspec.c_sum
        center_r, center_c = mspec.center_row, mspec.center_col

        m_roll = rng.random()
        npc_idx_a = 0xFF
        mode_a = int(AIEnemyMode.MIRROR)
        mode_b = int(AIEnemyMode.MIRROR)
        w_a, w_b = w_chal, w_chal
        side_b_is_npc = False
        npc_temp_b = 0.0
        emit_a, emit_b = True, True

        if m_roll < 0.75:
            base_deck = _sample_official_266_deck(map_name, rng)
            deck_a = [copy.deepcopy(c) for c in base_deck]
            deck_b = [copy.deepcopy(c) for c in base_deck]
            if teacher_budget == 0:
                opp_roll = rng.random()
                if opp_roll >= 0.90:
                    opp = rng.choice(_GEN_SUITE)
                    w_a, w_b = (w_chal, opp) if rng.random() < 0.5 else (opp, w_chal)
                elif opp_roll >= 0.70:
                    opp = ts.mutate_weights(w_chal, rng, scale=0.15)
                    w_a, w_b = (w_chal, opp) if rng.random() < 0.5 else (opp, w_chal)
        elif m_roll < 0.875 or not _GEN_OFFICIAL_NPCS:
            deck_a = _sample_official_266_deck(map_name, rng)
            deck_b = sample_balanced_deck(_GEN_OFFICIAL_CARDS, rng)
            mode_a = int(AIEnemyMode.UNKNOWN_PASSERBY)
            mode_b = int(AIEnemyMode.UNKNOWN_PASSERBY)
            if teacher_budget == 0:
                opp_roll = rng.random()
                if opp_roll >= 0.90:
                    opp = rng.choice(_GEN_SUITE)
                    w_a, w_b = (w_chal, opp) if rng.random() < 0.5 else (opp, w_chal)
                elif opp_roll >= 0.70:
                    opp = ts.mutate_weights(w_chal, rng, scale=0.15)
                    w_a, w_b = (w_chal, opp) if rng.random() < 0.5 else (opp, w_chal)
        else:
            deck_a = _sample_official_266_deck(map_name, rng)
            npc_idx_a, lv3_deck_key, _, ai_style = rng.choice(_GEN_OFFICIAL_NPCS)
            deck_b = [copy.deepcopy(c) for c in _GEN_NPC_PRESETS[lv3_deck_key]]
            mode_a = int(AIEnemyMode.OFFICIAL_NPC)
            mode_b = int(AIEnemyMode.UNKNOWN_PASSERBY)
            if _GEN_CALIBRATED_NPCS is not None:
                w_b, npc_temp_b = _GEN_CALIBRATED_NPCS.get(
                    ai_style, _GEN_CALIBRATED_NPCS["Balance"]
                )
                side_b_is_npc = True
                emit_b = False

        nums_a = _deck_card_nums(deck_a)
        nums_b = _deck_card_nums(deck_b)
        rng.shuffle(deck_a)
        rng.shuffle(deck_b)
        hand_a = [deck_a.pop() for _ in range(4)]
        hand_b = [deck_b.pop() for _ in range(4)]

        tracker_a = MatchDeckTracker(turn_debounce_frames=1, known_deck_numbers=nums_a or None)
        tracker_a.set_enemy_identity(mode_a, npc_idx_a)
        tracker_b = MatchDeckTracker(turn_debounce_frames=1, known_deck_numbers=nums_b or None)
        tracker_b.set_enemy_identity(mode_b, 0xFF)

        sp_a, sp_b = 0, 0
        act_coords: set[Tuple[int, int]] = set()

        for hand, deck, w_m, is_a, trk_m, br_m in (
            (hand_a, deck_a, w_a, True, tracker_a, _GEN_TEACHER),
            (hand_b, deck_b, w_b, False, tracker_b, _GEN_BRIDGE if side_b_is_npc else _GEN_TEACHER),
        ):
            b_m = board if is_a else ts._swap_board_perspective_bbox(board, r_sum, c_sum)
            trk_m.update(board=b_m, hand=hand, phase=GamePhase.MULLIGAN, turn_left=12)
            pkt_m = TableturfStatePacket(
                game_phase=GamePhase.MULLIGAN,
                turn_left=12,
                board_center_row=center_r,
                board_center_col=center_c,
                hand=hand,
                board=b_m,
            )
            dec_m = br_m.compute_best_move(pkt_m, w_m)
            if dec_m.action_type == AIActionType.MULLIGAN_REDRAW:
                deck.extend(hand)
                rng.shuffle(deck)
                hand[:] = [deck.pop() for _ in range(4)]

        # Items: [feat, rem_t, t_win, t_margin, t_valid]
        traj_a: List[List[Any]] = []
        traj_b: List[List[Any]] = []
        pending_post_a: Optional[int] = None
        pending_post_b: Optional[int] = None

        for turn_left in range(12, 0, -1):
            b_a = board
            b_b = ts._swap_board_perspective_bbox(board, r_sum, c_sum)

            ds_a = tracker_a.update(
                board=b_a, hand=hand_a, phase=GamePhase.TURN_HAND,
                turn_left=turn_left, observed_enemy_sp=sp_b,
            )
            pkt_a = TableturfStatePacket(
                seq_num=13 - turn_left,
                game_phase=GamePhase.TURN_HAND,
                turn_left=turn_left,
                my_sp=sp_a,
                cursor_slot=0,
                board_center_row=center_r,
                board_center_col=center_c,
                deck_info=ds_a,
                hand=hand_a,
                board=b_a,
            )
            ctx_a = tracker_a.build_match_context(
                feature_flags=TT_FEAT_PHASE1_DEFAULT,
                rollout_budget=(teacher_budget if (teacher_budget > 0 and turn_left >= 2) else 0),
                top_k=12,
                halving_keep_k=4,
                rollout_mode=int(RolloutMode.ALL_NNUE_D4),
                rng_seed=rng.getrandbits(32),
            )

            ds_b = tracker_b.update(
                board=b_b, hand=hand_b, phase=GamePhase.TURN_HAND,
                turn_left=turn_left, observed_enemy_sp=sp_a,
            )
            pkt_b = TableturfStatePacket(
                seq_num=13 - turn_left,
                game_phase=GamePhase.TURN_HAND,
                turn_left=turn_left,
                my_sp=sp_b,
                cursor_slot=0,
                board_center_row=center_r,
                board_center_col=center_c,
                deck_info=ds_b,
                hand=hand_b,
                board=b_b,
            )
            ctx_b = tracker_b.build_match_context(
                feature_flags=TT_FEAT_PHASE1_DEFAULT,
                rollout_budget=(
                    teacher_budget if (teacher_budget > 0 and turn_left >= 2 and not side_b_is_npc) else 0
                ),
                top_k=12,
                halving_keep_k=4,
                rollout_mode=int(RolloutMode.ALL_NNUE_D4),
                rng_seed=rng.getrandbits(32),
            )

            def _select_side(pkt_s, ctx_s, w_s, is_npc_s, npc_t_s, emit_s, traj_s, pending_idx):
                if teacher_budget > 0 and turn_left >= 2 and not is_npc_s:
                    dec_best, st = _GEN_TEACHER.compute_best_move_rollout_with_stats(
                        pkt_s, w_s, match_ctx=ctx_s, num_threads=1
                    )
                    has_v = bool(st is not None and st.games_run > 0)
                    vw = (float(st.value_sum) / (1000.0 * float(st.games_run))) if has_v else 0.5
                    vm = (float(st.diff_sum) / float(st.games_run)) if has_v else 0.0
                    if has_v and pending_idx is not None and emit_s:
                        traj_s[pending_idx][2] = vw
                        traj_s[pending_idx][3] = vm
                        traj_s[pending_idx][4] = 1
                    pending_idx = None
                    if emit_s and include_post_draw and turn_left <= 11:
                        feat4 = _GEN_BRIDGE.extract_nnue_features(pkt_s, match_ctx=ctx_s)
                        traj_s.append([feat4, turn_left, vw, vm, 1 if has_v else 0])
                    if turn_left >= 4 and explore_prob > 0.0 and rng.random() < explore_prob:
                        dec_out = _sample_softmax_move(
                            _GEN_TEACHER, pkt_s, w_s, rng, temp, match_ctx=ctx_s, k=6
                        )
                    elif dec_best is not None:
                        dec_out = dec_best
                    else:
                        dec_out = _GEN_TEACHER.compute_best_move(pkt_s, w_s, match_ctx=ctx_s)
                    return dec_out, pending_idx
                if is_npc_s:
                    dec_out = _sample_softmax_move(
                        _GEN_BRIDGE, pkt_s, w_s, rng, npc_t_s, match_ctx=ctx_s, k=6
                    )
                    return dec_out, None
                if emit_s and include_post_draw and turn_left <= 11:
                    feat4 = _GEN_BRIDGE.extract_nnue_features(pkt_s, match_ctx=ctx_s)
                    traj_s.append([feat4, turn_left, 0.5, 0.0, 0])
                dec_out = _choose_exploratory_move(
                    _GEN_TEACHER,
                    pkt_s,
                    w_s,
                    rng,
                    explore_prob if teacher_budget == 0 else 0.0,
                    temp,
                    match_ctx=ctx_s,
                )
                return dec_out, None

            dec_a, pending_post_a = _select_side(pkt_a, ctx_a, w_a, False, 0.0, emit_a, traj_a, pending_post_a)
            dec_b, pending_post_b = _select_side(pkt_b, ctx_b, w_b, side_b_is_npc, npc_temp_b, emit_b, traj_b, pending_post_b)

            cells_a: Dict[Tuple[int, int], bool] = {}
            cells_b: Dict[Tuple[int, int], bool] = {}
            size_a, size_b = 99, 99

            if dec_a.action_type == AIActionType.PLACE:
                ca = hand_a[dec_a.card_slot]
                size_a = int(ca.cell_count)
                if dec_a.use_sp and sp_a >= ca.sp_cost:
                    sp_a -= int(ca.sp_cost)
                for br, bc, is_sp in ts._extract_placed_cells(ca, dec_a.rotation, dec_a.anchor_row, dec_a.anchor_col):
                    if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE:
                        cells_a[(br, bc)] = is_sp
            else:
                sp_a = min(30, sp_a + 1)

            if dec_b.action_type == AIActionType.PLACE:
                cb = hand_b[dec_b.card_slot]
                size_b = int(cb.cell_count)
                if dec_b.use_sp and sp_b >= cb.sp_cost:
                    sp_b -= int(cb.sp_cost)
                for br_f, bc_f, is_sp in ts._extract_placed_cells(cb, dec_b.rotation, dec_b.anchor_row, dec_b.anchor_col):
                    br, bc = ts._unflip_coord_bbox(br_f, bc_f, r_sum, c_sum)
                    if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE:
                        cells_b[(br, bc)] = is_sp
            else:
                sp_b = min(30, sp_b + 1)

            sp_atk_a = bool(dec_a.action_type == AIActionType.PLACE and dec_a.use_sp)
            sp_atk_b = bool(dec_b.action_type == AIActionType.PLACE and dec_b.use_sp)
            for coord in set(cells_a.keys()) | set(cells_b.keys()):
                r, c = coord
                in_a = coord in cells_a
                in_b = coord in cells_b
                if in_a and not in_b:
                    board[r, c] = int(BoardCell.MY_SPECIAL if cells_a[coord] else BoardCell.MY_NORMAL)
                elif in_b and not in_a:
                    board[r, c] = int(BoardCell.ENEMY_SPECIAL if cells_b[coord] else BoardCell.ENEMY_NORMAL)
                else:
                    sta, stb = cells_a[coord], cells_b[coord]
                    if sta and stb:
                        board[r, c] = int(BoardCell.WALL)
                    elif sta:
                        board[r, c] = int(BoardCell.MY_SPECIAL)
                    elif stb:
                        board[r, c] = int(BoardCell.ENEMY_SPECIAL)
                    elif sp_atk_a and not sp_atk_b:
                        board[r, c] = int(BoardCell.MY_NORMAL)
                    elif sp_atk_b and not sp_atk_a:
                        board[r, c] = int(BoardCell.ENEMY_NORMAL)
                    elif size_a < size_b:
                        board[r, c] = int(BoardCell.MY_NORMAL)
                    elif size_b < size_a:
                        board[r, c] = int(BoardCell.ENEMY_NORMAL)
                    else:
                        board[r, c] = int(BoardCell.WALL)

            for r in range(BOARD_MAX_SIZE):
                for c in range(BOARD_MAX_SIZE):
                    cell = int(board[r, c])
                    if cell in (int(BoardCell.MY_SPECIAL), int(BoardCell.ENEMY_SPECIAL)):
                        if (r, c) not in act_coords and ts._is_8nb_filled(board, r, c):
                            act_coords.add((r, c))
                            if cell == int(BoardCell.MY_SPECIAL):
                                sp_a = min(30, sp_a + 1)
                            else:
                                sp_b = min(30, sp_b + 1)

            if turn_left >= 2:
                rem_t = turn_left - 1
                if emit_a:
                    hand_a_post = list(hand_a)
                    if dec_a.action_type in (AIActionType.PLACE, AIActionType.PASS):
                        c_used = copy.deepcopy(hand_a_post[dec_a.card_slot])
                        c_used.valid = False
                        hand_a_post[dec_a.card_slot] = c_used
                    pkt_a_post = TableturfStatePacket(
                        seq_num=13 - turn_left,
                        game_phase=GamePhase.TURN_HAND,
                        turn_left=rem_t,
                        my_sp=sp_a,
                        cursor_slot=0,
                        board_center_row=center_r,
                        board_center_col=center_c,
                        deck_info=ts._make_deck_summary(deck_a, enemy_sp=sp_b),
                        hand=hand_a_post,
                        board=board,
                    )
                    traj_a.append([_GEN_BRIDGE.extract_nnue_features(pkt_a_post, match_ctx=ctx_a), rem_t, 0.5, 0.0, 0])
                    pending_post_a = (len(traj_a) - 1) if teacher_budget > 0 else None
                if emit_b:
                    hand_b_post = list(hand_b)
                    if dec_b.action_type in (AIActionType.PLACE, AIActionType.PASS):
                        c_used = copy.deepcopy(hand_b_post[dec_b.card_slot])
                        c_used.valid = False
                        hand_b_post[dec_b.card_slot] = c_used
                    pkt_b_post = TableturfStatePacket(
                        seq_num=13 - turn_left,
                        game_phase=GamePhase.TURN_HAND,
                        turn_left=rem_t,
                        my_sp=sp_b,
                        cursor_slot=0,
                        board_center_row=center_r,
                        board_center_col=center_c,
                        deck_info=ts._make_deck_summary(deck_b, enemy_sp=sp_a),
                        hand=hand_b_post,
                        board=ts._swap_board_perspective_bbox(board, r_sum, c_sum),
                    )
                    traj_b.append([_GEN_BRIDGE.extract_nnue_features(pkt_b_post, match_ctx=ctx_b), rem_t, 0.5, 0.0, 0])
                    pending_post_b = (len(traj_b) - 1) if teacher_budget > 0 else None

            if dec_a.action_type in (AIActionType.PLACE, AIActionType.PASS) and deck_a:
                hand_a[dec_a.card_slot] = deck_a.pop()
            if dec_b.action_type in (AIActionType.PLACE, AIActionType.PASS) and deck_b:
                hand_b[dec_b.card_slot] = deck_b.pop()

        score_a = int(np.sum((board == int(BoardCell.MY_NORMAL)) | (board == int(BoardCell.MY_SPECIAL))))
        score_b = int(np.sum((board == int(BoardCell.ENEMY_NORMAL)) | (board == int(BoardCell.ENEMY_SPECIAL))))
        diff_a = float(score_a - score_b)
        win_a = 1.0 if diff_a > 0 else (0.5 if diff_a == 0 else 0.0)
        win_b = 1.0 - win_a
        diff_b = -diff_a

        for feat, tl, tw, tm, tv in traj_a:
            feats_list.append(feat); turns_list.append(tl)
            wins_list.append(win_a); margins_list.append(diff_a); gids_list.append(gid)
            t_wins_list.append(tw); t_margins_list.append(tm); t_valid_list.append(tv)
            sw_list.append(float(sample_weight))
        for feat, tl, tw, tm, tv in traj_b:
            feats_list.append(feat); turns_list.append(tl)
            wins_list.append(win_b); margins_list.append(diff_b); gids_list.append(gid)
            t_wins_list.append(tw); t_margins_list.append(tm); t_valid_list.append(tv)
            sw_list.append(float(sample_weight))

    return (
        np.vstack(feats_list).astype(np.int16),
        np.array(turns_list, dtype=np.uint8),
        np.array(wins_list, dtype=np.float32),
        np.array(margins_list, dtype=np.float32),
        np.array(gids_list, dtype=np.int32),
        np.array(t_wins_list, dtype=np.float32),
        np.array(t_margins_list, dtype=np.float32),
        np.array(t_valid_list, dtype=np.uint8),
        np.array(sw_list, dtype=np.float32),
    )


def _ingest_real_matches(
    bridge: TableturfCoreBridge,
    matches_dir: Path,
    start_gid: int,
    since: str = "20261208",
    real_weight: float = 1.5,
    repeat: int = 1,
) -> Optional[Tuple[np.ndarray, ...]]:
    """Extract unbiased Lv.3 post-move + post-draw states from settled debug_output/matches archives."""
    if not matches_dir.is_dir():
        return None
    if bridge.nnue_input_dim != NNUE_INPUT_DIM:
        raise RuntimeError(f"Expected core nnue_input_dim={NNUE_INPUT_DIM}, got {bridge.nnue_input_dim}")

    deck_cfg = DeckMapConfig.load(_CONFIGS_DIR / "map_decks.json")
    cat = get_default_stage_catalog()

    feats_list: List[np.ndarray] = []
    turns_list: List[int] = []
    wins_list: List[float] = []
    margins_list: List[float] = []
    gids_list: List[int] = []
    t_wins_list: List[float] = []
    t_margins_list: List[float] = []
    t_valid_list: List[int] = []
    sw_list: List[float] = []
    gid = start_gid
    matches_used = 0

    for mdir in sorted(matches_dir.iterdir()):
        if not mdir.is_dir():
            continue
        if since and mdir.name < f"match_{since}":
            continue
        pk_p = mdir / "packets.bin"
        meta_f = mdir / "meta.json"
        if not pk_p.is_file() or not meta_f.is_file():
            continue
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        if int(meta.get("npc_level") or 0) != 3:
            continue
        outcome = str(meta.get("outcome", "")).upper()
        if outcome not in ("WIN", "LOSE", "DRAW"):
            continue
        raw = pk_p.read_bytes()
        n_pkts = len(raw) // PACKET_SIZE
        if n_pkts <= 0:
            continue
        turn_pkts = wl._turn_packets(raw)
        if len(turn_pkts) < 10:
            continue

        if "our_score" in meta and "enemy_score" in meta:
            est_margin = float(int(meta["our_score"]) - int(meta["enemy_score"]))
        elif "my_score" in meta and "enemy_score" in meta:
            est_margin = float(int(meta["my_score"]) - int(meta["enemy_score"]))
        else:
            last_pkt = TableturfStatePacket.unpack(raw[(n_pkts - 1) * PACKET_SIZE : n_pkts * PACKET_SIZE])
            last_b = last_pkt.board
            my_f = int(np.sum((last_b == int(BoardCell.MY_NORMAL)) | (last_b == int(BoardCell.MY_SPECIAL))))
            en_f = int(np.sum((last_b == int(BoardCell.ENEMY_NORMAL)) | (last_b == int(BoardCell.ENEMY_SPECIAL))))
            est_margin = float(my_f - en_f)
        if outcome == "LOSE" and est_margin >= 0:
            est_margin = -12.0
        elif outcome == "WIN" and est_margin <= 0:
            est_margin = 12.0
        win_v = 1.0 if outcome == "WIN" else (0.5 if outcome == "DRAW" else 0.0)

        our_cards = deck_cfg.get_deck_card_numbers(int(meta.get("deck_slot") or 0))
        npc_name = str(meta.get("npc_name") or "").strip()
        tracker = MatchDeckTracker(turn_debounce_frames=1)
        sync_tracker_match_context(
            tracker,
            deck_cards=our_cards or None,
            npc_name=npc_name,
            catalog=cat,
        )

        match_items: List[Tuple[np.ndarray, int]] = []
        for tl in sorted(turn_pkts.keys(), reverse=True):
            pkt_t = copy.deepcopy(turn_pkts[tl])
            obs_esp = None if int(pkt_t.deck_info.enemy_sp) == DECK_UNKNOWN else int(pkt_t.deck_info.enemy_sp)
            ds = tracker.update(
                board=pkt_t.board,
                hand=pkt_t.hand,
                phase=GamePhase.TURN_HAND,
                turn_left=tl,
                observed_enemy_sp=obs_esp,
            )
            pkt_t.deck_info = ds
            ctx_t = tracker.build_match_context(feature_flags=TT_FEAT_PHASE1_DEFAULT)

            if tl <= 11:
                match_items.append((bridge.extract_nnue_features(pkt_t, match_ctx=ctx_t), tl))

            rem_t = tl - 1
            if rem_t not in turn_pkts:
                continue
            pkt_next = turn_pkts[rem_t]
            sig_t = [
                (bool(c.valid), int(c.cell_count), int(c.sp_cost), c.grid.tobytes())
                for c in pkt_t.hand
            ]
            sig_n = [
                (bool(c.valid), int(c.cell_count), int(c.sp_cost), c.grid.tobytes())
                for c in pkt_next.hand
            ]
            changed = [s for s in range(4) if sig_t[s] != sig_n[s]]
            if len(changed) > 1:
                continue
            played_slot = changed[0] if len(changed) == 1 else 0
            hand_post = [copy.deepcopy(c) for c in pkt_t.hand]
            hand_post[played_slot].valid = False
            pkt_post = copy.deepcopy(pkt_next)
            pkt_post.hand = hand_post
            match_items.append((bridge.extract_nnue_features(pkt_post, match_ctx=ctx_t), rem_t))

        if match_items:
            matches_used += 1
            for _ in range(max(1, repeat)):
                for feat, tl in match_items:
                    feats_list.append(feat); turns_list.append(tl)
                    wins_list.append(win_v); margins_list.append(est_margin); gids_list.append(gid)
                    t_wins_list.append(0.5); t_margins_list.append(0.0); t_valid_list.append(0)
                    sw_list.append(float(real_weight))
            gid += 1
    if not feats_list:
        return None
    print(f"    (parsed {matches_used} real matches since '{since or 'ALL'}')", flush=True)
    return (
        np.vstack(feats_list).astype(np.int16),
        np.array(turns_list, dtype=np.uint8),
        np.array(wins_list, dtype=np.float32),
        np.array(margins_list, dtype=np.float32),
        np.array(gids_list, dtype=np.int32),
        np.array(t_wins_list, dtype=np.float32),
        np.array(t_margins_list, dtype=np.float32),
        np.array(t_valid_list, dtype=np.uint8),
        np.array(sw_list, dtype=np.float32),
    )


def generate_dataset(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    weights = WeightsConfig.load_json(args.weights) if args.weights else None
    w_d = asdict(weights) if weights is not None else None
    workers = max(1, int(args.workers))
    n_games = int(args.games)
    teacher_budget = int(getattr(args, "teacher_budget", 0))
    include_post_draw = bool(getattr(args, "include_post_draw", False))
    sample_weight = float(getattr(args, "sample_weight", 1.0))
    teacher_dll = str(getattr(args, "teacher_dll", "") or "")
    calibrated_npc_json = str(getattr(args, "calibrated_npc_json", "") or "")

    all_x, all_t, all_w, all_m, all_g = [], [], [], [], []
    all_tw, all_tm, all_tv, all_sw = [], [], [], []
    if n_games > 0:
        chunk_size = max(1, (n_games + workers * 2 - 1) // (workers * 2))
        payloads = []
        cur = 0
        while cur < n_games:
            cnt = min(chunk_size, n_games - cur)
            payloads.append((
                w_d, cur, cnt, int(args.seed), float(args.explore_prob), float(args.temp),
                teacher_budget, include_post_draw, sample_weight,
            ))
            cur += cnt

        print(
            f"Generating {n_games} official-15 games on {workers} workers "
            f"(teacher_budget={teacher_budget}, teacher_dll={teacher_dll or 'self'}, post_draw={include_post_draw})...",
            flush=True,
        )
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_gen_worker_init,
            initargs=(teacher_dll, calibrated_npc_json),
        ) as pool:
            for done_idx, res in enumerate(pool.map(_gen_play_chunk, payloads), 1):
                all_x.append(res[0]); all_t.append(res[1]); all_w.append(res[2]); all_m.append(res[3]); all_g.append(res[4])
                all_tw.append(res[5]); all_tm.append(res[6]); all_tv.append(res[7]); all_sw.append(res[8])
                if done_idx % max(1, len(payloads) // 4) == 0 or done_idx == len(payloads):
                    tot_pos = sum(x.shape[0] for x in all_x)
                    print(f"  [{done_idx}/{len(payloads)}] {tot_pos} positions collected ({time.perf_counter()-t0:.1f}s)", flush=True)

    if args.include_real_matches:
        br = TableturfCoreBridge()
        real = _ingest_real_matches(
            br,
            _REPO_ROOT / "debug_output" / "matches",
            start_gid=n_games + 100000,
            since=str(getattr(args, "real_since", "20261208")),
            real_weight=float(getattr(args, "real_weight", 1.5)),
            repeat=1,
        )
        if real is not None:
            all_x.append(real[0]); all_t.append(real[1]); all_w.append(real[2]); all_m.append(real[3]); all_g.append(real[4])
            all_tw.append(real[5]); all_tm.append(real[6]); all_tv.append(real[7]); all_sw.append(real[8])
            print(f"  + Ingested {real[0].shape[0]} real Switch replay positions (w={getattr(args, 'real_weight', 1.5)})", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    X = np.concatenate(all_x, axis=0)
    T = np.concatenate(all_t, axis=0)
    W = np.concatenate(all_w, axis=0)
    M = np.concatenate(all_m, axis=0)
    G = np.concatenate(all_g, axis=0)
    TW = np.concatenate(all_tw, axis=0)
    TM = np.concatenate(all_tm, axis=0)
    TV = np.concatenate(all_tv, axis=0)
    SW = np.concatenate(all_sw, axis=0)
    np.savez_compressed(
        out_path,
        features=X, turn_left=T, y_win=W, y_margin=M, game_id=G,
        teacher_win=TW, teacher_margin=TM, teacher_valid=TV, sample_weight=SW,
    )
    dt = time.perf_counter() - t0
    n_t = int(np.sum(TV > 0))
    print(f"Saved {X.shape[0]} positions ({n_t} teacher-labeled) from {len(np.unique(G))} games in {dt:.1f}s -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Pure-NumPy AdamW + Quantization-Aware Training (STE)
# ---------------------------------------------------------------------------

def train_nnue(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(int(args.seed))
    alpha = float(getattr(args, "teacher_alpha", 0.50))
    xs, ts_arr, ws, ms, gids = [], [], [], [], []
    tws, tms, tvs, sws = [], [], [], []
    gid_offset = 0
    for idx, dp in enumerate(args.data):
        d = np.load(dp)
        n_cur = d["features"].shape[0]
        if d["features"].shape[1] != NNUE_INPUT_DIM:
            raise ValueError(f"{dp} has {d['features'].shape[1]} dims, expected {NNUE_INPUT_DIM}")
        xs.append(d["features"])
        ts_arr.append(d["turn_left"])
        ws.append(d["y_win"])
        ms.append(d["y_margin"])
        g_cur = d["game_id"].astype(np.int64) + gid_offset
        gid_offset = int(g_cur.max()) + 1000
        gids.append(g_cur)
        tws.append(d["teacher_win"] if "teacher_win" in d else np.full((n_cur,), 0.5, dtype=np.float32))
        tms.append(d["teacher_margin"] if "teacher_margin" in d else np.zeros((n_cur,), dtype=np.float32))
        tvs.append(d["teacher_valid"] if "teacher_valid" in d else np.zeros((n_cur,), dtype=np.uint8))
        sws.append(d["sample_weight"] if "sample_weight" in d else np.ones((n_cur,), dtype=np.float32))

    X_int = np.concatenate(xs, axis=0)
    T_arr = np.concatenate(ts_arr, axis=0)
    Y_win = np.concatenate(ws, axis=0).astype(np.float32)
    Y_margin = np.concatenate(ms, axis=0).astype(np.float32)
    G = np.concatenate(gids, axis=0)
    T_win = np.concatenate(tws, axis=0).astype(np.float32)
    T_margin = np.concatenate(tms, axis=0).astype(np.float32)
    T_valid = np.concatenate(tvs, axis=0).astype(np.uint8)
    S_weight = np.concatenate(sws, axis=0).astype(np.float32)

    # Strict game-level 90/10 train/val split (zero leakage!)
    uniq_g = np.unique(G)
    rng.shuffle(uniq_g)
    n_val_g = max(1, int(round(0.10 * len(uniq_g))))
    val_g_set = set(uniq_g[:n_val_g].tolist())
    val_mask = np.isin(G, list(val_g_set))
    tr_mask = ~val_mask

    # Identify strictly symmetric paired 44-row games vs teacher games unconditionally
    order = np.argsort(G, kind="stable")
    g_s = G[order]
    starts = np.flatnonzero(np.concatenate(([True], g_s[1:] != g_s[:-1])))
    ends = np.concatenate((starts[1:], [len(g_s)]))
    sym_mask = np.zeros(G.shape[0], dtype=bool)
    is_teacher_game = np.zeros(G.shape[0], dtype=bool)
    n_sym_games = 0
    for s_i, e_i in zip(starts, ends):
        sl = order[s_i:e_i]
        if np.any(T_valid[sl] > 0):
            is_teacher_game[sl] = True
        if (e_i - s_i) == 44:
            a, b = sl[:22], sl[22:]
            if np.array_equal(T_arr[a], T_arr[b]) and np.allclose(Y_win[a] + Y_win[b], 1.0, atol=1e-4):
                sym_mask[sl] = True
                n_sym_games += 1

    aux_weight = float(getattr(args, "aux_weight", -1.0))
    if aux_weight >= 0.0:
        S_weight[sym_mask & (~is_teacher_game)] = aux_weight

    symmetric_only = bool(getattr(args, "symmetric_only", False))
    va_sym = sym_mask[val_mask]
    va_tea_game = is_teacher_game[val_mask]
    if symmetric_only:
        tr_mask = tr_mask & sym_mask
        n_sym_tot = int(sym_mask.sum())
        n_sym_tea = int((sym_mask & is_teacher_game).sum())
        n_sym_aux = int((sym_mask & (~is_teacher_game)).sum())
        n_asym_drop = int((~sym_mask).sum())
        tr_tea = int((tr_mask & is_teacher_game).sum())
        tr_aux = int((tr_mask & (~is_teacher_game)).sum())
        print(
            f"Symmetric-only filter: total_sym={n_sym_tot} rows ({n_sym_games} games: {n_sym_tea} tea + {n_sym_aux} aux), "
            f"dropped_asym={n_asym_drop} | train_sym={int(tr_mask.sum())} ({tr_tea} tea + {tr_aux} aux), "
            f"mean(y_win_tr)={float(np.mean(Y_win[tr_mask])):.4f}",
            flush=True,
        )

    # Zero-sum symmetric teacher de-biasing (eliminates Rollout beam-vs-1ply optimism bias)
    if not bool(getattr(args, "no_debias_teacher", False)) and np.any(T_valid > 0):
        paired_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        paired_mask = np.zeros(G.shape[0], dtype=bool)
        for s_i, e_i in zip(starts, ends):
            if (e_i - s_i) == 44:
                sl = order[s_i:e_i]
                a, b = sl[:22], sl[22:]
                if np.array_equal(T_arr[a], T_arr[b]):
                    both = (T_valid[a] == 1) & (T_valid[b] == 1)
                    if np.any(both):
                        pa, pb = a[both], b[both]
                        paired_pairs.append((pa, pb))
                        paired_mask[pa] = True
                        paired_mask[pb] = True

        pm_tr = paired_mask & tr_mask
        if np.any(pm_tr):
            raw_mean_tw = float(np.mean(T_win[paired_mask]))
            raw_mean_tm = float(np.mean(T_margin[paired_mask]))
            glob_bw = float(np.mean(T_win[pm_tr]) - 0.5)
            glob_bm = float(np.mean(T_margin[pm_tr]))
            bias_w = np.full(16, glob_bw, dtype=np.float32)
            bias_m = np.full(16, glob_bm, dtype=np.float32)
            for tl in range(1, 13):
                mtl = pm_tr & (T_arr == tl)
                if np.any(mtl):
                    bias_w[tl] = float(np.mean(T_win[mtl]) - 0.5)
                    bias_m[tl] = float(np.mean(T_margin[mtl]))

            for pa, pb in paired_pairs:
                dw = 0.5 * (T_win[pa] - T_win[pb])
                dm = 0.5 * (T_margin[pa] - T_margin[pb])
                T_win[pa] = 0.5 + dw
                T_win[pb] = 0.5 - dw
                T_margin[pa] = dm
                T_margin[pb] = -dm

            one_sided = (T_valid > 0) & (~paired_mask)
            if np.any(one_sided):
                ts_os = np.clip(T_arr[one_sided], 0, 15)
                T_win[one_sided] = np.clip(T_win[one_sided] - bias_w[ts_os], 0.01, 0.99)
                T_margin[one_sided] = T_margin[one_sided] - bias_m[ts_os]

            print(
                f"Teacher zero-sum de-bias: paired={int(paired_mask.sum())} one_sided={int(one_sided.sum())} | "
                f"raw_sym mean=({raw_mean_tw:.3f}, {raw_mean_tm:+.2f}) -> "
                f"clean=({float(np.mean(T_win[paired_mask])):.3f}, {float(np.mean(T_margin[paired_mask])):+.2f})",
                flush=True,
            )

    Y_out = (0.65 * Y_win + 0.35 * (0.5 + 0.5 * np.tanh(Y_margin / 18.0))).astype(np.float32)
    Y_tea = (0.65 * T_win + 0.35 * (0.5 + 0.5 * np.tanh(T_margin / 18.0))).astype(np.float32)
    Y_target = np.where(T_valid > 0, (1.0 - alpha) * Y_out + alpha * Y_tea, Y_out).astype(np.float32)

    X_tr_int = X_int[tr_mask]
    X_tr = X_tr_int.astype(np.float32) / float(NNUE_Q_SCALE)
    T_tr = T_arr[tr_mask]
    P_tr = (phase_blend_weights(T_tr).astype(np.float32)) / 16.0
    Y_tr = Y_target[tr_mask]
    SW_tr = S_weight[tr_mask]

    X_va_int = X_int[val_mask]
    X_va = X_va_int.astype(np.float32) / float(NNUE_Q_SCALE)
    T_va = T_arr[val_mask]
    P_va = (phase_blend_weights(T_va).astype(np.float32)) / 16.0
    Y_va = Y_target[val_mask]
    Yo_va = Y_out[val_mask]
    Yw_va = Y_win[val_mask]
    Ym_va = Y_margin[val_mask]

    if NNUE_INPUT_DIM >= 80:
        print("  Train feature cols 64..79 stats (min/max/mean/std):", flush=True)
        for j_off in range(16):
            col_v = X_tr_int[:, 64 + j_off].astype(np.float64)
            print(
                f"    col[{64 + j_off:2d}]: min={col_v.min():6.1f} max={col_v.max():6.1f} "
                f"mean={col_v.mean():7.2f} std={col_v.std():6.2f}",
                flush=True,
            )

    freeze_const_cols = bool(getattr(args, "freeze_const_cols", True))
    const_cols = np.flatnonzero(np.std(X_tr, axis=0) < 1e-3) if freeze_const_cols else np.array([], dtype=np.int64)
    print(
        f"  Frozen constant cols (std < 1e-3): {const_cols.tolist() if len(const_cols) else '[]'}",
        flush=True,
    )

    init_b1 = float(getattr(args, "init_b1", 0.05))
    init_b2 = float(getattr(args, "init_b2", 0.02))
    lr_max = float(getattr(args, "lr_max", 2.5e-3))
    wd = float(getattr(args, "wd", 0.16))
    n_tr_games = int(np.unique(G[tr_mask]).size)
    n_va_games = int(np.unique(G[val_mask]).size)

    print(
        f"Training L3-NNUE ({NNUE_INPUT_DIM}->{NNUE_H1}->{NNUE_H2}->{NNUE_BUCKETS}, "
        f"alpha={alpha:.2f}, aux_w={aux_weight:.2f}, lr_max={lr_max:.1e}, wd={wd:.1e}, "
        f"b_init=({init_b1:.2f},{init_b2:.2f})): "
        f"{X_tr.shape[0]} train ({int(np.sum(T_valid[tr_mask]>0))} teacher) / {X_va.shape[0]} val unseen-game positions "
        f"({n_tr_games} / {n_va_games} games)",
        flush=True,
    )

    params = {
        "W1": (rng.normal(0.0, np.sqrt(2.0 / NNUE_INPUT_DIM), size=(NNUE_H1, NNUE_INPUT_DIM))).astype(np.float32),
        "b1": np.full((NNUE_H1,), init_b1, dtype=np.float32),
        "W2": (rng.normal(0.0, np.sqrt(2.0 / NNUE_H1), size=(NNUE_H2, NNUE_H1))).astype(np.float32),
        "b2": np.full((NNUE_H2,), init_b2, dtype=np.float32),
        "W3": (rng.normal(0.0, np.sqrt(2.0 / NNUE_H2) * 0.5, size=(NNUE_BUCKETS, NNUE_H2))).astype(np.float32),
        "b3": np.zeros((NNUE_BUCKETS,), dtype=np.float32),
    }
    w_lim = 127.0 / float(NNUE_Q_SCALE)
    for k in ("W1", "W2", "W3"):
        params[k] = np.clip(params[k], -w_lim, w_lim)
    if len(const_cols) > 0:
        params["W1"][:, const_cols] = 0.0

    adam_m = {k: np.zeros_like(v) for k, v in params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in params.items()}
    adam_step = 0

    def quantize_arrays(p_dict: Dict[str, np.ndarray]):
        w1 = np.clip(np.rint(p_dict["W1"] * 64.0), -127, 127).astype(np.int8)
        if len(const_cols) > 0:
            w1[:, const_cols] = 0
        b1 = np.rint(p_dict["b1"] * 4096.0).astype(np.int32)
        w2 = np.clip(np.rint(p_dict["W2"] * 64.0), -127, 127).astype(np.int8)
        b2 = np.rint(p_dict["b2"] * 4096.0).astype(np.int32)
        w3 = np.clip(np.rint(p_dict["W3"] * 64.0), -127, 127).astype(np.int8)
        b3 = np.rint(p_dict["b3"] * 4096.0).astype(np.int32)
        return w1, b1, w2, b2, w3, b3

    epochs = int(args.epochs)
    qat_start = max(1, int(epochs * 0.65))
    batch_sz = 1536
    lr_min = 1.0e-4
    max_clip = 127.0 / float(NNUE_Q_SCALE)

    best_q_bce = 1e9
    best_q_weights = quantize_arrays(params)
    t_start = time.perf_counter()
    n_tr = X_tr.shape[0]

    for ep in range(1, epochs + 1):
        qat = ep >= qat_start
        cos_t = 0.5 * (1.0 + np.cos(np.pi * (ep - 1) / max(1, epochs - 1)))
        lr = lr_min + (lr_max - lr_min) * cos_t
        if qat:
            lr *= 0.45

        perm = rng.permutation(n_tr)
        for s0 in range(0, n_tr, batch_sz):
            idx = perm[s0 : s0 + batch_sz]
            xb, pb, yb, wb = X_tr[idx], P_tr[idx], Y_tr[idx], SW_tr[idx]
            w_norm = wb / max(1e-6, float(wb.sum()))

            if qat:
                W1 = np.clip(np.rint(params["W1"] * 64.0), -127, 127) / 64.0
                if len(const_cols) > 0:
                    W1[:, const_cols] = 0.0
                b1 = np.rint(params["b1"] * 4096.0) / 4096.0
                W2 = np.clip(np.rint(params["W2"] * 64.0), -127, 127) / 64.0
                b2 = np.rint(params["b2"] * 4096.0) / 4096.0
                W3 = np.clip(np.rint(params["W3"] * 64.0), -127, 127) / 64.0
                b3 = np.rint(params["b3"] * 4096.0) / 4096.0
            else:
                W1, b1 = params["W1"], params["b1"]
                W2, b2 = params["W2"], params["b2"]
                W3, b3 = params["W3"], params["b3"]

            z1 = xb @ W1.T + b1
            h1 = np.clip(np.floor(z1 * 64.0) / 64.0 if qat else z1, 0.0, max_clip)
            z2 = h1 @ W2.T + b2
            h2 = np.clip(np.floor(z2 * 64.0) / 64.0 if qat else z2, 0.0, max_clip)
            z3 = h2 @ W3.T + b3
            logit = np.sum(z3 * pb, axis=1)

            pred = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
            d_logit = (pred - yb) * w_norm
            d_z3 = d_logit[:, None] * pb
            g_W3 = d_z3.T @ h2
            g_b3 = d_z3.sum(axis=0)

            d_h2 = d_z3 @ W3
            d_z2 = d_h2 * ((z2 > 0.0) & (z2 < max_clip))
            g_W2 = d_z2.T @ h1
            g_b2 = d_z2.sum(axis=0)

            d_h1 = d_z2 @ W2
            d_z1 = d_h1 * ((z1 > 0.0) & (z1 < max_clip))
            g_W1 = d_z1.T @ xb
            if len(const_cols) > 0:
                g_W1[:, const_cols] = 0.0
            g_b1 = d_z1.sum(axis=0)

            grads = {"W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2, "W3": g_W3, "b3": g_b3}
            adam_step += 1
            b1_c = 1.0 - (0.9 ** adam_step)
            b2_c = 1.0 - (0.999 ** adam_step)
            for k, g in grads.items():
                adam_m[k] = 0.9 * adam_m[k] + 0.1 * g
                adam_v[k] = 0.999 * adam_v[k] + 0.001 * (g * g)
                m_hat = adam_m[k] / b1_c
                v_hat = adam_v[k] / b2_c
                step_upd = m_hat / (np.sqrt(v_hat) + 1e-8)
                if k.startswith("W") and wd > 0.0:
                    step_upd = step_upd + wd * params[k]
                params[k] -= lr * step_upd
                if k.startswith("W"):
                    params[k] = np.clip(params[k], -w_lim, w_lim)
                    if k == "W1" and len(const_cols) > 0:
                        params["W1"][:, const_cols] = 0.0

        # Validation evaluation (both float and true int8/int32 C-exact!)
        z1_v = X_va @ params["W1"].T + params["b1"]
        h1_v = np.clip(z1_v, 0.0, max_clip)
        z2_v = h1_v @ params["W2"].T + params["b2"]
        h2_v = np.clip(z2_v, 0.0, max_clip)
        z3_v = h2_v @ params["W3"].T + params["b3"]
        log_f = np.sum(z3_v * P_va, axis=1)
        p_f = np.clip(1.0 / (1.0 + np.exp(-np.clip(log_f, -20.0, 20.0))), 1e-6, 1.0 - 1e-6)
        bce_f = float(-np.mean(Y_va * np.log(p_f) + (1.0 - Y_va) * np.log(1.0 - p_f)))

        qw = quantize_arrays(params)
        q_scores = nnue_forward_quantized_c_exact(X_va_int, T_va, *qw).astype(np.float64)
        log_q = q_scores / 1000.0
        p_q = np.clip(1.0 / (1.0 + np.exp(-np.clip(log_q, -20.0, 20.0))), 1e-6, 1.0 - 1e-6)
        bce_q = float(-np.mean(Y_va * np.log(p_q) + (1.0 - Y_va) * np.log(1.0 - p_q)))
        bce_out = float(-np.mean(Yo_va * np.log(p_q) + (1.0 - Yo_va) * np.log(1.0 - p_q)))
        if symmetric_only and np.any(va_sym):
            p_qs = p_q[va_sym]
            y_vs = Y_va[va_sym]
            bce_sel = float(-np.mean(y_vs * np.log(p_qs) + (1.0 - y_vs) * np.log(1.0 - p_qs)))
        else:
            bce_sel = bce_q

        diag_mask = va_sym if (symmetric_only and np.any(va_sym)) else np.ones(len(T_va), dtype=bool)
        decisive = diag_mask & (Yw_va != 0.5)
        acc_q = float(np.mean((p_q[decisive] >= 0.5) == (Yw_va[decisive] > 0.5))) if np.any(decisive) else 0.0
        corr_q = float(np.corrcoef(q_scores[diag_mask], Ym_va[diag_mask])[0, 1]) if np.std(Ym_va[diag_mask]) > 1e-6 else 0.0

        if (qat or ep == epochs) and bce_sel < best_q_bce:
            best_q_bce = bce_sel
            best_q_weights = tuple(a.copy() for a in qw)

        if ep == 1 or ep == qat_start or ep % 5 == 0 or ep == epochs:
            tag = "QAT" if qat else "FLT"
            print(
                f"  [Ep {ep:02d}/{epochs:02d} {tag} lr={lr:.5f}] ValBCE(sel)={bce_sel:.4f} (all={bce_q:.4f}, flt={bce_f:.4f}) | "
                f"ValBCE(out)={bce_out:.4f} | Acc={acc_q*100:.2f}% | MarginCorr={corr_q:.4f}",
                flush=True,
            )

    if args.export_header:
        out_p = export_nnue_header(args.export_header, *best_q_weights)
        print(f"Exported best quantized int8/int32 L3-NNUE header (best ValBCE={best_q_bce:.4f}) -> {out_p} ({time.perf_counter()-t_start:.1f}s)", flush=True)

    # Diagnostics on best quantized model (dead neurons, weight norms, col78/79 shifts, val slices)
    w1_b, b1_b, w2_b, b2_b, w3_b, b3_b = best_q_weights
    x_diag = X_va_int[va_sym] if np.any(va_sym) else X_va_int
    acc1_d = x_diag.astype(np.int32) @ w1_b.astype(np.int32).T + b1_b.astype(np.int32)[None, :]
    h1_d = np.where(acc1_d <= 0, 0, np.minimum(127, acc1_d // NNUE_Q_SCALE)).astype(np.int32)
    acc2_d = h1_d @ w2_b.astype(np.int32).T + b2_b.astype(np.int32)[None, :]
    h2_d = np.where(acc2_d <= 0, 0, np.minimum(127, acc2_d // NNUE_Q_SCALE)).astype(np.int32)
    h1_z = np.mean(h1_d == 0, axis=0)
    h2_z = np.mean(h2_d == 0, axis=0)
    w1_abs = np.abs(w1_b.astype(np.float64))
    print(
        f"  Neuron Health (n={x_diag.shape[0]}): H1 zero_all={int(np.sum(h1_z == 1.0))}/{NNUE_H1} "
        f"dead_999={int(np.sum(h1_z > 0.999))}/{NNUE_H1} | H2 zero_all={int(np.sum(h2_z == 1.0))}/{NNUE_H2} "
        f"dead_999={int(np.sum(h2_z > 0.999))}/{NNUE_H2}",
        flush=True,
    )
    if NNUE_INPUT_DIM >= 80:
        print(
            f"  W1 |mean|: [0..63]={w1_abs[:, :64].mean():.2f}, [64..79]={w1_abs[:, 64:80].mean():.2f}, "
            f"[64..77]={w1_abs[:, 64:78].mean():.2f}, col78={w1_abs[:, 78].mean():.2f}, col79={w1_abs[:, 79].mean():.2f}",
            flush=True,
        )
    else:
        print(f"  W1 |mean|: [0..{NNUE_INPUT_DIM - 1}]={w1_abs.mean():.2f}", flush=True)

    n_sens = min(4000, x_diag.shape[0])
    if n_sens > 0 and NNUE_INPUT_DIM >= 80:
        t_diag = T_va[va_sym] if np.any(va_sym) else T_va
        sub_idx = np.linspace(0, x_diag.shape[0] - 1, n_sens, dtype=int)
        x_sub = x_diag[sub_idx].copy()
        t_sub = t_diag[sub_idx]

        def _sens_diff(col: int, v0: int, v1: int) -> Tuple[float, float]:
            xa = x_sub.copy(); xa[:, col] = v0
            xb_s = x_sub.copy(); xb_s[:, col] = v1
            d = (
                nnue_forward_quantized_c_exact(xb_s, t_sub, *best_q_weights).astype(np.float64)
                - nnue_forward_quantized_c_exact(xa, t_sub, *best_q_weights).astype(np.float64)
            )
            return float(np.mean(d)), float(np.std(d))

        m78, s78 = _sens_diff(78, 30, 85)
        m79, s79 = _sens_diff(79, 0, 102)
        print(
            f"  Sensitivity (n={n_sens}): col78(30->85) mean={m78:+.2f} std={s78:.2f} CP | "
            f"col79(0->102) mean={m79:+.2f} std={s79:.2f} CP",
            flush=True,
        )

    # Per-turn validation breakdown on best quantized model
    q_best = nnue_forward_quantized_c_exact(X_va_int, T_va, *best_q_weights).astype(np.float64)
    p_best = np.clip(1.0 / (1.0 + np.exp(-np.clip(q_best / 1000.0, -20.0, 20.0))), 1e-6, 1.0 - 1e-6)
    print("  Validation slice breakdown (best int8, BCE vs Y_out):", flush=True)
    for s_name, s_mask in (
        ("val_tea_sym", va_sym & va_tea_game),
        ("val_aux_sym", va_sym & (~va_tea_game)),
        ("val_all_sym", va_sym),
        ("val_asym", ~va_sym),
    ):
        if not np.any(s_mask):
            continue
        bce_s = float(-np.mean(Yo_va[s_mask] * np.log(p_best[s_mask]) + (1.0 - Yo_va[s_mask]) * np.log(1.0 - p_best[s_mask])))
        ds_m = s_mask & (Yw_va != 0.5)
        acc_s = float(np.mean((p_best[ds_m] >= 0.5) == (Yw_va[ds_m] > 0.5))) if np.any(ds_m) else 0.0
        corr_s = float(np.corrcoef(q_best[s_mask], Ym_va[s_mask])[0, 1]) if np.std(Ym_va[s_mask]) > 1e-6 else 0.0
        print(
            f"    {s_name:11s}: n={int(s_mask.sum()):5d} BCE(out)={bce_s:.4f} Acc={acc_s*100:5.2f}% "
            f"Corr={corr_s:.4f} std(sc)={np.std(q_best[s_mask]):6.1f}",
            flush=True,
        )

    print("  Per-turn unseen validation breakdown (best int8):", flush=True)
    for tl in range(12, 0, -1):
        mt = (T_va == tl) & (va_sym if (symmetric_only and np.any(va_sym)) else True)
        if not np.any(mt):
            continue
        dt_m = mt & (Yw_va != 0.5)
        bce_t = float(-np.mean(Y_va[mt] * np.log(p_best[mt]) + (1.0 - Y_va[mt]) * np.log(1.0 - p_best[mt])))
        acc_t = float(np.mean((p_best[dt_m] >= 0.5) == (Yw_va[dt_m] > 0.5))) if np.any(dt_m) else 0.0
        corr_t = float(np.corrcoef(q_best[mt], Ym_va[mt])[0, 1]) if np.std(Ym_va[mt]) > 1e-6 else 0.0
        print(f"    T{tl:2d}: n={int(mt.sum()):5d} BCE={bce_t:.4f} Acc={acc_t*100:5.2f}% Corr={corr_t:.4f} std(sc)={np.std(q_best[mt]):6.1f}", flush=True)

    run_turn12_counterfactual_check(*best_q_weights)


def run_turn12_counterfactual_check(
    w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, w3: np.ndarray, b3: np.ndarray
) -> Tuple[int, int, int]:
    """Verify post-move Turn-12->11 NNUE scores on main_street satisfy 16c > 9c > 3c (no hoarding bias)."""
    br = TableturfCoreBridge()
    maps = ts.build_arena_maps()
    decks = ts.build_deck_pool()
    ms = maps["main_street"]
    deck_key = sorted(decks.keys())[0]
    deck = sorted(decks[deck_key], key=lambda c: c.cell_count, reverse=True)
    base_hand = [copy.deepcopy(deck[0]), copy.deepcopy(deck[4]), copy.deepcopy(deck[9]), copy.deepcopy(deck[-1])]
    rem_deck = [copy.deepcopy(c) for idx, c in enumerate(deck) if idx not in (0, 4, 9, len(deck) - 1)]

    init_b = ms.create_initial_board()
    pkt_en = TableturfStatePacket(
        seq_num=1,
        game_phase=GamePhase.TURN_HAND,
        turn_left=12,
        my_sp=0,
        board_center_row=ms.center_row,
        board_center_col=ms.center_col,
        hand=base_hand,
        board=ts._swap_board_perspective_bbox(init_b, ms.r_sum, ms.c_sum),
    )
    en_moves = br.compute_top_moves(pkt_en, max_moves=1)
    en_cells: Dict[Tuple[int, int], bool] = {}
    if en_moves and en_moves[0].action_type == AIActionType.PLACE:
        ec = base_hand[en_moves[0].card_slot]
        for br_f, bc_f, is_sp in ts._extract_placed_cells(ec, en_moves[0].rotation, en_moves[0].anchor_row, en_moves[0].anchor_col):
            er, ec_c = ts._unflip_coord_bbox(br_f, bc_f, ms.r_sum, ms.c_sum)
            if 0 <= er < BOARD_MAX_SIZE and 0 <= ec_c < BOARD_MAX_SIZE:
                en_cells[(er, ec_c)] = is_sp

    scores_by_slot: Dict[int, int] = {}
    for slot in (0, 1, 3):
        probe_hand = [copy.deepcopy(base_hand[s]) for s in range(4)]
        for s in range(4):
            probe_hand[s].valid = (s == slot)
        pkt_probe = TableturfStatePacket(
            seq_num=1,
            game_phase=GamePhase.TURN_HAND,
            turn_left=12,
            my_sp=0,
            board_center_row=ms.center_row,
            board_center_col=ms.center_col,
            hand=probe_hand,
            board=init_b,
        )
        m_list = br.compute_top_moves(pkt_probe, max_moves=1)
        b_post = init_b.copy()
        for (er, ec_c), is_sp in en_cells.items():
            b_post[er, ec_c] = int(BoardCell.ENEMY_SPECIAL if is_sp else BoardCell.ENEMY_NORMAL)
        if m_list and m_list[0].action_type == AIActionType.PLACE:
            mc = base_hand[slot]
            for mr, mc_c, is_sp in ts._extract_placed_cells(mc, m_list[0].rotation, m_list[0].anchor_row, m_list[0].anchor_col):
                if (mr, mc_c) not in en_cells:
                    b_post[mr, mc_c] = int(BoardCell.MY_SPECIAL if is_sp else BoardCell.MY_NORMAL)
        hand_post = [copy.deepcopy(c) for c in base_hand]
        hand_post[slot].valid = False
        pkt_post = TableturfStatePacket(
            seq_num=1,
            game_phase=GamePhase.TURN_HAND,
            turn_left=11,
            my_sp=0,
            board_center_row=ms.center_row,
            board_center_col=ms.center_col,
            deck_info=ts._make_deck_summary(rem_deck, enemy_sp=0),
            hand=hand_post,
            board=b_post,
        )
        feat = br.extract_nnue_features(pkt_post)
        scores_by_slot[slot] = int(nnue_forward_quantized_c_exact(feat, 11, w1, b1, w2, b2, w3, b3))

    print(
        f"  Turn-12->11 Counterfactual Check (main_street [{base_hand[0].cell_count}c,{base_hand[1].cell_count}c,{base_hand[2].cell_count}c,{base_hand[3].cell_count}c]): "
        f"play_{base_hand[0].cell_count}c={scores_by_slot[0]:+d} CP | "
        f"play_{base_hand[1].cell_count}c={scores_by_slot[1]:+d} CP | "
        f"play_{base_hand[3].cell_count}c={scores_by_slot[3]:+d} CP",
        flush=True,
    )
    run_midgame_hoarding_check(w1, b1, w2, b2, w3, b3)
    run_smallsquare_check(w1, b1, w2, b2, w3, b3)
    return scores_by_slot[0], scores_by_slot[1], scores_by_slot[3]


def run_midgame_hoarding_check(
    w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, w3: np.ndarray, b3: np.ndarray
) -> Optional[Tuple[int, int]]:
    """Verify real 223804 Turn-5->4 post-move NNUE does not prefer 3c/1sp over 17c normal."""
    matches = sorted((_REPO_ROOT / "debug_output" / "matches").glob("match_20261124_223804*"))
    if not matches:
        return None
    bins = sorted(matches[0].glob("*.bin"))
    if not bins:
        return None
    raw = bins[0].read_bytes()
    n_pkts = len(raw) // PACKET_SIZE
    tracker = MatchDeckTracker()
    pkt_t5: Optional[TableturfStatePacket] = None
    for i in range(n_pkts):
        pkt = TableturfStatePacket.unpack(raw[i * PACKET_SIZE : (i + 1) * PACKET_SIZE])
        ds = tracker.update(
            board=pkt.board, hand=pkt.hand, phase=GamePhase(pkt.game_phase), turn_left=pkt.turn_left
        )
        pkt.deck_info = ds
        if pkt.game_phase == int(GamePhase.TURN_HAND) and pkt.turn_left == 5 and pkt_t5 is None:
            pkt_t5 = pkt
    if pkt_t5 is None:
        return None

    br = TableturfCoreBridge()
    slot_17 = next((s for s, c in enumerate(pkt_t5.hand) if c.valid and c.cell_count >= 15), -1)
    slot_3 = next((s for s, c in enumerate(pkt_t5.hand) if c.valid and c.cell_count <= 4), -1)
    if slot_17 < 0 or slot_3 < 0:
        return None

    def _eval_post(slot: int, force_sp: bool) -> Optional[int]:
        probe_hand = [copy.deepcopy(pkt_t5.hand[s]) for s in range(4)]
        for s in range(4):
            if s != slot:
                probe_hand[s].valid = False
        pkt_probe = copy.deepcopy(pkt_t5)
        pkt_probe.hand = probe_hand
        moves = br.compute_top_moves(pkt_probe, max_moves=8)
        mv = next(
            (
                m
                for m in moves
                if m.action_type == AIActionType.PLACE and ((m.use_sp != 0) == force_sp)
            ),
            None,
        )
        if mv is None:
            return None
        b_post = pkt_t5.board.copy()
        for mr, mc, is_sp in ts._extract_placed_cells(
            pkt_t5.hand[slot], mv.rotation, mv.anchor_row, mv.anchor_col
        ):
            if 0 <= mr < BOARD_MAX_SIZE and 0 <= mc < BOARD_MAX_SIZE:
                b_post[mr, mc] = int(BoardCell.MY_SPECIAL if is_sp else BoardCell.MY_NORMAL)
        hand_post = [copy.deepcopy(c) for c in pkt_t5.hand]
        hand_post[slot].valid = False
        sp_post = max(0, int(pkt_t5.my_sp) - (int(pkt_t5.hand[slot].sp_cost) if force_sp else 0))
        pkt_post = copy.deepcopy(pkt_t5)
        pkt_post.turn_left = 4
        pkt_post.my_sp = sp_post
        pkt_post.hand = hand_post
        pkt_post.board = b_post
        feat = br.extract_nnue_features(pkt_post)
        return int(nnue_forward_quantized_c_exact(feat, 4, w1, b1, w2, b2, w3, b3))

    sc_17 = _eval_post(slot_17, False)
    sc_3sp = _eval_post(slot_3, True)
    if sc_17 is None or sc_3sp is None:
        return None
    print(
        f"  Midgame De-Hoard Check (223804 T5->T4): "
        f"play_{pkt_t5.hand[slot_17].cell_count}c_NM={sc_17:+d} CP | "
        f"play_{pkt_t5.hand[slot_3].cell_count}c_SP={sc_3sp:+d} CP | diff={sc_17 - sc_3sp:+d} CP",
        flush=True,
    )
    return sc_17, sc_3sp


def run_smallsquare_check(
    w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray, w3: np.ndarray, b3: np.ndarray
) -> None:
    """Verify SmallSquare Turn-12->11 12c-no-special vs 8c-with-special does not show extreme out[6] penalty."""
    off_db_path = _CONFIGS_DIR / "tableturf_official_db.json"
    if not off_db_path.is_file():
        return
    db = load_official_db(off_db_path)
    st_ss = next((s for s in db["stages"] if s["code_name"] == "SmallSquare"), None)
    if st_ss is None:
        return
    by_num = {int(c["number"]): card_to_hand_info(c) for c in db["cards"]}
    if 188 not in by_num or 15 not in by_num or 36 not in by_num or 127 not in by_num:
        return
    br = TableturfCoreBridge()
    ms = stage_to_map_spec(st_ss)
    base_hand = [by_num[188], by_num[15], by_num[36], by_num[127]]  # 12c(no-sp), 8c(sp), 7c(sp), 2c(sp)
    init_b = ms.create_initial_board()

    scores: Dict[int, int] = {}
    for slot in (0, 1):
        probe = [copy.deepcopy(c) for c in base_hand]
        for s in range(4):
            probe[s].valid = (s == slot)
        pkt_p = TableturfStatePacket(
            seq_num=1,
            game_phase=GamePhase.TURN_HAND,
            turn_left=12,
            my_sp=0,
            board_center_row=ms.center_row,
            board_center_col=ms.center_col,
            hand=probe,
            board=init_b,
        )
        mv = br.compute_top_moves(pkt_p, max_moves=1)
        b_post = init_b.copy()
        if mv and mv[0].action_type == AIActionType.PLACE:
            for mr, mc, is_sp in ts._extract_placed_cells(base_hand[slot], mv[0].rotation, mv[0].anchor_row, mv[0].anchor_col):
                b_post[mr, mc] = int(BoardCell.MY_SPECIAL if is_sp else BoardCell.MY_NORMAL)
        hand_post = [copy.deepcopy(c) for c in base_hand]
        hand_post[slot].valid = False
        pkt_post = TableturfStatePacket(
            seq_num=1,
            game_phase=GamePhase.TURN_HAND,
            turn_left=11,
            my_sp=0,
            board_center_row=ms.center_row,
            board_center_col=ms.center_col,
            hand=hand_post,
            board=b_post,
        )
        feat = br.extract_nnue_features(pkt_post)
        scores[slot] = int(nnue_forward_quantized_c_exact(feat, 11, w1, b1, w2, b2, w3, b3))
    print(
        f"  SmallSquare T12->11 Check: play_12c_noSP(#188)={scores[0]:+d} CP | "
        f"play_8c_withSP(#15)={scores[1]:+d} CP | diff={scores[0] - scores[1]:+d} CP",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Parity Check & Fast Blend Sweep
# ---------------------------------------------------------------------------

def verify_c99_parity(header_path: str) -> None:
    br = TableturfCoreBridge()
    if br.nnue_input_dim != NNUE_INPUT_DIM:
        raise RuntimeError(f"Expected core nnue_input_dim={NNUE_INPUT_DIM}, got {br.nnue_input_dim}")
    w1, b1, w2, b2, w3, b3 = parse_nnue_header(header_path)
    rng = np.random.default_rng(12345)
    feats = rng.integers(-127, 128, size=(200, NNUE_INPUT_DIM), dtype=np.int16)
    turns = rng.integers(1, 13, size=(200,), dtype=np.uint8)
    py_scores = nnue_forward_quantized_c_exact(feats, turns, w1, b1, w2, b2, w3, b3)
    c_scores = np.array([br.evaluate_nnue_features(feats[i], int(turns[i])) for i in range(200)], dtype=np.int32)
    max_diff = int(np.max(np.abs(py_scores - c_scores)))
    nz_ratio = float(np.mean(c_scores != 0))
    print(f"C99<->Python QAT exact parity check (200 vectors): max_abs_diff={max_diff}, non_zero_ratio={nz_ratio:.2%}", flush=True)
    if max_diff != 0:
        raise RuntimeError(f"NNUE parity mismatch! max_abs_diff={max_diff}")


def sweep_blend(args: argparse.Namespace) -> None:
    br = TableturfCoreBridge()
    base = WeightsConfig.load_json(args.weights) if args.weights else br.get_default_weights()
    candidates = [
        (0, 0, 0),
        (180, 220, 40),
        (300, 350, 50),
        (400, 460, 50),
        (420, 480, 60),
        (540, 620, 75),
        (680, 760, 90),
        (800, 880, 100),
    ]
    rollout_budget = int(getattr(args, "rollout_budget", 0))
    use_official = str(args.opp_abi) in ("v33", "v40")
    if use_official:
        sched = ts.build_phase1_schedule(num_pairs=int(args.games), regime="mixed", base_seed=int(args.seed))
        ro_cfg = (
            {
                "rollout_mode": int(RolloutMode.DEFAULT),
                "rollout_budget": rollout_budget,
                "top_k": 12,
                "halving_keep_k": 4,
                "time_limit_ms": 0,
                "rollout_threads": 1,
            }
            if rollout_budget > 0
            else None
        )
    else:
        sched = ts.build_match_schedule(num_pairs=int(args.games), base_seed=int(args.seed))
        ro_cfg = None

    print(
        f"\n=== Sweeping w_nnue profiles ({len(sched)*2} games/config vs {args.opp_dll}, abi={args.opp_abi}, B={rollout_budget}) ===",
        flush=True,
    )
    best_cfg = None
    best_wr, best_diff = -1.0, -999.0
    sim_local = ts.TableturfMatchSim(br)
    with ProcessPoolExecutor(max_workers=int(args.workers), initializer=ts._worker_init) as pool:
        for w0, w1, w2 in candidates:
            cw = copy.deepcopy(base)
            cw.stages[0].w_nnue = w0
            cw.stages[1].w_nnue = w1
            cw.stages[2].w_nnue = w2
            if use_official:
                res = ts.evaluate_phase2_schedule(
                    challenger_weights=cw,
                    opponent_dll=str(args.opp_dll),
                    opp_abi=str(args.opp_abi),
                    opponent_weights=None,
                    flags_chal=TT_FEAT_PHASE1_DEFAULT,
                    flags_opp=TT_FEAT_PHASE1_DEFAULT,
                    ro_chal=ro_cfg,
                    ro_opp=ro_cfg,
                    schedule=sched,
                    sim_chal=sim_local,
                    pool=pool,
                    workers=int(args.workers),
                )
                wr, diff = float(res["wr"]), float(res["avg_diff"])
            else:
                wr, diff, _ = ts.evaluate_cross_dll_suite(
                    cw, args.opp_dll, None, sched, pool=pool, workers=int(args.workers), opp_abi=args.opp_abi
                )
            print(f"  w_nnue=({w0:3d}, {w1:3d}, {w2:3d}) -> WR={wr*100:5.2f}%, diff={diff:+5.2f}", flush=True)
            if (w0, w1, w2) != (0, 0, 0) and (wr > best_wr + 1e-4 or (abs(wr - best_wr) <= 1e-4 and diff > best_diff)):
                best_wr, best_diff = wr, diff
                best_cfg = cw
    if args.save_best_json and best_cfg is not None:
        best_cfg.save_json(args.save_best_json)
        print(f"Saved best blend weights (WR={best_wr*100:.2f}%, diff={best_diff:+.2f}) -> {args.save_best_json}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="STM32F407 L3-NNUE Self-Play Generator & QAT Trainer")
    parser.add_argument("--mode", choices=("generate", "train", "verify-parity", "sweep-blend"), required=True)
    parser.add_argument("--games", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    parser.add_argument("--seed", type=int, default=500000)
    parser.add_argument("--explore-prob", type=float, default=0.25)
    parser.add_argument("--temp", type=float, default=450.0)
    parser.add_argument("--weights", default="")
    parser.add_argument("--include-real-matches", action="store_true")
    parser.add_argument("--real-since", default="20261208")
    parser.add_argument("--real-weight", type=float, default=1.5)
    parser.add_argument("--sample-weight", type=float, default=1.0)
    parser.add_argument("--teacher-dll", default="")
    parser.add_argument("--teacher-budget", type=int, default=0)
    parser.add_argument("--include-post-draw", action="store_true")
    parser.add_argument("--calibrated-npc-json", default="")
    parser.add_argument("--teacher-alpha", type=float, default=0.50)
    parser.add_argument("--no-debias-teacher", action="store_true")
    parser.add_argument("--symmetric-only", action="store_true")
    parser.add_argument("--aux-weight", type=float, default=-1.0)
    parser.add_argument("--wd", type=float, default=0.16)
    parser.add_argument("--lr-max", type=float, default=2.5e-3)
    parser.add_argument("--init-b1", type=float, default=0.05)
    parser.add_argument("--init-b2", type=float, default=0.02)
    parser.add_argument("--freeze-const-cols", action="store_true", default=True)
    parser.add_argument("--no-freeze-const-cols", dest="freeze_const_cols", action="store_false")
    parser.add_argument("--rollout-budget", type=int, default=0)
    parser.add_argument("--out", default="debug_output/nnue_train/gen0.npz")
    parser.add_argument("--data", nargs="+", default=["debug_output/nnue_train/gen0.npz"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--export-header", default="core/nnue_weights.h")
    parser.add_argument("--header", default="core/nnue_weights.h")
    parser.add_argument("--opp-dll", default="build/frozen_v40_core.dll")
    parser.add_argument("--opp-abi", choices=("v23", "v25", "v30", "v33", "v40"), default="v40")
    parser.add_argument("--save-best-json", default="")
    args = parser.parse_args(argv)

    if args.mode == "generate":
        generate_dataset(args)
    elif args.mode == "train":
        train_nnue(args)
    elif args.mode == "verify-parity":
        verify_c99_parity(args.header)
    elif args.mode == "sweep-blend":
        sweep_blend(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
