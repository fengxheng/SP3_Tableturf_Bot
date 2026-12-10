"""V3.2-in-the-Loop Parallel Tableturf Battle Deck Optimizer & 15-Map Blind Validator.

Uses our calibrated C99 + Flash L3-NNUE (V3.2) engine inside a multi-process evolutionary
+ coordinate-descent search over the 266 official Splatoon 3 v12.0.0 cards to produce:
  1) 15 Per-Map Optimal Specialist Decks (1 for each official stage), and
  2) 1 Universal All-Map Deck optimized for high mean + worst-map floor win rate.

Evaluates every candidate symmetrically (side-swapped pairs) against both:
  - Official Switch 1-Ply Lv.3 NPCs on that stage (exact AIType + exact preset deck), and
  - Strong Master / 2-Ply sparring (V3.2 NNUE Master + 2-Ply Lv.3 profiles).

Usage:
    uv run python platform/pc/deck_optimizer.py --mode all --workers 12
    uv run python platform/pc/deck_optimizer.py --mode optimize-maps --workers 12
    uv run python platform/pc/deck_optimizer.py --mode optimize-universal --workers 12
    uv run python platform/pc/deck_optimizer.py --mode refine-specialists --workers 12
    uv run python platform/pc/deck_optimizer.py --mode refine-map --map SmallSquare --workers 12
    uv run python platform/pc/deck_optimizer.py --mode validate --workers 12
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PC_DIR.parent.parent
_DEFAULT_DB_PATH = _PC_DIR / "configs" / "tableturf_official_db.json"
_DEFAULT_OUT_PATH = _PC_DIR / "configs" / "optimal_decks.json"
_CHECKPOINT_DIR = _REPO_ROOT / "debug_output" / "deck_opt"

if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import HandCardInfo
from py_bridge import RolloutMode, TT_FEAT_PHASE1_DEFAULT, TableturfCoreBridge, WeightsConfig
from tableturf_db import build_card_lookup, card_to_hand_info, load_official_db, stage_to_map_spec
from vision.deck_config import DEFAULT_DECK_CONFIG_PATH, DeckMapConfig
import tuner_sim as ts

# Exact official card IDs matching tuner_sim.build_titan_heavy_deck()
TITAN_HEAVY_IDS: Tuple[int, ...] = (251, 221, 97, 190, 144, 40, 70, 229, 201, 171, 25, 63, 59, 56, 57)
# Previous SmallSquare specialist deck (134c) kept as realistic compact sparring baseline
OLD_SMALLSQUARE_IDS: Tuple[int, ...] = (15, 36, 45, 52, 55, 61, 80, 103, 127, 137, 141, 150, 188, 233, 264)
# Previous WDiamond specialist & real-Switch zero-missing baselines for Rectangle / WDiamond sparring & seeds
OLD_WDIAMOND_IDS: Tuple[int, ...] = (25, 30, 40, 56, 57, 59, 63, 70, 95, 97, 144, 220, 251, 264, 265)
OPT_UNIV_IDS: Tuple[int, ...] = (6, 13, 27, 28, 40, 56, 57, 64, 96, 97, 111, 123, 188, 263, 265)
USER_D2_RECT_IDS: Tuple[int, ...] = (6, 13, 27, 28, 40, 56, 57, 64, 89, 97, 108, 123, 188, 220, 263)
USER_D4_WDIM_IDS: Tuple[int, ...] = (25, 30, 40, 56, 57, 59, 63, 70, 89, 92, 97, 144, 220, 221, 251)
RECT_MIRROR_SP_SEED: Tuple[int, ...] = (6, 16, 27, 28, 56, 57, 64, 73, 75, 92, 97, 123, 145, 150, 220)
RECT_0FR_COMPACT_SEED: Tuple[int, ...] = (6, 13, 27, 28, 40, 56, 57, 64, 73, 86, 88, 92, 123, 145, 248)
RECT_OWN36_FIX_SEED: Tuple[int, ...] = (6, 13, 27, 28, 40, 56, 57, 64, 92, 97, 123, 145, 188, 220, 263)
RECT_V32_IDS: Tuple[int, ...] = (6, 13, 27, 28, 40, 56, 57, 64, 73, 86, 92, 97, 123, 145, 220)
SQUARE_V32_SEED: Tuple[int, ...] = (6, 13, 27, 28, 33, 40, 56, 57, 64, 92, 97, 123, 188, 220, 263)
SQUARE_0B_SEED: Tuple[int, ...] = (6, 13, 27, 28, 30, 40, 56, 57, 64, 92, 97, 123, 188, 220, 263)
OLD_CROSS_IDS: Tuple[int, ...] = (6, 13, 28, 40, 56, 57, 64, 96, 97, 98, 111, 123, 145, 188, 265)
CROSS_D6_248_IDS: Tuple[int, ...] = (6, 13, 28, 40, 56, 57, 64, 89, 97, 108, 123, 145, 188, 220, 248)
CROSS_0B_SEED: Tuple[int, ...] = (13, 27, 28, 30, 57, 61, 64, 73, 89, 92, 97, 120, 145, 220, 263)
CROSS_LAD2F_SEED: Tuple[int, ...] = (6, 13, 27, 28, 40, 56, 57, 64, 92, 97, 123, 145, 188, 264, 265)
CROSS_V32_SEED: Tuple[int, ...] = OPT_UNIV_IDS
COMPACT_STAGE_CELL_LIMIT: int = 145
MAX_NO_SP_CARDS_IN_DECK: int = 2

# Worker process globals (populated once per spawned worker)
_W_DB: Optional[Dict[str, Any]] = None
_W_BRIDGE: Optional[TableturfCoreBridge] = None
_W_SIM: Optional[ts.TableturfMatchSim] = None
_W_MAPS: Optional[Dict[str, ts.MapSpec]] = None
_W_CARDS: Optional[Dict[int, HandCardInfo]] = None
_W_WEIGHTS: Optional[Dict[str, WeightsConfig]] = None


def _opt_worker_init(db_path: str) -> None:
    global _W_DB, _W_BRIDGE, _W_SIM, _W_MAPS, _W_CARDS, _W_WEIGHTS
    _W_DB = load_official_db(Path(db_path))
    _W_BRIDGE = TableturfCoreBridge()
    _W_SIM = ts.TableturfMatchSim(_W_BRIDGE)
    _W_MAPS = {s["code_name"]: stage_to_map_spec(s) for s in _W_DB["stages"]}
    _W_CARDS = {int(c["number"]): card_to_hand_info(c) for c in _W_DB["cards"]}

    v32_default = _W_BRIDGE.get_default_weights()

    npc_aggr = ts.lv3_rush_wall_weights()
    npc_aggr.ply2_discount_pct = 0
    npc_bal = ts.lv3_greedy_big_weights()
    npc_bal.ply2_discount_pct = 0
    npc_sp = ts.lv3_sp_nuker_weights()
    npc_sp.ply2_discount_pct = 0

    npc_aggr_2p = ts.lv3_rush_wall_weights()
    npc_aggr_2p.ply2_discount_pct = 45
    npc_bal_2p = ts.lv3_greedy_big_weights()
    npc_bal_2p.ply2_discount_pct = 40

    _W_WEIGHTS = {
        "v31": v32_default,  # Preserved key mapped to live C99 DLL defaults (V3.2)
        "v32": v32_default,
        "Aggressive": npc_aggr,
        "Balance": npc_bal,
        "AccumulateSpecial": npc_sp,
        "Aggressive_2P": npc_aggr_2p,
        "Balance_2P": npc_bal_2p,
    }


def _opt_eval_batch(
    payload: List[Tuple[int, str, Tuple[int, ...], str, Tuple[int, ...], int, int]]
) -> List[Tuple[int, float, int, int]]:
    """Run side-swapped pairs: returns [(group_idx, win_pts_out_of_2, diff_sum, is_npc), ...]."""
    assert _W_SIM is not None and _W_MAPS is not None and _W_CARDS is not None and _W_WEIGHTS is not None
    w_self = _W_WEIGHTS["v31"]
    out: List[Tuple[int, float, int, int]] = []
    for g_idx, map_code, cand_ids, opp_w_key, opp_ids, seed, is_npc in payload:
        mspec = _W_MAPS[map_code]
        cand_cards = [_W_CARDS[cid] for cid in cand_ids]
        opp_cards = cand_cards if not opp_ids else [_W_CARDS[cid] for cid in opp_ids]
        w_opp = _W_WEIGHTS[opp_w_key]

        r1 = _W_SIM.play_match(
            w_self, w_opp, seed=seed, map_spec=mspec,
            deck_a_cards=cand_cards, deck_b_cards=opp_cards,
        )
        r2 = _W_SIM.play_match(
            w_opp, w_self, seed=seed, map_spec=mspec,
            deck_a_cards=opp_cards, deck_b_cards=cand_cards,
        )
        d1 = r1.diff
        d2 = -r2.diff
        wp = (1.0 if d1 > 0 else (0.5 if d1 == 0 else 0.0)) + (1.0 if d2 > 0 else (0.5 if d2 == 0 else 0.0))
        out.append((g_idx, wp, d1 + d2, is_npc))
    return out


def _eval_decks_parallel(
    pool: ProcessPoolExecutor,
    tasks: List[Tuple[int, str, Tuple[int, ...], str, Tuple[int, ...], int, int]],
    num_groups: int,
    workers: int,
) -> List[Dict[str, float]]:
    """Dispatch paired tasks across workers and aggregate NPC / V3.1 Master stats per group."""
    if not tasks:
        return [{"wr_npc": 0.5, "wr_v31": 0.5, "wr": 0.5, "diff": 0.0, "n": 0.0} for _ in range(num_groups)]
    n_chunks = min(len(tasks), max(workers * 3, num_groups))
    chunks: List[List[Tuple[int, str, Tuple[int, ...], str, Tuple[int, ...], int, int]]] = [[] for _ in range(n_chunks)]
    for i, item in enumerate(tasks):
        chunks[i % n_chunks].append(item)

    npc_w = [0.0] * num_groups
    npc_n = [0] * num_groups
    mas_w = [0.0] * num_groups
    mas_n = [0] * num_groups
    tot_d = [0] * num_groups

    for batch_out in pool.map(_opt_eval_batch, [c for c in chunks if c]):
        for g_idx, wp, ds, is_npc in batch_out:
            tot_d[g_idx] += ds
            if is_npc:
                npc_w[g_idx] += wp
                npc_n[g_idx] += 2
            else:
                mas_w[g_idx] += wp
                mas_n[g_idx] += 2

    res: List[Dict[str, float]] = []
    for g in range(num_groups):
        tn = npc_n[g] + mas_n[g]
        wn = (npc_w[g] / npc_n[g]) if npc_n[g] > 0 else 0.5
        wm = (mas_w[g] / mas_n[g]) if mas_n[g] > 0 else 0.5
        w_all = ((npc_w[g] + mas_w[g]) / tn) if tn > 0 else 0.5
        d_all = (tot_d[g] / float(tn)) if tn > 0 else 0.0
        res.append({"wr_npc": wn, "wr_v31": wm, "wr": w_all, "diff": d_all, "n": float(tn)})
    return res


def _is_compact_stage(stage: Optional[Dict[str, Any]]) -> bool:
    return stage is not None and int(stage["playable_cells"]) <= COMPACT_STAGE_CELL_LIMIT


def _build_compact_stage_opponent_mix(
    db: Dict[str, Any], map_code: str
) -> Tuple[List[Tuple[str, Tuple[int, ...], int]], List[Tuple[str, Tuple[int, ...], int]]]:
    """Return realistic NPC (40%) and Master/2-Ply (60%) opponent pools for compact boards (<=145c)."""
    presets = db["preset_decks"]
    marigold = tuple(presets["MiniGame_Mother"])
    fred = tuple(presets["MiniGame_GearShopShoes_Fsodr"])
    # Weight Marigold (real-Switch boss) 2:1 over Fred; avoid TITAN_HEAVY punching bag on compact boards
    stage_npcs = [n for n in db["npcs"] if n["lv3_map"] == map_code]
    if not stage_npcs:
        return [("Balance", marigold, 1)], [("v32", marigold, 0)]
    npc_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("Balance", marigold, 1),
        ("Balance", marigold, 1),
        ("Aggressive", fred, 1),
        ("Balance", marigold, 1),
    ]
    master_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("v32", marigold, 0),
        ("Balance_2P", marigold, 0),
        ("v32", fred, 0),
        ("v32", OLD_SMALLSQUARE_IDS, 0),
        ("v32", marigold, 0),
        ("Aggressive_2P", fred, 0),
    ]
    return npc_slots, master_slots


def _build_rectangle_opponent_mix(
    db: Dict[str, Any]
) -> Tuple[List[Tuple[str, Tuple[int, ...], int]], List[Tuple[str, Tuple[int, ...], int]]]:
    """Return balanced Clone-Jelly Mirror (40%) + Frye/Jelly/UniversalV32 mix (60% Master) for Rectangle."""
    presets = db["preset_decks"]
    utsuho = tuple(presets["MiniGame_Utsuho"])
    kur1 = tuple(presets["MiniGame_Kurage1"])
    npc_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("Balance", (), 1),              # Clone Jelly 1P (100% Mirror)
        ("Balance", (), 1),
        ("Balance", utsuho, 1),
        ("Balance", kur1, 1),
    ]
    master_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("Balance_2P", (), 0),           # Clone Jelly 2P (100% Mirror)
        ("Balance_2P", (), 0),
        ("Balance_2P", utsuho, 0),
        ("v32", utsuho, 0),
        ("v32", OPT_UNIV_IDS, 0),        # Anchor against overall best non-mirror deck
        ("v32", USER_D2_RECT_IDS, 0),    # Anchor against real Switch deck=2
    ]
    return npc_slots, master_slots


def _build_wdiamond_opponent_mix(
    db: Dict[str, Any]
) -> Tuple[List[Tuple[str, Tuple[int, ...], int]], List[Tuple[str, Tuple[int, ...], int]]]:
    """Return realistic Li'l Judd / Shelly mix for WDiamond."""
    presets = db["preset_decks"]
    judge_jr = tuple(presets["MiniGame_JudgeJr"])
    shelly = tuple(presets["MiniGame_WeaponShop_Fsodr"])
    npc_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("Balance", judge_jr, 1),
        ("Balance", judge_jr, 1),
        ("Balance", judge_jr, 1),
        ("Balance", shelly, 1),
    ]
    master_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("Balance_2P", judge_jr, 0),
        ("Balance_2P", judge_jr, 0),
        ("v32", judge_jr, 0),
        ("v32", judge_jr, 0),
        ("Balance_2P", shelly, 0),
        ("v32", OLD_WDIAMOND_IDS, 0),
    ]
    return npc_slots, master_slots


def _build_square_opponent_mix(
    db: Dict[str, Any]
) -> Tuple[List[Tuple[str, Tuple[int, ...], int]], List[Tuple[str, Tuple[int, ...], int]]]:
    """Return realistic Mr. Coco Aggressive (heaviest weight) + Jel / Callie mix for Square."""
    presets = db["preset_decks"]
    mrcoco = tuple(presets["MiniGame_GearShopShoes"])
    jel = tuple(presets["MiniGame_GearShopClothes"])
    callie = tuple(presets["MiniGame_Aori"])
    npc_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("Aggressive", mrcoco, 1),
        ("Aggressive", mrcoco, 1),
        ("Balance", jel, 1),
        ("Aggressive", callie, 1),
    ]
    master_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("Aggressive_2P", mrcoco, 0),
        ("Aggressive_2P", mrcoco, 0),
        ("v32", mrcoco, 0),
        ("v32", mrcoco, 0),
        ("Aggressive_2P", callie, 0),
        ("v32", RECT_V32_IDS, 0),
    ]
    return npc_slots, master_slots


def _build_cross_opponent_mix(
    db: Dict[str, Any]
) -> Tuple[List[Tuple[str, Tuple[int, ...], int]], List[Tuple[str, Tuple[int, ...], int]]]:
    """Return realistic Judd Balance (heaviest weight) + Sheldon / Cuttlefish mix for Cross."""
    presets = db["preset_decks"]
    judd = tuple(presets["MiniGame_Judge"])
    sheldon = tuple(presets["MiniGame_WeaponShop"])
    cuttle = tuple(presets["MiniGame_Atarime"])
    npc_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("Balance", judd, 1),
        ("Balance", judd, 1),
        ("AccumulateSpecial", sheldon, 1),
        ("Balance", cuttle, 1),
    ]
    master_slots: List[Tuple[str, Tuple[int, ...], int]] = [
        ("Balance_2P", judd, 0),
        ("Balance_2P", judd, 0),
        ("v32", judd, 0),
        ("v32", judd, 0),
        ("Balance_2P", cuttle, 0),
        ("v32", cuttle, 0),
    ]
    return npc_slots, master_slots


def _get_custom_stage_mix(
    db: Dict[str, Any], stage: Optional[Dict[str, Any]]
) -> Optional[Tuple[List[Tuple[str, Tuple[int, ...], int]], List[Tuple[str, Tuple[int, ...], int]], float]]:
    if _is_compact_stage(stage):
        npc_slots, master_slots = _build_compact_stage_opponent_mix(db, str(stage["code_name"]))
        return npc_slots, master_slots, 0.40
    if stage is not None and str(stage["code_name"]) == "Rectangle":
        npc_slots, master_slots = _build_rectangle_opponent_mix(db)
        return npc_slots, master_slots, 0.40
    if stage is not None and str(stage["code_name"]) == "WDiamond":
        npc_slots, master_slots = _build_wdiamond_opponent_mix(db)
        return npc_slots, master_slots, 0.40
    if stage is not None and str(stage["code_name"]) == "Square":
        npc_slots, master_slots = _build_square_opponent_mix(db)
        return npc_slots, master_slots, 0.40
    if stage is not None and str(stage["code_name"]) == "Cross":
        npc_slots, master_slots = _build_cross_opponent_mix(db)
        return npc_slots, master_slots, 0.40
    return None


def _build_stage_opponents(db: Dict[str, Any]) -> Dict[str, List[Tuple[str, Tuple[int, ...], int]]]:
    """Return {stage_code: [(opp_weight_key, opp_deck_ids, is_npc), ...]} for every official stage."""
    presets = db["preset_decks"]
    by_stage: Dict[str, List[Tuple[str, Tuple[int, ...], int]]] = {}
    for st in db["stages"]:
        code = str(st["code_name"])
        custom_mix = _get_custom_stage_mix(db, st)
        if custom_mix is not None:
            npc_slots, master_slots, _ = custom_mix
            by_stage[code] = npc_slots + master_slots
            continue

        stage_npcs = [n for n in db["npcs"] if n["lv3_map"] == code]
        pool: List[Tuple[str, Tuple[int, ...], int]] = []
        # 60% NPC matchups, 40% V3.2 Master sparring using official decks + TITAN_HEAVY
        npc_slots = []
        master_slots = []
        for n in stage_npcs:
            did = tuple(presets[n["lv3_deck"]])
            npc_slots.append((str(n["lv3_ai_type"]), did, 1))
            master_slots.append(("v32", did, 0))
        master_slots.append(("v32", TITAN_HEAVY_IDS, 0))
        pool.extend(npc_slots * 3)
        pool.extend(master_slots * 2)
        by_stage[code] = pool
    return by_stage


def _normalize_deck(card_ids: Sequence[int]) -> Tuple[int, ...]:
    uniq = sorted({int(x) for x in card_ids})
    if len(uniq) != 15:
        raise ValueError(f"Deck must have exactly 15 unique cards, got {len(uniq)}")
    return tuple(uniq)


def _deck_stats(cards_by_id: Dict[int, Dict[str, Any]], deck_ids: Sequence[int]) -> Dict[str, Any]:
    cs = [cards_by_id[cid] for cid in deck_ids]
    tot = sum(int(c["cell_count"]) for c in cs)
    sp_sum = sum(int(c["sp_cost"]) for c in cs)
    craft_bits = sum(int(c["craft_bits"]) for c in cs)
    tiny = sum(1 for c in cs if c["cell_count"] <= 5)
    mid = sum(1 for c in cs if 6 <= c["cell_count"] <= 9)
    big = sum(1 for c in cs if 10 <= c["cell_count"] <= 13)
    giant = sum(1 for c in cs if c["cell_count"] >= 14)
    fresh = sum(1 for c in cs if c["rarity"] == "Fresh")
    return {
        "total_cells": tot,
        "avg_cells": round(tot / 15.0, 2),
        "total_sp_cost": sp_sum,
        "craft_bits": craft_bits,
        "fresh_count": fresh,
        "curve": {"tiny_le5": tiny, "mid_6_9": mid, "big_10_13": big, "giant_ge14": giant},
    }


def _build_allowed_card_pool(
    db: Dict[str, Any],
    allow_fresh_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    exclude_ids: Optional[set[int]] = None,
) -> Optional[set[int]]:
    """Return allowed card ID set, or None when unconstrained."""
    if allow_fresh_ids is None and max_fresh < 0 and not exclude_ids:
        return None
    excl = exclude_ids or set()
    allowed: set[int] = set()
    for c in db["cards"]:
        cid = int(c["number"])
        if cid in excl:
            continue
        if c["rarity"] == "Fresh":
            if max_fresh == 0:
                continue
            if allow_fresh_ids is not None and cid not in allow_fresh_ids:
                continue
        allowed.add(cid)
    return allowed


def _is_deck_eligible(
    deck_ids: Sequence[int],
    cards_by_id: Dict[int, Dict[str, Any]],
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> bool:
    if len(deck_ids) != 15 or len(set(deck_ids)) != 15:
        return False
    fresh_cnt = 0
    no_sp_cnt = 0
    for cid in deck_ids:
        if allowed_ids is not None and cid not in allowed_ids:
            return False
        c = cards_by_id[cid]
        if c["rarity"] == "Fresh":
            fresh_cnt += 1
        if not bool(c["has_special"]):
            no_sp_cnt += 1
    if max_fresh >= 0 and fresh_cnt > max_fresh:
        return False
    if max_no_sp >= 0 and no_sp_cnt > max_no_sp:
        return False
    return True


def _repair_deck_to_pool(
    base_ids: Tuple[int, ...],
    cards_by_id: Dict[int, Dict[str, Any]],
    ranked_cards: List[Dict[str, Any]],
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> Optional[Tuple[int, ...]]:
    """Replace disallowed/excess-Fresh/excess-no-SP slots with closest high-prior legal alternatives."""
    kept: List[int] = []
    drop_ccs: List[int] = []
    fresh_cnt = 0
    no_sp_cnt = 0

    for cid in base_ids:
        c = cards_by_id[cid]
        bad = allowed_ids is not None and cid not in allowed_ids
        if not bad and max_fresh >= 0 and c["rarity"] == "Fresh" and fresh_cnt >= max_fresh:
            bad = True
        if not bad and max_no_sp >= 0 and (not bool(c["has_special"])) and no_sp_cnt >= max_no_sp:
            bad = True
        if bad:
            drop_ccs.append(int(c["cell_count"]))
        else:
            kept.append(cid)
            if c["rarity"] == "Fresh":
                fresh_cnt += 1
            if not bool(c["has_special"]):
                no_sp_cnt += 1

    used = set(kept)
    for target_cc in drop_ccs:
        pool_sorted = sorted(
            (
                c
                for c in ranked_cards
                if int(c["number"]) not in used
                and (allowed_ids is None or int(c["number"]) in allowed_ids)
                and (max_fresh < 0 or c["rarity"] != "Fresh" or fresh_cnt < max_fresh)
                and (max_no_sp < 0 or bool(c["has_special"]) or no_sp_cnt < max_no_sp)
            ),
            key=lambda c: (0 if abs(int(c["cell_count"]) - target_cc) <= 1 else abs(int(c["cell_count"]) - target_cc)),
        )
        if not pool_sorted:
            return None
        pick = pool_sorted[0]
        pcid = int(pick["number"])
        kept.append(pcid)
        used.add(pcid)
        if pick["rarity"] == "Fresh":
            fresh_cnt += 1
        if not bool(pick["has_special"]):
            no_sp_cnt += 1
    return _normalize_deck(kept) if _is_deck_eligible(kept, cards_by_id, allowed_ids, max_fresh, max_no_sp) else None


def _card_stage_prior(c: Dict[str, Any], stage: Optional[Dict[str, Any]] = None) -> float:
    """Domain heuristic prior used only to bias seed creation and mutation proposals."""
    cc = float(c["cell_count"])
    sp = max(1.0, float(c["sp_cost"]))
    comp = float(c["compactness"])
    reach = float(c["reach"])
    sp_eff = float(c["sp_eff"])
    ease = float(c["sp_surround_ease"]) / 8.0
    max_dim = max(int(c["bbox_h"]), int(c["bbox_w"]))
    has_sp = bool(c["has_special"])
    is_3sp_nuke = (not has_sp) and int(c["sp_cost"]) == 3 and int(c["cell_count"]) == 12

    if _is_compact_stage(stage):
        # Compact SmallSquare (10x10=100c): reward compact 4-10c SP builders, <=4x4 shapes,
        # and compact 3-4sp finishers; penalize oversized bboxes (>=6), >=14c giants, and 6x6 no-SP bricks.
        score = 0.45 * cc + 4.0 * sp_eff + 5.5 * comp + 4.5 * ease
        if 4 <= cc <= 10 and has_sp:
            score += 3.5
        if max_dim <= 4:
            score += 3.0
        elif max_dim >= 6:
            score -= 4.5 * float(max_dim - 5)
        if 8 <= cc <= 13 and int(c["sp_cost"]) <= 4 and max_dim <= 5:
            score += 2.5
        if cc <= 4:
            score += 2.8 + 2.0 * comp - 0.4 * sp
        if cc >= 14:
            score -= 3.2 * (cc - 13.0)
        if is_3sp_nuke:
            if max_dim <= 4:
                score += 5.5
            elif max_dim <= 5:
                score += 1.5
            else:
                score -= 5.5
        return score

    # Base value favors versatile high ink, efficient SP cost, easy SP activation, and compact shape
    score = 0.9 * cc + 2.2 * sp_eff + 2.8 * comp + 2.0 * ease
    if cc <= 4:
        score += 3.5 + 2.0 * comp - 0.5 * sp  # Micro-cards are valuable late fillers
    if is_3sp_nuke:
        score += 3.0  # 12c/3sp special-weapon finishers

    if stage is not None:
        code = str(stage["code_name"])
        cells = int(stage["playable_cells"])
        if code == "ManyHole":
            score += 3.0 * comp + 2.5 * sp_eff - 1.0 * max(0.0, cc - 13.0)
            if cc <= 10:
                score += 2.0
            if is_3sp_nuke:
                score += 6.0
        elif bool(stage["has_prepainted"]) or code == "ManySp":
            score += 3.5 * sp_eff + 3.0 * ease
            if cc <= 5:
                score += 2.0
            if is_3sp_nuke:
                score += 7.5
        elif code == "Rectangle":
            min_dim = min(int(c["bbox_h"]), int(c["bbox_w"]))
            score = 0.80 * cc + 2.8 * sp_eff + 3.2 * comp + 2.6 * ease
            if cc <= 4:
                score += 3.5 + 2.0 * comp - 0.5 * sp
            if is_3sp_nuke:
                score += 4.5 if max_dim <= 5 else 2.5
            if 14 <= cc <= 16 and min_dim <= 5:
                score += 1.5
            elif cc >= 15 and min_dim >= 6 and max_dim >= 6:
                score -= 2.0  # 6x6 / 7x6 brick penalty in 9-col Mirror corridor
            if max_dim <= 5:
                score += 1.0
            return score
        elif code == "WDiamond":
            min_dim = min(int(c["bbox_h"]), int(c["bbox_w"]))
            score = 0.90 * cc + 2.5 * sp_eff + 3.0 * comp + 2.3 * ease + 0.7 * reach
            if cc <= 4:
                score += 3.2 + 2.0 * comp - 0.5 * sp
            if reach >= 7 and cc >= 15:
                score += 2.5
            if int(c["sp_surround_ease"]) >= 5:
                score += 1.5
            if 8 <= cc <= 13:
                score += 1.5
            if is_3sp_nuke:
                score += 4.0
            if max_dim >= 7 and min_dim >= 6 and int(c["sp_surround_ease"]) <= 2:
                score -= 1.5
            return score
        elif code == "Square":
            min_dim = min(int(c["bbox_h"]), int(c["bbox_w"]))
            score = 0.85 * cc + 2.8 * sp_eff + 3.6 * comp + 2.8 * ease
            if cc <= 4:
                score += 3.5 + 2.0 * comp - 0.5 * sp
            if is_3sp_nuke:
                score += 5.0 if max_dim <= 5 else (3.5 if min_dim <= 3 else 1.0)
            if 12 <= cc <= 16 and min_dim <= 5:
                score += 2.0
            if max_dim <= 5:
                score += 1.5
            if min_dim >= 6 and max_dim >= 6:
                score -= 2.5
            if cc >= 16 and int(c["sp_surround_ease"]) <= 2:
                score -= 2.5
            return score
        elif code == "Cross":
            min_dim = min(int(c["bbox_h"]), int(c["bbox_w"]))
            score = 0.90 * cc + 2.6 * sp_eff + 2.8 * comp + 2.8 * ease + 1.1 * reach
            if cc <= 4:
                score += 3.2 + 2.0 * comp - 0.5 * sp
            if reach >= 7 and min_dim <= 5:
                score += 3.0
            if int(c["sp_surround_ease"]) >= 5:
                score += 2.0
            if is_3sp_nuke:
                score += 4.5 if min_dim <= 5 else 2.0
            if min_dim >= 6 and max_dim >= 6 and int(c["sp_surround_ease"]) <= 2:
                score -= 2.5
            return score
        else:
            if is_3sp_nuke:
                score += 3.5
            if cells >= 240:
                score += 0.5 * cc
            if int(stage["cols"]) >= 16 or code in ("IShape", "SShape", "Zigzag", "Divide"):
                score += 1.0 * reach
            if bool(stage["multi_spawn"]):
                score += 2.0 * sp_eff
    return score


def _fill_greedy_deck(
    all_cards: List[Dict[str, Any]],
    score_fn,
    curve_targets: Tuple[int, int, int, int],
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
    max_fresh: int = -1,
) -> Tuple[int, ...]:
    """Build a legal 15-unique-card deck honoring curve counts and no-SP / Fresh caps."""
    buckets: List[List[Dict[str, Any]]] = [[], [], [], []]
    for c in all_cards:
        cc = int(c["cell_count"])
        b_idx = 0 if cc <= 5 else (1 if cc <= 9 else (2 if cc <= 13 else 3))
        buckets[b_idx].append(c)

    chosen: List[int] = []
    used: set[int] = set()
    no_sp_cnt = 0
    fresh_cnt = 0

    for b_idx in (3, 2, 1, 0):
        cnt = curve_targets[b_idx]
        ranked = sorted(buckets[b_idx], key=lambda c: (-score_fn(c), int(c["number"])))
        taken = 0
        for c in ranked:
            if taken >= cnt:
                break
            cid = int(c["number"])
            if cid in used:
                continue
            is_no_sp = not bool(c["has_special"])
            is_fresh = c["rarity"] == "Fresh"
            if max_no_sp >= 0 and is_no_sp and no_sp_cnt >= max_no_sp:
                continue
            if max_fresh >= 0 and is_fresh and fresh_cnt >= max_fresh:
                continue
            chosen.append(cid)
            used.add(cid)
            taken += 1
            if is_no_sp:
                no_sp_cnt += 1
            if is_fresh:
                fresh_cnt += 1
        if taken < cnt:
            for c in ranked:
                if taken >= cnt:
                    break
                cid = int(c["number"])
                if cid in used:
                    continue
                is_no_sp = not bool(c["has_special"])
                is_fresh = c["rarity"] == "Fresh"
                if max_fresh >= 0 and is_fresh and fresh_cnt >= max_fresh:
                    continue
                if max_no_sp >= 0 and is_no_sp and no_sp_cnt >= max_no_sp:
                    continue
                chosen.append(cid)
                used.add(cid)
                taken += 1

    # Fallback top-up if any bucket had fewer eligible cards than requested
    if len(chosen) < 15:
        all_ranked = sorted(all_cards, key=lambda c: (-score_fn(c), int(c["number"])))
        for c in all_ranked:
            if len(chosen) >= 15:
                break
            cid = int(c["number"])
            if cid in used:
                continue
            is_no_sp = not bool(c["has_special"])
            is_fresh = c["rarity"] == "Fresh"
            if max_fresh >= 0 and is_fresh and fresh_cnt >= max_fresh:
                continue
            if max_no_sp >= 0 and is_no_sp and no_sp_cnt >= max_no_sp:
                continue
            chosen.append(cid)
            used.add(cid)
            if is_no_sp:
                no_sp_cnt += 1
            if is_fresh:
                fresh_cnt += 1
    return _normalize_deck(chosen[:15])


def _generate_seed_decks(
    db: Dict[str, Any],
    stage: Optional[Dict[str, Any]] = None,
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> List[Tuple[int, ...]]:
    """Build diverse legal 15-card archetypes + eligible preset decks."""
    pool_cards = [
        c for c in db["cards"]
        if (allowed_ids is None or int(c["number"]) in allowed_ids)
        and (max_fresh != 0 or c["rarity"] != "Fresh")
    ]
    cards_by_id = build_card_lookup(db)
    ranked_cards = sorted(pool_cards, key=lambda c: (-_card_stage_prior(c, stage), int(c["number"])))
    presets = db["preset_decks"]
    seeds: List[Tuple[int, ...]] = []
    code = str(stage["code_name"]) if stage is not None else ""

    if _is_compact_stage(stage):
        compact_curves: List[Tuple[str, Any, Tuple[int, int, int, int]]] = [
            ("compact_mid_0g", lambda c: _card_stage_prior(c, stage), (4, 7, 4, 0)),
            ("compact_mid_1g", lambda c: _card_stage_prior(c, stage), (4, 6, 4, 1)),
            ("compact_fast_98c", lambda c: _card_stage_prior(c, stage), (5, 7, 3, 0)),
            ("compact_105c", lambda c: _card_stage_prior(c, stage), (5, 6, 4, 0)),
            ("compact_clash_115c", lambda c: _card_stage_prior(c, stage) + (2.0 if c["has_special"] else 0.0), (3, 7, 4, 1)),
            ("compact_sp_loop", lambda c: 4.0 * c["sp_eff"] + 3.5 * c["compactness"] + (c["sp_surround_ease"] / 2.0) - (5.0 if max(c["bbox_h"], c["bbox_w"]) >= 6 else 0.0), (4, 8, 3, 0)),
            ("compact_micro", lambda c: _card_stage_prior(c, stage) + 1.5 * c["compactness"], (6, 6, 3, 0)),
            ("compact_budget", lambda c: _card_stage_prior(c, stage) - (50.0 if c["rarity"] == "Fresh" else 0.0), (4, 7, 4, 0)),
        ]
        for _, sfn, tgt in compact_curves:
            seeds.append(_fill_greedy_deck(pool_cards, sfn, tgt, max_no_sp=max_no_sp, max_fresh=max_fresh))
        seeds.append(_normalize_deck(OLD_SMALLSQUARE_IDS))
    else:
        curves: List[Tuple[str, Any, Tuple[int, int, int, int]]] = [
            ("balanced_135c", lambda c: _card_stage_prior(c, stage), (4, 3, 5, 3)),
            ("balanced_148c", lambda c: _card_stage_prior(c, stage) + 0.3 * c["cell_count"], (3, 3, 5, 4)),
            ("balanced_160c", lambda c: _card_stage_prior(c, stage) + 0.6 * c["cell_count"], (2, 2, 6, 5)),
            ("titan_max_ink", lambda c: 2.0 * c["cell_count"] + 2.0 * c["compactness"] - 0.5 * c["sp_cost"], (2, 1, 5, 7)),
            ("compact_box", lambda c: 6.0 * c["compactness"] + 1.0 * c["cell_count"] + 1.5 * c["sp_eff"] - 1.5 * max(0, c["reach"] - 5), (3, 4, 5, 3)),
            ("rush_reach", lambda c: 2.2 * c["reach"] + 1.0 * c["cell_count"] + 1.2 * c["sp_eff"], (3, 3, 5, 4)),
            ("sp_nuke_engine", lambda c: 3.5 * c["sp_eff"] + 3.0 * (c["sp_surround_ease"] / 8.0) + 0.7 * c["cell_count"], (3, 3, 6, 3)),
            ("special_3sp_spam", lambda c: (5.0 if c["sp_cost"] == 3 and c["cell_count"] == 12 else 0.0) + 3.0 * c["sp_eff"] + 2.0 * c["compactness"] + 0.6 * c["cell_count"], (3, 3, 6, 3)),
            ("clash_cut", lambda c: (4.0 if c["cell_count"] <= 6 else 0.0) + 2.5 * c["sp_eff"] + 2.5 * c["compactness"] + 0.5 * c["cell_count"], (4, 4, 4, 3)),
            ("curve_hybrid", lambda c: _card_stage_prior(c, stage) + (2.0 if c["sp_surround_ease"] >= 6 else 0.0), (3, 4, 4, 4)),
        ]
        if code in ("Rectangle", "WDiamond"):
            curves.extend([
                ("rect_wdim_3543", lambda c: _card_stage_prior(c, stage), (3, 5, 4, 3)),
                ("rect_wdim_2463", lambda c: _card_stage_prior(c, stage), (2, 4, 6, 3)),
                ("rect_wdim_2553", lambda c: _card_stage_prior(c, stage), (2, 5, 5, 3)),
                ("rect_wdim_2454", lambda c: _card_stage_prior(c, stage), (2, 4, 5, 4)),
                ("rect_wdim_2364", lambda c: _card_stage_prior(c, stage) + 0.4 * c["cell_count"], (2, 3, 6, 4)),
                ("rect_wdim_2355", lambda c: _card_stage_prior(c, stage) + 0.5 * c["cell_count"], (2, 3, 5, 5)),
            ])
        elif code == "Square":
            curves.extend([
                ("sq_2544", lambda c: _card_stage_prior(c, stage), (2, 5, 4, 4)),
                ("sq_2463", lambda c: _card_stage_prior(c, stage), (2, 4, 6, 3)),
                ("sq_2454", lambda c: _card_stage_prior(c, stage), (2, 4, 5, 4)),
                ("sq_3453", lambda c: _card_stage_prior(c, stage), (3, 4, 5, 3)),
                ("sq_2553", lambda c: _card_stage_prior(c, stage), (2, 5, 5, 3)),
                ("sq_2373", lambda c: _card_stage_prior(c, stage) + 0.2 * c["cell_count"], (2, 3, 7, 3)),
            ])
            seeds.extend([_normalize_deck(SQUARE_V32_SEED), _normalize_deck(SQUARE_0B_SEED), _normalize_deck(RECT_V32_IDS)])
        elif code == "Cross":
            curves.extend([
                ("cr_2454", lambda c: _card_stage_prior(c, stage), (2, 4, 5, 4)),
                ("cr_2364", lambda c: _card_stage_prior(c, stage), (2, 3, 6, 4)),
                ("cr_2463", lambda c: _card_stage_prior(c, stage), (2, 4, 6, 3)),
                ("cr_2544", lambda c: _card_stage_prior(c, stage), (2, 5, 4, 4)),
                ("cr_3363", lambda c: _card_stage_prior(c, stage) + 0.5 * c["reach"], (3, 3, 6, 3)),
                ("cr_2355", lambda c: _card_stage_prior(c, stage) + 0.4 * c["cell_count"], (2, 3, 5, 5)),
            ])
            seeds.extend([
                _normalize_deck(CROSS_V32_SEED),
                _normalize_deck(OLD_CROSS_IDS),
                _normalize_deck(CROSS_LAD2F_SEED),
                _normalize_deck(CROSS_0B_SEED),
                _normalize_deck(RECT_V32_IDS),
                _normalize_deck(CROSS_D6_248_IDS),
            ])
        for _, sfn, tgt in curves:
            seeds.append(_fill_greedy_deck(pool_cards, sfn, tgt, max_no_sp=max_no_sp, max_fresh=max_fresh))
        seeds.extend([_normalize_deck(TITAN_HEAVY_IDS), _normalize_deck(USER_D2_RECT_IDS), _normalize_deck(USER_D4_WDIM_IDS)])
    seeds.append(_normalize_deck(presets[db["starter_deck_id"]]))

    # Include map-resident official Lv.3 decks + top balanced preset decks
    if stage is not None:
        for n in db["npcs"]:
            if n["lv3_map"] == code:
                seeds.append(_normalize_deck(presets[n["lv3_deck"]]))
    for pname in ("MiniGame_Atarime", "MiniGame_Judge", "MiniGame_Utsuho", "MiniGame_Mother", "MiniGame_Mantaro"):
        if pname in presets:
            seeds.append(_normalize_deck(presets[pname]))

    # Repair external presets into allowed pool when constraints are active, and deduplicate
    seen: set[Tuple[int, ...]] = set()
    uniq_seeds: List[Tuple[int, ...]] = []
    for d in seeds:
        if not _is_deck_eligible(d, cards_by_id, allowed_ids, max_fresh, max_no_sp):
            rep = _repair_deck_to_pool(d, cards_by_id, ranked_cards, allowed_ids, max_fresh, max_no_sp)
            if rep is None:
                continue
            d = rep
        if d not in seen:
            seen.add(d)
            uniq_seeds.append(d)
    return uniq_seeds


def _mutate_or_crossover(
    elites: List[Tuple[int, ...]],
    prior_order: List[int],
    cards_by_id: Dict[int, Dict[str, Any]],
    rng: random.Random,
    seen: set[Tuple[int, ...]],
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> Optional[Tuple[int, ...]]:
    for _ in range(80):
        roll = rng.random()
        if roll < 0.30 and len(elites) >= 2:
            pa, pb = rng.sample(elites, 2)
            shared = [c for c in pa if c in pb]
            diff = [c for c in pa if c not in shared] + [c for c in pb if c not in shared]
            rng.shuffle(diff)
            cand = list(shared) + diff[: max(0, 15 - len(shared))]
            while len(cand) < 15:
                pool_fill = prior_order[:90]
                if not pool_fill:
                    break
                pick = rng.choice(pool_fill)
                if pick not in cand:
                    cand.append(pick)
            if len(cand) < 15:
                continue
            d = _normalize_deck(cand[:15])
        else:
            parent = list(elites[0] if rng.random() < 0.45 else rng.choice(elites))
            used = set(parent)
            m_roll = rng.random()
            if m_roll < 0.40:
                # Same-tier +-2c swap preserving deck mana/cell curve
                slot = rng.randrange(15)
                orig = cards_by_id[parent[slot]]
                cands = [
                    cid for cid in prior_order[:160]
                    if cid not in used and abs(int(cards_by_id[cid]["cell_count"]) - int(orig["cell_count"])) <= 2
                ]
                if not cands:
                    continue
                parent[slot] = rng.choice(cands[:12])
            elif m_roll < 0.75:
                # Full-pool top-prior curve swap
                slot = rng.randrange(15)
                cands = [cid for cid in prior_order[:140] if cid not in used]
                if not cands:
                    continue
                parent[slot] = rng.choice(cands[:28])
            else:
                # 2-card synergy swap (adjust curve or refresh two weak/redundant slots)
                slots = rng.sample(range(15), 2)
                cands = [cid for cid in prior_order[:140] if cid not in used]
                if len(cands) < 2:
                    continue
                picks = rng.sample(cands[: min(35, len(cands))], 2)
                parent[slots[0]] = picks[0]
                parent[slots[1]] = picks[1]
            d = _normalize_deck(parent)
        if not _is_deck_eligible(d, cards_by_id, allowed_ids, max_fresh, max_no_sp):
            continue
        if d not in seen:
            seen.add(d)
            return d
    return None


def _propose_polish_swaps(
    deck_ids: Tuple[int, ...],
    prior_order: List[int],
    cards_by_id: Dict[int, Dict[str, Any]],
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> List[Tuple[int, int, Tuple[int, ...]]]:
    """Return coordinate-descent 1-swap proposals (up to 3 targeted alts per slot) honoring pool caps."""
    used = set(deck_ids)
    proposals: List[Tuple[int, int, Tuple[int, ...]]] = []
    seen_decks: set[Tuple[int, ...]] = {deck_ids}
    avail = [cid for cid in prior_order if cid not in used and (allowed_ids is None or cid in allowed_ids)]
    for slot in range(15):
        orig_cc = int(cards_by_id[deck_ids[slot]]["cell_count"])
        same_cands = [cid for cid in avail if abs(int(cards_by_id[cid]["cell_count"]) - orig_cc) <= 1]
        light_cands = [cid for cid in avail if orig_cc - 4 <= int(cards_by_id[cid]["cell_count"]) <= orig_cc - 2]
        heavy_cands = [cid for cid in avail if orig_cc + 2 <= int(cards_by_id[cid]["cell_count"]) <= orig_cc + 5]
        picks: List[int] = []
        for pool_c in (same_cands, light_cands, heavy_cands):
            for cid in pool_c:
                if cid in picks:
                    continue
                lst = list(deck_ids)
                lst[slot] = cid
                nd = _normalize_deck(lst)
                if nd in seen_decks or not _is_deck_eligible(nd, cards_by_id, allowed_ids, max_fresh, max_no_sp):
                    continue
                picks.append(cid)
                seen_decks.add(nd)
                proposals.append((slot, cid, nd))
                break
    return proposals


def _build_map_tasks(
    map_code: str,
    decks: Sequence[Tuple[int, ...]],
    opp_pool: List[Tuple[str, Tuple[int, ...], int]],
    num_pairs: int,
    base_seed: int,
) -> List[Tuple[int, str, Tuple[int, ...], str, Tuple[int, ...], int, int]]:
    tasks: List[Tuple[int, str, Tuple[int, ...], str, Tuple[int, ...], int, int]] = []
    for g_idx, deck_ids in enumerate(decks):
        for p in range(num_pairs):
            w_key, opp_ids, is_npc = opp_pool[p % len(opp_pool)]
            tasks.append((g_idx, map_code, deck_ids, w_key, opp_ids, base_seed + p * 37, is_npc))
    return tasks


def _specialist_fitness(st: Dict[str, float]) -> float:
    return 0.55 * st["wr_npc"] + 0.45 * st["wr_v31"] + 0.004 * max(-35.0, min(35.0, st["diff"]))


def _optimize_single_map(
    db: Dict[str, Any],
    stage: Dict[str, Any],
    opp_pool: List[Tuple[str, Tuple[int, ...], int]],
    pool: ProcessPoolExecutor,
    workers: int,
    map_idx: int,
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
    generations: int = 10,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    code = str(stage["code_name"])
    cards_by_id = build_card_lookup(db)
    prior_order = [
        int(c["number"])
        for c in sorted(db["cards"], key=lambda x: (-_card_stage_prior(x, stage), int(x["number"])))
        if (allowed_ids is None or int(c["number"]) in allowed_ids)
        and (max_fresh != 0 or c["rarity"] != "Fresh")
    ]

    rng = random.Random(91000 + map_idx * 131)
    seeds = _generate_seed_decks(
        db, stage, allowed_ids=allowed_ids, max_fresh=max_fresh, max_no_sp=max_no_sp
    )[:18]
    seen: set[Tuple[int, ...]] = set(seeds)

    # Gen 0 seeds
    s_stats = _eval_decks_parallel(
        pool, _build_map_tasks(code, seeds, opp_pool, 10, 9200000 + map_idx * 5000), len(seeds), workers
    )
    pop = sorted(
        [(seeds[i], _specialist_fitness(s_stats[i]), s_stats[i]) for i in range(len(seeds))],
        key=lambda x: -x[1],
    )
    print(
        f"  [{code:12s}] Gen00 top={pop[0][1]:.4f} (NPC={pop[0][2]['wr_npc']*100:5.1f}% "
        f"V31={pop[0][2]['wr_v31']*100:5.1f}% diff={pop[0][2]['diff']:+5.2f})",
        flush=True,
    )

    for gen in range(1, generations + 1):
        elites = [p[0] for p in pop[:6]]
        children: List[Tuple[int, ...]] = []
        for _ in range(12):
            ch = _mutate_or_crossover(
                elites, prior_order, cards_by_id, rng, seen,
                allowed_ids=allowed_ids, max_fresh=max_fresh, max_no_sp=max_no_sp,
            )
            if ch is not None:
                children.append(ch)
        if not children:
            continue
        is_reseed_gen = gen in (7, generations)
        eval_decks = elites + children if is_reseed_gen else children
        n_pairs = 10 if gen <= 6 else 16
        seed_g = 9210000 + map_idx * 10000 + gen * 200
        stats = _eval_decks_parallel(
            pool, _build_map_tasks(code, eval_decks, opp_pool, n_pairs, seed_g), len(eval_decks), workers
        )
        if is_reseed_gen:
            pop = sorted(
                [(eval_decks[i], _specialist_fitness(stats[i]), stats[i]) for i in range(len(eval_decks))],
                key=lambda x: -x[1],
            )
        else:
            pop.extend((eval_decks[i], _specialist_fitness(stats[i]), stats[i]) for i in range(len(eval_decks)))
            pop.sort(key=lambda x: -x[1])
            pop = pop[:12]

    # Stage 2: Coordinate-descent 1-swap polish on the top candidate under common random numbers
    best_deck = pop[0][0]
    for _round in range(2):
        proposals = _propose_polish_swaps(
            best_deck, prior_order, cards_by_id,
            allowed_ids=allowed_ids, max_fresh=max_fresh, max_no_sp=max_no_sp,
        )
        if not proposals:
            break
        cand_list = [best_deck] + [p[2] for p in proposals]
        p_seed = 9400000 + map_idx * 5000 + _round * 500
        p_stats = _eval_decks_parallel(
            pool, _build_map_tasks(code, cand_list, opp_pool, 16, p_seed), len(cand_list), workers
        )
        base_fit = _specialist_fitness(p_stats[0])
        scored = [
            (proposals[i - 1][0], proposals[i - 1][1], _specialist_fitness(p_stats[i]), p_stats[i])
            for i in range(1, len(cand_list))
            if _specialist_fitness(p_stats[i]) > base_fit + 0.002
        ]
        if not scored:
            break
        scored.sort(key=lambda x: -x[2])
        lst = list(best_deck)
        lst[scored[0][0]] = scored[0][1]
        best_deck = _normalize_deck(lst)

    # Confirm final stats across 20 pairs (40 games) on train-eval seed
    fin_stat = _eval_decks_parallel(
        pool, _build_map_tasks(code, [best_deck], opp_pool, 20, 9490000 + map_idx * 1000), 1, workers
    )[0]
    dt = time.perf_counter() - t0
    print(
        f"  [{code:12s}] FINAL (1-swap polish, {dt:.1f}s): WR={fin_stat['wr']*100:5.1f}% "
        f"(NPC={fin_stat['wr_npc']*100:5.1f}% V31={fin_stat['wr_v31']*100:5.1f}% diff={fin_stat['diff']:+5.2f}) "
        f"cells={_deck_stats(cards_by_id, best_deck)['total_cells']} -> {list(best_deck)}",
        flush=True,
    )
    return {
        "map_code": code,
        "name_zh": stage["name_zh"],
        "name_en": stage["name_en"],
        "card_ids": list(best_deck),
        "deck_stats": _deck_stats(cards_by_id, best_deck),
        "train_eval": fin_stat,
    }


def optimize_all_maps(
    db: Dict[str, Any],
    opp_by_stage: Dict[str, List[Tuple[str, Tuple[int, ...], int]]],
    workers: int,
    target_map: Optional[str] = None,
    force: bool = False,
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> Dict[str, Any]:
    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    specialists: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_opt_worker_init, initargs=(str(_DEFAULT_DB_PATH),)) as pool:
        for idx, stage in enumerate(db["stages"]):
            code = str(stage["code_name"])
            cp_path = _CHECKPOINT_DIR / f"map_{code}.json"
            if target_map is not None and code != target_map:
                if cp_path.exists():
                    specialists[code] = json.loads(cp_path.read_text(encoding="utf-8"))
                continue
            if cp_path.exists() and not force:
                specialists[code] = json.loads(cp_path.read_text(encoding="utf-8"))
                print(f"  [{code:12s}] Loaded checkpoint -> {specialists[code]['card_ids']}", flush=True)
                continue
            res = _optimize_single_map(
                db, stage, opp_by_stage[code], pool, workers, idx,
                allowed_ids=allowed_ids, max_fresh=max_fresh, max_no_sp=max_no_sp,
            )
            cp_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            specialists[code] = res
    return specialists


def _eval_universal_decks(
    pool: ProcessPoolExecutor,
    db: Dict[str, Any],
    opp_by_stage: Dict[str, List[Tuple[str, Tuple[int, ...], int]]],
    decks: Sequence[Tuple[int, ...]],
    pairs_per_map: int,
    base_seed: int,
    workers: int,
) -> List[Dict[str, Any]]:
    stages = db["stages"]
    tasks: List[Tuple[int, str, Tuple[int, ...], str, Tuple[int, ...], int, int]] = []
    n_stages = len(stages)
    for d_idx, deck_ids in enumerate(decks):
        for m_idx, st in enumerate(stages):
            code = str(st["code_name"])
            opp_pool = opp_by_stage[code]
            grp = d_idx * n_stages + m_idx
            for p in range(pairs_per_map):
                w_key, opp_ids, is_npc = opp_pool[p % len(opp_pool)]
                tasks.append((grp, code, deck_ids, w_key, opp_ids, base_seed + m_idx * 500 + p * 37, is_npc))

    raw = _eval_decks_parallel(pool, tasks, len(decks) * n_stages, workers)
    summaries: List[Dict[str, Any]] = []
    for d_idx in range(len(decks)):
        per_map = raw[d_idx * n_stages : (d_idx + 1) * n_stages]
        wrs = sorted(x["wr"] for x in per_map)
        mean_wr = sum(wrs) / len(wrs)
        worst3 = sum(wrs[:3]) / 3.0
        mean_npc = sum(x["wr_npc"] for x in per_map) / len(per_map)
        mean_v31 = sum(x["wr_v31"] for x in per_map) / len(per_map)
        mean_diff = sum(x["diff"] for x in per_map) / len(per_map)
        fit = mean_wr + 0.35 * worst3 + 0.004 * max(-35.0, min(35.0, mean_diff))
        summaries.append(
            {
                "fitness": fit,
                "wr": mean_wr,
                "worst3_wr": worst3,
                "wr_npc": mean_npc,
                "wr_v31": mean_v31,
                "diff": mean_diff,
            }
        )
    return summaries


def optimize_universal_deck(
    db: Dict[str, Any],
    opp_by_stage: Dict[str, List[Tuple[str, Tuple[int, ...], int]]],
    specialists: Dict[str, Any],
    workers: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    cp_path = _CHECKPOINT_DIR / "universal_best.json"
    if cp_path.exists():
        loaded = json.loads(cp_path.read_text(encoding="utf-8"))
        print(f"  [Universal   ] Loaded checkpoint -> {loaded['card_ids']}", flush=True)
        return loaded

    cards_by_id = build_card_lookup(db)
    prior_order = [
        int(c["number"])
        for c in sorted(db["cards"], key=lambda x: (-_card_stage_prior(x, None), int(x["number"])))
    ]

    # Seed pool = top distinct per-map winners + universal expert heuristics
    raw_seeds: List[Tuple[int, ...]] = []
    for sp_res in sorted(specialists.values(), key=lambda x: -x["train_eval"]["wr"]):
        raw_seeds.append(_normalize_deck(sp_res["card_ids"]))
    raw_seeds.extend(_generate_seed_decks(db, None))
    seen: set[Tuple[int, ...]] = set()
    seeds: List[Tuple[int, ...]] = []
    for d in raw_seeds:
        if d not in seen:
            seen.add(d)
            seeds.append(d)
        if len(seeds) >= 16:
            break

    rng = random.Random(95000)
    with ProcessPoolExecutor(max_workers=workers, initializer=_opt_worker_init, initargs=(str(_DEFAULT_DB_PATH),)) as pool:
        s0 = _eval_universal_decks(pool, db, opp_by_stage, seeds, 2, 9500000, workers)
        pop = sorted([(seeds[i], s0[i]["fitness"], s0[i]) for i in range(len(seeds))], key=lambda x: -x[1])
        print(
            f"  [Universal   ] Gen00 top={pop[0][1]:.4f} (mean={pop[0][2]['wr']*100:5.1f}% "
            f"worst3={pop[0][2]['worst3_wr']*100:5.1f}% diff={pop[0][2]['diff']:+5.2f})",
            flush=True,
        )

        for gen in range(1, 11):
            elites = [p[0] for p in pop[:6]]
            children: List[Tuple[int, ...]] = []
            for _ in range(10):
                ch = _mutate_or_crossover(elites, prior_order, cards_by_id, rng, seen)
                if ch is not None:
                    children.append(ch)
            eval_decks = elites + children if gen in (7, 10) else children
            pairs_pm = 2 if gen <= 6 else 4
            stats = _eval_universal_decks(pool, db, opp_by_stage, eval_decks, pairs_pm, 9510000 + gen * 10000, workers)
            if gen in (7, 10):
                pop = sorted([(eval_decks[i], stats[i]["fitness"], stats[i]) for i in range(len(eval_decks))], key=lambda x: -x[1])
            else:
                pop.extend((eval_decks[i], stats[i]["fitness"], stats[i]) for i in range(len(eval_decks)))
                pop.sort(key=lambda x: -x[1])
                pop = pop[:12]

        # Stage 2: 1-swap polish evaluated across ALL 15 maps (4 pairs/map = 60 games/swap)
        best_deck = pop[0][0]
        proposals = _propose_polish_swaps(best_deck, prior_order, cards_by_id)
        if proposals:
            cand_list = [best_deck] + [p[2] for p in proposals]
            p_stats = _eval_universal_decks(pool, db, opp_by_stage, cand_list, 4, 9650000, workers)
            base_fit = p_stats[0]["fitness"]
            best_i = max(range(1, len(cand_list)), key=lambda i: p_stats[i]["fitness"])
            if p_stats[best_i]["fitness"] > base_fit + 0.002:
                best_deck = cand_list[best_i]

        fin = _eval_universal_decks(pool, db, opp_by_stage, [best_deck], 4, 9690000, workers)[0]

    res = {
        "card_ids": list(best_deck),
        "deck_stats": _deck_stats(cards_by_id, best_deck),
        "train_eval": fin,
    }
    cp_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [Universal   ] FINAL ({time.perf_counter()-t0:.1f}s): meanWR={fin['wr']*100:5.1f}% "
        f"worst3={fin['worst3_wr']*100:5.1f}% (NPC={fin['wr_npc']*100:5.1f}% V31={fin['wr_v31']*100:5.1f}% "
        f"diff={fin['diff']:+5.2f}) -> {list(best_deck)}",
        flush=True,
    )
    return res


def _budget_substitute(
    cards_by_id: Dict[int, Dict[str, Any]], cid: int, used_ids: set[int]
) -> Optional[Dict[str, Any]]:
    orig = cards_by_id[cid]
    if orig["rarity"] != "Fresh":
        return None
    best_sub = None
    best_dist = 1e9
    for cand in cards_by_id.values():
        ncid = int(cand["number"])
        if ncid in used_ids or cand["rarity"] == "Fresh":
            continue
        dist = (
            abs(int(cand["cell_count"]) - int(orig["cell_count"])) * 1.2
            + abs(int(cand["sp_cost"]) - int(orig["sp_cost"])) * 1.5
            + abs(int(cand["reach"]) - int(orig["reach"])) * 0.6
            + abs(float(cand["compactness"]) - float(orig["compactness"])) * 2.0
            - float(cand["sp_eff"]) * 0.4
        )
        if dist < best_dist:
            best_dist = dist
            best_sub = cand
    if best_sub is None:
        return None
    return {
        "number": int(best_sub["number"]),
        "name_zh": str(best_sub["name_zh"]).replace("\n", " "),
        "name_en": str(best_sub["name_en"]).replace("\n", " "),
        "rarity": best_sub["rarity"],
        "craft_bits": best_sub["craft_bits"],
        "cell_count": best_sub["cell_count"],
        "sp_cost": best_sub["sp_cost"],
    }


def _enrich_deck_cards(cards_by_id: Dict[int, Dict[str, Any]], card_ids: Sequence[int]) -> List[Dict[str, Any]]:
    used_with_subs = set(int(x) for x in card_ids)
    out: List[Dict[str, Any]] = []
    for cid in sorted(card_ids, key=lambda x: (-int(cards_by_id[int(x)]["cell_count"]), int(cards_by_id[int(x)]["sp_cost"]), int(x))):
        c = cards_by_id[int(cid)]
        role = (
            "核心主力/终结大牌" if c["cell_count"] >= 14 else
            "中坚扩盘/压制" if c["cell_count"] >= 10 else
            "骨架推进/攒SP" if c["cell_count"] >= 6 else
            "精密补孔/切入SP"
        )
        sub = _budget_substitute(cards_by_id, int(cid), used_with_subs)
        if sub is not None:
            used_with_subs.add(int(sub["number"]))
        entry = {
            "number": int(c["number"]),
            "name_zh": str(c["name_zh"]).replace("\n", " "),
            "name_en": str(c["name_en"]).replace("\n", " "),
            "rarity": c["rarity"],
            "craft_bits": int(c["craft_bits"]),
            "cell_count": int(c["cell_count"]),
            "sp_cost": int(c["sp_cost"]),
            "bbox": f"{c['bbox_h']}x{c['bbox_w']}",
            "role": role,
            "budget_substitute": sub,
        }
        out.append(entry)
    return out


def _confirm_fitness(st: Dict[str, float]) -> float:
    return 0.60 * st["wr_npc"] + 0.40 * st["wr_v31"] + 0.004 * max(-35.0, min(35.0, st["diff"]))


def _build_validation_opp_tasks(
    db: Dict[str, Any],
    map_code: str,
    decks: Sequence[Tuple[int, ...]],
    num_pairs: int,
    base_seed: int,
) -> List[Tuple[int, str, Tuple[int, ...], str, Tuple[int, ...], int, int]]:
    """Build CRN task batch matching the validation opponent mix."""
    stage = next(s for s in db["stages"] if s["code_name"] == map_code)
    tasks: List[Tuple[int, str, Tuple[int, ...], str, Tuple[int, ...], int, int]] = []
    custom_mix = _get_custom_stage_mix(db, stage)
    if custom_mix is not None:
        npc_slots, master_slots, npc_ratio = custom_mix
        n_npc = int(round(num_pairs * npc_ratio))
        n_mas = max(0, num_pairs - n_npc)
        for g_idx, deck_ids in enumerate(decks):
            for p in range(n_npc):
                w_key, opp_d, is_npc = npc_slots[p % len(npc_slots)]
                tasks.append((g_idx, map_code, deck_ids, w_key, opp_d, base_seed + p * 29, is_npc))
            for p in range(n_mas):
                w_key, opp_d, is_npc = master_slots[p % len(master_slots)]
                tasks.append((g_idx, map_code, deck_ids, w_key, opp_d, base_seed + 2500 + p * 29, is_npc))
        return tasks

    stage_npcs = [n for n in db["npcs"] if n["lv3_map"] == map_code]
    presets = db["preset_decks"]
    n_npc = int(round(num_pairs * 0.65))
    n_mas = max(0, num_pairs - n_npc)
    master_decks = [tuple(presets[n["lv3_deck"]]) for n in stage_npcs] + [_normalize_deck(TITAN_HEAVY_IDS)]

    for g_idx, deck_ids in enumerate(decks):
        for p in range(n_npc):
            npc = stage_npcs[p % len(stage_npcs)]
            opp_d = tuple(presets[npc["lv3_deck"]])
            tasks.append((g_idx, map_code, deck_ids, str(npc["lv3_ai_type"]), opp_d, base_seed + p * 29, 1))
        for p in range(n_mas):
            opp_d = master_decks[p % len(master_decks)]
            tasks.append((g_idx, map_code, deck_ids, "v32", opp_d, base_seed + 2500 + p * 29, 0))
    return tasks


def _replace_deck_slots(
    base_ids: Tuple[int, ...],
    cards_by_id: Dict[int, Dict[str, Any]],
    ranked_cards: List[Dict[str, Any]],
    drop_filter,
    drop_sort_key,
    add_filter,
    count: int = 3,
) -> Tuple[int, ...]:
    """Replace up to `count` filtered slots in `base_ids` with highest-prior unused candidates."""
    base_set = set(base_ids)
    drop_pool = [cid for cid in base_ids if drop_filter(cards_by_id[cid])]
    drop_pool.sort(key=lambda cid: drop_sort_key(cards_by_id[cid]))
    add_pool = [
        int(c["number"]) for c in ranked_cards
        if int(c["number"]) not in base_set and add_filter(c)
    ]
    k = min(count, len(drop_pool), len(add_pool))
    if k <= 0:
        return base_ids
    drop_set = set(drop_pool[:k])
    kept = [cid for cid in base_ids if cid not in drop_set]
    return _normalize_deck(kept + add_pool[:k])


def _generate_refinement_seeds(
    db: Dict[str, Any],
    stage: Dict[str, Any],
    univ_ids: Tuple[int, ...],
    pass1_specialists: Dict[str, Any],
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> List[Tuple[int, ...]]:
    """Build deduplicated stage-tailored candidate seeds anchored by Universal Optimal & allowed pool."""
    code = str(stage["code_name"])
    cards_by_id = build_card_lookup(db)
    presets = db["preset_decks"]
    pool_cards = [
        c for c in db["cards"]
        if (allowed_ids is None or int(c["number"]) in allowed_ids)
        and (max_fresh != 0 or c["rarity"] != "Fresh")
    ]
    ranked_cards = sorted(pool_cards, key=lambda c: (-_card_stage_prior(c, stage), int(c["number"])))

    if _is_compact_stage(stage):
        raw: List[Tuple[int, ...]] = [
            _normalize_deck(presets["MiniGame_Mother"]),
            _normalize_deck(presets["MiniGame_GearShopShoes_Fsodr"]),
            _normalize_deck(presets[db["starter_deck_id"]]),
            _normalize_deck(OLD_SMALLSQUARE_IDS),
            univ_ids,
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (4, 7, 4, 0), max_no_sp=max_no_sp, max_fresh=max_fresh),
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (4, 6, 4, 1), max_no_sp=max_no_sp, max_fresh=max_fresh),
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (5, 7, 3, 0), max_no_sp=max_no_sp, max_fresh=max_fresh),
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (5, 6, 4, 0), max_no_sp=max_no_sp, max_fresh=max_fresh),
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (3, 7, 4, 1), max_no_sp=max_no_sp, max_fresh=max_fresh),
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (4, 8, 3, 0), max_no_sp=max_no_sp, max_fresh=max_fresh),
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (6, 6, 3, 0), max_no_sp=max_no_sp, max_fresh=max_fresh),
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage) - (50.0 if c["rarity"] == "Fresh" else 0.0), (4, 7, 4, 0), max_no_sp=max_no_sp, max_fresh=max_fresh),
        ]
        if code in pass1_specialists:
            raw.append(_normalize_deck(pass1_specialists[code]["card_ids"]))
        max_seeds = 14
    else:
        raw = [
            univ_ids,
            _normalize_deck(pass1_specialists[code]["card_ids"]),
            _normalize_deck(TITAN_HEAVY_IDS),
        ]
        if code == "Rectangle":
            raw.extend([
                _normalize_deck(RECT_MIRROR_SP_SEED),
                _normalize_deck(RECT_0FR_COMPACT_SEED),
                _normalize_deck(RECT_OWN36_FIX_SEED),
                _normalize_deck(USER_D2_RECT_IDS),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 5, 4, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 4, 5, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (3, 5, 4, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 4, 6, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (3, 4, 5, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage) + (4.0 if c["rarity"] != "Fresh" else 0.0), (2, 5, 5, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
            ])
        elif code == "WDiamond":
            raw.extend([
                _normalize_deck(USER_D4_WDIM_IDS),
                _normalize_deck(OLD_WDIAMOND_IDS),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 4, 6, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 3, 6, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 4, 5, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage) + 0.4 * c["cell_count"], (3, 3, 5, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage) + 0.5 * c["cell_count"], (2, 2, 6, 5), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (3, 4, 5, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
            ])
        elif code == "Square":
            raw.extend([
                _normalize_deck(SQUARE_V32_SEED),
                _normalize_deck(SQUARE_0B_SEED),
                _normalize_deck(RECT_V32_IDS),
                _normalize_deck(USER_D2_RECT_IDS),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 5, 4, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 4, 6, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 4, 5, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (3, 4, 5, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 5, 5, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage) + 0.2 * c["cell_count"], (2, 3, 7, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
            ])
        elif code == "Cross":
            raw.extend([
                _normalize_deck(CROSS_V32_SEED),
                _normalize_deck(OLD_CROSS_IDS),
                _normalize_deck(CROSS_LAD2F_SEED),
                _normalize_deck(CROSS_0B_SEED),
                _normalize_deck(RECT_V32_IDS),
                _normalize_deck(USER_D2_RECT_IDS),
                _normalize_deck(CROSS_D6_248_IDS),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 4, 5, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 3, 6, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 4, 6, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (2, 5, 4, 4), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage) + 0.5 * c["reach"], (3, 3, 6, 3), max_no_sp=max_no_sp, max_fresh=max_fresh),
                _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage) + 0.4 * c["cell_count"], (2, 3, 5, 5), max_no_sp=max_no_sp, max_fresh=max_fresh),
            ])
        raw.extend([
            _replace_deck_slots(
                univ_ids, cards_by_id, ranked_cards,
                drop_filter=lambda c: int(c["cell_count"]) >= 6,
                drop_sort_key=lambda c: (float(c["sp_eff"]), int(c["cell_count"]), int(c["number"])),
                add_filter=lambda c: (not bool(c["has_special"])) and int(c["sp_cost"]) == 3 and int(c["cell_count"]) == 12,
                count=1,
            ),
            _replace_deck_slots(
                univ_ids, cards_by_id, ranked_cards,
                drop_filter=lambda c: 6 <= int(c["cell_count"]) <= 10,
                drop_sort_key=lambda c: (int(c["cell_count"]), float(c["sp_eff"]), int(c["number"])),
                add_filter=lambda c: int(c["cell_count"]) >= 14,
                count=2,
            ),
            _replace_deck_slots(
                univ_ids, cards_by_id, ranked_cards,
                drop_filter=lambda c: int(c["cell_count"]) >= 14 or int(c["reach"]) >= 6,
                drop_sort_key=lambda c: (-int(c["cell_count"]), -int(c["reach"]), int(c["number"])),
                add_filter=lambda c: 3 <= int(c["cell_count"]) <= 11,
                count=2,
            ),
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (4, 5, 6, 0), max_no_sp=max_no_sp, max_fresh=max_fresh),
            _fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), (3, 5, 6, 1), max_no_sp=max_no_sp, max_fresh=max_fresh),
        ])
        if code != "WDiamond" and "WDiamond" in pass1_specialists:
            raw.append(_normalize_deck(pass1_specialists["WDiamond"]["card_ids"]))
        max_seeds = 14 if code in ("Rectangle", "WDiamond", "Square", "Cross") else 10

    seen: set[Tuple[int, ...]] = set()
    seeds: List[Tuple[int, ...]] = []
    for d in raw:
        if not _is_deck_eligible(d, cards_by_id, allowed_ids, max_fresh, max_no_sp):
            rep = _repair_deck_to_pool(d, cards_by_id, ranked_cards, allowed_ids, max_fresh, max_no_sp)
            if rep is None:
                continue
            d = rep
        if d not in seen:
            seen.add(d)
            seeds.append(d)
        if len(seeds) >= max_seeds:
            break
    return seeds


def _propose_targeted_swaps(
    deck_ids: Tuple[int, ...],
    prior_order: List[int],
    cards_by_id: Dict[int, Dict[str, Any]],
    max_per_slot: int = 2,
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> List[Tuple[int, int, Tuple[int, ...]]]:
    """Propose up to max_per_slot unused replacements per slot honoring pool & no-SP caps."""
    used = set(deck_ids)
    avail = [cid for cid in prior_order if cid not in used and (allowed_ids is None or cid in allowed_ids)]
    seen_decks: set[Tuple[int, ...]] = {deck_ids}
    proposals: List[Tuple[int, int, Tuple[int, ...]]] = []

    for slot in range(15):
        orig_cc = int(cards_by_id[deck_ids[slot]]["cell_count"])
        picks: List[int] = []
        for cid in avail:
            if abs(int(cards_by_id[cid]["cell_count"]) - orig_cc) <= 2:
                lst = list(deck_ids)
                lst[slot] = cid
                nd = _normalize_deck(lst)
                if _is_deck_eligible(nd, cards_by_id, allowed_ids, max_fresh, max_no_sp):
                    picks.append(cid)
                    break
        if max_per_slot >= 2:
            for cid in avail:
                if cid in picks:
                    continue
                lst = list(deck_ids)
                lst[slot] = cid
                nd = _normalize_deck(lst)
                if _is_deck_eligible(nd, cards_by_id, allowed_ids, max_fresh, max_no_sp):
                    picks.append(cid)
                    break
        for cid in picks[:max_per_slot]:
            lst = list(deck_ids)
            lst[slot] = cid
            nd = _normalize_deck(lst)
            if nd not in seen_decks and _is_deck_eligible(nd, cards_by_id, allowed_ids, max_fresh, max_no_sp):
                seen_decks.add(nd)
                proposals.append((slot, cid, nd))
    return proposals


def _build_combo_deck(
    base_deck: Tuple[int, ...],
    sorted_swaps: List[Tuple[int, int, float, Dict[str, float]]],
    max_swaps: int,
    cards_by_id: Optional[Dict[int, Dict[str, Any]]] = None,
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> Optional[Tuple[int, ...]]:
    """Combine up to max_swaps disjoint single-slot improvements onto base_deck."""
    lst = list(base_deck)
    used_slots: set[int] = set()
    used_cards: set[int] = set(base_deck)
    applied = 0
    for slot, new_cid, _, _ in sorted_swaps:
        if slot in used_slots or new_cid in used_cards:
            continue
        trial = list(lst)
        trial[slot] = new_cid
        if cards_by_id is not None and not _is_deck_eligible(trial, cards_by_id, allowed_ids, max_fresh, max_no_sp):
            continue
        used_cards.discard(lst[slot])
        lst[slot] = new_cid
        used_slots.add(slot)
        used_cards.add(new_cid)
        applied += 1
        if applied >= max_swaps:
            break
    return _normalize_deck(lst) if applied >= 2 else None


def _refine_single_stage(
    pool: ProcessPoolExecutor,
    db: Dict[str, Any],
    stage: Dict[str, Any],
    map_idx: int,
    cards_by_id: Dict[int, Dict[str, Any]],
    univ_ids: Tuple[int, ...],
    pass1_specialists: Dict[str, Any],
    workers: int,
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> Dict[str, Any]:
    """Run seed tournament + 2-round coordinate-descent polish + confirmation gate for one stage."""
    t0 = time.perf_counter()
    code = str(stage["code_name"])
    cp_path = _CHECKPOINT_DIR / f"refined_{code}.json"
    prior_order = [
        int(c["number"])
        for c in sorted(db["cards"], key=lambda x: (-_card_stage_prior(x, stage), int(x["number"])))
        if (allowed_ids is None or int(c["number"]) in allowed_ids)
        and (max_fresh != 0 or c["rarity"] != "Fresh")
    ]
    pass1_ids = _normalize_deck(pass1_specialists[code]["card_ids"])

    # Round 0: Seed Tournament (20 pairs = 40 games/seed, CRN)
    seeds = _generate_refinement_seeds(
        db, stage, univ_ids, pass1_specialists,
        allowed_ids=allowed_ids, max_fresh=max_fresh, max_no_sp=max_no_sp,
    )
    r0_stats = _eval_decks_parallel(
        pool, _build_validation_opp_tasks(db, code, seeds, 20, 9700000 + map_idx * 5000), len(seeds), workers
    )
    best_r0_idx = max(range(len(seeds)), key=lambda i: _confirm_fitness(r0_stats[i]))
    best_r0 = seeds[best_r0_idx]

    # Round 1: Targeted 1-swap coordinate descent on best_r0
    props1 = _propose_targeted_swaps(
        best_r0, prior_order, cards_by_id, max_per_slot=2,
        allowed_ids=allowed_ids, max_fresh=max_fresh, max_no_sp=max_no_sp,
    )
    cand_r1_list = [best_r0] + [p[2] for p in props1]
    r1_stats = _eval_decks_parallel(
        pool, _build_validation_opp_tasks(db, code, cand_r1_list, 16, 9720000 + map_idx * 5000), len(cand_r1_list), workers
    )
    base_fit1 = _confirm_fitness(r1_stats[0])
    imp1 = [
        (props1[i - 1][0], props1[i - 1][1], _confirm_fitness(r1_stats[i]), r1_stats[i])
        for i in range(1, len(cand_r1_list))
        if _confirm_fitness(r1_stats[i]) > base_fit1 + 0.002
    ]
    imp1.sort(key=lambda x: -x[2])

    r15_raw: List[Tuple[int, ...]] = [best_r0]
    if _is_deck_eligible(univ_ids, cards_by_id, allowed_ids, max_fresh, max_no_sp):
        r15_raw.insert(0, univ_ids)
    if imp1:
        lst1 = list(best_r0)
        lst1[imp1[0][0]] = imp1[0][1]
        cand1 = _normalize_deck(lst1)
        if _is_deck_eligible(cand1, cards_by_id, allowed_ids, max_fresh, max_no_sp):
            r15_raw.append(cand1)
        c2 = _build_combo_deck(best_r0, imp1, 2, cards_by_id, allowed_ids, max_fresh, max_no_sp)
        if c2 is not None:
            r15_raw.append(c2)
        c3 = _build_combo_deck(best_r0, imp1, 3, cards_by_id, allowed_ids, max_fresh, max_no_sp)
        if c3 is not None:
            r15_raw.append(c3)
    r15_cands = list(dict.fromkeys(r15_raw))

    # Round 1.5: Mini-Elimination (24 pairs = 48 games/deck, CRN)
    r15_stats = _eval_decks_parallel(
        pool, _build_validation_opp_tasks(db, code, r15_cands, 24, 9740000 + map_idx * 5000), len(r15_cands), workers
    )
    best_r1 = r15_cands[max(range(len(r15_cands)), key=lambda i: _confirm_fitness(r15_stats[i]))]

    # Round 2: Targeted 15-proposal polish on best_r1
    props2 = _propose_targeted_swaps(
        best_r1, prior_order, cards_by_id, max_per_slot=1,
        allowed_ids=allowed_ids, max_fresh=max_fresh, max_no_sp=max_no_sp,
    )
    cand_r2_list = [best_r1] + [p[2] for p in props2]
    r2_stats = _eval_decks_parallel(
        pool, _build_validation_opp_tasks(db, code, cand_r2_list, 16, 9750000 + map_idx * 5000), len(cand_r2_list), workers
    )
    base_fit2 = _confirm_fitness(r2_stats[0])
    imp2 = [
        (props2[i - 1][0], props2[i - 1][1], _confirm_fitness(r2_stats[i]), r2_stats[i])
        for i in range(1, len(cand_r2_list))
        if _confirm_fitness(r2_stats[i]) > base_fit2 + 0.002
    ]
    imp2.sort(key=lambda x: -x[2])

    final_raw: List[Tuple[int, ...]] = [d for d in (univ_ids, pass1_ids, best_r0, best_r1) if _is_deck_eligible(d, cards_by_id, allowed_ids, max_fresh, max_no_sp)]
    if imp2:
        lst2 = list(best_r1)
        lst2[imp2[0][0]] = imp2[0][1]
        cand2 = _normalize_deck(lst2)
        if _is_deck_eligible(cand2, cards_by_id, allowed_ids, max_fresh, max_no_sp):
            final_raw.append(cand2)
        c2_r2 = _build_combo_deck(best_r1, imp2, 2, cards_by_id, allowed_ids, max_fresh, max_no_sp)
        if c2_r2 is not None:
            final_raw.append(c2_r2)
    if not final_raw:
        final_raw = [best_r1]
    finalists = list(dict.fromkeys(final_raw))

    # Round 3: High-Sample Independent Confirmation Gate (40 pairs = 80 games/finalist, CRN)
    fin_stats = _eval_decks_parallel(
        pool, _build_validation_opp_tasks(db, code, finalists, 40, 9770000 + map_idx * 5000), len(finalists), workers
    )
    univ_eligible = univ_ids in finalists
    if univ_eligible:
        univ_idx = finalists.index(univ_ids)
        univ_stat = fin_stats[univ_idx]
        univ_fit = _confirm_fitness(univ_stat)
    else:
        univ_stat = fin_stats[0]
        univ_fit = -1.0

    best_idx = max(range(len(finalists)), key=lambda i: _confirm_fitness(fin_stats[i]))
    top_cand = finalists[best_idx]
    top_stat = fin_stats[best_idx]
    top_fit = _confirm_fitness(top_stat)

    if (not univ_eligible) or (top_cand != univ_ids and top_fit >= univ_fit + 0.005):
        chosen = top_cand
        chosen_stat = top_stat
    else:
        chosen = univ_ids
        chosen_stat = univ_stat

    added = sorted(set(chosen) - set(univ_ids))
    removed = sorted(set(univ_ids) - set(chosen))
    dstats = _deck_stats(cards_by_id, chosen)
    res = {
        "map_code": code,
        "name_zh": stage["name_zh"],
        "name_en": stage["name_en"],
        "card_ids": list(chosen),
        "deck_stats": dstats,
        "train_eval": chosen_stat,
        "diff_vs_universal": {"added": added, "removed": removed},
    }
    cp_path.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dt = time.perf_counter() - t0
    univ_ref = f"Univ={univ_stat['wr']*100:5.1f}%, " if univ_eligible else ""
    print(
        f"  [{code:12s}] CONFIRM ({dt:4.1f}s): SpecWR={chosen_stat['wr']*100:5.1f}% "
        f"({univ_ref}NPC={chosen_stat['wr_npc']*100:5.1f}% "
        f"V32={chosen_stat['wr_v31']*100:5.1f}% diff={chosen_stat['diff']:+5.1f}) "
        f"cells={dstats['total_cells']} swaps=±{len(added)} -> {list(chosen)}",
        flush=True,
    )
    return res


def refine_specialists_from_universal(
    db: Dict[str, Any],
    opp_by_stage: Dict[str, List[Tuple[str, Tuple[int, ...], int]]],
    pass1_specialists: Dict[str, Any],
    universal: Dict[str, Any],
    workers: int,
    target_map: Optional[str] = None,
    force: bool = False,
    allowed_ids: Optional[set[int]] = None,
    max_fresh: int = -1,
    max_no_sp: int = MAX_NO_SP_CARDS_IN_DECK,
) -> Dict[str, Any]:
    """Transfer-learning Stage-2B specialist refinement anchored by universal_optimal."""
    del opp_by_stage  # refinement matches the exact validation opponent mix via _build_validation_opp_tasks
    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    cards_by_id = build_card_lookup(db)
    univ_ids = _normalize_deck(universal["card_ids"])
    refined: Dict[str, Any] = {}

    with ProcessPoolExecutor(max_workers=workers, initializer=_opt_worker_init, initargs=(str(_DEFAULT_DB_PATH),)) as pool:
        for map_idx, stage in enumerate(db["stages"]):
            code = str(stage["code_name"])
            cp_path = _CHECKPOINT_DIR / f"refined_{code}.json"
            if target_map is not None and code != target_map:
                if cp_path.exists():
                    refined[code] = json.loads(cp_path.read_text(encoding="utf-8"))
                elif code in pass1_specialists:
                    refined[code] = pass1_specialists[code]
                continue
            if cp_path.exists() and not force:
                refined[code] = json.loads(cp_path.read_text(encoding="utf-8"))
                print(f"  [{code:12s}] Loaded refined checkpoint -> {refined[code]['card_ids']}", flush=True)
                continue
            refined[code] = _refine_single_stage(
                pool, db, stage, map_idx, cards_by_id, univ_ids, pass1_specialists, workers,
                allowed_ids=allowed_ids, max_fresh=max_fresh, max_no_sp=max_no_sp,
            )

    return refined


def run_blind_validation(
    db: Dict[str, Any],
    specialists: Dict[str, Any],
    universal: Dict[str, Any],
    workers: int,
    out_path: Path = _DEFAULT_OUT_PATH,
) -> Dict[str, Any]:
    """Run strictly unseen blind benchmark (7,200 games total across 15 maps x 4 strategies)."""
    cards_by_id = build_card_lookup(db)
    presets = db["preset_decks"]
    starter_ids = _normalize_deck(presets[db["starter_deck_id"]])
    titan_ids = _normalize_deck(TITAN_HEAVY_IDS)
    univ_ids = _normalize_deck(universal["card_ids"])
    stages = db["stages"]

    strategies = ("starter_official", "titan_heavy", "universal_optimal", "specialist_optimal")
    tasks: List[Tuple[int, str, Tuple[int, ...], str, Tuple[int, ...], int, int]] = []
    groups: List[Tuple[str, str]] = []

    for s_idx, strat in enumerate(strategies):
        for m_idx, st in enumerate(stages):
            code = str(st["code_name"])
            if strat == "starter_official":
                d_ids = starter_ids
            elif strat == "titan_heavy":
                d_ids = titan_ids
            elif strat == "universal_optimal":
                d_ids = univ_ids
            else:
                d_ids = _normalize_deck(specialists[code]["card_ids"])

            g_idx = len(groups)
            groups.append((strat, code))

            # Disjoint unseen seed block: 9900000+ (80 NPC + 40 Master games on normal maps; realistic custom mix on SmallSquare/Rectangle/WDiamond)
            if _get_custom_stage_mix(db, st) is not None:
                tasks.extend(
                    _build_validation_opp_tasks(db, code, [d_ids], 60, 9900000 + m_idx * 5000)
                )
                # Map local g_idx=0 to the outer g_idx
                for ti in range(len(tasks) - 60, len(tasks)):
                    _, mc, did, wk, oid, sd, isn = tasks[ti]
                    tasks[ti] = (g_idx, mc, did, wk, oid, sd, isn)
            else:
                stage_npcs = [n for n in db["npcs"] if n["lv3_map"] == code]
                for p in range(40):
                    npc = stage_npcs[p % len(stage_npcs)]
                    opp_d = tuple(presets[npc["lv3_deck"]])
                    tasks.append((g_idx, code, d_ids, str(npc["lv3_ai_type"]), opp_d, 9900000 + m_idx * 1000 + p * 17, 1))
                master_decks = [tuple(presets[n["lv3_deck"]]) for n in stage_npcs] + [titan_ids]
                for p in range(20):
                    opp_d = master_decks[p % len(master_decks)]
                    tasks.append((g_idx, code, d_ids, "v32", opp_d, 9950000 + m_idx * 1000 + p * 17, 0))

    print(f"\n=== Disjoint Blind 15-Map Validation ({len(tasks)*2} total games on {workers} workers, seed=9900000+) ===", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_opt_worker_init, initargs=(str(_DEFAULT_DB_PATH),)) as pool:
        raw = _eval_decks_parallel(pool, tasks, len(groups), workers)
    dt = time.perf_counter() - t0

    by_strat: Dict[str, Dict[str, Dict[str, float]]] = {s: {} for s in strategies}
    for (strat, code), stat in zip(groups, raw):
        by_strat[strat][code] = stat

    summary_table: Dict[str, Dict[str, float]] = {}
    print(f"\nCompleted {len(tasks)*2} blind games in {dt:.1f}s ({len(tasks)*2/dt:.1f} games/s):", flush=True)
    for strat in strategies:
        rows = list(by_strat[strat].values())
        avg_npc = sum(r["wr_npc"] for r in rows) / len(rows)
        avg_v31 = sum(r["wr_v31"] for r in rows) / len(rows)
        avg_all = sum(r["wr"] for r in rows) / len(rows)
        avg_diff = sum(r["diff"] for r in rows) / len(rows)
        min_wr = min(r["wr"] for r in rows)
        summary_table[strat] = {
            "wr_npc": avg_npc,
            "wr_v31": avg_v31,
            "wr_all": avg_all,
            "min_map_wr": min_wr,
            "avg_diff": avg_diff,
        }
        print(
            f"  {strat:18s} | AvgWR={avg_all*100:5.2f}% | MinMap={min_wr*100:5.2f}% | "
            f"vsLv3NPC={avg_npc*100:5.2f}% | vsV31Master={avg_v31*100:5.2f}% | diff={avg_diff:+5.2f}",
            flush=True,
        )

    print("\n  Per-Map Comparison (Overall Blind WR across NPC+V3.1 | vs Lv3 NPC WR):", flush=True)
    for st in stages:
        code = str(st["code_name"])
        s0, s1, s2, s3 = (by_strat[k][code] for k in strategies)
        print(
            f"    {code:11s} ({st['name_zh']:7s}): "
            f"Start={s0['wr']*100:4.1f}%(N:{s0['wr_npc']*100:4.0f}%) | "
            f"Titan={s1['wr']*100:4.1f}%(N:{s1['wr_npc']*100:4.0f}%) | "
            f"Univ={s2['wr']*100:4.1f}%(N:{s2['wr_npc']*100:4.0f}%) | "
            f"Spec={s3['wr']*100:4.1f}%(N:{s3['wr_npc']*100:4.0f}%, d={s3['diff']:+4.1f})",
            flush=True,
        )

    out_doc = {
        "db_version": db["version"],
        "validation_seed_base": 9900000,
        "validation_games_per_strategy": 1800,
        "validation_total_games": len(tasks) * 2,
        "summary": summary_table,
        "per_map_validation": by_strat,
        "baselines": {
            "starter_official": {"card_ids": list(starter_ids), "stats": _deck_stats(cards_by_id, starter_ids)},
            "titan_heavy": {"card_ids": list(titan_ids), "stats": _deck_stats(cards_by_id, titan_ids)},
        },
        "universal_deck": {
            "card_ids": list(univ_ids),
            "stats": _deck_stats(cards_by_id, univ_ids),
            "cards": _enrich_deck_cards(cards_by_id, univ_ids),
            "validation": summary_table["universal_optimal"],
        },
        "specialist_decks": {},
    }
    for st in stages:
        code = str(st["code_name"])
        sp_ids = _normalize_deck(specialists[code]["card_ids"])
        out_doc["specialist_decks"][code] = {
            "map_code": code,
            "name_zh": specialists[code]["name_zh"],
            "name_en": specialists[code]["name_en"],
            "card_ids": list(sp_ids),
            "stats": _deck_stats(cards_by_id, sp_ids),
            "cards": _enrich_deck_cards(cards_by_id, sp_ids),
            "validation": by_strat["specialist_optimal"][code],
            "vs_titan_delta_wr": round(
                by_strat["specialist_optimal"][code]["wr"] - by_strat["titan_heavy"][code]["wr"], 4
            ),
            "vs_universal_delta_wr": round(
                by_strat["specialist_optimal"][code]["wr"] - by_strat["universal_optimal"][code]["wr"], 4
            ),
            "diff_vs_universal": {
                "added": sorted(set(sp_ids) - set(univ_ids)),
                "removed": sorted(set(univ_ids) - set(sp_ids)),
            },
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nExported complete optimal decks & blind benchmarks -> {out_path}", flush=True)
    return out_doc


# ---------------------------------------------------------------------------
# Stage 2B: Calibrated-NPC V4.0 Weak-5 Deck Optimization & B=800 Confirmation
# ---------------------------------------------------------------------------

_W5_DB: Optional[Dict[str, Any]] = None
_W5_BRIDGE: Optional[TableturfCoreBridge] = None
_W5_SIM: Optional[ts.TableturfMatchSim] = None
_W5_MAPS: Optional[Dict[str, ts.MapSpec]] = None
_W5_CARDS: Optional[Dict[int, HandCardInfo]] = None
_W5_NPC_PROFILES: Optional[Dict[str, Tuple[WeightsConfig, float]]] = None


def _w5_worker_init(db_path: str, calibrated_npc_json: str) -> None:
    global _W5_DB, _W5_BRIDGE, _W5_SIM, _W5_MAPS, _W5_CARDS, _W5_NPC_PROFILES
    _W5_DB = load_official_db(Path(db_path))
    _W5_MAPS = {str(s["code_name"]): stage_to_map_spec(s) for s in _W5_DB["stages"]}
    _W5_CARDS = {int(c["number"]): card_to_hand_info(c) for c in _W5_DB["cards"]}
    _W5_BRIDGE = TableturfCoreBridge()
    _W5_SIM = ts.TableturfMatchSim(_W5_BRIDGE)
    cal_path = Path(calibrated_npc_json) if calibrated_npc_json else ts.DEFAULT_CALIBRATED_NPC_PATH
    _W5_NPC_PROFILES = ts.load_calibrated_npc_weights(cal_path)


def _w5_eval_batch(
    payload: List[Tuple[int, str, Tuple[int, ...], str, int, str, Tuple[int, ...], int, int, int]]
) -> List[Tuple[int, str, int, int, int, int, int, int, int, int]]:
    """Play side-swapped pairs under V4.0 + tracker + calibrated softmax NPC weights."""
    assert _W5_SIM is not None and _W5_MAPS is not None and _W5_CARDS is not None and _W5_NPC_PROFILES is not None
    out: List[Tuple[int, str, int, int, int, int, int, int, int, int]] = []
    for g_idx, map_code, cand_ids, opp_tag, opp_npc_idx, opp_style, opp_ids, seed, is_npc, budget in payload:
        mspec = _W5_MAPS[map_code]
        if is_npc and opp_npc_idx >= 0:
            ctx_our: Dict[str, Any] = {
                "mode": 1,
                "npc_idx": int(opp_npc_idx),
                "feature_flags": int(TT_FEAT_PHASE1_DEFAULT),
                "rollout_budget": int(budget),
                "top_k": 12,
                "halving_keep_k": 4,
                "rollout_mode": int(RolloutMode.DEFAULT),
                "rollout_threads": 1,
            }
        else:
            ctx_our = {"use_tracker": False}

        if is_npc:
            w_opp, temp_opp = _W5_NPC_PROFILES[opp_style]
            ctx_opp: Dict[str, Any] = {"use_tracker": False}
        else:
            w_opp = None
            temp_opp = 0.0
            ctx_opp = {"use_tracker": False}

        r1 = _W5_SIM.play_match(
            None,
            w_opp,
            seed=seed,
            map_spec=mspec,
            deck_a_cards=[copy.deepcopy(_W5_CARDS[cid]) for cid in cand_ids],
            deck_b_cards=[copy.deepcopy(_W5_CARDS[cid]) for cid in opp_ids],
            ctx_cfg_a=ctx_our,
            ctx_cfg_b=ctx_opp,
            temp_b=temp_opp,
        )
        r2 = _W5_SIM.play_match(
            w_opp,
            None,
            seed=seed,
            map_spec=mspec,
            deck_a_cards=[copy.deepcopy(_W5_CARDS[cid]) for cid in opp_ids],
            deck_b_cards=[copy.deepcopy(_W5_CARDS[cid]) for cid in cand_ids],
            ctx_cfg_a=ctx_opp,
            ctx_cfg_b=ctx_our,
            temp_a=temp_opp,
        )
        d1, d2 = int(r1.diff), int(-r2.diff)
        wins = (1 if d1 > 0 else 0) + (1 if d2 > 0 else 0)
        losses = (1 if d1 < 0 else 0) + (1 if d2 < 0 else 0)
        draws = (1 if d1 == 0 else 0) + (1 if d2 == 0 else 0)
        brick_t3 = (1 if r1.brick_t3_a > 0 else 0) + (1 if r2.brick_t3_b > 0 else 0)
        our_p = int(r1.passes_a + r2.passes_b)
        opp_p = int(r1.passes_b + r2.passes_a)
        out.append((g_idx, opp_tag, wins, losses, draws, d1 + d2, brick_t3, our_p, opp_p, is_npc))
    return out


def _w5_eval_parallel(
    pool: ProcessPoolExecutor,
    tasks: List[Tuple[int, str, Tuple[int, ...], str, int, str, Tuple[int, ...], int, int, int]],
    num_groups: int,
    workers: int,
) -> List[Dict[str, Any]]:
    """Aggregate calibrated NPC & V4.0 master statistics plus per-opponent splits."""
    if not tasks:
        return [
            {
                "wr_npc": 0.5, "diff_npc": 0.0, "brick_t3_npc": 0.0,
                "our_pass_npc": 0.0, "opp_pass_npc": 0.0, "n_npc": 0,
                "wins_npc": 0, "losses_npc": 0, "draws_npc": 0,
                "wr_v40": 0.5, "diff_v40": 0.0, "brick_t3_v40": 0.0, "n_v40": 0,
                "per_opp": {},
            }
            for _ in range(num_groups)
        ]
    n_chunks = min(len(tasks), max(workers * 3, num_groups))
    chunks: List[List[Tuple[int, str, Tuple[int, ...], str, int, str, Tuple[int, ...], int, int, int]]] = [
        [] for _ in range(n_chunks)
    ]
    for i, item in enumerate(tasks):
        chunks[i % n_chunks].append(item)

    npc_w = [0] * num_groups
    npc_l = [0] * num_groups
    npc_d = [0] * num_groups
    npc_diff = [0] * num_groups
    npc_br = [0] * num_groups
    npc_op = [0] * num_groups
    npc_enp = [0] * num_groups
    mas_w = [0] * num_groups
    mas_d = [0] * num_groups
    mas_n = [0] * num_groups
    mas_diff = [0] * num_groups
    mas_br = [0] * num_groups
    per_opp_raw: List[Dict[str, List[int]]] = [{} for _ in range(num_groups)]

    for batch_out in pool.map(_w5_eval_batch, [c for c in chunks if c]):
        for g_idx, opp_tag, w, l, d, ds, br, op, enp, is_npc in batch_out:
            n_cur = w + l + d
            slot = per_opp_raw[g_idx].get(opp_tag)
            if slot is None:
                per_opp_raw[g_idx][opp_tag] = [w, l, d, n_cur, ds, br, op, enp]
            else:
                slot[0] += w
                slot[1] += l
                slot[2] += d
                slot[3] += n_cur
                slot[4] += ds
                slot[5] += br
                slot[6] += op
                slot[7] += enp
            if is_npc:
                npc_w[g_idx] += w
                npc_l[g_idx] += l
                npc_d[g_idx] += d
                npc_diff[g_idx] += ds
                npc_br[g_idx] += br
                npc_op[g_idx] += op
                npc_enp[g_idx] += enp
            else:
                mas_w[g_idx] += w
                mas_d[g_idx] += d
                mas_n[g_idx] += n_cur
                mas_diff[g_idx] += ds
                mas_br[g_idx] += br

    out: List[Dict[str, Any]] = []
    for g in range(num_groups):
        n_npc = npc_w[g] + npc_l[g] + npc_d[g]
        n_mas = mas_n[g]
        per_opp: Dict[str, Dict[str, float]] = {}
        for tag, arr in per_opp_raw[g].items():
            ow, ol, od, on, ods, obr, oop, oenp = arr
            den = max(1, on)
            per_opp[tag] = {
                "w": ow,
                "l": ol,
                "d": od,
                "n": on,
                "wr": (ow + 0.5 * od) / den,
                "diff": ods / float(den),
                "brick_t3": obr / float(den),
                "our_pass": oop / float(den),
                "opp_pass": oenp / float(den),
            }
        out.append(
            {
                "wr_npc": ((npc_w[g] + 0.5 * npc_d[g]) / max(1, n_npc)) if n_npc > 0 else 0.5,
                "diff_npc": (npc_diff[g] / float(max(1, n_npc))) if n_npc > 0 else 0.0,
                "brick_t3_npc": (npc_br[g] / float(max(1, n_npc))) if n_npc > 0 else 0.0,
                "our_pass_npc": (npc_op[g] / float(max(1, n_npc))) if n_npc > 0 else 0.0,
                "opp_pass_npc": (npc_enp[g] / float(max(1, n_npc))) if n_npc > 0 else 0.0,
                "n_npc": n_npc,
                "wins_npc": npc_w[g],
                "losses_npc": npc_l[g],
                "draws_npc": npc_d[g],
                "wr_v40": ((mas_w[g] + 0.5 * mas_d[g]) / max(1, n_mas)) if n_mas > 0 else 0.5,
                "diff_v40": (mas_diff[g] / float(max(1, n_mas))) if n_mas > 0 else 0.0,
                "brick_t3_v40": (mas_br[g] / float(max(1, n_mas))) if n_mas > 0 else 0.0,
                "n_v40": n_mas,
                "per_opp": per_opp,
            }
        )
    return out


def _w5_fitness(st: Dict[str, Any]) -> float:
    return (
        0.55 * float(st["wr_npc"])
        + 0.35 * float(st["wr_v40"])
        + 0.10 * (1.0 - float(st["brick_t3_npc"]))
        + 0.004 * max(-35.0, min(35.0, float(st["diff_npc"])))
        + 0.002 * max(-35.0, min(35.0, float(st["diff_v40"])))
    )


def _wilson_ci(wins: float, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p = max(0.0, min(1.0, wins / float(n)))
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _lookup_npc_by_preset(
    db: Dict[str, Any], map_code: str, preset_key: str
) -> Tuple[int, Dict[str, Any]]:
    """Locate NPC 0-based db['npcs'] index & dict by lv3_preset key (never n['order'])."""
    for i, n in enumerate(db["npcs"]):
        if n["lv3_map"] == map_code and n["lv3_deck"] == preset_key:
            return i, n
    for i, n in enumerate(db["npcs"]):
        if n["lv3_deck"] == preset_key:
            return i, n
    raise KeyError(f"NPC preset '{preset_key}' not found in official DB")


def _build_weak5_opp_mix(
    db: Dict[str, Any], map_code: str, live_deck_ids: Tuple[int, ...]
) -> Tuple[List[Tuple[str, int, str, Tuple[int, ...], int]], List[Tuple[str, int, str, Tuple[int, ...], int]]]:
    """Return weighted (npc_slots, master_slots) matching real Lv.3 distribution."""
    presets = db["preset_decks"]

    def _npc_slot(preset_key: str) -> Tuple[str, int, str, Tuple[int, ...], int]:
        idx, npc = _lookup_npc_by_preset(db, map_code, preset_key)
        tag = str(npc.get("name_zh") or npc.get("name_en") or preset_key)
        return (tag, idx, str(npc["lv3_ai_type"]), tuple(presets[preset_key]), 1)

    def _mas_slot(tag: str, deck_ids: Tuple[int, ...]) -> Tuple[str, int, str, Tuple[int, ...], int]:
        return (tag, -1, "v40", deck_ids, 0)

    if map_code == "WDiamond":
        s_judd = _npc_slot("MiniGame_JudgeJr")
        s_shelly = _npc_slot("MiniGame_WeaponShop_Fsodr")
        npc_slots = [s_judd] * 4 + [s_shelly] * 3
        master_slots = [
            _mas_slot("Master:" + s_judd[0], s_judd[3]),
            _mas_slot("Master:" + s_shelly[0], s_shelly[3]),
            _mas_slot("Master:Live", live_deck_ids),
        ]
    elif map_code == "Square":
        s_jel = _npc_slot("MiniGame_GearShopClothes")
        s_coco = _npc_slot("MiniGame_GearShopShoes")
        s_cal = _npc_slot("MiniGame_Aori")
        npc_slots = [s_jel] * 3 + [s_coco] * 3 + [s_cal]
        master_slots = [
            _mas_slot("Master:" + s_jel[0], s_jel[3]),
            _mas_slot("Master:" + s_coco[0], s_coco[3]),
            _mas_slot("Master:Live", live_deck_ids),
        ]
    elif map_code == "Cross":
        s_judd = _npc_slot("MiniGame_Judge")
        s_cut = _npc_slot("MiniGame_Atarime")
        s_sh = _npc_slot("MiniGame_WeaponShop")
        npc_slots = [s_judd] * 4 + [s_cut] * 2 + [s_sh]
        master_slots = [
            _mas_slot("Master:" + s_judd[0], s_judd[3]),
            _mas_slot("Master:" + s_cut[0], s_cut[3]),
            _mas_slot("Master:Live", live_deck_ids),
        ]
    elif map_code == "IShape":
        s_spy = _npc_slot("MiniGame_Vendor_Fsodr")
        npc_slots = [s_spy] * 7
        master_slots = [
            _mas_slot("Master:" + s_spy[0], s_spy[3]),
            _mas_slot("Master:" + s_spy[0], s_spy[3]),
            _mas_slot("Master:Live", live_deck_ids),
        ]
    elif map_code == "SmallSquare":
        s_mar = _npc_slot("MiniGame_Mother")
        s_fred = _npc_slot("MiniGame_GearShopShoes_Fsodr")
        npc_slots = [s_mar] * 4 + [s_fred] * 3
        master_slots = [
            _mas_slot("Master:" + s_mar[0], s_mar[3]),
            _mas_slot("Master:" + s_fred[0], s_fred[3]),
            _mas_slot("Master:Live", live_deck_ids),
        ]
    else:
        stage_npcs = [n for n in db["npcs"] if n["lv3_map"] == map_code]
        npc_slots = [_npc_slot(n["lv3_deck"]) for n in stage_npcs] or [_npc_slot("MiniGame_Judge")]
        master_slots = [_mas_slot("Master:" + s[0], s[3]) for s in npc_slots] + [_mas_slot("Master:Live", live_deck_ids)]
    return npc_slots, master_slots


def _build_weak5_tasks(
    map_code: str,
    decks: Sequence[Tuple[int, ...]],
    npc_slots: List[Tuple[str, int, str, Tuple[int, ...], int]],
    master_slots: List[Tuple[str, int, str, Tuple[int, ...], int]],
    num_pairs: int,
    base_seed: int,
    *,
    budget: int = 0,
    npc_only: bool = False,
) -> List[Tuple[int, str, Tuple[int, ...], str, int, str, Tuple[int, ...], int, int, int]]:
    tasks: List[Tuple[int, str, Tuple[int, ...], str, int, str, Tuple[int, ...], int, int, int]] = []
    if npc_only:
        n_npc, n_mas = num_pairs, 0
    else:
        n_npc = int(round(num_pairs * 0.70))
        n_mas = max(0, num_pairs - n_npc)
    for g_idx, deck_ids in enumerate(decks):
        for p in range(n_npc):
            tag, npc_idx, style, opp_ids, _ = npc_slots[p % len(npc_slots)]
            tasks.append((g_idx, map_code, deck_ids, tag, npc_idx, style, opp_ids, base_seed + p * 37, 1, budget))
        for p in range(n_mas):
            tag, npc_idx, style, opp_ids, _ = master_slots[p % len(master_slots)]
            tasks.append((g_idx, map_code, deck_ids, tag, npc_idx, style, opp_ids, base_seed + 50000 + p * 37, 0, budget))
    return tasks


def _build_weak5_seeds(
    db: Dict[str, Any],
    stage: Dict[str, Any],
    live_deck: Tuple[int, ...],
    live_by_slot: Dict[int, Tuple[int, ...]],
    allowed_ids: Optional[set[int]],
    max_fresh: int,
    max_no_sp: int,
) -> List[Tuple[int, ...]]:
    """Build up to 26 diverse anti-brick + curve + live + preset seeds for weak-5 search."""
    cards_by_id = build_card_lookup(db)
    pool_cards = [
        c for c in db["cards"]
        if (allowed_ids is None or int(c["number"]) in allowed_ids)
        and (max_fresh != 0 or c["rarity"] != "Fresh")
    ]
    ranked_cards = sorted(pool_cards, key=lambda c: (-_card_stage_prior(c, stage), int(c["number"])))
    compact = _is_compact_stage(stage)

    raw: List[Tuple[int, ...]] = [live_deck]
    # Anti-brick lighter variants of the live deck (drop 2, 3, 4 heaviest cards)
    for drop_k in (2, 3, 4):
        hi_cc = 9 if compact else 13
        lo_lo, lo_hi = (4, 7) if compact else (6, 11)
        raw.append(
            _replace_deck_slots(
                live_deck,
                cards_by_id,
                ranked_cards,
                drop_filter=lambda c, h=hi_cc: int(c["cell_count"]) >= h,
                drop_sort_key=lambda c: (-int(c["cell_count"]), float(c["sp_eff"]), int(c["number"])),
                add_filter=lambda c, a=lo_lo, b=lo_hi: a <= int(c["cell_count"]) <= b,
                count=drop_k,
            )
        )
    # 1 slightly heavier variant replacing lowest sp_eff small cards
    raw.append(
        _replace_deck_slots(
            live_deck,
            cards_by_id,
            ranked_cards,
            drop_filter=lambda c: int(c["cell_count"]) <= (5 if compact else 6),
            drop_sort_key=lambda c: (float(c["sp_eff"]), int(c["cell_count"]), int(c["number"])),
            add_filter=lambda c: (7 <= int(c["cell_count"]) <= 9) if compact else (10 <= int(c["cell_count"]) <= 13),
            count=2,
        )
    )

    if compact:
        if 7 in live_by_slot:
            raw.append(live_by_slot[7])
        raw.append(_normalize_deck(OLD_SMALLSQUARE_IDS))
        curves = [(5, 6, 4, 0), (5, 7, 3, 0), (4, 7, 4, 0), (4, 8, 3, 0), (4, 6, 5, 0), (3, 8, 4, 0)]
    else:
        for sl in (2, 3, 4, 5, 6, 8):
            if sl in live_by_slot:
                raw.append(live_by_slot[sl])
        curves = [(4, 5, 5, 1), (3, 5, 6, 1), (3, 4, 6, 2), (2, 5, 5, 3), (2, 4, 6, 3), (2, 4, 5, 4), (2, 3, 5, 5)]

    presets = db["preset_decks"]
    code = str(stage["code_name"])
    for n in db["npcs"]:
        if n["lv3_map"] == code:
            raw.append(_normalize_deck(presets[n["lv3_deck"]]))
    for cv in curves:
        raw.append(_fill_greedy_deck(pool_cards, lambda c: _card_stage_prior(c, stage), cv, max_no_sp=max_no_sp, max_fresh=max_fresh))
    raw.extend(_generate_seed_decks(db, stage, allowed_ids=allowed_ids, max_fresh=max_fresh, max_no_sp=max_no_sp))

    seen: set[Tuple[int, ...]] = set()
    seeds: List[Tuple[int, ...]] = []
    for d in raw:
        if not _is_deck_eligible(d, cards_by_id, allowed_ids, max_fresh, max_no_sp):
            rep = _repair_deck_to_pool(d, cards_by_id, ranked_cards, allowed_ids, max_fresh, max_no_sp)
            if rep is None:
                continue
            d = rep
        if d not in seen:
            seen.add(d)
            seeds.append(d)
        if len(seeds) >= 26:
            break
    return seeds


def _diff_deck_vs_live(
    cards_by_id: Dict[int, Dict[str, Any]],
    deck_ids: Sequence[int],
    live_ids: Sequence[int],
) -> Dict[str, Any]:
    d_set, l_set = set(int(x) for x in deck_ids), set(int(x) for x in live_ids)
    added = sorted(d_set - l_set)
    removed = sorted(l_set - d_set)
    return {
        "added": [
            {"number": cid, "name_zh": str(cards_by_id[cid]["name_zh"]).replace("\n", " "), "cells": int(cards_by_id[cid]["cell_count"]), "craft_bits": int(cards_by_id[cid]["craft_bits"])}
            for cid in added
        ],
        "removed": [
            {"number": cid, "name_zh": str(cards_by_id[cid]["name_zh"]).replace("\n", " "), "cells": int(cards_by_id[cid]["cell_count"])}
            for cid in removed
        ],
        "added_ids": added,
        "removed_ids": removed,
        "craft_bits_added": int(sum(int(cards_by_id[cid]["craft_bits"]) for cid in added)),
    }


def _optimize_weak5_single_map(
    pool: ProcessPoolExecutor,
    db: Dict[str, Any],
    stage: Dict[str, Any],
    map_idx: int,
    live_slot: int,
    live_deck: Tuple[int, ...],
    live_by_slot: Dict[int, Tuple[int, ...]],
    workers: int,
    allowed_ids: Optional[set[int]],
    max_fresh: int,
    max_no_sp: int,
    confirm_pairs: int,
    confirm_budget: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    code = str(stage["code_name"])
    cards_by_id = build_card_lookup(db)
    prior_order = [
        int(c["number"])
        for c in sorted(db["cards"], key=lambda x: (-_card_stage_prior(x, stage), int(x["number"])))
        if (allowed_ids is None or int(c["number"]) in allowed_ids)
        and (max_fresh != 0 or c["rarity"] != "Fresh")
    ]
    npc_slots, master_slots = _build_weak5_opp_mix(db, code, live_deck)
    seeds = _build_weak5_seeds(db, stage, live_deck, live_by_slot, allowed_ids, max_fresh, max_no_sp)
    seen: set[Tuple[int, ...]] = set(seeds)
    rng = random.Random(80500 + map_idx * 173)

    print(
        f"\n=== [{code}] ({stage['name_zh']}) Live Slot #{live_slot} "
        f"({sum(cards_by_id[c]['cell_count'] for c in live_deck)}c) | {len(seeds)} seeds ===",
        flush=True,
    )

    # 1. Gen 0
    g0_stats = _w5_eval_parallel(
        pool,
        _build_weak5_tasks(code, seeds, npc_slots, master_slots, 24, 8000000 + map_idx * 20000),
        len(seeds),
        workers,
    )
    pop = sorted([(seeds[i], _w5_fitness(g0_stats[i]), g0_stats[i]) for i in range(len(seeds))], key=lambda x: -x[1])
    live_g0 = g0_stats[0]
    print(
        f"  Gen00 | Live WR_npc={live_g0['wr_npc']*100:5.1f}% brT3={live_g0['brick_t3_npc']*100:4.1f}% "
        f"| Top WR_npc={pop[0][2]['wr_npc']*100:5.1f}% WR_v40={pop[0][2]['wr_v40']*100:5.1f}% "
        f"brT3={pop[0][2]['brick_t3_npc']*100:4.1f}% diff={pop[0][2]['diff_npc']:+5.2f}",
        flush=True,
    )

    # 2. Gen 1..12
    for gen in range(1, 13):
        elites = [p[0] for p in pop[:6]]
        children: List[Tuple[int, ...]] = []
        for _ in range(14):
            ch = _mutate_or_crossover(
                elites,
                prior_order,
                cards_by_id,
                rng,
                seen,
                allowed_ids=allowed_ids,
                max_fresh=max_fresh,
                max_no_sp=max_no_sp,
            )
            if ch is not None:
                children.append(ch)
        if not children:
            continue
        is_reseed = gen in (6, 12)
        eval_decks = elites + children if is_reseed else children
        n_pairs = 20 if gen <= 8 else 28
        g_seed = 8100000 + map_idx * 20000 + gen * 300
        g_stats = _w5_eval_parallel(
            pool,
            _build_weak5_tasks(code, eval_decks, npc_slots, master_slots, n_pairs, g_seed),
            len(eval_decks),
            workers,
        )
        if is_reseed:
            pop = sorted([(eval_decks[i], _w5_fitness(g_stats[i]), g_stats[i]) for i in range(len(eval_decks))], key=lambda x: -x[1])
        else:
            pop.extend((eval_decks[i], _w5_fitness(g_stats[i]), g_stats[i]) for i in range(len(eval_decks)))
            pop.sort(key=lambda x: -x[1])
            pop = pop[:12]

    print(
        f"  Gen12 | Top WR_npc={pop[0][2]['wr_npc']*100:5.1f}% WR_v40={pop[0][2]['wr_v40']*100:5.1f}% "
        f"brT3={pop[0][2]['brick_t3_npc']*100:4.1f}% diff={pop[0][2]['diff_npc']:+5.2f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    # 3. Coordinate-descent 1-swap polish on top 2 distinct elites (>= 3 cards apart)
    polish_elites: List[Tuple[int, ...]] = [pop[0][0]]
    for cand_d, _, _ in pop[1:]:
        if len(set(cand_d) - set(polish_elites[0])) >= 3:
            polish_elites.append(cand_d)
            break

    polished_cands: List[Tuple[int, ...]] = []
    for e_idx, base_e in enumerate(polish_elites):
        cur_d = base_e
        for rnd in range(3):
            props = _propose_polish_swaps(
                cur_d,
                prior_order,
                cards_by_id,
                allowed_ids=allowed_ids,
                max_fresh=max_fresh,
                max_no_sp=max_no_sp,
            )
            if not props:
                break
            c_list = [cur_d] + [p[2] for p in props]
            p_seed = 8300000 + map_idx * 20000 + e_idx * 5000 + rnd * 500
            p_stats = _w5_eval_parallel(
                pool,
                _build_weak5_tasks(code, c_list, npc_slots, master_slots, 28, p_seed),
                len(c_list),
                workers,
            )
            base_fit = _w5_fitness(p_stats[0])
            imp = [
                (props[i - 1][0], props[i - 1][1], _w5_fitness(p_stats[i]), p_stats[i])
                for i in range(1, len(c_list))
                if _w5_fitness(p_stats[i]) > base_fit + 0.002
            ]
            if not imp:
                break
            imp.sort(key=lambda x: -x[2])
            s1 = list(cur_d)
            s1[imp[0][0]] = imp[0][1]
            cands_round: List[Tuple[int, ...]] = [cur_d, _normalize_deck(s1)]
            if len(imp) >= 2:
                c2 = _build_combo_deck(cur_d, imp, 2, cards_by_id, allowed_ids, max_fresh, max_no_sp)
                if c2 is not None:
                    cands_round.append(c2)
                c3 = _build_combo_deck(cur_d, imp, 3, cards_by_id, allowed_ids, max_fresh, max_no_sp)
                if c3 is not None:
                    cands_round.append(c3)
            cands_round = list(dict.fromkeys(cands_round))
            if len(cands_round) == 1:
                break
            m_stats = _w5_eval_parallel(
                pool,
                _build_weak5_tasks(code, cands_round, npc_slots, master_slots, 40, p_seed + 250),
                len(cands_round),
                workers,
            )
            best_m = max(range(len(cands_round)), key=lambda idx: _w5_fitness(m_stats[idx]))
            if best_m == 0:
                break
            cur_d = cands_round[best_m]
        polished_cands.append(cur_d)

    # 4. B=0 Finalist selection (80 disjoint CRN pairs = 160 games/deck)
    pool_sel: List[Tuple[int, ...]] = [live_deck]
    for d in polished_cands + [p[0] for p in pop[:6]]:
        if d not in pool_sel:
            pool_sel.append(d)
        if len(pool_sel) >= 8:
            break
    sel_stats = _w5_eval_parallel(
        pool,
        _build_weak5_tasks(code, pool_sel, npc_slots, master_slots, 80, 8500000 + map_idx * 5000),
        len(pool_sel),
        workers,
    )
    print("  B=0 Finalist Pool (160g/deck):", flush=True)
    ranked_nonlive = sorted(
        [(pool_sel[i], _w5_fitness(sel_stats[i]), sel_stats[i]) for i in range(len(pool_sel))],
        key=lambda x: (0 if x[0] == live_deck else 1, -x[1]),
    )
    for d, fit, st in ranked_nonlive:
        tag = "LIVE" if d == live_deck else f"d={len(set(d)-set(live_deck)):2d}"
        ds = _deck_stats(cards_by_id, d)
        print(
            f"    [{tag:4s}] {ds['total_cells']:3d}c fr={ds['fresh_count']} | "
            f"WR_npc={st['wr_npc']*100:5.1f}% diff={st['diff_npc']:+5.2f} brT3={st['brick_t3_npc']*100:4.1f}% | "
            f"WR_v40={st['wr_v40']*100:5.1f}% diff_v40={st['diff_v40']:+5.2f} | fit={fit:.4f}",
            flush=True,
        )

    cands_only = sorted(
        [(pool_sel[i], _w5_fitness(sel_stats[i]), sel_stats[i]) for i in range(1, len(pool_sel))],
        key=lambda x: -x[1],
    )
    finalists: List[Tuple[Tuple[int, ...], str]] = []
    if cands_only:
        finalists.append((cands_only[0][0], "finalist_1"))
        for d, _, _ in cands_only[1:]:
            if len(set(d) - set(finalists[0][0])) >= 2:
                finalists.append((d, "finalist_2"))
                break
        # Optional #3 specialist if a multi-NPC stage has a standout specialist for a weak NPC
        npc_tags = list(dict.fromkeys(s[0] for s in npc_slots))
        if len(npc_tags) >= 2 and len(cands_only) >= 2:
            f1_po = cands_only[0][2]["per_opp"]
            chosen_set = {d for d, _ in finalists}
            best_spec: Optional[Tuple[float, str, Tuple[int, ...]]] = None
            for npc_tag in npc_tags:
                top_pool = cands_only[:5]
                best_for_tag = max(
                    top_pool,
                    key=lambda x: (x[2]["per_opp"].get(npc_tag, {}).get("wr", 0.0), x[2]["per_opp"].get(npc_tag, {}).get("diff", 0.0)),
                )
                d_sp, _, st_sp = best_for_tag
                if d_sp in chosen_set or len(set(d_sp) - set(finalists[0][0])) < 2:
                    continue
                po_sp = st_sp["per_opp"].get(npc_tag, {})
                po_f1 = f1_po.get(npc_tag, {})
                d_wr = float(po_sp.get("wr", 0.0)) - float(po_f1.get("wr", 0.0))
                d_df = float(po_sp.get("diff", 0.0)) - float(po_f1.get("diff", 0.0))
                if d_wr >= 0.02 or d_df >= 2.5:
                    score_sp = d_wr * 100.0 + d_df * 0.5
                    if best_spec is None or score_sp > best_spec[0]:
                        best_spec = (score_sp, npc_tag, d_sp)
            if best_spec is not None:
                finalists.append((best_spec[2], f"npc_spec:{best_spec[1]}"))

    # 5. B=0 direct head-to-head vs live_deck (400g) & master blind (400g)
    fin_decks = [d for d, _ in finalists]
    h2h_tasks: List[Tuple[int, str, Tuple[int, ...], str, int, str, Tuple[int, ...], int, int, int]] = []
    mas_tasks: List[Tuple[int, str, Tuple[int, ...], str, int, str, Tuple[int, ...], int, int, int]] = []
    for g_idx, fd in enumerate(fin_decks):
        for p in range(200):
            h2h_tasks.append((g_idx, code, fd, "LiveDeck", -1, "v40", live_deck, 8600000 + map_idx * 5000 + p * 37, 0, 0))
            tag, npc_idx, style, opp_ids, _ = master_slots[p % len(master_slots)]
            mas_tasks.append((g_idx, code, fd, tag, npc_idx, style, opp_ids, 8700000 + map_idx * 5000 + p * 37, 0, 0))
    h2h_stats = _w5_eval_parallel(pool, h2h_tasks, len(fin_decks), workers)
    mas_stats = _w5_eval_parallel(pool, mas_tasks, len(fin_decks), workers)

    # 6. B=confirm_budget Rollout confirmation vs Calibrated Lv.3 NPCs (CRN across live + finalists)
    conf_decks = [live_deck] + fin_decks
    conf_roles = ["live"] + [role for _, role in finalists]
    conf_tasks = _build_weak5_tasks(
        code,
        conf_decks,
        npc_slots,
        master_slots,
        confirm_pairs,
        8800000 + map_idx * 5000,
        budget=confirm_budget,
        npc_only=True,
    )
    conf_stats = _w5_eval_parallel(pool, conf_tasks, len(conf_decks), workers)
    live_c = conf_stats[0]

    print(f"  B={confirm_budget} Calibrated-NPC Confirmation ({confirm_pairs*2}g/deck):", flush=True)
    summary_entries: List[Dict[str, Any]] = []
    npc_tags_ordered = list(dict.fromkeys(s[0] for s in npc_slots))
    for i, (deck_i, role_i) in enumerate(zip(conf_decks, conf_roles)):
        st = conf_stats[i]
        ci_lo, ci_hi = _wilson_ci(st["wins_npc"] + 0.5 * st["draws_npc"], st["n_npc"])
        ds = _deck_stats(cards_by_id, deck_i)
        d_live = _diff_deck_vs_live(cards_by_id, deck_i, live_deck)
        d_wr = st["wr_npc"] - live_c["wr_npc"]
        d_df = st["diff_npc"] - live_c["diff_npc"]
        d_br = st["brick_t3_npc"] - live_c["brick_t3_npc"]
        h2h = h2h_stats[i - 1] if i > 0 else None
        mas = mas_stats[i - 1] if i > 0 else None
        h2h_str = f" | h2h={h2h['wr_v40']*100:4.1f}%({h2h['diff_v40']:+4.1f})" if h2h else ""
        mas_str = f" mas={mas['wr_v40']*100:4.1f}%" if mas else ""
        delta_str = "" if i == 0 else f" | dWR={d_wr*100:+5.2f}% dDiff={d_df:+5.2f} dBr={d_br*100:+5.1f}%"
        print(
            f"    [{role_i:16s}] {ds['total_cells']:3d}c | WR={st['wr_npc']*100:5.2f}% [{ci_lo*100:5.2f}..{ci_hi*100:5.2f}] "
            f"diff={st['diff_npc']:+5.2f} brT3={st['brick_t3_npc']*100:4.1f}% "
            f"pass={st['our_pass_npc']:.2f}/{st['opp_pass_npc']:.2f}{delta_str}{h2h_str}{mas_str}",
            flush=True,
        )
        per_npc_str = " | ".join(
            f"{nt}:{st['per_opp'][nt]['wr']*100:5.1f}%(d={st['per_opp'][nt]['diff']:+4.1f},br={st['per_opp'][nt]['brick_t3']*100:4.1f}%)"
            for nt in npc_tags_ordered
            if nt in st["per_opp"]
        )
        print(f"      NPCs: {per_npc_str}", flush=True)
        if i > 0 and d_live["added"]:
            add_s = ", ".join(f"#{x['number']} {x['name_zh']}({x['cells']}c,{x['craft_bits']}b)" for x in d_live["added"])
            rem_s = ", ".join(f"#{x['number']} {x['name_zh']}({x['cells']}c)" for x in d_live["removed"])
            print(f"      +Add ({d_live['craft_bits_added']} bits): {add_s}", flush=True)
            print(f"      -Rem: {rem_s}", flush=True)

        summary_entries.append(
            {
                "role": role_i,
                "card_ids": list(deck_i),
                "stats": ds,
                "cards": _enrich_deck_cards(cards_by_id, deck_i),
                "diff_vs_live": d_live,
                "confirm": {
                    "budget": int(confirm_budget),
                    "games": int(st["n_npc"]),
                    "wins": int(st["wins_npc"]),
                    "losses": int(st["losses_npc"]),
                    "draws": int(st["draws_npc"]),
                    "wr": round(float(st["wr_npc"]), 4),
                    "ci_lo": round(ci_lo, 4),
                    "ci_hi": round(ci_hi, 4),
                    "avg_diff": round(float(st["diff_npc"]), 2),
                    "brick_t3_rate": round(float(st["brick_t3_npc"]), 4),
                    "our_pass_per_game": round(float(st["our_pass_npc"]), 3),
                    "opp_pass_per_game": round(float(st["opp_pass_npc"]), 3),
                    "delta_wr_vs_live": round(float(d_wr), 4),
                    "delta_diff_vs_live": round(float(d_df), 2),
                    "delta_brick_t3_vs_live": round(float(d_br), 4),
                    "per_npc": st["per_opp"],
                },
                "b0_h2h_vs_live": (
                    {"games": int(h2h["n_v40"]), "wr": round(float(h2h["wr_v40"]), 4), "diff": round(float(h2h["diff_v40"]), 2)}
                    if h2h is not None else None
                ),
                "b0_master_blind": (
                    {"games": int(mas["n_v40"]), "wr": round(float(mas["wr_v40"]), 4), "diff": round(float(mas["diff_v40"]), 2)}
                    if mas is not None else None
                ),
            }
        )

    best_entry = max(
        summary_entries[1:],
        key=lambda e: (e["confirm"]["wr"], e["confirm"]["avg_diff"], -e["confirm"]["brick_t3_rate"]),
    ) if len(summary_entries) > 1 else summary_entries[0]

    res = {
        "map_code": code,
        "name_zh": str(stage["name_zh"]),
        "name_en": str(stage["name_en"]),
        "live_slot": int(live_slot),
        "live": summary_entries[0],
        "candidates": summary_entries[1:],
        "recommended": best_entry,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    cp_file = _CHECKPOINT_DIR / f"weak5_v40_{code}.json"
    cp_file.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return res


def run_optimize_weak5(args: argparse.Namespace) -> Dict[str, Any]:
    t_all = time.perf_counter()
    db_path = Path(args.db)
    db = load_official_db(db_path)
    cards_by_id = build_card_lookup(db)
    stages_by_code = {str(s["code_name"]): s for s in db["stages"]}

    deck_cfg = DeckMapConfig.load(DEFAULT_DECK_CONFIG_PATH)
    live_by_slot: Dict[int, Tuple[int, ...]] = {}
    for sl, cids in deck_cfg.deck_cards.items():
        live_by_slot[int(sl)] = _normalize_deck(cids)

    allow_fresh_ids: Optional[set[int]] = None
    if args.allow_fresh is not None:
        allow_fresh_ids = {int(x) for x in str(args.allow_fresh).split(",") if x.strip()}
    exclude_ids: set[int] = {int(x) for x in str(args.exclude_cards).split(",") if x.strip()}
    allowed_ids = _build_allowed_card_pool(
        db,
        allow_fresh_ids=allow_fresh_ids,
        max_fresh=int(args.max_fresh),
        exclude_ids=exclude_ids,
    )

    req_maps = [m.strip() for m in str(args.maps).split(",") if m.strip()]
    for m in req_maps:
        if m not in stages_by_code:
            raise ValueError(f"Unknown stage code '{m}' in --maps")

    cal_json = str(getattr(args, "calibrated_npc_json", "") or "")
    workers = max(1, int(args.workers))
    confirm_pairs = max(10, int(getattr(args, "confirm_pairs", 140)))
    confirm_budget = max(0, int(getattr(args, "confirm_budget", 800)))

    print(
        f"=== Stage 2B Weak-5 Deck Optimization (V4.0 core | B={confirm_budget}, {confirm_pairs*2}g/deck confirm) ===\n"
        f"maps={req_maps} | workers={workers} | max_fresh={args.max_fresh} | cal_npc={cal_json or ts.DEFAULT_CALIBRATED_NPC_PATH}",
        flush=True,
    )

    per_map: Dict[str, Any] = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_w5_worker_init,
        initargs=(str(db_path), cal_json),
    ) as pool:
        for m_idx, code in enumerate(req_maps):
            slot = int(deck_cfg.map_decks.get(code, deck_cfg.default_deck))
            live_ids = live_by_slot.get(slot) or _normalize_deck(OPT_UNIV_IDS)
            per_map[code] = _optimize_weak5_single_map(
                pool,
                db,
                stages_by_code[code],
                m_idx,
                slot,
                live_ids,
                live_by_slot,
                workers,
                allowed_ids,
                int(args.max_fresh),
                MAX_NO_SP_CARDS_IN_DECK,
                confirm_pairs,
                confirm_budget,
            )

    out_path = Path(args.out)
    if out_path.resolve() == _DEFAULT_OUT_PATH.resolve():
        out_path = _CHECKPOINT_DIR / "weak5_v40_calibrated_report.json"
    out_doc = {
        "core_version": "V4.0",
        "calibrated_npc_json": cal_json or str(ts.DEFAULT_CALIBRATED_NPC_PATH),
        "confirm_budget": confirm_budget,
        "confirm_pairs": confirm_pairs,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "maps": per_map,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nExported Weak-5 calibrated optimization report ({out_doc['elapsed_s']}s) -> {out_path}", flush=True)
    return out_doc


def _load_existing_specialists(db: Dict[str, Any], prefer_refined: bool = False) -> Dict[str, Any]:
    codes = [str(st["code_name"]) for st in db["stages"]]
    use_refined = prefer_refined and all((_CHECKPOINT_DIR / f"refined_{c}.json").exists() for c in codes)
    if use_refined:
        print("  [Validate] Loaded 15 refined specialists from debug_output/deck_opt/refined_*.json", flush=True)
    out: Dict[str, Any] = {}
    for code in codes:
        cp = _CHECKPOINT_DIR / (f"refined_{code}.json" if use_refined else f"map_{code}.json")
        if not cp.exists():
            raise FileNotFoundError(f"Missing map checkpoint {cp}; run --mode optimize-maps first.")
        out[code] = json.loads(cp.read_text(encoding="utf-8"))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="V3.2 Tableturf 15-Map & Universal Deck Optimizer")
    parser.add_argument(
        "--mode",
        choices=("all", "optimize-maps", "optimize-universal", "refine-specialists", "refine-map", "validate", "optimize-weak5"),
        default="all",
    )
    parser.add_argument("--map", default=None, help="Target map code for --mode optimize-maps / refine-map (e.g. SmallSquare)")
    parser.add_argument("--maps", default="WDiamond,Square,Cross,IShape,SmallSquare", help="Comma-separated target map codes for --mode optimize-weak5")
    parser.add_argument("--calibrated-npc-json", default="", help="Optional calibrated NPC weights JSON path for --mode optimize-weak5")
    parser.add_argument("--confirm-pairs", type=int, default=140, help="Paired B=confirm-budget blind games per deck (/2) for --mode optimize-weak5")
    parser.add_argument("--confirm-budget", type=int, default=800, help="Rollout budget for blind confirmation in --mode optimize-weak5")
    parser.add_argument("--allow-fresh", default=None, help="Optional comma-separated Fresh card IDs allowed (e.g. '97,220,221,251' or '' for none)")
    parser.add_argument("--max-fresh", type=int, default=-1, help="Max Fresh cards per deck (-1=unconstrained, 0=0-Fresh)")
    parser.add_argument("--exclude-cards", default="", help="Optional comma-separated excluded card IDs (e.g. '111')")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 8))
    parser.add_argument("--db", default=str(_DEFAULT_DB_PATH))
    parser.add_argument("--out", default=str(_DEFAULT_OUT_PATH))
    args = parser.parse_args(argv)

    allow_fresh_ids: Optional[set[int]] = None
    if args.allow_fresh is not None:
        allow_fresh_ids = {int(x) for x in str(args.allow_fresh).split(",") if x.strip()}
    exclude_ids: set[int] = {int(x) for x in str(args.exclude_cards).split(",") if x.strip()}
    allowed_ids = _build_allowed_card_pool(
        load_official_db(Path(args.db)),
        allow_fresh_ids=allow_fresh_ids,
        max_fresh=int(args.max_fresh),
        exclude_ids=exclude_ids,
    )

    if args.mode == "optimize-weak5":
        run_optimize_weak5(args)
        return 0

    db = load_official_db(Path(args.db))
    opp_by_stage = _build_stage_opponents(db)
    workers = max(1, int(args.workers))

    if args.mode in ("all", "optimize-maps"):
        print(f"\n=== Stage 1+2A: Optimizing Per-Map Specialist Decks ({workers} workers) ===", flush=True)
        specialists = optimize_all_maps(
            db, opp_by_stage, workers,
            target_map=str(args.map) if args.map else None,
            force=bool(args.map),
            allowed_ids=allowed_ids,
            max_fresh=int(args.max_fresh),
        )
    else:
        specialists = _load_existing_specialists(db, prefer_refined=(args.mode == "validate"))

    if args.mode in ("all", "optimize-universal"):
        print(f"\n=== Stage 1+2B: Optimizing Universal All-Map Deck ({workers} workers) ===", flush=True)
        universal = optimize_universal_deck(db, opp_by_stage, specialists, workers)
    elif args.mode in ("refine-specialists", "refine-map", "validate"):
        cp_u = _CHECKPOINT_DIR / "universal_best.json"
        if not cp_u.exists():
            raise FileNotFoundError(f"Missing universal checkpoint {cp_u}; run --mode optimize-universal first.")
        universal = json.loads(cp_u.read_text(encoding="utf-8"))
    else:
        universal = None

    if args.mode in ("all", "refine-specialists", "refine-map"):
        assert universal is not None
        if args.mode == "refine-map":
            if not args.map:
                raise ValueError("--map is required when --mode refine-map")
            print(f"\n=== Stage 2B: Re-refining {args.map} under V3.2 ({workers} workers) ===", flush=True)
            specialists = refine_specialists_from_universal(
                db, opp_by_stage, specialists, universal, workers,
                target_map=str(args.map), force=True,
                allowed_ids=allowed_ids, max_fresh=int(args.max_fresh),
            )
        else:
            print(f"\n=== Stage 2B: Transfer-Learning Specialist Refinement ({workers} workers) ===", flush=True)
            specialists = refine_specialists_from_universal(
                db, opp_by_stage, specialists, universal, workers,
                allowed_ids=allowed_ids, max_fresh=int(args.max_fresh),
            )

    if args.mode in ("all", "validate"):
        assert universal is not None
        run_blind_validation(db, specialists, universal, workers, Path(args.out))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
