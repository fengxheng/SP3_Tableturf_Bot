"""Sim-to-Real Unbiased Lv.3 NPC Calibrator (Milestone 6 Phase 4 Stage 1A).

Parses unbiased Switch match archives (`--since 20261208` covering WIN+LOSE+DRAW),
extracts unambiguous enemy placements and Passes via `winloss_report._turn_packets`
and `MatchDeckTracker._match_unique_enemy_played_card`, splits 80/20 by match ID,
and calibrates one heuristic `WeightsConfig` + `noise_temp` per official Lv.3 AI
style (`Balance`, `Aggressive`, `AccumulateSpecial`).

Usage:
    uv run python platform/pc/npc_calibrator.py --since 20261208 --workers 16 \
        --out platform/pc/configs/calibrated_npc_weights.json
"""

from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

_PC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PC_DIR.parent.parent
_CONFIGS_DIR = _PC_DIR / "configs"
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import BOARD_MAX_SIZE, DECK_UNKNOWN, BoardCell, GamePhase, HandCardInfo, TableturfStatePacket
from py_bridge import AIActionType, TableturfCoreBridge, WeightsConfig
from tableturf_db import card_to_hand_info, load_official_db, stage_to_map_spec
import tuner_sim as ts
from vision.deck_config import DeckMapConfig
from vision.deck_tracker import MatchDeckTracker, resolve_live_enemy_identity
from vision.stage_catalog import get_default_stage_catalog
import winloss_report as wl

AI_STYLES: Tuple[str, ...] = ("Balance", "Aggressive", "AccumulateSpecial")


@dataclass
class EnemySample:
    match_id: str
    npc_name: str
    npc_idx: int
    ai_style: str
    turn_left: int
    board_swapped: np.ndarray
    center_r: int
    center_c: int
    my_sp: int
    opp_sp: int
    played_num: int  # 0 if PASS
    placed_coords: FrozenSet[Tuple[int, int]]
    is_special: bool
    is_pass: bool
    rem_deck_nums: Tuple[int, ...]
    opp_tile_count: int
    draw3_nums: Tuple[int, int, int]
    real_overwrote_opp: bool
    real_min_dist: float


_W_BRIDGE: Optional[TableturfCoreBridge] = None
_W_CARDS: Optional[Dict[int, HandCardInfo]] = None
_W_SAMPLES: Optional[Dict[str, Tuple[List[EnemySample], List[EnemySample]]]] = None
_W_SIM: Optional[ts.TableturfMatchSim] = None


def _init_cal_worker(dll_path: str, samples_by_style: Optional[Dict[str, Tuple[List[EnemySample], List[EnemySample]]]]) -> None:
    global _W_BRIDGE, _W_CARDS, _W_SAMPLES, _W_SIM
    _W_BRIDGE = TableturfCoreBridge(dll_path)
    _W_SIM = ts.TableturfMatchSim(_W_BRIDGE)
    db = load_official_db(_CONFIGS_DIR / "tableturf_official_db.json")
    _W_CARDS = {int(c["number"]): card_to_hand_info(c) for c in db["cards"]}
    _W_SAMPLES = samples_by_style


def _sample_to_pkt1(s: EnemySample, cards_map: Dict[int, HandCardInfo]) -> TableturfStatePacket:
    rem_cards = [cards_map[n] for n in s.rem_deck_nums if n in cards_map]
    dsum = ts._make_deck_summary(rem_cards, enemy_sp=s.opp_sp)
    if s.is_pass:
        hand = [copy.deepcopy(cards_map[n]) for n in s.draw3_nums] + [HandCardInfo()]
    else:
        hand = [copy.deepcopy(cards_map[s.played_num]), HandCardInfo(), HandCardInfo(), HandCardInfo()]
    return TableturfStatePacket(
        seq_num=13 - s.turn_left,
        game_phase=GamePhase.TURN_HAND,
        turn_left=s.turn_left,
        my_sp=s.my_sp,
        cursor_slot=0,
        board_center_row=s.center_r,
        board_center_col=s.center_c,
        deck_info=dsum,
        hand=hand,
        board=s.board_swapped,
    )


def _sample_to_pkt4(s: EnemySample, cards_map: Dict[int, HandCardInfo]) -> TableturfStatePacket:
    rem_cards = [cards_map[n] for n in s.rem_deck_nums if n in cards_map]
    dsum = ts._make_deck_summary(rem_cards, enemy_sp=s.opp_sp)
    if s.is_pass:
        c0 = cards_map[s.rem_deck_nums[0]] if s.rem_deck_nums else cards_map[s.draw3_nums[0]]
        hand = [copy.deepcopy(c0)] + [copy.deepcopy(cards_map[n]) for n in s.draw3_nums]
    else:
        hand = [copy.deepcopy(cards_map[s.played_num])] + [copy.deepcopy(cards_map[n]) for n in s.draw3_nums]
    return TableturfStatePacket(
        seq_num=13 - s.turn_left,
        game_phase=GamePhase.TURN_HAND,
        turn_left=s.turn_left,
        my_sp=s.my_sp,
        cursor_slot=0,
        board_center_row=s.center_r,
        board_center_col=s.center_c,
        deck_info=dsum,
        hand=hand,
        board=s.board_swapped,
    )


def _eval_sample_subset(
    bridge: TableturfCoreBridge,
    cards_map: Dict[int, HandCardInfo],
    samples: Sequence[EnemySample],
    w: WeightsConfig,
    temp: float = 150.0,
) -> Dict[str, Any]:
    n_place = 0
    top1_hits = 0
    top3_hits = 0
    in_beam_hits = 0
    nll_sum = 0.0
    nll_cnt = 0

    n_all4 = 0
    pred_pass = 0
    real_pass = 0
    pred_sp = 0
    real_sp = 0
    pred_cells_e: List[int] = []
    real_cells_e: List[int] = []
    pred_cells_m: List[int] = []
    real_cells_m: List[int] = []
    pred_cells_l: List[int] = []
    real_cells_l: List[int] = []
    pred_ow = 0
    real_ow = 0
    pred_dists: List[float] = []
    real_dists: List[float] = []
    pass_hits = 0
    pass_tot = 0

    t_scale = max(40.0, float(temp))
    opp_mask_cache: Dict[int, np.ndarray] = {}

    for idx_s, s in enumerate(samples):
        # 1) Conditional placement match (on played card only, Top-12)
        if not s.is_pass:
            n_place += 1
            pkt1 = _sample_to_pkt1(s, cards_map)
            cands = bridge.compute_top_moves(pkt1, w, max_moves=12)
            card0 = pkt1.hand[0]
            matched_rank = -1
            cand_scores: List[float] = []
            for rank, m in enumerate(cands):
                cand_scores.append(float(m.total_score))
                if m.action_type == AIActionType.PLACE and m.card_slot == 0:
                    cells = frozenset(
                        (br, bc)
                        for br, bc, _ in ts._extract_placed_cells(card0, m.rotation, m.anchor_row, m.anchor_col)
                        if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE
                    )
                    if cells == s.placed_coords and bool(m.use_sp) == s.is_special:
                        if matched_rank < 0:
                            matched_rank = rank
            if matched_rank == 0:
                top1_hits += 1
            if 0 <= matched_rank < 3:
                top3_hits += 1
            if matched_rank >= 0:
                in_beam_hits += 1
                sc_arr = np.array(cand_scores, dtype=np.float64) / t_scale
                mx = float(sc_arr.max())
                lse = mx + math.log(float(np.sum(np.exp(np.clip(sc_arr - mx, -40.0, 0.0)))))
                nll_sum += max(0.0, lse - float(sc_arr[matched_rank]))
            else:
                nll_sum += 4.5
            nll_cnt += 1

        # 2) 4-card decision alignment
        pkt4 = _sample_to_pkt4(s, cards_map)
        dec = bridge.compute_best_move(pkt4, w)
        n_all4 += 1
        if s.is_pass:
            real_pass += 1
            pass_tot += 1
            if dec.action_type == AIActionType.PASS:
                pass_hits += 1
        else:
            rc = cards_map[s.played_num].cell_count
            if s.turn_left >= 9:
                real_cells_e.append(rc)
            elif s.turn_left >= 4:
                real_cells_m.append(rc)
            else:
                real_cells_l.append(rc)
            if s.is_special:
                real_sp += 1
            if s.real_overwrote_opp:
                real_ow += 1
            if s.real_min_dist >= 0.0:
                real_dists.append(s.real_min_dist)

        if dec.action_type == AIActionType.PASS:
            pred_pass += 1
        elif 0 <= dec.card_slot < 4 and pkt4.hand[dec.card_slot].valid:
            pc = pkt4.hand[dec.card_slot]
            pcc = int(pc.cell_count)
            if s.turn_left >= 9:
                pred_cells_e.append(pcc)
            elif s.turn_left >= 4:
                pred_cells_m.append(pcc)
            else:
                pred_cells_l.append(pcc)
            if dec.use_sp:
                pred_sp += 1
            placed = ts._extract_placed_cells(pc, dec.rotation, dec.anchor_row, dec.anchor_col)
            ow_hit = False
            for br, bc, _ in placed:
                if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE:
                    if int(s.board_swapped[br, bc]) == int(BoardCell.ENEMY_NORMAL):
                        ow_hit = True
                        break
            if ow_hit:
                pred_ow += 1
            opp_rs, opp_cs = np.where(
                (s.board_swapped == int(BoardCell.ENEMY_NORMAL))
                | (s.board_swapped == int(BoardCell.ENEMY_SPECIAL))
            )
            if len(opp_rs) > 0 and placed:
                md = 99.0
                for br, bc, _ in placed:
                    d_arr = np.abs(opp_rs - br) + np.abs(opp_cs - bc)
                    md = min(md, float(d_arr.min()))
                pred_dists.append(md)

    top1 = top1_hits / max(1, n_place)
    top3 = top3_hits / max(1, n_place)
    in_beam = in_beam_hits / max(1, n_place)
    nll = nll_sum / max(1, nll_cnt)

    r_pass_r = real_pass / max(1, n_all4)
    p_pass_r = pred_pass / max(1, n_all4)
    r_sp_r = real_sp / max(1, n_place)
    p_sp_r = pred_sp / max(1, n_all4 - pred_pass)
    r_ow_r = real_ow / max(1, n_place)
    p_ow_r = pred_ow / max(1, n_all4 - pred_pass)

    def _mean(xs: List[float | int], fb: float = 0.0) -> float:
        return float(statistics.fmean(xs)) if xs else fb

    macro_pen = (
        4.0 * abs(p_pass_r - r_pass_r)
        + 3.5 * abs(p_sp_r - r_sp_r)
        + 2.5 * abs(p_ow_r - r_ow_r)
        + 0.12 * abs(_mean(pred_cells_e) - _mean(real_cells_e))
        + 0.12 * abs(_mean(pred_cells_m) - _mean(real_cells_m))
        + 0.10 * abs(_mean(pred_cells_l) - _mean(real_cells_l))
        + 0.15 * abs(_mean(pred_dists) - _mean(real_dists))
    )
    # Higher objective = better fit
    objective = (1.6 * top1 + 1.0 * top3 + 0.4 * in_beam - 0.35 * nll) - macro_pen
    return {
        "objective": float(objective),
        "n_place": n_place,
        "n_pass": pass_tot,
        "top1": float(top1),
        "top3": float(top3),
        "in_beam": float(in_beam),
        "nll": float(nll),
        "pass_acc": float(pass_hits / max(1, pass_tot)),
        "macro_pen": float(macro_pen),
        "real_pass_rate": float(r_pass_r),
        "pred_pass_rate": float(p_pass_r),
        "real_sp_rate": float(r_sp_r),
        "pred_sp_rate": float(p_sp_r),
        "real_ow_rate": float(r_ow_r),
        "pred_ow_rate": float(p_ow_r),
        "real_cells_early": _mean(real_cells_e),
        "pred_cells_early": _mean(pred_cells_e),
        "real_cells_mid": _mean(real_cells_m),
        "pred_cells_mid": _mean(pred_cells_m),
        "real_cells_late": _mean(real_cells_l),
        "pred_cells_late": _mean(pred_cells_l),
        "real_min_dist": _mean(real_dists),
        "pred_min_dist": _mean(pred_dists),
    }


def _worker_eval_candidate(payload: Tuple[str, str, dict, float]) -> Tuple[dict, Dict[str, Any]]:
    assert _W_BRIDGE is not None and _W_CARDS is not None and _W_SAMPLES is not None
    style, split_key, w_dict, temp = payload
    w = ts._weights_from_dict(w_dict)
    samples = _W_SAMPLES[style][0 if split_key == "train" else 1]
    res = _eval_sample_subset(_W_BRIDGE, _W_CARDS, samples, w, temp=temp)
    return w_dict, res


def _worker_sim_eval(payload: List[Tuple[str, str, Tuple[int, ...], int, dict, float, int]]) -> List[Tuple[str, float]]:
    assert _W_SIM is not None and _W_CARDS is not None
    db = load_official_db(_CONFIGS_DIR / "tableturf_official_db.json")
    stages = {str(s["code_name"]): stage_to_map_spec(s) for s in db["stages"]}
    md = json.loads((_CONFIGS_DIR / "map_decks.json").read_text(encoding="utf-8"))
    out: List[Tuple[str, float]] = []
    for npc_name, map_code, npc_deck_nums, npc_idx, w_npc_d, temp_npc, seed in payload:
        mspec = stages[map_code]
        slot = int(md["map_decks"].get(map_code, md["default_deck"]))
        our_ids = md["deck_cards"][str(slot)]
        our_cards = [_W_CARDS[int(c)] for c in our_ids]
        npc_cards = our_cards if npc_idx == 18 else [_W_CARDS[int(c)] for c in npc_deck_nums]
        w_npc = ts._weights_from_dict(w_npc_d)
        mode_our = 2 if npc_idx == 18 else 1
        ctx_our = {
            "mode": mode_our, "npc_idx": npc_idx, "rollout_budget": 400,
            "top_k": 12, "halving_keep_k": 4, "rollout_threads": 1,
        }
        r1 = _W_SIM.play_match(
            None, w_npc, seed=seed, map_spec=mspec,
            deck_a_cards=our_cards, deck_b_cards=npc_cards,
            ctx_cfg_a=ctx_our, temp_b=temp_npc,
        )
        r2 = _W_SIM.play_match(
            w_npc, None, seed=seed + 50000, map_spec=mspec,
            deck_a_cards=npc_cards, deck_b_cards=our_cards,
            ctx_cfg_b=ctx_our, temp_a=temp_npc,
        )
        w1 = 1.0 if r1.diff > 0 else (0.5 if r1.diff == 0 else 0.0)
        w2 = 1.0 if (-r2.diff) > 0 else (0.5 if r2.diff == 0 else 0.0)
        out.append((npc_name, w1 + w2))
    return out


def extract_observations(since: str, seed: int, max_moves_per_style: int) -> Tuple[Dict[str, Tuple[List[EnemySample], List[EnemySample]]], Dict[str, Any]]:
    db = load_official_db(_CONFIGS_DIR / "tableturf_official_db.json")
    cards_by_num = {int(c["number"]): c for c in db["cards"]}
    npcs_by_idx = {i: n for i, n in enumerate(db["npcs"])}
    presets = db["preset_decks"]
    deck_cfg = DeckMapConfig.load(_CONFIGS_DIR / "map_decks.json")
    cat = get_default_stage_catalog()

    mdir = _REPO_ROOT / "debug_output" / "matches"
    dirs = sorted(d for d in mdir.iterdir() if d.is_dir() and (not since or d.name >= f"match_{since}"))

    raw_by_style: Dict[str, List[EnemySample]] = {s: [] for s in AI_STYLES}
    match_counts = collections.Counter()
    skip_short = 0

    for d in dirs:
        meta_p = d / "meta.json"
        pk_p = d / "packets.bin"
        if not (meta_p.is_file() and pk_p.is_file()):
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if int(meta.get("npc_level") or 0) != 3:
            continue
        npc_name = str(meta.get("npc_name") or "").strip()
        one_based = cat.npc_catalog_index(npc_name)
        if one_based is None:
            continue
        npc_idx = one_based - 1
        npc_row = npcs_by_idx.get(npc_idx)
        if npc_row is None:
            continue
        ai_style = str(npc_row.get("lv3_ai_type") or npc_row["ai_types"][2])
        if ai_style not in raw_by_style:
            continue

        pkts = wl._turn_packets(pk_p.read_bytes())
        if len(pkts) < 10 or 12 not in pkts:
            skip_short += 1
            continue

        b12 = pkts[12].board
        rs, cs = np.where(b12 != int(BoardCell.WALL))
        if rs.size == 0:
            continue
        r_sum = int(rs.min()) + int(rs.max())
        c_sum = int(cs.min()) + int(cs.max())
        center_r, center_c = r_sum // 2, c_sum // 2

        dslot = int(meta.get("deck_slot") or 0)
        our_cards = deck_cfg.get_deck_card_numbers(dslot)
        if npc_idx == 18:
            if not our_cards:
                continue
            enemy_roster_nums = list(our_cards)
        else:
            enemy_roster_nums = [int(x) for x in presets[str(npc_row["lv3_deck"])]]

        trk = MatchDeckTracker(turn_debounce_frames=1, known_deck_numbers=our_cards)
        trk.set_enemy_identity(*resolve_live_enemy_identity(npc_name, catalog=cat))

        match_counts[ai_style] += 1
        rng_m = random.Random(hash((d.name, seed)) & 0xFFFFFFFF)

        # Replay turns 12..1 tracking enemy unique moves
        esp_tracked = 0
        activated_en_sp: set[Tuple[int, int]] = set()
        for r_i, c_i in zip(*np.where(b12 == int(BoardCell.ENEMY_SPECIAL))):
            if ts._is_8nb_filled(b12, int(r_i), int(c_i)):
                activated_en_sp.add((int(r_i), int(c_i)))

        for t in range(12, 1, -1):
            if t not in pkts or (t - 1) not in pkts:
                continue
            p_cur = pkts[t]
            p_nxt = pkts[t - 1]
            b_cur = p_cur.board
            b_nxt = p_nxt.board

            esp_obs = int(p_cur.deck_info.enemy_sp)
            esp_t = esp_obs if esp_obs != DECK_UNKNOWN else esp_tracked
            esp_nxt_obs = int(p_nxt.deck_info.enemy_sp)

            prev_mask = trk.enemy_played_mask
            en_mask_prev = (b_cur == int(BoardCell.ENEMY_NORMAL)) | (b_cur == int(BoardCell.ENEMY_SPECIAL))
            en_mask_cur = (b_nxt == int(BoardCell.ENEMY_NORMAL)) | (b_nxt == int(BoardCell.ENEMY_SPECIAL))
            new_en_mask = en_mask_cur & (~en_mask_prev)
            new_rs, new_cs = np.where(new_en_mask)
            new_en_coords = [(int(r), int(c)) for r, c in zip(new_rs, new_cs)]
            sp_rs, sp_cs = np.where(new_en_mask & (b_nxt == int(BoardCell.ENEMY_SPECIAL)))
            new_en_sp_coords = [(int(r), int(c)) for r, c in zip(sp_rs, sp_cs)]
            en_overwrote_my = int(np.count_nonzero(en_mask_cur & (b_cur == int(BoardCell.MY_NORMAL))))
            new_clash_walls = int(np.count_nonzero((b_nxt == int(BoardCell.WALL)) & (b_cur == int(BoardCell.EMPTY))))

            # Unplayed enemy card numbers before this turn
            rem_nums = tuple(
                enemy_roster_nums[s_i]
                for s_i in range(15)
                if (prev_mask & (1 << s_i)) == 0
            )
            if len(rem_nums) < 3:
                rem_nums = tuple(enemy_roster_nums)

            # Update tracker for next turn state
            trk.update(
                board=b_cur, hand=p_cur.hand, phase=GamePhase.TURN_HAND, turn_left=t,
                observed_enemy_sp=None if esp_obs == DECK_UNKNOWN else esp_obs,
            )
            if trk.enemy_sp != DECK_UNKNOWN:
                esp_tracked = trk.enemy_sp

            # Determine unambiguous move
            matched = None
            if len(new_en_coords) > 0:
                matched = trk._match_unique_enemy_played_card(
                    new_en_coords,
                    new_en_sp_coords,
                    en_overwrote_my=en_overwrote_my,
                    new_clash_walls=new_clash_walls,
                    prev_enemy_sp=esp_t,
                )

            newly_act = 0
            for r_i, c_i in zip(*np.where(b_nxt == int(BoardCell.ENEMY_SPECIAL))):
                coord = (int(r_i), int(c_i))
                if coord not in activated_en_sp and ts._is_8nb_filled(b_nxt, coord[0], coord[1]):
                    activated_en_sp.add(coord)
                    newly_act += 1

            is_pass = (len(new_en_coords) == 0 and new_clash_walls == 0)
            if matched is not None or is_pass:
                b_sw = ts._swap_board_perspective_bbox(b_cur, r_sum, c_sum)
                opp_tiles = int(np.count_nonzero((b_sw == int(BoardCell.ENEMY_NORMAL)) | (b_sw == int(BoardCell.ENEMY_SPECIAL))))
                if is_pass:
                    pool_draw = list(rem_nums)
                    rng_m.shuffle(pool_draw)
                    while len(pool_draw) < 3:
                        pool_draw.extend(enemy_roster_nums)
                    raw_by_style[ai_style].append(
                        EnemySample(
                            match_id=d.name, npc_name=npc_name, npc_idx=npc_idx, ai_style=ai_style,
                            turn_left=t, board_swapped=b_sw, center_r=center_r, center_c=center_c,
                            my_sp=esp_t, opp_sp=int(p_cur.my_sp), played_num=0,
                            placed_coords=frozenset(), is_special=False, is_pass=True,
                            rem_deck_nums=rem_nums, opp_tile_count=opp_tiles,
                            draw3_nums=(pool_draw[0], pool_draw[1], pool_draw[2]),
                            real_overwrote_opp=False, real_min_dist=-1.0,
                        )
                    )
                else:
                    assert matched is not None
                    mslot, cmeta = matched
                    p_num = int(cmeta.card_number)
                    pool_draw = [x for x in rem_nums if x != p_num]
                    rng_m.shuffle(pool_draw)
                    while len(pool_draw) < 3:
                        pool_draw.extend(x for x in enemy_roster_nums if x != p_num)
                    placed_sw = frozenset(
                        (r_sum - r_i, c_sum - c_i) for r_i, c_i in new_en_coords
                    )
                    sp_dropped = (
                        esp_nxt_obs != DECK_UNKNOWN
                        and esp_t > 0
                        and esp_nxt_obs < (esp_t + newly_act)
                    )
                    is_sp_atk = bool((en_overwrote_my > 0) or sp_dropped)
                    if cmeta.sp_cost == 0 or esp_t < cmeta.sp_cost:
                        is_sp_atk = False

                    opp_rs, opp_cs = np.where(
                        (b_sw == int(BoardCell.ENEMY_NORMAL)) | (b_sw == int(BoardCell.ENEMY_SPECIAL))
                    )
                    r_md = -1.0
                    if len(opp_rs) > 0:
                        md = 99.0
                        for br, bc in placed_sw:
                            md = min(md, float((np.abs(opp_rs - br) + np.abs(opp_cs - bc)).min()))
                        r_md = md

                    raw_by_style[ai_style].append(
                        EnemySample(
                            match_id=d.name, npc_name=npc_name, npc_idx=npc_idx, ai_style=ai_style,
                            turn_left=t, board_swapped=b_sw, center_r=center_r, center_c=center_c,
                            my_sp=esp_t, opp_sp=int(p_cur.my_sp), played_num=p_num,
                            placed_coords=placed_sw, is_special=is_sp_atk, is_pass=False,
                            rem_deck_nums=rem_nums, opp_tile_count=opp_tiles,
                            draw3_nums=(pool_draw[0], pool_draw[1], pool_draw[2]),
                            real_overwrote_opp=(en_overwrote_my > 0), real_min_dist=r_md,
                        )
                    )

        # Finalize last step tracker update so next loop starts clean (match-level tracker)
    # Match-ID stratified 80/20 split per style (stratified across NPCs)
    splits: Dict[str, Tuple[List[EnemySample], List[EnemySample]]] = {}
    rng = random.Random(seed)
    stats_summary: Dict[str, Any] = {"matches_by_style": dict(match_counts), "skipped_short": skip_short, "samples": {}}

    for style in AI_STYLES:
        items = raw_by_style[style]
        by_npc_match: Dict[str, Dict[str, List[EnemySample]]] = collections.defaultdict(lambda: collections.defaultdict(list))
        for s in items:
            by_npc_match[s.npc_name][s.match_id].append(s)

        tr_list: List[EnemySample] = []
        va_list: List[EnemySample] = []
        for npc_n, m_map in sorted(by_npc_match.items()):
            mids = sorted(m_map.keys())
            rng.shuffle(mids)
            n_va = max(1, int(round(0.20 * len(mids)))) if len(mids) >= 5 else max(0, len(mids) // 5)
            va_set = set(mids[:n_va])
            for mid, slist in m_map.items():
                if mid in va_set:
                    va_list.extend(slist)
                else:
                    tr_list.extend(slist)

        # Stratified cap if exceeding max_moves_per_style
        if max_moves_per_style > 0 and (len(tr_list) + len(va_list)) > max_moves_per_style:
            cap_tr = int(max_moves_per_style * 0.80)
            cap_va = max_moves_per_style - cap_tr
            rng.shuffle(tr_list)
            rng.shuffle(va_list)
            tr_list = tr_list[:cap_tr]
            va_list = va_list[:cap_va]

        splits[style] = (tr_list, va_list)
        n_pl = sum(1 for x in (tr_list + va_list) if not x.is_pass)
        n_ps = sum(1 for x in (tr_list + va_list) if x.is_pass)
        stats_summary["samples"][style] = {
            "raw_total": len(items),
            "used_train": len(tr_list),
            "used_val": len(va_list),
            "place_moves": n_pl,
            "pass_moves": n_ps,
        }

    return splits, stats_summary


def _legacy_weights_for_style(style: str) -> WeightsConfig:
    if style == "Aggressive":
        w = ts.lv3_rush_wall_weights()
    elif style == "AccumulateSpecial":
        w = ts.lv3_sp_nuker_weights()
    else:
        w = ts.lv3_greedy_big_weights()
    w.ply2_discount_pct = 0
    for st in w.stages:
        st.w_nnue = 0
    return w


def _calibrate_style(
    pool: ProcessPoolExecutor,
    style: str,
    seed: int,
) -> Tuple[WeightsConfig, float, dict, dict, dict, dict]:
    w_init = _legacy_weights_for_style(style)
    [(_, init_tr), (_, init_va)] = list(
        pool.map(
            _worker_eval_candidate,
            [
                (style, "train", asdict(w_init), 150.0),
                (style, "val", asdict(w_init), 150.0),
            ],
        )
    )

    best_w = copy.deepcopy(w_init)
    best_obj = init_tr["objective"]

    # Tunable coordinates: (stage_idx or -1 for top-level, field_name, candidate values)
    coords: List[Tuple[int, str, Tuple[int, ...]]] = [
        (-1, "ply2_discount_pct", (0, 15, 30, 45)),
        (0, "w_area", (70, 110, 150, 200, 250)),
        (0, "w_territory", (20, 50, 85, 130)),
        (0, "w_frontier", (20, 55, 95, 145)),
        (0, "w_advance", (15, 40, 70, 105)),
        (0, "w_block", (20, 45, 75, 110)),
        (0, "w_sp_gain", (250, 420, 620, 850)),
        (0, "w_near_sp", (20, 50, 85, 130)),
        (0, "p_sp_unit", (1000, 1500, 1900, 2400)),
        (0, "w_big_card", (0, 25, 55, 95, 140)),
        (0, "pass_threshold", (-450, -300, -150, -50)),
        (1, "w_area", (110, 160, 210, 260)),
        (1, "w_territory", (15, 45, 80, 120)),
        (1, "w_frontier", (10, 35, 65, 100)),
        (1, "w_advance", (5, 20, 40, 65)),
        (1, "w_block", (15, 40, 70, 105)),
        (1, "w_sp_gain", (220, 400, 600, 820)),
        (1, "w_near_sp", (15, 45, 80, 120)),
        (1, "p_sp_unit", (250, 450, 680, 950)),
        (1, "w_enemy_overwrite", (40, 80, 125, 175)),
        (1, "w_big_card", (0, 20, 50, 90)),
        (1, "pass_threshold", (-420, -250, -120, -20)),
        (2, "w_area", (180, 240, 290, 340)),
        (2, "w_sp_gain", (40, 100, 180, 280)),
        (2, "p_sp_unit", (0, 30, 80, 160, 260)),
        (2, "w_enemy_overwrite", (80, 130, 180, 240)),
        (2, "w_big_card", (0, 15, 40, 75)),
        (2, "pass_threshold", (-600, -450, -300, -150)),
    ]

    # Coordinate sweep (2 passes)
    for _pass in range(2):
        improved_any = False
        for s_idx, fname, vals in coords:
            cands_payload = []
            seen_d = set()
            for v in vals:
                cand = copy.deepcopy(best_w)
                if s_idx < 0:
                    setattr(cand, fname, int(v))
                else:
                    setattr(cand.stages[s_idx], fname, int(v))
                d = asdict(cand)
                key = json.dumps(d, sort_keys=True)
                if key not in seen_d:
                    seen_d.add(key)
                    cands_payload.append((style, "train", d, 150.0))
            if not cands_payload:
                continue
            for wd, res in pool.map(_worker_eval_candidate, cands_payload):
                if res["objective"] > best_obj + 1e-4:
                    best_obj = res["objective"]
                    best_w = ts._weights_from_dict(wd)
                    improved_any = True
        if not improved_any:
            break

    # Random joint exploration (32 candidates in 2 waves)
    rng = random.Random(seed + hash(style) % 10000)
    for _wave in range(2):
        batch = []
        for _ in range(16):
            cand = ts.mutate_weights(best_w, rng, scale=0.22)
            cand.beam_width = best_w.beam_width
            cand.ply2_discount_pct = best_w.ply2_discount_pct
            for st in cand.stages:
                st.w_nnue = 0
                st.w_mobility = 0
                st.w_adversarial = 0
                st.p_sp_waste = 0
            batch.append((style, "train", asdict(cand), 150.0))
        for wd, res in pool.map(_worker_eval_candidate, batch):
            if res["objective"] > best_obj + 1e-4:
                best_obj = res["objective"]
                best_w = ts._weights_from_dict(wd)

    # Fit noise_temp on train set for best_w (check NLL across candidate temperatures)
    best_temp = 150.0
    best_nll = 1e9
    temp_cands = [(style, "train", asdict(best_w), float(t)) for t in (60.0, 90.0, 120.0, 160.0, 220.0, 300.0, 420.0, 600.0)]
    for t_val, (_, res) in zip((60.0, 90.0, 120.0, 160.0, 220.0, 300.0, 420.0, 600.0), pool.map(_worker_eval_candidate, temp_cands)):
        if res["nll"] < best_nll:
            best_nll = res["nll"]
            best_temp = float(t_val)

    [(_, final_tr), (_, final_va)] = list(
        pool.map(
            _worker_eval_candidate,
            [
                (style, "train", asdict(best_w), best_temp),
                (style, "val", asdict(best_w), best_temp),
            ],
        )
    )
    return best_w, best_temp, init_tr, init_va, final_tr, final_va


def run_sim_to_real_check(
    pool: ProcessPoolExecutor,
    profiles: Dict[str, Tuple[WeightsConfig, float]],
    games_per_npc: int,
    seed: int,
) -> Dict[str, Any]:
    if games_per_npc <= 0:
        return {}
    db = load_official_db(_CONFIGS_DIR / "tableturf_official_db.json")
    presets = db["preset_decks"]
    cat = get_default_stage_catalog()
    hist_rows = [
        json.loads(l)
        for l in (_REPO_ROOT / "debug_output" / "stats" / "match_history.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    real_wrs: Dict[str, float] = {}
    orig15 = {
        r["npc_name"]
        for r in hist_rows
        if "2026-12-03T00:57:00" <= r["timestamp"] < "2026-12-06T18:05:00" and r.get("npc_level") == 3
    }
    by_npc = collections.defaultdict(list)
    for r in hist_rows:
        if r.get("npc_level") != 3:
            continue
        cutoff = "2026-12-03T00:57:00" if r["npc_name"] in orig15 else "2026-12-08T00:00:00"
        if r["timestamp"] >= cutoff:
            by_npc[r["npc_name"]].append(r["outcome"] == "WIN")
    for npc_n, wins in by_npc.items():
        if len(wins) >= 20:
            real_wrs[npc_n] = sum(wins) / len(wins)

    npcs_by_idx = {i: n for i, n in enumerate(db["npcs"])}
    pairs_per_npc = max(1, games_per_npc // 2)

    def _eval_suite(use_calibrated: bool) -> Dict[str, float]:
        tasks = []
        for npc_n in sorted(real_wrs.keys()):
            ob = cat.npc_catalog_index(npc_n)
            if ob is None:
                continue
            nidx = ob - 1
            nrow = npcs_by_idx[nidx]
            st_code = str(nrow["lv3_map"])
            style = str(nrow.get("lv3_ai_type") or nrow["ai_types"][2])
            dk = tuple(int(x) for x in presets[str(nrow["lv3_deck"])])
            if use_calibrated:
                w_npc, t_npc = profiles[style]
            else:
                w_npc, t_npc = _legacy_weights_for_style(style), 0.0
            wd = asdict(w_npc)
            for p_i in range(pairs_per_npc):
                tasks.append((npc_n, st_code, dk, nidx, wd, t_npc, seed + nidx * 1000 + p_i))

        n_chunks = min(len(tasks), 32)
        chunks = [[] for _ in range(n_chunks)]
        for i, it in enumerate(tasks):
            chunks[i % n_chunks].append(it)
        w_sum = collections.Counter()
        g_cnt = collections.Counter()
        for res in pool.map(_worker_sim_eval, [c for c in chunks if c]):
            for nn, pts in res:
                w_sum[nn] += pts
                g_cnt[nn] += 2
        return {nn: w_sum[nn] / g_cnt[nn] for nn in sorted(real_wrs.keys()) if g_cnt[nn] > 0}

    leg_wrs = _eval_suite(False)
    cal_wrs = _eval_suite(True)

    def _corr_metrics(sim_map: Dict[str, float]) -> Dict[str, float]:
        keys = sorted(set(real_wrs) & set(sim_map))
        x = np.array([real_wrs[k] for k in keys], dtype=np.float64)
        y = np.array([sim_map[k] for k in keys], dtype=np.float64)
        mae = float(np.mean(np.abs(y - x)))
        pear = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-9 and np.std(y) > 1e-9 else 0.0
        rx = np.argsort(np.argsort(x)).astype(np.float64)
        ry = np.argsort(np.argsort(y)).astype(np.float64)
        spear = float(np.corrcoef(rx, ry)[0, 1]) if np.std(rx) > 1e-9 and np.std(ry) > 1e-9 else 0.0
        return {
            "real_mean": float(np.mean(x)),
            "sim_mean": float(np.mean(y)),
            "mae": mae,
            "pearson": pear,
            "spearman": spear,
        }

    return {
        "real_wrs": real_wrs,
        "legacy_sim_wrs": leg_wrs,
        "calibrated_sim_wrs": cal_wrs,
        "legacy_metrics": _corr_metrics(leg_wrs),
        "calibrated_metrics": _corr_metrics(cal_wrs),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--since", default="20261208")
    ap.add_argument("--out", default=str(_CONFIGS_DIR / "calibrated_npc_weights.json"))
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--max-moves-per-style", type=int, default=1200)
    ap.add_argument("--eval-sim-games", type=int, default=40)
    ap.add_argument("--dll", default=str(_REPO_ROOT / "build" / "frozen_v40_core.dll"))
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    print(f"[Calibrator] Extracting unbiased Lv.3 transitions since {args.since}...", flush=True)
    splits, summary = extract_observations(args.since, int(args.seed), int(args.max_moves_per_style))
    print(f"  Matches by style: {summary['matches_by_style']} (skipped_short={summary['skipped_short']})", flush=True)
    for st in AI_STYLES:
        print(f"  {st:18s}: {summary['samples'][st]}", flush=True)

    profiles_out: Dict[str, Any] = {}
    profiles_obj: Dict[str, Tuple[WeightsConfig, float]] = {}

    with ProcessPoolExecutor(
        max_workers=max(1, int(args.workers)),
        initializer=_init_cal_worker,
        initargs=(str(args.dll), splits),
    ) as pool:
        for st in AI_STYLES:
            t_s = time.perf_counter()
            best_w, best_t, init_tr, init_va, final_tr, final_va = _calibrate_style(pool, st, int(args.seed))
            profiles_obj[st] = (best_w, best_t)
            profiles_out[st] = {
                "weights": asdict(best_w),
                "noise_temp": best_t,
                "train_before": init_tr,
                "train_after": final_tr,
                "val_before": init_va,
                "val_after": final_va,
            }
            print(
                f"\n=== Style {st} ({time.perf_counter()-t_s:.1f}s) | ply2={best_w.ply2_discount_pct}% temp={best_t:.0f} ===",
                flush=True,
            )
            print(
                f"  Hold-out BEFORE: Top1={init_va['top1']*100:5.1f}% Top3={init_va['top3']*100:5.1f}% "
                f"InBeam={init_va['in_beam']*100:5.1f}% NLL={init_va['nll']:.3f} PassAcc={init_va['pass_acc']*100:4.1f}% MacroPen={init_va['macro_pen']:.3f}",
                flush=True,
            )
            print(
                f"  Hold-out AFTER : Top1={final_va['top1']*100:5.1f}% Top3={final_va['top3']*100:5.1f}% "
                f"InBeam={final_va['in_beam']*100:5.1f}% NLL={final_va['nll']:.3f} PassAcc={final_va['pass_acc']*100:4.1f}% MacroPen={final_va['macro_pen']:.3f}",
                flush=True,
            )
            print(
                f"  Macro (Real / Legacy / Calib): "
                f"Pass={final_va['real_pass_rate']*100:4.1f}%/{init_va['pred_pass_rate']*100:4.1f}%/{final_va['pred_pass_rate']*100:4.1f}% | "
                f"SP={final_va['real_sp_rate']*100:4.1f}%/{init_va['pred_sp_rate']*100:4.1f}%/{final_va['pred_sp_rate']*100:4.1f}% | "
                f"OW={final_va['real_ow_rate']*100:4.1f}%/{init_va['pred_ow_rate']*100:4.1f}%/{final_va['pred_ow_rate']*100:4.1f}% | "
                f"CellsM={final_va['real_cells_mid']:.1f}/{init_va['pred_cells_mid']:.1f}/{final_va['pred_cells_mid']:.1f}",
                flush=True,
            )

        print(f"\n[Sim-to-Real] Running {args.eval_sim_games} games/NPC @ B=400 vs real match_history WRs...", flush=True)
        s2r = run_sim_to_real_check(pool, profiles_obj, int(args.eval_sim_games), int(args.seed))
        if s2r:
            print(f"  Legacy    : {s2r['legacy_metrics']}", flush=True)
            print(f"  Calibrated: {s2r['calibrated_metrics']}", flush=True)
            for nn in sorted(s2r["real_wrs"].keys()):
                print(
                    f"    {nn:10s}: Real={s2r['real_wrs'][nn]*100:5.1f}% | "
                    f"Leg={s2r['legacy_sim_wrs'][nn]*100:5.1f}% | Cal={s2r['calibrated_sim_wrs'][nn]*100:5.1f}%",
                    flush=True,
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "since": args.since,
            "dll": str(Path(args.dll).name),
            "seed": int(args.seed),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "summary": summary,
            "sim_to_real": s2r,
        },
        "profiles": profiles_out,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved calibrated NPC weights -> {out_path} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
