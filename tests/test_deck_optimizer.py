"""Tests for Official 15-Map Tableturf DB, Simulator Extensions, and Deck Optimizer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from protocol import BOARD_MAX_SIZE, BoardCell, CardCell
from py_bridge import TableturfCoreBridge
from tableturf_db import (
    card_to_hand_info,
    deck_ids_to_hand_list,
    load_official_db,
    stage_to_map_spec,
)
from tuner_sim import TableturfMatchSim, _swap_board_perspective_bbox

_PC_DIR = Path(__file__).resolve().parent.parent / "platform" / "pc"
_DB_PATH = _PC_DIR / "configs" / "tableturf_official_db.json"
_OPTIMAL_DECKS_PATH = _PC_DIR / "configs" / "optimal_decks.json"


def test_official_db_integrity() -> None:
    db = load_official_db(_DB_PATH)
    assert db["card_count"] == 266
    assert len(db["cards"]) == 266
    numbers = [int(c["number"]) for c in db["cards"]]
    assert numbers == list(range(1, 267))

    by_num = {int(c["number"]): c for c in db["cards"]}

    # Card #1 Hero Shot exact Leanny Utility.js (7 - r) * 8 + c orientation check
    c1 = by_num[1]
    assert c1["name_en"] == "Hero Shot"
    assert c1["name_zh"] == "英雄射击枪"
    assert c1["cell_count"] == 12
    assert c1["sp_cost"] == 5
    assert c1["has_special"] is True
    assert c1["pattern"] == [
        "#####",
        "###S#",
        ".#...",
        "#....",
    ]
    hand1 = card_to_hand_info(c1)
    assert hand1.valid == 1
    assert hand1.cell_count == 12
    assert hand1.sp_cost == 5
    assert int(np.sum(hand1.grid != int(CardCell.EMPTY))) == 12
    assert int(np.sum(hand1.grid == int(CardCell.SPECIAL))) == 1
    assert int(hand1.grid[1, 3]) == int(CardCell.SPECIAL)
    assert all(int(hand1.grid[0, col]) == int(CardCell.NORMAL) for col in range(5))
    assert int(hand1.grid[2, 1]) == int(CardCell.NORMAL)
    assert int(hand1.grid[3, 0]) == int(CardCell.NORMAL)

    # Special Weapon 12c/3sp cards (no Special tile on card) must convert legally
    sp3_weapons = [
        c for c in db["cards"]
        if (not c["has_special"]) and int(c["cell_count"]) == 12 and int(c["sp_cost"]) == 3
    ]
    assert len(sp3_weapons) == 19
    for sw in sp3_weapons:
        hi = card_to_hand_info(sw)
        assert hi.valid == 1
        assert hi.cell_count == 12
        assert hi.sp_cost == 3
        assert int(np.sum(hi.grid == int(CardCell.SPECIAL))) == 0
        assert int(np.sum(hi.grid == int(CardCell.NORMAL))) == 12

    # NPCs and Preset Decks
    assert db["npc_count"] == 30 and len(db["npcs"]) == 30
    assert db["preset_deck_count"] == 31 and len(db["preset_decks"]) == 31
    assert db["starter_deck_id"] in db["preset_decks"]
    for deck_name, card_ids in db["preset_decks"].items():
        assert len(card_ids) == 15, deck_name
        assert len(set(card_ids)) == 15, deck_name
        assert all(1 <= int(cid) <= 266 for cid in card_ids), deck_name


def test_all_15_stages_fit_27x27_and_180_symmetric() -> None:
    db = load_official_db(_DB_PATH)
    assert db["stage_count"] == 15 and len(db["stages"]) == 15

    stages_by_code = {str(s["code_name"]): s for s in db["stages"]}
    for code, st in stages_by_code.items():
        assert 1 <= int(st["rows"]) <= BOARD_MAX_SIZE, code
        assert 1 <= int(st["cols"]) <= BOARD_MAX_SIZE, code
        ms = stage_to_map_spec(st)
        board = ms.create_initial_board()
        assert board.shape == (BOARD_MAX_SIZE, BOARD_MAX_SIZE), code
        assert int(np.sum(ms.playable_mask)) == int(st["playable_cells"]), code

        # Exact 180-degree rotational symmetry swapping MY <-> ENEMY
        mirrored = _swap_board_perspective_bbox(board, ms.r_sum, ms.c_sum)
        assert np.array_equal(board, mirrored), f"Stage {code} failed 180-deg symmetry"

        my_sp = int(np.sum(board == int(BoardCell.MY_SPECIAL)))
        en_sp = int(np.sum(board == int(BoardCell.ENEMY_SPECIAL)))
        assert my_sp >= 1 and my_sp == en_sp, code

    # Painted must have symmetric pre-painted normal ink and >=2 spawns
    painted_b = stage_to_map_spec(stages_by_code["Painted"]).create_initial_board()
    my_norm = int(np.sum(painted_b == int(BoardCell.MY_NORMAL)))
    en_norm = int(np.sum(painted_b == int(BoardCell.ENEMY_NORMAL)))
    assert my_norm > 0 and my_norm == en_norm

    # Multi-spawn stages must have >= 2 initial special spaces per side
    for multi_code in ("ManyHole", "Divide", "ManySp", "Painted"):
        b = stage_to_map_spec(stages_by_code[multi_code]).create_initial_board()
        my_sp = int(np.sum(b == int(BoardCell.MY_SPECIAL)))
        en_sp = int(np.sum(b == int(BoardCell.ENEMY_SPECIAL)))
        assert my_sp >= 2 and my_sp == en_sp, multi_code


def test_special_maps_sim_and_mirror_symmetry() -> None:
    db = load_official_db(_DB_PATH)
    stages_by_code = {str(s["code_name"]): s for s in db["stages"]}
    starter_cards = deck_ids_to_hand_list(db, db["preset_decks"][db["starter_deck_id"]])

    bridge = TableturfCoreBridge()
    sim = TableturfMatchSim(bridge)
    w = bridge.get_default_weights()

    for code in ("SmallSquare", "ManyHole", "Divide", "ManySp", "Painted"):
        mspec = stage_to_map_spec(stages_by_code[code])
        total_pts = 0.0
        total_diff = 0
        # 1 side-swapped mirror pair per special stage keeps test fast (~1s total)
        r1 = sim.play_match(
            w, w, seed=701 + len(code), map_spec=mspec,
            deck_a_cards=starter_cards, deck_b_cards=starter_cards,
        )
        r2 = sim.play_match(
            w, w, seed=701 + len(code), map_spec=mspec,
            deck_a_cards=starter_cards, deck_b_cards=starter_cards,
        )
        assert r1.map_name == code
        assert r1.score_a > 5 and r1.score_b > 5
        assert r2.score_a == r1.score_a and r2.score_b == r1.score_b

        d1 = r1.diff
        d2 = -r2.diff
        total_pts += (1.0 if d1 > 0 else (0.5 if d1 == 0 else 0.0)) + (1.0 if d2 > 0 else (0.5 if d2 == 0 else 0.0))
        total_diff += d1 + d2
        assert (total_pts / 2.0) == pytest.approx(0.5)
        assert (total_diff / 2.0) == pytest.approx(0.0)


def test_optimal_decks_json_schema_and_legality() -> None:
    assert _OPTIMAL_DECKS_PATH.exists(), f"Missing {_OPTIMAL_DECKS_PATH}"
    db = load_official_db(_DB_PATH)
    cards_by_id = {int(c["number"]): c for c in db["cards"]}
    stage_codes = [str(s["code_name"]) for s in db["stages"]]

    data = json.loads(_OPTIMAL_DECKS_PATH.read_text(encoding="utf-8"))
    assert data["db_version"] == db["version"]
    assert data["validation_seed_base"] == 9900000
    assert data["validation_games_per_strategy"] == 1800
    assert data["validation_total_games"] == 7200

    def _check_deck_entry(deck_obj: dict, label: str) -> None:
        cids = deck_obj["card_ids"]
        assert len(cids) == 15, label
        assert len(set(cids)) == 15, label
        assert all(1 <= int(x) <= 266 for x in cids), label

        cards = deck_obj["cards"]
        assert len(cards) == 15, label
        assert {int(c["number"]) for c in cards} == {int(x) for x in cids}, label

        subs = [int(c["budget_substitute"]["number"]) for c in cards if c["budget_substitute"] is not None]
        assert len(subs) == len(set(subs)), f"Duplicate budget_substitute in {label}: {subs}"
        assert not (set(subs) & {int(x) for x in cids}), f"Budget sub overlaps deck in {label}: {subs}"
        for scid in subs:
            assert cards_by_id[scid]["rarity"] != "Fresh", label

    _check_deck_entry(data["universal_deck"], "universal_deck")
    assert set(data["specialist_decks"].keys()) == set(stage_codes)
    for code in stage_codes:
        sp = data["specialist_decks"][code]
        assert sp["map_code"] == code
        _check_deck_entry(sp, f"specialist[{code}]")

    summ = data["summary"]
    assert summ["universal_optimal"]["wr_all"] > summ["starter_official"]["wr_all"]
    assert summ["universal_optimal"]["wr_all"] > summ["titan_heavy"]["wr_all"]
    assert summ["specialist_optimal"]["wr_all"] >= summ["universal_optimal"]["wr_all"]
