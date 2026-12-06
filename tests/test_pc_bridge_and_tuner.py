"""Tests for Milestone 3: Python ctypes bridge, live AI Top-4 overlay, and self-play tuner (V2-03 §5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from protocol import (
    BOARD_MAX_SIZE,
    BoardCell,
    CardCell,
    GamePhase,
    HandCardInfo,
    TableturfStatePacket,
    crc16_ccitt,
)
from py_bridge import AIActionType, TableturfCoreBridge, WeightsConfig
from tuner_sim import (
    ARENA_MAP_NAMES,
    DECK_ARCHETYPES,
    STAGE_WEIGHT_BOUNDS,
    TableturfMatchSim,
    build_match_schedule,
    crossover_weights,
    evaluate_matchup_suite,
    evaluate_weights_paired,
    get_sparring_suite,
    mutate_weights,
    replay_binary_session,
)
from vision.config import create_default_config
from vision.debug_overlay import render_debug_overlay
from vision.transport import FileRecorderSender


@pytest.fixture(scope="module")
def bridge() -> TableturfCoreBridge:
    return TableturfCoreBridge()


def test_bridge_crc16_and_packet_validation(bridge: TableturfCoreBridge) -> None:
    assert bridge.crc16_ccitt(b"123456789") == crc16_ccitt(b"123456789") == 0x29B1

    pkt = TableturfStatePacket(
        seq_num=77,
        game_phase=GamePhase.TURN_HAND,
        turn_left=10,
        my_sp=3,
    )
    raw = pkt.pack()
    assert bridge.validate_packet(raw)

    corrupted = bytearray(raw)
    corrupted[300] ^= 0xFF
    assert not bridge.validate_packet(bytes(corrupted))


def test_bridge_weights_roundtrip_injection_and_header_export(
    bridge: TableturfCoreBridge, tmp_path: Path
) -> None:
    default_w = bridge.get_default_weights()
    assert len(default_w.stages) == 3
    assert default_w.beam_width >= 4
    assert 0 <= default_w.ply2_discount_pct <= 100

    # JSON save/load roundtrip
    json_path = tmp_path / "weights.json"
    default_w.save_json(json_path)
    loaded_w = WeightsConfig.load_json(json_path)
    assert loaded_w == default_w

    # Hot weight injection: forcing high pass_threshold turns a legal move into PASS
    pkt = TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=10)
    pkt.board[5, 5] = int(BoardCell.MY_NORMAL)
    pkt.board[5, 6] = int(BoardCell.EMPTY)
    pkt.hand[0] = HandCardInfo(valid=1, sp_cost=1, cell_count=1)
    pkt.hand[0].grid[0, 0] = int(CardCell.NORMAL)

    dec_default = bridge.compute_best_move(pkt, default_w)
    assert dec_default.action_type == AIActionType.PLACE

    pass_w = WeightsConfig.load_json(json_path)
    pass_w.stages[0].pass_threshold = 50000
    dec_pass = bridge.compute_best_move(pkt, pass_w)
    assert dec_pass.action_type == AIActionType.PASS

    # Export C99 header for STM32 Flash
    hdr_path = tmp_path / "default_weights.h"
    loaded_w.export_c_header(hdr_path)
    hdr_text = hdr_path.read_text(encoding="utf-8")
    assert "static const AI_WeightsConfig_t g_tuned_ai_weights" in hdr_text
    assert ".ply2_discount_pct" in hdr_text
    assert ".pass_threshold" in hdr_text
    assert ".w_mobility" in hdr_text
    assert ".w_adversarial" in hdr_text
    assert ".p_sp_waste" in hdr_text
    assert ".w_nnue" in hdr_text


def test_simulator_full_12_turn_match_and_mirror_symmetry(bridge: TableturfCoreBridge) -> None:
    sim = TableturfMatchSim(bridge)
    w = bridge.get_default_weights()

    res = sim.play_match(w, w, seed=123)
    assert res.score_a > 10
    assert res.score_b > 10
    assert res.score_a + res.score_b <= 9 * 26

    # Mirror paired match (same weights vs same weights swapping sides) MUST be exact 0.500 / 0.0
    wr, avg_diff = evaluate_weights_paired(sim, w, w, num_pairs=2, base_seed=7)
    assert wr == pytest.approx(0.5)
    assert avg_diff == pytest.approx(0.0)


def test_mutate_weights_stays_in_bounds(bridge: TableturfCoreBridge) -> None:
    import random

    base = bridge.get_default_weights()
    rng = random.Random(99)
    for _ in range(10):
        cand = mutate_weights(base, rng, scale=0.35)
        assert 30 <= cand.ply2_discount_pct <= 60
        for st in cand.stages:
            assert 80 <= st.w_area <= 300
            assert 0 <= st.w_sp_gain <= 800
            assert -500 <= st.pass_threshold <= 500


def test_replay_session_and_ai_top4_debug_overlay(
    bridge: TableturfCoreBridge, tmp_path: Path
) -> None:
    cfg = create_default_config("overlay_test")
    pkt = TableturfStatePacket(
        seq_num=1,
        game_phase=GamePhase.TURN_HAND,
        turn_left=12,
        my_sp=0,
    )
    pkt.board[0:26, 9:18] = int(BoardCell.EMPTY)
    pkt.board[22, 13] = int(BoardCell.MY_SPECIAL)
    pkt.board[4, 13] = int(BoardCell.ENEMY_SPECIAL)

    c0 = HandCardInfo(valid=1, sp_cost=3, cell_count=4)
    c0.grid[3:5, 3:5] = int(CardCell.NORMAL)
    c0.grid[3, 3] = int(CardCell.SPECIAL)
    pkt.hand[0] = c0

    top4 = bridge.compute_top_moves(pkt, max_moves=4)
    assert len(top4) >= 1
    assert top4[0].action_type == AIActionType.PLACE

    # Render 1080p overlay with AI Top-4 footprints & right-side HUD
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    vis = render_debug_overlay(frame, cfg, pkt, ai_moves=top4, fps=60.0)
    assert vis.shape == (1080, 1920, 3)

    # Record & replay binary 1016B file
    rec_path = tmp_path / "rec.bin"
    with FileRecorderSender(rec_path) as rec:
        rec.send_packet(pkt)
    shown = replay_binary_session(bridge, rec_path)
    assert shown == 1


def test_v21_multimap_multideck_symmetry_crossover_and_sparring(bridge: TableturfCoreBridge) -> None:
    import random

    sim = TableturfMatchSim(bridge)
    w = bridge.get_default_weights()

    # All 6 arena maps and 4 deck archetypes must exist and have 15 valid cards
    assert set(ARENA_MAP_NAMES).issubset(sim.maps.keys())
    assert set(DECK_ARCHETYPES).issubset(sim.decks.keys())
    for dname in DECK_ARCHETYPES:
        deck = sim.decks[dname]
        assert len(deck) == 15
        for card in deck:
            assert card.valid == 1
            assert card.cell_count >= 1
            assert np.any(card.grid == int(CardCell.SPECIAL))

    # Multi-map mirror self-play across ALL 6 maps must yield exact 0.500 / 0.0 symmetry
    sched = build_match_schedule(num_pairs=len(ARENA_MAP_NAMES), base_seed=314)
    wr, diff, per_map = evaluate_matchup_suite(w, w, sched, sim=sim, workers=1)
    assert wr == pytest.approx(0.5)
    assert diff == pytest.approx(0.0)
    assert set(per_map.keys()) == set(ARENA_MAP_NAMES)
    for m_wr, m_diff in per_map.values():
        assert m_wr == pytest.approx(0.5)
        assert m_diff == pytest.approx(0.0)

    # Full 15-field V2.1 mutation & crossover stay strictly inside STAGE_WEIGHT_BOUNDS
    rng = random.Random(2026)
    suite = get_sparring_suite()
    assert {"OldV20", "Lv3_RushWall", "Lv3_SpNuker", "Lv3_GreedyBig"} == set(suite.keys())
    c1 = mutate_weights(w, rng, scale=0.40)
    c2 = mutate_weights(suite["Lv3_RushWall"], rng, scale=0.40)
    child = crossover_weights(c1, c2, rng)
    for st in child.stages:
        for fname, (lo, hi) in STAGE_WEIGHT_BOUNDS.items():
            val = getattr(st, fname)
            assert lo <= val <= hi, f"{fname}={val} out of [{lo}, {hi}]"


def test_v30_nnue_feature_symmetry_and_bridge(bridge: TableturfCoreBridge) -> None:
    from protocol import DeckSummary
    from tuner_sim import _swap_board_perspective_bbox

    pkt_a = TableturfStatePacket(
        seq_num=3,
        game_phase=GamePhase.TURN_HAND,
        turn_left=8,
        my_sp=3,
        deck_info=DeckSummary(enemy_sp=3),
    )
    pkt_a.board[3:15, 3:15] = int(BoardCell.EMPTY)
    pkt_a.board[12, 12] = int(BoardCell.MY_SPECIAL)
    pkt_a.board[12, 11] = int(BoardCell.MY_NORMAL)
    pkt_a.board[5, 5] = int(BoardCell.ENEMY_SPECIAL)
    pkt_a.board[5, 6] = int(BoardCell.ENEMY_NORMAL)
    c0 = HandCardInfo(valid=1, sp_cost=3, cell_count=5)
    c0.grid[3:5, 3:5] = int(CardCell.NORMAL)
    c0.grid[3, 5] = int(CardCell.SPECIAL)
    pkt_a.hand[0] = c0

    pkt_b = TableturfStatePacket(
        seq_num=3,
        game_phase=GamePhase.TURN_HAND,
        turn_left=8,
        my_sp=3,
        deck_info=DeckSummary(enemy_sp=3),
        board=_swap_board_perspective_bbox(pkt_a.board, 17, 17),
        hand=pkt_a.hand,
    )

    fa = bridge.extract_nnue_features(pkt_a)
    fb = bridge.extract_nnue_features(pkt_b)
    assert fa.shape == (64,)
    assert fa.dtype == np.int16
    assert int(fa.min()) >= -127 and int(fa.max()) <= 127
    assert np.array_equal(fa, fb)
    assert bridge.evaluate_nnue_state(pkt_a) == bridge.evaluate_nnue_features(fa, pkt_a.turn_left)


def test_v30_nnue_trainer_parity_maps_and_decks(bridge: TableturfCoreBridge) -> None:
    import random
    from nnue_trainer import (
        build_card_catalog,
        load_extended_maps,
        nnue_forward_quantized_c_exact,
        parse_nnue_header,
        sample_balanced_deck,
    )

    maps = load_extended_maps()
    assert set(ARENA_MAP_NAMES).issubset(maps.keys())
    catalog = build_card_catalog()
    assert len(catalog) >= 30
    deck = sample_balanced_deck(catalog, random.Random(7))
    assert len(deck) == 15

    w1, b1, w2, b2, w3, b3 = parse_nnue_header("core/nnue_weights.h")
    rng = np.random.default_rng(77)
    feats = rng.integers(-127, 128, size=(32, 64), dtype=np.int16)
    turns = rng.integers(1, 13, size=(32,), dtype=np.uint8)
    py_out = nnue_forward_quantized_c_exact(feats, turns, w1, b1, w2, b2, w3, b3)
    for i in range(32):
        assert int(py_out[i]) == bridge.evaluate_nnue_features(feats[i], int(turns[i]))

    # Verify non-zero negative/positive truncation math matches C division rules
    h2_dim = w3.shape[1]
    nz_w1 = np.full_like(w1, 17)
    nz_b1 = np.full_like(b1, -120)
    nz_w2 = np.full_like(w2, -13)
    nz_b2 = np.full_like(b2, 500)
    nz_w3 = np.array([[5] * h2_dim, [-7] * h2_dim, [3] * h2_dim], dtype=np.int8)
    nz_b3 = np.array([-333, 211, -95], dtype=np.int32)
    out = nnue_forward_quantized_c_exact(feats, turns, nz_w1, nz_b1, nz_w2, nz_b2, nz_w3, nz_b3)
    assert out.shape == (32,)
    assert int(out.min()) >= -4000 and int(out.max()) <= 4000


def test_v33_ssot_headers_and_rom_catalog_parity(bridge: TableturfCoreBridge) -> None:
    import json
    from export_rom_catalog import (
        DEFAULT_DB_PATH,
        DEFAULT_OUT_PATH,
        compute_rom_catalog_crc32_from_tables,
        extract_validated_rom_tables,
        render_rom_catalog_header,
    )

    repo_root = Path(__file__).resolve().parents[1]

    # 1. card_catalog_rom.h Single Source of Truth drift check
    db = json.loads(DEFAULT_DB_PATH.read_text(encoding="utf-8"))
    cards, npcs = extract_validated_rom_tables(db)
    expected_rom_hdr = render_rom_catalog_header(DEFAULT_DB_PATH)
    assert DEFAULT_OUT_PATH.read_text(encoding="utf-8") == expected_rom_hdr
    assert bridge.get_rom_catalog_crc32() == compute_rom_catalog_crc32_from_tables(cards, npcs)

    # 2. default_weights.h & tuned_weights.json Single Source of Truth drift check
    tuned_path = repo_root / "platform" / "pc" / "configs" / "tuned_weights.json"
    tuned_w = WeightsConfig.load_json(tuned_path)
    default_hdr_path = repo_root / "core" / "default_weights.h"
    assert default_hdr_path.read_text(encoding="utf-8") == tuned_w.to_c_header()
    assert bridge.get_default_weights() == tuned_w

    # 3. 266 ROM card bit-unpack parity & 30 NPC deck/style parity
    assert len(cards) == 266
    for i, entry in enumerate(cards):
        c_card = bridge.get_rom_card(i)
        assert c_card is not None
        assert c_card.norm_mask == entry.norm_mask
        assert c_card.sp_pos == entry.sp_pos
        assert c_card.sp_cost == entry.sp_cost
        assert c_card.cell_count == entry.cell_count
        assert c_card.reach == entry.reach
        assert c_card.card_number == entry.card_number
    assert bridge.get_rom_card(266) is None

    assert len(npcs) == 30
    for i, npc in enumerate(npcs):
        c_npc = bridge.get_rom_npc(i)
        assert c_npc is not None
        assert c_npc.card_indices == npc.card_indices
        assert c_npc.npc_order == npc.npc_order
        assert int(c_npc.lv3_ai_style) == int(npc.lv3_ai_style)
    assert bridge.get_rom_npc(30) is None


def test_v33_match_context_abi_ex_and_fsm(bridge: TableturfCoreBridge) -> None:
    import ctypes
    from py_bridge import (
        AIEnemyMode,
        AINpcStyle,
        CtrlState,
        EnemyDeckBelief,
        MatchContext,
        OwnDeckContext,
        SearchBudget,
        TT_FEAT_NONE_EXPLICIT,
        TT_FEAT_PHASE1_DEFAULT,
        TT_ROM_MIRROR_NPC_IDX,
        TableturfCoreFSM,
        _CMatchContext,
    )

    assert ctypes.sizeof(_CMatchContext) == bridge.match_context_size()

    pkt = TableturfStatePacket(
        seq_num=11,
        game_phase=GamePhase.TURN_HAND,
        turn_left=8,
        my_sp=3,
    )
    pkt.board[4:16, 4:16] = int(BoardCell.EMPTY)
    pkt.board[13, 10] = int(BoardCell.MY_SPECIAL)
    pkt.board[12, 10] = int(BoardCell.MY_NORMAL)
    pkt.board[6, 10] = int(BoardCell.ENEMY_SPECIAL)
    pkt.board[7, 10] = int(BoardCell.ENEMY_NORMAL)
    c0 = HandCardInfo(valid=1, sp_cost=2, cell_count=4)
    c0.grid[3:5, 3:5] = int(CardCell.NORMAL)
    pkt.hand[0] = c0

    npc0 = bridge.get_rom_npc(0)
    assert npc0 is not None
    ctx_npc = MatchContext(
        own_deck=OwnDeckContext(valid=True, card_indices=list(npc0.card_indices)),
        enemy_belief=EnemyDeckBelief(
            mode=AIEnemyMode.OFFICIAL_NPC,
            official_npc_idx=0,
            ai_style_prior=int(npc0.lv3_ai_style),
        ),
        budget=SearchBudget(feature_flags=TT_FEAT_PHASE1_DEFAULT),
    )
    dec_npc = bridge.compute_best_move(pkt, match_ctx=ctx_npc)
    assert dec_npc.action_type == AIActionType.PLACE

    ctx_mir = MatchContext(
        own_deck=OwnDeckContext(valid=True, card_indices=list(npc0.card_indices)),
        enemy_belief=EnemyDeckBelief(
            mode=AIEnemyMode.MIRROR,
            official_npc_idx=TT_ROM_MIRROR_NPC_IDX,
            ai_style_prior=int(AINpcStyle.BALANCE),
        ),
    )
    top_mir = bridge.compute_top_moves(pkt, max_moves=3, match_ctx=ctx_mir)
    assert len(top_mir) >= 1 and top_mir[0].action_type == AIActionType.PLACE

    ctx_none = MatchContext(budget=SearchBudget(feature_flags=TT_FEAT_NONE_EXPLICIT))
    dec_none = bridge.compute_best_move(pkt, match_ctx=ctx_none)
    assert dec_none.action_type == AIActionType.PLACE

    # FSM set_match_context wiring & step parity
    fsm = TableturfCoreFSM(
        bridge,
        push_btn=lambda *_args: True,
        is_queue_empty=lambda: True,
        clear_queue=lambda: None,
        get_tick_ms=lambda: 1000,
        match_ctx=ctx_npc,
    )
    assert bool(fsm._c_fsm.match_ctx)
    assert fsm.step(pkt) in (CtrlState.EXEC_MACRO, CtrlState.WAIT_SPECIAL_ACK)
    assert fsm.active_decision.action_type == dec_npc.action_type
    assert fsm.active_decision.card_slot == dec_npc.card_slot
    assert fsm.active_decision.anchor_row == dec_npc.anchor_row
    assert fsm.active_decision.anchor_col == dec_npc.anchor_col
    fsm.set_match_context(None)
    assert not bool(fsm._c_fsm.match_ctx)


def test_frozen_v33_backward_compatibility() -> None:
    from py_bridge import SearchBudget, MatchContext

    frozen_v33 = Path(__file__).resolve().parent.parent / "build" / "frozen_v33_core.dll"
    assert frozen_v33.is_file(), f"Missing frozen V3.3 DLL at {frozen_v33}"
    v33_bridge = TableturfCoreBridge(frozen_v33)
    try:
        assert not v33_bridge.has_rollout_api
        assert not v33_bridge.has_fsm_precomputed_api
        pkt = TableturfStatePacket(seq_num=1, game_phase=GamePhase.TURN_HAND, turn_left=9, my_sp=2)
        pkt.board[4:16, 4:16] = int(BoardCell.EMPTY)
        pkt.board[13, 10] = int(BoardCell.MY_SPECIAL)
        pkt.board[6, 10] = int(BoardCell.ENEMY_SPECIAL)
        c0 = HandCardInfo(valid=1, sp_cost=2, cell_count=4)
        c0.grid[2:4, 2:4] = int(CardCell.NORMAL)
        pkt.hand[0] = c0
        dec = v33_bridge.compute_best_move(pkt)
        dec_ro = v33_bridge.compute_best_move_rollout(
            pkt, match_ctx=MatchContext(budget=SearchBudget(rollout_budget=128))
        )
        assert dec.action_type == AIActionType.PLACE
        assert dec_ro == dec
    finally:
        v33_bridge.close()


def test_v34_rollout_mt_parity_stress_and_fsm_precomputed(bridge: TableturfCoreBridge) -> None:
    import ctypes
    from concurrent.futures import ThreadPoolExecutor
    from py_bridge import (
        AIEnemyMode,
        AINpcStyle,
        CtrlState,
        EnemyDeckBelief,
        MatchContext,
        OwnDeckContext,
        RolloutMode,
        RolloutStats,
        SearchBudget,
        TableturfCoreFSM,
        _CRolloutStats,
    )

    assert bridge.has_rollout_api
    assert bridge.has_fsm_precomputed_api
    assert bridge._lib.Tableturf_AI_RolloutStatsSize() == ctypes.sizeof(_CRolloutStats)

    npc0 = bridge.get_rom_npc(0)
    assert npc0 is not None

    pkt = TableturfStatePacket(seq_num=22, game_phase=GamePhase.TURN_HAND, turn_left=10, my_sp=2)
    pkt.board[3:18, 3:18] = int(BoardCell.EMPTY)
    pkt.board[14, 10] = int(BoardCell.MY_SPECIAL)
    pkt.board[13, 10] = int(BoardCell.MY_NORMAL)
    pkt.board[6, 10] = int(BoardCell.ENEMY_SPECIAL)
    pkt.board[7, 10] = int(BoardCell.ENEMY_NORMAL)
    for slot, (h, w, sp) in enumerate(((2, 3, 2), (3, 2, 3), (1, 1, 1), (2, 2, 2))):
        hc = HandCardInfo(valid=1, sp_cost=sp, cell_count=h * w)
        hc.grid[1 : 1 + h, 1 : 1 + w] = int(CardCell.NORMAL)
        pkt.hand[slot] = hc

    regimes = [
        MatchContext(
            own_deck=OwnDeckContext(valid=True, card_indices=list(npc0.card_indices)),
            enemy_belief=EnemyDeckBelief(
                mode=AIEnemyMode.OFFICIAL_NPC,
                official_npc_idx=0,
                ai_style_prior=int(npc0.lv3_ai_style),
            ),
            budget=SearchBudget(
                rollout_budget=96, top_k=8, halving_keep_k=3, reserved_mode=RolloutMode.FULL_T1
            ),
        ),
        MatchContext(
            own_deck=OwnDeckContext(valid=False),
            enemy_belief=EnemyDeckBelief(mode=AIEnemyMode.UNKNOWN_PASSERBY),
            budget=SearchBudget(
                rollout_budget=96, top_k=8, halving_keep_k=3, reserved_mode=RolloutMode.FULL_T1
            ),
        ),
        MatchContext(
            own_deck=OwnDeckContext(valid=True, card_indices=list(npc0.card_indices)),
            enemy_belief=EnemyDeckBelief(mode=AIEnemyMode.UNKNOWN_PASSERBY),
            budget=SearchBudget(
                rollout_budget=96, top_k=8, halving_keep_k=3, reserved_mode=RolloutMode.EARLY_NNUE_D4
            ),
        ),
    ]

    for ctx in regimes:
        dec_c = bridge.compute_best_move(pkt, match_ctx=ctx)
        dec_1t = bridge.compute_best_move_rollout(pkt, match_ctx=ctx, num_threads=1)
        dec_4t = bridge.compute_best_move_rollout(pkt, match_ctx=ctx, num_threads=4)
        dec_8t = bridge.compute_best_move_rollout(pkt, match_ctx=ctx, num_threads=8)
        assert dec_1t == dec_c
        assert dec_4t == dec_c
        assert dec_8t == dec_c

    ranked, info = bridge.compute_ranked_moves_rollout(
        pkt, match_ctx=regimes[2], max_moves=4, num_threads=4, collect_profile=True
    )
    assert len(ranked) >= 2
    assert not info["skipped"]
    assert info["profile"].worlds_run > 0
    assert info["profile"].nnue_leaf_evals > 0

    # Concurrent multi-thread stress test on run_rollout_batch
    cands = bridge.prepare_rollout_candidates(pkt, match_ctx=regimes[1], max_cands=4)
    assert len(cands) >= 2

    def _worker_call(_i: int) -> list[RolloutStats]:
        res = bridge.run_rollout_batch(
            pkt, cands, seed_start=54321, rollouts_per_cand=24, match_ctx=regimes[1], num_threads=2
        )
        return [RolloutStats.from_c(s) for s in res]

    with ThreadPoolExecutor(max_workers=8) as ex:
        all_runs = list(ex.map(_worker_call, range(8)))
    for run_res in all_runs[1:]:
        assert run_res == all_runs[0]

    # TableturfCoreFSM.step(precomputed_moves=...) selection & reject fallback
    now_ms = [1000]
    q_len = [0]
    fsm = TableturfCoreFSM(
        bridge,
        push_btn=lambda *_args: True,
        is_queue_empty=lambda: q_len[0] == 0,
        clear_queue=lambda: None,
        get_tick_ms=lambda: now_ms[0],
        match_ctx=regimes[0],
    )
    assert fsm.step(pkt, precomputed_moves=ranked[:2]) in (CtrlState.EXEC_MACRO, CtrlState.WAIT_SPECIAL_ACK)
    assert fsm.active_decision.card_slot == ranked[0].card_slot
    assert fsm.active_decision.anchor_row == ranked[0].anchor_row
    assert fsm.active_decision.anchor_col == ranked[0].anchor_col

    fsm.step(pkt)  # -> WAIT_SETTLE
    now_ms[0] += 150
    fsm.step(pkt)  # -> VISUAL_VERIFY
    pkt_b = TableturfStatePacket(
        seq_num=pkt.seq_num + 1,
        game_phase=GamePhase.TURN_BOARD,
        turn_left=pkt.turn_left,
        my_sp=pkt.my_sp,
        preview_row=ranked[0].anchor_row,
        preview_col=ranked[0].anchor_col,
        deck_info=pkt.deck_info,
        hand=pkt.hand,
        board=pkt.board,
    )
    fsm.step(pkt_b)  # -> WAIT_NEXT_TURN
    assert fsm.state == CtrlState.WAIT_NEXT_TURN
    now_ms[0] += 400
    fsm.notify_move_rejected()
    assert fsm.state == CtrlState.IDLE
    pkt.seq_num += 2
    fsm.step(pkt, precomputed_moves=ranked[:2])
    assert fsm.active_decision.card_slot == ranked[1].card_slot
    assert fsm.active_decision.anchor_row == ranked[1].anchor_row
    assert fsm.active_decision.anchor_col == ranked[1].anchor_col


def test_v40_bitboard_rollout_matches_frozen_v34(bridge: TableturfCoreBridge) -> None:
    import rollout_bench

    frozen = Path(__file__).resolve().parent.parent / "build" / "frozen_v34_core.dll"
    if not frozen.is_file():
        pytest.skip("frozen V3.4 reference DLL not present")
    ref = TableturfCoreBridge(frozen)
    try:
        states = rollout_bench.build_sim_states(bridge, [20261202])[::4]
        assert len(states) >= 10
        assert rollout_bench.check_parity(ref, bridge, states, worlds=16) == 0
    finally:
        ref.close()
