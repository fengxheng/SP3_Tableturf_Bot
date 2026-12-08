"""Unit and end-to-end tests for out-of-battle MenuDetector and SessionAutomator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PC_DIR = _ROOT / "platform" / "pc"
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from hid_serial import Btn, Hat
from protocol import GamePhase, TableturfStatePacket
from vision.config import create_default_config
from vision.debug_overlay import render_debug_overlay
from vision.menu_detector import (
    MatchOutcome,
    MenuDetectionResult,
    MenuDetector,
    MenuScreen,
    NpcTemplateLibrary,
    extract_list_panel_signature,
    panel_header_top_diff,
    panel_signature_diff,
)
from vision.session_automator import (
    CountMode,
    LockedLevelPolicy,
    NpcMode,
    NpcTarget,
    PostBattleAction,
    SessionAutomator,
    SessionConfig,
    parse_levels,
    parse_npc_spec,
)
from vision_extractor import build_session_config, should_session_own_tick


# ---------------------------------------------------------------------------
# Synthetic 1080p Frame Builders (for deterministic offline CI testing)
# ---------------------------------------------------------------------------

def _hsv_bgr(h: int, s: int, v: int) -> Tuple[int, int, int]:
    px = np.array([[[h, s, v]]], dtype=np.uint8)
    bgr = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_dojo_rank_bar(frame: np.ndarray) -> None:
    cv2.rectangle(frame, (1335, 30), (1900, 92), (18, 18, 20), -1)
    # Magenta '占地斗士等级' glyph block
    mag = _hsv_bgr(150, 190, 210)
    cv2.rectangle(frame, (1355, 42), (1475, 80), mag, -1)


def _draw_bottom_left_b(frame: np.ndarray) -> None:
    cv2.rectangle(frame, (45, 978), (245, 1044), (92, 92, 92), -1)
    cv2.circle(frame, (92, 1011), 16, (240, 240, 240), -1)


def _draw_bottom_right_a(frame: np.ndarray) -> None:
    cv2.circle(frame, (1840, 1015), 25, (68, 68, 68), -1)
    cv2.rectangle(frame, (1833, 1005), (1847, 1025), (245, 245, 245), -1)


def _make_npc_level_frame(
    cur_lv: int = 3,
    max_unlocked: int = 3,
    focus: str = "level_bar",
) -> np.ndarray:
    frame = np.full((1080, 1920, 3), (60, 40, 70), dtype=np.uint8)
    _draw_dojo_rank_bar(frame)
    _draw_bottom_left_b(frame)

    # Left dark info card + unlocked/locked level rows
    cv2.rectangle(frame, (175, 385), (565, 820), (22, 22, 24), -1)
    row_ys = ((520, 575), (595, 650), (670, 725))
    for lv_i, (y0, y1) in enumerate(row_ys, start=1):
        col = (195, 195, 195) if lv_i <= max_unlocked else (62, 62, 62)
        cv2.rectangle(frame, (220, y0 + 12), (315, y1 - 12), col, -1)

    # Right dark control card + purple level bar
    cv2.rectangle(frame, (1265, 410), (1755, 725), (20, 20, 22), -1)
    purp_bar = _hsv_bgr(140, 180, 190)
    cv2.rectangle(frame, (1345, 462), (1665, 518), purp_bar, -1)

    # Red arrows '<' and '>' according to (cur_lv, max_unlocked)
    red_bgr = _hsv_bgr(2, 210, 220)
    if cur_lv > 1:
        cv2.rectangle(frame, (1290, 468), (1324, 510), red_bgr, -1)
    if cur_lv < max_unlocked:
        cv2.rectangle(frame, (1680, 464), (1718, 508), red_bgr, -1)

    # Start button ('开始对战!'): neon lime when focused, glossy purple otherwise
    btn_col = _hsv_bgr(36, 215, 240) if focus == "start_btn" else _hsv_bgr(136, 205, 180)
    cv2.rectangle(frame, (1405, 632), (1620, 712), btn_col, -1)
    return frame


def _make_npc_list_frame(
    seed: int = 1, max_unlocked: int = 1, fading: bool = False
) -> np.ndarray:
    frame = np.full((1080, 1920, 3), (80, 190, 220), dtype=np.uint8)
    _draw_dojo_rank_bar(frame)
    _draw_bottom_left_b(frame)
    # Bottom-right '(-) 确认规则' gray bar
    cv2.rectangle(frame, (1640, 978), (1870, 1044), (92, 92, 92), -1)

    if not fading:
        # Opaque center black list card + right info card
        cv2.rectangle(frame, (760, 225), (1305, 840), (20, 20, 22), -1)
        cv2.rectangle(frame, (1340, 305), (1755, 735), (22, 22, 24), -1)
        # Distinct pattern on right info card per NPC seed so panel_signature_diff triggers
        rng = np.random.default_rng(seed * 97 + 13)
        block = rng.integers(35, 220, size=(80, 120, 3), dtype=np.uint8)
        frame[630:710, 1380:1500] = block
        # Level brightness rows on right card
        for lv_i, (y0, y1) in enumerate(((442, 495), (508, 560), (572, 625)), start=1):
            col = (195, 195, 195) if lv_i <= max_unlocked else (60, 60, 60)
            cv2.rectangle(frame, (1375, y0 + 12), (1470, y1 - 12), col, -1)
    return frame


def _make_npc_dialog_frame(name_hsv: Tuple[int, int, int] = (30, 200, 235)) -> np.ndarray:
    frame = np.full((1080, 1920, 3), (70, 45, 75), dtype=np.uint8)
    _draw_dojo_rank_bar(frame)
    # NO bottom-left B button!
    # Right dark translucent speech bubble + themed-color speaker name
    cv2.rectangle(frame, (1180, 320), (1855, 785), (25, 22, 32), -1)
    name_bgr = _hsv_bgr(*name_hsv)
    cv2.rectangle(frame, (1220, 342), (1380, 378), name_bgr, -1)
    return frame


def _make_staff_dialog_frame() -> np.ndarray:
    """Synthetic centered Dojo Staff ('员工') speech bubble (unmet/locked NPC notice)."""
    frame = np.full((1080, 1920, 3), (70, 45, 75), dtype=np.uint8)
    _draw_dojo_rank_bar(frame)
    # NO bottom-left B button!
    # Centered dark translucent speech bubble + lavender/blue speaker name '员工'
    cv2.rectangle(frame, (730, 310), (1425, 780), (24, 24, 28), -1)
    lav_bgr = _hsv_bgr(116, 120, 220)
    cv2.rectangle(frame, (770, 330), (885, 378), lav_bgr, -1)
    return frame


def _make_continue_dialog_frame(focus: str = "continue") -> np.ndarray:
    frame = np.full((1080, 1920, 3), (35, 20, 45), dtype=np.uint8)
    # Centered neutral gray modal card (x=480..1440, y=270..760)
    cv2.rectangle(frame, (480, 270), (1440, 760), (96, 96, 96), -1)
    lime = _hsv_bgr(36, 215, 240)
    purp = _hsv_bgr(136, 210, 185)
    if focus == "continue":
        cv2.rectangle(frame, (695, 745), (895, 855), purp, -1)
        cv2.rectangle(frame, (1015, 725), (1265, 855), lime, -1)
    else:
        cv2.rectangle(frame, (695, 745), (895, 855), lime, -1)
        cv2.rectangle(frame, (1015, 725), (1265, 855), purp, -1)
    return frame


def _make_deck_select_frame(deck_page: int = 0, deck_slot: int = 0) -> np.ndarray:
    frame = np.full((1080, 1920, 3), (65, 25, 45), dtype=np.uint8)
    # Top violet translucent panel
    violet = _hsv_bgr(130, 130, 175)
    cv2.rectangle(frame, (330, 65), (1860, 1015), violet, -1)
    # Bottom-left yellow checkmark above minimap
    yel = _hsv_bgr(32, 220, 240)
    cv2.rectangle(frame, (55, 742), (112, 788), yel, -1)
    # Page indicator dots at (754, 985) and (782, 985)
    bright = (210, 140, 150)
    dim = (115, 45, 55)
    cv2.circle(frame, (754, 985), 9, bright if deck_page == 0 else dim, -1)
    cv2.circle(frame, (782, 985), 9, bright if deck_page == 1 else dim, -1)
    # Neon-lime squid cursor at slot (col 0..1, row 0..7)
    col = deck_slot // 8
    row = deck_slot % 8
    sq_x = 406 if col == 0 else 752
    sq_y = int(round(307 + row * 95.0))
    lime = _hsv_bgr(36, 220, 240)
    cv2.circle(frame, (sq_x, sq_y), 22, lime, -1)
    return frame


def _make_result_score_frame(
    outcome: MatchOutcome = MatchOutcome.WIN, ready: bool = True
) -> np.ndarray:
    frame = np.full((1080, 1920, 3), (75, 28, 45), dtype=np.uint8)
    purp = _hsv_bgr(132, 210, 220)
    lime = _hsv_bgr(38, 200, 235)

    if not ready:
        # Mid-tally animation: top and bottom partial bars with black middle
        cv2.rectangle(frame, (905, 135), (965, 360), purp, -1)
        cv2.rectangle(frame, (905, 360), (965, 710), (15, 15, 15), -1)
        cv2.rectangle(frame, (905, 710), (965, 945), lime, -1)
        return frame

    if outcome == MatchOutcome.WIN:
        split_y = 500  # enemy 365px < my 445px
        cv2.rectangle(frame, (95, 600), (295, 675), lime, -1)   # bottom-left WIN!
        cv2.rectangle(frame, (10, 760), (95, 975), lime, -1)    # bottom-left splash
    elif outcome == MatchOutcome.LOSE:
        split_y = 580  # enemy 445px > my 365px
    else:
        split_y = 540  # exact tie: 405px vs 405px

    cv2.rectangle(frame, (905, 135), (965, split_y), purp, -1)
    cv2.rectangle(frame, (905, split_y), (965, 945), lime, -1)
    _draw_bottom_right_a(frame)
    return frame


def _make_post_battle_prompt_frame() -> np.ndarray:
    frame = np.full((1080, 1920, 3), (50, 25, 55), dtype=np.uint8)
    _draw_bottom_right_a(frame)
    return frame


def _make_post_battle_reward_modal_frame() -> np.ndarray:
    """Synthetic Rank-Up / New-Stage dark reward modal with card-corner '(A) OK' badge."""
    frame = np.full((1080, 1920, 3), (45, 18, 42), dtype=np.uint8)
    # Centered dark torn modal card
    cv2.rectangle(frame, (380, 175), (1540, 880), (28, 28, 28), -1)
    # Gray '(A) OK' badge at bottom-right corner of the card
    cv2.rectangle(frame, (1340, 828), (1538, 898), (95, 95, 95), -1)
    cv2.circle(frame, (1388, 862), 23, (48, 48, 48), -1)
    cv2.rectangle(frame, (1380, 850), (1396, 874), (242, 242, 242), -1)
    cv2.rectangle(frame, (1430, 850), (1462, 874), (242, 242, 242), -1)
    return frame


# ---------------------------------------------------------------------------
# 1. MenuDetector & NpcTemplateLibrary Tests
# ---------------------------------------------------------------------------

def test_menu_detector_all_screens_debounce_and_battle_isolation() -> None:
    md = MenuDetector(debounce_frames=3)

    # All 6 (max_unlocked, cur_lv) combinations + level_bar/start_btn focus
    for max_lv, cur_lv, focus in (
        (1, 1, "level_bar"),
        (2, 1, "level_bar"),
        (2, 2, "start_btn"),
        (3, 1, "level_bar"),
        (3, 2, "level_bar"),
        (3, 3, "start_btn"),
    ):
        r = md.detect_once(_make_npc_level_frame(cur_lv=cur_lv, max_unlocked=max_lv, focus=focus))
        assert r.screen == MenuScreen.NPC_LEVEL_SELECT
        assert r.npc_level == cur_lv
        assert r.max_unlocked_level == max_lv
        assert r.level_focus == focus

    # NPC_LIST settled vs fading rejection + panel signature change
    f_list1 = _make_npc_list_frame(seed=1, max_unlocked=3, fading=False)
    f_list2 = _make_npc_list_frame(seed=2, max_unlocked=1, fading=False)
    f_fade = _make_npc_list_frame(seed=1, max_unlocked=3, fading=True)
    r1 = md.detect_once(f_list1)
    r2 = md.detect_once(f_list2)
    rf = md.detect_once(f_fade)
    assert r1.screen == MenuScreen.NPC_LIST and r1.list_max_unlocked_level == 3
    assert r2.screen == MenuScreen.NPC_LIST and r2.list_max_unlocked_level == 1
    assert rf.screen == MenuScreen.NONE
    assert panel_signature_diff(r1.list_panel_sig, r2.list_panel_sig) > 2.5
    assert panel_signature_diff(r1.list_panel_sig, r1.list_panel_sig) == 0.0

    # NPC_DIALOG: right-side NPC dialog across ALL speaker name hues (yellow, magenta '丹尼',
    # cyan, green, white) + centered '员工' staff notice + Dojo-lobby '(A) OK' reward modal
    for name_hsv in (
        (30, 200, 235),   # yellow (豆豆武器子)
        (148, 210, 235),  # magenta (丹尼)
        (95, 180, 230),   # cyan
        (65, 180, 225),   # green
        (0, 0, 240),      # white
    ):
        assert md.detect_once(_make_npc_dialog_frame(name_hsv)).screen == MenuScreen.NPC_DIALOG
    assert md.detect_once(_make_staff_dialog_frame()).screen == MenuScreen.NPC_DIALOG

    dojo_modal = _make_post_battle_reward_modal_frame()
    _draw_dojo_rank_bar(dojo_modal)
    assert md.detect_once(dojo_modal).screen == MenuScreen.POST_BATTLE_PROMPT

    # CONTINUE_DIALOG (both 'continue' and 'cancel' focus)
    rc = md.detect_once(_make_continue_dialog_frame("continue"))
    rx = md.detect_once(_make_continue_dialog_frame("cancel"))
    assert rc.screen == MenuScreen.CONTINUE_DIALOG and rc.continue_focus == "continue"
    assert rx.screen == MenuScreen.CONTINUE_DIALOG and rx.continue_focus == "cancel"

    # DECK_SELECT (page 0 & 1, slots across both columns)
    rd0 = md.detect_once(_make_deck_select_frame(deck_page=0, deck_slot=0))
    rd1 = md.detect_once(_make_deck_select_frame(deck_page=1, deck_slot=11))
    assert rd0.screen == MenuScreen.DECK_SELECT and rd0.deck_page == 0 and rd0.deck_slot == 0
    assert rd1.screen == MenuScreen.DECK_SELECT and rd1.deck_page == 1 and rd1.deck_slot == 11

    # RESULT_SCORE: tally (not ready), WIN, LOSE, DRAW
    rt = md.detect_once(_make_result_score_frame(MatchOutcome.WIN, ready=False), GamePhase.RESULT_SKIP)
    rw = md.detect_once(_make_result_score_frame(MatchOutcome.WIN, ready=True), GamePhase.RESULT_SKIP)
    rl = md.detect_once(_make_result_score_frame(MatchOutcome.LOSE, ready=True), GamePhase.RESULT_SKIP)
    rdraw = md.detect_once(_make_result_score_frame(MatchOutcome.DRAW, ready=True), GamePhase.RESULT_SKIP)
    assert rt.screen == MenuScreen.RESULT_SCORE and not rt.result_ready
    assert rw.screen == MenuScreen.RESULT_SCORE and rw.result_ready and rw.match_outcome == MatchOutcome.WIN
    assert rl.screen == MenuScreen.RESULT_SCORE and rl.result_ready and rl.match_outcome == MatchOutcome.LOSE
    assert rdraw.screen == MenuScreen.RESULT_SCORE and rdraw.result_ready and rdraw.match_outcome == MatchOutcome.DRAW

    # POST_BATTLE_PROMPT (both screen-corner (A) and reward-modal '(A) OK' badge)
    rp = md.detect_once(_make_post_battle_prompt_frame())
    assert rp.screen == MenuScreen.POST_BATTLE_PROMPT and rp.result_ready
    rm = md.detect_once(_make_post_battle_reward_modal_frame())
    assert rm.screen == MenuScreen.POST_BATTLE_PROMPT and rm.result_ready
    assert md.detect_once(_make_post_battle_reward_modal_frame(), GamePhase.IDLE_OR_LOADING, turn_left=6).screen == MenuScreen.NONE

    # Live-hardware regression: mid-battle Thunder Point board painted blue+yellow across x=915..955
    # MUST NOT false-trigger RESULT_SCORE (even during turn-resolution IDLE_OR_LOADING with turn_left=0)
    fake_board = np.full((1080, 1920, 3), (65, 25, 45), dtype=np.uint8)
    purp = _hsv_bgr(132, 210, 220)
    lime = _hsv_bgr(38, 200, 235)
    # Interleaved checkerboard tiles with 4px black gridlines (just like a painted Thunder Point board!)
    for row_i in range(20):
        y0 = 140 + row_i * 40
        col = purp if (row_i % 3 != 0) else lime
        cv2.rectangle(fake_board, (860, y0 + 2), (1020, y0 + 36), col, -1)
        cv2.rectangle(fake_board, (860, y0 + 36), (1020, y0 + 40), (10, 10, 10), -1)
    assert md.detect_once(fake_board, GamePhase.IDLE_OR_LOADING, turn_left=0).screen == MenuScreen.NONE
    # Even a perfect synthetic result bar MUST be rejected while turn_left > 0
    assert md.detect_once(_make_result_score_frame(MatchOutcome.WIN, ready=True), GamePhase.IDLE_OR_LOADING, turn_left=4).screen == MenuScreen.NONE

    # Battle isolation: active battle phases must never trigger non-Dojo menu screens
    assert md.detect_once(_make_continue_dialog_frame("continue"), GamePhase.MULLIGAN).screen == MenuScreen.NONE
    assert md.detect_once(_make_post_battle_prompt_frame(), GamePhase.TURN_HAND).screen == MenuScreen.NONE
    assert md.detect_once(_make_deck_select_frame(), GamePhase.TURN_BOARD).screen == MenuScreen.NONE

    # 3-frame debounce test
    md.reset()
    f_cont = _make_continue_dialog_frame("continue")
    assert md.update(f_cont).screen == MenuScreen.NONE
    assert md.update(f_cont).screen == MenuScreen.NONE
    r_st = md.update(f_cont)
    assert r_st.screen == MenuScreen.CONTINUE_DIALOG and r_st.stable_frames == 3


def test_menu_detector_real_snapshots_and_npc_template_library(tmp_path: Path) -> None:
    tmpl_path = _PC_DIR / "configs" / "npc_templates.json"
    lib = NpcTemplateLibrary.load(tmpl_path)
    assert len(lib.entries) >= 17
    assert lib.resolve_query_name("独当一面水母") == "独当一面水母"
    assert lib.resolve_query_name("豆豆") == "豆豆武器子"
    assert lib.resolve_query_name("不存在的NPC") is None

    # Save/load roundtrip preserves masks verbatim
    saved = lib.save(tmp_path / "npc_rt.json")
    lib_rt = NpcTemplateLibrary.load(saved)
    assert len(lib_rt.entries) == len(lib.entries)
    assert np.array_equal(lib_rt.entries[2].mask, lib.entries[2].mask)

    # Real 1080p snapshots in debug_output (if present in workspace)
    md = MenuDetector(debounce_frames=1, npc_library=lib)
    dbg = _ROOT / "debug_output"
    snap_cont = dbg / "snap_20261120_001612_raw.png"
    snap_deck = dbg / "snap_20261120_001623_raw.png"
    snap_win = dbg / "snap_20261120_000910_raw.png"
    snap_tally = dbg / "snap_20261120_000907_raw.png"
    snap_mull = dbg / "snap_20261120_001634_raw.png"
    if snap_cont.is_file():
        r = md.detect_once(cv2.imread(str(snap_cont)))
        assert r.screen == MenuScreen.CONTINUE_DIALOG and r.continue_focus == "continue"
    if snap_deck.is_file():
        r = md.detect_once(cv2.imread(str(snap_deck)))
        assert r.screen == MenuScreen.DECK_SELECT and r.deck_page == 0 and r.deck_slot == 0
    if snap_win.is_file():
        r = md.detect_once(cv2.imread(str(snap_win)), GamePhase.RESULT_SKIP)
        assert r.screen == MenuScreen.RESULT_SCORE and r.result_ready and r.match_outcome == MatchOutcome.WIN
    if snap_tally.is_file():
        r = md.detect_once(cv2.imread(str(snap_tally)), GamePhase.RESULT_SKIP)
        assert r.screen == MenuScreen.RESULT_SCORE and not r.result_ready
    if snap_mull.is_file():
        r = md.detect_once(cv2.imread(str(snap_mull)), GamePhase.MULLIGAN)
        assert r.screen == MenuScreen.NONE
    for snap_dlg_name in ("snap_20261123_174030_raw.png", "snap_20261123_174052_raw.png"):
        snap_dlg = dbg / snap_dlg_name
        if snap_dlg.is_file():
            r = md.detect_once(cv2.imread(str(snap_dlg)))
            assert r.screen == MenuScreen.NPC_DIALOG


def test_parse_helpers_and_build_session_config() -> None:
    assert parse_levels("") == [0]
    assert parse_levels("3") == [3]
    assert parse_levels("1,2,3") == [1, 2, 3]
    assert parse_levels("1-3") == [1, 2, 3]
    assert parse_levels("3-1") == [3, 2, 1]
    with pytest.raises(ValueError):
        parse_levels("4")

    lib = NpcTemplateLibrary.load(_PC_DIR / "configs" / "npc_templates.json")
    t1 = parse_npc_spec("1,3-5,独当一面水母", lib)
    assert [t.index for t in t1[:4]] == [1, 3, 4, 5]
    assert t1[4].name == "独当一面水母"

    t_all = parse_npc_spec("模仿水母,竹英雄,阿母,豆豆", lib)
    assert [t.name for t in t_all] == ["模仿水母", "竹荚雄", "员工", "豆豆武器子"]

    t_30 = parse_npc_spec("1-9,11,15,21-24", lib)
    assert len(t_30) == 15
    assert [(t.index, t.name) for t in t_30[-5:]] == [
        (15, "员工"),
        (21, "小葵"),
        (22, "越前"),
        (23, "竹荚雄"),
        (24, "丹尼"),
    ]

    sa_match = SessionAutomator(
        SessionConfig(),
        push_btn=lambda *_: True,
        is_queue_empty=lambda: True,
        clear_queue=lambda: None,
    )
    assert sa_match._matches_target_name("竹荚雄", "竹英雄") is True
    assert sa_match._matches_target_name("员工", "阿母") is True
    assert sa_match._matches_target_name("豆豆武器子", "武器子") is False

    # Auto mode inference
    ns_rematch = argparse.Namespace(
        npc_mode="", max_battles=5, battles_per_stage=0, count_mode="battles",
        npc="", npc_list="", levels="", locked_level="climb", loop_npcs=False,
        deck=0, hold_ms=48, release_ms=56,
    )
    cfg_r = build_session_config(ns_rematch, lib)
    assert cfg_r.npc_mode == NpcMode.REMATCH and cfg_r.max_battles == 5

    ns_fixed = argparse.Namespace(**{**vars(ns_rematch), "npc": "3", "levels": "1,2,3"})
    cfg_f = build_session_config(ns_fixed, lib)
    assert cfg_f.npc_mode == NpcMode.FIXED
    assert len(cfg_f.npc_targets) == 1 and cfg_f.npc_targets[0].index == 3
    assert cfg_f.levels == [1, 2, 3]

    ns_auto_start = argparse.Namespace(**{**vars(ns_rematch), "npc_mode": "auto-switch", "npc": "3"})
    cfg_as = build_session_config(ns_auto_start, lib)
    assert cfg_as.npc_mode == NpcMode.AUTO_SWITCH
    assert cfg_as.start_npc == NpcTarget(index=3, name="独当一面水母") and cfg_as.npc_targets == []

    # Live-hardware regression: transient IDLE_OR_LOADING during active battle FSM
    # (e.g. card-lift animation between TURN_HAND -> TURN_BOARD) MUST NOT hand off to SessionAutomator!
    assert should_session_own_tick(GamePhase.IDLE_OR_LOADING, MenuScreen.NONE, fsm_is_idle=False, post_battle_pending=False) is False
    assert should_session_own_tick(GamePhase.IDLE_OR_LOADING, MenuScreen.NONE, fsm_is_idle=True, post_battle_pending=False) is False
    assert should_session_own_tick(GamePhase.IDLE_OR_LOADING, MenuScreen.NONE, fsm_is_idle=True, post_battle_pending=True) is True
    assert should_session_own_tick(GamePhase.IDLE_OR_LOADING, MenuScreen.CONTINUE_DIALOG, fsm_is_idle=False, post_battle_pending=False) is True
    assert should_session_own_tick(GamePhase.RESULT_SKIP, MenuScreen.NONE, fsm_is_idle=False, post_battle_pending=False) is True
    assert should_session_own_tick(GamePhase.TURN_HAND, MenuScreen.NONE, fsm_is_idle=True, post_battle_pending=True) is False
    # Dojo lobby screens (top-right rank bar) ALWAYS grant session ownership even if PhaseDetector mimics TURN_HAND
    assert should_session_own_tick(GamePhase.TURN_HAND, MenuScreen.NPC_LIST, fsm_is_idle=True, post_battle_pending=False) is True
    assert should_session_own_tick(GamePhase.TURN_HAND, MenuScreen.NPC_DIALOG, fsm_is_idle=True, post_battle_pending=False) is True
    assert should_session_own_tick(GamePhase.TURN_HAND, MenuScreen.NPC_LEVEL_SELECT, fsm_is_idle=True, post_battle_pending=False) is True


# ---------------------------------------------------------------------------
# 2. SessionAutomator Closed-Loop End-to-End Simulations
# ---------------------------------------------------------------------------

class _MockHarness:
    """Deterministic virtual clock + HID press recorder for SessionAutomator tests."""

    def __init__(self, cfg: SessionConfig) -> None:
        self.now_ms = 1000
        self.presses: List[Tuple[int, int]] = []
        self.logs: List[str] = []
        self.auto = SessionAutomator(
            cfg,
            push_btn=self._push,
            is_queue_empty=lambda: True,
            clear_queue=lambda: None,
            get_tick_ms=lambda: self.now_ms,
            on_log=self.logs.append,
        )
        self.blank = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def _push(self, btns: int, hat: int, hold_ms: int, rel_ms: int) -> bool:
        self.presses.append((int(btns), int(hat)))
        return True

    def pop_last_btn(self) -> Optional[Tuple[int, int]]:
        return self.presses[-1] if self.presses else None

    def tick(
        self,
        menu_res: MenuDetectionResult,
        phase: GamePhase = GamePhase.IDLE_OR_LOADING,
        frame: Optional[np.ndarray] = None,
        dt_ms: int = 100,
    ):
        self.now_ms += dt_ms
        pkt = TableturfStatePacket(game_phase=phase)
        return self.auto.step(self.blank if frame is None else frame, pkt, menu_res)


def _sig_for(npc_idx: int) -> np.ndarray:
    rng = np.random.default_rng(npc_idx * 131 + 7)
    return rng.uniform(20.0, 220.0, size=(48, 48)).astype(np.float32)


def test_session_rematch_with_max_battles_and_static_reward_fallback() -> None:
    """Rematch 3 battles (WIN, LOSE, WIN) -> continue x2 -> cancel on #3 -> pause safely."""
    cfg = SessionConfig(npc_mode=NpcMode.REMATCH, max_battles=3)
    h = _MockHarness(cfg)

    for b_idx, outcome in enumerate((MatchOutcome.WIN, MatchOutcome.LOSE, MatchOutcome.WIN), start=1):
        # Active battle frame
        h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
        # Result screen ready -> records outcome & presses A
        n_before = len(h.presses)
        res = h.tick(
            MenuDetectionResult(
                screen=MenuScreen.RESULT_SCORE,
                raw_screen=MenuScreen.RESULT_SCORE,
                stable_frames=3,
                match_outcome=outcome,
                result_ready=True,
            ),
            phase=GamePhase.RESULT_SKIP,
            dt_ms=1200,
        )
        assert res.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))
        assert h.auto.stats.total_battles == b_idx

        # Post-battle EXP prompt -> presses A
        res_exp = h.tick(
            MenuDetectionResult(
                screen=MenuScreen.POST_BATTLE_PROMPT,
                raw_screen=MenuScreen.POST_BATTLE_PROMPT,
                stable_frames=4,
                result_ready=True,
            ),
            dt_ms=1200,
        )
        assert res_exp.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

        # On battle 2, simulate a surprise unknown static Rank-Up popup (no bottom-right A)
        if b_idx == 2:
            static_frame = np.full((1080, 1920, 3), 90, dtype=np.uint8)
            h.tick(MenuDetectionResult(), frame=static_frame, dt_ms=500)
            # Still < 2800ms -> should NOT press A yet
            assert not h.tick(MenuDetectionResult(), frame=static_frame, dt_ms=1000).acted
            # Cross 2800ms -> cautiously presses A
            res_fb = h.tick(MenuDetectionResult(), frame=static_frame, dt_ms=2000)
            assert res_fb.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

        # Continue dialog arrives with default cursor on 'continue'
        if b_idx < 3:
            res_c = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.CONTINUE_DIALOG,
                    raw_screen=MenuScreen.CONTINUE_DIALOG,
                    stable_frames=4,
                    continue_focus="continue",
                ),
                dt_ms=1200,
            )
            assert res_c.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))
            # Deck select -> presses A
            res_d = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.DECK_SELECT,
                    raw_screen=MenuScreen.DECK_SELECT,
                    stable_frames=4,
                    deck_page=0,
                    deck_slot=0,
                ),
                dt_ms=1200,
            )
            assert res_d.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))
        else:
            # Battle 3 reached max_battles=3 -> MUST move LEFT to 'cancel' first, NEVER press A on 'continue'!
            res_l = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.CONTINUE_DIALOG,
                    raw_screen=MenuScreen.CONTINUE_DIALOG,
                    stable_frames=4,
                    continue_focus="continue",
                ),
                dt_ms=1200,
            )
            assert res_l.acted and h.presses[-1] == (int(Btn.NONE), int(Hat.LEFT))
            # Visual feedback confirms focus moved to 'cancel' -> now presses A
            res_ca = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.CONTINUE_DIALOG,
                    raw_screen=MenuScreen.CONTINUE_DIALOG,
                    stable_frames=4,
                    continue_focus="cancel",
                ),
                dt_ms=1200,
            )
            assert res_ca.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

    # Arrives on NPC_LEVEL_SELECT -> auto-pauses cleanly!
    fin = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LEVEL_SELECT,
            raw_screen=MenuScreen.NPC_LEVEL_SELECT,
            stable_frames=4,
            npc_level=3,
            max_unlocked_level=3,
            level_focus="level_bar",
        ),
        dt_ms=1200,
    )
    assert fin.should_pause and fin.session_completed
    assert h.auto.stats.total_battles == 3
    assert h.auto.stats.total_wins == 2
    assert h.auto.stats.total_losses == 1


def test_session_same_npc_level_switching_without_leaving_to_list() -> None:
    """Fixed current NPC cycling Lv.1 -> Lv.2 -> Lv.3 (1 battle each) never presses B."""
    cfg = SessionConfig(
        npc_mode=NpcMode.FIXED,
        levels=[1, 2, 3],
        battles_per_stage=1,
    )
    h = _MockHarness(cfg)

    cur_lv = 3
    cur_focus = "start_btn"

    for expected_lv in (1, 2, 3):
        # Closed-loop align cur_lv -> expected_lv on NPC_LEVEL_SELECT
        for _ in range(10):
            r = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LEVEL_SELECT,
                    raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                    stable_frames=4,
                    npc_level=cur_lv,
                    max_unlocked_level=3,
                    level_focus=cur_focus,
                ),
                dt_ms=1200,
            )
            assert r.acted
            btns, hat = h.presses[-1]
            assert btns != int(Btn.B), "Must NOT leave NPC_LEVEL_SELECT when switching same-NPC level!"
            if hat == int(Hat.UP):
                cur_focus = "level_bar"
            elif hat == int(Hat.DOWN):
                cur_focus = "start_btn"
            elif hat == int(Hat.LEFT):
                cur_lv = max(1, cur_lv - 1)
            elif hat == int(Hat.RIGHT):
                cur_lv = min(3, cur_lv + 1)
            elif btns == int(Btn.A):
                assert cur_lv == expected_lv and cur_focus == "start_btn"
                break

        # Deck -> Battle -> Result -> Continue(cancel)
        h.tick(MenuDetectionResult(screen=MenuScreen.DECK_SELECT, raw_screen=MenuScreen.DECK_SELECT, stable_frames=4), dt_ms=1200)
        h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
        h.tick(
            MenuDetectionResult(
                screen=MenuScreen.RESULT_SCORE, raw_screen=MenuScreen.RESULT_SCORE,
                stable_frames=3, match_outcome=MatchOutcome.WIN, result_ready=True,
            ),
            phase=GamePhase.RESULT_SKIP, dt_ms=1200,
        )
        # Continue dialog -> moves LEFT to cancel -> A
        h.tick(MenuDetectionResult(screen=MenuScreen.CONTINUE_DIALOG, raw_screen=MenuScreen.CONTINUE_DIALOG, stable_frames=4, continue_focus="continue"), dt_ms=1200)
        assert h.presses[-1] == (int(Btn.NONE), int(Hat.LEFT))
        h.tick(MenuDetectionResult(screen=MenuScreen.CONTINUE_DIALOG, raw_screen=MenuScreen.CONTINUE_DIALOG, stable_frames=4, continue_focus="cancel"), dt_ms=1200)
        assert h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

    # After Lv.3 finishes, returns to NPC_LEVEL_SELECT and stops
    fin = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LEVEL_SELECT, raw_screen=MenuScreen.NPC_LEVEL_SELECT,
            stable_frames=4, npc_level=3, max_unlocked_level=3, level_focus="level_bar",
        ),
        dt_ms=1200,
    )
    assert fin.should_pause and fin.session_completed
    assert h.auto.stats.total_battles == 3


def test_session_locked_level_climb_and_win_count_mode() -> None:
    """Target Lv.3 with count_mode=WINS (2 wins) on an NPC where only Lv.1 is unlocked:
    climbs Lv.1 -> unlocks Lv.2 -> climbs Lv.2 -> unlocks Lv.3 -> earns 2 Lv.3 wins -> STOPS!"""
    cfg = SessionConfig(
        npc_mode=NpcMode.FIXED,
        levels=[3],
        battles_per_stage=2,
        count_mode=CountMode.WINS,
        locked_level_policy=LockedLevelPolicy.CLIMB,
    )
    h = _MockHarness(cfg)

    def _run_level_select(cur_lv: int, max_lv: int) -> int:
        focus = "level_bar"
        for _ in range(8):
            r = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LEVEL_SELECT, raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                    stable_frames=4, npc_level=cur_lv, max_unlocked_level=max_lv, level_focus=focus,
                ),
                dt_ms=1200,
            )
            if r.should_pause:
                return -1
            btns, hat = h.presses[-1]
            if hat == int(Hat.RIGHT):
                cur_lv = min(max_lv, cur_lv + 1)
            elif hat == int(Hat.DOWN):
                focus = "start_btn"
            elif btns == int(Btn.A):
                return cur_lv
        raise AssertionError("Did not start battle")

    # 1. Only Lv.1 unlocked -> climbs Lv.1; first match is LOSE -> REMATCH directly!
    assert _run_level_select(1, 1) == 1
    assert h.auto._climbing_to_unlock is True
    h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.RESULT_SCORE, raw_screen=MenuScreen.RESULT_SCORE,
            stable_frames=3, match_outcome=MatchOutcome.LOSE, result_ready=True,
        ),
        phase=GamePhase.RESULT_SKIP, dt_ms=1200,
    )
    assert h.auto._post_action == PostBattleAction.REMATCH

    # 2. Next match on Lv.1 is WIN -> returns to NPC_LEVEL_SELECT to check if Lv.2 unlocked!
    h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.RESULT_SCORE, raw_screen=MenuScreen.RESULT_SCORE,
            stable_frames=3, match_outcome=MatchOutcome.WIN, result_ready=True,
        ),
        phase=GamePhase.RESULT_SKIP, dt_ms=1200,
    )
    assert h.auto._post_action == PostBattleAction.SWITCH_LEVEL
    assert h.auto.stats.stage_wins == 0  # Climb wins do NOT consume Lv.3's quota!

    # 3. Suppose Lv.3 is now unlocked -> climbs disabled, switches to Lv.3!
    assert _run_level_select(1, 3) == 3
    assert h.auto._climbing_to_unlock is False

    # 4. On Lv.3: LOSE (0/2), WIN (1/2 -> REMATCH), WIN (2/2 -> STOP!)
    for outcome, exp_act in (
        (MatchOutcome.LOSE, PostBattleAction.REMATCH),
        (MatchOutcome.WIN, PostBattleAction.REMATCH),
        (MatchOutcome.WIN, PostBattleAction.STOP),
    ):
        h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
        h.tick(
            MenuDetectionResult(
                screen=MenuScreen.RESULT_SCORE, raw_screen=MenuScreen.RESULT_SCORE,
                stable_frames=3, match_outcome=outcome, result_ready=True,
            ),
            phase=GamePhase.RESULT_SKIP, dt_ms=1200,
        )
        assert h.auto._post_action == exp_act

    assert _run_level_select(3, 3) == -1
    assert h.auto.session_completed
    assert h.auto.stats.total_battles == 5 and h.auto.stats.total_wins == 3


def test_session_auto_switch_npcs_dialog_deck_and_loop() -> None:
    """End-to-end AUTO_SWITCH over a 3-NPC virtual Dojo list with greeting dialog,
    specific deck slot #19 (page 2, col 0, row 2), and boundary-detected loop-back."""
    npcs = [
        ("新手水母", _sig_for(1), 3, False),
        ("豆豆武器子", _sig_for(2), 1, True),   # Has 2-page greeting dialogue!
        ("独当一面水母", _sig_for(3), 3, False),
    ]
    cfg = SessionConfig(
        npc_mode=NpcMode.AUTO_SWITCH,
        start_npc=NpcTarget(name="豆豆武器子"),
        levels=[1],
        battles_per_stage=1,
        max_battles=3,  # Play #2 -> #3 -> loop to #1 -> STOP!
        loop_npcs=True,
        deck_slot=19,   # Page 2 (index 1), col 0, row 2
    )
    h = _MockHarness(cfg)

    # Start on NPC_LIST at index 0 ('新手水母'), target is '豆豆武器子' (#2)
    list_idx = 0
    visited_npcs: List[str] = []

    for battle_round in range(3):
        # Navigate NPC_LIST until A is pressed to enter an opponent
        entered = False
        for _ in range(40):
            name, sig, max_lv, has_dlg = npcs[list_idx]
            r = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LIST,
                    raw_screen=MenuScreen.NPC_LIST,
                    stable_frames=5,
                    npc_name=name,
                    list_panel_sig=sig,
                    list_max_unlocked_level=max_lv,
                ),
                dt_ms=250,
            )
            if r.acted:
                btns, hat = h.presses[-1]
                if hat == int(Hat.UP):
                    list_idx = max(0, list_idx - 1)
                elif hat == int(Hat.DOWN):
                    list_idx = min(len(npcs) - 1, list_idx + 1)
                elif btns == int(Btn.A):
                    visited_npcs.append(name)
                    entered = True
                    break
        assert entered, f"Failed to enter NPC on round {battle_round}"

        # Dismiss NPC greeting dialog if this NPC talks
        if npcs[list_idx][3]:
            r_d = h.tick(
                MenuDetectionResult(screen=MenuScreen.NPC_DIALOG, raw_screen=MenuScreen.NPC_DIALOG, stable_frames=3),
                dt_ms=800,
            )
            assert r_d.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

        # NPC_LEVEL_SELECT -> start battle on Lv.1
        focus = "level_bar"
        for _ in range(5):
            r_l = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LEVEL_SELECT, raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                    stable_frames=4, npc_level=1, max_unlocked_level=npcs[list_idx][2],
                    level_focus=focus, npc_name=npcs[list_idx][0],
                ),
                dt_ms=1200,
            )
            if r_l.acted:
                btns, hat = h.presses[-1]
                if hat == int(Hat.DOWN):
                    focus = "start_btn"
                elif btns == int(Btn.A):
                    break

        # DECK_SELECT: navigate from (page 0, slot 0) -> Deck #19 (page 1, col 0, row 2) -> A!
        d_page, d_slot = 0, 0
        for _ in range(10):
            r_dk = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.DECK_SELECT, raw_screen=MenuScreen.DECK_SELECT,
                    stable_frames=4, deck_page=d_page, deck_slot=d_slot,
                ),
                dt_ms=1200,
            )
            assert r_dk.acted
            btns, hat = h.presses[-1]
            if btns == int(Btn.R):
                d_page = 1
            elif btns == int(Btn.L):
                d_page = 0
            elif hat == int(Hat.DOWN):
                d_slot = (d_slot // 8) * 8 + min(7, (d_slot % 8) + 1)
            elif hat == int(Hat.UP):
                d_slot = (d_slot // 8) * 8 + max(0, (d_slot % 8) - 1)
            elif hat == int(Hat.RIGHT):
                d_slot = 8 + (d_slot % 8)
            elif hat == int(Hat.LEFT):
                d_slot = d_slot % 8
            elif btns == int(Btn.A):
                assert d_page == 1 and d_slot == 2  # Deck #19!
                break

        # Battle -> Result -> Continue(cancel) -> NPC_LEVEL_SELECT (B or STOP)
        h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
        h.tick(
            MenuDetectionResult(
                screen=MenuScreen.RESULT_SCORE, raw_screen=MenuScreen.RESULT_SCORE,
                stable_frames=3, match_outcome=MatchOutcome.WIN, result_ready=True,
            ),
            phase=GamePhase.RESULT_SKIP, dt_ms=1200,
        )
        h.tick(MenuDetectionResult(screen=MenuScreen.CONTINUE_DIALOG, raw_screen=MenuScreen.CONTINUE_DIALOG, stable_frames=4, continue_focus="continue"), dt_ms=1200)
        h.tick(MenuDetectionResult(screen=MenuScreen.CONTINUE_DIALOG, raw_screen=MenuScreen.CONTINUE_DIALOG, stable_frames=4, continue_focus="cancel"), dt_ms=1200)

        r_after = h.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_LEVEL_SELECT, raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                stable_frames=4, npc_level=1, max_unlocked_level=npcs[list_idx][2],
                level_focus="level_bar", npc_name=npcs[list_idx][0],
            ),
            dt_ms=1400,
        )
        if battle_round < 2:
            assert r_after.acted and h.presses[-1] == (int(Btn.B), int(Hat.NEUTRAL))
        else:
            assert r_after.should_pause and r_after.session_completed

    assert visited_npcs == ["豆豆武器子", "独当一面水母", "新手水母"]


def test_session_skip_locked_npc_fast_on_list_and_overlay_hud() -> None:
    """In open-ended AUTO_SWITCH + locked=SKIP + levels=[3], NPCs with max_unlocked<3 are
    fast-skipped directly on NPC_LIST without wasting time entering them."""
    cfg = SessionConfig(
        npc_mode=NpcMode.AUTO_SWITCH,
        levels=[3],
        battles_per_stage=1,
        locked_level_policy=LockedLevelPolicy.SKIP,
    )
    h = _MockHarness(cfg)

    # Row 0 has only Lv.1 unlocked -> fast-skips by pressing DOWN immediately!
    r_skip = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5,
            npc_name="悠闲水母",
            list_panel_sig=_sig_for(2),
            list_max_unlocked_level=1,
        ),
        dt_ms=500,
    )
    assert r_skip.acted and h.presses[-1] == (int(Btn.NONE), int(Hat.DOWN))

    # Row 1 has Lv.3 unlocked -> settles and enters with A!
    sig3 = _sig_for(3)
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST, raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5, npc_name="独当一面水母", list_panel_sig=sig3, list_max_unlocked_level=3,
        ),
        dt_ms=100,
    )
    r_enter = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST, raw_screen=MenuScreen.NPC_LIST,
            stable_frames=6, npc_name="独当一面水母", list_panel_sig=sig3, list_max_unlocked_level=3,
        ),
        dt_ms=1200,
    )
    assert r_enter.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

    # Render debug overlay with session_status HUD and ensure ASCII-clean output
    hud = h.auto.get_hud_status(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LEVEL_SELECT,
            npc_level=3,
            max_unlocked_level=3,
            level_focus="start_btn",
            npc_name="独当一面水母",
        )
    )
    for k in ("mode", "progress", "target", "screen", "last_log"):
        assert str(hud[k]).isascii(), f"HUD field '{k}' must be ASCII-safe for OpenCV: {hud[k]!r}"

    vis = render_debug_overlay(
        np.zeros((1080, 1920, 3), dtype=np.uint8),
        create_default_config(),
        TableturfStatePacket(),
        fps=30.0,
        fsm_status={"enabled": True, "state": "IDLE", "port": "COM6", "usb_state": "READY", "queue": 0, "sent": 1},
        session_status=hud,
    )
    assert vis.shape == (1080, 1920, 3)


def test_session_debounce_out_fade_frames_never_corrupt_climb_or_list_state() -> None:
    """Live-hardware regression (Test 2B): debounce-out frames where MenuDetector keeps
    screen=NPC_LEVEL_SELECT while raw_screen=NONE & max_unlocked_level=0 MUST NOT
    falsely enable _climbing_to_unlock or fire stray D-Pad inputs!"""
    cfg = SessionConfig(
        npc_mode=NpcMode.AUTO_SWITCH,
        levels=[1, 2],
        battles_per_stage=1,
        locked_level_policy=LockedLevelPolicy.CLIMB,
    )
    h = _MockHarness(cfg)

    # Advance to stage Lv.2 on an NPC where all 3 levels are unlocked
    h.auto._level_idx = 1  # target Lv.2
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LEVEL_SELECT,
            raw_screen=MenuScreen.NPC_LEVEL_SELECT,
            stable_frames=5,
            npc_level=2,
            max_unlocked_level=3,
            level_focus="start_btn",
            npc_name="独当一面水母",
        ),
        dt_ms=1200,
    )
    assert h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))
    assert h.auto._climbing_to_unlock is False

    # Simulate 2 debounce-out fade frames right after pressing A (raw_screen=NONE, max_unlocked=0)
    presses_before = len(h.presses)
    for _ in range(2):
        r_fade = h.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_LEVEL_SELECT,
                raw_screen=MenuScreen.NONE,
                stable_frames=6,
                npc_level=0,
                max_unlocked_level=0,
                level_focus="",
            ),
            dt_ms=1200,
        )
        assert not r_fade.acted
        assert h.auto._climbing_to_unlock is False
    assert len(h.presses) == presses_before

    # When that Lv.2 battle finishes with WIN, it MUST advance to SWITCH_NPC (NOT fake climb!)
    h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.RESULT_SCORE,
            raw_screen=MenuScreen.RESULT_SCORE,
            stable_frames=3,
            match_outcome=MatchOutcome.WIN,
            result_ready=True,
        ),
        phase=GamePhase.RESULT_SKIP,
        dt_ms=1200,
    )
    assert h.auto._post_action == PostBattleAction.SWITCH_NPC

    # Also verify debounce-out NPC_LIST frames (raw_screen=NONE, list_panel_sig=None)
    # while a list step is pending do NOT falsely trigger TOP/BOTTOM boundary!
    h2 = _MockHarness(SessionConfig(npc_mode=NpcMode.AUTO_SWITCH, levels=[1]))
    h2.auto._want_next_sequential_npc = True
    r_step = h2.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5,
            list_panel_sig=_sig_for(3),
            list_max_unlocked_level=3,
        ),
        dt_ms=500,
    )
    assert r_step.acted and h2.presses[-1] == (int(Btn.NONE), int(Hat.DOWN))
    assert h2.auto._list_step_pending is True
    # Feed stale debounce-out frame past list_step_timeout_ms -> must be ignored cleanly
    r_stale = h2.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NONE,
            stable_frames=6,
            list_panel_sig=None,
        ),
        dt_ms=600,
    )
    assert not r_stale.acted and not r_stale.session_completed
    assert h2.auto._list_step_pending is True


def test_session_unmet_npc_staff_dialog_bounce_skip_and_fixed_pause() -> None:
    """Live-hardware regression (Test 3): pressing A on an unmet NPC triggers '员工'
    NPC_DIALOG and bounces back to NPC_LIST -> AUTO_SWITCH automatically steps DOWN past it,
    while single-target FIXED pauses cleanly instead of looping forever."""
    sig4 = _sig_for(4)
    sig5 = _sig_for(5)

    # 1. Open-ended AUTO_SWITCH bounces back from unmet '#4 武器子' -> steps DOWN to '#5'
    h = _MockHarness(SessionConfig(npc_mode=NpcMode.AUTO_SWITCH, levels=[1]))
    r_enter = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5,
            npc_name="武器子",
            list_panel_sig=sig4,
            list_max_unlocked_level=1,
        ),
        dt_ms=1200,
    )
    assert r_enter.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))
    assert h.auto._entering_npc_from_list is True and h.auto._left_list_after_enter is False

    # Game shows '员工' staff dialog -> SessionAutomator advances with A & marks left_list
    r_dlg = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_DIALOG,
            raw_screen=MenuScreen.NPC_DIALOG,
            stable_frames=3,
        ),
        dt_ms=800,
    )
    assert r_dlg.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))
    assert h.auto._left_list_after_enter is True

    # Game returns back to NPC_LIST on '武器子' -> automatically skips with DOWN!
    r_skip = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5,
            npc_name="武器子",
            list_panel_sig=sig4,
            list_max_unlocked_level=1,
        ),
        dt_ms=800,
    )
    assert r_skip.acted and h.presses[-1] == (int(Btn.NONE), int(Hat.DOWN))

    # Next NPC (#5) settles -> enters with A
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5,
            npc_name="豆豆武器子",
            list_panel_sig=sig5,
            list_max_unlocked_level=1,
        ),
        dt_ms=120,
    )
    r_next = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=6,
            npc_name="豆豆武器子",
            list_panel_sig=sig5,
            list_max_unlocked_level=1,
        ),
        dt_ms=1200,
    )
    assert r_next.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

    # 2. Single-target FIXED on an unmet NPC -> pauses cleanly instead of infinite loop
    h_fix = _MockHarness(
        SessionConfig(npc_mode=NpcMode.FIXED, npc_targets=[NpcTarget(name="武器子")], levels=[1])
    )
    h_fix.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST, raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5, npc_name="武器子", list_panel_sig=sig4, list_max_unlocked_level=1,
        ),
        dt_ms=1200,
    )
    h_fix.tick(
        MenuDetectionResult(screen=MenuScreen.NPC_DIALOG, raw_screen=MenuScreen.NPC_DIALOG, stable_frames=3),
        dt_ms=800,
    )
    r_pause = h_fix.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST, raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5, npc_name="武器子", list_panel_sig=sig4, list_max_unlocked_level=1,
        ),
        dt_ms=800,
    )
    assert r_pause.should_pause and r_pause.session_completed


def test_session_post_battle_level_unlock_dialog_and_dojo_turn_hand_override() -> None:
    """Live-hardware regression (丹尼 174030/174052): winning Lv.1 to unlock Lv.2 triggers a
    multi-page NPC_DIALOG (and optional unlock popup) after CONTINUE_DIALOG('取消') before
    NPC_LEVEL_SELECT; SessionAutomator must advance all pages, switch to newly unlocked Lv.2,
    and still act on Dojo lobby screens even if PhaseDetector falsely reports TURN_HAND."""
    cfg = SessionConfig(
        npc_mode=NpcMode.FIXED,
        levels=[1, 2],
        battles_per_stage=1,
        count_mode=CountMode.WINS,
    )
    h = _MockHarness(cfg)

    # 1. Play and win Lv.1 -> _post_action becomes SWITCH_LEVEL (target Lv.2)
    h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.RESULT_SCORE,
            raw_screen=MenuScreen.RESULT_SCORE,
            stable_frames=3,
            match_outcome=MatchOutcome.WIN,
            result_ready=True,
        ),
        phase=GamePhase.RESULT_SKIP,
        dt_ms=1200,
    )
    assert h.auto._post_action == PostBattleAction.SWITCH_LEVEL
    assert h.auto.current_target_level == 2

    # 2. CONTINUE_DIALOG -> LEFT to '取消' -> A (keeps _post_battle_pending=True until Dojo menu)
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.CONTINUE_DIALOG, raw_screen=MenuScreen.CONTINUE_DIALOG,
            stable_frames=4, continue_focus="continue",
        ),
        dt_ms=1200,
    )
    assert h.presses[-1] == (int(Btn.NONE), int(Hat.LEFT))
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.CONTINUE_DIALOG, raw_screen=MenuScreen.CONTINUE_DIALOG,
            stable_frames=4, continue_focus="cancel",
        ),
        dt_ms=1200,
    )
    assert h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))
    assert h.auto.is_post_battle_pending is True

    # 3. Returning to Dojo triggers 2-page unlock NPC_DIALOG ('丹尼': 好,我输了~ -> 实力不够吧~?)
    # Verify it advances even if PhaseDetector falsely reported TURN_HAND!
    for _ in range(2):
        r_dlg = h.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_DIALOG, raw_screen=MenuScreen.NPC_DIALOG, stable_frames=3,
            ),
            phase=GamePhase.TURN_HAND,
            dt_ms=800,
        )
        assert r_dlg.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

    # 4. Suppose an unknown static unlock toast lingers after NPC_DIALOG -> 2.8s fallback clears it!
    toast_frame = np.full((1080, 1920, 3), 65, dtype=np.uint8)
    h.tick(MenuDetectionResult(), frame=toast_frame, dt_ms=500)
    r_toast = h.tick(MenuDetectionResult(), frame=toast_frame, dt_ms=3000)
    assert r_toast.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

    # 5. Arrives on NPC_LEVEL_SELECT with Lv.2 now unlocked -> shifts RIGHT to Lv.2 -> DOWN -> A!
    r_right = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LEVEL_SELECT, raw_screen=MenuScreen.NPC_LEVEL_SELECT,
            stable_frames=4, npc_level=1, max_unlocked_level=2, level_focus="level_bar",
            npc_name="丹尼",
        ),
        dt_ms=1200,
    )
    assert r_right.acted and h.presses[-1] == (int(Btn.NONE), int(Hat.RIGHT))
    assert h.auto.is_post_battle_pending is False

    r_down = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LEVEL_SELECT, raw_screen=MenuScreen.NPC_LEVEL_SELECT,
            stable_frames=4, npc_level=2, max_unlocked_level=2, level_focus="level_bar",
            npc_name="丹尼",
        ),
        dt_ms=500,
    )
    assert r_down.acted and h.presses[-1] == (int(Btn.NONE), int(Hat.DOWN))

    r_go = h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LEVEL_SELECT, raw_screen=MenuScreen.NPC_LEVEL_SELECT,
            stable_frames=4, npc_level=2, max_unlocked_level=2, level_focus="start_btn",
            npc_name="丹尼",
        ),
        dt_ms=1200,
    )
    assert r_go.acted and h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))


def test_session_official_30_npc_indices_subset_list_and_loop_wrap() -> None:
    """Official 1..30 indices must match real Dojo names even on a subset list (18 unlocked NPCs),
    skip missing targets (#30) without stalling on the last NPC ('丹尼'), and wrap cleanly."""
    subset_names = [
        "新手水母", "悠闲水母", "独当一面水母", "武器子", "螺螺", "花笠",
        "椰子蟹先生", "脉子", "评审", "小评审", "刺冠",
        "员工",          # Official #15 sits at row 12 when Story #12..#14 are absent
        "模仿水母",      # Official #19
        "豆豆武器子",    # Official #20
        "小葵",          # Official #21
        "越前",          # Official #22
        "竹荚雄",        # Official #23
        "丹尼",          # Official #24 (last row 18!)
    ]
    npcs = [(nm, _sig_for(i + 1)) for i, nm in enumerate(subset_names)]
    targets = parse_npc_spec("1,11,15,23-24,30")
    cfg = SessionConfig(
        npc_mode=NpcMode.AUTO_SWITCH,
        npc_targets=targets,
        levels=[3],
        battles_per_stage=1,
        max_battles=6,
        loop_npcs=True,
    )
    h = _MockHarness(cfg)
    list_idx = 0
    visited_npcs: List[str] = []

    for battle_round in range(6):
        entered = False
        for _ in range(120):
            name, sig = npcs[list_idx]
            r = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LIST,
                    raw_screen=MenuScreen.NPC_LIST,
                    stable_frames=5,
                    npc_name=name,
                    list_panel_sig=sig,
                    list_max_unlocked_level=3,
                ),
                dt_ms=500,
            )
            if r.should_pause:
                raise AssertionError(f"Unexpected pause on round {battle_round}: {r.log}")
            if r.acted:
                btns, hat = h.presses[-1]
                if hat == int(Hat.UP):
                    list_idx = max(0, list_idx - 1)
                elif hat == int(Hat.DOWN):
                    list_idx = min(len(npcs) - 1, list_idx + 1)
                elif btns == int(Btn.A):
                    visited_npcs.append(name)
                    entered = True
                    break
        assert entered, f"Stuck on NPC_LIST at row {list_idx} ({npcs[list_idx][0]}) in round {battle_round}"

        # NPC_LEVEL_SELECT -> start Lv.3
        focus = "level_bar"
        for _ in range(4):
            r_l = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LEVEL_SELECT,
                    raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                    stable_frames=4,
                    npc_level=3,
                    max_unlocked_level=3,
                    level_focus=focus,
                    npc_name=npcs[list_idx][0],
                ),
                dt_ms=1200,
            )
            if r_l.acted:
                btns, hat = h.presses[-1]
                if hat == int(Hat.DOWN):
                    focus = "start_btn"
                elif btns == int(Btn.A):
                    break

        # Deck -> Battle -> Result -> Continue(cancel) -> NPC_LEVEL_SELECT
        h.tick(MenuDetectionResult(screen=MenuScreen.DECK_SELECT, raw_screen=MenuScreen.DECK_SELECT, stable_frames=4), dt_ms=1200)
        h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
        h.tick(
            MenuDetectionResult(
                screen=MenuScreen.RESULT_SCORE,
                raw_screen=MenuScreen.RESULT_SCORE,
                stable_frames=3,
                match_outcome=MatchOutcome.WIN,
                result_ready=True,
            ),
            phase=GamePhase.RESULT_SKIP,
            dt_ms=1200,
        )
        h.tick(MenuDetectionResult(screen=MenuScreen.CONTINUE_DIALOG, raw_screen=MenuScreen.CONTINUE_DIALOG, stable_frames=4, continue_focus="continue"), dt_ms=1200)
        h.tick(MenuDetectionResult(screen=MenuScreen.CONTINUE_DIALOG, raw_screen=MenuScreen.CONTINUE_DIALOG, stable_frames=4, continue_focus="cancel"), dt_ms=1200)

        r_after = h.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_LEVEL_SELECT,
                raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                stable_frames=4,
                npc_level=3,
                max_unlocked_level=3,
                level_focus="level_bar",
                npc_name=npcs[list_idx][0],
            ),
            dt_ms=1400,
        )
        if battle_round < 5:
            assert r_after.acted and h.presses[-1] == (int(Btn.B), int(Hat.NEUTRAL))
        else:
            assert r_after.should_pause and r_after.session_completed

    assert visited_npcs == ["新手水母", "刺冠", "员工", "竹荚雄", "丹尼", "新手水母"]


def test_session_list_step_name_change_and_header_diff_prevents_double_step() -> None:
    """Adjacent NPCs with identical right card bodies (<2.0 full sig diff) must still confirm
    cursor steps via header top-k diff or recognized npc_name change without retry double-steps."""
    # Case 1: header top-k diff >= 18.0 while full-card mean diff < 2.0 (even when npc_name is blank)
    sig_a = np.full((48, 48), 22.0, dtype=np.float32)
    sig_b = sig_a.copy()
    sig_b[4:8, 18:23] = 70.0  # 20 pixels in name band differ by 48 -> full diff ~0.42 < 2.0
    assert panel_signature_diff(sig_a, sig_b) < 2.0
    assert panel_header_top_diff(sig_a, sig_b) >= 18.0

    h1 = _MockHarness(SessionConfig(npc_mode=NpcMode.AUTO_SWITCH, levels=[1]))
    h1.auto._want_next_sequential_npc = True
    r1 = h1.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5,
            npc_name="",
            list_panel_sig=sig_a,
            list_max_unlocked_level=3,
        ),
        dt_ms=500,
    )
    assert r1.acted and h1.presses[-1] == (int(Btn.NONE), int(Hat.DOWN))
    assert h1.auto._list_step_pending is True

    # Next frame arrives within 100ms with sig_b -> immediately confirmed, zero retry DOWN!
    h1.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5,
            npc_name="",
            list_panel_sig=sig_b,
            list_max_unlocked_level=3,
        ),
        dt_ms=100,
    )
    assert h1.auto._list_step_pending is False
    assert len(h1.presses) == 1
    r_enter1 = h1.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=6,
            npc_name="",
            list_panel_sig=sig_b,
            list_max_unlocked_level=3,
        ),
        dt_ms=1200,
    )
    assert r_enter1.acted and h1.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

    # Case 2: identical signature (0.0 diff), confirmed solely by npc_name changing '饭田' -> '水田'
    h2 = _MockHarness(SessionConfig(npc_mode=NpcMode.AUTO_SWITCH, levels=[1]))
    h2.auto._want_next_sequential_npc = True
    r2 = h2.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5,
            npc_name="饭田",
            list_panel_sig=sig_a,
            list_max_unlocked_level=3,
        ),
        dt_ms=500,
    )
    assert r2.acted and h2.presses[-1] == (int(Btn.NONE), int(Hat.DOWN))
    h2.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=5,
            npc_name="水田",
            list_panel_sig=sig_a,
            list_max_unlocked_level=3,
        ),
        dt_ms=100,
    )
    assert h2.auto._list_step_pending is False
    assert len(h2.presses) == 1
    r_enter2 = h2.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LIST,
            raw_screen=MenuScreen.NPC_LIST,
            stable_frames=6,
            npc_name="水田",
            list_panel_sig=sig_a,
            list_max_unlocked_level=3,
        ),
        dt_ms=1200,
    )
    assert r_enter2.acted and h2.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))


def test_session_multi_target_all_unavailable_and_positional_out_of_range_guards() -> None:
    """Verify out-of-range positional skipping, all-unavailable loop pause guards, and
    mid-battle unconfirmed stage counter reset."""
    # 1. Pure positional targets [1, 20, 21] on a 3-row list with loop_npcs=True:
    #    skips #20 & #21 without clamping on #3, wraps to #1 cleanly via TO_TOP
    pos_sigs = [_sig_for(10), _sig_for(11), _sig_for(12)]
    h_pos = _MockHarness(
        SessionConfig(
            npc_mode=NpcMode.AUTO_SWITCH,
            npc_targets=[NpcTarget(index=1), NpcTarget(index=20), NpcTarget(index=21)],
            levels=[1],
            battles_per_stage=1,
            max_battles=2,
            loop_npcs=True,
        )
    )
    idx = 0
    entered_indices: List[int] = []
    for rnd in range(2):
        for _ in range(40):
            r = h_pos.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LIST,
                    raw_screen=MenuScreen.NPC_LIST,
                    stable_frames=5,
                    npc_name="",
                    list_panel_sig=pos_sigs[idx],
                    list_max_unlocked_level=3,
                ),
                dt_ms=500,
            )
            if r.acted:
                btns, hat = h_pos.presses[-1]
                if hat == int(Hat.UP):
                    idx = max(0, idx - 1)
                elif hat == int(Hat.DOWN):
                    idx = min(2, idx + 1)
                elif btns == int(Btn.A):
                    entered_indices.append(idx + 1)
                    break
        h_pos.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
        h_pos.tick(
            MenuDetectionResult(
                screen=MenuScreen.RESULT_SCORE,
                raw_screen=MenuScreen.RESULT_SCORE,
                stable_frames=3,
                match_outcome=MatchOutcome.WIN,
                result_ready=True,
            ),
            phase=GamePhase.RESULT_SKIP,
            dt_ms=1200,
        )
        if rnd == 0:
            h_pos.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LEVEL_SELECT,
                    raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                    stable_frames=4,
                    npc_level=1,
                    max_unlocked_level=3,
                    level_focus="level_bar",
                ),
                dt_ms=1400,
            )
    assert entered_indices == [1, 1]
    assert h_pos.auto._known_list_max_idx == 3

    # 2. Explicit npc_list where ALL targets are missing from Dojo with loop_npcs=True -> pauses cleanly
    small_npcs = [("新手水母", _sig_for(1)), ("武器子", _sig_for(4))]
    h_miss = _MockHarness(
        SessionConfig(
            npc_mode=NpcMode.AUTO_SWITCH,
            npc_targets=[NpcTarget(name="水田"), NpcTarget(name="小姬")],
            levels=[3],
            loop_npcs=True,
        )
    )
    idx_m = 0
    paused_miss = False
    for _ in range(60):
        nm, sg = small_npcs[idx_m]
        r = h_miss.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_LIST,
                raw_screen=MenuScreen.NPC_LIST,
                stable_frames=5,
                npc_name=nm,
                list_panel_sig=sg,
                list_max_unlocked_level=3,
            ),
            dt_ms=500,
        )
        if r.should_pause and r.session_completed:
            paused_miss = True
            break
        if r.acted:
            _, hat = h_miss.presses[-1]
            if hat == int(Hat.UP):
                idx_m = max(0, idx_m - 1)
            elif hat == int(Hat.DOWN):
                idx_m = min(1, idx_m + 1)
    assert paused_miss

    # 3. Open-ended AUTO_SWITCH with loop_npcs=True and SKIP where ALL NPCs are locked -> pauses cleanly
    h_open = _MockHarness(
        SessionConfig(
            npc_mode=NpcMode.AUTO_SWITCH,
            levels=[3],
            locked_level_policy=LockedLevelPolicy.SKIP,
            loop_npcs=True,
        )
    )
    idx_o = 0
    paused_open = False
    for _ in range(60):
        nm, sg = small_npcs[idx_o]
        r = h_open.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_LIST,
                raw_screen=MenuScreen.NPC_LIST,
                stable_frames=5,
                npc_name=nm,
                list_panel_sig=sg,
                list_max_unlocked_level=1,
            ),
            dt_ms=500,
        )
        if r.should_pause and r.session_completed:
            paused_open = True
            break
        if r.acted:
            _, hat = h_open.presses[-1]
            if hat == int(Hat.UP):
                idx_o = max(0, idx_o - 1)
            elif hat == int(Hat.DOWN):
                idx_o = min(1, idx_o + 1)
    assert paused_open

    # 4. Mid-battle start on an unconfirmed NPC resets stage counters before SWITCH_NPC
    h_mid = _MockHarness(
        SessionConfig(
            npc_mode=NpcMode.FIXED,
            npc_targets=[NpcTarget(index=3, name="独当一面水母")],
            levels=[3],
            battles_per_stage=1,
        )
    )
    h_mid.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
    h_mid.tick(
        MenuDetectionResult(
            screen=MenuScreen.RESULT_SCORE,
            raw_screen=MenuScreen.RESULT_SCORE,
            stable_frames=3,
            match_outcome=MatchOutcome.WIN,
            result_ready=True,
        ),
        phase=GamePhase.RESULT_SKIP,
        dt_ms=1200,
    )
    assert h_mid.auto._post_action == PostBattleAction.SWITCH_NPC
    assert h_mid.auto.stats.total_battles == 1
    assert h_mid.auto.stats.stage_battles == 0
    assert h_mid.auto.stats.stage_wins == 0


def test_session_find_name_bracket_inference_and_guards() -> None:
    """Verify FIND_NAME catalog-order exact-gap bracket inference, negative guards, and bounce handling."""

    def _run_list_nav(
        rows: List[Tuple[str, str]],
        start_idx: int,
        targets: List[NpcTarget],
        *,
        max_steps: int = 80,
    ) -> Tuple[List[Tuple[int, str, str]], _MockHarness, int]:
        sigs = [_sig_for(i + 1) for i in range(len(rows))]
        cfg = SessionConfig(
            npc_mode=NpcMode.AUTO_SWITCH,
            npc_targets=targets,
            levels=[3],
            battles_per_stage=1,
        )
        h = _MockHarness(cfg)
        idx = start_idx
        entered: List[Tuple[int, str, str]] = []
        for _ in range(max_steps):
            _, ocr_name = rows[idx]
            r = h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LIST,
                    raw_screen=MenuScreen.NPC_LIST,
                    stable_frames=5,
                    npc_name=ocr_name,
                    list_panel_sig=sigs[idx],
                    list_max_unlocked_level=3,
                ),
                dt_ms=500,
            )
            if r.should_pause:
                break
            if r.acted:
                btns, hat = h.presses[-1]
                if hat == int(Hat.UP):
                    idx = max(0, idx - 1)
                elif hat == int(Hat.DOWN):
                    idx = min(len(rows) - 1, idx + 1)
                elif btns == int(Btn.A):
                    entered.append((idx, rows[idx][0], h.auto.active_npc_name))
                    break
        return entered, h, idx

    # 1. Stepping DOWN: #7 椰子蟹先生 -> "" (脉子) -> #9 评审 infers #8 脉子 without returning to #1
    rows_down = [
        ("新手水母", "新手水母"),
        ("椰子蟹先生", "椰子蟹先生"),
        ("脉子", ""),
        ("评审", "评审"),
    ]
    ent1, h1, idx1 = _run_list_nav(rows_down, start_idx=1, targets=parse_npc_spec("8"))
    assert ent1 == [(2, "脉子", "脉子")]
    assert h1.auto.has_fresh_dojo_npc is True
    assert idx1 == 2
    assert not any(btns == 0 and hat == int(Hat.UP) for btns, hat in h1.presses[:-2])

    # 2. Stepping UP: #9 评审 -> "" (脉子) -> #7 椰子蟹先生 infers #8 脉子 and steps DOWN once
    ent2, h2, _ = _run_list_nav(rows_down, start_idx=3, targets=parse_npc_spec("8"))
    assert ent2 == [(2, "脉子", "脉子")]
    assert h2.auto.has_fresh_dojo_npc is True

    # 3. Out-of-order false OCR ("鱼干" = #16 between #7 and #9) recovers via verified pass & bracket
    rows_noisy = [
        ("新手水母", "新手水母"),
        ("椰子蟹先生", "椰子蟹先生"),
        ("脉子", "鱼干"),
        ("评审", "评审"),
    ]
    ent3, h3, _ = _run_list_nav(rows_noisy, start_idx=1, targets=parse_npc_spec("8"))
    assert ent3 == [(2, "脉子", "脉子")]
    assert h3.auto.has_fresh_dojo_npc is True

    # 4. Negative: absent #8 (#7 椰子蟹先生 directly adjacent to #9 评审) must NOT infer #8 -> skips to #9
    rows_no_maiko = [
        ("新手水母", "新手水母"),
        ("椰子蟹先生", "椰子蟹先生"),
        ("评审", "评审"),
    ]
    sigs4 = [_sig_for(i + 1) for i in range(len(rows_no_maiko))]
    h4 = _MockHarness(
        SessionConfig(
            npc_mode=NpcMode.AUTO_SWITCH,
            npc_targets=parse_npc_spec("8,9"),
            levels=[3],
            battles_per_stage=1,
        )
    )
    idx4 = 1
    entered4: List[Tuple[int, str, str]] = []
    for _ in range(100):
        _, ocr4 = rows_no_maiko[idx4]
        r4 = h4.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_LIST,
                raw_screen=MenuScreen.NPC_LIST,
                stable_frames=5,
                npc_name=ocr4,
                list_panel_sig=sigs4[idx4],
                list_max_unlocked_level=3,
            ),
            dt_ms=500,
        )
        if r4.acted:
            btns, hat = h4.presses[-1]
            if hat == int(Hat.UP):
                idx4 = max(0, idx4 - 1)
            elif hat == int(Hat.DOWN):
                idx4 = min(len(rows_no_maiko) - 1, idx4 + 1)
            elif btns == int(Btn.A):
                entered4.append((idx4, rows_no_maiko[idx4][0], h4.auto.active_npc_name))
                break
    assert entered4 == [(2, "评审", "评审")]

    # 5. Negative: ambiguous gap (#10 小评审 -> "" -> #15 员工, span=2 != 5) must NOT infer #11 刺冠 -> skips to #15
    rows_ambig = [
        ("新手水母", "新手水母"),
        ("小评审", "小评审"),
        ("未知占位", ""),
        ("员工", "员工"),
    ]
    sigs5 = [_sig_for(i + 1) for i in range(len(rows_ambig))]
    h5 = _MockHarness(
        SessionConfig(
            npc_mode=NpcMode.AUTO_SWITCH,
            npc_targets=parse_npc_spec("11,15"),
            levels=[3],
            battles_per_stage=1,
        )
    )
    idx5 = 1
    entered5: List[Tuple[int, str, str]] = []
    for _ in range(100):
        _, ocr5 = rows_ambig[idx5]
        r5 = h5.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_LIST,
                raw_screen=MenuScreen.NPC_LIST,
                stable_frames=5,
                npc_name=ocr5,
                list_panel_sig=sigs5[idx5],
                list_max_unlocked_level=3,
            ),
            dt_ms=500,
        )
        if r5.acted:
            btns, hat = h5.presses[-1]
            if hat == int(Hat.UP):
                idx5 = max(0, idx5 - 1)
            elif hat == int(Hat.DOWN):
                idx5 = min(len(rows_ambig) - 1, idx5 + 1)
            elif btns == int(Btn.A):
                entered5.append((idx5, rows_ambig[idx5][0], h5.auto.active_npc_name))
                break
    assert entered5 == [(3, "员工", "员工")]

    # 6. Locked/unmet bounce-back after bracket-inferred enter logs '脉子' and skips to #9 评审 without looping
    sigs6 = [_sig_for(i + 1) for i in range(len(rows_down))]
    h6 = _MockHarness(
        SessionConfig(
            npc_mode=NpcMode.AUTO_SWITCH,
            npc_targets=parse_npc_spec("8,9"),
            levels=[3],
            battles_per_stage=1,
        )
    )
    idx6 = 1
    entered6: List[str] = []
    bounced_done = False
    for _ in range(120):
        _, ocr6 = rows_down[idx6]
        r6 = h6.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_LIST,
                raw_screen=MenuScreen.NPC_LIST,
                stable_frames=5,
                npc_name=ocr6,
                list_panel_sig=sigs6[idx6],
                list_max_unlocked_level=3,
            ),
            dt_ms=500,
        )
        if r6.acted:
            btns, hat = h6.presses[-1]
            if hat == int(Hat.UP):
                idx6 = max(0, idx6 - 1)
            elif hat == int(Hat.DOWN):
                idx6 = min(len(rows_down) - 1, idx6 + 1)
            elif btns == int(Btn.A):
                entered6.append(h6.auto.active_npc_name)
                if not bounced_done:
                    bounced_done = True
                    # Simulate Dojo staff unmet-NPC rejection dialog then bouncing back to NPC_LIST
                    h6.tick(
                        MenuDetectionResult(
                            screen=MenuScreen.NPC_DIALOG,
                            raw_screen=MenuScreen.NPC_DIALOG,
                            stable_frames=3,
                        ),
                        dt_ms=800,
                    )
                else:
                    break
    assert entered6 == ["脉子", "评审"]
    assert "脉子" in h6.auto.last_log or any(
        "脉子" in msg and "locked/unmet" in msg for msg in h6.logs
    )
