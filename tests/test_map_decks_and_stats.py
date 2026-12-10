"""Tests for per-map deck configuration, visual minimap recognition, and win-rate statistics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PC_DIR = _ROOT / "platform" / "pc"
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from hid_serial import Btn, Hat
from protocol import GamePhase, TableturfStatePacket
from vision.config import MapConfig, create_default_config
from vision.deck_config import (
    DeckMapConfig,
    format_deck_label,
    parse_map_decks_spec,
    parse_npc_decks_spec,
)
from vision.match_recorder import MatchAutoRecorder
from vision.menu_detector import (
    MatchOutcome,
    MenuDetectionResult,
    MenuDetector,
    MenuScreen,
    NpcTemplateLibrary,
    _ncc_mask_similarity,
)
from vision.result_npc_recognizer import ResultNpcMatch, ResultNpcRecognizer, ResultNpcVoter
from vision.session_automator import (
    NpcMode,
    NpcTarget,
    SessionAutomator,
    SessionConfig,
)
from vision.stage_catalog import StageCatalog, StageInfo, get_default_stage_catalog
from vision.winrate_stats import (
    MatchStatRecord,
    WinRateTracker,
    aggregate_records,
    append_match_record,
    filter_records,
    format_console_report,
    load_match_history,
    render_markdown_report,
)
from vision_extractor import (
    DeckSelectContextTracker,
    build_session_config,
    resolve_deck_config,
)
import winrate_stats as winrate_cli


def _hsv_bgr(h: int, s: int, v: int) -> Tuple[int, int, int]:
    px = np.array([[[h, s, v]]], dtype=np.uint8)
    bgr = cv2.cvtColor(px, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _make_deck_select_with_minimap(
    stage: StageInfo,
    *,
    deck_page: int = 0,
    deck_slot: int = 0,
) -> np.ndarray:
    """Build a synthetic 1080p DECK_SELECT frame containing a realistic bottom-left minimap."""
    frame = np.full((1080, 1920, 3), (65, 25, 45), dtype=np.uint8)
    violet = _hsv_bgr(130, 130, 175)
    cv2.rectangle(frame, (330, 65), (1860, 1015), violet, -1)

    # Bottom-left minimap card container & yellow checkmark
    cv2.rectangle(frame, (28, 740), (299, 1033), (83, 17, 38), -1)
    yel = _hsv_bgr(32, 220, 240)
    cv2.rectangle(frame, (55, 742), (108, 784), yel, -1)

    # Page indicator dots + squid cursor
    bright = (210, 140, 150)
    dim = (115, 45, 55)
    cv2.circle(frame, (754, 985), 9, bright if deck_page == 0 else dim, -1)
    cv2.circle(frame, (782, 985), 9, bright if deck_page == 1 else dim, -1)
    col = deck_slot // 8
    row = deck_slot % 8
    sq_x = 406 if col == 0 else 752
    sq_y = int(round(307 + row * 95.0))
    lime = _hsv_bgr(36, 220, 240)
    cv2.circle(frame, (sq_x, sq_y), 22, lime, -1)

    # Render realistic minimap centered at (162, 898) inside the left card
    rows, cols = stage.rows, stage.cols
    cell_px = max(7, min(12, int(min(170 // cols, 220 // rows))))
    mm_w = cols * cell_px
    mm_h = rows * cell_px
    ox = 162 - mm_w // 2
    oy = 898 - mm_h // 2

    # White/light-gray outer frame around playable bounding box
    cv2.rectangle(
        frame,
        (ox - 3, oy - 3),
        (ox + mm_w + 2, oy + mm_h + 2),
        (205, 205, 205),
        3,
    )

    cyan_bgr = _hsv_bgr(96, 210, 235)
    oran_bgr = _hsv_bgr(16, 220, 240)
    for r in range(rows):
        for c in range(cols):
            if not stage.playable_mask[r, c]:
                continue
            x0 = ox + c * cell_px
            y0 = oy + r * cell_px
            x1 = x0 + cell_px - 1
            y1 = y0 + cell_px - 1
            cv2.rectangle(frame, (x0, y0), (x1, y1), (150, 150, 150), -1)
            fill = (25, 26, 28)
            if stage.spawn_a_mask[r, c]:
                fill = oran_bgr
            elif stage.spawn_b_mask[r, c]:
                fill = cyan_bgr
            cv2.rectangle(frame, (x0 + 1, y0 + 1), (x1 - 1, y1 - 1), fill, -1)

    return frame


# ---------------------------------------------------------------------------
# 1. StageCatalog & Map/NPC/Minimap Recognition Tests
# ---------------------------------------------------------------------------


def test_stage_catalog_lookup_map_configs_and_npc_aliases() -> None:
    cat = get_default_stage_catalog()
    assert len(cat.stages) == 15
    assert len(cat.npcs) == 30

    # Multi-language / alias resolution
    for q in ("SmallSquare", "smallsquare", "小巧竞技场", "Box Seats", "box_seats"):
        st = cat.resolve_stage_name(q)
        assert st is not None and st.code_name == "SmallSquare"

    assert cat.resolve_stage_name("main_street").code_name == "Rectangle"
    assert cat.resolve_stage_name("thunder_point").code_name == "Zigzag"
    assert cat.resolve_stage_name("不存在的地图") is None
    assert cat.format_stage_label("WDiamond") == "双子岛 (WDiamond)"
    assert cat.format_stage_label("") == "未知地图"

    # NPC -> Stage resolution including template #10 alias ('竹英雄' -> '竹荚雄')
    assert cat.normalize_npc_name("竹英雄") == "竹荚雄"
    assert cat.resolve_npc_stage("竹英雄", 3).code_name == "SmallSquare"
    assert cat.resolve_npc_stage("竹荚雄", 1).code_name == "SmallSquare"
    assert cat.resolve_npc_stage("豆豆武器子", 3).code_name == "WDiamond"
    assert cat.resolve_npc_stage("丹尼", 2).code_name == "IShape"

    tmpl_lib = NpcTemplateLibrary.load(_PC_DIR / "configs" / "npc_templates.json")
    assert tmpl_lib.resolve_query_name("竹荚雄") == "竹荚雄"
    assert tmpl_lib.resolve_query_name("竹英雄") == "竹荚雄"

    # Match all local calibrated map_config_*.json files (including flipped Zigzag/SShape)
    configs_dir = _PC_DIR / "configs"
    expected_map_codes = {
        "map_config_main_street.json": "Rectangle",
        "map_config_thunder_point.json": "Zigzag",
        "map_config_box_seats.json": "SmallSquare",
        "map_config_square_squared.json": "Square",
        "map_config_lakefront_property.json": "CenterHole",
        "map_config_girder_for_battle.json": "IShape",
        "map_config_x_marks_the_garden.json": "Cross",
        "map_config_river_drift.json": "SShape",
        "map_config_double_gemini.json": "WDiamond",
    }
    for fname, expected_code in expected_map_codes.items():
        p = configs_dir / fname
        if p.is_file():
            cfg = MapConfig.load(p)
            st = cat.identify_map_config(cfg)
            assert st is not None and st.code_name == expected_code, fname


def test_deck_select_minimap_recognition() -> None:
    cat = get_default_stage_catalog()
    md = MenuDetector(debounce_frames=1, stage_catalog=cat)

    # 1. Real 1080p DECK_SELECT snapshot (if present)
    snap_deck = _ROOT / "debug_output" / "snap_20261120_001623_raw.png"
    if snap_deck.is_file():
        res = md.detect_once(cv2.imread(str(snap_deck)))
        assert res.screen == MenuScreen.DECK_SELECT
        assert res.deck_map_code == "Rectangle"
        assert res.deck_map_score >= 0.85

    # 2. Synthetic minimaps across diverse & confusable stages (esp. Square 15x15 vs SmallSquare 10x10)
    for code in ("SmallSquare", "Square", "CenterHole", "WDiamond", "ManySp", "Painted"):
        stage = cat.resolve_stage_name(code)
        assert stage is not None
        frame = _make_deck_select_with_minimap(stage, deck_page=0, deck_slot=2)
        res = md.detect_once(frame)
        assert res.screen == MenuScreen.DECK_SELECT
        assert res.deck_map_code == code, f"Expected {code}, got {res.deck_map_code!r} (score={res.deck_map_score:.3f})"

    # 3. Blank synthetic DECK_SELECT without minimap -> gracefully returns empty deck_map_code
    blank_deck = np.full((1080, 1920, 3), (65, 25, 45), dtype=np.uint8)
    cv2.rectangle(blank_deck, (330, 65), (1860, 1015), _hsv_bgr(130, 130, 175), -1)
    cv2.rectangle(blank_deck, (55, 742), (112, 788), _hsv_bgr(32, 220, 240), -1)
    res_blank = md.detect_once(blank_deck)
    assert res_blank.screen == MenuScreen.DECK_SELECT
    assert res_blank.deck_map_code == ""
    assert res_blank.deck_map_score == 0.0


# ---------------------------------------------------------------------------
# 2. DeckMapConfig & CLI Precedence Tests
# ---------------------------------------------------------------------------


def test_deck_map_config_load_save_parse_and_cli_precedence(tmp_path: Path) -> None:
    cat = get_default_stage_catalog()

    # Load JSON supporting both integer slots and {slot, name} objects + Chinese keys
    cfg_path = tmp_path / "decks.json"
    cfg_path.write_text(
        json.dumps(
            {
                "_comment": "test",
                "default_deck": 1,
                "deck_names": {"1": "通用最优", "3": "双子岛专精"},
                "map_decks": {
                    "小巧竞技场": {"slot": 2, "name": "小巧竞技场专精"},
                    "WDiamond": 3,
                    "Box Seats": 4,  # normalized to SmallSquare (overwrites or merges)
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = DeckMapConfig.load(cfg_path, catalog=cat)
    assert loaded.default_deck == 1
    assert loaded.get_deck_name(2) == "小巧竞技场专精"
    assert loaded.map_decks["WDiamond"] == 3
    assert loaded.resolve_deck("CenterHole", catalog=cat) == (1, "通用最优", "default")
    assert loaded.resolve_deck("WDiamond", catalog=cat) == (3, "双子岛专精", "map:WDiamond")

    # Roundtrip save -> load
    rt_path = loaded.save(tmp_path / "decks_rt.json")
    rt = DeckMapConfig.load(rt_path, catalog=cat)
    assert rt == loaded

    # CLI spec parser (Chinese + code + comma/semicolon + =/:)
    parsed = parse_map_decks_spec("小巧竞技场=2;双子岛:3,CenterHole=4", catalog=cat)
    assert parsed == {"SmallSquare": 2, "WDiamond": 3, "CenterHole": 4}

    with pytest.raises(ValueError):
        parse_map_decks_spec("SmallSquare=33", catalog=cat)
    with pytest.raises(ValueError):
        parse_map_decks_spec("SmallSquare_2", catalog=cat)

    # CLI precedence: --map-decks > --deck-config > --deck > default_deck
    ns = argparse.Namespace(
        npc_mode="auto-switch",
        max_battles=0,
        battles_per_stage=1,
        count_mode="battles",
        npc="",
        npc_list="1,2",
        levels="3",
        locked_level="climb",
        loop_npcs=False,
        deck=9,
        deck_config=str(cfg_path),
        map_decks="SmallSquare=5,Cross=6",
        hold_ms=48,
        release_ms=56,
    )
    resolved = resolve_deck_config(ns, catalog=cat)
    assert resolved.default_deck == 9  # --deck overrides JSON default_deck=1
    assert resolved.map_decks["SmallSquare"] == 5  # --map-decks overrides JSON
    assert resolved.map_decks["Cross"] == 6
    assert resolved.map_decks["WDiamond"] == 3  # preserved from JSON

    scfg = build_session_config(ns, stage_catalog=cat)
    assert scfg.deck_slot == 9
    assert scfg.map_decks["SmallSquare"] == 5
    assert scfg.resolve_deck_for_map("轻飘湖", catalog=cat)[0] == 9
    assert scfg.resolve_deck_for_map("小巧竞技场", catalog=cat)[0] == 5

    # Backward compatibility: Namespace without deck_config / map_decks attrs still works
    ns_legacy = argparse.Namespace(
        npc_mode="",
        max_battles=2,
        battles_per_stage=0,
        count_mode="battles",
        npc="",
        npc_list="",
        levels="",
        locked_level="climb",
        loop_npcs=False,
        deck=7,
        hold_ms=48,
        release_ms=56,
    )
    scfg_legacy = build_session_config(ns_legacy)
    assert scfg_legacy.deck_slot == 7


# ---------------------------------------------------------------------------
# 3. SessionAutomator Per-Map Deck Switching Tests
# ---------------------------------------------------------------------------


class _DeckSessionHarness:
    def __init__(self, cfg: SessionConfig) -> None:
        self.now_ms = 1000
        self.presses: List[Tuple[int, int]] = []
        self.logs: List[str] = []
        self.auto = SessionAutomator(
            cfg,
            push_btn=lambda b, h, _ho, _re: (self.presses.append((int(b), int(h))), True)[1],
            is_queue_empty=lambda: True,
            clear_queue=lambda: None,
            get_tick_ms=lambda: self.now_ms,
            on_log=self.logs.append,
        )
        self.blank = np.zeros((1080, 1920, 3), dtype=np.uint8)

    def tick(
        self,
        menu_res: MenuDetectionResult,
        phase: GamePhase = GamePhase.IDLE_OR_LOADING,
        dt_ms: int = 1200,
    ):
        self.now_ms += dt_ms
        return self.auto.step(self.blank, TableturfStatePacket(game_phase=phase), menu_res)


def _drive_deck_select(
    h: _DeckSessionHarness,
    *,
    init_page: int = 0,
    init_slot: int = 0,
    deck_map_code: str = "",
) -> Tuple[int, str]:
    page, slot = init_page, init_slot
    for _ in range(20):
        res = h.tick(
            MenuDetectionResult(
                screen=MenuScreen.DECK_SELECT,
                raw_screen=MenuScreen.DECK_SELECT,
                stable_frames=4,
                deck_page=page,
                deck_slot=slot,
                deck_map_code=deck_map_code,
            )
        )
        if not res.acted:
            continue
        btns, hat = h.presses[-1]
        if btns == int(Btn.R):
            page = 1
        elif btns == int(Btn.L):
            page = 0
        elif hat == int(Hat.RIGHT):
            slot = 8 + (slot % 8)
        elif hat == int(Hat.LEFT):
            slot = slot % 8
        elif hat == int(Hat.DOWN):
            slot = (slot // 8) * 8 + min(7, (slot % 8) + 1)
        elif hat == int(Hat.UP):
            slot = (slot // 8) * 8 + max(0, (slot % 8) - 1)
        elif btns == int(Btn.A):
            assert res.selected_deck_slot == (page * 16 + slot + 1)
            return res.selected_deck_slot, res.selected_deck_map
    raise AssertionError("DECK_SELECT did not confirm")


def test_session_per_map_deck_switching_auto_switch_minimap_and_rematch() -> None:
    cfg = SessionConfig(
        npc_mode=NpcMode.AUTO_SWITCH,
        levels=[3],
        battles_per_stage=1,
        deck_slot=1,
        map_decks={"SmallSquare": 2, "WDiamond": 3},
        deck_names={1: "通用最优", 2: "小巧竞技场专精", 3: "双子岛专精"},
    )
    h = _DeckSessionHarness(cfg)

    # 1. AUTO_SWITCH across 3 NPCs on Rectangle -> SmallSquare -> WDiamond
    def _sig_for(idx: int) -> np.ndarray:
        return np.random.default_rng(idx * 131 + 7).uniform(20.0, 220.0, (48, 48)).astype(np.float32)

    npc_schedule = [
        ("新手水母", _sig_for(1), 1, "Rectangle"),
        ("阿母", _sig_for(2), 2, "SmallSquare"),
        ("豆豆武器子", _sig_for(3), 3, "WDiamond"),
    ]
    chosen_slots: List[Tuple[str, int, str]] = []
    for idx, (npc_name, _, expected_slot, expected_map) in enumerate(npc_schedule):
        if idx > 0:
            # Post-cancel return to previous NPC's NPC_LEVEL_SELECT -> B to exit to NPC_LIST
            prev_name = npc_schedule[idx - 1][0]
            h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LEVEL_SELECT,
                    raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                    stable_frames=4,
                    npc_level=3,
                    max_unlocked_level=3,
                    level_focus="level_bar",
                    npc_name=prev_name,
                )
            )
            assert h.presses[-1] == (int(Btn.B), int(Hat.NEUTRAL))

            # NPC_LIST: step DOWN to next NPC, settle, then press A to enter
            prev_sig = npc_schedule[idx - 1][1]
            cur_sig = npc_schedule[idx][1]
            h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LIST,
                    raw_screen=MenuScreen.NPC_LIST,
                    stable_frames=5,
                    npc_name=prev_name,
                    list_panel_sig=prev_sig,
                    list_max_unlocked_level=3,
                )
            )
            assert h.presses[-1] == (int(Btn.NONE), int(Hat.DOWN))
            h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LIST,
                    raw_screen=MenuScreen.NPC_LIST,
                    stable_frames=5,
                    npc_name=npc_name,
                    list_panel_sig=cur_sig,
                    list_max_unlocked_level=3,
                ),
                dt_ms=100,
            )
            h.tick(
                MenuDetectionResult(
                    screen=MenuScreen.NPC_LIST,
                    raw_screen=MenuScreen.NPC_LIST,
                    stable_frames=6,
                    npc_name=npc_name,
                    list_panel_sig=cur_sig,
                    list_max_unlocked_level=3,
                ),
                dt_ms=1200,
            )
            assert h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

        # NPC_LEVEL_SELECT -> start battle
        h.tick(
            MenuDetectionResult(
                screen=MenuScreen.NPC_LEVEL_SELECT,
                raw_screen=MenuScreen.NPC_LEVEL_SELECT,
                stable_frames=4,
                npc_level=3,
                max_unlocked_level=3,
                level_focus="start_btn",
                npc_name=npc_name,
            )
        )
        assert h.presses[-1] == (int(Btn.A), int(Hat.NEUTRAL))

        # Game remembers last highlighted slot across matches, so start at slot 0 then previous slot
        init_sl = (chosen_slots[-1][1] - 1) if chosen_slots else 0
        sel_slot, sel_map = _drive_deck_select(h, init_page=0, init_slot=init_sl)
        chosen_slots.append((npc_name, sel_slot, sel_map))
        assert sel_slot == expected_slot
        assert sel_map == expected_map

        # HUD remains strictly ASCII even with Chinese deck/NPC names!
        hud = h.auto.get_hud_status(
            MenuDetectionResult(screen=MenuScreen.DECK_SELECT, deck_page=0, deck_slot=sel_slot - 1)
        )
        for k, v in hud.items():
            if isinstance(v, str):
                assert v.isascii(), f"HUD field {k} must be ASCII: {v!r}"

        # Finish battle -> continue(cancel) -> return to NPC_LEVEL_SELECT
        h.tick(MenuDetectionResult(), phase=GamePhase.TURN_HAND)
        r_res = h.tick(
            MenuDetectionResult(
                screen=MenuScreen.RESULT_SCORE,
                raw_screen=MenuScreen.RESULT_SCORE,
                stable_frames=3,
                match_outcome=MatchOutcome.WIN,
                result_ready=True,
            ),
            phase=GamePhase.RESULT_SKIP,
        )
        assert r_res.recorded_outcome == MatchOutcome.WIN
        h.tick(
            MenuDetectionResult(
                screen=MenuScreen.CONTINUE_DIALOG,
                raw_screen=MenuScreen.CONTINUE_DIALOG,
                stable_frames=4,
                continue_focus="cancel",
            )
        )

    assert chosen_slots == [
        ("新手水母", 1, "Rectangle"),
        ("阿母", 2, "SmallSquare"),
        ("豆豆武器子", 3, "WDiamond"),
    ]

    # 2. Starting directly on DECK_SELECT with visual minimap (no prior NPC menu visit)
    cfg_minimap = SessionConfig(
        npc_mode=NpcMode.REMATCH,
        deck_slot=1,
        map_decks={"SmallSquare": 2, "WDiamond": 19},
    )
    h2 = _DeckSessionHarness(cfg_minimap)
    sel2, map2 = _drive_deck_select(h2, init_page=0, init_slot=0, deck_map_code="SmallSquare")
    assert sel2 == 2 and map2 == "SmallSquare"

    # 3. REMATCH fallback via observe_battle_map when minimap wasn't detected
    h3 = _DeckSessionHarness(cfg_minimap)
    h3.auto.observe_battle(TableturfStatePacket(game_phase=GamePhase.TURN_HAND))
    h3.auto.observe_battle_map("双子岛")
    sel3, map3 = _drive_deck_select(h3, init_page=0, init_slot=0, deck_map_code="")
    assert sel3 == 19 and map3 == "WDiamond"


# ---------------------------------------------------------------------------
# 4. WinRateTracker, Aggregation, Exit Auto-Generation & CLI Tests
# ---------------------------------------------------------------------------


def test_winrate_tracker_dedup_stale_guard_and_exit_reports(tmp_path: Path) -> None:
    cat = get_default_stage_catalog()
    deck_cfg = DeckMapConfig(
        default_deck=1,
        map_decks={"SmallSquare": 2, "WDiamond": 3},
        deck_names={1: "通用最优", 2: "小巧竞技场专精", 3: "双子岛专精"},
    )

    # Prior historical session already exists in match_history.jsonl
    hist_path = tmp_path / "stats" / "match_history.jsonl"
    append_match_record(
        hist_path,
        MatchStatRecord(
            timestamp="2026-11-25T21:00:00",
            session_id="20261125_210000",
            outcome="LOSE",
            npc_name="丹尼",
            npc_level=3,
            map_code="IShape",
            map_name_zh="钢骨建筑",
            raw_map_name="auto_18x17_246c_fe56a7",
            deck_slot=1,
            deck_name="通用最优",
            duration_sec=110.0,
        ),
    )

    tracker = WinRateTracker(
        stats_dir=tmp_path / "stats",
        history_path=hist_path,
        deck_config=deck_cfg,
        catalog=cat,
        session_id="20261126_010000",
        default_deck_slot=1,
    )

    # Guard 1: Stale RESULT_SCORE on startup before any match activity MUST be ignored
    assert tracker.record_result("WIN") is None
    assert len(tracker.session_records) == 0

    # Guard 2: If exit happens with 0 completed matches, generate_exit_reports() creates no clutter files
    assert tracker.generate_exit_reports() is None
    assert not (tmp_path / "stats" / "winrate_report_latest.md").exists()

    # Match 1: 丹尼 Lv.3 (IShape) with Deck #1 -> WIN (plus duplicate RESULT_SCORE ignored!)
    tracker.on_npc_list("丹尼")
    tracker.set_lobby_context(npc_name="丹尼", npc_level=3)
    tracker.set_deck_context(deck_slot=1)
    ishape_cfg = MapConfig.load(_PC_DIR / "configs" / "map_config_girder_for_battle.json")
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.MULLIGAN, turn_left=12),
        ishape_cfg,
        now=100.0,
    )
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        ishape_cfg,
        map_confirmed=True,
        now=105.0,
    )
    rec1 = tracker.record_result("WIN", now=220.0)
    assert rec1 is not None
    assert rec1.npc_name == "丹尼" and rec1.npc_level == 3
    assert rec1.map_code == "IShape" and rec1.map_name_zh == "钢骨建筑"
    assert rec1.deck_slot == 1 and rec1.deck_name == "通用最优"
    assert rec1.duration_sec == pytest.approx(120.0, abs=0.1)
    assert tracker.record_result("WIN", now=221.0) is None  # Deduped!

    # Match 2: 竹英雄 (normalized -> 竹荚雄, SmallSquare) with Deck #2 -> DRAW
    tracker.on_npc_list("竹英雄")
    tracker.set_lobby_context(npc_name="竹英雄", npc_level=3)
    tracker.set_deck_context(deck_slot=2)
    small_cfg = create_default_config("default")
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        small_cfg,
        map_confirmed=False,  # map falls back cleanly to NPC -> SmallSquare!
        now=300.0,
    )
    rec2 = tracker.record_result("DRAW", now=390.0)
    assert rec2 is not None
    assert rec2.npc_name == "竹荚雄"
    assert rec2.map_code == "SmallSquare"
    assert rec2.deck_slot == 2 and rec2.deck_name == "小巧竞技场专精"

    # Match 3: 豆豆武器子 (WDiamond via DECK_SELECT minimap) with Deck #3 -> LOSE
    tracker.on_npc_list("豆豆武器子")
    tracker.set_lobby_context(npc_name="豆豆武器子", npc_level=2, map_code="WDiamond")
    tracker.set_deck_context(deck_slot=3)
    rec3 = tracker.record_result("LOSE", now=450.0)
    assert rec3 is not None
    assert rec3.map_code == "WDiamond" and rec3.deck_slot == 3

    # Generate exit reports and inspect all artifacts
    paths = tracker.generate_exit_reports()
    assert paths is not None
    assert paths["session_md"].is_file()
    assert paths["latest_md"].is_file()
    assert paths["latest_csv"].is_file()
    assert paths["history_jsonl"].is_file()

    md_text = paths["latest_md"].read_text(encoding="utf-8")
    assert "本次运行胜率统计" in md_text
    assert "历史累计胜率统计" in md_text  # Includes prior session's record too!
    assert "丹尼" in md_text and "竹荚雄" in md_text and "小巧竞技场 (SmallSquare)" in md_text
    assert "Deck #2 (小巧竞技场专精)" in md_text

    # CSV has UTF-8 BOM and cumulative rows (4 total matches: 1 prior + 3 session)
    raw_csv_bytes = paths["latest_csv"].read_bytes()
    assert raw_csv_bytes.startswith(b"\xef\xbb\xbf")
    with paths["latest_csv"].open("r", encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))
    overall_row = next(r for r in csv_rows if r["dimension"] == "overall")
    assert overall_row["total"] == "4"
    assert overall_row["wins"] == "1"
    assert overall_row["losses"] == "2"
    assert overall_row["draws"] == "1"
    assert overall_row["win_rate_pct"] == "25.00"


def test_winrate_aggregation_filtering_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cat = get_default_stage_catalog()
    hist_path = tmp_path / "match_history.jsonl"

    sample_records = [
        MatchStatRecord("2026-11-25T10:00:00", "s1", "WIN", "丹尼", 3, "IShape", "钢骨建筑", "IShape", 1, "通用"),
        MatchStatRecord("2026-11-25T10:05:00", "s1", "LOSE", "丹尼", 3, "IShape", "钢骨建筑", "IShape", 1, "通用"),
        MatchStatRecord("2026-11-26T01:00:00", "s2", "WIN", "阿母", 3, "SmallSquare", "小巧竞技场", "SmallSquare", 2, "小图专精"),
        MatchStatRecord("2026-11-26T01:05:00", "s2", "WIN", "阿母", 3, "SmallSquare", "小巧竞技场", "SmallSquare", 2, "小图专精"),
        MatchStatRecord("2026-11-26T01:10:00", "s2", "DRAW", "小评审", 2, "WDiamond", "双子岛", "WDiamond", 1, ""),
    ]
    for rec in sample_records:
        append_match_record(hist_path, rec)
    loaded = load_match_history(hist_path)
    assert len(loaded) == 5

    # Aggregation math across NPC, Map, Deck, Map x Deck
    by_npc = {r.key: r for r in aggregate_records(loaded, "npc", catalog=cat)}
    assert by_npc["丹尼"].total == 2 and by_npc["丹尼"].wins == 1 and by_npc["丹尼"].win_rate == pytest.approx(50.0)
    assert by_npc["阿母"].total == 2 and by_npc["阿母"].wins == 2 and by_npc["阿母"].win_rate == pytest.approx(100.0)
    assert by_npc["小评审"].draws == 1 and by_npc["小评审"].win_rate == pytest.approx(0.0)

    by_map = {r.key: r for r in aggregate_records(loaded, "map", catalog=cat)}
    assert by_map["SmallSquare"].total == 2 and by_map["SmallSquare"].win_rate == pytest.approx(100.0)

    # Deck slot #1 inherits friendly name "通用" even for record 5 with blank deck_name
    by_deck = {r.key: r for r in aggregate_records(loaded, "deck", catalog=cat)}
    assert by_deck["slot:1"].total == 3 and by_deck["slot:1"].wins == 1
    assert by_deck["slot:1"].label == format_deck_label(1, "通用")
    assert by_deck["slot:2"].total == 2 and by_deck["slot:2"].wins == 2

    # Filtering by map Chinese name, deck slot, level, since, latest-session
    assert len(filter_records(loaded, map_query="小巧竞技场", catalog=cat)) == 2
    assert len(filter_records(loaded, deck="1", catalog=cat)) == 3
    assert len(filter_records(loaded, npc="丹尼", level=3, catalog=cat)) == 2
    assert len(filter_records(loaded, since="2026-11-26", catalog=cat)) == 3

    # CLI execution: --by npc / --by map / --by deck + exports
    export_md = tmp_path / "cli_report.md"
    export_csv = tmp_path / "cli_report.csv"
    rc = winrate_cli.main(
        [
            "--history",
            str(hist_path),
            "--by",
            "deck",
            "--latest-session",
            "--sort",
            "winrate",
            "--export-md",
            str(export_md),
            "--export-csv",
            str(export_csv),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "按卡组胜率统计" in out
    assert "Deck #2 (小图专精)" in out
    assert "100.0%" in out
    assert export_md.is_file() and export_csv.is_file()
    md_out = export_md.read_text(encoding="utf-8")
    assert "本次运行胜率统计" in md_out
    assert "历史累计胜率统计" in md_out

    # Console report covers all dimensions cleanly
    full_console = format_console_report(loaded, by="all", catalog=cat)
    assert "按 NPC 胜率统计" in full_console
    assert "按地图胜率统计" in full_console
    assert "按卡组胜率统计" in full_console
    assert "按地图×卡组胜率统计" in full_console


# ---------------------------------------------------------------------------
# 5. Real-Machine Bug Regressions (Minimap Priority, Post-A Bounce, NPC Guard, CenterHole)
# ---------------------------------------------------------------------------


def test_real_machine_regressions_minimap_priority_bounce_and_npc_guard(
    tmp_path: Path,
) -> None:
    cat = get_default_stage_catalog()

    # Regression 1: Live DECK_SELECT minimap (WDiamond -> slot 4) MUST beat false/stale NPC ('竹英雄' -> SmallSquare -> slot 7)
    cfg = SessionConfig(
        npc_mode=NpcMode.AUTO_SWITCH,
        levels=[3],
        battles_per_stage=1,
        deck_slot=2,
        map_decks={"WDiamond": 4, "SmallSquare": 7, "Cross": 6},
    )
    h = _DeckSessionHarness(cfg)
    # Simulate entering an opponent whose NPC header false-matched '竹英雄'
    h.tick(
        MenuDetectionResult(
            screen=MenuScreen.NPC_LEVEL_SELECT,
            raw_screen=MenuScreen.NPC_LEVEL_SELECT,
            stable_frames=4,
            npc_level=3,
            max_unlocked_level=3,
            level_focus="start_btn",
            npc_name="竹英雄",
        )
    )
    assert h.auto._npc_from_dojo_fresh is True
    assert h.auto._current_npc_name == "竹英雄"

    # DECK_SELECT shows live WDiamond minimap -> MUST select slot 4 (NOT slot 7!)
    sel_slot, sel_map = _drive_deck_select(
        h, init_page=0, init_slot=0, deck_map_code="WDiamond"
    )
    assert sel_slot == 4
    assert sel_map == "WDiamond"

    # Regression 2: Post-A squid bounce lock + 3-frame manual debounce
    ctx_trk = DeckSelectContextTracker(debounce_frames=3)
    # 2 frames at slot 1 -> not emitted yet; 3rd frame emits 1 (1-based)
    for expected in (None, None, 1):
        obs = ctx_trk.update_menu(
            MenuDetectionResult(
                screen=MenuScreen.DECK_SELECT,
                raw_screen=MenuScreen.DECK_SELECT,
                deck_page=0,
                deck_slot=0,
            )
        )
        assert obs == expected

    # SessionAutomator confirms slot 4 -> subsequent bounce frames showing slot 3 (0-based 2) MUST be ignored!
    ctx_trk.confirm(4)
    for _ in range(4):
        assert (
            ctx_trk.update_menu(
                MenuDetectionResult(
                    screen=MenuScreen.DECK_SELECT,
                    raw_screen=MenuScreen.DECK_SELECT,
                    deck_page=0,
                    deck_slot=2,
                )
            )
            is None
        )
    # Leaving DECK_SELECT unlocks for the next match
    assert ctx_trk.update_menu(MenuDetectionResult(screen=MenuScreen.NONE)) is None
    assert ctx_trk.deck_confirmed_this_select is False

    # Regression 3: WinRateTracker clears stale NPC on empty NPC_LIST, rejects contradictory NPC,
    # and auto-infers unique-NPC stages (e.g. IShape -> 丹尼) while leaving multi-NPC stages blank
    tracker = WinRateTracker(
        stats_dir=tmp_path / "stats",
        deck_config=DeckMapConfig(default_deck=2, map_decks={"WDiamond": 4}),
        catalog=cat,
        session_id="20261126_095000",
        default_deck_slot=2,
    )
    tracker.on_npc_list("花笠")
    tracker.set_lobby_context(npc_name="花笠", npc_level=3)
    # Moving to an unregistered NPC clears previous stale NPC & level
    tracker.on_npc_list("")
    assert tracker._pending_npc_name == ""
    assert tracker._pending_npc_level == 0

    # Even if a contradictory NPC name ('竹荚雄') leaked in before WDiamond battle, record_result clears it!
    tracker.set_lobby_context(npc_name="竹荚雄", npc_level=3, map_code="WDiamond")
    tracker.set_deck_context(deck_slot=4)
    wd_cfg = MapConfig.load(_PC_DIR / "configs" / "map_config_double_gemini.json")
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        wd_cfg,
        map_confirmed=True,
    )
    rec_wd = tracker.record_result("WIN")
    assert rec_wd is not None
    assert rec_wd.map_code == "WDiamond"
    assert rec_wd.npc_name == ""  # WDiamond has 2 NPCs and '竹荚雄' contradicted it -> cleared!
    assert rec_wd.deck_slot == 4

    # Unique-NPC stage IShape with empty npc_name auto-infers '丹尼'
    tracker.on_npc_list("")
    tracker.set_deck_context(deck_slot=2)
    ishape_cfg = MapConfig.load(_PC_DIR / "configs" / "map_config_girder_for_battle.json")
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        ishape_cfg,
        map_confirmed=True,
    )
    rec_is = tracker.record_result("WIN")
    assert rec_is is not None
    assert rec_is.map_code == "IShape"
    assert rec_is.npc_name == "丹尼"

    # Regression 4: CenterHole with 2px white inner-hole border + Gaussian blur still separates from Square/SmallSquare
    center_hole = cat.resolve_stage_name("CenterHole")
    assert center_hole is not None
    ch_frame = _make_deck_select_with_minimap(center_hole, deck_page=0, deck_slot=2)
    # Add realistic 2px light-gray border inside the 4x4 center hole and apply capture blur
    ch_roi = ch_frame[750:1030, 52:256].copy()
    cv2.rectangle(ch_roi, (92, 128), (128, 164), (195, 195, 195), 2)
    ch_frame[750:1030, 52:256] = cv2.GaussianBlur(ch_roi, (3, 3), 0.8)
    hit_ch, sc_ch = cat.identify_deck_select_minimap(ch_frame)
    assert hit_ch is not None and hit_ch.code_name == "CenterHole", f"got {hit_ch} ({sc_ch:.3f})"

    snap_deck = _ROOT / "debug_output" / "snap_20261120_001623_raw.png"
    if snap_deck.is_file():
        hit_rect, sc_rect = cat.identify_deck_select_minimap(cv2.imread(str(snap_deck)))
        assert hit_rect is not None and hit_rect.code_name == "Rectangle" and sc_rect >= 0.85


# ---------------------------------------------------------------------------
# 6. Unknown-NPC Fixes: Phantom _in_match Guard & RESULT_SCORE Recognition
# ---------------------------------------------------------------------------


def _make_synthetic_result_nameplate_frame(rec: ResultNpcRecognizer, name: str) -> np.ndarray:
    """Build a synthetic 1080p RESULT_SCORE banner containing the white opponent nameplate."""
    frame = np.full((1080, 1920, 3), (30, 32, 36), dtype=np.uint8)
    # Gray top-left opponent banner (x=98..656, y=205..280)
    cv2.rectangle(frame, (98, 205), (656, 280), (92, 92, 92), -1)

    char_w, char_h, gap = 42, 42, 5
    total_w = len(name) * char_w + max(0, len(name) - 1) * gap
    x0 = 378 - total_w // 2
    y0 = 226
    for i, ch in enumerate(name):
        g = rec.glyphs[ch]
        rs = cv2.resize(g, (char_w, char_h), interpolation=cv2.INTER_AREA)
        cx = x0 + i * (char_w + gap)
        roi = frame[y0 : y0 + char_h, cx : cx + char_w]
        roi[rs > 110] = (245, 245, 245)
    frame[205:280, 98:560] = cv2.GaussianBlur(frame[205:280, 98:560], (3, 3), 0.7)
    return frame


def test_stage_catalog_employee_alias_and_all_30_npcs() -> None:
    cat = get_default_stage_catalog()

    # Mother appears as '员工' in Simplified Chinese Dojo & RESULT_SCORE, while '阿母' stays intact
    assert cat.normalize_npc_name("阿母") == "阿母"
    assert cat.normalize_npc_name("员工") == "员工"
    assert cat.resolve_npc_stage("员工", 3).code_name == "SmallSquare"
    assert cat.resolve_npc_stage("阿母", 3).code_name == "SmallSquare"
    assert cat.stage_npc_names("SmallSquare") == ["员工", "竹荚雄"]

    all_disp = cat.all_npc_display_names()
    assert len(all_disp) == 30
    assert "员工" in all_disp
    assert "阿母" not in all_disp
    for name in all_disp:
        assert cat.resolve_npc_stage(name, 3) is not None, f"Failed stage lookup for {name}"


def test_winrate_tracker_phantom_in_match_and_result_npc_attribution(tmp_path: Path) -> None:
    cat = get_default_stage_catalog()
    deck_cfg = DeckMapConfig(default_deck=2, map_decks={"SmallSquare": 7})
    tracker = WinRateTracker(
        stats_dir=tmp_path / "stats",
        deck_config=deck_cfg,
        catalog=cat,
        session_id="20261126_173000",
        default_deck_slot=2,
    )

    rect_cfg = MapConfig.load(_PC_DIR / "configs" / "map_config_main_street.json")
    zigzag_cfg = MapConfig.load(_PC_DIR / "configs" / "map_config_thunder_point.json")
    small_cfg = MapConfig.load(_PC_DIR / "configs" / "map_config_box_seats.json")
    square_cfg = create_default_config("default")

    # 1. Phantom _in_match regression:
    #    Match #1 on 新手水母 finishes; before visiting the next opponent, a transient
    #    1-frame false MULLIGAN leaks while _pending_npc_name still says '新手水母'.
    #    Then on_npc_list('独当一面水母') -> set_lobby_context -> set_deck_context -> battle
    #    MUST clear phantom _in_match so Match #1 with 独当一面水母 keeps its real name!
    tracker.on_npc_list("新手水母")
    tracker.set_lobby_context(npc_name="新手水母", npc_level=3)
    tracker.set_deck_context(deck_slot=2)
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        rect_cfg,
        map_confirmed=True,
        now=10.0,
    )
    r_prev = tracker.record_result("WIN", now=50.0)
    assert r_prev is not None and r_prev.npc_name == "新手水母"

    # Transient false battle frame during exit fade before NPC_LIST!
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.MULLIGAN, turn_left=12),
        rect_cfg,
        map_confirmed=False,
        now=55.0,
    )
    assert tracker._in_match is True and tracker._cur_npc_name == "新手水母"

    # Out-of-battle lobby transitions MUST reset phantom _in_match
    tracker.on_npc_list("独当一面水母")
    assert tracker._in_match is False
    tracker.set_lobby_context(npc_name="独当一面水母", npc_level=3)
    tracker.set_deck_context(deck_slot=2)
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.MULLIGAN, turn_left=12),
        zigzag_cfg,
        map_confirmed=False,
        now=60.0,
    )
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        zigzag_cfg,
        map_confirmed=True,
        now=65.0,
    )
    r_next = tracker.record_result("WIN", now=100.0)
    assert r_next is not None
    assert r_next.npc_name == "独当一面水母"
    assert r_next.npc_level == 3
    assert r_next.map_code == "Zigzag"

    # 2. Unregistered NPC ('员工' not in npc_templates.json) attributed via RESULT_SCORE nameplate
    tracker.on_npc_list("")
    tracker.set_lobby_context(npc_name="", npc_level=3, map_code="SmallSquare")
    tracker.set_deck_context(deck_slot=7)
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        small_cfg,
        map_confirmed=True,
        now=120.0,
    )
    r_emp = tracker.record_result("LOSE", now=160.0, result_npc_name="员工")
    assert r_emp is not None
    assert r_emp.npc_name == "员工"
    assert r_emp.map_code == "SmallSquare"
    assert r_emp.deck_slot == 7

    # 3. Contradictory result_npc_name against verified map is rejected cleanly
    tracker.on_npc_list("")
    tracker.set_deck_context(deck_slot=7)
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        small_cfg,
        map_confirmed=True,
        now=170.0,
    )
    r_bad = tracker.record_result("LOSE", now=200.0, result_npc_name="花笠")
    assert r_bad is not None
    assert r_bad.map_code == "SmallSquare"
    assert r_bad.npc_name == ""

    # 4. Mid-battle start with unconfirmed default map infers both NPC & canonical stage
    #    and carries inferred NPC into subsequent REMATCH unless overridden or left via NPC_LIST
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=10),
        square_cfg,
        map_confirmed=False,
        now=210.0,
    )
    r_mid = tracker.record_result("WIN", now=250.0, result_npc_name="椰子蟹先生")
    assert r_mid is not None
    assert r_mid.npc_name == "椰子蟹先生"
    assert r_mid.map_code == "Square"
    assert r_mid.map_name_zh == "正方广场"

    # Consecutive REMATCH on Square where WIN! confetti obscures nameplate -> keeps '椰子蟹先生'!
    real_square_cfg = MapConfig.load(_PC_DIR / "configs" / "map_config_square_squared.json")
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        real_square_cfg,
        map_confirmed=True,
        now=260.0,
    )
    r_rematch = tracker.record_result("WIN", now=300.0, result_npc_name="")
    assert r_rematch is not None
    assert r_rematch.npc_name == "椰子蟹先生"

    # Even if previous match was inferred, a direct RESULT_SCORE recognition on same map overrides it cleanly
    tracker.on_battle_frame(
        TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
        real_square_cfg,
        map_confirmed=True,
        now=310.0,
    )
    r_override = tracker.record_result("WIN", now=350.0, result_npc_name="花笠")
    assert r_override is not None
    assert r_override.npc_name == "花笠"

    # Visiting NPC_LIST clears inferred REMATCH NPC
    tracker.on_npc_list("")
    assert tracker._pending_npc_name == ""

    # 5. MatchAutoRecorder phantom pre-play sync + RESULT_SCORE npc_name enrichment in meta.json
    rec_root = tmp_path / "matches"
    with MatchAutoRecorder(save_root=rec_root, cache_dir=tmp_path / "rec_cache") as rec:
        # Phantom MULLIGAN before DECK_SELECT updates npc/deck metadata
        rec.set_match_context(npc_name="新手水母", npc_level=3, deck_slot=2)
        rec.on_frame(
            TableturfStatePacket(game_phase=GamePhase.MULLIGAN, turn_left=12),
            map_name="SmallSquare",
            now=1.0,
        )
        assert rec.npc_name == "新手水母"
        rec.set_match_context(clear_npc=True, deck_slot=7, deck_name="小图")
        assert rec.npc_name == "" and rec.deck_slot == 7

        rec.on_frame(
            TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12),
            map_name="SmallSquare",
            now=2.0,
        )
        rec.on_match_result("WIN", result_ready=True, npc_name="员工")
        saved_dir = rec.save_current_match(reason="manual")
        assert saved_dir is not None
        meta = json.loads((saved_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["npc_name"] == "员工"
        assert meta["deck_slot"] == 7


def test_result_npc_recognizer_synthetic_and_real_captures() -> None:
    cat = get_default_stage_catalog()
    rec = ResultNpcRecognizer.load(catalog=cat)
    assert len(rec.glyphs) == 54

    # 1. Synthetic 1080p RESULT_SCORE nameplates across ALL 30 official NPCs (CI-safe)
    for npc in cat.npcs:
        name = cat.npc_display_name(npc)
        stage_code = npc.maps[-1] if npc.maps else ""
        frame = _make_synthetic_result_nameplate_frame(rec, name)
        m_st = rec.recognize(frame, stage_code=stage_code)
        m_all = rec.recognize(frame, stage_code="")
        assert m_st.npc_name == name, f"stage={stage_code} got {m_st}"
        assert m_all.npc_name == name, f"unconstrained got {m_all}"

        # Detached bright white confetti inside ROI must not break recognition
        confetti_frame = frame.copy()
        cv2.rectangle(confetti_frame, (145, 222), (160, 238), (246, 246, 246), -1)
        cv2.rectangle(confetti_frame, (520, 225), (534, 241), (246, 246, 246), -1)
        m_conf = rec.recognize(confetti_frame, stage_code="")
        assert m_conf.npc_name == name, f"confetti test {name}: got {m_conf}"

    # Blank/dark screen must reject cleanly
    dark = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert rec.recognize(dark, stage_code="SmallSquare").npc_name == ""

    # Multi-frame ResultNpcVoter recovers true NPC across occluded + clean frames
    voter = ResultNpcVoter()
    voter.observe(ResultNpcMatch())
    voter.observe(ResultNpcMatch(npc_name="模仿水母", score=0.61, margin=0.14))
    voter.observe(ResultNpcMatch())
    assert voter.observations_count == 3
    assert voter.best_npc_name() == "模仿水母"
    voter.reset()
    assert voter.observations_count == 0
    assert voter.best_npc_name() == ""

    # 2. Real Switch RESULT_SCORE captures on disk (WIN + all recorded LOSE matches)
    win_snap = _ROOT / "debug_output" / "snap_20261120_000910_raw.png"
    if win_snap.is_file():
        win_img = cv2.imread(str(win_snap))
        assert rec.recognize(win_img, stage_code="Rectangle").npc_name == "新手水母"
        assert rec.recognize(win_img, stage_code="").npc_name == "新手水母"

    expected_real_matches: Dict[str, Tuple[str, str]] = {
        "match_20261126_112143_thunder_point_LOSE": ("螺螺", "Zigzag"),
        "match_20261126_113657_auto_15x15_225c_eef899_LOSE": ("花笠", "Square"),
        "match_20261126_113919_auto_15x15_225c_eef899_LOSE": ("花笠", "Square"),
        "match_20261126_115139_auto_15x15_225c_eef899_LOSE": ("椰子蟹先生", "Square"),
        "match_20261126_115632_auto_15x15_225c_eef899_LOSE": ("椰子蟹先生", "Square"),
        "match_20261126_121903_auto_23x19_245c_0b1f69_LOSE": ("评审", "Cross"),
        "match_20261126_122124_auto_23x19_245c_0b1f69_LOSE": ("评审", "Cross"),
        "match_20261126_123616_auto_25x17_249c_0fdb02_LOSE": ("小评审", "WDiamond"),
        "match_20261126_125838_auto_10x10_100c_72d1c2_LOSE": ("员工", "SmallSquare"),
        "match_20261126_130904_auto_10x10_100c_72d1c2_LOSE": ("员工", "SmallSquare"),
        "match_20261126_131137_auto_10x10_100c_72d1c2_LOSE": ("员工", "SmallSquare"),
        "match_20261126_131410_auto_10x10_100c_72d1c2_LOSE": ("员工", "SmallSquare"),
        "match_20261126_131635_auto_10x10_100c_72d1c2_LOSE": ("员工", "SmallSquare"),
        "match_20261126_131906_auto_10x10_100c_72d1c2_LOSE": ("员工", "SmallSquare"),
        "match_20261126_132637_auto_10x10_100c_72d1c2_LOSE": ("员工", "SmallSquare"),
        "match_20261126_132905_auto_10x10_100c_72d1c2_LOSE": ("员工", "SmallSquare"),
        "match_20261126_133657_main_street_LOSE": ("模仿水母", "Rectangle"),
        "match_20261126_134419_main_street_LOSE": ("模仿水母", "Rectangle"),
        "match_20261126_134642_main_street_LOSE": ("模仿水母", "Rectangle"),
        "match_20261126_143921_auto_10x10_100c_72d1c2_LOSE": ("竹荚雄", "SmallSquare"),
        "match_20261126_150436_auto_18x17_246c_fe56a7_LOSE": ("丹尼", "IShape"),
        "match_20261126_155455_thunder_point_LOSE": ("螺螺", "Zigzag"),
        "match_20261126_162552_auto_15x15_225c_eef899_LOSE": ("椰子蟹先生", "Square"),
        "match_20261126_163617_auto_16x16_240c_4ce1cb_LOSE": ("脉子", "CenterHole"),
        "match_20261126_170513_auto_25x17_249c_0fdb02_LOSE": ("小评审", "WDiamond"),
        "match_20261127_013547_auto_25x17_245c_b922c0_LOSE": ("小葵", "SShape"),
        "match_20261127_005840_main_street_LOSE": ("模仿水母", "Rectangle"),
        "match_20261127_083124_auto_10x10_100c_72d1c2_LOSE": ("竹荚雄", "SmallSquare"),
    }
    for dir_name, (exp_npc, exp_stage) in expected_real_matches.items():
        kf = _ROOT / "debug_output" / "matches" / dir_name / "keyframes" / "result_lose_raw.png"
        if kf.is_file():
            img = cv2.imread(str(kf))
            m_st = rec.recognize(img, stage_code=exp_stage)
            m_all = rec.recognize(img, stage_code="")
            assert m_st.npc_name == exp_npc, f"{dir_name} stage={exp_stage}: {m_st}"
            assert m_all.npc_name == exp_npc, f"{dir_name} unconstrained: {m_all}"


def _draw_dojo_banner_name(
    frame: np.ndarray,
    rec: ResultNpcRecognizer,
    name: str,
    box_1080: Tuple[int, int, int, int],
    rot_deg: float,
) -> None:
    """Render a synthetic tilted Dojo header nameplate inside box_1080."""
    x1, y1, x2, y2 = box_1080
    bw, bh = x2 - x1, y2 - y1
    canvas = np.full((bh, bw, 3), (22, 22, 24), dtype=np.uint8)
    char_w, char_h, pitch = 30, 36, 30
    total_w = len(name) * pitch
    ox = (bw - total_w) // 2
    oy = (bh - char_h) // 2
    for idx, ch in enumerate(name):
        g = rec.glyphs[ch]
        rs = cv2.resize(g, (char_w, char_h), interpolation=cv2.INTER_AREA)
        cx = ox + idx * pitch
        patch = canvas[oy : oy + char_h, cx : cx + char_w]
        patch[rs > 110] = (245, 245, 245)
    # Apply the inverse game tilt so MenuDetector's deskew aligns it horizontally
    mat = cv2.getRotationMatrix2D((bw * 0.5, bh * 0.5), -rot_deg, 1.0)
    tilted = cv2.warpAffine(canvas, mat, (bw, bh), borderValue=(22, 22, 24))
    frame[y1:y2, x1:x2] = tilted


def test_stage_catalog_30_npcs_queries_and_dojo_banner_recognition() -> None:
    cat = get_default_stage_catalog()
    rec = ResultNpcRecognizer.load(catalog=cat)
    lib = NpcTemplateLibrary.load(_PC_DIR / "configs" / "npc_templates.json")

    official = cat.official_npc_catalog()
    assert len(official) == 30
    assert [item["index"] for item in official] == list(range(1, 31))
    assert cat.resolve_npc_query("竹英雄") == "竹荚雄"
    assert cat.resolve_npc_query("竹荚雄") == "竹荚雄"
    assert cat.resolve_npc_query("阿母") == "员工"
    assert cat.resolve_npc_query("员工") == "员工"
    assert cat.resolve_npc_query("模仿") == "模仿水母"
    assert cat.resolve_npc_query("豆豆") == "豆豆武器子"
    assert cat.resolve_npc_query("Clone Jelly") == "模仿水母"

    # Cross-pair NCC on npc_templates.json stays strictly below false-match threshold 0.85
    for i, a in enumerate(lib.entries):
        for j, b in enumerate(lib.entries):
            if j > i:
                assert _ncc_mask_similarity(a.mask, b.mask) < 0.85, f"{a.name} vs {b.name}"

    # MenuDetector recognizes unregistered official NPCs on tilted NPC_LIST (-4.5°) and NPC_LEVEL_SELECT (+1.4°)
    md = MenuDetector(debounce_frames=1, npc_library=lib, stage_catalog=cat, nameplate_recognizer=rec)
    for npc_name in ("模仿水母", "员工", "小萤", "椰子蟹先生", "脉子", "刺冠"):
        # Synthetic NPC_LIST frame
        list_f = np.full((1080, 1920, 3), (80, 190, 220), dtype=np.uint8)
        px_mag = cv2.cvtColor(np.array([[[150, 190, 210]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
        cv2.rectangle(list_f, (1335, 30), (1900, 92), (18, 18, 20), -1)
        cv2.rectangle(list_f, (1355, 42), (1475, 80), (int(px_mag[0]), int(px_mag[1]), int(px_mag[2])), -1)
        cv2.rectangle(list_f, (45, 978), (245, 1044), (92, 92, 92), -1)
        cv2.rectangle(list_f, (1640, 978), (1870, 1044), (92, 92, 92), -1)
        cv2.rectangle(list_f, (760, 225), (1305, 840), (20, 20, 22), -1)
        cv2.rectangle(list_f, (1340, 305), (1755, 735), (22, 22, 24), -1)
        _draw_dojo_banner_name(list_f, rec, npc_name, lib.LIST_HEADER_BOX, lib.LIST_HEADER_ROT)
        res_list = md.detect_once(list_f)
        assert res_list.screen == MenuScreen.NPC_LIST
        assert res_list.npc_name == npc_name, f"NPC_LIST failed for {npc_name}: {res_list}"

        # Synthetic NPC_LEVEL_SELECT frame
        lvl_f = np.full((1080, 1920, 3), (60, 40, 70), dtype=np.uint8)
        cv2.rectangle(lvl_f, (1335, 30), (1900, 92), (18, 18, 20), -1)
        cv2.rectangle(lvl_f, (1355, 42), (1475, 80), (int(px_mag[0]), int(px_mag[1]), int(px_mag[2])), -1)
        cv2.rectangle(lvl_f, (45, 978), (245, 1044), (92, 92, 92), -1)
        cv2.rectangle(lvl_f, (175, 385), (565, 820), (22, 22, 24), -1)
        cv2.rectangle(lvl_f, (1265, 410), (1755, 725), (20, 20, 22), -1)
        purp_bar = _hsv_bgr(140, 180, 190)
        cv2.rectangle(lvl_f, (1345, 462), (1665, 518), purp_bar, -1)
        cv2.rectangle(lvl_f, (1405, 632), (1620, 712), _hsv_bgr(36, 215, 240), -1)
        _draw_dojo_banner_name(lvl_f, rec, npc_name, lib.LEVEL_HEADER_BOX, lib.LEVEL_HEADER_ROT)
        res_lvl = md.detect_once(lvl_f)
        assert res_lvl.screen == MenuScreen.NPC_LEVEL_SELECT
        assert res_lvl.npc_name == npc_name, f"NPC_LEVEL_SELECT failed for {npc_name}: {res_lvl}"


def test_maiko_real_glyph_shear_and_confetti_peel_guard() -> None:
    cat = get_default_stage_catalog()
    rec = ResultNpcRecognizer.load(catalog=cat)
    lib = NpcTemplateLibrary.load(_PC_DIR / "configs" / "npc_templates.json")

    # 1. Baked '子' glyph matches real Dojo NPC_LIST '子' (from 武器子 template after shear deskew)
    buki = next(e for e in lib.entries if e.name == "武器子")
    rs = cv2.resize(buki.mask, (240, 40), interpolation=cv2.INTER_LINEAR)
    m_shear = np.array([[1.0, 0.07, -0.07 * 20.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    deskewed = cv2.warpAffine(rs, m_shear, (240, 40), borderValue=0)
    ys_d, xs_d = np.where(deskewed > 40)
    crop_d = deskewed[int(ys_d.min()) : int(ys_d.max()) + 1, int(xs_d.min()) : int(xs_d.max()) + 1]
    sub_zi_d = crop_d[:, int(round(crop_d.shape[1] * 2.0 / 3.0)) :]
    sy_z, sx_z = np.where(sub_zi_d > 40)
    real_zi_32 = cv2.resize(
        sub_zi_d[int(sy_z.min()) : int(sy_z.max()) + 1, int(sx_z.min()) : int(sx_z.max()) + 1],
        (32, 32),
        interpolation=cv2.INTER_AREA,
    )
    zi_blur = cv2.GaussianBlur(real_zi_32.astype(np.float32), (3, 3), 0.9)
    zi_corr = float(cv2.matchTemplate(zi_blur, rec._glyphs_blur["子"], cv2.TM_CCOEFF_NORMED)[0, 0])
    assert zi_corr >= 0.75, f"Real '子' glyph correlation too low: {zi_corr:.3f}"

    # 2. Realistic tilted (-4.5°) NPC_LIST '脉子' (slanted glyph + real unsheared '子' from 武器子)
    ys_r, xs_r = np.where(rs > 40)
    crop_r = rs[int(ys_r.min()) : int(ys_r.max()) + 1, int(xs_r.min()) : int(xs_r.max()) + 1]
    sub_zi_r = crop_r[:, int(round(crop_r.shape[1] * 2.0 / 3.0)) :]
    sy_r, sx_r = np.where(sub_zi_r > 40)
    raw_list_zi = cv2.resize(
        sub_zi_r[int(sy_r.min()) : int(sy_r.max()) + 1, int(sx_r.min()) : int(sx_r.max()) + 1],
        (30, 36),
        interpolation=cv2.INTER_AREA,
    )
    raw_mai = cv2.resize(rec.glyphs["脉"], (30, 36), interpolation=cv2.INTER_AREA)
    m_slant = np.array([[1.0, -0.07, 0.07 * 18.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    slanted_mai = cv2.warpAffine(raw_mai, m_slant, (30, 36), borderValue=0)

    bx1, by1, bx2, by2 = lib.LIST_HEADER_BOX
    bw, bh = bx2 - bx1, by2 - by1
    canvas = np.full((bh, bw, 3), (22, 22, 24), dtype=np.uint8)
    ox = (bw - 63) // 2
    oy = (bh - 36) // 2
    canvas[oy : oy + 36, ox : ox + 30][slanted_mai > 110] = (245, 245, 245)
    canvas[oy : oy + 36, ox + 33 : ox + 63][raw_list_zi > 110] = (245, 245, 245)
    mat_tilt = cv2.getRotationMatrix2D((bw * 0.5, bh * 0.5), -lib.LIST_HEADER_ROT, 1.0)
    tilted = cv2.warpAffine(canvas, mat_tilt, (bw, bh), borderValue=(22, 22, 24))

    list_f = np.full((1080, 1920, 3), (80, 190, 220), dtype=np.uint8)
    px_mag = cv2.cvtColor(np.array([[[150, 190, 210]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    cv2.rectangle(list_f, (1335, 30), (1900, 92), (18, 18, 20), -1)
    cv2.rectangle(list_f, (1355, 42), (1475, 80), (int(px_mag[0]), int(px_mag[1]), int(px_mag[2])), -1)
    cv2.rectangle(list_f, (45, 978), (245, 1044), (92, 92, 92), -1)
    cv2.rectangle(list_f, (1640, 978), (1870, 1044), (92, 92, 92), -1)
    cv2.rectangle(list_f, (760, 225), (1305, 840), (20, 20, 22), -1)
    cv2.rectangle(list_f, (1340, 305), (1755, 735), (22, 22, 24), -1)
    list_f[by1:by2, bx1:bx2] = tilted

    banner_m = rec.recognize_banner(
        list_f,
        lib.LIST_HEADER_BOX,
        rot_deg=lib.LIST_HEADER_ROT,
        shear_x=lib.LIST_HEADER_SHEAR_X,
        peel_confetti=False,
    )
    assert banner_m.npc_name == "脉子"
    assert banner_m.margin >= 0.15

    md = MenuDetector(debounce_frames=1, npc_library=lib, stage_catalog=cat, nameplate_recognizer=rec)
    res_list = md.detect_once(list_f)
    assert res_list.screen == MenuScreen.NPC_LIST
    assert res_list.npc_name == "脉子"
    assert res_list.npc_match_score >= 0.65

    # 3. peel_confetti=False retains small detached edge strokes that peel_confetti=True removes
    peel_frame = np.full((1080, 1920, 3), (22, 22, 24), dtype=np.uint8)
    cv2.rectangle(peel_frame, (1500, 350), (1532, 384), (245, 245, 245), -1)
    cv2.rectangle(peel_frame, (1536, 350), (1568, 384), (245, 245, 245), -1)
    cv2.rectangle(peel_frame, (1485, 354), (1495, 368), (245, 245, 245), -1)
    c_peel = rec.extract_banner_gray(
        peel_frame, lib.LIST_HEADER_BOX, peel_confetti=True, center_cluster=True, max_cluster_gap=10
    )
    c_keep = rec.extract_banner_gray(
        peel_frame, lib.LIST_HEADER_BOX, peel_confetti=False, center_cluster=True, max_cluster_gap=10
    )
    assert c_peel is not None and c_peel.shape[1] <= 72
    assert c_keep is not None and c_keep.shape[1] >= 82


def test_v33_deck_config_optional_deck_cards_and_backward_compat(tmp_path: Path) -> None:
    from web_config import WebRuntimeConfig

    cat = get_default_stage_catalog()
    plain = DeckMapConfig(default_deck=2, map_decks={"SmallSquare": 3}, deck_names={2: "主卡组"})
    assert plain.get_deck_card_numbers(2) is None
    plain_path = tmp_path / "plain_decks.json"
    plain.save(plain_path)
    raw_plain = json.loads(plain_path.read_text(encoding="utf-8"))
    assert "deck_cards" not in raw_plain

    cards15 = list(range(1, 16))
    rich = DeckMapConfig(
        default_deck=1,
        map_decks={"SmallSquare": 2},
        deck_names={1: "Starter"},
        deck_cards={1: cards15},
    )
    assert rich.get_deck_card_numbers(1) == cards15
    assert rich.get_deck_card_numbers(2) is None
    rich_path = tmp_path / "rich_decks.json"
    rich.save(rich_path)
    reloaded = DeckMapConfig.load(rich_path, catalog=cat)
    assert reloaded.get_deck_card_numbers(1) == cards15
    merged = reloaded.merged_with(default_deck_override=2, catalog=cat)
    assert merged.get_deck_card_numbers(1) == cards15

    # Invalid card IDs / duplicates / length rejected
    with pytest.raises(ValueError):
        DeckMapConfig(deck_cards={1: list(range(1, 15))})
    with pytest.raises(ValueError):
        DeckMapConfig(deck_cards={1: [1] * 15})
    with pytest.raises(ValueError):
        DeckMapConfig(deck_cards={1: list(range(253, 268))})  # 267 out of range

    # WebRuntimeConfig round-trip preserves deck_cards
    wcfg = WebRuntimeConfig.from_dict({"deck": 1, "deck_cards": {"1": cards15}}, catalog=cat)
    assert wcfg.to_dict()["deck_cards"]["1"] == cards15
    assert wcfg.to_deck_map_config().get_deck_card_numbers(1) == cards15


def test_v33_rom_lookup_noise_guard_elimination_and_passerby_profiling() -> None:
    from protocol import BoardCell, CardCell, GamePhase, HandCardInfo
    from py_bridge import AIEnemyMode, TT_ROM_MIRROR_NPC_IDX, TT_ROM_NPC_UNKNOWN
    from tableturf_db import card_to_hand_info, load_official_db
    from vision.deck_tracker import (
        MatchDeckTracker,
        _load_rom_catalog_tables,
        lookup_rom_card_index,
        resolve_live_enemy_identity,
    )

    db = load_official_db()
    all_cards = sorted(db["cards"], key=lambda c: int(c["number"]))
    assert len(all_cards) == 266

    # 1. All 266 cards uniquely reverse-lookup + pattern-only fallback works when sp_cost OCR corrupted
    seen_indices = set()
    for c in all_cards:
        info = card_to_hand_info(c)
        idx = lookup_rom_card_index(info)
        assert idx == int(c["number"]) - 1
        seen_indices.add(idx)
    assert len(seen_indices) == 266

    noisy_sp_card = card_to_hand_info(all_cards[10])
    noisy_sp_card.sp_cost = 6 if noisy_sp_card.sp_cost != 6 else 1
    assert lookup_rom_card_index(noisy_sp_card) == 10

    corrupt_card = HandCardInfo(valid=1, sp_cost=2, cell_count=3)
    corrupt_card.grid[0, 0] = int(CardCell.NORMAL)
    assert lookup_rom_card_index(corrupt_card) is None

    # 2. Noise guard: unrecognized OCR card shape never wipes known ROM roster
    npc0_nums = [int(x) for x in db["preset_decks"][db["npcs"][0]["lv3_deck"]]]
    tracker = MatchDeckTracker(known_deck_numbers=npc0_nums, turn_debounce_frames=1)
    board = np.full((26, 26), int(BoardCell.EMPTY), dtype=np.uint8)
    hand_real = [card_to_hand_info(all_cards[n - 1]) for n in npc0_nums[:4]]
    tracker.update(board=board, hand=hand_real, phase=GamePhase.MULLIGAN, turn_left=12)
    tracker.update(board=board, hand=hand_real, phase=GamePhase.TURN_HAND, turn_left=12)
    assert tracker.learned_deck_size == 15
    tracker.update(
        board=board,
        hand=[corrupt_card, hand_real[1], hand_real[2], hand_real[3]],
        phase=GamePhase.TURN_HAND,
        turn_left=11,
    )
    assert tracker.learned_deck_size == 15
    assert tracker.build_match_context().own_deck.valid

    # 3. Conservative match_count==1 elimination & exact SP deduction vs clash guard
    tables = _load_rom_catalog_tables()
    npc0_deck = tables.npc_decks[0]
    tracker_npc = MatchDeckTracker(known_deck_numbers=npc0_nums, turn_debounce_frames=1)
    tracker_npc.set_enemy_identity(AIEnemyMode.OFFICIAL_NPC, 0)
    b0 = np.full((26, 26), int(BoardCell.EMPTY), dtype=np.uint8)
    b0[15, 10] = int(BoardCell.MY_NORMAL)
    tracker_npc.update(board=b0, hand=hand_real, phase=GamePhase.MULLIGAN, turn_left=12)
    tracker_npc.update(board=b0, hand=hand_real, phase=GamePhase.TURN_HAND, turn_left=12)

    # Place card at npc0_deck[3] rotated cleanly on board (with SP attack if it has SP > 0, else pick an SP card)
    sp_slot = next(s for s, idx in enumerate(npc0_deck) if tables.cards[idx].sp_cost > 0 and tables.cards[idx].sp_cost <= 3)
    target_card = card_to_hand_info(all_cards[npc0_deck[sp_slot]])
    b1 = b0.copy()
    pts = np.argwhere(target_card.grid != int(CardCell.EMPTY))
    for pr, pc in pts:
        v = int(target_card.grid[int(pr), int(pc)])
        b1[4 + int(pr), 4 + int(pc)] = int(
            BoardCell.ENEMY_SPECIAL if v == int(CardCell.SPECIAL) else BoardCell.ENEMY_NORMAL
        )
    tracker_npc.update(board=b1, hand=hand_real, phase=GamePhase.TURN_HAND, turn_left=11)
    assert tracker_npc.enemy_played_mask == (1 << sp_slot)

    # Simultaneous WALL clash guard: new WALL prevents elimination
    b2 = b1.copy()
    other_slot = (sp_slot + 1) % 15
    other_card = card_to_hand_info(all_cards[npc0_deck[other_slot]])
    pts2 = np.argwhere(other_card.grid != int(CardCell.EMPTY))
    for pr, pc in pts2:
        v = int(other_card.grid[int(pr), int(pc)])
        b2[16 + int(pr), 16 + int(pc)] = int(
            BoardCell.ENEMY_SPECIAL if v == int(CardCell.SPECIAL) else BoardCell.ENEMY_NORMAL
        )
    b2[2, 2] = int(BoardCell.WALL)
    tracker_npc.update(board=b2, hand=hand_real, phase=GamePhase.TURN_HAND, turn_left=10)
    assert tracker_npc.enemy_played_mask == (1 << sp_slot)  # other_slot NOT eliminated!
    summary = tracker_npc.belief_log_summary()
    assert "enemy_mode=1" in summary and "enemy_crossed=1" in summary

    # 4. Online Passerby obs_* profiling (12-cell no-SP weapon + micro 3-cell + SP attack)
    p_trk = MatchDeckTracker(turn_debounce_frames=1)
    pb0 = np.full((26, 26), int(BoardCell.EMPTY), dtype=np.uint8)
    pb0[10, 10] = int(BoardCell.MY_NORMAL)
    p_trk.update(board=pb0, hand=hand_real, phase=GamePhase.MULLIGAN, turn_left=12)
    p_trk.update(board=pb0, hand=hand_real, phase=GamePhase.TURN_HAND, turn_left=12)
    # Turn 11: 12c no-SP card (#73 is 12c/3sp no-SP)
    pb1 = pb0.copy()
    nosp12 = next(c for c in all_cards if int(c["cell_count"]) == 12 and "S" not in "".join(c["pattern"]))
    h_nosp12 = card_to_hand_info(nosp12)
    for pr, pc in np.argwhere(h_nosp12.grid != int(CardCell.EMPTY)):
        pb1[2 + int(pr), 2 + int(pc)] = int(BoardCell.ENEMY_NORMAL)
    p_trk.update(board=pb1, hand=hand_real, phase=GamePhase.TURN_HAND, turn_left=11)
    ctx_p = p_trk.build_match_context()
    assert ctx_p.enemy_belief.obs_turns == 1
    assert ctx_p.enemy_belief.obs_heavy_12c_cnt == 1
    assert ctx_p.enemy_belief.obs_nosp_3sp_cnt == 1
    assert ctx_p.enemy_belief.obs_avg_cells_x10 == 120

    # 5. resolve_live_enemy_identity mappings
    cat = get_default_stage_catalog()
    m1, i1, _ = resolve_live_enemy_identity("竹英雄", catalog=cat)
    assert m1 == AIEnemyMode.OFFICIAL_NPC and i1 != TT_ROM_NPC_UNKNOWN
    m_mir, i_mir, _ = resolve_live_enemy_identity("模仿水母", catalog=cat)
    assert m_mir == AIEnemyMode.MIRROR and i_mir == TT_ROM_MIRROR_NPC_IDX
    m_unk, i_unk, _ = resolve_live_enemy_identity("路人玩家XYZ", catalog=cat)
    assert m_unk == AIEnemyMode.UNKNOWN_PASSERBY and i_unk == TT_ROM_NPC_UNKNOWN
    m_ov, i_ov, _ = resolve_live_enemy_identity("竹荚雄", enemy_mode_override="passerby", catalog=cat)
    assert m_ov == AIEnemyMode.UNKNOWN_PASSERBY and i_ov == TT_ROM_NPC_UNKNOWN


def test_winloss_report_legality_and_archive_parse(tmp_path: Path) -> None:
    import winloss_report as wl
    from protocol import BoardCell, CardCell, DeckSummary, HandCardInfo

    def card(cells: List[Tuple[int, int]], sp: Optional[Tuple[int, int]] = None, cost: int = 2) -> HandCardInfo:
        g = np.zeros((8, 8), dtype=np.uint8)
        for r, c in cells:
            g[r, c] = int(CardCell.NORMAL)
        if sp is not None:
            g[sp] = int(CardCell.SPECIAL)
        return HandCardInfo(valid=1, sp_cost=cost, cell_count=len(cells) + (sp is not None), grid=g)

    board = np.full((27, 27), int(BoardCell.WALL), dtype=np.uint8)
    board[5:10, 5:10] = int(BoardCell.EMPTY)
    board[7, 7] = int(BoardCell.MY_SPECIAL)
    hand = [card([(0, 0)], (0, 1)), card([(0, c) for c in range(5)], (0, 5)), card([(0, 0)], cost=0), card([(0, 0)], cost=0)]
    # 1x6 bar cannot fit a 5x5 region; tiny cards can.
    n_norm, n_sp = wl.playable_card_counts(board, hand, my_sp=0)
    assert n_norm == 3 and n_sp == 0

    board_sealed = board.copy()
    board_sealed[5:10, 5:10] = int(BoardCell.ENEMY_NORMAL)
    board_sealed[7, 7] = int(BoardCell.MY_SPECIAL)
    board_sealed[5, 5] = int(BoardCell.EMPTY)
    n_norm2, n_sp2 = wl.playable_card_counts(board_sealed, hand, my_sp=5)
    assert n_norm2 == 0
    assert n_sp2 == 1  # only the 2-cell card fits over enemy ink next to our special cell

    d = tmp_path / "match_20261202_120000_box_seats_LOSE"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"npc_name": "员工", "npc_level": 3, "map_name": "box_seats"}), encoding="utf-8")
    pkts = bytearray()
    for t in range(12, 0, -1):
        b = board.copy()
        b[5, 5:5 + (12 - t)] = int(BoardCell.ENEMY_NORMAL)
        pkts += TableturfStatePacket(
            game_phase=GamePhase.TURN_HAND, turn_left=t, my_sp=1, hand=hand, board=b,
            deck_info=DeckSummary(enemy_sp=2),
        ).pack()
    (d / "packets.bin").write_bytes(bytes(pkts))
    (d / "events.log").write_text(
        "[0] STATE seq=1 phase=MULLIGAN turn=0 | AI#MULLIGAN_REDRAW\n"
        "[1] STATE seq=2 phase=TURN_HAND turn=3 sp=1\n[2] FSM FSM: TURN_HAND -> PASS macro\n",
        encoding="utf-8",
    )
    ms = wl.parse_match(d)
    assert ms is not None and ms.outcome == "LOSE" and ms.npc == "员工"
    assert ms.my_pass_turns == [3] and ms.mulligan_redraw
    assert ms.diff(12) == 1 and ms.diff(1) == 1 - 11
    assert ms.turns[3].enemy_sp == 2

    out_md = tmp_path / "report.md"
    out_md.write_text("hand-written\n" + wl._AUTO_MARKER + "\nstale\n", encoding="utf-8")
    assert wl.main(["--matches-dir", str(tmp_path), "--since", "20261201_0000", "--out-md", str(out_md)]) == 0
    text = out_md.read_text(encoding="utf-8")
    assert text.startswith("hand-written\n") and "stale" not in text and "## 7." in text


def test_npc_decks_override_normalization_and_precedence(tmp_path: Path) -> None:
    browser_dir = str(_ROOT / "platform" / "browser")
    if browser_dir not in sys.path:
        sys.path.insert(0, browser_dir)
    from web_config import WebRuntimeConfig

    cat = get_default_stage_catalog()

    # 1. Empty npc_decks omitted cleanly on save
    plain = DeckMapConfig(default_deck=2, map_decks={"Square": 8}, deck_names={2: "主卡组", 8: "正方图"})
    plain_path = tmp_path / "plain.json"
    plain.save(plain_path)
    raw_plain = json.loads(plain_path.read_text(encoding="utf-8"))
    assert "npc_decks" not in raw_plain

    # 2. Aliases resolve canonically & persist via save/load
    cfg_path = tmp_path / "with_npc.json"
    cfg_path.write_text(
        json.dumps(
            {
                "default_deck": 2,
                "deck_names": {"2": "主卡组", "8": "正方图", "10": "对椰子蟹"},
                "map_decks": {"Square": 8},
                "npc_decks": {"Mr. Coco": 10, "阿母": 11, "Clone Jelly": {"slot": 12, "name": "模仿镜像"}},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    loaded = DeckMapConfig.load(cfg_path, catalog=cat)
    assert loaded.npc_decks == {"椰子蟹先生": 10, "员工": 11, "模仿水母": 12}
    assert loaded.get_deck_name(12) == "模仿镜像"

    saved_path = tmp_path / "resaved.json"
    loaded.save(saved_path)
    resaved_raw = json.loads(saved_path.read_text(encoding="utf-8"))
    assert resaved_raw["npc_decks"] == {"员工": 11, "模仿水母": 12, "椰子蟹先生": 10}

    # 3. Precedence: npc_decks (slot > 0) > map_decks > default_deck
    assert loaded.resolve_deck("Square", catalog=cat, npc_name="Mr. Coco") == (10, "对椰子蟹", "npc:椰子蟹先生")
    assert loaded.resolve_deck("Square", catalog=cat, npc_name="花笠") == (8, "正方图", "map:Square")
    assert loaded.resolve_deck("CenterHole", catalog=cat, npc_name="水母") == (2, "主卡组", "default")

    cleared = loaded.merged_with(npc_decks_override={"椰子蟹先生": 0}, catalog=cat)
    assert cleared.resolve_deck("Square", catalog=cat, npc_name="Mr. Coco") == (8, "正方图", "map:Square")

    # 4. parse_npc_decks_spec & resolve_deck_config CLI override
    spec = parse_npc_decks_spec("Mr. Coco=10;阿母:11,Clone Jelly=12", catalog=cat)
    assert spec == {"椰子蟹先生": 10, "员工": 11, "模仿水母": 12}
    ns = argparse.Namespace(deck_config=str(plain_path), deck=0, map_decks="", npc_decks="Mr. Coco=10")
    resolved_cli = resolve_deck_config(ns, catalog=cat)
    assert resolved_cli.resolve_deck("Square", catalog=cat, npc_name="椰子蟹先生") == (10, "", "npc:椰子蟹先生")
    assert resolved_cli.resolve_deck("Square", catalog=cat, npc_name="花笠") == (8, "正方图", "map:Square")

    # 5. SessionConfig.resolve_deck_for_map
    scfg = SessionConfig(
        deck_slot=2,
        map_decks={"Square": 8},
        npc_decks={"椰子蟹先生": 10},
        deck_names={8: "正方图", 10: "对椰子蟹"},
    )
    assert scfg.resolve_deck_for_map("Square", catalog=cat, npc_name="Mr. Coco") == (10, "对椰子蟹", "npc:椰子蟹先生")
    assert scfg.resolve_deck_for_map("Square", catalog=cat, npc_name="花笠") == (8, "正方图", "map:Square")

    # 6. WebRuntimeConfig round-trip & patch
    wcfg = WebRuntimeConfig.from_dict({"deck": 2, "map_decks": {"Square": 8}}, catalog=cat)
    assert "npc_decks" not in wcfg.to_dict()
    wcfg_patched = wcfg.with_patch({"npc_decks": {"Mr. Coco": 10, "花笠": 0}}, catalog=cat)
    assert wcfg_patched.npc_decks == {"椰子蟹先生": 10}
    assert wcfg_patched.to_dict()["npc_decks"] == {"椰子蟹先生": 10}
    assert wcfg_patched.to_deck_map_config().resolve_deck("Square", catalog=cat, npc_name="Mr. Coco") == (10, "", "npc:椰子蟹先生")
    wsess = wcfg_patched.validate_and_build_session_config(stage_catalog=cat)
    assert wsess.npc_decks == {"椰子蟹先生": 10}
    assert wsess.resolve_deck_for_map("Square", catalog=cat, npc_name="Mr. Coco")[0] == 10
