"""Unit and integration tests for platform/browser web monitor & hot-control studio."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Tuple

import cv2
import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PC_DIR = _ROOT / "platform" / "pc"
_BROWSER_DIR = _ROOT / "platform" / "browser"
for _p in (str(_PC_DIR), str(_BROWSER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hid_serial import Btn, Hat, SerialAck, SerialCmdType, SerialAckStatus, UsbState
from protocol import GamePhase, TableturfStatePacket
from vision.menu_detector import MatchOutcome, MenuDetectionResult, MenuScreen, NpcTemplateLibrary
from vision.session_automator import (
    CountMode,
    LockedLevelPolicy,
    NpcMode,
    NpcTarget,
    PostBattleAction,
    SessionAutomator,
    SessionConfig,
)
from web_config import WebRuntimeConfig
from web_runtime import TableturfWebRuntime
from server import create_server


class _FakePad:
    """In-memory SerialHidGamepad stand-in for testing HID + FSM + SessionAutomator."""

    def __init__(self) -> None:
        self.pushed: List[Tuple[int, int, int, int]] = []
        self.pushed_raw: List[Tuple[int, int, int, int, int, int, int, int]] = []
        self.cleared: int = 0
        self.paired: int = 0
        self.closed: bool = False

    def query_status(self) -> SerialAck:
        return SerialAck(
            cmd=SerialCmdType.QUERY,
            seq=0,
            status=SerialAckStatus.OK,
            queue_count=0,
            usb_state=UsbState.READY,
        )

    def push_btn(
        self,
        btns: int = 0,
        hat: int = 8,
        hold_ms: int = 40,
        release_ms: int = 48,
        wait_if_full: bool = True,
        max_wait_s: float = 1.0,
    ) -> SerialAck:
        self.pushed.append((btns, hat, hold_ms, release_ms))
        return SerialAck(
            cmd=SerialCmdType.PUSH_BTN,
            seq=1,
            status=SerialAckStatus.OK,
            queue_count=0,
            usb_state=UsbState.READY,
        )

    def push_raw(
        self,
        btns: int = 0,
        hat: int = 8,
        lx: int = 128,
        ly: int = 128,
        rx: int = 128,
        ry: int = 128,
        hold_ms: int = 40,
        release_ms: int = 48,
        wait_if_full: bool = True,
        max_wait_s: float = 1.0,
    ) -> SerialAck:
        self.pushed_raw.append((btns, hat, lx, ly, rx, ry, hold_ms, release_ms))
        return SerialAck(
            cmd=SerialCmdType.PUSH_BTN,
            seq=1,
            status=SerialAckStatus.OK,
            queue_count=0,
            usb_state=UsbState.READY,
        )

    def clear_queue(self) -> SerialAck:
        self.cleared += 1
        return SerialAck(
            cmd=SerialCmdType.CLEAR,
            seq=2,
            status=SerialAckStatus.OK,
            queue_count=0,
            usb_state=UsbState.READY,
        )

    def pair_lr(self, confirm_a: bool = True, confirm_delay_ms: int = 450) -> SerialAck:
        self.paired += 1
        return SerialAck(
            cmd=SerialCmdType.PAIR_LR,
            seq=3,
            status=SerialAckStatus.OK,
            queue_count=0,
            usb_state=UsbState.READY,
        )

    def close(self) -> None:
        self.closed = True


def _make_sample_png(path: Path) -> Path:
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img[:, :, 0] = 35
    img[180:900, 660:1260] = (50, 90, 40)
    cv2.putText(img, "TABLETURF TEST", (740, 540), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 240, 200), 3)
    cv2.imwrite(str(path), img)
    return path


def test_session_automator_hot_update_mid_battle_npc_and_level() -> None:
    pushed: List[Tuple[int, int, int, int]] = []
    now_ms = [1000]

    def push_btn(b: int, h: int, hold: int, rel: int) -> bool:
        pushed.append((b, h, hold, rel))
        return True

    sa = SessionAutomator(
        SessionConfig(npc_mode=NpcMode.REMATCH, levels=[1], max_battles=5),
        push_btn=push_btn,
        is_queue_empty=lambda: True,
        clear_queue=lambda: None,
        get_tick_ms=lambda: now_ms[0],
    )

    # Simulate 1 completed win in REMATCH mode
    pkt = TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12)
    sa.observe_battle(pkt)
    action1 = sa._record_match_result_and_decide(MatchOutcome.WIN)
    assert action1 == PostBattleAction.REMATCH
    assert sa.stats.total_battles == 1
    assert sa.stats.total_wins == 1

    # Enter battle #2 and hot-update target NPC mid-battle
    sa.observe_battle(pkt)
    info = sa.update_config(
        SessionConfig(
            npc_mode=NpcMode.FIXED,
            npc_targets=[NpcTarget(name="独当一面水母")],
            levels=[3],
            max_battles=5,
        )
    )
    assert info["npc_changed"] is True
    assert sa._confirmed_on_target_npc is False

    # Finish battle #2 -> should preserve counters and switch NPC!
    action2 = sa._record_match_result_and_decide(MatchOutcome.WIN)
    assert action2 == PostBattleAction.SWITCH_NPC
    assert sa.stats.total_battles == 2
    assert sa.stats.total_wins == 2

    # Now simulate arriving at target NPC and starting battle #3, then hot-switching level 3 -> 2
    sa._current_npc_name = "独当一面水母"
    sa._confirmed_on_target_npc = True
    sa.observe_battle(pkt)
    info_lv = sa.update_config(
        SessionConfig(
            npc_mode=NpcMode.FIXED,
            npc_targets=[NpcTarget(name="独当一面水母")],
            levels=[2],
            max_battles=5,
        )
    )
    assert info_lv["npc_changed"] is False
    assert info_lv["levels_changed"] is True
    assert sa._pending_level_switch is True

    action3 = sa._record_match_result_and_decide(MatchOutcome.LOSE)
    assert action3 == PostBattleAction.SWITCH_LEVEL
    assert sa.stats.total_battles == 3


def test_session_automator_hot_update_quotas_reopen_and_reset() -> None:
    sa = SessionAutomator(
        SessionConfig(npc_mode=NpcMode.REMATCH, levels=[0], max_battles=2),
        push_btn=lambda *_: True,
        is_queue_empty=lambda: True,
        clear_queue=lambda: None,
        get_tick_ms=lambda: 1000,
    )
    pkt = TableturfStatePacket(game_phase=GamePhase.TURN_HAND, turn_left=12)
    sa.observe_battle(pkt)
    assert sa._record_match_result_and_decide(MatchOutcome.WIN) == PostBattleAction.REMATCH
    sa.observe_battle(pkt)
    assert sa._record_match_result_and_decide(MatchOutcome.LOSE) == PostBattleAction.STOP
    sa.session_completed = True

    # Hot-increase max_battles -> reopens session cleanly without losing 2 battles
    res = sa.update_config(SessionConfig(npc_mode=NpcMode.REMATCH, levels=[0], max_battles=5))
    assert res["session_completed"] is False
    assert res["post_action"] == "REMATCH"
    assert sa.stats.total_battles == 2

    # Hot-lower max_battles below current battles -> stops
    res2 = sa.update_config(SessionConfig(npc_mode=NpcMode.REMATCH, levels=[0], max_battles=1))
    assert res2["post_action"] == "STOP"

    # Switch to count_mode=wins (only 1 win < 2) -> reopens
    res3 = sa.update_config(
        SessionConfig(npc_mode=NpcMode.REMATCH, levels=[0], max_battles=2, count_mode=CountMode.WINS)
    )
    assert res3["post_action"] == "REMATCH"

    sa.reset_counters()
    assert sa.stats.total_battles == 0
    assert sa.stats.total_wins == 0
    assert sa.session_completed is False


def test_web_config_load_bootstrap_save_and_validation(tmp_path: Path) -> None:
    decks_path = tmp_path / "map_decks.json"
    decks_path.write_text(
        json.dumps({"default_deck": 3, "deck_names": {"3": "通用"}, "map_decks": {"SmallSquare": 7}}),
        encoding="utf-8",
    )
    settings_path = tmp_path / "user_settings.json"
    cfg = WebRuntimeConfig.load(settings_path, map_decks_path=decks_path)
    assert cfg.deck == 3
    assert cfg.map_decks == {"SmallSquare": 7}
    assert cfg.save_wins is False

    cfg2 = cfg.with_patch(
        {
            "npc_mode": "auto-switch",
            "npc_list": "1,3",
            "levels": "2,3",
            "max_battles": 12,
            "count_mode": "wins",
            "loop_npcs": True,
            "save_wins": True,
        }
    )
    cfg2.save(settings_path)
    reloaded = WebRuntimeConfig.load(settings_path, map_decks_path=decks_path)
    assert reloaded.npc_mode == "auto-switch"
    assert reloaded.max_battles == 12
    assert reloaded.loop_npcs is True
    assert reloaded.save_wins is True

    npc_lib = NpcTemplateLibrary.load(_PC_DIR / "configs" / "npc_templates.json")
    scfg = reloaded.validate_and_build_session_config(npc_library=npc_lib)
    assert scfg.npc_mode == NpcMode.AUTO_SWITCH
    assert [t.index for t in scfg.npc_targets] == [1, 3]
    assert scfg.levels == [2, 3]
    assert scfg.count_mode == CountMode.WINS

    # All 30 official NPCs + aliases resolve cleanly in WebRuntimeConfig
    cfg_30 = reloaded.with_patch({"npc_list": "模仿水母,小萤,员工,竹英雄"})
    scfg_30 = cfg_30.validate_and_build_session_config(npc_library=npc_lib)
    assert [t.name for t in scfg_30.npc_targets] == ["模仿水母", "小萤", "员工", "竹荚雄"]

    with pytest.raises(ValueError):
        cfg.with_patch({"levels": "9"})
    with pytest.raises(ValueError):
        cfg.with_patch({"npc_mode": "invalid_mode"})
    with pytest.raises(ValueError):
        cfg.with_patch({"deck": 33})
    with pytest.raises(ValueError):
        cfg.with_patch({"hold_ms": 10})


def _http_json(port: int, method: str, path: str, body: Any = None) -> Tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    headers = {}
    payload = None
    if body is not None:
        payload = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=payload, headers=headers)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw.decode("utf-8"))


def test_web_server_end_to_end_stream_sse_and_hot_config(tmp_path: Path) -> None:
    sample_png = _make_sample_png(tmp_path / "sample_frame.png")
    fake_pad = _FakePad()

    rt = TableturfWebRuntime(
        settings_path=tmp_path / "user_settings.json",
        stats_dir=tmp_path / "stats",
        match_dir=tmp_path / "matches",
        snapshot_dir=tmp_path / "snaps",
        map_decks_path=tmp_path / "map_decks.json",
        hid_factory=lambda _port, _baud: fake_pad,
    )
    server = create_server(host="127.0.0.1", port=0, runtime=rt)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    srv_thread.start()

    try:
        # 1. Static files & traversal guard
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn.request("GET", "/")
        r_idx = conn.getresponse()
        html = r_idx.read().decode("utf-8")
        assert r_idx.status == 200
        assert "Tableturf Studio" in html

        conn.request("GET", "/static/../web_config.py")
        r_trav = conn.getresponse()
        r_trav.read()
        assert r_trav.status in (403, 404)
        conn.close()

        # 2. Bootstrap & invalid hot-config error handling
        st, boot = _http_json(port, "GET", "/api/bootstrap")
        assert st == 200 and boot["ok"] is True
        assert boot["state"]["status"] == "STOPPED"
        assert len(boot["catalog"]["npcs"]) == 30
        npc_names = [n["name"] for n in boot["catalog"]["npcs"]]
        for expected_name in ("新手水母", "模仿水母", "员工", "竹荚雄", "水田"):
            assert expected_name in npc_names
        assert "竹英雄" not in npc_names
        bamboo = next(n for n in boot["catalog"]["npcs"] if n["name"] == "竹荚雄")
        assert "竹英雄" in bamboo["aliases"]
        assert len(boot["catalog"]["stages"]) == 15

        st_bad, bad_res = _http_json(port, "POST", "/api/config/session", {"levels": "8"})
        assert st_bad == 400 and bad_res["ok"] is False

        # 3. Start runtime with static PNG + Fake HID
        st_start, start_res = _http_json(
            port,
            "POST",
            "/api/runtime/start",
            {"source": str(sample_png), "hid_port": "FAKECOM", "auto_start_pilot": False},
        )
        assert st_start == 200
        assert start_res["state"]["status"] == "RUNNING"
        assert start_res["state"]["has_hid"] is True

        # Wait briefly for at least 1 frame to be published
        time.sleep(0.25)

        # 4. MJPEG stream returns valid multipart JPEG frame (both explicit & default dynamic overlay)
        conn_mjpeg = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn_mjpeg.request("GET", "/api/stream?overlay=1&w=640&q=75")
        resp_mjpeg = conn_mjpeg.getresponse()
        assert resp_mjpeg.status == 200
        assert "multipart/x-mixed-replace" in (resp_mjpeg.getheader("Content-Type") or "")
        chunk = resp_mjpeg.read(4096)
        assert b"--frame" in chunk
        assert b"\xff\xd8" in chunk
        conn_mjpeg.close()

        conn_dyn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn_dyn.request("GET", "/api/stream")
        resp_dyn = conn_dyn.getresponse()
        assert resp_dyn.status == 200
        chunk_dyn = resp_dyn.read(4096)
        assert b"--frame" in chunk_dyn and b"\xff\xd8" in chunk_dyn
        conn_dyn.close()

        # Toggling debug_overlay via runtime config works smoothly with dynamic stream
        st_rt, rt_res = _http_json(port, "POST", "/api/config/runtime", {"debug_overlay": False})
        assert st_rt == 200 and rt_res["state"]["config"]["debug_overlay"] is False
        st_rt2, rt_res2 = _http_json(port, "POST", "/api/config/runtime", {"debug_overlay": True})
        assert st_rt2 == 200 and rt_res2["state"]["config"]["debug_overlay"] is True

        # 5. SSE events endpoint emits initial state event
        conn_sse = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn_sse.request("GET", "/api/events")
        resp_sse = conn_sse.getresponse()
        assert resp_sse.status == 200
        assert "text/event-stream" in (resp_sse.getheader("Content-Type") or "")
        line1 = resp_sse.fp.readline().decode("utf-8")
        line2 = resp_sse.fp.readline().decode("utf-8")
        assert line1.startswith("event: state")
        assert line2.startswith("data: ")
        conn_sse.close()

        # 6. Hot-modify NPC, levels, max_battles, and map_decks while running!
        st_hot, hot_res = _http_json(
            port,
            "POST",
            "/api/config/session",
            {
                "npc_mode": "auto-switch",
                "npc_list": "1,3,5",
                "levels": "2,3",
                "max_battles": 10,
                "count_mode": "wins",
                "deck": 4,
                "map_decks": {"SmallSquare": 7},
                "persist_map_decks": True,
            },
        )
        assert st_hot == 200
        assert hot_res["hot_applied"] is True
        assert hot_res["state"]["session"]["mode"] == "auto-switch"
        assert hot_res["state"]["session"]["max_battles"] == 10
        assert hot_res["state"]["session"]["levels"] == [2, 3]
        assert (tmp_path / "map_decks.json").is_file()
        assert (tmp_path / "user_settings.json").is_file()

        # 7. Auto toggle, manual button press, snapshot, e-stop, and stats
        st_auto, auto_res = _http_json(port, "POST", "/api/control/auto", {"enabled": True})
        assert st_auto == 200 and auto_res["state"]["auto_enabled"] is True

        st_press, press_res = _http_json(port, "POST", "/api/control/press", {"button": "A", "repeat": 1})
        assert st_press == 200 and press_res["ok"] is True
        assert len(fake_pad.pushed) >= 1

        st_snap, snap_res = _http_json(port, "POST", "/api/actions/snapshot")
        assert st_snap == 200 and Path(snap_res["overlay_path"]).is_file()

        conn_snap = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn_snap.request("GET", "/api/snapshot/latest")
        r_snap = conn_snap.getresponse()
        png_bytes = r_snap.read()
        conn_snap.close()
        assert r_snap.status == 200 and png_bytes.startswith(b"\x89PNG")

        st_estop, estop_res = _http_json(port, "POST", "/api/control/estop")
        assert st_estop == 200 and estop_res["state"]["auto_enabled"] is False
        assert fake_pad.cleared >= 1

        st_stats, stats_res = _http_json(port, "GET", "/api/stats?scope=session&group_by=npc")
        assert st_stats == 200 and stats_res["overall"]["total"] == 0

        # 8. Stop runtime cleanly
        st_stop, stop_res = _http_json(port, "POST", "/api/runtime/stop")
        assert st_stop == 200 and stop_res["state"]["status"] == "STOPPED"
        assert fake_pad.closed is True
    finally:
        server.stop_event.set()
        rt.wake_streams()
        rt.stop()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)


def test_web_runtime_hot_toggle_recorder_and_auto_map(tmp_path: Path) -> None:
    sample_png = _make_sample_png(tmp_path / "sample_frame.png")
    settings_path = tmp_path / "user_settings.json"
    WebRuntimeConfig(
        source=str(sample_png),
        auto_record=False,
        save_losses=False,
        no_auto_map=True,
    ).save(settings_path)

    rt = TableturfWebRuntime(
        settings_path=settings_path,
        stats_dir=tmp_path / "stats",
        match_dir=tmp_path / "matches",
        snapshot_dir=tmp_path / "snaps",
        map_decks_path=tmp_path / "map_decks.json",
    )
    server = create_server(host="127.0.0.1", port=0, runtime=rt)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    srv_thread.start()

    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn.request("GET", "/")
        r_idx = conn.getresponse()
        html = r_idx.read().decode("utf-8")
        conn.close()
        assert r_idx.status == 200
        assert "advSaveWins" in html

        st_start, start_res = _http_json(port, "POST", "/api/runtime/start", {"source": str(sample_png)})
        assert st_start == 200 and start_res["state"]["status"] == "RUNNING"
        assert start_res["state"]["recorder"] is None
        assert start_res["state"]["config"]["no_auto_map"] is True
        assert start_res["state"]["config"]["save_wins"] is False

        # Enable save_wins while running (auto_record=False, save_losses=False) -> creates MatchAutoRecorder dynamically
        st_win, res_win = _http_json(port, "POST", "/api/config/runtime", {"save_wins": True})
        assert st_win == 200 and res_win["hot_applied"] is True
        assert res_win["state"]["config"]["save_wins"] is True
        assert res_win["state"]["recorder"] is not None
        assert res_win["state"]["recorder"]["auto_save_wins"] is True
        assert res_win["state"]["recorder"]["auto_save_losses"] is False

        # Enable save_losses alongside save_wins -> both active
        st1, res1 = _http_json(port, "POST", "/api/config/runtime", {"save_losses": True})
        assert st1 == 200 and res1["hot_applied"] is True
        assert res1["state"]["config"]["save_losses"] is True
        assert res1["state"]["recorder"] is not None
        assert res1["state"]["recorder"]["auto_save_losses"] is True
        assert res1["state"]["recorder"]["auto_save_wins"] is True

        # Disable save_losses and save_wins, keep auto_record enabled -> recorder remains active
        st2, res2 = _http_json(
            port,
            "POST",
            "/api/config/runtime",
            {"save_losses": False, "save_wins": False, "auto_record": True},
        )
        assert st2 == 200 and res2["hot_applied"] is True
        assert res2["state"]["recorder"] is not None
        assert res2["state"]["recorder"]["auto_save_losses"] is False
        assert res2["state"]["recorder"]["auto_save_wins"] is False

        # Disable all three -> recorder closes cleanly
        st3, res3 = _http_json(
            port,
            "POST",
            "/api/config/runtime",
            {"save_losses": False, "save_wins": False, "auto_record": False},
        )
        assert st3 == 200 and res3["hot_applied"] is True
        assert res3["state"]["recorder"] is None

        # Hot-toggle unseen auto map detection & export
        st4, res4 = _http_json(port, "POST", "/api/config/runtime", {"no_auto_map": False})
        assert st4 == 200 and res4["hot_applied"] is True
        assert res4["state"]["config"]["no_auto_map"] is False

        st5, res5 = _http_json(port, "POST", "/api/config/runtime", {"no_save_auto_maps": True})
        assert st5 == 200 and res5["hot_applied"] is True
        assert res5["state"]["config"]["no_save_auto_maps"] is True

        st6, res6 = _http_json(port, "POST", "/api/config/runtime", {"no_auto_map": True})
        assert st6 == 200 and res6["hot_applied"] is True
        assert res6["state"]["config"]["no_auto_map"] is True
    finally:
        server.stop_event.set()
        rt.wake_streams()
        rt.stop()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)


def test_web_config_and_runtime_rollout_hot_update(tmp_path: Path) -> None:
    import pytest

    default_cfg = WebRuntimeConfig()
    assert default_cfg.rollout_budget == 1600
    assert default_cfg.rollout_threads == 0

    legacy_cfg = WebRuntimeConfig.from_dict({"source": "0"})
    assert legacy_cfg.rollout_budget == 1600
    assert legacy_cfg.rollout_threads == 0

    off_cfg = WebRuntimeConfig(rollout_budget=0, rollout_threads=0)
    off_cfg.normalize_and_validate()
    assert off_cfg.rollout_budget == 0
    assert off_cfg.rollout_threads == 0

    for bad_kwargs in (
        {"rollout_budget": -1},
        {"rollout_budget": 4001},
        {"rollout_threads": -1},
        {"rollout_threads": 33},
    ):
        with pytest.raises(ValueError):
            WebRuntimeConfig(**bad_kwargs).normalize_and_validate()

    sample_png = _make_sample_png(tmp_path / "sample_frame.png")
    settings_path = tmp_path / "user_settings.json"
    WebRuntimeConfig(
        source=str(sample_png),
        no_auto_map=True,
        rollout_budget=2000,
        rollout_threads=8,
    ).save(settings_path)
    reloaded = WebRuntimeConfig.load(settings_path)
    assert reloaded.rollout_budget == 2000
    assert reloaded.rollout_threads == 8

    rt = TableturfWebRuntime(
        settings_path=settings_path,
        stats_dir=tmp_path / "stats",
        match_dir=tmp_path / "matches",
        snapshot_dir=tmp_path / "snaps",
        map_decks_path=tmp_path / "map_decks.json",
    )
    server = create_server(host="127.0.0.1", port=0, runtime=rt)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    srv_thread.start()

    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn.request("GET", "/")
        r_idx = conn.getresponse()
        html = r_idx.read().decode("utf-8")
        conn.close()
        assert r_idx.status == 200
        assert "advRolloutBudget" in html
        assert "advRolloutThreads" in html

        st_idle, idle_res = _http_json(port, "GET", "/api/state")
        assert st_idle == 200
        assert idle_res["ai"]["rollout_budget"] == 2000
        assert idle_res["ai"]["rollout_threads"] == 8
        assert idle_res["ai"]["compute_ms"] == 0.0

        st_start, start_res = _http_json(port, "POST", "/api/runtime/start", {"source": str(sample_png)})
        assert st_start == 200 and start_res["state"]["status"] == "RUNNING"

        st1, res1 = _http_json(
            port,
            "POST",
            "/api/config/runtime",
            {"rollout_budget": 0, "rollout_threads": 4},
        )
        assert st1 == 200 and res1["hot_applied"] is True
        assert res1["state"]["config"]["rollout_budget"] == 0
        assert res1["state"]["config"]["rollout_threads"] == 4
        assert res1["state"]["ai"]["rollout_budget"] == 0
        assert res1["state"]["ai"]["rollout_threads"] == 4

        st2, res2 = _http_json(
            port,
            "POST",
            "/api/config/runtime",
            {"rollout_budget": 1600, "rollout_threads": 0},
        )
        assert st2 == 200 and res2["hot_applied"] is True
        assert res2["state"]["config"]["rollout_budget"] == 1600
        assert res2["state"]["config"]["rollout_threads"] == 0
        assert res2["state"]["ai"]["rollout_budget"] == 1600
        assert res2["state"]["ai"]["rollout_threads"] == 0

        persisted = WebRuntimeConfig.load(settings_path)
        assert persisted.rollout_budget == 1600
        assert persisted.rollout_threads == 0
    finally:
        server.stop_event.set()
        rt.wake_streams()
        rt.stop()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)


def test_web_server_full_gamepad_buttons_and_zrzl_combo(tmp_path: Path) -> None:
    sample_png = _make_sample_png(tmp_path / "sample_frame.png")
    fake_pad = _FakePad()

    rt = TableturfWebRuntime(
        settings_path=tmp_path / "user_settings.json",
        stats_dir=tmp_path / "stats",
        match_dir=tmp_path / "matches",
        snapshot_dir=tmp_path / "snaps",
        map_decks_path=tmp_path / "map_decks.json",
        hid_factory=lambda _port, _baud: fake_pad,
    )
    server = create_server(host="127.0.0.1", port=0, runtime=rt)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    srv_thread.start()

    try:
        # 1. HTML includes all 18 gamepad controls + ZR+ZL quick send + pair + long press toggle
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn.request("GET", "/")
        r_idx = conn.getresponse()
        html = r_idx.read().decode("utf-8")
        conn.close()
        assert r_idx.status == 200

        expected_controls = {
            "UP": (Btn.NONE, Hat.UP),
            "DOWN": (Btn.NONE, Hat.DOWN),
            "LEFT": (Btn.NONE, Hat.LEFT),
            "RIGHT": (Btn.NONE, Hat.RIGHT),
            "A": (Btn.A, Hat.NEUTRAL),
            "B": (Btn.B, Hat.NEUTRAL),
            "X": (Btn.X, Hat.NEUTRAL),
            "Y": (Btn.Y, Hat.NEUTRAL),
            "L": (Btn.L, Hat.NEUTRAL),
            "R": (Btn.R, Hat.NEUTRAL),
            "ZL": (Btn.ZL, Hat.NEUTRAL),
            "ZR": (Btn.ZR, Hat.NEUTRAL),
            "MINUS": (Btn.MINUS, Hat.NEUTRAL),
            "PLUS": (Btn.PLUS, Hat.NEUTRAL),
            "LCLICK": (Btn.LCLICK, Hat.NEUTRAL),
            "RCLICK": (Btn.RCLICK, Hat.NEUTRAL),
            "HOME": (Btn.HOME, Hat.NEUTRAL),
            "CAPTURE": (Btn.CAPTURE, Hat.NEUTRAL),
        }
        for name in expected_controls:
            assert f'data-btn="{name}"' in html
        assert 'id="btnSendZrZl"' in html
        assert 'data-btn="ZR+ZL"' in html
        assert 'id="btnPairLr"' in html
        assert 'id="chkPadLongPress"' in html

        # 2. Pressing while stopped returns 409 Conflict
        st_stopped, res_stopped = _http_json(port, "POST", "/api/control/press", {"button": "A"})
        assert st_stopped == 409 and res_stopped["ok"] is False

        # 3. Start runtime with Fake HID
        st_start, start_res = _http_json(
            port,
            "POST",
            "/api/runtime/start",
            {"source": str(sample_png), "hid_port": "FAKECOM", "auto_start_pilot": False},
        )
        assert st_start == 200 and start_res["state"]["status"] == "RUNNING"

        # 4. All 18 individual buttons & directions push exact HID masks
        for name, (exp_btn, exp_hat) in expected_controls.items():
            before_n = len(fake_pad.pushed)
            st_p, res_p = _http_json(port, "POST", "/api/control/press", {"button": name, "repeat": 1})
            assert st_p == 200 and res_p["ok"] is True
            assert res_p["btns"] == int(exp_btn)
            assert res_p["hat"] == int(exp_hat)
            assert len(fake_pad.pushed) == before_n + 1
            pushed_btn, pushed_hat, _hold, _rel = fake_pad.pushed[-1]
            assert pushed_btn == int(exp_btn)
            assert pushed_hat == int(exp_hat)

        # 5. ZR+ZL and ZL+ZR combos simultaneously set both bits with hold_ms >= 120
        for combo in ("ZR+ZL", "ZL+ZR"):
            st_c, res_c = _http_json(port, "POST", "/api/control/press", {"button": combo})
            assert st_c == 200 and res_c["ok"] is True
            assert res_c["btns"] == int(Btn.ZL | Btn.ZR)
            assert res_c["hat"] == int(Hat.NEUTRAL)
            assert res_c["hold_ms"] >= 120
            pushed_btn, pushed_hat, pushed_hold, _rel = fake_pad.pushed[-1]
            assert pushed_btn == int(Btn.ZL | Btn.ZR)
            assert pushed_hat == int(Hat.NEUTRAL)
            assert pushed_hold >= 120

        # 6. Explicit long-press hold_ms works
        st_h, res_h = _http_json(port, "POST", "/api/control/press", {"button": "HOME", "hold_ms": 1000})
        assert st_h == 200 and res_h["hold_ms"] == 1000
        assert fake_pad.pushed[-1][0] == int(Btn.HOME)
        assert fake_pad.pushed[-1][2] == 1000

        # 7. Invalid button name & out-of-range hold_ms return 400 Bad Request
        st_bad_btn, _ = _http_json(port, "POST", "/api/control/press", {"button": "NO_SUCH_BTN"})
        assert st_bad_btn == 400
        st_bad_hold_low, _ = _http_json(port, "POST", "/api/control/press", {"button": "A", "hold_ms": 10})
        assert st_bad_hold_low == 400
        st_bad_hold_high, _ = _http_json(port, "POST", "/api/control/press", {"button": "A", "hold_ms": 9999})
        assert st_bad_hold_high == 400
    finally:
        server.stop_event.set()
        rt.wake_streams()
        rt.stop()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)


def test_web_server_virtual_sticks_drag_release_timeout_and_validation(tmp_path: Path) -> None:
    sample_png = _make_sample_png(tmp_path / "sample_frame.png")
    fake_pad = _FakePad()

    rt = TableturfWebRuntime(
        settings_path=tmp_path / "user_settings.json",
        stats_dir=tmp_path / "stats",
        match_dir=tmp_path / "matches",
        snapshot_dir=tmp_path / "snaps",
        map_decks_path=tmp_path / "map_decks.json",
        hid_factory=lambda _port, _baud: fake_pad,
    )
    server = create_server(host="127.0.0.1", port=0, runtime=rt)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    srv_thread.start()

    try:
        # 1. HTML includes left/right stick pads, readouts, and center button
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        conn.request("GET", "/")
        r_idx = conn.getresponse()
        html = r_idx.read().decode("utf-8")
        conn.close()
        assert r_idx.status == 200
        for token in (
            'id="stickLeft"',
            'id="stickRight"',
            'id="stickLeftKnob"',
            'id="stickRightKnob"',
            'id="btnCenterSticks"',
            'id="stickReadoutL"',
            'id="stickReadoutR"',
        ):
            assert token in html

        # 2. Sending stick while stopped returns 409 Conflict
        st_stopped, _ = _http_json(port, "POST", "/api/control/stick", {"lx": 0, "ly": 128})
        assert st_stopped == 409

        # 3. Start runtime with Fake HID
        st_start, start_res = _http_json(
            port,
            "POST",
            "/api/runtime/start",
            {"source": str(sample_png), "hid_port": "FAKECOM", "auto_start_pilot": False},
        )
        assert st_start == 200 and start_res["state"]["status"] == "RUNNING"

        # 4. Continuous drag pushes raw stick frame with release_ms=0; releasing clears queue
        st_drag, res_drag = _http_json(
            port,
            "POST",
            "/api/control/stick",
            {"lx": 0, "ly": 128, "rx": 255, "ry": 64},
        )
        assert st_drag == 200 and res_drag["ok"] is True and res_drag["active"] is True
        assert len(fake_pad.pushed_raw) >= 1
        assert fake_pad.pushed_raw[-1] == (0, int(Hat.NEUTRAL), 0, 128, 255, 64, res_drag["hold_ms"], 0)

        cleared_before = fake_pad.cleared
        st_rel, res_rel = _http_json(
            port,
            "POST",
            "/api/control/stick",
            {"lx": 128, "ly": 128, "rx": 128, "ry": 128, "release": True},
        )
        assert st_rel == 200 and res_rel["active"] is False
        assert fake_pad.cleared >= cleared_before + 1

        # 5. Dead-man lease auto-expires when no keepalive arrives (~0.45s)
        st_drag2, res_drag2 = _http_json(port, "POST", "/api/control/stick", {"lx": 200, "ly": 40})
        assert st_drag2 == 200 and res_drag2["active"] is True
        cleared_before_timeout = fake_pad.cleared
        time.sleep(0.65)
        assert fake_pad.cleared >= cleared_before_timeout + 1

        # 6. One-shot timed stick push (hold_ms=300)
        st_timed, res_timed = _http_json(
            port,
            "POST",
            "/api/control/stick",
            {"lx": 64, "ly": 192, "rx": 128, "ry": 128, "hold_ms": 300},
        )
        assert st_timed == 200 and res_timed["active"] is False and res_timed["hold_ms"] == 300
        assert fake_pad.pushed_raw[-1][:7] == (0, int(Hat.NEUTRAL), 64, 192, 128, 128, 300)

        # 7. E-stop while dragging clears stick lease and hardware queue
        st_drag3, _ = _http_json(port, "POST", "/api/control/stick", {"rx": 10, "ry": 240})
        assert st_drag3 == 200
        cleared_before_estop = fake_pad.cleared
        st_estop, _ = _http_json(port, "POST", "/api/control/estop")
        assert st_estop == 200
        assert fake_pad.cleared >= cleared_before_estop + 1

        # 8. Invalid axis values & hold_ms return 400 Bad Request
        for bad_body in (
            {"lx": -1},
            {"lx": 256},
            {"ry": True},
            {"lx": "bad"},
            {"lx": 0, "hold_ms": 10},
            {"lx": 0, "hold_ms": 9999},
            {"lx": 0, "hold_ms": True},
        ):
            st_bad, _ = _http_json(port, "POST", "/api/control/stick", bad_body)
            assert st_bad == 400
    finally:
        server.stop_event.set()
        rt.wake_streams()
        rt.stop()
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)
