"""Thread-safe capture, vision, AI, C99 FSM, and session runtime for the web UI."""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

_BROWSER_DIR = Path(__file__).resolve().parent
_PC_DIR = _BROWSER_DIR.parent / "pc"
_ROOT_DIR = _BROWSER_DIR.parent.parent

for _p in (str(_PC_DIR), str(_BROWSER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protocol import CURSOR_UNKNOWN, GamePhase, TableturfStatePacket
from vision.capture_device import CaptureDevice, list_capture_devices
from vision.config import MapConfig, create_default_config
from vision.debug_overlay import render_debug_overlay
from vision.deck_config import DEFAULT_DECK_CONFIG_PATH, format_deck_label
from vision.map_detector import MapAutoDetector, discover_map_configs
from vision.match_recorder import MatchAutoRecorder
from vision.deck_tracker import sync_tracker_match_context
from vision.menu_detector import (
    DOJO_LOBBY_SCREENS,
    MatchOutcome,
    MenuDetectionResult,
    MenuDetector,
    MenuScreen,
    NpcTemplateLibrary,
)
from vision.result_npc_recognizer import ResultNpcRecognizer, ResultNpcVoter
from vision.session_automator import SessionAutomator
from vision.stage_catalog import get_default_stage_catalog
from vision.winrate_stats import (
    MatchStatRecord,
    WinRateTracker,
    aggregate_records,
    format_overall_row,
    load_match_history,
    render_markdown_report,
    write_csv_summary,
)
from vision_extractor import (
    DeckSelectContextTracker,
    VisionExtractor,
    should_session_own_tick,
)
from web_config import DEFAULT_USER_SETTINGS_PATH, WebRuntimeConfig

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
_STICK_CENTER = 128
_STICK_SLICE_MS = 120
_STICK_TOPUP_S = 0.090
_STICK_LEASE_S = 0.450


class _StaticImageCapture:
    """Minimal cv2.VideoCapture-compatible wrapper for looping a static image file."""

    def __init__(self, image_path: str) -> None:
        img = cv2.imread(image_path)
        if img is None:
            raise RuntimeError(f"无法读取静态图片: {image_path}")
        self._frame = img
        self._opened = True

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened

    def set(self, _prop: int, _val: float) -> bool:
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._opened:
            return False, None
        return True, self._frame.copy()

    def release(self) -> None:
        self._opened = False


class TableturfWebRuntime:
    """Manages capture worker lifecycle, MJPEG streaming, SSE events, and hot config updates."""

    def __init__(
        self,
        *,
        settings_path: Optional[str | Path] = None,
        stats_dir: Optional[str | Path] = None,
        match_dir: Optional[str | Path] = None,
        snapshot_dir: Optional[str | Path] = None,
        maps_dir: Optional[str | Path] = None,
        map_decks_path: Optional[str | Path] = None,
        npc_templates_path: Optional[str | Path] = None,
        capture_factory: Optional[Callable[[Union[int, str]], Any]] = None,
        hid_factory: Optional[Callable[[str, int], Any]] = None,
    ) -> None:
        self.settings_path = (
            Path(settings_path) if settings_path is not None else DEFAULT_USER_SETTINGS_PATH
        )
        self.stats_dir = (
            Path(stats_dir) if stats_dir is not None else (_ROOT_DIR / "debug_output" / "stats")
        )
        self.match_dir = (
            Path(match_dir) if match_dir is not None else (_ROOT_DIR / "debug_output" / "matches")
        )
        self.snapshot_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else (_ROOT_DIR / "debug_output")
        )
        self.maps_dir = (
            Path(maps_dir) if maps_dir is not None else (_PC_DIR / "configs")
        )
        self.map_decks_path = (
            Path(map_decks_path) if map_decks_path is not None else DEFAULT_DECK_CONFIG_PATH
        )
        self.npc_templates_path = (
            Path(npc_templates_path)
            if npc_templates_path is not None
            else (_PC_DIR / "configs" / "npc_templates.json")
        )
        self._capture_factory = capture_factory
        self._hid_factory = hid_factory

        self.stage_catalog = get_default_stage_catalog()
        self.npc_library = NpcTemplateLibrary.load(self.npc_templates_path)
        self.result_npc_recognizer = ResultNpcRecognizer.load(catalog=self.stage_catalog)
        self.config = WebRuntimeConfig.load(
            self.settings_path,
            catalog=self.stage_catalog,
            map_decks_path=self.map_decks_path,
        )

        self._state_lock = threading.RLock()
        self._device_lock = threading.Lock()
        self._frame_cond = threading.Condition()
        self._cmd_queue: "queue.Queue[Tuple[Callable[[Dict[str, Any]], Any], Future]]" = (
            queue.Queue()
        )

        self._sse_lock = threading.Lock()
        self._sse_subscribers: List["queue.Queue[Tuple[str, Dict[str, Any]]]"] = []

        self._logs: Deque[Dict[str, Any]] = deque(maxlen=400)
        self._next_log_id: int = 1

        self._status: str = "STOPPED"
        self._last_error: str = ""
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._session_id: str = ""
        self._started_at: float = 0.0
        self._last_session_records: List[MatchStatRecord] = []

        self._frame_seq: int = 0
        self._latest_raw: Optional[np.ndarray] = None
        self._latest_overlay: Optional[np.ndarray] = None
        self._jpeg_cache: Dict[Tuple[int, bool, int, int], bytes] = {}
        self._last_overlay_req_t: float = 0.0

        self._cached_devices: Optional[Dict[str, Any]] = None
        self._last_snapshot_path: Optional[Path] = None

        self._latest_state: Dict[str, Any] = self._build_idle_state()
        self._append_log("SYSTEM", "info", "Web 控制中心已就绪，请选择采集源并点击启动。")

    # ------------------------------------------------------------------
    # Logging & SSE pub-sub
    # ------------------------------------------------------------------

    def _append_log(self, category: str, level: str, message: str) -> Dict[str, Any]:
        with self._state_lock:
            entry = {
                "id": self._next_log_id,
                "ts": datetime.now().strftime("%H:%M:%S"),
                "category": str(category),
                "level": str(level),
                "message": str(message),
            }
            self._next_log_id += 1
            self._logs.append(entry)
        self._broadcast_sse("log", entry)
        return entry

    def get_logs(self, since_id: int = 0, limit: int = 200) -> List[Dict[str, Any]]:
        with self._state_lock:
            items = [e for e in self._logs if e["id"] > since_id]
        if limit > 0 and len(items) > limit:
            return items[-limit:]
        return items

    def subscribe_events(self) -> "queue.Queue[Tuple[str, Dict[str, Any]]]":
        q: "queue.Queue[Tuple[str, Dict[str, Any]]]" = queue.Queue(maxsize=64)
        with self._sse_lock:
            self._sse_subscribers.append(q)
        return q

    def unsubscribe_events(self, q: "queue.Queue[Tuple[str, Dict[str, Any]]]") -> None:
        with self._sse_lock:
            try:
                self._sse_subscribers.remove(q)
            except ValueError:
                pass

    def _broadcast_sse(self, event_name: str, payload: Dict[str, Any]) -> None:
        with self._sse_lock:
            subs = list(self._sse_subscribers)
        for q in subs:
            try:
                q.put_nowait((event_name, payload))
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait((event_name, payload))
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Device & Catalog Discovery
    # ------------------------------------------------------------------

    def list_devices(self, refresh: bool = False) -> Dict[str, Any]:
        with self._device_lock:
            if self._cached_devices is not None and not refresh:
                return dict(self._cached_devices)

            video_list: List[Dict[str, Any]] = []
            video_err = ""
            try:
                devs: List[CaptureDevice] = list_capture_devices()
                for d in devs:
                    low = d.name.lower()
                    is_cap = any(
                        kw in low for kw in ("uvc", "capture", "hdmi", "usb video", "cam link", "elgato")
                    )
                    video_list.append(
                        {
                            "index": int(d.index),
                            "name": d.name,
                            "is_capture_card": is_cap,
                            "label": f"[{d.index}] {d.name}",
                        }
                    )
            except Exception as exc:
                video_err = str(exc)

            serial_list: List[Dict[str, Any]] = []
            serial_err = ""
            try:
                from serial.tools import list_ports  # type: ignore

                for p in list_ports.comports():
                    desc = str(getattr(p, "description", "") or "")
                    hwid = str(getattr(p, "hwid", "") or "")
                    low = f"{desc} {hwid}".lower()
                    rec = any(
                        kw in low
                        for kw in ("ch340", "ch341", "cp210", "ftdi", "usb serial", "stm", "uart", "usb-serial")
                    )
                    serial_list.append(
                        {
                            "port": p.device,
                            "description": desc or p.device,
                            "hwid": hwid,
                            "recommended": rec,
                            "label": f"{p.device} - {desc or 'Serial Port'}",
                        }
                    )
            except Exception as exc:
                serial_err = str(exc)

            res = {
                "video_devices": video_list,
                "serial_ports": serial_list,
                "video_error": video_err,
                "serial_error": serial_err,
            }
            self._cached_devices = res
            return dict(res)

    def get_catalog(self) -> Dict[str, Any]:
        npcs = [
            {
                **item,
                "has_template": self.npc_library.has_name(item["name"], self.stage_catalog),
            }
            for item in self.stage_catalog.official_npc_catalog()
        ]

        stages = [
            {
                "code_name": st.code_name,
                "name_zh": st.name_zh,
                "name_en": st.name_en,
                "rows": int(st.rows),
                "cols": int(st.cols),
                "playable_cells": int(st.playable_cells),
            }
            for st in self.stage_catalog.stages
        ]

        calibrated_maps: List[str] = []
        if self.maps_dir.is_dir():
            for cf in sorted(self.maps_dir.glob("map_config_*.json")):
                calibrated_maps.append(cf.stem.replace("map_config_", ""))

        weight_files: List[str] = []
        if self.maps_dir.is_dir():
            for wf in sorted(self.maps_dir.glob("*weights*.json")):
                weight_files.append(str(wf))

        return {
            "npcs": npcs,
            "stages": stages,
            "calibrated_maps": calibrated_maps,
            "weight_files": weight_files,
        }

    # ------------------------------------------------------------------
    # State Snapshot & MJPEG Frame Store
    # ------------------------------------------------------------------

    def _build_idle_state(self) -> Dict[str, Any]:
        cfg = self.config
        try:
            scfg = cfg.validate_and_build_session_config(
                npc_library=self.npc_library, stage_catalog=self.stage_catalog
            )
            eff_stage = scfg.effective_battles_per_stage()
            levels = list(scfg.levels)
            targets = [t.label for t in scfg.npc_targets]
            tgt_lbl = (
                scfg.npc_targets[0].label
                if scfg.npc_targets
                else (scfg.start_npc.label if scfg.start_npc is not None else "")
            )
        except Exception:
            eff_stage = int(cfg.battles_per_stage)
            levels = [0]
            targets = []
            tgt_lbl = cfg.npc or ""

        return {
            "status": self._status,
            "last_error": self._last_error,
            "session_id": self._session_id,
            "uptime_sec": 0.0,
            "fps": 0.0,
            "frame_seq": self._frame_seq,
            "config": cfg.to_dict(),
            "auto_enabled": False,
            "has_hid": False,
            "has_ai": False,
            "vision": {
                "map_name": "",
                "map_label": "未运行",
                "phase": "IDLE",
                "turn_left": 0,
                "my_sp": 0,
                "enemy_sp": 0,
                "special_active": False,
                "cursor_slot": CURSOR_UNKNOWN,
                "preview": [-128, -128],
                "hand_latched": False,
                "cards": [],
            },
            "ai": {
                "top_moves": [],
                "rollout_budget": int(cfg.rollout_budget),
                "rollout_threads": int(cfg.rollout_threads),
                "compute_ms": 0.0,
            },
            "fsm": {
                "state": "IDLE",
                "usb_state": "DISCONNECTED",
                "queue": 0,
                "sent": 0,
                "target": "等待启动采集与控制器",
                "last_log": "",
            },
            "session": {
                "mode": cfg.npc_mode,
                "completed": False,
                "in_battle": False,
                "count_mode": cfg.count_mode,
                "max_battles": int(cfg.max_battles),
                "battles_per_stage": int(cfg.battles_per_stage),
                "effective_battles_per_stage": int(eff_stage),
                "global_progress": 0,
                "stage_progress": 0,
                "total_battles": 0,
                "total_wins": 0,
                "total_losses": 0,
                "total_draws": 0,
                "npcs_completed": 0,
                "last_outcome": "UNKNOWN",
                "current_npc_name": "",
                "current_npc_target": tgt_lbl,
                "npc_targets": targets,
                "npc_target_idx": 0,
                "levels": levels,
                "level_idx": 0,
                "current_target_level": int(levels[0] if levels else 0),
                "climbing_to_unlock": False,
                "locked_level_policy": cfg.locked_level,
                "loop_npcs": bool(cfg.loop_npcs),
                "post_action": "REMATCH",
                "active_deck_slot": 0,
                "active_deck_map_code": "",
                "default_deck": int(cfg.deck),
                "map_decks": dict(cfg.map_decks),
                "npc_decks": dict(cfg.npc_decks),
                "screen": "NONE",
                "screen_detail": "",
                "menu_npc_name": "",
                "menu_npc_level": 0,
                "menu_max_unlocked_level": 0,
                "last_log": "",
            },
            "recorder": None,
            "calibrated_maps": self.get_catalog()["calibrated_maps"],
        }

    def get_state(self) -> Dict[str, Any]:
        with self._state_lock:
            state = dict(self._latest_state)
            state["status"] = self._status
            state["last_error"] = self._last_error
            state["config"] = self.config.to_dict()
            state["frame_seq"] = self._frame_seq
            if self._started_at > 0 and self._status in ("STARTING", "RUNNING", "STOPPING"):
                state["uptime_sec"] = round(max(0.0, time.monotonic() - self._started_at), 1)
            return state

    def _publish_state(self, state_dict: Dict[str, Any], *, broadcast: bool = True) -> None:
        with self._state_lock:
            self._latest_state = state_dict
        if broadcast:
            self._broadcast_sse("state", state_dict)

    def _publish_frames(self, raw_frame: np.ndarray, overlay_frame: Optional[np.ndarray]) -> None:
        with self._frame_cond:
            self._frame_seq += 1
            self._latest_raw = raw_frame
            self._latest_overlay = overlay_frame
            self._jpeg_cache.clear()
            self._frame_cond.notify_all()

    def get_jpeg_frame(
        self,
        *,
        overlay: Optional[bool] = None,
        max_width: int = 1920,
        quality: int = 85,
        after_seq: int = 0,
        timeout: float = 1.0,
    ) -> Tuple[int, Optional[bytes]]:
        want_overlay = bool(self.config.debug_overlay) if overlay is None else bool(overlay)
        if want_overlay:
            self._last_overlay_req_t = time.monotonic()
        max_w = max(320, min(1920, int(max_width)))
        q = max(30, min(95, int(quality)))

        deadline = time.monotonic() + max(0.05, float(timeout))
        img: Optional[np.ndarray] = None
        use_overlay = False
        cache_key: Tuple[int, bool, int, int] = (0, False, max_w, q)
        with self._frame_cond:
            while self._frame_seq <= after_seq:
                if self._status not in ("STARTING", "RUNNING") and self._frame_seq == 0:
                    return self._frame_seq, None
                rem = deadline - time.monotonic()
                if rem <= 0:
                    if self._latest_raw is None:
                        return self._frame_seq, None
                    break
                self._frame_cond.wait(timeout=rem)

            seq = self._frame_seq
            if seq == 0 or self._latest_raw is None:
                return seq, None
            use_overlay = bool(want_overlay and self._latest_overlay is not None)
            cache_key = (seq, use_overlay, max_w, q)
            cached = self._jpeg_cache.get(cache_key)
            if cached is not None:
                return seq, cached

            img = self._latest_overlay if use_overlay else self._latest_raw

        assert img is not None
        h, w = img.shape[:2]
        if w > max_w:
            nh = max(1, int(round(h * (max_w / float(w)))))
            send_img = cv2.resize(img, (max_w, nh), interpolation=cv2.INTER_AREA)
        else:
            send_img = img

        ok, buf = cv2.imencode(".jpg", send_img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return seq, None
        jpg_bytes = buf.tobytes()
        with self._frame_cond:
            if self._frame_seq == seq:
                self._jpeg_cache[cache_key] = jpg_bytes
        return seq, jpg_bytes

    def wake_streams(self) -> None:
        with self._frame_cond:
            self._frame_cond.notify_all()

    # ------------------------------------------------------------------
    # Worker Command Marshaling
    # ------------------------------------------------------------------

    def _run_on_worker(
        self, fn: Callable[[Dict[str, Any]], Any], timeout: float = 5.0
    ) -> Any:
        fut: Future = Future()
        self._cmd_queue.put((fn, fut))
        return fut.result(timeout=timeout)

    def _drain_commands(self, ctx: Dict[str, Any]) -> None:
        while True:
            try:
                fn, fut = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            try:
                res = fn(ctx)
                if not fut.done():
                    fut.set_result(res)
            except Exception as exc:
                if not fut.done():
                    fut.set_exception(exc)

    def _fail_pending_commands(self, err_msg: str) -> None:
        while True:
            try:
                _fn, fut = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            if not fut.done():
                fut.set_exception(RuntimeError(err_msg))

    # ------------------------------------------------------------------
    # Lifecycle: Start / Stop
    # ------------------------------------------------------------------

    def start(self, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._state_lock:
            if self._status in ("STARTING", "RUNNING"):
                return self.get_state()

            if overrides:
                new_cfg = self.config.with_patch(overrides, catalog=self.stage_catalog)
                new_cfg.validate_and_build_session_config(
                    npc_library=self.npc_library, stage_catalog=self.stage_catalog
                )
                self.config = new_cfg
                self.config.save(self.settings_path)
            else:
                self.config.validate_and_build_session_config(
                    npc_library=self.npc_library, stage_catalog=self.stage_catalog
                )

            self._stop_event.clear()
            self._status = "STARTING"
            self._last_error = ""
            self._last_session_records = []
            self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._started_at = time.monotonic()
            self._latest_state = self._build_idle_state()
            self._latest_state["status"] = "STARTING"
            self._publish_state(self._latest_state)

            ready_ev = threading.Event()
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                args=(ready_ev,),
                name="TableturfWebWorker",
                daemon=True,
            )
            self._worker_thread.start()

        ready_ev.wait(timeout=10.0)
        state = self.get_state()
        if state["status"] == "ERROR":
            raise RuntimeError(state["last_error"] or "采集启动失败")
        return state

    def stop(self, timeout: float = 6.0) -> Dict[str, Any]:
        with self._state_lock:
            t = self._worker_thread
            if t is None or self._status in ("STOPPED", "ERROR"):
                self._status = "STOPPED"
                self.wake_streams()
                return self.get_state()
            self._status = "STOPPING"
            self._stop_event.set()
            self.wake_streams()

        t.join(timeout=timeout)
        with self._state_lock:
            if not t.is_alive():
                self._worker_thread = None
                if self._status == "STOPPING":
                    self._status = "STOPPED"
            st = self._build_idle_state()
            st["status"] = self._status
            st["last_error"] = self._last_error
            self._publish_state(st)
            return self.get_state()

    def _resolve_source_noninteractive(self, raw_source: str) -> Union[int, str]:
        raw = (raw_source or "").strip()
        if raw and Path(raw).is_file():
            return str(raw)
        if raw.isdigit():
            return int(raw)

        devs_info = self.list_devices(refresh=not raw)
        devs = devs_info.get("video_devices", [])
        if not devs:
            raise RuntimeError(
                "未检测到可用视频采集设备（也未提供视频/图片路径）。请检查采集卡连接。"
            )
        if not raw or raw.lower() in ("select", "auto"):
            preferred = next((d for d in devs if d.get("is_capture_card")), devs[0])
            self._append_log("CAPTURE", "info", f"自动选择采集设备: {preferred['label']}")
            return int(preferred["index"])

        q = raw.lower()
        matches = [d for d in devs if q in d["name"].lower()]
        if not matches:
            avail = ", ".join(d["label"] for d in devs)
            raise ValueError(f"未找到名称包含 '{raw}' 的采集设备。可用设备: {avail}")
        chosen = matches[0]
        if len(matches) > 1:
            self._append_log(
                "CAPTURE",
                "warn",
                f"关键字 '{raw}' 匹配多个设备，默认使用 {chosen['label']}",
            )
        return int(chosen["index"])

    def _open_capture(self, cap_src: Union[int, str], resolution: Tuple[int, int]) -> Tuple[Any, bool]:
        if self._capture_factory is not None:
            cap = self._capture_factory(cap_src)
            if not cap or not cap.isOpened():
                raise RuntimeError(f"无法打开测试采集源: {cap_src}")
            return cap, False

        if isinstance(cap_src, str):
            p = Path(cap_src)
            if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
                return _StaticImageCapture(str(p)), True

        if isinstance(cap_src, int) and sys.platform == "win32":
            cap = cv2.VideoCapture(cap_src, cv2.CAP_MSMF)
        else:
            cap = cv2.VideoCapture(cap_src)

        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频源: {cap_src}（请检查是否被 OBS 或其他窗口占用）")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap, False

    def _worker_loop(self, ready_ev: threading.Event) -> None:
        cfg = self.config
        cap = None
        ai_bridge = None
        hid_gamepad = None
        auto_fsm = None
        match_recorder: Optional[MatchAutoRecorder] = None
        winrate_tracker: Optional[WinRateTracker] = None
        ctx: Optional[Dict[str, Any]] = None

        try:
            cap_src = self._resolve_source_noninteractive(cfg.source)
            map_candidates = discover_map_configs(self.maps_dir)
            if not map_candidates:
                map_candidates = [create_default_config()]
            config = map_candidates[0]
            export_dir = None if (cfg.no_auto_map or cfg.no_save_auto_maps) else self.maps_dir

            extractor = VisionExtractor(
                config,
                map_candidates=map_candidates if not cfg.no_auto_map else None,
                enable_unseen_map_extraction=not cfg.no_auto_map,
                auto_export_maps_dir=export_dir,
            )

            cap, is_static_image = self._open_capture(cap_src, config.resolution)
            is_video_file = (
                isinstance(cap_src, str)
                and not is_static_image
                and Path(cap_src).is_file()
            )

            ai_bridge = None
            ai_weights = None
            if cfg.enable_ai or cfg.hid_port:
                try:
                    from py_bridge import (
                        AIActionType,
                        CtrlState,
                        FSMTimingConfig,
                        TableturfCoreBridge,
                        TableturfCoreFSM,
                        WeightsConfig,
                    )

                    ai_bridge = TableturfCoreBridge()
                    if cfg.weights_path:
                        ai_weights = WeightsConfig.load_json(cfg.weights_path)
                        self._append_log("AI", "info", f"已加载权重: {cfg.weights_path}")
                    else:
                        ai_weights = ai_bridge.get_default_weights()
                    self._append_log("AI", "info", f"C99 决策核已加载: {ai_bridge.lib_path.name}")
                except Exception as exc:
                    if cfg.hid_port:
                        raise RuntimeError(f"启用 HID 控制必须加载 C99 核心库: {exc}") from exc
                    self._append_log("AI", "warn", f"C99 核心库不可用，将仅运行视觉监视: {exc}")

            menu_detector = MenuDetector(
                debounce_frames=3,
                npc_library=self.npc_library,
                stage_catalog=self.stage_catalog,
                nameplate_recognizer=self.result_npc_recognizer,
            )

            hid_adapter = None
            session_automator: Optional[SessionAutomator] = None
            auto_enabled = False
            if cfg.hid_port:
                from hid_serial import SerialHidFsmAdapter, SerialHidGamepad, UsbState
                from py_bridge import FSMTimingConfig, TableturfCoreFSM

                if self._hid_factory is not None:
                    hid_gamepad = self._hid_factory(cfg.hid_port, cfg.hid_baud)
                else:
                    hid_gamepad = SerialHidGamepad(
                        port=cfg.hid_port, baudrate=cfg.hid_baud, timeout=0.3
                    )
                hid_adapter = SerialHidFsmAdapter(
                    hid_gamepad,
                    poll_interval_s=0.025,
                    on_error=lambda msg: self._append_log("HID", "error", msg),
                )
                self._append_log(
                    "HID",
                    "success",
                    f"已连接 {cfg.hid_port} (usb={hid_adapter.last_usb_state.name}, queue={hid_adapter.last_queue_count})",
                )
                if cfg.pair_on_start:
                    hid_adapter.pair_lr(confirm_a=True)
                    self._append_log("HID", "info", "已发送开机 L+R+A 手柄配对脉冲")

                fsm_timing = FSMTimingConfig.for_capture_card()
                fsm_timing.btn_hold_ms = int(cfg.hold_ms)
                fsm_timing.btn_release_ms = int(cfg.release_ms)
                fsm_timing.settle_wait_ms = int(cfg.settle_ms)
                fsm_timing.preview_timeout_ms = int(cfg.preview_timeout_ms)

                auto_fsm = TableturfCoreFSM(
                    ai_bridge,
                    push_btn=hid_adapter.push_btn,
                    is_queue_empty=hid_adapter.is_queue_empty,
                    clear_queue=hid_adapter.clear_queue,
                    get_tick_ms=hid_adapter.get_tick_ms,
                    on_log=lambda msg: self._append_log("FSM", "info", msg),
                    weights=ai_weights,
                    timing=fsm_timing,
                )
                if cfg.enable_menu_auto:
                    session_cfg = cfg.validate_and_build_session_config(
                        npc_library=self.npc_library,
                        stage_catalog=self.stage_catalog,
                    )
                    session_automator = SessionAutomator(
                        session_cfg,
                        push_btn=hid_adapter.push_btn,
                        is_queue_empty=hid_adapter.is_queue_empty,
                        clear_queue=hid_adapter.clear_queue,
                        get_tick_ms=hid_adapter.get_tick_ms,
                        on_log=lambda msg: self._append_log("SESSION", "info", msg),
                        stage_catalog=self.stage_catalog,
                    )
                auto_enabled = bool(cfg.auto_start_pilot)
                self._append_log(
                    "AUTO",
                    "info",
                    f"闭环控制已就绪 (当前状态: {'自动对战中' if auto_enabled else '已暂停'})",
                )

            if cfg.auto_record or cfg.save_losses or cfg.save_wins:
                match_recorder = MatchAutoRecorder(
                    save_root=self.match_dir,
                    auto_save_losses=bool(cfg.save_losses),
                    auto_save_wins=bool(cfg.save_wins),
                )

            if cfg.enable_stats:
                winrate_tracker = WinRateTracker(
                    stats_dir=self.stats_dir,
                    deck_config=cfg.to_deck_map_config(),
                    catalog=self.stage_catalog,
                    session_id=self._session_id,
                    default_deck_slot=cfg.deck,
                )

            deck_ctx_tracker = DeckSelectContextTracker()
            result_npc_voter = ResultNpcVoter()
            ema_fps = 0.0
            prev_t = time.perf_counter()
            last_sse_t = 0.0
            last_sse_sig: Tuple[Any, ...] = ()

            ctx: Dict[str, Any] = {
                "extractor": extractor,
                "config": config,
                "map_candidates": map_candidates,
                "menu_detector": menu_detector,
                "ai_bridge": ai_bridge,
                "ai_weights": ai_weights,
                "hid_gamepad": hid_gamepad,
                "hid_adapter": hid_adapter,
                "auto_fsm": auto_fsm,
                "session_automator": session_automator,
                "match_recorder": match_recorder,
                "winrate_tracker": winrate_tracker,
                "auto_enabled": auto_enabled,
                "cached_ai_moves": None,
                "last_ai_compute_ms": 0.0,
                "last_ai_turn": -1,
                "last_ai_phase": None,
                "last_ai_sp": -1,
                "last_ai_special_sig": None,
                "hand_settle_frames": 0,
                "mulligan_settle_frames": 0,
                "reject_banner_frames": 0,
                "last_active_deck_slot": 0,
                "last_frame": None,
                "last_vis": None,
                "last_res": None,
                "last_menu_res": MenuDetectionResult(),
                "last_fsm_hud": None,
                "last_rec_hud": None,
                "last_session_hud": None,
                "ema_fps": 0.0,
                "manual_stick": self._default_manual_stick(),
            }

            with self._state_lock:
                self._status = "RUNNING"
                self._last_error = ""
            self._publish_state(self._build_running_state(ctx), broadcast=True)
            ready_ev.set()
            self._append_log("CAPTURE", "success", "视频采集与视觉识别管线已启动。")

            def _sync_tracker_context(
                cfg_obj: WebRuntimeConfig,
                *,
                npc_hint: str = "",
                active_slot: int = 0,
            ) -> None:
                deck_cfg = cfg_obj.to_deck_map_config()
                eff_slot = int(active_slot or ctx.get("last_active_deck_slot") or cfg_obj.deck or 0)
                cards = deck_cfg.get_deck_card_numbers(eff_slot)
                sa = ctx["session_automator"]
                wt = ctx["winrate_tracker"]
                sa_npc = sa.active_npc_name if sa is not None else ""
                wt_npc = wt.last_recorded_npc_name if wt is not None else ""
                eff_npc = npc_hint or sa_npc or wt_npc or cfg_obj.npc
                sync_tracker_match_context(
                    ctx["extractor"].deck_tracker,
                    deck_cards=cards,
                    npc_name=eff_npc,
                    catalog=self.stage_catalog,
                )

            _sync_tracker_context(cfg)

            def _compute_ai_moves(pkt: TableturfStatePacket):
                bridge = ctx["ai_bridge"]
                if bridge is None:
                    return None
                cur_cfg = self.config
                r_budget = int(cur_cfg.rollout_budget)
                r_threads = int(cur_cfg.rollout_threads)
                w = ctx["ai_weights"]
                t_ai0 = time.perf_counter()
                match_ctx = ctx["extractor"].deck_tracker.build_match_context(
                    rollout_budget=r_budget
                )
                moves = None
                if pkt.game_phase == GamePhase.MULLIGAN:
                    moves = [bridge.compute_best_move(pkt, w, match_ctx=match_ctx)]
                elif pkt.game_phase == GamePhase.TURN_HAND:
                    if r_budget > 0 and getattr(bridge, "has_rollout_api", False):
                        top = bridge.compute_top_moves_rollout(
                            pkt,
                            w,
                            max_moves=4,
                            match_ctx=match_ctx,
                            num_threads=(r_threads if r_threads > 0 else None),
                        )
                    else:
                        top = bridge.compute_top_moves(
                            pkt, w, max_moves=4, match_ctx=match_ctx
                        )
                    if not top:
                        moves = [bridge.compute_best_move(pkt, w, match_ctx=match_ctx)]
                    else:
                        moves = top
                ctx["last_ai_compute_ms"] = (time.perf_counter() - t_ai0) * 1000.0
                return moves

            ctx["compute_ai_moves"] = _compute_ai_moves
            ctx["sync_tracker_context"] = _sync_tracker_context

            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                self._drain_commands(ctx)
                self._service_manual_stick(ctx)
                if self._stop_event.is_set():
                    break

                cur_cfg = self.config
                ok, frame = cap.read()
                if not ok:
                    if is_video_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    if not ok:
                        self._append_log("CAPTURE", "warn", "视频流读取结束或采集卡断开。")
                        break

                auto_fsm = ctx["auto_fsm"]
                hid_adapter = ctx["hid_adapter"]
                session_automator = ctx["session_automator"]
                match_recorder = ctx["match_recorder"]
                auto_enabled = bool(ctx["auto_enabled"])
                extractor = ctx["extractor"]
                config = ctx["config"]

                track_slot = None
                track_rot = None
                if auto_fsm is not None and auto_enabled:
                    from py_bridge import AIActionType, CtrlState

                    fsm_st = auto_fsm.state
                    if fsm_st in (
                        CtrlState.EXEC_MACRO,
                        CtrlState.WAIT_SETTLE,
                        CtrlState.VISUAL_VERIFY,
                    ):
                        adec = auto_fsm.active_decision
                        if adec.action_type == AIActionType.PLACE:
                            track_slot = int(adec.card_slot)
                            track_rot = int(adec.rotation)

                prev_exported = (
                    extractor.map_detector.last_exported_path
                    if extractor.map_detector is not None
                    else None
                )
                if session_automator is not None and extractor.map_detector is not None:
                    extractor.set_expected_map(
                        self.stage_catalog.find_map_config(
                            session_automator.active_deck_map_code,
                            extractor.map_detector.candidates,
                        )
                    )
                res = extractor.process_frame(
                    frame,
                    target_slot=track_slot,
                    target_rotation=track_rot,
                )
                if res.map_switched:
                    config = extractor.config
                    ctx["config"] = config
                    if extractor.map_detector is not None:
                        ctx["map_candidates"] = extractor.map_detector.candidates
                    ctx["cached_ai_moves"] = None
                    ctx["hand_settle_frames"] = 0
                    if (
                        extractor.map_detector is not None
                        and extractor.map_detector.last_exported_path != prev_exported
                    ):
                        self._append_log(
                            "MAP",
                            "success",
                            f"提取并缓存新地图 -> {extractor.map_detector.last_exported_path}",
                        )
                    else:
                        self._append_log("MAP", "info", f"自动切换地图 -> {config.map_name}")

                menu_res = menu_detector.update(
                    frame, battle_phase=res.packet.game_phase, turn_left=res.packet.turn_left
                )
                debounced_obs_deck_slot = deck_ctx_tracker.update_menu(menu_res)
                if (
                    menu_res.screen in DOJO_LOBBY_SCREENS
                    or menu_res.raw_screen in DOJO_LOBBY_SCREENS
                    or menu_detector._has_dojo_rank_bar(frame)
                ):
                    res.packet.game_phase = GamePhase.IDLE_OR_LOADING
                elif (
                    menu_res.screen in (MenuScreen.DECK_SELECT, MenuScreen.CONTINUE_DIALOG)
                    or menu_res.raw_screen in (MenuScreen.DECK_SELECT, MenuScreen.CONTINUE_DIALOG)
                ) and res.packet.game_phase in (
                    GamePhase.MULLIGAN,
                    GamePhase.TURN_HAND,
                    GamePhase.TURN_BOARD,
                ):
                    res.packet.game_phase = GamePhase.IDLE_OR_LOADING

                cur_phase = res.packet.game_phase
                map_confirmed = bool(
                    res.map_switched
                    or (cur_cfg.no_auto_map)
                    or (
                        cur_phase == GamePhase.TURN_HAND
                        and res.packet.special_active == 0
                        and extractor.map_detector is not None
                        and extractor.map_detector.last_scores
                        and extractor.map_detector.last_scores[0].map_name == config.map_name
                        and extractor.map_detector.last_scores[0].score
                        >= extractor.map_detector.min_score
                    )
                )
                if (
                    map_confirmed
                    and session_automator is not None
                    and cur_phase in (GamePhase.MULLIGAN, GamePhase.TURN_HAND, GamePhase.TURN_BOARD)
                ):
                    st_cfg = self.stage_catalog.identify_map_config(config)
                    session_automator.observe_battle_map(
                        st_cfg.code_name if st_cfg is not None else config.map_name
                    )

                if cur_phase == GamePhase.TURN_HAND and res.hand_result.latched:
                    ctx["hand_settle_frames"] += 1
                else:
                    ctx["hand_settle_frames"] = 0

                if cur_phase == GamePhase.MULLIGAN:
                    ctx["mulligan_settle_frames"] += 1
                else:
                    ctx["mulligan_settle_frames"] = 0

                _sync_tracker_context(
                    cur_cfg,
                    npc_hint=menu_res.npc_name,
                    active_slot=int(ctx.get("last_active_deck_slot") or debounced_obs_deck_slot or 0),
                )

                if ctx["ai_bridge"] is not None:
                    cur_turn = res.packet.turn_left
                    cur_sp = res.packet.my_sp
                    cur_special_sig = res.board_result.persistent_special.tobytes()

                    need_recompute = False
                    if (
                        cur_phase == GamePhase.MULLIGAN
                        and ctx["last_ai_phase"] != GamePhase.MULLIGAN
                    ):
                        need_recompute = True
                    elif cur_phase == GamePhase.TURN_HAND and res.hand_result.latched:
                        if (
                            ctx["cached_ai_moves"] is None
                            or ctx["last_ai_phase"] != GamePhase.TURN_HAND
                            or cur_turn != ctx["last_ai_turn"]
                            or cur_sp != ctx["last_ai_sp"]
                            or cur_special_sig != ctx["last_ai_special_sig"]
                            or ctx["hand_settle_frames"] == 5
                        ):
                            need_recompute = True
                    elif cur_phase not in (
                        GamePhase.TURN_HAND,
                        GamePhase.TURN_BOARD,
                        GamePhase.MULLIGAN,
                    ):
                        ctx["cached_ai_moves"] = None
                        ctx["last_ai_phase"] = cur_phase
                        ctx["last_ai_special_sig"] = None

                    if need_recompute:
                        ctx["cached_ai_moves"] = _compute_ai_moves(res.packet)
                        ctx["last_ai_phase"] = cur_phase
                        ctx["last_ai_turn"] = cur_turn
                        ctx["last_ai_sp"] = cur_sp
                        ctx["last_ai_special_sig"] = cur_special_sig

                if (
                    menu_res.screen != MenuScreen.RESULT_SCORE
                    and menu_res.raw_screen != MenuScreen.RESULT_SCORE
                ):
                    result_npc_voter.reset()

                frame_result_npc: Optional[str] = None

                def _resolve_result_npc() -> str:
                    nonlocal frame_result_npc
                    if frame_result_npc is None:
                        st_hint = ""
                        if winrate_tracker is not None:
                            st_hint = winrate_tracker.current_stage_hint()
                        elif map_confirmed:
                            st_c = self.stage_catalog.identify_map_config(config)
                            st_hint = st_c.code_name if st_c is not None else ""
                        match = self.result_npc_recognizer.recognize(frame, stage_code=st_hint)
                        consensus = result_npc_voter.observe(match)
                        frame_result_npc = consensus or match.npc_name
                    return frame_result_npc

                if menu_res.raw_screen == MenuScreen.RESULT_SCORE:
                    _resolve_result_npc()

                fsm_hud = None
                session_hud = None
                if auto_fsm is not None and hid_adapter is not None:
                    from hid_serial import UsbState
                    from py_bridge import AIActionType, CtrlState

                    hid_adapter.periodic_heartbeat(1.0)
                    if ctx["auto_enabled"] and hid_adapter.last_usb_state == UsbState.READY:
                        session_owns_tick = (
                            session_automator is not None
                            and should_session_own_tick(
                                battle_phase=cur_phase,
                                menu_screen=menu_res.screen,
                                fsm_is_idle=(auto_fsm.state == CtrlState.IDLE),
                                post_battle_pending=session_automator.is_post_battle_pending,
                            )
                        )
                        if not session_owns_tick:
                            if session_automator is not None and cur_phase in (
                                GamePhase.MULLIGAN,
                                GamePhase.TURN_HAND,
                                GamePhase.TURN_BOARD,
                            ):
                                session_automator.observe_battle(res.packet)
                            if (
                                auto_fsm.state == CtrlState.WAIT_NEXT_TURN
                                and cur_phase == GamePhase.TURN_BOARD
                                and hid_adapter.is_queue_empty()
                                and extractor.hand_detector.detect_turn_board_reject_banner(frame)
                            ):
                                ctx["reject_banner_frames"] += 1
                                if ctx["reject_banner_frames"] >= 3:
                                    auto_fsm.notify_move_rejected()
                                    ctx["reject_banner_frames"] = 0
                            else:
                                ctx["reject_banner_frames"] = 0

                            can_step = True
                            if auto_fsm.state == CtrlState.IDLE:
                                if cur_phase == GamePhase.TURN_HAND:
                                    waiting_special = (
                                        res.board_result.pending_special_latch
                                        and ctx["hand_settle_frames"] < 22
                                    )
                                    can_step = (
                                        res.hand_result.latched
                                        and ctx["hand_settle_frames"] >= 5
                                        and (not waiting_special)
                                        and (not res.map_switched)
                                        and res.packet.cursor_slot != CURSOR_UNKNOWN
                                    )
                                elif cur_phase == GamePhase.MULLIGAN:
                                    can_step = ctx["mulligan_settle_frames"] >= 5
                            if can_step:
                                auto_fsm.set_match_context(
                                    extractor.deck_tracker.build_match_context(rollout_budget=0)
                                )
                                cached_moves = ctx["cached_ai_moves"]
                                auto_fsm.step(
                                    res.packet,
                                    precomputed_moves=(
                                        cached_moves
                                        if cur_phase == GamePhase.TURN_HAND and cached_moves
                                        else None
                                    ),
                                )
                        else:
                            ctx["reject_banner_frames"] = 0
                            if auto_fsm.state != CtrlState.IDLE:
                                auto_fsm.reset()
                            assert session_automator is not None
                            sres = session_automator.step(frame, res.packet, menu_res)
                            if sres.selected_deck_slot > 0:
                                deck_ctx_tracker.confirm(sres.selected_deck_slot)
                                debounced_obs_deck_slot = None
                                if winrate_tracker is not None:
                                    winrate_tracker.set_deck_context(
                                        deck_slot=sres.selected_deck_slot
                                    )
                                if match_recorder is not None:
                                    match_recorder.set_match_context(
                                        deck_slot=sres.selected_deck_slot,
                                        deck_name=cur_cfg.to_deck_map_config().get_deck_name(
                                            sres.selected_deck_slot
                                        ),
                                    )
                                if (
                                    ctx["last_active_deck_slot"] > 0
                                    and sres.selected_deck_slot != ctx["last_active_deck_slot"]
                                ):
                                    extractor.deck_tracker.reset_session()
                                ctx["last_active_deck_slot"] = sres.selected_deck_slot
                                _sync_tracker_context(
                                    cur_cfg,
                                    npc_hint=menu_res.npc_name,
                                    active_slot=sres.selected_deck_slot,
                                )
                            if (
                                sres.recorded_outcome != MatchOutcome.UNKNOWN
                                and winrate_tracker is not None
                            ):
                                res_npc = _resolve_result_npc()
                                stat_rec = winrate_tracker.record_result(
                                    sres.recorded_outcome.name,
                                    result_npc_name=res_npc,
                                )
                                if stat_rec is not None:
                                    self._last_session_records = list(
                                        winrate_tracker.session_records
                                    )
                                    self._append_log(
                                        "STATS",
                                        "success" if stat_rec.outcome == "WIN" else "info",
                                        f"完成 #{len(winrate_tracker.session_records)}: {stat_rec.outcome} | "
                                        f"NPC={stat_rec.npc_name or '-'} Lv.{stat_rec.npc_level or '-'} | "
                                        f"地图={self.stage_catalog.format_stage_label(stat_rec.map_code or stat_rec.raw_map_name)} | "
                                        f"卡组={format_deck_label(stat_rec.deck_slot, stat_rec.deck_name)}",
                                    )
                            if sres.should_pause:
                                ctx["auto_enabled"] = False
                                auto_fsm.reset()
                                self._append_log(
                                    "SESSION",
                                    "warn",
                                    f"任务完成/自动暂停: {sres.log or session_automator.format_summary()}",
                                )
                    else:
                        ctx["reject_banner_frames"] = 0

                    cur_fsm_state = auto_fsm.state
                    adec = auto_fsm.active_decision
                    if cur_fsm_state != CtrlState.IDLE and adec.action_type == AIActionType.PLACE:
                        reloc_str = (
                            f" reloc={auto_fsm.relocate_retries}"
                            if auto_fsm.relocate_retries > 0
                            else ""
                        )
                        tgt_str = (
                            f"S{adec.card_slot} R{adec.rotation} "
                            f"{'SP' if adec.use_sp else 'NM'} @({adec.anchor_row},{adec.anchor_col}) "
                            f"retry={auto_fsm.verify_retries}{reloc_str}"
                        )
                    elif cur_fsm_state != CtrlState.IDLE and adec.action_type == AIActionType.PASS:
                        tgt_str = f"PASS (丢弃 S{adec.card_slot})"
                    else:
                        tgt_str = "等待手牌/换牌阶段就绪"

                    fsm_hud = {
                        "enabled": bool(ctx["auto_enabled"]),
                        "state": cur_fsm_state.name,
                        "port": cur_cfg.hid_port,
                        "usb_state": hid_adapter.last_usb_state.name,
                        "queue": int(hid_adapter.last_queue_count),
                        "sent": int(hid_adapter.total_pushed),
                        "target": tgt_str,
                        "last_log": auto_fsm.last_log or "FSM 待命中",
                    }
                    if session_automator is not None:
                        session_hud = session_automator.get_hud_status(menu_res)

                dt = t0 - prev_t
                prev_t = t0
                if dt > 0:
                    inst_fps = 1.0 / dt
                    ema_fps = inst_fps if ema_fps == 0.0 else 0.9 * ema_fps + 0.1 * inst_fps
                ctx["ema_fps"] = ema_fps

                cached_ai_moves = ctx["cached_ai_moves"]
                ai_summary_str = ""
                if cached_ai_moves:
                    m0 = cached_ai_moves[0]
                    ai_summary_str = (
                        f"AI#{m0.action_type.name} S{m0.card_slot} R{m0.rotation} "
                        f"{'SP' if m0.use_sp else 'NM'} ({m0.anchor_row},{m0.anchor_col}) TOT={m0.total_score}"
                    )

                rec_hud = match_recorder.get_hud_status() if match_recorder is not None else None
                need_overlay = bool(
                    cur_cfg.debug_overlay or (time.monotonic() - self._last_overlay_req_t) < 3.0
                )
                vis = None
                if need_overlay:
                    vis = render_debug_overlay(
                        frame,
                        config,
                        res.packet,
                        res.preview_result,
                        fps=ema_fps,
                        ai_moves=cached_ai_moves,
                        fsm_status=fsm_hud,
                        rec_status=rec_hud,
                        session_status=session_hud,
                        ai_meta={
                            "rollout_budget": int(self.config.rollout_budget),
                            "compute_ms": float(ctx.get("last_ai_compute_ms", 0.0)),
                        },
                    )

                eff_lvl_npc = menu_res.npc_name or (
                    session_automator.active_npc_name
                    if (session_automator is not None and session_automator.has_fresh_dojo_npc)
                    else ""
                )

                if match_recorder is not None:
                    if (
                        menu_res.screen == MenuScreen.NPC_LEVEL_SELECT
                        and menu_res.raw_screen == MenuScreen.NPC_LEVEL_SELECT
                    ):
                        match_recorder.set_match_context(
                            npc_name=eff_lvl_npc, npc_level=menu_res.npc_level
                        )
                    elif (
                        menu_res.screen == MenuScreen.NPC_LIST
                        and menu_res.raw_screen == MenuScreen.NPC_LIST
                        and menu_res.stable_frames >= 4
                    ):
                        match_recorder.set_match_context(
                            npc_name=menu_res.npc_name,
                            clear_npc=(not menu_res.npc_name),
                        )
                    elif debounced_obs_deck_slot is not None:
                        match_recorder.set_match_context(
                            deck_slot=debounced_obs_deck_slot,
                            deck_name=cur_cfg.to_deck_map_config().get_deck_name(
                                debounced_obs_deck_slot
                            ),
                        )

                    rec_notice = match_recorder.on_frame(
                        packet=res.packet,
                        map_name=config.map_name,
                        raw_frame=frame,
                        overlay_frame=vis,
                        fsm_log=(auto_fsm.last_log if auto_fsm is not None else ""),
                        ai_summary=ai_summary_str,
                        hand_settled=(ctx["hand_settle_frames"] >= 5),
                    )
                    if rec_notice:
                        self._append_log("REC", "info", rec_notice)

                    if (
                        menu_res.screen == MenuScreen.RESULT_SCORE
                        and menu_res.raw_screen == MenuScreen.RESULT_SCORE
                        and menu_res.result_ready
                        and menu_res.stable_frames >= 2
                        and menu_res.match_outcome != MatchOutcome.UNKNOWN
                    ):
                        res_npc = _resolve_result_npc()
                        if not res_npc and winrate_tracker is not None:
                            res_npc = winrate_tracker.last_recorded_npc_name
                        res_deck_slot = int(ctx.get("last_active_deck_slot") or 0) or int(cur_cfg.deck)
                        res_deck_name = (
                            cur_cfg.to_deck_map_config().get_deck_name(res_deck_slot)
                            if res_deck_slot > 0
                            else ""
                        )
                        res_notice = match_recorder.on_match_result(
                            menu_res.match_outcome.name,
                            result_ready=True,
                            raw_frame=frame,
                            overlay_frame=vis,
                            npc_name=res_npc,
                            deck_slot=res_deck_slot,
                            deck_name=res_deck_name,
                            extra=ctx["extractor"].deck_tracker.belief_log_summary(),
                        )
                        if res_notice:
                            self._append_log("REC", "info", res_notice)

                if winrate_tracker is not None:
                    if (
                        menu_res.screen == MenuScreen.NPC_LIST
                        and menu_res.raw_screen == MenuScreen.NPC_LIST
                        and menu_res.stable_frames >= 4
                    ):
                        winrate_tracker.on_npc_list(menu_res.npc_name)
                    elif (
                        menu_res.screen == MenuScreen.NPC_LEVEL_SELECT
                        and menu_res.raw_screen == MenuScreen.NPC_LEVEL_SELECT
                    ):
                        winrate_tracker.set_lobby_context(
                            npc_name=eff_lvl_npc, npc_level=menu_res.npc_level
                        )
                    elif (
                        menu_res.screen == MenuScreen.DECK_SELECT
                        and menu_res.raw_screen == MenuScreen.DECK_SELECT
                    ):
                        if menu_res.deck_map_code:
                            winrate_tracker.set_lobby_context(map_code=menu_res.deck_map_code)
                        if debounced_obs_deck_slot is not None:
                            winrate_tracker.set_deck_context(deck_slot=debounced_obs_deck_slot)

                    winrate_tracker.on_battle_frame(
                        res.packet,
                        config,
                        map_confirmed=map_confirmed,
                    )

                    if (
                        menu_res.screen == MenuScreen.RESULT_SCORE
                        and menu_res.raw_screen == MenuScreen.RESULT_SCORE
                        and menu_res.result_ready
                        and menu_res.stable_frames >= 2
                        and menu_res.match_outcome != MatchOutcome.UNKNOWN
                    ):
                        res_npc = _resolve_result_npc()
                        stat_rec = winrate_tracker.record_result(
                            menu_res.match_outcome.name,
                            result_npc_name=res_npc,
                        )
                        if stat_rec is not None:
                            self._last_session_records = list(winrate_tracker.session_records)
                            self._append_log(
                                "STATS",
                                "success" if stat_rec.outcome == "WIN" else "info",
                                f"完成 #{len(winrate_tracker.session_records)}: {stat_rec.outcome} | "
                                f"NPC={stat_rec.npc_name or '-'} Lv.{stat_rec.npc_level or '-'} | "
                                f"地图={self.stage_catalog.format_stage_label(stat_rec.map_code or stat_rec.raw_map_name)} | "
                                f"卡组={format_deck_label(stat_rec.deck_slot, stat_rec.deck_name)}",
                            )

                ctx["last_frame"] = frame
                ctx["last_vis"] = vis
                ctx["last_res"] = res
                ctx["last_menu_res"] = menu_res
                ctx["last_fsm_hud"] = fsm_hud
                ctx["last_rec_hud"] = rec_hud
                ctx["last_session_hud"] = session_hud

                self._publish_frames(frame, vis)

                state_snap = self._build_running_state(ctx)
                now_mono = time.monotonic()
                sig = (
                    state_snap["vision"]["phase"],
                    state_snap["vision"]["turn_left"],
                    state_snap["vision"]["map_name"],
                    state_snap["auto_enabled"],
                    state_snap["fsm"]["state"],
                    state_snap["session"]["screen"],
                    state_snap["session"]["total_battles"],
                    state_snap["session"]["post_action"],
                )
                need_sse = (sig != last_sse_sig) or ((now_mono - last_sse_t) >= 0.2)
                self._publish_state(state_snap, broadcast=need_sse)
                if need_sse:
                    last_sse_t = now_mono
                    last_sse_sig = sig

                target_fps = 10.0 if is_static_image else (cur_cfg.fps_limit or 0.0)
                min_period = 1.0 / target_fps if target_fps > 0 else 0.0
                elapsed = time.perf_counter() - t0
                if min_period > elapsed:
                    if ctx["manual_stick"]["active"]:
                        sleep_end = t0 + min_period
                        while not self._stop_event.is_set():
                            rem = sleep_end - time.perf_counter()
                            if rem <= 0:
                                break
                            self._stop_event.wait(min(0.025, rem))
                            if self._stop_event.is_set():
                                break
                            self._drain_commands(ctx)
                            self._service_manual_stick(ctx)
                    else:
                        self._stop_event.wait(min_period - elapsed)

        except Exception as exc:
            with self._state_lock:
                self._status = "ERROR"
                self._last_error = str(exc)
            ready_ev.set()
            self._append_log("SYSTEM", "error", f"运行错误: {exc}")
            self._fail_pending_commands(str(exc))
        finally:
            self._fail_pending_commands("采集运行已结束")
            if winrate_tracker is not None and winrate_tracker.session_records:
                self._last_session_records = list(winrate_tracker.session_records)
                try:
                    paths = winrate_tracker.generate_exit_reports()
                    if paths is not None:
                        self._append_log(
                            "STATS",
                            "success",
                            f"已生成胜率报告: {paths['latest_md'].name}",
                        )
                except Exception as exc:
                    self._append_log("STATS", "warn", f"生成胜率报告失败: {exc}")
            final_mr: Optional[MatchAutoRecorder] = (
                ctx["match_recorder"] if ctx is not None else match_recorder
            )
            if final_mr is not None:
                try:
                    final_mr.close()
                except Exception:
                    pass
            if auto_fsm is not None:
                try:
                    auto_fsm.reset()
                except Exception:
                    pass
            if hid_gamepad is not None:
                try:
                    hid_gamepad.close()
                except Exception:
                    pass
            final_bridge = ctx["ai_bridge"] if ctx is not None else ai_bridge
            if final_bridge is not None:
                try:
                    final_bridge.close()
                except Exception:
                    pass
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

            with self._state_lock:
                if self._status != "ERROR":
                    self._status = "STOPPED"
                idle = self._build_idle_state()
                idle["status"] = self._status
                idle["last_error"] = self._last_error
                self._publish_state(idle, broadcast=True)
            self.wake_streams()

    def _build_running_state(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        cfg = self.config
        res = ctx["last_res"]
        menu_res: MenuDetectionResult = ctx["last_menu_res"]
        config: MapConfig = ctx["config"]
        session_automator: Optional[SessionAutomator] = ctx["session_automator"]
        winrate_tracker: Optional[WinRateTracker] = ctx["winrate_tracker"]
        match_recorder: Optional[MatchAutoRecorder] = ctx["match_recorder"]
        fsm_hud = ctx["last_fsm_hud"]
        cached_ai_moves = ctx["cached_ai_moves"] or []

        st_info = self.stage_catalog.identify_map_config(config)
        map_label = st_info.display_name if st_info is not None else config.map_name

        pkt = res.packet if res is not None else TableturfStatePacket()
        cards_info: List[Dict[str, Any]] = []
        if res is not None:
            for slot_idx, c in enumerate(pkt.hand):
                cards_info.append(
                    {
                        "slot": slot_idx,
                        "valid": bool(c.valid),
                        "count": int(np.count_nonzero(c.grid != 0)) if c.valid else 0,
                        "sp_cost": int(c.sp_cost),
                        "grid": c.grid.tolist(),
                    }
                )

        top_moves_info: List[Dict[str, Any]] = []
        for rank, mv in enumerate(cached_ai_moves[:4], start=1):
            bd = mv.breakdown
            top_moves_info.append(
                {
                    "rank": rank,
                    "action": mv.action_type.name,
                    "card_slot": int(mv.card_slot),
                    "rotation": int(mv.rotation),
                    "use_sp": bool(mv.use_sp),
                    "anchor": [int(mv.anchor_row), int(mv.anchor_col)],
                    "total_score": int(mv.total_score),
                    "breakdown": {
                        "area": int(bd.area_score),
                        "territory": int(bd.territory_score),
                        "frontier": int(bd.frontier_score),
                        "sp_gain": int(bd.sp_gain_score),
                        "enemy_sp": int(bd.enemy_sp_penalty),
                        "ply2": int(bd.ply2_score),
                        "nnue": int(bd.nnue_score),
                    },
                }
            )

        if session_automator is not None:
            sess_info = session_automator.get_web_status(menu_res)
        else:
            sess_recs = winrate_tracker.session_records if winrate_tracker is not None else []
            wins = sum(1 for r in sess_recs if r.outcome == "WIN")
            losses = sum(1 for r in sess_recs if r.outcome == "LOSE")
            draws = sum(1 for r in sess_recs if r.outcome == "DRAW")
            sess_info = self._build_idle_state()["session"]
            sess_info["mode"] = "monitor"
            sess_info["total_battles"] = len(sess_recs)
            sess_info["total_wins"] = wins
            sess_info["total_losses"] = losses
            sess_info["total_draws"] = draws
            sess_info["screen"] = menu_res.screen.name if menu_res is not None else "NONE"
            sess_info["menu_npc_name"] = menu_res.npc_name if menu_res is not None else ""
            sess_info["menu_npc_level"] = int(menu_res.npc_level) if menu_res is not None else 0
            sess_info["menu_max_unlocked_level"] = (
                int(menu_res.max_unlocked_level) if menu_res is not None else 0
            )
            if menu_res is not None and menu_res.screen != MenuScreen.NONE:
                sess_info["screen_detail"] = (
                    f"{menu_res.npc_name} Lv.{menu_res.npc_level}".strip()
                    if menu_res.npc_name
                    else menu_res.screen.name
                )

        if fsm_hud is None:
            fsm_hud = {
                "enabled": False,
                "state": "MONITOR",
                "port": cfg.hid_port,
                "usb_state": "DISCONNECTED",
                "queue": 0,
                "sent": 0,
                "target": "仅监视模式（未连接 HID 串口）",
                "last_log": "",
            }

        return {
            "status": self._status,
            "last_error": self._last_error,
            "session_id": self._session_id,
            "uptime_sec": round(max(0.0, time.monotonic() - self._started_at), 1),
            "fps": round(float(ctx["ema_fps"]), 1),
            "frame_seq": self._frame_seq,
            "config": cfg.to_dict(),
            "auto_enabled": bool(ctx["auto_enabled"]),
            "has_hid": ctx["hid_adapter"] is not None,
            "has_ai": ctx["ai_bridge"] is not None,
            "vision": {
                "map_name": config.map_name,
                "map_label": map_label,
                "phase": pkt.game_phase.name,
                "turn_left": int(pkt.turn_left),
                "my_sp": int(pkt.my_sp),
                "enemy_sp": int(pkt.deck_info.enemy_sp),
                "special_active": bool(pkt.special_active),
                "cursor_slot": int(pkt.cursor_slot),
                "preview": [int(pkt.preview_row), int(pkt.preview_col)],
                "hand_latched": bool(res.hand_result.latched) if res is not None else False,
                "cards": cards_info,
            },
            "ai": {
                "top_moves": top_moves_info,
                "rollout_budget": int(cfg.rollout_budget),
                "rollout_threads": int(cfg.rollout_threads),
                "compute_ms": round(float(ctx.get("last_ai_compute_ms", 0.0)), 1),
            },
            "fsm": fsm_hud,
            "session": sess_info,
            "recorder": match_recorder.get_hud_status() if match_recorder is not None else None,
            "calibrated_maps": [c.map_name for c in ctx["map_candidates"]],
        }

    # ------------------------------------------------------------------
    # Hot Configuration & Live Controls
    # ------------------------------------------------------------------

    def hot_update_session(
        self, patch: Dict[str, Any], persist_map_decks: bool = False
    ) -> Dict[str, Any]:
        reset_stage = bool(patch.get("reset_stage_progress", False))
        with self._state_lock:
            new_cfg = self.config.with_patch(patch, catalog=self.stage_catalog)
            new_session_cfg = new_cfg.validate_and_build_session_config(
                npc_library=self.npc_library,
                stage_catalog=self.stage_catalog,
            )
            running = self._status in ("STARTING", "RUNNING")

        if not running:
            with self._state_lock:
                self.config = new_cfg
                self.config.save(self.settings_path)
                if persist_map_decks:
                    new_cfg.to_deck_map_config().save(self.map_decks_path)
                st = self._build_idle_state()
                self._publish_state(st)
            self._append_log("CONFIG", "info", "已保存对战与对局配置（下次启动生效）。")
            return {"ok": True, "hot_applied": False, "state": self.get_state()}

        def _apply(ctx: Dict[str, Any]) -> Dict[str, Any]:
            with self._state_lock:
                self.config = new_cfg
                self.config.save(self.settings_path)
                if persist_map_decks:
                    new_cfg.to_deck_map_config().save(self.map_decks_path)

            sa: Optional[SessionAutomator] = ctx["session_automator"]
            wt: Optional[WinRateTracker] = ctx["winrate_tracker"]
            auto_fsm = ctx["auto_fsm"]
            info: Dict[str, Any] = {}
            if sa is not None:
                info = sa.update_config(new_session_cfg, reset_stage_progress=reset_stage)
            if wt is not None:
                wt.deck_config = new_cfg.to_deck_map_config()
                wt.default_deck_slot = int(new_cfg.deck)
            if auto_fsm is not None:
                from py_bridge import FSMTimingConfig

                ft = FSMTimingConfig.for_capture_card()
                ft.btn_hold_ms = int(new_cfg.hold_ms)
                ft.btn_release_ms = int(new_cfg.release_ms)
                ft.settle_wait_ms = int(new_cfg.settle_ms)
                ft.preview_timeout_ms = int(new_cfg.preview_timeout_ms)
                auto_fsm.set_timing(ft)

            snap = self._build_running_state(ctx)
            self._publish_state(snap, broadcast=True)
            return info

        info = self._run_on_worker(_apply)
        self._append_log("CONFIG", "success", "策略参数已实时热更新生效。")
        return {"ok": True, "hot_applied": True, "details": info, "state": self.get_state()}

    def hot_update_runtime(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._state_lock:
            new_cfg = self.config.with_patch(patch, catalog=self.stage_catalog)
            new_cfg.validate_and_build_session_config(
                npc_library=self.npc_library,
                stage_catalog=self.stage_catalog,
            )
            running = self._status in ("STARTING", "RUNNING")

        if not running:
            with self._state_lock:
                self.config = new_cfg
                self.config.save(self.settings_path)
                self._publish_state(self._build_idle_state())
            return {"ok": True, "hot_applied": False, "state": self.get_state()}

        def _apply(ctx: Dict[str, Any]) -> None:
            with self._state_lock:
                old_cfg = self.config
                self.config = new_cfg
                self.config.save(self.settings_path)
            if (
                int(old_cfg.rollout_budget) != int(new_cfg.rollout_budget)
                or int(old_cfg.rollout_threads) != int(new_cfg.rollout_threads)
            ):
                ctx["cached_ai_moves"] = None
                ctx["last_ai_compute_ms"] = 0.0
            want_recorder = bool(new_cfg.auto_record or new_cfg.save_losses or new_cfg.save_wins)
            mr: Optional[MatchAutoRecorder] = ctx["match_recorder"]
            if want_recorder:
                if mr is None:
                    mr = MatchAutoRecorder(
                        save_root=self.match_dir,
                        auto_save_losses=bool(new_cfg.save_losses),
                        auto_save_wins=bool(new_cfg.save_wins),
                    )
                    last_slot = int(ctx.get("last_active_deck_slot") or 0)
                    if last_slot > 0:
                        mr.set_match_context(
                            deck_slot=last_slot,
                            deck_name=new_cfg.to_deck_map_config().get_deck_name(last_slot),
                        )
                    ctx["match_recorder"] = mr
                else:
                    mr.auto_save_losses = bool(new_cfg.save_losses)
                    mr.auto_save_wins = bool(new_cfg.save_wins)
            elif mr is not None:
                try:
                    mr.close()
                except Exception:
                    pass
                ctx["match_recorder"] = None

            ext: VisionExtractor = ctx["extractor"]
            if new_cfg.no_auto_map:
                ext.map_detector = None
            else:
                export_dir = None if new_cfg.no_save_auto_maps else self.maps_dir
                if ext.map_detector is None:
                    ext.map_detector = MapAutoDetector(
                        ctx["map_candidates"],
                        enable_unseen_extraction=True,
                        auto_export_dir=export_dir,
                    )
                else:
                    ext.map_detector.enable_unseen_extraction = True
                    ext.map_detector.auto_export_dir = export_dir

            auto_fsm = ctx["auto_fsm"]
            sync_fn = ctx.get("sync_tracker_context")
            if sync_fn is not None:
                sync_fn(new_cfg)
            if auto_fsm is not None:
                from py_bridge import FSMTimingConfig

                ft = FSMTimingConfig.for_capture_card()
                ft.btn_hold_ms = int(new_cfg.hold_ms)
                ft.btn_release_ms = int(new_cfg.release_ms)
                ft.settle_wait_ms = int(new_cfg.settle_ms)
                ft.preview_timeout_ms = int(new_cfg.preview_timeout_ms)
                auto_fsm.set_timing(ft)
                auto_fsm.set_match_context(
                    ext.deck_tracker.build_match_context(rollout_budget=0)
                )
            self._publish_state(self._build_running_state(ctx), broadcast=True)

        self._run_on_worker(_apply)
        self._append_log("CONFIG", "info", "运行与调试参数已热更新。")
        return {"ok": True, "hot_applied": True, "state": self.get_state()}

    def set_auto_enabled(self, enabled: bool) -> Dict[str, Any]:
        if self._status not in ("STARTING", "RUNNING"):
            raise RuntimeError("请先启动采集与控制器。")

        def _apply(ctx: Dict[str, Any]) -> bool:
            if ctx["auto_fsm"] is None:
                raise RuntimeError("当前为纯监视模式（未连接 HID 串口），无法开启自动对战。")
            want = bool(enabled)
            ctx["auto_enabled"] = want
            if not want:
                was_stick = self._reset_manual_stick(ctx)
                ctx["auto_fsm"].reset()
                if ctx["session_automator"] is not None:
                    ctx["session_automator"].reset()
                if was_stick and ctx["hid_adapter"] is not None:
                    ctx["hid_adapter"].clear_queue()
                self._append_log("AUTO", "warn", "自动对战已暂停（已清空硬件按键队列）")
            else:
                sa = ctx["session_automator"]
                if sa is not None and sa.session_completed:
                    sa.reset_session()
                    self._append_log("SESSION", "info", "上一轮任务已达标，已自动重置计数开启新一轮。")
                self._append_log("AUTO", "success", "自动对战已开启。")
            self._publish_state(self._build_running_state(ctx), broadcast=True)
            return want

        self._run_on_worker(_apply)
        return self.get_state()

    def emergency_stop(self) -> Dict[str, Any]:
        if self._status not in ("STARTING", "RUNNING"):
            return self.get_state()

        def _apply(ctx: Dict[str, Any]) -> None:
            ctx["auto_enabled"] = False
            self._reset_manual_stick(ctx)
            if ctx["auto_fsm"] is not None:
                ctx["auto_fsm"].reset()
            if ctx["session_automator"] is not None:
                ctx["session_automator"].reset()
            if ctx["hid_adapter"] is not None:
                ctx["hid_adapter"].clear_queue()
            self._append_log("AUTO", "error", "已执行急停：暂停自动对战并清空 STM32 按键队列！")
            self._publish_state(self._build_running_state(ctx), broadcast=True)

        self._run_on_worker(_apply)
        return self.get_state()

    def reset_counters(self) -> Dict[str, Any]:
        if self._status not in ("STARTING", "RUNNING"):
            return self.get_state()

        def _apply(ctx: Dict[str, Any]) -> None:
            sa: Optional[SessionAutomator] = ctx["session_automator"]
            if sa is not None:
                sa.reset_counters()
            self._publish_state(self._build_running_state(ctx), broadcast=True)

        self._run_on_worker(_apply)
        self._append_log("SESSION", "info", "已重置本轮自动任务对局/胜场计数。")
        return self.get_state()

    def pair_lr(self) -> Dict[str, Any]:
        if self._status not in ("STARTING", "RUNNING"):
            raise RuntimeError("请先启动采集与 HID 连接。")

        def _apply(ctx: Dict[str, Any]) -> None:
            ha = ctx["hid_adapter"]
            if ha is None:
                raise RuntimeError("未连接 HID 串口，无法配对。")
            ha.pair_lr(confirm_a=True)
            self._append_log("HID", "info", "已发送 L+R + A 手柄配对指令。")
            self._publish_state(self._build_running_state(ctx), broadcast=True)

        self._run_on_worker(_apply)
        return {"ok": True}

    @staticmethod
    def _default_manual_stick() -> Dict[str, Any]:
        return {
            "active": False,
            "lx": _STICK_CENTER,
            "ly": _STICK_CENTER,
            "rx": _STICK_CENTER,
            "ry": _STICK_CENTER,
            "fed_until": 0.0,
            "expires_at": 0.0,
        }

    def _reset_manual_stick(self, ctx: Dict[str, Any]) -> bool:
        ms = ctx.get("manual_stick")
        was_active = bool(ms and ms.get("active"))
        ctx["manual_stick"] = self._default_manual_stick()
        return was_active

    @staticmethod
    def _sync_fsm_hud_from_adapter(ctx: Dict[str, Any], ha: Any) -> None:
        if isinstance(ctx.get("last_fsm_hud"), dict):
            ctx["last_fsm_hud"] = {
                **ctx["last_fsm_hud"],
                "usb_state": ha.last_usb_state.name,
                "queue": int(ha.last_queue_count),
                "sent": int(ha.total_pushed),
            }

    @staticmethod
    def _parse_int_range(val: Any, name: str, min_val: int, max_val: int) -> int:
        if isinstance(val, bool):
            raise ValueError(f"{name} 必须为整数")
        try:
            iv = int(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} 必须为整数") from exc
        if not (min_val <= iv <= max_val):
            raise ValueError(f"{name} 必须在 {min_val}~{max_val} 之间")
        return iv

    def _service_manual_stick(
        self, ctx: Dict[str, Any], now: Optional[float] = None
    ) -> None:
        ms = ctx.get("manual_stick")
        if not ms or not ms.get("active"):
            return
        ha = ctx.get("hid_adapter")
        if ha is None:
            self._reset_manual_stick(ctx)
            return

        t = time.monotonic() if now is None else float(now)
        if t >= float(ms["expires_at"]):
            self._reset_manual_stick(ctx)
            ha.clear_queue()
            self._sync_fsm_hud_from_adapter(ctx, ha)
            self._append_log("HID", "info", "虚拟摇杆租约超时，已自动回中。")
            self._publish_state(self._build_running_state(ctx), broadcast=True)
            return

        if (float(ms["fed_until"]) - t) <= _STICK_TOPUP_S:
            from hid_serial import Hat  # type: ignore

            ok = ha.push_raw(
                btns=0,
                hat=int(Hat.NEUTRAL),
                lx=int(ms["lx"]),
                ly=int(ms["ly"]),
                rx=int(ms["rx"]),
                ry=int(ms["ry"]),
                hold_ms=_STICK_SLICE_MS,
                release_ms=0,
            )
            if ok:
                ms["fed_until"] = max(t, float(ms["fed_until"])) + (_STICK_SLICE_MS / 1000.0)
                self._sync_fsm_hud_from_adapter(ctx, ha)
            else:
                self._reset_manual_stick(ctx)

    def manual_press(
        self,
        button: str,
        repeat: int = 1,
        hold_ms: Optional[int] = None,
        release_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        if self._status not in ("STARTING", "RUNNING"):
            raise RuntimeError("请先启动采集与 HID 连接。")

        from hid_serial import resolve_button_action  # type: ignore

        key, btns, hat = resolve_button_action(button)
        rep = max(1, min(20, int(repeat)))
        is_combo = (btns & (btns - 1)) != 0

        if hold_ms is None:
            eff_hold = max(120, int(self.config.hold_ms)) if is_combo else int(self.config.hold_ms)
        else:
            eff_hold = self._parse_int_range(hold_ms, "hold_ms", 40, 5000)

        if release_ms is None:
            eff_release = (
                max(120, int(self.config.release_ms)) if is_combo else int(self.config.release_ms)
            )
        else:
            eff_release = self._parse_int_range(release_ms, "release_ms", 48, 2000)

        def _apply(ctx: Dict[str, Any]) -> None:
            ha = ctx["hid_adapter"]
            if ha is None:
                raise RuntimeError("未连接 HID 串口。")
            for _ in range(rep):
                ok = ha.push_btn(btns, hat, eff_hold, eff_release)
                if not ok:
                    raise RuntimeError(f"发送按键 {key} 失败，请检查 STM32 HID 连接与队列状态。")
            detail_parts: List[str] = []
            if rep > 1:
                detail_parts.append(f"x{rep}")
            if is_combo or hold_ms is not None:
                detail_parts.append(f"hold={eff_hold}ms")
            suffix = f" ({', '.join(detail_parts)})" if detail_parts else ""
            self._append_log("HID", "info", f"手动按键: {key}{suffix}")
            self._sync_fsm_hud_from_adapter(ctx, ha)
            self._publish_state(self._build_running_state(ctx), broadcast=True)

        self._run_on_worker(_apply)
        return {
            "ok": True,
            "button": key,
            "btns": int(btns),
            "hat": int(hat),
            "repeat": rep,
            "hold_ms": eff_hold,
            "release_ms": eff_release,
        }

    def manual_stick(
        self,
        lx: int = _STICK_CENTER,
        ly: int = _STICK_CENTER,
        rx: int = _STICK_CENTER,
        ry: int = _STICK_CENTER,
        *,
        release: bool = False,
        hold_ms: Optional[int] = None,
        release_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        if self._status not in ("STARTING", "RUNNING"):
            raise RuntimeError("请先启动采集与 HID 连接。")

        lx_v = self._parse_int_range(lx, "lx", 0, 255)
        ly_v = self._parse_int_range(ly, "ly", 0, 255)
        rx_v = self._parse_int_range(rx, "rx", 0, 255)
        ry_v = self._parse_int_range(ry, "ry", 0, 255)

        eff_hold: Optional[int] = None
        if hold_ms is not None:
            eff_hold = self._parse_int_range(hold_ms, "hold_ms", 40, 5000)

        eff_release: Optional[int] = None
        if release_ms is not None:
            eff_release = self._parse_int_range(release_ms, "release_ms", 0, 2000)

        def _apply(ctx: Dict[str, Any]) -> Dict[str, Any]:
            from hid_serial import Hat  # type: ignore

            ha = ctx["hid_adapter"]
            if ha is None:
                raise RuntimeError("未连接 HID 串口。")

            if eff_hold is not None:
                self._reset_manual_stick(ctx)
                rel = eff_release if eff_release is not None else int(self.config.release_ms)
                ok = ha.push_raw(
                    btns=0,
                    hat=int(Hat.NEUTRAL),
                    lx=lx_v,
                    ly=ly_v,
                    rx=rx_v,
                    ry=ry_v,
                    hold_ms=eff_hold,
                    release_ms=rel,
                )
                if not ok:
                    raise RuntimeError("发送摇杆指令失败，请检查 STM32 HID 连接与队列状态。")
                self._append_log(
                    "HID",
                    "info",
                    f"手动摇杆: L({lx_v},{ly_v}) R({rx_v},{ry_v}) hold={eff_hold}ms",
                )
                self._sync_fsm_hud_from_adapter(ctx, ha)
                self._publish_state(self._build_running_state(ctx), broadcast=True)
                return {"active": False, "hold_ms": eff_hold}

            centered = (
                lx_v == _STICK_CENTER
                and ly_v == _STICK_CENTER
                and rx_v == _STICK_CENTER
                and ry_v == _STICK_CENTER
            )
            if release or centered:
                was_active = self._reset_manual_stick(ctx)
                if was_active or release:
                    ha.clear_queue()
                    self._sync_fsm_hud_from_adapter(ctx, ha)
                    if was_active:
                        self._append_log("HID", "info", "手动摇杆已回中。")
                    self._publish_state(self._build_running_state(ctx), broadcast=True)
                return {"active": False, "hold_ms": 0}

            ms = ctx["manual_stick"]
            was_active = bool(ms.get("active"))
            now = time.monotonic()
            ms["active"] = True
            ms["lx"] = lx_v
            ms["ly"] = ly_v
            ms["rx"] = rx_v
            ms["ry"] = ry_v
            ms["expires_at"] = now + _STICK_LEASE_S
            self._service_manual_stick(ctx, now=now)
            if not ctx["manual_stick"].get("active"):
                raise RuntimeError("发送摇杆指令失败，请检查 STM32 HID 连接与队列状态。")
            if not was_active:
                self._append_log(
                    "HID",
                    "info",
                    f"手动摇杆推杆: L({lx_v},{ly_v}) R({rx_v},{ry_v})",
                )
                self._publish_state(self._build_running_state(ctx), broadcast=True)
            return {"active": True, "hold_ms": _STICK_SLICE_MS}

        res_info = self._run_on_worker(_apply)
        return {
            "ok": True,
            "lx": lx_v,
            "ly": ly_v,
            "rx": rx_v,
            "ry": ry_v,
            "active": bool(res_info["active"]),
            "hold_ms": int(res_info["hold_ms"]),
        }

    def take_snapshot(self) -> Dict[str, Any]:
        if self._status not in ("STARTING", "RUNNING"):
            raise RuntimeError("请先启动采集后再截图。")

        def _apply(ctx: Dict[str, Any]) -> Dict[str, Any]:
            frame = ctx["last_frame"]
            if frame is None:
                raise RuntimeError("尚无可用视频帧。")
            vis = ctx["last_vis"]
            if vis is None and ctx["last_res"] is not None:
                vis = render_debug_overlay(
                    frame,
                    ctx["config"],
                    ctx["last_res"].packet,
                    ctx["last_res"].preview_result,
                    fps=ctx["ema_fps"],
                    ai_moves=ctx["cached_ai_moves"],
                    fsm_status=ctx["last_fsm_hud"],
                    rec_status=ctx["last_rec_hud"],
                    session_status=ctx["last_session_hud"],
                    ai_meta={
                        "rollout_budget": int(self.config.rollout_budget),
                        "compute_ms": float(ctx.get("last_ai_compute_ms", 0.0)),
                    },
                )
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            raw_path = self.snapshot_dir / f"snap_{ts}_raw.png"
            ov_path = self.snapshot_dir / f"snap_{ts}_overlay.png"
            latest_ov = self.snapshot_dir / "latest_overlay.png"
            latest_raw = self.snapshot_dir / "latest_raw.png"
            cv2.imwrite(str(raw_path), frame)
            cv2.imwrite(str(latest_raw), frame)
            out_vis = vis if vis is not None else frame
            cv2.imwrite(str(ov_path), out_vis)
            cv2.imwrite(str(latest_ov), out_vis)
            self._last_snapshot_path = ov_path
            return {
                "raw_path": str(raw_path),
                "overlay_path": str(ov_path),
                "filename": ov_path.name,
            }

        res = self._run_on_worker(_apply)
        self._append_log("CAPTURE", "success", f"已保存截图 -> {res['filename']}")
        return {"ok": True, **res}

    def get_latest_snapshot_bytes(self) -> Optional[bytes]:
        if self._last_snapshot_path is not None and self._last_snapshot_path.is_file():
            return self._last_snapshot_path.read_bytes()
        latest = self.snapshot_dir / "latest_overlay.png"
        if latest.is_file():
            return latest.read_bytes()
        _seq, jpg = self.get_jpeg_frame(overlay=True, max_width=1920, quality=92, after_seq=0, timeout=0.2)
        return jpg

    def save_current_match(self) -> Dict[str, Any]:
        if self._status not in ("STARTING", "RUNNING"):
            raise RuntimeError("请先启动采集。")

        def _apply(ctx: Dict[str, Any]) -> Dict[str, Any]:
            mr: Optional[MatchAutoRecorder] = ctx["match_recorder"]
            if mr is None:
                raise RuntimeError("对局录制缓存未启用。")
            saved = mr.save_current_match()
            if saved is None:
                raise RuntimeError("当前暂无已记录的对局数据（尚在待命状态）。")
            return {
                "path": str(saved),
                "archive_mode": mr.archive_mode or "full",
                "packets": int(mr.packets_recorded),
                "keyframes": 0 if mr.archive_mode == "lightweight" else int(mr.keyframes_recorded),
            }

        res = self._run_on_worker(_apply)
        self._append_log("REC", "success", f"已保存当前对局 -> {Path(res['path']).name}")
        return {"ok": True, **res}

    def switch_map(self, map_name: Optional[str] = None) -> Dict[str, Any]:
        if self._status not in ("STARTING", "RUNNING"):
            raise RuntimeError("请先启动采集。")

        def _apply(ctx: Dict[str, Any]) -> str:
            cands: List[MapConfig] = ctx["map_candidates"]
            if not cands:
                raise RuntimeError("无可用地图配置。")
            cur_cfg: MapConfig = ctx["config"]
            ext: VisionExtractor = ctx["extractor"]
            if map_name:
                target = next(
                    (c for c in cands if c.map_name.lower() == map_name.strip().lower()),
                    None,
                )
                if target is None:
                    raise ValueError(f"未找到已标定地图: {map_name}")
            else:
                cur_idx = next(
                    (i for i, c in enumerate(cands) if c.map_name == cur_cfg.map_name),
                    0,
                )
                target = cands[(cur_idx + 1) % len(cands)]
            ext.switch_map(target)
            ctx["config"] = ext.config
            ctx["cached_ai_moves"] = None
            ctx["hand_settle_frames"] = 0
            self._publish_state(self._build_running_state(ctx), broadcast=True)
            return ext.config.map_name

        name = self._run_on_worker(_apply)
        self._append_log("MAP", "info", f"已手动切换识别地图 -> {name}")
        return {"ok": True, "map_name": name}

    def reload_weights(self, path: Optional[str] = None) -> Dict[str, Any]:
        if path is not None:
            with self._state_lock:
                self.config = self.config.with_patch({"weights_path": path}, catalog=self.stage_catalog)
                self.config.save(self.settings_path)
                stopped = self._status not in ("STARTING", "RUNNING")
                if stopped:
                    self._publish_state(self._build_idle_state())
        else:
            stopped = self._status not in ("STARTING", "RUNNING")

        if stopped:
            return {
                "ok": True,
                "reloaded": False,
                "weights_path": self.config.weights_path,
                "state": self.get_state(),
            }

        def _apply(ctx: Dict[str, Any]) -> str:
            bridge = ctx["ai_bridge"]
            if bridge is None:
                raise RuntimeError("C99 AI 核心未加载。")
            from py_bridge import WeightsConfig

            wpath = self.config.weights_path
            if wpath:
                new_w = WeightsConfig.load_json(wpath)
                src = wpath
            else:
                new_w = bridge.get_default_weights()
                src = "C99 默认内置权重"
            ctx["ai_weights"] = new_w
            if ctx["auto_fsm"] is not None:
                ctx["auto_fsm"].set_weights(new_w)
            res = ctx["last_res"]
            if res is not None and ctx["compute_ai_moves"] is not None:
                ctx["cached_ai_moves"] = ctx["compute_ai_moves"](res.packet)
            self._publish_state(self._build_running_state(ctx), broadcast=True)
            return src

        src = self._run_on_worker(_apply)
        self._append_log("AI", "success", f"已热重载 AI 权重: {src}")
        return {"ok": True, "reloaded": True, "source": src, "state": self.get_state()}

    # ------------------------------------------------------------------
    # Win-Rate Stats & Reports
    # ------------------------------------------------------------------

    def _current_session_records(self) -> List[MatchStatRecord]:
        if self._status in ("STARTING", "RUNNING"):
            try:
                def _grab(ctx: Dict[str, Any]) -> List[MatchStatRecord]:
                    wt: Optional[WinRateTracker] = ctx["winrate_tracker"]
                    return list(wt.session_records) if wt is not None else []

                return self._run_on_worker(_grab, timeout=1.5)
            except Exception:
                pass
        return list(self._last_session_records)

    def get_stats(
        self, scope: str = "session", group_by: str = "npc", sort_by: str = "games"
    ) -> Dict[str, Any]:
        history_path = self.stats_dir / "match_history.jsonl"
        if scope == "history":
            records = load_match_history(history_path)
        else:
            records = self._current_session_records()

        ov = format_overall_row(records)
        rows = aggregate_records(
            records, group_by=group_by, sort_by=sort_by, catalog=self.stage_catalog
        )
        slot_names = dict(self.config.deck_names)
        for rec in records:
            if rec.deck_slot > 0 and rec.deck_name.strip():
                slot_names[int(rec.deck_slot)] = rec.deck_name.strip()

        recent = []
        for rec in reversed(records[-30:]):
            st = self.stage_catalog.resolve_stage_name(
                rec.map_code or rec.raw_map_name or rec.map_name_zh
            )
            map_lbl = (
                st.display_name
                if st is not None
                else (rec.map_name_zh or rec.map_code or rec.raw_map_name or "未知地图")
            )
            d_name = slot_names.get(rec.deck_slot, rec.deck_name) if rec.deck_slot > 0 else rec.deck_name
            recent.append(
                {
                    "timestamp": rec.timestamp,
                    "outcome": rec.outcome,
                    "npc_name": self.stage_catalog.normalize_npc_name(rec.npc_name) or "未知NPC",
                    "npc_level": int(rec.npc_level),
                    "map_label": map_lbl,
                    "deck_label": format_deck_label(rec.deck_slot, d_name),
                    "duration_sec": round(float(rec.duration_sec), 1),
                }
            )

        return {
            "scope": scope,
            "group_by": group_by,
            "sort_by": sort_by,
            "overall": {
                "total": ov.total,
                "wins": ov.wins,
                "losses": ov.losses,
                "draws": ov.draws,
                "win_rate": round(ov.win_rate, 1),
            },
            "rows": [
                {
                    "key": r.key,
                    "label": r.label,
                    "extra": r.extra or "-",
                    "total": r.total,
                    "wins": r.wins,
                    "losses": r.losses,
                    "draws": r.draws,
                    "win_rate": round(r.win_rate, 1),
                }
                for r in rows
            ],
            "recent_matches": recent,
        }

    def export_stats_report(self) -> Dict[str, Any]:
        sess_recs = self._current_session_records()
        history_path = self.stats_dir / "match_history.jsonl"
        all_recs = load_match_history(history_path)
        if not sess_recs and not all_recs:
            raise RuntimeError("暂无对局统计记录，无法导出报告。")

        self.stats_dir.mkdir(parents=True, exist_ok=True)
        sid = self._session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        md_text = render_markdown_report(
            sess_recs,
            all_records=all_recs or sess_recs,
            session_id=sid,
            catalog=self.stage_catalog,
        )
        md_path = self.stats_dir / "winrate_report_latest.md"
        csv_path = self.stats_dir / "winrate_report_latest.csv"
        md_path.write_text(md_text, encoding="utf-8")
        write_csv_summary(csv_path, all_recs or sess_recs, catalog=self.stage_catalog)
        self._append_log("STATS", "success", f"已导出胜率报告: {md_path.name}, {csv_path.name}")
        return {
            "ok": True,
            "markdown_path": str(md_path),
            "csv_path": str(csv_path),
        }
