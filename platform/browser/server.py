"""Stdlib ThreadingHTTPServer serving the Tableturf Web Studio, MJPEG video stream, and SSE events."""

from __future__ import annotations

import argparse
import json
import mimetypes
import queue
import sys
import threading
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

_BROWSER_DIR = Path(__file__).resolve().parent
_PC_DIR = _BROWSER_DIR.parent / "pc"

for _p in (str(_PC_DIR), str(_BROWSER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from web_runtime import TableturfWebRuntime

DEFAULT_STATIC_DIR = _BROWSER_DIR / "static"

_TEXT_MIME_CHARSETS = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml; charset=utf-8",
}


class TableturfWebServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server bound to a TableturfWebRuntime instance."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        runtime: TableturfWebRuntime,
        static_dir: Path = DEFAULT_STATIC_DIR,
    ) -> None:
        self.runtime = runtime
        self.static_dir = static_dir.resolve()
        self.stop_event = threading.Event()
        super().__init__(server_address, TableturfRequestHandler)


class TableturfRequestHandler(BaseHTTPRequestHandler):
    """HTTP / MJPEG / SSE request handler for Tableturf Web Studio."""

    protocol_version = "HTTP/1.1"
    server: TableturfWebServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress noisy per-request console logging; errors are surfaced via runtime logs.
        return

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        payload: bytes,
        *,
        cache_control: str = "no-store",
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _send_json(self, status: int, data: Any) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json_body(self) -> Dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0").strip()
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("无效的 Content-Length 请求头") from exc
        if length <= 0:
            return {}
        if length > 2 * 1024 * 1024:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"JSON 解析失败: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return obj

    def _serve_static(self, rel_path: str) -> None:
        clean = rel_path.lstrip("/") or "index.html"
        target = (self.server.static_dir / clean).resolve()
        try:
            target.relative_to(self.server.static_dir)
        except ValueError:
            self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Forbidden"})
            return
        if not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Not found: {clean}"})
            return
        ext = target.suffix.lower()
        ctype = _TEXT_MIME_CHARSETS.get(ext)
        if ctype is None:
            guessed, _ = mimetypes.guess_type(str(target))
            ctype = guessed or "application/octet-stream"
        cache_hdr = "no-cache" if ext in (".html", ".js", ".css") else "public, max-age=3600"
        self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes(), cache_control=cache_hdr)

    def _handle_stream(self, qs: Dict[str, list[str]]) -> None:
        rt = self.server.runtime
        overlay: Optional[bool]
        if "overlay" in qs:
            overlay = (qs["overlay"][0] or "1").lower() in ("1", "true", "yes")
        else:
            overlay = None
        try:
            max_w = int(qs.get("w", ["1920"])[0])
        except ValueError:
            max_w = 1920
        try:
            quality = int(qs.get("q", ["85"])[0])
        except ValueError:
            quality = 85

        st = rt.get_state()["status"]
        if st not in ("STARTING", "RUNNING"):
            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": "采集尚未启动"})
            return

        seq, first_jpg = rt.get_jpeg_frame(
            overlay=overlay, max_width=max_w, quality=quality, after_seq=0, timeout=6.0
        )
        if first_jpg is None:
            self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "暂无可用视频帧"})
            return

        boundary = "frame"
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            jpg = first_jpg
            last_seq = seq
            while not self.server.stop_event.is_set():
                part_hdr = (
                    f"--{boundary}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpg)}\r\n\r\n"
                ).encode("ascii")
                self.wfile.write(part_hdr)
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()

                if rt.get_state()["status"] not in ("STARTING", "RUNNING"):
                    break

                new_seq, next_jpg = rt.get_jpeg_frame(
                    overlay=overlay,
                    max_width=max_w,
                    quality=quality,
                    after_seq=last_seq,
                    timeout=1.0,
                )
                if next_jpg is None:
                    if rt.get_state()["status"] not in ("STARTING", "RUNNING"):
                        break
                    continue
                if new_seq == last_seq:
                    time.sleep(0.05)
                last_seq = new_seq
                jpg = next_jpg
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _handle_events(self) -> None:
        rt = self.server.runtime
        q = rt.subscribe_events()
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Connection", "close")
            self.end_headers()

            init_payload = json.dumps(rt.get_state(), ensure_ascii=False)
            self.wfile.write(f"event: state\ndata: {init_payload}\n\n".encode("utf-8"))
            self.wfile.flush()

            while not self.server.stop_event.is_set():
                try:
                    ev_name, data = q.get(timeout=0.5)
                    raw = json.dumps(data, ensure_ascii=False)
                    self.wfile.write(f"event: {ev_name}\ndata: {raw}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            rt.unsubscribe_events(q)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        rt = self.server.runtime

        try:
            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/") :])
                return
            if path == "/favicon.ico":
                self._serve_static("favicon.svg")
                return

            if path == "/api/bootstrap":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "state": rt.get_state(),
                        "catalog": rt.get_catalog(),
                        "devices": rt.list_devices(refresh=False),
                        "logs": rt.get_logs(limit=150),
                        "stats": rt.get_stats(scope="session", group_by="npc"),
                    },
                )
                return

            if path == "/api/state":
                self._send_json(HTTPStatus.OK, {"ok": True, **rt.get_state()})
                return

            if path == "/api/devices":
                refresh = (qs.get("refresh", ["0"])[0] or "0").lower() in ("1", "true", "yes")
                self._send_json(HTTPStatus.OK, {"ok": True, **rt.list_devices(refresh=refresh)})
                return

            if path == "/api/logs":
                since = int(qs.get("since", ["0"])[0] or 0)
                limit = int(qs.get("limit", ["200"])[0] or 200)
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, "logs": rt.get_logs(since_id=since, limit=limit)},
                )
                return

            if path == "/api/stats":
                scope = (qs.get("scope", ["session"])[0] or "session").strip().lower()
                group_by = (qs.get("group_by", ["npc"])[0] or "npc").strip().lower()
                sort_by = (qs.get("sort_by", ["games"])[0] or "games").strip().lower()
                self._send_json(
                    HTTPStatus.OK,
                    {"ok": True, **rt.get_stats(scope=scope, group_by=group_by, sort_by=sort_by)},
                )
                return

            if path == "/api/snapshot/latest":
                img_bytes = rt.get_latest_snapshot_bytes()
                if img_bytes is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": "暂无可用截图"})
                    return
                ctype = "image/png" if img_bytes.startswith(b"\x89PNG") else "image/jpeg"
                self._send_bytes(HTTPStatus.OK, ctype, img_bytes)
                return

            if path == "/api/stream":
                self._handle_stream(qs)
                return

            if path == "/api/events":
                self._handle_events()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        rt = self.server.runtime

        try:
            body = self._read_json_body()

            if path == "/api/runtime/start":
                state = rt.start(overrides=body or None)
                self._send_json(HTTPStatus.OK, {"ok": True, "state": state})
                return

            if path == "/api/runtime/stop":
                state = rt.stop()
                self._send_json(HTTPStatus.OK, {"ok": True, "state": state})
                return

            if path == "/api/config/session":
                persist_decks = bool(body.pop("persist_map_decks", False))
                res = rt.hot_update_session(body, persist_map_decks=persist_decks)
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/config/runtime":
                res = rt.hot_update_runtime(body)
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/control/auto":
                enabled = bool(body.get("enabled", True))
                state = rt.set_auto_enabled(enabled)
                self._send_json(HTTPStatus.OK, {"ok": True, "state": state})
                return

            if path == "/api/control/estop":
                state = rt.emergency_stop()
                self._send_json(HTTPStatus.OK, {"ok": True, "state": state})
                return

            if path == "/api/control/reset-counters":
                state = rt.reset_counters()
                self._send_json(HTTPStatus.OK, {"ok": True, "state": state})
                return

            if path == "/api/control/pair":
                res = rt.pair_lr()
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/control/press":
                button = str(body.get("button", ""))
                raw_repeat = body.get("repeat", 1)
                repeat = 1 if raw_repeat in (None, "") else int(raw_repeat)
                raw_hold = body.get("hold_ms")
                raw_release = body.get("release_ms")
                if isinstance(raw_hold, bool) or isinstance(raw_release, bool):
                    raise ValueError("hold_ms 和 release_ms 必须为整数")
                hold_ms = None if raw_hold in (None, "") else int(raw_hold)
                release_ms = None if raw_release in (None, "") else int(raw_release)
                res = rt.manual_press(
                    button=button,
                    repeat=repeat,
                    hold_ms=hold_ms,
                    release_ms=release_ms,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/control/stick":
                def _parse_axis(key: str) -> int:
                    raw_val = body.get(key, 128)
                    if raw_val in (None, ""):
                        return 128
                    if isinstance(raw_val, bool):
                        raise ValueError(f"{key} 必须为整数")
                    return int(raw_val)

                raw_hold = body.get("hold_ms")
                raw_release = body.get("release_ms")
                if isinstance(raw_hold, bool) or isinstance(raw_release, bool):
                    raise ValueError("hold_ms 和 release_ms 必须为整数")
                hold_ms = None if raw_hold in (None, "") else int(raw_hold)
                release_ms = None if raw_release in (None, "") else int(raw_release)
                res = rt.manual_stick(
                    lx=_parse_axis("lx"),
                    ly=_parse_axis("ly"),
                    rx=_parse_axis("rx"),
                    ry=_parse_axis("ry"),
                    release=bool(body.get("release", False)),
                    hold_ms=hold_ms,
                    release_ms=release_ms,
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/actions/snapshot":
                res = rt.take_snapshot()
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/actions/save-match":
                res = rt.save_current_match()
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/actions/switch-map":
                res = rt.switch_map(body.get("map_name"))
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/actions/reload-weights":
                res = rt.reload_weights(body.get("weights_path"))
                self._send_json(HTTPStatus.OK, res)
                return

            if path == "/api/actions/export-stats":
                res = rt.export_stats_report()
                self._send_json(HTTPStatus.OK, res)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown route: {path}"})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except RuntimeError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"ok": False, "error": str(exc)})
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    runtime: Optional[TableturfWebRuntime] = None,
    static_dir: Path = DEFAULT_STATIC_DIR,
) -> TableturfWebServer:
    rt = runtime if runtime is not None else TableturfWebRuntime()
    return TableturfWebServer((host, int(port)), runtime=rt, static_dir=static_dir)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tableturf Battle Bot Web Monitor & Hot-Control Studio"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the web browser")
    parser.add_argument("--auto-start", action="store_true", help="Automatically start capture on launch")
    parser.add_argument("--source", default=None, help="Initial video source override")
    parser.add_argument("--hid-port", default=None, help="Initial STM32 HID serial port override")
    parser.add_argument("--auto", action="store_true", help="Enable autopilot immediately when started")
    parser.add_argument(
        "--save-wins",
        action="store_true",
        help="Auto-save won matches in lightweight mode (without keyframes PNGs)",
    )
    parser.add_argument(
        "--save-all",
        action="store_true",
        help="Auto-save all matches (LOSE/DRAW full with keyframes, WIN lightweight without PNGs)",
    )
    parser.add_argument("--settings", default=None, help="Optional path to user_settings.json")
    args = parser.parse_args(argv)

    runtime = TableturfWebRuntime(settings_path=args.settings)
    overrides: Dict[str, Any] = {}
    if args.source is not None:
        overrides["source"] = args.source
    if args.hid_port is not None:
        overrides["hid_port"] = args.hid_port
    if args.auto:
        overrides["auto_start_pilot"] = True
    if args.save_all:
        overrides["save_losses"] = True
        overrides["save_wins"] = True
    elif args.save_wins:
        overrides["save_wins"] = True
    if overrides:
        runtime.hot_update_runtime(overrides)

    server = create_server(host=args.host, port=args.port, runtime=runtime)
    bound_host, bound_port = server.server_address[:2]
    open_host = "127.0.0.1" if bound_host in ("0.0.0.0", "::", "") else bound_host
    url = f"http://{open_host}:{bound_port}"

    print(f"[WEB] Tableturf Studio 已启动 -> {url}")
    print("[WEB] 按 Ctrl+C 安全停止服务与采集。")

    if args.auto_start:
        try:
            runtime.start()
        except Exception as exc:
            print(f"[WEB] 自动启动采集失败（可在网页中修改设备后启动）: {exc}", file=sys.stderr)

    if not args.no_open:
        threading.Timer(0.45, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n[WEB] 收到退出信号，正在停止...")
    finally:
        server.stop_event.set()
        runtime.wake_streams()
        runtime.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
