"""PC Vision Extractor entrypoint (V2-01 & V2-02).

Captures 1920x1080 frames from a capture card, video file, or static image,
runs the lightweight vision pipeline, produces 1016-byte TableturfStatePackets,
optionally renders the debug overlay, and transmits over UART / UDP / file recorder.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Ensure platform/pc is importable when invoked directly as a script
_PC_DIR = Path(__file__).resolve().parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import (
    CURSOR_UNKNOWN,
    PREVIEW_NONE,
    DeckSummary,
    GamePhase,
    TableturfStatePacket,
)
from vision.board_detector import BoardDetectionResult, BoardDetector
from vision.capture_device import list_capture_devices, resolve_capture_source
from vision.config import MapConfig, create_default_config
from vision.debug_overlay import render_debug_overlay
from vision.hand_detector import HandDetectionResult, HandDetector
from vision.map_detector import MapAutoDetector, discover_map_configs
from vision.phase_detector import PhaseDetector
from vision.preview_tracker import PreviewTracker, PreviewTrackResult
from vision.transport import (
    FileRecorderSender,
    MultiSender,
    NullSender,
    PacketSender,
    SerialSender,
    UdpSender,
)
from vision.turn_ocr import TurnOCR


@dataclass
class FrameExtractionResult:
    packet: TableturfStatePacket
    board_result: BoardDetectionResult
    hand_result: HandDetectionResult
    preview_result: PreviewTrackResult
    turn_hamming_dist: int
    map_switched: bool = False


class VisionExtractor:
    """End-to-end PC vision recognition pipeline producing TableturfStatePacket."""

    def __init__(
        self,
        config: MapConfig,
        turn_ocr: Optional[TurnOCR] = None,
        map_candidates: Optional[Sequence[MapConfig]] = None,
        enable_unseen_map_extraction: bool = True,
        auto_export_maps_dir: Optional[str | Path] = None,
    ) -> None:
        self.config = config
        self.phase_detector = PhaseDetector(config.phase_anchors)
        self.turn_ocr = turn_ocr if turn_ocr is not None else TurnOCR(config.turn_counter)
        self.hand_detector = HandDetector(config)
        self.board_detector = BoardDetector(config)
        self.preview_tracker = PreviewTracker(config.board, config.wall_mask_array())
        self.map_detector: Optional[MapAutoDetector] = (
            MapAutoDetector(
                map_candidates,
                enable_unseen_extraction=enable_unseen_map_extraction,
                auto_export_dir=auto_export_maps_dir,
            )
            if map_candidates is not None
            and (len(map_candidates) >= 2 or (len(map_candidates) >= 1 and enable_unseen_map_extraction))
            else None
        )
        self._seq_num: int = 0

    def switch_map(self, new_config: MapConfig) -> None:
        """Hot-switch active board geometry & wall_mask to new_config without disrupting UI tracking."""
        self.config = new_config
        self.board_detector = BoardDetector(new_config)
        self.preview_tracker = PreviewTracker(new_config.board, new_config.wall_mask_array())

    def reset(self) -> None:
        self.phase_detector.reset()
        self.hand_detector.reset_latch()
        self.board_detector.reset_match_state()
        if self.map_detector is not None:
            self.map_detector.reset()
        self._seq_num = 0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        phase_override: Optional[GamePhase] = None,
        target_slot: Optional[int] = None,
        target_rotation: Optional[int] = None,
    ) -> FrameExtractionResult:
        """Process a single 1920x1080 BGR frame and return a TableturfStatePacket + diagnostics."""
        # Normalize resolution to configured 1080p if needed
        target_w, target_h = self.config.resolution
        if frame_bgr.shape[1] != target_w or frame_bgr.shape[0] != target_h:
            frame_bgr = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # 1. Global phase & turn_left
        if phase_override is not None:
            raw_phase = phase_override
            phase = phase_override
        else:
            raw_phase = self.phase_detector.detect_raw(frame_bgr)
            # When 6-slot squid cursor anchors are configured, actionable TURN_HAND
            # (normal, Special-active, or Pass-select) always displays the squid cursor,
            # whereas turn-resolution animations do not.
            if (
                raw_phase == GamePhase.TURN_HAND
                and self.config.hand.cursor_squid_anchors
                and self.hand_detector.detect_cursor_slot(frame_bgr) == CURSOR_UNKNOWN
            ):
                raw_phase = GamePhase.IDLE_OR_LOADING
            phase = self.phase_detector.update_with_raw(raw_phase)
        turn_left, turn_dist = self.turn_ocr.recognize(frame_bgr)

        # 2. Hand cards (2x2 latch), cursor_slot, my_sp, special_active
        hand_res = self.hand_detector.update(frame_bgr, phase=phase, turn_left=turn_left)

        # 3. 27x27 board & persistent_special lifecycle
        # Freeze clean_board & persistent_special immediately if raw_phase left TURN_HAND
        # OR if Special Attack mode is active (game dims the entire board by ~50L when
        # Special is toggled on, which would otherwise misclassify MY_NORMAL as MY_SPECIAL).
        # Meanwhile, when Special is active in TURN_HAND, capture a dimmed clean snapshot
        # (clean_special_board_lab) so Special Attack TURN_BOARD preview diffing stays exact!
        allow_clean_latch = (
            (phase == GamePhase.TURN_HAND)
            and (raw_phase == GamePhase.TURN_HAND)
            and (hand_res.special_active == 0)
        )
        latch_special_clean = (
            (phase == GamePhase.TURN_HAND)
            and (raw_phase == GamePhase.TURN_HAND)
            and (hand_res.special_active == 1)
        )

        # 2b. Automatic map recognition on clean un-dimmed TURN_HAND frames
        map_switched = False
        if self.map_detector is not None and allow_clean_latch:
            detected_cfg = self.map_detector.update(frame_bgr, self.config.map_name)
            if detected_cfg is not None:
                self.switch_map(detected_cfg)
                map_switched = True

        board_res = self.board_detector.update(
            frame_bgr,
            phase=phase,
            turn_left=turn_left,
            allow_clean_latch=allow_clean_latch,
            latch_special_clean=latch_special_clean,
            special_active=hand_res.special_active,
        )

        # 4. Preview anchor tracking (only active in TURN_BOARD)
        if phase == GamePhase.TURN_BOARD:
            # Auto-pick between normal clean_board_lab and dimmed clean_special_board_lab
            # by choosing whichever reference has smaller median Lab distance on playable cells.
            ref_lab = board_res.clean_board_lab
            if board_res.clean_special_board_lab is not None:
                if ref_lab is None:
                    ref_lab = board_res.clean_special_board_lab
                else:
                    play = ~self.board_detector.wall_mask
                    d_norm = float(
                        np.median(np.linalg.norm(board_res.raw_lab[play] - ref_lab[play], axis=-1))
                    )
                    d_spec = float(
                        np.median(
                            np.linalg.norm(
                                board_res.raw_lab[play] - board_res.clean_special_board_lab[play],
                                axis=-1,
                            )
                        )
                    )
                    if d_spec < d_norm:
                        ref_lab = board_res.clean_special_board_lab

            preview_res = self.preview_tracker.track(
                current_board_lab=board_res.raw_lab,
                clean_board_lab=ref_lab,
                hand=hand_res.hand,
                clean_board_cells=board_res.board,
                persistent_special=board_res.persistent_special,
                target_slot=target_slot,
                target_rotation=target_rotation,
            )
        else:
            preview_res = PreviewTrackResult(
                preview_row=PREVIEW_NONE,
                preview_col=PREVIEW_NONE,
            )

        self._seq_num = (self._seq_num + 1) & 0xFFFF
        packet = TableturfStatePacket(
            seq_num=self._seq_num,
            game_phase=phase,
            turn_left=turn_left,
            my_sp=hand_res.my_sp,
            special_active=hand_res.special_active,
            cursor_slot=hand_res.cursor_slot,
            board_center_row=self.config.board.center_row,
            board_center_col=self.config.board.center_col,
            preview_row=preview_res.preview_row,
            preview_col=preview_res.preview_col,
            deck_info=DeckSummary(),
            hand=hand_res.hand,
            board=board_res.board,
        )

        return FrameExtractionResult(
            packet=packet,
            board_result=board_res,
            hand_result=hand_res,
            preview_result=preview_res,
            turn_hamming_dist=turn_dist,
            map_switched=map_switched,
        )


def _build_sender(args: argparse.Namespace) -> PacketSender:
    senders: List[PacketSender] = []
    if args.udp:
        host, port_str = args.udp.rsplit(":", 1)
        senders.append(UdpSender(host=host, port=int(port_str)))
    if args.serial:
        senders.append(SerialSender(port=args.serial, baudrate=args.baud))
    if args.record:
        senders.append(FileRecorderSender(args.record))
    if not senders:
        return NullSender()
    if len(senders) == 1:
        return senders[0]
    return MultiSender(senders)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tableturf PC Vision Extractor (V2-02)")
    parser.add_argument(
        "--source",
        default="",
        help="Camera index (e.g. 0), device name substring (e.g. UVC02), video/image path, or omit to choose interactively",
    )
    parser.add_argument("--list-devices", action="store_true", help="List available video capture devices and exit")
    parser.add_argument("--config", default="", help="Path to initial map_config_<name>.json (omit to auto-discover)")
    parser.add_argument(
        "--maps-dir",
        default="",
        help="Directory of calibrated map_config_*.json files for auto map detection (defaults to --config dir or configs/)",
    )
    parser.add_argument(
        "--no-auto-map",
        action="store_true",
        help="Disable automatic map recognition and unseen-map extraction",
    )
    parser.add_argument(
        "--no-save-auto-maps",
        action="store_true",
        help="Do not auto-export newly discovered unseen maps to configs/map_config_auto_*.json",
    )
    parser.add_argument("--udp", default="", help="UDP destination host:port (e.g. 192.168.1.100:5005)")
    parser.add_argument("--serial", default="", help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=921600, help="Serial baudrate (default: 921600)")
    parser.add_argument("--record", default="", help="Optional binary output file to record 1016B packets")
    parser.add_argument("--debug", action="store_true", help="Show 1080p OpenCV debug overlay window")
    parser.add_argument("--ai", action="store_true", help="Run C99 core engine live and overlay Top-4 moves")
    parser.add_argument("--weights", default="", help="Optional JSON weights file for --ai (press 'r' to hot-reload)")
    parser.add_argument("--fps-limit", type=float, default=30.0, help="Max processing rate in Hz")
    args = parser.parse_args(argv)

    if args.list_devices:
        devs = list_capture_devices()
        if not devs:
            print("未检测到可用的视频采集设备。")
        else:
            for d in devs:
                print(f"[{d.index}] {d.name}")
        return 0

    try:
        cap_src = resolve_capture_source(args.source)
    except Exception as exc:
        print(f"采集设备选择失败: {exc}", file=sys.stderr)
        return 1

    ai_bridge = None
    ai_weights = None
    if args.ai:
        from py_bridge import TableturfCoreBridge, WeightsConfig

        ai_bridge = TableturfCoreBridge()
        if args.weights:
            ai_weights = WeightsConfig.load_json(args.weights)
            print(f"Loaded AI weights from {args.weights}")
        else:
            ai_weights = ai_bridge.get_default_weights()
        print(f"Loaded C99 core library: {ai_bridge.lib_path}")

    def _compute_ai_moves(pkt: TableturfStatePacket):
        if ai_bridge is None:
            return None
        if pkt.game_phase == GamePhase.MULLIGAN:
            return [ai_bridge.compute_best_move(pkt, ai_weights)]
        if pkt.game_phase == GamePhase.TURN_HAND:
            top = ai_bridge.compute_top_moves(pkt, ai_weights, max_moves=4)
            if not top:
                return [ai_bridge.compute_best_move(pkt, ai_weights)]
            return top
        return None

    default_maps_dir = _PC_DIR / "configs"
    if args.config:
        primary_cfg = MapConfig.load(args.config)
        maps_dir = Path(args.maps_dir) if args.maps_dir else Path(args.config).resolve().parent
    else:
        primary_cfg = None
        maps_dir = Path(args.maps_dir) if args.maps_dir else default_maps_dir

    map_candidates = discover_map_configs(maps_dir, primary_config=primary_cfg)
    if args.no_auto_map:
        config = primary_cfg if primary_cfg is not None else (
            map_candidates[0] if map_candidates else create_default_config()
        )
        if not map_candidates:
            map_candidates = [config]
    else:
        if not map_candidates:
            config = primary_cfg if primary_cfg is not None else create_default_config()
            map_candidates = [config]
        else:
            config = map_candidates[0]

    export_dir = None if (args.no_auto_map or args.no_save_auto_maps) else maps_dir
    if not args.no_auto_map and map_candidates:
        names = ", ".join(c.map_name for c in map_candidates)
        save_hint = f", auto-export -> {export_dir}" if export_dir else ", auto-export=OFF"
        print(f"[AutoMap] Loaded {len(map_candidates)} map(s) ({names}); initial={config.map_name}{save_hint}")

    extractor = VisionExtractor(
        config,
        map_candidates=map_candidates if not args.no_auto_map else None,
        enable_unseen_map_extraction=not args.no_auto_map,
        auto_export_maps_dir=export_dir,
    )
    sender = _build_sender(args)

    # Check if source is a single static image
    is_image = isinstance(cap_src, str) and Path(cap_src).is_file() and Path(cap_src).suffix.lower() in {
        ".png", ".jpg", ".jpeg", ".bmp"
    }

    with sender:
        if is_image:
            src_path = Path(cap_src)
            frame = cv2.imread(str(src_path))
            if frame is None:
                print(f"Failed to read image: {src_path}", file=sys.stderr)
                return 1
            if extractor.map_detector is not None:
                prev_exported = extractor.map_detector.last_exported_path
                detected = extractor.map_detector.detect_once(frame)
                if detected is not None and detected.map_name != extractor.config.map_name:
                    extractor.switch_map(detected)
                    config = extractor.config
                    if extractor.map_detector.last_exported_path != prev_exported:
                        print(f"[AutoMap] Extracted & saved unseen map -> {extractor.map_detector.last_exported_path}")
                    else:
                        print(f"[AutoMap] Detected map -> {config.map_name}")
            res = extractor.process_frame(frame)
            sender.send_packet(res.packet)
            print(
                f"map={config.map_name} phase={res.packet.game_phase.name} turn={res.packet.turn_left} "
                f"sp={res.packet.my_sp} cur={res.packet.cursor_slot} "
                f"prv=({res.packet.preview_row},{res.packet.preview_col})"
            )
            if args.debug:
                ai_moves = _compute_ai_moves(res.packet)
                vis = render_debug_overlay(
                    frame, config, res.packet, res.preview_result, fps=0.0, ai_moves=ai_moves
                )
                cv2.imshow("Tableturf Vision Debug", vis)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            return 0

        if isinstance(cap_src, int) and sys.platform == "win32":
            cap = cv2.VideoCapture(cap_src, cv2.CAP_MSMF)
        else:
            cap = cv2.VideoCapture(cap_src)
        if not cap.isOpened():
            print(f"Failed to open video source: {cap_src}", file=sys.stderr)
            return 1

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.resolution[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        win_name = "Tableturf Vision Debug"
        if args.debug:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 1280, 720)

        min_period = 1.0 / args.fps_limit if args.fps_limit > 0 else 0.0
        ema_fps = 0.0
        prev_t = time.perf_counter()
        cached_ai_moves = None
        last_ai_turn = -1
        last_ai_phase = None
        last_ai_sp = -1
        hand_settle_frames = 0

        try:
            while True:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break

                prev_exported = (
                    extractor.map_detector.last_exported_path
                    if extractor.map_detector is not None
                    else None
                )
                res = extractor.process_frame(frame)
                if res.map_switched:
                    config = extractor.config
                    if extractor.map_detector is not None:
                        map_candidates = extractor.map_detector.candidates
                    cached_ai_moves = None
                    hand_settle_frames = 0
                    if (
                        extractor.map_detector is not None
                        and extractor.map_detector.last_exported_path != prev_exported
                    ):
                        print(
                            f"[AutoMap] Extracted & saved unseen map -> "
                            f"{extractor.map_detector.last_exported_path}"
                        )
                    else:
                        print(f"[AutoMap] Switched map -> {config.map_name}")
                sender.send_packet(res.packet)

                if ai_bridge is not None:
                    cur_phase = res.packet.game_phase
                    cur_turn = res.packet.turn_left
                    cur_sp = res.packet.my_sp

                    if cur_phase == GamePhase.TURN_HAND and res.hand_result.latched:
                        hand_settle_frames += 1
                    else:
                        hand_settle_frames = 0

                    # Compute and lock AI decision ONCE per turn (after hand latch + 5 settle frames)
                    # or when turn_left / my_sp changes, preventing UI flicker from flame animations.
                    need_recompute = False
                    if cur_phase == GamePhase.MULLIGAN and last_ai_phase != GamePhase.MULLIGAN:
                        need_recompute = True
                    elif cur_phase == GamePhase.TURN_HAND and res.hand_result.latched:
                        if (
                            cached_ai_moves is None
                            or last_ai_phase != GamePhase.TURN_HAND
                            or cur_turn != last_ai_turn
                            or cur_sp != last_ai_sp
                            or hand_settle_frames == 5
                        ):
                            need_recompute = True
                    elif cur_phase not in (GamePhase.TURN_HAND, GamePhase.TURN_BOARD, GamePhase.MULLIGAN):
                        cached_ai_moves = None
                        last_ai_phase = cur_phase

                    if need_recompute:
                        cached_ai_moves = _compute_ai_moves(res.packet)
                        last_ai_phase = cur_phase
                        last_ai_turn = cur_turn
                        last_ai_sp = cur_sp

                dt = t0 - prev_t
                prev_t = t0
                if dt > 0:
                    inst_fps = 1.0 / dt
                    ema_fps = inst_fps if ema_fps == 0.0 else 0.9 * ema_fps + 0.1 * inst_fps

                if args.debug:
                    vis = render_debug_overlay(
                        frame, config, res.packet, res.preview_result, fps=ema_fps, ai_moves=cached_ai_moves
                    )
                    cv2.imshow(win_name, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("p"):
                        snap_dir = _PC_DIR.parent.parent / "debug_output"
                        snap_dir.mkdir(parents=True, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        cv2.imwrite(str(snap_dir / f"snap_{ts}_overlay.png"), vis)
                        cv2.imwrite(str(snap_dir / f"snap_{ts}_raw.png"), frame)
                        cv2.imwrite(str(snap_dir / "latest_overlay.png"), vis)
                        cv2.imwrite(str(snap_dir / "latest_raw.png"), frame)
                        print(f"Saved snapshot -> debug_output/snap_{ts}_overlay.png (+ raw)")
                    elif key == ord("m") and len(map_candidates) >= 2:
                        cur_idx = next(
                            (i for i, c in enumerate(map_candidates) if c.map_name == config.map_name),
                            0,
                        )
                        next_cfg = map_candidates[(cur_idx + 1) % len(map_candidates)]
                        extractor.switch_map(next_cfg)
                        config = extractor.config
                        cached_ai_moves = None
                        hand_settle_frames = 0
                        print(f"[Map] Manually switched map -> {config.map_name}")
                    elif key == ord("r") and ai_bridge is not None:
                        try:
                            if args.weights:
                                from py_bridge import WeightsConfig

                                ai_weights = WeightsConfig.load_json(args.weights)
                                print(f"Hot-reloaded AI weights from {args.weights}")
                            cached_ai_moves = _compute_ai_moves(res.packet)
                        except Exception as exc:
                            print(f"Weight reload failed: {exc}", file=sys.stderr)
                    elif key in (27, ord("q")) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        break

                elapsed = time.perf_counter() - t0
                if min_period > elapsed:
                    time.sleep(min_period - elapsed)
        finally:
            cap.release()
            if args.debug:
                cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
