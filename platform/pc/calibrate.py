"""Interactive 1080p calibration & live debug overlay tool (V2-02 §7).

Usage:
    uv run python platform/pc/calibrate.py --source 0 --config platform/pc/configs/map_config_default.json
    uv run python platform/pc/calibrate.py --source screenshot_1080p.png --config platform/pc/configs/map_config_mainstreet.json

Hotkeys in the interactive window:
    [1..6]  Select board palette class to sample on next left-click:
            1=wall, 2=empty, 3=my_normal, 4=my_special, 5=enemy_normal, 6=enemy_special
    [g]     Calibrate 27x27 board grid: click center of (0,0), then center of (26,26)
    [w]     Toggle static wall_mask cell on left-click
    [t]     Capture current turn_counter ROI as a template (prompts turn 1..12 in console)
    [c]     Auto-classify current playable board cells into wall_mask (cells classified as WALL -> static wall)
    [p]     Save 1080p snapshot (both overlay & raw) to debug_output/
    [s]     Save config JSON (and turn templates if captured)
    [q/ESC] Quit
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

_PC_DIR = Path(__file__).resolve().parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import BOARD_MAX_SIZE, BoardCell, GamePhase
from vision.capture_device import list_capture_devices, resolve_capture_source
from vision.color_utils import bgr_to_lab, sample_patch_mean_bgr
from vision.config import BOARD_PALETTE_KEYS, MapConfig, create_default_config
from vision.debug_overlay import render_debug_overlay
from vision.turn_ocr import TurnOCR
from vision_extractor import VisionExtractor


class InteractiveCalibrator:
    """Handles mouse/keyboard interactive calibration for MapConfig."""

    def __init__(self, config: MapConfig, save_path: Path) -> None:
        self.config = config
        self.save_path = save_path
        self.extractor = VisionExtractor(config)
        self.mode: str = "view"  # view | palette:<key> | grid_p0 | grid_p1 | wall_toggle
        self._grid_p0: Optional[Tuple[int, int]] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_vis: Optional[np.ndarray] = None
        self._snapshot_dir: Path = _PC_DIR.parent.parent / "debug_output"
        self._message: str = "Ready. [1-6] palette, [g] grid, [w] wall, [t] turn, [p] snap, [s] save, [q] quit"

    def _rebuild_extractor(self) -> None:
        templates = dict(self.extractor.turn_ocr.templates)
        self.extractor = VisionExtractor(
            self.config,
            turn_ocr=TurnOCR(self.config.turn_counter, templates=templates),
        )

    def on_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or self._latest_frame is None:
            return

        if self.mode.startswith("palette:"):
            key = self.mode.split(":", 1)[1]
            mean_bgr = sample_patch_mean_bgr(
                self._latest_frame, x, y, radius=self.config.board.sample_radius
            )
            lab = bgr_to_lab(mean_bgr)
            self.config.board.palette_lab[key] = [round(float(v), 2) for v in lab]
            self._rebuild_extractor()
            self._message = f"Sampled palette '{key}' at ({x},{y}) -> Lab={self.config.board.palette_lab[key]}"
            self.mode = "view"

        elif self.mode == "grid_p0":
            self._grid_p0 = (x, y)
            self.mode = "grid_p1"
            self._message = f"Grid (0,0) set to ({x},{y}). Now click center of (26,26)..."

        elif self.mode == "grid_p1" and self._grid_p0 is not None:
            x0, y0 = self._grid_p0
            step_x = (x - x0) / float(BOARD_MAX_SIZE - 1)
            step_y = (y - y0) / float(BOARD_MAX_SIZE - 1)
            self.config.board.origin_xy = (round(float(x0), 2), round(float(y0), 2))
            self.config.board.cell_step_xy = (round(step_x, 3), round(step_y, 3))
            self._rebuild_extractor()
            self._message = f"Grid calibrated: origin=({x0},{y0}), step=({step_x:.2f},{step_y:.2f})"
            self.mode = "view"

        elif self.mode == "wall_toggle":
            ox, oy = self.config.board.origin_xy
            sx, sy = self.config.board.cell_step_xy
            col = int(round((x - ox) / sx))
            row = int(round((y - oy) / sy))
            if 0 <= row < BOARD_MAX_SIZE and 0 <= col < BOARD_MAX_SIZE:
                cur = self.config.board.wall_mask[row][col]
                self.config.board.wall_mask[row][col] = 0 if cur else 1
                self._rebuild_extractor()
                self._message = f"Toggled wall_mask[{row}][{col}] -> {self.config.board.wall_mask[row][col]}"

    def handle_key(self, key: int) -> bool:
        """Process keycode. Returns False to exit."""
        if key in (27, ord("q")):
            return False

        if ord("1") <= key <= ord("6"):
            idx = key - ord("1")
            p_key = BOARD_PALETTE_KEYS[idx]
            self.mode = f"palette:{p_key}"
            self._message = f"Click a '{p_key}' tile on the board to sample Lab centroid..."
        elif key == ord("g"):
            self.mode = "grid_p0"
            self._message = "Grid calibration: click center of top-left cell (0,0)..."
        elif key == ord("w"):
            self.mode = "view" if self.mode == "wall_toggle" else "wall_toggle"
            self._message = f"Wall mask toggle mode: {'ON' if self.mode == 'wall_toggle' else 'OFF'}"
        elif key == ord("c") and self._latest_frame is not None:
            # Auto-populate wall_mask from current raw classification
            board_lab = self.extractor.board_detector.sample_board_lab(self._latest_frame)
            raw_cls = self.extractor.board_detector.classify_raw(board_lab)
            new_mask = (raw_cls == int(BoardCell.WALL)).astype(int).tolist()
            self.config.board.wall_mask = new_mask
            self._rebuild_extractor()
            self._message = "Updated static wall_mask from current WALL cells."
        elif key == ord("t") and self._latest_frame is not None:
            try:
                raw_in = input("Enter turn number (1..12) to capture template (blank to cancel): ").strip()
                if raw_in:
                    t_num = int(raw_in)
                    self.extractor.turn_ocr.add_template_from_frame(t_num, self._latest_frame)
                    self._message = f"Captured turn template for turn={t_num} (total={len(self.extractor.turn_ocr.templates)})"
            except Exception as exc:
                self._message = f"Template capture failed: {exc}"
        elif key == ord("p") and self._latest_frame is not None and self._latest_vis is not None:
            self._snapshot_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            overlay_path = self._snapshot_dir / f"snap_{ts}_overlay.png"
            raw_path = self._snapshot_dir / f"snap_{ts}_raw.png"
            cv2.imwrite(str(overlay_path), self._latest_vis)
            cv2.imwrite(str(raw_path), self._latest_frame)
            cv2.imwrite(str(self._snapshot_dir / "latest_overlay.png"), self._latest_vis)
            cv2.imwrite(str(self._snapshot_dir / "latest_raw.png"), self._latest_frame)
            self._message = f"Saved snapshot: {overlay_path.name} (+ raw)"
        elif key == ord("s"):
            if self.extractor.turn_ocr.templates:
                tmpl_path = self.save_path.with_name(f"{self.save_path.stem}_turn_templates.json")
                self.extractor.turn_ocr.save_templates(tmpl_path)
                self.config.turn_counter.templates_file = str(tmpl_path)
            self.config.save(self.save_path)
            self._message = f"Saved config to {self.save_path}"
        return True

    def render(self, frame_bgr: np.ndarray) -> np.ndarray:
        self._latest_frame = frame_bgr
        res = self.extractor.process_frame(frame_bgr, phase_override=GamePhase.TURN_HAND)
        vis = render_debug_overlay(frame_bgr, self.config, res.packet, res.preview_result)
        # Bottom calibration instruction bar
        h, w = vis.shape[:2]
        cv2.rectangle(vis, (0, h - 38), (w, h), (20, 20, 20), -1)
        cv2.putText(
            vis,
            f"[{self.mode}] {self._message}",
            (16, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (120, 255, 180),
            2,
            cv2.LINE_AA,
        )
        self._latest_vis = vis
        return vis


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tableturf Interactive Calibration Tool (V2-02)")
    parser.add_argument(
        "--source",
        default="",
        help="Camera index, device name substring (e.g. UVC02), video/screenshot path, or omit to choose interactively",
    )
    parser.add_argument("--list-devices", action="store_true", help="List available video capture devices and exit")
    parser.add_argument(
        "--config",
        default=str(_PC_DIR / "configs" / "map_config_default.json"),
        help="Path to load/save map_config_<name>.json",
    )
    parser.add_argument("--map-name", default="default", help="Map name when creating a new config")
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

    cfg_path = Path(args.config)
    config = MapConfig.load(cfg_path) if cfg_path.exists() else create_default_config(args.map_name)
    cal = InteractiveCalibrator(config, save_path=cfg_path)

    is_image = isinstance(cap_src, str) and Path(cap_src).is_file() and Path(cap_src).suffix.lower() in {
        ".png", ".jpg", ".jpeg", ".bmp"
    }
    win_name = "Tableturf Calibrator"

    if is_image:
        src_path = Path(cap_src)
        frame = cv2.imread(str(src_path))
        if frame is None:
            print(f"Failed to read image: {src_path}", file=sys.stderr)
            return 1
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 720)
        cv2.setMouseCallback(win_name, cal.on_mouse)
        while True:
            vis = cal.render(frame)
            cv2.imshow(win_name, vis)
            key = cv2.waitKey(30) & 0xFF
            if key != 255 and not cal.handle_key(key):
                break
        cv2.destroyAllWindows()
        return 0

    # Open capture BEFORE creating HighGUI window to avoid Windows COM/MSMF deadlock
    if isinstance(cap_src, int) and sys.platform == "win32":
        cap = cv2.VideoCapture(cap_src, cv2.CAP_MSMF)
    else:
        cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        print(f"Failed to open source: {cap_src}", file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.resolution[1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720)
    cv2.setMouseCallback(win_name, cal.on_mouse)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vis = cal.render(frame)
            cv2.imshow(win_name, vis)
            key = cv2.waitKey(1) & 0xFF
            if key != 255 and not cal.handle_key(key):
                break
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
