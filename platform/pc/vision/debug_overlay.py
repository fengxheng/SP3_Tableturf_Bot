"""1080p Debug overlay renderer for visual calibration and runtime verification (V2-02 §7)."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from protocol import (
    BOARD_MAX_SIZE,
    CARD_GRID_SIZE,
    PREVIEW_NONE,
    BoardCell,
    CardCell,
    TableturfStatePacket,
)
from vision.config import MapConfig
from vision.preview_tracker import PreviewTrackResult

# BGR colors for board cell visualization
_BOARD_CELL_COLORS = {
    int(BoardCell.WALL): (70, 70, 70),
    int(BoardCell.EMPTY): (160, 160, 160),
    int(BoardCell.MY_NORMAL): (0, 235, 255),       # Bright yellow
    int(BoardCell.MY_SPECIAL): (0, 140, 255),      # Orange
    int(BoardCell.ENEMY_NORMAL): (255, 110, 90),   # Blue-purple
    int(BoardCell.ENEMY_SPECIAL): (255, 50, 220),  # Magenta
}

_CARD_CELL_COLORS = {
    int(CardCell.EMPTY): (80, 80, 80),
    int(CardCell.NORMAL): (0, 235, 255),
    int(CardCell.SPECIAL): (0, 140, 255),
}


def render_debug_overlay(
    frame_bgr: np.ndarray,
    config: MapConfig,
    packet: TableturfStatePacket,
    preview_result: Optional[PreviewTrackResult] = None,
    fps: float = 0.0,
) -> np.ndarray:
    """Return a copy of frame_bgr annotated with board, hand, cursor, preview, and status HUD."""
    vis = frame_bgr.copy()
    wall_mask = config.wall_mask_array()

    # 1. Draw 27x27 board sampling centers & wall markers
    ox, oy = config.board.origin_xy
    sx, sy = config.board.cell_step_xy
    for r in range(BOARD_MAX_SIZE):
        cy = int(round(oy + r * sy))
        for c in range(BOARD_MAX_SIZE):
            cx = int(round(ox + c * sx))
            cell_val = int(packet.board[r, c])
            color = _BOARD_CELL_COLORS.get(cell_val, (255, 255, 255))
            if wall_mask[r, c]:
                cv2.drawMarker(vis, (cx, cy), (65, 65, 65), cv2.MARKER_TILTED_CROSS, 6, 1)
            else:
                cv2.circle(vis, (cx, cy), 4, color, -1)
                cv2.circle(vis, (cx, cy), 4, (0, 0, 0), 1)

    # 2. Draw preview diff cells and IoU anchor crosshair
    if preview_result is not None and preview_result.diff_map is not None:
        nz_r, nz_c = np.nonzero(preview_result.diff_map)
        half_x = max(4, int(sx * 0.42))
        half_y = max(4, int(sy * 0.42))
        for r, c in zip(nz_r, nz_c):
            cx = int(round(ox + c * sx))
            cy = int(round(oy + r * sy))
            cv2.rectangle(
                vis,
                (cx - half_x, cy - half_y),
                (cx + half_x, cy + half_y),
                (0, 255, 0),
                2,
            )

    if packet.preview_row != PREVIEW_NONE and packet.preview_col != PREVIEW_NONE:
        px = int(round(ox + packet.preview_col * sx))
        py = int(round(oy + packet.preview_row * sy))
        cv2.drawMarker(vis, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
        iou_str = f"IoU={preview_result.best_iou:.2f}" if preview_result else ""
        cv2.putText(
            vis,
            f"PRV({packet.preview_row},{packet.preview_col}) {iou_str}",
            (px + 10, max(25, py - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    # 3. Draw 2x2 hand 8x8 grids, SP pips, and 6 cursor border points
    for idx, slot in enumerate(config.hand.slots):
        card = packet.hand[idx]
        gox, goy = slot.grid_origin_xy
        gsx, gsy = slot.grid_step_xy
        for r in range(CARD_GRID_SIZE):
            cy = int(round(goy + r * gsy))
            for c in range(CARD_GRID_SIZE):
                cx = int(round(gox + c * gsx))
                cval = int(card.grid[r, c])
                cv2.circle(vis, (cx, cy), 2, _CARD_CELL_COLORS.get(cval, (255, 255, 255)), -1)

        # SP cost pip markers
        for i in range(slot.sp_count_max):
            px = int(round(slot.sp_origin_xy[0] + i * slot.sp_step_x))
            py = int(round(slot.sp_origin_xy[1]))
            pip_color = (0, 165, 255) if i < card.sp_cost else (90, 90, 90)
            cv2.circle(vis, (px, py), 3, pip_color, -1)

        # Cursor border points
        is_cur = packet.cursor_slot == idx
        b_color = (0, 255, 0) if is_cur else (180, 180, 180)
        for bx, by in slot.border_points:
            cv2.circle(vis, (int(bx), int(by)), 5 if is_cur else 3, b_color, 2 if is_cur else -1)

    # Pass (4) and Special (5) button borders + Special ROI
    for btn_slot, btn_cfg in ((4, config.hand.pass_button), (5, config.hand.special_button)):
        is_cur = packet.cursor_slot == btn_slot
        b_color = (0, 255, 0) if is_cur else (180, 180, 180)
        for bx, by in btn_cfg.border_points:
            cv2.circle(vis, (int(bx), int(by)), 5 if is_cur else 3, b_color, 2 if is_cur else -1)
    sx0, sy0, sw, sh = config.hand.special_button.roi
    sp_box_color = (0, 165, 255) if packet.special_active else (120, 120, 120)
    cv2.rectangle(vis, (sx0, sy0), (sx0 + sw, sy0 + sh), sp_box_color, 2)

    # Optional squid cursor anchor boxes (when configured)
    if config.hand.cursor_squid_anchors:
        sr = config.hand.cursor_squid_radius
        for idx, (cx, cy) in enumerate(config.hand.cursor_squid_anchors):
            is_cur = packet.cursor_slot == idx
            color = (0, 255, 0) if is_cur else (110, 110, 110)
            cv2.rectangle(vis, (cx - sr, cy - sr), (cx + sr, cy + sr), color, 2 if is_cur else 1)

    # 4. Draw Turn Counter ROI and SP gauge pips
    tx, ty, tw, th = config.turn_counter.roi
    cv2.rectangle(vis, (tx, ty), (tx + tw, ty + th), (255, 255, 0), 2)
    for idx, (px, py) in enumerate(config.sp_gauge.pip_centers):
        c = (0, 200, 255) if idx < packet.my_sp else (90, 90, 90)
        cv2.circle(vis, (int(px), int(py)), 4, c, -1)

    # 5. Top status bar
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 40), (20, 20, 20), -1)
    prv_str = (
        "NONE"
        if packet.preview_row == PREVIEW_NONE
        else f"({packet.preview_row},{packet.preview_col})"
    )
    status_text = (
        f"SEQ:{packet.seq_num} | PHASE:{packet.game_phase.name} | "
        f"TURN:{packet.turn_left} | SP:{packet.my_sp} | SP_ACT:{packet.special_active} | "
        f"CUR:{packet.cursor_slot} | PRV:{prv_str} | FPS:{fps:.1f}"
    )
    cv2.putText(
        vis,
        status_text,
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return vis
