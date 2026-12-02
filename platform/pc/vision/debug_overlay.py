"""1080p Debug overlay renderer for visual calibration and runtime verification (V2-02 §7)."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import cv2
import numpy as np

from protocol import (
    BOARD_MAX_SIZE,
    CARD_GRID_SIZE,
    DECK_UNKNOWN,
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
    ai_moves: Optional[Sequence[Any]] = None,
    fsm_status: Optional[dict[str, Any]] = None,
    rec_status: Optional[dict[str, Any]] = None,
    session_status: Optional[dict[str, Any]] = None,
    ai_meta: Optional[dict[str, Any]] = None,
) -> np.ndarray:
    """Return a copy of frame_bgr annotated with board, hand, cursor, preview, optional AI Top-4, and HUD."""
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

    # 1b. Draw AI Top-4 candidate moves as semi-transparent footprint + right-side HUD (V2-03 §5.2)
    if ai_moves:
        rank_colors = [
            (0, 255, 128),   # #1: Vivid green-cyan
            (255, 220, 0),   # #2: Cyan-blue
            (0, 180, 255),   # #3: Orange
            (220, 120, 255), # #4: Pink-purple
        ]
        half_x = max(5, int(sx * 0.44))
        half_y = max(5, int(sy * 0.44))

        # Overlay #1 move footprint semi-transparently, and #2..#4 as crisp thin outlines
        overlay_layer = vis.copy()
        drew_fill = False
        for rank, mv in enumerate(ai_moves[:4]):
            if int(mv.action_type) != 1:  # AI_ACTION_PLACE
                continue
            slot = int(mv.card_slot)
            if slot < 0 or slot >= len(packet.hand) or not packet.hand[slot].valid:
                continue
            rot_grid = np.rot90(packet.hand[slot].grid, k=-int(mv.rotation))
            nz_r, nz_c = np.nonzero(rot_grid != int(CardCell.EMPTY))
            color = rank_colors[rank]
            for dr, dc in zip(nz_r, nz_c):
                br = int(mv.anchor_row) + int(dr)
                bc = int(mv.anchor_col) + int(dc)
                if not (0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE):
                    continue
                cx = int(round(ox + bc * sx))
                cy = int(round(oy + br * sy))
                if rank == 0:
                    cv2.rectangle(
                        overlay_layer,
                        (cx - half_x, cy - half_y),
                        (cx + half_x, cy + half_y),
                        color,
                        -1,
                    )
                    drew_fill = True
                    cv2.rectangle(vis, (cx - half_x, cy - half_y), (cx + half_x, cy + half_y), color, 2)
                    if int(rot_grid[dr, dc]) == int(CardCell.SPECIAL):
                        cv2.circle(vis, (cx, cy), 7, (0, 255, 255), 2)
                else:
                    inset = rank * 2
                    cv2.rectangle(
                        vis,
                        (cx - half_x + inset, cy - half_y + inset),
                        (cx + half_x - inset, cy + half_y - inset),
                        color,
                        1,
                    )
        if drew_fill:
            cv2.addWeighted(overlay_layer, 0.30, vis, 0.70, 0.0, vis)

        # Highlight the #1 recommended card directly on the left 2x2 hand panel
        best_mv = ai_moves[0]
        if int(best_mv.action_type) in (1, 2):  # PLACE or PASS
            bslot = int(best_mv.card_slot)
            if 0 <= bslot < len(config.hand.slots):
                scfg = config.hand.slots[bslot]
                bx0 = int(round(scfg.grid_origin_xy[0] - scfg.grid_step_xy[0] * 0.65))
                by0 = int(round(scfg.grid_origin_xy[1] - scfg.grid_step_xy[1] * 0.65))
                bx1 = int(round(scfg.grid_origin_xy[0] + scfg.grid_step_xy[0] * 7.65))
                by1 = int(round(scfg.grid_origin_xy[1] + scfg.grid_step_xy[1] * 7.65))
                cv2.rectangle(vis, (bx0, by0), (bx1, by1), (0, 255, 128), 3)
                rot_hint = {0: "NoRot", 1: "X x1", 2: "X x2", 3: "Y x1"}.get(int(best_mv.rotation), "")
                if int(best_mv.action_type) == 2:
                    tag = "AI #1: PASS"
                else:
                    tag = f"AI #1 {'SP ' if best_mv.use_sp else ''}{rot_hint}"
                cv2.rectangle(vis, (bx0, max(42, by0 - 24)), (bx0 + 175, by0), (0, 140, 60), -1)
                cv2.putText(
                    vis,
                    tag,
                    (bx0 + 6, max(58, by0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        # Compact right-side AI Top-4 score panel
        px0, py0 = 1365, 52
        pw, ph = 540, 34 + len(ai_moves[:4]) * 44
        cv2.rectangle(vis, (px0, py0), (px0 + pw, py0 + ph), (18, 18, 24), -1)
        cv2.rectangle(vis, (px0, py0), (px0 + pw, py0 + ph), (90, 90, 110), 1)
        header_txt = "C99 AI Top Candidates (r=reload weights)"
        if ai_meta is not None:
            r_budget = int(ai_meta.get("rollout_budget", 0) or 0)
            if r_budget > 0:
                r_ms = float(ai_meta.get("compute_ms", 0.0) or 0.0)
                header_txt = f"{header_txt} | R:{r_budget} ({r_ms:.0f}ms)"
        cv2.putText(
            vis,
            header_txt,
            (px0 + 10, py0 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 230, 255),
            1,
            cv2.LINE_AA,
        )
        for rank, mv in enumerate(ai_moves[:4]):
            color = rank_colors[rank]
            y_line1 = py0 + 48 + rank * 44
            y_line2 = y_line1 + 18
            act = int(mv.action_type)
            if act == 1:
                hdr = (
                    f"#{rank+1} S{mv.card_slot} R{mv.rotation} "
                    f"{'SP' if mv.use_sp else 'NM'} ({mv.anchor_row},{mv.anchor_col}) "
                    f"TOT={mv.total_score}"
                )
            elif act == 2:
                hdr = f"#{rank+1} PASS (discard S{mv.card_slot}) TOT={mv.total_score}"
            elif act == 3:
                hdr = f"#{rank+1} MULLIGAN: KEEP (cells={mv.total_score})"
            elif act == 4:
                hdr = f"#{rank+1} MULLIGAN: REDRAW (cells={mv.total_score})"
            else:
                hdr = f"#{rank+1} NONE"
            bd = mv.breakdown
            mob_val = getattr(bd, "mobility_score", 0)
            adv_val = getattr(bd, "adversarial_score", 0)
            nn_val = getattr(bd, "nnue_score", 0)
            extra = ""
            if mob_val != 0:
                extra += f" mob={mob_val}"
            if adv_val != 0:
                extra += f" adv={adv_val}"
            if nn_val != 0:
                extra += f" nn={nn_val}"
            sub = (
                f"   area={bd.area_score} terr={bd.territory_score} fr={bd.frontier_score} "
                f"sp+={bd.sp_gain_score} eSP=-{bd.enemy_sp_penalty} p2={bd.ply2_score}{extra}"
            )
            cv2.putText(vis, hdr, (px0 + 10, y_line1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            cv2.putText(vis, sub, (px0 + 10, y_line2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (185, 195, 205), 1, cv2.LINE_AA)

    # 1c. AutoPilot / C99 FSM + STM32 HID status panel (when --hid-port is active)
    if fsm_status is not None:
        fx0, fy0 = 1365, 272
        fw, fh = 540, 114
        enabled = bool(fsm_status.get("enabled", False))
        usb_name = str(fsm_status.get("usb_state", "UNKNOWN"))
        border_col = (0, 220, 100) if (enabled and usb_name == "READY") else (0, 180, 255)
        cv2.rectangle(vis, (fx0, fy0), (fx0 + fw, fy0 + fh), (18, 22, 26), -1)
        cv2.rectangle(vis, (fx0, fy0), (fx0 + fw, fy0 + fh), border_col, 2)

        mode_str = "AUTO PILOT: ON  [SPACE=pause]" if enabled else "AUTO PILOT: PAUSED  [SPACE=start]"
        cv2.putText(
            vis,
            mode_str,
            (fx0 + 10, fy0 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 255, 128) if enabled else (0, 210, 255),
            2,
            cv2.LINE_AA,
        )
        line1 = (
            f"FSM:{fsm_status.get('state', 'IDLE')} | "
            f"HID:{fsm_status.get('port', '-')}({usb_name}) "
            f"Q={fsm_status.get('queue', 0)} Sent={fsm_status.get('sent', 0)}"
        )
        line2 = str(fsm_status.get("target", "Target: -"))
        line3 = str(fsm_status.get("last_log", "[SPACE]=auto [l]=L+R+A [a/b/x/y/Enter]=btn [c]=clear"))[:68]
        cv2.putText(vis, line1, (fx0 + 10, fy0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 235, 245), 1, cv2.LINE_AA)
        cv2.putText(vis, line2, (fx0 + 10, fy0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 245, 210), 1, cv2.LINE_AA)
        cv2.putText(vis, line3, (fx0 + 10, fy0 + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (170, 185, 200), 1, cv2.LINE_AA)

    # 1d. Session / Menu automation HUD (when multi-battle / NPC automation is active)
    if session_status is not None:
        sx0 = 1365
        sy0 = 396 if fsm_status is not None else 272
        sw, sh = 540, 114
        completed = bool(session_status.get("completed", False))
        s_border = (0, 220, 255) if completed else (210, 165, 60)
        cv2.rectangle(vis, (sx0, sy0), (sx0 + sw, sy0 + sh), (18, 20, 28), -1)
        cv2.rectangle(vis, (sx0, sy0), (sx0 + sw, sy0 + sh), s_border, 2)

        hdr_tag = "DONE [SPACE=restart]" if completed else f"MENU: {session_status.get('screen', 'NONE')}"
        hdr = f"SESSION [{session_status.get('mode', 'REMATCH')}] | {hdr_tag}"
        s_line1 = str(session_status.get("progress", ""))[:68]
        s_line2 = str(session_status.get("target", ""))[:68]
        s_line3 = str(session_status.get("last_log", ""))[:68]
        cv2.putText(
            vis,
            hdr[:62],
            (sx0 + 10, sy0 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 235, 255) if completed else (255, 220, 120),
            2 if completed else 1,
            cv2.LINE_AA,
        )
        cv2.putText(vis, s_line1, (sx0 + 10, sy0 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (230, 235, 245), 1, cv2.LINE_AA)
        cv2.putText(vis, s_line2, (sx0 + 10, sy0 + 74), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (180, 235, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, s_line3, (sx0 + 10, sy0 + 98), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 185, 200), 1, cv2.LINE_AA)

    # 2. Draw preview diff cells (constrained to matched card footprint when locked) and IoU anchor
    half_x = max(4, int(sx * 0.42))
    half_y = max(4, int(sy * 0.42))
    has_matched_preview = (
        packet.preview_row != PREVIEW_NONE
        and packet.preview_col != PREVIEW_NONE
        and preview_result is not None
        and preview_result.matched_mask is not None
    )
    if has_matched_preview:
        # Draw any extra stray diff cells outside the matched card shape in thin amber
        if preview_result.diff_map is not None:
            stray_r, stray_c = np.nonzero(
                (preview_result.diff_map != 0) & (preview_result.matched_mask == 0)
            )
            for r, c in zip(stray_r, stray_c):
                cx = int(round(ox + c * sx))
                cy = int(round(oy + r * sy))
                cv2.rectangle(
                    vis,
                    (cx - half_x + 2, cy - half_y + 2),
                    (cx + half_x - 2, cy + half_y - 2),
                    (0, 180, 255),
                    1,
                )
        # Draw exact matched card footprint cells in crisp green
        m_r, m_c = np.nonzero(preview_result.matched_mask)
        for r, c in zip(m_r, m_c):
            cx = int(round(ox + c * sx))
            cy = int(round(oy + r * sy))
            cv2.rectangle(
                vis,
                (cx - half_x, cy - half_y),
                (cx + half_x, cy + half_y),
                (0, 255, 0),
                2,
            )
    elif preview_result is not None and preview_result.diff_map is not None:
        nz_r, nz_c = np.nonzero(preview_result.diff_map)
        box_col = (0, 100, 255) if preview_result.diff_anomalous else (0, 255, 0)
        for r, c in zip(nz_r, nz_c):
            cx = int(round(ox + c * sx))
            cy = int(round(oy + r * sy))
            cv2.rectangle(
                vis,
                (cx - half_x, cy - half_y),
                (cx + half_x, cy + half_y),
                box_col,
                2,
            )

    if packet.preview_row != PREVIEW_NONE and packet.preview_col != PREVIEW_NONE:
        px = int(round(ox + packet.preview_col * sx))
        py = int(round(oy + packet.preview_row * sy))
        cv2.drawMarker(vis, (px, py), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
        slot_str = (
            f"S{preview_result.matched_slot} R{preview_result.matched_rotation} "
            if (preview_result and preview_result.matched_slot >= 0)
            else ""
        )
        iou_str = f"IoU={preview_result.best_iou:.2f}" if preview_result else ""
        rec_tag = ""
        if preview_result and preview_result.recovery_mode:
            short_mode = {
                "dim_adapted": "dim",
                "texture_shape": "tex",
                "full_recall": "fit",
                "flame_occluded": "occ",
            }.get(preview_result.recovery_mode, preview_result.recovery_mode)
            rec_tag = f" [{short_mode}]"
        cv2.putText(
            vis,
            f"PRV({packet.preview_row},{packet.preview_col}) {slot_str}{iou_str}{rec_tag}",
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
    if packet.preview_row == PREVIEW_NONE:
        if preview_result is not None and preview_result.diff_anomalous:
            prv_str = f"NONE(ANOM {preview_result.diff_count}/{preview_result.expected_cells})"
        else:
            prv_str = "NONE"
    else:
        prv_str = f"({packet.preview_row},{packet.preview_col})"
    esp_val = int(packet.deck_info.enemy_sp)
    sp_disp = f"SP:{packet.my_sp}/{esp_val}" if esp_val != DECK_UNKNOWN else f"SP:{packet.my_sp}"
    status_text = (
        f"SEQ:{packet.seq_num} | MAP:{config.map_name} | PHASE:{packet.game_phase.name} | "
        f"TURN:{packet.turn_left} | {sp_disp} | SP_ACT:{packet.special_active} | "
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

    # 6. Top-right per-match auto-recorder status pill
    if rec_status is not None:
        r_state = str(rec_status.get("state", "STANDBY"))
        r_saved = bool(rec_status.get("saved", False))
        r_reason = str(rec_status.get("save_reason", ""))
        r_mode = str(rec_status.get("archive_mode", ""))
        r_auto_loss = bool(rec_status.get("auto_save_losses", False))
        r_auto_win = bool(rec_status.get("auto_save_wins", False))
        dur_s = int(float(rec_status.get("duration_sec", 0.0)))
        mm, ss = divmod(dur_s, 60)
        if r_auto_loss and r_auto_win:
            tag_hint = "[auto-all]"
        elif r_auto_loss:
            tag_hint = "[auto-L/D]"
        elif r_auto_win:
            tag_hint = "[auto-win]"
        else:
            tag_hint = "[s=save]"
        if r_saved:
            pill_bg = (25, 110, 40)
            dot_col = (80, 255, 120)
            if r_reason == "auto_loss":
                pill_txt = f"LOSS SAVED {mm:02d}:{ss:02d}"
            elif r_reason == "auto_draw":
                pill_txt = f"DRAW SAVED {mm:02d}:{ss:02d}"
            elif r_reason == "auto_win":
                pill_txt = (
                    f"WIN LITE {mm:02d}:{ss:02d}"
                    if r_mode == "lightweight"
                    else f"WIN SAVED {mm:02d}:{ss:02d}"
                )
            else:
                pill_txt = f"MATCH SAVED {mm:02d}:{ss:02d} [s=upd]"
        elif r_state == "RECORDING":
            pill_bg = (35, 35, 115)
            dot_col = (60, 60, 255)
            pill_txt = f"REC {mm:02d}:{ss:02d} {tag_hint}"
        elif r_state == "POST_MATCH":
            pill_bg = (25, 85, 125)
            dot_col = (0, 210, 255)
            pill_txt = f"LAST {mm:02d}:{ss:02d} {tag_hint}"
        else:
            pill_bg = (45, 45, 50)
            dot_col = (140, 140, 140)
            pill_txt = f"STANDBY {tag_hint}" if (r_auto_loss or r_auto_win) else "REC STANDBY [s=save]"

        px0, py0, px1, py1 = vis.shape[1] - 320, 4, vis.shape[1] - 10, 36
        cv2.rectangle(vis, (px0, py0), (px1, py1), pill_bg, -1)
        cv2.rectangle(vis, (px0, py0), (px1, py1), dot_col, 1)
        cv2.circle(vis, (px0 + 14, (py0 + py1) // 2), 5, dot_col, -1)
        cv2.putText(
            vis,
            pill_txt,
            (px0 + 26, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    return vis
