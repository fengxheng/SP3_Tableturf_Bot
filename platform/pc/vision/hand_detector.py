"""2x2 Hand card detector (single-state latch), 6-slot cursor, SP gauge, and Special state (V2-02 §2-3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from protocol import (
    CARD_GRID_SIZE,
    CURSOR_UNKNOWN,
    HAND_CARD_COUNT,
    CardCell,
    GamePhase,
    HandCardInfo,
)
from vision.color_utils import (
    bgr_to_hsv,
    bgr_to_lab,
    classify_lab_nearest,
    sample_patch_mean_bgr,
    sample_points_mean_bgr,
)
from vision.config import HandConfig, HandSlotConfig, MapConfig, SpGaugeConfig


@dataclass
class HandDetectionResult:
    hand: List[HandCardInfo]
    cursor_slot: int
    my_sp: int
    special_active: int
    latched: bool


class HandDetector:
    """Extracts 2x2 hand cards (latched per turn), cursor_slot (0..5/-1), my_sp, and special_active."""

    def __init__(self, config: MapConfig) -> None:
        self.hand_cfg: HandConfig = config.hand
        self.sp_cfg: SpGaugeConfig = config.sp_gauge
        self._card_palette_lab: np.ndarray = config.card_palette_array()

        self._latched_hand: List[HandCardInfo] = [HandCardInfo() for _ in range(HAND_CARD_COUNT)]
        self._is_latched: bool = False
        self._stable_hand_frames: int = 0
        self._last_turn_left: int = 0

        # Precompute 8x8 sampling coordinates for each of the 4 hand slots
        self._slot_coords: List[Tuple[np.ndarray, np.ndarray]] = []
        for slot in self.hand_cfg.slots:
            ox, oy = slot.grid_origin_xy
            sx, sy = slot.grid_step_xy
            rows = np.arange(CARD_GRID_SIZE, dtype=np.float32)
            cols = np.arange(CARD_GRID_SIZE, dtype=np.float32)
            cc, rr = np.meshgrid(cols, rows, indexing="xy")
            xs = ox + cc * sx
            ys = oy + rr * sy
            self._slot_coords.append((xs, ys))

    def reset_latch(self) -> None:
        """Clear latched hand cards (called on new turn, Mulligan, or Result)."""
        self._is_latched = False
        self._stable_hand_frames = 0

    def sample_card_slot(self, frame_bgr: np.ndarray, slot_idx: int) -> HandCardInfo:
        """Sample a single hand card's 8x8 geometry and SP cost pips."""
        if slot_idx >= len(self.hand_cfg.slots):
            return HandCardInfo()

        slot_cfg: HandSlotConfig = self.hand_cfg.slots[slot_idx]
        xs, ys = self._slot_coords[slot_idx]
        means_bgr = sample_points_mean_bgr(
            frame_bgr, xs, ys, radius=self.hand_cfg.sample_radius
        )
        # In Splatoon 3 Tableturf, hand cards that have no legal normal placement are dimmed
        # (~0.53x linear RGB scaling, ink V ~120..140 instead of ~250). Without normalizing
        # brightness first, dimmed yellow normal tiles classify as SPECIAL, dimmed orange
        # special tiles drop to EMPTY (shrinking the card shape and creating fake legal moves!),
        # and dimmed SP pips fall below the V threshold (reading sp_cost=0).
        means_hsv = bgr_to_hsv(means_bgr)
        ink_like = (
            (means_hsv[:, :, 0] >= 10.0)
            & (means_hsv[:, :, 0] <= 42.0)
            & (means_hsv[:, :, 1] >= 160.0)
            & (means_hsv[:, :, 2] >= 90.0)
        )
        dim_scale = 1.0
        if np.any(ink_like):
            ink_vmax = float(means_hsv[ink_like, 2].max())
            if 90.0 <= ink_vmax <= 190.0:
                dim_scale = 250.0 / ink_vmax
        norm_bgr = np.clip(means_bgr * dim_scale, 0.0, 255.0) if dim_scale != 1.0 else means_bgr
        means_lab = bgr_to_lab(norm_bgr)
        grid_cls, _ = classify_lab_nearest(
            means_lab, self._card_palette_lab, weights=(1.0, 1.0, 1.0)
        )
        grid = grid_cls.astype(np.uint8)

        cell_count = int(np.count_nonzero(grid != int(CardCell.EMPTY)))
        valid = 1 if cell_count > 0 else 0

        # Sample SP cost pips horizontally from sp_origin_xy (apply same dim_scale for dimmed cards)
        sp_cost = 0
        if valid and slot_cfg.sp_count_max > 0:
            sp_xs = np.array(
                [slot_cfg.sp_origin_xy[0] + i * slot_cfg.sp_step_x for i in range(slot_cfg.sp_count_max)],
                dtype=np.float32,
            )
            sp_ys = np.full(slot_cfg.sp_count_max, slot_cfg.sp_origin_xy[1], dtype=np.float32)
            sp_bgr = sample_points_mean_bgr(frame_bgr, sp_xs, sp_ys, radius=1)
            if dim_scale != 1.0:
                sp_bgr = np.clip(sp_bgr * dim_scale, 0.0, 255.0)
            sp_hsv = bgr_to_hsv(sp_bgr)
            low = np.asarray(self.hand_cfg.sp_pip_hsv_low, dtype=np.float32)
            high = np.asarray(self.hand_cfg.sp_pip_hsv_high, dtype=np.float32)
            in_range = np.all((sp_hsv >= low) & (sp_hsv <= high), axis=-1)
            sp_cost = int(np.count_nonzero(in_range))

        return HandCardInfo(valid=valid, sp_cost=sp_cost, cell_count=cell_count, grid=grid)

    def sample_all_hand_cards(self, frame_bgr: np.ndarray) -> List[HandCardInfo]:
        return [self.sample_card_slot(frame_bgr, i) for i in range(HAND_CARD_COUNT)]

    def detect_selected_slot_ribbon(self, frame_bgr: np.ndarray) -> Optional[int]:
        """Detect which hand slot (0..3) currently displays the white card-name ribbon above it.

        In Splatoon 3 Tableturf, entering TURN_BOARD (or hovering a card in TURN_HAND)
        displays a bright neutral white/light-gray card-name banner directly above the
        selected card slot, while the other 3 slots remain dark purple/dimmed.
        Returns slot index 0..3 when uniquely detected, otherwise None.
        """
        fh, fw = frame_bgr.shape[:2]
        n_slots = min(HAND_CARD_COUNT, len(self.hand_cfg.slots))
        if n_slots == 0:
            return None

        fracs: List[float] = []
        for idx in range(n_slots):
            slot = self.hand_cfg.slots[idx]
            ox, oy = slot.grid_origin_xy
            sx, sy = slot.grid_step_xy
            cx = int(round(ox + 3.5 * sx))
            cy = int(round(oy - 2.3 * sy))
            x0 = max(0, cx - 40)
            x1 = min(fw, cx + 41)
            y0 = max(0, cy - 6)
            y1 = min(fh, cy + 7)
            if x0 >= x1 or y0 >= y1:
                fracs.append(0.0)
                continue
            crop_hsv = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
            # Neutral bright ribbon pixels: high V (> 140), low S (< 40)
            white_mask = (crop_hsv[:, :, 2] > 140) & (crop_hsv[:, :, 1] < 40)
            fracs.append(float(np.mean(white_mask)))

        order = sorted(range(n_slots), key=lambda i: fracs[i], reverse=True)
        best_idx = order[0]
        best_val = fracs[best_idx]
        second_val = fracs[order[1]] if n_slots >= 2 else 0.0
        if best_val >= 0.20 and (best_val - second_val) >= 0.15:
            return best_idx
        return None

    def detect_cursor_slot(self, frame_bgr: np.ndarray) -> int:
        """Detect cursor slot across 6 slots: 0..3 (hand), 4 (Pass), 5 (Special).

        If `cursor_squid_anchors` (6 bottom-left neon-lime squid positions) is configured,
        uses neon-lime pixel counting in each disjoint box (immune to button color/glow).
        Otherwise falls back to border brightness detection.
        """
        if self.hand_cfg.cursor_squid_anchors:
            fh, fw = frame_bgr.shape[:2]
            r = max(4, int(self.hand_cfg.cursor_squid_radius))
            low = np.asarray(self.hand_cfg.cursor_squid_hsv_low, dtype=np.uint8)
            high = np.asarray(self.hand_cfg.cursor_squid_hsv_high, dtype=np.uint8)

            best_slot = CURSOR_UNKNOWN
            best_count = 0
            for idx, (cx, cy) in enumerate(self.hand_cfg.cursor_squid_anchors):
                x0 = max(0, int(cx) - r)
                x1 = min(fw, int(cx) + r)
                y0 = max(0, int(cy) - r)
                y1 = min(fh, int(cy) + r)
                if x0 >= x1 or y0 >= y1:
                    continue
                crop_hsv = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(crop_hsv, low, high)
                cnt = int(cv2.countNonZero(mask))
                if cnt > best_count:
                    best_count = cnt
                    best_slot = idx

            if best_count < self.hand_cfg.cursor_squid_min_pixels:
                return CURSOR_UNKNOWN
            return best_slot

        border_groups: List[List[Tuple[int, int]]] = [
            slot.border_points for slot in self.hand_cfg.slots[:HAND_CARD_COUNT]
        ]
        while len(border_groups) < HAND_CARD_COUNT:
            border_groups.append([])
        border_groups.append(self.hand_cfg.pass_button.border_points)
        border_groups.append(self.hand_cfg.special_button.border_points)

        best_slot = CURSOR_UNKNOWN
        best_v = -1.0
        for idx, pts in enumerate(border_groups):
            if not pts:
                continue
            xs = np.array([p[0] for p in pts], dtype=np.float32)
            ys = np.array([p[1] for p in pts], dtype=np.float32)
            bgrs = sample_points_mean_bgr(frame_bgr, xs, ys, radius=1)
            hsvs = bgr_to_hsv(bgrs)
            mean_v = float(hsvs[:, 2].mean())
            if mean_v > best_v:
                best_v = mean_v
                best_slot = idx

        if best_v < self.hand_cfg.cursor_v_threshold:
            return CURSOR_UNKNOWN
        return best_slot

    def detect_my_sp(self, frame_bgr: np.ndarray) -> int:
        """Count lit SP pips in bottom-left SP gauge (0~30)."""
        pts = self.sp_cfg.pip_centers
        if not pts:
            return 0
        xs = np.array([p[0] for p in pts], dtype=np.float32)
        ys = np.array([p[1] for p in pts], dtype=np.float32)
        bgrs = sample_points_mean_bgr(frame_bgr, xs, ys, radius=self.sp_cfg.sample_radius)
        hsvs = bgr_to_hsv(bgrs)
        low = np.asarray(self.sp_cfg.active_hsv_low, dtype=np.float32)
        high = np.asarray(self.sp_cfg.active_hsv_high, dtype=np.float32)
        lit = np.all((hsvs >= low) & (hsvs <= high), axis=-1)
        return min(30, int(np.count_nonzero(lit)))

    def detect_enemy_sp(self, frame_bgr: np.ndarray) -> Optional[int]:
        """Count lit cyan enemy SP pips in top-left opponent HUD (0..30), or None if HUD obscured.

        When Special Attack is active in TURN_HAND, the top banner covers the opponent SP bar;
        similarly synthetic frames without the top-left purple accent bar return None so the
        stateful DeckTracker estimator acts as a seamless fallback.
        """
        fh, fw = frame_bgr.shape[:2]
        sx = fw / 1920.0
        sy = fh / 1080.0

        bx0 = max(0, min(fw - 1, int(round(26 * sx))))
        bx1 = max(bx0 + 1, min(fw, int(round(36 * sx))))
        by0 = max(0, min(fh - 1, int(round(24 * sy))))
        by1 = max(by0 + 1, min(fh, int(round(86 * sy))))
        bar = frame_bgr[by0:by1, bx0:bx1]
        if bar.size == 0:
            return None
        bar_hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        purp = (
            (bar_hsv[:, :, 0] >= 108)
            & (bar_hsv[:, :, 0] <= 138)
            & (bar_hsv[:, :, 1] >= 140)
            & (bar_hsv[:, :, 2] >= 170)
        )
        if float(np.mean(purp)) < 0.35:
            return None

        rx0 = max(0, min(fw - 1, int(round(40 * sx))))
        rx1 = max(rx0 + 1, min(fw, int(round(540 * sx))))
        ry0 = max(0, min(fh - 1, int(round(55 * sy))))
        ry1 = max(ry0 + 1, min(fh, int(round(90 * sy))))
        strip = frame_bgr[ry0:ry1, rx0:rx1]
        if strip.size == 0:
            return None
        strip_hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        cyan = (
            (strip_hsv[:, :, 0] >= 80)
            & (strip_hsv[:, :, 0] <= 105)
            & (strip_hsv[:, :, 1] >= 120)
            & (strip_hsv[:, :, 2] >= 180)
        ).astype(np.uint8)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(cyan)

        min_w = max(4, int(round(14.0 * sx)))
        max_w = max(min_w + 1, int(round(34.0 * sx)))
        min_h = max(4, int(round(14.0 * sy)))
        max_h = max(min_h + 1, int(round(34.0 * sy)))
        min_area = max(16, int(round(180.0 * sx * sy)))
        max_area = max(min_area + 1, int(round(750.0 * sx * sy)))

        count = 0
        for k in range(1, n_cc):
            w = int(stats[k, cv2.CC_STAT_WIDTH])
            h = int(stats[k, cv2.CC_STAT_HEIGHT])
            area = int(stats[k, cv2.CC_STAT_AREA])
            if min_w <= w <= max_w and min_h <= h <= max_h and min_area <= area <= max_area:
                count += 1
        return min(30, count)

    def detect_special_active(self, frame_bgr: np.ndarray) -> int:
        """Detect whether Special Attack mode is currently active (0/1) via Special button glow."""
        x, y, w, h = self.hand_cfg.special_button.roi
        fh, fw = frame_bgr.shape[:2]
        x0 = max(0, min(fw - 1, int(x)))
        y0 = max(0, min(fh - 1, int(y)))
        x1 = max(x0 + 1, min(fw, int(x + w)))
        y1 = max(y0 + 1, min(fh, int(y + h)))
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return 0
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mean_h = float(hsv[:, :, 0].mean())
        mean_s = float(hsv[:, :, 1].mean())
        mean_v = float(hsv[:, :, 2].mean())
        # Unlocked-but-inactive Special button is purple (H ~ 115..145);
        # Activated Special button glows bright yellow/orange (H <= 45).
        is_warm_glow = mean_h <= 45.0 or mean_h >= 165.0
        if (
            is_warm_glow
            and mean_s >= self.hand_cfg.special_active_min_s
            and mean_v >= self.hand_cfg.special_active_min_v
        ):
            return 1
        return 0

    def is_turn_hand_panel_active(self, frame_bgr: np.ndarray) -> bool:
        """Verify left Pass/Special panel is genuinely active (not dimmed or turn-resolving).

        During turn-resolution animations, a flying yellow SP orb can occasionally cross a
        squid-cursor anchor while the background phase anchor stays mid-gray. In genuine
        TURN_HAND, either the Pass button is bright purple (mean_V >= 165), grayed-out
        during Special Attack (low-S light gray fraction >= 0.45 and mean_V >= 115), or
        the Special button itself is glowing active.
        """
        x, y, w, h = self.hand_cfg.pass_button.roi
        if w < 20 or h < 20:
            return True
        fh, fw = frame_bgr.shape[:2]
        x0 = max(0, min(fw - 1, int(x)))
        y0 = max(0, min(fh - 1, int(y)))
        x1 = max(x0 + 1, min(fw, int(x + w)))
        y1 = max(y0 + 1, min(fh, int(y + h)))
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return True
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mean_v = float(hsv[:, :, 2].mean())
        if mean_v >= 165.0:
            return True
        gray_btn_frac = float(np.mean((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 110)))
        if gray_btn_frac >= 0.45 and mean_v >= 115.0:
            return True
        return self.detect_special_active(frame_bgr) == 1

    def detect_turn_board_special_banner(self, frame_bgr: np.ndarray) -> bool:
        """Detect the bottom-right Special Attack instruction banner visible during TURN_BOARD.

        In Splatoon 3 Tableturf, entering TURN_BOARD with Special Attack active dims the left
        Special button below its TURN_HAND glow threshold, while displaying a bright bottom-right
        banner containing an orange Special-tile icon + white instruction text across
        x=[1350..1880], y=[968..1008] (1080p).
        """
        fh, fw = frame_bgr.shape[:2]
        sx = fw / 1920.0
        sy = fh / 1080.0
        x0 = max(0, min(fw - 1, int(round(1350 * sx))))
        x1 = max(x0 + 1, min(fw, int(round(1880 * sx))))
        y0 = max(0, min(fh - 1, int(round(968 * sy))))
        y1 = max(y0 + 1, min(fh, int(round(1008 * sy))))
        strip = frame_bgr[y0:y1, x0:x1]
        if strip.size == 0:
            return False
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        orange_mask = (
            (hsv[:, :, 0] >= 8)
            & (hsv[:, :, 0] <= 26)
            & (hsv[:, :, 1] >= 160)
            & (hsv[:, :, 2] >= 160)
        )
        white_mask = (hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 190)
        min_orange_px = max(50, int(round(200.0 * sx * sy)))
        return (int(np.count_nonzero(orange_mask)) >= min_orange_px) and (
            float(np.mean(white_mask)) >= 0.08
        )

    def detect_turn_board_reject_banner(self, frame_bgr: np.ndarray) -> bool:
        """Detect the bottom-right red placement-rejection banner during TURN_BOARD.

        When pressing A on an illegal board position (e.g. overlapping a Special tile or
        wall), Splatoon 3 displays a red warning banner ('无法放置于 ...') across
        x=[1350..1880], y=[968..1008] (1080p) containing bright red background and white text.
        """
        fh, fw = frame_bgr.shape[:2]
        sx = fw / 1920.0
        sy = fh / 1080.0
        x0 = max(0, min(fw - 1, int(round(1350 * sx))))
        x1 = max(x0 + 1, min(fw, int(round(1880 * sx))))
        y0 = max(0, min(fh - 1, int(round(968 * sy))))
        y1 = max(y0 + 1, min(fh, int(round(1008 * sy))))
        strip = frame_bgr[y0:y1, x0:x1]
        if strip.size == 0:
            return False
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        red_mask = (
            ((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 165))
            & (hsv[:, :, 1] >= 80)
            & (hsv[:, :, 2] >= 100)
        )
        white_mask = (hsv[:, :, 1] < 50) & (hsv[:, :, 2] > 180)
        return (float(np.mean(red_mask)) >= 0.35) and (float(np.mean(white_mask)) >= 0.03)

    def update(
        self,
        frame_bgr: np.ndarray,
        phase: GamePhase,
        turn_left: int,
    ) -> HandDetectionResult:
        """Update hand latch, cursor slot, my_sp, and special_active for the current frame."""
        # Reset latch on match boundaries or turn change
        if phase in (GamePhase.MULLIGAN, GamePhase.RESULT_SKIP):
            self.reset_latch()
        elif turn_left > 0 and self._last_turn_left > 0 and turn_left != self._last_turn_left:
            self.reset_latch()

        if turn_left > 0:
            self._last_turn_left = turn_left

        cursor_slot = self.detect_cursor_slot(frame_bgr)
        my_sp = self.detect_my_sp(frame_bgr)
        special_active = self.detect_special_active(frame_bgr)
        if phase == GamePhase.TURN_BOARD and special_active == 0:
            if self.detect_turn_board_special_banner(frame_bgr):
                special_active = 1

        if phase == GamePhase.TURN_HAND:
            if not self._is_latched:
                # Single-state latch: wait for N stable frames in TURN_HAND (ideally cursor at Slot 0)
                if cursor_slot in (0, CURSOR_UNKNOWN):
                    self._stable_hand_frames += 1
                    if self._stable_hand_frames >= max(1, self.hand_cfg.latch_stable_frames):
                        self._latched_hand = self.sample_all_hand_cards(frame_bgr)
                        self._is_latched = True
                else:
                    # Cursor already moved before latch; still sample immediately as fallback
                    self._latched_hand = self.sample_all_hand_cards(frame_bgr)
                    self._is_latched = True
        elif phase == GamePhase.MULLIGAN:
            # During Mulligan, sample live so AI can decide whether to redraw
            self._latched_hand = self.sample_all_hand_cards(frame_bgr)
            self._is_latched = False

        return HandDetectionResult(
            hand=self._latched_hand,
            cursor_slot=cursor_slot,
            my_sp=my_sp,
            special_active=special_active,
            latched=self._is_latched,
        )
