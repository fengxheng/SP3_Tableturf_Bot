"""Template-matching + IoU preview anchor tracker (V2-02 §5).

Replaces V1's slow 4-loop recall matcher with vectorized cv2.matchTemplate (TM_CCORR)
and exact IoU >= 0.75 filtering. Returns (PREVIEW_NONE, PREVIEW_NONE) = (-128, -128)
when no preview is detected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from protocol import (
    BOARD_MAX_SIZE,
    CARD_GRID_SIZE,
    PREVIEW_NONE,
    BoardCell,
    CardCell,
    HandCardInfo,
)
from vision.color_utils import lab_distance
from vision.config import BoardConfig

# Padding of 7 on each side of the 27x27 diff_map allows anchor (r0, c0) in [-7, 26]
_PAD = CARD_GRID_SIZE - 1  # 7
_PADDED_SIZE = BOARD_MAX_SIZE + 2 * _PAD  # 41


@dataclass
class PreviewTrackResult:
    preview_row: int = PREVIEW_NONE
    preview_col: int = PREVIEW_NONE
    matched_slot: int = -1
    matched_rotation: int = 0
    best_iou: float = 0.0
    diff_count: int = 0
    diff_map: Optional[np.ndarray] = None


def build_diff_map(
    current_board_lab: np.ndarray,
    clean_board_lab: np.ndarray,
    wall_mask: np.ndarray,
    clean_board_cells: Optional[np.ndarray] = None,
    persistent_special: Optional[np.ndarray] = None,
    diff_threshold: float = 22.0,
    special_diff_threshold: float = 42.0,
) -> np.ndarray:
    """Compute binary (27, 27) uint8 diff_map between current board Lab and clean board Lab.

    Applies a higher threshold on known special cells to suppress pulsing glow noise.
    """
    dists = lab_distance(current_board_lab, clean_board_lab)
    thresholds = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), diff_threshold, dtype=np.float32)

    special_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    if clean_board_cells is not None:
        special_mask |= (clean_board_cells == int(BoardCell.MY_SPECIAL)) | (
            clean_board_cells == int(BoardCell.ENEMY_SPECIAL)
        )
    if persistent_special is not None:
        special_mask |= persistent_special != 0

    thresholds[special_mask] = special_diff_threshold
    diff_map = (dists >= thresholds) & (~wall_mask)
    return diff_map.astype(np.uint8)


class PreviewTracker:
    """Tracks the active card preview anchor (r0, c0) in [-7, 26] using matchTemplate + IoU."""

    def __init__(self, board_cfg: BoardConfig, wall_mask: np.ndarray) -> None:
        self.cfg = board_cfg
        self.wall_mask = wall_mask

    def track_from_diff_map(
        self,
        diff_map: np.ndarray,
        hand: List[HandCardInfo],
        target_slot: Optional[int] = None,
        target_rotation: Optional[int] = None,
    ) -> PreviewTrackResult:
        """Find the best (r0, c0) anchor from a binary (27, 27) diff_map via matchTemplate + IoU."""
        diff_u8 = (diff_map != 0).astype(np.uint8)
        n_diff = int(diff_u8.sum())
        if n_diff == 0:
            return PreviewTrackResult(
                preview_row=PREVIEW_NONE,
                preview_col=PREVIEW_NONE,
                diff_count=0,
                diff_map=diff_u8,
            )

        # Pad diff_map to 41x41 so matchTemplate output index (iy, ix) corresponds to
        # anchor r0 = iy - 7, c0 = ix - 7, covering [-7, 26] x [-7, 26] (34x34 candidates).
        padded = np.zeros((_PADDED_SIZE, _PADDED_SIZE), dtype=np.float32)
        padded[_PAD : _PAD + BOARD_MAX_SIZE, _PAD : _PAD + BOARD_MAX_SIZE] = diff_u8

        slots_to_check = [target_slot] if target_slot is not None else range(len(hand))
        rots_to_check = [target_rotation] if target_rotation is not None else range(4)

        best_iou = 0.0
        best_r0 = PREVIEW_NONE
        best_c0 = PREVIEW_NONE
        best_slot = -1
        best_rot = 0

        for slot_idx in slots_to_check:
            if slot_idx < 0 or slot_idx >= len(hand):
                continue
            card = hand[slot_idx]
            if not card.valid:
                continue

            base_mask = (card.grid != int(CardCell.EMPTY)).astype(np.uint8)
            card_cells = int(base_mask.sum())
            if card_cells == 0:
                continue

            for rot in rots_to_check:
                rot_mask = np.rot90(base_mask, k=-rot)  # clockwise 90*rot deg
                nz_r, nz_c = np.nonzero(rot_mask)
                min_r, max_r = int(nz_r.min()), int(nz_r.max())
                min_c, max_c = int(nz_c.min()), int(nz_c.max())

                # Valid anchor range so all non-empty card cells stay inside [0, 26]
                r0_min = -min_r
                r0_max = BOARD_MAX_SIZE - 1 - max_r
                c0_min = -min_c
                c0_max = BOARD_MAX_SIZE - 1 - max_c

                # Convert valid anchor range to indices in matchTemplate output (0..33)
                iy_min = r0_min + _PAD
                iy_max = r0_max + _PAD
                ix_min = c0_min + _PAD
                ix_max = c0_max + _PAD

                tmpl = rot_mask.astype(np.float32)
                # TM_CCORR computes exact intersection count I(r0, c0) at every shift
                corr = cv2.matchTemplate(padded, tmpl, cv2.TM_CCORR)
                valid_corr = corr[iy_min : iy_max + 1, ix_min : ix_max + 1]

                if valid_corr.size == 0:
                    continue

                flat_idx = int(np.argmax(valid_corr))
                local_iy, local_ix = divmod(flat_idx, valid_corr.shape[1])
                inter = float(valid_corr[local_iy, local_ix])
                if inter <= 0.0:
                    continue

                union = float(card_cells + n_diff) - inter
                iou = inter / union if union > 0.0 else 0.0

                if iou > best_iou:
                    best_iou = iou
                    best_r0 = (iy_min + local_iy) - _PAD
                    best_c0 = (ix_min + local_ix) - _PAD
                    best_slot = slot_idx
                    best_rot = rot

        if best_iou >= self.cfg.preview_iou_threshold:
            return PreviewTrackResult(
                preview_row=int(best_r0),
                preview_col=int(best_c0),
                matched_slot=best_slot,
                matched_rotation=best_rot,
                best_iou=best_iou,
                diff_count=n_diff,
                diff_map=diff_u8,
            )

        return PreviewTrackResult(
            preview_row=PREVIEW_NONE,
            preview_col=PREVIEW_NONE,
            matched_slot=best_slot,
            matched_rotation=best_rot,
            best_iou=best_iou,
            diff_count=n_diff,
            diff_map=diff_u8,
        )

    def track(
        self,
        current_board_lab: np.ndarray,
        clean_board_lab: Optional[np.ndarray],
        hand: List[HandCardInfo],
        clean_board_cells: Optional[np.ndarray] = None,
        persistent_special: Optional[np.ndarray] = None,
        target_slot: Optional[int] = None,
        target_rotation: Optional[int] = None,
    ) -> PreviewTrackResult:
        """Compute diff_map from Lab boards and locate the preview anchor."""
        if clean_board_lab is None:
            return PreviewTrackResult(preview_row=PREVIEW_NONE, preview_col=PREVIEW_NONE)

        diff_map = build_diff_map(
            current_board_lab=current_board_lab,
            clean_board_lab=clean_board_lab,
            wall_mask=self.wall_mask,
            clean_board_cells=clean_board_cells,
            persistent_special=persistent_special,
            diff_threshold=self.cfg.diff_threshold,
            special_diff_threshold=self.cfg.special_diff_threshold,
        )
        return self.track_from_diff_map(
            diff_map=diff_map,
            hand=hand,
            target_slot=target_slot,
            target_rotation=target_rotation,
        )
