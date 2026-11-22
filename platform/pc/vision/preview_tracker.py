"""Template-matching + IoU preview anchor tracker (V2-02 §5).

Replaces V1's slow 4-loop recall matcher with vectorized cv2.matchTemplate (TM_CCORR)
and exact visible-masked IoU >= 0.75 filtering. Handles cards overhanging onto wall_mask
cells (both outer borders and concave cutouts) as well as partial off-grid overhangs.
Returns (PREVIEW_NONE, PREVIEW_NONE) = (-128, -128) when no preview is detected.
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

# Safe 1080p central arena bounds that never overlap dynamic TURN_HAND <-> TURN_BOARD UI:
# - Left hand cards: x < 530
# - Right selected-card artwork: x > 1555
# - Bottom button hints: y > 1015
# - Bottom-right Special Attack instruction banner ("在与 [SP] 相连的位置发动!"): x >= 1335, y >= 945
_SAFE_UI_X_MIN = 530.0
_SAFE_UI_X_MAX = 1555.0
_SAFE_UI_Y_MIN = 40.0
_SAFE_UI_Y_MAX = 1015.0
_SP_BANNER_X_MIN = 1335.0
_SP_BANNER_Y_MIN = 945.0
# Minimum Lab diff threshold on known special tiles in live tracking: burning blue/yellow
# special flames routinely pulse by 59..70 Lab between consecutive frames (snap_20261122_212930).
_MIN_LIVE_SPECIAL_DIFF_THRESHOLD = 78.0


@dataclass
class PreviewTrackResult:
    preview_row: int = PREVIEW_NONE
    preview_col: int = PREVIEW_NONE
    matched_slot: int = -1
    matched_rotation: int = 0
    best_iou: float = 0.0
    diff_count: int = 0
    diff_map: Optional[np.ndarray] = None


def build_track_mask(board_cfg: BoardConfig, wall_mask: np.ndarray, halo_radius: int = 4) -> np.ndarray:
    """Build (27, 27) bool mask of cells valid for preview diff tracking.

    Includes all playable cells (~wall_mask) PLUS wall_mask cells within halo_radius of
    playable territory that fall inside the UI-free central arena so cards overhanging onto
    the purple wall background (outer border or concave cutouts) remain 100% trackable.
    """
    playable = ~wall_mask
    if not np.any(playable):
        return playable.copy()

    k = 2 * halo_radius + 1
    kernel = np.ones((k, k), dtype=np.uint8)
    halo = cv2.dilate(playable.astype(np.uint8), kernel) != 0

    ox, oy = board_cfg.origin_xy
    sx, sy = board_cfg.cell_step_xy
    if sx >= 15.0 and sy >= 15.0:
        rows = np.arange(BOARD_MAX_SIZE, dtype=np.float32)
        cols = np.arange(BOARD_MAX_SIZE, dtype=np.float32)
        cc, rr = np.meshgrid(cols, rows, indexing="xy")
        gx = ox + cc * sx
        gy = oy + rr * sy
        ui_safe = (
            (gx >= _SAFE_UI_X_MIN)
            & (gx <= _SAFE_UI_X_MAX)
            & (gy >= _SAFE_UI_Y_MIN)
            & (gy <= _SAFE_UI_Y_MAX)
            & (~((gx >= _SP_BANNER_X_MIN) & (gy >= _SP_BANNER_Y_MIN)))
        )
        return playable | (halo & ui_safe)

    return playable | halo


def build_diff_map(
    current_board_lab: np.ndarray,
    clean_board_lab: np.ndarray,
    wall_mask: np.ndarray,
    clean_board_cells: Optional[np.ndarray] = None,
    persistent_special: Optional[np.ndarray] = None,
    diff_threshold: float = 22.0,
    special_diff_threshold: float = 42.0,
    track_mask: Optional[np.ndarray] = None,
    wall_diff_threshold: float = 28.0,
) -> np.ndarray:
    """Compute binary (27, 27) uint8 diff_map between current board Lab and clean board Lab.

    Applies a higher threshold on known special cells to suppress pulsing glow noise,
    and optionally tracks overhanging preview tiles on UI-safe wall halo cells via track_mask.
    """
    dists = lab_distance(current_board_lab, clean_board_lab)
    thresholds = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), diff_threshold, dtype=np.float32)

    if track_mask is not None:
        wall_halo = track_mask & wall_mask
        thresholds[wall_halo] = max(diff_threshold, wall_diff_threshold)

    special_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    if clean_board_cells is not None:
        special_mask |= (clean_board_cells == int(BoardCell.MY_SPECIAL)) | (
            clean_board_cells == int(BoardCell.ENEMY_SPECIAL)
        )
    if persistent_special is not None:
        special_mask |= persistent_special != 0

    # Rising flames from lit special tiles also illuminate the cell directly above (r - 1, c)
    # by 59..70 Lab between consecutive frames (snap_20261122_212930).
    above_special = np.zeros_like(special_mask)
    above_special[:-1, :] = special_mask[1:, :]
    thresholds[special_mask | above_special] = special_diff_threshold
    active_mask = track_mask if track_mask is not None else (~wall_mask)
    diff_map = (dists >= thresholds) & active_mask
    return diff_map.astype(np.uint8)


class PreviewTracker:
    """Tracks the active card preview anchor (r0, c0) in [-7, 26] using matchTemplate + IoU."""

    def __init__(self, board_cfg: BoardConfig, wall_mask: np.ndarray) -> None:
        self.cfg = board_cfg
        self.wall_mask = wall_mask
        self.track_mask = build_track_mask(board_cfg, wall_mask)

    def _match_single_diff_map(
        self,
        diff_u8: np.ndarray,
        vis_mask: np.ndarray,
        hand: List[HandCardInfo],
        target_slot: Optional[int],
        target_rotation: Optional[int],
    ) -> Tuple[float, float, int, int, int, int, float]:
        """Run vectorized visible-masked matchTemplate + IoU on one binary diff_map.

        Returns:
            (best_rank, best_iou, best_r0, best_c0, best_slot, best_rot, best_inter)
        """
        n_diff = int(diff_u8.sum())
        if n_diff == 0:
            return (-1.0, 0.0, PREVIEW_NONE, PREVIEW_NONE, -1, 0, 0.0)

        padded = np.zeros((_PADDED_SIZE, _PADDED_SIZE), dtype=np.float32)
        padded[_PAD : _PAD + BOARD_MAX_SIZE, _PAD : _PAD + BOARD_MAX_SIZE] = diff_u8

        padded_vis = np.zeros((_PADDED_SIZE, _PADDED_SIZE), dtype=np.float32)
        padded_vis[_PAD : _PAD + BOARD_MAX_SIZE, _PAD : _PAD + BOARD_MAX_SIZE] = vis_mask.astype(
            np.float32
        )

        slots_to_check = [target_slot] if target_slot is not None else range(len(hand))
        rots_to_check = [target_rotation] if target_rotation is not None else range(4)

        best_rank = -1.0
        best_iou = 0.0
        best_r0 = PREVIEW_NONE
        best_c0 = PREVIEW_NONE
        best_slot = -1
        best_rot = 0
        best_inter = 0.0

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

            # Require at least 45% of the card to be visible inside vis_mask (prevents tiny
            # edge noise from falsely matching a large card pushed mostly off-board).
            min_vis = max(1.0, float(int(np.ceil(0.45 * card_cells))))

            for rot in rots_to_check:
                rot_mask = np.rot90(base_mask, k=-rot)  # clockwise 90*rot deg
                nz_r, nz_c = np.nonzero(rot_mask)
                min_r, max_r = int(nz_r.min()), int(nz_r.max())
                min_c, max_c = int(nz_c.min()), int(nz_c.max())

                # Allow partial off-grid overhang as long as anchor stays in [-7, 26]
                # and at least part of the card overlaps [0, 26] x [0, 26].
                r0_min = max(-_PAD, -max_r)
                r0_max = min(BOARD_MAX_SIZE - 1, BOARD_MAX_SIZE - 1 - min_r)
                c0_min = max(-_PAD, -max_c)
                c0_max = min(BOARD_MAX_SIZE - 1, BOARD_MAX_SIZE - 1 - min_c)

                iy_min = r0_min + _PAD
                iy_max = r0_max + _PAD
                ix_min = c0_min + _PAD
                ix_max = c0_max + _PAD

                tmpl = rot_mask.astype(np.float32)
                corr = cv2.matchTemplate(padded, tmpl, cv2.TM_CCORR)
                vis_corr = cv2.matchTemplate(padded_vis, tmpl, cv2.TM_CCORR)

                valid_corr = corr[iy_min : iy_max + 1, ix_min : ix_max + 1]
                valid_vis = vis_corr[iy_min : iy_max + 1, ix_min : ix_max + 1]
                if valid_corr.size == 0:
                    continue

                union_grid = valid_vis + float(n_diff) - valid_corr
                ok_mask = (valid_corr > 0.0) & (valid_vis >= min_vis) & (union_grid > 0.0)
                if not np.any(ok_mask):
                    continue

                iou_grid = np.where(ok_mask, valid_corr / np.maximum(union_grid, 1.0), 0.0)
                # Slightly prefer full unclipped footprints when IoU ties
                rank_grid = np.where(
                    ok_mask,
                    iou_grid - 1e-4 * np.maximum(0.0, float(card_cells) - valid_vis),
                    -1.0,
                )

                flat_idx = int(np.argmax(rank_grid))
                local_iy, local_ix = divmod(flat_idx, rank_grid.shape[1])
                rank_val = float(rank_grid[local_iy, local_ix])
                iou_val = float(iou_grid[local_iy, local_ix])
                inter_val = float(valid_corr[local_iy, local_ix])

                if rank_val > best_rank or (rank_val == best_rank and inter_val > best_inter):
                    best_rank = rank_val
                    best_iou = iou_val
                    best_r0 = (iy_min + local_iy) - _PAD
                    best_c0 = (ix_min + local_ix) - _PAD
                    best_slot = slot_idx
                    best_rot = rot
                    best_inter = inter_val

        return (best_rank, best_iou, best_r0, best_c0, best_slot, best_rot, best_inter)

    def track_from_diff_map(
        self,
        diff_map: np.ndarray,
        hand: List[HandCardInfo],
        target_slot: Optional[int] = None,
        target_rotation: Optional[int] = None,
        visible_mask: Optional[np.ndarray] = None,
    ) -> PreviewTrackResult:
        """Find the best (r0, c0) anchor from a binary (27, 27) diff_map via matchTemplate + IoU.

        Uses visible-masked IoU against visible_mask so cards overhanging past wall_mask,
        UI margins, or the 27x27 grid boundary still resolve to their exact (r0, c0) anchor.
        If distant flame/UI flickers lower global IoU below threshold, automatically isolates
        spatially coherent clusters (3x3-dilated 8-connected components) so unrelated noise
        elsewhere on the board can never blind preview tracking.
        """
        diff_u8 = (diff_map != 0).astype(np.uint8)
        n_diff = int(diff_u8.sum())
        if n_diff == 0:
            return PreviewTrackResult(
                preview_row=PREVIEW_NONE,
                preview_col=PREVIEW_NONE,
                diff_count=0,
                diff_map=diff_u8,
            )

        if visible_mask is None:
            if np.any((diff_u8 != 0) & self.wall_mask):
                vis_mask = self.track_mask | (diff_u8 != 0)
            else:
                vis_mask = ~self.wall_mask
        else:
            vis_mask = visible_mask.astype(bool)

        # Fast path: global visible-masked IoU over the entire diff_map
        best_rank, best_iou, best_r0, best_c0, best_slot, best_rot, best_inter = (
            self._match_single_diff_map(diff_u8, vis_mask, hand, target_slot, target_rotation)
        )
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

        # Fallback: isolate spatially coherent clusters so distant burning-special flickers
        # or edge UI changes never corrupt IoU of a clean card preview elsewhere on the board.
        # Try exact 8-connected components first (avoids bridging 2-row gaps to nearby flame
        # spillover), then 3x3-dilated components for sparse cards with 1-cell internal gaps.
        for use_dilate in (False, True):
            comp_src = (
                cv2.dilate(diff_u8, np.ones((3, 3), dtype=np.uint8)) if use_dilate else diff_u8
            )
            n_labels, labels = cv2.connectedComponents(comp_src, connectivity=8)
            if n_labels <= 2:  # need >= 2 separate foreground clusters (label 0 is background)
                continue
            c_best_rank = -1.0
            c_best_iou = 0.0
            c_best_r0 = PREVIEW_NONE
            c_best_c0 = PREVIEW_NONE
            c_best_slot = -1
            c_best_rot = 0
            c_best_inter = 0.0

            for lbl in range(1, n_labels):
                cluster = ((labels == lbl) & (diff_u8 != 0)).astype(np.uint8)
                if not np.any(cluster):
                    continue
                rk, iou, r0, c0, sl, rt, inter = self._match_single_diff_map(
                    cluster, vis_mask, hand, target_slot, target_rotation
                )
                if iou >= self.cfg.preview_iou_threshold:
                    if (rk > c_best_rank) or (abs(rk - c_best_rank) < 1e-6 and inter > c_best_inter):
                        c_best_rank = rk
                        c_best_iou = iou
                        c_best_r0 = r0
                        c_best_c0 = c0
                        c_best_slot = sl
                        c_best_rot = rt
                        c_best_inter = inter

            if c_best_iou >= self.cfg.preview_iou_threshold:
                return PreviewTrackResult(
                    preview_row=int(c_best_r0),
                    preview_col=int(c_best_c0),
                    matched_slot=c_best_slot,
                    matched_rotation=c_best_rot,
                    best_iou=c_best_iou,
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
        """Compute diff_map from Lab boards (including UI-safe wall halo) and locate anchor."""
        if clean_board_lab is None:
            return PreviewTrackResult(preview_row=PREVIEW_NONE, preview_col=PREVIEW_NONE)

        diff_map = build_diff_map(
            current_board_lab=current_board_lab,
            clean_board_lab=clean_board_lab,
            wall_mask=self.wall_mask,
            clean_board_cells=clean_board_cells,
            persistent_special=persistent_special,
            diff_threshold=self.cfg.diff_threshold,
            special_diff_threshold=max(
                self.cfg.special_diff_threshold, _MIN_LIVE_SPECIAL_DIFF_THRESHOLD
            ),
            track_mask=self.track_mask,
        )
        return self.track_from_diff_map(
            diff_map=diff_map,
            hand=hand,
            target_slot=target_slot,
            target_rotation=target_rotation,
            visible_mask=self.track_mask,
        )
