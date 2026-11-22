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
# - Left hand cards, turn counter, score splash ("↳ 73 / ↳ 96" legal-placement delta at x <= 773),
#   and L deck icon: x < 785 (preserves col-1 wall overhang on 17-col maps at x >= 793!)
# - Right selected-card artwork: x > 1555
# - Top edge strip: y < 40
# - Bottom button hints: y > 1015
# - Bottom-right Special Attack instruction banner ("在与 [SP] 相连的位置发动!"): x >= 1335, y >= 945
_SAFE_UI_X_MIN = 785.0
_SAFE_UI_X_MAX = 1555.0
_SAFE_UI_Y_MIN = 40.0
_SAFE_UI_Y_MAX = 1015.0
_SP_BANNER_X_MIN = 1335.0
_SP_BANNER_Y_MIN = 945.0
# Minimum Lab diff threshold on known special tiles in live tracking: burning blue/yellow
# special flames routinely pulse by 59..70 Lab between consecutive frames (snap_20261122_212930).
_MIN_LIVE_SPECIAL_DIFF_THRESHOLD = 78.0
# Texture std-dev delta threshold (Euclidean BGR std norm over 13x13 patch) to catch
# same-color Special Attack previews whose spatial mean Lab cancels out (e.g. orange-dotted
# SP preview over dimmed yellow MY_NORMAL at snap_20261122_220925: clean max <= 6.8 vs 34.04).
_DEFAULT_TEXTURE_STD_THRESHOLD = 14.0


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


def _build_flame_suppressed_mask(
    clean_board_cells: Optional[np.ndarray] = None,
    persistent_special: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return (27, 27) bool mask covering known special tiles and the cells directly above them."""
    special_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    if clean_board_cells is not None:
        special_mask |= (clean_board_cells == int(BoardCell.MY_SPECIAL)) | (
            clean_board_cells == int(BoardCell.ENEMY_SPECIAL)
        )
    if persistent_special is not None:
        special_mask |= persistent_special != 0

    # Rising flames from lit special tiles also illuminate the cell directly above (r - 1, c)
    # by 59..70 Lab and 55..145 BGR std between consecutive frames (snap_20261122_212930 / 220925).
    above_special = np.zeros_like(special_mask)
    above_special[:-1, :] = special_mask[1:, :]
    return special_mask | above_special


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
    current_board_std: Optional[np.ndarray] = None,
    clean_board_std: Optional[np.ndarray] = None,
    texture_std_threshold: float = _DEFAULT_TEXTURE_STD_THRESHOLD,
) -> np.ndarray:
    """Compute binary (27, 27) uint8 diff_map between current board and clean board reference.

    Combines:
      1. Mean CIE Lab distance (with higher thresholds on wall halo and flame-suppressed cells),
      2. Optional patch BGR texture std-dev delta on playable non-flame cells so high-texture
         dotted/striped previews (e.g., orange-dotted Special preview on dimmed yellow MY_NORMAL)
         are detected reliably even when their spatial mean color cancels out.
    """
    dists = lab_distance(current_board_lab, clean_board_lab)
    thresholds = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), diff_threshold, dtype=np.float32)

    if track_mask is not None:
        wall_halo = track_mask & wall_mask
        thresholds[wall_halo] = max(diff_threshold, wall_diff_threshold)

    flame_suppressed = _build_flame_suppressed_mask(clean_board_cells, persistent_special)
    thresholds[flame_suppressed] = special_diff_threshold
    active_mask = track_mask if track_mask is not None else (~wall_mask)
    diff_map = (dists >= thresholds) & active_mask

    if current_board_std is not None and clean_board_std is not None:
        tex_eligible = (~wall_mask) & (~flame_suppressed) & active_mask
        delta_std = current_board_std - clean_board_std
        diff_map |= (delta_std >= texture_std_threshold) & tex_eligible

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
        min_vis_ratio: float = 0.45,
        min_inter_cells: int = 1,
        require_unique_footprint: bool = False,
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
        top_footprints: set[frozenset[Tuple[int, int]]] = set()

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

            # Require at least min_vis_ratio of the card to be visible inside vis_mask (prevents
            # tiny edge noise from falsely matching a large card pushed mostly off-board).
            min_vis = max(float(min_inter_cells), float(int(np.ceil(min_vis_ratio * card_cells))))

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
                ok_mask = (
                    (valid_corr >= float(min_inter_cells) - 1e-4)
                    & (valid_vis >= min_vis - 1e-4)
                    & (union_grid > 0.0)
                )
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

                better = (rank_val > best_rank + 1e-5) or (
                    abs(rank_val - best_rank) <= 1e-5 and inter_val > best_inter + 1e-5
                )
                tied = (
                    require_unique_footprint
                    and best_rank >= 0.0
                    and abs(rank_val - best_rank) <= 1e-5
                    and abs(inter_val - best_inter) <= 1e-5
                )
                if better:
                    best_rank = rank_val
                    best_iou = iou_val
                    best_r0 = (iy_min + local_iy) - _PAD
                    best_c0 = (ix_min + local_ix) - _PAD
                    best_slot = slot_idx
                    best_rot = rot
                    best_inter = inter_val
                    if require_unique_footprint:
                        top_footprints.clear()
                        ty, tx = np.nonzero(
                            (rank_grid >= best_rank - 1e-5) & (valid_corr >= best_inter - 1e-5)
                        )
                        for r_off, c_off in zip(ty, tx):
                            cand_r0 = (iy_min + int(r_off)) - _PAD
                            cand_c0 = (ix_min + int(c_off)) - _PAD
                            top_footprints.add(
                                frozenset(
                                    (cand_r0 + int(dr), cand_c0 + int(dc))
                                    for dr, dc in zip(nz_r, nz_c)
                                )
                            )
                elif tied:
                    ty, tx = np.nonzero(
                        (rank_grid >= best_rank - 1e-5) & (valid_corr >= best_inter - 1e-5)
                    )
                    for r_off, c_off in zip(ty, tx):
                        cand_r0 = (iy_min + int(r_off)) - _PAD
                        cand_c0 = (ix_min + int(c_off)) - _PAD
                        top_footprints.add(
                            frozenset(
                                (cand_r0 + int(dr), cand_c0 + int(dc))
                                for dr, dc in zip(nz_r, nz_c)
                            )
                        )

        if require_unique_footprint and len(top_footprints) > 1:
            return (-1.0, 0.0, PREVIEW_NONE, PREVIEW_NONE, -1, 0, 0.0)

        return (best_rank, best_iou, best_r0, best_c0, best_slot, best_rot, best_inter)

    def track_from_diff_map(
        self,
        diff_map: np.ndarray,
        hand: List[HandCardInfo],
        target_slot: Optional[int] = None,
        target_rotation: Optional[int] = None,
        visible_mask: Optional[np.ndarray] = None,
        min_vis_ratio: float = 0.45,
        min_inter_cells: int = 1,
        require_unique_footprint: bool = False,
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
            self._match_single_diff_map(
                diff_u8,
                vis_mask,
                hand,
                target_slot,
                target_rotation,
                min_vis_ratio=min_vis_ratio,
                min_inter_cells=min_inter_cells,
                require_unique_footprint=require_unique_footprint,
            )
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
                    cluster,
                    vis_mask,
                    hand,
                    target_slot,
                    target_rotation,
                    min_vis_ratio=min_vis_ratio,
                    min_inter_cells=min_inter_cells,
                    require_unique_footprint=require_unique_footprint,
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
        current_board_std: Optional[np.ndarray] = None,
        clean_board_std: Optional[np.ndarray] = None,
        texture_std_threshold: float = _DEFAULT_TEXTURE_STD_THRESHOLD,
    ) -> PreviewTrackResult:
        """Compute diff_map from Lab + texture std boards (including UI-safe wall halo) and locate anchor."""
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
            current_board_std=current_board_std,
            clean_board_std=clean_board_std,
            texture_std_threshold=texture_std_threshold,
        )
        res = self.track_from_diff_map(
            diff_map=diff_map,
            hand=hand,
            target_slot=target_slot,
            target_rotation=target_rotation,
            visible_mask=self.track_mask,
        )
        if res.preview_row != PREVIEW_NONE:
            return res

        # Selected-card flame-occlusion fallback: when the selected card is known and part of
        # its fixed footprint sits on a burning-special suppressed tile (special_mask | above_special),
        # treat unlit flame-suppressed cells as occluded and resolve uniquely if >= 60% of the
        # selected card (>= 2 cells for multi-cell cards) matches cleanly elsewhere.
        if (
            target_slot is not None
            and 0 <= target_slot < len(hand)
            and hand[target_slot].valid
            and (clean_board_cells is not None or persistent_special is not None)
        ):
            flame_suppressed = _build_flame_suppressed_mask(
                clean_board_cells, persistent_special
            ) & (~self.wall_mask)
            flame_occluded = flame_suppressed & (diff_map == 0)
            if np.any(flame_occluded):
                card_cells = int(np.count_nonzero(hand[target_slot].grid != int(CardCell.EMPTY)))
                min_inter = 2 if card_cells >= 2 else 1
                res_occ = self.track_from_diff_map(
                    diff_map=diff_map,
                    hand=hand,
                    target_slot=target_slot,
                    target_rotation=target_rotation,
                    visible_mask=self.track_mask & (~flame_occluded),
                    min_vis_ratio=0.60,
                    min_inter_cells=min_inter,
                    require_unique_footprint=True,
                )
                if res_occ.preview_row != PREVIEW_NONE:
                    return res_occ

        return res
