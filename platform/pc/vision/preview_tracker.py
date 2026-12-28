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
# 45-degree anti-diagonal ('/') BGR stripe anisotropy threshold (d_perp - 1.6 * d_along):
# max across 228 real non-preview TURN_HAND frames (~35k cells, including all burning flame
# phases) is +9.7, whereas real striped preview cells (even over lit MY/ENEMY specials, e.g.
# snap_20261227_175239 on dense Box Seats) score +53..+294.
_DEFAULT_STRIPE_THRESHOLD = 30.0


@dataclass
class PreviewTrackResult:
    preview_row: int = PREVIEW_NONE
    preview_col: int = PREVIEW_NONE
    matched_slot: int = -1
    matched_rotation: int = 0
    best_iou: float = 0.0
    diff_count: int = 0
    diff_map: Optional[np.ndarray] = None
    matched_mask: Optional[np.ndarray] = None
    expected_cells: int = 0
    diff_anomalous: bool = False
    recovery_mode: str = ""


def max_healthy_diff_cells(card_cells: int) -> int:
    """Maximum plausible diff_map cell count for a known selected card with `card_cells` cells.

    Normal frames have diff_count ~= card_cells (plus at most a few stray flame/edge cells).
    Counts far above this threshold indicate a global reference/dimming mismatch (e.g. 68
    dimmed tiles lighting up for a 5-cell card in snap_20261122_222747).
    """
    return max(2 * int(card_cells) + 6, 18)


def _selected_card_cell_count(hand: List[HandCardInfo], target_slot: Optional[int]) -> int:
    if target_slot is None or target_slot < 0 or target_slot >= len(hand):
        return 0
    card = hand[target_slot]
    if not card.valid:
        return 0
    return int(np.count_nonzero(card.grid != int(CardCell.EMPTY)))


def _build_matched_footprint_mask(
    hand: List[HandCardInfo], slot_idx: int, rot: int, r0: int, c0: int
) -> Optional[np.ndarray]:
    """Return (27, 27) uint8 mask of in-bounds board cells occupied by the matched card."""
    if slot_idx < 0 or slot_idx >= len(hand) or not hand[slot_idx].valid:
        return None
    rot_mask = np.rot90(hand[slot_idx].grid != int(CardCell.EMPTY), k=-int(rot))
    nz_r, nz_c = np.nonzero(rot_mask)
    mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8)
    for dr, dc in zip(nz_r, nz_c):
        br = int(r0) + int(dr)
        bc = int(c0) + int(dc)
        if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE:
            mask[br, bc] = 1
    return mask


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


def _find_confirmed_unlit_specials(
    clean_board_cells: Optional[np.ndarray] = None,
    persistent_special: Optional[np.ndarray] = None,
    clean_board_lab: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return (27, 27) bool mask of special tiles proven UNLIT (cannot emit flames).

    In Splatoon 3 Tableturf, a special tile ONLY ignites flames when ALL 8 of its
    8-neighbors are non-EMPTY. To avoid altering synthetic unit tests that place dummy
    Lab values on sparse boards, a special tile is confirmed unlit only when BOTH:
      1. At least one of its 8-neighbors in `clean_board_cells` is `BoardCell.EMPTY`, AND
      2. Its `clean_board_lab` matches a real unlit special color (not burning L >= 242
         and not dummy synthetic background Lab).
    """
    out = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    if clean_board_cells is None or clean_board_lab is None:
        return out

    is_empty = (clean_board_cells == int(BoardCell.EMPTY)).astype(np.uint8)
    has_empty_nb = (
        cv2.dilate(
            is_empty,
            np.ones((3, 3), dtype=np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        != 0
    )
    if not np.any(has_empty_nb):
        return out

    l_ch = clean_board_lab[:, :, 0]
    a_ch = clean_board_lab[:, :, 1]
    b_ch = clean_board_lab[:, :, 2]

    is_my_sp = clean_board_cells == int(BoardCell.MY_SPECIAL)
    is_en_sp = clean_board_cells == int(BoardCell.ENEMY_SPECIAL)
    if persistent_special is not None:
        is_my_sp |= persistent_special == int(BoardCell.MY_SPECIAL)
        is_en_sp |= persistent_special == int(BoardCell.ENEMY_SPECIAL)

    # Real unlit MY_SPECIAL: deep orange L~192..197, a~141..145, b~205..206 (lit burning is L>=245)
    unlit_my = is_my_sp & has_empty_nb & (l_ch >= 170.0) & (l_ch <= 218.0) & (a_ch >= 128.0) & (b_ch >= 180.0)
    # Real unlit ENEMY_SPECIAL: cyan L~232..234, a~79..82 (lit burning is L>=249, a>=115)
    unlit_en = is_en_sp & has_empty_nb & (l_ch >= 215.0) & (l_ch <= 240.0) & (a_ch <= 95.0)
    return unlit_my | unlit_en


def _build_flame_suppressed_mask(
    clean_board_cells: Optional[np.ndarray] = None,
    persistent_special: Optional[np.ndarray] = None,
    clean_board_lab: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return (27, 27) bool mask covering potentially-lit special tiles and cells directly above them."""
    special_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    if clean_board_cells is not None:
        special_mask |= (clean_board_cells == int(BoardCell.MY_SPECIAL)) | (
            clean_board_cells == int(BoardCell.ENEMY_SPECIAL)
        )
    if persistent_special is not None:
        special_mask |= persistent_special != 0

    confirmed_unlit = _find_confirmed_unlit_specials(
        clean_board_cells, persistent_special, clean_board_lab
    )
    potentially_lit = special_mask & (~confirmed_unlit)

    # Rising flames from lit special tiles illuminate the cell directly above (r - 1, c)
    # by 59..70 Lab and 55..145 BGR std between consecutive frames (snap_20261122_212930 / 220925).
    # Unlit special tiles (having an EMPTY 8-neighbor) emit NO flame into (r - 1, c) (snap_20261123_131735).
    above_special = np.zeros_like(potentially_lit)
    above_special[:-1, :] = potentially_lit[1:, :]
    return potentially_lit | above_special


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
    current_board_stripe: Optional[np.ndarray] = None,
    stripe_threshold: float = _DEFAULT_STRIPE_THRESHOLD,
) -> np.ndarray:
    """Compute binary (27, 27) uint8 diff_map between current board and clean board reference.

    Combines:
      1. Mean CIE Lab distance (with higher thresholds on wall halo and flame-suppressed cells),
      2. Optional patch BGR texture std-dev delta on playable non-flame cells (including unlit
         special tiles at a slightly higher delta_std >= 22.0 threshold so dotted previews over
         same-color unlit MY_SPECIAL are detected cleanly, e.g. snap_20261123_131655),
      3. Optional 45-degree '/' BGR stripe anisotropy score on ALL active cells (immune to
         burning special flames so striped previews over dense SP boards like Box Seats /
         SmallSquare are detected directly without being suppressed).
    """
    dists = lab_distance(current_board_lab, clean_board_lab)
    thresholds = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), diff_threshold, dtype=np.float32)

    if track_mask is not None:
        wall_halo = track_mask & wall_mask
        thresholds[wall_halo] = max(diff_threshold, wall_diff_threshold)

    confirmed_unlit = _find_confirmed_unlit_specials(
        clean_board_cells, persistent_special, clean_board_lab
    )
    flame_suppressed = _build_flame_suppressed_mask(
        clean_board_cells, persistent_special, clean_board_lab=clean_board_lab
    )
    thresholds[confirmed_unlit] = min(special_diff_threshold, 42.0)
    thresholds[flame_suppressed] = special_diff_threshold
    active_mask = track_mask if track_mask is not None else (~wall_mask)
    diff_map = (dists >= thresholds) & active_mask

    if current_board_std is not None and clean_board_std is not None:
        delta_std = current_board_std - clean_board_std
        tex_regular = (~wall_mask) & (~flame_suppressed) & (~confirmed_unlit) & active_mask
        diff_map |= (delta_std >= texture_std_threshold) & tex_regular
        if np.any(confirmed_unlit):
            unlit_tex_thresh = max(texture_std_threshold, 22.0)
            diff_map |= (delta_std >= unlit_tex_thresh) & confirmed_unlit & (~wall_mask) & active_mask

    if current_board_stripe is not None:
        diff_map |= (current_board_stripe >= stripe_threshold) & active_mask

    return diff_map.astype(np.uint8)


def select_best_clean_reference(
    current_board_lab: np.ndarray,
    clean_board_lab: Optional[np.ndarray],
    clean_special_board_lab: Optional[np.ndarray],
    wall_mask: np.ndarray,
    clean_board_cells: Optional[np.ndarray] = None,
    persistent_special: Optional[np.ndarray] = None,
    diff_threshold: float = 22.0,
    clean_board_std: Optional[np.ndarray] = None,
    clean_special_board_std: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Choose between normal clean_board and dimmed clean_special_board without median bias.

    Unlike median over all playable cells (which fails whenever >50% of the board is EMPTY
    black tiles whose Lab is identical in normal and dimmed modes, e.g. Turn 8 Thunder Point
    snap_20261122_222747), scoring by (excess_diff_count, clipped_lab_sum) across non-flame
    playable cells deterministically picks the matching lighting reference on Turns 1..12.
    """
    if clean_special_board_lab is None:
        return clean_board_lab, clean_board_std
    if clean_board_lab is None:
        return clean_special_board_lab, clean_special_board_std

    flame_suppressed = _build_flame_suppressed_mask(clean_board_cells, persistent_special)
    eval_mask = (~wall_mask) & (~flame_suppressed)
    if not np.any(eval_mask):
        eval_mask = ~wall_mask

    def _ref_cost(cand_lab: np.ndarray) -> Tuple[int, float]:
        d = lab_distance(current_board_lab, cand_lab)[eval_mask]
        return (int(np.count_nonzero(d >= diff_threshold)), float(np.sum(np.minimum(d, 60.0))))

    if _ref_cost(clean_special_board_lab) < _ref_cost(clean_board_lab):
        return clean_special_board_lab, clean_special_board_std
    return clean_board_lab, clean_board_std


def adapt_dimmed_reference(
    current_board_lab: np.ndarray,
    clean_board_lab: np.ndarray,
    clean_board_cells: np.ndarray,
    wall_mask: np.ndarray,
    persistent_special: Optional[np.ndarray] = None,
    current_board_std: Optional[np.ndarray] = None,
    clean_board_std: Optional[np.ndarray] = None,
    texture_std_threshold: float = _DEFAULT_TEXTURE_STD_THRESHOLD,
    min_shift_l: float = 20.0,
    max_mad_l: float = 10.0,
) -> Optional[np.ndarray]:
    """Synthesize a brightness-adapted reference when normal tiles shifted uniformly (e.g. Special dim).

    In Splatoon 3 Tableturf, Special Attack dims only overwritable normal tiles (MY_NORMAL by ~-91L,
    ENEMY_NORMAL by ~-53L) while leaving EMPTY, WALL, and SPECIAL tiles unchanged. If the latched
    clean_special_board_lab was missing or captured mid-fade, this estimates each normal class's
    uniform Lab shift from low-texture non-flame tiles so preview cells remain sharply isolated.
    """
    flame_suppressed = _build_flame_suppressed_mask(clean_board_cells, persistent_special)
    play_nf = (~wall_mask) & (~flame_suppressed)

    low_tex = np.ones((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    if current_board_std is not None and clean_board_std is not None:
        delta_std = current_board_std - clean_board_std
        low_tex = (delta_std < texture_std_threshold) & (
            (clean_board_std >= 15.0) | (current_board_std < 25.0)
        )
    elif current_board_std is not None:
        low_tex = current_board_std < 25.0

    adapted = clean_board_lab.copy()
    shifted_classes: List[Tuple[int, float]] = []
    normal_classes = (int(BoardCell.MY_NORMAL), int(BoardCell.ENEMY_NORMAL))

    # Pass 1: detect classes with >= 3 low-texture non-flame cells shifting uniformly by >= min_shift_l
    class_deltas: dict[int, Tuple[np.ndarray, float, int, np.ndarray]] = {}
    for cls_val in normal_classes:
        cls_mask_all = (clean_board_cells == cls_val) & (~wall_mask)
        sample_mask = cls_mask_all & play_nf & low_tex
        n_samp = int(np.count_nonzero(sample_mask))
        if n_samp < 2:
            continue
        deltas = current_board_lab[sample_mask] - clean_board_lab[sample_mask]
        med_delta = np.median(deltas, axis=0).astype(np.float32)
        mad_l = float(np.median(np.abs(deltas[:, 0] - med_delta[0])))
        class_deltas[cls_val] = (med_delta, mad_l, n_samp, cls_mask_all)
        if n_samp >= 3 and abs(float(med_delta[0])) >= min_shift_l and mad_l <= max_mad_l:
            adapted[cls_mask_all] = np.clip(clean_board_lab[cls_mask_all] + med_delta, 0.0, 255.0)
            shifted_classes.append((cls_val, float(med_delta[0])))

    if not shifted_classes:
        return None

    # Pass 2: if one normal team confirmed dimming, allow the other team with >= 2 same-sign cells
    ref_sign = 1.0 if shifted_classes[0][1] > 0.0 else -1.0
    shifted_set = {c for c, _ in shifted_classes}
    for cls_val in normal_classes:
        if cls_val in shifted_set or cls_val not in class_deltas:
            continue
        med_delta, mad_l, n_samp, cls_mask_all = class_deltas[cls_val]
        if n_samp >= 2 and (float(med_delta[0]) * ref_sign >= min_shift_l) and mad_l <= max_mad_l:
            adapted[cls_mask_all] = np.clip(clean_board_lab[cls_mask_all] + med_delta, 0.0, 255.0)

    return adapted


def build_texture_diff_map(
    current_board_std: np.ndarray,
    clean_board_std: Optional[np.ndarray],
    wall_mask: np.ndarray,
    track_mask: Optional[np.ndarray] = None,
    clean_board_cells: Optional[np.ndarray] = None,
    persistent_special: Optional[np.ndarray] = None,
    clean_board_lab: Optional[np.ndarray] = None,
    playable_delta_threshold: float = 18.0,
    playable_min_std: float = 28.0,
    wall_delta_threshold: float = 22.0,
    wall_min_std: float = 40.0,
    current_board_stripe: Optional[np.ndarray] = None,
    stripe_threshold: float = _DEFAULT_STRIPE_THRESHOLD,
) -> np.ndarray:
    """Build binary (27, 27) uint8 high-texture preview mask from 13x13 BGR std-dev & 45-deg stripes.

    Every live Tableturf preview cell (valid yellow stripes, valid orange dots, invalid white/black
    stripes or dots, on-board or wall-overhang) exhibits strong high-frequency texture (std >= 34..155),
    whereas flat board tiles (even globally dimmed MY_NORMAL / ENEMY_NORMAL) stay low-texture (std <= 7).
    Adding 45-degree '/' BGR stripe anisotropy also recovers striped preview cells directly over
    burning special tiles where isotropic std-dev is suppressed.
    """
    flame_suppressed = _build_flame_suppressed_mask(
        clean_board_cells, persistent_special, clean_board_lab=clean_board_lab
    )
    active_mask = track_mask if track_mask is not None else (~wall_mask)
    eligible = active_mask & (~flame_suppressed)
    play_el = eligible & (~wall_mask)
    wall_el = eligible & wall_mask

    if clean_board_std is not None:
        delta_std = current_board_std - clean_board_std
        play_hit = play_el & (delta_std >= playable_delta_threshold) & (current_board_std >= playable_min_std)
        wall_hit = wall_el & (delta_std >= wall_delta_threshold) & (current_board_std >= wall_min_std)
    else:
        play_hit = play_el & (current_board_std >= playable_min_std)
        wall_hit = wall_el & (current_board_std >= wall_min_std)

    hit = play_hit | wall_hit
    if current_board_stripe is not None:
        hit |= active_mask & (current_board_stripe >= stripe_threshold)
    return hit.astype(np.uint8)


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
        evidence_map: Optional[np.ndarray] = None,
        tie_evidence_margin: float = 18.0,
    ) -> Tuple[float, float, int, int, int, int, float]:
        """Run vectorized visible-masked matchTemplate + IoU on one binary diff_map.

        When >= 2 distinct board footprints tie for the top (rank, inter) — e.g. a 1x5 bar
        with 4/5 cells lit yielding IoU=0.80 at two shifted positions (snap_20261123_131655/131735)
        — never blindly guess via row-major argmax: break the tie ONLY if continuous `evidence_map`
        decisively supports one unique footprint by >= `tie_evidence_margin`, otherwise reject
        (PREVIEW_NONE) so the FSM never receives a 1-cell-shifted false anchor.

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
        top_candidates: dict[frozenset[Tuple[int, int]], Tuple[int, int, int, int, float]] = {}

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
                    best_rank >= 0.0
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
                    top_candidates.clear()
                    if best_iou >= self.cfg.preview_iou_threshold - 1e-5 or require_unique_footprint:
                        ty, tx = np.nonzero(
                            (rank_grid >= best_rank - 1e-5) & (valid_corr >= best_inter - 1e-5)
                        )
                        for r_off, c_off in zip(ty, tx):
                            cand_r0 = (iy_min + int(r_off)) - _PAD
                            cand_c0 = (ix_min + int(c_off)) - _PAD
                            fp = frozenset(
                                (cand_r0 + int(dr), cand_c0 + int(dc))
                                for dr, dc in zip(nz_r, nz_c)
                            )
                            if fp not in top_candidates:
                                top_candidates[fp] = (
                                    cand_r0,
                                    cand_c0,
                                    slot_idx,
                                    rot,
                                    float(iou_grid[r_off, c_off]),
                                )
                elif tied and (
                    best_iou >= self.cfg.preview_iou_threshold - 1e-5 or require_unique_footprint
                ):
                    ty, tx = np.nonzero(
                        (rank_grid >= best_rank - 1e-5) & (valid_corr >= best_inter - 1e-5)
                    )
                    for r_off, c_off in zip(ty, tx):
                        cand_r0 = (iy_min + int(r_off)) - _PAD
                        cand_c0 = (ix_min + int(c_off)) - _PAD
                        fp = frozenset(
                            (cand_r0 + int(dr), cand_c0 + int(dc))
                            for dr, dc in zip(nz_r, nz_c)
                        )
                        if fp not in top_candidates:
                            top_candidates[fp] = (
                                cand_r0,
                                cand_c0,
                                slot_idx,
                                rot,
                                float(iou_grid[r_off, c_off]),
                            )

        if len(top_candidates) > 1:
            if require_unique_footprint or evidence_map is None:
                return (-1.0, 0.0, PREVIEW_NONE, PREVIEW_NONE, -1, 0, 0.0)
            scored: List[Tuple[float, Tuple[int, int, int, int, float]]] = []
            for fp, cand in top_candidates.items():
                ev = 0.0
                for br, bc in fp:
                    if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE and vis_mask[br, bc]:
                        ev += float(evidence_map[br, bc])
                scored.append((ev, cand))
            scored.sort(key=lambda item: item[0], reverse=True)
            if scored[0][0] < scored[1][0] + tie_evidence_margin:
                return (-1.0, 0.0, PREVIEW_NONE, PREVIEW_NONE, -1, 0, 0.0)
            best_r0, best_c0, best_slot, best_rot, best_iou = scored[0][1]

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
        evidence_map: Optional[np.ndarray] = None,
    ) -> PreviewTrackResult:
        """Find the best (r0, c0) anchor from a binary (27, 27) diff_map via matchTemplate + IoU.

        Uses visible-masked IoU against visible_mask so cards overhanging past wall_mask,
        UI margins, or the 27x27 grid boundary still resolve to their exact (r0, c0) anchor.
        When the selected card is known (`target_slot`), enforces cell-count sanity gating:
        if diff_count massively exceeds the selected card's cell count (e.g. a dimmed-board
        mismatch lighting up 68 cells for a 5-cell card), skips raw connected-component
        fallback to prevent false matches on coincidental tile islands and marks `diff_anomalous`.
        """
        diff_u8 = (diff_map != 0).astype(np.uint8)
        n_diff = int(diff_u8.sum())
        selected_cells = _selected_card_cell_count(hand, target_slot)
        if n_diff == 0:
            return PreviewTrackResult(
                preview_row=PREVIEW_NONE,
                preview_col=PREVIEW_NONE,
                diff_count=0,
                diff_map=diff_u8,
                expected_cells=selected_cells,
            )

        if visible_mask is None:
            if np.any((diff_u8 != 0) & self.wall_mask):
                vis_mask = self.track_mask | (diff_u8 != 0)
            else:
                vis_mask = ~self.wall_mask
        else:
            vis_mask = visible_mask.astype(bool)

        diff_anomalous = (selected_cells > 0) and (n_diff > max_healthy_diff_cells(selected_cells))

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
                evidence_map=evidence_map,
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
                matched_mask=_build_matched_footprint_mask(
                    hand, best_slot, best_rot, int(best_r0), int(best_c0)
                ),
                expected_cells=selected_cells,
                diff_anomalous=diff_anomalous,
            )

        # Card cell-count anomaly guard: if diff_map exploded far beyond the selected card's
        # cell count (e.g. 68 dimmed board tiles for a 5-cell card), never search raw connected
        # components — an accidental K-cell island of dimmed tiles could produce a false IoU=1.0!
        if diff_anomalous:
            return PreviewTrackResult(
                preview_row=PREVIEW_NONE,
                preview_col=PREVIEW_NONE,
                matched_slot=best_slot,
                matched_rotation=best_rot,
                best_iou=best_iou,
                diff_count=n_diff,
                diff_map=diff_u8,
                expected_cells=selected_cells,
                diff_anomalous=True,
            )

        # Fallback: isolate spatially coherent clusters so distant burning-special flickers
        # or edge UI changes never corrupt IoU of a clean card preview elsewhere on the board.
        # Try exact 8-connected components first (avoids bridging 2-row gaps to nearby flame
        # spillover), then 3x3-dilated components for sparse cards with 1-cell internal gaps.
        max_cluster_cells = (
            max_healthy_diff_cells(selected_cells) if selected_cells > 0 else BOARD_MAX_SIZE * BOARD_MAX_SIZE
        )
        min_cluster_cells = (
            max(min_inter_cells, int(np.ceil(min_vis_ratio * selected_cells * self.cfg.preview_iou_threshold)))
            if selected_cells > 0
            else min_inter_cells
        )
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
                c_size = int(cluster.sum())
                if c_size < min_cluster_cells or c_size > max_cluster_cells:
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
                    evidence_map=evidence_map,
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
                    matched_mask=_build_matched_footprint_mask(
                        hand, c_best_slot, c_best_rot, int(c_best_r0), int(c_best_c0)
                    ),
                    expected_cells=selected_cells,
                    diff_anomalous=False,
                )

        return PreviewTrackResult(
            preview_row=PREVIEW_NONE,
            preview_col=PREVIEW_NONE,
            matched_slot=best_slot,
            matched_rotation=best_rot,
            best_iou=best_iou,
            diff_count=n_diff,
            diff_map=diff_u8,
            expected_cells=selected_cells,
            diff_anomalous=False,
        )

    def _match_unique_full_recall(
        self,
        diff_u8: np.ndarray,
        vis_mask: np.ndarray,
        hand: List[HandCardInfo],
        target_slot: int,
        target_rotation: Optional[int] = None,
    ) -> Optional[PreviewTrackResult]:
        """Exact-shape full-recall recovery when 1..3 stray cells touch a known >=3-cell card.

        If a few stray flame/edge cells touch the selected card's preview (dropping binary IoU
        slightly below 0.75, e.g. 5/7 = 0.714), checks whether the selected card's exact shape
        fits inside `diff_u8` with 100% recall of all visible card cells AND a strictly unique
        board footprint (rejects immediately if >=2 distinct placements fit).
        """
        if target_slot < 0 or target_slot >= len(hand) or not hand[target_slot].valid:
            return None
        card = hand[target_slot]
        base_mask = (card.grid != int(CardCell.EMPTY)).astype(np.uint8)
        card_cells = int(base_mask.sum())
        n_diff = int(diff_u8.sum())
        max_extra = min(3, card_cells - 1)
        if card_cells < 3 or n_diff < card_cells - 1 or n_diff > card_cells + max_extra:
            return None

        padded = np.zeros((_PADDED_SIZE, _PADDED_SIZE), dtype=np.float32)
        padded[_PAD : _PAD + BOARD_MAX_SIZE, _PAD : _PAD + BOARD_MAX_SIZE] = diff_u8
        padded_vis = np.zeros((_PADDED_SIZE, _PADDED_SIZE), dtype=np.float32)
        padded_vis[_PAD : _PAD + BOARD_MAX_SIZE, _PAD : _PAD + BOARD_MAX_SIZE] = vis_mask.astype(
            np.float32
        )

        min_vis = max(3.0, float(int(np.ceil(0.80 * card_cells))), float(card_cells - 1))
        rots_to_check = [target_rotation] if target_rotation is not None else range(4)
        footprints: dict[frozenset[Tuple[int, int]], Tuple[int, int, int, float]] = {}

        for rot in rots_to_check:
            rot_mask = np.rot90(base_mask, k=-rot)
            nz_r, nz_c = np.nonzero(rot_mask)
            min_r, max_r = int(nz_r.min()), int(nz_r.max())
            min_c, max_c = int(nz_c.min()), int(nz_c.max())

            iy_min = max(-_PAD, -max_r) + _PAD
            iy_max = min(BOARD_MAX_SIZE - 1, BOARD_MAX_SIZE - 1 - min_r) + _PAD
            ix_min = max(-_PAD, -max_c) + _PAD
            ix_max = min(BOARD_MAX_SIZE - 1, BOARD_MAX_SIZE - 1 - min_c) + _PAD

            tmpl = rot_mask.astype(np.float32)
            corr = cv2.matchTemplate(padded, tmpl, cv2.TM_CCORR)[iy_min : iy_max + 1, ix_min : ix_max + 1]
            vis_corr = cv2.matchTemplate(padded_vis, tmpl, cv2.TM_CCORR)[
                iy_min : iy_max + 1, ix_min : ix_max + 1
            ]
            if corr.size == 0:
                continue

            full_hit = (vis_corr >= min_vis - 1e-4) & (corr >= vis_corr - 1e-4)
            if not np.any(full_hit):
                continue

            ty, tx = np.nonzero(full_hit)
            for r_off, c_off in zip(ty, tx):
                cand_r0 = (iy_min + int(r_off)) - _PAD
                cand_c0 = (ix_min + int(c_off)) - _PAD
                fp = frozenset(
                    (cand_r0 + int(dr), cand_c0 + int(dc)) for dr, dc in zip(nz_r, nz_c)
                )
                inter_val = float(corr[r_off, c_off])
                vis_val = float(vis_corr[r_off, c_off])
                iou_val = inter_val / max(1.0, vis_val + float(n_diff) - inter_val)
                if fp not in footprints:
                    footprints[fp] = (cand_r0, cand_c0, int(rot), iou_val)
                    if len(footprints) > 1:
                        return None

        if len(footprints) != 1:
            return None

        r0, c0, rot, iou_val = next(iter(footprints.values()))
        return PreviewTrackResult(
            preview_row=int(r0),
            preview_col=int(c0),
            matched_slot=int(target_slot),
            matched_rotation=int(rot),
            best_iou=float(iou_val),
            diff_count=n_diff,
            diff_map=diff_u8,
            matched_mask=_build_matched_footprint_mask(hand, int(target_slot), int(rot), int(r0), int(c0)),
            expected_cells=card_cells,
            diff_anomalous=False,
            recovery_mode="full_recall",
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
        current_board_stripe: Optional[np.ndarray] = None,
        stripe_threshold: float = _DEFAULT_STRIPE_THRESHOLD,
    ) -> PreviewTrackResult:
        """Compute diff_map and locate preview anchor with selected-card count & shape guards.

        Pipeline:
          1. Standard Lab + texture + 45-deg stripe diff_map -> matchTemplate + IoU (with
             selected-card cell-count anomaly guard that blocks raw connected-component false
             matches on polluted boards).
          2. Dimming-adapted reference recovery: if diff_count is anomalous/excessive and normal
             tiles uniformly shifted (missing or mid-fade clean_special_board_lab), adapt MY_NORMAL
             & ENEMY_NORMAL references per class and re-track.
          3. High-texture card-shape recovery: for a known selected card, extract high-texture
             striped/dotted preview cells (`build_texture_diff_map`), verify cell count, and
             resolve uniquely against the selected card's fixed shape.
          4. Unique full-recall exact-shape fit when 1..3 stray cells touch a known >=3-cell card.
          5. Selected-card flame-occlusion unique-anchor recovery over burning special tiles.
        """
        selected_cells = _selected_card_cell_count(hand, target_slot)
        if clean_board_lab is None:
            return PreviewTrackResult(
                preview_row=PREVIEW_NONE,
                preview_col=PREVIEW_NONE,
                expected_cells=selected_cells,
            )

        spec_thresh = max(self.cfg.special_diff_threshold, _MIN_LIVE_SPECIAL_DIFF_THRESHOLD)

        def _make_evidence(ref_lab: np.ndarray) -> np.ndarray:
            ev = lab_distance(current_board_lab, ref_lab)
            if current_board_std is not None and clean_board_std is not None:
                ev = ev + np.maximum(0.0, current_board_std - clean_board_std)
            if current_board_stripe is not None:
                ev = ev + np.maximum(0.0, current_board_stripe)
            return ev

        # Stage 1: Standard Lab + texture + 45-deg stripe diff
        diff_map = build_diff_map(
            current_board_lab=current_board_lab,
            clean_board_lab=clean_board_lab,
            wall_mask=self.wall_mask,
            clean_board_cells=clean_board_cells,
            persistent_special=persistent_special,
            diff_threshold=self.cfg.diff_threshold,
            special_diff_threshold=spec_thresh,
            track_mask=self.track_mask,
            current_board_std=current_board_std,
            clean_board_std=clean_board_std,
            texture_std_threshold=texture_std_threshold,
            current_board_stripe=current_board_stripe,
            stripe_threshold=stripe_threshold,
        )
        res = self.track_from_diff_map(
            diff_map=diff_map,
            hand=hand,
            target_slot=target_slot,
            target_rotation=target_rotation,
            visible_mask=self.track_mask,
            evidence_map=_make_evidence(clean_board_lab),
        )
        if res.preview_row != PREVIEW_NONE:
            return res

        active_diff_map = diff_map
        active_res = res
        active_ref_lab = clean_board_lab

        # Stage 2: Automatic dimming-adapted reference recovery (handles missing or mid-fade
        # clean_special_board_lab when MY_NORMAL / ENEMY_NORMAL tiles uniformly dim by -50..-90L)
        if clean_board_cells is not None and (
            active_res.diff_anomalous
            or active_res.diff_count > max(selected_cells + 4, 10)
        ):
            adapted_lab = adapt_dimmed_reference(
                current_board_lab=current_board_lab,
                clean_board_lab=clean_board_lab,
                clean_board_cells=clean_board_cells,
                wall_mask=self.wall_mask,
                persistent_special=persistent_special,
                current_board_std=current_board_std,
                clean_board_std=clean_board_std,
                texture_std_threshold=texture_std_threshold,
            )
            if adapted_lab is not None:
                diff_adapt = build_diff_map(
                    current_board_lab=current_board_lab,
                    clean_board_lab=adapted_lab,
                    wall_mask=self.wall_mask,
                    clean_board_cells=clean_board_cells,
                    persistent_special=persistent_special,
                    diff_threshold=self.cfg.diff_threshold,
                    special_diff_threshold=spec_thresh,
                    track_mask=self.track_mask,
                    current_board_std=current_board_std,
                    clean_board_std=clean_board_std,
                    texture_std_threshold=texture_std_threshold,
                    current_board_stripe=current_board_stripe,
                    stripe_threshold=stripe_threshold,
                )
                if int(diff_adapt.sum()) < active_res.diff_count:
                    res_adapt = self.track_from_diff_map(
                        diff_map=diff_adapt,
                        hand=hand,
                        target_slot=target_slot,
                        target_rotation=target_rotation,
                        visible_mask=self.track_mask,
                        evidence_map=_make_evidence(adapted_lab),
                    )
                    if res_adapt.preview_row != PREVIEW_NONE:
                        res_adapt.recovery_mode = "dim_adapted"
                        return res_adapt
                    active_diff_map = diff_adapt
                    active_res = res_adapt
                    active_ref_lab = adapted_lab

        # Stage 3: High-texture card-shape constrained recovery (immune to any global color/Lab
        # reference drift, since every live preview cell is striped/dotted while board tiles are flat)
        if (
            target_slot is not None
            and selected_cells > 0
            and current_board_std is not None
        ):
            tex_diff = build_texture_diff_map(
                current_board_std=current_board_std,
                clean_board_std=clean_board_std,
                wall_mask=self.wall_mask,
                track_mask=self.track_mask,
                clean_board_cells=clean_board_cells,
                persistent_special=persistent_special,
                clean_board_lab=active_ref_lab,
                current_board_stripe=current_board_stripe,
                stripe_threshold=stripe_threshold,
            )
            tex_cnt = int(tex_diff.sum())
            if 0 < tex_cnt <= max_healthy_diff_cells(selected_cells):
                res_tex = self.track_from_diff_map(
                    diff_map=tex_diff,
                    hand=hand,
                    target_slot=target_slot,
                    target_rotation=target_rotation,
                    visible_mask=self.track_mask,
                    require_unique_footprint=True,
                )
                if res_tex.preview_row != PREVIEW_NONE:
                    res_tex.recovery_mode = "texture_shape"
                    return res_tex

                if selected_cells >= 3:
                    res_tex_fit = self._match_unique_full_recall(
                        diff_u8=tex_diff,
                        vis_mask=self.track_mask,
                        hand=hand,
                        target_slot=target_slot,
                        target_rotation=target_rotation,
                    )
                    if res_tex_fit is not None and res_tex_fit.preview_row != PREVIEW_NONE:
                        res_tex_fit.recovery_mode = "texture_shape"
                        return res_tex_fit

                if clean_board_cells is not None or persistent_special is not None:
                    flame_suppressed = _build_flame_suppressed_mask(
                        clean_board_cells, persistent_special, clean_board_lab=active_ref_lab
                    ) & (~self.wall_mask)
                    tex_flame_occ = flame_suppressed & (tex_diff == 0)
                    if np.any(tex_flame_occ):
                        min_inter = 3 if selected_cells >= 5 else (2 if selected_cells >= 2 else 1)
                        res_tex_occ = self.track_from_diff_map(
                            diff_map=tex_diff,
                            hand=hand,
                            target_slot=target_slot,
                            target_rotation=target_rotation,
                            visible_mask=self.track_mask & (~tex_flame_occ),
                            min_vis_ratio=0.45,
                            min_inter_cells=min_inter,
                            require_unique_footprint=True,
                        )
                        if res_tex_occ.preview_row != PREVIEW_NONE:
                            res_tex_occ.recovery_mode = "texture_shape"
                            return res_tex_occ

        # Stage 4: Exact-shape unique full-recall fit when 1..3 stray cells touch a known >=3-cell card
        if (
            target_slot is not None
            and selected_cells >= 3
            and not active_res.diff_anomalous
        ):
            res_fit = self._match_unique_full_recall(
                diff_u8=active_diff_map,
                vis_mask=self.track_mask,
                hand=hand,
                target_slot=target_slot,
                target_rotation=target_rotation,
            )
            if res_fit is not None and res_fit.preview_row != PREVIEW_NONE:
                return res_fit

        # Stage 5: Selected-card flame-occlusion fallback: when the selected card is known and
        # part of its fixed footprint sits on burning-special suppressed tiles (up to ~55% on
        # dense high-SP boards like Box Seats / SmallSquare), treat unlit flame-suppressed cells
        # as occluded and resolve uniquely when >= 45% (and >= 3 cells for >= 5-cell cards) match.
        if (
            target_slot is not None
            and selected_cells > 0
            and not active_res.diff_anomalous
            and (clean_board_cells is not None or persistent_special is not None)
        ):
            flame_suppressed = _build_flame_suppressed_mask(
                clean_board_cells, persistent_special, clean_board_lab=active_ref_lab
            ) & (~self.wall_mask)
            flame_occluded = flame_suppressed & (active_diff_map == 0)
            if np.any(flame_occluded):
                min_inter = 3 if selected_cells >= 5 else (2 if selected_cells >= 2 else 1)
                res_occ = self.track_from_diff_map(
                    diff_map=active_diff_map,
                    hand=hand,
                    target_slot=target_slot,
                    target_rotation=target_rotation,
                    visible_mask=self.track_mask & (~flame_occluded),
                    min_vis_ratio=0.45,
                    min_inter_cells=min_inter,
                    require_unique_footprint=True,
                )
                if res_occ.preview_row != PREVIEW_NONE:
                    res_occ.recovery_mode = "flame_occluded"
                    return res_occ

        return active_res
