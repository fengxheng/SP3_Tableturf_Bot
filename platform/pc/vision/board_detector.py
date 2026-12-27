"""27x27 Board color classifier with static wall_mask and persistent_special lifecycle (V2-02 §4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from protocol import BOARD_MAX_SIZE, BoardCell, GamePhase
from vision.color_utils import (
    bgr_to_lab,
    classify_lab_nearest,
    sample_points_mean_and_std_bgr,
    sample_points_mean_bgr,
    sample_points_stripe_score_bgr,
)
from vision.config import BoardConfig, MapConfig

_MY_TEAM_CELLS = (
    int(BoardCell.MY_NORMAL),
    int(BoardCell.MY_SPECIAL),
)
_ENEMY_TEAM_CELLS = (
    int(BoardCell.ENEMY_NORMAL),
    int(BoardCell.ENEMY_SPECIAL),
)


@dataclass
class BoardDetectionResult:
    board: np.ndarray               # (27, 27) uint8 BoardCell values
    raw_lab: np.ndarray             # (27, 27, 3) float32 sampled Lab colors (preview radius)
    clean_board_lab: Optional[np.ndarray]          # (27, 27, 3) float32 latched normal clean board Lab
    clean_special_board_lab: Optional[np.ndarray]  # (27, 27, 3) float32 latched dimmed Special clean board Lab
    persistent_special: np.ndarray  # (27, 27) uint8 (0, MY_SPECIAL=3, or ENEMY_SPECIAL=5)
    pending_special_latch: bool = False  # True while an eligible unlatched special is still confirming
    raw_std: Optional[np.ndarray] = None  # (27, 27) float32 preview-patch BGR texture std-dev norm
    clean_board_std: Optional[np.ndarray] = None  # (27, 27) float32 latched normal clean board std
    clean_special_board_std: Optional[np.ndarray] = None  # (27, 27) float32 latched dimmed Special clean board std
    raw_stripe: Optional[np.ndarray] = None  # (27, 27) float32 45-deg '/' preview stripe score (TURN_BOARD)


class BoardDetector:
    """Classifies the 27x27 Tableturf board with wall masking and special-tile persistence."""

    def __init__(self, config: MapConfig) -> None:
        self.cfg: BoardConfig = config.board
        self.wall_mask: np.ndarray = config.wall_mask_array()  # (27, 27) bool
        self.palette_lab: np.ndarray = config.board_palette_array()  # (6, 3) float32

        # Precompute 27x27 cell center coordinates
        ox, oy = self.cfg.origin_xy
        sx, sy = self.cfg.cell_step_xy
        rows = np.arange(BOARD_MAX_SIZE, dtype=np.float32)
        cols = np.arange(BOARD_MAX_SIZE, dtype=np.float32)
        cc, rr = np.meshgrid(cols, rows, indexing="xy")
        self.grid_xs: np.ndarray = ox + cc * sx  # (27, 27)
        self.grid_ys: np.ndarray = oy + rr * sy  # (27, 27)
        # 4-cell dilated ROI around playable tiles for fast TURN_BOARD stripe sampling
        playable = ~self.wall_mask
        if np.any(playable):
            self._stripe_roi_mask: np.ndarray = (
                cv2.dilate(playable.astype(np.uint8), np.ones((9, 9), dtype=np.uint8)) != 0
            )
        else:
            self._stripe_roi_mask = playable.copy()

        # Cross-turn persistent special memory: 0 = none, 3 = MY_SPECIAL, 5 = ENEMY_SPECIAL
        self.persistent_special: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8
        )
        # Consecutive clean frames a cell is observed as MY_SPECIAL / ENEMY_SPECIAL before latching
        self._my_sp_confirm_counts: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8
        )
        self._en_sp_confirm_counts: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8
        )
        # Consecutive frames a latched special cell is seen as dark-gray CELL_WALL (collision-to-wall)
        self._wall_confirm_counts: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8
        )
        # Clean board Lab & texture std snapshots latched in PHASE_TURN_HAND (no preview ghost)
        self.clean_board_lab: Optional[np.ndarray] = None
        self.clean_board_std: Optional[np.ndarray] = None
        # Dimmed clean board Lab & texture std snapshots latched while special_active==1 in PHASE_TURN_HAND
        self.clean_special_board_lab: Optional[np.ndarray] = None
        self.clean_special_board_std: Optional[np.ndarray] = None
        self.last_clean_board: np.ndarray = np.full(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8
        )

        # --- Game-rule gating state (A: newly-painted gating, B: per-turn quota) ---
        # Stable board of the previous turn (snapshot of last_clean_board at turn change).
        # None -> gating disabled (match joined mid-way / first turn).
        self.prev_turn_board: Optional[np.ndarray] = None
        self._cur_turn: Optional[int] = None
        self._turn_candidate: Optional[int] = None
        self._turn_candidate_frames: int = 0
        self._pending_prev_board: Optional[np.ndarray] = None
        self._clean_seen_this_turn: bool = False
        # special_active observed during current / previous turn (my Special Attack may
        # overwrite normal tiles, so MY_SPECIAL may then appear on a previously-filled cell)
        self._special_seen_this_turn: bool = False
        self._my_special_used_prev_turn: bool = False
        self._new_my_latched_this_turn: int = 0
        self._new_en_latched_this_turn: int = 0
        self._hide_unlatched_specials: bool = True
        # Last directly-observed (non-held) displayed value per cell, source of the display hold
        self._obs_board: np.ndarray = np.full(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.EMPTY), dtype=np.uint8
        )
        # Consecutive frames a non-static cell above a special reads WALL (distinguishes
        # 1~2 frame white-peak flames from a permanent collision wall)
        self._flame_wall_counts: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8
        )
        # Short TTLs remembering cells recently seen as MY_SPECIAL / ENEMY_SPECIAL (even before
        # latching), so a synchronized flame dip on (r+1, c) cannot briefly lower the latch
        # threshold of (r, c), while allowing cross-team specials (e.g. MY_SPECIAL above
        # ENEMY_SPECIAL) to latch & self-heal without same-team flame interference.
        self._recent_my_sp_ttl: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8
        )
        self._recent_en_sp_ttl: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8
        )
        self._last_strong_my_sp: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool
        )
        self._last_strong_en_sp: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool
        )
        self._my_sp_heal_counts: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8
        )
        self._en_sp_heal_counts: np.ndarray = np.zeros(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=np.uint8
        )
        self._saw_turn_board_this_turn: bool = False
        self._pending_special_latch: bool = False

    def _reset_turn_tracking(self) -> None:
        self.prev_turn_board = None
        self._cur_turn = None
        self._turn_candidate = None
        self._turn_candidate_frames = 0
        self._pending_prev_board = None
        self._clean_seen_this_turn = False
        self._special_seen_this_turn = False
        self._my_special_used_prev_turn = False
        self._new_my_latched_this_turn = 0
        self._new_en_latched_this_turn = 0
        self._obs_board.fill(int(BoardCell.EMPTY))
        self._flame_wall_counts.fill(0)
        self._recent_my_sp_ttl.fill(0)
        self._recent_en_sp_ttl.fill(0)
        self._last_strong_my_sp.fill(False)
        self._last_strong_en_sp.fill(False)
        self._my_sp_heal_counts.fill(0)
        self._en_sp_heal_counts.fill(0)
        self._saw_turn_board_this_turn = False
        self._pending_special_latch = False

    def reset_match_state(self) -> None:
        """Force-clear persistent_special and clean board snapshot (V2-02 §4.2 rule 1)."""
        self.persistent_special.fill(0)
        self._my_sp_confirm_counts.fill(0)
        self._en_sp_confirm_counts.fill(0)
        self._wall_confirm_counts.fill(0)
        self.clean_board_lab = None
        self.clean_board_std = None
        self.clean_special_board_lab = None
        self.clean_special_board_std = None
        self._reset_turn_tracking()

    def _track_turn(self, phase: GamePhase, turn_left: int, special_active: int) -> None:
        """Detect (3-frame debounced) turn transitions and snapshot the previous turn's board."""
        if phase in (GamePhase.MULLIGAN, GamePhase.RESULT_SKIP):
            self._reset_turn_tracking()
            return
        if special_active:
            self._special_seen_this_turn = True
        if phase not in (GamePhase.TURN_HAND, GamePhase.TURN_BOARD) or not (1 <= turn_left <= 12):
            return
        if turn_left == 12 and self._cur_turn != 12:
            # New match start: no previous-turn reference yet
            self._reset_turn_tracking()
            self._special_seen_this_turn = bool(special_active)
            self._cur_turn = 12
            return
        if self._cur_turn is None:
            self._cur_turn = turn_left
            return
        if turn_left >= self._cur_turn:
            self._turn_candidate = None
            self._turn_candidate_frames = 0
            return
        # turn_left decreased: require 3 consecutive frames (guards against OCR glitches)
        if self._turn_candidate != turn_left:
            self._turn_candidate = turn_left
            self._turn_candidate_frames = 0
            # Stash the previous turn's board BEFORE this new-turn frame updates it
            self._pending_prev_board = (
                self.last_clean_board.copy() if self._clean_seen_this_turn else None
            )
        self._turn_candidate_frames += 1
        if self._turn_candidate_frames < 3:
            return
        self.prev_turn_board = self._pending_prev_board
        self._pending_prev_board = None
        self._my_special_used_prev_turn = self._special_seen_this_turn
        self._special_seen_this_turn = bool(special_active)
        self._clean_seen_this_turn = False
        self._saw_turn_board_this_turn = False
        self._new_my_latched_this_turn = 0
        self._new_en_latched_this_turn = 0
        self.clean_special_board_lab = None
        self.clean_special_board_std = None
        self._cur_turn = turn_left
        self._turn_candidate = None
        self._turn_candidate_frames = 0

    def _is_dimmed_relative_to_clean(self, preview_lab: np.ndarray) -> bool:
        """Return True if normal tiles uniformly dimmed vs this turn's un-dimmed clean_board_lab.

        Guards against a single Special-dimmed transition frame (where special_active flickers
        to 0 before raw_phase leaves TURN_HAND) overwriting clean_board_lab or poisoning
        persistent_special. Checks both the drop delta and that the tiles remain dimmed colored
        tiles (not cleared to black EMPTY L~6).
        """
        if self.clean_board_lab is None or not self._clean_seen_this_turn:
            return False
        for cls_val, min_drop, cur_l_lo, cur_l_hi in (
            (int(BoardCell.MY_NORMAL), 30.0, 100.0, 195.0),
            (int(BoardCell.ENEMY_NORMAL), 25.0, 35.0, 95.0),
        ):
            mask = (self.last_clean_board == cls_val) & (~self.wall_mask)
            if int(np.count_nonzero(mask)) < 3:
                continue
            cur_l = preview_lab[mask, 0]
            dl = cur_l - self.clean_board_lab[mask, 0]
            med_cur_l = float(np.median(cur_l))
            med_dl = float(np.median(dl))
            mad_dl = float(np.median(np.abs(dl - med_dl)))
            if (cur_l_lo <= med_cur_l <= cur_l_hi) and (med_dl <= -min_drop) and (mad_dl <= 10.0):
                return True
        return False

    def sample_board_lab(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Vectorized tight patch (default 5x5) mean BGR -> CIE Lab for 6-class tile classification."""
        means_bgr = sample_points_mean_bgr(
            frame_bgr, self.grid_xs, self.grid_ys, radius=self.cfg.sample_radius
        )
        return bgr_to_lab(means_bgr)

    def sample_preview_lab(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Vectorized wide patch (default 13x13) mean BGR -> CIE Lab for stripe-invariant preview diff."""
        if self.cfg.preview_sample_radius == self.cfg.sample_radius:
            return self.sample_board_lab(frame_bgr)
        means_bgr = sample_points_mean_bgr(
            frame_bgr, self.grid_xs, self.grid_ys, radius=self.cfg.preview_sample_radius
        )
        return bgr_to_lab(means_bgr)

    def sample_preview_lab_and_std(
        self, frame_bgr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized wide patch (default 13x13) mean Lab and Euclidean BGR std-dev norm."""
        means_bgr, stds = sample_points_mean_and_std_bgr(
            frame_bgr, self.grid_xs, self.grid_ys, radius=self.cfg.preview_sample_radius
        )
        return bgr_to_lab(means_bgr), stds

    def sample_preview_stripe(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Vectorized 45-degree '/' BGR stripe score per cell for flame-immune TURN_BOARD tracking."""
        min_step = float(min(self.cfg.cell_step_xy))
        if min_step < 20.0:
            return None
        step_px = max(2, int(round(min_step * 0.10)))
        radius = max(4, int(round(min_step * 0.28)))
        return sample_points_stripe_score_bgr(
            frame_bgr,
            self.grid_xs,
            self.grid_ys,
            active_mask=self._stripe_roi_mask,
            step_px=step_px,
            radius=radius,
        )

    def classify_raw(
        self,
        board_lab: np.ndarray,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Classify 27x27 board tiles using flame-immune multi-probe CIE Lab classification.

        In Splatoon 3 Tableturf, active Special tiles emit bright flames that cover their own
        center and rise vertically into the lower half & center of the tile directly above
        (r - 1, c). When frame_bgr is provided (1080p live/recorded frames):
          1. Primary probe at the top edge T(0, -0.35*sy) is completely above any flame rising
             from (r + 1, c), accurately identifying WALL, EMPTY, ENEMY_NORMAL, ENEMY_SPECIAL,
             unlit MY_SPECIAL, and preventing cross-team flame spillover (e.g. a blue tile above
             a flaming yellow/cyan special tile).
          2. Four side/lower bevel rim probes ML/MR(+-0.35*sx, +0.05*sy) and LL/LR(+-0.35*sx,
             +0.25*sy) recover flaming MY_SPECIAL (>= 3/4 rims are MY_SPECIAL when T is yellow
             MY_NORMAL or white-peak WALL) and white-peak flaming ENEMY_SPECIAL (both ML & MR
             are ENEMY_SPECIAL when T is ENEMY_NORMAL or non-static WALL).
        """
        if frame_bgr is not None and self.cfg.cell_step_xy[0] >= 20.0:
            sx, sy = self.cfg.cell_step_xy
            w = self.cfg.lab_weights

            def _cls_probe_with_lab(fx: float, fy: float) -> Tuple[np.ndarray, np.ndarray]:
                lab = bgr_to_lab(
                    sample_points_mean_bgr(
                        frame_bgr, self.grid_xs + fx * sx, self.grid_ys + fy * sy, radius=1
                    )
                )
                c, _ = classify_lab_nearest(lab, self.palette_lab, weights=w)
                return c, lab

            def _cls_probe(fx: float, fy: float) -> np.ndarray:
                c, _ = _cls_probe_with_lab(fx, fy)
                return c

            cls_ids = _cls_probe(0.0, -0.35)
            cls_ids[self.wall_mask] = int(BoardCell.WALL)

            c_tl, lab_tl = _cls_probe_with_lab(-0.35, -0.35)
            c_tr, lab_tr = _cls_probe_with_lab(0.35, -0.35)
            c_ul = _cls_probe(-0.35, -0.15)
            c_ur = _cls_probe(0.35, -0.15)
            c_ml = _cls_probe(-0.35, 0.05)
            c_mr = _cls_probe(0.35, 0.05)
            c_ll = _cls_probe(-0.35, 0.25)
            c_lr = _cls_probe(0.35, 0.25)

            # Reject narrow center flame tongues hitting T(0, -0.35) of a non-special tile
            # (e.g. a collision WALL or normal tile directly above a lit special): a genuine
            # special tile's left/right bevel rims ML & MR never both agree on a non-special class.
            non_sp_rims = (c_ml == c_mr) & (
                ~np.isin(c_ml, (int(BoardCell.MY_SPECIAL), int(BoardCell.ENEMY_SPECIAL)))
            )
            t_is_sp = np.isin(cls_ids, (int(BoardCell.MY_SPECIAL), int(BoardCell.ENEMY_SPECIAL)))
            flame_tongue = (~self.wall_mask) & t_is_sp & non_sp_rims
            cls_ids[flame_tongue] = c_ml[flame_tongue]

            # Similarly, if a white-peak flame tip hits T(0, -0.35) of a blue/yellow normal tile
            # (reading WALL), ML & MR and at least one top corner preserve the true normal class.
            white_tip_normal = (
                (~self.wall_mask)
                & (cls_ids == int(BoardCell.WALL))
                & (c_ml == c_mr)
                & np.isin(c_ml, (int(BoardCell.MY_NORMAL), int(BoardCell.ENEMY_NORMAL)))
                & ((c_tl == c_ml) | (c_tr == c_ml))
            )
            cls_ids[white_tip_normal] = c_ml[white_tip_normal]

            # Similarly, if a yellow flame tip hits T(0, -0.35) of a silver collision WALL,
            # ML & MR and top corners TL & TR all preserve WALL (whereas a real MY_NORMAL tile
            # has yellow top corners even when a cyan flame hits its side rims).
            wall_yellow_tip = (
                (~self.wall_mask)
                & (cls_ids == int(BoardCell.MY_NORMAL))
                & (c_ml == int(BoardCell.WALL))
                & (c_mr == int(BoardCell.WALL))
                & (c_tl == int(BoardCell.WALL))
                & (c_tr == int(BoardCell.WALL))
            )
            cls_ids[wall_yellow_tip] = int(BoardCell.WALL)

            ms_votes = (
                (c_ml == int(BoardCell.MY_SPECIAL)).astype(np.uint8)
                + (c_mr == int(BoardCell.MY_SPECIAL)).astype(np.uint8)
                + (c_ll == int(BoardCell.MY_SPECIAL)).astype(np.uint8)
                + (c_lr == int(BoardCell.MY_SPECIAL)).astype(np.uint8)
            )
            # Flaming MY_SPECIAL: top edge is occluded by yellow flame (MY_NORMAL) or a stray
            # white/cyan spark (WALL / ENEMY_SPECIAL with non-cyan top corners), while >= 3 of
            # the 4 side/lower bevel rims preserve orange MY_SPECIAL.
            not_cyan_top = ~((c_tl == int(BoardCell.ENEMY_SPECIAL)) & (c_tr == int(BoardCell.ENEMY_SPECIAL)))
            cls_ids[
                (~self.wall_mask)
                & (
                    (cls_ids == int(BoardCell.MY_NORMAL))
                    | (cls_ids == int(BoardCell.WALL))
                    | ((cls_ids == int(BoardCell.ENEMY_SPECIAL)) & not_cyan_top)
                )
                & (ms_votes >= 3)
            ] = int(BoardCell.MY_SPECIAL)

            # Flaming MY_SPECIAL occluded on lower/side rims by an adjacent/below ENEMY_SPECIAL
            # cyan flame or stacked MY_SPECIAL yellow flame (common on dense high-SP boards like
            # Box Seats / SmallSquare, e.g. snap_20261227_175243 (10,12) above ENEMY_SPECIAL (11,12)):
            # Both top corners carry the golden-orange MY_SPECIAL flame tint (a >= 119 vs <= 116
            # on lime-yellow MY_NORMAL) AND either both upper bevels UL/UR are orange with >= 1
            # mid/lower orange rim, OR >= 2 lower/mid rims are cyan/white-occluded while a full
            # upper+mid side bevel (UL&ML or UR&MR) preserves orange MY_SPECIAL.
            elig_occ_my = (~self.wall_mask) & np.isin(
                cls_ids,
                (int(BoardCell.WALL), int(BoardCell.MY_NORMAL), int(BoardCell.ENEMY_SPECIAL)),
            )
            warm_top = (
                (np.minimum(lab_tl[:, :, 1], lab_tr[:, :, 1]) >= 119.0)
                & (np.minimum(lab_tl[:, :, 2], lab_tr[:, :, 2]) >= 170.0)
                & (np.minimum(lab_tl[:, :, 0], lab_tr[:, :, 0]) >= 190.0)
            )
            cw_votes = (
                np.isin(c_ml, (int(BoardCell.WALL), int(BoardCell.ENEMY_SPECIAL))).astype(np.uint8)
                + np.isin(c_mr, (int(BoardCell.WALL), int(BoardCell.ENEMY_SPECIAL))).astype(np.uint8)
                + np.isin(c_ll, (int(BoardCell.WALL), int(BoardCell.ENEMY_SPECIAL))).astype(np.uint8)
                + np.isin(c_lr, (int(BoardCell.WALL), int(BoardCell.ENEMY_SPECIAL))).astype(np.uint8)
            )
            occ_both_upper = (
                elig_occ_my
                & warm_top
                & (c_ul == int(BoardCell.MY_SPECIAL))
                & (c_ur == int(BoardCell.MY_SPECIAL))
                & (ms_votes >= 1)
            )
            occ_cyan_side = (
                elig_occ_my
                & warm_top
                & (cw_votes >= 2)
                & (
                    ((c_ul == int(BoardCell.MY_SPECIAL)) & (c_ml == int(BoardCell.MY_SPECIAL)))
                    | ((c_ur == int(BoardCell.MY_SPECIAL)) & (c_mr == int(BoardCell.MY_SPECIAL)))
                )
            )
            occ_my_sp = occ_both_upper | occ_cyan_side
            cls_ids[occ_my_sp] = int(BoardCell.MY_SPECIAL)

            # Flaming ENEMY_SPECIAL white-peak recovery on non-static-wall tiles:
            # A flaming ENEMY_SPECIAL's top edge is bright cyan (ENEMY_SPECIAL) or, at peak
            # white flame, flashes white (WALL / MY_NORMAL) -- never dark blue (ENEMY_NORMAL)
            # and never a MY_NORMAL tile whose top corners TL & TR are both lime-yellow MY_NORMAL
            # (prevents cyan flames from below flipping a yellow tile above ENEMY_SPECIAL).
            es_mid = (c_ml == int(BoardCell.ENEMY_SPECIAL)) & (
                c_mr == int(BoardCell.ENEMY_SPECIAL)
            )
            not_yellow_top = ~((c_tl == int(BoardCell.MY_NORMAL)) & (c_tr == int(BoardCell.MY_NORMAL)))
            en_rec_mask = (
                (~self.wall_mask)
                & ((cls_ids == int(BoardCell.WALL)) | ((cls_ids == int(BoardCell.MY_NORMAL)) & not_yellow_top))
                & es_mid
            )
            cls_ids[en_rec_mask] = int(BoardCell.ENEMY_SPECIAL)
            self._last_strong_my_sp = (
                (cls_ids == int(BoardCell.MY_SPECIAL))
                & ((ms_votes >= 3) | occ_my_sp)
                & (~self.wall_mask)
            )
            self._last_strong_en_sp = (
                (cls_ids == int(BoardCell.ENEMY_SPECIAL)) & es_mid & (~self.wall_mask)
            )
            return cls_ids

        cls_ids, _ = classify_lab_nearest(
            board_lab, self.palette_lab, weights=self.cfg.lab_weights
        )
        # Static walls are always CELL_WALL regardless of color
        cls_ids[self.wall_mask] = int(BoardCell.WALL)
        self._last_strong_my_sp = (cls_ids == int(BoardCell.MY_SPECIAL)) & (~self.wall_mask)
        self._last_strong_en_sp = (cls_ids == int(BoardCell.ENEMY_SPECIAL)) & (~self.wall_mask)
        return cls_ids

    def update(
        self,
        frame_bgr: np.ndarray,
        phase: GamePhase,
        turn_left: int,
        allow_clean_latch: bool = True,
        latch_special_clean: bool = False,
        special_active: int = 0,
    ) -> BoardDetectionResult:
        """Process one frame: classify board, maintain persistent_special, and latch clean_board."""
        # Rule 1 (V2-02 §4.2): Force-clear persistent_special on match start / end / turn 12
        if phase in (GamePhase.MULLIGAN, GamePhase.RESULT_SKIP) or turn_left == 12:
            self.persistent_special.fill(0)
            self._my_sp_confirm_counts.fill(0)
            self._en_sp_confirm_counts.fill(0)
            self._wall_confirm_counts.fill(0)
            self._my_sp_heal_counts.fill(0)
            self._en_sp_heal_counts.fill(0)
            if phase in (GamePhase.MULLIGAN, GamePhase.RESULT_SKIP):
                self.clean_special_board_lab = None
                self.clean_special_board_std = None
        self._track_turn(phase, turn_left, special_active)
        # Turn 12 only shows the starting special tiles (nothing can be lit yet) and rule 1
        # clears the latch every frame -> pass raw specials straight through on turn 12.
        self._hide_unlatched_specials = turn_left != 12

        board_lab = self.sample_board_lab(frame_bgr)
        raw_board = self.classify_raw(board_lab, frame_bgr=frame_bgr)
        preview_lab, preview_std = self.sample_preview_lab_and_std(frame_bgr)
        preview_stripe = (
            self.sample_preview_stripe(frame_bgr) if phase == GamePhase.TURN_BOARD else None
        )

        if phase == GamePhase.TURN_HAND:
            if allow_clean_latch and not self._is_dimmed_relative_to_clean(preview_lab):
                # Same-turn post-TURN_BOARD guard: after visiting TURN_BOARD this turn, new
                # colored tiles on previously EMPTY cells can only come from a turn-resolution
                # animation glitch before turn_left decrements. Ignore them so they never
                # poison last_clean_board or prev_turn_board.
                post_tb_new_tiles = False
                if (
                    self._clean_seen_this_turn
                    and self._turn_candidate_frames == 0
                    and self._saw_turn_board_this_turn
                ):
                    prev_empty = (self.last_clean_board == int(BoardCell.EMPTY)) & (~self.wall_mask)
                    cur_colored = np.isin(
                        raw_board,
                        (
                            int(BoardCell.MY_NORMAL),
                            int(BoardCell.MY_SPECIAL),
                            int(BoardCell.ENEMY_NORMAL),
                            int(BoardCell.ENEMY_SPECIAL),
                        ),
                    )
                    post_tb_new_tiles = bool(np.any(prev_empty & cur_colored))

                if post_tb_new_tiles:
                    final_board = self.last_clean_board.copy()
                else:
                    # Update persistent_special & normal clean_board only from un-dimmed clean frames.
                    # Keep any clean_special_board_lab latched earlier this turn until the turn changes.
                    final_board = self._apply_persistent_special(raw_board)
                    self.clean_board_lab = preview_lab.copy()
                    self.clean_board_std = preview_std.copy()
                    if self._turn_candidate_frames == 0 or not self._clean_seen_this_turn:
                        self.last_clean_board = final_board.copy()
                        self._clean_seen_this_turn = True
            else:
                if latch_special_clean or (allow_clean_latch and self._is_dimmed_relative_to_clean(preview_lab)):
                    # Capture dimmed clean board for Special Attack TURN_BOARD preview diffing
                    # without touching persistent_special or last_clean_board!
                    self.clean_special_board_lab = preview_lab.copy()
                    self.clean_special_board_std = preview_std.copy()
                final_board = (
                    self.last_clean_board.copy()
                    if self.clean_board_lab is not None
                    else self._apply_persistent_special(raw_board)
                )
        elif phase == GamePhase.TURN_BOARD:
            self._saw_turn_board_this_turn = True
            # During TURN_BOARD, return last clean board if available (preview is tracked separately)
            final_board = (
                self.last_clean_board.copy()
                if self.clean_board_lab is not None
                else self._apply_persistent_special(raw_board)
            )
        else:
            final_board = raw_board

        return BoardDetectionResult(
            board=final_board,
            raw_lab=preview_lab,
            clean_board_lab=self.clean_board_lab,
            clean_special_board_lab=self.clean_special_board_lab,
            persistent_special=self.persistent_special.copy(),
            pending_special_latch=self._pending_special_latch,
            raw_std=preview_std,
            clean_board_std=self.clean_board_std,
            clean_special_board_std=self.clean_special_board_std,
            raw_stripe=preview_stripe,
        )

    def _special_below_masks(self, raw_board: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (below_my_sp, below_en_sp) bool masks where (r + 1, c) is MY_SPECIAL / ENEMY_SPECIAL.

        Lit special tiles emit same-team colored flames (orange for MY_SPECIAL, cyan for
        ENEMY_SPECIAL) plus white peaks into (r, c). Tracking the two teams separately with
        short TTLs keeps full white-peak & burst protection (`below_sp = below_my_sp | below_en_sp`)
        while letting cross-team stacked specials (e.g. MY_SPECIAL directly above ENEMY_SPECIAL)
        latch & self-heal without waiting on same-team flame-suppression penalties.
        """
        raw_my_sp = raw_board == int(BoardCell.MY_SPECIAL)
        raw_en_sp = raw_board == int(BoardCell.ENEMY_SPECIAL)
        my_ok = int(
            np.count_nonzero(raw_my_sp & (self.persistent_special != int(BoardCell.MY_SPECIAL)))
        ) < self._mass_guard_limit(np.isin(raw_board, _MY_TEAM_CELLS))
        en_ok = int(
            np.count_nonzero(raw_en_sp & (self.persistent_special != int(BoardCell.ENEMY_SPECIAL)))
        ) < self._mass_guard_limit(np.isin(raw_board, _ENEMY_TEAM_CELLS))
        is_my_now = (raw_my_sp & my_ok) | (self.persistent_special == int(BoardCell.MY_SPECIAL))
        is_en_now = (raw_en_sp & en_ok) | (self.persistent_special == int(BoardCell.ENEMY_SPECIAL))
        ttl_reset = max(15, int(self.cfg.special_latch_frames_above_special))
        self._recent_my_sp_ttl = np.where(
            is_my_now,
            ttl_reset,
            np.maximum(self._recent_my_sp_ttl.astype(np.int16) - 1, 0),
        ).astype(np.uint8)
        self._recent_en_sp_ttl = np.where(
            is_en_now,
            ttl_reset,
            np.maximum(self._recent_en_sp_ttl.astype(np.int16) - 1, 0),
        ).astype(np.uint8)
        my_sp = is_my_now | (self._recent_my_sp_ttl > 0)
        en_sp = is_en_now | (self._recent_en_sp_ttl > 0)
        below_my = np.zeros_like(my_sp)
        below_en = np.zeros_like(en_sp)
        below_my[:-1, :] = my_sp[1:, :]
        below_en[:-1, :] = en_sp[1:, :]
        return below_my, below_en

    def _mass_guard_limit(self, team_mask: np.ndarray) -> int:
        """Max simultaneous NEW special readings per frame before treating the frame as a glitch.

        With a previous-turn reference (normal play) at most 1 new special per side per turn
        can appear, so >= 6 is always a dimming glitch. When bootstrapping mid-match (no
        reference), many real specials are legitimately unlatched at once: only reject frames
        where at least half of that team's tiles suddenly read as special (board dimming).
        """
        if self.prev_turn_board is not None:
            return 6
        return max(6, int(np.count_nonzero(team_mask) * 0.5))

    def _select_new_latches(
        self, cand: np.ndarray, counts: np.ndarray, quota: Optional[int]
    ) -> np.ndarray:
        """B: keep at most `quota` candidates, preferring the bottom-most (flames only rise up)."""
        if quota is None or not np.any(cand):
            return cand
        out = np.zeros_like(cand)
        if quota <= 0:
            return out
        rr, cc = np.nonzero(cand)
        # Sort by row descending (bottom-most first), then by confirm count descending
        order = np.lexsort((-counts[rr, cc].astype(np.int32), -rr))
        sel = order[:quota]
        out[rr[sel], cc[sel]] = True
        return out

    def _apply_persistent_special(self, raw_board: np.ndarray) -> np.ndarray:
        """Apply V2-02 §4.2 rules 2 & 3 on a clean board frame with N-frame latch debounce.

        Flame spill-over protection (cell directly above a lit special tile):
          A. Newly-painted gating: a NEW special can only appear on a cell that was EMPTY in the
             previous turn (or already the same special), or on a normal cell overwritten by a
             Special Attack. Pre-existing tiles flickering orange under flames are rejected.
          B. Per-turn quota: each side plays 1 card = at most 1 new special cell per turn;
             if several candidates compete, the bottom-most wins.
          C. Vertical suppression: cells above a special need a much longer leaky-integrator
             confirmation, never latch from enemy normal tiles, and unlatched special /
             white-peak WALL readings are displayed as the held (last stable) value.
        """
        my_sp_v = int(BoardCell.MY_SPECIAL)
        en_sp_v = int(BoardCell.ENEMY_SPECIAL)
        my_n_v = int(BoardCell.MY_NORMAL)
        en_n_v = int(BoardCell.ENEMY_NORMAL)
        empty_v = int(BoardCell.EMPTY)
        wall_v = int(BoardCell.WALL)

        latch_frames = max(1, int(self.cfg.special_latch_frames))
        latch_above = max(latch_frames, int(self.cfg.special_latch_frames_above_special))
        heal_frames = max(latch_frames + 3, int(self.cfg.special_self_heal_frames))
        wall_clear_frames = max(1, int(self.cfg.wall_clear_frames))
        persist_clear_frames = max(wall_clear_frames, int(self.cfg.persistent_special_clear_frames))
        # Last directly-observed (never hold-substituted) value per cell: prevents the display
        # hold from feeding on its own output (e.g. a flame-tinted MY_NORMAL sticking forever)
        last = self._obs_board
        last_is_team = np.isin(last, (my_n_v, my_sp_v, en_n_v, en_sp_v))

        below_my_sp, below_en_sp = self._special_below_masks(raw_board)
        below_sp = below_my_sp | below_en_sp

        # C. White-peak flame over a previously coloured tile above a special: hold last value
        # for brief streaks (< flame_wall_max frames), while letting a real permanent collision
        # wall break through once it stays WALL continuously.
        raw_eff = raw_board.copy()
        flame_wall_cand = (raw_board == wall_v) & (~self.wall_mask) & below_sp & last_is_team
        self._flame_wall_counts[flame_wall_cand] = np.minimum(
            self._flame_wall_counts[flame_wall_cand] + 1, 255
        )
        self._flame_wall_counts[~flame_wall_cand] = 0
        flame_wall_max = max(wall_clear_frames * 2, 6)
        flame_wall = flame_wall_cand & (self._flame_wall_counts < flame_wall_max)
        raw_eff[flame_wall] = last[flame_wall]

        is_my_sp = raw_eff == my_sp_v
        is_enemy_sp = raw_eff == en_sp_v
        is_my_team = np.isin(raw_eff, _MY_TEAM_CELLS)
        is_en_team = np.isin(raw_eff, _ENEMY_TEAM_CELLS)

        my_thr = np.where(below_my_sp, latch_above, latch_frames)
        en_thr = np.where(below_en_sp, latch_above, latch_frames)

        # A. Game-rule gating against the previous turn's stable board
        prev = self.prev_turn_board
        if prev is not None:
            prev_normal = np.isin(prev, (my_n_v, en_n_v))
            allow_my = (
                (prev == empty_v)
                | (prev == my_sp_v)
                | (prev_normal & self._my_special_used_prev_turn)
            )
            # Enemy Special Attack is not observable from our UI and MUST be placed 8-adjacent
            # to an existing ENEMY_SPECIAL (frequently directly above one, where below_sp==True,
            # e.g. snap_20261122_213938 (12,16) overwriting MY_NORMAL above (13,16)!).
            # Allowing prev_normal here lets real stacked Enemy Special Attacks latch cleanly
            # after the 15-frame leaky-integrator window `latch_above`, while 2..4 frame flame
            # bursts still decay to 0 and never latch.
            allow_en = (prev == empty_v) | (prev == en_sp_v) | prev_normal
            known_my = prev == my_sp_v
            known_en = prev == en_sp_v
            quota_total = max(0, int(self.cfg.max_new_specials_per_turn))
            my_quota: Optional[int] = quota_total - self._new_my_latched_this_turn
            en_quota: Optional[int] = quota_total - self._new_en_latched_this_turn
        else:
            allow_my = np.ones_like(below_sp)
            allow_en = np.ones_like(below_sp)
            known_my = np.zeros_like(below_sp)
            known_en = np.zeros_like(below_sp)
            my_quota = None
            en_quota = None
        # C. A flame from below can never turn a tile that was blue last turn into MY_SPECIAL
        # (and vice versa) unless a Special Attack overwrote it -> handled by allow_* above.

        # Dimmed-frame mass-glitch guard: in Tableturf each card adds at most 1 special cell
        # per turn. If >= 6 unlatched cells suddenly classify as MY_SPECIAL in one frame
        # (e.g., transient board dimming), skip latching so MY_NORMAL tiles can never be poisoned.
        new_my_sp_cnt = int(np.count_nonzero(is_my_sp & (self.persistent_special != my_sp_v)))
        if new_my_sp_cnt < self._mass_guard_limit(is_my_team):
            # Leaky-integrator debounce (+1 on MY_SPECIAL, -1 on MY_NORMAL, 0 on leaving team):
            # latches true special tiles in 3 frames while preventing rare 1-frame glitches
            # from accumulating over thousands of frames into a permanent false latch.
            self._my_sp_confirm_counts[is_my_sp] = np.minimum(
                self._my_sp_confirm_counts[is_my_sp] + 1, 255
            )
            my_norm_only = is_my_team & (~is_my_sp)
            self._my_sp_confirm_counts[my_norm_only] = np.where(
                self._my_sp_confirm_counts[my_norm_only] > 0,
                self._my_sp_confirm_counts[my_norm_only] - 1,
                0,
            )
            # Leaving the team resets the counter, except above a lit special where periodic
            # flame bursts (2~4 frames) only leak it (-2) so a real special still latches.
            self._my_sp_confirm_counts[~is_my_team & ~below_sp] = 0
            leak = ~is_my_team & below_sp
            self._my_sp_confirm_counts[leak] = np.maximum(
                self._my_sp_confirm_counts[leak].astype(np.int16) - 2, 0
            ).astype(np.uint8)
            cand = (
                (self._my_sp_confirm_counts >= my_thr)
                & (self.persistent_special != my_sp_v)
                & (~self.wall_mask)
                & allow_my
            )
            relatch = cand & known_my
            new = self._select_new_latches(cand & (~known_my), self._my_sp_confirm_counts, my_quota)

            # Non-same-team-flame strong-rim self-healing: recover any real MY_SPECIAL that was
            # previously missed/poisoned into prev_turn_board (including MY_SPECIAL sitting above
            # an ENEMY_SPECIAL, whose cyan flame never mimics orange MY_SPECIAL) without consuming
            # the current turn's new-special quota.
            strong_my = is_my_sp & self._last_strong_my_sp & (~below_my_sp) & (~self.wall_mask)
            self._my_sp_heal_counts[strong_my] = np.minimum(
                self._my_sp_heal_counts[strong_my] + 1, 255
            )
            my_heal_decay = is_my_team & (~strong_my) & (~below_my_sp)
            self._my_sp_heal_counts[my_heal_decay] = np.where(
                self._my_sp_heal_counts[my_heal_decay] > 0,
                self._my_sp_heal_counts[my_heal_decay] - 1,
                0,
            )
            self._my_sp_heal_counts[(~is_my_team) | below_my_sp] = 0
            heal_my = (
                (self._my_sp_heal_counts >= heal_frames)
                & (self.persistent_special != my_sp_v)
                & (~self.wall_mask)
                & (~below_my_sp)
            )

            self.persistent_special[relatch | new | heal_my] = my_sp_v
            self._new_my_latched_this_turn += int(np.count_nonzero(new))
        else:
            self._my_sp_confirm_counts.fill(0)
            self._my_sp_heal_counts.fill(0)

        new_en_sp_cnt = int(np.count_nonzero(is_enemy_sp & (self.persistent_special != en_sp_v)))
        if new_en_sp_cnt < self._mass_guard_limit(is_en_team):
            # Leaky-integrator debounce (+1 on ENEMY_SPECIAL, -1 on ENEMY_NORMAL, 0 on leaving team)
            self._en_sp_confirm_counts[is_enemy_sp] = np.minimum(
                self._en_sp_confirm_counts[is_enemy_sp] + 1, 255
            )
            en_norm_only = is_en_team & (~is_enemy_sp)
            self._en_sp_confirm_counts[en_norm_only] = np.where(
                self._en_sp_confirm_counts[en_norm_only] > 0,
                self._en_sp_confirm_counts[en_norm_only] - 1,
                0,
            )
            self._en_sp_confirm_counts[~is_en_team & ~below_sp] = 0
            leak = ~is_en_team & below_sp
            self._en_sp_confirm_counts[leak] = np.maximum(
                self._en_sp_confirm_counts[leak].astype(np.int16) - 2, 0
            ).astype(np.uint8)
            cand = (
                (self._en_sp_confirm_counts >= en_thr)
                & (self.persistent_special != en_sp_v)
                & (~self.wall_mask)
                & allow_en
            )
            relatch = cand & known_en
            new = self._select_new_latches(cand & (~known_en), self._en_sp_confirm_counts, en_quota)

            strong_en = is_enemy_sp & self._last_strong_en_sp & (~below_en_sp) & (~self.wall_mask)
            self._en_sp_heal_counts[strong_en] = np.minimum(
                self._en_sp_heal_counts[strong_en] + 1, 255
            )
            en_heal_decay = is_en_team & (~strong_en) & (~below_en_sp)
            self._en_sp_heal_counts[en_heal_decay] = np.where(
                self._en_sp_heal_counts[en_heal_decay] > 0,
                self._en_sp_heal_counts[en_heal_decay] - 1,
                0,
            )
            self._en_sp_heal_counts[(~is_en_team) | below_en_sp] = 0
            heal_en = (
                (self._en_sp_heal_counts >= heal_frames)
                & (self.persistent_special != en_sp_v)
                & (~self.wall_mask)
                & (~below_en_sp)
            )

            self.persistent_special[relatch | new | heal_en] = en_sp_v
            self._new_en_latched_this_turn += int(np.count_nonzero(new))
        else:
            self._en_sp_confirm_counts.fill(0)
            self._en_sp_heal_counts.fill(0)

        # Static wall cells can never be persistent special
        self.persistent_special[self.wall_mask] = 0

        board = raw_eff.copy()
        keep_mask = np.zeros_like(below_sp)
        # Check existing latched special cells
        latched_mask = self.persistent_special != 0
        if np.any(latched_mask):
            # Same-team color consistency: MY_SPECIAL only holds on MY_* tiles;
            # ENEMY_SPECIAL only holds on ENEMY_* tiles. Otherwise (collision WALL, EMPTY,
            # or overwritten by opposite team) increment clear counter -> clear after N frames.
            still_consistent = (
                ((self.persistent_special == my_sp_v) & is_my_team)
                | ((self.persistent_special == en_sp_v) & is_en_team)
            )
            invalidated = latched_mask & (~still_consistent)
            self._wall_confirm_counts[invalidated] = np.minimum(
                self._wall_confirm_counts[invalidated] + 1, 255
            )
            self._wall_confirm_counts[~invalidated] = 0

            # Game rule: special tiles can never be overwritten (not even by Special Attacks),
            # and collision-to-wall only happens on the turn the tile is placed. So a special
            # that already existed at the previous turn boundary (or that sits in the flame
            # path of a lit special below) is only cleared after a long, uninterrupted
            # inconsistent streak -- 2~4 frame flame bursts (white peak / orange flame over an
            # enemy special) can never un-latch it.
            if prev is not None:
                established = prev == self.persistent_special
            else:
                established = np.zeros_like(below_sp)
            clear_thr = np.where(established | below_sp, persist_clear_frames, wall_clear_frames)
            cleared = invalidated & (self._wall_confirm_counts >= clear_thr)
            self.persistent_special[cleared] = 0
            self._wall_confirm_counts[cleared] = 0

            # Rule 3: Display the latched special type for as long as it stays latched
            # (immune to pulse / flame bursts while the clear counter is still running)
            keep_mask = self.persistent_special != 0
            board[keep_mask] = self.persistent_special[keep_mask]

        # C. Display hold: an unlatched special reading (flame flicker / not yet confirmed) is
        # shown as the last directly-observed non-empty tile (MY_*, ENEMY_*, or collision WALL),
        # falling back to the same-team normal tile only if the cell was previously EMPTY.
        if self._hide_unlatched_specials:
            unl = np.isin(board, (my_sp_v, en_sp_v)) & (~keep_mask)
            if np.any(unl):
                team_normal = np.where(board == my_sp_v, my_n_v, en_n_v).astype(np.uint8)
                hold = np.where(last != empty_v, last, team_normal)
                board[unl] = hold[unl]
        else:
            unl = np.zeros_like(below_sp)

        # Track whether any eligible unlatched special is actively confirming (so AutoPilot
        # waits up to latch_above frames instead of firing onto a newly-placed stacked special).
        my_can_latch = (my_quota is None) or (my_quota > 0)
        en_can_latch = (en_quota is None) or (en_quota > 0)
        my_confirming = (is_my_sp & (self._my_sp_confirm_counts > 0)) | (
            self._my_sp_confirm_counts >= 2
        )
        my_healing = (
            (self._my_sp_heal_counts >= 3)
            & (self.persistent_special != my_sp_v)
            & (~below_my_sp)
        )
        pending_my = bool(
            np.any(
                (~self.wall_mask)
                & (self.persistent_special != my_sp_v)
                & ((my_can_latch & allow_my & my_confirming) | my_healing)
            )
        )
        en_confirming = (is_enemy_sp & (self._en_sp_confirm_counts > 0)) | (
            self._en_sp_confirm_counts >= 2
        )
        en_healing = (
            (self._en_sp_heal_counts >= 3)
            & (self.persistent_special != en_sp_v)
            & (~below_en_sp)
        )
        pending_en = bool(
            np.any(
                (~self.wall_mask)
                & (self.persistent_special != en_sp_v)
                & ((en_can_latch & allow_en & en_confirming) | en_healing)
            )
        )
        self._pending_special_latch = pending_my or pending_en or (self._turn_candidate_frames > 0)

        # Record directly-observed values only (held cells keep their previous observation)
        observed = ~unl & ~flame_wall
        self._obs_board[observed] = board[observed]
        return board
