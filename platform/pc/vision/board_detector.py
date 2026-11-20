"""27x27 Board color classifier with static wall_mask and persistent_special lifecycle (V2-02 §4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from protocol import BOARD_MAX_SIZE, BoardCell, GamePhase
from vision.color_utils import bgr_to_lab, classify_lab_nearest, sample_points_mean_bgr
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
        # Clean board Lab snapshots latched in PHASE_TURN_HAND (no preview ghost)
        self.clean_board_lab: Optional[np.ndarray] = None
        # Dimmed clean board Lab snapshot latched while special_active==1 in PHASE_TURN_HAND
        self.clean_special_board_lab: Optional[np.ndarray] = None
        self.last_clean_board: np.ndarray = np.full(
            (BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8
        )

    def reset_match_state(self) -> None:
        """Force-clear persistent_special and clean board snapshot (V2-02 §4.2 rule 1)."""
        self.persistent_special.fill(0)
        self._my_sp_confirm_counts.fill(0)
        self._en_sp_confirm_counts.fill(0)
        self._wall_confirm_counts.fill(0)
        self.clean_board_lab = None
        self.clean_special_board_lab = None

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

            def _cls_probe(fx: float, fy: float) -> np.ndarray:
                lab = bgr_to_lab(
                    sample_points_mean_bgr(
                        frame_bgr, self.grid_xs + fx * sx, self.grid_ys + fy * sy, radius=1
                    )
                )
                c, _ = classify_lab_nearest(lab, self.palette_lab, weights=w)
                return c

            cls_ids = _cls_probe(0.0, -0.35)
            cls_ids[self.wall_mask] = int(BoardCell.WALL)

            c_ml = _cls_probe(-0.35, 0.05)
            c_mr = _cls_probe(0.35, 0.05)
            c_ll = _cls_probe(-0.35, 0.25)
            c_lr = _cls_probe(0.35, 0.25)

            ms_votes = (
                (c_ml == int(BoardCell.MY_SPECIAL)).astype(np.uint8)
                + (c_mr == int(BoardCell.MY_SPECIAL)).astype(np.uint8)
                + (c_ll == int(BoardCell.MY_SPECIAL)).astype(np.uint8)
                + (c_lr == int(BoardCell.MY_SPECIAL)).astype(np.uint8)
            )
            # Flaming MY_SPECIAL: top edge is occluded by yellow flame (MY_NORMAL),
            # while >= 3 of the 4 side/lower bevel rims preserve orange MY_SPECIAL.
            cls_ids[(cls_ids == int(BoardCell.MY_NORMAL)) & (ms_votes >= 3)] = int(
                BoardCell.MY_SPECIAL
            )

            # Flaming ENEMY_SPECIAL white-peak recovery on non-static-wall tiles:
            # A flaming ENEMY_SPECIAL's top edge is bright cyan (ENEMY_SPECIAL) or, at peak
            # white flame, flashes white (WALL / MY_NORMAL) -- never dark blue (ENEMY_NORMAL).
            # Excluding ENEMY_NORMAL prevents a blue tile sitting above a flaming ENEMY_SPECIAL
            # from being misclassified when cyan flames lick its ML/MR rims.
            es_mid = (c_ml == int(BoardCell.ENEMY_SPECIAL)) & (
                c_mr == int(BoardCell.ENEMY_SPECIAL)
            )
            en_rec_mask = (
                (~self.wall_mask)
                & ((cls_ids == int(BoardCell.WALL)) | (cls_ids == int(BoardCell.MY_NORMAL)))
                & es_mid
            )
            cls_ids[en_rec_mask] = int(BoardCell.ENEMY_SPECIAL)
            dyn_wall = (cls_ids == int(BoardCell.WALL)) & (~self.wall_mask)
            if np.any(dyn_wall):
                cls_ids[dyn_wall & (ms_votes >= 3)] = int(BoardCell.MY_SPECIAL)
            return cls_ids

        cls_ids, _ = classify_lab_nearest(
            board_lab, self.palette_lab, weights=self.cfg.lab_weights
        )
        # Static walls are always CELL_WALL regardless of color
        cls_ids[self.wall_mask] = int(BoardCell.WALL)
        return cls_ids

    def update(
        self,
        frame_bgr: np.ndarray,
        phase: GamePhase,
        turn_left: int,
        allow_clean_latch: bool = True,
        latch_special_clean: bool = False,
    ) -> BoardDetectionResult:
        """Process one frame: classify board, maintain persistent_special, and latch clean_board."""
        # Rule 1 (V2-02 §4.2): Force-clear persistent_special on match start / end / turn 12
        if phase in (GamePhase.MULLIGAN, GamePhase.RESULT_SKIP) or turn_left == 12:
            self.persistent_special.fill(0)
            self._my_sp_confirm_counts.fill(0)
            self._en_sp_confirm_counts.fill(0)
            self._wall_confirm_counts.fill(0)

        board_lab = self.sample_board_lab(frame_bgr)
        raw_board = self.classify_raw(board_lab, frame_bgr=frame_bgr)
        preview_lab = self.sample_preview_lab(frame_bgr)

        if phase == GamePhase.TURN_HAND:
            if allow_clean_latch:
                # Update persistent_special & normal clean_board only from un-dimmed clean frames
                final_board = self._apply_persistent_special(raw_board)
                self.clean_board_lab = preview_lab.copy()
                self.clean_special_board_lab = None
                self.last_clean_board = final_board.copy()
            else:
                if latch_special_clean:
                    # Capture dimmed clean board for Special Attack TURN_BOARD preview diffing
                    # without touching persistent_special or last_clean_board!
                    self.clean_special_board_lab = preview_lab.copy()
                final_board = (
                    self.last_clean_board.copy()
                    if self.clean_board_lab is not None
                    else self._apply_persistent_special(raw_board)
                )
        elif phase == GamePhase.TURN_BOARD:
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
        )

    def _apply_persistent_special(self, raw_board: np.ndarray) -> np.ndarray:
        """Apply V2-02 §4.2 rules 2 & 3 on a clean board frame with N-frame latch debounce."""
        board = raw_board.copy()
        latch_frames = max(1, int(self.cfg.special_latch_frames))
        wall_clear_frames = max(1, int(self.cfg.wall_clear_frames))

        is_my_sp = raw_board == int(BoardCell.MY_SPECIAL)
        is_enemy_sp = raw_board == int(BoardCell.ENEMY_SPECIAL)

        # Dimmed-frame mass-glitch guard: in Tableturf each card adds at most 1 special cell
        # per turn. If >= 6 unlatched cells suddenly classify as MY_SPECIAL in one frame
        # (e.g., transient board dimming), skip latching so MY_NORMAL tiles can never be poisoned.
        is_my_team = np.isin(raw_board, _MY_TEAM_CELLS)
        is_en_team = np.isin(raw_board, _ENEMY_TEAM_CELLS)

        new_my_sp_cnt = int(np.count_nonzero(is_my_sp & (self.persistent_special != int(BoardCell.MY_SPECIAL))))
        if new_my_sp_cnt < 6:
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
            self._my_sp_confirm_counts[~is_my_team] = 0
            self.persistent_special[self._my_sp_confirm_counts >= latch_frames] = int(
                BoardCell.MY_SPECIAL
            )
        else:
            self._my_sp_confirm_counts.fill(0)

        new_en_sp_cnt = int(np.count_nonzero(is_enemy_sp & (self.persistent_special != int(BoardCell.ENEMY_SPECIAL))))
        if new_en_sp_cnt < 6:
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
            self._en_sp_confirm_counts[~is_en_team] = 0
            self.persistent_special[self._en_sp_confirm_counts >= latch_frames] = int(
                BoardCell.ENEMY_SPECIAL
            )
        else:
            self._en_sp_confirm_counts.fill(0)

        # Static wall cells can never be persistent special
        self.persistent_special[self.wall_mask] = 0

        # Check existing latched special cells
        latched_mask = self.persistent_special != 0
        if np.any(latched_mask):
            # Same-team color consistency: MY_SPECIAL only holds on MY_* tiles;
            # ENEMY_SPECIAL only holds on ENEMY_* tiles. Otherwise (collision WALL, EMPTY,
            # or overwritten by opposite team) increment clear counter -> clear after N frames.
            still_consistent = (
                ((self.persistent_special == int(BoardCell.MY_SPECIAL)) & is_my_team)
                | ((self.persistent_special == int(BoardCell.ENEMY_SPECIAL)) & is_en_team)
            )
            invalidated = latched_mask & (~still_consistent)
            self._wall_confirm_counts[invalidated] = np.minimum(
                self._wall_confirm_counts[invalidated] + 1, 255
            )
            self._wall_confirm_counts[~invalidated] = 0

            cleared = invalidated & (self._wall_confirm_counts >= wall_clear_frames)
            self.persistent_special[cleared] = 0
            self._wall_confirm_counts[cleared] = 0

            # Rule 3: Preserve latched special type while same-team chromatic (immune to pulse)
            keep_mask = (self.persistent_special != 0) & still_consistent
            board[keep_mask] = self.persistent_special[keep_mask]

        return board
