"""Multi-point anchor pixel game phase detector with N-frame debounce (V2-02 §3)."""

from __future__ import annotations

from typing import List

import numpy as np

from protocol import GamePhase
from vision.color_utils import bgr_to_lab, lab_distance, sample_patch_mean_bgr
from vision.config import AnchorCheck, PhaseAnchorConfig


class PhaseDetector:
    """Detects GamePhase using fixed UI anchor pixels + consecutive-frame debounce."""

    def __init__(self, config: PhaseAnchorConfig) -> None:
        self.config = config
        self._stable_phase: GamePhase = GamePhase.IDLE_OR_LOADING
        self._candidate_phase: GamePhase = GamePhase.IDLE_OR_LOADING
        self._candidate_count: int = 0

    def reset(self) -> None:
        self._stable_phase = GamePhase.IDLE_OR_LOADING
        self._candidate_phase = GamePhase.IDLE_OR_LOADING
        self._candidate_count = 0

    @staticmethod
    def _matches_anchors(frame_bgr: np.ndarray, anchors: List[AnchorCheck]) -> bool:
        if not anchors:
            return False
        for anchor in anchors:
            x, y = anchor.xy
            mean_bgr = sample_patch_mean_bgr(frame_bgr, x, y, radius=anchor.sample_radius)
            sample_lab = bgr_to_lab(mean_bgr)
            target_lab = np.asarray(anchor.target_lab, dtype=np.float32)
            dist = float(lab_distance(sample_lab, target_lab))
            if dist > anchor.tolerance:
                return False
        return True

    def detect_raw(self, frame_bgr: np.ndarray) -> GamePhase:
        """Evaluate raw (undebounced) GamePhase for a single frame."""
        # Priority order: modal screens first, then active turn states
        if self._matches_anchors(frame_bgr, self.config.mulligan):
            return GamePhase.MULLIGAN
        if self._matches_anchors(frame_bgr, self.config.result_skip):
            return GamePhase.RESULT_SKIP
        if self._matches_anchors(frame_bgr, self.config.turn_board):
            return GamePhase.TURN_BOARD
        if self._matches_anchors(frame_bgr, self.config.turn_hand):
            return GamePhase.TURN_HAND
        return GamePhase.IDLE_OR_LOADING

    def update_with_raw(self, raw: GamePhase) -> GamePhase:
        """Advance debounce state machine with a pre-computed raw GamePhase."""
        if raw == self._candidate_phase:
            self._candidate_count += 1
        else:
            self._candidate_phase = raw
            self._candidate_count = 1

        debounce = max(1, int(self.config.debounce_frames))
        if self._candidate_count >= debounce:
            self._stable_phase = self._candidate_phase

        return self._stable_phase

    def update(self, frame_bgr: np.ndarray) -> GamePhase:
        """Update with a new frame and return the debounced GamePhase."""
        return self.update_with_raw(self.detect_raw(frame_bgr))

    @property
    def current_phase(self) -> GamePhase:
        return self._stable_phase
