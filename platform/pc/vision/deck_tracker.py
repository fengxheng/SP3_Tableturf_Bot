"""Per-match deck card tracker & enemy SP estimator (V2-05 L1).

Tracks:
1. Enemy SP (`0..30`, or `DECK_UNKNOWN = 0xFF` when joined mid-match) via turn transitions:
   - +1 per newly 8-neighbor-filled ENEMY_SPECIAL coordinate
   - +1 on enemy Pass (0 new enemy cells and 0 new collision walls)
   - Estimated SP deduction when enemy overwrites MY_NORMAL tiles via Special Attack
2. Session 15-card deck auto-learning:
   - Records cards drawn across settled TURN_HAND turns (ignoring Mulligan redraws)
   - Once all 15 unique cards are observed (or supplied via `set_known_deck`), populates
     `has_1cell_card`, `has_2cell_card`, and `rem_big_cards` from unseen remaining cards
   - Automatically invalidates cached session deck if an unexpected card is drawn.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Set, Tuple

import numpy as np

from protocol import (
    BOARD_MAX_SIZE,
    DECK_UNKNOWN,
    BoardCell,
    CardCell,
    DeckSummary,
    GamePhase,
    HandCardInfo,
)

CardSig = Tuple[int, int, Tuple[int, int, Tuple[int, ...]]]


def card_signature(card: HandCardInfo) -> Optional[CardSig]:
    """Return a rotation-invariant canonical signature for a valid HandCardInfo."""
    if not card.valid or card.cell_count <= 0:
        return None
    nz = np.argwhere(card.grid != int(CardCell.EMPTY))
    if len(nz) == 0:
        return None
    r0, c0 = nz.min(axis=0)
    r1, c1 = nz.max(axis=0)
    sub = card.grid[r0 : r1 + 1, c0 : c1 + 1]
    forms = []
    cur = sub
    for _ in range(4):
        forms.append((int(cur.shape[0]), int(cur.shape[1]), tuple(int(v) for v in cur.ravel())))
        cur = np.rot90(cur)
    return (int(card.cell_count), int(card.sp_cost), min(forms))


def _estimate_sp_cost_from_cells(new_enemy_cells: int) -> int:
    if new_enemy_cells <= 3:
        return 1
    if new_enemy_cells <= 5:
        return 2
    if new_enemy_cells <= 8:
        return 3
    if new_enemy_cells <= 11:
        return 4
    if new_enemy_cells <= 14:
        return 5
    return 6


def _is_8nb_filled(board: np.ndarray, r: int, c: int) -> bool:
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if 0 <= nr < BOARD_MAX_SIZE and 0 <= nc < BOARD_MAX_SIZE:
                if int(board[nr, nc]) == int(BoardCell.EMPTY):
                    return False
    return True


class MatchDeckTracker:
    """Stateful per-match tracker for DeckSummary (1/2-cell, rem_big_cards, enemy_sp)."""

    def __init__(
        self,
        known_deck: Optional[Sequence[HandCardInfo]] = None,
        turn_debounce_frames: int = 1,
    ) -> None:
        self._turn_debounce_frames: int = max(1, int(turn_debounce_frames))
        self._learned_deck: Optional[Dict[CardSig, int]] = None
        if known_deck is not None:
            self.set_known_deck(known_deck)
        self.reset_match()

    def set_known_deck(self, cards: Sequence[HandCardInfo]) -> None:
        """Register an explicit 15-card deck for exact remaining-deck tracking."""
        learned: Dict[CardSig, int] = {}
        for card in cards:
            sig = card_signature(card)
            if sig is not None:
                learned[sig] = int(card.cell_count)
        self._learned_deck = learned if learned else None

    def reset_session(self) -> None:
        """Clear both per-match state and learned 15-card session deck."""
        self._learned_deck = None
        self.reset_match()

    def reset_match(self) -> None:
        """Reset per-match state while retaining any learned 15-card session deck."""
        self._first_seen_turn: Optional[int] = None
        self._prev_turn: Optional[int] = None
        self._turn_cand: Optional[int] = None
        self._turn_cand_frames: int = 0
        self._last_hand_turn: Optional[int] = None
        self._prev_board: Optional[np.ndarray] = None
        self._prev_hand_sigs: list[Optional[CardSig]] = [None, None, None, None]
        self._enemy_sp: Optional[int] = None
        self._enemy_activated_coords: Set[Tuple[int, int]] = set()
        self._match_seen_cards: Dict[CardSig, int] = {}

    @property
    def enemy_sp(self) -> int:
        return DECK_UNKNOWN if self._enemy_sp is None else int(self._enemy_sp)

    @property
    def learned_deck_size(self) -> int:
        return len(self._learned_deck) if self._learned_deck is not None else 0

    @property
    def seen_cards_count(self) -> int:
        return len(self._match_seen_cards)

    def _scan_new_enemy_sp_activations(self, board: np.ndarray) -> int:
        added = 0
        rs, cs = np.where(board == int(BoardCell.ENEMY_SPECIAL))
        for r_i, c_i in zip(rs, cs):
            coord = (int(r_i), int(c_i))
            if coord not in self._enemy_activated_coords and _is_8nb_filled(board, coord[0], coord[1]):
                self._enemy_activated_coords.add(coord)
                added += 1
        return added

    def _record_settled_hand(self, hand: Sequence[HandCardInfo], turn_left: int) -> None:
        if self._last_hand_turn == turn_left:
            return
        cur_sigs = [card_signature(c) for c in hand[:4]]
        for idx, sig in enumerate(cur_sigs):
            if sig is None:
                continue
            # Detect deck switch if an unseen signature appears outside a known 15-card deck
            if self._learned_deck is not None and sig not in self._learned_deck:
                self._learned_deck = None
            if self._last_hand_turn is None or sig != self._prev_hand_sigs[idx]:
                self._match_seen_cards[sig] = int(hand[idx].cell_count)
        self._prev_hand_sigs = cur_sigs
        self._last_hand_turn = turn_left

        # Once all 15 unique cards are observed in a full match, cache for future matches
        if self._learned_deck is None and self._first_seen_turn is not None and self._first_seen_turn >= 12:
            if len(self._match_seen_cards) == 15:
                self._learned_deck = dict(self._match_seen_cards)

    def build_summary(self) -> DeckSummary:
        if self._learned_deck is not None:
            rem_cells = [
                cc for sig, cc in self._learned_deck.items()
                if sig not in self._match_seen_cards
            ]
            has_1 = 1 if any(cc == 1 for cc in rem_cells) else 0
            has_2 = 1 if any(cc == 2 for cc in rem_cells) else 0
            rem_big = min(254, sum(1 for cc in rem_cells if cc >= 10))
        else:
            has_1 = DECK_UNKNOWN
            has_2 = DECK_UNKNOWN
            rem_big = DECK_UNKNOWN

        esp = DECK_UNKNOWN if self._enemy_sp is None else min(30, max(0, int(self._enemy_sp)))
        return DeckSummary(
            has_1cell_card=has_1,
            has_2cell_card=has_2,
            rem_big_cards=rem_big,
            enemy_sp=esp,
        )

    def update(
        self,
        *,
        board: np.ndarray,
        hand: Sequence[HandCardInfo],
        phase: GamePhase,
        turn_left: int,
        hand_latched: bool = True,
        clean_board_ready: bool = True,
        observed_enemy_sp: Optional[int] = None,
    ) -> DeckSummary:
        """Advance tracker on the latest extracted state and return a fresh DeckSummary."""
        if phase == GamePhase.MULLIGAN:
            if self._last_hand_turn is not None or self._prev_board is not None:
                self.reset_match()
            self._first_seen_turn = 12
            self._enemy_sp = 0
            return self.build_summary()

        if phase != GamePhase.TURN_HAND or not (1 <= int(turn_left) <= 12):
            return self.build_summary()

        # Detect fresh match restart directly at Turn 12 without observing Mulligan
        if int(turn_left) == 12 and self._prev_turn is not None and self._prev_turn < 12:
            self.reset_match()

        if not (hand_latched and clean_board_ready):
            return self.build_summary()

        t = int(turn_left)
        if self._prev_turn is None:
            if self._first_seen_turn is None:
                self._first_seen_turn = t
            self._prev_turn = t
            self._prev_board = board.copy()
            initial_act = self._scan_new_enemy_sp_activations(board)
            if t >= 12:
                self._enemy_sp = initial_act
            elif t == 11:
                self._enemy_sp = min(5, initial_act)
            else:
                # Joined mid-match: cannot know enemy SP spent/passed prior to joining
                self._enemy_sp = None
            if observed_enemy_sp is not None:
                self._enemy_sp = min(30, max(0, int(observed_enemy_sp)))
            self._record_settled_hand(hand, t)
            return self.build_summary()

        if t < self._prev_turn:
            if self._turn_cand != t:
                self._turn_cand = t
                self._turn_cand_frames = 1
            else:
                self._turn_cand_frames += 1

            if self._turn_cand_frames < self._turn_debounce_frames:
                if observed_enemy_sp is not None:
                    self._enemy_sp = min(30, max(0, int(observed_enemy_sp)))
                return self.build_summary()

            self._turn_cand = None
            self._turn_cand_frames = 0

            # Settled turn transition: resolve enemy Pass / SP Attack / newly activated SP
            if self._prev_board is not None and self._enemy_sp is not None:
                en_mask_prev = (self._prev_board == int(BoardCell.ENEMY_NORMAL)) | (
                    self._prev_board == int(BoardCell.ENEMY_SPECIAL)
                )
                en_mask_cur = (board == int(BoardCell.ENEMY_NORMAL)) | (
                    board == int(BoardCell.ENEMY_SPECIAL)
                )
                new_en_cells = int(np.count_nonzero(en_mask_cur & (~en_mask_prev)))
                en_overwrote_my = int(
                    np.count_nonzero(en_mask_cur & (self._prev_board == int(BoardCell.MY_NORMAL)))
                )
                new_clash_walls = int(
                    np.count_nonzero(
                        (board == int(BoardCell.WALL))
                        & (self._prev_board == int(BoardCell.EMPTY))
                    )
                )

                if new_en_cells == 0 and new_clash_walls == 0:
                    self._enemy_sp = min(30, self._enemy_sp + 1)
                elif en_overwrote_my > 0:
                    est_cost = min(self._enemy_sp, _estimate_sp_cost_from_cells(new_en_cells))
                    self._enemy_sp = max(0, self._enemy_sp - est_cost)

            added_sp = self._scan_new_enemy_sp_activations(board)
            if self._enemy_sp is not None and added_sp > 0:
                self._enemy_sp = min(30, self._enemy_sp + added_sp)

            self._prev_board = board.copy()
            self._prev_turn = t
        else:
            self._turn_cand = None
            self._turn_cand_frames = 0
            # Same turn (e.g. delayed 15-frame ENEMY_SPECIAL latch completing on frame >=5)
            added_sp = self._scan_new_enemy_sp_activations(board)
            if self._enemy_sp is not None and added_sp > 0:
                self._enemy_sp = min(30, self._enemy_sp + added_sp)

        if observed_enemy_sp is not None:
            self._enemy_sp = min(30, max(0, int(observed_enemy_sp)))

        self._record_settled_hand(hand, t)
        return self.build_summary()
