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

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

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
from py_bridge import (
    AIEnemyMode,
    AINpcStyle,
    EnemyDeckBelief,
    MatchContext,
    OwnDeckContext,
    SearchBudget,
    TT_ROM_CARD_COUNT,
    TT_ROM_CARD_INVALID,
    TT_ROM_MIRROR_NPC_IDX,
    TT_ROM_NPC_COUNT,
    TT_ROM_NPC_UNKNOWN,
)
from vision.stage_catalog import DEFAULT_OFFICIAL_DB_PATH, StageCatalog, get_default_stage_catalog

CardSig = Tuple[int, int, Tuple[int, int, Tuple[int, ...]]]
PatternOnlySig = Tuple[int, Tuple[int, int, Tuple[int, ...]]]
RelShapeKey = Tuple[FrozenSet[Tuple[int, int]], Optional[Tuple[int, int]]]


@dataclass(frozen=True)
class _RomCardMeta:
    rom_idx: int
    card_number: int
    sp_cost: int
    cell_count: int
    reach: int
    has_sp: bool
    hand_sig: CardSig
    rot_shapes: Tuple[RelShapeKey, ...]


@dataclass(frozen=True)
class _RomCatalogTables:
    cards: Tuple[_RomCardMeta, ...]
    exact_sig_to_idx: Dict[CardSig, int]
    pattern_sig_to_idx: Dict[PatternOnlySig, int]
    npc_decks: Tuple[Tuple[int, ...], ...]
    npc_styles: Tuple[int, ...]


_AI_TYPE_STYLE_MAP: Dict[str, int] = {
    "Balance": int(AINpcStyle.BALANCE),
    "Aggressive": int(AINpcStyle.AGGRESSIVE),
    "AccumulateSpecial": int(AINpcStyle.ACCUMULATE_SPECIAL),
}


def _canonical_forms_from_grid(grid: np.ndarray) -> Tuple[int, Tuple[int, int, Tuple[int, ...]]]:
    nz = np.argwhere(grid != int(CardCell.EMPTY))
    if len(nz) == 0:
        return 0, (0, 0, ())
    r0, c0 = nz.min(axis=0)
    r1, c1 = nz.max(axis=0)
    sub = grid[r0 : r1 + 1, c0 : c1 + 1]
    forms = []
    cur = sub
    for _ in range(4):
        forms.append((int(cur.shape[0]), int(cur.shape[1]), tuple(int(v) for v in cur.ravel())))
        cur = np.rot90(cur)
    return int(len(nz)), min(forms)


def _rotation_rel_shapes_from_grid(grid: np.ndarray) -> Tuple[RelShapeKey, ...]:
    nz = np.argwhere(grid != int(CardCell.EMPTY))
    if len(nz) == 0:
        return ()
    r0, c0 = nz.min(axis=0)
    r1, c1 = nz.max(axis=0)
    sub = grid[r0 : r1 + 1, c0 : c1 + 1]
    out: List[RelShapeKey] = []
    seen: Set[RelShapeKey] = set()
    cur = sub
    for _ in range(4):
        pts = sorted((int(r), int(c)) for r, c in np.argwhere(cur != int(CardCell.EMPTY)))
        ar, ac = pts[0]
        rel_all = frozenset((r - ar, c - ac) for r, c in pts)
        sp_pts = np.argwhere(cur == int(CardCell.SPECIAL))
        rel_sp = (int(sp_pts[0][0]) - ar, int(sp_pts[0][1]) - ac) if len(sp_pts) == 1 else None
        key = (rel_all, rel_sp)
        if key not in seen:
            seen.add(key)
            out.append(key)
        cur = np.rot90(cur)
    return tuple(out)


@lru_cache(maxsize=1)
def _load_rom_catalog_tables(db_path: str = str(DEFAULT_OFFICIAL_DB_PATH)) -> _RomCatalogTables:
    raw = json.loads(Path(db_path).read_text(encoding="utf-8"))
    raw_cards = sorted(raw["cards"], key=lambda c: int(c["number"]))
    if len(raw_cards) != TT_ROM_CARD_COUNT:
        raise ValueError(f"Expected {TT_ROM_CARD_COUNT} official cards, got {len(raw_cards)}")

    cards_meta: List[_RomCardMeta] = []
    exact_sig_to_idx: Dict[CardSig, int] = {}
    pattern_sig_to_idx: Dict[PatternOnlySig, int] = {}
    ambiguous_patterns: Set[PatternOnlySig] = set()

    for idx, c in enumerate(raw_cards):
        grid = np.zeros((8, 8), dtype=np.uint8)
        for r, row in enumerate(c["pattern"]):
            for col, ch in enumerate(row):
                if ch == "#":
                    grid[r, col] = int(CardCell.NORMAL)
                elif ch == "S":
                    grid[r, col] = int(CardCell.SPECIAL)
        sp_cost = int(c["sp_cost"])
        cell_count = int(c["cell_count"])
        reach = int(c["reach"])
        card_number = int(c["number"])
        cnt, pat = _canonical_forms_from_grid(grid)
        if cnt != cell_count:
            raise ValueError(f"Card #{card_number} cell count mismatch: {cnt} != {cell_count}")
        hsig: CardSig = (cell_count, sp_cost, pat)
        psig: PatternOnlySig = (cell_count, pat)
        exact_sig_to_idx[hsig] = idx
        if psig in pattern_sig_to_idx:
            ambiguous_patterns.add(psig)
        else:
            pattern_sig_to_idx[psig] = idx
        cards_meta.append(
            _RomCardMeta(
                rom_idx=idx,
                card_number=card_number,
                sp_cost=sp_cost,
                cell_count=cell_count,
                reach=reach,
                has_sp=any(ch == "S" for row in c["pattern"] for ch in row),
                hand_sig=hsig,
                rot_shapes=_rotation_rel_shapes_from_grid(grid),
            )
        )

    for psig in ambiguous_patterns:
        pattern_sig_to_idx.pop(psig, None)

    preset_decks = raw.get("preset_decks", {})
    raw_npcs = sorted(raw["npcs"], key=lambda n: int(n["order"]))
    if len(raw_npcs) != TT_ROM_NPC_COUNT:
        raise ValueError(f"Expected {TT_ROM_NPC_COUNT} official NPCs, got {len(raw_npcs)}")

    npc_decks: List[Tuple[int, ...]] = []
    npc_styles: List[int] = []
    for n in raw_npcs:
        deck_id = str(n.get("lv3_deck", ""))
        nums = [int(x) - 1 for x in preset_decks[deck_id]]
        if len(nums) != 15:
            raise ValueError(f"NPC {n.get('code_name')} invalid deck length")
        npc_decks.append(tuple(nums))
        npc_styles.append(_AI_TYPE_STYLE_MAP.get(str(n.get("lv3_ai_type", "")), int(AINpcStyle.BALANCE)))

    return _RomCatalogTables(
        cards=tuple(cards_meta),
        exact_sig_to_idx=exact_sig_to_idx,
        pattern_sig_to_idx=pattern_sig_to_idx,
        npc_decks=tuple(npc_decks),
        npc_styles=tuple(npc_styles),
    )


def card_signature(card: HandCardInfo) -> Optional[CardSig]:
    """Return a rotation-invariant canonical signature for a valid HandCardInfo."""
    if not card.valid or card.cell_count <= 0:
        return None
    cnt, pat = _canonical_forms_from_grid(card.grid)
    if cnt <= 0:
        return None
    return (int(card.cell_count), int(card.sp_cost), pat)


def lookup_rom_card_index(card: HandCardInfo) -> Optional[int]:
    """Lookup 0-based official ROM card index (0..265) by canonical signature (+ pattern fallback)."""
    if not card.valid or card.cell_count <= 0:
        return None
    nz_cnt, pat = _canonical_forms_from_grid(card.grid)
    if nz_cnt <= 0 or nz_cnt != int(card.cell_count):
        return None
    tables = _load_rom_catalog_tables()
    exact_idx = tables.exact_sig_to_idx.get((int(card.cell_count), int(card.sp_cost), pat))
    if exact_idx is not None:
        return exact_idx
    return tables.pattern_sig_to_idx.get((int(card.cell_count), pat))


def resolve_live_enemy_identity(
    npc_name: Optional[str],
    *,
    enemy_mode_override: str = "auto",
    catalog: Optional[StageCatalog] = None,
) -> Tuple[int, int, int]:
    """Resolve opponent identity to (AIEnemyMode, 0-based official_npc_idx, AINpcStyle)."""
    if str(enemy_mode_override or "auto").strip().lower() == "passerby":
        return int(AIEnemyMode.UNKNOWN_PASSERBY), TT_ROM_NPC_UNKNOWN, int(AINpcStyle.BALANCE)
    name = (npc_name or "").strip()
    if not name:
        return int(AIEnemyMode.UNKNOWN_PASSERBY), TT_ROM_NPC_UNKNOWN, int(AINpcStyle.BALANCE)
    cat = catalog if catalog is not None else get_default_stage_catalog()
    one_based_idx = cat.npc_catalog_index(name)
    if one_based_idx is None or not (1 <= one_based_idx <= TT_ROM_NPC_COUNT):
        return int(AIEnemyMode.UNKNOWN_PASSERBY), TT_ROM_NPC_UNKNOWN, int(AINpcStyle.BALANCE)
    zero_based_idx = one_based_idx - 1
    tables = _load_rom_catalog_tables()
    style = tables.npc_styles[zero_based_idx]
    if zero_based_idx == TT_ROM_MIRROR_NPC_IDX:
        return int(AIEnemyMode.MIRROR), TT_ROM_MIRROR_NPC_IDX, style
    return int(AIEnemyMode.OFFICIAL_NPC), zero_based_idx, style


def sync_tracker_match_context(
    tracker: "MatchDeckTracker",
    *,
    deck_cards: Optional[Sequence[int]] = None,
    npc_name: Optional[str] = None,
    enemy_mode_override: str = "auto",
    catalog: Optional[StageCatalog] = None,
) -> None:
    """Shared live-runtime sync applying own 15-card roster & resolved opponent identity."""
    if deck_cards:
        tracker.set_known_deck_card_numbers(deck_cards)
    mode, npc_idx, style = resolve_live_enemy_identity(
        npc_name,
        enemy_mode_override=enemy_mode_override,
        catalog=catalog,
    )
    tracker.set_enemy_identity(mode, npc_idx, style)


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
    """Stateful per-match tracker for DeckSummary, ROM deck masks, and enemy beliefs."""

    def __init__(
        self,
        known_deck: Optional[Sequence[HandCardInfo]] = None,
        turn_debounce_frames: int = 1,
        known_deck_numbers: Optional[Sequence[int]] = None,
    ) -> None:
        self._turn_debounce_frames: int = max(1, int(turn_debounce_frames))
        self._learned_deck: Optional[Dict[CardSig, int]] = None
        self._own_rom_deck: Optional[Tuple[int, ...]] = None
        self._enemy_mode: int = int(AIEnemyMode.UNKNOWN_PASSERBY)
        self._enemy_npc_idx: int = TT_ROM_NPC_UNKNOWN
        self._enemy_ai_style_prior: int = int(AINpcStyle.BALANCE)
        if known_deck_numbers is not None:
            self.set_known_deck_card_numbers(known_deck_numbers)
        elif known_deck is not None:
            self.set_known_deck(known_deck)
        self.reset_match()

    def set_known_deck(self, cards: Sequence[HandCardInfo]) -> None:
        """Register an explicit 15-card deck for exact remaining-deck tracking."""
        learned: Dict[CardSig, int] = {}
        rom_indices: List[int] = []
        seen_rom: Set[int] = set()
        for card in cards:
            sig = card_signature(card)
            if sig is not None:
                learned[sig] = int(card.cell_count)
            r_idx = lookup_rom_card_index(card)
            if r_idx is not None and r_idx not in seen_rom:
                seen_rom.add(r_idx)
                rom_indices.append(r_idx)
        self._learned_deck = learned if learned else None
        self._own_rom_deck = tuple(rom_indices) if len(rom_indices) == 15 else None

    def set_known_deck_card_numbers(self, card_numbers: Optional[Sequence[int]]) -> None:
        """Register an explicit 15-card roster of official card numbers (1..266)."""
        if not card_numbers:
            self._own_rom_deck = None
            return
        nums = [int(x) for x in card_numbers]
        if len(nums) != 15 or len(set(nums)) != 15:
            raise ValueError(f"Expected 15 unique official card numbers, got {len(nums)}")
        tables = _load_rom_catalog_tables()
        rom_indices: List[int] = []
        learned: Dict[CardSig, int] = {}
        for num in nums:
            if not (1 <= num <= TT_ROM_CARD_COUNT):
                raise ValueError(f"Official card number {num} out of range 1..{TT_ROM_CARD_COUNT}")
            idx = num - 1
            rom_indices.append(idx)
            meta = tables.cards[idx]
            learned[meta.hand_sig] = meta.cell_count
        self._own_rom_deck = tuple(rom_indices)
        self._learned_deck = learned

    def set_enemy_identity(
        self,
        mode: int,
        official_npc_idx: int = TT_ROM_NPC_UNKNOWN,
        ai_style_prior: int = int(AINpcStyle.BALANCE),
    ) -> None:
        """Configure opponent identity (UNKNOWN_PASSERBY / OFFICIAL_NPC / MIRROR)."""
        norm_mode = int(mode)
        if norm_mode not in (
            int(AIEnemyMode.UNKNOWN_PASSERBY),
            int(AIEnemyMode.OFFICIAL_NPC),
            int(AIEnemyMode.MIRROR),
        ):
            raise ValueError(f"Invalid AIEnemyMode: {mode}")
        self._enemy_mode = norm_mode
        if norm_mode == int(AIEnemyMode.UNKNOWN_PASSERBY):
            self._enemy_npc_idx = TT_ROM_NPC_UNKNOWN
            self._enemy_ai_style_prior = int(ai_style_prior) & 0xFF
        else:
            npc_idx = int(official_npc_idx)
            if npc_idx != TT_ROM_NPC_UNKNOWN and not (0 <= npc_idx < TT_ROM_NPC_COUNT):
                raise ValueError(f"official_npc_idx {npc_idx} out of 0..{TT_ROM_NPC_COUNT - 1}")
            self._enemy_npc_idx = npc_idx
            if 0 <= npc_idx < TT_ROM_NPC_COUNT and ai_style_prior == int(AINpcStyle.BALANCE):
                tables = _load_rom_catalog_tables()
                self._enemy_ai_style_prior = tables.npc_styles[npc_idx]
            else:
                self._enemy_ai_style_prior = int(ai_style_prior) & 0xFF

    def reset_session(self) -> None:
        """Clear both per-match state and learned 15-card session deck."""
        self._learned_deck = None
        self._own_rom_deck = None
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
        self._seen_own_rom_indices: Set[int] = set()
        self._own_hand_mask: int = 0
        self._own_played_mask: int = 0
        self._enemy_played_mask: int = 0
        self._obs_turns: int = 0
        self._obs_total_cells: int = 0
        self._obs_heavy_12c_cnt: int = 0
        self._obs_micro_5c_cnt: int = 0
        self._obs_nosp_3sp_cnt: int = 0
        self._obs_max_reach: int = 0
        self._obs_sp_attacks_used: int = 0
        self._obs_aggression: int = 50

    @property
    def enemy_sp(self) -> int:
        return DECK_UNKNOWN if self._enemy_sp is None else int(self._enemy_sp)

    @property
    def learned_deck_size(self) -> int:
        return len(self._learned_deck) if self._learned_deck is not None else 0

    @property
    def seen_cards_count(self) -> int:
        return len(self._match_seen_cards)

    @property
    def enemy_played_mask(self) -> int:
        return int(self._enemy_played_mask)

    @property
    def enemy_mode(self) -> int:
        return int(self._enemy_mode)

    @property
    def enemy_npc_idx(self) -> int:
        return int(self._enemy_npc_idx)

    def belief_log_summary(self) -> str:
        """One-line belief snapshot for events.log (the final T1 enemy card is never diffed)."""
        own = len(self._own_rom_deck) if self._own_rom_deck is not None else 0
        crossed = bin(self._enemy_played_mask & 0x7FFF).count("1")
        return (
            f"enemy_mode={self._enemy_mode} npc_idx={self._enemy_npc_idx} "
            f"enemy_crossed={crossed} enemy_obs_turns={self._obs_turns} own_rom={own}/15"
        )

    def _active_enemy_rom_deck(self) -> Optional[Tuple[int, ...]]:
        tables = _load_rom_catalog_tables()
        if self._enemy_mode == int(AIEnemyMode.MIRROR):
            if self._own_rom_deck is not None:
                return self._own_rom_deck
            if 0 <= self._enemy_npc_idx < TT_ROM_NPC_COUNT:
                return tables.npc_decks[self._enemy_npc_idx]
            return None
        if self._enemy_mode == int(AIEnemyMode.OFFICIAL_NPC) and 0 <= self._enemy_npc_idx < TT_ROM_NPC_COUNT:
            if self._enemy_npc_idx == TT_ROM_MIRROR_NPC_IDX and self._own_rom_deck is not None:
                return self._own_rom_deck
            return tables.npc_decks[self._enemy_npc_idx]
        return None

    def _scan_new_enemy_sp_activations(self, board: np.ndarray) -> int:
        added = 0
        rs, cs = np.where(board == int(BoardCell.ENEMY_SPECIAL))
        for r_i, c_i in zip(rs, cs):
            coord = (int(r_i), int(c_i))
            if coord not in self._enemy_activated_coords and _is_8nb_filled(board, coord[0], coord[1]):
                self._enemy_activated_coords.add(coord)
                added += 1
        return added

    def _refresh_own_masks(self, cur_rom_indices: Sequence[Optional[int]]) -> None:
        if self._own_rom_deck is None:
            self._own_hand_mask = 0
            self._own_played_mask = 0
            return
        idx_to_slot = {rom_idx: slot for slot, rom_idx in enumerate(self._own_rom_deck)}
        hand_mask = 0
        for r_idx in cur_rom_indices:
            if r_idx is not None:
                slot = idx_to_slot.get(r_idx)
                if slot is not None:
                    hand_mask |= 1 << slot
        played_mask = 0
        for r_idx in self._seen_own_rom_indices:
            slot = idx_to_slot.get(r_idx)
            if slot is not None and ((hand_mask & (1 << slot)) == 0):
                played_mask |= 1 << slot
        self._own_hand_mask = hand_mask
        self._own_played_mask = played_mask

    def _record_settled_hand(self, hand: Sequence[HandCardInfo], turn_left: int) -> None:
        if self._last_hand_turn == turn_left:
            return
        cur_sigs = [card_signature(c) for c in hand[:4]]
        cur_rom = [lookup_rom_card_index(c) for c in hand[:4]]
        for idx, sig in enumerate(cur_sigs):
            if sig is None:
                continue
            r_idx = cur_rom[idx]
            if self._own_rom_deck is not None:
                # Ignore unrecognized/noisy frames (r_idx is None) so OCR glitches never drop ROM roster.
                if r_idx is not None and r_idx not in self._own_rom_deck:
                    self._own_rom_deck = None
                    self._learned_deck = None
            elif self._learned_deck is not None and sig not in self._learned_deck:
                self._learned_deck = None

            if self._last_hand_turn is None or sig != self._prev_hand_sigs[idx]:
                self._match_seen_cards[sig] = int(hand[idx].cell_count)
            if r_idx is not None:
                self._seen_own_rom_indices.add(r_idx)

        self._prev_hand_sigs = cur_sigs
        self._last_hand_turn = turn_left

        # Once all 15 unique cards are observed in a full match, cache for future matches.
        if self._learned_deck is None and self._first_seen_turn is not None and self._first_seen_turn >= 12:
            if len(self._match_seen_cards) == 15:
                self._learned_deck = dict(self._match_seen_cards)
                if len(self._seen_own_rom_indices) == 15:
                    self._own_rom_deck = tuple(sorted(self._seen_own_rom_indices))
        self._refresh_own_masks(cur_rom)

    def _match_unique_enemy_played_card(
        self,
        new_en_coords: Sequence[Tuple[int, int]],
        new_en_sp_coords: Sequence[Tuple[int, int]],
        *,
        en_overwrote_my: int,
        new_clash_walls: int,
        prev_enemy_sp: Optional[int],
    ) -> Optional[Tuple[int, _RomCardMeta]]:
        enemy_deck = self._active_enemy_rom_deck()
        if enemy_deck is None or new_clash_walls != 0:
            return None
        n_cells = len(new_en_coords)
        if n_cells <= 0 or len(new_en_sp_coords) > 1:
            return None

        pts = sorted(new_en_coords)
        ar, ac = pts[0]
        obs_rel_cells: FrozenSet[Tuple[int, int]] = frozenset((r - ar, c - ac) for r, c in pts)
        obs_rel_sp: Optional[Tuple[int, int]] = (
            (new_en_sp_coords[0][0] - ar, new_en_sp_coords[0][1] - ac)
            if len(new_en_sp_coords) == 1
            else None
        )
        obs_key: RelShapeKey = (obs_rel_cells, obs_rel_sp)

        tables = _load_rom_catalog_tables()
        matches: List[Tuple[int, _RomCardMeta]] = []
        for slot, rom_idx in enumerate(enemy_deck):
            if (self._enemy_played_mask & (1 << slot)) != 0:
                continue
            if not (0 <= rom_idx < TT_ROM_CARD_COUNT):
                continue
            meta = tables.cards[rom_idx]
            if meta.cell_count != n_cells:
                continue
            if en_overwrote_my > 0:
                if meta.sp_cost == 0:
                    continue
                if prev_enemy_sp is not None and meta.sp_cost > prev_enemy_sp:
                    continue
            if obs_key in meta.rot_shapes:
                matches.append((slot, meta))
                if len(matches) >= 2:
                    return None
        return matches[0] if len(matches) == 1 else None

    def _update_enemy_turn_belief(self, prev_board: np.ndarray, board: np.ndarray) -> None:
        en_mask_prev = (prev_board == int(BoardCell.ENEMY_NORMAL)) | (
            prev_board == int(BoardCell.ENEMY_SPECIAL)
        )
        en_mask_cur = (board == int(BoardCell.ENEMY_NORMAL)) | (
            board == int(BoardCell.ENEMY_SPECIAL)
        )
        new_en_mask = en_mask_cur & (~en_mask_prev)
        new_rs, new_cs = np.where(new_en_mask)
        new_en_coords = [(int(r), int(c)) for r, c in zip(new_rs, new_cs)]
        new_en_cells = len(new_en_coords)

        new_sp_rs, new_sp_cs = np.where(new_en_mask & (board == int(BoardCell.ENEMY_SPECIAL)))
        new_en_sp_coords = [(int(r), int(c)) for r, c in zip(new_sp_rs, new_sp_cs)]

        en_overwrote_my = int(
            np.count_nonzero(en_mask_cur & (prev_board == int(BoardCell.MY_NORMAL)))
        )
        new_clash_walls = int(
            np.count_nonzero(
                (board == int(BoardCell.WALL)) & (prev_board == int(BoardCell.EMPTY))
            )
        )

        prev_sp = self._enemy_sp
        matched = self._match_unique_enemy_played_card(
            new_en_coords,
            new_en_sp_coords,
            en_overwrote_my=en_overwrote_my,
            new_clash_walls=new_clash_walls,
            prev_enemy_sp=prev_sp,
        )
        if matched is not None:
            matched_slot, _ = matched
            self._enemy_played_mask |= 1 << matched_slot

        if self._enemy_sp is not None:
            if new_en_cells == 0 and new_clash_walls == 0:
                self._enemy_sp = min(30, self._enemy_sp + 1)
            elif en_overwrote_my > 0:
                used_sp = (
                    matched[1].sp_cost
                    if matched is not None
                    else _estimate_sp_cost_from_cells(new_en_cells)
                )
                est_cost = min(self._enemy_sp, used_sp)
                self._enemy_sp = max(0, self._enemy_sp - est_cost)

        # Online enemy deck profiling (feeds UNKNOWN_PASSERBY dynamic weighting)
        if new_en_cells == 0 and new_clash_walls == 0:
            self._obs_aggression = max(15, self._obs_aggression - 6)
        elif new_en_cells > 0:
            self._obs_turns += 1
            self._obs_total_cells += new_en_cells
            if new_en_cells >= 12:
                self._obs_heavy_12c_cnt += 1
            if new_en_cells <= 5 and new_clash_walls == 0:
                self._obs_micro_5c_cnt += 1
            if new_en_cells == 12 and len(new_en_sp_coords) == 0 and new_clash_walls == 0:
                self._obs_nosp_3sp_cnt += 1
            min_r = min(r for r, _ in new_en_coords)
            max_r = max(r for r, _ in new_en_coords)
            min_c = min(c for _, c in new_en_coords)
            max_c = max(c for _, c in new_en_coords)
            span = max(max_r - min_r + 1, max_c - min_c + 1)
            if span > self._obs_max_reach:
                self._obs_max_reach = span
            if en_overwrote_my > 0:
                self._obs_sp_attacks_used += 1
                self._obs_aggression = min(85, self._obs_aggression + 6)
            elif new_en_cells >= 7:
                self._obs_aggression = min(85, self._obs_aggression + 6)
            elif new_en_cells <= 5:
                self._obs_aggression = max(15, self._obs_aggression - 6)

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

    def build_match_context(
        self,
        feature_flags: int = 0,
        *,
        rollout_budget: int = 0,
        top_k: int = 0,
        halving_keep_k: int = 0,
        rollout_mode: int = 0,
        time_limit_ms: int = 0,
        rng_seed: int = 0,
    ) -> MatchContext:
        """Build an immutable AI_MatchContext_t snapshot reflecting current match beliefs."""
        if self._own_rom_deck is not None:
            own_ctx = OwnDeckContext(
                valid=True,
                card_indices=list(self._own_rom_deck),
                played_mask=self._own_played_mask,
                hand_mask=self._own_hand_mask,
            )
        else:
            own_ctx = OwnDeckContext(valid=False, card_indices=[TT_ROM_CARD_INVALID] * 15)

        avg_x10 = (
            min(255, round(self._obs_total_cells * 10 / self._obs_turns))
            if self._obs_turns > 0
            else 0
        )
        enemy_ctx = EnemyDeckBelief(
            mode=self._enemy_mode,
            official_npc_idx=self._enemy_npc_idx,
            ai_style_prior=self._enemy_ai_style_prior,
            aggression_est=self._obs_aggression,
            played_mask=self._enemy_played_mask,
            obs_turns=self._obs_turns,
            obs_avg_cells_x10=avg_x10,
            obs_heavy_12c_cnt=self._obs_heavy_12c_cnt,
            obs_micro_5c_cnt=self._obs_micro_5c_cnt,
            obs_nosp_3sp_cnt=self._obs_nosp_3sp_cnt,
            obs_max_reach=self._obs_max_reach,
            obs_sp_attacks_used=self._obs_sp_attacks_used,
        )
        return MatchContext(
            own_deck=own_ctx,
            enemy_belief=enemy_ctx,
            budget=SearchBudget(
                rollout_budget=max(0, min(0xFFFF, int(rollout_budget))),
                time_limit_ms=max(0, min(0xFFFF, int(time_limit_ms))),
                top_k=max(0, min(0xFF, int(top_k))),
                halving_keep_k=max(0, min(0xFF, int(halving_keep_k))),
                reserved_mode=max(0, min(0xFF, int(rollout_mode))),
                feature_flags=int(feature_flags) & 0xFFFFFFFF,
                rng_seed=int(rng_seed) & 0xFFFFFFFF,
            ),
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

            if self._prev_board is not None:
                self._update_enemy_turn_belief(self._prev_board, board)

            added_sp = self._scan_new_enemy_sp_activations(board)
            if self._enemy_sp is not None and added_sp > 0:
                self._enemy_sp = min(30, self._enemy_sp + added_sp)

            self._prev_board = board.copy()
            self._prev_turn = t
        else:
            self._turn_cand = None
            self._turn_cand_frames = 0
            added_sp = self._scan_new_enemy_sp_activations(board)
            if self._enemy_sp is not None and added_sp > 0:
                self._enemy_sp = min(30, self._enemy_sp + added_sp)

        if observed_enemy_sp is not None:
            self._enemy_sp = min(30, max(0, int(observed_enemy_sp)))

        self._record_settled_hand(hand, t)
        return self.build_summary()
