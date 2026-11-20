"""Offline Tableturf Battle simulator, replay inspector, and evolutionary weight tuner (V2-03 §5).

Uses the exact C99 engine (via py_bridge.py) for head-to-head simultaneous-turn
self-play so PC-tuned weights transfer bit-for-bit to STM32F407 Flash.

Examples:
    # Benchmark default C99 weights in 20 paired self-play matches:
    uv run python platform/pc/tuner_sim.py --mode bench --games 20

    # Evolutionary weight tuning + export core/default_weights.h:
    uv run python platform/pc/tuner_sim.py --mode tune --generations 10 --games 12 --export-header core/default_weights.h

    # Replay recorded 1016B packets and print Top-4 C99 moves:
    uv run python platform/pc/tuner_sim.py --mode replay --replay-file session.bin
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_PC_DIR = Path(__file__).resolve().parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import (
    BOARD_MAX_SIZE,
    CARD_GRID_SIZE,
    PACKET_SIZE,
    PREVIEW_NONE,
    BoardCell,
    CardCell,
    DeckSummary,
    GamePhase,
    HandCardInfo,
    TableturfStatePacket,
)
from py_bridge import AIActionType, AIDecision, StageWeights, TableturfCoreBridge, WeightsConfig


# ---------------------------------------------------------------------------
# Realistic 15-Card Starter Deck (Splatoon 3 Tableturf Battle)
# ---------------------------------------------------------------------------

def _card_from_ascii(name: str, sp_cost: int, pattern: Sequence[str]) -> HandCardInfo:
    """Build an 8x8 HandCardInfo centered in the 8x8 grid ('.'=empty, '#'=normal, 'S'=special)."""
    grid = np.zeros((CARD_GRID_SIZE, CARD_GRID_SIZE), dtype=np.uint8)
    h = len(pattern)
    w = max(len(row) for row in pattern)
    r0 = (CARD_GRID_SIZE - h) // 2
    c0 = (CARD_GRID_SIZE - w) // 2
    count = 0
    for r, row in enumerate(pattern):
        for c, ch in enumerate(row):
            if ch == "#":
                grid[r0 + r, c0 + c] = int(CardCell.NORMAL)
                count += 1
            elif ch == "S":
                grid[r0 + r, c0 + c] = int(CardCell.SPECIAL)
                count += 1
    return HandCardInfo(valid=1, sp_cost=sp_cost, cell_count=count, grid=grid)


def build_starter_deck() -> List[HandCardInfo]:
    """Return a 15-card Splatoon 3 Starter-style deck (sizes 3..15)."""
    specs: List[Tuple[str, int, Sequence[str]]] = [
        ("Smallfry", 1, [".S", "##"]),
        ("BurstBomb", 2, [".#.", "#S#", ".#."]),
        ("SplatCharger", 2, ["#", "S", "#", "#", "#"]),
        ("TriStringer", 3, ["#S#", "#..", "#..", "..."]),
        ("Splattershot", 3, ["###", ".S.", ".#."]),
        ("SplatDualies", 3, ["##..", ".S##", "..##"]),
        ("Slosher", 3, ["#.#", "#S#", ".#."]),
        ("SplatRoller", 4, ["####", ".S#.", ".##."]),
        ("Splatana", 3, ["#####", "..S..", "..#.."]),
        ("Trizooka", 4, ["####", "#S..", "###."]),
        ("HeavySplatling", 4, ["..##", ".#S#", "####", "..#."]),
        ("OctoStomp", 5, ["####", "#S##", "#..#", "#..#", "####"]),
        ("Octavio", 5, [".##.", "####", "#S##", "####"]),
        ("BigBubbler", 5, [".###.", "##S##", "#####", ".###."]),
        ("Chum", 2, ["S#", "##", ".#"]),
    ]
    return [_card_from_ascii(n, sp, pat) for n, sp, pat in specs]


def _swap_board_perspective(board: np.ndarray) -> np.ndarray:
    """Return a 180-degree rotated, owner-swapped view of the 27x27 board for Player B."""
    flipped = np.rot90(board, k=2).copy()
    out = flipped.copy()
    out[flipped == int(BoardCell.MY_NORMAL)] = int(BoardCell.ENEMY_NORMAL)
    out[flipped == int(BoardCell.MY_SPECIAL)] = int(BoardCell.ENEMY_SPECIAL)
    out[flipped == int(BoardCell.ENEMY_NORMAL)] = int(BoardCell.MY_NORMAL)
    out[flipped == int(BoardCell.ENEMY_SPECIAL)] = int(BoardCell.MY_SPECIAL)
    return out


def _unflip_coord(r: int, c: int) -> Tuple[int, int]:
    return (BOARD_MAX_SIZE - 1) - r, (BOARD_MAX_SIZE - 1) - c


def _extract_placed_cells(
    card: HandCardInfo, rotation: int, r0: int, c0: int
) -> List[Tuple[int, int, bool]]:
    rot_grid = np.rot90(card.grid, k=-rotation)
    nz_r, nz_c = np.nonzero(rot_grid != int(CardCell.EMPTY))
    out: List[Tuple[int, int, bool]] = []
    for dr, dc in zip(nz_r, nz_c):
        br = r0 + int(dr)
        bc = c0 + int(dc)
        is_sp = int(rot_grid[dr, dc]) == int(CardCell.SPECIAL)
        out.append((br, bc, is_sp))
    return out


def _make_deck_summary(remaining_deck: Sequence[HandCardInfo]) -> DeckSummary:
    has_1 = 1 if any(c.cell_count == 1 for c in remaining_deck) else 0
    has_2 = 1 if any(c.cell_count == 2 for c in remaining_deck) else 0
    rem_big = sum(1 for c in remaining_deck if c.cell_count >= 10)
    return DeckSummary(
        has_1cell_card=has_1,
        has_2cell_card=has_2,
        rem_big_cards=min(254, rem_big),
        reserved=0,
    )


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


@dataclass
class MatchResult:
    score_a: int
    score_b: int
    sp_a: int
    sp_b: int
    passes_a: int
    passes_b: int
    specials_a: int
    specials_b: int

    @property
    def diff(self) -> int:
        return self.score_a - self.score_b


class TableturfMatchSim:
    """Fast simultaneous-turn 12-turn Tableturf Battle simulator on Main Street (9x26)."""

    def __init__(self, bridge: TableturfCoreBridge) -> None:
        self.bridge = bridge
        self._base_deck = build_starter_deck()

    def _init_main_street_board(self) -> np.ndarray:
        board = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8)
        board[0:26, 9:18] = int(BoardCell.EMPTY)
        # Symmetric start specials (Player A bottom, Player B top)
        board[22, 13] = int(BoardCell.MY_SPECIAL)
        board[4, 13] = int(BoardCell.ENEMY_SPECIAL)
        return board

    def play_match(
        self,
        weights_a: Optional[WeightsConfig],
        weights_b: Optional[WeightsConfig],
        seed: int = 0,
    ) -> MatchResult:
        rng = random.Random(seed)
        board = self._init_main_street_board()

        deck_a = [copy.deepcopy(c) for c in self._base_deck]
        deck_b = [copy.deepcopy(c) for c in self._base_deck]
        rng.shuffle(deck_a)
        rng.shuffle(deck_b)

        hand_a = [deck_a.pop() for _ in range(4)]
        hand_b = [deck_b.pop() for _ in range(4)]

        sp_a, sp_b = 0, 0
        passes_a, passes_b = 0, 0
        specials_a, specials_b = 0, 0
        activated_sp_coords: set[Tuple[int, int]] = set()

        # Optional Mulligan
        for is_a, hand, deck, w in ((True, hand_a, deck_a, weights_a), (False, hand_b, deck_b, weights_b)):
            pkt_m = TableturfStatePacket(
                game_phase=GamePhase.MULLIGAN,
                turn_left=12,
                hand=hand,
                board=board if is_a else _swap_board_perspective(board),
            )
            dec_m = self.bridge.compute_best_move(pkt_m, w)
            if dec_m.action_type == AIActionType.MULLIGAN_REDRAW:
                deck.extend(hand)
                rng.shuffle(deck)
                hand[:] = [deck.pop() for _ in range(4)]

        for turn_left in range(12, 0, -1):
            pkt_a = TableturfStatePacket(
                seq_num=13 - turn_left,
                game_phase=GamePhase.TURN_HAND,
                turn_left=turn_left,
                my_sp=sp_a,
                cursor_slot=0,
                board_center_row=13,
                board_center_col=13,
                deck_info=_make_deck_summary(deck_a),
                hand=hand_a,
                board=board,
            )
            pkt_b = TableturfStatePacket(
                seq_num=13 - turn_left,
                game_phase=GamePhase.TURN_HAND,
                turn_left=turn_left,
                my_sp=sp_b,
                cursor_slot=0,
                board_center_row=13,
                board_center_col=13,
                deck_info=_make_deck_summary(deck_b),
                hand=hand_b,
                board=_swap_board_perspective(board),
            )

            dec_a = self.bridge.compute_best_move(pkt_a, weights_a)
            dec_b = self.bridge.compute_best_move(pkt_b, weights_b)

            # Collect cell intentions in canonical (Player A) board coordinates
            cells_a: Dict[Tuple[int, int], bool] = {}
            cells_b: Dict[Tuple[int, int], bool] = {}
            size_a = 99
            size_b = 99

            if dec_a.action_type == AIActionType.PLACE:
                card_a = hand_a[dec_a.card_slot]
                size_a = int(card_a.cell_count)
                if dec_a.use_sp and sp_a >= card_a.sp_cost:
                    sp_a -= int(card_a.sp_cost)
                    specials_a += 1
                for br, bc, is_sp in _extract_placed_cells(card_a, dec_a.rotation, dec_a.anchor_row, dec_a.anchor_col):
                    if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE:
                        cells_a[(br, bc)] = is_sp
            else:
                sp_a = min(30, sp_a + 1)
                passes_a += 1

            if dec_b.action_type == AIActionType.PLACE:
                card_b = hand_b[dec_b.card_slot]
                size_b = int(card_b.cell_count)
                if dec_b.use_sp and sp_b >= card_b.sp_cost:
                    sp_b -= int(card_b.sp_cost)
                    specials_b += 1
                for br_f, bc_f, is_sp in _extract_placed_cells(card_b, dec_b.rotation, dec_b.anchor_row, dec_b.anchor_col):
                    br, bc = _unflip_coord(br_f, bc_f)
                    if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE:
                        cells_b[(br, bc)] = is_sp
            else:
                sp_b = min(30, sp_b + 1)
                passes_b += 1

            # Simultaneous conflict resolution (Splatoon 3 Tableturf rules)
            all_coords = set(cells_a.keys()) | set(cells_b.keys())
            for coord in all_coords:
                r, c = coord
                in_a = coord in cells_a
                in_b = coord in cells_b
                if in_a and not in_b:
                    board[r, c] = int(BoardCell.MY_SPECIAL if cells_a[coord] else BoardCell.MY_NORMAL)
                elif in_b and not in_a:
                    board[r, c] = int(BoardCell.ENEMY_SPECIAL if cells_b[coord] else BoardCell.ENEMY_NORMAL)
                else:
                    sp_tile_a = cells_a[coord]
                    sp_tile_b = cells_b[coord]
                    sp_atk_a = bool(dec_a.action_type == AIActionType.PLACE and dec_a.use_sp)
                    sp_atk_b = bool(dec_b.action_type == AIActionType.PLACE and dec_b.use_sp)
                    if sp_tile_a and sp_tile_b:
                        board[r, c] = int(BoardCell.WALL)
                    elif sp_tile_a and not sp_tile_b:
                        board[r, c] = int(BoardCell.MY_SPECIAL)
                    elif sp_tile_b and not sp_tile_a:
                        board[r, c] = int(BoardCell.ENEMY_SPECIAL)
                    elif sp_atk_a and not sp_atk_b:
                        board[r, c] = int(BoardCell.MY_NORMAL)
                    elif sp_atk_b and not sp_atk_a:
                        board[r, c] = int(BoardCell.ENEMY_NORMAL)
                    elif size_a < size_b:
                        board[r, c] = int(BoardCell.MY_NORMAL)
                    elif size_b < size_a:
                        board[r, c] = int(BoardCell.ENEMY_NORMAL)
                    else:
                        # Equal card size collision -> becomes neutral wall!
                        board[r, c] = int(BoardCell.WALL)

            # Check SP activation across all special tiles on board
            for r in range(BOARD_MAX_SIZE):
                for c in range(BOARD_MAX_SIZE):
                    cell = int(board[r, c])
                    if cell in (int(BoardCell.MY_SPECIAL), int(BoardCell.ENEMY_SPECIAL)):
                        if (r, c) not in activated_sp_coords and _is_8nb_filled(board, r, c):
                            activated_sp_coords.add((r, c))
                            if cell == int(BoardCell.MY_SPECIAL):
                                sp_a = min(30, sp_a + 1)
                            else:
                                sp_b = min(30, sp_b + 1)

            # Draw replacement cards for used/discarded slots
            if 0 <= dec_a.card_slot < 4:
                hand_a[dec_a.card_slot] = deck_a.pop() if deck_a else HandCardInfo()
            if 0 <= dec_b.card_slot < 4:
                hand_b[dec_b.card_slot] = deck_b.pop() if deck_b else HandCardInfo()

        score_a = int(np.count_nonzero((board == int(BoardCell.MY_NORMAL)) | (board == int(BoardCell.MY_SPECIAL))))
        score_b = int(np.count_nonzero((board == int(BoardCell.ENEMY_NORMAL)) | (board == int(BoardCell.ENEMY_SPECIAL))))
        return MatchResult(
            score_a=score_a,
            score_b=score_b,
            sp_a=sp_a,
            sp_b=sp_b,
            passes_a=passes_a,
            passes_b=passes_b,
            specials_a=specials_a,
            specials_b=specials_b,
        )


# ---------------------------------------------------------------------------
# Paired Evaluation & Evolutionary Weight Tuning
# ---------------------------------------------------------------------------

def evaluate_weights_paired(
    sim: TableturfMatchSim,
    challenger: WeightsConfig,
    baseline: WeightsConfig,
    num_pairs: int = 10,
    base_seed: int = 42,
) -> Tuple[float, float]:
    """Play num_pairs * 2 games swapping sides to eliminate spawn/deal bias.

    Returns:
        (win_rate in [0, 1], mean_score_diff)
    """
    wins = 0.0
    total_diff = 0
    total_games = num_pairs * 2

    for i in range(num_pairs):
        seed = base_seed + i * 17
        r1 = sim.play_match(challenger, baseline, seed=seed)
        r2 = sim.play_match(baseline, challenger, seed=seed)

        d1 = r1.diff
        d2 = -r2.diff
        total_diff += d1 + d2
        for d in (d1, d2):
            if d > 0:
                wins += 1.0
            elif d == 0:
                wins += 0.5

    return wins / total_games, total_diff / total_games


def mutate_weights(base: WeightsConfig, rng: random.Random, scale: float = 0.25) -> WeightsConfig:
    """Produce a bounded random perturbation of WeightsConfig (V2-03 §4 search ranges)."""
    cand = copy.deepcopy(base)
    bounds = {
        "w_area": (80, 300),
        "w_sp_gain": (0, 800),
        "w_near_sp": (0, 120),
        "w_advance": (0, 120),
        "w_block": (10, 100),
        "p_sp_unit": (0, 2500),
        "p_dead_hole_1": (0, 1200),
        "p_dead_hole_2": (0, 600),
        "pass_threshold": (-500, 500),
    }
    for st in cand.stages:
        for field_name, (lo, hi) in bounds.items():
            if rng.random() < 0.35:
                cur = getattr(st, field_name)
                span = hi - lo
                delta = int(round(rng.gauss(0.0, span * scale * 0.35)))
                setattr(st, field_name, max(lo, min(hi, cur + delta)))

    if rng.random() < 0.25:
        cand.ply2_discount_pct = max(30, min(60, cand.ply2_discount_pct + rng.randint(-6, 6)))
    return cand


def replay_binary_session(
    bridge: TableturfCoreBridge,
    replay_path: Path,
    weights: Optional[WeightsConfig] = None,
    max_frames: int = 20,
) -> int:
    """Replay recorded 1016B frames and print Top-4 C99 decisions & breakdowns."""
    raw = replay_path.read_bytes()
    n_frames = len(raw) // PACKET_SIZE
    print(f"Loaded {n_frames} packets from {replay_path}")
    shown = 0
    for idx in range(n_frames):
        chunk = raw[idx * PACKET_SIZE : (idx + 1) * PACKET_SIZE]
        pkt = TableturfStatePacket.unpack(chunk)
        if pkt.game_phase not in (GamePhase.TURN_HAND, GamePhase.MULLIGAN):
            continue
        top = bridge.compute_top_moves(pkt, weights, max_moves=4)
        print(
            f"[Frame {idx:03d}] seq={pkt.seq_num} phase={pkt.game_phase.name} "
            f"turn={pkt.turn_left} sp={pkt.my_sp}"
        )
        for rank, mv in enumerate(top):
            bd = mv.breakdown
            print(
                f"  #{rank+1} {mv.action_type.name} S{mv.card_slot} R{mv.rotation} "
                f"{'SP' if mv.use_sp else 'NM'} ({mv.anchor_row},{mv.anchor_col}) "
                f"TOT={mv.total_score} (area={bd.area_score} sp+={bd.sp_gain_score} "
                f"adv={bd.advance_score} blk={bd.block_score} hole=-{bd.dead_hole_penalty} p2={bd.ply2_score})"
            )
        shown += 1
        if shown >= max_frames:
            break
    return shown


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tableturf C99 Self-Play Simulator & Weight Tuner (V2-03)")
    parser.add_argument("--mode", choices=("bench", "tune", "replay"), default="bench")
    parser.add_argument("--games", type=int, default=10, help="Number of paired matches (total games = 2 * games)")
    parser.add_argument("--generations", type=int, default=8, help="Tuning generations for --mode tune")
    parser.add_argument("--population", type=int, default=4, help="Challengers per generation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--weights", default="", help="Optional starting weights JSON")
    parser.add_argument("--save-json", default="", help="Optional output JSON for best tuned weights")
    parser.add_argument("--export-header", default="", help="Optional output C header path (e.g. core/default_weights.h)")
    parser.add_argument("--replay-file", default="", help="Recorded 1016B binary session file for --mode replay")
    args = parser.parse_args(argv)

    bridge = TableturfCoreBridge()
    sim = TableturfMatchSim(bridge)
    base_weights = WeightsConfig.load_json(args.weights) if args.weights else bridge.get_default_weights()

    if args.mode == "replay":
        if not args.replay_file:
            print("--replay-file is required in replay mode", file=sys.stderr)
            return 1
        replay_binary_session(bridge, Path(args.replay_file), base_weights)
        return 0

    if args.mode == "bench":
        t0 = time.perf_counter()
        win_rate, avg_diff = evaluate_weights_paired(
            sim, base_weights, base_weights, num_pairs=args.games, base_seed=args.seed
        )
        elapsed = time.perf_counter() - t0
        total_games = args.games * 2
        print(
            f"Self-play benchmark: {total_games} games in {elapsed:.2f}s "
            f"({total_games / max(elapsed, 1e-6):.1f} games/s) | "
            f"mirror win_rate={win_rate:.3f}, avg_diff={avg_diff:+.2f}"
        )
        return 0

    # Evolutionary tuning mode: (1 + population) ES against incumbent champion
    rng = random.Random(args.seed)
    champion = copy.deepcopy(base_weights)
    print(f"Starting (1+{args.population}) ES tuning: {args.generations} gens x {args.games * 2} games/cand")

    for gen in range(1, args.generations + 1):
        scale = max(0.10, 0.35 * (1.0 - (gen - 1) / max(1, args.generations)))
        best_cand = None
        best_wr = 0.50
        best_diff = 0.0

        for k in range(args.population):
            cand = mutate_weights(champion, rng, scale=scale)
            wr, diff = evaluate_weights_paired(
                sim, cand, champion, num_pairs=args.games, base_seed=args.seed + gen * 1000
            )
            if (wr > best_wr) or (wr == best_wr and diff > best_diff):
                best_wr = wr
                best_diff = diff
                best_cand = cand

        if best_cand is not None and (best_wr > 0.52 or best_diff > 1.0):
            champion = best_cand
            print(f"  [Gen {gen:02d}] NEW CHAMPION! win_rate={best_wr:.3f}, avg_diff={best_diff:+.2f}")
        else:
            print(f"  [Gen {gen:02d}] kept incumbent (best challenger wr={best_wr:.3f}, diff={best_diff:+.2f})")

    # Final validation vs initial default weights
    final_wr, final_diff = evaluate_weights_paired(
        sim, champion, base_weights, num_pairs=max(args.games, 10), base_seed=args.seed + 99999
    )
    print(f"Final champion vs initial baseline: win_rate={final_wr:.3f}, avg_diff={final_diff:+.2f}")

    if args.save_json:
        champion.save_json(args.save_json)
        print(f"Saved tuned weights JSON -> {args.save_json}")
    if args.export_header:
        champion.export_c_header(args.export_header)
        print(f"Exported STM32 C99 header -> {args.export_header}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
