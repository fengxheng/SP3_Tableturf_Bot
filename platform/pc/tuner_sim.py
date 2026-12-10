"""Offline Tableturf Battle simulator, replay inspector, and multi-core league tuner (V2.1).

Uses the exact C99 engine (via py_bridge.py) for head-to-head simultaneous-turn
self-play across real calibrated Splatoon 3 maps and multiple deck archetypes,
so PC-tuned weights transfer bit-for-bit to STM32 Flash.

Examples:
    # Benchmark default C99 weights in paired mirror self-play:
    uv run python platform/pc/tuner_sim.py --mode bench --games 20

    # Full multi-map multi-deck suite vs Old V2.0 baseline & Lv.3 NPC archetypes:
    uv run python platform/pc/tuner_sim.py --mode bench-suite --games 12 --workers 8

    # Multi-core parallel league evolutionary training + export C99 header:
    uv run python platform/pc/tuner_sim.py --mode tune --generations 16 --population 8 \
        --games 12 --workers 8 --save-json platform/pc/configs/tuned_weights.json \
        --export-header core/default_weights.h

    # Replay recorded 1016B packets and print Top-4 C99 moves:
    uv run python platform/pc/tuner_sim.py --mode replay --replay-file session.bin
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

_PC_DIR = Path(__file__).resolve().parent
_CONFIGS_DIR = _PC_DIR / "configs"
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import (
    BOARD_MAX_SIZE,
    CARD_GRID_SIZE,
    DECK_UNKNOWN,
    PACKET_SIZE,
    BoardCell,
    CardCell,
    DeckSummary,
    GamePhase,
    HandCardInfo,
    TableturfStatePacket,
)
from py_bridge import AIActionType, AIDecision, ScoreBreakdown, StageWeights, TableturfCoreBridge, WeightsConfig


# ---------------------------------------------------------------------------
# Realistic 15-Card Deck Archetypes (Splatoon 3 Tableturf Battle)
# ---------------------------------------------------------------------------

def _card_from_ascii(name: str, sp_cost: int, pattern: Sequence[str]) -> HandCardInfo:
    """Build an 8x8 HandCardInfo centered in the 8x8 grid ('.'=empty, '#'=normal, 'S'=special)."""
    _ = name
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
    """Return a 15-card Splatoon 3 Starter-style balanced deck (sizes 3..15)."""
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


def build_lv3_boss_heavy_deck() -> List[HandCardInfo]:
    """Lv.3 NPC Boss style deck: long spears, wide wall-sealers, and giant 11..16-cell crushers."""
    specs: List[Tuple[str, int, Sequence[str]]] = [
        ("Smallfry", 1, ["S#"]),
        ("CurlingBomb", 1, ["#S#"]),
        ("SquidBeakon", 1, [".#.", "#S#"]),
        ("SplatCharger", 2, ["#", "S", "#", "#", "#"]),
        ("ELiter4K", 3, ["#", "#", "S", "#", "#", "#", "#"]),
        ("Zapfish", 2, ["##.", ".S#", "..#"]),
        ("SplatanaStamper", 3, ["######", "..S...", "..#..."]),
        ("TentaMissiles", 4, ["#..#", "#S##", "##.#", "#..#"]),
        ("DynamoRoller", 4, ["#####", "..S..", ".###.", "..#.."]),
        ("UltraStamp", 4, ["####", "####", ".S#.", ".#.."]),
        ("HydraSplatling", 4, ["..###", ".#S##", "#####", "..#.."]),
        ("CrabTank", 5, [".###.", "#####", "#S###", ".#.#."]),
        ("BooyahBomb", 5, [".###.", "#####", "##S##", ".###."]),
        ("TripleInkstrike", 5, ["##..##", "##S.##", "..####", "..##.."]),
        ("Cohozuna", 6, [".####.", "######", "##S###", "######"]),
    ]
    return [_card_from_ascii(n, sp, pat) for n, sp, pat in specs]


def build_chokepoint_rush_deck() -> List[HandCardInfo]:
    """Aggressive midfield rush & chokepoint wall-sealing deck with long spanning geometries."""
    specs: List[Tuple[str, int, Sequence[str]]] = [
        ("PointSensor", 1, ["S#"]),
        ("InkMine", 1, ["S#", ".#"]),
        ("Squiffer", 2, ["##S##"]),
        ("Bamboozler", 2, ["####S"]),
        ("SplatCharger", 2, ["#S###"]),
        ("ELiter4K", 3, ["###S###"]),
        ("SplatanaWiper", 2, ["#####", "..S.."]),
        ("CarbonRoller", 3, ["####", ".S#.", "..#."]),
        ("SplatanaStamper", 3, ["######", "..S...", "..#..."]),
        ("FlingzaRoller", 3, ["#####", "#S...", "#....", "#...."]),
        ("SplatRoller", 4, ["####", "####", "..S."]),
        ("Reefslider", 4, [".#####", "#S####", ".#...."]),
        ("WaveBreaker", 4, ["#...#", ".#.#.", "..S..", ".#.#.", "#...#"]),
        ("KillerWail51", 4, ["######", "..S...", "######"]),
        ("BigSwigRoller", 5, ["######", "##S###", "..###."]),
    ]
    return [_card_from_ascii(n, sp, pat) for n, sp, pat in specs]


def build_sp_combo_control_deck() -> List[HandCardInfo]:
    """High-efficiency SP farming deck with micro fillers (1-2 cell) and 3 giant SP finishers."""
    specs: List[Tuple[str, int, Sequence[str]]] = [
        ("AngleShooter", 1, ["S"]),
        ("Smallfry", 1, ["S#"]),
        ("Sprinkler", 1, ["#S", "#."]),
        ("SplatBomb", 2, ["S#", "##"]),
        ("SuctionBomb", 2, ["#S", "##"]),
        ("BurstBomb", 2, [".#.", "#S#", ".#."]),
        ("FizzyBomb", 2, ["##.", ".S#", ".#."]),
        ("SplattershotJr", 2, ["###", "#S#"]),
        ("Aerospray", 2, [".##", "#S#", "##."]),
        ("LunaBlaster", 3, ["###", "#S#", ".##"]),
        ("TriSlosher", 3, ["#.#", "#S#", "###"]),
        ("Tacticooler", 4, ["####", "#S##", "###."]),
        ("BigBubbler", 5, [".###.", "##S##", "#####", ".###."]),
        ("Octavio", 5, [".##.", "####", "#S##", "####"]),
        ("Megalodontia", 6, [".###.", "#####", "##S##", "#####"]),
    ]
    return [_card_from_ascii(n, sp, pat) for n, sp, pat in specs]


def build_titan_heavy_deck() -> List[HandCardInfo]:
    """Real Switch high-cell heavy deck (7 >=12c giants + 3 3c/1sp bombs = 148 total cells)."""
    specs: List[Tuple[str, int, Sequence[str]]] = [
        ("Titan18", 6, [".#.#..", "#.###.", ".##.##", "..#.#.", "..###.", ".#.#.S"]),
        ("Titan17", 6, ["...#..", ".##...", "S.###.", ".#..#.", "..###.", "..#..#", "..###."]),
        ("Titan15", 5, ["...##", ".####", ".S##.", "#.#..", "..#.#", ".#.#."]),
        ("Giant12A", 5, ["...###", "...S#.", "...#..", "###...", "##....", "#....."]),
        ("Giant12B", 5, [".S...", "###..", ".###.", "..##.", "..###"]),
        ("Giant12C", 5, ["##...", "##...", "##...", ".##..", "..#S.", "...##"]),
        ("Giant12Cut", 3, ["....##", "..#.##", ".#.#..", "#.#...", ".##...", "..#..."]),
        ("Mid9A", 4, ["S##..", "#####", "...#."]),
        ("Mid9B", 4, ["..##S", "#####", ".#..."]),
        ("Cut7A", 3, ["#S...", "##...", "..#..", "...#.", "....#"]),
        ("Cut7B", 3, ["...S#", "...##", "..#..", ".#...", "#...."]),
        ("Cross6", 3, [".#S", "###", ".#."]),
        ("Micro3A", 1, ["#.#", ".S."]),
        ("Micro3B", 1, [".S", "##"]),
        ("Micro3C", 1, ["#", "#", "S"]),
    ]
    return [_card_from_ascii(n, sp, pat) for n, sp, pat in specs]


def build_deck_pool() -> Dict[str, List[HandCardInfo]]:
    return {
        "starter_balanced": build_starter_deck(),
        "lv3_boss_heavy": build_lv3_boss_heavy_deck(),
        "chokepoint_rush": build_chokepoint_rush_deck(),
        "sp_combo_control": build_sp_combo_control_deck(),
        "titan_heavy": build_titan_heavy_deck(),
    }


DECK_ARCHETYPES: Tuple[str, ...] = (
    "starter_balanced",
    "lv3_boss_heavy",
    "chokepoint_rush",
    "sp_combo_control",
)


# ---------------------------------------------------------------------------
# Multi-Map Arena Definitions (Real Calibrated Switch Maps + Classic Archetypes)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MapSpec:
    name: str
    playable_mask: np.ndarray  # (27, 27) bool: True = playable EMPTY, False = WALL
    spawn_a: Tuple[int, int]   # Player A starting special tile (bottom/own side)
    spawn_b: Tuple[int, int]   # Player B starting special tile (exact 180-deg mirror of spawn_a)
    r_sum: int                 # r_min + r_max for exact 180-deg rotational symmetry
    c_sum: int                 # c_min + c_max for exact 180-deg rotational symmetry
    initial_board: Optional[np.ndarray] = None  # Optional full initial board (multi-SP/pre-inked maps)

    @property
    def center_row(self) -> int:
        return self.r_sum // 2

    @property
    def center_col(self) -> int:
        return self.c_sum // 2

    def create_initial_board(self) -> np.ndarray:
        if self.initial_board is not None:
            return self.initial_board.copy()
        board = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8)
        board[self.playable_mask] = int(BoardCell.EMPTY)
        board[self.spawn_a[0], self.spawn_a[1]] = int(BoardCell.MY_SPECIAL)
        board[self.spawn_b[0], self.spawn_b[1]] = int(BoardCell.ENEMY_SPECIAL)
        return board


def _load_playable_mask_from_json(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        wm = np.array(data["board"]["wall_mask"], dtype=np.uint8)
        if wm.shape != (BOARD_MAX_SIZE, BOARD_MAX_SIZE):
            return None
        return wm == 0
    except Exception:
        return None


def _make_map_spec(
    name: str,
    playable_mask: np.ndarray,
    spawn_a: Tuple[int, int],
) -> MapSpec:
    rs, cs = np.where(playable_mask)
    r_sum = int(rs.min()) + int(rs.max())
    c_sum = int(cs.min()) + int(cs.max())
    spawn_b = (r_sum - spawn_a[0], c_sum - spawn_a[1])

    # Enforce strict 180-degree symmetry inside the map bounding box
    sym_mask = playable_mask.copy()
    for r, c in zip(rs, cs):
        mr, mc = r_sum - int(r), c_sum - int(c)
        if 0 <= mr < BOARD_MAX_SIZE and 0 <= mc < BOARD_MAX_SIZE:
            if not playable_mask[mr, mc]:
                sym_mask[int(r), int(c)] = False
    sym_mask[spawn_a[0], spawn_a[1]] = True
    sym_mask[spawn_b[0], spawn_b[1]] = True

    return MapSpec(
        name=name,
        playable_mask=sym_mask,
        spawn_a=spawn_a,
        spawn_b=spawn_b,
        r_sum=r_sum,
        c_sum=c_sum,
    )


def build_arena_maps() -> Dict[str, MapSpec]:
    """Build 6 symmetric Tableturf maps (4 real calibrated Switch maps + 2 synthetic classics)."""
    maps: Dict[str, MapSpec] = {}

    # 1. Main Street (9x26 narrow corridor)
    ms_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    ms_mask[0:26, 9:18] = True
    maps["main_street"] = _make_map_spec("main_street", ms_mask, spawn_a=(21, 13))

    # 2. Thunder Point (real calibrated Z-offset battleground)
    tp_mask = _load_playable_mask_from_json(_CONFIGS_DIR / "map_config_thunder_point.json")
    if tp_mask is None:
        tp_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
        tp_mask[2:9, 13:21] = True
        tp_mask[9:17, 5:21] = True
        tp_mask[17:24, 5:13] = True
    maps["thunder_point"] = _make_map_spec("thunder_point", tp_mask, spawn_a=(20, 8))

    # 3. Double Gemini (real calibrated 18x17 hourglass chokepoint bridge)
    dg_mask = _load_playable_mask_from_json(_CONFIGS_DIR / "map_config_girder_for_battle.json")
    if dg_mask is None:
        dg_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
        dg_mask[4:10, 5:22] = True
        dg_mask[10:16, 10:17] = True
        dg_mask[16:22, 5:22] = True
    maps["double_gemini"] = _make_map_spec("double_gemini", dg_mask, spawn_a=(18, 13))

    # 4. Double Diamond (real calibrated 25x17 twin diamond waist)
    dd_mask = _load_playable_mask_from_json(_CONFIGS_DIR / "map_config_double_gemini.json")
    if dd_mask is None:
        dd_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
        for r in range(1, 26):
            half_w = min(r - 1, 25 - r)
            if abs(r - 13) <= 3:
                half_w = 4 + abs(r - 13)
            half_w = min(half_w, 8)
            dd_mask[r, 13 - half_w : 13 + half_w + 1] = True
    maps["double_diamond"] = _make_map_spec("double_diamond", dd_mask, spawn_a=(20, 13))

    # 5. Box Seats (17x17 wide-open square — tests open-field Voronoi & SP fights)
    bs_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    bs_mask[5:22, 5:22] = True
    maps["box_seats"] = _make_map_spec("box_seats", bs_mask, spawn_a=(18, 13))

    # 6. Lakefront (17x21 twin side corridors around central 5x5 obstacle island)
    lf_mask = np.zeros((BOARD_MAX_SIZE, BOARD_MAX_SIZE), dtype=bool)
    lf_mask[5:22, 3:24] = True
    lf_mask[11:16, 11:16] = False
    maps["lakefront"] = _make_map_spec("lakefront", lf_mask, spawn_a=(19, 13))

    return maps


ARENA_MAP_NAMES: Tuple[str, ...] = (
    "main_street",
    "thunder_point",
    "double_gemini",
    "double_diamond",
    "box_seats",
    "lakefront",
)


# ---------------------------------------------------------------------------
# Baseline & Lv.3 NPC Sparring Opponent Archetypes
# ---------------------------------------------------------------------------

def old_v20_baseline_weights() -> WeightsConfig:
    """Exact pre-V2.1 hand-tuned weights (the baseline that lost to Lv.3 NPCs on Switch)."""
    return WeightsConfig(
        stages=[
            StageWeights(
                w_area=120, w_sp_gain=450, w_near_sp=50, w_advance=35, w_block=40,
                p_sp_unit=2000, p_dead_hole_1=400, p_dead_hole_2=200, pass_threshold=-200,
                w_frontier=0, w_territory=0, p_enemy_sp=0, w_sp_anchor=0, w_enemy_overwrite=0, w_big_card=0,
            ),
            StageWeights(
                w_area=150, w_sp_gain=400, w_near_sp=40, w_advance=15, w_block=30,
                p_sp_unit=700, p_dead_hole_1=600, p_dead_hole_2=300, pass_threshold=-100,
                w_frontier=0, w_territory=0, p_enemy_sp=0, w_sp_anchor=0, w_enemy_overwrite=0, w_big_card=0,
            ),
            StageWeights(
                w_area=240, w_sp_gain=100, w_near_sp=10, w_advance=5, w_block=15,
                p_sp_unit=100, p_dead_hole_1=150, p_dead_hole_2=50, pass_threshold=-400,
                w_frontier=0, w_territory=0, p_enemy_sp=0, w_sp_anchor=0, w_enemy_overwrite=0, w_big_card=0,
            ),
        ],
        ply2_discount_pct=45,
        beam_width=4,
        mulligan_min_total_cells=28,
        mulligan_max_total_cells=52,
        mulligan_min_big_cards=1,
        mulligan_max_big_cards=3,
    )


def lv3_rush_wall_weights() -> WeightsConfig:
    """Lv.3 NPC Sparring Profile 1: Aggressive midfield rusher & chokepoint wall-sealer."""
    return WeightsConfig(
        stages=[
            StageWeights(
                w_area=120, w_sp_gain=420, w_near_sp=50, w_advance=75, w_block=65,
                p_sp_unit=1900, p_dead_hole_1=350, p_dead_hole_2=160, pass_threshold=-300,
                w_frontier=140, w_territory=125, p_enemy_sp=650, w_sp_anchor=55, w_enemy_overwrite=50, w_big_card=45,
            ),
            StageWeights(
                w_area=175, w_sp_gain=440, w_near_sp=55, w_advance=30, w_block=60,
                p_sp_unit=550, p_dead_hole_1=580, p_dead_hole_2=260, pass_threshold=-180,
                w_frontier=45, w_territory=90, p_enemy_sp=600, w_sp_anchor=75, w_enemy_overwrite=85, w_big_card=20,
            ),
            StageWeights(
                w_area=265, w_sp_gain=100, w_near_sp=10, w_advance=5, w_block=20,
                p_sp_unit=50, p_dead_hole_1=140, p_dead_hole_2=40, pass_threshold=-450,
                w_frontier=10, w_territory=30, p_enemy_sp=200, w_sp_anchor=20, w_enemy_overwrite=120, w_big_card=10,
            ),
        ],
        ply2_discount_pct=45,
        beam_width=6,
        mulligan_min_total_cells=34,
        mulligan_max_total_cells=60,
        mulligan_min_big_cards=1,
        mulligan_max_big_cards=3,
    )


def lv3_sp_nuker_weights() -> WeightsConfig:
    """Lv.3 NPC Sparring Profile 2: Patient SP farmer & late-game Special Attack nuker."""
    return WeightsConfig(
        stages=[
            StageWeights(
                w_area=115, w_sp_gain=680, w_near_sp=95, w_advance=45, w_block=45,
                p_sp_unit=2200, p_dead_hole_1=450, p_dead_hole_2=220, pass_threshold=-100,
                w_frontier=75, w_territory=75, p_enemy_sp=800, w_sp_anchor=110, w_enemy_overwrite=40, w_big_card=20,
            ),
            StageWeights(
                w_area=150, w_sp_gain=650, w_near_sp=85, w_advance=15, w_block=45,
                p_sp_unit=500, p_dead_hole_1=650, p_dead_hole_2=300, pass_threshold=-40,
                w_frontier=20, w_territory=60, p_enemy_sp=750, w_sp_anchor=120, w_enemy_overwrite=90, w_big_card=10,
            ),
            StageWeights(
                w_area=260, w_sp_gain=100, w_near_sp=10, w_advance=5, w_block=15,
                p_sp_unit=20, p_dead_hole_1=120, p_dead_hole_2=40, pass_threshold=-450,
                w_frontier=5, w_territory=20, p_enemy_sp=180, w_sp_anchor=15, w_enemy_overwrite=145, w_big_card=10,
            ),
        ],
        ply2_discount_pct=50,
        beam_width=6,
        mulligan_min_total_cells=30,
        mulligan_max_total_cells=54,
        mulligan_min_big_cards=1,
        mulligan_max_big_cards=3,
    )


def lv3_greedy_big_weights() -> WeightsConfig:
    """Lv.3 NPC Sparring Profile 3: High-tempo big-card area crusher."""
    return WeightsConfig(
        stages=[
            StageWeights(
                w_area=210, w_sp_gain=380, w_near_sp=45, w_advance=55, w_block=75,
                p_sp_unit=1600, p_dead_hole_1=520, p_dead_hole_2=240, pass_threshold=-350,
                w_frontier=85, w_territory=65, p_enemy_sp=500, w_sp_anchor=50, w_enemy_overwrite=70, w_big_card=65,
            ),
            StageWeights(
                w_area=235, w_sp_gain=360, w_near_sp=40, w_advance=20, w_block=65,
                p_sp_unit=450, p_dead_hole_1=720, p_dead_hole_2=320, pass_threshold=-250,
                w_frontier=25, w_territory=55, p_enemy_sp=500, w_sp_anchor=60, w_enemy_overwrite=95, w_big_card=35,
            ),
            StageWeights(
                w_area=285, w_sp_gain=80, w_near_sp=10, w_advance=5, w_block=25,
                p_sp_unit=40, p_dead_hole_1=180, p_dead_hole_2=60, pass_threshold=-480,
                w_frontier=5, w_territory=20, p_enemy_sp=150, w_sp_anchor=10, w_enemy_overwrite=130, w_big_card=25,
            ),
        ],
        ply2_discount_pct=40,
        beam_width=6,
        mulligan_min_total_cells=36,
        mulligan_max_total_cells=62,
        mulligan_min_big_cards=2,
        mulligan_max_big_cards=3,
    )


def get_sparring_suite() -> Dict[str, WeightsConfig]:
    return {
        "OldV20": old_v20_baseline_weights(),
        "Lv3_RushWall": lv3_rush_wall_weights(),
        "Lv3_SpNuker": lv3_sp_nuker_weights(),
        "Lv3_GreedyBig": lv3_greedy_big_weights(),
    }


DEFAULT_CALIBRATED_NPC_PATH: Path = _CONFIGS_DIR / "calibrated_npc_weights.json"


def load_calibrated_npc_weights(
    path: Path = DEFAULT_CALIBRATED_NPC_PATH,
) -> Dict[str, Tuple[WeightsConfig, float]]:
    """Load calibrated Lv.3 NPC profiles (Balance / Aggressive / AccumulateSpecial).

    Returns {(style_name): (WeightsConfig, noise_temp)}, falling back cleanly to the
    built-in 1-Ply legacy NPC weights if the calibrated JSON is missing or invalid.
    """
    fallback: Dict[str, Tuple[WeightsConfig, float]] = {}
    for key, builder in (
        ("Balance", lv3_greedy_big_weights),
        ("Aggressive", lv3_rush_wall_weights),
        ("AccumulateSpecial", lv3_sp_nuker_weights),
    ):
        w = builder()
        w.ply2_discount_pct = 0
        fallback[key] = (w, 0.0)

    if not path:
        return fallback
    p = Path(path)
    if not p.is_file():
        return fallback

    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        profiles = raw.get("profiles", raw)
        out: Dict[str, Tuple[WeightsConfig, float]] = {}
        for key, (fb_w, fb_t) in fallback.items():
            entry = profiles.get(key)
            if isinstance(entry, dict) and "weights" in entry:
                w = _weights_from_dict(entry["weights"])
                temp = float(entry.get("noise_temp", 0.0))
                out[key] = (w, max(0.0, temp))
            else:
                out[key] = (fb_w, fb_t)
        return out
    except Exception:
        return fallback


def get_full_league_suite() -> Dict[str, WeightsConfig]:
    """Full 7-opponent suite: OldV20 + realistic Switch 1-Ply Lv.3 NPCs + 2-Ply Lv.3 Masters."""
    npc_rush = lv3_rush_wall_weights()
    npc_rush.ply2_discount_pct = 0
    npc_nuke = lv3_sp_nuker_weights()
    npc_nuke.ply2_discount_pct = 0
    npc_big = lv3_greedy_big_weights()
    npc_big.ply2_discount_pct = 0
    return {
        "OldV20": old_v20_baseline_weights(),
        "NPC_Lv3_Rush": npc_rush,
        "NPC_Lv3_Nuke": npc_nuke,
        "NPC_Lv3_Big": npc_big,
        "Lv3_RushWall": lv3_rush_wall_weights(),
        "Lv3_SpNuker": lv3_sp_nuker_weights(),
        "Lv3_GreedyBig": lv3_greedy_big_weights(),
    }


# ---------------------------------------------------------------------------
# Board Perspective Helpers & Match Simulator
# ---------------------------------------------------------------------------

def _swap_board_perspective_bbox(board: np.ndarray, r_sum: int, c_sum: int) -> np.ndarray:
    """Return an exact 180-degree rotated, owner-swapped board aligned to map bbox (r_sum, c_sum)."""
    out = np.full_like(board, int(BoardCell.WALL))
    # Map src [r0..r1, c0..c1] -> dst [r_sum-r1..r_sum-r0, c_sum-c1..c_sum-c0]
    src_r0 = max(0, r_sum - (BOARD_MAX_SIZE - 1))
    src_r1 = min(BOARD_MAX_SIZE - 1, r_sum)
    src_c0 = max(0, c_sum - (BOARD_MAX_SIZE - 1))
    src_c1 = min(BOARD_MAX_SIZE - 1, c_sum)

    sub = board[src_r0 : src_r1 + 1, src_c0 : src_c1 + 1]
    flipped = np.rot90(sub, k=2)
    dst_r0 = r_sum - src_r1
    dst_r1 = r_sum - src_r0
    dst_c0 = c_sum - src_c1
    dst_c1 = c_sum - src_c0

    swapped = flipped.copy()
    swapped[flipped == int(BoardCell.MY_NORMAL)] = int(BoardCell.ENEMY_NORMAL)
    swapped[flipped == int(BoardCell.MY_SPECIAL)] = int(BoardCell.ENEMY_SPECIAL)
    swapped[flipped == int(BoardCell.ENEMY_NORMAL)] = int(BoardCell.MY_NORMAL)
    swapped[flipped == int(BoardCell.ENEMY_SPECIAL)] = int(BoardCell.MY_SPECIAL)
    out[dst_r0 : dst_r1 + 1, dst_c0 : dst_c1 + 1] = swapped
    return out


def _unflip_coord_bbox(r: int, c: int, r_sum: int, c_sum: int) -> Tuple[int, int]:
    return r_sum - r, c_sum - c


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


def _make_deck_summary(remaining_deck: Sequence[HandCardInfo], enemy_sp: int = DECK_UNKNOWN) -> DeckSummary:
    has_1 = 1 if any(c.cell_count == 1 for c in remaining_deck) else 0
    has_2 = 1 if any(c.cell_count == 2 for c in remaining_deck) else 0
    rem_big = sum(1 for c in remaining_deck if c.cell_count >= 10)
    return DeckSummary(
        has_1cell_card=has_1,
        has_2cell_card=has_2,
        rem_big_cards=min(254, rem_big),
        enemy_sp=min(30, max(0, int(enemy_sp))) if enemy_sp != DECK_UNKNOWN else DECK_UNKNOWN,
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
    map_name: str = "main_street"
    brick_t3_a: int = 0
    brick_t3_b: int = 0

    @property
    def diff(self) -> int:
        return self.score_a - self.score_b


class TableturfMatchSim:
    """Fast simultaneous-turn 12-turn Tableturf Battle simulator across multiple maps & decks."""

    def __init__(self, bridge: TableturfCoreBridge) -> None:
        self.bridge = bridge
        self.maps: Dict[str, MapSpec] = build_arena_maps()
        self.decks: Dict[str, List[HandCardInfo]] = build_deck_pool()

    def play_match(
        self,
        weights_a: Optional[WeightsConfig],
        weights_b: Optional[WeightsConfig],
        seed: int = 0,
        map_name: str = "main_street",
        deck_a_name: str = "starter_balanced",
        deck_b_name: str = "starter_balanced",
        bridge_b: Optional[TableturfCoreBridge] = None,
        map_spec: Optional[MapSpec] = None,
        deck_a_cards: Optional[List[HandCardInfo]] = None,
        deck_b_cards: Optional[List[HandCardInfo]] = None,
        ctx_cfg_a: Optional[dict] = None,
        ctx_cfg_b: Optional[dict] = None,
        latencies_a_ms: Optional[List[float]] = None,
        temp_a: float = 0.0,
        temp_b: float = 0.0,
    ) -> MatchResult:
        b_engine = bridge_b if bridge_b is not None else self.bridge
        rng = random.Random(seed)
        mspec = map_spec if map_spec is not None else self.maps[map_name]
        eff_map_name = mspec.name
        board = mspec.create_initial_board()
        r_sum, c_sum = mspec.r_sum, mspec.c_sum
        center_r, center_c = mspec.center_row, mspec.center_col

        src_a = deck_a_cards if deck_a_cards is not None else self.decks[deck_a_name]
        src_b = deck_b_cards if deck_b_cards is not None else self.decks[deck_b_name]
        deck_a = [copy.deepcopy(c) for c in src_a]
        deck_b = [copy.deepcopy(c) for c in src_b]
        rng.shuffle(deck_a)
        rng.shuffle(deck_b)

        hand_a = [deck_a.pop() for _ in range(4)]
        hand_b = [deck_b.pop() for _ in range(4)]

        tracker_a = None
        tracker_b = None
        flags_a = 0
        flags_b = 0
        ro_budget_a = 0
        ro_topk_a = 0
        ro_keep_a = 0
        ro_mode_a = 0
        ro_tlim_a = 0
        ro_seed_a = 0
        ro_threads_a = 1
        ro_budget_b = 0
        ro_topk_b = 0
        ro_keep_b = 0
        ro_mode_b = 0
        ro_tlim_b = 0
        ro_seed_b = 0
        ro_threads_b = 1
        if ctx_cfg_a is not None or ctx_cfg_b is not None:
            from vision.deck_tracker import MatchDeckTracker

            if ctx_cfg_a is not None and ctx_cfg_a.get("use_tracker", True):
                tracker_a = MatchDeckTracker(known_deck=src_a, turn_debounce_frames=1)
                tracker_a.set_enemy_identity(
                    int(ctx_cfg_a.get("mode", 0)),
                    int(ctx_cfg_a.get("npc_idx", 0xFF)),
                    int(ctx_cfg_a.get("ai_style", 0)),
                )
                flags_a = int(ctx_cfg_a.get("feature_flags", 0))
                ro_budget_a = int(ctx_cfg_a.get("rollout_budget", 0))
                ro_topk_a = int(ctx_cfg_a.get("top_k", 0))
                ro_keep_a = int(ctx_cfg_a.get("halving_keep_k", 0))
                ro_mode_a = int(ctx_cfg_a.get("rollout_mode", 0))
                ro_tlim_a = int(ctx_cfg_a.get("time_limit_ms", 0))
                ro_seed_a = int(ctx_cfg_a.get("rng_seed", 0))
                ro_threads_a = max(1, int(ctx_cfg_a.get("rollout_threads", 1)))
            if ctx_cfg_b is not None and ctx_cfg_b.get("use_tracker", True):
                tracker_b = MatchDeckTracker(known_deck=src_b, turn_debounce_frames=1)
                tracker_b.set_enemy_identity(
                    int(ctx_cfg_b.get("mode", 0)),
                    int(ctx_cfg_b.get("npc_idx", 0xFF)),
                    int(ctx_cfg_b.get("ai_style", 0)),
                )
                flags_b = int(ctx_cfg_b.get("feature_flags", 0))
                ro_budget_b = int(ctx_cfg_b.get("rollout_budget", 0))
                ro_topk_b = int(ctx_cfg_b.get("top_k", 0))
                ro_keep_b = int(ctx_cfg_b.get("halving_keep_k", 0))
                ro_mode_b = int(ctx_cfg_b.get("rollout_mode", 0))
                ro_tlim_b = int(ctx_cfg_b.get("time_limit_ms", 0))
                ro_seed_b = int(ctx_cfg_b.get("rng_seed", 0))
                ro_threads_b = max(1, int(ctx_cfg_b.get("rollout_threads", 1)))

        sp_a, sp_b = 0, 0
        passes_a, passes_b = 0, 0
        brick_t3_a, brick_t3_b = 0, 0
        specials_a, specials_b = 0, 0
        activated_sp_coords: set[Tuple[int, int]] = set()

        # Optional Mulligan
        for is_a, hand, deck, w, trk, flg in (
            (True, hand_a, deck_a, weights_a, tracker_a, flags_a),
            (False, hand_b, deck_b, weights_b, tracker_b, flags_b),
        ):
            view_board = board if is_a else _swap_board_perspective_bbox(board, r_sum, c_sum)
            m_ctx = None
            if trk is not None:
                trk.update(
                    board=view_board,
                    hand=hand,
                    phase=GamePhase.MULLIGAN,
                    turn_left=12,
                )
                m_ctx = trk.build_match_context(feature_flags=flg)
            pkt_m = TableturfStatePacket(
                game_phase=GamePhase.MULLIGAN,
                turn_left=12,
                board_center_row=center_r,
                board_center_col=center_c,
                hand=hand,
                board=view_board,
            )
            dec_m = (self.bridge if is_a else b_engine).compute_best_move(pkt_m, w, match_ctx=m_ctx)
            if dec_m.action_type == AIActionType.MULLIGAN_REDRAW:
                deck.extend(hand)
                rng.shuffle(deck)
                hand[:] = [deck.pop() for _ in range(4)]

        for turn_left in range(12, 0, -1):
            view_a = board
            view_b = _swap_board_perspective_bbox(board, r_sum, c_sum)
            m_ctx_a = None
            m_ctx_b = None
            if tracker_a is not None:
                tracker_a.update(
                    board=view_a,
                    hand=hand_a,
                    phase=GamePhase.TURN_HAND,
                    turn_left=turn_left,
                    observed_enemy_sp=sp_b,
                )
                m_ctx_a = tracker_a.build_match_context(
                    feature_flags=flags_a,
                    rollout_budget=ro_budget_a,
                    top_k=ro_topk_a,
                    halving_keep_k=ro_keep_a,
                    rollout_mode=ro_mode_a,
                    time_limit_ms=ro_tlim_a,
                    rng_seed=ro_seed_a,
                )
            if tracker_b is not None:
                tracker_b.update(
                    board=view_b,
                    hand=hand_b,
                    phase=GamePhase.TURN_HAND,
                    turn_left=turn_left,
                    observed_enemy_sp=sp_a,
                )
                m_ctx_b = tracker_b.build_match_context(
                    feature_flags=flags_b,
                    rollout_budget=ro_budget_b,
                    top_k=ro_topk_b,
                    halving_keep_k=ro_keep_b,
                    rollout_mode=ro_mode_b,
                    time_limit_ms=ro_tlim_b,
                    rng_seed=ro_seed_b,
                )

            pkt_a = TableturfStatePacket(
                seq_num=13 - turn_left,
                game_phase=GamePhase.TURN_HAND,
                turn_left=turn_left,
                my_sp=sp_a,
                cursor_slot=0,
                board_center_row=center_r,
                board_center_col=center_c,
                deck_info=_make_deck_summary(deck_a, enemy_sp=sp_b),
                hand=hand_a,
                board=view_a,
            )
            pkt_b = TableturfStatePacket(
                seq_num=13 - turn_left,
                game_phase=GamePhase.TURN_HAND,
                turn_left=turn_left,
                my_sp=sp_b,
                cursor_slot=0,
                board_center_row=center_r,
                board_center_col=center_c,
                deck_info=_make_deck_summary(deck_b, enemy_sp=sp_a),
                hand=hand_b,
                board=view_b,
            )

            use_mt_a = (
                ro_threads_a > 1
                and ro_budget_a > 0
                and getattr(self.bridge, "has_rollout_api", False)
            )
            use_mt_b = (
                ro_threads_b > 1
                and ro_budget_b > 0
                and getattr(b_engine, "has_rollout_api", False)
            )
            def _pick_non_rollout(
                eng: TableturfCoreBridge,
                pkt_in: TableturfStatePacket,
                w_in: Optional[WeightsConfig],
                ctx_in: Optional[object],
                temp_val: float,
            ):
                if temp_val > 0.0:
                    cands = eng.compute_top_moves(pkt_in, w_in, max_moves=6, match_ctx=ctx_in)
                    if len(cands) >= 2:
                        scores = np.array([float(c.total_score) for c in cands], dtype=np.float64)
                        probs = np.exp(np.clip((scores - scores[0]) / max(1.0, float(temp_val)), -20.0, 0.0))
                        probs /= probs.sum()
                        r_u = rng.random()
                        acc = 0.0
                        for idx_c, pv in enumerate(probs):
                            acc += float(pv)
                            if r_u <= acc:
                                return cands[idx_c]
                        return cands[-1]
                    if cands:
                        return cands[0]
                return eng.compute_best_move(pkt_in, w_in, match_ctx=ctx_in)

            if latencies_a_ms is not None:
                t_st = time.perf_counter()
                dec_a = (
                    self.bridge.compute_best_move_rollout(
                        pkt_a, weights_a, match_ctx=m_ctx_a, num_threads=ro_threads_a
                    )
                    if use_mt_a
                    else _pick_non_rollout(self.bridge, pkt_a, weights_a, m_ctx_a, temp_a)
                )
                latencies_a_ms.append((time.perf_counter() - t_st) * 1000.0)
            else:
                dec_a = (
                    self.bridge.compute_best_move_rollout(
                        pkt_a, weights_a, match_ctx=m_ctx_a, num_threads=ro_threads_a
                    )
                    if use_mt_a
                    else _pick_non_rollout(self.bridge, pkt_a, weights_a, m_ctx_a, temp_a)
                )
            dec_b = (
                b_engine.compute_best_move_rollout(
                    pkt_b, weights_b, match_ctx=m_ctx_b, num_threads=ro_threads_b
                )
                if use_mt_b
                else _pick_non_rollout(b_engine, pkt_b, weights_b, m_ctx_b, temp_b)
            )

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
                if turn_left >= 3:
                    brick_t3_a += 1

            if dec_b.action_type == AIActionType.PLACE:
                card_b = hand_b[dec_b.card_slot]
                size_b = int(card_b.cell_count)
                if dec_b.use_sp and sp_b >= card_b.sp_cost:
                    sp_b -= int(card_b.sp_cost)
                    specials_b += 1
                for br_f, bc_f, is_sp in _extract_placed_cells(card_b, dec_b.rotation, dec_b.anchor_row, dec_b.anchor_col):
                    br, bc = _unflip_coord_bbox(br_f, bc_f, r_sum, c_sum)
                    if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE:
                        cells_b[(br, bc)] = is_sp
            else:
                sp_b = min(30, sp_b + 1)
                passes_b += 1
                if turn_left >= 3:
                    brick_t3_b += 1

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
            map_name=eff_map_name,
            brick_t3_a=brick_t3_a,
            brick_t3_b=brick_t3_b,
        )


# ---------------------------------------------------------------------------
# Multi-Core Parallel Evaluation & Match Scheduling
# ---------------------------------------------------------------------------

_V23_STAGE_FIELDS: Tuple[str, ...] = (
    "w_area", "w_sp_gain", "w_near_sp", "w_advance", "w_block",
    "p_sp_unit", "p_dead_hole_1", "p_dead_hole_2", "pass_threshold",
    "w_frontier", "w_territory", "p_enemy_sp", "w_sp_anchor",
    "w_enemy_overwrite", "w_big_card",
)
_V23_BD_FIELDS: Tuple[str, ...] = (
    "area_score", "sp_gain_score", "near_sp_score", "advance_score", "block_score",
    "sp_cost_penalty", "dead_hole_penalty", "frontier_score", "territory_score",
    "enemy_sp_penalty", "sp_anchor_score", "ply1_score", "ply2_score",
)
_V25_STAGE_FIELDS: Tuple[str, ...] = _V23_STAGE_FIELDS + ("w_mobility", "w_adversarial", "p_sp_waste")
_V25_BD_FIELDS: Tuple[str, ...] = _V23_BD_FIELDS + ("mobility_score", "adversarial_score")
_V30_STAGE_FIELDS: Tuple[str, ...] = _V25_STAGE_FIELDS + ("w_nnue",)
_V30_BD_FIELDS: Tuple[str, ...] = _V25_BD_FIELDS + ("nnue_score",)


def _make_legacy_abi_types(stage_fields: Tuple[str, ...], bd_fields: Tuple[str, ...]):
    class _Stage(ctypes.Structure):
        _fields_ = [(k, ctypes.c_int32) for k in stage_fields]

    class _Weights(ctypes.Structure):
        _fields_ = [
            ("stages", _Stage * 3),
            ("ply2_discount_pct", ctypes.c_int32),
            ("beam_width", ctypes.c_int32),
            ("mulligan_min_total_cells", ctypes.c_int32),
            ("mulligan_max_total_cells", ctypes.c_int32),
            ("mulligan_min_big_cards", ctypes.c_int32),
            ("mulligan_max_big_cards", ctypes.c_int32),
        ]

    class _BD(ctypes.Structure):
        _fields_ = [(k, ctypes.c_int32) for k in bd_fields]

    class _Dec(ctypes.Structure):
        _fields_ = [
            ("action_type", ctypes.c_uint8),
            ("card_slot", ctypes.c_uint8),
            ("rotation", ctypes.c_uint8),
            ("use_sp", ctypes.c_uint8),
            ("anchor_row", ctypes.c_int8),
            ("anchor_col", ctypes.c_int8),
            ("reserved", ctypes.c_uint8 * 2),
            ("total_score", ctypes.c_int32),
            ("breakdown", _BD),
        ]

    return _Stage, _Weights, _Dec


class _LegacyFixedAbiBridge:
    """Shared ABI-exact wrapper for frozen V2.3 (15-field), V2.5 (18-field), and V3.0 (19-field) DLLs."""

    def __init__(self, lib_path: Union[str, Path], abi: str = "v23") -> None:
        self.lib_path = Path(lib_path)
        self.abi = abi
        if abi == "v23":
            self._stage_fields, self._bd_fields = _V23_STAGE_FIELDS, _V23_BD_FIELDS
        elif abi == "v25":
            self._stage_fields, self._bd_fields = _V25_STAGE_FIELDS, _V25_BD_FIELDS
        elif abi == "v30":
            self._stage_fields, self._bd_fields = _V30_STAGE_FIELDS, _V30_BD_FIELDS
        else:
            raise ValueError(f"Unsupported legacy ABI: {abi}")
        self._StageCls, self._WeightsCls, self._DecCls = _make_legacy_abi_types(
            self._stage_fields, self._bd_fields
        )
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._lib.Tableturf_AI_ComputeBestMove.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(self._WeightsCls),
        ]
        self._lib.Tableturf_AI_ComputeBestMove.restype = self._DecCls

    def compute_best_move(
        self,
        packet: TableturfStatePacket,
        weights: Optional[WeightsConfig] = None,
        match_ctx: Optional[object] = None,
    ) -> AIDecision:
        raw = packet.pack()
        w_ptr = None
        if weights is not None:
            st_arr = (self._StageCls * 3)(
                *[
                    self._StageCls(*[int(getattr(s, k)) for k in self._stage_fields])
                    for s in weights.stages
                ]
            )
            c_w = self._WeightsCls(
                st_arr,
                int(weights.ply2_discount_pct),
                int(weights.beam_width),
                int(weights.mulligan_min_total_cells),
                int(weights.mulligan_max_total_cells),
                int(weights.mulligan_min_big_cards),
                int(weights.mulligan_max_big_cards),
            )
            w_ptr = ctypes.byref(c_w)
        c_dec = self._lib.Tableturf_AI_ComputeBestMove(raw, w_ptr)
        bd = c_dec.breakdown
        return AIDecision(
            action_type=AIActionType(int(c_dec.action_type)),
            card_slot=int(c_dec.card_slot),
            rotation=int(c_dec.rotation),
            use_sp=int(c_dec.use_sp),
            anchor_row=int(c_dec.anchor_row),
            anchor_col=int(c_dec.anchor_col),
            total_score=int(c_dec.total_score),
            breakdown=ScoreBreakdown(**{k: int(getattr(bd, k)) for k in self._bd_fields}),
        )


class LegacyV23CoreBridge(_LegacyFixedAbiBridge):
    def __init__(self, lib_path: Union[str, Path]) -> None:
        super().__init__(lib_path, abi="v23")


class LegacyV25CoreBridge(_LegacyFixedAbiBridge):
    def __init__(self, lib_path: Union[str, Path]) -> None:
        super().__init__(lib_path, abi="v25")


class LegacyV30CoreBridge(_LegacyFixedAbiBridge):
    def __init__(self, lib_path: Union[str, Path]) -> None:
        super().__init__(lib_path, abi="v30")


_WORKER_SIM: Optional[TableturfMatchSim] = None
_WORKER_LEGACY_CACHE: Dict[Tuple[str, str], Tuple[_LegacyFixedAbiBridge, TableturfMatchSim]] = {}


def _worker_init() -> None:
    global _WORKER_SIM
    bridge = TableturfCoreBridge()
    _WORKER_SIM = TableturfMatchSim(bridge)


def _worker_eval_cross_pair_batch(
    payload: Union[
        Tuple[str, Optional[dict], Optional[dict], List[Tuple[str, str, str, int]]],
        Tuple[str, str, Optional[dict], Optional[dict], List[Tuple[str, str, str, int]]],
    ]
) -> List[Tuple[str, float, int]]:
    """Run paired side-swapped cross-DLL matches (current DLL vs frozen V2.3/V2.5 DLL)."""
    assert _WORKER_SIM is not None
    if len(payload) == 4:
        opp_dll, w_chal_d, w_opp_d, sched_chunk = payload
        opp_abi = "v23"
    else:
        opp_dll, opp_abi, w_chal_d, w_opp_d, sched_chunk = payload
    cache_key = (opp_dll, opp_abi)
    if cache_key not in _WORKER_LEGACY_CACHE:
        b_opp: Union[TableturfCoreBridge, _LegacyFixedAbiBridge] = (
            TableturfCoreBridge(opp_dll)
            if opp_abi in ("v33", "v40")
            else _LegacyFixedAbiBridge(opp_dll, abi=opp_abi)
        )
        _WORKER_LEGACY_CACHE[cache_key] = (b_opp, TableturfMatchSim(b_opp))
    b_opp, sim_opp = _WORKER_LEGACY_CACHE[cache_key]
    w_chal = _weights_from_dict(w_chal_d) if w_chal_d is not None else None
    w_opp = _weights_from_dict(w_opp_d) if w_opp_d is not None else None
    out: List[Tuple[str, float, int]] = []
    for map_name, deck_a, deck_b, seed in sched_chunk:
        r1 = _WORKER_SIM.play_match(
            w_chal, w_opp, seed=seed, map_name=map_name,
            deck_a_name=deck_a, deck_b_name=deck_b, bridge_b=b_opp,
        )
        r2 = sim_opp.play_match(
            w_opp, w_chal, seed=seed, map_name=map_name,
            deck_a_name=deck_a, deck_b_name=deck_b, bridge_b=_WORKER_SIM.bridge,
        )
        d1 = r1.diff
        d2 = -r2.diff
        w1 = 1.0 if d1 > 0 else (0.5 if d1 == 0 else 0.0)
        w2 = 1.0 if d2 > 0 else (0.5 if d2 == 0 else 0.0)
        out.append((map_name, w1 + w2, d1 + d2))
    return out


def _weights_from_dict(d: dict) -> WeightsConfig:
    valid_fields = set(StageWeights.__dataclass_fields__.keys())
    stages = [
        StageWeights(**{k: int(v) for k, v in s.items() if k in valid_fields})
        for s in d["stages"]
    ]
    return WeightsConfig(
        stages=stages,
        ply2_discount_pct=int(d["ply2_discount_pct"]),
        beam_width=int(d["beam_width"]),
        mulligan_min_total_cells=int(d["mulligan_min_total_cells"]),
        mulligan_max_total_cells=int(d["mulligan_max_total_cells"]),
        mulligan_min_big_cards=int(d["mulligan_min_big_cards"]),
        mulligan_max_big_cards=int(d["mulligan_max_big_cards"]),
    )


def _worker_eval_pair_batch(
    payload: Tuple[dict, dict, List[Tuple[str, str, str, int]]]
) -> List[Tuple[str, float, int]]:
    """Run a batch of side-swapped paired matches inside a worker process."""
    assert _WORKER_SIM is not None
    w_chal = _weights_from_dict(payload[0])
    w_opp = _weights_from_dict(payload[1])
    out: List[Tuple[str, float, int]] = []
    for map_name, deck_a, deck_b, seed in payload[2]:
        # Game 1: challenger is Player A (deck_a), opponent is Player B (deck_b)
        r1 = _WORKER_SIM.play_match(w_chal, w_opp, seed=seed, map_name=map_name, deck_a_name=deck_a, deck_b_name=deck_b)
        # Game 2: opponent is Player A (deck_a), challenger is Player B (deck_b) -> exact deal & deck swap!
        r2 = _WORKER_SIM.play_match(w_opp, w_chal, seed=seed, map_name=map_name, deck_a_name=deck_a, deck_b_name=deck_b)
        d1 = r1.diff
        d2 = -r2.diff
        w1 = 1.0 if d1 > 0 else (0.5 if d1 == 0 else 0.0)
        w2 = 1.0 if d2 > 0 else (0.5 if d2 == 0 else 0.0)
        out.append((map_name, w1 + w2, d1 + d2))
    return out


DEFAULT_DECK_MATCHUPS: Tuple[Tuple[str, str], ...] = (
    ("starter_balanced", "starter_balanced"),
    ("lv3_boss_heavy", "lv3_boss_heavy"),
    ("chokepoint_rush", "chokepoint_rush"),
    ("sp_combo_control", "sp_combo_control"),
    ("starter_balanced", "lv3_boss_heavy"),
    ("chokepoint_rush", "sp_combo_control"),
)


def build_match_schedule(
    num_pairs: int,
    base_seed: int,
    maps: Sequence[str] = ARENA_MAP_NAMES,
    deck_matchups: Sequence[Tuple[str, str]] = DEFAULT_DECK_MATCHUPS,
) -> List[Tuple[str, str, str, int]]:
    """Create a deterministic, balanced multi-map + multi-deck schedule of paired games."""
    schedule: List[Tuple[str, str, str, int]] = []
    for i in range(num_pairs):
        map_name = maps[i % len(maps)]
        deck_a, deck_b = deck_matchups[(i // len(maps) + i) % len(deck_matchups)]
        seed = base_seed + i * 31
        schedule.append((map_name, deck_a, deck_b, seed))
    return schedule


def evaluate_weights_paired(
    sim: TableturfMatchSim,
    challenger: WeightsConfig,
    baseline: WeightsConfig,
    num_pairs: int = 10,
    base_seed: int = 42,
    map_name: str = "main_street",
    deck_a_name: str = "starter_balanced",
    deck_b_name: str = "starter_balanced",
) -> Tuple[float, float]:
    """Play num_pairs * 2 games swapping sides to eliminate spawn/deal bias."""
    wins = 0.0
    total_diff = 0
    total_games = num_pairs * 2

    for i in range(num_pairs):
        seed = base_seed + i * 17
        r1 = sim.play_match(
            challenger, baseline, seed=seed,
            map_name=map_name, deck_a_name=deck_a_name, deck_b_name=deck_b_name,
        )
        r2 = sim.play_match(
            baseline, challenger, seed=seed,
            map_name=map_name, deck_a_name=deck_a_name, deck_b_name=deck_b_name,
        )
        d1 = r1.diff
        d2 = -r2.diff
        total_diff += d1 + d2
        for d in (d1, d2):
            if d > 0:
                wins += 1.0
            elif d == 0:
                wins += 0.5

    return wins / total_games, total_diff / total_games


def evaluate_matchup_suite(
    challenger: WeightsConfig,
    opponent: WeightsConfig,
    schedule: Sequence[Tuple[str, str, str, int]],
    sim: Optional[TableturfMatchSim] = None,
    pool: Optional[ProcessPoolExecutor] = None,
    workers: int = 1,
) -> Tuple[float, float, Dict[str, Tuple[float, float]]]:
    """Evaluate challenger vs opponent across a multi-map/multi-deck schedule (serial or parallel).

    Returns:
        (overall_win_rate, overall_avg_diff, per_map_stats[map_name] -> (wr, diff))
    """
    if not schedule:
        return 0.5, 0.0, {}

    results: List[Tuple[str, float, int]] = []
    if pool is not None and workers > 1 and len(schedule) >= 2:
        w_chal_d = asdict(challenger)
        w_opp_d = asdict(opponent)
        n_chunks = min(len(schedule), workers * 2)
        chunks: List[List[Tuple[str, str, str, int]]] = [[] for _ in range(n_chunks)]
        for idx, item in enumerate(schedule):
            chunks[idx % n_chunks].append(item)
        payloads = [(w_chal_d, w_opp_d, ch) for ch in chunks if ch]
        for batch_res in pool.map(_worker_eval_pair_batch, payloads):
            results.extend(batch_res)
    else:
        assert sim is not None
        for map_name, deck_a, deck_b, seed in schedule:
            r1 = sim.play_match(challenger, opponent, seed=seed, map_name=map_name, deck_a_name=deck_a, deck_b_name=deck_b)
            r2 = sim.play_match(opponent, challenger, seed=seed, map_name=map_name, deck_a_name=deck_a, deck_b_name=deck_b)
            d1 = r1.diff
            d2 = -r2.diff
            w1 = 1.0 if d1 > 0 else (0.5 if d1 == 0 else 0.0)
            w2 = 1.0 if d2 > 0 else (0.5 if d2 == 0 else 0.0)
            results.append((map_name, w1 + w2, d1 + d2))

    total_games = len(results) * 2
    total_wins = sum(r[1] for r in results)
    total_diff = sum(r[2] for r in results)

    map_acc: Dict[str, List[float]] = {}
    for m_name, w_pair, d_pair in results:
        if m_name not in map_acc:
            map_acc[m_name] = [0.0, 0.0, 0.0]
        map_acc[m_name][0] += w_pair
        map_acc[m_name][1] += float(d_pair)
        map_acc[m_name][2] += 2.0

    per_map = {
        m: (vals[0] / vals[2], vals[1] / vals[2])
        for m, vals in map_acc.items()
    }
    return total_wins / total_games, total_diff / total_games, per_map


def evaluate_cross_dll_suite(
    challenger_weights: Optional[WeightsConfig],
    opponent_dll_path: Union[str, Path],
    opponent_weights: Optional[WeightsConfig],
    schedule: Sequence[Tuple[str, str, str, int]],
    sim_chal: Optional[TableturfMatchSim] = None,
    pool: Optional[ProcessPoolExecutor] = None,
    workers: int = 1,
    opp_abi: str = "v23",
) -> Tuple[float, float, Dict[str, Tuple[float, float]]]:
    """Evaluate current C99 DLL vs frozen legacy DLL (V2.3 or V2.5) across a paired schedule."""
    if not schedule:
        return 0.5, 0.0, {}

    results: List[Tuple[str, float, int]] = []
    if pool is not None and workers > 1 and len(schedule) >= 2:
        w_chal_d = asdict(challenger_weights) if challenger_weights is not None else None
        w_opp_d = asdict(opponent_weights) if opponent_weights is not None else None
        n_chunks = min(len(schedule), workers * 2)
        chunks: List[List[Tuple[str, str, str, int]]] = [[] for _ in range(n_chunks)]
        for idx, item in enumerate(schedule):
            chunks[idx % n_chunks].append(item)
        payloads = [(str(opponent_dll_path), opp_abi, w_chal_d, w_opp_d, ch) for ch in chunks if ch]
        for batch_res in pool.map(_worker_eval_cross_pair_batch, payloads):
            results.extend(batch_res)
    else:
        assert sim_chal is not None
        b_opp: Union[TableturfCoreBridge, _LegacyFixedAbiBridge] = (
            TableturfCoreBridge(opponent_dll_path)
            if opp_abi in ("v33", "v40")
            else _LegacyFixedAbiBridge(opponent_dll_path, abi=opp_abi)
        )
        sim_opp = TableturfMatchSim(b_opp)
        for map_name, deck_a, deck_b, seed in schedule:
            r1 = sim_chal.play_match(
                challenger_weights, opponent_weights, seed=seed, map_name=map_name,
                deck_a_name=deck_a, deck_b_name=deck_b, bridge_b=b_opp,
            )
            r2 = sim_opp.play_match(
                opponent_weights, challenger_weights, seed=seed, map_name=map_name,
                deck_a_name=deck_a, deck_b_name=deck_b, bridge_b=sim_chal.bridge,
            )
            d1 = r1.diff
            d2 = -r2.diff
            w1 = 1.0 if d1 > 0 else (0.5 if d1 == 0 else 0.0)
            w2 = 1.0 if d2 > 0 else (0.5 if d2 == 0 else 0.0)
            results.append((map_name, w1 + w2, d1 + d2))

    total_games = len(results) * 2
    total_wins = sum(r[1] for r in results)
    total_diff = sum(r[2] for r in results)
    map_acc: Dict[str, List[float]] = {}
    for m_name, w_pair, d_pair in results:
        if m_name not in map_acc:
            map_acc[m_name] = [0.0, 0.0, 0.0]
        map_acc[m_name][0] += w_pair
        map_acc[m_name][1] += float(d_pair)
        map_acc[m_name][2] += 2.0
    per_map = {m: (vals[0] / vals[2], vals[1] / vals[2]) for m, vals in map_acc.items()}
    return total_wins / total_games, total_diff / total_games, per_map


# ---------------------------------------------------------------------------
# Evolutionary Variation Operators (V2.1 Full 15-Dim Stage Search + Crossover)
# ---------------------------------------------------------------------------

STAGE_WEIGHT_BOUNDS: Dict[str, Tuple[int, int]] = {
    "w_area": (80, 300),
    "w_sp_gain": (0, 800),
    "w_near_sp": (0, 120),
    "w_advance": (0, 120),
    "w_block": (10, 100),
    "p_sp_unit": (0, 2500),
    "p_dead_hole_1": (0, 1200),
    "p_dead_hole_2": (0, 600),
    "pass_threshold": (-500, 500),
    # V2.1 Tactical Fields
    "w_frontier": (0, 200),
    "w_territory": (0, 200),
    "p_enemy_sp": (0, 1200),
    "w_sp_anchor": (0, 160),
    "w_enemy_overwrite": (0, 200),
    "w_big_card": (0, 160),
    # V2.4/V2.5 L1+L2 Fields
    "w_mobility": (0, 200),
    "w_adversarial": (0, 200),
    "p_sp_waste": (0, 1200),
    # V3.0 L3 NNUE Weight
    "w_nnue": (0, 900),
}


def mutate_weights(
    base: WeightsConfig,
    rng: random.Random,
    scale: float = 0.25,
    focus_stage: Optional[int] = None,
) -> WeightsConfig:
    """Produce a bounded random perturbation across V2.1 stage weights & search params.

    When focus_stage is 0, 1, or 2, performs a surgical mutation on that single game phase
    so improvements in Early/Mid/Late don't get masked by noise in other phases.
    """
    cand = copy.deepcopy(base)
    stage_indices = [focus_stage] if focus_stage in (0, 1, 2) else [0, 1, 2]
    field_prob = 0.45 if focus_stage in (0, 1, 2) else 0.28
    for idx in stage_indices:
        st = cand.stages[idx]
        for field_name, (lo, hi) in STAGE_WEIGHT_BOUNDS.items():
            if rng.random() < field_prob:
                cur = getattr(st, field_name)
                span = hi - lo
                delta = int(round(rng.gauss(0.0, span * scale * 0.32)))
                setattr(st, field_name, max(lo, min(hi, cur + delta)))

    if focus_stage is None and rng.random() < 0.25:
        cand.ply2_discount_pct = max(30, min(60, cand.ply2_discount_pct + rng.randint(-6, 6)))
    if focus_stage in (None, 0) and rng.random() < 0.20:
        cand.mulligan_min_total_cells = max(24, min(46, cand.mulligan_min_total_cells + rng.randint(-3, 3)))
        cand.mulligan_max_total_cells = max(
            cand.mulligan_min_total_cells + 12,
            min(99, cand.mulligan_max_total_cells + rng.randint(-3, 3)),
        )
    return cand


def crossover_weights(parent_a: WeightsConfig, parent_b: WeightsConfig, rng: random.Random) -> WeightsConfig:
    """Combine two elite weight profiles via stage- and field-level uniform crossover."""
    child = copy.deepcopy(parent_a)
    for i in range(3):
        if rng.random() < 0.35:
            child.stages[i] = copy.deepcopy(parent_b.stages[i])
        else:
            for field_name in STAGE_WEIGHT_BOUNDS:
                if rng.random() < 0.50:
                    setattr(child.stages[i], field_name, getattr(parent_b.stages[i], field_name))
    if rng.random() < 0.50:
        child.ply2_discount_pct = parent_b.ply2_discount_pct
    if rng.random() < 0.50:
        child.mulligan_min_total_cells = parent_b.mulligan_min_total_cells
        child.mulligan_max_total_cells = parent_b.mulligan_max_total_cells
    return child


def recombine_elites(
    elites: Sequence[WeightsConfig],
    weights: Sequence[float] = (0.40, 0.30, 0.20, 0.10),
) -> WeightsConfig:
    """Compute a weighted centroid of top elites (CMA/NES-style noise-canceling recombination)."""
    k = min(len(elites), len(weights))
    ws = list(weights[:k])
    w_sum = sum(ws)
    ws = [x / w_sum for x in ws]

    out = copy.deepcopy(elites[0])
    for st_idx in range(3):
        for field_name, (lo, hi) in STAGE_WEIGHT_BOUNDS.items():
            avg_val = sum(ws[i] * getattr(elites[i].stages[st_idx], field_name) for i in range(k))
            setattr(out.stages[st_idx], field_name, max(lo, min(hi, int(round(avg_val)))))

    out.ply2_discount_pct = max(
        30, min(60, int(round(sum(ws[i] * elites[i].ply2_discount_pct for i in range(k)))))
    )
    out.mulligan_min_total_cells = max(
        24, min(46, int(round(sum(ws[i] * elites[i].mulligan_min_total_cells for i in range(k)))))
    )
    out.mulligan_max_total_cells = max(
        out.mulligan_min_total_cells + 12,
        min(99, int(round(sum(ws[i] * elites[i].mulligan_max_total_cells for i in range(k))))),
    )
    out.beam_width = elites[0].beam_width
    return out


def _league_fitness(win_rate: float, avg_diff: float) -> float:
    """Composite objective prioritizing win rate with smooth margin tie-breaking."""
    clamped_diff = max(-40.0, min(40.0, avg_diff))
    return win_rate + 0.008 * clamped_diff


# ---------------------------------------------------------------------------
# Replay Inspector
# ---------------------------------------------------------------------------

def replay_binary_session(
    bridge: TableturfCoreBridge,
    replay_path: Path,
    weights: Optional[WeightsConfig] = None,
    max_frames: int = 20,
) -> int:
    """Replay recorded 1016B frames and print Top-4 C99 decisions & V2.1 breakdowns."""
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
                f"TOT={mv.total_score} (area={bd.area_score} terr={bd.territory_score} "
                f"fr={bd.frontier_score} sp+={bd.sp_gain_score} anc={bd.sp_anchor_score} "
                f"eSP=-{bd.enemy_sp_penalty} hole=-{bd.dead_hole_penalty} p2={bd.ply2_score})"
            )
        shown += 1
        if shown >= max_frames:
            break
    return shown


# ---------------------------------------------------------------------------
# Bench-Suite & Parallel League Training CLI
# ---------------------------------------------------------------------------

def run_bench_suite(
    candidate: WeightsConfig,
    num_pairs: int,
    base_seed: int,
    workers: int,
    sim: TableturfMatchSim,
    pool: Optional[ProcessPoolExecutor],
    label: str = "Candidate",
) -> Tuple[float, float]:
    """Evaluate candidate against OldV20 + Switch 1-Ply Lv.3 NPCs + 2-Ply Lv.3 Masters across all 6 maps."""
    suite = get_full_league_suite()
    schedule = build_match_schedule(num_pairs=num_pairs, base_seed=base_seed)
    print(
        f"\n=== Multi-Map Multi-Deck Bench Suite: {label} ({len(schedule) * 2} games/opponent, {workers} workers) ===",
        flush=True,
    )
    t0 = time.perf_counter()

    npc_wrs: List[float] = []
    npc_diffs: List[float] = []
    lv3_wrs: List[float] = []
    lv3_diffs: List[float] = []
    short_map = {
        "box_seats": "box",
        "double_diamond": "ddia",
        "double_gemini": "dgem",
        "lakefront": "lake",
        "main_street": "main",
        "thunder_point": "thun",
    }
    for opp_name, opp_w in suite.items():
        wr, diff, per_map = evaluate_matchup_suite(
            candidate, opp_w, schedule, sim=sim, pool=pool, workers=workers
        )
        map_str = " ".join(f"{short_map.get(m, m[:4])}:{v[0]*100:4.0f}%" for m, v in sorted(per_map.items()))
        print(f"  vs {opp_name:14s} | WR={wr*100:5.1f}% | diff={diff:+6.2f} | {map_str}", flush=True)
        if opp_name.startswith("NPC_Lv3_"):
            npc_wrs.append(wr)
            npc_diffs.append(diff)
        elif opp_name.startswith("Lv3_"):
            lv3_wrs.append(wr)
            lv3_diffs.append(diff)

    elapsed = time.perf_counter() - t0
    total_games = len(suite) * len(schedule) * 2
    mean_npc_wr = sum(npc_wrs) / max(1, len(npc_wrs))
    mean_npc_diff = sum(npc_diffs) / max(1, len(npc_diffs))
    mean_lv3_wr = sum(lv3_wrs) / max(1, len(lv3_wrs))
    mean_lv3_diff = sum(lv3_diffs) / max(1, len(lv3_diffs))
    print(
        f"  --> vs Switch 1-Ply Lv.3 NPCs: WR={mean_npc_wr*100:5.1f}% ({mean_npc_diff:+5.2f}) | "
        f"vs 2-Ply Lv.3 Masters: WR={mean_lv3_wr*100:5.1f}% ({mean_lv3_diff:+5.2f}) "
        f"({total_games} games in {elapsed:.1f}s = {total_games / max(elapsed, 1e-6):.1f} games/s)\n",
        flush=True,
    )
    return 0.5 * (mean_npc_wr + mean_lv3_wr), 0.5 * (mean_npc_diff + mean_lv3_diff)


# ---------------------------------------------------------------------------
# Phase 1 Statistical Gates & LOO Ablations (V3.3 over 15 Official Maps)
# ---------------------------------------------------------------------------

def wilson_ci_95(wins: float, n: int) -> Tuple[float, float]:
    """Return 95% Wilson score confidence interval (lower, upper) in [0.0, 1.0]."""
    if n <= 0:
        return 0.0, 1.0
    z = 1.959963984540054
    p = max(0.0, min(1.0, float(wins) / float(n)))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def sprt_llr(
    wins: int,
    losses: int,
    draws: int,
    elo0: float = 0.0,
    elo1: float = 15.0,
) -> Tuple[float, str]:
    """BayesElo trinomial SPRT log-likelihood ratio & decision (alpha=beta=0.05)."""
    tot = int(wins) + int(losses) + int(draws)
    if tot <= 0:
        return 0.0, "CONTINUE"

    pw = (wins + 0.5) / (tot + 1.5)
    pl = (losses + 0.5) / (tot + 1.5)
    odds_prod = ((1.0 - pw) / pw) * ((1.0 - pl) / pl)
    draw_elo = 200.0 * math.log10(max(1.0, odds_prod))

    def _be_probs(elo: float) -> Tuple[float, float, float]:
        w = 1.0 / (1.0 + math.pow(10.0, -(elo - draw_elo) / 400.0))
        l = 1.0 / (1.0 + math.pow(10.0, (elo + draw_elo) / 400.0))
        d = max(1e-9, 1.0 - w - l)
        return max(1e-9, w), max(1e-9, l), d

    w0, l0, d0 = _be_probs(elo0)
    w1, l1, d1 = _be_probs(elo1)
    llr = (
        wins * math.log(w1 / w0)
        + losses * math.log(l1 / l0)
        + draws * math.log(d1 / d0)
    )
    bound = math.log(0.95 / 0.05)  # ~2.9444
    if llr >= bound:
        return llr, "H1"
    if llr <= -bound:
        return llr, "H0"
    return llr, "CONTINUE"


@lru_cache(maxsize=1)
def _get_official_phase1_assets() -> dict:
    import tableturf_db as tdb

    ai_type_map = {"Balance": 0, "Aggressive": 1, "AccumulateSpecial": 2}
    db = tdb.load_official_db()
    map_names: List[str] = []
    maps: Dict[str, MapSpec] = {}
    for st in db["stages"]:
        code = str(st["code_name"])
        map_names.append(code)
        maps[code] = tdb.stage_to_map_spec(st)

    decks: List[List[HandCardInfo]] = []
    npc_deck_ids: List[int] = []
    npc_styles: List[int] = []
    preset = db.get("preset_decks", {})
    npcs_sorted = sorted(db["npcs"], key=lambda n: int(n["order"]))
    for npc_idx, npc in enumerate(npcs_sorted):
        card_nums = [int(x) for x in preset[str(npc["lv3_deck"])]]
        npc_deck_ids.append(len(decks))
        npc_styles.append(ai_type_map.get(str(npc.get("lv3_ai_type", "")), 0))
        decks.append(tdb.deck_ids_to_hand_list(db, card_nums))

    opt_path = _CONFIGS_DIR / "optimal_decks.json"
    extra_deck_ids: List[int] = []
    specialist_by_map: Dict[str, int] = {}
    if opt_path.is_file():
        opt = json.loads(opt_path.read_text(encoding="utf-8"))
        u_ids = opt.get("universal_deck", {}).get("card_ids")
        if isinstance(u_ids, list) and len(u_ids) == 15:
            extra_deck_ids.append(len(decks))
            decks.append(tdb.deck_ids_to_hand_list(db, [int(x) for x in u_ids]))
        for m_code, spec in opt.get("specialist_decks", {}).items():
            c_ids = spec.get("card_ids")
            if isinstance(c_ids, list) and len(c_ids) == 15:
                did = len(decks)
                decks.append(tdb.deck_ids_to_hand_list(db, [int(x) for x in c_ids]))
                extra_deck_ids.append(did)
                specialist_by_map[str(m_code)] = did

    # Deterministic balanced random official decks for wild Passerby diversity
    by_sp_tier: Dict[str, List[int]] = {"micro": [], "mid": [], "heavy": [], "nosp": []}
    for c in db["cards"]:
        num = int(c["number"])
        cc = int(c["cell_count"])
        has_sp = any("S" in row for row in c["pattern"])
        if not has_sp:
            by_sp_tier["nosp"].append(num)
        elif cc <= 5:
            by_sp_tier["micro"].append(num)
        elif cc <= 10:
            by_sp_tier["mid"].append(num)
        else:
            by_sp_tier["heavy"].append(num)

    drng = random.Random(20261201)
    passerby_deck_ids: List[int] = list(npc_deck_ids) + list(extra_deck_ids)
    for k in range(18):
        pick = (
            drng.sample(by_sp_tier["micro"], 3)
            + drng.sample(by_sp_tier["mid"], 7)
            + drng.sample(by_sp_tier["heavy"], 4)
            + drng.sample(by_sp_tier["nosp"], 1)
        )
        drng.shuffle(pick)
        passerby_deck_ids.append(len(decks))
        decks.append(tdb.deck_ids_to_hand_list(db, pick))

    return {
        "map_names": map_names,
        "maps": maps,
        "decks": decks,
        "npc_deck_ids": npc_deck_ids,
        "npc_styles": npc_styles,
        "extra_deck_ids": extra_deck_ids,
        "specialist_by_map": specialist_by_map,
        "passerby_deck_ids": passerby_deck_ids,
    }


def build_phase1_schedule(
    num_pairs: int,
    regime: str,
    base_seed: int,
) -> List[Tuple[str, str, int, int, int, int, int]]:
    """Build deterministic unbiased paired schedule across all 15 official maps.

    Returns list of (map_code, pair_kind, deck_x_id, deck_y_id, npc_x, npc_y, seed).
    """
    assets = _get_official_phase1_assets()
    map_names: List[str] = assets["map_names"]
    p_decks: List[int] = assets["passerby_deck_ids"]
    n_npc = len(assets["npc_deck_ids"])
    rng = random.Random(base_seed)
    sched: List[Tuple[str, str, int, int, int, int, int]] = []

    if regime == "mixed":
        # 50% OFFICIAL_NPC (18), 10% MIRROR (4), 40% UNKNOWN_PASSERBY (14) per 36-pair block
        pattern = ["npc"] * 18 + ["mirror"] * 4 + ["passerby"] * 14
    elif regime == "passerby":
        pattern = ["passerby"]
    elif regime == "mirror":
        pattern = ["mirror"]
    else:
        raise ValueError(f"Unsupported Phase 1 schedule regime: {regime}")

    for p_idx in range(num_pairs):
        map_code = map_names[p_idx % len(map_names)]
        local_idx = p_idx // len(map_names)
        kind = pattern[local_idx % len(pattern)]
        seed = base_seed + p_idx * 37 + 11

        if kind == "npc":
            u = (p_idx * 7 + local_idx) % n_npc
            v = (p_idx * 13 + local_idx + 1) % n_npc
            if v == u:
                v = (u + 3) % n_npc
            dx, dy = assets["npc_deck_ids"][u], assets["npc_deck_ids"][v]
            sched.append((map_code, "npc", dx, dy, u, v, seed))
        elif kind == "mirror":
            if map_code in assets["specialist_by_map"] and (local_idx % 2 == 0):
                dx = assets["specialist_by_map"][map_code]
            elif assets["extra_deck_ids"]:
                dx = assets["extra_deck_ids"][p_idx % len(assets["extra_deck_ids"])]
            else:
                dx = assets["npc_deck_ids"][p_idx % n_npc]
            sched.append((map_code, "mirror", dx, dx, 18, 18, seed))
        else:
            dx = p_decks[rng.randrange(len(p_decks))]
            dy = p_decks[rng.randrange(len(p_decks))]
            if dy == dx:
                dy = p_decks[(p_decks.index(dx) + 5) % len(p_decks)]
            sched.append((map_code, "passerby", dx, dy, 0xFF, 0xFF, seed))

    return sched


def _make_phase1_ctx_pair(
    kind: str,
    opp_npc_idx: int,
    npc_styles: Sequence[int],
    flags: Optional[int],
) -> Optional[dict]:
    if flags is None:
        return None
    if kind == "npc":
        return {
            "mode": 1,  # AI_ENEMY_MODE_OFFICIAL_NPC
            "npc_idx": int(opp_npc_idx),
            "ai_style": int(npc_styles[opp_npc_idx]),
            "feature_flags": int(flags),
        }
    if kind == "mirror":
        return {
            "mode": 2,  # AI_ENEMY_MODE_MIRROR
            "npc_idx": 18,
            "ai_style": 0,
            "feature_flags": int(flags),
        }
    return {
        "mode": 0,  # AI_ENEMY_MODE_UNKNOWN_PASSERBY
        "npc_idx": 0xFF,
        "ai_style": 0,
        "feature_flags": int(flags),
    }


def _eval_phase1_single_pair(
    sim_chal: TableturfMatchSim,
    bridge_opp: Union[TableturfCoreBridge, _LegacyFixedAbiBridge],
    sim_opp: TableturfMatchSim,
    w_chal: Optional[WeightsConfig],
    w_opp: Optional[WeightsConfig],
    flags_chal: int,
    flags_opp: Optional[int],
    assets: dict,
    item: Tuple[str, str, int, int, int, int, int],
) -> Tuple[str, int, int, int, int]:
    map_code, kind, dx, dy, nx, ny, seed = item
    mspec = assets["maps"][map_code]
    deck_x = assets["decks"][dx]
    deck_y = assets["decks"][dy]
    npc_styles = assets["npc_styles"]

    ctx_c1 = _make_phase1_ctx_pair(kind, ny, npc_styles, flags_chal)
    ctx_o1 = _make_phase1_ctx_pair(kind, nx, npc_styles, flags_opp)
    r1 = sim_chal.play_match(
        w_chal,
        w_opp,
        seed=seed,
        map_spec=mspec,
        deck_a_cards=deck_x,
        deck_b_cards=deck_y,
        bridge_b=bridge_opp,
        ctx_cfg_a=ctx_c1,
        ctx_cfg_b=ctx_o1,
    )

    ctx_c2 = _make_phase1_ctx_pair(kind, nx, npc_styles, flags_chal)
    ctx_o2 = _make_phase1_ctx_pair(kind, ny, npc_styles, flags_opp)
    r2 = sim_opp.play_match(
        w_opp,
        w_chal,
        seed=seed,
        map_spec=mspec,
        deck_a_cards=deck_x,
        deck_b_cards=deck_y,
        bridge_b=sim_chal.bridge,
        ctx_cfg_a=ctx_o2,
        ctx_cfg_b=ctx_c2,
    )

    d1 = r1.diff
    d2 = -r2.diff
    w_cnt = (1 if d1 > 0 else 0) + (1 if d2 > 0 else 0)
    l_cnt = (1 if d1 < 0 else 0) + (1 if d2 < 0 else 0)
    d_cnt = (1 if d1 == 0 else 0) + (1 if d2 == 0 else 0)
    return map_code, w_cnt, l_cnt, d_cnt, d1 + d2


def _worker_eval_phase1_batch(
    payload: Tuple[
        str,
        Optional[dict],
        Optional[dict],
        int,
        Optional[int],
        List[Tuple[str, str, int, int, int, int, int]],
    ]
) -> List[Tuple[str, int, int, int, int]]:
    assert _WORKER_SIM is not None
    opp_dll, w_chal_d, w_opp_d, flags_chal, flags_opp, chunk = payload
    assets = _get_official_phase1_assets()
    w_chal = _weights_from_dict(w_chal_d) if w_chal_d is not None else None
    w_opp = _weights_from_dict(w_opp_d) if w_opp_d is not None else None

    if opp_dll:
        key = (opp_dll, "v30")
        if key not in _WORKER_LEGACY_CACHE:
            b_opp = _LegacyFixedAbiBridge(opp_dll, abi="v30")
            _WORKER_LEGACY_CACHE[key] = (b_opp, TableturfMatchSim(b_opp))
        b_opp, sim_opp = _WORKER_LEGACY_CACHE[key]
    else:
        b_opp = _WORKER_SIM.bridge
        sim_opp = _WORKER_SIM

    out: List[Tuple[str, int, int, int, int]] = []
    for item in chunk:
        out.append(
            _eval_phase1_single_pair(
                _WORKER_SIM, b_opp, sim_opp, w_chal, w_opp, flags_chal, flags_opp, assets, item
            )
        )
    return out


def evaluate_phase1_schedule(
    *,
    challenger_weights: Optional[WeightsConfig],
    opponent_dll: str,
    opponent_weights: Optional[WeightsConfig],
    flags_chal: int,
    flags_opp: Optional[int],
    schedule: Sequence[Tuple[str, str, int, int, int, int, int]],
    sim_chal: TableturfMatchSim,
    pool: Optional[ProcessPoolExecutor],
    workers: int,
) -> Tuple[float, float, float, float, float, str, int, int, int, Dict[str, Tuple[float, float, int]]]:
    """Run paired evaluation across a Phase 1 15-map schedule and return full statistics."""
    results: List[Tuple[str, int, int, int, int]] = []
    w_chal_d = asdict(challenger_weights) if challenger_weights is not None else None
    w_opp_d = asdict(opponent_weights) if opponent_weights is not None else None

    if pool is not None and workers > 1 and len(schedule) >= 2:
        n_chunks = min(len(schedule), workers * 3)
        chunks: List[List[Tuple[str, str, int, int, int, int, int]]] = [[] for _ in range(n_chunks)]
        for idx, item in enumerate(schedule):
            chunks[idx % n_chunks].append(item)
        payloads = [
            (opponent_dll, w_chal_d, w_opp_d, flags_chal, flags_opp, ch) for ch in chunks if ch
        ]
        for batch in pool.map(_worker_eval_phase1_batch, payloads):
            results.extend(batch)
    else:
        assets = _get_official_phase1_assets()
        if opponent_dll:
            b_opp: Union[TableturfCoreBridge, _LegacyFixedAbiBridge] = _LegacyFixedAbiBridge(
                opponent_dll, abi="v30"
            )
            sim_opp = TableturfMatchSim(b_opp)
        else:
            b_opp = sim_chal.bridge
            sim_opp = sim_chal
        for item in schedule:
            results.append(
                _eval_phase1_single_pair(
                    sim_chal,
                    b_opp,
                    sim_opp,
                    challenger_weights,
                    opponent_weights,
                    flags_chal,
                    flags_opp,
                    assets,
                    item,
                )
            )

    wins_i = sum(r[1] for r in results)
    losses_i = sum(r[2] for r in results)
    draws_i = sum(r[3] for r in results)
    tot_games = wins_i + losses_i + draws_i
    score_pts = wins_i + 0.5 * draws_i
    wr = score_pts / max(1, tot_games)
    avg_diff = sum(r[4] for r in results) / max(1, tot_games)
    ci_lo, ci_hi = wilson_ci_95(score_pts, tot_games)
    llr, sprt_state = sprt_llr(wins_i, losses_i, draws_i)

    map_acc: Dict[str, List[float]] = {}
    for m_code, wi, li, di, diff_sum in results:
        if m_code not in map_acc:
            map_acc[m_code] = [0.0, 0.0, 0]
        map_acc[m_code][0] += wi + 0.5 * di
        map_acc[m_code][1] += float(diff_sum)
        map_acc[m_code][2] += wi + li + di
    per_map = {
        m: (v[0] / max(1, v[2]), v[1] / max(1, v[2]), int(v[2]))
        for m, v in map_acc.items()
    }
    return wr, avg_diff, ci_lo, ci_hi, llr, sprt_state, wins_i, losses_i, draws_i, per_map


def run_phase1_gates(
    *,
    opp_dll: str,
    pairs: int,
    workers: int,
    base_seed: int,
    base_weights: WeightsConfig,
    sim: TableturfMatchSim,
    pool: Optional[ProcessPoolExecutor],
) -> int:
    """Execute all Milestone 6 Phase 1 acceptance gates (Mixed, Passerby, 3 LOO ablations, Mirror, Latency)."""
    from py_bridge import (
        TT_FEAT_BILATERAL_ENDGAME,
        TT_FEAT_PASSERBY_WORSTCASE,
        TT_FEAT_PHASE1_DEFAULT,
        TT_FEAT_REAL_ENEMY_THREATS,
    )

    opp_path = Path(opp_dll)
    if not opp_path.is_file():
        print(f"[ERROR] Frozen V3.2 opponent DLL not found: {opp_path}", file=sys.stderr)
        return 1

    all_ok = True
    print(
        f"\n=== Milestone 6 Phase 1 (V3.3) Statistical Gates & LOO Ablations ===\n"
        f"Opponent frozen DLL: {opp_path} | pairs/gate={pairs} (N={pairs * 2} games) | workers={workers}\n",
        flush=True,
    )

    def _report_gate(name: str, stats: Tuple, min_ci_lo: float = 0.0, require_pos: bool = True) -> bool:
        wr, diff, ci_lo, ci_hi, llr, sprt_s, wi, li, di, per_map = stats
        passed = (ci_lo > min_ci_lo) if min_ci_lo > 0.0 else ((wr > 0.5 or (wr >= 0.5 and diff >= 0.0)) if require_pos else True)
        if min_ci_lo > 0.0 and sprt_s == "H1" and diff > 0.0:
            passed = True
        status = "PASS" if passed else "FAIL"
        print(
            f"  [{status}] {name:38s} | N={wi+li+di:4d} (W={wi} L={li} D={di}) | "
            f"WR={wr*100:5.2f}% [{ci_lo*100:5.2f}%, {ci_hi*100:5.2f}%] | "
            f"diff={diff:+6.2f} | LLR={llr:+5.2f} ({sprt_s})",
            flush=True,
        )
        return passed

    # Gate 1: 15-Map Mixed vs Frozen V3.2
    s_mix = build_phase1_schedule(pairs, "mixed", base_seed)
    g1 = evaluate_phase1_schedule(
        challenger_weights=base_weights,
        opponent_dll=str(opp_path),
        opponent_weights=None,
        flags_chal=TT_FEAT_PHASE1_DEFAULT,
        flags_opp=None,
        schedule=s_mix,
        sim_chal=sim,
        pool=pool,
        workers=workers,
    )
    all_ok = _report_gate("Gate 1: 15-Map Mixed vs V3.2", g1, min_ci_lo=0.50) and all_ok

    # Gate 2: 15-Map Pure UNKNOWN_PASSERBY vs Frozen V3.2
    s_pas = build_phase1_schedule(pairs, "passerby", base_seed + 100000)
    g2 = evaluate_phase1_schedule(
        challenger_weights=base_weights,
        opponent_dll=str(opp_path),
        opponent_weights=None,
        flags_chal=TT_FEAT_PHASE1_DEFAULT,
        flags_opp=None,
        schedule=s_pas,
        sim_chal=sim,
        pool=pool,
        workers=workers,
    )
    ok2 = _report_gate("Gate 2: 15-Map UNKNOWN_PASSERBY vs V3.2", g2, min_ci_lo=0.50) and (g2[1] > 0.0)
    all_ok = ok2 and all_ok

    # Gate 3: 3 Mandatory LOO Ablations (same V3.3 DLL, +/- single feature)
    ablations = [
        (
            "LOO -REAL_ENEMY_THREATS (0x3 vs 0x2)",
            s_mix,
            TT_FEAT_PHASE1_DEFAULT & (~TT_FEAT_REAL_ENEMY_THREATS),
            True,
        ),
        (
            "LOO -BILATERAL_ENDGAME (0x3 vs 0x1)",
            build_phase1_schedule(pairs, "mixed", base_seed + 200000),
            TT_FEAT_PHASE1_DEFAULT & (~TT_FEAT_BILATERAL_ENDGAME),
            True,
        ),
        (
            "LOO Exclusion +PASSERBY_WC (0x3 vs 0x7)",
            build_phase1_schedule(pairs, "passerby", base_seed + 300000),
            TT_FEAT_PHASE1_DEFAULT | TT_FEAT_PASSERBY_WORSTCASE,
            False,
        ),
    ]
    for abl_name, abl_sched, abl_flags, req_nonneg_diff in ablations:
        res_abl = evaluate_phase1_schedule(
            challenger_weights=base_weights,
            opponent_dll="",
            opponent_weights=base_weights,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=abl_flags,
            schedule=abl_sched,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        ok_a = _report_gate(abl_name, res_abl, min_ci_lo=0.0, require_pos=req_nonneg_diff)
        ok_a = ok_a and (res_abl[0] >= 0.50) and ((not req_nonneg_diff) or (res_abl[1] >= 0.0))
        all_ok = ok_a and all_ok

    # Gate 4A: 48-Game Exact Mirror Self-Play Symmetry
    s_mir = build_phase1_schedule(24, "mirror", base_seed + 400000)
    g4_mir = evaluate_phase1_schedule(
        challenger_weights=base_weights,
        opponent_dll="",
        opponent_weights=base_weights,
        flags_chal=TT_FEAT_PHASE1_DEFAULT,
        flags_opp=TT_FEAT_PHASE1_DEFAULT,
        schedule=s_mir,
        sim_chal=sim,
        pool=pool,
        workers=workers,
    )
    mir_ok = (abs(g4_mir[0] - 0.5) < 1e-9) and (abs(g4_mir[1]) < 1e-9)
    print(
        f"  [{'PASS' if mir_ok else 'FAIL'}] {'Gate 4A: 48g Mirror Self-Play Symmetry':38s} | "
        f"WR={g4_mir[0]*100:5.2f}% | diff={g4_mir[1]:+6.2f}",
        flush=True,
    )
    all_ok = mir_ok and all_ok

    # Gate 4B: Single-threaded Compute Latency across all 15 official maps
    assets = _get_official_phase1_assets()
    latencies: List[float] = []
    for idx_m, m_code in enumerate(assets["map_names"]):
        dx = assets["npc_deck_ids"][idx_m % len(assets["npc_deck_ids"])]
        dy = assets["npc_deck_ids"][(idx_m + 5) % len(assets["npc_deck_ids"])]
        ctx_m = _make_phase1_ctx_pair("npc", (idx_m + 5) % len(assets["npc_deck_ids"]), assets["npc_styles"], TT_FEAT_PHASE1_DEFAULT)
        ctx_o = _make_phase1_ctx_pair("npc", idx_m % len(assets["npc_deck_ids"]), assets["npc_styles"], TT_FEAT_PHASE1_DEFAULT)
        sim.play_match(
            base_weights,
            base_weights,
            seed=base_seed + 500000 + idx_m,
            map_spec=assets["maps"][m_code],
            deck_a_cards=assets["decks"][dx],
            deck_b_cards=assets["decks"][dy],
            ctx_cfg_a=ctx_m,
            ctx_cfg_b=ctx_o,
            latencies_a_ms=latencies,
        )
    lat_sorted = sorted(latencies)
    mean_ms = sum(lat_sorted) / max(1, len(lat_sorted))
    p95_ms = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]
    max_ms = lat_sorted[-1] if lat_sorted else 0.0
    lat_ok = mean_ms <= 12.0
    print(
        f"  [{'PASS' if lat_ok else 'FAIL'}] {'Gate 4B: C99 Latency (15 maps, 1T)':38s} | "
        f"mean={mean_ms:5.2f} ms/turn | p95={p95_ms:5.2f} ms | max={max_ms:5.2f} ms (turns={len(latencies)})",
        flush=True,
    )
    all_ok = lat_ok and all_ok
    print(f"\nOverall Phase 1 Gates Status: {'ALL PASSED' if all_ok else 'FAILED'}\n", flush=True)
    return 0 if all_ok else 2


# ---------------------------------------------------------------------------
# Phase 2 (V3.4) Rollout Profiling, Ablation & Unseen-Deck Benchmarks
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _get_unseen_player_deck_numbers(seed: int = 20261202) -> Tuple[Tuple[int, ...], ...]:
    import tableturf_db as tdb

    db = tdb.load_official_db()
    preset = db.get("preset_decks", {})
    npc_sigs = {
        tuple(sorted(int(x) for x in preset[str(npc["lv3_deck"])]))
        for npc in db["npcs"]
        if str(npc["lv3_deck"]) in preset
    }

    by_tier: Dict[str, List[Tuple[int, int]]] = {"micro": [], "mid": [], "heavy": [], "nosp": []}
    for c in db["cards"]:
        num = int(c["number"])
        cc = int(c["cell_count"])
        has_sp = any("S" in row for row in c["pattern"])
        if not has_sp:
            by_tier["nosp"].append((num, cc))
        elif cc <= 5:
            by_tier["micro"].append((num, cc))
        elif cc <= 10:
            by_tier["mid"].append((num, cc))
        else:
            by_tier["heavy"].append((num, cc))

    rng = random.Random(int(seed))
    seen_sigs = set(npc_sigs)
    out_decks: List[Tuple[int, ...]] = []

    def _sample_archetype(n_micro: int, n_mid: int, n_heavy: int, n_nosp: int, min_c: int, max_c: int) -> None:
        for _ in range(1000):
            picked = (
                rng.sample(by_tier["micro"], n_micro)
                + rng.sample(by_tier["mid"], n_mid)
                + rng.sample(by_tier["heavy"], n_heavy)
                + (rng.sample(by_tier["nosp"], n_nosp) if n_nosp > 0 else [])
            )
            tot_cells = sum(item[1] for item in picked)
            if not (min_c <= tot_cells <= max_c):
                continue
            nums = [item[0] for item in picked]
            sig = tuple(sorted(nums))
            if sig in seen_sigs or len(set(nums)) != 15:
                continue
            seen_sigs.add(sig)
            rng.shuffle(nums)
            out_decks.append(tuple(nums))
            return
        raise RuntimeError(f"Failed to sample unseen player deck ({min_c}..{max_c} cells)")

    # 12 high-scoring 135c..165c power decks
    for i in range(12):
        if i % 2 == 0:
            _sample_archetype(2, 7, 6, 0, 135, 165)
        else:
            _sample_archetype(3, 6, 6, 0, 135, 165)

    # 10 compact agile decks (100c..130c)
    for i in range(10):
        if i % 2 == 0:
            _sample_archetype(5, 7, 3, 0, 100, 130)
        else:
            _sample_archetype(4, 8, 3, 0, 100, 130)

    # 8 nuke-equipped high-scoring decks (135c..160c, 1..2 12c/3sp no-SP nukes)
    for i in range(8):
        if i % 2 == 0:
            _sample_archetype(2, 7, 5, 1, 135, 160)
        else:
            _sample_archetype(2, 6, 5, 2, 135, 160)

    return tuple(out_decks)


def build_unseen_player_decks(seed: int = 20261202) -> List[List[HandCardInfo]]:
    """Build 30 diverse unseen high-scoring player decks disjoint from official NPC decks."""
    import tableturf_db as tdb

    db = tdb.load_official_db()
    deck_nums = _get_unseen_player_deck_numbers(seed)
    return [tdb.deck_ids_to_hand_list(db, list(nums)) for nums in deck_nums]


def _make_phase2_ctx_cfg(
    kind: str,
    opp_npc_idx: int,
    npc_styles: Sequence[int],
    flags: Optional[int],
    rollout_cfg: Optional[dict],
) -> Optional[dict]:
    cfg = _make_phase1_ctx_pair(kind, opp_npc_idx, npc_styles, flags)
    if cfg is None:
        return None
    if rollout_cfg:
        for k in (
            "rollout_budget",
            "top_k",
            "halving_keep_k",
            "rollout_mode",
            "time_limit_ms",
            "rng_seed",
            "rollout_threads",
        ):
            if k in rollout_cfg:
                cfg[k] = int(rollout_cfg[k])
    return cfg


def _eval_phase2_single_pair(
    sim_chal: TableturfMatchSim,
    bridge_opp: Union[TableturfCoreBridge, _LegacyFixedAbiBridge],
    sim_opp: TableturfMatchSim,
    w_chal: Optional[WeightsConfig],
    w_opp: Optional[WeightsConfig],
    flags_chal: int,
    flags_opp: Optional[int],
    ro_chal: Optional[dict],
    ro_opp: Optional[dict],
    assets: dict,
    item: Tuple[str, str, int, int, int, int, int],
    decks_a_override: Optional[List[List[HandCardInfo]]] = None,
    decks_b_override: Optional[List[List[HandCardInfo]]] = None,
) -> Tuple[str, int, int, int, int, float, int, int, int, int, int]:
    map_code, kind, dx, dy, nx, ny, seed = item
    mspec = assets["maps"][map_code]
    deck_x = (decks_a_override[dx] if decks_a_override is not None else assets["decks"][dx])
    deck_y = (decks_b_override[dy] if decks_b_override is not None else assets["decks"][dy])
    npc_styles = assets["npc_styles"]

    ctx_c1 = _make_phase2_ctx_cfg(kind, ny, npc_styles, flags_chal, ro_chal)
    ctx_o1 = _make_phase2_ctx_cfg(kind, nx, npc_styles, flags_opp, ro_opp)
    lats_a: List[float] = []
    r1 = sim_chal.play_match(
        w_chal,
        w_opp,
        seed=seed,
        map_spec=mspec,
        deck_a_cards=deck_x,
        deck_b_cards=deck_y,
        bridge_b=bridge_opp,
        ctx_cfg_a=ctx_c1,
        ctx_cfg_b=ctx_o1,
        latencies_a_ms=lats_a,
    )

    ctx_c2 = _make_phase2_ctx_cfg(kind, nx, npc_styles, flags_chal, ro_chal)
    ctx_o2 = _make_phase2_ctx_cfg(kind, ny, npc_styles, flags_opp, ro_opp)
    r2 = sim_opp.play_match(
        w_opp,
        w_chal,
        seed=seed,
        map_spec=mspec,
        deck_a_cards=deck_x,
        deck_b_cards=deck_y,
        bridge_b=sim_chal.bridge,
        ctx_cfg_a=ctx_o2,
        ctx_cfg_b=ctx_c2,
    )

    d1 = r1.diff
    d2 = -r2.diff
    w_cnt = (1 if d1 > 0 else 0) + (1 if d2 > 0 else 0)
    l_cnt = (1 if d1 < 0 else 0) + (1 if d2 < 0 else 0)
    d_cnt = (1 if d1 == 0 else 0) + (1 if d2 == 0 else 0)
    cb_m = (1 if r1.brick_t3_a > 0 else 0) + (1 if r2.brick_t3_b > 0 else 0)
    cb_t = int(r1.brick_t3_a + r2.brick_t3_b)
    op_m = (1 if r1.passes_b > 0 else 0) + (1 if r2.passes_a > 0 else 0)
    op_t = int(r1.passes_b + r2.passes_a)
    return map_code, w_cnt, l_cnt, d_cnt, d1 + d2, sum(lats_a), len(lats_a), cb_m, cb_t, op_m, op_t


def _worker_eval_phase2_batch(
    payload: Tuple[
        str,
        str,
        Optional[dict],
        Optional[dict],
        int,
        Optional[int],
        Optional[dict],
        Optional[dict],
        int,
        bool,
        List[Tuple[str, str, int, int, int, int, int]],
    ]
) -> List[Tuple[str, int, int, int, int, float, int, int, int, int, int]]:
    assert _WORKER_SIM is not None
    (
        opp_dll,
        opp_abi,
        w_chal_d,
        w_opp_d,
        flags_chal,
        flags_opp,
        ro_chal,
        ro_opp,
        unseen_seed,
        use_unseen_decks,
        chunk,
    ) = payload
    assets = _get_official_phase1_assets()
    unseen_decks = build_unseen_player_decks(unseen_seed) if use_unseen_decks else None
    w_chal = _weights_from_dict(w_chal_d) if w_chal_d is not None else None
    w_opp = _weights_from_dict(w_opp_d) if w_opp_d is not None else None

    if opp_dll:
        key = (opp_dll, opp_abi)
        if key not in _WORKER_LEGACY_CACHE:
            b_opp: Union[TableturfCoreBridge, _LegacyFixedAbiBridge] = (
                TableturfCoreBridge(opp_dll)
                if opp_abi in ("v33", "v40")
                else _LegacyFixedAbiBridge(opp_dll, abi=opp_abi)
            )
            _WORKER_LEGACY_CACHE[key] = (b_opp, TableturfMatchSim(b_opp))
        b_opp, sim_opp = _WORKER_LEGACY_CACHE[key]
    else:
        b_opp = _WORKER_SIM.bridge
        sim_opp = _WORKER_SIM

    out: List[Tuple[str, int, int, int, int, float, int, int, int, int, int]] = []
    for item in chunk:
        out.append(
            _eval_phase2_single_pair(
                _WORKER_SIM,
                b_opp,
                sim_opp,
                w_chal,
                w_opp,
                flags_chal,
                flags_opp,
                ro_chal,
                ro_opp,
                assets,
                item,
                decks_a_override=unseen_decks,
                decks_b_override=unseen_decks,
            )
        )
    return out


def evaluate_phase2_schedule(
    *,
    challenger_weights: Optional[WeightsConfig],
    opponent_dll: str,
    opp_abi: str = "v33",
    opponent_weights: Optional[WeightsConfig],
    flags_chal: int,
    flags_opp: Optional[int],
    ro_chal: Optional[dict],
    ro_opp: Optional[dict],
    schedule: Sequence[Tuple[str, str, int, int, int, int, int]],
    sim_chal: TableturfMatchSim,
    pool: Optional[ProcessPoolExecutor],
    workers: int,
    use_unseen_decks: bool = False,
    unseen_seed: int = 20261202,
) -> dict:
    """Run paired evaluation for Phase 2 and return full global + per-map + latency metrics."""
    results: List[Tuple[str, int, int, int, int, float, int, int, int, int, int]] = []
    w_chal_d = asdict(challenger_weights) if challenger_weights is not None else None
    w_opp_d = asdict(opponent_weights) if opponent_weights is not None else None

    if pool is not None and workers > 1 and len(schedule) >= 2:
        n_chunks = min(len(schedule), workers * 3)
        chunks: List[List[Tuple[str, str, int, int, int, int, int]]] = [[] for _ in range(n_chunks)]
        for idx, item in enumerate(schedule):
            chunks[idx % n_chunks].append(item)
        payloads = [
            (
                opponent_dll,
                opp_abi,
                w_chal_d,
                w_opp_d,
                flags_chal,
                flags_opp,
                ro_chal,
                ro_opp,
                unseen_seed,
                use_unseen_decks,
                ch,
            )
            for ch in chunks
            if ch
        ]
        for batch in pool.map(_worker_eval_phase2_batch, payloads):
            results.extend(batch)
    else:
        assets = _get_official_phase1_assets()
        unseen_decks = build_unseen_player_decks(unseen_seed) if use_unseen_decks else None
        if opponent_dll:
            b_opp: Union[TableturfCoreBridge, _LegacyFixedAbiBridge] = (
                TableturfCoreBridge(opponent_dll)
                if opp_abi in ("v33", "v40")
                else _LegacyFixedAbiBridge(opponent_dll, abi=opp_abi)
            )
            sim_opp = TableturfMatchSim(b_opp)
        else:
            b_opp = sim_chal.bridge
            sim_opp = sim_chal
        try:
            for item in schedule:
                results.append(
                    _eval_phase2_single_pair(
                        sim_chal,
                        b_opp,
                        sim_opp,
                        challenger_weights,
                        opponent_weights,
                        flags_chal,
                        flags_opp,
                        ro_chal,
                        ro_opp,
                        assets,
                        item,
                        decks_a_override=unseen_decks,
                        decks_b_override=unseen_decks,
                    )
                )
        finally:
            if opponent_dll and hasattr(b_opp, "close"):
                b_opp.close()

    wins_i = sum(r[1] for r in results)
    losses_i = sum(r[2] for r in results)
    draws_i = sum(r[3] for r in results)
    tot_games = wins_i + losses_i + draws_i
    score_pts = wins_i + 0.5 * draws_i
    wr = score_pts / max(1, tot_games)
    avg_diff = sum(r[4] for r in results) / max(1, tot_games)
    ci_lo, ci_hi = wilson_ci_95(score_pts, tot_games)
    llr, sprt_state = sprt_llr(wins_i, losses_i, draws_i)
    lat_sum = sum(r[5] for r in results)
    lat_cnt = sum(r[6] for r in results)
    mean_lat_ms = lat_sum / max(1, lat_cnt)
    cb_m_tot = sum(r[7] for r in results)
    cb_t_tot = sum(r[8] for r in results)
    op_m_tot = sum(r[9] for r in results)
    op_t_tot = sum(r[10] for r in results)

    map_acc: Dict[str, List[float]] = {}
    for m_code, wi, li, di, diff_sum, _, _, *_ in results:
        if m_code not in map_acc:
            map_acc[m_code] = [0.0, 0.0, 0]
        map_acc[m_code][0] += wi + 0.5 * di
        map_acc[m_code][1] += float(diff_sum)
        map_acc[m_code][2] += wi + li + di

    per_map = {}
    for m_code, vals in sorted(map_acc.items()):
        m_n = int(vals[2])
        m_wr = vals[0] / max(1, m_n)
        m_ci_lo, m_ci_hi = wilson_ci_95(vals[0], m_n)
        per_map[m_code] = {
            "wr": m_wr,
            "diff": vals[1] / max(1, m_n),
            "games": m_n,
            "ci_lo": m_ci_lo,
            "ci_hi": m_ci_hi,
        }

    return {
        "wins": wins_i,
        "losses": losses_i,
        "draws": draws_i,
        "games": tot_games,
        "wr": wr,
        "avg_diff": avg_diff,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "llr": llr,
        "sprt": sprt_state,
        "mean_lat_ms": mean_lat_ms,
        "chal_brick_t3_rate": cb_m_tot / max(1, tot_games),
        "chal_brick_t3_per_game": cb_t_tot / max(1, tot_games),
        "opp_pass_rate": op_m_tot / max(1, tot_games),
        "opp_pass_per_game": op_t_tot / max(1, tot_games),
        "per_map": per_map,
    }


def _collect_profile_snapshots(
    bridge: TableturfCoreBridge,
    base_weights: WeightsConfig,
    seed_base: int = 20261202,
) -> List[Tuple[str, int, TableturfStatePacket, object]]:
    from py_bridge import TT_FEAT_PHASE1_DEFAULT
    from vision.deck_tracker import MatchDeckTracker

    assets = _get_official_phase1_assets()
    map_names: List[str] = assets["map_names"]
    n_npc = len(assets["npc_deck_ids"])
    snapshots: List[Tuple[str, int, TableturfStatePacket, object]] = []
    target_turns = {11, 7, 3}

    for idx_m, m_code in enumerate(map_names):
        mspec = assets["maps"][m_code]
        dx = assets["npc_deck_ids"][idx_m % n_npc]
        dy = assets["npc_deck_ids"][(idx_m + 5) % n_npc]
        src_a = assets["decks"][dx]
        src_b = assets["decks"][dy]
        rng = random.Random(seed_base + idx_m * 97)
        deck_a = [copy.deepcopy(c) for c in src_a]
        deck_b = [copy.deepcopy(c) for c in src_b]
        rng.shuffle(deck_a)
        rng.shuffle(deck_b)
        hand_a = [deck_a.pop() for _ in range(4)]
        hand_b = [deck_b.pop() for _ in range(4)]

        tracker_a = MatchDeckTracker(known_deck=src_a, turn_debounce_frames=1)
        tracker_b = MatchDeckTracker(known_deck=src_b, turn_debounce_frames=1)
        if idx_m % 2 == 0:
            tracker_a.set_enemy_identity(0, 0xFF, 0)  # UNKNOWN_PASSERBY
        else:
            opp_npc = (idx_m + 5) % n_npc
            tracker_a.set_enemy_identity(1, opp_npc, int(assets["npc_styles"][opp_npc]))
        tracker_b.set_enemy_identity(1, idx_m % n_npc, int(assets["npc_styles"][idx_m % n_npc]))

        board = mspec.create_initial_board()
        r_sum, c_sum = mspec.r_sum, mspec.c_sum
        center_r, center_c = mspec.center_row, mspec.center_col
        sp_a, sp_b = 0, 0
        activated_sp: set[Tuple[int, int]] = set()

        for turn_left in range(12, 0, -1):
            view_a = board
            view_b = _swap_board_perspective_bbox(board, r_sum, c_sum)
            tracker_a.update(
                board=view_a, hand=hand_a, phase=GamePhase.TURN_HAND, turn_left=turn_left, observed_enemy_sp=sp_b
            )
            tracker_b.update(
                board=view_b, hand=hand_b, phase=GamePhase.TURN_HAND, turn_left=turn_left, observed_enemy_sp=sp_a
            )
            m_ctx_a = tracker_a.build_match_context(feature_flags=TT_FEAT_PHASE1_DEFAULT)
            m_ctx_b = tracker_b.build_match_context(feature_flags=TT_FEAT_PHASE1_DEFAULT)
            pkt_a = TableturfStatePacket(
                seq_num=13 - turn_left,
                game_phase=GamePhase.TURN_HAND,
                turn_left=turn_left,
                my_sp=sp_a,
                cursor_slot=0,
                board_center_row=center_r,
                board_center_col=center_c,
                deck_info=_make_deck_summary(deck_a, enemy_sp=sp_b),
                hand=hand_a,
                board=view_a,
            )
            pkt_b = TableturfStatePacket(
                seq_num=13 - turn_left,
                game_phase=GamePhase.TURN_HAND,
                turn_left=turn_left,
                my_sp=sp_b,
                cursor_slot=0,
                board_center_row=center_r,
                board_center_col=center_c,
                deck_info=_make_deck_summary(deck_b, enemy_sp=sp_a),
                hand=hand_b,
                board=view_b,
            )
            if turn_left in target_turns:
                snapshots.append((m_code, turn_left, copy.deepcopy(pkt_a), copy.deepcopy(m_ctx_a)))

            dec_a = bridge.compute_best_move(pkt_a, base_weights, match_ctx=m_ctx_a)
            dec_b = bridge.compute_best_move(pkt_b, base_weights, match_ctx=m_ctx_b)

            cells_a: Dict[Tuple[int, int], bool] = {}
            cells_b: Dict[Tuple[int, int], bool] = {}
            size_a, size_b = 99, 99
            if dec_a.action_type == AIActionType.PLACE:
                card_a = hand_a[dec_a.card_slot]
                size_a = int(card_a.cell_count)
                if dec_a.use_sp and sp_a >= card_a.sp_cost:
                    sp_a -= int(card_a.sp_cost)
                for br, bc, is_sp in _extract_placed_cells(card_a, dec_a.rotation, dec_a.anchor_row, dec_a.anchor_col):
                    if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE:
                        cells_a[(br, bc)] = is_sp
            else:
                sp_a = min(30, sp_a + 1)

            if dec_b.action_type == AIActionType.PLACE:
                card_b = hand_b[dec_b.card_slot]
                size_b = int(card_b.cell_count)
                if dec_b.use_sp and sp_b >= card_b.sp_cost:
                    sp_b -= int(card_b.sp_cost)
                for br_f, bc_f, is_sp in _extract_placed_cells(card_b, dec_b.rotation, dec_b.anchor_row, dec_b.anchor_col):
                    br, bc = _unflip_coord_bbox(br_f, bc_f, r_sum, c_sum)
                    if 0 <= br < BOARD_MAX_SIZE and 0 <= bc < BOARD_MAX_SIZE:
                        cells_b[(br, bc)] = is_sp
            else:
                sp_b = min(30, sp_b + 1)

            for coord in set(cells_a.keys()) | set(cells_b.keys()):
                r, c = coord
                in_a, in_b = coord in cells_a, coord in cells_b
                if in_a and not in_b:
                    board[r, c] = int(BoardCell.MY_SPECIAL if cells_a[coord] else BoardCell.MY_NORMAL)
                elif in_b and not in_a:
                    board[r, c] = int(BoardCell.ENEMY_SPECIAL if cells_b[coord] else BoardCell.ENEMY_NORMAL)
                else:
                    spa, spb = cells_a[coord], cells_b[coord]
                    at_a = bool(dec_a.action_type == AIActionType.PLACE and dec_a.use_sp)
                    at_b = bool(dec_b.action_type == AIActionType.PLACE and dec_b.use_sp)
                    if spa and spb:
                        board[r, c] = int(BoardCell.WALL)
                    elif spa:
                        board[r, c] = int(BoardCell.MY_SPECIAL)
                    elif spb:
                        board[r, c] = int(BoardCell.ENEMY_SPECIAL)
                    elif at_a and not at_b:
                        board[r, c] = int(BoardCell.MY_NORMAL)
                    elif at_b and not at_a:
                        board[r, c] = int(BoardCell.ENEMY_NORMAL)
                    elif size_a < size_b:
                        board[r, c] = int(BoardCell.MY_NORMAL)
                    elif size_b < size_a:
                        board[r, c] = int(BoardCell.ENEMY_NORMAL)
                    else:
                        board[r, c] = int(BoardCell.WALL)

            for r in range(BOARD_MAX_SIZE):
                for c in range(BOARD_MAX_SIZE):
                    cell = int(board[r, c])
                    if cell in (int(BoardCell.MY_SPECIAL), int(BoardCell.ENEMY_SPECIAL)):
                        if (r, c) not in activated_sp and _is_8nb_filled(board, r, c):
                            activated_sp.add((r, c))
                            if cell == int(BoardCell.MY_SPECIAL):
                                sp_a = min(30, sp_a + 1)
                            else:
                                sp_b = min(30, sp_b + 1)
            if 0 <= dec_a.card_slot < 4:
                hand_a[dec_a.card_slot] = deck_a.pop() if deck_a else HandCardInfo()
            if 0 <= dec_b.card_slot < 4:
                hand_b[dec_b.card_slot] = deck_b.pop() if deck_b else HandCardInfo()

    return snapshots


def run_phase2_profile(
    *,
    bridge: TableturfCoreBridge,
    base_weights: WeightsConfig,
    seed: int = 20261202,
    mode_filter: Optional[Sequence[int]] = None,
) -> int:
    """Profile 1-thread C99 hotspot breakdown and PC multi-thread scaling across all 15 official maps."""
    from py_bridge import RolloutMode, RolloutProfileCounters

    snapshots = _collect_profile_snapshots(bridge, base_weights, seed_base=seed)
    print(
        f"\n=== Phase 2 (V3.4) Rollout Profiling ({len(snapshots)} snapshots across 15 official maps: T11/T7/T3) ===",
        flush=True,
    )

    def _lat_stats(xs: List[float]) -> Tuple[float, float, float, float]:
        if not xs:
            return 0.0, 0.0, 0.0, 0.0
        s = sorted(xs)
        return (
            sum(s) / len(s),
            s[len(s) // 2],
            s[min(len(s) - 1, int(0.95 * len(s)))],
            s[-1],
        )

    # Part A: 1-Thread Hotspot Breakdown at budget=1600
    print("\n[Part A] 1-Thread C99 Hotspot Breakdown (budget=1600, top_k=12, keep_k=4):", flush=True)
    all_modes = (
        (RolloutMode.FULL_T1, "FULL_T1"),
        (RolloutMode.EARLY_NNUE_D4, "EARLY_NNUE_D4"),
        (RolloutMode.EARLY_NNUE_D3, "EARLY_NNUE_D3"),
        (RolloutMode.MID_LATE_ONLY, "MID_LATE_ONLY"),
        (RolloutMode.ALL_NNUE_D4, "ALL_NNUE_D4"),
        (RolloutMode.ALL_NNUE_D3, "ALL_NNUE_D3"),
    )
    allowed_set = set(int(x) for x in mode_filter) if mode_filter else None
    modes = tuple((m, n) for (m, n) in all_modes if allowed_set is None or int(m) in allowed_set)
    for mode_enum, mode_name in modes:
        by_turn: Dict[int, List[float]] = {11: [], 7: [], 3: []}
        all_tot: List[float] = []
        prep_l: List[float] = []
        s1_l: List[float] = []
        s2_l: List[float] = []
        prof = RolloutProfileCounters()
        rollout_ms_sum = 0.0

        for _, t_left, pkt, base_ctx in snapshots:
            ctx_m = copy.deepcopy(base_ctx)
            ctx_m.budget.rollout_budget = 1600
            ctx_m.budget.top_k = 12
            ctx_m.budget.halving_keep_k = 4
            ctx_m.budget.reserved_mode = int(mode_enum)
            _, info = bridge.compute_ranked_moves_rollout(
                pkt, base_weights, match_ctx=ctx_m, max_moves=1, num_threads=1, collect_profile=True
            )
            by_turn[t_left].append(float(info["total_ms"]))
            all_tot.append(float(info["total_ms"]))
            prep_l.append(float(info["prep_ms"]))
            s1_l.append(float(info["stage1_ms"]))
            s2_l.append(float(info["stage2_ms"]))
            rollout_ms_sum += float(info["stage1_ms"]) + float(info["stage2_ms"])
            prof.add_inplace(info["profile"])

        om, op50, op95, omax = _lat_stats(all_tot)
        t11_m = _lat_stats(by_turn[11])[0]
        t7_m = _lat_stats(by_turn[7])[0]
        t3_m = _lat_stats(by_turn[3])[0]
        pm = sum(prep_l) / max(1, len(prep_l))
        s1m = sum(s1_l) / max(1, len(s1_l))
        s2m = sum(s2_l) / max(1, len(s2_l))
        us_game = (rollout_ms_sum * 1000.0) / max(1, prof.games_run)
        us_turn = (rollout_ms_sum * 1000.0) / max(1, prof.turns_simulated)
        tot_anc = prof.normal_anchors_tested + prof.sp_anchors_tested
        tot_leg = prof.normal_legal_moves + prof.sp_legal_moves
        ns_anc = (rollout_ms_sum * 1e6) / max(1, tot_anc)
        print(
            f"  {mode_name:14s} | mean={om:6.1f}ms (p50={op50:5.1f} p95={op95:6.1f} max={omax:6.1f}) | "
            f"T11={t11_m:6.1f} T7={t7_m:6.1f} T3={t3_m:5.1f} | "
            f"prep={pm:4.1f} s1={s1m:5.1f} s2={s2m:5.1f}\n"
            f"                 counters: games={prof.games_run} turns={prof.turns_simulated} "
            f"anc={tot_anc} (legal={tot_leg}) nnue={prof.nnue_leaf_evals} | "
            f"{us_game:5.1f} us/game, {us_turn:5.1f} us/sim_turn, {ns_anc:4.1f} ns/anc",
            flush=True,
        )

    # Warm up worker pool once before measuring MT scaling
    _, warm_t, warm_pkt, warm_ctx = snapshots[0]
    ctx_warm = copy.deepcopy(warm_ctx)
    ctx_warm.budget.rollout_budget = 64
    ctx_warm.budget.reserved_mode = int(RolloutMode.FULL_T1)
    bridge.compute_best_move_rollout(warm_pkt, base_weights, match_ctx=ctx_warm, num_threads=16)

    # Part B: PC Multi-Thread Scaling & Bit-Exact Parity
    print("\n[Part B] PC Multi-Thread Scaling & 1T-vs-NT Bit-Exact Parity:", flush=True)
    mt_candidates = (
        (RolloutMode.FULL_T1, "FULL_T1"),
        (RolloutMode.EARLY_NNUE_D4, "EARLY_NNUE_D4"),
        (RolloutMode.ALL_NNUE_D4, "ALL_NNUE_D4"),
        (RolloutMode.ALL_NNUE_D3, "ALL_NNUE_D3"),
    )
    mt_modes = tuple((m, n) for (m, n) in mt_candidates if allowed_set is None or int(m) in allowed_set)
    for budget in (1600, 2000):
        for mode_enum, mode_name in mt_modes:
            ref_decs: List[AIDecision] = []
            t1_mean = 0.0
            for nt in (1, 4, 8, 12, 16):
                lats: List[float] = []
                mismatches = 0
                for idx_s, (_, _, pkt, base_ctx) in enumerate(snapshots):
                    ctx_m = copy.deepcopy(base_ctx)
                    ctx_m.budget.rollout_budget = budget
                    ctx_m.budget.top_k = 12
                    ctx_m.budget.halving_keep_k = 4
                    ctx_m.budget.reserved_mode = int(mode_enum)
                    t0 = time.perf_counter()
                    dec = bridge.compute_best_move_rollout(
                        pkt, base_weights, match_ctx=ctx_m, num_threads=nt
                    )
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    if nt == 1:
                        ref_decs.append(dec)
                    elif dec != ref_decs[idx_s]:
                        mismatches += 1
                mean_ms, p50_ms, p95_ms, max_ms = _lat_stats(lats)
                if nt == 1:
                    t1_mean = mean_ms
                speedup = t1_mean / max(1e-6, mean_ms)
                print(
                    f"  B={budget:4d} {mode_name:14s} {nt:2d}T | "
                    f"mean={mean_ms:6.1f}ms p50={p50_ms:5.1f} p95={p95_ms:6.1f} max={max_ms:6.1f} | "
                    f"speedup={speedup:4.2f}x | parity={len(snapshots)-mismatches}/{len(snapshots)}",
                    flush=True,
                )
                if mismatches > 0:
                    print(f"[ERROR] 1T vs {nt}T bit-exact parity failed ({mismatches} mismatches)!", file=sys.stderr)
                    return 1
    return 0


def run_phase2_ablation(
    *,
    pairs: int,
    workers: int,
    base_seed: int,
    budget: int,
    mode_ids: Sequence[int],
    base_weights: WeightsConfig,
    sim: TableturfMatchSim,
    pool: Optional[ProcessPoolExecutor],
) -> int:
    """Run paired V3.4 (rollout mode) vs V3.3 (budget=0) horizon ablation across 15 official maps."""
    from py_bridge import RolloutMode, TT_FEAT_PHASE1_DEFAULT

    mode_names = {
        int(RolloutMode.DEFAULT): "DEFAULT",
        int(RolloutMode.FULL_T1): "FULL_T1",
        int(RolloutMode.EARLY_NNUE_D4): "EARLY_NNUE_D4",
        int(RolloutMode.EARLY_NNUE_D3): "EARLY_NNUE_D3",
        int(RolloutMode.MID_LATE_ONLY): "MID_LATE_ONLY",
        int(RolloutMode.ALL_NNUE_D4): "ALL_NNUE_D4",
        int(RolloutMode.ALL_NNUE_D3): "ALL_NNUE_D3",
    }
    sched = build_phase1_schedule(pairs, "mixed", base_seed)
    print(
        f"\n=== Phase 2 (V3.4) Horizon Ablation vs V3.3 (budget=0) ===\n"
        f"rollout_budget={budget}, pairs={pairs} (N={pairs*2} games/mode, 15 official maps mixed), workers={workers}\n",
        flush=True,
    )

    for mid in mode_ids:
        t0 = time.perf_counter()
        ro_chal = {
            "rollout_budget": int(budget),
            "top_k": 12,
            "halving_keep_k": 4,
            "rollout_mode": int(mid),
            "rollout_threads": 1,
        }
        res = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll="",
            opp_abi="v33",
            opponent_weights=base_weights,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=ro_chal,
            ro_opp=None,
            schedule=sched,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        dt = time.perf_counter() - t0
        mname = mode_names.get(int(mid), f"MODE_{mid}")
        print(
            f"  [{mname:14s}] N={res['games']:4d} (W={res['wins']} L={res['losses']} D={res['draws']}) | "
            f"WR={res['wr']*100:5.2f}% [{res['ci_lo']*100:5.2f}%, {res['ci_hi']*100:5.2f}%] | "
            f"diff={res['avg_diff']:+6.2f} | LLR={res['llr']:+5.2f} ({res['sprt']}) | "
            f"1T={res['mean_lat_ms']:5.1f}ms/turn | wall={dt:5.1f}s",
            flush=True,
        )
        per_map_items = []
        regressed = []
        for m_code, mp in res["per_map"].items():
            tag = "!" if mp["ci_hi"] < 0.50 else ""
            per_map_items.append(f"{m_code}:{mp['wr']*100:4.1f}%({mp['diff']:+4.1f}){tag}")
            if mp["ci_hi"] < 0.50:
                regressed.append(m_code)
        print("    maps: " + " | ".join(per_map_items), flush=True)
        if regressed:
            print(f"    WARNING: per-map 95% CI upper < 50% on: {', '.join(regressed)}", flush=True)

    return 0


def run_budget_sweep(
    *,
    pairs: int,
    workers: int,
    base_seed: int,
    budgets: Sequence[int],
    ref_budget: int,
    with_v33: bool,
    base_weights: WeightsConfig,
    sim: TableturfMatchSim,
    pool: Optional[ProcessPoolExecutor],
) -> int:
    """Same-DLL rollout budget sweep: head-to-head vs ref_budget and (optionally) vs budget=0 (V3.3 path)."""
    from py_bridge import RolloutMode, TT_FEAT_PHASE1_DEFAULT

    def _ro(b: int) -> dict:
        return {
            "rollout_budget": int(b),
            "top_k": 12,
            "halving_keep_k": 4,
            "rollout_mode": int(RolloutMode.DEFAULT),
            "rollout_threads": 1,
        }

    sched = build_phase1_schedule(pairs, "mixed", base_seed)
    print(
        f"\n=== Rollout Budget Sweep (same DLL) ===\n"
        f"budgets={list(budgets)} | ref={ref_budget} | pairs={pairs} (N={pairs * 2}) | "
        f"workers={workers} | seed={base_seed}\n",
        flush=True,
    )

    def _print(label: str, res: dict, wall_s: float) -> None:
        print(
            f"  {label:24s} | N={res['games']:4d} (W={res['wins']} L={res['losses']} D={res['draws']}) | "
            f"WR={res['wr']*100:5.2f}% [{res['ci_lo']*100:5.2f}%, {res['ci_hi']*100:5.2f}%] | "
            f"diff={res['avg_diff']:+6.2f} | LLR={res['llr']:+5.2f} ({res['sprt']}) | "
            f"1T={res['mean_lat_ms']:6.1f}ms | wall={wall_s:6.1f}s",
            flush=True,
        )
        print(
            "    maps: " + " | ".join(
                f"{m}:{mp['wr']*100:4.1f}%({mp['diff']:+4.1f})" for m, mp in res["per_map"].items()
            ),
            flush=True,
        )

    for b in budgets:
        if int(b) == int(ref_budget):
            continue
        t0 = time.perf_counter()
        res = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll="",
            opp_abi="v33",
            opponent_weights=base_weights,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=_ro(b),
            ro_opp=_ro(ref_budget),
            schedule=sched,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        _print(f"B={b} vs B={ref_budget}", res, time.perf_counter() - t0)

    if with_v33:
        for b in sorted(set(int(x) for x in budgets) | {int(ref_budget)}):
            t0 = time.perf_counter()
            res = evaluate_phase2_schedule(
                challenger_weights=base_weights,
                opponent_dll="",
                opp_abi="v33",
                opponent_weights=base_weights,
                flags_chal=TT_FEAT_PHASE1_DEFAULT,
                flags_opp=TT_FEAT_PHASE1_DEFAULT,
                ro_chal=_ro(b),
                ro_opp=None,
                schedule=sched,
                sim_chal=sim,
                pool=pool,
                workers=workers,
            )
            _print(f"B={b} vs B=0 (V3.3)", res, time.perf_counter() - t0)
    return 0


def build_unseen_passerby_schedule(
    num_pairs: int,
    base_seed: int,
    num_decks: int = 30,
) -> List[Tuple[str, str, int, int, int, int, int]]:
    """Build unbiased 15-map UNKNOWN_PASSERBY schedule over unseen player deck pool."""
    assets = _get_official_phase1_assets()
    map_names: List[str] = assets["map_names"]
    rng = random.Random(int(base_seed))
    sched: List[Tuple[str, str, int, int, int, int, int]] = []
    for p_idx in range(num_pairs):
        map_code = map_names[p_idx % len(map_names)]
        seed = int(base_seed) + p_idx * 37 + 11
        dx = rng.randrange(num_decks)
        dy = rng.randrange(num_decks)
        if dy == dx:
            dy = (dx + 7) % num_decks
        sched.append((map_code, "passerby", dx, dy, 0xFF, 0xFF, seed))
    return sched


def run_phase2_gates(
    *,
    v33_dll: str,
    v32_dll: str,
    pairs: int,
    workers: int,
    base_seed: int,
    budget: int,
    gate_ids: Sequence[int],
    base_weights: WeightsConfig,
    sim: TableturfMatchSim,
    pool: Optional[ProcessPoolExecutor],
) -> int:
    """Execute all Milestone 6 Phase 2 (V3.4) hard Go/No-Go gates across 15 official maps."""
    from py_bridge import RolloutMode, TT_FEAT_PHASE1_DEFAULT

    v33_path = Path(v33_dll)
    v32_path = Path(v32_dll)
    if 1 in gate_ids or 3 in gate_ids:
        if not v33_path.is_file():
            print(f"[ERROR] Frozen V3.3 DLL not found: {v33_path}", file=sys.stderr)
            return 1
    if 2 in gate_ids:
        if not v32_path.is_file():
            print(f"[ERROR] Frozen V3.2 DLL not found: {v32_path}", file=sys.stderr)
            return 1

    ro_default = {
        "rollout_budget": int(budget),
        "top_k": 12,
        "halving_keep_k": 4,
        "rollout_mode": int(RolloutMode.DEFAULT),
        "rollout_threads": 1,
    }
    resolved_mode = sim.bridge.resolve_rollout_mode(int(RolloutMode.DEFAULT))
    print(
        f"\n=== Milestone 6 Phase 2 (V3.4) Hard Go/No-Go Gates ===\n"
        f"rollout_budget={budget} | resolved_default_mode={resolved_mode} | "
        f"pairs/gate={pairs} (N={pairs * 2} games) | workers={workers} | seed={base_seed}\n",
        flush=True,
    )

    all_ok = True

    def _check_and_print_gate(label: str, res: dict, wall_s: float) -> bool:
        ci_ok = (res["ci_lo"] > 0.50) or (res["sprt"] == "H1" and res["avg_diff"] > 0.0)
        diff_ok = res["avg_diff"] > 0.0
        regressed = [m for m, mp in res["per_map"].items() if mp["ci_hi"] < 0.50]
        map_ok = len(regressed) == 0
        passed = ci_ok and diff_ok and map_ok
        print(
            f"  [{'PASS' if passed else 'FAIL'}] {label:42s} | N={res['games']:4d} "
            f"(W={res['wins']} L={res['losses']} D={res['draws']}) | "
            f"WR={res['wr']*100:5.2f}% [{res['ci_lo']*100:5.2f}%, {res['ci_hi']*100:5.2f}%] | "
            f"diff={res['avg_diff']:+6.2f} | LLR={res['llr']:+5.2f} ({res['sprt']}) | "
            f"1T={res['mean_lat_ms']:5.1f}ms | wall={wall_s:5.1f}s",
            flush=True,
        )
        map_parts = []
        for m_code, mp in res["per_map"].items():
            tag = "!" if mp["ci_hi"] < 0.50 else ""
            map_parts.append(
                f"{m_code}:{mp['wr']*100:4.1f}%[{mp['ci_lo']*100:4.1f}..{mp['ci_hi']*100:4.1f}]({mp['diff']:+4.1f}){tag}"
            )
        print("    maps: " + " | ".join(map_parts), flush=True)
        if regressed:
            print(f"    FAIL single-map regression (95% CI upper < 50%): {', '.join(regressed)}", flush=True)
        return passed

    # Gate 1: V3.4 vs Frozen V3.3 (15-Map Mixed)
    if 1 in gate_ids:
        t0 = time.perf_counter()
        s_g1 = build_phase1_schedule(pairs, "mixed", base_seed)
        g1 = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll=str(v33_path),
            opp_abi="v33",
            opponent_weights=None,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=ro_default,
            ro_opp=None,
            schedule=s_g1,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        all_ok = _check_and_print_gate("Gate 1: V3.4 vs Frozen V3.3 (Mixed)", g1, time.perf_counter() - t0) and all_ok

    # Gate 2: V3.4 vs Frozen V3.2 (15-Map Mixed)
    if 2 in gate_ids:
        t0 = time.perf_counter()
        s_g2 = build_phase1_schedule(pairs, "mixed", base_seed + 100000)
        g2 = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll=str(v32_path),
            opp_abi="v30",
            opponent_weights=None,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=None,
            ro_chal=ro_default,
            ro_opp=None,
            schedule=s_g2,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        all_ok = _check_and_print_gate("Gate 2: V3.4 vs Frozen V3.2 (Mixed)", g2, time.perf_counter() - t0) and all_ok

    # Gate 3: V3.4 UNKNOWN_PASSERBY vs Frozen V3.3 UNKNOWN_PASSERBY on Unseen Decks
    if 3 in gate_ids:
        t0 = time.perf_counter()
        unseen_decks = build_unseen_player_decks(20261202)
        s_g3 = build_unseen_passerby_schedule(pairs, base_seed + 200000, num_decks=len(unseen_decks))
        g3 = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll=str(v33_path),
            opp_abi="v33",
            opponent_weights=None,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=ro_default,
            ro_opp=None,
            schedule=s_g3,
            sim_chal=sim,
            pool=pool,
            workers=workers,
            use_unseen_decks=True,
            unseen_seed=20261202,
        )
        all_ok = _check_and_print_gate("Gate 3: V3.4 vs V3.3 (Unseen Passerby)", g3, time.perf_counter() - t0) and all_ok

    # Gate 4: 48-Game Mirror Symmetry + 1T-vs-12T Bit-Exact Parity & PC Latency
    if 4 in gate_ids:
        t0 = time.perf_counter()
        s_mir = build_phase1_schedule(24, "mirror", base_seed + 400000)
        g4_mir = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll="",
            opp_abi="v33",
            opponent_weights=base_weights,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=ro_default,
            ro_opp=ro_default,
            schedule=s_mir,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        mir_ok = (abs(g4_mir["wr"] - 0.5) < 1e-9) and (abs(g4_mir["avg_diff"]) < 1e-9)
        print(
            f"  [{'PASS' if mir_ok else 'FAIL'}] {'Gate 4A: 48g V3.4 Mirror Symmetry':42s} | "
            f"WR={g4_mir['wr']*100:5.2f}% | diff={g4_mir['avg_diff']:+6.2f} | "
            f"wall={time.perf_counter() - t0:5.1f}s",
            flush=True,
        )
        all_ok = mir_ok and all_ok

        snapshots = _collect_profile_snapshots(sim.bridge, base_weights, seed_base=base_seed)
        _, _, w_pkt, w_ctx = snapshots[0]
        ctx_w = copy.deepcopy(w_ctx)
        ctx_w.budget.rollout_budget = 64
        ctx_w.budget.reserved_mode = int(RolloutMode.DEFAULT)
        sim.bridge.compute_best_move_rollout(w_pkt, base_weights, match_ctx=ctx_w, num_threads=12)

        for b_chk in (1600, 2000):
            decs_1t: List[AIDecision] = []
            lats_12t: List[float] = []
            mismatches = 0
            for idx_s, (_, _, pkt, b_ctx) in enumerate(snapshots):
                ctx_c = copy.deepcopy(b_ctx)
                ctx_c.budget.rollout_budget = b_chk
                ctx_c.budget.top_k = 12
                ctx_c.budget.halving_keep_k = 4
                ctx_c.budget.reserved_mode = int(RolloutMode.DEFAULT)
                decs_1t.append(
                    sim.bridge.compute_best_move_rollout(pkt, base_weights, match_ctx=ctx_c, num_threads=1)
                )
                t_st = time.perf_counter()
                d12 = sim.bridge.compute_best_move_rollout(pkt, base_weights, match_ctx=ctx_c, num_threads=12)
                lats_12t.append((time.perf_counter() - t_st) * 1000.0)
                if d12 != decs_1t[idx_s]:
                    mismatches += 1
            mean_ms = sum(lats_12t) / max(1, len(lats_12t))
            p95_ms = sorted(lats_12t)[min(len(lats_12t) - 1, int(0.95 * len(lats_12t)))]
            lat_ok = (mismatches == 0) and (mean_ms <= 500.0)
            print(
                f"  [{'PASS' if lat_ok else 'FAIL'}] "
                f"{f'Gate 4B: DEFAULT B={b_chk} 1T==12T & Lat':42s} | "
                f"parity={len(snapshots)-mismatches}/{len(snapshots)} | "
                f"12T mean={mean_ms:5.1f}ms p95={p95_ms:5.1f}ms",
                flush=True,
            )
            all_ok = lat_ok and all_ok

    print(f"\nOverall Phase 2 Go/No-Go Gates Status: {'ALL PASSED' if all_ok else 'FAILED'}\n", flush=True)
    return 0 if all_ok else 2


_PHASE4_WEAK_MAPS: Tuple[str, ...] = ("WDiamond", "Cross", "Square", "IShape", "SmallSquare")


def _worker_eval_phase4_npc_batch(
    payload: Tuple[
        str,
        Optional[dict],
        dict,
        int,
        List[Tuple[str, Tuple[int, ...], int, str, Tuple[int, ...], int]],
    ]
) -> List[Tuple[str, int, int, int, int, int, int, int, int, int, int, int, int]]:
    """Run paired side-swapped weak-map matchups against calibrated Lv.3 NPCs for V4.1 & frozen V4.0."""
    import tableturf_db as tdb
    from py_bridge import RolloutMode, TT_FEAT_PHASE1_DEFAULT

    assert _WORKER_SIM is not None
    v40_dll, w_our_d, npc_profiles_d, budget, chunk = payload
    w_our = _weights_from_dict(w_our_d) if w_our_d is not None else None
    key = (v40_dll, "v40")
    if key not in _WORKER_LEGACY_CACHE:
        b40 = TableturfCoreBridge(v40_dll)
        _WORKER_LEGACY_CACHE[key] = (b40, TableturfMatchSim(b40))
    _, sim40 = _WORKER_LEGACY_CACHE[key]

    db = tdb.load_official_db()
    stages = {str(s["code_name"]): tdb.stage_to_map_spec(s) for s in db["stages"]}
    cards_by_num = {int(c["number"]): tdb.card_to_hand_info(c) for c in db["cards"]}
    npc_prof = {
        k: (_weights_from_dict(v["weights"]), float(v.get("noise_temp", 0.0)))
        for k, v in npc_profiles_d.items()
    }

    out = []
    for map_code, our_ids, npc_idx, ai_style, npc_ids, seed in chunk:
        mspec = stages[map_code]
        our_cards = [copy.deepcopy(cards_by_num[int(cid)]) for cid in our_ids]
        npc_cards = (
            [copy.deepcopy(c) for c in our_cards]
            if npc_idx == 18
            else [copy.deepcopy(cards_by_num[int(cid)]) for cid in npc_ids]
        )
        w_npc, temp_npc = npc_prof[ai_style]
        our_mode = 2 if npc_idx == 18 else 1
        ctx_our = {
            "mode": our_mode,
            "npc_idx": int(npc_idx),
            "feature_flags": int(TT_FEAT_PHASE1_DEFAULT),
            "rollout_budget": int(budget),
            "top_k": 12,
            "halving_keep_k": 4,
            "rollout_mode": int(RolloutMode.DEFAULT),
            "rollout_threads": 1,
        }
        ctx_npc = {"use_tracker": False}

        res_pair = []
        for sim_eng, w_e in ((_WORKER_SIM, w_our), (sim40, None)):
            r1 = sim_eng.play_match(
                w_e, w_npc, seed=seed, map_spec=mspec,
                deck_a_cards=our_cards, deck_b_cards=npc_cards,
                ctx_cfg_a=ctx_our, ctx_cfg_b=ctx_npc, temp_b=temp_npc,
            )
            r2 = sim_eng.play_match(
                w_npc, w_e, seed=seed, map_spec=mspec,
                deck_a_cards=npc_cards, deck_b_cards=our_cards,
                ctx_cfg_a=ctx_npc, ctx_cfg_b=ctx_our, temp_a=temp_npc,
            )
            d1, d2 = r1.diff, -r2.diff
            wc = (1 if d1 > 0 else 0) + (1 if d2 > 0 else 0)
            lc = (1 if d1 < 0 else 0) + (1 if d2 < 0 else 0)
            dc = (1 if d1 == 0 else 0) + (1 if d2 == 0 else 0)
            bm = (1 if r1.brick_t3_a > 0 else 0) + (1 if r2.brick_t3_b > 0 else 0)
            ot = int(r1.passes_b + r2.passes_a)
            res_pair.append((wc, lc, dc, d1 + d2, bm, ot))

        a1, a0 = res_pair[0], res_pair[1]
        out.append((map_code, a1[0], a1[1], a1[2], a1[3], a1[4], a1[5], a0[0], a0[1], a0[2], a0[3], a0[4], a0[5]))
    return out


def run_phase4_gates(
    *,
    v40_dll: str,
    v33_dll: str,
    calibrated_npc_json: str,
    pairs: int,
    workers: int,
    base_seed: int,
    budget: int,
    gate_ids: Sequence[int],
    base_weights: WeightsConfig,
    sim: TableturfMatchSim,
    pool: Optional[ProcessPoolExecutor],
) -> int:
    """Execute Milestone 6 Phase 4 (V4.1) offline hard gates 1..5."""
    import tableturf_db as tdb
    from vision.deck_config import DeckMapConfig
    from py_bridge import RolloutMode, TT_FEAT_PHASE1_DEFAULT

    v40_path = Path(v40_dll)
    v33_path = Path(v33_dll)
    if any(g in gate_ids for g in (1, 2, 3, 4)) and not v40_path.is_file():
        print(f"[ERROR] Frozen V4.0 DLL not found: {v40_path}", file=sys.stderr)
        return 1
    if 2 in gate_ids and not v33_path.is_file():
        print(f"[ERROR] Frozen V3.3 DLL not found: {v33_path}", file=sys.stderr)
        return 1

    ro_b = {
        "rollout_budget": int(budget),
        "top_k": 12,
        "halving_keep_k": 4,
        "rollout_mode": int(RolloutMode.DEFAULT),
        "rollout_threads": 1,
    }
    print(
        f"\n=== Milestone 6 Phase 4 (V4.1) Hard Offline Gates ===\n"
        f"rollout_budget={budget} | pairs/gate={pairs} (N={pairs * 2} games) | workers={workers} | seed={base_seed}\n",
        flush=True,
    )

    all_ok = True

    def _check_gate(label: str, res: dict, wall_s: float, require_win: bool = True) -> bool:
        ci_ok = (res["ci_lo"] > 0.50) or (res["sprt"] == "H1" and res["avg_diff"] > 0.0)
        diff_ok = res["avg_diff"] > 0.0
        regressed = [m for m, mp in res["per_map"].items() if mp["ci_hi"] < 0.50]
        passed = (ci_ok and diff_ok and len(regressed) == 0) if require_win else (len(regressed) == 0)
        print(
            f"  [{'PASS' if passed else 'FAIL'}] {label:44s} | N={res['games']:4d} "
            f"(W={res['wins']} L={res['losses']} D={res['draws']}) | "
            f"WR={res['wr']*100:5.2f}% [{res['ci_lo']*100:5.2f}%, {res['ci_hi']*100:5.2f}%] | "
            f"diff={res['avg_diff']:+6.2f} | LLR={res['llr']:+5.2f} ({res['sprt']}) | "
            f"brickT3={res['chal_brick_t3_rate']*100:4.2f}% oppPass={res['opp_pass_per_game']:4.2f}/g | "
            f"1T={res['mean_lat_ms']:5.1f}ms wall={wall_s:5.1f}s",
            flush=True,
        )
        map_parts = []
        for m_code, mp in res["per_map"].items():
            tag = "!" if mp["ci_hi"] < 0.50 else ""
            map_parts.append(
                f"{m_code}:{mp['wr']*100:4.1f}%[{mp['ci_lo']*100:4.1f}..{mp['ci_hi']*100:4.1f}]({mp['diff']:+4.1f}){tag}"
            )
        print("    maps: " + " | ".join(map_parts), flush=True)
        if regressed:
            print(f"    FAIL single-map regression (95% CI upper < 50%): {', '.join(regressed)}", flush=True)
        return passed

    # Gate 1: V4.1 (B=budget) vs Frozen V4.0 (B=budget) on 15 official maps
    if 1 in gate_ids:
        t0 = time.perf_counter()
        s_g1 = build_phase1_schedule(pairs, "mixed", base_seed)
        g1 = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll=str(v40_path),
            opp_abi="v40",
            opponent_weights=None,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=ro_b,
            ro_opp=ro_b,
            schedule=s_g1,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        all_ok = _check_gate(f"Gate 1: V4.1 vs V4.0 (B={budget}, Mixed)", g1, time.perf_counter() - t0) and all_ok

    # Gate 2: V4.1 (B=0) vs Frozen V4.0 (B=0), plus vs Frozen V3.3 (B=0) check
    if 2 in gate_ids:
        t0 = time.perf_counter()
        s_g2 = build_phase1_schedule(pairs, "mixed", base_seed + 100000)
        g2 = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll=str(v40_path),
            opp_abi="v40",
            opponent_weights=None,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=None,
            ro_opp=None,
            schedule=s_g2,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        all_ok = _check_gate("Gate 2A: V4.1 vs V4.0 (B=0, Mixed)", g2, time.perf_counter() - t0) and all_ok

        t0b = time.perf_counter()
        g2b = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll=str(v33_path),
            opp_abi="v33",
            opponent_weights=None,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=None,
            ro_opp=None,
            schedule=s_g2,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        all_ok = _check_gate("Gate 2B: V4.1 vs V3.3 (B=0, Mixed)", g2b, time.perf_counter() - t0b) and all_ok

    # Gate 3: Unseen Passerby 30 decks (B=budget) vs V4.0 (B=budget)
    if 3 in gate_ids:
        t0 = time.perf_counter()
        unseen_decks = build_unseen_player_decks(20261202)
        s_g3 = build_unseen_passerby_schedule(pairs, base_seed + 200000, num_decks=len(unseen_decks))
        g3 = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll=str(v40_path),
            opp_abi="v40",
            opponent_weights=None,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=ro_b,
            ro_opp=ro_b,
            schedule=s_g3,
            sim_chal=sim,
            pool=pool,
            workers=workers,
            use_unseen_decks=True,
            unseen_seed=20261202,
        )
        all_ok = _check_gate(f"Gate 3: V4.1 vs V4.0 (B={budget}, UnseenPasserby)", g3, time.perf_counter() - t0) and all_ok

    # Gate 4: 5 weak maps vs calibrated Lv.3 NPCs (N=pairs*2 per engine, B=800)
    if 4 in gate_ids:
        t0 = time.perf_counter()
        db = tdb.load_official_db()
        presets = db["preset_decks"]
        deck_cfg = DeckMapConfig.load(_CONFIGS_DIR / "map_decks.json")
        npcs_sorted = sorted(db["npcs"], key=lambda n: int(n["order"]))
        stage_npcs: Dict[str, List[Tuple[int, str, Tuple[int, ...]]]] = {m: [] for m in _PHASE4_WEAK_MAPS}
        fallback_npcs: List[Tuple[int, str, Tuple[int, ...]]] = []
        for pos_idx, npc in enumerate(npcs_sorted):
            ai_st = str(npc.get("lv3_ai_type") or npc["ai_types"][2])
            dk = tuple(int(x) for x in presets[str(npc["lv3_deck"])])
            if pos_idx != 18:
                fallback_npcs.append((pos_idx, ai_st, dk))
            m_lv3 = str(npc.get("lv3_map", ""))
            if m_lv3 in stage_npcs:
                stage_npcs[m_lv3].append((pos_idx, ai_st, dk))
        for m_c in _PHASE4_WEAK_MAPS:
            if not stage_npcs[m_c]:
                stage_npcs[m_c] = list(fallback_npcs)

        sched4: List[Tuple[str, Tuple[int, ...], int, str, Tuple[int, ...], int]] = []
        for p_idx in range(pairs):
            m_c = _PHASE4_WEAK_MAPS[p_idx % len(_PHASE4_WEAK_MAPS)]
            slot = int(deck_cfg.map_decks.get(m_c, deck_cfg.default_deck))
            our_ids = tuple(int(c) for c in deck_cfg.get_deck_card_numbers(slot))
            npc_list = stage_npcs[m_c]
            n_idx, n_style, n_dk = npc_list[(p_idx // len(_PHASE4_WEAK_MAPS)) % len(npc_list)]
            sched4.append((m_c, our_ids, n_idx, n_style, n_dk, base_seed + 300000 + p_idx * 41 + 7))

        prof_map = load_calibrated_npc_weights(calibrated_npc_json)
        prof_d = {k: {"weights": asdict(wv), "noise_temp": float(tv)} for k, (wv, tv) in prof_map.items()}
        w_our_d = asdict(base_weights)

        rows4 = []
        if pool is not None and workers > 1:
            nc = min(len(sched4), workers * 3)
            ch4 = [[] for _ in range(nc)]
            for idx_r, it in enumerate(sched4):
                ch4[idx_r % nc].append(it)
            p4 = [(str(v40_path), w_our_d, prof_d, 800, c) for c in ch4 if c]
            for bres in pool.map(_worker_eval_phase4_npc_batch, p4):
                rows4.extend(bres)
        else:
            _worker_init()
            rows4.extend(_worker_eval_phase4_npc_batch((str(v40_path), w_our_d, prof_d, 800, sched4)))

        tot4 = len(rows4) * 2
        def _agg_g4(offset: int):
            w_s = sum(r[offset + 0] for r in rows4)
            l_s = sum(r[offset + 1] for r in rows4)
            d_s = sum(r[offset + 2] for r in rows4)
            df_s = sum(r[offset + 3] for r in rows4)
            bm_s = sum(r[offset + 4] for r in rows4)
            ot_s = sum(r[offset + 5] for r in rows4)
            wr = (w_s + 0.5 * d_s) / max(1, tot4)
            ci_l, ci_h = wilson_ci_95(w_s + 0.5 * d_s, tot4)
            return wr, ci_l, ci_h, df_s / max(1, tot4), bm_s / max(1, tot4), ot_s / max(1, tot4), (w_s, l_s, d_s)

        wr41, ci41_l, ci41_h, df41, br41, op41, rec41 = _agg_g4(1)
        wr40, ci40_l, ci40_h, df40, br40, op40, rec40 = _agg_g4(7)
        print(
            f"  [INFO] {'Gate 4: 5 Weak Maps vs Calib-NPC (B=800)':44s} | wall={time.perf_counter()-t0:5.1f}s\n"
            f"    V4.1: N={tot4} W/L/D={rec41[0]}/{rec41[1]}/{rec41[2]} WR={wr41*100:5.2f}% [{ci41_l*100:5.2f}%, {ci41_h*100:5.2f}%] "
            f"diff={df41:+6.2f} brickT3={br41*100:4.2f}% oppPass={op41:4.2f}/g\n"
            f"    V4.0: N={tot4} W/L/D={rec40[0]}/{rec40[1]}/{rec40[2]} WR={wr40*100:5.2f}% [{ci40_l*100:5.2f}%, {ci40_h*100:5.2f}%] "
            f"diff={df40:+6.2f} brickT3={br40*100:4.2f}% oppPass={op40:4.2f}/g\n"
            f"    Delta(V4.1 - V4.0): dWR={(wr41-wr40)*100:+5.2f}% | dDiff={df41-df40:+5.2f} | dBrick={(br41-br40)*100:+5.2f}%",
            flush=True,
        )
        m_stats = []
        for m_c in _PHASE4_WEAK_MAPS:
            sub = [r for r in rows4 if r[0] == m_c]
            sn = max(1, len(sub) * 2)
            sw41 = (sum(r[1] for r in sub) + 0.5 * sum(r[3] for r in sub)) / sn
            sd41 = sum(r[4] for r in sub) / sn
            sb41 = sum(r[5] for r in sub) / sn
            sw40 = (sum(r[7] for r in sub) + 0.5 * sum(r[9] for r in sub)) / sn
            sd40 = sum(r[10] for r in sub) / sn
            sb40 = sum(r[11] for r in sub) / sn
            m_stats.append(
                f"{m_c}: {sw41*100:4.1f}%({sd41:+4.1f}, br={sb41*100:3.1f}%) vs "
                f"{sw40*100:4.1f}%({sd40:+4.1f}, br={sb40*100:3.1f}%) [d={(sw41-sw40)*100:+.1f}%]"
            )
        print("    maps: " + " | ".join(m_stats), flush=True)

    # Gate 5: 48-Game Mirror Symmetry + 45-state 1T==4T==12T Parity & Latency
    if 5 in gate_ids:
        t0 = time.perf_counter()
        s_mir = build_phase1_schedule(24, "mirror", base_seed + 400000)
        g5_mir = evaluate_phase2_schedule(
            challenger_weights=base_weights,
            opponent_dll="",
            opp_abi="v40",
            opponent_weights=base_weights,
            flags_chal=TT_FEAT_PHASE1_DEFAULT,
            flags_opp=TT_FEAT_PHASE1_DEFAULT,
            ro_chal=ro_b,
            ro_opp=ro_b,
            schedule=s_mir,
            sim_chal=sim,
            pool=pool,
            workers=workers,
        )
        mir_ok = (abs(g5_mir["wr"] - 0.5) < 1e-9) and (abs(g5_mir["avg_diff"]) < 1e-9)
        print(
            f"  [{'PASS' if mir_ok else 'FAIL'}] {'Gate 5A: 48g V4.1 Mirror Symmetry':44s} | "
            f"WR={g5_mir['wr']*100:5.2f}% | diff={g5_mir['avg_diff']:+6.2f} | wall={time.perf_counter()-t0:5.1f}s",
            flush=True,
        )
        all_ok = mir_ok and all_ok

        snapshots = _collect_profile_snapshots(sim.bridge, base_weights, seed_base=base_seed)
        _, _, w_pkt, w_ctx = snapshots[0]
        ctx_w = copy.deepcopy(w_ctx)
        ctx_w.budget.rollout_budget = 64
        ctx_w.budget.reserved_mode = int(RolloutMode.DEFAULT)
        for wn in (4, 12):
            sim.bridge.compute_best_move_rollout(w_pkt, base_weights, match_ctx=ctx_w, num_threads=wn)

        decs_by_nt: Dict[int, List[AIDecision]] = {1: [], 4: [], 12: []}
        lats_by_nt: Dict[int, List[float]] = {1: [], 4: [], 12: []}
        for nt in (1, 4, 12):
            for _, _, pkt, b_ctx in snapshots:
                ctx_c = copy.deepcopy(b_ctx)
                ctx_c.budget.rollout_budget = int(budget)
                ctx_c.budget.top_k = 12
                ctx_c.budget.halving_keep_k = 4
                ctx_c.budget.reserved_mode = int(RolloutMode.DEFAULT)
                t_st = time.perf_counter()
                decs_by_nt[nt].append(
                    sim.bridge.compute_best_move_rollout(pkt, base_weights, match_ctx=ctx_c, num_threads=nt)
                )
                lats_by_nt[nt].append((time.perf_counter() - t_st) * 1000.0)

        m4 = sum(1 for a, b in zip(decs_by_nt[1], decs_by_nt[4]) if a != b)
        m12 = sum(1 for a, b in zip(decs_by_nt[1], decs_by_nt[12]) if a != b)
        def _ms(xs: List[float]) -> Tuple[float, float]:
            s = sorted(xs)
            return sum(s) / max(1, len(s)), s[min(len(s) - 1, int(0.95 * len(s)))]

        m1_mean, m1_p95 = _ms(lats_by_nt[1])
        m4_mean, m4_p95 = _ms(lats_by_nt[4])
        m12_mean, m12_p95 = _ms(lats_by_nt[12])
        g5b_ok = (m4 == 0) and (m12 == 0) and (m1_mean <= 280.0) and (m12_mean <= 500.0)
        print(
            f"  [{'PASS' if g5b_ok else 'FAIL'}] {f'Gate 5B: 45-state B={budget} Parity & Lat':44s} | "
            f"1T==4T={len(snapshots)-m4}/{len(snapshots)} 1T==12T={len(snapshots)-m12}/{len(snapshots)} | "
            f"1T={m1_mean:5.1f}ms(p95={m1_p95:5.1f}) 4T={m4_mean:5.1f}ms(p95={m4_p95:5.1f}) "
            f"12T={m12_mean:5.1f}ms(p95={m12_p95:5.1f})",
            flush=True,
        )
        all_ok = g5b_ok and all_ok

    print(f"\nOverall Phase 4 Go/No-Go Gates Status: {'ALL PASSED' if all_ok else 'FAILED'}\n", flush=True)
    return 0 if all_ok else 2


def main(argv: Optional[List[str]] = None) -> int:
    default_workers = max(1, min(8, os.cpu_count() or 4))
    parser = argparse.ArgumentParser(description="Tableturf C99 Multi-Map League Simulator & Weight Tuner (V2.1)")
    parser.add_argument(
        "--mode",
        choices=(
            "bench",
            "bench-suite",
            "tune",
            "replay",
            "phase1-gate",
            "phase2-profile",
            "phase2-ablation",
            "phase2-gate",
            "phase4-gate",
            "budget-sweep",
        ),
        default="bench",
    )
    parser.add_argument("--games", type=int, default=12, help="Number of paired matches per opponent (games = 2 * value)")
    parser.add_argument("--pairs", type=int, default=540, help="Paired matches per gate/ablation (games = 2 * value)")
    parser.add_argument("--opp-dll", default="build/frozen_v32_core.dll", help="Path to frozen V3.2 DLL for --mode phase1-gate")
    parser.add_argument("--v33-dll", default="build/frozen_v33_core.dll", help="Path to frozen V3.3 DLL for Phase 2/4")
    parser.add_argument("--v40-dll", default="build/frozen_v40_core.dll", help="Path to frozen V4.0 DLL for --mode phase4-gate")
    parser.add_argument("--calibrated-npc-json", default=str(DEFAULT_CALIBRATED_NPC_PATH), help="Calibrated Lv.3 NPC JSON for Gate 4")
    parser.add_argument("--rollout-budget", type=int, default=0, help="Rollout budget override (e.g. 400 or 1600)")
    parser.add_argument("--rollout-modes", default="1,2,3,4", help="Comma-separated TT_RolloutMode_e IDs for phase2-ablation")
    parser.add_argument("--gates", default="", help="Comma-separated gate IDs (1..4 for phase2-gate, 1..5 for phase4-gate)")
    parser.add_argument("--sweep-budgets", default="800,2400,3200", help="Comma-separated budgets for --mode budget-sweep")
    parser.add_argument("--sweep-ref", type=int, default=1600, help="Reference budget for --mode budget-sweep")
    parser.add_argument("--sweep-v33", action="store_true", help="Also run each sweep budget vs budget=0 (V3.3 path)")
    parser.add_argument("--generations", type=int, default=12, help="League evolution generations for --mode tune")
    parser.add_argument("--population", type=int, default=8, help="Challengers per generation")
    parser.add_argument("--workers", type=int, default=default_workers, help="Parallel worker processes")
    parser.add_argument("--beam-width", type=int, default=0, help="Override candidate beam_width (e.g. 6 or 8; 0=keep)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--weights", default="", help="Optional starting weights JSON")
    parser.add_argument("--save-json", default="", help="Optional output JSON for best tuned weights")
    parser.add_argument("--export-header", default="", help="Optional output C header path (e.g. core/default_weights.h)")
    parser.add_argument("--replay-file", default="", help="Recorded 1016B binary session file for --mode replay")
    args = parser.parse_args(argv)

    bridge = TableturfCoreBridge()
    sim = TableturfMatchSim(bridge)
    base_weights = WeightsConfig.load_json(args.weights) if args.weights else bridge.get_default_weights()
    if args.beam_width > 0:
        base_weights.beam_width = max(1, min(12, int(args.beam_width)))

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

    if args.mode == "phase2-profile":
        prof_seed = 20261202 if args.seed == 42 else int(args.seed)
        prof_filter = [int(tok.strip()) for tok in str(args.rollout_modes).split(",") if tok.strip()] if "--rollout-modes" in (argv or sys.argv[1:]) else None
        try:
            return run_phase2_profile(
                bridge=bridge,
                base_weights=base_weights,
                seed=prof_seed,
                mode_filter=prof_filter,
            )
        finally:
            bridge.close()

    workers = max(1, int(args.workers))
    pool: Optional[ProcessPoolExecutor] = (
        ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) if workers > 1 else None
    )

    try:
        if args.mode == "phase1-gate":
            gate_seed = 20261201 if args.seed == 42 else int(args.seed)
            return run_phase1_gates(
                opp_dll=args.opp_dll,
                pairs=max(1, int(args.pairs)),
                workers=workers,
                base_seed=gate_seed,
                base_weights=base_weights,
                sim=sim,
                pool=pool,
            )

        if args.mode == "phase2-ablation":
            abl_seed = 20261202 if args.seed == 42 else int(args.seed)
            abl_budget = int(args.rollout_budget) if int(args.rollout_budget) > 0 else 400
            mode_ids = [int(tok.strip()) for tok in str(args.rollout_modes).split(",") if tok.strip()]
            return run_phase2_ablation(
                pairs=max(1, int(args.pairs)),
                workers=workers,
                base_seed=abl_seed,
                budget=abl_budget,
                mode_ids=mode_ids,
                base_weights=base_weights,
                sim=sim,
                pool=pool,
            )

        if args.mode == "phase2-gate":
            g2_seed = 20261202 if args.seed == 42 else int(args.seed)
            g2_budget = int(args.rollout_budget) if int(args.rollout_budget) > 0 else 1600
            gates_raw = str(args.gates).strip() or "1,2,3,4"
            gate_ids = [int(tok.strip()) for tok in gates_raw.split(",") if tok.strip()]
            return run_phase2_gates(
                v33_dll=args.v33_dll,
                v32_dll=args.opp_dll,
                pairs=max(1, int(args.pairs)),
                workers=workers,
                base_seed=g2_seed,
                budget=g2_budget,
                gate_ids=gate_ids,
                base_weights=base_weights,
                sim=sim,
                pool=pool,
            )

        if args.mode == "phase4-gate":
            g4_seed = 20261208 if args.seed == 42 else int(args.seed)
            g4_budget = int(args.rollout_budget) if int(args.rollout_budget) > 0 else 1600
            gates_raw = str(args.gates).strip() or "1,2,3,4,5"
            gate_ids = [int(tok.strip()) for tok in gates_raw.split(",") if tok.strip()]
            return run_phase4_gates(
                v40_dll=args.v40_dll,
                v33_dll=args.v33_dll,
                calibrated_npc_json=args.calibrated_npc_json,
                pairs=max(1, int(args.pairs)),
                workers=workers,
                base_seed=g4_seed,
                budget=g4_budget,
                gate_ids=gate_ids,
                base_weights=base_weights,
                sim=sim,
                pool=pool,
            )

        if args.mode == "budget-sweep":
            return run_budget_sweep(
                pairs=max(1, int(args.pairs)),
                workers=workers,
                base_seed=20261206 if args.seed == 42 else int(args.seed),
                budgets=[int(tok.strip()) for tok in str(args.sweep_budgets).split(",") if tok.strip()],
                ref_budget=int(args.sweep_ref),
                with_v33=bool(args.sweep_v33),
                base_weights=base_weights,
                sim=sim,
                pool=pool,
            )

        if args.mode == "bench-suite":
            label = Path(args.weights).name if args.weights else "Current C99 Default (V2.1)"
            run_bench_suite(
                base_weights, num_pairs=args.games, base_seed=args.seed,
                workers=workers, sim=sim, pool=pool, label=label,
            )
            return 0

        # Multi-Map, Multi-Deck Parallel (mu_w, lambda) League Self-Play ES (zero fixed-seed overfitting!)
        rng = random.Random(args.seed)
        champion = copy.deepcopy(base_weights)
        elites: List[WeightsConfig] = [copy.deepcopy(champion)]
        full_suite = get_full_league_suite()
        sparring_opps: List[Tuple[str, WeightsConfig]] = [
            (k, v) for k, v in full_suite.items() if k != "OldV20"
        ]
        hof: List[WeightsConfig] = [old_v20_baseline_weights(), copy.deepcopy(base_weights)]

        print(
            f"Starting V2.1 (mu_w, lambda) Multi-Map League ES: {args.generations} gens x pop={args.population}, "
            f"pairs={args.games} ({args.games * 2} games/matchup), workers={workers}",
            flush=True,
        )
        print(f"Maps ({len(ARENA_MAP_NAMES)}): {', '.join(ARENA_MAP_NAMES)}", flush=True)
        print(f"Decks ({len(DECK_ARCHETYPES)}): {', '.join(DECK_ARCHETYPES)}", flush=True)

        def eval_league(
            cand: WeightsConfig,
            gen_seed: int,
            pairs_champ: int,
        ) -> Tuple[float, float, float, float, float]:
            # Bucket 1 (40%): vs Current Champion
            s_champ = build_match_schedule(pairs_champ, gen_seed)
            wr_c, diff_c, _ = evaluate_matchup_suite(cand, champion, s_champ, sim=sim, pool=pool, workers=workers)

            # Bucket 2 (45%): vs Full 6-Opponent Lv.3 Suite (3 Switch 1-Ply + 3 2-Ply Masters)
            lv3_pairs = max(6, pairs_champ // 3)
            lv3_wrs, lv3_diffs = [], []
            for idx_s, (_, sp_w) in enumerate(sparring_opps):
                s_sp = build_match_schedule(lv3_pairs, gen_seed + 300 + idx_s * 97)
                w_s, d_s, _ = evaluate_matchup_suite(cand, sp_w, s_sp, sim=sim, pool=pool, workers=workers)
                lv3_wrs.append(w_s)
                lv3_diffs.append(d_s)
            wr_lv3 = sum(lv3_wrs) / len(lv3_wrs)
            diff_lv3 = sum(lv3_diffs) / len(lv3_diffs)

            # Bucket 3 (15%): vs rotating Hall-of-Fame anchor
            hof_opp = hof[gen_seed % len(hof)]
            s_hof = build_match_schedule(max(6, pairs_champ // 2), gen_seed + 700)
            wr_h, diff_h, _ = evaluate_matchup_suite(cand, hof_opp, s_hof, sim=sim, pool=pool, workers=workers)

            fit = (
                0.40 * _league_fitness(wr_c, diff_c)
                + 0.45 * _league_fitness(wr_lv3, diff_lv3)
                + 0.15 * _league_fitness(wr_h, diff_h)
            )
            return fit, wr_c, diff_c, wr_lv3, diff_lv3

        def eval_fresh_validation(
            cand: WeightsConfig,
            inc: WeightsConfig,
            val_seed: int,
        ) -> Tuple[float, float, float, float, float, float]:
            """Fresh 288-game unseen validation gate (72 vs Champ + 216 vs 6 Lv.3 opponents)."""
            s_c = build_match_schedule(36, val_seed)
            wr_c, diff_c, _ = evaluate_matchup_suite(cand, inc, s_c, sim=sim, pool=pool, workers=workers)

            s_sp = build_match_schedule(18, val_seed + 1111)
            c_wrs, c_diffs, i_wrs, i_diffs = [], [], [], []
            for idx_s, (_, sp_w) in enumerate(sparring_opps):
                s_k = [(m, da, db, sd + idx_s * 53) for m, da, db, sd in s_sp]
                wc, dc, _ = evaluate_matchup_suite(cand, sp_w, s_k, sim=sim, pool=pool, workers=workers)
                wi, di, _ = evaluate_matchup_suite(inc, sp_w, s_k, sim=sim, pool=pool, workers=workers)
                c_wrs.append(wc)
                c_diffs.append(dc)
                i_wrs.append(wi)
                i_diffs.append(di)
            return (
                wr_c,
                diff_c,
                sum(c_wrs) / len(c_wrs),
                sum(c_diffs) / len(c_diffs),
                sum(i_wrs) / len(i_wrs),
                sum(i_diffs) / len(i_diffs),
            )

        # Initial baseline report on held-out seeds
        run_bench_suite(
            champion, num_pairs=max(args.games, 24), base_seed=args.seed + 500000,
            workers=workers, sim=sim, pool=pool, label="Initial V2.1 Champion",
        )
        seed_arch = [lv3_rush_wall_weights(), lv3_sp_nuker_weights(), lv3_greedy_big_weights()]
        for sw in seed_arch:
            sw.beam_width = champion.beam_width

        for gen in range(1, args.generations + 1):
            t_gen = time.perf_counter()
            scale = max(0.08, 0.28 * (1.0 - 0.68 * (gen - 1) / max(1, args.generations)))
            gen_seed = args.seed + gen * 1009

            # Generate diverse population: surgical single-stage + full-genome + elite crossover
            candidates: List[WeightsConfig] = []
            for k in range(args.population):
                if gen == 1 and k < len(seed_arch):
                    child = crossover_weights(champion, seed_arch[k], rng)
                    child = mutate_weights(child, rng, scale=scale * 0.5)
                elif len(elites) >= 2 and k % 6 == 5:
                    child = crossover_weights(elites[0], elites[1], rng)
                    child = mutate_weights(child, rng, scale=scale * 0.65)
                elif k % 2 == 0:
                    focus = (gen + k // 2) % 3
                    child = mutate_weights(champion, rng, scale=scale * 1.10, focus_stage=focus)
                else:
                    child = mutate_weights(champion, rng, scale=scale)
                child.beam_width = champion.beam_width
                candidates.append(child)

            inc_fit, _, _, inc_lv3_wr, inc_lv3_diff = eval_league(champion, gen_seed, args.games)

            scored: List[Tuple[float, float, float, float, float, WeightsConfig]] = []
            for cand in candidates:
                fit, wr_c, diff_c, wr_lv3, diff_lv3 = eval_league(cand, gen_seed, args.games)
                scored.append((fit, wr_c, diff_c, wr_lv3, diff_lv3, cand))

            scored.sort(key=lambda x: x[0], reverse=True)
            best_fit, best_wr_c, best_diff_c, best_wr_lv3, best_diff_lv3, best_ind = scored[0]

            # CMA/NES-style weighted centroid of top-4 challengers (cancels per-dimension noise!)
            top4 = [item[5] for item in scored[:4]]
            centroid = recombine_elites(top4)
            cent_fit, cent_wr_c, cent_diff_c, cent_wr_lv3, cent_diff_lv3 = eval_league(centroid, gen_seed, args.games)

            # Pick the stronger finalist between best individual and weighted top-4 centroid
            if cent_fit >= best_fit:
                finalist, f_tag = centroid, "CENTROID"
                f_fit, f_wr_c, f_diff_c, f_wr_lv3, f_diff_lv3 = (
                    cent_fit, cent_wr_c, cent_diff_c, cent_wr_lv3, cent_diff_lv3
                )
            else:
                finalist, f_tag = best_ind, "TOP1"
                f_fit, f_wr_c, f_diff_c, f_wr_lv3, f_diff_lv3 = (
                    best_fit, best_wr_c, best_diff_c, best_wr_lv3, best_diff_lv3
                )

            elites = [copy.deepcopy(champion), copy.deepcopy(finalist)]

            dt = time.perf_counter() - t_gen
            if f_fit > inc_fit + 0.008 and f_wr_c >= 0.50:
                # FRESH 288-game unseen validation gate (new seed every gen — ZERO overfitting!)
                fresh_val_seed = args.seed + 700000 + gen * 7919
                v_wrc, v_dc, v_clv3, v_cdl, v_ilv3, v_idl = eval_fresh_validation(
                    finalist, champion, fresh_val_seed
                )
                beats_champ = (v_wrc >= 0.525) or (v_wrc >= 0.50 and v_dc >= 1.2)
                keeps_lv3 = (v_clv3 >= v_ilv3 - 0.005) or (v_cdl >= v_idl + 0.4)
                if beats_champ and keeps_lv3:
                    hof.append(copy.deepcopy(champion))
                    if len(hof) > 6:
                        hof = [hof[0]] + hof[-5:]
                    champion = copy.deepcopy(finalist)
                    elites[0] = copy.deepcopy(champion)
                    if args.save_json:
                        champion.save_json(args.save_json)
                    if args.export_header:
                        champion.export_c_header(args.export_header)
                    print(
                        f"  [Gen {gen:02d} | {dt:4.1f}s] *** NEW CHAMPION ({f_tag}) *** "
                        f"train={f_fit:.4f}>{inc_fit:.4f} | "
                        f"FRESH-VAL vsChamp={v_wrc*100:4.1f}%({v_dc:+5.1f}) "
                        f"Lv3={v_clv3*100:4.1f}%({v_cdl:+4.1f}) vs inc {v_ilv3*100:4.1f}%({v_idl:+4.1f})",
                        flush=True,
                    )
                else:
                    print(
                        f"  [Gen {gen:02d} | {dt:4.1f}s] rejected by FRESH 288g VAL ({f_tag}) "
                        f"vsChamp={v_wrc*100:4.1f}%({v_dc:+4.1f}) Lv3={v_clv3*100:4.1f}% vs {v_ilv3*100:4.1f}%",
                        flush=True,
                    )
            else:
                print(
                    f"  [Gen {gen:02d} | {dt:4.1f}s] kept incumbent "
                    f"(inc={inc_fit:.4f}/Lv3={inc_lv3_wr*100:4.1f}%, "
                    f"best[{f_tag}]={f_fit:.4f}/vsC={f_wr_c*100:4.1f}%/Lv3={f_wr_lv3*100:4.1f}%)",
                    flush=True,
                )

        # Final large unseen-seed evaluation (72 pairs = 144 games vs init + 1008 games full bench-suite!)
        final_sched = build_match_schedule(num_pairs=72, base_seed=args.seed + 999999)
        final_vs_init_wr, final_vs_init_diff, _ = evaluate_matchup_suite(
            champion, base_weights, final_sched, sim=sim, pool=pool, workers=workers
        )
        print(
            f"\nFinal Trained Champion vs Initial V2.1 Default (unseen {len(final_sched)*2} games): "
            f"WR={final_vs_init_wr*100:.1f}%, avg_diff={final_vs_init_diff:+.2f}",
            flush=True,
        )
        run_bench_suite(
            champion, num_pairs=max(args.games, 36), base_seed=args.seed + 999999,
            workers=workers, sim=sim, pool=pool, label="Final Trained V2.1 Champion",
        )

        if args.save_json:
            champion.save_json(args.save_json)
            print(f"Saved tuned weights JSON -> {args.save_json}")
        if args.export_header:
            champion.export_c_header(args.export_header)
            print(f"Exported STM32 C99 header -> {args.export_header}")

        return 0
    finally:
        if pool is not None:
            pool.shutdown(wait=True)


if __name__ == "__main__":
    raise SystemExit(main())
