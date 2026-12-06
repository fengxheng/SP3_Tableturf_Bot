"""Phase 3 rollout parity & single-thread performance harness against a frozen reference DLL.

The bitboard core must stay bit-identical to the frozen V3.4 array core: same rollout
candidates, identical per-candidate TT_RolloutStats_t and profile counters, and the same
final decision at full budget.

    uv run python platform/pc/rollout_bench.py --ref-dll build/frozen_v34_core.dll
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

_PC_DIR = Path(__file__).resolve().parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import GamePhase, TableturfStatePacket  # noqa: E402
from py_bridge import (  # noqa: E402
    TT_FEAT_PHASE1_DEFAULT,
    MatchContext,
    RolloutMode,
    TableturfCoreBridge,
)

_ROOT = _PC_DIR.parent.parent
State = Tuple[str, TableturfStatePacket, MatchContext]


def _with_budget(ctx: MatchContext, budget: int) -> MatchContext:
    c = copy.deepcopy(ctx)
    c.budget.rollout_budget = int(budget)
    c.budget.top_k = 12
    c.budget.halving_keep_k = 4
    c.budget.reserved_mode = int(RolloutMode.DEFAULT)
    return c


def build_sim_states(bridge: TableturfCoreBridge, seeds: Sequence[int]) -> List[State]:
    import tuner_sim as ts
    from py_bridge import WeightsConfig

    out: List[State] = []
    for seed in seeds:
        for m_code, turn, pkt, ctx in ts._collect_profile_snapshots(bridge, WeightsConfig(), seed_base=seed):
            out.append((f"sim:{m_code}:T{turn}:s{seed}", pkt, ctx))
    return out


def build_real_states(max_matches: int) -> List[State]:
    import winloss_report as wl
    from vision.deck_config import DeckMapConfig
    from vision.deck_tracker import MatchDeckTracker, resolve_live_enemy_identity

    decks_path = _PC_DIR / "configs" / "map_decks.json"
    deck_cfg = DeckMapConfig.load(decks_path) if decks_path.is_file() else None
    dirs = sorted((_ROOT / "debug_output" / "matches").glob("match_*"))
    if not dirs or max_matches <= 0:
        return []
    step = max(1, len(dirs) // max_matches)
    out: List[State] = []
    for d in dirs[::step][:max_matches]:
        meta_p, pk_p = d / "meta.json", d / "packets.bin"
        if not (meta_p.is_file() and pk_p.is_file()):
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        pkts = wl._turn_packets(pk_p.read_bytes())
        if len(pkts) < 10:
            continue
        trk = MatchDeckTracker(turn_debounce_frames=1)
        slot = int(meta.get("deck_slot") or 0)
        cards = deck_cfg.get_deck_card_numbers(slot) if (deck_cfg is not None and slot > 0) else None
        if cards:
            trk.set_known_deck_card_numbers(cards)
        trk.set_enemy_identity(*resolve_live_enemy_identity(str(meta.get("npc_name", ""))))
        for t in range(12, 0, -1):
            pkt = pkts.get(t)
            if pkt is None:
                continue
            esp = int(pkt.deck_info.enemy_sp)
            trk.update(
                board=pkt.board, hand=pkt.hand, phase=GamePhase.TURN_HAND, turn_left=t,
                observed_enemy_sp=None if esp == 0xFF else esp,
            )
            out.append((f"real:{d.name[6:21]}:T{t}", pkt, trk.build_match_context(TT_FEAT_PHASE1_DEFAULT)))
    return out


def _stats_tuple(s) -> tuple:
    return (s.games_run, s.wins, s.draws, s.diff_sum, s.value_sum, tuple(s.worst_diffs))


def check_parity(ref: TableturfCoreBridge, new: TableturfCoreBridge, states: List[State], worlds: int) -> int:
    bad = 0
    for name, pkt, ctx in states:
        c = _with_budget(ctx, 1600)
        cr = ref.prepare_rollout_candidates(pkt, match_ctx=c)
        cn = new.prepare_rollout_candidates(pkt, match_ctx=c)
        if cr != cn:
            print(f"[MISMATCH] candidates {name}")
            bad += 1
            continue
        if len(cr) < 2:
            continue
        seed = ref.derive_rollout_seed(pkt, c)
        sr, pr = ref.run_rollout_batch(pkt, cr, seed, worlds, match_ctx=c, collect_profile=True)
        sn, pn = new.run_rollout_batch(pkt, cn, seed, worlds, match_ctx=c, collect_profile=True)
        if [_stats_tuple(x) for x in sr] != [_stats_tuple(x) for x in sn]:
            print(f"[MISMATCH] stats {name}")
            bad += 1
        elif pr != pn:
            print(f"[MISMATCH] profile counters {name}: ref={pr} new={pn}")
            bad += 1
    return bad


def bench(
    bridges: Sequence[Tuple[str, TableturfCoreBridge]], states: List[State], budget: int
) -> Tuple[dict, int]:
    lat = {label: [] for label, _ in bridges}
    mismatches = 0
    for name, pkt, ctx in states:
        c = _with_budget(ctx, budget)
        decs = []
        for label, br in bridges:
            t0 = time.perf_counter()
            decs.append(br.compute_best_move_rollout(pkt, match_ctx=c, num_threads=1))
            lat[label].append((time.perf_counter() - t0) * 1000.0)
        if any(d != decs[0] for d in decs[1:]):
            print(f"[MISMATCH] decision {name}")
            mismatches += 1
    return lat, mismatches


def _summ(v: List[float]) -> str:
    s = sorted(v)
    return f"mean={statistics.fmean(s):7.1f} ms  p95={s[int(0.95 * (len(s) - 1))]:7.1f} ms  max={s[-1]:7.1f} ms"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref-dll", default=str(_ROOT / "build" / "frozen_v34_core.dll"))
    ap.add_argument("--new-dll", default="", help="Defaults to the build/ core library")
    ap.add_argument("--sim-seeds", default="20261202,20261206")
    ap.add_argument("--real-matches", type=int, default=6)
    ap.add_argument("--worlds", type=int, default=48, help="Rollouts per candidate for stats parity")
    ap.add_argument("--budget", type=int, default=2000, help="Rollout budget for the latency benchmark")
    ap.add_argument("--bench-limit", type=int, default=60, help="States used for the latency benchmark (0=all)")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args(argv)

    ref = TableturfCoreBridge(args.ref_dll)
    new = TableturfCoreBridge(args.new_dll or None)
    try:
        states = build_sim_states(new, [int(x) for x in args.sim_seeds.split(",") if x.strip()])
        states += build_real_states(args.real_matches)
        print(f"[corpus] {len(states)} states | ref={ref.lib_path.name} new={new.lib_path}")
        rc = 0
        if not args.skip_parity:
            t0 = time.perf_counter()
            bad = check_parity(ref, new, states, args.worlds)
            print(f"[parity] {len(states) - bad}/{len(states)} identical ({time.perf_counter() - t0:.1f}s)")
            rc |= 1 if bad else 0
        if not args.skip_bench:
            sub = states if args.bench_limit <= 0 else states[:: max(1, len(states) // args.bench_limit)]
            lat, mism = bench([("ref", ref), ("new", new)], sub, args.budget)
            print(f"[bench] budget={args.budget} 1T over {len(sub)} states | decision mismatches={mism}")
            for label, v in lat.items():
                print(f"  {label}: {_summ(v)}")
            speed = statistics.fmean(lat["ref"]) / max(1e-9, statistics.fmean(lat["new"]))
            print(f"  speedup (mean): {speed:.2f}x")
            rc |= 2 if mism else 0
        return rc
    finally:
        ref.close()
        new.close()


if __name__ == "__main__":
    raise SystemExit(main())
