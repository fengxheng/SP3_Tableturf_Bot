"""Offline WIN vs LOSE diagnostic over archived live matches (Milestone 6 Phase 0).

Reads debug_output/matches/match_*_{WIN,LOSE,DRAW}/ (packets.bin + events.log + meta.json),
rebuilds per-turn board/hand/SP trajectories and compares wins against losses.

    uv run python platform/pc/winloss_report.py --since 20261201_2220 \
        --out-md Doc/V2_08_V3.3实机胜负对照诊断报告.md --out-json debug_output/stats/winloss_v33.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_PC_DIR = Path(__file__).resolve().parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import (  # noqa: E402
    BOARD_MAX_SIZE,
    DECK_UNKNOWN,
    PACKET_SIZE,
    BoardCell,
    GamePhase,
    HandCardInfo,
    TableturfStatePacket,
)

_ROOT = _PC_DIR.parent.parent
_PAD = 8
_ANCHORS = BOARD_MAX_SIZE + _PAD
_TURN_RE = re.compile(r"STATE seq=\d+ phase=\w+ turn=(\d+)")
# Text above this marker in --out-md is hand-written and preserved on regeneration.
_AUTO_MARKER = "<!-- winloss_report.py: AUTO-GENERATED BELOW -->"


@dataclass
class TurnState:
    turn: int
    my_cells: int
    en_cells: int
    my_sp: int
    enemy_sp: Optional[int]
    hand_cells: List[int]
    normal_playable_cards: int
    special_playable_cards: int


@dataclass
class MatchStats:
    name: str
    outcome: str
    npc: str
    map_name: str
    deck_slot: int
    turns: Dict[int, TurnState] = field(default_factory=dict)
    my_pass_turns: List[int] = field(default_factory=list)
    my_special_turns: List[int] = field(default_factory=list)
    enemy_special_turns: List[int] = field(default_factory=list)
    enemy_pass_turns: List[int] = field(default_factory=list)
    collision_walls: int = 0
    mulligan_redraw: bool = False

    def diff(self, turn: int) -> Optional[int]:
        ts = self.turns.get(turn)
        return None if ts is None else ts.my_cells - ts.en_cells

    @property
    def stuck_turns(self) -> List[int]:
        return sorted(t for t, ts in self.turns.items() if ts.normal_playable_cards == 0)

    @property
    def mid_stuck_turns(self) -> List[int]:
        """Stuck with >= 3 turns left (T2/T1 board saturation is common even in wins)."""
        return [t for t in self.stuck_turns if t >= 3]

    @property
    def forced_pass_turns(self) -> List[int]:
        return sorted(
            t
            for t, ts in self.turns.items()
            if ts.normal_playable_cards == 0 and ts.special_playable_cards == 0
        )


# ---------------------------------------------------------------------------
# Placement legality (numpy, mirrors core rules: normal = all EMPTY + 8-nb own ink;
# special = no WALL/special cells + 8-nb own special cell)
# ---------------------------------------------------------------------------

def _dilate8(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1)
    out = np.zeros_like(mask)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            out |= p[1 + dr : 1 + dr + mask.shape[0], 1 + dc : 1 + dc + mask.shape[1]]
    return out


def _card_rotations(card: HandCardInfo) -> List[np.ndarray]:
    occ = np.asarray(card.grid) != 0
    rots: List[np.ndarray] = []
    seen = set()
    for k in range(4):
        cells = np.argwhere(np.rot90(occ, k))
        if cells.size == 0:
            continue
        cells = cells - cells.min(axis=0)
        key = cells.tobytes()
        if key not in seen:
            seen.add(key)
            rots.append(cells)
    return rots


def _any_legal(ok: np.ndarray, adj: np.ndarray, rots: Sequence[np.ndarray]) -> bool:
    ok_p = np.pad(ok, _PAD)
    adj_p = np.pad(adj, _PAD)
    for cells in rots:
        all_ok = np.ones((_ANCHORS, _ANCHORS), dtype=bool)
        any_adj = np.zeros((_ANCHORS, _ANCHORS), dtype=bool)
        for dr, dc in cells:
            all_ok &= ok_p[dr : dr + _ANCHORS, dc : dc + _ANCHORS]
            any_adj |= adj_p[dr : dr + _ANCHORS, dc : dc + _ANCHORS]
        if np.any(all_ok & any_adj):
            return True
    return False


def playable_card_counts(board: np.ndarray, hand: Sequence[HandCardInfo], my_sp: int) -> Tuple[int, int]:
    b = np.asarray(board)
    my_any = (b == BoardCell.MY_NORMAL) | (b == BoardCell.MY_SPECIAL)
    my_spc = b == BoardCell.MY_SPECIAL
    empty = b == BoardCell.EMPTY
    sp_ok = (b != BoardCell.WALL) & (b != BoardCell.MY_SPECIAL) & (b != BoardCell.ENEMY_SPECIAL)
    adj_any = _dilate8(my_any)
    adj_sp = _dilate8(my_spc)
    n_norm = n_sp = 0
    for card in hand:
        if not card.valid:
            continue
        rots = _card_rotations(card)
        if _any_legal(empty, adj_any, rots):
            n_norm += 1
        if card.sp_cost > 0 and my_sp >= card.sp_cost and _any_legal(sp_ok, adj_sp, rots):
            n_sp += 1
    return n_norm, n_sp


# ---------------------------------------------------------------------------
# Match parsing
# ---------------------------------------------------------------------------

def _turn_packets(raw: bytes) -> Dict[int, TableturfStatePacket]:
    """Last settled (non-dimmed, full hand) TURN_HAND packet per turn."""
    n = len(raw) // PACKET_SIZE
    if n == 0:
        return {}
    # Header bytes 4/5/7 = game_phase / turn_left / special_active; pre-filter before CRC unpack.
    hdr = np.frombuffer(raw, dtype=np.uint8, count=n * PACKET_SIZE).reshape(n, PACKET_SIZE)[:, :8]
    cand = (hdr[:, 4] == int(GamePhase.TURN_HAND)) & (hdr[:, 5] >= 1) & (hdr[:, 5] <= 12) & (hdr[:, 7] == 0)
    best: Dict[int, TableturfStatePacket] = {}
    for idx in np.flatnonzero(cand)[::-1]:
        t = int(hdr[idx, 5])
        if t in best:
            continue
        off = int(idx) * PACKET_SIZE
        try:
            pkt = TableturfStatePacket.unpack(raw[off : off + PACKET_SIZE])
        except Exception:
            continue
        if all(h.valid for h in pkt.hand):
            best[t] = pkt
    return best


def _parse_events(path: Path) -> Tuple[List[int], List[int], bool]:
    passes: set[int] = set()
    specials: set[int] = set()
    redraw = False
    cur_turn = 0
    if not path.is_file():
        return [], [], False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _TURN_RE.search(line)
        if m:
            cur_turn = int(m.group(1))
        if "AI#MULLIGAN_REDRAW" in line:
            redraw = True
        elif "TURN_HAND -> PASS macro" in line and cur_turn:
            passes.add(cur_turn)
        elif "TURN_HAND -> activate Special" in line and cur_turn:
            specials.add(cur_turn)
    return sorted(passes, reverse=True), sorted(specials, reverse=True), redraw


def parse_match(d: Path) -> Optional[MatchStats]:
    outcome = d.name.rsplit("_", 1)[-1]
    if outcome not in ("WIN", "LOSE", "DRAW"):
        return None
    meta_p, pk_p = d / "meta.json", d / "packets.bin"
    if not (meta_p.is_file() and pk_p.is_file()):
        return None
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if int(meta.get("npc_level") or 0) != 3:
        return None
    pkts = _turn_packets(pk_p.read_bytes())
    if len(pkts) < 10:
        return None
    ms = MatchStats(
        name=d.name,
        outcome=outcome,
        npc=str(meta.get("npc_name", "")),
        map_name=str(meta.get("map_name", "")),
        deck_slot=int(meta.get("deck_slot") or 0),
    )
    ms.my_pass_turns, ms.my_special_turns, ms.mulligan_redraw = _parse_events(d / "events.log")

    prev_board: Optional[np.ndarray] = None
    for t in range(12, 0, -1):
        pkt = pkts.get(t)
        if pkt is None:
            prev_board = None
            continue
        b = pkt.board
        n_norm, n_sp = playable_card_counts(b, pkt.hand, int(pkt.my_sp))
        esp = int(pkt.deck_info.enemy_sp)
        ms.turns[t] = TurnState(
            turn=t,
            my_cells=int(np.count_nonzero((b == BoardCell.MY_NORMAL) | (b == BoardCell.MY_SPECIAL))),
            en_cells=int(np.count_nonzero((b == BoardCell.ENEMY_NORMAL) | (b == BoardCell.ENEMY_SPECIAL))),
            my_sp=int(pkt.my_sp),
            enemy_sp=None if esp == DECK_UNKNOWN else esp,
            hand_cells=[int(h.cell_count) for h in pkt.hand],
            normal_playable_cards=n_norm,
            special_playable_cards=n_sp,
        )
        if prev_board is not None:
            played_turn = t + 1
            new_walls = int(np.count_nonzero((b == BoardCell.WALL) & (prev_board == BoardCell.EMPTY)))
            ms.collision_walls += new_walls
            en_now = (b == BoardCell.ENEMY_NORMAL) | (b == BoardCell.ENEMY_SPECIAL)
            en_prev = (prev_board == BoardCell.ENEMY_NORMAL) | (prev_board == BoardCell.ENEMY_SPECIAL)
            if np.any(en_now & (prev_board == BoardCell.MY_NORMAL)):
                ms.enemy_special_turns.append(played_turn)
            if not np.any(en_now & ~en_prev) and new_walls == 0:
                ms.enemy_pass_turns.append(played_turn)
        prev_board = b
    return ms


# ---------------------------------------------------------------------------
# Aggregation & report
# ---------------------------------------------------------------------------

def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _median(vals: Sequence[float]) -> float:
    return float(statistics.median(vals)) if vals else float("nan")


def _rate(k: int, n: int) -> str:
    return f"{k}/{n} ({k / n * 100:.1f}%)" if n else "-"


def _fisher_one_sided(a: int, b: int, c: int, d: int) -> float:
    """P(X >= a) for 2x2 [[a, b], [c, d]] under hypergeometric null."""
    n1, n2, k = a + b, c + d, a + c
    denom = math.comb(n1 + n2, k)
    return sum(math.comb(n1, x) * math.comb(n2, k - x) for x in range(a, min(n1, k) + 1)) / denom


def classify_loss(ms: MatchStats) -> str:
    d6, d3 = ms.diff(6), ms.diff(3)
    if d3 is not None and d3 >= 5:
        return "B 残局翻盘"
    if d6 is not None and d6 <= -10:
        return "A 前中盘崩"
    if ms.mid_stuck_turns:
        first = max(ms.mid_stuck_turns)
        d_first = ms.diff(first)
        if d_first is not None and d_first >= -5:
            return "C 中盘被封卡死"
    if d6 is not None and d3 is not None and d6 - d3 >= 8:
        return "E T6→T3 逐步失地"
    return "D 胶着惜败"


def build_report(matches: List[MatchStats], ref_losses: List[MatchStats], since: str) -> str:
    wins = [m for m in matches if m.outcome == "WIN"]
    losses = [m for m in matches if m.outcome == "LOSE"]
    draws = [m for m in matches if m.outcome == "DRAW"]
    nonwins = losses + draws
    out: List[str] = []
    w = out.append

    w(f"## 1. 数据集\n")
    w(f"- 来源：`debug_output/matches/` 中 `{since}` 之后保存的 Lv.3 对局（胜局轻量包 + 败/平局完整包），由 [winloss_report.py](../platform/pc/winloss_report.py) 生成。")
    w(f"- 可解析对局：**{len(matches)}**（胜 {len(wins)} / 负 {len(losses)} / 平 {len(draws)}）；参照组：V3.2 时期败局 {len(ref_losses)} 局（当时未录胜局）。")
    w("- 每回合取该回合最后一帧「非压暗、4 张手牌齐全」的 `TURN_HAND` 包；分差 = 我方格数 − 敌方格数（回合开始时，即上一手结算后）。")
    w("- 「卡死回合」= 4 张手牌均无常规合法落点；「强迫 Pass」= 卡死且也无可用大招。合法性按核心规则用 numpy 重算。")
    w("- 注意：T1 结算后的终局盘面不在包内，下表最后一列是 **T1 开局** 分差。\n")

    def row(label: str, f) -> str:
        cols = [f(g) for g in (wins, losses, draws, ref_losses)]
        return f"| {label} | " + " | ".join(cols) + " |"

    w("## 2. 胜 / 负 / 平 关键指标对照\n")
    w("| 指标（每局） | V3.3 胜局 | V3.3 负局 | V3.3 平局 | V3.2 负局（参照） |")
    w("| :--- | :---: | :---: | :---: | :---: |")
    w(row("局数", lambda g: str(len(g))))
    w(row("我方 Pass 次数（均值）", lambda g: f"{_mean([len(m.my_pass_turns) for m in g]):.2f}"))
    w(row("出现 ≥1 次 Pass 的对局", lambda g: _rate(sum(1 for m in g if m.my_pass_turns), len(g))))
    w(row("卡死回合数（均值，含 T2/T1）", lambda g: f"{_mean([len(m.stuck_turns) for m in g]):.2f}"))
    w(row("出现 ≥1 次卡死的对局（含 T2/T1）", lambda g: _rate(sum(1 for m in g if m.stuck_turns), len(g))))
    w(row("出现 T≥3 中盘卡死的对局", lambda g: _rate(sum(1 for m in g if m.mid_stuck_turns), len(g))))
    w(row("强迫 Pass 回合数（均值）", lambda g: f"{_mean([len(m.forced_pass_turns) for m in g]):.2f}"))
    w(row("敌方 Pass 次数（均值）", lambda g: f"{_mean([len(m.enemy_pass_turns) for m in g]):.2f}"))
    w(row("我方大招次数（均值）", lambda g: f"{_mean([len(m.my_special_turns) for m in g]):.2f}"))
    w(row("敌方大招次数（≥覆盖我方格，均值）", lambda g: f"{_mean([len(m.enemy_special_turns) for m in g]):.2f}"))
    w(row("碰撞变墙格数（均值）", lambda g: f"{_mean([m.collision_walls for m in g]):.1f}"))
    w(row("开局重抽率", lambda g: _rate(sum(1 for m in g if m.mulligan_redraw), len(g))))
    w(row("T3 开局我方 SP（中位）", lambda g: f"{_median([m.turns[3].my_sp for m in g if 3 in m.turns]):.0f}"))
    w(row("T3 开局敌方 SP（中位）", lambda g: f"{_median([m.turns[3].enemy_sp for m in g if 3 in m.turns and m.turns[3].enemy_sp is not None]):.0f}"))
    w(row("T1 开局我方 SP（中位）", lambda g: f"{_median([m.turns[1].my_sp for m in g if 1 in m.turns]):.0f}"))
    w("")

    w("## 3. 分差轨迹（回合开始时 我方−敌方，中位数 [P10, P90]）\n")
    w("| 回合 | V3.3 胜局 | V3.3 负局 | V3.3 平局 | V3.2 负局（参照） |")
    w("| :---: | :---: | :---: | :---: | :---: |")
    for t in (11, 9, 7, 6, 5, 4, 3, 2, 1):
        cells = []
        for g in (wins, losses, draws, ref_losses):
            vals = sorted(v for v in (m.diff(t) for m in g) if v is not None)
            if not vals:
                cells.append("-")
                continue
            p10 = vals[int(0.1 * (len(vals) - 1))]
            p90 = vals[int(0.9 * (len(vals) - 1))]
            cells.append(f"{_median(vals):+.0f} [{p10:+d}, {p90:+d}]")
        w(f"| T{t} | " + " | ".join(cells) + " |")
    w("")

    w("## 3b. 逐回合卡死率 / Pass 率（该回合开始时 4 张手牌均无常规落点 / 实际 Pass）\n")
    w("| 回合 | 胜局卡死 | 非胜卡死 | 胜局 Pass | 非胜 Pass | 卡死回合手牌均格数（胜 / 非胜） |")
    w("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for t in (8, 7, 6, 5, 4, 3, 2, 1):
        cols = []
        for g in (wins, nonwins):
            have = [m for m in g if t in m.turns]
            cols.append(_rate(sum(1 for m in have if t in m.stuck_turns), len(have)))
        for g in (wins, nonwins):
            cols.append(_rate(sum(1 for m in g if t in m.my_pass_turns), len(g)))
        hc = []
        for g in (wins, nonwins):
            cells = [sum(m.turns[t].hand_cells) / 4 for m in g if t in m.stuck_turns]
            hc.append(f"{_mean(cells):.1f}" if cells else "-")
        cols.append(" / ".join(hc))
        w(f"| T{t} | " + " | ".join(cols) + " |")
    w("")

    w("## 4. 条件败率：哪些信号真正预示失败\n")
    w("以 V3.3 全部对局为样本，比较「出现该信号」与「未出现」两组的非胜率（负+平），单侧 Fisher 精确检验。\n")
    w("| 信号 | 出现时非胜率 | 未出现时非胜率 | 相对风险 | p 值 |")
    w("| :--- | :---: | :---: | :---: | :---: |")
    signals = [
        ("≥1 次卡死（含 T2/T1）", lambda m: bool(m.stuck_turns)),
        ("T≥3 中盘卡死", lambda m: bool(m.mid_stuck_turns)),
        ("T≥4 卡死", lambda m: any(t >= 4 for t in m.stuck_turns)),
        ("≥1 次强迫 Pass", lambda m: bool(m.forced_pass_turns)),
        ("≥1 次 Pass（含主动攒 SP）", lambda m: bool(m.my_pass_turns)),
        ("T6 开局落后 ≥5", lambda m: (m.diff(6) or 0) <= -5),
        ("T3 开局落后", lambda m: (m.diff(3) or 0) < 0),
        ("T3 开局敌方 SP ≥ 我方 SP+2", lambda m: 3 in m.turns and m.turns[3].enemy_sp is not None and m.turns[3].enemy_sp >= m.turns[3].my_sp + 2),
        ("碰撞变墙 ≥8 格", lambda m: m.collision_walls >= 8),
        ("开局重抽", lambda m: m.mulligan_redraw),
    ]
    for label, pred in signals:
        yes = [m for m in matches if pred(m)]
        no = [m for m in matches if not pred(m)]
        a = sum(1 for m in yes if m.outcome != "WIN")
        c = sum(1 for m in no if m.outcome != "WIN")
        ry = a / len(yes) if yes else float("nan")
        rn = c / len(no) if no else float("nan")
        rr = ry / rn if no and rn > 0 else float("inf")
        p = _fisher_one_sided(a, len(yes) - a, c, len(no) - c) if yes and no else float("nan")
        w(f"| {label} | {_rate(a, len(yes))} | {_rate(c, len(no))} | {rr:.2f}× | {p:.3g} |")
    w("")

    w("## 5. 非胜局分型（V3.3）\n")
    w("分型按优先级判定：B 残局翻盘（T3 开局领先 ≥5 仍未胜）> A 前中盘崩（T6 开局落后 ≥10）> C 中盘被封卡死（T≥3 出现卡死且首次卡死时分差 ≥−5，即卡死发生在落败之前）> E T6→T3 逐步失地（T6→T3 分差下滑 ≥8）> D 胶着惜败。\n")
    cats: Dict[str, List[MatchStats]] = {}
    for m in nonwins:
        cats.setdefault(classify_loss(m), []).append(m)
    ref_cats: Dict[str, int] = {}
    for m in ref_losses:
        k = classify_loss(m)
        ref_cats[k] = ref_cats.get(k, 0) + 1
    w("| 分型 | V3.3 非胜局 | 占比 | V3.2 负局占比（参照） |")
    w("| :--- | :---: | :---: | :---: |")
    for k in sorted(set(cats) | set(ref_cats)):
        n = len(cats.get(k, []))
        w(f"| {k} | {n} | {n / max(1, len(nonwins)) * 100:.0f}% | {ref_cats.get(k, 0) / max(1, len(ref_losses)) * 100:.0f}% |")
    w("")

    w("## 6. 分 NPC 汇总（V3.3）\n")
    w("| NPC | 地图 | 局数 | 非胜 | 非胜分型 | 胜局 T≥3 卡死率 | 非胜 T≥3 卡死率 |")
    w("| :--- | :--- | :---: | :---: | :--- | :---: | :---: |")
    by_npc: Dict[str, List[MatchStats]] = {}
    for m in matches:
        by_npc.setdefault(m.npc or "?", []).append(m)
    for npc, g in sorted(by_npc.items(), key=lambda kv: -sum(1 for m in kv[1] if m.outcome != "WIN")):
        nw = [m for m in g if m.outcome != "WIN"]
        gw = [m for m in g if m.outcome == "WIN"]
        kinds: Dict[str, int] = {}
        for m in nw:
            kk = classify_loss(m)[0]
            kinds[kk] = kinds.get(kk, 0) + 1
        kind_s = " ".join(f"{k}{v}" for k, v in sorted(kinds.items())) or "-"
        maps = sorted({m.map_name for m in g})
        w(
            f"| {npc} | {'/'.join(maps)} | {len(g)} | {len(nw)} | {kind_s} | "
            f"{_rate(sum(1 for m in gw if m.mid_stuck_turns), len(gw))} | {_rate(sum(1 for m in nw if m.mid_stuck_turns), len(nw))} |"
        )
    w("")

    w("## 7. V3.3 非胜局明细（可作 Phase 2 回放/回归局面）\n")
    w("| 对局 | 结果 | NPC | 分型 | T9 | T6 | T3 | T1 | 卡死回合 | Pass 回合 | 我方大招回合 | T3 SP 我/敌 | 碰撞墙 |")
    w("| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- | :--- | :---: | :---: |")
    for m in sorted(nonwins, key=lambda x: x.name):
        def dv(t: int) -> str:
            v = m.diff(t)
            return "-" if v is None else f"{v:+d}"
        t3 = m.turns.get(3)
        sp3 = f"{t3.my_sp}/{t3.enemy_sp if t3.enemy_sp is not None else '?'}" if t3 else "-"
        w(
            f"| `{m.name[6:21]}` | {m.outcome} | {m.npc} | {classify_loss(m)} | {dv(9)} | {dv(6)} | {dv(3)} | {dv(1)} | "
            f"{','.join(f'T{t}' for t in sorted(m.stuck_turns, reverse=True)) or '-'} | "
            f"{','.join(f'T{t}' for t in m.my_pass_turns) or '-'} | "
            f"{','.join(f'T{t}' for t in m.my_special_turns) or '-'} | {sp3} | {m.collision_walls} |"
        )
    w("")
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matches-dir", default=str(_ROOT / "debug_output" / "matches"))
    ap.add_argument("--since", default="20261201_2220", help="Match timestamp prefix lower bound (YYYYMMDD_HHMM)")
    ap.add_argument("--out-md", default="", help="Write markdown report body to this path")
    ap.add_argument("--out-json", default="", help="Write per-match metrics JSON to this path")
    args = ap.parse_args(argv)

    root = Path(args.matches_dir)
    cur: List[MatchStats] = []
    ref: List[MatchStats] = []
    for d in sorted(root.glob("match_*")):
        ts = d.name[6:19]
        ms = parse_match(d)
        if ms is None:
            continue
        if ts >= args.since:
            cur.append(ms)
        elif ms.outcome == "LOSE":
            ref.append(ms)

    md = build_report(cur, ref, args.since)
    if args.out_md:
        out_p = Path(args.out_md)
        head = ""
        if out_p.is_file():
            old = out_p.read_text(encoding="utf-8")
            if _AUTO_MARKER in old:
                head = old.split(_AUTO_MARKER, 1)[0]
        out_p.write_text(f"{head}{_AUTO_MARKER}\n\n{md}\n", encoding="utf-8")
    else:
        print(md)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(
            json.dumps([asdict(m) for m in cur], ensure_ascii=False, indent=1), encoding="utf-8"
        )
    print(f"[winloss] parsed {len(cur)} matches since {args.since} (+{len(ref)} reference losses)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
