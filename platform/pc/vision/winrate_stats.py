"""Persistent Tableturf match win-rate tracking, aggregation, and report generation.

Records every finished match to `debug_output/stats/match_history.jsonl`, supports
querying/filtering by NPC, map, and deck, renders CJK-aligned terminal tables, and
auto-generates Markdown + CSV win-rate reports whenever `vision_extractor.py` exits.
"""

from __future__ import annotations

import csv
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from protocol import GamePhase, TableturfStatePacket
from vision.config import MapConfig
from vision.deck_config import DeckMapConfig, format_deck_label
from vision.stage_catalog import StageCatalog, get_default_stage_catalog

VALID_OUTCOMES = ("WIN", "LOSE", "DRAW")

GROUP_ALIASES: Dict[str, str] = {
    "all": "all",
    "npc": "npc",
    "npc-level": "npc_level",
    "npc_level": "npc_level",
    "map": "map",
    "deck": "deck",
    "map-deck": "map_deck",
    "map_deck": "map_deck",
    "npc-map-deck": "npc_map_deck",
    "npc_map_deck": "npc_map_deck",
}


def _display_width(text: str) -> int:
    """Compute monospace terminal column width for mixed ASCII + CJK text."""
    w = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        w += 2 if unicodedata.east_asian_width(ch) in ("F", "W") else 1
    return w


def _pad_display(text: str, width: int, align: str = "left") -> str:
    cur = _display_width(text)
    pad = max(0, width - cur)
    if align == "right":
        return (" " * pad) + text
    return text + (" " * pad)


@dataclass
class MatchStatRecord:
    """Single completed Tableturf match result with full NPC/map/deck metadata."""

    timestamp: str
    session_id: str
    outcome: str
    npc_name: str = ""
    npc_level: int = 0
    map_code: str = ""
    map_name_zh: str = ""
    raw_map_name: str = ""
    deck_slot: int = 0
    deck_name: str = ""
    duration_sec: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "timestamp": self.timestamp,
            "session_id": self.session_id,
            "outcome": self.outcome,
            "npc_name": self.npc_name,
            "npc_level": int(self.npc_level),
            "map_code": self.map_code,
            "map_name_zh": self.map_name_zh,
            "raw_map_name": self.raw_map_name,
            "deck_slot": int(self.deck_slot),
            "deck_name": self.deck_name,
            "duration_sec": round(float(self.duration_sec), 2),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, object]) -> "MatchStatRecord":
        outcome = str(raw.get("outcome", "UNKNOWN")).strip().upper()
        if outcome not in VALID_OUTCOMES:
            outcome = "UNKNOWN"
        return cls(
            timestamp=str(raw.get("timestamp", "")),
            session_id=str(raw.get("session_id", "")),
            outcome=outcome,
            npc_name=str(raw.get("npc_name", "")),
            npc_level=int(raw.get("npc_level", 0) or 0),
            map_code=str(raw.get("map_code", "")),
            map_name_zh=str(raw.get("map_name_zh", "")),
            raw_map_name=str(raw.get("raw_map_name", "")),
            deck_slot=int(raw.get("deck_slot", 0) or 0),
            deck_name=str(raw.get("deck_name", "")),
            duration_sec=float(raw.get("duration_sec", 0.0) or 0.0),
        )


@dataclass
class WinRateRow:
    """Aggregated win/loss/draw row for one group."""

    key: str
    label: str
    total: int = 0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    extra: str = ""

    @property
    def win_rate(self) -> float:
        return (100.0 * self.wins / self.total) if self.total > 0 else 0.0


def load_match_history(path: str | Path) -> List[MatchStatRecord]:
    """Load MatchStatRecords from a JSONL file, skipping blank or corrupt lines."""
    p = Path(path)
    if not p.is_file():
        return []
    records: List[MatchStatRecord] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            rec = MatchStatRecord.from_dict(obj)
            if rec.outcome in VALID_OUTCOMES:
                records.append(rec)
    return records


def append_match_record(path: str | Path, record: MatchStatRecord) -> None:
    """Append a single MatchStatRecord as one UTF-8 JSON line."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        f.flush()


def _resolve_record_map(
    rec: MatchStatRecord, catalog: StageCatalog
) -> Tuple[str, str]:
    """Return (canonical_map_key, display_map_label) for a MatchStatRecord."""
    for cand in (rec.map_code, rec.raw_map_name, rec.map_name_zh):
        if not cand or not cand.strip():
            continue
        st = catalog.resolve_stage_name(cand)
        if st is not None:
            return st.code_name, st.display_name
    fallback = (rec.map_code or rec.raw_map_name or rec.map_name_zh).strip()
    if not fallback:
        return "unknown", "未知地图"
    return fallback, fallback


def _latest_deck_slot_names(records: Sequence[MatchStatRecord]) -> Dict[int, str]:
    """Resolve latest non-empty friendly name for each positive deck slot."""
    names: Dict[int, str] = {}
    for rec in records:
        if rec.deck_slot > 0 and rec.deck_name.strip():
            names[int(rec.deck_slot)] = rec.deck_name.strip()
    return names


def _resolve_record_deck(
    rec: MatchStatRecord, slot_names: Dict[int, str]
) -> Tuple[str, str]:
    """Return (canonical_deck_key, display_deck_label) for a MatchStatRecord."""
    if rec.deck_slot > 0:
        dname = slot_names.get(rec.deck_slot, rec.deck_name).strip()
        return f"slot:{rec.deck_slot}", format_deck_label(rec.deck_slot, dname)
    dname = rec.deck_name.strip()
    if dname:
        return f"name:{dname}", format_deck_label(0, dname)
    return "unknown", "未知卡组"


def filter_records(
    records: Sequence[MatchStatRecord],
    *,
    npc: str = "",
    map_query: str = "",
    deck: str = "",
    level: int = 0,
    session_id: str = "",
    since: str = "",
    catalog: Optional[StageCatalog] = None,
) -> List[MatchStatRecord]:
    """Filter match records by NPC, map, deck, level, session_id, and timestamp."""
    cat = catalog if catalog is not None else get_default_stage_catalog()
    slot_names = _latest_deck_slot_names(records)

    npc_q = cat.normalize_npc_name(npc).lower() if npc.strip() else ""
    map_q_raw = map_query.strip()
    map_q_stage = cat.resolve_stage_name(map_q_raw) if map_q_raw else None

    deck_q_raw = deck.strip()
    deck_slot_q: Optional[int] = None
    if deck_q_raw:
        m = re.fullmatch(r"(?:deck\s*#?|#)?(\d+)", deck_q_raw, flags=re.IGNORECASE)
        if m:
            deck_slot_q = int(m.group(1))

    out: List[MatchStatRecord] = []
    for rec in records:
        if npc_q:
            norm_r = cat.normalize_npc_name(rec.npc_name).lower()
            raw_r = rec.npc_name.strip().lower()
            if npc_q not in norm_r and npc_q not in raw_r:
                continue

        if map_q_raw:
            m_key, m_lbl = _resolve_record_map(rec, cat)
            if map_q_stage is not None:
                if m_key != map_q_stage.code_name:
                    continue
            else:
                q_low = map_q_raw.lower()
                if not any(
                    q_low in cand.lower()
                    for cand in (m_key, m_lbl, rec.map_code, rec.map_name_zh, rec.raw_map_name)
                    if cand
                ):
                    continue

        if deck_q_raw:
            if deck_slot_q is not None:
                if rec.deck_slot != deck_slot_q:
                    continue
            else:
                _, d_lbl = _resolve_record_deck(rec, slot_names)
                if deck_q_raw.lower() not in d_lbl.lower():
                    continue

        if level in (1, 2, 3) and rec.npc_level != level:
            continue

        if session_id.strip() and rec.session_id != session_id.strip():
            continue

        if since.strip() and rec.timestamp < since.strip():
            continue

        out.append(rec)
    return out


def format_overall_row(records: Sequence[MatchStatRecord]) -> WinRateRow:
    """Compute overall totals across records."""
    wins = sum(1 for r in records if r.outcome == "WIN")
    losses = sum(1 for r in records if r.outcome == "LOSE")
    draws = sum(1 for r in records if r.outcome == "DRAW")
    return WinRateRow(
        key="overall",
        label="总计 (All Matches)",
        total=len(records),
        wins=wins,
        losses=losses,
        draws=draws,
    )


def _sort_rows(rows: List[WinRateRow], sort_by: str) -> List[WinRateRow]:
    mode = sort_by.strip().lower()
    if mode == "winrate":
        rows.sort(key=lambda r: (-r.win_rate, -r.total, r.label))
    elif mode == "wins":
        rows.sort(key=lambda r: (-r.wins, -r.win_rate, -r.total, r.label))
    elif mode == "name":
        rows.sort(key=lambda r: (r.label,))
    else:  # "games" (default)
        rows.sort(key=lambda r: (-r.total, -r.win_rate, r.label))
    return rows


def aggregate_records(
    records: Sequence[MatchStatRecord],
    group_by: str,
    sort_by: str = "games",
    catalog: Optional[StageCatalog] = None,
) -> List[WinRateRow]:
    """Aggregate records along a grouping dimension ('npc', 'npc_level', 'map', 'deck', 'map_deck', 'npc_map_deck')."""
    dim = GROUP_ALIASES.get(group_by.strip().lower(), group_by.strip().lower())
    if dim not in ("npc", "npc_level", "map", "deck", "map_deck", "npc_map_deck"):
        raise ValueError(f"Unsupported group_by dimension: {group_by!r}")

    cat = catalog if catalog is not None else get_default_stage_catalog()
    slot_names = _latest_deck_slot_names(records)

    buckets: Dict[str, WinRateRow] = {}
    npc_levels_seen: Dict[str, set[int]] = {}

    for rec in records:
        npc_disp = cat.normalize_npc_name(rec.npc_name) or "未知NPC"
        map_key, map_lbl = _resolve_record_map(rec, cat)
        deck_key, deck_lbl = _resolve_record_deck(rec, slot_names)

        if dim == "npc":
            g_key = npc_disp
            g_lbl = npc_disp
            if rec.npc_level in (1, 2, 3):
                npc_levels_seen.setdefault(g_key, set()).add(rec.npc_level)
        elif dim == "npc_level":
            lv = rec.npc_level if rec.npc_level in (1, 2, 3) else 0
            g_key = f"{npc_disp}::Lv.{lv}"
            g_lbl = f"{npc_disp} (Lv.{lv})" if lv > 0 else npc_disp
            extra = f"Lv.{lv}" if lv > 0 else "-"
        elif dim == "map":
            g_key = map_key
            g_lbl = map_lbl
            extra = ""
        elif dim == "deck":
            g_key = deck_key
            g_lbl = deck_lbl
            extra = ""
        elif dim == "map_deck":
            g_key = f"{map_key}||{deck_key}"
            g_lbl = f"{map_lbl} | {deck_lbl}"
            extra = ""
        else:  # npc_map_deck
            lv = rec.npc_level if rec.npc_level in (1, 2, 3) else 0
            npc_lv_lbl = f"{npc_disp} (Lv.{lv})" if lv > 0 else npc_disp
            g_key = f"{npc_disp}::Lv.{lv}||{map_key}||{deck_key}"
            g_lbl = f"{npc_lv_lbl} | {map_lbl} | {deck_lbl}"
            extra = ""

        row = buckets.get(g_key)
        if row is None:
            row = WinRateRow(
                key=g_key,
                label=g_lbl,
                extra=(extra if dim != "npc" else "-"),
            )
            buckets[g_key] = row

        row.total += 1
        if rec.outcome == "WIN":
            row.wins += 1
        elif rec.outcome == "LOSE":
            row.losses += 1
        elif rec.outcome == "DRAW":
            row.draws += 1

    if dim == "npc":
        for g_key, row in buckets.items():
            lvs = sorted(npc_levels_seen.get(g_key, ()))
            row.extra = ("Lv." + ",".join(str(x) for x in lvs)) if lvs else "-"

    return _sort_rows(list(buckets.values()), sort_by=sort_by)


def format_console_table(
    title: str,
    rows: Sequence[WinRateRow],
    key_header: str,
    extra_header: str = "",
) -> str:
    """Format a CJK-display-width aligned ASCII/Unicode console table."""
    if not rows:
        return f"[{title}] (无对局数据)"

    has_extra = bool(extra_header)
    w_key = max(_display_width(key_header), *(_display_width(r.label) for r in rows))
    w_ext = (
        max(_display_width(extra_header), *(_display_width(r.extra or "-") for r in rows))
        if has_extra
        else 0
    )
    w_tot = max(_display_width("场次"), *(len(str(r.total)) for r in rows))
    w_win = max(_display_width("胜"), *(len(str(r.wins)) for r in rows))
    w_los = max(_display_width("负"), *(len(str(r.losses)) for r in rows))
    w_drw = max(_display_width("平"), *(len(str(r.draws)) for r in rows))
    w_wr = max(_display_width("胜率"), *(len(f"{r.win_rate:.1f}%") for r in rows))

    def _fmt_row(lbl: str, ext: str, tot: str, win: str, los: str, drw: str, wr: str) -> str:
        cols = [_pad_display(lbl, w_key, "left")]
        if has_extra:
            cols.append(_pad_display(ext, w_ext, "left"))
        cols.extend(
            [
                _pad_display(tot, w_tot, "right"),
                _pad_display(win, w_win, "right"),
                _pad_display(los, w_los, "right"),
                _pad_display(drw, w_drw, "right"),
                _pad_display(wr, w_wr, "right"),
            ]
        )
        return " | ".join(cols)

    header = _fmt_row(key_header, extra_header, "场次", "胜", "负", "平", "胜率")
    sep_parts = ["-" * w_key]
    if has_extra:
        sep_parts.append("-" * w_ext)
    sep_parts.extend(["-" * w_tot, "-" * w_win, "-" * w_los, "-" * w_drw, "-" * w_wr])
    sep = "-+-".join(sep_parts)

    lines = [f"=== {title} ===", header, sep]
    for r in rows:
        lines.append(
            _fmt_row(
                r.label,
                r.extra or "-",
                str(r.total),
                str(r.wins),
                str(r.losses),
                str(r.draws),
                f"{r.win_rate:.1f}%",
            )
        )
    return "\n".join(lines)


def format_console_report(
    records: Sequence[MatchStatRecord],
    *,
    by: str = "all",
    sort_by: str = "games",
    title: str = "",
    catalog: Optional[StageCatalog] = None,
) -> str:
    """Format a multi-section or single-dimension win-rate report for console output."""
    if not records:
        return "[STATS] 暂无符合条件的对局统计记录。"

    cat = catalog if catalog is not None else get_default_stage_catalog()
    overall = format_overall_row(records)
    hdr_prefix = f"{title} | " if title else ""
    summary_line = (
        f"[STATS] {hdr_prefix}总场次={overall.total} | "
        f"胜={overall.wins} 负={overall.losses} 平={overall.draws} | "
        f"胜率={overall.win_rate:.1f}%"
    )

    dim = GROUP_ALIASES.get(by.strip().lower(), by.strip().lower())
    sections: List[str] = [summary_line]

    dim_specs: Dict[str, Tuple[str, str, str]] = {
        "npc": ("按 NPC 胜率统计", "NPC", "难度"),
        "npc_level": ("按 NPC×难度 胜率统计", "NPC (难度)", "难度"),
        "map": ("按地图胜率统计", "地图", ""),
        "deck": ("按卡组胜率统计", "卡组", ""),
        "map_deck": ("按地图×卡组胜率统计", "地图 | 卡组", ""),
        "npc_map_deck": ("按 NPC×地图×卡组胜率统计", "NPC | 地图 | 卡组", ""),
    }

    if dim == "all":
        order = ("npc", "map", "deck", "map_deck")
    elif dim in dim_specs:
        order = (dim,)
    else:
        raise ValueError(f"Unsupported report grouping: {by!r}")

    for d in order:
        t_lbl, k_hdr, e_hdr = dim_specs[d]
        rows = aggregate_records(records, d, sort_by=sort_by, catalog=cat)
        sections.append(format_console_table(t_lbl, rows, k_hdr, extra_header=e_hdr))

    return "\n\n".join(sections)


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _render_md_table(
    rows: Sequence[WinRateRow], key_header: str, extra_header: str = ""
) -> List[str]:
    if not rows:
        return ["*暂无数据*"]
    has_extra = bool(extra_header)
    if has_extra:
        lines = [
            f"| {key_header} | {extra_header} | 场次 | 胜 | 负 | 平 | 胜率 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in rows:
            lines.append(
                f"| {_md_escape(r.label)} | {_md_escape(r.extra or '-')} | "
                f"{r.total} | {r.wins} | {r.losses} | {r.draws} | **{r.win_rate:.1f}%** |"
            )
    else:
        lines = [
            f"| {key_header} | 场次 | 胜 | 负 | 平 | 胜率 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in rows:
            lines.append(
                f"| {_md_escape(r.label)} | {r.total} | {r.wins} | {r.losses} | "
                f"{r.draws} | **{r.win_rate:.1f}%** |"
            )
    return lines


def _render_md_block(
    heading: str,
    records: Sequence[MatchStatRecord],
    catalog: StageCatalog,
) -> List[str]:
    ov = format_overall_row(records)
    lines: List[str] = [
        f"## {heading}",
        "",
        f"- **总场次**: `{ov.total}` ｜ **胜 / 负 / 平**: `{ov.wins} / {ov.losses} / {ov.draws}` ｜ **总胜率**: **`{ov.win_rate:.1f}%`**",
        "",
        "### 按 NPC 统计",
        "",
        *_render_md_table(aggregate_records(records, "npc", catalog=catalog), "NPC", "难度"),
        "",
        "### 按地图统计",
        "",
        *_render_md_table(aggregate_records(records, "map", catalog=catalog), "地图"),
        "",
        "### 按卡组统计",
        "",
        *_render_md_table(aggregate_records(records, "deck", catalog=catalog), "卡组"),
        "",
        "### 按地图 × 卡组统计",
        "",
        *_render_md_table(aggregate_records(records, "map_deck", catalog=catalog), "地图 | 卡组"),
        "",
    ]
    return lines


def render_markdown_report(
    session_records: Sequence[MatchStatRecord],
    all_records: Optional[Sequence[MatchStatRecord]] = None,
    *,
    session_id: str = "",
    generated_at: str = "",
    catalog: Optional[StageCatalog] = None,
) -> str:
    """Render a full Markdown win-rate report covering current session and optional cumulative history."""
    cat = catalog if catalog is not None else get_default_stage_catalog()
    gen_ts = generated_at or datetime.now().isoformat(timespec="seconds")
    sid_txt = f" (`{session_id}`)" if session_id else ""

    lines: List[str] = [
        f"# 占地斗士胜率统计报告{sid_txt}",
        "",
        f"> 生成时间: `{gen_ts}`",
        "",
    ]
    if session_records:
        lines.extend(_render_md_block("本次运行胜率统计", session_records, cat))
        slot_names = _latest_deck_slot_names(
            all_records if all_records is not None else session_records
        )
        lines.extend(
            [
                "### 本次逐场明细",
                "",
                "| # | 时间 | NPC | 难度 | 地图 | 卡组 | 结果 | 时长(s) |",
                "| :---: | :--- | :--- | :---: | :--- | :--- | :---: | :---: |",
            ]
        )
        for idx, rec in enumerate(session_records, start=1):
            npc_lbl = cat.normalize_npc_name(rec.npc_name) or "未知NPC"
            lv_lbl = f"Lv.{rec.npc_level}" if rec.npc_level in (1, 2, 3) else "-"
            _, map_lbl = _resolve_record_map(rec, cat)
            _, deck_lbl = _resolve_record_deck(rec, slot_names)
            lines.append(
                f"| {idx} | `{rec.timestamp}` | {_md_escape(npc_lbl)} | {lv_lbl} | "
                f"{_md_escape(map_lbl)} | {_md_escape(deck_lbl)} | **{rec.outcome}** | {rec.duration_sec:.1f} |"
            )
        lines.append("")
    else:
        lines.extend(["## 本次运行胜率统计", "", "*本次运行无完赛对局*", ""])

    if all_records is not None and (
        len(all_records) > len(session_records)
        or (not session_records and len(all_records) > 0)
    ):
        lines.extend(_render_md_block("历史累计胜率统计", all_records, cat))

    return "\n".join(lines).rstrip() + "\n"


def write_csv_summary(
    path: str | Path,
    records: Sequence[MatchStatRecord],
    *,
    catalog: Optional[StageCatalog] = None,
) -> Path:
    """Export aggregated win-rate rows across all dimensions to a UTF-8-SIG CSV file."""
    cat = catalog if catalog is not None else get_default_stage_catalog()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    ov = format_overall_row(records)
    rows_to_write: List[Tuple[str, WinRateRow]] = [("overall", ov)]
    for dim in ("npc", "npc_level", "map", "deck", "map_deck"):
        for r in aggregate_records(records, dim, catalog=cat):
            rows_to_write.append((dim, r))

    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["dimension", "group", "detail", "total", "wins", "losses", "draws", "win_rate_pct"]
        )
        for dim, r in rows_to_write:
            writer.writerow(
                [
                    dim,
                    r.label,
                    r.extra or "-",
                    r.total,
                    r.wins,
                    r.losses,
                    r.draws,
                    f"{r.win_rate:.2f}",
                ]
            )
    return p


class WinRateTracker:
    """Runtime per-match win-rate tracker integrated into vision_extractor.py."""

    def __init__(
        self,
        stats_dir: str | Path,
        *,
        history_path: Optional[str | Path] = None,
        deck_config: Optional[DeckMapConfig] = None,
        catalog: Optional[StageCatalog] = None,
        session_id: Optional[str] = None,
        default_deck_slot: int = 0,
    ) -> None:
        self.stats_dir = Path(stats_dir)
        self.history_path = (
            Path(history_path)
            if history_path is not None
            else (self.stats_dir / "match_history.jsonl")
        )
        self.deck_config = deck_config if deck_config is not None else DeckMapConfig()
        self.catalog = catalog if catalog is not None else get_default_stage_catalog()
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        self.default_deck_slot = int(default_deck_slot)

        self.session_records: List[MatchStatRecord] = []
        self.last_recorded_npc_name: str = ""
        self.last_recorded_map_code: str = ""

        # Pending lobby/deck context applied to the next battle
        self._pending_npc_name: str = ""
        self._pending_npc_level: int = 0
        self._pending_npc_is_inferred: bool = False
        self._pending_lobby_map_code: str = ""
        self._pending_deck_slot: int = 0
        self._pending_deck_name: str = ""

        # Active match snapshot
        self._in_match: bool = False
        self._saw_match_activity: bool = False
        self._result_recorded_this_match: bool = False
        self._saw_result_phase: bool = False
        self._min_turn_seen: int = 99
        self._turn12_streak: int = 0
        self._match_start_wall: float = 0.0

        self._cur_npc_name: str = ""
        self._cur_npc_level: int = 0
        self._cur_npc_is_inferred: bool = False
        self._cur_lobby_map_code: str = ""
        self._cur_deck_slot: int = 0
        self._cur_deck_name: str = ""
        self._cur_confirmed_map_code: str = ""
        self._cur_raw_map_name: str = ""
        self._cur_map_config: Optional[MapConfig] = None

    def _clear_active_match(self) -> None:
        """Reset active-match snapshot fields so out-of-battle transitions cannot trap stale NPCs."""
        self._in_match = False
        self._saw_result_phase = False
        self._min_turn_seen = 99
        self._turn12_streak = 0
        self._match_start_wall = 0.0
        self._cur_npc_name = ""
        self._cur_npc_level = 0
        self._cur_npc_is_inferred = False
        self._cur_lobby_map_code = ""
        self._cur_deck_slot = 0
        self._cur_deck_name = ""
        self._cur_confirmed_map_code = ""
        self._cur_raw_map_name = ""
        self._cur_map_config = None

    def current_stage_hint(self) -> str:
        """Return best currently known stage code before match teardown."""
        return (
            self._cur_confirmed_map_code
            or self._cur_lobby_map_code
            or self._pending_lobby_map_code
        )

    def on_npc_list(self, npc_name: str) -> None:
        """Update pending NPC from NPC_LIST; clear stale NPC/level/map and phantom match state."""
        self._clear_active_match()
        self._saw_match_activity = False
        self._pending_npc_is_inferred = False
        norm = self.catalog.normalize_npc_name(npc_name)
        if not norm:
            self._pending_npc_name = ""
            self._pending_npc_level = 0
            self._pending_lobby_map_code = ""
            return
        if norm != self._pending_npc_name:
            self._pending_npc_name = norm
            self._pending_npc_level = 0
            self._pending_lobby_map_code = ""

    def set_lobby_context(
        self,
        npc_name: str = "",
        npc_level: int = 0,
        map_code: str = "",
    ) -> None:
        """Update pending NPC name, difficulty level, and/or lobby-detected map code."""
        self._clear_active_match()
        if npc_name and npc_name.strip():
            norm_npc = self.catalog.normalize_npc_name(npc_name)
            if norm_npc:
                self._pending_npc_is_inferred = False
                if norm_npc != self._pending_npc_name:
                    self._pending_npc_name = norm_npc
                    if not (map_code and map_code.strip()):
                        self._pending_lobby_map_code = ""
                    if npc_level not in (1, 2, 3):
                        self._pending_npc_level = 0
        if npc_level in (1, 2, 3):
            self._pending_npc_level = int(npc_level)
        if map_code and map_code.strip():
            st = self.catalog.resolve_stage_name(map_code)
            self._pending_lobby_map_code = st.code_name if st is not None else map_code.strip()

    def set_deck_context(self, deck_slot: int = 0, deck_name: str = "") -> None:
        """Update pending deck slot/name observed or chosen on DECK_SELECT."""
        self._clear_active_match()
        self._saw_match_activity = True
        self._result_recorded_this_match = False
        if deck_slot > 0:
            self._pending_deck_slot = int(deck_slot)
            resolved_name = deck_name.strip() or self.deck_config.get_deck_name(int(deck_slot))
            self._pending_deck_name = resolved_name
        elif deck_name.strip():
            self._pending_deck_name = deck_name.strip()

    def _begin_match(self, map_config: MapConfig, now_wall: float) -> None:
        self._in_match = True
        self._saw_match_activity = True
        self._result_recorded_this_match = False
        self._saw_result_phase = False
        self._min_turn_seen = 99
        self._turn12_streak = 0
        self._match_start_wall = now_wall

        self._cur_npc_name = self._pending_npc_name
        self._cur_npc_level = self._pending_npc_level
        self._cur_npc_is_inferred = self._pending_npc_is_inferred
        self._cur_lobby_map_code = self._pending_lobby_map_code
        self._cur_deck_slot = self._pending_deck_slot
        self._cur_deck_name = self._pending_deck_name
        self._cur_confirmed_map_code = ""
        self._cur_raw_map_name = map_config.map_name
        self._cur_map_config = map_config

    def _should_rollover(self, phase: GamePhase, turn_left: int) -> bool:
        if not self._in_match:
            return False
        if phase == GamePhase.MULLIGAN and (
            self._min_turn_seen < 99 or self._saw_result_phase or self._result_recorded_this_match
        ):
            return True
        if phase == GamePhase.TURN_HAND and self._turn12_streak >= 3:
            if self._min_turn_seen <= 11 or self._saw_result_phase or self._result_recorded_this_match:
                return True
        return False

    def on_battle_frame(
        self,
        packet: TableturfStatePacket,
        map_config: MapConfig,
        *,
        map_confirmed: bool = False,
        now: Optional[float] = None,
    ) -> None:
        """Track match boundaries and confirmed battle map during active play."""
        t = time.monotonic() if now is None else float(now)
        phase = packet.game_phase
        turn_left = int(packet.turn_left)

        if phase == GamePhase.TURN_HAND and turn_left == 12:
            self._turn12_streak += 1
        else:
            self._turn12_streak = 0

        if not self._in_match:
            if phase in (GamePhase.MULLIGAN, GamePhase.TURN_HAND, GamePhase.TURN_BOARD):
                self._begin_match(map_config, t)
        elif self._should_rollover(phase, turn_left):
            self._begin_match(map_config, t)

        if phase == GamePhase.RESULT_SKIP:
            self._saw_result_phase = True

        if not self._in_match:
            return

        pending_turn12_rollover = (
            phase == GamePhase.TURN_HAND
            and turn_left == 12
            and (self._min_turn_seen <= 11 or self._saw_result_phase or self._result_recorded_this_match)
        )
        if phase in (GamePhase.TURN_HAND, GamePhase.TURN_BOARD) and not pending_turn12_rollover:
            if 1 <= turn_left <= 12 and turn_left < self._min_turn_seen:
                self._min_turn_seen = turn_left

        if not pending_turn12_rollover:
            self._cur_raw_map_name = map_config.map_name
            self._cur_map_config = map_config
            if map_confirmed:
                st = self.catalog.identify_map_config(map_config)
                self._cur_confirmed_map_code = (
                    st.code_name if st is not None else map_config.map_name
                )

    def _resolve_final_map(self) -> Tuple[str, str, str]:
        """Resolve (map_code, map_name_zh, raw_map_name) for the completed match."""
        raw_name = self._cur_raw_map_name
        # Priority 1: Confirmed in-battle map detection
        if self._cur_confirmed_map_code:
            st = self.catalog.resolve_stage_name(self._cur_confirmed_map_code)
            if st is not None:
                return st.code_name, st.name_zh, raw_name
            return self._cur_confirmed_map_code, "", raw_name

        # Priority 2: Lobby DECK_SELECT minimap detection
        if self._cur_lobby_map_code:
            st = self.catalog.resolve_stage_name(self._cur_lobby_map_code)
            if st is not None:
                return st.code_name, st.name_zh, raw_name
            return self._cur_lobby_map_code, "", raw_name

        # Priority 3: Official NPC -> stage lookup
        npc_for_lookup = self._cur_npc_name or self._pending_npc_name
        lv_for_lookup = self._cur_npc_level or self._pending_npc_level
        if npc_for_lookup:
            st = self.catalog.resolve_npc_stage(npc_for_lookup, lv_for_lookup)
            if st is not None:
                return st.code_name, st.name_zh, raw_name

        # Priority 4: Initial/static MapConfig fallback
        if self._cur_map_config is not None:
            st = self.catalog.identify_map_config(self._cur_map_config)
            if st is not None:
                return st.code_name, st.name_zh, raw_name
        if raw_name:
            st = self.catalog.resolve_stage_name(raw_name)
            if st is not None:
                return st.code_name, st.name_zh, raw_name
        return raw_name, "", raw_name

    def record_result(
        self,
        outcome: str,
        now: Optional[float] = None,
        *,
        result_npc_name: str = "",
    ) -> Optional[MatchStatRecord]:
        """Record a finished match result once (idempotent per match) and persist to JSONL."""
        norm = str(outcome).strip().upper()
        if norm not in VALID_OUTCOMES:
            return None
        if self._result_recorded_this_match or not self._saw_match_activity:
            return None

        t = time.monotonic() if now is None else float(now)
        dur = max(0.0, t - self._match_start_wall) if self._match_start_wall > 0.0 else 0.0

        # Ensure pending lobby context is preserved even if battle skipped straight from menu -> result
        npc_name = self.catalog.normalize_npc_name(self._cur_npc_name or self._pending_npc_name)
        npc_level = self._cur_npc_level or self._pending_npc_level
        npc_is_inferred = self._cur_npc_is_inferred if self._cur_npc_name else self._pending_npc_is_inferred
        if not self._cur_lobby_map_code and self._pending_lobby_map_code:
            self._cur_lobby_map_code = self._pending_lobby_map_code

        has_verified_map = bool(self._cur_confirmed_map_code or self._cur_lobby_map_code)
        map_code, map_name_zh, raw_map_name = self._resolve_final_map()
        if has_verified_map and map_code and npc_name:
            npc_st = self.catalog.resolve_npc_stage(npc_name, npc_level)
            if npc_st is not None and npc_st.code_name != map_code:
                if self.catalog.normalize_npc_name(self._pending_npc_name) == npc_name:
                    self._pending_npc_name = ""
                    self._pending_npc_is_inferred = False
                npc_name = ""
                npc_is_inferred = False

        res_npc = self.catalog.normalize_npc_name(result_npc_name)
        if res_npc and (not npc_name or npc_is_inferred):
            res_st = self.catalog.resolve_npc_stage(res_npc, npc_level)
            if has_verified_map and map_code:
                if res_st is None or res_st.code_name == map_code:
                    npc_name = res_npc
                    npc_is_inferred = True
            else:
                npc_name = res_npc
                npc_is_inferred = True
                if (
                    res_st is not None
                    and not self._cur_confirmed_map_code
                    and not self._cur_lobby_map_code
                ):
                    map_code = res_st.code_name
                    map_name_zh = res_st.name_zh

        if not npc_name and has_verified_map and map_code:
            unique_npc = self.catalog.unique_npc_for_stage(map_code)
            if unique_npc is not None:
                npc_name = unique_npc
                npc_is_inferred = True

        if npc_name and (not self._pending_npc_name or self._pending_npc_is_inferred):
            self._pending_npc_name = npc_name
            self._pending_npc_is_inferred = True

        deck_slot = self._cur_deck_slot or self._pending_deck_slot or self.default_deck_slot
        deck_name = self._cur_deck_name or self._pending_deck_name
        if deck_slot > 0 and not deck_name:
            deck_name = self.deck_config.get_deck_name(deck_slot)

        rec = MatchStatRecord(
            timestamp=datetime.now().isoformat(timespec="seconds"),
            session_id=self.session_id,
            outcome=norm,
            npc_name=npc_name,
            npc_level=int(npc_level),
            map_code=map_code,
            map_name_zh=map_name_zh,
            raw_map_name=raw_map_name,
            deck_slot=int(deck_slot),
            deck_name=deck_name,
            duration_sec=dur,
        )
        append_match_record(self.history_path, rec)
        self.session_records.append(rec)

        self.last_recorded_npc_name = npc_name
        self.last_recorded_map_code = map_code
        self._result_recorded_this_match = True
        self._saw_match_activity = False
        self._clear_active_match()
        return rec

    def format_session_console_report(self, by: str = "all") -> str:
        """Format the current run's recorded matches for terminal display."""
        return format_console_report(
            self.session_records,
            by=by,
            title=f"本次运行 ({self.session_id})",
            catalog=self.catalog,
        )

    def generate_exit_reports(self) -> Optional[Dict[str, Path]]:
        """Auto-generate Markdown and CSV win-rate tables on program exit when >=1 match completed."""
        if not self.session_records:
            return None

        self.stats_dir.mkdir(parents=True, exist_ok=True)
        all_records = load_match_history(self.history_path)
        if not all_records:
            all_records = list(self.session_records)

        md_text = render_markdown_report(
            self.session_records,
            all_records=all_records,
            session_id=self.session_id,
            catalog=self.catalog,
        )

        session_md = self.stats_dir / f"winrate_report_{self.session_id}.md"
        latest_md = self.stats_dir / "winrate_report_latest.md"
        latest_csv = self.stats_dir / "winrate_report_latest.csv"

        session_md.write_text(md_text, encoding="utf-8")
        latest_md.write_text(md_text, encoding="utf-8")
        write_csv_summary(latest_csv, all_records, catalog=self.catalog)

        return {
            "session_md": session_md,
            "latest_md": latest_md,
            "latest_csv": latest_csv,
            "history_jsonl": self.history_path,
        }
