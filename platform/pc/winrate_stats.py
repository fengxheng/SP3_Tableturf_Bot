"""Standalone CLI viewer & exporter for Tableturf match win-rate statistics.

Usage examples:
    uv run python platform/pc/winrate_stats.py
    uv run python platform/pc/winrate_stats.py --by npc
    uv run python platform/pc/winrate_stats.py --by map --sort winrate
    uv run python platform/pc/winrate_stats.py --by deck --map SmallSquare
    uv run python platform/pc/winrate_stats.py --npc 丹尼 --level 3 --export-md report.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

_PC_DIR = Path(__file__).resolve().parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from vision.stage_catalog import get_default_stage_catalog
from vision.winrate_stats import (
    filter_records,
    format_console_report,
    load_match_history,
    render_markdown_report,
    write_csv_summary,
)

DEFAULT_HISTORY_PATH: Path = (
    _PC_DIR.parent.parent / "debug_output" / "stats" / "match_history.jsonl"
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tableturf Win-Rate Statistics Viewer (by NPC, Map, and Deck)"
    )
    parser.add_argument(
        "--history",
        default=str(DEFAULT_HISTORY_PATH),
        help="Path to match_history.jsonl (default: debug_output/stats/match_history.jsonl)",
    )
    parser.add_argument(
        "--by",
        choices=["all", "npc", "npc-level", "map", "deck", "map-deck", "npc-map-deck"],
        default="all",
        help="Grouping dimension to display (default: all)",
    )
    parser.add_argument("--npc", default="", help="Filter by NPC name (substring/alias)")
    parser.add_argument("--map", default="", help="Filter by map code, Chinese name, or English name")
    parser.add_argument("--deck", default="", help="Filter by deck slot number (e.g. 2) or name")
    parser.add_argument("--level", type=int, choices=[0, 1, 2, 3], default=0, help="Filter by NPC level 1..3")
    parser.add_argument("--session", default="", help="Filter by exact session_id")
    parser.add_argument(
        "--latest-session",
        action="store_true",
        help="Only show records from the most recent session in match_history.jsonl",
    )
    parser.add_argument(
        "--since",
        default="",
        help="Filter records with timestamp >= SINCE (e.g. 2026-11-26)",
    )
    parser.add_argument(
        "--sort",
        choices=["games", "winrate", "wins", "name"],
        default="games",
        help="Sort order within each table (default: games)",
    )
    parser.add_argument("--export-md", default="", help="Optional path to export a Markdown win-rate report")
    parser.add_argument("--export-csv", default="", help="Optional path to export a CSV summary table")
    args = parser.parse_args(argv)

    history_path = Path(args.history)
    all_records = load_match_history(history_path)
    if not all_records:
        print(f"[STATS] 未找到对局历史记录: {history_path}")
        return 0

    session_filter = args.session.strip()
    if args.latest_session and not session_filter:
        session_filter = all_records[-1].session_id

    catalog = get_default_stage_catalog()
    filtered = filter_records(
        all_records,
        npc=args.npc,
        map_query=args.map,
        deck=args.deck,
        level=args.level,
        session_id=session_filter,
        since=args.since,
        catalog=catalog,
    )

    if not filtered:
        print(f"[STATS] 共加载 {len(all_records)} 场记录，但没有符合筛选条件的对局。")
        return 0

    print(
        format_console_report(
            filtered,
            by=args.by,
            sort_by=args.sort,
            title=(f"筛选结果 ({len(filtered)}/{len(all_records)} 场)" if len(filtered) != len(all_records) else f"全部历史 ({len(filtered)} 场)"),
            catalog=catalog,
        )
    )

    if args.export_md:
        md_path = Path(args.export_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(
            render_markdown_report(
                filtered,
                all_records=(all_records if len(filtered) < len(all_records) else None),
                session_id=session_filter,
                catalog=catalog,
            ),
            encoding="utf-8",
        )
        print(f"\n[STATS] 已导出 Markdown 胜率报告 -> {md_path}")

    if args.export_csv:
        csv_out = write_csv_summary(args.export_csv, filtered, catalog=catalog)
        print(f"[STATS] 已导出 CSV 胜率汇总 -> {csv_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
