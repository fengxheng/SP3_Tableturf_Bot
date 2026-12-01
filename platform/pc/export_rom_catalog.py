"""Auto-generate core/card_catalog_rom.h from tableturf_official_db.json.

Single Source of Truth exporter for the 266 official cards and 30 official Lv.3 NPCs.
Validates card count, sequential IDs, special-cell invariants (0 or 1 special per card),
canonical signature uniqueness (266/266), and NPC 15-card deck validity, then writes a
strict-C99 read-only ROM header with a deterministic CRC32 checksum.

Usage:
    uv run python platform/pc/export_rom_catalog.py
    uv run python platform/pc/export_rom_catalog.py --check
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_PC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PC_DIR.parent.parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from tableturf_db import card_to_hand_info  # noqa: E402
from vision.deck_tracker import card_signature  # noqa: E402

DEFAULT_DB_PATH: Path = _PC_DIR / "configs" / "tableturf_official_db.json"
DEFAULT_OUT_PATH: Path = _REPO_ROOT / "core" / "card_catalog_rom.h"

ROM_CARD_COUNT = 266
ROM_NPC_COUNT = 30
ROM_NO_SP_POS = 0xFF

AI_TYPE_TO_STYLE: Dict[str, int] = {
    "Balance": 0,
    "Aggressive": 1,
    "AccumulateSpecial": 2,
}


@dataclass(frozen=True)
class RomCardEntry:
    """Validated bit-packed representation of one TT_RomCard_t row."""

    norm_mask: int
    sp_pos: int
    sp_cost: int
    cell_count: int
    reach: int
    card_number: int
    name_en: str = ""


@dataclass(frozen=True)
class RomNpcEntry:
    """Validated representation of one TT_RomNpc_t row."""

    card_indices: Tuple[int, ...]
    npc_order: int
    lv3_ai_style: int
    code_name: str = ""
    lv3_map: str = ""


def _encode_card_pattern(card: Dict[str, Any]) -> RomCardEntry:
    num = int(card["number"])
    sp_cost = int(card["sp_cost"])
    cell_count = int(card["cell_count"])
    reach = int(card["reach"])
    pattern = card["pattern"]

    if not (0 <= sp_cost <= 6):
        raise ValueError(f"Card #{num} invalid sp_cost={sp_cost}")
    if not (1 <= cell_count <= 18):
        raise ValueError(f"Card #{num} invalid cell_count={cell_count}")
    if len(pattern) > 8:
        raise ValueError(f"Card #{num} height {len(pattern)} exceeds 8")

    norm_mask = 0
    sp_positions: List[int] = []
    for r, row in enumerate(pattern):
        if len(row) > 8:
            raise ValueError(f"Card #{num} width {len(row)} exceeds 8")
        for c, ch in enumerate(row):
            pos = r * 8 + c
            if ch == "#":
                norm_mask |= 1 << pos
            elif ch == "S":
                sp_positions.append(pos)
            elif ch != ".":
                raise ValueError(f"Card #{num} unexpected pattern char {ch!r}")

    if len(sp_positions) > 1:
        raise ValueError(f"Card #{num} has {len(sp_positions)} special tiles (expected 0 or 1)")

    sp_pos = sp_positions[0] if sp_positions else ROM_NO_SP_POS
    if sp_pos != ROM_NO_SP_POS and ((norm_mask >> sp_pos) & 1):
        raise AssertionError(f"Card #{num} special bit collided with norm_mask")

    decoded_cells = bin(norm_mask).count("1") + (1 if sp_pos != ROM_NO_SP_POS else 0)
    if decoded_cells != cell_count:
        raise ValueError(
            f"Card #{num} decoded cell count {decoded_cells} != cell_count {cell_count}"
        )

    return RomCardEntry(
        norm_mask=norm_mask,
        sp_pos=sp_pos,
        sp_cost=sp_cost,
        cell_count=cell_count,
        reach=reach,
        card_number=num,
        name_en=str(card.get("name_en", "")),
    )


def extract_validated_rom_tables(
    db: Dict[str, Any],
) -> Tuple[List[RomCardEntry], List[RomNpcEntry]]:
    """Extract and strictly validate the 266-card and 30-NPC ROM tables."""
    raw_cards = list(db.get("cards", []))
    if len(raw_cards) != ROM_CARD_COUNT:
        raise ValueError(f"Expected {ROM_CARD_COUNT} cards, got {len(raw_cards)}")

    raw_cards_sorted = sorted(raw_cards, key=lambda c: int(c["number"]))
    if [int(c["number"]) for c in raw_cards_sorted] != list(range(1, ROM_CARD_COUNT + 1)):
        raise ValueError("Card numbers must be strictly sequential 1..266")

    cards: List[RomCardEntry] = []
    seen_sigs: set[Any] = set()
    no_sp_cnt = 0
    one_sp_cnt = 0

    for c in raw_cards_sorted:
        entry = _encode_card_pattern(c)
        if entry.sp_pos == ROM_NO_SP_POS:
            no_sp_cnt += 1
        else:
            one_sp_cnt += 1

        sig = card_signature(card_to_hand_info(c))
        if sig is None:
            raise ValueError(f"Card #{entry.card_number} produced empty canonical signature")
        if sig in seen_sigs:
            raise ValueError(f"Canonical signature collision at card #{entry.card_number}")
        seen_sigs.add(sig)
        cards.append(entry)

    if len(seen_sigs) != ROM_CARD_COUNT:
        raise ValueError(f"Expected {ROM_CARD_COUNT} unique signatures, got {len(seen_sigs)}")
    if no_sp_cnt + one_sp_cnt != ROM_CARD_COUNT:
        raise AssertionError("Special count partition mismatch")

    raw_npcs = list(db.get("npcs", []))
    if len(raw_npcs) != ROM_NPC_COUNT:
        raise ValueError(f"Expected {ROM_NPC_COUNT} NPCs, got {len(raw_npcs)}")

    raw_npcs_sorted = sorted(raw_npcs, key=lambda n: int(n["order"]))
    if [int(n["order"]) for n in raw_npcs] != [int(n["order"]) for n in raw_npcs_sorted]:
        raise ValueError("NPCs in official DB must be sorted by order")

    preset_decks = db.get("preset_decks", {})
    npcs: List[RomNpcEntry] = []
    for n in raw_npcs_sorted:
        order = int(n["order"])
        if not (0 <= order <= 255):
            raise ValueError(f"NPC {n.get('code_name')} order {order} out of uint8 range")
        ai_type = str(n.get("lv3_ai_type", ""))
        if ai_type not in AI_TYPE_TO_STYLE:
            raise ValueError(f"NPC {n.get('code_name')} unknown lv3_ai_type={ai_type!r}")
        deck_id = str(n.get("lv3_deck", ""))
        if deck_id not in preset_decks:
            raise ValueError(f"NPC {n.get('code_name')} missing lv3_deck={deck_id!r}")
        card_nums = [int(x) for x in preset_decks[deck_id]]
        if len(card_nums) != 15 or len(set(card_nums)) != 15:
            raise ValueError(f"NPC {n.get('code_name')} deck {deck_id!r} must have 15 unique cards")
        if not all(1 <= num <= ROM_CARD_COUNT for num in card_nums):
            raise ValueError(f"NPC {n.get('code_name')} deck {deck_id!r} has out-of-range card ID")

        npcs.append(
            RomNpcEntry(
                card_indices=tuple(num - 1 for num in card_nums),
                npc_order=order,
                lv3_ai_style=AI_TYPE_TO_STYLE[ai_type],
                code_name=str(n.get("code_name", "")),
                lv3_map=str(n.get("lv3_map", "")),
            )
        )

    return cards, npcs


def compute_rom_catalog_crc32_from_tables(
    cards: Sequence[RomCardEntry],
    npcs: Sequence[RomNpcEntry],
) -> int:
    """Compute canonical little-endian CRC32 over the validated ROM card and NPC tables."""
    buf = bytearray()
    for c in cards:
        buf.extend(
            struct.pack(
                "<Q4BH",
                c.norm_mask,
                c.sp_pos,
                c.sp_cost,
                c.cell_count,
                c.reach,
                c.card_number,
            )
        )
    for n in npcs:
        buf.extend(struct.pack("<15H2B", *n.card_indices, n.npc_order, n.lv3_ai_style))
    return zlib.crc32(buf) & 0xFFFFFFFF


def compute_rom_catalog_crc32(db: Dict[str, Any]) -> int:
    """Validate an official DB dict and return its canonical ROM catalog CRC32."""
    cards, npcs = extract_validated_rom_tables(db)
    return compute_rom_catalog_crc32_from_tables(cards, npcs)


def render_rom_catalog_header(db_path: str | Path = DEFAULT_DB_PATH) -> str:
    """Render the deterministic C99 header string for core/card_catalog_rom.h."""
    db = json.loads(Path(db_path).read_text(encoding="utf-8"))
    cards, npcs = extract_validated_rom_tables(db)
    crc = compute_rom_catalog_crc32_from_tables(cards, npcs)

    lines: List[str] = [
        "/* Auto-generated by platform/pc/export_rom_catalog.py — DO NOT EDIT MANUALLY */",
        "#ifndef TABLETURF_CARD_CATALOG_ROM_H",
        "#define TABLETURF_CARD_CATALOG_ROM_H",
        "",
        '#include "tableturf_types.h"',
        "",
        f"#define TT_ROM_CATALOG_CRC32 0x{crc:08X}u",
        "",
        "#ifdef TT_DEFINE_ROM_CATALOG",
        "",
        "static const TT_RomCard_t g_tt_rom_cards[TT_ROM_CARD_COUNT] = {",
    ]

    for idx, c in enumerate(cards):
        comma = "," if idx + 1 < len(cards) else ""
        sp_pos_lit = "TT_ROM_NO_SP_POS" if c.sp_pos == ROM_NO_SP_POS else f"{c.sp_pos}u"
        lines.append(
            f"    {{ UINT64_C(0x{c.norm_mask:016X}), {sp_pos_lit}, "
            f"{c.sp_cost}u, {c.cell_count}u, {c.reach}u, {c.card_number}u }}{comma}"
        )

    lines.extend([
        "};",
        "",
        "static const TT_RomNpc_t g_tt_rom_npcs[TT_ROM_NPC_COUNT] = {",
    ])

    for idx, n in enumerate(npcs):
        comma = "," if idx + 1 < len(npcs) else ""
        idx_str = ", ".join(f"{ci}u" for ci in n.card_indices)
        lines.append(
            f"    {{ {{ {idx_str} }}, {n.npc_order}u, {n.lv3_ai_style}u }}{comma} "
            f"/* [{idx}] {n.code_name} ({n.lv3_map}) */"
        )

    lines.extend([
        "};",
        "",
        "#endif /* TT_DEFINE_ROM_CATALOG */",
        "",
        "#endif /* TABLETURF_CARD_CATALOG_ROM_H */",
        "",
    ])
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify core/card_catalog_rom.h from tableturf_official_db.json"
    )
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to tableturf_official_db.json")
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="Output C99 header path")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that --out matches generated header without modifying files",
    )
    args = parser.parse_args(argv)

    rendered = render_rom_catalog_header(args.db)
    out_path = Path(args.out)

    if args.check:
        if not out_path.is_file():
            print(f"Missing ROM catalog header: {out_path}", file=sys.stderr)
            return 1
        existing = out_path.read_text(encoding="utf-8")
        if existing != rendered:
            print(
                f"ROM catalog drift detected in {out_path}; run export_rom_catalog.py to regenerate.",
                file=sys.stderr,
            )
            return 1
        print(f"[OK] {out_path} matches {args.db}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(rendered.encode("utf-8"))
    db = json.loads(Path(args.db).read_text(encoding="utf-8"))
    crc = compute_rom_catalog_crc32(db)
    print(
        f"Exported {ROM_CARD_COUNT} cards + {ROM_NPC_COUNT} NPCs "
        f"(CRC32=0x{crc:08X}) -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
