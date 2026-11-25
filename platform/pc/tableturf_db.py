"""Official Splatoon 3 Tableturf Battle Database Loader, Sync Tool & Converter.

Fetches and caches canonical game data from:
  - Leanny/splat3 (v1200 MiniGameCardInfo, MiniGameGameNpcData, MiniGamePresetDeck, CNzh/EUen i18n)
  - AndrioCelos/TableturfBattleApp (exact 15-stage grids, pre-painted turf & wall layouts)

Saves a compact self-contained offline JSON at:
  `platform/pc/configs/tableturf_official_db.json`

Usage:
    uv run python platform/pc/tableturf_db.py --sync
    uv run python platform/pc/tableturf_db.py --summary
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_PC_DIR = Path(__file__).resolve().parent
_DEFAULT_DB_PATH = _PC_DIR / "configs" / "tableturf_official_db.json"
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import BOARD_MAX_SIZE, CARD_GRID_SIZE, BoardCell, CardCell, HandCardInfo
import tuner_sim as ts

LEANN_VERSION = "1200"
LEANN_RAW = f"https://raw.githubusercontent.com/Leanny/splat3/main/data/mush/{LEANN_VERSION}"
LEANN_LANG = "https://raw.githubusercontent.com/Leanny/splat3/main/data/language"
STAGEDB_CS_URL = (
    "https://raw.githubusercontent.com/AndrioCelos/TableturfBattleApp/"
    "main/TableturfBattleServer/StageDatabase.cs"
)

RARITY_CRAFT_BITS: Dict[str, int] = {
    "Common": 5,
    "Rare": 10,
    "Fresh": 25,
}

# Mapping from StageDatabase.cs English stage names -> Leanny internal map codes
STAGE_EN_TO_CODE: Dict[str, str] = {
    "Main Street": "Rectangle",
    "Thunder Point": "Zigzag",
    "X Marks the Garden": "Cross",
    "Square Squared": "Square",
    "Lakefront Property": "CenterHole",
    "Double Gemini": "WDiamond",
    "River Drift": "SShape",
    "Box Seats": "SmallSquare",
    "Girder for Battle": "IShape",
    "Mask Mansion": "Face",
    "Sticky Thicket": "ManyHole",
    "Cracker Snap": "Stairs",
    "Two-Lane Splattop": "Divide",
    "Pedal to the Metal": "ManySp",
    "Over the Line": "Painted",
}

STAGE_CODE_TO_EN: Dict[str, str] = {v: k for k, v in STAGE_EN_TO_CODE.items()}


def _fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "tableturf-deck-optimizer/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def _fetch_json(url: str) -> Any:
    return json.loads(_fetch_text(url))


def _strip_gyml(path: str, prefix: str, suffix: str) -> str:
    s = path.replace("Work/Gyml/", "")
    if prefix and s.startswith(prefix):
        s = s[len(prefix) :]
    if suffix and s.endswith(suffix):
        s = s[: -len(suffix)]
    return s


def _lookup_npc_i18n(raw_row_id: str, name_field: str, lang_dict: Dict[str, Any]) -> str:
    gl = lang_dict.get("CommonMsg/Glossary", {})
    cn = lang_dict.get("CommonMsg/MiniGame/MiniGameCardName", {})
    rid = _strip_gyml(raw_row_id, "MiniGame_", ".spl__MiniGameGameNpcData.gyml")
    rid = rid.replace("MiniGame_", "")
    candidates = [
        name_field,
        rid,
        rid.replace("_", ""),
        name_field.replace("_", ""),
        name_field.replace("MiniGame", ""),
        rid.replace("Kurage", "Jellyfish"),
    ]
    for key in candidates:
        if key in gl:
            return str(gl[key])
        if key in cn:
            return str(cn[key])
    # Side Order / Alterna suffix fallback (e.g. GearShopClothes_Sdodr -> prefix)
    if "_" in rid:
        base, tag = rid.split("_", 1)
        base_txt = gl.get(base) or cn.get(base)
        if base_txt:
            suffix = {"Fsodr": " (秩序)", "Sdodr": " (订单)"}.get(tag, f" ({tag})")
            return f"{base_txt}{suffix}"
    return rid


def _parse_cards(
    raw_cards: List[Dict[str, Any]],
    cn_lang: Dict[str, Any],
    en_lang: Dict[str, Any],
) -> List[Dict[str, Any]]:
    cn_names = cn_lang.get("CommonMsg/MiniGame/MiniGameCardName", {})
    en_names = en_lang.get("CommonMsg/MiniGame/MiniGameCardName", {})
    cards: List[Dict[str, Any]] = []

    for c in sorted(raw_cards, key=lambda x: int(x["Number"])):
        sq = c["Square"]
        if len(sq) != 64:
            raise ValueError(f"Card #{c['Number']} has invalid Square length {len(sq)}")

        # Exact Leanny Utility.js orientation: row r (0..7 top->bot) reads index (7 - r)*8 + col
        grid8 = [[0] * 8 for _ in range(8)]
        pts: List[Tuple[int, int, bool]] = []
        for r in range(8):
            for col in range(8):
                tok = sq[(7 - r) * 8 + col]
                if tok == "Fill":
                    grid8[r][col] = 1
                    pts.append((r, col, False))
                elif tok == "Special":
                    grid8[r][col] = 2
                    pts.append((r, col, True))
                elif tok != "Empty":
                    raise ValueError(f"Unknown card token {tok!r} in card #{c['Number']}")

        if not pts:
            raise ValueError(f"Card #{c['Number']} has 0 filled cells")

        r0 = min(p[0] for p in pts)
        r1 = max(p[0] for p in pts)
        c0 = min(p[1] for p in pts)
        c1 = max(p[1] for p in pts)
        bh = r1 - r0 + 1
        bw = c1 - c0 + 1
        trimmed_rows: List[str] = []
        for rr in range(r0, r1 + 1):
            row_ch = []
            for cc in range(c0, c1 + 1):
                v = grid8[rr][cc]
                row_ch.append("S" if v == 2 else ("#" if v == 1 else "."))
            trimmed_rows.append("".join(row_ch))

        sp_pts = [(p[0], p[1]) for p in pts if p[2]]
        sp_ease = 0
        if sp_pts:
            sr, sc = sp_pts[0]
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = sr + dr, sc + dc
                    if 0 <= nr < 8 and 0 <= nc < 8 and grid8[nr][nc] != 0:
                        sp_ease += 1

        cell_cnt = len(pts)
        sp_cost = int(c["SpecialCost"])
        key = c["Name"]
        rarity = str(c["Rarity"])
        row_id = str(c["__RowId"])
        cards.append(
            {
                "number": int(c["Number"]),
                "row_id": row_id,
                "key": key,
                "name_zh": str(cn_names.get(key, key)),
                "name_en": str(en_names.get(key, key)),
                "rarity": rarity,
                "craft_bits": int(RARITY_CRAFT_BITS.get(rarity, 5)),
                "season": int(c["Season"]),
                "sp_cost": sp_cost,
                "cell_count": cell_cnt,
                "has_special": len(sp_pts) > 0,
                "bbox_h": bh,
                "bbox_w": bw,
                "reach": max(bh, bw),
                "compactness": round(cell_cnt / float(bh * bw), 4),
                "sp_eff": round(cell_cnt / float(max(1, sp_cost)), 4),
                "sp_surround_ease": sp_ease,
                "pattern": trimmed_rows,
            }
        )
    return cards


def _parse_stages(
    cs_text: str,
    cn_lang: Dict[str, Any],
    en_lang: Dict[str, Any],
) -> List[Dict[str, Any]]:
    cn_maps = cn_lang.get("CommonMsg/MiniGame/MiniGameMapName", {})
    en_maps = en_lang.get("CommonMsg/MiniGame/MiniGameMapName", {})

    # Locate each `new("StageName", ...)` constructor block safely
    matches = list(re.finditer(r'new\("([^"]+)",\s*', cs_text))
    stages: List[Dict[str, Any]] = []
    for idx, m in enumerate(matches):
        en_name = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else cs_text.find("];", start)
        block = cs_text[start:end]

        rect_m = re.match(r"new Space\[(\d+),\s*(\d+)\]\s*,\s*(.*)", block, re.S)
        if rect_m:
            rows = int(rect_m.group(1))
            cols = int(rect_m.group(2))
            grid = [["E"] * cols for _ in range(rows)]
            rest = rect_m.group(3)
        else:
            arr_m = re.match(r"new Space\[,\s*\]\s*\{(.*?)\}\s*,\s*\[(.*)\]", block, re.S)
            if not arr_m:
                raise ValueError(f"Failed to parse grid for stage {en_name!r}")
            grid_body, rest = arr_m.group(1), "[" + arr_m.group(2)
            row_strs = re.findall(r"\{([^{}]+)\}", grid_body)
            grid = [[t.strip() for t in rs.split(",") if t.strip()] for rs in row_strs]
            rows = len(grid)
            cols = len(grid[0])

        # Parse 2-player start spaces `[[new(r, c), new(r, c)...]`
        first_sub_m = re.search(r"\[((?:\s*new\([^)]+\)\s*,?\s*)+)\]", rest)
        pts = (
            [(int(a), int(b)) for a, b in re.findall(r"new\((?:x:\s*)?(\d+),\s*(?:y:\s*)?(\d+)\)", first_sub_m.group(1))]
            if first_sub_m
            else []
        )
        has_pre_sp = any(cell in ("A", "B") for row in grid for cell in row)
        if not has_pre_sp and len(pts) >= 2:
            p1r, p1c = pts[0]
            p2r, p2c = pts[1]
            grid[p1r][p1c] = "A"
            grid[p2r][p2c] = "B"

        # Rotate horizontal landscape layouts 90 deg CW to match Switch portrait orientation (rows >= cols)
        if cols > rows:
            rot_grid = [[grid[rows - 1 - r][c] for r in range(rows)] for c in range(cols)]
            grid = rot_grid
            rows, cols = cols, rows

        # Ensure P1 ('A'/'a') sits in the lower/dominant half (flip 180 if inverted)
        a_rows = [r for r in range(rows) for c in range(cols) if grid[r][c] in ("a", "A")]
        b_rows = [r for r in range(rows) for c in range(cols) if grid[r][c] in ("b", "B")]
        if a_rows and b_rows and (sum(a_rows) / len(a_rows)) < (sum(b_rows) / len(b_rows)):
            swap = {"a": "b", "b": "a", "A": "B", "B": "A"}
            grid = [
                [swap.get(grid[rows - 1 - r][cols - 1 - c], grid[rows - 1 - r][cols - 1 - c]) for c in range(cols)]
                for r in range(rows)
            ]

        # Center inside canonical 27x27 BoardCell grid and assert 180-deg rotational symmetry
        r_off = (BOARD_MAX_SIZE - rows) // 2
        c_off = (BOARD_MAX_SIZE - cols) // 2
        if rows > BOARD_MAX_SIZE or cols > BOARD_MAX_SIZE or r_off < 0 or c_off < 0:
            raise ValueError(f"Stage {en_name} ({rows}x{cols}) exceeds {BOARD_MAX_SIZE}x{BOARD_MAX_SIZE}")

        board = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8)
        tok_map = {
            "o": int(BoardCell.WALL),
            "W": int(BoardCell.WALL),
            "E": int(BoardCell.EMPTY),
            "a": int(BoardCell.MY_NORMAL),
            "b": int(BoardCell.ENEMY_NORMAL),
            "A": int(BoardCell.MY_SPECIAL),
            "B": int(BoardCell.ENEMY_SPECIAL),
        }
        for r in range(rows):
            for c in range(cols):
                tok = grid[r][c]
                if tok not in tok_map:
                    raise ValueError(f"Unknown map token {tok!r} in {en_name}")
                board[r_off + r, c_off + c] = tok_map[tok]

        playable_coords = np.argwhere(board != int(BoardCell.WALL))
        r_min, c_min = int(playable_coords[:, 0].min()), int(playable_coords[:, 1].min())
        r_max, c_max = int(playable_coords[:, 0].max()), int(playable_coords[:, 1].max())
        r_sum = r_min + r_max
        c_sum = c_min + c_max

        # Strict 180-degree rotational symmetry assertion
        opp = {
            int(BoardCell.WALL): int(BoardCell.WALL),
            int(BoardCell.EMPTY): int(BoardCell.EMPTY),
            int(BoardCell.MY_NORMAL): int(BoardCell.ENEMY_NORMAL),
            int(BoardCell.ENEMY_NORMAL): int(BoardCell.MY_NORMAL),
            int(BoardCell.MY_SPECIAL): int(BoardCell.ENEMY_SPECIAL),
            int(BoardCell.ENEMY_SPECIAL): int(BoardCell.MY_SPECIAL),
        }
        for r, c in playable_coords:
            mr, mc = r_sum - int(r), c_sum - int(c)
            if not (0 <= mr < BOARD_MAX_SIZE and 0 <= mc < BOARD_MAX_SIZE):
                raise AssertionError(f"Symmetry OOB on {en_name}: ({r},{c}) -> ({mr},{mc})")
            if int(board[mr, mc]) != opp[int(board[r, c])]:
                raise AssertionError(
                    f"Symmetry mismatch on {en_name} at ({r},{c})={board[r,c]} vs ({mr},{mc})={board[mr,mc]}"
                )

        # Compact string rows of local (rows x cols) using canonical characters (o=wall/oob, .=empty, a/b/A/B)
        ch_rev = {
            int(BoardCell.WALL): "#",
            int(BoardCell.EMPTY): ".",
            int(BoardCell.MY_NORMAL): "a",
            int(BoardCell.ENEMY_NORMAL): "b",
            int(BoardCell.MY_SPECIAL): "A",
            int(BoardCell.ENEMY_SPECIAL): "B",
        }
        str_rows = [
            "".join(ch_rev[int(board[r_off + r, c_off + c])] for c in range(cols))
            for r in range(rows)
        ]

        code = STAGE_EN_TO_CODE.get(en_name, en_name)
        stages.append(
            {
                "code_name": code,
                "name_en": str(en_maps.get(code, en_name)),
                "name_zh": str(cn_maps.get(code, code)),
                "rows": rows,
                "cols": cols,
                "r_off": r_off,
                "c_off": c_off,
                "r_sum": r_sum,
                "c_sum": c_sum,
                "playable_cells": int(len(playable_coords)),
                "has_holes_or_walls": bool(any(ch == "#" for row in str_rows for ch in row)),
                "has_prepainted": bool(any(ch in ("a", "b") for row in str_rows for ch in row)),
                "multi_spawn": bool(sum(ch == "A" for row in str_rows for ch in row) > 1),
                "layout": str_rows,
            }
        )

    if len(stages) != 15:
        raise ValueError(f"Expected 15 official stages, parsed {len(stages)}")
    return stages


def sync_official_db(out_path: Path = _DEFAULT_DB_PATH) -> Dict[str, Any]:
    raw_cards = _fetch_json(f"{LEANN_RAW}/MiniGameCardInfo.json")
    raw_npcs = _fetch_json(f"{LEANN_RAW}/MiniGameGameNpcData.json")
    raw_decks = _fetch_json(f"{LEANN_RAW}/MiniGamePresetDeck.json")
    cn_lang = _fetch_json(f"{LEANN_LANG}/CNzh.json")
    en_lang = _fetch_json(f"{LEANN_LANG}/EUen.json")
    cs_text = _fetch_text(STAGEDB_CS_URL)

    cards = _parse_cards(raw_cards, cn_lang, en_lang)
    card_by_gyml = {f"Work/Gyml/{c['row_id']}.spl__MiniGameCardInfo.gyml": c["number"] for c in cards}

    preset_decks: Dict[str, List[int]] = {}
    for d in raw_decks:
        rid = str(d["__RowId"])
        card_nums = [int(card_by_gyml[ref]) for ref in d["Card"]]
        if len(card_nums) != 15 or len(set(card_nums)) != 15:
            raise ValueError(f"Invalid preset deck {rid}: {card_nums}")
        preset_decks[rid] = card_nums

    stages = _parse_stages(cs_text, cn_lang, en_lang)
    stage_codes = {s["code_name"] for s in stages}

    npcs: List[Dict[str, Any]] = []
    for n in sorted(raw_npcs, key=lambda x: int(x["Order"])):
        lv3_map = str(n["Map"][2])
        if lv3_map not in stage_codes:
            raise ValueError(f"NPC {n['Name']} references unknown map {lv3_map!r}")
        deck_ids = [
            _strip_gyml(ref, "", ".spl__MiniGamePresetDeck.gyml") for ref in n["Deck"]
        ]
        for did in deck_ids:
            if did not in preset_decks:
                raise ValueError(f"NPC {n['Name']} deck {did!r} missing from MiniGamePresetDeck")
        npcs.append(
            {
                "order": int(n["Order"]),
                "code_name": str(n["Name"]),
                "name_zh": _lookup_npc_i18n(str(n["__RowId"]), str(n["Name"]), cn_lang),
                "name_en": _lookup_npc_i18n(str(n["__RowId"]), str(n["Name"]), en_lang),
                "maps": [str(m) for m in n["Map"]],
                "ai_types": [str(a) for a in n["AIType"]],
                "decks": deck_ids,
                "lv3_map": lv3_map,
                "lv3_ai_type": str(n["AIType"][2]),
                "lv3_deck": deck_ids[2],
            }
        )

    db: Dict[str, Any] = {
        "version": LEANN_VERSION,
        "card_count": len(cards),
        "stage_count": len(stages),
        "npc_count": len(npcs),
        "preset_deck_count": len(preset_decks),
        "starter_deck_id": "MiniGame_Starter",
        "cards": cards,
        "stages": stages,
        "npcs": npcs,
        "preset_decks": preset_decks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(db, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return db


def load_official_db(path: Path = _DEFAULT_DB_PATH) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def card_to_hand_info(card: Dict[str, Any]) -> HandCardInfo:
    grid = np.zeros((CARD_GRID_SIZE, CARD_GRID_SIZE), dtype=np.uint8)
    for r, row in enumerate(card["pattern"]):
        for c, ch in enumerate(row):
            if ch == "#":
                grid[r, c] = int(CardCell.NORMAL)
            elif ch == "S":
                grid[r, c] = int(CardCell.SPECIAL)
    return HandCardInfo(
        valid=True,
        sp_cost=int(card["sp_cost"]),
        cell_count=int(card["cell_count"]),
        grid=grid,
    )


def deck_ids_to_hand_list(db: Dict[str, Any], card_numbers: Sequence[int]) -> List[HandCardInfo]:
    by_num = {int(c["number"]): c for c in db["cards"]}
    return [card_to_hand_info(by_num[int(num)]) for num in card_numbers]


def stage_to_map_spec(stage: Dict[str, Any]) -> ts.MapSpec:
    board = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8)
    r_off = int(stage["r_off"])
    c_off = int(stage["c_off"])
    tok_map = {
        "#": int(BoardCell.WALL),
        ".": int(BoardCell.EMPTY),
        "a": int(BoardCell.MY_NORMAL),
        "b": int(BoardCell.ENEMY_NORMAL),
        "A": int(BoardCell.MY_SPECIAL),
        "B": int(BoardCell.ENEMY_SPECIAL),
    }
    sp_a: List[Tuple[int, int]] = []
    sp_b: List[Tuple[int, int]] = []
    for r, row in enumerate(stage["layout"]):
        for c, ch in enumerate(row):
            gr, gc = r_off + r, c_off + c
            val = tok_map[ch]
            board[gr, gc] = val
            if ch == "A":
                sp_a.append((gr, gc))
            elif ch == "B":
                sp_b.append((gr, gc))
    playable_mask = board != int(BoardCell.WALL)
    return ts.MapSpec(
        name=str(stage["code_name"]),
        playable_mask=playable_mask,
        spawn_a=sp_a[0] if sp_a else (int(stage["r_sum"]) // 2, int(stage["c_sum"]) // 2),
        spawn_b=sp_b[0] if sp_b else (int(stage["r_sum"]) // 2, int(stage["c_sum"]) // 2),
        r_sum=int(stage["r_sum"]),
        c_sum=int(stage["c_sum"]),
        initial_board=board,
    )


def build_card_lookup(db: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    return {int(c["number"]): c for c in db["cards"]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Official Splatoon 3 Tableturf DB Manager")
    parser.add_argument("--sync", action="store_true", help="Fetch latest DB from Leanny/splat3 & TableturfBattleApp")
    parser.add_argument("--summary", action="store_true", help="Print offline DB summary")
    parser.add_argument("--db", default=str(_DEFAULT_DB_PATH))
    args = parser.parse_args(argv)

    db_path = Path(args.db)
    db = sync_official_db(db_path) if args.sync else load_official_db(db_path)
    print(
        f"Official Tableturf DB v{db['version']}: "
        f"{db['card_count']} cards, {db['stage_count']} stages, "
        f"{db['npc_count']} NPCs, {db['preset_deck_count']} preset decks -> {db_path}",
        flush=True,
    )
    if args.summary or args.sync:
        for s in db["stages"]:
            flags = []
            if s["has_holes_or_walls"]:
                flags.append("walls")
            if s["has_prepainted"]:
                flags.append("pre-ink")
            if s["multi_spawn"]:
                flags.append("multi-SP")
            f_str = ",".join(flags) if flags else "open"
            print(
                f"  {s['code_name']:12s} | {s['name_zh']:8s} ({s['name_en']:18s}) | "
                f"{s['rows']:2d}x{s['cols']:2d} ({s['playable_cells']:3d}c) [{f_str}]",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
