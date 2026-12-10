"""Per-map deck slot configuration loader, resolver, and CLI spec parser.

Supports mapping Tableturf stages (by official code_name, Chinese name, or English name)
to in-game Switch deck slots (1..32, or 0 to keep the currently highlighted deck), plus
friendly names for each slot used in logs and win-rate reports.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vision.stage_catalog import StageCatalog, get_default_stage_catalog

DEFAULT_DECK_CONFIG_PATH: Path = (
    Path(__file__).resolve().parent.parent / "configs" / "map_decks.json"
)


def _validate_slot(slot: int, *, context: str = "deck slot") -> int:
    try:
        val = int(slot)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {context}: {slot!r}") from exc
    if not (0 <= val <= 32):
        raise ValueError(f"{context} must be within 0..32, got {val}")
    return val


def normalize_deck_cards_map(raw_cards_map: Any) -> Dict[int, List[int]]:
    """Validate optional mapping of slot (1..32) -> 15 unique official card numbers (1..266)."""
    if not raw_cards_map:
        return {}
    if not isinstance(raw_cards_map, dict):
        raise ValueError("deck_cards must be an object mapping slot -> 15 card numbers")
    out: Dict[int, List[int]] = {}
    for k, v in raw_cards_map.items():
        if str(k).startswith("_"):
            continue
        slot = _validate_slot(int(k), context="deck_cards key")
        if not (1 <= slot <= 32):
            raise ValueError(f"deck_cards slot must be within 1..32, got {slot}")
        if not isinstance(v, (list, tuple)):
            raise ValueError(f"deck_cards[{slot}] must be a list of 15 integers")
        if len(v) != 15:
            raise ValueError(f"deck_cards[{slot}] must contain 15 cards, got {len(v)}")
        nums: List[int] = []
        seen: set[int] = set()
        for idx, cid in enumerate(v):
            if isinstance(cid, bool):
                raise ValueError(f"deck_cards[{slot}][{idx}] invalid card number: {cid!r}")
            try:
                num = int(cid)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"deck_cards[{slot}][{idx}] invalid card number: {cid!r}") from exc
            if not (1 <= num <= 266):
                raise ValueError(f"deck_cards[{slot}][{idx}] out of range 1..266: {num}")
            if num in seen:
                raise ValueError(f"deck_cards[{slot}] contains duplicate card number {num}")
            seen.add(num)
            nums.append(num)
        out[slot] = nums
    return out


def _normalize_map_key(raw_key: str, catalog: StageCatalog) -> str:
    cleaned = raw_key.strip()
    if not cleaned:
        raise ValueError("Map key cannot be empty")
    st = catalog.resolve_stage_name(cleaned)
    return st.code_name if st is not None else cleaned


def _normalize_npc_key(raw_key: str, catalog: StageCatalog) -> str:
    """Normalize an NPC override key to its canonical catalog display name when known."""
    cleaned = raw_key.strip()
    if not cleaned:
        raise ValueError("NPC key cannot be empty")
    resolved = catalog.resolve_npc_query(cleaned)
    return resolved if resolved is not None else cleaned


def format_deck_label(slot: int, deck_name: str = "") -> str:
    """Format a deck slot and/or name consistently for logs and win-rate tables."""
    s = int(slot) if slot else 0
    name = deck_name.strip()
    if s > 0 and name:
        return f"Deck #{s} ({name})"
    if s > 0:
        return f"Deck #{s}"
    if name:
        return name
    return "未知卡组"


def _parse_decks_spec(
    spec: str,
    *,
    normalize_fn,
    flag_name: str,
    example: str,
    catalog: Optional[StageCatalog] = None,
) -> Dict[str, int]:
    """Parse CLI key=slot/key:slot pairs using the supplied key normalizer."""
    raw = spec.strip()
    if not raw:
        return {}
    cat = catalog if catalog is not None else get_default_stage_catalog()
    out: Dict[str, int] = {}
    for part in re.split(r"[,;]+", raw):
        tok = part.strip()
        if not tok:
            continue
        if "=" in tok:
            k_raw, v_raw = tok.split("=", 1)
        elif ":" in tok:
            k_raw, v_raw = tok.split(":", 1)
        else:
            raise ValueError(
                f"Invalid {flag_name} entry '{tok}': expected KEY=SLOT (e.g. {example})"
            )
        key = normalize_fn(k_raw, cat)
        slot = _validate_slot(int(v_raw.strip()), context=f"slot for '{k_raw.strip()}'")
        out[key] = slot
    return out


def _parse_deck_override_section(
    raw_sec: Any,
    *,
    section_name: str,
    normalize_fn,
    catalog: StageCatalog,
    deck_names: Dict[int, str],
) -> Dict[str, int]:
    """Parse a JSON map_decks or npc_decks section accepting slot ints or {slot, name}."""
    out: Dict[str, int] = {}
    if not raw_sec:
        return out
    if not isinstance(raw_sec, dict):
        raise ValueError(f"{section_name} must be an object mapping key -> slot or {{slot, name}}")
    for raw_k, raw_v in raw_sec.items():
        if str(raw_k).startswith("_"):
            continue
        key = normalize_fn(str(raw_k), catalog)
        if isinstance(raw_v, dict):
            if "slot" not in raw_v:
                raise ValueError(f"{section_name}['{raw_k}'] object missing 'slot'")
            slot = _validate_slot(raw_v["slot"], context=f"slot for '{raw_k}'")
            entry_name = str(raw_v.get("name", "")).strip()
            if slot > 0 and entry_name:
                deck_names[slot] = entry_name
        else:
            slot = _validate_slot(raw_v, context=f"slot for '{raw_k}'")
        out[key] = slot
    return out


def _lookup_deck_slot(
    mapping: Dict[str, int],
    candidates: List[str],
    *,
    require_positive: bool = False,
) -> Optional[Tuple[int, str]]:
    """Find first exact or case-insensitive matching key in a deck override dict."""
    for key in candidates:
        if key in mapping:
            slot = int(mapping[key])
            if not require_positive or slot > 0:
                return slot, key
    low_map = {k.lower(): k for k in mapping}
    for key in candidates:
        orig = low_map.get(key.lower())
        if orig is not None:
            slot = int(mapping[orig])
            if not require_positive or slot > 0:
                return slot, orig
    return None


def parse_map_decks_spec(
    spec: str, catalog: Optional[StageCatalog] = None
) -> Dict[str, int]:
    """Parse CLI '--map-decks' string such as 'SmallSquare=2,WDiamond=3' or '小巧竞技场:2;双子岛=3'."""
    return _parse_decks_spec(
        spec,
        normalize_fn=_normalize_map_key,
        flag_name="--map-decks",
        example="SmallSquare=2",
        catalog=catalog,
    )


def parse_npc_decks_spec(
    spec: str, catalog: Optional[StageCatalog] = None
) -> Dict[str, int]:
    """Parse CLI '--npc-decks' string such as '花笠=9,Mr. Coco=10'."""
    return _parse_decks_spec(
        spec,
        normalize_fn=_normalize_npc_key,
        flag_name="--npc-decks",
        example="Mr. Coco=10",
        catalog=catalog,
    )


@dataclass
class DeckMapConfig:
    """Per-map and per-NPC deck slot assignments, slot friendly names, and optional 15-card ID rosters."""

    default_deck: int = 0
    map_decks: Dict[str, int] = field(default_factory=dict)
    npc_decks: Dict[str, int] = field(default_factory=dict)
    deck_names: Dict[int, str] = field(default_factory=dict)
    deck_cards: Dict[int, List[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.default_deck = _validate_slot(self.default_deck, context="default_deck")
        self.map_decks = {
            str(k).strip(): _validate_slot(v, context=f"slot for '{k}'")
            for k, v in self.map_decks.items()
            if str(k).strip()
        }
        self.npc_decks = {
            str(k).strip(): _validate_slot(v, context=f"slot for '{k}'")
            for k, v in self.npc_decks.items()
            if str(k).strip()
        }
        cleaned_names: Dict[int, str] = {}
        for k, v in self.deck_names.items():
            slot = _validate_slot(int(k), context="deck_names key")
            name = str(v).strip()
            if slot > 0 and name:
                cleaned_names[slot] = name
        self.deck_names = cleaned_names
        self.deck_cards = normalize_deck_cards_map(self.deck_cards)

    @classmethod
    def load(
        cls,
        path: str | Path,
        catalog: Optional[StageCatalog] = None,
    ) -> "DeckMapConfig":
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Deck config JSON root must be an object: {p}")

        cat = catalog if catalog is not None else get_default_stage_catalog()
        default_deck = _validate_slot(raw.get("default_deck", 0), context="default_deck")

        deck_names: Dict[int, str] = {}
        raw_names = raw.get("deck_names", {}) or {}
        if not isinstance(raw_names, dict):
            raise ValueError("deck_names must be an object mapping slot -> name")
        for k, v in raw_names.items():
            if str(k).startswith("_"):
                continue
            slot = _validate_slot(int(k), context="deck_names key")
            name = str(v).strip()
            if slot > 0 and name:
                deck_names[slot] = name

        map_decks = _parse_deck_override_section(
            raw.get("map_decks", {}) or {},
            section_name="map_decks",
            normalize_fn=_normalize_map_key,
            catalog=cat,
            deck_names=deck_names,
        )
        npc_decks = _parse_deck_override_section(
            raw.get("npc_decks", {}) or {},
            section_name="npc_decks",
            normalize_fn=_normalize_npc_key,
            catalog=cat,
            deck_names=deck_names,
        )

        deck_cards = normalize_deck_cards_map(raw.get("deck_cards", {}) or {})

        return cls(
            default_deck=default_deck,
            map_decks=map_decks,
            npc_decks=npc_decks,
            deck_names=deck_names,
            deck_cards=deck_cards,
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "default_deck": int(self.default_deck),
            "deck_names": {str(k): self.deck_names[k] for k in sorted(self.deck_names)},
            "map_decks": {k: int(self.map_decks[k]) for k in sorted(self.map_decks)},
        }
        if self.npc_decks:
            payload["npc_decks"] = {
                k: int(self.npc_decks[k]) for k in sorted(self.npc_decks)
            }
        if self.deck_cards:
            payload["deck_cards"] = {
                str(k): list(self.deck_cards[k]) for k in sorted(self.deck_cards)
            }
        p.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return p

    def get_deck_name(self, slot: int) -> str:
        if not slot:
            return ""
        return self.deck_names.get(int(slot), "")

    def get_deck_card_numbers(self, slot: int) -> Optional[List[int]]:
        """Return a copy of the configured 15 official card numbers (1..266) for slot, if any."""
        if not slot:
            return None
        cards = self.deck_cards.get(int(slot))
        if cards is None or len(cards) != 15:
            return None
        return list(cards)

    def resolve_deck(
        self,
        map_name_or_code: str,
        catalog: Optional[StageCatalog] = None,
        npc_name: str = "",
    ) -> Tuple[int, str, str]:
        """Return (target_slot, deck_name, rule_source) with precedence npc_decks > map_decks > default."""
        cat = catalog if catalog is not None else get_default_stage_catalog()
        raw_npc = str(npc_name or "").strip()
        if raw_npc and self.npc_decks:
            npc_cands: list[str] = []
            resolved_npc = cat.resolve_npc_query(raw_npc)
            if resolved_npc:
                npc_cands.append(resolved_npc)
            if raw_npc not in npc_cands:
                npc_cands.append(raw_npc)
            hit_npc = _lookup_deck_slot(self.npc_decks, npc_cands, require_positive=True)
            if hit_npc is not None:
                slot, matched_k = hit_npc
                return slot, self.get_deck_name(slot), f"npc:{matched_k}"

        raw = map_name_or_code.strip()
        candidates: list[str] = []
        if raw:
            st = cat.resolve_stage_name(raw)
            if st is not None:
                candidates.append(st.code_name)
            if raw not in candidates:
                candidates.append(raw)

        hit_map = _lookup_deck_slot(self.map_decks, candidates, require_positive=False)
        if hit_map is not None:
            slot, matched_k = hit_map
            return slot, self.get_deck_name(slot), f"map:{matched_k}"

        if self.default_deck > 0:
            slot = int(self.default_deck)
            return slot, self.get_deck_name(slot), "default"

        return 0, "", "current"

    def merged_with(
        self,
        *,
        default_deck_override: int = 0,
        map_decks_override: Optional[Dict[str, int]] = None,
        npc_decks_override: Optional[Dict[str, int]] = None,
        catalog: Optional[StageCatalog] = None,
    ) -> "DeckMapConfig":
        """Return a new DeckMapConfig with CLI overrides applied cleanly on top."""
        cat = catalog if catalog is not None else get_default_stage_catalog()
        new_default = (
            _validate_slot(default_deck_override, context="default_deck_override")
            if default_deck_override > 0
            else self.default_deck
        )
        merged_maps: Dict[str, int] = {}
        for k, v in self.map_decks.items():
            merged_maps[_normalize_map_key(k, cat)] = _validate_slot(v)
        if map_decks_override:
            for k, v in map_decks_override.items():
                merged_maps[_normalize_map_key(k, cat)] = _validate_slot(v)
        merged_npcs: Dict[str, int] = {}
        for k, v in self.npc_decks.items():
            merged_npcs[_normalize_npc_key(k, cat)] = _validate_slot(v)
        if npc_decks_override:
            for k, v in npc_decks_override.items():
                merged_npcs[_normalize_npc_key(k, cat)] = _validate_slot(v)
        return DeckMapConfig(
            default_deck=new_default,
            map_decks=merged_maps,
            npc_decks=merged_npcs,
            deck_names=dict(self.deck_names),
            deck_cards={k: list(v) for k, v in self.deck_cards.items()},
        )

    def describe(self, catalog: Optional[StageCatalog] = None) -> str:
        cat = catalog if catalog is not None else get_default_stage_catalog()
        def_str = (
            format_deck_label(self.default_deck, self.get_deck_name(self.default_deck))
            if self.default_deck > 0
            else "keep-current"
        )
        if not self.map_decks:
            base = f"default={def_str}, per_map=none"
        else:
            parts = []
            for k, slot in sorted(self.map_decks.items()):
                st = cat.resolve_stage_name(k)
                lbl = f"{st.name_zh}({st.code_name})" if st is not None and st.name_zh else k
                parts.append(f"{lbl}->#{slot}")
            base = f"default={def_str}, per_map=[{', '.join(parts)}]"
        if self.npc_decks:
            npc_parts = [f"{k}->#{int(slot)}" for k, slot in sorted(self.npc_decks.items())]
            return f"{base}, per_npc=[{', '.join(npc_parts)}]"
        return base
