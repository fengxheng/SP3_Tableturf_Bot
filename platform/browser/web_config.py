"""Persistent web runtime configuration, validation, and SessionConfig conversion."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from vision.deck_config import (
    DEFAULT_DECK_CONFIG_PATH,
    DeckMapConfig,
    _normalize_map_key,
    _normalize_npc_key,
    _validate_slot,
    normalize_deck_cards_map,
)
from vision.menu_detector import NpcTemplateLibrary
from vision.session_automator import (
    CountMode,
    LockedLevelPolicy,
    NpcMode,
    SessionConfig,
    parse_levels,
    parse_npc_spec,
)
from vision.stage_catalog import StageCatalog, get_default_stage_catalog

DEFAULT_USER_SETTINGS_PATH: Path = Path(__file__).resolve().parent / "user_settings.json"

VALID_NPC_MODES = ("rematch", "fixed", "auto-switch")
VALID_LOCKED_LEVEL_POLICIES = ("climb", "clamp", "skip")
VALID_COUNT_MODES = ("battles", "wins")


def _coerce_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "on"):
            return True
        if s in ("0", "false", "no", "off", ""):
            return False
    return bool(default)


def _coerce_int(val: Any, name: str, *, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    try:
        iv = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"参数 '{name}' 必须为整数，当前为 {val!r}") from exc
    if min_val is not None and iv < min_val:
        raise ValueError(f"参数 '{name}' 不能小于 {min_val}，当前为 {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"参数 '{name}' 不能大于 {max_val}，当前为 {iv}")
    return iv


def _coerce_float(
    val: Any, name: str, *, min_val: Optional[float] = None, max_val: Optional[float] = None
) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"参数 '{name}' 必须为数字，当前为 {val!r}") from exc
    if min_val is not None and fv < min_val:
        raise ValueError(f"参数 '{name}' 不能小于 {min_val}，当前为 {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"参数 '{name}' 不能大于 {max_val}，当前为 {fv}")
    return fv


@dataclass
class WebRuntimeConfig:
    """Complete web studio configuration covering startup hardware, monitor, and hot-session controls."""

    # Hardware / Startup
    source: str = ""
    hid_port: str = ""
    hid_baud: int = 115200
    fps_limit: float = 30.0
    enable_ai: bool = True
    weights_path: str = ""
    no_auto_map: bool = False
    no_save_auto_maps: bool = False
    auto_start_pilot: bool = False
    pair_on_start: bool = False
    enable_menu_auto: bool = True

    # Monitor / Record
    debug_overlay: bool = True
    auto_record: bool = True
    save_losses: bool = True
    save_wins: bool = False
    enable_stats: bool = True

    # Hot-Modifiable Session
    npc_mode: str = "rematch"
    npc: str = ""
    npc_list: str = ""
    levels: str = "0"
    locked_level: str = "climb"
    loop_npcs: bool = False
    max_battles: int = 0
    battles_per_stage: int = 0
    count_mode: str = "battles"

    # Hot-Modifiable Deck
    deck: int = 0
    map_decks: Dict[str, int] = field(default_factory=dict)
    npc_decks: Dict[str, int] = field(default_factory=dict)
    deck_names: Dict[int, str] = field(default_factory=dict)
    deck_cards: Dict[int, List[int]] = field(default_factory=dict)

    # Timing (ms)
    hold_ms: int = 48
    release_ms: int = 56
    settle_ms: int = 220
    preview_timeout_ms: int = 600

    # AI Rollout (V3.4)
    rollout_budget: int = 1600
    rollout_threads: int = 0

    def __post_init__(self) -> None:
        self.normalize_and_validate()

    def normalize_and_validate(self, catalog: Optional[StageCatalog] = None) -> None:
        cat = catalog if catalog is not None else get_default_stage_catalog()

        self.source = str(self.source or "").strip()
        self.hid_port = str(self.hid_port or "").strip()
        self.hid_baud = _coerce_int(self.hid_baud, "hid_baud", min_val=1200, max_val=3000000)
        self.fps_limit = _coerce_float(self.fps_limit, "fps_limit", min_val=0.0, max_val=120.0)
        self.enable_ai = _coerce_bool(self.enable_ai, True)
        self.weights_path = str(self.weights_path or "").strip()
        self.no_auto_map = _coerce_bool(self.no_auto_map, False)
        self.no_save_auto_maps = _coerce_bool(self.no_save_auto_maps, False)
        self.auto_start_pilot = _coerce_bool(self.auto_start_pilot, False)
        self.pair_on_start = _coerce_bool(self.pair_on_start, False)
        self.enable_menu_auto = _coerce_bool(self.enable_menu_auto, True)

        self.debug_overlay = _coerce_bool(self.debug_overlay, True)
        self.auto_record = _coerce_bool(self.auto_record, True)
        self.save_losses = _coerce_bool(self.save_losses, True)
        self.save_wins = _coerce_bool(self.save_wins, False)
        self.enable_stats = _coerce_bool(self.enable_stats, True)

        raw_mode = str(self.npc_mode or "rematch").strip().lower()
        if raw_mode not in VALID_NPC_MODES:
            raise ValueError(
                f"无效的对战模式 '{self.npc_mode}'，可选: {', '.join(VALID_NPC_MODES)}"
            )
        self.npc_mode = raw_mode
        self.npc = str(self.npc or "").strip()
        self.npc_list = str(self.npc_list or "").strip()

        raw_levels = str(self.levels if self.levels not in (None, "") else "0").strip()
        try:
            parse_levels(raw_levels)
        except ValueError as exc:
            raise ValueError(f"难度配置无效 ('{raw_levels}'): {exc}") from exc
        self.levels = raw_levels

        raw_locked = str(self.locked_level or "climb").strip().lower()
        if raw_locked not in VALID_LOCKED_LEVEL_POLICIES:
            raise ValueError(
                f"无效的未解锁等级策略 '{self.locked_level}'，可选: {', '.join(VALID_LOCKED_LEVEL_POLICIES)}"
            )
        self.locked_level = raw_locked
        self.loop_npcs = _coerce_bool(self.loop_npcs, False)
        self.max_battles = _coerce_int(self.max_battles, "max_battles", min_val=0, max_val=99999)
        self.battles_per_stage = _coerce_int(
            self.battles_per_stage, "battles_per_stage", min_val=0, max_val=99999
        )

        raw_cnt = str(self.count_mode or "battles").strip().lower()
        if raw_cnt not in VALID_COUNT_MODES:
            raise ValueError(
                f"无效的计数模式 '{self.count_mode}'，可选: {', '.join(VALID_COUNT_MODES)}"
            )
        self.count_mode = raw_cnt

        self.deck = _validate_slot(self.deck, context="默认卡组槽位 (0~32)")

        norm_map_decks: Dict[str, int] = {}
        for k, v in (self.map_decks or {}).items():
            key_str = str(k).strip()
            if not key_str or key_str.startswith("_"):
                continue
            slot = _validate_slot(v, context=f"地图 '{key_str}' 卡组槽位")
            if slot > 0:
                norm_map_decks[_normalize_map_key(key_str, cat)] = slot
        self.map_decks = norm_map_decks

        norm_npc_decks: Dict[str, int] = {}
        for k, v in (self.npc_decks or {}).items():
            key_str = str(k).strip()
            if not key_str or key_str.startswith("_"):
                continue
            slot = _validate_slot(v, context=f"NPC '{key_str}' 卡组槽位")
            if slot > 0:
                norm_npc_decks[_normalize_npc_key(key_str, cat)] = slot
        self.npc_decks = norm_npc_decks

        norm_names: Dict[int, str] = {}
        for k, v in (self.deck_names or {}).items():
            if str(k).startswith("_"):
                continue
            slot = _validate_slot(int(k), context="deck_names 槽位")
            name = str(v or "").strip()
            if slot > 0 and name:
                norm_names[slot] = name
        self.deck_names = norm_names
        self.deck_cards = normalize_deck_cards_map(self.deck_cards)

        self.hold_ms = _coerce_int(self.hold_ms, "hold_ms", min_val=40, max_val=500)
        self.release_ms = _coerce_int(self.release_ms, "release_ms", min_val=48, max_val=500)
        self.settle_ms = _coerce_int(self.settle_ms, "settle_ms", min_val=50, max_val=3000)
        self.preview_timeout_ms = _coerce_int(
            self.preview_timeout_ms, "preview_timeout_ms", min_val=100, max_val=5000
        )
        self.rollout_budget = _coerce_int(
            self.rollout_budget, "rollout_budget", min_val=0, max_val=4000
        )
        self.rollout_threads = _coerce_int(
            self.rollout_threads, "rollout_threads", min_val=0, max_val=32
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "hid_port": self.hid_port,
            "hid_baud": int(self.hid_baud),
            "fps_limit": float(self.fps_limit),
            "enable_ai": bool(self.enable_ai),
            "weights_path": self.weights_path,
            "no_auto_map": bool(self.no_auto_map),
            "no_save_auto_maps": bool(self.no_save_auto_maps),
            "auto_start_pilot": bool(self.auto_start_pilot),
            "pair_on_start": bool(self.pair_on_start),
            "enable_menu_auto": bool(self.enable_menu_auto),
            "debug_overlay": bool(self.debug_overlay),
            "auto_record": bool(self.auto_record),
            "save_losses": bool(self.save_losses),
            "save_wins": bool(self.save_wins),
            "enable_stats": bool(self.enable_stats),
            "npc_mode": self.npc_mode,
            "npc": self.npc,
            "npc_list": self.npc_list,
            "levels": self.levels,
            "locked_level": self.locked_level,
            "loop_npcs": bool(self.loop_npcs),
            "max_battles": int(self.max_battles),
            "battles_per_stage": int(self.battles_per_stage),
            "count_mode": self.count_mode,
            "deck": int(self.deck),
            "map_decks": {k: int(self.map_decks[k]) for k in sorted(self.map_decks)},
            **({"npc_decks": {k: int(self.npc_decks[k]) for k in sorted(self.npc_decks)}} if self.npc_decks else {}),
            "deck_names": {str(k): self.deck_names[k] for k in sorted(self.deck_names)},
            **({"deck_cards": {str(k): list(self.deck_cards[k]) for k in sorted(self.deck_cards)}} if self.deck_cards else {}),
            "hold_ms": int(self.hold_ms),
            "release_ms": int(self.release_ms),
            "settle_ms": int(self.settle_ms),
            "preview_timeout_ms": int(self.preview_timeout_ms),
            "rollout_budget": int(self.rollout_budget),
            "rollout_threads": int(self.rollout_threads),
        }

    @classmethod
    def from_dict(
        cls, raw: Dict[str, Any], catalog: Optional[StageCatalog] = None
    ) -> "WebRuntimeConfig":
        if not isinstance(raw, dict):
            raise ValueError("配置必须是 JSON 对象")
        defaults = cls()
        data = defaults.to_dict()
        for key in data:
            if key in raw and raw[key] is not None:
                data[key] = raw[key]
        for opt_k in ("deck_cards", "npc_decks"):
            if opt_k in raw and raw[opt_k] is not None:
                data[opt_k] = raw[opt_k]
        cfg = cls(
            source=data["source"],
            hid_port=data["hid_port"],
            hid_baud=data["hid_baud"],
            fps_limit=data["fps_limit"],
            enable_ai=data["enable_ai"],
            weights_path=data["weights_path"],
            no_auto_map=data["no_auto_map"],
            no_save_auto_maps=data["no_save_auto_maps"],
            auto_start_pilot=data["auto_start_pilot"],
            pair_on_start=data["pair_on_start"],
            enable_menu_auto=data["enable_menu_auto"],
            debug_overlay=data["debug_overlay"],
            auto_record=data["auto_record"],
            save_losses=data["save_losses"],
            save_wins=data["save_wins"],
            enable_stats=data["enable_stats"],
            npc_mode=data["npc_mode"],
            npc=data["npc"],
            npc_list=data["npc_list"],
            levels=data["levels"],
            locked_level=data["locked_level"],
            loop_npcs=data["loop_npcs"],
            max_battles=data["max_battles"],
            battles_per_stage=data["battles_per_stage"],
            count_mode=data["count_mode"],
            deck=data["deck"],
            map_decks=data["map_decks"],
            npc_decks=data.get("npc_decks", {}) or {},
            deck_names=data["deck_names"],
            deck_cards=data.get("deck_cards", {}) or {},
            hold_ms=data["hold_ms"],
            release_ms=data["release_ms"],
            settle_ms=data["settle_ms"],
            preview_timeout_ms=data["preview_timeout_ms"],
            rollout_budget=data["rollout_budget"],
            rollout_threads=data["rollout_threads"],
        )
        cfg.normalize_and_validate(catalog=catalog)
        return cfg

    def with_patch(
        self, patch: Dict[str, Any], catalog: Optional[StageCatalog] = None
    ) -> "WebRuntimeConfig":
        if not isinstance(patch, dict):
            raise ValueError("更新内容必须是 JSON 对象")
        merged = self.to_dict()
        for key, val in patch.items():
            if (key in merged or key in ("deck_cards", "npc_decks")) and val is not None:
                merged[key] = val
        return WebRuntimeConfig.from_dict(merged, catalog=catalog)

    @classmethod
    def load(
        cls,
        path: str | Path = DEFAULT_USER_SETTINGS_PATH,
        catalog: Optional[StageCatalog] = None,
        map_decks_path: Optional[str | Path] = None,
    ) -> "WebRuntimeConfig":
        cat = catalog if catalog is not None else get_default_stage_catalog()
        p = Path(path)
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            return cls.from_dict(raw, catalog=cat)

        cfg = cls()
        decks_file = Path(map_decks_path) if map_decks_path is not None else DEFAULT_DECK_CONFIG_PATH
        if decks_file.is_file():
            try:
                deck_cfg = DeckMapConfig.load(decks_file, catalog=cat)
                cfg.deck = deck_cfg.default_deck
                cfg.map_decks = dict(deck_cfg.map_decks)
                cfg.npc_decks = dict(deck_cfg.npc_decks)
                cfg.deck_names = dict(deck_cfg.deck_names)
                cfg.deck_cards = {k: list(v) for k, v in deck_cfg.deck_cards.items()}
            except Exception:
                pass
        cfg.normalize_and_validate(catalog=cat)
        return cfg

    def save(self, path: str | Path = DEFAULT_USER_SETTINGS_PATH) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return p

    def to_deck_map_config(self) -> DeckMapConfig:
        return DeckMapConfig(
            default_deck=self.deck,
            map_decks=dict(self.map_decks),
            npc_decks=dict(self.npc_decks),
            deck_names=dict(self.deck_names),
            deck_cards={k: list(v) for k, v in self.deck_cards.items()},
        )

    def validate_and_build_session_config(
        self,
        npc_library: Optional[NpcTemplateLibrary] = None,
        stage_catalog: Optional[StageCatalog] = None,
    ) -> SessionConfig:
        cat = stage_catalog if stage_catalog is not None else get_default_stage_catalog()
        self.normalize_and_validate(catalog=cat)

        try:
            levels = parse_levels(self.levels)
        except ValueError as exc:
            raise ValueError(f"难度配置无效 ('{self.levels}'): {exc}") from exc

        try:
            npc_list_targets = parse_npc_spec(
                self.npc_list, npc_library, stage_catalog=cat
            )
        except ValueError as exc:
            raise ValueError(f"NPC 列表配置无效 ('{self.npc_list}'): {exc}") from exc

        try:
            single_npc_targets = parse_npc_spec(
                self.npc, npc_library, stage_catalog=cat
            )
        except ValueError as exc:
            raise ValueError(f"目标 NPC 配置无效 ('{self.npc}'): {exc}") from exc

        npc_mode = NpcMode(self.npc_mode)
        start_npc = None
        npc_targets = []
        if npc_mode == NpcMode.REMATCH:
            npc_targets = []
            start_npc = None
        elif npc_mode == NpcMode.FIXED:
            npc_targets = list(npc_list_targets or single_npc_targets)
            start_npc = None
        else:  # NpcMode.AUTO_SWITCH
            if npc_list_targets:
                npc_targets = list(npc_list_targets)
            elif len(single_npc_targets) == 1:
                start_npc = single_npc_targets[0]
            elif single_npc_targets:
                npc_targets = list(single_npc_targets)

        return SessionConfig(
            npc_mode=npc_mode,
            max_battles=max(0, int(self.max_battles)),
            battles_per_stage=max(0, int(self.battles_per_stage)),
            count_mode=CountMode(self.count_mode),
            start_npc=start_npc,
            npc_targets=npc_targets,
            levels=levels,
            locked_level_policy=LockedLevelPolicy(self.locked_level),
            loop_npcs=bool(self.loop_npcs),
            deck_slot=int(self.deck),
            map_decks=dict(self.map_decks),
            npc_decks=dict(self.npc_decks),
            deck_names=dict(self.deck_names),
            btn_hold_ms=int(self.hold_ms),
            btn_release_ms=int(self.release_ms),
        )
