"""Closed-loop multi-battle, multi-level, and multi-NPC session automator.

Drives all out-of-battle UI screens using MenuDetector visual feedback and the
same HAL interface (push_btn, is_queue_empty, clear_queue, get_tick_ms) used by
the C99 battle FSM, while keeping the 1016-byte TableturfStatePacket untouched.

Supported automation workflows:
  1. Rematch loop (`NpcMode.REMATCH`):
     Battle -> Result (WIN/LOSE/DRAW) -> EXP/Reward -> "要继续对战吗？" -> "继续！"
     -> "请选择牌组" -> next battle, up to `--max-battles` (0 = unlimited).
  2. Fixed NPC & Same-NPC Level Switching (`NpcMode.FIXED`):
     Navigate to a target NPC (by 1-based index or name, or stay on current NPC),
     play configured `--levels` (e.g. `3` or `1,2,3`), cancel rematch between
     levels to stay on NPC_LEVEL_SELECT and switch difficulty cleanly without
     exiting to NPC_LIST, and stop once all configured levels/battles finish.
  3. Automatic NPC Switching (`NpcMode.AUTO_SWITCH`):
     Automatically progress through either an explicit NPC list/range
     (e.g. `1,3,7` / `1-10` / `新手水母,独当一面水母`) or sequentially down the
     entire unlocked Dojo NPC list, playing `--levels` x `--battles-per-stage`
     on each NPC, handling NPC greeting/farewell dialogue bubbles, locked levels
     (`climb` / `clamp` / `skip`), optional `--deck 1..32`, and `--loop-npcs`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from hid_serial import Btn, Hat
from protocol import GamePhase, TableturfStatePacket
from vision.deck_config import DeckMapConfig
from vision.menu_detector import (
    DOJO_LOBBY_SCREENS,
    MatchOutcome,
    MenuDetectionResult,
    MenuScreen,
    NpcTemplateLibrary,
    panel_header_top_diff,
    panel_signature_diff,
)
from vision.stage_catalog import StageCatalog, get_default_stage_catalog


class NpcMode(Enum):
    REMATCH = "rematch"
    FIXED = "fixed"
    AUTO_SWITCH = "auto-switch"


class CountMode(Enum):
    BATTLES = "battles"
    WINS = "wins"


class LockedLevelPolicy(Enum):
    CLIMB = "climb"   # Fight highest unlocked level until target unlocks
    CLAMP = "clamp"   # Play highest unlocked level for this stage's quota
    SKIP = "skip"     # Skip locked levels (advance to next level / next NPC)


class PostBattleAction(Enum):
    REMATCH = "REMATCH"
    SWITCH_LEVEL = "SWITCH_LEVEL"
    SWITCH_NPC = "SWITCH_NPC"
    STOP = "STOP"


@dataclass(frozen=True)
class NpcTarget:
    """Target NPC specifier: either a 1-based list index or a canonical/substring name."""

    index: Optional[int] = None   # 1-based position in NPC_LIST (1 = top)
    name: str = ""                # Registered name or substring query

    @property
    def label(self) -> str:
        if self.name and self.index is not None:
            return f"#{self.index}({self.name})"
        if self.name:
            return self.name
        if self.index is not None:
            return f"#{self.index}"
        return "current"


def parse_levels(spec: str) -> List[int]:
    """Parse level specification like '', '0', '3', '1,2,3', or '1-3' into list of ints."""
    raw = spec.strip()
    if not raw:
        return [0]
    levels: List[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            if not (1 <= a <= 3 and 1 <= b <= 3):
                raise ValueError(f"Level range must be within 1..3, got '{tok}'")
            step = 1 if b >= a else -1
            levels.extend(range(a, b + step, step))
        else:
            v = int(tok)
            if v not in (0, 1, 2, 3):
                raise ValueError(f"Level must be 0 (keep current) or 1..3, got {v}")
            levels.append(v)
    return levels or [0]


def parse_npc_spec(
    spec: str,
    npc_library: Optional[NpcTemplateLibrary] = None,
    stage_catalog: Optional[StageCatalog] = None,
) -> List[NpcTarget]:
    """Parse NPC specification such as '3', '1,3,7', '1-5', or '新手水母,独当一面水母'."""
    raw = spec.strip()
    if not raw:
        return []
    cat = stage_catalog if stage_catalog is not None else get_default_stage_catalog()
    targets: List[NpcTarget] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok.isdigit():
            idx = int(tok)
            if idx < 1:
                raise ValueError(f"NPC index must be >= 1 (1-based), got {idx}")
            info = cat.npc_by_catalog_index(idx)
            targets.append(
                NpcTarget(index=idx, name=cat.npc_display_name(info))
                if info is not None
                else NpcTarget(index=idx)
            )
            continue
        if "-" in tok:
            left, right = tok.split("-", 1)
            if left.strip().isdigit() and right.strip().isdigit():
                a, b = int(left.strip()), int(right.strip())
                if a < 1 or b < 1:
                    raise ValueError(f"NPC index range must be >= 1, got '{tok}'")
                step = 1 if b >= a else -1
                for i in range(a, b + step, step):
                    info = cat.npc_by_catalog_index(i)
                    targets.append(
                        NpcTarget(index=i, name=cat.npc_display_name(info))
                        if info is not None
                        else NpcTarget(index=i)
                    )
                continue
        resolved = cat.resolve_npc_query(tok)
        if not resolved and npc_library is not None:
            lib_hit = npc_library.resolve_query_name(tok)
            if lib_hit:
                resolved = cat.normalize_npc_name(lib_hit)
        targets.append(NpcTarget(name=resolved or tok))
    return targets


@dataclass
class SessionConfig:
    """Configuration for multi-battle / multi-level / multi-NPC session automation."""

    npc_mode: NpcMode = NpcMode.REMATCH
    max_battles: int = 0          # Global cap (battles or wins per count_mode); 0 = unlimited
    battles_per_stage: int = 0    # Per (NPC, Level) quota; 0 = auto default based on mode
    count_mode: CountMode = CountMode.BATTLES
    start_npc: Optional[NpcTarget] = None  # Initial NPC to jump to in open-ended AUTO_SWITCH
    npc_targets: List[NpcTarget] = field(default_factory=list)
    levels: List[int] = field(default_factory=lambda: [0])
    locked_level_policy: LockedLevelPolicy = LockedLevelPolicy.CLIMB
    loop_npcs: bool = False
    deck_slot: int = 0            # 0 = keep highlighted deck; 1..32 = select exact slot
    map_decks: Dict[str, int] = field(default_factory=dict)
    npc_decks: Dict[str, int] = field(default_factory=dict)
    deck_names: Dict[int, str] = field(default_factory=dict)

    # Button & closed-loop menu timing (ms)
    btn_hold_ms: int = 56
    btn_release_ms: int = 64
    dpad_cooldown_ms: int = 380
    confirm_cooldown_ms: int = 1000
    back_cooldown_ms: int = 1200
    dialog_cooldown_ms: int = 650
    list_step_timeout_ms: int = 450
    list_step_settle_ms: int = 140
    result_tally_timeout_ms: int = 6000
    post_battle_static_ms: int = 2800
    post_battle_fallback_cooldown_ms: int = 1500

    def effective_battles_per_stage(self) -> int:
        """Resolve effective per-(NPC,Level) quota when battles_per_stage == 0."""
        if self.battles_per_stage > 0:
            return int(self.battles_per_stage)
        multi_stage = (
            self.npc_mode == NpcMode.AUTO_SWITCH
            or len(self.levels) > 1
            or len(self.npc_targets) > 1
        )
        if not multi_stage:
            return 0  # Unlimited per stage (bounded only by max_battles)
        return 3 if self.count_mode == CountMode.WINS else 1

    def resolve_deck_for_map(
        self,
        map_code: str,
        catalog: Optional[StageCatalog] = None,
        npc_name: str = "",
    ) -> Tuple[int, str, str]:
        """Resolve effective deck slot & name for the given stage/NPC context."""
        return DeckMapConfig(
            default_deck=self.deck_slot,
            map_decks=self.map_decks,
            npc_decks=self.npc_decks,
            deck_names=self.deck_names,
        ).resolve_deck(map_code, catalog=catalog, npc_name=npc_name)


@dataclass
class SessionStats:
    total_battles: int = 0
    total_wins: int = 0
    total_losses: int = 0
    total_draws: int = 0
    stage_battles: int = 0
    stage_wins: int = 0
    npcs_completed: int = 0
    last_outcome: MatchOutcome = MatchOutcome.UNKNOWN

    @property
    def total_progress(self) -> int:
        return self.total_battles

    def progress_for(self, count_mode: CountMode) -> Tuple[int, int]:
        """Return (global_progress, stage_progress) according to count_mode."""
        if count_mode == CountMode.WINS:
            return self.total_wins, self.stage_wins
        return self.total_battles, self.stage_battles


@dataclass
class SessionStepResult:
    """Return value of SessionAutomator.step()."""

    acted: bool = False
    should_pause: bool = False
    session_completed: bool = False
    log: str = ""
    selected_deck_slot: int = 0
    selected_deck_map: str = ""
    recorded_outcome: MatchOutcome = MatchOutcome.UNKNOWN


class SessionAutomator:
    """Visual closed-loop controller for post-battle, level select, NPC list, and deck select."""

    def __init__(
        self,
        config: SessionConfig,
        *,
        push_btn: Callable[[int, int, int, int], bool],
        is_queue_empty: Callable[[], bool],
        clear_queue: Callable[[], None],
        get_tick_ms: Optional[Callable[[], int]] = None,
        on_log: Optional[Callable[[str], None]] = None,
        stage_catalog: Optional[StageCatalog] = None,
    ) -> None:
        self.config = config
        self._push_btn = push_btn
        self._is_queue_empty = is_queue_empty
        self._clear_queue = clear_queue
        self._get_tick_ms = get_tick_ms or (lambda: int(time.monotonic_ns() // 1_000_000) & 0xFFFFFFFF)
        self._on_log = on_log
        self._stage_catalog = (
            stage_catalog if stage_catalog is not None else get_default_stage_catalog()
        )

        self.stats = SessionStats()
        self.last_log: str = ""
        self.session_completed: bool = False

        # Schedule cursors
        self._levels: List[int] = list(config.levels) if config.levels else [0]
        self._level_idx: int = 0
        self._npc_targets: List[NpcTarget] = list(config.npc_targets)
        self._npc_target_idx: int = 0

        # Active post-battle / menu transition intent
        self._post_action: PostBattleAction = PostBattleAction.REMATCH
        self._in_battle: bool = False
        self._match_outcome_recorded: bool = False
        self._post_battle_pending: bool = False
        self._climbing_to_unlock: bool = False
        self._pending_level_switch: bool = False

        # NPC selection tracking
        self._pending_start_npc: Optional[NpcTarget] = (
            config.start_npc if not self._npc_targets else None
        )
        self._confirmed_on_target_npc: bool = self._initial_npc_confirmed()
        self._want_next_sequential_npc: bool = False
        self._want_wrap_to_top: bool = False
        self._known_list_idx: Optional[int] = None
        self._known_list_max_idx: Optional[int] = None
        self._consecutive_target_skips: int = 0
        self._open_loop_wraps_without_play: int = 0
        self._current_npc_name: str = ""
        self._npc_from_dojo_fresh: bool = False
        self._last_battle_map_code: str = ""
        self._active_deck_slot: int = 0
        self._active_deck_map_code: str = ""

        # NPC_LIST closed-loop step state
        self._list_nav_mode: str = ""        # "" | "TO_TOP" | "TO_INDEX" | "FIND_NAME" | "STEP_NEXT" | "ENTER_READY" | "TO_BRACKET_ROW"
        self._list_step_pending: bool = False
        self._list_step_dir: str = ""        # "UP" | "DOWN"
        self._list_step_ref_sig: Optional[np.ndarray] = None
        self._list_step_ref_name: str = ""
        self._list_step_sent_ms: int = 0
        self._list_step_retries: int = 0
        self._list_settled_until_ms: int = 0
        self._list_name_wait_until_ms: int = 0
        self._find_name_dir: str = "DOWN"
        self._find_name_verified_pass: bool = False
        self._find_name_saw_any_name: bool = False
        self._find_name_rel_row: int = 0
        self._find_name_anchors: Dict[int, int] = {}
        self._find_name_visited_rows: set[int] = set()
        self._bracket_target_row: Optional[int] = None
        self._bracket_target_name: str = ""
        self._bracket_span_label: str = ""
        self._force_positional_index: bool = False
        self._entering_npc_from_list: bool = False
        self._left_list_after_enter: bool = False
        self._enter_list_sent_ms: int = 0

        # Cooldowns & timers
        self._last_action_ms: int = 0
        self._action_lock_ms: int = 0
        self._action_lock_screen: MenuScreen = MenuScreen.NONE
        self._result_enter_ms: Optional[int] = None
        self._post_static_ref: Optional[np.ndarray] = None
        self._post_static_since_ms: Optional[int] = None
        self._last_screen_seen: MenuScreen = MenuScreen.NONE

    def _initial_npc_confirmed(self) -> bool:
        """True if no specific initial NPC target needs to be navigated to."""
        return len(self._npc_targets) == 0 and self._pending_start_npc is None

    def _log(self, msg: str) -> str:
        self.last_log = msg
        if self._on_log is not None:
            self._on_log(msg)
        return msg

    def _now_ms(self) -> int:
        return int(self._get_tick_ms()) & 0xFFFFFFFF

    @staticmethod
    def _elapsed_ms(now_ms: int, since_ms: int) -> int:
        return (now_ms - since_ms) & 0xFFFFFFFF

    def _cooldown_ready(self, now_ms: int, cooldown_ms: int) -> bool:
        if self._last_action_ms == 0:
            return True
        lock = self._action_lock_ms if self._last_screen_seen == self._action_lock_screen else 0
        eff = max(int(cooldown_ms), int(lock))
        return self._elapsed_ms(now_ms, self._last_action_ms) >= eff

    def _tap(
        self,
        btns: int = Btn.NONE,
        hat: int = Hat.NEUTRAL,
        now_ms: Optional[int] = None,
        lock_ms: int = 0,
    ) -> bool:
        ok = bool(
            self._push_btn(
                int(btns),
                int(hat),
                int(self.config.btn_hold_ms),
                int(self.config.btn_release_ms),
            )
        )
        if ok:
            t = self._now_ms() if now_ms is None else now_ms
            self._last_action_ms = t
            self._action_lock_ms = max(0, int(lock_ms))
            self._action_lock_screen = self._last_screen_seen if lock_ms > 0 else MenuScreen.NONE
        return ok

    # ------------------------------------------------------------------
    # Schedule & Target Helpers
    # ------------------------------------------------------------------

    @property
    def is_post_battle_pending(self) -> bool:
        """True between RESULT_SCORE confirmation and reaching CONTINUE_DIALOG / Dojo menu."""
        return self._post_battle_pending

    @property
    def current_target_level(self) -> int:
        if 0 <= self._level_idx < len(self._levels):
            return self._levels[self._level_idx]
        return self._levels[-1] if self._levels else 0

    @property
    def active_npc_name(self) -> str:
        """Best current opponent NPC name from Dojo detection or queued target."""
        if self._current_npc_name:
            return self._current_npc_name
        tgt = self.current_npc_target
        return tgt.name if tgt is not None else ""

    @property
    def has_fresh_dojo_npc(self) -> bool:
        """True when the current NPC name was freshly confirmed on a Dojo screen."""
        return bool(self._npc_from_dojo_fresh and self._current_npc_name)

    @property
    def active_deck_map_code(self) -> str:
        """Stage code resolved on the last DECK_SELECT (minimap > Dojo NPC > last battle map)."""
        return self._active_deck_map_code

    @property
    def current_npc_target(self) -> Optional[NpcTarget]:
        if self._npc_targets and 0 <= self._npc_target_idx < len(self._npc_targets):
            return self._npc_targets[self._npc_target_idx]
        if self._pending_start_npc is not None:
            return self._pending_start_npc
        return None

    def _matches_target_name(self, detected_name: str, target_name: str) -> bool:
        if not detected_name or not target_name:
            return False
        dn_raw = detected_name.strip()
        tn_raw = target_name.strip()
        dn_resolved = self._stage_catalog.resolve_npc_query(dn_raw)
        tn_resolved = self._stage_catalog.resolve_npc_query(tn_raw)
        if dn_resolved is not None and tn_resolved is not None:
            return dn_resolved.lower() == tn_resolved.lower()
        dn_canon = (dn_resolved or self._stage_catalog.normalize_npc_name(dn_raw)).lower()
        tn_canon = (tn_resolved or self._stage_catalog.normalize_npc_name(tn_raw)).lower()
        dn_low = dn_raw.lower()
        tn_low = tn_raw.lower()
        return (
            dn_canon == tn_canon
            or tn_canon in dn_canon
            or dn_low == tn_low
            or tn_low in dn_low
        )

    def _clear_find_name_scan_history(self) -> None:
        self._find_name_rel_row = 0
        self._find_name_anchors.clear()
        self._find_name_visited_rows.clear()
        self._bracket_target_row = None
        self._bracket_target_name = ""
        self._bracket_span_label = ""

    def _reset_list_nav(self) -> None:
        self._list_nav_mode = ""
        self._list_step_pending = False
        self._list_step_dir = ""
        self._list_step_ref_sig = None
        self._list_step_ref_name = ""
        self._list_step_retries = 0
        self._list_name_wait_until_ms = 0
        self._find_name_dir = "DOWN"
        self._find_name_verified_pass = False
        self._find_name_saw_any_name = False
        self._clear_find_name_scan_history()
        self._force_positional_index = False

    def reset(self) -> None:
        """Reset transient menu navigation state on PAUSE / emergency stop (preserves stats)."""
        self._reset_list_nav()
        self._entering_npc_from_list = False
        self._left_list_after_enter = False
        self._enter_list_sent_ms = 0
        self._result_enter_ms = None
        self._post_static_ref = None
        self._post_static_since_ms = None
        self._last_action_ms = 0
        self._action_lock_ms = 0
        self._action_lock_screen = MenuScreen.NONE
        self._npc_from_dojo_fresh = False

    def reset_session(self) -> None:
        """Reset all counters and schedule cursors for a brand-new run."""
        self.reset()
        self.stats = SessionStats()
        self.session_completed = False
        self._level_idx = 0
        self._npc_target_idx = 0
        self._post_action = PostBattleAction.REMATCH
        self._in_battle = False
        self._match_outcome_recorded = False
        self._post_battle_pending = False
        self._climbing_to_unlock = False
        self._pending_level_switch = False
        self._pending_start_npc = self.config.start_npc if not self._npc_targets else None
        self._confirmed_on_target_npc = self._initial_npc_confirmed()
        self._want_next_sequential_npc = False
        self._want_wrap_to_top = False
        self._known_list_idx = None
        self._known_list_max_idx = None
        self._consecutive_target_skips = 0
        self._open_loop_wraps_without_play = 0
        self._npc_from_dojo_fresh = False
        self._last_battle_map_code = ""
        self._active_deck_slot = 0
        self._active_deck_map_code = ""

    def observe_battle(self, packet: TableturfStatePacket) -> None:
        """Notify automator that the C99 battle FSM is actively playing a match."""
        if packet.game_phase in (GamePhase.MULLIGAN, GamePhase.TURN_HAND, GamePhase.TURN_BOARD):
            if not self._in_battle:
                self._in_battle = True
                self._match_outcome_recorded = False
                self._post_battle_pending = False
                self._result_enter_ms = None
                self._post_static_ref = None
                self._post_static_since_ms = None
                self._consecutive_target_skips = 0
                self._open_loop_wraps_without_play = 0
                self._reset_list_nav()

    def observe_battle_map(self, map_code: str) -> None:
        """Record the confirmed stage code observed during battle (for REMATCH fallback)."""
        cleaned = map_code.strip()
        if not cleaned:
            return
        st = self._stage_catalog.resolve_stage_name(cleaned)
        self._last_battle_map_code = st.code_name if st is not None else cleaned

    # ------------------------------------------------------------------
    # Post-battle decision & schedule advancement
    # ------------------------------------------------------------------

    def _global_limit_reached(self) -> bool:
        if self.config.max_battles <= 0:
            return False
        g_prog, _ = self.stats.progress_for(self.config.count_mode)
        return g_prog >= self.config.max_battles

    def _advance_schedule_after_stage(self) -> PostBattleAction:
        """Advance to next level on same NPC, next NPC, or STOP once a stage finishes."""
        self.stats.stage_battles = 0
        self.stats.stage_wins = 0
        self._climbing_to_unlock = False

        # 1. More levels configured on the SAME NPC? -> Stay on NPC_LEVEL_SELECT & switch level!
        if self._level_idx + 1 < len(self._levels):
            self._level_idx += 1
            self._log(
                f"Stage done -> switching SAME NPC to Lv.{self.current_target_level}"
            )
            return PostBattleAction.SWITCH_LEVEL

        # Finished all levels for this NPC
        self.stats.npcs_completed += 1

        # 2. Explicit NPC target list: advance to next target (or loop)
        if self._npc_targets:
            if self._npc_target_idx + 1 < len(self._npc_targets):
                self._npc_target_idx += 1
                self._level_idx = 0
                self._confirmed_on_target_npc = False
                self._log(
                    f"NPC done -> switching to target {self.current_npc_target.label} "
                    f"Lv.{self.current_target_level}"
                )
                return PostBattleAction.SWITCH_NPC
            if self.config.npc_mode == NpcMode.AUTO_SWITCH and self.config.loop_npcs:
                self._npc_target_idx = 0
                self._level_idx = 0
                self._confirmed_on_target_npc = False
                self._log(
                    f"NPC list cycle complete -> looping to {self.current_npc_target.label}"
                )
                return PostBattleAction.SWITCH_NPC
            self._log("All configured NPC targets & levels completed -> STOP")
            return PostBattleAction.STOP

        # 3. Open-ended AUTO_SWITCH mode: exit to NPC_LIST and step DOWN 1 row
        if self.config.npc_mode == NpcMode.AUTO_SWITCH:
            self._level_idx = 0
            self._confirmed_on_target_npc = False
            self._want_next_sequential_npc = True
            self._log("NPC done -> returning to NPC_LIST for next opponent")
            return PostBattleAction.SWITCH_NPC

        # 4. Fixed single NPC (no explicit next NPC) finished its level sequence -> STOP
        self._log("All configured levels completed -> STOP")
        return PostBattleAction.STOP

    def _record_match_result_and_decide(self, outcome: MatchOutcome) -> PostBattleAction:
        """Record match outcome once and decide REMATCH / SWITCH_LEVEL / SWITCH_NPC / STOP."""
        self._match_outcome_recorded = True
        self._in_battle = False
        self.stats.total_battles += 1
        self.stats.last_outcome = outcome

        if outcome == MatchOutcome.WIN:
            self.stats.total_wins += 1
        elif outcome == MatchOutcome.LOSE:
            self.stats.total_losses += 1
        elif outcome == MatchOutcome.DRAW:
            self.stats.total_draws += 1

        if not self._climbing_to_unlock:
            self.stats.stage_battles += 1
            if outcome == MatchOutcome.WIN:
                self.stats.stage_wins += 1

        # 1. Check global battle/win cap first
        if self._global_limit_reached():
            self._log(
                f"Match #{self.stats.total_battles} ({outcome.name}) -> global target "
                f"{self.config.max_battles} {self.config.count_mode.value} reached -> STOP"
            )
            return PostBattleAction.STOP

        # 2. If started mid-battle on an unconfirmed specific target NPC, cancel & go find it
        if not self._confirmed_on_target_npc and self.current_npc_target is not None:
            self.stats.stage_battles = 0
            self.stats.stage_wins = 0
            self._log(
                f"Match #{self.stats.total_battles} ({outcome.name}) -> switching to "
                f"configured NPC {self.current_npc_target.label}"
            )
            return PostBattleAction.SWITCH_NPC

        # 2b. If level schedule was hot-updated mid-battle on the same NPC, switch difficulty!
        if self._pending_level_switch:
            self._pending_level_switch = False
            self.stats.stage_battles = 0
            self.stats.stage_wins = 0
            self._climbing_to_unlock = False
            self._log(
                f"Match #{self.stats.total_battles} ({outcome.name}) -> hot-updated level, "
                f"switching SAME NPC to Lv.{self.current_target_level}"
            )
            return PostBattleAction.SWITCH_LEVEL

        # 3. If climbing a locked level: on WIN return to NPC_LEVEL_SELECT to check unlock!
        if self._climbing_to_unlock:
            if outcome == MatchOutcome.WIN:
                self._log(
                    f"Climb WIN (#{self.stats.total_battles}) -> checking unlock on NPC_LEVEL_SELECT"
                )
                return PostBattleAction.SWITCH_LEVEL
            self._log(
                f"Climb {outcome.name} (#{self.stats.total_battles}) -> rematching to unlock Lv.{self.current_target_level}"
            )
            return PostBattleAction.REMATCH

        # 4. Check per-stage quota
        stage_quota = self.config.effective_battles_per_stage()
        _, s_prog = self.stats.progress_for(self.config.count_mode)
        if stage_quota > 0 and s_prog >= stage_quota:
            return self._advance_schedule_after_stage()

        self._log(
            f"Match #{self.stats.total_battles} ({outcome.name}) "
            f"[stage {s_prog}/{stage_quota or 'inf'}] -> REMATCH"
        )
        return PostBattleAction.REMATCH

    # ------------------------------------------------------------------
    # Per-Screen Closed-Loop Handlers
    # ------------------------------------------------------------------

    def _step_result_score(
        self, menu_res: MenuDetectionResult, now_ms: int
    ) -> SessionStepResult:
        if menu_res.raw_screen != MenuScreen.RESULT_SCORE:
            return SessionStepResult()
        if self._result_enter_ms is None:
            self._result_enter_ms = now_ms

        ready = menu_res.result_ready and menu_res.stable_frames >= 2
        timed_out = self._elapsed_ms(now_ms, self._result_enter_ms) >= self.config.result_tally_timeout_ms

        if not ready and not timed_out:
            return SessionStepResult()

        recorded_now = MatchOutcome.UNKNOWN
        if not self._match_outcome_recorded:
            self._post_action = self._record_match_result_and_decide(menu_res.match_outcome)
            self._post_battle_pending = True
            recorded_now = menu_res.match_outcome

        if self._cooldown_ready(now_ms, self.config.confirm_cooldown_ms):
            self._tap(btns=Btn.A, now_ms=now_ms, lock_ms=self.config.confirm_cooldown_ms)
            self._post_static_ref = None
            self._post_static_since_ms = None
            return SessionStepResult(
                acted=True,
                recorded_outcome=recorded_now,
                log=self.last_log,
            )
        return SessionStepResult(recorded_outcome=recorded_now)

    def _step_post_battle_waiting(
        self, frame_bgr: np.ndarray, menu_res: MenuDetectionResult, now_ms: int
    ) -> SessionStepResult:
        """Advance EXP bar / Rank Up / Reward screens safely until CONTINUE_DIALOG appears."""
        if (
            menu_res.screen == MenuScreen.POST_BATTLE_PROMPT
            and menu_res.raw_screen == MenuScreen.POST_BATTLE_PROMPT
            and menu_res.stable_frames >= 3
        ):
            if self._cooldown_ready(now_ms, self.config.confirm_cooldown_ms):
                self._tap(btns=Btn.A, now_ms=now_ms, lock_ms=self.config.confirm_cooldown_ms)
                self._post_static_ref = None
                self._post_static_since_ms = None
                return SessionStepResult(
                    acted=True, log=self._log("Post-battle (A) prompt -> press A")
                )
            return SessionStepResult()

        # Guard: if an unrecognized static reward/rank-up modal sits idle (raw_screen == NONE),
        # wait post_battle_static_ms of zero motion before tapping A cautiously.
        if menu_res.raw_screen != MenuScreen.NONE:
            self._post_static_ref = None
            self._post_static_since_ms = None
            return SessionStepResult()

        thumb = cv2.resize(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA
        ).astype(np.float32)
        if self._post_static_ref is None:
            self._post_static_ref = thumb
            self._post_static_since_ms = now_ms
            return SessionStepResult()

        diff = float(np.mean(np.abs(thumb - self._post_static_ref)))
        if diff >= 1.8:
            self._post_static_ref = thumb
            self._post_static_since_ms = now_ms
            return SessionStepResult()

        if (
            self._post_static_since_ms is not None
            and self._elapsed_ms(now_ms, self._post_static_since_ms) >= self.config.post_battle_static_ms
            and self._cooldown_ready(now_ms, self.config.post_battle_fallback_cooldown_ms)
        ):
            self._tap(btns=Btn.A, now_ms=now_ms, lock_ms=self.config.confirm_cooldown_ms)
            self._post_static_ref = None
            self._post_static_since_ms = None
            return SessionStepResult(
                acted=True, log=self._log("Post-battle static modal fallback -> press A")
            )
        return SessionStepResult()

    def _step_continue_dialog(
        self, menu_res: MenuDetectionResult, now_ms: int
    ) -> SessionStepResult:
        if menu_res.raw_screen != MenuScreen.CONTINUE_DIALOG:
            return SessionStepResult()
        self._post_battle_pending = False
        self._result_enter_ms = None
        if menu_res.stable_frames < 3:
            return SessionStepResult()

        want_continue = self._post_action == PostBattleAction.REMATCH
        focus = menu_res.continue_focus

        if want_continue:
            if focus == "continue":
                if self._cooldown_ready(now_ms, self.config.confirm_cooldown_ms):
                    self._tap(btns=Btn.A, now_ms=now_ms, lock_ms=self.config.confirm_cooldown_ms)
                    return SessionStepResult(
                        acted=True, log=self._log("CONTINUE_DIALOG -> confirm '继续！'")
                    )
            elif focus == "cancel":
                if self._cooldown_ready(now_ms, self.config.dpad_cooldown_ms):
                    self._tap(hat=Hat.RIGHT, now_ms=now_ms)
                    return SessionStepResult(
                        acted=True, log=self._log("CONTINUE_DIALOG -> move RIGHT to '继续！'")
                    )
        else:
            # SWITCH_LEVEL, SWITCH_NPC, or STOP -> visually confirm '取消' BEFORE pressing A!
            if focus == "cancel":
                if self._cooldown_ready(now_ms, self.config.confirm_cooldown_ms):
                    self._tap(btns=Btn.A, now_ms=now_ms, lock_ms=self.config.confirm_cooldown_ms)
                    # Keep post-battle waiting active until NPC_LEVEL_SELECT / NPC_LIST arrives so
                    # any unlock-level / sleeve popup after returning to the Dojo table is handled.
                    self._post_battle_pending = True
                    self._post_static_ref = None
                    self._post_static_since_ms = None
                    return SessionStepResult(
                        acted=True,
                        log=self._log(
                            f"CONTINUE_DIALOG -> confirm '取消' ({self._post_action.value})"
                        ),
                    )
            elif focus == "continue":
                if self._cooldown_ready(now_ms, self.config.dpad_cooldown_ms):
                    self._tap(hat=Hat.LEFT, now_ms=now_ms)
                    return SessionStepResult(
                        acted=True, log=self._log("CONTINUE_DIALOG -> move LEFT to '取消'")
                    )
        return SessionStepResult()

    def _step_npc_dialog(
        self, menu_res: MenuDetectionResult, now_ms: int
    ) -> SessionStepResult:
        if menu_res.raw_screen != MenuScreen.NPC_DIALOG:
            return SessionStepResult()
        if menu_res.stable_frames < 2:
            return SessionStepResult()
        if self._cooldown_ready(now_ms, self.config.dialog_cooldown_ms):
            self._tap(btns=Btn.A, now_ms=now_ms)
            return SessionStepResult(
                acted=True, log=self._log("NPC_DIALOG -> advance dialogue (A)")
            )
        return SessionStepResult()

    def _step_npc_level_select(
        self, menu_res: MenuDetectionResult, now_ms: int
    ) -> SessionStepResult:
        # Guard against debounce-out fade frames where MenuDetector strips screen details
        if menu_res.raw_screen != MenuScreen.NPC_LEVEL_SELECT:
            return SessionStepResult()
        self._entering_npc_from_list = False
        self._left_list_after_enter = False
        self._post_battle_pending = False
        self._pending_level_switch = False
        self._result_enter_ms = None
        if menu_res.stable_frames < 3:
            return SessionStepResult()

        if menu_res.npc_name and not self._entering_npc_from_list:
            self._current_npc_name = menu_res.npc_name
            self._npc_from_dojo_fresh = True

        # 1. Session finished? Pause cleanly right here!
        if self._post_action == PostBattleAction.STOP or self._global_limit_reached():
            self.session_completed = True
            msg = self._log(self.format_summary("Session complete on NPC_LEVEL_SELECT"))
            return SessionStepResult(should_pause=True, session_completed=True, log=msg)

        # 2. Check if we need to exit to NPC_LIST to pick a different NPC
        need_exit_to_list = False
        if self._post_action == PostBattleAction.SWITCH_NPC:
            need_exit_to_list = True
        elif not self._confirmed_on_target_npc and self.current_npc_target is not None:
            tgt = self.current_npc_target
            if tgt.name and self._matches_target_name(menu_res.npc_name, tgt.name):
                self._confirmed_on_target_npc = True
                self._pending_start_npc = None
                self._log(f"Confirmed already on target NPC '{menu_res.npc_name}'")
            else:
                need_exit_to_list = True

        if need_exit_to_list:
            if self._cooldown_ready(now_ms, self.config.back_cooldown_ms):
                self._tap(btns=Btn.B, now_ms=now_ms, lock_ms=self.config.back_cooldown_ms)
                return SessionStepResult(
                    acted=True, log=self._log("NPC_LEVEL_SELECT -> press B to return to NPC_LIST")
                )
            return SessionStepResult()

        # 3. Determine desired level vs max_unlocked_level (require valid readout 1..3)
        if menu_res.max_unlocked_level not in (1, 2, 3):
            return SessionStepResult()
        cur_lv = menu_res.npc_level
        max_lv = menu_res.max_unlocked_level
        target_lv = self.current_target_level

        if target_lv == 0:
            desired_lv = cur_lv if cur_lv in (1, 2, 3) else 1
            self._climbing_to_unlock = False
        elif target_lv <= max_lv:
            desired_lv = target_lv
            self._climbing_to_unlock = False
        else:
            # Target level is currently LOCKED on this NPC!
            pol = self.config.locked_level_policy
            if pol == LockedLevelPolicy.CLIMB:
                desired_lv = max_lv
                self._climbing_to_unlock = True
            elif pol == LockedLevelPolicy.CLAMP:
                desired_lv = max_lv
                self._climbing_to_unlock = False
            else:  # LockedLevelPolicy.SKIP
                self._log(
                    f"Lv.{target_lv} locked (max unlocked Lv.{max_lv}) -> skipping per policy"
                )
                self._post_action = self._advance_schedule_after_stage()
                if self._post_action == PostBattleAction.STOP:
                    self.session_completed = True
                    return SessionStepResult(
                        should_pause=True,
                        session_completed=True,
                        log=self._log(self.format_summary("No remaining unlocked targets")),
                    )
                if self._post_action == PostBattleAction.SWITCH_NPC and self._npc_targets:
                    self._consecutive_target_skips += 1
                    if self._consecutive_target_skips >= len(self._npc_targets):
                        self.session_completed = True
                        return SessionStepResult(
                            should_pause=True,
                            session_completed=True,
                            log=self._log(
                                self.format_summary("No playable unlocked NPC targets remain")
                            ),
                        )
                if self._post_action == PostBattleAction.SWITCH_NPC:
                    if self._cooldown_ready(now_ms, self.config.back_cooldown_ms):
                        self._tap(btns=Btn.B, now_ms=now_ms, lock_ms=self.config.back_cooldown_ms)
                        return SessionStepResult(acted=True, log=self.last_log)
                return SessionStepResult()

        # 4. Closed-loop align level bar -> desired_lv -> DOWN to '开始对战!' -> A
        if cur_lv in (1, 2, 3) and cur_lv != desired_lv:
            if menu_res.level_focus != "level_bar":
                if self._cooldown_ready(now_ms, self.config.dpad_cooldown_ms):
                    self._tap(hat=Hat.UP, now_ms=now_ms)
                    return SessionStepResult(
                        acted=True,
                        log=self._log("NPC_LEVEL_SELECT -> move UP to level bar"),
                    )
                return SessionStepResult()

            if self._cooldown_ready(now_ms, self.config.dpad_cooldown_ms):
                hat = Hat.RIGHT if desired_lv > cur_lv else Hat.LEFT
                dir_txt = "RIGHT" if desired_lv > cur_lv else "LEFT"
                self._tap(hat=hat, now_ms=now_ms)
                return SessionStepResult(
                    acted=True,
                    log=self._log(
                        f"NPC_LEVEL_SELECT -> Lv.{cur_lv} -> Lv.{desired_lv} ({dir_txt})"
                    ),
                )
            return SessionStepResult()

        # Level aligned -> move focus to '开始对战!' and press A
        if menu_res.level_focus != "start_btn":
            if self._cooldown_ready(now_ms, self.config.dpad_cooldown_ms):
                self._tap(hat=Hat.DOWN, now_ms=now_ms)
                return SessionStepResult(
                    acted=True,
                    log=self._log(
                        f"NPC_LEVEL_SELECT -> Lv.{desired_lv} ready, move DOWN to '开始对战!'"
                    ),
                )
            return SessionStepResult()

        if self._cooldown_ready(now_ms, self.config.confirm_cooldown_ms):
            self._tap(btns=Btn.A, now_ms=now_ms, lock_ms=self.config.confirm_cooldown_ms)
            self._post_action = PostBattleAction.REMATCH
            self._consecutive_target_skips = 0
            self._open_loop_wraps_without_play = 0
            climb_tag = " [climbing]" if self._climbing_to_unlock else ""
            return SessionStepResult(
                acted=True,
                log=self._log(
                    f"NPC_LEVEL_SELECT -> start battle (Lv.{desired_lv}{climb_tag})"
                ),
            )
        return SessionStepResult()

    def _begin_list_step(
        self,
        direction: str,
        sig: Optional[np.ndarray],
        now_ms: int,
        ref_npc_name: str = "",
    ) -> SessionStepResult:
        hat = Hat.UP if direction == "UP" else Hat.DOWN
        self._list_step_pending = True
        self._list_step_dir = direction
        self._list_step_ref_sig = sig.copy() if sig is not None else None
        self._list_step_ref_name = (
            self._stage_catalog.normalize_npc_name(ref_npc_name) if ref_npc_name else ""
        )
        self._list_step_sent_ms = now_ms
        self._list_step_retries = 0
        self._tap(hat=hat, now_ms=now_ms)
        return SessionStepResult(
            acted=True, log=self._log(f"NPC_LIST [{self._list_nav_mode}] -> step {direction}")
        )

    def _resolve_bracketed_target(
        self, tgt_ord: int, max_gap_span: int = 4
    ) -> Optional[Tuple[int, int, int]]:
        """Infer exact row of an unrecognized NPC strictly bracketed by two catalog anchors."""
        lefts = sorted(
            ((r, o) for r, o in self._find_name_anchors.items() if o < tgt_ord),
            key=lambda item: item[0],
            reverse=True,
        )
        rights = sorted(
            ((r, o) for r, o in self._find_name_anchors.items() if o > tgt_ord),
            key=lambda item: item[0],
        )
        best: Optional[Tuple[int, int, int, int]] = None
        for r_l, o_l in lefts:
            if (tgt_ord - o_l) >= max_gap_span:
                continue
            for r_r, o_r in rights:
                if r_r <= r_l:
                    continue
                span = r_r - r_l
                if span > max_gap_span:
                    break
                if (o_r - o_l) != span:
                    continue
                if not all(
                    r in self._find_name_visited_rows for r in range(r_l + 1, r_r)
                ):
                    continue
                conflict = False
                for r_mid in range(r_l + 1, r_r):
                    seen_o = self._find_name_anchors.get(r_mid)
                    if (
                        seen_o is not None
                        and o_l < seen_o < o_r
                        and seen_o != (o_l + (r_mid - r_l))
                    ):
                        conflict = True
                        break
                if conflict:
                    continue
                if best is None or span < best[0]:
                    best = (span, r_l + (tgt_ord - o_l), o_l, o_r)
        if best is None:
            return None
        return best[1], best[2], best[3]

    def _start_bracket_return_if_ready(
        self, tgt: NpcTarget
    ) -> Optional[SessionStepResult]:
        if not tgt.name:
            return None
        tgt_ord = self._stage_catalog.npc_catalog_index(tgt.name)
        if tgt_ord is None:
            return None
        bracket = self._resolve_bracketed_target(tgt_ord)
        if bracket is None:
            return None
        r_tgt, o_l, o_r = bracket
        self._bracket_target_row = r_tgt
        self._bracket_target_name = tgt.name
        self._bracket_span_label = f"between #{o_l}..#{o_r}"
        self._list_nav_mode = "TO_BRACKET_ROW"
        self._log(
            f"NPC_LIST -> bracket-inferred {tgt.label} {self._bracket_span_label} "
            f"(row delta {r_tgt - self._find_name_rel_row:+d})"
        )
        return SessionStepResult()

    def _enter_current_list_npc(
        self,
        menu_res: MenuDetectionResult,
        now_ms: int,
        *,
        inferred_name: str = "",
        inferred_reason: str = "",
    ) -> SessionStepResult:
        if not self._cooldown_ready(now_ms, self.config.confirm_cooldown_ms):
            return SessionStepResult()
        self._tap(btns=Btn.A, now_ms=now_ms, lock_ms=self.config.confirm_cooldown_ms)
        self._entering_npc_from_list = True
        self._left_list_after_enter = False
        self._enter_list_sent_ms = now_ms
        self._confirmed_on_target_npc = True
        self._pending_start_npc = None
        self._want_next_sequential_npc = False
        self._want_wrap_to_top = False
        self._post_action = PostBattleAction.REMATCH
        resolved_name = inferred_name or menu_res.npc_name
        who = resolved_name or (f"#{self._known_list_idx}" if self._known_list_idx else "current")
        note = f" [{inferred_reason}]" if inferred_reason else ""
        self._reset_list_nav()
        self._current_npc_name = resolved_name
        self._npc_from_dojo_fresh = bool(resolved_name)
        self._last_battle_map_code = ""
        return SessionStepResult(
            acted=True, log=self._log(f"NPC_LIST -> enter opponent {who}{note} (A)")
        )

    def _skip_unavailable_target(
        self, target_label: str, reason: str
    ) -> SessionStepResult:
        """Advance past an unavailable/missing/unmet NPC target, or pause cleanly if none remain."""
        self._reset_list_nav()
        if not self._npc_targets:
            self.session_completed = True
            msg = self._log(f"Target NPC '{target_label}' {reason} -> PAUSED")
            return SessionStepResult(should_pause=True, session_completed=True, log=msg)

        self._consecutive_target_skips += 1
        if self._consecutive_target_skips >= len(self._npc_targets):
            self.session_completed = True
            msg = self._log(
                f"All {len(self._npc_targets)} configured NPC target(s) unavailable "
                f"(last: '{target_label}' {reason}) -> PAUSED"
            )
            return SessionStepResult(should_pause=True, session_completed=True, log=msg)

        if self._npc_target_idx + 1 < len(self._npc_targets):
            self._npc_target_idx += 1
            self._level_idx = 0
            self._confirmed_on_target_npc = False
            self._log(
                f"NPC_LIST -> '{target_label}' {reason} -> skipping to {self.current_npc_target.label}"
            )
            return SessionStepResult()

        if (
            self.config.npc_mode == NpcMode.AUTO_SWITCH
            and self.config.loop_npcs
            and len(self._npc_targets) > 1
        ):
            self._npc_target_idx = 0
            self._level_idx = 0
            self._confirmed_on_target_npc = False
            self._log(
                f"NPC_LIST -> '{target_label}' {reason} -> looping to {self.current_npc_target.label}"
            )
            return SessionStepResult()

        self.session_completed = True
        msg = self._log(
            f"Target NPC '{target_label}' {reason} (end of target list) -> PAUSED"
        )
        return SessionStepResult(should_pause=True, session_completed=True, log=msg)

    def _handle_bounced_unmet_npc(
        self, menu_res: MenuDetectionResult, now_ms: int
    ) -> SessionStepResult:
        """Handle returning to NPC_LIST after pressing A (Dojo staff 'unmet/locked NPC' rejection)."""
        who = (
            menu_res.npc_name
            or self._current_npc_name
            or (f"#{self._known_list_idx}" if self._known_list_idx else "current NPC")
        )
        self._entering_npc_from_list = False
        self._left_list_after_enter = False
        self._reset_list_nav()

        # 1. Explicit NPC target list: advance to next target (or loop/stop)
        if self._npc_targets:
            return self._skip_unavailable_target(who, "is locked/unmet")

        # 2. Open-ended AUTO_SWITCH: immediately step DOWN past this unmet NPC!
        if self.config.npc_mode == NpcMode.AUTO_SWITCH:
            self._level_idx = 0
            self._confirmed_on_target_npc = False
            self._want_next_sequential_npc = True
            self._list_nav_mode = "STEP_NEXT"
            self._log(f"NPC_LIST -> '{who}' is locked/unmet -> skipping to next opponent")
            return self._begin_list_step(
                "DOWN", menu_res.list_panel_sig, now_ms, menu_res.npc_name
            )

        # 3. Single FIXED/REMATCH target is unmet -> pause cleanly rather than looping forever
        self.session_completed = True
        msg = self._log(f"Selected NPC '{who}' is locked/unmet in Dojo -> PAUSED")
        return SessionStepResult(should_pause=True, session_completed=True, log=msg)

    def _step_npc_list(
        self, menu_res: MenuDetectionResult, now_ms: int
    ) -> SessionStepResult:
        if menu_res.raw_screen != MenuScreen.NPC_LIST or menu_res.list_panel_sig is None:
            return SessionStepResult()
        self._post_battle_pending = False
        self._result_enter_ms = None
        if menu_res.stable_frames < 4:
            return SessionStepResult()

        if menu_res.npc_name and not self._entering_npc_from_list:
            self._current_npc_name = menu_res.npc_name
            self._npc_from_dojo_fresh = True

        # 0. Check if we just pressed A to enter an NPC from NPC_LIST
        if self._entering_npc_from_list:
            if self._left_list_after_enter:
                if not self._cooldown_ready(now_ms, self.config.dpad_cooldown_ms):
                    return SessionStepResult()
                # Left NPC_LIST (e.g. '员工' unmet-NPC dialog) and bounced right back!
                return self._handle_bounced_unmet_npc(menu_res, now_ms)
            # Still fading out of NPC_LIST after pressing A; retry only if A was dropped (>2.5s)
            if self._elapsed_ms(now_ms, self._enter_list_sent_ms) < 2500:
                return SessionStepResult()
            self._entering_npc_from_list = False
            self._left_list_after_enter = False

        # 1. Session finished?
        if self._post_action == PostBattleAction.STOP or self._global_limit_reached():
            self.session_completed = True
            msg = self._log(self.format_summary("Session complete on NPC_LIST"))
            return SessionStepResult(should_pause=True, session_completed=True, log=msg)

        # 2. Wait for an in-flight UP/DOWN step to confirm visually via panel diff / header / name
        if self._list_step_pending:
            diff = panel_signature_diff(menu_res.list_panel_sig, self._list_step_ref_sig)
            hdr_diff = panel_header_top_diff(menu_res.list_panel_sig, self._list_step_ref_sig)
            cur_name = (
                self._stage_catalog.normalize_npc_name(menu_res.npc_name)
                if menu_res.npc_name
                else ""
            )
            name_changed = bool(
                cur_name and self._list_step_ref_name and cur_name != self._list_step_ref_name
            )
            if diff >= 2.0 or hdr_diff >= 18.0 or name_changed:
                # Visually confirmed the list cursor moved!
                if self._known_list_idx is not None:
                    if self._list_step_dir == "DOWN":
                        self._known_list_idx += 1
                    elif self._list_step_dir == "UP":
                        self._known_list_idx = max(1, self._known_list_idx - 1)
                if self._list_nav_mode in ("FIND_NAME", "TO_BRACKET_ROW"):
                    if self._list_step_dir == "DOWN":
                        self._find_name_rel_row += 1
                    elif self._list_step_dir == "UP":
                        self._find_name_rel_row -= 1
                self._list_step_pending = False
                self._list_settled_until_ms = now_ms + self.config.list_step_settle_ms
                self._list_name_wait_until_ms = self._list_settled_until_ms + 250
                if self._list_nav_mode == "STEP_NEXT" and self._list_step_dir == "DOWN":
                    # Single sequential step succeeded -> enter this next NPC after settle!
                    self._want_next_sequential_npc = False
                    self._list_nav_mode = "ENTER_READY"
                return SessionStepResult()

            if self._elapsed_ms(now_ms, self._list_step_sent_ms) < self.config.list_step_timeout_ms:
                return SessionStepResult()

            # No visual change within timeout -> retry once to rule out a dropped HID tap
            if self._list_step_retries == 0:
                self._list_step_retries = 1
                self._list_step_sent_ms = now_ms
                hat = Hat.UP if self._list_step_dir == "UP" else Hat.DOWN
                self._tap(hat=hat, now_ms=now_ms)
                return SessionStepResult(
                    acted=True,
                    log=self._log(f"NPC_LIST -> retry {self._list_step_dir} (boundary check)"),
                )

            # Confirmed boundary (TOP on UP, BOTTOM on DOWN)!
            hit_dir = self._list_step_dir
            self._list_step_pending = False
            if hit_dir == "UP":
                self._known_list_idx = 1
                self._log("NPC_LIST -> confirmed TOP of list (#1)")
                if self._want_wrap_to_top:
                    self._want_wrap_to_top = False
                    self._list_nav_mode = "ENTER_READY"
                    return SessionStepResult()
                # Transition from TO_TOP to actual target search
                tgt = self.current_npc_target
                if self._list_nav_mode == "TO_BRACKET_ROW":
                    if (
                        tgt is not None
                        and tgt.name
                        and self._bracket_target_row is not None
                        and self._find_name_rel_row == self._bracket_target_row
                    ):
                        return SessionStepResult()
                    self._clear_find_name_scan_history()
                    self._list_nav_mode = "FIND_NAME"
                    self._find_name_dir = "DOWN"
                    self._find_name_verified_pass = True
                    self._find_name_saw_any_name = bool(menu_res.npc_name)
                    return SessionStepResult()
                if tgt is not None and tgt.name and not self._force_positional_index:
                    if self._matches_target_name(menu_res.npc_name, tgt.name):
                        self._list_nav_mode = "ENTER_READY"
                    elif self._list_nav_mode == "FIND_NAME":
                        if menu_res.npc_name:
                            self._find_name_saw_any_name = True
                        self._find_name_visited_rows.add(self._find_name_rel_row)
                        cur_ord = (
                            self._stage_catalog.npc_catalog_index(menu_res.npc_name)
                            if menu_res.npc_name
                            else None
                        )
                        if cur_ord is not None:
                            self._find_name_anchors[self._find_name_rel_row] = cur_ord
                        br = self._start_bracket_return_if_ready(tgt)
                        if br is not None:
                            return br
                        if self._find_name_verified_pass:
                            return self._skip_unavailable_target(tgt.label, "not found in Dojo list")
                        self._clear_find_name_scan_history()
                        self._list_nav_mode = "FIND_NAME"
                        self._find_name_dir = "DOWN"
                        self._find_name_verified_pass = True
                        self._find_name_saw_any_name = bool(menu_res.npc_name)
                    else:
                        self._clear_find_name_scan_history()
                        self._list_nav_mode = "FIND_NAME"
                        self._find_name_dir = "DOWN"
                        self._find_name_verified_pass = True
                        self._find_name_saw_any_name = bool(menu_res.npc_name)
                elif tgt is not None and tgt.index is not None:
                    self._list_nav_mode = "TO_INDEX"
                else:
                    self._list_nav_mode = "ENTER_READY"
                return SessionStepResult()
            else:
                # Hit BOTTOM of list!
                if self._known_list_idx is not None:
                    self._known_list_max_idx = self._known_list_idx
                if self._list_nav_mode == "STEP_NEXT":
                    if self.config.loop_npcs and not self._global_limit_reached():
                        self._open_loop_wraps_without_play += 1
                        if self._open_loop_wraps_without_play >= 2:
                            self.session_completed = True
                            msg = self._log(
                                self.format_summary("No playable NPCs found across full Dojo list")
                            )
                            return SessionStepResult(
                                should_pause=True, session_completed=True, log=msg
                            )
                        self._want_next_sequential_npc = False
                        self._want_wrap_to_top = True
                        self._list_nav_mode = "TO_TOP"
                        self._log("NPC_LIST -> reached bottom, looping back to top (#1)")
                        return SessionStepResult()
                    self.session_completed = True
                    msg = self._log(self.format_summary("Reached end of unlocked NPC list"))
                    return SessionStepResult(should_pause=True, session_completed=True, log=msg)
                elif self._list_nav_mode == "TO_BRACKET_ROW":
                    tgt = self.current_npc_target
                    if (
                        tgt is not None
                        and tgt.name
                        and self._bracket_target_row is not None
                        and self._find_name_rel_row == self._bracket_target_row
                    ):
                        return SessionStepResult()
                    if not self._find_name_verified_pass:
                        self._clear_find_name_scan_history()
                        self._list_nav_mode = "TO_TOP"
                        return SessionStepResult()
                    tlabel = tgt.label if tgt is not None else "?"
                    return self._skip_unavailable_target(tlabel, "not found in Dojo list")
                elif self._list_nav_mode == "FIND_NAME":
                    if menu_res.npc_name:
                        self._find_name_saw_any_name = True
                    tgt = self.current_npc_target
                    if (
                        tgt is not None
                        and tgt.name
                        and self._matches_target_name(menu_res.npc_name, tgt.name)
                    ):
                        self._list_nav_mode = "ENTER_READY"
                        return SessionStepResult()
                    self._find_name_visited_rows.add(self._find_name_rel_row)
                    cur_ord = (
                        self._stage_catalog.npc_catalog_index(menu_res.npc_name)
                        if menu_res.npc_name
                        else None
                    )
                    if cur_ord is not None:
                        self._find_name_anchors[self._find_name_rel_row] = cur_ord
                    if tgt is not None:
                        br = self._start_bracket_return_if_ready(tgt)
                        if br is not None:
                            return br
                    if not self._find_name_verified_pass:
                        # Pass 1 did not find target -> return to TOP for full top-to-bottom scan
                        self._clear_find_name_scan_history()
                        self._list_nav_mode = "TO_TOP"
                        return SessionStepResult()
                    if (
                        not self._find_name_saw_any_name
                        and tgt is not None
                        and tgt.index is not None
                    ):
                        # Name recognition returned empty on every row -> fallback to positional index
                        self._force_positional_index = True
                        if self._known_list_idx is not None and tgt.index <= self._known_list_idx:
                            self._list_nav_mode = "TO_INDEX"
                            return SessionStepResult()
                        if len(self._npc_targets) > 1:
                            return self._skip_unavailable_target(
                                tgt.label, f"exceeds unlocked list end (#{self._known_list_idx})"
                            )
                        self._list_nav_mode = "ENTER_READY"
                        return SessionStepResult()
                    tlabel = tgt.label if tgt is not None else "?"
                    return self._skip_unavailable_target(tlabel, "not found in Dojo list")
                elif self._list_nav_mode == "TO_INDEX":
                    tgt = self.current_npc_target
                    if len(self._npc_targets) > 1:
                        tlabel = tgt.label if tgt is not None else "?"
                        reason = (
                            f"exceeds unlocked list end (#{self._known_list_idx})"
                            if self._known_list_idx is not None
                            else "exceeds unlocked list end"
                        )
                        return self._skip_unavailable_target(tlabel, reason)
                    # Single-target fallback: clamp cleanly to last unlocked NPC
                    self._log("NPC_LIST -> reached bottom before target index, entering last NPC")
                    self._list_nav_mode = "ENTER_READY"
                    return SessionStepResult()
                return SessionStepResult()

        # Brief visual settle after a confirmed step so name template matches cleanly
        if now_ms < self._list_settled_until_ms:
            return SessionStepResult()

        # 3. Choose navigation mode if none active yet
        if not self._list_nav_mode:
            if self._want_wrap_to_top:
                self._list_nav_mode = "TO_TOP"
            elif self._want_next_sequential_npc:
                self._list_nav_mode = "STEP_NEXT"
            elif self.current_npc_target is not None:
                tgt = self.current_npc_target
                if tgt.name and not self._force_positional_index:
                    if self._matches_target_name(menu_res.npc_name, tgt.name):
                        self._list_nav_mode = "ENTER_READY"
                    else:
                        cur_ord = self._stage_catalog.npc_catalog_index(menu_res.npc_name)
                        tgt_ord = self._stage_catalog.npc_catalog_index(tgt.name)
                        if tgt_ord == 1:
                            self._list_nav_mode = "TO_TOP"
                        elif cur_ord is not None and tgt_ord is not None:
                            self._clear_find_name_scan_history()
                            self._find_name_visited_rows.add(0)
                            self._find_name_anchors[0] = cur_ord
                            self._list_nav_mode = "FIND_NAME"
                            self._find_name_dir = "DOWN" if tgt_ord > cur_ord else "UP"
                            self._find_name_verified_pass = (
                                self._known_list_idx == 1 and self._find_name_dir == "DOWN"
                            )
                            self._find_name_saw_any_name = True
                        else:
                            self._list_nav_mode = "TO_TOP"
                elif tgt.index is not None:
                    if self._known_list_idx is None or (
                        tgt.index == 1 and self._known_list_idx > 1
                    ):
                        self._list_nav_mode = "TO_TOP"
                    else:
                        self._list_nav_mode = "TO_INDEX"
                else:
                    self._list_nav_mode = "ENTER_READY"
            else:
                self._list_nav_mode = "ENTER_READY"

        # 4. Execute active navigation mode
        if self._list_nav_mode == "ENTER_READY":
            # Fast-skip fully locked NPCs directly on NPC_LIST in open-ended AUTO_SWITCH + SKIP
            if (
                self.config.npc_mode == NpcMode.AUTO_SWITCH
                and not self._npc_targets
                and self.config.locked_level_policy == LockedLevelPolicy.SKIP
                and menu_res.list_max_unlocked_level > 0
                and all(lv > menu_res.list_max_unlocked_level for lv in self._levels if lv > 0)
            ):
                who = menu_res.npc_name or (
                    f"#{self._known_list_idx}" if self._known_list_idx else "NPC"
                )
                self._log(
                    f"NPC_LIST -> skipping {who} (max unlocked Lv.{menu_res.list_max_unlocked_level})"
                )
                self._list_nav_mode = "STEP_NEXT"
                return self._begin_list_step(
                    "DOWN", menu_res.list_panel_sig, now_ms, menu_res.npc_name
                )
            return self._enter_current_list_npc(menu_res, now_ms)

        if self._list_nav_mode == "STEP_NEXT":
            return self._begin_list_step(
                "DOWN", menu_res.list_panel_sig, now_ms, menu_res.npc_name
            )

        if self._list_nav_mode == "TO_TOP":
            if not self._want_wrap_to_top and not self._force_positional_index:
                tgt = self.current_npc_target
                if (
                    tgt is not None
                    and tgt.name
                    and self._matches_target_name(menu_res.npc_name, tgt.name)
                    and self._stage_catalog.npc_catalog_index(tgt.name) == 1
                ):
                    self._known_list_idx = 1
                    return self._enter_current_list_npc(menu_res, now_ms)
            return self._begin_list_step(
                "UP", menu_res.list_panel_sig, now_ms, menu_res.npc_name
            )

        if self._list_nav_mode == "TO_INDEX":
            tgt = self.current_npc_target
            if tgt is None or tgt.index is None or self._known_list_idx is None:
                self._list_nav_mode = "TO_TOP"
                return SessionStepResult()
            if (
                len(self._npc_targets) > 1
                and self._known_list_max_idx is not None
                and tgt.index > self._known_list_max_idx
            ):
                return self._skip_unavailable_target(
                    tgt.label, f"exceeds unlocked list end (#{self._known_list_max_idx})"
                )
            if tgt.index == 1 and self._known_list_idx > 1:
                self._list_nav_mode = "TO_TOP"
                return SessionStepResult()
            if self._known_list_idx == tgt.index:
                return self._enter_current_list_npc(menu_res, now_ms)
            direction = "DOWN" if tgt.index > self._known_list_idx else "UP"
            return self._begin_list_step(
                direction, menu_res.list_panel_sig, now_ms, menu_res.npc_name
            )

        if self._list_nav_mode == "TO_BRACKET_ROW":
            tgt = self.current_npc_target
            if tgt is None or not tgt.name or self._bracket_target_row is None:
                self._clear_find_name_scan_history()
                self._list_nav_mode = "TO_TOP"
                return SessionStepResult()
            if self._matches_target_name(menu_res.npc_name, tgt.name):
                return self._enter_current_list_npc(menu_res, now_ms)
            if self._find_name_rel_row == self._bracket_target_row:
                if not menu_res.npc_name and now_ms < self._list_name_wait_until_ms:
                    return SessionStepResult()
                if self._matches_target_name(menu_res.npc_name, tgt.name):
                    return self._enter_current_list_npc(menu_res, now_ms)
                return self._enter_current_list_npc(
                    menu_res,
                    now_ms,
                    inferred_name=tgt.name,
                    inferred_reason=f"inferred {self._bracket_span_label}",
                )
            direction = "DOWN" if self._bracket_target_row > self._find_name_rel_row else "UP"
            return self._begin_list_step(
                direction, menu_res.list_panel_sig, now_ms, menu_res.npc_name
            )

        if self._list_nav_mode == "FIND_NAME":
            tgt = self.current_npc_target
            if tgt is None or not tgt.name:
                return self._enter_current_list_npc(menu_res, now_ms)
            if menu_res.npc_name:
                self._find_name_saw_any_name = True
            if self._matches_target_name(menu_res.npc_name, tgt.name):
                return self._enter_current_list_npc(menu_res, now_ms)
            if not menu_res.npc_name and now_ms < self._list_name_wait_until_ms:
                return SessionStepResult()
            self._find_name_visited_rows.add(self._find_name_rel_row)
            cur_ord = (
                self._stage_catalog.npc_catalog_index(menu_res.npc_name)
                if menu_res.npc_name
                else None
            )
            if cur_ord is not None:
                self._find_name_anchors[self._find_name_rel_row] = cur_ord
            br = self._start_bracket_return_if_ready(tgt)
            if br is not None:
                return br
            if not self._find_name_verified_pass:
                tgt_ord = self._stage_catalog.npc_catalog_index(tgt.name)
                if cur_ord is not None and tgt_ord is not None:
                    if self._find_name_dir == "DOWN" and cur_ord > tgt_ord:
                        self._clear_find_name_scan_history()
                        self._list_nav_mode = "TO_TOP"
                        return SessionStepResult()
                    if self._find_name_dir == "UP" and cur_ord < tgt_ord:
                        self._clear_find_name_scan_history()
                        self._list_nav_mode = "TO_TOP"
                        return SessionStepResult()
            return self._begin_list_step(
                self._find_name_dir, menu_res.list_panel_sig, now_ms, menu_res.npc_name
            )

        return SessionStepResult()

    def _resolve_deck_select_map(self, menu_res: MenuDetectionResult) -> str:
        """Resolve stage code on DECK_SELECT: live minimap > Dojo NPC > battle map."""
        if menu_res.deck_map_code:
            return menu_res.deck_map_code
        if self._npc_from_dojo_fresh and self._current_npc_name:
            st = self._stage_catalog.resolve_npc_stage(self._current_npc_name)
            if st is not None:
                return st.code_name
        if self._current_npc_name:
            st = self._stage_catalog.resolve_npc_stage(self._current_npc_name)
            if st is not None:
                return st.code_name
        if self._last_battle_map_code:
            return self._last_battle_map_code
        return ""

    def _step_deck_select(
        self, menu_res: MenuDetectionResult, now_ms: int
    ) -> SessionStepResult:
        if menu_res.raw_screen != MenuScreen.DECK_SELECT:
            return SessionStepResult()
        self._post_battle_pending = False
        self._result_enter_ms = None
        if menu_res.stable_frames < 3:
            return SessionStepResult()

        map_code = self._resolve_deck_select_map(menu_res)
        target_deck, deck_name, rule_src = self.config.resolve_deck_for_map(
            map_code,
            catalog=self._stage_catalog,
            npc_name=self._current_npc_name or "",
        )
        self._active_deck_map_code = map_code

        if target_deck <= 0:
            if self._cooldown_ready(now_ms, self.config.confirm_cooldown_ms):
                observed_slot = (
                    (menu_res.deck_page * 16 + menu_res.deck_slot + 1)
                    if (menu_res.deck_page in (0, 1) and 0 <= menu_res.deck_slot <= 15)
                    else 0
                )
                self._active_deck_slot = observed_slot
                self._tap(btns=Btn.A, now_ms=now_ms, lock_ms=self.config.confirm_cooldown_ms)
                map_tag = f" [map={map_code}]" if map_code else ""
                slot_tag = f" #{observed_slot}" if observed_slot > 0 else ""
                return SessionStepResult(
                    acted=True,
                    selected_deck_slot=observed_slot,
                    selected_deck_map=map_code,
                    log=self._log(f"DECK_SELECT -> confirm current deck{slot_tag}{map_tag} (A)"),
                )
            return SessionStepResult()

        clamped = max(1, min(32, target_deck))
        target_page = (clamped - 1) // 16
        target_slot = (clamped - 1) % 16
        tgt_col = target_slot // 8
        tgt_row = target_slot % 8

        # 1. Align page (L / R)
        if menu_res.deck_page in (0, 1) and menu_res.deck_page != target_page:
            if self._cooldown_ready(now_ms, self.config.dpad_cooldown_ms):
                btn = Btn.R if target_page > menu_res.deck_page else Btn.L
                self._tap(btns=btn, now_ms=now_ms)
                return SessionStepResult(
                    acted=True,
                    log=self._log(f"DECK_SELECT -> switch to page {target_page + 1}"),
                )
            return SessionStepResult()

        # 2. Align 2x8 deck cursor visually
        if 0 <= menu_res.deck_slot <= 15:
            cur_col = menu_res.deck_slot // 8
            cur_row = menu_res.deck_slot % 8
            if cur_col != tgt_col:
                if self._cooldown_ready(now_ms, self.config.dpad_cooldown_ms):
                    hat = Hat.RIGHT if tgt_col > cur_col else Hat.LEFT
                    self._tap(hat=hat, now_ms=now_ms)
                    return SessionStepResult(
                        acted=True,
                        log=self._log(f"DECK_SELECT -> align col {cur_col}->{tgt_col}"),
                    )
                return SessionStepResult()
            if cur_row != tgt_row:
                if self._cooldown_ready(now_ms, self.config.dpad_cooldown_ms):
                    hat = Hat.DOWN if tgt_row > cur_row else Hat.UP
                    self._tap(hat=hat, now_ms=now_ms)
                    return SessionStepResult(
                        acted=True,
                        log=self._log(f"DECK_SELECT -> align row {cur_row}->{tgt_row}"),
                    )
                return SessionStepResult()

        # 3. Aligned (or cursor unknown fallback) -> confirm with A
        if self._cooldown_ready(now_ms, self.config.confirm_cooldown_ms):
            self._active_deck_slot = clamped
            self._tap(btns=Btn.A, now_ms=now_ms, lock_ms=self.config.confirm_cooldown_ms)
            map_tag = f" for {map_code}" if map_code else ""
            name_tag = f" ({deck_name})" if deck_name else ""
            return SessionStepResult(
                acted=True,
                selected_deck_slot=clamped,
                selected_deck_map=map_code,
                log=self._log(
                    f"DECK_SELECT -> confirm Deck #{clamped}{name_tag}{map_tag} [{rule_src}] (A)"
                ),
            )
        return SessionStepResult()

    # ------------------------------------------------------------------
    # Public Main Loop Tick
    # ------------------------------------------------------------------

    def step(
        self,
        frame_bgr: np.ndarray,
        packet: TableturfStatePacket,
        menu_res: MenuDetectionResult,
    ) -> SessionStepResult:
        """Advance outer menu automation by one frame when outside active card play."""
        if self.session_completed:
            return SessionStepResult(should_pause=True, session_completed=True)

        if (
            menu_res.screen not in DOJO_LOBBY_SCREENS
            and packet.game_phase in (GamePhase.MULLIGAN, GamePhase.TURN_HAND, GamePhase.TURN_BOARD)
        ):
            self.observe_battle(packet)
            return SessionStepResult()

        if not self._is_queue_empty():
            return SessionStepResult()

        now_ms = self._now_ms()
        screen = menu_res.screen
        if screen != self._last_screen_seen:
            if self._last_screen_seen == MenuScreen.NPC_LIST and screen != MenuScreen.NPC_LIST:
                self._reset_list_nav()
                if self._entering_npc_from_list:
                    self._left_list_after_enter = True
            if self._last_screen_seen == MenuScreen.RESULT_SCORE and screen != MenuScreen.RESULT_SCORE:
                self._result_enter_ms = None
            self._last_screen_seen = screen

        if screen == MenuScreen.RESULT_SCORE or packet.game_phase == GamePhase.RESULT_SKIP:
            if packet.turn_left > 0:
                self._result_enter_ms = None
                return SessionStepResult()
            return self._step_result_score(menu_res, now_ms)

        if screen == MenuScreen.CONTINUE_DIALOG:
            return self._step_continue_dialog(menu_res, now_ms)

        if screen == MenuScreen.NPC_DIALOG:
            return self._step_npc_dialog(menu_res, now_ms)

        if screen == MenuScreen.NPC_LEVEL_SELECT:
            return self._step_npc_level_select(menu_res, now_ms)

        if screen == MenuScreen.NPC_LIST:
            return self._step_npc_list(menu_res, now_ms)

        if screen == MenuScreen.DECK_SELECT:
            return self._step_deck_select(menu_res, now_ms)

        if self._post_battle_pending or screen == MenuScreen.POST_BATTLE_PROMPT:
            return self._step_post_battle_waiting(frame_bgr, menu_res, now_ms)

        return SessionStepResult()

    # ------------------------------------------------------------------
    # HUD & Summary Reporting
    # ------------------------------------------------------------------

    def format_summary(self, prefix: str = "Session Summary") -> str:
        s = self.stats
        return (
            f"{prefix}: battles={s.total_battles} "
            f"(W={s.total_wins} L={s.total_losses} D={s.total_draws}), "
            f"npcs_done={s.npcs_completed}"
        )

    @staticmethod
    def _hud_ascii(text: str, fallback: str = "NPC") -> str:
        """OpenCV cv2.putText only renders ASCII; sanitize non-ASCII names cleanly."""
        if text.isascii():
            return text
        cleaned = "".join(ch for ch in text if 32 <= ord(ch) < 127).strip()
        return cleaned if cleaned else fallback

    def get_hud_status(self, menu_res: Optional[MenuDetectionResult] = None) -> Dict[str, Any]:
        g_prog, s_prog = self.stats.progress_for(self.config.count_mode)
        g_cap = self.config.max_battles
        s_cap = self.config.effective_battles_per_stage()
        unit = "W" if self.config.count_mode == CountMode.WINS else "B"

        g_str = f"{unit}:{g_prog}/{g_cap}" if g_cap > 0 else f"{unit}:{g_prog}"
        s_str = f"Stage:{s_prog}/{s_cap}" if s_cap > 0 else f"Stage:{s_prog}"

        tgt = self.current_npc_target
        if tgt is not None:
            if tgt.index is not None:
                tgt_npc = f"NPC#{tgt.index}"
            else:
                tgt_npc = self._hud_ascii(tgt.name, fallback="named-NPC")
        elif self._known_list_idx is not None:
            tgt_npc = f"NPC#{self._known_list_idx}"
        elif self._current_npc_name:
            tgt_npc = self._hud_ascii(self._current_npc_name, fallback="current")
        else:
            tgt_npc = "current"

        tgt_lv = f"Lv.{self.current_target_level}" if self.current_target_level > 0 else "Lv.cur"
        if self._climbing_to_unlock:
            tgt_lv += "(climb)"

        screen_str = "NONE"
        if menu_res is not None:
            sc = menu_res.screen
            if sc == MenuScreen.NPC_LEVEL_SELECT:
                screen_str = (
                    f"NPC_LVL {menu_res.npc_level}/{menu_res.max_unlocked_level} "
                    f"[{menu_res.level_focus}]"
                )
            elif sc == MenuScreen.CONTINUE_DIALOG:
                screen_str = f"CONTINUE [{menu_res.continue_focus}]"
            elif sc == MenuScreen.NPC_LIST:
                idx_tag = f"#{self._known_list_idx}" if self._known_list_idx else "list"
                screen_str = f"NPC_LIST [{idx_tag}]"
            elif sc == MenuScreen.DECK_SELECT:
                screen_str = f"DECK p{menu_res.deck_page + 1} s{menu_res.deck_slot + 1}"
            elif sc == MenuScreen.RESULT_SCORE:
                screen_str = f"RESULT {menu_res.match_outcome.name} rdy={int(menu_res.result_ready)}"
            else:
                screen_str = sc.name

        deck_tag = f" Deck#{self._active_deck_slot}" if self._active_deck_slot > 0 else ""
        log_ascii = self._hud_ascii(self.last_log, fallback="Menu action in progress...")
        return {
            "mode": self.config.npc_mode.value.upper(),
            "completed": self.session_completed,
            "progress": f"{g_str} {s_str} | W:{self.stats.total_wins} L:{self.stats.total_losses} D:{self.stats.total_draws}",
            "target": f"Target: {tgt_npc} {tgt_lv}{deck_tag} | Next: {self._post_action.value}",
            "screen": screen_str,
            "last_log": log_ascii if self.last_log else "Waiting for menu or match result...",
        }

    def update_config(
        self,
        new_config: SessionConfig,
        *,
        reset_stage_progress: bool = False,
    ) -> Dict[str, Any]:
        """Hot-update session targets, levels, quotas, count_mode, or deck config without losing progress."""
        old_cfg = self.config
        old_levels = list(self._levels)
        old_level_idx = self._level_idx
        old_cur_lv = self.current_target_level
        old_targets = list(self._npc_targets)
        old_start = old_cfg.start_npc

        self.config = new_config
        new_levels = list(new_config.levels) if new_config.levels else [0]
        new_targets = list(new_config.npc_targets)
        npc_changed = (
            (new_targets != old_targets)
            or (new_config.start_npc != old_start)
            or (
                new_config.npc_mode != old_cfg.npc_mode
                and (new_config.npc_mode != NpcMode.REMATCH or old_cfg.npc_mode != NpcMode.REMATCH)
            )
        )
        levels_changed = new_levels != old_levels

        if npc_changed:
            self._npc_targets = new_targets
            self._npc_target_idx = 0
            self._pending_start_npc = new_config.start_npc if not new_targets else None
            self._levels = new_levels
            self._level_idx = 0
            self.stats.stage_battles = 0
            self.stats.stage_wins = 0
            self._climbing_to_unlock = False
            self._pending_level_switch = False
            self._want_next_sequential_npc = False
            self._want_wrap_to_top = False
            self._known_list_max_idx = None
            self._consecutive_target_skips = 0
            self._open_loop_wraps_without_play = 0
            self._reset_list_nav()

            if new_config.npc_mode == NpcMode.REMATCH or self.current_npc_target is None:
                self._confirmed_on_target_npc = True
                if (
                    levels_changed
                    and self.current_target_level != 0
                    and self.current_target_level != old_cur_lv
                ):
                    if self._in_battle:
                        self._pending_level_switch = True
                    else:
                        self._post_action = PostBattleAction.SWITCH_LEVEL
                elif not self._in_battle:
                    self._post_action = PostBattleAction.REMATCH
            else:
                tgt = self.current_npc_target
                matched = False
                if (
                    tgt.name
                    and self._current_npc_name
                    and self._matches_target_name(self._current_npc_name, tgt.name)
                ):
                    matched = True
                elif (
                    (not tgt.name or not self._current_npc_name)
                    and tgt.index is not None
                    and self._known_list_idx is not None
                    and self._known_list_idx == tgt.index
                ):
                    matched = True

                if matched:
                    self._confirmed_on_target_npc = True
                    self._pending_start_npc = None
                    if self.current_target_level > 0 and self.current_target_level != old_cur_lv:
                        if self._in_battle:
                            self._pending_level_switch = True
                        else:
                            self._post_action = PostBattleAction.SWITCH_LEVEL
                    elif not self._in_battle:
                        self._post_action = PostBattleAction.REMATCH
                else:
                    self._confirmed_on_target_npc = False
                    if not self._in_battle:
                        self._post_action = PostBattleAction.SWITCH_NPC

            if self._global_limit_reached():
                self._post_action = PostBattleAction.STOP
            else:
                self.session_completed = False
        elif levels_changed:
            preserve_idx = (
                old_cur_lv != 0
                and len(new_levels) > old_level_idx
                and new_levels[: old_level_idx + 1] == old_levels[: old_level_idx + 1]
            )
            if preserve_idx:
                self._levels = new_levels
                self._level_idx = old_level_idx
            else:
                self._levels = new_levels
                self._level_idx = 0
                self.stats.stage_battles = 0
                self.stats.stage_wins = 0
                self._climbing_to_unlock = False
                if self.current_target_level != 0 and self.current_target_level != old_cur_lv:
                    if self._in_battle:
                        self._pending_level_switch = True
                    else:
                        self._post_action = PostBattleAction.SWITCH_LEVEL

            if self._global_limit_reached():
                self._post_action = PostBattleAction.STOP
            else:
                self.session_completed = False
                if self._post_action == PostBattleAction.STOP:
                    self._post_action = PostBattleAction.REMATCH
        else:
            if reset_stage_progress:
                self.stats.stage_battles = 0
                self.stats.stage_wins = 0
            if self._global_limit_reached():
                self._post_action = PostBattleAction.STOP
            else:
                self.session_completed = False
                if not self._in_battle:
                    stage_quota = self.config.effective_battles_per_stage()
                    _, s_prog = self.stats.progress_for(self.config.count_mode)
                    if stage_quota > 0 and s_prog >= stage_quota:
                        if self._post_action in (PostBattleAction.REMATCH, PostBattleAction.STOP):
                            self._post_action = self._advance_schedule_after_stage()
                    elif self._post_action == PostBattleAction.STOP:
                        self._post_action = PostBattleAction.REMATCH

        tgt_lbl = self.current_npc_target.label if self.current_npc_target else "current"
        self._log(
            f"Hot-updated config -> mode={new_config.npc_mode.value}, npc={tgt_lbl}, "
            f"lv={self.current_target_level or 'cur'}, max={new_config.max_battles or 'inf'} "
            f"{new_config.count_mode.value}, next={self._post_action.value}"
        )
        return {
            "npc_changed": npc_changed,
            "levels_changed": levels_changed,
            "post_action": self._post_action.value,
            "session_completed": self.session_completed,
        }

    def reset_counters(self) -> None:
        """Reset cumulative battle/win/stage counters while keeping current schedule targets."""
        self.stats = SessionStats()
        self.session_completed = False
        self._climbing_to_unlock = False
        self._pending_level_switch = False
        if self._post_action == PostBattleAction.STOP:
            self._post_action = PostBattleAction.REMATCH
        self._log("Hot-reset session counters")

    def get_web_status(self, menu_res: Optional[MenuDetectionResult] = None) -> Dict[str, Any]:
        """Return full UTF-8 session status dictionary for the browser monitoring UI."""
        g_prog, s_prog = self.stats.progress_for(self.config.count_mode)
        g_cap = self.config.max_battles
        s_cap = self.config.effective_battles_per_stage()

        tgt = self.current_npc_target
        screen_name = menu_res.screen.name if menu_res is not None else "NONE"
        screen_detail = ""
        menu_npc_name = ""
        menu_npc_level = 0
        menu_max_unlocked = 0
        if menu_res is not None:
            sc = menu_res.screen
            menu_npc_name = menu_res.npc_name or ""
            menu_npc_level = int(menu_res.npc_level or 0)
            menu_max_unlocked = int(menu_res.max_unlocked_level or 0)
            if sc == MenuScreen.NPC_LEVEL_SELECT:
                screen_detail = (
                    f"Lv.{menu_res.npc_level}/{menu_res.max_unlocked_level} "
                    f"[{menu_res.level_focus}]"
                )
            elif sc == MenuScreen.CONTINUE_DIALOG:
                screen_detail = f"焦点: {menu_res.continue_focus or '-'}"
            elif sc == MenuScreen.NPC_LIST:
                idx_tag = f"#{self._known_list_idx}" if self._known_list_idx else "列表中"
                screen_detail = f"{idx_tag} {menu_npc_name}".strip()
            elif sc == MenuScreen.DECK_SELECT:
                screen_detail = f"P{menu_res.deck_page + 1} S{menu_res.deck_slot + 1}"
            elif sc == MenuScreen.RESULT_SCORE:
                screen_detail = (
                    f"{menu_res.match_outcome.name} (ready={int(menu_res.result_ready)})"
                )
            elif sc != MenuScreen.NONE:
                screen_detail = sc.name

        return {
            "mode": self.config.npc_mode.value,
            "completed": self.session_completed,
            "in_battle": self._in_battle,
            "count_mode": self.config.count_mode.value,
            "max_battles": int(g_cap),
            "battles_per_stage": int(self.config.battles_per_stage),
            "effective_battles_per_stage": int(s_cap),
            "global_progress": int(g_prog),
            "stage_progress": int(s_prog),
            "total_battles": int(self.stats.total_battles),
            "total_wins": int(self.stats.total_wins),
            "total_losses": int(self.stats.total_losses),
            "total_draws": int(self.stats.total_draws),
            "npcs_completed": int(self.stats.npcs_completed),
            "last_outcome": self.stats.last_outcome.name,
            "current_npc_name": self._current_npc_name,
            "current_npc_target": tgt.label if tgt is not None else "",
            "npc_targets": [t.label for t in self._npc_targets],
            "npc_target_idx": int(self._npc_target_idx),
            "levels": list(self._levels),
            "level_idx": int(self._level_idx),
            "current_target_level": int(self.current_target_level),
            "climbing_to_unlock": bool(self._climbing_to_unlock),
            "locked_level_policy": self.config.locked_level_policy.value,
            "loop_npcs": bool(self.config.loop_npcs),
            "post_action": self._post_action.value,
            "active_deck_slot": int(self._active_deck_slot),
            "active_deck_map_code": self._active_deck_map_code,
            "default_deck": int(self.config.deck_slot),
            "map_decks": dict(self.config.map_decks),
            "npc_decks": dict(self.config.npc_decks),
            "screen": screen_name,
            "screen_detail": screen_detail,
            "menu_npc_name": menu_npc_name,
            "menu_npc_level": menu_npc_level,
            "menu_max_unlocked_level": menu_max_unlocked,
            "last_log": self.last_log,
        }
