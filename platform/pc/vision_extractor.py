"""PC Vision Extractor entrypoint (V2-01 & V2-02).

Captures 1920x1080 frames from a capture card, video file, or static image,
runs the lightweight vision pipeline, produces 1016-byte TableturfStatePackets,
optionally renders the debug overlay, and transmits over UART / UDP / file recorder.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Ensure platform/pc is importable when invoked directly as a script
_PC_DIR = Path(__file__).resolve().parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import (
    CURSOR_UNKNOWN,
    PREVIEW_NONE,
    DeckSummary,
    GamePhase,
    TableturfStatePacket,
)
from vision.board_detector import BoardDetectionResult, BoardDetector
from vision.capture_device import list_capture_devices, resolve_capture_source
from vision.config import MapConfig, create_default_config
from vision.debug_overlay import render_debug_overlay
from vision.deck_config import (
    DEFAULT_DECK_CONFIG_PATH,
    DeckMapConfig,
    format_deck_label,
    parse_map_decks_spec,
    parse_npc_decks_spec,
)
from vision.deck_tracker import MatchDeckTracker, sync_tracker_match_context
from vision.hand_detector import HandDetectionResult, HandDetector
from vision.map_detector import MapAutoDetector, discover_map_configs
from vision.match_recorder import MatchAutoRecorder
from vision.menu_detector import (
    DOJO_LOBBY_SCREENS,
    MatchOutcome,
    MenuDetectionResult,
    MenuDetector,
    MenuScreen,
    NpcTemplateLibrary,
)
from vision.phase_detector import PhaseDetector
from vision.preview_tracker import (
    PreviewTracker,
    PreviewTrackResult,
    select_best_clean_reference,
)
from vision.result_npc_recognizer import ResultNpcRecognizer, ResultNpcVoter
from vision.session_automator import (
    CountMode,
    LockedLevelPolicy,
    NpcMode,
    SessionAutomator,
    SessionConfig,
    parse_levels,
    parse_npc_spec,
)
from vision.stage_catalog import StageCatalog, get_default_stage_catalog
from vision.transport import (
    FileRecorderSender,
    MultiSender,
    NullSender,
    PacketSender,
    SerialSender,
    UdpSender,
)
from vision.turn_ocr import TurnOCR
from vision.winrate_stats import WinRateTracker


@dataclass
class DeckSelectContextTracker:
    """Debounces observed DECK_SELECT cursor slots and locks post-A confirmation against bounce."""

    deck_confirmed_this_select: bool = False
    obs_deck_cand: int = 0
    obs_deck_streak: int = 0
    debounce_frames: int = 3

    def update_menu(self, menu_res: MenuDetectionResult) -> Optional[int]:
        if menu_res.screen != MenuScreen.DECK_SELECT:
            self.deck_confirmed_this_select = False
            self.obs_deck_cand = 0
            self.obs_deck_streak = 0
            return None
        if (
            menu_res.raw_screen == MenuScreen.DECK_SELECT
            and menu_res.deck_page in (0, 1)
            and 0 <= menu_res.deck_slot <= 15
        ):
            raw_obs_slot = menu_res.deck_page * 16 + menu_res.deck_slot + 1
            if raw_obs_slot == self.obs_deck_cand:
                self.obs_deck_streak += 1
            else:
                self.obs_deck_cand = raw_obs_slot
                self.obs_deck_streak = 1
        else:
            self.obs_deck_cand = 0
            self.obs_deck_streak = 0
            return None

        if (
            not self.deck_confirmed_this_select
            and self.obs_deck_cand > 0
            and self.obs_deck_streak >= self.debounce_frames
        ):
            return self.obs_deck_cand
        return None

    def confirm(self, selected_slot: int) -> None:
        if selected_slot > 0:
            self.deck_confirmed_this_select = True


@dataclass
class FrameExtractionResult:
    packet: TableturfStatePacket
    board_result: BoardDetectionResult
    hand_result: HandDetectionResult
    preview_result: PreviewTrackResult
    turn_hamming_dist: int
    map_switched: bool = False


class VisionExtractor:
    """End-to-end PC vision recognition pipeline producing TableturfStatePacket."""

    def __init__(
        self,
        config: MapConfig,
        turn_ocr: Optional[TurnOCR] = None,
        map_candidates: Optional[Sequence[MapConfig]] = None,
        enable_unseen_map_extraction: bool = True,
        auto_export_maps_dir: Optional[str | Path] = None,
    ) -> None:
        self.config = config
        self.phase_detector = PhaseDetector(config.phase_anchors)
        self.turn_ocr = turn_ocr if turn_ocr is not None else TurnOCR(config.turn_counter)
        self.hand_detector = HandDetector(config)
        self.board_detector = BoardDetector(config)
        self.deck_tracker = MatchDeckTracker(turn_debounce_frames=3)
        self.preview_tracker = PreviewTracker(config.board, config.wall_mask_array())
        self.map_detector: Optional[MapAutoDetector] = (
            MapAutoDetector(
                map_candidates,
                enable_unseen_extraction=enable_unseen_map_extraction,
                auto_export_dir=auto_export_maps_dir,
            )
            if map_candidates is not None
            and (len(map_candidates) >= 2 or (len(map_candidates) >= 1 and enable_unseen_map_extraction))
            else None
        )
        self._seq_num: int = 0
        self._selected_card_slot: Optional[int] = None
        self._expected_map: Optional[MapConfig] = None

    def set_expected_map(self, cfg: Optional[MapConfig]) -> None:
        """Stage known before battle (DECK_SELECT minimap / Dojo NPC); applied on MULLIGAN frames."""
        self._expected_map = cfg

    def switch_map(self, new_config: MapConfig) -> None:
        """Hot-switch active board geometry & wall_mask to new_config without disrupting UI tracking."""
        self.config = new_config
        self.board_detector = BoardDetector(new_config)
        self.preview_tracker = PreviewTracker(new_config.board, new_config.wall_mask_array())

    def reset(self) -> None:
        self.phase_detector.reset()
        self.hand_detector.reset_latch()
        self.board_detector.reset_match_state()
        self.deck_tracker.reset_match()
        if self.map_detector is not None:
            self.map_detector.reset()
        self._seq_num = 0
        self._selected_card_slot = None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        phase_override: Optional[GamePhase] = None,
        target_slot: Optional[int] = None,
        target_rotation: Optional[int] = None,
    ) -> FrameExtractionResult:
        """Process a single 1920x1080 BGR frame and return a TableturfStatePacket + diagnostics."""
        # Normalize resolution to configured 1080p if needed
        target_w, target_h = self.config.resolution
        if frame_bgr.shape[1] != target_w or frame_bgr.shape[0] != target_h:
            frame_bgr = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        # 1. Global phase & turn_left
        if phase_override is not None:
            raw_phase = phase_override
            phase = phase_override
        else:
            raw_phase = self.phase_detector.detect_raw(frame_bgr)
            # When 6-slot squid cursor anchors are configured, actionable TURN_HAND
            # (normal, Special-active, or Pass-select) always displays the squid cursor,
            # whereas turn-resolution animations do not.
            if (
                raw_phase == GamePhase.TURN_HAND
                and self.config.hand.cursor_squid_anchors
                and (
                    self.hand_detector.detect_cursor_slot(frame_bgr) == CURSOR_UNKNOWN
                    or not self.hand_detector.is_turn_hand_panel_active(frame_bgr)
                )
            ):
                raw_phase = GamePhase.IDLE_OR_LOADING
            phase = self.phase_detector.update_with_raw(raw_phase)
        turn_left, turn_dist = self.turn_ocr.recognize(frame_bgr)

        # 2. Hand cards (2x2 latch), cursor_slot, my_sp, special_active
        hand_res = self.hand_detector.update(frame_bgr, phase=phase, turn_left=turn_left)
        if phase in (GamePhase.MULLIGAN, GamePhase.RESULT_SKIP):
            self._selected_card_slot = None
        elif phase == GamePhase.TURN_HAND and hand_res.cursor_slot in (0, 1, 2, 3):
            self._selected_card_slot = int(hand_res.cursor_slot)

        # 3. 27x27 board & persistent_special lifecycle
        # Freeze clean_board & persistent_special immediately if raw_phase left TURN_HAND
        # OR if Special Attack mode is active (game dims the entire board by ~50L when
        # Special is toggled on, which would otherwise misclassify MY_NORMAL as MY_SPECIAL).
        # Meanwhile, when Special is active in TURN_HAND, capture a dimmed clean snapshot
        # (clean_special_board_lab) so Special Attack TURN_BOARD preview diffing stays exact!
        allow_clean_latch = (
            (phase == GamePhase.TURN_HAND)
            and (raw_phase == GamePhase.TURN_HAND)
            and (hand_res.special_active == 0)
        )
        latch_special_clean = (
            (phase == GamePhase.TURN_HAND)
            and (raw_phase == GamePhase.TURN_HAND)
            and (hand_res.special_active == 1)
        )

        # 2a. The MULLIGAN dialog hides the board, so auto-detection cannot run before the
        # redraw decision; align to the stage already known from the menus instead.
        map_switched = False
        if (
            phase == GamePhase.MULLIGAN
            and self._expected_map is not None
            and self._expected_map.map_name != self.config.map_name
        ):
            self.switch_map(self._expected_map)
            map_switched = True

        # 2b. Automatic map recognition on clean un-dimmed TURN_HAND frames
        if self.map_detector is not None and allow_clean_latch:
            detected_cfg = self.map_detector.update(frame_bgr, self.config.map_name)
            if detected_cfg is not None:
                self.switch_map(detected_cfg)
                map_switched = True

        board_res = self.board_detector.update(
            frame_bgr,
            phase=phase,
            turn_left=turn_left,
            allow_clean_latch=allow_clean_latch,
            latch_special_clean=latch_special_clean,
            special_active=hand_res.special_active,
        )

        # 4. Preview anchor tracking (only active in TURN_BOARD)
        if phase == GamePhase.TURN_BOARD:
            # Auto-pick between normal clean_board and dimmed clean_special_board by excess
            # diff count + clipped Lab sum across non-flame playable cells (immune to >50%
            # EMPTY early/mid-game boards where median lands in identical black EMPTY tiles).
            ref_lab, ref_std = select_best_clean_reference(
                current_board_lab=board_res.raw_lab,
                clean_board_lab=board_res.clean_board_lab,
                clean_special_board_lab=board_res.clean_special_board_lab,
                wall_mask=self.board_detector.wall_mask,
                clean_board_cells=board_res.board,
                persistent_special=board_res.persistent_special,
                diff_threshold=self.config.board.diff_threshold,
                clean_board_std=board_res.clean_board_std,
                clean_special_board_std=board_res.clean_special_board_std,
            )

            # Restrict PreviewTracker to the exact fixed pattern of the selected card slot:
            # Priority 1: explicit target_slot (from C99 AutoPilot FSM during PLACE macro)
            # Priority 2: live white card-name ribbon directly above the selected slot in TURN_BOARD
            # Priority 3: last card slot (0..3) focused in TURN_HAND
            effective_slot = target_slot
            if effective_slot is None:
                ribbon_slot = self.hand_detector.detect_selected_slot_ribbon(frame_bgr)
                if ribbon_slot is not None:
                    effective_slot = ribbon_slot
                    self._selected_card_slot = ribbon_slot
                elif self._selected_card_slot is not None:
                    effective_slot = self._selected_card_slot
            if effective_slot is not None and (
                effective_slot < 0
                or effective_slot >= len(hand_res.hand)
                or not hand_res.hand[effective_slot].valid
            ):
                effective_slot = None

            preview_res = self.preview_tracker.track(
                current_board_lab=board_res.raw_lab,
                clean_board_lab=ref_lab,
                hand=hand_res.hand,
                clean_board_cells=board_res.board,
                persistent_special=board_res.persistent_special,
                target_slot=effective_slot,
                target_rotation=target_rotation,
                current_board_std=board_res.raw_std,
                clean_board_std=ref_std,
                current_board_stripe=board_res.raw_stripe,
            )
        else:
            preview_res = PreviewTrackResult(
                preview_row=PREVIEW_NONE,
                preview_col=PREVIEW_NONE,
            )

        observed_enemy_sp = (
            self.hand_detector.detect_enemy_sp(frame_bgr) if allow_clean_latch else None
        )
        deck_summary = self.deck_tracker.update(
            board=board_res.board,
            hand=hand_res.hand,
            phase=phase,
            turn_left=turn_left,
            hand_latched=hand_res.latched,
            clean_board_ready=allow_clean_latch,
            observed_enemy_sp=observed_enemy_sp,
        )

        self._seq_num = (self._seq_num + 1) & 0xFFFF
        packet = TableturfStatePacket(
            seq_num=self._seq_num,
            game_phase=phase,
            turn_left=turn_left,
            my_sp=hand_res.my_sp,
            special_active=hand_res.special_active,
            cursor_slot=hand_res.cursor_slot,
            board_center_row=self.config.board.center_row,
            board_center_col=self.config.board.center_col,
            preview_row=preview_res.preview_row,
            preview_col=preview_res.preview_col,
            deck_info=deck_summary,
            hand=hand_res.hand,
            board=board_res.board,
        )

        return FrameExtractionResult(
            packet=packet,
            board_result=board_res,
            hand_result=hand_res,
            preview_result=preview_res,
            turn_hamming_dist=turn_dist,
            map_switched=map_switched,
        )


def _build_sender(args: argparse.Namespace) -> PacketSender:
    senders: List[PacketSender] = []
    if args.udp:
        host, port_str = args.udp.rsplit(":", 1)
        senders.append(UdpSender(host=host, port=int(port_str)))
    if args.serial:
        senders.append(SerialSender(port=args.serial, baudrate=args.baud))
    if args.record:
        senders.append(FileRecorderSender(args.record))
    if not senders:
        return NullSender()
    if len(senders) == 1:
        return senders[0]
    return MultiSender(senders)


def should_session_own_tick(
    battle_phase: GamePhase,
    menu_screen: MenuScreen,
    fsm_is_idle: bool,
    post_battle_pending: bool,
) -> bool:
    """Decide whether SessionAutomator owns the current tick instead of the C99 battle FSM.

    Crucially returns False on transient in-match IDLE_OR_LOADING frames (e.g. card-lift or
    turn-resolution animations) so an active battle FSM is NEVER reset mid-turn, while
    always granting ownership on verified Dojo lobby screens (which never occur in battle
    even if PhaseDetector's background anchor momentarily mimics TURN_HAND).
    """
    if menu_screen in DOJO_LOBBY_SCREENS:
        return True
    if battle_phase == GamePhase.RESULT_SKIP:
        return True
    if battle_phase == GamePhase.IDLE_OR_LOADING:
        if menu_screen != MenuScreen.NONE:
            return True
        if fsm_is_idle and post_battle_pending:
            return True
    return False


def resolve_deck_config(
    args: argparse.Namespace,
    catalog: Optional[StageCatalog] = None,
) -> DeckMapConfig:
    """Resolve --deck-config, --deck, and --map-decks into a merged DeckMapConfig."""
    cat = catalog if catalog is not None else get_default_stage_catalog()
    raw_cfg_path = (getattr(args, "deck_config", "") or "").strip()
    if raw_cfg_path.lower() in ("none", "off", "false"):
        base_cfg = DeckMapConfig()
    elif raw_cfg_path:
        base_cfg = DeckMapConfig.load(raw_cfg_path, catalog=cat)
    elif DEFAULT_DECK_CONFIG_PATH.is_file():
        base_cfg = DeckMapConfig.load(DEFAULT_DECK_CONFIG_PATH, catalog=cat)
    else:
        base_cfg = DeckMapConfig()

    cli_deck = max(0, min(32, int(getattr(args, "deck", 0) or 0)))
    raw_map_decks = (getattr(args, "map_decks", "") or "").strip()
    map_override = parse_map_decks_spec(raw_map_decks, catalog=cat) if raw_map_decks else None
    raw_npc_decks = (getattr(args, "npc_decks", "") or "").strip()
    npc_override = parse_npc_decks_spec(raw_npc_decks, catalog=cat) if raw_npc_decks else None
    return base_cfg.merged_with(
        default_deck_override=cli_deck,
        map_decks_override=map_override,
        npc_decks_override=npc_override,
        catalog=cat,
    )


def build_session_config(
    args: argparse.Namespace,
    npc_library: Optional[NpcTemplateLibrary] = None,
    stage_catalog: Optional[StageCatalog] = None,
) -> SessionConfig:
    """Resolve CLI arguments into a validated SessionConfig."""
    levels = parse_levels(getattr(args, "levels", "") or "")
    npc_list_targets = parse_npc_spec(
        getattr(args, "npc_list", "") or "",
        npc_library,
        stage_catalog=stage_catalog,
    )
    single_npc_targets = parse_npc_spec(
        getattr(args, "npc", "") or "",
        npc_library,
        stage_catalog=stage_catalog,
    )

    raw_mode = (getattr(args, "npc_mode", "") or "").strip().lower()
    if raw_mode:
        npc_mode = NpcMode(raw_mode)
    else:
        if npc_list_targets or getattr(args, "loop_npcs", False):
            npc_mode = NpcMode.AUTO_SWITCH
        elif single_npc_targets or len(levels) > 1:
            npc_mode = NpcMode.FIXED
        else:
            npc_mode = NpcMode.REMATCH

    start_npc = None
    npc_targets = list(npc_list_targets)
    if not npc_targets and single_npc_targets:
        if npc_mode == NpcMode.AUTO_SWITCH and len(single_npc_targets) == 1:
            # In open-ended AUTO_SWITCH, `--npc <X>` specifies where to start before stepping onward
            start_npc = single_npc_targets[0]
        else:
            npc_targets = list(single_npc_targets)

    deck_cfg = resolve_deck_config(args, catalog=stage_catalog)

    return SessionConfig(
        npc_mode=npc_mode,
        max_battles=max(0, int(getattr(args, "max_battles", 0))),
        battles_per_stage=max(0, int(getattr(args, "battles_per_stage", 0))),
        count_mode=CountMode(getattr(args, "count_mode", "battles")),
        start_npc=start_npc,
        npc_targets=npc_targets,
        levels=levels,
        locked_level_policy=LockedLevelPolicy(getattr(args, "locked_level", "climb")),
        loop_npcs=bool(getattr(args, "loop_npcs", False)),
        deck_slot=deck_cfg.default_deck,
        map_decks=dict(deck_cfg.map_decks),
        npc_decks=dict(deck_cfg.npc_decks),
        deck_names=dict(deck_cfg.deck_names),
        btn_hold_ms=max(40, int(getattr(args, "hold_ms", 48))),
        btn_release_ms=max(48, int(getattr(args, "release_ms", 56))),
    )


def resolve_recorder_flags(args: argparse.Namespace) -> Tuple[bool, bool]:
    """Resolve CLI recorder flags into (auto_save_losses_and_draws, auto_save_wins_lightweight)."""
    save_all = bool(getattr(args, "save_all", False))
    auto_save_losses = bool(getattr(args, "save_losses", False) or save_all)
    auto_save_wins = bool(getattr(args, "save_wins", False) or save_all)
    return auto_save_losses, auto_save_wins


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tableturf PC Vision Extractor (V2-02)")
    parser.add_argument(
        "--source",
        default="",
        help="Camera index (e.g. 0), device name substring (e.g. UVC02), video/image path, or omit to choose interactively",
    )
    parser.add_argument("--list-devices", action="store_true", help="List available video capture devices and exit")
    parser.add_argument("--config", default="", help="Path to initial map_config_<name>.json (omit to auto-discover)")
    parser.add_argument(
        "--maps-dir",
        default="",
        help="Directory of calibrated map_config_*.json files for auto map detection (defaults to --config dir or configs/)",
    )
    parser.add_argument(
        "--no-auto-map",
        action="store_true",
        help="Disable automatic map recognition and unseen-map extraction",
    )
    parser.add_argument(
        "--no-save-auto-maps",
        action="store_true",
        help="Do not auto-export newly discovered unseen maps to configs/map_config_auto_*.json",
    )
    parser.add_argument("--udp", default="", help="UDP destination host:port (e.g. 192.168.1.100:5005)")
    parser.add_argument("--serial", default="", help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=921600, help="Serial baudrate (default: 921600)")
    parser.add_argument("--record", default="", help="Optional binary output file to record 1016B packets")
    parser.add_argument(
        "--no-auto-record",
        action="store_true",
        help="Disable automatic per-match rolling cache recording (hotkey 's' to save, auto-clear on next match)",
    )
    parser.add_argument(
        "--match-dir",
        default="",
        help="Directory to save matches when pressing 's' or via --save-losses/--save-wins/--save-all (default: debug_output/matches)",
    )
    parser.add_argument(
        "--save-losses",
        action="store_true",
        help="Automatically save lost and drawn matches in full mode (packets.bin, events.log, keyframes, meta.json) to --match-dir",
    )
    parser.add_argument(
        "--save-wins",
        action="store_true",
        help="Automatically save won matches in lightweight mode (packets.bin, events.log, meta.json; skips keyframes PNGs) to --match-dir",
    )
    parser.add_argument(
        "--save-all",
        action="store_true",
        help="Automatically save all matches (LOSE/DRAW full with keyframes, WIN lightweight without keyframes PNGs)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Start with 1080p diagnostic debug overlay enabled (press 'd' in the video window to toggle anytime)",
    )
    parser.add_argument(
        "--headless",
        "--no-window",
        action="store_true",
        dest="headless",
        help="Disable the OpenCV video window completely for silent background / headless runs",
    )
    parser.add_argument("--ai", action="store_true", help="Run C99 core engine live and overlay Top-4 moves")
    parser.add_argument("--weights", default="", help="Optional JSON weights file for --ai (press 'r' to hot-reload)")
    parser.add_argument(
        "--rollout-budget",
        type=int,
        default=1600,
        help="V3.4 rollout budget per turn (0=off, default 1600, max 4000)",
    )
    parser.add_argument(
        "--rollout-threads",
        type=int,
        default=0,
        help="V3.4 rollout worker threads (0=auto, default 0, max 32)",
    )
    parser.add_argument(
        "--hid-port",
        default="",
        help="STM32 HORI Pokken HID serial port (e.g. COM6) to drive Switch via C99 closed-loop FSM",
    )
    parser.add_argument("--hid-baud", type=int, default=115200, help="STM32 HID serial baudrate (default: 115200)")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Start autopilot enabled immediately (otherwise starts PAUSED; press SPACE in video window to toggle)",
    )
    parser.add_argument("--pair", action="store_true", help="Send one L+R pairing pulse to Switch on startup")
    parser.add_argument("--hold-ms", type=int, default=48, help="FSM button hold ms (default: 48)")
    parser.add_argument("--release-ms", type=int, default=56, help="FSM button release ms (default: 56)")
    parser.add_argument("--settle-ms", type=int, default=220, help="FSM wait after macro before visual verify (default: 220)")
    parser.add_argument(
        "--preview-timeout-ms",
        type=int,
        default=600,
        help="FSM max PREVIEW_NONE wait before B-cancel retry (default: 600)",
    )
    parser.add_argument(
        "--npc-mode",
        choices=["", "rematch", "fixed", "auto-switch"],
        default="",
        help="Outer menu automation mode: rematch, fixed (specified NPC/levels), or auto-switch (default: auto-inferred)",
    )
    parser.add_argument(
        "--max-battles",
        type=int,
        default=0,
        help="Total battle/win target across the session before auto-pausing (0 = unlimited)",
    )
    parser.add_argument(
        "--battles-per-stage",
        type=int,
        default=0,
        help="Battles/wins per (NPC, Level) stage before switching level/NPC (0 = auto: 1 in battles / 3 in wins for multi-stage)",
    )
    parser.add_argument(
        "--count-mode",
        choices=["battles", "wins"],
        default="battles",
        help="Count total completed battles or only wins for --max-battles / --battles-per-stage (default: battles)",
    )
    parser.add_argument(
        "--npc",
        default="",
        help="Target NPC by official 1-based index (1..30, e.g. 3) or name (e.g. 独当一面水母); in auto-switch mode sets the starting NPC",
    )
    parser.add_argument(
        "--npc-list",
        default="",
        help="Comma-separated official NPC indices/ranges/names (1..30) for auto-switch (e.g. 1,3,7 or 1-10 or 新手水母,独当一面水母)",
    )
    parser.add_argument(
        "--levels",
        default="",
        help="Difficulty levels to play per NPC (e.g. 3, 1,2,3, or 1-3; omit or 0 = keep current level)",
    )
    parser.add_argument(
        "--locked-level",
        choices=["climb", "clamp", "skip"],
        default="climb",
        help="Policy when target level is still locked on an NPC: climb (unlock via wins), clamp, or skip (default: climb)",
    )
    parser.add_argument(
        "--loop-npcs",
        action="store_true",
        help="Wrap back to the first NPC in auto-switch mode until --max-battles is reached",
    )
    parser.add_argument(
        "--deck",
        type=int,
        default=0,
        help="Target default deck slot 1..32 on deck select screen (0 = keep currently highlighted deck)",
    )
    parser.add_argument(
        "--deck-config",
        default="",
        help="Path to per-map deck JSON config (omit to auto-load configs/map_decks.json; 'none' to disable)",
    )
    parser.add_argument(
        "--map-decks",
        default="",
        help="Inline per-map deck overrides (e.g. SmallSquare=2,WDiamond=3 or 小巧竞技场=2,双子岛=3)",
    )
    parser.add_argument(
        "--npc-decks",
        default="",
        help="Inline per-NPC deck overrides taking precedence over --map-decks (e.g. 花笠=9,Mr. Coco=10)",
    )
    parser.add_argument(
        "--stats-dir",
        default="",
        help="Directory to store match_history.jsonl and auto-generated exit win-rate tables (default: debug_output/stats)",
    )
    parser.add_argument(
        "--no-stats",
        action="store_true",
        help="Disable persistent match win-rate tracking and auto-generated exit reports",
    )
    parser.add_argument(
        "--no-menu-auto",
        action="store_true",
        help="Disable outer menu/session automation and use battle-only C99 FSM",
    )
    parser.add_argument(
        "--npc-templates",
        default="",
        help="Path to npc_templates.json for NPC name recognition (default: platform/pc/configs/npc_templates.json)",
    )
    parser.add_argument(
        "--enemy-mode",
        choices=("auto", "passerby"),
        default="auto",
        help="Opponent AI belief mode: 'auto' (resolve NPC / Mirror from menu/CLI) or 'passerby' (blind passerby assumption)",
    )
    parser.add_argument("--fps-limit", type=float, default=30.0, help="Max processing rate in Hz")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    auto_save_losses, auto_save_wins = resolve_recorder_flags(args)

    if args.list_devices:
        devs = list_capture_devices()
        if not devs:
            print("未检测到可用的视频采集设备。")
        else:
            for d in devs:
                print(f"[{d.index}] {d.name}")
        return 0

    try:
        cap_src = resolve_capture_source(args.source)
    except Exception as exc:
        print(f"采集设备选择失败: {exc}", file=sys.stderr)
        return 1

    show_window = not bool(args.headless)
    debug_overlay = bool(args.debug) and show_window

    ai_bridge = None
    ai_weights = None
    need_core = bool(args.ai or args.hid_port)
    if need_core:
        from py_bridge import (
            AIActionType,
            CtrlState,
            FSMTimingConfig,
            TableturfCoreBridge,
            TableturfCoreFSM,
            WeightsConfig,
        )

        ai_bridge = TableturfCoreBridge()
        if args.weights:
            ai_weights = WeightsConfig.load_json(args.weights)
            print(f"Loaded AI weights from {args.weights}")
        else:
            ai_weights = ai_bridge.get_default_weights()
        print(f"Loaded C99 core library: {ai_bridge.lib_path}")

    stage_catalog = get_default_stage_catalog()
    try:
        deck_config = resolve_deck_config(args, catalog=stage_catalog)
    except Exception as exc:
        print(f"卡组配置加载失败: {exc}", file=sys.stderr)
        if ai_bridge is not None:
            ai_bridge.close()
        return 1

    npc_tmpl_path = (
        Path(args.npc_templates)
        if args.npc_templates
        else (_PC_DIR / "configs" / "npc_templates.json")
    )
    npc_library = NpcTemplateLibrary.load(npc_tmpl_path)
    result_npc_recognizer = ResultNpcRecognizer.load(catalog=stage_catalog)
    menu_detector = MenuDetector(
        debounce_frames=3,
        npc_library=npc_library,
        stage_catalog=stage_catalog,
        nameplate_recognizer=result_npc_recognizer,
    )
    if npc_library.entries:
        print(f"[Menu] Loaded {len(npc_library.entries)} NPC name template(s) from {npc_tmpl_path}")
    if result_npc_recognizer.glyphs:
        print(
            f"[Menu] Loaded RESULT_SCORE NPC nameplate recognizer "
            f"({len(result_npc_recognizer.glyphs)} glyphs)"
        )
    if deck_config.default_deck > 0 or deck_config.map_decks or deck_config.npc_decks:
        print(f"[DECK] Per-map deck config: {deck_config.describe(stage_catalog)}")

    hid_gamepad = None
    hid_adapter = None
    auto_fsm = None
    session_automator: Optional[SessionAutomator] = None
    auto_enabled = False
    if args.hid_port:
        from hid_serial import Btn, Hat, SerialHidFsmAdapter, SerialHidGamepad, UsbState

        hid_gamepad = SerialHidGamepad(port=args.hid_port, baudrate=args.hid_baud, timeout=0.3)
        hid_adapter = SerialHidFsmAdapter(
            hid_gamepad,
            poll_interval_s=0.025,
            on_error=lambda msg: print(f"[HID] {msg}", file=sys.stderr),
        )
        print(
            f"[HID] Connected to {args.hid_port} @ {args.hid_baud} bps "
            f"(usb={hid_adapter.last_usb_state.name}, queue={hid_adapter.last_queue_count})"
        )
        if args.pair:
            hid_adapter.pair_lr(confirm_a=True)
            print("[HID] Sent startup L+R + A pairing sequence to Switch")

        fsm_timing = FSMTimingConfig.for_capture_card()
        fsm_timing.btn_hold_ms = int(args.hold_ms)
        fsm_timing.btn_release_ms = int(args.release_ms)
        fsm_timing.settle_wait_ms = int(args.settle_ms)
        fsm_timing.preview_timeout_ms = int(args.preview_timeout_ms)

        auto_fsm = TableturfCoreFSM(
            ai_bridge,
            push_btn=hid_adapter.push_btn,
            is_queue_empty=hid_adapter.is_queue_empty,
            clear_queue=hid_adapter.clear_queue,
            get_tick_ms=hid_adapter.get_tick_ms,
            on_log=lambda msg: print(f"[FSM {datetime.now().strftime('%H:%M:%S')}] {msg}"),
            weights=ai_weights,
            timing=fsm_timing,
        )
        if not args.no_menu_auto:
            session_cfg = build_session_config(
                args, npc_library=npc_library, stage_catalog=stage_catalog
            )
            session_automator = SessionAutomator(
                session_cfg,
                push_btn=hid_adapter.push_btn,
                is_queue_empty=hid_adapter.is_queue_empty,
                clear_queue=hid_adapter.clear_queue,
                get_tick_ms=hid_adapter.get_tick_ms,
                on_log=lambda msg: print(f"[SESSION {datetime.now().strftime('%H:%M:%S')}] {msg}"),
                stage_catalog=stage_catalog,
            )
            tgt_desc = (
                ",".join(t.label for t in session_cfg.npc_targets)
                if session_cfg.npc_targets
                else (session_cfg.start_npc.label + "->" if session_cfg.start_npc else "current")
            )
            lv_desc = ",".join(f"Lv.{lv}" if lv > 0 else "cur" for lv in session_cfg.levels)
            print(
                f"[SESSION] Menu automation READY (mode={session_cfg.npc_mode.value}, "
                f"npcs={tgt_desc}, levels={lv_desc}, "
                f"max={session_cfg.max_battles or 'inf'} {session_cfg.count_mode.value}, "
                f"per_stage={session_cfg.effective_battles_per_stage() or 'inf'}, "
                f"locked={session_cfg.locked_level_policy.value}, deck={session_cfg.deck_slot or 'cur'})"
            )

        auto_enabled = bool(args.auto)
        if not show_window and not auto_enabled:
            print("[AUTO] Headless mode without --auto: enabling autopilot automatically.")
            auto_enabled = True
        print(
            f"[AUTO] Closed-loop C99 FSM ready (state={'ON' if auto_enabled else 'PAUSED'}; "
            f"hold={fsm_timing.btn_hold_ms}ms rel={fsm_timing.btn_release_ms}ms "
            f"settle={fsm_timing.settle_wait_ms}ms prv_to={fsm_timing.preview_timeout_ms}ms)"
        )

    def _sync_tracker_context(npc_hint: str = "", active_slot: int = 0) -> None:
        eff_slot = int(active_slot or deck_config.default_deck or 0)
        cards = deck_config.get_deck_card_numbers(eff_slot)
        sa_npc = session_automator.active_npc_name if session_automator is not None else ""
        wr_npc = winrate_tracker.last_recorded_npc_name if winrate_tracker is not None else ""
        eff_npc = npc_hint or sa_npc or wr_npc or args.npc
        sync_tracker_match_context(
            extractor.deck_tracker,
            deck_cards=cards,
            npc_name=eff_npc,
            enemy_mode_override=args.enemy_mode,
            catalog=stage_catalog,
        )

    _sync_tracker_context()

    rollout_budget = max(0, min(4000, int(getattr(args, "rollout_budget", 1600))))
    rollout_threads = max(0, min(32, int(getattr(args, "rollout_threads", 0))))
    last_ai_compute_ms = 0.0

    def _compute_ai_moves(pkt: TableturfStatePacket):
        nonlocal last_ai_compute_ms
        if ai_bridge is None:
            return None
        t_ai0 = time.perf_counter()
        match_ctx = extractor.deck_tracker.build_match_context(
            rollout_budget=rollout_budget
        )
        moves = None
        if pkt.game_phase == GamePhase.MULLIGAN:
            moves = [ai_bridge.compute_best_move(pkt, ai_weights, match_ctx=match_ctx)]
        elif pkt.game_phase == GamePhase.TURN_HAND:
            if rollout_budget > 0 and getattr(ai_bridge, "has_rollout_api", False):
                top = ai_bridge.compute_top_moves_rollout(
                    pkt,
                    ai_weights,
                    max_moves=4,
                    match_ctx=match_ctx,
                    num_threads=(rollout_threads if rollout_threads > 0 else None),
                )
            else:
                top = ai_bridge.compute_top_moves(
                    pkt, ai_weights, max_moves=4, match_ctx=match_ctx
                )
            if not top:
                moves = [ai_bridge.compute_best_move(pkt, ai_weights, match_ctx=match_ctx)]
            else:
                moves = top
        last_ai_compute_ms = (time.perf_counter() - t_ai0) * 1000.0
        return moves

    default_maps_dir = _PC_DIR / "configs"
    if args.config:
        primary_cfg = MapConfig.load(args.config)
        maps_dir = Path(args.maps_dir) if args.maps_dir else Path(args.config).resolve().parent
    else:
        primary_cfg = None
        maps_dir = Path(args.maps_dir) if args.maps_dir else default_maps_dir

    map_candidates = discover_map_configs(maps_dir, primary_config=primary_cfg)
    if args.no_auto_map:
        config = primary_cfg if primary_cfg is not None else (
            map_candidates[0] if map_candidates else create_default_config()
        )
        if not map_candidates:
            map_candidates = [config]
    else:
        if not map_candidates:
            config = primary_cfg if primary_cfg is not None else create_default_config()
            map_candidates = [config]
        else:
            config = map_candidates[0]

    export_dir = None if (args.no_auto_map or args.no_save_auto_maps) else maps_dir
    if not args.no_auto_map and map_candidates:
        names = ", ".join(c.map_name for c in map_candidates)
        save_hint = f", auto-export -> {export_dir}" if export_dir else ", auto-export=OFF"
        print(f"[AutoMap] Loaded {len(map_candidates)} map(s) ({names}); initial={config.map_name}{save_hint}")

    extractor = VisionExtractor(
        config,
        map_candidates=map_candidates if not args.no_auto_map else None,
        enable_unseen_map_extraction=not args.no_auto_map,
        auto_export_maps_dir=export_dir,
    )
    sender = _build_sender(args)

    # Check if source is a single static image
    is_image = isinstance(cap_src, str) and Path(cap_src).is_file() and Path(cap_src).suffix.lower() in {
        ".png", ".jpg", ".jpeg", ".bmp"
    }

    with sender:
        try:
            if is_image:
                src_path = Path(cap_src)
                frame = cv2.imread(str(src_path))
                if frame is None:
                    print(f"Failed to read image: {src_path}", file=sys.stderr)
                    return 1
                if extractor.map_detector is not None:
                    prev_exported = extractor.map_detector.last_exported_path
                    detected = extractor.map_detector.detect_once(frame)
                    if detected is not None and detected.map_name != extractor.config.map_name:
                        extractor.switch_map(detected)
                        config = extractor.config
                        if extractor.map_detector.last_exported_path != prev_exported:
                            print(f"[AutoMap] Extracted & saved unseen map -> {extractor.map_detector.last_exported_path}")
                        else:
                            print(f"[AutoMap] Detected map -> {config.map_name}")
                res = extractor.process_frame(frame)
                menu_img = menu_detector.detect_once(frame, battle_phase=res.packet.game_phase)
                sender.send_packet(res.packet)
                menu_part = ""
                img_npc = ""
                if menu_img.screen != MenuScreen.NONE:
                    img_npc = menu_img.npc_name
                    if menu_img.screen == MenuScreen.RESULT_SCORE and not img_npc:
                        img_npc = result_npc_recognizer.recognize(frame).npc_name
                    menu_part = (
                        f" menu={menu_img.screen.name}"
                        + (f" npc={img_npc}" if img_npc else "")
                        + (
                            f" lv={menu_img.npc_level}/{menu_img.max_unlocked_level}({menu_img.level_focus})"
                            if menu_img.screen == MenuScreen.NPC_LEVEL_SELECT
                            else ""
                        )
                    )
                print(
                    f"map={config.map_name} phase={res.packet.game_phase.name} turn={res.packet.turn_left} "
                    f"sp={res.packet.my_sp} cur={res.packet.cursor_slot} "
                    f"prv=({res.packet.preview_row},{res.packet.preview_col}){menu_part}"
                )
                if debug_overlay:
                    _sync_tracker_context(npc_hint=img_npc)
                    ai_moves = _compute_ai_moves(res.packet)
                    vis = render_debug_overlay(
                        frame,
                        config,
                        res.packet,
                        res.preview_result,
                        fps=0.0,
                        ai_moves=ai_moves,
                        ai_meta={"rollout_budget": rollout_budget, "compute_ms": last_ai_compute_ms},
                    )
                    cv2.imshow("Tableturf Vision", vis)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                if hid_gamepad is not None:
                    hid_gamepad.close()
                if ai_bridge is not None:
                    ai_bridge.close()
                return 0

            if isinstance(cap_src, int) and sys.platform == "win32":
                cap = cv2.VideoCapture(cap_src, cv2.CAP_MSMF)
            else:
                cap = cv2.VideoCapture(cap_src)
            if not cap.isOpened():
                print(f"Failed to open video source: {cap_src}", file=sys.stderr)
                if hid_gamepad is not None:
                    hid_gamepad.close()
                if ai_bridge is not None:
                    ai_bridge.close()
                return 1
        except Exception:
            if hid_gamepad is not None:
                hid_gamepad.close()
            if ai_bridge is not None:
                ai_bridge.close()
            raise

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.resolution[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        win_name = "Tableturf Vision"
        last_win_title = ""
        if show_window:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 1280, 720)

        match_recorder: Optional[MatchAutoRecorder] = None
        if (not args.no_auto_record) or auto_save_losses or auto_save_wins:
            if args.no_auto_record and (auto_save_losses or auto_save_wins):
                print("[REC] Note: --save-losses/--save-wins/--save-all overrides --no-auto-record to cache match data")
            match_save_root = (
                Path(args.match_dir)
                if args.match_dir
                else (_PC_DIR.parent.parent / "debug_output" / "matches")
            )
            match_recorder = MatchAutoRecorder(
                save_root=match_save_root,
                auto_save_losses=auto_save_losses,
                auto_save_wins=auto_save_wins,
            )
            mode_parts = []
            if auto_save_losses:
                mode_parts.append("LOSE/DRAW:full")
            if auto_save_wins:
                mode_parts.append("WIN:lightweight")
            auto_txt = f" | auto-save: {', '.join(mode_parts)}" if mode_parts else ""
            print(
                f"[REC] Per-match data auto-cache READY (press [s] to save -> {match_save_root}"
                f"{auto_txt}; unsaved cache auto-clears on next match)"
            )

        stats_root = (
            Path(args.stats_dir)
            if args.stats_dir
            else (_PC_DIR.parent.parent / "debug_output" / "stats")
        )
        winrate_tracker: Optional[WinRateTracker] = (
            None
            if args.no_stats
            else WinRateTracker(
                stats_dir=stats_root,
                deck_config=deck_config,
                catalog=stage_catalog,
                default_deck_slot=deck_config.default_deck,
            )
        )
        if winrate_tracker is not None:
            print(
                f"[STATS] Win-rate tracker READY (press [t] to print live table | "
                f"history={winrate_tracker.history_path})"
            )

        min_period = 1.0 / args.fps_limit if args.fps_limit > 0 else 0.0
        ema_fps = 0.0
        prev_t = time.perf_counter()
        cached_ai_moves = None
        last_ai_turn = -1
        last_ai_phase = None
        last_ai_sp = -1
        last_ai_special_sig: Optional[bytes] = None
        hand_settle_frames = 0
        mulligan_settle_frames = 0
        reject_banner_frames = 0
        last_active_deck_slot = 0
        deck_ctx_tracker = DeckSelectContextTracker()
        result_npc_voter = ResultNpcVoter()

        try:
            while True:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break

                prev_exported = (
                    extractor.map_detector.last_exported_path
                    if extractor.map_detector is not None
                    else None
                )

                # When the closed-loop FSM is actively placing a card, pass its exact
                # target_slot & target_rotation to PreviewTracker for 16x faster, false-match-free IoU tracking.
                track_slot = None
                track_rot = None
                if auto_fsm is not None and auto_enabled:
                    fsm_st = auto_fsm.state
                    if fsm_st in (CtrlState.EXEC_MACRO, CtrlState.WAIT_SETTLE, CtrlState.VISUAL_VERIFY):
                        adec = auto_fsm.active_decision
                        if adec.action_type == AIActionType.PLACE:
                            track_slot = int(adec.card_slot)
                            track_rot = int(adec.rotation)

                if session_automator is not None and extractor.map_detector is not None:
                    extractor.set_expected_map(
                        stage_catalog.find_map_config(
                            session_automator.active_deck_map_code,
                            extractor.map_detector.candidates,
                        )
                    )

                res = extractor.process_frame(
                    frame,
                    target_slot=track_slot,
                    target_rotation=track_rot,
                )
                if res.map_switched:
                    config = extractor.config
                    if extractor.map_detector is not None:
                        map_candidates = extractor.map_detector.candidates
                    cached_ai_moves = None
                    hand_settle_frames = 0
                    if (
                        extractor.map_detector is not None
                        and extractor.map_detector.last_exported_path != prev_exported
                    ):
                        print(
                            f"[AutoMap] Extracted & saved unseen map -> "
                            f"{extractor.map_detector.last_exported_path}"
                        )
                    else:
                        print(f"[AutoMap] Switched map -> {config.map_name}")
                # Detect out-of-battle Dojo / post-battle menu screens (~0.1 ms in battle)
                menu_res = menu_detector.update(
                    frame, battle_phase=res.packet.game_phase, turn_left=res.packet.turn_left
                )
                debounced_obs_deck_slot = deck_ctx_tracker.update_menu(menu_res)
                # Top-right Dojo rank bar NEVER exists inside a match; suppress false TURN_HAND
                # readings on NPC_LIST / staff dialog so AI, FSM, and MatchAutoRecorder stay clean.
                if (
                    menu_res.screen in DOJO_LOBBY_SCREENS
                    or menu_res.raw_screen in DOJO_LOBBY_SCREENS
                    or menu_detector._has_dojo_rank_bar(frame)
                ):
                    res.packet.game_phase = GamePhase.IDLE_OR_LOADING
                elif (
                    menu_res.screen in (MenuScreen.DECK_SELECT, MenuScreen.CONTINUE_DIALOG)
                    or menu_res.raw_screen in (MenuScreen.DECK_SELECT, MenuScreen.CONTINUE_DIALOG)
                ) and res.packet.game_phase in (
                    GamePhase.MULLIGAN,
                    GamePhase.TURN_HAND,
                    GamePhase.TURN_BOARD,
                ):
                    res.packet.game_phase = GamePhase.IDLE_OR_LOADING

                sender.send_packet(res.packet)

                cur_phase = res.packet.game_phase
                map_confirmed = bool(
                    res.map_switched
                    or (args.no_auto_map and args.config)
                    or (
                        cur_phase == GamePhase.TURN_HAND
                        and res.packet.special_active == 0
                        and extractor.map_detector is not None
                        and extractor.map_detector.last_scores
                        and extractor.map_detector.last_scores[0].map_name == config.map_name
                        and extractor.map_detector.last_scores[0].score
                        >= extractor.map_detector.min_score
                    )
                )
                if (
                    map_confirmed
                    and session_automator is not None
                    and cur_phase in (GamePhase.MULLIGAN, GamePhase.TURN_HAND, GamePhase.TURN_BOARD)
                ):
                    st_cfg = stage_catalog.identify_map_config(config)
                    session_automator.observe_battle_map(
                        st_cfg.code_name if st_cfg is not None else config.map_name
                    )

                if cur_phase == GamePhase.TURN_HAND and res.hand_result.latched:
                    hand_settle_frames += 1
                else:
                    hand_settle_frames = 0

                if cur_phase == GamePhase.MULLIGAN:
                    mulligan_settle_frames += 1
                else:
                    mulligan_settle_frames = 0

                _sync_tracker_context(
                    npc_hint=menu_res.npc_name,
                    active_slot=(last_active_deck_slot or debounced_obs_deck_slot or 0),
                )

                if ai_bridge is not None:
                    cur_turn = res.packet.turn_left
                    cur_sp = res.packet.my_sp
                    cur_special_sig = res.board_result.persistent_special.tobytes()

                    # Compute and lock AI decision ONCE per turn (after hand latch + 5 settle frames)
                    # or when turn_left / my_sp / latched persistent_special changes (e.g. a stacked
                    # Enemy Special Attack finishes its 15-frame latch confirmation!).
                    need_recompute = False
                    if cur_phase == GamePhase.MULLIGAN and last_ai_phase != GamePhase.MULLIGAN:
                        need_recompute = True
                    elif cur_phase == GamePhase.TURN_HAND and res.hand_result.latched:
                        if (
                            cached_ai_moves is None
                            or last_ai_phase != GamePhase.TURN_HAND
                            or cur_turn != last_ai_turn
                            or cur_sp != last_ai_sp
                            or cur_special_sig != last_ai_special_sig
                            or hand_settle_frames == 5
                        ):
                            need_recompute = True
                    elif cur_phase not in (GamePhase.TURN_HAND, GamePhase.TURN_BOARD, GamePhase.MULLIGAN):
                        cached_ai_moves = None
                        last_ai_phase = cur_phase
                        last_ai_special_sig = None

                    if need_recompute:
                        cached_ai_moves = _compute_ai_moves(res.packet)
                        last_ai_phase = cur_phase
                        last_ai_turn = cur_turn
                        last_ai_sp = cur_sp
                        last_ai_special_sig = cur_special_sig

                # Advance C99 battle FSM + outer menu SessionAutomator -> STM32 HORI HID
                if (
                    menu_res.screen != MenuScreen.RESULT_SCORE
                    and menu_res.raw_screen != MenuScreen.RESULT_SCORE
                ):
                    result_npc_voter.reset()

                frame_result_npc: Optional[str] = None

                def _resolve_result_npc() -> str:
                    nonlocal frame_result_npc
                    if frame_result_npc is None:
                        st_hint = ""
                        if winrate_tracker is not None:
                            st_hint = winrate_tracker.current_stage_hint()
                        elif map_confirmed:
                            st_c = stage_catalog.identify_map_config(config)
                            st_hint = st_c.code_name if st_c is not None else ""
                        match = result_npc_recognizer.recognize(frame, stage_code=st_hint)
                        consensus = result_npc_voter.observe(match)
                        frame_result_npc = consensus or match.npc_name
                    return frame_result_npc

                if menu_res.raw_screen == MenuScreen.RESULT_SCORE:
                    _resolve_result_npc()

                fsm_hud = None
                session_hud = None
                headless_finished = False
                if auto_fsm is not None and hid_adapter is not None:
                    hid_adapter.periodic_heartbeat(1.0)
                    if auto_enabled and hid_adapter.last_usb_state == UsbState.READY:
                        session_owns_tick = (
                            session_automator is not None
                            and should_session_own_tick(
                                battle_phase=cur_phase,
                                menu_screen=menu_res.screen,
                                fsm_is_idle=(auto_fsm.state == CtrlState.IDLE),
                                post_battle_pending=session_automator.is_post_battle_pending,
                            )
                        )

                        if not session_owns_tick:
                            if session_automator is not None and cur_phase in (
                                GamePhase.MULLIGAN,
                                GamePhase.TURN_HAND,
                                GamePhase.TURN_BOARD,
                            ):
                                session_automator.observe_battle(res.packet)
                            cur_fsm_state = auto_fsm.state
                            if (
                                cur_fsm_state == CtrlState.WAIT_NEXT_TURN
                                and cur_phase == GamePhase.TURN_BOARD
                                and hid_adapter.is_queue_empty()
                                and extractor.hand_detector.detect_turn_board_reject_banner(frame)
                            ):
                                reject_banner_frames += 1
                                if reject_banner_frames >= 3:
                                    auto_fsm.notify_move_rejected()
                                    reject_banner_frames = 0
                            else:
                                reject_banner_frames = 0

                            cur_fsm_state = auto_fsm.state
                            can_step = True
                            if cur_fsm_state == CtrlState.IDLE:
                                if cur_phase == GamePhase.TURN_HAND:
                                    # Wait briefly (up to 22 frames ~0.7s) if a stacked new special tile
                                    # is actively confirming so FSM never targets an unlatched ENEMY_SPECIAL!
                                    waiting_special = (
                                        res.board_result.pending_special_latch
                                        and hand_settle_frames < 22
                                    )
                                    can_step = (
                                        res.hand_result.latched
                                        and hand_settle_frames >= 5
                                        and (not waiting_special)
                                        and (not res.map_switched)
                                        and res.packet.cursor_slot != CURSOR_UNKNOWN
                                    )
                                elif cur_phase == GamePhase.MULLIGAN:
                                    can_step = mulligan_settle_frames >= 5
                            if can_step:
                                auto_fsm.set_match_context(
                                    extractor.deck_tracker.build_match_context(rollout_budget=0)
                                )
                                auto_fsm.step(
                                    res.packet,
                                    precomputed_moves=(
                                        cached_ai_moves
                                        if cur_phase == GamePhase.TURN_HAND and cached_ai_moves
                                        else None
                                    ),
                                )
                        else:
                            # Outside active card play (RESULT_SKIP / confirmed menu / post-battle wait):
                            # let SessionAutomator handle result, continue/cancel, level, NPC, deck menus.
                            reject_banner_frames = 0
                            if auto_fsm.state != CtrlState.IDLE:
                                auto_fsm.reset()
                            sres = session_automator.step(frame, res.packet, menu_res)
                            if sres.selected_deck_slot > 0:
                                deck_ctx_tracker.confirm(sres.selected_deck_slot)
                                debounced_obs_deck_slot = None
                                if winrate_tracker is not None:
                                    winrate_tracker.set_deck_context(
                                        deck_slot=sres.selected_deck_slot
                                    )
                                if match_recorder is not None:
                                    match_recorder.set_match_context(
                                        deck_slot=sres.selected_deck_slot,
                                        deck_name=deck_config.get_deck_name(
                                            sres.selected_deck_slot
                                        ),
                                    )
                                if (
                                    last_active_deck_slot > 0
                                    and sres.selected_deck_slot != last_active_deck_slot
                                ):
                                    extractor.deck_tracker.reset_session()
                                last_active_deck_slot = sres.selected_deck_slot
                                _sync_tracker_context(
                                    npc_hint=menu_res.npc_name,
                                    active_slot=last_active_deck_slot,
                                )
                            if (
                                sres.recorded_outcome != MatchOutcome.UNKNOWN
                                and winrate_tracker is not None
                            ):
                                res_npc = _resolve_result_npc()
                                stat_rec = winrate_tracker.record_result(
                                    sres.recorded_outcome.name,
                                    result_npc_name=res_npc,
                                )
                                if stat_rec is not None:
                                    print(
                                        f"[STATS] Recorded #{len(winrate_tracker.session_records)}: "
                                        f"{stat_rec.outcome} | npc={stat_rec.npc_name or '-'} "
                                        f"lv={stat_rec.npc_level or '-'} | "
                                        f"map={stage_catalog.format_stage_label(stat_rec.map_code or stat_rec.raw_map_name)} | "
                                        f"deck={format_deck_label(stat_rec.deck_slot, stat_rec.deck_name)}"
                                    )
                            if sres.should_pause:
                                auto_enabled = False
                                auto_fsm.reset()
                                print(
                                    f"[SESSION] Auto-paused: "
                                    f"{sres.log or session_automator.format_summary()}"
                                )
                                if not show_window:
                                    headless_finished = True
                    else:
                        reject_banner_frames = 0

                    cur_fsm_state = auto_fsm.state
                    adec = auto_fsm.active_decision
                    if cur_fsm_state != CtrlState.IDLE and adec.action_type == AIActionType.PLACE:
                        reloc_str = (
                            f" reloc={auto_fsm.relocate_retries}"
                            if auto_fsm.relocate_retries > 0
                            else ""
                        )
                        tgt_str = (
                            f"Target: S{adec.card_slot} R{adec.rotation} "
                            f"{'SP' if adec.use_sp else 'NM'} @({adec.anchor_row},{adec.anchor_col}) "
                            f"retry={auto_fsm.verify_retries}{reloc_str}"
                        )
                    elif cur_fsm_state != CtrlState.IDLE and adec.action_type == AIActionType.PASS:
                        tgt_str = f"Target: PASS (discard S{adec.card_slot})"
                    else:
                        tgt_str = "Target: waiting for settled TURN_HAND / MULLIGAN"
                    fsm_hud = {
                        "enabled": auto_enabled,
                        "state": cur_fsm_state.name,
                        "port": args.hid_port,
                        "usb_state": hid_adapter.last_usb_state.name,
                        "queue": hid_adapter.last_queue_count,
                        "sent": hid_adapter.total_pushed,
                        "target": tgt_str,
                        "last_log": auto_fsm.last_log or "[SPACE]=auto [l]=L+R+A [a/b/x/y]=btn [s]=save [c]=clear",
                    }
                    if session_automator is not None:
                        session_hud = session_automator.get_hud_status(menu_res)
                elif debug_overlay and menu_res.screen != MenuScreen.NONE:
                    # Show live detected menu screen in debug-only mode (no --hid-port)
                    session_hud = {
                        "mode": "MONITOR",
                        "completed": False,
                        "progress": f"NPC: {menu_res.npc_name if menu_res.npc_name.isascii() else 'detected'}",
                        "target": (
                            f"Lv.{menu_res.npc_level}/{menu_res.max_unlocked_level} [{menu_res.level_focus}]"
                            if menu_res.screen == MenuScreen.NPC_LEVEL_SELECT
                            else f"Continue:[{menu_res.continue_focus}]"
                            if menu_res.screen == MenuScreen.CONTINUE_DIALOG
                            else f"Deck: p{menu_res.deck_page+1} s{menu_res.deck_slot+1}"
                            if menu_res.screen == MenuScreen.DECK_SELECT
                            else f"Outcome: {menu_res.match_outcome.name} rdy={int(menu_res.result_ready)}"
                            if menu_res.screen == MenuScreen.RESULT_SCORE
                            else "Menu detected"
                        ),
                        "screen": menu_res.screen.name,
                        "last_log": "Pass --hid-port COM6 to enable menu automation",
                    }

                dt = t0 - prev_t
                prev_t = t0
                if dt > 0:
                    inst_fps = 1.0 / dt
                    ema_fps = inst_fps if ema_fps == 0.0 else 0.9 * ema_fps + 0.1 * inst_fps

                ai_summary_str = ""
                if cached_ai_moves:
                    m0 = cached_ai_moves[0]
                    ai_summary_str = (
                        f"AI#{m0.action_type.name} S{m0.card_slot} R{m0.rotation} "
                        f"{'SP' if m0.use_sp else 'NM'} ({m0.anchor_row},{m0.anchor_col}) TOT={m0.total_score}"
                    )

                rec_hud = match_recorder.get_hud_status() if match_recorder is not None else None
                vis = None
                if debug_overlay:
                    vis = render_debug_overlay(
                        frame,
                        config,
                        res.packet,
                        res.preview_result,
                        fps=ema_fps,
                        ai_moves=cached_ai_moves,
                        fsm_status=fsm_hud,
                        rec_status=rec_hud,
                        session_status=session_hud,
                        ai_meta={"rollout_budget": rollout_budget, "compute_ms": last_ai_compute_ms},
                    )

                eff_lvl_npc = menu_res.npc_name or (
                    session_automator.active_npc_name
                    if (session_automator is not None and session_automator.has_fresh_dojo_npc)
                    else ""
                )

                if match_recorder is not None:
                    if (
                        menu_res.screen == MenuScreen.NPC_LEVEL_SELECT
                        and menu_res.raw_screen == MenuScreen.NPC_LEVEL_SELECT
                    ):
                        match_recorder.set_match_context(
                            npc_name=eff_lvl_npc, npc_level=menu_res.npc_level
                        )
                    elif (
                        menu_res.screen == MenuScreen.NPC_LIST
                        and menu_res.raw_screen == MenuScreen.NPC_LIST
                        and menu_res.stable_frames >= 4
                    ):
                        match_recorder.set_match_context(
                            npc_name=menu_res.npc_name,
                            clear_npc=(not menu_res.npc_name),
                        )
                    elif debounced_obs_deck_slot is not None:
                        match_recorder.set_match_context(
                            deck_slot=debounced_obs_deck_slot,
                            deck_name=deck_config.get_deck_name(debounced_obs_deck_slot),
                        )

                    rec_notice = match_recorder.on_frame(
                        packet=res.packet,
                        map_name=config.map_name,
                        raw_frame=frame,
                        overlay_frame=vis,
                        fsm_log=(auto_fsm.last_log if auto_fsm is not None else ""),
                        ai_summary=ai_summary_str,
                        hand_settled=(hand_settle_frames >= 5),
                    )
                    if rec_notice:
                        print(rec_notice)

                    if (
                        menu_res.screen == MenuScreen.RESULT_SCORE
                        and menu_res.raw_screen == MenuScreen.RESULT_SCORE
                        and menu_res.result_ready
                        and menu_res.stable_frames >= 2
                        and menu_res.match_outcome != MatchOutcome.UNKNOWN
                    ):
                        res_npc = _resolve_result_npc()
                        if not res_npc and winrate_tracker is not None:
                            res_npc = winrate_tracker.last_recorded_npc_name
                        res_deck_slot = last_active_deck_slot or deck_config.default_deck
                        res_deck_name = (
                            deck_config.get_deck_name(res_deck_slot) if res_deck_slot > 0 else ""
                        )
                        res_notice = match_recorder.on_match_result(
                            menu_res.match_outcome.name,
                            result_ready=True,
                            raw_frame=frame,
                            overlay_frame=vis,
                            npc_name=res_npc,
                            deck_slot=res_deck_slot,
                            deck_name=res_deck_name,
                            extra=extractor.deck_tracker.belief_log_summary(),
                        )
                        if res_notice:
                            print(res_notice)

                if winrate_tracker is not None:
                    if (
                        menu_res.screen == MenuScreen.NPC_LIST
                        and menu_res.raw_screen == MenuScreen.NPC_LIST
                        and menu_res.stable_frames >= 4
                    ):
                        winrate_tracker.on_npc_list(menu_res.npc_name)
                    elif (
                        menu_res.screen == MenuScreen.NPC_LEVEL_SELECT
                        and menu_res.raw_screen == MenuScreen.NPC_LEVEL_SELECT
                    ):
                        winrate_tracker.set_lobby_context(
                            npc_name=eff_lvl_npc, npc_level=menu_res.npc_level
                        )
                    elif (
                        menu_res.screen == MenuScreen.DECK_SELECT
                        and menu_res.raw_screen == MenuScreen.DECK_SELECT
                    ):
                        if menu_res.deck_map_code:
                            winrate_tracker.set_lobby_context(map_code=menu_res.deck_map_code)
                        if debounced_obs_deck_slot is not None:
                            winrate_tracker.set_deck_context(deck_slot=debounced_obs_deck_slot)

                    winrate_tracker.on_battle_frame(
                        res.packet,
                        config,
                        map_confirmed=map_confirmed,
                    )

                    if (
                        menu_res.screen == MenuScreen.RESULT_SCORE
                        and menu_res.raw_screen == MenuScreen.RESULT_SCORE
                        and menu_res.result_ready
                        and menu_res.stable_frames >= 2
                        and menu_res.match_outcome != MatchOutcome.UNKNOWN
                    ):
                        res_npc = _resolve_result_npc()
                        stat_rec = winrate_tracker.record_result(
                            menu_res.match_outcome.name,
                            result_npc_name=res_npc,
                        )
                        if stat_rec is not None:
                            print(
                                f"[STATS] Recorded #{len(winrate_tracker.session_records)}: "
                                f"{stat_rec.outcome} | npc={stat_rec.npc_name or '-'} "
                                f"lv={stat_rec.npc_level or '-'} | "
                                f"map={stage_catalog.format_stage_label(stat_rec.map_code or stat_rec.raw_map_name)} | "
                                f"deck={format_deck_label(stat_rec.deck_slot, stat_rec.deck_name)}"
                            )

                if show_window:
                    display_frame = vis if (debug_overlay and vis is not None) else frame
                    if hasattr(cv2, "setWindowTitle"):
                        mode_tag = "DEBUG" if debug_overlay else "CLEAN"
                        auto_tag = (
                            f" | AUTO:{'ON' if auto_enabled else 'PAUSED'}"
                            if auto_fsm is not None
                            else ""
                        )
                        title = f"{win_name} [{mode_tag}]{auto_tag} | [d]=Debug [SPACE]=Auto [q]=Quit"
                        if title != last_win_title:
                            cv2.setWindowTitle(win_name, title)
                            last_win_title = title
                    cv2.imshow(win_name, display_frame)
                    raw_key = cv2.waitKeyEx(1)
                    key = raw_key & 0xFF if raw_key >= 0 else -1
                    if key == ord("d"):
                        debug_overlay = not debug_overlay
                        print(f"[UI] Debug overlay {'ON' if debug_overlay else 'OFF (clean video)'}")
                    elif key == ord(" ") and auto_fsm is not None:
                        auto_enabled = not auto_enabled
                        if not auto_enabled:
                            auto_fsm.reset()
                            if session_automator is not None:
                                session_automator.reset()
                            print("[AUTO] PAUSED (FSM reset & STM32 button queue cleared)")
                        else:
                            if session_automator is not None and session_automator.session_completed:
                                session_automator.reset_session()
                                print("[SESSION] Reset completed session counters for a fresh run")
                            print("[AUTO] ENABLED (C99 closed-loop autopilot + menu automation running)")
                    elif key == ord("l") and hid_adapter is not None:
                        hid_adapter.pair_lr(confirm_a=True)
                        print("[HID] Sent L+R + auto-confirm A sequence to Switch")
                    elif key in (ord("a"), 13) and hid_adapter is not None:
                        hid_adapter.push_btn(Btn.A, Hat.NEUTRAL, args.hold_ms, args.release_ms)
                        print("[HID] Manual tap: A")
                    elif key == ord("b") and hid_adapter is not None:
                        hid_adapter.push_btn(Btn.B, Hat.NEUTRAL, args.hold_ms, args.release_ms)
                        print("[HID] Manual tap: B")
                    elif key == ord("x") and hid_adapter is not None:
                        hid_adapter.push_btn(Btn.X, Hat.NEUTRAL, args.hold_ms, args.release_ms)
                        print("[HID] Manual tap: X")
                    elif key == ord("y") and hid_adapter is not None:
                        hid_adapter.push_btn(Btn.Y, Hat.NEUTRAL, args.hold_ms, args.release_ms)
                        print("[HID] Manual tap: Y")
                    elif raw_key == 2490368 and hid_adapter is not None:  # Up arrow
                        hid_adapter.push_btn(Btn.NONE, Hat.UP, args.hold_ms, args.release_ms)
                        print("[HID] Manual tap: UP")
                    elif raw_key == 2621440 and hid_adapter is not None:  # Down arrow
                        hid_adapter.push_btn(Btn.NONE, Hat.DOWN, args.hold_ms, args.release_ms)
                        print("[HID] Manual tap: DOWN")
                    elif raw_key == 2424832 and hid_adapter is not None:  # Left arrow
                        hid_adapter.push_btn(Btn.NONE, Hat.LEFT, args.hold_ms, args.release_ms)
                        print("[HID] Manual tap: LEFT")
                    elif raw_key == 2555904 and hid_adapter is not None:  # Right arrow
                        hid_adapter.push_btn(Btn.NONE, Hat.RIGHT, args.hold_ms, args.release_ms)
                        print("[HID] Manual tap: RIGHT")
                    elif key == ord("c") and auto_fsm is not None:
                        auto_fsm.reset()
                        if session_automator is not None:
                            session_automator.reset()
                        print("[AUTO] Emergency cleared STM32 queue & reset FSM + menu state -> IDLE")
                    elif key == ord("s") and match_recorder is not None:
                        saved_path = match_recorder.save_current_match()
                        if saved_path is not None:
                            print(
                                f"[REC] Saved current match -> {saved_path} "
                                f"(packets={match_recorder.packets_recorded}, "
                                f"keyframes={match_recorder.keyframes_recorded})"
                            )
                        else:
                            print("[REC] No match recorded yet (still in STANDBY)")
                    elif key == ord("t") and winrate_tracker is not None:
                        print("\n" + winrate_tracker.format_session_console_report(by="all"))
                    elif key == ord("p"):
                        snap_dir = _PC_DIR.parent.parent / "debug_output"
                        snap_dir.mkdir(parents=True, exist_ok=True)
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                        snap_vis = (
                            vis
                            if vis is not None
                            else render_debug_overlay(
                                frame,
                                config,
                                res.packet,
                                res.preview_result,
                                fps=ema_fps,
                                ai_moves=cached_ai_moves,
                                fsm_status=fsm_hud,
                                rec_status=rec_hud,
                                session_status=session_hud,
                                ai_meta={"rollout_budget": rollout_budget, "compute_ms": last_ai_compute_ms},
                            )
                        )
                        cv2.imwrite(str(snap_dir / f"snap_{ts}_overlay.png"), snap_vis)
                        cv2.imwrite(str(snap_dir / f"snap_{ts}_raw.png"), frame)
                        cv2.imwrite(str(snap_dir / "latest_overlay.png"), snap_vis)
                        cv2.imwrite(str(snap_dir / "latest_raw.png"), frame)
                        print(f"Saved snapshot -> debug_output/snap_{ts}_overlay.png (+ raw)")
                    elif key == ord("m") and len(map_candidates) >= 2:
                        cur_idx = next(
                            (i for i, c in enumerate(map_candidates) if c.map_name == config.map_name),
                            0,
                        )
                        next_cfg = map_candidates[(cur_idx + 1) % len(map_candidates)]
                        extractor.switch_map(next_cfg)
                        config = extractor.config
                        cached_ai_moves = None
                        hand_settle_frames = 0
                        print(f"[Map] Manually switched map -> {config.map_name}")
                    elif key == ord("r") and ai_bridge is not None:
                        try:
                            if args.weights:
                                ai_weights = WeightsConfig.load_json(args.weights)
                                print(f"Hot-reloaded AI weights from {args.weights}")
                                if auto_fsm is not None:
                                    auto_fsm.set_weights(ai_weights)
                            cached_ai_moves = _compute_ai_moves(res.packet)
                        except Exception as exc:
                            print(f"Weight reload failed: {exc}", file=sys.stderr)
                    elif key in (27, ord("q")) or cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                        break

                if headless_finished:
                    break

                elapsed = time.perf_counter() - t0
                if min_period > elapsed:
                    time.sleep(min_period - elapsed)
        except KeyboardInterrupt:
            print("\nInterrupted by user; stopping safely.")
        finally:
            if winrate_tracker is not None:
                if winrate_tracker.session_records:
                    print("\n" + winrate_tracker.format_session_console_report(by="all"))
                    report_paths = winrate_tracker.generate_exit_reports()
                    if report_paths is not None:
                        print(
                            f"[STATS] 已自动生成胜率表:\n"
                            f"  - 本次报告 (Markdown): {report_paths['session_md']}\n"
                            f"  - 最新汇总 (Markdown): {report_paths['latest_md']}\n"
                            f"  - 累计汇总 (CSV):      {report_paths['latest_csv']}\n"
                            f"  - 历史记录 (JSONL):    {report_paths['history_jsonl']}"
                        )
                else:
                    print(
                        "[STATS] 本次运行无完赛对局，未生成新的胜率表"
                        "（可使用 platform/pc/winrate_stats.py 查看历史统计）。"
                    )
            if match_recorder is not None:
                match_recorder.close()
            if auto_fsm is not None:
                auto_fsm.reset()
            if hid_gamepad is not None:
                hid_gamepad.close()
            if ai_bridge is not None:
                ai_bridge.close()
            cap.release()
            if show_window:
                cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
