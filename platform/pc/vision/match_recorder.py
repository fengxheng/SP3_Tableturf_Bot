"""Per-match rolling auto-recorder for match data (no video encoding) with hotkey save.

Caches replay-ready match artifacts inside `debug_output/.match_cache/`:
  - `packets.bin` : raw 1016-byte TableturfStatePacket stream (replayable via tuner_sim.py)
  - `events.log`  : timestamped phase/turn transitions, map switches, AI choices, and FSM logs
  - `keyframes/`  : lossless 1080p raw PNG once per settled turn + raw/overlay PNGs on FSM anomalies
  - `meta.json`   : match metadata summary (including `archive_mode` and `has_keyframes`)

Workflow:
  - Auto-recording starts when a match enters MULLIGAN / TURN_HAND / TURN_BOARD.
  - Press `s` during the match OR on the post-match result screen to save the match permanently
    in full mode (including `keyframes/`) into `debug_output/matches/match_<YYYYMMDD_HHMMSS>_<map>/`.
  - With `auto_save_losses=True` (`--save-losses`), `LOSE` and `DRAW` matches auto-save in full mode
    (including `keyframes/`).
  - With `auto_save_wins=True` (`--save-wins`), `WIN` matches auto-save in lightweight mode
    (`packets.bin` + `events.log` + `meta.json` only, skipping `keyframes/` PNGs).
  - If not saved, starting the next match (or exiting the app) automatically wipes
    the previous match's temporary cache.
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
import time
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from protocol import PACKET_SIZE, GamePhase, TableturfStatePacket


class RecorderState(Enum):
    STANDBY = "STANDBY"
    RECORDING = "RECORDING"
    POST_MATCH = "POST_MATCH"


class MatchAutoRecorder:
    """Automatic per-match structured data cache recorder with async background disk I/O."""

    def __init__(
        self,
        save_root: str | Path,
        cache_dir: Optional[str | Path] = None,
        post_result_sec: float = 2.5,
        max_anomaly_keyframes: int = 12,
        auto_save_losses: bool = False,
        auto_save_wins: bool = False,
    ) -> None:
        self.save_root = Path(save_root)
        self.cache_dir = (
            Path(cache_dir) if cache_dir is not None else (self.save_root.parent / ".match_cache")
        )
        self.post_result_sec = float(post_result_sec)
        self.max_anomaly_keyframes = int(max_anomaly_keyframes)
        self.auto_save_losses: bool = bool(auto_save_losses)
        self.auto_save_wins: bool = bool(auto_save_wins)

        self.state: RecorderState = RecorderState.STANDBY
        self.map_name: str = "unknown"
        self.match_start_wall: float = 0.0
        self.match_start_ts: str = ""
        self.saved_dir: Optional[Path] = None
        self.save_reason: str = ""
        self.archive_mode: str = ""
        self.match_outcome: str = "UNKNOWN"
        self.npc_name: str = ""
        self.npc_level: int = 0
        self.deck_slot: int = 0
        self.deck_name: str = ""
        self.packets_recorded: int = 0
        self.keyframes_recorded: int = 0
        self.matches_cleared: int = 0
        self.matches_saved: int = 0
        self.losses_auto_saved: int = 0
        self.draws_auto_saved: int = 0
        self.wins_auto_saved: int = 0

        # Pre-match lobby context (applied when the next match starts)
        self._pending_npc_name: str = ""
        self._pending_npc_level: int = 0
        self._pending_deck_slot: int = 0
        self._pending_deck_name: str = ""

        # Match boundary detection state
        self._saw_active_play: bool = False
        self._saw_result_skip: bool = False
        self._result_skip_since: Optional[float] = None
        self._min_turn_seen: int = 99
        self._turn12_streak: int = 0
        self._captured_turns: set[int] = set()
        self._anomaly_count: int = 0
        self._last_fsm_log_seen: str = ""
        self._last_phase_logged: Optional[GamePhase] = None
        self._last_turn_logged: int = -1
        self._result_recorded_this_match: bool = False
        self._auto_saved_this_match: bool = False

        # Background I/O worker state
        self._q: "queue.Queue[Tuple[str, object]]" = queue.Queue(maxsize=256)
        self._pkt_fp = None
        self._log_fp = None
        self._closed: bool = False

        # Start clean cache directory (remove any stale leftover from a previous crashed run)
        self._wipe_cache_dir_sync()
        self._worker = threading.Thread(target=self._worker_loop, name="MatchAutoRecorder", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------
    # Background I/O Worker
    # ------------------------------------------------------------------

    def _wipe_cache_dir_sync(self) -> None:
        if self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)

    def _close_files_worker(self) -> None:
        if self._pkt_fp is not None:
            try:
                self._pkt_fp.flush()
                self._pkt_fp.close()
            except Exception:
                pass
            self._pkt_fp = None
        if self._log_fp is not None:
            try:
                self._log_fp.flush()
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None

    def _worker_loop(self) -> None:
        while True:
            kind, payload = self._q.get()
            try:
                if kind == "QUIT":
                    self._close_files_worker()
                    self._q.task_done()
                    break
                elif kind == "START_CACHE":
                    self._close_files_worker()
                    self._wipe_cache_dir_sync()
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    (self.cache_dir / "keyframes").mkdir(parents=True, exist_ok=True)
                    self._pkt_fp = (self.cache_dir / "packets.bin").open("wb")
                    self._log_fp = (self.cache_dir / "events.log").open("w", encoding="utf-8")
                elif kind == "PKT":
                    if self._pkt_fp is not None:
                        self._pkt_fp.write(payload)  # type: ignore[arg-type]
                elif kind == "LOG":
                    if self._log_fp is not None:
                        self._log_fp.write(str(payload) + "\n")
                elif kind == "KEYFRAME":
                    rel_name, img = payload  # type: ignore[misc]
                    out_p = self.cache_dir / "keyframes" / str(rel_name)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_p), img)
                elif kind == "FLUSH":
                    if self._pkt_fp is not None:
                        self._pkt_fp.flush()
                    if self._log_fp is not None:
                        self._log_fp.flush()
                elif kind == "CLOSE_FILES":
                    self._close_files_worker()
            except Exception:
                pass
            finally:
                if kind != "QUIT":
                    self._q.task_done()

    def _enqueue_reliable(self, kind: str, payload: object) -> None:
        if self._closed:
            return
        self._q.put((kind, payload))

    # ------------------------------------------------------------------
    # Match Lifecycle & Rollover Logic
    # ------------------------------------------------------------------

    def set_match_context(
        self,
        npc_name: str = "",
        npc_level: int = 0,
        deck_slot: int = 0,
        deck_name: str = "",
        clear_npc: bool = False,
    ) -> None:
        """Update known opponent NPC name / difficulty level / deck observed on Dojo menus."""
        if npc_name:
            self._pending_npc_name = str(npc_name)
        elif clear_npc:
            self._pending_npc_name = ""
            self._pending_npc_level = 0
        if npc_level in (1, 2, 3):
            self._pending_npc_level = int(npc_level)
        if deck_slot > 0:
            prev_slot = self._pending_deck_slot
            self._pending_deck_slot = int(deck_slot)
            if deck_name:
                self._pending_deck_name = str(deck_name)
            elif prev_slot != self._pending_deck_slot:
                self._pending_deck_name = ""
        elif deck_name:
            self._pending_deck_name = str(deck_name)
        if self.state == RecorderState.RECORDING and not self._saw_active_play and not self._saw_result_skip:
            self.npc_name = self._pending_npc_name
            self.npc_level = self._pending_npc_level
            self.deck_slot = self._pending_deck_slot
            self.deck_name = self._pending_deck_name

    def _begin_new_match(self, map_name: str, now: float) -> None:
        self.state = RecorderState.RECORDING
        self.map_name = map_name
        self.match_start_wall = now
        self.match_start_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.saved_dir = None
        self.save_reason = ""
        self.archive_mode = ""
        self.match_outcome = "UNKNOWN"
        self.npc_name = self._pending_npc_name
        self.npc_level = self._pending_npc_level
        self.deck_slot = self._pending_deck_slot
        self.deck_name = self._pending_deck_name
        self.packets_recorded = 0
        self.keyframes_recorded = 0

        self._saw_active_play = False
        self._saw_result_skip = False
        self._result_skip_since = None
        self._min_turn_seen = 99
        self._turn12_streak = 0
        self._captured_turns.clear()
        self._anomaly_count = 0
        self._last_fsm_log_seen = ""
        self._last_phase_logged = None
        self._last_turn_logged = -1
        self._result_recorded_this_match = False
        self._auto_saved_this_match = False

        self._enqueue_reliable("START_CACHE", None)
        ctx = f" npc={self.npc_name} lv={self.npc_level}" if self.npc_name or self.npc_level else ""
        if self.deck_slot > 0:
            ctx += f" deck={self.deck_slot}"
        self.log_event(f"MATCH_START map={map_name}{ctx}")

    def _finish_previous_match_before_rollover(self) -> Optional[Path]:
        """Finalize saved match (if marked saved) OR wipe unsaved cache before starting a new match."""
        if self.state == RecorderState.STANDBY:
            return None
        finalized_path: Optional[Path] = None
        if self.saved_dir is not None:
            finalized_path = self._sync_cache_to_dir(self.saved_dir)
        else:
            self._enqueue_reliable("CLOSE_FILES", None)
            self._q.join()
            self._wipe_cache_dir_sync()
            self.matches_cleared += 1
        return finalized_path

    def _should_rollover(self, phase: GamePhase, turn_left: int) -> bool:
        """Detect unambiguously when a brand-new match has started after the previous match."""
        if self.state == RecorderState.STANDBY:
            return False
        if phase == GamePhase.MULLIGAN and (self._saw_active_play or self._saw_result_skip):
            return True
        if phase == GamePhase.TURN_HAND and self._turn12_streak >= 3:
            if self._min_turn_seen <= 11 or self._saw_result_skip:
                return True
        return False

    def log_event(self, text: str) -> None:
        if self.state == RecorderState.STANDBY:
            return
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self._enqueue_reliable("LOG", f"[{ts}] {text}")

    def on_frame(
        self,
        packet: TableturfStatePacket,
        map_name: str,
        raw_frame: Optional[np.ndarray] = None,
        overlay_frame: Optional[np.ndarray] = None,
        fsm_log: str = "",
        ai_summary: str = "",
        hand_settled: bool = False,
        now: Optional[float] = None,
    ) -> Optional[str]:
        """Feed one frame into the per-match auto-recorder.

        Returns an optional short console notification string on match start/rollover/end.
        """
        if self._closed:
            return None
        t = time.monotonic() if now is None else float(now)
        phase = packet.game_phase
        turn_left = int(packet.turn_left)
        notice: Optional[str] = None

        if phase == GamePhase.TURN_HAND and turn_left == 12:
            self._turn12_streak += 1
        else:
            self._turn12_streak = 0

        # 1. Start first match from STANDBY when entering an active match phase
        if self.state == RecorderState.STANDBY:
            if phase in (GamePhase.MULLIGAN, GamePhase.TURN_HAND, GamePhase.TURN_BOARD):
                self._begin_new_match(map_name, t)
                notice = f"[REC] Auto-caching match data (map={map_name}; press [s] to save)"
            else:
                return None

        # 2. Detect new match rollover -> finalize saved match OR auto-clear unsaved cache!
        elif self._should_rollover(phase, turn_left):
            was_saved = self.saved_dir is not None
            prev_saved = self._finish_previous_match_before_rollover()
            self._begin_new_match(map_name, t)
            if was_saved and prev_saved is not None:
                notice = (
                    f"[REC] New match started -> synced saved match to {prev_saved}; "
                    f"caching new match ({map_name})"
                )
            else:
                notice = (
                    f"[REC] New match started -> auto-cleared previous unsaved cache; "
                    f"caching new match ({map_name})"
                )

        # Avoid polluting previous match's map_name during 2-frame debounce of a new Turn-12 match
        pending_turn12_rollover = (
            phase == GamePhase.TURN_HAND
            and turn_left == 12
            and (self._min_turn_seen <= 11 or self._saw_result_skip)
        )
        if (
            self.state == RecorderState.RECORDING
            and not pending_turn12_rollover
            and map_name
            and map_name != self.map_name
        ):
            self.log_event(f"MAP_SWITCH {self.map_name} -> {map_name}")
            self.map_name = map_name

        # Track match progression flags
        if phase in (GamePhase.TURN_HAND, GamePhase.TURN_BOARD) and not pending_turn12_rollover:
            self._saw_active_play = True
            if 1 <= turn_left <= 12 and turn_left < self._min_turn_seen:
                self._min_turn_seen = turn_left
        elif phase == GamePhase.RESULT_SKIP:
            self._saw_result_skip = True
            if self._result_skip_since is None:
                self._result_skip_since = t

        # Stop writing idle lobby packets after RESULT_SKIP completes (keep cache intact for [s]!)
        if self.state == RecorderState.RECORDING and self._saw_result_skip:
            left_result = phase == GamePhase.IDLE_OR_LOADING
            result_elapsed = (
                (t - self._result_skip_since) if self._result_skip_since is not None else 0.0
            )
            if left_result or result_elapsed >= self.post_result_sec:
                self.log_event("MATCH_END entering POST_MATCH buffer hold")
                self._enqueue_reliable("FLUSH", None)
                self.state = RecorderState.POST_MATCH
                if self.saved_dir is not None:
                    self._sync_cache_to_dir(self.saved_dir)
                if notice is None:
                    if self.saved_dir is not None:
                        notice = f"[REC] Match finished -> updated saved match in {self.saved_dir}"
                    else:
                        notice = "[REC] Match finished (press [s] to save before next match starts)"
                return notice

        if self.state != RecorderState.RECORDING or pending_turn12_rollover:
            return notice

        # 3. Record 1016B state packet
        raw_pkt = packet.pack()
        if len(raw_pkt) == PACKET_SIZE:
            self._enqueue_reliable("PKT", raw_pkt)
            self.packets_recorded += 1

        # 4. Log phase/turn transitions and new FSM logs
        if phase != self._last_phase_logged or turn_left != self._last_turn_logged:
            ai_part = f" | {ai_summary}" if ai_summary else ""
            self.log_event(
                f"STATE seq={packet.seq_num} phase={phase.name} turn={turn_left} "
                f"sp={packet.my_sp} sp_act={packet.special_active} cur={packet.cursor_slot}{ai_part}"
            )
            self._last_phase_logged = phase
            self._last_turn_logged = turn_left

        is_anomaly_log = False
        if fsm_log and fsm_log != self._last_fsm_log_seen:
            self._last_fsm_log_seen = fsm_log
            self.log_event(f"FSM {fsm_log}")
            low = fsm_log.lower()
            if any(tok in low for tok in ("timeout", "cancel", "retries", "reset")):
                is_anomaly_log = True

        # 5. Auto-capture lossless 1080p keyframes once per settled turn & on FSM anomalies
        if raw_frame is not None and self._q.qsize() < int(self._q.maxsize * 0.85):
            if (
                phase == GamePhase.TURN_HAND
                and hand_settled
                and 1 <= turn_left <= 12
                and turn_left not in self._captured_turns
            ):
                self._captured_turns.add(turn_left)
                self._enqueue_reliable(
                    "KEYFRAME", (f"turn_{turn_left:02d}_seq{packet.seq_num}_raw.png", raw_frame.copy())
                )
                if overlay_frame is not None:
                    self._enqueue_reliable(
                        "KEYFRAME",
                        (f"turn_{turn_left:02d}_seq{packet.seq_num}_overlay.png", overlay_frame.copy()),
                    )
                self.keyframes_recorded += 1
            elif is_anomaly_log and self._anomaly_count < self.max_anomaly_keyframes:
                self._anomaly_count += 1
                idx = self._anomaly_count
                self._enqueue_reliable(
                    "KEYFRAME", (f"anom_{idx:02d}_t{turn_left:02d}_seq{packet.seq_num}_raw.png", raw_frame.copy())
                )
                if overlay_frame is not None:
                    self._enqueue_reliable(
                        "KEYFRAME",
                        (f"anom_{idx:02d}_t{turn_left:02d}_seq{packet.seq_num}_overlay.png", overlay_frame.copy()),
                    )
                self.keyframes_recorded += 1

        return notice

    # ------------------------------------------------------------------
    # Result Outcome Hook, Save Hotkey & Status HUD
    # ------------------------------------------------------------------

    def on_match_result(
        self,
        outcome: str,
        result_ready: bool = True,
        raw_frame: Optional[np.ndarray] = None,
        overlay_frame: Optional[np.ndarray] = None,
        *,
        npc_name: str = "",
        deck_slot: int = 0,
        deck_name: str = "",
        extra: str = "",
    ) -> Optional[str]:
        """Record final match outcome on RESULT_SCORE and auto-save per configured outcome policy.

        - LOSE & DRAW: full archive (packets.bin, events.log, meta.json, keyframes/) when auto_save_losses=True.
        - WIN: lightweight archive (packets.bin, events.log, meta.json; no keyframes/) when auto_save_wins=True.
        """
        if self._closed or self.state == RecorderState.STANDBY or self.packets_recorded == 0:
            return None
        norm = str(outcome).strip().upper()
        if not result_ready or norm not in ("WIN", "LOSE", "DRAW"):
            return None

        if not self._result_recorded_this_match:
            self._result_recorded_this_match = True
            self.match_outcome = norm
            if npc_name and npc_name.strip() and not self.npc_name:
                self.npc_name = npc_name.strip()
            if deck_slot > 0 and not self.deck_slot:
                self.deck_slot = int(deck_slot)
                if deck_name and deck_name.strip():
                    self.deck_name = deck_name.strip()
            elif deck_name and deck_name.strip() and not self.deck_name:
                self.deck_name = deck_name.strip()
            ctx = f" npc={self.npc_name} lv={self.npc_level}" if self.npc_name or self.npc_level else ""
            if self.deck_slot > 0:
                ctx += f" deck={self.deck_slot}"
            if extra.strip():
                ctx += f" {extra.strip()}"
            self.log_event(f"MATCH_RESULT outcome={norm}{ctx}")
            will_auto_save_lightweight_win = (
                norm == "WIN" and self.auto_save_wins and self.saved_dir is None
            )
            if (
                raw_frame is not None
                and not will_auto_save_lightweight_win
                and self._q.qsize() < int(self._q.maxsize * 0.90)
            ):
                self._enqueue_reliable(
                    "KEYFRAME", (f"result_{norm.lower()}_raw.png", raw_frame.copy())
                )
                if overlay_frame is not None:
                    self._enqueue_reliable(
                        "KEYFRAME", (f"result_{norm.lower()}_overlay.png", overlay_frame.copy())
                    )
                self.keyframes_recorded += 1

            # If already saved manually earlier during this match, sync outcome + result screenshot
            if self.saved_dir is not None:
                self._sync_cache_to_dir(self.saved_dir)

        if not self._auto_saved_this_match:
            if self.auto_save_losses and norm in ("LOSE", "DRAW"):
                self._auto_saved_this_match = True
                already_saved = self.saved_dir is not None
                reason = "auto_loss" if norm == "LOSE" else "auto_draw"
                saved_path = self.save_current_match(reason=reason, tag=norm, lightweight=False)
                if saved_path is not None:
                    if not already_saved:
                        if norm == "LOSE":
                            self.losses_auto_saved += 1
                        else:
                            self.draws_auto_saved += 1
                    label = "LOSS" if norm == "LOSE" else "DRAW"
                    return (
                        f"[REC] Auto-saved {label} match -> {saved_path} "
                        f"(map={self.map_name}, packets={self.packets_recorded}, "
                        f"keyframes={self.keyframes_recorded})"
                    )
            elif self.auto_save_wins and norm == "WIN":
                self._auto_saved_this_match = True
                already_saved = self.saved_dir is not None
                saved_path = self.save_current_match(reason="auto_win", tag="WIN", lightweight=True)
                if saved_path is not None:
                    if not already_saved:
                        self.wins_auto_saved += 1
                    mode_str = self.archive_mode or "lightweight"
                    kf_cnt = 0 if mode_str == "lightweight" else self.keyframes_recorded
                    return (
                        f"[REC] Auto-saved WIN match ({mode_str}) -> {saved_path} "
                        f"(map={self.map_name}, packets={self.packets_recorded}, "
                        f"keyframes={kf_cnt})"
                    )
        return None

    def _write_meta(self, dst_dir: Path, *, archive_mode: str = "full") -> None:
        is_lightweight = archive_mode == "lightweight"
        meta = {
            "map_name": self.map_name,
            "match_start_ts": self.match_start_ts,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "state": self.state.value,
            "outcome": self.match_outcome,
            "save_reason": self.save_reason or "manual",
            "archive_mode": archive_mode,
            "has_keyframes": not is_lightweight,
            "npc_name": self.npc_name,
            "npc_level": self.npc_level,
            "deck_slot": self.deck_slot,
            "deck_name": self.deck_name,
            "min_turn_seen": None if self._min_turn_seen == 99 else self._min_turn_seen,
            "packets_recorded": self.packets_recorded,
            "keyframes_recorded": 0 if is_lightweight else self.keyframes_recorded,
        }
        (dst_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _sync_cache_to_dir(
        self, dst_dir: Path, *, include_keyframes: Optional[bool] = None
    ) -> Path:
        """Flush buffered files and copy match cache cleanly into dst_dir."""
        if include_keyframes is None:
            include_keyframes = self.archive_mode != "lightweight"
        self._enqueue_reliable("FLUSH", None)
        self._q.join()

        dst_dir.mkdir(parents=True, exist_ok=True)
        if self.cache_dir.exists():
            for item in self.cache_dir.iterdir():
                if not include_keyframes and item.name == "keyframes":
                    continue
                target = dst_dir / item.name
                if item.is_dir():
                    shutil.copytree(item, target, dirs_exist_ok=True)
                else:
                    shutil.copy2(item, target)
        archive_mode = "full" if include_keyframes else "lightweight"
        self._write_meta(dst_dir, archive_mode=archive_mode)
        return dst_dir

    def save_current_match(
        self,
        reason: str = "manual",
        tag: str = "",
        lightweight: bool = False,
    ) -> Optional[Path]:
        """Save the current (or just-finished) match permanently to save_root."""
        if self.state == RecorderState.STANDBY or self.packets_recorded == 0:
            return None

        want_mode = "lightweight" if lightweight else "full"
        if self.saved_dir is None:
            safe_map = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in self.map_name)
            safe_tag = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in tag).strip("_")
            ts = self.match_start_ts or datetime.now().strftime("%Y%m%d_%H%M%S")
            stem = f"match_{ts}_{safe_map}_{safe_tag}" if safe_tag else f"match_{ts}_{safe_map}"
            cand = self.save_root / stem
            suffix = 2
            while cand.exists():
                cand = self.save_root / f"{stem}_{suffix}"
                suffix += 1
            self.saved_dir = cand
            self.save_reason = reason or "manual"
            self.archive_mode = want_mode
            self.matches_saved += 1
        else:
            if not self.save_reason:
                self.save_reason = reason or "manual"
            if not self.archive_mode:
                self.archive_mode = want_mode
            elif self.archive_mode != "full" and want_mode == "full":
                self.archive_mode = "full"

        effective_reason = self.save_reason or reason or "manual"
        if effective_reason == "auto_loss":
            log_tag = "AUTO_SAVED_LOSS"
        elif effective_reason == "auto_draw":
            log_tag = "AUTO_SAVED_DRAW"
        elif effective_reason == "auto_win":
            log_tag = "AUTO_SAVED_WIN_LITE" if self.archive_mode == "lightweight" else "AUTO_SAVED_WIN"
        else:
            log_tag = "USER_SAVED"
        self.log_event(f"{log_tag} mode={self.archive_mode} -> {self.saved_dir.name}")
        return self._sync_cache_to_dir(
            self.saved_dir, include_keyframes=(self.archive_mode != "lightweight")
        )

    def get_hud_status(self, now: Optional[float] = None) -> Dict[str, object]:
        t = time.monotonic() if now is None else float(now)
        dur = max(0.0, t - self.match_start_wall) if self.match_start_wall > 0.0 else 0.0
        return {
            "state": self.state.value,
            "saved": self.saved_dir is not None,
            "save_reason": self.save_reason,
            "archive_mode": self.archive_mode,
            "auto_save_losses": self.auto_save_losses,
            "auto_save_wins": self.auto_save_wins,
            "losses_auto_saved": self.losses_auto_saved,
            "draws_auto_saved": self.draws_auto_saved,
            "wins_auto_saved": self.wins_auto_saved,
            "outcome": self.match_outcome,
            "duration_sec": dur,
            "packets": self.packets_recorded,
            "saved_name": self.saved_dir.name if self.saved_dir is not None else "",
        }

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self.saved_dir is not None and self.state != RecorderState.STANDBY:
                self._sync_cache_to_dir(self.saved_dir)
        except Exception:
            pass
        self._closed = True
        try:
            self._q.put(("QUIT", None))
            self._worker.join(timeout=3.0)
        except Exception:
            pass
        # Always remove temporary cache on exit so unsaved recordings leave zero disk residue
        self._wipe_cache_dir_sync()

    def __enter__(self) -> "MatchAutoRecorder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
