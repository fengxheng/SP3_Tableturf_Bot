"""Unit tests for the STM32F103 serial HID command protocol and SerialHidGamepad client."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_PC_DIR = _ROOT / "platform" / "pc"
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from hid_serial import (
    ACK_FRAME_SIZE,
    ACK_HDR0,
    ACK_HDR1,
    CMD_FRAME_SIZE,
    CMD_HDR0,
    CMD_HDR1,
    FLAG_USE_STICKS,
    STICK_CENTER,
    Btn,
    Hat,
    SerialAckStatus,
    SerialCmdType,
    SerialHidFsmAdapter,
    SerialHidGamepad,
    UsbState,
    pack_cmd_frame,
    resolve_button_action,
    unpack_ack_frame,
)
from protocol import (
    BOARD_MAX_SIZE,
    BoardCell,
    CardCell,
    GamePhase,
    HandCardInfo,
    TableturfStatePacket,
    crc16_ccitt,
)
from py_bridge import AIActionType, CtrlState, FSMTimingConfig, TableturfCoreBridge, TableturfCoreFSM
from vision.config import create_default_config
from vision.debug_overlay import render_debug_overlay
import numpy as np


class _FakeStm32Serial:
    """In-memory mock mimicking STM32F103 serial_cmd.c binary framing + CRC16 validation."""

    def __init__(self, queue_limit: int = 64, fail_first_n_full: int = 0) -> None:
        self.is_open = True
        self.tx_from_stm32 = bytearray()
        self.received_cmds: list[tuple[int, int, int, int, int, int, int]] = []
        self.received_sticks: list[tuple[int, int, int, int]] = []
        self.queue_count = 0
        self.usb_state = UsbState.READY
        self.queue_limit = queue_limit
        self._fail_full_left = fail_first_n_full

    def _emit_ack(self, cmd: int, seq: int, status: SerialAckStatus) -> None:
        body = struct.pack(
            "<2B6B",
            ACK_HDR0,
            ACK_HDR1,
            cmd,
            seq,
            int(status),
            self.queue_count,
            int(self.usb_state),
            0,
        )
        crc = crc16_ccitt(body)
        self.tx_from_stm32.extend(body + struct.pack("<H", crc))

    def write(self, data: bytes) -> int:
        assert len(data) == CMD_FRAME_SIZE
        h0, h1, cmd, seq, btns, hat, flags, lx, ly, rx, ry, hold_ms, rel_ms, rx_crc = struct.unpack(
            "<2BBBH6BHHH", data
        )
        assert (h0, h1) == (CMD_HDR0, CMD_HDR1)
        calc_crc = crc16_ccitt(data[:-2])
        if calc_crc != rx_crc:
            self._emit_ack(cmd, seq, SerialAckStatus.BAD_CRC)
            return len(data)

        if cmd == SerialCmdType.PUSH_BTN:
            if self._fail_full_left > 0 or self.queue_count >= self.queue_limit:
                self._fail_full_left = max(0, self._fail_full_left - 1)
                self._emit_ack(cmd, seq, SerialAckStatus.QUEUE_FULL)
                return len(data)
            self.queue_count += 1
            self.received_cmds.append((cmd, btns, hat, flags, lx, hold_ms, rel_ms))
            self.received_sticks.append((lx, ly, rx, ry))
            self._emit_ack(cmd, seq, SerialAckStatus.OK)
        elif cmd == SerialCmdType.CLEAR:
            self.queue_count = 0
            self._emit_ack(cmd, seq, SerialAckStatus.OK)
        elif cmd == SerialCmdType.QUERY:
            self._emit_ack(cmd, seq, SerialAckStatus.OK)
        elif cmd == SerialCmdType.PAIR_LR:
            self.queue_count += 1
            self.received_cmds.append((cmd, Btn.L | Btn.R, Hat.NEUTRAL, 0, STICK_CENTER, 80, 120))
            self._emit_ack(cmd, seq, SerialAckStatus.OK)
        elif cmd == SerialCmdType.SELFTEST:
            self.queue_count = min(255, hold_ms or 100)
            self._emit_ack(cmd, seq, SerialAckStatus.OK)
        else:
            self._emit_ack(cmd, seq, SerialAckStatus.BAD_CMD)
        return len(data)

    def read(self, n: int = 1) -> bytes:
        out = bytes(self.tx_from_stm32[:n])
        del self.tx_from_stm32[:n]
        return out

    def reset_input_buffer(self) -> None:
        self.tx_from_stm32.clear()

    def close(self) -> None:
        self.is_open = False


def test_cmd_frame_packing_and_crc16() -> None:
    frame = pack_cmd_frame(
        SerialCmdType.PUSH_BTN,
        seq=7,
        btns=Btn.A | Btn.X,
        hat=Hat.RIGHT,
        hold_ms=40,
        release_ms=48,
        lx=0x20,
        ly=0xE0,
        use_sticks=True,
    )
    assert len(frame) == CMD_FRAME_SIZE == 18
    h0, h1, cmd, seq, btns, hat, flags, lx, ly, rx, ry, hold_ms, rel_ms, crc = struct.unpack(
        "<2BBBH6BHHH", frame
    )
    assert (h0, h1) == (0xAA, 0x56)
    assert cmd == SerialCmdType.PUSH_BTN
    assert seq == 7
    assert btns == (Btn.A | Btn.X)
    assert hat == Hat.RIGHT
    assert flags == FLAG_USE_STICKS
    assert (lx, ly, rx, ry) == (0x20, 0xE0, 0x80, 0x80)
    assert (hold_ms, rel_ms) == (40, 48)
    assert crc == crc16_ccitt(frame[:16])


def test_ack_unpack_validates_header_and_crc() -> None:
    body = struct.pack("<2B6B", ACK_HDR0, ACK_HDR1, SerialCmdType.QUERY, 3, 0, 5, UsbState.READY, 0)
    good = body + struct.pack("<H", crc16_ccitt(body))
    ack = unpack_ack_frame(good)
    assert len(good) == ACK_FRAME_SIZE == 10
    assert ack.cmd == SerialCmdType.QUERY
    assert ack.seq == 3
    assert ack.status == SerialAckStatus.OK
    assert ack.queue_count == 5
    assert ack.usb_state == UsbState.READY
    assert not ack.is_queue_empty

    bad_crc = bytearray(good)
    bad_crc[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC16 mismatch"):
        unpack_ack_frame(bad_crc)


def test_serial_hid_gamepad_lifecycle_and_queue_full_retry() -> None:
    mock_ser = _FakeStm32Serial(fail_first_n_full=2)
    # Prepend stray noise bytes before ACK to ensure resync works
    mock_ser.tx_from_stm32.extend(b"OK BOOT\r\n")

    with SerialHidGamepad(serial_obj=mock_ser, timeout=0.5) as pad:
        st = pad.query_status()
        assert st.usb_state == UsbState.READY
        assert st.is_queue_empty

        # Push should automatically retry through 2 QUEUE_FULL ACKs and succeed
        ack = pad.push_btn(btns=Btn.A, hat=Hat.NEUTRAL, hold_ms=40, release_ms=48)
        assert ack.status == SerialAckStatus.OK
        assert ack.queue_count == 1
        assert not pad.is_queue_empty()

        # Pair (default L+R + auto A confirm -> +2 actions) & Clear
        ack_pair = pad.pair_lr()
        assert ack_pair.queue_count == 3
        assert mock_ser.received_cmds[-2][1] == int(Btn.L | Btn.R)
        assert mock_ser.received_cmds[-1][1] == int(Btn.A)
        ack_clr = pad.clear_queue()
        assert ack_clr.is_queue_empty
        assert pad.is_queue_empty()

        # Pair without auto-confirm A -> single PAIR_LR frame
        ack_lr_only = pad.pair_lr(confirm_a=False)
        assert ack_lr_only.queue_count == 1
        pad.clear_queue()


def test_c99_fsm_closed_loop_with_serial_hid_adapter_and_overlay() -> None:
    """End-to-end integration: C99 TableturfCoreFSM -> SerialHidFsmAdapter -> mock STM32."""
    bridge = TableturfCoreBridge()
    mock_ser = _FakeStm32Serial()

    # Build a clean 9x9 playable board with our initial tile at (13, 13) and 1 valid 2x1 card in slot 1
    board = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8)
    board[10:17, 10:17] = int(BoardCell.EMPTY)
    board[13, 13] = int(BoardCell.MY_SPECIAL)
    board[11, 13] = int(BoardCell.ENEMY_SPECIAL)

    g = np.zeros((8, 8), dtype=np.uint8)
    g[0, 0] = int(CardCell.NORMAL)
    g[0, 1] = int(CardCell.NORMAL)
    hand = [HandCardInfo() for _ in range(4)]
    hand[1] = HandCardInfo(valid=1, sp_cost=1, cell_count=2, grid=g)

    pkt = TableturfStatePacket(
        seq_num=10,
        game_phase=GamePhase.TURN_HAND,
        turn_left=12,
        my_sp=0,
        special_active=0,
        cursor_slot=0,
        board_center_row=13,
        board_center_col=13,
        hand=hand,
        board=board,
    )

    now_ms = [1000]
    logs: list[str] = []

    with SerialHidGamepad(serial_obj=mock_ser, timeout=0.5) as pad:
        adapter = SerialHidFsmAdapter(pad, poll_interval_s=0.0)
        timing = FSMTimingConfig.for_capture_card()
        fsm = TableturfCoreFSM(
            bridge,
            push_btn=adapter.push_btn,
            is_queue_empty=adapter.is_queue_empty,
            clear_queue=adapter.clear_queue,
            get_tick_ms=lambda: now_ms[0],
            on_log=logs.append,
            timing=timing,
        )

        assert fsm.state == CtrlState.IDLE

        # 1. TURN_HAND -> computes move & enqueues first-stage placement macro
        st = fsm.step(pkt)
        assert st == CtrlState.EXEC_MACRO
        dec = fsm.active_decision
        assert dec.action_type == AIActionType.PLACE
        assert dec.card_slot == 1
        assert adapter.total_pushed >= 2  # at least nav RIGHT + press A

        # 2. Simulate STM32 finishing the button queue -> transitions to WAIT_SETTLE
        mock_ser.queue_count = 0
        st = fsm.step(pkt)
        assert st == CtrlState.WAIT_SETTLE

        # 3. Advance past settle_wait_ms -> transitions to VISUAL_VERIFY
        now_ms[0] += timing.settle_wait_ms + 10
        pkt.seq_num = 11
        pkt.game_phase = GamePhase.TURN_BOARD
        st = fsm.step(pkt)
        assert st == CtrlState.VISUAL_VERIFY

        # 4. New frame reports preview off by (-1 row, +1 col) -> pushes delta adjustment & returns EXEC_MACRO
        prev_pushed = adapter.total_pushed
        pkt.seq_num = 12
        pkt.preview_row = dec.anchor_row - 1
        pkt.preview_col = dec.anchor_col + 1
        st = fsm.step(pkt)
        assert st == CtrlState.EXEC_MACRO
        assert fsm.verify_retries == 1
        assert adapter.total_pushed == prev_pushed + 2  # 1x LEFT + 1x DOWN

        # 5. Drain adjustment queue -> WAIT_SETTLE -> VISUAL_VERIFY -> exact match -> confirms A!
        mock_ser.queue_count = 0
        assert fsm.step(pkt) == CtrlState.WAIT_SETTLE
        now_ms[0] += timing.settle_wait_ms + 10
        assert fsm.step(pkt) == CtrlState.VISUAL_VERIFY

        pkt.seq_num = 13
        pkt.preview_row = dec.anchor_row
        pkt.preview_col = dec.anchor_col
        st = fsm.step(pkt)
        assert st == CtrlState.WAIT_NEXT_TURN
        # Last button pushed must be confirm A
        assert mock_ser.received_cmds[-1][1] == int(Btn.A)

        # 6. Turn decrements -> back to IDLE
        pkt.seq_num = 14
        pkt.turn_left = 11
        pkt.game_phase = GamePhase.TURN_HAND
        assert fsm.step(pkt) == CtrlState.IDLE

        # 7. Verify debug overlay renders cleanly with fsm_status HUD
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        vis = render_debug_overlay(
            frame,
            create_default_config(),
            pkt,
            fps=30.0,
            ai_moves=[dec],
            fsm_status={
                "enabled": True,
                "state": fsm.state.name,
                "port": "COM6",
                "usb_state": adapter.last_usb_state.name,
                "queue": adapter.last_queue_count,
                "sent": adapter.total_pushed,
                "target": "Target: test",
                "last_log": fsm.last_log,
            },
        )
        assert vis.shape == frame.shape
        assert len(logs) >= 3


def test_c99_fsm_relocate_to_clear_zone_and_replan() -> None:
    """Verify Python ctypes TableturfCoreFSM relocates out of PREVIEW_NONE occlusion and replans."""
    from protocol import PREVIEW_NONE

    bridge = TableturfCoreBridge()
    mock_ser = _FakeStm32Serial()

    # Z-shaped Thunder-Point-like board with burning MY_SPECIAL at bottom-left corner (23, 5)
    board = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8)
    board[8:24, 5:13] = int(BoardCell.EMPTY)
    board[1:17, 13:21] = int(BoardCell.EMPTY)
    board[20, 8] = int(BoardCell.MY_SPECIAL)
    board[21, 8] = int(BoardCell.MY_NORMAL)
    board[22, 5] = int(BoardCell.MY_NORMAL)
    board[22, 6] = int(BoardCell.MY_NORMAL)
    board[23, 5] = int(BoardCell.MY_SPECIAL)
    board[23, 6] = int(BoardCell.MY_NORMAL)

    # 3-cell Splat Bomb in slot 0
    g = np.zeros((8, 8), dtype=np.uint8)
    g[3, 4] = int(CardCell.SPECIAL)
    g[4, 3] = int(CardCell.NORMAL)
    g[4, 4] = int(CardCell.NORMAL)
    hand = [HandCardInfo(valid=1, sp_cost=1, cell_count=3, grid=g)] + [HandCardInfo() for _ in range(3)]

    pkt = TableturfStatePacket(
        seq_num=1,
        game_phase=GamePhase.TURN_HAND,
        turn_left=5,
        my_sp=1,
        special_active=0,
        cursor_slot=0,
        board_center_row=13,
        board_center_col=13,
        hand=hand,
        board=board,
    )

    now_ms = [1000]
    logs: list[str] = []

    with SerialHidGamepad(serial_obj=mock_ser, timeout=0.5) as pad:
        adapter = SerialHidFsmAdapter(pad, poll_interval_s=0.0)
        timing = FSMTimingConfig.for_capture_card()
        fsm = TableturfCoreFSM(
            bridge,
            push_btn=adapter.push_btn,
            is_queue_empty=adapter.is_queue_empty,
            clear_queue=adapter.clear_queue,
            get_tick_ms=lambda: now_ms[0],
            on_log=logs.append,
            timing=timing,
        )

        # 1. Start placement -> initial open-loop macro
        assert fsm.step(pkt) == CtrlState.EXEC_MACRO
        dec = fsm.active_decision
        assert dec.action_type == AIActionType.PLACE

        # Simulate card landing at occluded bottom-left corner (19, 2) -> PREVIEW_NONE
        card_r, card_c = 19, 2
        mock_ser.queue_count = 0
        assert fsm.step(pkt) == CtrlState.WAIT_SETTLE
        now_ms[0] += timing.settle_wait_ms + 10
        pkt.seq_num = 2
        pkt.game_phase = GamePhase.TURN_BOARD
        pkt.preview_row = PREVIEW_NONE
        pkt.preview_col = PREVIEW_NONE
        assert fsm.step(pkt) == CtrlState.VISUAL_VERIFY

        # 2. PREVIEW_NONE timeout -> relocates to clear zone (D-pad only, NO B cancel!)
        pkt.seq_num = 3
        assert fsm.step(pkt) == CtrlState.VISUAL_VERIFY
        cmd_before = len(mock_ser.received_cmds)
        now_ms[0] += timing.preview_timeout_ms + 10
        pkt.seq_num = 4
        assert fsm.step(pkt) == CtrlState.EXEC_MACRO
        assert fsm.relocate_retries == 1
        assert "relocate" in fsm.last_log

        reloc_cmds = mock_ser.received_cmds[cmd_before:]
        assert len(reloc_cmds) >= 2
        assert all(c[1] == 0 for c in reloc_cmds)
        dr = sum(1 for c in reloc_cmds if c[2] == int(Hat.DOWN)) - sum(
            1 for c in reloc_cmds if c[2] == int(Hat.UP)
        )
        dc = sum(1 for c in reloc_cmds if c[2] == int(Hat.RIGHT)) - sum(
            1 for c in reloc_cmds if c[2] == int(Hat.LEFT)
        )
        card_r += dr
        card_c += dc

        # 3. Settle in clear zone -> Vision locks (card_r, card_c) -> FSM replans to exact target!
        mock_ser.queue_count = 0
        assert fsm.step(pkt) == CtrlState.WAIT_SETTLE
        now_ms[0] += timing.settle_wait_ms + 10
        assert fsm.step(pkt) == CtrlState.VISUAL_VERIFY

        cmd_before = len(mock_ser.received_cmds)
        pkt.seq_num = 5
        pkt.preview_row = card_r
        pkt.preview_col = card_c
        assert fsm.step(pkt) == CtrlState.EXEC_MACRO
        assert fsm.verify_retries == 1
        assert "replan" in fsm.last_log

        replan_cmds = mock_ser.received_cmds[cmd_before:]
        dr2 = sum(1 for c in replan_cmds if c[2] == int(Hat.DOWN)) - sum(
            1 for c in replan_cmds if c[2] == int(Hat.UP)
        )
        dc2 = sum(1 for c in replan_cmds if c[2] == int(Hat.RIGHT)) - sum(
            1 for c in replan_cmds if c[2] == int(Hat.LEFT)
        )
        card_r += dr2
        card_c += dc2
        assert (card_r, card_c) == (dec.anchor_row, dec.anchor_col)

        # 4. Arrive at exact target -> Vision verifies -> FSM confirms A!
        mock_ser.queue_count = 0
        assert fsm.step(pkt) == CtrlState.WAIT_SETTLE
        now_ms[0] += timing.settle_wait_ms + 10
        assert fsm.step(pkt) == CtrlState.VISUAL_VERIFY
        pkt.seq_num = 6
        pkt.preview_row = card_r
        pkt.preview_col = card_c
        assert fsm.step(pkt) == CtrlState.WAIT_NEXT_TURN
        assert mock_ser.received_cmds[-1][1] == int(Btn.A)


def test_c99_fsm_rejected_move_blacklist_and_notify_via_bridge() -> None:
    """Verify TableturfCoreFSM.notify_move_rejected(), rejected_count, and #1->#2 fallback."""
    bridge = TableturfCoreBridge()
    mock_ser = _FakeStm32Serial()

    board = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8)
    board[5, 5] = int(BoardCell.MY_NORMAL)
    board[5, 6] = int(BoardCell.EMPTY)
    board[6, 5] = int(BoardCell.EMPTY)

    g = np.zeros((8, 8), dtype=np.uint8)
    g[0, 0] = int(CardCell.NORMAL)
    hand = [HandCardInfo(valid=1, sp_cost=1, cell_count=1, grid=g)] + [HandCardInfo() for _ in range(3)]

    pkt = TableturfStatePacket(
        seq_num=1,
        game_phase=GamePhase.TURN_HAND,
        turn_left=8,
        my_sp=0,
        special_active=0,
        cursor_slot=0,
        board_center_row=13,
        board_center_col=13,
        hand=hand,
        board=board,
    )

    now_ms = [1000]
    w = bridge.get_default_weights()
    for st in w.stages:
        st.pass_threshold = -100000
    with SerialHidGamepad(serial_obj=mock_ser, timeout=0.5) as pad:
        adapter = SerialHidFsmAdapter(pad, poll_interval_s=0.0)
        timing = FSMTimingConfig.for_capture_card()
        fsm = TableturfCoreFSM(
            bridge,
            push_btn=adapter.push_btn,
            is_queue_empty=adapter.is_queue_empty,
            clear_queue=adapter.clear_queue,
            get_tick_ms=lambda: now_ms[0],
            weights=w,
            timing=timing,
        )

        # 1. Place #1 and confirm A -> WAIT_NEXT_TURN
        assert fsm.step(pkt) == CtrlState.EXEC_MACRO
        dec1 = fsm.active_decision
        assert dec1.action_type == AIActionType.PLACE
        mock_ser.queue_count = 0
        assert fsm.step(pkt) == CtrlState.WAIT_SETTLE
        now_ms[0] += timing.settle_wait_ms + 10
        assert fsm.step(pkt) == CtrlState.VISUAL_VERIFY
        pkt.seq_num = 2
        pkt.game_phase = GamePhase.TURN_BOARD
        pkt.preview_row = dec1.anchor_row
        pkt.preview_col = dec1.anchor_col
        assert fsm.step(pkt) == CtrlState.WAIT_NEXT_TURN
        assert fsm.rejected_count == 0

        # 2. NotifyMoveRejected after >=350ms -> B cancel, blacklisted, IDLE
        mock_ser.queue_count = 0
        now_ms[0] += 400
        fsm.notify_move_rejected()
        assert fsm.state == CtrlState.IDLE
        assert fsm.rejected_count == 1
        assert mock_ser.received_cmds[-1][1] == int(Btn.B)
        # Simulate STM32 draining the B cancel from HID queue before next turn-hand step
        mock_ser.queue_count = 0

        # 3. Return to TURN_HAND -> skips #1 and chooses #2
        pkt.game_phase = GamePhase.TURN_HAND
        pkt.seq_num = 3
        assert fsm.step(pkt) == CtrlState.EXEC_MACRO
        dec2 = fsm.active_decision
        assert dec2.action_type == AIActionType.PLACE
        assert (dec2.anchor_row, dec2.anchor_col) != (dec1.anchor_row, dec1.anchor_col)


def test_resolve_button_action_all_buttons_and_combos() -> None:
    expected_buttons = {
        "Y": Btn.Y,
        "B": Btn.B,
        "A": Btn.A,
        "X": Btn.X,
        "L": Btn.L,
        "R": Btn.R,
        "ZL": Btn.ZL,
        "ZR": Btn.ZR,
        "MINUS": Btn.MINUS,
        "PLUS": Btn.PLUS,
        "LCLICK": Btn.LCLICK,
        "RCLICK": Btn.RCLICK,
        "HOME": Btn.HOME,
        "CAPTURE": Btn.CAPTURE,
    }
    for name, btn in expected_buttons.items():
        key, btns, hat = resolve_button_action(name.lower())
        assert key == name
        assert btns == int(btn)
        assert hat == int(Hat.NEUTRAL)

    # Aliases
    assert resolve_button_action("cap") == ("CAP", int(Btn.CAPTURE), int(Hat.NEUTRAL))
    assert resolve_button_action("l3") == ("L3", int(Btn.LCLICK), int(Hat.NEUTRAL))
    assert resolve_button_action("ls") == ("LS", int(Btn.LCLICK), int(Hat.NEUTRAL))
    assert resolve_button_action("r3") == ("R3", int(Btn.RCLICK), int(Hat.NEUTRAL))
    assert resolve_button_action("rs") == ("RS", int(Btn.RCLICK), int(Hat.NEUTRAL))
    assert resolve_button_action("-") == ("MINUS", int(Btn.MINUS), int(Hat.NEUTRAL))
    assert resolve_button_action("+") == ("PLUS", int(Btn.PLUS), int(Hat.NEUTRAL))

    # D-Pad and orthogonal D-Pad combos
    for dname, dhat in (
        ("UP", Hat.UP),
        ("DOWN", Hat.DOWN),
        ("LEFT", Hat.LEFT),
        ("RIGHT", Hat.RIGHT),
        ("UP_RIGHT", Hat.UP_RIGHT),
        ("DOWN_RIGHT", Hat.DOWN_RIGHT),
        ("DOWN_LEFT", Hat.DOWN_LEFT),
        ("UP_LEFT", Hat.UP_LEFT),
    ):
        key, btns, hat = resolve_button_action(dname)
        assert key == dname
        assert btns == int(Btn.NONE)
        assert hat == int(dhat)

    assert resolve_button_action("UP+RIGHT") == ("UP+RIGHT", int(Btn.NONE), int(Hat.UP_RIGHT))
    assert resolve_button_action("down + left") == ("DOWN+LEFT", int(Btn.NONE), int(Hat.DOWN_LEFT))

    # Combos (including ZR+ZL / ZL+ZR / L+R / A+B / button + direction)
    for combo in ("ZR+ZL", "ZL+ZR", "zr + zl", "ZLZR", "ZRZL"):
        _k, btns, hat = resolve_button_action(combo)
        assert btns == int(Btn.ZL | Btn.ZR)
        assert hat == int(Hat.NEUTRAL)

    assert resolve_button_action("L+R") == ("L+R", int(Btn.L | Btn.R), int(Hat.NEUTRAL))
    assert resolve_button_action("a+b") == ("A+B", int(Btn.A | Btn.B), int(Hat.NEUTRAL))
    assert resolve_button_action("A+UP") == ("A+UP", int(Btn.A), int(Hat.UP))

    # Invalid & conflicting inputs
    for bad in ("", "   ", "UNKNOWN", "UP+DOWN", "LEFT+RIGHT", "ZR+", "+ZL", "A++B"):
        with pytest.raises(ValueError):
            resolve_button_action(bad)


def test_push_raw_sticks_and_adapter_queue_full_retry() -> None:
    mock_ser = _FakeStm32Serial(fail_first_n_full=2)

    with SerialHidGamepad(serial_obj=mock_ser, timeout=0.5) as pad:
        ack = pad.push_raw(
            btns=Btn.NONE,
            hat=Hat.NEUTRAL,
            lx=0x10,
            ly=0x20,
            rx=0xE0,
            ry=0xF0,
            hold_ms=120,
            release_ms=0,
        )
        assert ack.status == SerialAckStatus.OK
        assert mock_ser.received_cmds[-1] == (
            SerialCmdType.PUSH_BTN,
            int(Btn.NONE),
            int(Hat.NEUTRAL),
            FLAG_USE_STICKS,
            0x10,
            120,
            0,
        )
        assert mock_ser.received_sticks[-1] == (0x10, 0x20, 0xE0, 0xF0)

        adapter = SerialHidFsmAdapter(pad, poll_interval_s=0.0)
        ok = adapter.push_raw(
            btns=Btn.A,
            hat=Hat.UP,
            lx=0,
            ly=255,
            rx=128,
            ry=64,
            hold_ms=120,
            release_ms=0,
        )
        assert ok is True
        assert adapter.total_pushed == 1
        assert mock_ser.received_cmds[-1] == (
            SerialCmdType.PUSH_BTN,
            int(Btn.A),
            int(Hat.UP),
            FLAG_USE_STICKS,
            0,
            120,
            0,
        )
        assert mock_ser.received_sticks[-1] == (0, 255, 128, 64)
