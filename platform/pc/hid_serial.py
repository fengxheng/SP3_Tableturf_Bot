"""PC-side Serial HID Gamepad controller & Step 4 Switch verification tool.

Communicates with the STM32F103C8T6 HORI Pokken USB HID firmware
(platform/stm32f103_hid) over USART1 (115200 8N1) using CRC16-CCITT
18-byte binary command frames (header 0xAA 0x56) and 10-byte ACKs (0x55 0xAA).

Usage examples:
    uv run python platform/pc/hid_serial.py --list-ports
    uv run python platform/pc/hid_serial.py --port COM5 --status
    uv run python platform/pc/hid_serial.py --port COM5 --pair
    uv run python platform/pc/hid_serial.py --port COM5 --stress-test 100
    uv run python platform/pc/hid_serial.py --port COM5 --interactive
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Optional

_PC_DIR = Path(__file__).resolve().parent
if str(_PC_DIR) not in sys.path:
    sys.path.insert(0, str(_PC_DIR))

from protocol import crc16_ccitt

# ---------------------------------------------------------------------------
# Binary Framing Constants (bit-identical to stm32f103_hid/Core/Inc/serial_cmd.h)
# ---------------------------------------------------------------------------

CMD_HDR0 = 0xAA
CMD_HDR1 = 0x56
ACK_HDR0 = 0x55
ACK_HDR1 = 0xAA

CMD_FRAME_SIZE = 18
ACK_FRAME_SIZE = 10

_CMD_BODY_FMT = "<2BBBH6BHH"
_CMD_CRC_FMT = "<H"
_ACK_BODY_FMT = "<2B6B"
_ACK_FULL_FMT = "<2B6BH"

assert struct.calcsize(_CMD_BODY_FMT) + struct.calcsize(_CMD_CRC_FMT) == CMD_FRAME_SIZE
assert struct.calcsize(_ACK_FULL_FMT) == ACK_FRAME_SIZE

FLAG_USE_STICKS = 1 << 0
STICK_CENTER = 0x80

DEFAULT_HOLD_MS = 40
DEFAULT_RELEASE_MS = 48


class Btn(IntEnum):
    """HORI Pokken button bitmasks (identical to core/tableturf_types.h)."""

    NONE = 0x0000
    Y = 1 << 0
    B = 1 << 1
    A = 1 << 2
    X = 1 << 3
    L = 1 << 4
    R = 1 << 5
    ZL = 1 << 6
    ZR = 1 << 7
    MINUS = 1 << 8
    PLUS = 1 << 9
    LCLICK = 1 << 10
    RCLICK = 1 << 11
    HOME = 1 << 12
    CAPTURE = 1 << 13


class Hat(IntEnum):
    """HORI Pokken D-Pad HAT values (identical to core/tableturf_types.h)."""

    UP = 0x00
    UP_RIGHT = 0x01
    RIGHT = 0x02
    DOWN_RIGHT = 0x03
    DOWN = 0x04
    DOWN_LEFT = 0x05
    LEFT = 0x06
    UP_LEFT = 0x07
    NEUTRAL = 0x08


class SerialCmdType(IntEnum):
    PUSH_BTN = 0x01
    CLEAR = 0x02
    QUERY = 0x03
    PAIR_LR = 0x04
    SELFTEST = 0x05


class SerialAckStatus(IntEnum):
    OK = 0x00
    QUEUE_FULL = 0x01
    BAD_CMD = 0x02
    BAD_CRC = 0x03


class UsbState(IntEnum):
    DISCONNECTED = 0
    WARMUP = 1
    READY = 2


@dataclass(frozen=True)
class SerialAck:
    cmd: SerialCmdType
    seq: int
    status: SerialAckStatus
    queue_count: int
    usb_state: UsbState

    @property
    def is_queue_empty(self) -> bool:
        return self.queue_count == 0


def pack_cmd_frame(
    cmd: SerialCmdType | int,
    seq: int = 0,
    btns: int = Btn.NONE,
    hat: int = Hat.NEUTRAL,
    hold_ms: int = DEFAULT_HOLD_MS,
    release_ms: int = DEFAULT_RELEASE_MS,
    lx: int = STICK_CENTER,
    ly: int = STICK_CENTER,
    rx: int = STICK_CENTER,
    ry: int = STICK_CENTER,
    use_sticks: bool = False,
) -> bytes:
    """Serialize an 18-byte CRC16-CCITT binary command frame."""
    flags = FLAG_USE_STICKS if use_sticks else 0
    body = struct.pack(
        _CMD_BODY_FMT,
        CMD_HDR0,
        CMD_HDR1,
        int(cmd) & 0xFF,
        int(seq) & 0xFF,
        int(btns) & 0xFFFF,
        int(hat) & 0xFF,
        flags,
        int(lx) & 0xFF,
        int(ly) & 0xFF,
        int(rx) & 0xFF,
        int(ry) & 0xFF,
        int(hold_ms) & 0xFFFF,
        int(release_ms) & 0xFFFF,
    )
    crc = crc16_ccitt(body)
    return body + struct.pack(_CMD_CRC_FMT, crc)


def unpack_ack_frame(data: bytes | bytearray | memoryview) -> SerialAck:
    """Validate header and CRC16-CCITT, then decode a 10-byte ACK frame."""
    mv = memoryview(data)
    if len(mv) != ACK_FRAME_SIZE:
        raise ValueError(f"Expected {ACK_FRAME_SIZE}-byte ACK, got {len(mv)}")
    if mv[0] != ACK_HDR0 or mv[1] != ACK_HDR1:
        raise ValueError(f"Invalid ACK header: 0x{mv[0]:02X} 0x{mv[1]:02X}")

    _h0, _h1, cmd, seq, status, queue_count, usb_state, _rsv, rx_crc = struct.unpack(_ACK_FULL_FMT, mv)
    calc_crc = crc16_ccitt(mv[: ACK_FRAME_SIZE - 2])
    if calc_crc != rx_crc:
        raise ValueError(f"ACK CRC16 mismatch: expected 0x{calc_crc:04X}, got 0x{rx_crc:04X}")

    return SerialAck(
        cmd=SerialCmdType(cmd),
        seq=seq,
        status=SerialAckStatus(status),
        queue_count=queue_count,
        usb_state=UsbState(usb_state),
    )


class SerialHidGamepad:
    """High-level PC client for the STM32F103 HORI Pokken HID firmware.

    Designed to bind cleanly to Tableturf_HAL_t callbacks (push_btn, is_queue_empty, clear_queue).
    """

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 115200,
        timeout: float = 0.25,
        serial_obj=None,
    ) -> None:
        if serial_obj is not None:
            self._ser = serial_obj
        else:
            if not port:
                raise ValueError("port must be provided when serial_obj is None")
            try:
                import serial  # type: ignore
            except ImportError as exc:
                raise RuntimeError("pyserial is required for SerialHidGamepad") from exc
            self._ser = serial.Serial(
                port=port,
                baudrate=baudrate,
                timeout=timeout,
                write_timeout=timeout,
            )
            # Clear stale startup noise
            self._ser.reset_input_buffer()

        self._seq: int = 0
        self._timeout: float = float(timeout)

    def close(self) -> None:
        if self._ser is not None and getattr(self._ser, "is_open", True):
            self._ser.close()

    def __enter__(self) -> "SerialHidGamepad":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _next_seq(self) -> int:
        seq = self._seq
        self._seq = (self._seq + 1) & 0xFF
        return seq

    def _read_ack(self, expected_seq: int) -> SerialAck:
        deadline = time.monotonic() + self._timeout
        buf = bytearray()
        while time.monotonic() < deadline:
            chunk = self._ser.read(max(1, ACK_FRAME_SIZE - len(buf)))
            if not chunk:
                continue
            buf.extend(chunk)
            # Scan buffer for valid 0x55 0xAA header
            while len(buf) >= ACK_FRAME_SIZE:
                if buf[0] == ACK_HDR0 and buf[1] == ACK_HDR1:
                    candidate = bytes(buf[:ACK_FRAME_SIZE])
                    try:
                        ack = unpack_ack_frame(candidate)
                    except ValueError:
                        del buf[:2]
                        continue
                    del buf[:ACK_FRAME_SIZE]
                    if ack.seq == expected_seq:
                        return ack
                    # Out-of-order stale ACK: keep scanning
                    continue
                del buf[0]
        raise TimeoutError(f"Timed out waiting for STM32 ACK (seq={expected_seq})")

    def _transact(self, frame: bytes, seq: int) -> SerialAck:
        written = self._ser.write(frame)
        if written != len(frame):
            raise IOError(f"Short serial write: {written}/{len(frame)} bytes")
        return self._read_ack(seq)

    def query_status(self) -> SerialAck:
        seq = self._next_seq()
        return self._transact(pack_cmd_frame(SerialCmdType.QUERY, seq=seq), seq)

    def is_queue_empty(self) -> bool:
        return self.query_status().is_queue_empty

    def clear_queue(self) -> SerialAck:
        seq = self._next_seq()
        return self._transact(pack_cmd_frame(SerialCmdType.CLEAR, seq=seq), seq)

    def pair_lr(self, confirm_a: bool = True, confirm_delay_ms: int = 450) -> SerialAck:
        """Send L+R to register 1P on Switch; optionally auto-press A to close the pairing popup."""
        if not confirm_a:
            seq = self._next_seq()
            return self._transact(pack_cmd_frame(SerialCmdType.PAIR_LR, seq=seq), seq)
        # L+R hold 80 ms, wait confirm_delay_ms for Switch 1P icon, then press A to confirm
        self.push_btn(btns=Btn.L | Btn.R, hat=Hat.NEUTRAL, hold_ms=80, release_ms=confirm_delay_ms)
        return self.push_btn(btns=Btn.A, hat=Hat.NEUTRAL, hold_ms=80, release_ms=120)

    def start_selftest(self, steps: int = 100) -> SerialAck:
        seq = self._next_seq()
        return self._transact(
            pack_cmd_frame(SerialCmdType.SELFTEST, seq=seq, hold_ms=steps, release_ms=0),
            seq,
        )

    def _push_action_with_retry(
        self,
        *,
        btns: int,
        hat: int,
        hold_ms: int,
        release_ms: int,
        lx: int = STICK_CENTER,
        ly: int = STICK_CENTER,
        rx: int = STICK_CENTER,
        ry: int = STICK_CENTER,
        use_sticks: bool = False,
        wait_if_full: bool = True,
        max_wait_s: float = 2.0,
        label: str = "PUSH_BTN",
    ) -> SerialAck:
        deadline = time.monotonic() + max_wait_s
        while True:
            seq = self._next_seq()
            frame = pack_cmd_frame(
                SerialCmdType.PUSH_BTN,
                seq=seq,
                btns=btns,
                hat=hat,
                hold_ms=hold_ms,
                release_ms=release_ms,
                lx=lx,
                ly=ly,
                rx=rx,
                ry=ry,
                use_sticks=use_sticks,
            )
            ack = self._transact(frame, seq)
            if ack.status == SerialAckStatus.OK:
                return ack
            if ack.status == SerialAckStatus.QUEUE_FULL and wait_if_full and time.monotonic() < deadline:
                time.sleep(0.016)
                continue
            raise RuntimeError(f"STM32 rejected {label}: status={ack.status.name}, queue={ack.queue_count}")

    def push_btn(
        self,
        btns: int = Btn.NONE,
        hat: int = Hat.NEUTRAL,
        hold_ms: int = DEFAULT_HOLD_MS,
        release_ms: int = DEFAULT_RELEASE_MS,
        wait_if_full: bool = True,
        max_wait_s: float = 2.0,
    ) -> SerialAck:
        """Enqueue a button/D-Pad press on the STM32. Retries briefly if queue is full."""
        return self._push_action_with_retry(
            btns=btns,
            hat=hat,
            hold_ms=hold_ms,
            release_ms=release_ms,
            use_sticks=False,
            wait_if_full=wait_if_full,
            max_wait_s=max_wait_s,
            label="PUSH_BTN",
        )

    def push_raw(
        self,
        btns: int = Btn.NONE,
        hat: int = Hat.NEUTRAL,
        lx: int = STICK_CENTER,
        ly: int = STICK_CENTER,
        rx: int = STICK_CENTER,
        ry: int = STICK_CENTER,
        hold_ms: int = DEFAULT_HOLD_MS,
        release_ms: int = DEFAULT_RELEASE_MS,
        wait_if_full: bool = True,
        max_wait_s: float = 2.0,
    ) -> SerialAck:
        """Enqueue a raw button + analog stick action on the STM32. Retries briefly if queue is full."""
        return self._push_action_with_retry(
            btns=btns,
            hat=hat,
            hold_ms=hold_ms,
            release_ms=release_ms,
            lx=lx,
            ly=ly,
            rx=rx,
            ry=ry,
            use_sticks=True,
            wait_if_full=wait_if_full,
            max_wait_s=max_wait_s,
            label="PUSH_RAW",
        )

    def wait_until_idle(self, timeout_s: float = 15.0, poll_interval_s: float = 0.02) -> SerialAck:
        """Block until STM32 reports queue_count == 0."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ack = self.query_status()
            if ack.is_queue_empty:
                return ack
            time.sleep(poll_interval_s)
        raise TimeoutError(f"STM32 button queue did not drain within {timeout_s:.1f}s")


class SerialHidFsmAdapter:
    """Rate-limited, fault-tolerant Tableturf_HAL_t adapter over SerialHidGamepad.

    Avoids redundant UART polling when STM32 is already known to be idle (queue_count == 0),
    and throttles status queries while a macro is executing so the vision loop stays at 30+ FPS.
    """

    def __init__(
        self,
        gamepad: SerialHidGamepad,
        poll_interval_s: float = 0.025,
        on_error=None,
    ) -> None:
        self.gamepad = gamepad
        self.poll_interval_s = float(poll_interval_s)
        self._on_error = on_error
        self.last_usb_state: UsbState = UsbState.DISCONNECTED
        self.last_queue_count: int = 0
        self.total_pushed: int = 0
        self._last_poll_t: float = 0.0
        self._last_status_refresh_t: float = 0.0

        # Probe initial state immediately on attach
        self.refresh_status()

    def refresh_status(self) -> Optional[SerialAck]:
        try:
            ack = self.gamepad.query_status()
            self.last_usb_state = ack.usb_state
            self.last_queue_count = ack.queue_count
            now = time.monotonic()
            self._last_poll_t = now
            self._last_status_refresh_t = now
            return ack
        except Exception as exc:
            if self._on_error is not None:
                self._on_error(f"HID status error: {exc}")
            return None

    def get_tick_ms(self) -> int:
        return int(time.monotonic_ns() // 1_000_000) & 0xFFFFFFFF

    def _run_push(self, label: str, fn) -> bool:
        try:
            ack = fn()
            self.last_usb_state = ack.usb_state
            self.last_queue_count = max(1, ack.queue_count)
            self.total_pushed += 1
            self._last_poll_t = time.monotonic()
            return True
        except Exception as exc:
            if self._on_error is not None:
                self._on_error(f"HID {label} error: {exc}")
            return False

    def push_btn(self, btns: int, hat: int, hold_ms: int, release_ms: int) -> bool:
        return self._run_push(
            "push_btn",
            lambda: self.gamepad.push_btn(
                btns=btns,
                hat=hat,
                hold_ms=hold_ms,
                release_ms=release_ms,
                wait_if_full=True,
                max_wait_s=1.0,
            ),
        )

    def push_raw(
        self,
        btns: int = Btn.NONE,
        hat: int = Hat.NEUTRAL,
        lx: int = STICK_CENTER,
        ly: int = STICK_CENTER,
        rx: int = STICK_CENTER,
        ry: int = STICK_CENTER,
        hold_ms: int = DEFAULT_HOLD_MS,
        release_ms: int = DEFAULT_RELEASE_MS,
    ) -> bool:
        return self._run_push(
            "push_raw",
            lambda: self.gamepad.push_raw(
                btns=btns,
                hat=hat,
                lx=lx,
                ly=ly,
                rx=rx,
                ry=ry,
                hold_ms=hold_ms,
                release_ms=release_ms,
                wait_if_full=True,
                max_wait_s=1.0,
            ),
        )

    def is_queue_empty(self) -> bool:
        if self.last_queue_count == 0:
            return True
        now = time.monotonic()
        if (now - self._last_poll_t) < self.poll_interval_s:
            return False
        ack = self.refresh_status()
        if ack is None:
            return False
        return ack.is_queue_empty

    def clear_queue(self) -> None:
        try:
            ack = self.gamepad.clear_queue()
            self.last_usb_state = ack.usb_state
            self.last_queue_count = ack.queue_count
            self._last_poll_t = time.monotonic()
        except Exception as exc:
            self.last_queue_count = 0
            if self._on_error is not None:
                self._on_error(f"HID clear_queue error: {exc}")

    def pair_lr(self, confirm_a: bool = True, confirm_delay_ms: int = 450) -> Optional[SerialAck]:
        try:
            ack = self.gamepad.pair_lr(confirm_a=confirm_a, confirm_delay_ms=confirm_delay_ms)
            self.last_usb_state = ack.usb_state
            self.last_queue_count = max(1, ack.queue_count)
            self.total_pushed += 2 if confirm_a else 1
            self._last_poll_t = time.monotonic()
            return ack
        except Exception as exc:
            if self._on_error is not None:
                self._on_error(f"HID pair_lr error: {exc}")
            return None

    def periodic_heartbeat(self, interval_s: float = 1.0) -> None:
        """Refresh USB & queue status periodically (faster while draining in PAUSED mode)."""
        period = 0.2 if self.last_queue_count > 0 else interval_s
        if (time.monotonic() - self._last_status_refresh_t) >= period:
            self.refresh_status()


# ---------------------------------------------------------------------------
# CLI Helpers for Step 4 Switch Validation
# ---------------------------------------------------------------------------

_NAME_TO_ACTION: dict[str, tuple[int, int]] = {
    "A": (Btn.A, Hat.NEUTRAL),
    "B": (Btn.B, Hat.NEUTRAL),
    "X": (Btn.X, Hat.NEUTRAL),
    "Y": (Btn.Y, Hat.NEUTRAL),
    "L": (Btn.L, Hat.NEUTRAL),
    "R": (Btn.R, Hat.NEUTRAL),
    "ZL": (Btn.ZL, Hat.NEUTRAL),
    "ZR": (Btn.ZR, Hat.NEUTRAL),
    "MINUS": (Btn.MINUS, Hat.NEUTRAL),
    "-": (Btn.MINUS, Hat.NEUTRAL),
    "PLUS": (Btn.PLUS, Hat.NEUTRAL),
    "+": (Btn.PLUS, Hat.NEUTRAL),
    "LCLICK": (Btn.LCLICK, Hat.NEUTRAL),
    "L3": (Btn.LCLICK, Hat.NEUTRAL),
    "LS": (Btn.LCLICK, Hat.NEUTRAL),
    "RCLICK": (Btn.RCLICK, Hat.NEUTRAL),
    "R3": (Btn.RCLICK, Hat.NEUTRAL),
    "RS": (Btn.RCLICK, Hat.NEUTRAL),
    "HOME": (Btn.HOME, Hat.NEUTRAL),
    "CAP": (Btn.CAPTURE, Hat.NEUTRAL),
    "CAPTURE": (Btn.CAPTURE, Hat.NEUTRAL),
    "LR": (Btn.L | Btn.R, Hat.NEUTRAL),
    "L+R": (Btn.L | Btn.R, Hat.NEUTRAL),
    "R+L": (Btn.L | Btn.R, Hat.NEUTRAL),
    "ZLZR": (Btn.ZL | Btn.ZR, Hat.NEUTRAL),
    "ZRZL": (Btn.ZL | Btn.ZR, Hat.NEUTRAL),
    "ZL+ZR": (Btn.ZL | Btn.ZR, Hat.NEUTRAL),
    "ZR+ZL": (Btn.ZL | Btn.ZR, Hat.NEUTRAL),
    "UP": (Btn.NONE, Hat.UP),
    "U": (Btn.NONE, Hat.UP),
    "UP_RIGHT": (Btn.NONE, Hat.UP_RIGHT),
    "UR": (Btn.NONE, Hat.UP_RIGHT),
    "RIGHT": (Btn.NONE, Hat.RIGHT),
    "RT": (Btn.NONE, Hat.RIGHT),
    "DOWN_RIGHT": (Btn.NONE, Hat.DOWN_RIGHT),
    "DR": (Btn.NONE, Hat.DOWN_RIGHT),
    "DOWN": (Btn.NONE, Hat.DOWN),
    "D": (Btn.NONE, Hat.DOWN),
    "DOWN_LEFT": (Btn.NONE, Hat.DOWN_LEFT),
    "DL": (Btn.NONE, Hat.DOWN_LEFT),
    "LEFT": (Btn.NONE, Hat.LEFT),
    "LT": (Btn.NONE, Hat.LEFT),
    "UP_LEFT": (Btn.NONE, Hat.UP_LEFT),
    "UL": (Btn.NONE, Hat.UP_LEFT),
}

_HAT_PAIR_COMBINE: dict[frozenset[int], int] = {
    frozenset((int(Hat.UP), int(Hat.RIGHT))): int(Hat.UP_RIGHT),
    frozenset((int(Hat.DOWN), int(Hat.RIGHT))): int(Hat.DOWN_RIGHT),
    frozenset((int(Hat.DOWN), int(Hat.LEFT))): int(Hat.DOWN_LEFT),
    frozenset((int(Hat.UP), int(Hat.LEFT))): int(Hat.UP_LEFT),
}


def resolve_button_action(spec: str) -> tuple[str, int, int]:
    """Resolve a button, D-pad, alias, or '+'-joined combo string into (key, btns, hat)."""
    raw = str(spec or "").strip().upper()
    if not raw:
        raise ValueError("按键名称不能为空")
    if raw == "+":
        return "PLUS", int(Btn.PLUS), int(Hat.NEUTRAL)
    if raw == "-":
        return "MINUS", int(Btn.MINUS), int(Hat.NEUTRAL)

    if "+" in raw:
        parts = [p.strip() for p in raw.split("+")]
        if any(not p for p in parts):
            raise ValueError(f"不支持的按键组合: {spec}")
        normalized = "+".join(parts)
        if normalized in _NAME_TO_ACTION:
            btns, hat = _NAME_TO_ACTION[normalized]
            return normalized, int(btns), int(hat)

        comb_btns = 0
        comb_hat = int(Hat.NEUTRAL)
        for tok in parts:
            if tok not in _NAME_TO_ACTION:
                raise ValueError(f"不支持的按键名称: {tok}")
            b, h = _NAME_TO_ACTION[tok]
            comb_btns |= int(b)
            h_int = int(h)
            if h_int != int(Hat.NEUTRAL):
                if comb_hat == int(Hat.NEUTRAL) or comb_hat == h_int:
                    comb_hat = h_int
                else:
                    merged = _HAT_PAIR_COMBINE.get(frozenset((comb_hat, h_int)))
                    if merged is None:
                        raise ValueError(f"冲突的方向键组合: {spec}")
                    comb_hat = merged
        return normalized, comb_btns, comb_hat

    if raw not in _NAME_TO_ACTION:
        raise ValueError(f"不支持的按键名称: {spec}")
    btns, hat = _NAME_TO_ACTION[raw]
    return raw, int(btns), int(hat)


def list_serial_ports() -> None:
    from serial.tools import list_ports  # type: ignore

    ports = list(list_ports.comports())
    if not ports:
        print("No serial ports detected.")
        return
    for p in ports:
        print(f"  {p.device:8s} - {p.description} ({p.hwid})")


def run_stress_test(pad: SerialHidGamepad, steps: int, hold_ms: int, release_ms: int) -> None:
    """Checklist Step 4: send `steps` deterministic D-Pad + A/B/X presses over UART."""
    pattern = [
        ("UP", Btn.NONE, Hat.UP),
        ("RIGHT", Btn.NONE, Hat.RIGHT),
        ("DOWN", Btn.NONE, Hat.DOWN),
        ("LEFT", Btn.NONE, Hat.LEFT),
        ("A", Btn.A, Hat.NEUTRAL),
        ("B", Btn.B, Hat.NEUTRAL),
        ("X", Btn.X, Hat.NEUTRAL),
    ]
    st = pad.query_status()
    print(f"Before test: usb_state={st.usb_state.name}, queue={st.queue_count}")
    if st.usb_state != UsbState.READY:
        print("WARNING: USB is not in READY state yet (Switch may not be connected/configured).")

    t0 = time.monotonic()
    for i in range(steps):
        _name, btns, hat = pattern[i % len(pattern)]
        ack = pad.push_btn(btns=btns, hat=hat, hold_ms=hold_ms, release_ms=release_ms)
        if (i + 1) % 20 == 0 or (i + 1) == steps:
            print(f"  Enqueued {i + 1}/{steps} (queue={ack.queue_count}, usb={ack.usb_state.name})")

    final = pad.wait_until_idle(timeout_s=max(10.0, steps * (hold_ms + release_ms) / 1000.0 + 5.0))
    dt = time.monotonic() - t0
    print(
        f"Stress test DONE: {steps} presses completed in {dt:.2f}s "
        f"(usb={final.usb_state.name}, queue={final.queue_count})"
    )


def run_interactive(pad: SerialHidGamepad, hold_ms: int, release_ms: int) -> None:
    print("Interactive Switch HID shell. Commands: A/B/X/Y/L/R/ZL/ZR/PLUS/MINUS/LCLICK/RCLICK/HOME/CAPTURE/ZR+ZL/UP/DOWN/LEFT/RIGHT [count], PAIR, STATUS, CLEAR, TEST [n], QUIT")
    while True:
        try:
            raw = input("hid> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw:
            continue
        parts = raw.split()
        cmd = parts[0].upper()
        if cmd in ("QUIT", "EXIT", "Q"):
            break
        if cmd in ("STATUS", "PING"):
            st = pad.query_status()
            print(f"  usb={st.usb_state.name} queue={st.queue_count} status={st.status.name}")
        elif cmd == "PAIR":
            st = pad.pair_lr()
            print(f"  PAIR sent -> usb={st.usb_state.name} queue={st.queue_count}")
        elif cmd in ("CLEAR", "STOP"):
            st = pad.clear_queue()
            print(f"  CLEARED -> queue={st.queue_count}")
        elif cmd == "TEST":
            n = int(parts[1]) if len(parts) >= 2 else 100
            run_stress_test(pad, n, hold_ms, release_ms)
        else:
            try:
                key, btns, hat = resolve_button_action(cmd)
            except ValueError:
                print(f"  Unknown command: {cmd}")
                continue
            cnt = int(parts[1]) if len(parts) >= 2 else 1
            ack = None
            for _ in range(cnt):
                ack = pad.push_btn(btns=btns, hat=hat, hold_ms=hold_ms, release_ms=release_ms)
            if ack is not None:
                print(f"  {key} x{cnt} -> usb={ack.usb_state.name} queue={ack.queue_count}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="STM32F103 Switch HORI HID serial controller")
    parser.add_argument("--list-ports", action="store_true", help="List available serial ports")
    parser.add_argument("--port", type=str, help="Serial port (e.g. COM5)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--hold-ms", type=int, default=DEFAULT_HOLD_MS, help="Button hold ms (default: 40)")
    parser.add_argument("--release-ms", type=int, default=DEFAULT_RELEASE_MS, help="Button release ms (default: 48)")
    parser.add_argument("--status", action="store_true", help="Query STM32 USB & queue status")
    parser.add_argument("--pair", action="store_true", help="Send L+R pairing pulse + auto A confirm to Switch")
    parser.add_argument("--no-confirm-a", action="store_true", help="With --pair, only send L+R without auto A confirm")
    parser.add_argument("--clear", action="store_true", help="Clear STM32 button queue")
    parser.add_argument("--press", type=str, help="Single button/direction name (e.g. A, RIGHT, HOME)")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat count for --press")
    parser.add_argument("--stress-test", type=int, metavar="N", help="Run Step 4 N-step stress test (e.g. 100)")
    parser.add_argument("--interactive", action="store_true", help="Start interactive command shell")
    args = parser.parse_args(argv)

    if args.list_ports:
        list_serial_ports()
        return 0

    if not args.port:
        parser.error("--port is required unless --list-ports is specified")

    with SerialHidGamepad(port=args.port, baudrate=args.baud) as pad:
        if args.clear:
            st = pad.clear_queue()
            print(f"Cleared: usb={st.usb_state.name}, queue={st.queue_count}")
        if args.status:
            st = pad.query_status()
            print(f"Status: usb={st.usb_state.name}, queue={st.queue_count}, status={st.status.name}")
        if args.pair:
            confirm_a = not args.no_confirm_a
            st = pad.pair_lr(confirm_a=confirm_a)
            print(
                f"Pair L+R{' + A' if confirm_a else ''} sent: "
                f"usb={st.usb_state.name}, queue={st.queue_count}"
            )
        if args.press:
            try:
                key, btns, hat = resolve_button_action(args.press)
            except ValueError as exc:
                parser.error(f"Unknown button/direction '{args.press}': {exc}. Valid: {', '.join(sorted(_NAME_TO_ACTION))}")
            for _ in range(max(1, args.repeat)):
                pad.push_btn(btns=btns, hat=hat, hold_ms=args.hold_ms, release_ms=args.release_ms)
            st = pad.wait_until_idle()
            print(f"Pressed {key} x{args.repeat}: usb={st.usb_state.name}, queue={st.queue_count}")
        if args.stress_test is not None:
            run_stress_test(pad, args.stress_test, args.hold_ms, args.release_ms)
        if args.interactive:
            run_interactive(pad, args.hold_ms, args.release_ms)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
