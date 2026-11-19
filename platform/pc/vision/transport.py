"""State packet transport backends: UART (Serial), UDP, and binary file recorder (V2-01 & V2-04)."""

from __future__ import annotations

import socket
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

from protocol import PACKET_SIZE, TableturfStatePacket


class PacketSender(ABC):
    """Abstract sender for 1016-byte TableturfStatePacket payloads."""

    @abstractmethod
    def send_bytes(self, payload: bytes) -> None:
        ...

    def send_packet(self, packet: TableturfStatePacket) -> bytes:
        payload = packet.pack()
        self.send_bytes(payload)
        return payload

    def close(self) -> None:
        pass

    def __enter__(self) -> "PacketSender":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class NullSender(PacketSender):
    """No-op sender for local debug or dry-run testing."""

    def send_bytes(self, payload: bytes) -> None:
        if len(payload) != PACKET_SIZE:
            raise ValueError(f"Expected {PACKET_SIZE} bytes, got {len(payload)}")


class UdpSender(PacketSender):
    """Sends 1016-byte packets over UDP (single datagram, well below 1472B MTU)."""

    def __init__(self, host: str = "192.168.1.100", port: int = 5005) -> None:
        self.addr = (host, int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_bytes(self, payload: bytes) -> None:
        if len(payload) != PACKET_SIZE:
            raise ValueError(f"Expected {PACKET_SIZE} bytes, got {len(payload)}")
        self._sock.sendto(payload, self.addr)

    def close(self) -> None:
        self._sock.close()


class SerialSender(PacketSender):
    """Sends 1016-byte packets over high-speed UART (921600 or 2000000 bps recommended)."""

    def __init__(self, port: str, baudrate: int = 921600, timeout: float = 0.05) -> None:
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise RuntimeError("pyserial is required for SerialSender") from exc
        self._ser = serial.Serial(port=port, baudrate=baudrate, timeout=timeout, write_timeout=timeout)

    def send_bytes(self, payload: bytes) -> None:
        if len(payload) != PACKET_SIZE:
            raise ValueError(f"Expected {PACKET_SIZE} bytes, got {len(payload)}")
        written = self._ser.write(payload)
        if written != PACKET_SIZE:
            raise IOError(f"Short serial write: {written}/{PACKET_SIZE} bytes")

    def close(self) -> None:
        if self._ser and self._ser.is_open:
            self._ser.close()


class FileRecorderSender(PacketSender):
    """Appends raw 1016-byte packets sequentially to a binary file for offline replay/tuning."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open("wb")
        self.frames_written = 0

    def send_bytes(self, payload: bytes) -> None:
        if len(payload) != PACKET_SIZE:
            raise ValueError(f"Expected {PACKET_SIZE} bytes, got {len(payload)}")
        self._fp.write(payload)
        self.frames_written += 1

    def close(self) -> None:
        if not self._fp.closed:
            self._fp.flush()
            self._fp.close()


class MultiSender(PacketSender):
    """Fan-out sender (e.g. send to STM32 over UART while also recording to disk)."""

    def __init__(self, senders: List[PacketSender]) -> None:
        self.senders = list(senders)

    def send_bytes(self, payload: bytes) -> None:
        for s in self.senders:
            s.send_bytes(payload)

    def close(self) -> None:
        for s in self.senders:
            s.close()
