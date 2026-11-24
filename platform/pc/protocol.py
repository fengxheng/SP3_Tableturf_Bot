"""Unified 1016-byte TableturfStatePacket binary protocol (V2-01 spec).

All multi-byte integers are little-endian (#pragma pack(1)).
CRC16-CCITT (poly=0x1021, init=0xFFFF) covers the first 1014 bytes.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List

import numpy as np

PACKET_HEADER_0 = 0xAA
PACKET_HEADER_1 = 0x55
PACKET_HEADER = bytes((PACKET_HEADER_0, PACKET_HEADER_1))

PACKET_SIZE = 1016
PAYLOAD_WITHOUT_CRC_SIZE = 1014

BOARD_MAX_SIZE = 27
BOARD_FLAT_SIZE = BOARD_MAX_SIZE * BOARD_MAX_SIZE  # 729
CARD_GRID_SIZE = 8
CARD_FLAT_SIZE = CARD_GRID_SIZE * CARD_GRID_SIZE  # 64
HAND_CARD_COUNT = 4
HAND_CARD_STRUCT_SIZE = 3 + CARD_FLAT_SIZE  # 67

PREVIEW_NONE = -128  # INT8_MIN; NEVER use -1
CURSOR_UNKNOWN = -1
DECK_UNKNOWN = 0xFF

# Header (2B) + seq(2B) + 4*u8 + 5*i8 + 4*u8(deck_info) = 17 bytes
_HEADER_FMT = "<2BH4B5b4B"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
assert _HEADER_SIZE == 17

_CRC_FMT = "<H"
_CRC_SIZE = struct.calcsize(_CRC_FMT)
assert _HEADER_SIZE + HAND_CARD_COUNT * HAND_CARD_STRUCT_SIZE + BOARD_FLAT_SIZE + _CRC_SIZE == PACKET_SIZE


class GamePhase(IntEnum):
    IDLE_OR_LOADING = 0
    MULLIGAN = 1
    TURN_HAND = 2
    TURN_BOARD = 3
    RESULT_SKIP = 4


class BoardCell(IntEnum):
    WALL = 0
    EMPTY = 1
    MY_NORMAL = 2
    MY_SPECIAL = 3
    ENEMY_NORMAL = 4
    ENEMY_SPECIAL = 5


class CardCell(IntEnum):
    EMPTY = 0
    NORMAL = 1
    SPECIAL = 2


class CursorSlot(IntEnum):
    UNKNOWN = -1
    HAND_TOP_LEFT = 0
    HAND_TOP_RIGHT = 1
    HAND_BOTTOM_LEFT = 2
    HAND_BOTTOM_RIGHT = 3
    PASS_BTN = 4
    SPECIAL_BTN = 5


# Precomputed CRC16-CCITT lookup table (poly=0x1021, init=0xFFFF, non-reflected)
def _build_crc16_table() -> tuple[int, ...]:
    table: list[int] = []
    for i in range(256):
        crc = i << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
        table.append(crc)
    return tuple(table)


_CRC16_TABLE = _build_crc16_table()


def crc16_ccitt(data: bytes | bytearray | memoryview) -> int:
    """Compute CRC16-CCITT (poly=0x1021, init=0xFFFF, xorout=0x0000)."""
    crc = 0xFFFF
    table = _CRC16_TABLE
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ table[((crc >> 8) ^ b) & 0xFF]
    return crc


@dataclass
class DeckSummary:
    has_1cell_card: int = DECK_UNKNOWN
    has_2cell_card: int = DECK_UNKNOWN
    rem_big_cards: int = DECK_UNKNOWN
    enemy_sp: int = DECK_UNKNOWN


@dataclass
class HandCardInfo:
    valid: int = 0
    sp_cost: int = 0
    cell_count: int = 0
    grid: np.ndarray = field(
        default_factory=lambda: np.zeros((CARD_GRID_SIZE, CARD_GRID_SIZE), dtype=np.uint8)
    )

    def __post_init__(self) -> None:
        arr = np.asarray(self.grid, dtype=np.uint8)
        if arr.shape != (CARD_GRID_SIZE, CARD_GRID_SIZE):
            raise ValueError(f"HandCardInfo.grid must have shape (8, 8), got {arr.shape}")
        self.grid = np.ascontiguousarray(arr, dtype=np.uint8)


def _default_hand() -> List[HandCardInfo]:
    return [HandCardInfo() for _ in range(HAND_CARD_COUNT)]


def _default_board() -> np.ndarray:
    return np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.WALL), dtype=np.uint8)


@dataclass
class TableturfStatePacket:
    seq_num: int = 0
    game_phase: GamePhase = GamePhase.IDLE_OR_LOADING
    turn_left: int = 0
    my_sp: int = 0
    special_active: int = 0
    cursor_slot: int = CURSOR_UNKNOWN
    board_center_row: int = 13
    board_center_col: int = 13
    preview_row: int = PREVIEW_NONE
    preview_col: int = PREVIEW_NONE
    deck_info: DeckSummary = field(default_factory=DeckSummary)
    hand: List[HandCardInfo] = field(default_factory=_default_hand)
    board: np.ndarray = field(default_factory=_default_board)

    def __post_init__(self) -> None:
        if len(self.hand) != HAND_CARD_COUNT:
            raise ValueError(f"hand must have {HAND_CARD_COUNT} cards, got {len(self.hand)}")
        arr = np.asarray(self.board, dtype=np.uint8)
        if arr.shape != (BOARD_MAX_SIZE, BOARD_MAX_SIZE):
            raise ValueError(f"board must have shape (27, 27), got {arr.shape}")
        self.board = np.ascontiguousarray(arr, dtype=np.uint8)
        self.game_phase = GamePhase(int(self.game_phase))

    def pack(self) -> bytes:
        """Serialize into the exact 1016-byte little-endian binary packet with CRC16."""
        header = struct.pack(
            _HEADER_FMT,
            PACKET_HEADER_0,
            PACKET_HEADER_1,
            int(self.seq_num) & 0xFFFF,
            int(self.game_phase) & 0xFF,
            int(self.turn_left) & 0xFF,
            int(self.my_sp) & 0xFF,
            int(self.special_active) & 0xFF,
            int(self.cursor_slot),
            int(self.board_center_row),
            int(self.board_center_col),
            int(self.preview_row),
            int(self.preview_col),
            int(self.deck_info.has_1cell_card) & 0xFF,
            int(self.deck_info.has_2cell_card) & 0xFF,
            int(self.deck_info.rem_big_cards) & 0xFF,
            int(self.deck_info.enemy_sp) & 0xFF,
        )

        hand_chunks = bytearray(HAND_CARD_COUNT * HAND_CARD_STRUCT_SIZE)
        offset = 0
        for card in self.hand:
            hand_chunks[offset] = int(card.valid) & 0xFF
            hand_chunks[offset + 1] = int(card.sp_cost) & 0xFF
            hand_chunks[offset + 2] = int(card.cell_count) & 0xFF
            hand_chunks[offset + 3 : offset + HAND_CARD_STRUCT_SIZE] = (
                np.ascontiguousarray(card.grid, dtype=np.uint8).tobytes()
            )
            offset += HAND_CARD_STRUCT_SIZE

        board_bytes = np.ascontiguousarray(self.board, dtype=np.uint8).tobytes()
        payload = header + bytes(hand_chunks) + board_bytes
        if len(payload) != PAYLOAD_WITHOUT_CRC_SIZE:
            raise RuntimeError(f"Internal pack error: payload size {len(payload)} != {PAYLOAD_WITHOUT_CRC_SIZE}")
        crc = crc16_ccitt(payload)
        return payload + struct.pack(_CRC_FMT, crc)

    @classmethod
    def unpack(cls, data: bytes | bytearray | memoryview) -> "TableturfStatePacket":
        """Validate length, header, and CRC16, then deserialize a 1016-byte packet."""
        mv = memoryview(data)
        if len(mv) != PACKET_SIZE:
            raise ValueError(f"Invalid packet length: expected {PACKET_SIZE}, got {len(mv)}")

        if mv[0] != PACKET_HEADER_0 or mv[1] != PACKET_HEADER_1:
            raise ValueError(f"Invalid packet header: 0x{mv[0]:02X} 0x{mv[1]:02X}")

        expected_crc = struct.unpack_from(_CRC_FMT, mv, PAYLOAD_WITHOUT_CRC_SIZE)[0]
        actual_crc = crc16_ccitt(mv[:PAYLOAD_WITHOUT_CRC_SIZE])
        if actual_crc != expected_crc:
            raise ValueError(f"CRC16 mismatch: expected 0x{expected_crc:04X}, got 0x{actual_crc:04X}")

        (
            _h0,
            _h1,
            seq_num,
            game_phase,
            turn_left,
            my_sp,
            special_active,
            cursor_slot,
            board_center_row,
            board_center_col,
            preview_row,
            preview_col,
            has_1cell,
            has_2cell,
            rem_big,
            enemy_sp,
        ) = struct.unpack_from(_HEADER_FMT, mv, 0)

        hand: list[HandCardInfo] = []
        offset = _HEADER_SIZE
        for _ in range(HAND_CARD_COUNT):
            valid = mv[offset]
            sp_cost = mv[offset + 1]
            cell_count = mv[offset + 2]
            grid = np.frombuffer(
                mv[offset + 3 : offset + HAND_CARD_STRUCT_SIZE], dtype=np.uint8
            ).reshape((CARD_GRID_SIZE, CARD_GRID_SIZE)).copy()
            hand.append(HandCardInfo(valid=valid, sp_cost=sp_cost, cell_count=cell_count, grid=grid))
            offset += HAND_CARD_STRUCT_SIZE

        board = np.frombuffer(
            mv[offset : offset + BOARD_FLAT_SIZE], dtype=np.uint8
        ).reshape((BOARD_MAX_SIZE, BOARD_MAX_SIZE)).copy()

        return cls(
            seq_num=seq_num,
            game_phase=GamePhase(game_phase),
            turn_left=turn_left,
            my_sp=my_sp,
            special_active=special_active,
            cursor_slot=cursor_slot,
            board_center_row=board_center_row,
            board_center_col=board_center_col,
            preview_row=preview_row,
            preview_col=preview_col,
            deck_info=DeckSummary(
                has_1cell_card=has_1cell,
                has_2cell_card=has_2cell,
                rem_big_cards=rem_big,
                enemy_sp=enemy_sp,
            ),
            hand=hand,
            board=board,
        )
