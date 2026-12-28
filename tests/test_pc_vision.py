"""Comprehensive unit & integration tests for the PC Vision Recognition Subsystem (V2-01 & V2-02)."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from protocol import (
    BOARD_MAX_SIZE,
    CARD_GRID_SIZE,
    CURSOR_UNKNOWN,
    PACKET_HEADER_0,
    PACKET_HEADER_1,
    PACKET_SIZE,
    PREVIEW_NONE,
    BoardCell,
    CardCell,
    DeckSummary,
    GamePhase,
    HandCardInfo,
    TableturfStatePacket,
    crc16_ccitt,
)
from vision.board_detector import BoardDetector
from vision.capture_device import CaptureDevice, resolve_capture_source
from vision.color_utils import bgr_to_lab, classify_lab_nearest, sample_patch_mean_bgr, sample_points_mean_bgr
from vision.config import (
    AnchorCheck,
    MapConfig,
    PhaseAnchorConfig,
    create_default_config,
)
from vision.debug_overlay import render_debug_overlay
from vision.hand_detector import HandDetector
from vision.map_detector import (
    DEFAULT_BG_LAB,
    MapAutoDetector,
    discover_map_configs,
    extract_unseen_map_config,
)
from vision.phase_detector import PhaseDetector
from vision.preview_tracker import (
    PreviewTracker,
    adapt_dimmed_reference,
    build_diff_map,
    select_best_clean_reference,
)
from vision.transport import FileRecorderSender, NullSender
from vision.turn_ocr import TurnOCR
from vision_extractor import VisionExtractor


def _lab_to_bgr_tuple(lab: list[float] | tuple[float, float, float]) -> tuple[int, int, int]:
    arr = np.clip(np.rint(lab), 0, 255).astype(np.uint8).reshape(1, 1, 3)
    bgr = cv2.cvtColor(arr, cv2.COLOR_LAB2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _draw_synthetic_board(
    frame: np.ndarray,
    config: MapConfig,
    board_cells: np.ndarray,
    brightness_shift: int = 0,
) -> None:
    ox, oy = config.board.origin_xy
    sx, sy = config.board.cell_step_xy
    palette = config.board.palette_lab
    keys = ("wall", "empty", "my_normal", "my_special", "enemy_normal", "enemy_special")
    bgr_map = {i: _lab_to_bgr_tuple(palette[k]) for i, k in enumerate(keys)}

    half_x = max(4, int(sx * 0.4))
    half_y = max(4, int(sy * 0.4))
    for r in range(BOARD_MAX_SIZE):
        cy = int(round(oy + r * sy))
        for c in range(BOARD_MAX_SIZE):
            cx = int(round(ox + c * sx))
            b, g, rr = bgr_map[int(board_cells[r, c])]
            color = (
                int(np.clip(b + brightness_shift, 0, 255)),
                int(np.clip(g + brightness_shift, 0, 255)),
                int(np.clip(rr + brightness_shift, 0, 255)),
            )
            cv2.rectangle(frame, (cx - half_x, cy - half_y), (cx + half_x, cy + half_y), color, -1)


def _draw_synthetic_hand(
    frame: np.ndarray,
    config: MapConfig,
    cards: list[HandCardInfo],
    cursor_slot: int = 0,
    my_sp: int = 5,
    special_active: bool = False,
) -> None:
    c_pal = config.hand.card_palette_lab
    bgr_empty = _lab_to_bgr_tuple(c_pal["empty"])
    bgr_norm = _lab_to_bgr_tuple(c_pal["normal"])
    bgr_spec = _lab_to_bgr_tuple(c_pal["special"])
    card_bgr = {0: bgr_empty, 1: bgr_norm, 2: bgr_spec}

    # Bright orange in BGR (matches HSV H~18, S=255, V=255)
    sp_orange_bgr = (0, 150, 255)
    dark_bgr = (30, 30, 30)
    highlight_bgr = (255, 255, 255)

    for idx, slot in enumerate(config.hand.slots):
        card = cards[idx]
        gox, goy = slot.grid_origin_xy
        gsx, gsy = slot.grid_step_xy
        for r in range(CARD_GRID_SIZE):
            cy = int(round(goy + r * gsy))
            for c in range(CARD_GRID_SIZE):
                cx = int(round(gox + c * gsx))
                cv2.rectangle(frame, (cx - 4, cy - 4), (cx + 4, cy + 4), card_bgr[int(card.grid[r, c])], -1)

        # SP cost pips
        for i in range(slot.sp_count_max):
            px = int(round(slot.sp_origin_xy[0] + i * slot.sp_step_x))
            py = int(round(slot.sp_origin_xy[1]))
            col = sp_orange_bgr if i < card.sp_cost else dark_bgr
            cv2.rectangle(frame, (px - 3, py - 3), (px + 3, py + 3), col, -1)

        # Border points
        b_col = highlight_bgr if cursor_slot == idx else dark_bgr
        for bx, by in slot.border_points:
            cv2.rectangle(frame, (bx - 3, by - 3), (bx + 3, by + 3), b_col, -1)

    # Pass (4) and Special (5) borders
    for btn_idx, btn_cfg in ((4, config.hand.pass_button), (5, config.hand.special_button)):
        b_col = highlight_bgr if cursor_slot == btn_idx else dark_bgr
        for bx, by in btn_cfg.border_points:
            cv2.rectangle(frame, (bx - 3, by - 3), (bx + 3, by + 3), b_col, -1)

    # Special button ROI glow
    sx, sy, sw, sh = config.hand.special_button.roi
    cv2.rectangle(
        frame,
        (sx, sy),
        (sx + sw, sy + sh),
        sp_orange_bgr if special_active else dark_bgr,
        -1,
    )

    # Bottom-left SP gauge pips
    for idx, (px, py) in enumerate(config.sp_gauge.pip_centers):
        col = sp_orange_bgr if idx < my_sp else dark_bgr
        cv2.rectangle(frame, (px - 4, py - 4), (px + 4, py + 4), col, -1)


# ---------------------------------------------------------------------------
# 1. Protocol Tests
# ---------------------------------------------------------------------------

def test_crc16_ccitt_known_vector() -> None:
    # Standard CRC-16/CCITT-FALSE check value for "123456789" is 0x29B1
    assert crc16_ccitt(b"123456789") == 0x29B1


def test_protocol_pack_unpack_roundtrip_and_size() -> None:
    hand = [HandCardInfo() for _ in range(4)]
    hand[0].valid = 1
    hand[0].sp_cost = 3
    hand[0].cell_count = 4
    hand[0].grid[2, 2] = int(CardCell.NORMAL)
    hand[0].grid[2, 3] = int(CardCell.NORMAL)
    hand[0].grid[3, 2] = int(CardCell.NORMAL)
    hand[0].grid[3, 3] = int(CardCell.SPECIAL)

    board = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.EMPTY), dtype=np.uint8)
    board[0, 0] = int(BoardCell.WALL)
    board[13, 13] = int(BoardCell.MY_SPECIAL)
    board[26, 26] = int(BoardCell.ENEMY_NORMAL)

    pkt = TableturfStatePacket(
        seq_num=1234,
        game_phase=GamePhase.TURN_BOARD,
        turn_left=9,
        my_sp=7,
        special_active=1,
        cursor_slot=2,
        board_center_row=13,
        board_center_col=13,
        preview_row=-2,
        preview_col=-1,
        deck_info=DeckSummary(has_1cell_card=1, has_2cell_card=0, rem_big_cards=5, enemy_sp=0),
        hand=hand,
        board=board,
    )

    raw = pkt.pack()
    assert len(raw) == PACKET_SIZE == 1016
    assert raw[0] == PACKET_HEADER_0 and raw[1] == PACKET_HEADER_1

    unpacked = TableturfStatePacket.unpack(raw)
    assert unpacked.seq_num == 1234
    assert unpacked.game_phase == GamePhase.TURN_BOARD
    assert unpacked.turn_left == 9
    assert unpacked.my_sp == 7
    assert unpacked.special_active == 1
    assert unpacked.cursor_slot == 2
    assert unpacked.preview_row == -2
    assert unpacked.preview_col == -1
    assert unpacked.deck_info == pkt.deck_info
    assert unpacked.hand[0].valid == 1
    assert unpacked.hand[0].sp_cost == 3
    assert unpacked.hand[0].cell_count == 4
    assert np.array_equal(unpacked.hand[0].grid, hand[0].grid)
    assert np.array_equal(unpacked.board, board)


def test_protocol_preview_none_and_validation() -> None:
    pkt = TableturfStatePacket(
        preview_row=PREVIEW_NONE,
        preview_col=PREVIEW_NONE,
        cursor_slot=CURSOR_UNKNOWN,
    )
    raw = bytearray(pkt.pack())
    unpacked = TableturfStatePacket.unpack(raw)
    assert unpacked.preview_row == -128
    assert unpacked.preview_col == -128
    assert unpacked.cursor_slot == -1

    # Corrupt 1 byte -> CRC failure
    bad_crc = bytearray(raw)
    bad_crc[100] ^= 0x01
    with pytest.raises(ValueError, match="CRC16 mismatch"):
        TableturfStatePacket.unpack(bad_crc)

    # Corrupt header -> header failure
    bad_hdr = bytearray(raw)
    bad_hdr[0] = 0x00
    with pytest.raises(ValueError, match="Invalid packet header"):
        TableturfStatePacket.unpack(bad_hdr)

    # Wrong length
    with pytest.raises(ValueError, match="Invalid packet length"):
        TableturfStatePacket.unpack(raw[:500])


# ---------------------------------------------------------------------------
# 2. Config & Color Utils Tests
# ---------------------------------------------------------------------------

def test_config_save_load_roundtrip(tmp_path: Path) -> None:
    cfg = create_default_config("main_street")
    p = cfg.save(tmp_path / "map_config_main_street.json")
    loaded = MapConfig.load(p)
    assert loaded.map_name == "main_street"
    assert loaded.resolution == (1920, 1080)
    assert loaded.wall_mask_array().shape == (27, 27)
    assert loaded.board_palette_array().shape == (6, 3)
    assert loaded.card_palette_array().shape == (3, 3)
    assert len(loaded.hand.slots) == 4


def test_color_classification_brightness_drift_resilience() -> None:
    cfg = create_default_config()
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    gt_board = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    gt_board[cfg.wall_mask_array()] = int(BoardCell.WALL)
    gt_board[5, 11] = int(BoardCell.MY_NORMAL)
    gt_board[6, 11] = int(BoardCell.MY_SPECIAL)
    gt_board[7, 11] = int(BoardCell.ENEMY_NORMAL)
    gt_board[8, 11] = int(BoardCell.ENEMY_SPECIAL)

    # Simulate capture card +12 brightness offset
    _draw_synthetic_board(frame, cfg, gt_board, brightness_shift=12)

    detector = BoardDetector(cfg)
    board_lab = detector.sample_board_lab(frame)
    pred = detector.classify_raw(board_lab)
    assert np.array_equal(pred, gt_board)

    # Verify vectorized patch sampling equals single-point patch sampling
    ox, oy = cfg.board.origin_xy
    sx, sy = cfg.board.cell_step_xy
    single = sample_patch_mean_bgr(frame, ox + 11 * sx, oy + 5 * sy, radius=2)
    vec = sample_points_mean_bgr(
        frame, np.array([ox + 11 * sx]), np.array([oy + 5 * sy]), radius=2
    )[0]
    assert np.allclose(single, vec, atol=1e-4)


# ---------------------------------------------------------------------------
# 3. Phase Detector & Turn OCR Tests
# ---------------------------------------------------------------------------

def test_phase_detector_3frame_debounce() -> None:
    yellow_bgr = (0, 220, 240)
    yellow_lab = tuple(float(v) for v in bgr_to_lab(np.array(yellow_bgr, dtype=np.float32)))
    cfg = PhaseAnchorConfig(
        debounce_frames=3,
        turn_hand=[AnchorCheck(xy=(50, 50), target_lab=yellow_lab, tolerance=15.0)],
    )
    det = PhaseDetector(cfg)
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    hand_frame = blank.copy()
    cv2.rectangle(hand_frame, (40, 40), (60, 60), yellow_bgr, -1)

    assert det.update(hand_frame) == GamePhase.IDLE_OR_LOADING  # frame 1
    assert det.update(hand_frame) == GamePhase.IDLE_OR_LOADING  # frame 2
    assert det.update(hand_frame) == GamePhase.TURN_HAND        # frame 3 -> committed!

    # Single glitch frame should not revert phase
    assert det.update(blank) == GamePhase.TURN_HAND
    assert det.update(hand_frame) == GamePhase.TURN_HAND


def test_turn_ocr_32x32_hamming_matching(tmp_path: Path) -> None:
    cfg = create_default_config().turn_counter
    x, y, w, h = cfg.roi
    ocr = TurnOCR(cfg)

    frames: dict[int, np.ndarray] = {}
    for t in range(1, 13):
        f = np.zeros((200, 200, 3), dtype=np.uint8)
        cv2.putText(
            f, str(t), (x + 6, y + h - 14),
            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA
        )
        ocr.add_template_from_frame(t, f)
        frames[t] = f

    # Save and reload templates
    tmpl_file = tmp_path / "turn_templates.json"
    ocr.save_templates(tmpl_file)
    cfg.templates_file = str(tmpl_file)
    ocr_reloaded = TurnOCR(cfg)

    for t, f in frames.items():
        # Add mild Gaussian noise
        noisy = np.clip(f.astype(np.int16) + 10, 0, 255).astype(np.uint8)
        pred_t, dist = ocr_reloaded.recognize(noisy)
        assert pred_t == t
        assert dist <= 20

    # Blank frame should fail threshold and return 0
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    pred_blank, _ = ocr_reloaded.recognize(blank)
    assert pred_blank == 0


# ---------------------------------------------------------------------------
# 4. Hand Detector, Cursor Slot, SP Gauge & Single-State Latch Tests
# ---------------------------------------------------------------------------

def test_hand_detector_latch_cursor_sp_and_special() -> None:
    cfg = create_default_config()
    det = HandDetector(cfg)

    cards = [HandCardInfo() for _ in range(4)]
    for i in range(4):
        cards[i].valid = 1
        cards[i].sp_cost = i + 1
        cards[i].grid[2, 2 : 4 + i] = int(CardCell.NORMAL)
        cards[i].grid[3, 2] = int(CardCell.SPECIAL)
        cards[i].cell_count = int(np.count_nonzero(cards[i].grid))

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_hand(frame, cfg, cards, cursor_slot=0, my_sp=9, special_active=True)

    # Frame 1 in TURN_HAND (not latched yet since latch_stable_frames=2)
    r1 = det.update(frame, phase=GamePhase.TURN_HAND, turn_left=10)
    assert not r1.latched
    assert r1.cursor_slot == 0
    assert r1.my_sp == 9
    assert r1.special_active == 1

    # Frame 2 -> latches all 4 hand cards
    r2 = det.update(frame, phase=GamePhase.TURN_HAND, turn_left=10)
    assert r2.latched
    for i in range(4):
        assert r2.hand[i].valid == 1
        assert r2.hand[i].sp_cost == i + 1
        assert r2.hand[i].cell_count == cards[i].cell_count
        assert np.array_equal(r2.hand[i].grid, cards[i].grid)

    # Move cursor to Special button (slot 5) and blank out cards; latched hand MUST persist
    frame_moved = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_hand(
        frame_moved, cfg, [HandCardInfo() for _ in range(4)],
        cursor_slot=5, my_sp=9, special_active=False,
    )
    r3 = det.update(frame_moved, phase=GamePhase.TURN_HAND, turn_left=10)
    assert r3.latched
    assert r3.cursor_slot == 5
    assert r3.special_active == 0
    assert np.array_equal(r3.hand[0].grid, cards[0].grid)

    # All dark borders -> CURSOR_UNKNOWN (-1)
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert det.detect_cursor_slot(blank) == CURSOR_UNKNOWN


def test_hand_detector_dimmed_unplayable_cards() -> None:
    """Dimmed hand cards (~0.53x brightness when unplayable normally) must preserve exact
    normal/special cell geometry and SP cost instead of dropping the orange special cell
    (snap_20261122_155713 regression)."""
    cfg = create_default_config()
    det = HandDetector(cfg)

    cards = [HandCardInfo() for _ in range(4)]
    # Slot 0: normal 8-cell T-bar (7 normal + 1 protruding special, sp_cost=3)
    cards[0].valid = 1
    cards[0].sp_cost = 3
    cards[0].grid[3, 0:7] = int(CardCell.NORMAL)
    cards[0].grid[4, 2] = int(CardCell.SPECIAL)
    cards[0].cell_count = 8
    # Slot 1: bright playable card (control)
    cards[1].valid = 1
    cards[1].sp_cost = 2
    cards[1].grid[2, 2:5] = int(CardCell.NORMAL)
    cards[1].grid[3, 2] = int(CardCell.SPECIAL)
    cards[1].cell_count = 4
    # Slot 2: 1-cell all-special dimmed card (edge case: no yellow cells at all)
    cards[2].valid = 1
    cards[2].sp_cost = 1
    cards[2].grid[3, 3] = int(CardCell.SPECIAL)
    cards[2].cell_count = 1
    # Slot 3: larger dimmed card (14 cells, sp_cost=5)
    cards[3].valid = 1
    cards[3].sp_cost = 5
    cards[3].grid[2:5, 1:5] = int(CardCell.NORMAL)
    cards[3].grid[5, 1:3] = int(CardCell.NORMAL)
    cards[3].grid[2, 2] = int(CardCell.SPECIAL)
    cards[3].cell_count = 14

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_hand(frame, cfg, cards, cursor_slot=0, my_sp=2, special_active=False)

    # Dim slots 0, 2, 3 by 0.53x (simulating Splatoon 3's unplayable-card dimming overlay)
    for idx in (0, 2, 3):
        slot = cfg.hand.slots[idx]
        ox, oy = slot.grid_origin_xy
        sx, sy = slot.grid_step_xy
        x0 = max(0, int(ox - sx))
        y0 = max(0, int(oy - sy))
        x1 = min(1920, int(ox + 8 * sx + sx))
        y1 = min(1080, int(slot.sp_origin_xy[1] + 15))
        frame[y0:y1, x0:x1] = np.clip(
            np.rint(frame[y0:y1, x0:x1].astype(np.float32) * 0.53), 0, 255
        ).astype(np.uint8)

    sampled = det.sample_all_hand_cards(frame)
    for i in range(4):
        assert sampled[i].valid == 1
        assert sampled[i].cell_count == cards[i].cell_count
        assert sampled[i].sp_cost == cards[i].sp_cost
        assert np.array_equal(sampled[i].grid, cards[i].grid)


# ---------------------------------------------------------------------------
# 5. Board persistent_special Lifecycle Tests (V2-02 §4.2)
# ---------------------------------------------------------------------------

def test_persistent_special_lifecycle_rules() -> None:
    cfg = create_default_config()
    det = BoardDetector(cfg)

    def _make_board_frame(cells: np.ndarray) -> np.ndarray:
        f = np.zeros((1080, 1920, 3), dtype=np.uint8)
        _draw_synthetic_board(f, cfg, cells)
        return f

    base = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    base[cfg.wall_mask_array()] = int(BoardCell.WALL)

    # Turn 10: observe MY_SPECIAL at (10, 12) and ENEMY_SPECIAL at (15, 12) for 3 frames to latch
    b1 = base.copy()
    b1[10, 12] = int(BoardCell.MY_SPECIAL)
    b1[15, 12] = int(BoardCell.ENEMY_SPECIAL)
    f_b1 = _make_board_frame(b1)
    # 1st & 2nd frames should NOT permanently latch yet (protects against 1-frame flame flicker)
    det.update(f_b1, phase=GamePhase.TURN_HAND, turn_left=10)
    assert det.persistent_special[10, 12] == 0
    det.update(f_b1, phase=GamePhase.TURN_HAND, turn_left=10)
    assert det.persistent_special[10, 12] == 0
    res1 = det.update(f_b1, phase=GamePhase.TURN_HAND, turn_left=10)
    assert res1.board[10, 12] == int(BoardCell.MY_SPECIAL)
    assert res1.board[15, 12] == int(BoardCell.ENEMY_SPECIAL)
    assert det.persistent_special[10, 12] == int(BoardCell.MY_SPECIAL)

    # Rule 3 (Pulse immunity): (10, 12) flickers to MY_NORMAL color -> must stay MY_SPECIAL
    b_pulse = b1.copy()
    b_pulse[10, 12] = int(BoardCell.MY_NORMAL)
    res_pulse = det.update(_make_board_frame(b_pulse), phase=GamePhase.TURN_HAND, turn_left=10)
    assert res_pulse.board[10, 12] == int(BoardCell.MY_SPECIAL)

    # Rule 2 (Collision-to-wall clear, same turn the special was latched): (15, 12) turns
    # dark gray CELL_WALL for 3 consecutive frames
    b_wall = b1.copy()
    b_wall[15, 12] = int(BoardCell.WALL)
    f_wall = _make_board_frame(b_wall)
    det.update(f_wall, phase=GamePhase.TURN_HAND, turn_left=10)
    assert det.persistent_special[15, 12] == int(BoardCell.ENEMY_SPECIAL)  # 1st frame
    det.update(f_wall, phase=GamePhase.TURN_HAND, turn_left=10)
    assert det.persistent_special[15, 12] == int(BoardCell.ENEMY_SPECIAL)  # 2nd frame
    res_clr = det.update(f_wall, phase=GamePhase.TURN_HAND, turn_left=10)
    assert det.persistent_special[15, 12] == 0                             # 3rd frame -> cleared!
    assert res_clr.board[15, 12] == int(BoardCell.WALL)

    # Established special (survived a turn boundary) can never be overwritten: short
    # inconsistent bursts (flame peaks) never clear it, only a long uninterrupted streak does.
    b_wall10 = b1.copy()
    b_wall10[15, 12] = int(BoardCell.WALL)
    for _ in range(3):
        det.update(_make_board_frame(b_wall10), phase=GamePhase.TURN_HAND, turn_left=9)
    assert det.prev_turn_board is not None
    assert det.prev_turn_board[10, 12] == int(BoardCell.MY_SPECIAL)
    b_burst = b_wall10.copy()
    b_burst[10, 12] = int(BoardCell.ENEMY_NORMAL)
    f_burst = _make_board_frame(b_burst)
    f_ok = _make_board_frame(b_wall10)
    for _ in range(5):
        for _ in range(4):
            res_b = det.update(f_burst, phase=GamePhase.TURN_HAND, turn_left=9)
            assert res_b.board[10, 12] == int(BoardCell.MY_SPECIAL)
        det.update(f_ok, phase=GamePhase.TURN_HAND, turn_left=9)
    assert det.persistent_special[10, 12] == int(BoardCell.MY_SPECIAL)
    for _ in range(int(cfg.board.persistent_special_clear_frames)):
        det.update(f_burst, phase=GamePhase.TURN_HAND, turn_left=9)
    assert det.persistent_special[10, 12] == 0

    # Rule 1 (Match boundary clear): PHASE_MULLIGAN or turn_left == 12 clears remaining latch
    det.update(_make_board_frame(base), phase=GamePhase.MULLIGAN, turn_left=0)
    assert np.all(det.persistent_special == 0)

    # Re-latch (3 frames) then verify turn_left == 12 also clears
    for _ in range(3):
        det.update(f_b1, phase=GamePhase.TURN_HAND, turn_left=11)
    assert det.persistent_special[10, 12] == int(BoardCell.MY_SPECIAL)
    det.update(_make_board_frame(base), phase=GamePhase.TURN_HAND, turn_left=12)
    assert np.all(det.persistent_special == 0)

    # Mass-glitch dimmed-frame guard: >=6 sudden MY_SPECIAL cells in one frame must NOT latch
    b_dim = base.copy()
    for r in range(5, 13):
        b_dim[r, 12] = int(BoardCell.MY_SPECIAL)
    f_dim = _make_board_frame(b_dim)
    for _ in range(5):
        det.update(f_dim, phase=GamePhase.TURN_HAND, turn_left=5)
    assert np.all(det.persistent_special == 0)

    # Same-team consistency (same turn the special was latched, i.e. a false latch):
    # MY_SPECIAL read as ENEMY_NORMAL clears after 3 frames
    for _ in range(3):
        det.update(f_b1, phase=GamePhase.TURN_HAND, turn_left=5)
    assert det.persistent_special[10, 12] == int(BoardCell.MY_SPECIAL)
    b_over = b1.copy()
    b_over[10, 12] = int(BoardCell.ENEMY_NORMAL)
    f_over = _make_board_frame(b_over)
    for _ in range(3):
        det.update(f_over, phase=GamePhase.TURN_HAND, turn_left=5)
    assert det.persistent_special[10, 12] == 0

    # Leaky-integrator debounce: sparse 1-frame glitches separated by normal frames never latch
    b_norm = base.copy()
    b_norm[12, 12] = int(BoardCell.MY_NORMAL)
    b_glitch = base.copy()
    b_glitch[12, 12] = int(BoardCell.MY_SPECIAL)
    f_norm = _make_board_frame(b_norm)
    f_glitch = _make_board_frame(b_glitch)
    for _ in range(6):
        det.update(f_glitch, phase=GamePhase.TURN_HAND, turn_left=4)
        det.update(f_norm, phase=GamePhase.TURN_HAND, turn_left=4)
        det.update(f_norm, phase=GamePhase.TURN_HAND, turn_left=4)
    assert det.persistent_special[12, 12] == 0


def test_flame_immune_top_edge_and_bevel_rim_classification() -> None:
    """Verify multi-probe classifier handles rising flames without cross-tile spillover."""
    cfg = create_default_config()
    det = BoardDetector(cfg)
    sx, sy = cfg.board.cell_step_xy
    pal = cfg.board.palette_lab
    bgr = {
        "wall": _lab_to_bgr_tuple(pal["wall"]),
        "my_normal": _lab_to_bgr_tuple(pal["my_normal"]),
        "my_special": _lab_to_bgr_tuple(pal["my_special"]),
        "enemy_normal": _lab_to_bgr_tuple(pal["enemy_normal"]),
        "enemy_special": _lab_to_bgr_tuple(pal["enemy_special"]),
    }

    base = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    base[cfg.wall_mask_array()] = int(BoardCell.WALL)
    # (12, 12): flaming MY_SPECIAL; (11, 12): ENEMY_NORMAL right above it
    base[12, 12] = int(BoardCell.MY_SPECIAL)
    base[11, 12] = int(BoardCell.ENEMY_NORMAL)
    # (16, 14): flaming ENEMY_SPECIAL; (15, 14): ENEMY_NORMAL right above it
    base[16, 14] = int(BoardCell.ENEMY_SPECIAL)
    base[15, 14] = int(BoardCell.ENEMY_NORMAL)
    # (8, 13): real silver collision wall
    base[8, 13] = int(BoardCell.WALL)

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_board(frame, cfg, base)

    # 1) Paint yellow flame over center & top edge of flaming MY_SPECIAL (12, 12)
    cx, cy = int(round(det.grid_xs[12, 12])), int(round(det.grid_ys[12, 12]))
    cv2.rectangle(frame, (cx - 6, cy - int(0.4 * sy)), (cx + 6, cy + 4), bgr["my_normal"], -1)

    # 2) Paint rising yellow/orange flame spillover over center & lower half of blue tile (11, 12)
    cx, cy = int(round(det.grid_xs[11, 12])), int(round(det.grid_ys[11, 12]))
    cv2.rectangle(frame, (cx - int(0.4 * sx), cy - 2), (cx + int(0.4 * sx), cy + int(0.4 * sy)), bgr["my_special"], -1)

    # 3) Paint white-peak flame over center & top edge of flaming ENEMY_SPECIAL (16, 14)
    cx, cy = int(round(det.grid_xs[16, 14])), int(round(det.grid_ys[16, 14]))
    cv2.rectangle(frame, (cx - 6, cy - int(0.4 * sy)), (cx + 6, cy + 4), (255, 255, 255), -1)

    # 4) Paint white-cyan flame tip over center & lower half of blue tile (15, 14)
    cx, cy = int(round(det.grid_xs[15, 14])), int(round(det.grid_ys[15, 14]))
    cv2.rectangle(frame, (cx - int(0.4 * sx), cy - 2), (cx + int(0.4 * sx), cy + int(0.4 * sy)), (240, 240, 240), -1)

    # 5) Narrow center orange flame tongue hitting T(0, -0.35) of a silver collision wall (8, 13)
    #    while its side rims ML & MR remain WALL (snap_20261122_161528 regression)
    cx, cy = int(round(det.grid_xs[8, 13])), int(round(det.grid_ys[8, 13]))
    cv2.rectangle(frame, (cx - 4, cy - int(0.4 * sy)), (cx + 4, cy + 4), bgr["my_special"], -1)
    #    Also test a yellow flame tip hitting T on another collision wall (7, 13)
    base[7, 13] = int(BoardCell.WALL)
    cx7, cy7 = int(round(det.grid_xs[7, 13])), int(round(det.grid_ys[7, 13]))
    hx, hy = max(4, int(sx * 0.4)), max(4, int(sy * 0.4))
    cv2.rectangle(frame, (cx7 - hx, cy7 - hy), (cx7 + hx, cy7 + hy), bgr["wall"], -1)
    cv2.rectangle(frame, (cx7 - 4, cy7 - int(0.4 * sy)), (cx7 + 4, cy7 + 4), bgr["my_normal"], -1)

    # 6) Narrow center cyan flame tongue hitting T(0, -0.35) of a blue tile (15, 14)
    cx, cy = int(round(det.grid_xs[15, 14])), int(round(det.grid_ys[15, 14]))
    cv2.rectangle(frame, (cx - 4, cy - int(0.4 * sy)), (cx + 4, cy - 2), bgr["enemy_special"], -1)
    # Keep ML/MR blue on (15, 14)
    cv2.rectangle(frame, (cx - hx, cy - 2), (cx - 5, cy + 4), bgr["enemy_normal"], -1)
    cv2.rectangle(frame, (cx + 5, cy - 2), (cx + hx, cy + 4), bgr["enemy_normal"], -1)

    pred = det.classify_raw(det.sample_board_lab(frame), frame_bgr=frame)
    assert pred[12, 12] == int(BoardCell.MY_SPECIAL)
    assert pred[11, 12] == int(BoardCell.ENEMY_NORMAL)
    assert pred[16, 14] == int(BoardCell.ENEMY_SPECIAL)
    assert pred[15, 14] == int(BoardCell.ENEMY_NORMAL)
    assert pred[8, 13] == int(BoardCell.WALL)
    assert pred[7, 13] == int(BoardCell.WALL)


def test_flame_spillover_above_special_never_latches_or_displays() -> None:
    """A (newly-painted gating) + B (per-turn quota) + C (vertical suppression & display hold)."""
    cfg = create_default_config()
    det = BoardDetector(cfg)
    wall = cfg.wall_mask_array()
    my_sp, en_sp = int(BoardCell.MY_SPECIAL), int(BoardCell.ENEMY_SPECIAL)
    my_n, en_n = int(BoardCell.MY_NORMAL), int(BoardCell.ENEMY_NORMAL)
    for rc in ((12, 12), (11, 12), (12, 14), (11, 14), (20, 10), (15, 16), (18, 10), (14, 15), (13, 15)):
        assert not wall[rc]

    def _frame(cells: np.ndarray) -> np.ndarray:
        f = np.zeros((1080, 1920, 3), dtype=np.uint8)
        _draw_synthetic_board(f, cfg, cells)
        return f

    base = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    base[wall] = int(BoardCell.WALL)
    base[12, 12] = my_sp
    base[11, 12] = en_n   # blue tile above my lit special
    base[12, 14] = my_sp
    base[11, 14] = my_n   # yellow tile above my lit special
    f_base = _frame(base)

    # Turn 5: specials placed on EMPTY cells latch normally
    for _ in range(3):
        det.update(f_base, phase=GamePhase.TURN_HAND, turn_left=5)
    assert det.persistent_special[12, 12] == my_sp
    assert det.persistent_special[12, 14] == my_sp

    # Turn 4: flames now paint the tiles above orange in EVERY frame (worst case)
    flame = base.copy()
    flame[11, 12] = my_sp
    flame[11, 14] = my_sp
    f_flame = _frame(flame)
    for _ in range(40):
        res = det.update(f_flame, phase=GamePhase.TURN_HAND, turn_left=4)
        # C. display hold: never shown as special, keeps original team colour
        assert res.board[11, 12] == en_n
        assert res.board[11, 14] == my_n
    assert det.prev_turn_board is not None
    # A. pre-existing tiles can never become NEW specials
    assert det.persistent_special[11, 12] == 0
    assert det.persistent_special[11, 14] == 0
    assert det.persistent_special[12, 12] == my_sp

    # C. white-peak flame (reads as WALL) over a coloured tile is held too
    peak = base.copy()
    peak[11, 12] = int(BoardCell.WALL)
    res = det.update(_frame(peak), phase=GamePhase.TURN_HAND, turn_left=4)
    assert res.board[11, 12] == en_n

    # A. a genuinely new special on an EMPTY cell still latches in 3 frames this turn
    placed = base.copy()
    placed[20, 10] = my_sp
    f_placed = _frame(placed)
    for _ in range(3):
        res = det.update(f_placed, phase=GamePhase.TURN_HAND, turn_left=4)
    assert det.persistent_special[20, 10] == my_sp
    assert res.board[20, 10] == my_sp

    # B. quota: two new MY_SPECIAL candidates in one turn -> only the bottom-most latches
    two = placed.copy()
    two[15, 16] = my_sp
    two[18, 10] = my_sp
    f_two = _frame(two)
    for _ in range(3):
        det.update(f_two, phase=GamePhase.TURN_HAND, turn_left=3)  # turn change confirm
    for _ in range(5):
        det.update(f_two, phase=GamePhase.TURN_HAND, turn_left=3)
    assert det.persistent_special[18, 10] == my_sp
    assert det.persistent_special[15, 16] == 0

    # C. without gating (no previous-turn reference), flicker above a special never latches,
    # while a genuinely stacked special (stable reading) still latches after the longer window.
    det2 = BoardDetector(cfg)
    b2 = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    b2[wall] = int(BoardCell.WALL)
    b2[14, 15] = my_sp
    b2[13, 15] = my_n
    f_norm2 = _frame(b2)
    b2f = b2.copy()
    b2f[13, 15] = my_sp
    f_flk2 = _frame(b2f)
    for i in range(90):
        det2.update(f_flk2 if i % 3 == 0 else f_norm2, phase=GamePhase.TURN_HAND, turn_left=6)
    assert det2.prev_turn_board is None
    assert det2.persistent_special[14, 15] == my_sp
    assert det2.persistent_special[13, 15] == 0
    for _ in range(int(cfg.board.special_latch_frames_above_special)):
        det2.update(f_flk2, phase=GamePhase.TURN_HAND, turn_left=6)
    assert det2.persistent_special[13, 15] == my_sp
    _ = en_sp


def test_enemy_special_above_my_lit_special_survives_flame_bursts() -> None:
    """Live regression (snap_20261122_153436/153439): an ENEMY_SPECIAL sitting directly above
    my lit MY_SPECIAL periodically reads W/MS/MN/MS for 4 frames every ~25 frames (my orange
    flame + white peak). It must stay latched and displayed as ENEMY_SPECIAL in every frame."""
    cfg = create_default_config()
    det = BoardDetector(cfg)
    wall = cfg.wall_mask_array()
    my_sp, en_sp = int(BoardCell.MY_SPECIAL), int(BoardCell.ENEMY_SPECIAL)

    def _frame(cells: np.ndarray) -> np.ndarray:
        f = np.zeros((1080, 1920, 3), dtype=np.uint8)
        _draw_synthetic_board(f, cfg, cells)
        return f

    base = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    base[wall] = int(BoardCell.WALL)
    base[12, 12] = my_sp
    base[11, 12] = en_sp
    f_base = _frame(base)
    burst_vals = (int(BoardCell.WALL), my_sp, int(BoardCell.MY_NORMAL), my_sp)
    f_burst = []
    for v in burst_vals:
        b = base.copy()
        b[11, 12] = v
        f_burst.append(_frame(b))

    # Turn 6: both specials placed (unlit) -> latched
    for _ in range(20):
        det.update(f_base, phase=GamePhase.TURN_HAND, turn_left=6)
    assert det.persistent_special[11, 12] == en_sp
    assert det.persistent_special[12, 12] == my_sp

    # Turns 5 & 4: both lit -> periodic 4-frame bursts over the enemy special
    for turn in (5, 4):
        for _ in range(4):
            for fb in f_burst:
                res = det.update(fb, phase=GamePhase.TURN_HAND, turn_left=turn)
                assert res.board[11, 12] == en_sp
            for _ in range(21):
                res = det.update(f_base, phase=GamePhase.TURN_HAND, turn_left=turn)
                assert res.board[11, 12] == en_sp
                assert res.board[12, 12] == my_sp
        assert det.persistent_special[11, 12] == en_sp

    # Even if it was never latched (e.g. vision started mid-match during a synchronized 3-cell
    # burst cycle where (10,12) ENEMY_NORMAL above (11,12) ENEMY_SPECIAL reads 3 consecutive
    # ENEMY_SPECIAL frames while (11,12) dips to MY_NORMAL before latching), (11,12) latches
    # cleanly and (10,12) NEVER falsely latches as ENEMY_SPECIAL.
    en_n = int(BoardCell.ENEMY_NORMAL)
    base3 = base.copy()
    base3[10, 12] = en_n
    f_base3 = _frame(base3)
    # Synchronized burst: (11,12) = W, MS, MN, MN, MS; (10,12) = W, ES, ES, ES, W
    sync_pairs = (
        (int(BoardCell.WALL), int(BoardCell.WALL)),
        (my_sp, en_sp),
        (int(BoardCell.MY_NORMAL), en_sp),
        (int(BoardCell.MY_NORMAL), en_sp),
        (my_sp, int(BoardCell.WALL)),
    )
    f_sync = []
    for v11, v10 in sync_pairs:
        b = base3.copy()
        b[11, 12] = v11
        b[10, 12] = v10
        f_sync.append(_frame(b))

    det2 = BoardDetector(cfg)
    seen11, seen10 = [], []
    # Prime 5 normal frames so (11,12) is seen before the first burst (not yet latched)
    for _ in range(5):
        r = det2.update(f_base3, phase=GamePhase.TURN_HAND, turn_left=4)
        seen11.append(int(r.board[11, 12]))
        seen10.append(int(r.board[10, 12]))
    for _ in range(6):
        for fb in f_sync:
            r = det2.update(fb, phase=GamePhase.TURN_HAND, turn_left=4)
            seen11.append(int(r.board[11, 12]))
            seen10.append(int(r.board[10, 12]))
        for _ in range(21):
            r = det2.update(f_base3, phase=GamePhase.TURN_HAND, turn_left=4)
            seen11.append(int(r.board[11, 12]))
            seen10.append(int(r.board[10, 12]))
    assert det2.persistent_special[12, 12] == my_sp
    assert det2.persistent_special[11, 12] == en_sp
    assert det2.persistent_special[10, 12] == 0
    assert all(v == en_sp for v in seen11[-60:])
    assert all(v == en_n for v in seen10[-60:])

    # A real permanent collision wall directly above a lit special breaks through flame_wall
    # hold after >= 6 consecutive WALL frames instead of being masked forever.
    wall_above = base3.copy()
    wall_above[10, 12] = int(BoardCell.WALL)
    f_wall_above = _frame(wall_above)
    for i in range(5):
        res_w = det2.update(f_wall_above, phase=GamePhase.TURN_HAND, turn_left=4)
        assert res_w.board[10, 12] == en_n
    res_w6 = det2.update(f_wall_above, phase=GamePhase.TURN_HAND, turn_left=4)
    assert res_w6.board[10, 12] == int(BoardCell.WALL)

    # Once (10,12) is observed as a collision WALL, an unlatched MY_SPECIAL flame flicker
    # over it must display WALL (not MY_NORMAL) and never latch (snap_20261122_161528).
    wall_flk = wall_above.copy()
    wall_flk[10, 12] = my_sp
    res_wf = det2.update(_frame(wall_flk), phase=GamePhase.TURN_HAND, turn_left=4)
    assert res_wf.board[10, 12] == int(BoardCell.WALL)
    assert det2.persistent_special[10, 12] == 0

    # Live regression (snap_20261122_213938): Turn 2 has MY_NORMAL at (12, 16) directly above
    # ENEMY_SPECIAL at (13, 16). On Turn 1, an Enemy Special Attack overwrites (12, 16) with a
    # real ENEMY_SPECIAL! It MUST latch cleanly as ENEMY_SPECIAL after latch_above frames (and
    # report pending_special_latch=True while confirming) instead of sticking as MY_NORMAL forever.
    det3 = BoardDetector(cfg)
    my_n = int(BoardCell.MY_NORMAL)
    t2_board = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    t2_board[wall] = int(BoardCell.WALL)
    t2_board[13, 16] = en_sp
    t2_board[12, 16] = my_n
    f_t2 = _frame(t2_board)
    for _ in range(5):
        det3.update(f_t2, phase=GamePhase.TURN_HAND, turn_left=2)
    assert det3.persistent_special[13, 16] == en_sp
    assert det3.last_clean_board[12, 16] == my_n

    # Turn 1: first test transient 3-frame cyan flame flicker over (12, 16) -> must NOT latch!
    t1_sp = t2_board.copy()
    t1_sp[12, 16] = en_sp
    f_t1_sp = _frame(t1_sp)
    for _ in range(3):
        det3.update(f_t2, phase=GamePhase.TURN_HAND, turn_left=1)  # turn 2->1 confirmed
    for _ in range(3):
        det3.update(f_t1_sp, phase=GamePhase.TURN_HAND, turn_left=1)
    for _ in range(10):
        r_norm = det3.update(f_t2, phase=GamePhase.TURN_HAND, turn_left=1)
        assert r_norm.board[12, 16] == my_n
    assert det3.persistent_special[12, 16] == 0

    # Now Enemy Special Attack genuinely overwrites (12, 16) with ENEMY_SPECIAL continuously:
    # pending_special_latch is True while confirming, then latches cleanly to ENEMY_SPECIAL!
    saw_pending = False
    res_fin = None
    for _ in range(int(cfg.board.special_latch_frames_above_special) + 2):
        res_fin = det3.update(f_t1_sp, phase=GamePhase.TURN_HAND, turn_left=1)
        if res_fin.pending_special_latch:
            saw_pending = True
    assert saw_pending
    assert det3.persistent_special[12, 16] == en_sp
    assert res_fin is not None and res_fin.board[12, 16] == en_sp
    assert not res_fin.pending_special_latch


# ---------------------------------------------------------------------------
# 6. Preview Tracker IoU Tests (V2-02 §5)
# ---------------------------------------------------------------------------

def test_preview_tracker_exact_negative_anchor_and_no_small_card_false_match() -> None:
    cfg = create_default_config()
    wall_mask = np.zeros((27, 27), dtype=bool)
    tracker = PreviewTracker(cfg.board, wall_mask)

    # Card 0: 3-cell small card
    small_card = HandCardInfo(valid=1, sp_cost=1, cell_count=3)
    small_card.grid[3, 3] = int(CardCell.NORMAL)
    small_card.grid[3, 4] = int(CardCell.NORMAL)
    small_card.grid[4, 3] = int(CardCell.SPECIAL)

    # Card 1: 12-cell big card (3x4 block placed at grid[2:5, 2:6])
    big_card = HandCardInfo(valid=1, sp_cost=5, cell_count=12)
    big_card.grid[2:5, 2:6] = int(CardCell.NORMAL)

    hand = [small_card, big_card, HandCardInfo(), HandCardInfo()]

    # 1) Empty diff_map -> PREVIEW_NONE (-128, -128)
    empty_res = tracker.track_from_diff_map(np.zeros((27, 27), dtype=np.uint8), hand)
    assert empty_res.preview_row == PREVIEW_NONE
    assert empty_res.preview_col == PREVIEW_NONE

    # 2) Big 12-cell card lit at negative anchor r0=-2, c0=-1 -> occupies board[0:3, 1:5]
    diff_big = np.zeros((27, 27), dtype=np.uint8)
    diff_big[0:3, 1:5] = 1
    t0 = time.perf_counter()
    res_big = tracker.track_from_diff_map(diff_big, hand)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res_big.preview_row == -2
    assert res_big.preview_col == -1
    assert res_big.matched_slot == 1
    assert res_big.best_iou == pytest.approx(1.0)
    assert elapsed_ms < 25.0

    # 3) Crucial V2-02 anti-false-match check: if ONLY small 3-cell card is in hand
    #    while 12 cells are lit, IoU = 3/12 = 0.25 < 0.75 -> MUST return PREVIEW_NONE!
    res_small_only = tracker.track_from_diff_map(diff_big, [small_card, HandCardInfo(), HandCardInfo(), HandCardInfo()])
    assert res_small_only.best_iou == pytest.approx(0.25)
    assert res_small_only.preview_row == PREVIEW_NONE
    assert res_small_only.preview_col == PREVIEW_NONE


def test_build_diff_map_suppresses_special_pulse_noise() -> None:
    clean_lab = np.full((27, 27, 3), [78.0, 128.0, 126.0], dtype=np.float32)
    cur_lab = clean_lab.copy()
    # Special cell at (10, 10) pulses by +28 in L (above normal 22, below special 42)
    cur_lab[10, 10, 0] += 28.0
    # Real preview cell at (12, 12) shifts by +35 in b
    cur_lab[12, 12, 2] += 35.0

    clean_cells = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    clean_cells[10, 10] = int(BoardCell.MY_SPECIAL)
    wall_mask = np.zeros((27, 27), dtype=bool)

    diff = build_diff_map(
        cur_lab, clean_lab, wall_mask,
        clean_board_cells=clean_cells,
        diff_threshold=22.0,
        special_diff_threshold=42.0,
    )
    assert diff[10, 10] == 0  # suppressed!
    assert diff[12, 12] == 1  # detected!


def test_preview_tracker_handles_wall_overhang_ui_exclusion_and_offgrid() -> None:
    """Regression for snap_20261122_211656: cards overhanging onto wall_mask or off-grid must track cleanly."""
    cfg = MapConfig.load(
        Path(__file__).resolve().parent.parent
        / "platform"
        / "pc"
        / "configs"
        / "map_config_girder_for_battle.json"
    )
    wall_mask = cfg.wall_mask_array()
    tracker = PreviewTracker(cfg.board, wall_mask)

    # Exact 9-cell Zapfish (电池鲶鱼) shape from snap_20261122_211656:
    # Placed at anchor (r0=17, c0=2) -> cells at:
    #   playable (~wall_mask): (19,7), (20,5), (20,6), (21,5), (21,6=S), (21,7)
    #   wall_mask overhang:    (22,4), (22,6), (22,7)
    zapfish = HandCardInfo(valid=1, sp_cost=4, cell_count=9)
    for dr, dc, val in (
        (2, 5, CardCell.NORMAL),
        (3, 3, CardCell.NORMAL),
        (3, 4, CardCell.NORMAL),
        (4, 3, CardCell.NORMAL),
        (4, 4, CardCell.SPECIAL),
        (4, 5, CardCell.NORMAL),
        (5, 2, CardCell.NORMAL),
        (5, 4, CardCell.NORMAL),
        (5, 5, CardCell.NORMAL),
    ):
        zapfish.grid[dr, dc] = int(val)
    hand = [zapfish, HandCardInfo(), HandCardInfo(), HandCardInfo()]

    # Case 1: Full Lab pipeline (clean_lab -> cur_lab with 9 striped cells + fake right-side card art change!)
    clean_lab = np.full((27, 27, 3), [56.0, 148.0, 96.0], dtype=np.float32)
    clean_lab[~wall_mask] = [7.0, 128.0, 128.0]
    cur_lab = clean_lab.copy()
    for r, c in ((19, 7), (20, 5), (20, 6), (21, 5), (21, 6), (21, 7), (22, 4), (22, 6), (22, 7)):
        cur_lab[r, c] = [128.0, 137.0, 110.0]  # bright white/black preview stripes
    # Simulate right-side selected-card artwork changing in TURN_BOARD (cols 24..26, gx >= 1590)
    cur_lab[12:24, 24:27] = [210.0, 180.0, 170.0]

    res_full = tracker.track(cur_lab, clean_lab, hand, target_slot=0, target_rotation=0)
    assert res_full.preview_row == 17
    assert res_full.preview_col == 2
    assert res_full.best_iou == pytest.approx(1.0)
    assert res_full.diff_count == 9  # right-side card art change strictly ignored!

    # Case 2: Even if ONLY the 6 playable cells were visible (e.g., overhanging past UI boundary),
    # visible-masked IoU still locks onto exact anchor (17, 2) with IoU = 1.0!
    diff_play_only = np.zeros((27, 27), dtype=np.uint8)
    for r, c in ((19, 7), (20, 5), (20, 6), (21, 5), (21, 6), (21, 7)):
        diff_play_only[r, c] = 1
    res_clipped = tracker.track_from_diff_map(
        diff_play_only, hand, target_slot=0, target_rotation=0, visible_mask=~wall_mask
    )
    assert res_clipped.preview_row == 17
    assert res_clipped.preview_col == 2
    assert res_clipped.best_iou == pytest.approx(1.0)

    # Case 3: Off-grid overhang above row 0 (card cells at rows -1, 0, 1 -> anchor r0 = -3)
    bar3 = HandCardInfo(valid=1, sp_cost=2, cell_count=6)
    bar3.grid[2:5, 3:5] = int(CardCell.NORMAL)  # 3x2 vertical block
    diff_off = np.zeros((27, 27), dtype=np.uint8)
    diff_off[0:2, 10:12] = 1  # bottom 2 rows visible inside [0..26], top row overhangs at r = -1
    tr_open = PreviewTracker(create_default_config().board, np.zeros((27, 27), dtype=bool))
    res_off = tr_open.track_from_diff_map(diff_off, [bar3, HandCardInfo(), HandCardInfo(), HandCardInfo()])
    assert res_off.preview_row == -3
    assert res_off.preview_col == 7
    assert res_off.best_iou == pytest.approx(1.0)

    # Case 4: Regression for snap_20261122_212930 (Special Attack banner at row 24 cols 18..21
    # + 4 burning blue enemy specials pulsing +70 Lab at rows 3..5 while 3-cell SplatBomb sits at top row 0..1)
    ms_cfg = MapConfig.load(
        Path(__file__).resolve().parent.parent
        / "platform"
        / "pc"
        / "configs"
        / "map_config_main_street.json"
    )
    ms_wm = ms_cfg.wall_mask_array()
    ms_tr = PreviewTracker(ms_cfg.board, ms_wm)
    splat_bomb = HandCardInfo(valid=1, sp_cost=1, cell_count=3)
    # R0: (3,4)=NORMAL, (4,3)=NORMAL, (4,4)=SPECIAL -> R1 (CW 90): (4,4)=NORMAL, (3,3)=NORMAL, (4,3)=SPECIAL
    # Wait: match exact R1 L-shape at (0,13), (1,13), (1,14):
    splat_bomb.grid[2, 4] = int(CardCell.NORMAL)
    splat_bomb.grid[3, 3] = int(CardCell.NORMAL)
    splat_bomb.grid[3, 4] = int(CardCell.SPECIAL)
    # R1 of (2,4),(3,3),(3,4) -> (4,5),(3,4),(4,4) => at anchor (-3, 9) occupies (0,13),(1,13),(1,14)!
    ms_clean = np.full((27, 27, 3), [55.0, 148.0, 96.0], dtype=np.float32)
    ms_clean[~ms_wm] = [5.0, 130.0, 124.0]
    ms_cur = ms_clean.copy()
    for r, c in ((0, 13), (1, 13), (1, 14)):
        ms_cur[r, c] = [105.0, 130.0, 124.0]
    # Simulate 4 burning blue enemy specials pulsing +70 Lab (suppressed by 78.0 threshold)
    ms_cells = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    ms_cells[ms_wm] = int(BoardCell.WALL)
    for r, c in ((3, 12), (3, 14), (5, 13), (5, 14)):
        ms_cells[r, c] = int(BoardCell.ENEMY_SPECIAL)
        ms_cur[r, c] = ms_clean[r, c] + np.array([70.0, 0.0, 0.0], dtype=np.float32)
    # Simulate Special Attack bottom-right banner ("在与 [SP] 相连的位置发动!") at row 24 cols 18..21
    ms_cur[24, 18:22] = [208.0, 130.0, 180.0]

    res_sp = ms_tr.track(
        ms_cur, ms_clean,
        [splat_bomb, HandCardInfo(), HandCardInfo(), HandCardInfo()],
        clean_board_cells=ms_cells,
        target_slot=0,
        target_rotation=1,
    )
    assert res_sp.preview_row == -3
    assert res_sp.preview_col == 9
    assert res_sp.best_iou == pytest.approx(1.0)
    assert res_sp.diff_count == 3  # both banner AND 70-Lab flame pulses completely suppressed!

    # Even if an extreme +95 Lab stray flame flicker breaks through elsewhere on the board,
    # connected-component cluster fallback STILL isolates the clean 3-cell preview with IoU=1.0!
    ms_cur[10, 11] = ms_clean[10, 11] + np.array([95.0, 0.0, 0.0], dtype=np.float32)
    ms_cur[10, 12] = ms_clean[10, 12] + np.array([95.0, 0.0, 0.0], dtype=np.float32)
    res_cluster = ms_tr.track(
        ms_cur, ms_clean,
        [splat_bomb, HandCardInfo(), HandCardInfo(), HandCardInfo()],
        clean_board_cells=ms_cells,
        target_slot=0,
        target_rotation=1,
    )
    assert res_cluster.preview_row == -3
    assert res_cluster.preview_col == 9
    assert res_cluster.best_iou == pytest.approx(1.0)


def test_preview_tracker_same_color_sp_texture_diff_score_ui_and_selected_card_lock() -> None:
    """Regression for snap_20261122_220925:
    1) Orange-dotted Special preview over same-color dimmed MY_NORMAL cancels mean Lab diff
       (~6 < 22) but raises 13x13 BGR texture std-dev by +30 -> caught cleanly by delta_std!
    2) Left-side legal-placement score delta ('-> 73 / -> 96' at x <= 773) is excluded from
       track_mask while Double Gemini (22, 4) overhang at x = 795 stays included.
    3) Selected-card white ribbon locks PreviewTracker to the selected slot automatically in
       TURN_BOARD (even with target_slot=None), and enables unique flame-occlusion recovery.
    """
    configs_dir = Path(__file__).resolve().parent.parent / "platform" / "pc" / "configs"
    tp_cfg = MapConfig.load(configs_dir / "map_config_thunder_point.json")
    dg_cfg = MapConfig.load(configs_dir / "map_config_girder_for_battle.json")

    tp_wm = tp_cfg.wall_mask_array()
    tp_tr = PreviewTracker(tp_cfg.board, tp_wm)
    dg_tr = PreviewTracker(dg_cfg.board, dg_cfg.wall_mask_array())

    # 1. Left-side score delta cells on Thunder Point excluded; Double Gemini (22,4) preserved
    assert not tp_tr.track_mask[13, 3]
    assert not tp_tr.track_mask[17, 2]
    assert dg_tr.track_mask[22, 4]

    # 2. Same-color orange-dotted SP preview over dimmed yellow MY_NORMAL at (22, 5),
    #    with yellow-striped normal cells at (22, 6) and (23, 6) (S3 Splat Bomb R3 @ (19, 2))
    s0_bar2 = HandCardInfo(valid=1, sp_cost=1, cell_count=2)
    s0_bar2.grid[3, 4] = int(CardCell.NORMAL)
    s0_bar2.grid[4, 4] = int(CardCell.NORMAL)

    s3_bomb = HandCardInfo(valid=1, sp_cost=1, cell_count=3)
    s3_bomb.grid[3, 4] = int(CardCell.SPECIAL)
    s3_bomb.grid[4, 3] = int(CardCell.NORMAL)
    s3_bomb.grid[4, 4] = int(CardCell.NORMAL)
    hand = [s0_bar2, HandCardInfo(), HandCardInfo(), s3_bomb]

    clean_cells = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    clean_cells[tp_wm] = int(BoardCell.WALL)
    clean_cells[22, 5] = int(BoardCell.MY_NORMAL)
    clean_cells[22, 6] = int(BoardCell.ENEMY_NORMAL)
    clean_cells[23, 6] = int(BoardCell.ENEMY_NORMAL)
    clean_cells[23, 7] = int(BoardCell.ENEMY_SPECIAL)  # burning enemy SP directly right of (23,6)

    clean_lab = np.full((27, 27, 3), [55.0, 148.0, 96.0], dtype=np.float32)
    clean_lab[~tp_wm] = [10.0, 128.0, 128.0]
    clean_lab[22, 5] = [160.0, 108.0, 195.0]  # dimmed MY_NORMAL
    clean_lab[22, 6] = [48.0, 152.0, 72.0]    # dimmed ENEMY_NORMAL
    clean_lab[23, 6] = [48.0, 152.0, 72.0]
    clean_std = np.full((27, 27), 3.4, dtype=np.float32)

    cur_lab = clean_lab.copy()
    cur_std = clean_std.copy()
    # (22, 5): mean Lab changes only by ~6 (< 22!), but dotted texture std jumps to 34.04!
    cur_lab[22, 5] = [158.0, 113.0, 193.0]
    cur_std[22, 5] = 34.04
    # (22, 6) & (23, 6): strong yellow stripes on dimmed blue (both Lab & std jump)
    cur_lab[22, 6] = [148.0, 118.0, 140.0]
    cur_lab[23, 6] = [145.0, 120.0, 138.0]
    cur_std[22, 6] = 138.5
    cur_std[23, 6] = 132.9
    # Simulate left score delta ('-> 73', '-> 96') and burning flame texture on (22, 7) (above_special)
    cur_lab[13, 3] = [160.0, 130.0, 120.0]
    cur_lab[17, 2] = [195.0, 100.0, 190.0]
    cur_std[22, 7] = 124.7  # above (23, 7) ENEMY_SPECIAL -> must NOT trigger false texture diff!

    # Without texture std, (22, 5) is missed (only 2/3 cells lit -> IoU=0.667 -> PREVIEW_NONE!)
    res_no_std = tp_tr.track(
        cur_lab, clean_lab, hand, clean_board_cells=clean_cells, target_slot=3
    )
    assert res_no_std.preview_row == PREVIEW_NONE
    assert res_no_std.diff_count == 2

    # With texture std, all 3 cells light up cleanly (0 score boxes, 0 flame noise) -> IoU=1.0!
    res_std = tp_tr.track(
        cur_lab,
        clean_lab,
        hand,
        clean_board_cells=clean_cells,
        target_slot=3,
        current_board_std=cur_std,
        clean_board_std=clean_std,
    )
    assert res_std.preview_row == 19
    assert res_std.preview_col == 2
    assert res_std.matched_slot == 3
    assert res_std.matched_rotation == 3
    assert res_std.best_iou == pytest.approx(1.0)
    assert res_std.diff_count == 3

    # 3. Selected-card flame-occlusion fallback: if the 3rd cell of S3 sits directly on a
    #    flame-suppressed cell (above_special) with diff=0, target_slot=3 uniquely recovers anchor!
    cur_occ_lab = clean_lab.copy()
    cur_occ_std = clean_std.copy()
    # Place S3 R0 at anchor (18, 3) -> cells (21, 7)=SP, (22, 6)=N, (22, 7)=N
    # Here (22, 7) is above (23, 7) ENEMY_SPECIAL (flame_suppressed) and stays unlit!
    cur_occ_lab[21, 7] = [150.0, 118.0, 150.0]
    cur_occ_lab[22, 6] = [150.0, 118.0, 150.0]
    res_occ = tp_tr.track(
        cur_occ_lab,
        clean_lab,
        hand,
        clean_board_cells=clean_cells,
        target_slot=3,
        current_board_std=cur_occ_std,
        clean_board_std=clean_std,
    )
    assert res_occ.preview_row == 18
    assert res_occ.preview_col == 3
    assert res_occ.matched_slot == 3
    assert res_occ.best_iou == pytest.approx(1.0)

    # 4. End-to-end VisionExtractor: white card-name ribbon above S3 in TURN_BOARD automatically
    #    locks PreviewTracker to S3 (never falsely matching S0 even with target_slot=None!)
    ext = VisionExtractor(tp_cfg)
    frame_hand = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_board(frame_hand, tp_cfg, clean_cells)
    _draw_synthetic_hand(frame_hand, tp_cfg, hand, cursor_slot=0, my_sp=4, special_active=False)
    for _ in range(2):
        ext.process_frame(frame_hand, phase_override=GamePhase.TURN_HAND)

    # Build TURN_BOARD frame: paint dotted high-texture same-mean preview at (22, 5)
    # and bright stripes at (22, 6) & (23, 6), plus the white card-name ribbon above Slot 3!
    frame_board = frame_hand.copy()
    ox, oy = tp_cfg.board.origin_xy
    sx, sy = tp_cfg.board.cell_step_xy
    # Draw high-texture checkerboard on (22, 5) whose average BGR equals clean MY_NORMAL
    base_y_bgr = _lab_to_bgr_tuple(tp_cfg.board.palette_lab["my_normal"])
    cx5, cy5 = int(round(ox + 5 * sx)), int(round(oy + 22 * sy))
    for dy_i in range(-12, 13):
        for dx_i in range(-12, 13):
            delta = 40 if ((dx_i // 3 + dy_i // 3) % 2 == 0) else -40
            pix = tuple(int(np.clip(ch + delta, 0, 255)) for ch in base_y_bgr)
            frame_board[cy5 + dy_i, cx5 + dx_i] = pix
    # Paint (22, 6) & (23, 6) bright yellow preview
    for br, bc in ((22, 6), (23, 6)):
        cx_i, cy_i = int(round(ox + bc * sx)), int(round(oy + br * sy))
        cv2.rectangle(frame_board, (cx_i - 14, cy_i - 14), (cx_i + 14, cy_i + 14), base_y_bgr, -1)
    # Draw white card-name ribbon above Slot 3 (like Switch TURN_BOARD UI)
    s3_cfg = tp_cfg.hand.slots[3]
    rcx = int(round(s3_cfg.grid_origin_xy[0] + 3.5 * s3_cfg.grid_step_xy[0]))
    rcy = int(round(s3_cfg.grid_origin_xy[1] - 2.3 * s3_cfg.grid_step_xy[1]))
    cv2.rectangle(frame_board, (rcx - 50, rcy - 12), (rcx + 50, rcy + 12), (210, 210, 210), -1)

    assert ext.hand_detector.detect_selected_slot_ribbon(frame_board) == 3
    res_e2e = ext.process_frame(frame_board, phase_override=GamePhase.TURN_BOARD)
    assert res_e2e.preview_result.matched_slot == 3
    assert (res_e2e.packet.preview_row, res_e2e.packet.preview_col) == (19, 2)
    assert res_e2e.preview_result.best_iou == pytest.approx(1.0)


def test_preview_card_count_shape_guards_dimming_selection_and_recovery() -> None:
    """Regression for snap_20261122_222747 (Turn 8 Thunder Point, 65% EMPTY board, Special Attack):
    1) select_best_clean_reference must pick dimmed clean_special_board_lab even when >65% of
       playable cells are EMPTY black tiles (where median over all playable cells coin-flips).
    2) Card cell-count anomaly guard blocks false connected-component matches on polluted boards.
    3) Automatic dimming adaptation (dim_adapted) recovers exact anchor when clean_special_board_lab
       is missing, and high-texture card-shape recovery (texture_shape) recovers even under total
       Lab reference corruption.
    4) Unique full-recall shape fit recovers 1..3 touching stray cells for asymmetric cards while
       strictly rejecting ambiguous placements for symmetric cards.
    5) BoardDetector preserves clean_special_board_lab within a turn, guards clean_board_lab from
       dimmed transition frames, and HandDetector detects TURN_BOARD Special banner (SP_ACT=1).
    """
    configs_dir = Path(__file__).resolve().parent.parent / "platform" / "pc" / "configs"
    tp_cfg = MapConfig.load(configs_dir / "map_config_thunder_point.json")
    tp_wm = tp_cfg.wall_mask_array()
    tr = PreviewTracker(tp_cfg.board, tp_wm)

    # Exact Slot 1 (Chum / 鲑鱼, 5 cells) from snap_20261122_222747:
    # Base: (2,3), (3,2)=SP, (3,3), (4,3), (4,4)
    # R1 (CW 90) at anchor (3, 15) -> (5,19)=SP, (6,18), (6,19), (6,20), (7,18)
    chum = HandCardInfo(valid=1, sp_cost=2, cell_count=5)
    for dr, dc, val in (
        (2, 3, CardCell.NORMAL),
        (3, 2, CardCell.SPECIAL),
        (3, 3, CardCell.NORMAL),
        (4, 3, CardCell.NORMAL),
        (4, 4, CardCell.NORMAL),
    ):
        chum.grid[dr, dc] = int(val)
    sq2x2 = HandCardInfo(valid=1, sp_cost=1, cell_count=4)
    sq2x2.grid[3:5, 3:5] = int(CardCell.NORMAL)
    hand = [sq2x2, chum, HandCardInfo(), HandCardInfo()]

    # Build a >65% EMPTY Turn 8 Thunder Point board (30 MY_NORMAL + 28 ENEMY_NORMAL + ~180 EMPTY)
    clean_cells = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    clean_cells[tp_wm] = int(BoardCell.WALL)
    my_coords = [(r, c) for r in range(13, 19) for c in range(8, 13) if not tp_wm[r, c]]
    en_coords = [(r, c) for r in range(6, 12) for c in range(14, 19) if not tp_wm[r, c]]
    for r, c in my_coords:
        clean_cells[r, c] = int(BoardCell.MY_NORMAL)
    for r, c in en_coords:
        clean_cells[r, c] = int(BoardCell.ENEMY_NORMAL)
    clean_cells[6, 18] = int(BoardCell.ENEMY_NORMAL)
    assert int(np.count_nonzero(clean_cells == int(BoardCell.EMPTY))) > int(np.count_nonzero(~tp_wm)) // 2

    undim_lab = np.full((27, 27, 3), [55.0, 148.0, 96.0], dtype=np.float32)
    undim_lab[~tp_wm] = [6.0, 134.0, 115.0]
    undim_lab[clean_cells == int(BoardCell.MY_NORMAL)] = [244.0, 99.0, 221.0]
    undim_lab[clean_cells == int(BoardCell.ENEMY_NORMAL)] = [116.0, 177.0, 45.0]
    clean_std = np.full((27, 27), 3.8, dtype=np.float32)

    dim_lab = undim_lab.copy()
    dim_lab[clean_cells == int(BoardCell.MY_NORMAL)] = [153.5, 106.0, 191.0]
    dim_lab[clean_cells == int(BoardCell.ENEMY_NORMAL)] = [63.0, 160.0, 73.0]

    # Current Special TURN_BOARD frame: dimmed normal tiles + 5-cell Chum preview at (3, 15) R1
    cur_lab = dim_lab.copy()
    cur_std = clean_std.copy()
    prv_cells = ((5, 19), (6, 18), (6, 19), (6, 20), (7, 18))
    for r, c in prv_cells:
        cur_lab[r, c] = [112.0, 130.0, 124.0]
        cur_std[r, c] = 125.0

    # 1. Adversarial EMPTY-tile jitter (+1.0L on dim_lab EMPTY tiles would fool np.median!)
    dim_lab_jitter = dim_lab.copy()
    empty_m = (clean_cells == int(BoardCell.EMPTY)) & (~tp_wm)
    dim_lab_jitter[empty_m, 0] += 1.0
    chosen_lab, _ = select_best_clean_reference(
        cur_lab, undim_lab, dim_lab_jitter, tp_wm, clean_cells, None,
        diff_threshold=tp_cfg.board.diff_threshold,
        clean_board_std=clean_std, clean_special_board_std=clean_std,
    )
    assert chosen_lab is dim_lab_jitter

    # Reverse check: when current frame is UN-dimmed, must pick undim_lab even if dim_lab exists
    cur_undim = undim_lab.copy()
    for r, c in prv_cells:
        cur_undim[r, c] = [112.0, 130.0, 124.0]
    chosen_norm, _ = select_best_clean_reference(
        cur_undim, undim_lab, dim_lab, tp_wm, clean_cells, None,
        diff_threshold=tp_cfg.board.diff_threshold,
        clean_board_std=clean_std, clean_special_board_std=clean_std,
    )
    assert chosen_norm is undim_lab

    # 2. Card cell-count anomaly guard: polluted 35-cell diff_map containing a coincidental
    #    5-cell island matching Chum's exact shape must NOT false-match via connected components!
    polluted = np.zeros((27, 27), dtype=np.uint8)
    polluted[14:20, 8:13] = 1  # 30-cell blob of dimmed tiles
    for r, c in prv_cells:
        polluted[r, c] = 1  # separate 5-cell island (total 35 > max_healthy_diff(5)=18)
    res_polluted = tr.track_from_diff_map(polluted, hand, target_slot=1, visible_mask=tr.track_mask)
    assert res_polluted.diff_anomalous is True
    assert res_polluted.expected_cells == 5
    assert res_polluted.preview_row == PREVIEW_NONE

    # 3a. Stage 2 (dim_adapted): missing clean_special_board_lab -> adapts MY/ENEMY_NORMAL cleanly!
    res_dim = tr.track(
        cur_lab, undim_lab, hand,
        clean_board_cells=clean_cells, target_slot=1,
        current_board_std=cur_std, clean_board_std=clean_std,
    )
    assert (res_dim.preview_row, res_dim.preview_col) == (3, 15)
    assert res_dim.matched_slot == 1 and res_dim.matched_rotation == 1
    assert res_dim.best_iou == pytest.approx(1.0)
    assert res_dim.recovery_mode == "dim_adapted"
    assert res_dim.matched_mask is not None and int(res_dim.matched_mask.sum()) == 5

    # 3b. Stage 3 (texture_shape): even with clean_board_cells=None (Stage 2 disabled) and total
    #     Lab mismatch across 60+ tiles, high-texture card-shape constraint recovers exact (3, 15)!
    res_tex = tr.track(
        cur_lab, undim_lab, hand,
        clean_board_cells=None, target_slot=1,
        current_board_std=cur_std, clean_board_std=clean_std,
    )
    assert (res_tex.preview_row, res_tex.preview_col) == (3, 15)
    assert res_tex.matched_slot == 1 and res_tex.matched_rotation == 1
    assert res_tex.best_iou == pytest.approx(1.0)
    assert res_tex.recovery_mode == "texture_shape"
    assert res_tex.matched_mask is not None and int(res_tex.matched_mask.sum()) == 5

    # 4. Stage 4 (full_recall): 2 touching stray cells on asymmetric 5-cell Chum (IoU=5/7=0.714<0.75)
    #    recovers uniquely when only 1 fit exists, while genuinely ambiguous multi-fit blobs
    #    (both R1+R3 dual-fit on Chum and 2x2 inside 2x3) are strictly rejected!
    stray_lab = dim_lab.copy()
    for r, c in prv_cells + ((5, 20), (8, 18)):
        stray_lab[r, c] = [120.0, 130.0, 124.0]
    res_fit = tr.track(stray_lab, dim_lab, hand, clean_board_cells=clean_cells, target_slot=1)
    assert (res_fit.preview_row, res_fit.preview_col) == (3, 15)
    assert res_fit.matched_slot == 1 and res_fit.matched_rotation == 1
    assert res_fit.recovery_mode == "full_recall"
    assert res_fit.matched_mask is not None and int(res_fit.matched_mask.sum()) == 5

    # Dual-fit ambiguity (both R1 and R3 of Chum fit cleanly inside these 7 cells) -> rejected!
    dual_lab = dim_lab.copy()
    for r, c in prv_cells + ((6, 17), (7, 17)):
        dual_lab[r, c] = [120.0, 130.0, 124.0]
    res_dual = tr.track(dual_lab, dim_lab, hand, clean_board_cells=clean_cells, target_slot=1)
    assert res_dual.preview_row == PREVIEW_NONE

    ambig_lab = dim_lab.copy()
    ambig_lab[10:12, 10:13] = [120.0, 130.0, 124.0]  # 2x3 blob -> two 2x2 placements fit!
    res_ambig = tr.track(ambig_lab, dim_lab, hand, clean_board_cells=clean_cells, target_slot=0)
    assert res_ambig.preview_row == PREVIEW_NONE

    # 5. End-to-end VisionExtractor: BoardDetector dimmed-transition guard + preserved special clean
    #    + TURN_BOARD Special banner (SP_ACT=1) + debug overlay constrained to exact 5 card cells!
    ext = VisionExtractor(tp_cfg)
    f_hand_norm = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_board(f_hand_norm, tp_cfg, clean_cells)
    _draw_synthetic_hand(f_hand_norm, tp_cfg, hand, cursor_slot=1, my_sp=2, special_active=False)
    for _ in range(3):
        ext.process_frame(f_hand_norm, phase_override=GamePhase.TURN_HAND)
    assert ext.board_detector.clean_board_lab is not None

    # Create a dimmed board frame (simulating Special Attack ~0.58x RGB dimming on normal tiles)
    f_hand_spec = f_hand_norm.copy()
    ox, oy = tp_cfg.board.origin_xy
    sx, sy = tp_cfg.board.cell_step_xy
    hx, hy = max(6, int(sx * 0.42)), max(6, int(sy * 0.42))
    dim_my_bgr = _lab_to_bgr_tuple([153.5, 106.0, 191.0])
    dim_en_bgr = _lab_to_bgr_tuple([63.0, 160.0, 73.0])
    for r, c in my_coords:
        cx_i, cy_i = int(round(ox + c * sx)), int(round(oy + r * sy))
        cv2.rectangle(f_hand_spec, (cx_i - hx, cy_i - hy), (cx_i + hx, cy_i + hy), dim_my_bgr, -1)
    for r, c in en_coords:
        cx_i, cy_i = int(round(ox + c * sx)), int(round(oy + r * sy))
        cv2.rectangle(f_hand_spec, (cx_i - hx, cy_i - hy), (cx_i + hx, cy_i + hy), dim_en_bgr, -1)
    _draw_synthetic_hand(f_hand_spec, tp_cfg, hand, cursor_slot=1, my_sp=2, special_active=True)

    # Even if a dimmed transition frame arrives with special_active=0 (before leaving TURN_HAND),
    # BoardDetector must NOT corrupt clean_board_lab and must stash clean_special_board_lab!
    f_hand_flicker = f_hand_spec.copy()
    _draw_synthetic_hand(f_hand_flicker, tp_cfg, hand, cursor_slot=1, my_sp=2, special_active=False)
    orig_clean_l = float(np.median(ext.board_detector.clean_board_lab[clean_cells == int(BoardCell.MY_NORMAL), 0]))
    ext.process_frame(f_hand_flicker, phase_override=GamePhase.TURN_HAND)
    after_clean_l = float(np.median(ext.board_detector.clean_board_lab[clean_cells == int(BoardCell.MY_NORMAL), 0]))
    assert abs(after_clean_l - orig_clean_l) < 1.0
    assert ext.board_detector.clean_special_board_lab is not None

    # Now enter Special TURN_BOARD with white ribbon above Slot 1, bottom-right Special banner,
    # and high-contrast striped preview on the 5 cells of Chum at (3, 15) R1!
    f_brd = f_hand_flicker.copy()
    for r, c in prv_cells:
        cx_i, cy_i = int(round(ox + c * sx)), int(round(oy + r * sy))
        for dy_i in range(-12, 13):
            for dx_i in range(-12, 13):
                col = (235, 235, 235) if ((dx_i + dy_i) // 3 % 2 == 0) else (20, 20, 20)
                f_brd[cy_i + dy_i, cx_i + dx_i] = col
    # White ribbon above Slot 1
    s1_cfg = tp_cfg.hand.slots[1]
    rcx = int(round(s1_cfg.grid_origin_xy[0] + 3.5 * s1_cfg.grid_step_xy[0]))
    rcy = int(round(s1_cfg.grid_origin_xy[1] - 2.3 * s1_cfg.grid_step_xy[1]))
    cv2.rectangle(f_brd, (rcx - 50, rcy - 12), (rcx + 50, rcy + 12), (210, 210, 210), -1)
    # Bottom-right Special Attack instruction banner (orange SP icon + white text)
    cv2.rectangle(f_brd, (1412, 974), (1440, 1002), (10, 140, 250), -1)
    cv2.rectangle(f_brd, (1450, 978), (1660, 998), (240, 240, 240), -1)

    res_tb = ext.process_frame(f_brd, phase_override=GamePhase.TURN_BOARD)
    assert res_tb.packet.special_active == 1
    assert (res_tb.packet.preview_row, res_tb.packet.preview_col) == (3, 15)
    assert res_tb.preview_result.matched_slot == 1
    assert res_tb.preview_result.matched_rotation == 1
    assert res_tb.preview_result.best_iou == pytest.approx(1.0)
    assert res_tb.preview_result.matched_mask is not None
    assert int(res_tb.preview_result.matched_mask.sum()) == 5
    vis = render_debug_overlay(f_brd, tp_cfg, res_tb.packet, res_tb.preview_result, fps=30.0)
    assert vis.shape == (1080, 1920, 3)


def test_preview_unlit_special_no_false_suppression_and_ambiguous_tie_guard() -> None:
    """Regression for snap_20261123_131655 & snap_20261123_131735 (1x5 Wiper near unlit MY_SPECIAL):
    1) Unlit MY_SPECIAL (has EMPTY 8-neighbor + unlit orange Lab L~197) emits NO flame into (r-1, c)
       -> EMPTY (16,16) above unlit (17,16) is NOT suppressed (131735 hits IoU=1.00, exact r=12..16).
    2) Dotted SP preview over unlit MY_SPECIAL (17,16) (Lab dist=12.7, delta_std=+48.1) IS detected
       by texture diff -> 131655 hits IoU=1.00, exact r=13..17 (never shifted 1 row up!).
    3) Even when a genuinely LIT burning special suppresses 1 of 5 cells (4/5 lit -> IoU=0.80 tie
       between r=12..16 and r=13..17), continuous evidence (Lab + delta_std) breaks the tie to the
       true footprint, and truly ambiguous ties with no decisive evidence strictly return PREVIEW_NONE
       instead of blindly guessing the top-most row via np.argmax!
    """
    cfg = MapConfig.load(
        Path(__file__).resolve().parent.parent
        / "platform"
        / "pc"
        / "configs"
        / "map_config_lakefront_property.json"
    )
    wm = cfg.wall_mask_array()
    tr = PreviewTracker(cfg.board, wm)

    # S1: Splatana Wiper (1x5 vertical bar: R0 grid r=1..5 c=3, R2 grid r=2..6 c=4)
    wiper = HandCardInfo(valid=1, sp_cost=2, cell_count=5)
    wiper.grid[1, 3] = int(CardCell.SPECIAL)
    for r in range(2, 6):
        wiper.grid[r, 3] = int(CardCell.NORMAL)
    hand = [HandCardInfo(), wiper, HandCardInfo(), HandCardInfo()]

    clean_cells = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    clean_cells[wm] = int(BoardCell.WALL)
    clean_cells[11, 16] = int(BoardCell.MY_SPECIAL)  # unlit MY_SPECIAL above slot
    clean_cells[17, 16] = int(BoardCell.MY_SPECIAL)  # unlit MY_SPECIAL at bottom (16,16 is EMPTY!)
    clean_cells[18, 16] = int(BoardCell.MY_NORMAL)

    clean_lab = np.full((27, 27, 3), [55.0, 148.0, 96.0], dtype=np.float32)
    clean_lab[~wm] = [7.0, 136.0, 113.0]
    clean_lab[11, 16] = [194.0, 144.0, 206.0]  # unlit MY_SPECIAL
    clean_lab[17, 16] = [197.0, 141.0, 206.0]  # unlit MY_SPECIAL
    clean_lab[18, 16] = [244.0, 98.0, 220.0]
    clean_std = np.full((27, 27), 2.1, dtype=np.float32)
    clean_std[11, 16] = 19.4
    clean_std[17, 16] = 22.0

    # Case 1 (131735): Legal placement at r=12..16, c=16 (R2 anchor = (10, 12))
    lab_1735 = clean_lab.copy()
    std_1735 = clean_std.copy()
    for r in range(12, 16):
        lab_1735[r, 16] = [128.0, 113.0, 176.0]
        std_1735[r, 16] = 150.0
    lab_1735[16, 16] = [33.0, 140.0, 125.0]  # orange-black SP dots on EMPTY above unlit (17,16)
    std_1735[16, 16] = 84.8

    res_1735 = tr.track(
        lab_1735, clean_lab, hand,
        clean_board_cells=clean_cells, target_slot=1, target_rotation=2,
        current_board_std=std_1735, clean_board_std=clean_std,
    )
    assert (res_1735.preview_row, res_1735.preview_col) == (10, 12)
    assert res_1735.best_iou == pytest.approx(1.0)
    assert res_1735.diff_count == 5

    # Symmetric R0 vs R2 on identical 5-cell footprint (target_rotation=None) still resolves cleanly
    res_1735_any = tr.track(
        lab_1735, clean_lab, hand,
        clean_board_cells=clean_cells, target_slot=1, target_rotation=None,
        current_board_std=std_1735, clean_board_std=clean_std,
    )
    assert res_1735_any.best_iou == pytest.approx(1.0)
    assert res_1735_any.matched_mask is not None
    assert sorted(tuple(int(v) for v in p) for p in np.argwhere(res_1735_any.matched_mask)) == [
        (r, 16) for r in range(12, 17)
    ]

    # Case 2 (131655): Invalid placement 1 row down at r=13..17, c=16 (R2 anchor = (11, 12))
    lab_1655 = clean_lab.copy()
    std_1655 = clean_std.copy()
    for r in range(13, 17):
        lab_1655[r, 16] = [108.0, 132.0, 121.0]
        std_1655[r, 16] = 146.0
    lab_1655[17, 16] = [200.0, 138.0, 194.0]  # same-color orange-white dots on unlit (17,16)
    std_1655[17, 16] = 70.1                   # delta_std = +48.1 -> caught cleanly!

    res_1655 = tr.track(
        lab_1655, clean_lab, hand,
        clean_board_cells=clean_cells, target_slot=1, target_rotation=2,
        current_board_std=std_1655, clean_board_std=clean_std,
    )
    assert (res_1655.preview_row, res_1655.preview_col) == (11, 12)
    assert res_1655.best_iou == pytest.approx(1.0)
    assert res_1655.diff_count == 5

    # Case 3: Truly LIT (8-surrounded burning) MY_SPECIAL at (17,16) suppresses (17,16) from diff_map
    # so only 4/5 cells r=13..16 light up (IoU=0.80 tie between r=12..16 and r=13..17):
    lit_cells = clean_cells.copy()
    for rr in range(16, 19):
        for cc in range(15, 18):
            if (rr, cc) != (17, 16) and not wm[rr, cc]:
                lit_cells[rr, cc] = int(BoardCell.MY_NORMAL)
    lit_clean_lab = clean_lab.copy()
    lit_clean_lab[17, 16] = [247.0, 105.0, 221.0]  # burning yellow-white flame core!
    lit_clean_std = clean_std.copy()
    lit_clean_std[17, 16] = 15.0

    # 3a: Decisive continuous evidence on (17,16) (Lab+std diff > 50 vs 0 on (12,16)) breaks the tie
    #     to the exact true position r=13..17 (R2 anchor = (11, 12)), NOT np.argmax's (10, 12)!
    lit_cur_lab = lit_clean_lab.copy()
    lit_cur_std = lit_clean_std.copy()
    for r in range(13, 17):
        lit_cur_lab[r, 16] = [108.0, 132.0, 121.0]
        lit_cur_std[r, 16] = 146.0
    lit_cur_lab[17, 16] = [205.0, 136.0, 198.0]  # Lab diff ~57 (< 78 flame thresh, so diff_map=0)
    lit_cur_std[17, 16] = 68.0                   # delta_std = +53 -> total evidence ~110 vs 0!

    res_tie_ev = tr.track(
        lit_cur_lab, lit_clean_lab, hand,
        clean_board_cells=lit_cells, target_slot=1, target_rotation=2,
        current_board_std=lit_cur_std, clean_board_std=lit_clean_std,
    )
    assert (res_tie_ev.preview_row, res_tie_ev.preview_col) == (11, 12)

    # 3b: Genuine ambiguity (only 4/5 cells r=13..16 lit, ZERO evidence on both (12,16) and (17,16))
    #     -> MUST strictly return PREVIEW_NONE instead of guessing 1 row too high!
    ambig_diff = np.zeros((27, 27), dtype=np.uint8)
    ambig_diff[13:17, 16] = 1
    res_ambig_bar = tr.track_from_diff_map(
        ambig_diff, hand, target_slot=1, target_rotation=2, visible_mask=tr.track_mask
    )
    assert res_ambig_bar.preview_row == PREVIEW_NONE
    assert res_ambig_bar.preview_col == PREVIEW_NONE


# ---------------------------------------------------------------------------
# 7. End-to-End VisionExtractor + Recorder + Overlay Integration Test
# ---------------------------------------------------------------------------

def test_end_to_end_vision_extractor_and_recording(tmp_path: Path) -> None:
    cfg = create_default_config("e2e_test")
    extractor = VisionExtractor(cfg)

    # Prepare 1 valid hand card (4-cell 2x2 square at grid[3:5, 3:5])
    cards = [HandCardInfo() for _ in range(4)]
    cards[0].valid = 1
    cards[0].sp_cost = 2
    cards[0].grid[3:5, 3:5] = int(CardCell.NORMAL)
    cards[0].cell_count = 4

    board_clean = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    board_clean[cfg.wall_mask_array()] = int(BoardCell.WALL)
    board_clean[20, 13] = int(BoardCell.MY_SPECIAL)

    frame_hand = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_board(frame_hand, cfg, board_clean)
    _draw_synthetic_hand(frame_hand, cfg, cards, cursor_slot=0, my_sp=4, special_active=False)

    # Run 2 frames of TURN_HAND to latch hand & clean_board
    extractor.process_frame(frame_hand, phase_override=GamePhase.TURN_HAND)
    res_hand = extractor.process_frame(frame_hand, phase_override=GamePhase.TURN_HAND)
    assert res_hand.packet.game_phase == GamePhase.TURN_HAND
    assert res_hand.packet.preview_row == PREVIEW_NONE
    assert res_hand.packet.hand[0].cell_count == 4

    # Now place preview of card 0 at anchor (r0=7, c0=9) -> cells at board[10:12, 12:14]
    board_preview = board_clean.copy()
    board_preview[10:12, 12:14] = int(BoardCell.MY_NORMAL)
    frame_board = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_board(frame_board, cfg, board_preview)
    _draw_synthetic_hand(frame_board, cfg, cards, cursor_slot=0, my_sp=4, special_active=False)

    res_board = extractor.process_frame(frame_board, phase_override=GamePhase.TURN_BOARD)
    assert res_board.packet.game_phase == GamePhase.TURN_BOARD
    assert res_board.packet.preview_row == 7
    assert res_board.packet.preview_col == 9
    assert res_board.preview_result.best_iou == pytest.approx(1.0)

    # Record packets to file and verify binary replay unpack
    rec_path = tmp_path / "session.bin"
    with FileRecorderSender(rec_path) as rec:
        rec.send_packet(res_hand.packet)
        rec.send_packet(res_board.packet)
        assert rec.frames_written == 2

    raw_bytes = rec_path.read_bytes()
    assert len(raw_bytes) == 2 * PACKET_SIZE
    p1 = TableturfStatePacket.unpack(raw_bytes[:PACKET_SIZE])
    p2 = TableturfStatePacket.unpack(raw_bytes[PACKET_SIZE:])
    assert p1.preview_row == PREVIEW_NONE
    assert (p2.preview_row, p2.preview_col) == (7, 9)

    # Debug overlay should render cleanly at 1080p
    vis = render_debug_overlay(frame_board, cfg, res_board.packet, res_board.preview_result, fps=30.0)
    assert vis.shape == (1080, 1920, 3)

    # NullSender sanity check
    NullSender().send_packet(res_board.packet)


def test_resolve_capture_source_modes(tmp_path: Path) -> None:
    devs = [
        CaptureDevice(index=0, name="Virtual Camera"),
        CaptureDevice(index=1, name="Display capture-UVC02"),
    ]

    # 1. Explicit numeric index
    assert resolve_capture_source("1", devices=devs) == 1

    # 2. Existing file path
    img_path = tmp_path / "sample.png"
    img_path.write_bytes(b"png")
    assert resolve_capture_source(str(img_path), devices=devs) == str(img_path)

    # 3. Name substring match (case-insensitive)
    assert resolve_capture_source("uvc02", devices=devs, print_fn=lambda _: None) == 1

    # 4. Interactive selection with invalid input then valid input
    answers = iter(["99", "1"])
    chosen = resolve_capture_source(
        "", devices=devs, input_fn=lambda _: next(answers), print_fn=lambda _: None
    )
    assert chosen == 1

    # 5. Interactive empty Enter -> defaults to first device
    assert resolve_capture_source(
        "", devices=devs, input_fn=lambda _: "", print_fn=lambda _: None
    ) == 0

    # 6. Unknown name raises ValueError
    with pytest.raises(ValueError, match="未找到名称包含"):
        resolve_capture_source("nonexistent_card", devices=devs, print_fn=lambda _: None)


def test_map_auto_detector_discovery_debounce_and_extractor_switch() -> None:
    configs_dir = Path(__file__).resolve().parent.parent / "platform" / "pc" / "configs"
    maps = discover_map_configs(configs_dir)
    names = {m.map_name for m in maps}
    assert "main_street" in names
    assert "thunder_point" in names
    assert "default" not in names

    ms_cfg = next(m for m in maps if m.map_name == "main_street")
    tp_cfg = next(m for m in maps if m.map_name == "thunder_point")
    bg_bgr = _lab_to_bgr_tuple(DEFAULT_BG_LAB)

    def _make_map_frame(cfg: MapConfig, my_sp_rc: tuple[int, int]) -> np.ndarray:
        frame = np.full((1080, 1920, 3), bg_bgr, dtype=np.uint8)
        cells = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
        wall = cfg.wall_mask_array()
        cells[wall] = int(BoardCell.WALL)
        cells[my_sp_rc[0], my_sp_rc[1]] = int(BoardCell.MY_SPECIAL)
        # Draw ONLY playable cells so static walls stay purple background
        ox, oy = cfg.board.origin_xy
        sx, sy = cfg.board.cell_step_xy
        pal = cfg.board.palette_lab
        keys = ("wall", "empty", "my_normal", "my_special", "enemy_normal", "enemy_special")
        bgr_map = {i: _lab_to_bgr_tuple(pal[k]) for i, k in enumerate(keys)}
        hx, hy = int(sx * 0.45), int(sy * 0.45)
        for r in range(BOARD_MAX_SIZE):
            cy = int(round(oy + r * sy))
            for c in range(BOARD_MAX_SIZE):
                if wall[r, c]:
                    continue
                cx = int(round(ox + c * sx))
                cv2.rectangle(frame, (cx - hx, cy - hy), (cx + hx, cy + hy), bgr_map[int(cells[r, c])], -1)
        return frame

    frame_ms = _make_map_frame(ms_cfg, (22, 13))
    frame_tp = _make_map_frame(tp_cfg, (20, 8))

    det = MapAutoDetector([ms_cfg, tp_cfg], confirm_frames=3)
    assert det.detect_once(frame_ms).map_name == "main_street"
    assert det.detect_once(frame_tp).map_name == "thunder_point"

    # Low-confidence / blank frame must not trigger a switch
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert det.detect_once(blank) is None
    assert det.update(blank, "main_street") is None

    # End-to-end VisionExtractor: start on main_street, feed 3 thunder_point TURN_HAND frames -> auto-switch!
    ext = VisionExtractor(ms_cfg, map_candidates=[ms_cfg, tp_cfg])
    r1 = ext.process_frame(frame_tp, phase_override=GamePhase.TURN_HAND)
    r2 = ext.process_frame(frame_tp, phase_override=GamePhase.TURN_HAND)
    assert not r1.map_switched and not r2.map_switched
    assert ext.config.map_name == "main_street"

    r3 = ext.process_frame(frame_tp, phase_override=GamePhase.TURN_HAND)
    assert r3.map_switched
    assert ext.config.map_name == "thunder_point"
    assert int(np.count_nonzero(r3.packet.board == int(BoardCell.EMPTY))) == 239

    # Subsequent frames stay locked on thunder_point and latch (20, 8) as MY_SPECIAL after debounce
    r4 = ext.process_frame(frame_tp, phase_override=GamePhase.TURN_HAND)
    r5 = ext.process_frame(frame_tp, phase_override=GamePhase.TURN_HAND)
    assert not r4.map_switched and not r5.map_switched
    assert int(r5.packet.board[20, 8]) == int(BoardCell.MY_SPECIAL)


def test_mulligan_aligns_map_to_expected_stage() -> None:
    """The MULLIGAN dialog hides the board, so the stage known from menus must be applied before the redraw decision."""
    from vision.stage_catalog import get_default_stage_catalog

    configs_dir = Path(__file__).resolve().parent.parent / "platform" / "pc" / "configs"
    ms_cfg = MapConfig.load(configs_dir / "map_config_main_street.json")
    tp_cfg = MapConfig.load(configs_dir / "map_config_thunder_point.json")

    cat = get_default_stage_catalog()
    assert cat.find_map_config("Zigzag", [ms_cfg, tp_cfg]) is tp_cfg
    assert cat.find_map_config("Rectangle", [ms_cfg, tp_cfg]) is ms_cfg
    assert cat.find_map_config("Square", [ms_cfg, tp_cfg]) is None
    assert cat.find_map_config("", [ms_cfg, tp_cfg]) is None

    ext = VisionExtractor(ms_cfg, map_candidates=[ms_cfg, tp_cfg])
    ext.set_expected_map(tp_cfg)
    blank = np.zeros((1080, 1920, 3), dtype=np.uint8)

    r_hand = ext.process_frame(blank, phase_override=GamePhase.TURN_HAND)
    assert not r_hand.map_switched and ext.config.map_name == "main_street"

    r1 = ext.process_frame(blank, phase_override=GamePhase.MULLIGAN)
    assert r1.map_switched and ext.config.map_name == "thunder_point"
    tp_playable = int(np.count_nonzero(~tp_cfg.wall_mask_array().astype(bool)))
    assert int(np.count_nonzero(r1.packet.board != int(BoardCell.WALL))) == tp_playable

    r2 = ext.process_frame(blank, phase_override=GamePhase.MULLIGAN)
    assert not r2.map_switched

    ext.set_expected_map(None)
    ext.switch_map(ms_cfg)
    r3 = ext.process_frame(blank, phase_override=GamePhase.MULLIGAN)
    assert not r3.map_switched and ext.config.map_name == "main_street"


def test_unseen_map_online_extraction_and_auto_export(tmp_path: Path) -> None:
    """Verify an unseen hollow-square map (18x18, 44px pitch, 4x4 inner hole) is auto-extracted & exported."""
    configs_dir = Path(__file__).resolve().parent.parent / "platform" / "pc" / "configs"
    ms_cfg = MapConfig.load(configs_dir / "map_config_main_street.json")
    bg_bgr = _lab_to_bgr_tuple(DEFAULT_BG_LAB)
    empty_bgr = _lab_to_bgr_tuple(ms_cfg.board.palette_lab["empty"])
    my_sp_bgr = _lab_to_bgr_tuple(ms_cfg.board.palette_lab["my_special"])
    en_sp_bgr = _lab_to_bgr_tuple(ms_cfg.board.palette_lab["enemy_special"])
    gridline_bgr = (80, 80, 80)

    # Synthesize a brand-new 18x18 hollow donut map at 44px cell step (4x4 purple hole in center)
    nrows, ncols = 18, 18
    step = 44
    bx, by = 780, 144  # spans x=[780..1572], y=[144..936]
    frame = np.full((1080, 1920, 3), bg_bgr, dtype=np.uint8)
    expected_play = np.ones((nrows, ncols), dtype=bool)
    expected_play[7:11, 7:11] = False  # 4x4 internal purple hole -> 324 - 16 = 308 playable cells

    for lr in range(nrows):
        y0, y1 = by + lr * step, by + (lr + 1) * step
        for lc in range(ncols):
            if not expected_play[lr, lc]:
                continue
            x0, x1 = bx + lc * step, bx + (lc + 1) * step
            cv2.rectangle(frame, (x0, y0), (x1, y1), gridline_bgr, -1)
            cv2.rectangle(frame, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), empty_bgr, -1)

    # Place starting SP tiles
    for (lr, lc), col in (((14, 3), my_sp_bgr), ((3, 14), en_sp_bgr)):
        x0, y0 = bx + lc * step, by + lr * step
        cv2.rectangle(frame, (x0 + 3, y0 + 3), (x0 + step - 3, y0 + step - 3), col, -1)

    # Direct extraction check
    extracted = extract_unseen_map_config(frame, ms_cfg)
    assert extracted is not None
    assert extracted.map_name.startswith("auto_18x18_308c_")
    assert int(np.count_nonzero(~extracted.wall_mask_array())) == 308
    assert abs(extracted.board.cell_step_xy[0] - step) < 0.8
    assert abs(extracted.board.cell_step_xy[1] - step) < 0.8

    # End-to-end VisionExtractor starting ONLY with main_street -> auto-extracts & exports to tmp_path!
    ext = VisionExtractor(
        ms_cfg,
        map_candidates=[ms_cfg],
        enable_unseen_map_extraction=True,
        auto_export_maps_dir=tmp_path,
    )
    switched_at = None
    for idx in range(1, 6):
        res = ext.process_frame(frame, phase_override=GamePhase.TURN_HAND)
        if res.map_switched:
            switched_at = idx
            break
    assert switched_at == 4
    assert ext.config.map_name == extracted.map_name
    exported = list(tmp_path.glob("map_config_auto_18x18_308c_*.json"))
    assert len(exported) == 1

    # Reload from tmp_path on a new session -> recognized immediately via fast Stage-1 match, no duplicate export!
    reloaded_maps = discover_map_configs(tmp_path, primary_config=ms_cfg)
    assert any(m.map_name == extracted.map_name for m in reloaded_maps)
    det2 = MapAutoDetector(
        reloaded_maps,
        enable_unseen_extraction=True,
        auto_export_dir=tmp_path,
    )
    hit = det2.detect_once(frame)
    assert hit is not None and hit.map_name == extracted.map_name
    assert det2.last_exported_path is None
    assert len(list(tmp_path.glob("map_config_auto_*.json"))) == 1


def test_match_auto_recorder_save_hotkey_and_next_match_cache_clear(tmp_path: Path) -> None:
    """Verify per-match structured data cache (no video), hotkey save, and auto-clear on next match."""
    import json
    from vision.match_recorder import MatchAutoRecorder, RecorderState

    save_root = tmp_path / "matches"
    cache_dir = tmp_path / ".match_cache"
    raw_img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
    ov_img = np.full((1080, 1920, 3), 90, dtype=np.uint8)

    def _pkt(seq: int, phase: GamePhase, turn: int) -> TableturfStatePacket:
        return TableturfStatePacket(seq_num=seq, game_phase=phase, turn_left=turn, my_sp=2)

    rec = MatchAutoRecorder(
        save_root=save_root,
        cache_dir=cache_dir,
        post_result_sec=1.0,
    )
    try:
        # 1. STANDBY on IDLE before first match
        rec.on_frame(_pkt(1, GamePhase.IDLE_OR_LOADING, 0), "main_street", now=1.0)
        assert rec.state == RecorderState.STANDBY
        assert rec.save_current_match() is None

        # 2. Match 1 starts at MULLIGAN -> Mulligan redraw IDLE -> TURN_HAND 12 must stay in SAME match!
        rec.on_frame(_pkt(2, GamePhase.MULLIGAN, 12), "main_street", raw_img, ov_img, now=2.0)
        assert rec.state == RecorderState.RECORDING
        rec.on_frame(_pkt(3, GamePhase.IDLE_OR_LOADING, 0), "main_street", raw_img, ov_img, now=2.2)
        rec.on_frame(_pkt(4, GamePhase.TURN_HAND, 12), "main_street", raw_img, ov_img, hand_settled=True, now=2.4)
        rec.on_frame(_pkt(5, GamePhase.TURN_HAND, 11), "main_street", raw_img, ov_img, hand_settled=True, now=2.6)
        assert rec.matches_cleared == 0
        assert rec.packets_recorded == 4

        # Match 1 finishes without pressing 's' -> enters POST_MATCH holding cache
        rec.on_frame(_pkt(6, GamePhase.RESULT_SKIP, 0), "main_street", raw_img, ov_img, now=3.0)
        rec.on_frame(_pkt(7, GamePhase.IDLE_OR_LOADING, 0), "main_street", raw_img, ov_img, now=3.5)
        assert rec.state == RecorderState.POST_MATCH
        assert not save_root.exists()

        # 3. Match 2 starts (MULLIGAN) -> Match 1 was NOT saved, so previous cache MUST auto-clear!
        notice = rec.on_frame(_pkt(8, GamePhase.MULLIGAN, 12), "thunder_point", raw_img, ov_img, now=5.0)
        assert notice is not None and "auto-cleared" in notice
        assert rec.matches_cleared == 1
        assert rec.state == RecorderState.RECORDING
        assert rec.packets_recorded == 1
        assert not save_root.exists()

        # Play Match 2 turns + trigger an FSM anomaly log -> keyframes + packets + events captured (no mp4)
        rec.on_frame(
            _pkt(9, GamePhase.TURN_HAND, 12), "thunder_point", raw_img, ov_img,
            hand_settled=True, ai_summary="AI#PLACE S0 R0 NM (10,10)", now=5.2,
        )
        rec.on_frame(
            _pkt(10, GamePhase.TURN_BOARD, 12), "thunder_point", raw_img, ov_img,
            fsm_log="FSM: PREVIEW_NONE timeout -> B cancel to hand", now=5.4,
        )
        rec.on_frame(
            _pkt(11, GamePhase.TURN_HAND, 11), "thunder_point", raw_img, ov_img,
            hand_settled=True, now=5.6,
        )

        # User presses 's' mid-match -> saves packets.bin + events.log + meta.json + keyframes (no mp4!)
        saved_dir = rec.save_current_match()
        assert saved_dir is not None and saved_dir.is_dir()
        assert not list(saved_dir.glob("*.mp4"))
        assert (saved_dir / "packets.bin").is_file()
        assert (saved_dir / "events.log").is_file()
        assert (saved_dir / "meta.json").is_file()
        kfs = list((saved_dir / "keyframes").glob("*.png"))
        assert len(kfs) >= 4  # turn_12 raw+overlay, turn_11 raw+overlay, anom_01 raw+overlay

        # Verify packets.bin unpacks cleanly for offline replay
        raw_pkts = (saved_dir / "packets.bin").read_bytes()
        assert len(raw_pkts) == 4 * PACKET_SIZE
        first_pkt = TableturfStatePacket.unpack(raw_pkts[:PACKET_SIZE])
        assert first_pkt.seq_num == 8

        # HUD overlay renders the SAVED badge cleanly
        cfg = create_default_config("hud_rec")
        vis_hud = render_debug_overlay(raw_img, cfg, first_pkt, rec_status=rec.get_hud_status(now=6.0))
        assert vis_hud.shape == (1080, 1920, 3)

        # Play 1 more turn after saving, then start Match 3 via 3-frame TURN_HAND 12 -> tail synced!
        rec.on_frame(_pkt(12, GamePhase.TURN_HAND, 10), "thunder_point", raw_img, ov_img, now=6.0)
        for k in range(3):
            rec.on_frame(_pkt(13 + k, GamePhase.TURN_HAND, 12), "main_street", raw_img, ov_img, now=7.0 + 0.1 * k)
        assert rec.matches_saved == 1
        assert rec.matches_cleared == 1  # Match 2 was saved, NOT cleared!
        synced_pkts = (saved_dir / "packets.bin").read_bytes()
        assert len(synced_pkts) == 5 * PACKET_SIZE  # exact 5 packets of Match 2, zero Match 3 bleed!
        meta = json.loads((saved_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["map_name"] == "thunder_point"
    finally:
        rec.close()

    # On close, temporary cache_dir is completely wiped while saved_dir remains intact!
    assert not cache_dir.exists()
    assert len(list(save_root.glob("match_*_thunder_point"))) == 1


def test_match_auto_recorder_auto_save_losses_and_cli_flag(tmp_path: Path) -> None:
    """Verify --save-losses auto-saves LOSE and DRAW matches in full mode (never WIN),
    deduplicates repeated RESULT_SCORE frames, works after POST_MATCH, and records metadata."""
    import json
    from vision.match_recorder import MatchAutoRecorder, RecorderState

    save_root = tmp_path / "matches"
    cache_dir = tmp_path / ".match_cache"
    raw_img = np.full((1080, 1920, 3), 45, dtype=np.uint8)
    ov_img = np.full((1080, 1920, 3), 85, dtype=np.uint8)

    def _pkt(seq: int, phase: GamePhase, turn: int) -> TableturfStatePacket:
        return TableturfStatePacket(seq_num=seq, game_phase=phase, turn_left=turn, my_sp=3)

    rec = MatchAutoRecorder(
        save_root=save_root,
        cache_dir=cache_dir,
        post_result_sec=0.5,
        auto_save_losses=True,
    )
    try:
        # Context observed on NPC_LEVEL_SELECT before Match 1
        rec.set_match_context(npc_name="独当一面水母", npc_level=3)

        # Match 1: WIN -> must NOT auto-save when auto_save_wins=False
        rec.on_frame(_pkt(1, GamePhase.MULLIGAN, 12), "thunder_point", raw_img, ov_img, now=1.0)
        rec.on_frame(_pkt(2, GamePhase.TURN_HAND, 12), "thunder_point", raw_img, ov_img, hand_settled=True, now=1.2)
        rec.on_frame(_pkt(3, GamePhase.RESULT_SKIP, 0), "thunder_point", raw_img, ov_img, now=1.4)
        assert rec.on_match_result("WIN", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img) is None
        assert rec.saved_dir is None
        assert rec.losses_auto_saved == 0
        assert not save_root.exists()

        # Match 2: LOSE -> auto-saved ONCE even across repeated RESULT_SCORE frames!
        rec.on_frame(_pkt(4, GamePhase.MULLIGAN, 12), "thunder_point", raw_img, ov_img, now=3.0)
        assert rec.matches_cleared == 1  # Match 1 WIN cache auto-cleared
        rec.on_frame(_pkt(5, GamePhase.TURN_HAND, 12), "thunder_point", raw_img, ov_img, hand_settled=True, now=3.2)
        rec.on_frame(_pkt(6, GamePhase.TURN_HAND, 1), "thunder_point", raw_img, ov_img, hand_settled=True, now=3.4)
        rec.on_frame(_pkt(7, GamePhase.RESULT_SKIP, 0), "thunder_point", raw_img, ov_img, now=3.6)

        # Not ready yet -> ignored
        assert rec.on_match_result("LOSE", result_ready=False, raw_frame=raw_img) is None
        assert rec.saved_dir is None

        # Ready -> auto-saves immediately in full mode!
        notice = rec.on_match_result("LOSE", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img)
        assert notice is not None and "Auto-saved LOSS match" in notice
        loss_dir_1 = rec.saved_dir
        assert loss_dir_1 is not None and loss_dir_1.name.endswith("_thunder_point_LOSE")
        assert rec.losses_auto_saved == 1
        assert rec.matches_saved == 1

        # Repeated RESULT_SCORE frames must NOT create duplicate saves
        assert rec.on_match_result("LOSE", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img) is None
        assert rec.losses_auto_saved == 1

        # Verify saved artifacts & enriched meta.json
        assert (loss_dir_1 / "packets.bin").is_file()
        assert (loss_dir_1 / "events.log").is_file()
        assert (loss_dir_1 / "keyframes" / "result_lose_raw.png").is_file()
        assert (loss_dir_1 / "keyframes" / "result_lose_overlay.png").is_file()
        meta1 = json.loads((loss_dir_1 / "meta.json").read_text(encoding="utf-8"))
        assert meta1["outcome"] == "LOSE"
        assert meta1["save_reason"] == "auto_loss"
        assert meta1["archive_mode"] == "full"
        assert meta1["has_keyframes"] is True
        assert meta1["npc_name"] == "独当一面水母"
        assert meta1["npc_level"] == 3
        assert meta1["map_name"] == "thunder_point"
        ev_txt = (loss_dir_1 / "events.log").read_text(encoding="utf-8")
        assert "MATCH_RESULT outcome=LOSE" in ev_txt
        assert "AUTO_SAVED_LOSS" in ev_txt

        # Verify HUD status renders LOSS SAVED pill cleanly
        hud = rec.get_hud_status(now=4.0)
        assert hud["auto_save_losses"] is True and hud["save_reason"] == "auto_loss"
        cfg = create_default_config("hud_loss")
        vis_hud = render_debug_overlay(raw_img, cfg, _pkt(7, GamePhase.RESULT_SKIP, 0), rec_status=hud)
        assert vis_hud.shape == (1080, 1920, 3)

        # Match 3: DRAW -> shares full recording scheme with LOSE!
        rec.set_match_context(npc_name="豆豆武器子", npc_level=1)
        rec.on_frame(_pkt(8, GamePhase.MULLIGAN, 12), "main_street", raw_img, ov_img, now=6.0)
        rec.on_frame(_pkt(9, GamePhase.TURN_HAND, 12), "main_street", raw_img, ov_img, hand_settled=True, now=6.2)
        rec.on_frame(_pkt(10, GamePhase.RESULT_SKIP, 0), "main_street", raw_img, ov_img, now=6.4)
        notice3 = rec.on_match_result("DRAW", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img)
        assert notice3 is not None and "Auto-saved DRAW match" in notice3
        draw_dir = rec.saved_dir
        assert draw_dir is not None and draw_dir.name.endswith("_main_street_DRAW")
        assert rec.draws_auto_saved == 1
        assert (draw_dir / "packets.bin").is_file()
        assert (draw_dir / "events.log").is_file()
        assert (draw_dir / "keyframes" / "result_draw_raw.png").is_file()
        assert (draw_dir / "keyframes" / "result_draw_overlay.png").is_file()
        meta_draw = json.loads((draw_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta_draw["outcome"] == "DRAW"
        assert meta_draw["save_reason"] == "auto_draw"
        assert meta_draw["archive_mode"] == "full"
        assert meta_draw["has_keyframes"] is True
        assert meta_draw["npc_name"] == "豆豆武器子"
        assert meta_draw["npc_level"] == 1

        # Match 4: LOSE arriving AFTER MatchAutoRecorder already transitioned into POST_MATCH!
        rec.on_frame(_pkt(11, GamePhase.MULLIGAN, 12), "main_street", raw_img, ov_img, now=8.0)
        rec.on_frame(_pkt(12, GamePhase.TURN_HAND, 12), "main_street", raw_img, ov_img, hand_settled=True, now=8.2)
        rec.on_frame(_pkt(13, GamePhase.RESULT_SKIP, 0), "main_street", raw_img, ov_img, now=8.4)
        rec.on_frame(_pkt(14, GamePhase.RESULT_SKIP, 0), "main_street", raw_img, ov_img, now=9.2)
        assert rec.state == RecorderState.POST_MATCH
        notice4 = rec.on_match_result("LOSE", result_ready=True, raw_frame=raw_img)
        assert notice4 is not None and "Auto-saved LOSS match" in notice4
        assert rec.losses_auto_saved == 2
        loss_dir_2 = rec.saved_dir
        assert loss_dir_2 is not None and (loss_dir_2 / "keyframes" / "result_lose_raw.png").is_file()
        meta2 = json.loads((loss_dir_2 / "meta.json").read_text(encoding="utf-8"))
        assert meta2["outcome"] == "LOSE" and meta2["npc_name"] == "豆豆武器子" and meta2["npc_level"] == 1
    finally:
        rec.close()

    # After close: cache wiped, 2 LOSE + 1 DRAW matches preserved on disk!
    assert not cache_dir.exists()
    saved_dirs = sorted(p.name for p in save_root.glob("match_*"))
    assert len(saved_dirs) == 3
    assert sum(1 for name in saved_dirs if name.endswith("_LOSE")) == 2
    assert sum(1 for name in saved_dirs if name.endswith("_DRAW")) == 1


def test_match_auto_recorder_lightweight_wins_and_draw_full_policy(tmp_path: Path) -> None:
    """Verify lightweight WIN auto-save (no keyframes PNGs), DRAW=LOSE full policy,
    rollover/close isolation, manual upgrade/preservation, and CLI flags."""
    import json
    from vision.match_recorder import MatchAutoRecorder, RecorderState
    from vision_extractor import build_arg_parser, resolve_recorder_flags

    raw_img = np.full((1080, 1920, 3), 45, dtype=np.uint8)
    ov_img = np.full((1080, 1920, 3), 85, dtype=np.uint8)

    def _pkt(seq: int, phase: GamePhase, turn: int) -> TableturfStatePacket:
        return TableturfStatePacket(seq_num=seq, game_phase=phase, turn_left=turn, my_sp=4)

    # Case A: auto_save_losses=True + auto_save_wins=True (--save-all)
    save_root_a = tmp_path / "matches_all"
    cache_a = tmp_path / ".cache_all"
    rec = MatchAutoRecorder(
        save_root=save_root_a,
        cache_dir=cache_a,
        post_result_sec=0.5,
        auto_save_losses=True,
        auto_save_wins=True,
    )
    try:
        cfg = create_default_config("hud_all")
        rec.set_match_context(npc_name="新手水母", npc_level=3)

        # Match 1: WIN -> lightweight (packets.bin + events.log + meta.json only, NO keyframes/ PNGs)
        rec.on_frame(_pkt(1, GamePhase.MULLIGAN, 12), "Cross", raw_img, ov_img, now=1.0)
        rec.on_frame(
            _pkt(2, GamePhase.TURN_HAND, 12), "Cross", raw_img, ov_img, hand_settled=True, now=1.2
        )
        rec.on_frame(
            _pkt(3, GamePhase.TURN_BOARD, 12),
            "Cross",
            raw_img,
            ov_img,
            fsm_log="FSM: PREVIEW_NONE timeout -> B cancel",
            now=1.4,
        )
        rec.on_frame(_pkt(4, GamePhase.RESULT_SKIP, 0), "Cross", raw_img, ov_img, now=1.6)

        n_win = rec.on_match_result(
            "WIN",
            result_ready=True,
            raw_frame=raw_img,
            overlay_frame=ov_img,
            deck_slot=6,
            deck_name="Cross",
            extra="enemy_mode=1 enemy_crossed=7",
        )
        assert n_win is not None and "Auto-saved WIN match (lightweight)" in n_win
        win_dir_1 = rec.saved_dir
        assert win_dir_1 is not None and win_dir_1.name.endswith("_Cross_WIN")
        assert rec.wins_auto_saved == 1
        assert (win_dir_1 / "packets.bin").is_file()
        assert (win_dir_1 / "events.log").is_file()
        assert (win_dir_1 / "meta.json").is_file()
        assert not (win_dir_1 / "keyframes").exists()
        assert list(win_dir_1.rglob("*.png")) == []

        raw_pkts = (win_dir_1 / "packets.bin").read_bytes()
        assert len(raw_pkts) == 4 * PACKET_SIZE
        assert TableturfStatePacket.unpack(raw_pkts[:PACKET_SIZE]).seq_num == 1

        meta_w1 = json.loads((win_dir_1 / "meta.json").read_text(encoding="utf-8"))
        assert meta_w1["outcome"] == "WIN"
        assert meta_w1["save_reason"] == "auto_win"
        assert meta_w1["archive_mode"] == "lightweight"
        assert meta_w1["has_keyframes"] is False
        assert meta_w1["keyframes_recorded"] == 0
        assert meta_w1["deck_slot"] == 6
        assert meta_w1["deck_name"] == "Cross"
        ev_w1 = (win_dir_1 / "events.log").read_text(encoding="utf-8")
        assert "AUTO_SAVED_WIN_LITE" in ev_w1
        assert "MATCH_RESULT outcome=WIN" in ev_w1 and "enemy_mode=1 enemy_crossed=7" in ev_w1

        # Repeated RESULT_SCORE frames deduplicate cleanly
        assert rec.on_match_result("WIN", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img) is None
        assert rec.wins_auto_saved == 1

        # Render HUD for lightweight WIN + [auto-all]
        hud_w1 = rec.get_hud_status(now=1.8)
        assert hud_w1["archive_mode"] == "lightweight"
        assert hud_w1["auto_save_wins"] is True
        vis_w1 = render_debug_overlay(raw_img, cfg, _pkt(4, GamePhase.RESULT_SKIP, 0), rec_status=hud_w1)
        assert vis_w1.shape == (1080, 1920, 3)

        # POST_MATCH sync + rollover must NEVER leak keyframes into win_dir_1!
        rec.on_frame(_pkt(5, GamePhase.RESULT_SKIP, 0), "Cross", raw_img, ov_img, now=2.5)
        assert rec.state == RecorderState.POST_MATCH
        assert not (win_dir_1 / "keyframes").exists()
        assert list(win_dir_1.rglob("*.png")) == []

        # Match 2: WIN arriving AFTER POST_MATCH -> also lightweight with zero keyframes!
        rec.on_frame(_pkt(6, GamePhase.MULLIGAN, 12), "Square", raw_img, ov_img, now=4.0)
        assert not (win_dir_1 / "keyframes").exists()  # rollover sync stayed lightweight
        assert list(win_dir_1.rglob("*.png")) == []
        rec.on_frame(
            _pkt(7, GamePhase.TURN_HAND, 12), "Square", raw_img, ov_img, hand_settled=True, now=4.2
        )
        rec.on_frame(_pkt(8, GamePhase.RESULT_SKIP, 0), "Square", raw_img, ov_img, now=4.4)
        rec.on_frame(_pkt(9, GamePhase.RESULT_SKIP, 0), "Square", raw_img, ov_img, now=5.1)
        assert rec.state == RecorderState.POST_MATCH
        n_win2 = rec.on_match_result("WIN", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img)
        assert n_win2 is not None and "lightweight" in n_win2
        win_dir_2 = rec.saved_dir
        assert win_dir_2 is not None and not (win_dir_2 / "keyframes").exists()
        assert list(win_dir_2.rglob("*.png")) == []
        assert rec.wins_auto_saved == 2

        # Match 3: DRAW -> full archive with turn PNGs + result_draw_*.png
        rec.on_frame(_pkt(10, GamePhase.MULLIGAN, 12), "WDiamond", raw_img, ov_img, now=7.0)
        rec.on_frame(
            _pkt(11, GamePhase.TURN_HAND, 12), "WDiamond", raw_img, ov_img, hand_settled=True, now=7.2
        )
        rec.on_frame(_pkt(12, GamePhase.RESULT_SKIP, 0), "WDiamond", raw_img, ov_img, now=7.4)
        n_draw = rec.on_match_result("DRAW", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img)
        assert n_draw is not None and "Auto-saved DRAW match" in n_draw
        draw_dir = rec.saved_dir
        assert draw_dir is not None and draw_dir.name.endswith("_WDiamond_DRAW")
        assert rec.draws_auto_saved == 1
        assert (draw_dir / "keyframes" / "result_draw_raw.png").is_file()
        assert (draw_dir / "keyframes" / "result_draw_overlay.png").is_file()
        assert len(list((draw_dir / "keyframes").glob("turn_12_*.png"))) == 2
        meta_draw = json.loads((draw_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta_draw["archive_mode"] == "full"
        assert meta_draw["has_keyframes"] is True
        assert meta_draw["save_reason"] == "auto_draw"
        hud_draw = rec.get_hud_status(now=7.6)
        assert render_debug_overlay(raw_img, cfg, _pkt(12, GamePhase.RESULT_SKIP, 0), rec_status=hud_draw).shape == (1080, 1920, 3)

        # Match 4: Manual save mid-match -> WIN must NOT downgrade from full -> lightweight
        rec.on_frame(_pkt(13, GamePhase.MULLIGAN, 12), "IShape", raw_img, ov_img, now=9.0)
        rec.on_frame(
            _pkt(14, GamePhase.TURN_HAND, 12), "IShape", raw_img, ov_img, hand_settled=True, now=9.2
        )
        man_dir = rec.save_current_match()
        assert man_dir is not None
        assert rec.archive_mode == "full" and rec.save_reason == "manual"
        rec.on_frame(_pkt(15, GamePhase.RESULT_SKIP, 0), "IShape", raw_img, ov_img, now=9.4)
        wins_before = rec.wins_auto_saved
        n_man = rec.on_match_result("WIN", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img)
        assert n_man is not None and "(full)" in n_man
        assert rec.on_match_result("WIN", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img) is None
        assert rec.wins_auto_saved == wins_before
        assert rec.archive_mode == "full"
        assert rec.save_reason == "manual"
        assert (man_dir / "keyframes" / "result_win_raw.png").is_file()
        meta_man = json.loads((man_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta_man["archive_mode"] == "full"
        assert meta_man["has_keyframes"] is True
        assert meta_man["save_reason"] == "manual"

        # Match 5: Lightweight WIN auto-save -> manual 's' after result upgrades to full
        rec.on_frame(_pkt(16, GamePhase.MULLIGAN, 12), "Rectangle", raw_img, ov_img, now=11.0)
        rec.on_frame(
            _pkt(17, GamePhase.TURN_HAND, 12), "Rectangle", raw_img, ov_img, hand_settled=True, now=11.2
        )
        rec.on_frame(_pkt(18, GamePhase.RESULT_SKIP, 0), "Rectangle", raw_img, ov_img, now=11.4)
        n_win5 = rec.on_match_result("WIN", result_ready=True, raw_frame=raw_img, overlay_frame=ov_img)
        assert n_win5 is not None
        win_dir_5 = rec.saved_dir
        assert win_dir_5 is not None and not (win_dir_5 / "keyframes").exists()
        upgraded = rec.save_current_match()
        assert upgraded == win_dir_5
        assert rec.archive_mode == "full"
        assert len(list((win_dir_5 / "keyframes").glob("turn_12_*.png"))) == 2
        meta_up = json.loads((win_dir_5 / "meta.json").read_text(encoding="utf-8"))
        assert meta_up["archive_mode"] == "full" and meta_up["has_keyframes"] is True
    finally:
        rec.close()

    # After close(), win_dir_1 and win_dir_2 STILL have zero keyframes/ PNGs
    assert not cache_a.exists()
    assert not (win_dir_1 / "keyframes").exists()
    assert list(win_dir_1.rglob("*.png")) == []
    assert not (win_dir_2 / "keyframes").exists()
    assert list(win_dir_2.rglob("*.png")) == []

    # Case B: auto_save_losses=False + auto_save_wins=True -> only WIN saved, LOSE and DRAW ignored
    save_root_b = tmp_path / "matches_wins_only"
    rec_b = MatchAutoRecorder(
        save_root=save_root_b,
        cache_dir=tmp_path / ".cache_wins_only",
        post_result_sec=0.5,
        auto_save_losses=False,
        auto_save_wins=True,
    )
    try:
        rec_b.on_frame(_pkt(1, GamePhase.MULLIGAN, 12), "Cross", raw_img, now=1.0)
        rec_b.on_frame(_pkt(2, GamePhase.RESULT_SKIP, 0), "Cross", raw_img, now=1.2)
        assert rec_b.on_match_result("LOSE", result_ready=True, raw_frame=raw_img) is None
        assert rec_b.saved_dir is None

        rec_b.on_frame(_pkt(3, GamePhase.MULLIGAN, 12), "Cross", raw_img, now=2.0)
        rec_b.on_frame(_pkt(4, GamePhase.RESULT_SKIP, 0), "Cross", raw_img, now=2.2)
        assert rec_b.on_match_result("DRAW", result_ready=True, raw_frame=raw_img) is None
        assert rec_b.saved_dir is None

        rec_b.on_frame(_pkt(5, GamePhase.MULLIGAN, 12), "Cross", raw_img, now=3.0)
        rec_b.on_frame(_pkt(6, GamePhase.RESULT_SKIP, 0), "Cross", raw_img, now=3.2)
        assert rec_b.on_match_result("WIN", result_ready=True, raw_frame=raw_img) is not None
        assert rec_b.saved_dir is not None and not (rec_b.saved_dir / "keyframes").exists()
    finally:
        rec_b.close()

    saved_b = list(save_root_b.glob("match_*"))
    assert len(saved_b) == 1 and saved_b[0].name.endswith("_WIN")

    # Case C: CLI parser flag resolution
    parser = build_arg_parser()
    assert resolve_recorder_flags(parser.parse_args([])) == (False, False)
    assert resolve_recorder_flags(parser.parse_args(["--save-losses"])) == (True, False)
    assert resolve_recorder_flags(parser.parse_args(["--save-wins"])) == (False, True)
    assert resolve_recorder_flags(parser.parse_args(["--save-all"])) == (True, True)


def test_match_deck_tracker_enemy_sp_and_session_deck_learning() -> None:
    from protocol import DECK_UNKNOWN, HandCardInfo
    from vision.deck_tracker import MatchDeckTracker

    def _mk_card(n_cells: int, sp_cost: int, tag: int = 0) -> HandCardInfo:
        g = np.zeros((8, 8), dtype=np.uint8)
        # Fill distinct shapes based on (n_cells, tag)
        placed = 0
        for r in range(8):
            for c in range(8):
                if (r * 8 + c) >= tag and placed < n_cells:
                    g[r, c] = int(CardCell.SPECIAL if placed == 0 else CardCell.NORMAL)
                    placed += 1
        return HandCardInfo(valid=1, sp_cost=sp_cost, cell_count=n_cells, grid=g)

    # Build a unique 15-card deck (includes 1-cell, 2-cell, and 3 big >=10-cell cards)
    deck15 = [
        _mk_card(1, 1, 0),
        _mk_card(2, 1, 0),
        _mk_card(10, 4, 0),
        _mk_card(12, 5, 0),
        _mk_card(13, 5, 0),
    ] + [_mk_card(3 + (i % 7), 1 + (i % 3), i * 2) for i in range(10)]
    assert len(deck15) == 15

    tracker = MatchDeckTracker()
    board = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.EMPTY), dtype=np.uint8)

    # 1. Mulligan initializes enemy_sp=0 and ignores redrawn cards
    s_m = tracker.update(board=board, hand=deck15[:4], phase=GamePhase.MULLIGAN, turn_left=12)
    assert s_m.enemy_sp == 0
    assert s_m.has_1cell_card == DECK_UNKNOWN
    assert tracker.seen_cards_count == 0

    # 2. Match 1 Turn 12..1: draw all 15 unique cards & track enemy SP (+activation, +pass, -attack)
    hand = list(deck15[:4])
    next_idx = 4
    s12 = tracker.update(board=board, hand=hand, phase=GamePhase.TURN_HAND, turn_left=12)
    assert s12.enemy_sp == 0
    assert tracker.seen_cards_count == 4

    # Turn 11: enemy places normal tiles + activates 1 ENEMY_SPECIAL (surrounded by 8 non-empty)
    board[5, 5] = int(BoardCell.ENEMY_SPECIAL)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                board[5 + dr, 5 + dc] = int(BoardCell.ENEMY_NORMAL)
    hand[0] = deck15[next_idx]; next_idx += 1
    s11 = tracker.update(board=board, hand=hand, phase=GamePhase.TURN_HAND, turn_left=11)
    assert s11.enemy_sp == 1

    # Turn 10: enemy Pass (0 new enemy cells, 0 clash walls) -> enemy_sp becomes 2
    hand[0] = deck15[next_idx]; next_idx += 1
    s10 = tracker.update(board=board, hand=hand, phase=GamePhase.TURN_HAND, turn_left=10)
    assert s10.enemy_sp == 2

    # Turn 9: enemy plays normal elsewhere while MY_NORMAL is at (12,12) (enemy_sp stays 2)
    board[20, 20] = int(BoardCell.ENEMY_NORMAL)
    board[12, 12] = int(BoardCell.MY_NORMAL)
    hand[0] = deck15[next_idx]; next_idx += 1
    s9 = tracker.update(board=board, hand=hand, phase=GamePhase.TURN_HAND, turn_left=9)
    assert s9.enemy_sp == 2
    # Next turn (Turn 8): enemy overwrites (12,12) with 4 new cells (~2 SP)
    board[12, 12] = int(BoardCell.ENEMY_NORMAL)
    board[12, 13:16] = int(BoardCell.ENEMY_NORMAL)
    hand[0] = deck15[next_idx]; next_idx += 1
    s8 = tracker.update(board=board, hand=hand, phase=GamePhase.TURN_HAND, turn_left=8)
    assert s8.enemy_sp == 0

    # Finish drawing remaining cards through Turn 2 -> learns full 15-card deck!
    for t in range(7, 0, -1):
        if next_idx < 15:
            hand[0] = deck15[next_idx]; next_idx += 1
        tracker.update(board=board, hand=hand, phase=GamePhase.TURN_HAND, turn_left=t)
    assert tracker.learned_deck_size == 15

    # 3. Match 2: reset_match retains learned deck & immediately computes exact remaining counts!
    board2 = np.full((BOARD_MAX_SIZE, BOARD_MAX_SIZE), int(BoardCell.EMPTY), dtype=np.uint8)
    tracker.update(board=board2, hand=deck15[:4], phase=GamePhase.MULLIGAN, turn_left=12)
    # Turn 12 hand holds deck15[5:9] (excludes 1c, 2c, and the 3 big >=10c cards at 2..4!)
    s_m2 = tracker.update(board=board2, hand=deck15[5:9], phase=GamePhase.TURN_HAND, turn_left=12)
    assert s_m2.enemy_sp == 0
    assert s_m2.has_1cell_card == 1
    assert s_m2.has_2cell_card == 1
    assert s_m2.rem_big_cards == 3

    # Unexpected card (deck switched) auto-invalidates learned deck safely
    foreign = _mk_card(14, 6, 3)
    s_sw = tracker.update(board=board2, hand=[foreign, deck15[6], deck15[7], deck15[8]], phase=GamePhase.TURN_HAND, turn_left=11)
    assert tracker.learned_deck_size == 0
    assert s_sw.has_1cell_card == DECK_UNKNOWN

    # 4. Mid-match join (turn_left=6) conservatively reports enemy_sp == DECK_UNKNOWN
    mid_tracker = MatchDeckTracker()
    s_mid = mid_tracker.update(board=board2, hand=deck15[:4], phase=GamePhase.TURN_HAND, turn_left=6)
    assert s_mid.enemy_sp == DECK_UNKNOWN


def test_four_layer_vision_hardening_regressions() -> None:
    """Comprehensive regression tests for Layers 1-4 vision & tracking hardening."""
    from vision.deck_tracker import MatchDeckTracker

    configs_dir = Path(__file__).resolve().parent.parent / "platform" / "pc" / "configs"
    cfg = MapConfig.load(configs_dir / "map_config_double_gemini.json")
    assert cfg.hand.cursor_squid_min_pixels == 130
    assert cfg.hand.cursor_squid_hsv_low == (30, 160, 190)
    assert cfg.board.special_self_heal_frames == 12

    # --- Layer 1: Squid cursor hue/pixel rejection & TURN_HAND panel guard ---
    hd = HandDetector(cfg)
    f_orb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    # Warm-yellow SP orb (OpenCV H=26, S=220, V=240) inside Pass squid box 4 (16, 938)
    orb_bgr = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[26, 220, 240]]]), cv2.COLOR_HSV2BGR)[0, 0])
    ox4, oy4 = cfg.hand.cursor_squid_anchors[4]
    cv2.rectangle(f_orb, (ox4 - 5, oy4 - 5), (ox4 + 5, oy4 + 5), orb_bgr, -1)
    assert hd.detect_cursor_slot(f_orb) == CURSOR_UNKNOWN

    # Real neon-lime squid (H=34, S=220, V=240, ~256 px) inside slot 1 box (280, 480)
    squid_bgr = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[34, 220, 240]]]), cv2.COLOR_HSV2BGR)[0, 0])
    ox1, oy1 = cfg.hand.cursor_squid_anchors[1]
    cv2.rectangle(f_orb, (ox1 - 8, oy1 - 8), (ox1 + 8, oy1 + 8), squid_bgr, -1)
    assert hd.detect_cursor_slot(f_orb) == 1

    # Pass button ROI panel checks: bright purple active, grayed-out Special mode, vs dark/dimmed TURN_BOARD
    px, py, pw, ph = cfg.hand.pass_button.roi
    f_panel = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert hd.is_turn_hand_panel_active(f_panel) is False
    # Bright purple Pass button (V=220)
    f_purple = f_panel.copy()
    cv2.rectangle(f_purple, (px, py), (px + pw, py + ph), (220, 70, 90), -1)
    assert hd.is_turn_hand_panel_active(f_purple) is True
    # Grayed-out Pass button in Special Attack mode (S~25, V~140)
    f_gray = f_panel.copy()
    cv2.rectangle(f_gray, (px, py), (px + pw, py + ph), (140, 125, 130), -1)
    assert hd.is_turn_hand_panel_active(f_gray) is True
    # Dimmed TURN_BOARD Pass button (purple, V~130, S~130)
    f_dim_tb = f_panel.copy()
    cv2.rectangle(f_dim_tb, (px, py), (px + pw, py + ph), (130, 65, 70), -1)
    assert hd.is_turn_hand_panel_active(f_dim_tb) is False

    # --- Layer 2: Post-TURN_BOARD guard, debounce freeze, strong-rim self-healing, pending latch ---
    wall = cfg.wall_mask_array()
    bd = BoardDetector(cfg)
    base = np.full((27, 27), int(BoardCell.EMPTY), dtype=np.uint8)
    base[wall] = int(BoardCell.WALL)

    def _board_frame(cells: np.ndarray) -> np.ndarray:
        f = np.zeros((1080, 1920, 3), dtype=np.uint8)
        _draw_synthetic_board(f, cfg, cells)
        return f

    # 1) Turn 10 settled in TURN_HAND, then visit TURN_BOARD
    f_t10 = _board_frame(base)
    for _ in range(3):
        bd.update(f_t10, phase=GamePhase.TURN_HAND, turn_left=10)
    bd.update(f_t10, phase=GamePhase.TURN_BOARD, turn_left=10)
    assert bd._saw_turn_board_this_turn is True

    # Resolution animation glitch still reading turn_left=10 with newly painted tiles including MY_SPECIAL at (12, 9):
    # post_tb_new_tiles guard must reject it and keep last_clean_board[(12, 9)] == EMPTY!
    b_anim = base.copy()
    b_anim[12, 9] = int(BoardCell.MY_SPECIAL)
    b_anim[12, 8] = int(BoardCell.MY_NORMAL)
    res_anim = bd.update(_board_frame(b_anim), phase=GamePhase.TURN_HAND, turn_left=10)
    assert res_anim.board[12, 9] == int(BoardCell.EMPTY)
    assert bd.last_clean_board[12, 9] == int(BoardCell.EMPTY)

    # 2) Debounce freeze: Turn 9 frames 1-2 must not overwrite last_clean_board before turn commits
    b_t9 = base.copy()
    b_t9[12, 9] = int(BoardCell.MY_SPECIAL)
    b_t9[12, 8] = int(BoardCell.MY_NORMAL)
    f_t9 = _board_frame(b_t9)
    res_d1 = bd.update(f_t9, phase=GamePhase.TURN_HAND, turn_left=9)
    assert res_d1.pending_special_latch is True
    assert bd.last_clean_board[12, 9] == int(BoardCell.EMPTY)
    res_d2 = bd.update(f_t9, phase=GamePhase.TURN_HAND, turn_left=9)
    assert res_d2.pending_special_latch is True
    assert bd.last_clean_board[12, 9] == int(BoardCell.EMPTY)
    res_d3 = bd.update(f_t9, phase=GamePhase.TURN_HAND, turn_left=9)
    assert bd.prev_turn_board is not None
    assert bd.prev_turn_board[12, 9] == int(BoardCell.EMPTY)
    assert bd.persistent_special[12, 9] == int(BoardCell.MY_SPECIAL)
    assert res_d3.board[12, 9] == int(BoardCell.MY_SPECIAL)

    # 3) Non-flame strong-rim self-healing recovers poisoned prev_turn_board[(12, 9)] == MY_NORMAL in 12 frames,
    #    while a cell directly above a lit special (below_sp=True) STILL never self-heals!
    bd_heal = BoardDetector(cfg)
    b_poison = base.copy()
    b_poison[12, 9] = int(BoardCell.MY_NORMAL)
    b_poison[14, 10] = int(BoardCell.MY_SPECIAL)
    b_poison[13, 10] = int(BoardCell.MY_NORMAL)  # directly above (14, 10)
    f_poison = _board_frame(b_poison)
    for _ in range(4):
        bd_heal.update(f_poison, phase=GamePhase.TURN_HAND, turn_left=9)
    b_true = b_poison.copy()
    b_true[12, 9] = int(BoardCell.MY_SPECIAL)
    b_true[13, 10] = int(BoardCell.MY_SPECIAL)  # flame spillover above (14, 10)
    f_true = _board_frame(b_true)
    for _ in range(3):
        bd_heal.update(f_poison, phase=GamePhase.TURN_HAND, turn_left=8)  # commit Turn 9->8 with poisoned prev_turn_board
    assert bd_heal.prev_turn_board is not None
    assert bd_heal.prev_turn_board[12, 9] == int(BoardCell.MY_NORMAL)
    for _ in range(int(cfg.board.special_self_heal_frames)):
        res_h = bd_heal.update(f_true, phase=GamePhase.TURN_HAND, turn_left=8)
    assert bd_heal.persistent_special[12, 9] == int(BoardCell.MY_SPECIAL)
    assert res_h.board[12, 9] == int(BoardCell.MY_SPECIAL)
    assert bd_heal.persistent_special[13, 10] == 0  # above special -> never self-heals!

    # 4) pending_special_latch survives a 1-frame flame dip at confirm_count >= 2
    bd_pend = BoardDetector(cfg)
    b_stack_base = base.copy()
    b_stack_base[14, 10] = int(BoardCell.MY_SPECIAL)
    b_stack_base[13, 10] = int(BoardCell.MY_NORMAL)
    b_stack_sp = b_stack_base.copy()
    b_stack_sp[13, 10] = int(BoardCell.MY_SPECIAL)
    f_sb = _board_frame(b_stack_base)
    f_ss = _board_frame(b_stack_sp)
    for _ in range(4):
        bd_pend.update(f_sb, phase=GamePhase.TURN_HAND, turn_left=7)
    for _ in range(3):
        bd_pend.update(f_ss, phase=GamePhase.TURN_HAND, turn_left=7)
    res_dip = bd_pend.update(f_sb, phase=GamePhase.TURN_HAND, turn_left=7)
    assert res_dip.pending_special_latch is True

    # --- Layer 3: Red rejection banner detector ---
    f_rej = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert hd.detect_turn_board_reject_banner(f_rej) is False
    cv2.rectangle(f_rej, (1350, 968), (1880, 1008), (40, 40, 210), -1)  # bright red banner
    cv2.rectangle(f_rej, (1420, 978), (1760, 998), (245, 245, 245), -1)  # white text band
    assert hd.detect_turn_board_reject_banner(f_rej) is True

    # --- Layer 4: Optical enemy SP detector & 3-frame turn debounce in MatchDeckTracker ---
    f_esp = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert hd.detect_enemy_sp(f_esp) is None  # missing purple accent bar
    # Draw purple accent bar at x=[26..36], y=[24..86] (OpenCV H~122, S~200, V~220)
    purp_bgr = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[122, 200, 220]]]), cv2.COLOR_HSV2BGR)[0, 0])
    cyan_bgr = tuple(int(v) for v in cv2.cvtColor(np.uint8([[[90, 195, 250]]]), cv2.COLOR_HSV2BGR)[0, 0])
    cv2.rectangle(f_esp, (26, 24), (36, 86), purp_bgr, -1)
    assert hd.detect_enemy_sp(f_esp) == 0
    # Draw 6 cyan pips (5-pip group + 6th pip with wider gap)
    pip_xs = [56, 82, 108, 134, 160, 192]
    for px_c in pip_xs[:2]:
        cv2.rectangle(f_esp, (px_c - 11, 61), (px_c + 12, 84), cyan_bgr, -1)
    assert hd.detect_enemy_sp(f_esp) == 2
    for px_c in pip_xs[2:]:
        cv2.rectangle(f_esp, (px_c - 11, 61), (px_c + 12, 84), cyan_bgr, -1)
    assert hd.detect_enemy_sp(f_esp) == 6

    # MatchDeckTracker(turn_debounce_frames=3) resists 1-2 frame turn OCR glitches
    c0 = HandCardInfo(valid=1, sp_cost=2, cell_count=3)
    c0.grid[3, 3:6] = int(CardCell.NORMAL)
    c0.grid[4, 3] = int(CardCell.SPECIAL)
    hand_d = [c0, HandCardInfo(), HandCardInfo(), HandCardInfo()]
    dt = MatchDeckTracker(turn_debounce_frames=3)
    dt.update(board=base, hand=hand_d, phase=GamePhase.MULLIGAN, turn_left=12)
    dt.update(board=base, hand=hand_d, phase=GamePhase.TURN_HAND, turn_left=12)
    # 1-frame OCR glitch claiming turn=10 on static board -> must NOT increment enemy_sp as Pass!
    s_gl = dt.update(board=base, hand=hand_d, phase=GamePhase.TURN_HAND, turn_left=10)
    assert s_gl.enemy_sp == 0
    dt.update(board=base, hand=hand_d, phase=GamePhase.TURN_HAND, turn_left=12)
    # 3 consecutive frames of turn=11 commit cleanly, and observed_enemy_sp overrides
    for _ in range(2):
        s_wait = dt.update(board=base, hand=hand_d, phase=GamePhase.TURN_HAND, turn_left=11)
        assert s_wait.enemy_sp == 0
    s_commit = dt.update(
        board=base, hand=hand_d, phase=GamePhase.TURN_HAND, turn_left=11, observed_enemy_sp=2
    )
    assert s_commit.enemy_sp == 2

    # Optional real-frame checks when debug_output snapshots exist locally
    dbg_dir = Path(__file__).resolve().parent.parent / "debug_output"
    p_04 = dbg_dir / "snap_20261125_075404_raw.png"
    p_31 = dbg_dir / "snap_20261125_075431_raw.png"
    p_39 = dbg_dir / "snap_20261125_075439_raw.png"
    if p_04.is_file() and p_31.is_file() and p_39.is_file():
        im04 = cv2.imread(str(p_04))
        im31 = cv2.imread(str(p_31))
        im39 = cv2.imread(str(p_39))
        assert hd.is_turn_hand_panel_active(im04) is True
        assert hd.is_turn_hand_panel_active(im31) is True
        assert hd.is_turn_hand_panel_active(im39) is False
        assert hd.detect_cursor_slot(im04) == 0
        assert hd.detect_cursor_slot(im31) == 1
        assert hd.detect_cursor_slot(im39) == CURSOR_UNKNOWN
        assert hd.detect_turn_board_reject_banner(im39) is True
        assert hd.detect_turn_board_reject_banner(im31) is False
        assert hd.detect_turn_board_reject_banner(im04) is False
        assert hd.detect_enemy_sp(im31) == 2
        assert hd.detect_enemy_sp(im04) is None

        # Real-frame self-healing on poisoned (12, 9) in snap_20261125_075431_raw.png
        bd_real = BoardDetector(cfg)
        for _ in range(3):
            bd_real.update(im31, phase=GamePhase.TURN_HAND, turn_left=5)
        bd_real.persistent_special[12, 9] = 0
        bd_real.last_clean_board[12, 9] = int(BoardCell.MY_NORMAL)
        bd_real._clean_seen_this_turn = True
        for _ in range(3):
            bd_real.update(im31, phase=GamePhase.TURN_HAND, turn_left=4)
        assert bd_real.prev_turn_board is not None
        assert bd_real.prev_turn_board[12, 9] == int(BoardCell.MY_NORMAL)
        for _ in range(int(cfg.board.special_self_heal_frames)):
            r_real = bd_real.update(im31, phase=GamePhase.TURN_HAND, turn_left=4)
        assert bd_real.persistent_special[12, 9] == int(BoardCell.MY_SPECIAL)
        assert r_real.board[12, 9] == int(BoardCell.MY_SPECIAL)


def test_high_sp_box_seats_stacked_special_and_stripe_preview_regressions() -> None:
    """Regressions for dense high-SP boards (SmallSquare / box_seats: snap_20261227_175239 & 175243):
    1) BoardDetector recovers MY_SPECIAL occluded on lower/side rims by adjacent/below ENEMY_SPECIAL
       cyan flames, rejects cyan-licked MY_NORMAL above ENEMY_SPECIAL, recovers white-peak T=WALL
       flame tips on normal tiles, and latches/self-heals cross-team stacked specials in 3/12 frames.
    2) 45-degree '/' BGR stripe anisotropy detects striped card previews directly over burning
       MY/ENEMY specials while completely rejecting isotropic burning flames.
    3) Stage 5 flame_occluded defense-in-depth recovers strictly-unique >=45% visible footprints
       (e.g. 5/9 cells when 4/9 sit on flame-suppressed tiles) even without stripe scores.
    """
    configs_dir = Path(__file__).resolve().parent.parent / "platform" / "pc" / "configs"
    cfg = MapConfig.load(configs_dir / "map_config_box_seats.json")
    wm = cfg.wall_mask_array()
    bd = BoardDetector(cfg)
    sx, sy = cfg.board.cell_step_xy
    pal = cfg.board.palette_lab
    bgr = {k: _lab_to_bgr_tuple(v) for k, v in pal.items()}
    warm_top_bgr = _lab_to_bgr_tuple([220.0, 125.0, 214.0])  # MY_SPECIAL golden-orange top flame
    lime_norm_bgr = _lab_to_bgr_tuple([244.0, 100.0, 220.0])  # lime-yellow MY_NORMAL

    base = np.full((27, 27), int(BoardCell.MY_NORMAL), dtype=np.uint8)
    base[wm] = int(BoardCell.WALL)
    base[11, 12] = int(BoardCell.ENEMY_SPECIAL)  # burning ENEMY_SPECIAL below (10, 12)
    base[10, 12] = int(BoardCell.MY_SPECIAL)     # MY_SPECIAL occluded on MR/LL/LR by cyan flame
    base[10, 10] = int(BoardCell.MY_SPECIAL)     # MY_SPECIAL with cyan spark hitting T(0,-0.35)
    base[11, 10] = int(BoardCell.ENEMY_SPECIAL)
    base[9, 11] = int(BoardCell.MY_NORMAL)       # MY_NORMAL above ENEMY_SPECIAL (10,11)
    base[10, 11] = int(BoardCell.ENEMY_SPECIAL)
    base[8, 13] = int(BoardCell.ENEMY_NORMAL)    # ENEMY_NORMAL with white-peak tip on T(0,-0.35)
    base[9, 13] = int(BoardCell.ENEMY_SPECIAL)

    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_board(frame, cfg, base)
    hx, hy = int(0.42 * sx), int(0.42 * sy)

    # (10, 12): warm golden-orange top + orange left bevel (UL/ML) + cyan flame covering MR/LL/LR
    cx, cy = int(round(bd.grid_xs[10, 12])), int(round(bd.grid_ys[10, 12]))
    cv2.rectangle(frame, (cx - hx, cy - hy), (cx + hx, cy - int(0.22 * sy)), warm_top_bgr, -1)
    cv2.rectangle(frame, (cx + int(0.10 * sx), cy - 2), (cx + hx, cy + hy), bgr["enemy_special"], -1)
    cv2.rectangle(frame, (cx - hx, cy + int(0.15 * sy)), (cx + hx, cy + hy), bgr["enemy_special"], -1)

    # (10, 10): cyan flame spark hits T(0,-0.35) while ML/MR/LR remain MY_SPECIAL & TL/TR warm
    cx, cy = int(round(bd.grid_xs[10, 10])), int(round(bd.grid_ys[10, 10]))
    cv2.rectangle(frame, (cx - hx, cy - hy), (cx + hx, cy - int(0.22 * sy)), warm_top_bgr, -1)
    cv2.rectangle(frame, (cx - 4, cy - hy), (cx + 4, cy - int(0.22 * sy)), bgr["enemy_special"], -1)

    # (9, 11): lime-yellow MY_NORMAL with cyan flame licking both ML and MR (must stay MY_NORMAL!)
    cx, cy = int(round(bd.grid_xs[9, 11])), int(round(bd.grid_ys[9, 11]))
    cv2.rectangle(frame, (cx - hx, cy - hy), (cx + hx, cy + hy), lime_norm_bgr, -1)
    cv2.rectangle(frame, (cx - hx, cy - 2), (cx + hx, cy + hy), bgr["enemy_special"], -1)

    # (8, 13): ENEMY_NORMAL with white-peak flame tip hitting T(0,-0.35) (must stay ENEMY_NORMAL!)
    cx, cy = int(round(bd.grid_xs[8, 13])), int(round(bd.grid_ys[8, 13]))
    cv2.rectangle(frame, (cx - 5, cy - hy), (cx + 5, cy - int(0.20 * sy)), (250, 250, 250), -1)

    pred = bd.classify_raw(bd.sample_board_lab(frame), frame_bgr=frame)
    assert pred[10, 12] == int(BoardCell.MY_SPECIAL)
    assert pred[10, 10] == int(BoardCell.MY_SPECIAL)
    assert pred[9, 11] == int(BoardCell.MY_NORMAL)
    assert pred[8, 13] == int(BoardCell.ENEMY_NORMAL)

    # Cross-team below_sp separation: MY_SPECIAL (10,12) above ENEMY_SPECIAL (11,12) latches in 3 frames!
    for _ in range(3):
        res_h = bd.update(frame, phase=GamePhase.TURN_HAND, turn_left=2)
    assert bd.persistent_special[10, 12] == int(BoardCell.MY_SPECIAL)
    assert bd.persistent_special[11, 12] == int(BoardCell.ENEMY_SPECIAL)
    assert res_h.board[10, 12] == int(BoardCell.MY_SPECIAL)

    # 2. Synthetic 45-degree '/' stripe preview directly over 4 flame-suppressed cells of a 9-cell card
    #    (Squid Beakon / 跳跃信标 R2 at anchor (12, 5) -> cells in rows 14..17, cols 8..10)
    beakon = HandCardInfo(valid=1, sp_cost=4, cell_count=9)
    for dr, dc, val in (
        (2, 2, CardCell.NORMAL),
        (2, 3, CardCell.NORMAL),
        (2, 4, CardCell.NORMAL),
        (3, 2, CardCell.NORMAL),
        (3, 3, CardCell.SPECIAL),
        (3, 4, CardCell.NORMAL),
        (4, 3, CardCell.NORMAL),
        (5, 2, CardCell.NORMAL),
        (5, 4, CardCell.NORMAL),
    ):
        beakon.grid[dr, dc] = int(val)
    hand = [HandCardInfo(), HandCardInfo(), beakon, HandCardInfo()]

    clean_cells = np.full((27, 27), int(BoardCell.MY_NORMAL), dtype=np.uint8)
    clean_cells[wm] = int(BoardCell.WALL)
    for sp_rc in ((14, 9), (15, 10), (16, 8), (17, 9)):
        clean_cells[sp_rc] = int(BoardCell.MY_SPECIAL)

    f_tb = np.zeros((1080, 1920, 3), dtype=np.uint8)
    _draw_synthetic_board(f_tb, cfg, clean_cells)
    # Paint 45-deg '/' stripes on the 8 normal cells of Beakon R2 @ (12, 5) — including
    # flame-suppressed (14,10), (16,8), (17,9)! Leave (16,9) dotted/unstriped.
    striped_cells = ((14, 8), (14, 10), (15, 9), (16, 8), (16, 10), (17, 8), (17, 9), (17, 10))
    for br, bc in striped_cells:
        cx_i, cy_i = int(round(bd.grid_xs[br, bc])), int(round(bd.grid_ys[br, bc]))
        for dy_i in range(-16, 17):
            for dx_i in range(-16, 17):
                if ((dx_i + dy_i) // 8) % 2 == 0:
                    f_tb[cy_i + dy_i, cx_i + dx_i] = (230, 230, 230)
                else:
                    f_tb[cy_i + dy_i, cx_i + dx_i] = (10, 190, 220)
    # Paint an isotropic circular burning flame blob on non-preview (14, 9) (must score << 30!)
    cx_f, cy_f = int(round(bd.grid_xs[14, 9])), int(round(bd.grid_ys[14, 9]))
    cv2.circle(f_tb, (cx_f, cy_f), 11, (255, 255, 255), -1)

    stripe_map = bd.sample_preview_stripe(f_tb)
    assert stripe_map is not None
    assert stripe_map[14, 9] < 15.0
    for br, bc in striped_cells:
        assert stripe_map[br, bc] >= 50.0

    # Even with identical clean & current Lab/std (simulating total flame suppression on Lab/std),
    # stripe_map recovers all 8/9 striped cells -> Stage 1 locks exact (12, 5) with IoU = 8/9!
    tr = PreviewTracker(cfg.board, wm)
    flat_lab = np.full((27, 27, 3), [153.0, 105.0, 190.0], dtype=np.float32)
    flat_std = np.full((27, 27), 5.0, dtype=np.float32)
    res_str = tr.track(
        current_board_lab=flat_lab,
        clean_board_lab=flat_lab,
        hand=hand,
        clean_board_cells=clean_cells,
        target_slot=2,
        target_rotation=2,
        current_board_std=flat_std,
        clean_board_std=flat_std,
        current_board_stripe=stripe_map,
    )
    assert (res_str.preview_row, res_str.preview_col) == (12, 5)
    assert res_str.matched_slot == 2 and res_str.matched_rotation == 2
    assert res_str.best_iou == pytest.approx(8.0 / 9.0)

    # 3. Defense-in-depth Stage 5 without stripe_map: only the 5 non-suppressed cells light up
    #    while 4/9 cells sit on flame_suppressed -> unique 5/5 visible match still recovers (12, 5)!
    cur_lab_occ = flat_lab.copy()
    for br, bc in ((14, 8), (15, 9), (16, 10), (17, 8), (17, 10)):
        cur_lab_occ[br, bc] = [180.0, 115.0, 150.0]
    res_occ = tr.track(
        current_board_lab=cur_lab_occ,
        clean_board_lab=flat_lab,
        hand=hand,
        clean_board_cells=clean_cells,
        target_slot=2,
        target_rotation=2,
        current_board_stripe=None,
    )
    assert (res_occ.preview_row, res_occ.preview_col) == (12, 5)
    assert res_occ.recovery_mode == "flame_occluded"
    assert res_occ.best_iou == pytest.approx(1.0)

    # Optional real-frame checks on the exact Box Seats screenshots when present locally
    dbg_dir = Path(__file__).resolve().parent.parent / "debug_output"
    p_hand = dbg_dir / "snap_20261227_175243_raw.png"
    p_brd = dbg_dir / "snap_20261227_175239_raw.png"
    p_1728 = dbg_dir / "snap_20261210_172831_raw.png"
    if p_hand.is_file() and p_brd.is_file():
        im_h = cv2.imread(str(p_hand))
        im_b = cv2.imread(str(p_brd))
        ext = VisionExtractor(cfg)
        for _ in range(4):
            rh = ext.process_frame(im_h, phase_override=GamePhase.TURN_HAND)
        assert int(rh.packet.board[10, 12]) == int(BoardCell.MY_SPECIAL)
        assert int(rh.packet.board[11, 12]) == int(BoardCell.ENEMY_SPECIAL)
        assert int(rh.packet.board[10, 14]) == int(BoardCell.ENEMY_SPECIAL)
        assert int(rh.packet.board[12, 16]) == int(BoardCell.ENEMY_SPECIAL)

        rb = ext.process_frame(im_b, phase_override=GamePhase.TURN_BOARD, target_slot=2, target_rotation=2)
        assert (rb.packet.preview_row, rb.packet.preview_col) == (12, 5)
        assert rb.preview_result.matched_slot == 2
        assert rb.preview_result.matched_rotation == 2
        assert rb.preview_result.best_iou >= 0.88

        rb_auto = ext.process_frame(im_b, phase_override=GamePhase.TURN_BOARD)
        assert (rb_auto.packet.preview_row, rb_auto.packet.preview_col) == (12, 5)
        assert rb_auto.preview_result.matched_slot == 2

    if p_1728.is_file():
        im_1728 = cv2.imread(str(p_1728))
        ext10 = VisionExtractor(cfg)
        for _ in range(4):
            r10 = ext10.process_frame(im_1728, phase_override=GamePhase.TURN_HAND)
        assert int(r10.packet.board[10, 10]) == int(BoardCell.MY_SPECIAL)
