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
from vision.phase_detector import PhaseDetector
from vision.preview_tracker import PreviewTracker, build_diff_map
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
        deck_info=DeckSummary(has_1cell_card=1, has_2cell_card=0, rem_big_cards=5, reserved=0),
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
    res_pulse = det.update(_make_board_frame(b_pulse), phase=GamePhase.TURN_HAND, turn_left=9)
    assert res_pulse.board[10, 12] == int(BoardCell.MY_SPECIAL)

    # Rule 2 (Collision-to-wall clear): (15, 12) turns dark gray CELL_WALL for 3 consecutive frames
    b_wall = b1.copy()
    b_wall[15, 12] = int(BoardCell.WALL)
    f_wall = _make_board_frame(b_wall)
    det.update(f_wall, phase=GamePhase.TURN_HAND, turn_left=8)
    assert det.persistent_special[15, 12] == int(BoardCell.ENEMY_SPECIAL)  # 1st frame
    det.update(f_wall, phase=GamePhase.TURN_HAND, turn_left=8)
    assert det.persistent_special[15, 12] == int(BoardCell.ENEMY_SPECIAL)  # 2nd frame
    res_clr = det.update(f_wall, phase=GamePhase.TURN_HAND, turn_left=8)
    assert det.persistent_special[15, 12] == 0                             # 3rd frame -> cleared!
    assert res_clr.board[15, 12] == int(BoardCell.WALL)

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

    # Same-team consistency: MY_SPECIAL overwritten by ENEMY_NORMAL clears after 3 frames
    for _ in range(3):
        det.update(f_b1, phase=GamePhase.TURN_HAND, turn_left=5)
    assert det.persistent_special[10, 12] == int(BoardCell.MY_SPECIAL)
    b_over = b1.copy()
    b_over[10, 12] = int(BoardCell.ENEMY_NORMAL)
    f_over = _make_board_frame(b_over)
    for _ in range(3):
        det.update(f_over, phase=GamePhase.TURN_HAND, turn_left=4)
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

    pred = det.classify_raw(det.sample_board_lab(frame), frame_bgr=frame)
    assert pred[12, 12] == int(BoardCell.MY_SPECIAL)
    assert pred[11, 12] == int(BoardCell.ENEMY_NORMAL)
    assert pred[16, 14] == int(BoardCell.ENEMY_SPECIAL)
    assert pred[15, 14] == int(BoardCell.ENEMY_NORMAL)
    assert pred[8, 13] == int(BoardCell.WALL)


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
