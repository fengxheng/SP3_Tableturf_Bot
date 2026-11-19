"""Fixed-ROI 32x32 binary template matching for turn_left (1~12) (V2-02 §3 & §6).

Each template is stored as 32 uint32 bitmasks (1024 bits total), matching via
bitwise XOR + popcount (Hamming distance). This exact representation runs in
microseconds on an embedded MCU in Phase 3.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from vision.config import TurnCounterConfig

TEMPLATE_SIZE = 32


def binarize_roi_to_bitmask(
    frame_bgr: np.ndarray,
    roi: Tuple[int, int, int, int],
    threshold: int = 180,
    invert: bool = False,
) -> np.ndarray:
    """Crop ROI, resize to 32x32 grayscale, threshold, and pack into uint32[32] bitmask."""
    x, y, w, h = roi
    fh, fw = frame_bgr.shape[:2]
    x0 = max(0, min(fw - 1, int(x)))
    y0 = max(0, min(fh - 1, int(y)))
    x1 = max(x0 + 1, min(fw, int(x + w)))
    y1 = max(y0 + 1, min(fh, int(y + h)))

    crop = frame_bgr[y0:y1, x0:x1]
    # Use max(B, G, R) (Value channel) instead of grayscale luminance so both
    # white digits (turns 12..4) and red warning digits (turns 3..1) stay bright (~240)
    # against the mid-gray (~130) turn circle background.
    intensity = crop.max(axis=2) if crop.ndim == 3 else crop
    resized = cv2.resize(intensity, (TEMPLATE_SIZE, TEMPLATE_SIZE), interpolation=cv2.INTER_AREA)

    if invert:
        binary = (resized < threshold).astype(np.uint8)
    else:
        binary = (resized >= threshold).astype(np.uint8)

    return binary_grid_to_bitmask(binary)


def binary_grid_to_bitmask(binary_32x32: np.ndarray) -> np.ndarray:
    """Pack a (32, 32) 0/1 array into a (32,) uint32 row-major bitmask."""
    arr = np.asarray(binary_32x32, dtype=np.uint8)
    if arr.shape != (TEMPLATE_SIZE, TEMPLATE_SIZE):
        raise ValueError(f"Expected (32, 32) binary grid, got {arr.shape}")
    # Pack 32 bits per row: bit 31 = col 0, bit 0 = col 31
    shifts = np.arange(TEMPLATE_SIZE - 1, -1, -1, dtype=np.uint32)
    packed = np.sum((arr != 0).astype(np.uint32) << shifts[None, :], axis=1, dtype=np.uint32)
    return packed


def popcount_u32(mask: np.ndarray) -> int:
    """Count total set bits in a uint32[32] bitmask."""
    return int(np.unpackbits(mask.view(np.uint8)).sum())


def hamming_distance_u32(a: np.ndarray, b: np.ndarray) -> int:
    """Compute Hamming distance between two uint32[32] bitmasks via XOR + popcount."""
    xor_arr = np.bitwise_xor(a, b)
    return popcount_u32(xor_arr)


class TurnOCR:
    """Recognizes remaining turns (1~12) via 32x32 binary Hamming distance."""

    def __init__(
        self,
        config: TurnCounterConfig,
        templates: Optional[Dict[int, np.ndarray]] = None,
    ) -> None:
        self.config = config
        self.templates: Dict[int, np.ndarray] = {}
        if templates is not None:
            for k, v in templates.items():
                self.templates[int(k)] = np.asarray(v, dtype=np.uint32)
        elif config.templates_file:
            p = Path(config.templates_file)
            if p.exists():
                self.load_templates(p)

    def add_template_from_frame(self, turn_num: int, frame_bgr: np.ndarray) -> np.ndarray:
        """Capture and register the 32x32 bitmask template for a specific turn (1~12)."""
        if not (1 <= turn_num <= 12):
            raise ValueError(f"turn_num must be in 1..12, got {turn_num}")
        mask = binarize_roi_to_bitmask(
            frame_bgr,
            self.config.roi,
            threshold=self.config.binary_threshold,
            invert=self.config.invert,
        )
        self.templates[turn_num] = mask
        return mask

    def save_templates(self, path: str | Path) -> Path:
        """Save templates as JSON hex strings (human-readable & easy to export to C header)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            str(k): [f"0x{int(row):08X}" for row in mask]
            for k, mask in sorted(self.templates.items())
        }
        with p.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return p

    def load_templates(self, path: str | Path) -> None:
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        self.templates = {
            int(k): np.asarray([int(x, 0) for x in rows], dtype=np.uint32)
            for k, rows in raw.items()
        }

    def recognize(self, frame_bgr: np.ndarray) -> Tuple[int, int]:
        """Recognize turn_left (1~12), returning (turn_left, best_hamming_distance).

        Returns (0, 1024) if no templates are loaded or best distance exceeds threshold.
        """
        if not self.templates:
            return 0, TEMPLATE_SIZE * TEMPLATE_SIZE

        sample = binarize_roi_to_bitmask(
            frame_bgr,
            self.config.roi,
            threshold=self.config.binary_threshold,
            invert=self.config.invert,
        )

        # Reject blank or completely saturated ROIs (e.g. loading/transition screens)
        fg_bits = popcount_u32(sample)
        total_bits = TEMPLATE_SIZE * TEMPLATE_SIZE
        if fg_bits < 16 or fg_bits > total_bits - 16:
            return 0, total_bits

        best_turn = 0
        best_dist = total_bits + 1
        for turn_num, tmpl in self.templates.items():
            dist = hamming_distance_u32(sample, tmpl)
            if dist < best_dist:
                best_dist = dist
                best_turn = turn_num

        if best_dist > self.config.max_hamming_distance:
            return 0, best_dist
        return best_turn, best_dist
