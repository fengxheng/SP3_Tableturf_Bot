"""Lightweight patch sampling and CIE Lab / HSV color classification utilities.

Designed for fast PC execution (<1 ms per 27x27 board) while remaining
algorithmically simple for Phase 3 embedded migration (V2-02 §4.1 & §6).
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def sample_patch_mean_bgr(
    frame_bgr: np.ndarray, x: float, y: float, radius: int = 2
) -> np.ndarray:
    """Return float32 (3,) mean BGR of a (2*r+1)x(2*r+1) patch centered at (x, y)."""
    h, w = frame_bgr.shape[:2]
    cx = int(round(x))
    cy = int(round(y))
    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return np.zeros(3, dtype=np.float32)
    return frame_bgr[y0:y1, x0:x1].mean(axis=(0, 1), dtype=np.float32)


def sample_points_mean_bgr(
    frame_bgr: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    radius: int = 2,
) -> np.ndarray:
    """Vectorized (2*r+1)x(2*r+1) patch mean BGR for arbitrary coordinate arrays.

    Args:
        frame_bgr: (H, W, 3) uint8 BGR image.
        xs: (...) float/int x coordinates.
        ys: (...) float/int y coordinates matching xs.shape.
        radius: half patch size (radius=2 -> 5x5 patch).

    Returns:
        Array of shape (*xs.shape, 3) float32 mean BGR values.
    """
    h, w = frame_bgr.shape[:2]
    orig_shape = xs.shape
    cx = np.clip(np.rint(xs).astype(np.int32).ravel(), 0, w - 1)
    cy = np.clip(np.rint(ys).astype(np.int32).ravel(), 0, h - 1)

    if radius <= 0:
        out = frame_bgr[cy, cx].astype(np.float32)
        return out.reshape(*orig_shape, 3)

    offs = np.arange(-radius, radius + 1, dtype=np.int32)
    dy, dx = np.meshgrid(offs, offs, indexing="ij")
    dy = dy.ravel()  # (K,)
    dx = dx.ravel()  # (K,)

    gy = np.clip(cy[:, None] + dy[None, :], 0, h - 1)  # (N, K)
    gx = np.clip(cx[:, None] + dx[None, :], 0, w - 1)  # (N, K)

    patches = frame_bgr[gy, gx]  # (N, K, 3) uint8
    means = patches.mean(axis=1, dtype=np.float32)  # (N, 3)
    return means.reshape(*orig_shape, 3)


def sample_points_mean_and_std_bgr(
    frame_bgr: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    radius: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized (2*r+1)x(2*r+1) patch mean BGR and Euclidean BGR std-dev norm.

    Computes both the patch mean BGR and ``sqrt(var_B + var_G + var_R)`` from the
    same pixel gather so preview tracking can detect high-texture dotted/striped
    overlays even when their spatial average color matches the tile underneath
    (e.g., orange-dotted Special Attack preview over dimmed yellow MY_NORMAL).

    Returns:
        means: (*xs.shape, 3) float32 mean BGR values.
        stds: (*xs.shape,) float32 Euclidean norm of per-channel BGR std-dev.
    """
    h, w = frame_bgr.shape[:2]
    orig_shape = xs.shape
    cx = np.clip(np.rint(xs).astype(np.int32).ravel(), 0, w - 1)
    cy = np.clip(np.rint(ys).astype(np.int32).ravel(), 0, h - 1)

    if radius <= 0:
        out = frame_bgr[cy, cx].astype(np.float32).reshape(*orig_shape, 3)
        return out, np.zeros(orig_shape, dtype=np.float32)

    offs = np.arange(-radius, radius + 1, dtype=np.int32)
    dy, dx = np.meshgrid(offs, offs, indexing="ij")
    dy = dy.ravel()  # (K,)
    dx = dx.ravel()  # (K,)

    gy = np.clip(cy[:, None] + dy[None, :], 0, h - 1)  # (N, K)
    gx = np.clip(cx[:, None] + dx[None, :], 0, w - 1)  # (N, K)

    patches = frame_bgr[gy, gx].astype(np.float32)  # (N, K, 3)
    means = patches.mean(axis=1)  # (N, 3)
    diff = patches - means[:, None, :]
    stds = np.sqrt(np.mean(diff * diff, axis=1).sum(axis=-1))  # (N,)
    return means.reshape(*orig_shape, 3), stds.reshape(orig_shape)


def sample_points_stripe_score_bgr(
    frame_bgr: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    active_mask: Optional[np.ndarray] = None,
    step_px: int = 4,
    radius: int = 11,
    along_weight: float = 1.6,
) -> np.ndarray:
    """Vectorized 45-degree anti-diagonal ('/') BGR stripe anisotropy score per grid point.

    In Splatoon 3 Tableturf, every normal card preview tile (valid yellow stripes, invalid
    white/grey stripes, normal or Special Attack, over empty/normal/dimmed/burning-special
    tiles or wall overhangs) is rendered with 45-degree anti-diagonal ('/') stripes:
      - Along '/' (dy = -s, dx = +s): pixels stay on the same stripe -> small BGR diff (d_along).
      - Perpendicular '\\' (dy = +s, dx = +s): pixels cross light/dark stripes -> huge BGR diff (d_perp).
    Burning special flames (all phases: wide, tall, spiky crown) are approximately isotropic
    in the diagonal directions (d_perp ~= d_along), yielding score <= ~12 vs +50..+294 on
    real striped preview cells. Uses vectorized stride-3 patch gathering (~2 ms at 1080p).
    """
    h, w = frame_bgr.shape[:2]
    out = np.zeros(xs.shape, dtype=np.float32)
    s = int(step_px)
    rad = int(radius)
    if s < 1 or rad < 1 or h <= s + 2 or w <= s + 2:
        return out

    if active_mask is None:
        mask = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    else:
        mask = active_mask.astype(bool) & (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not np.any(mask):
        return out

    m_xs = xs[mask]
    m_ys = ys[mask]
    # Stride-3 sampling grid (coprime to ~8px Tableturf stripe period) gathers 8x8=64 pairs/cell
    # directly at exact `step_px` spacing (~2 ms at 1080p vs ~18 ms for full-ROI dense norm).
    stride = 3 if rad >= 6 else 1
    offs = np.arange(-rad, rad + 1, stride, dtype=np.int32)
    dy, dx = np.meshgrid(offs, offs, indexing="ij")
    dy = dy.ravel()
    dx = dx.ravel()

    h1 = s // 2
    h2 = s - h1
    cx = np.rint(m_xs).astype(np.int32)[:, None] + dx[None, :]
    cy = np.rint(m_ys).astype(np.int32)[:, None] + dy[None, :]
    y_lo = np.clip(cy - h1, 0, h - 1)
    y_hi = np.clip(cy + h2, 0, h - 1)
    x_lo = np.clip(cx - h1, 0, w - 1)
    x_hi = np.clip(cx + h2, 0, w - 1)

    p_tl = frame_bgr[y_lo, x_lo].astype(np.float32)
    p_tr = frame_bgr[y_lo, x_hi].astype(np.float32)
    p_bl = frame_bgr[y_hi, x_lo].astype(np.float32)
    p_br = frame_bgr[y_hi, x_hi].astype(np.float32)

    d_al = p_bl - p_tr
    d_al *= d_al
    d_pp = p_br - p_tl
    d_pp *= d_pp

    mean_al = np.sqrt(d_al[:, :, 0] + d_al[:, :, 1] + d_al[:, :, 2]).mean(axis=1)
    mean_pp = np.sqrt(d_pp[:, :, 0] + d_pp[:, :, 1] + d_pp[:, :, 2]).mean(axis=1)
    out[mask] = (mean_pp - float(along_weight) * mean_al).astype(np.float32)
    return out


def bgr_to_lab(bgr: np.ndarray) -> np.ndarray:
    """Convert float32/uint8 BGR array of shape (..., 3) to float32 OpenCV 8-bit Lab (..., 3)."""
    orig_shape = bgr.shape
    arr = np.clip(np.rint(bgr), 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab.reshape(orig_shape)


def bgr_to_hsv(bgr: np.ndarray) -> np.ndarray:
    """Convert float32/uint8 BGR array of shape (..., 3) to float32 OpenCV 8-bit HSV (..., 3)."""
    orig_shape = bgr.shape
    arr = np.clip(np.rint(bgr), 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV).astype(np.float32)
    return hsv.reshape(orig_shape)


def classify_lab_nearest(
    samples_lab: np.ndarray,
    palette_lab: np.ndarray,
    weights: Tuple[float, float, float] = (0.7, 1.0, 1.0),
) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest-neighbor weighted Euclidean classification in CIE Lab space.

    Args:
        samples_lab: (..., 3) float32 Lab samples.
        palette_lab: (C, 3) float32 Lab class centroids.
        weights: (wL, wa, wb) channel weights (down-weighting L improves brightness drift immunity).

    Returns:
        class_ids: (...) uint8 argmin class index in [0, C-1].
        min_dists: (...) float32 weighted Euclidean distance to nearest centroid.
    """
    w = np.asarray(weights, dtype=np.float32)
    # diff shape: (..., C, 3)
    diff = (samples_lab[..., None, :] - palette_lab) * w
    sq_dists = np.sum(diff * diff, axis=-1)
    class_ids = np.argmin(sq_dists, axis=-1).astype(np.uint8)
    min_dists = np.sqrt(np.min(sq_dists, axis=-1))
    return class_ids, min_dists


def lab_distance(
    a_lab: np.ndarray,
    b_lab: np.ndarray,
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Elementwise weighted Euclidean distance between two Lab arrays of shape (..., 3)."""
    w = np.asarray(weights, dtype=np.float32)
    diff = (a_lab - b_lab) * w
    return np.sqrt(np.sum(diff * diff, axis=-1))
