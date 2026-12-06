/**
 * @file tableturf_bitboard.h
 * @brief 27x27 row-bitboard primitives (V2-07 §4.4, Phase 3 / V4.0).
 *
 * One uint32_t per board row: bit c <=> column c (0..26), bits 27..31 always 0.
 * Card shapes are stored as up to 8 normalized uint8_t row masks (bit 0 = leftmost
 * occupied column of the rotation), so a placement is addressed by its top row and
 * leftmost column instead of the raw (r0, c0) anchor.
 *
 * Header-only, strict C99, zero malloc, zero .bss.
 */

#ifndef TABLETURF_BITBOARD_H
#define TABLETURF_BITBOARD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Portable SWAR popcount: __builtin_popcount would pull in libgcc without -mpopcnt. */
static inline int32_t tt_bb_popcount32(uint32_t x) {
    x = x - ((x >> 1) & UINT32_C(0x55555555));
    x = (x & UINT32_C(0x33333333)) + ((x >> 2) & UINT32_C(0x33333333));
    x = (x + (x >> 4)) & UINT32_C(0x0F0F0F0F);
    return (int32_t)((x * UINT32_C(0x01010101)) >> 24);
}

/* Index of the lowest set bit; x must be non-zero. */
static inline int32_t tt_bb_ctz32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (int32_t)__builtin_ctz(x);
#else
    int32_t n = 0;
    while ((x & 1u) == 0u) {
        x >>= 1;
        ++n;
    }
    return n;
#endif
}

/* Bits lo..hi inclusive (0 <= lo, hi <= 30); empty when hi < lo. */
static inline uint32_t tt_bb_range_mask(int32_t lo, int32_t hi) {
    if (hi < lo) {
        return 0u;
    }
    return ((UINT32_C(2) << hi) - 1u) & ~((UINT32_C(1) << lo) - 1u);
}

/* Columns c-1..c+1 (clipped at column 0) for 0 <= c <= 26. */
static inline uint32_t tt_bb_nb3_mask(int32_t c) {
    return (UINT32_C(7) << c) >> 1;
}

/**
 * Bit L of the result is set iff the shape placed with its top row at `top` and its
 * leftmost column at L has every cell on an `ok_rows` bit and at least one cell on an
 * `any_rows` bit. Rows top..top+height-1 must lie on the board.
 */
static inline uint32_t tt_bb_fit_cols(
    const uint8_t  *shape_rows,
    int32_t         height,
    const uint32_t *ok_rows,
    const uint32_t *any_rows,
    int32_t         top
) {
    uint32_t ok = ~UINT32_C(0);
    uint32_t any = 0u;
    int32_t k;
    for (k = 0; k < height; ++k) {
        uint32_t rm = shape_rows[k];
        uint32_t okr = ok_rows[top + k];
        uint32_t anyr = any_rows[top + k];
        while (rm != 0u) {
            int32_t d = tt_bb_ctz32(rm);
            rm &= rm - 1u;
            ok &= okr >> d;
            any |= anyr >> d;
        }
        if (ok == 0u) {
            return 0u;
        }
    }
    return ok & any;
}

/* Number of shape cells (top row `top`, leftmost column `left`) that land on `rows` bits. */
static inline int32_t tt_bb_overlap_count(
    const uint8_t  *shape_rows,
    int32_t         height,
    const uint32_t *rows,
    int32_t         top,
    int32_t         left
) {
    int32_t k, n = 0;
    for (k = 0; k < height; ++k) {
        n += tt_bb_popcount32(((uint32_t)shape_rows[k] << left) & rows[top + k]);
    }
    return n;
}

/* Shape cells within Chebyshev distance 1 of (sr, sc), optionally restricted to `filter_rows`. */
static inline int32_t tt_bb_hits_around(
    const uint8_t  *shape_rows,
    int32_t         height,
    int32_t         top,
    int32_t         left,
    int32_t         sr,
    int32_t         sc,
    const uint32_t *filter_rows
) {
    uint32_t nb = tt_bb_nb3_mask(sc);
    int32_t r, n = 0;
    for (r = sr - 1; r <= sr + 1; ++r) {
        int32_t k = r - top;
        if (k >= 0 && k < height) {
            uint32_t m = ((uint32_t)shape_rows[k] << left) & nb;
            if (filter_rows != NULL) {
                m &= filter_rows[r];
            }
            n += tt_bb_popcount32(m);
        }
    }
    return n;
}

#ifdef __cplusplus
}
#endif

#endif /* TABLETURF_BITBOARD_H */
