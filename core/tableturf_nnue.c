/**
 * @file tableturf_nnue.c
 * @brief STM32F407 Flash-resident quantized L3-NNUE inference kernel (zero malloc, zero BSS).
 */

#include "tableturf_nnue.h"
#include "nnue_weights.h"

#include <stddef.h>

static inline int16_t tt_nnue_clipped_relu(int32_t acc) {
    int32_t q;
    if (acc <= 0) {
        return 0;
    }
    q = acc / TT_NNUE_Q_SCALE;
    if (q > 127) {
        q = 127;
    }
    return (int16_t)q;
}

TT_API int32_t Tableturf_NNUE_EvaluateFeatures(
    const int16_t features[TT_NNUE_INPUT_DIM],
    uint8_t       turn_left
) {
    int16_t h1[TT_NNUE_H1];
    int16_t h2[TT_NNUE_H2];
    int32_t out[TT_NNUE_BUCKETS];
    int32_t pw0 = 0, pw1 = 0, pw2 = 0;
    int32_t blended, score;
    int32_t i, j;

    if (features == NULL) {
        return 0;
    }

    /* Layer 1: Linear(64 -> 64) + ClippedReLU[0, 127] */
    for (i = 0; i < TT_NNUE_H1; ++i) {
        int32_t acc = g_nnue_b1[i];
        const int8_t *w_row = g_nnue_w1[i];
        for (j = 0; j < TT_NNUE_INPUT_DIM; ++j) {
            acc += (int32_t)w_row[j] * (int32_t)features[j];
        }
        h1[i] = tt_nnue_clipped_relu(acc);
    }

    /* Layer 2: Linear(64 -> 32) + ClippedReLU[0, 127] */
    for (i = 0; i < TT_NNUE_H2; ++i) {
        int32_t acc = g_nnue_b2[i];
        const int8_t *w_row = g_nnue_w2[i];
        for (j = 0; j < TT_NNUE_H1; ++j) {
            acc += (int32_t)w_row[j] * (int32_t)h1[j];
        }
        h2[i] = tt_nnue_clipped_relu(acc);
    }

    /* Layer 3: Linear(32 -> 3) phase heads */
    for (i = 0; i < TT_NNUE_BUCKETS; ++i) {
        int32_t acc = g_nnue_b3[i];
        const int8_t *w_row = g_nnue_w3[i];
        for (j = 0; j < TT_NNUE_H2; ++j) {
            acc += (int32_t)w_row[j] * (int32_t)h2[j];
        }
        out[i] = acc;
    }

    /* Smooth phase blend summing to 16 */
    if (turn_left >= 10u) {
        pw0 = 16;
    } else if (turn_left == 9u) {
        pw0 = 12;
        pw1 = 4;
    } else if (turn_left == 8u) {
        pw0 = 8;
        pw1 = 8;
    } else if (turn_left == 7u) {
        pw0 = 4;
        pw1 = 12;
    } else if (turn_left == 6u) {
        pw1 = 16;
    } else if (turn_left == 5u) {
        pw1 = 12;
        pw2 = 4;
    } else if (turn_left == 4u) {
        pw1 = 8;
        pw2 = 8;
    } else if (turn_left == 3u) {
        pw1 = 4;
        pw2 = 12;
    } else {
        pw2 = 16;
    }

    blended = (pw0 * out[0] + pw1 * out[1] + pw2 * out[2]) / 16;
    if (blended > 32768) {
        return 4000;
    }
    if (blended < -32768) {
        return -4000;
    }
    score = (blended * 250) / 1024;
    if (score > 4000) {
        score = 4000;
    } else if (score < -4000) {
        score = -4000;
    }
    return score;
}
