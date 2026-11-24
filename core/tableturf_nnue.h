/**
 * @file tableturf_nnue.h
 * @brief Pure C99 fixed-point L3-NNUE quantized value evaluator for STM32F407 & PC (V3.0).
 */

#ifndef TABLETURF_NNUE_H
#define TABLETURF_NNUE_H

#include "tableturf_types.h"

#define TT_NNUE_INPUT_DIM 64
#define TT_NNUE_H1        64
#define TT_NNUE_H2        32
#define TT_NNUE_BUCKETS   3
#define TT_NNUE_Q_SCALE   64

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Evaluate pre-extracted 64-dim NNUE features (range [-127, 127]) with smooth
 * turn-phase bucket blending. Returns fixed-point centipawn score in [-4000, +4000].
 */
TT_API int32_t Tableturf_NNUE_EvaluateFeatures(
    const int16_t features[TT_NNUE_INPUT_DIM],
    uint8_t       turn_left
);

/**
 * Extract the 64-dim map-invariant, 180-deg-mirror-symmetric NNUE feature vector
 * directly from a 1016B state packet into `out_features`.
 */
TT_API void Tableturf_NNUE_ExtractFeatures(
    const TableturfStatePacket_t *state,
    int16_t                       out_features[TT_NNUE_INPUT_DIM]
);

/** Convenience wrapper: extract NNUE features and evaluate a state packet. */
TT_API int32_t Tableturf_NNUE_EvaluateState(
    const TableturfStatePacket_t *state
);

#ifdef __cplusplus
}
#endif

#endif /* TABLETURF_NNUE_H */
