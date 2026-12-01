/**
 * @file tableturf_ai.h
 * @brief Platform-independent C99 Tableturf Battle decision engine (V2-03 spec).
 */

#ifndef TABLETURF_AI_H
#define TABLETURF_AI_H

#include "tableturf_types.h"
#include "tableturf_nnue.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Default Flash-resident weight configuration (used when weights == NULL). */
extern const AI_WeightsConfig_t g_default_ai_weights;

/** Return pointer to the built-in default weight configuration. */
TT_API const AI_WeightsConfig_t *Tableturf_AI_GetDefaultWeights(void);

/**
 * Compute the best move (or Pass / Mulligan decision) for the given state packet.
 * If weights == NULL, automatically falls back to g_default_ai_weights.
 */
TT_API AI_Decision_t Tableturf_AI_ComputeBestMove(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t     *weights
);

/**
 * Compute up to max_moves top-ranked placement moves (after 2-Ply refinement)
 * for PC visualization and weight tuning (V2-03 §5.2).
 *
 * @return Number of moves written to out_moves (0 if no legal placements exist).
 */
TT_API int32_t Tableturf_AI_ComputeTopMoves(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t     *weights,
    AI_Decision_t                *out_moves,
    int32_t                       max_moves
);

/**
 * V3.3 Context-Aware Extensions. ctx == NULL (and feature_flags == 0) resolve to
 * UNKNOWN_PASSERBY + TT_FEAT_PHASE1_DEFAULT, i.e. V3.3 behavior, not V3.2; use the
 * frozen V3.2 DLL for V3.2 baselines.
 */
TT_API size_t Tableturf_AI_MatchContextSize(void);
TT_API void   Tableturf_AI_InitMatchContext(AI_MatchContext_t *ctx);
TT_API const TT_RomCard_t *Tableturf_AI_GetRomCard(uint16_t card_idx);
TT_API const TT_RomNpc_t  *Tableturf_AI_GetRomNpc(uint8_t npc_idx);
TT_API uint32_t Tableturf_AI_GetRomCatalogCrc32(void);

TT_API AI_Decision_t Tableturf_AI_ComputeBestMoveEx(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t     *weights,
    const AI_MatchContext_t      *ctx
);

TT_API int32_t Tableturf_AI_ComputeTopMovesEx(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t     *weights,
    const AI_MatchContext_t      *ctx,
    AI_Decision_t                *out_moves,
    int32_t                       max_moves
);

/**
 * Check whether placing card (slot, rotation, use_sp) at (anchor_row, anchor_col)
 * is legal on the given state packet. Exposed for unit tests & simulator reuse.
 */
TT_API bool Tableturf_AI_IsPlacementLegal(
    const TableturfStatePacket_t *state,
    uint8_t                       card_slot,
    uint8_t                       rotation,
    uint8_t                       use_sp,
    int8_t                        anchor_row,
    int8_t                        anchor_col
);

#ifdef __cplusplus
}
#endif

#endif /* TABLETURF_AI_H */
