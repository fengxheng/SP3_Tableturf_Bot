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
 * V3.4 (Phase 2) Reentrant Determinized Rollout Batch API (zero mutable globals).
 */
TT_API size_t Tableturf_AI_RolloutScratchSize(void);
TT_API size_t Tableturf_AI_RolloutStatsSize(void);
TT_API uint8_t Tableturf_AI_ResolveRolloutMode(uint8_t requested_mode);

TT_API uint32_t Tableturf_AI_DeriveRolloutSeed(
    const TableturfStatePacket_t *state,
    const AI_MatchContext_t     *ctx
);

TT_API void Tableturf_AI_PlanRolloutHalving(
    uint16_t  rollout_budget,
    int32_t   cand_count,
    uint8_t   halving_keep_k,
    uint32_t *out_stage1_per_cand,
    int32_t  *out_keep_k,
    uint32_t *out_stage2_per_cand
);

TT_API int32_t Tableturf_AI_PrepareRolloutCandidates(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t     *weights,
    const AI_MatchContext_t      *ctx,
    AI_Decision_t                *out_cands,
    int32_t                       max_cands
);

TT_API void Tableturf_AI_RunRolloutBatch(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t     *weights,
    const AI_MatchContext_t      *ctx,
    const AI_Decision_t          *cands,
    int32_t                       cand_count,
    void                         *scratch,
    uint32_t                      seed_start,
    uint32_t                      rollouts_per_cand,
    TT_RolloutStats_t            *out_stats
);

TT_API void Tableturf_AI_RunRolloutBatchProfiled(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t     *weights,
    const AI_MatchContext_t      *ctx,
    const AI_Decision_t          *cands,
    int32_t                       cand_count,
    void                         *scratch,
    uint32_t                      seed_start,
    uint32_t                      rollouts_per_cand,
    TT_RolloutStats_t            *out_stats,
    TT_RolloutProfileCounters_t  *out_profile
);

TT_API void Tableturf_AI_MergeRolloutStats(
    TT_RolloutStats_t       *dst,
    const TT_RolloutStats_t *src
);

TT_API int32_t Tableturf_AI_ScoreRolloutStats(
    const TT_RolloutStats_t *stats,
    int32_t                  prior_score,
    int32_t                  best_prior_score,
    uint8_t                  enemy_mode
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
