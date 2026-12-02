/**
 * @file tableturf_rollout.c
 * @brief Pure C99, zero-malloc, zero-mutable-global reentrant Determinized Rollout engine (V3.4).
 *
 * All working state resides strictly in the caller-supplied TT_RolloutScratch_t buffer
 * (0 B static .bss), enabling bit-identical 1-thread STM32/PC execution and N-thread
 * PC seed-sharded concurrent execution.
 */

#define TT_DEFINE_ROLLOUT_OPS
#include "tableturf_rollout_ops.h"

#include <string.h>

/* -------------------------------------------------------------------------- */
/* Deterministic PRNG, Hash & Pure-Integer Sigmoid ROM Tables (0 B .bss)      */
/* -------------------------------------------------------------------------- */

static uint32_t tt_ro_hash32(uint32_t x) {
    x ^= x >> 16;
    x *= UINT32_C(0x7FEB352D);
    x ^= x >> 15;
    x *= UINT32_C(0x846CA68B);
    x ^= x >> 16;
    return (x == 0u) ? UINT32_C(0x9E3779B9) : x;
}

static uint32_t tt_ro_xorshift32(uint32_t *state) {
    uint32_t x = *state;
    if (x == 0u) {
        x = UINT32_C(0x6D2B79F5);
    }
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static uint32_t tt_ro_rand_range(uint32_t *rng, uint32_t bound) {
    if (bound <= 1u) {
        return 0u;
    }
    return tt_ro_xorshift32(rng) % bound;
}

static uint32_t tt_ro_fnv1a_byte(uint32_t h, uint8_t b) {
    h ^= (uint32_t)b;
    h *= UINT32_C(16777619);
    return h;
}

static int32_t tt_ro_cp_to_win_permille(int32_t cp) {
    static const int16_t kSigPts[17] = {
        18, 29, 47, 76, 119, 182, 269, 378, 500, 622, 731, 818, 881, 924, 953, 971, 982
    };
    int32_t shifted, idx, rem, lo, hi;
    if (cp <= -4000) return (int32_t)kSigPts[0];
    if (cp >= 4000) return (int32_t)kSigPts[16];
    shifted = cp + 4000; /* [0, 8000] */
    idx = shifted / 500; /* [0, 15] */
    rem = shifted % 500;
    if (idx >= 16) return (int32_t)kSigPts[16];
    lo = (int32_t)kSigPts[idx];
    hi = (int32_t)kSigPts[idx + 1];
    return lo + ((hi - lo) * rem) / 500;
}

static inline int16_t tt_ro_clamp_i16(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return (int16_t)lo;
    if (v > hi) return (int16_t)hi;
    return (int16_t)v;
}

/* -------------------------------------------------------------------------- */
/* Reentrant NNUE Leaf Evaluation (via Single Source of Truth in ai.c)        */
/* -------------------------------------------------------------------------- */

static void tt_ro_sim_card_to_hand(
    const TT_SimCard_t *scard,
    HandCardInfo_t *out_hc
) {
    uint8_t ci;
    memset(out_hc, 0, sizeof(*out_hc));
    if (scard == NULL || !scard->valid || scard->rot_count == 0u) {
        return;
    }
    out_hc->valid = 1u;
    out_hc->sp_cost = scard->sp_cost;
    out_hc->cell_count = scard->cell_count;
    /* Note: rots[0] is one of the 4 rotations; canonical/playability checks are rotation-invariant */
    for (ci = 0u; ci < scard->rots[0].count; ++ci) {
        uint8_t pack = scard->rots[0].rc_pack[ci];
        int32_t r = (int32_t)(pack >> 3);
        int32_t c = (int32_t)(pack & 7u);
        out_hc->grid[r][c] = ((scard->rots[0].sp_mask & (UINT32_C(1) << ci)) != 0u)
                                 ? (uint8_t)CARD_CELL_SPECIAL
                                 : (uint8_t)CARD_CELL_NORMAL;
    }
}

static int32_t tt_ro_eval_nnue_leaf(
    struct TT_RolloutScratch *sc,
    const uint8_t my_hand_idx[TT_HAND_CARD_COUNT],
    const uint8_t *my_draw_order,
    int32_t my_draw_ptr,
    int32_t my_draw_cnt,
    uint8_t turn_left,
    uint8_t my_sp,
    uint8_t en_sp
) {
    HandCardInfo_t leaf_hand[TT_HAND_CARD_COUNT];
    DeckSummary_t dsum;
    int32_t i;
    uint8_t has1 = 0u, has2 = 0u, rem_big = 0u;

    for (i = 0; i < TT_HAND_CARD_COUNT; ++i) {
        uint8_t idx = my_hand_idx[i];
        const TT_SimCard_t *card =
            (idx < TT_SIM_ROSTER_SIZE && sc->my_roster[idx].valid) ? &sc->my_roster[idx] : NULL;
        tt_ro_sim_card_to_hand(card, &leaf_hand[i]);
    }
    for (i = my_draw_ptr; i < my_draw_cnt; ++i) {
        uint8_t idx = my_draw_order[i];
        if (idx < TT_SIM_ROSTER_SIZE && sc->my_roster[idx].valid) {
            uint8_t cc = sc->my_roster[idx].cell_count;
            if (cc == 1u) has1 = 1u;
            if (cc == 2u) has2 = 1u;
            if (cc >= 10u) rem_big++;
        }
    }
    dsum.has_1cell_card = has1;
    dsum.has_2cell_card = has2;
    dsum.rem_big_cards = rem_big;
    dsum.enemy_sp = en_sp;

    return tt_ai_eval_nnue_board_reentrant(
        sc->sim_board.cells,
        leaf_hand,
        &dsum,
        turn_left,
        my_sp,
        en_sp,
        0u,
        sc->dist_my,
        sc->dist_en,
        sc->bfs_q
    );
}

/* -------------------------------------------------------------------------- */
/* Determinized Deck Partitioning & World Sampling                            */
/* -------------------------------------------------------------------------- */

static void tt_ro_build_tiers(struct TT_RolloutScratch *sc) {
    uint16_t counts[TT_SIM_NUM_TIERS] = { 0u, 0u, 0u, 0u };
    uint16_t curs[TT_SIM_NUM_TIERS];
    uint16_t i;

    for (i = 0u; i < TT_ROM_CARD_COUNT; ++i) {
        const TT_RomCard_t *rc = Tableturf_AI_GetRomCard(i);
        int32_t t;
        if (rc->sp_pos == TT_ROM_NO_SP_POS) {
            t = 3;
        } else if (rc->cell_count <= 5u) {
            t = 0;
        } else if (rc->cell_count <= 10u) {
            t = 1;
        } else {
            t = 2;
        }
        counts[t]++;
    }

    sc->tier_start[0] = 0u;
    sc->tier_count[0] = counts[0];
    curs[0] = 0u;
    for (i = 1u; i < TT_SIM_NUM_TIERS; ++i) {
        sc->tier_start[i] = (uint16_t)(sc->tier_start[i - 1u] + counts[i - 1u]);
        sc->tier_count[i] = counts[i];
        curs[i] = sc->tier_start[i];
    }

    for (i = 0u; i < TT_ROM_CARD_COUNT; ++i) {
        const TT_RomCard_t *rc = Tableturf_AI_GetRomCard(i);
        int32_t t;
        if (rc->sp_pos == TT_ROM_NO_SP_POS) {
            t = 3;
        } else if (rc->cell_count <= 5u) {
            t = 0;
        } else if (rc->cell_count <= 10u) {
            t = 1;
        } else {
            t = 2;
        }
        sc->tier_ids[curs[t]++] = i;
    }
}

static uint16_t tt_ro_sample_unused_from_tier(
    const struct TT_RolloutScratch *sc,
    int32_t tier,
    uint8_t used_bits[34],
    uint32_t *rng
) {
    uint16_t start = sc->tier_start[tier];
    uint16_t cnt = sc->tier_count[tier];
    uint16_t k;
    if (cnt > 0u) {
        uint16_t off = (uint16_t)tt_ro_rand_range(rng, cnt);
        for (k = 0u; k < cnt; ++k) {
            uint16_t cid = sc->tier_ids[start + ((off + k) % cnt)];
            if ((used_bits[cid >> 3] & (uint8_t)(1u << (cid & 7u))) == 0u) {
                used_bits[cid >> 3] |= (uint8_t)(1u << (cid & 7u));
                return cid;
            }
        }
    }
    for (k = 0u; k < TT_ROM_CARD_COUNT; ++k) {
        uint16_t cid = (uint16_t)((k + tt_ro_rand_range(rng, TT_ROM_CARD_COUNT)) % TT_ROM_CARD_COUNT);
        if ((used_bits[cid >> 3] & (uint8_t)(1u << (cid & 7u))) == 0u) {
            used_bits[cid >> 3] |= (uint8_t)(1u << (cid & 7u));
            return cid;
        }
    }
    return 0u;
}

static void tt_ro_shuffle_u8(uint8_t *arr, int32_t n, uint32_t *rng) {
    int32_t i;
    for (i = n - 1; i > 0; --i) {
        int32_t j = (int32_t)tt_ro_rand_range(rng, (uint32_t)(i + 1));
        uint8_t tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

static void tt_ro_sample_passerby_deck(
    struct TT_RolloutScratch *sc,
    const AI_EnemyDeckBelief_t *eb,
    bool is_compact,
    int32_t need_cards,
    uint32_t *rng
) {
    int32_t n_micro, n_mid, n_heavy, n_nosp;
    uint16_t picked[TT_SIM_ROSTER_SIZE];
    uint8_t used_bits[34];
    int32_t p = 0, i;

    if (is_compact) {
        n_micro = 5;
        n_mid = 7;
        n_heavy = 3;
        n_nosp = 0;
    } else {
        n_micro = 3;
        n_mid = 7;
        n_heavy = 4;
        n_nosp = 1;
    }

    if (eb->obs_turns >= 2u) {
        if (eb->obs_heavy_12c_cnt >= 2u || eb->obs_avg_cells_x10 >= 105u) {
            int32_t shift = (n_micro >= 2) ? 2 : n_micro;
            n_micro -= shift;
            n_heavy += shift;
        } else if (eb->obs_micro_5c_cnt >= 2u || eb->obs_avg_cells_x10 <= 70u) {
            int32_t shift = (n_heavy >= 2) ? 2 : n_heavy;
            n_heavy -= shift;
            n_micro += shift;
        }
    }
    if (eb->obs_nosp_3sp_cnt >= 1u && n_nosp < 2) {
        if (n_mid > 1) {
            n_mid--;
            n_nosp++;
        }
    }

    memset(used_bits, 0, sizeof(used_bits));
    for (i = 0; i < n_micro && p < TT_SIM_ROSTER_SIZE; ++i) {
        picked[p++] = tt_ro_sample_unused_from_tier(sc, 0, used_bits, rng);
    }
    for (i = 0; i < n_mid && p < TT_SIM_ROSTER_SIZE; ++i) {
        picked[p++] = tt_ro_sample_unused_from_tier(sc, 1, used_bits, rng);
    }
    for (i = 0; i < n_heavy && p < TT_SIM_ROSTER_SIZE; ++i) {
        picked[p++] = tt_ro_sample_unused_from_tier(sc, 2, used_bits, rng);
    }
    for (i = 0; i < n_nosp && p < TT_SIM_ROSTER_SIZE; ++i) {
        picked[p++] = tt_ro_sample_unused_from_tier(sc, 3, used_bits, rng);
    }
    while (p < TT_SIM_ROSTER_SIZE) {
        picked[p++] = tt_ro_sample_unused_from_tier(sc, 1, used_bits, rng);
    }

    /* Fisher-Yates shuffle 15 cards so hand + draw pile are uniform across all tiers */
    for (i = TT_SIM_ROSTER_SIZE - 1; i > 0; --i) {
        int32_t j = (int32_t)tt_ro_rand_range(rng, (uint32_t)(i + 1));
        uint16_t tmp = picked[i];
        picked[i] = picked[j];
        picked[j] = tmp;
    }

    if (need_cards > TT_SIM_ROSTER_SIZE) {
        need_cards = TT_SIM_ROSTER_SIZE;
    }
    for (i = 0; i < need_cards; ++i) {
        tt_sim_card_from_rom(Tableturf_AI_GetRomCard(picked[i]), &sc->en_roster[i]);
    }
    for (; i < TT_SIM_ROSTER_SIZE; ++i) {
        sc->en_roster[i].valid = 0u;
    }
}

static void tt_ro_stats_record(
    TT_RolloutStats_t *st,
    int32_t diff,
    int32_t value_permille
) {
    uint32_t n = st->games_run;
    int32_t k = (n < (uint32_t)TT_ROLLOUT_WORST_CAP) ? (int32_t)n : TT_ROLLOUT_WORST_CAP;
    int16_t clipped_diff = tt_ro_clamp_i16(diff, -32000, 32000);
    int32_t pos;

    if (k < TT_ROLLOUT_WORST_CAP) {
        pos = k;
        while (pos > 0 && st->worst_diffs[pos - 1] > clipped_diff) {
            st->worst_diffs[pos] = st->worst_diffs[pos - 1];
            pos--;
        }
        st->worst_diffs[pos] = clipped_diff;
    } else if (clipped_diff < st->worst_diffs[TT_ROLLOUT_WORST_CAP - 1]) {
        pos = TT_ROLLOUT_WORST_CAP - 1;
        while (pos > 0 && st->worst_diffs[pos - 1] > clipped_diff) {
            st->worst_diffs[pos] = st->worst_diffs[pos - 1];
            pos--;
        }
        st->worst_diffs[pos] = clipped_diff;
    }

    st->games_run++;
    if (diff > 0) {
        st->wins++;
    } else if (diff == 0) {
        st->draws++;
    }
    st->diff_sum += (int64_t)diff;
    st->value_sum += (int64_t)value_permille;
}

TT_API uint8_t Tableturf_AI_ResolveRolloutMode(uint8_t requested_mode) {
    if (requested_mode == (uint8_t)TT_ROLLOUT_MODE_DEFAULT) {
        return (uint8_t)TT_ROLLOUT_MODE_ALL_NNUE_D4;
    }
    if (requested_mode > (uint8_t)TT_ROLLOUT_MODE_ALL_NNUE_D3) {
        return (uint8_t)TT_ROLLOUT_MODE_ALL_NNUE_D4;
    }
    return requested_mode;
}

/* -------------------------------------------------------------------------- */
/* Public C99 Rollout Batch API                                               */
/* -------------------------------------------------------------------------- */

TT_API size_t Tableturf_AI_RolloutScratchSize(void) {
    return sizeof(struct TT_RolloutScratch);
}

TT_API size_t Tableturf_AI_RolloutStatsSize(void) {
    return sizeof(TT_RolloutStats_t);
}

TT_API uint32_t Tableturf_AI_DeriveRolloutSeed(
    const TableturfStatePacket_t *state,
    const AI_MatchContext_t *ctx
) {
    uint32_t h = UINT32_C(2166136261);
    int32_t s, r, c;

    if (ctx != NULL && ctx->struct_size == (uint32_t)sizeof(AI_MatchContext_t) &&
        ctx->budget.rng_seed != 0u) {
        uint32_t rs = ctx->budget.rng_seed;
        h ^= rs;
        h *= UINT32_C(16777619);
    }
    if (state == NULL) {
        return tt_ro_hash32(h);
    }

    h = tt_ro_fnv1a_byte(h, state->game_phase);
    h = tt_ro_fnv1a_byte(h, state->turn_left);
    h = tt_ro_fnv1a_byte(h, state->my_sp);
    h = tt_ro_fnv1a_byte(h, state->deck_info.enemy_sp);
    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        h = tt_ro_fnv1a_byte(h, state->hand[s].valid);
        h = tt_ro_fnv1a_byte(h, state->hand[s].sp_cost);
        h = tt_ro_fnv1a_byte(h, state->hand[s].cell_count);
        for (r = 0; r < TT_CARD_GRID_SIZE; ++r) {
            for (c = 0; c < TT_CARD_GRID_SIZE; ++c) {
                if (state->hand[s].grid[r][c] != (uint8_t)CARD_CELL_EMPTY) {
                    h = tt_ro_fnv1a_byte(h, (uint8_t)((r << 3) | c));
                    h = tt_ro_fnv1a_byte(h, state->hand[s].grid[r][c]);
                }
            }
        }
    }
    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            uint8_t v = state->board[r][c];
            if (v != (uint8_t)CELL_WALL) {
                h = tt_ro_fnv1a_byte(h, v);
            }
        }
    }
    return tt_ro_hash32(h);
}

TT_API void Tableturf_AI_PlanRolloutHalving(
    uint16_t rollout_budget,
    int32_t cand_count,
    uint8_t halving_keep_k,
    uint32_t *out_stage1_per_cand,
    int32_t *out_keep_k,
    uint32_t *out_stage2_per_cand
) {
    int32_t keep_k;
    uint32_t s1_budget, s1_per, rem_budget, s2_per;

    if (out_stage1_per_cand == NULL || out_keep_k == NULL || out_stage2_per_cand == NULL) {
        return;
    }
    if (rollout_budget == 0u || cand_count <= 0) {
        *out_stage1_per_cand = 0u;
        *out_keep_k = 0;
        *out_stage2_per_cand = 0u;
        return;
    }
    if (cand_count == 1) {
        *out_stage1_per_cand = 0u;
        *out_keep_k = 1;
        *out_stage2_per_cand = 0u;
        return;
    }

    keep_k = (halving_keep_k > 0u) ? (int32_t)halving_keep_k : 4;
    if (keep_k >= cand_count) {
        s1_per = (uint32_t)rollout_budget / (uint32_t)cand_count;
        if (s1_per == 0u) s1_per = 1u;
        *out_stage1_per_cand = s1_per;
        *out_keep_k = cand_count;
        *out_stage2_per_cand = 0u;
        return;
    }

    s1_budget = ((uint32_t)rollout_budget + 3u) / 4u;
    s1_per = s1_budget / (uint32_t)cand_count;
    if (s1_per == 0u) s1_per = 1u;
    if (s1_per * (uint32_t)cand_count >= (uint32_t)rollout_budget) {
        rem_budget = 0u;
    } else {
        rem_budget = (uint32_t)rollout_budget - s1_per * (uint32_t)cand_count;
    }
    s2_per = rem_budget / (uint32_t)keep_k;

    *out_stage1_per_cand = s1_per;
    *out_keep_k = keep_k;
    *out_stage2_per_cand = s2_per;
}

TT_API void Tableturf_AI_MergeRolloutStats(
    TT_RolloutStats_t *dst,
    const TT_RolloutStats_t *src
) {
    int16_t merged[TT_ROLLOUT_WORST_CAP];
    int32_t na, nb, ia = 0, ib = 0, out_n = 0;

    if (dst == NULL || src == NULL || src->games_run == 0u) {
        return;
    }
    if (dst->games_run == 0u) {
        *dst = *src;
        return;
    }

    na = (dst->games_run < (uint32_t)TT_ROLLOUT_WORST_CAP)
             ? (int32_t)dst->games_run
             : TT_ROLLOUT_WORST_CAP;
    nb = (src->games_run < (uint32_t)TT_ROLLOUT_WORST_CAP)
             ? (int32_t)src->games_run
             : TT_ROLLOUT_WORST_CAP;

    while (out_n < TT_ROLLOUT_WORST_CAP && (ia < na || ib < nb)) {
        if (ib >= nb || (ia < na && dst->worst_diffs[ia] <= src->worst_diffs[ib])) {
            merged[out_n++] = dst->worst_diffs[ia++];
        } else {
            merged[out_n++] = src->worst_diffs[ib++];
        }
    }

    dst->games_run += src->games_run;
    dst->wins += src->wins;
    dst->draws += src->draws;
    dst->diff_sum += src->diff_sum;
    dst->value_sum += src->value_sum;
    memset(dst->worst_diffs, 0, sizeof(dst->worst_diffs));
    if (out_n > 0) {
        memcpy(dst->worst_diffs, merged, (size_t)out_n * sizeof(int16_t));
    }
}

TT_API int32_t Tableturf_AI_ScoreRolloutStats(
    const TT_RolloutStats_t *stats,
    int32_t prior_score,
    int32_t best_prior_score,
    uint8_t enemy_mode
) {
    uint32_t games;
    int64_t win_pts;
    int64_t avg_diff_x100;
    int32_t cvar_n;
    int64_t cvar_sum = 0;
    int64_t cvar_x100;
    int64_t w_cvar;
    int32_t prior_diff;
    int32_t prior_tie;
    int64_t total;
    int32_t i;

    if (stats == NULL || stats->games_run == 0u) {
        return prior_score;
    }

    games = stats->games_run;
    win_pts = (stats->value_sum * 10) / (int64_t)games; /* [0..10000] */
    avg_diff_x100 = (stats->diff_sum * 100) / (int64_t)games;

    cvar_n = ((int32_t)games + 4) / 5;
    if (cvar_n < 1) cvar_n = 1;
    if (cvar_n > TT_ROLLOUT_WORST_CAP) cvar_n = TT_ROLLOUT_WORST_CAP;
    for (i = 0; i < cvar_n; ++i) {
        cvar_sum += (int64_t)stats->worst_diffs[i];
    }
    cvar_x100 = (cvar_sum * 100) / (int64_t)cvar_n;

    w_cvar = (enemy_mode == (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY) ? 25 : 15;
    prior_diff = prior_score - best_prior_score;
    if (prior_diff > 0) prior_diff = 0;
    if (prior_diff < -2500) prior_diff = -2500;
    prior_tie = (prior_diff * 40) / 100; /* Bayesian V3.3 prior anchor: [-1000..0] */

    total = win_pts + (avg_diff_x100 * 15) / 100 + (cvar_x100 * w_cvar) / 100 + (int64_t)prior_tie;
    if (total > 2147483000) total = 2147483000;
    if (total < -2147483000) total = -2147483000;
    return (int32_t)total;
}

TT_API void Tableturf_AI_RunRolloutBatchProfiled(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights,
    const AI_MatchContext_t *ctx,
    const AI_Decision_t *cands,
    int32_t cand_count,
    void *scratch_void,
    uint32_t seed_start,
    uint32_t rollouts_per_cand,
    TT_RolloutStats_t *out_stats,
    TT_RolloutProfileCounters_t *out_profile
) {
    struct TT_RolloutScratch *sc = (struct TT_RolloutScratch *)scratch_void;
    AI_MatchContext_t local_ctx;
    uint8_t root_en_sp, turn_left, mode, en_style;
    bool fixed_my_deck = false;
    bool fixed_en_deck = false;
    bool is_compact;
    const uint16_t *fixed_en_ids = NULL;
    uint8_t my_draw_base[TT_SIM_ROSTER_SIZE];
    int32_t my_draw_cnt = 0;
    int32_t synth_need_my = 0;
    int32_t synth_big_target = 0;
    uint8_t en_avail_base[TT_SIM_ROSTER_SIZE];
    int32_t en_avail_cnt = 0;
    int32_t stop_turn = 0;
    uint8_t en_act_cnt;
    uint32_t r;
    int32_t c, i;

    (void)weights;

    if (out_stats != NULL && cand_count > 0) {
        memset(out_stats, 0, (size_t)cand_count * sizeof(TT_RolloutStats_t));
    }
    if (out_profile != NULL) {
        memset(out_profile, 0, sizeof(*out_profile));
    }
    if (state == NULL || cands == NULL || cand_count <= 0 || cand_count > TT_ROLLOUT_MAX_CANDS ||
        sc == NULL || rollouts_per_cand == 0u || out_stats == NULL) {
        return;
    }

    if (ctx != NULL && ctx->struct_size == (uint32_t)sizeof(AI_MatchContext_t)) {
        local_ctx = *ctx;
    } else {
        Tableturf_AI_InitMatchContext(&local_ctx);
    }

    turn_left = (state->turn_left >= 1u && state->turn_left <= 12u) ? state->turn_left : 1u;
    mode = Tableturf_AI_ResolveRolloutMode(local_ctx.budget.reserved_mode);
    if (mode == (uint8_t)TT_ROLLOUT_MODE_ALL_NNUE_D4) {
        if (turn_left >= 5u) {
            stop_turn = (int32_t)turn_left - 4;
        }
    } else if (mode == (uint8_t)TT_ROLLOUT_MODE_ALL_NNUE_D3) {
        if (turn_left >= 4u) {
            stop_turn = (int32_t)turn_left - 3;
        }
    } else if (turn_left >= 9u) {
        if (mode == (uint8_t)TT_ROLLOUT_MODE_EARLY_NNUE_D4) {
            stop_turn = (int32_t)turn_left - 4;
        } else if (mode == (uint8_t)TT_ROLLOUT_MODE_EARLY_NNUE_D3) {
            stop_turn = (int32_t)turn_left - 3;
        }
    }
    if (stop_turn < 0) {
        stop_turn = 0;
    }

    /* 1. Initialize root board & pre-build root candidate rotations (exact un-deduplicated rot) */
    en_act_cnt = tt_sim_board_init_from_packet(&sc->root_board, state);
    is_compact = (sc->root_board.playable_cells >= 64u && sc->root_board.playable_cells <= 145u);
    if (state->deck_info.enemy_sp != TT_DECK_UNKNOWN && state->deck_info.enemy_sp <= 30u) {
        root_en_sp = state->deck_info.enemy_sp;
    } else if (turn_left >= 11u) {
        root_en_sp = 0u;
    } else {
        root_en_sp = (en_act_cnt <= 5u) ? en_act_cnt : 5u;
    }

    for (i = 0; i < TT_HAND_CARD_COUNT; ++i) {
        tt_sim_card_from_hand(&state->hand[i], &sc->my_roster[i]);
    }
    for (i = TT_HAND_CARD_COUNT; i < TT_SIM_ROSTER_SIZE; ++i) {
        sc->my_roster[i].valid = 0u;
    }
    for (c = 0; c < cand_count; ++c) {
        if (cands[c].action_type == (uint8_t)AI_ACTION_PLACE &&
            cands[c].card_slot < TT_HAND_CARD_COUNT &&
            state->hand[cands[c].card_slot].valid) {
            tt_sim_build_single_rot_from_grid(
                state->hand[cands[c].card_slot].grid,
                cands[c].rotation & 3u,
                &sc->root_cand_rots[c]
            );
        } else {
            memset(&sc->root_cand_rots[c], 0, sizeof(sc->root_cand_rots[c]));
        }
    }
    memset(sc->clash_mark, 0, sizeof(sc->clash_mark));

    tt_ro_build_tiers(sc);

    /* 2. Build fixed remaining own deck cards (slots 4..14) when known */
    fixed_my_deck = (local_ctx.own_deck.valid != 0u);
    if (fixed_my_deck) {
        uint16_t seen = (uint16_t)(local_ctx.own_deck.played_mask | local_ctx.own_deck.hand_mask);
        for (i = 0; i < TT_SIM_ROSTER_SIZE && (TT_HAND_CARD_COUNT + my_draw_cnt) < TT_SIM_ROSTER_SIZE; ++i) {
            if ((seen & (uint16_t)(1u << i)) == 0u &&
                local_ctx.own_deck.card_indices[i] < TT_ROM_CARD_COUNT) {
                int32_t slot_idx = TT_HAND_CARD_COUNT + my_draw_cnt;
                tt_sim_card_from_rom(
                    Tableturf_AI_GetRomCard(local_ctx.own_deck.card_indices[i]),
                    &sc->my_roster[slot_idx]
                );
                my_draw_base[my_draw_cnt++] = (uint8_t)slot_idx;
            }
        }
    } else {
        synth_need_my = (turn_left > 1u) ? (int32_t)turn_left - 1 : 0;
        if (synth_need_my > 11) synth_need_my = 11;
        synth_big_target = (state->deck_info.rem_big_cards != TT_DECK_UNKNOWN)
                               ? (int32_t)state->deck_info.rem_big_cards
                               : (synth_need_my / 3);
    }

    /* 3. Determine opponent deck mode (known ROM roster vs per-world Passerby sampling) */
    en_style = local_ctx.enemy_belief.ai_style_prior;
    if (local_ctx.enemy_belief.mode == (uint8_t)AI_ENEMY_MODE_MIRROR &&
        local_ctx.own_deck.valid != 0u) {
        fixed_en_ids = local_ctx.own_deck.card_indices;
        fixed_en_deck = true;
    } else if (local_ctx.enemy_belief.mode == (uint8_t)AI_ENEMY_MODE_OFFICIAL_NPC &&
               local_ctx.enemy_belief.official_npc_idx < TT_ROM_NPC_COUNT) {
        const TT_RomNpc_t *npc = Tableturf_AI_GetRomNpc(local_ctx.enemy_belief.official_npc_idx);
        if (local_ctx.enemy_belief.official_npc_idx == TT_ROM_MIRROR_NPC_IDX &&
            local_ctx.own_deck.valid != 0u) {
            fixed_en_ids = local_ctx.own_deck.card_indices;
        } else if (npc != NULL) {
            fixed_en_ids = npc->card_indices;
        }
        if (npc != NULL) {
            en_style = npc->lv3_ai_style;
        }
        fixed_en_deck = (fixed_en_ids != NULL);
    }

    if (fixed_en_deck) {
        for (i = 0; i < TT_SIM_ROSTER_SIZE; ++i) {
            if (fixed_en_ids[i] < TT_ROM_CARD_COUNT) {
                tt_sim_card_from_rom(Tableturf_AI_GetRomCard(fixed_en_ids[i]), &sc->en_roster[i]);
                if ((local_ctx.enemy_belief.played_mask & (uint16_t)(1u << i)) == 0u) {
                    en_avail_base[en_avail_cnt++] = (uint8_t)i;
                }
            } else {
                sc->en_roster[i].valid = 0u;
            }
        }
        if (en_avail_cnt == 0) {
            for (i = 0; i < TT_SIM_ROSTER_SIZE; ++i) {
                if (sc->en_roster[i].valid) {
                    en_avail_base[en_avail_cnt++] = (uint8_t)i;
                }
            }
        }
    }

    /* 4. Per-world CRN loop (bit-identical across any shard partitioning!) */
    for (r = 0u; r < rollouts_per_cand; ++r) {
        uint32_t rng = tt_ro_hash32(seed_start + r);
        uint8_t my_draw_order[TT_SIM_ROSTER_SIZE];
        uint8_t en_order[TT_SIM_ROSTER_SIZE];
        int32_t en_total_cards;
        const TT_SimCard_t *en_root_hand[TT_HAND_CARD_COUNT];
        TT_SimMove_t en_root_move;

        if (out_profile != NULL) {
            out_profile->worlds_run++;
        }

        if (fixed_my_deck) {
            if (my_draw_cnt > 0) {
                memcpy(my_draw_order, my_draw_base, (size_t)my_draw_cnt);
                tt_ro_shuffle_u8(my_draw_order, my_draw_cnt, &rng);
            }
        } else {
            /* Synthesize remaining own draw pile per-world via world rng for shard parity */
            uint8_t my_used_bits[34];
            memset(my_used_bits, 0, sizeof(my_used_bits));
            my_draw_cnt = synth_need_my;
            for (i = 0; i < synth_need_my; ++i) {
                int32_t tier;
                if (i == 0 && state->deck_info.has_1cell_card == 1u) {
                    tier = 0;
                } else if (i < synth_big_target) {
                    tier = 2;
                } else if ((i % 4) == 3) {
                    tier = 0;
                } else {
                    tier = 1;
                }
                {
                    uint16_t cid = tt_ro_sample_unused_from_tier(sc, tier, my_used_bits, &rng);
                    int32_t slot_idx = TT_HAND_CARD_COUNT + i;
                    tt_sim_card_from_rom(Tableturf_AI_GetRomCard(cid), &sc->my_roster[slot_idx]);
                    my_draw_order[i] = (uint8_t)slot_idx;
                }
            }
            if (my_draw_cnt > 0) {
                tt_ro_shuffle_u8(my_draw_order, my_draw_cnt, &rng);
            }
        }

        if (fixed_en_deck) {
            en_total_cards = en_avail_cnt;
            if (en_total_cards > 0) {
                memcpy(en_order, en_avail_base, (size_t)en_total_cards);
                tt_ro_shuffle_u8(en_order, en_total_cards, &rng);
            }
        } else {
            int32_t need_en = tt_sim_min_i32(TT_SIM_ROSTER_SIZE, (int32_t)turn_left + 3);
            tt_ro_sample_passerby_deck(sc, &local_ctx.enemy_belief, is_compact, need_en, &rng);
            en_total_cards = need_en;
            for (i = 0; i < en_total_cards; ++i) {
                en_order[i] = (uint8_t)i;
            }
        }

        for (i = 0; i < TT_HAND_CARD_COUNT; ++i) {
            en_root_hand[i] = (i < en_total_cards && sc->en_roster[en_order[i]].valid)
                                  ? &sc->en_roster[en_order[i]]
                                  : NULL;
        }

        /* Enemy chooses root Turn `turn_left` move ONCE for World `r` (no peeking at cand `c`!) */
        tt_sim_pick_fast_1ply(
            &sc->root_board,
            true,
            en_root_hand,
            root_en_sp,
            state->my_sp,
            turn_left,
            en_style,
            &en_root_move,
            out_profile
        );

        for (c = 0; c < cand_count; ++c) {
            uint8_t sim_my_hand[TT_HAND_CARD_COUNT] = { 0u, 1u, 2u, 3u };
            uint8_t sim_en_hand[TT_HAND_CARD_COUNT];
            int32_t my_draw_ptr = 0;
            int32_t en_draw_ptr = TT_HAND_CARD_COUNT;
            uint8_t sim_my_sp = state->my_sp;
            uint8_t sim_en_sp = root_en_sp;
            int32_t rem_t;
            const TT_SimCardRot_t *root_my_rot = NULL;
            uint8_t root_my_sp_cost = 0u;
            bool root_my_use_sp = false;
            const TT_SimCardRot_t *root_en_rot = NULL;
            uint8_t root_en_sp_cost = 0u;
            bool root_en_use_sp = false;

            if (out_profile != NULL) {
                out_profile->games_run++;
            }

            sc->sim_board = sc->root_board;
            for (i = 0; i < TT_HAND_CARD_COUNT; ++i) {
                sim_en_hand[i] = (i < en_total_cards) ? en_order[i] : 0xFFu;
            }

            if (cands[c].action_type == (uint8_t)AI_ACTION_PLACE &&
                sc->root_cand_rots[c].count > 0u) {
                root_my_rot = &sc->root_cand_rots[c];
                root_my_sp_cost = sc->my_roster[cands[c].card_slot].sp_cost;
                root_my_use_sp = (cands[c].use_sp != 0u);
            }
            if (en_root_move.action_type == (uint8_t)AI_ACTION_PLACE &&
                en_root_move.hand_slot < TT_HAND_CARD_COUNT) {
                const TT_SimCard_t *ecard = en_root_hand[en_root_move.hand_slot];
                if (ecard != NULL && en_root_move.rot_idx < ecard->rot_count) {
                    root_en_rot = &ecard->rots[en_root_move.rot_idx];
                    root_en_sp_cost = ecard->sp_cost;
                    root_en_use_sp = (en_root_move.use_sp != 0u);
                }
            }

            tt_sim_resolve_simultaneous(
                &sc->sim_board,
                sc->clash_mark,
                root_my_rot,
                (int32_t)cands[c].anchor_row,
                (int32_t)cands[c].anchor_col,
                root_my_use_sp,
                root_my_sp_cost,
                &sim_my_sp,
                root_en_rot,
                (int32_t)en_root_move.r0,
                (int32_t)en_root_move.c0,
                root_en_use_sp,
                root_en_sp_cost,
                &sim_en_sp
            );
            if (out_profile != NULL) {
                out_profile->turns_simulated++;
            }

            if (cands[c].card_slot < TT_HAND_CARD_COUNT) {
                sim_my_hand[cands[c].card_slot] =
                    (my_draw_ptr < my_draw_cnt) ? my_draw_order[my_draw_ptr++] : 0xFFu;
            }
            if (en_root_move.hand_slot < TT_HAND_CARD_COUNT) {
                sim_en_hand[en_root_move.hand_slot] =
                    (en_draw_ptr < en_total_cards) ? en_order[en_draw_ptr++] : 0xFFu;
            }

            for (rem_t = (int32_t)turn_left - 1; rem_t > stop_turn; --rem_t) {
                const TT_SimCard_t *my_h[TT_HAND_CARD_COUNT];
                const TT_SimCard_t *en_h[TT_HAND_CARD_COUNT];
                TT_SimMove_t my_mv, en_mv;
                const TT_SimCardRot_t *my_r = NULL, *en_r = NULL;
                uint8_t my_c = 0u, en_c = 0u;
                bool my_sp_f = false, en_sp_f = false;

                for (i = 0; i < TT_HAND_CARD_COUNT; ++i) {
                    uint8_t midx = sim_my_hand[i];
                    uint8_t eidx = sim_en_hand[i];
                    my_h[i] = (midx < TT_SIM_ROSTER_SIZE && sc->my_roster[midx].valid)
                                  ? &sc->my_roster[midx]
                                  : NULL;
                    en_h[i] = (eidx < TT_SIM_ROSTER_SIZE && sc->en_roster[eidx].valid)
                                  ? &sc->en_roster[eidx]
                                  : NULL;
                }

                tt_sim_pick_fast_1ply(
                    &sc->sim_board, false, my_h, sim_my_sp, sim_en_sp,
                    (uint8_t)rem_t, (uint8_t)AI_NPC_STYLE_BALANCE, &my_mv, out_profile
                );
                tt_sim_pick_fast_1ply(
                    &sc->sim_board, true, en_h, sim_en_sp, sim_my_sp,
                    (uint8_t)rem_t, en_style, &en_mv, out_profile
                );

                if (my_mv.action_type == (uint8_t)AI_ACTION_PLACE &&
                    my_mv.hand_slot < TT_HAND_CARD_COUNT && my_h[my_mv.hand_slot] != NULL) {
                    const TT_SimCard_t *mc = my_h[my_mv.hand_slot];
                    my_r = &mc->rots[my_mv.rot_idx];
                    my_c = mc->sp_cost;
                    my_sp_f = (my_mv.use_sp != 0u);
                }
                if (en_mv.action_type == (uint8_t)AI_ACTION_PLACE &&
                    en_mv.hand_slot < TT_HAND_CARD_COUNT && en_h[en_mv.hand_slot] != NULL) {
                    const TT_SimCard_t *ec = en_h[en_mv.hand_slot];
                    en_r = &ec->rots[en_mv.rot_idx];
                    en_c = ec->sp_cost;
                    en_sp_f = (en_mv.use_sp != 0u);
                }

                tt_sim_resolve_simultaneous(
                    &sc->sim_board,
                    sc->clash_mark,
                    my_r, (int32_t)my_mv.r0, (int32_t)my_mv.c0, my_sp_f, my_c, &sim_my_sp,
                    en_r, (int32_t)en_mv.r0, (int32_t)en_mv.c0, en_sp_f, en_c, &sim_en_sp
                );
                if (out_profile != NULL) {
                    out_profile->turns_simulated++;
                }

                if (my_mv.hand_slot < TT_HAND_CARD_COUNT) {
                    sim_my_hand[my_mv.hand_slot] =
                        (my_draw_ptr < my_draw_cnt) ? my_draw_order[my_draw_ptr++] : 0xFFu;
                }
                if (en_mv.hand_slot < TT_HAND_CARD_COUNT) {
                    sim_en_hand[en_mv.hand_slot] =
                        (en_draw_ptr < en_total_cards) ? en_order[en_draw_ptr++] : 0xFFu;
                }
            }

            if (stop_turn == 0) {
                int32_t diff = (int32_t)sc->sim_board.my_tiles - (int32_t)sc->sim_board.en_tiles;
                int32_t val = (diff > 0) ? 1000 : ((diff == 0) ? 500 : 0);
                tt_ro_stats_record(&out_stats[c], diff, val);
            } else {
                int32_t cp = tt_ro_eval_nnue_leaf(
                    sc, sim_my_hand, my_draw_order, my_draw_ptr, my_draw_cnt,
                    (uint8_t)stop_turn, sim_my_sp, sim_en_sp
                );
                int32_t val = tt_ro_cp_to_win_permille(cp);
                int32_t equiv_diff = (cp * 18) / 1000;
                if (out_profile != NULL) {
                    out_profile->nnue_leaf_evals++;
                }
                if (equiv_diff > 120) equiv_diff = 120;
                if (equiv_diff < -120) equiv_diff = -120;
                tt_ro_stats_record(&out_stats[c], equiv_diff, val);
            }
        }
    }
}

TT_API void Tableturf_AI_RunRolloutBatch(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights,
    const AI_MatchContext_t *ctx,
    const AI_Decision_t *cands,
    int32_t cand_count,
    void *scratch,
    uint32_t seed_start,
    uint32_t rollouts_per_cand,
    TT_RolloutStats_t *out_stats
) {
    Tableturf_AI_RunRolloutBatchProfiled(
        state, weights, ctx, cands, cand_count, scratch,
        seed_start, rollouts_per_cand, out_stats, NULL
    );
}
