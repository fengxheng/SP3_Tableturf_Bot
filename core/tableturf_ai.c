/**
 * @file tableturf_ai.c
 * @brief Pure C99, zero-malloc, fixed-point int32 Tableturf Battle AI engine (V2.3 Tactical Core).
 *
 * V2.3 Tactical Upgrades over V2.2:
 *  - Margin-weighted dual-source Voronoi (clamp(de - dm, -2, +2)) paired with 4:2 exclusive
 *    ratio: values deep midline leads over fragile 1-step leads and suppresses fake corner seals
 *  - Phase-aware territory conservation & turn-capacity capping: caps exclusive backyards at
 *    paintable capacity (turns_rem * 9) and conserves owned tiles once the board is fully sealed
 *  - Clash-exposed big-card de-greeding: strips w_big_card from de == 1 cells on >=12c normal cards
 *  - Stage-1 frontier candidate pool (TT_FRONT_POOL_K=4, pool=36, slot_top_k=4) for BFS coverage
 *  - Expanded endgame 2-Ply beam (width 16 on Turn 2, 12 on Turn 3) for exact final-turn SP combos
 *  - Double-giant Mulligan guard: preserves opening hands with two >=12-cell openers without
 *    lowering the standard 40-cell redraw threshold
 */

#include "tableturf_ai.h"
#include "tableturf_rollout_ops.h"

#include <string.h>

/* -------------------------------------------------------------------------- */
/* Internal Constants & Fast CCMRAM Working Buffers                           */
/* -------------------------------------------------------------------------- */

#define TT_MAX_CARD_CELLS     24
#define TT_MAX_TRACKED_SP     32
#define TT_MAX_BEAM_WIDTH     12
#define TT_MAX_DIVERSE_POOL   36
#define TT_SLOT_TOP_K         4
#define TT_WALL_POOL_K        4
#define TT_FRONT_POOL_K       4
#define TT_EXCL_CELLS_PER_TURN 9
#define TT_EN_TEMPLATE_CNT    6
#define TT_EN_POOL_MAX        8
#define TT_MAX_EN_THREATS     6
#define TT_EG_MAX_DEPTH       4
#define TT_EG_MAX_CANDS       12

#define TT_ROLE_RUSH          (1u << 0)
#define TT_ROLE_HEAVY         (1u << 1)
#define TT_ROLE_CHARGE        (1u << 2)
#define TT_ROLE_SP            (1u << 3)

typedef struct {
    uint8_t sp_cost;
    uint8_t cell_count;
    uint8_t reach;
    uint8_t has_sp;
    uint8_t role_mask;
    uint8_t weight_boost;
} EnPoolCardMeta_t;

typedef struct {
    int8_t  dr;
    int8_t  dc;
    uint8_t is_special;
} CompactCell_t;

typedef struct {
    uint8_t       count;
    int8_t        min_r;
    int8_t        max_r;
    int8_t        min_c;
    int8_t        max_c;
    CompactCell_t cells[TT_MAX_CARD_CELLS];
} CardCellList_t;

typedef struct {
    int8_t  r;
    int8_t  c;
    uint8_t filled_before;
} TrackedSp_t;

typedef struct {
    int8_t      my_min_r;
    int8_t      my_max_r;
    int8_t      my_min_c;
    int8_t      my_max_c;
    bool        has_my_tile;

    int8_t      sp_min_r;
    int8_t      sp_max_r;
    int8_t      sp_min_c;
    int8_t      sp_max_c;
    bool        has_my_sp;

    bool        has_enemy_tile;
    int8_t      enemy_min_r;
    int8_t      enemy_max_r;
    int8_t      enemy_min_c;
    int8_t      enemy_max_c;
    int8_t      en_sp_min_r;
    int8_t      en_sp_max_r;
    int8_t      en_sp_min_c;
    int8_t      en_sp_max_c;
    bool        has_enemy_sp;
    int32_t     enemy_cr;
    int32_t     enemy_cc;
    int32_t     my_best_enemy_dist;
    bool        has_bfs_maps;
    bool        has_contested_empty;
    uint8_t     my_best_en_bfs_dist;

    uint8_t     unact_sp_count;
    TrackedSp_t unact_sp[TT_MAX_TRACKED_SP];

    uint8_t     enemy_unact_sp_count;
    TrackedSp_t enemy_unact_sp[TT_MAX_TRACKED_SP];
    uint8_t     enemy_act_sp_count;
    uint8_t     resolved_enemy_sp;
    uint16_t    playable_cells;
    uint16_t    empty_cells;
    uint8_t     total_sp_tiles;
} BoardSummary_t;

/* All large working buffers reside in CCMRAM on STM32F407 (zero stack bloat) */
static TT_FAST_BSS CardCellList_t s_rot_cells[TT_HAND_CARD_COUNT][4];
static TT_FAST_BSS uint8_t        s_work_board[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint8_t        s_ply2_board[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint8_t        s_ply2_after[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint32_t       s_visit_stamp[TT_BOARD_MAX_SIZE][TT_BOARD_MAX_SIZE];
static TT_FAST_BSS uint32_t       s_stamp_id = 0u;
static TT_FAST_BSS uint8_t        s_dist_my[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint8_t        s_dist_en[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint8_t        s_base_dist_my[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint8_t        s_base_dist_en[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint16_t       s_bfs_q[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS AI_Decision_t  s_diverse_pool[TT_MAX_DIVERSE_POOL];
static TT_FAST_BSS CardCellList_t   s_en_rot_cells[TT_EN_TEMPLATE_CNT][4];
static TT_FAST_BSS bool             s_en_templates_ready = false;
static TT_FAST_BSS CardCellList_t   s_en_pool_rots[TT_EN_POOL_MAX][4];
static TT_FAST_BSS EnPoolCardMeta_t s_en_pool_meta[TT_EN_POOL_MAX];
static TT_FAST_BSS int32_t          s_en_pool_cnt = 0;
static TT_FAST_BSS uint8_t        s_sim_board[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint8_t        s_eg_boards[TT_EG_MAX_DEPTH][TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS AI_Decision_t    s_eg_cands[TT_EG_MAX_DEPTH][TT_EG_MAX_CANDS];
static TT_FAST_BSS TT_RolloutScratch_t s_rollout_scratch;

#define TT_B_IDX(r, c) (((r) * TT_BOARD_MAX_SIZE) + (c))

static const int8_t s_dr8[8] = { -1, -1, -1,  0, 0,  1, 1, 1 };
static const int8_t s_dc8[8] = { -1,  0,  1, -1, 1, -1, 0, 1 };
static const int8_t s_dr4[4] = { -1,  1,  0,  0 };
static const int8_t s_dc4[4] = {  0,  0, -1,  1 };

/* -------------------------------------------------------------------------- */
/* Flash-Resident Default Weights & ROM Catalog (Single Source of Truth)      */
/* -------------------------------------------------------------------------- */

#define TT_DEFINE_GLOBAL_DEFAULT_WEIGHTS
#include "default_weights.h"
#undef TT_DEFINE_GLOBAL_DEFAULT_WEIGHTS

#define TT_DEFINE_ROM_CATALOG
#include "card_catalog_rom.h"
#undef TT_DEFINE_ROM_CATALOG

/* -------------------------------------------------------------------------- */
/* CRC16-CCITT Lookup Table (poly=0x1021, init=0xFFFF)                        */
/* -------------------------------------------------------------------------- */

static const uint16_t s_crc16_table[256] = {
    0x0000u, 0x1021u, 0x2042u, 0x3063u, 0x4084u, 0x50A5u, 0x60C6u, 0x70E7u,
    0x8108u, 0x9129u, 0xA14Au, 0xB16Bu, 0xC18Cu, 0xD1ADu, 0xE1CEu, 0xF1EFu,
    0x1231u, 0x0210u, 0x3273u, 0x2252u, 0x52B5u, 0x4294u, 0x72F7u, 0x62D6u,
    0x9339u, 0x8318u, 0xB37Bu, 0xA35Au, 0xD3BDu, 0xC39Cu, 0xF3FFu, 0xE3DEu,
    0x2462u, 0x3443u, 0x0420u, 0x1401u, 0x64E6u, 0x74C7u, 0x44A4u, 0x5485u,
    0xA56Au, 0xB54Bu, 0x8528u, 0x9509u, 0xE5EEu, 0xF5CFu, 0xC5ACu, 0xD58Du,
    0x3653u, 0x2672u, 0x1611u, 0x0630u, 0x76D7u, 0x66F6u, 0x5695u, 0x46B4u,
    0xB75Bu, 0xA77Au, 0x9719u, 0x8738u, 0xF7DFu, 0xE7FEu, 0xD79Du, 0xC7BCu,
    0x48C4u, 0x58E5u, 0x6886u, 0x78A7u, 0x0840u, 0x1861u, 0x2802u, 0x3823u,
    0xC9CCu, 0xD9EDu, 0xE98Eu, 0xF9AFu, 0x8948u, 0x9969u, 0xA90Au, 0xB92Bu,
    0x5AF5u, 0x4AD4u, 0x7AB7u, 0x6A96u, 0x1A71u, 0x0A50u, 0x3A33u, 0x2A12u,
    0xDBFDu, 0xCBDCu, 0xFBBFu, 0xEB9Eu, 0x9B79u, 0x8B58u, 0xBB3Bu, 0xAB1Au,
    0x6CA6u, 0x7C87u, 0x4CE4u, 0x5CC5u, 0x2C22u, 0x3C03u, 0x0C60u, 0x1C41u,
    0xEDAEu, 0xFD8Fu, 0xCDECu, 0xDDCDu, 0xAD2Au, 0xBD0Bu, 0x8D68u, 0x9D49u,
    0x7E97u, 0x6EB6u, 0x5ED5u, 0x4EF4u, 0x3E13u, 0x2E32u, 0x1E51u, 0x0E70u,
    0xFF9Fu, 0xEFBEu, 0xDFDDu, 0xCFFCu, 0xBF1Bu, 0xAF3Au, 0x9F59u, 0x8F78u,
    0x9188u, 0x81A9u, 0xB1CAu, 0xA1EBu, 0xD10Cu, 0xC12Du, 0xF14Eu, 0xE16Fu,
    0x1080u, 0x00A1u, 0x30C2u, 0x20E3u, 0x5004u, 0x4025u, 0x7046u, 0x6067u,
    0x83B9u, 0x9398u, 0xA3FBu, 0xB3DAu, 0xC33Du, 0xD31Cu, 0xE37Fu, 0xF35Eu,
    0x02B1u, 0x1290u, 0x22F3u, 0x32D2u, 0x4235u, 0x5214u, 0x6277u, 0x7256u,
    0xB5EAu, 0xA5CBu, 0x95A8u, 0x8589u, 0xF56Eu, 0xE54Fu, 0xD52Cu, 0xC50Du,
    0x34E2u, 0x24C3u, 0x14A0u, 0x0481u, 0x7466u, 0x6447u, 0x5424u, 0x4405u,
    0xA7DBu, 0xB7FAu, 0x8799u, 0x97B8u, 0xE75Fu, 0xF77Eu, 0xC71Du, 0xD73Cu,
    0x26D3u, 0x36F2u, 0x0691u, 0x16B0u, 0x6657u, 0x7676u, 0x4615u, 0x5634u,
    0xD94Cu, 0xC96Du, 0xF90Eu, 0xE92Fu, 0x99C8u, 0x89E9u, 0xB98Au, 0xA9ABu,
    0x5844u, 0x4865u, 0x7806u, 0x6827u, 0x18C0u, 0x08E1u, 0x3882u, 0x28A3u,
    0xCB7Du, 0xDB5Cu, 0xEB3Fu, 0xFB1Eu, 0x8BF9u, 0x9BD8u, 0xABBBu, 0xBB9Au,
    0x4A75u, 0x5A54u, 0x6A37u, 0x7A16u, 0x0AF1u, 0x1AD0u, 0x2AB3u, 0x3A92u,
    0xFD2Eu, 0xED0Fu, 0xDD6Cu, 0xCD4Du, 0xBDAAu, 0xAD8Bu, 0x9DE8u, 0x8DC9u,
    0x7C26u, 0x6C07u, 0x5C64u, 0x4C45u, 0x3CA2u, 0x2C83u, 0x1CE0u, 0x0CC1u,
    0xEF1Fu, 0xFF3Eu, 0xCF5Du, 0xDF7Cu, 0xAF9Bu, 0xBFBAu, 0x8FD9u, 0x9FF8u,
    0x6E17u, 0x7E36u, 0x4E55u, 0x5E74u, 0x2E93u, 0x3EB2u, 0x0ED1u, 0x1EF0u
};

TT_API uint16_t Tableturf_CRC16_CCITT(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFFu;
    size_t i;
    if (data == NULL) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        crc = (uint16_t)((uint16_t)(crc << 8u) ^ s_crc16_table[((crc >> 8u) ^ data[i]) & 0xFFu]);
    }
    return crc;
}

TT_API bool Tableturf_ValidatePacket(const TableturfStatePacket_t *pkt) {
    uint16_t actual_crc;
    if (pkt == NULL) {
        return false;
    }
    if (pkt->header[0] != TT_PACKET_HEADER_0 || pkt->header[1] != TT_PACKET_HEADER_1) {
        return false;
    }
    actual_crc = Tableturf_CRC16_CCITT((const uint8_t *)pkt, TT_PACKET_PAYLOAD_LEN);
    return actual_crc == pkt->crc16;
}

TT_API const AI_WeightsConfig_t *Tableturf_AI_GetDefaultWeights(void) {
    return &g_default_ai_weights;
}

TT_API size_t Tableturf_AI_MatchContextSize(void) {
    return sizeof(AI_MatchContext_t);
}

TT_API void Tableturf_AI_InitMatchContext(AI_MatchContext_t *ctx) {
    int32_t i;
    if (ctx == NULL) {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->struct_size = (uint32_t)sizeof(AI_MatchContext_t);
    for (i = 0; i < 15; ++i) {
        ctx->own_deck.card_indices[i] = TT_ROM_CARD_INVALID;
    }
    ctx->enemy_belief.mode = (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY;
    ctx->enemy_belief.official_npc_idx = (uint8_t)TT_ROM_NPC_UNKNOWN;
    ctx->enemy_belief.ai_style_prior = (uint8_t)AI_NPC_STYLE_BALANCE;
    ctx->enemy_belief.aggression_est = 50u;
    ctx->budget.top_k = 12u;
    ctx->budget.halving_keep_k = 4u;
    ctx->budget.feature_flags = TT_FEAT_PHASE1_DEFAULT;
}

TT_API const TT_RomCard_t *Tableturf_AI_GetRomCard(uint16_t card_idx) {
    if (card_idx >= TT_ROM_CARD_COUNT) {
        return NULL;
    }
    return &g_tt_rom_cards[card_idx];
}

TT_API const TT_RomNpc_t *Tableturf_AI_GetRomNpc(uint8_t npc_idx) {
    if (npc_idx >= TT_ROM_NPC_COUNT) {
        return NULL;
    }
    return &g_tt_rom_npcs[npc_idx];
}

TT_API uint32_t Tableturf_AI_GetRomCatalogCrc32(void) {
    return (uint32_t)TT_ROM_CATALOG_CRC32;
}

static uint32_t tt_resolve_match_context(
    const AI_MatchContext_t *ctx,
    AI_MatchContext_t *out_ctx
) {
    uint32_t flags;
    if (ctx == NULL || ctx->struct_size != (uint32_t)sizeof(AI_MatchContext_t)) {
        Tableturf_AI_InitMatchContext(out_ctx);
        return TT_FEAT_PHASE1_DEFAULT;
    }
    *out_ctx = *ctx;
    flags = out_ctx->budget.feature_flags;
    if (flags == 0u) {
        flags = TT_FEAT_PHASE1_DEFAULT;
    }
    return flags;
}

/* -------------------------------------------------------------------------- */
/* Helper Utilities                                                           */
/* -------------------------------------------------------------------------- */

static inline int32_t tt_abs_i32(int32_t v) {
    return (v < 0) ? -v : v;
}

static inline int32_t tt_min_i32(int32_t a, int32_t b) {
    return (a < b) ? a : b;
}

static inline int32_t tt_max_i32(int32_t a, int32_t b) {
    return (a > b) ? a : b;
}

static inline bool tt_in_bounds(int32_t r, int32_t c) {
    return (r >= 0) && (r < TT_BOARD_MAX_SIZE) && (c >= 0) && (c < TT_BOARD_MAX_SIZE);
}

static inline bool tt_is_compact_board(uint16_t playable_cells) {
    return (playable_cells >= 64u && playable_cells <= 145u);
}

static uint32_t tt_next_stamp(void) {
    s_stamp_id++;
    if (s_stamp_id == 0u) {
        memset(s_visit_stamp, 0, sizeof(s_visit_stamp));
        s_stamp_id = 1u;
    }
    return s_stamp_id;
}

static const AI_StageWeights_t *tt_select_stage_weights(
    const AI_WeightsConfig_t *w,
    uint8_t turn_left
) {
    if (turn_left >= 9u || turn_left == 0u) {
        return &w->stages[0]; /* Early (12..9) */
    }
    if (turn_left >= 3u) {
        return &w->stages[1]; /* Mid (8..3) */
    }
    return &w->stages[2];     /* Late (2..1) */
}

/* Turn 3 runs T3->T1 endgame DFS with 2 unseen enemy turns left, so blend Stage 1 & Stage 2
 * NNUE weights (half-strength transition); Turn 2..1 uses Stage 2 endgame NNUE weight directly. */
static inline int32_t tt_effective_nnue_weight(
    const AI_WeightsConfig_t *w,
    uint8_t turn_left,
    uint16_t playable_cells
) {
    int32_t wn;
    if (turn_left <= 2u) {
        wn = w->stages[2].w_nnue;
    } else if (turn_left == 3u) {
        wn = (w->stages[1].w_nnue + w->stages[2].w_nnue) / 2;
    } else {
        wn = tt_select_stage_weights(w, turn_left)->w_nnue;
    }
    if (tt_is_compact_board(playable_cells) && wn > 0) {
        wn = (wn * 45) / 100;
    }
    return wn;
}

/* Count filled (non-EMPTY) 8-neighbors; out-of-bounds counts as filled/wall */
static uint8_t tt_count_filled_8nb(
    const uint8_t *board,
    int32_t r,
    int32_t c
) {
    uint8_t filled = 0u;
    int32_t k;
    for (k = 0; k < 8; ++k) {
        int32_t nr = r + s_dr8[k];
        int32_t nc = c + s_dc8[k];
        if (!tt_in_bounds(nr, nc) || board[TT_B_IDX(nr, nc)] != (uint8_t)CELL_EMPTY) {
            filled++;
        }
    }
    return filled;
}

static void tt_apply_card_to_board(
    uint8_t *board,
    const CardCellList_t *list,
    int32_t r0,
    int32_t c0
) {
    uint8_t ci;
    for (ci = 0u; ci < list->count; ++ci) {
        int32_t r = r0 + list->cells[ci].dr;
        int32_t c = c0 + list->cells[ci].dc;
        board[TT_B_IDX(r, c)] = list->cells[ci].is_special
                                    ? (uint8_t)CELL_MY_SPECIAL
                                    : (uint8_t)CELL_MY_NORMAL;
    }
}

/* -------------------------------------------------------------------------- */
/* Fast Dual-Source BFS Territory Control (Exclusive Backyard + Voronoi Lead) */
/* -------------------------------------------------------------------------- */

static void tt_bfs_empty_distances_ex(
    const uint8_t *board,
    bool for_enemy,
    uint8_t *dist_out,
    uint16_t *bfs_q
) {
    uint8_t norm_t = for_enemy ? (uint8_t)CELL_ENEMY_NORMAL : (uint8_t)CELL_MY_NORMAL;
    uint8_t spec_t = for_enemy ? (uint8_t)CELL_ENEMY_SPECIAL : (uint8_t)CELL_MY_SPECIAL;
    uint16_t q_head = 0u;
    uint16_t q_tail = 0u;
    int32_t r, c;

    memset(dist_out, 0xFF, TT_BOARD_FLAT_SIZE);

    /* Seed: all CELL_EMPTY cells 8-adjacent to the player's existing tiles (dist=1) */
    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            int32_t idx = TT_B_IDX(r, c);
            int32_t k;
            if (board[idx] != (uint8_t)CELL_EMPTY) {
                continue;
            }
            for (k = 0; k < 8; ++k) {
                int32_t nr = r + s_dr8[k];
                int32_t nc = c + s_dc8[k];
                if (tt_in_bounds(nr, nc)) {
                    uint8_t nb = board[TT_B_IDX(nr, nc)];
                    if (nb == norm_t || nb == spec_t) {
                        dist_out[idx] = 1u;
                        bfs_q[q_head++] = (uint16_t)idx;
                        break;
                    }
                }
            }
        }
    }

    /* 8-connected flood fill across CELL_EMPTY: matches Tableturf's diagonal adjacency rule,
     * so only an orthogonally solid (4-connected) wall truly seals a backyard without leaks! */
    while (q_tail < q_head) {
        uint16_t u = bfs_q[q_tail++];
        int32_t ur = (int32_t)(u / TT_BOARD_MAX_SIZE);
        int32_t uc = (int32_t)(u % TT_BOARD_MAX_SIZE);
        uint8_t nd = (dist_out[u] < 250u) ? (uint8_t)(dist_out[u] + 1u) : 250u;
        int32_t d;

        for (d = 0; d < 8; ++d) {
            int32_t nr = ur + s_dr8[d];
            int32_t nc = uc + s_dc8[d];
            if (tt_in_bounds(nr, nc)) {
                int32_t v = TT_B_IDX(nr, nc);
                if (board[v] == (uint8_t)CELL_EMPTY && dist_out[v] == 0xFFu) {
                    dist_out[v] = nd;
                    bfs_q[q_head++] = (uint16_t)v;
                }
            }
        }
    }
}

static void tt_bfs_empty_distances(
    const uint8_t *board,
    bool for_enemy,
    uint8_t *dist_out
) {
    tt_bfs_empty_distances_ex(board, for_enemy, dist_out, s_bfs_q);
}

/* Margin-weighted Voronoi score per contested empty cell: clamp(de - dm, -2, +2).
 * Rewards deep territorial leads (+2) over fragile 1-step leads (+1) and prevents fake
 * single-wing corner seals (+2 -> +4 = +2) from outscoring midfield flips (-2 -> +2 = +4). */
static inline int32_t tt_voronoi_cell_score(uint8_t dm, uint8_t de) {
    int32_t diff = (int32_t)de - (int32_t)dm;
    if (diff > 2) return 2;
    if (diff < -2) return -2;
    return diff;
}

/* Combine dual-source BFS territory counts with paintable turn-capacity capping.
 * While contested cells remain (count_owned==false), preserves the anti-early-backyard guard
 * while capping unfillable excess backyards at turns_rem * 9 cells.
 * Once the frontline is fully sealed (count_owned==true), includes owned tiles so filling our
 * sealed backyard is 100% territory-conserving (zero artificial negative territory penalty). */
static int32_t tt_combine_territory_metric(
    int32_t my_owned,
    int32_t en_owned,
    int32_t my_excl,
    int32_t en_excl,
    int32_t voronoi,
    uint8_t my_turns_rem,
    uint8_t en_turns_rem,
    bool count_owned,
    uint8_t excl_per_turn
) {
    int32_t my_cap = (int32_t)my_turns_rem * (int32_t)excl_per_turn;
    int32_t en_cap = (int32_t)en_turns_rem * (int32_t)excl_per_turn;
    int32_t eff_my = tt_min_i32(my_excl, my_cap);
    int32_t eff_en = tt_min_i32(en_excl, en_cap);
    int32_t owned_term = count_owned ? ((my_owned - en_owned) * 4) : 0;
    return owned_term + ((eff_my - eff_en) * 4) + voronoi;
}

static int32_t tt_eval_territory_bfs(
    const uint8_t *board,
    uint8_t my_turns_rem,
    uint8_t en_turns_rem,
    bool count_owned
) {
    int32_t idx;
    int32_t playable_cnt = 0;
    int32_t my_owned = 0;
    int32_t en_owned = 0;
    int32_t my_excl = 0;
    int32_t en_excl = 0;
    int32_t voronoi = 0;

    tt_bfs_empty_distances(board, false, s_dist_my);
    tt_bfs_empty_distances(board, true, s_dist_en);

    for (idx = 0; idx < TT_BOARD_FLAT_SIZE; ++idx) {
        uint8_t cell = board[idx];
        uint8_t dm, de;
        if (cell != (uint8_t)CELL_WALL) {
            playable_cnt++;
        }
        if (cell == (uint8_t)CELL_MY_NORMAL || cell == (uint8_t)CELL_MY_SPECIAL) {
            my_owned++;
            continue;
        }
        if (cell == (uint8_t)CELL_ENEMY_NORMAL || cell == (uint8_t)CELL_ENEMY_SPECIAL) {
            en_owned++;
            continue;
        }
        if (cell != (uint8_t)CELL_EMPTY) {
            continue;
        }
        dm = s_dist_my[idx];
        de = s_dist_en[idx];
        if (dm != 0xFFu && de == 0xFFu) {
            my_excl++;
        } else if (de != 0xFFu && dm == 0xFFu) {
            en_excl++;
        } else if (dm != 0xFFu && de != 0xFFu) {
            voronoi += tt_voronoi_cell_score(dm, de);
        }
    }

    return tt_combine_territory_metric(
        my_owned,
        en_owned,
        my_excl,
        en_excl,
        voronoi,
        my_turns_rem,
        en_turns_rem,
        count_owned,
        tt_is_compact_board((uint16_t)playable_cnt) ? 6u : (uint8_t)TT_EXCL_CELLS_PER_TURN
    );
}

/* -------------------------------------------------------------------------- */
/* Compact Card Rotations & Board Summary                                     */
/* -------------------------------------------------------------------------- */

static void tt_build_rotations_from_grid(
    const uint8_t grid[TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE],
    bool valid,
    CardCellList_t out_rots[4],
    bool deduplicate
) {
    uint8_t norm_grids[4][TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE];
    int32_t rot;

    memset(norm_grids, 0, sizeof(norm_grids));

    for (rot = 0; rot < 4; ++rot) {
        CardCellList_t *list = &out_rots[rot];
        list->count = 0u;
        list->min_r = TT_CARD_GRID_SIZE;
        list->max_r = -1;
        list->min_c = TT_CARD_GRID_SIZE;
        list->max_c = -1;

        if (!valid) {
            continue;
        }

        {
            int32_t r, c;
            for (r = 0; r < TT_CARD_GRID_SIZE; ++r) {
                for (c = 0; c < TT_CARD_GRID_SIZE; ++c) {
                    uint8_t val = grid[r][c];
                    int32_t rr = r;
                    int32_t cc = c;
                    if (val == (uint8_t)CARD_CELL_EMPTY) {
                        continue;
                    }
                    if (list->count >= TT_MAX_CARD_CELLS) {
                        continue;
                    }
                    if (rot == 1) {
                        rr = c;
                        cc = (TT_CARD_GRID_SIZE - 1) - r;
                    } else if (rot == 2) {
                        rr = (TT_CARD_GRID_SIZE - 1) - r;
                        cc = (TT_CARD_GRID_SIZE - 1) - c;
                    } else if (rot == 3) {
                        rr = (TT_CARD_GRID_SIZE - 1) - c;
                        cc = r;
                    }

                    list->cells[list->count].dr = (int8_t)rr;
                    list->cells[list->count].dc = (int8_t)cc;
                    list->cells[list->count].is_special =
                        (val == (uint8_t)CARD_CELL_SPECIAL) ? 1u : 0u;
                    list->count++;

                    if (rr < list->min_r) list->min_r = (int8_t)rr;
                    if (rr > list->max_r) list->max_r = (int8_t)rr;
                    if (cc < list->min_c) list->min_c = (int8_t)cc;
                    if (cc > list->max_c) list->max_c = (int8_t)cc;
                }
            }
        }

        if (deduplicate && list->count > 0u) {
            uint8_t ci;
            int32_t prev;
            bool is_dup = false;

            for (ci = 0u; ci < list->count; ++ci) {
                int32_t nr = list->cells[ci].dr - list->min_r;
                int32_t nc = list->cells[ci].dc - list->min_c;
                norm_grids[rot][nr][nc] = list->cells[ci].is_special ? 2u : 1u;
            }

            for (prev = 0; prev < rot; ++prev) {
                if (out_rots[prev].count == list->count &&
                    memcmp(norm_grids[rot], norm_grids[prev], sizeof(norm_grids[0])) == 0) {
                    is_dup = true;
                    break;
                }
            }

            if (is_dup) {
                list->count = 0u;
            }
        }
    }
}

static void tt_build_card_rotations(
    const HandCardInfo_t hand[TT_HAND_CARD_COUNT],
    bool deduplicate
) {
    int32_t slot;
    for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
        tt_build_rotations_from_grid(
            hand[slot].grid,
            hand[slot].valid != 0u,
            s_rot_cells[slot],
            deduplicate
        );
    }
}

static void tt_summarize_board(
    const uint8_t *board,
    int8_t fallback_cr,
    int8_t fallback_cc,
    BoardSummary_t *sum
) {
    int32_t r, c;
    int32_t enemy_sum_r = 0;
    int32_t enemy_sum_c = 0;
    int32_t enemy_cnt = 0;

    sum->my_min_r = TT_BOARD_MAX_SIZE;
    sum->my_max_r = -1;
    sum->my_min_c = TT_BOARD_MAX_SIZE;
    sum->my_max_c = -1;
    sum->has_my_tile = false;

    sum->sp_min_r = TT_BOARD_MAX_SIZE;
    sum->sp_max_r = -1;
    sum->sp_min_c = TT_BOARD_MAX_SIZE;
    sum->sp_max_c = -1;
    sum->has_my_sp = false;

    sum->has_enemy_tile = false;
    sum->enemy_min_r = TT_BOARD_MAX_SIZE;
    sum->enemy_max_r = -1;
    sum->enemy_min_c = TT_BOARD_MAX_SIZE;
    sum->enemy_max_c = -1;
    sum->en_sp_min_r = TT_BOARD_MAX_SIZE;
    sum->en_sp_max_r = -1;
    sum->en_sp_min_c = TT_BOARD_MAX_SIZE;
    sum->en_sp_max_c = -1;
    sum->has_enemy_sp = false;
    sum->my_best_enemy_dist = 99;
    sum->has_bfs_maps = false;
    sum->has_contested_empty = false;
    sum->my_best_en_bfs_dist = 0xFFu;
    sum->unact_sp_count = 0u;
    sum->enemy_unact_sp_count = 0u;
    sum->enemy_act_sp_count = 0u;
    sum->resolved_enemy_sp = 0u;
    sum->playable_cells = 0u;
    sum->empty_cells = 0u;
    sum->total_sp_tiles = 0u;

    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            uint8_t cell = board[TT_B_IDX(r, c)];
            if (cell != (uint8_t)CELL_WALL) {
                sum->playable_cells++;
            }
            if (cell == (uint8_t)CELL_EMPTY) {
                sum->empty_cells++;
            } else if (cell == (uint8_t)CELL_MY_NORMAL || cell == (uint8_t)CELL_MY_SPECIAL) {
                sum->has_my_tile = true;
                if (r < sum->my_min_r) sum->my_min_r = (int8_t)r;
                if (r > sum->my_max_r) sum->my_max_r = (int8_t)r;
                if (c < sum->my_min_c) sum->my_min_c = (int8_t)c;
                if (c > sum->my_max_c) sum->my_max_c = (int8_t)c;

                if (cell == (uint8_t)CELL_MY_SPECIAL) {
                    uint8_t filled = tt_count_filled_8nb(board, r, c);
                    sum->total_sp_tiles++;
                    sum->has_my_sp = true;
                    if (r < sum->sp_min_r) sum->sp_min_r = (int8_t)r;
                    if (r > sum->sp_max_r) sum->sp_max_r = (int8_t)r;
                    if (c < sum->sp_min_c) sum->sp_min_c = (int8_t)c;
                    if (c > sum->sp_max_c) sum->sp_max_c = (int8_t)c;

                    if (filled < 8u && sum->unact_sp_count < TT_MAX_TRACKED_SP) {
                        sum->unact_sp[sum->unact_sp_count].r = (int8_t)r;
                        sum->unact_sp[sum->unact_sp_count].c = (int8_t)c;
                        sum->unact_sp[sum->unact_sp_count].filled_before = filled;
                        sum->unact_sp_count++;
                    }
                }
            } else if (cell == (uint8_t)CELL_ENEMY_NORMAL || cell == (uint8_t)CELL_ENEMY_SPECIAL) {
                sum->has_enemy_tile = true;
                if (r < sum->enemy_min_r) sum->enemy_min_r = (int8_t)r;
                if (r > sum->enemy_max_r) sum->enemy_max_r = (int8_t)r;
                if (c < sum->enemy_min_c) sum->enemy_min_c = (int8_t)c;
                if (c > sum->enemy_max_c) sum->enemy_max_c = (int8_t)c;
                enemy_sum_r += r;
                enemy_sum_c += c;
                enemy_cnt++;

                if (cell == (uint8_t)CELL_ENEMY_SPECIAL) {
                    uint8_t filled = tt_count_filled_8nb(board, r, c);
                    sum->total_sp_tiles++;
                    sum->has_enemy_sp = true;
                    if (r < sum->en_sp_min_r) sum->en_sp_min_r = (int8_t)r;
                    if (r > sum->en_sp_max_r) sum->en_sp_max_r = (int8_t)r;
                    if (c < sum->en_sp_min_c) sum->en_sp_min_c = (int8_t)c;
                    if (c > sum->en_sp_max_c) sum->en_sp_max_c = (int8_t)c;
                    if (filled == 8u) {
                        sum->enemy_act_sp_count++;
                    } else if (sum->enemy_unact_sp_count < TT_MAX_TRACKED_SP) {
                        sum->enemy_unact_sp[sum->enemy_unact_sp_count].r = (int8_t)r;
                        sum->enemy_unact_sp[sum->enemy_unact_sp_count].c = (int8_t)c;
                        sum->enemy_unact_sp[sum->enemy_unact_sp_count].filled_before = filled;
                        sum->enemy_unact_sp_count++;
                    }
                }
            }
        }
    }

    if (enemy_cnt > 0) {
        sum->enemy_cr = enemy_sum_r / enemy_cnt;
        sum->enemy_cc = enemy_sum_c / enemy_cnt;
    } else {
        sum->enemy_cr = (int32_t)fallback_cr;
        sum->enemy_cc = (int32_t)fallback_cc;
    }

    /* Compute current closest MY tile distance to enemy centroid (for frontier reach extension) */
    if (sum->has_my_tile && sum->has_enemy_tile) {
        for (r = sum->my_min_r; r <= sum->my_max_r; ++r) {
            for (c = sum->my_min_c; c <= sum->my_max_c; ++c) {
                uint8_t cell = board[TT_B_IDX(r, c)];
                if (cell == (uint8_t)CELL_MY_NORMAL || cell == (uint8_t)CELL_MY_SPECIAL) {
                    int32_t d = tt_abs_i32(r - sum->enemy_cr) + tt_abs_i32(c - sum->enemy_cc);
                    if (d < sum->my_best_enemy_dist) {
                        sum->my_best_enemy_dist = d;
                    }
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------- */
/* Legality & In-Place Move Evaluation                                        */
/* -------------------------------------------------------------------------- */

static bool tt_is_placement_valid_for(
    const uint8_t *board,
    const CardCellList_t *list,
    int32_t r0,
    int32_t c0,
    bool use_sp,
    bool for_enemy
) {
    uint8_t norm_t = for_enemy ? (uint8_t)CELL_ENEMY_NORMAL : (uint8_t)CELL_MY_NORMAL;
    uint8_t spec_t = for_enemy ? (uint8_t)CELL_ENEMY_SPECIAL : (uint8_t)CELL_MY_SPECIAL;
    bool has_anchor_adj = false;
    uint8_t i;

    if (list->count == 0u) {
        return false;
    }

    if ((r0 + list->min_r) < 0 || (r0 + list->max_r) >= TT_BOARD_MAX_SIZE ||
        (c0 + list->min_c) < 0 || (c0 + list->max_c) >= TT_BOARD_MAX_SIZE) {
        return false;
    }

    for (i = 0u; i < list->count; ++i) {
        int32_t r = r0 + list->cells[i].dr;
        int32_t c = c0 + list->cells[i].dc;
        uint8_t cell = board[TT_B_IDX(r, c)];

        if (!use_sp) {
            if (cell != (uint8_t)CELL_EMPTY) {
                return false;
            }
        } else {
            if (cell != (uint8_t)CELL_EMPTY &&
                cell != (uint8_t)CELL_MY_NORMAL &&
                cell != (uint8_t)CELL_ENEMY_NORMAL) {
                return false;
            }
        }

        if (!has_anchor_adj) {
            int32_t k;
            for (k = 0; k < 8; ++k) {
                int32_t nr = r + s_dr8[k];
                int32_t nc = c + s_dc8[k];
                uint8_t nb;
                if (!tt_in_bounds(nr, nc)) {
                    continue;
                }
                nb = board[TT_B_IDX(nr, nc)];
                if (!use_sp) {
                    if (nb == norm_t || nb == spec_t) {
                        has_anchor_adj = true;
                        break;
                    }
                } else {
                    if (nb == spec_t) {
                        has_anchor_adj = true;
                        break;
                    }
                }
            }
        }
    }

    return has_anchor_adj;
}

static inline bool tt_is_valid_placement_fast(
    const uint8_t *board,
    const CardCellList_t *list,
    int32_t r0,
    int32_t c0,
    bool use_sp
) {
    return tt_is_placement_valid_for(board, list, r0, c0, use_sp, false);
}

static int32_t tt_near_sp_bonus(uint8_t filled) {
    if (filled == 5u) return 1;
    if (filled == 6u) return 2;
    if (filled == 7u) return 4;
    return 0;
}

/* Returns true if at least one empty 8-neighbor of (sr, sc) is NOT an isolated 1-cell dead hole.
 * Prevents rewarding 6/8->7/8 SP charging when the final empty neighbor can never be filled normally. */
static bool tt_sp_has_viable_empty_nb(const uint8_t *board, int32_t sr, int32_t sc) {
    int32_t k;
    for (k = 0; k < 8; ++k) {
        int32_t er = sr + s_dr8[k];
        int32_t ec = sc + s_dc8[k];
        int32_t j;
        if (!tt_in_bounds(er, ec) || board[TT_B_IDX(er, ec)] != (uint8_t)CELL_EMPTY) {
            continue;
        }
        for (j = 0; j < 8; ++j) {
            int32_t nr = er + s_dr8[j];
            int32_t nc = ec + s_dc8[j];
            if (tt_in_bounds(nr, nc) && board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_EMPTY) {
                return true;
            }
        }
    }
    return false;
}

static int32_t tt_effective_near_sp_bonus(
    const uint8_t *board,
    int32_t sr,
    int32_t sc,
    uint8_t filled,
    bool can_fill_1cell
) {
    int32_t b = tt_near_sp_bonus(filled);
    if (b > 0 && !can_fill_1cell && filled >= 6u && !tt_sp_has_viable_empty_nb(board, sr, sc)) {
        return 0;
    }
    return b;
}

/* Populate s_base_dist_my / s_base_dist_en once per turn and return raw base territory metric */
static int32_t tt_populate_base_bfs(const uint8_t *board, uint8_t turn_left, BoardSummary_t *sum) {
    int32_t idx;
    int32_t my_owned = 0;
    int32_t en_owned = 0;
    int32_t my_excl = 0;
    int32_t en_excl = 0;
    int32_t voronoi = 0;
    uint8_t best_en_d = 0xFFu;
    bool has_contested = false;
    uint8_t eff_t = (turn_left > 0u) ? turn_left : 12u;

    tt_bfs_empty_distances(board, false, s_base_dist_my);
    tt_bfs_empty_distances(board, true, s_base_dist_en);

    for (idx = 0; idx < TT_BOARD_FLAT_SIZE; ++idx) {
        uint8_t cell = board[idx];
        uint8_t dm, de;
        if (cell == (uint8_t)CELL_MY_NORMAL || cell == (uint8_t)CELL_MY_SPECIAL) {
            my_owned++;
            continue;
        }
        if (cell == (uint8_t)CELL_ENEMY_NORMAL || cell == (uint8_t)CELL_ENEMY_SPECIAL) {
            en_owned++;
            continue;
        }
        if (cell != (uint8_t)CELL_EMPTY) {
            continue;
        }
        dm = s_base_dist_my[idx];
        de = s_base_dist_en[idx];
        if (dm == 1u && de < best_en_d) {
            best_en_d = de;
        }
        if (dm != 0xFFu && de == 0xFFu) {
            my_excl++;
        } else if (de != 0xFFu && dm == 0xFFu) {
            en_excl++;
        } else if (dm != 0xFFu && de != 0xFFu) {
            has_contested = true;
            voronoi += tt_voronoi_cell_score(dm, de);
        }
    }

    sum->has_bfs_maps = true;
    sum->has_contested_empty = has_contested;
    sum->my_best_en_bfs_dist = best_en_d;
    return tt_combine_territory_metric(
        my_owned,
        en_owned,
        my_excl,
        en_excl,
        voronoi,
        eff_t,
        eff_t,
        !has_contested,
        tt_is_compact_board(sum->playable_cells) ? 6u : (uint8_t)TT_EXCL_CELLS_PER_TURN
    );
}

/* Score how strong a newly placed MY special tile is as a late-game Special Attack launchpad.
 * ONLY rewards actual enemy ink (and enemy-adjacent front-line cells), never empty backyards! */
static int32_t tt_eval_sp_anchor_value(
    const uint8_t *board,
    const uint8_t *base_dist_en,
    int32_t sr,
    int32_t sc
) {
    int32_t dr, dc;
    int32_t val = 0;
    for (dr = -2; dr <= 2; ++dr) {
        int32_t r = sr + dr;
        if (r < 0 || r >= TT_BOARD_MAX_SIZE) {
            continue;
        }
        for (dc = -2; dc <= 2; ++dc) {
            int32_t c = sc + dc;
            int32_t idx;
            uint8_t cell;
            if ((dr == 0 && dc == 0) || c < 0 || c >= TT_BOARD_MAX_SIZE) {
                continue;
            }
            idx = TT_B_IDX(r, c);
            cell = board[idx];
            if (cell == (uint8_t)CELL_ENEMY_NORMAL) {
                val += 3;
            } else if (cell == (uint8_t)CELL_EMPTY && base_dist_en != NULL && base_dist_en[idx] <= 2u) {
                val += 1;
            }
        }
    }
    return tt_min_i32(val, 24);
}

static int32_t tt_effective_sp_unit_penalty(
    const AI_StageWeights_t *w,
    uint8_t turn_left,
    uint8_t available_sp
) {
    int32_t p = w->p_sp_unit;
    if (turn_left == 1u) {
        return 0; /* Final turn: unspent SP is worth 0 */
    }
    if (turn_left == 2u && available_sp >= 6u) {
        /* Surplus SP on Turn 2: enough to double-nuke Turn 2 and Turn 1 */
        return p / 4;
    }
    if (turn_left > 1u) {
        int32_t max_usable = (int32_t)turn_left * 4;
        if ((int32_t)available_sp >= max_usable + 2) {
            return p / 4;
        }
        if ((int32_t)available_sp >= (int32_t)turn_left * 3) {
            return p / 2;
        }
        /* Non-surplus mid-game SP discipline: discourage premature SP dumping on Turns 8..7
         * before endgame nuking / SP accumulation (leaves T6 exact for unit tests). */
        if (turn_left == 8u) {
            p = (p * 155) / 100;
        } else if (turn_left == 7u) {
            p = (p * 130) / 100;
        }
    }
    return p;
}

/* Optimization 4: In-place place -> tactical multi-dim score -> rollback (zero memcpy) */
static int32_t tt_evaluate_move_inplace(
    uint8_t *board,
    const BoardSummary_t *sum,
    const CardCellList_t *list,
    uint8_t sp_cost,
    uint8_t turn_left,
    uint8_t available_sp,
    uint32_t hand_big_sp_mask,
    int32_t r0,
    int32_t c0,
    bool use_sp,
    bool can_fill_1cell,
    bool can_fill_2cell,
    const AI_StageWeights_t *w,
    AI_ScoreBreakdown_t *out_bd
) {
    uint8_t saved[TT_MAX_CARD_CELLS];
    uint8_t i;
    int32_t net_area = 0;
    int32_t effective_cells = 0;
    int32_t enemy_overwritten = 0;
    int32_t adv_sum = 0;
    int32_t cand_min_dist = 99;
    int32_t cand_min_en_bfs = 255;
    int32_t forward_cells = 0;
    int32_t contest_units = 0;
    int32_t clash_d1 = 0;
    int32_t clash_d2 = 0;
    int32_t block_hits = 0;
    int32_t sp_gained = 0;
    int32_t near_sp_delta = 0;
    int32_t enemy_sp_pen = 0;
    int32_t sp_anchor_val = 0;
    int32_t dead_1_count = 0;
    int32_t dead_2_count = 0;
    bool is_last_turn = (turn_left == 1u);

    /* 1. Write cells in-place while saving originals and accumulating area/advance/frontier */
    for (i = 0u; i < list->count; ++i) {
        int32_t r = r0 + list->cells[i].dr;
        int32_t c = c0 + list->cells[i].dc;
        int32_t idx = TT_B_IDX(r, c);
        uint8_t prev = board[idx];
        int32_t mdist;
        int32_t prox;

        saved[i] = prev;

        if (prev == (uint8_t)CELL_EMPTY) {
            net_area += 1;
            effective_cells += 1;
        } else if (prev == (uint8_t)CELL_ENEMY_NORMAL) {
            net_area += 2;
            effective_cells += 1;
            enemy_overwritten += 1;
        }

        /* Do not reward advance/frontier for cells that merely overwrite our OWN tiles */
        if (prev != (uint8_t)CELL_MY_NORMAL) {
            mdist = tt_abs_i32(r - sum->enemy_cr) + tt_abs_i32(c - sum->enemy_cc);
            prox = 32 - mdist;
            if (prox > 0) {
                adv_sum += prox;
            }
            if (sum->has_enemy_tile) {
                if (mdist < cand_min_dist) {
                    cand_min_dist = mdist;
                }
                if (mdist < sum->my_best_enemy_dist) {
                    forward_cells++;
                }
                if (sum->has_bfs_maps) {
                    uint8_t de = s_base_dist_en[idx];
                    uint8_t dm = s_base_dist_my[idx];
                    if (prev == (uint8_t)CELL_EMPTY) {
                        if ((int32_t)de < cand_min_en_bfs) {
                            cand_min_en_bfs = (int32_t)de;
                        }
                        if (de == 1u) {
                            clash_d1++;
                            /* Smaller cards win simultaneous collisions; giant cards (>=12) lose them! */
                            if (!use_sp && list->count >= 12u) {
                                contest_units += 1;
                            } else if (!use_sp && list->count == 11u) {
                                contest_units += 2;
                            } else {
                                contest_units += 4;
                            }
                        } else if (de == 2u) {
                            contest_units += 3; /* Frontline clash zone */
                            if (!use_sp && list->count >= 12u) {
                                clash_d2++;
                            }
                        } else if (de != 0xFFu && (dm == 0xFFu || de < dm)) {
                            contest_units += 2; /* Invading enemy Voronoi half */
                        } else if (de != 0xFFu && de == dm) {
                            contest_units += 1; /* Contested midline */
                        } else if (de == 0xFFu && sum->has_contested_empty && turn_left >= 5u) {
                            contest_units -= 2; /* Save already-sealed backyard for later turns */
                        }
                    } else if (prev == (uint8_t)CELL_ENEMY_NORMAL) {
                        cand_min_en_bfs = 0;
                        contest_units += 3;
                    }
                }
            }
        }

        board[idx] = list->cells[i].is_special
                         ? (uint8_t)CELL_MY_SPECIAL
                         : (uint8_t)CELL_MY_NORMAL;
    }

    /* 2. Check existing unactivated MY special tiles (skipped on Turn 1: gained SP unusable) */
    if (!is_last_turn) {
        for (i = 0u; i < sum->unact_sp_count; ++i) {
            uint8_t filled_after = tt_count_filled_8nb(board, sum->unact_sp[i].r, sum->unact_sp[i].c);
            if (filled_after == 8u) {
                sp_gained += 1;
            } else if (filled_after > sum->unact_sp[i].filled_before) {
                int32_t b_after = tt_effective_near_sp_bonus(
                    board, sum->unact_sp[i].r, sum->unact_sp[i].c, filled_after, can_fill_1cell
                );
                near_sp_delta += (b_after - tt_near_sp_bonus(sum->unact_sp[i].filled_before));
            }
        }

        /* 2b. Anti-enemy-SP feeding: penalize completing or charging enemy unactivated specials */
        if (w->p_enemy_sp > 0) {
            for (i = 0u; i < sum->enemy_unact_sp_count; ++i) {
                uint8_t filled_before = sum->enemy_unact_sp[i].filled_before;
                uint8_t filled_after =
                    tt_count_filled_8nb(board, sum->enemy_unact_sp[i].r, sum->enemy_unact_sp[i].c);
                if (filled_after > filled_before) {
                    if (filled_after == 8u) {
                        enemy_sp_pen += w->p_enemy_sp;
                    } else {
                        int32_t near_d = tt_near_sp_bonus(filled_after) - tt_near_sp_bonus(filled_before);
                        if (near_d > 0) {
                            enemy_sp_pen += (near_d * w->p_enemy_sp) / 6;
                        }
                    }
                }
            }
        }
    }

    /* 3. Check newly placed special cells, blocking/wall-sealing, SP anchors, and dead holes */
    {
        uint32_t stamp = tt_next_stamp();
        for (i = 0u; i < list->count; ++i) {
            int32_t r = r0 + list->cells[i].dr;
            int32_t c = c0 + list->cells[i].dc;
            int32_t k, d;

            if (list->cells[i].is_special && !is_last_turn) {
                uint8_t filled = tt_count_filled_8nb(board, r, c);
                if (filled == 8u) {
                    sp_gained += 1;
                } else {
                    near_sp_delta += tt_effective_near_sp_bonus(board, r, c, filled, can_fill_1cell);
                }
                if (w->w_sp_anchor > 0) {
                    sp_anchor_val += tt_eval_sp_anchor_value(
                        board,
                        sum->has_bfs_maps ? s_base_dist_en : NULL,
                        r,
                        c
                    );
                    if (tt_is_compact_board(sum->playable_cells) &&
                        sum->has_bfs_maps &&
                        s_base_dist_en[TT_B_IDX(r, c)] <= 3u) {
                        /* Contested center MY_SPECIAL acts as a permanent shield on compact boards */
                        sp_anchor_val += 6;
                    }
                }
            }

            /* Orthogonal wall/enemy-normal sealing: ONLY count for newly claimed EMPTY cells!
             * In Special Attacks, overwritten enemy/own cells sitting inside enemy ink are NOT
             * sealing empty space and must not receive inflated +100/edge block bonuses. */
            if (saved[i] == (uint8_t)CELL_EMPTY) {
                for (d = 0; d < 4; ++d) {
                    int32_t nr = r + s_dr4[d];
                    int32_t nc = c + s_dc4[d];
                    if (!tt_in_bounds(nr, nc) || board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_WALL) {
                        block_hits += 1;
                    } else if (board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_ENEMY_NORMAL) {
                        block_hits += 2;
                    }
                }
            }

            /* 8-neighbor empty cells -> 1-cell dead holes & 2-cell dead pockets */
            if (!can_fill_1cell || !can_fill_2cell) {
                for (k = 0; k < 8; ++k) {
                    int32_t er = r + s_dr8[k];
                    int32_t ec = c + s_dc8[k];
                    int32_t nb_k;
                    int32_t empty_nb_cnt = 0;
                    int32_t single_nr = -1;
                    int32_t single_nc = -1;

                    if (!tt_in_bounds(er, ec) || board[TT_B_IDX(er, ec)] != (uint8_t)CELL_EMPTY) {
                        continue;
                    }
                    if (s_visit_stamp[er][ec] == stamp) {
                        continue;
                    }
                    s_visit_stamp[er][ec] = stamp;

                    for (nb_k = 0; nb_k < 8; ++nb_k) {
                        int32_t nnr = er + s_dr8[nb_k];
                        int32_t nnc = ec + s_dc8[nb_k];
                        if (tt_in_bounds(nnr, nnc) && board[TT_B_IDX(nnr, nnc)] == (uint8_t)CELL_EMPTY) {
                            empty_nb_cnt++;
                            single_nr = nnr;
                            single_nc = nnc;
                            if (empty_nb_cnt > 1) {
                                break;
                            }
                        }
                    }

                    if (empty_nb_cnt == 0) {
                        if (!can_fill_1cell) {
                            dead_1_count++;
                        }
                    } else if (empty_nb_cnt == 1 && !can_fill_2cell) {
                        int32_t nb2_empty = 0;
                        for (nb_k = 0; nb_k < 8; ++nb_k) {
                            int32_t m_r = single_nr + s_dr8[nb_k];
                            int32_t m_c = single_nc + s_dc8[nb_k];
                            if (tt_in_bounds(m_r, m_c) && board[TT_B_IDX(m_r, m_c)] == (uint8_t)CELL_EMPTY) {
                                nb2_empty++;
                                if (nb2_empty > 1) {
                                    break;
                                }
                            }
                        }
                        if (nb2_empty == 1) {
                            s_visit_stamp[single_nr][single_nc] = stamp;
                            dead_2_count++;
                        }
                    }
                }
            }
        }
    }

    /* 4. Rollback in-place board changes */
    for (i = 0u; i < list->count; ++i) {
        int32_t r = r0 + list->cells[i].dr;
        int32_t c = c0 + list->cells[i].dc;
        board[TT_B_IDX(r, c)] = saved[i];
    }

    /* 5. Compute fixed-point int32 score */
    {
        int32_t avg_adv = (effective_cells > 0) ? (adv_sum / effective_cells) : 0;
        int32_t frontier_units;
        int32_t eff_p_sp = tt_effective_sp_unit_penalty(w, turn_left, available_sp);
        int32_t sp_unlock_bonus = 0;

        if (sum->has_bfs_maps && sum->my_best_en_bfs_dist != 0xFFu) {
            int32_t bfs_reach = (cand_min_en_bfs < (int32_t)sum->my_best_en_bfs_dist)
                                    ? ((int32_t)sum->my_best_en_bfs_dist - cand_min_en_bfs)
                                    : 0;
            frontier_units = (bfs_reach * 3) + contest_units;
        } else {
            int32_t reach_gain = (sum->has_enemy_tile && cand_min_dist < sum->my_best_enemy_dist)
                                     ? (sum->my_best_enemy_dist - cand_min_dist)
                                     : 0;
            frontier_units = (reach_gain * 3) + forward_cells;
        }

        /* Normal move SP-threshold unlock bonus (e.g. reaching 4 SP to unlock a 10c/4sp card) */
        if (!use_sp && !is_last_turn && sp_gained > 0 && hand_big_sp_mask != 0u) {
            uint8_t k;
            for (k = 1u; k <= (uint8_t)sp_gained; ++k) {
                uint32_t sp_lvl = (uint32_t)available_sp + (uint32_t)k;
                if (sp_lvl <= 30u && ((hand_big_sp_mask & (1u << sp_lvl)) != 0u)) {
                    sp_unlock_bonus = w->w_sp_gain / 4;
                    break;
                }
            }
        }

        int32_t big_cells = effective_cells;
        if (!use_sp && sum->has_bfs_maps && list->count >= 12u) {
            /* Strip w_big_card from immediate clash cells on giant normal cards (>=12c) */
            if (tt_is_compact_board(sum->playable_cells) && turn_left >= 10u) {
                big_cells = tt_max_i32(0, effective_cells - clash_d1 - (clash_d2 / 2));
            } else {
                big_cells = tt_max_i32(0, effective_cells - clash_d1);
            }
        }

        int32_t area_s = (net_area * w->w_area) + (enemy_overwritten * w->w_enemy_overwrite);
        int32_t big_s = big_cells * w->w_big_card;
        int32_t sp_s = sp_gained * w->w_sp_gain + sp_unlock_bonus;
        int32_t near_s = near_sp_delta * w->w_near_sp;
        int32_t adv_s = avg_adv * w->w_advance;
        int32_t blk_s = block_hits * w->w_block;
        int32_t fr_s = (frontier_units * w->w_frontier) / 2;
        int32_t anchor_s = (sp_anchor_val * w->w_sp_anchor) / 4;
        int32_t sp_pen = use_sp ? ((int32_t)sp_cost * eff_p_sp) : 0;
        if (use_sp && turn_left >= 3u && w->p_sp_waste > 0) {
            if ((int32_t)available_sp < (int32_t)turn_left * 3 &&
                enemy_overwritten <= 2 &&
                sp_gained == 0) {
                sp_pen += (3 - enemy_overwritten) * (w->p_sp_waste / 3);
            } else if ((int32_t)available_sp < (int32_t)turn_left * 3 &&
                       list->count <= 5u &&
                       enemy_overwritten <= 3 &&
                       sp_gained <= (int32_t)sp_cost) {
                /* Close the sp_gained==1 loophole for 3c/1sp micro SPs that paint few cells */
                sp_pen += ((4 - enemy_overwritten) * w->p_sp_waste) / 2;
            }
            if (list->count <= 5u &&
                sp_gained <= (int32_t)sp_cost &&
                ((uint32_t)available_sp + 1u) <= 30u &&
                ((hand_big_sp_mask & (1u << ((uint32_t)available_sp + 1u))) != 0u)) {
                /* Preserve SP when 1 SP short of unlocking a >=8c finisher */
                sp_pen += w->p_sp_waste;
            }
        }
        int32_t hole_pen = dead_1_count * w->p_dead_hole_1 + dead_2_count * w->p_dead_hole_2;

        int32_t total = area_s + big_s + sp_s + near_s + adv_s + blk_s + fr_s + anchor_s
                        - sp_pen - hole_pen - enemy_sp_pen;

        if (out_bd != NULL) {
            out_bd->area_score = area_s;
            out_bd->sp_gain_score = sp_s;
            out_bd->near_sp_score = near_s;
            out_bd->advance_score = adv_s;
            out_bd->block_score = blk_s;
            out_bd->sp_cost_penalty = sp_pen;
            out_bd->dead_hole_penalty = hole_pen;
            out_bd->frontier_score = fr_s;
            out_bd->territory_score = 0; /* Populated in Stage 1.5 BFS pass */
            out_bd->enemy_sp_penalty = enemy_sp_pen;
            out_bd->sp_anchor_score = anchor_s;
            out_bd->ply1_score = total;
            out_bd->ply2_score = 0;
            out_bd->mobility_score = 0;
            out_bd->adversarial_score = 0;
            out_bd->nnue_score = 0;
        }
        return total;
    }
}

static void tt_check_micro_exemption(
    const TableturfStatePacket_t *state,
    int32_t excluded_slot,
    bool *can_fill_1cell,
    bool *can_fill_2cell
) {
    bool has_1 = (state->deck_info.has_1cell_card == 1u);
    bool has_2 = (state->deck_info.has_2cell_card == 1u);
    int32_t s;

    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        if (s == excluded_slot || !state->hand[s].valid) {
            continue;
        }
        if (state->hand[s].cell_count == 1u) {
            has_1 = true;
        } else if (state->hand[s].cell_count == 2u) {
            has_2 = true;
        }
    }

    *can_fill_1cell = has_1;
    *can_fill_2cell = (has_1 || has_2);
}

static int32_t tt_compute_pass_score(
    const AI_StageWeights_t *w,
    const HandCardInfo_t hand[TT_HAND_CARD_COUNT],
    uint8_t my_sp,
    uint8_t turn_left,
    int32_t excluded_slot
) {
    int32_t base;
    int32_t s;

    /* On final turn, passing yields +1 unusable SP -> strongly discourage unless forced */
    if (turn_left == 1u && w->pass_threshold < 10000) {
        return -100000;
    }

    base = w->pass_threshold + w->w_sp_gain;
    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        if (s == excluded_slot || !hand[s].valid) {
            continue;
        }
        if (hand[s].sp_cost > 0u && hand[s].sp_cost == (uint8_t)(my_sp + 1u)) {
            base += (w->w_sp_gain / 4);
            break;
        }
    }
    return base;
}

/* -------------------------------------------------------------------------- */
/* Candidate Pool Management (Diverse Slot + SP + Global Pool)                */
/* -------------------------------------------------------------------------- */

static bool tt_same_move(const AI_Decision_t *a, const AI_Decision_t *b) {
    return (a->card_slot == b->card_slot) &&
           (a->rotation == b->rotation) &&
           (a->use_sp == b->use_sp) &&
           (a->anchor_row == b->anchor_row) &&
           (a->anchor_col == b->anchor_col);
}

static void tt_insert_beam(
    AI_Decision_t *pool,
    int32_t *pool_count,
    int32_t max_k,
    const AI_Decision_t *cand
) {
    int32_t pos = *pool_count;
    if (pos == max_k && cand->total_score <= pool[max_k - 1].total_score) {
        return;
    }
    if (pos < max_k) {
        (*pool_count)++;
    } else {
        pos = max_k - 1;
    }
    while (pos > 0 && cand->total_score > pool[pos - 1].total_score) {
        pool[pos] = pool[pos - 1];
        pos--;
    }
    pool[pos] = *cand;
}

static void tt_merge_unique(
    AI_Decision_t *dst,
    int32_t *dst_count,
    int32_t dst_cap,
    const AI_Decision_t *cand
) {
    int32_t i;
    for (i = 0; i < *dst_count; ++i) {
        if (tt_same_move(&dst[i], cand)) {
            return;
        }
    }
    if (*dst_count < dst_cap) {
        dst[(*dst_count)++] = *cand;
    }
}

static void tt_sort_desc(AI_Decision_t *arr, int32_t count) {
    int32_t i, j;
    for (i = 1; i < count; ++i) {
        AI_Decision_t key = arr[i];
        j = i - 1;
        while (j >= 0 && arr[j].total_score < key.total_score) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

static uint8_t tt_resolve_enemy_sp(
    const TableturfStatePacket_t *state,
    const BoardSummary_t *sum
) {
    if (state->deck_info.enemy_sp != TT_DECK_UNKNOWN && state->deck_info.enemy_sp <= 30u) {
        return state->deck_info.enemy_sp;
    }
    if (state->turn_left >= 11u) {
        return 0u;
    }
    return (uint8_t)tt_min_i32((int32_t)sum->enemy_act_sp_count, 5);
}

static uint8_t tt_estimate_sp_after_move(
    const uint8_t *board_after,
    const BoardSummary_t *sum,
    const CardCellList_t *list,
    int32_t anchor_row,
    int32_t anchor_col,
    uint8_t sp_before,
    uint8_t sp_cost,
    bool use_sp
) {
    uint8_t sp_after = sp_before;
    uint8_t sp_gained = 0u;
    uint8_t ci;

    if (use_sp && sp_after >= sp_cost) {
        sp_after = (uint8_t)(sp_after - sp_cost);
    }
    for (ci = 0u; ci < sum->unact_sp_count; ++ci) {
        if (tt_count_filled_8nb(board_after, sum->unact_sp[ci].r, sum->unact_sp[ci].c) == 8u) {
            sp_gained++;
        }
    }
    for (ci = 0u; ci < list->count; ++ci) {
        if (list->cells[ci].is_special) {
            int32_t sr = anchor_row + list->cells[ci].dr;
            int32_t sc = anchor_col + list->cells[ci].dc;
            if (tt_count_filled_8nb(board_after, sr, sc) == 8u) {
                sp_gained++;
            }
        }
    }
    return ((uint32_t)sp_after + sp_gained <= 30u)
               ? (uint8_t)(sp_after + sp_gained)
               : 30u;
}

static int32_t tt_count_legal_capped_rots(
    const uint8_t *board,
    const CardCellList_t (*rots)[4],
    int32_t slot,
    int32_t anchor_min_r,
    int32_t anchor_max_r,
    int32_t anchor_min_c,
    int32_t anchor_max_c,
    bool use_sp,
    int32_t cap
) {
    int32_t found = 0;
    int32_t rot;
    int32_t terr_min_r = anchor_min_r - 1;
    int32_t terr_max_r = anchor_max_r + 1;
    int32_t terr_min_c = anchor_min_c - 1;
    int32_t terr_max_c = anchor_max_c + 1;

    for (rot = 0; rot < 4; ++rot) {
        const CardCellList_t *list = &rots[slot][rot];
        int32_t r0_min, r0_max, c0_min, c0_max;
        int32_t r0, c0;
        if (list->count == 0u) {
            continue;
        }
        r0_min = tt_max_i32(-list->min_r, terr_min_r - list->max_r);
        r0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_r, terr_max_r - list->min_r);
        c0_min = tt_max_i32(-list->min_c, terr_min_c - list->max_c);
        c0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_c, terr_max_c - list->min_c);

        for (r0 = r0_min; r0 <= r0_max; ++r0) {
            for (c0 = c0_min; c0 <= c0_max; ++c0) {
                if (tt_is_valid_placement_fast(board, list, r0, c0, use_sp)) {
                    found++;
                    if (found >= cap) {
                        return found;
                    }
                }
            }
        }
    }
    return found;
}

static int32_t tt_count_legal_capped(
    const uint8_t *board,
    int32_t slot,
    int32_t anchor_min_r,
    int32_t anchor_max_r,
    int32_t anchor_min_c,
    int32_t anchor_max_c,
    bool use_sp,
    int32_t cap
) {
    return tt_count_legal_capped_rots(
        board, (const CardCellList_t (*)[4])s_rot_cells, slot,
        anchor_min_r, anchor_max_r, anchor_min_c, anchor_max_c, use_sp, cap
    );
}

static bool tt_card_can_sp_geo(
    const uint8_t *board,
    const BoardSummary_t *sum,
    const HandCardInfo_t *card,
    int32_t slot
) {
    if (!sum->has_my_sp || card->sp_cost == 0u) {
        return false;
    }
    return (tt_count_legal_capped(
        board, slot, sum->sp_min_r, sum->sp_max_r, sum->sp_min_c, sum->sp_max_c, true, 1
    ) > 0);
}

static int32_t tt_score_pass_discard_card(
    const uint8_t *board,
    const BoardSummary_t *sum,
    const HandCardInfo_t *card,
    int32_t slot,
    uint8_t sp_next,
    uint8_t max_sp_reach,
    bool cramped,
    bool has_nm,
    int32_t legal_cnt,
    bool endgame_mode
) {
    int32_t cc = (int32_t)card->cell_count;
    uint8_t spc = card->sp_cost;
    bool can_sp_geo = tt_card_can_sp_geo(board, sum, card, slot);
    bool can_sp_next = (can_sp_geo && spc <= sp_next);
    bool sp_unreach = (spc == 0u || spc > max_sp_reach);

    if (!has_nm && !can_sp_geo) {
        return (endgame_mode ? 4500 : 4000) + cc * 20;
    }
    if (!has_nm && sp_unreach) {
        return (endgame_mode ? 3000 : 2800) + (int32_t)spc * 45 + cc * 15;
    }
    if (!has_nm) {
        if (endgame_mode) {
            return 1500 + (18 - cc) * 12;
        }
        if (!can_sp_next) {
            if (cramped) {
                return 1600 + ((int32_t)spc - (int32_t)sp_next) * 120 + cc * 12;
            }
            return 1000 + (18 - cc) * 8;
        }
        /* Protect unlockable/affordable SP finisher */
        return -400 + (18 - cc) * 15;
    }
    if (endgame_mode) {
        return (legal_cnt >= 0) ? (200 - tt_min_i32(legal_cnt, 150) + (18 - cc) * 12) : (200 + (18 - cc) * 12);
    }
    return 200 - tt_min_i32(legal_cnt, 200) + (18 - cc) * 8;
}

static uint8_t tt_pick_pass_discard_slot(
    const uint8_t *board,
    const BoardSummary_t *sum,
    const TableturfStatePacket_t *state,
    const int32_t slot_legal_counts[TT_HAND_CARD_COUNT],
    const int32_t slot_nm_counts[TT_HAND_CARD_COUNT]
) {
    uint8_t best_slot = 0u;
    int32_t best_discard_val = -2147483647;
    uint8_t sp_next = (state->my_sp < 30u) ? (uint8_t)(state->my_sp + 1u) : 30u;
    int32_t reach = (int32_t)state->my_sp + ((state->turn_left > 1u) ? ((int32_t)state->turn_left - 1) : 0) +
                    tt_min_i32((int32_t)sum->unact_sp_count, 2);
    uint8_t max_sp_reach = (uint8_t)tt_min_i32(30, reach);
    bool cramped = tt_is_compact_board(sum->playable_cells) || sum->empty_cells <= 45u || state->turn_left <= 6u;
    int32_t s;

    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        bool has_nm;
        int32_t val;
        if (!state->hand[s].valid) {
            continue;
        }
        has_nm = (slot_nm_counts != NULL) ? (slot_nm_counts[s] > 0) : (slot_legal_counts[s] > 0);
        val = tt_score_pass_discard_card(
            board, sum, &state->hand[s], s, sp_next, max_sp_reach, cramped,
            has_nm, slot_legal_counts[s], false
        );
        if (val > best_discard_val) {
            best_discard_val = val;
            best_slot = (uint8_t)s;
        }
    }
    return best_slot;
}

static int32_t tt_eval_candidate_mobility(
    const uint8_t *board_after,
    const TableturfStatePacket_t *state,
    const BoardSummary_t *sum,
    const AI_Decision_t *cand,
    const CardCellList_t *list,
    uint8_t sp_after,
    const int32_t slot_nm_counts[TT_HAND_CARD_COUNT],
    const AI_StageWeights_t *w
) {
    int32_t eff_mob = (tt_is_compact_board(sum->playable_cells) && w->w_mobility > 0)
                          ? tt_max_i32(w->w_mobility * 3, 90)
                          : w->w_mobility;
    int32_t mob_score = 0;
    int32_t os;
    int32_t card_r0 = (int32_t)cand->anchor_row + list->min_r;
    int32_t card_r1 = (int32_t)cand->anchor_row + list->max_r;
    int32_t card_c0 = (int32_t)cand->anchor_col + list->min_c;
    int32_t card_c1 = (int32_t)cand->anchor_col + list->max_c;
    int32_t cand_min_r = sum->has_my_tile ? tt_min_i32((int32_t)sum->my_min_r, card_r0) : card_r0;
    int32_t cand_max_r = sum->has_my_tile ? tt_max_i32((int32_t)sum->my_max_r, card_r1) : card_r1;
    int32_t cand_min_c = sum->has_my_tile ? tt_min_i32((int32_t)sum->my_min_c, card_c0) : card_c0;
    int32_t cand_max_c = sum->has_my_tile ? tt_max_i32((int32_t)sum->my_max_c, card_c1) : card_c1;

    /* 1. Endangered big-card urgency: clear >=7c cards before their last <=2 normal spots collapse */
    if (!cand->use_sp && state->hand[cand->card_slot].cell_count >= 7u && state->turn_left >= 3u) {
        int32_t nm = slot_nm_counts[cand->card_slot];
        int32_t cc = (int32_t)state->hand[cand->card_slot].cell_count;
        if (nm <= 2) {
            mob_score += (cc * eff_mob) / 3;
        }
    }

    /* 2. Post-move brick / squeeze guard for remaining >=6c hand cards */
    {
        int32_t played_cc = (int32_t)state->hand[cand->card_slot].cell_count;
        for (os = 0; os < TT_HAND_CARD_COUNT; ++os) {
            int32_t cc;
            int32_t after_nm;
            int32_t sp_cushion;
            int32_t big_div;
            if (os == (int32_t)cand->card_slot || !state->hand[os].valid) {
                continue;
            }
            cc = (int32_t)state->hand[os].cell_count;
            if (cc < 6 || slot_nm_counts[os] <= 0) {
                continue;
            }
            if (state->turn_left == 2u &&
                state->hand[os].sp_cost > 0u &&
                sp_after >= state->hand[os].sp_cost) {
                continue;
            }
            after_nm = tt_count_legal_capped(
                board_after, os, cand_min_r, cand_max_r, cand_min_c, cand_max_c, false, 4
            );
            sp_cushion = (state->hand[os].sp_cost > 0u && sp_after >= state->hand[os].sp_cost) ? 2 : 1;
            /* Shared-pocket big-card exemption: clearing our LARGEST >=10c card into a shared
             * pocket is strictly better than leaving it for a smaller card. */
            big_div = (!cand->use_sp && played_cc >= 10 && played_cc >= cc) ? 3 : 1;
            if (after_nm == 0) {
                mob_score -= (cc * eff_mob) / (2 * sp_cushion * big_div);
            } else if (after_nm == 1 && slot_nm_counts[os] >= 3) {
                mob_score -= (cc * eff_mob) / (5 * sp_cushion * big_div);
            }
        }
    }

    return mob_score;
}

/* Enumerate all legal placements; if diverse==true keeps top per-slot normal/SP + global */
static void tt_search_ply(
    uint8_t *board,
    const TableturfStatePacket_t *state,
    const BoardSummary_t *sum,
    const AI_StageWeights_t *stage_w,
    uint8_t turn_left,
    uint8_t available_sp,
    int32_t excluded_slot,
    bool diverse,
    AI_Decision_t *out_pool,
    int32_t *out_count,
    int32_t max_k,
    int32_t slot_legal_counts[TT_HAND_CARD_COUNT],
    int32_t slot_nm_counts[TT_HAND_CARD_COUNT]
) {
    AI_Decision_t slot_norm[TT_HAND_CARD_COUNT][TT_SLOT_TOP_K];
    AI_Decision_t slot_sp[TT_HAND_CARD_COUNT][TT_SLOT_TOP_K];
    int32_t slot_norm_cnt[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t slot_sp_cnt[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    AI_Decision_t wall_pool[TT_WALL_POOL_K];
    int32_t wall_scores[TT_WALL_POOL_K];
    int32_t wall_cnt = 0;
    AI_Decision_t front_pool[TT_FRONT_POOL_K];
    int32_t front_scores[TT_FRONT_POOL_K];
    int32_t front_cnt = 0;
    AI_Decision_t glob_pool[TT_MAX_BEAM_WIDTH];
    int32_t glob_cnt = 0;
    int32_t glob_cap = tt_min_i32(max_k, TT_MAX_BEAM_WIDTH);
    int32_t slot;

    *out_count = 0;

    if (slot_legal_counts != NULL) {
        for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
            slot_legal_counts[slot] = 0;
        }
    }
    if (slot_nm_counts != NULL) {
        for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
            slot_nm_counts[slot] = 0;
        }
    }

    for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
        bool can_fill_1 = false;
        bool can_fill_2 = false;
        uint32_t hand_big_sp_mask = 0u;
        int32_t other_s;
        int32_t sp_mode;

        if (slot == excluded_slot || !state->hand[slot].valid) {
            continue;
        }

        tt_check_micro_exemption(state, slot, &can_fill_1, &can_fill_2);
        for (other_s = 0; other_s < TT_HAND_CARD_COUNT; ++other_s) {
            if (other_s == slot || other_s == excluded_slot || !state->hand[other_s].valid) {
                continue;
            }
            if (state->hand[other_s].cell_count >= 8u &&
                state->hand[other_s].sp_cost >= 1u &&
                state->hand[other_s].sp_cost <= 30u) {
                hand_big_sp_mask |= (1u << state->hand[other_s].sp_cost);
            }
        }

        for (sp_mode = 0; sp_mode <= 1; ++sp_mode) {
            bool use_sp = (sp_mode == 1);
            int32_t terr_min_r, terr_max_r, terr_min_c, terr_max_c;
            int32_t rot;

            if (!use_sp) {
                if (!sum->has_my_tile) {
                    continue;
                }
                terr_min_r = sum->my_min_r - 1;
                terr_max_r = sum->my_max_r + 1;
                terr_min_c = sum->my_min_c - 1;
                terr_max_c = sum->my_max_c + 1;
            } else {
                if (!sum->has_my_sp ||
                    state->hand[slot].sp_cost == 0u ||
                    available_sp < state->hand[slot].sp_cost) {
                    continue;
                }
                terr_min_r = sum->sp_min_r - 1;
                terr_max_r = sum->sp_max_r + 1;
                terr_min_c = sum->sp_min_c - 1;
                terr_max_c = sum->sp_max_c + 1;
            }

            for (rot = 0; rot < 4; ++rot) {
                const CardCellList_t *list = &s_rot_cells[slot][rot];
                int32_t r0_min, r0_max, c0_min, c0_max;
                int32_t r0, c0;

                if (list->count == 0u) {
                    continue;
                }

                r0_min = tt_max_i32(-list->min_r, terr_min_r - list->max_r);
                r0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_r, terr_max_r - list->min_r);
                c0_min = tt_max_i32(-list->min_c, terr_min_c - list->max_c);
                c0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_c, terr_max_c - list->min_c);

                for (r0 = r0_min; r0 <= r0_max; ++r0) {
                    for (c0 = c0_min; c0 <= c0_max; ++c0) {
                        AI_Decision_t cand;
                        int32_t sc;
                        if (!tt_is_valid_placement_fast(board, list, r0, c0, use_sp)) {
                            continue;
                        }
                        if (slot_legal_counts != NULL) {
                            slot_legal_counts[slot]++;
                        }
                        if (slot_nm_counts != NULL && !use_sp) {
                            slot_nm_counts[slot]++;
                        }
                        memset(&cand, 0, sizeof(cand));
                        sc = tt_evaluate_move_inplace(
                            board,
                            sum,
                            list,
                            state->hand[slot].sp_cost,
                            turn_left,
                            available_sp,
                            hand_big_sp_mask,
                            r0,
                            c0,
                            use_sp,
                            can_fill_1,
                            can_fill_2,
                            stage_w,
                            &cand.breakdown
                        );
                        cand.action_type = (uint8_t)AI_ACTION_PLACE;
                        cand.card_slot = (uint8_t)slot;
                        cand.rotation = (uint8_t)rot;
                        cand.use_sp = use_sp ? 1u : 0u;
                        cand.anchor_row = (int8_t)r0;
                        cand.anchor_col = (int8_t)c0;
                        cand.total_score = sc;

                        if (!diverse) {
                            tt_insert_beam(out_pool, out_count, max_k, &cand);
                        } else {
                            tt_insert_beam(glob_pool, &glob_cnt, glob_cap, &cand);
                            if (!use_sp) {
                                tt_insert_beam(slot_norm[slot], &slot_norm_cnt[slot], TT_SLOT_TOP_K, &cand);
                                if (cand.breakdown.block_score > 0) {
                                    int32_t wsc = (cand.breakdown.block_score * 3) +
                                                  cand.breakdown.area_score -
                                                  cand.breakdown.dead_hole_penalty -
                                                  cand.breakdown.enemy_sp_penalty;
                                    int32_t wpos = wall_cnt;
                                    if (wpos < TT_WALL_POOL_K || wsc > wall_scores[TT_WALL_POOL_K - 1]) {
                                        if (wpos < TT_WALL_POOL_K) {
                                            wall_cnt++;
                                        } else {
                                            wpos = TT_WALL_POOL_K - 1;
                                        }
                                        while (wpos > 0 && wsc > wall_scores[wpos - 1]) {
                                            wall_scores[wpos] = wall_scores[wpos - 1];
                                            wall_pool[wpos] = wall_pool[wpos - 1];
                                            wpos--;
                                        }
                                        wall_scores[wpos] = wsc;
                                        wall_pool[wpos] = cand;
                                    }
                                }
                                if (cand.breakdown.frontier_score > 0) {
                                    int32_t fsc = (cand.breakdown.frontier_score * 3) +
                                                  cand.breakdown.area_score -
                                                  cand.breakdown.dead_hole_penalty -
                                                  cand.breakdown.enemy_sp_penalty;
                                    int32_t fpos = front_cnt;
                                    if (fpos < TT_FRONT_POOL_K || fsc > front_scores[TT_FRONT_POOL_K - 1]) {
                                        if (fpos < TT_FRONT_POOL_K) {
                                            front_cnt++;
                                        } else {
                                            fpos = TT_FRONT_POOL_K - 1;
                                        }
                                        while (fpos > 0 && fsc > front_scores[fpos - 1]) {
                                            front_scores[fpos] = front_scores[fpos - 1];
                                            front_pool[fpos] = front_pool[fpos - 1];
                                            fpos--;
                                        }
                                        front_scores[fpos] = fsc;
                                        front_pool[fpos] = cand;
                                    }
                                }
                            } else {
                                tt_insert_beam(slot_sp[slot], &slot_sp_cnt[slot], TT_SLOT_TOP_K, &cand);
                            }
                        }
                    }
                }
            }
        }
    }

    if (diverse) {
        int32_t i, k;
        for (i = 0; i < glob_cnt; ++i) {
            tt_merge_unique(out_pool, out_count, max_k, &glob_pool[i]);
        }
        for (i = 0; i < wall_cnt; ++i) {
            tt_merge_unique(out_pool, out_count, max_k, &wall_pool[i]);
        }
        for (i = 0; i < front_cnt; ++i) {
            tt_merge_unique(out_pool, out_count, max_k, &front_pool[i]);
        }
        for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
            for (k = 0; k < slot_norm_cnt[slot]; ++k) {
                tt_merge_unique(out_pool, out_count, max_k, &slot_norm[slot][k]);
            }
            for (k = 0; k < slot_sp_cnt[slot]; ++k) {
                tt_merge_unique(out_pool, out_count, max_k, &slot_sp[slot][k]);
            }
        }
        tt_sort_desc(out_pool, *out_count);
    }
}

static int32_t tt_effective_ply2_discount(const AI_WeightsConfig_t *w, uint8_t turn_left) {
    int32_t d = w->ply2_discount_pct;
    if (d <= 0) {
        return 0;
    }
    if (turn_left == 2u && d < 95) {
        return 95; /* Final 2 turns: Turn 1 points are nearly 1:1 with Turn 2, and SP fires last */
    }
    if (turn_left == 3u && d < 70) {
        return 70;
    }
    if (turn_left == 4u && d < 58) {
        return 58;
    }
    if (turn_left == 5u && d < 50) {
        return 50;
    }
    return d;
}

/* Guarantee mode (Normal + SP-gaining + SP) and optional per-slot diversity inside the Stage 2 beam
 * so high-Ply1 moves never crowd out Normal->SP endgame sequences or alternative cards re-ranked by NNUE. */
static void tt_promote_diverse_beam(
    AI_Decision_t *pool,
    int32_t pool_count,
    int32_t eval_n,
    bool slot_diverse
) {
    bool keep[TT_MAX_DIVERSE_POOL];
    int32_t kept = 0;
    int32_t norm_kept = 0;
    int32_t sp_kept = 0;
    int32_t norm_target = (eval_n >= 6) ? 3 : 2;
    int32_t sp_target = (eval_n >= 5) ? 2 : 1;
    int32_t i, write_i;

    if (pool_count <= eval_n || eval_n <= 1) {
        return;
    }
    memset(keep, 0, sizeof(keep));

    /* 1. Always keep #1 overall */
    keep[0] = true;
    kept = 1;
    if (pool[0].use_sp) {
        sp_kept++;
    } else {
        norm_kept++;
    }

    /* 2. Guarantee at least 1 Normal move and 1 SP move if present */
    for (i = 1; i < pool_count && kept < eval_n && norm_kept < 1; ++i) {
        if (!pool[i].use_sp && !keep[i]) {
            keep[i] = true;
            kept++;
            norm_kept++;
        }
    }
    for (i = 1; i < pool_count && kept < eval_n && sp_kept < 1; ++i) {
        if (pool[i].use_sp && !keep[i]) {
            keep[i] = true;
            kept++;
            sp_kept++;
        }
    }

    /* 3. Guarantee best SP-gaining Normal move (e.g. Turn 5/3/2 normal charging an SP finisher) */
    for (i = 1; i < pool_count && kept < eval_n; ++i) {
        if (!pool[i].use_sp && pool[i].breakdown.sp_gain_score > 0 && !keep[i]) {
            keep[i] = true;
            kept++;
            norm_kept++;
            break;
        }
    }

    /* 3.5 Slot-diverse quota when NNUE evaluates simultaneously in Stage 2 */
    if (slot_diverse) {
        int32_t slot;
        for (slot = 0; slot < TT_HAND_CARD_COUNT && kept < eval_n; ++slot) {
            bool has_slot = false;
            for (i = 0; i < pool_count; ++i) {
                if (keep[i] && (int32_t)pool[i].card_slot == slot) {
                    has_slot = true;
                    break;
                }
            }
            if (has_slot) {
                continue;
            }
            for (i = 0; i < pool_count; ++i) {
                if (!keep[i] && (int32_t)pool[i].card_slot == slot) {
                    keep[i] = true;
                    kept++;
                    if (pool[i].use_sp) {
                        sp_kept++;
                    } else {
                        norm_kept++;
                    }
                    break;
                }
            }
        }
    }

    /* 4. Top up Normal and SP diversity quotas */
    for (i = 1; i < pool_count && kept < eval_n && norm_kept < norm_target; ++i) {
        if (!pool[i].use_sp && !keep[i]) {
            keep[i] = true;
            kept++;
            norm_kept++;
        }
    }
    for (i = 1; i < pool_count && kept < eval_n && sp_kept < sp_target; ++i) {
        if (pool[i].use_sp && !keep[i]) {
            keep[i] = true;
            kept++;
            sp_kept++;
        }
    }

    /* 5. Fill remaining beam slots in strict descending 1-Ply order */
    for (i = 0; i < pool_count && kept < eval_n; ++i) {
        if (!keep[i]) {
            keep[i] = true;
            kept++;
        }
    }

    /* 6. Compact kept candidates in-place into pool[0..eval_n-1] */
    write_i = 0;
    for (i = 0; i < pool_count; ++i) {
        if (keep[i]) {
            if (write_i != i) {
                pool[write_i] = pool[i];
            }
            write_i++;
        }
    }
}

/* -------------------------------------------------------------------------- */
/* L2 (V2.5): Simultaneous Adversarial Payoff Matrix                          */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint8_t tmpl_idx;
    uint8_t rot;
    uint8_t use_sp;
    uint8_t sp_cost;
    int8_t  r0;
    int8_t  c0;
    int32_t score;
    int32_t weight;
    int32_t base_wiped;
    int32_t base_terr;
    bool    has_base_terr;
} EnemyThreat_t;

static void tt_init_enemy_templates(void) {
    /* 6 compact archetypal enemy patterns: 6c spear, 7c clash L, 11c heavy, 10c/3sp nuke, 13c/5sp mega, 5c/2sp bomb */
    static const char *const s_pat[TT_EN_TEMPLATE_CNT][4] = {
        { "######", NULL, NULL, NULL },                  /* T0: 6c Spear (S at c=2) */
        { "###", "#S#", "#..", NULL },                   /* T1: 7c Clash-Winner L */
        { "####", "#S##", "###.", NULL },                /* T2: 11c Heavy Crusher */
        { "###.", "#S##", ".###", NULL },                /* T3: 10c/3sp Tactical Nuke */
        { ".##.", "####", "#S##", ".###" },              /* T4: 13c/5sp Mega Nuke */
        { ".#.", "#S#", ".#.", NULL }                    /* T5: 5c/2sp Compact Cross Bomb */
    };
    int32_t t;
    if (s_en_templates_ready) {
        return;
    }
    for (t = 0; t < TT_EN_TEMPLATE_CNT; ++t) {
        uint8_t g[TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE];
        int32_t r, c;
        memset(g, 0, sizeof(g));
        for (r = 0; r < 4; ++r) {
            const char *row = s_pat[t][r];
            if (row == NULL) {
                continue;
            }
            for (c = 0; row[c] != '\0' && c < TT_CARD_GRID_SIZE; ++c) {
                if (row[c] == '#') {
                    g[r][c] = (uint8_t)CARD_CELL_NORMAL;
                } else if (row[c] == 'S') {
                    g[r][c] = (uint8_t)CARD_CELL_SPECIAL;
                }
            }
        }
        if (t == 0) {
            g[0][2] = (uint8_t)CARD_CELL_SPECIAL;
        }
        tt_build_rotations_from_grid(
            (const uint8_t (*)[TT_CARD_GRID_SIZE])g, true, s_en_rot_cells[t], true
        );
    }
    s_en_templates_ready = true;
}

static void tt_rom_card_to_rotations(
    const TT_RomCard_t *rc,
    CardCellList_t out_rots[4]
) {
    uint8_t g[TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE];
    int32_t r, c;
    memset(g, 0, sizeof(g));
    for (r = 0; r < TT_CARD_GRID_SIZE; ++r) {
        for (c = 0; c < TT_CARD_GRID_SIZE; ++c) {
            uint8_t pos = (uint8_t)(r * TT_CARD_GRID_SIZE + c);
            if (pos == rc->sp_pos) {
                g[r][c] = (uint8_t)CARD_CELL_SPECIAL;
            } else if (((rc->norm_mask >> pos) & UINT64_C(1)) != UINT64_C(0)) {
                g[r][c] = (uint8_t)CARD_CELL_NORMAL;
            }
        }
    }
    tt_build_rotations_from_grid(
        (const uint8_t (*)[TT_CARD_GRID_SIZE])g, true, out_rots, true
    );
}

static void tt_add_to_en_pool(
    uint16_t rom_idx,
    uint8_t role_mask,
    uint8_t weight_boost,
    uint16_t chosen_rom[TT_EN_POOL_MAX]
) {
    int32_t k;
    const TT_RomCard_t *rc;
    if (rom_idx >= TT_ROM_CARD_COUNT) {
        return;
    }
    for (k = 0; k < s_en_pool_cnt; ++k) {
        if (chosen_rom[k] == rom_idx) {
            s_en_pool_meta[k].role_mask |= role_mask;
            if (weight_boost > s_en_pool_meta[k].weight_boost) {
                s_en_pool_meta[k].weight_boost = weight_boost;
            }
            return;
        }
    }
    if (s_en_pool_cnt >= TT_EN_POOL_MAX) {
        return;
    }
    rc = &g_tt_rom_cards[rom_idx];
    k = s_en_pool_cnt++;
    chosen_rom[k] = rom_idx;
    s_en_pool_meta[k].sp_cost = rc->sp_cost;
    s_en_pool_meta[k].cell_count = rc->cell_count;
    s_en_pool_meta[k].reach = rc->reach;
    s_en_pool_meta[k].has_sp = (rc->sp_pos != TT_ROM_NO_SP_POS) ? 1u : 0u;
    s_en_pool_meta[k].role_mask = role_mask;
    s_en_pool_meta[k].weight_boost = weight_boost;
    tt_rom_card_to_rotations(rc, s_en_pool_rots[k]);
}

static void tt_prepare_enemy_card_pool(
    const AI_MatchContext_t *ctx,
    const BoardSummary_t *sum,
    uint8_t eff_enemy_sp,
    uint8_t turn_left,
    bool enable_passerby_adapt
) {
    uint16_t chosen_rom[TT_EN_POOL_MAX];
    const AI_EnemyDeckBelief_t *eb = &ctx->enemy_belief;
    bool use_known_deck = false;
    const uint16_t *deck_indices = NULL;
    uint8_t ai_style = eb->ai_style_prior;
    int32_t i;

    s_en_pool_cnt = 0;
    for (i = 0; i < TT_EN_POOL_MAX; ++i) {
        chosen_rom[i] = TT_ROM_CARD_INVALID;
    }

    if (eb->mode == (uint8_t)AI_ENEMY_MODE_MIRROR && ctx->own_deck.valid != 0u) {
        deck_indices = ctx->own_deck.card_indices;
        use_known_deck = true;
    } else if (eb->mode == (uint8_t)AI_ENEMY_MODE_OFFICIAL_NPC &&
               eb->official_npc_idx < TT_ROM_NPC_COUNT) {
        if (eb->official_npc_idx == TT_ROM_MIRROR_NPC_IDX && ctx->own_deck.valid != 0u) {
            deck_indices = ctx->own_deck.card_indices;
        } else {
            deck_indices = g_tt_rom_npcs[eb->official_npc_idx].card_indices;
        }
        ai_style = g_tt_rom_npcs[eb->official_npc_idx].lv3_ai_style;
        use_known_deck = true;
    }

    if (use_known_deck && deck_indices != NULL) {
        uint16_t unplayed_mask = 0u;
        int32_t valid_slots = 0;
        int32_t rush1 = -1, rush2 = -1, rush1_sc = -1, rush2_sc = -1;
        int32_t heavy1 = -1, heavy2 = -1, heavy1_sc = -1, heavy2_sc = -1;
        int32_t charge1 = -1, charge1_sc = 2147483647;
        int32_t sp_big = -1, sp_big_sc = -1;
        int32_t sp_eff = -1, sp_eff_sc = -1;
        int32_t sp_low = -1, sp_low_sc = -1;
        uint8_t sp_budget_cap = (turn_left <= 4u && eff_enemy_sp < 29u)
                                    ? (uint8_t)(eff_enemy_sp + 1u)
                                    : eff_enemy_sp;
        uint8_t rush_boost = (ai_style == (uint8_t)AI_NPC_STYLE_AGGRESSIVE) ? 1u : 0u;
        uint8_t sp_boost = (ai_style == (uint8_t)AI_NPC_STYLE_ACCUMULATE_SPECIAL) ? 1u : 0u;

        for (i = 0; i < 15; ++i) {
            if (deck_indices[i] < TT_ROM_CARD_COUNT &&
                ((eb->played_mask & (uint16_t)(1u << i)) == 0u)) {
                unplayed_mask |= (uint16_t)(1u << i);
                valid_slots++;
            }
        }
        if (valid_slots == 0) {
            for (i = 0; i < 15; ++i) {
                if (deck_indices[i] < TT_ROM_CARD_COUNT) {
                    unplayed_mask |= (uint16_t)(1u << i);
                }
            }
        }

        for (i = 0; i < 15; ++i) {
            const TT_RomCard_t *rc;
            int32_t cc, reach, rsc, hsc, csc;
            if ((unplayed_mask & (uint16_t)(1u << i)) == 0u) {
                continue;
            }
            rc = &g_tt_rom_cards[deck_indices[i]];
            cc = (int32_t)rc->cell_count;
            reach = (int32_t)rc->reach;

            /* Rush / Clash candidates (prefer 4..9c high-reach / 6..8c clashers) */
            if (cc <= 10) {
                rsc = reach * 15 + ((cc >= 5 && cc <= 8) ? 25 : 8) + cc * 3;
                if (rsc > rush1_sc) {
                    rush2 = rush1;
                    rush2_sc = rush1_sc;
                    rush1 = i;
                    rush1_sc = rsc;
                } else if (rsc > rush2_sc) {
                    rush2 = i;
                    rush2_sc = rsc;
                }
            }

            /* Heavy normal candidates (prefer largest cell counts & reach) */
            hsc = cc * 20 + reach * 8 + ((rc->sp_pos != TT_ROM_NO_SP_POS) ? 4 : 0);
            if (hsc > heavy1_sc) {
                heavy2 = heavy1;
                heavy2_sc = heavy1_sc;
                heavy1 = i;
                heavy1_sc = hsc;
            } else if (hsc > heavy2_sc) {
                heavy2 = i;
                heavy2_sc = hsc;
            }

            /* SP charger / micro card */
            csc = cc * 10 - reach * 2 + ((rc->sp_pos == TT_ROM_NO_SP_POS) ? 200 : 0);
            if (csc < charge1_sc) {
                charge1 = i;
                charge1_sc = csc;
            }

            /* Affordable SP nuke candidates */
            if (rc->sp_cost > 0u && rc->sp_cost <= sp_budget_cap) {
                int32_t bsc = cc * 20 + reach * 4;
                int32_t esc = (cc * 100) / (int32_t)rc->sp_cost + cc * 4;
                if (bsc > sp_big_sc) {
                    sp_big = i;
                    sp_big_sc = bsc;
                }
                if (esc > sp_eff_sc) {
                    sp_eff = i;
                    sp_eff_sc = esc;
                }
                if (rc->sp_cost <= 3u) {
                    int32_t lsc = cc * 25 - (int32_t)rc->sp_cost * 15;
                    if (lsc > sp_low_sc) {
                        sp_low = i;
                        sp_low_sc = lsc;
                    }
                }
            }
        }

        if (rush1 >= 0) tt_add_to_en_pool(deck_indices[rush1], TT_ROLE_RUSH, rush_boost, chosen_rom);
        if (rush2 >= 0) tt_add_to_en_pool(deck_indices[rush2], TT_ROLE_RUSH, rush_boost, chosen_rom);
        if (heavy1 >= 0) tt_add_to_en_pool(deck_indices[heavy1], TT_ROLE_HEAVY, rush_boost, chosen_rom);
        if (heavy2 >= 0) tt_add_to_en_pool(deck_indices[heavy2], TT_ROLE_HEAVY, rush_boost, chosen_rom);
        if (charge1 >= 0) tt_add_to_en_pool(deck_indices[charge1], TT_ROLE_CHARGE, sp_boost, chosen_rom);
        if (sp_big >= 0) tt_add_to_en_pool(deck_indices[sp_big], TT_ROLE_SP, sp_boost, chosen_rom);
        if (sp_eff >= 0) tt_add_to_en_pool(deck_indices[sp_eff], TT_ROLE_SP, sp_boost, chosen_rom);
        if (sp_low >= 0) tt_add_to_en_pool(deck_indices[sp_low], TT_ROLE_SP, sp_boost, chosen_rom);

        if (s_en_pool_cnt > 0) {
            return;
        }
    }

    /* Mode B: UNKNOWN_PASSERBY (real ROM archetypes selected by map size & gated online obs_*) */
    {
        bool has_obs = enable_passerby_adapt && (eb->obs_turns >= 2u);
        bool heavy_bias = has_obs && (eb->obs_heavy_12c_cnt >= 2u || eb->obs_avg_cells_x10 >= 105u);
        bool micro_bias = has_obs && (eb->obs_micro_5c_cnt >= 2u || eb->obs_avg_cells_x10 <= 70u);
        bool nosp3_bias = enable_passerby_adapt && (eb->obs_nosp_3sp_cnt >= 1u);
        uint8_t rush_boost = enable_passerby_adapt && (eb->aggression_est >= 65u || micro_bias) ? 1u : 0u;
        uint8_t heavy_boost = enable_passerby_adapt && (eb->aggression_est >= 65u || heavy_bias) ? 1u : 0u;
        uint8_t sp_boost = enable_passerby_adapt && (eb->aggression_est <= 35u || heavy_bias) ? 1u : 0u;

        if (tt_is_compact_board(sum->playable_cells)) {
            tt_add_to_en_pool(55u, (uint8_t)(TT_ROLE_CHARGE | TT_ROLE_SP), micro_bias ? 1u : 0u, chosen_rom);
            tt_add_to_en_pool(59u, (uint8_t)(TT_ROLE_RUSH | TT_ROLE_SP), rush_boost, chosen_rom);
            tt_add_to_en_pool(5u, (uint8_t)(TT_ROLE_RUSH | TT_ROLE_SP), rush_boost, chosen_rom);
            tt_add_to_en_pool(26u, TT_ROLE_RUSH, rush_boost, chosen_rom);
            tt_add_to_en_pool(21u, (uint8_t)(TT_ROLE_HEAVY | TT_ROLE_SP), heavy_boost, chosen_rom);
            tt_add_to_en_pool(74u, (uint8_t)(TT_ROLE_HEAVY | TT_ROLE_SP), nosp3_bias ? 2u : 0u, chosen_rom);
            if (heavy_bias) {
                tt_add_to_en_pool(143u, (uint8_t)(TT_ROLE_HEAVY | TT_ROLE_SP), 1u, chosen_rom);
            }
        } else {
            tt_add_to_en_pool(53u, TT_ROLE_RUSH, rush_boost, chosen_rom);
            tt_add_to_en_pool(5u, TT_ROLE_RUSH, rush_boost, chosen_rom);
            tt_add_to_en_pool(heavy_bias ? 96u : 39u, TT_ROLE_HEAVY, heavy_boost, chosen_rom);
            tt_add_to_en_pool(55u, TT_ROLE_CHARGE, micro_bias ? 1u : 0u, chosen_rom);
            tt_add_to_en_pool(72u, (uint8_t)(TT_ROLE_SP | TT_ROLE_HEAVY), nosp3_bias ? 2u : sp_boost, chosen_rom);
            tt_add_to_en_pool(29u, TT_ROLE_SP, sp_boost, chosen_rom);
            tt_add_to_en_pool(91u, TT_ROLE_SP, micro_bias ? 0u : sp_boost, chosen_rom);
            if (eff_enemy_sp == 2u || sum->empty_cells <= 45u || micro_bias) {
                tt_add_to_en_pool(59u, TT_ROLE_SP, micro_bias ? 1u : 0u, chosen_rom);
            }
        }
    }
}

static const CardCellList_t *tt_get_enemy_rot_list(
    bool use_real_pool,
    uint8_t tmpl_idx,
    uint8_t rot
) {
    if (use_real_pool) {
        return &s_en_pool_rots[tmpl_idx][rot];
    }
    return &s_en_rot_cells[tmpl_idx][rot];
}

static uint8_t tt_legacy_template_sp_cost(uint8_t tmpl_idx) {
    if (tmpl_idx == 4u) return 5u;
    if (tmpl_idx == 5u) return 2u;
    if (tmpl_idx == 3u) return 3u;
    return 0u;
}

static void tt_apply_enemy_card_to_board(
    uint8_t *board,
    const CardCellList_t *list,
    int32_t r0,
    int32_t c0
) {
    uint8_t ci;
    for (ci = 0u; ci < list->count; ++ci) {
        int32_t r = r0 + list->cells[ci].dr;
        int32_t c = c0 + list->cells[ci].dc;
        board[TT_B_IDX(r, c)] = list->cells[ci].is_special
                                    ? (uint8_t)CELL_ENEMY_SPECIAL
                                    : (uint8_t)CELL_ENEMY_NORMAL;
    }
}

static void tt_generate_enemy_threats(
    const uint8_t *board,
    const BoardSummary_t *sum,
    uint8_t eff_enemy_sp,
    uint8_t turn_left,
    bool use_real_pool,
    EnemyThreat_t out_threats[TT_MAX_EN_THREATS],
    int32_t *out_cnt
) {
    EnemyThreat_t best_rush;
    EnemyThreat_t best_heavy;
    EnemyThreat_t best_charge;
    EnemyThreat_t best_sp3;
    EnemyThreat_t best_sp5;
    EnemyThreat_t best_sp2;
    bool has_rush = false, has_heavy = false, has_charge = false;
    bool has_sp3 = false, has_sp5 = false, has_sp2 = false;
    int32_t t;
    int32_t pool_n;

    *out_cnt = 0;
    if (!sum->has_enemy_tile) {
        return;
    }

    if (!use_real_pool) {
        tt_init_enemy_templates();
    } else if (s_en_pool_cnt <= 0) {
        return;
    }

    memset(&best_rush, 0, sizeof(best_rush));
    memset(&best_heavy, 0, sizeof(best_heavy));
    memset(&best_charge, 0, sizeof(best_charge));
    memset(&best_sp3, 0, sizeof(best_sp3));
    memset(&best_sp5, 0, sizeof(best_sp5));
    memset(&best_sp2, 0, sizeof(best_sp2));

    pool_n = use_real_pool ? s_en_pool_cnt : 3;

    /* Normal threats */
    for (t = 0; t < pool_n; ++t) {
        uint8_t role_mask = use_real_pool ? s_en_pool_meta[t].role_mask : (uint8_t)((t < 2) ? TT_ROLE_RUSH : TT_ROLE_HEAVY);
        uint8_t w_boost = use_real_pool ? s_en_pool_meta[t].weight_boost : 0u;
        int32_t terr_min_r = sum->enemy_min_r - 1;
        int32_t terr_max_r = sum->enemy_max_r + 1;
        int32_t terr_min_c = sum->enemy_min_c - 1;
        int32_t terr_max_c = sum->enemy_max_c + 1;
        int32_t rot;

        if (use_real_pool &&
            (role_mask & (uint8_t)(TT_ROLE_RUSH | TT_ROLE_HEAVY | TT_ROLE_CHARGE)) == 0u) {
            continue;
        }

        for (rot = 0; rot < 4; ++rot) {
            const CardCellList_t *list = tt_get_enemy_rot_list(use_real_pool, (uint8_t)t, (uint8_t)rot);
            int32_t r0_min, r0_max, c0_min, c0_max;
            int32_t r0, c0;
            if (list->count == 0u) {
                continue;
            }
            r0_min = tt_max_i32(-list->min_r, terr_min_r - list->max_r);
            r0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_r, terr_max_r - list->min_r);
            c0_min = tt_max_i32(-list->min_c, terr_min_c - list->max_c);
            c0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_c, terr_max_c - list->min_c);

            for (r0 = r0_min; r0 <= r0_max; ++r0) {
                for (c0 = c0_min; c0 <= c0_max; ++c0) {
                    int32_t sc = (int32_t)list->count * 20;
                    int32_t charge_sc = 0;
                    uint8_t ci;
                    if (!tt_is_placement_valid_for(board, list, r0, c0, false, true)) {
                        continue;
                    }
                    for (ci = 0u; ci < list->count; ++ci) {
                        int32_t r = r0 + list->cells[ci].dr;
                        int32_t c = c0 + list->cells[ci].dc;
                        int32_t idx = TT_B_IDX(r, c);
                        int32_t d;
                        if (sum->has_bfs_maps) {
                            uint8_t dm = s_base_dist_my[idx];
                            uint8_t de = s_base_dist_en[idx];
                            if (dm <= 1u) {
                                sc += 90;
                            } else if (dm == 2u) {
                                sc += 60;
                            } else if (dm != 0xFFu && (de == 0xFFu || dm < de)) {
                                sc += 35;
                            }
                        }
                        for (d = 0; d < 4; ++d) {
                            int32_t nr = r + s_dr4[d];
                            int32_t nc = c + s_dc4[d];
                            if (!tt_in_bounds(nr, nc) || board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_WALL) {
                                sc += 15;
                            } else if (board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_MY_NORMAL) {
                                sc += 30;
                            }
                        }
                        if (sum->enemy_unact_sp_count > 0u) {
                            uint8_t sp_i;
                            for (sp_i = 0u; sp_i < sum->enemy_unact_sp_count; ++sp_i) {
                                int32_t dr = tt_abs_i32(r - sum->enemy_unact_sp[sp_i].r);
                                int32_t dc = tt_abs_i32(c - sum->enemy_unact_sp[sp_i].c);
                                if (dr <= 1 && dc <= 1) {
                                    charge_sc += (sum->enemy_unact_sp[sp_i].filled_before >= 6u) ? 200 : 80;
                                }
                            }
                        }
                    }

                    if ((role_mask & TT_ROLE_RUSH) != 0u) {
                        if (!has_rush || sc > best_rush.score) {
                            best_rush.tmpl_idx = (uint8_t)t;
                            best_rush.rot = (uint8_t)rot;
                            best_rush.use_sp = 0u;
                            best_rush.sp_cost = 0u;
                            best_rush.r0 = (int8_t)r0;
                            best_rush.c0 = (int8_t)c0;
                            best_rush.score = sc;
                            best_rush.weight = 3 + (int32_t)w_boost;
                            has_rush = true;
                        }
                    }
                    if ((role_mask & TT_ROLE_HEAVY) != 0u) {
                        if (!has_heavy || sc > best_heavy.score) {
                            best_heavy.tmpl_idx = (uint8_t)t;
                            best_heavy.rot = (uint8_t)rot;
                            best_heavy.use_sp = 0u;
                            best_heavy.sp_cost = 0u;
                            best_heavy.r0 = (int8_t)r0;
                            best_heavy.c0 = (int8_t)c0;
                            best_heavy.score = sc;
                            best_heavy.weight = 2 + (int32_t)w_boost;
                            has_heavy = true;
                        }
                    }
                    if (charge_sc > 0 && (!use_real_pool || (role_mask & TT_ROLE_CHARGE) != 0u || charge_sc >= 160)) {
                        int32_t tot_c = charge_sc + sc / 4;
                        if (!has_charge || tot_c > best_charge.score) {
                            best_charge.tmpl_idx = (uint8_t)t;
                            best_charge.rot = (uint8_t)rot;
                            best_charge.use_sp = 0u;
                            best_charge.sp_cost = 0u;
                            best_charge.r0 = (int8_t)r0;
                            best_charge.c0 = (int8_t)c0;
                            best_charge.score = tot_c;
                            best_charge.weight = 2 + (int32_t)w_boost;
                            has_charge = true;
                        }
                    }
                }
            }
        }
    }

    /* SP Nuke threats when enemy SP suffices */
    if (sum->has_enemy_sp && eff_enemy_sp >= 1u) {
        int32_t sp_min_ow = (turn_left <= 4u) ? 1 : 2;
        int32_t terr_min_r = sum->en_sp_min_r - 1;
        int32_t terr_max_r = sum->en_sp_max_r + 1;
        int32_t terr_min_c = sum->en_sp_min_c - 1;
        int32_t terr_max_c = sum->en_sp_max_c + 1;
        bool allow_low = (eff_enemy_sp <= 2u) || tt_is_compact_board(sum->playable_cells) || (sum->empty_cells <= 45u);
        int32_t sp_start = use_real_pool ? 0 : 3;
        int32_t sp_end = use_real_pool ? s_en_pool_cnt : 6;

        for (t = sp_start; t < sp_end; ++t) {
            uint8_t card_sp_cost = use_real_pool ? s_en_pool_meta[t].sp_cost : tt_legacy_template_sp_cost((uint8_t)t);
            uint8_t w_boost = use_real_pool ? s_en_pool_meta[t].weight_boost : 0u;
            int32_t rot;

            if (use_real_pool && (s_en_pool_meta[t].role_mask & TT_ROLE_SP) == 0u) {
                continue;
            }
            if (card_sp_cost == 0u || eff_enemy_sp < card_sp_cost) {
                continue;
            }
            if (card_sp_cost <= 2u && !allow_low && !use_real_pool) {
                continue;
            }
            if (card_sp_cost <= 2u && use_real_pool && !allow_low && eff_enemy_sp >= 4u) {
                continue;
            }

            for (rot = 0; rot < 4; ++rot) {
                const CardCellList_t *list = tt_get_enemy_rot_list(use_real_pool, (uint8_t)t, (uint8_t)rot);
                int32_t r0_min, r0_max, c0_min, c0_max;
                int32_t r0, c0;
                if (list->count == 0u) {
                    continue;
                }
                r0_min = tt_max_i32(-list->min_r, terr_min_r - list->max_r);
                r0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_r, terr_max_r - list->min_r);
                c0_min = tt_max_i32(-list->min_c, terr_min_c - list->max_c);
                c0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_c, terr_max_c - list->min_c);

                for (r0 = r0_min; r0 <= r0_max; ++r0) {
                    for (c0 = c0_min; c0 <= c0_max; ++c0) {
                        int32_t my_ow = 0;
                        int32_t emp = 0;
                        int32_t sc;
                        uint8_t ci;
                        if (!tt_is_placement_valid_for(board, list, r0, c0, true, true)) {
                            continue;
                        }
                        for (ci = 0u; ci < list->count; ++ci) {
                            int32_t r = r0 + list->cells[ci].dr;
                            int32_t c = c0 + list->cells[ci].dc;
                            uint8_t prev = board[TT_B_IDX(r, c)];
                            if (prev == (uint8_t)CELL_MY_NORMAL) {
                                my_ow++;
                            } else if (prev == (uint8_t)CELL_EMPTY) {
                                emp++;
                            }
                        }
                        if (my_ow < sp_min_ow) {
                            continue;
                        }
                        sc = my_ow * 100 + emp * 25;
                        if (card_sp_cost >= 4u) {
                            if (!has_sp5 || sc > best_sp5.score) {
                                best_sp5.tmpl_idx = (uint8_t)t;
                                best_sp5.rot = (uint8_t)rot;
                                best_sp5.use_sp = 1u;
                                best_sp5.sp_cost = card_sp_cost;
                                best_sp5.r0 = (int8_t)r0;
                                best_sp5.c0 = (int8_t)c0;
                                best_sp5.score = sc;
                                best_sp5.weight = 4 + (int32_t)w_boost;
                                best_sp5.base_wiped = my_ow;
                                has_sp5 = true;
                            }
                        } else if (card_sp_cost == 3u) {
                            if (!has_sp3 || sc > best_sp3.score) {
                                best_sp3.tmpl_idx = (uint8_t)t;
                                best_sp3.rot = (uint8_t)rot;
                                best_sp3.use_sp = 1u;
                                best_sp3.sp_cost = card_sp_cost;
                                best_sp3.r0 = (int8_t)r0;
                                best_sp3.c0 = (int8_t)c0;
                                best_sp3.score = sc;
                                best_sp3.weight = 3 + (int32_t)w_boost;
                                best_sp3.base_wiped = my_ow;
                                has_sp3 = true;
                            }
                        } else {
                            if (!has_sp2 || sc > best_sp2.score) {
                                best_sp2.tmpl_idx = (uint8_t)t;
                                best_sp2.rot = (uint8_t)rot;
                                best_sp2.use_sp = 1u;
                                best_sp2.sp_cost = card_sp_cost;
                                best_sp2.r0 = (int8_t)r0;
                                best_sp2.c0 = (int8_t)c0;
                                best_sp2.score = sc;
                                best_sp2.weight = ((eff_enemy_sp <= 2u) ? 3 : 2) + (int32_t)w_boost;
                                best_sp2.base_wiped = my_ow;
                                has_sp2 = true;
                            }
                        }
                    }
                }
            }
        }
    }

    {
        EnemyThreat_t candidates[6];
        bool flags[6];
        int32_t k;
        candidates[0] = best_rush;  flags[0] = has_rush;
        candidates[1] = best_heavy; flags[1] = has_heavy;
        candidates[2] = best_charge;flags[2] = has_charge;
        candidates[3] = best_sp3;   flags[3] = has_sp3;
        candidates[4] = best_sp5;   flags[4] = has_sp5;
        candidates[5] = best_sp2;   flags[5] = has_sp2;

        for (k = 0; k < 6 && *out_cnt < TT_MAX_EN_THREATS; ++k) {
            bool dup = false;
            int32_t j;
            if (!flags[k]) {
                continue;
            }
            for (j = 0; j < *out_cnt; ++j) {
                if (out_threats[j].tmpl_idx == candidates[k].tmpl_idx &&
                    out_threats[j].rot == candidates[k].rot &&
                    out_threats[j].use_sp == candidates[k].use_sp &&
                    out_threats[j].r0 == candidates[k].r0 &&
                    out_threats[j].c0 == candidates[k].c0) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                out_threats[(*out_cnt)++] = candidates[k];
            }
        }
    }
}

static void tt_generate_endgame_enemy_responses(
    const uint8_t *board,
    const BoardSummary_t *sum,
    uint8_t eff_enemy_sp,
    uint8_t t_rem,
    bool use_real_pool,
    EnemyThreat_t out_resp[2],
    int32_t *out_cnt
) {
    EnemyThreat_t best_sp;
    EnemyThreat_t best_norm;
    bool has_sp = false, has_norm = false;
    int32_t t;
    int32_t sp_start, sp_end, norm_end;

    *out_cnt = 0;
    if (!sum->has_enemy_tile) {
        return;
    }
    if (!use_real_pool) {
        tt_init_enemy_templates();
    } else if (s_en_pool_cnt <= 0) {
        return;
    }

    memset(&best_sp, 0, sizeof(best_sp));
    memset(&best_norm, 0, sizeof(best_norm));

    /* 1. Best affordable SP Nuke */
    if (sum->has_enemy_sp && eff_enemy_sp >= 1u) {
        int32_t terr_min_r = sum->en_sp_min_r - 1;
        int32_t terr_max_r = sum->en_sp_max_r + 1;
        int32_t terr_min_c = sum->en_sp_min_c - 1;
        int32_t terr_max_c = sum->en_sp_max_c + 1;
        sp_start = use_real_pool ? 0 : 3;
        sp_end = use_real_pool ? s_en_pool_cnt : 6;

        for (t = sp_start; t < sp_end; ++t) {
            uint8_t card_sp = use_real_pool ? s_en_pool_meta[t].sp_cost : tt_legacy_template_sp_cost((uint8_t)t);
            int32_t rot;
            if (use_real_pool && (s_en_pool_meta[t].role_mask & TT_ROLE_SP) == 0u) {
                continue;
            }
            if (card_sp == 0u || eff_enemy_sp < card_sp) {
                continue;
            }
            for (rot = 0; rot < 4; ++rot) {
                const CardCellList_t *list = tt_get_enemy_rot_list(use_real_pool, (uint8_t)t, (uint8_t)rot);
                int32_t r0_min, r0_max, c0_min, c0_max, r0, c0;
                if (list->count == 0u) continue;
                r0_min = tt_max_i32(-list->min_r, terr_min_r - list->max_r);
                r0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_r, terr_max_r - list->min_r);
                c0_min = tt_max_i32(-list->min_c, terr_min_c - list->max_c);
                c0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_c, terr_max_c - list->min_c);

                for (r0 = r0_min; r0 <= r0_max; ++r0) {
                    for (c0 = c0_min; c0 <= c0_max; ++c0) {
                        int32_t my_ow = 0, emp = 0, sc;
                        uint8_t ci;
                        if (!tt_is_placement_valid_for(board, list, r0, c0, true, true)) {
                            continue;
                        }
                        for (ci = 0u; ci < list->count; ++ci) {
                            uint8_t prev = board[TT_B_IDX(r0 + list->cells[ci].dr, c0 + list->cells[ci].dc)];
                            if (prev == (uint8_t)CELL_MY_NORMAL) my_ow++;
                            else if (prev == (uint8_t)CELL_EMPTY) emp++;
                        }
                        if (t_rem >= 2u && my_ow == 0 && emp < 4) {
                            continue;
                        }
                        if (my_ow == 0 && emp == 0) {
                            continue;
                        }
                        sc = my_ow * 120 + emp * 35;
                        if (!has_sp || sc > best_sp.score) {
                            best_sp.tmpl_idx = (uint8_t)t;
                            best_sp.rot = (uint8_t)rot;
                            best_sp.use_sp = 1u;
                            best_sp.sp_cost = card_sp;
                            best_sp.r0 = (int8_t)r0;
                            best_sp.c0 = (int8_t)c0;
                            best_sp.score = sc;
                            best_sp.weight = (my_ow > 0) ? 3 : 2;
                            best_sp.base_wiped = my_ow * 2 + emp;
                            has_sp = true;
                        }
                    }
                }
            }
        }
    }

    /* 2. Best Normal Endgame Placement (limit scan to <= 3 representative normal cards for speed) */
    {
        int32_t terr_min_r = sum->enemy_min_r - 1;
        int32_t terr_max_r = sum->enemy_max_r + 1;
        int32_t terr_min_c = sum->enemy_min_c - 1;
        int32_t terr_max_c = sum->enemy_max_c + 1;
        int32_t norm_scanned = 0;
        norm_end = use_real_pool ? s_en_pool_cnt : 3;

        for (t = 0; t < norm_end && norm_scanned < 3; ++t) {
            uint8_t role_mask = use_real_pool ? s_en_pool_meta[t].role_mask : (uint8_t)(TT_ROLE_RUSH | TT_ROLE_HEAVY);
            int32_t rot;
            if (use_real_pool && (role_mask & (uint8_t)(TT_ROLE_RUSH | TT_ROLE_HEAVY)) == 0u) {
                continue;
            }
            norm_scanned++;
            for (rot = 0; rot < 4; ++rot) {
                const CardCellList_t *list = tt_get_enemy_rot_list(use_real_pool, (uint8_t)t, (uint8_t)rot);
                int32_t r0_min, r0_max, c0_min, c0_max, r0, c0;
                if (list->count == 0u) continue;
                r0_min = tt_max_i32(-list->min_r, terr_min_r - list->max_r);
                r0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_r, terr_max_r - list->min_r);
                c0_min = tt_max_i32(-list->min_c, terr_min_c - list->max_c);
                c0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_c, terr_max_c - list->min_c);

                for (r0 = r0_min; r0 <= r0_max; ++r0) {
                    for (c0 = c0_min; c0 <= c0_max; ++c0) {
                        int32_t sc = (int32_t)list->count * 30;
                        int32_t clash_b = 0;
                        uint8_t ci;
                        if (!tt_is_placement_valid_for(board, list, r0, c0, false, true)) {
                            continue;
                        }
                        for (ci = 0u; ci < list->count; ++ci) {
                            int32_t r = r0 + list->cells[ci].dr;
                            int32_t c = c0 + list->cells[ci].dc;
                            int32_t d;
                            for (d = 0; d < 8; ++d) {
                                int32_t nr = r + s_dr8[d];
                                int32_t nc = c + s_dc8[d];
                                if (tt_in_bounds(nr, nc) &&
                                    (board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_MY_NORMAL ||
                                     board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_MY_SPECIAL)) {
                                    clash_b += 18;
                                    break;
                                }
                            }
                        }
                        sc += clash_b;
                        if (!has_norm || sc > best_norm.score) {
                            best_norm.tmpl_idx = (uint8_t)t;
                            best_norm.rot = (uint8_t)rot;
                            best_norm.use_sp = 0u;
                            best_norm.sp_cost = 0u;
                            best_norm.r0 = (int8_t)r0;
                            best_norm.c0 = (int8_t)c0;
                            best_norm.score = sc;
                            best_norm.weight = 2;
                            best_norm.base_wiped = (int32_t)list->count;
                            has_norm = true;
                        }
                    }
                }
            }
        }
    }

    if (has_sp) out_resp[(*out_cnt)++] = best_sp;
    if (has_norm && *out_cnt < 2) out_resp[(*out_cnt)++] = best_norm;
}

static void tt_apply_simultaneous_moves(
    uint8_t *dst,
    const uint8_t *src,
    const CardCellList_t *my_list,
    int32_t my_r0,
    int32_t my_c0,
    bool my_sp,
    const CardCellList_t *en_list,
    int32_t en_r0,
    int32_t en_c0,
    bool en_sp,
    int32_t *out_my_lost_to_en,
    int32_t *out_my_clashed_wall,
    int32_t *out_en_wiped_my
) {
    uint32_t stamp = tt_next_stamp();
    int32_t lost = 0;
    int32_t walls = 0;
    int32_t wiped = 0;
    uint8_t ci;

    memcpy(dst, src, TT_BOARD_FLAT_SIZE);

    for (ci = 0u; ci < my_list->count; ++ci) {
        int32_t r = my_r0 + my_list->cells[ci].dr;
        int32_t c = my_c0 + my_list->cells[ci].dc;
        s_visit_stamp[r][c] = stamp;
        dst[TT_B_IDX(r, c)] = my_list->cells[ci].is_special
                                  ? (uint8_t)CELL_MY_SPECIAL
                                  : (uint8_t)CELL_MY_NORMAL;
    }

    for (ci = 0u; ci < en_list->count; ++ci) {
        int32_t er = en_r0 + en_list->cells[ci].dr;
        int32_t ec = en_c0 + en_list->cells[ci].dc;
        int32_t idx = TT_B_IDX(er, ec);
        bool en_tile_sp = (en_list->cells[ci].is_special != 0u);

        if (s_visit_stamp[er][ec] != stamp) {
            if (en_sp && src[idx] == (uint8_t)CELL_MY_NORMAL) {
                wiped++;
            }
            dst[idx] = en_tile_sp ? (uint8_t)CELL_ENEMY_SPECIAL : (uint8_t)CELL_ENEMY_NORMAL;
        } else {
            bool my_tile_sp = (dst[idx] == (uint8_t)CELL_MY_SPECIAL);
            if (my_tile_sp && en_tile_sp) {
                dst[idx] = (uint8_t)CELL_WALL;
                walls++;
            } else if (my_tile_sp) {
                /* MY_SPECIAL wins */
            } else if (en_tile_sp) {
                dst[idx] = (uint8_t)CELL_ENEMY_SPECIAL;
                lost++;
            } else if (my_sp && !en_sp) {
                /* MY SP attack beats enemy normal */
            } else if (en_sp && !my_sp) {
                dst[idx] = (uint8_t)CELL_ENEMY_NORMAL;
                lost++;
            } else if (my_list->count < en_list->count) {
                /* Smaller card wins */
            } else if (en_list->count < my_list->count) {
                dst[idx] = (uint8_t)CELL_ENEMY_NORMAL;
                lost++;
            } else {
                dst[idx] = (uint8_t)CELL_WALL;
                walls++;
            }
        }
    }

    *out_my_lost_to_en = lost;
    *out_my_clashed_wall = walls;
    *out_en_wiped_my = wiped;
}

/* Count enemy cells blocked because our simultaneous placement claimed them first. */
static int32_t tt_count_blocked_enemy_cells(
    const uint8_t *base_board,
    const uint8_t *sim_board,
    const CardCellList_t *en_list,
    int32_t er0,
    int32_t ec0
) {
    int32_t blocked = 0;
    uint8_t ci;
    for (ci = 0u; ci < en_list->count; ++ci) {
        int32_t idx = TT_B_IDX(er0 + en_list->cells[ci].dr, ec0 + en_list->cells[ci].dc);
        uint8_t prev = base_board[idx];
        uint8_t after = sim_board[idx];
        if (prev != (uint8_t)CELL_MY_NORMAL && prev != (uint8_t)CELL_MY_SPECIAL &&
            (after == (uint8_t)CELL_MY_NORMAL || after == (uint8_t)CELL_MY_SPECIAL)) {
            blocked++;
        }
    }
    return blocked;
}

/* Estimate enemy SP reserve after enemy move completes (spend + newly enclosed SP tiles). */
static uint8_t tt_estimate_enemy_sp_after_move(
    const uint8_t *board_after,
    const BoardSummary_t *sum,
    const CardCellList_t *elist,
    int32_t er0,
    int32_t ec0,
    uint8_t cur_en_sp,
    uint8_t en_sp_cost,
    bool en_use_sp
) {
    int32_t en_sp_after = (int32_t)cur_en_sp;
    uint8_t u, ci;
    if (en_use_sp) {
        en_sp_after -= (int32_t)en_sp_cost;
        if (en_sp_after < 0) en_sp_after = 0;
    }
    if (sum != NULL) {
        for (u = 0u; u < sum->enemy_unact_sp_count; ++u) {
            if (tt_count_filled_8nb(board_after, sum->enemy_unact_sp[u].r, sum->enemy_unact_sp[u].c) == 8u) {
                en_sp_after++;
            }
        }
    }
    if (elist != NULL) {
        for (ci = 0u; ci < elist->count; ++ci) {
            if (elist->cells[ci].is_special) {
                int32_t sr = er0 + elist->cells[ci].dr;
                int32_t sc_c = ec0 + elist->cells[ci].dc;
                if (tt_count_filled_8nb(board_after, sr, sc_c) == 8u) {
                    en_sp_after++;
                }
            }
        }
    }
    if (en_sp_after > 30) en_sp_after = 30;
    return (uint8_t)en_sp_after;
}

static inline int16_t tt_nnue_clamp_i16(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return (int16_t)lo;
    if (v > hi) return (int16_t)hi;
    return (int16_t)v;
}

static void tt_nnue_extract_features_ex(
    const uint8_t *board,
    const uint8_t *dist_my,
    const uint8_t *dist_en,
    const HandCardInfo_t hand[TT_HAND_CARD_COUNT],
    const DeckSummary_t *deck_info,
    const CardCellList_t (*rots)[4],
    uint8_t turn_left,
    uint8_t my_sp,
    uint8_t enemy_sp,
    uint32_t used_hand_mask,
    int16_t out[TT_NNUE_INPUT_DIM]
) {
    int32_t r, c;
    int32_t playable = 0;
    int32_t b_min_r = TT_BOARD_MAX_SIZE, b_max_r = -1;
    int32_t b_min_c = TT_BOARD_MAX_SIZE, b_max_c = -1;
    int32_t my_tiles = 0, en_tiles = 0, empty_tiles = 0;
    int32_t my_sp_tiles = 0, en_sp_tiles = 0;
    int32_t my_min_r = TT_BOARD_MAX_SIZE, my_max_r = -1, my_min_c = TT_BOARD_MAX_SIZE, my_max_c = -1;
    int32_t sp_min_r = TT_BOARD_MAX_SIZE, sp_max_r = -1, sp_min_c = TT_BOARD_MAX_SIZE, sp_max_c = -1;
    bool has_my_tile = false, has_my_sp = false;
    bool has_contested = false;

    int32_t my_excl = 0, en_excl = 0;
    int32_t contested_my_deep = 0, contested_my_shallow = 0, contested_tie = 0;
    int32_t contested_en_shallow = 0, contested_en_deep = 0;
    int32_t my_frontier_d1 = 0, en_frontier_d1 = 0, clash_d1_d1 = 0;
    int32_t min_front_dist = 10;

    int32_t my_open_2x2 = 0, en_open_2x2 = 0, my_frontier_2x2 = 0;
    int32_t my_open_3x3 = 0, en_open_3x3 = 0;
    int32_t my_dead_1 = 0, my_dead_2 = 0, my_narrow_empty = 0, en_dead = 0;

    int32_t my_unact_sp = 0, my_sp_near7 = 0, my_sp_near56 = 0;
    int32_t en_unact_sp = 0, en_sp_near7 = 0, en_sp_near56 = 0;
    int32_t my_max_strike_5x5 = 0, my_total_strike = 0;
    int32_t en_max_strike_5x5 = 0, en_total_strike = 0;
    int32_t my_sp_shield_cnt = 0;

    int32_t valid_cnt = 0, sum_cells = 0, max_cells = 0, min_cells = 99;
    int32_t big_cnt = 0, small_cnt = 0, playable_sp_cnt = 0;
    int32_t best_sp_cells = 0, next_sp_cells = 0, max_sp_cost = 0;
    int32_t bricked_cnt = 0, bricked_sum_cells = 0, endangered_cnt = 0, playable_any_cnt = 0;
    int32_t playable_sum_cells = 0, playable_max_cells = 0;
    int32_t s, dr, dc, d;

    memset(out, 0, sizeof(int16_t) * TT_NNUE_INPUT_DIM);

    /* 1. Single pass over board for tile counts, Voronoi histogram, 1/2-holes & 5x5 SP exposure */
    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            int32_t idx = TT_B_IDX(r, c);
            uint8_t cell = board[idx];
            if (cell == (uint8_t)CELL_WALL) {
                continue;
            }
            playable++;
            if (r < b_min_r) b_min_r = r;
            if (r > b_max_r) b_max_r = r;
            if (c < b_min_c) b_min_c = c;
            if (c > b_max_c) b_max_c = c;

            if (cell == (uint8_t)CELL_MY_NORMAL || cell == (uint8_t)CELL_MY_SPECIAL) {
                my_tiles++;
                has_my_tile = true;
                if (r < my_min_r) my_min_r = r;
                if (r > my_max_r) my_max_r = r;
                if (c < my_min_c) my_min_c = c;
                if (c > my_max_c) my_max_c = c;

                if (cell == (uint8_t)CELL_MY_SPECIAL) {
                    uint8_t filled = tt_count_filled_8nb(board, r, c);
                    int32_t en_in_5x5 = 0;
                    bool has_en_adj2 = false;
                    my_sp_tiles++;
                    has_my_sp = true;
                    if (r < sp_min_r) sp_min_r = r;
                    if (r > sp_max_r) sp_max_r = r;
                    if (c < sp_min_c) sp_min_c = c;
                    if (c > sp_max_c) sp_max_c = c;

                    if (filled < 8u) {
                        my_unact_sp++;
                        if (filled == 7u) {
                            my_sp_near7++;
                        } else if (filled >= 5u) {
                            my_sp_near56++;
                        }
                    }
                    for (dr = -2; dr <= 2; ++dr) {
                        int32_t nr = r + dr;
                        if (nr < 0 || nr >= TT_BOARD_MAX_SIZE) continue;
                        for (dc = -2; dc <= 2; ++dc) {
                            int32_t nc = c + dc;
                            uint8_t nb;
                            if (nc < 0 || nc >= TT_BOARD_MAX_SIZE) continue;
                            nb = board[TT_B_IDX(nr, nc)];
                            if (nb == (uint8_t)CELL_ENEMY_NORMAL) {
                                en_in_5x5++;
                                has_en_adj2 = true;
                            } else if (nb == (uint8_t)CELL_ENEMY_SPECIAL) {
                                has_en_adj2 = true;
                            }
                        }
                    }
                    if (en_in_5x5 > my_max_strike_5x5) {
                        my_max_strike_5x5 = en_in_5x5;
                    }
                    if (has_en_adj2) {
                        my_sp_shield_cnt++;
                    }
                } else {
                    bool exposed = false;
                    for (dr = -2; dr <= 2 && !exposed; ++dr) {
                        int32_t nr = r + dr;
                        if (nr < 0 || nr >= TT_BOARD_MAX_SIZE) continue;
                        for (dc = -2; dc <= 2; ++dc) {
                            int32_t nc = c + dc;
                            if (nc >= 0 && nc < TT_BOARD_MAX_SIZE &&
                                board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_ENEMY_SPECIAL) {
                                exposed = true;
                                break;
                            }
                        }
                    }
                    if (exposed) {
                        en_total_strike++;
                    }
                }
            } else if (cell == (uint8_t)CELL_ENEMY_NORMAL || cell == (uint8_t)CELL_ENEMY_SPECIAL) {
                en_tiles++;
                if (cell == (uint8_t)CELL_ENEMY_SPECIAL) {
                    uint8_t filled = tt_count_filled_8nb(board, r, c);
                    int32_t my_in_5x5 = 0;
                    en_sp_tiles++;
                    if (filled < 8u) {
                        en_unact_sp++;
                        if (filled == 7u) {
                            en_sp_near7++;
                        } else if (filled >= 5u) {
                            en_sp_near56++;
                        }
                    }
                    for (dr = -2; dr <= 2; ++dr) {
                        int32_t nr = r + dr;
                        if (nr < 0 || nr >= TT_BOARD_MAX_SIZE) continue;
                        for (dc = -2; dc <= 2; ++dc) {
                            int32_t nc = c + dc;
                            if (nc >= 0 && nc < TT_BOARD_MAX_SIZE &&
                                board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_MY_NORMAL) {
                                my_in_5x5++;
                            }
                        }
                    }
                    if (my_in_5x5 > en_max_strike_5x5) {
                        en_max_strike_5x5 = my_in_5x5;
                    }
                } else {
                    bool exposed = false;
                    for (dr = -2; dr <= 2 && !exposed; ++dr) {
                        int32_t nr = r + dr;
                        if (nr < 0 || nr >= TT_BOARD_MAX_SIZE) continue;
                        for (dc = -2; dc <= 2; ++dc) {
                            int32_t nc = c + dc;
                            if (nc >= 0 && nc < TT_BOARD_MAX_SIZE &&
                                board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_MY_SPECIAL) {
                                exposed = true;
                                break;
                            }
                        }
                    }
                    if (exposed) {
                        my_total_strike++;
                    }
                }
            } else if (cell == (uint8_t)CELL_EMPTY) {
                uint8_t dm = dist_my[idx];
                uint8_t de = dist_en[idx];
                bool in_my_half = (dm != 0xFFu && (de == 0xFFu || dm <= de));
                bool in_en_half = (de != 0xFFu && (dm == 0xFFu || de <= dm));
                int32_t empty_8nb = 0, empty_4nb = 0;
                int32_t pair_r = -1, pair_c = -1;

                empty_tiles++;
                if (dm == 1u) {
                    my_frontier_d1++;
                    if (de != 0xFFu && (int32_t)de < min_front_dist) {
                        min_front_dist = (int32_t)de;
                    }
                }
                if (de == 1u) {
                    en_frontier_d1++;
                }
                if (dm == 1u && de == 1u) {
                    clash_d1_d1++;
                }

                if (dm != 0xFFu && de == 0xFFu) {
                    my_excl++;
                } else if (de != 0xFFu && dm == 0xFFu) {
                    en_excl++;
                } else if (dm != 0xFFu && de != 0xFFu) {
                    int32_t diff = (int32_t)de - (int32_t)dm;
                    has_contested = true;
                    if (diff >= 2) {
                        contested_my_deep++;
                    } else if (diff == 1) {
                        contested_my_shallow++;
                    } else if (diff == 0) {
                        contested_tie++;
                    } else if (diff == -1) {
                        contested_en_shallow++;
                    } else {
                        contested_en_deep++;
                    }
                }

                for (d = 0; d < 8; ++d) {
                    int32_t nr = r + s_dr8[d];
                    int32_t nc = c + s_dc8[d];
                    if (tt_in_bounds(nr, nc) && board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_EMPTY) {
                        empty_8nb++;
                        pair_r = nr;
                        pair_c = nc;
                    }
                }
                for (d = 0; d < 4; ++d) {
                    int32_t nr = r + s_dr4[d];
                    int32_t nc = c + s_dc4[d];
                    if (tt_in_bounds(nr, nc) && board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_EMPTY) {
                        empty_4nb++;
                    }
                }
                if (in_my_half && empty_4nb <= 1) {
                    my_narrow_empty++;
                }
                if (empty_8nb == 0) {
                    if (in_my_half) {
                        my_dead_1++;
                    } else if (in_en_half) {
                        en_dead++;
                    }
                } else if (empty_8nb == 1 && ((r < pair_r) || (r == pair_r && c < pair_c))) {
                    int32_t pair_empty_8 = 0;
                    for (d = 0; d < 8; ++d) {
                        int32_t mr = pair_r + s_dr8[d];
                        int32_t mc = pair_c + s_dc8[d];
                        if (tt_in_bounds(mr, mc) && board[TT_B_IDX(mr, mc)] == (uint8_t)CELL_EMPTY) {
                            pair_empty_8++;
                            if (pair_empty_8 > 1) break;
                        }
                    }
                    if (pair_empty_8 == 1) {
                        uint8_t pdm = dist_my[TT_B_IDX(pair_r, pair_c)];
                        uint8_t pde = dist_en[TT_B_IDX(pair_r, pair_c)];
                        if (dm != 0xFFu || de != 0xFFu || pdm != 0xFFu || pde != 0xFFu) {
                            int32_t dms = ((dm == 0xFFu) ? 1000 : (int32_t)dm) +
                                          ((pdm == 0xFFu) ? 1000 : (int32_t)pdm);
                            int32_t des = ((de == 0xFFu) ? 1000 : (int32_t)de) +
                                          ((pde == 0xFFu) ? 1000 : (int32_t)pde);
                            if (dms <= des) {
                                my_dead_2++;
                            } else {
                                en_dead++;
                            }
                        }
                    }
                }
            }
        }
    }

    /* 2. Spatial 2x2 and 3x3 pocket counts inside active board bbox */
    if (b_max_r >= b_min_r + 1 && b_max_c >= b_min_c + 1) {
        int32_t r_end2 = b_max_r - 1;
        int32_t c_end2 = b_max_c - 1;
        for (r = b_min_r; r <= r_end2; ++r) {
            for (c = b_min_c; c <= c_end2; ++c) {
                int32_t i00 = TT_B_IDX(r, c);
                int32_t i01 = TT_B_IDX(r, c + 1);
                int32_t i10 = TT_B_IDX(r + 1, c);
                int32_t i11 = TT_B_IDX(r + 1, c + 1);
                if (board[i00] == (uint8_t)CELL_EMPTY &&
                    board[i01] == (uint8_t)CELL_EMPTY &&
                    board[i10] == (uint8_t)CELL_EMPTY &&
                    board[i11] == (uint8_t)CELL_EMPTY) {
                    int32_t corners[4] = { i00, i01, i10, i11 };
                    int32_t cnt_my = 0, cnt_en = 0;
                    bool has_d1_my = false;
                    int32_t k;
                    for (k = 0; k < 4; ++k) {
                        uint8_t dm = dist_my[corners[k]];
                        uint8_t de = dist_en[corners[k]];
                        if (dm != 0xFFu && (de == 0xFFu || dm <= de)) cnt_my++;
                        if (de != 0xFFu && (dm == 0xFFu || de <= dm)) cnt_en++;
                        if (dm == 1u) has_d1_my = true;
                    }
                    if (cnt_my >= 2) {
                        my_open_2x2++;
                        if (has_d1_my) my_frontier_2x2++;
                    }
                    if (cnt_en >= 2) {
                        en_open_2x2++;
                    }
                }
            }
        }
    }
    if (b_max_r >= b_min_r + 2 && b_max_c >= b_min_c + 2) {
        int32_t r_end3 = b_max_r - 1;
        int32_t c_end3 = b_max_c - 1;
        for (r = b_min_r + 1; r <= r_end3; ++r) {
            for (c = b_min_c + 1; c <= c_end3; ++c) {
                bool all_emp = true;
                for (dr = -1; dr <= 1 && all_emp; ++dr) {
                    for (dc = -1; dc <= 1; ++dc) {
                        if (board[TT_B_IDX(r + dr, c + dc)] != (uint8_t)CELL_EMPTY) {
                            all_emp = false;
                            break;
                        }
                    }
                }
                if (all_emp) {
                    int32_t cidx = TT_B_IDX(r, c);
                    uint8_t dm = dist_my[cidx];
                    uint8_t de = dist_en[cidx];
                    if (dm != 0xFFu && (de == 0xFFu || dm <= de)) my_open_3x3++;
                    if (de != 0xFFu && (dm == 0xFFu || de <= dm)) en_open_3x3++;
                }
            }
        }
    }

    /* 3. Hand composition & playability (normalized over non-used valid slots) */
    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        int32_t cc, nm = 0;
        bool can_sp = false;
        if (((used_hand_mask & (1u << s)) != 0u) || !hand[s].valid) {
            continue;
        }
        cc = (int32_t)hand[s].cell_count;
        valid_cnt++;
        sum_cells += cc;
        if (cc > max_cells) max_cells = cc;
        if (cc < min_cells) min_cells = cc;
        if (cc >= 10) big_cnt++;
        if (cc <= 5) small_cnt++;
        if ((int32_t)hand[s].sp_cost > max_sp_cost) {
            max_sp_cost = (int32_t)hand[s].sp_cost;
        }

        if (has_my_tile) {
            nm = tt_count_legal_capped_rots(
                board, rots, s, my_min_r, my_max_r, my_min_c, my_max_c, false, 3
            );
        }
        if (has_my_sp && hand[s].sp_cost > 0u) {
            if (my_sp >= hand[s].sp_cost) {
                can_sp = (tt_count_legal_capped_rots(
                              board, rots, s, sp_min_r, sp_max_r, sp_min_c, sp_max_c, true, 1
                          ) > 0);
            } else if (hand[s].sp_cost == (uint8_t)(my_sp + 1u) &&
                       cc > next_sp_cells) {
                next_sp_cells = cc;
            }
        }
        if (can_sp) {
            playable_sp_cnt++;
            if (cc > best_sp_cells) best_sp_cells = cc;
        }
        if (nm == 0) {
            bricked_cnt++;
            bricked_sum_cells += cc;
        } else if (cc >= 7 && nm <= 2) {
            endangered_cnt++;
        }
        if (nm > 0 || can_sp) {
            playable_any_cnt++;
            playable_sum_cells += cc;
            if (cc > playable_max_cells) playable_max_cells = cc;
        }
    }

    /* 4. Pack 64 clamped features in [-127, 127] */
    {
        int32_t eff_t = (turn_left > 0u) ? (int32_t)turn_left : 12;
        int32_t cap = eff_t * (tt_is_compact_board((uint16_t)playable) ? 6 : TT_EXCL_CELLS_PER_TURN);
        int32_t play_denom = tt_max_i32(1, playable);

        out[0] = tt_nnue_clamp_i16((int32_t)turn_left * 10, 0, 127);
        out[1] = (turn_left <= 3u) ? 100 : 0;
        out[2] = tt_nnue_clamp_i16(my_tiles - en_tiles, -127, 127);
        out[3] = tt_nnue_clamp_i16((my_tiles * 127) / play_denom, 0, 127);
        out[4] = tt_nnue_clamp_i16((en_tiles * 127) / play_denom, 0, 127);
        out[5] = tt_nnue_clamp_i16((empty_tiles * 127) / play_denom, 0, 127);
        out[6] = tt_nnue_clamp_i16((my_sp_tiles - en_sp_tiles) * 10, -127, 127);
        out[7] = (!has_contested) ? 100 : 0;

        out[8]  = tt_nnue_clamp_i16((tt_min_i32(my_excl, cap) * 127) / play_denom, 0, 127);
        out[9]  = tt_nnue_clamp_i16((tt_min_i32(en_excl, cap) * 127) / play_denom, 0, 127);
        out[10] = tt_nnue_clamp_i16(tt_max_i32(0, my_excl - cap) * 2, 0, 127);
        out[11] = tt_nnue_clamp_i16((contested_my_deep * 240) / play_denom, 0, 127);
        out[12] = tt_nnue_clamp_i16((contested_my_shallow * 240) / play_denom, 0, 127);
        out[13] = tt_nnue_clamp_i16((contested_tie * 240) / play_denom, 0, 127);
        out[14] = tt_nnue_clamp_i16((contested_en_shallow * 240) / play_denom, 0, 127);
        out[15] = tt_nnue_clamp_i16((contested_en_deep * 240) / play_denom, 0, 127);
        out[16] = tt_nnue_clamp_i16((my_frontier_d1 * 240) / play_denom, 0, 127);
        out[17] = tt_nnue_clamp_i16((en_frontier_d1 * 240) / play_denom, 0, 127);
        out[18] = tt_nnue_clamp_i16((clash_d1_d1 * 240) / play_denom, 0, 127);
        out[19] = tt_nnue_clamp_i16(min_front_dist * 12, 0, 127);

        out[20] = tt_nnue_clamp_i16((my_open_2x2 * 240) / play_denom, 0, 127);
        out[21] = tt_nnue_clamp_i16((en_open_2x2 * 240) / play_denom, 0, 127);
        out[22] = tt_nnue_clamp_i16((my_open_3x3 * 240) / play_denom, 0, 127);
        out[23] = tt_nnue_clamp_i16((en_open_3x3 * 240) / play_denom, 0, 127);
        out[24] = tt_nnue_clamp_i16(my_dead_1 * 10, 0, 127);
        out[25] = tt_nnue_clamp_i16(my_dead_2 * 8, 0, 127);
        out[26] = tt_nnue_clamp_i16((my_narrow_empty * 240) / play_denom, 0, 127);
        out[27] = tt_nnue_clamp_i16(en_dead * 8, 0, 127);
        out[28] = tt_nnue_clamp_i16((my_frontier_2x2 * 240) / play_denom, 0, 127);
        out[29] = tt_nnue_clamp_i16((my_frontier_d1 * 16) / (my_open_2x2 + 1), 0, 127);

        out[30] = tt_nnue_clamp_i16((int32_t)my_sp * 8, 0, 127);
        out[31] = tt_nnue_clamp_i16((int32_t)enemy_sp * 8, 0, 127);
        out[32] = tt_nnue_clamp_i16(((int32_t)my_sp - (int32_t)enemy_sp) * 12, -127, 127);
        out[33] = tt_nnue_clamp_i16(my_unact_sp * 16, 0, 127);
        out[34] = tt_nnue_clamp_i16(my_sp_near7 * 28, 0, 127);
        out[35] = tt_nnue_clamp_i16(my_sp_near56 * 18, 0, 127);
        out[36] = tt_nnue_clamp_i16(en_unact_sp * 16, 0, 127);
        out[37] = tt_nnue_clamp_i16(en_sp_near7 * 28, 0, 127);
        out[38] = tt_nnue_clamp_i16(en_sp_near56 * 18, 0, 127);
        out[39] = tt_nnue_clamp_i16(my_max_strike_5x5 * 8, 0, 127);
        out[40] = tt_nnue_clamp_i16(my_total_strike * 4, 0, 127);
        out[41] = tt_nnue_clamp_i16(en_max_strike_5x5 * 8, 0, 127);
        out[42] = tt_nnue_clamp_i16(en_total_strike * 4, 0, 127);
        out[43] = tt_nnue_clamp_i16(
            en_max_strike_5x5 * ((enemy_sp >= 5u) ? 10 : ((enemy_sp >= 3u) ? 5 : 0)), 0, 127
        );

        if (valid_cnt > 0) {
            out[44] = (playable_any_cnt > 0)
                          ? tt_nnue_clamp_i16((playable_sum_cells * 8) / playable_any_cnt, 0, 127)
                          : 0;
            out[45] = tt_nnue_clamp_i16(playable_max_cells * 6, 0, 127);
            out[46] = tt_nnue_clamp_i16(min_cells * 8, 0, 127);
            out[47] = tt_nnue_clamp_i16((big_cnt * 100) / valid_cnt, 0, 127);
            out[48] = tt_nnue_clamp_i16((small_cnt * 100) / valid_cnt, 0, 127);
            out[49] = tt_nnue_clamp_i16((playable_sp_cnt * 100) / valid_cnt, 0, 127);
            out[50] = tt_nnue_clamp_i16(best_sp_cells * 6, 0, 127);
            out[51] = tt_nnue_clamp_i16(next_sp_cells * 6, 0, 127);
            out[52] = tt_nnue_clamp_i16((bricked_cnt * 100) / valid_cnt, 0, 127);
            out[53] = (bricked_cnt > 0)
                          ? tt_nnue_clamp_i16((bricked_sum_cells * 8) / bricked_cnt, 0, 127)
                          : 0;
            out[54] = tt_nnue_clamp_i16((endangered_cnt * 100) / valid_cnt, 0, 127);
            out[55] = tt_nnue_clamp_i16((playable_any_cnt * 100) / valid_cnt, 0, 127);
        }

        out[56] = tt_nnue_clamp_i16(
            (deck_info->rem_big_cards != TT_DECK_UNKNOWN)
                ? ((int32_t)deck_info->rem_big_cards * 15)
                : ((int32_t)turn_left * 4),
            0, 127
        );
        out[57] = (deck_info->has_1cell_card == 1u || deck_info->has_2cell_card == 1u)
                      ? 100
                      : ((deck_info->has_1cell_card == TT_DECK_UNKNOWN) ? 50 : 0);
        out[58] = (max_sp_cost > 0)
                      ? tt_nnue_clamp_i16(((int32_t)my_sp - max_sp_cost) * 12, -127, 127)
                      : 0;
        out[59] = tt_nnue_clamp_i16((int32_t)enemy_sp * tt_min_i32((int32_t)turn_left, 6) * 3, 0, 127);
        out[60] = tt_nnue_clamp_i16(
            (my_tiles - en_tiles) +
            (tt_min_i32(my_excl, cap) - tt_min_i32(en_excl, cap)) +
            (contested_my_deep - contested_en_deep) / 2,
            -127, 127
        );
        out[61] = (best_sp_cells > 0) ? tt_nnue_clamp_i16(my_max_strike_5x5 * 8, 0, 127) : 0;
        out[62] = tt_nnue_clamp_i16(my_sp_shield_cnt * 20, 0, 127);
        out[63] = tt_nnue_clamp_i16((playable * 127) / 260, 0, 127);
    }
}

static void tt_nnue_extract_features_internal(
    const uint8_t *board,
    const uint8_t *dist_my,
    const uint8_t *dist_en,
    const TableturfStatePacket_t *state,
    uint8_t turn_left,
    uint8_t my_sp,
    uint8_t enemy_sp,
    uint32_t used_hand_mask,
    int16_t out[TT_NNUE_INPUT_DIM]
) {
    tt_nnue_extract_features_ex(
        board, dist_my, dist_en, state->hand, &state->deck_info,
        (const CardCellList_t (*)[4])s_rot_cells,
        turn_left, my_sp, enemy_sp, used_hand_mask, out
    );
}

int32_t tt_ai_eval_nnue_board_reentrant(
    const uint8_t *board,
    const HandCardInfo_t hand[TT_HAND_CARD_COUNT],
    const DeckSummary_t *deck_info,
    uint8_t turn_left,
    uint8_t my_sp,
    uint8_t enemy_sp,
    uint32_t used_hand_mask,
    uint8_t *dist_my,
    uint8_t *dist_en,
    uint16_t *bfs_q
) {
    CardCellList_t local_rots[TT_HAND_CARD_COUNT][4];
    int16_t feat[TT_NNUE_INPUT_DIM];
    int32_t slot;
    for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
        tt_build_rotations_from_grid(hand[slot].grid, hand[slot].valid != 0u, local_rots[slot], true);
    }
    tt_bfs_empty_distances_ex(board, false, dist_my, bfs_q);
    tt_bfs_empty_distances_ex(board, true, dist_en, bfs_q);
    tt_nnue_extract_features_ex(
        board, dist_my, dist_en, hand, deck_info,
        (const CardCellList_t (*)[4])local_rots,
        turn_left, my_sp, enemy_sp, used_hand_mask, feat
    );
    return Tableturf_NNUE_EvaluateFeatures(feat, turn_left);
}

static int32_t tt_adversarial_mean_pct(bool is_passerby_wc) {
    return is_passerby_wc ? 50 : 60;
}

static void tt_eval_adversarial_candidates(
    const uint8_t *work_board,
    const TableturfStatePacket_t *state,
    const BoardSummary_t *sum,
    const AI_StageWeights_t *stage_w,
    int32_t eff_w_nnue,
    int32_t base_nnue,
    bool use_real_pool,
    bool is_passerby_wc,
    AI_Decision_t *beam,
    int32_t beam_count
) {
    const int32_t mean_pct = tt_adversarial_mean_pct(is_passerby_wc);
    const int32_t worst_pct = 100 - mean_pct;
    EnemyThreat_t threats[TT_MAX_EN_THREATS];
    int32_t threat_cnt = 0;
    uint8_t eff_t = (state->turn_left > 0u) ? state->turn_left : 12u;
    uint8_t rem_t = (eff_t > 1u) ? (uint8_t)(eff_t - 1u) : 0u;
    bool run_adv = (stage_w->w_adversarial > 0);
    bool run_nn = (eff_w_nnue > 0);
    int32_t m, k;

    if (beam_count <= 0 || (!run_adv && !run_nn) || !sum->has_enemy_tile || state->turn_left < 2u) {
        return;
    }

    tt_generate_enemy_threats(work_board, sum, sum->resolved_enemy_sp, state->turn_left, use_real_pool, threats, &threat_cnt);

    /* Precompute baseline enemy territory if enemy plays uncontested normal threat */
    for (m = 0; m < threat_cnt; ++m) {
        if (!threats[m].use_sp && m < 2 && sum->has_contested_empty && state->turn_left >= 4u) {
            const CardCellList_t *elist = tt_get_enemy_rot_list(use_real_pool, threats[m].tmpl_idx, threats[m].rot);
            memcpy(s_sim_board, work_board, TT_BOARD_FLAT_SIZE);
            tt_apply_enemy_card_to_board(s_sim_board, elist, threats[m].r0, threats[m].c0);
            threats[m].base_terr = tt_eval_territory_bfs(s_sim_board, eff_t, rem_t, false);
            threats[m].has_base_terr = true;
        }
    }

    for (k = 0; k < beam_count; ++k) {
        AI_Decision_t *cand = &beam[k];
        const CardCellList_t *mylist = &s_rot_cells[cand->card_slot][cand->rotation];
        int32_t cand_raw_delta = (stage_w->w_territory > 0)
                                     ? ((cand->breakdown.territory_score * 8) / stage_w->w_territory)
                                     : 0;
        int32_t sum_w_sc = 0;
        int32_t sum_w = 0;
        int32_t worst_sc = 0;
        int32_t mat_score = 0;
        int32_t exp_pen = 0;
        int32_t nn_w_sum = 0;
        int32_t nn_w_tot = 0;
        int32_t nn_worst = 0;

        if (threat_cnt > 0) {
            worst_sc = 2147483647;
            nn_worst = 2147483647;
            for (m = 0; m < threat_cnt; ++m) {
                const CardCellList_t *elist = tt_get_enemy_rot_list(use_real_pool, threats[m].tmpl_idx, threats[m].rot);
                int32_t lost = 0, walls = 0, wiped = 0;
                int32_t sc = 0;
                bool sim_bfs_done = false;
                uint8_t u;

                tt_apply_simultaneous_moves(
                    s_sim_board,
                    work_board,
                    mylist,
                    (int32_t)cand->anchor_row,
                    (int32_t)cand->anchor_col,
                    cand->use_sp != 0u,
                    elist,
                    (int32_t)threats[m].r0,
                    (int32_t)threats[m].c0,
                    threats[m].use_sp != 0u,
                    &lost,
                    &walls,
                    &wiped
                );

                if (run_adv) {
                    sc = -(lost * 2 + walls) * 90;
                    if (threats[m].use_sp) {
                        int32_t extra_wiped = wiped - threats[m].base_wiped;
                        if (extra_wiped > 0) {
                            sc -= extra_wiped * 160;
                        }
                    } else if (threats[m].has_base_terr && stage_w->w_territory > 0) {
                        int32_t sim_terr = tt_eval_territory_bfs(s_sim_board, rem_t, rem_t, false);
                        int32_t race_delta = (sim_terr - threats[m].base_terr) - cand_raw_delta;
                        sim_bfs_done = true;
                        if (race_delta < 0) {
                            sc += (race_delta * stage_w->w_territory) / 12;
                        }
                    }

                    for (u = 0u; u < sum->enemy_unact_sp_count; ++u) {
                        int32_t sp_r = sum->enemy_unact_sp[u].r;
                        int32_t sp_c = sum->enemy_unact_sp[u].c;
                        bool cand_touches = false;
                        uint8_t ci;
                        for (ci = 0u; ci < mylist->count; ++ci) {
                            int32_t cr = (int32_t)cand->anchor_row + mylist->cells[ci].dr;
                            int32_t cc = (int32_t)cand->anchor_col + mylist->cells[ci].dc;
                            if (tt_abs_i32(cr - sp_r) <= 1 && tt_abs_i32(cc - sp_c) <= 1) {
                                cand_touches = true;
                                break;
                            }
                        }
                        if (cand_touches && tt_count_filled_8nb(s_sim_board, sp_r, sp_c) == 8u) {
                            sc -= 150;
                        }
                    }

                    sum_w_sc += sc * threats[m].weight;
                    sum_w += threats[m].weight;
                    if (sc < worst_sc) {
                        worst_sc = sc;
                    }
                }

                if (run_nn) {
                    int16_t nn_feat[TT_NNUE_INPUT_DIM];
                    uint8_t my_sp_after = tt_estimate_sp_after_move(
                        s_sim_board, sum, mylist, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col,
                        state->my_sp, state->hand[cand->card_slot].sp_cost, cand->use_sp != 0u
                    );
                    uint8_t en_sp_after = tt_estimate_enemy_sp_after_move(
                        s_sim_board, sum, elist, (int32_t)threats[m].r0, (int32_t)threats[m].c0,
                        sum->resolved_enemy_sp, threats[m].sp_cost, threats[m].use_sp != 0u
                    );
                    int32_t nn_sim;

                    if (!sim_bfs_done) {
                        tt_bfs_empty_distances(s_sim_board, false, s_dist_my);
                        tt_bfs_empty_distances(s_sim_board, true, s_dist_en);
                    }
                    tt_nnue_extract_features_internal(
                        s_sim_board, s_dist_my, s_dist_en, state, rem_t,
                        my_sp_after, en_sp_after, (uint32_t)(1u << cand->card_slot), nn_feat
                    );
                    nn_sim = Tableturf_NNUE_EvaluateFeatures(nn_feat, rem_t);
                    nn_w_sum += nn_sim * threats[m].weight;
                    nn_w_tot += threats[m].weight;
                    if (nn_sim < nn_worst) {
                        nn_worst = nn_sim;
                    }
                }
            }
            if (run_adv && sum_w > 0) {
                int32_t mean_sc = sum_w_sc / sum_w;
                mat_score = (mean_pct * mean_sc + worst_pct * worst_sc) / 100;
            }
        } else if (run_nn) {
            /* Symmetric fallback when enemy has 0 legal threats (must Pass for +1 SP):
             * evaluate cand against enemy Pass so Root Pass cannot get an asymmetric NNUE bonus. */
            int16_t nn_feat[TT_NNUE_INPUT_DIM];
            uint8_t en_sp_after = (sum->resolved_enemy_sp < 30u)
                                      ? (uint8_t)(sum->resolved_enemy_sp + 1u)
                                      : 30u;
            uint8_t my_sp_after;
            int32_t nn_sim;
            uint8_t u;
            memcpy(s_sim_board, work_board, TT_BOARD_FLAT_SIZE);
            tt_apply_card_to_board(
                s_sim_board, mylist, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col
            );
            my_sp_after = tt_estimate_sp_after_move(
                s_sim_board, sum, mylist, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col,
                state->my_sp, state->hand[cand->card_slot].sp_cost, cand->use_sp != 0u
            );
            for (u = 0u; u < sum->enemy_unact_sp_count; ++u) {
                if (tt_count_filled_8nb(
                        s_sim_board, sum->enemy_unact_sp[u].r, sum->enemy_unact_sp[u].c
                    ) == 8u &&
                    en_sp_after < 30u) {
                    en_sp_after++;
                }
            }
            tt_bfs_empty_distances(s_sim_board, false, s_dist_my);
            tt_bfs_empty_distances(s_sim_board, true, s_dist_en);
            tt_nnue_extract_features_internal(
                s_sim_board, s_dist_my, s_dist_en, state, rem_t,
                my_sp_after, en_sp_after, (uint32_t)(1u << cand->card_slot), nn_feat
            );
            nn_sim = Tableturf_NNUE_EvaluateFeatures(nn_feat, rem_t);
            nn_w_sum = nn_sim;
            nn_w_tot = 1;
            nn_worst = nn_sim;
        }

        if (run_adv) {
            /* Next-turn enemy SP nuke exposure check: avoid clustering fragile MY_NORMAL near live ENEMY_SPECIAL */
            if (sum->resolved_enemy_sp >= 3u && sum->has_enemy_sp) {
                int32_t exposed_norm = 0;
                int32_t shield_sp = 0;
                uint8_t ci;
                for (ci = 0u; ci < mylist->count; ++ci) {
                    int32_t r = (int32_t)cand->anchor_row + mylist->cells[ci].dr;
                    int32_t c = (int32_t)cand->anchor_col + mylist->cells[ci].dc;
                    int32_t dr, dc;
                    bool near_en_sp = false;
                    if (work_board[TT_B_IDX(r, c)] != (uint8_t)CELL_EMPTY) {
                        continue;
                    }
                    for (dr = -2; dr <= 2 && !near_en_sp; ++dr) {
                        int32_t nr = r + dr;
                        if (nr < 0 || nr >= TT_BOARD_MAX_SIZE) continue;
                        for (dc = -2; dc <= 2; ++dc) {
                            int32_t nc = c + dc;
                            if (nc >= 0 && nc < TT_BOARD_MAX_SIZE &&
                                work_board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_ENEMY_SPECIAL) {
                                near_en_sp = true;
                                break;
                            }
                        }
                    }
                    if (near_en_sp) {
                        if (mylist->cells[ci].is_special) {
                            if (shield_sp < 2) shield_sp++;
                        } else {
                            exposed_norm++;
                        }
                    }
                }
                {
                    int32_t net_exp = tt_max_i32(0, exposed_norm - shield_sp);
                    exp_pen = net_exp * ((sum->resolved_enemy_sp >= 5u) ? 45 : 25);
                }
            }
            cand->breakdown.adversarial_score = ((mat_score - exp_pen) * stage_w->w_adversarial) / 100;
        }

        if (run_nn && nn_w_tot > 0) {
            int32_t nn_mean = nn_w_sum / nn_w_tot;
            int32_t nn_adv = (mean_pct * nn_mean + worst_pct * nn_worst) / 100;
            cand->breakdown.nnue_score = ((nn_adv - base_nnue) * eff_w_nnue) / 100;
        }
    }
}

/* -------------------------------------------------------------------------- */
/* L2 (V2.5): Static-Memory Multi-Ply Endgame Solver (Turns 4..1)             */
/* -------------------------------------------------------------------------- */

static int32_t tt_endgame_step_score(
    uint8_t *board,
    const BoardSummary_t *sum,
    const CardCellList_t *list,
    int32_t r0,
    int32_t c0,
    bool use_sp,
    uint8_t sp_cost,
    uint8_t t_rem,
    uint8_t eff_enemy_sp,
    const AI_StageWeights_t *stage_t,
    const AI_StageWeights_t *s2,
    int32_t *out_sp_gained,
    int32_t *out_enemy_ow
) {
    uint8_t saved[TT_MAX_CARD_CELLS];
    uint8_t i;
    int32_t net_area = 0;
    int32_t enemy_ow = 0;
    int32_t sp_gained = 0;
    int32_t enemy_sp_pen = 0;
    int32_t sc;

    for (i = 0u; i < list->count; ++i) {
        int32_t r = r0 + list->cells[i].dr;
        int32_t c = c0 + list->cells[i].dc;
        int32_t idx = TT_B_IDX(r, c);
        uint8_t prev = board[idx];
        saved[i] = prev;
        if (prev == (uint8_t)CELL_EMPTY) {
            net_area += 1;
        } else if (prev == (uint8_t)CELL_ENEMY_NORMAL) {
            net_area += 2;
            enemy_ow += 1;
        }
        board[idx] = list->cells[i].is_special
                         ? (uint8_t)CELL_MY_SPECIAL
                         : (uint8_t)CELL_MY_NORMAL;
    }

    if (t_rem > 1u) {
        for (i = 0u; i < sum->unact_sp_count; ++i) {
            if (tt_count_filled_8nb(board, sum->unact_sp[i].r, sum->unact_sp[i].c) == 8u) {
                sp_gained++;
            }
        }
        for (i = 0u; i < list->count; ++i) {
            if (list->cells[i].is_special) {
                int32_t sr = r0 + list->cells[i].dr;
                int32_t sc_c = c0 + list->cells[i].dc;
                if (tt_count_filled_8nb(board, sr, sc_c) == 8u) {
                    sp_gained++;
                }
            }
        }
        if (s2->p_enemy_sp > 0) {
            for (i = 0u; i < sum->enemy_unact_sp_count; ++i) {
                uint8_t f_after = tt_count_filled_8nb(
                    board, sum->enemy_unact_sp[i].r, sum->enemy_unact_sp[i].c
                );
                if (f_after == 8u) {
                    enemy_sp_pen += s2->p_enemy_sp;
                }
            }
        }
    }

    for (i = 0u; i < list->count; ++i) {
        int32_t r = r0 + list->cells[i].dr;
        int32_t c = c0 + list->cells[i].dc;
        board[TT_B_IDX(r, c)] = saved[i];
    }

    sc = net_area * s2->w_area + (enemy_ow * s2->w_enemy_overwrite) / 5 - enemy_sp_pen;
    if (t_rem >= 2u) {
        sc += sp_gained * (s2->w_sp_gain / 2);
        if (use_sp) {
            if (t_rem >= 3u) {
                sc -= ((int32_t)sp_cost * stage_t->p_sp_unit) / 2 +
                      enemy_ow * ((eff_enemy_sp >= 3u) ? 110 : 50);
                if (enemy_ow <= 2 && sp_gained == 0) {
                    sc -= stage_t->p_sp_waste;
                }
            } else {
                int32_t ow_risk = (eff_enemy_sp >= 3u) ? 105 : 55;
                int32_t sp_hold = (eff_enemy_sp >= 3u) ? (s2->p_sp_unit / 3) : (s2->p_sp_unit / 4);
                sc -= (int32_t)sp_cost * sp_hold + enemy_ow * ow_risk;
            }
        }
    }

    if (out_sp_gained != NULL) *out_sp_gained = sp_gained;
    if (out_enemy_ow != NULL) *out_enemy_ow = enemy_ow;
    return sc;
}

static int32_t tt_endgame_terminal_turn1(
    uint8_t *board,
    const TableturfStatePacket_t *state,
    const BoardSummary_t *sum,
    uint8_t cur_sp,
    uint32_t used_mask,
    const AI_StageWeights_t *s2
) {
    int32_t best_sc = 0; /* 0 = forced Pass on Turn 1 */
    int32_t slot;

    for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
        int32_t sp_mode;
        if (((used_mask & (1u << slot)) != 0u) || !state->hand[slot].valid) {
            continue;
        }
        for (sp_mode = 0; sp_mode <= 1; ++sp_mode) {
            bool use_sp = (sp_mode == 1);
            int32_t terr_min_r, terr_max_r, terr_min_c, terr_max_c;
            int32_t rot;

            if (!use_sp) {
                if (!sum->has_my_tile) continue;
                terr_min_r = sum->my_min_r - 1;
                terr_max_r = sum->my_max_r + 1;
                terr_min_c = sum->my_min_c - 1;
                terr_max_c = sum->my_max_c + 1;
            } else {
                if (!sum->has_my_sp ||
                    state->hand[slot].sp_cost == 0u ||
                    cur_sp < state->hand[slot].sp_cost) {
                    continue;
                }
                terr_min_r = sum->sp_min_r - 1;
                terr_max_r = sum->sp_max_r + 1;
                terr_min_c = sum->sp_min_c - 1;
                terr_max_c = sum->sp_max_c + 1;
            }

            for (rot = 0; rot < 4; ++rot) {
                const CardCellList_t *list = &s_rot_cells[slot][rot];
                int32_t r0_min, r0_max, c0_min, c0_max;
                int32_t r0, c0;
                if (list->count == 0u) continue;
                r0_min = tt_max_i32(-list->min_r, terr_min_r - list->max_r);
                r0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_r, terr_max_r - list->min_r);
                c0_min = tt_max_i32(-list->min_c, terr_min_c - list->max_c);
                c0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_c, terr_max_c - list->min_c);
                for (r0 = r0_min; r0 <= r0_max; ++r0) {
                    for (c0 = c0_min; c0 <= c0_max; ++c0) {
                        int32_t sc;
                        if (!tt_is_valid_placement_fast(board, list, r0, c0, use_sp)) {
                            continue;
                        }
                        sc = tt_endgame_step_score(
                            board, sum, list, r0, c0, use_sp,
                            state->hand[slot].sp_cost, 1u, 0u, s2, s2, NULL, NULL
                        );
                        if (sc > best_sc) {
                            best_sc = sc;
                        }
                    }
                }
            }
        }
    }

    return best_sc;
}

static void tt_endgame_pick_children(
    uint8_t *board,
    const TableturfStatePacket_t *state,
    const BoardSummary_t *sum,
    uint8_t t_rem,
    uint8_t cur_sp,
    uint32_t used_mask,
    uint8_t eff_enemy_sp,
    const AI_StageWeights_t *stage_t,
    const AI_StageWeights_t *s2,
    AI_Decision_t *out_cands,
    int32_t *out_cnt,
    int32_t max_k,
    int32_t slot_nm_out[TT_HAND_CARD_COUNT]
) {
    AI_Decision_t slot_best_nm[TT_HAND_CARD_COUNT];
    bool has_slot_nm[TT_HAND_CARD_COUNT];
    AI_Decision_t best_sp_gain, best_sp;
    bool has_sp_gain = false, has_sp = false;
    int32_t order[TT_HAND_CARD_COUNT];
    int32_t ord_cnt = 0;
    int32_t slot, a, b;

    *out_cnt = 0;
    memset(slot_best_nm, 0, sizeof(slot_best_nm));
    memset(has_slot_nm, 0, sizeof(has_slot_nm));
    memset(&best_sp_gain, 0, sizeof(best_sp_gain));
    memset(&best_sp, 0, sizeof(best_sp));

    for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
        int32_t sp_mode;
        if (slot_nm_out != NULL) slot_nm_out[slot] = 0;
        if (((used_mask & (1u << slot)) != 0u) || !state->hand[slot].valid) {
            continue;
        }
        for (sp_mode = 0; sp_mode <= 1; ++sp_mode) {
            bool use_sp = (sp_mode == 1);
            int32_t terr_min_r, terr_max_r, terr_min_c, terr_max_c;
            int32_t rot;

            if (!use_sp) {
                if (!sum->has_my_tile) continue;
                terr_min_r = sum->my_min_r - 1;
                terr_max_r = sum->my_max_r + 1;
                terr_min_c = sum->my_min_c - 1;
                terr_max_c = sum->my_max_c + 1;
            } else {
                if (!sum->has_my_sp ||
                    state->hand[slot].sp_cost == 0u ||
                    cur_sp < state->hand[slot].sp_cost) {
                    continue;
                }
                terr_min_r = sum->sp_min_r - 1;
                terr_max_r = sum->sp_max_r + 1;
                terr_min_c = sum->sp_min_c - 1;
                terr_max_c = sum->sp_max_c + 1;
            }

            for (rot = 0; rot < 4; ++rot) {
                const CardCellList_t *list = &s_rot_cells[slot][rot];
                int32_t r0_min, r0_max, c0_min, c0_max;
                int32_t r0, c0;
                if (list->count == 0u) continue;
                r0_min = tt_max_i32(-list->min_r, terr_min_r - list->max_r);
                r0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_r, terr_max_r - list->min_r);
                c0_min = tt_max_i32(-list->min_c, terr_min_c - list->max_c);
                c0_max = tt_min_i32((TT_BOARD_MAX_SIZE - 1) - list->max_c, terr_max_c - list->min_c);

                for (r0 = r0_min; r0 <= r0_max; ++r0) {
                    for (c0 = c0_min; c0 <= c0_max; ++c0) {
                        int32_t sp_g = 0, eo = 0;
                        int32_t step_sc;
                        AI_Decision_t cand;
                        if (!tt_is_valid_placement_fast(board, list, r0, c0, use_sp)) {
                            continue;
                        }
                        if (!use_sp && slot_nm_out != NULL) {
                            slot_nm_out[slot]++;
                        }
                        step_sc = tt_endgame_step_score(
                            board, sum, list, r0, c0, use_sp,
                            state->hand[slot].sp_cost, t_rem, eff_enemy_sp, stage_t, s2, &sp_g, &eo
                        );
                        memset(&cand, 0, sizeof(cand));
                        cand.action_type = (uint8_t)AI_ACTION_PLACE;
                        cand.card_slot = (uint8_t)slot;
                        cand.rotation = (uint8_t)rot;
                        cand.use_sp = use_sp ? 1u : 0u;
                        cand.anchor_row = (int8_t)r0;
                        cand.anchor_col = (int8_t)c0;
                        cand.total_score = step_sc;
                        cand.breakdown.ply1_score = step_sc;
                        cand.breakdown.sp_gain_score = sp_g;

                        if (!use_sp) {
                            if (!has_slot_nm[slot] || step_sc > slot_best_nm[slot].total_score) {
                                slot_best_nm[slot] = cand;
                                has_slot_nm[slot] = true;
                            }
                            if (sp_g > 0) {
                                int32_t charge_sc = step_sc + sp_g * 900;
                                if (!has_sp_gain || charge_sc > best_sp_gain.total_score) {
                                    best_sp_gain = cand;
                                    best_sp_gain.total_score = charge_sc;
                                    has_sp_gain = true;
                                }
                            }
                        } else {
                            if (!has_sp || step_sc > best_sp.total_score) {
                                best_sp = cand;
                                has_sp = true;
                            }
                        }
                    }
                }
            }
        }
    }

    for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
        if (has_slot_nm[slot]) {
            order[ord_cnt++] = slot;
        }
    }
    for (a = 0; a < ord_cnt; ++a) {
        for (b = a + 1; b < ord_cnt; ++b) {
            if (slot_best_nm[order[b]].total_score > slot_best_nm[order[a]].total_score) {
                int32_t tmp = order[a];
                order[a] = order[b];
                order[b] = tmp;
            }
        }
    }

    if (ord_cnt > 0) {
        tt_merge_unique(out_cands, out_cnt, max_k, &slot_best_nm[order[0]]);
    }
    if (has_sp) {
        tt_merge_unique(out_cands, out_cnt, max_k, &best_sp);
    }
    if (has_sp_gain) {
        best_sp_gain.total_score = best_sp_gain.breakdown.ply1_score;
        tt_merge_unique(out_cands, out_cnt, max_k, &best_sp_gain);
    }
    for (a = 1; a < ord_cnt; ++a) {
        tt_merge_unique(out_cands, out_cnt, max_k, &slot_best_nm[order[a]]);
    }
}

static int32_t tt_pick_endgame_pass_discard(
    const uint8_t *board,
    const BoardSummary_t *sum,
    const TableturfStatePacket_t *state,
    uint32_t used_mask,
    uint8_t t_rem,
    uint8_t sp_next,
    const int32_t slot_nm_counts[TT_HAND_CARD_COUNT]
) {
    int32_t keep_slot = -1;
    int32_t best_keep_cells = -1;
    int32_t disc_slot = -1;
    int32_t best_disc_val = -2147483647;
    int32_t reach = (int32_t)sp_next + ((t_rem > 2u) ? ((int32_t)t_rem - 2) : 0) +
                    tt_min_i32((int32_t)sum->unact_sp_count, 1);
    uint8_t max_sp_reach = (uint8_t)tt_min_i32(30, reach);
    int32_t s;

    /* Protect the largest geometrically playable finisher unlockable/affordable at sp_next */
    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        if (((used_mask & (1u << s)) != 0u) || !state->hand[s].valid) {
            continue;
        }
        if (state->hand[s].sp_cost > 0u &&
            state->hand[s].sp_cost <= sp_next &&
            tt_card_can_sp_geo(board, sum, &state->hand[s], s)) {
            if ((int32_t)state->hand[s].cell_count > best_keep_cells) {
                best_keep_cells = (int32_t)state->hand[s].cell_count;
                keep_slot = s;
            }
        }
    }

    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        bool has_nm;
        int32_t val;
        if (((used_mask & (1u << s)) != 0u) || !state->hand[s].valid || s == keep_slot) {
            continue;
        }
        has_nm = (slot_nm_counts == NULL) || (slot_nm_counts[s] > 0);
        val = tt_score_pass_discard_card(
            board, sum, &state->hand[s], s, sp_next, max_sp_reach, true,
            has_nm, -1, true
        );
        if (val > best_disc_val) {
            best_disc_val = val;
            disc_slot = s;
        }
    }

    if (disc_slot < 0 && keep_slot >= 0) {
        return -1; /* Only 1 card left; never discard our sole finisher unless forced */
    }
    return disc_slot;
}

static int32_t tt_endgame_dfs(
    int32_t depth,
    uint8_t t_rem,
    uint8_t cur_sp,
    uint32_t used_mask,
    uint8_t eff_enemy_sp,
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *w
) {
    const AI_StageWeights_t *s2 = tt_select_stage_weights(w, 1u);
    const AI_StageWeights_t *stage_t = tt_select_stage_weights(w, t_rem);
    BoardSummary_t sum;
    int32_t slot_nm[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t cand_cnt = 0;
    int32_t max_k = 5;
    int32_t best_total = 0;
    int32_t i;
    uint8_t max_unused_sp = 0u;
    int32_t s;

    tt_summarize_board(s_eg_boards[depth], state->board_center_row, state->board_center_col, &sum);

    if (t_rem <= 1u || depth >= TT_EG_MAX_DEPTH - 1) {
        return tt_endgame_terminal_turn1(s_eg_boards[depth], state, &sum, cur_sp, used_mask, s2);
    }

    tt_endgame_pick_children(
        s_eg_boards[depth],
        state,
        &sum,
        t_rem,
        cur_sp,
        used_mask,
        eff_enemy_sp,
        stage_t,
        s2,
        s_eg_cands[depth],
        &cand_cnt,
        max_k,
        slot_nm
    );

    for (i = 0; i < cand_cnt; ++i) {
        const AI_Decision_t *cand = &s_eg_cands[depth][i];
        const CardCellList_t *list = &s_rot_cells[cand->card_slot][cand->rotation];
        uint8_t sp_after;
        int32_t cont, total;

        memcpy(s_eg_boards[depth + 1], s_eg_boards[depth], TT_BOARD_FLAT_SIZE);
        tt_apply_card_to_board(
            s_eg_boards[depth + 1], list, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col
        );
        sp_after = tt_estimate_sp_after_move(
            s_eg_boards[depth + 1],
            &sum,
            list,
            (int32_t)cand->anchor_row,
            (int32_t)cand->anchor_col,
            cur_sp,
            state->hand[cand->card_slot].sp_cost,
            cand->use_sp != 0u
        );
        cont = tt_endgame_dfs(
            depth + 1,
            (uint8_t)(t_rem - 1u),
            sp_after,
            used_mask | (1u << cand->card_slot),
            eff_enemy_sp,
            state,
            w
        );
        total = cand->breakdown.ply1_score + (cont * 95) / 100;
        if (i == 0 || total > best_total) {
            best_total = total;
        }
    }

    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        if (((used_mask & (1u << s)) == 0u) && state->hand[s].valid) {
            if (state->hand[s].sp_cost > max_unused_sp) {
                max_unused_sp = state->hand[s].sp_cost;
            }
        }
    }

    if (cand_cnt == 0 || cur_sp < max_unused_sp || t_rem == 2u) {
        uint8_t sp_next = (cur_sp < 30u) ? (uint8_t)(cur_sp + 1u) : 30u;
        int32_t disc_slot = tt_pick_endgame_pass_discard(
            s_eg_boards[depth], &sum, state, used_mask, t_rem, sp_next, slot_nm
        );
        if (disc_slot >= 0) {
            int32_t cont_pass, pass_tot;
            memcpy(s_eg_boards[depth + 1], s_eg_boards[depth], TT_BOARD_FLAT_SIZE);
            cont_pass = tt_endgame_dfs(
                depth + 1,
                (uint8_t)(t_rem - 1u),
                sp_next,
                used_mask | (1u << disc_slot),
                eff_enemy_sp,
                state,
                w
            );
            pass_tot = 120 + (cont_pass * 95) / 100;
            if (cand_cnt == 0 || pass_tot > best_total) {
                best_total = pass_tot;
            }
        }
    }

    return best_total;
}

/* Aggregate weighted mean & worst-case score with configurable mean_pct in [0, 100]. */
static int32_t tt_aggregate_weighted_mw(
    int64_t sum_w_sc,
    int32_t sum_w,
    int32_t worst_sc,
    int32_t mean_pct
) {
    int32_t worst_pct = 100 - mean_pct;
    int32_t mean_sc;
    if (sum_w <= 0) {
        return 0;
    }
    mean_sc = (int32_t)(sum_w_sc / (int64_t)sum_w);
    return (mean_pct * mean_sc + worst_pct * worst_sc) / 100;
}

/* Exact 1-step post-simultaneous full-precision Endgame DFS helper (root Place OR root Pass). */
static int32_t tt_eval_root_bilateral_cont(
    const uint8_t *base_board,
    const TableturfStatePacket_t *state,
    const BoardSummary_t *sum,
    const AI_WeightsConfig_t *w,
    const AI_Decision_t *root_move,
    uint8_t disc_slot_if_pass,
    const EnemyThreat_t en_root[2],
    int32_t en_root_cnt,
    bool use_real_pool
) {
    uint8_t next_t = (state->turn_left > 1u) ? (uint8_t)(state->turn_left - 1u) : 1u;
    uint32_t used_mask = (root_move != NULL)
                             ? (uint32_t)(1u << root_move->card_slot)
                             : (uint32_t)(1u << disc_slot_if_pass);
    const CardCellList_t *mylist = (root_move != NULL)
                                       ? &s_rot_cells[root_move->card_slot][root_move->rotation]
                                       : NULL;
    int64_t sum_w_sc = 0;
    int32_t sum_w = 0;
    int32_t worst_sc = 2147483647;
    int32_t m;

    if (en_root_cnt <= 0) {
        uint8_t sp_after;
        uint8_t en_sp_after = (sum->has_enemy_tile && sum->resolved_enemy_sp < 30u)
                                  ? (uint8_t)(sum->resolved_enemy_sp + 1u)
                                  : sum->resolved_enemy_sp;
        memcpy(s_eg_boards[1], base_board, TT_BOARD_FLAT_SIZE);
        if (root_move != NULL) {
            tt_apply_card_to_board(
                s_eg_boards[1], mylist, (int32_t)root_move->anchor_row, (int32_t)root_move->anchor_col
            );
            sp_after = tt_estimate_sp_after_move(
                s_eg_boards[1], sum, mylist,
                (int32_t)root_move->anchor_row, (int32_t)root_move->anchor_col,
                state->my_sp, state->hand[root_move->card_slot].sp_cost, root_move->use_sp != 0u
            );
        } else {
            sp_after = (state->my_sp < 30u) ? (uint8_t)(state->my_sp + 1u) : 30u;
        }
        return tt_endgame_dfs(1, next_t, sp_after, used_mask, en_sp_after, state, w);
    }

    for (m = 0; m < en_root_cnt; ++m) {
        const CardCellList_t *elist = tt_get_enemy_rot_list(use_real_pool, en_root[m].tmpl_idx, en_root[m].rot);
        uint8_t sp_after, en_sp_after;
        int32_t cont_m;

        if (root_move != NULL) {
            int32_t lost = 0, walls = 0, wiped = 0;
            tt_apply_simultaneous_moves(
                s_eg_boards[1], base_board,
                mylist, (int32_t)root_move->anchor_row, (int32_t)root_move->anchor_col, root_move->use_sp != 0u,
                elist, (int32_t)en_root[m].r0, (int32_t)en_root[m].c0, en_root[m].use_sp != 0u,
                &lost, &walls, &wiped
            );
            sp_after = tt_estimate_sp_after_move(
                s_eg_boards[1], sum, mylist,
                (int32_t)root_move->anchor_row, (int32_t)root_move->anchor_col,
                state->my_sp, state->hand[root_move->card_slot].sp_cost, root_move->use_sp != 0u
            );
        } else {
            memcpy(s_eg_boards[1], base_board, TT_BOARD_FLAT_SIZE);
            tt_apply_enemy_card_to_board(
                s_eg_boards[1], elist, (int32_t)en_root[m].r0, (int32_t)en_root[m].c0
            );
            sp_after = (state->my_sp < 30u) ? (uint8_t)(state->my_sp + 1u) : 30u;
        }

        en_sp_after = tt_estimate_enemy_sp_after_move(
            s_eg_boards[1], sum, elist,
            (int32_t)en_root[m].r0, (int32_t)en_root[m].c0,
            sum->resolved_enemy_sp, en_root[m].sp_cost, en_root[m].use_sp != 0u
        );
        cont_m = tt_endgame_dfs(1, next_t, sp_after, used_mask, en_sp_after, state, w);
        sum_w_sc += (int64_t)cont_m * (int64_t)en_root[m].weight;
        sum_w += en_root[m].weight;
        if (cont_m < worst_sc) {
            worst_sc = cont_m;
        }
    }

    return tt_aggregate_weighted_mw(sum_w_sc, sum_w, worst_sc, 80);
}

/* Probability-discounted simultaneous clash & denial scoring on Turn 1 over top beam. */
static void tt_eval_turn1_bilateral(
    const uint8_t *work_board,
    const BoardSummary_t *sum,
    const AI_StageWeights_t *stage1_w,
    bool use_real_pool,
    AI_Decision_t *beam,
    int32_t beam_count
) {
    EnemyThreat_t threats[TT_MAX_EN_THREATS];
    int32_t threat_cnt = 0;
    int32_t i, m;

    if (!sum->has_enemy_tile || beam_count <= 0) {
        return;
    }
    tt_generate_enemy_threats(
        work_board, sum, sum->resolved_enemy_sp, 1u, use_real_pool, threats, &threat_cnt
    );
    if (threat_cnt == 0) {
        return;
    }

    for (i = 0; i < beam_count; ++i) {
        AI_Decision_t *cand = &beam[i];
        const CardCellList_t *mylist = &s_rot_cells[cand->card_slot][cand->rotation];
        int64_t sum_w_sc = 0;
        int32_t sum_w = 0;
        int32_t worst_sc = 2147483647;
        int32_t clash_adv;

        for (m = 0; m < threat_cnt; ++m) {
            const CardCellList_t *elist = tt_get_enemy_rot_list(use_real_pool, threats[m].tmpl_idx, threats[m].rot);
            int32_t lost = 0, walls = 0, wiped = 0, blocked_en, sc_m;
            tt_apply_simultaneous_moves(
                s_sim_board, work_board,
                mylist, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col, cand->use_sp != 0u,
                elist, (int32_t)threats[m].r0, (int32_t)threats[m].c0, threats[m].use_sp != 0u,
                &lost, &walls, &wiped
            );
            blocked_en = tt_count_blocked_enemy_cells(
                work_board, s_sim_board, elist, (int32_t)threats[m].r0, (int32_t)threats[m].c0
            );
            sc_m = (blocked_en * stage1_w->w_area) / 5 -
                   (lost * stage1_w->w_area) / 3 -
                   (walls * stage1_w->w_area) / 6;
            sum_w_sc += (int64_t)sc_m * (int64_t)threats[m].weight;
            sum_w += threats[m].weight;
            if (sc_m < worst_sc) {
                worst_sc = sc_m;
            }
        }
        clash_adv = tt_aggregate_weighted_mw(sum_w_sc, sum_w, worst_sc, 80);
        cand->breakdown.adversarial_score = clash_adv;
        cand->total_score = cand->breakdown.ply1_score + clash_adv;
    }
}

/* Unified Stage 1 (diverse 1-Ply) -> Stage 1.5 (BFS+Mobility) -> Stage 1.75 (Adversarial) -> Stage 2 */
static int32_t tt_compute_ranked_moves(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *w,
    const AI_MatchContext_t *eff_ctx,
    uint32_t active_flags,
    AI_Decision_t *out_moves,
    int32_t max_moves,
    int32_t slot_legal_counts[TT_HAND_CARD_COUNT],
    int32_t slot_nm_counts[TT_HAND_CARD_COUNT],
    BoardSummary_t *out_sum
) {
    const AI_StageWeights_t *stage1_w;
    AI_StageWeights_t compact_stage_w;
    BoardSummary_t sum1;
    int32_t local_nm_counts[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t *nm_counts_ptr = (slot_nm_counts != NULL) ? slot_nm_counts : local_nm_counts;
    int32_t base_terr = 0;
    int32_t base_nnue = 0;
    int32_t eff_w_nnue = 0;
    bool run_nnue;
    bool use_real_pool = ((active_flags & TT_FEAT_REAL_ENEMY_THREATS) != 0u);
    bool use_bilateral_eg = ((active_flags & TT_FEAT_BILATERAL_ENDGAME) != 0u);
    bool is_passerby_wc = ((active_flags & TT_FEAT_PASSERBY_WORSTCASE) != 0u) &&
                          (eff_ctx != NULL && eff_ctx->enemy_belief.mode == (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY);
    int32_t beam_w;
    int32_t pool_count = 0;
    int32_t i;

    beam_w = w->beam_width;
    if (beam_w < 1) beam_w = 1;
    if (beam_w > TT_MAX_BEAM_WIDTH) beam_w = TT_MAX_BEAM_WIDTH;
    if (max_moves > beam_w) {
        beam_w = tt_min_i32(max_moves, TT_MAX_BEAM_WIDTH);
    }

    memcpy(s_work_board, state->board, sizeof(s_work_board));
    tt_build_card_rotations(state->hand, true);
    tt_summarize_board(s_work_board, state->board_center_row, state->board_center_col, &sum1);
    sum1.resolved_enemy_sp = tt_resolve_enemy_sp(state, &sum1);
    if (use_real_pool && eff_ctx != NULL) {
        bool enable_passerby_adapt = ((active_flags & TT_FEAT_PASSERBY_WORSTCASE) != 0u);
        tt_prepare_enemy_card_pool(
            eff_ctx, &sum1, sum1.resolved_enemy_sp, state->turn_left, enable_passerby_adapt
        );
    }
    stage1_w = tt_select_stage_weights(w, state->turn_left);
    if (tt_is_compact_board(sum1.playable_cells) &&
        state->turn_left <= 10u && state->turn_left >= 9u &&
        sum1.empty_cells <= 55u) {
        compact_stage_w = w->stages[1];
        compact_stage_w.p_sp_unit = w->stages[0].p_sp_unit;
        compact_stage_w.w_nnue = w->stages[0].w_nnue;
        compact_stage_w.pass_threshold = w->stages[0].pass_threshold;
        stage1_w = &compact_stage_w;
    }
    eff_w_nnue = tt_effective_nnue_weight(w, state->turn_left, sum1.playable_cells);
    run_nnue = (eff_w_nnue > 0 && state->turn_left >= 2u);

    /* Precompute exact wall-aware BFS distance maps ONCE per turn for Stage 1 frontier/contest scoring */
    if (sum1.has_enemy_tile) {
        base_terr = tt_populate_base_bfs(s_work_board, state->turn_left, &sum1);
    }
    if (out_sum != NULL) {
        *out_sum = sum1;
    }
    if (run_nnue) {
        int16_t base_feat[TT_NNUE_INPUT_DIM];
        if (!sum1.has_bfs_maps) {
            tt_bfs_empty_distances(s_work_board, false, s_base_dist_my);
            tt_bfs_empty_distances(s_work_board, true, s_base_dist_en);
        }
        tt_nnue_extract_features_internal(
            s_work_board, s_base_dist_my, s_base_dist_en, state, state->turn_left,
            state->my_sp, sum1.resolved_enemy_sp, 0u, base_feat
        );
        base_nnue = Tableturf_NNUE_EvaluateFeatures(base_feat, state->turn_left);
    }

    /* Stage 1: Diverse 1-Ply candidate collection (up to 36 candidates across slots, SP, wall & front pools) */
    tt_search_ply(
        s_work_board,
        state,
        &sum1,
        stage1_w,
        state->turn_left,
        state->my_sp,
        -1,
        true,
        s_diverse_pool,
        &pool_count,
        TT_MAX_DIVERSE_POOL,
        slot_legal_counts,
        nm_counts_ptr
    );

    if (pool_count == 0) {
        return 0;
    }

    /* Stage 1.5: Dual-Source BFS Territory Control + Hand Mobility Pre-Ranking
     * NOTE: Do NOT run NNUE on unilateral s_ply2_board here — NNUE is trained on simultaneous
     * post-move boards and runs uniformly over the diverse Stage 2 beam in Stage 1.75. */
    {
        bool run_terr15 = (sum1.has_enemy_tile && stage1_w->w_territory > 0);
        bool run_mob15 = (stage1_w->w_mobility > 0 && state->turn_left >= 2u);
        if (run_terr15 || run_mob15) {
            uint8_t eff_t1 = (state->turn_left > 0u) ? state->turn_left : 12u;
            uint8_t my_rem1 = (eff_t1 > 1u) ? (uint8_t)(eff_t1 - 1u) : 0u;
            bool count_owned1 = !sum1.has_contested_empty;
            for (i = 0; i < pool_count; ++i) {
                AI_Decision_t *cand = &s_diverse_pool[i];
                const CardCellList_t *list = &s_rot_cells[cand->card_slot][cand->rotation];
                uint8_t sp_after = state->my_sp;

                memcpy(s_ply2_board, s_work_board, sizeof(s_ply2_board));
                tt_apply_card_to_board(s_ply2_board, list, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col);

                if (run_terr15) {
                    int32_t cand_terr = tt_eval_territory_bfs(s_ply2_board, my_rem1, eff_t1, count_owned1);
                    int32_t terr_score = ((cand_terr - base_terr) * stage1_w->w_territory) / 8;
                    cand->breakdown.territory_score = terr_score;
                    cand->breakdown.ply1_score += terr_score;
                }
                if (run_mob15) {
                    int32_t mob_score;
                    sp_after = tt_estimate_sp_after_move(
                        s_ply2_board, &sum1, list, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col,
                        state->my_sp, state->hand[cand->card_slot].sp_cost, cand->use_sp != 0u
                    );
                    mob_score = tt_eval_candidate_mobility(
                        s_ply2_board, state, &sum1, cand, list,
                        sp_after, nm_counts_ptr, stage1_w
                    );
                    cand->breakdown.mobility_score = mob_score;
                    cand->breakdown.ply1_score += mob_score;
                }
                cand->total_score = cand->breakdown.ply1_score;
            }
            tt_sort_desc(s_diverse_pool, pool_count);
        }
    }

    if (state->turn_left == 1u && use_bilateral_eg && sum1.has_enemy_tile) {
        int32_t eval_n = tt_min_i32(pool_count, 16);
        tt_promote_diverse_beam(s_diverse_pool, pool_count, eval_n, false);
        tt_eval_turn1_bilateral(
            s_work_board, &sum1, stage1_w, use_real_pool, s_diverse_pool, eval_n
        );
        tt_sort_desc(s_diverse_pool, eval_n);
        pool_count = eval_n;
    }

    /* Stage 2: Exact Endgame DFS (Turns 3..2) OR 2-Ply Beam Search (Turns 12..4)
     * Stage 1.75 Adversarial + NNUE matrix runs uniformly over ALL promoted beam candidates. */
    if ((state->turn_left == 2u || state->turn_left == 3u) && w->ply2_discount_pct > 0) {
        const AI_StageWeights_t *s2 = tt_select_stage_weights(w, 1u);
        int32_t target_beam = (state->turn_left == 2u) ? 16 : tt_max_i32(10, tt_min_i32(max_moves, 16));
        int32_t eval_n = tt_min_i32(pool_count, target_beam);
        EnemyThreat_t en_root[2];
        int32_t en_root_cnt = 0;

        tt_promote_diverse_beam(s_diverse_pool, pool_count, eval_n, run_nnue);
        tt_eval_adversarial_candidates(
            s_work_board, state, &sum1, stage1_w, eff_w_nnue, base_nnue,
            use_real_pool, is_passerby_wc, s_diverse_pool, eval_n
        );
        if (use_bilateral_eg && sum1.has_enemy_tile) {
            tt_generate_endgame_enemy_responses(
                s_work_board, &sum1, sum1.resolved_enemy_sp, state->turn_left,
                use_real_pool, en_root, &en_root_cnt
            );
        }

        for (i = 0; i < eval_n; ++i) {
            AI_Decision_t *cand = &s_diverse_pool[i];
            const CardCellList_t *list = &s_rot_cells[cand->card_slot][cand->rotation];
            uint8_t sp_after;
            int32_t root_step;
            int32_t cont;
            int32_t bonus;

            root_step = tt_endgame_step_score(
                s_work_board,
                &sum1,
                list,
                (int32_t)cand->anchor_row,
                (int32_t)cand->anchor_col,
                cand->use_sp != 0u,
                state->hand[cand->card_slot].sp_cost,
                state->turn_left,
                sum1.resolved_enemy_sp,
                stage1_w,
                s2,
                NULL,
                NULL
            );

            memcpy(s_eg_boards[1], s_work_board, TT_BOARD_FLAT_SIZE);
            tt_apply_card_to_board(
                s_eg_boards[1], list, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col
            );
            sp_after = tt_estimate_sp_after_move(
                s_eg_boards[1],
                &sum1,
                list,
                (int32_t)cand->anchor_row,
                (int32_t)cand->anchor_col,
                state->my_sp,
                state->hand[cand->card_slot].sp_cost,
                cand->use_sp != 0u
            );

            cont = tt_endgame_dfs(
                1,
                (uint8_t)(state->turn_left - 1u),
                sp_after,
                (uint32_t)(1u << cand->card_slot),
                sum1.resolved_enemy_sp,
                state,
                w
            );
            if (use_bilateral_eg && sum1.has_enemy_tile) {
                int32_t cont_bi = tt_eval_root_bilateral_cont(
                    s_work_board, state, &sum1, w, cand, 0u,
                    en_root, en_root_cnt, use_real_pool
                );
                cont = (cont * 75 + cont_bi * 25) / 100;
            }

            bonus = (state->turn_left == 3u)
                        ? (cand->breakdown.territory_score / 2 +
                           cand->breakdown.mobility_score / 2 -
                           cand->breakdown.dead_hole_penalty / 2)
                        : (cand->breakdown.territory_score / 4 -
                           cand->breakdown.dead_hole_penalty / 3);
            cand->breakdown.ply2_score = cont;
            cand->total_score = root_step + bonus + cand->breakdown.adversarial_score +
                                cand->breakdown.nnue_score + (cont * 95) / 100;
        }

        tt_sort_desc(s_diverse_pool, eval_n);
        pool_count = eval_n;
    } else if (state->turn_left != 1u && w->ply2_discount_pct > 0) {
        uint8_t next_turn = (state->turn_left > 1u) ? (uint8_t)(state->turn_left - 1u) : 1u;
        const AI_StageWeights_t *stage2_w = tt_select_stage_weights(w, next_turn);
        int32_t eff_discount = tt_effective_ply2_discount(w, state->turn_left);
        int32_t ply2_k = (state->turn_left <= 3u) ? 6 : 2;
        int32_t eff_beam = run_nnue ? tt_max_i32(beam_w, 12) : beam_w;
        int32_t target_beam = (state->turn_left == 2u)
                                  ? 16
                                  : ((state->turn_left == 3u) ? tt_max_i32(eff_beam, 12) : eff_beam);
        int32_t eval_n = tt_min_i32(pool_count, target_beam);

        tt_promote_diverse_beam(s_diverse_pool, pool_count, eval_n, run_nnue);
        tt_eval_adversarial_candidates(
            s_work_board, state, &sum1, stage1_w, eff_w_nnue, base_nnue,
            use_real_pool, is_passerby_wc, s_diverse_pool, eval_n
        );

        for (i = 0; i < eval_n; ++i) {
            AI_Decision_t *cand = &s_diverse_pool[i];
            const CardCellList_t *list = &s_rot_cells[cand->card_slot][cand->rotation];
            BoardSummary_t sum2;
            uint8_t sp_after = state->my_sp;
            AI_Decision_t best_ply2_arr[6];
            int32_t ply2_found = 0;
            int32_t pass_ply2_base;
            int32_t best_ply2_score;

            memcpy(s_ply2_board, s_work_board, sizeof(s_ply2_board));
            tt_apply_card_to_board(s_ply2_board, list, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col);

            /* Estimate SP after Ply-1 move (existing + newly placed special tiles) */
            sp_after = tt_estimate_sp_after_move(
                s_ply2_board, &sum1, list, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col,
                state->my_sp, state->hand[cand->card_slot].sp_cost, cand->use_sp != 0u
            );

            tt_summarize_board(s_ply2_board, state->board_center_row, state->board_center_col, &sum2);

            pass_ply2_base = tt_compute_pass_score(stage2_w, state->hand, sp_after, next_turn, cand->card_slot);
            best_ply2_score = pass_ply2_base;

            tt_search_ply(
                s_ply2_board,
                state,
                &sum2,
                stage2_w,
                next_turn,
                sp_after,
                (int32_t)cand->card_slot,
                false,
                best_ply2_arr,
                &ply2_found,
                ply2_k,
                NULL,
                NULL
            );

            if (ply2_found > 0) {
                int32_t p2_idx;
                int32_t base_terr2 = 0;
                bool do_bfs2 = (sum2.has_enemy_tile && stage2_w->w_territory > 0);
                bool count_owned2 = !sum1.has_contested_empty;
                uint8_t my_rem2 = (next_turn > 1u) ? (uint8_t)(next_turn - 1u) : 0u;
                if (do_bfs2) {
                    base_terr2 = tt_eval_territory_bfs(s_ply2_board, next_turn, next_turn, count_owned2);
                }
                for (p2_idx = 0; p2_idx < ply2_found; ++p2_idx) {
                    int32_t sc2 = best_ply2_arr[p2_idx].total_score;
                    if (do_bfs2) {
                        const CardCellList_t *list2 =
                            &s_rot_cells[best_ply2_arr[p2_idx].card_slot][best_ply2_arr[p2_idx].rotation];
                        int32_t terr2;
                        memcpy(s_ply2_after, s_ply2_board, sizeof(s_ply2_after));
                        tt_apply_card_to_board(
                            s_ply2_after,
                            list2,
                            (int32_t)best_ply2_arr[p2_idx].anchor_row,
                            (int32_t)best_ply2_arr[p2_idx].anchor_col
                        );
                        terr2 = tt_eval_territory_bfs(s_ply2_after, my_rem2, next_turn, count_owned2);
                        sc2 += ((terr2 - base_terr2) * stage2_w->w_territory) / 8;
                    }
                    if (sc2 > best_ply2_score) {
                        best_ply2_score = sc2;
                    }
                }
            }

            cand->breakdown.ply2_score = best_ply2_score;
            cand->total_score = cand->breakdown.ply1_score +
                                cand->breakdown.adversarial_score +
                                cand->breakdown.nnue_score +
                                (best_ply2_score * eff_discount) / 100;
        }

        tt_sort_desc(s_diverse_pool, eval_n);
        pool_count = eval_n;
    }

    {
        int32_t out_n = tt_min_i32(pool_count, max_moves);
        for (i = 0; i < out_n; ++i) {
            out_moves[i] = s_diverse_pool[i];
        }
        return out_n;
    }
}

/* -------------------------------------------------------------------------- */
/* Mulligan Evaluation                                                        */
/* -------------------------------------------------------------------------- */

static AI_Decision_t tt_evaluate_mulligan(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *w
) {
    AI_Decision_t dec;
    uint16_t playable = 0u;
    int32_t total_cells = 0;
    int32_t big_cards = 0;
    int32_t giant_12 = 0;
    int32_t compact_8 = 0;
    int32_t valid_cnt = 0;
    int32_t max_card = 0;
    int32_t second_card = 0;
    bool strong_top2;
    int32_t r, c, s;

    memset(&dec, 0, sizeof(dec));
    dec.anchor_row = TT_PREVIEW_NONE;
    dec.anchor_col = TT_PREVIEW_NONE;

    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            if (state->board[r][c] != (uint8_t)CELL_WALL) {
                playable++;
            }
        }
    }

    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        int32_t cnt;
        if (!state->hand[s].valid) {
            continue;
        }
        valid_cnt++;
        cnt = (int32_t)state->hand[s].cell_count;
        total_cells += cnt;
        if (cnt >= 10) {
            big_cards++;
        }
        if (cnt >= 12) {
            giant_12++;
        }
        if (cnt <= 8) {
            compact_8++;
        }
        if (cnt >= max_card) {
            second_card = max_card;
            max_card = cnt;
        } else if (cnt > second_card) {
            second_card = cnt;
        }
    }

    if (valid_cnt == 0) {
        dec.action_type = (uint8_t)AI_ACTION_MULLIGAN_KEEP;
        return dec;
    }

    /* Compact-board (e.g. SmallSquare 10x10) Mulligan: value balanced playable openers, reject 4-giant bricks */
    if (tt_is_compact_board(playable) && w->mulligan_min_total_cells <= 45) {
        bool keep_compact = (total_cells >= 26 && total_cells <= 44 &&
                             max_card >= 8 && giant_12 <= 2 &&
                             big_cards <= 3 && compact_8 >= 1);
        dec.action_type = keep_compact
                              ? (uint8_t)AI_ACTION_MULLIGAN_KEEP
                              : (uint8_t)AI_ACTION_MULLIGAN_REDRAW;
        dec.total_score = total_cells;
        return dec;
    }

    /* Double-giant opener guard: keep two >=12-cell openers only when total >= 36 (blocks [12,3,12,3]=30 traps) */
    strong_top2 = (max_card >= 12 && second_card >= 12 && total_cells >= 36);
    if ((!strong_top2 && total_cells < w->mulligan_min_total_cells) ||
        total_cells > w->mulligan_max_total_cells ||
        big_cards < w->mulligan_min_big_cards ||
        big_cards > w->mulligan_max_big_cards) {
        dec.action_type = (uint8_t)AI_ACTION_MULLIGAN_REDRAW;
    } else {
        dec.action_type = (uint8_t)AI_ACTION_MULLIGAN_KEEP;
    }
    dec.total_score = total_cells;
    return dec;
}

/* -------------------------------------------------------------------------- */
/* Public API                                                                 */
/* -------------------------------------------------------------------------- */

TT_API bool Tableturf_AI_IsPlacementLegal(
    const TableturfStatePacket_t *state,
    uint8_t card_slot,
    uint8_t rotation,
    uint8_t use_sp,
    int8_t anchor_row,
    int8_t anchor_col
) {
    if (state == NULL || card_slot >= TT_HAND_CARD_COUNT || rotation >= 4u) {
        return false;
    }
    if (!state->hand[card_slot].valid) {
        return false;
    }
    if (use_sp && (state->hand[card_slot].sp_cost == 0u ||
                   state->my_sp < state->hand[card_slot].sp_cost)) {
        return false;
    }
    tt_build_card_rotations(state->hand, false);
    return tt_is_valid_placement_fast(
        &state->board[0][0],
        &s_rot_cells[card_slot][rotation],
        (int32_t)anchor_row,
        (int32_t)anchor_col,
        use_sp != 0u
    );
}

static void tt_eval_v33_root_pass(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *w,
    const BoardSummary_t *sum1,
    const AI_Decision_t *top1,
    int32_t n_found,
    const int32_t slot_legal_counts[TT_HAND_CARD_COUNT],
    const int32_t slot_nm_counts[TT_HAND_CARD_COUNT],
    bool use_real_pool,
    bool use_bilateral_eg,
    bool is_passerby_wc,
    AI_Decision_t *out_pass,
    bool *out_prefers_pass,
    bool *out_has_pass
) {
    const AI_StageWeights_t *stage1_w = tt_select_stage_weights(w, state->turn_left);
    int32_t pass_score = tt_compute_pass_score(stage1_w, state->hand, state->my_sp, state->turn_left, -1);
    bool allow_eg_root = (state->turn_left == 2u || state->turn_left == 3u) &&
                         w->ply2_discount_pct > 0 &&
                         stage1_w->pass_threshold < 10000 &&
                         (sum1->has_my_sp || state->turn_left == 3u);
    bool any_nm_bricked = false;
    int32_t s_i;

    memset(out_pass, 0, sizeof(*out_pass));
    out_pass->action_type = (uint8_t)AI_ACTION_PASS;
    out_pass->anchor_row = TT_PREVIEW_NONE;
    out_pass->anchor_col = TT_PREVIEW_NONE;
    *out_prefers_pass = false;
    *out_has_pass = false;

    for (s_i = 0; s_i < TT_HAND_CARD_COUNT; ++s_i) {
        if (state->hand[s_i].valid && slot_nm_counts[s_i] == 0) {
            any_nm_bricked = true;
            break;
        }
    }

    /* Passive Pass (0 legal moves) OR Active Pass (let Turns 3..2 decide via Endgame DFS first) */
    if (n_found == 0 || (top1->breakdown.ply1_score < pass_score && !allow_eg_root)) {
        out_pass->card_slot = tt_pick_pass_discard_slot(
            s_work_board, sum1, state, slot_legal_counts, slot_nm_counts
        );
        out_pass->total_score = pass_score;
        *out_prefers_pass = true;
        *out_has_pass = true;
        return;
    }

    /* L2 Endgame DFS Root Strategic Pass Evaluation (Turns 3..2) */
    if ((state->turn_left == 2u || state->turn_left == 3u) &&
        w->ply2_discount_pct > 0 && (sum1->has_my_sp || state->turn_left == 3u)) {
        uint8_t sp_next = (state->my_sp < 30u) ? (uint8_t)(state->my_sp + 1u) : 30u;
        int32_t try_slots[3];
        int32_t try_cnt = 0;
        int32_t eg_disc = tt_pick_endgame_pass_discard(
            s_work_board, sum1, state, 0u, state->turn_left, sp_next, slot_nm_counts
        );
        int32_t s;
        int32_t t_idx;
        int32_t best_pass_total = top1->total_score + 150;
        int32_t best_pass_disc = -1;
        int32_t best_pass_p2 = 0;
        int32_t best_pass_nn = 0;
        int32_t base_nn = 0;
        int32_t pass_w_nnue = tt_effective_nnue_weight(w, state->turn_left, sum1->playable_cells);
        bool fragile_sp_guard = false;
        EnemyThreat_t pass_threats[TT_MAX_EN_THREATS];
        int32_t pass_threat_cnt = 0;
        EnemyThreat_t en_root_pass[2];
        int32_t en_root_pass_cnt = 0;

        if (sum1->empty_cells <= 24u &&
            sum1->total_sp_tiles >= 10u &&
            top1->use_sp != 0u &&
            slot_legal_counts[top1->card_slot] <= 3) {
            bool unlocks_better_sp = false;
            for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
                if (state->hand[s].valid &&
                    state->hand[s].sp_cost == sp_next &&
                    state->hand[s].cell_count > state->hand[top1->card_slot].cell_count &&
                    tt_card_can_sp_geo(s_work_board, sum1, &state->hand[s], s)) {
                    unlocks_better_sp = true;
                    break;
                }
            }
            if (!unlocks_better_sp) {
                fragile_sp_guard = true;
            }
        }

        if (use_bilateral_eg && sum1->has_enemy_tile) {
            tt_generate_endgame_enemy_responses(
                s_work_board, sum1, sum1->resolved_enemy_sp, state->turn_left,
                use_real_pool, en_root_pass, &en_root_pass_cnt
            );
        }

        if (pass_w_nnue > 0) {
            int16_t base_feat[TT_NNUE_INPUT_DIM];
            if (!sum1->has_bfs_maps) {
                tt_bfs_empty_distances(s_work_board, false, s_base_dist_my);
                tt_bfs_empty_distances(s_work_board, true, s_base_dist_en);
            }
            tt_nnue_extract_features_internal(
                s_work_board, s_base_dist_my, s_base_dist_en, state, state->turn_left,
                state->my_sp, sum1->resolved_enemy_sp, 0u, base_feat
            );
            base_nn = Tableturf_NNUE_EvaluateFeatures(base_feat, state->turn_left);
            if (sum1->has_enemy_tile) {
                tt_generate_enemy_threats(
                    s_work_board, sum1, sum1->resolved_enemy_sp, state->turn_left,
                    use_real_pool, pass_threats, &pass_threat_cnt
                );
            }
        }

        if (eg_disc >= 0) {
            try_slots[try_cnt++] = eg_disc;
        }

        if (sum1->has_my_sp) {
            int32_t unlock_exact = -1;
            int32_t unlock_any = -1;
            bool forced_ply2_pass = (top1->breakdown.ply2_score <= 0);
            int32_t reach_eg = (int32_t)sp_next +
                               ((state->turn_left > 2u) ? ((int32_t)state->turn_left - 2) : 0) +
                               tt_min_i32((int32_t)sum1->unact_sp_count, 1);
            uint8_t max_sp_eg = (uint8_t)tt_min_i32(30, reach_eg);

            for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
                if (!state->hand[s].valid || state->hand[s].sp_cost == 0u) {
                    continue;
                }
                if (!tt_card_can_sp_geo(s_work_board, sum1, &state->hand[s], s)) {
                    continue;
                }
                if (state->hand[s].sp_cost == sp_next && state->hand[s].cell_count >= 7u) {
                    if (unlock_exact < 0 || state->hand[s].cell_count > state->hand[unlock_exact].cell_count) {
                        unlock_exact = s;
                    }
                }
                if ((state->turn_left == 2u || forced_ply2_pass) &&
                    state->hand[s].sp_cost <= sp_next &&
                    (forced_ply2_pass || state->hand[s].cell_count >= 7u)) {
                    if (unlock_any < 0 || state->hand[s].cell_count > state->hand[unlock_any].cell_count) {
                        unlock_any = s;
                    }
                }
            }
            for (t_idx = 0; t_idx < 2; ++t_idx) {
                int32_t keep_slot = (t_idx == 0) ? unlock_exact : unlock_any;
                int32_t alt_disc = -1;
                int32_t best_val = -2147483647;
                if (keep_slot < 0) {
                    continue;
                }
                for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
                    int32_t val;
                    if (s == keep_slot || !state->hand[s].valid) {
                        continue;
                    }
                    val = tt_score_pass_discard_card(
                        s_work_board, sum1, &state->hand[s], s, sp_next, max_sp_eg,
                        true, (slot_nm_counts[s] > 0), slot_legal_counts[s], true
                    );
                    if (val > best_val) {
                        best_val = val;
                        alt_disc = s;
                    }
                }
                if (alt_disc >= 0) {
                    bool dup = false;
                    int32_t k;
                    for (k = 0; k < try_cnt; ++k) {
                        if (try_slots[k] == alt_disc) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup && try_cnt < 3) {
                        try_slots[try_cnt++] = alt_disc;
                    }
                }
            }
        }

        for (t_idx = 0; t_idx < try_cnt; ++t_idx) {
            int32_t disc_slot = try_slots[t_idx];
            int32_t cont_pass;
            int32_t pass_eg_total;
            int32_t nnue_pass = 0;
            memcpy(s_eg_boards[1], s_work_board, TT_BOARD_FLAT_SIZE);
            cont_pass = tt_endgame_dfs(
                1,
                (uint8_t)(state->turn_left - 1u),
                sp_next,
                (uint32_t)(1u << disc_slot),
                sum1->resolved_enemy_sp,
                state,
                w
            );
            if (use_bilateral_eg && sum1->has_enemy_tile) {
                int32_t cont_pass_bi = tt_eval_root_bilateral_cont(
                    s_work_board, state, sum1, w, NULL, (uint8_t)disc_slot,
                    en_root_pass, en_root_pass_cnt, use_real_pool
                );
                cont_pass = (cont_pass * 75 + cont_pass_bi * 25) / 100;
            }
            if (pass_w_nnue > 0) {
                int16_t nn_feat[TT_NNUE_INPUT_DIM];
                uint8_t next_t = (uint8_t)(state->turn_left - 1u);
                if (pass_threat_cnt > 0) {
                    int64_t nn_w_sum = 0;
                    int32_t nn_w_tot = 0;
                    int32_t nn_worst = 2147483647;
                    int32_t m;
                    for (m = 0; m < pass_threat_cnt; ++m) {
                        const CardCellList_t *elist = tt_get_enemy_rot_list(
                            use_real_pool, pass_threats[m].tmpl_idx, pass_threats[m].rot
                        );
                        uint8_t en_sp_after;
                        int32_t nn_sim;
                        memcpy(s_sim_board, s_work_board, TT_BOARD_FLAT_SIZE);
                        tt_apply_enemy_card_to_board(
                            s_sim_board, elist, (int32_t)pass_threats[m].r0, (int32_t)pass_threats[m].c0
                        );
                        en_sp_after = tt_estimate_enemy_sp_after_move(
                            s_sim_board, sum1, elist,
                            (int32_t)pass_threats[m].r0, (int32_t)pass_threats[m].c0,
                            sum1->resolved_enemy_sp, pass_threats[m].sp_cost, pass_threats[m].use_sp != 0u
                        );
                        tt_bfs_empty_distances(s_sim_board, false, s_dist_my);
                        tt_bfs_empty_distances(s_sim_board, true, s_dist_en);
                        tt_nnue_extract_features_internal(
                            s_sim_board, s_dist_my, s_dist_en, state, next_t,
                            sp_next, en_sp_after, (uint32_t)(1u << disc_slot), nn_feat
                        );
                        nn_sim = Tableturf_NNUE_EvaluateFeatures(nn_feat, next_t);
                        nn_w_sum += (int64_t)nn_sim * (int64_t)pass_threats[m].weight;
                        nn_w_tot += pass_threats[m].weight;
                        if (nn_sim < nn_worst) {
                            nn_worst = nn_sim;
                        }
                    }
                    if (nn_w_tot > 0) {
                        int32_t nn_mean_pct = tt_adversarial_mean_pct(is_passerby_wc);
                        int32_t nn_adv = tt_aggregate_weighted_mw(
                            nn_w_sum, nn_w_tot, nn_worst, nn_mean_pct
                        );
                        nnue_pass = ((nn_adv - base_nn) * pass_w_nnue) / 100;
                    }
                } else {
                    uint8_t en_sp_pass = (sum1->has_enemy_tile && sum1->resolved_enemy_sp < 30u)
                                             ? (uint8_t)(sum1->resolved_enemy_sp + 1u)
                                             : sum1->resolved_enemy_sp;
                    tt_nnue_extract_features_internal(
                        s_work_board, s_base_dist_my, s_base_dist_en, state, next_t,
                        sp_next, en_sp_pass, (uint32_t)(1u << disc_slot), nn_feat
                    );
                    nnue_pass = ((Tableturf_NNUE_EvaluateFeatures(nn_feat, next_t) - base_nn) * pass_w_nnue) / 100;
                }
            }
            pass_eg_total = 120 + nnue_pass + (cont_pass * (fragile_sp_guard ? 86 : 95)) / 100;
            if (pass_eg_total > best_pass_total) {
                best_pass_total = pass_eg_total;
                best_pass_disc = disc_slot;
                best_pass_p2 = cont_pass;
                best_pass_nn = nnue_pass;
            }
        }

        if (best_pass_disc >= 0) {
            out_pass->card_slot = (uint8_t)best_pass_disc;
            out_pass->total_score = best_pass_total;
            out_pass->breakdown.ply1_score = 120;
            out_pass->breakdown.ply2_score = best_pass_p2;
            out_pass->breakdown.nnue_score = best_pass_nn;
            *out_prefers_pass = true;
            *out_has_pass = true;
            return;
        }
        if (eg_disc >= 0 && state->my_sp < 30u) {
            out_pass->card_slot = (uint8_t)eg_disc;
            out_pass->total_score = top1->total_score - 150;
            *out_has_pass = true;
            return;
        }
    }

    /* Turn-4 Bricked SP Drain Guard */
    if (state->turn_left == 4u &&
        w->ply2_discount_pct > 0 &&
        stage1_w->pass_threshold < 10000 &&
        top1->use_sp != 0u) {
        bool all_nm_bricked = true;
        int32_t s;
        for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
            if (state->hand[s].valid && slot_nm_counts[s] > 0) {
                all_nm_bricked = false;
                break;
            }
        }
        if (all_nm_bricked) {
            const AI_StageWeights_t *s2_t4 = tt_select_stage_weights(w, 1u);
            const CardCellList_t *tlist = &s_rot_cells[top1->card_slot][top1->rotation];
            uint8_t sp_after_t1;
            memcpy(s_eg_boards[1], s_work_board, TT_BOARD_FLAT_SIZE);
            tt_apply_card_to_board(
                s_eg_boards[1], tlist, (int32_t)top1->anchor_row, (int32_t)top1->anchor_col
            );
            sp_after_t1 = tt_estimate_sp_after_move(
                s_eg_boards[1], sum1, tlist, (int32_t)top1->anchor_row, (int32_t)top1->anchor_col,
                state->my_sp, state->hand[top1->card_slot].sp_cost, true
            );
            if (sp_after_t1 < 2u) {
                uint8_t sp_next4 = (state->my_sp < 30u) ? (uint8_t)(state->my_sp + 1u) : 30u;
                int32_t disc4 = tt_pick_endgame_pass_discard(
                    s_work_board, sum1, state, 0u, 4u, sp_next4, slot_nm_counts
                );
                if (disc4 >= 0) {
                    int32_t root_step4 = tt_endgame_step_score(
                        s_work_board, sum1, tlist,
                        (int32_t)top1->anchor_row, (int32_t)top1->anchor_col,
                        true, state->hand[top1->card_slot].sp_cost,
                        4u, sum1->resolved_enemy_sp, stage1_w, s2_t4, NULL, NULL
                    );
                    int32_t cont_root4 = tt_endgame_dfs(
                        1, 3u, sp_after_t1, (uint32_t)(1u << top1->card_slot),
                        sum1->resolved_enemy_sp, state, w
                    );
                    int32_t root_eg4;
                    int32_t cont_pass4;
                    int32_t pass_eg4;
                    EnemyThreat_t en_root4_guard[2];
                    int32_t en_root4_guard_cnt = 0;
                    if (use_bilateral_eg && sum1->has_enemy_tile) {
                        int32_t cont_root4_bi;
                        tt_generate_endgame_enemy_responses(
                            s_work_board, sum1, sum1->resolved_enemy_sp, 4u,
                            use_real_pool, en_root4_guard, &en_root4_guard_cnt
                        );
                        cont_root4_bi = tt_eval_root_bilateral_cont(
                            s_work_board, state, sum1, w, top1, 0u,
                            en_root4_guard, en_root4_guard_cnt, use_real_pool
                        );
                        cont_root4 = (cont_root4 * 75 + cont_root4_bi * 25) / 100;
                    }
                    root_eg4 = root_step4 + (cont_root4 * 95) / 100;
                    memcpy(s_eg_boards[1], s_work_board, TT_BOARD_FLAT_SIZE);
                    cont_pass4 = tt_endgame_dfs(
                        1, 3u, sp_next4, (uint32_t)(1u << disc4),
                        sum1->resolved_enemy_sp, state, w
                    );
                    if (use_bilateral_eg && sum1->has_enemy_tile) {
                        int32_t cont_pass4_bi = tt_eval_root_bilateral_cont(
                            s_work_board, state, sum1, w, NULL, (uint8_t)disc4,
                            en_root4_guard, en_root4_guard_cnt, use_real_pool
                        );
                        cont_pass4 = (cont_pass4 * 75 + cont_pass4_bi * 25) / 100;
                    }
                    pass_eg4 = 120 + (cont_pass4 * 95) / 100;
                    if (pass_eg4 > root_eg4 + 200) {
                        out_pass->card_slot = (uint8_t)disc4;
                        out_pass->total_score = pass_eg4;
                        out_pass->breakdown.ply1_score = 120;
                        out_pass->breakdown.ply2_score = cont_pass4;
                        *out_prefers_pass = true;
                        *out_has_pass = true;
                        return;
                    }
                    if (state->my_sp < 30u) {
                        out_pass->card_slot = (uint8_t)disc4;
                        out_pass->total_score = top1->total_score - 150;
                        *out_has_pass = true;
                        return;
                    }
                }
            }
        }
    }

    if (state->turn_left >= 2u && state->my_sp < 30u && (state->turn_left <= 6u || any_nm_bricked)) {
        out_pass->card_slot = tt_pick_pass_discard_slot(
            s_work_board, sum1, state, slot_legal_counts, slot_nm_counts
        );
        out_pass->total_score = top1->total_score - 150;
        *out_has_pass = true;
    }
}

static void tt_sort_rollout_items_desc(
    AI_Decision_t *cands,
    TT_RolloutStats_t *stats,
    int32_t *priors,
    int32_t count
) {
    int32_t i, j;
    for (i = 1; i < count; ++i) {
        AI_Decision_t key_c = cands[i];
        TT_RolloutStats_t key_s = stats[i];
        int32_t key_p = priors[i];
        j = i - 1;
        while (j >= 0 && cands[j].total_score < key_c.total_score) {
            cands[j + 1] = cands[j];
            stats[j + 1] = stats[j];
            priors[j + 1] = priors[j];
            j--;
        }
        cands[j + 1] = key_c;
        stats[j + 1] = key_s;
        priors[j + 1] = key_p;
    }
}

static bool tt_should_skip_rollout(
    const TableturfStatePacket_t *state,
    const AI_MatchContext_t *local_ctx
) {
    uint8_t resolved_mode;
    if (state == NULL || local_ctx == NULL || local_ctx->budget.rollout_budget == 0u) {
        return true;
    }
    if (state->game_phase == (uint8_t)PHASE_MULLIGAN) {
        return true;
    }
    resolved_mode = Tableturf_AI_ResolveRolloutMode(local_ctx->budget.reserved_mode);
    if (resolved_mode == (uint8_t)TT_ROLLOUT_MODE_MID_LATE_ONLY &&
        state->turn_left >= 9u) {
        return true;
    }
    return false;
}

TT_API int32_t Tableturf_AI_PrepareRolloutCandidates(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights,
    const AI_MatchContext_t *match_ctx,
    AI_Decision_t *out_cands,
    int32_t max_cands
) {
    const AI_WeightsConfig_t *w = (weights != NULL) ? weights : &g_default_ai_weights;
    AI_MatchContext_t local_ctx;
    uint32_t active_flags;
    bool use_real_pool, use_bilateral_eg, is_passerby_wc;
    int32_t slot_legal_counts[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t slot_nm_counts[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    BoardSummary_t sum1;
    AI_Decision_t pass_cand;
    bool v33_prefers_pass = false;
    bool has_pass_cand = false;
    int32_t limit, n_found, i;

    if (state == NULL || out_cands == NULL || max_cands <= 0) {
        return 0;
    }
    limit = tt_min_i32(max_cands, TT_ROLLOUT_MAX_CANDS);

    if (state->game_phase == (uint8_t)PHASE_MULLIGAN) {
        out_cands[0] = tt_evaluate_mulligan(state, w);
        return 1;
    }

    active_flags = tt_resolve_match_context(match_ctx, &local_ctx);
    use_real_pool = ((active_flags & TT_FEAT_REAL_ENEMY_THREATS) != 0u);
    use_bilateral_eg = ((active_flags & TT_FEAT_BILATERAL_ENDGAME) != 0u);
    is_passerby_wc = ((active_flags & TT_FEAT_PASSERBY_WORSTCASE) != 0u) &&
                     (local_ctx.enemy_belief.mode == (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY);

    n_found = tt_compute_ranked_moves(
        state, w, &local_ctx, active_flags, out_cands, limit,
        slot_legal_counts, slot_nm_counts, &sum1
    );
    tt_eval_v33_root_pass(
        state, w, &sum1, (n_found > 0) ? &out_cands[0] : NULL, n_found,
        slot_legal_counts, slot_nm_counts, use_real_pool, use_bilateral_eg,
        is_passerby_wc, &pass_cand, &v33_prefers_pass, &has_pass_cand
    );

    if (n_found == 0) {
        out_cands[0] = pass_cand;
        return 1;
    }
    if (v33_prefers_pass) {
        int32_t keep_n = tt_min_i32(n_found, limit - 1);
        for (i = keep_n; i > 0; --i) {
            out_cands[i] = out_cands[i - 1];
        }
        out_cands[0] = pass_cand;
        return 1 + keep_n;
    }
    if (has_pass_cand && limit >= 2) {
        if (n_found < limit) {
            out_cands[n_found++] = pass_cand;
        } else {
            out_cands[limit - 1] = pass_cand;
        }
    }
    return n_found;
}

static int32_t tt_run_rollout_ranked(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *w,
    const AI_MatchContext_t *local_ctx,
    AI_Decision_t *out_moves,
    int32_t max_moves
) {
    AI_Decision_t cands[TT_ROLLOUT_MAX_CANDS];
    TT_RolloutStats_t stats[TT_ROLLOUT_MAX_CANDS];
    TT_RolloutStats_t stats2[TT_ROLLOUT_MAX_CANDS];
    int32_t priors[TT_ROLLOUT_MAX_CANDS];
    int32_t top_k = (local_ctx->budget.top_k > 0u)
                        ? tt_min_i32((int32_t)local_ctx->budget.top_k, TT_ROLLOUT_MAX_CANDS)
                        : 12;
    int32_t cand_count;
    uint32_t s1_per = 0u, s2_per = 0u;
    int32_t keep_k = 0;
    uint32_t seed;
    int32_t best_prior = -2147483647;
    int32_t i, out_n;

    cand_count = Tableturf_AI_PrepareRolloutCandidates(state, w, local_ctx, cands, top_k);
    if (cand_count <= 0) {
        return 0;
    }

    Tableturf_AI_PlanRolloutHalving(
        local_ctx->budget.rollout_budget,
        cand_count,
        local_ctx->budget.halving_keep_k,
        &s1_per,
        &keep_k,
        &s2_per
    );

    if (cand_count > 1 && s1_per > 0u) {
        seed = Tableturf_AI_DeriveRolloutSeed(state, local_ctx);
        for (i = 0; i < cand_count; ++i) {
            priors[i] = cands[i].total_score;
            if (priors[i] > best_prior) {
                best_prior = priors[i];
            }
        }

        Tableturf_AI_RunRolloutBatch(
            state, w, local_ctx, cands, cand_count, &s_rollout_scratch, seed, s1_per, stats
        );
        for (i = 0; i < cand_count; ++i) {
            cands[i].total_score = Tableturf_AI_ScoreRolloutStats(
                &stats[i], priors[i], best_prior, local_ctx->enemy_belief.mode
            );
        }
        tt_sort_rollout_items_desc(cands, stats, priors, cand_count);

        if (s2_per > 0u && keep_k > 1 && keep_k < cand_count) {
            Tableturf_AI_RunRolloutBatch(
                state, w, local_ctx, cands, keep_k, &s_rollout_scratch,
                seed + s1_per, s2_per, stats2
            );
            for (i = 0; i < keep_k; ++i) {
                Tableturf_AI_MergeRolloutStats(&stats[i], &stats2[i]);
                cands[i].total_score = Tableturf_AI_ScoreRolloutStats(
                    &stats[i], priors[i], best_prior, local_ctx->enemy_belief.mode
                );
            }
            tt_sort_rollout_items_desc(cands, stats, priors, keep_k);
        }
    }

    out_n = tt_min_i32(cand_count, max_moves);
    for (i = 0; i < out_n; ++i) {
        out_moves[i] = cands[i];
    }
    return out_n;
}

TT_API int32_t Tableturf_AI_ComputeTopMovesEx(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights,
    const AI_MatchContext_t *match_ctx,
    AI_Decision_t *out_moves,
    int32_t max_moves
) {
    const AI_WeightsConfig_t *w = (weights != NULL) ? weights : &g_default_ai_weights;
    AI_MatchContext_t local_ctx;
    uint32_t active_flags;
    if (state == NULL || out_moves == NULL || max_moves <= 0) {
        return 0;
    }
    active_flags = tt_resolve_match_context(match_ctx, &local_ctx);
    if (!tt_should_skip_rollout(state, &local_ctx)) {
        return tt_run_rollout_ranked(state, w, &local_ctx, out_moves, max_moves);
    }
    return tt_compute_ranked_moves(
        state, w, &local_ctx, active_flags, out_moves, max_moves, NULL, NULL, NULL
    );
}

TT_API int32_t Tableturf_AI_ComputeTopMoves(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights,
    AI_Decision_t *out_moves,
    int32_t max_moves
) {
    return Tableturf_AI_ComputeTopMovesEx(state, weights, NULL, out_moves, max_moves);
}

TT_API AI_Decision_t Tableturf_AI_ComputeBestMoveEx(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights,
    const AI_MatchContext_t *match_ctx
) {
    const AI_WeightsConfig_t *w = (weights != NULL) ? weights : &g_default_ai_weights;
    AI_MatchContext_t local_ctx;
    uint32_t active_flags;
    bool use_real_pool;
    bool use_bilateral_eg;
    bool is_passerby_wc;
    AI_Decision_t result;
    AI_Decision_t top1[1];
    AI_Decision_t pass_cand;
    BoardSummary_t sum1;
    int32_t slot_legal_counts[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t slot_nm_counts[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t n_found;
    bool v33_prefers_pass = false;
    bool has_pass_cand = false;

    memset(&result, 0, sizeof(result));
    result.anchor_row = TT_PREVIEW_NONE;
    result.anchor_col = TT_PREVIEW_NONE;

    if (state == NULL) {
        result.action_type = (uint8_t)AI_ACTION_NONE;
        return result;
    }

    if (state->game_phase == (uint8_t)PHASE_MULLIGAN) {
        return tt_evaluate_mulligan(state, w);
    }

    active_flags = tt_resolve_match_context(match_ctx, &local_ctx);
    if (!tt_should_skip_rollout(state, &local_ctx)) {
        if (tt_run_rollout_ranked(state, w, &local_ctx, top1, 1) > 0) {
            return top1[0];
        }
    }

    use_real_pool = ((active_flags & TT_FEAT_REAL_ENEMY_THREATS) != 0u);
    use_bilateral_eg = ((active_flags & TT_FEAT_BILATERAL_ENDGAME) != 0u);
    is_passerby_wc = ((active_flags & TT_FEAT_PASSERBY_WORSTCASE) != 0u) &&
                     (local_ctx.enemy_belief.mode == (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY);

    n_found = tt_compute_ranked_moves(
        state, w, &local_ctx, active_flags, top1, 1, slot_legal_counts, slot_nm_counts, &sum1
    );
    tt_eval_v33_root_pass(
        state, w, &sum1, (n_found > 0) ? &top1[0] : NULL, n_found,
        slot_legal_counts, slot_nm_counts, use_real_pool, use_bilateral_eg,
        is_passerby_wc, &pass_cand, &v33_prefers_pass, &has_pass_cand
    );

    if (v33_prefers_pass || n_found == 0) {
        return pass_cand;
    }
    return top1[0];
}

TT_API AI_Decision_t Tableturf_AI_ComputeBestMove(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights
) {
    return Tableturf_AI_ComputeBestMoveEx(state, weights, NULL);
}

TT_API void Tableturf_NNUE_ExtractFeatures(
    const TableturfStatePacket_t *state,
    int16_t                       out_features[TT_NNUE_INPUT_DIM]
) {
    BoardSummary_t sum;
    uint8_t resolved_en_sp;
    if (state == NULL || out_features == NULL) {
        return;
    }
    memcpy(s_work_board, state->board, sizeof(s_work_board));
    tt_build_card_rotations(state->hand, true);
    tt_summarize_board(s_work_board, state->board_center_row, state->board_center_col, &sum);
    resolved_en_sp = tt_resolve_enemy_sp(state, &sum);
    tt_bfs_empty_distances(s_work_board, false, s_dist_my);
    tt_bfs_empty_distances(s_work_board, true, s_dist_en);
    tt_nnue_extract_features_internal(
        s_work_board, s_dist_my, s_dist_en, state, state->turn_left,
        state->my_sp, resolved_en_sp, 0u, out_features
    );
}

TT_API int32_t Tableturf_NNUE_EvaluateState(
    const TableturfStatePacket_t *state
) {
    int16_t feat[TT_NNUE_INPUT_DIM];
    if (state == NULL) {
        return 0;
    }
    Tableturf_NNUE_ExtractFeatures(state, feat);
    return Tableturf_NNUE_EvaluateFeatures(feat, state->turn_left);
}
