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

#define TT_B_IDX(r, c) (((r) * TT_BOARD_MAX_SIZE) + (c))

static const int8_t s_dr8[8] = { -1, -1, -1,  0, 0,  1, 1, 1 };
static const int8_t s_dc8[8] = { -1,  0,  1, -1, 1, -1, 0, 1 };
static const int8_t s_dr4[4] = { -1,  1,  0,  0 };
static const int8_t s_dc4[4] = {  0,  0, -1,  1 };

/* -------------------------------------------------------------------------- */
/* Flash-Resident Default Weights (V2.3 Tactical Core Trained Baseline)       */
/* -------------------------------------------------------------------------- */

const AI_WeightsConfig_t g_default_ai_weights = {
    .stages = {
        /* Stage 0: Early game (turns 12..9) — big-card tempo, SP economy, margin-Voronoi walling */
        {
            .w_area            = 150,
            .w_sp_gain         = 700,
            .w_near_sp         = 95,
            .w_advance         = 40,
            .w_block           = 45,
            .p_sp_unit         = 1800,
            .p_dead_hole_1     = 240,
            .p_dead_hole_2     = 120,
            .pass_threshold    = -220,
            .w_frontier        = 50,
            .w_territory       = 60,
            .p_enemy_sp        = 800,
            .w_sp_anchor       = 20,
            .w_enemy_overwrite = 40,
            .w_big_card        = 135,
            .w_mobility        = 60,
            .w_adversarial     = 0,
            .p_sp_waste        = 450
        },
        /* Stage 1: Mid game (turns 8..3) — finish wall, farm safe SP, clean high-value SP breaches */
        {
            .w_area            = 195,
            .w_sp_gain         = 760,
            .w_near_sp         = 90,
            .w_advance         = 20,
            .w_block           = 50,
            .p_sp_unit         = 580,
            .p_dead_hole_1     = 360,
            .p_dead_hole_2     = 180,
            .pass_threshold    = -120,
            .w_frontier        = 25,
            .w_territory       = 35,
            .p_enemy_sp        = 700,
            .w_sp_anchor       = 30,
            .w_enemy_overwrite = 70,
            .w_big_card        = 65,
            .w_mobility        = 75,
            .w_adversarial     = 0,
            .p_sp_waste        = 450
        },
        /* Stage 2: Late game (turns 2..1) — save single nuke for Turn 1 (p_sp=240 on T2, 0 on T1) */
        {
            .w_area            = 260,
            .w_sp_gain         = 120,
            .w_near_sp         = 10,
            .w_advance         = 5,
            .w_block           = 25,
            .p_sp_unit         = 240,
            .p_dead_hole_1     = 140,
            .p_dead_hole_2     = 70,
            .pass_threshold    = -450,
            .w_frontier        = 0,
            .w_territory       = 5,
            .p_enemy_sp        = 300,
            .w_sp_anchor       = 25,
            .w_enemy_overwrite = 110,
            .w_big_card        = 0,
            .w_mobility        = 45,
            .w_adversarial     = 0,
            .p_sp_waste        = 0
        }
    },
    .ply2_discount_pct        = 45,
    .beam_width               = 8,
    .mulligan_min_total_cells = 40,
    .mulligan_max_total_cells = 99,
    .mulligan_min_big_cards   = 1,
    .mulligan_max_big_cards   = 4
};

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

static void tt_bfs_empty_distances(
    const uint8_t *board,
    bool for_enemy,
    uint8_t *dist_out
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
                        s_bfs_q[q_head++] = (uint16_t)idx;
                        break;
                    }
                }
            }
        }
    }

    /* 8-connected flood fill across CELL_EMPTY: matches Tableturf's diagonal adjacency rule,
     * so only an orthogonally solid (4-connected) wall truly seals a backyard without leaks! */
    while (q_tail < q_head) {
        uint16_t u = s_bfs_q[q_tail++];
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
                    s_bfs_q[q_head++] = (uint16_t)v;
                }
            }
        }
    }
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
    bool count_owned
) {
    int32_t my_cap = (int32_t)my_turns_rem * TT_EXCL_CELLS_PER_TURN;
    int32_t en_cap = (int32_t)en_turns_rem * TT_EXCL_CELLS_PER_TURN;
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
        my_owned, en_owned, my_excl, en_excl, voronoi, my_turns_rem, en_turns_rem, count_owned
    );
}

/* -------------------------------------------------------------------------- */
/* Compact Card Rotations & Board Summary                                     */
/* -------------------------------------------------------------------------- */

static void tt_build_card_rotations(
    const HandCardInfo_t hand[TT_HAND_CARD_COUNT],
    bool deduplicate
) {
    int32_t slot;
    for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
        uint8_t norm_grids[4][TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE];
        int32_t rot;

        memset(norm_grids, 0, sizeof(norm_grids));

        for (rot = 0; rot < 4; ++rot) {
            CardCellList_t *list = &s_rot_cells[slot][rot];
            list->count = 0u;
            list->min_r = TT_CARD_GRID_SIZE;
            list->max_r = -1;
            list->min_c = TT_CARD_GRID_SIZE;
            list->max_c = -1;

            if (!hand[slot].valid) {
                continue;
            }

            {
                int32_t r, c;
                for (r = 0; r < TT_CARD_GRID_SIZE; ++r) {
                    for (c = 0; c < TT_CARD_GRID_SIZE; ++c) {
                        uint8_t val = hand[slot].grid[r][c];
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
                    if (s_rot_cells[slot][prev].count == list->count &&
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
    sum->my_best_enemy_dist = 99;
    sum->has_bfs_maps = false;
    sum->has_contested_empty = false;
    sum->my_best_en_bfs_dist = 0xFFu;
    sum->unact_sp_count = 0u;
    sum->enemy_unact_sp_count = 0u;
    sum->enemy_act_sp_count = 0u;
    sum->resolved_enemy_sp = 0u;

    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            uint8_t cell = board[TT_B_IDX(r, c)];
            if (cell == (uint8_t)CELL_MY_NORMAL || cell == (uint8_t)CELL_MY_SPECIAL) {
                sum->has_my_tile = true;
                if (r < sum->my_min_r) sum->my_min_r = (int8_t)r;
                if (r > sum->my_max_r) sum->my_max_r = (int8_t)r;
                if (c < sum->my_min_c) sum->my_min_c = (int8_t)c;
                if (c > sum->my_max_c) sum->my_max_c = (int8_t)c;

                if (cell == (uint8_t)CELL_MY_SPECIAL) {
                    uint8_t filled = tt_count_filled_8nb(board, r, c);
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
                enemy_sum_r += r;
                enemy_sum_c += c;
                enemy_cnt++;

                if (cell == (uint8_t)CELL_ENEMY_SPECIAL) {
                    uint8_t filled = tt_count_filled_8nb(board, r, c);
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

static bool tt_is_valid_placement_fast(
    const uint8_t *board,
    const CardCellList_t *list,
    int32_t r0,
    int32_t c0,
    bool use_sp
) {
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
                    if (nb == (uint8_t)CELL_MY_NORMAL || nb == (uint8_t)CELL_MY_SPECIAL) {
                        has_anchor_adj = true;
                        break;
                    }
                } else {
                    if (nb == (uint8_t)CELL_MY_SPECIAL) {
                        has_anchor_adj = true;
                        break;
                    }
                }
            }
        }
    }

    return has_anchor_adj;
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
        my_owned, en_owned, my_excl, en_excl, voronoi, eff_t, eff_t, !has_contested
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
            p /= 4;
        } else if ((int32_t)available_sp >= (int32_t)turn_left * 3) {
            p /= 2;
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
            /* Strip w_big_card from immediate de==1 clash cells on giant normal cards (>=12c) */
            big_cells = tt_max_i32(0, effective_cells - clash_d1);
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

static uint8_t tt_pick_pass_discard_slot(
    const TableturfStatePacket_t *state,
    const int32_t slot_legal_counts[TT_HAND_CARD_COUNT]
) {
    uint8_t best_slot = 0u;
    int32_t best_discard_val = -2147483647;
    int32_t s;

    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        int32_t val;
        if (!state->hand[s].valid) {
            continue;
        }
        val = (slot_legal_counts[s] == 0) ? 1000 : (200 - tt_min_i32(slot_legal_counts[s], 200));
        if (state->turn_left <= 4u) {
            if (slot_legal_counts[s] == 0) {
                val += (int32_t)state->hand[s].cell_count * 10;
            }
        } else {
            val += (18 - (int32_t)state->hand[s].cell_count) * 8;
        }
        if (val > best_discard_val) {
            best_discard_val = val;
            best_slot = (uint8_t)s;
        }
    }
    return best_slot;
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

static int32_t tt_count_legal_normal_capped(
    const uint8_t *board,
    int32_t slot,
    int32_t my_min_r,
    int32_t my_max_r,
    int32_t my_min_c,
    int32_t my_max_c,
    int32_t cap
) {
    int32_t found = 0;
    int32_t rot;
    int32_t terr_min_r = my_min_r - 1;
    int32_t terr_max_r = my_max_r + 1;
    int32_t terr_min_c = my_min_c - 1;
    int32_t terr_max_c = my_max_c + 1;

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
                if (tt_is_valid_placement_fast(board, list, r0, c0, false)) {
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

static int32_t tt_eval_candidate_mobility(
    const uint8_t *board_before,
    const uint8_t *board_after,
    const TableturfStatePacket_t *state,
    const BoardSummary_t *sum,
    const AI_Decision_t *cand,
    const CardCellList_t *list,
    uint8_t sp_after,
    const int32_t slot_nm_counts[TT_HAND_CARD_COUNT],
    const AI_StageWeights_t *w
) {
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
    bool has_big_rem = false;

    /* 1. Endangered big-card urgency: clear >=7c cards before their normal spots collapse */
    if (!cand->use_sp && state->hand[cand->card_slot].cell_count >= 7u && state->turn_left >= 3u) {
        int32_t nm = slot_nm_counts[cand->card_slot];
        int32_t cc = (int32_t)state->hand[cand->card_slot].cell_count;
        if (nm <= 2) {
            mob_score += (cc * w->w_mobility) / 2;
        } else if (nm <= 5) {
            mob_score += (cc * w->w_mobility) / 4;
        }
    }

    /* 2. Post-move brick / squeeze guard for remaining >=6c hand cards */
    for (os = 0; os < TT_HAND_CARD_COUNT; ++os) {
        int32_t cc;
        int32_t after_nm;
        int32_t sp_cushion;
        if (os == (int32_t)cand->card_slot || !state->hand[os].valid) {
            continue;
        }
        cc = (int32_t)state->hand[os].cell_count;
        if (cc >= 8) {
            has_big_rem = true;
        }
        if (cc < 6 || slot_nm_counts[os] <= 0) {
            continue;
        }
        if (state->turn_left == 2u &&
            state->hand[os].sp_cost > 0u &&
            sp_after >= state->hand[os].sp_cost) {
            continue;
        }
        after_nm = tt_count_legal_normal_capped(
            board_after, os, cand_min_r, cand_max_r, cand_min_c, cand_max_c, 4
        );
        sp_cushion = (state->hand[os].sp_cost > 0u && sp_after >= state->hand[os].sp_cost) ? 2 : 1;
        if (after_nm == 0) {
            mob_score -= (cc * w->w_mobility) / (2 * sp_cushion);
        } else if (after_nm == 1 && slot_nm_counts[os] >= 3) {
            mob_score -= (cc * w->w_mobility) / (5 * sp_cushion);
        }
    }

    if (!has_big_rem) {
        if (state->deck_info.rem_big_cards != TT_DECK_UNKNOWN) {
            has_big_rem = (state->deck_info.rem_big_cards > 0u);
        } else if (state->turn_left >= 6u) {
            has_big_rem = true;
        }
    }

    /* 3. Compact 2x2 open-space preservation in our territory while big cards remain */
    if (state->turn_left >= 4u && has_big_rem) {
        int32_t r_lo = tt_max_i32(0, card_r0 - 1);
        int32_t r_hi = tt_min_i32(TT_BOARD_MAX_SIZE - 2, card_r1);
        int32_t c_lo = tt_max_i32(0, card_c0 - 1);
        int32_t c_hi = tt_min_i32(TT_BOARD_MAX_SIZE - 2, card_c1);
        int32_t lost_2x2 = 0;
        int32_t empty_covered = 0;
        int32_t r, c, excess;
        uint8_t ci;

        for (ci = 0u; ci < list->count; ++ci) {
            int32_t cr = (int32_t)cand->anchor_row + list->cells[ci].dr;
            int32_t cc = (int32_t)cand->anchor_col + list->cells[ci].dc;
            if (board_before[TT_B_IDX(cr, cc)] == (uint8_t)CELL_EMPTY) {
                empty_covered++;
            }
        }

        for (r = r_lo; r <= r_hi; ++r) {
            for (c = c_lo; c <= c_hi; ++c) {
                int32_t i00 = TT_B_IDX(r, c);
                int32_t i01 = TT_B_IDX(r, c + 1);
                int32_t i10 = TT_B_IDX(r + 1, c);
                int32_t i11 = TT_B_IDX(r + 1, c + 1);
                if (board_before[i00] == (uint8_t)CELL_EMPTY &&
                    board_before[i01] == (uint8_t)CELL_EMPTY &&
                    board_before[i10] == (uint8_t)CELL_EMPTY &&
                    board_before[i11] == (uint8_t)CELL_EMPTY) {
                    if (board_after[i00] != (uint8_t)CELL_EMPTY ||
                        board_after[i01] != (uint8_t)CELL_EMPTY ||
                        board_after[i10] != (uint8_t)CELL_EMPTY ||
                        board_after[i11] != (uint8_t)CELL_EMPTY) {
                        bool in_our_half = !sum->has_bfs_maps;
                        if (!in_our_half) {
                            int32_t corners[4] = { i00, i01, i10, i11 };
                            int32_t k;
                            for (k = 0; k < 4; ++k) {
                                uint8_t dm = s_base_dist_my[corners[k]];
                                uint8_t de = s_base_dist_en[corners[k]];
                                if (dm != 0xFFu && (de == 0xFFu || dm <= de)) {
                                    in_our_half = true;
                                    break;
                                }
                            }
                        }
                        if (in_our_half) {
                            lost_2x2++;
                        }
                    }
                }
            }
        }

        excess = tt_max_i32(0, lost_2x2 - empty_covered);
        mob_score -= (excess * w->w_mobility) / 6;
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
    return d;
}

/* Guarantee mode diversity (Normal + SP-gaining Normal + SP) inside the Stage 2 2-Ply beam
 * so high-Ply1 SP moves never crowd out Normal->SP endgame sequences (e.g. Turn 2 NM -> Turn 1 SP). */
static void tt_promote_diverse_beam(
    AI_Decision_t *pool,
    int32_t pool_count,
    int32_t eval_n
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

/* Unified Stage 1 (diverse 1-Ply) -> Stage 1.5 (BFS Territory) -> Stage 2 (2-Ply Beam Search) */
static int32_t tt_compute_ranked_moves(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *w,
    AI_Decision_t *out_moves,
    int32_t max_moves,
    int32_t slot_legal_counts[TT_HAND_CARD_COUNT],
    int32_t slot_nm_counts[TT_HAND_CARD_COUNT],
    BoardSummary_t *out_sum
) {
    const AI_StageWeights_t *stage1_w;
    BoardSummary_t sum1;
    int32_t local_nm_counts[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t *nm_counts_ptr = (slot_nm_counts != NULL) ? slot_nm_counts : local_nm_counts;
    int32_t base_terr = 0;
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
    stage1_w = tt_select_stage_weights(w, state->turn_left);

    /* Precompute exact wall-aware BFS distance maps ONCE per turn for Stage 1 frontier/contest scoring */
    if (sum1.has_enemy_tile) {
        base_terr = tt_populate_base_bfs(s_work_board, state->turn_left, &sum1);
    }
    if (out_sum != NULL) {
        *out_sum = sum1;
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

    /* Stage 1.5: Dual-Source BFS Territory Control + Hand Mobility / Compact 2x2 Preservation */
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

                memcpy(s_ply2_board, s_work_board, sizeof(s_ply2_board));
                tt_apply_card_to_board(s_ply2_board, list, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col);

                if (run_terr15) {
                    int32_t cand_terr = tt_eval_territory_bfs(s_ply2_board, my_rem1, eff_t1, count_owned1);
                    int32_t terr_score = ((cand_terr - base_terr) * stage1_w->w_territory) / 8;
                    cand->breakdown.territory_score = terr_score;
                    cand->breakdown.ply1_score += terr_score;
                }
                if (run_mob15) {
                    uint8_t sp_after = tt_estimate_sp_after_move(
                        s_ply2_board, &sum1, list, (int32_t)cand->anchor_row, (int32_t)cand->anchor_col,
                        state->my_sp, state->hand[cand->card_slot].sp_cost, cand->use_sp != 0u
                    );
                    int32_t mob_score = tt_eval_candidate_mobility(
                        s_work_board, s_ply2_board, state, &sum1, cand, list,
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

    /* Stage 2: 2-Ply Beam Search on mode-diverse Top beam_w candidates (expanded on Turns 3..2) */
    if (state->turn_left != 1u && w->ply2_discount_pct > 0) {
        uint8_t next_turn = (state->turn_left > 1u) ? (uint8_t)(state->turn_left - 1u) : 1u;
        const AI_StageWeights_t *stage2_w = tt_select_stage_weights(w, next_turn);
        int32_t eff_discount = tt_effective_ply2_discount(w, state->turn_left);
        int32_t ply2_k = (state->turn_left <= 3u) ? 6 : 2;
        int32_t target_beam = (state->turn_left == 2u)
                                  ? 16
                                  : ((state->turn_left == 3u) ? tt_max_i32(beam_w, 12) : beam_w);
        int32_t eval_n = tt_min_i32(pool_count, target_beam);

        tt_promote_diverse_beam(s_diverse_pool, pool_count, eval_n);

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
    int32_t total_cells = 0;
    int32_t big_cards = 0;
    int32_t valid_cnt = 0;
    int32_t max_card = 0;
    int32_t second_card = 0;
    bool strong_top2;
    int32_t s;

    memset(&dec, 0, sizeof(dec));
    dec.anchor_row = TT_PREVIEW_NONE;
    dec.anchor_col = TT_PREVIEW_NONE;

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

    /* Double-giant opener guard: never redraw hands holding two >=12-cell giant openers */
    strong_top2 = (max_card >= 12 && second_card >= 12);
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

TT_API int32_t Tableturf_AI_ComputeTopMoves(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights,
    AI_Decision_t *out_moves,
    int32_t max_moves
) {
    const AI_WeightsConfig_t *w = (weights != NULL) ? weights : &g_default_ai_weights;
    if (state == NULL || out_moves == NULL || max_moves <= 0) {
        return 0;
    }
    return tt_compute_ranked_moves(state, w, out_moves, max_moves, NULL, NULL, NULL);
}

TT_API AI_Decision_t Tableturf_AI_ComputeBestMove(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights
) {
    const AI_WeightsConfig_t *w = (weights != NULL) ? weights : &g_default_ai_weights;
    AI_Decision_t result;
    AI_Decision_t top1[1];
    BoardSummary_t sum1;
    const AI_StageWeights_t *stage1_w;
    int32_t slot_legal_counts[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t slot_nm_counts[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t n_found;
    int32_t pass_score;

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

    stage1_w = tt_select_stage_weights(w, state->turn_left);
    n_found = tt_compute_ranked_moves(state, w, top1, 1, slot_legal_counts, slot_nm_counts, &sum1);
    pass_score = tt_compute_pass_score(stage1_w, state->hand, state->my_sp, state->turn_left, -1);

    /* Passive Pass (0 legal moves) OR Active Pass (best 1-Ply below pass benchmark) */
    if (n_found == 0 || top1[0].breakdown.ply1_score < pass_score) {
        result.action_type = (uint8_t)AI_ACTION_PASS;
        result.card_slot = tt_pick_pass_discard_slot(state, slot_legal_counts);
        result.rotation = 0u;
        result.use_sp = 0u;
        result.anchor_row = TT_PREVIEW_NONE;
        result.anchor_col = TT_PREVIEW_NONE;
        result.total_score = pass_score;
        return result;
    }

    /* 2-Ply Endgame Pass-Into-SP-Nuke Lookahead (Turns 4..2):
     * Evaluates both unlocking a sp_cost == my_sp+1 finisher AND holding an already-affordable
     * SP finisher when playing now collapses Turn 1 (e.g. my_sp==5, all nm==0 -> Pass T2, Nuke T1). */
    if (state->turn_left >= 2u && state->turn_left <= 4u &&
        w->ply2_discount_pct > 0 && sum1.has_my_sp) {
        uint8_t sp_next = (state->my_sp < 30u) ? (uint8_t)(state->my_sp + 1u) : 30u;
        int32_t unlock_exact = -1;
        int32_t unlock_any = -1;
        int32_t try_slots[2];
        int32_t try_cnt = 0;
        int32_t t_idx;
        int32_t s;
        bool forced_ply2_pass = (top1[0].breakdown.ply2_score <= -50000);
        int32_t best_pass_total = top1[0].total_score + 150;
        int32_t best_pass_disc = -1;
        int32_t best_pass_p2 = 0;

        for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
            if (!state->hand[s].valid || state->hand[s].sp_cost == 0u) {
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

        if (unlock_exact >= 0) {
            try_slots[try_cnt++] = unlock_exact;
        }
        if (unlock_any >= 0 && unlock_any != unlock_exact) {
            try_slots[try_cnt++] = unlock_any;
        }

        for (t_idx = 0; t_idx < try_cnt; ++t_idx) {
            int32_t keep_slot = try_slots[t_idx];
            int32_t disc_slot = -1;
            int32_t best_disc_val = -2147483647;
            for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
                int32_t val;
                if (s == keep_slot || !state->hand[s].valid) {
                    continue;
                }
                if (slot_legal_counts[s] == 0) {
                    val = 3000;
                } else if (slot_nm_counts[s] == 0) {
                    val = 1500;
                } else {
                    val = 200 - tt_min_i32(slot_nm_counts[s], 200);
                }
                val += (18 - (int32_t)state->hand[s].cell_count) * 12;
                if (val > best_disc_val) {
                    best_disc_val = val;
                    disc_slot = s;
                }
            }

            if (disc_slot >= 0) {
                uint8_t next_turn = (uint8_t)(state->turn_left - 1u);
                const AI_StageWeights_t *stage2_w = tt_select_stage_weights(w, next_turn);
                int32_t eff_discount = tt_effective_ply2_discount(w, state->turn_left);
                AI_Decision_t p2_pass[4];
                int32_t p2_cnt = 0;
                BoardSummary_t sum_pass = sum1;
                int32_t k;
                sum_pass.has_bfs_maps = false;

                tt_search_ply(
                    s_work_board,
                    state,
                    &sum_pass,
                    stage2_w,
                    next_turn,
                    sp_next,
                    disc_slot,
                    false,
                    p2_pass,
                    &p2_cnt,
                    4,
                    NULL,
                    NULL
                );

                for (k = 0; k < p2_cnt; ++k) {
                    if (p2_pass[k].use_sp) {
                        int32_t pass_2ply_total = stage1_w->pass_threshold +
                                                  (p2_pass[k].total_score * eff_discount) / 100;
                        if (pass_2ply_total > best_pass_total) {
                            best_pass_total = pass_2ply_total;
                            best_pass_disc = disc_slot;
                            best_pass_p2 = p2_pass[k].total_score;
                        }
                        break;
                    }
                }
            }
        }

        if (best_pass_disc >= 0) {
            result.action_type = (uint8_t)AI_ACTION_PASS;
            result.card_slot = (uint8_t)best_pass_disc;
            result.rotation = 0u;
            result.use_sp = 0u;
            result.anchor_row = TT_PREVIEW_NONE;
            result.anchor_col = TT_PREVIEW_NONE;
            result.total_score = best_pass_total;
            result.breakdown.ply1_score = stage1_w->pass_threshold;
            result.breakdown.ply2_score = best_pass_p2;
            return result;
        }
    }

    return top1[0];
}
