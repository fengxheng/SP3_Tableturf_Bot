/**
 * @file tableturf_ai.c
 * @brief Pure C99, zero-malloc, fixed-point int32 Tableturf Battle AI engine (V2-03).
 */

#include "tableturf_ai.h"

#include <string.h>

/* -------------------------------------------------------------------------- */
/* Internal Constants & Fast CCMRAM Working Buffers                           */
/* -------------------------------------------------------------------------- */

#define TT_MAX_CARD_CELLS   24
#define TT_MAX_TRACKED_SP   32
#define TT_MAX_BEAM_WIDTH   8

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

    int32_t     enemy_cr;
    int32_t     enemy_cc;

    uint8_t     unact_sp_count;
    TrackedSp_t unact_sp[TT_MAX_TRACKED_SP];
} BoardSummary_t;

/* All large working buffers reside in CCMRAM on STM32 (zero stack bloat) */
static TT_FAST_BSS CardCellList_t s_rot_cells[TT_HAND_CARD_COUNT][4];
static TT_FAST_BSS uint8_t        s_work_board[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint8_t        s_ply2_board[TT_BOARD_FLAT_SIZE];
static TT_FAST_BSS uint32_t       s_visit_stamp[TT_BOARD_MAX_SIZE][TT_BOARD_MAX_SIZE];
static TT_FAST_BSS uint32_t       s_stamp_id = 0u;
static TT_FAST_BSS AI_Decision_t  s_beam_pool[TT_MAX_BEAM_WIDTH];

#define TT_B_IDX(r, c) (((r) * TT_BOARD_MAX_SIZE) + (c))

static const int8_t s_dr8[8] = { -1, -1, -1,  0, 0,  1, 1, 1 };
static const int8_t s_dc8[8] = { -1,  0,  1, -1, 1, -1, 0, 1 };

/* -------------------------------------------------------------------------- */
/* Flash-Resident Default Weights (V2-03 §4)                                  */
/* -------------------------------------------------------------------------- */

const AI_WeightsConfig_t g_default_ai_weights = {
    .stages = {
        /* Stage 0: Early game (turns 12..9) — advance frontline, build SP, conserve SP */
        {
            .w_area         = 120,
            .w_sp_gain      = 520,
            .w_near_sp      = 65,
            .w_advance      = 60,
            .w_block        = 40,
            .p_sp_unit      = 1600,
            .p_dead_hole_1  = 500,
            .p_dead_hole_2  = 240,
            .pass_threshold = -150
        },
        /* Stage 1: Mid game (turns 8..3) — seal territory, charge SP, block enemy */
        {
            .w_area         = 160,
            .w_sp_gain      = 420,
            .w_near_sp      = 55,
            .w_advance      = 35,
            .w_block        = 55,
            .p_sp_unit      = 700,
            .p_dead_hole_1  = 650,
            .p_dead_hole_2  = 300,
            .pass_threshold = -100
        },
        /* Stage 2: Late game (turns 2..1) — maximize net area, spend SP freely */
        {
            .w_area         = 260,
            .w_sp_gain      = 60,
            .w_near_sp      = 0,
            .w_advance      = 10,
            .w_block        = 30,
            .p_sp_unit      = 40,
            .p_dead_hole_1  = 200,
            .p_dead_hole_2  = 100,
            .pass_threshold = -400
        }
    },
    .ply2_discount_pct        = 45,
    .beam_width               = 4,
    .mulligan_min_total_cells = 30,
    .mulligan_max_total_cells = 54,
    .mulligan_min_big_cards   = 1,
    .mulligan_max_big_cards   = 3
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

/* Optimization 1: Precompute compact cell lists & bounding boxes for 4 cards x 4 rotations,
 * optionally deduplicating translation-equivalent rotations so symmetric cards never waste beam slots. */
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
                        /* Clockwise 90 * rot degrees (matches np.rot90(grid, k=-rot)) */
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

            /* Build top-left-aligned normalized shape grid to detect symmetric duplicate rotations */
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

/* Optimization 3: Single 27x27 scan to gather territory bounds, enemy centroid, and unactivated SP */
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

    sum->unact_sp_count = 0u;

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
                enemy_sum_r += r;
                enemy_sum_c += c;
                enemy_cnt++;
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
}

/* Fast legality check using compact cell list (Opt 1) */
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

    /* Fast bounding-box check */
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
            /* Special Attack can overwrite EMPTY, MY_NORMAL, ENEMY_NORMAL; never WALL or SPECIAL */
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

/* Optimization 4: In-place place -> 6-dim score -> rollback (zero memcpy in 1-Ply) */
static int32_t tt_evaluate_move_inplace(
    uint8_t *board,
    const BoardSummary_t *sum,
    const CardCellList_t *list,
    uint8_t sp_cost,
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
    int32_t adv_sum = 0;
    int32_t block_hits = 0;
    int32_t sp_gained = 0;
    int32_t near_sp_delta = 0;
    int32_t dead_1_count = 0;
    int32_t dead_2_count = 0;

    /* 1. Write cells in-place while saving originals and accumulating area/advance */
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
        }
        /* Overwriting CELL_MY_NORMAL gives +0 net area */

        {
            int32_t mdist = tt_abs_i32(r - sum->enemy_cr) + tt_abs_i32(c - sum->enemy_cc);
            int32_t prox = 32 - mdist;
            if (prox > 0) {
                adv_sum += prox;
            }
        }

        board[idx] = list->cells[i].is_special
                         ? (uint8_t)CELL_MY_SPECIAL
                         : (uint8_t)CELL_MY_NORMAL;
    }

    /* 2. Check existing unactivated own special tiles (Opt 3: tiny list <= 32) */
    for (i = 0u; i < sum->unact_sp_count; ++i) {
        uint8_t filled_after = tt_count_filled_8nb(board, sum->unact_sp[i].r, sum->unact_sp[i].c);
        if (filled_after == 8u) {
            sp_gained += 1;
        } else if (filled_after > sum->unact_sp[i].filled_before) {
            near_sp_delta += (tt_near_sp_bonus(filled_after) -
                              tt_near_sp_bonus(sum->unact_sp[i].filled_before));
        }
    }

    /* 3. Check newly placed special cells, blocking/wall-sealing, and 1/2-cell dead holes */
    {
        uint32_t stamp = tt_next_stamp();
        for (i = 0u; i < list->count; ++i) {
            int32_t r = r0 + list->cells[i].dr;
            int32_t c = c0 + list->cells[i].dc;
            int32_t k;

            if (list->cells[i].is_special) {
                uint8_t filled = tt_count_filled_8nb(board, r, c);
                if (filled == 8u) {
                    sp_gained += 1;
                } else {
                    near_sp_delta += tt_near_sp_bonus(filled);
                }
            }

            /* 4-neighbor block/wall sealing (orthogonal contact seals territory cleanly) */
            {
                static const int8_t dr4[4] = { -1, 1, 0, 0 };
                static const int8_t dc4[4] = {  0, 0, -1, 1 };
                int32_t d;
                for (d = 0; d < 4; ++d) {
                    int32_t nr = r + dr4[d];
                    int32_t nc = c + dc4[d];
                    if (!tt_in_bounds(nr, nc) || board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_WALL) {
                        block_hits += 1;
                    } else if (board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_ENEMY_NORMAL ||
                               board[TT_B_IDX(nr, nc)] == (uint8_t)CELL_ENEMY_SPECIAL) {
                        block_hits += 2;
                    }
                }
            }

            /* 8-neighbor empty cells -> check for 1-cell dead holes & 2-cell dead pockets */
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
                        /* 1-cell isolated dead hole: ONLY exempt if 1-cell card exists */
                        if (!can_fill_1cell) {
                            dead_1_count++;
                        }
                    } else if (empty_nb_cnt == 1 && !can_fill_2cell) {
                        /* Check if the single empty neighbor also has only 1 empty 8-neighbor */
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
        int32_t avg_adv = (list->count > 0u) ? (adv_sum / (int32_t)list->count) : 0;
        int32_t area_s = net_area * w->w_area;
        int32_t sp_s = sp_gained * w->w_sp_gain;
        int32_t near_s = near_sp_delta * w->w_near_sp;
        int32_t adv_s = avg_adv * w->w_advance;
        int32_t blk_s = block_hits * w->w_block;
        int32_t sp_pen = use_sp ? ((int32_t)sp_cost * w->p_sp_unit) : 0;
        int32_t hole_pen = dead_1_count * w->p_dead_hole_1 + dead_2_count * w->p_dead_hole_2;
        int32_t total = area_s + sp_s + near_s + adv_s + blk_s - sp_pen - hole_pen;

        if (out_bd != NULL) {
            out_bd->area_score = area_s;
            out_bd->sp_gain_score = sp_s;
            out_bd->near_sp_score = near_s;
            out_bd->advance_score = adv_s;
            out_bd->block_score = blk_s;
            out_bd->sp_cost_penalty = sp_pen;
            out_bd->dead_hole_penalty = hole_pen;
            out_bd->ply1_score = total;
            out_bd->ply2_score = 0;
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

/* Compute active Pass benchmark score (V2-03 §3.1 Fix 3) */
static int32_t tt_compute_pass_score(
    const AI_StageWeights_t *w,
    const HandCardInfo_t hand[TT_HAND_CARD_COUNT],
    uint8_t my_sp,
    int32_t excluded_slot
) {
    int32_t base = w->pass_threshold + w->w_sp_gain;
    int32_t s;
    /* Bonus if gaining +1 SP crosses a card's SP cost threshold */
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

/* Pick the best card to discard when Passing (most awkward / least usable card) */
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
        /* Prefer discarding cards with 0 or very few legal moves */
        val = (slot_legal_counts[s] == 0) ? 1000 : (200 - tt_min_i32(slot_legal_counts[s], 200));
        if (state->turn_left <= 4u) {
            /* Late game: clunky huge unplayable cards or high-SP cards with insufficient SP */
            if (slot_legal_counts[s] == 0) {
                val += (int32_t)state->hand[s].cell_count * 10;
            }
        } else {
            /* Early/Mid game: discard tiny low-value cards if playable, else clunky cards */
            val += (18 - (int32_t)state->hand[s].cell_count) * 8;
        }
        if (val > best_discard_val) {
            best_discard_val = val;
            best_slot = (uint8_t)s;
        }
    }
    return best_slot;
}

/* Insert candidate into sorted descending Top-K beam pool */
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

/* Enumerate all legal placements for 1-Ply or 2-Ply with bounding-box pruning (Opt 2) */
static void tt_search_ply(
    uint8_t *board,
    const TableturfStatePacket_t *state,
    const BoardSummary_t *sum,
    const AI_StageWeights_t *stage_w,
    uint8_t available_sp,
    int32_t excluded_slot,
    AI_Decision_t *out_pool,
    int32_t *out_count,
    int32_t max_k,
    int32_t slot_legal_counts[TT_HAND_CARD_COUNT]
) {
    int32_t slot;
    *out_count = 0;

    if (slot_legal_counts != NULL) {
        for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
            slot_legal_counts[slot] = 0;
        }
    }

    for (slot = 0; slot < TT_HAND_CARD_COUNT; ++slot) {
        bool can_fill_1 = false;
        bool can_fill_2 = false;
        int32_t sp_mode;

        if (slot == excluded_slot || !state->hand[slot].valid) {
            continue;
        }

        tt_check_micro_exemption(state, slot, &can_fill_1, &can_fill_2);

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

                /* Opt 2: Exact intersection of board bounds and territory-adjacent anchor range */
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
                        memset(&cand, 0, sizeof(cand));
                        sc = tt_evaluate_move_inplace(
                            board,
                            sum,
                            list,
                            state->hand[slot].sp_cost,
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
                        tt_insert_beam(out_pool, out_count, max_k, &cand);
                    }
                }
            }
        }
    }
}

/* Mulligan evaluation (V2-03 §3) */
static AI_Decision_t tt_evaluate_mulligan(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *w
) {
    AI_Decision_t dec;
    int32_t total_cells = 0;
    int32_t big_cards = 0;
    int32_t valid_cnt = 0;
    int32_t s;

    memset(&dec, 0, sizeof(dec));
    dec.anchor_row = TT_PREVIEW_NONE;
    dec.anchor_col = TT_PREVIEW_NONE;

    for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
        if (!state->hand[s].valid) {
            continue;
        }
        valid_cnt++;
        total_cells += (int32_t)state->hand[s].cell_count;
        if (state->hand[s].cell_count >= 10u) {
            big_cards++;
        }
    }

    if (valid_cnt == 0) {
        dec.action_type = (uint8_t)AI_ACTION_MULLIGAN_KEEP;
        return dec;
    }

    if (total_cells < w->mulligan_min_total_cells ||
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
    const AI_StageWeights_t *stage1_w;
    BoardSummary_t sum1;
    int32_t beam_w;
    int32_t beam_count = 0;
    int32_t i, j;

    if (state == NULL || out_moves == NULL || max_moves <= 0) {
        return 0;
    }

    beam_w = w->beam_width;
    if (beam_w < 1) beam_w = 1;
    if (beam_w > TT_MAX_BEAM_WIDTH) beam_w = TT_MAX_BEAM_WIDTH;
    if (max_moves > beam_w) {
        beam_w = tt_min_i32(max_moves, TT_MAX_BEAM_WIDTH);
    }

    memcpy(s_work_board, state->board, sizeof(s_work_board));
    tt_build_card_rotations(state->hand, true);
    tt_summarize_board(s_work_board, state->board_center_row, state->board_center_col, &sum1);
    stage1_w = tt_select_stage_weights(w, state->turn_left);

    /* Stage 1: 1-Ply enumeration -> Top-K beam pool */
    tt_search_ply(
        s_work_board,
        state,
        &sum1,
        stage1_w,
        state->my_sp,
        -1,
        s_beam_pool,
        &beam_count,
        beam_w,
        NULL
    );

    if (beam_count == 0) {
        return 0;
    }

    /* Stage 2: 2-Ply Beam Search (skip on final turn == 1 or discount == 0) */
    if (state->turn_left != 1u && w->ply2_discount_pct > 0) {
        uint8_t next_turn = (state->turn_left > 1u) ? (uint8_t)(state->turn_left - 1u) : 1u;
        const AI_StageWeights_t *stage2_w = tt_select_stage_weights(w, next_turn);

        for (i = 0; i < beam_count; ++i) {
            AI_Decision_t *cand = &s_beam_pool[i];
            const CardCellList_t *list = &s_rot_cells[cand->card_slot][cand->rotation];
            BoardSummary_t sum2;
            uint8_t sp_after = state->my_sp;
            uint8_t sp_gained_ply1 = 0u;
            uint8_t ci;
            AI_Decision_t best_ply2_arr[1];
            int32_t ply2_found = 0;
            int32_t pass_ply2_base;
            int32_t best_ply2_score;

            memcpy(s_ply2_board, s_work_board, sizeof(s_ply2_board));

            /* Apply candidate move to s_ply2_board */
            for (ci = 0u; ci < list->count; ++ci) {
                int32_t r = (int32_t)cand->anchor_row + list->cells[ci].dr;
                int32_t c = (int32_t)cand->anchor_col + list->cells[ci].dc;
                s_ply2_board[TT_B_IDX(r, c)] = list->cells[ci].is_special
                                                   ? (uint8_t)CELL_MY_SPECIAL
                                                   : (uint8_t)CELL_MY_NORMAL;
            }

            /* Estimate SP after Ply-1 move */
            if (cand->use_sp && sp_after >= state->hand[cand->card_slot].sp_cost) {
                sp_after = (uint8_t)(sp_after - state->hand[cand->card_slot].sp_cost);
            }
            for (ci = 0u; ci < sum1.unact_sp_count; ++ci) {
                if (tt_count_filled_8nb(s_ply2_board, sum1.unact_sp[ci].r, sum1.unact_sp[ci].c) == 8u) {
                    sp_gained_ply1++;
                }
            }
            if ((uint32_t)sp_after + sp_gained_ply1 <= 30u) {
                sp_after = (uint8_t)(sp_after + sp_gained_ply1);
            } else {
                sp_after = 30u;
            }

            tt_summarize_board(s_ply2_board, state->board_center_row, state->board_center_col, &sum2);

            /* V2-03 §3.1 Fix 4: Initialize best_ply2_score to Pass benchmark (NOT 0) */
            pass_ply2_base = tt_compute_pass_score(stage2_w, state->hand, sp_after, cand->card_slot);
            best_ply2_score = pass_ply2_base;

            tt_search_ply(
                s_ply2_board,
                state,
                &sum2,
                stage2_w,
                sp_after,
                (int32_t)cand->card_slot,
                best_ply2_arr,
                &ply2_found,
                1,
                NULL
            );

            if (ply2_found > 0 && best_ply2_arr[0].total_score > best_ply2_score) {
                best_ply2_score = best_ply2_arr[0].total_score;
            }

            cand->breakdown.ply2_score = best_ply2_score;
            cand->total_score = cand->breakdown.ply1_score +
                                (best_ply2_score * w->ply2_discount_pct) / 100;
        }

        /* Re-sort beam pool descending by combined 2-Ply total_score */
        for (i = 1; i < beam_count; ++i) {
            AI_Decision_t key = s_beam_pool[i];
            j = i - 1;
            while (j >= 0 && s_beam_pool[j].total_score < key.total_score) {
                s_beam_pool[j + 1] = s_beam_pool[j];
                j--;
            }
            s_beam_pool[j + 1] = key;
        }
    }

    {
        int32_t out_n = tt_min_i32(beam_count, max_moves);
        for (i = 0; i < out_n; ++i) {
            out_moves[i] = s_beam_pool[i];
        }
        return out_n;
    }
}

TT_API AI_Decision_t Tableturf_AI_ComputeBestMove(
    const TableturfStatePacket_t *state,
    const AI_WeightsConfig_t *weights
) {
    const AI_WeightsConfig_t *w = (weights != NULL) ? weights : &g_default_ai_weights;
    AI_Decision_t result;
    const AI_StageWeights_t *stage1_w;
    BoardSummary_t sum1;
    int32_t slot_legal_counts[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };
    int32_t beam_count = 0;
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

    memcpy(s_work_board, state->board, sizeof(s_work_board));
    tt_build_card_rotations(state->hand, true);
    tt_summarize_board(s_work_board, state->board_center_row, state->board_center_col, &sum1);
    stage1_w = tt_select_stage_weights(w, state->turn_left);

    /* Gather per-slot legal counts for smart Pass discard selection */
    {
        int32_t beam_w = w->beam_width;
        if (beam_w < 1) beam_w = 1;
        if (beam_w > TT_MAX_BEAM_WIDTH) beam_w = TT_MAX_BEAM_WIDTH;

        tt_search_ply(
            s_work_board,
            state,
            &sum1,
            stage1_w,
            state->my_sp,
            -1,
            s_beam_pool,
            &beam_count,
            beam_w,
            slot_legal_counts
        );
    }

    pass_score = tt_compute_pass_score(stage1_w, state->hand, state->my_sp, -1);

    /* Passive Pass (no legal moves) OR Active Pass (best 1-Ply below threshold) */
    if (beam_count == 0 || s_beam_pool[0].breakdown.ply1_score < pass_score) {
        result.action_type = (uint8_t)AI_ACTION_PASS;
        result.card_slot = tt_pick_pass_discard_slot(state, slot_legal_counts);
        result.rotation = 0u;
        result.use_sp = 0u;
        result.anchor_row = TT_PREVIEW_NONE;
        result.anchor_col = TT_PREVIEW_NONE;
        result.total_score = pass_score;
        return result;
    }

    /* Run full 2-Ply Beam Search and return best move */
    {
        AI_Decision_t top1[1];
        int32_t n = Tableturf_AI_ComputeTopMoves(state, w, top1, 1);
        if (n > 0) {
            return top1[0];
        }
    }

    result.action_type = (uint8_t)AI_ACTION_PASS;
    result.card_slot = tt_pick_pass_discard_slot(state, slot_legal_counts);
    result.total_score = pass_score;
    return result;
}
