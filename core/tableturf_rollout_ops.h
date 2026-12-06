/**
 * @file tableturf_rollout_ops.h
 * @brief Thin board/card/legality/resolve/fast_1ply abstraction for reentrant Rollout (V2-07 §4).
 *
 * Isolates Phase 2 incremental array board operations behind static inline / helper functions
 * so Phase 3 (TT_Bitboard_t) can swap the underlying representation with zero changes to
 * determinization, CRN, Successive Halving, or CVaR_20 logic in core/tableturf_rollout.c.
 *
 * Strict C99, zero malloc, zero mutable globals, zero OS headers.
 */

#ifndef TABLETURF_ROLLOUT_OPS_H
#define TABLETURF_ROLLOUT_OPS_H

#include "tableturf_ai.h"
#include "tableturf_bitboard.h"

#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TT_SIM_MAX_CARD_CELLS 20
#define TT_SIM_MAX_UNACT_SP   48
#define TT_SIM_ROSTER_SIZE    15
#define TT_SIM_NUM_TIERS      4

#define TT_SIM_ADJ_MY    0
#define TT_SIM_ADJ_MY_SP 1
#define TT_SIM_ADJ_EN    2
#define TT_SIM_ADJ_EN_SP 3

typedef struct {
    uint8_t  count;
    uint8_t  orig_rot;
    int8_t   min_r;
    int8_t   max_r;
    int8_t   min_c;
    int8_t   max_c;
    uint8_t  height;                        /* max_r - min_r + 1 */
    uint8_t  pad;
    uint32_t sp_mask;                       /* bit ci = 1 iff cell ci is special */
    uint8_t  d_idx[TT_SIM_MAX_CARD_CELLS];  /* dr * 27 + dc */
    uint8_t  rc_pack[TT_SIM_MAX_CARD_CELLS];/* (dr << 3) | dc */
    uint8_t  row_bits[TT_CARD_GRID_SIZE];   /* row k = dr - min_r, bit j = dc - min_c */
} TT_SimCardRot_t;

typedef struct {
    uint8_t         valid;
    uint8_t         sp_cost;
    uint8_t         cell_count;
    uint8_t         reach;
    uint8_t         has_sp;
    uint8_t         rot_count;
    uint16_t        card_number;
    TT_SimCardRot_t rots[4];
} TT_SimCard_t;

typedef struct {
    uint8_t  cells[TT_BOARD_FLAT_SIZE];
    /* 4-bit ref counts per cell:
     *   bits 0..3:   8-neighbor MY (normal + special) count (0..8)
     *   bits 4..7:   8-neighbor MY_SPECIAL count (0..8)
     *   bits 8..11:  8-neighbor ENEMY (normal + special) count (0..8)
     *   bits 12..15: 8-neighbor ENEMY_SPECIAL count (0..8) */
    uint16_t adj_cnt[TT_BOARD_FLAT_SIZE];
    uint8_t  filled_8nb[TT_BOARD_FLAT_SIZE];
    uint8_t  wall_4nb[TT_BOARD_FLAT_SIZE];
    uint32_t sp_act_bits[TT_BOARD_MAX_SIZE];

    /* Row bitboards mirroring cells[] / adj_cnt[] (see tableturf_bitboard.h) */
    uint32_t empty_rows[TT_BOARD_MAX_SIZE];
    uint32_t spok_rows[TT_BOARD_MAX_SIZE];  /* EMPTY | MY_NORMAL | ENEMY_NORMAL */
    uint32_t adj_rows[4][TT_BOARD_MAX_SIZE]; /* adj_cnt nibble k != 0 (TT_SIM_ADJ_*) */

    uint16_t my_unact_sp[TT_SIM_MAX_UNACT_SP];
    uint16_t en_unact_sp[TT_SIM_MAX_UNACT_SP];
    uint16_t my_unact_cnt;
    uint16_t en_unact_cnt;

    uint16_t playable_cells;
    uint16_t empty_cells;
    uint16_t my_tiles;
    uint16_t en_tiles;
    int32_t  my_sum_r;
    int32_t  my_sum_c;
    int32_t  en_sum_r;
    int32_t  en_sum_c;

    int8_t   my_min_r;
    int8_t   my_max_r;
    int8_t   my_min_c;
    int8_t   my_max_c;
    int8_t   my_sp_min_r;
    int8_t   my_sp_max_r;
    int8_t   my_sp_min_c;
    int8_t   my_sp_max_c;

    int8_t   en_min_r;
    int8_t   en_max_r;
    int8_t   en_min_c;
    int8_t   en_max_c;
    int8_t   en_sp_min_r;
    int8_t   en_sp_max_r;
    int8_t   en_sp_min_c;
    int8_t   en_sp_max_c;

    uint8_t  has_my;
    uint8_t  has_my_sp;
    uint8_t  has_en;
    uint8_t  has_en_sp;
} TT_SimBoard_t;

typedef struct {
    uint8_t action_type; /* AI_ACTION_PLACE or AI_ACTION_PASS */
    uint8_t hand_slot;   /* 0..3 */
    uint8_t rot_idx;     /* 0..rot_count-1 inside TT_SimCard_t */
    uint8_t use_sp;      /* 0 or 1 */
    int8_t  r0;
    int8_t  c0;
} TT_SimMove_t;

struct TT_RolloutScratch {
    TT_SimBoard_t   root_board;
    TT_SimBoard_t   sim_board;
    TT_SimCard_t    my_roster[TT_SIM_ROSTER_SIZE];
    TT_SimCard_t    en_roster[TT_SIM_ROSTER_SIZE];
    TT_SimCardRot_t root_cand_rots[TT_ROLLOUT_MAX_CANDS];
    uint8_t         clash_mark[TT_BOARD_FLAT_SIZE];
    uint16_t        tier_ids[TT_ROM_CARD_COUNT];
    uint16_t        tier_start[TT_SIM_NUM_TIERS];
    uint16_t        tier_count[TT_SIM_NUM_TIERS];
    uint8_t         dist_my[TT_BOARD_FLAT_SIZE];
    uint8_t         dist_en[TT_BOARD_FLAT_SIZE];
    uint16_t        bfs_q[TT_BOARD_FLAT_SIZE];
};

int32_t tt_ai_eval_nnue_board_reentrant(
    const uint8_t        *board,
    const HandCardInfo_t  hand[TT_HAND_CARD_COUNT],
    const DeckSummary_t  *deck_info,
    uint8_t               turn_left,
    uint8_t               my_sp,
    uint8_t               enemy_sp,
    uint32_t              used_hand_mask,
    uint8_t              *dist_my,
    uint8_t              *dist_en,
    uint16_t             *bfs_q
);

#ifdef TT_DEFINE_ROLLOUT_OPS

static const int8_t s_tt_sim_dr8[8] = { -1, -1, -1,  0, 0,  1, 1, 1 };
static const int8_t s_tt_sim_dc8[8] = { -1,  0,  1, -1, 1, -1, 0, 1 };
static const int8_t s_tt_sim_dr4[4] = { -1,  1,  0,  0 };
static const int8_t s_tt_sim_dc4[4] = {  0,  0, -1,  1 };
static const uint8_t s_tt_sim_sp_ok_cell[6] = { 0u, 1u, 1u, 0u, 1u, 0u };

static inline int32_t tt_sim_min_i32(int32_t a, int32_t b) {
    return (a < b) ? a : b;
}

static inline int32_t tt_sim_max_i32(int32_t a, int32_t b) {
    return (a > b) ? a : b;
}

static inline int32_t tt_sim_abs_i32(int32_t v) {
    return (v < 0) ? -v : v;
}

static inline uint16_t tt_sim_cell_adj_bits(uint8_t cell) {
    switch (cell) {
        case CELL_MY_NORMAL:     return 0x0001u;
        case CELL_MY_SPECIAL:    return 0x0011u;
        case CELL_ENEMY_NORMAL:  return 0x0100u;
        case CELL_ENEMY_SPECIAL: return 0x1100u;
        default:                 return 0x0000u;
    }
}

static void tt_sim_set_cell_raw(
    TT_SimBoard_t *b,
    int32_t idx,
    uint8_t new_cell,
    bool track_unact_sp
) {
    uint8_t old_cell = b->cells[idx];
    int32_t r, c, k;
    int32_t old_bits, new_bits, adj_delta, fill_delta, wall_delta;
    uint32_t adj_changed;

    if (old_cell == new_cell) {
        return;
    }

    r = idx / TT_BOARD_MAX_SIZE;
    c = idx % TT_BOARD_MAX_SIZE;

    if (old_cell == (uint8_t)CELL_EMPTY) {
        b->empty_cells--;
    } else if (old_cell == (uint8_t)CELL_MY_NORMAL || old_cell == (uint8_t)CELL_MY_SPECIAL) {
        b->my_tiles--;
        b->my_sum_r -= r;
        b->my_sum_c -= c;
        if (b->my_tiles == 0u) {
            b->has_my = 0u;
        }
    } else if (old_cell == (uint8_t)CELL_ENEMY_NORMAL || old_cell == (uint8_t)CELL_ENEMY_SPECIAL) {
        b->en_tiles--;
        b->en_sum_r -= r;
        b->en_sum_c -= c;
        if (b->en_tiles == 0u) {
            b->has_en = 0u;
        }
    }

    b->cells[idx] = new_cell;
    {
        uint32_t bit = UINT32_C(1) << c;
        if (new_cell == (uint8_t)CELL_EMPTY) {
            b->empty_rows[r] |= bit;
        } else {
            b->empty_rows[r] &= ~bit;
        }
        if (s_tt_sim_sp_ok_cell[new_cell]) {
            b->spok_rows[r] |= bit;
        } else {
            b->spok_rows[r] &= ~bit;
        }
    }

    if (new_cell == (uint8_t)CELL_EMPTY) {
        b->empty_cells++;
    } else if (new_cell == (uint8_t)CELL_MY_NORMAL || new_cell == (uint8_t)CELL_MY_SPECIAL) {
        b->my_tiles++;
        b->my_sum_r += r;
        b->my_sum_c += c;
        b->has_my = 1u;
        if ((int8_t)r < b->my_min_r) b->my_min_r = (int8_t)r;
        if ((int8_t)r > b->my_max_r) b->my_max_r = (int8_t)r;
        if ((int8_t)c < b->my_min_c) b->my_min_c = (int8_t)c;
        if ((int8_t)c > b->my_max_c) b->my_max_c = (int8_t)c;
        if (new_cell == (uint8_t)CELL_MY_SPECIAL) {
            b->has_my_sp = 1u;
            if ((int8_t)r < b->my_sp_min_r) b->my_sp_min_r = (int8_t)r;
            if ((int8_t)r > b->my_sp_max_r) b->my_sp_max_r = (int8_t)r;
            if ((int8_t)c < b->my_sp_min_c) b->my_sp_min_c = (int8_t)c;
            if ((int8_t)c > b->my_sp_max_c) b->my_sp_max_c = (int8_t)c;
            if (track_unact_sp && b->my_unact_cnt < TT_SIM_MAX_UNACT_SP) {
                b->my_unact_sp[b->my_unact_cnt++] = (uint16_t)idx;
            }
        }
    } else if (new_cell == (uint8_t)CELL_ENEMY_NORMAL || new_cell == (uint8_t)CELL_ENEMY_SPECIAL) {
        b->en_tiles++;
        b->en_sum_r += r;
        b->en_sum_c += c;
        b->has_en = 1u;
        if ((int8_t)r < b->en_min_r) b->en_min_r = (int8_t)r;
        if ((int8_t)r > b->en_max_r) b->en_max_r = (int8_t)r;
        if ((int8_t)c < b->en_min_c) b->en_min_c = (int8_t)c;
        if ((int8_t)c > b->en_max_c) b->en_max_c = (int8_t)c;
        if (new_cell == (uint8_t)CELL_ENEMY_SPECIAL) {
            b->has_en_sp = 1u;
            if ((int8_t)r < b->en_sp_min_r) b->en_sp_min_r = (int8_t)r;
            if ((int8_t)r > b->en_sp_max_r) b->en_sp_max_r = (int8_t)r;
            if ((int8_t)c < b->en_sp_min_c) b->en_sp_min_c = (int8_t)c;
            if ((int8_t)c > b->en_sp_max_c) b->en_sp_max_c = (int8_t)c;
            if (track_unact_sp && b->en_unact_cnt < TT_SIM_MAX_UNACT_SP) {
                b->en_unact_sp[b->en_unact_cnt++] = (uint16_t)idx;
            }
        }
    }

    old_bits = (int32_t)tt_sim_cell_adj_bits(old_cell);
    new_bits = (int32_t)tt_sim_cell_adj_bits(new_cell);
    adj_delta = new_bits - old_bits;
    adj_changed = (uint32_t)(old_bits ^ new_bits);
    fill_delta = ((new_cell != (uint8_t)CELL_EMPTY) ? 1 : 0) -
                 ((old_cell != (uint8_t)CELL_EMPTY) ? 1 : 0);
    wall_delta = ((new_cell == (uint8_t)CELL_WALL) ? 1 : 0) -
                 ((old_cell == (uint8_t)CELL_WALL) ? 1 : 0);

    for (k = 0; k < 8; ++k) {
        int32_t nr = r + s_tt_sim_dr8[k];
        int32_t nc = c + s_tt_sim_dc8[k];
        if (nr >= 0 && nr < TT_BOARD_MAX_SIZE && nc >= 0 && nc < TT_BOARD_MAX_SIZE) {
            int32_t nidx = nr * TT_BOARD_MAX_SIZE + nc;
            if (adj_delta != 0) {
                int32_t nib;
                uint32_t nbit = UINT32_C(1) << nc;
                b->adj_cnt[nidx] = (uint16_t)((int32_t)b->adj_cnt[nidx] + adj_delta);
                for (nib = 0; nib < 4; ++nib) {
                    if (((adj_changed >> (nib * 4)) & 0xFu) != 0u) {
                        if (((b->adj_cnt[nidx] >> (nib * 4)) & 0xFu) != 0u) {
                            b->adj_rows[nib][nr] |= nbit;
                        } else {
                            b->adj_rows[nib][nr] &= ~nbit;
                        }
                    }
                }
            }
            if (fill_delta != 0) {
                b->filled_8nb[nidx] = (uint8_t)((int32_t)b->filled_8nb[nidx] + fill_delta);
            }
        }
    }
    if (wall_delta != 0) {
        for (k = 0; k < 4; ++k) {
            int32_t nr = r + s_tt_sim_dr4[k];
            int32_t nc = c + s_tt_sim_dc4[k];
            if (nr >= 0 && nr < TT_BOARD_MAX_SIZE && nc >= 0 && nc < TT_BOARD_MAX_SIZE) {
                int32_t nidx = nr * TT_BOARD_MAX_SIZE + nc;
                b->wall_4nb[nidx] = (uint8_t)((int32_t)b->wall_4nb[nidx] + wall_delta);
            }
        }
    }
}

static uint8_t tt_sim_board_init_from_packet(
    TT_SimBoard_t *b,
    const TableturfStatePacket_t *state
) {
    int32_t r, c, idx;
    uint8_t en_act_cnt = 0u;

    memset(b, 0, sizeof(*b));
    memset(b->filled_8nb, 8u, sizeof(b->filled_8nb));
    memset(b->wall_4nb, 4u, sizeof(b->wall_4nb));
    b->my_min_r = TT_BOARD_MAX_SIZE;
    b->my_max_r = -1;
    b->my_min_c = TT_BOARD_MAX_SIZE;
    b->my_max_c = -1;
    b->my_sp_min_r = TT_BOARD_MAX_SIZE;
    b->my_sp_max_r = -1;
    b->my_sp_min_c = TT_BOARD_MAX_SIZE;
    b->my_sp_max_c = -1;
    b->en_min_r = TT_BOARD_MAX_SIZE;
    b->en_max_r = -1;
    b->en_min_c = TT_BOARD_MAX_SIZE;
    b->en_max_c = -1;
    b->en_sp_min_r = TT_BOARD_MAX_SIZE;
    b->en_sp_max_r = -1;
    b->en_sp_min_c = TT_BOARD_MAX_SIZE;
    b->en_sp_max_c = -1;

    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            uint8_t cell = state->board[r][c];
            if (cell != (uint8_t)CELL_WALL) {
                b->playable_cells++;
                tt_sim_set_cell_raw(b, r * TT_BOARD_MAX_SIZE + c, cell, false);
            }
        }
    }

    for (idx = 0; idx < TT_BOARD_FLAT_SIZE; ++idx) {
        uint8_t cell = b->cells[idx];
        if (cell == (uint8_t)CELL_MY_SPECIAL) {
            if (b->filled_8nb[idx] == 8u) {
                b->sp_act_bits[idx / TT_BOARD_MAX_SIZE] |= (UINT32_C(1) << (idx % TT_BOARD_MAX_SIZE));
            } else if (b->my_unact_cnt < TT_SIM_MAX_UNACT_SP) {
                b->my_unact_sp[b->my_unact_cnt++] = (uint16_t)idx;
            }
        } else if (cell == (uint8_t)CELL_ENEMY_SPECIAL) {
            if (b->filled_8nb[idx] == 8u) {
                b->sp_act_bits[idx / TT_BOARD_MAX_SIZE] |= (UINT32_C(1) << (idx % TT_BOARD_MAX_SIZE));
                en_act_cnt++;
            } else if (b->en_unact_cnt < TT_SIM_MAX_UNACT_SP) {
                b->en_unact_sp[b->en_unact_cnt++] = (uint16_t)idx;
            }
        }
    }
    return en_act_cnt;
}

static inline void tt_sim_build_single_rot_from_grid(
    const uint8_t grid[TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE],
    uint8_t rot,
    TT_SimCardRot_t *out
) {
    int32_t r, c;
    memset(out, 0, sizeof(*out));
    out->orig_rot = rot;
    out->min_r = TT_CARD_GRID_SIZE;
    out->max_r = -1;
    out->min_c = TT_CARD_GRID_SIZE;
    out->max_c = -1;

    for (r = 0; r < TT_CARD_GRID_SIZE; ++r) {
        for (c = 0; c < TT_CARD_GRID_SIZE; ++c) {
            uint8_t val = grid[r][c];
            int32_t rr = r;
            int32_t cc = c;
            uint8_t ci;
            if (val == (uint8_t)CARD_CELL_EMPTY || out->count >= TT_SIM_MAX_CARD_CELLS) {
                continue;
            }
            if (rot == 1u) {
                rr = c;
                cc = (TT_CARD_GRID_SIZE - 1) - r;
            } else if (rot == 2u) {
                rr = (TT_CARD_GRID_SIZE - 1) - r;
                cc = (TT_CARD_GRID_SIZE - 1) - c;
            } else if (rot == 3u) {
                rr = (TT_CARD_GRID_SIZE - 1) - c;
                cc = r;
            }
            ci = out->count++;
            out->d_idx[ci] = (uint8_t)(rr * TT_BOARD_MAX_SIZE + cc);
            out->rc_pack[ci] = (uint8_t)((rr << 3) | cc);
            if (val == (uint8_t)CARD_CELL_SPECIAL) {
                out->sp_mask |= (UINT32_C(1) << ci);
            }
            if ((int8_t)rr < out->min_r) out->min_r = (int8_t)rr;
            if ((int8_t)rr > out->max_r) out->max_r = (int8_t)rr;
            if ((int8_t)cc < out->min_c) out->min_c = (int8_t)cc;
            if ((int8_t)cc > out->max_c) out->max_c = (int8_t)cc;
        }
    }
    if (out->count > 0u) {
        uint8_t ci;
        out->height = (uint8_t)(out->max_r - out->min_r + 1);
        for (ci = 0u; ci < out->count; ++ci) {
            int32_t rr = (int32_t)(out->rc_pack[ci] >> 3) - out->min_r;
            int32_t cc = (int32_t)(out->rc_pack[ci] & 7u) - out->min_c;
            out->row_bits[rr] = (uint8_t)(out->row_bits[rr] | (1u << cc));
        }
    }
}

static void tt_sim_build_card_from_grid(
    const uint8_t grid[TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE],
    uint8_t sp_cost,
    uint16_t card_number,
    bool valid,
    TT_SimCard_t *out
) {
    uint8_t norm_grids[4][TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE];
    int32_t rot;
    uint8_t unique_cnt = 0u;

    memset(out, 0, sizeof(*out));
    if (!valid) {
        return;
    }
    memset(norm_grids, 0, sizeof(norm_grids));

    for (rot = 0; rot < 4; ++rot) {
        TT_SimCardRot_t tmp;
        uint8_t ci;
        int32_t prev;
        bool is_dup = false;

        tt_sim_build_single_rot_from_grid(grid, (uint8_t)rot, &tmp);
        if (tmp.count == 0u) {
            continue;
        }
        if (rot == 0) {
            int32_t h = (int32_t)tmp.max_r - (int32_t)tmp.min_r + 1;
            int32_t w = (int32_t)tmp.max_c - (int32_t)tmp.min_c + 1;
            out->cell_count = tmp.count;
            out->reach = (uint8_t)((h > w) ? h : w);
            out->has_sp = (tmp.sp_mask != 0u) ? 1u : 0u;
        }

        for (ci = 0u; ci < tmp.count; ++ci) {
            int32_t rr = ((int32_t)(tmp.rc_pack[ci] >> 3)) - tmp.min_r;
            int32_t cc = ((int32_t)(tmp.rc_pack[ci] & 7u)) - tmp.min_c;
            norm_grids[unique_cnt][rr][cc] = ((tmp.sp_mask & (UINT32_C(1) << ci)) != 0u) ? 2u : 1u;
        }

        for (prev = 0; prev < (int32_t)unique_cnt; ++prev) {
            if (out->rots[prev].count == tmp.count &&
                memcmp(norm_grids[unique_cnt], norm_grids[prev], sizeof(norm_grids[0])) == 0) {
                is_dup = true;
                break;
            }
        }
        if (!is_dup) {
            out->rots[unique_cnt++] = tmp;
        } else {
            memset(norm_grids[unique_cnt], 0, sizeof(norm_grids[0]));
        }
    }

    out->valid = (unique_cnt > 0u) ? 1u : 0u;
    out->sp_cost = sp_cost;
    out->rot_count = unique_cnt;
    out->card_number = card_number;
}

static inline void tt_sim_card_from_hand(
    const HandCardInfo_t *hc,
    TT_SimCard_t *out
) {
    if (hc == NULL || hc->valid == 0u) {
        memset(out, 0, sizeof(*out));
        return;
    }
    tt_sim_build_card_from_grid(hc->grid, hc->sp_cost, 0u, true, out);
}

static inline void tt_sim_card_from_rom(
    const TT_RomCard_t *rc,
    TT_SimCard_t *out
) {
    uint8_t g[TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE];
    int32_t r, c;
    if (rc == NULL) {
        memset(out, 0, sizeof(*out));
        return;
    }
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
    tt_sim_build_card_from_grid(
        (const uint8_t (*)[TT_CARD_GRID_SIZE])g, rc->sp_cost, rc->card_number, true, out
    );
}

static inline bool tt_sim_is_placement_valid(
    const TT_SimBoard_t *b,
    const TT_SimCardRot_t *rot,
    int32_t r0,
    int32_t c0,
    bool use_sp,
    bool for_enemy
) {
    int32_t base;
    uint32_t adj_u = 0u;
    uint32_t req_mask;
    uint8_t ci;

    if (rot == NULL || rot->count == 0u) {
        return false;
    }
    if ((r0 + rot->min_r) < 0 || (r0 + rot->max_r) >= TT_BOARD_MAX_SIZE ||
        (c0 + rot->min_c) < 0 || (c0 + rot->max_c) >= TT_BOARD_MAX_SIZE) {
        return false;
    }

    base = r0 * TT_BOARD_MAX_SIZE + c0;
    if (!use_sp) {
        req_mask = for_enemy ? 0x0F00u : 0x000Fu;
        for (ci = 0u; ci < rot->count; ++ci) {
            int32_t idx = base + (int32_t)rot->d_idx[ci];
            if (b->cells[idx] != (uint8_t)CELL_EMPTY) {
                return false;
            }
            adj_u |= (uint32_t)b->adj_cnt[idx];
        }
    } else {
        req_mask = for_enemy ? 0xF000u : 0x00F0u;
        for (ci = 0u; ci < rot->count; ++ci) {
            int32_t idx = base + (int32_t)rot->d_idx[ci];
            if (!s_tt_sim_sp_ok_cell[b->cells[idx]]) {
                return false;
            }
            adj_u |= (uint32_t)b->adj_cnt[idx];
        }
    }
    return (adj_u & req_mask) != 0u;
}

static inline int32_t tt_sim_count_legal_capped(
    const TT_SimBoard_t *b,
    const TT_SimCard_t *card,
    bool use_sp,
    bool for_enemy,
    int32_t cap
) {
    int32_t found = 0;
    int32_t rot_i;
    int32_t terr_min_r, terr_max_r, terr_min_c, terr_max_c;

    if (card == NULL || !card->valid) {
        return 0;
    }
    if (!use_sp) {
        if (for_enemy ? !b->has_en : !b->has_my) return 0;
        terr_min_r = (for_enemy ? b->en_min_r : b->my_min_r) - 1;
        terr_max_r = (for_enemy ? b->en_max_r : b->my_max_r) + 1;
        terr_min_c = (for_enemy ? b->en_min_c : b->my_min_c) - 1;
        terr_max_c = (for_enemy ? b->en_max_c : b->my_max_c) + 1;
    } else {
        if (for_enemy ? !b->has_en_sp : !b->has_my_sp) return 0;
        terr_min_r = (for_enemy ? b->en_sp_min_r : b->my_sp_min_r) - 1;
        terr_max_r = (for_enemy ? b->en_sp_max_r : b->my_sp_max_r) + 1;
        terr_min_c = (for_enemy ? b->en_sp_min_c : b->my_sp_min_c) - 1;
        terr_max_c = (for_enemy ? b->en_sp_max_c : b->my_sp_max_c) + 1;
    }

    for (rot_i = 0; rot_i < (int32_t)card->rot_count; ++rot_i) {
        const TT_SimCardRot_t *rot = &card->rots[rot_i];
        int32_t r0_min = tt_sim_max_i32(-rot->min_r, terr_min_r - rot->max_r);
        int32_t r0_max = tt_sim_min_i32((TT_BOARD_MAX_SIZE - 1) - rot->max_r, terr_max_r - rot->min_r);
        int32_t c0_min = tt_sim_max_i32(-rot->min_c, terr_min_c - rot->max_c);
        int32_t c0_max = tt_sim_min_i32((TT_BOARD_MAX_SIZE - 1) - rot->max_c, terr_max_c - rot->min_c);
        uint32_t col_mask = tt_bb_range_mask(c0_min + rot->min_c, c0_max + rot->min_c);
        const uint32_t *ok_rows = use_sp ? b->spok_rows : b->empty_rows;
        const uint32_t *any_rows = b->adj_rows[use_sp ? (for_enemy ? TT_SIM_ADJ_EN_SP : TT_SIM_ADJ_MY_SP)
                                                      : (for_enemy ? TT_SIM_ADJ_EN : TT_SIM_ADJ_MY)];
        int32_t r0;
        if (col_mask == 0u) {
            continue;
        }
        for (r0 = r0_min; r0 <= r0_max; ++r0) {
            uint32_t legal = tt_bb_fit_cols(
                rot->row_bits, rot->height, ok_rows, any_rows, r0 + rot->min_r
            ) & col_mask;
            found += tt_bb_popcount32(legal);
            if (found >= cap) {
                return cap;
            }
        }
    }
    return found;
}

static void tt_sim_resolve_simultaneous(
    TT_SimBoard_t *b,
    uint8_t clash_mark[TT_BOARD_FLAT_SIZE],
    const TT_SimCardRot_t *my_rot,
    int32_t my_r0,
    int32_t my_c0,
    bool my_use_sp,
    uint8_t my_sp_cost,
    uint8_t *io_my_sp,
    const TT_SimCardRot_t *en_rot,
    int32_t en_r0,
    int32_t en_c0,
    bool en_use_sp,
    uint8_t en_sp_cost,
    uint8_t *io_en_sp
) {
    uint8_t ci;
    uint16_t i;
    int32_t my_base = 0;

    /* 1. Deduct SP attack costs / award +1 SP for Pass BEFORE scanning newly activated SP tiles */
    if (my_rot == NULL) {
        if (*io_my_sp < 30u) {
            (*io_my_sp)++;
        }
    } else if (my_use_sp) {
        *io_my_sp = (*io_my_sp >= my_sp_cost) ? (uint8_t)(*io_my_sp - my_sp_cost) : 0u;
    }

    if (en_rot == NULL) {
        if (*io_en_sp < 30u) {
            (*io_en_sp)++;
        }
    } else if (en_use_sp) {
        *io_en_sp = (*io_en_sp >= en_sp_cost) ? (uint8_t)(*io_en_sp - en_sp_cost) : 0u;
    }

    /* 2. Mark MY card cells into sparse clash_mark */
    if (my_rot != NULL) {
        my_base = my_r0 * TT_BOARD_MAX_SIZE + my_c0;
        for (ci = 0u; ci < my_rot->count; ++ci) {
            int32_t idx = my_base + (int32_t)my_rot->d_idx[ci];
            clash_mark[idx] = ((my_rot->sp_mask & (UINT32_C(1) << ci)) != 0u) ? 2u : 1u;
        }
    }

    /* 3. Apply ENEMY cells and resolve overlaps in O(en_count) */
    if (en_rot != NULL) {
        int32_t en_base = en_r0 * TT_BOARD_MAX_SIZE + en_c0;
        uint8_t my_cnt = (my_rot != NULL) ? my_rot->count : 99u;
        uint8_t en_cnt = en_rot->count;
        for (ci = 0u; ci < en_rot->count; ++ci) {
            int32_t eidx = en_base + (int32_t)en_rot->d_idx[ci];
            bool en_tile_sp = ((en_rot->sp_mask & (UINT32_C(1) << ci)) != 0u);
            uint8_t cm = clash_mark[eidx];
            uint8_t resolved;
            if (cm == 0u) {
                resolved = en_tile_sp ? (uint8_t)CELL_ENEMY_SPECIAL : (uint8_t)CELL_ENEMY_NORMAL;
            } else {
                bool my_tile_sp = (cm == 2u);
                clash_mark[eidx] = 0u;
                if (my_tile_sp && en_tile_sp) {
                    resolved = (uint8_t)CELL_WALL;
                } else if (my_tile_sp) {
                    resolved = (uint8_t)CELL_MY_SPECIAL;
                } else if (en_tile_sp) {
                    resolved = (uint8_t)CELL_ENEMY_SPECIAL;
                } else if (my_use_sp && !en_use_sp) {
                    resolved = (uint8_t)CELL_MY_NORMAL;
                } else if (en_use_sp && !my_use_sp) {
                    resolved = (uint8_t)CELL_ENEMY_NORMAL;
                } else if (my_cnt < en_cnt) {
                    resolved = (uint8_t)CELL_MY_NORMAL;
                } else if (en_cnt < my_cnt) {
                    resolved = (uint8_t)CELL_ENEMY_NORMAL;
                } else {
                    resolved = (uint8_t)CELL_WALL;
                }
            }
            tt_sim_set_cell_raw(b, eidx, resolved, true);
        }
    }

    /* 4. Apply non-overlapping MY cells and clear remaining clash_mark entries */
    if (my_rot != NULL) {
        for (ci = 0u; ci < my_rot->count; ++ci) {
            int32_t idx = my_base + (int32_t)my_rot->d_idx[ci];
            uint8_t cm = clash_mark[idx];
            if (cm != 0u) {
                uint8_t my_tile = (cm == 2u) ? (uint8_t)CELL_MY_SPECIAL : (uint8_t)CELL_MY_NORMAL;
                clash_mark[idx] = 0u;
                tt_sim_set_cell_raw(b, idx, my_tile, true);
            }
        }
    }

    /* 5. Scan unactivated special tiles and award +1 SP once per coordinate */
    i = 0u;
    while (i < b->my_unact_cnt) {
        uint16_t sp_idx = b->my_unact_sp[i];
        if (b->filled_8nb[sp_idx] == 8u) {
            int32_t sr = (int32_t)sp_idx / TT_BOARD_MAX_SIZE;
            uint32_t bit = UINT32_C(1) << ((int32_t)sp_idx % TT_BOARD_MAX_SIZE);
            if ((b->sp_act_bits[sr] & bit) == 0u) {
                b->sp_act_bits[sr] |= bit;
                if (*io_my_sp < 30u) {
                    (*io_my_sp)++;
                }
            }
            b->my_unact_sp[i] = b->my_unact_sp[--b->my_unact_cnt];
        } else {
            i++;
        }
    }

    i = 0u;
    while (i < b->en_unact_cnt) {
        uint16_t sp_idx = b->en_unact_sp[i];
        if (b->filled_8nb[sp_idx] == 8u) {
            int32_t sr = (int32_t)sp_idx / TT_BOARD_MAX_SIZE;
            uint32_t bit = UINT32_C(1) << ((int32_t)sp_idx % TT_BOARD_MAX_SIZE);
            if ((b->sp_act_bits[sr] & bit) == 0u) {
                b->sp_act_bits[sr] |= bit;
                if (*io_en_sp < 30u) {
                    (*io_en_sp)++;
                }
            }
            b->en_unact_sp[i] = b->en_unact_sp[--b->en_unact_cnt];
        } else {
            i++;
        }
    }
}

static void tt_sim_pick_fast_1ply(
    const TT_SimBoard_t *b,
    bool for_enemy,
    const TT_SimCard_t *hand_cards[TT_HAND_CARD_COUNT],
    uint8_t my_sp,
    uint8_t opp_sp,
    uint8_t turn_left,
    uint8_t ai_style,
    TT_SimMove_t *out_move,
    TT_RolloutProfileCounters_t *profile
) {
    bool is_compact = (b->playable_cells >= 64u && b->playable_cells <= 145u);
    bool has_self = for_enemy ? (b->has_en != 0u) : (b->has_my != 0u);
    bool has_self_sp = for_enemy ? (b->has_en_sp != 0u) : (b->has_my_sp != 0u);
    bool has_opp = for_enemy ? (b->has_my != 0u) : (b->has_en != 0u);
    int32_t opp_cr = has_opp
                         ? ((for_enemy ? b->my_sum_r : b->en_sum_r) /
                            (int32_t)(for_enemy ? b->my_tiles : b->en_tiles))
                         : (TT_BOARD_MAX_SIZE / 2);
    int32_t opp_cc = has_opp
                         ? ((for_enemy ? b->my_sum_c : b->en_sum_c) /
                            (int32_t)(for_enemy ? b->my_tiles : b->en_tiles))
                         : (TT_BOARD_MAX_SIZE / 2);
    uint8_t opp_norm_t = for_enemy ? (uint8_t)CELL_MY_NORMAL : (uint8_t)CELL_ENEMY_NORMAL;
    uint8_t self_norm_t = for_enemy ? (uint8_t)CELL_ENEMY_NORMAL : (uint8_t)CELL_MY_NORMAL;
    const uint32_t *self_adj_rows = b->adj_rows[for_enemy ? TT_SIM_ADJ_EN : TT_SIM_ADJ_MY];
    const uint32_t *self_sp_adj_rows = b->adj_rows[for_enemy ? TT_SIM_ADJ_EN_SP : TT_SIM_ADJ_MY_SP];
    const uint32_t *opp_adj_rows = b->adj_rows[for_enemy ? TT_SIM_ADJ_MY : TT_SIM_ADJ_EN];

    const uint16_t *self_unact = for_enemy ? b->en_unact_sp : b->my_unact_sp;
    uint16_t self_unact_cnt = for_enemy ? b->en_unact_cnt : b->my_unact_cnt;
    const uint16_t *opp_unact = for_enemy ? b->my_unact_sp : b->en_unact_sp;
    uint16_t opp_unact_cnt = for_enemy ? b->my_unact_cnt : b->en_unact_cnt;

    int32_t terr_min_r = (for_enemy ? b->en_min_r : b->my_min_r) - 1;
    int32_t terr_max_r = (for_enemy ? b->en_max_r : b->my_max_r) + 1;
    int32_t terr_min_c = (for_enemy ? b->en_min_c : b->my_min_c) - 1;
    int32_t terr_max_c = (for_enemy ? b->en_max_c : b->my_max_c) + 1;
    int32_t sp_terr_min_r = (for_enemy ? b->en_sp_min_r : b->my_sp_min_r) - 1;
    int32_t sp_terr_max_r = (for_enemy ? b->en_sp_max_r : b->my_sp_max_r) + 1;
    int32_t sp_terr_min_c = (for_enemy ? b->en_sp_min_c : b->my_sp_min_c) - 1;
    int32_t sp_terr_max_c = (for_enemy ? b->en_sp_max_c : b->my_sp_max_c) + 1;

    int32_t w_sp_gain = 0;
    int32_t w_near_sp = 0;
    int32_t w_adv = 0;
    int32_t w_big = 0;
    int32_t w_wall_nm = (turn_left == 1u) ? 0 : ((turn_left <= 3u) ? 10 : 18);
    int32_t w_wall_sp = (turn_left == 1u) ? 0 : ((turn_left <= 3u) ? 5 : 10);
    int32_t w_opp_ow = (turn_left == 1u) ? 200 : ((turn_left == 2u) ? 210 : 230);
    int32_t w_self_ow = (turn_left == 1u) ? 0 : 15;
    int32_t sp_unit_pen = 0;
    int32_t slot_nm_cnt[TT_HAND_CARD_COUNT] = { 0, 0, 0, 0 };

    bool found_best = false;
    int32_t best_score = -2147483647;
    TT_SimMove_t best_move;
    int32_t s;

    memset(&best_move, 0, sizeof(best_move));
    best_move.action_type = (uint8_t)AI_ACTION_PASS;

    if (turn_left >= 2u) {
        w_sp_gain = (ai_style == (uint8_t)AI_NPC_STYLE_ACCUMULATE_SPECIAL) ? 520 : 420;
        w_near_sp = (ai_style == (uint8_t)AI_NPC_STYLE_ACCUMULATE_SPECIAL) ? 75 : 55;
    }
    if (turn_left >= 9u) {
        w_adv = (ai_style == (uint8_t)AI_NPC_STYLE_AGGRESSIVE) ? 20 : 16;
        w_big = is_compact ? 12 : 24;
    } else if (turn_left >= 5u) {
        w_adv = (ai_style == (uint8_t)AI_NPC_STYLE_AGGRESSIVE) ? 12 : 9;
        w_big = is_compact ? 6 : 12;
    } else if (turn_left == 4u) {
        w_big = is_compact ? 6 : 12;
    }

    if (turn_left == 1u) {
        sp_unit_pen = 0;
    } else if (turn_left == 2u) {
        sp_unit_pen = 220;
    } else if (turn_left == 3u) {
        sp_unit_pen = 360;
    } else {
        sp_unit_pen = (ai_style == (uint8_t)AI_NPC_STYLE_ACCUMULATE_SPECIAL)
                          ? 620
                          : ((ai_style == (uint8_t)AI_NPC_STYLE_AGGRESSIVE) ? 460 : 520);
        if (turn_left >= 8u) {
            sp_unit_pen += 120;
        }
    }

    if (has_self) {
        for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
            const TT_SimCard_t *card = hand_cards[s];
            int32_t rot_i;
            bool can_sp;
            if (card == NULL || !card->valid) {
                continue;
            }
            can_sp = (has_self_sp && card->sp_cost > 0u && my_sp >= card->sp_cost);

            /* 1. Normal placements */
            for (rot_i = 0; rot_i < (int32_t)card->rot_count; ++rot_i) {
                const TT_SimCardRot_t *rot = &card->rots[rot_i];
                int32_t r0_min = tt_sim_max_i32(-rot->min_r, terr_min_r - rot->max_r);
                int32_t r0_max = tt_sim_min_i32((TT_BOARD_MAX_SIZE - 1) - rot->max_r, terr_max_r - rot->min_r);
                int32_t c0_min = tt_sim_max_i32(-rot->min_c, terr_min_c - rot->max_c);
                int32_t c0_max = tt_sim_min_i32((TT_BOARD_MAX_SIZE - 1) - rot->max_c, terr_max_c - rot->min_c);
                int32_t r0, c0;
                int32_t big_bonus = (int32_t)rot->count * w_big;
                uint32_t col_mask = tt_bb_range_mask(c0_min + rot->min_c, c0_max + rot->min_c);
                int32_t clash_unit = (rot->count >= 12u && turn_left >= 7u) ? -10 : 18;

                for (r0 = r0_min; r0 <= r0_max && col_mask != 0u; ++r0) {
                    int32_t row_base = r0 * TT_BOARD_MAX_SIZE;
                    int32_t top = r0 + (int32_t)rot->min_r;
                    uint32_t legal = tt_bb_fit_cols(
                        rot->row_bits, rot->height, b->empty_rows, self_adj_rows, top
                    ) & col_mask;

                    if (profile != NULL) {
                        profile->normal_anchors_tested += (uint64_t)(c0_max - c0_min + 1);
                    }
                    while (legal != 0u) {
                        int32_t left = tt_bb_ctz32(legal);
                        int32_t base;
                        uint8_t ci;
                        int32_t wall_sc = 0;
                        int32_t clash_sc = 0;
                        int32_t min_dist = 99;
                        int32_t sum_dist = 0;
                        int32_t sp_sc = 0;
                        int32_t sc;

                        legal &= legal - 1u;
                        c0 = left - (int32_t)rot->min_c;
                        base = row_base + c0;
                        slot_nm_cnt[s]++;
                        if (profile != NULL) {
                            profile->normal_legal_moves++;
                        }

                        if (turn_left >= 5u) {
                            clash_sc = clash_unit * tt_bb_overlap_count(
                                rot->row_bits, rot->height, opp_adj_rows, top, left
                            );
                        }
                        if (w_wall_nm > 0 || w_adv > 0) {
                            for (ci = 0u; ci < rot->count; ++ci) {
                                int32_t idx = base + (int32_t)rot->d_idx[ci];
                                if (w_wall_nm > 0) {
                                    wall_sc += (int32_t)b->wall_4nb[idx] * w_wall_nm;
                                }
                                if (w_adv > 0) {
                                    int32_t cr = r0 + (int32_t)(rot->rc_pack[ci] >> 3);
                                    int32_t cc = c0 + (int32_t)(rot->rc_pack[ci] & 7u);
                                    int32_t d = tt_sim_abs_i32(cr - opp_cr) + tt_sim_abs_i32(cc - opp_cc);
                                    sum_dist += d;
                                    if (d < min_dist) {
                                        min_dist = d;
                                    }
                                }
                            }
                        }

                        if (turn_left >= 2u) {
                            uint16_t u;
                            int32_t card_r0 = r0 + (int32_t)rot->min_r;
                            int32_t card_r1 = r0 + (int32_t)rot->max_r;
                            int32_t card_c0 = c0 + (int32_t)rot->min_c;
                            int32_t card_c1 = c0 + (int32_t)rot->max_c;

                            for (u = 0u; u < self_unact_cnt; ++u) {
                                uint16_t sp_idx = self_unact[u];
                                int32_t sr = (int32_t)sp_idx / TT_BOARD_MAX_SIZE;
                                int32_t sc_col = (int32_t)sp_idx % TT_BOARD_MAX_SIZE;
                                uint8_t hits = 0u;
                                uint8_t fb, fa;
                                if (sr < card_r0 - 1 || sr > card_r1 + 1 ||
                                    sc_col < card_c0 - 1 || sc_col > card_c1 + 1) {
                                    continue;
                                }
                                hits = (uint8_t)tt_bb_hits_around(
                                    rot->row_bits, rot->height, top, left, sr, sc_col, NULL
                                );
                                if (hits > 0u) {
                                    fb = b->filled_8nb[sp_idx];
                                    fa = (uint8_t)(fb + hits);
                                    if (fa >= 8u) {
                                        sp_sc += w_sp_gain;
                                    } else if (fa == 7u) {
                                        sp_sc += w_near_sp * 2;
                                    } else if (fa >= 5u) {
                                        sp_sc += w_near_sp;
                                    }
                                }
                            }

                            for (u = 0u; u < opp_unact_cnt; ++u) {
                                uint16_t sp_idx = opp_unact[u];
                                int32_t sr = (int32_t)sp_idx / TT_BOARD_MAX_SIZE;
                                int32_t sc_col = (int32_t)sp_idx % TT_BOARD_MAX_SIZE;
                                uint8_t hits = 0u;
                                uint8_t fb, fa;
                                if (sr < card_r0 - 1 || sr > card_r1 + 1 ||
                                    sc_col < card_c0 - 1 || sc_col > card_c1 + 1) {
                                    continue;
                                }
                                hits = (uint8_t)tt_bb_hits_around(
                                    rot->row_bits, rot->height, top, left, sr, sc_col, NULL
                                );
                                if (hits > 0u) {
                                    fb = b->filled_8nb[sp_idx];
                                    fa = (uint8_t)(fb + hits);
                                    if (fa >= 8u) {
                                        sp_sc -= 260;
                                    } else if (fa == 7u) {
                                        sp_sc -= 65;
                                    } else if (fa >= 5u) {
                                        sp_sc -= 25;
                                    }
                                }
                            }
                        }

                        sc = (int32_t)rot->count * 100 + wall_sc + clash_sc + big_bonus + sp_sc;
                        if (w_adv > 0 && rot->count > 0u) {
                            int32_t avg_d = sum_dist / (int32_t)rot->count;
                            sc += ((26 - avg_d) * w_adv) + ((26 - min_dist) * w_adv) / 2;
                        }
                        if (turn_left >= 2u && turn_left <= 4u && opp_sp >= 3u && has_opp) {
                            /* Mildly favor compact fill / wall contact in endgame */
                            sc += wall_sc / 4;
                        }

                        if (!found_best || sc > best_score) {
                            found_best = true;
                            best_score = sc;
                            best_move.action_type = (uint8_t)AI_ACTION_PLACE;
                            best_move.hand_slot = (uint8_t)s;
                            best_move.rot_idx = (uint8_t)rot_i;
                            best_move.use_sp = 0u;
                            best_move.r0 = (int8_t)r0;
                            best_move.c0 = (int8_t)c0;
                        }
                    }
                }
            }

            /* 2. Special Attack placements */
            if (can_sp) {
                int32_t eff_pen;
                if (turn_left == 2u && my_sp >= (uint8_t)(card->sp_cost + 2u)) {
                    eff_pen = 80 * (int32_t)card->sp_cost;
                } else {
                    eff_pen = sp_unit_pen * (int32_t)card->sp_cost;
                }
                for (rot_i = 0; rot_i < (int32_t)card->rot_count; ++rot_i) {
                    const TT_SimCardRot_t *rot = &card->rots[rot_i];
                    int32_t r0_min = tt_sim_max_i32(-rot->min_r, sp_terr_min_r - rot->max_r);
                    int32_t r0_max = tt_sim_min_i32((TT_BOARD_MAX_SIZE - 1) - rot->max_r, sp_terr_max_r - rot->min_r);
                    int32_t c0_min = tt_sim_max_i32(-rot->min_c, sp_terr_min_c - rot->max_c);
                    int32_t c0_max = tt_sim_min_i32((TT_BOARD_MAX_SIZE - 1) - rot->max_c, sp_terr_max_c - rot->min_c);
                    int32_t r0, c0;
                    uint32_t col_mask = tt_bb_range_mask(c0_min + rot->min_c, c0_max + rot->min_c);

                    for (r0 = r0_min; r0 <= r0_max && col_mask != 0u; ++r0) {
                        int32_t row_base = r0 * TT_BOARD_MAX_SIZE;
                        int32_t top = r0 + (int32_t)rot->min_r;
                        uint32_t legal = tt_bb_fit_cols(
                            rot->row_bits, rot->height, b->spok_rows, self_sp_adj_rows, top
                        ) & col_mask;

                        if (profile != NULL) {
                            profile->sp_anchors_tested += (uint64_t)(c0_max - c0_min + 1);
                        }
                        while (legal != 0u) {
                            int32_t left = tt_bb_ctz32(legal);
                            int32_t base;
                            uint8_t ci;
                            int32_t emp_cnt = 0;
                            int32_t opp_ow = 0;
                            int32_t self_ow = 0;
                            int32_t wall_sc = 0;
                            int32_t sp_sc = 0;
                            int32_t sc;

                            legal &= legal - 1u;
                            c0 = left - (int32_t)rot->min_c;
                            base = row_base + c0;
                            if (profile != NULL) {
                                profile->sp_legal_moves++;
                            }

                            for (ci = 0u; ci < rot->count; ++ci) {
                                int32_t idx = base + (int32_t)rot->d_idx[ci];
                                uint8_t cell = b->cells[idx];
                                if (cell == (uint8_t)CELL_EMPTY) {
                                    emp_cnt++;
                                } else if (cell == opp_norm_t) {
                                    opp_ow++;
                                } else if (cell == self_norm_t) {
                                    self_ow++;
                                }
                                if (w_wall_sp > 0) {
                                    wall_sc += (int32_t)b->wall_4nb[idx] * w_wall_sp;
                                }
                            }

                            if (turn_left >= 2u && emp_cnt > 0) {
                                uint16_t u;
                                int32_t card_r0 = r0 + (int32_t)rot->min_r;
                                int32_t card_r1 = r0 + (int32_t)rot->max_r;
                                int32_t card_c0 = c0 + (int32_t)rot->min_c;
                                int32_t card_c1 = c0 + (int32_t)rot->max_c;
                                for (u = 0u; u < self_unact_cnt; ++u) {
                                    uint16_t sp_idx = self_unact[u];
                                    int32_t sr = (int32_t)sp_idx / TT_BOARD_MAX_SIZE;
                                    int32_t sc_col = (int32_t)sp_idx % TT_BOARD_MAX_SIZE;
                                    uint8_t hits;
                                    if (sr < card_r0 - 1 || sr > card_r1 + 1 ||
                                        sc_col < card_c0 - 1 || sc_col > card_c1 + 1) {
                                        continue;
                                    }
                                    hits = (uint8_t)tt_bb_hits_around(
                                        rot->row_bits, rot->height, top, left, sr, sc_col, b->empty_rows
                                    );
                                    if (hits > 0u) {
                                        uint8_t fa = (uint8_t)(b->filled_8nb[sp_idx] + hits);
                                        if (fa >= 8u) sp_sc += w_sp_gain;
                                        else if (fa == 7u) sp_sc += w_near_sp;
                                    }
                                }
                            }

                            sc = emp_cnt * 100 + opp_ow * w_opp_ow + (emp_cnt + opp_ow) * w_big / 2 +
                                 wall_sc + sp_sc - eff_pen - self_ow * w_self_ow;
                            if (turn_left >= 3u && opp_ow <= 2 && emp_cnt <= 3) {
                                sc -= 500;
                            }
                            if (!found_best || sc > best_score) {
                                found_best = true;
                                best_score = sc;
                                best_move.action_type = (uint8_t)AI_ACTION_PLACE;
                                best_move.hand_slot = (uint8_t)s;
                                best_move.rot_idx = (uint8_t)rot_i;
                                best_move.use_sp = 1u;
                                best_move.r0 = (int8_t)r0;
                                best_move.c0 = (int8_t)c0;
                            }
                        }
                    }
                }
            }
        }
    }

    /* 3. Strategic / Passive PASS decision */
    {
        bool check_active_pass = (turn_left >= 2u && my_sp < 30u &&
                                  (!found_best || best_score < ((turn_left <= 3u) ? 550 : 320)));
        if (!found_best || check_active_pass) {
            int32_t pass_sc = (turn_left >= 9u) ? -150 : ((turn_left >= 4u) ? 50 : 180);
            uint8_t sp_next = (my_sp < 30u) ? (uint8_t)(my_sp + 1u) : 30u;
            int32_t unlock_sc = 0;
            uint8_t best_disc = 0u;
            int32_t best_disc_val = -2147483647;

            if (has_self_sp && turn_left >= 2u) {
                for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
                    const TT_SimCard_t *card = hand_cards[s];
                    if (card != NULL && card->valid && card->sp_cost > 0u) {
                        if ((card->sp_cost == sp_next || (turn_left == 2u && card->sp_cost <= sp_next)) &&
                            card->cell_count >= 6u &&
                            tt_sim_count_legal_capped(b, card, true, for_enemy, 1) > 0) {
                            int32_t uval = 260 + (int32_t)card->cell_count * 30 - (int32_t)card->sp_cost * 60;
                            if (uval > unlock_sc) {
                                unlock_sc = uval;
                            }
                        }
                    }
                }
            }
            pass_sc += unlock_sc;

            if (!found_best || pass_sc > best_score) {
                for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
                    const TT_SimCard_t *card = hand_cards[s];
                    int32_t dval;
                    bool can_sp_next;
                    if (card == NULL || !card->valid) {
                        continue;
                    }
                    can_sp_next = (has_self_sp && card->sp_cost > 0u && card->sp_cost <= sp_next &&
                                   tt_sim_count_legal_capped(b, card, true, for_enemy, 1) > 0);
                    dval = (slot_nm_cnt[s] == 0 ? 1200 : -(slot_nm_cnt[s] * 120));
                    if (can_sp_next) {
                        dval -= 600 + (int32_t)card->cell_count * 35;
                    } else if (slot_nm_cnt[s] == 0) {
                        dval += (int32_t)card->cell_count * 25;
                    } else {
                        dval += -(int32_t)card->cell_count * 15;
                    }
                    if (dval > best_disc_val) {
                        best_disc_val = dval;
                        best_disc = (uint8_t)s;
                    }
                }
                best_move.action_type = (uint8_t)AI_ACTION_PASS;
                best_move.hand_slot = best_disc;
                best_move.rot_idx = 0u;
                best_move.use_sp = 0u;
                best_move.r0 = TT_PREVIEW_NONE;
                best_move.c0 = TT_PREVIEW_NONE;
            }
        }
    }

    *out_move = best_move;
}

#endif /* TT_DEFINE_ROLLOUT_OPS */

#ifdef __cplusplus
}
#endif

#endif /* TABLETURF_ROLLOUT_OPS_H */
