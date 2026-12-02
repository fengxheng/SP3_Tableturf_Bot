/**
 * @file tableturf_fsm.c
 * @brief Platform-independent two-stage visual closed-loop FSM & 2x2 cursor navigation (V2-04).
 */

#include "tableturf_fsm.h"
#include "tableturf_ai.h"

#include <string.h>

/* -------------------------------------------------------------------------- */
/* Internal Helpers                                                           */
/* -------------------------------------------------------------------------- */

static void tt_fsm_log(const Tableturf_FSM_t *fsm, const char *msg) {
    if (fsm != NULL && fsm->hal.on_log != NULL && msg != NULL) {
        fsm->hal.on_log(msg);
    }
}

static bool tt_slot_to_grid(int8_t slot, int8_t *out_r, int8_t *out_c) {
    if (slot < 0 || slot > 5) {
        return false;
    }
    *out_r = (int8_t)(slot / 2); /* 0,1->0; 2,3->1; 4,5->2 */
    *out_c = (int8_t)(slot % 2); /* 0,2,4->0; 1,3,5->1 */
    return true;
}

static void tt_push_dpad_steps(
    const Tableturf_HAL_t *hal,
    int32_t dr,
    int32_t dc,
    uint16_t hold_ms,
    uint16_t release_ms
) {
    int32_t i;
    if (hal == NULL || hal->push_btn == NULL) {
        return;
    }
    if (dc > 0) {
        for (i = 0; i < dc; ++i) {
            hal->push_btn(TT_BTN_NONE, TT_HAT_RIGHT, hold_ms, release_ms);
        }
    } else if (dc < 0) {
        for (i = 0; i < -dc; ++i) {
            hal->push_btn(TT_BTN_NONE, TT_HAT_LEFT, hold_ms, release_ms);
        }
    }

    if (dr > 0) {
        for (i = 0; i < dr; ++i) {
            hal->push_btn(TT_BTN_NONE, TT_HAT_DOWN, hold_ms, release_ms);
        }
    } else if (dr < 0) {
        for (i = 0; i < -dr; ++i) {
            hal->push_btn(TT_BTN_NONE, TT_HAT_UP, hold_ms, release_ms);
        }
    }
}

static void tt_push_dpad_interleaved(
    const Tableturf_HAL_t *hal,
    int32_t dr,
    int32_t dc,
    uint16_t hold_ms,
    uint16_t release_ms
) {
    int32_t abs_r = (dr < 0) ? -dr : dr;
    int32_t abs_c = (dc < 0) ? -dc : dc;
    uint8_t hat_r = (dr > 0) ? TT_HAT_DOWN : TT_HAT_UP;
    uint8_t hat_c = (dc > 0) ? TT_HAT_RIGHT : TT_HAT_LEFT;
    int32_t rem_r = abs_r;
    int32_t rem_c = abs_c;
    int32_t err = 0;

    if (hal == NULL || hal->push_btn == NULL) {
        return;
    }
    if (abs_r == 0 || abs_c == 0) {
        tt_push_dpad_steps(hal, dr, dc, hold_ms, release_ms);
        return;
    }

    /* Bresenham-style interleaving moves diagonally across Z/L-shaped maps (e.g. Thunder Point)
     * without slamming sideways into concave map cutout walls. */
    if (abs_r >= abs_c) {
        err = abs_r / 2;
        while (rem_r > 0 || rem_c > 0) {
            if (rem_r > 0) {
                hal->push_btn(TT_BTN_NONE, hat_r, hold_ms, release_ms);
                rem_r--;
                err -= abs_c;
            }
            if (rem_c > 0 && (err < 0 || rem_r == 0)) {
                hal->push_btn(TT_BTN_NONE, hat_c, hold_ms, release_ms);
                rem_c--;
                err += abs_r;
            }
        }
    } else {
        err = abs_c / 2;
        while (rem_r > 0 || rem_c > 0) {
            if (rem_c > 0) {
                hal->push_btn(TT_BTN_NONE, hat_c, hold_ms, release_ms);
                rem_c--;
                err -= abs_r;
            }
            if (rem_r > 0 && (err < 0 || rem_c == 0)) {
                hal->push_btn(TT_BTN_NONE, hat_r, hold_ms, release_ms);
                rem_r--;
                err += abs_c;
            }
        }
    }
}

static void tt_push_board_dpad(
    const Tableturf_HAL_t *hal,
    int32_t dr,
    int32_t dc,
    uint16_t hold_ms,
    uint16_t release_ms
) {
    int32_t abs_r = (dr < 0) ? -dr : dr;
    int32_t abs_c = (dc < 0) ? -dc : dc;
    if (abs_r >= 3 && abs_c >= 3) {
        tt_push_dpad_interleaved(hal, dr, dc, hold_ms, release_ms);
    } else {
        tt_push_dpad_steps(hal, dr, dc, hold_ms, release_ms);
    }
}

static void tt_clear_relocate_state(Tableturf_FSM_t *fsm, int8_t est_r, int8_t est_c) {
    uint32_t i;
    fsm->relocate_retries = 0u;
    fsm->est_anchor_row = est_r;
    fsm->est_anchor_col = est_c;
    for (i = 0u; i < TT_FSM_MAX_RELOCATE_HISTORY; ++i) {
        fsm->relocate_hist_r[i] = TT_PREVIEW_NONE;
        fsm->relocate_hist_c[i] = TT_PREVIEW_NONE;
    }
}

static void tt_clear_rejected_moves(Tableturf_FSM_t *fsm) {
    fsm->rejected_turn = 0u;
    fsm->rejected_count = 0u;
    memset(fsm->rejected_moves, 0, sizeof(fsm->rejected_moves));
}

static bool tt_is_move_rejected(const Tableturf_FSM_t *fsm, const AI_Decision_t *dec) {
    uint8_t i;
    if (fsm == NULL || dec == NULL || dec->action_type != (uint8_t)AI_ACTION_PLACE) {
        return false;
    }
    for (i = 0u; i < fsm->rejected_count && i < TT_FSM_MAX_REJECTED_MOVES; ++i) {
        const FSM_RejectedMove_t *rm = &fsm->rejected_moves[i];
        if (rm->card_slot == dec->card_slot &&
            rm->rotation == dec->rotation &&
            rm->use_sp == dec->use_sp &&
            rm->anchor_row == dec->anchor_row &&
            rm->anchor_col == dec->anchor_col) {
            return true;
        }
    }
    return false;
}

static void tt_record_rejected_move(
    Tableturf_FSM_t *fsm,
    uint8_t turn,
    const AI_Decision_t *dec
) {
    if (fsm == NULL || dec == NULL || dec->action_type != (uint8_t)AI_ACTION_PLACE) {
        return;
    }
    if (fsm->rejected_turn != turn) {
        tt_clear_rejected_moves(fsm);
        fsm->rejected_turn = turn;
    }
    if (tt_is_move_rejected(fsm, dec)) {
        return;
    }
    if (fsm->rejected_count < TT_FSM_MAX_REJECTED_MOVES) {
        FSM_RejectedMove_t *dst = &fsm->rejected_moves[fsm->rejected_count++];
        dst->card_slot = dec->card_slot;
        dst->rotation = dec->rotation;
        dst->use_sp = dec->use_sp;
        dst->reserved = 0u;
        dst->anchor_row = dec->anchor_row;
        dst->anchor_col = dec->anchor_col;
        dst->pad[0] = 0u;
        dst->pad[1] = 0u;
    }
}

static AI_Decision_t tt_select_decision_with_blacklist(
    Tableturf_FSM_t *fsm,
    const TableturfStatePacket_t *state,
    const AI_Decision_t *precomputed_moves,
    int32_t precomputed_count
) {
    AI_Decision_t best;
    AI_Decision_t top[16];
    AI_Decision_t pass_dec;
    int32_t n;
    int32_t i;
    uint8_t best_slot = 0u;
    uint8_t best_cells = 255u;
    bool found_valid = false;

    if (fsm->rejected_turn != state->turn_left) {
        tt_clear_rejected_moves(fsm);
        fsm->rejected_turn = state->turn_left;
    }

    if (precomputed_moves != NULL && precomputed_count > 0) {
        for (i = 0; i < precomputed_count; ++i) {
            if (precomputed_moves[i].action_type != (uint8_t)AI_ACTION_NONE &&
                !tt_is_move_rejected(fsm, &precomputed_moves[i])) {
                if (i > 0) {
                    tt_fsm_log(fsm, "FSM: skipping rejected precomputed move -> fallback candidate");
                }
                return precomputed_moves[i];
            }
        }
    }

    best = Tableturf_AI_ComputeBestMoveEx(state, fsm->weights, fsm->match_ctx);
    if (fsm->rejected_count == 0u || !tt_is_move_rejected(fsm, &best)) {
        return best;
    }

    n = Tableturf_AI_ComputeTopMovesEx(state, fsm->weights, fsm->match_ctx, top, 16);
    for (i = 0; i < n; ++i) {
        if (!tt_is_move_rejected(fsm, &top[i])) {
            tt_fsm_log(fsm, "FSM: skipping rejected move -> fallback candidate");
            return top[i];
        }
    }

    memset(&pass_dec, 0, sizeof(pass_dec));
    pass_dec.action_type = (uint8_t)AI_ACTION_PASS;
    pass_dec.anchor_row = TT_PREVIEW_NONE;
    pass_dec.anchor_col = TT_PREVIEW_NONE;
    for (i = 0; i < TT_HAND_CARD_COUNT; ++i) {
        if (state->hand[i].valid && state->hand[i].cell_count < best_cells) {
            best_cells = state->hand[i].cell_count;
            best_slot = (uint8_t)i;
            found_valid = true;
        }
    }
    if (found_valid) {
        pass_dec.card_slot = best_slot;
        tt_fsm_log(fsm, "FSM: all candidates rejected -> fallback PASS");
        return pass_dec;
    }
    return best;
}

static void tt_push_pass_macro(
    Tableturf_FSM_t *fsm,
    int8_t start_slot
) {
    uint16_t hold = fsm->timing.btn_hold_ms;
    uint16_t rel = fsm->timing.btn_release_ms;
    /* V2-04 §2.1: Nav to Pass(4) -> A -> wait ui_menu_wait_ms -> cursor at Slot 0 -> Nav to discard -> A */
    Tableturf_FSM_PushNav2D(&fsm->hal, start_slot, (int8_t)CURSOR_BTN_PASS, hold, rel);
    fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
    Tableturf_FSM_PushNav2D(
        &fsm->hal,
        (int8_t)CURSOR_HAND_TL,
        (int8_t)fsm->active_decision.card_slot,
        hold,
        rel
    );
    fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, rel);
}

static bool tt_find_clear_zone_anchor(
    const TableturfStatePacket_t *state,
    uint8_t card_slot,
    uint8_t rotation,
    int8_t est_r,
    int8_t est_c,
    uint8_t attempt,
    const int8_t *hist_r,
    const int8_t *hist_c,
    uint8_t hist_len,
    int8_t *out_r,
    int8_t *out_c
) {
    const HandCardInfo_t *card;
    int8_t rot_r[TT_CARD_GRID_SIZE * TT_CARD_GRID_SIZE];
    int8_t rot_c[TT_CARD_GRID_SIZE * TT_CARD_GRID_SIZE];
    int32_t n_cells = 0;
    int32_t min_r = TT_CARD_GRID_SIZE;
    int32_t max_r = -1;
    int32_t min_c = TT_CARD_GRID_SIZE;
    int32_t max_c = -1;
    uint8_t flame_level[TT_BOARD_MAX_SIZE][TT_BOARD_MAX_SIZE];
    int16_t cell_score[TT_BOARD_MAX_SIZE][TT_BOARD_MAX_SIZE];
    int16_t buf_score[TT_BOARD_MAX_SIZE][TT_BOARD_MAX_SIZE];
    int32_t r, c, dr, dc, i;
    int32_t best_score = -2000000000;
    int8_t best_r = TT_PREVIEW_NONE;
    int8_t best_c = TT_PREVIEW_NONE;

    if (state == NULL || out_r == NULL || out_c == NULL || card_slot >= TT_HAND_CARD_COUNT) {
        return false;
    }
    card = &state->hand[card_slot];
    if (!card->valid) {
        return false;
    }

    for (r = 0; r < TT_CARD_GRID_SIZE; ++r) {
        for (c = 0; c < TT_CARD_GRID_SIZE; ++c) {
            int32_t rr = r;
            int32_t cc = c;
            if (card->grid[r][c] == (uint8_t)CARD_CELL_EMPTY) {
                continue;
            }
            if (rotation == 1u) {
                rr = c;
                cc = (TT_CARD_GRID_SIZE - 1) - r;
            } else if (rotation == 2u) {
                rr = (TT_CARD_GRID_SIZE - 1) - r;
                cc = (TT_CARD_GRID_SIZE - 1) - c;
            } else if (rotation == 3u) {
                rr = (TT_CARD_GRID_SIZE - 1) - c;
                cc = r;
            }
            rot_r[n_cells] = (int8_t)rr;
            rot_c[n_cells] = (int8_t)cc;
            n_cells++;
            if (rr < min_r) min_r = rr;
            if (rr > max_r) max_r = rr;
            if (cc < min_c) min_c = cc;
            if (cc > max_c) max_c = cc;
        }
    }
    if (n_cells == 0) {
        return false;
    }

    /* 1. Mark flame-occluded cells (SPECIAL + directly above SPECIAL) and near-flame ring */
    memset(flame_level, 0, sizeof(flame_level));
    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            uint8_t v = state->board[r][c];
            if (v == (uint8_t)CELL_MY_SPECIAL || v == (uint8_t)CELL_ENEMY_SPECIAL) {
                flame_level[r][c] = 1u;
                if (r > 0) {
                    flame_level[r - 1][c] = 1u;
                }
            }
        }
    }
    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            uint8_t v = state->board[r][c];
            if (v == (uint8_t)CELL_MY_SPECIAL || v == (uint8_t)CELL_ENEMY_SPECIAL) {
                static const int8_t kRing[4][2] = {{-2, 0}, {1, 0}, {0, -1}, {0, 1}};
                for (i = 0; i < 4; ++i) {
                    int32_t rr = r + (int32_t)kRing[i][0];
                    int32_t cc = c + (int32_t)kRing[i][1];
                    if (rr >= 0 && rr < TT_BOARD_MAX_SIZE && cc >= 0 && cc < TT_BOARD_MAX_SIZE &&
                        flame_level[rr][cc] == 0u) {
                        flame_level[rr][cc] = 2u;
                    }
                }
            }
        }
    }

    /* 2. Per-cell visual recognizability score (EMPTY non-flame tiles give maximum Lab & texture contrast) */
    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            uint8_t v = state->board[r][c];
            if (v == (uint8_t)CELL_WALL) {
                cell_score[r][c] = -120;
            } else if (flame_level[r][c] == 1u) {
                cell_score[r][c] = -220;
            } else if (flame_level[r][c] == 2u) {
                cell_score[r][c] = (v == (uint8_t)CELL_EMPTY) ? 15 : -35;
            } else if (v == (uint8_t)CELL_EMPTY) {
                cell_score[r][c] = 65;
            } else if (v == (uint8_t)CELL_ENEMY_NORMAL) {
                cell_score[r][c] = 35;
            } else {
                cell_score[r][c] = 25;
            }
        }
    }

    /* 3. 5x5 neighborhood margin score so even +-3..4 cell position drift lands in a clear zone */
    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            int32_t s = 0;
            for (dr = -2; dr <= 2; ++dr) {
                int32_t rr = r + dr;
                for (dc = -2; dc <= 2; ++dc) {
                    int32_t cc = c + dc;
                    if (rr < 0 || rr >= TT_BOARD_MAX_SIZE || cc < 0 || cc >= TT_BOARD_MAX_SIZE ||
                        state->board[rr][cc] == (uint8_t)CELL_WALL) {
                        s -= 8;
                    } else if (flame_level[rr][cc] == 1u) {
                        s -= 14;
                    } else if (flame_level[rr][cc] == 2u) {
                        s -= 3;
                    } else if (state->board[rr][cc] == (uint8_t)CELL_EMPTY) {
                        s += 4;
                    } else {
                        s += 2;
                    }
                }
            }
            buf_score[r][c] = (int16_t)s;
        }
    }

    /* 4. Score every fully in-bounds playable anchor (zero wall overhang) */
    for (r = -min_r; r <= (TT_BOARD_MAX_SIZE - 1) - max_r; ++r) {
        for (c = -min_c; c <= (TT_BOARD_MAX_SIZE - 1) - max_c; ++c) {
            int32_t d_est_r = r - (int32_t)est_r;
            int32_t d_est_c = c - (int32_t)est_c;
            int32_t d_est = ((d_est_r < 0) ? -d_est_r : d_est_r) +
                            ((d_est_c < 0) ? -d_est_c : d_est_c);
            int32_t flame_hits = 0;
            int32_t sum_cell = 0;
            int32_t sum_buf = 0;
            int32_t score;
            bool ok = true;

            if (d_est < 2) {
                continue;
            }
            for (i = 0; i < n_cells; ++i) {
                int32_t br = r + (int32_t)rot_r[i];
                int32_t bc = c + (int32_t)rot_c[i];
                if (br < 0 || br >= TT_BOARD_MAX_SIZE || bc < 0 || bc >= TT_BOARD_MAX_SIZE ||
                    state->board[br][bc] == (uint8_t)CELL_WALL) {
                    ok = false;
                    break;
                }
                if (flame_level[br][bc] == 1u) {
                    flame_hits++;
                }
                sum_cell += (int32_t)cell_score[br][bc];
                sum_buf += (int32_t)buf_score[br][bc];
            }
            if (!ok) {
                continue;
            }

            score = (sum_cell / n_cells) * 4 + (sum_buf / n_cells) * 2 - flame_hits * 800;
            if (d_est < 4) {
                score -= (4 - d_est) * 80;
            }

            /* Diversify across all previously tried clear-zone targets */
            if (hist_r != NULL && hist_c != NULL && hist_len > 0u) {
                int32_t min_d_hist = 1000;
                uint8_t h;
                for (h = 0u; h < hist_len; ++h) {
                    if (hist_r[h] == TT_PREVIEW_NONE || hist_c[h] == TT_PREVIEW_NONE) {
                        continue;
                    }
                    int32_t hr = r - (int32_t)hist_r[h];
                    int32_t hc = c - (int32_t)hist_c[h];
                    int32_t hd = ((hr < 0) ? -hr : hr) + ((hc < 0) ? -hc : hc);
                    if (hd < min_d_hist) {
                        min_d_hist = hd;
                    }
                }
                if (min_d_hist < 1000) {
                    int32_t capped = (min_d_hist > 12) ? 12 : min_d_hist;
                    score += capped * 15;
                    if (min_d_hist < 4) {
                        score -= 450;
                    }
                }
            }

            if (attempt == 0u) {
                score -= 2 * d_est;
            } else if (attempt >= 2u) {
                score += 6 * d_est;
            }

            if (score > best_score) {
                best_score = score;
                best_r = (int8_t)r;
                best_c = (int8_t)c;
            }
        }
    }

    if (best_r == TT_PREVIEW_NONE) {
        return false;
    }
    *out_r = best_r;
    *out_c = best_c;
    return true;
}

static void tt_card_rotated_center(
    const HandCardInfo_t *card,
    uint8_t rotation,
    int32_t *out_mid_r,
    int32_t *out_mid_c
) {
    int32_t min_r = TT_CARD_GRID_SIZE;
    int32_t max_r = -1;
    int32_t min_c = TT_CARD_GRID_SIZE;
    int32_t max_c = -1;
    int32_t r, c;

    if (card == NULL || !card->valid) {
        *out_mid_r = 0;
        *out_mid_c = 0;
        return;
    }

    for (r = 0; r < TT_CARD_GRID_SIZE; ++r) {
        for (c = 0; c < TT_CARD_GRID_SIZE; ++c) {
            int32_t rr = r;
            int32_t cc = c;
            if (card->grid[r][c] == (uint8_t)CARD_CELL_EMPTY) {
                continue;
            }
            if (rotation == 1u) {
                rr = c;
                cc = (TT_CARD_GRID_SIZE - 1) - r;
            } else if (rotation == 2u) {
                rr = (TT_CARD_GRID_SIZE - 1) - r;
                cc = (TT_CARD_GRID_SIZE - 1) - c;
            } else if (rotation == 3u) {
                rr = (TT_CARD_GRID_SIZE - 1) - c;
                cc = r;
            }
            if (rr < min_r) min_r = rr;
            if (rr > max_r) max_r = rr;
            if (cc < min_c) min_c = cc;
            if (cc > max_c) max_c = cc;
        }
    }

    if (max_r < min_r) {
        *out_mid_r = 0;
        *out_mid_c = 0;
    } else {
        *out_mid_r = (min_r + max_r) / 2;
        *out_mid_c = (min_c + max_c) / 2;
    }
}

static void tt_push_placement_macro(
    Tableturf_FSM_t *fsm,
    const TableturfStatePacket_t *state,
    int8_t start_slot
) {
    const AI_Decision_t *dec = &fsm->active_decision;
    uint16_t hold = fsm->timing.btn_hold_ms;
    uint16_t rel = fsm->timing.btn_release_ms;
    int32_t mid_r = 0;
    int32_t mid_c = 0;
    int32_t init_dr, init_dc;

    /* 1. Navigate from current cursor_slot to target card_slot */
    Tableturf_FSM_PushNav2D(&fsm->hal, start_slot, (int8_t)dec->card_slot, hold, rel);

    /* 2. Press A to lift card onto board */
    fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);

    /* 3. Shortest rotation: 0->none, 1->1x X (CW), 2->2x X, 3->1x Y (CCW) */
    if (dec->rotation == 1u) {
        fsm->hal.push_btn(TT_BTN_X, TT_HAT_NEUTRAL, hold, rel);
    } else if (dec->rotation == 2u) {
        fsm->hal.push_btn(TT_BTN_X, TT_HAT_NEUTRAL, hold, rel);
        fsm->hal.push_btn(TT_BTN_X, TT_HAT_NEUTRAL, hold, rel);
    } else if (dec->rotation == 3u) {
        fsm->hal.push_btn(TT_BTN_Y, TT_HAT_NEUTRAL, hold, rel);
    }

    /* 4. Open-loop move aligning the rotated card's visual center from board_center to target.
     *    Using (anchor + card_mid) instead of raw anchor prevents the 3-cell UP/LEFT wall-slam! */
    if (dec->card_slot < TT_HAND_CARD_COUNT) {
        tt_card_rotated_center(&state->hand[dec->card_slot], dec->rotation, &mid_r, &mid_c);
    }
    init_dr = ((int32_t)dec->anchor_row + mid_r) - (int32_t)state->board_center_row;
    init_dc = ((int32_t)dec->anchor_col + mid_c) - (int32_t)state->board_center_col;
    tt_push_board_dpad(&fsm->hal, init_dr, init_dc, hold, rel);
}

static bool tt_is_valid_preview(const TableturfStatePacket_t *state) {
    if (state->preview_row == TT_PREVIEW_NONE || state->preview_col == TT_PREVIEW_NONE) {
        return false;
    }
    return (state->preview_row >= TT_ANCHOR_MIN && state->preview_row <= TT_ANCHOR_MAX &&
            state->preview_col >= TT_ANCHOR_MIN && state->preview_col <= TT_ANCHOR_MAX);
}

/* -------------------------------------------------------------------------- */
/* Public API                                                                 */
/* -------------------------------------------------------------------------- */

TT_API void Tableturf_FSM_GetDefaultTiming(FSM_TimingConfig_t *timing) {
    if (timing == NULL) {
        return;
    }
    timing->btn_hold_ms            = 40u;
    timing->btn_release_ms         = 48u;
    timing->ui_menu_wait_ms        = 120u;
    timing->settle_wait_ms         = 150u;
    timing->preview_timeout_ms     = 300u;
    timing->special_ack_timeout_ms = 800u;
    timing->next_turn_timeout_ms   = 8000u;
    timing->modal_cooldown_ms      = 500u;
    timing->max_verify_retries     = 5u;
    timing->max_relocate_retries   = 3u;
}

TT_API void Tableturf_FSM_SetMatchContext(
    Tableturf_FSM_t *fsm,
    const AI_MatchContext_t *ctx
) {
    if (fsm == NULL) {
        return;
    }
    fsm->match_ctx = ctx;
}

TT_API void Tableturf_FSM_Init(
    Tableturf_FSM_t *fsm,
    const Tableturf_HAL_t *hal,
    const AI_WeightsConfig_t *weights,
    const FSM_TimingConfig_t *timing
) {
    if (fsm == NULL || hal == NULL) {
        return;
    }
    memset(fsm, 0, sizeof(*fsm));
    fsm->hal = *hal;
    fsm->weights = weights;
    if (timing != NULL) {
        fsm->timing = *timing;
    } else {
        Tableturf_FSM_GetDefaultTiming(&fsm->timing);
    }
    fsm->state = CTRL_IDLE;
    fsm->active_decision.anchor_row = TT_PREVIEW_NONE;
    fsm->active_decision.anchor_col = TT_PREVIEW_NONE;
    tt_clear_relocate_state(fsm, TT_PREVIEW_NONE, TT_PREVIEW_NONE);
    tt_clear_rejected_moves(fsm);
}

TT_API void Tableturf_FSM_Reset(Tableturf_FSM_t *fsm) {
    if (fsm == NULL) {
        return;
    }
    if (fsm->hal.clear_queue != NULL) {
        fsm->hal.clear_queue();
    }
    fsm->state = CTRL_IDLE;
    fsm->verify_retries = 0u;
    fsm->preview_none_tracking = false;
    fsm->active_turn = 0u;
    memset(&fsm->active_decision, 0, sizeof(fsm->active_decision));
    fsm->active_decision.anchor_row = TT_PREVIEW_NONE;
    fsm->active_decision.anchor_col = TT_PREVIEW_NONE;
    tt_clear_relocate_state(fsm, TT_PREVIEW_NONE, TT_PREVIEW_NONE);
    tt_clear_rejected_moves(fsm);
}

TT_API int32_t Tableturf_FSM_PushNav2D(
    const Tableturf_HAL_t *hal,
    int8_t cur_slot,
    int8_t dst_slot,
    uint16_t hold_ms,
    uint16_t release_ms
) {
    int8_t cur_r, cur_c, dst_r, dst_c;
    int32_t dr, dc;

    if (hal == NULL || hal->push_btn == NULL) {
        return 0;
    }
    if (!tt_slot_to_grid(cur_slot, &cur_r, &cur_c) ||
        !tt_slot_to_grid(dst_slot, &dst_r, &dst_c)) {
        return 0;
    }

    dr = (int32_t)dst_r - (int32_t)cur_r;
    dc = (int32_t)dst_c - (int32_t)cur_c;
    tt_push_dpad_steps(hal, dr, dc, hold_ms, release_ms);
    return ((dr < 0) ? -dr : dr) + ((dc < 0) ? -dc : dc);
}

TT_API void Tableturf_FSM_StepWithCandidates(
    Tableturf_FSM_t *fsm,
    const TableturfStatePacket_t *state,
    const AI_Decision_t *precomputed_moves,
    int32_t precomputed_count
) {
    uint32_t now_ms;
    uint16_t hold;
    uint16_t rel;

    if (fsm == NULL || state == NULL ||
        fsm->hal.get_tick_ms == NULL ||
        fsm->hal.push_btn == NULL ||
        fsm->hal.is_queue_empty == NULL ||
        fsm->hal.clear_queue == NULL) {
        return;
    }

    now_ms = fsm->hal.get_tick_ms();
    hold = fsm->timing.btn_hold_ms;
    rel = fsm->timing.btn_release_ms;

    /* Global phase-jump protection (V2-04 §3.1 rule 3) */
    if (state->game_phase == (uint8_t)PHASE_RESULT_SKIP) {
        tt_clear_rejected_moves(fsm);
        if (fsm->state != CTRL_IDLE) {
            fsm->hal.clear_queue();
            fsm->state = CTRL_IDLE;
            tt_fsm_log(fsm, "FSM: phase jumped to RESULT_SKIP, cleared queue");
        }
        if (fsm->hal.is_queue_empty() &&
            (uint32_t)(now_ms - fsm->last_modal_action_ms) >= fsm->timing.modal_cooldown_ms) {
            fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, rel);
            fsm->last_modal_action_ms = now_ms;
        }
        return;
    }

    if (state->game_phase == (uint8_t)PHASE_MULLIGAN) {
        tt_clear_rejected_moves(fsm);
        if (fsm->state != CTRL_IDLE) {
            fsm->hal.clear_queue();
            fsm->state = CTRL_IDLE;
            tt_fsm_log(fsm, "FSM: phase jumped to MULLIGAN, cleared queue");
        }
        if (fsm->hal.is_queue_empty() &&
            (uint32_t)(now_ms - fsm->last_modal_action_ms) >= fsm->timing.modal_cooldown_ms) {
            AI_Decision_t mdec;
            if (precomputed_moves != NULL && precomputed_count > 0 &&
                (precomputed_moves[0].action_type == (uint8_t)AI_ACTION_MULLIGAN_KEEP ||
                 precomputed_moves[0].action_type == (uint8_t)AI_ACTION_MULLIGAN_REDRAW)) {
                mdec = precomputed_moves[0];
            } else {
                mdec = Tableturf_AI_ComputeBestMoveEx(state, fsm->weights, fsm->match_ctx);
            }
            if (mdec.action_type == (uint8_t)AI_ACTION_MULLIGAN_REDRAW) {
                /* Default cursor is on left ('Keep'); move RIGHT to 'Redraw' then press A */
                fsm->hal.push_btn(TT_BTN_NONE, TT_HAT_RIGHT, hold, rel);
                fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, rel);
                tt_fsm_log(fsm, "FSM: MULLIGAN -> REDRAW");
            } else {
                fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, rel);
                tt_fsm_log(fsm, "FSM: MULLIGAN -> KEEP");
            }
            fsm->last_modal_action_ms = now_ms;
        }
        return;
    }

    switch (fsm->state) {
        case CTRL_IDLE: {
            int8_t cur_slot;
            if (state->game_phase != (uint8_t)PHASE_TURN_HAND) {
                break;
            }
            if (!fsm->hal.is_queue_empty()) {
                break;
            }

            fsm->active_decision = tt_select_decision_with_blacklist(
                fsm, state, precomputed_moves, precomputed_count
            );
            fsm->active_turn = state->turn_left;
            fsm->verify_retries = 0u;
            fsm->preview_none_tracking = false;
            tt_clear_relocate_state(
                fsm, fsm->active_decision.anchor_row, fsm->active_decision.anchor_col
            );

            cur_slot = (state->cursor_slot >= 0 && state->cursor_slot <= 5)
                           ? state->cursor_slot
                           : (int8_t)CURSOR_HAND_TL;

            if (fsm->active_decision.action_type == (uint8_t)AI_ACTION_PASS ||
                fsm->active_decision.action_type == (uint8_t)AI_ACTION_PLACE) {
                bool want_sp = (fsm->active_decision.action_type == (uint8_t)AI_ACTION_PLACE &&
                                fsm->active_decision.use_sp != 0u);
                if (want_sp != (state->special_active != 0u)) {
                    /* V2-04 §2.1: Toggle Special button first, then wait for visual confirmation */
                    Tableturf_FSM_PushNav2D(&fsm->hal, cur_slot, (int8_t)CURSOR_BTN_SPEC, hold, rel);
                    fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                    fsm->baseline_seq = state->seq_num;
                    fsm->state = CTRL_WAIT_SPECIAL_ACK;
                    fsm->state_enter_ms = now_ms;
                    tt_fsm_log(
                        fsm,
                        want_sp ? "FSM: TURN_HAND -> activate Special, awaiting ack"
                                : "FSM: TURN_HAND -> deactivate Special, awaiting ack"
                    );
                } else if (fsm->active_decision.action_type == (uint8_t)AI_ACTION_PASS) {
                    tt_push_pass_macro(fsm, cur_slot);
                    fsm->state = CTRL_EXEC_MACRO;
                    fsm->state_enter_ms = now_ms;
                    tt_fsm_log(fsm, "FSM: TURN_HAND -> PASS macro");
                } else {
                    tt_push_placement_macro(fsm, state, cur_slot);
                    fsm->state = CTRL_EXEC_MACRO;
                    fsm->state_enter_ms = now_ms;
                    tt_fsm_log(fsm, "FSM: TURN_HAND -> PLACE macro");
                }
            }
            break;
        }

        case CTRL_WAIT_SPECIAL_ACK: {
            bool want_sp;
            if (!fsm->hal.is_queue_empty()) {
                break;
            }
            want_sp = (fsm->active_decision.action_type == (uint8_t)AI_ACTION_PLACE &&
                       fsm->active_decision.use_sp != 0u);
            if (state->seq_num != fsm->baseline_seq && ((state->special_active != 0u) == want_sp)) {
                int8_t actual_slot = (state->cursor_slot >= 0 && state->cursor_slot <= 5)
                                         ? state->cursor_slot
                                         : (int8_t)CURSOR_HAND_TL;
                if (fsm->active_decision.action_type == (uint8_t)AI_ACTION_PASS) {
                    tt_push_pass_macro(fsm, actual_slot);
                    tt_fsm_log(fsm, "FSM: Special off confirmed -> PASS macro");
                } else {
                    tt_push_placement_macro(fsm, state, actual_slot);
                    tt_fsm_log(
                        fsm,
                        want_sp ? "FSM: Special active confirmed -> PLACE macro"
                                : "FSM: Special off confirmed -> PLACE macro"
                    );
                }
                fsm->state = CTRL_EXEC_MACRO;
                fsm->state_enter_ms = now_ms;
            } else if ((uint32_t)(now_ms - fsm->state_enter_ms) >= fsm->timing.special_ack_timeout_ms) {
                fsm->hal.clear_queue();
                fsm->state = CTRL_IDLE;
                tt_fsm_log(fsm, "FSM: Special ack timeout -> reset IDLE");
            }
            break;
        }

        case CTRL_EXEC_MACRO: {
            if (!fsm->hal.is_queue_empty()) {
                break;
            }
            if (fsm->active_decision.action_type == (uint8_t)AI_ACTION_PASS) {
                fsm->state = CTRL_WAIT_NEXT_TURN;
                fsm->state_enter_ms = now_ms;
            } else {
                fsm->state = CTRL_WAIT_SETTLE;
                fsm->state_enter_ms = now_ms;
            }
            break;
        }

        case CTRL_WAIT_SETTLE: {
            if ((uint32_t)(now_ms - fsm->state_enter_ms) >= fsm->timing.settle_wait_ms) {
                fsm->baseline_seq = state->seq_num;
                fsm->preview_none_tracking = false;
                fsm->state = CTRL_VISUAL_VERIFY;
                fsm->state_enter_ms = now_ms;
            }
            break;
        }

        case CTRL_VISUAL_VERIFY: {
            if (state->seq_num == fsm->baseline_seq) {
                /* Wait for a fresh frame captured AFTER settle_wait_ms */
                if ((uint32_t)(now_ms - fsm->state_enter_ms) >= fsm->timing.preview_timeout_ms) {
                    fsm->hal.push_btn(TT_BTN_B, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                    fsm->state = CTRL_IDLE;
                    tt_fsm_log(fsm, "FSM: no fresh frame in VISUAL_VERIFY -> B cancel");
                }
                break;
            }

            /* V2-04 §3.1 rule 1: Strictly guard PREVIEW_NONE (-128).
             * When confirmed on TURN_BOARD, first try relocating the card to an easy-to-recognize
             * flame-free/wall-free clear zone and re-planning from the verified position before
             * falling back to B-cancel! */
            if (!tt_is_valid_preview(state)) {
                if (!fsm->preview_none_tracking) {
                    fsm->preview_none_tracking = true;
                    fsm->preview_none_since_ms = now_ms;
                } else if ((uint32_t)(now_ms - fsm->preview_none_since_ms) >=
                           fsm->timing.preview_timeout_ms) {
                    if (state->game_phase == (uint8_t)PHASE_TURN_BOARD &&
                        fsm->active_decision.action_type == (uint8_t)AI_ACTION_PLACE &&
                        fsm->relocate_retries < fsm->timing.max_relocate_retries) {
                        int8_t clear_r = TT_PREVIEW_NONE;
                        int8_t clear_c = TT_PREVIEW_NONE;
                        uint8_t hist_len = (fsm->relocate_retries < TT_FSM_MAX_RELOCATE_HISTORY)
                                               ? fsm->relocate_retries
                                               : (uint8_t)TT_FSM_MAX_RELOCATE_HISTORY;
                        if (tt_find_clear_zone_anchor(
                                state,
                                fsm->active_decision.card_slot,
                                fsm->active_decision.rotation,
                                fsm->est_anchor_row,
                                fsm->est_anchor_col,
                                fsm->relocate_retries,
                                fsm->relocate_hist_r,
                                fsm->relocate_hist_c,
                                hist_len,
                                &clear_r,
                                &clear_c)) {
                            int32_t dr = (int32_t)clear_r - (int32_t)fsm->est_anchor_row;
                            int32_t dc = (int32_t)clear_c - (int32_t)fsm->est_anchor_col;
                            tt_push_dpad_interleaved(&fsm->hal, dr, dc, hold, rel);
                            if (fsm->relocate_retries < TT_FSM_MAX_RELOCATE_HISTORY) {
                                fsm->relocate_hist_r[fsm->relocate_retries] = clear_r;
                                fsm->relocate_hist_c[fsm->relocate_retries] = clear_c;
                            }
                            fsm->est_anchor_row = clear_r;
                            fsm->est_anchor_col = clear_c;
                            fsm->relocate_retries++;
                            fsm->preview_none_tracking = false;
                            fsm->state = CTRL_EXEC_MACRO;
                            fsm->state_enter_ms = now_ms;
                            tt_fsm_log(fsm, "FSM: PREVIEW_NONE -> relocate to clear zone");
                            break;
                        }
                    }
                    fsm->hal.push_btn(TT_BTN_B, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                    fsm->state = CTRL_IDLE;
                    fsm->preview_none_tracking = false;
                    tt_fsm_log(fsm, "FSM: PREVIEW_NONE timeout -> B cancel to hand");
                }
                break;
            }

            fsm->preview_none_tracking = false;
            fsm->est_anchor_row = state->preview_row;
            fsm->est_anchor_col = state->preview_col;

            if (state->preview_row == fsm->active_decision.anchor_row &&
                state->preview_col == fsm->active_decision.anchor_col) {
                /* Exact match -> confirm placement with A! */
                fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, rel);
                fsm->preview_none_tracking = false;
                fsm->state = CTRL_WAIT_NEXT_TURN;
                fsm->state_enter_ms = now_ms;
                tt_fsm_log(fsm, "FSM: preview matched -> confirm A");
            } else if (fsm->verify_retries < fsm->timing.max_verify_retries) {
                int32_t dr = (int32_t)fsm->active_decision.anchor_row - (int32_t)state->preview_row;
                int32_t dc = (int32_t)fsm->active_decision.anchor_col - (int32_t)state->preview_col;
                tt_push_board_dpad(&fsm->hal, dr, dc, hold, rel);
                fsm->est_anchor_row = fsm->active_decision.anchor_row;
                fsm->est_anchor_col = fsm->active_decision.anchor_col;
                fsm->verify_retries++;
                fsm->state = CTRL_EXEC_MACRO;
                fsm->state_enter_ms = now_ms;
                if (fsm->relocate_retries > 0u) {
                    tt_fsm_log(fsm, "FSM: clear-zone lock -> replan to target");
                } else {
                    tt_fsm_log(fsm, "FSM: preview delta adjustment");
                }
            } else {
                /* Exceeded max retries -> cancel with B and retry cleanly from hand */
                fsm->hal.push_btn(TT_BTN_B, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                fsm->state = CTRL_IDLE;
                tt_fsm_log(fsm, "FSM: max verify retries exceeded -> B cancel");
            }
            break;
        }

        case CTRL_WAIT_NEXT_TURN: {
            /* V2-04 §3.1 rule 2: Require turn_left decrement (or anti-stall / rejected-A guard) */
            if (state->turn_left > 0u && state->turn_left != fsm->active_turn) {
                tt_clear_rejected_moves(fsm);
                fsm->preview_none_tracking = false;
                fsm->state = CTRL_IDLE;
                tt_fsm_log(fsm, "FSM: next turn detected -> IDLE");
            } else if (fsm->active_decision.action_type == (uint8_t)AI_ACTION_PLACE &&
                       state->game_phase == (uint8_t)PHASE_TURN_BOARD &&
                       fsm->hal.is_queue_empty()) {
                /* Legal placement confirmation leaves TURN_BOARD within ~200-400 ms; staying
                 * continuously in PHASE_TURN_BOARD for >= 1500 ms means A was rejected/dropped.
                 * Blacklist this move for the turn and press B to return cleanly to TURN_HAND! */
                if (!fsm->preview_none_tracking) {
                    fsm->preview_none_tracking = true;
                    fsm->preview_none_since_ms = now_ms;
                } else if ((uint32_t)(now_ms - fsm->preview_none_since_ms) >= 1500u) {
                    tt_record_rejected_move(fsm, fsm->active_turn, &fsm->active_decision);
                    fsm->hal.push_btn(TT_BTN_B, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                    fsm->preview_none_tracking = false;
                    fsm->state = CTRL_IDLE;
                    tt_fsm_log(fsm, "FSM: A rejected (still TURN_BOARD) -> B cancel to hand");
                }
            } else if ((uint32_t)(now_ms - fsm->state_enter_ms) >= fsm->timing.next_turn_timeout_ms) {
                fsm->hal.clear_queue();
                fsm->preview_none_tracking = false;
                if (state->game_phase == (uint8_t)PHASE_TURN_BOARD) {
                    tt_record_rejected_move(fsm, fsm->active_turn, &fsm->active_decision);
                    fsm->hal.push_btn(TT_BTN_B, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                    fsm->state = CTRL_IDLE;
                    tt_fsm_log(fsm, "FSM: WAIT_NEXT_TURN timeout on TURN_BOARD -> B cancel");
                } else {
                    fsm->state = CTRL_IDLE;
                    tt_fsm_log(fsm, "FSM: WAIT_NEXT_TURN 8s timeout -> reset IDLE");
                }
            } else {
                fsm->preview_none_tracking = false;
            }
            break;
        }

        default:
            fsm->state = CTRL_IDLE;
            break;
    }
}

TT_API void Tableturf_FSM_Step(
    Tableturf_FSM_t *fsm,
    const TableturfStatePacket_t *state
) {
    Tableturf_FSM_StepWithCandidates(fsm, state, NULL, 0);
}

TT_API void Tableturf_FSM_NotifyMoveRejected(Tableturf_FSM_t *fsm) {
    uint32_t now_ms;
    uint16_t hold;

    if (fsm == NULL ||
        fsm->hal.get_tick_ms == NULL ||
        fsm->hal.push_btn == NULL ||
        fsm->hal.is_queue_empty == NULL) {
        return;
    }
    if (fsm->state != CTRL_WAIT_NEXT_TURN ||
        fsm->active_decision.action_type != (uint8_t)AI_ACTION_PLACE) {
        return;
    }
    if (!fsm->hal.is_queue_empty()) {
        return;
    }
    now_ms = fsm->hal.get_tick_ms();
    if ((uint32_t)(now_ms - fsm->state_enter_ms) < 350u) {
        return;
    }

    hold = fsm->timing.btn_hold_ms;
    tt_record_rejected_move(fsm, fsm->active_turn, &fsm->active_decision);
    fsm->hal.push_btn(TT_BTN_B, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
    fsm->preview_none_tracking = false;
    fsm->state = CTRL_IDLE;
    tt_fsm_log(fsm, "FSM: reject banner detected -> B cancel & blacklist move");
}
