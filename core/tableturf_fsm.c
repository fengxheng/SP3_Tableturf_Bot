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
    tt_push_dpad_steps(&fsm->hal, init_dr, init_dc, hold, rel);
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

TT_API void Tableturf_FSM_Step(
    Tableturf_FSM_t *fsm,
    const TableturfStatePacket_t *state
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
        if (fsm->state != CTRL_IDLE) {
            fsm->hal.clear_queue();
            fsm->state = CTRL_IDLE;
            tt_fsm_log(fsm, "FSM: phase jumped to MULLIGAN, cleared queue");
        }
        if (fsm->hal.is_queue_empty() &&
            (uint32_t)(now_ms - fsm->last_modal_action_ms) >= fsm->timing.modal_cooldown_ms) {
            AI_Decision_t mdec = Tableturf_AI_ComputeBestMove(state, fsm->weights);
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

            fsm->active_decision = Tableturf_AI_ComputeBestMove(state, fsm->weights);
            fsm->active_turn = state->turn_left;
            fsm->verify_retries = 0u;
            fsm->preview_none_tracking = false;

            cur_slot = (state->cursor_slot >= 0 && state->cursor_slot <= 5)
                           ? state->cursor_slot
                           : (int8_t)CURSOR_HAND_TL;

            if (fsm->active_decision.action_type == (uint8_t)AI_ACTION_PASS) {
                /* V2-04 §2.1: Nav to Pass(4) -> A -> wait 120ms -> cursor at Slot 0 -> Nav to discard -> A */
                Tableturf_FSM_PushNav2D(&fsm->hal, cur_slot, (int8_t)CURSOR_BTN_PASS, hold, rel);
                fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                Tableturf_FSM_PushNav2D(
                    &fsm->hal,
                    (int8_t)CURSOR_HAND_TL,
                    (int8_t)fsm->active_decision.card_slot,
                    hold,
                    rel
                );
                fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, rel);
                fsm->state = CTRL_EXEC_MACRO;
                fsm->state_enter_ms = now_ms;
                tt_fsm_log(fsm, "FSM: TURN_HAND -> PASS macro");
            } else if (fsm->active_decision.action_type == (uint8_t)AI_ACTION_PLACE) {
                if (fsm->active_decision.use_sp && !state->special_active) {
                    /* V2-04 §2.1: Activate Special first, then wait for visual confirmation */
                    Tableturf_FSM_PushNav2D(&fsm->hal, cur_slot, (int8_t)CURSOR_BTN_SPEC, hold, rel);
                    fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                    fsm->baseline_seq = state->seq_num;
                    fsm->state = CTRL_WAIT_SPECIAL_ACK;
                    fsm->state_enter_ms = now_ms;
                    tt_fsm_log(fsm, "FSM: TURN_HAND -> activate Special, awaiting ack");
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
            if (!fsm->hal.is_queue_empty()) {
                break;
            }
            if (state->seq_num != fsm->baseline_seq && state->special_active) {
                int8_t actual_slot = (state->cursor_slot >= 0 && state->cursor_slot <= 5)
                                         ? state->cursor_slot
                                         : (int8_t)CURSOR_HAND_TL;
                tt_push_placement_macro(fsm, state, actual_slot);
                fsm->state = CTRL_EXEC_MACRO;
                fsm->state_enter_ms = now_ms;
                tt_fsm_log(fsm, "FSM: Special active confirmed -> PLACE macro");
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

            /* V2-04 §3.1 rule 1: Strictly guard PREVIEW_NONE (-128) */
            if (!tt_is_valid_preview(state)) {
                if (!fsm->preview_none_tracking) {
                    fsm->preview_none_tracking = true;
                    fsm->preview_none_since_ms = now_ms;
                } else if ((uint32_t)(now_ms - fsm->preview_none_since_ms) >=
                           fsm->timing.preview_timeout_ms) {
                    fsm->hal.push_btn(TT_BTN_B, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                    fsm->state = CTRL_IDLE;
                    fsm->preview_none_tracking = false;
                    tt_fsm_log(fsm, "FSM: PREVIEW_NONE timeout -> B cancel to hand");
                }
                break;
            }

            fsm->preview_none_tracking = false;

            if (state->preview_row == fsm->active_decision.anchor_row &&
                state->preview_col == fsm->active_decision.anchor_col) {
                /* Exact match -> confirm placement with A! */
                fsm->hal.push_btn(TT_BTN_A, TT_HAT_NEUTRAL, hold, rel);
                fsm->state = CTRL_WAIT_NEXT_TURN;
                fsm->state_enter_ms = now_ms;
                tt_fsm_log(fsm, "FSM: preview matched -> confirm A");
            } else if (fsm->verify_retries < fsm->timing.max_verify_retries) {
                int32_t dr = (int32_t)fsm->active_decision.anchor_row - (int32_t)state->preview_row;
                int32_t dc = (int32_t)fsm->active_decision.anchor_col - (int32_t)state->preview_col;
                tt_push_dpad_steps(&fsm->hal, dr, dc, hold, rel);
                fsm->verify_retries++;
                fsm->state = CTRL_EXEC_MACRO;
                fsm->state_enter_ms = now_ms;
                tt_fsm_log(fsm, "FSM: preview delta adjustment");
            } else {
                /* Exceeded max retries -> cancel with B and retry cleanly from hand */
                fsm->hal.push_btn(TT_BTN_B, TT_HAT_NEUTRAL, hold, fsm->timing.ui_menu_wait_ms);
                fsm->state = CTRL_IDLE;
                tt_fsm_log(fsm, "FSM: max verify retries exceeded -> B cancel");
            }
            break;
        }

        case CTRL_WAIT_NEXT_TURN: {
            /* V2-04 §3.1 rule 2: Require turn_left decrement (or 8s anti-stall timeout) */
            if (state->turn_left > 0u && state->turn_left != fsm->active_turn) {
                fsm->state = CTRL_IDLE;
                tt_fsm_log(fsm, "FSM: next turn detected -> IDLE");
            } else if ((uint32_t)(now_ms - fsm->state_enter_ms) >= fsm->timing.next_turn_timeout_ms) {
                fsm->hal.clear_queue();
                fsm->state = CTRL_IDLE;
                tt_fsm_log(fsm, "FSM: WAIT_NEXT_TURN 8s timeout -> reset IDLE");
            }
            break;
        }

        default:
            fsm->state = CTRL_IDLE;
            break;
    }
}
