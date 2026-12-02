/**
 * @file tableturf_fsm.h
 * @brief Platform-independent two-stage visual closed-loop FSM & 2x2 cursor navigation (V2-04).
 */

#ifndef TABLETURF_FSM_H
#define TABLETURF_FSM_H

#include "tableturf_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CTRL_IDLE             = 0,
    CTRL_WAIT_SPECIAL_ACK = 1,
    CTRL_EXEC_MACRO       = 2,
    CTRL_WAIT_SETTLE      = 3,
    CTRL_VISUAL_VERIFY    = 4,
    CTRL_WAIT_NEXT_TURN   = 5
} CtrlState_e;

#define TT_FSM_MAX_RELOCATE_HISTORY 4u
#define TT_FSM_MAX_REJECTED_MOVES   8u

typedef struct {
    uint8_t card_slot;
    uint8_t rotation;
    uint8_t use_sp;
    uint8_t reserved;
    int8_t  anchor_row;
    int8_t  anchor_col;
    uint8_t pad[2];
} FSM_RejectedMove_t;

typedef struct {
    uint16_t btn_hold_ms;           /* Default 40 ms */
    uint16_t btn_release_ms;        /* Default 48 ms */
    uint16_t ui_menu_wait_ms;       /* Wait after pressing Pass/Special (default 120 ms) */
    uint16_t settle_wait_ms;        /* Wait after queue empties before verify (default 150 ms) */
    uint16_t preview_timeout_ms;    /* Max PREVIEW_NONE wait before relocate/B-cancel (default 300 ms) */
    uint16_t special_ack_timeout_ms;/* Max wait for special_active==1 (default 800 ms) */
    uint32_t next_turn_timeout_ms;  /* Anti-stall timeout in WAIT_NEXT_TURN (default 8000 ms) */
    uint16_t modal_cooldown_ms;     /* Cooldown between Mulligan/Result A presses (default 500 ms) */
    uint8_t  max_verify_retries;    /* Max visual delta adjustments before B-cancel (default 5) */
    uint8_t  max_relocate_retries;  /* Max PREVIEW_NONE relocations to clear zone before B-cancel (default 3) */
} FSM_TimingConfig_t;

typedef struct {
    CtrlState_e               state;
    Tableturf_HAL_t           hal;
    FSM_TimingConfig_t        timing;
    const AI_WeightsConfig_t *weights; /* NULL -> use default weights */

    AI_Decision_t             active_decision;
    uint8_t                   active_turn;
    uint16_t                  baseline_seq;
    uint32_t                  state_enter_ms;
    uint32_t                  preview_none_since_ms;
    uint32_t                  last_modal_action_ms;
    uint8_t                   verify_retries;
    uint8_t                   relocate_retries;
    int8_t                    est_anchor_row;
    int8_t                    est_anchor_col;
    int8_t                    relocate_hist_r[TT_FSM_MAX_RELOCATE_HISTORY];
    int8_t                    relocate_hist_c[TT_FSM_MAX_RELOCATE_HISTORY];
    bool                      preview_none_tracking;
    uint8_t                   rejected_turn;
    uint8_t                   rejected_count;
    FSM_RejectedMove_t        rejected_moves[TT_FSM_MAX_REJECTED_MOVES];
    const AI_MatchContext_t  *match_ctx; /* Optional V3.3 context (NULL -> default) */
} Tableturf_FSM_t;

/** Populate timing config with V2-04 recommended defaults. */
TT_API void Tableturf_FSM_GetDefaultTiming(FSM_TimingConfig_t *timing);

/** Bind or clear an external AI_MatchContext_t pointer (must outlive active FSM steps). */
TT_API void Tableturf_FSM_SetMatchContext(
    Tableturf_FSM_t         *fsm,
    const AI_MatchContext_t *ctx
);

/** Initialize the FSM instance with HAL callbacks and optional weights/timing (may be NULL). */
TT_API void Tableturf_FSM_Init(
    Tableturf_FSM_t          *fsm,
    const Tableturf_HAL_t    *hal,
    const AI_WeightsConfig_t *weights,
    const FSM_TimingConfig_t *timing
);

/** Reset FSM to CTRL_IDLE and clear HAL button queue. */
TT_API void Tableturf_FSM_Reset(Tableturf_FSM_t *fsm);

/**
 * Push shortest-path 2D D-Pad navigation presses from cur_slot (0..5) to dst_slot (0..5)
 * on the 2x2 hand + Pass(4)/Special(5) grid (V2-04 §2).
 *
 * @return Number of D-Pad button steps pushed (0 if already there or invalid slot).
 */
TT_API int32_t Tableturf_FSM_PushNav2D(
    const Tableturf_HAL_t *hal,
    int8_t                 cur_slot,
    int8_t                 dst_slot,
    uint16_t               hold_ms,
    uint16_t               release_ms
);

/**
 * Advance the closed-loop FSM by one tick using the latest read-only state snapshot.
 * Should be called periodically from the main loop (both PC and STM32).
 */
TT_API void Tableturf_FSM_Step(
    Tableturf_FSM_t              *fsm,
    const TableturfStatePacket_t *state
);

/**
 * Advance the closed-loop FSM using externally precomputed ranked candidate moves
 * (e.g., PC multi-threaded Rollout) when starting a turn, falling back to
 * single-threaded C99 AI if all precomputed candidates are blacklisted.
 */
TT_API void Tableturf_FSM_StepWithCandidates(
    Tableturf_FSM_t              *fsm,
    const TableturfStatePacket_t *state,
    const AI_Decision_t          *precomputed_moves,
    int32_t                       precomputed_count
);

/**
 * Notify the FSM that an external visual check (e.g. bottom-right red rejection banner)
 * detected placement rejection while awaiting next turn after pressing A.
 * Blacklists active_decision for the current turn, presses B, and returns to CTRL_IDLE.
 */
TT_API void Tableturf_FSM_NotifyMoveRejected(Tableturf_FSM_t *fsm);

#ifdef __cplusplus
}
#endif

#endif /* TABLETURF_FSM_H */
