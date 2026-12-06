/**
 * @file test_core_c99.c
 * @brief Unit tests for platform-independent C99 core (V2-04 §5 Checklist Step 1).
 */

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "card_catalog_rom.h"
#include "tableturf_ai.h"
#include "tableturf_fsm.h"
#include "tableturf_types.h"

#define TT_DEFINE_ROLLOUT_OPS
#include "tableturf_rollout_ops.h"

static int g_tests_run = 0;
static int g_tests_failed = 0;

#define ASSERT_TRUE(cond)                                                              \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);          \
            g_tests_failed++;                                                          \
            return;                                                                    \
        }                                                                              \
    } while (0)

#define ASSERT_EQ(actual, expected)                                                    \
    do {                                                                               \
        long long _a = (long long)(actual);                                            \
        long long _e = (long long)(expected);                                          \
        if (_a != _e) {                                                                \
            fprintf(stderr, "FAIL [%s:%d]: %s == %lld (expected %lld)\n",              \
                    __FILE__, __LINE__, #actual, _a, _e);                              \
            g_tests_failed++;                                                          \
            return;                                                                    \
        }                                                                              \
    } while (0)

#define RUN_TEST(fn)                                                                   \
    do {                                                                               \
        int _before = g_tests_failed;                                                  \
        g_tests_run++;                                                                 \
        fn();                                                                          \
        if (g_tests_failed == _before) {                                               \
            printf("  [PASS] %s\n", #fn);                                              \
        } else {                                                                       \
            printf("  [FAIL] %s\n", #fn);                                              \
        }                                                                              \
    } while (0)

/* Static packet workspace (never on stack, matching STM32 best practice) */
static TableturfStatePacket_t g_pkt;

static void init_empty_packet(TableturfStatePacket_t *p) {
    memset(p, 0, sizeof(*p));
    p->header[0] = TT_PACKET_HEADER_0;
    p->header[1] = TT_PACKET_HEADER_1;
    p->game_phase = (uint8_t)PHASE_TURN_HAND;
    p->turn_left = 10u;
    p->cursor_slot = 0;
    p->board_center_row = 13;
    p->board_center_col = 13;
    p->preview_row = TT_PREVIEW_NONE;
    p->preview_col = TT_PREVIEW_NONE;
    p->deck_info.has_1cell_card = TT_DECK_UNKNOWN;
    p->deck_info.has_2cell_card = TT_DECK_UNKNOWN;
    p->deck_info.rem_big_cards = TT_DECK_UNKNOWN;
    p->deck_info.enemy_sp = TT_DECK_UNKNOWN;
    memset(p->board, (int)CELL_WALL, sizeof(p->board));
}

static void fill_playable_rect(TableturfStatePacket_t *p, int r0, int r1, int c0, int c1) {
    int r, c;
    for (r = r0; r <= r1; ++r) {
        for (c = c0; c <= c1; ++c) {
            p->board[r][c] = (uint8_t)CELL_EMPTY;
        }
    }
}

static void set_card_1x1(HandCardInfo_t *card, int r, int c, uint8_t sp_cost, bool is_sp) {
    memset(card, 0, sizeof(*card));
    card->valid = 1u;
    card->sp_cost = sp_cost;
    card->cell_count = 1u;
    card->grid[r][c] = is_sp ? (uint8_t)CARD_CELL_SPECIAL : (uint8_t)CARD_CELL_NORMAL;
}

static void set_card_rect(HandCardInfo_t *card, int r0, int c0, int h, int w, uint8_t sp_cost) {
    int r, c;
    memset(card, 0, sizeof(*card));
    card->valid = 1u;
    card->sp_cost = sp_cost;
    card->cell_count = (uint8_t)(h * w);
    for (r = 0; r < h; ++r) {
        for (c = 0; c < w; ++c) {
            card->grid[r0 + r][c0 + c] = (uint8_t)CARD_CELL_NORMAL;
        }
    }
}

/* -------------------------------------------------------------------------- */
/* Test 1: 1016B Packet Layout & CRC16-CCITT                                  */
/* -------------------------------------------------------------------------- */

static void test_protocol_layout_and_crc16(void) {
    const uint8_t tv[] = "123456789";

    ASSERT_EQ(sizeof(TableturfStatePacket_t), 1016);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, header), 0);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, seq_num), 2);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, game_phase), 4);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, turn_left), 5);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, my_sp), 6);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, special_active), 7);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, cursor_slot), 8);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, board_center_row), 9);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, board_center_col), 10);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, preview_row), 11);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, preview_col), 12);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, deck_info), 13);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, hand), 17);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, board), 285);
    ASSERT_EQ(offsetof(TableturfStatePacket_t, crc16), 1014);

    ASSERT_EQ(Tableturf_CRC16_CCITT(tv, 9u), 0x29B1u);

    init_empty_packet(&g_pkt);
    g_pkt.crc16 = Tableturf_CRC16_CCITT((const uint8_t *)&g_pkt, TT_PACKET_PAYLOAD_LEN);
    ASSERT_TRUE(Tableturf_ValidatePacket(&g_pkt));

    g_pkt.board[5][5] ^= 0x01u;
    ASSERT_TRUE(!Tableturf_ValidatePacket(&g_pkt));
}

/* -------------------------------------------------------------------------- */
/* Test 2: Legality, Boundary, Negative Anchor, Special Rules & Rotations     */
/* -------------------------------------------------------------------------- */

static void test_placement_legality_and_boundaries(void) {
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 0, 10, 0, 10);
    g_pkt.board[0][0] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[5][6] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[5][7] = (uint8_t)CELL_ENEMY_SPECIAL;

    /* Card 0: 1x2 horizontal bar placed at grid[3][3..4] */
    set_card_rect(&g_pkt.hand[0], 3, 3, 1, 2, 2u);

    /* Negative anchor (-3, -2) -> cells at board[0][1..2], adjacent to (0,0) -> LEGAL! */
    ASSERT_TRUE(Tableturf_AI_IsPlacementLegal(&g_pkt, 0u, 0u, 0u, -3, -2));

    /* Negative anchor (-3, -4) -> board[0][-1..0] out of bounds -> ILLEGAL */
    ASSERT_TRUE(!Tableturf_AI_IsPlacementLegal(&g_pkt, 0u, 0u, 0u, -3, -4));

    /* Overlap own normal tile (0,0) in normal mode -> ILLEGAL */
    ASSERT_TRUE(!Tableturf_AI_IsPlacementLegal(&g_pkt, 0u, 0u, 0u, -3, -3));

    /* Disconnected from own territory (board[8][8..9]) -> ILLEGAL */
    ASSERT_TRUE(!Tableturf_AI_IsPlacementLegal(&g_pkt, 0u, 0u, 0u, 5, 5));

    /* Special Attack: my_sp=1 < sp_cost=2 -> ILLEGAL */
    g_pkt.my_sp = 1u;
    ASSERT_TRUE(!Tableturf_AI_IsPlacementLegal(&g_pkt, 0u, 0u, 1u, 2, 3));

    /* Special Attack: my_sp=2, overwrite ENEMY_NORMAL (5,6) adjacent to MY_SPECIAL (5,5) */
    /* Card 1: 1x1 at grid[3][3] */
    set_card_1x1(&g_pkt.hand[1], 3, 3, 2u, false);
    g_pkt.my_sp = 2u;
    ASSERT_TRUE(Tableturf_AI_IsPlacementLegal(&g_pkt, 1u, 0u, 1u, 2, 3)); /* lands on (5,6) ENEMY_NORMAL */
    ASSERT_TRUE(!Tableturf_AI_IsPlacementLegal(&g_pkt, 1u, 0u, 1u, 2, 2)); /* cannot overwrite MY_SPECIAL (5,5) */
    ASSERT_TRUE(!Tableturf_AI_IsPlacementLegal(&g_pkt, 1u, 0u, 1u, 2, 4)); /* cannot overwrite ENEMY_SPECIAL (5,7) */
    ASSERT_TRUE(!Tableturf_AI_IsPlacementLegal(&g_pkt, 1u, 0u, 1u, -3, -2)); /* (0,1) not adjacent to MY_SPECIAL */

    /* Clockwise 90-deg rotation check: grid[3][3..4] rot=1 -> (3,4) and (4,4) */
    /* At anchor (-3, -3) -> lands on board[0..1][1], adjacent to (0,0) -> LEGAL */
    ASSERT_TRUE(Tableturf_AI_IsPlacementLegal(&g_pkt, 0u, 1u, 0u, -3, -3));
}

/* -------------------------------------------------------------------------- */
/* Test 3: 1-Cell & 2-Cell Dead-Hole Penalty & Strict Exemption (V2-03 §3.1)  */
/* -------------------------------------------------------------------------- */

static void test_dead_hole_1cell_and_2cell_rules(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t moves[4];
    int32_t n;

    /* Isolate dead-hole penalty cleanly */
    w.ply2_discount_pct = 0;
    w.stages[0].w_area = 100;
    w.stages[0].w_advance = 0;
    w.stages[0].w_block = 0;
    w.stages[0].w_sp_gain = 0;
    w.stages[0].w_near_sp = 0;
    w.stages[0].w_frontier = 0;
    w.stages[0].w_territory = 0;
    w.stages[0].p_enemy_sp = 0;
    w.stages[0].w_sp_anchor = 0;
    w.stages[0].w_enemy_overwrite = 0;
    w.stages[0].w_big_card = 0;
    w.stages[0].w_mobility = 0;
    w.stages[0].w_adversarial = 0;
    w.stages[0].p_sp_waste = 0;
    w.stages[0].p_dead_hole_1 = 800;
    w.stages[0].p_dead_hole_2 = 400;

    /* Corridor: row 0, cols 0..3 playable, surrounded by WALL.
     * (0,0)=MY_NORMAL. Placing 1x1 at (0,2) leaves (0,1) isolated? No, (0,2) is not adj to (0,0).
     * Instead: (0,0)=MY_NORMAL, (0,1)=EMPTY, (0,2)=EMPTY, (1,0)=MY_NORMAL, (1,1)=MY_NORMAL, (1,2)=EMPTY.
     * Actually simplest 1-cell hole:
     * Row 0: [WALL, EMPTY(0,1), EMPTY(0,2), WALL]
     * Row 1: [MY_NORMAL(1,0), MY_NORMAL(1,1), MY_NORMAL(1,2), WALL]
     * Placing 1x1 at (0,2) seals (0,1) into a 1-cell isolated hole!
     * Placing 1x1 at (0,1) leaves (0,2) isolated too — so make col 3 also EMPTY:
     * Row 0: [WALL, EMPTY(0,1), EMPTY(0,2), EMPTY(0,3), WALL]
     * Row 1: [MY_NORMAL(1,0), MY_NORMAL(1,1), MY_NORMAL(1,2), WALL, WALL]
     * - Placing at (0,1): remaining empty = {(0,2),(0,3)} -> 2-cell dead pocket (400 penalty)
     * - Placing at (0,2): seals (0,1) AND (0,3) into TWO 1-cell dead holes (1600 penalty)!
     * - Placing at (0,3): remaining empty = {(0,1),(0,2)} -> 2-cell dead pocket (400 penalty)
     */
    init_empty_packet(&g_pkt);
    g_pkt.turn_left = 10u;
    g_pkt.board[0][1] = (uint8_t)CELL_EMPTY;
    g_pkt.board[0][2] = (uint8_t)CELL_EMPTY;
    g_pkt.board[0][3] = (uint8_t)CELL_EMPTY;
    g_pkt.board[1][0] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[1][1] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[1][2] = (uint8_t)CELL_MY_NORMAL;

    /* Card 0: 1x1 at grid[0][0] */
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);

    /* Case A: NO 1-cell card, YES 2-cell card in deck!
     * V2-03 Fix 1: 2-cell card MUST exempt 2-cell pocket (0 penalty at (0,1)),
     * but MUST NOT exempt 1-cell holes (1600 penalty at (0,2))! */
    g_pkt.deck_info.has_1cell_card = 0u;
    g_pkt.deck_info.has_2cell_card = 1u;

    n = Tableturf_AI_ComputeTopMoves(&g_pkt, &w, moves, 3);
    ASSERT_EQ(n, 3);
    /* Top move must avoid (0,2) and have 0 dead-hole penalty */
    ASSERT_TRUE(moves[0].anchor_col == 1 || moves[0].anchor_col == 3);
    ASSERT_EQ(moves[0].breakdown.dead_hole_penalty, 0);
    /* Worst move must be (0,2) with 2 * 800 = 1600 penalty! */
    ASSERT_EQ(moves[2].anchor_col, 2);
    ASSERT_EQ(moves[2].breakdown.dead_hole_penalty, 1600);

    /* Case B: NO 1-cell and NO 2-cell -> (0,1) gets 400 penalty (2-cell pocket) */
    g_pkt.deck_info.has_2cell_card = 0u;
    n = Tableturf_AI_ComputeTopMoves(&g_pkt, &w, moves, 3);
    ASSERT_EQ(moves[0].breakdown.dead_hole_penalty, 400);
    ASSERT_EQ(moves[2].breakdown.dead_hole_penalty, 1600);

    /* Case C: YES 1-cell card in deck -> BOTH 1-cell and 2-cell holes exempted (0 penalty) */
    g_pkt.deck_info.has_1cell_card = 1u;
    n = Tableturf_AI_ComputeTopMoves(&g_pkt, &w, moves, 3);
    ASSERT_EQ(moves[0].breakdown.dead_hole_penalty, 0);
    ASSERT_EQ(moves[2].breakdown.dead_hole_penalty, 0);
}

/* -------------------------------------------------------------------------- */
/* Test 4: Dynamic Enemy Centroid Advance (Map Symmetry, V2-03 §3.1 Fix 2)    */
/* -------------------------------------------------------------------------- */

static void test_dynamic_enemy_centroid_advance(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t dec;

    w.ply2_discount_pct = 0;
    w.stages[0].w_area = 100;
    w.stages[0].w_advance = 100;
    w.stages[0].w_block = 0;
    w.stages[0].w_frontier = 0;
    w.stages[0].w_territory = 0;
    w.stages[0].p_enemy_sp = 0;
    w.stages[0].w_sp_anchor = 0;
    w.stages[0].w_enemy_overwrite = 0;
    w.stages[0].w_big_card = 0;
    w.stages[0].w_mobility = 0;
    w.stages[0].w_adversarial = 0;
    w.stages[0].p_sp_waste = 0;
    w.stages[0].p_dead_hole_1 = 0;
    w.stages[0].p_dead_hole_2 = 0;
    w.stages[0].pass_threshold = -10000;

    /* Open 11x11 arena, my tile at center (5, 5), 1x1 card at grid[0][0] */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 0, 10, 0, 10);
    g_pkt.board[5][5] = (uint8_t)CELL_MY_NORMAL;
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);

    /* Enemy on RIGHT (5, 10) -> best move should advance RIGHT to col 6 */
    g_pkt.board[5][10] = (uint8_t)CELL_ENEMY_NORMAL;
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    ASSERT_EQ(dec.anchor_col, 6);

    /* Move enemy to TOP (0, 5) -> best move should advance UP to row 4 */
    g_pkt.board[5][10] = (uint8_t)CELL_EMPTY;
    g_pkt.board[0][5] = (uint8_t)CELL_ENEMY_NORMAL;
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    ASSERT_EQ(dec.anchor_row, 4);
}

/* -------------------------------------------------------------------------- */
/* Test 5: Passive Pass & Active Pass + Mulligan (V2-03 §3.1 Fix 3)           */
/* -------------------------------------------------------------------------- */

static void test_active_pass_passive_pass_and_mulligan(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t dec;

    /* 1. Passive Pass: completely boxed in, 0 legal moves */
    init_empty_packet(&g_pkt);
    g_pkt.board[5][5] = (uint8_t)CELL_MY_NORMAL; /* surrounded by WALL */
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 2, 2u);
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PASS);
    ASSERT_EQ(dec.anchor_row, TT_PREVIEW_NONE);
    ASSERT_EQ(dec.anchor_col, TT_PREVIEW_NONE);

    /* 2. Active Pass: 1-cell move exists, but pass_threshold is higher than its 1-Ply score */
    g_pkt.board[5][6] = (uint8_t)CELL_EMPTY;
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);
    w.stages[0].pass_threshold = 50000;
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PASS);

    /* 3. Mulligan: tiny hand (total 12 cells < 30) -> REDRAW */
    init_empty_packet(&g_pkt);
    g_pkt.game_phase = (uint8_t)PHASE_MULLIGAN;
    set_card_rect(&g_pkt.hand[0], 0, 0, 1, 3, 1u);
    set_card_rect(&g_pkt.hand[1], 0, 0, 1, 3, 1u);
    set_card_rect(&g_pkt.hand[2], 0, 0, 1, 3, 1u);
    set_card_rect(&g_pkt.hand[3], 0, 0, 1, 3, 1u);
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, AI_ACTION_MULLIGAN_REDRAW);

    /* Balanced hand (total 40 cells, 2 big cards >= 10) -> KEEP */
    set_card_rect(&g_pkt.hand[0], 0, 0, 3, 4, 4u); /* 12 */
    set_card_rect(&g_pkt.hand[1], 0, 0, 3, 4, 4u); /* 12 */
    set_card_rect(&g_pkt.hand[2], 0, 0, 2, 4, 3u); /* 8 */
    set_card_rect(&g_pkt.hand[3], 0, 0, 2, 4, 3u); /* 8 */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, AI_ACTION_MULLIGAN_KEEP);
}

/* -------------------------------------------------------------------------- */
/* Test 6: 2-Ply Beam Search on Realistic Main Street 9x26 Board              */
/* -------------------------------------------------------------------------- */

static void test_two_ply_main_street_search(void) {
    AI_Decision_t top[4];
    int32_t n;

    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 0, 25, 9, 17);
    g_pkt.turn_left = 12u;
    g_pkt.my_sp = 0u;
    g_pkt.board[22][13] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[3][13] = (uint8_t)CELL_ENEMY_SPECIAL;

    set_card_rect(&g_pkt.hand[0], 2, 2, 3, 3, 4u); /* 9 cells */
    g_pkt.hand[0].grid[3][3] = (uint8_t)CARD_CELL_SPECIAL;
    set_card_rect(&g_pkt.hand[1], 2, 2, 3, 4, 5u); /* 12 cells */
    g_pkt.hand[1].grid[3][3] = (uint8_t)CARD_CELL_SPECIAL;
    set_card_rect(&g_pkt.hand[2], 3, 2, 2, 4, 3u); /* 8 cells */
    set_card_rect(&g_pkt.hand[3], 3, 3, 2, 3, 2u); /* 6 cells */

    n = Tableturf_AI_ComputeTopMoves(&g_pkt, NULL, top, 4);
    ASSERT_EQ(n, 4);
    ASSERT_TRUE(top[0].total_score >= top[1].total_score);
    ASSERT_TRUE(top[1].total_score >= top[2].total_score);
    ASSERT_TRUE(top[2].total_score >= top[3].total_score);
    ASSERT_TRUE(Tableturf_AI_IsPlacementLegal(
        &g_pkt, top[0].card_slot, top[0].rotation, top[0].use_sp,
        top[0].anchor_row, top[0].anchor_col
    ));
}

/* -------------------------------------------------------------------------- */
/* Mock HAL for FSM Tests                                                     */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint16_t btns;
    uint8_t  hat;
    uint16_t hold_ms;
    uint16_t release_ms;
} MockBtnEvent_t;

static uint32_t       g_mock_tick = 0u;
static MockBtnEvent_t g_mock_q[128];
static int32_t        g_mock_q_len = 0;
static bool           g_mock_q_busy = false;
static int32_t        g_mock_clear_calls = 0;

static uint32_t mock_get_tick(void) { return g_mock_tick; }
static bool mock_push_btn(uint16_t btns, uint8_t hat, uint16_t hold_ms, uint16_t rel_ms) {
    if (g_mock_q_len < 128) {
        g_mock_q[g_mock_q_len].btns = btns;
        g_mock_q[g_mock_q_len].hat = hat;
        g_mock_q[g_mock_q_len].hold_ms = hold_ms;
        g_mock_q[g_mock_q_len].release_ms = rel_ms;
        g_mock_q_len++;
    }
    return true;
}
static bool mock_is_empty(void) { return !g_mock_q_busy; }
static void mock_clear(void) { g_mock_q_len = 0; g_mock_q_busy = false; g_mock_clear_calls++; }

static Tableturf_HAL_t make_mock_hal(void) {
    Tableturf_HAL_t hal;
    g_mock_tick = 1000u;
    g_mock_q_len = 0;
    g_mock_q_busy = false;
    g_mock_clear_calls = 0;
    hal.get_tick_ms = mock_get_tick;
    hal.push_btn = mock_push_btn;
    hal.is_queue_empty = mock_is_empty;
    hal.clear_queue = mock_clear;
    hal.on_log = NULL;
    return hal;
}

/* -------------------------------------------------------------------------- */
/* Test 7: 2x2+2 Cursor Navigation Shortest Paths (V2-04 §2)                  */
/* -------------------------------------------------------------------------- */

static void test_fsm_2x2_cursor_navigation(void) {
    Tableturf_HAL_t hal = make_mock_hal();
    int32_t steps;

    /* Slot 0 (0,0) -> Slot 3 (1,1): RIGHT, DOWN (2 steps) */
    steps = Tableturf_FSM_PushNav2D(&hal, 0, 3, 40u, 48u);
    ASSERT_EQ(steps, 2);
    ASSERT_EQ(g_mock_q_len, 2);
    ASSERT_EQ(g_mock_q[0].hat, TT_HAT_RIGHT);
    ASSERT_EQ(g_mock_q[1].hat, TT_HAT_DOWN);

    /* Slot 0 (0,0) -> Special(5) (2,1): RIGHT, DOWN, DOWN (3 steps) */
    g_mock_q_len = 0;
    steps = Tableturf_FSM_PushNav2D(&hal, 0, 5, 40u, 48u);
    ASSERT_EQ(steps, 3);
    ASSERT_EQ(g_mock_q[0].hat, TT_HAT_RIGHT);
    ASSERT_EQ(g_mock_q[1].hat, TT_HAT_DOWN);
    ASSERT_EQ(g_mock_q[2].hat, TT_HAT_DOWN);

    /* Special(5) (2,1) -> Slot 2 (1,0): LEFT, UP (2 steps) */
    g_mock_q_len = 0;
    steps = Tableturf_FSM_PushNav2D(&hal, 5, 2, 40u, 48u);
    ASSERT_EQ(steps, 2);
    ASSERT_EQ(g_mock_q[0].hat, TT_HAT_LEFT);
    ASSERT_EQ(g_mock_q[1].hat, TT_HAT_UP);

    /* Invalid cursor (-1) -> 0 steps */
    g_mock_q_len = 0;
    steps = Tableturf_FSM_PushNav2D(&hal, TT_CURSOR_UNKNOWN, 3, 40u, 48u);
    ASSERT_EQ(steps, 0);
}

/* -------------------------------------------------------------------------- */
/* Test 8: Full Closed-Loop FSM (Verify, Delta, PREVIEW_NONE, Pass, PhaseJump)*/
/* -------------------------------------------------------------------------- */

static void test_fsm_closed_loop_lifecycle(void) {
    Tableturf_HAL_t hal = make_mock_hal();
    Tableturf_FSM_t fsm;
    int8_t target_r, target_c;

    Tableturf_FSM_Init(&fsm, &hal, NULL, NULL);

    /* Simple board with 1 legal placement at (5, 6) for Card 0 (1x1 at grid[0][0]) */
    init_empty_packet(&g_pkt);
    g_pkt.seq_num = 10u;
    g_pkt.turn_left = 10u;
    g_pkt.board[5][5] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[5][6] = (uint8_t)CELL_EMPTY;
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);

    /* Step 1: TURN_HAND -> computes placement & pushes macro -> CTRL_EXEC_MACRO */
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.active_decision.action_type, AI_ACTION_PLACE);
    target_r = fsm.active_decision.anchor_row;
    target_c = fsm.active_decision.anchor_col;
    ASSERT_EQ(target_r, 5);
    ASSERT_EQ(target_c, 6);

    /* Step 2: Queue empties -> CTRL_WAIT_SETTLE */
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_WAIT_SETTLE);

    /* Step 3: Advance 150ms -> CTRL_VISUAL_VERIFY (baseline_seq=10) */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_VISUAL_VERIFY);

    /* Step 4: New frame seq=11 with preview off by (-1, +2) -> delta adjust -> CTRL_EXEC_MACRO */
    g_pkt.seq_num = 11u;
    g_pkt.game_phase = (uint8_t)PHASE_TURN_BOARD;
    g_pkt.preview_row = (int8_t)(target_r - 1);
    g_pkt.preview_col = (int8_t)(target_c + 2);
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.verify_retries, 1);
    /* Delta dr=+1 (DOWN), dc=-2 (LEFT, LEFT) -> 3 presses */
    ASSERT_EQ(g_mock_q_len, 3);
    ASSERT_EQ(g_mock_q[0].hat, TT_HAT_LEFT);
    ASSERT_EQ(g_mock_q[1].hat, TT_HAT_LEFT);
    ASSERT_EQ(g_mock_q[2].hat, TT_HAT_DOWN);

    /* Step 5: Queue empties -> WAIT_SETTLE -> +150ms -> VISUAL_VERIFY */
    Tableturf_FSM_Step(&fsm, &g_pkt);
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_VISUAL_VERIFY);

    /* Step 6: New frame seq=12 with exact preview match -> presses A -> CTRL_WAIT_NEXT_TURN */
    g_pkt.seq_num = 12u;
    g_pkt.preview_row = target_r;
    g_pkt.preview_col = target_c;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);
    ASSERT_EQ(g_mock_q_len, 1);
    ASSERT_EQ(g_mock_q[0].btns, TT_BTN_A);

    /* Step 7: Still turn 10 -> MUST stay in CTRL_WAIT_NEXT_TURN (no premature re-trigger!) */
    g_pkt.game_phase = (uint8_t)PHASE_TURN_HAND;
    g_pkt.seq_num = 13u;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);

    /* Step 8: Turn decrements to 9 -> returns to CTRL_IDLE */
    g_pkt.turn_left = 9u;
    g_pkt.seq_num = 14u;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_IDLE);

    /* Step 9: PREVIEW_NONE (-128) timeout (300ms) -> sends B cancel and resets to IDLE */
    g_pkt.preview_row = TT_PREVIEW_NONE;
    g_pkt.preview_col = TT_PREVIEW_NONE;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* IDLE -> EXEC_MACRO */
    Tableturf_FSM_Step(&fsm, &g_pkt); /* EXEC_MACRO -> WAIT_SETTLE */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* WAIT_SETTLE -> VISUAL_VERIFY */
    g_pkt.seq_num = 15u;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* starts preview_none timer */
    ASSERT_EQ(fsm.state, CTRL_VISUAL_VERIFY);
    g_mock_tick += 300u;
    g_pkt.seq_num = 16u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* timeout -> B cancel -> IDLE */
    ASSERT_EQ(fsm.state, CTRL_IDLE);
    ASSERT_EQ(g_mock_q_len, 1);
    ASSERT_EQ(g_mock_q[0].btns, TT_BTN_B);

    /* Step 10: Sudden phase jump to RESULT_SKIP clears queue immediately */
    Tableturf_FSM_Step(&fsm, &g_pkt); /* IDLE -> EXEC_MACRO */
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    g_pkt.game_phase = (uint8_t)PHASE_RESULT_SKIP;
    g_mock_clear_calls = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_IDLE);
    ASSERT_EQ(g_mock_clear_calls, 1);
}

/* -------------------------------------------------------------------------- */
/* Test 9: Special Activation Ack Flow & Pass Non-Premature Exit (V2-04 §2-3) */
/* -------------------------------------------------------------------------- */

static void test_fsm_special_and_pass_flows(void) {
    Tableturf_HAL_t hal = make_mock_hal();
    Tableturf_FSM_t fsm;
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();

    /* Force Special Attack to be preferred: only legal move is SP overwrite of enemy tile */
    w.stages[2].p_sp_unit = 0;
    Tableturf_FSM_Init(&fsm, &hal, &w, NULL);

    init_empty_packet(&g_pkt);
    g_pkt.seq_num = 100u;
    g_pkt.turn_left = 1u;
    g_pkt.my_sp = 3u;
    g_pkt.special_active = 0u;
    g_pkt.cursor_slot = 0;
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[5][6] = (uint8_t)CELL_ENEMY_NORMAL; /* surrounded by walls -> only SP move is legal */
    set_card_1x1(&g_pkt.hand[1], 0, 0, 2u, false);

    /* Step 1: TURN_HAND -> nav to Special(5) + press A -> CTRL_WAIT_SPECIAL_ACK */
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_WAIT_SPECIAL_ACK);
    ASSERT_EQ(fsm.active_decision.action_type, AI_ACTION_PLACE);
    ASSERT_EQ(fsm.active_decision.use_sp, 1);
    ASSERT_EQ(fsm.active_decision.card_slot, 1);
    /* Slot 0 -> Slot 5 = RIGHT, DOWN, DOWN + A (4 presses) */
    ASSERT_EQ(g_mock_q_len, 4);
    ASSERT_EQ(g_mock_q[3].btns, TT_BTN_A);

    /* Step 2: Visual frame confirms special_active==1 and cursor_slot==0 -> pushes PLACE macro */
    g_pkt.seq_num = 101u;
    g_pkt.special_active = 1u;
    g_pkt.cursor_slot = 0;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    /* Nav from Slot 0 to Slot 1 (RIGHT) + A + board move -> first press is RIGHT, second is A */
    ASSERT_TRUE(g_mock_q_len >= 2);
    ASSERT_EQ(g_mock_q[0].hat, TT_HAT_RIGHT);
    ASSERT_EQ(g_mock_q[1].btns, TT_BTN_A);

    /* Step 3: Pass flow -> MUST stay in CTRL_WAIT_NEXT_TURN while turn_left unchanged */
    Tableturf_FSM_Reset(&fsm);
    init_empty_packet(&g_pkt);
    g_pkt.seq_num = 200u;
    g_pkt.turn_left = 7u;
    g_pkt.cursor_slot = 0;
    g_pkt.board[5][5] = (uint8_t)CELL_MY_NORMAL; /* completely walled off -> Passive Pass */
    set_card_1x1(&g_pkt.hand[2], 0, 0, 1u, false);

    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.active_decision.action_type, AI_ACTION_PASS);
    ASSERT_EQ(fsm.active_decision.card_slot, 2);

    /* Queue empties -> CTRL_WAIT_NEXT_TURN */
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);

    /* Still PHASE_TURN_HAND with turn_left==7 -> MUST NOT re-trigger! */
    g_pkt.seq_num = 201u;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);
    ASSERT_EQ(g_mock_q_len, 0);

    /* Turn decrements to 6 -> returns to CTRL_IDLE */
    g_pkt.turn_left = 6u;
    g_pkt.seq_num = 202u;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_IDLE);
}

/* -------------------------------------------------------------------------- */
/* Test 10: V2.1 Anti-Enemy-SP Feeding, Chokepoint BFS Wall Sealing, Turn 1   */
/* -------------------------------------------------------------------------- */

static void test_v21_anti_enemy_sp_chokepoint_wall_and_endgame(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t dec;

    /* 1. Anti-enemy-SP feeding: enemy SP at (5,5) has 7 filled 8-neighbors and ONLY (5,6) empty.
     * My tile at (5,7) can place a 1x1 card at (5,6) [completes enemy SP!] or (5,8) [safe].
     * AI MUST pick (5,8) and avoid feeding enemy +1 SP! */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 3, 7, 3, 9);
    g_pkt.turn_left = 8u;
    g_pkt.board[5][5] = (uint8_t)CELL_ENEMY_SPECIAL;
    g_pkt.board[4][4] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[4][5] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[4][6] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[5][4] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[6][4] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[6][5] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[6][6] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[5][7] = (uint8_t)CELL_MY_NORMAL;
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);

    w.ply2_discount_pct = 0;
    w.stages[1].w_territory = 0;
    w.stages[1].w_frontier = 0;
    w.stages[1].w_advance = 0;
    w.stages[1].w_block = 40;
    w.stages[1].p_enemy_sp = 600;
    w.stages[1].w_mobility = 0;
    w.stages[1].w_adversarial = 0;
    w.stages[1].p_sp_waste = 0;
    w.stages[1].pass_threshold = -10000;
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    ASSERT_TRUE(!(dec.anchor_row == 5 && dec.anchor_col == 6));
    ASSERT_EQ(dec.breakdown.enemy_sp_penalty, 0);

    /* 2. Chokepoint BFS Wall Sealing: Asymmetric chamber after crossing midfield!
     * Our backyard (rows 11..18, cols 8..13 = 48 cells) > enemy pocket (rows 7..9, cols 8..13 = 18 cells).
     * Sealing the 2-cell chokepoint at row 10 cols 10..11 locks in a winning 47-vs-18 exclusive lead! */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 7, 9, 8, 13);   /* Smaller enemy pocket (18 cells) */
    fill_playable_rect(&g_pkt, 11, 18, 8, 13); /* Larger our backyard (48 cells) */
    g_pkt.board[10][10] = (uint8_t)CELL_EMPTY; /* Narrow 2-cell chokepoint */
    g_pkt.board[10][11] = (uint8_t)CELL_EMPTY;
    g_pkt.board[11][10] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[7][10] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.turn_left = 11u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 1, 2, 2u); /* 1x2 horizontal bar */

    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    /* Must slam the chokepoint shut at row 10 cols 10..11 -> huge positive territory_score! */
    ASSERT_EQ(dec.anchor_row, 10);
    ASSERT_TRUE(dec.breakdown.territory_score > 400);

    /* 3. Turn 1 SP Surplus Spending: on turn_left==1 with 4 SP, SP attack overwriting 4 enemy tiles
     * (+8 net area) MUST beat normal 1-cell move (+1 net area) with 0 sp_cost_penalty! */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 4, 8, 4, 8);
    g_pkt.turn_left = 1u;
    g_pkt.my_sp = 4u;
    g_pkt.board[6][6] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[5][5] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[5][6] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[6][5] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[7][5] = (uint8_t)CELL_ENEMY_NORMAL;
    /* Make (5,5..6) & (6,5) + (6,6) wait: place 2x2 enemy block at (4..5, 5..6) adjacent to MY_SP (6,6)! */
    g_pkt.board[4][5] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[4][6] = (uint8_t)CELL_ENEMY_NORMAL;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 2, 3u); /* 2x2 costs 3 SP */

    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    ASSERT_EQ(dec.use_sp, 1);
    ASSERT_EQ(dec.breakdown.sp_cost_penalty, 0);

    /* 4. 2-Ply Endgame Pass-Into-SP-Nuke: on turn_left==2 with 4 SP, slot 0 is a tiny 1x1 card
     * (only 1 empty cell available), while slot 1 is a 3x3 (9-cell, cost 5 SP) finisher ready
     * to overwrite 9 enemy tiles (+18 net area) from our MY_SPECIAL anchor on Turn 1!
     * Passing Turn 2 (+1 SP -> 5 SP, discarding slot 0) MUST beat playing the tiny 1x1 card! */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 4, 8, 4, 8);
    g_pkt.turn_left = 2u;
    g_pkt.my_sp = 4u;
    {
        int r, c;
        for (r = 4; r <= 7; ++r) {
            for (c = 4; c <= 7; ++c) {
                g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL;
            }
        }
    }
    g_pkt.board[8][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[8][4] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[8][6] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[8][7] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[8][8] = (uint8_t)CELL_EMPTY; /* Only 1 empty cell on whole board */
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);
    set_card_rect(&g_pkt.hand[1], 0, 0, 3, 3, 5u);

    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, AI_ACTION_PASS);
    ASSERT_EQ(dec.card_slot, 0); /* Must discard weak 1x1 slot 0 and KEEP 5-SP finisher slot 1! */
}

/* -------------------------------------------------------------------------- */
/* Test 11: V2.2 SP Cleanliness, Mode-Diverse 2-Ply Beam, Turn-2 Timing, SP  */
/* -------------------------------------------------------------------------- */

static void test_v22_sp_cleanliness_diverse_beam_and_near_sp(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t dec;
    int r, c;

    /* 1. SP Attack block_score cleanliness: overwriting enemy tiles inside enemy ink must NOT
     * accumulate fake orthogonal w_block bonuses (block_score == 0 when no EMPTY cells claimed). */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 3, 9, 3, 9);
    for (r = 3; r <= 9; ++r) {
        for (c = 3; c <= 9; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL;
        }
    }
    g_pkt.board[6][6] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.turn_left = 1u;
    g_pkt.my_sp = 3u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 2, 3u);
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    ASSERT_EQ(dec.use_sp, 1);
    ASSERT_EQ(dec.breakdown.block_score, 0);

    /* 2. Mode-Diverse 2-Ply Beam (Turn 2 Normal -> Turn 1 SP):
     * A 6x6 enemy field surrounds MY_SPECIAL at (8,8), creating dozens of high-Ply1 SP moves
     * (which in V2.1 filled all 8 beam slots and pruned every Normal move before 2-Ply!).
     * Meanwhile, a clean 2x3 empty pocket sits next to MY_NORMAL at row 15.
     * With 3 SP and two 2x3 (6-cell, 3-SP) cards, AI MUST play Normal on Turn 2 and save 3 SP
     * for an un-overwritable Turn 1 Special Attack! */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 4, 16, 4, 12);
    for (r = 4; r <= 12; ++r) {
        for (c = 4; c <= 12; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL;
        }
    }
    g_pkt.board[8][8] = (uint8_t)CELL_MY_SPECIAL;
    /* Separate clean 2x3 empty pocket at rows 15..16, cols 6..8 anchored by MY_NORMAL at (14,6..8) */
    for (c = 4; c <= 12; ++c) {
        g_pkt.board[13][c] = (uint8_t)CELL_WALL;
        g_pkt.board[14][c] = (uint8_t)CELL_MY_NORMAL;
    }
    for (r = 15; r <= 16; ++r) {
        for (c = 4; c <= 12; ++c) {
            g_pkt.board[r][c] = (c >= 6 && c <= 8) ? (uint8_t)CELL_EMPTY : (uint8_t)CELL_WALL;
        }
    }
    g_pkt.turn_left = 2u;
    g_pkt.my_sp = 3u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 3, 3u);
    set_card_rect(&g_pkt.hand[1], 0, 0, 2, 3, 3u);

    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    ASSERT_EQ(dec.use_sp, 0); /* Must play Normal on Turn 2 and save 3 SP for Turn 1! */
    ASSERT_TRUE(dec.breakdown.ply2_score > 3000); /* Sees huge Turn-1 SP follow-up! */

    /* 3. Turn-2 Surplus Double-Nuke (my_sp == 6): with 6 SP and two 3-SP cards, AI CAN fire SP
     * on BOTH Turn 2 and Turn 1, so Turn-2 SP penalty is quartered and Turn 2 fires SP! */
    g_pkt.my_sp = 6u;
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    ASSERT_EQ(dec.use_sp, 1);
    ASSERT_EQ(dec.breakdown.sp_cost_penalty, 3 * (w.stages[2].p_sp_unit / 4));

    /* 4. Dead-hole-blocked near_sp immunity: MY_SPECIAL at (5,5) has 6/8 filled neighbors
     * with (4,5) and (4,6) empty. Placing a 1x1 normal card at (4,6) makes (5,5) 7/8 filled
     * but traps (4,5) as an isolated 1-cell dead hole (unfillable without a 1-cell card).
     * near_sp_score MUST be <= 0 (never rewarded)! */
    init_empty_packet(&g_pkt);
    g_pkt.turn_left = 8u;
    g_pkt.deck_info.has_1cell_card = 0u;
    g_pkt.deck_info.has_2cell_card = 0u;
    /* Surround (5,5) with WALL/MY_NORMAL except (4,5) and (4,6) */
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[4][4] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[4][5] = (uint8_t)CELL_EMPTY;
    g_pkt.board[4][6] = (uint8_t)CELL_EMPTY;
    g_pkt.board[5][4] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[5][6] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[6][4] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[6][5] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[6][6] = (uint8_t)CELL_MY_NORMAL;
    /* Put a 1x1 card in slot 0 (which is played, leaving NO 1-cell card in hand/deck!) */
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);
    w.ply2_discount_pct = 0;
    w.stages[1].pass_threshold = -10000;
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    ASSERT_TRUE(dec.breakdown.near_sp_score <= 0);
}

/* -------------------------------------------------------------------------- */
/* Test 12: PREVIEW_NONE Clear-Zone Relocation & Re-Planning (snap_092007)    */
/* -------------------------------------------------------------------------- */

static void test_fsm_preview_none_relocate_and_replan(void) {
    Tableturf_HAL_t hal = make_mock_hal();
    Tableturf_FSM_t fsm;
    int32_t i;
    int32_t card_r, card_c;
    int8_t target_r, target_c;
    int32_t dr, dc;

    Tableturf_FSM_Init(&fsm, &hal, NULL, NULL);
    ASSERT_EQ(fsm.timing.max_relocate_retries, 3);

    /* Build a Z-shaped Thunder-Point-like board:
     * - Bottom-left block: rows 8..23, cols 5..12 (with burning MY_SPECIAL at (23,5)!)
     * - Top-right block:   rows 1..16, cols 13..20 (wide EMPTY clear zone)
     * Place our territory near bottom-left and give a 3-cell L-card (Splat Bomb) in slot 0. */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 8, 23, 5, 12);
    fill_playable_rect(&g_pkt, 1, 16, 13, 20);
    g_pkt.seq_num = 100u;
    g_pkt.turn_left = 5u;
    g_pkt.my_sp = 1u;
    g_pkt.cursor_slot = 0;
    g_pkt.board_center_row = 13;
    g_pkt.board_center_col = 13;
    g_pkt.board[20][8] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[21][8] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[22][5] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[22][6] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[23][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[23][6] = (uint8_t)CELL_MY_NORMAL;

    g_pkt.hand[0].valid = 1u;
    g_pkt.hand[0].sp_cost = 1u;
    g_pkt.hand[0].cell_count = 3u;
    g_pkt.hand[0].grid[3][4] = (uint8_t)CARD_CELL_SPECIAL;
    g_pkt.hand[0].grid[4][3] = (uint8_t)CARD_CELL_NORMAL;
    g_pkt.hand[0].grid[4][4] = (uint8_t)CARD_CELL_NORMAL;

    /* 1. TURN_HAND -> computes placement & pushes initial open-loop macro */
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.active_decision.action_type, AI_ACTION_PLACE);
    target_r = fsm.active_decision.anchor_row;
    target_c = fsm.active_decision.anchor_col;

    /* Simulate open-loop slamming into bottom-left burning special corner (19, 2) -> PREVIEW_NONE */
    card_r = 19;
    card_c = 2;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* EXEC_MACRO -> WAIT_SETTLE */
    g_mock_tick += 150u;
    g_pkt.game_phase = (uint8_t)PHASE_TURN_BOARD;
    g_pkt.preview_row = TT_PREVIEW_NONE;
    g_pkt.preview_col = TT_PREVIEW_NONE;
    g_pkt.seq_num = 101u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* WAIT_SETTLE -> VISUAL_VERIFY */
    ASSERT_EQ(fsm.state, CTRL_VISUAL_VERIFY);

    /* 2. PREVIEW_NONE persists for preview_timeout_ms (300ms) in PHASE_TURN_BOARD:
     *    FSM MUST relocate to a clear zone (D-pad only, NO B cancel!) */
    g_pkt.seq_num = 102u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* starts preview_none timer */
    g_mock_tick += 300u;
    g_pkt.seq_num = 103u;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.relocate_retries, 1);
    ASSERT_TRUE(g_mock_q_len >= 2);
    dr = 0;
    dc = 0;
    for (i = 0; i < g_mock_q_len; ++i) {
        ASSERT_EQ(g_mock_q[i].btns, TT_BTN_NONE); /* must NOT press B or A */
        if (g_mock_q[i].hat == TT_HAT_DOWN) dr++;
        if (g_mock_q[i].hat == TT_HAT_UP) dr--;
        if (g_mock_q[i].hat == TT_HAT_RIGHT) dc++;
        if (g_mock_q[i].hat == TT_HAT_LEFT) dc--;
    }
    card_r += dr;
    card_c += dc;

    /* 3. Settle in clear zone -> Vision locks exact (card_r, card_c) -> FSM replans directly to target! */
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* EXEC_MACRO -> WAIT_SETTLE */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* WAIT_SETTLE -> VISUAL_VERIFY */
    g_pkt.seq_num = 104u;
    g_pkt.preview_row = (int8_t)card_r;
    g_pkt.preview_col = (int8_t)card_c;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.verify_retries, 1);
    dr = 0;
    dc = 0;
    for (i = 0; i < g_mock_q_len; ++i) {
        ASSERT_EQ(g_mock_q[i].btns, TT_BTN_NONE);
        if (g_mock_q[i].hat == TT_HAT_DOWN) dr++;
        if (g_mock_q[i].hat == TT_HAT_UP) dr--;
        if (g_mock_q[i].hat == TT_HAT_RIGHT) dc++;
        if (g_mock_q[i].hat == TT_HAT_LEFT) dc--;
    }
    card_r += dr;
    card_c += dc;
    ASSERT_EQ(card_r, (int32_t)target_r);
    ASSERT_EQ(card_c, (int32_t)target_c);

    /* 4. Arrive at exact target -> Vision confirms match -> FSM pushes A -> CTRL_WAIT_NEXT_TURN! */
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* EXEC_MACRO -> WAIT_SETTLE */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* WAIT_SETTLE -> VISUAL_VERIFY */
    g_pkt.seq_num = 105u;
    g_pkt.preview_row = target_r;
    g_pkt.preview_col = target_c;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);
    ASSERT_EQ(g_mock_q_len, 1);
    ASSERT_EQ(g_mock_q[0].btns, TT_BTN_A);

    /* 5. Exhaustion check: 3 persistent PREVIEW_NONE timeouts visit 3 distinct clear zones,
     *    then the 4th cleanly falls back to B cancel -> CTRL_IDLE! */
    Tableturf_FSM_Reset(&fsm);
    g_pkt.game_phase = (uint8_t)PHASE_TURN_HAND;
    g_pkt.seq_num = 200u;
    g_pkt.preview_row = TT_PREVIEW_NONE;
    g_pkt.preview_col = TT_PREVIEW_NONE;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    g_pkt.game_phase = (uint8_t)PHASE_TURN_BOARD;

    for (i = 0; i < 3; ++i) {
        g_mock_q_len = 0;
        Tableturf_FSM_Step(&fsm, &g_pkt); /* -> WAIT_SETTLE */
        g_mock_tick += 150u;
        Tableturf_FSM_Step(&fsm, &g_pkt); /* -> VISUAL_VERIFY */
        g_pkt.seq_num++;
        Tableturf_FSM_Step(&fsm, &g_pkt); /* start timer */
        g_mock_tick += 300u;
        g_pkt.seq_num++;
        Tableturf_FSM_Step(&fsm, &g_pkt); /* relocate! */
        ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
        ASSERT_EQ(fsm.relocate_retries, i + 1);
        ASSERT_TRUE(g_mock_q_len >= 2);
        ASSERT_EQ(g_mock_q[0].btns, TT_BTN_NONE);
    }
    /* All 3 tried clear-zone anchors must be pairwise distinct */
    ASSERT_TRUE(!(fsm.relocate_hist_r[0] == fsm.relocate_hist_r[1] &&
                  fsm.relocate_hist_c[0] == fsm.relocate_hist_c[1]));
    ASSERT_TRUE(!(fsm.relocate_hist_r[1] == fsm.relocate_hist_r[2] &&
                  fsm.relocate_hist_c[1] == fsm.relocate_hist_c[2]));
    ASSERT_TRUE(!(fsm.relocate_hist_r[0] == fsm.relocate_hist_r[2] &&
                  fsm.relocate_hist_c[0] == fsm.relocate_hist_c[2]));

    /* 4th timeout -> relocate retries exhausted -> B cancel -> CTRL_IDLE */
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* -> WAIT_SETTLE */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* -> VISUAL_VERIFY */
    g_pkt.seq_num++;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* start timer */
    g_mock_tick += 300u;
    g_pkt.seq_num++;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* B cancel! */
    ASSERT_EQ(fsm.state, CTRL_IDLE);
    ASSERT_EQ(g_mock_q_len, 1);
    ASSERT_EQ(g_mock_q[0].btns, TT_BTN_B);

    /* 6. Rejected-A anti-deadlock (snap_20261123_131655): if A is rejected and the game stays
     *    continuously in PHASE_TURN_BOARD after queue empties, WAIT_NEXT_TURN must press B and
     *    return to CTRL_IDLE instead of stranding AutoPilot in IDLE on TURN_BOARD! */
    Tableturf_FSM_Reset(&fsm);
    g_pkt.game_phase = (uint8_t)PHASE_TURN_HAND;
    g_pkt.seq_num = 300u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* IDLE -> EXEC_MACRO */
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* EXEC_MACRO -> WAIT_SETTLE */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* WAIT_SETTLE -> VISUAL_VERIFY */
    g_pkt.game_phase = (uint8_t)PHASE_TURN_BOARD;
    g_pkt.seq_num = 301u;
    g_pkt.preview_row = fsm.active_decision.anchor_row;
    g_pkt.preview_col = fsm.active_decision.anchor_col;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* confirms A -> CTRL_WAIT_NEXT_TURN */
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);
    ASSERT_EQ(g_mock_q_len, 1);
    ASSERT_EQ(g_mock_q[0].btns, TT_BTN_A);

    /* Queue empties, game still in PHASE_TURN_BOARD for 1500ms -> pushes B and resets to IDLE! */
    g_mock_q_len = 0;
    g_pkt.seq_num = 302u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* starts rejected-A timer */
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);
    g_mock_tick += 1500u;
    g_pkt.seq_num = 303u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* auto B-cancel! */
    ASSERT_EQ(fsm.state, CTRL_IDLE);
    ASSERT_EQ(g_mock_q_len, 1);
    ASSERT_EQ(g_mock_q[0].btns, TT_BTN_B);
}

static void test_fsm_rejected_move_blacklist_and_sp_toggle_fallback(void) {
    Tableturf_HAL_t hal = make_mock_hal();
    Tableturf_FSM_t fsm;
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    int8_t first_r, first_c, second_r, second_c;

    /* Prevent Active Pass from preempting the 1x1 test placements before blacklisting */
    w.stages[0].pass_threshold = -100000;
    w.stages[1].pass_threshold = -100000;
    w.stages[2].pass_threshold = -100000;
    Tableturf_FSM_Init(&fsm, &hal, &w, NULL);

    /* Case 1: 1500ms rejected-A blacklists #1 and picks #2 on next CTRL_IDLE tick */
    init_empty_packet(&g_pkt);
    g_pkt.seq_num = 400u;
    g_pkt.turn_left = 8u;
    g_pkt.board[5][5] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[5][6] = (uint8_t)CELL_EMPTY;
    g_pkt.board[6][5] = (uint8_t)CELL_EMPTY;
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);

    Tableturf_FSM_Step(&fsm, &g_pkt); /* IDLE -> EXEC_MACRO (#1) */
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.active_decision.action_type, (uint8_t)AI_ACTION_PLACE);
    first_r = fsm.active_decision.anchor_row;
    first_c = fsm.active_decision.anchor_col;

    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* EXEC_MACRO -> WAIT_SETTLE */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* WAIT_SETTLE -> VISUAL_VERIFY */
    g_pkt.game_phase = (uint8_t)PHASE_TURN_BOARD;
    g_pkt.seq_num = 401u;
    g_pkt.preview_row = first_r;
    g_pkt.preview_col = first_c;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* confirm A -> WAIT_NEXT_TURN */
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);

    g_mock_q_len = 0;
    g_pkt.seq_num = 402u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* start rejected-A timer */
    g_mock_tick += 1500u;
    g_pkt.seq_num = 403u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* auto B-cancel & blacklist */
    ASSERT_EQ(fsm.state, CTRL_IDLE);
    ASSERT_EQ(fsm.rejected_count, 1u);
    ASSERT_EQ(g_mock_q_len, 1);
    ASSERT_EQ(g_mock_q[0].btns, TT_BTN_B);

    /* Return to TURN_HAND -> must skip #1 and pick #2 */
    g_mock_q_len = 0;
    g_pkt.game_phase = (uint8_t)PHASE_TURN_HAND;
    g_pkt.seq_num = 404u;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.active_decision.action_type, (uint8_t)AI_ACTION_PLACE);
    second_r = fsm.active_decision.anchor_row;
    second_c = fsm.active_decision.anchor_col;
    ASSERT_TRUE(!(second_r == first_r && second_c == first_c));

    /* Case 2: Tableturf_FSM_NotifyMoveRejected enforces >=350ms guard, then B-cancels & blacklists */
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* -> WAIT_SETTLE */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* -> VISUAL_VERIFY */
    g_pkt.game_phase = (uint8_t)PHASE_TURN_BOARD;
    g_pkt.seq_num = 405u;
    g_pkt.preview_row = second_r;
    g_pkt.preview_col = second_c;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* confirm A -> WAIT_NEXT_TURN */
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);

    g_mock_q_len = 0;
    g_mock_tick += 100u;
    Tableturf_FSM_NotifyMoveRejected(&fsm); /* <350ms -> ignored */
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);
    ASSERT_EQ(fsm.rejected_count, 1u);
    ASSERT_EQ(g_mock_q_len, 0);

    g_mock_tick += 300u; /* total 400ms >= 350ms */
    Tableturf_FSM_NotifyMoveRejected(&fsm);
    ASSERT_EQ(fsm.state, CTRL_IDLE);
    ASSERT_EQ(fsm.rejected_count, 2u);
    ASSERT_EQ(g_mock_q_len, 1);
    ASSERT_EQ(g_mock_q[0].btns, TT_BTN_B);

    /* Both legal moves rejected -> fallback to AI_ACTION_PASS */
    g_mock_q_len = 0;
    g_pkt.game_phase = (uint8_t)PHASE_TURN_HAND;
    g_pkt.seq_num = 406u;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.active_decision.action_type, (uint8_t)AI_ACTION_PASS);

    /* Case 3: Turn decrement clears blacklist */
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* -> WAIT_NEXT_TURN */
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);
    g_pkt.turn_left = 7u;
    g_pkt.seq_num = 407u;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_IDLE);
    ASSERT_EQ(fsm.rejected_count, 0u);

    /* Case 4: SP-OFF toggle when special_active==1 falls back from rejected SP move to NM move */
    Tableturf_FSM_Reset(&fsm);
    w.stages[2].p_sp_unit = 0;
    w.stages[2].w_enemy_overwrite = 100;
    Tableturf_FSM_Init(&fsm, &hal, &w, NULL);

    init_empty_packet(&g_pkt);
    g_pkt.seq_num = 500u;
    g_pkt.turn_left = 1u;
    g_pkt.my_sp = 3u;
    g_pkt.special_active = 1u;
    g_pkt.cursor_slot = 0;
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[5][6] = (uint8_t)CELL_ENEMY_NORMAL; /* only legal with use_sp=1 */
    g_pkt.board[15][15] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[15][16] = (uint8_t)CELL_EMPTY;      /* only legal with use_sp=0 */
    set_card_1x1(&g_pkt.hand[0], 0, 0, 2u, false);

    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* picks SP (5,6), special_active already 1 -> EXEC_MACRO */
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.active_decision.use_sp, 1u);
    ASSERT_EQ(fsm.active_decision.anchor_row, 5);
    ASSERT_EQ(fsm.active_decision.anchor_col, 6);

    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* -> WAIT_SETTLE */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* -> VISUAL_VERIFY */
    g_pkt.game_phase = (uint8_t)PHASE_TURN_BOARD;
    g_pkt.seq_num = 501u;
    g_pkt.preview_row = 5;
    g_pkt.preview_col = 6;
    Tableturf_FSM_Step(&fsm, &g_pkt); /* confirm A -> WAIT_NEXT_TURN */
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);

    g_mock_q_len = 0;
    g_mock_tick += 400u;
    Tableturf_FSM_NotifyMoveRejected(&fsm); /* blacklist (5,6) SP */
    ASSERT_EQ(fsm.state, CTRL_IDLE);
    ASSERT_EQ(fsm.rejected_count, 1u);

    /* Back in TURN_HAND with special_active still 1 -> picks (15,16) NM and toggles Special OFF */
    g_mock_q_len = 0;
    g_pkt.game_phase = (uint8_t)PHASE_TURN_HAND;
    g_pkt.special_active = 1u;
    g_pkt.cursor_slot = 0;
    g_pkt.seq_num = 502u;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_WAIT_SPECIAL_ACK);
    ASSERT_EQ(fsm.active_decision.action_type, (uint8_t)AI_ACTION_PLACE);
    ASSERT_EQ(fsm.active_decision.use_sp, 0u);
    ASSERT_EQ(fsm.active_decision.anchor_row, 15);
    ASSERT_EQ(fsm.active_decision.anchor_col, 16);
    /* Slot 0 -> Special(5) = RIGHT, DOWN, DOWN + A (4 presses) */
    ASSERT_EQ(g_mock_q_len, 4);
    ASSERT_EQ(g_mock_q[3].btns, TT_BTN_A);

    /* Confirm Special OFF -> pushes normal PLACE macro -> EXEC_MACRO */
    g_mock_q_len = 0;
    g_pkt.seq_num = 503u;
    g_pkt.special_active = 0u;
    g_pkt.cursor_slot = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_TRUE(g_mock_q_len >= 1);
}

/* -------------------------------------------------------------------------- */
/* Test 13: V2.3 Margin Voronoi, Sealed Conservation, Clash & Double-Giant    */
/* -------------------------------------------------------------------------- */

static void test_v23_margin_voronoi_capacity_clash_and_mulligan(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t dec;
    AI_Decision_t moves[4];
    int32_t n;

    /* 1. Sealed-board territory conservation: when our backyard is completely sealed off
     * from enemy (has_contested_empty == false) and fits within turn capacity, painting a
     * 2x3 card inside my_excl MUST conserve territory (territory_score == 0, NOT negative!). */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 2, 5, 4, 8);   /* Enemy sealed pocket (20 cells) */
    fill_playable_rect(&g_pkt, 8, 12, 4, 8);  /* Our sealed backyard (25 cells) */
    g_pkt.board[3][6] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[10][6] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.turn_left = 6u; /* my_rem = 5 -> cap = 45 >= 24 empty cells */
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 3, 2u);
    w.ply2_discount_pct = 0;
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, AI_ACTION_PLACE);
    ASSERT_EQ(dec.breakdown.territory_score, 0);

    /* 2. Clash-exposed big-card de-greeding: isolate w_big_card on a 12-cell (3x4) normal card.
     * Placing away from de==1 gets full 12 * w_big_card, whereas touching de==1 strips
     * w_big_card from those clash-exposed cells so the safer placement strictly outscores! */
    w = *Tableturf_AI_GetDefaultWeights();
    w.ply2_discount_pct = 0;
    w.stages[0].w_area = 0;
    w.stages[0].w_advance = 0;
    w.stages[0].w_block = 0;
    w.stages[0].w_frontier = 0;
    w.stages[0].w_territory = 0;
    w.stages[0].w_sp_gain = 0;
    w.stages[0].w_near_sp = 0;
    w.stages[0].p_dead_hole_1 = 0;
    w.stages[0].p_dead_hole_2 = 0;
    w.stages[0].p_enemy_sp = 0;
    w.stages[0].w_sp_anchor = 0;
    w.stages[0].w_big_card = 100;
    w.stages[0].w_mobility = 0;
    w.stages[0].w_adversarial = 0;
    w.stages[0].p_sp_waste = 0;
    w.stages[0].pass_threshold = -10000;

    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 2, 16, 4, 10);
    g_pkt.turn_left = 11u;
    g_pkt.board[3][7] = (uint8_t)CELL_ENEMY_NORMAL; /* de==1 at rows 2..4, cols 6..8 */
    g_pkt.board[8][7] = (uint8_t)CELL_MY_NORMAL;    /* Can place 3x4 UP into row 4 (clash) or DOWN into rows 9..11 (safe) */
    set_card_rect(&g_pkt.hand[0], 0, 0, 3, 4, 4u);  /* 12-cell card */

    n = Tableturf_AI_ComputeTopMoves(&g_pkt, &w, moves, 2);
    ASSERT_TRUE(n >= 1);
    ASSERT_EQ(moves[0].total_score, 1200); /* 12 safe cells * 100 = 1200 */
    ASSERT_TRUE(moves[0].anchor_row >= 5); /* Avoids de==1 row 4! */

    /* 3. Double-giant Mulligan guard: keep two >=12-cell giants even when sum < 40,
     * while still redrawing sum < 40 hands that lack two >=12-cell openers. */
    init_empty_packet(&g_pkt);
    g_pkt.game_phase = (uint8_t)PHASE_MULLIGAN;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 7, 5u); /* 14 */
    set_card_rect(&g_pkt.hand[1], 0, 0, 1, 2, 1u); /* 2 */
    set_card_rect(&g_pkt.hand[2], 0, 0, 3, 4, 4u); /* 12 */
    set_card_rect(&g_pkt.hand[3], 0, 0, 2, 4, 3u); /* 8  -> sum = 36 < 40, TWO >=12 giants! */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, AI_ACTION_MULLIGAN_KEEP);

    /* Replace second 12c with 10c -> sum = 34 < 40, only ONE >=12 giant -> REDRAW! */
    set_card_rect(&g_pkt.hand[2], 0, 0, 2, 5, 4u); /* 10 */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, AI_ACTION_MULLIGAN_REDRAW);

    /* [11, 10, 9, 8] -> sum = 38 < 40, ZERO >=12 giants -> REDRAW! */
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 5, 4u); /* 10 */
    set_card_rect(&g_pkt.hand[1], 0, 0, 2, 5, 4u); /* 10 */
    set_card_rect(&g_pkt.hand[2], 0, 0, 3, 3, 4u); /* 9 */
    set_card_rect(&g_pkt.hand[3], 0, 0, 2, 4, 3u); /* 8 -> sum = 37 */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, AI_ACTION_MULLIGAN_REDRAW);
}

/* -------------------------------------------------------------------------- */
/* Test 14: V2.4 L1 Pass-SP Fix, Hand Mobility/Urgency & SP Waste Guard       */
/* -------------------------------------------------------------------------- */

static void test_v24_l1_pass_sp_bugfix_mobility_and_sp_waste(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t dec;
    AI_Decision_t moves[4];
    int32_t n, r, c;

    /* 1. Turn-2 Pass-Into-SP-Nuke with already-affordable 5 SP (real 224227 Turn 2 regression):
     * All 4 cards have nm==0 (no EMPTY cells), only SP moves exist on ENEMY_NORMAL around (5,5).
     * Playing 5-SP finisher S1 now leaves sp_after==0 -> Turn 1 forced Pass (-100000).
     * Passing Turn 2 (discarding small S0) and firing S1 SP on Turn 1 MUST win! */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 2, 8, 2, 8);
    for (r = 2; r <= 8; ++r) {
        for (c = 2; c <= 8; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL;
        }
    }
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.turn_left = 2u;
    g_pkt.my_sp = 5u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 4, 3u); /* 8c / 3sp (nm==0) */
    set_card_rect(&g_pkt.hand[1], 0, 0, 2, 7, 5u); /* 14c / 5sp finisher (nm==0) */
    set_card_rect(&g_pkt.hand[2], 0, 0, 2, 5, 4u); /* 10c / 4sp (nm==0) */
    set_card_rect(&g_pkt.hand[3], 0, 0, 3, 4, 5u); /* 12c / 5sp (nm==0) */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, AI_ACTION_PASS);
    ASSERT_EQ(dec.card_slot, 0); /* Discards smallest 8c card, keeps 14c finisher for Turn 1! */

    /* 2. Hand mobility brick prevention (isolated w_mobility):
     * 3x7 open pocket at rows 6..8, cols 4..10 anchored by MY_NORMAL along row 5.
     * Slot 0 is 3x3 (9c) and Slot 1 is 2x4 (8c).
     * Placing 3x3 in middle cols 5..7 leaves at most 3x3 pockets -> bricks 2x4 (after_nm==0)!
     * Placing 3x3 cleanly at edge col 4 or col 8 leaves a 3x4 pocket -> preserves 2x4! */
    w = *Tableturf_AI_GetDefaultWeights();
    w.ply2_discount_pct = 0;
    w.stages[1].w_area = 100;
    w.stages[1].w_advance = 0;
    w.stages[1].w_block = 0;
    w.stages[1].w_frontier = 0;
    w.stages[1].w_territory = 0;
    w.stages[1].w_sp_gain = 0;
    w.stages[1].w_near_sp = 0;
    w.stages[1].p_dead_hole_1 = 0;
    w.stages[1].p_dead_hole_2 = 0;
    w.stages[1].p_enemy_sp = 0;
    w.stages[1].w_sp_anchor = 0;
    w.stages[1].w_big_card = 0;
    w.stages[1].w_mobility = 120;
    w.stages[1].w_adversarial = 0;
    w.stages[1].pass_threshold = -10000;

    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 5, 8, 4, 10);
    for (c = 4; c <= 10; ++c) {
        g_pkt.board[5][c] = (uint8_t)CELL_MY_NORMAL;
    }
    g_pkt.turn_left = 7u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 3, 3, 4u); /* 3x3 (9c) */
    set_card_rect(&g_pkt.hand[1], 0, 0, 2, 4, 3u); /* 2x4 (8c) */
    n = Tableturf_AI_ComputeTopMoves(&g_pkt, &w, moves, 4);
    ASSERT_TRUE(n >= 2);
    ASSERT_EQ(moves[0].card_slot, 0);
    ASSERT_TRUE(moves[0].anchor_col == 4 || moves[0].anchor_col == 8);
    ASSERT_TRUE(moves[0].breakdown.mobility_score >= 0);

    /* 3. Mid-game low-overwrite SP waste penalty:
     * At turn_left=6 with non-surplus my_sp=3, an SP attack overwriting 0 enemy tiles and gaining
     * 0 SP incurs p_sp_waste in sp_cost_penalty! */
    w = *Tableturf_AI_GetDefaultWeights();
    w.ply2_discount_pct = 0;
    w.stages[1].p_sp_unit = 100;
    w.stages[1].p_sp_waste = 600;
    init_empty_packet(&g_pkt);
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[5][6] = (uint8_t)CELL_MY_NORMAL; /* Surrounded by WALL: only SP overwrite is legal */
    g_pkt.turn_left = 6u;
    g_pkt.my_sp = 3u;
    set_card_1x1(&g_pkt.hand[0], 0, 0, 3u, false);
    n = Tableturf_AI_ComputeTopMoves(&g_pkt, &w, moves, 1);
    ASSERT_EQ(n, 1);
    ASSERT_EQ(moves[0].use_sp, 1);
    ASSERT_EQ(moves[0].breakdown.sp_cost_penalty, 3 * 100 + 600);
}

static void test_v25_l2_adversarial_clash_nuke_and_endgame_dfs(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t moves[8];
    AI_Decision_t best;
    int32_t n;
    int32_t safe_idx = -1;
    int32_t exposed_idx = -1;
    int32_t i;

    /* 1. Stage 1.75 Adversarial Exposure Penalty:
     * With enemy_sp=5 known via DeckSummary_t, a move placing normal cells inside distance <= 2
     * of a live ENEMY_SPECIAL incurs a negative adversarial_score compared to an equal safe move. */
    w.stages[1].w_territory = 0;
    w.stages[1].w_mobility = 0;
    w.stages[1].w_frontier = 0;
    w.stages[1].w_advance = 0;
    w.stages[1].w_adversarial = 120;
    w.stages[1].p_dead_hole_1 = 0;
    w.stages[1].p_dead_hole_2 = 0;
    w.stages[1].w_near_sp = 0;
    w.stages[1].w_sp_anchor = 0;

    init_empty_packet(&g_pkt);
    /* Isolated 2x2 Safe Pocket (4..5, 4..5) and Exposed Pocket (9..10, 9..10) => exact pool=2 */
    fill_playable_rect(&g_pkt, 4, 5, 4, 5);
    g_pkt.board[4][3] = (uint8_t)CELL_MY_NORMAL;
    fill_playable_rect(&g_pkt, 9, 10, 9, 10);
    g_pkt.board[9][8] = (uint8_t)CELL_MY_NORMAL;
    fill_playable_rect(&g_pkt, 11, 14, 11, 14);
    g_pkt.board[11][11] = (uint8_t)CELL_ENEMY_SPECIAL;
    g_pkt.board[12][11] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.turn_left = 6u;
    g_pkt.my_sp = 0u;
    g_pkt.deck_info.enemy_sp = 5u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 2, 3u);

    n = Tableturf_AI_ComputeTopMoves(&g_pkt, &w, moves, 8);
    ASSERT_EQ(n, 2);
    for (i = 0; i < n; ++i) {
        if (moves[i].anchor_row == 4 && moves[i].anchor_col == 4) {
            safe_idx = i;
        }
        if (moves[i].anchor_row == 9 && moves[i].anchor_col == 9) {
            exposed_idx = i;
        }
    }
    ASSERT_TRUE(safe_idx >= 0);
    ASSERT_TRUE(exposed_idx >= 0);
    ASSERT_TRUE(moves[exposed_idx].breakdown.adversarial_score < 0);
    ASSERT_TRUE(moves[safe_idx].total_score > moves[exposed_idx].total_score);

    /* 2. Endgame DFS (Turns 4..2) Root Strategic Pass-Into-SP Finisher:
     * At turn_left=2, my_sp=2, hand[0] is a tiny 1x1 card (sp_cost=1) that only paints 1 empty cell,
     * while hand[1] is a 3x3 card (sp_cost=3) that can SP-overwrite 9 ENEMY_NORMAL cells once unlocked.
     * Endgame DFS must choose AI_ACTION_PASS discarding hand[0] to unleash hand[1] on Turn 1. */
    w = *Tableturf_AI_GetDefaultWeights();
    init_empty_packet(&g_pkt);
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[5][6] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[5][7] = (uint8_t)CELL_EMPTY;
    {
        int32_t r, c;
        for (r = 6; r <= 8; ++r) {
            for (c = 6; c <= 8; ++c) {
                g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL;
            }
        }
    }
    g_pkt.turn_left = 2u;
    g_pkt.my_sp = 2u;
    g_pkt.deck_info.enemy_sp = 0u;
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);
    set_card_rect(&g_pkt.hand[1], 0, 0, 3, 3, 3u);

    best = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(best.action_type, (uint8_t)AI_ACTION_PASS);
    ASSERT_EQ(best.card_slot, 0u);

    /* 3. Turns 3 & 4 Endgame full-board sanity check with 4 multi-cell cards */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 2, 16, 3, 14);
    g_pkt.board[13][8] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[12][8] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[5][8] = (uint8_t)CELL_ENEMY_SPECIAL;
    g_pkt.board[6][8] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.turn_left = 3u;
    g_pkt.my_sp = 4u;
    g_pkt.deck_info.enemy_sp = 3u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 3, 4, 5u);
    set_card_rect(&g_pkt.hand[1], 0, 0, 2, 4, 3u);
    set_card_rect(&g_pkt.hand[2], 0, 0, 2, 3, 2u);
    set_card_rect(&g_pkt.hand[3], 0, 0, 2, 2, 1u);

    best = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_TRUE(
        best.action_type == (uint8_t)AI_ACTION_PLACE ||
        best.action_type == (uint8_t)AI_ACTION_PASS
    );
    ASSERT_TRUE(best.card_slot < 4u);

    g_pkt.turn_left = 4u;
    best = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_TRUE(
        best.action_type == (uint8_t)AI_ACTION_PLACE ||
        best.action_type == (uint8_t)AI_ACTION_PASS
    );
    ASSERT_TRUE(best.card_slot < 4u);
}

static void test_v30_nnue_features_symmetry_and_quantized_eval(void) {
    TableturfStatePacket_t pkt_b;
    int16_t feat_a[TT_NNUE_INPUT_DIM];
    int16_t feat_b[TT_NNUE_INPUT_DIM];
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t d_def_a, d_def_b, d_zero;
    int32_t val, i;

    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 3, 14, 3, 14);
    g_pkt.board[12][12] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[12][11] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[5][5] = (uint8_t)CELL_ENEMY_SPECIAL;
    g_pkt.board[5][6] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.turn_left = 10u;
    g_pkt.my_sp = 2u;
    g_pkt.deck_info.enemy_sp = 2u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 3, 3u);
    set_card_rect(&g_pkt.hand[1], 0, 0, 3, 3, 4u);

    /* Exact 180-deg rotated + perspective-swapped copy around center (17, 17) */
    init_empty_packet(&pkt_b);
    fill_playable_rect(&pkt_b, 3, 14, 3, 14);
    pkt_b.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    pkt_b.board[5][6] = (uint8_t)CELL_MY_NORMAL;
    pkt_b.board[12][12] = (uint8_t)CELL_ENEMY_SPECIAL;
    pkt_b.board[12][11] = (uint8_t)CELL_ENEMY_NORMAL;
    pkt_b.turn_left = 10u;
    pkt_b.my_sp = 2u;
    pkt_b.deck_info.enemy_sp = 2u;
    set_card_rect(&pkt_b.hand[0], 0, 0, 2, 3, 3u);
    set_card_rect(&pkt_b.hand[1], 0, 0, 3, 3, 4u);

    Tableturf_NNUE_ExtractFeatures(&g_pkt, feat_a);
    Tableturf_NNUE_ExtractFeatures(&pkt_b, feat_b);

    for (i = 0; i < TT_NNUE_INPUT_DIM; ++i) {
        ASSERT_TRUE(feat_a[i] >= -127 && feat_a[i] <= 127);
        ASSERT_EQ(feat_a[i], feat_b[i]);
    }

    val = Tableturf_NNUE_EvaluateFeatures(feat_a, g_pkt.turn_left);
    ASSERT_TRUE(val >= -4000 && val <= 4000);
    ASSERT_EQ(val, Tableturf_NNUE_EvaluateState(&g_pkt));
    ASSERT_EQ(val, Tableturf_NNUE_EvaluateState(&pkt_b));

    d_def_a = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    d_def_b = Tableturf_AI_ComputeBestMove(&pkt_b, NULL);
    ASSERT_EQ(d_def_a.action_type, (uint8_t)AI_ACTION_PLACE);
    ASSERT_EQ(d_def_b.action_type, (uint8_t)AI_ACTION_PLACE);
    ASSERT_EQ(d_def_a.card_slot, d_def_b.card_slot);
    ASSERT_EQ(d_def_a.use_sp, d_def_b.use_sp);
    ASSERT_TRUE(Tableturf_AI_IsPlacementLegal(
        &g_pkt, d_def_a.card_slot, d_def_a.rotation, d_def_a.use_sp, d_def_a.anchor_row, d_def_a.anchor_col
    ));
    ASSERT_TRUE(Tableturf_AI_IsPlacementLegal(
        &pkt_b, d_def_b.card_slot, d_def_b.rotation, d_def_b.use_sp, d_def_b.anchor_row, d_def_b.anchor_col
    ));
    if (d_def_a.card_slot == 1u) {
        ASSERT_EQ((int32_t)d_def_a.anchor_row + (int32_t)d_def_b.anchor_row + 2, 17);
        ASSERT_EQ((int32_t)d_def_a.anchor_col + (int32_t)d_def_b.anchor_col + 2, 17);
    }
    ASSERT_TRUE(d_def_a.breakdown.nnue_score != 0);

    w.stages[0].w_nnue = 0;
    w.stages[1].w_nnue = 0;
    w.stages[2].w_nnue = 0;
    d_zero = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(d_zero.action_type, (uint8_t)AI_ACTION_PLACE);
    ASSERT_EQ(d_zero.breakdown.nnue_score, 0);
}

static void test_v31_dehoard_micro_sp_guard_and_threat0_pass_symmetry(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t moves[4];
    AI_Decision_t best;
    int32_t n, c;

    /* 1. Micro-SP p_sp_waste guard: on turn_left=5 (non-surplus my_sp=2), a 3c/1sp SP attack
     * that only overwrites 2 enemy cells and regains 1 SP still incurs p_sp_waste (cannot bypass
     * via sp_gained==1) AND triggers extra guard when a 12c/3sp card is waiting at my_sp+1. */
    w.ply2_discount_pct = 0;
    w.stages[1].p_sp_unit = 100;
    w.stages[1].p_sp_waste = 450;
    w.stages[1].w_nnue = 0;
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 4, 8, 4, 8);
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[4][5] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[4][6] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[5][4] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[6][4] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[6][5] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[5][6] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[6][6] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[4][4] = (uint8_t)CELL_EMPTY; /* Empty 8th nb so 3c at (4,4)..(5,6) fills (5,5) to 8/8! */
    g_pkt.turn_left = 5u;
    g_pkt.my_sp = 2u;
    /* Slot 0: 3c/1sp angled card that hits (4,4) + overwrites (5,6),(6,6) */
    g_pkt.hand[0].valid = 1u;
    g_pkt.hand[0].sp_cost = 1u;
    g_pkt.hand[0].cell_count = 3u;
    g_pkt.hand[0].grid[0][0] = (uint8_t)CARD_CELL_NORMAL; /* (4,4) */
    g_pkt.hand[0].grid[1][2] = (uint8_t)CARD_CELL_NORMAL; /* (5,6) */
    g_pkt.hand[0].grid[2][2] = (uint8_t)CARD_CELL_NORMAL; /* (6,6) */
    /* Slot 1: 12c/3sp waiting at sp == my_sp + 1 */
    set_card_rect(&g_pkt.hand[1], 0, 0, 3, 4, 3u);
    n = Tableturf_AI_ComputeTopMoves(&g_pkt, &w, moves, 4);
    ASSERT_TRUE(n >= 1);
    for (c = 0; c < n; ++c) {
        if (moves[c].card_slot == 0u && moves[c].use_sp == 1u) {
            ASSERT_TRUE(moves[c].breakdown.sp_cost_penalty >= 100 + 450);
            break;
        }
    }
    ASSERT_TRUE(c < n);

    /* 2. Shared-pocket big-card mobility exemption: 3x4 (12c) card occupying a 3x5 pocket
     * alongside a remaining 2x5 (10c) card receives 3x gentler squeeze penalty (cc*mob / 6)
     * than a 1x1 card squeezing the pocket. */
    w = *Tableturf_AI_GetDefaultWeights();
    w.ply2_discount_pct = 0;
    w.stages[1].w_mobility = 120;
    w.stages[1].w_nnue = 0;
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 5, 8, 4, 8);
    for (c = 4; c <= 8; ++c) {
        g_pkt.board[5][c] = (uint8_t)CELL_MY_NORMAL;
    }
    g_pkt.turn_left = 7u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 3, 4, 5u); /* 12c */
    set_card_rect(&g_pkt.hand[1], 0, 0, 2, 5, 4u); /* 10c */
    n = Tableturf_AI_ComputeTopMoves(&g_pkt, &w, moves, 4);
    ASSERT_TRUE(n >= 1);
    for (c = 0; c < n; ++c) {
        if (moves[c].card_slot == 0u) {
            /* With 3x divisor, 10*120/6 = 200 (instead of 600!) */
            ASSERT_TRUE(moves[c].breakdown.mobility_score >= -200);
            break;
        }
    }
    ASSERT_TRUE(c < n);

    /* 3. Turn 3 threat_cnt == 0 crowded board: enemy can only pass (en_sp=0 and no legal enemy moves),
     * while we can play 1x2 normal (+2 cells + 1 SP) or Pass (0 cells + 1 SP).
     * Symmetric NNUE fallback MUST NOT let Pass hallucinate a +NNUE swing over Place! */
    w = *Tableturf_AI_GetDefaultWeights();
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 5, 6, 5, 7);
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL; /* 3 empty cells: (5,6),(5,7) + walled enemy corner */
    fill_playable_rect(&g_pkt, 9, 9, 9, 10);
    g_pkt.board[9][9] = (uint8_t)CELL_ENEMY_NORMAL; /* 1 empty cell (9,10) -> min enemy template 6c won't fit */
    g_pkt.turn_left = 3u;
    g_pkt.my_sp = 0u;
    g_pkt.deck_info.enemy_sp = 0u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 1, 2, 1u);
    best = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(best.action_type, (uint8_t)AI_ACTION_PLACE);

    /* 4. Double-giant Mulligan 36-cell floor: [12, 3, 12, 3] (sum=30) -> REDRAW; [14, 2, 12, 8] (sum=36) -> KEEP */
    init_empty_packet(&g_pkt);
    g_pkt.game_phase = (uint8_t)PHASE_MULLIGAN;
    set_card_rect(&g_pkt.hand[0], 0, 0, 3, 4, 5u);
    set_card_1x1(&g_pkt.hand[1], 0, 0, 1u, false);
    g_pkt.hand[1].cell_count = 3u;
    g_pkt.hand[1].grid[0][1] = (uint8_t)CARD_CELL_NORMAL;
    g_pkt.hand[1].grid[0][2] = (uint8_t)CARD_CELL_NORMAL;
    set_card_rect(&g_pkt.hand[2], 0, 0, 3, 4, 5u);
    set_card_1x1(&g_pkt.hand[3], 0, 0, 1u, false);
    g_pkt.hand[3].cell_count = 3u;
    g_pkt.hand[3].grid[0][1] = (uint8_t)CARD_CELL_NORMAL;
    g_pkt.hand[3].grid[0][2] = (uint8_t)CARD_CELL_NORMAL;
    best = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(best.action_type, (uint8_t)AI_ACTION_MULLIGAN_REDRAW);
}

static void test_v32_compact_smallsquare_discard_endgame_and_sp_discipline(void) {
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    AI_Decision_t dec;
    TableturfStatePacket_t pkt_b;
    int16_t feat_small[TT_NNUE_INPUT_DIM];
    int16_t feat_sym[TT_NNUE_INPUT_DIM];
    int16_t feat_big[TT_NNUE_INPUT_DIM];
    int32_t r, c, i;

    /* 1. Compact-board (10x10, 100 playable cells) Mulligan:
     * Balanced 29c hand [10, 5, 2, 12] -> KEEP; 4-giant 52c hand [12, 12, 10, 18] -> REDRAW. */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 5, 14, 5, 14);
    g_pkt.game_phase = (uint8_t)PHASE_MULLIGAN;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 5, 4u); /* 10 */
    set_card_rect(&g_pkt.hand[1], 0, 0, 1, 5, 2u); /* 5 */
    set_card_rect(&g_pkt.hand[2], 0, 0, 1, 2, 1u); /* 2 */
    set_card_rect(&g_pkt.hand[3], 0, 0, 3, 4, 4u); /* 12 */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, (uint8_t)AI_ACTION_MULLIGAN_KEEP);

    set_card_rect(&g_pkt.hand[0], 0, 0, 3, 4, 4u); /* 12 */
    set_card_rect(&g_pkt.hand[1], 0, 0, 3, 4, 4u); /* 12 */
    set_card_rect(&g_pkt.hand[2], 0, 0, 2, 5, 4u); /* 10 */
    set_card_rect(&g_pkt.hand[3], 0, 0, 3, 6, 6u); /* 18 */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, (uint8_t)AI_ACTION_MULLIGAN_REDRAW);

    /* 2. Smart Pass Discard on cramped board (dead 18c brick discarding vs protecting 5c/2sp):
     * 3x5 all-ENEMY_NORMAL zone -> 4x5 (minus 2 = 18c/6sp) cannot fit geometrically,
     * whereas 1x5 (5c/2sp) and 2x4 (8c/3sp) fit via SP once SP reaches 2..3. */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 5, 7, 5, 9);
    for (r = 5; r <= 7; ++r) {
        for (c = 5; c <= 9; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL;
        }
    }
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.turn_left = 6u;
    g_pkt.my_sp = 1u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 4, 5, 6u);
    g_pkt.hand[0].grid[0][0] = (uint8_t)CARD_CELL_EMPTY;
    g_pkt.hand[0].grid[0][1] = (uint8_t)CARD_CELL_EMPTY;
    g_pkt.hand[0].cell_count = 18u; /* Geometrically unfittable 18c/6sp brick */
    set_card_rect(&g_pkt.hand[1], 0, 0, 2, 7, 5u); /* Also geometrically unfittable (len 7 > 5) */
    set_card_rect(&g_pkt.hand[2], 0, 0, 1, 5, 2u); /* Fits via SP at sp_next=2 */
    set_card_rect(&g_pkt.hand[3], 0, 0, 2, 4, 3u); /* Fits via SP at sp=3 */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, (uint8_t)AI_ACTION_PASS);
    ASSERT_TRUE(dec.card_slot == 0u || dec.card_slot == 1u); /* Discards dead brick, keeps 5c & 8c */

    /* 3. Turn-2 Endgame Overwrite Accuracy (enemy_sp=0):
     * 2-turn combo (12c/3sp SP on (5..7,6..9) unlocking (8..10,6..8) for 9c NM = +33 net)
     * MUST beat PASS -> 15c/4sp SP on (5..7,6..10) (+30 net)! */
    init_empty_packet(&g_pkt);
    for (r = 5; r <= 7; ++r) {
        for (c = 6; c <= 10; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL;
        }
    }
    for (r = 8; r <= 10; ++r) {
        for (c = 6; c <= 8; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_EMPTY;
        }
    }
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.turn_left = 2u;
    g_pkt.my_sp = 3u;
    g_pkt.deck_info.enemy_sp = 0u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 3, 4, 3u); /* 12c / 3sp */
    set_card_rect(&g_pkt.hand[1], 0, 0, 3, 5, 4u); /* 15c / 4sp */
    set_card_rect(&g_pkt.hand[2], 0, 0, 3, 3, 4u); /* 9c / 4sp */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, (uint8_t)AI_ACTION_PLACE);
    ASSERT_EQ(dec.card_slot, 0u);
    ASSERT_EQ(dec.use_sp, 1u);

    /* 4. Turn-3 Active-Pass must not short-circuit before Endgame DFS:
     * With pass_threshold=900 (< 10000), 1-Ply scores are below pass_score yet T3 SP+NM wins cleanly. */
    w = *Tableturf_AI_GetDefaultWeights();
    w.stages[1].pass_threshold = 900;
    w.stages[1].w_nnue = 0;
    w.stages[2].w_nnue = 0;
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 5, 10, 5, 10);
    for (r = 6; r <= 8; ++r) {
        for (c = 6; c <= 8; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL;
        }
    }
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[5][6] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.turn_left = 3u;
    g_pkt.my_sp = 5u;
    g_pkt.deck_info.enemy_sp = 0u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 3, 3, 5u); /* 9c / 5sp */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, &w);
    ASSERT_EQ(dec.action_type, (uint8_t)AI_ACTION_PLACE);

    /* 5. Turn-4 Bricked Strategic Pass:
     * All normal moves bricked (0 empty cells), weak 2c/3sp SP drains SP to 0 -> forced passes,
     * whereas Pass at T4 unlocks 16c/4sp finisher at T3. */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 5, 9, 5, 9);
    for (r = 5; r <= 9; ++r) {
        for (c = 5; c <= 9; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL;
        }
    }
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.turn_left = 4u;
    g_pkt.my_sp = 3u;
    g_pkt.deck_info.enemy_sp = 0u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 1, 2, 3u); /* 2c / 3sp weak SP */
    set_card_rect(&g_pkt.hand[1], 0, 0, 4, 4, 4u); /* 16c / 4sp finisher unlocked on Pass */
    dec = Tableturf_AI_ComputeBestMove(&g_pkt, NULL);
    ASSERT_EQ(dec.action_type, (uint8_t)AI_ACTION_PASS);
    ASSERT_EQ(dec.card_slot, 0u);

    /* 6. NNUE Board-Size Feature & 180-deg Symmetry: feat[63] reflects compact vs standard size. */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 5, 14, 5, 14); /* 10x10 = 100c */
    g_pkt.board[12][7] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[7][12] = (uint8_t)CELL_ENEMY_SPECIAL;
    g_pkt.turn_left = 10u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 3, 2u);
    Tableturf_NNUE_ExtractFeatures(&g_pkt, feat_small);

    init_empty_packet(&pkt_b);
    fill_playable_rect(&pkt_b, 5, 14, 5, 14);
    pkt_b.board[7][12] = (uint8_t)CELL_MY_SPECIAL;
    pkt_b.board[12][7] = (uint8_t)CELL_ENEMY_SPECIAL;
    pkt_b.turn_left = 10u;
    set_card_rect(&pkt_b.hand[0], 0, 0, 2, 3, 2u);
    Tableturf_NNUE_ExtractFeatures(&pkt_b, feat_sym);
    for (i = 0; i < TT_NNUE_INPUT_DIM; ++i) {
        ASSERT_TRUE(feat_small[i] >= -127 && feat_small[i] <= 127);
        ASSERT_EQ(feat_small[i], feat_sym[i]);
    }

    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 2, 17, 2, 16); /* 16x15 = 240c */
    g_pkt.board[15][9] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[4][9] = (uint8_t)CELL_ENEMY_SPECIAL;
    g_pkt.turn_left = 10u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 3, 2u);
    Tableturf_NNUE_ExtractFeatures(&g_pkt, feat_big);
    ASSERT_TRUE(feat_small[63] >= 44 && feat_small[63] <= 52);
    ASSERT_TRUE(feat_big[63] >= 113 && feat_big[63] <= 121);
    ASSERT_TRUE(feat_big[63] > feat_small[63] + 50);
}

static void test_v33_phase1_context_rom_bilateral_and_fsm(void) {
    AI_MatchContext_t ctx;
    Tableturf_HAL_t hal = make_mock_hal();
    Tableturf_FSM_t fsm;
    AI_Decision_t dec_default, dec_none, dec_bi, dec_wc, top[4];
    const TT_RomCard_t *rc;
    const TT_RomNpc_t *npc;
    uint16_t idx;
    uint8_t n_idx;
    int32_t cnt;

    /* 1. Protocol & ABI size locks */
    ASSERT_EQ(sizeof(TableturfStatePacket_t), TT_PACKET_SIZE);
    ASSERT_EQ(Tableturf_AI_MatchContextSize(), sizeof(AI_MatchContext_t));
    ASSERT_EQ(Tableturf_AI_GetRomCatalogCrc32(), TT_ROM_CATALOG_CRC32);

    /* 2. ROM catalog bounds, card/NPC invariants & Mirror Jellyfish index */
    for (idx = 0u; idx < TT_ROM_CARD_COUNT; ++idx) {
        rc = Tableturf_AI_GetRomCard(idx);
        ASSERT_TRUE(rc != NULL);
        ASSERT_EQ(rc->card_number, (uint16_t)(idx + 1u));
        ASSERT_TRUE(rc->cell_count >= 1u && rc->cell_count <= 18u);
        ASSERT_TRUE(rc->sp_cost <= 6u);
    }
    ASSERT_TRUE(Tableturf_AI_GetRomCard((uint16_t)TT_ROM_CARD_COUNT) == NULL);

    for (n_idx = 0u; n_idx < TT_ROM_NPC_COUNT; ++n_idx) {
        uint8_t k;
        npc = Tableturf_AI_GetRomNpc(n_idx);
        ASSERT_TRUE(npc != NULL);
        ASSERT_TRUE(npc->lv3_ai_style <= (uint8_t)AI_NPC_STYLE_ACCUMULATE_SPECIAL);
        for (k = 0u; k < 15u; ++k) {
            ASSERT_TRUE(npc->card_indices[k] < TT_ROM_CARD_COUNT);
        }
    }
    ASSERT_TRUE(Tableturf_AI_GetRomNpc((uint8_t)TT_ROM_NPC_COUNT) == NULL);

    /* 3. InitMatchContext defaults & feature flag modes */
    Tableturf_AI_InitMatchContext(&ctx);
    ASSERT_EQ(ctx.struct_size, sizeof(AI_MatchContext_t));
    ASSERT_EQ(ctx.own_deck.valid, 0u);
    ASSERT_EQ(ctx.enemy_belief.mode, (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY);
    ASSERT_EQ(ctx.enemy_belief.official_npc_idx, TT_ROM_NPC_UNKNOWN);
    ASSERT_EQ(ctx.enemy_belief.aggression_est, 50u);
    ASSERT_EQ(ctx.budget.feature_flags, TT_FEAT_PHASE1_DEFAULT);

    /* 4. Real enemy pool (OFFICIAL_NPC + played_mask, MIRROR, PASSERBY) vs NONE_EXPLICIT */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 3, 17, 3, 17);
    g_pkt.board[14][10] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[13][10] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[6][10] = (uint8_t)CELL_ENEMY_SPECIAL;
    g_pkt.board[7][10] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.turn_left = 7u;
    g_pkt.my_sp = 3u;
    g_pkt.deck_info.enemy_sp = 3u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 3, 2u);
    set_card_rect(&g_pkt.hand[1], 0, 0, 3, 2, 3u);

    ctx.enemy_belief.mode = (uint8_t)AI_ENEMY_MODE_OFFICIAL_NPC;
    ctx.enemy_belief.official_npc_idx = 0u;
    ctx.enemy_belief.played_mask = 0x7FFFu; /* all marked played -> safe full-deck fallback */
    dec_default = Tableturf_AI_ComputeBestMoveEx(&g_pkt, NULL, &ctx);
    ASSERT_EQ(dec_default.action_type, (uint8_t)AI_ACTION_PLACE);

    npc = Tableturf_AI_GetRomNpc(0u);
    ctx.own_deck.valid = 1u;
    memcpy(ctx.own_deck.card_indices, npc->card_indices, sizeof(ctx.own_deck.card_indices));
    ctx.enemy_belief.mode = (uint8_t)AI_ENEMY_MODE_MIRROR;
    ctx.enemy_belief.official_npc_idx = TT_ROM_MIRROR_NPC_IDX;
    ctx.enemy_belief.played_mask = 0u;
    cnt = Tableturf_AI_ComputeTopMovesEx(&g_pkt, NULL, &ctx, top, 4);
    ASSERT_TRUE(cnt >= 1);
    ASSERT_EQ(top[0].action_type, (uint8_t)AI_ACTION_PLACE);

    ctx.enemy_belief.mode = (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY;
    ctx.enemy_belief.obs_turns = 4u;
    ctx.enemy_belief.obs_nosp_3sp_cnt = 1u;
    ctx.enemy_belief.obs_avg_cells_x10 = 110u;
    ctx.enemy_belief.obs_heavy_12c_cnt = 2u;
    ctx.budget.feature_flags = TT_FEAT_PHASE1_DEFAULT | TT_FEAT_PASSERBY_WORSTCASE;
    dec_wc = Tableturf_AI_ComputeBestMoveEx(&g_pkt, NULL, &ctx);
    ASSERT_EQ(dec_wc.action_type, (uint8_t)AI_ACTION_PLACE);

    ctx.budget.feature_flags = TT_FEAT_NONE_EXPLICIT;
    dec_none = Tableturf_AI_ComputeBestMoveEx(&g_pkt, NULL, &ctx);
    ASSERT_EQ(dec_none.action_type, (uint8_t)AI_ACTION_PLACE);

    /* 5. Bilateral Endgame Turn 1..4 checks */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 6, 13, 6, 13);
    g_pkt.board[10][8] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[10][7] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[8][10] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[8][11] = (uint8_t)CELL_ENEMY_SPECIAL;
    g_pkt.my_sp = 4u;
    g_pkt.deck_info.enemy_sp = 4u;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 2, 1u);
    set_card_rect(&g_pkt.hand[1], 0, 0, 2, 3, 2u);
    g_pkt.turn_left = 1u;
    Tableturf_AI_InitMatchContext(&ctx);
    ctx.budget.feature_flags = TT_FEAT_BILATERAL_ENDGAME | TT_FEAT_REAL_ENEMY_THREATS;
    dec_bi = Tableturf_AI_ComputeBestMoveEx(&g_pkt, NULL, &ctx);
    ASSERT_EQ(dec_bi.action_type, (uint8_t)AI_ACTION_PLACE);

    g_pkt.turn_left = 2u;
    dec_bi = Tableturf_AI_ComputeBestMoveEx(&g_pkt, NULL, &ctx);
    ASSERT_EQ(dec_bi.action_type, (uint8_t)AI_ACTION_PLACE);

    g_pkt.turn_left = 4u;
    dec_bi = Tableturf_AI_ComputeBestMoveEx(&g_pkt, NULL, &ctx);
    ASSERT_EQ(dec_bi.action_type, (uint8_t)AI_ACTION_PLACE);

    /* 6. C99 FSM SetMatchContext wiring */
    Tableturf_FSM_Init(&fsm, &hal, NULL, NULL);
    ASSERT_TRUE(fsm.match_ctx == NULL);
    Tableturf_FSM_SetMatchContext(&fsm, &ctx);
    ASSERT_TRUE(fsm.match_ctx == &ctx);
    g_pkt.seq_num = 200u;
    g_pkt.turn_left = 8u;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &g_pkt);
    ASSERT_EQ(fsm.active_decision.action_type, (uint8_t)AI_ACTION_PLACE);
    Tableturf_FSM_SetMatchContext(&fsm, NULL);
    ASSERT_TRUE(fsm.match_ctx == NULL);
}

static void test_v34_phase2_rollout_reentrancy_rules_and_cvar(void) {
    AI_MatchContext_t ctx;
    AI_WeightsConfig_t w = *Tableturf_AI_GetDefaultWeights();
    void *scratch = NULL;
    size_t sc_size;
    AI_Decision_t cands[TT_ROLLOUT_MAX_CANDS];
    AI_Decision_t pre[2];
    AI_Decision_t dec_v33, dec_ro, dec_ml, top_ro[4];
    TT_RolloutStats_t st_full[4], st_shards[4][4], st_fwd[4], st_rev[4];
    TT_RolloutStats_t st_safe, st_trap;
    TT_RolloutProfileCounters_t prof;
    Tableturf_HAL_t hal = make_mock_hal();
    Tableturf_FSM_t fsm;
    uint32_t s1 = 0u, s2 = 0u, seed1, seed2;
    int32_t keep_k = 0;
    int32_t cand_cnt, i, k, r, c;
    uint16_t idx_1sp = TT_ROM_CARD_COUNT;
    uint16_t idx_nosp = TT_ROM_CARD_COUNT;
    const TT_RomCard_t *rc_nosp = NULL;
    int32_t sc_safe_npc, sc_trap_npc, sc_safe_pb, sc_trap_pb;
    TableturfStatePacket_t pkt_v33;

    /* 1. Protocol, stats & mode resolution locks */
    ASSERT_EQ(sizeof(TableturfStatePacket_t), TT_PACKET_SIZE);
    ASSERT_EQ(Tableturf_AI_RolloutStatsSize(), sizeof(TT_RolloutStats_t));
    sc_size = Tableturf_AI_RolloutScratchSize();
    ASSERT_TRUE(sc_size > 0u);
    scratch = malloc(sc_size);
    ASSERT_TRUE(scratch != NULL);

    ASSERT_TRUE(Tableturf_AI_ResolveRolloutMode((uint8_t)TT_ROLLOUT_MODE_DEFAULT) ==
                (uint8_t)TT_ROLLOUT_MODE_ALL_NNUE_D4);
    ASSERT_EQ(Tableturf_AI_ResolveRolloutMode((uint8_t)TT_ROLLOUT_MODE_EARLY_NNUE_D4),
              (uint8_t)TT_ROLLOUT_MODE_EARLY_NNUE_D4);
    ASSERT_EQ(Tableturf_AI_ResolveRolloutMode(99u), (uint8_t)TT_ROLLOUT_MODE_ALL_NNUE_D4);

    /* 2. Seed derivation & Successive Halving math */
    init_empty_packet(&g_pkt);
    fill_playable_rect(&g_pkt, 3, 17, 3, 17);
    g_pkt.turn_left = 10u;
    g_pkt.my_sp = 2u;
    g_pkt.board[14][10] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[13][10] = (uint8_t)CELL_MY_NORMAL;
    g_pkt.board[6][10] = (uint8_t)CELL_ENEMY_SPECIAL;
    g_pkt.board[7][10] = (uint8_t)CELL_ENEMY_NORMAL;
    set_card_rect(&g_pkt.hand[0], 0, 0, 2, 3, 2u);
    set_card_rect(&g_pkt.hand[1], 0, 0, 3, 2, 3u);
    set_card_1x1(&g_pkt.hand[2], 0, 0, 1u, true);
    set_card_rect(&g_pkt.hand[3], 0, 0, 2, 2, 2u);

    Tableturf_AI_InitMatchContext(&ctx);
    seed1 = Tableturf_AI_DeriveRolloutSeed(&g_pkt, &ctx);
    seed2 = Tableturf_AI_DeriveRolloutSeed(&g_pkt, &ctx);
    ASSERT_EQ(seed1, seed2);
    ctx.budget.rng_seed = 0x12345678u;
    ASSERT_TRUE(Tableturf_AI_DeriveRolloutSeed(&g_pkt, &ctx) != seed1);
    ctx.budget.rng_seed = 0u;

    Tableturf_AI_PlanRolloutHalving(1600u, 12, 4u, &s1, &keep_k, &s2);
    ASSERT_EQ(s1, 33u);
    ASSERT_EQ(keep_k, 4);
    ASSERT_EQ(s2, 301u);
    Tableturf_AI_PlanRolloutHalving(0u, 12, 4u, &s1, &keep_k, &s2);
    ASSERT_EQ(s1, 0u);
    ASSERT_EQ(s2, 0u);
    Tableturf_AI_PlanRolloutHalving(400u, 1, 4u, &s1, &keep_k, &s2);
    ASSERT_EQ(s1, 0u);
    ASSERT_EQ(keep_k, 1);
    ASSERT_EQ(s2, 0u);

    /* 3. Bit-exact shard merge commutativity (1x40 == 4x10 forward == 4x10 reverse):
     *    Test BOTH own_deck.valid=1 (OFFICIAL_NPC) AND own_deck.valid=0 (UNKNOWN_PASSERBY),
     *    plus EARLY_NNUE_D4 leaf evaluation on Turn 10. */
    cand_cnt = Tableturf_AI_PrepareRolloutCandidates(&g_pkt, &w, &ctx, cands, 4);
    ASSERT_TRUE(cand_cnt >= 2);
    if (cand_cnt > 4) cand_cnt = 4;

    /* Case A: own_deck.valid=0, UNKNOWN_PASSERBY, FULL_T1 */
    ctx.own_deck.valid = 0u;
    ctx.enemy_belief.mode = (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY;
    ctx.budget.reserved_mode = (uint8_t)TT_ROLLOUT_MODE_FULL_T1;
    memset(st_full, 0, sizeof(st_full));
    Tableturf_AI_RunRolloutBatchProfiled(
        &g_pkt, &w, &ctx, cands, cand_cnt, scratch, 0xCAFE0001u, 40u, st_full, &prof
    );
    ASSERT_EQ(prof.worlds_run, 40u);
    ASSERT_EQ(prof.games_run, (uint64_t)cand_cnt * 40u);
    ASSERT_TRUE(prof.turns_simulated > 0u);
    ASSERT_EQ(prof.nnue_leaf_evals, 0u);

    for (k = 0; k < 4; ++k) {
        memset(st_shards[k], 0, sizeof(st_shards[k]));
        Tableturf_AI_RunRolloutBatch(
            &g_pkt, &w, &ctx, cands, cand_cnt, scratch,
            0xCAFE0001u + (uint32_t)(k * 10), 10u, st_shards[k]
        );
    }
    memset(st_fwd, 0, sizeof(st_fwd));
    memset(st_rev, 0, sizeof(st_rev));
    for (i = 0; i < cand_cnt; ++i) {
        for (k = 0; k < 4; ++k) {
            Tableturf_AI_MergeRolloutStats(&st_fwd[i], &st_shards[k][i]);
            Tableturf_AI_MergeRolloutStats(&st_rev[i], &st_shards[3 - k][i]);
        }
        ASSERT_EQ(st_fwd[i].games_run, st_full[i].games_run);
        ASSERT_EQ(st_fwd[i].wins, st_full[i].wins);
        ASSERT_EQ(st_fwd[i].draws, st_full[i].draws);
        ASSERT_EQ(st_fwd[i].diff_sum, st_full[i].diff_sum);
        ASSERT_EQ(st_fwd[i].value_sum, st_full[i].value_sum);
        ASSERT_EQ(st_rev[i].games_run, st_full[i].games_run);
        ASSERT_EQ(st_rev[i].diff_sum, st_full[i].diff_sum);
        ASSERT_EQ(st_rev[i].value_sum, st_full[i].value_sum);
        for (r = 0; r < 40; ++r) {
            ASSERT_EQ(st_fwd[i].worst_diffs[r], st_full[i].worst_diffs[r]);
            ASSERT_EQ(st_rev[i].worst_diffs[r], st_full[i].worst_diffs[r]);
        }
    }

    /* Case B: own_deck.valid=1, OFFICIAL_NPC, EARLY_NNUE_D4 (verifies NNUE leaf eval parity) */
    {
        const TT_RomNpc_t *npc0 = Tableturf_AI_GetRomNpc(0u);
        ASSERT_TRUE(npc0 != NULL);
        ctx.own_deck.valid = 1u;
        memcpy(ctx.own_deck.card_indices, npc0->card_indices, sizeof(ctx.own_deck.card_indices));
        ctx.enemy_belief.mode = (uint8_t)AI_ENEMY_MODE_OFFICIAL_NPC;
        ctx.enemy_belief.official_npc_idx = 0u;
        ctx.budget.reserved_mode = (uint8_t)TT_ROLLOUT_MODE_EARLY_NNUE_D4;
        memset(st_full, 0, sizeof(st_full));
        Tableturf_AI_RunRolloutBatchProfiled(
            &g_pkt, &w, &ctx, cands, cand_cnt, scratch, 0xBEEF0010u, 20u, st_full, &prof
        );
        ASSERT_EQ(prof.nnue_leaf_evals, (uint64_t)cand_cnt * 20u);
        memset(st_shards[0], 0, sizeof(st_shards[0]));
        memset(st_shards[1], 0, sizeof(st_shards[1]));
        Tableturf_AI_RunRolloutBatch(
            &g_pkt, &w, &ctx, cands, cand_cnt, scratch, 0xBEEF0010u, 10u, st_shards[0]
        );
        Tableturf_AI_RunRolloutBatch(
            &g_pkt, &w, &ctx, cands, cand_cnt, scratch, 0xBEEF0010u + 10u, 10u, st_shards[1]
        );
        for (i = 0; i < cand_cnt; ++i) {
            Tableturf_AI_MergeRolloutStats(&st_shards[0][i], &st_shards[1][i]);
            ASSERT_EQ(st_shards[0][i].diff_sum, st_full[i].diff_sum);
            ASSERT_EQ(st_shards[0][i].value_sum, st_full[i].value_sum);
            for (r = 0; r < 20; ++r) {
                ASSERT_EQ(st_shards[0][i].worst_diffs[r], st_full[i].worst_diffs[r]);
            }
        }
    }

    /* 4. Simultaneous Collision & SP Non-Double-Trigger Rules inside Rollout Playout */
    for (i = 0; i < (int32_t)TT_ROM_CARD_COUNT; ++i) {
        const TT_RomCard_t *rc = Tableturf_AI_GetRomCard((uint16_t)i);
        if (rc != NULL) {
            if (idx_1sp == TT_ROM_CARD_COUNT && rc->cell_count == 1u && rc->sp_pos != TT_ROM_NO_SP_POS) {
                idx_1sp = (uint16_t)i;
            }
            if (idx_nosp == TT_ROM_CARD_COUNT && rc->sp_pos == TT_ROM_NO_SP_POS &&
                rc->cell_count >= 4u && rc->cell_count <= 14u) {
                idx_nosp = (uint16_t)i;
                rc_nosp = rc;
            }
        }
    }
    ASSERT_TRUE(idx_1sp < TT_ROM_CARD_COUNT);
    ASSERT_TRUE(idx_nosp < TT_ROM_CARD_COUNT && rc_nosp != NULL);

    /* 4a. SP + SP -> CELL_WALL, and Enemy SP tile > MY NORMAL */
    init_empty_packet(&g_pkt);
    g_pkt.turn_left = 1u;
    g_pkt.my_sp = 0u;
    g_pkt.deck_info.enemy_sp = 0u;
    g_pkt.board[6][5] = (uint8_t)CELL_ENEMY_NORMAL;
    g_pkt.board[6][6] = (uint8_t)CELL_EMPTY;
    g_pkt.board[6][7] = (uint8_t)CELL_MY_SPECIAL;
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, true);  /* MY SP at (0,0) */
    set_card_1x1(&g_pkt.hand[1], 0, 0, 1u, false); /* MY NORMAL at (0,0) */

    Tableturf_AI_InitMatchContext(&ctx);
    ctx.own_deck.valid = 1u;
    ctx.own_deck.card_indices[0] = idx_1sp; /* Unique unplayed enemy card */
    ctx.enemy_belief.mode = (uint8_t)AI_ENEMY_MODE_MIRROR;
    ctx.enemy_belief.official_npc_idx = TT_ROM_MIRROR_NPC_IDX;
    ctx.enemy_belief.played_mask = 0x7FFEu; /* Only slot 0 unplayed */

    memset(cands, 0, sizeof(cands[0]) * 2u);
    cands[0].action_type = (uint8_t)AI_ACTION_PLACE;
    cands[0].card_slot = 0u; /* MY SP collides with ENEMY SP -> CELL_WALL */
    cands[0].anchor_row = 6;
    cands[0].anchor_col = 6;
    cands[1].action_type = (uint8_t)AI_ACTION_PLACE;
    cands[1].card_slot = 1u; /* MY NORMAL collides with ENEMY SP -> ENEMY SP wins */
    cands[1].anchor_row = 6;
    cands[1].anchor_col = 6;
    Tableturf_AI_RunRolloutBatch(
        &g_pkt, &w, &ctx, cands, 2, scratch, 777u, 8u, st_full
    );
    ASSERT_EQ(st_full[0].draws, 8u);
    ASSERT_EQ(st_full[0].diff_sum, 0);   /* 1 vs 1 because (6,6) became WALL */
    ASSERT_EQ(st_full[1].wins, 0u);
    ASSERT_EQ(st_full[1].diff_sum, -8);  /* 1 vs 2 across 8 games -> -1 each */

    /* 4b. Normal vs Normal tie -> WALL, SP-attack Normal > Non-SP Normal, Smaller > Larger */
    {
        int32_t first_r = -1, first_c = -1;
        init_empty_packet(&g_pkt);
        g_pkt.turn_left = 1u;
        g_pkt.my_sp = 2u;
        g_pkt.deck_info.enemy_sp = 0u;
        g_pkt.hand[0].valid = 1u;
        g_pkt.hand[0].sp_cost = 1u;
        g_pkt.hand[0].cell_count = rc_nosp->cell_count;
        for (r = 0; r < TT_CARD_GRID_SIZE; ++r) {
            for (c = 0; c < TT_CARD_GRID_SIZE; ++c) {
                uint8_t bit = (uint8_t)(r * TT_CARD_GRID_SIZE + c);
                if (((rc_nosp->norm_mask >> bit) & UINT64_C(1)) != 0u) {
                    g_pkt.board[6 + r][6 + c] = (uint8_t)CELL_EMPTY;
                    g_pkt.hand[0].grid[r][c] = (uint8_t)CARD_CELL_NORMAL;
                    if (first_r < 0) {
                        first_r = r;
                        first_c = c;
                    }
                }
            }
        }
        ASSERT_TRUE(first_r >= 0);
        g_pkt.board[6 + first_r - 1][6 + first_c] = (uint8_t)CELL_ENEMY_NORMAL;
        g_pkt.board[6 + first_r][6 + first_c - 1] = (uint8_t)CELL_MY_SPECIAL;
        set_card_1x1(&g_pkt.hand[1], 0, 0, 1u, false); /* 1c smaller normal */

        ctx.own_deck.card_indices[0] = idx_nosp;
        memset(cands, 0, sizeof(cands[0]) * 3u);
        /* cand 0: Equal size K vs K, use_sp=0 -> all K cells WALL (my=1, en=1 -> diff=0) */
        cands[0].action_type = (uint8_t)AI_ACTION_PLACE;
        cands[0].card_slot = 0u;
        cands[0].use_sp = 0u;
        cands[0].anchor_row = 6;
        cands[0].anchor_col = 6;
        /* cand 1: Equal size K vs K, use_sp=1 -> SP attack wins all K cells (my=1+K, en=1 -> diff=+K) */
        cands[1] = cands[0];
        cands[1].use_sp = 1u;
        /* cand 2: Smaller 1c vs larger Kc, use_sp=0 -> MY wins 1 cell, EN gets K-1 (diff = 2 - K) */
        cands[2].action_type = (uint8_t)AI_ACTION_PLACE;
        cands[2].card_slot = 1u;
        cands[2].use_sp = 0u;
        cands[2].anchor_row = (int8_t)(6 + first_r);
        cands[2].anchor_col = (int8_t)(6 + first_c);

        Tableturf_AI_RunRolloutBatch(
            &g_pkt, &w, &ctx, cands, 3, scratch, 888u, 4u, st_full
        );
        ASSERT_EQ(st_full[0].diff_sum, 0);
        ASSERT_EQ(st_full[1].diff_sum, 4 * (int64_t)rc_nosp->cell_count);
        ASSERT_EQ(st_full[2].diff_sum, 4 * (int64_t)(2 - (int32_t)rc_nosp->cell_count));
    }

    /* 4c. SP activation non-double-trigger across Turn 2 -> Turn 1:
     * Already-8/8-surrounded MY_SPECIAL at (5,5) must NOT grant another +1 SP during Turn 2,
     * keeping my_sp == 2 (< 3 needed by hand[1] SP finisher at Turn 1). */
    init_empty_packet(&g_pkt);
    g_pkt.turn_left = 2u;
    g_pkt.my_sp = 2u;
    g_pkt.deck_info.enemy_sp = 0u;
    for (r = 4; r <= 6; ++r) {
        for (c = 4; c <= 6; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_MY_NORMAL;
        }
    }
    g_pkt.board[5][5] = (uint8_t)CELL_MY_SPECIAL;
    g_pkt.board[5][7] = (uint8_t)CELL_EMPTY; /* legal Turn 2 1x1 spot */
    g_pkt.board[14][14] = (uint8_t)CELL_MY_SPECIAL;
    for (r = 14; r <= 15; ++r) {
        for (c = 15; c <= 16; ++c) {
            g_pkt.board[r][c] = (uint8_t)CELL_ENEMY_NORMAL; /* 2x2 target for 3-SP nuke if my_sp==3 */
        }
    }
    set_card_1x1(&g_pkt.hand[0], 0, 0, 1u, false);
    set_card_rect(&g_pkt.hand[1], 0, 0, 2, 2, 3u); /* 4c/3sp SP nuke */
    ctx.own_deck.played_mask = 0x7FFFu; /* No extra draw cards in MY deck */
    ctx.own_deck.card_indices[0] = idx_1sp;
    ctx.enemy_belief.played_mask = 0x7FFEu;
    /* Note: (5,7) is only empty cell; enemy can't reach it because no enemy adjacent */
    memset(&cands[0], 0, sizeof(cands[0]));
    cands[0].action_type = (uint8_t)AI_ACTION_PLACE;
    cands[0].card_slot = 0u;
    cands[0].anchor_row = 5;
    cands[0].anchor_col = 7;
    Tableturf_AI_RunRolloutBatch(&g_pkt, &w, &ctx, cands, 1, scratch, 999u, 4u, &st_full[0]);
    /* my_sp stayed 2, so hand[1] could only PASS on Turn 1 -> my_tiles stays 10 + 1 = 11, en_tiles = 4 -> diff = +7 */
    ASSERT_EQ(st_full[0].diff_sum, 4 * 7);

    /* Now leave (5,6) empty at root so Turn 2 1x1 fills (5,6) and triggers (5,5) 7/8 -> 8/8 -> my_sp=3! */
    g_pkt.board[5][6] = (uint8_t)CELL_EMPTY;
    g_pkt.board[5][7] = (uint8_t)CELL_WALL;
    cands[0].anchor_row = 5;
    cands[0].anchor_col = 6;
    Tableturf_AI_RunRolloutBatch(&g_pkt, &w, &ctx, cands, 1, scratch, 999u, 4u, &st_full[1]);
    /* Triggering (5,5) grants my_sp=3, unlocking 4c/3sp SP attack overwriting all 4 enemy cells -> diff > 28 */
    ASSERT_TRUE(st_full[1].diff_sum > st_full[0].diff_sum);

    /* 5. CVaR_20 anti-cheese tail discrimination */
    memset(&st_safe, 0, sizeof(st_safe));
    memset(&st_trap, 0, sizeof(st_trap));
    st_safe.games_run = 20u;
    st_safe.wins = 10u;
    st_safe.diff_sum = 0;
    st_safe.value_sum = 10000;
    st_trap = st_safe;
    for (i = 0; i < 4; ++i) {
        st_safe.worst_diffs[i] = -1;
        st_trap.worst_diffs[i] = -40;
    }
    sc_safe_npc = Tableturf_AI_ScoreRolloutStats(&st_safe, 1000, 1000, (uint8_t)AI_ENEMY_MODE_OFFICIAL_NPC);
    sc_trap_npc = Tableturf_AI_ScoreRolloutStats(&st_trap, 1000, 1000, (uint8_t)AI_ENEMY_MODE_OFFICIAL_NPC);
    sc_safe_pb = Tableturf_AI_ScoreRolloutStats(&st_safe, 1000, 1000, (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY);
    sc_trap_pb = Tableturf_AI_ScoreRolloutStats(&st_trap, 1000, 1000, (uint8_t)AI_ENEMY_MODE_UNKNOWN_PASSERBY);
    ASSERT_TRUE(sc_safe_npc > sc_trap_npc);
    ASSERT_TRUE(sc_safe_pb > sc_trap_pb);
    ASSERT_TRUE((sc_safe_pb - sc_trap_pb) > (sc_safe_npc - sc_trap_npc));

    /* 6. End-to-end ComputeBestMoveEx / ComputeTopMovesEx across enemy & rollout modes */
    init_empty_packet(&pkt_v33);
    fill_playable_rect(&pkt_v33, 3, 17, 3, 17);
    pkt_v33.turn_left = 11u;
    pkt_v33.my_sp = 1u;
    pkt_v33.board[14][10] = (uint8_t)CELL_MY_SPECIAL;
    pkt_v33.board[13][10] = (uint8_t)CELL_MY_NORMAL;
    pkt_v33.board[6][10] = (uint8_t)CELL_ENEMY_SPECIAL;
    pkt_v33.board[7][10] = (uint8_t)CELL_ENEMY_NORMAL;
    set_card_rect(&pkt_v33.hand[0], 0, 0, 2, 3, 2u);
    set_card_rect(&pkt_v33.hand[1], 0, 0, 3, 2, 3u);
    set_card_1x1(&pkt_v33.hand[2], 0, 0, 1u, false);

    Tableturf_AI_InitMatchContext(&ctx);
    dec_v33 = Tableturf_AI_ComputeBestMoveEx(&pkt_v33, &w, &ctx);
    ctx.budget.rollout_budget = 64u;
    ctx.budget.reserved_mode = (uint8_t)TT_ROLLOUT_MODE_MID_LATE_ONLY;
    dec_ml = Tableturf_AI_ComputeBestMoveEx(&pkt_v33, &w, &ctx);
    ASSERT_EQ(dec_ml.action_type, dec_v33.action_type);
    ASSERT_EQ(dec_ml.card_slot, dec_v33.card_slot);
    ASSERT_EQ(dec_ml.anchor_row, dec_v33.anchor_row);
    ASSERT_EQ(dec_ml.anchor_col, dec_v33.anchor_col);
    ASSERT_EQ(dec_ml.total_score, dec_v33.total_score);

    ctx.budget.reserved_mode = (uint8_t)TT_ROLLOUT_MODE_FULL_T1;
    dec_ro = Tableturf_AI_ComputeBestMoveEx(&pkt_v33, &w, &ctx);
    ASSERT_EQ(dec_ro.action_type, (uint8_t)AI_ACTION_PLACE);
    ctx.enemy_belief.mode = (uint8_t)AI_ENEMY_MODE_OFFICIAL_NPC;
    ctx.enemy_belief.official_npc_idx = 0u;
    ASSERT_TRUE(Tableturf_AI_ComputeTopMovesEx(&pkt_v33, &w, &ctx, top_ro, 4) >= 1);

    /* 7. Tableturf_FSM_StepWithCandidates precomputed selection & reject fallback */
    ASSERT_TRUE(Tableturf_AI_PrepareRolloutCandidates(&pkt_v33, &w, &ctx, pre, 2) >= 2);
    Tableturf_FSM_Init(&fsm, &hal, &w, NULL);
    Tableturf_FSM_SetMatchContext(&fsm, &ctx);
    g_mock_tick = 1000u;
    g_mock_q_len = 0;
    Tableturf_FSM_StepWithCandidates(&fsm, &pkt_v33, pre, 2);
    ASSERT_EQ(fsm.state, CTRL_EXEC_MACRO);
    ASSERT_EQ(fsm.active_decision.card_slot, pre[0].card_slot);
    ASSERT_EQ(fsm.active_decision.anchor_row, pre[0].anchor_row);
    ASSERT_EQ(fsm.active_decision.anchor_col, pre[0].anchor_col);
    ASSERT_EQ(fsm.active_decision.total_score, pre[0].total_score);

    /* Drive to CTRL_WAIT_NEXT_TURN, wait >=350ms, notify reject -> next step picks pre[1]! */
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &pkt_v33); /* -> WAIT_SETTLE */
    g_mock_tick += 150u;
    Tableturf_FSM_Step(&fsm, &pkt_v33); /* -> VISUAL_VERIFY */
    pkt_v33.game_phase = (uint8_t)PHASE_TURN_BOARD;
    pkt_v33.seq_num++;
    pkt_v33.preview_row = pre[0].anchor_row;
    pkt_v33.preview_col = pre[0].anchor_col;
    g_mock_q_len = 0;
    Tableturf_FSM_Step(&fsm, &pkt_v33); /* -> CTRL_WAIT_NEXT_TURN */
    ASSERT_EQ(fsm.state, CTRL_WAIT_NEXT_TURN);
    g_mock_q_len = 0;
    g_mock_tick += 400u;
    Tableturf_FSM_NotifyMoveRejected(&fsm);
    ASSERT_EQ(fsm.state, CTRL_IDLE);
    pkt_v33.game_phase = (uint8_t)PHASE_TURN_HAND;
    pkt_v33.preview_row = TT_PREVIEW_NONE;
    pkt_v33.preview_col = TT_PREVIEW_NONE;
    pkt_v33.seq_num++;
    g_mock_q_len = 0;
    Tableturf_FSM_StepWithCandidates(&fsm, &pkt_v33, pre, 2);
    ASSERT_EQ(fsm.active_decision.card_slot, pre[1].card_slot);
    ASSERT_EQ(fsm.active_decision.anchor_row, pre[1].anchor_row);
    ASSERT_EQ(fsm.active_decision.anchor_col, pre[1].anchor_col);

    free(scratch);
}

/* -------------------------------------------------------------------------- */
/* Test 22: Phase 3 row bitboards == per-cell array core (266 ROM cards)      */
/* -------------------------------------------------------------------------- */
static TT_SimBoard_t g_bb_board;
static TT_SimCard_t  g_bb_card;
static TT_SimCard_t  g_bb_hand[2][TT_HAND_CARD_COUNT];
static uint8_t       g_bb_clash[TT_BOARD_FLAT_SIZE];

static uint32_t bb_rand(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static int bb_row_mismatches(const TT_SimBoard_t *b) {
    int r, c, k, bad = 0;
    for (r = 0; r < TT_BOARD_MAX_SIZE; ++r) {
        uint32_t er = 0u, sr = 0u, ar[4] = { 0u, 0u, 0u, 0u };
        for (c = 0; c < TT_BOARD_MAX_SIZE; ++c) {
            int idx = r * TT_BOARD_MAX_SIZE + c;
            uint8_t cell = b->cells[idx];
            if (cell == (uint8_t)CELL_EMPTY) er |= UINT32_C(1) << c;
            if (s_tt_sim_sp_ok_cell[cell]) sr |= UINT32_C(1) << c;
            for (k = 0; k < 4; ++k) {
                if (((b->adj_cnt[idx] >> (k * 4)) & 0xFu) != 0u) ar[k] |= UINT32_C(1) << c;
            }
        }
        bad += (er != b->empty_rows[r]) + (sr != b->spok_rows[r]);
        for (k = 0; k < 4; ++k) {
            bad += (ar[k] != b->adj_rows[k][r]);
        }
    }
    return bad;
}

static void bb_random_packet(TableturfStatePacket_t *p, uint32_t *rng) {
    static const uint8_t kCells[10] = {
        CELL_EMPTY, CELL_EMPTY, CELL_EMPTY, CELL_EMPTY, CELL_EMPTY,
        CELL_MY_NORMAL, CELL_MY_SPECIAL, CELL_ENEMY_NORMAL, CELL_ENEMY_SPECIAL, CELL_WALL
    };
    int r, c;
    int r0 = (int)(bb_rand(rng) % 6u), r1 = 20 + (int)(bb_rand(rng) % 7u);
    int c0 = (int)(bb_rand(rng) % 6u), c1 = 20 + (int)(bb_rand(rng) % 7u);
    init_empty_packet(p);
    for (r = r0; r <= r1; ++r) {
        for (c = c0; c <= c1; ++c) {
            p->board[r][c] = kCells[bb_rand(rng) % 10u];
        }
    }
}

static void test_v40_phase3_bitboard_equivalence(void) {
    uint32_t rng = UINT32_C(0x2026C0DE);
    int trial, card_idx, rot_i, r0, c0, mode, turn;
    long long checks = 0, legal = 0;
    clock_t t_arr = 0, t_bb = 0;

    ASSERT_EQ(tt_bb_popcount32(UINT32_C(0x07FFFFFF)), 27);
    ASSERT_EQ(tt_bb_ctz32(UINT32_C(0x00040000)), 18);
    ASSERT_EQ(tt_bb_range_mask(3, 5), 0x38);
    ASSERT_EQ(tt_bb_range_mask(5, 3), 0);
    ASSERT_EQ(tt_bb_nb3_mask(0), 0x3);

    for (trial = 0; trial < 10; ++trial) {
        uint8_t my_sp = 6u, en_sp = 6u;
        bb_random_packet(&g_pkt, &rng);
        tt_sim_board_init_from_packet(&g_bb_board, &g_pkt);
        ASSERT_EQ(bb_row_mismatches(&g_bb_board), 0);

        for (card_idx = 0; card_idx < (int)TT_ROM_CARD_COUNT; ++card_idx) {
            tt_sim_card_from_rom(Tableturf_AI_GetRomCard((uint16_t)card_idx), &g_bb_card);
            for (mode = 0; mode < 4; ++mode) {
                bool use_sp = (mode & 1) != 0;
                bool for_enemy = (mode & 2) != 0;
                const uint32_t *ok_rows = use_sp ? g_bb_board.spok_rows : g_bb_board.empty_rows;
                const uint32_t *any_rows = g_bb_board.adj_rows[(for_enemy ? 2 : 0) + (use_sp ? 1 : 0)];
                int32_t arr_cnt = 0, bb_cnt = 0;
                clock_t t0;

                for (rot_i = 0; rot_i < (int)g_bb_card.rot_count; ++rot_i) {
                    const TT_SimCardRot_t *rot = &g_bb_card.rots[rot_i];
                    for (r0 = -rot->min_r; r0 <= (TT_BOARD_MAX_SIZE - 1) - rot->max_r; ++r0) {
                        uint32_t fit = tt_bb_fit_cols(rot->row_bits, rot->height, ok_rows, any_rows, r0 + rot->min_r);
                        for (c0 = -rot->min_c; c0 <= (TT_BOARD_MAX_SIZE - 1) - rot->max_c; ++c0) {
                            bool arr = tt_sim_is_placement_valid(&g_bb_board, rot, r0, c0, use_sp, for_enemy);
                            bool bb = ((fit >> (c0 + rot->min_c)) & 1u) != 0u;
                            checks++;
                            legal += arr ? 1 : 0;
                            if (arr != bb) {
                                fprintf(stderr, "  card=%d rot=%d mode=%d r0=%d c0=%d arr=%d bb=%d\n",
                                        card_idx, rot_i, mode, r0, c0, (int)arr, (int)bb);
                            }
                            ASSERT_TRUE(arr == bb);
                        }
                    }
                }

                t0 = clock();
                for (rot_i = 0; rot_i < (int)g_bb_card.rot_count; ++rot_i) {
                    const TT_SimCardRot_t *rot = &g_bb_card.rots[rot_i];
                    for (r0 = -rot->min_r; r0 <= (TT_BOARD_MAX_SIZE - 1) - rot->max_r; ++r0) {
                        for (c0 = -rot->min_c; c0 <= (TT_BOARD_MAX_SIZE - 1) - rot->max_c; ++c0) {
                            arr_cnt += tt_sim_is_placement_valid(&g_bb_board, rot, r0, c0, use_sp, for_enemy) ? 1 : 0;
                        }
                    }
                }
                t_arr += clock() - t0;
                t0 = clock();
                for (rot_i = 0; rot_i < (int)g_bb_card.rot_count; ++rot_i) {
                    const TT_SimCardRot_t *rot = &g_bb_card.rots[rot_i];
                    for (r0 = -rot->min_r; r0 <= (TT_BOARD_MAX_SIZE - 1) - rot->max_r; ++r0) {
                        bb_cnt += tt_bb_popcount32(
                            tt_bb_fit_cols(rot->row_bits, rot->height, ok_rows, any_rows, r0 + rot->min_r)
                        );
                    }
                }
                t_bb += clock() - t0;
                ASSERT_EQ(bb_cnt, arr_cnt);
                ASSERT_EQ(tt_sim_count_legal_capped(&g_bb_board, &g_bb_card, use_sp, for_enemy, 100000), arr_cnt);
                ASSERT_EQ(tt_sim_count_legal_capped(&g_bb_board, &g_bb_card, use_sp, for_enemy, 3),
                          (arr_cnt < 3) ? arr_cnt : 3);
            }
        }

        /* Incremental row maintenance through simulated simultaneous turns */
        for (turn = 0; turn < 8; ++turn) {
            const TT_SimCard_t *hands[2][TT_HAND_CARD_COUNT];
            TT_SimMove_t mv[2];
            const TT_SimCardRot_t *rots[2] = { NULL, NULL };
            int side, s;
            for (side = 0; side < 2; ++side) {
                for (s = 0; s < TT_HAND_CARD_COUNT; ++s) {
                    uint16_t cid = (uint16_t)(bb_rand(&rng) % (uint32_t)TT_ROM_CARD_COUNT);
                    tt_sim_card_from_rom(Tableturf_AI_GetRomCard(cid), &g_bb_hand[side][s]);
                    hands[side][s] = &g_bb_hand[side][s];
                }
            }
            tt_sim_pick_fast_1ply(&g_bb_board, false, hands[0], my_sp, en_sp, (uint8_t)(8 - turn),
                                  (uint8_t)AI_NPC_STYLE_BALANCE, &mv[0], NULL);
            tt_sim_pick_fast_1ply(&g_bb_board, true, hands[1], en_sp, my_sp, (uint8_t)(8 - turn),
                                  (uint8_t)AI_NPC_STYLE_AGGRESSIVE, &mv[1], NULL);
            for (side = 0; side < 2; ++side) {
                if (mv[side].action_type == (uint8_t)AI_ACTION_PLACE) {
                    rots[side] = &hands[side][mv[side].hand_slot]->rots[mv[side].rot_idx];
                    ASSERT_TRUE(tt_sim_is_placement_valid(&g_bb_board, rots[side], mv[side].r0, mv[side].c0,
                                                          mv[side].use_sp != 0u, side == 1));
                }
            }
            tt_sim_resolve_simultaneous(
                &g_bb_board, g_bb_clash,
                rots[0], mv[0].r0, mv[0].c0, mv[0].use_sp != 0u,
                hands[0][mv[0].hand_slot]->sp_cost, &my_sp,
                rots[1], mv[1].r0, mv[1].c0, mv[1].use_sp != 0u,
                hands[1][mv[1].hand_slot]->sp_cost, &en_sp
            );
            ASSERT_EQ(bb_row_mismatches(&g_bb_board), 0);
        }
    }
    ASSERT_TRUE(legal > 0 && legal < checks);
    printf("    %lld anchors x 4 modes: per-cell %.1f ms vs row-bitboard %.1f ms\n", checks / 4,
           (double)t_arr * 1000.0 / CLOCKS_PER_SEC, (double)t_bb * 1000.0 / CLOCKS_PER_SEC);
}

int main(void) {
    printf("Running Tableturf C99 Core Unit Tests...\n");
    RUN_TEST(test_protocol_layout_and_crc16);
    RUN_TEST(test_placement_legality_and_boundaries);
    RUN_TEST(test_dead_hole_1cell_and_2cell_rules);
    RUN_TEST(test_dynamic_enemy_centroid_advance);
    RUN_TEST(test_active_pass_passive_pass_and_mulligan);
    RUN_TEST(test_two_ply_main_street_search);
    RUN_TEST(test_fsm_2x2_cursor_navigation);
    RUN_TEST(test_fsm_closed_loop_lifecycle);
    RUN_TEST(test_fsm_special_and_pass_flows);
    RUN_TEST(test_v21_anti_enemy_sp_chokepoint_wall_and_endgame);
    RUN_TEST(test_v22_sp_cleanliness_diverse_beam_and_near_sp);
    RUN_TEST(test_fsm_preview_none_relocate_and_replan);
    RUN_TEST(test_fsm_rejected_move_blacklist_and_sp_toggle_fallback);
    RUN_TEST(test_v23_margin_voronoi_capacity_clash_and_mulligan);
    RUN_TEST(test_v24_l1_pass_sp_bugfix_mobility_and_sp_waste);
    RUN_TEST(test_v25_l2_adversarial_clash_nuke_and_endgame_dfs);
    RUN_TEST(test_v30_nnue_features_symmetry_and_quantized_eval);
    RUN_TEST(test_v31_dehoard_micro_sp_guard_and_threat0_pass_symmetry);
    RUN_TEST(test_v32_compact_smallsquare_discard_endgame_and_sp_discipline);
    RUN_TEST(test_v33_phase1_context_rom_bilateral_and_fsm);
    RUN_TEST(test_v34_phase2_rollout_reentrancy_rules_and_cvar);
    RUN_TEST(test_v40_phase3_bitboard_equivalence);

    printf("\nSummary: %d/%d tests passed.\n", g_tests_run - g_tests_failed, g_tests_run);
    return (g_tests_failed == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
