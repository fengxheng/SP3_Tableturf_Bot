/**
 * @file tableturf_types.h
 * @brief Platform-independent C99 types, 1016-byte protocol packet, AI weights, and HAL interface.
 *
 * Shared 100% verbatim between PC (libtableturf_core.dll/.so) and STM32F407ZGT6.
 * Strict C99, zero malloc, zero OS/HAL header dependencies.
 */

#ifndef TABLETURF_TYPES_H
#define TABLETURF_TYPES_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* Platform & Memory Section Macros (V2-03 §1)                                */
/* -------------------------------------------------------------------------- */

#if defined(TT_TARGET_STM32)
#define TT_FAST_BSS __attribute__((section(".ccmram")))
#else
#define TT_FAST_BSS
#endif

#if defined(_WIN32) && defined(TT_CORE_EXPORTS)
#define TT_API __declspec(dllexport)
#elif defined(_WIN32) && defined(TT_CORE_IMPORTS)
#define TT_API __declspec(dllimport)
#else
#define TT_API
#endif

/* -------------------------------------------------------------------------- */
/* Protocol Constants & Enums (V2-01 §3, locked to 1016 bytes)                */
/* -------------------------------------------------------------------------- */

#define TT_PACKET_HEADER_0       0xAAu
#define TT_PACKET_HEADER_1       0x55u
#define TT_PACKET_SIZE           1016u
#define TT_PACKET_PAYLOAD_LEN    1014u

#define TT_BOARD_MAX_SIZE        27
#define TT_BOARD_FLAT_SIZE       729
#define TT_CARD_GRID_SIZE        8
#define TT_CARD_FLAT_SIZE        64
#define TT_HAND_CARD_COUNT       4

#define TT_PREVIEW_NONE          ((int8_t)-128) /* INT8_MIN; NEVER use -1 */
#define TT_CURSOR_UNKNOWN        ((int8_t)-1)
#define TT_DECK_UNKNOWN          0xFFu

#define TT_ANCHOR_MIN            (-7)
#define TT_ANCHOR_MAX            (26)

typedef enum {
    PHASE_IDLE_OR_LOADING = 0,
    PHASE_MULLIGAN        = 1,
    PHASE_TURN_HAND       = 2,
    PHASE_TURN_BOARD      = 3,
    PHASE_RESULT_SKIP     = 4
} GamePhase_e;

typedef enum {
    CELL_WALL          = 0,
    CELL_EMPTY         = 1,
    CELL_MY_NORMAL     = 2,
    CELL_MY_SPECIAL    = 3,
    CELL_ENEMY_NORMAL  = 4,
    CELL_ENEMY_SPECIAL = 5
} BoardCell_e;

typedef enum {
    CARD_CELL_EMPTY   = 0,
    CARD_CELL_NORMAL  = 1,
    CARD_CELL_SPECIAL = 2
} CardCell_e;

typedef enum {
    CURSOR_HAND_TL  = 0,
    CURSOR_HAND_TR  = 1,
    CURSOR_HAND_BL  = 2,
    CURSOR_HAND_BR  = 3,
    CURSOR_BTN_PASS = 4,
    CURSOR_BTN_SPEC = 5
} CursorSlot_e;

/* -------------------------------------------------------------------------- */
/* Packed 1016-Byte Binary State Packet (Little-Endian, #pragma pack(1))      */
/* -------------------------------------------------------------------------- */

#pragma pack(push, 1)

typedef struct {
    uint8_t has_1cell_card;  /* 0=no, 1=yes, 0xFF=unknown */
    uint8_t has_2cell_card;  /* 0=no, 1=yes, 0xFF=unknown */
    uint8_t rem_big_cards;   /* Remaining >=10-cell cards, 0xFF=unknown */
    uint8_t enemy_sp;        /* Tracked enemy available SP (0..30), 0xFF=unknown */
} DeckSummary_t;

typedef struct {
    uint8_t valid;                                       /* 0=invalid/empty, 1=valid */
    uint8_t sp_cost;                                     /* 0..6 */
    uint8_t cell_count;                                  /* Non-empty cell count */
    uint8_t grid[TT_CARD_GRID_SIZE][TT_CARD_GRID_SIZE];  /* CardCell_e values (64B) */
} HandCardInfo_t;

typedef struct {
    uint8_t        header[2];       /* Offset 0:    0xAA, 0x55 */
    uint16_t       seq_num;         /* Offset 2:    Incrementing frame counter */
    uint8_t        game_phase;      /* Offset 4:    GamePhase_e */
    uint8_t        turn_left;       /* Offset 5:    1..12, 0 if unknown */
    uint8_t        my_sp;           /* Offset 6:    0..30 */
    uint8_t        special_active;  /* Offset 7:    0/1 */
    int8_t         cursor_slot;     /* Offset 8:    0..5 or -1 (TT_CURSOR_UNKNOWN) */
    int8_t         board_center_row;/* Offset 9:    Default anchor row on entering board */
    int8_t         board_center_col;/* Offset 10:   Default anchor col on entering board */
    int8_t         preview_row;     /* Offset 11:   [-7, 26] or -128 (TT_PREVIEW_NONE) */
    int8_t         preview_col;     /* Offset 12:   [-7, 26] or -128 (TT_PREVIEW_NONE) */
    DeckSummary_t  deck_info;       /* Offset 13:   4 bytes */
    HandCardInfo_t hand[TT_HAND_CARD_COUNT]; /* Offset 17: 4 * 67 = 268 bytes */
    uint8_t        board[TT_BOARD_MAX_SIZE][TT_BOARD_MAX_SIZE]; /* Offset 285: 729 bytes */
    uint16_t       crc16;           /* Offset 1014: CRC16-CCITT over bytes 0..1013 */
} TableturfStatePacket_t;

#pragma pack(pop)

/* Compile-time size locks (pure C99) */
typedef char tt_static_assert_deck_size[(sizeof(DeckSummary_t) == 4u) ? 1 : -1];
typedef char tt_static_assert_hand_size[(sizeof(HandCardInfo_t) == 67u) ? 1 : -1];
typedef char tt_static_assert_pkt_size[(sizeof(TableturfStatePacket_t) == TT_PACKET_SIZE) ? 1 : -1];

/* -------------------------------------------------------------------------- */
/* AI Weights & Decision Structures (V2-03 §3-4, Fixed-Point int32_t)         */
/* -------------------------------------------------------------------------- */

typedef struct {
    int32_t w_area;            /* Net territory delta weight (empty +1, overwrite enemy +2) */
    int32_t w_sp_gain;         /* Reward per newly activated MY SP tile (0 on turn 1) */
    int32_t w_near_sp;         /* Reward for MY special tiles with 5/6/7 filled 8-neighbors */
    int32_t w_advance;         /* Reward for average proximity toward enemy centroid */
    int32_t w_block;           /* Reward for orthogonal contact with walls / enemy normal tiles */
    int32_t p_sp_unit;         /* Penalty per SP point spent (auto-scaled on surplus / 0 on turn 1) */
    int32_t p_dead_hole_1;     /* Penalty per unfillable 1-cell isolated dead hole */
    int32_t p_dead_hole_2;     /* Penalty per unfillable 2-cell closed dead pocket */
    int32_t pass_threshold;    /* Active Pass minimum threshold (added to w_sp_gain) */
    /* V2.1 Grandmaster Tactical Weights */
    int32_t w_frontier;        /* Reward for pushing frontline reach past current territory */
    int32_t w_territory;       /* BFS territory control delta: (3*my_excl - 3*en_excl + voronoi) */
    int32_t p_enemy_sp;        /* Penalty for activating (+1 SP) or charging enemy SP tiles */
    int32_t w_sp_anchor;       /* Reward for placing MY special tile near enemy/open strike zone */
    int32_t w_enemy_overwrite; /* Extra bonus per enemy normal tile overwritten in SP attacks */
    int32_t w_big_card;        /* Card-size tempo bonus per cell (play big cards early, save micro late) */
    /* V2.4/V2.5 (L1 + L2) Mobility & Adversarial Weights */
    int32_t w_mobility;        /* Hand mobility, endangered big-card urgency & 2x2 compact space */
    int32_t w_adversarial;     /* L2 simultaneous-move adversarial payoff weight (0=disabled, 100=1x) */
    int32_t p_sp_waste;        /* Extra penalty for mid-game non-surplus SP attacks with <=2 enemy overwrites */
    /* V3.0 (L3) Flash-Quantized NNUE Weight */
    int32_t w_nnue;            /* L3-NNUE quantized value blend weight (0=disabled, 100=1.0x) */
} AI_StageWeights_t;

typedef struct {
    /* [0]=Early (turn 12..9), [1]=Mid (turn 8..3), [2]=Late (turn 2..1) */
    AI_StageWeights_t stages[3];
    int32_t ply2_discount_pct;        /* 2-Ply discount percentage (0..100, default 45) */
    int32_t beam_width;               /* 2-Ply beam width (1..12, default 6) */
    int32_t mulligan_min_total_cells; /* Redraw if sum(hand cell_count) < min */
    int32_t mulligan_max_total_cells; /* Redraw if sum(hand cell_count) > max */
    int32_t mulligan_min_big_cards;   /* Redraw if count(cell_count >= 10) < min */
    int32_t mulligan_max_big_cards;   /* Redraw if count(cell_count >= 10) > max */
} AI_WeightsConfig_t;

typedef enum {
    AI_ACTION_NONE            = 0,
    AI_ACTION_PLACE           = 1,
    AI_ACTION_PASS            = 2,
    AI_ACTION_MULLIGAN_KEEP   = 3,
    AI_ACTION_MULLIGAN_REDRAW = 4
} AI_ActionType_e;

typedef struct {
    int32_t area_score;
    int32_t sp_gain_score;
    int32_t near_sp_score;
    int32_t advance_score;
    int32_t block_score;
    int32_t sp_cost_penalty;
    int32_t dead_hole_penalty;
    int32_t frontier_score;
    int32_t territory_score;
    int32_t enemy_sp_penalty;
    int32_t sp_anchor_score;
    int32_t ply1_score;
    int32_t ply2_score;
    int32_t mobility_score;
    int32_t adversarial_score;
    int32_t nnue_score;
} AI_ScoreBreakdown_t;

typedef struct {
    uint8_t             action_type; /* AI_ActionType_e */
    uint8_t             card_slot;   /* 0..3 */
    uint8_t             rotation;    /* 0..3 (clockwise 90*rot deg) */
    uint8_t             use_sp;      /* 0=normal, 1=Special Attack */
    int8_t              anchor_row;  /* [-7, 26] or TT_PREVIEW_NONE */
    int8_t              anchor_col;  /* [-7, 26] or TT_PREVIEW_NONE */
    uint8_t             reserved[2];
    int32_t             total_score;
    AI_ScoreBreakdown_t breakdown;
} AI_Decision_t;

/* -------------------------------------------------------------------------- */
/* V3.3 (Phase 1) ROM Catalog, Opponent Belief & Ablation Context (V2-07 §4) */
/* -------------------------------------------------------------------------- */

#define TT_ROM_CARD_COUNT     266u
#define TT_ROM_NPC_COUNT      30u
#define TT_ROM_NO_SP_POS      0xFFu
#define TT_ROM_NPC_UNKNOWN    0xFFu
#define TT_ROM_CARD_INVALID   0xFFFFu
#define TT_ROM_MIRROR_NPC_IDX 18u

typedef enum {
    AI_NPC_STYLE_BALANCE            = 0,
    AI_NPC_STYLE_AGGRESSIVE         = 1,
    AI_NPC_STYLE_ACCUMULATE_SPECIAL = 2
} AI_NpcStyle_e;

typedef enum {
    AI_ENEMY_MODE_UNKNOWN_PASSERBY = 0,
    AI_ENEMY_MODE_OFFICIAL_NPC     = 1,
    AI_ENEMY_MODE_MIRROR           = 2
} AI_EnemyMode_e;

/* Phase 1 ablatable feature flags (AI_SearchBudget_t.feature_flags) */
#define TT_FEAT_REAL_ENEMY_THREATS  (1u << 0)
#define TT_FEAT_BILATERAL_ENDGAME   (1u << 1)
/* Opt-in only: failed N=1,080 LOO ablation (50/50 -> 49.31%/-0.35, 75/25 -> 49.54%/-0.11). */
#define TT_FEAT_PASSERBY_WORSTCASE  (1u << 2)
#define TT_FEAT_EXP_MAP_TOPO        (1u << 3)
#define TT_FEAT_PHASE1_DEFAULT      (TT_FEAT_REAL_ENEMY_THREATS | TT_FEAT_BILATERAL_ENDGAME)
#define TT_FEAT_NONE_EXPLICIT       (1u << 31)

typedef struct {
    uint64_t norm_mask;   /* 8x8 bitmap of normal tiles (row-major pos = r*8 + c) */
    uint8_t  sp_pos;      /* 0..63 = r*8 + c; TT_ROM_NO_SP_POS (0xFF) if no special tile */
    uint8_t  sp_cost;     /* 0..6 */
    uint8_t  cell_count;  /* 1..18 */
    uint8_t  reach;       /* max(bbox_h, bbox_w) */
    uint16_t card_number; /* Official card ID 1..266 */
} TT_RomCard_t;

typedef struct {
    uint16_t card_indices[15]; /* 0-based indices into g_tt_rom_cards[0..265] */
    uint8_t  npc_order;        /* Official Leanny Order field */
    uint8_t  lv3_ai_style;     /* AI_NpcStyle_e */
} TT_RomNpc_t;

typedef struct {
    uint8_t  valid;            /* 1 = all 15 card_indices populated; 0 = unknown */
    uint16_t card_indices[15]; /* g_tt_rom_cards indices */
    uint16_t played_mask;      /* bit i = 1 if card i was played or discarded */
    uint16_t hand_mask;        /* bit i = 1 if card i is currently in hand */
} AI_OwnDeckContext_t;

typedef struct {
    uint8_t  mode;                  /* AI_EnemyMode_e */
    uint8_t  official_npc_idx;      /* 0..29 when OFFICIAL_NPC, else TT_ROM_NPC_UNKNOWN (0xFF) */
    uint8_t  ai_style_prior;        /* AI_NpcStyle_e */
    uint8_t  aggression_est;        /* 0..100 online aggression estimate (default 50) */
    uint16_t played_mask;           /* bit i = 1 only on unique match_count==1 elimination */
    uint8_t  obs_turns;             /* Observed non-mulligan enemy turns */
    uint8_t  obs_avg_cells_x10;     /* Mean observed enemy card cells * 10 */
    uint8_t  obs_heavy_12c_cnt;     /* Observed >=12-cell cards */
    uint8_t  obs_micro_5c_cnt;      /* Observed <=5-cell cards */
    uint8_t  obs_nosp_3sp_cnt;      /* Observed no-SP 12c/3sp weapon cards */
    uint8_t  obs_max_reach;         /* Max observed card reach */
    uint8_t  obs_sp_attacks_used;   /* Observed enemy Special Attack count */
} AI_EnemyDeckBelief_t;

typedef struct {
    uint16_t rollout_budget; /* 0 = V3.3 fast mode (Phase 2/3 Rollout uses >0) */
    uint16_t time_limit_ms;  /* Hard ms cap (0 = deterministic rollout_budget only) */
    uint8_t  top_k;          /* Stage 1.5 candidate pool size */
    uint8_t  halving_keep_k; /* Successive Halving survivors */
    uint8_t  reserved_mode;  /* Reserved alignment */
    uint32_t feature_flags;  /* TT_FEAT_* mask (0 resolves to TT_FEAT_PHASE1_DEFAULT) */
    uint32_t rng_seed;       /* Deterministic xorshift32 seed */
} AI_SearchBudget_t;

typedef struct {
    uint32_t             struct_size; /* Must equal sizeof(AI_MatchContext_t) */
    AI_OwnDeckContext_t  own_deck;
    AI_EnemyDeckBelief_t enemy_belief;
    AI_SearchBudget_t    budget;
} AI_MatchContext_t;

/* -------------------------------------------------------------------------- */
/* V3.4 (Phase 2) Reentrant Rollout Types & Statistics (V2-07 §4.2)           */
/* -------------------------------------------------------------------------- */

#define TT_ROLLOUT_MAX_CANDS 16
#define TT_ROLLOUT_WORST_CAP 96

typedef enum {
    TT_ROLLOUT_MODE_DEFAULT       = 0, /* Locked winner after Phase 2 ablation */
    TT_ROLLOUT_MODE_FULL_T1       = 1, /* Full fast-1ply playout to Turn 1 on turns 12..1 */
    TT_ROLLOUT_MODE_EARLY_NNUE_D4 = 2, /* Turns 12..9 truncated depth 4 + NNUE; Turns 8..1 full T1 */
    TT_ROLLOUT_MODE_EARLY_NNUE_D3 = 3, /* Turns 12..9 truncated depth 3 + NNUE; Turns 8..1 full T1 */
    TT_ROLLOUT_MODE_MID_LATE_ONLY = 4, /* Turns 12..9 skip rollout (V3.3); Turns 8..1 full T1 */
    TT_ROLLOUT_MODE_ALL_NNUE_D4   = 5, /* Turns 12..5 depth 4 + NNUE leaf; Turns 4..1 full T1 */
    TT_ROLLOUT_MODE_ALL_NNUE_D3   = 6  /* Turns 12..4 depth 3 + NNUE leaf; Turns 3..1 full T1 */
} TT_RolloutMode_e;

typedef struct TT_RolloutScratch TT_RolloutScratch_t;

typedef struct {
    uint32_t games_run;
    uint32_t wins;
    uint32_t draws;
    int64_t  diff_sum;
    int64_t  value_sum; /* 0..1000 per game: 1000*W + 500*D on T1, sigmoid_permille(NNUE) on leaf */
    int16_t  worst_diffs[TT_ROLLOUT_WORST_CAP]; /* Ascending smallest diffs for CVaR_20 */
} TT_RolloutStats_t;

typedef struct {
    uint64_t worlds_run;
    uint64_t games_run;
    uint64_t turns_simulated;
    uint64_t normal_anchors_tested;
    uint64_t normal_legal_moves;
    uint64_t sp_anchors_tested;
    uint64_t sp_legal_moves;
    uint64_t nnue_leaf_evals;
} TT_RolloutProfileCounters_t;

/* -------------------------------------------------------------------------- */
/* HORI Pokken Switch HID Button & HAT Constants (V2-04 §4.1)                 */
/* -------------------------------------------------------------------------- */

#define TT_BTN_NONE    0x0000u
#define TT_BTN_Y       (1u << 0)
#define TT_BTN_B       (1u << 1)
#define TT_BTN_A       (1u << 2)
#define TT_BTN_X       (1u << 3)
#define TT_BTN_L       (1u << 4)
#define TT_BTN_R       (1u << 5)
#define TT_BTN_ZL      (1u << 6)
#define TT_BTN_ZR      (1u << 7)
#define TT_BTN_MINUS   (1u << 8)
#define TT_BTN_PLUS    (1u << 9)

#define TT_HAT_UP      0x00u
#define TT_HAT_RIGHT   0x02u
#define TT_HAT_DOWN    0x04u
#define TT_HAT_LEFT    0x06u
#define TT_HAT_NEUTRAL 0x08u

/* -------------------------------------------------------------------------- */
/* Platform HAL Callback Table (V2-04 §1)                                     */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint32_t (*get_tick_ms)(void);
    bool     (*push_btn)(uint16_t btns, uint8_t hat, uint16_t hold_ms, uint16_t release_ms);
    bool     (*is_queue_empty)(void);
    void     (*clear_queue)(void);
    void     (*on_log)(const char *msg); /* Optional; may be NULL */
} Tableturf_HAL_t;

/* -------------------------------------------------------------------------- */
/* CRC16-CCITT & Packet Validation Helpers                                    */
/* -------------------------------------------------------------------------- */

TT_API uint16_t Tableturf_CRC16_CCITT(const uint8_t *data, size_t len);
TT_API bool     Tableturf_ValidatePacket(const TableturfStatePacket_t *pkt);

#ifdef __cplusplus
}
#endif

#endif /* TABLETURF_TYPES_H */
