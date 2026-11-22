/**
 * @file serial_cmd.h
 * @brief USART1 DMA+IDLE command receiver & non-blocking DMA TX responder.
 *
 * Supports two mutually unambiguous protocols on USART1 (115200 8N1):
 *  1. Binary 18-byte CRC16-CCITT command frames (header 0xAA 0x56) with 10-byte
 *     CRC16-CCITT ACK replies (header 0x55 0xAA) — for low-latency PC automation.
 *  2. Plain ASCII line commands (PING, STATUS, PAIR, A/B/X/Y/L/R/ZL/ZR/PLUS/MINUS/
 *     HOME/CAP, UP/DOWN/LEFT/RIGHT [count], CLEAR, TEST [steps], HELP) — for manual
 *     serial-terminal testing during Step 4 Switch validation.
 */

#ifndef SERIAL_CMD_H
#define SERIAL_CMD_H

#include "stm32f1xx_hal.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* Binary Protocol Constants (CRC16-CCITT poly=0x1021, init=0xFFFF)           */
/* -------------------------------------------------------------------------- */

#define SERIAL_CMD_HDR0     0xAAu
#define SERIAL_CMD_HDR1     0x56u

#define SERIAL_ACK_HDR0     0x55u
#define SERIAL_ACK_HDR1     0xAAu

#define SERIAL_FLAG_USE_STICKS  (1u << 0)

typedef enum {
    SCMD_PUSH_BTN = 0x01u, /* Enqueue btns/hat/(optional sticks)/hold_ms/release_ms */
    SCMD_CLEAR    = 0x02u, /* Immediately clear queue & send neutral report */
    SCMD_QUERY    = 0x03u, /* Query USB state & queue_count */
    SCMD_PAIR_LR  = 0x04u, /* Enqueue L+R pairing tap */
    SCMD_SELFTEST = 0x05u  /* Start Step 4 stress test (hold_ms = step count, 0->100) */
} SerialCmdType_e;

typedef enum {
    SACK_OK         = 0x00u,
    SACK_QUEUE_FULL = 0x01u,
    SACK_BAD_CMD    = 0x02u,
    SACK_BAD_CRC    = 0x03u
} SerialAckStatus_e;

#pragma pack(push, 1)
typedef struct {
    uint8_t  header[2];   /* 0xAA, 0x56 */
    uint8_t  cmd;         /* SerialCmdType_e */
    uint8_t  seq;         /* Caller sequence number echoed in ACK */
    uint16_t btns;        /* HORI button mask (little-endian) */
    uint8_t  hat;         /* HORI HAT value (0..8) */
    uint8_t  flags;       /* Bit0: 1=use lx..ry, 0=center 0x80 */
    uint8_t  lx;          /* Left stick X */
    uint8_t  ly;          /* Left stick Y */
    uint8_t  rx;          /* Right stick X */
    uint8_t  ry;          /* Right stick Y */
    uint16_t hold_ms;     /* Hold duration in ms (or step count for SCMD_SELFTEST) */
    uint16_t release_ms;  /* Release duration in ms */
    uint16_t crc16;       /* CRC16-CCITT over bytes 0..15 (little-endian) */
} SerialCmdFrame_t;

typedef struct {
    uint8_t  header[2];   /* 0x55, 0xAA */
    uint8_t  cmd;         /* Echoed cmd */
    uint8_t  seq;         /* Echoed seq */
    uint8_t  status;      /* SerialAckStatus_e */
    uint8_t  queue_count; /* Pending actions (0 == queue empty) */
    uint8_t  usb_state;   /* HID_UsbState_e (0=disc, 1=warmup, 2=ready) */
    uint8_t  reserved;    /* 0x00 */
    uint16_t crc16;       /* CRC16-CCITT over bytes 0..7 (little-endian) */
} SerialAckFrame_t;
#pragma pack(pop)

_Static_assert(sizeof(SerialCmdFrame_t) == 18u, "SerialCmdFrame_t must be 18 bytes");
_Static_assert(sizeof(SerialAckFrame_t) == 10u, "SerialAckFrame_t must be 10 bytes");

/* -------------------------------------------------------------------------- */
/* Public API                                                                 */
/* -------------------------------------------------------------------------- */

/** Start DMA+IDLE reception on the given UART handle (typically &huart1). */
void SerialCmd_Init(UART_HandleTypeDef *huart);

/** Drain RX ring buffer and execute parsed binary/ASCII commands (call in while (1)). */
void SerialCmd_Process(void);

/** Non-blocking DMA TX enqueue helper. */
bool SerialCmd_SendBytes(const uint8_t *data, uint16_t len);

/** CRC16-CCITT (poly=0x1021, init=0xFFFF, non-reflected — matches protocol.py). */
uint16_t SerialCmd_CRC16_CCITT(const uint8_t *data, uint16_t len);

/* HAL Callback Hooks (forward from main.c) */
void SerialCmd_OnRxEvent(UART_HandleTypeDef *huart, uint16_t size);
void SerialCmd_OnTxCplt(UART_HandleTypeDef *huart);
void SerialCmd_OnError(UART_HandleTypeDef *huart);

#ifdef __cplusplus
}
#endif

#endif /* SERIAL_CMD_H */
