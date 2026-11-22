/**
 * @file serial_cmd.c
 * @brief USART1 DMA+IDLE command receiver & non-blocking DMA TX responder.
 */

#include "serial_cmd.h"

#include "hid_gamepad.h"

#include <string.h>

/* -------------------------------------------------------------------------- */
/* Buffer Sizes & Constants                                                   */
/* -------------------------------------------------------------------------- */

#define SERIAL_RX_DMA_SIZE   128u
#define SERIAL_RX_RING_SIZE  256u
#define SERIAL_TX_RING_SIZE  256u
#define SERIAL_ASCII_MAX     64u
#define SERIAL_BIN_TIMEOUT_MS 50u

/* -------------------------------------------------------------------------- */
/* Private State (Main SRAM, statically allocated)                            */
/* -------------------------------------------------------------------------- */

static UART_HandleTypeDef *s_huart = NULL;

/* RX DMA + software ring buffer */
static uint8_t           s_rx_dma_buf[SERIAL_RX_DMA_SIZE];
static uint8_t           s_rx_ring[SERIAL_RX_RING_SIZE];
static volatile uint16_t s_rx_head = 0u;
static volatile uint16_t s_rx_tail = 0u;
static volatile uint32_t s_rx_overflow_cnt = 0u;
static volatile uint32_t s_rx_error_cnt    = 0u;

/* TX software ring buffer + DMA inflight tracking */
static uint8_t           s_tx_ring[SERIAL_TX_RING_SIZE];
static volatile uint16_t s_tx_head     = 0u;
static volatile uint16_t s_tx_tail     = 0u;
static volatile uint16_t s_tx_inflight = 0u;

/* Parser state */
static bool     s_bin_wait_active = false;
static uint32_t s_bin_wait_start  = 0u;
static char     s_ascii_buf[SERIAL_ASCII_MAX];
static uint8_t  s_ascii_len = 0u;

/* -------------------------------------------------------------------------- */
/* Critical Section & Ring Helpers                                            */
/* -------------------------------------------------------------------------- */

static inline uint32_t scmd_enter_critical(void) {
    uint32_t primask = __get_PRIMASK();
    __disable_irq();
    return primask;
}

static inline void scmd_exit_critical(uint32_t primask) {
    __set_PRIMASK(primask);
}

static uint16_t rx_ring_avail(void) {
    uint16_t head = s_rx_head;
    uint16_t tail = s_rx_tail;
    return (uint16_t)((head + SERIAL_RX_RING_SIZE - tail) % SERIAL_RX_RING_SIZE);
}

static uint8_t rx_ring_peek(uint16_t offset) {
    uint16_t idx = (uint16_t)((s_rx_tail + offset) % SERIAL_RX_RING_SIZE);
    return s_rx_ring[idx];
}

static void rx_ring_drop(uint16_t count) {
    s_rx_tail = (uint16_t)((s_rx_tail + count) % SERIAL_RX_RING_SIZE);
}

static void scmd_start_rx_dma(void) {
    if (s_huart == NULL) {
        return;
    }
    if (HAL_UARTEx_ReceiveToIdle_DMA(s_huart, s_rx_dma_buf, (uint16_t)sizeof(s_rx_dma_buf)) == HAL_OK) {
        /* Disable DMA half-transfer IRQ so callback fires only on IDLE or buffer full */
        if (s_huart->hdmarx != NULL) {
            __HAL_DMA_DISABLE_IT(s_huart->hdmarx, DMA_IT_HT);
        }
    }
}

static void scmd_kick_tx_locked(void) {
    if (s_huart == NULL || s_tx_inflight > 0u || s_tx_head == s_tx_tail) {
        return;
    }
    uint16_t len = (s_tx_head > s_tx_tail)
                 ? (uint16_t)(s_tx_head - s_tx_tail)
                 : (uint16_t)(SERIAL_TX_RING_SIZE - s_tx_tail);
    s_tx_inflight = len;
    if (HAL_UART_Transmit_DMA(s_huart, &s_tx_ring[s_tx_tail], len) != HAL_OK) {
        s_tx_inflight = 0u;
    }
}

/* -------------------------------------------------------------------------- */
/* Tiny Zero-printf Formatting Helpers (saves ~5 KB Flash on F103C8T6)        */
/* -------------------------------------------------------------------------- */

static uint16_t str_append(char *dst, uint16_t pos, uint16_t cap, const char *s) {
    while (*s != '\0' && (pos + 1u) < cap) {
        dst[pos++] = *s++;
    }
    dst[pos] = '\0';
    return pos;
}

static uint16_t u32_append(char *dst, uint16_t pos, uint16_t cap, uint32_t val) {
    char tmp[11];
    uint8_t n = 0u;
    if (val == 0u) {
        tmp[n++] = '0';
    } else {
        while (val > 0u && n < sizeof(tmp)) {
            tmp[n++] = (char)('0' + (val % 10u));
            val /= 10u;
        }
    }
    while (n > 0u && (pos + 1u) < cap) {
        dst[pos++] = tmp[--n];
    }
    dst[pos] = '\0';
    return pos;
}

static void send_str(const char *s) {
    uint16_t len = (uint16_t)strlen(s);
    if (len > 0u) {
        SerialCmd_SendBytes((const uint8_t *)s, len);
    }
}

static char ascii_toupper(char c) {
    return (c >= 'a' && c <= 'z') ? (char)(c - ('a' - 'A')) : c;
}

static bool streq_ci(const char *a, const char *b) {
    while (*a != '\0' && *b != '\0') {
        if (ascii_toupper(*a) != ascii_toupper(*b)) {
            return false;
        }
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0');
}

static bool parse_u16(const char *s, uint16_t *out) {
    if (s == NULL || *s == '\0') {
        return false;
    }
    uint32_t v = 0u;
    while (*s != '\0') {
        if (*s < '0' || *s > '9') {
            return false;
        }
        v = (v * 10u) + (uint32_t)(*s - '0');
        if (v > 65535u) {
            v = 65535u;
        }
        s++;
    }
    *out = (uint16_t)v;
    return true;
}

/* -------------------------------------------------------------------------- */
/* CRC16-CCITT (poly=0x1021, init=0xFFFF, non-reflected)                      */
/* -------------------------------------------------------------------------- */

uint16_t SerialCmd_CRC16_CCITT(const uint8_t *data, uint16_t len) {
    uint16_t crc = 0xFFFFu;
    for (uint16_t i = 0u; i < len; ++i) {
        crc ^= (uint16_t)((uint16_t)data[i] << 8);
        for (uint8_t b = 0u; b < 8u; ++b) {
            if ((crc & 0x8000u) != 0u) {
                crc = (uint16_t)((crc << 1) ^ 0x1021u);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

/* -------------------------------------------------------------------------- */
/* Binary Command Execution                                                   */
/* -------------------------------------------------------------------------- */

static void scmd_send_ack(uint8_t cmd, uint8_t seq, SerialAckStatus_e status) {
    SerialAckFrame_t ack;
    ack.header[0]   = SERIAL_ACK_HDR0;
    ack.header[1]   = SERIAL_ACK_HDR1;
    ack.cmd         = cmd;
    ack.seq         = seq;
    ack.status      = (uint8_t)status;
    ack.queue_count = HID_Gamepad_GetQueueCount();
    ack.usb_state   = (uint8_t)HID_Gamepad_GetUsbState();
    ack.reserved    = 0x00u;
    ack.crc16       = SerialCmd_CRC16_CCITT((const uint8_t *)&ack, (uint16_t)(sizeof(ack) - 2u));
    SerialCmd_SendBytes((const uint8_t *)&ack, (uint16_t)sizeof(ack));
}

static void scmd_handle_binary(const SerialCmdFrame_t *frame) {
    SerialAckStatus_e status = SACK_OK;

    switch (frame->cmd) {
        case SCMD_PUSH_BTN: {
            bool ok;
            if ((frame->flags & SERIAL_FLAG_USE_STICKS) != 0u) {
                ok = HID_Gamepad_PushRaw(
                    frame->btns,
                    frame->hat,
                    frame->lx,
                    frame->ly,
                    frame->rx,
                    frame->ry,
                    frame->hold_ms,
                    frame->release_ms
                );
            } else {
                ok = HID_Gamepad_PushBtn(
                    frame->btns,
                    frame->hat,
                    frame->hold_ms,
                    frame->release_ms
                );
            }
            if (!ok) {
                status = SACK_QUEUE_FULL;
            }
            break;
        }

        case SCMD_CLEAR:
            HID_Gamepad_ClearQueue();
            break;

        case SCMD_QUERY:
            break;

        case SCMD_PAIR_LR:
            if (!HID_Gamepad_PairLR()) {
                status = SACK_QUEUE_FULL;
            }
            break;

        case SCMD_SELFTEST: {
            uint16_t steps = (frame->hold_ms > 0u) ? frame->hold_ms : 100u;
            HID_Gamepad_StartSelfTest(steps);
            break;
        }

        default:
            status = SACK_BAD_CMD;
            break;
    }

    scmd_send_ack(frame->cmd, frame->seq, status);
}

/* -------------------------------------------------------------------------- */
/* ASCII Debug Command Execution                                              */
/* -------------------------------------------------------------------------- */

static uint16_t hex2_append(char *dst, uint16_t pos, uint16_t cap, uint8_t v) {
    static const char k_hex[16] = "0123456789ABCDEF";
    if ((pos + 2u) < cap) {
        dst[pos++] = k_hex[(v >> 4) & 0x0Fu];
        dst[pos++] = k_hex[v & 0x0Fu];
        dst[pos]   = '\0';
    }
    return pos;
}

static void scmd_send_usblog(void) {
    uint8_t n = HID_UsbLog_GetCount();
    char line[48];
    uint16_t p = 0u;
    p = str_append(line, p, sizeof(line), "USBLOG N=");
    p = u32_append(line, p, sizeof(line), n);
    p = str_append(line, p, sizeof(line), "\r\n");
    SerialCmd_SendBytes((const uint8_t *)line, p);

    for (uint8_t i = 0u; i < n; ++i) {
        HID_UsbLogEntry_t e;
        if (!HID_UsbLog_GetEntry(i, &e)) {
            break;
        }
        p = 0u;
        line[p++] = (char)e.tag;
        line[p++] = ' ';
        if (e.tag == 'S') {
            for (uint8_t k = 0u; k < 8u; ++k) {
                p = hex2_append(line, p, sizeof(line), e.setup[k]);
                if (k < 7u && (p + 1u) < sizeof(line)) {
                    line[p++] = ' ';
                }
            }
        } else {
            p = str_append(line, p, sizeof(line), "EP=");
            p = u32_append(line, p, sizeof(line), e.ep);
        }
        p = str_append(line, p, sizeof(line), "\r\n");
        /* Wait briefly if TX ring gets close to full */
        while (!SerialCmd_SendBytes((const uint8_t *)line, p)) {
            HAL_Delay(2u);
        }
    }
}

static void scmd_send_status_line(void) {
    char buf[96];
    uint16_t p = 0u;
    p = str_append(buf, p, sizeof(buf), "OK USB=");
    p = u32_append(buf, p, sizeof(buf), (uint32_t)HID_Gamepad_GetUsbState());
    p = str_append(buf, p, sizeof(buf), " Q=");
    p = u32_append(buf, p, sizeof(buf), (uint32_t)HID_Gamepad_GetQueueCount());
    p = str_append(buf, p, sizeof(buf), " TX=");
    p = u32_append(buf, p, sizeof(buf), HID_Gamepad_GetTxOkCount());
    p = str_append(buf, p, sizeof(buf), " BUSY=");
    p = u32_append(buf, p, sizeof(buf), HID_Gamepad_GetTxBusyCount());
    p = str_append(buf, p, sizeof(buf), "\r\n");
    SerialCmd_SendBytes((const uint8_t *)buf, p);
}

static void scmd_handle_ascii(char *line) {
    /* Split into up to 3 whitespace-separated tokens */
    char *tok[3] = { NULL, NULL, NULL };
    uint8_t ntok = 0u;
    char *p = line;

    while (*p != '\0' && ntok < 3u) {
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        if (*p == '\0') {
            break;
        }
        tok[ntok++] = p;
        while (*p != '\0' && *p != ' ' && *p != '\t') {
            p++;
        }
        if (*p != '\0') {
            *p++ = '\0';
        }
    }

    if (ntok == 0u) {
        return;
    }

    if (streq_ci(tok[0], "PING") || streq_ci(tok[0], "STATUS")) {
        scmd_send_status_line();
        return;
    }
    if (streq_ci(tok[0], "USBLOG")) {
        scmd_send_usblog();
        return;
    }
    if (streq_ci(tok[0], "HELP") || streq_ci(tok[0], "?")) {
        send_str("CMDS: STATUS PAIR CLEAR TEST [n] A/B/X/Y/L/R/ZL/ZR/PLUS/MINUS/HOME/CAP [hold] [rel] UP/DOWN/LEFT/RIGHT [cnt]\r\n");
        return;
    }
    if (streq_ci(tok[0], "CLEAR") || streq_ci(tok[0], "STOP")) {
        HID_Gamepad_ClearQueue();
        send_str("OK CLEARED\r\n");
        return;
    }
    if (streq_ci(tok[0], "REBOOT")) {
        send_str("OK REBOOT\r\n");
        HAL_Delay(20u);
        NVIC_SystemReset();
        return;
    }
    if (streq_ci(tok[0], "PAIR")) {
        send_str(HID_Gamepad_PairLR() ? "OK PAIR\r\n" : "ERR FULL\r\n");
        return;
    }
    if (streq_ci(tok[0], "TEST")) {
        uint16_t steps = 100u;
        if (ntok >= 2u) {
            (void)parse_u16(tok[1], &steps);
        }
        if (steps == 0u) {
            steps = 100u;
        }
        HID_Gamepad_StartSelfTest(steps);
        send_str("OK TEST\r\n");
        return;
    }

    /* Check D-Pad directions (optional repeat count in tok[1]) */
    uint8_t hat = 0xFFu;
    if (streq_ci(tok[0], "UP") || streq_ci(tok[0], "U")) {
        hat = HID_HAT_UP;
    } else if (streq_ci(tok[0], "RIGHT") || streq_ci(tok[0], "RT")) {
        hat = HID_HAT_RIGHT;
    } else if (streq_ci(tok[0], "DOWN") || streq_ci(tok[0], "D")) {
        hat = HID_HAT_DOWN;
    } else if (streq_ci(tok[0], "LEFT") || streq_ci(tok[0], "LT")) {
        hat = HID_HAT_LEFT;
    }

    if (hat != 0xFFu) {
        uint16_t cnt = 1u;
        if (ntok >= 2u) {
            (void)parse_u16(tok[1], &cnt);
            if (cnt == 0u) {
                cnt = 1u;
            }
            if (cnt > 32u) {
                cnt = 32u;
            }
        }
        uint16_t pushed = 0u;
        for (uint16_t i = 0u; i < cnt; ++i) {
            if (!HID_Gamepad_PushBtn(HID_BTN_NONE, hat, HID_DEFAULT_HOLD_MS, HID_DEFAULT_RELEASE_MS)) {
                break;
            }
            pushed++;
        }
        send_str((pushed == cnt) ? "OK\r\n" : "ERR FULL\r\n");
        return;
    }

    /* Check face / shoulder / system buttons (optional hold_ms, release_ms) */
    uint16_t btn = HID_BTN_NONE;
    if (streq_ci(tok[0], "A"))           btn = HID_BTN_A;
    else if (streq_ci(tok[0], "B"))      btn = HID_BTN_B;
    else if (streq_ci(tok[0], "X"))      btn = HID_BTN_X;
    else if (streq_ci(tok[0], "Y"))      btn = HID_BTN_Y;
    else if (streq_ci(tok[0], "L"))      btn = HID_BTN_L;
    else if (streq_ci(tok[0], "R"))      btn = HID_BTN_R;
    else if (streq_ci(tok[0], "ZL"))     btn = HID_BTN_ZL;
    else if (streq_ci(tok[0], "ZR"))     btn = HID_BTN_ZR;
    else if (streq_ci(tok[0], "MINUS"))  btn = HID_BTN_MINUS;
    else if (streq_ci(tok[0], "PLUS"))   btn = HID_BTN_PLUS;
    else if (streq_ci(tok[0], "HOME"))   btn = HID_BTN_HOME;
    else if (streq_ci(tok[0], "CAP"))    btn = HID_BTN_CAPTURE;
    else if (streq_ci(tok[0], "LR"))     btn = (uint16_t)(HID_BTN_L | HID_BTN_R);

    if (btn != HID_BTN_NONE) {
        uint16_t hold = HID_DEFAULT_HOLD_MS;
        uint16_t rel  = HID_DEFAULT_RELEASE_MS;
        if (ntok >= 2u) {
            (void)parse_u16(tok[1], &hold);
        }
        if (ntok >= 3u) {
            (void)parse_u16(tok[2], &rel);
        }
        bool ok = HID_Gamepad_PushBtn(btn, HID_HAT_NEUTRAL, hold, rel);
        send_str(ok ? "OK\r\n" : "ERR FULL\r\n");
        return;
    }

    send_str("ERR CMD (try HELP)\r\n");
}

/* -------------------------------------------------------------------------- */
/* Public API & HAL Callbacks                                                 */
/* -------------------------------------------------------------------------- */

void SerialCmd_Init(UART_HandleTypeDef *huart) {
    s_huart           = huart;
    s_rx_head         = 0u;
    s_rx_tail         = 0u;
    s_tx_head         = 0u;
    s_tx_tail         = 0u;
    s_tx_inflight     = 0u;
    s_rx_overflow_cnt = 0u;
    s_rx_error_cnt    = 0u;
    s_bin_wait_active = false;
    s_ascii_len       = 0u;

    scmd_start_rx_dma();
}

bool SerialCmd_SendBytes(const uint8_t *data, uint16_t len) {
    if (data == NULL || len == 0u || s_huart == NULL) {
        return false;
    }

    uint32_t pm = scmd_enter_critical();
    uint16_t used = (uint16_t)((s_tx_head + SERIAL_TX_RING_SIZE - s_tx_tail) % SERIAL_TX_RING_SIZE);
    uint16_t free_space = (uint16_t)(SERIAL_TX_RING_SIZE - 1u - used);
    if (len > free_space) {
        scmd_exit_critical(pm);
        return false;
    }

    for (uint16_t i = 0u; i < len; ++i) {
        s_tx_ring[s_tx_head] = data[i];
        s_tx_head = (uint16_t)((s_tx_head + 1u) % SERIAL_TX_RING_SIZE);
    }
    scmd_kick_tx_locked();
    scmd_exit_critical(pm);
    return true;
}

void SerialCmd_Process(void) {
    while (rx_ring_avail() > 0u) {
        uint8_t b0 = rx_ring_peek(0u);

        /* 1. Binary framed command starting with 0xAA 0x56 */
        if (b0 == SERIAL_CMD_HDR0) {
            s_ascii_len = 0u;

            if (rx_ring_avail() < 2u) {
                uint32_t now = HAL_GetTick();
                if (!s_bin_wait_active) {
                    s_bin_wait_active = true;
                    s_bin_wait_start  = now;
                } else if ((uint32_t)(now - s_bin_wait_start) >= SERIAL_BIN_TIMEOUT_MS) {
                    rx_ring_drop(1u);
                    s_bin_wait_active = false;
                    continue;
                }
                break;
            }

            if (rx_ring_peek(1u) != SERIAL_CMD_HDR1) {
                rx_ring_drop(1u);
                s_bin_wait_active = false;
                continue;
            }

            if (rx_ring_avail() < (uint16_t)sizeof(SerialCmdFrame_t)) {
                uint32_t now = HAL_GetTick();
                if (!s_bin_wait_active) {
                    s_bin_wait_active = true;
                    s_bin_wait_start  = now;
                } else if ((uint32_t)(now - s_bin_wait_start) >= SERIAL_BIN_TIMEOUT_MS) {
                    rx_ring_drop(2u);
                    s_bin_wait_active = false;
                    continue;
                }
                break;
            }

            /* Copy full 18-byte candidate frame and verify CRC16-CCITT */
            SerialCmdFrame_t frame;
            uint8_t *raw = (uint8_t *)&frame;
            for (uint16_t i = 0u; i < (uint16_t)sizeof(frame); ++i) {
                raw[i] = rx_ring_peek(i);
            }
            s_bin_wait_active = false;

            uint16_t calc_crc = SerialCmd_CRC16_CCITT(raw, (uint16_t)(sizeof(frame) - 2u));
            if (calc_crc != frame.crc16) {
                scmd_send_ack(frame.cmd, frame.seq, SACK_BAD_CRC);
                rx_ring_drop(2u);
                continue;
            }

            rx_ring_drop((uint16_t)sizeof(frame));
            scmd_handle_binary(&frame);
            continue;
        }

        /* 2. Plain ASCII command line (for manual serial terminal debugging) */
        s_bin_wait_active = false;
        rx_ring_drop(1u);

        if (b0 == '\r' || b0 == '\n') {
            if (s_ascii_len > 0u) {
                s_ascii_buf[s_ascii_len] = '\0';
                scmd_handle_ascii(s_ascii_buf);
                s_ascii_len = 0u;
            }
        } else if ((b0 >= 0x20u && b0 <= 0x7Eu) || b0 == '\t') {
            if (s_ascii_len < (uint8_t)(sizeof(s_ascii_buf) - 1u)) {
                s_ascii_buf[s_ascii_len++] = (char)b0;
            }
        }
    }
}

void SerialCmd_OnRxEvent(UART_HandleTypeDef *huart, uint16_t size) {
    if (huart != s_huart) {
        return;
    }
    if (size > (uint16_t)sizeof(s_rx_dma_buf)) {
        size = (uint16_t)sizeof(s_rx_dma_buf);
    }
    for (uint16_t i = 0u; i < size; ++i) {
        uint16_t next = (uint16_t)((s_rx_head + 1u) % SERIAL_RX_RING_SIZE);
        if (next == s_rx_tail) {
            s_rx_overflow_cnt++;
            break;
        }
        s_rx_ring[s_rx_head] = s_rx_dma_buf[i];
        s_rx_head = next;
    }
    scmd_start_rx_dma();
}

void SerialCmd_OnTxCplt(UART_HandleTypeDef *huart) {
    if (huart != s_huart) {
        return;
    }
    uint32_t pm = scmd_enter_critical();
    s_tx_tail = (uint16_t)((s_tx_tail + s_tx_inflight) % SERIAL_TX_RING_SIZE);
    s_tx_inflight = 0u;
    scmd_kick_tx_locked();
    scmd_exit_critical(pm);
}

void SerialCmd_OnError(UART_HandleTypeDef *huart) {
    if (huart != s_huart) {
        return;
    }
    s_rx_error_cnt++;
    __HAL_UART_CLEAR_OREFLAG(huart);
    __HAL_UART_CLEAR_FEFLAG(huart);
    __HAL_UART_CLEAR_NEFLAG(huart);
    __HAL_UART_CLEAR_PEFLAG(huart);
    scmd_start_rx_dma();
}
