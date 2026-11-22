/**
 * @file hid_gamepad.c
 * @brief HORI Pokken Tournament DX Pro Pad USB HID driver & 8 ms non-blocking button queue.
 */

#include "hid_gamepad.h"

#include "main.h"
#include "usb_device.h"
#include "usbd_customhid.h"

#include <string.h>

/* -------------------------------------------------------------------------- */
/* Constants & Internal Types                                                 */
/* -------------------------------------------------------------------------- */

/* 63 * 8 ms = 504 ms neutral warmup after USB enumeration (V2-04 §4.1) */
#define HID_BOOT_IDLE_TICKS   63u

typedef enum {
    HID_SUB_IDLE    = 0,
    HID_SUB_HOLD    = 1,
    HID_SUB_RELEASE = 2
} HID_SubPhase_e;

typedef struct {
    uint16_t btns;
    uint8_t  hat;
    uint8_t  lx;
    uint8_t  ly;
    uint8_t  rx;
    uint8_t  ry;
    uint16_t hold_ticks;
    uint16_t release_ticks;
} HID_Action_t;

/* -------------------------------------------------------------------------- */
/* External USB Handle                                                        */
/* -------------------------------------------------------------------------- */

extern USBD_HandleTypeDef hUsbDeviceFS;

/* -------------------------------------------------------------------------- */
/* Private State (Main SRAM, statically allocated, zero malloc)               */
/* -------------------------------------------------------------------------- */

static volatile bool     s_tick_8ms_flag = false;

static HID_Action_t      s_queue[HID_QUEUE_CAPACITY];
static volatile uint8_t  s_q_head  = 0u;
static volatile uint8_t  s_q_tail  = 0u;
static volatile uint8_t  s_q_count = 0u;

static HID_Action_t      s_active;
static volatile uint8_t  s_subphase   = HID_SUB_IDLE;
static volatile uint16_t s_ticks_left = 0u;

static volatile uint16_t s_selftest_left = 0u;
static uint8_t           s_selftest_idx  = 0u;

static HID_UsbState_e    s_usb_state   = HID_USB_DISCONNECTED;
static uint16_t          s_warmup_done = 0u;

static uint32_t          s_tx_ok_count   = 0u;
static uint32_t          s_tx_busy_count = 0u;

#define HID_USBLOG_CAP 24u
static HID_UsbLogEntry_t s_usblog[HID_USBLOG_CAP];
static volatile uint8_t  s_usblog_cnt = 0u;

void HID_UsbLog_Record(uint8_t tag, uint8_t ep, const uint8_t *setup8) {
    if (s_usblog_cnt >= HID_USBLOG_CAP) {
        return;
    }
    HID_UsbLogEntry_t *e = &s_usblog[s_usblog_cnt++];
    e->tag = tag;
    e->ep  = ep;
    if (setup8 != NULL) {
        memcpy(e->setup, setup8, 8u);
    } else {
        memset(e->setup, 0, 8u);
    }
}

uint8_t HID_UsbLog_GetCount(void) {
    return s_usblog_cnt;
}

bool HID_UsbLog_GetEntry(uint8_t idx, HID_UsbLogEntry_t *out) {
    if (idx >= s_usblog_cnt || out == NULL) {
        return false;
    }
    *out = s_usblog[idx];
    return true;
}

/* Static 4-byte aligned 8-byte TX report buffer in Main SRAM */
static HORI_Report_t __attribute__((aligned(4))) s_tx_report;

/* -------------------------------------------------------------------------- */
/* Critical Section & Helpers                                                 */
/* -------------------------------------------------------------------------- */

static inline uint32_t hid_enter_critical(void) {
    uint32_t primask = __get_PRIMASK();
    __disable_irq();
    return primask;
}

static inline void hid_exit_critical(uint32_t primask) {
    __set_PRIMASK(primask);
}

static uint16_t hid_ms_to_ticks(uint16_t ms) {
    if (ms == 0u) {
        return 0u;
    }
    uint32_t ticks = ((uint32_t)ms + (HID_TICK_PERIOD_MS - 1u)) / HID_TICK_PERIOD_MS;
    return (ticks > 65535u) ? 65535u : (uint16_t)ticks;
}

static void hid_fill_neutral(HORI_Report_t *rep) {
    rep->buttons = HID_BTN_NONE;
    rep->hat     = HID_HAT_NEUTRAL;
    rep->lx      = HID_STICK_CENTER;
    rep->ly      = HID_STICK_CENTER;
    rep->rx      = HID_STICK_CENTER;
    rep->ry      = HID_STICK_CENTER;
    rep->vendor  = 0x00u;
}

static bool hid_pop_action(HID_Action_t *out) {
    uint32_t pm = hid_enter_critical();
    if (s_q_count == 0u) {
        hid_exit_critical(pm);
        return false;
    }
    *out = s_queue[s_q_tail];
    s_q_tail = (uint8_t)((s_q_tail + 1u) % HID_QUEUE_CAPACITY);
    s_q_count--;
    hid_exit_critical(pm);
    return true;
}

static void hid_feed_selftest(void) {
    static const struct {
        uint16_t btns;
        uint8_t  hat;
    } k_pattern[7] = {
        { HID_BTN_NONE, HID_HAT_UP    },
        { HID_BTN_NONE, HID_HAT_RIGHT },
        { HID_BTN_NONE, HID_HAT_DOWN  },
        { HID_BTN_NONE, HID_HAT_LEFT  },
        { HID_BTN_A,    HID_HAT_NEUTRAL },
        { HID_BTN_B,    HID_HAT_NEUTRAL },
        { HID_BTN_X,    HID_HAT_NEUTRAL },
    };

    while (s_selftest_left > 0u && s_q_count < 8u) {
        uint8_t idx = s_selftest_idx;
        if (!HID_Gamepad_PushBtn(k_pattern[idx].btns,
                                 k_pattern[idx].hat,
                                 HID_DEFAULT_HOLD_MS,
                                 HID_DEFAULT_RELEASE_MS)) {
            break;
        }
        s_selftest_idx = (uint8_t)((idx + 1u) % 7u);
        s_selftest_left--;
    }
}

/* -------------------------------------------------------------------------- */
/* Public API Implementation                                                  */
/* -------------------------------------------------------------------------- */

void HID_Gamepad_Init(void) {
    uint32_t pm = hid_enter_critical();
    s_tick_8ms_flag = false;
    s_q_head        = 0u;
    s_q_tail        = 0u;
    s_q_count       = 0u;
    s_subphase      = HID_SUB_IDLE;
    s_ticks_left    = 0u;
    s_selftest_left = 0u;
    s_selftest_idx  = 0u;
    s_usb_state     = HID_USB_DISCONNECTED;
    s_warmup_done   = 0u;
    s_tx_ok_count   = 0u;
    s_tx_busy_count = 0u;
    memset(&s_active, 0, sizeof(s_active));
    hid_fill_neutral(&s_tx_report);
    hid_exit_critical(pm);
}

void HID_Gamepad_OnTim8msISR(void) {
    /* V2-04 §4.2: NEVER call USBD_CUSTOM_HID_SendReport inside ISR */
    s_tick_8ms_flag = true;
}

bool HID_Gamepad_PushRaw(
    uint16_t btns,
    uint8_t  hat,
    uint8_t  lx,
    uint8_t  ly,
    uint8_t  rx,
    uint8_t  ry,
    uint16_t hold_ms,
    uint16_t release_ms
) {
    HID_Action_t act;
    act.btns          = btns;
    act.hat           = (hat <= HID_HAT_NEUTRAL) ? hat : HID_HAT_NEUTRAL;
    act.lx            = lx;
    act.ly            = ly;
    act.rx            = rx;
    act.ry            = ry;
    act.hold_ticks    = hid_ms_to_ticks(hold_ms);
    act.release_ticks = hid_ms_to_ticks(release_ms);

    uint32_t pm = hid_enter_critical();
    if (s_q_count >= HID_QUEUE_CAPACITY) {
        hid_exit_critical(pm);
        return false;
    }
    s_queue[s_q_head] = act;
    s_q_head = (uint8_t)((s_q_head + 1u) % HID_QUEUE_CAPACITY);
    s_q_count++;
    hid_exit_critical(pm);
    return true;
}

bool HID_Gamepad_PushBtn(uint16_t btns, uint8_t hat, uint16_t hold_ms, uint16_t release_ms) {
    return HID_Gamepad_PushRaw(
        btns,
        hat,
        HID_STICK_CENTER,
        HID_STICK_CENTER,
        HID_STICK_CENTER,
        HID_STICK_CENTER,
        hold_ms,
        release_ms
    );
}

bool HID_Gamepad_IsQueueEmpty(void) {
    uint32_t pm = hid_enter_critical();
    bool empty = (s_q_count == 0u) && (s_subphase == HID_SUB_IDLE) && (s_selftest_left == 0u);
    hid_exit_critical(pm);
    return empty;
}

uint8_t HID_Gamepad_GetQueueCount(void) {
    uint32_t pm = hid_enter_critical();
    uint32_t total = (uint32_t)s_q_count
                   + ((s_subphase != HID_SUB_IDLE) ? 1u : 0u)
                   + (uint32_t)s_selftest_left;
    hid_exit_critical(pm);
    return (total > 255u) ? 255u : (uint8_t)total;
}

void HID_Gamepad_ClearQueue(void) {
    uint32_t pm = hid_enter_critical();
    s_q_head        = 0u;
    s_q_tail        = 0u;
    s_q_count       = 0u;
    s_subphase      = HID_SUB_IDLE;
    s_ticks_left    = 0u;
    s_selftest_left = 0u;
    s_selftest_idx  = 0u;
    hid_fill_neutral(&s_tx_report);
    hid_exit_critical(pm);
}

bool HID_Gamepad_PairLR(void) {
    return HID_Gamepad_PushBtn(HID_BTN_L | HID_BTN_R, HID_HAT_NEUTRAL, 80u, 120u);
}

void HID_Gamepad_StartSelfTest(uint16_t steps) {
    uint32_t pm = hid_enter_critical();
    s_selftest_left = steps;
    s_selftest_idx  = 0u;
    hid_exit_critical(pm);
}

HID_UsbState_e HID_Gamepad_GetUsbState(void) {
    return s_usb_state;
}

uint32_t HID_Gamepad_GetTxOkCount(void) {
    return s_tx_ok_count;
}

uint32_t HID_Gamepad_GetTxBusyCount(void) {
    return s_tx_busy_count;
}

void HID_Gamepad_Process(void) {
    /* Track USB enumeration / disconnect transitions */
    if (hUsbDeviceFS.dev_state != USBD_STATE_CONFIGURED) {
        if (s_usb_state != HID_USB_DISCONNECTED) {
            s_usb_state   = HID_USB_DISCONNECTED;
            s_warmup_done = 0u;
            /* Cancel any mid-hold press so reconnect starts cleanly from neutral */
            uint32_t pm = hid_enter_critical();
            s_subphase   = HID_SUB_IDLE;
            s_ticks_left = 0u;
            hid_exit_critical(pm);
        }
        return;
    }

    if (s_usb_state == HID_USB_DISCONNECTED) {
        s_usb_state   = HID_USB_WARMUP;
        s_warmup_done = 0u;
    }

    /* Only emit HID report on the 8 ms TIM2 cadence */
    if (!s_tick_8ms_flag) {
        return;
    }
    s_tick_8ms_flag = false;

    /* Phase 1: 504 ms neutral warmup right after enumeration (V2-04 §4.1) */
    if (s_usb_state == HID_USB_WARMUP) {
        hid_fill_neutral(&s_tx_report);
        if (USBD_CUSTOM_HID_SendReport(&hUsbDeviceFS,
                                       (uint8_t *)&s_tx_report,
                                       (uint16_t)sizeof(s_tx_report)) == USBD_OK) {
            s_tx_ok_count++;
            s_warmup_done++;
            if (s_warmup_done >= HID_BOOT_IDLE_TICKS) {
                s_usb_state = HID_USB_READY;
            }
        } else {
            s_tx_busy_count++;
        }
        return;
    }

    /* Phase 2: Ready — stream self-test actions if enabled */
    if (s_selftest_left > 0u) {
        hid_feed_selftest();
    }

    /* If idle, pull next queued action */
    if (s_subphase == HID_SUB_IDLE) {
        if (hid_pop_action(&s_active)) {
            if (s_active.hold_ticks > 0u) {
                s_subphase   = HID_SUB_HOLD;
                s_ticks_left = s_active.hold_ticks;
            } else if (s_active.release_ticks > 0u) {
                s_subphase   = HID_SUB_RELEASE;
                s_ticks_left = s_active.release_ticks;
            }
        }
    }

    /* Build 8-byte HORI report for current subphase */
    if (s_subphase == HID_SUB_HOLD) {
        s_tx_report.buttons = s_active.btns;
        s_tx_report.hat     = s_active.hat;
        s_tx_report.lx      = s_active.lx;
        s_tx_report.ly      = s_active.ly;
        s_tx_report.rx      = s_active.rx;
        s_tx_report.ry      = s_active.ry;
        s_tx_report.vendor  = 0x00u;
    } else {
        hid_fill_neutral(&s_tx_report);
    }

    /* Transmit report; on USBD_BUSY do NOT advance queue or ticks (V2-04 §4.2) */
    uint8_t usb_ret = USBD_CUSTOM_HID_SendReport(
        &hUsbDeviceFS,
        (uint8_t *)&s_tx_report,
        (uint16_t)sizeof(s_tx_report)
    );
    if (usb_ret != USBD_OK) {
        s_tx_busy_count++;
        return;
    }

    s_tx_ok_count++;

    /* Advance subphase timing after confirmed USB submission */
    if (s_subphase == HID_SUB_HOLD) {
        if (s_ticks_left > 0u) {
            s_ticks_left--;
        }
        if (s_ticks_left == 0u) {
            if (s_active.release_ticks > 0u) {
                s_subphase   = HID_SUB_RELEASE;
                s_ticks_left = s_active.release_ticks;
            } else {
                s_subphase = HID_SUB_IDLE;
            }
        }
    } else if (s_subphase == HID_SUB_RELEASE) {
        if (s_ticks_left > 0u) {
            s_ticks_left--;
        }
        if (s_ticks_left == 0u) {
            s_subphase = HID_SUB_IDLE;
        }
    }
}

void HID_Gamepad_UpdateLed(void) {
    /* PC13 on Blue Pill is active-LOW: RESET = LED ON, SET = LED OFF */
    uint32_t now = HAL_GetTick();
    bool led_on = false;

    if (s_usb_state != HID_USB_READY) {
        /* Slow 500 ms blink: waiting for USB enumeration / warmup */
        led_on = ((now / 500u) & 1u) != 0u;
    } else if (!HID_Gamepad_IsQueueEmpty()) {
        /* Fast 80 ms blink: actively executing button actions */
        led_on = ((now / 80u) & 1u) != 0u;
    } else {
        /* Heartbeat: 100 ms pulse every 1000 ms (USB ready & idle) */
        led_on = (now % 1000u) < 100u;
    }

    HAL_GPIO_WritePin(LED_GPIO_Port, LED_Pin, led_on ? GPIO_PIN_RESET : GPIO_PIN_SET);
}
