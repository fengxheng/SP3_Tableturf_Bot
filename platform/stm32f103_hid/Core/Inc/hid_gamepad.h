/**
 * @file hid_gamepad.h
 * @brief HORI Pokken Tournament DX Pro Pad USB HID driver & 8 ms non-blocking button queue.
 *
 * Implements the V2-04 §4.1-4.2 Switch HID specification on STM32F103C8T6:
 *  - VID=0x0F0D, PID=0x0092, 86-byte report descriptor, 8-byte IN report @ 125 Hz (8 ms)
 *  - TIM2 ISR only sets an 8 ms flag; USBD_CUSTOM_HID_SendReport is called exclusively
 *    from the main loop (retries on USBD_BUSY without advancing the queue)
 *  - Button & HAT bitmasks match core/tableturf_types.h (TT_BTN_* / TT_HAT_*) 1:1
 */

#ifndef HID_GAMEPAD_H
#define HID_GAMEPAD_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* HORI Pokken Button & HAT Constants (bit-identical to core/tableturf_types.h) */
/* -------------------------------------------------------------------------- */

#define HID_BTN_NONE        0x0000u
#define HID_BTN_Y           (1u << 0)
#define HID_BTN_B           (1u << 1)
#define HID_BTN_A           (1u << 2)
#define HID_BTN_X           (1u << 3)
#define HID_BTN_L           (1u << 4)
#define HID_BTN_R           (1u << 5)
#define HID_BTN_ZL          (1u << 6)
#define HID_BTN_ZR          (1u << 7)
#define HID_BTN_MINUS       (1u << 8)
#define HID_BTN_PLUS        (1u << 9)
#define HID_BTN_LCLICK      (1u << 10)
#define HID_BTN_RCLICK      (1u << 11)
#define HID_BTN_HOME        (1u << 12)
#define HID_BTN_CAPTURE     (1u << 13)

#define HID_HAT_UP          0x00u
#define HID_HAT_UP_RIGHT    0x01u
#define HID_HAT_RIGHT       0x02u
#define HID_HAT_DOWN_RIGHT  0x03u
#define HID_HAT_DOWN        0x04u
#define HID_HAT_DOWN_LEFT   0x05u
#define HID_HAT_LEFT        0x06u
#define HID_HAT_UP_LEFT     0x07u
#define HID_HAT_NEUTRAL     0x08u

#define HID_STICK_CENTER    0x80u

/* Default V2-04 §4.1 button timing (5 ticks hold, 6 ticks release @ 8 ms/tick) */
#define HID_DEFAULT_HOLD_MS     40u
#define HID_DEFAULT_RELEASE_MS  48u

#define HID_TICK_PERIOD_MS      8u
#define HID_QUEUE_CAPACITY      64u

/* -------------------------------------------------------------------------- */
/* Types                                                                      */
/* -------------------------------------------------------------------------- */

#pragma pack(push, 1)
typedef struct {
    uint16_t buttons;  /* Bits 0..13: Y,B,A,X,L,R,ZL,ZR,-,+,LC,RC,Home,Cap */
    uint8_t  hat;      /* 0..7 directions, 8 = neutral */
    uint8_t  lx;       /* Left stick X (0x80 = center) */
    uint8_t  ly;       /* Left stick Y (0x80 = center) */
    uint8_t  rx;       /* Right stick X (0x80 = center) */
    uint8_t  ry;       /* Right stick Y (0x80 = center) */
    uint8_t  vendor;   /* Vendor padding byte (0x00) */
} HORI_Report_t;
#pragma pack(pop)

_Static_assert(sizeof(HORI_Report_t) == 8u, "HORI Pokken HID report must be 8 bytes");

typedef enum {
    HID_USB_DISCONNECTED = 0, /* Not yet configured by Switch / PC host */
    HID_USB_WARMUP       = 1, /* Configured; sending 504 ms neutral warmup reports */
    HID_USB_READY        = 2  /* Ready to execute button queue */
} HID_UsbState_e;

/* -------------------------------------------------------------------------- */
/* Lifecycle & Main-Loop API                                                  */
/* -------------------------------------------------------------------------- */

/** Initialize HID gamepad queue and neutral report state. */
void HID_Gamepad_Init(void);

/**
 * Called from TIM2 8 ms period elapsed ISR.
 * Strictly ONLY sets a volatile flag; never calls USB stack from interrupt context.
 */
void HID_Gamepad_OnTim8msISR(void);

/**
 * Main-loop service routine. Call continuously inside while (1).
 * Handles USB connection transitions, 500 ms neutral warmup, and 8 ms HID reporting.
 */
void HID_Gamepad_Process(void);

/** Non-blocking PC13 status LED indicator (call inside while (1)). */
void HID_Gamepad_UpdateLed(void);

/* -------------------------------------------------------------------------- */
/* Button Queue API (matches core/tableturf_types.h Tableturf_HAL_t)          */
/* -------------------------------------------------------------------------- */

/** Enqueue a button/D-pad action with centered sticks. Returns false if queue full. */
bool HID_Gamepad_PushBtn(uint16_t btns, uint8_t hat, uint16_t hold_ms, uint16_t release_ms);

/** Enqueue a full action including analog stick positions. Returns false if queue full. */
bool HID_Gamepad_PushRaw(
    uint16_t btns,
    uint8_t  hat,
    uint8_t  lx,
    uint8_t  ly,
    uint8_t  rx,
    uint8_t  ry,
    uint16_t hold_ms,
    uint16_t release_ms
);

/** Returns true only when queue is empty, active hold/release finished, and self-test idle. */
bool HID_Gamepad_IsQueueEmpty(void);

/** Returns total pending actions (queued + active + remaining self-test, saturated at 255). */
uint8_t HID_Gamepad_GetQueueCount(void);

/** Immediately clear queue, abort active hold, and schedule neutral report on next 8 ms tick. */
void HID_Gamepad_ClearQueue(void);

/** Enqueue an L+R pairing tap (80 ms hold, 120 ms release) to register 1P on Switch. */
bool HID_Gamepad_PairLR(void);

/**
 * Start Step 4 hardware stress test: streams `steps` deterministic presses
 * (UP, RIGHT, DOWN, LEFT, A, B, X repeating @ 40 ms hold / 48 ms release).
 */
void HID_Gamepad_StartSelfTest(uint16_t steps);

/* -------------------------------------------------------------------------- */
/* Diagnostics                                                                */
/* -------------------------------------------------------------------------- */

HID_UsbState_e HID_Gamepad_GetUsbState(void);
uint32_t       HID_Gamepad_GetTxOkCount(void);
uint32_t       HID_Gamepad_GetTxBusyCount(void);

/* Lightweight USB handshake trace ring (for Switch enumeration diagnostics) */
typedef struct {
    uint8_t tag;      /* 'R'=Reset, 'S'=Setup, 'I'=DataIn, 'O'=DataOut, 'P'=Suspend */
    uint8_t ep;       /* Endpoint number (for I/O) or 0 */
    uint8_t setup[8]; /* Raw 8-byte SETUP packet when tag=='S' */
} HID_UsbLogEntry_t;

void    HID_UsbLog_Record(uint8_t tag, uint8_t ep, const uint8_t *setup8);
uint8_t HID_UsbLog_GetCount(void);
bool    HID_UsbLog_GetEntry(uint8_t idx, HID_UsbLogEntry_t *out);

#ifdef __cplusplus
}
#endif

#endif /* HID_GAMEPAD_H */
