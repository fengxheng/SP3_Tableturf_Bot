# SP3 Tableturf Bot

[简体中文](README.md) | [繁體中文](README.zh-TW.md) | **English** | [日本語](README.ja.md)

Computer-vision assistant and fully automated battle bot for *Splatoon 3* Tableturf Battle.

Two ready-to-use setups are provided:

- **Assist / Spectator Mode** (PC + 1080p HDMI capture card only): Captures live Switch gameplay to detect the board, hand cards, SP gauge, and remaining turns, overlaying real-time state and Top-4 move recommendations with score breakdowns from the pure C99 AI engine.
- **Full Autopilot Loop Mode** (PC + HDMI capture card + STM32F103 virtual gamepad + USB-TTL adapter): Combines live vision with a C99 closed-loop FSM and out-of-battle menu automation to automatically select dojo NPCs, switch Lv.1–3 difficulties, change deck pages per stage or per NPC, handle mulligans, play regular and Special moves, skip post-match popups, rematch, persist win-rate stats, and archive match replays.

---

## Key Features

- **Platform-Independent Pure C99 Core Engine ([`core/`](core))**
  - Zero dynamic allocation (`malloc`-free), bundling a read-only ROM catalog of all 266 cards and 30 official NPCs from *Splatoon 3* v12.0.0 ([`core/card_catalog_rom.h`](core/card_catalog_rom.h)).
  - Combines a simultaneous-play adversarial matrix, a T3–T1 endgame DFS solver, a Flash-quantized `64→96→48→3` L3-NNUE evaluator (`11,484 B` ROM / `0 B` BSS), and a bitboard-accelerated reentrant Rollout search (PC default `--rollout-budget 1600` per turn with multi-threaded execution).
  - Reference real-hardware result: V4.0 achieved `916W / 66L / 10D` (~`92.3%` win rate) across 992 unbiased Lv.3 matches.
- **Lightweight 1080p Vision Pipeline ([`platform/pc/vision/`](platform/pc/vision))**
  - Built on fixed-grid OpenCV/NumPy sampling, CIE Lab color matching, and binary/grayscale glyph matching—no deep learning models or external OCR engines required.
  - Handles flame-spillover immunity around special cells, brightness normalization for dimmed unplayable cards, texture-difference Special preview tracking, and IoU anchor verification.
  - [`platform/pc/configs/`](platform/pc/configs) ships 10 calibration configs ([`map_config_default.json`](platform/pc/configs/map_config_default.json) plus 9 official stage configs), supporting automatic stage switching on the fly as well as calibration-free online extraction and caching for unseen stages.
- **Full Out-of-Battle Menu Automation**
  - Supports all 30 official v12.0.0 NPCs (17 real-capture name templates + 54-glyph `32×32` anti-aliased grayscale multi-frame voting), Lv.1–3 difficulty progression with locked-level policies (`climb` / `clamp` / `skip`), auto-stop by total matches or wins (`battles` / `wins`), and automatic handling of XP/rank-up/new-stage popups and unmet NPC prompts.
- **Web Monitor & Live Control Studio ([`platform/browser/`](platform/browser), recommended for daily use)**
  - Powered by Python's standard library `ThreadingHTTPServer` (MJPEG live stream + SSE telemetry), requiring zero extra third-party dependencies.
  - Lets you pick capture cards and serial ports, toggle autopilot, hot-edit NPC lists/levels/match quotas/deck mappings, and toggle match recording directly from the browser.
- **Low-Cost STM32F103 USB HID Virtual Gamepad ([`platform/stm32f103_hid/`](platform/stm32f103_hid))**
  - Emulates a HORI Pokken wired controller (`VID: 0x0F0D`, `PID: 0x0092`, `125 Hz` polling), tailored for `STM32F103C6T6` (`32 KB Flash / 10 KB SRAM`).
- **Complete Offline Research Toolchain**
  - Includes per-map/per-NPC deck overrides, persistent win-rate analytics, self-play weight tuning ([`tuner_sim.py`](platform/pc/tuner_sim.py)), L3-NNUE QAT training ([`nnue_trainer.py`](platform/pc/nnue_trainer.py)), Lv.3 NPC behavior calibration ([`npc_calibrator.py`](platform/pc/npc_calibrator.py)), and deck evolutionary optimization ([`deck_optimizer.py`](platform/pc/deck_optimizer.py)).

---

## Architecture & Data Flow

```mermaid
flowchart LR
    SW["Switch (1080p HDMI Out)"] --> CAP["USB HDMI Capture Card"]
    CAP --> VIS["PC Vision & Menu Detector (OpenCV / NumPy)"]
    VIS --> CORE["Pure C99 Core (AI Engine + Closed-Loop FSM)"]
    CORE -->|"USB-TTL Serial (115200 bps)"| STM["STM32F103 (HORI Pokken USB HID)"]
    STM -->|"Dock USB Port"| SW
    VIS <-->|"MJPEG + SSE / REST"| WEB["Web Studio (http://127.0.0.1:8765)"]
    CORE <--> WEB
```

---

## Requirements & Hardware Setup

### 1. Software Requirements

- **OS**: Primarily validated on **Windows** (`CAP_MSMF` video capture backend, with one-click [`start_web.bat`](platform/browser/start_web.bat)); the [`core/`](core) C99 engine itself supports Windows / Linux / macOS.
- **Python & Package Manager**: Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/) (dependencies in [`pyproject.toml`](pyproject.toml): `numpy>=1.26.0`, `opencv-python>=4.9.0`, `pyserial>=3.5`; dev dependency `pytest>=8.0.0`).
- **C99 Build Toolchain**: C99 compiler (MinGW64 GCC recommended on Windows; MSVC also supported) + CMake `>= 3.16` + Ninja.
- **STM32 Firmware Build (only if compiling firmware yourself)**: `arm-none-eabi-gcc` + CMake `>= 3.22` + Ninja.

### 2. Hardware List

| Component | Mode | Notes & Wiring |
| :--- | :--- | :--- |
| 1080p USB HDMI Capture Card | Assist / Autopilot | Must reliably output `1920×1080` video |
| `STM32F103C6T6` board (or compatible F103) | Autopilot only | Default linker script targets `32 KB Flash / 10 KB SRAM` |
| USB-to-TTL Serial Adapter | Autopilot only | Connect to `USART1`: `PA9 (TX)` ↔ adapter `RX`, `PA10 (RX)` ↔ adapter `TX`, `GND` ↔ `GND`, `115200 8N1` |
| USB Data Cable | Autopilot only | Connects STM32 USB port to the Switch Dock USB port |

### 3. Switch & In-Game Prerequisites

1. **In-Game Language (Required)**: Set *Splatoon 3* to **Simplified Chinese (`简体中文`)**. Built-in NPC name templates, grayscale character glyphs, and menu classifiers are calibrated against the Simplified Chinese 1080p UI.
2. **TV Resolution**: Set Switch TV Resolution to **`1920×1080`**, and set RGB Range to **Full Range** (recommended).
3. **Color Lock**: Enable **Color Lock** in *Splatoon 3* settings so ink colors stay fixed across matches (see [`Doc/V2_02`](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md)).
4. **Wired Controller Communication (Required for Autopilot)**: In Switch System Settings → Controllers and Sensors, enable **`Pro Controller Wired Communication`**.

---

## Quick Start

### Step 1: Clone & Install Python Dependencies

```powershell
git clone https://github.com/fengxheng/SP3_Tableturf_Bot.git
cd SP3_Tableturf_Bot
uv sync
```

### Step 2: Build the C99 Core Library & Run Tests

```powershell
cmake -S platform/pc -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
uv run pytest -v
```

> [!NOTE]
> [`py_bridge.py`](platform/pc/py_bridge.py) automatically searches `build/`, `build/Release/`, `build/Debug/`, and `platform/pc/build/` for `libtableturf_core.dll` (`tableturf_core.dll` with MSVC, `.so` on Linux, `.dylib` on macOS). You can also override the library path via the `TT_CORE_LIB` environment variable.

### Step 3: (Optional, Autopilot Only) Build, Flash & Test STM32F103 Firmware

```powershell
cd platform/stm32f103_hid
cmake --preset Release
cmake --build --preset Release
```

Outputs are generated under `platform/stm32f103_hid/build/Release/` (`.elf`, `.hex`, and `.bin`). Flash the firmware to your STM32F103 via serial ISP or ST-Link.

After wiring UART and plugging the STM32 USB port into the Switch Dock, return to the repository root to verify communication and pairing:

```powershell
# List available serial ports
uv run python platform/pc/hid_serial.py --list-ports

# Query STM32 USB state & button queue (replace COM6 with your port)
uv run python platform/pc/hid_serial.py --port COM6 --status

# Send L+R pairing pulse and auto-confirm with A (add --no-confirm-a to skip A)
uv run python platform/pc/hid_serial.py --port COM6 --pair

# Optional: 100-step burst stress test
uv run python platform/pc/hid_serial.py --port COM6 --stress-test 100
```

> [!TIP]
> Do not confuse the two serial flags: `--hid-port` / `--hid-baud` (default `115200`) drives the STM32 gamepad, whereas `--serial` / `--baud` (default `921600`) forwards raw `1016 B` vision state packets to external targets.

### Step 4: Launch

Choose either the **Web Studio** (recommended) or the **CLI Desktop Window**.

#### Option A: Web Studio (Recommended)

On Windows, double-click [`platform/browser/start_web.bat`](platform/browser/start_web.bat), or run from the repository root:

```powershell
# Serves http://127.0.0.1:8765 and opens your browser automatically
uv run python platform/browser/server.py

# Optional: preconfigure capture card, HID port, and start capture + autopilot immediately
uv run python platform/browser/server.py --port 8765 --auto-start --source UVC02 --hid-port COM6 --auto
```

Common flags:
- `--host` (default `127.0.0.1`), `--port` (default `8765`)
- `--no-open`: Do not auto-open the browser
- `--save-wins` / `--save-all`: Enable lightweight win archiving / full loss+draw archiving with lightweight wins
- `--settings <path>`: Custom config file path (defaults to `platform/browser/user_settings.json`, ignored by `.gitignore`)

#### Option B: CLI Desktop Window ([`vision_extractor.py`](platform/pc/vision_extractor.py))

Check available video capture devices first (omitting `--source` prompts interactively on startup):

```powershell
uv run python platform/pc/vision_extractor.py --list-devices
```

**1. Assist / Spectator Mode**

```powershell
# Clean raw video feed (press 'd' anytime to toggle the debug overlay)
uv run python platform/pc/vision_extractor.py --source UVC02

# Launch with debug overlay + live C99 Top-4 move recommendations
uv run python platform/pc/vision_extractor.py --debug --ai --source UVC02
```

Useful AI flags:
- `--rollout-budget <N>`: Per-turn rollout budget (default `1600`, `0` to disable, max `4000`)
- `--rollout-threads <N>`: Worker threads for rollout (`0` = auto)
- `--weights <json>`: Custom weights JSON (press `r` in the window to hot-reload)
- `--enemy-mode auto|passerby`: Opponent belief mode (`auto` resolves NPC/Mirror from menu/CLI; set `passerby` for unknown opponents)

**2. Full Autopilot Mode**

> [!NOTE]
> Starts `PAUSED` by default so you can inspect alignment before pressing `SPACE` to engage. Pass `--auto` to start immediately, or `--headless` (`--no-window`) to run without a window. Specifying `--deck 1..32` or configuring `map_decks.json` is recommended.

```powershell
# 1) Auto-rematch for 10 battles, cancel rematch & pause on completion, archive all matches
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --max-battles 10 --save-all

# 2) Target a specific NPC (1..30 index or name) and clear Lv.1 -> Lv.2 -> Lv.3 (3 wins each)
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc "Aggro Jelly" --levels 1,2,3 --battles-per-stage 3 --count-mode wins

# 3) Auto-switch through NPCs sequentially (skips unmet NPCs, climbs locked levels; add --loop-npcs to loop)
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc 1 --levels 1,2,3 --battles-per-stage 3 --count-mode wins --locked-level climb

# 4) Rotate through a custom NPC list or range (e.g. 1,3,7 or 1-10; use --locked-level skip to skip locked levels)
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc-list 1,3,7 --levels 1 --battles-per-stage 2
```

---

## Window Hotkeys

Active when the video window is open via [`vision_extractor.py`](platform/pc/vision_extractor.py):

| Key | Action | Notes |
| :--- | :--- | :--- |
| `SPACE` | Toggle autopilot (`AUTO:ON / PAUSED`) | Pausing resets the FSM and clears the STM32 queue |
| `d` | Toggle debug overlay (clean feed / overlay) | — |
| `l` | Send `L+R` + auto-confirm `A` pairing pulse | Requires `--hid-port` |
| `c` | Emergency clear STM32 queue & reset FSM/menu state | Requires `--hid-port` |
| `a` / `Enter`, `b`, `x`, `y` | Manual single button tap | Requires `--hid-port` |
| `↑` / `↓` / `←` / `→` | Manual D-Pad tap | Requires `--hid-port` (Windows `waitKeyEx` keycodes) |
| `p` | Save 1080p overlay + raw PNG snapshots | Saved to `debug_output/snap_<timestamp>_*.png` |
| `s` | Permanently save current match data | Saved to `debug_output/matches/` |
| `t` | Print current session win-rate summary | Requires stats enabled |
| `m` | Manually cycle to the next map config | Available when 2+ map configs are loaded |
| `r` | Hot-reload `--weights` and recompute AI | Requires `--ai` |
| `q` / `ESC` | Quit | Clears STM32 button queue on exit |

---

## Deck Configuration (Per-Map / Per-NPC Overrides)

Copy [`platform/pc/configs/map_decks.example.json`](platform/pc/configs/map_decks.example.json) to `platform/pc/configs/map_decks.json` (git-ignored) so it loads automatically on startup, or pass `--deck-config <path>` (`--deck-config none` to disable).

Resolution precedence: **`npc_decks` (`slot > 0`) > `map_decks` > `default_deck`** (valid slots `1..32`; `0` keeps the currently highlighted deck).

Example configuration:

```json
{
  "default_deck": 1,
  "deck_names": {
    "1": "Universal Optimal",
    "2": "Box Seats Spec",
    "3": "Double Gemini Spec"
  },
  "map_decks": {
    "SmallSquare": 2,
    "WDiamond": 3
  },
  "npc_decks": {
    "Mr. Coco": 1
  },
  "deck_cards": {
    "1": [3, 6, 16, 35, 56, 57, 61, 64, 120, 128, 135, 182, 187, 214, 258]
  }
}
```

- Keys in `map_decks` and `npc_decks` accept official code names, English names, or Simplified Chinese names (NPCs also accept `1..30` catalog indices and aliases).
- `deck_cards` (optional) maps a slot to 15 unique official card IDs (`1..266`), giving Rollout full deck visibility from Turn 1 before all cards are drawn.
- Inline CLI overrides are also supported:
  ```powershell
  uv run python platform/pc/vision_extractor.py --source UVC02 --map-decks SmallSquare=2,WDiamond=3 --npc-decks "Mr. Coco=10"
  ```
- Recommended universal and 15-stage specialist decks are documented in [`Doc/V2_06`](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) and [`optimal_decks.json`](platform/pc/configs/optimal_decks.json).

---

## Calibration, Recording & Win-Rate Analytics

### Interactive Calibration

Ten 1080p stage configs are bundled out of the box, with automatic stage switching and online extraction for unseen boards (pass `--no-auto-map` to lock a single map). Only run the calibration tool if your capture card has severe color shift or you need to fine-tune grid points, wall masks, or turn templates:

```powershell
uv run python platform/pc/calibrate.py --config platform/pc/configs/map_config_default.json
```

### Match Recording & Replays

[`vision_extractor.py`](platform/pc/vision_extractor.py) caches each match in memory/disk by default (disable with `--no-auto-record`; no raw video is recorded—only `packets.bin`, `events.log`, `meta.json`, and keyframe PNGs; unsaved caches are purged on the next match):

- Press `s` in the window: Permanently save the current match to `debug_output/matches/`.
- `--save-losses`: Auto-save losses and draws in full (including `keyframes/` PNGs).
- `--save-wins`: Auto-save wins in lightweight mode (`packets.bin`, `events.log`, `meta.json` only, skipping PNGs).
- `--save-all`: Enables both `--save-losses` and `--save-wins`.

### Win-Rate Stats & Win/Loss Diagnostics

Match history is saved by default to `debug_output/stats/match_history.jsonl` (disable with `--no-stats`):

```powershell
# View win-rate breakdown (supports --by all/npc/map/deck/level/session and --export-md / --export-csv)
uv run python platform/pc/winrate_stats.py --by all --latest-session

# Generate win/loss diagnostic metrics from archived matches
uv run python platform/pc/winloss_report.py --matches-dir debug_output/matches --since 20261201_2220
```

---

## Directory Structure

```text
SP3_Tableturf_Bot/
├── core/                         # Pure C99 platform-independent core (AI engine, L3-NNUE, bitboard rollout, FSM, ROM catalog)
├── platform/
│   ├── browser/                  # Web monitor & hot-control studio (ThreadingHTTPServer + MJPEG + SSE + offline UI)
│   ├── pc/                       # PC vision, calibration, C99 ctypes bridge, serial HID driver, offline tuning/optimization
│   │   ├── configs/              # Stage calibrations, NPC templates/glyphs, turn templates, official DB, weights/decks JSON
│   │   └── vision/               # Lightweight vision, menu detection, deck tracker, session automator, stats, recorder
│   └── stm32f103_hid/            # STM32F103C6T6 HORI Pokken USB HID virtual gamepad firmware project
├── tests/                        # C99 unit tests and pytest suites (vision, menu, bridge, web, deck optimizer)
├── Doc/                          # V2_01 ~ V2_08 architecture, vision, AI evolution, and match diagnosis docs
├── TASK_PROGRESS.md              # Milestone plan and detailed changelog
└── pyproject.toml                # Python dependencies and pytest config (managed by uv)
```

---

## Advanced Offline Tools (For Developers)

<details>
<summary>Expand: Offline self-play tuning, NPC calibration, deck optimization, and NNUE training</summary>

1. **AI Benchmarks & Evolutionary Weight Tuning ([`tuner_sim.py`](platform/pc/tuner_sim.py))**
   ```powershell
   uv run python platform/pc/tuner_sim.py --mode bench --games 20
   uv run python platform/pc/tuner_sim.py --mode tune --generations 10 --games 12 --save-json platform/pc/configs/tuned_weights.json --export-header core/default_weights.h
   ```

2. **Real-Match Lv.3 NPC Calibration ([`npc_calibrator.py`](platform/pc/npc_calibrator.py))**
   ```powershell
   uv run python platform/pc/npc_calibrator.py --since 20261208 --workers 16 --out platform/pc/configs/calibrated_npc_weights.json
   ```

3. **Deck Evolutionary Optimization ([`deck_optimizer.py`](platform/pc/deck_optimizer.py))**
   ```powershell
   uv run python platform/pc/deck_optimizer.py --mode optimize-weak5 --calibrated-npc-json platform/pc/configs/calibrated_npc_weights.json --workers 16
   ```

4. **L3-NNUE QAT Training & ROM Catalog Drift Check**
   - [`nnue_trainer.py`](platform/pc/nnue_trainer.py): Pure NumPy parallel self-play generator and STE quantization-aware trainer outputting [`core/nnue_weights.h`](core/nnue_weights.h).
   - [`export_rom_catalog.py`](platform/pc/export_rom_catalog.py): Exports read-only [`core/card_catalog_rom.h`](core/card_catalog_rom.h) from the official DB and supports `--check` verification.

</details>

---

## Troubleshooting

1. **Cannot find `libtableturf_core` shared library**
   - Make sure `cmake -S platform/pc -B build -G Ninja` and `cmake --build build` succeeded and produced `libtableturf_core.dll` (or `.so` / `.dylib`) inside `build/`, or point `TT_CORE_LIB` to its absolute path.
2. **Switch does not respond to STM32 button presses**
   - Verify **`Pro Controller Wired Communication`** is enabled in Switch System Settings.
   - Verify UART wiring is crossed properly (`PA9 TX` ↔ `RX`, `PA10 RX` ↔ `TX`, shared `GND`).
   - Run `hid_serial.py --port COM6 --status` and send `L+R` on the Switch *Change Grip/Order* screen via `--pair` (or press `l` in the video window).
3. **Confusing serial port and baudrate flags**
   - `--hid-port` (default `--hid-baud 115200`) controls the STM32 virtual gamepad; `--serial` (default `--baud 921600`) is solely for streaming `1016 B` state packets.
4. **Board colors, hand cards, or NPC recognition errors**
   - Ensure *Splatoon 3* language is set to **Simplified Chinese (`简体中文`)** (other UI languages will break NPC and menu recognition), capture resolution is **`1920×1080`**, and **Color Lock** + **Full Range** RGB are enabled.
   - If your capture card has heavy color cast, recalibrate color swatches with [`calibrate.py`](platform/pc/calibrate.py).
5. **Capture device missing or fails to open**
   - Close OBS, PotPlayer, or other apps holding the capture card, then run `--list-devices` to check device indices/names (`CAP_MSMF` backend on Windows).

---

## Design Docs & References

> [!NOTE]
> `TASK_PROGRESS.md` and the `Doc/V2_01`–`Doc/V2_08` design documents are written in Simplified Chinese.

| Document | Description |
| :--- | :--- |
| [`TASK_PROGRESS.md`](TASK_PROGRESS.md) | Task roadmap, milestone status, and detailed progress log |
| [`Doc/V2_01`](Doc/V2_01_系统总体架构与跨平台解耦规范.md) | System architecture, 1016B protocol, and cross-platform decoupling spec |
| [`Doc/V2_02`](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md) | 1080p vision pipeline, calibration, and menu detection design |
| [`Doc/V2_03`](Doc/V2_03_平台无关C99决策引擎与PC调参方案.md) | Pure C99 decision engine and PC self-play tuning scheme |
| [`Doc/V2_04`](Doc/V2_04_跨平台闭环控制与STM32嵌入式实现规范.md) | Closed-loop FSM control and STM32 USB HID implementation spec |
| [`Doc/V2_05`](Doc/V2_05_AI决策引擎高胜率演进方案.md) | L1→L2→L3-NNUE high-win-rate AI evolution roadmap |
| [`Doc/V2_06`](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) | All 15 official stage specialist and universal optimal deck report |
| [`Doc/V2_07`](Doc/V2_07_V4全场景高胜率与廉价嵌入式演进规划.md) | V4 bitboard/rollout and low-cost MCU roadmap |
| [`Doc/V2_08`](Doc/V2_08_V3.3实机胜负对照诊断报告.md) | Real-hardware win/loss comparative diagnostic report |

---

## License

Released under the [MIT License](LICENSE) for technical learning and offline/single-player research only.
