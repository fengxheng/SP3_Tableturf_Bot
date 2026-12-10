# SP3 Tableturf Bot

[简体中文](README.md) | **繁體中文** | [English](README.en.md) | [日本語](README.ja.md)

《斯普拉遁 3》（Splatoon 3）佔地鬥士視覺輔助與全自動對戰工具。

本專案提供兩種直接上手的使用形態：

- **純輔助 / 觀戰模式**（僅需 PC + 1080p HDMI 擷取卡）：即時擷取 Switch 遊戲畫面並辨識棋盤、手牌、SP 與回合數，在視窗中疊加目前狀態與純 C99 AI 引擎的 Top-4 推薦落子及分項評分。
- **全自動掛機閉環模式**（PC + HDMI 擷取卡 + STM32F103 模擬控制器 + USB-TTL 序列埠）：在純輔助的基礎上結合 C99 閉環狀態機與局外選單自動化，自動完成道場選 NPC、切換 Lv.1–3 難度、依地圖或依 NPC 翻頁切換牌組、開局換牌（Mulligan）、一般落子與 Special 大招、結算略過與續戰、勝率統計持久化以及對戰復盤錄包。

---

## 核心特性

- **平台無關純 C99 核心引擎（[`core/`](core)）**
  - 全程零動態記憶體配置（零 `malloc`），內建 Splatoon 3 v12.0.0 全量 266 張卡牌與 30 名官方 NPC 唯讀 ROM 目錄（[`core/card_catalog_rom.h`](core/card_catalog_rom.h)）。
  - 整合同時出牌對抗矩陣、T3–T1 終局 DFS 求解器、FLASH 量化 `64→96→48→3` L3-NNUE 評估（`11,484 B` ROM / `0 B` BSS）以及行位圖加速的可重入 Rollout 搜尋（PC 端預設每回合 `--rollout-budget 1600`，支援多執行緒並發）。
  - 參考實機戰績：V4.0 在 992 局無偏 Lv.3 實機對局中取得 `916W / 66L / 10D`（約 `92.3%` 勝率）。
- **輕量化 1080p 視覺辨識（[`platform/pc/vision/`](platform/pc/vision)）**
  - 基於 OpenCV / NumPy 固定網格取樣、CIE Lab 色差與二值/灰階字模比對，無需深度學習模型或外部 OCR 服務。
  - 具備抗特殊格燃燒火焰串擾、壓暗無法落子手牌亮度正規化，以及同色 SP 紋理差分與 IoU 預覽定位等機制。
  - [`platform/pc/configs/`](platform/pc/configs) 內建 10 份標定設定（[`map_config_default.json`](platform/pc/configs/map_config_default.json) 與 9 張官方場地設定），支援換圖自動熱切換及未知新圖線上免標定擷取並快取。
- **局外全選單自動化**
  - 涵蓋全部 30 名官方 v12.0.0 NPC（17 份實機名稱範本 + 54 字元 `32×32` 抗鋸齒灰階字模多幀投票辨識）、Lv.1–3 難度切換與未解鎖等級策略（`climb` / `clamp` / `skip`）。
  - 支援依總局數或勝場數（`battles` / `wins`）自動停機，並自動處理經驗/升級/新場地彈窗及未結識 NPC 提示彈窗。
- **Web 監視與熱控台（[`platform/browser/`](platform/browser)，推薦日常使用）**
  - 基於 Python 標準函式庫 `ThreadingHTTPServer` 實作（MJPEG 即時視訊串流 + SSE 狀態推送），零額外第三方相依套件。
  - 支援在瀏覽器中直接選擇擷取卡與序列埠、啟停掛機、熱更新 NPC 清單/等級/局數目標/牌組對映與錄包開關。
- **低成本 STM32F103 USB HID 模擬控制器（[`platform/stm32f103_hid/`](platform/stm32f103_hid)）**
  - 模擬 HORI Pokken 有線控制器（`VID: 0x0F0D`，`PID: 0x0092`，`125 Hz` 輪詢），已適配 `STM32F103C6T6`（`32 KB Flash / 10 KB SRAM`）。
- **完整離線工具鏈**
  - 提供分圖/分 NPC 牌組覆蓋、持久化勝率統計、自博弈權重調參（[`tuner_sim.py`](platform/pc/tuner_sim.py)）、L3-NNUE 量化訓練（[`nnue_trainer.py`](platform/pc/nnue_trainer.py)）、實機 Lv.3 NPC 校準（[`npc_calibrator.py`](platform/pc/npc_calibrator.py)）及全圖牌組進化最佳化（[`deck_optimizer.py`](platform/pc/deck_optimizer.py)）。

---

## 系統架構與資料流

```mermaid
flowchart LR
    SW["Switch (1080p HDMI 輸出)"] --> CAP["USB HDMI 擷取卡"]
    CAP --> VIS["PC 視覺與選單辨識 (OpenCV / NumPy)"]
    VIS --> CORE["純 C99 核心函式庫 (AI 引擎 + 閉環 FSM)"]
    CORE -->|"USB-TTL 序列埠 (115200 bps)"| STM["STM32F103 (HORI Pokken USB HID)"]
    STM -->|"USB 底座埠"| SW
    VIS <-->|"MJPEG + SSE / REST"| WEB["Web 控制台 (http://127.0.0.1:8765)"]
    CORE <--> WEB
```

---

## 環境與硬體準備

### 1. 軟體環境

- **作業系統**：主要在 **Windows** 下驗證（視訊擷取優先使用 `CAP_MSMF`，並提供一鍵啟動指令碼 [`start_web.bat`](platform/browser/start_web.bat)）；[`core/`](core) C99 引擎本身跨平台支援 Windows / Linux / macOS。
- **Python 套件管理**：Python `>= 3.11` 與 [`uv`](https://docs.astral.sh/uv/)（核心相依套件見 [`pyproject.toml`](pyproject.toml)：`numpy>=1.26.0`、`opencv-python>=4.9.0`、`pyserial>=3.5`，開發測試相依套件 `pytest>=8.0.0`）。
- **C99 建置工具**：支援 C99 的編譯器（Windows 推薦 MinGW64 GCC，亦支援 MSVC）+ CMake `>= 3.16` + Ninja。
- **STM32 韌體編譯（僅自行編譯韌體時需要）**：`arm-none-eabi-gcc` 工具鏈 + CMake `>= 3.22` + Ninja。

### 2. 硬體清單

| 元件 | 適用模式 | 說明與接線規範 |
| :--- | :--- | :--- |
| 1080p USB HDMI 擷取卡 | 純輔助 / 全自動 | 需穩定輸出 `1920×1080` 畫面 |
| `STM32F103C6T6` 開發板（或相容 F103 板卡） | 僅全自動 | 韌體預設連結為 `32 KB Flash / 10 KB SRAM` |
| USB 轉 TTL 序列埠模組 | 僅全自動 | 接 `USART1`：`PA9 (TX)` ↔ 模組 `RX`、`PA10 (RX)` ↔ 模組 `TX`、`GND` ↔ `GND`，鮑率 `115200 8N1` |
| USB 傳輸線 | 僅全自動 | 連接 STM32 USB 埠與 Switch 底座 USB 埠 |

### 3. Switch 與遊戲前置設定

1. **遊戲語言（必設）**：必須將《斯普拉遁 3》遊戲內語言設定為 **簡體中文（`简体中文`）**（內建 NPC 名稱範本、字模與選單辨識皆基於簡體中文 1080p 介面標定）。
2. **電視輸出解析度**：Switch 系統設定 → 電視輸出解析度固定為 **`1920×1080`**，RGB 範圍建議設為 **完整範圍（Full Range）**。
3. **色覺輔助（顏色鎖定）**：建議在《斯普拉遁 3》遊戲設定中開啟 **色覺輔助（顏色鎖定）**，避免棋盤顏色動態變化導致誤判（參見 [`Doc/V2_02`](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md)）。
4. **有線控制器通訊（僅全自動模式必開）**：Switch 系統設定 → 控制器與感應器 → 開啟 **`Pro 控制器有線通訊`**。

---

## 快速開始

### 步驟 1：取得程式碼並安裝 Python 相依套件

```powershell
git clone https://github.com/fengxheng/SP3_Tableturf_Bot.git
cd SP3_Tableturf_Bot
uv sync
```

### 步驟 2：編譯 C99 核心函式庫並執行測試

```powershell
cmake -S platform/pc -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
uv run pytest -v
```

> [!NOTE]
> [`py_bridge.py`](platform/pc/py_bridge.py) 會自動在 `build/`、`build/Release/`、`build/Debug/` 與 `platform/pc/build/` 中尋找 `libtableturf_core.dll`（MSVC 編譯為 `tableturf_core.dll`，Linux 為 `.so`，macOS 為 `.dylib`）；如需使用自訂路徑，可設定環境變數 `TT_CORE_LIB`。

### 步驟 3：（選用，僅全自動）編譯、燒錄並測試 STM32F103 控制器韌體

```powershell
cd platform/stm32f103_hid
cmake --preset Release
cmake --build --preset Release
```

建置產物位於 `platform/stm32f103_hid/build/Release/`（包含 `.elf`、`.hex` 與 `.bin`），透過序列埠 ISP 或 ST-Link 燒錄至 STM32F103。

完成序列埠接線並將 STM32 USB 埠接入 Switch 底座後，回到倉庫根目錄測試通訊與配對：

```powershell
# 查看可用序列埠
uv run python platform/pc/hid_serial.py --list-ports

# 查詢 STM32 USB 狀態與按鍵佇列（將 COM6 替換為實際序列埠）
uv run python platform/pc/hid_serial.py --port COM6 --status

# 傳送 L+R 並自動按 A 確認配對（僅傳送 L+R 可追加 --no-confirm-a）
uv run python platform/pc/hid_serial.py --port COM6 --pair

# 選用：100 步連發穩定性壓測
uv run python platform/pc/hid_serial.py --port COM6 --stress-test 100
```

> [!TIP]
> 請注意區分兩種序列埠參數：`--hid-port` / `--hid-baud`（預設 `115200`）用於驅動 STM32 模擬控制器；`--serial` / `--baud`（預設 `921600`）僅用於向外設轉發 `1016 B` 視覺狀態封包。

### 步驟 4：啟動使用

提供 **Web 控制台** 與 **命令列視訊視窗** 兩種入口，推薦日常使用 Web 控制台。

#### 方式 A：Web 控制台（推薦）

Windows 可直接雙擊 [`platform/browser/start_web.bat`](platform/browser/start_web.bat)，或在倉庫根目錄執行：

```powershell
# 預設監聽 http://127.0.0.1:8765 並自動開啟瀏覽器
uv run python platform/browser/server.py

# 選用：預設擷取卡、HID 序列埠並在啟動後立即開始擷取與掛機
uv run python platform/browser/server.py --port 8765 --auto-start --source UVC02 --hid-port COM6 --auto
```

常用選用參數：
- `--host`（預設 `127.0.0.1`）、`--port`（預設 `8765`）
- `--no-open`：啟動後不自動開啟瀏覽器
- `--save-wins` / `--save-all`：啟用勝局輕量歸檔 / 敗平局全量+勝局輕量歸檔
- `--settings <path>`：指定網頁設定檔路徑（預設持久化至 `platform/browser/user_settings.json`，已被 `.gitignore` 忽略）

#### 方式 B：命令列桌面視窗（[`vision_extractor.py`](platform/pc/vision_extractor.py)）

先確認擷取卡名稱（省略 `--source` 時啟動後會在終端互動列出裝置供選擇）：

```powershell
uv run python platform/pc/vision_extractor.py --list-devices
```

**1. 純輔助 / 觀戰模式**

```powershell
# 預設開啟純淨原畫視訊視窗（視窗內按 d 可隨時熱切換除錯疊加層）
uv run python platform/pc/vision_extractor.py --source UVC02

# 啟動即開啟除錯疊加層 + 即時 C99 Top-4 推薦落子
uv run python platform/pc/vision_extractor.py --debug --ai --source UVC02
```

常用 AI 附加參數：
- `--rollout-budget <N>`：每回合 Rollout 預算（預設 `1600`，`0` 為關閉，上限 `4000`）
- `--rollout-threads <N>`：Rollout 並發執行緒數（預設 `0` 自動）
- `--weights <json>`：指定自訂權重 JSON（視窗內按 `r` 熱重載）
- `--enemy-mode auto|passerby`：對手建模模式（預設 `auto` 自動依選單/參數解析，未知路人或盲測可設為 `passerby`）

**2. 全自動掛機模式**

> [!NOTE]
> 預設以 `PAUSED` 狀態啟動以便核對畫面，按 `SPACE` 開始掛機；確認穩定後可追加 `--auto` 直接啟動，或追加 `--headless`（`--no-window`）無視窗背景執行。建議明確指定 `--deck 1..32` 或提前設定 `map_decks.json`。

```powershell
# 1) 目前對局結束後自動續戰，打滿 10 局後取消續戰並暫停，同時歸檔全部對局
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --max-battles 10 --save-all

# 2) 指定 NPC（1..30 官方序號、英文名或簡體中文名），依序刷 Lv.1 -> Lv.2 -> Lv.3（每級 3 勝）
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc 3 --levels 1,2,3 --battles-per-stage 3 --count-mode wins

# 3) 自動順序切換 NPC（自動略過未結識 NPC，未解鎖等級使用 climb 爬級，可追加 --loop-npcs 循環）
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc 1 --levels 1,2,3 --battles-per-stage 3 --count-mode wins --locked-level climb

# 4) 依指定 NPC 清單或範圍輪替（如 1,3,7 或 1-10；也可用 --locked-level skip 略過未解鎖高難度）
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc-list 1,3,7 --levels 1 --battles-per-stage 2
```

---

## 視訊視窗快速鍵速查

以下快速鍵在 [`vision_extractor.py`](platform/pc/vision_extractor.py) 開啟視訊視窗時生效：

| 按鍵 | 功能說明 | 備註 |
| :--- | :--- | :--- |
| `SPACE` | 啟停自動掛機（`AUTO:ON / PAUSED`） | 暫停時自動復位狀態機並清空 STM32 佇列 |
| `d` | 切換除錯疊加層（純淨畫面 / 疊加資訊） | — |
| `l` | 傳送 `L+R` 並自動按 `A` 確認配對 | 需傳入 `--hid-port` |
| `c` | 急停清佇列並重設 FSM 與選單狀態 | 需傳入 `--hid-port` |
| `a` / `Enter`、`b`、`x`、`y` | 手動單次按下對應控制器按鍵 | 需傳入 `--hid-port` |
| `↑` / `↓` / `←` / `→` | 手動單次按下對應十字方向鍵 | 需傳入 `--hid-port`（適配 Windows `waitKeyEx` 鍵值） |
| `p` | 儲存目前 1080p 疊加圖與原始圖 | 輸出至 `debug_output/snap_<時間戳>_*.png` |
| `s` | 永久儲存目前快取的對局資料 | 輸出至 `debug_output/matches/` |
| `t` | 在終端列印目前工作階段勝率統計表 | 需未停用統計 |
| `m` | 手動切換至下一張地圖設定 | 當存在 2 份以上地圖設定時可用 |
| `r` | 熱重載 `--weights` 權重並重算 AI 推薦 | 需開啟 `--ai` |
| `q` / `ESC` | 結束程式 | 結束時自動清空 STM32 按鍵佇列 |

---

## 牌組設定（分圖 / 分 NPC 自動切組）

將範例檔案 [`platform/pc/configs/map_decks.example.json`](platform/pc/configs/map_decks.example.json) 複製為 `platform/pc/configs/map_decks.json`（該路徑已被 `.gitignore` 忽略），程式啟動時會自動載入；也可透過 `--deck-config <path>` 指定，或傳 `--deck-config none` 停用。

槽位解析優先順序為：**`npc_decks`（`slot > 0`） > `map_decks` > `default_deck`**（合法槽位為 `1..32`，`0` 表示維持遊戲內目前反白牌組）。

設定範例：

```json
{
  "default_deck": 1,
  "deck_names": {
    "1": "通用最優",
    "2": "小巧競技場專精",
    "3": "雙子島專精"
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

- `map_decks` 與 `npc_decks` 鍵名僅解析官方代號、英文名或簡體中文名（NPC 另支援 `1..30` 官方序號與別名；如 `Mr. Coco` 亦可寫為 `椰子蟹先生` 或 `7`）。
- `deck_cards` 為選用欄位（槽位 → 15 張不重複的 `1..266` 官方卡牌編號）。設定後，即使在每局第 1 回合尚未抽完牌庫時，AI 也能立即獲知己方真實完整牌組用於 Rollout 模擬。
- 也支援在命令列臨時覆蓋：
  ```powershell
  uv run python platform/pc/vision_extractor.py --source UVC02 --map-decks SmallSquare=2,WDiamond=3 --npc-decks "Mr. Coco=10"
  ```
- 15 張官方地圖專精牌組與全圖通用牌組構築方案詳見 [`Doc/V2_06`](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) 與 [`optimal_decks.json`](platform/pc/configs/optimal_decks.json)。

---

## 標定、錄包與勝率統計

### 互動式標定

專案已內建 10 份 1080p 地圖設定檔，日常換圖會自動比對或線上擷取新圖（如需鎖定單圖可加 `--no-auto-map`）。僅在擷取卡存在明顯色偏、或需要微調棋盤網格點位/牆遮罩/回合範本時，執行互動標定工具：

```powershell
uv run python platform/pc/calibrate.py --config platform/pc/configs/map_config_default.json
```

### 對局錄包與復盤

[`vision_extractor.py`](platform/pc/vision_extractor.py) 預設開啟單局資料快取（可用 `--no-auto-record` 關閉，不錄製佔空間的原始影片，僅快取 `packets.bin`、`events.log`、`meta.json` 及關鍵幀截圖；未儲存的快取會在下一局開局時自動清理）：

- 視窗內按 `s`：手動永久儲存目前對局至 `debug_output/matches/`。
- `--save-losses`：結算辨識到敗局或平局時自動全量儲存（含 `keyframes/` PNG）。
- `--save-wins`：勝局自動輕量歸檔（僅保留 `packets.bin`、`events.log`、`meta.json`，略過 PNG 節省磁碟）。
- `--save-all`：同時開啟 `--save-losses` 與 `--save-wins`。

### 勝率統計與勝負分析

對局歷史預設持久化於 `debug_output/stats/match_history.jsonl`（可用 `--no-stats` 關閉），可隨時離線彙整統計或產生對照報告：

```powershell
# 查看歷史勝率彙整（支援 --by all/npc/map/deck/level/session 及 --export-md / --export-csv）
uv run python platform/pc/winrate_stats.py --by all --latest-session

# 分析已錄製的對戰包勝負與卡死指標
uv run python platform/pc/winloss_report.py --matches-dir debug_output/matches --since 20261201_2220
```

---

## 目錄結構

```text
SP3_Tableturf_Bot/
├── core/                         # 純 C99 平台無關核心（AI 引擎、L3-NNUE、位棋盤 Rollout、閉環 FSM、ROM 卡池）
├── platform/
│   ├── browser/                  # Web 監視與熱控台（ThreadingHTTPServer + MJPEG + SSE + 離線前端）
│   ├── pc/                       # PC 端視覺擷取、標定、C99 ctypes 橋接、序列埠控制器驅動與離線調參/最佳化指令碼
│   │   ├── configs/              # 地圖標定設定、NPC 範本/字模、回合範本、官方資料庫與權重/牌組 JSON
│   │   └── vision/               # 輕量化視覺、選單辨識、記牌器、工作階段排程、勝率統計與錄包模組
│   └── stm32f103_hid/            # STM32F103C6T6 HORI Pokken USB HID 模擬控制器韌體工程
├── tests/                        # C99 核心單元測試與 PC 視覺/選單/橋接/Web/牌組最佳化 pytest 用例
├── Doc/                          # V2_01 ~ V2_08 系統架構、視覺、AI 演進與實機診斷文件
├── TASK_PROGRESS.md              # 里程碑任務規劃與詳細變更日誌
└── pyproject.toml                # Python 相依套件與 pytest 設定（uv 管理）
```

---

## 進階離線工具（開發者向）

<details>
<summary>展開查看：離線自博弈調參、NPC 校準、牌組尋優與 NNUE 訓練指令碼</summary>

1. **AI 基準評測與權重進化調參（[`tuner_sim.py`](platform/pc/tuner_sim.py)）**
   ```powershell
   uv run python platform/pc/tuner_sim.py --mode bench --games 20
   uv run python platform/pc/tuner_sim.py --mode tune --generations 10 --games 12 --save-json platform/pc/configs/tuned_weights.json --export-header core/default_weights.h
   ```

2. **實機 Lv.3 NPC 行為校準（[`npc_calibrator.py`](platform/pc/npc_calibrator.py)）**
   ```powershell
   uv run python platform/pc/npc_calibrator.py --since 20261208 --workers 16 --out platform/pc/configs/calibrated_npc_weights.json
   ```

3. **牌組進化最佳化（[`deck_optimizer.py`](platform/pc/deck_optimizer.py)）**
   ```powershell
   uv run python platform/pc/deck_optimizer.py --mode optimize-weak5 --calibrated-npc-json platform/pc/configs/calibrated_npc_weights.json --workers 16
   ```

4. **L3-NNUE 量化感知訓練與 ROM 卡池漂移校驗**
   - [`nnue_trainer.py`](platform/pc/nnue_trainer.py)：純 NumPy 並行自博弈產生與 STE 量化感知訓練器，匯出 [`core/nnue_weights.h`](core/nnue_weights.h)。
   - [`export_rom_catalog.py`](platform/pc/export_rom_catalog.py)：從官方資料庫匯出唯讀 [`core/card_catalog_rom.h`](core/card_catalog_rom.h)，支援 `--check` 一致性校驗。

</details>

---

## 常見問題排查

1. **提示找不到 `libtableturf_core` 動態函式庫**
   - 確認已執行 `cmake -S platform/pc -B build -G Ninja` 與 `cmake --build build`，且 `build/` 下存在 `libtableturf_core.dll`（或對應平台的 `.so`/`.dylib`），或透過環境變數 `TT_CORE_LIB` 指定動態函式庫絕對路徑。
2. **Switch 接入 STM32 後沒有按鍵反應**
   - 檢查 Switch 系統設定是否已開啟 **`Pro 控制器有線通訊`**。
   - 檢查 USB-TTL 接線是否交叉正確（`PA9 TX` ↔ `RX`、`PA10 RX` ↔ `TX`、共地 `GND`）。
   - 執行 `hid_serial.py --port COM6 --status` 檢查通訊狀態，並透過 `--pair`（或視訊視窗按 `l`）在 Switch「更改握法/順序」畫面傳送 `L+R` 配對。
3. **序列埠號與鮑率設定混淆**
   - `--hid-port`（預設鮑率 `--hid-baud 115200`）才是控制 STM32 模擬控制器的介面；`--serial`（預設 `--baud 921600`）僅用於傳輸 `1016 B` 狀態資料封包。
4. **棋盤顏色、手牌或 NPC 辨識異常**
   - 確認遊戲語言已設為 **簡體中文（`简体中文`）**（非簡體中文介面將導致 NPC 與部分選單無法辨識）、擷取卡輸出解析度為 **`1920×1080`**，並建議開啟遊戲內 **色覺輔助（顏色鎖定）** 與 Switch **Full Range** RGB 輸出。
   - 若擷取卡色偏嚴重，執行 [`calibrate.py`](platform/pc/calibrate.py) 重新取樣色卡。
5. **擷取卡未出現在清單或無法開啟**
   - 先關閉 OBS、PotPlayer 或其他正在佔用擷取卡的軟體，再透過 `--list-devices` 確認裝置索引或名稱；Windows 下預設使用 `CAP_MSMF` 後端。

---

## 設計文件與資料導覽

> [!NOTE]
> 以下設計文件與進度記錄原文目前為簡體中文。

| 文件 | 說明 |
| :--- | :--- |
| [`TASK_PROGRESS.md`](TASK_PROGRESS.md) | 任務規劃、里程碑進度與詳細變更日誌 |
| [`Doc/V2_01`](Doc/V2_01_系统总体架构与跨平台解耦规范.md) | 系統總體架構、1016B 協定與跨平台解耦規範 |
| [`Doc/V2_02`](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md) | 1080p 視覺辨識、色卡標定與選單偵測方案 |
| [`Doc/V2_03`](Doc/V2_03_平台无关C99决策引擎与PC调参方案.md) | 純 C99 決策引擎與 PC 端自博弈調參方案 |
| [`Doc/V2_04`](Doc/V2_04_跨平台闭环控制与STM32嵌入式实现规范.md) | 跨平台閉環控制狀態機與 STM32 USB HID 實作規範 |
| [`Doc/V2_05`](Doc/V2_05_AI决策引擎高胜率演进方案.md) | L1→L2→L3-NNUE 高勝率決策引擎演進方案 |
| [`Doc/V2_06`](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) | 全 15 張官方地圖專精與通用高勝率牌組最佳化報告 |
| [`Doc/V2_07`](Doc/V2_07_V4全场景高胜率与廉价嵌入式演进规划.md) | V4 全場景高勝率與位棋盤/Rollout 演進規劃 |
| [`Doc/V2_08`](Doc/V2_08_V3.3实机胜负对照诊断报告.md) | 實機勝負對照診斷報告與瓶頸分析 |

---

## 授權條款

本專案基於 [MIT License](LICENSE) 開源，僅用於技術學習與單機/離線研究。
