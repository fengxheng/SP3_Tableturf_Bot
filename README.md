# SP3 Tableturf Bot

**简体中文** | [繁體中文](README.zh-TW.md) | [English](README.en.md) | [日本語](README.ja.md)

《斯普拉遁 3》（Splatoon 3）占地斗士视觉辅助与全自动对战工具。

本项目提供两种直接上手的使用形态：

- **纯辅助 / 观战模式**（仅需 PC + 1080p HDMI 采集卡）：实时采集 Switch 游戏画面并识别棋盘、手牌、SP 与回合数，在窗口中叠加当前状态与纯 C99 AI 引擎的 Top-4 推荐落子及分项评分。
- **全自动挂机闭环模式**（PC + HDMI 采集卡 + STM32F103 模拟手柄 + USB-TTL 串口）：在纯辅助的基础上结合 C99 闭环状态机与局外菜单自动化，自动完成道场选 NPC、切换 Lv.1–3 难度、按地图或按 NPC 翻页切换卡组、开局换牌（Mulligan）、常规落子与 Special 大招、结算跳过与续战、胜率统计持久化以及对局复盘录包。

---

## 核心特性

- **平台无关纯 C99 核心引擎（[`core/`](core)）**
  - 全程零动态内存分配（零 `malloc`），内置 Splatoon 3 v12.0.0 全量 266 张卡牌与 30 名官方 NPC 只读 ROM 目录（[`core/card_catalog_rom.h`](core/card_catalog_rom.h)）。
  - 集成同时出牌对抗矩阵、T3–T1 终局 DFS 求解器、FLASH 量化 `64→96→48→3` L3-NNUE 评估（`11,484 B` ROM / `0 B` BSS）以及行位图加速的可重入 Rollout 搜索（PC 端默认每回合 `--rollout-budget 1600`，支持多线程并发）。
  - 参考实机战绩：V4.0 在 992 局无偏 Lv.3 实机对局中取得 `916W / 66L / 10D`（约 `92.3%` 胜率）。
- **轻量化 1080p 视觉识别（[`platform/pc/vision/`](platform/pc/vision)）**
  - 基于 OpenCV / NumPy 固定网格采样、CIE Lab 色差与二值/灰度字模匹配，无需深度学习模型或外部 OCR 服务。
  - 具备抗特殊格燃烧火焰串扰、压暗不可落子手牌亮度归一化以及同色 SP 纹理差分与 IoU 预览定位等机制。
  - [`platform/pc/configs/`](platform/pc/configs) 内置 10 份标定配置（[`map_config_default.json`](platform/pc/configs/map_config_default.json) 与 9 张官方场地配置），支持换图自动热切换及未知新图在线免标定提取并缓存。
- **局外全菜单自动化**
  - 覆盖全部 30 名官方 v12.0.0 NPC（17 份实机名称模板 + 54 字符 `32×32` 抗锯齿灰度字模多帧投票识别）、Lv.1–3 难度切换与未解锁等级策略（`climb` / `clamp` / `skip`）。
  - 支持按总局数或胜场数（`battles` / `wins`）自动停机，并自动处理经验/升级/新场地弹窗及未结识 NPC 提示弹窗。
- **Web 监视与热控台（[`platform/browser/`](platform/browser)，推荐日常使用）**
  - 基于 Python 标准库 `ThreadingHTTPServer` 实现（MJPEG 实时视频流 + SSE 状态推送），零额外第三方依赖。
  - 支持在浏览器中直接选择采集卡与串口、启停挂机、热更新 NPC 列表/等级/局数目标/卡组映射与录包开关。
- **低成本 STM32F103 USB HID 模拟手柄（[`platform/stm32f103_hid/`](platform/stm32f103_hid)）**
  - 模拟 HORI Pokken 有线手柄（`VID: 0x0F0D`，`PID: 0x0092`，`125 Hz` 轮询），已适配 `STM32F103C6T6`（`32 KB Flash / 10 KB SRAM`）。
- **完整离线工具链**
  - 提供分图/分 NPC 卡组覆盖、持久化胜率统计、自博弈权重调参（[`tuner_sim.py`](platform/pc/tuner_sim.py)）、L3-NNUE 量化训练（[`nnue_trainer.py`](platform/pc/nnue_trainer.py)）、实机 Lv.3 NPC 校准（[`npc_calibrator.py`](platform/pc/npc_calibrator.py)）及全图卡组进化优化（[`deck_optimizer.py`](platform/pc/deck_optimizer.py)）。

---

## 系统架构与数据流

```mermaid
flowchart LR
    SW["Switch (1080p HDMI 输出)"] --> CAP["USB HDMI 采集卡"]
    CAP --> VIS["PC 视觉与菜单识别 (OpenCV / NumPy)"]
    VIS --> CORE["纯 C99 核心库 (AI 引擎 + 闭环 FSM)"]
    CORE -->|"USB-TTL 串口 (115200 bps)"| STM["STM32F103 (HORI Pokken USB HID)"]
    STM -->|"USB 底座口"| SW
    VIS <-->|"MJPEG + SSE / REST"| WEB["Web 控制台 (http://127.0.0.1:8765)"]
    CORE <--> WEB
```

---

## 环境与硬件准备

### 1. 软件环境

- **操作系统**：主要在 **Windows** 下验证（视频采集优先使用 `CAP_MSMF`，并提供一键启动脚本 [`start_web.bat`](platform/browser/start_web.bat)）；[`core/`](core) C99 引擎本身跨平台支持 Windows / Linux / macOS。
- **Python 包管理**：Python `>= 3.11` 与 [`uv`](https://docs.astral.sh/uv/)（核心依赖见 [`pyproject.toml`](pyproject.toml)：`numpy>=1.26.0`、`opencv-python>=4.9.0`、`pyserial>=3.5`，开发测试依赖 `pytest>=8.0.0`）。
- **C99 构建工具**：支持 C99 的编译器（Windows 推荐 MinGW64 GCC，亦支持 MSVC）+ CMake `>= 3.16` + Ninja。
- **STM32 固件编译（仅自行编译固件时需要）**：`arm-none-eabi-gcc` 工具链 + CMake `>= 3.22` + Ninja。

### 2. 硬件清单

| 组件 | 适用模式 | 说明与接线规范 |
| :--- | :--- | :--- |
| 1080p USB HDMI 采集卡 | 纯辅助 / 全自动 | 需稳定输出 `1920×1080` 画面 |
| `STM32F103C6T6` 开发板（或兼容 F103 板卡） | 仅全自动 | 固件默认链接为 `32 KB Flash / 10 KB SRAM` |
| USB 转 TTL 串口模块 | 仅全自动 | 接 `USART1`：`PA9 (TX)` ↔ 模块 `RX`、`PA10 (RX)` ↔ 模块 `TX`、`GND` ↔ `GND`，波特率 `115200 8N1` |
| USB 数据线 | 仅全自动 | 连接 STM32 USB 口与 Switch 底座 USB 口 |

### 3. Switch 与游戏前置设置

1. **游戏语言**：将《斯普拉遁 3》设置为 **简体中文**（NPC 模板、字模与菜单识别均基于简体中文 1080p 界面）。
2. **电视输出分辨率**：Switch 系统设置 → 电视输出分辨率固定为 **`1920×1080`**，RGB 范围建议设为 **完整范围（Full Range）**。
3. **色觉辅助（颜色锁定）**：建议在《斯普拉遁 3》游戏设置中开启 **色觉辅助（颜色锁定）**，避免棋盘颜色动态变化导致误识别（参见 [`Doc/V2_02`](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md)）。
4. **有线手柄通讯（仅全自动模式必开）**：Switch 系统设置 → 手柄与感应器 → 开启 **`Pro 手柄有线通讯`**。

---

## 快速开始

### 步骤 1：获取代码并安装 Python 依赖

```powershell
git clone https://github.com/fengxheng/SP3_Tableturf_Bot.git
cd SP3_Tableturf_Bot
uv sync
```

### 步骤 2：编译 C99 核心库并运行测试

```powershell
cmake -S platform/pc -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
uv run pytest -v
```

> [!NOTE]
> [`py_bridge.py`](platform/pc/py_bridge.py) 会自动在 `build/`、`build/Release/`、`build/Debug/` 与 `platform/pc/build/` 中查找 `libtableturf_core.dll`（MSVC 编译为 `tableturf_core.dll`，Linux 为 `.so`，macOS 为 `.dylib`）；如需使用自定义路径，可设置环境变量 `TT_CORE_LIB`。

### 步骤 3：（可选，仅全自动）编译、烧录并测试 STM32F103 手柄固件

```powershell
cd platform/stm32f103_hid
cmake --preset Release
cmake --build --preset Release
```

构建产物位于 `platform/stm32f103_hid/build/Release/`（包含 `.elf`、`.hex` 与 `.bin`），通过串口 ISP 或 ST-Link 烧录至 STM32F103。

完成串口接线并将 STM32 USB 口接入 Switch 底座后，回到仓库根目录测试通讯与配对：

```powershell
# 查看可用串口
uv run python platform/pc/hid_serial.py --list-ports

# 查询 STM32 USB 状态与按键队列（将 COM6 替换为实际串口）
uv run python platform/pc/hid_serial.py --port COM6 --status

# 发送 L+R 并自动按 A 确认配对（仅发送 L+R 可追加 --no-confirm-a）
uv run python platform/pc/hid_serial.py --port COM6 --pair

# 可选：100 步连发稳定性压测
uv run python platform/pc/hid_serial.py --port COM6 --stress-test 100
```

> [!TIP]
> 请注意区分两种串口参数：`--hid-port` / `--hid-baud`（默认 `115200`）用于驱动 STM32 模拟手柄；`--serial` / `--baud`（默认 `921600`）仅用于向外设转发 `1016 B` 视觉状态包。

### 步骤 4：启动使用

提供 **Web 控制台** 与 **命令行视频窗口** 两种入口，推荐日常使用 Web 控制台。

#### 方式 A：Web 控制台（推荐）

Windows 可直接双击 [`platform/browser/start_web.bat`](platform/browser/start_web.bat)，或在仓库根目录运行：

```powershell
# 默认监听 http://127.0.0.1:8765 并自动打开浏览器
uv run python platform/browser/server.py

# 可选：预设采集卡、HID 串口并在启动后立即开始采集与挂机
uv run python platform/browser/server.py --port 8765 --auto-start --source UVC02 --hid-port COM6 --auto
```

常用可选参数：
- `--host`（默认 `127.0.0.1`）、`--port`（默认 `8765`）
- `--no-open`：启动后不自动打开浏览器
- `--save-wins` / `--save-all`：启用胜局轻量归档 / 败平局全量+胜局轻量归档
- `--settings <path>`：指定网页配置文件路径（默认持久化至 `platform/browser/user_settings.json`，已被 `.gitignore` 忽略）

#### 方式 B：命令行桌面窗口（[`vision_extractor.py`](platform/pc/vision_extractor.py)）

先确认采集卡名称（省略 `--source` 时启动后会在终端交互列出设备供选择）：

```powershell
uv run python platform/pc/vision_extractor.py --list-devices
```

**1. 纯辅助 / 观战模式**

```powershell
# 默认打开纯净原画视频窗口（窗口内按 d 可随时热切换调试叠加层）
uv run python platform/pc/vision_extractor.py --source UVC02

# 启动即开启调试叠加层 + 实时 C99 Top-4 推荐落子
uv run python platform/pc/vision_extractor.py --debug --ai --source UVC02
```

常用 AI 附加参数：
- `--rollout-budget <N>`：每回合 Rollout 预算（默认 `1600`，`0` 为关闭，上限 `4000`）
- `--rollout-threads <N>`：Rollout 并发线程数（默认 `0` 自动）
- `--weights <json>`：指定自定义权重 JSON（窗口内按 `r` 热重载）
- `--enemy-mode auto|passerby`：对手建模模式（默认 `auto` 自动根据菜单/参数解析，未知路人或盲测可设为 `passerby`）

**2. 全自动挂机模式**

> [!NOTE]
> 默认以 `PAUSED` 状态启动以便核对画面，按 `SPACE` 开始挂机；确认稳定后可追加 `--auto` 直接启动，或追加 `--headless`（`--no-window`）无窗口后台运行。建议显式指定 `--deck 1..32` 或提前配置 `map_decks.json`。

```powershell
# 1) 当前对局结束后自动续战，打满 10 局后取消续战并暂停，同时归档全部对局
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --max-battles 10 --save-all

# 2) 指定 NPC（1..30 官方序号或名称），依次刷 Lv.1 -> Lv.2 -> Lv.3（每级 3 胜）
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc 独当一面水母 --levels 1,2,3 --battles-per-stage 3 --count-mode wins

# 3) 自动顺序切换 NPC（自动跳过未结识 NPC，未解锁等级使用 climb 爬级，可追加 --loop-npcs 循环）
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc 1 --levels 1,2,3 --battles-per-stage 3 --count-mode wins --locked-level climb

# 4) 按指定 NPC 列表或范围轮换（如 1,3,7 或 1-10；也可用 --locked-level skip 跳过未解锁高难度）
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc-list 1,3,7 --levels 1 --battles-per-stage 2
```

---

## 视频窗口快捷键速查

以下快捷键在 [`vision_extractor.py`](platform/pc/vision_extractor.py) 打开视频窗口时生效：

| 按键 | 功能说明 | 备注 |
| :--- | :--- | :--- |
| `SPACE` | 启停自动挂机（`AUTO:ON / PAUSED`） | 暂停时自动复位状态机并清空 STM32 队列 |
| `d` | 切换调试叠加层（纯净画面 / 叠加信息） | — |
| `l` | 发送 `L+R` 并自动按 `A` 确认配对 | 需传入 `--hid-port` |
| `c` | 急停清队列并重置 FSM 与菜单状态 | 需传入 `--hid-port` |
| `a` / `Enter`、`b`、`x`、`y` | 手动单次按下对应手柄按键 | 需传入 `--hid-port` |
| `↑` / `↓` / `←` / `→` | 手动单次按下对应十字方向键 | 需传入 `--hid-port`（适配 Windows `waitKeyEx` 键值） |
| `p` | 保存当前 1080p 叠加图与原始图 | 输出至 `debug_output/snap_<时间戳>_*.png` |
| `s` | 永久保存当前缓存的对局数据 | 输出至 `debug_output/matches/` |
| `t` | 在终端打印当前会话胜率统计表 | 需未禁用统计 |
| `m` | 手动切换至下一张地图配置 | 当存在 2 份及以上地图配置时可用 |
| `r` | 热重载 `--weights` 权重并重算 AI 推荐 | 需开启 `--ai` |
| `q` / `ESC` | 退出程序 | 退出时自动清空 STM32 按键队列 |

---

## 卡组配置（分图 / 分 NPC 自动切组）

将示例文件 [`platform/pc/configs/map_decks.example.json`](platform/pc/configs/map_decks.example.json) 复制为 `platform/pc/configs/map_decks.json`（该路径已被 `.gitignore` 忽略），程序启动时会自动加载；也可通过 `--deck-config <path>` 指定，或传 `--deck-config none` 禁用。

槽位解析优先级为：**`npc_decks`（`slot > 0`） > `map_decks` > `default_deck`**（合法槽位为 `1..32`，`0` 表示保持游戏内当前高亮卡组）。

配置示例：

```json
{
  "default_deck": 1,
  "deck_names": {
    "1": "通用最优",
    "2": "小巧竞技场专精",
    "3": "双子岛专精"
  },
  "map_decks": {
    "SmallSquare": 2,
    "WDiamond": 3
  },
  "npc_decks": {
    "椰子蟹先生": 1
  },
  "deck_cards": {
    "1": [3, 6, 16, 35, 56, 57, 61, 64, 120, 128, 135, 182, 187, 214, 258]
  }
}
```

- `map_decks` 支持地图英文代号、英文名或中文名；`npc_decks` 支持 30 名官方 NPC 的规范中文名、英文名、别名或 `1..30` 序号。
- `deck_cards` 为可选字段（槽位 → 15 张不重复的 `1..266` 官方卡牌编号）。配置后，即使在每局第 1 回合尚未抽完牌库时，AI 也能立即获知己方真实完整卡组用于 Rollout 模拟。
- 也支持在命令行临时覆盖：
  ```powershell
  uv run python platform/pc/vision_extractor.py --source UVC02 --map-decks SmallSquare=2,WDiamond=3 --npc-decks 椰子蟹先生=10
  ```
- 15 张官方地图专精卡组与全图通用卡组配卡方案详见 [`Doc/V2_06`](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) 与 [`optimal_decks.json`](platform/pc/configs/optimal_decks.json)。

---

## 标定、录包与胜率统计

### 交互式标定

项目已内置 10 份 1080p 地图配置文件，日常换图会自动匹配或在线提取新图（如需锁定单图可加 `--no-auto-map`）。仅在采集卡存在明显偏色、或需要微调棋盘网格点位/墙掩码/回合模板时，运行交互标定工具：

```powershell
uv run python platform/pc/calibrate.py --config platform/pc/configs/map_config_default.json
```

### 对局录包与复盘

[`vision_extractor.py`](platform/pc/vision_extractor.py) 默认开启单局数据缓存（可用 `--no-auto-record` 关闭，不录制占空间的原始视频，仅缓存 `packets.bin`、`events.log`、`meta.json` 及关键帧截图；未保存的缓存会在下一局开局时自动清理）：

- 窗口内按 `s`：手动永久保存当前局至 `debug_output/matches/`。
- `--save-losses`：结算识别到败局或平局时自动全量保存（含 `keyframes/` PNG）。
- `--save-wins`：胜局自动轻量归档（仅保留 `packets.bin`、`events.log`、`meta.json`，跳过 PNG 节省磁盘）。
- `--save-all`：同时开启 `--save-losses` 与 `--save-wins`。

### 胜率统计与胜负分析

对局历史默认持久化于 `debug_output/stats/match_history.jsonl`（可用 `--no-stats` 关闭），可随时离线汇总统计或生成对照报告：

```powershell
# 查看历史胜率汇总（支持 --by all/npc/map/deck/level/session 及 --export-md / --export-csv）
uv run python platform/pc/winrate_stats.py --by all --latest-session

# 分析已录制的对战包胜负与卡死指标
uv run python platform/pc/winloss_report.py --matches-dir debug_output/matches --since 20261201_2220
```

---

## 目录结构

```text
SP3_Tableturf_Bot/
├── core/                         # 纯 C99 平台无关核心（AI 引擎、L3-NNUE、位棋盘 Rollout、闭环 FSM、ROM 卡池）
├── platform/
│   ├── browser/                  # Web 监视与热控台（ThreadingHTTPServer + MJPEG + SSE + 离线前端）
│   ├── pc/                       # PC 端视觉提取、标定、C99 ctypes 桥接、串口手柄驱动与离线调参/优化脚本
│   │   ├── configs/              # 地图标定配置、NPC 模板/字模、回合模板、官方数据库与权重/卡组 JSON
│   │   └── vision/               # 轻量化视觉、菜单识别、记牌器、会话调度、胜率统计与录包模块
│   └── stm32f103_hid/            # STM32F103C6T6 HORI Pokken USB HID 模拟手柄固件工程
├── tests/                        # C99 核心单测与 PC 视觉/菜单/桥接/Web/卡组优化 pytest 用例
├── Doc/                          # V2_01 ~ V2_08 系统架构、视觉、AI 演进与实机诊断文档
├── TASK_PROGRESS.md              # 里程碑任务规划与详细变更日志
└── pyproject.toml                # Python 依赖与 pytest 配置（uv 管理）
```

---

## 进阶离线工具（开发者向）

<details>
<summary>展开查看：离线自博弈调参、NPC 校准、卡组寻优与 NNUE 训练脚本</summary>

1. **AI 基准评测与权重进化调参（[`tuner_sim.py`](platform/pc/tuner_sim.py)）**
   ```powershell
   uv run python platform/pc/tuner_sim.py --mode bench --games 20
   uv run python platform/pc/tuner_sim.py --mode tune --generations 10 --games 12 --save-json platform/pc/configs/tuned_weights.json --export-header core/default_weights.h
   ```

2. **实机 Lv.3 NPC 行为校准（[`npc_calibrator.py`](platform/pc/npc_calibrator.py)）**
   ```powershell
   uv run python platform/pc/npc_calibrator.py --since 20261208 --workers 16 --out platform/pc/configs/calibrated_npc_weights.json
   ```

3. **卡组进化优化（[`deck_optimizer.py`](platform/pc/deck_optimizer.py)）**
   ```powershell
   uv run python platform/pc/deck_optimizer.py --mode optimize-weak5 --calibrated-npc-json platform/pc/configs/calibrated_npc_weights.json --workers 16
   ```

4. **L3-NNUE 量化感知训练与 ROM 卡池漂移校验**
   - [`nnue_trainer.py`](platform/pc/nnue_trainer.py)：纯 NumPy 并行自博弈生成与 STE 量化感知训练器，导出 [`core/nnue_weights.h`](core/nnue_weights.h)。
   - [`export_rom_catalog.py`](platform/pc/export_rom_catalog.py)：从官方数据库导出只读 [`core/card_catalog_rom.h`](core/card_catalog_rom.h)，支持 `--check` 一致性校验。

</details>

---

## 常见问题排查

1. **提示找不到 `libtableturf_core` 动态库**
   - 确认已执行 `cmake -S platform/pc -B build -G Ninja` 与 `cmake --build build`，且 `build/` 下存在 `libtableturf_core.dll`（或对应平台的 `.so`/`.dylib`），或通过环境变量 `TT_CORE_LIB` 指定动态库绝对路径。
2. **Switch 接入 STM32 后没有按键反应**
   - 检查 Switch 系统设置是否已开启 **`Pro 手柄有线通讯`**。
   - 检查 USB-TTL 接线是否交叉正确（`PA9 TX` ↔ `RX`、`PA10 RX` ↔ `TX`、共地 `GND`）。
   - 执行 `hid_serial.py --port COM6 --status` 检查通信状态，并通过 `--pair`（或视频窗口按 `l`）在 Switch「更改握法/顺序」界面发送 `L+R` 配对。
3. **串口号与波特率配置混淆**
   - `--hid-port`（默认波特率 `--hid-baud 115200`）才是控制 STM32 模拟手柄的接口；`--serial`（默认 `--baud 921600`）仅用于传输 `1016 B` 状态数据包。
4. **棋盘颜色、手牌或 NPC 识别异常**
   - 确认游戏语言为 **简体中文**、采集卡输出分辨率为 **`1920×1080`**、建议开启游戏内 **色觉辅助（颜色锁定）** 与 Switch **Full Range** RGB 输出。
   - 若采集卡偏色严重，运行 [`calibrate.py`](platform/pc/calibrate.py) 重新采样色卡。
5. **采集卡未出现在列表或打不开**
   - 先关闭 OBS、PotPlayer 或其他正在占用采集卡的软件，再通过 `--list-devices` 确认设备索引或名称；Windows 下默认使用 `CAP_MSMF` 后端。

---

## 设计文档与资料导航

| 文档 | 说明 |
| :--- | :--- |
| [`TASK_PROGRESS.md`](TASK_PROGRESS.md) | 任务规划、里程碑进度与详细变更日志 |
| [`Doc/V2_01`](Doc/V2_01_系统总体架构与跨平台解耦规范.md) | 系统总体架构、1016B 协议与跨平台解耦规范 |
| [`Doc/V2_02`](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md) | 1080p 视觉识别、色卡标定与菜单检测方案 |
| [`Doc/V2_03`](Doc/V2_03_平台无关C99决策引擎与PC调参方案.md) | 纯 C99 决策引擎与 PC 端自博弈调参方案 |
| [`Doc/V2_04`](Doc/V2_04_跨平台闭环控制与STM32嵌入式实现规范.md) | 跨平台闭环控制状态机与 STM32 USB HID 实现规范 |
| [`Doc/V2_05`](Doc/V2_05_AI决策引擎高胜率演进方案.md) | L1→L2→L3-NNUE 高胜率决策引擎演进方案 |
| [`Doc/V2_06`](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) | 全 15 张官方地图专精与通用高胜率卡组优化报告 |
| [`Doc/V2_07`](Doc/V2_07_V4全场景高胜率与廉价嵌入式演进规划.md) | V4 全场景高胜率与位棋盘/Rollout 演进规划 |
| [`Doc/V2_08`](Doc/V2_08_V3.3实机胜负对照诊断报告.md) | 实机胜负对照诊断报告与瓶颈分析 |

---

## 许可证

本项目基于 [MIT License](LICENSE) 开源，仅用于技术学习与单机/离线研究。
