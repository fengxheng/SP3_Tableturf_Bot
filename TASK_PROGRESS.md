# Tableturf Bot — 任务规划与协同开发进度（Task Plan & Progress）

> 本文档用于记录项目的总体架构分工、当前开发进度、接口契约与验收标准，便于多 Agent 或开发者并行协同开发。
> 详细设计规范见 `Doc/` 目录：
> - [V2_01_系统总体架构与跨平台解耦规范.md](Doc/V2_01_系统总体架构与跨平台解耦规范.md)
> - [V2_02_视觉识别标定与嵌入式迁移兼容方案.md](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md)
> - [V2_03_平台无关C99决策引擎与PC调参方案.md](Doc/V2_03_平台无关C99决策引擎与PC调参方案.md)
> - [V2_04_跨平台闭环控制与STM32嵌入式实现规范.md](Doc/V2_04_跨平台闭环控制与STM32嵌入式实现规范.md)

---

## 1. 仓库目录规划与模块归属

```text
sp3/
├── Doc/                              # V2 设计规范文档（只读基线，变更需同步更新）
├── TASK_PROGRESS.md                  # 本文档：任务规划、进度追踪与协同约定
├── pyproject.toml                    # PC 端 Python 依赖与测试配置
├── core/                             # [Milestone 2] 纯 C99 平台无关核心（零 malloc，PC/STM32 共用）
│   ├── tableturf_types.h             # 1016B 协议结构体、枚举与常量定义
│   ├── tableturf_ai.h / .c           # 合法落子生成、6维启发式评估、2-Ply Beam Search
│   └── tableturf_fsm.h / .c          # 两段式视觉闭环状态机与 2x2 光标导航
├── platform/
│   ├── pc/                           # [Milestone 1 & 3] PC 端视觉识别、标定、桥接与调参
│   │   ├── protocol.py               # 1016B 二进制协议封包/解包与 CRC16-CCITT
│   │   ├── vision_extractor.py       # 视觉识别主入口（采集/处理/Debug叠加/UART或UDP发送）
│   │   ├── calibrate.py              # 交互式标定与调试覆盖层工具（导出 map_config_*.json）
│   │   ├── configs/                  # 地图标定配置与模板文件
│   │   ├── vision/                   # 轻量化视觉子模块（兼容 Phase 3 嵌入式迁移）
│   │   │   ├── config.py             # map_config JSON 数据结构与加载/保存
│   │   │   ├── color_utils.py        # 5x5 切片采样与 6 态 Lab 最近邻色差分类
│   │   │   ├── phase_detector.py     # 多点特征锚点 + 3 帧防抖游戏阶段识别
│   │   │   ├── turn_ocr.py           # 32x32 二值模板（uint32[32]）汉明距离回合数识别
│   │   │   ├── hand_detector.py      # 2x2 手牌单态锁存、SP 点数、6 槽光标与 Special 激活态
│   │   │   ├── board_detector.py     # 27x27 棋盘采样、静态墙壁掩码、persistent_special 生命周期
│   │   │   ├── preview_tracker.py    # 干净底盘帧差 + matchTemplate + IoU 预览锚点定位
│   │   │   ├── debug_overlay.py      # 1080p 调试覆盖层绘制
│   │   │   └── transport.py          # UDP / UART(Serial) / 离线录制发送后端
│   │   ├── CMakeLists.txt            # [Milestone 3] 编译 libtableturf_core.so/.dll
│   │   ├── py_bridge.py              # [Milestone 3] ctypes 调用 C99 引擎
│   │   └── tuner_sim.py              # [Milestone 3] 离线自博弈与权重调参脚本
│   └── stm32f407/                    # [Milestone 4] STM32F407ZGT6 嵌入式适配层
│       ├── hal_hid_gamepad.c
│       ├── hal_state_uart.c
│       ├── hal_state_udp.c
│       └── main_app.c
└── tests/                            # 自动化单元测试（PC 视觉 + 协议 + 后续 C99 核单测）
```

---

## 2. 跨 Agent 协同开发约定

1. **协议锁定（Single Source of Truth）**：
   - `TableturfStatePacket_t` 严格锁定为 **1016 Bytes 小端序**，结构格式 `<2BH4B5b4B268B729BH`。
   - 帧头 `0xAA 0x55`，尾部 2 字节为前 `1014` 字节的 **CRC16-CCITT**（`poly=0x1021, init=0xFFFF`）。
   - 预览框无效哨兵值严格使用 **`PREVIEW_NONE = -128`（`INT8_MIN`）**，严禁使用 `-1`。
   - 手牌/按钮光标未知使用 **`CURSOR_UNKNOWN = -1`**，槽位映射严格遵循 `2×2 + 2` 布局（`0=左上, 1=右上, 2=左下, 3=右下, 4=Pass, 5=Special`）。
2. **并行开发目录边界**：
   - **视觉 Agent**：维护 `platform/pc/protocol.py`、`platform/pc/vision/*`、`platform/pc/vision_extractor.py`、`platform/pc/calibrate.py`、`tests/test_pc_vision.py`。
   - **C99 核心 Agent**：维护 `core/*` 及 `platform/pc/CMakeLists.txt`（可与视觉模块完全并行）。
   - **嵌入式 Agent**：维护 `platform/stm32f407/*`（依赖 `core/tableturf_types.h`）。
3. **Git 与进度更新规范**：
   - 每个独立里程碑或子模块完成并通过单元测试后，执行一次清晰的 `git commit`（Conventional Commits 风格）。
   - 任何 Agent 完成任务或交接时，务必更新本文档第 3 节的任务状态与第 5 节的进度日志。

---

## 3. 总任务规划与当前进度

图例：`[x]` 已完成 | `[/]` 进行中 | `[ ]` 待开始 | `[!]` 阻塞

### Milestone 0：仓库初始化与协同基础设施
- [x] 初始化 Git 仓库（`main` 分支）、配置 `.gitignore` 并提交 `Doc/` 初始基线
- [x] 创建 `TASK_PROGRESS.md` 任务规划与协同进度文档
- [x] 配置 PC 端 Python 虚拟环境（`uv` + `opencv-python` + `numpy` + `pyserial` + `pytest`）

### Milestone 1：PC 端视觉识别子系统（代码与单测已完成，待实机 1080p 画面标定微调）
- [x] **1.1 统一二进制协议层 (`platform/pc/protocol.py`)**
  - 实现 `GamePhase`, `BoardCell`, `CardCell`, `DeckSummary`, `HandCardInfo`, `TableturfStatePacket`
  - 实现 CRC16-CCITT（查表法，`123456789 -> 0x29B1`）及 1016B `pack()` / `unpack()` 强校验
- [x] **1.2 标定配置模型 (`platform/pc/vision/config.py`)**
  - 定义 `MapConfig` 数据结构与 `map_config_<name>.json` 读写
  - 生成默认 1080p 模板配置 `platform/pc/configs/map_config_default.json`
- [x] **1.3 基础颜色采样与分类 (`platform/pc/vision/color_utils.py`)**
  - 向量化 $5\times 5$ 均值采样与 CIE Lab / HSV 转换
  - 6 态棋盘格与 3 态手牌格最近邻加权色差分类
- [x] **1.4 全局阶段与回合数识别 (`phase_detector.py`, `turn_ocr.py`)**
  - 多点特征锚点 + 连续 3 帧防抖输出 `GamePhase`
  - `32×32` 二值 ROI + 12 张 `uint32[32]` 位图模板汉明距离（XOR + popcount）匹配 `turn_left (1~12)`，含空白/全白防误报保护
- [x] **1.5 手牌区、光标与 SP 识别 (`hand_detector.py`)**
  - `2×2` 手牌 `8×8` 点阵采样 + 底部 SP 消耗点数（`0~6`）统计
  - 进入 `PHASE_TURN_HAND` 稳定 2 帧后单态锁存（Latch）4 张手牌
  - `Slot 0~3` + `Pass(4)` + `Special(5)` 边框高亮检测输出 `cursor_slot`
  - 左下角我方可用 SP 槽计数（`0~30`）与 `special_active (0/1)` 判定
- [x] **1.6 棋盘采样与 `persistent_special` 生命周期 (`board_detector.py`)**
  - 静态 `wall_mask[27][27]` 跳过墙格分类
  - 实现 `persistent_special` 完整生命周期：开局/换牌/结算/`turn_left==12` 清零；对撞变墙连续 3 帧清除；脉冲发光期保持锁存
  - `PHASE_TURN_HAND` 锁存干净底盘 `clean_board` 颜色快照
- [x] **1.7 模板匹配 + IoU 预览框定位 (`preview_tracker.py`)**
  - `clean_board` 帧差 + 已知特殊格高阈值抑噪生成 `diff_map[27][27]`
  - `cv2.matchTemplate(TM_CCORR)` 向量化卷积 + 精确 IoU 评分（阈值 `>= 0.75`）+ 越界过滤（支持 `[-7, 26]` 负锚点）
  - 无变化/未匹配严格返回 `(-128, -128)` (`PREVIEW_NONE`)
- [x] **1.8 Debug 覆盖层、通信后端与主入口 (`debug_overlay.py`, `transport.py`, `vision_extractor.py`)**
  - 1080p 调试叠加层（棋盘网格点、墙掩码、手牌点阵、光标采样点、IoU 准星、实时状态栏）
  - 支持 UDP、高速串口（`pyserial`）及离线二进制录制后端
  - CLI 主程序支持采集卡/视频文件/单图输入
- [x] **1.9 交互式标定工具 (`platform/pc/calibrate.py`)**
  - 支持实时画面或 1080p 截图交互式标定棋盘网格、6 态色卡一键采样、墙壁掩码编辑与回合模板采集
- [x] **1.10 自动化单元测试 (`tests/test_pc_vision.py`)**
  - 12 项单测与端到端集成测试全部通过（`uv run pytest -v`）
- [x] **1.11 实机 1080p 画面标定验收（Checklist Step 2）**
  - 完成 Main Street 全套 1080p 标定与完整对局（39 帧实机样本）回放验证：全部 `1~12` 回合（含 3~1 红字）、全部 5 种阶段（`IDLE_OR_LOADING`、`MULLIGAN`、`TURN_HAND` 含 Special/Pass、`TURN_BOARD` 斜纹预览 IoU `0.80~1.00`、`RESULT_SKIP`）、6 槽小鱿鱼光标（零闪烁）与 Mulligan 4 张手牌实时识别均已通过。
  - 待后续细化项：Special Attack 发动上盘时全局棋盘压暗的预览帧差补偿（`000810` 场景）；若需连续自动挂机 10 局，可在 `RESULT_SKIP` 中扩展支持「要继续对战吗？」(`001612`) 与「请选择牌组」(`001623`) 自动确认。

### Milestone 2：平台无关 C99 核心层 (`core/`)
- [ ] `core/tableturf_types.h`（与 `protocol.py` 比特级对齐）
- [ ] `core/tableturf_ai.h / .c`（紧凑坐标表、包围盒裁剪、原地评估、2-Ply Beam Search、可注入权重）
- [ ] `core/tableturf_fsm.h / .c`（`Tableturf_HAL_t` 回调解耦、2x2 光标导航、两段式视觉闭环）
- [ ] C99 核心单元测试

### Milestone 3：PC 端调参桥接与仿真 (`platform/pc/`)
- [ ] `CMakeLists.txt` 构建 `libtableturf_core.dll/.so`
- [ ] `py_bridge.py` (`ctypes` 封装 + 权重注入)
- [ ] `tuner_sim.py`（离线回放/自博弈调参 + 导出 `default_weights.h`）

### Milestone 4：STM32F407 嵌入式适配与双端实机联调 (`platform/stm32f407/`)
- [ ] `hal_hid_gamepad.c`（HORI Pokken USB HID + 8ms 主循环报点）
- [ ] `hal_state_uart.c`（`921600 bps` DMA + IDLE + Main SRAM 双缓冲）
- [ ] `hal_state_udp.c`（可选 LwIP Raw UDP）
- [ ] `main_app.c` 与双端实机验收（Checklist Step 4~5）

---

## 4. 开发环境与运行方式（待环境就绪后补充细节）

- Python 环境管理：`uv`（虚拟环境位于 `.venv/`）
- 测试运行：`uv run pytest`
- 标定工具：`uv run python platform/pc/calibrate.py --source <image_or_cam_id> --config platform/pc/configs/map_config_default.json`
- 视觉提取：`uv run python platform/pc/vision_extractor.py --source <cam_id_or_video> --config platform/pc/configs/map_config_default.json --debug`

---

## 5. 进度日志（Progress Log）

| 日期 | 负责模块 | 变更摘要 | 提交哈希 |
| :--- | :--- | :--- | :--- |
| 2026-11-19 | Repo Setup | 初始化 Git 仓库，提交 `Doc/V2_01~04` 设计文档与 `.gitignore` | `3ae9acd` |
| 2026-11-19 | Planning | 创建 `TASK_PROGRESS.md`，明确架构分工、协议契约与 Milestone 1 细化拆解 | `5e7454e` |
| 2026-11-19 | PC Vision (M1) | 完成 1016B 协议、视觉识别全套子模块、标定工具、默认配置与 12 项单元测试（全部通过） | `b9c7b1c` |
| 2026-11-19 | PC Vision (实机标定) | 实机接入 `Display capture-UVC02`（MSMF 1080p 60FPS），完成 Main Street 全套坐标/色卡/防斜纹预览跟踪/TURN_BOARD 锚点与 9~12 回合模板标定及 7 帧全自动回放验证 | `61d860d` |
| 2026-11-20 | PC Vision (全对局验收) | 新增 6 槽小鱿鱼光标防闪烁、TurnOCR V 通道二值化支持 3~1 红字并补齐全部 1~12 回合模板、新增 Special/Pass `TURN_HAND` 判定与 `RESULT_SKIP` 锚点，35 帧全对局回放验收通过 | 待提交 |
