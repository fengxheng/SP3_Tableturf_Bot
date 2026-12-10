# Tableturf Bot — 任务规划与协同开发进度（Task Plan & Progress）

> 本文档用于记录项目的总体架构分工、当前开发进度、接口契约、后续优化项与验收标准，便于多 Agent 或开发者并行协同开发。
> 详细设计规范见 `Doc/` 目录：
> - [V2_01_系统总体架构与跨平台解耦规范.md](Doc/V2_01_系统总体架构与跨平台解耦规范.md)
> - [V2_02_视觉识别标定与嵌入式迁移兼容方案.md](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md)
> - [V2_03_平台无关C99决策引擎与PC调参方案.md](Doc/V2_03_平台无关C99决策引擎与PC调参方案.md)
> - [V2_04_跨平台闭环控制与STM32嵌入式实现规范.md](Doc/V2_04_跨平台闭环控制与STM32嵌入式实现规范.md)
> - [V2_05_AI决策引擎高胜率演进方案.md](Doc/V2_05_AI决策引擎高胜率演进方案.md)
> - [V2_06_占地斗士全图与通用高胜率卡组优化报告.md](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md)
> - [V2_07_V4全场景高胜率与廉价嵌入式演进规划.md](Doc/V2_07_V4全场景高胜率与廉价嵌入式演进规划.md)

---

## 1. 仓库目录规划与模块归属

```text
sp3/
├── Doc/                              # V2 设计规范文档（只读基线，变更需同步更新）
├── TASK_PROGRESS.md                  # 本文档：任务规划、进度追踪与协同约定
├── pyproject.toml                    # PC 端 Python 依赖与测试配置（uv 管理）
├── core/                             # [Milestone 2] 纯 C99 平台无关核心（零 malloc，PC/STM32 共用）
│   ├── tableturf_types.h             # 1016B 协议结构体、枚举、AI 权重结构体、HAL 回调与 CRC16
│   ├── tableturf_ai.h / .c           # 合法落子生成、多维启发式评估、对抗矩阵、2-Ply/T3-T1求解、64维NNUE特征提取
│   ├── tableturf_nnue.h / .c         # [V3.0] STM32F407 Flash 量化 L3-NNUE 推理核（int8/int32，零 malloc/零 BSS）
│   ├── nnue_weights.h                # [V3.0] 自动导出的 64->96->48->3 量化 NNUE 权重头（11,484 B ROM）
│   └── tableturf_fsm.h / .c          # 两段式视觉闭环状态机、2x2+2 导航、同回合拒手黑名单与 SP 双向切换
├── platform/
│   ├── pc/                           # [Milestone 1 & 3] PC 端视觉识别、标定、桥接与调参
│   │   ├── protocol.py               # 1016B 二进制协议封包/解包与 CRC16-CCITT
│   │   ├── vision_extractor.py       # 视觉识别主入口（交互选卡/处理/Debug叠加/`p`截图/UART或UDP发送）
│   │   ├── calibrate.py              # 交互式标定与调试覆盖层工具（`p`截图/色卡/网格/墙掩码/回合模板）
│   │   ├── configs/                  # 地图标定配置与模板文件
│   │   │   ├── map_config_default.json      # 默认 1080p 标定配置（已对齐 Main Street）
│   │   │   ├── map_config_main_street.json  # 正直大道 (Main Street) 精标配置
│   │   │   ├── map_config_thunder_point.json# 闪电角 (Thunder Point) 精标配置
│   │   │   ├── map_config_<stage_name_en>.json # 其余 7 张官方场地自动提取配置（按官方英文名命名，如 square_squared / x_marks_the_garden / box_seats）
│   │   │   ├── npc_templates.json           # 17 名实机采集道场 NPC 名称模板库（索引已对齐 v1200 官方 30-NPC 顺序）
│   │   │   ├── npc_char_glyphs.json         # 30 名官方 NPC 54 字符 v2 抗锯齿灰度字模库（32x32）
│   │   │   ├── turn_templates.json          # 1~12 回合 32x32 二值位图模板（uint32[32]）
│   │   │   ├── tableturf_official_db.json   # Splatoon 3 v12.0.0 全量官方数据库（266卡/15图/30NPC/31卡组）
│   │   │   ├── optimal_decks.json           # V3.1 通用最优卡组与全 15 图专精卡组及 7,200 局盲测结果
│   │   │   └── calibrated_npc_weights.json  # [M6 Phase 4] 基于 992 局无偏 Lv.3 实机对局校准的 3 类 NPC 权重与 softmax 温度
│   │   ├── vision/                   # 轻量化视觉与菜单子模块（兼容 Phase 3 嵌入式迁移）
│   │   │   ├── capture_device.py     # Windows MSMF 采集设备枚举、名称匹配与启动交互选择
│   │   │   ├── config.py             # map_config JSON 数据结构与加载/保存
│   │   │   ├── color_utils.py        # 向量化切片采样与 6 态 Lab 最近邻色差分类
│   │   │   ├── phase_detector.py     # 多点特征锚点 + 3 帧防抖游戏阶段识别
│   │   │   ├── turn_ocr.py           # 32x32 V 通道二值模板（uint32[32]）汉明距离回合数识别（支持 3~1 红字）
│   │   │   ├── hand_detector.py      # 2x2 手牌锁存、敌我 SP 点数、6 槽光标、Special 态与拒手横幅检测
│   │   │   ├── deck_config.py        # 分图 / 可选 npc_decks 槽位覆盖与 deck_cards 15 卡清单解析
│   │   │   ├── deck_tracker.py       # 15 张卡组自学习记牌器与敌方实时 SP 追踪器（填充 deck_info）
│   │   │   ├── board_detector.py     # 27x27 棋盘分类/预览解耦、墙掩码、persistent_special 锁存与自愈
│   │   │   ├── preview_tracker.py    # 干净底盘帧差 + matchTemplate + IoU 预览锚点定位
│   │   │   ├── map_detector.py       # 已知地图快匹配 + 未知新图在线免配提取与自动导出缓存
│   │   │   ├── menu_detector.py      # 7 类对局外道场/结算/弹窗界面识别器、模板匹配与 30-NPC 铭牌字模兜底
│   │   │   ├── result_npc_recognizer.py # 30 NPC 结算/道场倾斜铭牌灰度字模识别器与多帧加权投票 ResultNpcVoter
│   │   │   ├── stage_catalog.py      # 官方 v1200 15 图 / 30 NPC 目录、别名解析与场地-NPC 映射
│   │   │   ├── session_automator.py  # 全视觉闭环多局续战、同 NPC 切级与自动切换 NPC 会话调度器
│   │   │   ├── winrate_stats.py      # 跨局胜率统计持久化、REMATCH 推算 NPC 继承与多源归因
│   │   │   ├── match_recorder.py     # 轻量异步单局数据缓存器（`s` 键手动保存 / `--save-losses` 败平全量 / `--save-wins` 胜局轻量 / `--save-all`）
│   │   │   ├── debug_overlay.py      # 1080p 调试覆盖层绘制（含 6 槽光标、AI Top-4、FSM 与 Session HUD）
│   │   │   └── transport.py          # UDP / UART(Serial) / 离线录制发送后端
│   │   ├── CMakeLists.txt            # [Milestone 2/3] 编译 libtableturf_core.dll/.so 与 C99 核心单测
│   │   ├── hid_serial.py             # [Milestone 4] PC 端串口 HORI Pokken HID 驱动与 FSM 适配器
│   │   ├── py_bridge.py              # [Milestone 3/4] ctypes 调用 C99 AI 引擎、NNUE 评估与 C99 闭环 FSM
│   │   ├── tableturf_db.py           # [Milestone 5.6] 官方 v1200 全量占地斗士数据抓取与 15 图转换器
│   │   ├── deck_optimizer.py         # [Milestone 5.6] V3.1 多核并行通用/分图卡组进化+迁移精调与盲测验证器（含 `--mode optimize-weak5` 校准弱势图复优）
│   │   ├── nnue_trainer.py           # [Milestone 5.4] 纯 NumPy 并行自博弈生成与 STE 量化感知训练器 (L3-NNUE，含纯零和教师去偏与 decoupled AdamW)
│   │   ├── npc_calibrator.py         # [M6 Phase 4] 无偏 Lv.3 实机 3 类 NPC 行为校准与 Sim-to-Real 对齐脚本
│   │   └── tuner_sim.py              # [Milestone 3] 离线多图并行自博弈、跨 DLL 盲测与权重调参脚本（含 `phase4-gate` 与 `budget-sweep`）
│   ├── browser/                      # 网页版监视与策略热控制中心（零新增依赖，MJPEG + SSE）
│   │   ├── server.py                 # Python 标准库 ThreadingHTTPServer（REST/MJPEG/SSE）与启动入口
│   │   ├── web_runtime.py            # 线程安全采集/视觉/AI/FSM/会话工作线程与指令队列
│   │   ├── web_config.py             # 用户配置持久化、参数校验与 SessionConfig 转换
│   │   ├── start_web.bat             # Windows 一键启动网页端批处理入口
│   │   └── static/                   # 离线可用现代深色控制台前端（HTML/CSS/JS）
│   ├── stm32f103_hid/                # [Milestone 4] STM32F103C6T6 HORI Pokken USB HID 模拟手柄固件
│   └── stm32f407/                    # [Milestone 4] STM32F407ZGT6 嵌入式适配层
│       ├── hal_hid_gamepad.c
│       ├── hal_state_uart.c
│       ├── hal_state_udp.c
│       └── main_app.c
└── tests/                            # 自动化单元测试（PC 视觉/菜单 + HID + 桥接调参 + C99 核心单测）
    ├── test_pc_vision.py
    ├── test_menu_and_session.py      # 局外界面识别、多局续战/切级/切 NPC 与实机回归测试
    ├── test_map_decks_and_stats.py   # 15 图分图卡组、30 NPC 识别/投票与跨局胜率统计单测
    ├── test_pc_bridge_and_tuner.py
    ├── test_deck_optimizer.py        # [Milestone 5.6] 官方数据库/15图180°对称/特殊图仿真/最优卡组合法性单测
    ├── test_hid_serial.py
    ├── test_browser_server.py        # 网页端后台热修改、MJPEG/SSE 流与 SessionAutomator 热更新单测
    └── test_core_c99.c               # [Milestone 2] C99 核心单测与跨语言协议校验
```

---

## 2. 跨 Agent 协同开发约定

1. **协议锁定（Single Source of Truth）**：
   - `TableturfStatePacket_t` 严格锁定为 **1016 Bytes 小端序**（`#pragma pack(push, 1)`），Python 格式 `<2BH4B5b4B268B729BH`。
   - 帧头 `0xAA 0x55`，尾部 2 字节为前 `1014` 字节的 **CRC16-CCITT**（`poly=0x1021, init=0xFFFF`）。
   - 预览框无效哨兵值严格使用 **`PREVIEW_NONE = -128`（`INT8_MIN`）**，严禁使用 `-1`。
   - 手牌/按钮光标未知使用 **`CURSOR_UNKNOWN = -1`**，槽位映射严格遵循 `2×2 + 2` 布局（`0=左上, 1=右上, 2=左下, 3=右下, 4=Pass, 5=Special`）。
2. **并行开发目录边界**：
   - **视觉 Agent**：维护 `platform/pc/protocol.py`、`platform/pc/vision/*`、`platform/pc/vision_extractor.py`、`platform/pc/calibrate.py`、`tests/test_pc_vision.py`。
   - **C99 核心 Agent**：维护 `core/*`、`platform/pc/CMakeLists.txt`、`tests/test_core_c99.c`（可与视觉模块完全并行）。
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

### Milestone 1：PC 端视觉识别子系统（主干已完成并实机验收，留 3 项非阻塞后续增强）
- [x] **1.1 统一二进制协议层 (`platform/pc/protocol.py`)**
  - 实现 `GamePhase`, `BoardCell`, `CardCell`, `DeckSummary`, `HandCardInfo`, `TableturfStatePacket`
  - 实现 CRC16-CCITT（查表法，`123456789 -> 0x29B1`）及 1016B `pack()` / `unpack()` 强校验
- [x] **1.2 标定配置模型 (`platform/pc/vision/config.py`)**
  - 定义 `MapConfig` 数据结构与 `map_config_<name>.json` 读写
  - 导出精标配置 `map_config_default.json`、`map_config_main_street.json`、`map_config_thunder_point.json` 与 `turn_templates.json`
- [x] **1.3 基础颜色采样与分类 (`platform/pc/vision/color_utils.py`)**
  - 向量化切片均值采样与 CIE Lab / HSV 转换
  - 6 态棋盘格与 3 态手牌格最近邻加权色差分类（手牌提高 L 权重抗立绘背景干扰）
- [x] **1.4 全局阶段与回合数识别 (`phase_detector.py`, `turn_ocr.py`)**
  - 多点特征锚点 + 连续 3 帧防抖输出全部 5 种 `GamePhase`（`TURN_HAND` 兼容常规/Special激活/Pass选牌三态并过滤过场动画）
  - `32×32` V 通道二值 ROI + 全套 `1~12` 位图模板（`uint32[32]` 汉明距离匹配），兼容最后 3 回合红字及空白/全白防误报
- [x] **1.5 手牌区、光标与 SP 识别 (`hand_detector.py`)**
  - `2×2` 手牌 `8×8` 点阵采样 + 底部 SP 消耗点数（`0~6`）统计 + `TURN_HAND` 稳定 2 帧单态锁存
  - 6 槽互不重叠亮黄绿小鱿鱼光标检测（`Pass/Special` 框严格下移至亮黄绿激活按钮下方，彻底消除光标闪烁）
  - 左下角我方可用 SP 槽计数（`0~30`）与 `special_active (0/1)` 暖色调激活判定（排除紫色解锁未激活态误报）
- [x] **1.6 棋盘采样与 `persistent_special` 生命周期 (`board_detector.py`)**
  - 静态 `wall_mask[27][27]` 跳过墙格分类
  - 解耦 **5×5 紧中心格子分类**（免疫邻格特殊火焰串扰）与 **13×13 抗斜纹预览采样**
  - 实现 `persistent_special` 完整生命周期：3 帧防抖锁存（防单帧火焰误锁）、开局/换牌/结算/`turn_left==12` 清零、对撞变墙 3 帧清除、脉冲发光锁存
  - `raw_phase` 离开 `TURN_HAND` 立即冻结 `clean_board_lab`（防防抖窗口污染干净底盘）
- [x] **1.7 模板匹配 + IoU 预览框定位 (`preview_tracker.py`)**
  - `clean_board` 帧差 + 已知特殊格高阈值抑噪生成 `diff_map[27][27]`
  - `cv2.matchTemplate(TM_CCORR)` 向量化卷积 + 精确 IoU 评分（阈值 `>= 0.75`）+ 越界过滤（支持 `[-7, 26]` 负锚点）
  - 无变化/未匹配严格返回 `(-128, -128)` (`PREVIEW_NONE`)
- [x] **1.8 Debug 覆盖层、通信后端、采集设备选择与主入口 (`debug_overlay.py`, `transport.py`, `capture_device.py`, `vision_extractor.py`)**
  - 1080p 调试叠加层（棋盘网格点、墙掩码、手牌点阵、6 槽小鱿鱼框、IoU 准星、实时状态栏）与 `p` 键一键保存叠加图+原始图
  - 支持 UDP、高速串口（`pyserial`）及离线 1016B 二进制录制后端
  - Windows 下先开 `CAP_MSMF` 再建可缩放 HighGUI 窗口（实测 1080p 60FPS），支持启动交互选择采集设备、`--source <名称子串>` 与 `--list-devices`
- [x] **1.9 交互式标定工具 (`platform/pc/calibrate.py`)**
  - 支持实时画面或 1080p 截图交互式标定棋盘网格、6 态色卡一键采样、墙壁掩码编辑、回合模板采集与 `p` 键截图
- [x] **1.10 自动化单元测试 (`tests/test_pc_vision.py`)**
  - 13 项单测与端到端集成测试全部通过（`uv run pytest -v`）
- [x] **1.11 实机 1080p 画面标定验收（Checklist Step 2）**
  - 完成 Main Street 全套 1080p 标定与完整对局（40 帧实机样本，含 `002316` 火焰边界回归用例）回放验证：全部 `1~12` 回合、全部 5 种阶段、6 槽小鱿鱼光标与常规斜纹预览 IoU（`0.80~1.00`）全部通过。
- [x] **1.12 Milestone 1 后续增强项（非阻塞 Backlog，联调阶段按需补齐）**
  - [x] **Special Attack 发动上盘态预览框跟踪（`000810` / `015721` 场景）**：已通过双干净底盘快照（常规 `clean_board_lab` + 压暗态 `clean_special_board_lab` 自动择优对比）彻底解决 Special 上盘时整盘误亮绿框问题，同时校准碰撞银灰墙壁 Lab 色卡（`[175, 128, 128]`）。
  - [x] **`deck_info` 牌库宏观特征记牌器**：已在 `platform/pc/vision/deck_tracker.py` 实现 `MatchDeckTracker`（单局自学习 15 张卡组 + 回合步进追踪 `enemy_sp` 并支持切牌自动失效），实时填充 `has_1cell_card / has_2cell_card / rem_big_cards / enemy_sp` 并接入 `VisionExtractor`。
  - [x] **多局连续自动挂机菜单 & NPC/等级自动化流程**：新增 `vision/stage_catalog.py`、`vision/menu_detector.py`、`vision/result_npc_recognizer.py`、`vision/session_automator.py` 与 `vision/winrate_stats.py`，基于 `configs/npc_templates.json`（17 名实机模板，索引已对齐 v1200 顺序）与 `configs/npc_char_glyphs.json`（v2 灰度字模）及 `ResultNpcVoter` 多帧投票完整支持全 30 名官方 v1200 NPC（含 REMATCH 归因继承），完整闭环支持结算胜负判别、经验/升级/奖励弹窗跳过、「要继续对战吗？」续战/取消视觉确认、「请选择牌组」（含 `--deck 1..32` 翻页选组）、NPC 对话气泡推进、同 NPC 切等级（`--levels 1,2,3` + 未解锁等级 `climb/clamp/skip` 策略）、指定 NPC（索引、别名或中英文名）与自动切换 NPC（列表/范围/顺序遍历 + `--loop-npcs`），支持按局数或胜场数（`--max-battles` / `--battles-per-stage` / `--count-mode`）自动停机。

### Milestone 2：平台无关 C99 核心层 (`core/`) —— 已完成并验收（Checklist Step 1）
- [x] **2.1 `core/tableturf_types.h`**：1016B 协议结构体（`#pragma pack(push, 1)` + 编译期大小锁死）、枚举、`TT_FAST_BSS` / `TT_API` 宏、`AI_WeightsConfig_t`、`AI_Decision_t`、`Tableturf_HAL_t` 与 `Tableturf_CRC16_CCITT`
- [x] **2.2 `core/tableturf_ai.h / .c`**：纯 C99 零 `malloc` 定点整数决策引擎（紧凑非空格坐标表 + 对称旋转去重、包围盒+领地边界裁剪、单次扫描特殊格表、原地增量落子回滚、1/2 格死穴严格豁免、敌方质心动态推进、主动/被动 Pass、2-Ply Beam Search、开局换牌评估、Flash 默认权重表）
- [x] **2.3 `core/tableturf_fsm.h / .c`**：`Tableturf_HAL_t` 回调解耦的两段式视觉闭环状态机与 `2×2 + 2` 二维光标最短路径导航（含 `PREVIEW_NONE (-128)` 严校验、Pass/Special 视觉确认、`turn_left != active_turn` 防早退、8s 防卡死超时、阶段突变 `clear_queue()`）
- [x] **2.4 `platform/pc/CMakeLists.txt` 与 C99 单元测试 (`tests/test_core_c99.c`)**：以 `-std=c99 -Wall -Wextra -Werror -Wpedantic -O2` 零警告编出 `libtableturf_core.dll` 与 `test_core_c99.exe`，9 项 C99 单测全过；已完成真实 Turn 9 1016B 包 Python->C99 DLL 跨语言 CRC16 校验与 2-Ply 基准测试（PC 端单次 `0.72 ms`）

### Milestone 3：PC 端调参桥接与仿真 (`platform/pc/`) —— 已完成并升级至 V2.1 战术核心与并行联赛训练
- [x] **3.1 `platform/pc/py_bridge.py`**：`ctypes` 封装加载 `libtableturf_core.dll/.so`，完整镜像 V2.1 `AI_WeightsConfig_t`（15 维分阶段权重）/ `AI_Decision_t` / `AI_ScoreBreakdown_t`，支持 V2.0/V2.1 权重 JSON 兼容读写、热注入与一键导出 STM32 Flash C99 头文件（已通过 `gcc -std=c99 -Wall -Wextra -Werror -Wpedantic -fsyntax-only` 验证）
- [x] **3.2 实时 AI Top-4 可视化热调参 (`debug_overlay.py`, `vision_extractor.py`)**：`vision_extractor.py` 新增 `--ai` 与 `--weights <weights.json>`（窗口内按 `r` 键热重载权重），在 1080p Debug 画面直接半透明叠加 Top-4 候选落子与右侧 V2.1 分项得分面板（`area / terr / fr / sp+ / eSP / p2`）
- [x] **3.3 `platform/pc/tuner_sim.py`**：升级为 **6 地图（含 Main Street / Thunder Point / Double Gemini / Double Diamond 4 张实测标定图 + Box Seats / Lakefront）× 4 流派卡组 × 8 核并行（~115~125 games/s）** 的同时出牌模拟器、`--mode bench-suite`（对阵 OldV20 + 3 套 Switch 1-Ply Lv.3 NPC + 3 套 2-Ply Lv.3 大师）与防过拟合 `(μ_w, λ)` 加权重组联赛进化训练器；已固化训练权重至 `platform/pc/configs/tuned_weights.json`、`core/default_weights.h` 与 `core/tableturf_ai.c` 内置默认权重表
- [x] **3.4 自动化单元测试 (`tests/test_pc_bridge_and_tuner.py` & `tests/test_core_c99.c`)**：C99 核心 10/10 单测（含反喂敌方 SP、8 邻域防斜穿 BFS 封墙、Turn 1 盈余大招、Turn 2 2-Ply 战略让步放大招）与 Python 29/29 单测全过

### Milestone 4：STM32 模拟手柄与嵌入式实机联调 (`platform/stm32f103_hid/` & `platform/stm32f407/`)
- [x] **4.1 STM32F103C6T6 HORI Pokken USB HID 模拟手柄固件 (`platform/stm32f103_hid/`)**：实测芯片 `Chip ID 0x412` 为 **STM32F103C6T6（32 KB Flash / 10 KB SRAM）**，适配链接脚本与缓冲后 Release 零警告编译（Flash `21.7 KB / 32 KB`，RAM `5.92 KB / 10 KB`）；经 `COM6` 串口 ISP 烧录校验通过，Windows 实机直连枚举 `POKKEN CONTROLLER (0x0F0D:0x0092)`，17 项按键/方向键 + 4 轴摇杆全部比特级实测 PASS，100 连发压测（40ms/48ms）实测耗时精确 **`8.80s`**（`TX=9843, BUSY=1`）零丢步零粘连
- [x] **4.2 PC 端串口模拟手柄驱动与 Step 4 压测工具 (`platform/pc/hid_serial.py`, `tests/test_hid_serial.py`)**：支持 `SerialHidGamepad` 编程接口（可直接对接 `Tableturf_HAL_t`）、`--status` / `--pair` / `--stress-test 100` / `--interactive` 命令行验证，27/27 pytest 全过
- [x] **4.3 Switch 底座实机插接验收（Step 4）**：抓包修复 Switch `CLEAR_FEATURE(EP_HALT)` 死锁并逐字节对齐正版 HORI Pokken 描述符，Switch 实机已稳定 `usb=READY @ 125 Hz` 并完成操控验证
- [x] **4.4 PC 视觉 + C99 FSM → STM32F103 HID 全自动对局闭环接入 (`py_bridge.py`, `hid_serial.py`, `debug_overlay.py`, `vision_extractor.py`)**：通过 `ctypes` 绑定 `TableturfCoreFSM`（复用同份 `core/tableturf_fsm.c`），对接限流零空转 `SerialHidFsmAdapter` 与 `PreviewTracker` 目标槽位/旋转锁定，新增实时 FSM 状态 HUD、`SPACE` 启停热键、`l` 配对、`c` 急停清队列与退出自动清队列安全保护（28/28 pytest + CTest 全过）
- [x] **4.5 实机全自动对局联调与打磨（Checklist Step 5）**：已在 Switch 实机（`UVC02` + `COM6` STM32F103 HID）跑通多局完整 12 回合占地斗士对局、升级/新场地弹窗、结算续战/取消、同 NPC 切等级与自动切换 NPC（含未结识 NPC `员工` 弹窗跳过与多页对话推进）全链路闭环验收

### Milestone 5：高胜率 AI 决策引擎演进（`Doc/V2_05` —— L1 止血 + L2 对抗求解 + L3 量化 NNUE）
- [x] **5.1 演进方案与协议扩展 (`Doc/V2_05_AI决策引擎高胜率演进方案.md`, `Doc/V2_01`)**：完成 13 局实机败局复盘、6 大瓶颈诊断与 L1→L2→L3-NNUE/PC→L4 路线规范；复用 `DeckSummary_t` 偏移 16 为 `enemy_sp`（100% 兼容 1016B 协议）
- [x] **5.2 L1 止血与记牌器升级 (V2.4)**：修复 T2 Pass-Into-SP 漏洞、新增手牌机动性/防 `nm=0` 卡死/紧凑 $2\times 2$ 空间与中盘低效大招惩罚，上线 PC 端 `vision/deck_tracker.py` 记牌与敌方 SP 追踪器（14/14 CTest + 48/48 pytest 全过）
- [x] **5.3 L2 对抗博弈矩阵与 T3..T1 终局求解器 (V2.5)**：纯 C99 零 `malloc` 无偏同时出牌对抗矩阵（全部入束候选 + $M=5$ 威胁结算 + 敌方 SP 暴露惩罚）+ T3..T1 多回合静态 DFS 终局求解（`.bss = 20,512 B`）+ 18 维进化校准（360 局盲测胜冻结 V2.3 `54.03% (+0.71)`）
- [x] **5.4 STM32F407 Flash 量化 L3-NNUE (V3.0)**：新增纯 C99 `int8/int32` 相位混合 `64→96→48→3` NNUE 引擎（`tableturf_nnue.c` 权重 `11,484 B` Flash / `0 B` BSS，总 `.bss = 20,832 B`，比特级一致 `max_abs_diff = 0`）、64 维镜像对称特征提取与 Stage 2/Root-Pass 同步威胁无偏接入；通过 `nnue_trainer.py` 完成 3 代 `24,013` 局（`529,048` 局后反事实局面）纯 NumPy STE 量化训练并标定 `w_nnue=(300,350,50)`：500 局盲测胜冻结 V2.5 **`58.20% (+2.53)`**（`auto_16x16` **`61.00% (+3.02)`**），504 局基准对 Switch 1-Ply Lv.3 NPCs 由 `61.6%` 跃升至 **`71.3% (+6.89)`**、对 2-Ply Masters 由 `51.6%` 跃升至 **`71.5% (+4.90)`**，实机延迟 **`3.15 ms/turn`**（峰值 `8.34 ms`），16/16 CTest + 50/50 pytest 全过
- [x] **5.5 V3.1 实战败局复盘升级（微卡大招护栏、对称重卡训练与 32k 局 QAT）**：基于 15 局近期实机败局/平局（`20261124_204247`~`20261125_085035`，180 回合）完成 C99 五项修复（`p_sp_waste` 微卡 `<=5c` 大招防绕过与差 1 SP 解锁护栏、共口袋 ≥10c 大牌 `big_div=3` 豁免、`threat_cnt==0` 对称 NNUE、`tt_effective_nnue_weight` T3 平滑混合、`mulligan` 双大牌 36 格底线）与纯对称 `titan_heavy` 增量合练（32,041 局 / 706,220 局面，标定 `w_nnue=(240,350,50)`，`.bss = 20,832 B` 零增长，`223804 T5/T4` `17c_NM >> 3c_SP` `+554 CP`、`500g` 标准盲测胜冻结 V3.0 **`51.10%`**、`200g` 重卡盲测 **`51.25% (+0.77)`**、504 局对 Switch 1-Ply Lv.3 NPCs **`72.5% (+6.63)`**、15 局实机回放均耗 **`4.36 ms`**、48 局对称 **`0.500 (+0.00)`**，18/18 CTest + 52/52 pytest 全过）
- [x] **5.6 全 15 官方地图与通用高胜率卡组优化 (`Doc/V2_06`, `tableturf_db.py`, `deck_optimizer.py`)**：整合 `Leanny/splat3` v12.0.0（266 卡 / 30 NPC / 31 预设卡组）与 `TableturfBattleApp` 全 15 张对称地图（向后兼容扩展 `MapSpec.initial_board` 与 `TableturfMatchSim.play_match`），基于 V3.1 C99+NNUE 引擎完成跨图进化 + 迁移学习精调（80 局高样本确认门控），输出 **1 套全图通用卡组（153 格、55 SP、仅 3 张 Fresh）** 与 **15 套分图最佳专精卡组**；在完全未见 `seed=9900000+` 的 **7,200 局盲测** 中，通用卡组综合胜率由 `titan_heavy` 的 **`71.39%`** 跃升至 **`84.17%`**（对官方 Lv.3 NPC **`92.12%`**，最弱图下限由 `43.75%` 抬升至 **`70.00%`**），分图专精进一步提升至 **`85.25%`**（对 Lv.3 NPC **`93.62%`**，`SmallSquare` 由 `43.8%` 暴涨至 **`77.9%` / +34.1%**、`WDiamond` 达 **`83.8%`**、`CenterHole` 达 **`91.2%`**），新增 `tests/test_deck_optimizer.py`（18/18 CTest + 56/56 pytest 全过）
- [x] **5.7 V3.2 紧凑盘面引擎、15 图 Gen1 L3-NNUE 与分图重寻优 (`998077f`, `c27c6d8`, `9fb9f4f`, `f76abf7`)**：上线 `<=145c` 紧凑盘面检测、紧凑换牌规则、早切 Stage 1 与 NNUE 缩放，统一 `tt_score_pass_discard_card` 并新增第 6 敌方 `5c/2sp` 威胁模板；完成 15 图 Gen1 L3-NNUE 训练（`15,200` 局）并将默认权重更新至 `w_nnue = (400, 460, 50)`（同步至 `core/tableturf_ai.c`、`core/default_weights.h` 与 `tuned_weights.json`）；基于 V3.2 重寻优导出 `SmallSquare 99c 0-Fresh`（1,200 局盲测 `85.00%`、`0.09` 强迫让过）、`Rectangle 153c` 零缺卡抗镜像（`82.21%`）、`WDiamond 170c`（+阶梯方案）、`Square 154c`（零缺 Fresh，`88.67%`、vs `Coco V3.2 +12.0%`）与 `Cross` 阶梯/0 碎片版（`86.29%` ~ `88.67%`），更新 `optimal_decks.json` 与 `Doc/V2_06`

### Milestone 6：V3.3→V4.1 全场景高胜率与廉价嵌入式可移植演进（`Doc/V2_07` —— 去偏建基线 + 可消融快赢 + 可重入原型 + 位棋盘 / 教师蒸馏 NNUE）
- [x] **6.0 Phase 0：数据去偏、靶向换卡实机 A/B 与锁定新基线**：已完成第 1 项改造——`match_recorder.py` / `vision_extractor.py` / `debug_overlay.py` / `platform/browser/` 现已支持**胜局轻量录包**（`--save-wins` / `--save-all` / 网页端 `save_wins`，仅存 `packets.bin + events.log + meta.json`，跳过 `keyframes/` PNG 并写入 `archive_mode`/`has_keyframes`/`deck_slot`）与**平局同败局完整录包**（`--save-losses` / `save_losses` 同步涵盖 `LOSE` 与 `DRAW` 含 `keyframes/`）；靶向换卡已核实无需再做：从 581 局实机对局包手牌反推出各槽位 15 张卡（每局均完全一致），现役 `Cross` 槽位 #6 即 `Doc/V2_06` 满配最优 `UnivOpt`、`WDiamond` 槽位 #4 即满配 170c 专精，计划中的替换在 V3.2 基线之前已完成；已将槽位 #2~#8 的卡牌编号写入 `map_decks.json` 的 `deck_cards` 锁定基线（网页端 `user_settings.json` 同步），让实机自第 1 局起即向 Rollout 提供我方真实卡组（此前换卡组后首局未知，但 V3.4 首局 95.7% 与后续 95.7% 无差异）；**胜负对照诊断报告已完成**：[V2_08_V3.3实机胜负对照诊断报告.md](Doc/V2_08_V3.3实机胜负对照诊断报告.md)（469 局 V3.3 胜/负/平对照，脚本 `platform/pc/winloss_report.py`）
- [x] **6.1 Phase 1 (V3.3)：ROM 表 + 视觉/差分映射 + 单一真相源 + 3 项可消融特性**：已完成——（1）`export_rom_catalog.py` 生成只读 `core/card_catalog_rom.h`（266 卡 + 30 NPC，`CRC32=0x156FEA95`）并支持 `--check` 漂移校验，重构 `tableturf_ai.c` 直接 `#include "default_weights.h"` 消除双份权重；（2）实现我方 266 卡规范签名唯一反查（+ `deck_cards` 配置兜底）与敌方棋盘差分 `match_count==1` 保守消牌（精确 SP 扣减）及路人在线画像（`obs_*`），并打通 `vision_extractor.py`、`session_automator.py` 与 `platform/browser/` 运行时上下文；（3）冻结 `AI_MatchContext_t` / `TT_FEAT_*` 与 `*Ex` ABI 并通过 `tuner_sim.py --mode phase1-gate` 全套 `N=1,080` 统计门控与 LOO 消融（对比冻结 V3.2 DLL）：15 图混合盲测 `53.38%` (`[50.40%, 56.34%]`, `diff=+0.44`, `LLR=+2.20`)、15 图路人盲测 `53.52%` (`[50.54%, 56.48%]`, `diff=+0.85`, `LLR=+2.33`)、48 局镜像对称 `50.00% (+0.00)`、单线程 C99 耗时 `mean=4.44 ms/turn` / `p95=9.13 ms`、`tableturf_ai.c.obj` `.bss=25,312 B`；LOO 独立验证合入 `TT_FEAT_REAL_ENEMY_THREATS` (`+3.06%`) 与 `TT_FEAT_BILATERAL_ENDGAME`，而 `TT_FEAT_PASSERBY_WORSTCASE` 两次在 `N=1,080` 证伪（50/50 `49.31%`, 75/25 `49.54%`，`0x3 vs 0x7` `50.51%`），按 `Doc/V2_07` §5 规则保留 opt-in 位而不合入 `TT_FEAT_PHASE1_DEFAULT` (`0x3u`)；`1/1 ctest` + `80/80 pytest` 全过
- [x] **6.2 Phase 2 (V3.4)：可重入慢速 Rollout 原型验真（通过即可先上 PC 实机）**：实现零可变全局写入的 `Tableturf_AI_RunRolloutBatch` + `TT_RolloutScratch_t`（内含去 BFS 的 `fast_1ply` 薄抽象、`Top-12 → Top-4` Successive Halving 与 `CVaR_20` 防偷鸡），支持 PC 外层按 `seed_start` 分片多线程并发（实测 `12T 63.3ms / 16T 54.4ms` 上实机）；硬门控全过：15 图官方盲测 vs V3.3 `61.94%` / vs V3.2 `61.16%`、路人未知 30 牌组 `63.66%`（`N=1,080/门控`，15/15 单图均正且 95% CI 下界 `>= 58.22% > 50%`）
- [/] **6.3 Phase 3 (V4.0)：位棋盘加速（15~25×）与廉价 MCU 部署前置项（与 Phase 4 可按需互换顺序）**：**PC 侧已完成**——新增 header-only `core/tableturf_bitboard.h`，`TT_SimBoard_t` 增量维护 `empty/spok/adj×4` 行位图、卡牌旋转预编译 `row_bits[8]`，Rollout 合法性枚举与特殊格邻接计数改为位运算；与冻结 V3.4 比特级一致（162 局面统计/计数器/决策全同），单线程 `budget=2000` 均值 `510→246 ms`、P95 `935→464 ms`；待做：ARM 实测 Flash、目标板算力档位标定。原计划：实现纯 C99 `27×27` 行位图 `core/tableturf_bitboard.h/.c`（247 张 1 特殊格 / 19 张 0 特殊格紧凑 40 B/旋布局，比特级等价且吞吐 `>= 10×`），平滑替换 Phase 2 薄抽象底层；严控 `.bss <= 48 KB` / Flash `< 100 KB`，标定 PC（`1600~3000`, `<= 350 ms`）、廉价 MCU（`STM32H750` / `ESP32-S3` `400~700`）、存量 `STM32F407` 与 `RV1106` 算力档位
- [/] **6.4 Phase 4 (V4.1)：胜负无偏校准 + 教师蒸馏 80 维 NNUE + 分层实机统计终验**：**离线校准与 80 维蒸馏门控已完成（`ebe1500`，按硬门控留用 64 维 `V4.0` 核心）**——（1）基于 `20261208+` 992 局无偏 Lv.3 实机对局（`916W/66L/10D`，见本地 `debug_output/stats/winloss_v40.md`；`T≥3` 中盘卡死使非胜率放大 `3.45×`，`5.0%→17.3%`，`p=4.07e-08`），新增 `platform/pc/npc_calibrator.py` 产出 `platform/pc/configs/calibrated_npc_weights.json`（`Balance` 632 局 `ply2=15%, temp=420` NLL `2.989→2.184`、`Aggressive` 223 局 `ply2=0%, temp=300` NLL `3.437→2.156`、`AccumulateSpecial` 137 局 `ply2=45%, temp=300` NLL `3.040→1.713`）；18 NPC `B=400` Sim-to-Real MAE `0.0465→0.0360`（`-22.6%`）、Pearson `0.3368→0.5176`、Spearman `0.2343→0.4923`；（2）80 维空间+敌方信念 `80→96→48→3` NNUE 经冻结 `V4.0` 教师语料（`v41_teacher.npz` 4,000 局 `B=800` + `v41_aux_real.npz` 10,000 局 `B=0` + 992 实机）多轮消融：`Run #1`（耦合 `wd=2e-4` 含单边 ~90% 胜率局，`H1_dead=43/96`）Gate 1 `B=1600` `49.26% (-0.06)`、Gate 2 `B=0` `49.86% (+0.34)`；修复耦合 L2 与单边偏移（纯零和 `538,472` 行、`mean(y_win)=0.5000`，真 decoupled AdamW 扫 `wd=5e-4 / 0.08 / 0.16 / 0.28`）后在 `Exp E (wd=0.16)` 达单峰最优（`H1_dead=16/96`，`val_all_sym BCE 0.5288→0.5264`、`Acc 77.04%`、`Corr 0.7394→0.7454`，`val_tea_sym BCE 0.5496→0.5423`、`Corr 0.7080→0.7210`），但实战对抗冻结 `V4.0` 仍打平（`Gate 2A B=0, N=1,080` `50.93% [47.95%, 53.90%] (+0.27)`、`brickT3=25.37%`；`B=800, N=540` `50.37% [46.17%, 54.57%] (+0.18)`，且 1T 延迟 `+5.8%`）。按 `Doc/V2_07` §5 硬门控规则保留 64 维冻结 `V4.0` 核心，80 维补丁与 `Exp E` 权重归档于 `debug_output/nnue_train/v41_80dim_core_archive.patch` 与 `nnue_expE_wd016.h`（`nnue_trainer.py` 同步回 `NNUE_INPUT_DIM=64` 并保留零和去偏、decoupled AdamW `--wd 0.16` 及诊断工具）；（3）新增可选 `npc_decks` 覆盖与 5 张弱势图卡组重寻优（详见 `6.6` 与 [V2_06](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) §7）。**待做**：Switch 游戏内同步 `#4/#6/#8` 新卡组后，完成分层实机统计终验（重点短板池 + 常规抽检池 + 未知路人）
- [ ] **6.5 可选实验项（移出主线，不阻塞主路径）**：4 类地图拓扑手工权重路由（`TT_FEAT_EXP_MAP_TOPO` 默认关闭），仅在全 15 图 `N >= 1,000` 局 LOO 盲测 95% CI 下界 `> 50%` 且最弱图下限不降时方合入主线
- [x] **6.6 可选 `npc_decks` 覆盖与 V4.0 弱势 5 图校准复优（`ebe1500`）**：优先级 `npc_decks (slot > 0) > map_decks > default_deck` 接入 `vision/deck_config.py`、`vision/session_automator.py`、`vision_extractor.py`（`--npc-decks`）、`platform/browser/web_config.py` 与 `web_runtime.py`（留空时序列化自动省略，含别名规范化与单测，修复 `WebRuntimeConfig.from_dict` 漏读可选 `npc_decks` 键）；`deck_optimizer.py` 新增 `--mode optimize-weak5`（接入 `calibrated_npc_weights.json`、`T≥3` 卡死惩罚与 `V4.0 B=800` `N=280`/套 CRN 盲测确认，报告落盘 `debug_output/deck_opt/weak5_v40_calibrated_report.json`），同步更新本地 `map_decks.json` 与 `user_settings.json`（均 `.gitignore`）的 `#4 WDiamond`（`92.32%→98.21%`）、`#6 Cross` 低卡死版（`95.18%→95.54%`，`brT3 25.0%→11.4%`）与 `#8 Square`（`97.68%→98.93%`）；`#2 IShape` 与 `#7 SmallSquare` 保持不变，暂无需启用 `npc_decks` 条目

---

## 4. 开发环境与运行方式

### 网页版监视与热控台（推荐日常使用）
- Windows 下可直接双击 `platform/browser/start_web.bat`，或在仓库根目录运行：
  ```powershell
  # 默认启动在 http://127.0.0.1:8765 并自动打开浏览器（支持在网页中选择采集卡、HID 串口并热改 NPC/局数/等级/卡组）
  uv run python platform/browser/server.py

  # 可选：指定端口、跳过自动弹窗、或在命令行预设初始采集源/串口并直接开始采集
  uv run python platform/browser/server.py --port 8765 --auto-start --source UVC02 --hid-port COM6 --auto
  ```

### PC 端 Python 环境（`uv` + `.venv/`）
- 安装/同步依赖：`uv sync`
- 运行 PC 视觉单元测试：`uv run pytest -v`
- 查看可用采集设备：`uv run python platform/pc/vision_extractor.py --list-devices`
- 交互式标定工具（不传 `--source` 启动时交互选择采集卡，或用 `--source UVC02` 按名称匹配）：
  ```powershell
  uv run python platform/pc/calibrate.py --config platform/pc/configs/map_config_default.json
  ```
- 实时视觉提取与视频窗口（**默认直接打开纯净原画视频窗口**，按 `d` 键可随时热切换调试叠加层，传 `--debug` 默认开启叠加，传 `--headless` / `--no-window` 无窗口静默后台运行；默认自动扫描 `configs/map_config_*.json` 并在换图时热切换；加 `--ai` 开启实时 C99 Top-4 推荐叠加，窗口内按 `p` 截图、`r` 热重载权重、`m` 手动切图；如需锁定单图可加 `--no-auto-map`）：
  ```powershell
  # 纯净游戏视频窗口（按 d 切换调试叠加）
  uv run python platform/pc/vision_extractor.py --source UVC02

  # 启动即带调试叠加 + 实时 C99 Top-4 推荐
  uv run python platform/pc/vision_extractor.py --debug --ai --source UVC02
  ```
- **全自动占地斗士实机闭环（采集卡 → C99 FSM + 菜单自动化 → `COM6` → STM32 模拟手柄 → Switch）**（启动默认 PAUSED，按 `SPACE` 切换启停，`l` 发 `L+R` 配对，`c` 急停清队列；加 `--auto` 直接启动，加 `--save-losses` 自动保存败局与平局完整包、`--save-wins` 仅自动轻量保存胜局无 PNG、`--save-all` 同时全量保存败/平局并轻量保存胜局到 `debug_output/matches/` 供后续训练与复盘，建议显式传 `--source UVC02 --deck 1` 避免空卡组）：
  ```powershell
  # 1) 结束后自动续战，打满 10 局后自动取消续战并暂停（同时败/平局完整归档 + 胜局轻量归档）：
  uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --max-battles 10 --save-all

  # 2) 指定 NPC（索引或中文名），同一 NPC 自动依次刷 Lv.1 -> Lv.2 -> Lv.3（每级 3 胜）：
  uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc 独当一面水母 --levels 1,2,3 --battles-per-stage 3 --count-mode wins

  # 3) 自动切换 NPC（顺序遍历道场列表，自动跳过未结识 NPC，未解锁等级 climb 爬级，可加 --loop-npcs 循环）：
  uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc 1 --levels 1,2,3 --battles-per-stage 3 --count-mode wins --locked-level climb

  # 4) 按指定 NPC 列表/范围轮换（如第 1、3、7 号 NPC 各打 2 局 Lv.1，或用 --locked-level skip 跳过未解锁高难度）：
  uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc-list 1,3,7 --levels 1 --battles-per-stage 2
  ```
- 离线自博弈性能基准与自动权重调参（并一键导出 STM32 权重头文件）：
  ```powershell
  uv run python platform/pc/tuner_sim.py --mode bench --games 20
  uv run python platform/pc/tuner_sim.py --mode tune --generations 10 --games 12 --save-json platform/pc/configs/tuned_weights.json --export-header core/default_weights.h
  ```
- 可选按 NPC 覆盖卡组（`npc_decks > map_decks`）、无偏 NPC 校准与弱势图 `V4.0 B=800` 卡组复优：
  ```powershell
  uv run python platform/pc/vision_extractor.py --source UVC02 --npc-decks 椰子蟹先生=10
  uv run python platform/pc/npc_calibrator.py --since 20261208 --workers 16 --out platform/pc/configs/calibrated_npc_weights.json
  uv run python platform/pc/deck_optimizer.py --mode optimize-weak5 --calibrated-npc-json platform/pc/configs/calibrated_npc_weights.json --workers 16
  ```

### PC 端 C99 核心编译与单测（MinGW64 GCC + CMake + Ninja）
- 构建与测试（Milestone 2 就绪后）：
  ```powershell
  cmake -S platform/pc -B build -G Ninja
  cmake --build build
  ctest --test-dir build --output-on-failure
  ```

---

## 5. 进度日志（Progress Log）

| 日期 | 负责模块 | 变更摘要 | 提交哈希 |
| :--- | :--- | :--- | :--- |
| 2026-11-19 | Repo Setup | 初始化 Git 仓库，提交 `Doc/V2_01~04` 设计文档与 `.gitignore` | `3ae9acd` |
| 2026-11-19 | Planning | 创建 `TASK_PROGRESS.md`，明确架构分工、协议契约与 Milestone 1 细化拆解 | `5e7454e` |
| 2026-11-19 | PC Vision (M1) | 完成 1016B 协议、视觉识别全套子模块、标定工具、默认配置与 12 项单元测试 | `b9c7b1c` |
| 2026-11-19 | PC Vision (Windows适配) | 修复 Windows 下先开 `CAP_MSMF` 再建 HighGUI 窗口避免死锁，增加 720p 可缩放窗口 | `634c736` |
| 2026-11-19 | PC Vision (交互增强) | 为 `calibrate.py` 与 `vision_extractor.py` 新增 `p` 键一键保存 1080p 叠加图+原始图 | `365e5d1` |
| 2026-11-19 | PC Vision (实机标定) | 基于 1080p 实机帧完成 Main Street 网格/2×2手牌/按钮/SP槽精确标定与回合 12 模板 | `54f02fe` |
| 2026-11-19 | PC Vision (预览与阶段) | 修复 `raw_phase` 变化时立即冻结 `clean_board`、抗斜纹预览采样、补齐 `TURN_BOARD` 锚点与 9~12 模板 | `61d860d` |
| 2026-11-19 | PC Vision (光标防抖) | 改为 6 槽互不重叠亮黄绿小鱿鱼光标检测，消除 Pass/Special 按钮间闪烁 | `8fdba5e` |
| 2026-11-20 | PC Vision (全对局验收) | TurnOCR 改用 V 通道支持 3~1 红字并补齐全部 1~12 模板；支持 Special/Pass 态 `TURN_HAND` 与 `RESULT_SKIP` | `1d359c2` |
| 2026-11-20 | PC Vision (丢牌修复) | 将 Pass/Special 小鱿鱼框严格下移至亮黄绿激活按钮下方，修复跳过丢牌界面光标跳动 | `050c7b6` |
| 2026-11-20 | PC Vision (Mulligan) | 完成 `PHASE_MULLIGAN` 锚点标定并在 39 帧实机样本上零误报验证全部 5 种阶段 | `1dee13d` |
| 2026-11-20 | PC Vision (火焰防串扰) | 解耦 5×5 紧中心格子分类与 13×13 预览采样，新增 `persistent_special` 3 帧锁存防抖（修复 `002316`） | `167b563` |
| 2026-11-20 | PC Vision (设备选择) | 新增 `capture_device.py`，支持 Windows MSMF 设备枚举、交互选择、名称子串匹配与 `--list-devices`（13 项单测通过） | `989d04a` |
| 2026-11-20 | Planning | 补齐 `TASK_PROGRESS.md` 完整记录与 Milestone 1 后续 3 项增强 Backlog，正式启动 Milestone 2 | `f637251` |
| 2026-11-20 | C99 Core (M2) | 完成 `core/tableturf_types.h`、`tableturf_ai.h/.c`、`tableturf_fsm.h/.c`、`CMakeLists.txt` 与 `tests/test_core_c99.c`（9/9 C99 单测全过、零警告编出 DLL、Python->C99 1016B 实机帧校验通过且 2-Ply 耗时 0.72ms） | `df6da4d` |
| 2026-11-20 | PC Bridge & Tuner (M3) | 完成 `py_bridge.py`、`tuner_sim.py`（35.3 games/s 同时出牌自博弈 + 进化调参 + C99 权重头导出）、实时 Top-4 叠加与 `r` 键热重载权重（18/18 pytest + 9/9 CTest 全过） | `9568aee` |
| 2026-11-21 | PC Vision (热修复) | 修复开启 Special 压暗棋盘导致全盘 `MY_NORMAL` 被批量误锁成 `MY_SPECIAL` 的严重 Bug（`special_active==1` 冻结底盘 + 单帧 `>=6` 异常锁存熔断 + 同阵营一致性清理），并在左侧手牌区增加 `AI #1` 绿框与旋转提示 | `7c7ba9c` |
| 2026-11-21 | Rules & Vision (实机打磨) | 核对 9 页官方规则并加固 `0-SP` 防护与模拟器大招优先级（`ae42d84`）；修复火焰闪烁跨帧锁存与 AI 每回合锁存防跳动（`a5a4a55`）；新增 Special 压暗双底盘预览对比消除上盘满屏绿框、校准碰撞银灰墙壁色卡 | `c687a26` |
| 2026-11-21 | PC Vision (抗火焰分类) | 棋盘格子升级为「顶边主探针 `T(0,-0.35)` + 4 侧边倒角投票 (`ML/MR/LL/LR`)」全抗火焰多探针分类（根除火焰向上溢出污染上方黄/蓝格以及白焰峰值误判墙壁）+ 漏桶计数防抖（19/19 pytest + 9/9 CTest 全过，实机全帧 0 误报） | `ecdef53` → `0f090aa` |
| 2026-11-21 | PC Vision (火焰上溢门控) | 修复燃烧 SP 格正上方格子周期性闪烁成 SP：A 上回合新涂色门控 + B 每回合每方 ≤1 个新 SP（取最靠下）+ C 下方为 SP 时 15 帧长窗口确认与未锁存读数显示保持；中途接入对局时放宽批量熔断（20/20 pytest，实机 2 段 15s/12s 采集输出棋盘 0 次火焰闪烁） | `ab352e4` |
| 2026-11-22 | PC Vision (上下相邻燃烧SP) | 修复敌我燃烧 SP 格上下相邻时（`153436`/`153439`）上方 SP 格周期性掉锁并被显示保持回灌成黄格、以及同步火焰导致再上方普通格阈值瞬降误锁：提高已跨回合/火焰路径特殊格清除阈值至 `persistent_special_clear_frames` (45)、隔离直接观测缓冲 `_obs_board`、为 `below_sp` 增加短 TTL（抗批量熔断）与白焰墙连帧上限（21/21 pytest，实机 0 闪烁 18/18 精确锁存） | `4bd554c` |
| 2026-11-22 | PC Vision (压暗手牌归一化) | 修复不可常规落子手牌被游戏压暗至 ~0.53× 亮度时（`155713`）橙色 SP 格漏检为空、黄格全判为 SP 且 `sp_cost=0`，导致牌型缩水触发虚假合法落子并阻碍大招评估：`HandDetector.sample_card_slot` 增加单槽位按高饱和黄/橙格 `250/V_max` 亮度归一化（同步还原 SP 点数）；67 帧历史实机截图 135/136 槽位全精确，`155713` 正确决策 `PASS (discard S0)`（22/22 pytest + CTest 全过） | `4bd554c` |
| 2026-11-22 | PC Vision (燃烧SP上方墙格) | 修复燃烧 SP 格正上方碰撞银灰墙（`161527`/`161528` `(9,12)`）被中央火舌击中顶边探针并被显示保持错替成黄格：`classify_raw` 增加 `T` 火舌 vs `ML==MR` 非特殊类一致性驳回（含黄焰尖+`TL/TR` 复核），同时 `_apply_persistent_special` 显示保持纳入非空 `WALL` 观测值（`161527`/`161528` 单帧 0 差异，22/22 pytest + CTest 全过） | `4bd554c` |
| 2026-11-22 | PC Vision (新地图标定) | 基于 `163214` 1080p 实机帧完成新地图 **闪电角 (Thunder Point, 22×16 / 240 格 Z 字形对称棋盘)** 亚像素网格拟合与 `wall_mask` 标定，生成 `platform/pc/configs/map_config_thunder_point.json`（复现验证 240 格全对齐、双方初始 SP `(20,8)`/`(5,17)` 与 4 张手牌精确识别、C99 AI Top-4 正常出招） | `4bd554c` |
| 2026-11-22 | PC Vision (自动识别地图) | 新增 `platform/pc/vision/map_detector.py`（7 类 CIE Lab「可落子格+外围紫色背景环」评分 + 3 帧防抖热切换），集成至 `VisionExtractor` 与 `vision_extractor.py`（默认自动发现 `configs/map_config_*.json` 并热切地图与重算 AI，顶部状态栏显示 `MAP:<name>`，支持 `m` 键手动切图与 `--no-auto-map` 锁定；50 帧实机样本 100% 识别且边界余量 >0.44，23/23 pytest + CTest 全过） | `828b603` |
| 2026-11-22 | PC Vision (未知新图免配自动提取) | 升级 `map_detector.py` 为「8 类 Lab 已知库快匹配 + 未知新图在线自动提取与自动导出缓存」两级架构：当连续 4 帧未命中已知地图时自动抠图、向量化梳状滤波+离群裁剪线性拟合亚像素网格与 `wall_mask`（含异形边界与中空洞）、自检 `>=0.92` 后热切换并自动导出 `configs/map_config_auto_<R>x<C>_<N>c_<hash6>.json` 供下次 0.15ms 秒切；对 Main Street（Turn 12/Turn 3）与 Thunder Point 盲测与精标配置分类结果 **0/729 格差异**（24/24 pytest + CTest 全过） | `31546ed` |
| 2026-11-22 | STM32F103 HID (M4.1-4.3) | 完成 `platform/stm32f103_hid` HORI Pokken Switch USB HID 固件（适配 STM32F103C6T6 32KB/10KB；Release 22.3KB Flash / 6.2KB RAM；逐字节对齐正版 `64B EP2 OUT + EP1 IN / 5ms / 500mA`）；通过 USB 抓取定位并修复 ST USB 库与 Switch 的经典死锁（Switch 在 `SET_CONFIGURATION` 后下发 `CLEAR_FEATURE(EP_HALT, 0x81/0x02)` 复位硬件端点却未清 `hhid->state=BUSY`，已在 `USBD_LL_ClearStallEP` 修复），Switch 底座实机已稳定 **`usb=READY` @ 125 Hz 连续轮询** | `6ac3c99` |
| 2026-11-22 | AutoPilot 闭环接入 (M4.4) | 在 `py_bridge.py` 暴露 C99 `TableturfCoreFSM`（`Tableturf_FSM_Init/Step/Reset` + `FSMTimingConfig.for_capture_card()`），在 `hid_serial.py` 新增 `SerialHidGamepad`、`SerialHidFsmAdapter` 与 `L+R` 自动 `A` 确认配对，在 `vision_extractor.py` 与 `debug_overlay.py` 完整接入 `--hid-port`/`--auto`/`--pair` 闭环控制（`PreviewTracker` 锁定当前出牌槽位与旋转、`SPACE` 启停、`l` 自动配对确认、`a/b/x/y/Enter/方向键` 手动热键、`c` 急停清队列与右侧 FSM HUD）；28/28 pytest + CTest 全过 | `0a5b003` |
| 2026-11-22 | C99 AI V2.1 战术升级与联赛训练 | 针对高难 Lv.3 NPC 抢中线封墙与大招对轰痛点升级纯 C99 引擎：修复误喂敌方 SP 缺陷并新增敌方未激活 SP 惩戒、每回合预计算 8 邻域防斜穿双源 BFS 敌方前沿距离与封闭后院领地控制、28 候选多样性+封墙专池、大牌节奏与不弃神手开局换牌、终局自适应 2-Ply（Turn 2 升至 85%）及 2-Ply「让步攒 1 SP→下回合放大招」前瞻；升级 `tuner_sim.py` 为 6 图 × 4 卡组 × 8 核并行（~120 games/s）防过拟合联赛训练器，多轮消融与正交寻优固化至默认权重（`tuned_weights.json` + `core/default_weights.h` + `g_default_ai_weights`）：对 Switch 1-Ply Lv.3 NPC 胜率由 V2.0 的 **47.3%** 提升至 **66.3%（+4.35 分）**，对原版 `HEAD` V2.0 DLL 6 张全图全胜（**59.4% / +3.09 分**，双子座 62.5% / 闪电角 66.2%），10/10 CTest + 29/29 pytest 全过 | `21ae194` |
| 2026-11-22 | Preview & FSM (出墙/大招火焰防卡死) | 修复三类实机边角问题：（1）卡牌伸出 `wall_mask` 边界/凹槽（`snap_20261122_211656`）：`preview_tracker.py` 新增 UI 安全区 4 格墙外光环 `track_mask` + 向量化可见掩码 `IoU` 与越界锚点支持，并排除大招底部横幅（`x>=1335, y>=945`）与顶部过渡条（`y<40`）；（2）大招阶段燃烧 SP 格正上方 `(r-1,c)` 火焰 `+59~70 Lab` 干扰（`snap_20261122_212930`）：`build_diff_map` 对 `special_mask | above_special` 实时提阈至 `78.0`，并在 `track_from_diff_map` 增加 8 连通域聚类隔离回退；（3）敌方大招在已有 `ENEMY_SPECIAL` 正上方覆盖我方普通格被 `allow_en` 误拦截并回灌显示为 `MY_NORMAL`（`snap_20261122_213938` `(12,16)`）：`board_detector.py` 放开 `allow_en` 对 `prev_normal` 的限制（由 15 帧漏桶防抖拦截瞬时火焰）并新增 `pending_special_latch` 信号，`vision_extractor.py` 在待确认特殊格锁存期间短暂等待并在 `persistent_special` 变化时重算 AI；`tableturf_fsm.c` 开环初移按旋转后卡牌几何中心对齐 `board_center`（10/10 CTest + 30/30 pytest 全过，三组实机原图 100% 精确复现通过） | `646268a` |
| 2026-11-22 | PC Vision (单局复盘缓存与热键保存) | 新增轻量异步单局数据缓存器 `platform/pc/vision/match_recorder.py`（不录视频，零主循环阻塞，仅缓存 `packets.bin`、`events.log`、`meta.json` 及每回合/FSM异常无损关键帧 `keyframes/`），集成至 `vision_extractor.py`（默认开启，可加 `--no-auto-record` 关闭）与 `debug_overlay.py` 顶部右上角状态胶囊：对局中或结算页按 `s` 键永久保存到 `debug_output/matches/match_<时间>_<地图>/`（局中按 `s` 结束后还会自动补齐剩余回合），未按 `s` 则在下一局开局（或退出程序）时自动彻底清除上局缓存（10/10 CTest + 31/31 pytest 全过） | `6be4c72` |
| 2026-11-22 | PC Vision (同色SP纹理差分与选定牌锁定) | 修复 `snap_20261122_220925` 大招预览 `PRV: NONE` 与左侧分数预览误检绿框的三重根因：（1）`color_utils.py` & `board_detector.py` 新增 `13×13` 补丁 BGR 纹理标准差采样与干净底盘锁存，`preview_tracker.py` 对非火焰可落子格融合 `delta_std >= 14.0` 纹理差分，彻底检出压暗黄格上的橙色点状 SP 预览（如 `(22,5)` 均值 Lab 差仅 `6.0` 而纹理 `std` 飙升至 `34.04`）；（2）`_SAFE_UI_X_MIN` 提至 `785.0`，完全屏蔽左侧合法落子分数预览（`↳ 73 / ↳ 96`）与卡组框，同时保留 17 列宽图左出墙（`Double Gemini (22,4)`）；（3）`hand_detector.py` 新增选定卡白色卡名条检测 `detect_selected_slot_ribbon`（5 组实机截图 100% 区分）并结合 `TURN_HAND` 光标记忆在 `vision_extractor.py` 全自动锁定选定槽位（即便手动/暂停 AutoPilot 亦只按选定卡固定图案匹配），同时为选定牌新增火焰遮挡唯一锚点恢复与 Debug 覆盖层 `S<slot> R<rot>` 显示（`220925` 实机原图实测 `0.57ms` 精确锁定 `PRV(19,2) S3 R3 IoU=1.00`，10/10 CTest + 32/32 pytest 全过） | `cfed3be` |
| 2026-11-22 | PC Vision (选定牌格数形状约束与大招底盘修复) | 修复 `snap_20261122_222747`（Turn 8 闪电角 65% 空盘大招上盘时全盘 68 格亮绿框且 `PRV:NONE`、`SP_ACT:0`）：（1）`preview_tracker.py` & `vision_extractor.py` 以非火焰可落子格 `(excess_diff_count, clipped_lab_sum)` 的 `select_best_clean_reference` 取代原 `np.median`（根除前半局空盘 >50% 时中位数落入黑空格导致错选未压暗底盘的 50/50 翻转）；（2）`board_detector.py` 同回合保留 `clean_special_board_lab` 并为 `clean_board_lab` 增设压暗过渡帧保护，避免单帧切态抹除或污染底盘；（3）`preview_tracker.py` 引入基于选定牌精确格数 `K` 与固定形状的多级检查与约束恢复：异常差分熔断（`diff_count > max(2K+6, 18)` 时禁止裸连通域误匹配）、缺失/半压暗参考盘自动按类压暗自适应（`adapt_dimmed_reference`，实测 `0.81ms`）、抗色漂高纹理选定牌形状恢复（`build_texture_diff_map`，实测 `0.55ms`）、1~3 邻接杂点唯一全覆盖拟合（`_match_unique_full_recall`，严格拒绝对称多解）及精确匹配足迹 `matched_mask` 输出；（4）`hand_detector.py` 新增 `TURN_BOARD` 右下角大招横幅检测恢复 `SP_ACT:1`，`debug_overlay.py` 按选定牌精确足迹绘制绿框并区分异常差分/杂点（`222747` 实机原图实测 `0.27~0.81ms` 稳定锁定 `PRV(3,15) S1 R1 IoU=1.00`，10/10 CTest + 33/33 pytest 全过） | `b782553` |
| 2026-11-22 | C99 AI V2.2 战术核心升级（失败局复盘改进） | 基于实机失败局 `match_20261122_230653_thunder_point`（84-98 负于 5-SP 终局大招对手；12 回合视觉/FSM 零误差，纯 AI 决策问题）定位并修复 6 项核心战术缺陷：（1）**大招评分去通胀与防自覆**：`block_hits` 仅统计新占 `CELL_EMPTY` 格（消除 Turn 5 大招在敌方墨水内凭空获得 `+1200` 虚假封墙分），并剥离覆盖我方 `MY_NORMAL` 格的 `adv`/`frontier`/`big_card` 计分；（2）**Stage 2 模式多样性 Beam（`tt_promote_diverse_beam`）**：保证普通落子、攒 SP 普通落子与大招均进入 2-Ply 搜索（根除 Turn 2/5 高分大招挤爆 8 格 Beam 导致「Turn 2 普攻→Turn 1 大招」被剪枝的缺陷），终局 Turn 2 2-Ply 折扣提至 `95%`（Turn 3 `70%`）且 `ply2_k=6`；（3）**Turn 2 大招节奏与双大招盈余判定**：`stages[2].p_sp_unit` 调优至 `240`（Turn 1 归 0，Turn 2 `my_sp>=6` 盈余按 `p/4` 放行双大招）；（4）**超大牌（`>=11` 格）同时落子碰撞优先级**：降低大牌直冲敌方 `de==1` 前沿贪婪度（避免 Turn 9 14 格大牌被敌方 10 格牌对撞吞掉 7 格）；（5）**死穴阻塞 `near_sp` 免疫（`tt_effective_near_sp_bonus`）**、**普攻解锁大招门槛奖励**及敌方 SP 近激活惩戒加强（`/6`）；经 3 轮 29 组对照消融与 18 组正交寻优同步固化权重至 `core/tableturf_ai.c`、`core/default_weights.h` 与 `tuned_weights.json`（`S0.w_territory=85, S1.w_sp_gain=760, S1.p_sp_unit=480, S2.p_sp_unit=240`）；跨双独立未见种子 2,664 局对战冻结 V2.1 DLL：对 V2.1 默认胜率 **`53.6% (+1.15)`**，对 2-Ply Lv.3 大师由 `56.7% (+2.40)` 升至 **`61.0% (+3.83)`**，对克星 `Lv3_SpNuker` 由 `48.6% (+0.53)` 跃升至 **`59.3% (+3.40)`**（+10.7% WR），失败局 T11/T9/T5/T2 关键失误全部修正（单回合均耗 `2.00 ms`，11/11 CTest + 33/33 pytest 全过） | `5a1c32d` |
| 2026-11-23 | PC Menu & Session Auto | 新增局外界面识别器 `platform/pc/vision/menu_detector.py`、17 名实机采集道场 NPC 名称模板库 `platform/pc/configs/npc_templates.json` 与全视觉闭环会话调度器 `platform/pc/vision/session_automator.py`，在不改动 1016B 协议与 `core/` 的前提下打通对局外全界面自动化并完成 **Switch 实机全链路闭环验收**：（1）识别 7 类界面（`NPC_LIST` 含淡入过滤/右侧面板帧差步进确认与丢键重试、`NPC_DIALOG` 兼容右侧 NPC 黄色问候气泡与居中「员工」未结识提示气泡、`NPC_LEVEL_SELECT` 含左卡解锁上限+红箭头真值表精确判读 Lv.1/2/3 与焦点、`DECK_SELECT` 2 页 32 卡组定位、`RESULT_SCORE` 含单调平滑中轴条校验+WIN 墨渍判读与 `(A)` 就绪检测、`CONTINUE_DIALOG` 续战/取消焦点、`POST_BATTLE_PROMPT` 兼容右下角 `(A)` 与升级/新场地奖励弹窗卡片 `(A) OK` 徽章 + 2.8s 静态弹窗兜底）；（2）实机测试定位并根治 4 类真实边界问题：`should_session_own_tick()` 隔离举牌过渡帧防止误重置战斗 FSM、`RESULT_SCORE` 严格垂直单调+水平平滑校验消除闪电角 Turn 5 棋盘误触、淡出防抖帧新鲜度守卫（`raw_screen == screen`）与切页按键锁防误入爬级/误按方向键、以及「员工」未结识 NPC 弹回列表后在 `AUTO_SWITCH` 自动跳过与 `FIXED` 安全暂停；（3）`vision_extractor.py` 与 `debug_overlay.py` 集成 `--npc-mode` / `--max-battles` / `--battles-per-stage` / `--count-mode` / `--npc` / `--npc-list` / `--levels` / `--locked-level` / `--loop-npcs` / `--deck` 与右侧 Session HUD；已完成 Switch 实机连战（含 Rank 13→14 升级+「追加新场地」弹窗、取消续战、同 NPC Lv.1→Lv.2 切换、自动停机、以及 `#4 武器子/#5 螺螺` 未结识跳过→`#7 豆豆武器子` 对话推进→按名切回 `#3 独当一面水母` Lv.3）全部闭环通过，新增 `tests/test_menu_and_session.py` 10 项单测与回归仿真（43/43 pytest + CTest 全过） | `e198099` |
| 2026-11-23 | C99 FSM (易识别区重定位与路径重规划) | 解决 `snap_20261123_092007`（Turn 5 闪电角 3 格斯普拉炸弹开环偏落至左下角燃烧 `MY_SPECIAL (23,5)` 及正上方 `(22,5)` 火焰遮挡区导致 2/3 格被火焰抑制、`PRV:NONE` 后按 `B` 重试死循环）：（1）在纯 C99 `core/tableturf_fsm.h/.c` 新增无 `malloc` 的易识别空旷区搜索 `tt_find_clear_zone_anchor()`（综合避开 `WALL` / 特殊格火焰及正上方 / 近火环，优先高对比黑空格 `CELL_EMPTY` + `5×5` 邻域安全余量，并记录历史尝试位置确保 3 次重定位覆盖不同空旷区）；（2）新增 Bresenham 交错斜移 `tt_push_dpad_interleaved()`（避免在闪电角等 Z/L 形凹槽地图长斜移时横向顶墙丢步）；（3）在 `CTRL_VISUAL_VERIFY` 收到 `PHASE_TURN_BOARD` 下 `PREVIEW_NONE` 超时时，先最多执行 `max_relocate_retries=3` 次移往易识别区重新识别，视觉锁定实测锚点后立刻基于最新坐标重新规划精确差值路径直达目标并确认 `A`，仅在非 `TURN_BOARD` 或 3 次重定位均失败时才按 `B` 退回手牌区；（4）同步 `py_bridge.py` ctypes 结构体（新增 `max_relocate_retries` / `relocate_retries`）、`vision_extractor.py` FSM HUD 展示与 `Doc/V2_04` 规范；实机 `092007` 棋盘闭环仿真 6 步脱困 + 6 步精准归位确认 `A`，新增 C99 单测 `test_fsm_preview_none_relocate_and_replan` 与 Python 端到端测试 `test_c99_fsm_relocate_to_clear_zone_and_replan`（12/12 CTest + 44/44 pytest 全过） | `38af6e2` |
| 2026-11-23 | Preview & FSM (未点燃SP免抑制、平分IoU防偏移与拒按A防死锁) | 根治 `snap_20261123_131655` / `131735`（`1×5` 雨刷刮水刀在未点燃 `MY_SPECIAL (17,16)` 及正上方空黑格 `(16,16)` 被误抑制导致 4/5 格 `IoU=0.80` 平分错选上移 1 行锚点，诱发误按无效位 `A` 后 `WAIT_NEXT_TURN` 8s 超时未按 `B` 永久卡死在 `TURN_BOARD`）：（1）`preview_tracker.py` 新增 `_find_confirmed_unlit_specials()`，依据官方 8 邻域点燃规则与未点燃 Lab 色域区分未点燃/已点燃特殊格，不再对未点燃特殊格正上方做火焰抑制，并在未点燃特殊格自身启用 `delta_std >= 22.0` 纹理差分（`131655` 与 `131735` 实机原图均以 `0.49~0.69ms` 精确全中 5/5 格、`IoU=1.00`）；（2）`_match_single_diff_map()` 收集所有最高分不同棋盘足迹，当多足迹平分（如长条缺 1 格 `IoU=0.80`）时严禁行优先 `argmax` 盲猜上移格，仅在连续证据 `Lab + delta_std` 显著胜出（`>=18.0`）时消歧，否则严格返回 `PREVIEW_NONE` 交由易识别区重定位处理；（3）`core/tableturf_fsm.c` 为 `CTRL_WAIT_NEXT_TURN` 新增无效 `A` 拒收快检（按键队列清空后仍滞留 `PHASE_TURN_BOARD` 达 `1.5s` 或超时均自动按 `B` 退回 `TURN_HAND` 再归 `CTRL_IDLE`），彻底消除卡死在选位界面的死锁（纳入 `map_config_auto_16x16_240c_4ce1cb.json`，12/12 CTest + 45/45 pytest 全过） | `461feea` |
| 2026-11-23 | PC Vision (失败对局自动保存 `--save-losses`) | 为 `vision_extractor.py`、`vision/match_recorder.py` 与 `vision/debug_overlay.py` 新增 `--save-losses` 参数：在 `RESULT_SCORE` 结算就绪识别到 `LOSE` 时自动将本局完整复盘/训练数据（`packets.bin`、`events.log`、每回合及终局结算 `keyframes/result_lose_*.png`、`meta.json` 含 `outcome`/`save_reason`/`npc_name`/`npc_level`）永久保存至 `debug_output/matches/match_<时间>_<地图>_LOSE/`，胜局/平局仍自动清缓存、单局去重且兼容已进入 `POST_MATCH` 与无 `--hid-port` 监控模式，HUD 状态胶囊同步显示 `[auto-loss]` / `LOSS SAVED`；新增单测 `test_match_auto_recorder_auto_save_losses_and_cli_flag`（12/12 CTest + 46/46 pytest 全过） | `d250c36` |
| 2026-11-23 | PC Vision (默认纯净视频窗口) | 将 [vision_extractor.py](platform/pc/vision_extractor.py) 的“打开视频窗口”与“绘制调试叠加层”解耦：不传 `--debug` 默认直接打开无遮挡纯净原画视频窗口（窗口标题栏实时展示 `CLEAN/DEBUG` 与 `AUTO:ON/PAUSED` 状态，全部快捷键均生效，按 `d` 可随时热切换调试叠加层，`p` 键纯净态仍同时保存原始+叠加图），新增 `--headless` / `--no-window` 供纯后台无窗口挂机（12/12 CTest + 46/46 pytest 全过） | `a35791b` |
| 2026-11-23 | PC Vision & Menu (全色 NPC 解锁对话与道场隔离) | 修复低等级战后解锁高等级时 NPC 战后对话框卡死（复现自实机截图 `snap_20261123_174030/174052_raw.png`「丹尼」品红名气泡）并顺带根治道场列表/员工弹窗虚假 `TURN_HAND` 隐患：（1）`menu_detector.py` 的 `_detect_npc_dialog` 改为全色相通用高亮人名检测（覆盖黄/品红/青/绿/紫/白等全部 NPC 专属色，505 张实机原图 13/13 对话全中、0/492 误报），并在道场无 `(B)` 分支同步兼检 `(A) OK` 奖励弹窗；（2）`session_automator.py` 在 `CONTINUE_DIALOG` 确认「取消」后保持 `_post_battle_pending=True` 直至到达 `NPC_LEVEL_SELECT`/`NPC_LIST`，无缝推进战后多页解锁对话与潜在未知解锁弹窗兜底；（3）`vision_extractor.py`、`should_session_own_tick()` 与 `SessionAutomator.step()` 将 `DOJO_LOBBY_SCREENS` 置于最高优先级并屏蔽道场背景墙诱发的虚假 `TURN_HAND`，防止卡死菜单控制权或误触发 AI/录制；同步更新 `Doc/V2_02`、`Doc/V2_04` 与回归单测（12/12 CTest + 47/47 pytest 全过） | `0af70cb` |
| 2026-11-23 | C99 AI V2.3 战术升级（10 局 Lv.3 败局复盘改进） | 基于 10 局实机 Lv.3（丹尼 / 双子桥 `auto_18x17_246c_fe56a7`）失败对局（100% 视觉/FSM 零误差，确认开局双大牌被误重抽、单侧假角落封口与封盘后院负分惩罚、大牌前线对撞吃亏及终局 Beam 偏窄 4 大根因）升级纯 C99 引擎并经 1,704 局留一法消融与 3,456 局双盲测试严格验证：（1）**距离差值加权 Voronoi + 4:2 封口比（`tt_voronoi_cell_score`）**：`clamp(de - dm, -2, +2)` 区分深领先与脆弱 1 格领先，抑制单翼假封口（`+2`）压倒抢占中桥（`+4`）；（2）**分阶段领地守恒与回合容量上限（`TT_EXCL_CELLS_PER_TURN = 9`）**：对可涂容量外后院截断并按剩余回合触发及时填后院，且全盘封死后（`!has_contested_empty`）计入已占领格实现 100% 领地守恒（消除后院填涂负分惩罚）；（3）**超大牌前线撞牌去贪心**：对 `>=12` 格常规落子剥离 `de == 1` 接触格的 `w_big_card` 奖励；（4）**Stage 1 前线专池（`TT_FRONT_POOL_K = 4`, `pool = 36`, `slot_top_k = 4`）** 与 **终局 2-Ply 扩束（Turn 2 宽 16、Turn 3 宽 12）**；（5）**双 12+ 大牌开手保底换牌**：保留 `40` 格标准门槛同时不再弃掉 `[15,12,6,5]`/`[14,13,8,2]`/`[13,12,8,3]` 等双大牌起手（10 局实机开手保留率 `1/10 -> 5/10`）；同步重标定权重至 `core/tableturf_ai.c`、`core/default_weights.h` 与 `tuned_weights.json`（`S0.w_territory=60, S1.w_territory=35, S0.w_frontier=50, S0.w_big_card=135, S1.p_sp_unit=580`）；在全新 3,456 局完全未见盲测种子（`1100000+` & `1300000+`）上全面领先冻结 V2.2 DLL（总胜率 **`62.6% (+4.15)`** vs V2.2 `61.0% (+3.51)`；真实双子桥用户卡组 vs 丹尼卡组从 `71.0% (+7.49)` 升至 **`75.7% (+8.73)`**，+4.7% WR；6 图卡组 `68.8% -> 70.4%`；对冻结 V2.1 综合 **`65.5% (+5.56)`**、双子桥 **`80.9% (+12.02)`**），实机 120 回合均耗 **`2.13 ms/turn`**（对比 V2.2 `2.00 ms`），新增 C99 单测 `test_v23_margin_voronoi_capacity_clash_and_mulligan`（13/13 CTest + 47/47 pytest 全过） | `a286380` |
| 2026-11-24 | AI Architecture & Docs (M5.1) | 复盘 `debug_output/matches/` 13 局实机败局与 V2.3 后续 4 局数据包，编写 [V2_05_AI决策引擎高胜率演进方案.md](Doc/V2_05_AI决策引擎高胜率演进方案.md)（L1→L2→L3-NNUE/PC→L4 路线与 CCMRAM 预算），更新 [V2_01](Doc/V2_01_系统总体架构与跨平台解耦规范.md) §3.2 复用 `deck_info` 偏移 16 为 `enemy_sp`（向后兼容 1016B 协议）并立项 Milestone 5 | `1fce230` |
| 2026-11-24 | C99 AI V2.4 (L1) & Deck Tracker | 完成 Milestone 5.2（L1）：（1）`core/tableturf_types.h` 与 `protocol.py`/`py_bridge.py` 同步扩展 `DeckSummary.enemy_sp` 及 `w_mobility`/`w_adversarial`/`p_sp_waste` 权重；（2）`core/tableturf_ai.c` 修复 Turn 4..2 Pass-Into-SP 漏洞（`224227` T2 `mySP=5` 全卡死成功改选 `PASS S2` 转 T1 5-SP 压哨大招）、新增手牌机动性/防余牌 `nm=0` 卡死/紧凑 $2\times 2$ 空地保护与中盘低效大招 `p_sp_waste` 惩罚；（3）新增 `platform/pc/vision/deck_tracker.py`（单局自学习 15 张卡组 + 敌方 SP 实时追踪）并接入 `vision_extractor.py`、`debug_overlay.py` 与 `tuner_sim.py`（含 `LegacyV23CoreBridge` 跨 DLL 对战器）；未调参基线对冻结 V2.3 DLL 144 局盲测即达 `51.7% (+0.35)`、单回合均值 `2.15 ms`，14/14 CTest + 48/48 pytest 全过 | `1cfc758` |
| 2026-11-24 | C99 AI V2.5 (L2) & 权重标定 | 完成 Milestone 5.3（L2）：（1）在 `core/tableturf_ai.c` 实现纯 C99 零 `malloc` 同时出牌对抗矩阵（ROM 内置 5 类典型敌方牌型旋转模板、对 Stage 2 全部入束候选无偏结算碰撞/敌方大招吞噬/直接触发未激活 SP 与已激活 `ENEMY_SPECIAL` 两格邻域暴露风险）与 T3..T1 静态内存多回合终局求解器 `tt_endgame_dfs`（3 层 DFS 按剩余手牌槽位展开精确次序 + SP 演进 + Turn 3..2 战略 Pass，Turn 4 保留完整启发式 2-Ply Beam 避免忽视未见抽牌）；经消融剔除负收益 $2\times 2$ 碎化罚分并修复部分候选评分选择偏差；（2）通过 8 核 12 代进化训练完成全 18 维分阶段权重标定并同步固化至 `core/tableturf_ai.c`、`core/default_weights.h` 与 `platform/pc/configs/tuned_weights.json`；（3）实测 C99 `tableturf_ai.c.obj` `.bss = 20,512 B`（`20.03 KB`，占 STM32F407 64 KB CCMRAM `31.3%`）；在 360 局全新未见跨 DLL 盲测（`seed=4500000`）中对冻结 V2.3 取得 **`54.03% (+0.71)`**，504 局基准中对 Switch 1-Ply Lv.3 NPC 由 V2.3 的 `57.4%` 升至 **`59.5% (+2.71)`**（其中 `NPC_Lv3_Nuke +5.5%`、`NPC_Lv3_Rush +3.4%`），48 局镜像对称性严格 **`0.500 (+0.00)`**，46 回合实机败局包带 `MatchDeckTracker` 回放平均耗时 **`2.06 ms/turn`**（峰值 `7.16 ms`）；新增 C99 单测 Test 15（15/15 CTest + 48/48 pytest 全过） | `9a57d36` |
| 2026-11-24 | C99 AI V3.0 (L3-NNUE 基础设施) | 完成 Milestone 5.4 第一阶段基础设施：新增 STM32F407 Flash 量化推理核 `core/tableturf_nnue.h/.c` 与权重头 `core/nnue_weights.h`，扩展 `AI_StageWeights_t.w_nnue` / `AI_ScoreBreakdown_t.nnue_score`，在 `core/tableturf_ai.c` 实现 64 维地图无关 / 180° 镜像对称特征提取 `tt_nnue_extract_features_internal` 并接入 Stage 2 同时对抗与终局 Pass；同步 `py_bridge.py`、`debug_overlay.py`（`nn=` 显示）与 `tuner_sim.py`（`LegacyV25CoreBridge`），新增 CTest Test 16 与 pytest NNUE 对称性单测（16/16 CTest + 49/49 pytest 全过） | `d4192b2` |
| 2026-11-24 | C99 AI V3.0 (L3-NNUE 训练与盲测验收) | 完成 Milestone 5.4 全部训练、对齐、校准与盲测验收：（1）将 L3-NNUE 升级为 `64→96→48→3` 相位混合（`11,484 B` ROM、`0 B` BSS，C99↔Python STE 比特级校验 `max_abs_diff = 0`），剔除 Stage 1.5 单边状态偏差并在 Stage 2（`eff_beam = 12`、`slot_diverse` 四槽位保底入束）及 Root Pass 敌方威胁矩阵下严格无偏评估；（2）新建纯 NumPy 自博弈与 STE QAT 训练器 [nnue_trainer.py](platform/pc/nnue_trainer.py)，采用 85% 对称卡组 + 槽位反事实探索 + 严格落子后 `valid=False` 同时局面录制，累计 3 代 **`24,013` 局 / `529,048` 局面**（含实机录像状态转移动）训练并同步 `w_nnue=(300,350,50)` 至 `core/tableturf_ai.c`、`core/default_weights.h` 与 `tuned_weights.json`（Turn-12→11 反事实 `play_15c=-40 CP >> play_9c=-465 CP >> play_2c=-892 CP`）；（3）审计 `size`: `tableturf_nnue.c.obj text=12,556 B, bss=0 B`，`tableturf_ai.c.obj bss=20,832 B`；500 局盲测胜冻结 V2.5 **`58.20% (+2.53)`**（全 6 图全胜，实机新图 `auto_16x16` **`61.00% (+3.02)`**），504 局同种子基准对 Switch 1-Ply Lv.3 NPCs **`71.3% (+6.89)`**（对比 V2.5 `61.6%` 提升 `+9.7%`）、对 2-Ply Masters **`71.5% (+4.90)`**（对比 V2.5 `51.6%` 提升 `+19.9%`），48 局对称性 **`0.500 (+0.00)`**，46 回合实机延迟 **`3.15 ms/turn`**（峰值 `8.34 ms`），16/16 CTest + 50/50 pytest 全过 | `2779f72` |
| 2026-11-25 | Vision & C99 FSM (四层防误识别与拒手自愈加固) | 基于实机截图 `snap_20261125_075431` / `075439` 定位回合结算黄光球误触发 `TURN_HAND` 污染 `prev_turn_board[12,9]=MY_NORMAL` 诱发非法大招死循环与单帧 OCR 导致 `enemy_sp` 漂移问题，完成 4 层协同加固：（1）`config.py` 与全部 6 份地图配置收紧乌贼光标阈值至 `(30,160,190)` / `130 px`，`hand_detector.py` 新增 `is_turn_hand_panel_active()` 联合守卫 `TURN_HAND`；（2）`board_detector.py` 新增非火焰高置信特殊格 12 帧自愈（绕过受污染 `prev_turn_board` 与配额耗尽）、`post_tb_new_tiles` 同回合防污染、回合防抖写冻结与 `pending_special_latch` 防闪烁；（3）`core/tableturf_fsm.h/.c` 与 `py_bridge.py` 新增同回合 8 条拒手黑名单、`Tableturf_FSM_NotifyMoveRejected()`、SP 双向切换确认与全拒手 `PASS` 兜底，`hand_detector.py` + `vision_extractor.py` 接入 3 帧红底拒手横幅快撤；（4）`hand_detector.py` 新增左上角敌方青色 SP 槽直读 `detect_enemy_sp()`，配合 `MatchDeckTracker(turn_debounce_frames=3)` 防单帧漂移；同步更新 `Doc/V2_02`、`Doc/V2_04`、`Doc/V2_05`（17/17 CTest + 52/52 pytest 全过，实机 `075431` 12 帧自愈与禁选非法 `(6,6)` 回归验证通过） | — |
| 2026-11-25 | C99 AI V3.1 (实战败局复盘升级与重卡对称合练) | 基于 15 局近期实机败局/平局（`match_20261124_204247`~`20261125_085035`，180 回合）完成 C99 五项改进与 NNUE 增量重训：（1）`tableturf_ai.c` 堵住 `p_sp_waste` `sp_gained==1` 微卡大招漏洞并守护 `my_sp+1` 处 ≥8c 终结技，为同口袋不耗 SP 出 ≥10c 最大手牌增设 `big_div=3` 豁免，新增 `tt_effective_nnue_weight` T3 平滑过渡与 `threat_cnt==0` 对称 NNUE 兜底，收紧双大牌重抽门槛至 `total_cells >= 36`；（2）`tuner_sim.py` 与 `nnue_trainer.py` 加入 148 格实机 `titan_heavy` 卡组及 35% 纯对称重卡采样、`LegacyV30CoreBridge`（19 维 V3.0 ABI）与 `run_midgame_hoarding_check()`，合并 V3.0 3 代 + Gen-3 共 **`32,041` 局（`706,220` 局面）** 训练 `core/nnue_weights.h` 并标定固化 `w_nnue=(240,350,50)` 至 `tableturf_ai.c` / `default_weights.h` / `tuned_weights.json`（`verify-parity max_abs_diff = 0`，`tableturf_nnue.c.obj` 权重 `11,484 B` / `0 B` BSS、`tableturf_ai.c.obj bss = 20,832 B`）；（3）对冻结 V3.0 500 局标准盲测 **`51.10%`**、200 局 `titan_heavy` 盲测 **`51.25% (+0.77)`**，504 局对 Switch 1-Ply Lv.3 NPCs **`72.5% (+6.63)`**（对比 V3.0 `71.3%` 再增 `+1.2%`），15 局实机回放均耗 **`4.36 ms`**（峰值 `10.67 ms`，`223804 T5/T4` 均改出 `17c`、`212912`/`213413` 改判重抽），48 局对称 **`0.500 (+0.00)`**，18/18 CTest + 52/52 pytest 全过 | `9e6a54e` |
| 2026-11-26 | Deck Optimization (全 15 图与通用卡组寻优) | 整合 `Leanny/splat3` v12.0.0（266 卡 / 30 NPC / 31 预设卡组）与 `TableturfBattleApp` 全 15 官方对称棋盘构建 [tableturf_db.py](platform/pc/tableturf_db.py) 与离线库 [tableturf_official_db.json](platform/pc/configs/tableturf_official_db.json)，向后兼容扩展 [tuner_sim.py](platform/pc/tuner_sim.py) 支持任意 `initial_board` 与真实官方卡组对局；实现 12 核 V3.1 闭环卡组优化器 [deck_optimizer.py](platform/pc/deck_optimizer.py)（全图联合进化 + 迁移学习分图精调 + 80 局高样本独立确认门控 + Fresh 卡无重复平替）导出 [optimal_decks.json](platform/pc/configs/optimal_decks.json) 与 [Doc/V2_06](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md)；在全新未见 `seed=9900000+` 7,200 局盲测中：通用卡组（153 格、55 SP、仅 3 Fresh）全图均胜率从重卡 `71.39%` 跃升至 **`84.17%`**（对 Lv.3 NPC **`92.12%`**，最弱图下限 `43.75% -> 70.00%`），分图专精达 **`85.25%`**（对 Lv.3 NPC **`93.62%`**，`SmallSquare 43.8% -> 77.9%` / `WDiamond 77.5% -> 83.8%` / `CenterHole 80.8% -> 91.2%`）；新增 [test_deck_optimizer.py](tests/test_deck_optimizer.py)，18/18 CTest + 56/56 pytest 全过 | — |
| 2026-11-26 | C99 AI V3.2 (紧凑盘面引擎 & Gen1 15图NNUE) | 升级至 V3.2 紧凑盘面引擎并完成 15 图 Gen1 L3-NNUE 重训：（1）`core/tableturf_ai.c` 新增 `tt_is_compact_board`（`64..145c` 紧凑检测）、紧凑换牌规则、早切 Stage 1 过渡与 NNUE 缩放，统一 `tt_score_pass_discard_card` 共享打分并修复 T3..T1 终局 Pass/SP 纪律，新增第 6 敌方 `5c/2sp` 威胁模板；（2）基于全 15 官方图重训 Gen1 L3-NNUE（`15,200` 局）并将默认权重更新至 `w_nnue=(400, 460, 50)`，同步写入 `core/tableturf_ai.c`、`core/default_weights.h` 与 `platform/pc/configs/tuned_weights.json`；未见种子 A/B 较 2-Ply Marigold 提升 **`+11.2%`**，19/19 CTest + 66/66 pytest 全过 | `998077f` |
| 2026-11-26 | Deck Optimization (V3.2 SmallSquare 专精重优) | 在 V3.2 引擎下重优 `SmallSquare` 紧凑图卡组：`deck_optimizer.py` 升级 `<=145c` 先验与 1-Ply/2-Ply/V3.2 Marigold & Fred 对手池，输出 99 格 0-Fresh 专精卡组 `[3,6,16,35,56,57,61,64,120,128,135,182,187,214,258]`（全 `<=4×4/3×5` 且全带特殊格）；1,200 局未见种子盲测胜率达 **`85.00%`**（较旧 134c `Deck #7` `+26.3%`、较实机 140c `+33.3%`，强迫让过降至 **`0.09/g`**），同步更新 `optimal_decks.json` 与 `Doc/V2_06`（19/19 CTest + 66/66 pytest 全过） | `c27c6d8` |
| 2026-11-27 | Web Studio (`platform/browser/`) | 新增零额外依赖网页版监视与策略热控制中心 `platform/browser/`（`server.py` stdlib `ThreadingHTTPServer` + MJPEG + SSE、`web_runtime.py` 线程安全指令队列、`web_config.py` 持久化配置校验、`start_web.bat` 与现代化离线深色前端 `static/`），并在 `SessionAutomator` / `TableturfCoreFSM` 新增 `update_config()`、`reset_counters()`、`get_web_status()` 与 `set_timing()` 支持运行中随时热修改对战模式、17 名 NPC 列表/单选、难度等级、总/阶段局数目标、`+5/+10` 快捷加场及 15 图专精卡组；新增 `tests/test_browser_server.py` 4 项单测与端到端流式/热更验证（70/70 pytest 全过 + 浏览器实测零报错通过） | `013509b` |
| 2026-11-27 | Deck Optimization (V3.2 Rectangle 镜像 & WDiamond) | 扩充 `deck_optimizer.py` 支持 100% 镜像对手、严格 `max_no_sp<=2` 上限与缺卡过滤：输出 `Rectangle` 零缺卡抗镜像专精版 `153c`（1,200 局盲测 **`82.21%`**，对模仿水母镜像 2P `+3.7%`）并验证 `WDiamond` 170c 与 `#264->#265->#95` 阶梯合成路径；刷新 7,200 局全图盲测结果（分图专精 **`84.44%`** / 通用 **`81.61%`**）并同步 `optimal_decks.json` 与 `Doc/V2_06` | `9fb9f4f` |
| 2026-11-27 | PC Vision & Web (全 30 官方 NPC 与名称识别加固) | 扩充至全 30 名官方 v1200 NPC 并根治名称/结算识别异常：（1）`stage_catalog.py` 新增 `npc_aliases()` / `resolve_npc_query()` / `official_npc_catalog()` 统一 1..30 官方顺序、别名映射与游戏内展示覆盖（`Mother -> 员工`），修正 `npc_templates.json` `竹英雄 -> 竹荚雄`（保留别名）并重排 17 模板索引对齐官方 1..30 顺序，同步更新 `session_automator.py`（全 30 NPC 解析与严格规范名匹配，消除 `武器子`/`豆豆武器子` 与 `评审`/`小评审` 子串误撞）及 `platform/browser/` 30-NPC 选择与提示；（2）重建 `npc_char_glyphs.json` v2（54 个 `32×32` 抗锯齿灰度字模），`result_npc_recognizer.py` 改为连续中性亮度提取 `extract_banner_gray()`、收紧 ROI + 横向聚类（`max_cluster_gap=10`）+ 居中筛选 + 边缘彩带碎点剥离（`<22×22, gap>=2`）、新增道场倾斜横幅识别（`-4.5°`/`+1.4°`）与多帧加权 `ResultNpcVoter` 并接入 `vision_extractor.py` 及 `web_runtime.py`；（3）`menu_detector.py` 模板匹配升级为前景水平并集跨度 NCC + 宽度比守卫并接入 30-NPC 字模兜底，`winrate_stats.py` 支持 `REMATCH` 推算 NPC 继承与新鲜铭牌覆写；39/39 实机 `RESULT_SCORE` 截图（含场地约束与无约束）全中，71/71 `pytest` 全过 | `ea01159` |
| 2026-11-28 | Web Studio UI & Stream Polish | 修复网页端 4 项界面与视频流体验问题：（1）`styles.css` 与 `app.js` 将 `#tileHandStrip` 手牌区改为 2×2 等宽网格并强制 `white-space: nowrap`，根治多格数卡牌（如 `15格·5SP` / `18格·6SP`）换行不齐；（2）全局基础字号由 `13px` 放大至 `14.5px`，放宽主工作区至 `1860px` 并为 4 张状态卡与局数配额盒增加等高拉伸对齐及 `<=1360px` 2×2 响应式适配；（3）移除无效 `#streamQualitySelect` 分辨率下拉框，`server.py` 与 `web_runtime.py` 支持 `/api/stream` 无重连动态跟随 `debug_overlay` 切换、首帧等待放宽至 `6.0s` 并将 JPEG 缩放/编码移出帧锁；（4）`test_browser_server.py` 新增动态流切换集成检查（71/71 pytest 全过 + 实机 `TURN_HAND`/`TURN_BOARD` 帧浏览器实测 0 报错） | `2fa39d6` |
| 2026-11-28 | PC Menu & Session (30-NPC 列表循环与末项防卡死) | 修复扩充至 30 名官方 NPC 后 `NPC_LIST` 末尾卡死与循环导航失效的 4 项根因：（1）`stage_catalog.py` 新增 `npc_by_catalog_index()` / `npc_catalog_index()`，`session_automator.py` 的 `parse_npc_spec()` 将官方 `1..30` 序号直接绑定规范显示名（`NpcTarget(index, name)`），根治未全解锁（行数 `< 30`）时行号漂移与末尾 `TO_INDEX` 反复截断重打最后一名 NPC；（2）`menu_detector.py` 新增 `panel_header_top_diff()`，`SessionAutomator._step_npc_list()` 联合全卡差分 `>= 2.0`、顶部人名区 Top-16 差分 `>= 18.0` 与识别名变化三重步进确认，消除相邻相似卡片（如 `新手水母→悠闲水母`、`饭田→水田`）触发重试双跳与误判触底；（3）`FIND_NAME` 改用官方序号方向引导 + 置顶全量复扫（含 250ms 铭牌稳定宽限与全空铭牌时位置索引回退），并新增 `_skip_unavailable_target()`、越界跳过、`TO_TOP` 置顶回绕重校准、整圈零可用 NPC 自动暂停保护及未确认首局切换前清零阶段计数；（4）同步更新网页/CLI 提示、`Doc/V2_02`、`Doc/V2_04` 及 `tests/test_menu_and_session.py` 3 项回归测试（74/74 pytest 全过） | — |
| 2026-11-29 | Deck Optimization (V3.2 Square & Cross 专精) | 在 `deck_optimizer.py` 新增 `Square` / `Cross` 对手分布并完成 V3.2 重寻优：产出零缺 Fresh 的 `Square 154c`（1,200 局盲测 **`88.67%`**，对高压 `Coco V3.2` 暴涨 `+12.0%`）及 `Cross` 0 碎片 `Cr_Owned38_0b`（**`86.29%`**，对 `Judd V3.2` `+9.3%`）与满配 `UnivOpt` 天花板（**`88.67%`**），同步导出 `optimal_decks.json` 与 `Doc/V2_06` | `f76abf7` |
| 2026-11-29 | Web Studio Runtime Controls & Hot Toggle | 修复运行与硬件参数区无法稳定勾选及闭环组件热启停问题：（1）`index.html` 与 `app.js` 新增独立 `runtimeDraft` / `runtimeDirty` / `weightsDirty` 状态及 `#runtimeDirtyBadge` 同步标牌，拆分 `pickSessionConfig()` / `pickRuntimeConfig()` 与 `syncRuntimeDraftToUi()`，为 `#advSaveLosses` 等 4 项开关与数值框绑定 `change`/`input` 监听，防止 0.2s SSE 状态推送在提交前冲掉未应用勾选且切换 `debug_overlay` 互不干扰；（2）`web_runtime.py` 支持 `hot_update_runtime()` 在运行中动态创建或关闭 `MatchAutoRecorder` 与 `MapAutoDetector`，并在 `_worker_loop` 每帧刷新 `ctx["match_recorder"]` 及退出时安全回收，`reload_weights()` 同步返回最新 `state`；（3）`test_browser_server.py` 新增 `test_web_runtime_hot_toggle_recorder_and_auto_map`（75/75 pytest 全过 + 实机 SSE 运行中浏览器验证 0 报错） | `f909987` |
| 2026-11-30 | AI Roadmap & Multi-Agent Spec (M6 立项) | 汇总截至 `2026-11-30` 的 `528` 局 Lv.3 实机战绩（`473W-52L-3D = 89.6%`，含 `新手水母 100.0%`、`武器子 97.1%`、`小葵 76.7%`、`椰子蟹先生 70.0%`）与 `debug_output/matches/` 败局数据包复盘（11/29 31 局深剖中 `90.3%` 败局遭遇全手 `nm==0` 卡死、`47/48` 次 Pass 源自 `nm==0`），编写 [V2_07_V4全场景高胜率与廉价嵌入式演进规划.md](Doc/V2_07_V4全场景高胜率与廉价嵌入式演进规划.md) 并在本文档立项 Milestone 6 | — |
| 2026-12-01 | AI Roadmap Finalization (M6 评审定稿 & V3.2 补录) | 更新截至 `2026-12-01T09:37:27` 的 `751` 局 Lv.3 基线（`674W-72L-5D = 89.7%`）并吸纳多 Agent 第二轮评审，定稿 [V2_07_V4全场景高胜率与廉价嵌入式演进规划.md](Doc/V2_07_V4全场景高胜率与廉价嵌入式演进规划.md) 与 Milestone 6：（1）补齐并固化 V3.2（`998077f` 等）历史记录；（2）修正 1-Ply 对抗已存在但模板失真、266 卡仅含 0/1 特殊格（247 张 1 格 + 19 张 0 格，40 B/旋）等内部矛盾；（3）确立硬统计门控（离线 `N >= 1,000` 局 95% Wilson CI 下界 `> 50%` / SPRT、Phase 0 靶向换卡 `>= 50~60` 局 A/B、Phase 4 重点合并池 `>= 300~360` 局双样本比例检验 `p < 0.01`）；（4）Phase 1 仅留 3 项可开关 `feature_flags` 特性并强制 LOO 消融，移出手工 4 类地图路由至独立实验项；补充 266 卡唯一反查、敌方差分 `match_count==1` 保守消牌与 `default_weights.h`/`card_catalog_rom.h` 单一真相源契约；（5）明确 Phase 2 `RunRolloutBatch` 可重入 `TT_RolloutScratch_t` 契约使 PC 外层并发可直接上实机，并将 Phase 3 位棋盘重新定位为“廉价 MCU 与大规模自博弈加速前置项（可与 Phase 4 互换）” | — |
| 2026-12-01 | PC Recorder & Web Studio (M6 Phase 0 轻量化录包) | 完成 Milestone 6 Phase 0 第 1 项录包改造：（1）`vision/match_recorder.py` 新增 `auto_save_wins` 胜局轻量归档（仅写 `packets.bin`、`events.log` 与 `meta.json`，跳过 `keyframes/` PNG 且在 `POST_MATCH`/换局/`close()` 期间严禁泄漏写入，支持手动 `[s]` 升级全量且不降级已有手动全量包），同时将 `DRAW`（平局）统一归入 `auto_save_losses` 与 `LOSE` 相同的完整归档方案（含 `keyframes/` 与 `result_draw_*.png`），并在 `meta.json` 新增 `archive_mode`、`has_keyframes` 与兜底 `deck_slot`/`deck_name`；（2）`vision_extractor.py` 新增 `--save-wins` 与 `--save-all`、`build_arg_parser()`/`resolve_recorder_flags()`，`debug_overlay.py` 扩展 `[auto-all]`/`[auto-L/D]`/`[auto-win]` 与 `WIN LITE`/`DRAW SAVED` 状态胶囊；（3）`platform/browser/` 同步新增 `WebRuntimeConfig.save_wins`、运行时动态热开关、`server.py` `--save-wins`/`--save-all` 入口及前端「自动保存败局/平局（含截图）」与「自动轻量保存胜局（无 PNG）」复选框；（4）更新 `Doc/V2_07`、`Doc/V2_04` 与单测（`76/76 pytest` 全过） | — |
| 2026-12-01 | C99 AI V3.3 & Context (M6 Phase 1) | 完成 Milestone 6 Phase 1（V3.3）：（1）`export_rom_catalog.py` 生成只读 `core/card_catalog_rom.h`（266 卡 + 30 NPC，`CRC32=0x156FEA95`）与 `--check` 漂移校验，重构 `core/tableturf_ai.c` 直接 `#include "default_weights.h"` 消除双份权重；（2）冻结 `AI_MatchContext_t` / `TT_FEAT_*` / `*Ex` ABI 与 `Tableturf_FSM_SetMatchContext`，锁定 `TableturfStatePacket_t == 1016 B` 与 `tableturf_ai.c.obj` `.bss=25,312 B`；（3）实现 `TT_FEAT_REAL_ENEMY_THREATS`（官方 NPC / 镜像 / 未知路人 + `obs_*` 在线适应）与校准后的 `TT_FEAT_BILATERAL_ENDGAME`（Turn 1-3 全精度后验期望评估 75/25 融合 + Turn 1 双边概率折现），并依据 `Doc/V2_07` §5 LOO 规则将两次 `N=1,080` 证伪的 `TT_FEAT_PASSERBY_WORSTCASE`（50/50 `49.31%`, 75/25 `49.54%`）保留 opt-in 而排除出 `TT_FEAT_PHASE1_DEFAULT` (`0x3u`)；（4）打通 `deck_config.py` / `web_config.py` `deck_cards`、`deck_tracker.py` 266 卡反查 + `match_count==1` 差分消牌 + `obs_*` 画像、`session_automator.py`、`vision_extractor.py`（`--enemy-mode`）与 `web_runtime.py`；（5）验证通过：`1/1 ctest`、`80/80 pytest`、`tuner_sim.py --mode phase1-gate --pairs 540` 对比冻结 V3.2 DLL 全门控 PASS（15 图混合 `53.38%` `[50.40%, 56.34%]` `diff=+0.44` `LLR=+2.20`；15 图路人 `53.52%` `[50.54%, 56.48%]` `diff=+0.85` `LLR=+2.33`；LOO `-REAL_ENEMY_THREATS` `53.06%`、`-BILATERAL_ENDGAME` `50.14%`、`+PASSERBY_WC` `50.51%`；48 局对称 `50.00% (+0.00)`；1T 耗时 `mean=4.44 ms/turn` `p95=9.13 ms`） | — |
| 2026-12-02 | Data Analysis (M6 Phase 0 胜负对照诊断) | 新增 `platform/pc/winloss_report.py`（逐回合重建分差 / SP / numpy 合法性卡死 / Pass / 大招 / 碰撞墙，条件败率 Fisher 检验、非胜分型与回放明细），基于 V3.3 469 局（430W-32L-7D，对照 V3.2 121 局败局）产出 [V2_08](Doc/V2_08_V3.3实机胜负对照诊断报告.md)：胜负分歧自 T9 起（T6 中位 `+8` vs `-2`）；T≥3 中盘卡死非胜 69% vs 胜 27%（RR `5.0×`，但多数发生在落后之后）；T3 SP 差、碰撞墙、换牌无显著信号；前中盘崩占比 `20% → 8%`；并给出 Phase 2 辅助验收指标（T≥3 卡死率、敌方 Pass 率）与 39 局回放回归集（82/82 pytest 全过） | — |
| 2026-12-02 | C99 AI V3.4 & Rollout (M6 Phase 2) | 完成 Milestone 6 Phase 2（V3.4）可重入并发 Rollout 引擎并上线 PC 实机与 Web Studio：（1）新增 `core/tableturf_rollout_ops.h` 与 `core/tableturf_rollout.c`（`tableturf_rollout.c.obj` `.text=28,140 B` / `.bss=0 B`），扩展 `tableturf_types.h`、`tableturf_ai.h/.c`、`tableturf_fsm.h/.c`（`Tableturf_FSM_StepWithCandidates`），总 `.bss=44,832 B <= 49,152 B`、`TableturfStatePacket_t == 1016 B`；（2）确立 `ALL_NNUE_D4`（12..5 回合 Depth-4 + 精确 NNUE 叶节点估值，4..1 回合穷尽到 T1，Turn-1 精确 `fast_1ply` 权重 + 40% V3.3 贝叶斯先验锚定 + Top-12→Top-4 Successive Halving + `CVaR_20` + 跨分片零状态一致性修复）并锁定为 `TT_ROLLOUT_MODE_DEFAULT`（5）；（3）性能 Profiling（`B=1600`）：`1T=406.7 ms`、`12T=63.0 ms`、`16T=54.4 ms (p95=85.5 ms)`、`45/45` 1T==MT 位级一致性；（4）`tuner_sim.py --mode phase2-gate --pairs 540 --workers 16 --rollout-budget 1600` 全硬门控 PASS（`N=1,080`/门控，15/15 单图均正且 95% CI 下界 `> 50%`）：Gate 1 vs 冻结 V3.3 混合 **`61.94%`** `[59.01%, 64.79%]` `diff=+3.65` `LLR=+10.44`、Gate 2 vs 冻结 V3.2 混合 **`61.16%`** `[58.22%, 64.02%]` `diff=+4.39` `LLR=+9.67`、Gate 3 vs V3.3 未知 30 副路人牌组 **`63.66%`** `[60.75%, 66.47%]` `diff=+4.24` `LLR=+12.08`、Gate 4A 48 局对称 **`50.00% (+0.00)`**、Gate 4B `B=1600`/`B=2000` `45/45` 一致且 `12T mean=63.3 ms (p95=98.0 ms)`；（5）打通 `py_bridge.py` 懒加载线程池、`deck_tracker.py`、`vision_extractor.py`（`--rollout-budget` / `--rollout-threads` / `precomputed_moves`）、`debug_overlay.py` 与 `platform/browser/` 热更新及前端控件；严格 C99 0 警告、`21/21 ctest`、`85/85 pytest`、`export_rom_catalog.py --check` 及 `node --check app.js` 全通过 | — |
| 2026-12-06 | C99 AI V4.0 Bitboard (M6 Phase 3 PC 侧) | 新增 header-only [tableturf_bitboard.h](core/tableturf_bitboard.h)（`uint32` 行位图、SWAR popcount、`fit_cols`/`overlap_count`/`hits_around`）；`tableturf_rollout_ops.h` 的 `TT_SimBoard_t` 在 `tt_sim_set_cell_raw` 中增量维护 `empty/spok/adj×4` 行位图，`TT_SimCardRot_t` 预编译归一化 `row_bits[8]`，`count_legal_capped` 与 `fast_1ply` 常规/大招合法性、碰撞邻接与未点燃特殊格命中改为位运算，保持原枚举顺序与平分规则；验证：C 单测 `test_v40_phase3_bitboard_equivalence`（10 张随机盘面 × 266 张 ROM 卡 × 全旋转 × 4 模式共 `23.3M` 次锚点判定与逐格核一致，80 次同时落子后行位图与重算一致，枚举 `170→18 ms`）、新增 [rollout_bench.py](platform/pc/rollout_bench.py) 与 pytest 对冻结 `frozen_v34_core.dll` 比对（162 局面统计/计数器/满预算决策全同，故盲测胜率等同 V3.4）；单线程耗时 `budget=500/1600/2000` 均值 `131/408/510 → 66/198/246 ms`（约 2.0×，余量为 NNUE 叶节点约 30%）；`.bss 44,832→47,200 B`（工作区 `19,500→21,884 B`）；`py_bridge.find_core_library` 支持 `TT_CORE_LIB` 环境变量；22/22 C 单测、pytest 全过 | `bb8b90d` |
| 2026-12-06 | Rollout Budget Sweep (M6 Phase 3 档位标定) | `tuner_sim.py` 新增 `--mode budget-sweep`（同 DLL 仅改预算，15 图混合，`N=1,080`/组，同种子 `20261206`）：直接对抗 `B=800/2400/3200 vs B=1600` 分别 `50.97% / 50.56% / 51.34%`（95% CI 均跨 50%，`diff` 均在 `±0.5` 内）；对 `B=0`（V3.3）`B=800/1600/2400/3200` 分别 `60.05% / 58.56% / 60.83% / 61.06%`（两两差异在噪声内）。结论：`800~3200` 区间胜率平台、无提升也无下降（`B>=2400` 触发 CVaR 上限 96 亦无可见负面），PC 默认保持 `1600` 不提高；`800` 与 `1600` 等强，为 MCU 低预算档位提供依据 | — |
| 2026-12-10 | M6 Phase 4 收口（留用 V4.0 核心）+ `npc_decks` + 弱势 5 图复优 | （1）新增 [npc_calibrator.py](platform/pc/npc_calibrator.py) 与 [calibrated_npc_weights.json](platform/pc/configs/calibrated_npc_weights.json)（基于 `20261208+` 992 局无偏 Lv.3 实机对局，18 NPC `B=400` Sim-to-Real MAE `0.0465→0.0360 (-22.6%)`、Pearson `0.3368→0.5176`、Spearman `0.2343→0.4923`）；（2）[tuner_sim.py](platform/pc/tuner_sim.py) 新增 `phase4-gate`（含 `brickT3` 统计），[nnue_trainer.py](platform/pc/nnue_trainer.py) 与 [py_bridge.py](platform/pc/py_bridge.py) 接入零和教师去偏、真 decoupled AdamW（`--wd 0.16`）、`--symmetric-only`/`--aux-weight`、神经元健康与切片诊断；（3）80 维 `80→96→48→3` NNUE 经多轮消融，最优点 `Exp E (wd=0.16)` 将 `H1_dead` 从 `43/96` 降至 `16/96`、刷新验证指标（`val_all_sym BCE 0.5288→0.5264`, `Corr 0.7394→0.7454`），但在 `Gate 2A (B=0, N=1,080)` 仅 `50.93% (+0.27)`、`B=800 (N=540)` 仅 `50.37% (+0.18)` 未过门控且延迟 `+5.8%`，按规则保留冻结 64 维 `V4.0` 核心，80 维补丁与 `Exp E` 权重归档于 `debug_output/nnue_train/v41_80dim_core_archive.patch` 与 `nnue_expE_wd016.h`；（4）全链路接入可选 `npc_decks`（`npc_decks > map_decks > default_deck`、CLI `--npc-decks`、单测覆盖并修复 `WebRuntimeConfig.from_dict` 漏读问题）；（5）[deck_optimizer.py](platform/pc/deck_optimizer.py) 新增 `--mode optimize-weak5` 在 `V4.0 B=800` 下完成 5 张弱势图复优并更新本地 `map_decks.json` 与 `user_settings.json` 槽位 `#4 WDiamond`（`92.32%→98.21%`）、`#6 Cross` 低卡死版（`95.18%→95.54%`, `brT3 25.0%→11.4%`）与 `#8 Square`（`97.68%→98.93%`）（`#2 IShape`/`#7 SmallSquare` 保持不动，报告见 [V2_06](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) §7）；验证：`1/1 ctest`、`verify-parity max_abs_diff=0`、`export_rom_catalog.py --check [OK]`、全量 `pytest 93/93`、改卡后复检 `28/28` | `ebe1500` |
