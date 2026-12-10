# SP3 Tableturf Bot

[简体中文](README.md) | [繁體中文](README.zh-TW.md) | [English](README.en.md) | **日本語**

『スプラトゥーン3』（Splatoon 3）「陣取大戦ナワバトラー」向けの画像認識アシスト・全自動対戦ツールです。

用途に応じて次の 2 つの運用形態ですぐに使い始められます。

- **アシスト / 観戦モード**（PC + 1080p HDMI キャプチャーボードのみ）：Switch の映像をリアルタイムで取り込み、盤面・手札・スペシャルポイント（SP）・残りターン数を認識して、純粋な C99 AI エンジンの推奨手 Top-4 とスコア内訳を画面にオーバーレイ表示します。
- **全自動周回クローズドループモード**（PC + HDMI キャプチャーボード + STM32F103 仮想コントローラー + USB-TTL シリアル変換）：画像認識に C99 クローズドループ FSM とバトル外メニュー自動化を組み合わせ、道場の NPC 選択、Lv.1〜3 難易度切り替え、ステージ／NPC ごとのデッキ選択、初手引き直し（マリガン）、通常配置・スペシャル発動、リザルトスキップ・再戦、勝率統計の永続化、リプレイ保存まで自動で実行します。

---

## 主な特徴

- **プラットフォーム非依存の純 C99 コアエンジン（[`core/`](core)）**
  - 動的メモリ確保（`malloc`）ゼロで動作し、『スプラトゥーン3』v12.0.0 準拠の全 266 カード・公式 30 NPC の読み取り専用 ROM カタログを内蔵（[`core/card_catalog_rom.h`](core/card_catalog_rom.h)）。
  - 同時手番の対戦マトリクス、T3〜T1 終盤 DFS ソルバー、Flash 量子化 `64→96→48→3` L3-NNUE 評価器（`11,484 B` ROM / `0 B` BSS）、およびビットボード高速化・リエントラント対応の Rollout 探索を統合（PC 版の既定予算は 1 ターンあたり `--rollout-budget 1600`、マルチスレッド並列対応）。
  - 実機参考戦績：V4.0 によるバイアスなし Lv.3 実機 992 戦で `916W / 66L / 10D`（勝率約 `92.3%`）を記録。
- **軽量 1080p 画像認識パイプライン（[`platform/pc/vision/`](platform/pc/vision)）**
  - OpenCV / NumPy による固定グリッドサンプリング、CIE Lab 色差判定、2値／グレースケール字形マッチングを採用しており、深層学習モデルや外部 OCR サービスは不要です。
  - スペシャルマスの炎エフェクト干渉対策、配置不可で暗転した手札の輝度正規化、同色 SP のテクスチャ差分および IoU プレビューアンカー検証を実装。
  - [`platform/pc/configs/`](platform/pc/configs) に 10 個のキャリブレーション設定（[`map_config_default.json`](platform/pc/configs/map_config_default.json) + 公式 9 ステージ設定）を同梱し、ステージ切り替え時の自動追従や未知ステージのオンライン自動抽出・キャッシュにも対応。
- **バトル外メニューの完全自動化**
  - 公式 v12.0.0 の全 30 NPC に対応（実機取得 17 種テンプレート + 54 文字 `32×32` アンチエイリアス・グレースケール字形による複数フレーム投票認識）、Lv.1〜3 難易度進行と未開放レベル時のポリシー（`climb` / `clamp` / `skip`）、試合数または勝利数（`battles` / `wins`）指定での自動停止、ランクアップ・新ステージ解放・未対面 NPC ポップアップ処理を網羅。
- **Web 監視・ライブ制御スタジオ（[`platform/browser/`](platform/browser)、普段使いに推奨）**
  - Python 標準ライブラリの `ThreadingHTTPServer`（MJPEG ライブ映像 + SSE ステータス配信）のみで構築され、追加の外部依存パッケージは不要です。
  - ブラウザ上からキャプチャーボード・シリアルポート選択、自動操縦の開始/停止、NPC リスト・レベル・試合上限・デッキ割り当て・録画設定をリアルタイムでホット変更できます。
- **低コスト STM32F103 USB HID 仮想コントローラー（[`platform/stm32f103_hid/`](platform/stm32f103_hid)）**
  - HORI ポッ拳有線コントローラー（`VID: 0x0F0D`、`PID: 0x0092`、`125 Hz` ポーリング）をエミュレートし、`STM32F103C6T6`（`32 KB Flash / 10 KB SRAM`）に最適化済み。
- **充実したオフライン研究ツール群**
  - ステージ／NPC 別デッキ上書き、勝率履歴集計、自己対戦による重みチューニング（[`tuner_sim.py`](platform/pc/tuner_sim.py)）、L3-NNUE 量子化認識学習（[`nnue_trainer.py`](platform/pc/nnue_trainer.py)）、実機 Lv.3 NPC 行動キャリブレーション（[`npc_calibrator.py`](platform/pc/npc_calibrator.py)）、デッキ進化最適化（[`deck_optimizer.py`](platform/pc/deck_optimizer.py)）を提供。

---

## システム構成とデータフロー

```mermaid
flowchart LR
    SW["Switch (1080p HDMI 出力)"] --> CAP["USB HDMI キャプチャーボード"]
    CAP --> VIS["PC 画像・メニュー認識 (OpenCV / NumPy)"]
    VIS --> CORE["純 C99 コア (AI エンジン + クローズドループ FSM)"]
    CORE -->|"USB-TTL シリアル (115200 bps)"| STM["STM32F103 (HORI Pokken USB HID)"]
    STM -->|"ドック USB ポート"| SW
    VIS <-->|"MJPEG + SSE / REST"| WEB["Web コンソール (http://127.0.0.1:8765)"]
    CORE <--> WEB
```

---

## 動作環境とハードウェア準備

### 1. ソフトウェア要件

- **OS**：主に **Windows** 上で検証済み（映像取得は `CAP_MSMF` バックエンドを使用、ワンクリック起動バッチ [`start_web.bat`](platform/browser/start_web.bat) 同梱）。[`core/`](core) の C99 エンジン自体は Windows / Linux / macOS のクロスプラットフォームに対応。
- **Python パッケージ管理**：Python `>= 3.11` および [`uv`](https://docs.astral.sh/uv/)（依存関係は [`pyproject.toml`](pyproject.toml) 参照：`numpy>=1.26.0`、`opencv-python>=4.9.0`、`pyserial>=3.5`、テスト用 `pytest>=8.0.0`）。
- **C99 ビルド環境**：C99 対応コンパイラ（Windows は MinGW64 GCC 推奨、MSVC も対応）+ CMake `>= 3.16` + Ninja。
- **STM32 ファームウェアビルド（自分でビルドする場合のみ）**：`arm-none-eabi-gcc` + CMake `>= 3.22` + Ninja。

### 2. ハードウェア一覧

| 構成品 | 対応モード | 仕様と配線 |
| :--- | :--- | :--- |
| 1080p USB HDMI キャプチャーボード | アシスト / 全自動 | `1920×1080` 映像を安定出力できるもの |
| `STM32F103C6T6` 開発ボード（または互換 F103） | 全自動のみ | 既定のリンカスクリプトは `32 KB Flash / 10 KB SRAM` 構成 |
| USB-TTL シリアル変換モジュール | 全自動のみ | `USART1` 接続：`PA9 (TX)` ↔ モジュール `RX`、`PA10 (RX)` ↔ モジュール `TX`、`GND` ↔ `GND`、通信設定 `115200 8N1` |
| USB データケーブル | 全自動のみ | STM32 の USB ポートと Switch ドックの USB ポートを接続 |

### 3. Switch とゲーム内の事前設定

1. **ゲーム内言語（必須）**：『スプラトゥーン3』の言語設定を **簡体字中国語（`简体中文`）** にしてください。内蔵の NPC 名テンプレート・字形データ・メニュー判定は簡体字中国語の 1080p UI を基準にキャリブレーションされています。
2. **テレビ出力解像度**：Switch 本体設定 → テレビ出力の解像度を **`1920×1080`** に固定し、RGB レンジは **フルレンジ（Full Range）** を推奨します。
3. **色覚サポート（カラーロック）**：盤面色の変動による誤認識を防ぐため、ゲーム内の **色覚サポート（カラーロック）** を有効にすることを推奨します（[`Doc/V2_02`](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md) 参照）。
4. **有線コントローラー通信（全自動モードのみ必須）**：Switch 本体設定 → コントローラーとセンサー → **`Proコントローラーの有線通信`** を ON にしてください。

---

## クイックスタート

### ステップ 1：リポジトリの取得と Python 依存関係のインストール

```powershell
git clone https://github.com/fengxheng/SP3_Tableturf_Bot.git
cd SP3_Tableturf_Bot
uv sync
```

### ステップ 2：C99 コアライブラリのビルドとテスト

```powershell
cmake -S platform/pc -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
uv run pytest -v
```

> [!NOTE]
> [`py_bridge.py`](platform/pc/py_bridge.py) は `build/`、`build/Release/`、`build/Debug/`、`platform/pc/build/` から `libtableturf_core.dll`（MSVC の場合は `tableturf_core.dll`、Linux は `.so`、macOS は `.dylib`）を自動探索します。任意のパスを使う場合は環境変数 `TT_CORE_LIB` を指定してください。

### ステップ 3：（任意・全自動のみ）STM32F103 ファームウェアのビルド・書き込み・確認

```powershell
cd platform/stm32f103_hid
cmake --preset Release
cmake --build --preset Release
```

成果物は `platform/stm32f103_hid/build/Release/` に生成されます（`.elf` / `.hex` / `.bin`）。シリアル ISP または ST-Link で STM32F103 に書き込んでください。

シリアル配線と Switch ドックへの USB 接続を終えたら、リポジトリルートに戻って通信とペアリングを確認します。

```powershell
# 利用可能なシリアルポートを一覧表示
uv run python platform/pc/hid_serial.py --list-ports

# STM32 の USB 状態とボタンキューを確認（COM6 は環境に合わせて置換）
uv run python platform/pc/hid_serial.py --port COM6 --status

# L+R ペアリング信号と自動 A 決定を送信（L+R のみ送る場合は --no-confirm-a を付与）
uv run python platform/pc/hid_serial.py --port COM6 --pair

# 任意：100 ステップ連打ストレステスト
uv run python platform/pc/hid_serial.py --port COM6 --stress-test 100
```

> [!TIP]
> シリアル引数の違いにご注意ください：`--hid-port` / `--hid-baud`（既定 `115200`）は STM32 仮想コントローラー制御用、`--serial` / `--baud`（既定 `921600`）は `1016 B` 状態パケットの外部転送用です。

### ステップ 4：起動方法

**Web コンソール** と **CLI ビデオウィンドウ** の 2 通りの起動方法があります。普段は Web コンソールの利用をおすすめします。

#### 方法 A：Web コンソール（推奨）

Windows の場合は [`platform/browser/start_web.bat`](platform/browser/start_web.bat) をダブルクリックするか、リポジトリルートから次を実行します。

```powershell
# 既定で http://127.0.0.1:8765 を待ち受けし、ブラウザを自動で開く
uv run python platform/browser/server.py

# 任意：キャプチャーデバイス・HID ポートを事前指定し、起動直後から取り込みと自動操縦を開始
uv run python platform/browser/server.py --port 8765 --auto-start --source UVC02 --hid-port COM6 --auto
```

主なオプション：
- `--host`（既定 `127.0.0.1`）、`--port`（既定 `8765`）
- `--no-open`：起動時にブラウザを自動で開かない
- `--save-wins` / `--save-all`：勝利局の軽量保存 / 敗北・引き分けの全量保存＋勝利局の軽量保存
- `--settings <path>`：Web 設定 JSON のパス指定（既定は `.gitignore` 対象の `platform/browser/user_settings.json` に永続化）

#### 方法 B：CLI デスクトップウィンドウ（[`vision_extractor.py`](platform/pc/vision_extractor.py)）

まず利用可能なキャプチャーデバイス名を確認します（`--source` を省略すると起動時に対話形式で選択できます）。

```powershell
uv run python platform/pc/vision_extractor.py --list-devices
```

**1. アシスト / 観戦モード**

```powershell
# 既定ではクリーンなゲーム映像のみ表示（ウィンドウ内で d キーを押すとデバッグオーバーレイを即時切替）
uv run python platform/pc/vision_extractor.py --source UVC02

# 起動時からデバッグオーバーレイ + C99 AI Top-4 推奨手を表示
uv run python platform/pc/vision_extractor.py --debug --ai --source UVC02
```

主な AI オプション：
- `--rollout-budget <N>`：1 ターンあたりの Rollout 予算（既定 `1600`、`0` で無効、上限 `4000`）
- `--rollout-threads <N>`：Rollout 並列スレッド数（既定 `0` で自動）
- `--weights <json>`：カスタム重み JSON の指定（ウィンドウ内で `r` キーによりホットリロード）
- `--enemy-mode auto|passerby`：対戦相手の推定モード（既定 `auto` はメニュー/引数から自動判定、未知の相手には `passerby` を指定可能）

**2. 全自動周回モード**

> [!NOTE]
> 誤操作防止のため既定では `PAUSED` 状態で起動します。映像を確認してから `SPACE` で開始してください。すぐに開始したい場合は `--auto`、ウィンドウなしで動かす場合は `--headless`（`--no-window`）を追加します。`--deck 1..32` の明示指定または `map_decks.json` の設定を推奨します。

```powershell
# 1) 現在の対戦終了後に自動再戦し、10 戦完了で再戦をキャンセルして一時停止（全試合をアーカイブ）
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --max-battles 10 --save-all

# 2) 指定 NPC（1..30 公式番号・英語名・簡体字名）に対し Lv.1 -> Lv.2 -> Lv.3 を各 3 勝ずつ攻略
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc "Aggro Jelly" --levels 1,2,3 --battles-per-stage 3 --count-mode wins

# 3) NPC を順番に自動切り替え（未対面 NPC を自動スキップし、未開放レベルは climb で解放、--loop-npcs で周回可）
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc 1 --levels 1,2,3 --battles-per-stage 3 --count-mode wins --locked-level climb

# 4) 指定した NPC リスト／範囲を巡回（例: 1,3,7 や 1-10。未開放の高難易度を飛ばすなら --locked-level skip）
uv run python platform/pc/vision_extractor.py --debug --hid-port COM6 --source UVC02 --deck 1 --npc-mode auto-switch --npc-list 1,3,7 --levels 1 --battles-per-stage 2
```

---

## ウィンドウショートカット一覧

[`vision_extractor.py`](platform/pc/vision_extractor.py) のビデオウィンドウ上で有効なキー操作です。

| キー | 機能 | 備考 |
| :--- | :--- | :--- |
| `SPACE` | 自動操縦の開始 / 一時停止（`AUTO:ON / PAUSED`） | 一時停止時に FSM をリセットし STM32 キューを消去 |
| `d` | デバッグオーバーレイの表示切替 | — |
| `l` | `L+R` ＋ 自動 `A` 決定のペアリング信号送信 | `--hid-port` 必須 |
| `c` | 緊急停止（キュー消去・FSM・メニュー状態初期化） | `--hid-port` 必須 |
| `a` / `Enter`、`b`、`x`、`y` | 対応ボタンの手動単発入力 | `--hid-port` 必須 |
| `↑` / `↓` / `←` / `→` | 十字キーの手動単発入力 | `--hid-port` 必須（Windows `waitKeyEx` キーコード対応） |
| `p` | 1080p オーバーレイ画像と生画像を保存 | `debug_output/snap_<時刻>_*.png` に保存 |
| `s` | キャッシュ中の現在試合データを永続保存 | `debug_output/matches/` に保存 |
| `t` | 現在のセッション勝率サマリーを端末に出力 | 統計機能が有効な場合 |
| `m` | 次のマップ設定へ手動切り替え | 2 つ以上のマップ設定がある場合 |
| `r` | `--weights` をホットリロードして AI を再計算 | `--ai` 有効時 |
| `q` / `ESC` | 終了 | 終了時に STM32 ボタンキューを自動クリア |

---

## デッキ設定（ステージ／NPC 別自動切り替え）

サンプルファイル [`platform/pc/configs/map_decks.example.json`](platform/pc/configs/map_decks.example.json) を `platform/pc/configs/map_decks.json` にコピーすると起動時に自動読み込みされます（`.gitignore` 対象）。`--deck-config <path>` で別パス指定、`--deck-config none` で無効化できます。

使用スロットの優先順位は **`npc_decks`（`slot > 0`） > `map_decks` > `default_deck`** です（有効範囲 `1..32`、`0` はゲーム内で現在選択中のデッキを維持）。

設定例：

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

- `map_decks` と `npc_decks` のキーは公式コード名・英語名・簡体字中国語名のみ認識します（NPC は `1..30` の公式番号やエイリアスも使用可）。
- `deck_cards` は任意項目で、スロット番号に対して `1..266` の重複なし公式カード番号 15 枚を指定します。設定しておくと、1 ターン目のまだ山札を引き切っていない段階から Rollout が自分の正確なデッキ構成を把握できます。
- コマンドライン引数での一時的な上書きも可能です：
  ```powershell
  uv run python platform/pc/vision_extractor.py --source UVC02 --map-decks SmallSquare=2,WDiamond=3 --npc-decks "Mr. Coco=10"
  ```
- 全 15 公式ステージ特化デッキと汎用最適デッキのレシピは [`Doc/V2_06`](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) および [`optimal_decks.json`](platform/pc/configs/optimal_decks.json) をご参照ください。

---

## キャリブレーション・リプレイ保存・勝率統計

### 対話式キャリブレーション

10 種類の 1080p ステージ設定が最初から同梱されており、通常はステージ変更時の自動判定と未知ステージのオンライン抽出でそのまま動作します（単一マップ固定は `--no-auto-map`）。キャプチャーボードの色味が大きくずれている場合や、グリッド座標・壁マスク・ターンテンプレートを微調整したい場合のみ以下を実行してください。

```powershell
uv run python platform/pc/calibrate.py --config platform/pc/configs/map_config_default.json
```

### 試合データの自動保存と振り返り

[`vision_extractor.py`](platform/pc/vision_extractor.py) は既定で 1 試合ごとのデータキャッシュを有効にしています（`--no-auto-record` で無効化。容量の大きい動画ファイルではなく `packets.bin`、`events.log`、`meta.json`、キーフレーム PNG のみを保存し、未保存キャッシュは次の試合開始時に自動削除されます）。

- ウィンドウ内で `s` を押す：現在の試合を `debug_output/matches/` に手動保存。
- `--save-losses`：敗北または引き分け時に完全データ（`keyframes/` PNG 含む）を自動保存。
- `--save-wins`：勝利時に軽量アーカイブ（`packets.bin`、`events.log`、`meta.json` のみ、PNG 省略）を自動保存。
- `--save-all`：`--save-losses` と `--save-wins` の両方を有効化。

### 勝率集計と勝敗診断レポート

対戦履歴は既定で `debug_output/stats/match_history.jsonl` に保存されます（`--no-stats` で無効化）。

```powershell
# 勝率サマリー表示（--by all/npc/map/deck/level/session および --export-md / --export-csv 対応）
uv run python platform/pc/winrate_stats.py --by all --latest-session

# 保存済み対戦データから勝敗・手詰まり指標を診断
uv run python platform/pc/winloss_report.py --matches-dir debug_output/matches --since 20261201_2220
```

---

## ディレクトリ構成

```text
SP3_Tableturf_Bot/
├── core/                         # プラットフォーム非依存の純 C99 コア（AI エンジン、L3-NNUE、ビットボード Rollout、FSM、ROM カタログ）
├── platform/
│   ├── browser/                  # Web 監視・ホットコントロール（ThreadingHTTPServer + MJPEG + SSE + オフライン UI）
│   ├── pc/                       # PC 画像認識、キャリブレーション、C99 ctypes ブリッジ、シリアル HID ドライバ、オフライン調整/最適化
│   │   ├── configs/              # マップキャリブレーション、NPC テンプレート/字形、ターンテンプレート、公式 DB、重み/デッキ JSON
│   │   └── vision/               # 軽量画像認識、メニュー判定、デッキトラッカー、セッション自動制御、勝率統計、レコーダー
│   └── stm32f103_hid/            # STM32F103C6T6 HORI Pokken USB HID 仮想コントローラーファームウェア
├── tests/                        # C99 単体テストおよび pytest スイート（画像/メニュー/ブリッジ/Web/デッキ最適化）
├── Doc/                          # V2_01 〜 V2_08 アーキテクチャ、画像認識、AI 進化および実機診断ドキュメント
├── TASK_PROGRESS.md              # マイルストーン計画と詳細な変更履歴
└── pyproject.toml                # Python 依存関係と pytest 設定（uv 管理）
```

---

## 開発者向けオフラインツール

<details>
<summary>展開して表示：自己対戦チューニング、NPC 行動キャリブレーション、デッキ最適化、NNUE 学習スクリプト</summary>

1. **AI ベンチマークと進化型重みチューニング（[`tuner_sim.py`](platform/pc/tuner_sim.py)）**
   ```powershell
   uv run python platform/pc/tuner_sim.py --mode bench --games 20
   uv run python platform/pc/tuner_sim.py --mode tune --generations 10 --games 12 --save-json platform/pc/configs/tuned_weights.json --export-header core/default_weights.h
   ```

2. **実機 Lv.3 NPC 行動キャリブレーション（[`npc_calibrator.py`](platform/pc/npc_calibrator.py)）**
   ```powershell
   uv run python platform/pc/npc_calibrator.py --since 20261208 --workers 16 --out platform/pc/configs/calibrated_npc_weights.json
   ```

3. **デッキ進化最適化（[`deck_optimizer.py`](platform/pc/deck_optimizer.py)）**
   ```powershell
   uv run python platform/pc/deck_optimizer.py --mode optimize-weak5 --calibrated-npc-json platform/pc/configs/calibrated_npc_weights.json --workers 16
   ```

4. **L3-NNUE 量子化認識学習と ROM カタログ整合性チェック**
   - [`nnue_trainer.py`](platform/pc/nnue_trainer.py)：純 NumPy 並列自己対戦データ生成と STE 量子化認識トレーナー（[`core/nnue_weights.h`](core/nnue_weights.h) を出力）。
   - [`export_rom_catalog.py`](platform/pc/export_rom_catalog.py)：公式 DB から読み取り専用 [`core/card_catalog_rom.h`](core/card_catalog_rom.h) を出力（`--check` で整合性検証）。

</details>

---

## トラブルシューティング

1. **共有ライブラリ `libtableturf_core` が見つからないエラーが出る**
   - `cmake -S platform/pc -B build -G Ninja` と `cmake --build build` を実行し、`build/` 配下に `libtableturf_core.dll`（または各 OS の `.so` / `.dylib`）が生成されているか確認するか、環境変数 `TT_CORE_LIB` に絶対パスを指定してください。
2. **STM32 を Switch ドックに接続してもボタン入力が反応しない**
   - Switch 本体設定で **`Proコントローラーの有線通信`** が ON か確認してください。
   - USB-TTL の TX/RX クロス接続（`PA9 TX` ↔ `RX`、`PA10 RX` ↔ `TX`、共通 `GND`）を確認してください。
   - `hid_serial.py --port COM6 --status` で通信を確認し、Switch の「持ちかた/順番を変える」画面で `--pair`（またはビデオウィンドウの `l` キー）により `L+R` ペアリングを送信してください。
3. **シリアルポートとボーレート指定の取り違え**
   - STM32 仮想コントローラーの制御には `--hid-port`（既定 `--hid-baud 115200`）を使用します。`--serial`（既定 `--baud 921600`）は `1016 B` 状態パケット送信用です。
4. **盤面の色・手札・NPC 名が正しく認識されない**
   - ゲーム内言語が **簡体字中国語（`简体中文`）** になっているか（他言語 UI では NPC 名や一部メニューを認識できません）、キャプチャー解像度が **`1920×1080`** か、およびゲーム内 **色覚サポート（カラーロック）** と Switch の **Full Range** RGB 設定が有効か確認してください。
   - キャプチャーボードの色ズレが大きい場合は [`calibrate.py`](platform/pc/calibrate.py) でカラーサンプルを再取得してください。
5. **キャプチャーデバイスが一覧に出ない／開けない**
   - OBS や PotPlayer など映像デバイスを占有している他アプリを終了してから `--list-devices` でデバイス番号・名前を確認してください（Windows では `CAP_MSMF` バックエンドを使用します）。

---

## 設計ドキュメント案内

> [!NOTE]
> `TASK_PROGRESS.md` および `Doc/V2_01` 〜 `Doc/V2_08` の設計資料は現在、簡体字中国語で記述されています。

| ドキュメント | 内容 |
| :--- | :--- |
| [`TASK_PROGRESS.md`](TASK_PROGRESS.md) | タスク計画・マイルストーン進捗・詳細な変更履歴 |
| [`Doc/V2_01`](Doc/V2_01_系统总体架构与跨平台解耦规范.md) | システム全体構成・1016B プロトコル・クロスプラットフォーム分離仕様 |
| [`Doc/V2_02`](Doc/V2_02_视觉识别标定与嵌入式迁移兼容方案.md) | 1080p 画像認識・キャリブレーション・メニュー検出設計 |
| [`Doc/V2_03`](Doc/V2_03_平台无关C99决策引擎与PC调参方案.md) | 純 C99 意思決定エンジンと PC 自己対戦チューニング仕様 |
| [`Doc/V2_04`](Doc/V2_04_跨平台闭环控制与STM32嵌入式实现规范.md) | クローズドループ制御 FSM と STM32 USB HID 実装仕様 |
| [`Doc/V2_05`](Doc/V2_05_AI决策引擎高胜率演进方案.md) | L1→L2→L3-NNUE 高勝率 AI 進化ロードマップ |
| [`Doc/V2_06`](Doc/V2_06_占地斗士全图与通用高胜率卡组优化报告.md) | 公式全 15 ステージ特化デッキおよび汎用最適デッキレポート |
| [`Doc/V2_07`](Doc/V2_07_V4全场景高胜率与廉价嵌入式演进规划.md) | V4 全シナリオ高勝率化とビットボード/Rollout・低コスト MCU 計画 |
| [`Doc/V2_08`](Doc/V2_08_V3.3实机胜负对照诊断报告.md) | 実機勝敗比較診断レポートとボトルネック分析 |

---

## ライセンス

本プロジェクトは [MIT License](LICENSE) のもとで公開されています。技術学習およびオフライン／シングルプレイ研究用途に限定してご利用ください。
