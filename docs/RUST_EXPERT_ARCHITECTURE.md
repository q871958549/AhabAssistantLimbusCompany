# AALC Rust 专家决策底座架构说明

本文档说明 AALC 从传统 `P + Enter` 模板点击脚本向 **Rust 核心大脑 + 实机 15 牢接管 + 集中战斗感知/执行闭环 + 离线回放评测台** 演进的技术架构与开发工作流。

## 1. Cargo Workspace 模块划分（[`rust/`](file:///home/timmy/Projects/AALC/rust/Cargo.toml)）

| Crate | 职责 | 关键能力 |
| :--- | :--- | :--- |
| `aalc-knowledge` | 领域类型、知识库与规则建模 | 解析 [`llc_knowledge.json`](file:///home/timmy/Projects/AALC/assets/knowledge/llc_knowledge.json)、15 牢苦难解析与非线性叠加威胁模型（[`trial.rs`](file:///home/timmy/Projects/AALC/rust/crates/aalc-knowledge/src/trial.rs)）、轨道 Playbook Schema（[`railway.rs`](file:///home/timmy/Projects/AALC/rust/crates/aalc-knowledge/src/railway.rs)） |
| `aalc-macro` | 15 层镜牢宏观规划器 | 苦难避雷（`evaluate_trial_choices`）、三阶段商店采购/合成/强化（`plan_shop_actions`）、主题卡包避险（`rank_theme_packs`）、事件抉择（`evaluate_event_choices`）、15 层路线 DAG 前瞻规划（`plan_mirror_route`） |
| `aalc-tactics` | 映射战斗与轨道战术求解器 | Beam Search 单回合最优连线（`solve_turn_with_playbook`）：速度截击救残血/混乱队友、击破混乱线收割、高血线反击换伤、广域 `attack_weight`、物理抗性克制、稀缺保留罪孽生成、E.G.O 覆盖救拼点、低理智防侵蚀、不可破坏硬币闪避保命、轨道剧本自动退回兜底 |
| `aalc-perception` | 感知归一化、批量视觉分析与离线回放 | 5 档拼点文字解析（`parse_clash_label`）、七罪色 HSV 分类（`classify_sin_rois`）、批量 RGB ROI 分析（`analyze_rgb_rois`）、HUD 数字解析与 13 场景离线回放评测引擎（`run_replay_suite`） |
| `aalc-py` | PyO3 原生扩展导出层 | 编译生成 `module/expert/aalc_core.so`，向上层 Python 提供微秒级推理与批量像素统计接口 |

## 2. Python 专家整合层（`module/expert/`）

| 模块 | 职责 | 实机接入状态 |
| :--- | :--- | :--- |
| [`module/expert/__init__.py`](file:///home/timmy/Projects/AALC/module/expert/__init__.py) | `ExpertEngine` 原生扩展门面 | 已就绪（加载 `aalc_core` + `llc_knowledge.json`） |
| [`mirror_advisor.py`](file:///home/timmy/Projects/AALC/module/expert/mirror_advisor.py) | `MirrorExpertAdvisor` 15 牢苦难账本追踪、卡包/商店/事件/路线规划与关键帧录制 | **已接入** [`mirror.py`](file:///home/timmy/Projects/AALC/tasks/mirror/mirror.py) 与 [`select_theme_pack.py`](file:///home/timmy/Projects/AALC/tasks/mirror/select_theme_pack.py)，可在“设置 -> 实验性”开关 |
| [`perception.py`](file:///home/timmy/Projects/AALC/module/expert/perception.py) | `BattleFramePerceptor`、`LiveBattleFrameExtractor`、`BattleSlotGeometry` 与 `BattleCalibrationProfile` | 已就绪（支持全自动截帧转 `BattleState` 与 JSON 标定） |
| [`actuator.py`](file:///home/timmy/Projects/AALC/module/expert/actuator.py) | `FocusedBattleActuator` 拖拽连线、长按开 E.G.O、预览二次校验与 Enter 提交 | 已就绪并完成闭环单元测试 |
| [`battle_controller.py`](file:///home/timmy/Projects/AALC/module/expert/battle_controller.py) | `FocusedBattleController` 支持已知规格及纯截图 `execute_live_frame` 感知→求解→复核→录制总控 | 已就绪（受 `experimental_rust_expert` 控制并自动兜底） |
| [`calibration.py`](file:///home/timmy/Projects/AALC/module/expert/calibration.py) | 实机截图 ROI/七罪色检查与 `--dryrun` 零输入战术连线叠加图 CLI | `python -m module.expert.calibration --dryrun` |
| [`knowledge_sync.py`](file:///home/timmy/Projects/AALC/module/expert/knowledge_sync.py) | 自动从本机游戏 `LLC_zh-CN` 抽取全量饰品、配方与卡包元数据 | CLI 一键同步 |
| [`recorder.py`](file:///home/timmy/Projects/AALC/module/expert/recorder.py) & [`replay_harness.py`](file:///home/timmy/Projects/AALC/module/expert/replay_harness.py) | 关键帧录制器与 13 场景离线回放评测台 | CLI 一键运行与测试 |

## 3. 常用命令

1. **运行 Rust 核心单元测试**：
   ```bash
   cd rust && cargo test --workspace --exclude aalc-py
   ```
2. **编译并安装原生 Python 扩展 `aalc_core`**：
   ```bash
   .venv/bin/python scripts/build_rust_core.py
   ```
3. **从游戏本机 `LLC_zh-CN` 同步更新知识库**：
   ```bash
   .venv/bin/python -m module.expert.knowledge_sync
   ```
4. **运行离线回放与高难基准测试台**：
   ```bash
   .venv/bin/python -m module.expert.replay_harness
   ```
