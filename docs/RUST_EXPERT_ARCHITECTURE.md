# AALC Rust 专家决策底座架构说明

本文档说明 AALC 从传统 `P + Enter` 模板点击脚本向 **Rust 核心大脑 + 离线回放评测台 + 渐进视觉/动作接入** 演进的技术架构与开发工作流。

## 1. Cargo Workspace 模块划分（[`rust/`](file:///home/timmy/Projects/AALC/rust/Cargo.toml)）

| Crate | 职责 | 关键能力 |
| :--- | :--- | :--- |
| `aalc-knowledge` | 领域类型、知识库与规则建模 | 解析 [`llc_knowledge.json`](file:///home/timmy/Projects/AALC/assets/knowledge/llc_knowledge.json)、15 牢苦难非线性威胁模型、轨道 Playbook 结构 |
| `aalc-macro` | 15 层镜牢宏观规划器 | 苦难避雷排序（`evaluate_trial_choices`）、三阶段商店采购/合成/强化规划（`plan_shop_actions`）、主题卡包避险评分（`rank_theme_packs`） |
| `aalc-tactics` | 映射战斗与轨道战术求解器 | 基于 Beam Search 的单回合最优连线求解（`solve_turn_with_playbook`）：速度截击判定、E.G.O 覆盖拼点、低理智防侵蚀门槛、不可破坏硬币闪避保命、罪孽共鸣奖励、轨道剧本自动退回兜底 |
| `aalc-perception` | 感知归一化与离线回放台 | 5 档拼点文字解析（中/英文）、不可破坏红币像素比检测、批量回放评测引擎（`run_replay_suite`） |
| `aalc-py` | PyO3 原生扩展导出层 | 编译生成 `module/expert/aalc_core.so`，向上层 Python 提供微秒级推理接口 |

## 2. 常用命令

1. **运行 Rust 核心单元测试**（排除 `extension-module` crate 的无 Python 链接限制）：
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

## 3. 后续集成建议

- **15 牢实机接入**：在 `tasks/mirror/` 的苦难选卡、商店决策与主题卡包页面中，将当前页面 OCR 识别结果组织为 JSON 传入 `ExpertEngine`（[`module/expert/__init__.py`](file:///home/timmy/Projects/AALC/module/expert/__init__.py)）。
- **映射战斗实机接入**：使用 `GameplayRecorder`（[`module/expert/recorder.py`](file:///home/timmy/Projects/AALC/module/expert/recorder.py)）采集真实战斗截图后，补齐局部 ROI/ONNX 感知器构造 `BattleState`，再用鼠标拖拽按 `TurnPlan.assignments` 执行连线与轮盘 E.G.O 覆写。
