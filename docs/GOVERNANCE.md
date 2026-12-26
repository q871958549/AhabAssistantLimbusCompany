# AALC 三大治理规范（设计规范 · 开发规范 · 使用规范）

本规范与 [架构与编码约定](ARCHITECTURE.md) 配套生效。所有约束优先通过 `tests/test_architecture.py`、`tests/conftest.py`、`replay_gate` 与 `./aalcctl doctor` **自动机检拦截**，拒绝空头口号。

---

## 一、设计规范（防架构腐化与职责错位）

1. **五层单向依赖（严禁反向导入）**
   - `rust/crates/`（纯计算，零桌面/进程 I/O）
   - `module/`（领域感知 `perception`、状态图导航 `navigation`、专家决策 `expert`、统一状态仓 `state_store`，可 100% 离线测试）
   - `tasks/`（单任务状态机，通过新观测确认点击到账）
   - `scripts/ops/`（薄调度编排层：只管进程、锁、预算与定时器，**禁止存放 OCR/模板识别或策略打分算法**）
   - `app/` 与 `aalcctl` / Web 控制台（只读 `StateStore` 快照与下发命令，零业务判断；保持 `app/` 与上游兼容，Linux 自治交互统一走 `aalcctl` 与本地轻量 Web 控制塔）
2. **三大单一事实源（SSOT）**
   - **页面、弹窗与高危词**：统一由 `module/navigation/page_graph.py` 定义，任何返回操作或弹窗关闭先确认当前页面。
   - **运行态与账本路径**：统一由 `module/state_store.py`（`StateStore`）解析，禁止在各模块散落硬编码路径。
   - **资源与数字 OCR**：大厅模块与体力解析统一由 `module/perception/lobby.py` 提供。
3. **巨石文件止血水位线（只减不增）**
   - `tests/test_architecture.py` 对历史巨石文件设置硬行数上限（`MONOLITH_LINE_BUDGETS`）并对反向导入设置递减上限（`MAX_LEGACY_IMPORTS`）。
   - 巨石文件新增需求必须拆入独立子模块；新建 `module/` 业务文件 ≤ `800` 行，新建 `scripts/ops/` 编排脚本 ≤ `500` 行。

---

## 二、开发规范（快推业务也不破窗）

1. **全量测试「零破窗」铁律**
   - 全仓 `.venv/bin/python -m pytest -q` 必须保持 **`0 failed`**（`rc=0`），禁止保留“已知常驻失败”。
2. **线上新坑「先录样本 → 离线单测 → 双门禁」流程**
   - 新弹窗、OCR 误读或高危卡包事故：先落最小复现用例，再改 `module/` 唯一职责模块；
   - 涉及策略权重、苦难词条或战术阈值变更，必须先通过 `.venv/bin/python -m scripts.ops.replay_gate check`（四层历史对局回放硬门禁，隔离临时文件校验，零污染线上记忆）。
3. **测试 100% 物理沙箱化**
   - `tests/conftest.py` 默认注入临时 `AALC_STATE_ROOT` 并封锁 `systemctl`、进程查杀与真实显示器连接；严禁任何测试读写宿主机真实账本或启停服务。
4. **运行目录卫生自洁**
   - `logs/ops/` 顶层严禁存放手写 `.py` 临时脚本（由 `test_architecture.py` 强制校验）；一次性排障脚本仅限放入 Git 忽略的 `scratch/`。

---

## 三、使用规范（人机协同零心智负担）

1. **统一入口 `./aalcctl` 与本地 Web 控制塔**
   - 查看全貌：`./aalcctl status` 或启动本地控制塔 `./aalcctl ui`（默认仅监听 `127.0.0.1:8765`）；
   - 模式切换：`./aalcctl mode auto`（满 100 饼自动刷牢、低于 20 饼自动切回攒饼）、`./aalcctl mode stockpile`（纯攒饼+日常）、`./aalcctl mode pause`（安全暂停并释放显存）；
   - 名册维护：`./aalcctl box list` / `./aalcctl box set <人格ID> --level 65 --uptie 4`（自动加文件锁与轮转备份）；
   - 健康巡检：`./aalcctl doctor [--clean]`（检查定时器、知识库、回放门禁并清理过期临时截图）。
2. **窗口礼让与主动桌面告警**
   - 用户手动在独立窗口游玩时，后台守护自动 `DEFER` 让路，绝不抢键鼠、绝不盲发 `ESC`、绝不关用户窗口；
   - 连续失败 ≥ 2 次、进入退避或模式自动切换时，系统通过桌面通知主动提醒，杜绝后台静默罢工。
