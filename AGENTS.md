# AALC development and operations

## Architecture and contributions
- Follow [architecture and coding rules](docs/ARCHITECTURE.md) and [design, dev & usage governance](docs/GOVERNANCE.md) for changes on `linux-support`. Keep decisions separate from input, and add a regression case before extracting behavior from a large loop.
- Run `.venv/bin/python -m pytest -q tests/test_architecture.py` for dependency changes. Remove retired exceptions in the same change. Review upstream overlap before proposing a contribution. Routine fork delivery never includes opening upstream PRs.

## Cross-client handover
- For analysis only, report evidence without edits or delivery. Honor a task-specific no-push instruction. A previous task never grants permission to publish a release.
- Before resuming, verify the branch, working tree, running job and latest cycle report. A live runner keeps ownership. Reuse its results and never start a second run from a stale handover.
- Record the goal, verified work, evidence, remaining step and restrictions in the private task checkpoint. Never include a transcript or machine-specific state in a commit.
- Apply the shared safeguards and verification steps below to every client. The local model names, context window and escalation triggers in sections 1 and 5 apply only to the local OpenCode worker.

## 1. Local worker only (Qwen4 via `cadence-local`)
Keep the local gaming window lean (`64K`) and escalate only on the triggers in section 5.
- **Status / logs / probe**: `qwen4-35b-a3b-fast`
- **Ops runs / single-file edits / tests**: `qwen4-35b-a3b`
- **Battle stall / OCR root-cause**: `qwen4-35b-a3b-think`
- **No vision loaded (`--mmproj` off)**: NEVER guess what is on screen. Run `inspect_screen.py` first.
- **Short sessions**: One task/bug per session. Launch Mirror runs detached in background and return immediately — NEVER babysit a 45–210 min loop in chat turns.

## 2. Hard Guardrails
- **NEVER** modify or commit `config.yaml` or `pyproject.toml`.
- **Autonomous Delivery (`agent-delivery-kit`)**: For authorized routine delivery, after a code or ops fix passes local verification (`ruff`, `pytest`, `cargo test`, `replay_harness`), **automatically stage only the task's files, commit (conventional commits), and `git push origin linux-support`** without asking the user to manually commit or push.
- **Push Redlines**: **NEVER** force-push; **NEVER** push to `upstream` (`KIYI671`), only to fork `origin` (`q871958549`); **NEVER** modify or commit `config.yaml`, `pyproject.toml`, `scratch/`, `logs/`, or `recordings/`.
- **Daily stamina**: use at most three Lunacy refills total per game day (26, 52, 78). Count any prior purchases. Verify the quoted price and balance, then convert stamina to modules. Never purchase a fourth refill or use boxes.
- **NEVER** click `放弃` / `Abandon` manually or blindly accept unknown modals (automated abort is restricted to `ExtremeBattle`'s `hopeless_settle` path).
- **NEVER** run `pkill -9 steam`, `steam://run/1973530`, or `steam://validate/1973530`; always use `scripts/launch_isolated_limbus.py`.
- **Module stop floor**: Stop Mirror Dungeon farming immediately when Lobby modules `< 20` (`--min-modules 20`); in closed-loop stockpile mode (`--target-modules 100 --auto-resume-mirror`), low modules hand back to `stamina_stockpile.py` and reaching `100` modules resumes `mirror_loop`.
- **VRAM coexistence**: RTX 5070 Ti (16 GiB) shares `LimbusCompany.exe + gamescope` (~2.4–3.2 GiB) with Qwen4 `gaming` preset (`64K` ctx). Stop ops runners cleanly before heavy GPU benchmarks.

## 3. Standard Ops Commands (`DISPLAY=:2`)
- **Passive Screen + Process + VRAM Probe** (safe anytime, sends zero input):
  `.venv/bin/python scripts/ops/inspect_screen.py` (or `--json` / `--image <png>`)
- **Relaunch / Auto-Login to Clean Lobby**:
  `.venv/bin/python scripts/ops/relaunch_and_login.py`
  Exit codes: `0=LOBBY_READY`, `1=LAUNCH_DETECT_TIMEOUT`, `2=MAINTENANCE_OR_OLD_CLIENT`, `3=BROKEN_CUSTOM_LANG`, `4=LOGIN_TIMEOUT`.
  If exit code is `2`, run `.venv/bin/python scripts/launch_isolated_limbus.py --ensure-updated` then retry.
- **Daily Tasks** (top up to 3 refills, auto-convert modules, 3x EXP, 3x Thread, missions+mail):
  `.venv/bin/python scripts/ops/run_daily_once.py` (idle lobby only, `--refill-only` after completed dailies, `--no-refill` for free stamina only)
- **Mirror Dungeon Cycle** (launch detached; read `logs/ops/<run>/cycle_summary.json` after exit & append summary to `.agents/mirror_marathon_log.md`):
  - Starlight farm (`< 1100` Starlight, Hard 5F, `value=30`, alternate `--team 1` / `2`):
    `nohup .venv/bin/python scripts/ops/run_mirror_cycle.py --mode farm_hard --team 1 --starlight-preset value --min-modules 20 --max-minutes 120 --out-dir logs/ops/run_next > logs/ops/run_next.log 2>&1 &`
  - Full-boost 15F push (`>= 1100` Starlight, `full_3=930`, Team 2 Bleed/Slash):
    `nohup .venv/bin/python scripts/ops/run_mirror_cycle.py --mode endless_15f --team 2 --starlight-preset full_3 --min-modules 20 --max-minutes 210 --out-dir logs/ops/run_15f > logs/ops/run_15f.log 2>&1 &`
  - Resume paused dungeon in place (only if `inspect_screen.py` confirms an active/paused Mirror run):
    `nohup .venv/bin/python scripts/ops/run_mirror_cycle.py --mode endless_15f --team 2 --starlight-preset full_3 --start-floor 10 --resume-in-place --max-minutes 210 --out-dir logs/ops/run_resume > logs/ops/run_resume.log 2>&1 &`

## 3b. Self-Improvement Loop (local Qwen4 expert growth)
Real-time battle stays deterministic; the local model only coaches between runs and picks low-frequency event options.
- **Game KB** (rebuild after each game patch): `.venv/bin/python scripts/kb/build_game_kb.py` → `~/.local/share/aalc/game_kb.sqlite` (E.G.O / gifts / theme packs / events / identities / statuses).
- **Postmortem coach** (auto-spawned after each `run_mirror_cycle.py`, disable with `--no-postmortem`): `.venv/bin/python scripts/ops/postmortem.py --run-dir logs/ops/<run> [--dry-run] [--no-apply]` → `<run>/postmortem.md` + clamped proposal (overrides in [0, 60], |delta| ≤ 15).
- **Policy gate** (proposal → replay check → new version; KPI ledger; auto-rollback when ≥2 runs per version score clearly worse): `.venv/bin/python scripts/ops/policy_gate.py status|apply-pending|record <run_dir>|evaluate|rollback [--to N]`.
- **Event advisor** (on by default, `--no-event-advisor` to disable): cached Qwen4 choice for Mirror event options, falls back to rule engine on timeout; never picks `放弃`.
- Review growth: `policy_gate.py status` + latest `logs/ops/<run>/postmortem.md`. If a bad version slips through, `policy_gate.py rollback`.

## 4. Dev, Audit & Test Commands
- Lint changed files: `.venv/bin/ruff check scripts/ops module tasks tests`
- Core regression tests: `.venv/bin/pytest tests/test_ops_handover.py tests/test_golden_replay_and_isolation.py tests/test_golden_battle_perception.py tests/test_expert_battle_evolution.py`
- Rust unit tests: `cd rust && cargo test --workspace --exclude aalc-py`
- Rebuild PyO3 extension (`module/expert/aalc_core.so`): `.venv/bin/python scripts/build_rust_core.py`
- Offline replay suite: `.venv/bin/python -m module.expert.replay_harness`
- Historical replay gate: `.venv/bin/python -m scripts.ops.replay_gate check`
- Dry-run frame overlay calibration: `.venv/bin/python -m module.expert.calibration --dryrun`
- Digest large logs before reading: `aalc-triage <log_or_dir>`

## 5. Local worker escalation (Gemini Ultra Quota Guard)
Stay 100% local unless ANY trigger fires:
1. **2 consecutive local fix/test attempts fail** on the same issue.
2. `inspect_screen.py` reports `scene: unknown` or a new UI / missing template needs visual inspection.
3. A multi-module architecture or state-machine refactor across Rust/battle/routing is required.

Before escalating, write a `<= 10`-line problem brief (symptom, exact failing test/log line, suspect symbol) and attach `logs/ops/latest_inspect.png`.

## 6. Memory Anchors
- Marathon history & current run state: `.agents/mirror_marathon_log.md`
- Architecture & regression fixes: `.agents/ADR.md`
- Cross-session KB: `timmy-kb` MCP (`kb_search`, `kb_record_note`)

## 7. Closed Loop: Ops (执行官) ↔ Analyst (分析官)
- **Every Mirror run**: Review `cycle_review.json` for the slowest battles, retries, pack choices, routes, and confirmed shop charges before continuing. Remove redundant work without treating an attempted input as a confirmed outcome.
- **Execution to Triage**: After each 15F mirror dungeon cycle completes, `执行官` (OpenCode Qwen4) gathers run summaries, metrics, and anomaly logs and hands them over to `分析官` (Antigravity).
- **Optimization to Deployment**: `分析官` investigates root causes, applies fixes, verifies regression gates (`ruff`, `pytest`, Rust/replay tests), and for authorized delivery automatically stages only its own changes, commits, and pushes to `origin linux-support`.
- **Immediate Re-use**: `执行官` pulls or immediately consumes the latest verified code on `linux-support` for the subsequent 15F run, closing the continuous marathon loop without user intervention.

