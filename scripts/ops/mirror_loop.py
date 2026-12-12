#!/usr/bin/env python3
"""AALC 镜牢闭环协调器（执行官 ↔ 分析官，见 AGENTS.md §7）。

由 systemd user timer `aalc-mirror-loop.timer`（每 5 分钟）单 tick 驱动：

    BOOTSTRAP → STARTING → RUNNING → 一把跑完 → HANDOFF → ANALYZING → STARTING → …
                                 │                                        ↑
                                 └─ stopped_low_modules → COOLDOWN ────────┘
                                 └─ 崩溃/基建失败 → STARTING（重试，连击 3 次停摆上报）

- RUNNING 期游戏/runner 死亡：崩溃恢复（游戏经独立 scope 重启，防 Orca cgroup 连坐）
- 一把正常结束（completed/timeout/hopeless_*/forfeited）：打包证据 bundle，
  经 `orca agent send` 交分析官（antigravity 会话）分析优化
- ANALYZING 期轮询 origin/linux-support：分析官推送新提交 → fast-forward 拉取 → 开下一把
- 超时/失败 → STALLED 并通知执行官会话，等待 `proceed` / `redispatch` 人工介入

与旧看门狗（watchdog_mirror.py）的关系：本协调器接管 RUNNING 期的崩溃恢复，
启用本 timer 期间必须停用 aalc-mirror-watchdog.timer，避免双重拉起 runner。

用法:
    .venv/bin/python scripts/ops/mirror_loop.py tick      # 状态机单步（timer 入口）
    .venv/bin/python scripts/ops/mirror_loop.py status    # 查看状态
    .venv/bin/python scripts/ops/mirror_loop.py proceed   # 强制开下一把
    .venv/bin/python scripts/ops/mirror_loop.py redispatch # 重新交分析官
    .venv/bin/python scripts/ops/mirror_loop.py pause|resume
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LOOP_DIR = ROOT / "logs" / "ops" / "mirror_loop"
STATE_PATH = LOOP_DIR / "loop_state.json"
LOG_PATH = LOOP_DIR / "loop.log"
CONFIG_PATH = LOOP_DIR / "config.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import watchdog_mirror as wd  # noqa: E402  同目录复用崩溃恢复原语

from module.expert.progress_watchdog import (  # noqa: E402
    build_handoff_packet,
    check_heartbeat_staleness,
    write_handoff_packet,
)

ORCA = Path(os.environ.get("ORCA_CLI_COMMAND") or "/home/timmy/.config/orca/linux-orca-cli-shim/orca")
GIT = ["git", "-C", str(ROOT)]

RUNNER_UNIT = wd.RUNNER_UNIT
GAME_SCOPE_UNIT = wd.GAME_SCOPE_UNIT

# 一把跑完后值得交分析官复盘的结局（策略/战斗/资源运营相关）
ANALYTICAL_OUTCOMES = {
    "completed",
    "timeout",
    "hopeless_settled",
    "hopeless_forfeit_failed",
    "forfeited",
    "stuck_stale_heartbeat",
}
# 基建类结局：先重试，连击 3 次才停摆上报
INFRA_OUTCOME_PREFIXES = ("display_lost", "lobby_ocr_failed", "exception")
LOW_MODULES_OUTCOME = "stopped_low_modules"

COOLDOWN_SECONDS = 90 * 60        # 模块不足后的重试冷却
ANALYZING_TIMEOUT = 150 * 60      # 分析官超时（秒），超时停摆上报
MAX_CONSECUTIVE = 3               # 崩溃/基建连击上限
RELAUNCH_BACKOFF = wd.BACKOFF_RELAUNCH_FAIL  # 重启游戏连续失败退避（15 分钟）
FAST_FAIL_SECONDS = 300           # runner 启动后 N 秒内无 summary 死亡 => 记一次崩溃

# 杀游戏链的 cmdline 特征（脚本自身与 runner 均不含这些串，无误杀风险）
_GAME_CHAIN_TOKENS = (
    "LimbusCompany.exe",
    "gamescope --backend",
    "gamescopereaper",
    "SteamLaunch AppId=1973530",
    "xalia.exe",
    "wineserver",
    "winedevice",
)

_OCR_NOISE = ("RapidOCR", "onnxruntime")


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    sys.stderr.write(line + "\n")
    sys.stderr.flush()
    LOOP_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def load_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    LOOP_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=timeout, check=False,
    )


def _orca_json(args: list[str], timeout: int = 60):
    try:
        proc = _run([str(ORCA), *args, "--json"], timeout=timeout)
        if proc.returncode != 0:
            return None
        return json.loads(proc.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return None


def notify_executor(text: str) -> None:
    """经 orca agent send 唤醒执行官会话；失败只记日志（timer 场景无其他通道）。"""
    sid = str(load_config().get("executor_session_id") or "")
    if not sid:
        log(f"无法通知执行官（config.executor_session_id 缺失）: {text[:200]}")
        return
    proc = _run([str(ORCA), "agent", "send", f"orca_session_id:{sid}", text], timeout=60)
    log(f"notify_executor rc={proc.returncode} | {text[:120]}")


def resolve_analyst_session() -> str | None:
    """在 Orca agent 列表里严格解析分析官会话（三级路由保障，杜绝误投搬运工/财务专员）。"""
    cfg_sid = str(load_config().get("analyst_session_id") or "").strip()
    data = _orca_json(["agent", "list"])
    if not data:
        return None
    items = (data.get("result") or {}).get("agents") or []

    # Level 1: 如果配置了 analyst_session_id 且在 Orca 会话列表中有效存在，立即命中
    if cfg_sid:
        for item in items:
            sid = str(item.get("orcaSessionId") or "").strip()
            if sid == cfg_sid:
                return sid

    # Level 2: 匹配 agent=="antigravity" and kind=="chat" 且标题含「分析官」
    candidates = []
    for item in items:
        if item.get("agent") == "antigravity" and item.get("kind") == "chat":
            title = str(item.get("title") or "")
            if "分析官" in title:
                is_aalc_repo = item.get("repo") == "AALC" or "/Projects/AALC" in str(item.get("worktreeId") or "")
                updated_at = float(item.get("updatedAt") or 0.0)
                candidates.append((1 if is_aalc_repo else 0, updated_at, str(item.get("orcaSessionId") or "")))

    if candidates:
        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        return candidates[0][2]

    # Level 3: 未找到匹配项，记录警告并返回 None，严禁盲目回退到其他角色
    log("未找到标题含「分析官」或已绑定 analyst_session_id 的 Antigravity 会话，拒绝误投至其他角色会话")
    return None


def scan_game_chain_pids() -> list[int]:
    """扫描 /proc 找游戏整条链（gamescope/wine/steam-runtime 包装）。"""
    pids: list[int] = []
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        try:
            raw = (pid_dir / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        cmd = raw.decode("utf-8", errors="replace")
        if any(tok in cmd for tok in _GAME_CHAIN_TOKENS):
            pids.append(int(pid_dir.name))
    return pids


def game_in_loop_scope(game_pids: list[int]) -> bool:
    """游戏是否已落在独立 scope（aalc-game-relaunch）里；否则有 Orca 连坐风险。"""
    for pid in game_pids:
        try:
            cg = Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8")
        except OSError:
            continue
        if GAME_SCOPE_UNIT in cg:
            return True
    return False


def kill_game_chain() -> None:
    pids = [p for p in scan_game_chain_pids() if p != os.getpid()]
    if not pids:
        return
    log(f"re-home：终止游戏链 {len(pids)} 个进程")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if not [p for p in pids if Path(f"/proc/{p}").exists()]:
            break
        time.sleep(1)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def latest_summary(state: dict) -> dict | None:
    """取最近一把的 cycle_summary：优先 state.run_dir，否则扫 run_* 目录按 mtime。"""
    run_dir = state.get("run_dir")
    if run_dir:
        candidate = Path(run_dir) / "cycle_summary.json"
        if candidate.is_file():
            try:
                return json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
    best: tuple[float, dict] | None = None
    for candidate in LOOP_DIR.glob("run_*/cycle_summary.json"):
        try:
            mtime = candidate.stat().st_mtime
            summary = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if best is None or mtime > best[0]:
            best = (mtime, summary)
    return best[1] if best else None


def _filter_log_lines(path: Path, tail: int = 300) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(runner 日志缺失)"
    kept = [ln for ln in lines if not any(tok in ln for tok in _OCR_NOISE)]
    return "\n".join(kept[-tail:])


def _anomaly_lines(path: Path, limit: int = 60) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(无)"
    tokens = ("battle_stall", "hopeless", "forfeit", "display_lost", "exception",
              "TURN=", "stall", "超时", "卡死", "Error", "ERROR")
    hits = [f"L{i + 1}: {ln}" for i, ln in enumerate(lines) if any(t in ln for t in tokens)]
    return "\n".join(hits[-limit:]) if hits else "(无异常行)"


def git_head_short() -> str:
    proc = _run([*GIT, "log", "-1", "--format=%h %s"])
    return proc.stdout.strip() if proc.returncode == 0 else "(unknown)"


def _current_git_head() -> str:
    """Return short commit SHA for current HEAD or '' on error."""
    try:
        proc = _run([*GIT, "rev-parse", "--short", "HEAD"])
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except Exception:
        return ""


def package_handoff(state: dict) -> Path | None:
    """打包证据 bundle（summary + 过滤日志 + 异常行 + 截图清单 + git 上下文）。"""
    summary = latest_summary(state)
    if not summary:
        log("HANDOFF：找不到 cycle_summary，无法打包")
        return None
    run_dir = Path(state.get("run_dir") or "?")
    run_log = LOOP_DIR / f"{run_dir.name}.log"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bundle_dir = LOOP_DIR / f"handoff_{stamp}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    shots = sorted(p.name for p in run_dir.glob("*.png")) if run_dir.is_dir() else []
    git_log = _run([*GIT, "log", "-5", "--format=%h %s"]).stdout.strip()
    launch_commit = state.get("commit_at_launch")
    if not launch_commit and run_dir.is_dir():
        summary_file = run_dir / "cycle_summary.json"
        if summary_file.is_file():
            try:
                raw_s = json.loads(summary_file.read_text(encoding="utf-8"))
                launch_commit = raw_s.get("commit")
            except Exception:
                pass
    if not launch_commit:
        launch_commit = "(未记录)"
    body = (
        f"# 镜牢 15F 交接包 {stamp}\n\n"
        f"- run_dir: `{run_dir}`\n"
        f"- runner 日志: `{run_log}`\n"
        f"- 代码版本（本轮所用）: {launch_commit}\n"
        f"- 当前 HEAD: {git_head_short()}\n\n"
        f"## cycle_summary.json\n```json\n{json.dumps(summary, ensure_ascii=False, indent=2)}\n```\n\n"
        f"## 截图清单\n{chr(10).join('- ' + s for s in shots) or '(无)'}\n\n"
        f"## 异常行（过滤后）\n```\n{_anomaly_lines(run_log)}\n```\n\n"
        f"## runner 日志尾部（OCR 噪声已滤）\n```\n{_filter_log_lines(run_log)}\n```\n\n"
        f"## 最近提交\n```\n{git_log}\n```\n"
    )
    bundle_path = bundle_dir / "bundle.md"
    bundle_path.write_text(body, encoding="utf-8")
    log(f"HANDOFF：bundle 已打包 -> {bundle_path}")
    return bundle_path


def dispatch_analyst(state: dict, bundle: Path) -> bool:
    summary = latest_summary(state) or {}
    analyst = resolve_analyst_session()
    if not analyst:
        log("HANDOFF：未找到分析官（antigravity）会话")
        return False
    msg = (
        "[执行官交接] 镜牢 15F 一把已结束，请分析并优化迭代。\n"
        f"- outcome: {summary.get('outcome')} | max_floor: {summary.get('max_floor')} | "
        f"modules: {summary.get('modules_before')}→{summary.get('modules_after')} | "
        f"elapsed: {summary.get('elapsed_sec')}s\n"
        f"- 证据包: {bundle}\n"
        f"- 本轮代码: {state.get('commit_at_launch', '(未记录)')} | 当前 HEAD: {git_head_short()}\n"
        "要求（AGENTS.md §7）：根因定位 → 修复 → 回归门禁（ruff/pytest/Rust/replay）→ "
        "自动 commit 并 push 到 origin linux-support。无需提问；若受阻请在本会话回复阻塞点。"
        "推送后执行官侧自动检测并继续下一轮。"
    )
    proc = _run([str(ORCA), "agent", "send", f"orca_session_id:{analyst}", msg], timeout=60)
    ok = proc.returncode == 0
    log(f"HANDOFF：agent send -> {analyst} rc={proc.returncode} {proc.stdout.strip()[:120]}")
    return ok


def ensure_game_and_start(state: dict) -> bool:
    """STARTING：确保游戏在独立 scope 存活并拉起 runner。"""
    runners, games = wd.scan_procs()
    if runners:
        # 已有 runner 在跑（人工拉起或竞态）：直接采纳
        log("STARTING：检测到存活 runner，采纳为当前轮")
        return True
    if not games or not game_in_loop_scope(games):
        if games:
            log("STARTING：游戏存活但不在独立 scope，re-home（终止后重拉）")
            kill_game_chain()
            games = []
        if not wd.relaunch_game():
            fails = int(state.get("consecutive_relaunch_fail", 0)) + 1
            state["consecutive_relaunch_fail"] = fails
            if fails >= 2:
                state["backoff_until"] = time.time() + RELAUNCH_BACKOFF
                log(f"连续 {fails} 次重启游戏失败，退避 {RELAUNCH_BACKOFF // 60} 分钟")
            save_state(state)
            return False
        state["consecutive_relaunch_fail"] = 0
        state.pop("backoff_until", None)
    if not wd.wait_display_ready():
        log("STARTING：警告 :2 套接字 30s 未就绪，仍尝试拉起 runner")
    if _launch_runner(state):
        return True
    return False


def _launch_runner(state: dict, *, resume_floor: int | None = None) -> bool:
    subprocess.run(["systemctl", "--user", "stop", RUNNER_UNIT], capture_output=True, check=False)
    subprocess.run(["systemctl", "--user", "reset-failed", RUNNER_UNIT], capture_output=True, check=False)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = LOOP_DIR / f"run_{stamp}"
    log_path = LOOP_DIR / f"run_{stamp}.log"
    args = list(wd.RUNNER_ARGS)
    if resume_floor is not None:
        args.extend(["--start-floor", str(resume_floor), "--resume-in-place"])
    inner = (
        f"exec {wd.PY} {wd.RUNNER_SCRIPT} {' '.join(args)} "
        f"--out-dir {out_dir} >> {log_path} 2>&1"
    )
    cmd = [
        "systemd-run", "--user", "--collect", "--quiet",
        f"--unit={RUNNER_UNIT}",
        "--description=AALC mirror 15F loop (analyst closed loop)",
        f"--working-directory={ROOT}",
        "/bin/sh", "-c", inner,
    ]
    proc = _run(cmd, timeout=60)
    if proc.returncode != 0:
        log(f"STARTING：systemd-run 失败 rc={proc.returncode}: {proc.stderr.strip()}")
        return False
    time.sleep(2)
    active = _run(["systemctl", "--user", "is-active", RUNNER_UNIT], timeout=30).stdout.strip()
    commit = _run([*GIT, "rev-parse", "HEAD"]).stdout.strip()
    state["run_dir"] = str(out_dir)
    state["run_started_at"] = time.time()
    state["commit_at_launch"] = commit
    state["runner_git_head"] = _current_git_head()
    save_state(state)
    log(f"STARTING：runner 已启动 active={active} out_dir={out_dir} commit={commit[:8]} head={state['runner_git_head']}")
    return active == "active"


def _handle_runner_dead(state: dict, now: float) -> str:
    """RUNNING 期 runner 死亡：按结局分类转移。返回新 phase。"""
    summary = latest_summary(state)
    if summary:
        outcome = str(summary.get("outcome") or "")
        log(f"RUNNING：runner 已结束 outcome={outcome}")
        if outcome in ANALYTICAL_OUTCOMES or outcome == LOW_MODULES_OUTCOME:
            state.pop("crash_strikes", None)
            state.pop("infra_strikes", None)
        if outcome in ANALYTICAL_OUTCOMES or outcome.startswith("stuck_"):
            return "HANDOFF"
        if outcome == LOW_MODULES_OUTCOME:
            state["cooldown_until"] = now + COOLDOWN_SECONDS
            log(f"COOLDOWN：模块不足，冷却 {COOLDOWN_SECONDS // 60} 分钟")
            return "COOLDOWN"
        if outcome.startswith(INFRA_OUTCOME_PREFIXES):
            strikes = int(state.get("infra_strikes", 0)) + 1
            state["infra_strikes"] = strikes
            if strikes >= MAX_CONSECUTIVE:
                notify_executor(f"[AALC 镜牢] 基建类失败连击 {strikes} 次（{outcome}），已停摆，请执行 mirror_loop.py proceed/redispatch 或排查")
                return "STALLED"
            log(f"RUNNING：基建失败（{outcome}），第 {strikes}/{MAX_CONSECUTIVE} 次重试")
            return "STARTING"
        log(f"RUNNING：未知结局 {outcome}，按崩溃处理")
    started = float(state.get("run_started_at", 0))
    fast_fail = started and now - started < FAST_FAIL_SECONDS
    strikes = int(state.get("crash_strikes", 0)) + (2 if fast_fail else 1)
    state["crash_strikes"] = strikes
    if strikes >= MAX_CONSECUTIVE:
        notify_executor(f"[AALC 镜牢] runner 崩溃连击 {strikes} 次且无 cycle_summary，已停摆，请排查 logs/ops/mirror_loop/")
        return "STALLED"
    log(f"RUNNING：runner 死亡无 summary（崩溃，第 {strikes}/{MAX_CONSECUTIVE} 次），重试")
    return "STARTING"


def _handle_analyzing(state: dict, now: float) -> str:
    """ANALYZING：轮询 origin 新提交（分析官推送信号）。"""
    fetch = _run([*GIT, "fetch", "origin", "linux-support"], timeout=120)
    if fetch.returncode != 0:
        log(f"ANALYZING：git fetch 失败 rc={fetch.returncode}: {fetch.stderr.strip()[:120]}")
    remote = _run([*GIT, "rev-parse", "origin/linux-support"], timeout=30).stdout.strip()
    base = str(state.get("base_commit") or "")
    if remote and remote != base:
        ancestor = _run([*GIT, "merge-base", "--is-ancestor", base, "origin/linux-support"], timeout=30)
        if ancestor.returncode != 0:
            notify_executor(f"[AALC 镜牢] origin/linux-support 与本地分歧（base={base[:8]} remote={remote[:8]}），请人工处理")
            return "STALLED"
        merge = _run([*GIT, "merge", "--ff-only", "origin/linux-support"], timeout=60)
        if merge.returncode != 0:
            notify_executor(f"[AALC 镜牢] 拉取分析官提交失败（可能本地未提交改动冲突）: {merge.stderr.strip()[:150]}")
            return "STALLED"
        log(f"ANALYZING：已 fast-forward 到分析官最新提交 {remote[:8]}")
        return "STARTING"
    elapsed = now - float(state.get("analyst_dispatched_at", now))
    if elapsed > ANALYZING_TIMEOUT:
        notify_executor(
            f"[AALC 镜牢] 分析官 {int(elapsed // 60)} 分钟未推送新提交，已停摆。"
            "请 `orca agent read` 查看分析官结论，然后 mirror_loop.py proceed（直接开下一把）或 redispatch（重新交办）"
        )
        return "STALLED"
    log(f"ANALYZING：等待分析官推送（{int(elapsed // 60)}min / {ANALYZING_TIMEOUT // 60}min）")
    return "ANALYZING"


def tick() -> int:
    LOOP_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    phase = str(state.get("phase") or "BOOTSTRAP")
    now = time.time()

    backoff_until = float(state.get("backoff_until", 0))
    if backoff_until > now and phase not in ("STALLED", "PAUSED"):
        log(f"退避中（{int(backoff_until - now)}s 后恢复），跳过 tick")
        return 0

    if phase == "PAUSED":
        log("tick: 已暂停，跳过")
        return 0
    if phase == "STALLED":
        log("tick: STALLED，等待 proceed/redispatch")
        return 0

    runners, games = wd.scan_procs()
    log(f"tick[{phase}]: runners={runners} games={games}")

    if phase in ("BOOTSTRAP", "STARTING"):
        if ensure_game_and_start(state):
            state["phase"] = "RUNNING"
        else:
            state["phase"] = "STARTING"
        save_state(state)
        return 0

    if phase == "RUNNING":
        if runners and games:
            # 当 runner 持续运行且达成有效推进里程碑 (progress_seq >= 2) 或运行超过 FAST_FAIL_SECONDS 时，清空旧连击计数
            run_started_at = float(state.get("run_started_at", 0) or 0)
            if run_started_at and (now - run_started_at) >= FAST_FAIL_SECONDS:
                state.pop("crash_strikes", None)
                state.pop("infra_strikes", None)

            run_dir_str = state.get("run_dir")
            if run_dir_str:
                hb_file = Path(run_dir_str) / "last_progress.json"
                if hb_file.is_file():
                    try:
                        hb_data = json.loads(hb_file.read_text(encoding="utf-8"))
                        if int(hb_data.get("progress_seq", 0) or 0) >= 2:
                            state.pop("crash_strikes", None)
                            state.pop("infra_strikes", None)
                    except Exception:
                        pass
                    is_stale, hb_info = check_heartbeat_staleness(hb_file, now=now)
                    if is_stale:
                        log(
                            f"RUNNING：检测到心跳停滞（stale={hb_info['stale_sec']}s >= "
                            f"{hb_info['threshold_sec']}s, scene={hb_info['scene']}, "
                            f"floor={hb_info['floor']}），触发自动交接"
                        )
                        run_path = Path(run_dir_str)
                        shot_file = run_path / "stuck_watchdog.png"
                        try:
                            subprocess.run(
                                [
                                    sys.executable,
                                    str(ROOT / "scripts" / "ops" / "inspect_screen.py"),
                                    "--save",
                                    str(shot_file),
                                    "--json",
                                ],
                                capture_output=True,
                                timeout=20,
                                check=False,
                            )
                        except Exception as exc:
                            log(f"RUNNING：心跳停滞截屏异常: {exc}")

                        stuck_reason = (
                            f"stale_heartbeat: scene={hb_info['scene']} "
                            f"stale_sec={hb_info['stale_sec']} >= threshold={hb_info['threshold_sec']}"
                        )
                        existing_summary: dict[str, Any] = {}
                        summary_file = run_path / "cycle_summary.json"
                        if summary_file.is_file():
                            try:
                                existing_summary = json.loads(summary_file.read_text(encoding="utf-8"))
                            except Exception:
                                existing_summary = {}

                        modules_before_val = existing_summary.get("modules_before") or hb_info.get("modules_before")
                        if modules_before_val is None:
                            log_file = LOOP_DIR / f"{run_path.name}.log"
                            if log_file.is_file():
                                try:
                                    m_match = re.search(
                                        r"\[PRE_CHECK\] modules=(\d+)",
                                        log_file.read_text(encoding="utf-8", errors="ignore"),
                                    )
                                    if m_match:
                                        modules_before_val = int(m_match.group(1))
                                except Exception:
                                    pass

                        handoff_pkt = build_handoff_packet(
                            mode=state.get("mode", "endless_15f"),
                            outcome="stuck_stale_heartbeat",
                            reason=stuck_reason,
                            max_floor=hb_info.get("floor", 0),
                            elapsed_sec=hb_info.get("stale_sec", 0.0),
                            battle_total_time=existing_summary.get("battle_total_time", 0.0),
                            telemetry={"modules_before": modules_before_val},
                            health_gate={},
                            last_progress=hb_info,
                            transitions=[],
                            forensic_image_path=str(shot_file) if shot_file.is_file() else "",
                            timestamp=now,
                        )
                        write_handoff_packet(run_path / "handoff_packet.json", handoff_pkt)
                        write_handoff_packet(
                            ROOT / "logs" / "ops" / "latest_handoff_packet.json",
                            handoff_pkt,
                        )

                        stuck_summary = {
                            "mode": existing_summary.get("mode") or state.get("mode", "endless_15f"),
                            "team": existing_summary.get("team"),
                            "start_floor": existing_summary.get("start_floor", 0),
                            "max_floor": hb_info.get("floor", 0),
                            "outcome": "stuck_stale_heartbeat",
                            "error_detail": stuck_reason,
                            "elapsed_sec": hb_info.get("stale_sec", 0.0),
                            "battle_total_time": existing_summary.get("battle_total_time", 0.0),
                            "starlight_before": existing_summary.get("starlight_before"),
                            "starlight_after": existing_summary.get("starlight_after"),
                            "starlight_delta": existing_summary.get("starlight_delta"),
                            "modules_before": modules_before_val,
                            "modules_after": existing_summary.get("modules_after"),
                            "modules_consumed": existing_summary.get("modules_consumed"),
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        }
                        summary_file.write_text(
                            json.dumps(stuck_summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )

                        subprocess.run(
                            ["systemctl", "--user", "stop", RUNNER_UNIT],
                            capture_output=True,
                            check=False,
                        )
                        if runners:
                            wd.kill_runner(runners)

                        state["phase"] = "HANDOFF"
                        bundle = package_handoff(state)
                        if bundle and dispatch_analyst(state, bundle):
                            state["phase"] = "ANALYZING"
                            state["base_commit"] = _run([*GIT, "rev-parse", "HEAD"]).stdout.strip()
                            state["analyst_dispatched_at"] = now
                            state["last_bundle"] = str(bundle)
                        else:
                            notify_executor("[AALC 镜牢] 交接分析官失败（会话缺失或 send 失败），已停摆，请 redispatch")
                            state["phase"] = "STALLED"
                        save_state(state)
                        return 0

                    runner_head = str(state.get("runner_git_head") or "").strip()
                    cur_head = _current_git_head()
                    if runner_head and cur_head and cur_head != runner_head:
                        scene = str(hb_info.get("scene", ""))
                        safe_scenes = {"theme_pack", "shop", "search_road"}
                        if scene in safe_scenes:
                            resume_floor = int(hb_info.get("floor", 1) or 1)
                            log(
                                f"[CODE_DRIFT] 检测到代码更新 {runner_head} -> {cur_head}，"
                                f"当前处于安全非战斗边界 (scene={scene}, floor={resume_floor})，"
                                f"平滑重启 runner (resume-in-place)"
                            )
                            if runners:
                                wd.kill_runner(runners)
                            if _launch_runner(state, resume_floor=resume_floor):
                                state["runner_git_head"] = cur_head
                                save_state(state)
                                log(f"[CODE_DRIFT] runner 已平滑重载到 commit {cur_head}")
                                return 0

            save_state(state)
            return 0
        if runners and not games:
            log("RUNNING：游戏死亡但 runner 存活，收掉 runner 后整体恢复")
            wd.kill_runner(runners)
            state["phase"] = "STARTING"
            save_state(state)
            return 0
        new_phase = _handle_runner_dead(state, now)
        state["phase"] = new_phase
        save_state(state)
        return 0

    if phase == "COOLDOWN":
        if now >= float(state.get("cooldown_until", 0)):
            state["phase"] = "STARTING"
        save_state(state)
        return 0

    if phase == "HANDOFF":
        bundle = package_handoff(state)
        if bundle and dispatch_analyst(state, bundle):
            state["phase"] = "ANALYZING"
            state["base_commit"] = _run([*GIT, "rev-parse", "HEAD"]).stdout.strip()
            state["analyst_dispatched_at"] = now
            state["last_bundle"] = str(bundle)
        else:
            notify_executor("[AALC 镜牢] 交接分析官失败（会话缺失或 send 失败），已停摆，请 redispatch")
            state["phase"] = "STALLED"
        save_state(state)
        return 0

    if phase == "ANALYZING":
        new_phase = _handle_analyzing(state, now)
        state["phase"] = new_phase
        if new_phase == "STARTING":
            if ensure_game_and_start(state):
                state["phase"] = "RUNNING"
            else:
                state["phase"] = "STARTING"
        save_state(state)
        return 0

    log(f"tick: 未知 phase={phase}，重置为 BOOTSTRAP")
    state["phase"] = "BOOTSTRAP"
    save_state(state)
    return 0


def status() -> int:
    state = load_state()
    sys.stdout.write(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    if LOG_PATH.is_file():
        tail = LOG_PATH.read_text(encoding="utf-8").splitlines()[-8:]
        sys.stdout.write("\n".join(tail) + "\n")
    return 0


def proceed() -> int:
    state = load_state()
    state["phase"] = "STARTING"
    state.pop("backoff_until", None)
    state.pop("cooldown_until", None)
    save_state(state)
    log("手动 proceed：转入 STARTING，下一 tick 开跑")
    return tick()


def redispatch() -> int:
    state = load_state()
    state["phase"] = "HANDOFF"
    save_state(state)
    log("手动 redispatch：转入 HANDOFF，下一 tick 重新交办分析官")
    return tick()


def pause() -> int:
    state = load_state()
    state["phase"] = "PAUSED"
    save_state(state)
    log("已暂停循环（timer 仍在，tick 跳过）")
    return 0


def resume() -> int:
    state = load_state()
    state["phase"] = "STARTING"
    save_state(state)
    log("已恢复循环")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AALC mirror 15F analyst closed-loop coordinator.")
    parser.add_argument("command", nargs="?", default="tick",
                        choices=["tick", "status", "proceed", "redispatch", "pause", "resume"])
    args = parser.parse_args()
    return {
        "tick": tick, "status": status, "proceed": proceed,
        "redispatch": redispatch, "pause": pause, "resume": resume,
    }[args.command]()


if __name__ == "__main__":
    sys.exit(main())