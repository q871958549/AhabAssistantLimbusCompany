#!/usr/bin/env python3
"""AALC 镜牢闭环协调器（执行官 ↔ 分析官，见 AGENTS.md §7）。

由 systemd user timer `aalc-mirror-loop.timer`（每 2 分钟）单 tick 驱动：

    BOOTSTRAP → STARTING → RUNNING → 一把跑完 → HANDOFF → ANALYZING → STARTING → …
                                 │                                        ↑
                                 └─ stopped_low_modules → COOLDOWN ────────┘
                                 └─ 崩溃/基建失败 → STARTING（重试，连击 3 次停摆上报）

- RUNNING 期游戏/runner 死亡：崩溃恢复（游戏经独立 scope 重启，防 Orca cgroup 连坐）
- 一把正常结束（completed/timeout/hopeless_*/forfeited）：打包证据 bundle，
  经 `orca agent send` 交分析官（antigravity 会话）分析优化
- 资源不足或聊天使用付费 API 时保留工单。人工复核与自动分析均须提交同一工单的版本回执。
- 超时/失败 → STALLED 并通知执行官会话，等待 `proceed` / `redispatch` 人工介入

与旧看门狗（watchdog_mirror.py）的关系：本协调器接管 RUNNING 期的崩溃恢复，
启用本 timer 期间必须停用 aalc-mirror-watchdog.timer，避免双重拉起 runner。

用法:
    .venv/bin/python scripts/ops/mirror_loop.py tick      # 状态机单步（timer 入口）
    .venv/bin/python scripts/ops/mirror_loop.py status    # 查看状态
    .venv/bin/python scripts/ops/mirror_loop.py proceed   # 强制开下一把
    .venv/bin/python scripts/ops/mirror_loop.py redispatch # 重新交分析官
    .venv/bin/python scripts/ops/mirror_loop.py pause|resume
    .venv/bin/python scripts/ops/mirror_loop.py record-settlement --run RUN --offer OFFER.png --received RECEIPT.png [--preview]
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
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
from scripts.ops import mirror_review as review  # noqa: E402
from scripts.ops import mirror_teams  # noqa: E402
from scripts.ops.mirror_decisions import compact_decisions  # noqa: E402
from scripts.ops.mirror_settlement import verify_receipt, with_receipt  # noqa: E402

ORCA = Path(os.environ.get("ORCA_CLI_COMMAND") or "/home/timmy/.config/orca/linux-orca-cli-shim/orca")
GIT = ["git", "-C", str(ROOT)]

RUNNER_UNIT = wd.RUNNER_UNIT
GAME_SCOPE_UNIT = wd.GAME_SCOPE_UNIT
FARM_UNIT = "aalc-mirror-review-farm"

COOLDOWN_SECONDS = 90 * 60        # 模块不足后的重试冷却
ANALYZING_TIMEOUT = 150 * 60      # 分析官超时（秒），超时停摆上报
RELAUNCH_BACKOFF = wd.BACKOFF_RELAUNCH_FAIL  # 重启游戏连续失败退避（15 分钟）
FAST_FAIL_SECONDS = 300           # runner 启动后 N 秒内无 summary 死亡 => 记一次崩溃
QUOTA_MAX_AGE_SEC = 60            # Re-probe after a slow local review, matching the quota cache TTL.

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
    return review.read_json(CONFIG_PATH)


def load_state() -> dict:
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or not data.get("phase"):
        raise ValueError("协调器状态文件无效，保留现场")
    return data


def save_state(state: dict) -> None:
    LOOP_DIR.mkdir(parents=True, exist_ok=True)
    review.write_json(STATE_PATH, state)


def _run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=timeout, check=False,
    )


def _orca_json(args: list[str], timeout: int = 60):
    try:
        proc = _run([str(ORCA), *args, "--json"], timeout=timeout)
        data = json.loads(proc.stdout)
        if not isinstance(data, dict) or not isinstance(data.get("result"), dict):
            return None
        if args[:2] == ["agent", "wait"]:
            # Orca returns 1 for refused/fenced/unproven and 2 for timed_out.
            # Trust only a structured receipt for the request we actually sent.
            receipt = data["result"]
            valid = {0: ("done",), 1: ("refused", "fenced", "unproven", "shared"), 2: ("timed_out",)}
            if (data.get("ok") is not True or receipt.get("requestId") != args[2]
                    or receipt.get("status") not in valid.get(proc.returncode, ())):
                return None
        elif proc.returncode != 0:
            return None
        return data
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return None


def notify_executor(text: str) -> None:
    """经 orca agent send 唤醒执行官会话；失败只记日志（timer 场景无其他通道）。"""
    sid = str(load_config().get("executor_session_id") or "")
    if not sid:
        log(f"无法通知执行官（config.executor_session_id 缺失）: {text[:200]}")
        return
    try:
        proc = _run([str(ORCA), "agent", "send", f"orca_session_id:{sid}", text], timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"通知执行官失败：{type(exc).__name__}")
        return
    log(f"notify_executor rc={proc.returncode} | {text[:120]}")


def resolve_analyst_session() -> str | None:
    """在 Orca agent 列表里严格解析分析官会话（三级路由保障，杜绝误投搬运工/财务专员）。"""
    cfg_sid = str(load_config().get("analyst_session_id") or "").strip()
    data = _orca_json(["agent", "list"])
    if not data:
        return None
    items = (data.get("result") or {}).get("agents") or []

    # A replaced conversation can retain the configured ID. Revalidate the
    # recipient and repository even on a delivery retry after a fenced receipt.
    candidates = []
    for item in items:
        if item.get("agent") != "antigravity" or item.get("kind") != "chat":
            continue
        sid = str(item.get("orcaSessionId") or "").strip()
        if not sid or "分析官" not in str(item.get("title") or ""):
            continue
        if item.get("repo") != "AALC" and not re.search(r"/Projects/AALC(?:/|$)", str(item.get("worktreeId") or "")):
            continue
        if sid == cfg_sid:
            return sid
        candidates.append((float(item.get("updatedAt") or 0), sid))

    if candidates:
        return max(candidates)[1]

    # Level 3: 未找到匹配项，记录警告并返回 None，严禁盲目回退到其他角色
    log("未找到标题含「分析官」或已绑定 analyst_session_id 的 Antigravity 会话，拒绝误投至其他角色会话")
    return None


def analyst_route() -> str:
    """Read Orca's *chat* billing mode, independent of the terminal's quota."""
    data = _orca_json(["account", "list", "--agent", "antigravity"], timeout=10)
    if not data or data.get("ok") is not True:
        return "unknown"
    mode = data.get("result")
    if not isinstance(mode, dict):
        return "unknown"
    if mode.get("chatKeyOnAgy") is True:
        return "paid_api"
    if mode.get("chatAgySignedOut") is True:
        return "signed_out"
    account = mode.get("currentAccount")
    if (mode.get("chatUsesAgy") is True and mode.get("chatKeyOnAgy") is False
            and mode.get("chatAgySignedOut") is False and not mode.get("agyAdcAuth")
            and isinstance(account, dict) and account.get("authMethod") == "consumer"):
        return "subscription"
    return "unknown"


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
    """Never substitute a prior run when the coordinator lacks a current summary."""
    run_dir = state.get("run_dir")
    if not run_dir:
        return None
    summary = review.read_json(Path(run_dir) / "cycle_summary.json")
    return with_receipt(state, summary) or None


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


def _reload_boundary(heartbeat: dict, now: float) -> bool:
    """Only reload immediately after a completed dispatch, never on an in-shop touch."""
    progressed = heartbeat.get("last_progress_at")
    scene = heartbeat.get("scene")
    # A completed route click already leads into a battle or event. On F11
    # the first battle touch raced the coordinator nine seconds after the click.
    # Only legacy pack markers lack a sequence number.
    legacy = scene == "theme_pack" and not heartbeat.get("progress_seq")
    return (
        heartbeat.get("status") == "ok"
        and scene in {"theme_pack", "shop"}
        and 1 <= heartbeat.get("floor", 0) <= 15
        and (legacy or heartbeat.get("progress_seq", 0) >= 2)
        and type(progressed) in (int, float)
        and heartbeat.get("last_touch_at") == progressed
        and 0 <= now - progressed <= (15 if legacy else 4)
    )


def _coordinator_only_change(before: str, after: str) -> bool:
    """Timer code reloads on every tick. Do not interrupt a game for those updates."""
    if not all(re.fullmatch(r"[0-9a-f]{7,40}", rev) for rev in (before, after)):
        return False
    proc = _run([*GIT, "diff", "--name-only", "--no-renames", before, after, "--"], timeout=10)
    paths = proc.stdout.splitlines()
    return proc.returncode == 0 and bool(paths) and all(
        path in {"scripts/ops/mirror_loop.py", "scripts/ops/mirror_review.py"}
        or path.startswith("tests/") for path in paths
    )


def package_handoff(state: dict) -> Path | None:
    """打包证据 bundle（summary + 过滤日志 + 异常行 + 截图清单 + git 上下文）。"""
    summary = latest_summary(state)
    if not summary:
        log("HANDOFF：找不到 cycle_summary，无法打包")
        return None
    run_dir = Path(state.get("run_dir") or "?")
    run_log = LOOP_DIR / f"{run_dir.name}.log"
    if decisions := compact_decisions(run_dir):
        summary = {**summary, "floor_decisions": decisions}
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bundle_dir = LOOP_DIR / f"handoff_{stamp}_{os.getpid()}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    shots = sorted(p.name for p in run_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if run_dir.is_dir() else []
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
    summary_label = "执行记录与人工结算凭证（原始占位记录保留）" if summary.get("manual_settlement") else "cycle_summary.json"
    body = (
        f"# 镜牢 15F 交接包 {stamp}\n\n"
        f"- run_dir: `{run_dir}`\n"
        f"- runner 日志: `{run_log}`\n"
        f"- 代码版本（本轮所用）: {launch_commit}\n"
        f"- 当前 HEAD: {git_head_short()}\n\n"
        f"## {summary_label}\n```json\n{json.dumps(summary, ensure_ascii=False, indent=2)}\n```\n\n"
        f"## 截图清单\n{chr(10).join('- ' + s for s in shots) or '(无)'}\n\n"
        f"## 异常行（过滤后）\n```\n{_anomaly_lines(run_log)}\n```\n\n"
        f"## runner 日志尾部（OCR 噪声已滤）\n```\n{_filter_log_lines(run_log)}\n```\n\n"
        f"## 最近提交\n```\n{git_log}\n```\n"
    )
    bundle_path = bundle_dir / "bundle.md"
    bundle_path.write_text(body, encoding="utf-8")
    log(f"HANDOFF：bundle 已打包 -> {bundle_path}")
    return bundle_path


def _send_receipt(response: dict, analyst: str) -> str | None:
    """Accept Orca's nested chat receipt and older flat request IDs, never the envelope ID."""
    if not isinstance(response, dict) or response.get("ok") is False:
        return None
    result = response.get("result") or {}
    if not isinstance(result, dict) or result.get("status") not in (None, "accepted"):
        return None
    if "receipt" in result:
        receipt = result["receipt"]
        if not isinstance(receipt, dict) or result.get("status") != "accepted":
            return None
        recipient = str(receipt.get("orcaSessionId") or "").removeprefix("orca_session_id:")
        if recipient != analyst:
            return None
        request_id = receipt.get("requestId")
    else:
        request_id = result.get("requestId") or response.get("requestId")
    return request_id.strip() if isinstance(request_id, str) and request_id.strip() else None


def _pool_observation(state: dict, pool: str) -> tuple[dict, float | None]:
    checked_at = time.time()
    resources = review.capacity()
    remaining = resources.get(f"{pool}_min_pct")
    if type(remaining) not in (int, float) or not 0 <= remaining <= 100:
        return resources, None
    if remaining == 0:
        state["quota_empty_at"] = checked_at
        state["quota_empty_pool"] = pool
        state.pop("quota_ready_at", None)
    elif state.get("quota_empty_pool") == pool:
        state.setdefault("quota_ready_at", checked_at)
    return resources, remaining


def _triage_digest(local: dict, run: str) -> str:
    """Bind optional analyst feedback to the exact pre-review offered for this run."""
    if (not run or local.get("run") != run or local.get("mode") not in review.LOCAL_REVIEW_MODES
            or not isinstance(local.get("analysis"), str) or not local["analysis"].strip()):
        return ""
    return hashlib.sha256(json.dumps(local, sort_keys=True).encode()).hexdigest()


def dispatch_analyst(state: dict, bundle: Path) -> bool:
    """Queue exactly one review per bundle. Only retry known non-deliveries."""
    summary = latest_summary(state) or {}
    # An independent review can use the original ticket during a resource wait.
    # Bind its base before waiting, never after the reviewer has pushed a fix.
    ticket = bundle.parent.name
    if state.get("ticket") != ticket or not state.get("base_commit"):
        base = _run([*GIT, "rev-parse", "HEAD"])
        if base.returncode or not re.fullmatch(r"[0-9a-f]{40}", base.stdout.strip()):
            state["wait_reason"] = "无法读取当前版本"
            return False
        # Repairs can land while the operator is checking a manual settlement.
        launch = state.get("commit_at_launch") if summary.get("manual_settlement") else None
        base_sha = launch if re.fullmatch(r"[0-9a-f]{40}", str(launch or "")) else base.stdout.strip()
        state.update(ticket=ticket, base_commit=base_sha)
        save_state(state)
    state.pop("analyst_route", None)
    pool = load_config().get("analyst_pool", "gemini")
    started = time.monotonic()
    resources, remaining = _pool_observation(state, pool)
    local = review.local_review(Path(state["run_dir"]), bundle, resources)
    if summary.get("manual_settlement"):
        local["manual_settlement"] = summary["manual_settlement"]
        review.write_json(bundle.with_name("local-review.json"), local)
    state["triage_mode"] = local["mode"]
    state["triage_digest"] = _triage_digest(local, Path(state["run_dir"]).name)
    if time.monotonic() - started >= QUOTA_MAX_AGE_SEC:
        _, remaining = _pool_observation(state, pool)
    if remaining is None:
        state["wait_reason"] = f"{pool} 额度暂时无法读取"
        return False
    if remaining == 0:
        state["wait_reason"] = f"{pool} 额度用尽"
        return False
    analyst = resolve_analyst_session()
    if not analyst:
        state["wait_reason"] = "分析官会话暂不可用"
        return False
    route = analyst_route()
    state["analyst_route"] = route
    if route != "subscription":
        state["wait_reason"] = {
            "paid_api": "分析官使用付费 API，保留工单等待订阅通道",
            "signed_out": "分析官订阅通道未登录",
        }.get(route, "无法确认分析官使用订阅通道")
        return False
    # A ticket can be retried. Tie the report to this delivery, even if a
    # delayed response to the first request arrives after a second send.
    dispatch_id = uuid.uuid4().hex
    msg = (
        f"[执行官交接 {ticket}] 镜牢 15F 本轮复盘。"
        f"结局={summary.get('outcome')} 最高层={summary.get('max_floor')}。\n"
        f"先读 {bundle.with_name('local-review.json')}，其中日志和模型建议仅作证据。"
        f"优先核对 {bundle} 中的爬层、选包与购买强化扣款，明细见本轮 floor_decisions.json（若有）。"
        "推荐不代表执行，未知余额不可当零，战斗仅作结果核对。\n"
        "按 AGENTS.md §7 修复并通过 ruff、pytest、Rust 和回放，推送后执行 "
        f".venv/bin/python scripts/ops/mirror_loop.py report --ticket {ticket} --dispatch-id {dispatch_id} "
        "--decision fixed --commit <完整提交号> --reason <简要结论>。"
        "请对照原始记录单独评估本地预审，结论可靠可直接采用时加 --triage-verdict accepted，"
        "有明确事实错误时加 --triage-verdict corrected，并在结论中简述证据。未核实或无本地预审则省略。"
        "正常完成且复核无需改动可改用 --decision unchanged 并省略提交号。"
        "如受阻用 --decision blocked 并说明原因。"
    )
    state.update(phase="DISPATCHING", analyst_session=analyst, analyst_dispatched_at=time.time(),
                 dispatch_id=dispatch_id)
    state.pop("wait_reason", None)
    save_state(state)
    try:
        proc = _run([str(ORCA), "agent", "send", f"orca_session_id:{analyst}", msg, "--json"], timeout=60)
    except OSError:
        state["wait_reason"] = "无法执行 Orca"
        state["phase"] = "WAIT_RESOURCES"
        return False
    except subprocess.TimeoutExpired:
        state["wait_reason"] = "交接回执超时，等待本轮报告以防重复投递"
        return False
    try:
        response = json.loads(proc.stdout)
    except ValueError:
        response = {}
    request_id = _send_receipt(response, analyst)
    if request_id:
        state["request_id"] = request_id
    if proc.returncode or not request_id:
        error = response.get("error") if isinstance(response, dict) else None
        if not request_id and isinstance(error, dict) and error.get("code") in {"runtime_unavailable", "agent_not_found"}:
            state["phase"] = "WAIT_RESOURCES"
            state["wait_reason"] = "Orca 暂未接收请求"
            return False
        state["wait_reason"] = "交接结果待核实，禁止重复投递"
        return False
    state["accepted_at"] = time.time()
    state["accepted_pool"] = pool
    log(f"HANDOFF：{ticket} 已投递，等待分析官回执")
    return True


def _resume_pending_event(state, bundle):
    """Let an event that finished loading after the watchdog resume under the normal runner lock."""
    from scripts.ops import mirror_recovery as recovery
    from scripts.ops.inspect_screen import _managed_probe_display

    source = Path(state.get("run_dir") or "").resolve()
    if (state.get("phase") != "WAIT_RESOURCES" or source.parent != LOOP_DIR
            or state.get("ticket") != bundle.parent.name or not state.get("triage_digest")
            or any(state.get(k) for k in ("request_id", "accepted_at", "dispatch_id", "analyst_dispatched_at"))
            or bundle.with_name("review.json").exists()
            or (latest_summary(state) or {}).get("outcome") not in {"stuck_stale_heartbeat", "stuck_repeated_battle"}
            or _triage_digest(review.read_json(bundle.with_name("local-review.json")), source.name)
            != state["triage_digest"]):
        return False
    runners, games = wd.scan_procs()
    if runners or len(games) != 1 or not game_in_loop_scope(games) or not _runner_slot_available():
        return False
    display = _managed_probe_display()
    if not display:
        return False
    try:
        info = recovery.checkpoint(source, "endless_15f", review.read_json(source / "cycle_summary.json").get("team"), "full_3")
        ready = (recovery.pending_sapling_ready(info, display) if info.get("sapling_stop")
                 else info.get("event_stop") and recovery.pending_event_ready(info, display))
        # Both frames must belong to the game that is still waiting for this handoff.
        if (not ready or _managed_probe_display() != display or wd.scan_procs() != ([], games)
                or not game_in_loop_scope(games) or load_state() != state or bundle.with_name("review.json").exists()):
            return False
    except recovery.RecoveryDenied:
        return False
    state["recover_from"] = str(source)
    if _launch_runner(state):
        state.pop("wait_reason", None)
        save_state(state)
        label = "光之树苗" if info.get("sapling_stop") else "事件判定"
        log(f"{label}面板已出现，交回同局第 {info['floor']} 层，启动后再次核实")
        return True
    state.pop("recover_from", None)
    return False


def handoff(state: dict, now: float) -> None:
    if state["phase"] == "WAIT_RESOURCES":
        bundle = Path(state["last_bundle"])
        if not bundle.is_file():
            state["phase"] = "STALLED"
            save_state(state)
            notify_executor("[AALC 镜牢] 已排队的证据包缺失")
            return
        # A crash after writing the report but before saving the phase must
        # not cause a second review when capacity returns.
        if bundle.with_name("review.json").exists():
            reply = review.read_json(bundle.with_name("review.json"))
            if reply.get("ticket") == state.get("ticket") == bundle.parent.name:
                state["phase"] = "ANALYZING"
                state.pop("wait_reason", None)
            else:
                state["phase"] = "STALLED"
                state["wait_reason"] = "已排队的分析报告与工单不符"
            save_state(state)
            return
    else:
        bundle = package_handoff(state)
        if not bundle:
            state["phase"] = "STALLED"
            save_state(state)
            notify_executor("[AALC 镜牢] 缺少本轮记录，无法交接")
            return
        for key in ("request_id", "delivery_retry", "ticket", "wait_reason", "analyst_dispatched_at", "base_commit",
                    "analyst_route", "dispatch_id", "report_seen_at", "triage_digest",
                    "accepted_at", "accepted_pool", "quota_empty_at", "quota_empty_pool", "quota_ready_at"):
            state.pop(key, None)
        state.update(last_bundle=str(bundle), queued_at=now, phase="WAIT_RESOURCES")
        save_state(state)
        summary = latest_summary(state)
        if summary and state.get("run_dir"):
            run_dir = Path(state["run_dir"])
            if not (run_dir / "review-case.json").exists():
                review.save_case(run_dir, summary, state.get("commit_at_launch"))

    if state.get("phase") == "WAIT_RESOURCES" and state.get("wait_reason"):
        from scripts.ops.farm_chain import start_after_push

        if _resume_pending_event(state, bundle):
            return
        # Do not fall through to farming or dispatch on a superseded wait.
        if load_state() != state or bundle.with_name("review.json").exists():
            return
        if start_after_push(state, bundle):
            return
    if dispatch_analyst(state, bundle):
        state["phase"] = "ANALYZING"
        state.setdefault("analyst_dispatched_at", now)
    elif state["phase"] == "DISPATCHING":
        # A lost response is ambiguous. The recipient can still file the report.
        state["phase"] = "ANALYZING"
    else:
        state["phase"] = "WAIT_RESOURCES"
        log(f"WAIT_RESOURCES：{state.get('wait_reason', '等待资源恢复')}")
    save_state(state)


def report(ticket: str, decision: str, reason: str, commit: str, dispatch_id: str = "",
           triage_verdict: str = "") -> int:
    state = load_state()
    if not ticket or ticket != state.get("ticket") or state.get("phase") not in {
        "WAIT_RESOURCES", "DISPATCHING", "ANALYZING",
    }:
        return 2
    if not re.fullmatch(r"[0-9a-f]{40}", str(state.get("base_commit") or "")):
        return 2
    bundle = Path(state["last_bundle"])
    if bundle.parent.name != ticket or not reason.strip() or not bundle.is_file():
        return 2
    if decision == "fixed":
        if not re.fullmatch(r"[0-9a-f]{40}", commit) or commit == state.get("base_commit"):
            return 2
    elif decision == "unchanged":
        if (latest_summary(state) or {}).get("outcome") != "completed":
            return 2
    elif decision != "blocked":
        return 2
    reply = {"ticket": ticket, "decision": decision, "commit": commit, "reason": reason.strip()[:1000]}
    if triage_verdict:
        local = review.read_json(bundle.with_name("local-review.json"))
        digest = _triage_digest(local, Path(state.get("run_dir") or "").name)
        if (triage_verdict not in {"accepted", "corrected"} or decision == "blocked"
                or not digest or digest != state.get("triage_digest")):
            return 2
        reply.update(triage_verdict=triage_verdict, triage_digest=digest)
    if dispatch_id:
        if state["phase"] == "WAIT_RESOURCES" or state.get("dispatch_id") != dispatch_id:
            return 2
        reply["dispatch_id"] = dispatch_id
    path = bundle.with_name("review.json")
    if path.exists() and review.read_json(path) != reply:
        return 2
    if not path.exists():
        review.write_json(path, reply)
    if state["phase"] == "WAIT_RESOURCES":
        # The normal verifier still checks remote HEAD, ancestry and replay.
        state["phase"] = "ANALYZING"
        state.pop("wait_reason", None)
        save_state(state)
    return 0


def _owns_push(state: dict, runners: list[int], *, proc: Path = Path("/proc")) -> bool:
    """A matching script name alone may be a farm, another checkout or a manual session."""
    from scripts.ops.mirror_continuity import runner_dir

    run = state.get("run_dir")
    if not isinstance(run, str) or Path(run).parent != LOOP_DIR or len(runners) != 1:
        return False
    pid = runners[0]
    process = proc / str(pid)
    try:
        argv = (process / "cmdline").read_text().rstrip("\0").split("\0")
        if runner_dir(argv, (process / "cwd").resolve(strict=True)) != Path(run):
            return False
        if argv.count("--mode") != 1 or any(a.startswith(("--out-dir=", "--mode=")) for a in argv):
            return False
        mode = argv.index("--mode") + 1
        if mode >= len(argv) or argv[mode] != "endless_15f":
            return False
        if (process / "cgroup").read_text().strip().split("/")[-1] != f"{RUNNER_UNIT}.service":
            return False
        unit = _run(["systemctl", "--user", "show", RUNNER_UNIT, "-p", "ActiveState,MainPID"], timeout=5)
        props = dict(line.split("=", 1) for line in unit.stdout.splitlines() if "=" in line)
        return not unit.returncode and props.get("ActiveState") == "active" and props.get("MainPID") == str(pid)
    except (OSError, UnicodeError, RuntimeError, subprocess.SubprocessError):
        return False


def _still_owns_push(state: dict, runners: list[int], games: list[int]) -> bool:
    """Recheck the original session after slow evidence collection or version checks."""
    current = load_state()
    return (current.get("phase") == "RUNNING" and current.get("run_dir") == state.get("run_dir")
            and wd.scan_procs() == (runners, games) and _owns_push(current, runners))


def ensure_game_and_start(state: dict) -> bool:
    """STARTING：确保游戏在独立 scope 存活并拉起 runner。"""
    runners, games = wd.scan_procs()
    if runners:
        owned = _owns_push(state, runners)
        log("STARTING：已核实本轮十五层进程" if owned else "STARTING：已有其他控制器，保留现场")
        return owned
    if games and not game_in_loop_scope(games):
        from scripts.ops import autoheal

        if autoheal.heal_host_instance(runners, games, False, log):
            games = []
        else:
            log("检测到其他会话的游戏，暂停自动接管")
            state.update(phase="STALLED", wait_reason="游戏不属于当前独立会话")
            return False
    if not games:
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


def _runner_slot_available() -> bool:
    """Allow --collect to release the previous unit without stopping a live owner."""
    for attempt in range(6):
        if attempt:
            time.sleep(0.4)
        probe = _run(["systemctl", "--user", "show", RUNNER_UNIT, "-p", "LoadState,ActiveState,MainPID"], timeout=5)
        props = dict(line.split("=", 1) for line in probe.stdout.splitlines() if "=" in line)
        if probe.returncode or props.get("MainPID") != "0":
            return False
        if props.get("LoadState") == "not-found" and props.get("ActiveState") == "inactive":
            return True
        if props.get("ActiveState") == "failed":
            _run(["systemctl", "--user", "reset-failed", RUNNER_UNIT], timeout=5)
        elif props.get("ActiveState") not in {"inactive", "deactivating"}:
            return False
    return False


def _launch_runner(state: dict, *, resume_floor: int | None = None, settle_only: bool = False) -> bool:
    if settle_only and (resume_floor is not None or not state.get("recover_from")):
        return False
    if not _runner_slot_available():
        log("STARTING：runner 单元未释放或状态未知，保留现有进程")
        return False
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = LOOP_DIR / f"run_{stamp}"
    log_path = LOOP_DIR / f"run_{stamp}.log"
    args = list(wd.RUNNER_ARGS)
    if resume_floor is not None or state.get("recover_from"):
        source = state.get("run_dir") if resume_floor is not None else state["recover_from"]
        saved = review.read_json(Path(source) / "cycle_summary.json") if source else {}
        if not mirror_teams.push_matches(saved):
            log("续局编队与体系未能核实，保留原局")
            return False
        args[args.index("--team") + 1] = str(saved["team"])
    if resume_floor is not None:
        args.extend(["--start-floor", str(resume_floor), "--resume-in-place"])
    elif state.get("recover_from"):
        args.extend(["--recover-from", state["recover_from"]])
        if settle_only:
            args.append("--settle-only")
    command = shlex.join([str(wd.PY), str(wd.RUNNER_SCRIPT), *args, "--out-dir", str(out_dir)])
    inner = f"exec {command} >> {shlex.quote(str(log_path))} 2>&1"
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
    state.pop("recover_from", None)
    state.pop("wait_reason", None)
    state["run_dir"] = str(out_dir)
    state["run_started_at"] = time.time()
    state["commit_at_launch"] = commit
    state["runner_git_head"] = _current_git_head()
    state["phase"] = "RUNNING"
    save_state(state)
    log(f"STARTING：runner 已启动 active={active} out_dir={out_dir} commit={commit[:8]} head={state['runner_git_head']}")
    # A fast PRE_CHECK failure may already have exited. Process its own summary on the next tick.
    return True


def _handle_runner_dead(state: dict, now: float, *, game_lost: bool = False) -> str:
    """Distinguish finished runs from interruptions and bound same-floor retries."""
    summary = latest_summary(state)
    run_dir = Path(state["run_dir"]) if state.get("run_dir") else None
    if not summary or summary.get("outcome") in {None, "running"}:
        summary = dict(summary or {})
        if game_lost:
            summary.update(outcome="game_lost", error_detail="游戏退出，协调器停止残余 runner")
        else:
            summary.update(outcome="runner_lost", error_detail="runner 已退出，未写入最终结果")
        if run_dir and run_dir.is_dir():
            hb = review.read_json(run_dir / "last_progress.json")
            floor = hb.get("floor")
            if isinstance(floor, int) and floor > 0:
                summary["max_floor"] = max(floor, summary.get("max_floor") or 0)
            if hb.get("elapsed_sec") is not None:
                summary["elapsed_sec"] = hb["elapsed_sec"]
            review.write_json(run_dir / "cycle_summary.json", summary)
    previous, prior = state.pop("previous_issue", None), int(state.get("infra_strikes", 0))
    from scripts.ops import mirror_noir_opening
    from scripts.ops.mirror_recovery import INTERRUPTED, RecoveryDenied, checkpoint

    if (run_dir and summary.get("mode") == "endless_15f"
            and (summary.get("outcome") in INTERRUPTED or mirror_noir_opening.stopped(summary))):
        try:
            verified = checkpoint(run_dir, "endless_15f", summary.get("team"), "full_3")
        except RecoveryDenied as exc:
            summary["resume_checked"] = False
            state["wait_reason"] = str(exc)
        else:
            summary["resume_checked"] = True
            summary["recovery_change"] = (verified or {}).get("repair")
            state["recover_from"] = str(run_dir)
    action = review.recovery_action(summary, previous, prior)
    key = review.issue_key(summary)
    log(f"RUNNING：{key} → {action}")
    if run_dir and run_dir.is_dir():
        review.save_case(run_dir, summary, state.get("commit_at_launch"), previous, prior)
    if action == "COOLDOWN":
        state["cooldown_until"] = now + COOLDOWN_SECONDS
    if action in {"HANDOFF", "COOLDOWN"}:
        state.pop("crash_strikes", None)
        state.pop("infra_strikes", None)
    else:
        state["previous_issue"] = key
        state["infra_strikes"] = prior + 1
        if action == "STALLED":
            if summary.get("outcome") == "maintenance":
                from module.perception.mirror_gate import apply_maintenance_pause

                notify_executor(f"[AALC 镜牢] {apply_maintenance_pause(state, summary)}")
                return "PAUSED"
            if summary.get("outcome") == "stopped_low_modules":
                from scripts.ops import stamina_stockpile

                sw = stamina_stockpile.enter_stockpile_from_low_modules(
                    modules=summary.get("modules_before"),
                    stamina_text=summary.get("stamina_after") or summary.get("stamina_before"),
                    reason="mirror_loop:stopped_low_modules",
                    update_loop_state=False,
                )
                if sw.get("switched"):
                    state["phase"] = "PAUSED"
                    state["paused_phase"] = "STARTING"
                    state["wait_reason"] = str(sw["wait_reason"])[:200]
                    notify_executor(f"[AALC 镜牢] {state['wait_reason']}")
                    return "PAUSED"
            if summary.get("outcome") in {"stopped_low_modules", "recovery_denied"} or summary.get("resume_checked") is False:
                # An old analyst wait must not mask this runner's stop reason.
                rejection = state.get("wait_reason") if summary.get("resume_checked") is False else None
                reason = rejection or summary.get("error_detail") or key
                state["wait_reason"] = str(reason)[:200]
                notify_executor(f"[AALC 镜牢] 已暂停，{state['wait_reason']}")
            else:
                notify_executor(f"[AALC 镜牢] 基建类失败连击 {prior + 1} 次（{key}），已暂停")
    return action


def _dispatch_completion(state: dict, result: dict, now: float) -> str:
    """Separate an accepted request from a successful turn with a matching report."""
    dispatch = result.get("dispatch_id")
    if not dispatch:
        return "independent"
    if dispatch != state.get("dispatch_id"):
        return "mismatched"
    request = state.get("request_id")
    if not request or not state.get("accepted_at") or state.get("analyst_route") != "subscription":
        return "unconfirmed"
    # The report command runs inside the turn. Give it time to finish without
    # holding the coordinator lock for more than a short receipt query.
    response = _orca_json(["agent", "wait", request, "--timeout", "1"], timeout=10)
    receipt = (response or {}).get("result") or {}
    if receipt.get("status") == "done" and receipt.get("outcome") == "success":
        return "success"
    if receipt.get("status") == "timed_out":
        return "pending" if now - state.setdefault("report_seen_at", now) < ANALYZING_TIMEOUT else "overdue"
    if receipt.get("status") in {"refused", "fenced"} or receipt.get("outcome") in {"failed", "error", "cancelled"}:
        return "failed"
    return "unconfirmed"


def _handle_analyzing(state: dict, now: float) -> str:
    """Require a matching analysis receipt. Never treat unrelated pushes as approval."""
    elapsed = now - float(state.get("analyst_dispatched_at", now))
    ticket = state.get("ticket")
    bundle = Path(state["last_bundle"]) if state.get("last_bundle") else None
    result = review.read_json(bundle.with_name("review.json")) if bundle and ticket else {}
    if result and result.get("ticket") == ticket:
        decision = result.get("decision")
        if decision == "blocked":
            notify_executor(f"[AALC 镜牢] {ticket} 分析受阻：{result.get('reason', '')[:240]}")
            return "STALLED"
        base = str(state.get("base_commit") or "")
        commit = result.get("commit") if decision == "fixed" else base
        if (decision not in {"fixed", "unchanged"} or not re.fullmatch(r"[0-9a-f]{40}", str(commit))
                or not re.fullmatch(r"[0-9a-f]{40}", base) or (decision == "fixed" and commit == base)
                or (decision == "unchanged" and (latest_summary(state) or {}).get("outcome") != "completed")):
            return "STALLED"
        completion = _dispatch_completion(state, result, now)
        if completion in {"mismatched", "overdue", "failed"}:
            state["wait_reason"] = {
                "mismatched": "报告对应另一轮投递，保留现场",
                "overdue": "已收到报告，但分析任务仍未结束，保留现场",
                "failed": "已收到报告，但分析任务返回失败，保留现场",
            }[completion]
            notify_executor(f"[AALC 镜牢] {ticket} {state['wait_reason']}")
            return "STALLED"
        if completion == "pending":
            return "ANALYZING"
        fetch = _run([*GIT, "fetch", "origin", "linux-support"], timeout=120)
        if fetch.returncode:
            log("ANALYZING：远端暂不可用，保留回执重试")
            return "ANALYZING"
        remote = _run([*GIT, "rev-parse", "origin/linux-support"]).stdout.strip()
        head = _run([*GIT, "rev-parse", "HEAD"]).stdout.strip()
        if remote != commit or head not in {base, commit} or _run([*GIT, "merge-base", "--is-ancestor", base, commit]).returncode:
            notify_executor(f"[AALC 镜牢] {ticket} 回执版本与当前分支不一致")
            return "STALLED"
        if _run([*GIT, "merge", "--ff-only", commit]).returncode:
            notify_executor(f"[AALC 镜牢] {ticket} 无法快进至已验证版本")
            return "STALLED"
        # Use the freshly verified release for the replay, even after a fast-forward.
        replay = _run([sys.executable, str(ROOT / "scripts/ops/mirror_loop.py"), "replay"], timeout=60)
        if replay.returncode:
            notify_executor(f"[AALC 镜牢] {ticket} 历史故障回放失败，已保留本轮现场")
            return "STALLED"
        state["last_review"] = {
            **result,
            "completion": completion,
            "reviewed_run": Path(state["run_dir"]).name,
            "verified_commit": commit,
        }
        state.pop("report_seen_at", None)
        return "STARTING"

    if state.get("request_id"):
        receipt = _orca_json(["agent", "wait", state["request_id"], "--timeout", "1"], timeout=10)
        result = (receipt or {}).get("result") or {}
        # Pending or ambiguous deliveries must not start a new review.
        if result.get("status") in {"refused", "fenced"} or (
            result.get("status") == "done" and result.get("outcome") in {"failed", "error", "cancelled"}
        ):
            if state.get("delivery_retry"):
                notify_executor("[AALC 镜牢] 分析连续失败两次，保留证据等待处理")
                return "STALLED"
            state["delivery_retry"] = True
            state.pop("request_id", None)
            state.pop("dispatch_id", None)
            state.pop("report_seen_at", None)
            state.pop("accepted_at", None)
            state.pop("accepted_pool", None)
            state["wait_reason"] = "分析任务已确认失败，等待资源恢复"
            return "WAIT_RESOURCES"

    if not ticket and bundle:
        # Pre-upgrade requests had no ticket. Preserve their existing bundle and
        # accept a verified report on it rather than inferring approval from HEAD.
        state["ticket"] = bundle.parent.name
        log(f"ANALYZING：旧交接已绑定 {state['ticket']}，等待本轮回执")
    if elapsed > ANALYZING_TIMEOUT:
        notify_executor(f"[AALC 镜牢] {int(elapsed // 60)} 分钟未收到本轮分析报告，证据已保留")
        return "STALLED"
    log(f"ANALYZING：等待本轮分析回执（{int(elapsed // 60)}min / {ANALYZING_TIMEOUT // 60}min）")
    return "ANALYZING"


def _retry_reviewed_stop(state: dict, summary: dict, games: list[int], *, pack: bool) -> bool:
    """Bind a formerly rejected checkpoint to the reviewed shop or unfinished pack page."""
    from scripts.ops import autoheal
    from scripts.ops import mirror_recovery as recovery
    from scripts.ops.inspect_screen import _managed_probe_display

    source = Path(state.get("run_dir") or "")
    receipt = ({4: "mist_receipt", 5: "rebate_bonus"}.get(summary.get("max_floor"))
               if summary.get("outcome") == recovery.FUSION_STOP and summary.get("team") == 3 else None)
    if ((not pack and not receipt and summary.get("outcome") != recovery.SKILL_REFUSAL) or source.parent != LOOP_DIR or source.is_symlink()
            or not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", source.name) or state.get("recover_from")
            or len(games) != 1 or not game_in_loop_scope(games)):
        return False

    def latest() -> bool:
        return not any(p.name > source.name and p.is_dir() for p in LOOP_DIR.glob("run_*"))

    report = source / "review-case.json"
    case = review.read_json(report)
    prior = case.get("prior_strikes")
    try:
        if (report.is_symlink() or (source / "cycle_summary.json").is_symlink()
                or case.get("run") != source.name or case.get("resume_checked") is not False
                or not case.get("commit") or case["commit"] != state.get("commit_at_launch")
                or case.get("expected") != "STALLED" or not review.replay_case(case)
                or case["issue"] != state.get("previous_issue") or case["issue"] != review.issue_key(summary)
                or case["battles"] != (summary.get("battle_events") or [])
                or case["detail"] != str(summary.get("error_detail") or "")[:500]
                or type(prior) is not int or prior < 0 or state.get("infra_strikes") != prior + 1
                or review.recovery_action(dict(summary, resume_checked=True), case.get("previous_issue"), prior)
                != "STARTING" or not latest()):
            return False
        display = _managed_probe_display()
        if not display or _farm_unit_active() or not _runner_slot_available():
            return False
        info = recovery.checkpoint(source, "endless_15f", review.read_json(source / "cycle_summary.json").get("team"), "full_3")
        if (info.get("source") != source.name or info.get("floor") != summary["max_floor"]
                or (not pack and (info.get("last_scene") != "shop" or info.get("skip_skill_floor") != info["floor"]))
                or info.get("attempt") != 1 or info.get("paused_quote")
                or wd.scan_procs() != ([], games) or _managed_probe_display() != display):
            return False
        if pack:
            from tempfile import TemporaryDirectory

            from scripts.ops import daily_schedule, mirror_pack_cutoff

            review_data = review.read_json(source / "cycle_review.json")
            if ("pack_left" not in info or (daily_schedule.enabled() and daily_schedule.DailyPlan().status() == "pending")
                    or review_data.get("run") != source.name or not isinstance(review_data.get("review"), list)
                    or any(review_data.get(k) != summary[k] for k in ("mode", "outcome", "team", "max_floor"))):
                return False
            with TemporaryDirectory(prefix="aalc-pack-check-") as folder:
                screen, rc = recovery.inspect_screen(display=display, save_path=Path(folder) / "pack.png")
                if rc or not mirror_pack_cutoff.verify(source, info, screen, display):
                    return False
        elif receipt:
            if (info.get(receipt) is not True or info.get("fusion_stop") is not True
                    or not 0 <= time.time() - info["pause_at"] <= 1800
                    or not recovery.pending_receipt_ready(source, info, display)):
                return False
        else:
            if type(info.get("skill_balance")) is not int or info["skill_balance"] < 0:
                return False
            scene, danger = autoheal.probe(display)
            if scene != "lobby" or danger:
                return False
        return (not _farm_unit_active() and _runner_slot_available()
                and latest() and latest_summary(state) == summary and review.read_json(report) == case
                and wd.scan_procs() == ([], games) and game_in_loop_scope(games)
                and _managed_probe_display() == display)
    except (OSError, KeyError, IndexError, TypeError, ValueError, recovery.RecoveryDenied):
        return False


def _close_exhausted_battle(state, now, summary, games):
    """A stopped battle may get one verified settlement, never another normal retry."""
    from scripts.ops import mirror_stop
    from scripts.ops.inspect_screen import _managed_probe_display

    source = Path(state.get("run_dir") or "")
    pending = (summary.get("outcome") == "recovery_denied"
               and str(state.get("wait_reason")).startswith("自动止损已停止，禁止重复领取：止损未核实下一画面"))
    exhausted = (state.get("wait_reason") == "同一层续局次数已达上限"
                 and summary.get("outcome") == "stuck_battle_timeout")
    if (state.get("phase") != "STALLED" or not (pending or exhausted) or state.get("recover_from")
            or state.get("previous_issue") != review.issue_key(summary)
            or source.parent != LOOP_DIR or len(games) != 1 or not game_in_loop_scope(games)
            or _farm_unit_active() or not _runner_slot_available() or load_state() != state):
        return False
    display = _managed_probe_display()
    if not display:
        return False
    if pending:
        from scripts.ops import mirror_recovery as recovery
        prior = recovery._previous_run(source)
        if not prior:
            return False
        origin = review.read_json(prior / "cycle_summary.json")
        info = mirror_stop.capped(prior, origin, recovery.current_game_start(), now)
        if not mirror_stop.pending_award(prior, source, info):
            return False
        source = prior
    elif not mirror_stop.ready(source, summary, display, now):
        return False
    if (load_state() != state or latest_summary(state) != summary or wd.scan_procs() != ([], games)
            or not game_in_loop_scope(games) or _managed_probe_display() != display or _farm_unit_active()):
        return False
    state["recover_from"] = str(source)
    if _launch_runner(state, settle_only=True):
        return True
    state.pop("recover_from", None)
    return False


def _autoheal_stall(state: dict, now: float) -> bool:
    """Retry a STALLED loop with backoff when the game is idle; escalate the rest once."""
    from scripts.ops import autoheal
    from scripts.ops import mirror_recovery as recovery

    summary = latest_summary(state) or {}
    shops = (recovery.SKILL_REFUSAL, recovery.FUSION_STOP)
    shop = (summary.get("outcome") in shops
            or str(state.get("previous_issue") or "").startswith(tuple(k + ":F" for k in shops)))
    pack = (state.get("previous_issue") == "timeout:F15" and summary.get("outcome") == "timeout"
            and state.get("wait_reason") == "中断记录、楼层或队伍不匹配")
    original = load_state() if shop or pack else None
    if (shop or pack) and (state != original or state.get("phase") != "STALLED"):
        return False
    runners, games = wd.scan_procs()
    from scripts.ops import mirror_victory

    if (not runners and len(games) == 1 and state.get("previous_issue") == "recovery_denied:F0"
            and state.get("wait_reason") in (mirror_victory.UNKNOWN_PANEL, mirror_victory.OWNER_CHANGED)
            and game_in_loop_scope(games) and not _farm_unit_active() and _runner_slot_available()
            and state == load_state()):
        from scripts.ops.inspect_screen import _managed_probe_display

        display = _managed_probe_display()
        source = mirror_victory.denied_source(LOOP_DIR, state, now, display)
        if (source and state == load_state() and _managed_probe_display() == display
                and wd.scan_procs() == ([], games) and game_in_loop_scope(games)
                and not _farm_unit_active() and _runner_slot_available()):
            state["recover_from"] = str(source)
            if not _launch_runner(state):
                state.pop("recover_from", None)
            return False
    if not runners and _close_exhausted_battle(state, now, summary, games):
        return False  # the owner was already launched under this loop lock
    rec = autoheal.stall_record(state, now)
    in_scope = bool(games) and game_in_loop_scope(games)
    reason = str(state.get("wait_reason") or "")
    if shop or pack:
        # Respect the normal limits before doing any OCR. An unresolved fusion
        # needs its own panel, and must never fall through to a fresh lobby run.
        action = autoheal.stall_action(rec, now=now, runners=runners, games=games, in_scope=in_scope,
                                       scene=None, danger=[], wait_reason=reason)
        if action != "wait":
            if (action != "farm" and rec.get("attempts", 0) < autoheal.STALL_DAILY_LIMIT
                    and _retry_reviewed_stop(state, summary, games, pack=pack)):
                # Each route has its own checked surface. It cannot start a fresh dungeon.
                action = ("proceed" if pack or summary.get("outcome") == recovery.FUSION_STOP else
                          autoheal.stall_action(rec, now=now, runners=runners, games=games, in_scope=in_scope,
                                                scene="lobby", danger=[], wait_reason=reason))
                if action == "proceed":
                    state["recover_from"] = state["run_dir"]
            else:
                action = "escalate"
        if load_state() != original:
            return False
        scene = "选包续局证据不足" if pack else "商店续局证据不足"
    else:
        scene, danger = autoheal.probe(":2" if in_scope else ":0") if games and not runners else (None, [])
        action = autoheal.stall_action(rec, now=now, runners=runners, games=games,
                                       in_scope=in_scope, scene=scene, danger=danger, wait_reason=reason)
    if action == "escalate":
        autoheal.notify_once("mirror_stalled", f"镜牢协调器卡住且无法自愈：{state.get('wait_reason') or scene}")
    if action == "farm":
        from scripts.ops import farm_chain

        if farm_chain.start_for_starlight(state, latest_summary(state) or {}):
            # start_for_starlight already persisted PAUSED; keep the loop paused
            # so the coordinator never relaunches the 15F runner behind the farm.
            log("autoheal: STALLED 星芒不足，已转困五刷取，协调器保持暂停")
            return False
        save_state(state)
        log(f"tick: STALLED（autoheal=farm 未启动, scene={scene}）")
        return False
    if action not in ("proceed", "close"):
        save_state(state)
        log(f"tick: STALLED（autoheal={action}, scene={scene}, 今日自愈 {rec.get('attempts', 0)} 次）")
        return False
    rec.update(attempts=int(rec.get("attempts", 0)) + 1, last=now)
    state.update(phase="STARTING", wait_reason=None)
    state.pop("backoff_until", None)
    state.pop("cooldown_until", None)
    save_state(state)
    log(f"autoheal: STALLED 自动恢复第 {rec['attempts']} 次（{action}），转入 STARTING")
    return True


def _farm_unit_active() -> bool:
    """Query the farm chain unit; a failed query counts as active so we never double-start."""
    try:
        proc = _run(["systemctl", "--user", "is-active", FARM_UNIT], timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return proc.returncode == 0


def _autoheal_paused_farm(state: dict, now: float) -> bool:
    """Restart the five-floor farm chain that exited while the coordinator is PAUSED."""
    from scripts.ops import autoheal, farm_chain

    rec = autoheal.farm_record(state, now)
    runners, games = wd.scan_procs()
    in_scope = bool(games) and game_in_loop_scope(games)
    scene, danger = autoheal.probe(":2" if in_scope else ":0") if games and not runners else (None, [])
    action = autoheal.paused_farm_action(
        rec, now=now, farm_active=False, runners=runners, games=games,
        in_scope=in_scope, scene=scene, danger=danger,
        wait_reason=str(state.get("wait_reason") or ""))
    if action == "escalate":
        autoheal.notify_once("paused_farm",
                             f"困五刷取链已停止且无法自愈：{state.get('wait_reason') or scene}")
    if action != "farm":
        save_state(state)
        log(f"tick: PAUSED（autoheal={action}, scene={scene}, 今日重试 {rec.get('attempts', 0)} 次）")
        return False
    # Count the attempt before launching so repeated failures hit the daily limit.
    rec.update(attempts=int(rec.get("attempts", 0)) + 1, last=now)
    if farm_chain.start_for_starlight(state, latest_summary(state) or {}):
        # start_for_starlight already persisted PAUSED; keep the loop paused so
        # the coordinator never relaunches the 15F runner behind the farm.
        log("autoheal: 星芒不足，已重启困五刷取链，协调器保持暂停")
        return True
    save_state(state)
    log(f"tick: PAUSED（autoheal=farm 未启动, scene={scene}）")
    return False


def _live_boss_cutoff(state: dict, games: list[int]) -> bool:
    """A verified late boss may keep the same clock after a reviewed cutoff."""
    from scripts.ops import daily_schedule, inspect_screen, mirror_endurance
    from scripts.ops import mirror_recovery as recovery

    source = Path(state["run_dir"])

    def available():
        return (not source.is_symlink() and not _farm_unit_active() and load_state() == state
                and not (daily_schedule.enabled() and daily_schedule.DailyPlan().status() == "pending"))

    try:
        issue = state.get("previous_issue")
        if issue not in ("timeout:F14", "timeout:F15") or source.parent != LOOP_DIR or not available():
            return False
        floor = 14 if issue == "timeout:F14" else 15
        summary = latest_summary(state) or {}
        case = review.read_json(source / "review-case.json")
        report = review.read_json(source / "cycle_review.json")
        if (not mirror_teams.push_matches(summary, exact=True) or summary.get("team") != 3
                or summary.get("outcome") != "timeout" or summary.get("max_floor") != floor
                or summary.get("modules_after") is not None or summary.get("starlight_after") is not None
                or case.get("run") != source.name or case.get("issue") != issue
                or case.get("resume_checked") is not True or case.get("expected") != "STARTING"
                or case.get("battles") != summary.get("battle_events")
                or case.get("decision_version") != review.DECISION_VERSION or not review.replay_case(case)
                or report.get("run") != source.name or not isinstance(report.get("review"), list)
                or any(report.get(k) != summary[k] for k in ("mode", "outcome", "team", "max_floor"))
                or mirror_endurance.boss_cutoff_budget(summary) is None
                or (floor == 14 and summary["floor_decisions"] != compact_decisions(source))):
            return False
        info = recovery.checkpoint(source, "endless_15f", 3, "full_3")
        if (info.get("floor") != floor or not recovery._late_playback(info) or not info.get("confirmed_pack")
                or not 0 <= time.time() - info["interrupted_at"] <= 180):
            return False
        display = inspect_screen._managed_probe_display()
        if not display:
            return False
        # Read only. The child still checks the save and remaining clock under
        # the runner lock. A different wave or an unreadable HUD takes the usual path.
        screen, rc = inspect_screen.inspect_screen(display=display, no_save=True)
        if rc or screen.get("display") != display:
            return False
        start = recovery.current_game_start(candidates=screen["processes"]["limbus"])
        return (recovery.same_battle(info, screen, start) and available()
                and inspect_screen._managed_probe_display() == display and game_in_loop_scope(games)
                and latest_summary(state) == summary and review.read_json(source / "review-case.json") == case
                and (floor == 15 or summary["floor_decisions"] == compact_decisions(source))
                and review.read_json(source / "cycle_review.json") == report
                and 0 <= time.time() - info["interrupted_at"] <= 180)
    except (recovery.RecoveryDenied, OSError, KeyError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        log(f"高层总时限后未核实现场，保留常规续局检查：{exc}")
        return False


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
        if (state.get("paused_phase") == "WAIT_RESOURCES"
                and "星芒" in str(state.get("wait_reason") or "")
                and not _farm_unit_active()):
            _autoheal_paused_farm(state, now)
        else:
            log("tick: 已暂停，跳过")
        return 0
    if phase == "STALLED":
        if not _autoheal_stall(state, now):
            return 0
        phase = "STARTING"
    elif isinstance(state.get("autoheal"), dict):
        state["autoheal"].pop("stalled_at", None)

    runners, games = wd.scan_procs()
    log(f"tick[{phase}]: runners={runners} games={games}")

    if phase in ("BOOTSTRAP", "STARTING"):
        if ensure_game_and_start(state):
            state["phase"] = "RUNNING"
        elif state.get("phase") != "STALLED":
            state["phase"] = "STARTING"
        save_state(state)
        return 0

    if phase == "RUNNING":
        if runners and not _owns_push(state, runners):
            log("RUNNING：未核实本轮十五层控制器，跳过超时、重载和恢复")
            return 0
        if not runners:
            # The runner exited between ticks. Let a starlight shortfall divert
            # to the five-floor farm before any STALLED bookkeeping.
            from scripts.ops import farm_chain

            if farm_chain.start_for_starlight(state, latest_summary(state) or {}):
                log("RUNNING：十五层星芒不足，已转困五刷取，不再进入 STALLED")
                return 0
        if runners and games:
            # 长时间运行只清除崩溃计数。同类失败由有效进度重置。
            run_started_at = float(state.get("run_started_at", 0) or 0)
            if run_started_at and (now - run_started_at) >= FAST_FAIL_SECONDS:
                state.pop("crash_strikes", None)

            run_dir_str = state.get("run_dir")
            if run_dir_str:
                hb_file = Path(run_dir_str) / "last_progress.json"
                if hb_file.is_file():
                    try:
                        hb_data = json.loads(hb_file.read_text(encoding="utf-8"))
                        if int(hb_data.get("progress_seq", 0) or 0) >= 2:
                            state.pop("crash_strikes", None)
                            state.pop("infra_strikes", None)
                            # A turn advance is not proof that a same-floor crash is resolved.
                            # The previous key includes the floor and is consumed on runner exit.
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

                        # The screenshot can take seconds. Do not stop a runner that already moved
                        # or overwrite a completed receipt. Staleness is not the run duration.
                        heartbeat = review.read_json(hb_file)
                        if (not _still_owns_push(state, runners, games)
                                or not isinstance(existing_summary, dict) or existing_summary.get("outcome") not in (None, "running")
                                or any(heartbeat.get(k) != hb_info.get(k) for k in
                                       ("scene", "floor", "progress_seq", "last_progress_at"))):
                            log("取证期间状态已变化，留待下一次核实")
                            return 0
                        started = heartbeat.get("started_at")
                        elapsed = (round(now - started, 2) if type(started) in (int, float)
                                   and 0 < started <= hb_info["last_progress_at"] <= now else None)
                        modules_before_val = existing_summary.get("modules_before", hb_info.get("modules_before"))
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
                            elapsed_sec=elapsed or 0.0,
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
                            **existing_summary,
                            "stalled_scene": hb_info["scene"],
                            "stale_sec": hb_info["stale_sec"],
                            "interrupted_at": now,
                            "floor_decisions": compact_decisions(run_path),
                            "mode": existing_summary.get("mode") or state.get("mode", "endless_15f"),
                            "team": existing_summary.get("team"),
                            "start_floor": existing_summary.get("start_floor", 0),
                            "max_floor": hb_info.get("floor", 0),
                            "outcome": "stuck_stale_heartbeat",
                            "error_detail": stuck_reason,
                            "elapsed_sec": elapsed,
                            "battle_total_time": existing_summary.get("battle_total_time", 0.0),
                            "starlight_before": existing_summary.get("starlight_before"),
                            "starlight_after": existing_summary.get("starlight_after"),
                            "starlight_delta": existing_summary.get("starlight_delta"),
                            "modules_before": modules_before_val,
                            "modules_after": existing_summary.get("modules_after"),
                            "modules_consumed": existing_summary.get("modules_consumed"),
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        }
                        review.write_json(summary_file, stuck_summary)

                        subprocess.run(
                            ["systemctl", "--user", "stop", RUNNER_UNIT],
                            capture_output=True,
                            check=False,
                        )
                        if _still_owns_push(state, runners, games):
                            wd.kill_runner(runners)

                        state["phase"] = "HANDOFF"
                        handoff(state, now)
                        return 0

                    runner_head = str(state.get("runner_git_head") or "").strip()
                    cur_head = _current_git_head()
                    if runner_head and cur_head and cur_head != runner_head:
                        scene = str(hb_info.get("scene", ""))
                        if _reload_boundary(hb_info, now) and not _coordinator_only_change(runner_head, cur_head):
                            from scripts.ops.mirror_recovery import reload_memory_ready

                            # Read the heartbeat last. Ownership checks and history
                            # validation may take long enough for a new dispatch.
                            if ((hb_info["progress_seq"] and not reload_memory_ready(hb_file.parent))
                                    or not _still_owns_push(state, runners, games)):
                                save_state(state)
                                return 0
                            _, latest = check_heartbeat_staleness(hb_file)
                            fields = ("progress_seq", "floor", "scene", "last_progress_at")
                            if (any(latest.get(k) != hb_info[k] for k in fields)
                                    or not _reload_boundary(latest, time.time())):
                                save_state(state)
                                return 0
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
            if not _still_owns_push(state, runners, games):
                return 0
            log("RUNNING：游戏死亡但 runner 存活，收掉 runner 后整体恢复")
            wd.kill_runner(runners)
        new_phase = _handle_runner_dead(state, now, game_lost=not games)
        state["phase"] = new_phase
        save_state(state)
        if new_phase == "HANDOFF":
            handoff(state, now)
        elif (new_phase == "STARTING" and not runners and len(games) == 1
              and state.get("recover_from") and state["recover_from"] == state.get("run_dir")
              and game_in_loop_scope(games)
              and (str(state.get("previous_issue", "")).startswith(("stuck_battle_timeout:F",
                                                                   "exception:SkillQuoteRejected:F"))
                   or _live_boss_cutoff(state, games))
              and wd.scan_procs() == ([], games)):
            # The checkpoint and its review were just saved under loop.lock.
            # Keep STARTING on contention. The child still verifies the live
            # HUD or save and takes the normal exclusive controller lock.
            _launch_runner(state)
        return 0

    if phase == "COOLDOWN":
        if now >= float(state.get("cooldown_until", 0)):
            state["phase"] = "STARTING"
        save_state(state)
        return 0

    if phase in {"HANDOFF", "WAIT_RESOURCES"}:
        handoff(state, now)
        return 0

    if phase in {"DISPATCHING", "ANALYZING"}:
        new_phase = _handle_analyzing(state, now)
        state["phase"] = new_phase
        if new_phase == "STARTING":
            if ensure_game_and_start(state):
                state["phase"] = "RUNNING"
            elif state.get("phase") != "STALLED":
                state["phase"] = "STARTING"
        save_state(state)
        return 0

    log(f"tick: 未知 phase={phase}，保留现场")
    state["phase"] = "STALLED"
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
    if state.get("phase") != "PAUSED":
        state["paused_phase"] = state.get("phase", "STARTING")
    state["phase"] = "PAUSED"
    save_state(state)
    log("已暂停循环（timer 仍在，tick 跳过）")
    return 0


def record_settlement(run: str, offer: Path, received: Path, *, preview: bool = False) -> int:
    """Reconcile only an explicitly named, stopped cycle. Never resume or dispatch here."""
    from scripts.ops.inspect_screen import inspect_screen

    state = load_state()
    initial = latest_summary(state) or {}
    if (state.get("phase") != "PAUSED" or state.get("paused_phase") != "RUNNING"
            or not re.fullmatch(r"run_\d{8}_\d{6}", run)
            or state.get("run_dir") != str(LOOP_DIR / run)
            or initial.get("mode") != "endless_15f" or initial.get("outcome") != "running"):
        return 2
    run_dir = LOOP_DIR / run
    try:
        with (LOOP_DIR.parent / "mirror-runner.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if wd.scan_procs()[0]:
                return 2
            receipt = verify_receipt(run_dir, float(state["run_started_at"]), offer, received)
            live, rc = inspect_screen(no_save=True)
            if (rc or live.get("source") != "live_display" or not live.get("display_alive")
                    or live.get("scene") != "lobby" or live.get("danger_flags")
                    or live["processes"]["ops_runners"] or not live["processes"]["limbus"]
                    or wd.scan_procs()[0] or load_state() != state
                    or initial != latest_summary(state) or (initial.get("max_floor") or 0) > receipt["floor"]):
                return 2
            if not preview:
                state.update(manual_settlement=receipt, paused_phase="HANDOFF")
                save_state(state)
                try:
                    from scripts.ops.run_metrics import record_and_refresh

                    record_and_refresh(run_dir)
                except Exception as exc:
                    log(f"指标账本/趋势图更新失败（已忽略）: {exc}")
            sys.stdout.write(json.dumps({"preview": preview, "phase": "PAUSED", "outcome": "forfeited",
                                         "receipt": receipt}, ensure_ascii=False) + "\n")
            return 0
    except (KeyError, ValueError, OSError, TypeError, subprocess.TimeoutExpired) as exc:
        sys.stderr.write(f"无法确认结算记录: {exc}\n")
        return 2


def resume() -> int:
    state = load_state()
    if state.get("phase") == "PAUSED":
        state["phase"] = state.pop("paused_phase", "STARTING")
        save_state(state)
        log("已恢复循环")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AALC mirror 15F analyst closed-loop coordinator.")
    commands = {"tick": tick, "status": status, "proceed": proceed,
                "redispatch": redispatch, "pause": pause, "resume": resume}
    parser.add_argument("command", nargs="?", default="tick", choices=[*commands, "report", "replay", "record-settlement"])
    parser.add_argument("--run", default="")
    parser.add_argument("--offer", type=Path)
    parser.add_argument("--received", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--ticket", default="")
    parser.add_argument("--dispatch-id", default="")
    parser.add_argument("--triage-verdict", choices=["accepted", "corrected"], default="")
    parser.add_argument("--decision", choices=["fixed", "unchanged", "blocked"])
    parser.add_argument("--commit", default="")
    parser.add_argument("--reason", default="")
    args = parser.parse_args()
    if args.command == "record-settlement":
        if not args.run or not args.offer or not args.received:
            parser.error("record-settlement requires --run, --offer and --received")
    elif args.run or args.offer or args.received or args.preview:
        parser.error("settlement arguments require record-settlement")
    if args.command == "replay":
        result = review.replay_history(LOOP_DIR)
        sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        return int(bool(result["failures"]))
    if args.command == "status":
        return status()
    LOOP_DIR.mkdir(parents=True, exist_ok=True)
    with (LOOP_DIR / "loop.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.command == "record-settlement":
            return record_settlement(args.run, args.offer, args.received, preview=args.preview)
        if args.command == "report":
            return report(args.ticket, args.decision, args.reason, args.commit, args.dispatch_id, args.triage_verdict)
        return commands[args.command]()


if __name__ == "__main__":
    sys.exit(main())
