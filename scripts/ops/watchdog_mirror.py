#!/usr/bin/env python3
"""AALC 镜牢看门狗：单 tick 检查，由 systemd user timer 每 5 分钟调用一次。

背景：Orca 驱逐 agent 会话时按 cgroup 整窝查杀（`orca-daemon-*.scope`），
会连带杀死 gamescope/游戏与 run_mirror_cycle runner（setsid 无法幸免）。
本看门狗运行在独立的 systemd user unit 中（与 Orca scope 解耦），
发现游戏或 runner 死亡时自动恢复，并把 runner 用 `systemd-run --user`
启动到独立 transient unit，使其同样不受 Orca 生命周期影响。

另一个实测坑（2026-12-11）：oneshot 服务结束时 systemd 会清理该服务
cgroup 内的全部残留进程（连 setsid 子进程也杀）。因此恢复游戏必须经
`systemd-run --user --scope` 把 relaunch 链放进独立 scope
（app.slice/aalc-game-relaunch.scope），否则游戏会在看门狗退出瞬间被
连锅端（曾导致 LOBBY_READY 后数秒游戏暴毙）。

用法（手动单次）: .venv/bin/python scripts/ops/watchdog_mirror.py
自动（推荐）: systemctl --user start aalc-mirror-watchdog.service（timer 每 5 分钟触发）
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ops import managed_display  # noqa: E402

PY = ROOT / ".venv/bin/python"
WD_DIR = ROOT / "logs" / "ops" / "watchdog"
STATE_PATH = WD_DIR / "state.json"
LOG_PATH = WD_DIR / "watchdog.log"

RUNNER_UNIT = "aalc-mirror-runner"
GAME_SCOPE_UNIT = "aalc-game-relaunch"
RUNNER_SCRIPT = ROOT / "scripts" / "ops" / "run_mirror_cycle.py"
RUNNER_ARGS = [
    "--mode", "endless_15f",
    "--team", "3",
    "--starlight-preset", "full_3",
    "--min-modules", "20",
    "--max-minutes", "210",
]

FAST_FAIL_SECONDS = 240          # runner 启动后 4 分钟内死亡 => 视为 PRE_CHECK 秒退
BACKOFF_FAST_FAIL = 30 * 60      # 秒退后暂停 30 分钟（模块不足等场景）
BACKOFF_RELAUNCH_FAIL = 15 * 60  # 连续重启游戏失败后暂停 15 分钟
RELAUNCH_TIMEOUT = 420           # relaunch_and_login 最长等待（秒）
UPDATE_TIMEOUT = 900             # launch_isolated_limbus --ensure-updated 最长等待（秒）

# isolated_display.py 同款包装进程，避免把 gamescope 包装链误判为游戏本体
_GAME_WRAP_TOKENS = ("gamescopereaper", "srt-bwrap", "pv-adverb", "proton", "python", "gamescope")


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    sys.stderr.write(line + "\n")
    sys.stderr.flush()
    WD_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_state(state: dict) -> None:
    WD_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def is_runner_argv(argv: list[str], names: tuple[str, ...] = (RUNNER_SCRIPT.name,)) -> bool:
    """Match the interpreter's script argument, never a shell, editor or log viewer."""
    if not argv or not Path(argv[0]).name.startswith("python"):
        return False
    for arg in argv[1:]:
        if arg in {"-c", "-m"}:
            return False
        if not arg.startswith("-"):
            return Path(arg).name in names
    return False


def scan_procs() -> tuple[list[int], list[int]]:
    """扫描 /proc，返回 (runner_pids, game_pids)。看门狗自身 cmdline 不含匹配串。"""
    my_pid = os.getpid()
    runners: list[int] = []
    games: list[int] = []
    for pid_dir in Path("/proc").iterdir():
        if not pid_dir.name.isdigit():
            continue
        pid = int(pid_dir.name)
        if pid == my_pid:
            continue
        try:
            raw = (pid_dir / "cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        argv = [a.decode("utf-8", errors="replace") for a in raw.split(b"\x00") if a]
        if is_runner_argv(argv):
            runners.append(pid)
            continue
        if argv:
            argv0 = argv[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
            if argv0 == "limbuscompany.exe" and not any(tok in argv0 for tok in _GAME_WRAP_TOKENS):
                games.append(pid)
    return runners, games


def kill_runner(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        alive = [p for p in pids if Path(f"/proc/{p}").exists()]
        if not alive:
            return
        time.sleep(1)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def relaunch_game() -> bool:
    """调用 relaunch_and_login.py；exit 2（维护/旧客户端）时先 --ensure-updated 再重试一次。

    关键：必须经 `systemd-run --user --scope` 启动。看门狗是 oneshot 服务，
    服务结束时 systemd 会清理其 cgroup 内所有残留进程（setsid 只换会话、
    换不了 cgroup，实测连 setsid 子进程都被杀）——游戏整条启动链若是本服务
    的子进程，会在服务退出瞬间被连锅端。--scope 是被动容器，进程存活期间
    scope 常驻，服务退出互不影响。
    """

    def _once() -> tuple[int, str]:
        # Never tear down a newly recovered game while a previous scope drains.
        for _ in range(20):
            if scan_procs()[1]:
                return 1, "Existing game detected, no relaunch"
            unit = subprocess.run(["systemctl","--user","is-active",f"{GAME_SCOPE_UNIT}.scope"],
                                  capture_output=True, text=True, check=False)
            if unit.stdout.strip() in {"inactive", "failed", "unknown"}:
                break
            time.sleep(.5)
        else:
            return 1, "Previous gamescope still active"
        display = managed_display.free_display()
        if not display:
            return 1, "No free isolated display"
        proc = subprocess.run(
            [
                "systemd-run", "--user", "--scope", "--quiet",
                f"--unit={GAME_SCOPE_UNIT}",
                str(PY), str(ROOT / "scripts" / "ops" / "relaunch_and_login.py"),
                "--launch-hint" if managed_display.enabled() else "--display", display,
            ],
            cwd=str(ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=RELAUNCH_TIMEOUT,
            check=False,
        )
        lines = (proc.stdout or "").strip().splitlines()
        binding = [line for line in lines[:-3] if line.startswith("Managed launch hint=")]
        tail = "\n".join(binding[:1] + lines[-3:])
        return proc.returncode, tail

    try:
        rc, tail = _once()
        log(f"relaunch_and_login rc={rc} | {tail}")
        if rc == 2:
            log("exit=2 维护/旧客户端，执行 --ensure-updated 后重试")
            subprocess.run(
                [str(PY), str(ROOT / "scripts" / "launch_isolated_limbus.py"), "--ensure-updated"],
                cwd=str(ROOT),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=UPDATE_TIMEOUT,
                check=False,
            )
            rc, tail = _once()
            log(f"retry relaunch rc={rc} | {tail}")
        return rc == 0
    except subprocess.TimeoutExpired:
        log("relaunch_and_login 超时")
        return False


def wait_display_ready(timeout: float = 30.0) -> bool:
    """等待游戏所在隔离显示的 X socket 就绪（relaunch 到 LOBBY_READY 后偶有竞态）。"""
    display = managed_display.active()
    if not display:
        return False
    socket_path = Path("/tmp/.X11-unix") / f"X{display[1:]}"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if socket_path.exists():
            return True
        time.sleep(1)
    return False


def launch_runner() -> bool:
    """用 systemd-run --user 启动 runner（独立 transient unit，脱离 Orca cgroup）。"""
    subprocess.run(["systemctl", "--user", "stop", RUNNER_UNIT], capture_output=True, check=False)
    subprocess.run(["systemctl", "--user", "reset-failed", RUNNER_UNIT], capture_output=True, check=False)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = WD_DIR / f"run_{stamp}"
    log_path = WD_DIR / f"run_{stamp}.log"
    inner = (
        f"exec {PY} {RUNNER_SCRIPT} {' '.join(RUNNER_ARGS)} "
        f"--out-dir {out_dir} >> {log_path} 2>&1"
    )
    cmd = [
        "systemd-run", "--user", "--collect", "--quiet",
        f"--unit={RUNNER_UNIT}",
        "--description=AALC mirror 15F auto farm (watchdog)",
        f"--working-directory={ROOT}",
        "/bin/sh", "-c", inner,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        log(f"systemd-run 启动失败 rc={proc.returncode}: {proc.stderr.strip()}")
        return False
    time.sleep(2)
    active = subprocess.run(
        ["systemctl", "--user", "is-active", RUNNER_UNIT], capture_output=True, text=True, check=False
    ).stdout.strip()
    pid = subprocess.run(
        ["systemctl", "--user", "show", "-p", "MainPID", "--value", RUNNER_UNIT],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    log(f"runner 已启动 unit={RUNNER_UNIT} active={active} pid={pid} out_dir={out_dir} log={log_path}")
    return active == "active"


def main() -> int:
    WD_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    now = time.time()

    backoff_until = float(state.get("backoff_until", 0))
    if backoff_until > now:
        log(f"处于退避期（{int(backoff_until - now)}s 后恢复），跳过本 tick")
        return 0

    runners, games = scan_procs()
    log(f"tick: runner_pids={runners} game_pids={games}")

    if runners and games:
        state["consecutive_relaunch_fail"] = 0
        save_state(state)
        return 0

    if runners and not games:
        # 游戏死了 runner 还活着：先收掉 runner 再整体恢复
        log("游戏进程缺失但 runner 存活，终止 runner 后整体恢复")
        kill_runner(runners)
        runners = []

    if not runners and not games:
        # 游戏+runner 同灭（Orca evict 典型场景）：重启游戏再拉起 runner
        ok = relaunch_game()
        if not ok:
            fails = int(state.get("consecutive_relaunch_fail", 0)) + 1
            state["consecutive_relaunch_fail"] = fails
            if fails >= 2:
                state["backoff_until"] = time.time() + BACKOFF_RELAUNCH_FAIL
                log(f"连续 {fails} 次重启游戏失败，退避 {BACKOFF_RELAUNCH_FAIL // 60} 分钟")
            save_state(state)
            return 0
        state["consecutive_relaunch_fail"] = 0
        state.pop("backoff_until", None)
        if not wait_display_ready():
            log("警告：:2 显示套接字 30s 内未就绪，仍尝试拉起 runner")
        if launch_runner():
            state["last_runner_launch"] = time.time()
        save_state(state)
        return 0

    # 游戏存活、runner 死亡
    last_launch = float(state.get("last_runner_launch", 0))
    if last_launch and now - last_launch < FAST_FAIL_SECONDS:
        state["backoff_until"] = time.time() + BACKOFF_FAST_FAIL
        save_state(state)
        log(f"runner 启动 {int(now - last_launch)}s 内即退出（疑似 PRE_CHECK 秒退），退避 {BACKOFF_FAST_FAIL // 60} 分钟")
        return 0
    if launch_runner():
        state["last_runner_launch"] = time.time()
    state.pop("backoff_until", None)
    save_state(state)
    return 0


if __name__ == "__main__":
    sys.exit(main())
