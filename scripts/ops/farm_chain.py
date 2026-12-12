"""Continue verified five-floor clears, reviewing each result before launching the next."""

from __future__ import annotations

import argparse
import fcntl
import subprocess
import sys
import time
from pathlib import Path

import psutil

from scripts.ops import mirror_loop as loop
from scripts.ops.daily_refill import due, game_day
from scripts.ops.inspect_screen import inspect_screen
from scripts.ops.mirror_report import review_cycle
from scripts.ops.mirror_state import read_json
from scripts.ops.run_mirror_cycle import _emit

OPS = loop.ROOT / "logs" / "ops"


def next_launch(s):
    """A timeout, missing debit, or low module balance is not a clean farm completion."""
    if (
        s.get("mode") != "farm_hard"
        or s.get("team") not in (1, 2)
        or s.get("outcome") != "completed"
        or (s.get("max_floor") or 0) < 5
        or (s.get("modules_after") or 0) < 10
        or (s.get("modules_before") or 0) <= s["modules_after"]
    ):
        return None
    start, last = s.get("entry_starlight"), s.get("last_map_starlight")
    if isinstance(last, int) and last >= 1100:
        if not isinstance(start, int) or not start - 30 <= last <= start + 250:
            return None
        return "endless_15f", 2
    return "farm_hard", 3 - s["team"]


def free_lobby(stamp):
    if loop.STATE_PATH.stat().st_mtime_ns != stamp or loop.load_state().get("phase") != "PAUSED":
        return False
    d, rc = inspect_screen(display=":2", no_save=True)
    return (
        not rc
        and d.get("scene") == "lobby"
        and not d["danger_flags"]
        and not d["processes"]["ops_runners"]
        and bool(d["processes"]["limbus"])
        and loop._runner_slot_available()
    )


def complete_daily_refills():
    if not due(game_day(), 3):
        return
    out = OPS / time.strftime("refill_%Y%m%d_%H%M%S")
    subprocess.run(
        [sys.executable, "-u", "scripts/ops/run_daily_once.py", "--refill-only", "--out-dir", str(out)],
        cwd=loop.ROOT,
        check=True,
        timeout=180,
    )


def follow(run_dir, stamp):
    while True:
        summary = read_json(run_dir / "cycle_summary.json")
        if summary.get("mode") != "farm_hard" or not (report := review_cycle(run_dir, summary)):
            raise RuntimeError(f"未确认本局已结束，保留现场 {run_dir.name}")
        _emit(f"{run_dir.name} {report['review']}")
        plan = next_launch(summary)
        with (loop.LOOP_DIR / "loop.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not free_lobby(stamp):
                _emit("调度状态已变或未回空闲大厅，保留现场")
                return 0
            complete_daily_refills()
            if not plan:
                _emit("未满足下一轮启动条件，停止刷取")
                return 0
            mode, team = plan
            if mode == "endless_15f":
                return loop.proceed()
            run_dir = OPS / time.strftime("farm_%Y%m%d_%H%M%S")
            run_dir.mkdir(exist_ok=False)
            _emit(f"新局 {run_dir.name} 队伍 {team}")
            with run_dir.with_suffix(".log").open("x") as log:
                runner = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "scripts/ops/run_mirror_cycle.py",
                        "--mode",
                        mode,
                        "--team",
                        str(team),
                        "--starlight-preset",
                        "value",
                        "--min-modules",
                        "10",
                        "--max-minutes",
                        "120",
                        "--out-dir",
                        str(run_dir),
                    ],
                    cwd=loop.ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        runner.wait()
        s = read_json(run_dir / "cycle_summary.json")
        if s.get("outcome") and s["outcome"] != "running":
            with (loop.ROOT / ".agents/mirror_marathon_log.md").open("a") as out:
                out.write(
                    f"\n- {time.strftime('%Y-%m-%d %H:%M')} {run_dir.name} 困难镜牢，队伍 {team}，"
                    f"{s['outcome']}，最高 {s.get('max_floor')} 层，模块 {s.get('modules_before')} → "
                    f"{s.get('modules_after')}，末次地图星芒 {s.get('last_map_starlight')}。\n"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after", type=Path, required=True, help="Farm directory to review before proceeding")
    parser.add_argument("--wait-pid", type=int, help="Wait for the previous supervisor to release control")
    args = parser.parse_args()
    run_dir = args.after.resolve()
    if run_dir.parent != OPS or not run_dir.name.startswith("farm_"):
        parser.error("--after must be a farm directory under logs/ops")
    stamp = loop.STATE_PATH.stat().st_mtime_ns
    if args.wait_pid:
        owner = psutil.Process(args.wait_pid)
        _emit(f"等待 {run_dir.name} 退出，局后复盘并检查今日换体")
        owner.wait()
    return follow(run_dir, stamp)


if __name__ == "__main__":
    sys.exit(main())
