"""Read-only game and run measurements. Store only the latest local validation snapshot."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil
from PIL import Image

from scripts.ops.game_runtime import BACKUPS, LOG_BYTES, STATE
from scripts.ops.mirror_state import read_json, write_json
from scripts.ops.watchdog_mirror import ROOT, scan_procs

TURN = re.compile(rb"\[ExtremeBattle F(\d+) T\d+\] cols=.*?\(wave=([\d?/]+) game_turn=([\d?]+)\)")
SOAK_SEC = 41 * 3600


def read_turns(log_path: Path) -> dict[int, list[int]]:
    """Only count comparable extreme-selection lines. Missing samples are not successful reads."""
    counts = {}
    if log_path.is_file():
        with log_path.open("rb") as stream:
            for line in stream:
                if m := TURN.search(line):
                    floor = int(m[1])
                    bucket = counts.setdefault(floor, [0, 0])
                    bucket[0] += int(b"?" not in m[2] + m[3])
                    bucket[1] += 1
    return counts


def live_start():
    _, games = scan_procs()
    if len(games) != 1:
        return None
    try:
        proc = psutil.Process(games[0])
        argv = proc.cmdline()
        if "-logFile" not in argv:
            return None
        dest = argv[argv.index("-logFile") + 1]
        pipe = STATE / dest.split(chr(92))[-1]
        if not pipe.is_fifo() or dest != "Z:" + str(pipe).replace("/", chr(92)):
            return None
        return proc.create_time()
    except (psutil.Error, IndexError, OSError):
        return None


def baseline(session):
    prev = session.get("previous") or {}
    if not prev.get("dump") or not prev.get("crashed"):
        return None
    base = Path(prev["dump"])
    if not base.is_file() or len(base.parents) < 7:
        return None
    log = base.parents[6] / "LocalLow/ProjectMoon/LimbusCompany/Player.log"
    if not log.is_file() or log.stat().st_mtime != prev.get("mtime"):
        return None
    try:
        born = int(subprocess.check_output(["stat", "-c", "%W", str(log)], text=True, timeout=3))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    end = prev["mtime"]
    if not 0 < born < end or abs(base.stat().st_mtime - end) > 60:
        return None
    return {
        "renderer": prev["renderer"],
        "start": born,
        "end": end,
        "seconds": end - born,
        "crashes": 1,
        "legacy": True,
    }


def session_windows(sessions, now, started):
    windows = []
    if sessions and (old := baseline(sessions[0])):
        windows.append(old)
    for index, session in enumerate(sessions):
        if session.get("observed") not in ("Direct3D 11", "Direct3D 12"):
            continue
        start = session["started_at"]
        live = (
            index == len(sessions) - 1
            and started is not None
            and start - 1 <= started <= start + 120
            and not session.get("ended_at")
            and not session.get("interrupted")
        )
        if live:
            start = max(start, started)
        end = now if live else session.get("ended_at") or session.get("last_output_at") or start
        dump = (session.get("final") or {}).get("dump_time", 0)
        crashed = bool(session.get("crash_at") or start <= dump <= end + 5)
        duration = max(0, end - start)
        windows.append(
            dict(
                renderer=session["observed"],
                start=start,
                end=end,
                seconds=round(duration, 1),
                live=live,
                crashes=int(crashed),
                suppressed=session.get("suppressed", 0),
                raw_bytes=session.get("bytes_read", 0),
                last_output=session.get("last_output_at"),
                soak_passed=bool(
                    live and session["observed"] == "Direct3D 11" and duration >= SOAK_SEC and not crashed
                ),
            )
        )
    return windows


def resolution(folder):
    for name in ("lobby_before.png", "resume_before.png", "lobby_after.png"):
        try:
            with Image.open(folder / name) as frame:
                return "%dx%d" % frame.size
        except OSError:
            continue
    return "unknown"


def compare(ops, windows):
    """Group wall time by renderer, mode, team, floor, and actual captured resolution."""
    grouped = {}
    for path in sorted(ops.glob("**/cycle_summary.json")):
        run = path.parent
        s = read_json(path)
        h = read_json(run / "last_progress.json")
        t = h.get("started_at")
        if not t:
            continue
        matches = [w for w in windows if w["start"] <= t <= w["end"]]
        if len(matches) != 1:
            continue
        w = matches[0]
        status = s.get("outcome")
        if status in ("running", None, "recovery_denied", "lobby_ocr_failed", "stopped_low_modules"):
            continue
        duration = s.get("elapsed_sec") or 0
        if not duration:
            continue
        key = (w["renderer"], s.get("mode"), s.get("team"), s.get("max_floor"), resolution(run))
        b = grouped.setdefault(
            key,
            dict(
                renderer=key[0],
                mode=key[1],
                team=key[2],
                floor=key[3],
                resolution=key[4],
                segments=0,
                settlements=0,
                run_sec=0,
                full_clear_sec=[],
                timeouts=0,
                retries=0,
                retry_samples=0,
                readable=0,
                sampled=0,
                confirmed_net_starlight=[],
            ),
        )
        b["segments"] += 1
        b["run_sec"] += duration
        b["timeouts"] += int(status in {"timeout", "stuck_battle_timeout"})
        for event in s.get("battle_events") or []:
            if type(event.get("battle_restarts")) is int:
                b["retries"] += event["battle_restarts"]
                b["retry_samples"] += 1
        seen, total = read_turns(run.with_suffix(".log")).get(key[3], (0, 0))
        b["readable"] += seen
        b["sampled"] += total
        if (
            status == "completed"
            and isinstance(s.get("modules_after"), int)
            and (s.get("modules_before") or 0) > s["modules_after"]
        ):
            b["settlements"] += 1
            if not s.get("recovery") and not s.get("start_floor") and not (run / "resume_before.png").exists():
                b["full_clear_sec"].append(duration)
            if isinstance(s.get("starlight_after"), int) and isinstance(s.get("entry_starlight"), int):
                b["confirmed_net_starlight"].append(s["starlight_after"] - s["entry_starlight"])
    for b in grouped.values():
        if not b["retry_samples"]:
            b["retries"] = None
        b["settlements_per_hour"] = round(3600 * b["settlements"] / b["run_sec"], 3)
        b["turn_read_pct"] = round(100 * b["readable"] / b["sampled"], 1) if b["sampled"] else None
    return list(grouped.values())


def snapshot():
    sessions = read_json(STATE / "sessions.json").get("sessions", [])
    now = time.time()
    windows = session_windows(sessions, now, live_start())
    for w in windows:
        w["crashes_per_hour"] = round(3600 * w["crashes"] / w["seconds"], 5) if w["seconds"] else None
    disk = sum(p.stat().st_size for p in STATE.glob("player.log*") if p.is_file())
    return dict(
        checked_at=now,
        sessions=windows,
        player_log_bytes=disk,
        rotation_budget=LOG_BYTES * (1 + BACKUPS),
        cohorts=compare(ROOT / "logs/ops", windows),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = snapshot()
    if args.save:
        write_json(STATE / "validation.json", result)
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
