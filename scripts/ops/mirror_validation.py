"""Read-only game and run measurements. Store only the latest local validation snapshot."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import psutil
from PIL import Image

from module.expert.battle_telemetry import iter_battles
from scripts.ops.game_runtime import BACKUPS, LOG_BYTES, STATE
from scripts.ops.mirror_credit import (
    archived_push_clear,
    farm_debit_candidate,
    verified_debit_interval,
    verified_farm_interval,
)
from scripts.ops.mirror_report import settlement_timing, turn_evidence
from scripts.ops.mirror_state import read_json, write_json
from scripts.ops.watchdog_mirror import ROOT, scan_procs

SOAK_SEC = 41 * 3600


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
        "crash_at": end,
        "dump": str(base),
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
        final = session.get("final") or {}
        dump = final.get("dump_time", 0)
        own_dump = start <= dump <= end + 5
        crash_at = session.get("crash_at") or (dump if own_dump else None)
        crashed = bool(crash_at)
        duration = max(0, end - start)
        windows.append(
            dict(
                renderer=session["observed"],
                engine=session.get("engine"),
                first_signal=session.get("first_signal"),
                crash_at=crash_at,
                dump=final.get("dump") if own_dump else None,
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


def add_mirror_context(window, run, heartbeat, summary):
    """Keep the last observed scene and its age. A quiet lobby can follow hours later."""
    cutoff = min(window["end"], window.get("crash_at") or window["end"])
    start = heartbeat["started_at"]
    samples = [
        *(heartbeat.get("recent_transitions") or []),
        dict(timestamp=heartbeat.get("last_touch_at"), scene=heartbeat.get("scene"), floor=heartbeat.get("floor")),
    ]
    for event in samples:
        if not isinstance(event, dict):
            continue
        at = event.get("timestamp")
        if type(at) not in (int, float) or not start <= at <= cutoff or not event.get("scene"):
            continue
        if at <= window.get("last_mirror_observation", {}).get("at", 0):
            continue
        window["last_mirror_observation"] = dict(
            at=at, age_sec=round(cutoff - at, 2), run=run.name, scene=event["scene"],
            floor=event.get("floor"), team=summary.get("team"), mode=summary.get("mode"),
        )
    resume = summary.get("recovery") or {}
    confirmed, stopped = resume.get("confirmed_at"), resume.get("interrupted_at")
    if (
        resume.get("resumed_scene") in {"battle", "mirror_map", "shop"}
        and type(confirmed) in (int, float) and type(stopped) in (int, float)
        and 0 < stopped <= confirmed <= start and window["start"] <= confirmed <= cutoff
        and resume.get("team") == summary.get("team") and resume.get("mode") == summary.get("mode")
        and resume.get("source")
    ):
        window.setdefault("recoveries", []).append(dict(
            source=resume["source"], run=run.name, floor=resume.get("floor"),
            scene=resume["resumed_scene"], recovery_sec=round(confirmed - stopped, 2),
        ))


def resolution(folder):
    for name in ("lobby_before.png", "resume_before.png", "lobby_after.png"):
        try:
            with Image.open(folder / name) as frame:
                return "%dx%d" % frame.size
        except OSError:
            continue
    return "unknown"


def _roster_history(path):
    try:
        with path.open(encoding="utf-8", errors="replace") as lines:
            for row in iter_battles(lines):
                try:
                    yield datetime.fromisoformat(row["ts"]).timestamp(), row
                except (KeyError, TypeError, ValueError, OverflowError, OSError):
                    continue
    except OSError:
        return


def _prior_rosters(summary, started, history):
    """Use older telemetry only when the entire recorded fight set reconciles."""
    metrics = summary["telemetry"]
    count = metrics.get("battles_count")
    if (summary.get("mode") != "farm_hard" or summary.get("team") not in (1, 2)
            or type(summary.get("max_floor")) is not int or not 1 <= summary["max_floor"] <= 5
            or type(count) is not int or count <= 0
            or metrics.get("extreme_battles_count") != 0):
        return None
    rows = [r for at, r in history if started <= at <= started + summary["elapsed_sec"]]
    if len(rows) != count:
        return None
    for row in rows:
        alive = row.get("post_alive")
        if (row.get("source") != "legacy_battle" or "post_alive" not in row
                or (alive is not None and (type(alive) is not int or not 0 <= alive <= 12))
                or type(row.get("floor")) is not int or not 1 <= row["floor"] <= summary["max_floor"]
                or type(row.get("elapsed_sec")) not in (int, float)
                or not 0 < row["elapsed_sec"] <= summary["elapsed_sec"]):
            return None
    times = [r["elapsed_sec"] for r in rows]
    # Each row is rounded to 0.01s, the original controller total only once.
    if (type(summary.get("battle_total_time")) not in (float, int)
            or not math.isfinite(summary["battle_total_time"])
            or abs(sum(times) - summary["battle_total_time"]) > (count + 1) * .005
            or round(sum(times) / count, 2) != metrics.get("avg_battle_sec")
            or max(times) != metrics.get("max_battle_sec")):
        return None
    return sum(r["post_alive"] is not None for r in rows), count


def _strategy(summary):
    """A rotation slot can run different formations and gift strategies across builds."""
    fields = {}
    for name in ("farm_profile", "farm_policy", "formation_number", "gift_systems", "starlight_preset"):
        value = summary.get(name)
        if value is None:
            continue
        if name == "gift_systems":
            valid = isinstance(value, list) and value and all(isinstance(v, str) and v.strip() for v in value)
        elif name == "formation_number":
            valid = type(value) is int and value > 0
        else:
            valid = isinstance(value, str) and value.strip()
        fields[name] = value if valid else None
    return fields


def _same_farm_strategy(row, paths, index, strategy, size):
    """The receipt links adjacent saves. Check each segment before crediting a specific setup."""
    if row["cost"] != 5 or row["reopened"] <= row["opened"] or None in strategy.values():
        return False
    while paths[index].parent.name != row["source"]:
        if not index:
            return False
        index -= 1
        # verified_farm_interval proved this attempt never started a segment.
        if paths[index].parent.name == row.get("cancelled_quote_source"):
            continue
        if _strategy(read_json(paths[index])) != strategy or resolution(paths[index].parent) != size:
            return False
    return True


def _interval_run(row):
    elapsed = row["reopened"] - row["opened"]
    return dict(source=row["source"], run=row["run"], team=row["team"],
                elapsed_sec=round(elapsed, 2), net_starlight=row["delta"],
                net_starlight_per_hour=round(3600 * row["delta"] / elapsed, 2) if elapsed > 0 else None)


def _entry_to_entry(intervals):
    """Pool only verified intervals for this configuration, including the time between controllers."""
    rows = sorted(intervals, key=lambda item: item["opened"])
    seconds = sum(r["reopened"] - r["opened"] for r in rows)
    net = sum(r["delta"] for r in rows)
    return dict(runs=[_interval_run(r) for r in rows], elapsed_sec=round(seconds, 2), settlements=len(rows),
                resumed_settlements=sum(r["run"] != r["source"] for r in rows), net_starlight=net,
                net_starlight_per_hour=round(3600 * net / seconds, 2))


def _farm_sequences(intervals):
    """Time consecutive paid clears including recovery, idle and handoff time.

    Only the very same entry frame joins two intervals. A gap in attribution
    starts a separate sample, never a shorter denominator for the whole chain.
    """
    sequences = []
    last = None
    for row in sorted(intervals, key=lambda item: item["opened"]):
        if row["cost"] != 5 or row["reopened"] <= row["opened"]:
            continue
        first = (row["source"], row["opened"], row["opening"], row["first_hash"])
        if first != last:
            sequences.append(dict(start=row["opened"], opening=row["opening"], runs=[]))
        seq = sequences[-1]
        seq["runs"].append(_interval_run(row))
        seq.update(end=row["reopened"], closing=row["closing"], following=row["following"])
        last = (row["following"], row["reopened"], row["closing"], row["next_hash"])
    for seq in sequences:
        seconds = seq["end"] - seq["start"]
        clears = len(seq["runs"])
        resumed = sum(r["run"] != r["source"] for r in seq["runs"])
        net = seq["closing"] - seq["opening"]
        seq.update(elapsed_sec=round(seconds, 2), settlements=clears, resumed_settlements=resumed,
                   modules_spent=5 * clears, net_starlight=net, settlements_per_hour=round(3600 * clears / seconds, 3),
                   net_starlight_per_hour=round(3600 * net / seconds, 2))
    return sequences


def compare(ops, windows, *, save_credit=False, history_path=None):
    """Group by renderer, mode, rotation, floor, captured resolution and recorded strategy."""
    for window in windows:
        window.pop("last_mirror_observation", None)
        window.pop("recoveries", None)
        window.pop("verified_farm_sequences", None)
    intervals = {id(w): [] for w in windows}
    by_strategy = {}
    grouped = {}
    history = None
    def launch_order(path):
        # The coordinator writes to mirror_loop/run_<stamp>, the farm to
        # farm_<stamp>. Keep failed launches in the sequence even without a heartbeat.
        folder = path.parent
        if folder.parent == ops / "mirror_loop" and folder.name.startswith("run_"):
            return ops / ("farm_" + folder.name[4:]) / path.name
        return path

    reports = sorted(ops.glob("**/cycle_summary.json"))
    paths = sorted(reports, key=launch_order)
    starts = Counter(map(launch_order, paths))
    # Two workers with the same launch stamp are not a verified sequence.
    pairs = {
        path: i for i, (path, nxt) in enumerate(zip(paths, paths[1:]))
        if starts[launch_order(path)] == starts[launch_order(nxt)] == 1
    }
    # Preserve existing cohort order. Only cross-run proof uses launch order.
    for path in reports:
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
        add_mirror_context(w, run, h, s)
        status = s.get("outcome")
        if status in ("running", None, "recovery_denied", "lobby_ocr_failed", "stopped_low_modules"):
            continue
        duration = s.get("elapsed_sec") or 0
        if not duration:
            continue
        strategy = _strategy(s)
        key = (w["renderer"], s.get("mode"), s.get("team"), s.get("max_floor"), resolution(run),
               json.dumps(strategy, sort_keys=True))
        b = grouped.setdefault(
            key,
            dict(
                renderer=key[0],
                mode=key[1],
                team=key[2],
                floor=key[3],
                resolution=key[4],
                **strategy,
                segments=0,
                settlements=0,
                resumed_settlements=0,
                resumed_net_starlight=[],
                rate_seconds=0,
                full_clears=0,
                run_sec=0,
                full_clear_sec=[],
                timeouts=0,
                retries=0,
                retry_samples=0,
                readable=0,
                sampled=0,
                roster_reads=0,
                roster_samples=0,
                reassignments=0,
                after_ego=0,
                confirmed_net_starlight=[],
            ),
        )
        b["segments"] += 1
        b["run_sec"] += duration
        # A resumed segment includes only the tail of a dungeon, but its
        # settlement pays for the entire run. Keep both out of fresh-run rates.
        resumed = bool(s.get("recovery") or s.get("start_floor") or (run / "resume_before.png").exists())
        if not resumed:
            b["rate_seconds"] += duration
        b["timeouts"] += int(status in {"timeout", "stuck_battle_timeout"})
        telemetry = s.get("telemetry") or {}
        reads, samples = telemetry.get("roster_reads"), telemetry.get("roster_samples")
        if (history_path and telemetry and "roster_reads" not in telemetry and "roster_samples" not in telemetry
                and t + duration <= w["end"]):
            if history is None:
                history = list(_roster_history(history_path))
            if recovered := _prior_rosters(s, t, history):
                reads, samples = recovered
                b.setdefault("recovered_rosters", {})[run.name] = dict(reads=reads, samples=samples)
        if type(reads) is int and type(samples) is int and 0 <= reads <= samples:
            b["roster_reads"] += reads
            b["roster_samples"] += samples
        for event in s.get("battle_events") or []:
            if type(event.get("battle_restarts")) is int:
                b["retries"] += event["battle_restarts"]
                b["retry_samples"] += 1
        turns = turn_evidence(run.with_suffix(".log")).get(key[3], {})
        b["sampled"] += turns.get("samples", 0)
        for k in ("readable", "reassignments", "after_ego"):
            b[k] += turns.get(k, 0)
        debit = None
        if farm_debit_candidate(s) and path in pairs:
            following = paths[pairs[path] + 1]
            refused = None
            if following in pairs and read_json(following).get("outcome") == "recovery_denied":
                refused = following.parent
                following = paths[pairs[following] + 1]
            debit = verified_debit_interval(run, following.parent, w, STATE, save=save_credit, refused=refused)
        if (
            (status == "completed" or debit)
            and isinstance(s.get("modules_after"), int)
            and (s.get("modules_before") or 0) > s["modules_after"]
        ):
            if timing := settlement_timing(run, s, h):
                b.setdefault("settlement_timings", {})[run.name] = timing
            # Preserve the measured return time even when the reward is unresolved.
            # A resumed clear can prove the reward but cannot supply full-run time.
            if key[1] == "endless_15f" and key[3] == 15:
                if starts[launch_order(path)] != 1 or not archived_push_clear(run, s, w):
                    b.setdefault("unverified_pushes", []).append(run.name)
                    continue
                b.setdefault("verified_push_receipts", []).append(run.name)
            b["settlements"] += 1
            b["resumed_settlements"] += int(resumed)
            target = {"farm_hard": 5, "farm_normal": 5, "endless_15f": 15}.get(s.get("mode"))
            if target and s.get("max_floor") == target:
                b["full_clears"] += 1
                if not resumed:
                    b["full_clear_sec"].append(duration)
            net = None
            proof = debit
            if debit:
                net = debit["delta"]
                b.setdefault("reconciled_debits", []).append(run.name)
            elif type(s.get("starlight_after")) is int and type(s.get("entry_starlight")) is int:
                net = s["starlight_after"] - s["entry_starlight"]
            elif s.get("starlight_after") is None and s.get("mode") == "farm_hard" and path in pairs:
                index = pairs[path]
                following = paths[index + 1].parent
                earlier = (paths[i].parent for i in range(index - 1, -1, -1))
                proof = verified_farm_interval(run, following, w, STATE, save=save_credit, earlier=earlier)
                if proof:
                    net = proof["delta"]
                    b.setdefault("reconciled_runs", []).append(run.name)
            if proof:
                intervals[id(w)].append(proof)
                if _same_farm_strategy(proof, paths, pairs[path], strategy, key[4]):
                    by_strategy.setdefault(key, []).append(proof)
            if net is not None:
                b["confirmed_net_starlight"].append(net)
                if resumed:
                    b["resumed_net_starlight"].append(net)
    for window in windows:
        if sequences := _farm_sequences(intervals[id(window)]):
            window["verified_farm_sequences"] = sequences
    for key, b in grouped.items():
        if key in by_strategy:
            b["entry_to_entry"] = _entry_to_entry(by_strategy[key])
        if not b["retry_samples"]:
            b["retries"] = None
        if not b["sampled"]:
            b["reassignments"] = b["after_ego"] = None
        seconds = b["rate_seconds"]
        paid = b["settlements"] - b["resumed_settlements"]
        b["settlements_per_hour"] = round(3600 * paid / seconds, 3) if seconds else None
        net = b["confirmed_net_starlight"]
        resumed_net = b["resumed_net_starlight"]
        b["net_starlight_per_hour"] = (
            round(3600 * (sum(net) - sum(resumed_net)) / seconds, 2)
            if paid and seconds and len(net) - len(resumed_net) == paid else None
        )
        b["turn_read_pct"] = round(100 * b["readable"] / b["sampled"], 1) if b["sampled"] else None
        b["post_battle_roster_read_pct"] = (
            round(100 * b["roster_reads"] / b["roster_samples"], 1) if b["roster_samples"] else None
        )
    return list(grouped.values())


def snapshot(*, save_credit=False):
    sessions = read_json(STATE / "sessions.json").get("sessions", [])
    now = time.time()
    windows = session_windows(sessions, now, live_start())
    for w in windows:
        w["crashes_per_hour"] = round(3600 * w["crashes"] / w["seconds"], 5) if w["seconds"] else None
    disk = sum(p.stat().st_size for p in STATE.glob("player.log*") if p.is_file())
    cohorts = compare(ROOT / "logs/ops", windows, save_credit=save_credit,
                      history_path=ROOT / "recordings/telemetry/battle_telemetry.jsonl")
    return dict(
        checked_at=now,
        sessions=windows,
        player_log_bytes=disk,
        rotation_budget=LOG_BYTES * (1 + BACKUPS),
        cohorts=cohorts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = snapshot(save_credit=args.save)
    if args.save:
        write_json(STATE / "validation.json", result)
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
