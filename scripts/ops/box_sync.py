"""Consume a BOX request only on the idle managed display. Never launch a game."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from module.box_sync import WEEK, claim, complete_scan, merge_verified, queue_scan, status
from module.expert.team_data import load_roster
from module.ops_notify import send_ops_alert
from module.state_store import StateStore, get_state_store
from scripts.ops import managed_display
from scripts.ops.watchdog_mirror import scan_procs


def enqueue_after(reason: str) -> None:
    """A failure to queue optional maintenance must not invalidate a paid settlement."""
    try:
        store = get_state_store()
        if (store.box_evidence / "controls.npz").is_file():
            queue_scan(store, reason)
    except (OSError, ValueError, TypeError) as exc:
        sys.stderr.write(f"BOX 排队失败 {type(exc).__name__}\n")


def session() -> tuple[int, str] | None:
    runners, games = scan_procs()
    if runners or len(games) != 1:
        return None
    display = managed_display.scoped_display(
        games, Path("/proc"), lambda d: Path("/tmp/.X11-unix", f"X{d[1:]}").is_socket()
    )
    return (games[0], display) if display else None


def due(store: StateStore) -> bool:
    data = status(store)
    now = time.time()
    return bool(
        data.get("pending")
        or data.get("running")
        or (now - data.get("last_full", 0) >= WEEK and now - data.get("last_weekly_attempt", 0) >= 86400)
    )


def finish(store: StateStore, task: dict[str, Any], result: dict[str, Any]) -> None:
    complete_scan(store, task, result)
    state = result["state"]
    label = {"complete": "同步完成", "partial": "部分已核实", "stopped": "已安全停止"}[state]
    text = (
        result.get("error")
        or f"人格 {result['identities']}，E.G.O {result['egos']}，更新 {result['changed']}，待核实 {len(result['missing'])}"
    )
    if result.get("sample"):
        text += f"。东部指挥官默尔索 {result['sample']['level']} 级 {result['sample']['uptie']} 阶"
    send_ops_alert("box_sync_" + state, "BOX " + label, text, store=store, cooldown_sec=0)


def run_idle(store: StateStore) -> int:
    """The caller holds the runner lock. No fallback to the user's desktop."""
    owned = session()
    if not owned or not (store.box_evidence / "controls.npz").is_file():
        return os.EX_TEMPFAIL
    import numpy as np

    from module.automation.box_display import BoxDisplay
    from module.perception.box_reader import live_reader
    from tasks.box_sync import Scanner, ScanStopped

    io = BoxDisplay(owned[1], lambda: session() == owned)
    reader = live_reader(store)
    if any(reader.page(io.capture()) != "lobby" for _ in range(2)):
        return os.EX_TEMPFAIL
    task = claim(store)
    if not task:
        return 0
    scanner = None
    try:
        roster = load_roster(store.account_roster)
        path = store.box_evidence / "faces.npz"
        cache = {}
        # Explicit --full is a detail audit. Weekly scans read every title
        # afresh and use cached portraits only as a cross-check.
        if path.exists() and not (task["full"] and "manual" in task["reasons"]):
            with np.load(path, allow_pickle=False) as data:
                cache = dict(data)
        scanner = Scanner(io, reader, roster["identity_notes"], task["full"], cache)
        scanner.run()
        if scanner.entered:
            raise ScanStopped("未确认回到大厅")
        expected = set(roster["owned_identities"]) | set(roster["owned_egos"])
        receipt = merge_verified(store, scanner.rows, reader.names)
        missing = scanner.missed + sorted(expected - scanner.seen) + receipt["rejected"]
        faces = {i: v for i, v in scanner.faces.items() if i not in receipt["rejected"]}
        with path.with_suffix(".part").open("wb") as out:
            np.savez_compressed(out, **faces)
        path.with_suffix(".part").replace(path)
        result = {
            **receipt,
            "state": "partial" if missing else "complete",
            "missing": missing,
            "identities": sum(k.startswith("1") for k in scanner.seen),
            "egos": sum(k.startswith("2") for k in scanner.seen),
            "list_confirmed": scanner.list_confirmed,
            "details": scanner.detail_count,
        }
        for row in scanner.rows:
            if row.item_id == "10512" and row.item_id in receipt["accepted"]:
                result["sample"] = {"level": row.level, "uptie": row.uptie}
    except Exception as exc:
        result = {"state": "stopped", "error": str(exc)[:170] if isinstance(exc, ScanStopped) else type(exc).__name__}
        if scanner is not None:
            diag = scanner.failed_frame if scanner.failed_frame is not None else scanner.last
            if diag is not None:
                reader.save_diagnostic(diag, store.box_evidence / "last_failure.png")
    finish(store, task, result)
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    return 1 if result["state"] == "stopped" else 0


def before_idle_close() -> None:
    """Inside the stockpile controller's existing lock scope only."""
    try:
        store = get_state_store()
        if (store.box_evidence / "controls.npz").is_file() and due(store):
            run_idle(store)
    except Exception as exc:
        sys.stderr.write(f"BOX 已跳过 {type(exc).__name__}\n")


def tick(store: StateStore) -> int:
    if not due(store):
        return 0
    with contextlib.ExitStack() as stack:
        # Same lock order as stamina_stockpile. Failure to get any lock sends zero input.
        for path in (store.stockpile_lock, store.mirror_loop_lock, store.runner_lock):
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return os.EX_TEMPFAIL
        return run_idle(store)


if __name__ == "__main__":
    raise SystemExit(tick(get_state_store()))
