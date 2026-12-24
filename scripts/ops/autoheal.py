"""Deterministic self-healing for known stuck states; no model calls.

Known states get a fixed action, anything else is escalated once per day:
- an idle lobby game outside the isolated scope (for example started from the
  Steam library on the host display) is closed gracefully so the isolated
  launcher can take over;
- a STALLED Mirror coordinator is retried with backoff while the game is idle
  in the lobby or absent, at most ``STALL_DAILY_LIMIT`` times per day;
- a PAUSED starlight farm chain whose systemd unit exited is restarted with
  the same backoff and daily limit while the game is idle.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
ALERTS = ROOT / "logs" / "ops" / "autoheal_alerts.json"
STALL_BACKOFF = (300, 900, 2700)
STALL_DAILY_LIMIT = 3
STARLIGHT_MARK = "1100 星芒"
SAFE_SCENES = frozenset({"lobby"})
# Entry pages a starlight-denied run can be parked on; keep in sync with
# farm_chain.ENTRY_RELAUNCH_SCENES so a paused farm chain can be retried there.
FARM_ENTRY_SCENES = frozenset({"challenge_constraints", "title_screen", "no_display"})
CLOSE_TIMEOUT = 120.0


def host_instance_action(*, runners: list, games: list, in_scope: bool, scene: str | None,
                         danger: list | None) -> str:
    """``close`` only for an idle lobby game outside the isolated scope."""
    if runners or not games or in_scope:
        return "none"
    if scene in SAFE_SCENES and not danger:
        return "close"
    return "escalate"


def stall_action(rec: dict, *, now: float, runners: list, games: list, in_scope: bool,
                 scene: str | None, danger: list | None, wait_reason: str = "") -> str:
    """Decide what a STALLED coordinator should do: wait, proceed, close or escalate."""
    if runners:
        return "wait"
    if STARLIGHT_MARK in (wait_reason or ""):
        # A verified 15F starlight shortfall is a confirmed farm divert, never an escalation.
        return "farm"
    if int(rec.get("attempts", 0)) >= STALL_DAILY_LIMIT:
        return "escalate"
    since = max(float(rec.get("last") or 0), float(rec.get("stalled_at") or now))
    delay = STALL_BACKOFF[min(int(rec.get("attempts", 0)), len(STALL_BACKOFF) - 1)]
    if now < since + delay:
        return "wait"
    if not games:
        return "proceed"
    if not in_scope:
        return host_instance_action(runners=runners, games=games, in_scope=False,
                                    scene=scene, danger=danger)
    return "proceed" if scene in SAFE_SCENES and not danger else "escalate"


def stall_record(state: dict, now: float) -> dict:
    day = time.strftime("%Y-%m-%d", time.localtime(now))
    rec = state.get("autoheal")
    if not isinstance(rec, dict) or rec.get("day") != day:
        rec = {"day": day, "attempts": 0}
    rec.setdefault("stalled_at", now)
    state["autoheal"] = rec
    return rec


def farm_record(state: dict, now: float) -> dict:
    """Backoff record for restarting a paused five-floor farm chain; resets each day."""
    day = time.strftime("%Y-%m-%d", time.localtime(now))
    rec = state.get("autoheal_farm")
    if not isinstance(rec, dict) or rec.get("day") != day:
        rec = {"day": day, "attempts": 0}
    rec.setdefault("paused_at", now)
    state["autoheal_farm"] = rec
    return rec


def paused_farm_action(rec: dict, *, now: float, farm_active: bool, runners: list, games: list,
                       in_scope: bool, scene: str | None, danger: list | None,
                       wait_reason: str = "") -> str:
    """Decide whether a starlight-paused coordinator may restart the farm chain.

    Only ``wait_reason`` containing「星芒」is in scope. Returns ``none`` for a manual
    pause, ``wait`` while the unit or a runner is alive or during backoff, ``farm``
    when the game is absent or sits in the lobby or an entry page, and ``escalate``
    otherwise or after ``STALL_DAILY_LIMIT`` attempts per day.
    """
    if "星芒" not in (wait_reason or ""):
        return "none"
    if farm_active or runners:
        return "wait"
    if int(rec.get("attempts", 0)) >= STALL_DAILY_LIMIT:
        return "escalate"
    since = max(float(rec.get("last") or 0), float(rec.get("paused_at") or now))
    delay = STALL_BACKOFF[min(int(rec.get("attempts", 0)), len(STALL_BACKOFF) - 1)]
    if now < since + delay:
        return "wait"
    if not games:
        return "farm"
    return "farm" if scene in SAFE_SCENES | FARM_ENTRY_SCENES and not danger else "escalate"


def notify_once(key: str, message: str, *, now: float | None = None, path: Path = ALERTS) -> bool:
    """Record an escalation and raise one desktop notification per key and day."""
    now = time.time() if now is None else now
    day = time.strftime("%Y-%m-%d", time.localtime(now))
    try:
        sent = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        sent = {}
    if sent.get(key, {}).get("day") == day:
        return False
    sent[key] = {"day": day, "at": now, "message": message}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sent, ensure_ascii=False, indent=2), encoding="utf-8")
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", "-a", "AALC", "AALC 需要关注", message],
                       check=False, timeout=5, capture_output=True)
    return True


def game_pids() -> list[int]:
    from scripts.ops.watchdog_mirror import scan_procs

    # Match the executable, never Wine, Gamescope or an unrelated launcher's arguments.
    return scan_procs()[1]


def probe(display: str) -> tuple[str | None, list]:
    from scripts.ops import managed_display
    from scripts.ops.inspect_screen import inspect_screen

    try:
        if display == ":2":
            display = managed_display.required()
        live, rc = inspect_screen(display=display, no_save=True)
    except Exception:  # noqa: BLE001 - a failed probe means unknown, never act
        return None, ["probe_failed"]
    if rc or not live.get("display_alive", True):
        return None, ["probe_failed"]
    return live.get("scene"), list(live.get("danger_flags") or [])


def close_game(log: Callable[[str], None], timeout: float = CLOSE_TIMEOUT, *, expected: int | None = None) -> bool:
    """SIGTERM only the game executable and wait; never SIGKILL, never touch Steam."""
    pids = game_pids()
    if len(pids) != 1 or (expected is not None and pids != [expected]):
        return False
    try:
        os.kill(pids[0], signal.SIGTERM)
    except OSError:
        return False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not game_pids():
            log(f"autoheal: 宿主实例已退出（{len(pids)} 个进程）")
            time.sleep(8)
            return True
        time.sleep(2)
    log("autoheal: 宿主实例未在时限内退出，保留现场")
    return False


def heal_host_instance(runners: list, games: list, in_scope: bool,
                       log: Callable[[str], None]) -> bool:
    """Close an idle host-display game. Returns True when the isolated launcher may proceed."""
    if runners or not games or in_scope:
        return False
    scene, danger = probe(":0")
    action = host_instance_action(runners=runners, games=games, in_scope=False,
                                  scene=scene, danger=danger)
    if action == "close":
        log(f"autoheal: 宿主屏游戏停在大厅，优雅关闭后转隔离屏（scene={scene}）")
        if len(games) == 1 and close_game(log, expected=games[0]):
            return True
    notify_once("host_instance", f"游戏开在主桌面且不在大厅（{scene}），自动化已暂停接管")
    return False
