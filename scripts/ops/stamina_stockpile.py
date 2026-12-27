"""Independent Stamina Stockpile Guardian for Limbus Company (zero-VRAM standby).

Wakes the isolated game only when:
1. Today's daily plan is pending (runs 3x Lunacy refill + 3 EXP + 3 Thread + rewards + convert), OR
2. Estimated natural stamina reaches ``stamina_cap - wake_margin`` (default 120/136 -> 0-Lunacy convert).

After finishing work on an instance it launched, gracefully stops ``aalc-game-relaunch.scope``
to free GPU VRAM. Never touches or closes a game session that was already open in gameplay.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from module.ops_notify import send_ops_alert
from module.perception.lobby import parse_stamina_ratio as _parse_stamina_ratio
from module.state_store import get_state_store
from scripts.ops import daily_refill, daily_schedule, managed_display
from scripts.ops.mirror_state import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "logs" / "ops"
STATE_DIR = daily_refill.STATE.parent
_DEFAULT_LEDGER_PATH = STATE_DIR / "stamina_ledger.json"
_DEFAULT_LOCK_PATH = OPS / "stockpile.lock"
LEDGER_PATH = _DEFAULT_LEDGER_PATH
LOCK_PATH = _DEFAULT_LOCK_PATH
PAGE_NAV_EVENTS_PATH = OPS / "page_nav_events.jsonl"
NAVIGABLE_PAGES: tuple[str, ...] = (
    "sinners",
    "identity_list",
    "identity_detail",
    "reflectrial_menu",
    "mirror_menu",
)
DEFAULT_WAKE_MARGIN = 16
MIN_MODULES_STOP_FLOOR = 20
DEFAULT_TARGET_MODULES = 100
REGEN_SEC_PER_POINT = 360
FAILURE_BACKOFF_LIMIT = 3
FAILURE_BACKOFF_SEC = 3600
DEFER = os.EX_TEMPFAIL
SERVICE_UNIT = "aalc-stockpile.service"
TIMER_UNIT = "aalc-stockpile.timer"
DAILY_TIMER_UNIT = "aalc-daily.timer"
GAME_SCOPE_UNIT = "aalc-game-relaunch.scope"


def _emit(msg: str) -> None:
    sys.stdout.write(f"{msg}\n")
    sys.stdout.flush()


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(float(ts)).astimezone().isoformat(timespec="seconds")


def _resolve_ledger_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    if LEDGER_PATH != _DEFAULT_LEDGER_PATH:
        return LEDGER_PATH
    if os.environ.get("AALC_STATE_ROOT", "").strip():
        return get_state_store().stamina_ledger
    return LEDGER_PATH


def _resolve_lock_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    if LOCK_PATH != _DEFAULT_LOCK_PATH:
        return LOCK_PATH
    if os.environ.get("AALC_STATE_ROOT", "").strip():
        return get_state_store().stockpile_lock
    return LOCK_PATH


def load_ledger(path: Path | None = None) -> dict[str, Any]:
    data = read_json(_resolve_ledger_path(path))
    return data if isinstance(data, dict) else {}


def save_ledger(data: dict[str, Any], path: Path | None = None) -> None:
    write_json(_resolve_ledger_path(path), data)


def estimate_stamina(ledger: dict[str, Any], now: float | None = None) -> dict[str, Any]:
    """Estimate current stamina, next near-full wake time, and full time from ledger."""
    now_ts = time.time() if now is None else float(now)
    stam = ledger.get("stamina")
    cap = ledger.get("stamina_cap")
    obs = ledger.get("observed_at")
    margin = int(ledger.get("wake_margin", DEFAULT_WAKE_MARGIN))
    regen = int(ledger.get("regen_sec_per_point", REGEN_SEC_PER_POINT))
    if regen <= 0:
        regen = REGEN_SEC_PER_POINT
    if (
        type(stam) is not int
        or type(cap) is not int
        or cap <= 0
        or not isinstance(obs, (int, float))
    ):
        return {
            "calibrated": False,
            "estimated_stamina": None,
            "stamina_cap": cap if type(cap) is int else None,
            "wake_threshold": None,
            "sec_to_wake": 0,
            "sec_to_full": 0,
            "next_wake_iso": None,
            "full_iso": None,
        }
    elapsed = max(0.0, now_ts - float(obs))
    gained = int(elapsed // regen)
    rem_in_tick = int(elapsed % regen)
    est = min(cap, stam + gained)
    wake_threshold = max(20, cap - margin)
    sec_to_wake = (
        0 if est >= wake_threshold else max(0, (wake_threshold - est) * regen - rem_in_tick)
    )
    sec_to_full = 0 if est >= cap else max(0, (cap - est) * regen - rem_in_tick)
    return {
        "calibrated": True,
        "estimated_stamina": est,
        "stamina_cap": cap,
        "wake_threshold": wake_threshold,
        "sec_to_wake": sec_to_wake,
        "sec_to_full": sec_to_full,
        "next_wake_iso": _iso(now_ts + sec_to_wake),
        "full_iso": _iso(now_ts + sec_to_full),
    }


def should_wake(
    ledger: dict[str, Any],
    daily_status: str,
    now: float | None = None,
    *,
    force: bool = False,
) -> tuple[bool, str]:
    """Decide whether stockpile guardian should wake the game right now."""
    if force:
        return True, "forced"
    if not ledger.get("enabled", False):
        return False, "disabled"
    now_ts = time.time() if now is None else float(now)
    failures = int(ledger.get("consecutive_failures", 0))
    last_fail = float(ledger.get("last_failure_at", 0.0) or 0.0)
    if failures >= FAILURE_BACKOFF_LIMIT and (now_ts - last_fail) < FAILURE_BACKOFF_SEC:
        return False, "failure_backoff"
    if daily_status == "pending":
        return True, "daily_pending"
    est_info = estimate_stamina(ledger, now=now_ts)
    if not est_info["calibrated"]:
        return True, "uncalibrated"
    est = est_info["estimated_stamina"]
    cap = est_info["stamina_cap"]
    threshold = est_info["wake_threshold"]
    if est >= threshold:
        return True, f"stamina_near_full:{est}/{cap}"
    return False, f"waiting:{est}/{cap}<{threshold}"


def _systemctl_user(*args: str, timeout: int = 20) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["systemctl", "--user", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def enable_stockpile_timer(*, user_systemd_dir: Path | None = None) -> None:
    """Install/refresh regular unit files (never fragile top-level symlinks) and enable timer."""
    if not os.environ.get("AALC_STATE_ROOT", "").strip():
        target_dir = user_systemd_dir or (Path.home() / ".config" / "systemd" / "user")
        systemd_src = ROOT / "scripts" / "ops" / "systemd"
        if systemd_src.is_dir():
            target_dir.mkdir(parents=True, exist_ok=True)
            changed = False
            for unit_name in (SERVICE_UNIT, TIMER_UNIT):
                src = systemd_src / unit_name
                dst = target_dir / unit_name
                if not src.is_file():
                    continue
                content = src.read_bytes()
                if dst.is_symlink() or not dst.is_file() or dst.read_bytes() != content:
                    if dst.is_symlink() or dst.exists():
                        dst.unlink()
                    dst.write_bytes(content)
                    changed = True
            if changed:
                _systemctl_user("daemon-reload")
    _systemctl_user("reset-failed", TIMER_UNIT, SERVICE_UNIT)
    _systemctl_user("enable", "--now", TIMER_UNIT)


def close_managed_game(*, timeout: float = 15.0) -> bool:
    """Gracefully stop ``aalc-game-relaunch.scope`` if no ops runner is active."""
    from scripts.ops import watchdog_mirror as wd

    runners, games = wd.scan_procs()
    if runners:
        return False
    if not games:
        return True
    _systemctl_user("stop", GAME_SCOPE_UNIT, timeout=20)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not wd.scan_procs()[1]:
            return True
        time.sleep(0.5)
    return not wd.scan_procs()[1]


def _pause_mirror_loop(
    wait_reason: str | None = None,
    *,
    loop_state_path: Path | None = None,
    loop_lock_path: Path | None = None,
) -> None:
    if loop_state_path is None:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "ops" / "mirror_loop.py"), "pause"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    loop_dir = OPS / "mirror_loop"
    state_path = loop_state_path or (loop_dir / "loop_state.json")
    lock_path = loop_lock_path or (loop_dir / "loop.lock")
    if not state_path.exists():
        return
    reason_text = wait_reason or "攒饼模式运行中（3次换体+临满体压饼+压完即退）"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        st = read_json(state_path)
        st["phase"] = "PAUSED"
        st["paused_phase"] = "STARTING"
        st["wait_reason"] = reason_text
        write_json(state_path, st)


def handoff_to_mirror_loop(
    ledger: dict[str, Any],
    *,
    ledger_path: Path | None = None,
    loop_state_path: Path | None = None,
    loop_lock_path: Path | None = None,
) -> dict[str, Any]:
    """Disable stockpile guardian and resume mirror_loop when target modules are reached."""
    resolved_ledger = LEDGER_PATH if ledger_path is None else ledger_path
    now_ts = time.time()
    ledger["enabled"] = False
    ledger["disabled_at"] = now_ts
    ledger["disabled_iso"] = _iso(now_ts)
    ledger["last_handoff"] = "to_mirror_loop"
    ledger["last_handoff_iso"] = _iso(now_ts)
    save_ledger(ledger, resolved_ledger)

    _systemctl_user("disable", "--now", TIMER_UNIT)
    restored_daily = bool(ledger.get("prev_daily_timer_enabled"))
    if restored_daily:
        _systemctl_user("enable", "--now", DAILY_TIMER_UNIT)

    loop_dir = OPS / "mirror_loop"
    state_path = loop_state_path or (loop_dir / "loop_state.json")
    lock_path = loop_lock_path or (loop_dir / "loop.lock")
    mirror_phase: str | None = None
    if state_path.exists():
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            st = read_json(state_path)
            if st.get("phase") == "PAUSED":
                st["phase"] = st.pop("paused_phase", "STARTING")
                st.pop("wait_reason", None)
                st.pop("backoff_until", None)
                st.pop("cooldown_until", None)
                write_json(state_path, st)
            mirror_phase = st.get("phase")
    send_ops_alert(
        "handoff_to_mirror",
        "AALC 攒饼达标 → 自动开刷镜牢",
        f"当前模块 {ledger.get('modules')} 已达目标 {ledger.get('target_modules')}，已自动恢复镜牢循环。",
        cooldown_sec=60.0,
    )
    return {
        "handed_off": True,
        "mirror_phase": mirror_phase,
        "restored_daily_timer": restored_daily,
    }


def enter_stockpile_from_low_modules(
    *,
    modules: int | None = None,
    stamina_text: Any = None,
    reason: str = "stopped_low_modules",
    ledger_path: Path | None = None,
    loop_state_path: Path | None = None,
    loop_lock_path: Path | None = None,
    update_loop_state: bool = True,
    close_game: bool = True,
) -> dict[str, Any]:
    """Re-enable stockpile guardian when Mirror Dungeon stops below MIN_MODULES_STOP_FLOOR."""
    resolved_ledger = LEDGER_PATH if ledger_path is None else ledger_path
    ledger = load_ledger(resolved_ledger)
    if not ledger.get("auto_resume_mirror"):
        return {"switched": False, "reason": "auto_cycle_disabled"}

    now_ts = time.time()
    is_en = _systemctl_user("is-enabled", DAILY_TIMER_UNIT)
    if is_en.returncode == 0 and is_en.stdout.strip() == "enabled":
        ledger["prev_daily_timer_enabled"] = True
    _systemctl_user("disable", "--now", DAILY_TIMER_UNIT)

    ledger.update(
        enabled=True,
        target_reached=False,
        consecutive_failures=0,
        last_error=None,
        last_handoff="from_mirror_low_modules",
        last_handoff_iso=_iso(now_ts),
        last_reason=reason,
    )
    if type(modules) is int:
        ledger["modules"] = modules
    stam_cur, stam_cap = _parse_stamina_ratio(stamina_text)
    if stam_cur is not None and stam_cap is not None:
        ledger.update(
            stamina=stam_cur,
            stamina_cap=stam_cap,
            observed_at=now_ts,
            observed_iso=_iso(now_ts),
        )
    save_ledger(ledger, resolved_ledger)
    enable_stockpile_timer()

    target = ledger.get("target_modules")
    wait_reason = (
        f"饼数不足 {MIN_MODULES_STOP_FLOOR}，自动切回攒饼守护（满 {target} 饼自动恢复刷牢）"
        if type(target) is int
        else f"饼数不足 {MIN_MODULES_STOP_FLOOR}，自动切回攒饼守护"
    )
    if update_loop_state:
        _pause_mirror_loop(
            wait_reason=wait_reason,
            loop_state_path=loop_state_path,
            loop_lock_path=loop_lock_path,
        )
    closed = close_managed_game() if close_game else False
    send_ops_alert(
        "handoff_to_stockpile",
        "AALC 模块不足 20 → 自动切回攒饼",
        wait_reason,
        cooldown_sec=60.0,
    )
    return {
        "switched": True,
        "wait_reason": wait_reason,
        "target_modules": target,
        "modules": modules,
        "closed_game": closed,
    }


def _record_failure(ledger: dict[str, Any], reason: str, ledger_path: Path | None = None) -> None:
    resolved_ledger = _resolve_ledger_path(ledger_path)
    failures = int(ledger.get("consecutive_failures", 0)) + 1
    ledger["consecutive_failures"] = failures
    ledger["last_failure_at"] = time.time()
    ledger["last_failure_iso"] = _iso(ledger["last_failure_at"])
    ledger["last_error"] = reason
    save_ledger(ledger, resolved_ledger)
    if failures >= 2:
        urgency = "critical" if failures >= FAILURE_BACKOFF_LIMIT else "normal"
        send_ops_alert(
            f"stockpile_failure:{reason}",
            "AALC 自动攒饼异常告警",
            f"已连续失败 {failures} 次：{reason}（执行 ./aalcctl status 查看详情）",
            urgency=urgency,
        )


def _append_nav_event(
    *,
    scene: str | None,
    page: str,
    launched_by_us: bool,
    nav_ok: bool | None,
    path: list[str],
    reason: str,
) -> None:
    """Best-effort JSONL audit entry for the 1-week page-graph pilot."""
    try:
        PAGE_NAV_EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": _iso(time.time()),
            "scene": scene,
            "page": page,
            "launched_by_us": launched_by_us,
            "nav_ok": nav_ok,
            "path": path,
            "reason": reason,
        }
        with PAGE_NAV_EVENTS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _classify_live_page(live: dict[str, Any], classify_fn: Any) -> str:
    raw_items = live.get("ocr_items")
    if isinstance(raw_items, list):
        texts = [str(it.get("text", "")) for it in raw_items if isinstance(it, dict)]
        return str(classify_fn(texts))
    return str(live.get("scene") or "unknown")


def cmd_enable(args: argparse.Namespace) -> int:
    ledger = load_ledger()
    is_en = _systemctl_user("is-enabled", DAILY_TIMER_UNIT)
    if is_en.returncode == 0 and is_en.stdout.strip() == "enabled":
        ledger["prev_daily_timer_enabled"] = True
        _systemctl_user("disable", "--now", DAILY_TIMER_UNIT)
    auto_resume_arg = getattr(args, "auto_resume_mirror", None)
    auto_resume = bool(ledger.get("auto_resume_mirror", False)) if auto_resume_arg is None else bool(auto_resume_arg)
    target_modules = args.target_modules
    ledger.update(
        enabled=True,
        refill_tier=3,
        wake_margin=int(args.wake_margin),
        regen_sec_per_point=REGEN_SEC_PER_POINT,
        target_modules=target_modules,
        auto_resume_mirror=auto_resume,
        target_reached=False,
        consecutive_failures=0,
        enabled_at=time.time(),
        enabled_iso=_iso(time.time()),
    )
    save_ledger(ledger)
    if auto_resume and type(target_modules) is int:
        pause_reason = f"攒饼模式运行中（满 {target_modules} 饼自动恢复刷牢）"
    else:
        pause_reason = "攒饼模式运行中（3次换体+临满体压饼+压完即退）"
    _pause_mirror_loop(wait_reason=pause_reason)
    enable_stockpile_timer()
    _emit(json.dumps({"enabled": True, "ledger": ledger}, ensure_ascii=False))
    return 0


def cmd_disable(args: argparse.Namespace) -> int:
    del args
    ledger = load_ledger()
    ledger["enabled"] = False
    ledger["disabled_at"] = time.time()
    ledger["disabled_iso"] = _iso(ledger["disabled_at"])
    save_ledger(ledger)
    _systemctl_user("disable", "--now", TIMER_UNIT)
    if ledger.get("prev_daily_timer_enabled"):
        _systemctl_user("enable", "--now", DAILY_TIMER_UNIT)
    _emit(json.dumps({"enabled": False, "restored_daily_timer": bool(ledger.get("prev_daily_timer_enabled"))}, ensure_ascii=False))
    return 0


def cmd_tick(
    args: argparse.Namespace,
    *,
    ledger_path: Path | None = None,
    lock_path: Path | None = None,
) -> int:
    from scripts.ops import watchdog_mirror as wd
    from scripts.ops.inspect_screen import collect_processes, inspect_screen
    from scripts.ops.run_daily_once import run_daily
    from scripts.ops.run_mirror_cycle import read_lobby_resources

    ledger_path = _resolve_ledger_path(ledger_path)
    lock_path = _resolve_lock_path(lock_path)
    ledger = load_ledger(ledger_path)
    plan = daily_schedule.DailyPlan()
    wake, reason = should_wake(ledger, plan.status(), force=bool(args.force))
    if not wake:
        _emit(f"STOCKPILE_SKIP reason={reason}")
        return 0

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    daily_schedule.LOOP.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lk_sp, daily_schedule.LOOP.open("a") as lk_loop, daily_schedule.RUNNER.open("a") as lk_run:
        try:
            for lk in (lk_sp, lk_loop, lk_run):
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _emit("STOCKPILE_DEFER reason=lock_busy")
            return DEFER

        runners, games = wd.scan_procs()
        if runners or collect_processes()["ops_runners"]:
            _emit("STOCKPILE_DEFER reason=runner_active")
            return DEFER

        launched_by_us = False
        if not games:
            if not managed_display.free_display():
                _emit("STOCKPILE_DEFER reason=no_free_display")
                return DEFER
            if not wd.relaunch_game():
                _record_failure(ledger, "relaunch_failed", ledger_path)
                if not args.keep_open:
                    close_managed_game()
                _emit("STOCKPILE_FAIL reason=relaunch_failed")
                return 2
            launched_by_us = True
            runners, games = wd.scan_procs()

        display = managed_display.active()
        if not display or len(games) != 1 or runners:
            _emit("STOCKPILE_DEFER reason=game_or_display_unready")
            return DEFER

        live, rc = inspect_screen(display=display, no_save=True, max_lines=500)
        page_nav_enabled = (not bool(getattr(args, "no_page_nav", False))) and (
            os.environ.get("AALC_PAGE_NAV", "1") != "0"
        )
        if page_nav_enabled:
            from scripts.ops import page_nav

            page = _classify_live_page(live, page_nav.classify_texts)
            lobby_ok = (
                not rc
                and live.get("scene") == "lobby"
                and page == "lobby"
                and not live.get("danger_flags")
                and bool(live.get("display_alive"))
            )
            if lobby_ok:
                _append_nav_event(
                    scene=live.get("scene"),
                    page=page,
                    launched_by_us=launched_by_us,
                    nav_ok=None,
                    path=[],
                    reason="already_lobby",
                )
            elif (
                page == "event_popup"
                and not rc
                and not live.get("danger_flags")
                and bool(live.get("display_alive"))
            ):
                nav = page_nav.run_return_to_lobby(display)
                _append_nav_event(
                    scene=live.get("scene"),
                    page=page,
                    launched_by_us=launched_by_us,
                    nav_ok=bool(nav.ok),
                    path=list(nav.path),
                    reason="event_popup",
                )
                if not nav.ok:
                    if not launched_by_us:
                        _emit(f"STOCKPILE_DEFER reason=event_popup_nav_failed page={page}")
                        return DEFER
                    fail_reason = f"page_nav:{nav.reason}"
                    _record_failure(ledger, fail_reason, ledger_path)
                    if not args.keep_open:
                        close_managed_game()
                    _emit(f"STOCKPILE_FAIL reason={fail_reason}")
                    return 3
                live, rc = inspect_screen(display=display, no_save=True, max_lines=500)
                page2 = _classify_live_page(live, page_nav.classify_texts)
                _append_nav_event(
                    scene=live.get("scene"),
                    page=page2,
                    launched_by_us=launched_by_us,
                    nav_ok=True,
                    path=[],
                    reason="post_nav_check",
                )
                if (
                    rc
                    or live.get("scene") != "lobby"
                    or page2 != "lobby"
                    or live.get("danger_flags")
                    or not live.get("display_alive")
                ):
                    if not launched_by_us:
                        _emit(f"STOCKPILE_DEFER reason=event_popup_nav_failed page={page2}")
                        return DEFER
                    fail_reason = f"page_nav:not_lobby_after_nav:{page2}"
                    _record_failure(ledger, fail_reason, ledger_path)
                    if not args.keep_open:
                        close_managed_game()
                    _emit(f"STOCKPILE_FAIL reason={fail_reason}")
                    return 3
            elif not launched_by_us:
                _append_nav_event(
                    scene=live.get("scene"),
                    page=page,
                    launched_by_us=False,
                    nav_ok=None,
                    path=[],
                    reason="user_in_game",
                )
                _emit(f"STOCKPILE_DEFER reason=user_in_game page={page}")
                return DEFER
            elif (
                page in NAVIGABLE_PAGES
                and not rc
                and not live.get("danger_flags")
                and bool(live.get("display_alive"))
            ):
                nav = page_nav.run_return_to_lobby(display)
                _append_nav_event(
                    scene=live.get("scene"),
                    page=page,
                    launched_by_us=True,
                    nav_ok=bool(nav.ok),
                    path=list(nav.path),
                    reason=nav.reason,
                )
                if not nav.ok:
                    fail_reason = f"page_nav:{nav.reason}"
                    _record_failure(ledger, fail_reason, ledger_path)
                    if not args.keep_open:
                        close_managed_game()
                    _emit(f"STOCKPILE_FAIL reason={fail_reason}")
                    return 3
                live, rc = inspect_screen(display=display, no_save=True, max_lines=500)
                page2 = _classify_live_page(live, page_nav.classify_texts)
                _append_nav_event(
                    scene=live.get("scene"),
                    page=page2,
                    launched_by_us=True,
                    nav_ok=True,
                    path=[],
                    reason="post_nav_check",
                )
                if (
                    rc
                    or live.get("scene") != "lobby"
                    or page2 != "lobby"
                    or live.get("danger_flags")
                    or not live.get("display_alive")
                ):
                    fail_reason = f"page_nav:not_lobby_after_nav:{page2}"
                    _record_failure(ledger, fail_reason, ledger_path)
                    if not args.keep_open:
                        close_managed_game()
                    _emit(f"STOCKPILE_FAIL reason={fail_reason}")
                    return 3
            else:
                _append_nav_event(
                    scene=live.get("scene"),
                    page=page,
                    launched_by_us=True,
                    nav_ok=None,
                    path=[],
                    reason=f"not_lobby:{page}",
                )
                _record_failure(ledger, f"not_lobby:{live.get('scene')}", ledger_path)
                if not args.keep_open:
                    close_managed_game()
                _emit(f"STOCKPILE_FAIL reason=not_lobby scene={live.get('scene')}")
                return 3
        elif rc or live.get("scene") != "lobby" or live.get("danger_flags") or not live.get("display_alive"):
            if not launched_by_us:
                _emit(f"STOCKPILE_DEFER reason=user_in_game scene={live.get('scene')}")
                return DEFER
            _record_failure(ledger, f"not_lobby:{live.get('scene')}", ledger_path)
            if not args.keep_open:
                close_managed_game()
            _emit(f"STOCKPILE_FAIL reason=not_lobby scene={live.get('scene')}")
            return 3

        prev_display = os.environ.get("DISPLAY")
        os.environ["DISPLAY"] = display
        try:
            mod0, stam0, cap0, _ = read_lobby_resources()
            plan = daily_schedule.DailyPlan()
            out_dir = OPS / time.strftime("stockpile_%Y%m%d_%H%M%S")
            action = "calibrate_only"
            daily_rc = 0
            if plan.status() == "pending":
                action = "full_daily"
                plan.save(attempts=plan.data.get("attempts", 0) + 1, run=out_dir.name, completed=False)
                daily_args = SimpleNamespace(
                    display=display,
                    out_dir=str(out_dir),
                    no_refill=False,
                    refill_only=False,
                    plan=plan,
                )
                daily_rc = run_daily(daily_args)
                if daily_rc or plan.status() != "complete":
                    _record_failure(ledger, f"daily_incomplete:rc={daily_rc}", ledger_path)
                    if not args.keep_open and (launched_by_us or args.force_close):
                        close_managed_game()
                    _emit(f"STOCKPILE_FAIL reason=daily_incomplete rc={daily_rc}")
                    return daily_rc or 4
            elif stam0 is None or stam0 >= 20:
                action = "free_convert"
                daily_args = SimpleNamespace(
                    display=display,
                    out_dir=str(out_dir),
                    no_refill=True,
                    refill_only=True,
                )
                daily_rc = run_daily(daily_args)
                if daily_rc:
                    _record_failure(ledger, f"convert_failed:rc={daily_rc}", ledger_path)
                    if not args.keep_open and (launched_by_us or args.force_close):
                        close_managed_game()
                    _emit(f"STOCKPILE_FAIL reason=convert_failed rc={daily_rc}")
                    return daily_rc
                plan.save(last_free_check=time.time())

            mod1, stam1, cap1, _ = read_lobby_resources()
        finally:
            if prev_display is None:
                os.environ.pop("DISPLAY", None)
            else:
                os.environ["DISPLAY"] = prev_display

        final_mod = mod1 if mod1 is not None else mod0
        final_stam = stam1 if stam1 is not None else stam0
        final_cap = cap1 if cap1 is not None else cap0
        now_ts = time.time()
        target = ledger.get("target_modules")
        target_reached = bool(
            type(target) is int and type(final_mod) is int and final_mod >= target
        )
        ledger.update(
            modules=final_mod,
            stamina=final_stam,
            stamina_cap=final_cap,
            observed_at=now_ts,
            observed_iso=_iso(now_ts),
            last_action=action,
            last_reason=reason,
            last_run_dir=str(out_dir) if action != "calibrate_only" else None,
            consecutive_failures=0,
            last_error=None,
            target_reached=target_reached,
        )
        save_ledger(ledger, ledger_path)

        will_handoff = bool(target_reached and ledger.get("auto_resume_mirror"))
        closed = False
        kept_open = True
        if (not args.keep_open) and (args.force_close or (launched_by_us and not will_handoff)):
            # The timer cannot acquire our three locks before this client exits.
            if launched_by_us:
                from scripts.ops.box_sync import before_idle_close
                before_idle_close()
            closed = close_managed_game()
            kept_open = not closed

        est = estimate_stamina(ledger, now=now_ts)
        result = {
            "action": action,
            "reason": reason,
            "modules_before": mod0,
            "stamina_before": stam0,
            "modules": final_mod,
            "stamina": final_stam,
            "stamina_cap": final_cap,
            "next_wake_iso": est["next_wake_iso"],
            "full_iso": est["full_iso"],
            "launched_by_us": launched_by_us,
            "closed_game": closed,
            "kept_open": kept_open,
            "target_reached": target_reached,
            "handed_off_to_mirror": False,
        }

    # Release loop.lock / runner.lock before handing off to mirror_loop to avoid deadlock.
    if will_handoff:
        handoff_info = handoff_to_mirror_loop(ledger, ledger_path=ledger_path)
        result["handed_off_to_mirror"] = bool(handoff_info.get("handed_off"))
        result["mirror_phase"] = handoff_info.get("mirror_phase")
    _emit("STOCKPILE_RESULT " + json.dumps(result, ensure_ascii=False))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    del args
    from scripts.ops import watchdog_mirror as wd

    ledger = load_ledger()
    plan = daily_schedule.DailyPlan()
    est = estimate_stamina(ledger)
    wake, reason = should_wake(ledger, plan.status())
    runners, games = wd.scan_procs()
    loop_state = read_json(OPS / "mirror_loop" / "loop_state.json")
    payload = {
        "ledger": ledger,
        "estimate": est,
        "daily_day": plan.day,
        "daily_status": plan.status(),
        "should_wake": wake,
        "wake_reason": reason,
        "games_running": len(games),
        "runners_running": len(runners),
        "mirror_loop_phase": loop_state.get("phase"),
    }
    _emit(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_en = sub.add_parser("enable", help="Enable stockpile guardian and hand off daily timer")
    p_en.add_argument("--wake-margin", type=int, default=DEFAULT_WAKE_MARGIN)
    p_en.add_argument("--target-modules", type=int, default=None)
    p_en.add_argument(
        "--auto-resume-mirror",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Automatically resume mirror_loop at target_modules and return to stockpile below 20",
    )

    sub.add_parser("disable", help="Disable stockpile guardian and restore previous daily timer")

    p_tick = sub.add_parser("tick", help="Evaluate ledger and run daily/convert when due")
    p_tick.add_argument("--force", action="store_true", help="Wake & calibrate even if below threshold")
    p_tick.add_argument("--keep-open", action="store_true", help="Keep game open after finishing")
    p_tick.add_argument("--force-close", action="store_true", help="Close managed game even if pre-existing")
    p_tick.add_argument("--no-page-nav", action="store_true", help="Disable page-graph return pilot for this tick")

    sub.add_parser("status", help="Show ledger, stamina estimate, and trigger status")

    args = parser.parse_args(argv)
    if args.command == "enable":
        return cmd_enable(args)
    if args.command == "disable":
        return cmd_disable(args)
    if args.command == "tick":
        return cmd_tick(args)
    return cmd_status(args)


if __name__ == "__main__":
    sys.exit(main())
