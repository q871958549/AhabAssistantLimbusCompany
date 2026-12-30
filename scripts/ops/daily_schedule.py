"""Game-day checkpoints and single-owner scheduling for the isolated daily plan."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from scripts.ops import daily_refill, managed_display
from scripts.ops.mirror_state import read_json, write_json

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "logs" / "ops"
STATE = daily_refill.STATE.parent / "daily"
RUNNER = OPS / "mirror-runner.lock"
LOOP = OPS / "mirror_loop" / "loop.lock"
TIMER = "aalc-daily.timer"
DEFER = os.EX_TEMPFAIL
EXP_TARGET = 3
EXP_MODULES = 3


def enabled():
    # Opt in per installation. Never start dailies from a different checkout.
    config = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
    unit = config / "systemd/user/timers.target.wants" / TIMER
    return unit.is_file() and unit.resolve() == ROOT / "scripts/ops/systemd" / TIMER


class DailyPlan:
    def __init__(self):
        self.day = daily_refill.game_day()
        self.path = STATE / f"{self.day}.json"
        self.data = read_json(self.path)
        if self.path.exists() and self.data.get("day") != self.day:
            raise RuntimeError("日常记录无法核对，保留现场")

    def check_day(self):
        if self.day != daily_refill.game_day():
            raise RuntimeError("游戏已换日，留给新一轮重新核对")

    def save(self, **values):
        self.check_day()
        self.data.update(day=self.day, updated_at=time.time(), **values)
        write_json(self.path, self.data)

    def status(self):
        if self.day < read_json(STATE / "schedule.json").get("first_day", ""):
            return "not_due"
        if (self.data.get("completed") is True and self.exp_count() == EXP_TARGET
                and not daily_refill.needs_post_battle_quote(self.data.get("refill", {}), self.day)):
            return "complete"
        return "pending"

    def free_check_due(self):
        # The dungeon runner converts before a new game. Check idle lobbies only.
        return (self.status() == "complete" and
                time.time() - self.data.get("updated_at", 0) >= 3 * 3600)

    def exp_count(self):
        # The old one-clear receipt retained exp_before even after a confirmed debit.
        if type(self.data.get("exp", False)) is not bool:
            raise RuntimeError("经验本完成标记异常")
        count = self.data.get("exp_count", int(self.data.get("exp") is True))
        if type(count) is not int or not 0 <= count <= EXP_TARGET:
            raise RuntimeError("经验本次数记录异常，禁止重复开战")
        if "exp_count" in self.data and (self.data.get("exp") is True) != (count == EXP_TARGET):
            raise RuntimeError("经验本完成标记与次数不一致")
        return count

    def _exp_pending(self):
        return (self.data.get("exp_before") is not None and self.data.get("exp_after") is None
                and self.data.get("exp") is not True)

    def _confirm_experience(self, after):
        before = self.data["exp_before"]
        if (type(before) is not int or type(after) is not int or after < 0
                or before - after != EXP_MODULES or self.data.get("exp_returned") is not True):
            raise RuntimeError("未核实经验本模块扣减，不能重复开战")
        count = self.exp_count() + 1
        receipts = self.data.get("exp_receipts", [])
        self.save(exp_count=count, exp=count == EXP_TARGET, exp_after=after, completed=False,
                  exp_receipts=[*receipts, dict(number=count, before=before, after=after)])

    def reconcile_experience(self, modules):
        """Resume a completed dispatch before making any more modules."""
        pending = self.data.get("exp_before")
        if not self._exp_pending():
            return
        current = modules()
        if type(current) is int and type(pending) is int and 0 <= current == pending and not self.data.get("exp_returned"):
            self.save(exp_before=None, exp_returned=False)
        else:
            self._confirm_experience(current)

    def _thread_balance(self, modules, remaining, *, retry):
        """A stale bonus after a debit must not send the same batch again."""
        self.check_day()
        count = remaining()
        prior = self.data.get("thread_remaining", 3)
        if type(count) is not int or type(prior) is not int or not 0 <= count <= prior <= 3:
            raise RuntimeError("未核实纺锤每日加成或同日次数增加")
        before = self.data.get("thread_before")
        if before is not None:
            after = modules()
            if type(before) is not int or type(after) is not int or min(before, after) < 0:
                raise RuntimeError("未核实纺锤本前后模块数")
            unchanged = retry and count == prior and after == before
            if not unchanged and not (count < prior and after < before):
                raise RuntimeError("纺锤加成与模块扣减不一致，保留记录等待复核")
            self.save(thread_remaining=count, thread_before=None, thread_after=after)
        elif count == 0:
            self.save(thread_remaining=0)
        return count

    def battles(self, *, modules, experience, remaining, thread):
        """Checkpoint EXP and Thread separately before returning control to the dungeon."""
        self.check_day()
        if self.data.get("thread_before") is not None and self.exp_count() < EXP_TARGET:
            self._thread_balance(modules, remaining, retry=True)
        while self.exp_count() < EXP_TARGET:
            self.check_day()
            if self._exp_pending():
                raise RuntimeError("尚有待复核的经验本，禁止重复开战")
            before = modules()
            if type(before) is not int or before < EXP_MODULES:
                raise RuntimeError("未核实经验本开始前的可用模块")
            # Keep the first debit as evidence when upgrading the old boolean receipt.
            if self.exp_count() == 1 and "exp_receipts" not in self.data:
                old, new = self.data.get("exp_before"), self.data.get("exp_after")
                if type(old) is int and type(new) is int and old - new == EXP_MODULES and new >= 0:
                    self.data["exp_receipts"] = [dict(number=1, before=old, after=new)]
            self.save(exp_count=self.exp_count(), exp=False, exp_before=before, exp_after=None,
                      exp_returned=False, completed=False)
            if experience() is False:
                raise RuntimeError("经验本未成功进入")
            self.save(exp_returned=True)
            self._confirm_experience(modules())
        if self.data.get("thread_remaining") == 0 and self.data.get("thread_before") is None:
            return
        count = self._thread_balance(modules, remaining, retry=True)
        if count:
            before = modules()
            if type(before) is not int or before <= 0:
                raise RuntimeError("未核实纺锤本开始前的可用模块")
            self.save(thread_remaining=count, thread_before=before)
            if thread(count) is False:
                raise RuntimeError("纺锤本未成功进入")
            if self._thread_balance(modules, remaining, retry=False):
                raise RuntimeError("纺锤每日加成尚未用完，下次只补剩余次数")

    def finish(self, modules, stamina):
        receipt = read_json(daily_refill.STATE)
        if (receipt.get("day") != self.day or receipt.get("verified") is not True
                or daily_refill.needs_post_battle_quote(receipt, self.day)
                or type(receipt.get("total")) is not int or not 3 <= receipt["total"] <= 10
                or self.exp_count() != EXP_TARGET or self.data.get("thread_remaining") != 0
                or type(self.data.get("thread_remaining")) is not int or self.data.get("thread_before") is not None
                or self.data.get("rewards") is not True
                or type(modules) is not int or modules < 0 or type(stamina) is not int or not 0 <= stamina < 20):
            raise RuntimeError("日常、换体或压饼未全部核实")
        self.save(completed=True, modules=modules, stamina=stamina, refill=receipt)


def _manual_pause_active(loop) -> bool:
    """Return True when mirror_loop is manually paused (excluding starlight farm wait)."""
    try:
        state = loop.load_state()
    except (OSError, ValueError):
        return False
    return state.get("phase") == "PAUSED" and "星芒" not in str(state.get("wait_reason") or "")


def _read_poster(display):
    os.environ["AALC_ISOLATED_DISPLAY"] = display
    from module.automation import auto
    from module.ocr import ocr
    from scripts.ops.relaunch_and_login import ocr_pairs

    frame = auto.take_screenshot(gray=False)
    return frame, ocr_pairs(ocr, frame) if frame is not None else []


def _close_poster(display, x, y):
    from module.automation import auto

    auto.prepare_input()
    return auto.mouse_click_settled(x, y, isolated=display, expires=time.monotonic() + 1.5)


def rollover_farm(state, game, day, now):
    """Bind a real lobby return at reset to a still-unpaid farm. Never infer a clear."""
    from datetime import datetime, timezone

    from PIL import Image

    from module.ocr import ocr
    from scripts.ops import relaunch_and_login as login

    if (state.get("phase") != "PAUSED" or state.get("paused_phase") != "WAIT_RESOURCES"
            or not str(state.get("wait_reason")).startswith("星芒不足转困五")
            or any(state.get(k) for k in ("user_stop", "stop", "pause_requested", "stop_reason",
                                          "request_id", "dispatch_id", "accepted_at", "recover_from"))):
        return None
    run = max((d for d in OPS.glob("farm_????????_??????") if d.is_dir()), default=None)
    if not run or run.is_symlink():
        return None
    poster = run / "lobby_after.png"
    try:
        files = (poster, run/"cycle_summary.json", run/"last_progress.json", OPS/"latest_progress.json")
        if any(f.is_symlink() or not f.is_file() for f in files):
            return None
        summary, beat, current = (read_json(f) for f in files[1:])
        last = summary["battle_events"][-1]
        def date_at(t):
            return daily_refill.game_day(datetime.fromtimestamp(t,timezone.utc))
        if (not game or beat != current or summary["mode"] != "farm_hard" or summary["outcome"] != "timeout"
                or summary["starlight_preset"] != "value" or summary["entry_starlight"] < 30
                or (summary["team"],summary["formation_number"]) not in ((1,3),(2,2))
                or not 1 <= last["floor"] == summary["max_floor"] == beat["floor"] <= 5
                or not last["exit_scene"] == beat["scene"] == "reward_card" or last["stalled"] is not False
                or not 20 <= summary["modules_before"] == beat["modules_before"] == summary["modules_after"]
                or any(summary.get(k) is not None for k in ("modules_consumed","starlight_after"))
                or not game <= beat["started_at"] <= beat["last_progress_at"] <= summary["interrupted_at"]
                <= poster.stat().st_mtime <= now <= summary["interrupted_at"] + 7200
                or date_at(beat["started_at"]) == day or date_at(beat["last_progress_at"]) != day
                or date_at(now) != day or date_at(summary["interrupted_at"]) != day):
            return None
        with Image.open(poster) as image:
            if login._attendance_target(image, login.ocr_pairs(ocr, image)) == ("close",2314,327):
                return run
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, OSError, OverflowError):
        return None
    return None


def _attendance_after_clear(plan, display, games, live):
    """Close a verified same-process lobby poster. No reward or make-up input."""
    from scripts.ops import mirror_credit, mirror_input_guard, mirror_recovery
    from scripts.ops import mirror_loop as loop
    from scripts.ops import relaunch_and_login as login
    from scripts.ops.inspect_screen import collect_processes

    state = loop.load_state()
    game = mirror_recovery.current_game_start()
    farm = rollover_farm(state, game, plan.day, time.time())
    if farm and loop._run([*loop.GIT,"diff","--quiet","HEAD","--","scripts/ops/daily_schedule.py"],timeout=10).returncode:
        return False
    run = farm or Path(state.get("run_dir") or "")
    if ((not farm and (state.get("phase") != "WAIT_RESOURCES" or run.parent != loop.LOOP_DIR)) or run.is_symlink()
            or any(state.get(k) for k in ("request_id", "dispatch_id", "accepted_at", "user_stop",
                                          "stop", "pause_requested", "recover_from", "analyst_dispatched_at"))
            or plan.data.get("poster_close") == run.name or plan.status() != "pending"
            or live.get("source") != "live_display" or live.get("display") != display
            or not live.get("display_alive") or live.get("danger_flags") or live.get("capture_error")
            or live.get("processes", {}).get("ops_runners") or not managed_display.enabled()
            or not any(t.get("text") == "圣诞签到活动" for t in live.get("ocr_items", []))):
        return False
    summary = read_json(run / "cycle_summary.json")
    if not game or (not farm and not mirror_credit.confirmed_push_clear(run, summary, game)):
        return False

    def same_game():
        return (mirror_input_guard.idle(display) and loop.load_state() == state
                and loop.wd.scan_procs() == ([], games) and not collect_processes()["ops_runners"]
                and loop.game_in_loop_scope(games) and mirror_recovery.current_game_start() == game
                and read_json(run / "cycle_summary.json") == summary and managed_display.matches(display))

    if not same_game():
        return False
    image, pairs = _read_poster(display)
    if login._attendance_target(image, pairs) != ("close", 2314, 327):
        return False
    clicked = False

    def close(x, y):
        nonlocal clicked
        if (x, y) == (2314, 327) and same_game():
            plan.save(poster_close=run.name)
            clicked = _close_poster(display, x, y) is True

    action = login.dismiss_attendance(image, pairs, lambda: _read_poster(display), close, {"award"}, same_game)
    if action != "close" or not clicked:
        return False
    time.sleep(1)
    return same_game()


def execute(plan, *, parent=None):
    from scripts.ops import mirror_loop as loop
    from scripts.ops.inspect_screen import collect_processes, inspect_screen
    from scripts.ops.run_daily_once import run_daily

    allowed = [parent] if parent is not None else []
    runners, games = loop.wd.scan_procs()
    if runners != allowed or [r["pid"] for r in collect_processes()["ops_runners"]] != allowed:
        return DEFER
    free_only = plan.free_check_due()
    if (
        games
        and parent is None
        and not free_only
        and not loop.game_in_loop_scope(games)
        and not _manual_pause_active(loop)
    ):
        from scripts.ops import autoheal

        if autoheal.heal_host_instance(runners, games, False, print):
            runners, games = loop.wd.scan_procs()
    if not games and parent is None and not free_only:
        if not managed_display.free_display() or not loop._runner_slot_available():
            return DEFER
        if not loop.wd.relaunch_game():
            return 2
        runners, games = loop.wd.scan_procs()
    if runners != allowed or len(games) != 1 or not loop.game_in_loop_scope(games):
        return DEFER
    display = managed_display.active()
    if not display:
        return DEFER
    live, rc = inspect_screen(display=display, no_save=True)
    if (not rc and live.get("scene") == "lobby_with_modal" and parent is None and not free_only
            and _attendance_after_clear(plan, display, games, live)):
        live, rc = inspect_screen(display=display, no_save=True)
        if live.get("capture_error") or live.get("display") != display or live.get("source") != "live_display":
            return DEFER
    if (rc or live.get("scene") != "lobby" or live.get("danger_flags") or not live.get("display_alive")
            or [r["pid"] for r in live["processes"]["ops_runners"]] != allowed):
        return DEFER
    if not managed_display.matches(display) or loop.wd.scan_procs() != (allowed, games):
        return DEFER
    plan.check_day()
    out = OPS / time.strftime("daily_%Y%m%d_%H%M%S")
    if free_only:
        rc = run_daily(SimpleNamespace(display=display, out_dir=str(out), no_refill=True, refill_only=True))
        if not rc:
            plan.save(last_free_check=time.time())
        return rc
    plan.save(attempts=plan.data.get("attempts", 0) + 1, run=out.name, completed=False)
    args = SimpleNamespace(display=display, out_dir=str(out), no_refill=False, refill_only=False, plan=plan)
    rc = run_daily(args)
    return 0 if not rc and plan.status() == "complete" else rc or 4


def tick(owner_fd=None):
    if not enabled():
        return 0
    plan = DailyPlan()
    if plan.status() != "pending" and (owner_fd is not None or not plan.free_check_due()):
        return 0
    if owner_fd is not None:
        # Only the already-locked Mirror child may yield its own slot before a fresh run.
        if not os.path.samestat(os.fstat(owner_fd), RUNNER.stat()):
            return DEFER
        try:
            fcntl.flock(owner_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return DEFER
        plan = DailyPlan()
        return execute(plan, parent=os.getppid()) if plan.status() == "pending" else 0
    LOOP.parent.mkdir(parents=True, exist_ok=True)
    with LOOP.open("a") as loop, RUNNER.open("a") as runner:
        try:
            for lock in (loop, runner):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return DEFER
        plan = DailyPlan()
        return execute(plan) if plan.status() == "pending" or plan.free_check_due() else 0


def before_mirror(args, lock):
    if not managed_display.matches(args.display):
        return not managed_display.enabled()
    if (not enabled() or args.start_floor or args.recover_from
            or args.resume_in_place or DailyPlan().status() != "pending"):
        return True
    fd = lock.fileno()
    result = subprocess.run(
        [sys.executable, "-m", "scripts.ops.daily_schedule", "--owner-fd", str(fd)],
        cwd=ROOT, pass_fds=(fd,), check=False,
    )
    return result.returncode == 0 and DailyPlan().status() != "pending"


OVERDUE_HOURS = 2


def alert_if_overdue(now=None):
    """Raise one notification when dailies keep deferring long after the reset."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from scripts.ops import autoheal

    local = datetime.now(ZoneInfo("Asia/Seoul")) if now is None else now
    hours = (local.hour - 6) % 24 + local.minute / 60
    if hours < OVERDUE_HOURS or DailyPlan().status() != "pending":
        return False
    return autoheal.notify_once("daily_overdue", f"今日日常已推迟 {hours:.0f} 小时未执行，请检查游戏是否开在主桌面或卡在弹窗")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    if args.status:
        plan = DailyPlan()
        sys.stdout.write(json.dumps(dict(enabled=enabled(), game_day=plan.day,
                                         status=plan.status(), progress=plan.data)) + "\n")
        return 0
    rc = tick(args.owner_fd)
    if rc == DEFER and args.owner_fd is None:
        alert_if_overdue()
    sys.stdout.write(f"DAILY_SCHEDULE game_day={daily_refill.game_day()} rc={rc}\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
