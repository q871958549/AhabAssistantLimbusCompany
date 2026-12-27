"""Run the daily plan, or just finish the game day's outstanding refills in a free lobby."""

from __future__ import annotations

import argparse
import fcntl
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.getLogger("RapidOCR").setLevel(logging.WARNING)


def _emit(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def _save_lobby_shot(auto_obj: Any, out_png: Path) -> None:
    img = auto_obj.take_screenshot(gray=False)
    if img is not None:
        out_png.parent.mkdir(parents=True, exist_ok=True)
        img.save(out_png)
        _emit(f"SAVED_LOBBY: {img.size} -> {out_png}")


def _verified_lobby(display: str) -> bool:
    """Allow a brief rendering transition, without repeating any daily action."""
    from scripts.ops.inspect_screen import inspect_screen

    for attempt in range(3):
        if attempt:
            time.sleep(0.55)
        end, rc = inspect_screen(display=display, no_save=True)
        if not end.get("display_alive") or end.get("danger_flags") or not end.get("processes", {}).get("limbus"):
            return False
        if not rc and end.get("scene") == "lobby" and not end.get("capture_error"):
            return True
        scene = end.get("scene")
        if scene not in ("unknown", "loading", None) and not (
            scene in ("no_display", "lobby") and end.get("capture_error")
        ):
            return False
        _emit(f"大厅画面待确认 {attempt + 1}/3 scene={scene} rc={rc} capture_error={bool(end.get('capture_error'))}")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Run daily tasks on an isolated display.")
    parser.add_argument("--display", help="Isolated X11 display (defaults to the managed game)")
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "logs" / "ops"),
        help="Directory for daily post-run screenshot (default: logs/ops)",
    )
    parser.add_argument("--refill-only", action="store_true", help="Only top up today's refills and convert modules")
    parser.add_argument("--no-refill", action="store_true", help="Convert natural stamina only")
    args = parser.parse_args()
    from scripts.ops import managed_display

    display = managed_display.active()
    if not display or (managed_display.enabled() and args.display and display != args.display):
        _emit("未核实独立游戏窗口，保留现场")
        return os.EX_TEMPFAIL
    args.display = args.display or display
    from scripts.ops.inspect_screen import collect_processes

    lock_path = ROOT / "logs" / "ops" / "mirror-runner.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return os.EX_TEMPFAIL
        if collect_processes()["ops_runners"]:
            return os.EX_TEMPFAIL
        if not args.no_refill and not args.refill_only and managed_display.matches(args.display):
            from scripts.ops.daily_schedule import DailyPlan, enabled

            if enabled():
                args.plan = DailyPlan()
                if args.plan.status() != "pending":
                    _emit(f"DAILY_SKIP day={args.plan.day} status={args.plan.status()}")
                    return 0
        return run_daily(args)


def run_daily(args) -> int:
    from scripts.ops.daily_refill import confirm_after_battles, needs_post_battle_quote, refill
    from scripts.ops.daily_schedule import EXP_TARGET
    from scripts.ops.inspect_screen import inspect_screen
    from scripts.ops.run_mirror_cycle import read_lobby_resources

    os.environ["AALC_ISOLATED_DISPLAY"] = args.display
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "diag_post_daily_lobby.png"

    from module.automation import auto
    from module.config import cfg
    from module.game_and_screen import screen
    from tasks.base.back_init_menu import back_init_menu
    from tasks.base.make_enkephalin_module import make_enkephalin_module
    from tasks.base.script_task_scheme import (
        Daily_task_wrapper,
        onetime_EXP_process,
        onetime_thread_process,
        query_thread_daily_bonus,
        to_get_reward,
    )
    from tasks.battle import battle
    from utils.path_manager import path_manager

    # Never write config.yaml from automation runner
    cfg._save_config = lambda *a, **kw: None
    cfg.save_config = lambda *a, **kw: None
    cfg.save = lambda *a, **kw: None
    cfg.flush = lambda *a, **kw: None
    if hasattr(cfg, "_schedule_save"):
        cfg._schedule_save = lambda *a, **kw: None
    if hasattr(cfg, "_save_now"):
        cfg._save_now = lambda *a, **kw: None

    target = 0 if args.no_refill or not cfg.buy_enkephalin else min(3, max(0, cfg.set_lunacy_to_enkephalin))
    plan = getattr(args, "plan", None)
    # Only the price-checked daily step can spend. Disable the general task planner's purchase.
    cfg.config.buy_enkephalin = False
    cfg.config.skip_enkephalin = True
    cfg.config.daily_task = True
    cfg.config.set_EXP_count = EXP_TARGET
    cfg.config.set_thread_count = 3
    cfg.config.get_reward = True
    cfg.config.claim_mission_rewards = True
    cfg.config.claim_battle_pass_rewards = False
    cfg.config.claim_mail_rewards = True
    # Decouple automated dailies from Formation #1 (reserved for user); use dedicated Row 4 Burn team.
    cfg.config.daily_teams = 4
    for _day_key in (
        "EXP_day_1_2",
        "EXP_day_3_4",
        "EXP_day_5_6",
        "EXP_day_7",
        "thread_day_1",
        "thread_day_2",
        "thread_day_3",
        "thread_day_4",
        "thread_day_5",
        "thread_day_6",
        "thread_day_7",
    ):
        setattr(cfg.config, _day_key, 4)
    cfg.config.daily_sinner_order = [0, 2, 0, 1, 5, 0, 0, 0, 6, 4, 0, 3]

    auto.clear_stop()
    battle.running = True
    t0 = time.monotonic()

    try:
        if not screen.init_handle():
            _emit("STATUS=HANDLE_INIT_FAILED")
            return 2
        path_manager.initialize_paths()
        auto.prepare_input()
        live, rc = inspect_screen(display=args.display, no_save=True)
        if rc or live["scene"] != "lobby" or live["danger_flags"] or not live["processes"]["limbus"]:
            _emit("STATUS=LOBBY_REQUIRED")
            return 3

        if plan:
            plan.check_day()
            if target != 3:
                raise RuntimeError("当前换体设置与每日三次计划不一致")
        receipt = refill(auto, target)
        _emit(f"REFILL={receipt}")
        if plan:
            if receipt.get("day") != plan.day or not receipt.get("verified"):
                raise RuntimeError("未确认当日换体记录")
            plan.save(refill=receipt, completed=False)

        def lobby_modules():
            if not _verified_lobby(args.display):
                raise RuntimeError("尚未确认回到大厅")
            count = read_lobby_resources()[0]
            if type(count) is not int or count < 0:
                raise RuntimeError("无法确认大厅模块数")
            return count

        def remaining_bonus():
            first = query_thread_daily_bonus(verified_only=True)
            second = query_thread_daily_bonus(verified_only=True)
            if not back_init_menu(allow_restart=False):
                raise RuntimeError("查询加成后未能回到大厅")
            if first is None or first != second or first[1] != 3:
                raise RuntimeError("两次纺锤加成读数不一致")
            return first[0]

        def needs_conversion():
            shot = auto.take_screenshot(gray=False)
            if shot is None:
                raise RuntimeError("无法确认大厅体力")
            modules, stamina, _, _ = read_lobby_resources(shot)
            _emit(f"LOBBY modules={modules} stamina={stamina}")
            return stamina is None or stamina >= 20

        if plan:
            plan.reconcile_experience(lobby_modules)
        # Do not hide an interrupted batch's debit by producing fresh modules.
        pending_thread = plan is not None and plan.data.get("thread_before") is not None
        if not pending_thread and needs_conversion() and not (
            make_enkephalin_module(skip=False) and back_init_menu(allow_restart=False)
        ):
            return 4
        if not args.refill_only:
            _emit(f"Daily EXP target={EXP_TARGET} confirmed={plan.exp_count() if plan else 0}, Thread target=3")
            if plan:
                plan.battles(modules=lobby_modules, experience=onetime_EXP_process,
                             thread=onetime_thread_process, remaining=remaining_bonus)
                plan.check_day()
                if needs_post_battle_quote(receipt, plan.day):
                    lobby_modules()
                    receipt = confirm_after_battles(auto, receipt)
                    _emit(f"REFILL_AFTER_BATTLES={receipt}")
                    plan.save(refill=receipt)
            else:
                Daily_task_wrapper(convert_after=False)()
            if not plan or not plan.data.get("rewards"):
                claimed = to_get_reward()
                if plan and claimed is not True:
                    raise RuntimeError("任务或邮件奖励尚未核实")
                if plan:
                    plan.save(rewards=True)
            if not back_init_menu(allow_restart=False):
                return 4
            if needs_conversion():
                if not make_enkephalin_module(cancel=True, skip=False, task_name="日常后补压饼"):
                    return 4
                if not back_init_menu(allow_restart=False):
                    return 4

        ok_end = _verified_lobby(args.display)
        if ok_end:
            modules, stamina, _, _ = read_lobby_resources()
            _emit(f"FINAL modules={modules} stamina={stamina}")
            ok_end = type(modules) is int and modules >= 0 and type(stamina) is int and 0 <= stamina < 20
        _save_lobby_shot(auto, out_png)
        if plan and ok_end:
            plan.finish(modules, stamina)
        if ok_end and not args.refill_only:
            from scripts.ops.box_sync import enqueue_after
            enqueue_after("daily")
        status = "REFILL_DONE" if args.refill_only else "DAILY_DONE"
        _emit(f"STATUS={status} ok_end={ok_end} elapsed={time.monotonic() - t0:.1f}s")
        return 0 if ok_end else 4
    except Exception as exc:
        _emit(f"STATUS=DAILY_ERROR exc={type(exc).__name__}: {exc}")
        traceback.print_exc(limit=8)
        try:
            _save_lobby_shot(auto, out_png)
        except Exception:
            pass
        return 1
    finally:
        battle.running = False


if __name__ == "__main__":
    raise SystemExit(main())
