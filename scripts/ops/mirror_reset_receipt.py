"""Reconcile a missed weekly receipt using two empty entrances and two independent lobby reads."""

from __future__ import annotations

import fcntl
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ops import daily_schedule, managed_display, mirror_input_guard, mirror_repair
from scripts.ops import mirror_recovery as rc
from scripts.ops.mirror_credit import _field, _ocr
from scripts.ops.mirror_state import read_json

MISSING = "无法核实奖励回执，保留当前画面"


def require(ok):
    if not ok:
        raise rc.RecoveryDenied("周刷新余额、空入口或归属未核实，禁止再次领取")


def rollover(saved, previous, daily_modules):
    try:
        last = previous["battle_events"][-1]
        return bool(
            saved["mode"] == previous["mode"] == "farm_hard"
            and saved["team"] == saved["formation_number"] == 2
            and saved["outcome"] == "exception:cannotOperateGameError"
            and saved["error_detail"] == MISSING
            and saved["max_floor"] == saved["start_floor"] == 0
            and saved["battle_events"] == []
            and not saved.get("recovery")
            and type(daily_modules) is int
            and daily_modules == saved["modules_before"] >= 38
            and all(
                saved.get(k) is None
                for k in ("modules_after", "entry_starlight", "starlight_after", "modules_consumed")
            )
            and previous["outcome"] == "timeout"
            and previous["team"] == 1
            and last["floor"] == previous["max_floor"] == 4
            and last["exit_scene"] == "reward_card"
            and last["stalled"] is False
            and previous.get("starlight_after") is None
            and previous["modules_before"] == previous["modules_after"] >= 20
            and previous["entry_starlight"] >= 30
        )
    except (TypeError, KeyError, AttributeError, IndexError):
        return False


def offer_total(page, start):
    if page[1] != (2560, 1440) or type(start) is not int:
        return None
    anchors = [
        (str(start), 2315, 228),
        ("探索结束奖励", 1279, 244),
        ("探索完成", 2215, 316),
        ("4层", 700, 842),
        ("[HARD]", 699, 888),
        ("6/6", 701, 940),
        ("星芒", 994, 873),
        ("3/3", 939, 507),
        ("0/1000", 1914, 526),
        ("领取", 1723, 1090),
        ("-18", 1935, 1090),
        ("转到列表", 1281, 1090),
    ]
    if any(_field(page, x, y, 52, 20) != text for text, x, y in anchors):
        return None
    gain = _field(page, 995, 940, 45, 23)
    if gain and gain.isdigit() and 0 < int(gain) and start + int(gain) < 1100:
        return start + int(gain)
    return None


def back(balance, expected, owner, read_entry, click_back, read_lobby):
    """Only the back arrow can be sent. No credit is inferred from either balance alone."""
    for _ in range(2):
        owner()
        require(read_entry() == balance)
    owner()
    require(click_back(190, 93) is True)
    for _ in range(2):
        owner()
        require(read_lobby() == expected)
    owner()
    return True


def empty(path, screen):
    require(
        not screen.get("danger_flags")
        and not screen.get("capture_error")
        and screen["image_size"] == [2560, 1440]
        and mirror_repair._back_arrow(path)
        and _field((screen["ocr_items"], screen["image_size"]), 2301, 581, 68, 30) == "40/1000"
    )
    return rc.empty_menu_value(screen, image=path)


def archive(run, saved, game, plan):
    files = mirror_repair._files(run, False)
    require(
        len(files) >= 2
        and files[-1] == run
        and not files[-2].is_symlink()
        and files[-2].name == plan.data.get("poster_close")
        and plan.status() == "complete"
    )
    previous = read_json(files[-2] / "cycle_summary.json")
    require(rollover(saved, previous, plan.data.get("modules")) and read_json(run / "cycle_summary.json") == saved)
    names = ("lobby_before.png", "reward_offer.png", "unverified_after.png", "cycle_summary.json")
    paths = [run / n for n in names]
    require(all(p.is_file() and not p.is_symlink() for p in paths))
    a, b, c, d = [p.stat().st_mtime for p in paths]
    require(
        game
        and game < previous["interrupted_at"] < a < b < c <= d <= time.time() <= d + 3600
        and not any(
            (run / name).exists() for name in ("verified_reward.png", "reward_pending_total.png", "lobby_after.png")
        )
    )
    require(_field(_ocr(paths[0]), 922, 1282, 80, 36) == str(saved["modules_before"]))
    balance = offer_total(_ocr(paths[1]), previous["entry_starlight"])
    screen, code = rc.inspect_screen(image_path=paths[2], no_save=True, quiet=False)
    require(
        not code
        and screen.get("source") == "offline_image"
        and balance is not None
        and empty(paths[2], screen) == balance
    )
    return balance


def return_to_farm(run, saved, stamp):
    from scripts.ops import mirror_loop as loop

    with daily_schedule.RUNNER.open("a") as lock, TemporaryDirectory(prefix="aalc-reset-") as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        display = managed_display.active()
        game = rc.current_game_start()
        plan = daily_schedule.DailyPlan()
        state = loop.load_state()
        require(
            run.parent == daily_schedule.OPS
            and display
            and state.get("phase") == "PAUSED"
            and str(state.get("wait_reason")).startswith("星芒不足转困五")
            and not any(
                state.get(k)
                for k in (
                    "user_stop",
                    "stop",
                    "stop_reason",
                    "pause_requested",
                    "request_id",
                    "dispatch_id",
                    "accepted_at",
                )
            )
        )
        balance = archive(run, saved, game, plan)
        expected = saved["modules_before"] - 18

        def owner():
            runners, games = loop.wd.scan_procs()
            require(
                not runners
                and len(games) == 1
                and loop.game_in_loop_scope(games)
                and loop.load_state() == state
                and loop.STATE_PATH.stat().st_mtime_ns == stamp
                and loop._runner_slot_available()
                and managed_display.matches(display)
                and rc.current_game_start() == game
                and mirror_input_guard.idle(display)
                and daily_schedule.DailyPlan().status() == "complete"
                and daily_schedule.daily_refill.game_day() == plan.day
                and mirror_repair._files(run, False)[-1:] == [run]
                and read_json(run / "cycle_summary.json") == saved
            )

        def screen():
            path = Path(tmp) / f"verify-{time.monotonic_ns()}.png"
            sc, code = rc.inspect_screen(display=display, save_path=path, quiet=False)
            require(
                not code
                and sc.get("saved_path") == str(path)
                and sc["display"] == display
                and rc.current_game_start(candidates=sc["processes"]["limbus"]) == game
            )
            rc.check_screen(sc)
            return path, sc

        def lobby():
            path, sc = screen()
            require(sc["scene"] == "lobby" and {"玻璃窗", "驾驶席"} <= set(rc._words(sc)))
            return int(_field(_ocr(path), 922, 1282, 80, 36) or -1)

        def click(x, y):
            from module.automation import auto

            auto.prepare_input()
            owner()
            sent = auto.mouse_click_settled(x, y, isolated=display, expires=time.monotonic() + 1.5)
            auto.sleep(2)
            return sent

        back(balance, expected, owner, lambda: empty(*screen()), click, lobby)
        return balance, expected
