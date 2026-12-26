"""Unit tests for stamina stockpile guardian and login attendance modal handling."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

from module.navigation import NavResult
from scripts.ops import page_nav, relaunch_and_login, stamina_stockpile


def test_estimate_stamina_uncalibrated() -> None:
    est = stamina_stockpile.estimate_stamina({}, now=1000.0)
    assert est["calibrated"] is False
    assert est["estimated_stamina"] is None
    assert est["sec_to_wake"] == 0


def test_estimate_stamina_regen_and_dynamic_cap() -> None:
    base_ts = 1_700_000_000.0
    # 6h57m = 25020s = 69 * 360 + 180 -> 10 + 69 = 79 / 136
    ledger = {"stamina": 10, "stamina_cap": 136, "observed_at": base_ts, "wake_margin": 16}
    est = stamina_stockpile.estimate_stamina(ledger, now=base_ts + 25020)
    assert est["calibrated"] is True
    assert est["estimated_stamina"] == 79
    assert est["wake_threshold"] == 120
    assert est["sec_to_wake"] == (120 - 79) * 360 - 180
    assert est["sec_to_full"] == (136 - 79) * 360 - 180

    # Clamps at dynamic cap=137
    ledger_dyn = {"stamina": 100, "stamina_cap": 137, "observed_at": base_ts, "wake_margin": 16}
    est_dyn = stamina_stockpile.estimate_stamina(ledger_dyn, now=base_ts + 50 * 360)
    assert est_dyn["estimated_stamina"] == 137
    assert est_dyn["wake_threshold"] == 121
    assert est_dyn["sec_to_wake"] == 0
    assert est_dyn["sec_to_full"] == 0


def test_should_wake_priority_rules() -> None:
    now = 1_700_010_000.0
    assert stamina_stockpile.should_wake({"enabled": False}, "pending", now=now) == (False, "disabled")
    assert stamina_stockpile.should_wake({"enabled": False}, "complete", now=now, force=True) == (True, "forced")

    backoff = {
        "enabled": True,
        "consecutive_failures": 3,
        "last_failure_at": now - 600,
        "stamina": 130,
        "stamina_cap": 136,
        "observed_at": now - 60,
    }
    assert stamina_stockpile.should_wake(backoff, "pending", now=now) == (False, "failure_backoff")

    low = {"enabled": True, "stamina": 20, "stamina_cap": 136, "observed_at": now - 60, "wake_margin": 16}
    assert stamina_stockpile.should_wake(low, "pending", now=now) == (True, "daily_pending")
    wake, reason = stamina_stockpile.should_wake(low, "complete", now=now)
    assert wake is False
    assert reason == "waiting:20/136<120"

    near_full = {"enabled": True, "stamina": 119, "stamina_cap": 136, "observed_at": now - 360, "wake_margin": 16}
    assert stamina_stockpile.should_wake(near_full, "complete", now=now) == (True, "stamina_near_full:120/136")

    uncal = {"enabled": True}
    assert stamina_stockpile.should_wake(uncal, "complete", now=now) == (True, "uncalibrated")


def _setup_tick_mocks(
    monkeypatch,
    tmp_path: Path,
    *,
    daily_status: str,
    games: list[int],
    scene: str,
    stamina_before: int,
    stamina_after: int,
    modules_before: int = 18,
    modules_after: int = 23,
    cap: int = 136,
):
    events: list[tuple[str, object]] = []
    ledger_path = tmp_path / "stamina_ledger.json"
    lock_path = tmp_path / "stockpile.lock"
    stamina_stockpile.save_ledger({"enabled": True, "wake_margin": 16}, ledger_path)

    class FakePlan:
        day = "2026-12-24"
        data = {}

        def status(self):
            return daily_status

        def save(self, **kwargs):
            events.append(("plan_save", kwargs))

    import scripts.ops.inspect_screen as inspect_mod
    import scripts.ops.run_daily_once as daily_mod
    import scripts.ops.run_mirror_cycle as mirror_mod
    import scripts.ops.watchdog_mirror as wd_mod

    state = {"games": list(games), "reads": 0}

    def fake_scan_procs():
        return [], list(state["games"])

    def fake_relaunch():
        events.append(("relaunch", True))
        state["games"] = [999]
        return True

    def fake_read_resources():
        state["reads"] += 1
        if state["reads"] == 1:
            return modules_before, stamina_before, cap, None
        return modules_after, stamina_after, cap, None

    def fake_run_daily(daily_args):
        events.append(("run_daily", (daily_args.no_refill, daily_args.refill_only)))
        if not daily_args.no_refill:
            nonlocal daily_status
            daily_status = "complete"
        return 0

    def fake_close():
        events.append(("close_game", True))
        return True

    monkeypatch.setattr(stamina_stockpile.daily_schedule, "DailyPlan", FakePlan)
    monkeypatch.setattr(stamina_stockpile.daily_schedule, "LOOP", tmp_path / "loop.lock")
    monkeypatch.setattr(stamina_stockpile.daily_schedule, "RUNNER", tmp_path / "runner.lock")
    monkeypatch.setattr(stamina_stockpile, "PAGE_NAV_EVENTS_PATH", tmp_path / "page_nav_events.jsonl")
    monkeypatch.setattr(stamina_stockpile.managed_display, "free_display", lambda: ":2")
    monkeypatch.setattr(stamina_stockpile.managed_display, "active", lambda: ":2")
    monkeypatch.setattr(stamina_stockpile, "close_managed_game", fake_close)
    monkeypatch.setattr(wd_mod, "scan_procs", fake_scan_procs)
    monkeypatch.setattr(wd_mod, "relaunch_game", fake_relaunch)
    monkeypatch.setattr(inspect_mod, "collect_processes", lambda: {"ops_runners": []})
    monkeypatch.setattr(
        inspect_mod,
        "inspect_screen",
        lambda display=None, no_save=True, **_kw: ({"scene": scene, "danger_flags": [], "display_alive": True}, 0),
    )
    monkeypatch.setattr(daily_mod, "run_daily", fake_run_daily)
    monkeypatch.setattr(mirror_mod, "read_lobby_resources", fake_read_resources)
    return events, ledger_path, lock_path


def test_tick_converts_and_closes_when_launched(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="complete",
        games=[],
        scene="lobby",
        stamina_before=121,
        stamina_after=1,
    )
    args = SimpleNamespace(force=False, keep_open=False, force_close=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 0
    assert ("relaunch", True) in events
    assert ("run_daily", (True, True)) in events
    assert ("close_game", True) in events
    saved = stamina_stockpile.load_ledger(ledger_path)
    assert saved["modules"] == 23
    assert saved["stamina"] == 1
    assert saved["stamina_cap"] == 136


def test_tick_keep_open_skips_close(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="complete",
        games=[],
        scene="lobby",
        stamina_before=80,
        stamina_after=0,
    )
    args = SimpleNamespace(force=True, keep_open=True, force_close=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 0
    assert ("run_daily", (True, True)) in events
    assert ("close_game", True) not in events


def test_tick_daily_pending_runs_full_and_closes(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="pending",
        games=[],
        scene="lobby",
        stamina_before=50,
        stamina_after=10,
    )
    args = SimpleNamespace(force=False, keep_open=False, force_close=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 0
    assert ("run_daily", (False, False)) in events
    assert ("close_game", True) in events


def test_tick_defers_when_user_in_game(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="pending",
        games=[12345],
        scene="battle",
        stamina_before=125,
        stamina_after=125,
    )
    args = SimpleNamespace(force=False, keep_open=False, force_close=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == os.EX_TEMPFAIL
    assert ("relaunch", True) not in events
    assert not any(k == "run_daily" for k, _ in events)
    assert ("close_game", True) not in events


def test_classify_login_modal_attendance_inner_outer_and_unsafe() -> None:
    # Inner Christmas Attendance Check Event modal with 获得奖励 + 确认
    inner = [
        ("Christmas Attendance Check Event", 1280, 220),
        ("获得奖励", 1281, 501),
        ("确认", 1312, 944),
        ("玻璃窗", 1600, 1300),
        ("驾驶席", 1800, 1300),
    ]
    assert relaunch_and_login.classify_login_modal(inner, 2560, 1440) == ("click", ("确认", 1312, 944))

    # Outer Christmas Attendance Check Event overlay covering lobby (no 玻璃窗/驾驶席) -> ESC
    outer = [
        ("Christmas Attendance Check Event", 1280, 220),
        ("2026 Christmas Event Banner", 1200, 600),
        ("第14天", 1800, 800),
    ]
    assert relaunch_and_login.classify_login_modal(outer, 2560, 1440) == ("esc", None)

    # When lobby nav is already visible underneath and no button exists, never press ESC blindly
    lobby_visible = [
        ("Christmas Attendance Check Event", 1280, 220),
        ("玻璃窗", 1600, 1300),
        ("驾驶席", 1800, 1300),
    ]
    assert relaunch_and_login.classify_login_modal(lobby_visible, 2560, 1440) is None

    # Clean lobby -> None
    clean = [
        ("玻璃窗", 1600, 1300),
        ("驾驶席", 1800, 1300),
        ("请叫我布隆布隆。", 400, 1100),
    ]
    assert relaunch_and_login.classify_login_modal(clean, 2560, 1440) is None

    # Unsafe dialog words are NEVER classified as dismissable modal
    unsafe = [
        ("Christmas Attendance Check Event", 1280, 220),
        ("消耗狂气", 1280, 600),
        ("确认", 1312, 944),
    ]
    assert relaunch_and_login.classify_login_modal(unsafe, 2560, 1440) == ("unsafe", None)


_SINNERS_ITEMS = [
    {"text": t}
    for t in ("预设#1", "SINICOST", "全人格", "编队", "玻璃窗", "驾驶席")
]
_LOBBY_ITEMS = [
    {"text": t}
    for t in ("玻璃窗", "驾驶席", "罪人", "提取")
]
_DANGER_ITEMS = [
    {"text": t}
    for t in ("设置", "画面", "声音", "退出游戏")
]


def _read_nav_events(tmp_path: Path) -> list[dict]:
    path = tmp_path / "page_nav_events.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_tick_defers_when_user_on_sinners_even_if_scene_says_lobby(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="pending",
        games=[12345],
        scene="lobby",
        stamina_before=125,
        stamina_after=125,
    )
    import scripts.ops.inspect_screen as inspect_mod

    monkeypatch.setattr(
        inspect_mod,
        "inspect_screen",
        lambda display=None, no_save=True, **_kw: (
            {"scene": "lobby", "danger_flags": [], "display_alive": True, "ocr_items": _SINNERS_ITEMS},
            0,
        ),
    )
    nav_calls: list[str] = []
    monkeypatch.setattr(page_nav, "run_return_to_lobby", lambda d=None: nav_calls.append(str(d)) or NavResult(True, ["lobby"], "ok"))

    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == os.EX_TEMPFAIL
    assert nav_calls == []
    assert not any(k == "run_daily" for k, _ in events)
    logged = _read_nav_events(tmp_path)
    assert logged and logged[-1]["page"] == "sinners" and logged[-1]["reason"] == "user_in_game"


def test_tick_navigates_from_sinners_when_launched_by_us(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="complete",
        games=[],
        scene="lobby",
        stamina_before=121,
        stamina_after=1,
    )
    import scripts.ops.inspect_screen as inspect_mod

    frames = [
        {"scene": "lobby", "danger_flags": [], "display_alive": True, "ocr_items": _SINNERS_ITEMS},
        {"scene": "lobby", "danger_flags": [], "display_alive": True, "ocr_items": _LOBBY_ITEMS},
    ]
    idx = {"i": 0}

    def fake_inspect(display=None, no_save=True, **_kw):
        frame = frames[min(idx["i"], len(frames) - 1)]
        idx["i"] += 1
        return frame, 0

    monkeypatch.setattr(inspect_mod, "inspect_screen", fake_inspect)
    nav_calls: list[str] = []
    monkeypatch.setattr(
        page_nav,
        "run_return_to_lobby",
        lambda d=None: nav_calls.append(str(d)) or NavResult(True, ["sinners", "lobby"], "reached_lobby"),
    )

    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 0
    assert nav_calls == [":2"]
    assert ("run_daily", (True, True)) in events
    assert ("close_game", True) in events
    logged = _read_nav_events(tmp_path)
    assert any(e["nav_ok"] is True and e["path"] == ["sinners", "lobby"] for e in logged)


def test_tick_nav_failure_records_reason_and_closes(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="complete",
        games=[],
        scene="lobby",
        stamina_before=121,
        stamina_after=1,
    )
    import scripts.ops.inspect_screen as inspect_mod

    monkeypatch.setattr(
        inspect_mod,
        "inspect_screen",
        lambda display=None, no_save=True, **_kw: (
            {"scene": "lobby", "danger_flags": [], "display_alive": True, "ocr_items": _SINNERS_ITEMS},
            0,
        ),
    )
    monkeypatch.setattr(
        page_nav,
        "run_return_to_lobby",
        lambda d=None: NavResult(False, ["sinners", "sinners", "sinners"], "stuck"),
    )

    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 3
    assert ("close_game", True) in events
    saved = stamina_stockpile.load_ledger(ledger_path)
    assert saved["last_error"] == "page_nav:stuck"
    logged = _read_nav_events(tmp_path)
    assert logged and logged[-1]["nav_ok"] is False and logged[-1]["reason"] == "stuck"


def test_tick_never_navigates_on_danger(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="complete",
        games=[],
        scene="settings_overlay",
        stamina_before=121,
        stamina_after=1,
    )
    import scripts.ops.inspect_screen as inspect_mod

    monkeypatch.setattr(
        inspect_mod,
        "inspect_screen",
        lambda display=None, no_save=True, **_kw: (
            {"scene": "settings_overlay", "danger_flags": ["has_settings_overlay"], "display_alive": True, "ocr_items": _DANGER_ITEMS},
            0,
        ),
    )
    nav_calls: list[str] = []
    monkeypatch.setattr(
        page_nav,
        "run_return_to_lobby",
        lambda d=None: nav_calls.append(str(d)) or NavResult(True, ["lobby"], "ok"),
    )

    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 3
    assert nav_calls == []
    assert ("close_game", True) in events
    logged = _read_nav_events(tmp_path)
    assert logged and logged[-1]["page"] == "danger"


def test_tick_page_nav_env_disable_keeps_legacy_behavior(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="complete",
        games=[],
        scene="lobby",
        stamina_before=121,
        stamina_after=1,
    )
    import scripts.ops.inspect_screen as inspect_mod

    monkeypatch.setenv("AALC_PAGE_NAV", "0")
    monkeypatch.setattr(
        inspect_mod,
        "inspect_screen",
        lambda display=None, no_save=True, **_kw: (
            {"scene": "lobby", "danger_flags": [], "display_alive": True, "ocr_items": _SINNERS_ITEMS},
            0,
        ),
    )
    nav_calls: list[str] = []
    monkeypatch.setattr(
        page_nav,
        "run_return_to_lobby",
        lambda d=None: nav_calls.append(str(d)) or NavResult(True, ["lobby"], "ok"),
    )

    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 0
    assert nav_calls == []
    assert ("run_daily", (True, True)) in events
    assert _read_nav_events(tmp_path) == []


_EVENT_POPUP_ITEMS = [
    {"text": t}
    for t in ("EV062", "Christmas Attendance Check Event", "第2天", "COMPLETE", "玻璃窗", "驾驶席")
]


def test_tick_dismisses_event_popup_even_when_not_launched_by_us(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="pending",
        games=[12345],
        scene="lobby",
        stamina_before=125,
        stamina_after=10,
    )
    import scripts.ops.inspect_screen as inspect_mod

    frames = [
        {"scene": "lobby", "danger_flags": [], "display_alive": True, "ocr_items": _EVENT_POPUP_ITEMS},
        {"scene": "lobby", "danger_flags": [], "display_alive": True, "ocr_items": _LOBBY_ITEMS},
    ]
    idx = {"i": 0}

    def fake_inspect(display=None, no_save=True, **_kw):
        frame = frames[min(idx["i"], len(frames) - 1)]
        idx["i"] += 1
        return frame, 0

    monkeypatch.setattr(inspect_mod, "inspect_screen", fake_inspect)
    nav_calls: list[str] = []
    monkeypatch.setattr(
        page_nav,
        "run_return_to_lobby",
        lambda d=None: nav_calls.append(str(d)) or NavResult(True, ["event_popup", "lobby"], "reached_lobby"),
    )

    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 0
    assert nav_calls == [":2"]
    assert ("run_daily", (False, False)) in events
    logged = _read_nav_events(tmp_path)
    assert any(e["page"] == "event_popup" and e["reason"] == "event_popup" and e["nav_ok"] is True for e in logged)


def test_tick_defers_when_event_popup_nav_fails_for_user_game(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="pending",
        games=[12345],
        scene="lobby",
        stamina_before=125,
        stamina_after=125,
    )
    import scripts.ops.inspect_screen as inspect_mod

    monkeypatch.setattr(
        inspect_mod,
        "inspect_screen",
        lambda display=None, no_save=True, **_kw: (
            {"scene": "lobby", "danger_flags": [], "display_alive": True, "ocr_items": _EVENT_POPUP_ITEMS},
            0,
        ),
    )
    monkeypatch.setattr(
        page_nav,
        "run_return_to_lobby",
        lambda d=None: NavResult(False, ["event_popup", "event_popup", "event_popup"], "stuck"),
    )

    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == os.EX_TEMPFAIL
    assert not any(k == "run_daily" for k, _ in events)
    assert ("close_game", True) not in events
    logged = _read_nav_events(tmp_path)
    assert logged and logged[-1]["page"] == "event_popup" and logged[-1]["nav_ok"] is False


def test_tick_handoffs_to_mirror_loop_when_target_reached_with_auto_resume(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="complete",
        games=[],
        scene="lobby",
        modules_before=95,
        modules_after=101,
        stamina_before=120,
        stamina_after=0,
    )
    loop_state_path = tmp_path / "loop_state.json"
    loop_lock_path = tmp_path / "loop.lock"
    loop_state_path.write_text(
        json.dumps(
            {
                "phase": "PAUSED",
                "paused_phase": "STARTING",
                "wait_reason": "攒饼模式运行中（满 100 饼自动恢复刷牢）",
                "backoff_until": 999.0,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    stamina_stockpile.save_ledger(
        {
            "enabled": True,
            "wake_margin": 16,
            "target_modules": 100,
            "auto_resume_mirror": True,
            "prev_daily_timer_enabled": True,
        },
        ledger_path,
    )
    sys_calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        stamina_stockpile,
        "_systemctl_user",
        lambda *a, **_kw: (sys_calls.append(a) or SimpleNamespace(returncode=0, stdout="enabled\n")),
    )
    orig_handoff = stamina_stockpile.handoff_to_mirror_loop
    monkeypatch.setattr(
        stamina_stockpile,
        "handoff_to_mirror_loop",
        lambda ledger, **kw: orig_handoff(
            ledger,
            ledger_path=kw.get("ledger_path", ledger_path),
            loop_state_path=loop_state_path,
            loop_lock_path=loop_lock_path,
        ),
    )

    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 0
    assert ("close_game", True) not in events
    assert ("disable", "--now", stamina_stockpile.TIMER_UNIT) in sys_calls
    assert ("enable", "--now", stamina_stockpile.DAILY_TIMER_UNIT) in sys_calls

    saved = stamina_stockpile.load_ledger(ledger_path)
    assert saved["enabled"] is False
    assert saved["target_reached"] is True
    assert saved["target_modules"] == 100
    assert saved["auto_resume_mirror"] is True
    assert saved["last_handoff"] == "to_mirror_loop"

    loop_after = json.loads(loop_state_path.read_text(encoding="utf-8"))
    assert loop_after["phase"] == "STARTING"
    assert "wait_reason" not in loop_after
    assert "backoff_until" not in loop_after


def test_tick_target_reached_without_auto_resume_closes_game_and_stays_in_stockpile(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="complete",
        games=[],
        scene="lobby",
        modules_before=95,
        modules_after=101,
        stamina_before=120,
        stamina_after=0,
    )
    stamina_stockpile.save_ledger(
        {"enabled": True, "wake_margin": 16, "target_modules": 100, "auto_resume_mirror": False},
        ledger_path,
    )
    handoff_called = []
    monkeypatch.setattr(stamina_stockpile, "handoff_to_mirror_loop", lambda *a, **kw: handoff_called.append(True))

    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 0
    assert ("close_game", True) in events
    assert handoff_called == []
    saved = stamina_stockpile.load_ledger(ledger_path)
    assert saved["enabled"] is True and saved["target_reached"] is True


def test_enter_stockpile_from_low_modules_roundtrip_and_disabled_noop(monkeypatch, tmp_path: Path) -> None:
    ledger_path = tmp_path / "stamina_ledger.json"
    loop_state_path = tmp_path / "loop_state.json"
    loop_lock_path = tmp_path / "loop.lock"
    loop_state_path.write_text(json.dumps({"phase": "RUNNING"}), encoding="utf-8")

    # Disabled auto_resume_mirror -> clean no-op
    stamina_stockpile.save_ledger({"enabled": False, "auto_resume_mirror": False}, ledger_path)
    noop = stamina_stockpile.enter_stockpile_from_low_modules(
        modules=18,
        stamina_text="24/136",
        ledger_path=ledger_path,
        loop_state_path=loop_state_path,
        loop_lock_path=loop_lock_path,
    )
    assert noop == {"switched": False, "reason": "auto_cycle_disabled"}
    assert json.loads(loop_state_path.read_text(encoding="utf-8"))["phase"] == "RUNNING"

    # Enabled auto_resume_mirror -> switch back, pause without 星芒, update ledger & close game
    stamina_stockpile.save_ledger(
        {"enabled": False, "target_modules": 100, "auto_resume_mirror": True, "target_reached": True},
        ledger_path,
    )
    sys_calls: list[tuple[str, ...]] = []
    closed = []
    monkeypatch.setattr(
        stamina_stockpile,
        "_systemctl_user",
        lambda *a, **_kw: (sys_calls.append(a) or SimpleNamespace(returncode=0, stdout="enabled\n")),
    )
    monkeypatch.setattr(stamina_stockpile, "close_managed_game", lambda: (closed.append(True) or True))

    res = stamina_stockpile.enter_stockpile_from_low_modules(
        modules=18,
        stamina_text="24/136",
        reason="mirror_loop:stopped_low_modules",
        ledger_path=ledger_path,
        loop_state_path=loop_state_path,
        loop_lock_path=loop_lock_path,
    )
    assert res["switched"] is True and res["closed_game"] is True
    assert "星芒" not in res["wait_reason"]
    assert "20" in res["wait_reason"] and "100" in res["wait_reason"]
    assert ("disable", "--now", stamina_stockpile.DAILY_TIMER_UNIT) in sys_calls
    assert ("enable", "--now", stamina_stockpile.TIMER_UNIT) in sys_calls
    assert closed == [True]

    saved = stamina_stockpile.load_ledger(ledger_path)
    assert saved["enabled"] is True
    assert saved["target_reached"] is False
    assert saved["modules"] == 18
    assert saved["stamina"] == 24 and saved["stamina_cap"] == 136
    assert saved["prev_daily_timer_enabled"] is True

    loop_after = json.loads(loop_state_path.read_text(encoding="utf-8"))
    assert loop_after["phase"] == "PAUSED"
    assert loop_after["paused_phase"] == "STARTING"
    assert "星芒" not in loop_after["wait_reason"]


def test_mirror_module_stop_floor_is_20_and_report_accepts_legacy_and_new() -> None:
    import re
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parents[1]
    from scripts.ops import watchdog_mirror

    assert watchdog_mirror.RUNNER_ARGS[watchdog_mirror.RUNNER_ARGS.index("--min-modules") + 1] == "20"
    assert "DEFAULT_MIN_MODULES = 20" in (root / "scripts/ops/run_mirror_cycle.py").read_text(encoding="utf-8")
    fc_txt = (root / "scripts/ops/farm_chain.py").read_text(encoding="utf-8")
    assert '"--min-modules", "10"' not in fc_txt and '"--min-modules", "20"' in fc_txt
    mr_txt = (root / "scripts/ops/mirror_report.py").read_text(encoding="utf-8")
    m = re.search(r'r"(\^\\\[PRE_CHECK\\\].*?min_modules=\\d\+\$)"', mr_txt)
    assert m is not None
    pat = re.compile(m.group(1), re.M)
    assert pat.findall("[PRE_CHECK] modules=15 stamina=10/136 min_modules=10")
    assert pat.findall("[PRE_CHECK] modules=25 stamina=10/136 min_modules=20")


def test_tick_relaunch_failed_closes_orphan_game_unless_keep_open(monkeypatch, tmp_path: Path) -> None:
    events, ledger_path, lock_path = _setup_tick_mocks(
        monkeypatch,
        tmp_path,
        daily_status="complete",
        games=[],
        scene="lobby",
        stamina_before=125,
        stamina_after=5,
    )
    import scripts.ops.watchdog_mirror as wd_mod

    monkeypatch.setattr(wd_mod, "relaunch_game", lambda: False)
    args = SimpleNamespace(force=False, keep_open=False, force_close=False, no_page_nav=False)
    rc = stamina_stockpile.cmd_tick(args, ledger_path=ledger_path, lock_path=lock_path)
    assert rc == 2
    assert ("close_game", True) in events

    events.clear()
    args_keep = SimpleNamespace(force=True, keep_open=True, force_close=False, no_page_nav=False)
    rc_keep = stamina_stockpile.cmd_tick(args_keep, ledger_path=ledger_path, lock_path=lock_path)
    assert rc_keep == 2
    assert ("close_game", True) not in events


def test_relaunch_dismiss_event_popup_x_uses_verified_template() -> None:
    calls: list[tuple] = []

    class _FakeAuto:
        screenshot = None

        def find_element(self, target, find_type="image", threshold=0.9, take_screenshot=True):
            calls.append(("find", target, find_type, threshold, take_screenshot))
            return (2313, 328)

        def mouse_click(self, x, y):
            calls.append(("click", x, y))

    fake = _FakeAuto()
    ok = relaunch_and_login._dismiss_event_popup_x(fake, object())
    assert ok is True
    assert ("find", "home/event_close_x_assets.png", "image", 0.80, False) in calls
    assert ("click", 2313, 328) in calls

    class _MissAuto:
        screenshot = None

        def find_element(self, *a, **kw):
            return None

        def mouse_click(self, x, y):
            raise AssertionError("must not click when template misses")

    assert relaunch_and_login._dismiss_event_popup_x(_MissAuto(), object()) is False
