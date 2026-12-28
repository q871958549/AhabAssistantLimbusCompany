import pytest

from scripts.ops import autoheal

IDLE = dict(runners=[], games=[1], in_scope=True, scene="lobby", danger=[])


def test_host_instance_closes_only_idle_lobby_outside_scope():
    assert autoheal.host_instance_action(runners=[], games=[1], in_scope=False, scene="lobby", danger=[]) == "close"
    assert autoheal.host_instance_action(runners=[], games=[1], in_scope=False, scene="battle", danger=[]) == "escalate"
    assert autoheal.host_instance_action(runners=[], games=[1], in_scope=False, scene="lobby", danger=["x"]) == "escalate"
    assert autoheal.host_instance_action(runners=[], games=[1], in_scope=False, scene=None, danger=[]) == "escalate"
    assert autoheal.host_instance_action(runners=[9], games=[1], in_scope=False, scene="lobby", danger=[]) == "none"
    assert autoheal.host_instance_action(runners=[], games=[1], in_scope=True, scene="lobby", danger=[]) == "none"


def test_stall_waits_for_backoff_then_proceeds():
    rec = {"day": "d", "attempts": 0, "stalled_at": 1000.0}
    assert autoheal.stall_action(rec, now=1100.0, **IDLE) == "wait"
    assert autoheal.stall_action(rec, now=1300.0, **IDLE) == "proceed"
    rec.update(attempts=1, last=1300.0)
    assert autoheal.stall_action(rec, now=1300.0 + 600, **IDLE) == "wait"
    assert autoheal.stall_action(rec, now=1300.0 + 900, **IDLE) == "proceed"


def test_stall_never_acts_on_unknown_screens_or_live_runners():
    rec = {"attempts": 0, "stalled_at": 1.0}
    assert autoheal.stall_action(rec, now=10_000.0, **{**IDLE, "scene": "unknown"}) == "escalate"
    assert autoheal.stall_action(rec, now=10_000.0, **{**IDLE, "danger": ["modal"]}) == "escalate"
    assert autoheal.stall_action(rec, now=10_000.0, **{**IDLE, "runners": [5]}) == "wait"
    assert autoheal.stall_action(rec, now=10_000.0, **{**IDLE, "games": []}) == "proceed"
    assert autoheal.stall_action(rec, now=10_000.0, **{**IDLE, "in_scope": False}) == "close"


def test_stall_escalates_after_daily_limit():
    rec = {"attempts": autoheal.STALL_DAILY_LIMIT, "stalled_at": 0.0}
    assert autoheal.stall_action(rec, now=1e9, **IDLE) == "escalate"


def test_stall_record_resets_each_day():
    state = {"autoheal": {"day": "1999-01-01", "attempts": 3}}
    rec = autoheal.stall_record(state, 1_800_000_000.0)
    assert rec["attempts"] == 0 and rec["stalled_at"] == 1_800_000_000.0


def test_notify_once_per_key_and_day(tmp_path, monkeypatch):
    monkeypatch.setattr(autoheal.shutil, "which", lambda _: None)
    path = tmp_path / "alerts.json"
    assert autoheal.notify_once("k", "m", now=1_800_000_000.0, path=path)
    assert not autoheal.notify_once("k", "m", now=1_800_000_100.0, path=path)
    assert autoheal.notify_once("k", "m", now=1_800_000_000.0 + 86_400, path=path)


def test_mirror_loop_stall_autoheal_transitions(monkeypatch):
    from scripts.ops import mirror_loop as loop

    saved = []
    monkeypatch.setattr(loop, "save_state", lambda s: saved.append(dict(s)))
    monkeypatch.setattr(loop, "log", lambda _m: None)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([], [42]))
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda _g: True)
    monkeypatch.setattr(autoheal, "probe", lambda _d: ("lobby", []))
    state = {"phase": "STALLED", "wait_reason": "x", "backoff_until": 5}
    assert not loop._autoheal_stall(state, 1_800_000_000.0)
    assert state["phase"] == "STALLED"
    assert loop._autoheal_stall(state, 1_800_000_000.0 + 301)
    assert state["phase"] == "STARTING" and "backoff_until" not in state
    assert state["autoheal"]["attempts"] == 1


def test_daily_overdue_alert_respects_reset_window(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from scripts.ops import daily_schedule

    calls = []
    monkeypatch.setattr(autoheal, "notify_once", lambda *a, **k: calls.append(a) or True)
    monkeypatch.setattr(daily_schedule.DailyPlan, "status", lambda self: "pending")
    seoul = ZoneInfo("Asia/Seoul")
    assert not daily_schedule.alert_if_overdue(datetime(2026, 12, 18, 7, 0, tzinfo=seoul))
    assert daily_schedule.alert_if_overdue(datetime(2026, 12, 18, 9, 0, tzinfo=seoul))
    assert len(calls) == 1


@pytest.mark.parametrize("case", [
    "safe", "paused", "spent", "duplicate", "waiting", "busy", "takeover", "wrong_floor",
    "no_game", "foreign", "multiple", "changed_game", "changed_display", "unknown_display",
    "wait_reason", "skipped", "fusion", "newer", "wrong_run", "different_report", "stale_source",
    "replaced_case", "no_case", "retired", "exhausted", "cooldown", "farm", "missing_summary",
    "late_farm", "late_unit", "menu", "danger", "late_pause", "late_runner", "late_summary", "unknown_panel",
    "mist", "mist_changed", "mist_expired", "mist_race", "mist_unrelated", "rebate", "rebate_unrelated", "rebate_changed",
])
def test_stalled_shop_can_only_return_to_its_original_save(tmp_path, monkeypatch, case):
    from scripts.ops import inspect_screen
    from scripts.ops import mirror_loop as loop
    from scripts.ops import mirror_recovery as recovery
    from scripts.ops.mirror_state import write_json

    now = 1_800_000_000.
    run = tmp_path / "run_20261220_072556"
    receipt = case.startswith(("mist", "rebate"))
    floor, team = (5, 3) if case.startswith("rebate") else (4, 3) if receipt else (3, 2)
    outcome = recovery.FUSION_STOP if case == "fusion" or receipt else recovery.SKILL_REFUSAL
    issue = f"{outcome}:F{floor}"
    summary = dict(outcome=outcome, mode="endless_15f", team=team, starlight_preset="full_3",
                   max_floor=floor, battle_events=[], error_detail="quote")
    prior = 2 if case == "exhausted" else 0
    record = dict(issue=issue, run=run.name, outcome=outcome, prior_strikes=prior, detail="quote",
                  expected="STALLED", battles=[], max_floor=floor, resume_checked=False, commit="a"*40)
    state = dict(phase="STALLED", previous_issue=issue, run_dir=str(run), infra_strikes=prior+1,
                 commit_at_launch="a"*40, wait_reason="no verified balance")
    if case == "wait_reason":
        state["wait_reason"] = "1100 星芒"
    if case == "stale_source":
        state["recover_from"] = str(tmp_path / "run_previous")
    if case == "wrong_run":
        record["run"] = "run_different"
    if case == "newer":
        (tmp_path / "run_20261220_080438").mkdir()
    if case == "different_report":
        summary["error_detail"] = "unverified payment"
    if case != "missing_summary":
        write_json(run / "cycle_summary.json", summary)
    if case != "no_case":
        write_json(run / "review-case.json", record)
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "loop_state.json")
    rec = autoheal.stall_record(state, now)
    if case == "cooldown":
        rec.update(attempts=3)
    loop.save_state(state)
    runners = [42] if case == "busy" else []
    games = [] if case == "no_game" else [70, 80] if case == "multiple" else [70]
    launches, probes, checks = [], [], []
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: (runners.copy(), games.copy()))
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda p: case != "foreign")
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: case != "retired" and not (probes and case == "late_unit"))
    monkeypatch.setattr(loop, "_farm_unit_active", lambda: case == "farm" or (probes and case == "late_farm"))
    monkeypatch.setattr(loop, "log", lambda s: None)
    monkeypatch.setattr(autoheal, "notify_once", lambda *a: True)
    monkeypatch.setattr(inspect_screen, "_managed_probe_display",
                        lambda: None if case == "unknown_display" else ":4" if checks and case == "changed_display" else ":3")
    def probe(display):
        probes.append(display)
        if case == "late_pause":
            loop.save_state(dict(state, phase="PAUSED"))
        if case == "late_runner":
            runners.append(78)
        if case == "late_summary":
            write_json(run / "cycle_summary.json", dict(summary, modules_after=86))
        return ("mirror_map" if case == "menu" else "lobby", ["modal"] if case == "danger" else [])

    monkeypatch.setattr(autoheal, "probe", probe)

    def check(source, mode, team, preset):
        assert (source, mode, team, preset) == (run, "endless_15f", 3 if receipt else 2, "full_3")
        checks.append(source)
        if receipt:
            return dict(source=source.name, floor=floor, attempt=1, last_scene="shop", skip_skill_floor=floor,
                        fusion_stop=True, mist_receipt=case.startswith("mist") and case != "mist_unrelated",
                        rebate_bonus=case.startswith("rebate") and case != "rebate_unrelated", paid_shop_balance=19,
                        pause_at=now-1600 if case == "mist_expired" else now)
        if case == "spent":
            raise recovery.RecoveryDenied("balance decreased")
        if case == "paused":
            loop.save_state(dict(state, phase="PAUSED"))
        if case == "takeover":
            runners.append(7)
        if case == "changed_game":
            games[:] = [71]
        if case == "replaced_case":
            write_json(run / "review-case.json", dict(record, detail="replaced"))
        return dict(source=source.name, floor=4 if case == "wrong_floor" else 3, last_scene="shop",
                    attempt=2 if case == "duplicate" else 1, skip_skill_floor=None if case == "skipped" else 3,
                    skill_balance=1287, modules_before=91, entry_starlight=1311, paused_quote=case == "unknown_panel")

    if receipt:
        def ready(source, info, display):
            probes.append(display)
            if case == "mist_race":
                runners.append(80)
            return case not in ("mist_changed", "rebate_changed")

        monkeypatch.setattr(recovery, "pending_receipt_ready", ready)
    monkeypatch.setattr(recovery, "checkpoint", check)
    monkeypatch.setattr(loop, "ensure_game_and_start", lambda s: launches.append(s.get("recover_from")) or True)
    monkeypatch.setattr(loop.time, "time", lambda: now + (60 if case == "waiting" else 301))
    assert loop.tick() == 0
    after = loop.load_state()
    ready_case = case in ("safe", "mist", "rebate")
    assert launches == ([str(run)] if ready_case else [])
    assert after["phase"] == ("RUNNING" if ready_case else "PAUSED" if case in {"paused", "late_pause"} else "STALLED")
    assert after["autoheal"]["attempts"] == (1 if ready_case else 3 if case == "cooldown" else 0)
    if case in ("waiting", "cooldown", "busy", "multiple", "no_game", "foreign", "unknown_display"):
        assert not probes and not checks
    if ready_case:
        assert probes == [":3"] and checks == [run] and after["wait_reason"] is None
