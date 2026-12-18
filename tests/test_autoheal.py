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
