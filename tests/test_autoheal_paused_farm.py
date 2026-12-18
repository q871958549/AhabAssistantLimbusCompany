"""A paused starlight farm chain is restarted by the coordinator with backoff."""

import time

import pytest

from scripts.ops import autoheal
from scripts.ops import farm_chain as farm
from scripts.ops import mirror_loop as loop

WAIT_STARLIGHT = "星芒不足转困五: 未确认拥有至少 1100 星芒，停止满加成"
BASE = dict(now=1e9, in_scope=True, danger=[])


def test_paused_farm_waits_while_unit_or_runner_alive():
    rec = {"day": "d", "attempts": 0, "paused_at": 0.0}
    assert autoheal.paused_farm_action(rec, farm_active=True, runners=[], games=[],
                                       scene=None, wait_reason=WAIT_STARLIGHT, **BASE) == "wait"
    assert autoheal.paused_farm_action(rec, farm_active=False, runners=[7], games=[],
                                       scene=None, wait_reason=WAIT_STARLIGHT, **BASE) == "wait"


def test_paused_farm_waits_during_backoff_then_farms():
    rec = {"day": "d", "attempts": 0, "paused_at": 1000.0}
    kwargs = dict(farm_active=False, runners=[], games=[], scene=None, in_scope=True,
                  danger=[], wait_reason=WAIT_STARLIGHT)
    assert autoheal.paused_farm_action(rec, now=1299.0, **kwargs) == "wait"
    assert autoheal.paused_farm_action(rec, now=1300.0, **kwargs) == "farm"
    rec = {"day": "d", "attempts": 1, "last": 2000.0, "paused_at": 1.0}
    lobby = {**kwargs, "games": [1], "scene": "lobby"}
    assert autoheal.paused_farm_action(rec, now=2899.0, **lobby) == "wait"
    assert autoheal.paused_farm_action(rec, now=2900.0, **lobby) == "farm"


@pytest.mark.parametrize("scene", ["challenge_constraints", "title_screen", "no_display"])
def test_paused_farm_relaunches_only_from_lobby_or_entry_pages(scene):
    rec = {"day": "d", "attempts": 0, "paused_at": 1.0}
    kwargs = dict(farm_active=False, runners=[], games=[1], in_scope=True, danger=[],
                  wait_reason=WAIT_STARLIGHT, now=1e9)
    assert autoheal.paused_farm_action(rec, scene=scene, **kwargs) == "farm"
    for bad in ("battle", "unknown", None):
        assert autoheal.paused_farm_action(rec, scene=bad, **kwargs) == "escalate"
    assert autoheal.paused_farm_action(rec, scene="lobby", **{**kwargs, "danger": ["modal"]}) == "escalate"


def test_paused_farm_escalates_after_daily_limit():
    rec = {"day": "d", "attempts": autoheal.STALL_DAILY_LIMIT, "paused_at": 0.0}
    assert autoheal.paused_farm_action(rec, farm_active=False, runners=[], games=[], scene="lobby",
                                       wait_reason=WAIT_STARLIGHT, **BASE) == "escalate"


@pytest.mark.parametrize("reason", ["", "分析官会话暂不可用", None])
def test_paused_farm_ignores_reasons_without_starlight(reason):
    rec = {"day": "d", "attempts": 0, "paused_at": 0.0}
    assert autoheal.paused_farm_action(rec, farm_active=False, runners=[], games=[],
                                       scene="lobby", wait_reason=reason, **BASE) == "none"


def test_farm_record_resets_each_day():
    state = {"autoheal_farm": {"day": "1999-01-01", "attempts": 3}}
    rec = autoheal.farm_record(state, 1_800_000_000.0)
    assert rec["attempts"] == 0 and rec["paused_at"] == 1_800_000_000.0
    assert state["autoheal_farm"] is rec


def _setup(monkeypatch, tmp_path, *, unit_active=False, wait_reason=WAIT_STARLIGHT):
    """Patch every side effect of the paused-farm branch; return the launch list."""
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(loop, "LOG_PATH", tmp_path / "loop.log")
    monkeypatch.setattr(loop, "log", lambda _m: None)
    loop.save_state(dict(phase="PAUSED", paused_phase="WAIT_RESOURCES", wait_reason=wait_reason))
    monkeypatch.setattr(loop, "_farm_unit_active", lambda: unit_active)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([], [123]))
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda _g: True)
    monkeypatch.setattr(autoheal, "probe", lambda _d: ("lobby", []))
    launched = []

    def fake_start(state, summary):
        launched.append(summary)
        loop.save_state(state)  # the real start_for_starlight persists the paused state
        return True

    monkeypatch.setattr(farm, "start_for_starlight", fake_start)
    notified = []
    monkeypatch.setattr(autoheal, "notify_once", lambda key, msg, **kw: notified.append(key) or True)
    return launched, notified


def test_tick_keeps_waiting_while_farm_unit_active(monkeypatch, tmp_path):
    launched, _ = _setup(monkeypatch, tmp_path, unit_active=True)
    assert loop.tick() == 0
    assert launched == []
    assert "autoheal_farm" not in loop.load_state()


def test_tick_waits_during_backoff_then_restarts_farm(monkeypatch, tmp_path):
    launched, _ = _setup(monkeypatch, tmp_path)
    assert loop.tick() == 0
    assert launched == []  # first tick only records the pause, inside the 300s backoff
    state = loop.load_state()
    assert state["autoheal_farm"]["attempts"] == 0
    state["autoheal_farm"]["paused_at"] -= 301
    loop.save_state(state)
    assert loop.tick() == 0
    assert len(launched) == 1
    assert loop.load_state()["phase"] == "PAUSED"


def test_tick_escalates_after_daily_limit(monkeypatch, tmp_path):
    launched, notified = _setup(monkeypatch, tmp_path)
    day = time.strftime("%Y-%m-%d", time.localtime())
    for attempt in range(autoheal.STALL_DAILY_LIMIT):
        loop.save_state(dict(phase="PAUSED", paused_phase="WAIT_RESOURCES", wait_reason=WAIT_STARLIGHT,
                             autoheal_farm={"day": day, "attempts": attempt, "last": 1.0, "paused_at": 1.0}))
        assert loop.tick() == 0
    assert len(launched) == autoheal.STALL_DAILY_LIMIT
    assert notified == []  # every attempt below the limit still launches
    assert loop.tick() == 0
    assert len(launched) == autoheal.STALL_DAILY_LIMIT  # no launch after the daily limit
    assert notified == ["paused_farm"]


@pytest.mark.parametrize("state", [
    dict(phase="PAUSED"),
    dict(phase="PAUSED", paused_phase="ANALYZING", wait_reason=WAIT_STARLIGHT),
    dict(phase="PAUSED", paused_phase="WAIT_RESOURCES", wait_reason="分析官会话暂不可用"),
])
def test_manual_pause_is_never_touched(monkeypatch, tmp_path, state):
    launched, notified = _setup(monkeypatch, tmp_path)
    loop.save_state(state)
    monkeypatch.setattr(loop, "_farm_unit_active", lambda: pytest.fail("manual pause must not query"))
    assert loop.tick() == 0
    assert launched == [] and notified == []
    assert "autoheal_farm" not in loop.load_state()