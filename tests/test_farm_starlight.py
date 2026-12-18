"""Starlight-denied 15F runs divert to the five-floor farm instead of stalling."""

import shlex
from types import SimpleNamespace

import pytest

from scripts.ops import farm_chain as farm
from scripts.ops import mirror_loop as loop
from scripts.ops.mirror_state import write_json

DENIED = dict(mode="endless_15f", outcome="recovery_denied",
              error_detail="未确认拥有至少 1100 星芒，停止满加成")


def _lobby():
    return dict(
        source="live_display", display_alive=True, scene="lobby", floor_hint=0,
        danger_flags=[], capture_error=None,
        processes={"ops_runners": [], "limbus": [{"pid": 123}]},
        image_size=(2560, 1440), ocr_items=[dict(text="驾驶席", cx=100, cy=100)],
    )


def _setup(monkeypatch, tmp_path, *, condition="ok", latest_team=2):
    """Patch the coordinator primitives and return the captured systemd-run commands."""
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(farm, "OPS", tmp_path)
    monkeypatch.setattr(loop, "log", lambda _m: None)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([21] if condition == "runner" else [], [123]))
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda _g: True)
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: True)
    monkeypatch.setattr(farm.daily_schedule, "enabled", lambda: condition == "pending")
    monkeypatch.setattr(farm.daily_schedule, "DailyPlan",
                        lambda: SimpleNamespace(status=lambda: "pending"))
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: (_lobby(), 0))
    if latest_team is not None:
        write_json(tmp_path / "farm_20250101_000000" / "cycle_summary.json", {"team": latest_team})
    calls = []
    if condition == "rejected":
        def launch(cmd, **kw):
            calls.append(cmd)
            return SimpleNamespace(returncode=1, stderr="no unit")
    else:
        def launch(cmd, **kw):
            calls.append(cmd)
            return SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(loop, "_run", launch)
    return calls


@pytest.mark.parametrize("latest_team,expected_team", [(2, 1), (1, 2), (None, 1)])
def test_starlight_denial_launches_other_team_farm(monkeypatch, tmp_path, latest_team, expected_team):
    calls = _setup(monkeypatch, tmp_path, latest_team=latest_team)
    state = dict(phase="RUNNING", run_dir=str(tmp_path / "run_x"))
    assert farm.start_for_starlight(state, DENIED)
    cmd = calls[0]
    assert cmd[:4] == ["systemd-run", "--user", "--collect", "--quiet"]
    assert "--unit=aalc-mirror-review-farm" in cmd
    assert "--setenv=AALC_ISOLATED_DISPLAY=:2" in cmd
    assert cmd[-3:-1] == ["/bin/sh", "-c"]
    farm_part, chain_part = cmd[-1].split("; exec ")
    words = shlex.split(farm_part.split(" > ")[0])
    assert str(loop.wd.RUNNER_SCRIPT) in words
    assert words[words.index("--mode") + 1] == "farm_hard"
    assert words[words.index("--team") + 1] == str(expected_team)
    assert words[words.index("--starlight-preset") + 1] == "value"
    assert words[words.index("--min-modules") + 1] == "10"
    assert words[words.index("--max-minutes") + 1] == "120"
    out_dir = words[words.index("--out-dir") + 1]
    assert out_dir.startswith(str(tmp_path)) and "/farm_" in out_dir
    assert shlex.split(chain_part.split(" >> ")[0])[-3:] == ["scripts.ops.farm_chain", "--after", out_dir]
    saved = loop.load_state()
    assert saved["phase"] == "PAUSED" and saved["paused_phase"] == "WAIT_RESOURCES"


@pytest.mark.parametrize("summary", [
    dict(DENIED, mode="farm_hard"),
    dict(DENIED, outcome="completed"),
    dict(DENIED, error_detail="未确认拥有至少 1099 星芒"),
    dict(DENIED, error_detail=None),
])
def test_unmatched_reason_never_launches(monkeypatch, tmp_path, summary):
    calls = _setup(monkeypatch, tmp_path)
    assert not farm.start_for_starlight(dict(phase="RUNNING"), summary)
    assert calls == []


def test_live_runner_blocks_diversion(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path, condition="runner")
    assert not farm.start_for_starlight(dict(phase="RUNNING"), DENIED)
    assert calls == []


def test_pending_daily_blocks_diversion(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path, condition="pending")
    assert not farm.start_for_starlight(dict(phase="RUNNING"), DENIED)
    assert calls == []


def test_systemd_failure_restores_original_state(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, condition="rejected")
    state = dict(phase="RUNNING", run_dir=str(tmp_path / "run_x"))
    loop.save_state(state)
    assert not farm.start_for_starlight(state, DENIED)
    assert loop.load_state() == state


def test_autoheal_starlight_reason_maps_to_farm():
    from scripts.ops import autoheal

    base = dict(now=1e9, runners=[], games=[1], in_scope=True, scene="unknown", danger=[])
    rec = {"attempts": 0, "stalled_at": 1.0}
    assert autoheal.stall_action(rec, **base, wait_reason="未确认拥有至少 1100 星芒，停止满加成") == "farm"
    assert autoheal.stall_action(rec, **base, wait_reason="其他原因") == "escalate"
    assert autoheal.stall_action(rec, **base) == "escalate"