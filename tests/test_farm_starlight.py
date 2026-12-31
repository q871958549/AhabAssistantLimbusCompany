"""Starlight-denied 15F runs divert to the five-floor farm instead of stalling."""

import shlex
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ops import autoheal, managed_display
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


@pytest.mark.parametrize("case", [
    "saved", "stopped", "newer", "busy", "changed", "paid", "older", "different_day",
    "not_owner", "unverified", "denied", "daily", "no_display", "manual", "incomplete", "partial", "running",
])
def test_paused_game_loss_never_starts_a_new_rotation(tmp_path, monkeypatch, case):
    from scripts.ops import mirror_input_guard, mirror_repair

    calls = _setup(monkeypatch, tmp_path)
    now = time.time()
    state = dict(phase="PAUSED", paused_phase="WAIT_RESOURCES", run_started_at=now - 120,
                 run_dir=str(tmp_path / "run_20261231_020504"), wait_reason="星芒不足转困五: " + DENIED["error_detail"])
    if case == "manual":
        state["wait_reason"] = "手动暂停"
    if case == "stopped":
        state["user_stop"] = True
    source = tmp_path / "farm_20261231_085042"
    data = dict(mode="farm_hard", outcome="game_lost", team=1, starlight_preset="value",
                modules_before=38, max_floor=2, entry_starlight=1150)
    if case == "paid":
        data["modules_after"] = 33
    if case in ("partial", "running"):
        data["outcome"] = "" if case == "partial" else "running"
    write_json(source / "cycle_summary.json", data)
    write_json(source / "cycle_review.json", dict(data, run="wrong" if case == "unverified" else source.name))
    if case == "newer":
        (tmp_path / "farm_20261231_091510").mkdir()
    write_json(Path(state["run_dir"]) / "cycle_summary.json", {} if case == "changed" else DENIED)
    monkeypatch.setattr(mirror_repair, "OPS", tmp_path)
    monkeypatch.setattr(mirror_input_guard, "idle", lambda d: case != "busy")
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda g: case != "not_owner")
    monkeypatch.setattr(managed_display, "active", lambda: None if case == "no_display" else ":2")
    monkeypatch.setattr(farm.daily_schedule, "DailyPlan",
                        lambda: SimpleNamespace(status=lambda: "pending" if case == "daily" else "complete"))
    monkeypatch.setattr(farm, "game_day", lambda dt=None: "old" if dt and case == "different_day" else "today")
    monkeypatch.setattr(farm.recovery, "current_game_start", lambda: now - 3)

    def check(path, mode, team, preset):
        assert (path, mode, team, preset) == (source, "farm_hard", 1, "value")
        if case == "denied":
            raise farm.recovery.RecoveryDenied("recovery limit")
        return dict(source=source.name, last_scene="battle", started_at=now - (130 if case == "older" else 60),
                    last_progress_at=now - 30, floor=2, entry_starlight=1150, team=1,
                    modules_before=38, last_wave_turn=None if case == "incomplete" else [1, 1, 2])

    monkeypatch.setattr(farm.recovery, "checkpoint", check)
    assert farm.start_for_starlight(state, DENIED) == (case == "saved")
    if case == "saved":
        assert len(calls) == 1
        assert calls[0][-4:] == ["-m", "scripts.ops.farm_chain", "--after", str(source)]
        assert not any("run_mirror_cycle" in arg for arg in calls[0])
        assert loop.load_state()["phase"] == "PAUSED"
    else:
        assert not calls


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
    assert words[words.index("--min-modules") + 1] == "20"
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


def _scene_payload(scene, rc=0):
    payload = _lobby()
    payload["scene"] = scene
    return payload, rc


def _patch_relaunch(monkeypatch, results):
    relaunches = []

    def relaunch():
        relaunches.append(1)
        return results[len(relaunches) - 1]

    monkeypatch.setattr(loop.wd, "relaunch_game", relaunch)
    return relaunches


def test_entry_page_relaunch_once_before_launch(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path)
    screens = iter([_scene_payload("challenge_constraints"), (_lobby(), 0)])
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: next(screens))
    kills = []
    monkeypatch.setattr(autoheal, "close_game", lambda _, *, expected: kills.append(expected) or True)
    relaunches = _patch_relaunch(monkeypatch, [True])
    state = dict(phase="RUNNING", run_dir=str(tmp_path / "run_x"))
    assert farm.start_for_starlight(state, DENIED)
    assert kills == [123] and len(relaunches) == 1
    assert calls and "--mode" in calls[0][-1]
    saved = loop.load_state()
    assert saved["phase"] == "PAUSED" and saved["paused_phase"] == "WAIT_RESOURCES"


def test_missing_game_relaunches_without_kill(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path)
    procs = iter([([], []), ([], [123])])
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: next(procs))
    screens = iter([_scene_payload("no_display", rc=2), (_lobby(), 0)])
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: next(screens))
    kills = []
    monkeypatch.setattr(autoheal, "close_game", lambda _, *, expected: kills.append(expected) or True)
    relaunches = _patch_relaunch(monkeypatch, [True])
    assert farm.start_for_starlight(dict(phase="RUNNING"), DENIED)
    assert kills == [] and len(relaunches) == 1 and calls


def test_unknown_scene_never_relaunches_or_starts(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: _scene_payload("battle"))
    relaunches = _patch_relaunch(monkeypatch, [True])
    monkeypatch.setattr(loop, "kill_game_chain", lambda: pytest.fail("must not kill"))
    assert not farm.start_for_starlight(dict(phase="RUNNING"), DENIED)
    assert relaunches == [] and calls == []


def test_failed_relaunch_keeps_state_unchanged(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: _scene_payload("challenge_constraints"))
    _patch_relaunch(monkeypatch, [False])
    monkeypatch.setattr(autoheal, "close_game", lambda _, *, expected: True)
    state = dict(phase="RUNNING", run_dir=str(tmp_path / "run_x"))
    loop.save_state(state)
    assert not farm.start_for_starlight(state, DENIED)
    assert loop.load_state() == state and calls == []


def test_hollow_circuit_breaker_falls_back_after_two_early_failures(monkeypatch, tmp_path):
    ops = tmp_path / "ops"
    ops.mkdir()
    marker = tmp_path / ".config" / "aalc" / "hollow-farm.enabled"
    marker.parent.mkdir(parents=True)
    marker.write_text("1", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    today = time.strftime("%Y%m%d")
    assert farm._effective_farm_profile_args(1, [], ops_dir=ops) == ["--hollow"]

    write_json(
        ops / f"farm_{today}_100000" / "cycle_summary.json",
        {"team": 1, "farm_profile": "hollow", "formation_number": 9, "outcome": "hopeless_forfeit_failed", "max_floor": 1},
    )
    assert not farm.hollow_circuit_open(ops)
    assert farm._effective_farm_profile_args(1, [], ops_dir=ops) == ["--hollow"]

    write_json(
        ops / f"farm_{today}_110000" / "cycle_summary.json",
        {"team": 1, "farm_profile": "hollow", "formation_number": 9, "outcome": "hollow_unverified", "max_floor": 2},
    )
    assert farm.hollow_circuit_open(ops)
    assert farm._effective_farm_profile_args(1, [], ops_dir=ops) == []
    assert farm.farm_profile_args(1, []) == ["--hollow"]

    # start_for_starlight obeys the circuit breaker automatically when diverting to team 1.
    calls = _setup(monkeypatch, ops, latest_team=2)
    assert farm.start_for_starlight(dict(phase="RUNNING", run_dir=str(ops / "run_x")), DENIED)
    assert "--hollow" not in calls[0][-1]

    # A newer clean completion resets the streak.
    write_json(
        ops / f"farm_{today}_120000" / "cycle_summary.json",
        {"team": 1, "farm_profile": "hollow", "formation_number": 9, "outcome": "completed", "max_floor": 5},
    )
    assert not farm.hollow_circuit_open(ops)
    assert farm._effective_farm_profile_args(1, [], ops_dir=ops) == ["--hollow"]


def test_spawn_postmortem_prefers_systemd_run_outside_pytest_and_falls_back(monkeypatch, tmp_path):
    from scripts.ops import run_mirror_cycle

    out_dir = tmp_path / "farm_20261218_160000"
    out_dir.mkdir()
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(run_mirror_cycle.shutil, "which", lambda cmd: "/usr/bin/systemd-run" if cmd == "systemd-run" else None)

    run_calls = []
    monkeypatch.setattr(
        run_mirror_cycle.subprocess,
        "run",
        lambda cmd, **kw: run_calls.append((cmd, kw)) or SimpleNamespace(returncode=0, stderr=""),
    )
    monkeypatch.setattr(run_mirror_cycle.subprocess, "Popen", lambda *a, **kw: pytest.fail("Popen should not run"))

    run_mirror_cycle._spawn_postmortem(out_dir)
    assert len(run_calls) == 1
    cmd = run_calls[0][0]
    assert cmd[:4] == ["systemd-run", "--user", "--collect", "--quiet"]
    assert "--unit=aalc-postmortem-farm_20261218_160000" in cmd
    assert "postmortem.py" in cmd[-1]

    popen_calls = []
    monkeypatch.setattr(
        run_mirror_cycle.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=1, stderr="unit failed"),
    )
    monkeypatch.setattr(
        run_mirror_cycle.subprocess,
        "Popen",
        lambda cmd, **kw: popen_calls.append((cmd, kw)) or SimpleNamespace(pid=99),
    )
    run_mirror_cycle._spawn_postmortem(out_dir)
    assert len(popen_calls) == 1
    assert popen_calls[0][1]["start_new_session"] is True


def test_starlight_blessing_misclassified_as_shop_triggers_relaunch_and_real_shop_blocks(monkeypatch, tmp_path):
    blessing_screen = {
        "display_alive": True,
        "scene": "shop",
        "danger_flags": [],
        "ocr_items": [
            {"text": "西西弗的星之恩惠"},
            {"text": "双星商店"},
            {"text": "·售卖饰品所得经费增加50%（每个商店1次）"},
            {"text": "3级及以下的合成·售卖专用饰品"},
            {"text": "选择全部恩惠"},
            {"text": "全部强化"},
        ],
    }
    dungeon_shop = {
        "display_alive": True,
        "scene": "shop",
        "danger_flags": [],
        "ocr_items": [
            {"text": "西西弗的星之恩惠"},
            {"text": "选择全部恩惠"},
            {"text": "售卖"},
            {"text": "离开商店"},
        ],
    }
    assert farm._is_starlight_blessing_screen(blessing_screen) is True
    assert farm._is_starlight_blessing_screen(dungeon_shop) is False
    assert farm._is_starlight_blessing_screen({**blessing_screen, "danger_flags": ["modal"]}) is False

    # Case 1: Real dungeon shop refuses to relaunch or divert.
    calls = _setup(monkeypatch, tmp_path, latest_team=1)
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: (dungeon_shop, 0))
    monkeypatch.setattr(loop, "kill_game_chain", lambda: pytest.fail("must not kill dungeon shop"))
    monkeypatch.setattr(loop.wd, "relaunch_game", lambda: pytest.fail("must not relaunch dungeon shop"))
    assert farm.start_for_starlight(dict(phase="RUNNING", run_dir=str(tmp_path / "run_x")), DENIED) is False
    assert calls == []

    # Case 2: Blessing page misclassified as scene='shop' triggers clean relaunch + farm_hard divert.
    calls = _setup(monkeypatch, tmp_path, latest_team=1)
    screens = iter([(blessing_screen, 0), (_lobby(), 0)])
    kills = []
    relaunches = []
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: next(screens))
    monkeypatch.setattr(autoheal, "close_game", lambda _, *, expected: kills.append(expected) or True)
    monkeypatch.setattr(loop.wd, "relaunch_game", lambda: relaunches.append(1) or True)
    assert farm.start_for_starlight(dict(phase="RUNNING", run_dir=str(tmp_path / "run_x")), DENIED) is True
    assert kills == [123] and relaunches == [1] and len(calls) == 1


def test_farm_uses_the_verified_display_for_both_probe_and_launch(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path)
    seen = []
    monkeypatch.setattr(managed_display, "active", lambda: ":3")
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: seen.append(kw["display"]) or (_lobby(), 0))
    assert farm.start_for_starlight(dict(phase="RUNNING"), DENIED)
    assert seen == [":3"] and "--setenv=AALC_ISOLATED_DISPLAY=:3" in calls[0]


def test_farm_never_relaunches_after_losing_the_inspected_player(monkeypatch, tmp_path):
    calls = _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: _scene_payload("challenge_constraints"))
    monkeypatch.setattr(autoheal, "close_game", lambda _, *, expected: False)
    assert not farm.start_for_starlight(dict(phase="RUNNING"), DENIED)
    assert not calls


@pytest.mark.parametrize("case", [
    "verified", "enemy", "different_wave", "old_game", "owner", "danger", "stale", "wrong_floor",
    "missing_anchor", "popup", "moved", "different_turn", "stopped", "missing_game", "low_modules",
])
def test_farm_missing_wave_requires_current_live_hud_pair(monkeypatch, case):
    # F3: the full pass dropped 1/1 and merged TURN 3 with an animation.
    # Only independent live header reads can establish the saved battle again.
    now = time.time()
    info = dict(mode="farm_hard", preset="value", team=2, floor=3, last_scene="battle",
                last_wave_turn=[1, 1, 3], started_at=now-3000, interrupted_at=now-180, modules_before=64)
    screen = dict(source="live_display", display=":2", display_alive=True, scene="battle", wave_hint=None,
                  processes=dict(ops_runners=[], limbus=[{}]), danger_flags=[],
                  ocr_items=[dict(text=k) for k in ("WAVE", "TURN", "32", "胜率", "伤害")])
    if case == "different_wave":
        screen["wave_hint"] = "WAVE 1/2"
    if case == "owner":
        screen["processes"]["ops_runners"].append({"pid": 123})
    if case == "danger":
        screen["danger_flags"].append("unknown")
    if case == "wrong_floor":
        screen["floor_hint"] = 4
    if case == "popup":
        screen["ocr_items"].append(dict(text="是否确认"))
    if case == "missing_anchor":
        info["last_wave_turn"] = None
    if case == "stale":
        info["interrupted_at"] = now-1900
    if case == "low_modules":
        info["modules_before"] = 19
    start = None if case == "missing_game" else now-3500
    monkeypatch.setattr(farm.recovery, "current_game_start", lambda: now-5 if case == "old_game" else start)
    monkeypatch.setattr(farm, "still_authorized", lambda stamp: stamp == 111 and case != "stopped")
    monkeypatch.setattr(farm.managed_display, "active", lambda: ":2")
    def verify(candidate, initial, out_dir, display):
        assert candidate is not info and initial is screen and display == ":2" and out_dir.is_dir()
        candidate["verified_hud"] = ["WAVE 1/1", 4 if case == "different_turn" else 3]
        return case != "enemy"
    monkeypatch.setattr(farm.recovery, "verify_surviving_battle", verify)
    if case == "moved":
        monkeypatch.setattr(farm.managed_display, "active", lambda: ":3")
    try:
        ready = farm._farm_battle_ready(info, screen, 111)
    except farm.recovery.RecoveryDenied:
        ready = False
    assert ready is (case == "verified")
    assert "verified_hud" not in info
