"""The run clock can expire mid-wave. A module conversion is not a new paid opening."""
import os

import pytest

from scripts.ops import mirror_endurance as endurance
from scripts.ops import mirror_report as report
from scripts.ops.mirror_state import write_json


def interrupted():
    return dict(floor=15, interrupted_by="cycle_timeout", exit_scene=None, last_wave_turn=[2, 3, 15],
                last_advance_age_sec=6.13, battle_restarts=0, last_restart_from=None,
                deadline_kind=None, deadline_reached=False, hard_limit_remaining_sec=1221.22,
                verified_advances=6, attempt_advances=6, stalled=False)


@pytest.mark.parametrize("change", [{}, {"floor": 14}, {"exit_scene": "map"}, {"interrupted_by": None},
                                    {"deadline_reached": True}, {"last_wave_turn": None},
                                    {"hard_limit_remaining_sec": -1}, {"attempt_advances": 1},
                                    {"last_advance_age_sec": 185}, {"stalled": True}])
def test_last_boss_clock_has_no_new_allowance(change):
    event = dict(interrupted(), **change)
    assert endurance.final_cutoff_budget([event]) == (None if change else 1221.22)


@pytest.mark.parametrize("scene,keep", [("battle", True), ("mirror_map", False), ("shop", False)])
def test_budget_carries_only_to_same_battle(scene, keep):
    resume = dict(resumed_scene=scene, floor=15, last_scene="extreme_battle",
                  last_wave_turn=[2, 3, 15], mode="endless_15f", preset="full_3", team=3, cycle_playback=True)
    saved = dict(outcome="timeout", max_floor=15, modules_after=None, mode="endless_15f", team=3,
                 starlight_preset="full_3", battle_events=[interrupted()])
    assert endurance.carried_budget(resume, saved) == (1221.22 if keep else None)
    assert endurance.carried_budget(resume, dict(saved, team=2)) is None
    assert endurance.carried_budget(resume, dict(saved, modules_after=65)) is None
    assert endurance.carried_budget(resume, dict(saved, outcome="completed")) is None
    assert endurance.carried_budget(None, None) is None


@pytest.mark.parametrize("fault", [
    "ok", "negative", "unpaid", "typo", "missing", "price", "newer", "bad_start", "moved", "receipt",
    "no_conversion", "stale", "symlink", "broken", "delta", "menu", "wrong_floor", "different", "expired",
])
def test_autoconversion_is_accounting_only(tmp_path, monkeypatch, fault):
    left, right = [tmp_path/"mirror_loop"/("run_20261222_"+stamp) for stamp in ("135050", "172407")]
    common = dict(entry_starlight=1159, mode="endless_15f", team=3, formation_number=3,
                  starlight_preset="full_3", gift_systems=["charge", "tremor"], modules_before=65)
    saved = dict(common, outcome="timeout", max_floor=15, interrupted_at=200., modules_after=65,
                 stamina_after="50/135", battle_events=[interrupted()])
    receipt = dict(source=left.name, mode="endless_15f", team=3, preset="full_3", entry_starlight=1159,
                   started_at=100., last_progress_at=194., floor=15, modules_before=65, resumed_scene="mirror_map",
                   interrupted_at=200., confirmed_at=418., cycle_playback=True, infinity_menu=True,
                   menu_verified_at=414., confirmed_pack="绽放的绿林", last_scene="extreme_battle", last_wave_turn=[2, 3, 15])
    balance = 64 if fault=="negative" else 67
    after = 31 if fault=="price" else 11
    summary = dict(common, modules_before=balance, recovery=receipt, advisor_source=left.name,
                   start_floor=15, opening_cost=930 if fault=="unpaid" else 0)
    if fault == "receipt":
        receipt["landing_modules"] = 66
    if fault == "different":
        summary["entry_starlight"] = 1199
    if fault == "wrong_floor":
        receipt["floor"] = 14
    if fault == "expired":
        receipt["menu_verified_at"] = 710.
        receipt["confirmed_at"] = 712.
    if fault == "no_conversion":
        saved["modules_consumed"] = 2
    write_json(left/"cycle_summary.json", saved)
    write_json(left/"last_progress.json", dict(started_at=100., last_progress_at=194., floor=15))
    write_json(right/"recovery.json", receipt)
    write_json(right/"last_progress.json", dict(modules_before=66 if fault=="bad_start" else balance, started_at=420.))
    text = ("开始执行 体力换饼\n结束执行 体力换饼\n"
            f"[PRE_CHECK] modules={balance} stamina={after}/135 min_modules=10\n")
    right.with_suffix(".log").write_text(text if fault!="typo" else text.replace("换饼","换体"))
    for path, stamp in ((left/"lobby_after.png", 210.), (right/"lobby_before.png", 410.),
                        (right/"recover_lobby.png", 411.), (right/"recover_menu.png", 413.),
                        (right/"recover_after.png", 416.), (right/"recover_dialog.png", 415.)):
        if fault=="missing" and path.name=="recover_lobby.png":
            continue
        if fault=="menu" and path.name=="recover_menu.png":
            continue
        if fault=="symlink" and path.name=="lobby_before.png":
            path.symlink_to(left/"lobby_after.png")
            continue
        path.touch()
        if path.name == "recover_lobby.png":
            stamp = {"newer": 430., "stale": 89., "moved": 409.}.get(fault, stamp)
        os.utime(path, (stamp, stamp))

    def read(path):
        if fault=="broken":
            raise OSError("bad archive")
        if path.parent == left:
            return 65
        return 66 if path.name=="recover_lobby.png" and fault=="delta" else balance

    monkeypatch.setattr(report, "_archived_modules", read)
    assert endurance.previous_segment(right, summary) is None
    earlier, _ = report._review_history(right, summary)
    assert [p for p, _ in earlier] == ([left] if fault=="ok" else [])


@pytest.mark.parametrize("fault", ["ok", "in_place", "different", "retry", "other_start", "unverified", "stale"])
def test_first_wave_after_map_restart_has_separate_turns(fault):
    before = dict(interrupted(), clash_observations=[dict(marker=[1,3,1], attempt=0, slots=7, hopeless=1)])
    marker = {"other_start": [1,3,2], "different": [1,2,1], "unverified": None}.get(fault, [1,3,1])
    first = dict(marker=marker, attempt=1 if fault=="retry" else 0, slots=7, hopeless=2)
    after = dict(floor=15, battle_restarts=int(fault=="retry"), clash_observations=[first, first])
    receipt = dict(cycle_playback=True, infinity_menu=True, floor=15, last_wave_turn=[2,3,15],
                   resumed_scene="battle" if fault=="in_place" else "mirror_map", source="prior")
    segments = [dict(battle_events=[before]), dict(battle_events=[after], recovery=receipt,
                start_floor=15, advisor_source="other" if fault=="stale" else "prior", opening_cost=0)]
    fights = endurance.final_fights(segments)
    assert ("map_replay" in fights[1]) == (fault == "ok")
    assert "map_replay" not in after
    assert sum(e["battle_restarts"] for e in fights) == int(fault=="retry")
    stats = endurance.wave_review(fights)["1/3"]
    if fault=="ok":
        assert (stats["boards"], stats["slots"], stats["hopeless"]) == (2, 14, 3)
    if fault in {"in_place", "stale", "unverified"}:
        assert stats["boards"] == 1


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "busy",
        "old_lobby",
        "other_team",
        "daily",
        "new_game",
        "no_game",
        "changed_game",
        "wrong_wave",
        "modal",
        "wrong_floor",
        "no_owner",
        "empty_display",
        "another",
        "cooldown",
        "old",
        "bad_clock",
        "low_modules",
        "map",
        "weak_progress",
        "not_final",
        "farm",
        "unverified",
        "prior",
        "mismatched",
        "newer",
        "late_owner",
        "lost_review",
        "wrong_review",
        "paused",
        "no_pack",
        "missing_opening",
        "not_alive",
        "legacy",
        "lost_report",
        "wrong_report",
        "rollover",
        "late_receipt",
        "late_review",
        "expired",
    ],
)
def test_final_cutoff_reuses_only_reviewed_live_battle_without_an_extra_tick(tmp_path, monkeypatch, case):
    import json
    import time

    from scripts.ops import daily_schedule, inspect_screen
    from scripts.ops import mirror_loop as loop
    from scripts.ops import mirror_recovery as rec
    from scripts.ops.mirror_decisions import DecisionLedger

    now = time.time()
    run = tmp_path / "run_20261222_135050"
    run.mkdir()
    events = [dict(interrupted(), elapsed_sec=578.78, fallback_recovered=False)]
    if case == "bad_clock":
        events[0]["hard_limit_remaining_sec"] = 0
    if case == "weak_progress":
        events[0]["attempt_advances"] = events[0]["verified_advances"] = 1
    floor = 14 if case == "not_final" else 15
    team = 2 if case == "other_team" else 3
    amount = 9 if case == "low_modules" else 65
    stop = now - (300 if case == "old" else 61)
    summary = dict(
        outcome="timeout",
        mode="endless_15f",
        team=team,
        formation_number=team,
        max_floor=floor,
        gift_systems=["charge", "tremor"] if team == 3 else ["bleed", "charge"],
        starlight_preset="full_3",
        entry_starlight=None if case == "missing_opening" else 1159,
        interrupted_at=stop,
        modules_before=amount,
        modules_after=amount if case == "old_lobby" else None,
        battle_events=events,
        elapsed_sec=12600,
    )
    if case == "prior":
        summary["recovery"] = dict(floor=floor, attempt=1)
    beat = dict(
        scene="extreme_battle",
        started_at=stop - 12600,
        last_progress_at=stop - 6.13,
        modules_before=amount,
        floor=floor,
        battle=dict(last_wave_turn=[2, 3, 15] if case != "mismatched" else [2, 3, 17]),
    )
    write_json(run / "cycle_summary.json", summary)
    write_json(run / "last_progress.json", beat)
    book = DecisionLedger(run)
    book.record(floor, "pack", candidate="绽放的绿林", refresh=False, left=0)
    if case != "no_pack":
        book.record(floor, "pack_exit", title="绽放的绿林", left_screen=True)
    state = dict(phase="RUNNING", run_dir=str(run))
    if case == "cooldown":
        state["backoff_until"] = now + 200
    launches = []
    calls = []
    games = [] if case == "no_game" else [71]
    live = dict(
        image_size=[2560, 1440],
        source="live_display",
        display_alive=case != "not_alive",
        display=":2",
        scene="mirror_map" if case == "map" else "battle",
        floor_hint=14 if case == "wrong_floor" else None,
        wave_hint="WAVE 3/3" if case == "wrong_wave" else "WAVE 2/3",
        ocr_items=[],
        processes=dict(ops_runners=[], limbus=[dict(pid=71)]),
        danger_flags=["modal"] if case == "modal" else [],
    )

    def inspect(**kwargs):
        assert kwargs["no_save"] is True
        calls.append(kwargs)
        if case == "expired":
            monkeypatch.setattr(time, "time", lambda: now + 122)
        if case == "late_review":
            (run / "review-case.json").unlink()
        if case == "late_receipt":
            (run / "cycle_review.json").unlink()
        if case == "paused":
            state["phase"] = "PAUSED"
        if case == "newer":
            write_json(run / "cycle_summary.json", dict(summary, modules_after=60))
        return live, int(case == "unverified")

    def scan():
        if calls and case == "late_owner":
            return [181], games
        return [], [81] if calls and case == "changed_game" else games

    def save(data):
        state.update(data)
        if data["phase"] == "STARTING":
            path = run / "review-case.json"
            if case == "legacy":
                write_json(path, dict(json.loads(path.read_text()), decision_version=1))
            if case == "lost_report":
                (run / "cycle_review.json").unlink()
            if case == "wrong_report":
                write_json(run / "cycle_review.json", dict(run="other", outcome="timeout"))
            if case == "lost_review":
                path.unlink()
            if case == "wrong_review":
                write_json(path, dict(json.loads(path.read_text()), resume_checked=False))

    def launch(data):
        assert (run / "review-case.json").is_file() and (run / "cycle_review.json").is_file()
        assert data["recover_from"] == str(run) and data["phase"] == "STARTING"
        launches.append(data["recover_from"])
        return case != "busy"

    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "load_state", lambda: state.copy())
    monkeypatch.setattr(loop, "save_state", save)
    monkeypatch.setattr(loop, "log", lambda *a: None)
    monkeypatch.setattr(loop, "notify_executor", lambda *_: None)
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda games: case != "no_owner")
    monkeypatch.setattr(loop, "_farm_unit_active", lambda: case == "farm")
    monkeypatch.setattr(loop, "_launch_runner", launch)
    monkeypatch.setattr(loop.wd, "scan_procs", scan)
    monkeypatch.setattr(rec, "current_game_start", lambda **kw: now if case == "new_game" else stop - 15000)
    monkeypatch.setattr(inspect_screen, "inspect_screen", inspect)
    monkeypatch.setattr(
        inspect_screen, "_managed_probe_display", lambda: None if case == "empty_display" else ":2"
    )
    monkeypatch.setattr(daily_schedule, "enabled", lambda: True)

    def daily_state(_):
        return "pending" if case == "daily" or (case == "rollover" and calls) else "complete"

    monkeypatch.setattr(daily_schedule.DailyPlan, "status", daily_state)
    if case == "another":
        live["processes"]["ops_runners"] = [dict(pid=81)]
    assert loop.tick() == 0
    assert len(launches) == int(case in ("ok", "busy"))
    assert len(calls) <= 1
    if case == "busy":
        assert state["phase"] == "STARTING" and state["recover_from"] == str(run)
    if case == "paused":
        assert state["phase"] == "PAUSED"
