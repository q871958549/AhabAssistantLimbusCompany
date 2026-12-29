"""A late HUD reading can corroborate a cutoff. It cannot itself count as progress."""

import os
from copy import deepcopy

import pytest

from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_state import write_json


def board(tmp_path, monkeypatch):
    from scripts.ops import mirror_decisions

    source = tmp_path / "farm_20261229_232448"
    source.mkdir()
    prior = dict(
        source="farm_20261229_230603",
        floor=2,
        attempt=1,
        team=1,
        mode="farm_hard",
        preset="value",
        resumed_scene="battle",
        entry_starlight=1044,
        modules_before=67,
    )
    route = dict(enter_clicked=True, path=["normal_battle", "normal_battle"])
    row = dict(
        floor=3,
        routes=1,
        last_route=route,
        last_pack=dict(refresh=False, candidate="破坏性"),
        pack_exit=dict(title="破坏性", left_screen=True),
    )
    event = dict(
        floor=3,
        elapsed_sec=98.03,
        progress_updates=2,
        last_wave_turn=[1, 1, 2],
        verified_advances=0,
        battle_restarts=0,
        last_restart_from=None,
        attempt_advances=0,
        last_advance_age_sec=None,
        wave_rosters=[dict(attempt=1, wave=1, first_turn=2, first_visible=7, last_turn=2, last_visible=7)],
        hard_limit_remaining_sec=1701.97,
        deadline_kind="stage_timeout",
        recent_wave_turns=[[1, 1, 2]],
        deadline_reached=True,
        exit_scene=None,
        stalled=True,
    )
    s = dict(
        mode="farm_hard",
        team=1,
        starlight_preset="value",
        modules_before=67,
        entry_starlight=1044,
        start_floor=2,
        max_floor=3,
        opening_cost=0,
        formation_number=3,
        noir_dyehouse=True,
        noir_faust="10212",
        farm_policy="dual-v4",
        gift_systems=["charge", "tremor"],
        recovery=prior,
        advisor_source=prior["source"],
        outcome="stuck_battle_timeout",
        modules_after=None,
        interrupted_at=1500.04,
        battle_events=[dict(floor=2, exit_scene="reward_card"), event],
        floor_decisions=[row],
        owned_gifts=["护腕"],
        trial_ledger={"defense_level": 2},
    )
    h = dict(
        scene="battle",
        floor=3,
        started_at=1255,
        last_progress_at=1438,
        detail="floor 3 turn_submit #2",
        battle=dict(last_wave_turn=None, battle_restarts=0, verified_advances=0),
        modules_before=67,
    )
    img = source / "stuck_oscillation_f3_1500.jpg"
    img.write_bytes(b"stable")
    for k, v in (("cycle_summary", s), ("last_progress", h), ("recovery", prior), ("floor_decisions", {})):
        write_json(source / (k + ".json"), v)
    os.utime(source / "last_progress.json", (1438.1, 1438.1))
    os.utime(img, (1500, 1500))
    os.utime(source / "cycle_summary.json", (1500.05, 1500.05))
    monkeypatch.setattr(mirror_decisions, "compact_decisions", lambda path: [deepcopy(row)])
    monkeypatch.setattr(
        recovery, "_battle_hud", lambda path, *, same_turn_two: ("WAVE 1/1", 2) if same_turn_two else None
    )
    return source, s, h, img


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "early",
        "late",
        "second",
        "symlink",
        "missing",
        "wrong_hud",
        "already_known",
        "wrong_source",
        "wrong_cost",
        "wrong_event",
        "other_floor",
        "prior_same",
        "no_pack",
        "focused",
        "other_team",
        "loss",
        "low",
        "changed",
        "missing_previous",
        "attempt",
        "modal",
        "wrong_stage",
        "wrong_turn",
        "wrong_wave",
        "no_event",
        "wrong_ledger",
        "hollow",
        "already_paid",
        "progress",
        "unknown_roster",
        "stale_progress",
    ],
)
def test_only_an_unchanged_recorded_stage_can_fill_an_absent_hud(tmp_path, monkeypatch, case):
    source, s, h, img = board(tmp_path, monkeypatch)
    last = s["battle_events"][-1]
    row = s["floor_decisions"][-1]
    if case == "early":
        os.utime(img, (1400, 1400))
    if case == "late":
        os.utime(img, (1502, 1502))
    if case == "second":
        (source / "stuck_oscillation_f3_1501.jpg").touch()
    if case == "symlink":
        img.symlink_to(img.rename(source / "other"))
    if case == "missing":
        img.unlink()
    if case == "wrong_hud":
        monkeypatch.setattr(recovery, "_battle_hud", lambda *a, **k: None)
    if case == "already_known":
        h["battle"]["last_wave_turn"] = [1, 1, 1]
    if case == "wrong_source":
        s["advisor_source"] = "other"
    if case == "wrong_cost":
        s["opening_cost"] = 30
    if case == "wrong_event":
        last["floor"] = 2
    if case == "other_floor":
        s["max_floor"] = 4
    if case == "prior_same":
        s["recovery"]["floor"] = 3
    if case == "no_pack":
        row["pack_exit"]["left_screen"] = False
    if case == "focused":
        row["last_route"]["path"] = ["focused_battle"]
    if case == "other_team":
        s["formation_number"] = 1
    if case == "loss":
        last["exit_scene"] = "defeat"
    if case == "low":
        s["modules_before"] = h["modules_before"] = 19
    if case == "changed":
        (source / "cycle_summary.json").write_text("{}")
    if case == "missing_previous":
        (source / "recovery.json").unlink()
    if case == "attempt":
        last["battle_restarts"] = 1
    if case == "modal":
        h["scene"] = "shop"
    if case == "wrong_stage":
        last["deadline_kind"] = "progress_window"
    if case == "wrong_turn":
        last["last_wave_turn"] = [1, 1, 3]
    if case == "wrong_wave":
        last["last_wave_turn"] = [1, 2, 2]
    if case == "no_event":
        s["battle_events"] = []
    if case == "wrong_ledger":
        s["trial_ledger"] = {}
    if case == "hollow":
        s["farm_policy"] = "hollow"
    if case == "already_paid":
        s["modules_after"] = 62
    if case == "progress":
        h["battle"]["verified_advances"] = 1
    if case == "unknown_roster":
        last["wave_rosters"][0]["last_visible"] = None
    if case == "stale_progress":
        h["last_progress_at"] = 1300
    if case != "changed":
        write_json(source / "cycle_summary.json", s)
        os.utime(source / "cycle_summary.json", (1500.05, 1500.05))
        write_json(source / "last_progress.json", h)
        os.utime(source / "last_progress.json", (1438.1, 1438.1))
    try:
        info = recovery.checkpoint(source, "farm_hard", 1, "value")
    except recovery.RecoveryDenied:
        assert case != "ok"
        return
    assert ("farm_stage" in info) == (case == "ok")
    if case == "ok":
        assert info["last_wave_turn"] == [1, 1, 2] and info["attempt"] == 1
        assert h["battle"]["last_wave_turn"] is None and "verified_hud" not in info
    else:
        assert info["last_wave_turn"] == h["battle"]["last_wave_turn"]


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "alternating",
        "one",
        "no_wave",
        "late",
        "source",
        "changed",
        "different_board",
        "age",
        "game",
        "different_instance",
        "bad_turn",
        "wrong_wave",
        "wrong_display",
        "wrong_floor",
        "wrong_scene",
        "danger",
        "busy",
        "existing",
        "post",
        "stale",
        "confirmed",
        "forged",
        "after_start",
        "foreign",
    ],
)
def test_live_recheck_needs_two_independent_wave_reads_and_the_same_board(tmp_path, monkeypatch, case):
    from scripts.ops import mirror_farm_stage as stage
    from scripts.ops import mirror_repair

    source, s, h, shot = board(tmp_path, monkeypatch)
    monkeypatch.setattr(mirror_repair, "OPS", tmp_path)
    info = recovery.checkpoint(source, "farm_hard", 1, "value")
    out = tmp_path / "farm_20261229_233307"
    out.mkdir()
    initial = dict(
        source="live_display",
        scene="battle",
        display=":2",
        display_alive=True,
        wave_hint="WAVE 1/1",
        floor_hint=None,
        image_size=[2560, 1440],
        processes=dict(ops_runners=[], limbus=[3]),
        ocr_items=[dict(text="TURN", cx=54, cy=149), dict(text="2", cx=144, cy=144)],
    )
    if case == "existing":
        (out / "recover_battle_1.png").touch()
    if case == "post":
        (tmp_path / "farm_20261229_233308").mkdir()
    if case == "age":
        info["interrupted_at"] = 35
    if case == "forged":
        info["entry_starlight"] = 932
    if case == "after_start":
        info["attempt"] = 2
    if case == "source":
        info["source"] = "../" + source.name
    if case == "foreign":
        initial["display"] = ":3"
    if case == "confirmed":
        initial["wave_hint"] = "WAVE 1/2"
    captures = []
    monkeypatch.setattr(stage.managed_display, "active", lambda: ":2")
    monkeypatch.setattr(stage.time, "time", lambda: 1900 if case != "stale" else 3400)
    monkeypatch.setattr(stage, "same_board", lambda a, b: case != "different_board")
    monkeypatch.setattr(
        recovery,
        "current_game_start",
        lambda: 1400 if case == "game" else 1002 if case == "different_instance" and captures else 1000,
    )

    def hud(path, *, same_turn_two):
        assert same_turn_two
        if path == shot:
            return "WAVE 1/1", 2
        if case == "no_wave" or (case == "one" and len(captures) > 1):
            return None
        if case == "late" and len(captures) == 2:
            return "WAVE 1/1", 3
        if case == "alternating" and len(captures) == 1:
            return "ENEMY", 2
        return "WAVE 1/1", 2

    def observe(*, display, save_path, quiet):
        assert display == ":2" and not save_path.exists()
        captures.append(save_path)
        save_path.write_bytes(b"new")
        screen = deepcopy(initial)
        screen["saved_path"] = str(save_path)
        if len(captures) == 2:
            if case == "changed":
                shot.write_bytes(b"other")
            if case == "wrong_wave":
                screen["wave_hint"] = "WAVE 2/2"
            if case == "wrong_display":
                screen["display"] = ":8"
            if case == "bad_turn":
                screen["ocr_items"][1]["text"] = "3"
            if case == "wrong_floor":
                screen["floor_hint"] = 4
            if case == "wrong_scene":
                screen["scene"] = "lobby"
            if case == "danger":
                screen["danger_flags"] = ["purchase"]
            if case == "busy":
                screen["processes"]["ops_runners"] = [1234]
        return screen, 0

    monkeypatch.setattr(recovery, "_battle_hud", hud)
    monkeypatch.setattr(recovery, "inspect_screen", observe)
    expected = case in ("ok", "alternating")
    assert recovery.verify_surviving_battle(info, initial, out, ":2") is expected
    assert len(set(captures)) == len(captures) <= 10
    if expected:
        assert len(captures) == (3 if case == "alternating" else 2)
        assert info["verified_hud"] == ["WAVE 1/1", 2]
    else:
        assert "verified_hud" not in info


@pytest.mark.parametrize("case", ["ok", "aliased", "changed", "portraits", "cards", "resource", "wrong_size"])
def test_retry_board_keeps_eight_slots_and_seven_characters(monkeypatch, case):
    import numpy as np

    from module.expert import extreme_battle
    from scripts.ops import mirror_farm_stage as stage

    monkeypatch.setattr(extreme_battle, "count_fielded_portraits", lambda frame: 6 if case == "portraits" else 7)
    a = np.random.default_rng(10).integers(0, 256, (1440, 2560, 3), dtype=np.uint8)
    b = a.copy()
    if case == "aliased":
        b = a.view()
    if case == "wrong_size":
        b = b[:-1]
    if case == "cards":
        b[1032:1256, 590:1835] = 0
    if case == "changed":
        b[1280:1350, 616:670] = 0
    if case == "resource":
        b[253:728, 2426:2552] = 0
    assert stage.same_board(a, b) is (case == "ok")


def test_farm_coordinator_cannot_use_a_single_fast_hud_for_stage_recovery(monkeypatch):
    from scripts.ops import farm_chain as farm

    info = dict(
        mode="farm_hard",
        team=1,
        preset="value",
        floor=3,
        modules_before=67,
        started_at=500,
        last_scene="battle",
        last_wave_turn=[1, 1, 2],
        interrupted_at=700,
        farm_stage={"image": "board"},
    )
    screen = dict(display=":2", wave_hint="WAVE 1/1", scene="battle")
    monkeypatch.setattr(farm.managed_display, "active", lambda: ":2")
    monkeypatch.setattr(farm.time, "time", lambda: 800)
    monkeypatch.setattr(farm, "still_authorized", lambda stamp: True)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 400)
    monkeypatch.setattr(recovery, "same_battle", lambda *a: True)
    monkeypatch.setattr(recovery, "verify_surviving_battle", lambda *a: False)
    assert not farm._farm_battle_ready(info, screen, 0)
