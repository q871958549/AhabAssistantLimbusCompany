"""An intact, live seven-person farm board must prove its own WAVE and TURN."""

import numpy as np
import pytest

from scripts.ops import mirror_farm_stage as stage


def test_same_slots_do_not_require_the_same_mouse_hover():
    ref = np.random.default_rng(32).integers(0, 255, (1440, 2560, 3), dtype=np.uint8)
    frame = ref.copy()
    frame[1050:1130, 1960:2110] = 0
    assert stage.same_seven(ref, frame)
    for x, y in [(19, 40), (690, 1260), (1310, 1090), (2430, 302), (1770, 1040)]:
        replaced = frame.copy()
        replaced[y : y + 133, x : x + 191] = 0
        assert not stage.same_seven(ref, replaced)
    assert not stage.same_seven(ref, ref)


@pytest.mark.parametrize(
    "issue", ["ok", "other", "weak", "extra", "changed", "held", "wrong_size", "no_label", "no_screen"]
)
def test_corner_evidence_must_not_supply_a_missing_label(monkeypatch, issue):
    from scripts.ops import mirror_recovery as r

    screen = dict(
        scene="battle",
        display=":2",
        image_size=[2560, 1440],
        source="live_display",
        display_alive=True,
        processes=dict(limbus=[1], ops_runners=[]),
        ocr_items=[dict(text="WAVE", cx=57, cy=74, score=0.99), dict(text="TURN", cx=57, cy=147, score=0.99)],
    )
    if issue == "extra":
        screen["ocr_items"].append(dict(text="5", cx=138, cy=141, score=0.99))
    if issue == "no_label":
        screen["ocr_items"].pop()
    if issue == "other":
        screen["ocr_items"][0]["text"] = "ENEMY"
    if issue == "weak":
        screen["ocr_items"][1]["score"] = 0.85
    if issue == "changed":
        screen["wave_hint"] = "WAVE 1/2"
    if issue == "held":
        screen["processes"]["ops_runners"] = [1]
    if issue == "wrong_size":
        screen["image_size"] = [1920, 1080]
    if issue == "no_screen":
        screen["source"] = "file"
    try:
        result = stage.labelled_header(screen, ":2")
    except r.RecoveryDenied:
        result = False
    assert result is (issue == "ok")


@pytest.mark.parametrize("case", ["ok", "wave", "turn", "counts", "stale", "missing", "time", "wrong_floor", "scene"])
def test_restore_only_the_existing_clock(case):
    from scripts.ops import mirror_endurance as budget
    from scripts.ops.mirror_recovery import RecoveryDenied

    info = dict(
        mode="farm_hard",
        floor=3,
        resumed_scene="battle",
        attempt=1,
        last_wave_turn=[1, 1, 4],
        verified_hud=["WAVE 1/1", 4],
        farm_stage={"kind": "labelled_seven", "remaining": 1470.11},
    )
    event = dict(
        floor=3,
        last_wave_turn=[1, 1, 4],
        verified_advances=3,
        attempt_advances=3,
        battle_restarts=0,
        deadline_kind="progress_window",
        deadline_reached=True,
        stalled=True,
        last_advance_age_sec=180.83,
        last_restart_from=None,
        hard_limit_remaining_sec=1470.11,
    )
    if case == "wave":
        info["verified_hud"][0] = "WAVE 1/2"
    if case == "turn":
        info["verified_hud"][1] = 3
    if case == "counts":
        info["attempt"] = 2
    if case == "stale":
        event["last_wave_turn"] = [1, 1, 3]
    if case == "missing":
        event.pop("deadline_kind")
    if case == "time":
        event["hard_limit_remaining_sec"] = 1800
    if case == "wrong_floor":
        info["floor"] = 4
    if case == "scene":
        info["resumed_scene"] = "mirror_map"
    if case == "ok":
        assert budget.carried_budget(info, dict(battle_events=[event])) == 1470.11
    else:
        with pytest.raises(RecoveryDenied):
            budget.carried_budget(info, dict(battle_events=[event]))


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "overlay",
        "stale",
        "cross_reset",
        "after_reset",
        "still",
        "conflict",
        "pressed",
        "other_game",
        "different",
        "duplicate",
        "replaced",
        "later",
        "before",
        "stolen",
    ],
)
def test_live_turn_evidence_is_required_in_both_processes(monkeypatch, tmp_path, case):
    from datetime import datetime, timezone
    from types import SimpleNamespace

    import cv2

    from scripts.ops import daily_refill
    from scripts.ops import mirror_input_guard as guard
    from scripts.ops import mirror_recovery as rc

    # A 65-minute-old turn belongs to yesterday when the suite runs shortly
    # after reset. Fix both clocks, keeping the real game-day conversion.
    dawn = case in ("cross_reset", "after_reset")
    now = datetime(2026, 12, 30, 21 if dawn else 11, 5, tzinfo=timezone.utc)
    game_day = daily_refill.game_day
    monkeypatch.setattr(daily_refill, "game_day", lambda stamp=None: game_day(stamp or now))
    monkeypatch.setattr(stage, "time", SimpleNamespace(time=now.timestamp))
    src = tmp_path / "farm_20261230_173813"
    out = tmp_path / "farm_20261230_194156"
    src.mkdir()
    out.mkdir()
    ref = np.zeros((4, 4, 3), np.uint8)
    cv2.imwrite(str(src / "old.png"), ref)
    monkeypatch.setattr(stage.mirror_repair, "OPS", tmp_path)
    monkeypatch.setattr(stage.managed_display, "active", lambda: ":2")
    monkeypatch.setattr(guard, "idle", lambda d: case != "pressed")
    monkeypatch.setattr(rc, "current_game_start", lambda **kw: 1 if case != "other_game" else 2)
    monkeypatch.setattr(stage, "labelled_board", lambda img, m: case != "conflict")
    monkeypatch.setattr(stage, "same_seven", lambda a, b: case != "different")
    monkeypatch.setattr(stage, "labelled_header", lambda s, d: s.get("scene") == "battle")
    info = dict(
        farm_stage=dict(kind="labelled_seven", image="old.png", game=1),
        attempt=1,
        source=src.name,
        interrupted_at=now.timestamp() - {"stale": 172800, "after_reset": 60}.get(case, 3900),
        last_wave_turn=[1, 1, 4],
    )
    if case == "before":
        info["interrupted_at"] = now.timestamp() + 300
    if case == "duplicate":
        info["attempt"] = 2
    monkeypatch.setattr(rc, "checkpoint", lambda *a: dict(info))
    calls = []

    def capture(*, save_path, **kw):
        calls.append(1)
        cv2.imwrite(str(save_path), ref + (1 if case == "still" else len(calls)))
        if len(calls) == 2:
            if case == "stolen":
                monkeypatch.setattr(guard, "idle", lambda d: False)
            if case == "later":
                (tmp_path / "farm_20261230_203052").mkdir()
            if case == "replaced":
                monkeypatch.setattr(rc, "checkpoint", lambda *a: {})
        return dict(
            scene="other" if case == "overlay" and len(calls) == 2 else "battle",
            saved_path=str(save_path),
            processes=dict(limbus=[]),
        ), 0

    monkeypatch.setattr(rc, "inspect_screen", capture)
    expected = case in ("ok", "after_reset")
    assert stage.verify(info, {"scene": "battle"}, out, ":2") is expected
    if expected:
        assert len(calls) == 2 and info["verified_hud"] == ["WAVE 1/1", 4]
    else:
        assert "verified_hud" not in info


@pytest.mark.parametrize("fault", ["ok", "four", "center", "bar", "missing", "wrong", "bonus", "gray", "slot"])
def test_fox_requires_all_independent_portrait_and_post_checks(monkeypatch, fault):
    from module.expert import extreme_battle as battle

    f = np.zeros((1440, 2560, 3), np.uint8)
    monkeypatch.setattr(battle, "_fielded_layout", lambda a: [True] * 4 if fault == "four" else None)
    monkeypatch.setattr(
        battle, "_outer_seven_posts", lambda a, two_slot_retry=False: fault != ("center" if two_slot_retry else "bar")
    )
    cols = [dict(cx=720.1 + i * 162.125, is_portrait=True) for i in range(7)]
    if fault == "missing":
        cols.pop()
    if fault == "bonus":
        cols[-1]["is_portrait"] = False
    if fault == "wrong":
        cols[-2]["cx"] += 85
    if fault == "slot":
        cols[2] = cols[1]
    if fault == "gray":
        f = f[:, :, 0]
    monkeypatch.setattr(battle, "detect_battle_columns_bgr", lambda a: cols)
    assert stage.verified_outer_seven(f) is (fault == "ok")


@pytest.mark.parametrize(
    "fault", ["ok", "wrong", "other", "conflict", "lag", "turn", "gap", "early", "lost", "changed"]
)
def test_fox_retains_the_old_observation_and_requires_a_current_board(monkeypatch, fault):
    roster = dict(attempt=1, wave=1, first_turn=1, first_visible=7, last_turn=2, last_visible=7)
    beat = dict(wave_rosters=[dict(roster)])
    event = dict(recent_wave_turns=[[1, 1, n] for n in range(1, 5)])
    marker = [1, 1, 4]
    if fault == "wrong":
        roster["last_visible"] = 6
    if fault == "other":
        marker[1] = 2
    if fault == "conflict":
        beat["wave_rosters"][0]["last_turn"] = 3
    if fault == "lag":
        roster["last_turn"] = 1
    if fault == "turn":
        marker[-1] = 5
    if fault == "gap":
        event["recent_wave_turns"].pop(2)
    if fault == "early":
        roster["first_visible"] = 5
    if fault == "changed":
        event["recent_wave_turns"][1][1] = 3
    monkeypatch.setattr(stage, "verified_outer_seven", lambda f: fault != "lost")
    assert stage.roster_matches(roster, marker, beat, event, object()) is (fault == "ok")
    assert roster["last_turn"] in (1, 2)


def test_heartbeat_mtime_rounding_never_moves_progress_past_the_capture():
    assert stage._heartbeat_ordered(1798662594.2381752, 1798662594.2375236, 1798662772.0755808)
    assert stage._heartbeat_ordered(100, 101, 103)
    assert not stage._heartbeat_ordered(100, 99.998, 101)
    assert not stage._heartbeat_ordered(100, 99.9995, 99.9999)
    assert not stage._heartbeat_ordered(100, 101.01, 101)


@pytest.mark.parametrize(
    "issue",
    ["ok", "low", "other", "number", "conflict", "enemy", "extra", "drawer", "bad_crops", "turn", "small", "arm"],
)
def test_farm_split_wave_still_requires_full_turn_and_independent_digits(monkeypatch, tmp_path, issue):
    from PIL import Image

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss
    from scripts.ops import inspect_screen

    info = dict(
        floor=5, mode="farm_hard", team=2, preset="value", last_wave_turn=[1, 2, 4], last_scene="battle", attempt=1
    )
    header = [
        dict(text=t, cx=x, cy=y, score=0.98)
        for t, x, y in (("WAVE", 57, 74), ("1/2", 143, 74), ("TURN", 57, 147), ("4", 143, 147))
    ]
    screen = dict(scene="battle", image_size=[2560, 1440], ocr_items=header)
    crop = [dict(x) for x in header[:3]]
    if issue == "low":
        header[3]["score"] = 0.8
    if issue == "other":
        info["mode"] = "endless_15f"
    if issue == "number":
        header[3]["text"] = "5"
    if issue == "conflict":
        crop[1]["text"] = "2/2"
    if issue == "enemy":
        crop[0]["text"] = "ENEMY"
    if issue == "extra":
        crop.append(header[3])
    if issue == "bad_crops":
        crop[1]["score"] = 0.5
    if issue == "arm":
        info["pending_retry"] = True
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda *a, **kw: crop)
    monkeypatch.setattr(eb, "_read_turn_digits", lambda *a: "7" if issue == "turn" else "4")
    monkeypatch.setattr(eb, "_fielded_layout", lambda *a: [True] * 7)
    monkeypatch.setattr(eb, "_unlit_battle_gear", lambda *a: (1830, 1096))
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda *a: (issue == "drawer", None))
    monkeypatch.setattr(ss, "trial_status_layout", lambda *a: False)
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *a: (False, None))
    p = tmp_path / "board.png"
    Image.new("RGB", (1280, 720) if issue == "small" else (2560, 1440)).save(p)
    assert stage.split_hud(p, screen, info) == (("WAVE 1/2", 4) if issue == "ok" else None)


@pytest.mark.parametrize(
    "fault", ["ok", "five", "letter", "high", "marker", "extra", "shift", "stem", "bar", "loop", "weak", "two"]
)
def test_open_top_four_only_resolves_a_weak_letter(fault):
    frame = np.zeros((1440, 2560, 3), np.uint8)
    glyph = frame[128:163, 135:150]
    glyph[:21, :5] = 225
    glyph[9:, 10:] = 225
    glyph[16:21, :] = 225
    rows = [
        dict(text=t, cx=x, cy=y, score=0.99)
        for t, x, y in (("WAVE", 57, 74), ("1/2", 143, 74), ("TURN", 57, 147), ("h", 143, 147))
    ]
    rows[-1]["score"] = 0.53
    assert stage._angular_four(dict(image_size=[2560, 1440], ocr_items=rows[:3]), ("WAVE 1/2", 4), frame)
    screen = dict(image_size=[2560, 1440], ocr_items=rows)
    if fault == "five":
        rows[-1]["text"] = "5"
    if fault == "letter":
        rows[-1]["text"] = "x"
    if fault == "high":
        rows[-1]["score"] = 0.91
    if fault == "extra":
        rows.append(rows[0])
    if fault == "shift":
        rows[-1]["cx"] += 75
    if fault == "stem":
        glyph[26:31, 10:] = 0
    if fault == "bar":
        glyph[16:21, 5:10] = 0
    if fault == "loop":
        glyph[1:4, 5:15] = 225
    if fault == "weak":
        rows[1]["score"] = 0.81
    if fault == "two":
        frame[147, 171] = 225
    assert stage._angular_four(screen, ("WAVE 1/2", 5 if fault == "marker" else 4), frame) is (fault == "ok")


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "other",
        "wrong_team",
        "fresh",
        "debit",
        "missing",
        "paid",
        "reused",
        "clock",
        "different_game",
        "wrong_turn",
    ],
)
def test_red_fish_rejoin_retains_actual_preceding_receipt(tmp_path, case):
    from scripts.ops.mirror_state import write_json

    prior = dict(
        source="farm_20261231_203905",
        mode="farm_hard",
        team=2,
        preset="value",
        floor=1,
        entry_starlight=765,
        modules_before=33,
        confirmed_at=55,
        resumed_scene="battle",
        attempt=1,
        verified_hud=["WAVE 1/1", 2],
        material_popup=dict(game=12),
    )
    saved = dict(
        start_floor=1,
        max_floor=2,
        team=2,
        gift_systems=["bleed", "charge"],
        formation_number=2,
        modules_before=33,
        opening_cost=0,
        entry_starlight=765,
        recovery=prior,
    )
    h = dict(floor=2, started_at=70)
    if case == "other":
        saved["formation_number"] = 3
    if case == "wrong_team":
        saved["team"] = 1
    if case == "fresh":
        saved.pop("recovery")
    if case == "debit":
        saved["modules_before"] = 28
    if case == "paid":
        saved["opening_cost"] = 30
    if case == "reused":
        prior["attempt"] = 2
    if case == "clock":
        prior["confirmed_at"] = 80
    if case == "different_game":
        prior["material_popup"]["game"] = 41
    if case != "missing":
        write_json(tmp_path / "recovery.json", prior)
    assert stage._red_fish_origin(tmp_path, saved, h, [1, 1, 5 if case == "wrong_turn" else 4], 12) == (case == "ok")
