"""A rejected live HUD read does not spend a second attempt or reset the same fight."""

import pytest

from scripts.ops import mirror_endurance as clock
from scripts.ops import mirror_recovery as r


def sample():
    frame = dict(
        floor=9,
        elapsed_sec=142.96,
        last_wave_turn=[1, 1, 2],
        verified_advances=1,
        battle_restarts=0,
        last_restart_from=None,
        attempt_advances=1,
        last_advance_age_sec=65.06,
        hard_limit_remaining_sec=1657.0,
        deadline_kind="stage_timeout",
        recent_wave_turns=[[1, 1, 1], [1, 1, 2]],
        deadline_reached=True,
        exit_scene=None,
        stalled=True,
    )
    saved = dict(
        mode="endless_15f",
        team=3,
        formation_number=3,
        starlight_preset="full_3",
        max_floor=9,
        entry_starlight=1278,
        modules_before=35,
        gift_systems=["charge", "tremor"],
        noir_six=dict(state="verified", floor=9, selected=[1, 3, 4, 6, 8, 9]),
        outcome="stuck_battle_timeout",
        battle_events=[frame],
    )
    info = dict(
        source="run_20261231_143802",
        mode="endless_15f",
        team=3,
        preset="full_3",
        floor=9,
        attempt=1,
        last_scene="extreme_battle",
        confirmed_pack="循环呼吸",
        last_wave_turn=[1, 1, 2],
        entry_starlight=1278,
        modules_before=35,
        resumed_scene="battle",
        verified_hud=["WAVE 1/1", 2],
        surge_turn=True,
    )
    return saved, info, frame


def test_time_preserved_on_noir_surge():
    s, r, _ = sample()
    assert clock.carried_budget(r, s) == 1657.0


@pytest.mark.parametrize(
    "bad",
    ["roster", "floor", "resources", "wave", "paid", "hud", "price", "old", "attempt", "boss", "deadline", "completed"],
)
def test_different_battle_cannot_reuse_marker(bad):
    s, i, e = sample()
    if bad == "roster":
        s["noir_six"]["selected"][1] = 2
    if bad == "floor":
        s["max_floor"] = 10
    if bad == "resources":
        s["modules_before"] = 38
    if bad == "wave":
        e["last_wave_turn"] = [1, 1, 3]
    if bad == "paid":
        s["modules_after"] = 30
    if bad == "hud":
        i["verified_hud"] = ["WAVE 1/1", 3]
    if bad == "price":
        i["entry_starlight"] = 1090
    if bad == "old":
        i["last_scene"] = "search_road"
    if bad == "attempt":
        i["attempt"] = 3
    if bad == "boss":
        i["confirmed_pack"] = "地震"
    if bad == "deadline":
        e["hard_limit_remaining_sec"] = 1799
    if bad == "completed":
        e["exit_scene"] = "reward_card"
    with pytest.raises(r.RecoveryDenied):
        clock.carried_budget(i, s)


@pytest.mark.parametrize("change", ["clean", "recorded", "start", "other_team", "another_frame", "wrong_screen"])
def test_rejection_must_be_before_any_input(tmp_path, change):
    from scripts.ops import noir_surge as n
    from scripts.ops.mirror_state import write_json

    src = tmp_path / "run_20261231_143802"
    out = tmp_path / "run_20261231_163718"
    src.mkdir()
    out.mkdir()
    data = dict(mode="endless_15f", team=3, outcome="recovery_denied", error_detail=n.DENIED)
    if change == "other_team":
        data["team"] = 2
    if change == "wrong_screen":
        data["error_detail"] = "unknown"
    if change == "start":
        (out / "last_progress.json").touch()
    if change == "recorded":
        (out / "recovery.json").touch()
    if change == "another_frame":
        (out / "recover_battle_2.png").touch()
    (out / "recover_battle_1.png").touch()
    write_json(out / "cycle_summary.json", data)
    assert n.refused(src, out) is (change == "clean")


@pytest.mark.parametrize("change", ["ok", "wrong_turn", "other_wave", "unsafe", "wrong_display", "other_floor"])
def test_full_image_cannot_contradict_two_digits(change):
    from scripts.ops import noir_surge as n

    screen = dict(
        source="live_display",
        display=":2",
        display_alive=True,
        scene="battle",
        floor_hint=9,
        image_size=[2560, 1440],
        danger_flags=[],
        capture_error=None,
        processes=dict(ops_runners=[], limbus=[1]),
        ocr_items=[dict(cx=141, cy=149, text="2")],
    )
    if change == "wrong_turn":
        screen["ocr_items"][0]["text"] = "7"
    if change == "other_wave":
        screen["wave_hint"] = "WAVE 1/2"
    if change == "other_floor":
        screen["floor_hint"] = 10
    if change == "wrong_display":
        screen["display"] = ":0"
    if change == "unsafe":
        screen["danger_flags"] = ["has_abandon_button"]
        with pytest.raises(r.RecoveryDenied):
            n._screen(screen, ":2")
    else:
        assert n._screen(screen, ":2") is (change == "ok")
