"""A valid stage timeout may rejoin the same fight, never purchase a new clock."""

import pytest

from scripts.ops.mirror_endurance import carried_budget
from scripts.ops.mirror_recovery import RecoveryDenied


def sample():
    e = dict(
        floor=4,
        elapsed_sec=303.7,
        verified_advances=2,
        attempt_advances=2,
        battle_restarts=0,
        last_restart_from=None,
        last_wave_turn=[1, 1, 3],
        hard_limit_remaining_sec=1496.26,
        deadline_kind="progress_window",
        deadline_reached=True,
        stalled=True,
        last_advance_age_sec=181.33,
        exit_scene=None,
    )
    saved = dict(
        mode="farm_hard",
        team=1,
        starlight_preset="value",
        outcome="stuck_battle_timeout",
        max_floor=4,
        entry_starlight=1150,
        modules_before=39,
        battle_events=[e],
    )
    resume = dict(
        mode="farm_hard",
        team=1,
        preset="value",
        floor=4,
        attempt=1,
        resumed_scene="battle",
        last_scene="battle",
        last_wave_turn=[1, 1, 3],
        modules_before=39,
        entry_starlight=1150,
    )
    return saved, resume, e


def test_surviving_farm_carries_cumulative_budget():
    s, r, e = sample()
    assert carried_budget(r, s) == 1496.26
    r.update(attempt=2, verified_hud=["WAVE 1/1", 3])
    e.update(
        elapsed_sec=65.8,
        verified_advances=0,
        attempt_advances=0,
        last_advance_age_sec=None,
        deadline_kind="stage_timeout",
        hard_limit_remaining_sec=1430.46,
    )
    assert carried_budget(r, s) == 1430.46
    r.update(resumed_scene="mirror_map", reward_only_landing=True)
    assert carried_budget(r, s) is None


@pytest.mark.parametrize(
    "change", ["exit", "floor", "clock", "marker", "paid", "exhausted", "team", "wrong_hud", "expired", "low"]
)
def test_conflicting_clock_never_renews(change):
    s, r, e = sample()
    if change == "exit":
        e["exit_scene"] = "reward_card"
    if change == "floor":
        r["floor"] = 3
    if change == "clock":
        e["hard_limit_remaining_sec"] = 1777
    if change == "marker":
        r["last_wave_turn"] = [1, 1, 7]
    if change == "paid":
        s["modules_after"] = 34
    if change == "exhausted":
        e["hard_limit_remaining_sec"] = 0
    if change == "team":
        r["team"] = 2
    if change == "wrong_hud":
        r["verified_hud"] = ["WAVE 1/2", 3]
    if change == "expired":
        e["deadline_kind"] = "hard_limit"
    if change == "low":
        s["modules_before"] = r["modules_before"] = 12
    with pytest.raises(RecoveryDenied):
        carried_budget(r, s)
