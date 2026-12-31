"""An extra gear and the two remaining living cards are not three combatants."""

import pytest

from scripts.ops import mirror_endurance as clock
from scripts.ops import mirror_recovery as rc


def segments():
    def segment(first):
        row = dict(
            marker=[1, 1, 10],
            attempt=0,
            slots=3,
            bad=0,
            hopeless=0,
            wheel_hold="unresolved",
            switched=0,
            key=False,
            departed=False,
        )
        return dict(
            floor=14,
            elapsed_sec=889.77 if first else 172.68,
            last_wave_turn=[1, 1, 10],
            verified_advances=8 if first else 0,
            battle_restarts=0,
            last_restart_from=None,
            attempt_advances=8 if first else 0,
            last_advance_age_sec=173.44 if first else None,
            hard_limit_remaining_sec=908.27 if first else 1625.51,
            deadline_kind=None,
            deadline_reached=False,
            exit_scene=None,
            stalled=True,
            clash_observations=[row],
            recent_wave_turns=[[1, 1, 10]],
        )

    return [segment(True), segment(False)]


@pytest.mark.parametrize(
    "fault", ["ok", "key", "departed", "new", "restart", "clock", "exit", "wrong_pack", "attempt", "paid", "busy"]
)
def test_clock_includes_both_unresolved_dispatches(fault):
    first, last = segments()
    info = dict(
        tiger_pair=True,
        mode="endless_15f",
        preset="full_3",
        team=3,
        modules_before=35,
        entry_starlight=1278,
        last_wave_turn=[1, 1, 10],
        floor=14,
        confirmed_pack="插翅虎",
        resumed_scene="battle",
        attempt=1,
        verified_hud=["WAVE 1/1", 10],
    )
    saved = dict(
        team=3,
        mode="endless_15f",
        starlight_preset="full_3",
        formation_number=3,
        max_floor=14,
        entry_starlight=1278,
        modules_before=35,
        gift_systems=["charge", "tremor"],
        outcome="stuck_repeated_battle",
        battle_events=[first, last],
        noir_six=dict(state="verified", floor=14, selected=[1, 3, 4, 6, 8, 9]),
    )
    if fault in ("key", "departed"):
        last["clash_observations"][-1][fault] = True
    if fault == "new":
        last["last_wave_turn"] = [1, 1, 11]
    if fault == "restart":
        last["battle_restarts"] = 1
    if fault == "clock":
        first["hard_limit_remaining_sec"] = 170
    if fault == "exit":
        first["exit_scene"] = "reward_card"
    if fault == "wrong_pack":
        info["confirmed_pack"] = "其他"
    if fault == "attempt":
        info["attempt"] = 2
    if fault == "paid":
        saved["modules_after"] = 30
    if fault == "busy":
        last["clash_observations"][-1]["wheel_hold"] = None
    if fault == "ok":
        assert clock.carried_budget(info, saved) == pytest.approx(733.78)
    else:
        with pytest.raises(rc.RecoveryDenied):
            clock.carried_budget(info, saved)
