import pytest

from scripts.ops import mirror_endurance as clock
from scripts.ops import mirror_recovery as rc
from scripts.ops import noir_five


def events():
    def one(start, turn, remaining):
        seq = [[1, 3, n] for n in range(start, turn + 1)]
        obs = [
            dict(marker=seq[-2], key=True, departed=True),
            dict(
                marker=seq[-1],
                attempt=0,
                fielded=5,
                slots=6,
                wheel_hold="unresolved",
                bad=0,
                min_hp=208,
                switched=0,
                key=False,
                departed=False,
            ),
        ]
        return dict(
            floor=15,
            recent_wave_turns=seq,
            last_wave_turn=seq[-1],
            clash_observations=obs,
            verified_advances=turn - start,
            attempt_advances=turn - start,
            battle_restarts=0,
            progress_updates=turn - start,
            last_restart_from=None,
            last_advance_age_sec=172.6,
            hard_limit_remaining_sec=remaining,
            elapsed_sec=1798 - remaining,
            stalled=True,
            deadline_reached=False,
            deadline_kind=None,
        )

    return [one(1, 4, 1180.58), one(4, 5, 1566.0)]


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "entered",
        "wheel",
        "moved",
        "retry",
        "fresh",
        "wrong",
        "gap",
        "timeout",
        "same",
        "no-clock",
        "extra",
        "other-slot",
        "restarted",
    ],
)
def test_five_stops_require_observed_advance_without_new_action(fault):
    first, last = events()
    obs = last["clash_observations"][-1]
    if fault == "entered":
        obs["key"] = True
    if fault == "wheel":
        obs["wheel_hold"] = "refused"
    if fault == "moved":
        obs["departed"] = True
    if fault == "retry":
        last["battle_restarts"] = 1
    if fault == "fresh":
        last["recent_wave_turns"][0] = [1, 3, 1]
    if fault == "wrong":
        first["floor"] = 14
    if fault == "gap":
        first["exit_scene"] = "event"
    if fault == "timeout":
        last["deadline_reached"] = True
    if fault == "same":
        last["verified_advances"] = 0
    if fault == "no-clock":
        last.pop("hard_limit_remaining_sec")
    if fault == "extra":
        last["clash_observations"].insert(0, dict(obs, key=True))
    if fault == "other-slot":
        obs["fielded"] = 6
    if fault == "restarted":
        last["elapsed_sec"] = 1
    if fault == "ok":
        assert noir_five.remaining([first, last]) == 946.58
    else:
        with pytest.raises(rc.RecoveryDenied):
            noir_five.remaining([first, last])


def test_short_five_clock_requires_original_hud():
    with pytest.raises(rc.RecoveryDenied):
        clock.carried_budget(
            {"blood_five": True, "floor": 15, "resumed_scene": "mirror_map"}, {"battle_events": events()}
        )
