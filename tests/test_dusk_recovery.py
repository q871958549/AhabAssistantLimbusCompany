import pytest

from scripts.ops import mirror_dusk as dusk
from scripts.ops.mirror_recovery import RecoveryDenied


@pytest.mark.parametrize(
    "issue",
    [
        "ok",
        "zero",
        "old",
        "other",
        "shop",
        "late",
        "attempt",
        "modal",
        "change",
        "same",
        "missing",
        "enemies",
        "restart",
    ],
)
def test_dusk_playback_must_yield_two_actual_matching_waves(monkeypatch, issue):
    info = dict(
        last_wave_turn=[1, 1, 12],
        interrupted_at=800,
        started_at=100,
        attempt=1,
        team=2,
        floor=5,
        mode="farm_hard",
        last_scene="battle",
        preset="value",
        modules_before=50,
    )
    stage = dict(
        floor=5,
        deadline_kind="stage_timeout",
        battle_restarts=0,
        last_wave_turn=[1, 1, 12],
        unconfirmed_wave_turn=[1, 1, 16],
        hard_limit_remaining_sec=599,
        verified_advances=3,
        wave_rosters=[dict(last_visible=7)],
        deadline_reached=True,
        stalled=True,
    )
    row = dict(
        floor=5,
        last_route=dict(path=["boss"], enter_clicked=True),
        pack_exit=dict(title="黄昏", left_screen=True),
        last_pack=dict(candidate="黄昏", refresh=False),
    )
    saved = dict(
        formation_number=2,
        mode="farm_hard",
        team=2,
        starlight_preset="value",
        opening_cost=30,
        outcome="stuck_battle_timeout",
        entry_starlight=801,
        modules_before=50,
        interrupted_at=800,
        max_floor=5,
        battle_events=[stage],
        floor_decisions=[row],
    )
    if issue == "zero":
        stage["hard_limit_remaining_sec"] = 0
    if issue == "late":
        info["interrupted_at"] = 700
    if issue == "other":
        row["last_pack"]["candidate"] = "别的"
    if issue == "shop":
        row["last_route"]["path"] = ["shop"]
    if issue == "attempt":
        info["attempt"] = 2
    if issue == "restart":
        stage["battle_restarts"] = 1
    if issue in ("zero", "late", "old", "other", "shop", "attempt", "restart"):
        assert not dusk.eligible(info, saved, 111 if issue == "old" else 50, 2701 if issue == "late" else 900)
        return
    assert dusk.eligible(info, saved, 50, 900)
    one, two = object(), object()
    monkeypatch.setattr(dusk, "same_row", lambda a, b: a is not b)
    samples = [None, ("ENEMY", 20, {}, one), ("WAVE 1/1", 20, {"ok": 1}, one)]
    if issue == "enemies":
        samples = samples[:2] * 3
    elif issue != "missing":
        samples.append(("WAVE 1/1", 21 if issue == "change" else 20, {"ok": 2}, one if issue == "same" else two))

    def capture(i):
        if issue == "modal" and i == 2:
            raise RecoveryDenied("modal")
        return samples[i]

    if issue == "ok":
        assert dusk.confirm(capture, 16, len(samples)) == {"ok": 2}
    else:
        with pytest.raises(RecoveryDenied):
            dusk.confirm(capture, 16, len(samples))
