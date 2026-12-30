"""A farm that crossed the threshold before its resume can check the entrance, never re-claim."""

import pytest

from scripts.ops import mirror_credit as credit
from scripts.ops import mirror_farm_history as history
from scripts.ops.mirror_state import read_json, write_json


def _segments(tmp_path, monkeypatch):
    paths = [tmp_path / f"farm_20261230_{h}" for h in ("173813", "193048", "200748")]
    saved = dict(
        mode="farm_hard",
        starlight_preset="value",
        team=1,
        formation_number=3,
        entry_starlight=1118,
        modules_before=56,
        modules_after=None,
        start_floor=0,
        max_floor=3,
        opening_cost=30,
        outcome="stuck_battle_timeout",
        starlight_after=None,
        gift_systems=["charge", "tremor"],
        noir_dyehouse=True,
        noir_faust="10212",
        farm_policy="dual-v4",
    )
    facts = {}
    for i, path in enumerate(paths):
        if i:
            floor = 3 if i == 1 else 5
            prior = paths[i - 1]
            expected = dict(
                mode="farm_hard",
                source=prior.name,
                team=1,
                floor=floor,
                attempt=1,
                preset="value",
                last_scene="battle",
                last_wave_turn=[1, 1, 4 if i == 1 else 5],
                entry_starlight=1118,
                modules_before=56,
                started_at=i * 100,
                interrupted_at=i * 100 + 50,
            )
            if i == 1:
                expected["farm_stage"] = dict(kind="labelled_seven", game=1)
            facts[prior] = expected
            receipt = dict(expected, resumed_scene="battle", confirmed_at=(i + 1) * 100 - 1)
            saved.update(start_floor=floor, max_floor=5, advisor_source=prior.name, recovery=receipt, opening_cost=0)
            write_json(path / "recovery.json", receipt)
            (path / "resume_before.png").touch()
        if i == 2:
            saved.update(
                modules_after=51, outcome="exception:cannotOperateGameError", error_detail=credit._LINGERING_RECEIPT
            )
        write_json(path / "cycle_summary.json", saved)
        write_json(
            path / "last_progress.json", dict(floor=saved["max_floor"], modules_before=56, started_at=(i + 1) * 100)
        )
    monkeypatch.setattr(history.recovery, "checkpoint", lambda p, *a: facts[p])
    return paths


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "prior_reward",
        "already_paid",
        "foreign",
        "missing",
        "extra",
        "late",
        "changed",
        "different_game",
        "second_open",
        "low",
        "no_charge",
        "attempt",
        "stale",
        "no_return",
    ],
)
def test_battle_receipt_requires_an_unbroken_paid_chain(tmp_path, monkeypatch, fault):
    first, middle, final = _segments(tmp_path, monkeypatch)
    s = read_json(final / "cycle_summary.json")
    if fault == "prior_reward":
        (first / "reward_offer.png").touch()
    if fault == "already_paid":
        (middle / "lobby_after.png").touch()
    if fault == "missing":
        (middle / "recovery.json").unlink()
    if fault == "extra":
        (tmp_path / "farm_20261230_195919").mkdir()
    if fault == "foreign":
        s["advisor_source"] = first.name
    if fault == "late":
        s["recovery"]["confirmed_at"] = 400
    if fault == "changed":
        write_json(first / "cycle_summary.json", dict(read_json(first / "cycle_summary.json"), modules_before=57))
    if fault == "second_open":
        (middle / "starlight_entry.png").touch()
    if fault == "low":
        s["modules_after"] = 19
    if fault == "no_charge":
        s["modules_after"] = 56
    if fault == "attempt":
        s["recovery"]["attempt"] = 2
    if fault == "stale":
        s["recovery"]["last_wave_turn"] = [1, 1, 3]
    if fault == "no_return":
        s["recovery"]["resumed_scene"] = "mirror_map"
    if fault in ("late", "stale", "attempt", "no_return"):
        write_json(final / "recovery.json", s["recovery"])
    write_json(final / "cycle_summary.json", s)
    valid = credit.farm_debit_candidate(s) and history.battle_debit_origin(
        final, s, 2 if fault == "different_game" else 1
    )
    assert bool(valid) == (fault == "ok")
    if valid:
        assert valid[0] == first and middle / "recovery.json" in valid[1]
