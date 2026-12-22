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
