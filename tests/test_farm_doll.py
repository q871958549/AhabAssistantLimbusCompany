"""A stalled, unassigned doll turn. Never use an enemy count as a wave or a click as a receipt."""

import numpy as np
import pytest


@pytest.mark.parametrize("case", [
    "ok", "missing", "wrong_source", "changed_prior", "unverified", "late", "time_mismatch", "wrong_floor",
    "count", "marker", "partial", "settled", "other_team", "resource", "no_ledger", "wrong_hud", "no_inventory",
    "negative_count", "fractional_count",
])
def test_confirmed_farm_history_does_not_grant_another_attempt(tmp_path, monkeypatch, case):
    from module.expert.mirror_advisor import MirrorExpertAdvisor
    from scripts.ops import mirror_recovery as recovery
    from scripts.ops.mirror_state import write_json

    advisor = MirrorExpertAdvisor(memory_path=tmp_path / "memory.json")
    source, current = tmp_path / "source", tmp_path / "current"
    common = dict(mode="farm_hard", team=2, preset="value", floor=3, entry_starlight=620, modules_before=64,
                  last_scene="battle", skip_skill_floor=None, last_wave_turn=[1, 1, 3], resumed_scene="battle",
                  verified_hud=["WAVE 1/1", 3])
    prior = dict(common, source="first", attempt=2, confirmed_at=1210.)
    receipt = dict(common, source=source.name, attempt=3, interrupted_at=1300., confirmed_at=1320.,
                   started_at=1212., last_progress_at=1220., gap_sec=100., recovery_sec=20.)
    beat = dict(floor=3, started_at=1212., last_progress_at=1220., modules_before=64, scene="battle",
                battle=dict(last_wave_turn=[1, 1, 3], verified_advances=0))
    event = dict(floor=3, last_wave_turn=[1, 1, 3], stalled=True, verified_advances=0,
                 deadline_reached=True, deadline_kind="stage_timeout")
    summary = dict(mode="farm_hard", team=2, formation_number=2, starlight_preset="value", max_floor=3,
                   outcome="stuck_battle_timeout", modules_before=64, modules_after=None, interrupted_at=1300.,
                   entry_starlight=620, recovery=prior, battle_events=[event], advisor_source="first",
                   owned_gifts=["红染棉花", "采血包"], trial_ledger=dict(advisor.trial_ledger, offense_level=3))
    write_json(source / "recovery.json", prior)
    if case == "changed_prior":
        prior["source"] = "mismatch"
    if case == "wrong_source":
        receipt["source"] = "elsewhere"
    if case == "unverified":
        receipt.pop("verified_hud")
    if case == "late":
        receipt.update(confirmed_at=3101., gap_sec=1881., recovery_sec=1801.)
    if case == "time_mismatch":
        receipt["recovery_sec"] = 7.
    if case == "wrong_floor":
        event["floor"] = 4
    if case in ("negative_count", "fractional_count"):
        prior["attempt"] = -1 if case == "negative_count" else 0.5
    if case == "count":
        prior["attempt"] = 3
        receipt["attempt"] = 4
        write_json(source / "recovery.json", prior)
    if case == "marker":
        beat["battle"]["last_wave_turn"] = [1, 1, 4]
    if case == "partial":
        event["verified_advances"] = 1
    if case == "settled":
        summary["modules_after"] = 64
    if case == "other_team":
        summary["team"] = receipt["team"] = 1
    if case == "resource":
        beat["modules_before"] = 60
    if case == "no_ledger":
        summary.pop("trial_ledger")
    if case == "wrong_hud":
        receipt["verified_hud"] = ["WAVE 1/1", 4]
    if case == "no_inventory":
        summary["owned_gifts"] = []
    write_json(source / "cycle_summary.json", summary)
    write_json(source / "last_progress.json", beat)
    if case != "missing":
        write_json(current / "recovery.json", receipt)
    monkeypatch.setenv("AALC_DOLL_REVIEW_ONCE", str(current / "recovery.json"))
    assert recovery.MAX_SAME_FLOOR == 2
    with pytest.raises(recovery.RecoveryDenied, match="同一层续局次数已达上限"):
        recovery.checkpoint(source, "farm_hard", summary["team"], "value")
    assert recovery.restore_advisor(advisor, source, current, receipt) is (case == "ok")
    if case == "ok":
        assert advisor.owned_gifts == summary["owned_gifts"]
        assert advisor.trial_ledger == summary["trial_ledger"]
        assert not recovery.restore_advisor(advisor, source, current, receipt)
        assert advisor.trial_ledger["offense_level"] == 3
    else:
        assert not advisor.owned_gifts and not any(advisor.trial_ledger.values())


@pytest.mark.parametrize("case", ["ok", "lit", "unknown", "changed", "same", "other_target", "early",
                                  "wrong_turn", "missing", "uncertain", "cancel", "lost", "late", "wrong_team"])
def test_doll_damage_uses_only_stable_empty_controls_and_one_lit_gear(case):
    from tasks.battle.stalled_doll import select_damage
    frames = [np.full((3,3),i) for i in range(4)]
    if case=="same":
        frames[1]=frames[0]
    statuses=["empty","empty","lit","lit"]
    if case in ("lit","unknown"):
        statuses[0]=case
    if case=="lost":
        statuses[3]="empty"
    if case=="late":
        statuses[2]="empty"
    if case=="wrong_turn":
        statuses[1]="moved"
    if case=="missing":
        frames[1]=None
    clicks=[]
    def check(im):
        return statuses[int(im[0,0])]
    def click(*xy):
        clicks.append(xy)
        return case!="cancel"
    def same(a,b,*,assigned):
        return case not in ("changed","other_target","wrong_team") and not (assigned and case=="uncertain")
    order=iter(frames)
    select_damage(lambda: next(order), check, same, click, marker=("1/1","2" if case=="early" else "3"))
    expected=[(2021,1170),(1834,1117)] if case=="ok" else (
        [(2021,1170)] if case in ("cancel","lost","late","uncertain") else [])
    assert clicks==expected


def test_doll_turn_keeps_all_seven_portraits_and_speed_values():
    from tasks.battle.stalled_doll import same_board

    frame = np.random.default_rng(9).integers(0, 250, (1440, 2560, 3), dtype=np.uint8)
    assert same_board(frame, frame.copy(), assigned=False)
    assert not same_board(frame, frame, assigned=True)
    changed = frame.copy()
    changed[1093:1143, 698:756] = 0
    assert not same_board(frame, changed, assigned=False)
    assert same_board(frame, changed, assigned=True)
    changed[1193:1243, 1670:1728] = 0
    assert not same_board(frame, changed, assigned=True)
    changed = frame.copy()
    changed[1290:1340, 1022:1080] = 0
    assert not same_board(frame, changed, assigned=True)
