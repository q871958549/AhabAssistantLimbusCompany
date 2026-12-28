"""A stalled, unassigned doll turn. Never use an enemy count as a wave or a click as a receipt."""
import json

import numpy as np
import pytest


@pytest.mark.parametrize("case", ["ok", "missing", "later", "owner", "stale", "other", "tamper", "lower",
                                  "count", "marker", "partial", "moved", "settled", "unrelated"])
def test_operator_farm_retry_can_only_consume_the_reviewed_stop_once(tmp_path, monkeypatch, case):
    from scripts.ops import farm_doll as f
    folder = tmp_path/"farm_20261228_223556"
    folder.mkdir()
    h = dict(floor=3, modules_before=64, scene="battle", battle=dict(last_wave_turn=[1,1,3], verified_advances=0))
    s = dict(mode="farm_hard", team=2, formation_number=2, starlight_preset="value", max_floor=3,
             outcome="stuck_battle_timeout", modules_before=64, modules_after=None, interrupted_at=1300.,
             entry_starlight=620, recovery=dict(attempt=2, floor=3, last_wave_turn=[1,1,3], confirmed_at=1210.),
             battle_events=[dict(floor=3, last_wave_turn=[1,1,3], stalled=True, verified_advances=0,
                                 deadline_reached=True, deadline_kind="stage_timeout")])
    if case=="lower":
        s["modules_before"]=h["modules_before"]=19
    if case=="count":
        s["recovery"]["attempt"]=3
    if case=="marker":
        h["battle"]["last_wave_turn"]=[1,1,4]
    if case=="partial":
        s["battle_events"][0]["verified_advances"]=1
    if case=="settled":
        s["modules_after"]=59
    if case=="unrelated":
        s["team"]=1
    grant = tmp_path/"review.json"
    payload = dict(source=str(folder), game_start=1000., interrupted_at=1300., attempt=3, floor=3,
                   modules_before=64, entry_starlight=620, team=2, marker=[1,1,3], approved_at=1310.)
    if case=="other":
        payload["source"]=str(tmp_path)
    if case=="tamper":
        payload["interrupted_at"]=1301.
    grant.write_text(json.dumps(payload))
    grant.chmod(0o644 if case=="owner" else 0o600)
    if case != "missing":
        monkeypatch.setenv("AALC_DOLL_REVIEW_ONCE", str(grant))
    monkeypatch.setattr(f, "latest_farm", lambda p: case!="later")
    monkeypatch.setattr(f, "verified_doll", lambda *a: True)
    def consume():
        return f.approved_extra(folder, s, h, 1001. if case=="moved" else 1000., 2011. if case=="stale" else 1320.)
    assert consume() is (case=="ok")
    if case=="ok":
        assert not grant.exists()
        monkeypatch.setenv("AALC_DOLL_REVIEW_ONCE", str(grant))
        assert not consume()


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
