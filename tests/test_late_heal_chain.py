"""F15 Liquid Sac was loaded four times during WAVE 2/3, without a verified submission."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("issue", [
    "ok", "already", "conflict", "dark", "badge", "wheel", "changed", "turn", "owner", "missing",
    "extra", "stale", "modal", "unknown_marker", "retried", "shifted", "timeout", "no_key", "not_loaded", "blank",
])
def test_same_loaded_heal_can_survive_transient_chain_only(monkeypatch, issue):
    from module.expert import extreme_battle as eb
    from module.expert import screen_state as screen

    ref = np.zeros((1440,2560,3),np.uint8)
    first, last, transient = ref.copy(), ref.copy(), ref.copy()
    marker = ("2/3","8")
    x = 1368.6
    keypresses, checks, reads = [], [], []
    shots = iter([first, first.view() if issue=="stale" else last, "animation"])

    def manual(scale, frames):
        if issue in ("already", "conflict", "unknown_marker"):
            frames.append(transient)
            return True
        return False

    def check():
        checks.append(True)
        if len(checks)==2 and issue=="timeout":
            raise TimeoutError

    def take(**kw):
        frame = next(shots)
        reads.append(frame)
        return frame

    def hud(f,s):
        if issue=="conflict" and f is transient:
            return ("2/3","9")
        if issue=="unknown_marker" and f is transient:
            return ("", "8")
        if issue=="turn" and f is last:
            return ("2/3","9")
        return marker

    def badge(f,pos,s):
        return not (issue=="badge" and f is last or issue=="not_loaded" and f is ref)

    monkeypatch.setattr(eb, "_read_wave_turn", hud)
    monkeypatch.setattr(eb, "_safe_color_screenshot", take)
    monkeypatch.setattr(eb, "_manual_chain_ready", manual)
    monkeypatch.setattr(eb.time, "sleep", lambda _:None)
    monkeypatch.setattr(eb, "auto", SimpleNamespace(input_handler=SimpleNamespace(key_press=keypresses.append)))
    monkeypatch.setattr(eb, "_submission_state", lambda *args,**kwargs:"unverified" if issue=="no_key" else "departed")
    monkeypatch.setattr(eb, "_portrait_samples", lambda *a:{x:ref})
    monkeypatch.setattr(eb, "_portrait_moves", lambda *a:{} if issue=="owner" else {x:x})
    monkeypatch.setattr(eb, "_fielded_bar", lambda f:(7,8) if issue=="extra" and f is last else (7,7))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f,s:None if issue=="dark" and f is last else (1850,1140))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f:(issue=="wheel" and f is last, ""))
    monkeypatch.setattr(eb, "_selection_buttons", lambda f,s:True)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a,**kw:"select")
    for name in ("_inactive_full_bar","_unlit_retry_board","_playback_without_bar","_dim_five_controls","lowered_six_targets"):
        monkeypatch.setattr(eb,name,lambda *a:False)
    monkeypatch.setattr(screen, "trial_status_layout", lambda f:issue=="modal" and f is last)
    monkeypatch.setattr(screen, "detect_battle_detail_drawer_bgr", lambda *a:(False,""))
    monkeypatch.setattr(eb.receipts, "ego_badge", badge)
    icon = np.random.default_rng(1).integers(0,255,(25,30,3),dtype=np.uint8)

    def sample(f,*args):
        if issue=="missing" and f is first:
            return None
        if issue=="changed" and f is last:
            return 255-icon
        return icon.copy() if issue != "blank" else np.zeros_like(icon)

    monkeypatch.setattr(eb.receipts, "skill_icon", sample)
    t = dict(support_x=x if issue!="shifted" else 1400.)
    def submit():
        return eb._submit_battle_turn(1., preserve_manual_chain=True, rescue_turn=marker,
                                      same_turn_streak=int(issue=="retried"), turn_log=t,
                                      heal_reference=(ref,check))
    if issue=="timeout":
        with pytest.raises(TimeoutError):
            submit()
        assert not keypresses
        return
    success = issue in {"ok","already","unknown_marker"}
    assert submit() is success
    assert keypresses == (["return"] if success or issue=="no_key" else [])
    if issue in ("ok","unknown_marker"):
        assert t["heal_recheck"]=="ready" and len(reads)==3
    elif issue in ("retried","conflict","shifted"):
        assert not reads
    if issue=="no_key":
        assert t["submit_key_attempted"] is True and len(reads)==3


@pytest.mark.parametrize("case", ["ok","changed","missing","lost","unconfirmed","no_read","conflict","unmarked"])
def test_heal_recheck_review_is_receipt_scoped(case):
    from module.expert.battle_telemetry import BattleObservations
    from scripts.ops.mirror_report import analyze

    events=[]
    record=BattleObservations(events, lambda *_:{})
    row=record.start(None if case=="unmarked" else (2,3,8), 0, [], [], {})
    record.support(1368.6,dict(target_x=1258,selected_title="液囊",confirmed=case!="unconfirmed"),True)
    ok=case not in {"changed","lost","missing","conflict"}
    log=dict(submit_key_attempted=ok,support_badge=ok)
    if case!="no_read":
        log.update(support_block="marker_conflict" if case=="conflict" else "chain",
                   heal_recheck="ready" if ok else "changed")
    record.finish(row,log,ok,[])
    stats=analyze(dict(mode="endless_15f",battle_events=[dict(floor=15,clash_observations=events)]),[])
    summary=stats["high_floor_clashes"]
    if case in {"no_read","unconfirmed","unmarked"}:
        assert "heal_blocked" not in summary
    else:
        assert summary["heal_blocked"]==1
        assert summary["heal_recovered"]==int(case=="ok")
        assert summary["heal_chain_blocked"]==int(case!="conflict")
        assert any("治疗装填" in n for n in stats["review"])


@pytest.mark.parametrize("issue", [
    "ok", "backup", "next_wave", "repeat", "skipped", "unknown", "other", "moved", "ambiguous", "unavailable",
    "sp", "no_card", "stale", "corrupt", "blocked",
])
def test_blocked_liquid_sac_only_reorders_one_verified_next_turn(issue):
    from module.expert import extreme_battle as eb

    a,b,c,d=np.random.default_rng(24).integers(0,255,(4,69,68),dtype=np.uint8)
    owner, old, new = 1368.6, 1044.4, 1206.5
    team={720.:a,882.:b,old:c,new:d}
    ready=[720.,882.,new]
    known={owner:d.copy()}
    delayed={owner:d.copy()}
    lantern={}
    if issue=="backup":
        lantern[old]=a.copy()
        ready=[882.,720.,new]
    if issue=="other":
        delayed={owner:b.copy()}
    if issue=="moved":
        team[old],team[new]=team[new],team[old]
        ready.append(old)
    if issue=="ambiguous":
        team[old]=d.copy()
    if issue=="unavailable":
        ready.remove(new)
    if issue=="no_card":
        known={}
    if issue=="blocked":
        ready=[new,720.,882.]
    kind=eb._SP_EGO_KEYWORDS if issue=="sp" else eb._HEAL_EGO_KEYWORDS
    marker={"next_wave":(3,3,9),"repeat":(2,3,8),"unknown":None,"skipped":(2,3,11),"corrupt":(2,3,"9")}.get(issue,(2,3,9))
    previous=None if issue in ("stale","blocked") else (2,3,8)
    prior=eb._support_wheel_order(known,team,kind,ready,delayed,lantern=lantern)
    revised=eb._support_wheel_order(known,team,kind,ready,delayed,lantern=lantern,
                                    loaded_turn=previous, current_turn=marker)
    expected={"ok":[new,720.,882.],"backup":[720.,new,882.],"moved":[old,720.,882.,new]}
    assert revised==expected.get(issue,prior)
    assert sorted(revised)==sorted(ready)
    if issue=="blocked":
        assert revised[-1]==new
