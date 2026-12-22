"""Late victory is a battle acknowledgement, never a receipt or a new opening."""
from types import SimpleNamespace

import pytest

from scripts.ops import mirror_recovery as rc
from scripts.ops.mirror_state import write_json


def victory():
    items = [dict(text=name, cx=x, cy=y, score=.99) for name, x, y in (
        ("优秀员工", 197, 257), ("累计造成伤害", 189, 328), ("战斗胜利", 2126, 267), ("确认", 2295, 1141))]
    return dict(display=":2", source="live_display", display_alive=True, danger_flags=[], capture_error=None,
                processes=dict(limbus=[dict(pid=81)], ops_runners=[]), image_size=[2560,1440], ocr_items=items,
                scene="unknown")


@pytest.mark.parametrize("fault", [
    "ok", "dialog", "pay", "other", "expired", "wrong_wave", "earlier", "new_game", "missing", "no_clock",
    "different", "altered", "not_final", "unknown", "runner", "switched", "picture", "no_history", "duplicate",
    "no_damage", "low", "claimed", "no_lobby", "overlay", "retry", "exit", "cancel",
])
def test_bound_victory_needs_last_wave_and_clean_same_game(tmp_path,monkeypatch,fault):
    from scripts.ops import mirror_victory as mv
    d=tmp_path/"mirror_loop"/"run_20261222_172407"
    marker = [2 if fault=="not_final" else 3,3,32]
    event=dict(floor=15, last_wave_turn=marker, verified_advances=22, battle_restarts=0, last_restart_from=None,
               attempt_advances=22, last_advance_age_sec=44, hard_limit_remaining_sec=0,
               deadline_kind="hard_limit", deadline_reached=True, stalled=True, exit_scene=None)
    s=dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge","tremor"],
           outcome="stuck_battle_timeout", max_floor=15, starlight_preset="full_3", entry_starlight=1159,
           modules_before=67, interrupted_at=350., battle_events=[event])
    info=dict(mode=s["mode"], source=d.name, team=3, floor=15, preset="full_3", entry_starlight=1159, attempt=2,
              modules_before=67, last_wave_turn=marker, started_at=100., last_progress_at=306., interrupted_at=350.,
              last_scene="extreme_battle")
    screen=victory()
    if fault in ("dialog","pay","duplicate","cancel"):
        screen["ocr_items"].append(dict(text={"dialog":"是否","pay":"领取奖励","duplicate":"确认","cancel":"取消"}[fault],
                                        cx=2295,cy=1141,score=.99))
    if fault=="other":
        screen["display"]=":1"
    if fault=="wrong_wave":
        event["last_wave_turn"]=[1,3,2]
    if fault=="earlier":
        info["last_progress_at"]=106.
    if fault=="missing":
        s["battle_events"]=[]
    if fault=="no_clock":
        event["hard_limit_remaining_sec"]=30
    if fault=="different":
        info["team"]=2
    if fault=="altered":
        info["modules_before"]=20
    if fault=="unknown":
        screen["ocr_items"]=[]
    if fault=="runner":
        screen["processes"]["ops_runners"]=[dict(pid=40)]
    if fault=="switched":
        screen["danger_flags"]=["modal"]
    if fault=="picture":
        screen["source"]="file"
    if fault=="no_history":
        info["source"]="other"
    if fault=="no_damage":
        del screen["ocr_items"][1]
    if fault=="low":
        screen["ocr_items"][0]["score"]=.88
    if fault=="claimed":
        s["modules_after"]=62
    if fault=="no_lobby":
        s["modules_before"]=info["modules_before"]=9
    if fault=="overlay":
        screen["ocr_items"].append(dict(text="退出",cx=100,cy=100,score=.999))
    if fault=="retry":
        info["pending_retry"]=True
    if fault=="exit":
        event["exit_scene"]="map"
    write_json(d/"cycle_summary.json",s)
    monkeypatch.setattr(rc,"current_game_start",lambda **kw: 101. if fault=="new_game" else 81.)
    monkeypatch.setattr(mv,"_managed_probe_display",lambda:":2")
    ok=mv.matches(d,info,screen,":2",2200. if fault=="expired" else 420.)
    assert ok is (fault=="ok")


@pytest.mark.parametrize("fault", ["ok","missing","stats","ack","repeated","clock","changed"])
def test_final_control_cannot_issue_a_second_ack(tmp_path,monkeypatch,fault):
    from scripts.ops import mirror_victory as mv
    calls=[]
    shot=SimpleNamespace(size=(2560,1440))
    ctl=SimpleNamespace(check=lambda: calls.append("check"))
    mirror=SimpleNamespace(_victory_ack_at=1 if fault=="repeated" else None,
                           _victory_ack_position=lambda shot:(2295,1141) if fault!="changed" else None)
    def ack():
        calls.append("ack")
        if fault!="ack":
            mirror._victory_ack_at=100
        return True
    mirror._dismiss_battle_victory=ack
    auto=SimpleNamespace(take_screenshot=lambda:None if fault=="missing" else shot,
                         find_element=lambda name:fault!="stats")
    if fault=="clock":
        ctl.check=lambda: (_ for _ in ()).throw(rc.RecoveryDenied("other"))
    if fault=="ok":
        mv.acknowledge(ctl,mirror,auto)
        with pytest.raises(rc.RecoveryDenied):
            mv.acknowledge(ctl,mirror,auto)
    else:
        with pytest.raises(rc.RecoveryDenied):
            mv.acknowledge(ctl,mirror,auto)
    assert calls.count("ack")==int(fault in ("ok","ack"))


@pytest.mark.parametrize("fault", ["ok", "other_team", "stale", "receipt", "handled", "duplicate",
                                   "pause", "moved", "different", "previous", "replay", "screen", "blocked"])
def test_only_one_untouched_denied_check_can_recover(tmp_path,monkeypatch,fault):
    from scripts.ops import mirror_review as review
    from scripts.ops import mirror_victory as mv

    path = tmp_path/"run_20261222_180544"
    source = tmp_path/"run_20261222_172407"
    state=dict(run_dir=str(path), phase="PAUSED" if fault=="pause" else "STALLED", previous_issue="recovery_denied:F0",
               commit_at_launch="A", wait_reason="界面不明或已有控制程序")
    if fault=="handled":
        state["recover_from"]=str(source)
    case=dict(run=path.name, previous_issue="timeout:F15" if fault=="previous" else "stuck_battle_timeout:F15",
              expected="STALLED", commit="B" if fault=="stale" else "A")
    write_json(source/"review-case.json",dict(run=source.name,expected="STARTING", resume_checked=fault!="different"))
    write_json(path/"review-case.json",case)
    write_json(path/"cycle_summary.json",dict(team=2 if fault=="other_team" else 3, outcome="recovery_denied",
               error_detail=state["wait_reason"], mode="endless_15f", modules_after=62 if fault=="receipt" else None))
    if fault=="duplicate":
        (path/"recovery.json").touch()
    if fault=="moved":
        (tmp_path/"run_20261222_180000").mkdir()

    def verify(origin,mode,team,preset):
        if team!=3 or fault=="blocked":
            raise rc.RecoveryDenied("unmatched")
        return {}
    monkeypatch.setattr(rc,"checkpoint",verify)
    monkeypatch.setattr(review,"replay_case",lambda c:fault!="replay")
    monkeypatch.setattr(rc,"inspect_screen",lambda **kw:({},1 if fault=="screen" else 0))
    monkeypatch.setattr(mv,"matches",lambda *a:True)
    assert mv.denied_source(tmp_path,state,1000,":2") == (source if fault=="ok" else None)


@pytest.mark.parametrize("case", ["delayed", "immediate", "paused", "other", "late", "wrong_display"])
def test_wait_for_owner_only_before_any_ack(monkeypatch,tmp_path,case):
    from scripts.ops import mirror_loop as loop
    from scripts.ops import mirror_victory as mv
    folder = tmp_path/"attempt"
    previous = dict(run_dir="older",phase="STALLED")
    live = dict(run_dir=str(folder),phase="RUNNING")
    history = dict(delayed=[previous,live], immediate=[live], paused=[dict(previous,phase="PAUSED"),live],
                   other=[dict(previous,phase="RUNNING"),live], late=[previous]*31, wrong_display=[previous,live])
    reads = iter(history[case])
    waits=[]
    ctl=SimpleNamespace(folder=folder,display=":2",
                        auto=SimpleNamespace(check_stop=lambda:None,sleep=lambda delay:waits.append(delay)))
    monkeypatch.setattr(loop,"load_state",lambda:next(reads))
    monkeypatch.setattr(mv,"_managed_probe_display", lambda:":3" if case=="wrong_display" else ":2")
    if case in ("delayed","immediate"):
        mv.wait_for_registration(ctl)
        assert len(waits)==int(case=="delayed")
    else:
        with pytest.raises(rc.RecoveryDenied):
            mv.wait_for_registration(ctl)
        assert len(waits)==(25 if case=="late" else 0)


@pytest.mark.parametrize("issue", ["ok","active","late","ack","wrong","receipt","bad_source","progress","action","moved"])
def test_only_an_early_exit_proven_before_pid_registration_can_be_bridged(tmp_path, monkeypatch, issue):
    import os

    from scripts.ops import mirror_review as review
    from scripts.ops import mirror_victory as mv
    old, denied, child = [tmp_path/("run_20261222_"+t) for t in ("172407","180544","181354")]
    reason = "止损时控制权、独立窗口或原游戏已变化"
    state = dict(phase="STALLED" if issue!="active" else "RUNNING", run_dir=str(child),wait_reason=reason,
                 run_started_at=103.,commit_at_launch="abc",previous_issue="recovery_denied:F0")
    saved = dict(mode="endless_15f", team=3, outcome="recovery_denied",error_detail=reason)
    write_json(old/"review-case.json",dict(run=old.name,expected="STARTING",resume_checked=True))
    write_json(denied/"review-case.json",dict(run=denied.name,expected="STALLED",previous_issue="stuck_battle_timeout:F15",
                                               commit="prior"))
    write_json(denied/"cycle_summary.json",dict(saved,error_detail="界面不明或已有控制程序"))
    write_json(child/"review-case.json",dict(run=child.name,expected="STALLED",previous_issue="recovery_denied:F0",
                                              commit="xyz" if issue=="wrong" else "abc"))
    write_json(child/"cycle_summary.json",saved)
    info=dict(floor=15,team=3,source=old.name,last_wave_turn=[3,3,32],modules_before=67)
    write_json(child/"recovery.json",dict(info,source="other" if issue=="bad_source" else old.name,
                                          confirmed_at=101.,resumed_scene="battle",final_victory=issue!="receipt"))
    write_json(child/"last_progress.json",dict(progress_seq=2 if issue=="progress" else 1,started_at=101.4,
               scene="start",floor=15,modules_before=67))
    write_json(child/"floor_decisions.json",dict(floors=[1] if issue=="action" else []))
    (child/"resume_before.png").touch()
    log=child.with_suffix(".log")
    log.write_text("[CYCLE_START] mode=endless_15f team=3 preset=full_3 opening_cost=0\n"
                   +("已提交单场确认\n" if issue=="ack" else "")+"[RECOVERY_STOP] "+reason+"\n")
    for p,t in [(child/"resume_before.png",101.3),(child/"cycle_summary.json",104. if issue=="late" else 102.)]:
        os.utime(p,(t,t))
    if issue=="moved":
        (tmp_path/"run_20261222_181234").mkdir()
    monkeypatch.setattr(rc,"checkpoint", lambda *a:info)
    monkeypatch.setattr(rc,"inspect_screen",lambda **kw:({},0))
    monkeypatch.setattr(review,"replay_case",lambda *a:True)
    monkeypatch.setattr(mv,"matches",lambda *a:True)
    assert mv.denied_source(tmp_path,state,104.,":2")== (old if issue=="ok" else None)
