"""Late Mirror runs can end through an attested loss only, never a third blind replay."""
from types import SimpleNamespace

import numpy as np
import pytest

from module.expert import last_stand as ls


def token(text, x, y, score=.99):
    return dict(text=text, cx=x, cy=y, score=score)


def panel():
    return [token('WAVE', 58, 73), token('2/2', 140, 75), token('TURN', 58, 147), token('18', 142, 148),
            token('137943', 1624, 780), token('古老海洋的黑之丝', 1686, 806), token('胜率', 1710, 1090),
            token('伤害', 1710, 1172)]


@pytest.mark.parametrize("issue", ["ok", "reserve", "two", "counter", "ambiguous", "low", "name", "no_red",
                                   "weak", "modal", "early", "extra", "other_wave", "no_turn", "overlay"])
def test_endgame_is_not_a_solo_or_turn_count_heuristic(issue):
    board = np.zeros((1440, 2560, 3), np.uint8)
    for y in range(395, 1000, 60):
        board[y-14:y+14, 41:77, 2] = 200
    board[781:787, 1600:1780, 2] = 178
    words = panel()
    if issue == "reserve":
        board[360:430, :99] = 0
    if issue == "counter":
        words[0]["text"] = "ENEMY"
    if issue == "ambiguous":
        words.append(token("234567", 1750, 810))
    if issue == "low":
        words[4]["text"] = "4321"
    if issue == "name":
        words[5]["text"] = "易损"
    if issue == "no_red":
        board[780:790, 1550:1790] = 0
    if issue == "weak":
        words[4]["score"] = .8
    if issue == "modal":
        words.append(token("确认", 1280, 960))
    if issue == "extra":
        words.append(token("TURN", 53, 135))
    if issue == "other_wave":
        words[1]["text"] = "1/2"
    if issue == "no_turn":
        words[3]["text"] = ""
    if issue == "overlay":
        words.append(token("侵蚀概率", 1200, 400))
    result = ls.evidence(9 if issue == "early" else 15, board, words, (2, 3) if issue == "two" else (1, 3))
    assert bool(result) == (issue == "ok")
    if result:
        assert result.marker == (2, 2, 18) and result.hp == 137943


def test_stop_gates_do_not_treat_a_generic_confirm_as_a_purchase_or_a_loss():
    from scripts.ops.mirror_stop import control
    items = [token("确认", 1556, 977), token("取消", 1043, 978)]
    assert not control("end", items, 15)
    items += [token("要终止迷宫探索吗？", 1267, 712), token("暂停探索", 1281, 245), token("正在探索第15层", 281, 210)]
    assert control("end", items, 15)
    assert not control("end", items, 14)
    assert not control("end", items + [token("购买", 450, 600)], 15)
    assert not control("end", items + [items[0]], 15)
    assert not control("pay", items, 15)
    assert not control("offer", items, 15)


def test_claim_needs_an_exact_quote_and_separate_confirmation():
    from scripts.ops.mirror_stop import control
    offer = [token("探索结束奖励", 1280, 244), token("星芒", 995, 875), token("返回玻璃窗", 1280, 1090),
             token("领取", 1723, 1090), token("-5", 1938, 1090), token("探索完成", 472, 257)]
    assert control("offer", offer, 15)
    assert not control("pay", offer, 15)
    assert not control("offer", offer + [token("狂气", 490, 670)], 15)
    for amount in ("+5", "-10", "5", ""):
        offer[4]["text"] = amount
        assert not control("offer", offer, 15)
    claim = [offer[0], token("是否领取奖励？", 1270, 694), token("确认", 1562, 987), token("取消", 1034, 988)]
    assert control("pay", claim, 15)
    assert not control("pay", claim + [token("是否购买", 700, 570)], 15)


@pytest.mark.parametrize('issue', ['ok', 'hp', 'enemy', 'bar', 'same', 'wave', 'marker', 'blocked'])
def test_only_two_correlated_fresh_frames_request_a_stop(monkeypatch, tmp_path, issue):
    from dataclasses import replace

    from module.expert.extreme_battle import hopeless_settle
    from scripts.ops import mirror_stop as ms

    c = ms.Settlement(None, tmp_path, ":2", 1., None)
    a = ls.Collapse((2, 2, 18), 137943, "古老海洋的黑之丝", 3)
    b = {"hp": replace(a, hp=130000), "bar": replace(a, actions=4), "enemy": replace(a, enemy="别的首领"),
         "wave": replace(a, marker=(1, 2, 18)), "blocked": None}.get(issue, a)
    shots = iter([b"first", b"first" if issue == "same" else b"second"])
    monkeypatch.setattr(c, "frame", lambda: SimpleNamespace(tobytes=lambda: next(shots)))
    values = iter([a, b])
    monkeypatch.setattr(ms, "read_board", lambda f, s: next(values, None))
    monkeypatch.setattr(c, "record", lambda *args: None)
    if issue == "ok":
        with pytest.raises(ls.HopelessSettle) as exc:
            hopeless_settle(15, c)
        assert exc.value.evidence == a and exc.value.floor == 15
    elif issue == "marker":
        assert not ms.follows([2, 2, 16], a)
        assert not ms.follows([1, 2, 17], a)
        assert ms.follows([2, 2, 17], a)
    else:
        assert not hopeless_settle(15, c)


@pytest.mark.parametrize("issue", ["ok", "game", "time", "receipt", "prior", "case", "funds", "floor", "marker", "normal"])
def test_recovery_cap_permits_settlement_only(monkeypatch, tmp_path, issue):
    from scripts.ops import mirror_review as rv
    from scripts.ops import mirror_stop as ms
    from scripts.ops.mirror_state import write_json

    source = tmp_path / 'run_20261222_073037'
    source.mkdir()
    prev = dict(source="run_20261222_065951", attempt=2, floor=15, team=3, resumed_scene="battle", entry_starlight=1277)
    event = dict(floor=15, deadline_kind='hard_limit', last_wave_turn=[2, 2, 17], attempt_advances=7)
    saved = dict(team=3, formation_number=3, gift_systems=["charge", "tremor"], mode="endless_15f",
                 entry_starlight=1277, starlight_preset="full_3", advisor_source=prev["source"],
                 outcome='stuck_battle_timeout', battle_events=[event], max_floor=15, recovery=prev, modules_before=81,
                 interrupted_at=2000)
    beat = dict(floor=15, scene="extreme_battle", started_at=100, last_progress_at=1940, modules_before=81,
                battle=dict(last_wave_turn=[2, 2, 17]))
    case = dict(run=source.name, expected="STALLED", resume_checked=False, battles=[event])
    if issue == "prior":
        prev["attempt"] = 1
    if issue == "marker":
        event["last_wave_turn"] = [2, 2, 14]
    if issue == "case":
        case["expected"] = "STARTING"
    if issue == "funds":
        saved["modules_after"] = 76
    if issue == "floor":
        saved["max_floor"] = 14
    if issue == "normal":
        event["deadline_kind"] = None
    write_json(source / 'last_progress.json', beat)
    write_json(source / 'recovery.json', prev if issue != 'receipt' else {})
    write_json(source / 'review-case.json', case)
    monkeypatch.setattr(rv, 'replay_case', lambda c: True)
    monkeypatch.setattr(rv, '_valid_battle_budget', lambda e: True)
    info = ms.capped(source, saved, 110 if issue == 'game' else 80, 10000 if issue == 'time' else 2100)
    assert bool(info) == (issue == 'ok')
    if info:
        assert info['settlement_only'] and info['attempt'] == 2


def test_duplicate_claim_and_owner_change_never_repeat_input(monkeypatch, tmp_path):
    from scripts.ops import mirror_stop as ms

    clicks = []
    auto = SimpleNamespace(mouse_click_settled=lambda *point: clicks.append(point) or True, sleep=lambda t: None)
    c = ms.Settlement(auto, tmp_path, ":2", 1., SimpleNamespace(mark_progress=lambda *a, **kw: None))
    monkeypatch.setattr(c, "check", lambda: None)
    c.send("offer", (1723, 1090))
    with pytest.raises(ms.rc.RecoveryDenied):
        c.send("offer", (1723, 1090))
    monkeypatch.setattr(c, "check", lambda: (_ for _ in ()).throw(ms.rc.RecoveryDenied()))
    with pytest.raises(ms.rc.RecoveryDenied):
        c.send("pay", (1562, 987))
    assert clicks == [(1723, 1090)]


def test_playback_rechecks_scene_before_reentry(monkeypatch, tmp_path):
    from PIL import Image

    from module.expert import extreme_battle as eb
    from scripts.ops import inspect_screen as ip
    from scripts.ops import mirror_stop as ms
    from scripts.ops.mirror_state import write_json

    write_json(tmp_path / 'cycle_summary.json', dict(outcome="stuck_battle_timeout"))
    current = dict(scene='unknown')
    info = dict(last_scene="extreme_battle", mode="endless_15f", started_at=40)
    fresh = dict(scene="battle", wave_hint="WAVE 1/2")
    animation = iter([True, True, False, False])
    monkeypatch.setattr(ip, "_capture_live_image", lambda *a, **kw: (Image.new("RGB", (64, 36)), None))
    monkeypatch.setattr(ms, "_managed_probe_display", lambda: ":2")
    monkeypatch.setattr(ms.time, "sleep", lambda t: None)
    monkeypatch.setattr(ms.rc, "current_game_start", lambda: 30)
    monkeypatch.setattr(ms.rc, "inspect_screen", lambda **kw: (fresh, 0))
    monkeypatch.setattr(ms.rc, "check_screen", lambda x: None)
    monkeypatch.setattr(eb, "_playback_without_bar", lambda f, s: next(animation))
    assert ms.after_playback(info, current, ":2", tmp_path) is fresh
    fresh["scene"] = "unknown"
    with pytest.raises(ms.rc.RecoveryDenied):
        ms.after_playback(info, current, ":2", tmp_path)


@pytest.mark.parametrize("case", ["ok", "paused", "changed", "busy", "game", "preflight", "lost_owner", "no_cap"])
def test_exhausted_dispatch_can_only_request_a_settlement_child(tmp_path, monkeypatch, case):
    from scripts.ops import mirror_loop as loop
    from scripts.ops import mirror_stop as ms

    root = tmp_path / "mirror_loop"
    state = dict(phase="STALLED", run_dir=str(root / "run_20261222_073037"), previous_issue="stuck_battle_timeout:F15",
                 wait_reason="同一层续局次数已达上限")
    data = dict(outcome="stuck_battle_timeout", max_floor=15)
    if case == "no_cap":
        state["wait_reason"] = "用户暂停"
    if case == "paused":
        state["phase"] = "PAUSED"
    monkeypatch.setattr(loop, "LOOP_DIR", root)
    monkeypatch.setattr(loop, "load_state", lambda: dict(state, phase="PAUSED") if case == "changed" else dict(state))
    monkeypatch.setattr(loop, "latest_summary", lambda s: data)
    monkeypatch.setattr(loop, "_farm_unit_active", lambda: case == "busy")
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: True)
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda games: case != "game")
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([55] if case == "lost_owner" else [], [42]))
    monkeypatch.setattr("scripts.ops.inspect_screen._managed_probe_display", lambda: ":2")
    monkeypatch.setattr(ms, "ready", lambda *a: case != "preflight")
    calls = []
    monkeypatch.setattr(loop, "_launch_runner", lambda s, **kw: calls.append((s["recover_from"], kw)) or True)
    assert loop._close_exhausted_battle(state, 100, data, [42]) is (case == "ok")
    assert calls == ([(state["run_dir"], {"settle_only": True})] if case == "ok" else [])


def test_paid_loss_handoff_rejects_plain_summary_and_changed_entrance(monkeypatch):
    from scripts.ops import mirror_recovery as rc

    summary = dict(mode="endless_15f", team=3, outcome="hopeless_settled", entry_starlight=1277,
                   starlight_after=590, modules_before=81, modules_after=76)
    monkeypatch.setattr(rc, "check_screen", lambda _: None)
    monkeypatch.setattr(rc, "empty_menu_value", lambda screen, **kw: screen["stars"])
    monkeypatch.setattr(rc, "current_game_start", lambda: 70)
    assert not rc.loss_candidate(summary)
    verified = rc._SettledLoss(summary, 70)
    assert rc.check_empty_entrance(verified, {"stars": 590}) == 590
    with pytest.raises(rc.RecoveryDenied):
        rc.check_empty_entrance(verified, {"stars": 591})
    with pytest.raises(rc.RecoveryDenied):
        rc.check_empty_entrance(dict(verified), {"stars": 590})
    verified["modules_after"] = 82
    assert not rc.loss_candidate(verified)


@pytest.mark.parametrize("case", ["ok", "cancel", "no_mvp", "duplicates", "no_damage", "wrong_location", "low"])
def test_mvp_interstitial_is_not_a_claim_or_a_generic_confirmation(case):
    from scripts.ops.mirror_stop import control

    words = [token("优秀员工", 196, 256), token("战斗胜利", 2126, 266),
             token("累计造成伤害", 188, 329), token("确认", 2295, 1141)]
    if case == "cancel":
        words.append(token("取消", 980, 960))
    if case == "no_mvp":
        words.pop(0)
    if case == "duplicates":
        words.append(words[-1])
    if case == "no_damage":
        words.pop(2)
    if case == "wrong_location":
        words[-1]["cx"] = 1300
    if case == "low":
        words[-1]["score"] = .8
    assert bool(control("mvp", words, 15)) == (case == "ok")
    for k in ("offer", "pay", "received", "summary", "end"):
        assert not control(k, words, 15)


def test_resume_after_exit_never_sends_abandon_twice(tmp_path, monkeypatch):
    import json

    from scripts.ops import mirror_stop as ms
    from scripts.ops.mirror_state import write_json

    origin = tmp_path / "run_20261222_090437"
    origin.mkdir()
    (origin / "stop_actions.json").write_text(json.dumps(list(ms._EXIT)))
    assert ms._actions(origin) == list(ms._EXIT)
    write_json(origin / "stop_actions.json", dict(actions=list(ms._EXIT)))
    assert ms._actions(origin) == list(ms._EXIT)
    proof = ls.Collapse((2, 2, 18), 137943, "古老海洋的黑之丝", 3)
    c = ms.Settlement(None, tmp_path, ":2", 20, None)
    c.prior = (origin, proof)
    c.history = list(ms._EXIT)
    sent = []

    def advance(*steps):
        sent.append(steps[0])
        return steps[0]

    monkeypatch.setattr(c, "advance", advance)
    monkeypatch.setattr(c, "check", lambda: None)
    ret = c.finish(ls.HopelessSettle(15, proof), 1277)
    assert ret["exit_run"] == origin.name
    assert sent == ["mvp", "summary", "offer", "pay", "received", "lobby"]
