"""A cycle cutoff can leave the squad on the final route rather than in the entrance."""
import os
import time

import numpy as np
import pytest
from PIL import Image

from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_endurance import final_fights, previous_segment
from scripts.ops.mirror_state import read_json, write_json


def test_final_map_is_not_an_entrance(monkeypatch, tmp_path):
    from scripts.ops import mirror_boss_map

    calls = []
    monkeypatch.setattr(mirror_boss_map, "verify", lambda *args: calls.append(args))
    monkeypatch.setattr(recovery, "check_save", lambda *a, **kw: pytest.fail("tried to enter the save twice"))
    screen = dict(scene="mirror_map", floor_hint=15, ocr_items=[dict(text="正在探索第15层")])
    assert recovery.verify_in_place_menu(tmp_path, tmp_path, {}, screen, read_resources=None, display=":2")
    assert len(calls) == 1


@pytest.mark.parametrize("fault", ["ok", "no_denial", "changed_game", "another", "paid", "no_map", "active", "late",
                                    "wrong_team", "different_pack", "shop", "floor", "currency", "modal", "portrait",
                                    "node", "same_frame", "replaced", "unrelated", "receipt", "other_display", "menu"])
def test_final_map_requires_original_run_and_matching_live_frames(monkeypatch, tmp_path, fault):
    from scripts.ops import mirror_boss_map as m

    loop = tmp_path / "mirror_loop"
    src, deny, out = [loop / ("run_20261228_" + s) for s in ("153941", "191218", "195500")]
    src.mkdir(parents=True)
    out.mkdir()
    now = time.time()
    stamp = now - (8000 if fault == "late" else 2400)
    marker = [1, 1, 3]
    info = dict(mode="endless_15f", preset="full_3", team=3, floor=15, modules_before=66,
                entry_starlight=1146, attempt=1, last_scene="extreme_battle", last_wave_turn=marker,
                cycle_playback=True, confirmed_pack="去海边激蟹", source=src.name,
                started_at=stamp-12600, last_progress_at=stamp-44, interrupted_at=stamp)
    beat = dict(floor=15, scene="extreme_battle", started_at=info["started_at"], last_progress_at=stamp-44,
                modules_before=66, progress_seq=394, battle=dict(last_wave_turn=marker))
    row = dict(floor=15, shops=[dict(exit=1861, returned=fault != "shop", unattributed_delta=0)],
               last_route=dict(path=["boss"], enter_clicked=True, map_alive=12))
    saved = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge", "tremor"],
                 starlight_preset="full_3", start_floor=0, max_floor=15, entry_starlight=1146, opening_cost=930,
                 noir_faust="10216" if fault == "wrong_team" else "10212", noir_dyehouse=True,
                 modules_before=66, modules_after=61 if fault == "paid" else None, outcome="timeout",
                 interrupted_at=stamp, last_map_starlight=316, floor_decisions=[row],
                 battle_events=[dict(floor=15, last_wave_turn=marker, interrupted_by="cycle_timeout")])
    write_json(src / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", beat)
    write_json(src / "cycle_summary.json", saved)
    before = src / "unverified_after.png"
    pixels = np.random.default_rng(6).integers(0, 255, (1440, 2560), dtype=np.uint8)
    Image.fromarray(pixels).save(before, compress_level=0)
    os.utime(before, (stamp+12,)*2)
    if fault == "no_map":
        before.unlink()
    if fault == "receipt":
        (src / "verified_reward.png").touch()
    if fault != "no_denial":
        write_json(deny / "cycle_summary.json", dict(mode="endless_15f", team=3, outcome="recovery_denied",
                   error_detail="无法核实同一困难镜牢存档" if fault != "unrelated" else "other", timestamp="stamp"))
        if fault == "another":
            (deny / "last_progress.json").touch()
    monkeypatch.setattr(recovery, "checkpoint", lambda *a: dict(info))
    monkeypatch.setattr(recovery, "current_game_start", lambda **kw: stamp - (1 if fault == "changed_game" else 12800))
    monkeypatch.setattr(recovery.managed_display, "matches", lambda display: display == ":2")
    monkeypatch.setattr(m, "compact_decisions", lambda p: [row])
    monkeypatch.setattr(m, "_counters", lambda *args: None)
    def page():
        fields = [("正在探索第15层", 293, 211), ("去·海·边·激·蟹", 172, 269),
                  ("316", 2066, 94), ("1861", 2248, 94)]
        return dict(source="live_display", display_alive=True, display=":2", scene="mirror_map", floor_hint=15,
                    image_size=[2560, 1440], danger_flags=[], processes=dict(ops_runners=[], limbus=[dict(pid=7)]),
                    ocr_items=[dict(text=t, cx=x, cy=y, score=.99) for t,x,y in fields])
    shots = []
    def capture(*, save_path=None, image_path=None, **kwargs):
        data = page()
        data["ocr_items"][2]["score"] = .8842
        if image_path:
            return dict(data, source="offline_image"), 0
        shots.append(save_path)
        b = pixels.copy()
        if len(shots) == 2:
            if fault != "same_frame":
                b[450, 2200] ^= 255
            if fault == "portrait":
                b[1270:1360, 380:471] = 0
            if fault == "node":
                b[610:720, 790:1080] = 0
            if fault == "floor":
                data["floor_hint"] = 14
            if fault == "active":
                data["processes"]["ops_runners"] = [dict(pid=1)]
            if fault == "currency":
                data["ocr_items"][3]["text"] = "1862"
            if fault == "different_pack":
                data["ocr_items"][1]["text"] = "其他"
            if fault == "menu":
                data["ocr_items"].append(dict(text="探索状态", cx=1860, cy=310, score=1))
            if fault == "modal":
                data["danger_flags"] = ["unknown"]
            if fault == "replaced":
                write_json(tmp_path / "latest_progress.json", dict(beat, floor=1))
            if fault == "other_display":
                data["display"] = ":3"
        Image.fromarray(b).save(save_path, compress_level=0)
        return dict(data, saved_path=str(save_path)), 0

    monkeypatch.setattr(recovery, "inspect_screen", capture)
    test = dict(info)
    if fault not in ("ok", "no_denial"):
        with pytest.raises(recovery.RecoveryDenied):
            m.verify(src, out, test, page(), ":2")
        assert not (out / "recovery.json").exists()
        return
    m.verify(src, out, test, page(), ":2")
    assert test == read_json(out / "recovery.json")
    assert test["resumed_scene"] == "mirror_map" and test["boss_map"] and test["landing_modules"] == 66
    assert len(set(shots)) == 2 and not test.get("infinity_menu")
    after = dict(saved, recovery=test, advisor_source=src.name, start_floor=15, opening_cost=0,
                 battle_events=[dict(floor=15, clash_observations=[dict(marker=[1,1,1], attempt=0)])])
    assert previous_segment(out, after) == src
    assert final_fights([saved, after])[-1]["map_replay"] is True


@pytest.mark.parametrize("case", ["ok", "low", "different", "extra", "blank"])
def test_final_map_counters_need_independent_upscaled_reads(tmp_path, monkeypatch, case):
    from scripts.ops import inspect_screen
    from scripts.ops import mirror_boss_map as m

    path = tmp_path / "map.png"
    Image.new("L", (2560, 1440)).save(path)

    def read(image, quiet):
        if image.size == (330, 231):
            return [dict(text="1861", score=.998)]
        assert image.size == (336, 228)
        return [dict(text="318" if case == "different" else "316", score=.91 if case == "low" else .999)] * (
            0 if case == "blank" else 2 if case == "extra" else 1)

    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", read)
    if case == "ok":
        m._counters(path, 316, 1861)
    else:
        with pytest.raises(recovery.RecoveryDenied):
            m._counters(path, 316, 1861)


@pytest.mark.parametrize("case", ["ok", "other", "dim", "labels", "post"])
def test_six_slots_four_survivors_do_not_clip_the_battle_controls(monkeypatch, case):
    from module.expert import extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), np.uint8)
    x, gold = 1762, (106, 198, 251)
    frame[1035:1105, x-86:x+94] = (23, 110, 248)
    if case != "dim":
        frame[1105:1145, x-31:x+31] = gold
    for y in (1090, 1170):
        if case != "labels" or y == 1090:
            frame[y-5:y+5, x+127:x+225] = gold
    monkeypatch.setattr(eb, "_fielded_bar", lambda _: {"post": None, "other": (6, 6)}.get(case, (4, 6)))
    if case != "ok":
        assert eb._compact_lit_gear(frame, 1.) is None
        return
    assert eb._detect_orange_gear_center(frame, 1.) == (1762, 1121)
    monkeypatch.setattr(eb, "_default_ocr_text", lambda roi: "胜率 伤害" if roi.shape[1] >= 390 else "率 害")
    assert eb._wheel_board_visible(frame, 1., drawer_checked=True)


@pytest.mark.parametrize("case", ["ok", "another", "different", "entered", "stale", "payment", "prior", "exhausted",
                                  "changed", "rewind", "same", "missing", "modal"])
def test_return_to_final_crab_requires_the_same_six_slots(tmp_path, monkeypatch, case):
    import cv2

    from scripts.ops import mirror_stalled_board as board
    from scripts.ops.run_mirror_cycle import _same_fight_budget

    p = tmp_path / "run_20261228_195658"
    out = tmp_path / "run_20261228_203010"
    p.mkdir()
    out.mkdir()
    now = time.time()
    stop = now - (9000 if case == "stale" else 90)
    shots = [p / f"stuck_oscillation_f15_{int(stop-t)}.jpg" for t in (180, 2)]
    for i, path in enumerate(shots):
        cv2.imwrite(str(path), np.full((8, 8, 3), i, np.uint8))
        os.utime(path, (stop-180+i*178,)*2)
    if case == "missing":
        shots[0].unlink()
    if case == "another":
        (tmp_path / "run_20261228_201101").mkdir()
    marker = [1, 1, 7]
    clash = dict(marker=marker, fielded=4, slots=6, wheel_hold="unresolved", key=False, departed=False)
    first = dict(floor=15, stalled=True, last_wave_turn=marker, battle_restarts=0, deadline_reached=False,
                 verified_advances=3, progress_updates=15, clash_observations=[clash], hard_limit_remaining_sec=312.41)
    second = dict(first, verified_advances=0, progress_updates=0, hard_limit_remaining_sec=1624.12,
                  last_wave_turn=[1, 1, 6] if case == "rewind" else marker,
                  clash_observations=[dict(clash, key=case == "entered")])
    prior = dict(floor=15, source="run_20261228_153941", attempt=2 if case == "exhausted" else 1,
                 team=3, boss_map=True, confirmed_pack="去海边激蟹", cycle_playback=True, resumed_scene="mirror_map",
                 modules_before=66, entry_starlight=1146)
    s = dict(mode="endless_15f", team=3, formation_number=3, starlight_preset="full_3", outcome="stuck_repeated_battle",
             gift_systems=["charge", "tremor"], noir_dyehouse=True, noir_faust="10212", start_floor=15, opening_cost=0,
             modules_before=66, modules_after=61 if case == "payment" else None, entry_starlight=1146,
             telemetry=dict(defeats=0, hopeless_aborts=0), max_floor=15, recovery=prior, advisor_source=prior["source"],
             battle_events=[first, dict(second, recent_wave_turns=[marker])])
    h = dict(scene="extreme_battle", started_at=stop-1700, last_progress_at=stop-179, floor=15, progress_seq=19,
             modules_before=66)
    write_json(p / "last_progress.json", h)
    write_json(p / "recovery.json", dict(prior, team=2 if case == "prior" else 3))
    write_json(p / "cycle_summary.json", s)
    write_json(p / "handoff_packet.json", dict(outcome=s["outcome"], max_floor=15, timestamp=stop,
               last_progress=h, forensic_image_path=str(shots[1]), last_battle=second))
    monkeypatch.setattr(recovery, "current_game_start", lambda **kw: stop-2500)
    monkeypatch.setattr(recovery.managed_display, "matches", lambda d: d == ":2")
    monkeypatch.setattr(board, "crab_six", lambda f, turn, **kw: case != "different")
    monkeypatch.setattr(board, "matches_six", lambda ref, f: case != "changed" or f[0, 0, 0] < 3)
    if case in ("different", "entered", "stale", "payment", "prior", "exhausted", "rewind", "missing"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(p, "endless_15f", 3, "full_3")
        return
    info = recovery.checkpoint(p, "endless_15f", 3, "full_3")
    assert info["crab_six"] and info["attempt"] == 2 and info["confirmed_pack"] == "去海边激蟹"
    assert info["last_wave_turn"] == marker
    reads = []
    def capture(*, save_path, **kw):
        reads.append(save_path)
        v = 2 if case == "same" else 1+len(reads)
        cv2.imwrite(str(save_path), np.full((8, 8, 3), v, np.uint8))
        return dict(scene="battle", source="live_display", display=":2", display_alive=True, saved_path=str(save_path),
                    ocr_items=[dict(text=t) for t in ("START", "胜率", "伤害", "帝王废料蟹")],
                    danger_flags=["modal"] if case == "modal" else [], processes=dict(ops_runners=[], limbus=[{}])), 0
    monkeypatch.setattr(recovery, "inspect_screen", capture)
    if case == "modal":
        with pytest.raises(recovery.RecoveryDenied):
            recovery.verify_short_board(p, out, info, ":2")
        return
    assert recovery.verify_short_board(p, out, info, ":2") == (case == "ok")
    if case == "ok":
        assert len(set(reads)) == 2 and _same_fight_budget(dict(info, resumed_scene="battle"), s) == 1624.12


@pytest.mark.parametrize("fault", ["movement", "changed_hp", "different_boss", "portrait", "far"])
def test_moving_boss_requires_health_and_title_to_move_together(fault):
    from scripts.ops.mirror_stalled_board import matches_six

    old = np.random.default_rng(18).integers(0, 255, (1440, 2560, 3), np.uint8)
    fresh = old.copy()
    delta = 39 if fault == "far" else 8
    fresh[567:661, 1660+delta:1850+delta] = old[566:660, 1660:1850]
    if fault == "changed_hp":
        fresh[570:611, 1670:1770] = 0
    if fault == "different_boss":
        fresh[617:660, 1664:1850] = 0
    if fault == "portrait":
        fresh[1264:1404, 725:855] = 0
    assert matches_six(old, fresh) == (fault == "movement")


def test_fourteenth_open_map_never_enters_the_save_menu(monkeypatch, tmp_path):
    from scripts.ops import mirror_boss_map as boss

    calls = []
    monkeypatch.setattr(boss, "verify", lambda *args: calls.append(args))
    monkeypatch.setattr(recovery, "check_save", lambda *a, **kw: pytest.fail("menu input"))
    live = dict(scene="mirror_map", floor_hint=14, ocr_items=[dict(text="正在探索第14层")])
    assert recovery.verify_in_place_menu(tmp_path, tmp_path, dict(floor=14), live, read_resources=None, display=":2")
    assert len(calls) == 1


@pytest.mark.parametrize("fault", ["ok", "menu", "starlight", "floor", "wrong", "hidden", "popup", "weak", "different"])
def test_fourteen_requires_the_exact_map_header_not_a_keyword(fault):
    from scripts.ops import mirror_boss_map as m

    items = [
        dict(text=t, cx=x, cy=y, score=z)
        for t, x, y, z in [
            ("正在探索第14层", 294, 210, 0.99),
            ("永劫的咖锁", 157, 269, 0.842),
            ("521", 2083, 94, 0.999),
            ("970", 2255, 93, 0.999),
        ]
    ]
    if fault == "starlight":
        items[2]["text"] = "520"
    if fault == "floor":
        items[0]["text"] = "正在探索第15层"
    if fault == "menu":
        items.append(dict(text="探索状态", cx=1750, cy=204, score=0.99))
    if fault == "popup":
        items.append(dict(text="是否放弃", cx=1150, cy=640, score=0.99))
    if fault == "wrong":
        items[1]["text"] = "永劫"
    if fault == "hidden":
        items.pop(1)
    if fault == "weak":
        items[1]["score"] = 0.56
    if fault == "different":
        items[1]["text"] = "去海边激蟹"
    sc = dict(scene="mirror_map", floor_hint=14, image_size=[2560, 1440], ocr_items=items)
    if fault == "ok":
        m._fields(sc, 521, 970, floor=14)
    else:
        with pytest.raises(recovery.RecoveryDenied):
            m._fields(sc, 521, 970, floor=14)


def test_f14_glowing_title_requires_identical_lettering_and_unchanged_team():
    from scripts.ops import mirror_boss_map as boss

    a = np.random.default_rng(42).integers(18, 108, (1440, 2560), dtype=np.uint8)
    b = a.copy()
    roi = b[240:292, 80:278]
    roi[:] = roi * 2 + 17
    boss._match(a, b, floor=14)
    with pytest.raises(recovery.RecoveryDenied):
        boss._match(a, b, floor=15)
    for region in (roi[:, 50:65], b[1270:1360, 387:473], roi):
        old = region.copy()
        region[:] = 120
        with pytest.raises(recovery.RecoveryDenied):
            boss._match(a, b, floor=14)
        region[:] = old


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "light",
        "mismatch",
        "receipt",
        "second",
        "wrong_source",
        "stale_frame",
        "same_version",
        "stop",
        "wrong",
        "changed",
        "busy",
        "owner",
        "moved",
        "later",
        "unfixed",
        "already",
        "time",
        "no_menu",
        "manual",
        "failed",
    ],
)
def test_only_one_repaired_map_recheck_is_issued_after_no_input(monkeypatch, tmp_path, fault):
    from scripts.ops import daily_schedule, inspect_screen
    from scripts.ops import mirror_boss_map as boss
    from scripts.ops import mirror_input_guard as guard
    from scripts.ops import mirror_loop as loop
    from scripts.ops import mirror_repair as repair

    src = tmp_path / "run_20261230_203044"
    denied = tmp_path / "run_20261231_000508"
    old = "1" * 40
    reason = "无法核实同一困难镜牢存档"
    state = dict(
        phase="STALLED",
        run_dir=str(denied),
        previous_issue="recovery_denied:F0",
        infra_strikes=2,
        commit_at_launch=old,
        wait_reason=reason,
    )
    if fault == "stop":
        state["user_stop"] = True
    if fault == "wrong":
        state["infra_strikes"] = 3
    if fault == "manual":
        state["request_id"] = "operator"
    write_json(src / "cycle_summary.json", dict(outcome="timeout", max_floor=14, battle_events=[]))
    write_json(src / "cycle_review.json", dict(run=src.name, outcome="timeout"))
    write_json(
        src / "review-case.json",
        dict(
            run=src.name,
            issue="timeout:F14",
            max_floor=14,
            expected="STARTING",
            resume_checked=True,
            commit=old,
            prior_strikes=0,
            battles=[],
        ),
    )
    write_json(
        denied / "cycle_summary.json",
        dict(mode="endless_15f", team=3, timestamp="x", outcome="recovery_denied", error_detail=reason),
    )
    write_json(
        denied / "review-case.json",
        dict(
            run=denied.name,
            issue=state["previous_issue"],
            detail=reason,
            expected="STALLED",
            previous_issue="timeout:F14",
            commit=old,
            prior_strikes=1,
        ),
    )
    if fault == "already":
        (denied / "recovery.json").touch()
    chain = [src, denied]
    if fault in ("light", "mismatch", "receipt", "second", "wrong_source", "stale_frame", "same_version"):
        denied = tmp_path / "run_20261231_001734"
        chain.append(denied)
        version = old if fault == "same_version" else "3" * 40
        reason = "未核实原局高层首领路线、余额或队伍"
        state.update(run_dir=str(denied), wait_reason=reason, commit_at_launch=version, infra_strikes=3,
                     local_recovery=dict(source="another" if fault == "wrong_source" else src.name,
                                         target=denied.name, kind="boss_map", floor=14, attempt=1,
                                         previous=old, verified_version=version, result="requested"))
        shot = denied / "recover_boss_map_1.png"
        denied.mkdir()
        shot.touch()
        if fault == "stale_frame":
            os.utime(shot, (1, 1))
        if fault in ("second", "receipt"):
            (denied / ("recover_boss_map_2.png" if fault == "second" else "recovery.json")).touch()
        write_json(denied / "cycle_summary.json", dict(mode="endless_15f", team=3, timestamp="x",
                   outcome="recovery_denied", error_detail=reason))
        write_json(denied / "cycle_review.json", dict(run=denied.name, outcome="recovery_denied", team=3))
        write_json(denied / "review-case.json", dict(
            run=denied.name, issue=state["previous_issue"], detail=reason, expected="STALLED",
            previous_issue="timeout:F14" if fault=="mismatch" else state["previous_issue"],
            commit=version, prior_strikes=2))
        if fault == "light":
            assert boss._adjacent(src, tmp_path / "run_20261231_002000")
    strikes = state["infra_strikes"]
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    loop.save_state(state)
    monkeypatch.setattr(loop, "log", lambda _: None)
    monkeypatch.setattr(loop.review, "replay_case", lambda x: True)
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: True)
    monkeypatch.setattr(loop, "_farm_unit_active", lambda: False)
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda g: g == [99])
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([22] if fault == "busy" else [], [99]))
    monkeypatch.setattr(inspect_screen, "_managed_probe_display", lambda: ":2")
    monkeypatch.setattr(daily_schedule, "RUNNER", tmp_path / "run.lock")
    monkeypatch.setattr(guard, "idle", lambda d: fault != "owner")
    monkeypatch.setattr(repair, "_files", lambda *a: chain)
    monkeypatch.setattr(boss, "_route_fix", lambda *a: None if fault == "unfixed" else "2" * 40)
    monkeypatch.setattr(recovery, "checkpoint", lambda *a: dict(source=src.name, floor=14, attempt=1))
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: ({}, int(fault == "no_menu")))

    def verify(*a, refused):
        assert refused == denied
        if fault == "changed":
            loop.save_state(dict(state, phase="PAUSED"))
        if fault == "later":
            monkeypatch.setattr(repair, "_files", lambda *a: [src, denied, tmp_path / "another"])
        if fault == "time":
            raise recovery.RecoveryDenied("expired")
        return fault != "moved"

    monkeypatch.setattr(boss, "verify", verify)
    launched = []

    def launch(s):
        if fault == "failed":
            return False
        launched.append(s["recover_from"])
        s.update(phase="RUNNING", run_dir=str(tmp_path / "run_20261231_002000"))
        return True

    monkeypatch.setattr(loop, "_launch_runner", launch)
    assert boss.retry_map(loop, state, [99]) is (fault in ("ok", "light"))
    if fault in ("ok", "light"):
        assert launched == [str(src)] and not boss.retry_map(loop, state, [99])
        assert state["local_recovery"]["result"] == "requested" and state["local_recovery"]["attempt"] == 1
    else:
        assert not launched and "recover_from" not in state
    assert state["infra_strikes"] == strikes
