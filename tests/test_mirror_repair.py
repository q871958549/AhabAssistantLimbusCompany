"""One verified recovery after a change; a repeated submission alone is never progress."""

from __future__ import annotations

import pytest

from scripts.ops import mirror_recovery as rc
from scripts.ops import mirror_repair as repair
from scripts.ops.mirror_state import read_json, write_json


def _archive(tmp_path, monkeypatch, *, push=False):
    parent = tmp_path / ("mirror_loop" if push else "ops")
    prefix = "run" if push else "farm"
    paths = [parent / f"{prefix}_20260101_01000{i}" for i in range(3)]
    mode, team, preset, floor, scene, stars = (
        ("endless_15f", 3, "full_3", 12, "extreme_battle", 1300)
        if push
        else ("farm_hard", 2, "value", 3, "battle", 620)
    )
    monkeypatch.setattr(repair, "STATE", tmp_path / "private")
    monkeypatch.setattr(repair, "OPS", tmp_path if push else parent)
    monkeypatch.setattr(repair, "game_start", lambda: 950.0)
    monkeypatch.setattr(repair, "now", lambda: 1600.0)
    for i, folder in enumerate(paths):
        marker = [1, 1, 4 if push and i == 2 else 3]
        n = int(marker[-1] == 4)
        event = dict(
            floor=floor,
            last_wave_turn=marker,
            verified_advances=n,
            attempt_advances=n,
            last_restart_from=None,
            battle_restarts=0,
            deadline_reached=True,
            deadline_kind="stage_timeout",
            hard_limit_remaining_sec=1700.0,
            last_advance_age_sec=10.0 if n else None,
            stalled=True,
            exit_scene=None,
            fallback_recovered=False,
            recent_wave_turns=[[1, 1, 3], marker] if n else [marker],
        )
        started = 1000.0 + i * 140
        beat = dict(
            scene=scene,
            floor=floor,
            modules_before=64,
            started_at=started,
            last_progress_at=started + 20,
            battle=dict(last_wave_turn=marker, verified_advances=n, battle_restarts=0),
        )
        s = dict(
            mode=mode,
            team=team,
            formation_number=team,
            starlight_preset=preset,
            max_floor=floor,
            gift_systems=["charge", "tremor"] if push else ["bleed", "charge"],
            entry_starlight=stars,
            modules_before=64,
            modules_after=None,
            interrupted_at=started + 80,
            outcome="stuck_battle_timeout",
            battle_events=[event],
            owned_gifts=["采血包"],
            trial_ledger={"offense_level": 3},
            opening_cost=0 if i else (930 if push else 30),
            start_floor=floor if i else 0,
        )
        if i:
            prior = paths[i - 1]
            rec = rc.checkpoint(prior, mode, team, preset)
            rec.update(confirmed_at=started - 2, resumed_scene="battle", verified_hud=["WAVE 1/1", 3])
            write_json(folder / "recovery.json", rec)
            s.update(recovery=rec, advisor_source=prior.name)
        write_json(folder / "cycle_summary.json", s)
        write_json(folder / "last_progress.json", beat)
    return paths


@pytest.mark.parametrize(
    "issue",
    [
        "ok",
        "no_advance",
        "click_only",
        "hard_limit",
        "restart",
        "changed_game",
        "unverified",
        "expired",
        "duplicate",
        "receipt",
        "other_source",
        "earlier",
        "paid",
        "low",
        "stale_hud",
        "wrong_floor",
        "missing_source",
        "wrong_team",
        "no_gifts",
        "partial",
    ],
)
def test_verified_turn_does_not_create_a_general_third_attempt(tmp_path, monkeypatch, issue):
    paths = _archive(tmp_path, monkeypatch, push=True)
    folder = paths[-1]
    s, h = (read_json(folder / name) for name in ("cycle_summary.json", "last_progress.json"))
    battle = s["battle_events"][0]
    if issue == "no_advance":
        battle["verified_advances"] = h["battle"]["verified_advances"] = 0
    if issue == "click_only":
        battle["progress_updates"] = 20
        battle["last_wave_turn"] = h["battle"]["last_wave_turn"] = [1, 1, 3]
    if issue == "hard_limit":
        battle.update(deadline_kind="hard_limit", hard_limit_remaining_sec=0.0)
    if issue == "restart":
        battle["battle_restarts"] = 1
    if issue == "changed_game":
        monkeypatch.setattr(repair, "game_start", lambda: 1450.0)
    if issue == "unverified":
        battle["unconfirmed_wave_turn"] = [1, 1, 5]
    if issue == "expired":
        monkeypatch.setattr(repair, "now", lambda: 5200.0)
    if issue == "receipt":
        s["recovery"]["source"] = "other"
    if issue == "other_source":
        s["advisor_source"] = "other"
    if issue == "earlier":
        battle["last_wave_turn"] = h["battle"]["last_wave_turn"] = [1, 1, 2]
    if issue == "paid":
        s["modules_after"] = 64
    if issue == "low":
        s["modules_before"] = h["modules_before"] = 19
    if issue == "stale_hud":
        h["battle"]["last_wave_turn"] = [1, 1, 3]
    if issue == "wrong_floor":
        battle["floor"] = 11
    if issue == "missing_source":
        (paths[1] / "cycle_summary.json").unlink()
    if issue == "wrong_team":
        s["formation_number"] = 1
    if issue == "no_gifts":
        s.pop("owned_gifts")
    if issue == "partial":
        battle["interrupted_by"] = "cycle_timeout"
    write_json(folder / "cycle_summary.json", s)
    write_json(folder / "last_progress.json", h)

    def check():
        return rc.checkpoint(folder, "endless_15f", 3, "full_3")

    assert rc.MAX_SAME_FLOOR == 2
    if issue in ("ok", "duplicate"):
        info = check()
        assert info["attempt"] == 3 and info["repair"]["kind"] == "turn_advanced"
        assert check() == info
        if issue == "duplicate":
            target = folder.parent / "run_20260101_010003"
            target.mkdir()
            repair.claim(folder, target, info)
            with pytest.raises(rc.RecoveryDenied):
                repair.claim(folder, target, info)
            with pytest.raises(rc.RecoveryDenied):
                check()
    else:
        with pytest.raises(rc.RecoveryDenied):
            check()


def test_unchanged_doll_cannot_claim_repair_from_relaunch_alone(tmp_path, monkeypatch):
    source = _archive(tmp_path, monkeypatch)[-1]
    monkeypatch.setattr(repair, "game_start", lambda: 1450.0)
    with pytest.raises(rc.RecoveryDenied):
        rc.checkpoint(source, "farm_hard", 2, "value")


def _screen(tokens, scene="mirror_map"):
    return dict(
        scene=scene,
        display=":2",
        display_alive=True,
        source="live_display",
        danger_flags=[],
        image_size=[2560, 1440],
        floor_hint=3,
        processes={"ops_runners": [], "limbus": [{}]},
        ocr_items=[dict(text=t, cx=x, cy=y, score=0.98) for t, x, y in tokens],
    )


@pytest.mark.parametrize("issue", ["ok", "other", "stars", "team", "low", "extra", "normal", "popup", "fee"])
def test_repaired_save_requires_named_pack_and_two_matching_frames(issue):
    words = [
        ("620", 2317, 229),
        ("西西弗之镜第3层", 2215, 316),
        ("破坏性外力[HARD]", 2102, 400),
        ("探索状态", 1850, 320),
        ("进入", 2217, 990),
    ]
    info = dict(
        floor=3,
        team=2,
        entry_starlight=620,
        mode="farm_hard",
        preset="value",
        landing_modules=76,
        repair={"kind": "relogged_doll", "pack": "破坏性外力", "team": 2},
    )
    if issue == "other":
        words[2] = ("其他[HARD]", 2102, 400)
    if issue == "stars":
        words[0] = ("621", 2317, 229)
    if issue == "team":
        info["team"] = 1
    if issue == "low":
        info["landing_modules"] = 19
    if issue == "extra":
        words.append(words[2])
    if issue == "normal":
        words[2] = ("破坏性外力[NORMAL]", 2102, 400)
    if issue == "popup":
        words.append(("确认", 1300, 950))
    if issue == "fee":
        words.append(("购买", 1240, 820))
    if issue == "ok":
        assert repair.verify_menu(info, _screen(words), dialog=False) is None
    else:
        with pytest.raises(rc.RecoveryDenied):
            repair.verify_menu(info, _screen(words), dialog=False)


def test_coordinator_keeps_the_strike_count_and_only_accepts_a_verified_change(tmp_path, monkeypatch):
    from scripts.ops import mirror_review as review

    folder = _archive(tmp_path, monkeypatch, push=True)[-1]
    s = read_json(folder / "cycle_summary.json")
    s["resume_checked"] = True
    assert review.recovery_action(s, None, 2) == "STALLED"
    s["recovery_change"] = rc.checkpoint(folder, "endless_15f", 3, "full_3")["repair"]
    assert review.recovery_action(s, None, 2) == "STARTING"
    assert review.recovery_action(s, None, 3) == "STALLED"
    monkeypatch.setattr(review, "review_cycle", lambda *args, **kw: None)
    review.save_case(folder, s, "fix", None, 2)
    case = read_json(folder / "review-case.json")
    assert review.replay_case(case) and case["prior_strikes"] == 2
    case["battles"][0]["verified_advances"] = 0
    assert not review.replay_case(case)


@pytest.mark.parametrize("issue", ["ok", "later", "stopped", "wrong", "expired", "no_header", "different", "modal"])
def test_progress_needs_two_rechecked_huds_before_reserving_one_landing(tmp_path, monkeypatch, issue):
    source = _archive(tmp_path, monkeypatch, push=True)[-1]
    target = source.parent / "run_20260101_010003"
    target.mkdir()
    info = rc.checkpoint(source, "endless_15f", 3, "full_3")
    state = _screen([], scene="battle")
    state.update(floor_hint=None, wave_hint="WAVE 1/1")
    monkeypatch.setattr(repair, "_owned", lambda *a: issue != "stopped")
    monkeypatch.setattr(repair, "_sample", lambda *a: state)
    if issue == "modal":
        state["danger_flags"] = ["unsafe"]
    if issue == "later":
        (target.parent / "run_20260101_010004").mkdir()
    if issue == "expired":
        monkeypatch.setattr(repair, "now", lambda: 4000.0)
    hud = iter(
        [
            ("WAVE 1/1", 3 if issue == "wrong" else 4),
            None if issue == "no_header" else ("WAVE 1/1", 5 if issue == "different" else 4),
        ]
    )
    monkeypatch.setattr(rc, "_battle_hud", lambda path: next(hud))
    if issue != "ok":
        with pytest.raises(rc.RecoveryDenied):
            repair.land(source, target, info, state, ":2", None, None, 20)
        assert not repair._path(info["repair"]).exists()
    else:
        assert repair.land(source, target, info, state, ":2", None, None, 20) == (True, 64)
        assert info["attempt"] == 3 and info["resumed_scene"] == "battle"
        assert info["verified_hud"] == ["WAVE 1/1", 4]
        with pytest.raises(rc.RecoveryDenied):
            rc.checkpoint(source, "endless_15f", 3, "full_3")


def _farm(tmp_path, monkeypatch):
    folders = _archive(tmp_path, monkeypatch)
    monkeypatch.setattr(repair, "game_start", lambda: 1450.0)
    base = read_json(folders[0] / "cycle_summary.json")
    base.update(
        last_map_starlight=688,
        floor_decisions=[
            dict(
                floor=3,
                last_pack=dict(candidate="破坏性", refresh=False),
                pack_exit=dict(title="破坏性", left_screen=True),
                last_route=dict(enter_clicked=True, path=["boss"]),
                shops=[dict(returned=True, exit=41, unconfirmed=0, unattributed_delta=0)],
            )
        ],
    )
    write_json(folders[0] / "cycle_summary.json", base)
    monkeypatch.setattr(repair, "_doll_stop", lambda *args: True)
    return folders


@pytest.mark.parametrize(
    "issue",
    [
        "ok",
        "before_change",
        "same_origin",
        "old_game",
        "missing_debit",
        "empty",
        "other_head",
        "expired",
        "low",
        "foreign",
        "wrong_recheck",
        "no_claim",
    ],
)
def test_relogged_proof_carries_actual_history_once(tmp_path, monkeypatch, issue):
    from types import SimpleNamespace

    folders = _farm(tmp_path, monkeypatch)
    source = folders[-1]
    if issue == "before_change":
        monkeypatch.setattr(repair, "game_start", lambda: 1000.0)
    if issue == "old_game":
        monkeypatch.setattr(repair, "game_start", lambda: None)
    if issue == "expired":
        monkeypatch.setattr(repair, "now", lambda: 90000.0)
    if issue == "missing_debit":
        s = read_json(source / "cycle_summary.json")
        s["modules_after"] = 64
        write_json(source / "cycle_summary.json", s)
    if issue == "empty":
        monkeypatch.setattr(repair, "_doll_stop", lambda *args: False)
    if issue in ("before_change", "old_game", "expired", "missing_debit", "empty"):
        with pytest.raises(rc.RecoveryDenied):
            rc.checkpoint(source, "farm_hard", 2, "value")
        return
    info = rc.checkpoint(source, "farm_hard", 2, "value")
    target = source.parent / "farm_20260101_010003"
    target.mkdir()
    if issue != "no_claim":
        repair.claim(source, target, info)
    info.update(landing_modules=76, continue_position=[1281, 796], menu_verified_at=1601.0)
    monkeypatch.setattr(rc, "time", SimpleNamespace(time=lambda: 1610.0))
    rc.record_resume(info, target, "mirror_map")
    if issue == "other_head":
        monkeypatch.setattr(repair, "game_start", lambda: 1609.0)
    if issue == "same_origin":
        with pytest.raises(rc.RecoveryDenied):
            rc.checkpoint(source, "farm_hard", 2, "value")
        return
    if issue == "low":
        info["landing_modules"] = 19
    if issue == "foreign":
        info["repair"]["ledger"] = folders[0].name
    if issue == "wrong_recheck":
        info["last_wave_turn"] = [1, 1, 7]
    write_json(target / "recovery.json", info)
    advisor = SimpleNamespace(owned_gifts=[], trial_ledger={"offense_level": 0}, current_pack_name="")
    advisor.record_acquired_gift = lambda name, source: advisor.owned_gifts.append(name)
    if issue == "ok":
        assert rc.restore_advisor(advisor, source, target, info)
        assert advisor.owned_gifts == ["采血包"] and advisor.trial_ledger["offense_level"] == 3
        assert advisor.confirmed_pack == (3, "破坏性外力")
    assert not rc.restore_advisor(advisor, source, target, info)
    if issue != "ok":
        assert not advisor.owned_gifts


@pytest.mark.parametrize("case", ["ok", "different", "wrong_pack", "no_map", "modal", "shift", "weak", "incomplete"])
def test_repair_landing_requires_two_proven_resources_and_floor(case):
    screen = _screen([("正在探索第3层", 281, 211), ("破坏性外力", 157, 270), ("688", 2073, 94), ("41", 2257, 94)])
    if case == "different":
        screen["ocr_items"][2]["text"] = "620"
    if case == "wrong_pack":
        screen["ocr_items"][1]["text"] = "破坏性"
    if case == "no_map":
        screen["scene"] = "battle"
    if case == "modal":
        screen["ocr_items"].append({"text": "迷宫进度", "cx": 1280, "cy": 447, "score": 1.0})
    if case == "shift":
        screen["ocr_items"][2]["cy"] = 210
    if case == "weak":
        screen["ocr_items"][2]["score"] = 0.3
    if case == "incomplete":
        screen["ocr_items"].pop()
    info = dict(floor=3, repair={"map_stars": 688, "map_coins": 41, "pack": "破坏性外力"})
    assert repair._landing(screen, info) is (case == "ok")


@pytest.mark.parametrize(
    "case", ["ok", "stop", "moved", "unrelated", "busy", "same", "replay", "missing", "pressed", "repeat"]
)
def test_relogin_only_with_two_matching_post_input_failures(tmp_path, monkeypatch, case):
    folders = _farm(tmp_path, monkeypatch)
    source = folders[-1]
    monkeypatch.setattr(repair, "game_start", lambda: 900.0)
    monkeypatch.setattr(repair, "now", lambda: 1400.0)
    for j, p in enumerate(folders[1:]):
        s = read_json(p / "cycle_summary.json")
        proof = dict(
            marker=[1, 1, 3],
            before=["empty", "empty"],
            damage_input="sent",
            after=["hover_empty"],
            ready=False,
            start_input="not_attempted",
        )
        if j == 1 and case == "pressed":
            proof["start_input"] = "sent"
        if j == 1 and case == "moved":
            s["battle_events"][0]["verified_advances"] = 1
        if j == 1 and case == "unrelated":
            s["outcome"] = "timeout"
        if j == 1 and case == "same":
            proof.update(before=["hover_empty"], damage_input="not_attempted", after=[])
        if j == 1 or case != "missing":
            s["battle_events"][0]["damage_fallback"] = proof
        write_json(p / "cycle_summary.json", s)
    if case == "busy":
        (source.parent / "farm_20260101_010003").mkdir()
    if case == "replay":
        monkeypatch.setattr(repair, "now", lambda: 1600.0)
    calls = []

    def still():
        return case != "stop"

    def close():
        calls.append("stop")
        return True

    result = repair.reserve_restart(source, still, close)
    assert result is (case in ("ok", "same", "repeat"))
    assert calls == (["stop"] if result else [])
    if result:
        assert not repair.reserve_restart(source, still, close)
        assert calls == ["stop"]


@pytest.mark.parametrize(
    "case", ["ok", "change", "below", "double", "invalid", "read", "free", "inconsistent", "unchanged"]
)
def test_landing_only_converts_free_stamina_and_checks_the_counter(case):
    budget = []
    frames = iter(
        {
            "ok": [(76, 17), (76, 17)],
            "change": [(76, 17), (75, 17)],
            "below": [(19, 56), (19, 56)],
            "double": [(76, 40), (76, 40), (78, 0), (78, 0)],
            "invalid": [(76, None), (76, None)],
            "read": [(None, 20), (None, 20)],
            "free": [(76, 20), (76, 20), (77, 0), (77, 0)],
            "inconsistent": [(76, 21), (76, 21), (78, 1), (78, 1)],
            "unchanged": [(76, 21)] * 4,
        }[case]
    )

    def convert():
        budget.append(True)
        return True

    if case in ("ok", "double", "free"):
        assert repair.confirm_modules(lambda: next(frames), convert, 20) == {"ok": 76, "double": 78, "free": 77}[case]
    else:
        with pytest.raises(rc.RecoveryDenied):
            repair.confirm_modules(lambda: next(frames), convert, 20)
    assert len(budget) == int(case in {"double", "free", "inconsistent", "unchanged"})


@pytest.mark.parametrize(
    "case", ["ok", "drift", "danger", "changed_title", "misread", "other_floor", "button", "recheck"]
)
def test_save_landing_never_repeats_continue_or_releases_wrong_team(tmp_path, monkeypatch, case):
    from types import SimpleNamespace

    source = _farm(tmp_path, monkeypatch)[-1]
    out = source.parent / "farm_20260101_010003"
    out.mkdir()
    info = rc.checkpoint(source, "farm_hard", 2, "value")
    live = _screen([("玻璃窗", 1640, 1300), ("驾驶席", 1960, 1300)], scene="lobby")
    menu = [
        ("620", 2317, 229),
        ("西西弗之镜第3层", 2215, 316),
        ("破坏性外力[HARD]", 2102, 400),
        ("探索状态", 1850, 320),
    ]
    calls = []

    def sample(folder, tag, display):
        if tag.startswith("menu"):
            return _screen(menu + [("进入", 2217, 990)])
        if tag in ("dialog", "confirm", "final"):
            page = _screen(
                menu + [("迷宫进度", 1280, 472), ("继续", 1281, 796), ("终止探索", 1281, 890), ("取消", 1281, 982)],
                "pause_dialog",
            )
            if case == "danger":
                page["danger_flags"] = ["unknown"]
            if case == "button":
                page["ocr_items"][-3]["cy"] = 890
                page["ocr_items"][-3]["text"] = "终止探索"
            if tag == "confirm" and case == "drift":
                page["ocr_items"][-3]["cx"] += 20
            if tag == "final" and case == "recheck":
                page["ocr_items"][0]["text"] = "500"
            if case == "changed_title":
                page["ocr_items"][2]["text"] = "其他[HARD]"
            return page
        page = _screen([("正在探索第3层", 281, 211), ("破坏性外力", 157, 270), ("688", 2073, 94), ("41", 2257, 94)])
        if tag == "after_check" and case == "misread":
            page["ocr_items"][-1]["text"] = "47"
        if case == "other_floor":
            page["floor_hint"] = 2
        return page

    monkeypatch.setattr(repair, "_open_menu", lambda *a: 76)
    monkeypatch.setattr(repair, "_sample", sample)
    monkeypatch.setattr(repair, "_owned", lambda *args: True)
    fake = SimpleNamespace(
        mouse_click=lambda *p: calls.append(p), sleep=lambda _: None, find_element=lambda *args, **kw: (2217, 990)
    )
    if case == "ok":
        assert repair.land(source, out, info, live, ":2", fake, None, 20) == (True, 76)
        assert info["resumed_scene"] == "mirror_map" and info["landing_modules"] == 76
    else:
        with pytest.raises(rc.RecoveryDenied):
            repair.land(source, out, info, live, ":2", fake, None, 20)
        assert not (out / "recovery.json").exists()
    assert calls == ([(2217, 990), (1281, 796)] if case in ("ok", "misread", "other_floor") else [(2217, 990)])


@pytest.mark.parametrize(
    "issue",
    [
        "ok",
        "other",
        "no_receipt",
        "new_session",
        "consumed",
        "different",
        "target",
        "popup",
        "two_skips",
        "wrong_source",
        "paid",
        "stale",
        "low",
    ],
)
def test_conversion_interruption_is_not_a_battle_attempt(tmp_path, monkeypatch, issue):
    import os

    source = _farm(tmp_path, monkeypatch)[-1]
    info = rc.checkpoint(source, "farm_hard", 2, "value")
    prior = source.parent / "farm_20260101_010003"
    target = source.parent / "farm_20260101_010005"
    target.mkdir()
    write_json(
        prior / "cycle_summary.json",
        dict(mode="farm_hard", team=2, outcome="recovery_denied", error_detail="界面不明或已有控制程序"),
    )
    for name in ("save_before", "save_again", "balance_1", "balance_2", "balance_3"):
        (prior / f"recover_{name}.png").touch()
    for f in prior.iterdir():
        os.utime(f, (1500.0, 1500.0))
    if issue == "other":
        (prior / "recover_dialog.png").touch()
    if issue == "consumed":
        (prior / "recovery.json").touch()
    if issue == "two_skips":
        (source.parent / "farm_20260101_010004").mkdir()
    if issue == "no_receipt":
        (prior / "recover_balance_3.png").unlink()
    if issue == "new_session":
        monkeypatch.setattr(repair, "game_start", lambda: 1520.0)
    if issue == "stale":
        monkeypatch.setattr(repair, "now", lambda: 6500.0)
    if issue == "wrong_source":
        info["repair"]["kind"] = "turn_advanced"

    def reading(path):
        rows = [("620", 2317, 229), ("破坏性外力[HARD]", 2102, 400), ("进入", 2217, 990)]
        if "save" in path.name:
            if issue == "different":
                rows[0] = ("631", 2317, 229)
        elif path.stem.endswith("_3"):
            rows = [
                ("脑啡肽模块制作完毕", 2072, 122),
                ("拥有77", 1585, 622),
                ("1/136", 780, 1346),
                ("29386", 1105, 1346),
            ]
            if issue == "paid":
                rows[-1] = ("29360", 1105, 1346)
            if issue == "popup":
                rows[0] = ("确认", 2072, 122)
            if issue == "target":
                rows[1] = ("拥有76", 1585, 622)
        else:
            rows = [("19" if issue == "low" else "76", 929, 1282), ("21/136", 782, 1346), ("29386", 1105, 1346)]
        return _screen(rows)["ocr_items"], (2560, 1440)

    monkeypatch.setattr("scripts.ops.mirror_credit._ocr", reading)
    if issue == "ok":
        assert repair.preflight_balance(source, target, info) == 77
    else:
        with pytest.raises(rc.RecoveryDenied):
            repair.preflight_balance(source, target, info)


@pytest.mark.parametrize("issue", ["ok", "no_conversion", "unknown", "unchanged", "other_stage"])
def test_conversion_notification_only_allows_another_passive_read(tmp_path, monkeypatch, issue):
    reads = []

    def probe(**kw):
        reads.append(kw["save_path"].name)
        screen = _screen([("玻璃窗", 1647, 1322), ("驾驶席", 1964, 1311)], scene="lobby")
        screen.update(saved_path=str(kw["save_path"]))
        if len(reads) == 1 or issue == "unchanged":
            screen["scene"] = "lobby_with_modal"
            screen["ocr_items"] += _screen(
                [("确认", 1556, 1122), ("脑啡肽模块制作完毕" if issue != "no_conversion" else "获得奖励", 2072, 122)]
            )["ocr_items"]
            if issue == "unknown":
                screen["danger_flags"] = ["unsafe"]
        return screen, 0

    monkeypatch.setattr(rc, "inspect_screen", probe)
    monkeypatch.setattr(repair.time, "sleep", lambda *_: None)
    tag = "balance_1" if issue == "other_stage" else "balance_3"
    if issue == "ok":
        assert repair._sample(tmp_path, tag, ":2")["scene"] == "lobby"
    else:
        with pytest.raises(rc.RecoveryDenied):
            repair._sample(tmp_path, tag, ":2")
    assert len(reads) == (2 if issue in ("ok", "unchanged") else 1)
