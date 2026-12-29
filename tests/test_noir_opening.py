"""A pre-input formation failure can resume the same map, not a new opening."""

import os
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.ops import mirror_noir_opening as gate
from scripts.ops import mirror_recovery as r
from scripts.ops.mirror_state import write_json


def panel(paused):
    labels = [("正在探索第1层", 274, 209), ("宅邸的副产物", 172, 269), ("311", 2097, 93), ("1150", 2250, 93)]
    if paused:
        labels.extend(
            [
                ("迷宫进度", 1281, 458),
                ("[HARD]", 997, 649),
                ("1/6", 1003, 694),
                ("当前进度", 889, 926),
                ("放弃", 1085, 928),
                ("继续", 1281, 928),
                ("游戏设置", 1673, 926),
                ("平行叠加", 1990, 847),
                ("ON", 1989, 987),
            ]
        )
    return dict(
        scene="pause_dialog" if paused else "mirror_map",
        display=":2",
        display_alive=True,
        source="live_display",
        image_size=[2560, 1440],
        processes=dict(limbus=[123], ops_runners=[]),
        floor_hint=1,
        danger_flags=["has_abandon_button"] if paused else [],
        ocr_items=[dict(text=t, cx=x, cy=y, score=0.99) for t, x, y in labels],
    )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    src = tmp_path / "run_20261230_001855"
    denied = tmp_path / "run_20261230_002603"
    target = tmp_path / "run_20261230_003300"
    src.mkdir()
    denied.mkdir()
    target.mkdir()
    audit = dict(audit=dict(deployed_count=12), team=dict(identities=["10117", "10212"]))
    route = dict(path=["normal_battle"], enter_clicked=True, map_alive=12)
    row = dict(
        floor=1,
        last_pack=dict(candidate="宅邸", refresh=False),
        pack_exit=dict(title="宅邸", left_screen=True),
        routes=2,
        last_route=route,
        shops=[],
    )
    saved = dict(
        mode="endless_15f",
        team=3,
        formation_number=3,
        starlight_preset="full_3",
        gift_systems=["charge", "tremor"],
        opening_cost=930,
        opening_bonus=[3] * 10,
        entry_starlight=1171,
        starlight_after=None,
        modules_before=62,
        modules_after=None,
        start_floor=0,
        max_floor=1,
        noir_dyehouse=True,
        noir_faust="10212",
        noir_six={"state": "pending"},
        battle_events=[],
        battle_total_time=0,
        owned_gifts=["避雷针"],
        trial_ledger={"base_power": 0},
        outcome="exception:RuntimeError",
        error_detail=gate.ERROR,
        floor_decisions=[row],
        last_map_starlight=311,
        floor1_starlight=311,
    )
    heartbeat = dict(started_at=100.5, last_progress_at=104.8, modules_before=62, floor=1, scene="search_road")
    write_json(src / "team3_audit.json", audit)
    write_json(src / "cycle_summary.json", saved)
    write_json(src / "last_progress.json", heartbeat)
    for i, name in enumerate(gate._FILES):
        f = src / name
        if not f.exists():
            f.write_bytes(name.encode())
        os.utime(f, (100 + i, 100 + i))
    write_json(
        denied / "cycle_summary.json",
        dict(mode="endless_15f", team=3, outcome="recovery_denied", error_detail=gate.DECLINED),
    )
    (denied / "unverified_before.png").write_bytes(b"paused")
    os.utime(denied / "unverified_before.png", (110, 110))
    os.utime(denied / "cycle_summary.json", (111, 111))
    monkeypatch.setattr(gate.mirror_teams, "noir_frontline", lambda team, order: True)
    monkeypatch.setattr(gate.mirror_decisions, "compact_decisions", lambda folder: [deepcopy(row)])
    monkeypatch.setattr(gate.mirror_repair, "OPS", tmp_path.parent)
    monkeypatch.setattr(gate.mirror_repair, "_files", lambda src, push: sorted(tmp_path.glob("run_*")))
    monkeypatch.setattr(gate, "_report_opening", lambda p, screen, v: v == 1171)

    def ocr(p):
        f = panel(p.name == "unverified_before.png")
        return f["ocr_items"], tuple(f["image_size"])

    monkeypatch.setattr(gate, "_ocr", ocr)
    monkeypatch.setattr(gate, "same_map", lambda a, b: True)
    monkeypatch.setattr(r, "current_game_start", lambda: 90)
    monkeypatch.setattr(gate.managed_display, "active", lambda: ":2")
    monkeypatch.setattr(gate.time, "time", lambda: 120)
    return src, denied, target, saved, heartbeat


@pytest.mark.parametrize(
    "issue",
    [
        "ok",
        "other",
        "already",
        "repeated",
        "paid",
        "formation",
        "start",
        "budget",
        "short",
        "spent",
        "roster",
        "battle",
        "selected",
        "different",
        "late",
        "unreadable",
        "pack",
        "shops",
        "symlink",
        "missing",
        "source",
        "danger",
    ],
)
def test_identity_and_untouched_first_map_match(setup, issue, monkeypatch):
    src, _, _, s, h = setup
    if issue == "other":
        s["error_detail"] = "其他"
    if issue == "already":
        s["noir_six"]["state"] = "verified"
    if issue == "repeated":
        s["recovery"] = {"source": "old"}
    if issue == "paid":
        s["modules_after"] = 57
    if issue == "formation":
        s["formation_number"] = 2
    if issue == "start":
        s["start_floor"] = 1
    if issue == "budget":
        s["entry_starlight"] = 1099
    if issue == "short":
        s["modules_before"] = h["modules_before"] = 19
    if issue == "spent":
        s["opening_cost"] = 30
    if issue == "roster":
        monkeypatch.setattr(gate.mirror_teams, "noir_frontline", lambda a, b: False)
    if issue == "battle":
        s["battle_events"] = [{}]
    if issue == "selected":
        h["scene"] = "battle"
    if issue == "different":
        s["floor1_starlight"] = 318
    if issue == "late":
        h["last_progress_at"] = 44
    if issue == "unreadable":
        monkeypatch.setattr(gate, "_report_opening", lambda *a: False)
    if issue == "pack":
        s["floor_decisions"][0]["pack_exit"]["title"] = "地震"
    if issue == "shops":
        s["floor_decisions"][0]["shops"] = [{}]
    if issue == "missing":
        (src / "unverified_after.png").unlink()
    if issue == "symlink":
        shot = src / "starlight_entry.png"
        shot.symlink_to(shot.rename(src / "other.png"))
    if issue == "source":
        s["advisor_source"] = "another"
    if issue == "danger":
        (src / "reward_offer.png").touch()
    for name, record, at in [("cycle_summary.json", s, 107), ("last_progress.json", h, 105)]:
        write_json(src / name, record)
        os.utime(src / name, (at, at))
    if issue == "ok":
        info = r.checkpoint(src, "endless_15f", 3, "full_3")
        assert info["entry_starlight"] == 1171 and info["attempt"] == 1 and info["noir_opening"]["funds"] == "1150"
    else:
        with pytest.raises(r.RecoveryDenied):
            r.checkpoint(src, "endless_15f", 3, "full_3")


@pytest.mark.parametrize(
    "issue",
    [
        "ok",
        "bare_map",
        "no_record",
        "different",
        "partial",
        "other_game",
        "age",
        "busy",
        "shift",
        "duplicate",
        "weak",
        "disabled",
        "other_flag",
        "abandon",
        "first_floor",
        "wrong_scene",
        "wrong_amount",
        "wrong_pack",
        "changed_reference",
        "different_roster",
        "second_pause",
        "extra",
        "unknown",
        "no_feedback",
        "stopped",
        "incomplete",
        "foreign_display",
        "gone",
    ],
)
def test_exactly_one_continue_only_with_a_matching_recorded_pause(setup, issue, monkeypatch):
    src, denied, out, _, _ = setup
    info = r.checkpoint(src, "endless_15f", 3, "full_3")
    pause = issue != "bare_map"
    if issue in ("bare_map", "no_record"):
        denied.rename(src.parent / "unused")
    if issue == "different":
        write_json(denied / "cycle_summary.json", dict(team=2))
    if issue == "partial":
        (denied / "last_progress.json").touch()
    if issue == "extra":
        (src.parent / "run_20261230_004000").mkdir()
    if issue == "age":
        monkeypatch.setattr(gate.time, "time", lambda: 2100)
    if issue == "other_game":
        monkeypatch.setattr(r, "current_game_start", lambda: 111)
    if issue == "different_roster":
        monkeypatch.setattr(gate, "same_map", lambda a, b: False)
    inputs = []

    def click(*point, **kwargs):
        inputs.append((point, kwargs))
        return issue != "no_feedback"

    def stop():
        if issue == "stopped":
            raise r.RecoveryDenied("stopped")

    def capture(display, save_path, quiet):
        paused = pause and (not inputs or issue == "second_pause")
        view = panel(paused)
        view["saved_path"] = str(save_path)
        save_path.write_bytes(b"current")
        if save_path.stem.endswith("2"):
            if issue == "gone":
                return view, 1
            if issue == "busy":
                view["processes"]["ops_runners"] = [456]
            if issue == "shift":
                view["ocr_items"][9]["cx"] = 1090
            if issue == "weak":
                view["ocr_items"][9]["score"] = 0.5
            if issue == "duplicate":
                view["ocr_items"].append(dict(view["ocr_items"][9]))
            if issue == "disabled":
                view["ocr_items"][-1]["text"] = "OFF"
            if issue == "other_flag":
                view["danger_flags"].append("danger")
            if issue == "abandon":
                view["ocr_items"][8]["text"] = "其他"
            if issue == "first_floor":
                view["floor_hint"] = 2
            if issue == "wrong_scene":
                view["scene"] = "battle"
            if issue == "wrong_amount":
                view["ocr_items"][2]["text"] = "312"
            if issue == "wrong_pack":
                view["ocr_items"][1]["text"] = "其他"
            if issue == "changed_reference":
                (src / "unverified_after.png").write_bytes(b"changed")
            if issue == "unknown":
                view["ocr_items"].append(dict(text="确定", cx=1260, cy=923, score=0.99))
            if issue == "incomplete":
                view["ocr_total"] = 99
            if issue == "foreign_display":
                view["display"] = ":3"
        return view, 0

    auto = SimpleNamespace(check_stop=stop, mouse_click_settled=click, sleep=lambda n: None)
    monkeypatch.setattr(r, "inspect_screen", capture)
    if issue in ("ok", "bare_map"):
        assert gate.verify(src, info, panel(pause), out, ":2", auto=auto)
        assert info["resumed_scene"] == "mirror_map"
    else:
        with pytest.raises(r.RecoveryDenied):
            gate.verify(src, info, panel(pause), out, ":2", auto=auto)
        assert not (out / "recovery.json").exists()
    assert inputs == ([((1281, 928), {"isolated": ":2"})] if issue in ("ok", "second_pause", "no_feedback") else [])


@pytest.mark.parametrize(
    "case",
    [
        "first_only",
        "two",
        "other",
        "report",
        "unrelated",
        "progress",
        "symlink",
        "late",
        "stale",
        "second_stop",
        "no_image",
    ],
)
def test_only_one_failed_first_observation_can_precede_the_full_live_check(setup, case, monkeypatch):
    src, denied, target, _, _ = setup
    seen = src.parent / "run_20261230_003100"
    seen.mkdir()
    p = seen / "recover_progress_1.png"
    p.write_bytes(b"paused")
    os.utime(p, (109 if case == "stale" else 113,) * 2)
    q = seen / "cycle_summary.json"
    write_json(
        q,
        dict(
            mode="endless_15f",
            team=3,
            outcome="recovery_denied",
            error_detail="黑派首战备战记录、入口或当前地图不符，保留原局" if case != "report" else "other",
        ),
    )
    os.utime(q, (112 if case == "late" else 114,) * 2)
    if case == "two":
        (seen / "recover_progress_2.png").touch()
    if case == "other":
        (seen / "resume_before.png").touch()
    if case == "symlink":
        p.symlink_to(p.rename(src.parent / "other"))
    if case == "progress":
        (seen / "last_progress.json").touch()
    if case == "second_stop":
        (src.parent / "run_20261230_003115").mkdir()
    if case == "no_image":
        p.unlink()
    old = gate._ocr

    def read(path):
        if path != p:
            return old(path)
        data = panel(True)
        if case == "unrelated":
            data["ocr_items"][1]["text"] = "其他主题"
        return data["ocr_items"], (2560, 1440)

    monkeypatch.setattr(gate, "_ocr", read)
    info = r.checkpoint(src, "endless_15f", 3, "full_3")
    if case == "first_only":
        assert gate.adjacent(src, target, info) == denied / "unverified_before.png"
    else:
        with pytest.raises(r.RecoveryDenied):
            gate.adjacent(src, target, info)


@pytest.mark.parametrize("case", ["different_background", "lost_title", "different_funds", "roster_changed"])
def test_animation_is_removed_only_behind_the_text(tmp_path, case):
    import cv2
    import numpy as np

    first = np.random.default_rng(74).integers(12, 175, (1440, 2560), dtype=np.uint8)
    text = first[164:290, 85:496]
    text[:] = 20
    for x in range(20, 370, 41):
        text[25:81, x : x + 8] = 155
        text[39:48, x : x + 27] = 155
    other = first.copy()
    region = other[164:290, 85:496]
    region += np.linspace(0, 72, region.shape[1], dtype=np.uint8)
    if case == "lost_title":
        region[:] = 40
    if case == "different_funds":
        other[33:136, 1931:2315] = 0
    if case == "roster_changed":
        other[1248:1411, 337:2183] = 0
    ref, img = tmp_path / "ref.png", tmp_path / "fresh.png"
    cv2.imwrite(str(ref), first)
    cv2.imwrite(str(img), other)
    assert gate.same_map(img, ref) is (case == "different_background")


@pytest.mark.parametrize(
    "issue",
    [
        None,
        "applied",
        "reorder",
        "pack",
        "gifts",
        "entry",
        "heartbeat",
        "attempt",
        "other",
        "clock",
        "next",
        "changed",
        "click",
        "missing",
        "pending",
        "modal",
        "same_node",
        "age",
        "mutate",
    ],
)
def test_only_the_first_verified_return_to_an_unfinished_node(setup, issue, monkeypatch):
    src, _, target, s, h = setup
    original = r.checkpoint(src, "endless_15f", 3, "full_3")
    r.record_resume(original, target, "mirror_map")
    rejected = dict(
        direction="U", available={"U": "normal_battle"}, path=["normal_battle"], enter_clicked=False, map_alive=12
    )
    row = dict(floor=1, routes=3, shops=[], last_route=rejected, last_pack=None)
    history = dict(
        run=target.name,
        floors=[
            dict(
                floor=1,
                packs=[],
                shops=[],
                routes=[dict(direction=None, map_alive=12), deepcopy(rejected), deepcopy(rejected)],
            )
        ],
    )
    out = dict(
        s,
        opening_cost=0,
        start_floor=1,
        recovery=deepcopy(original),
        advisor_source=src.name,
        floor_decisions=[row],
        event_total_time=0,
        shop_total_time=0,
        outcome="stuck_oscillation:Same-scene no-progress repeat detected: 2 consecutive dispatches of 'search_road' within 180.0s",
        error_detail="",
    )
    beat = dict(
        h,
        started_at=123,
        last_progress_at=124,
        last_touch_at=125,
        recent_transitions=[dict(scene="start", floor=1), dict(scene="search_road", floor=1)],
    )
    if issue == "applied":
        out["modules_after"] = 57
    if issue == "reorder":
        out["noir_six"] = {"state": "verified"}
    if issue == "pack":
        history["floors"][0]["packs"].append({"candidate": "宅邸"})
    if issue == "gifts":
        out["owned_gifts"] = []
    if issue == "entry":
        out["entry_starlight"] = 1241
    if issue == "heartbeat":
        beat["recent_transitions"][1]["scene"] = "battle"
    if issue == "attempt":
        out["recovery"]["attempt"] = 2
    if issue == "other":
        out["advisor_source"] = target.name
    if issue == "clock":
        beat["started_at"] = 109
    if issue == "next":
        out["max_floor"] = 2
    if issue == "changed":
        out["trial_ledger"] = {"base_power": 2}
    if issue == "click":
        history["floors"][0]["routes"][1]["enter_clicked"] = True
    if issue == "pending":
        history["floors"][0]["routes"][1].pop("enter_clicked")
    if issue == "age":
        beat["last_touch_at"] = 10
    if issue == "mutate":
        (src / "verified_opening.png").write_bytes(b"different")
    (target / "resume_before.png").write_bytes(b"first")
    (target / "unverified_after.png").write_bytes(b"last")
    write_json(target / "floor_decisions.json", history)
    write_json(target / "cycle_summary.json", out)
    write_json(target / "last_progress.json", beat)
    for i, name in enumerate(
        (
            "recovery.json",
            "resume_before.png",
            "floor_decisions.json",
            "last_progress.json",
            "unverified_after.png",
            "cycle_summary.json",
        )
    ):
        at = [120, 121, 124.9, 125, 126, 127][i]
        os.utime(target / name, (at, at))
    if issue == "missing":
        (target / "recovery.json").unlink()
    compact = gate.mirror_decisions.compact_decisions
    monkeypatch.setattr(
        gate.mirror_decisions, "compact_decisions", lambda path: [row] if path == target else compact(path)
    )
    monkeypatch.setattr(gate, "same_map", lambda a, b: issue != "modal")
    monkeypatch.setattr(gate.mirror_noir_node, "same_node", lambda a, b: issue != "same_node")
    if issue:
        with pytest.raises(r.RecoveryDenied):
            r.checkpoint(target, "endless_15f", 3, "full_3")
        return
    info = r.checkpoint(target, "endless_15f", 3, "full_3")
    assert info["source"] == target.name and info["attempt"] == 2 and info["confirmed_pack"] == "宅邸"
    assert info["started_at"] == 123 and info["interrupted_at"] == 127
    assert info["noir_opening"]["star"] == 311 and info["modules_before"] == 62
    next_run = target.with_name("run_20261230_005400")
    next_run.mkdir()
    monkeypatch.setattr(gate.time, "time", lambda: 130)
    r.record_resume(info, next_run, "mirror_map")
    advisor = SimpleNamespace(current_pack_name="")
    monkeypatch.setattr(r, "_restore_history", lambda *_: True)
    monkeypatch.setattr(r, "_restore_fusion_history", lambda *_: None)
    monkeypatch.setattr(r, "_selected_pack", lambda *_: None)
    assert r.restore_advisor(advisor, target, next_run, info)
    assert advisor.confirmed_pack == (1, "宅邸")
    assert gate.adjacent(target, next_run, info) is None
    with pytest.raises(r.RecoveryDenied):
        gate.adjacent(target, None, info)
