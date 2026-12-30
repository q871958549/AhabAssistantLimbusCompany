"""Only dismiss the labelled 保存 special charge information sheet, retaining the original turn budget."""

from types import SimpleNamespace

import numpy as np
import pytest

from module.expert import screen_state as ss


def panel():
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    for x in (1082, 1400):
        frame[969:1012, x : x + 78] = (148, 182, 212)
    frame[724:773, 938:1210] = (210, 210, 0)
    frame[468:566, 841:865] = (105, 153, 194)
    return frame


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "strength",
        "title",
        "button",
        "duplicate",
        "other",
        "unknown",
        "no_title",
        "shop",
        "question",
        "scroll",
        "no_icon",
        "text_only",
        "no_count",
        "missing_text",
    ],
)
def test_save_charge_tooltip_is_not_a_generic_confirmation(monkeypatch, fault):
    frame = panel()
    fields = [
        ("状态效果", 1280, 245),
        ("保存", 989, 486),
        ("强度", 1453, 488),
        ("层数12", 1619, 489),
        ("特殊充能", 1023, 543),
        ("最大层数：20", 1055, 586),
        ("-本效果强度与层数的增减同样受普通充能影响", 1253, 627),
        ("-回合结束时，本效果的层数减少1层", 1181, 669),
        ("累计消耗层数：75", 1069, 751),
        ("将力量凝聚、集中，并加以固定。有时不改变比改变需要更", 1305, 817),
        ("大的力量。", 1008, 858),
        ("确认", 1314, 990),
    ]
    if fault == "strength":
        fields.append(("13", 1524, 489))
    if fault == "title":
        fields[1] = ("保存存档", 989, 486)
    if fault == "button":
        fields[-1] = ("确认", 1190, 990)
    if fault == "duplicate":
        fields.append(fields[-1])
    if fault in ("other", "unknown", "shop", "question"):
        fields.append(
            ({"other": "另一个选项", "unknown": "详情", "shop": "购买", "question": "是否"}[fault], 1275, 885)
        )
    if fault == "no_title":
        fields.pop(0)
    if fault == "scroll":
        fields[5] = (fields[5][0], 1055, 485)
    if fault == "no_icon":
        frame[468:566, 841:934] = 0
    if fault == "text_only":
        frame[:] = 0
    if fault == "no_count":
        fields[3] = ("层数21", 1619, 489)
    if fault == "missing_text":
        fields.pop(6)
    monkeypatch.setattr(
        ss, "_safe_ocr", lambda *a, **kw: ([w for w, x, y in fields], [(x - 760, y - 170) for w, x, y in fields])
    )
    expected = (1314, 990) if fault in ("ok", "strength") else None
    assert ss.trial_status_target(frame) == expected


@pytest.mark.parametrize(
    "bad", ["ok", "reset", "timer", "hard", "elapsed", "map", "wrong", "after", "retry", "missing"]
)
def test_charge_cannot_add_another_fight_or_reset_clock(monkeypatch, bad):
    from scripts.ops import mirror_charge_status as cs
    from scripts.ops import mirror_endurance

    monkeypatch.setattr("module.expert.battle_evidence.valid_battle_budget", lambda row: True)
    info = dict(
        mode="endless_15f",
        team=3,
        floor=15,
        entry_starlight=1253,
        modules_before=52,
        preset="full_3",
        last_scene="extreme_battle",
        attempt=1,
        last_wave_turn=[1, 2, 8],
        confirmed_pack=cs.PACK,
        charge_status_remaining=251.46,
        resumed_scene="battle",
    )
    last = dict(
        floor=15,
        hard_limit_remaining_sec=251.46,
        elapsed_sec=1548.51,
        deadline_reached=True,
        deadline_kind="progress_window",
        stalled=True,
        last_wave_turn=[1, 2, 8],
        battle_restarts=1,
        last_restart_from=[2, 2, 9],
        attempt_advances=5,
    )
    row = dict(
        floor=15,
        last_route=dict(path=["boss"], enter_clicked=True),
        last_pack=dict(candidate=cs.PACK, refresh=False),
        pack_exit=dict(title=cs.PACK, left_screen=True),
    )
    saved = dict(
        mode="endless_15f",
        team=3,
        formation_number=3,
        gift_systems=["charge", "tremor"],
        max_floor=15,
        entry_starlight=1253,
        modules_before=52,
        starlight_preset="full_3",
        battle_events=[last],
        floor_decisions=[row],
        outcome="stuck_battle_timeout",
        telemetry=dict(defeats=0, hopeless_aborts=0),
    )
    if bad == "reset":
        info["charge_status_remaining"] = 1800
    if bad == "timer":
        last["hard_limit_remaining_sec"] = 0
    if bad == "hard":
        last["deadline_kind"] = "hard_limit"
    if bad == "elapsed":
        last["elapsed_sec"] = 400
    if bad == "map":
        info["resumed_scene"] = "mirror_map"
    if bad == "wrong":
        row["last_route"]["enter_clicked"] = False
    if bad == "after":
        saved["modules_after"] = 47
    if bad == "retry":
        info["attempt"] = 2
    if bad == "missing":
        saved.pop("floor_decisions")
    if bad == "ok":
        assert mirror_endurance.carried_budget(info, saved) == 251.46
    else:
        with pytest.raises(cs.rc.RecoveryDenied):
            mirror_endurance.carried_budget(info, saved)


@pytest.mark.parametrize(
    "fault", ["ok", "second", "no_owner", "static", "no_change", "click", "wrong_turn", "receipt", "busy"]
)
def test_one_status_dismissal_and_same_turn_required(tmp_path, monkeypatch, fault):
    from PIL import Image

    from module.expert import extreme_battle as battle
    from scripts.ops import mirror_charge_status as cs

    info = dict(charge_status_remaining=251.46)
    frame = Image.new("RGB", (2560, 1440))
    other = frame.copy()
    other.putpixel((500, 300), (1, 2, 3))
    shots = iter((frame, frame if fault == "static" else other, other))
    monkeypatch.setattr(cs, "reference", lambda *a: (tmp_path / "shot.png", 1.0, 251.46))
    frame.save(tmp_path / "shot.png")
    monkeypatch.setattr(cs.mirror_input_guard, "idle", lambda d: fault != "busy")
    monkeypatch.setattr(cs, "read_json", lambda p: {} if fault == "receipt" else info)
    points = iter([(1315, 990), (1315, 990), (1400 if fault == "second" else 1315, 990)])
    monkeypatch.setattr(cs, "target", lambda f: next(points))
    monkeypatch.setattr(cs, "same_board", lambda a, b: None)
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: fault == "no_change")
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (False, None))
    monkeypatch.setattr(battle, "_read_wave_turn", lambda *a: ("1/2", "7" if fault == "wrong_turn" else "8"))
    monkeypatch.setattr(battle, "_selection_buttons", lambda *a: True)
    clicks = []

    def click(*args, isolated, expires):
        assert isolated == ":2" and expires > 0
        clicks.append(args)
        return fault != "click"

    c = SimpleNamespace(
        display=":2",
        folder=tmp_path,
        game=1.0,
        frame=lambda: next(shots),
        check=lambda: cs.require(fault != "no_owner"),
        record=lambda *a: None,
        auto=SimpleNamespace(mouse_click_settled=click, sleep=lambda n: None),
    )
    if fault == "ok":
        cs.acknowledge(c, tmp_path, info)
    else:
        with pytest.raises(cs.rc.RecoveryDenied):
            cs.acknowledge(c, tmp_path, info)
    assert clicks == ([(1315, 990)] if fault in ("click", "no_change", "wrong_turn", "ok") else [])


@pytest.mark.parametrize(
    "fault", ["ok", "moving", "turn", "status", "drawer", "extra", "labels", "wheel", "wrong", "missing"]
)
def test_unlit_board_must_match_the_actual_post_dismissal_frame(monkeypatch, fault):
    from module.expert import extreme_battle as eb
    from scripts.ops import mirror_charge_status as cs

    old = np.random.default_rng(42).integers(0, 225, (1440, 2560, 3), np.uint8)
    current = old.copy()
    if fault == "moving":
        current[250:800, 400:1800] = 0
    if fault == "wrong":
        current[1230:1420, 860:1140] = 0
    if fault == "missing":
        current = None
    labels = ["胜率", "伤害"]
    centers = [(108, 61), (107, 140)]
    if fault == "labels":
        centers[0] = (44, 63)
    if fault == "extra":
        labels.append("确认")
    monkeypatch.setattr(ss, "_safe_ocr", lambda f: (labels, centers))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/2", "9" if fault == "turn" else "8"))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *a: (fault == "wheel", None))
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: fault == "status")
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (fault == "drawer", None))
    if fault in ("ok", "moving"):
        cs.unlit_board(current, old)
    else:
        with pytest.raises(cs.rc.RecoveryDenied):
            cs.unlit_board(current, old)


@pytest.mark.parametrize("case", ["ok", "used", "greater", "changed", "manual", "unrelated"])
def test_original_attempt_is_charged_after_first_dismissal(monkeypatch, tmp_path, case):
    from scripts.ops import mirror_charge_status as cs
    from scripts.ops.mirror_state import write_json

    root, denied, prior, now = [tmp_path / f"run_20261231_00000{i}" for i in range(4)]
    chain = [root, denied, prior]
    info = dict(source=root.name, attempt=1, confirmed_pack=cs.PACK, last_wave_turn=[1, 2, 8])
    receipt = dict(info, resumed_scene="battle", charge_status_remaining=251.46)
    if case == "changed":
        receipt["last_wave_turn"] = [1, 2, 9]
    if case == "unrelated":
        receipt["source"] = "another"
    if case == "manual":
        receipt["resumed_scene"] = "mirror_map"
    write_json(prior / "recovery.json", receipt)
    if case in ("used", "greater"):
        chain.append(now)
        write_json(now / "cycle_summary.json", dict(outcome="recovery_denied"))
    if case == "greater":
        chain.append(tmp_path / "run_20261231_000005")
    monkeypatch.setattr("scripts.ops.mirror_repair._files", lambda *a: chain)
    if case == "ok":
        assert cs.counted(root, info) == dict(info, attempt=2, charge_closed=prior.name)
    elif case == "unrelated":
        assert cs.counted(root, info) == info
    else:
        with pytest.raises(cs.rc.RecoveryDenied):
            cs.counted(root, info)
    assert receipt["attempt"] == info["attempt"] == 1


def test_recovered_unlit_board_does_not_click_again(monkeypatch, tmp_path):
    from PIL import Image

    from scripts.ops import mirror_charge_status as cs

    info = dict(charge_status_remaining=251.46, charge_closed="prior", attempt=2)
    frame = Image.new("RGB", (2560, 1440))
    frame.save(tmp_path / "charge_status_after.png")
    monkeypatch.setattr(cs, "reference", lambda *a: (None, 1.0, 251.46))
    monkeypatch.setattr(cs.mirror_input_guard, "idle", lambda d: True)
    monkeypatch.setattr(cs, "read_json", lambda p: info)
    monkeypatch.setattr(cs, "prior_closure", lambda *a: tmp_path)
    checks = []
    monkeypatch.setattr(cs, "unlit_board", lambda a, b: checks.append(a.shape == b.shape))
    c = SimpleNamespace(
        display=":2", folder=tmp_path, game=1.0, frame=lambda: frame, check=lambda: checks.append("owner")
    )
    cs.acknowledge(c, tmp_path, info)
    assert checks == [True, "owner"]
