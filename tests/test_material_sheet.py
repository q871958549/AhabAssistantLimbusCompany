"""A modal over a live seven-slot board is never evidence of a submitted turn."""

from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest
from PIL import Image

from module.expert import material_sheet as sheet
from module.expert import screen_state as ss


def image():
    frame = np.zeros((1440, 2560, 3), np.uint8)
    for x in (1082, 1400):
        frame[969:1012, x : x + 70] = (139, 187, 216)
    frame[724:740, 938:1200] = (213, 210, 0)
    frame[468:546, 841:893] = (7, 3, 186)
    return frame


def words():
    return (
        [
            "状态效果",
            "活体材料",
            "强度",
            "层数",
            "最大层数：20",
            "-特殊充能",
            "-本效果强度与层数的增减同样受普通充能影响",
            "-回合结束时，本效果的层数减少1层",
            "累计消耗层数：0",
            "铁处女",
            "确认",
        ],
        [
            (521, 75),
            (264, 314),
            (732, 318),
            (852, 318),
            (292, 372),
            (258, 415),
            (492, 457),
            (422, 498),
            (302, 582),
            (244, 749),
            (555, 820),
        ],
    )


@pytest.mark.parametrize(
    "issue", ["ok", "jpeg", "wrong", "question", "pay", "weak", "mixed", "unknown", "dim", "cyan", "duplicate", "shift"]
)
def test_only_live_material_tooltip(monkeypatch, issue):
    a = image()
    labels, points = words()
    if issue == "jpeg":
        labels[3] = "1层数3"
    if issue == "wrong":
        labels[1] = "保存"
    if issue == "question":
        labels[6] = "是否继续"
    if issue == "pay":
        labels[7] = "是否领取奖励"
    if issue == "weak":
        a[469:546] = 0
    if issue == "mixed":
        labels[-2] = "取消"
    if issue == "unknown":
        labels[-1] = "确定"
    if issue == "dim":
        a[969:1012] = 0
    if issue == "cyan":
        a[724:740] = 0
    if issue == "duplicate":
        labels.append("确认")
        points.append((555, 820))
    if issue == "shift":
        points[-1] = (448, 820)
    monkeypatch.setattr(ss, "_safe_ocr", lambda *a, **kw: (labels, points))
    good = issue in ("ok", "jpeg")
    assert ss.trial_status_target(a) == ((1315, 990) if good else None)
    if good:
        assert ss.trial_status_layout(a)
        assert sheet.quick(Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)))


@pytest.mark.parametrize("fault", ["ok", "expired", "new", "refused", "other", "weak", "duplicate"])
def test_one_live_close_and_no_battle_key(monkeypatch, fault):
    from tasks.battle import mirror_sheet

    a = image()
    b = a if fault == "duplicate" else a.copy()
    pending = iter([a, b])
    sent = []
    marks = iter([("1/1", "2"), ("1/1", "3" if fault == "new" else "2")])
    monkeypatch.setattr(mirror_sheet, "capture", lambda: next(pending))
    monkeypatch.setattr(mirror_sheet, "target", lambda frame: None if fault == "weak" else (1315, 990))
    monkeypatch.setattr(mirror_sheet, "marker", lambda f: next(marks))
    displays = iter([":2", ":3" if fault == "other" else ":2"])
    monkeypatch.setattr(mirror_sheet, "display", lambda: next(displays))
    auto = NS(
        check_stop=lambda: None,
        mouse_click_settled=lambda *args, **kw: sent.append((args, kw)) is None and fault != "refused",
    )
    budget = NS(expired=fault == "expired", last_marker=(1, 1, 2))
    used = set()
    assert mirror_sheet.dismiss(auto, budget, used) == (fault == "ok")
    assert len(sent) == int(fault in ("ok", "refused"))
    if sent:
        assert sent == [((1315, 990), {"isolated": ":2"})]
        assert ("1/1", "2") in used


@pytest.mark.parametrize(
    "issue", ["ok", "other_game", "unknown", "other_display", "busy", "danger", "wrong_wave", "nested", "missing"]
)
def test_coordinator_must_recognize_specific_live_sheet(monkeypatch, issue):
    from scripts.ops import farm_material as gate
    from scripts.ops import mirror_recovery as rc

    screen = dict(
        display=":2",
        scene="battle",
        source="live_display",
        display_alive=True,
        danger_flags=[],
        processes=dict(ops_runners=[], limbus=[dict(pid=234)]),
        floor_hint=None,
        wave_hint=None,
        ocr_items=[dict(text=t) for t in ("状态效果", "活体材料", "特殊充能", "确认")],
    )
    monkeypatch.setattr(rc, "current_game_start", lambda **kw: 12 if issue == "other_game" else 11)
    if issue == "unknown":
        screen["scene"] = "unknown"
    if issue == "other_display":
        screen["display"] = ":3"
    if issue == "busy":
        screen["processes"]["ops_runners"].append(dict(pid=1))
    if issue == "danger":
        screen["danger_flags"] = ["has_abandon_button"]
    if issue == "wrong_wave":
        screen["wave_hint"] = "WAVE 2/3"
    if issue == "nested":
        screen["ocr_items"].append(dict(text="是否购买"))
    if issue == "missing":
        screen["ocr_items"].pop()
    if issue == "ok":
        gate._sheet(screen, {gate.KEY: dict(game=11)}, ":2")
    else:
        with pytest.raises(rc.RecoveryDenied):
            gate._sheet(screen, {gate.KEY: dict(game=11)}, ":2")


@pytest.mark.parametrize("fault", ["ok", "still_open", "other_turn", "changed", "low", "refused"])
def test_only_one_status_acknowledgement_before_farm_handoff(monkeypatch, tmp_path, fault):
    from scripts.ops import farm_material as gate
    from scripts.ops import mirror_recovery as rc
    from tasks.battle import mirror_sheet

    proof = {"modules_before": 19 if fault == "low" else 33, "last_progress_at": 1}
    events = []
    auto = NS(
        check_stop=lambda: None,
        mouse_click_settled=lambda *args, **kw: events.append(args) is None and fault != "refused",
        sleep=lambda t: None,
    )
    monkeypatch.setattr(gate, "_pair", lambda *a, **kw: ((1315, 990), image()))
    monkeypatch.setattr(gate, "_owner", lambda *a: None)
    monkeypatch.setattr(gate, "_same", lambda *a, **kw: fault != "changed")
    monkeypatch.setattr(rc, "inspect_screen", lambda **kw: ({"scene": "battle", "display": ":2", "ocr_items": []}, 0))
    monkeypatch.setattr(rc, "check_screen", lambda *a: None)
    monkeypatch.setattr(rc, "record_resume", lambda *a: events.append("verified"))
    monkeypatch.setattr(cv2, "imread", lambda *a: image() if fault == "still_open" else np.zeros_like(image()))
    monkeypatch.setattr(mirror_sheet, "marker", lambda *a: ("1/1", "3" if fault == "other_turn" else "2"))
    args = (tmp_path, tmp_path, proof, {}, ":2", auto, None, 20)
    if fault == "ok":
        assert gate.land(*args) == (True, 33)
        assert proof["verified_hud"] == ["WAVE 1/1", 2]
        assert events == [(1315, 990), "verified"]
    else:
        with pytest.raises(rc.RecoveryDenied):
            gate.land(*args)
        assert events == ([] if fault == "low" else [(1315, 990)])
