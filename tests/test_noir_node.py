"""The occupied encounter has one action, never another keyboard route."""

from types import SimpleNamespace as Record

import cv2
import numpy as np
import pytest
from PIL import Image

from scripts.ops import inspect_screen
from scripts.ops import mirror_noir_node as n
from scripts.ops import mirror_noir_opening as gate
from scripts.ops import mirror_recovery as r
from scripts.ops.mirror_state import write_json


def test_only_one_visible_bus_and_the_same_icons_roster_and_balance(tmp_path):
    frame = np.zeros((1440, 2560), np.uint8)
    rng = np.random.default_rng(32)
    frame[40:129, 1934:2314] = rng.integers(0, 255, (89, 380), np.uint8)
    frame[1255:1405, 340:2170] = rng.integers(0, 255, (150, 1830), np.uint8)
    template = cv2.imread(str(n._BUS), 0)
    h, w = template.shape
    frame[420 : 420 + h, 800 : 800 + w] = template
    frame[595:649, 767:885] = rng.integers(0, 255, (54, 118), np.uint8)
    assert n._bus(frame) == (800 + w // 2, 420 + h // 2, 1.0)
    assert n._matching_bus(frame, frame.copy())
    for box in ((595, 649, 767, 885), (1255, 1405, 340, 2170), (40, 129, 1934, 2314), (420, 420 + h, 800, 800 + w)):
        top, bottom, x, y = box
        other = frame.copy()
        other[top:bottom, x:y] = 0
        assert n._matching_bus(frame, other) is None
    other = frame.copy()
    other[420 : 420 + h, 1300 : 1300 + w] = template
    assert n._bus(other) is None
    assert not n.same_node(tmp_path / "no-such-image", tmp_path / "other")


@pytest.mark.parametrize(
    "issue",
    [
        None,
        "other_game",
        "old_attempt",
        "reused",
        "receipt",
        "changed",
        "occupied",
        "door_drift",
        "hidden",
        "dialog",
        "stale",
        "failed_click",
        "failed_enter",
        "unknown",
        "low",
        "no_door",
        "no_legend",
        "missing_pack",
        "wrong_map",
        "deselected",
        "wrong_roster",
        "old_copy",
    ],
)
def test_two_reads_each_before_bus_and_ordinary_door(tmp_path, monkeypatch, issue):
    src, out = tmp_path / "source", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    events = []
    ledger = Record(floors={}, record=lambda floor, action, **kw: events.append((floor, action, kw)))
    calls = []
    info = dict(
        floor=1,
        resumed_scene="mirror_map",
        confirmed_pack="宅邸",
        started_at=500,
        interrupted_at=601,
        noir_opening={"original_start": 200},
    )
    write_json(out / "recovery.json", {} if issue == "receipt" else info)
    advisor = Record(confirmed_pack=(1, "地震" if issue == "missing_pack" else "宅邸"), decision_ledger=ledger)
    mirror = Record(floor=1, noir_lineup=Record(evidence={"state": "pending"}), expert_advisor=advisor)
    if issue == "wrong_roster":
        mirror.noir_lineup.evidence["state"] = "reserves"
    if issue == "deselected":
        mirror.noir_lineup = None
    if issue == "reused":
        ledger.floors[1] = {"routes": [{}]}
    monkeypatch.setattr(n.time, "time", lambda: 602 if issue != "old_attempt" else 2700)
    monkeypatch.setattr(n.mirror_repair, "_files", lambda *_: [src, out])
    monkeypatch.setattr(n.managed_display, "active", lambda: ":2")
    monkeypatch.setattr(r, "current_game_start", lambda: 300 if issue == "other_game" else 100)
    monkeypatch.setattr(gate, "_matches_files", lambda *_: issue != "changed")
    monkeypatch.setattr(n, "_matching_bus", lambda *_: None if issue == "wrong_map" else (938, 528, 1))
    shot = Image.new("L", (2560, 1440))
    shot.save(src / "unverified_after.png")
    frames = []

    def capture():
        frames.append(shot if issue == "stale" else shot.copy())
        return frames[-1]

    def click(x, y, isolated):
        assert isolated == ":2"
        calls.append((x, y))
        return not ((issue == "failed_click" and len(calls) == 1) or (issue == "failed_enter" and len(calls) == 2))

    def locate(name, **kw):
        if name == n._ENTER and ((calls and issue != "no_door") or issue == "occupied"):
            return (2212 if issue == "door_drift" and len(frames) == 4 else 2200, 1084)
        if name.endswith("/legend_assets.png"):
            return issue != "no_legend"
        return issue == "dialog" and len(frames) == 2

    def ocr(*args, **kw):
        words = ["常规遭遇战", "进入战斗"]
        if issue == "hidden":
            words += ["次元反转"]
        if issue == "unknown":
            words = ["未知界面"]
        return [dict(text=s, score=0.1 if issue == "low" else 0.98) for s in words]

    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", ocr)
    auto = Record(
        take_screenshot=capture,
        mouse_click_settled=click,
        find_element=locate,
        check_stop=lambda: None,
        sleep=lambda _: None,
    )
    if issue == "old_copy":
        shot.save(out / "noir_bus1.png")
    if issue is None:
        n.enter(mirror, auto, src, out, info, ":2")
        assert calls == [(938, 528), (2200, 1084)]
        assert len(frames) == 4 and events[-1] == (1, "route_click", dict(clicked=True))
        assert events[0][2]["direction"] == "current"
        assert events[0][2]["path"] == ["normal_battle"]
    else:
        with pytest.raises(r.RecoveryDenied):
            n.enter(mirror, auto, src, out, info, ":2")
        assert not events
        if issue == "failed_enter":
            assert calls == [(938, 528), (2200, 1084)]
        elif issue in ("failed_click", "hidden", "unknown", "low", "no_door", "door_drift"):
            assert calls == [(938, 528)]
        else:
            assert not calls
