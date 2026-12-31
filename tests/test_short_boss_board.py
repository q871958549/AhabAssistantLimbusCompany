"""A shrinking team can leave crossed-out slots in the original seven-slot bar."""

import cv2
import numpy as np
import pytest

from module.expert import battle_receipts as receipts
from module.expert import extreme_battle as battle
from module.expert import screen_state as ss
from module.expert.endgame import wave_care


def shortened(n):
    a = np.zeros((1440, 2560, 3), np.uint8)
    x = {2: 1054, 3: 1211, 4: 1368, 5: 1525}[n]
    a[987:1024, x - 42 : x - 5] = (69, 158, 237)
    for p in (626, x - 62):
        a[1244:1395, p - 6 : p + 7] = (61, 180, 225)
    for i in range(n):
        cx = round(1206.5 + (i - 3) * 162.125)
        a[1364:1405, cx - 67 : cx - 37] = (33, 99, 225)
        a[1360:1409, cx + 19 : cx + 46] = (244, 192, 175)
    for i in range(7 - n):
        p = x + 199 + 162 * i
        a[1243:1386, p - 4 : p + 5] = (9, 9, 187)
    return a, x


@pytest.mark.parametrize("n", [2, 3, 4, 5])
@pytest.mark.parametrize(
    "fault", ["ok", "extra", "start", "red", "posts", "health", "dim", "moved", "empty", "dup", "other"]
)
def test_shifted_controls_accept_exact_short_bar(monkeypatch, n, fault):
    frame, x = shortened(n)
    names = ["START", "胜率", "伤害"]
    points = [(86, 52), (260, 135), (259, 213)]
    if fault == "extra":
        names.append("确认")
    if fault == "dup":
        names[2] = "胜率"
    if fault == "start":
        names[0] = "PAUSE"
    if fault == "red":
        frame[1243:1386, x + 160 : x + 235] = 0
    if fault == "posts":
        frame[1244:1395, x - 70 : x - 50] = 0
    if fault == "health":
        frame[1360:1410, 635:800] = 0
    if fault == "dim":
        frame[987:1024] = 0
    if fault == "moved":
        points[1] = (172, 135)
    if fault == "empty":
        frame = None
    if fault == "other":
        frame = cv2.resize(frame, (1280, 720))
    monkeypatch.setattr(ss, "_safe_ocr", lambda crop: (names, points))
    assert receipts.shifted_gear(frame, 1.0) == ((x, 1121) if fault == "ok" else None)
    if fault == "ok":
        assert battle._detect_orange_gear_center(frame, 1.0) == (x, 1121)
        monkeypatch.setattr(battle, "_dismiss_battle_detail_drawer_if_present", lambda *a: False)
        assert battle._submission_state(frame, 1.0, verify_only=True) == "pending"


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_remove_only_the_gear_at_the_end_of_a_confirmed_chain(monkeypatch, n):
    frame, x = shortened(n)
    monkeypatch.setattr(ss, "_safe_ocr", lambda crop: (["START", "胜率", "伤害"], [(86, 52), (260, 135), (259, 213)]))
    row = [dict(cx=720.125 + i * 162.125, is_portrait=i < n) for i in range(n + 1)]
    assert receipts.trim_empty_gear(frame, 1.0, row) == row[:-1]
    assert receipts.trim_empty_gear(frame, 1.0, row[:-1]) == row[:-1]
    row[-1]["is_portrait"] = True
    assert receipts.trim_empty_gear(frame, 1.0, row) == row
    row[-1]["is_portrait"] = False
    row[-1]["cx"] += 100
    assert receipts.trim_empty_gear(frame, 1.0, row) == row


@pytest.mark.parametrize(
    "wave,turn,hp,bad,expected",
    [
        ("2/2", "8", [193, 322, 335, 336, 237, 200], 2, (210, False)),
        ("2/2", "8", [193, 322, 335, 336, 237, 240], 2, (70, False)),
        ("2/2", "8", [193, 322, 335, 336, 237, 200], 1, (70, False)),
        ("1/2", "6", [114, 302, 336, 242, 180, 332], 0, (145, False)),
        ("1/2", "3", [114, 302, 336, 242, 180, 332], 0, (70, False)),
        ("1/2", "6", [114, None, None, 242], 0, (70, False)),
        ("1/2", "7", [164, 302, 336, 242, 180, 332], 0, (70, False)),
        ("1/2", "6", [None, 0, False, 110], 2, (70, False)),
        ("1/2", "8", [22, 311, 308, 220], 2, (145, True)),
        ("2/2", "8", [51, 53, 290, 311], 3, (190, True)),
    ],
)
def test_noir_prepares_for_wave_two_only_with_enough_health_evidence(wave, turn, hp, bad, expected):
    assert wave_care(15, wave, turn, hp, 70, bad, noir=True) == expected
    assert wave_care(14, wave, turn, hp, 70, bad, noir=True) == (70, False)
    assert wave_care(15, wave, turn, hp, 70, bad, noir=False) == wave_care(15, wave, turn, hp, 70, bad)


@pytest.mark.parametrize("case", ["ok", "moved", "unknown", "missing", "opened", "changed", "same", "new"])
def test_manual_submit_needs_two_matching_shortened_huds(monkeypatch, case):
    a, _ = shortened(3)
    b = a.copy()
    if case == "changed":
        b = shortened(4)[0]
    if case == "same":
        b = a
    if case == "missing":
        b = None
    if case == "new":
        a[:] = 0
    shots = iter((a, b))
    monkeypatch.setattr(ss, "_safe_ocr", lambda crop: (["START", "胜率", "伤害"], [(86, 52), (260, 135), (260, 213)]))
    monkeypatch.setattr(
        battle,
        "_read_wave_turn",
        lambda f, _: ("2/2", "" if case == "unknown" else "12" if f is b and case == "moved" else "11"),
    )
    monkeypatch.setattr(battle, "_safe_color_screenshot", lambda **kw: next(shots))
    monkeypatch.setattr(battle, "_dismiss_battle_detail_drawer_if_present", lambda *a: False)
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (case == "opened", None))
    monkeypatch.setattr(battle.time, "sleep", lambda *a: None)
    frames = []
    assert battle._manual_chain_ready(1.0, frames) is (case == "ok")
    if case == "ok":
        assert len(frames) == 1 and frames[0] is b
    else:
        assert not frames
