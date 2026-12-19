"""Action verification after the first clash forecast."""
from types import SimpleNamespace

import numpy as np
import pytest

from module.expert import extreme_battle as eb

COL = dict(cx=720.0, ribbon_x=772.0, owner_portrait_cx=720.0, is_portrait=True, col_idx=0)


@pytest.mark.parametrize("observed,ok", [
    ([(True, "favorable"), (True, "favorable")], True),
    ([(True, "favorable"), (True, "绝对劣势")], False),
    ([(False, "favorable")], False), ([(True, "unknown")], False),
    ([(True, "favorable"), None], False), ([None], False),
])
def test_switch_requires_two_safe_reads_and_correct_row(monkeypatch, observed, ok):
    captures = iter(observed)
    clicks = []
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "auto", SimpleNamespace(mouse_click=lambda x, y: clicks.append((x, y))))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(captures))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda img, *a: ("lust", "pride", img[0]))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda img, **kw: img[1] if kw["strict"] else "favorable")
    assert eb._try_verified_toggle(COL, 1, 1.0) is ok
    assert clicks[0] == (720, 1025)
    assert len(clicks) == 1 + (not ok and observed[-1] is not None and observed[-1][0])


def test_blank_or_conflicting_banner_cannot_confirm_a_switch():
    blank = np.zeros((1440, 2560, 3), dtype=np.uint8)
    for text in ("", "看不清", "攻击", "优势 绝对劣势"):
        assert eb._classify_ribbon_at_cx_bgr(
            blank, 772, 720, ocr_fn=lambda _: text, strict=True) != "favorable"


@pytest.mark.parametrize("floor,bad,hp,sp,expected", [
    (11, 1, 120, 45, False), (12, 1, 240, 45, False), (12, 3, 240, 45, True),
    (12, 1, 98, 45, True), (12, 1, None, None, False), (13, 1, None, 45, True),
])
def test_ordinary_disadvantage_escalates_only_with_risk(floor, bad, hp, sp, expected):
    assert eb._needs_clash_ego(floor, "劣势", bad, hp, sp) is expected
    assert eb._needs_clash_ego(floor, "绝对劣势", bad, hp, sp)
