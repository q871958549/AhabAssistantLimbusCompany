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


@pytest.mark.parametrize("scale", [1., .75, .5])
@pytest.mark.parametrize("case", ["raised", "lower", "both", "dim", "flat", "ambiguous", "shifted", "extra_slot"])
def test_bright_upper_skill_needs_color_and_edge_contrast_on_standard_bar(monkeypatch, scale, case):
    import cv2

    f = np.full((1440, 2560, 3), 85, np.uint8)
    # An opaque upper icon over a bright stage. The empty lower row
    # remains too bright to satisfy the old darkness heuristic.
    stripe = np.full((81, 90, 3), (187, 40, 13), np.uint8)
    stripe[:, ::5] = 230  # Preserve visible edges after 2:1 area downsampling.
    if case == "flat":
        stripe[:] = (187, 40, 13)
    elif case == "dim":
        stripe //= 2
    if case != "lower":
        f[1030:1111, 1173:1263] = stripe
    if case in ("both", "lower"):
        f[1154:1210, 1173:1263] = stripe[:56]
    bar = {"ambiguous": None, "extra_slot": (7, 8)}.get(case, (7, 7))
    monkeypatch.setattr(eb, "_fielded_bar", lambda _: bar)
    frame = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    x = 1218.5 if case == "shifted" else 1206.5
    assert bool(eb.classify_column_sins_bgr(frame, x, scale)[2]) is (case == "raised")
