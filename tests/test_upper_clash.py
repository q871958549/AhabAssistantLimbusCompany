"""Do not let the lower-slot projection hide a red upper warning."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from module.expert import extreme_battle as eb


def _frame(i, *, color=(0, 0, 240), style="text"):
    # Independent screen positions from F5 T11 and T13; six strokes across four glyphs.
    target = (839, 975, 1111)[i], 1128
    icon = np.zeros((24, 88, 3), dtype=np.uint8)
    for x in (14, 25, 35, 46, 57, 68):
        icon[5:19, x : x + 7] = color
    if style == "solid":
        icon[5:19, 12:76] = color
    if style == "right":
        icon[:, :48] = 0
    if style == "band":
        icon[:5, 10:78] = color
    m = cv2.getRotationMatrix2D((44, 12), 25.0, 1.0)
    m[:, 2] += np.array(target) - (44, 12)
    return cv2.warpAffine(icon, m, (2560, 1440))


@pytest.mark.parametrize("i", [0, 1, 2])
@pytest.mark.parametrize("strict", [True, False])
def test_offset_upper_label_overrides_only_a_proven_active_row(monkeypatch, i, strict):
    f = _frame(i)
    x = (720.1, 882.2, 1044.4)[i]
    monkeypatch.setattr(eb, "_fielded_bar", lambda f: (7, 7))
    monkeypatch.setattr(eb, "_bright_upper_skill", lambda *a: True)
    monkeypatch.setattr(eb.receipts, "ego_badge", lambda *a: False)
    monkeypatch.setattr(
        eb, "_default_ocr_text", lambda crop, *a, **kw: "绝对劣势" if crop.shape == (132, 408, 3) else ""
    )
    assert eb._classify_ribbon_at_cx_bgr(f, eb._perspective_ribbon_x_1440(x), x, strict=strict) == "绝对劣势"


@pytest.mark.parametrize(
    "case",
    [
        "no_bar",
        "short_bar",
        "extra",
        "shifted",
        "lower",
        "unopposed",
        "other_projection",
        "badge",
        "orange",
        "white",
        "gold",
        "solid",
        "right",
        "band",
        "empty",
        "unreadable",
        "favorable",
        "partial",
        "conflict",
        "blank",
        "small",
    ],
)
def test_upper_warning_cannot_authorize_from_color_or_a_different_lane(monkeypatch, case):
    f = _frame(
        1,
        color={"orange": (0, 135, 245), "white": (255, 255, 255), "gold": (0, 224, 246)}.get(case, (0, 0, 240)),
        style=case,
    )
    if case == "empty":
        f[:] = 0
    scale = 1.0
    if case == "small":
        scale = 0.5
        f = f[::2, ::2]
    x = 885 if case == "shifted" else 882.2
    ribbon = 970 if case == "other_projection" else eb._perspective_ribbon_x_1440(x)
    monkeypatch.setattr(
        eb, "_fielded_bar", lambda f: {"no_bar": None, "short_bar": (5, 7), "extra": (7, 8)}.get(case, (7, 7))
    )
    monkeypatch.setattr(eb, "_bright_upper_skill", lambda *a: case != "lower")
    monkeypatch.setattr(eb.receipts, "ego_badge", lambda *a: case == "badge")
    calls = []

    def ocr(crop, *args, **kwargs):
        if crop.shape != (132, 408, 3):
            return ""
        calls.append(1)
        return {
            "unreadable": "绝对纺势",
            "favorable": "绝对优势",
            "partial": "劣势",
            "conflict": "优势 绝对劣势",
            "blank": "",
        }.get(case, "绝对劣势")

    monkeypatch.setattr(eb, "_default_ocr_text", ocr)
    result = eb._classify_ribbon_at_cx_bgr(
        f,
        ribbon,
        x,
        scale=scale,
        strict=True,
        unopposed_only=case == "unopposed",
        expected_row=0 if case == "lower" else 1,
    )
    assert result != "绝对劣势"
    assert len(calls) == int(case in ("unreadable", "favorable", "partial", "conflict", "blank"))
