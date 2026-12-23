"""Regression tests for >=10-slot expanded battle gear/crop detection and RapidOCR log filter."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from module.expert import extreme_battle as eb
from module.ocr.ocr import _EmptyDetectionFilter


def _paint_orange_box(frame: np.ndarray, cx: int, cy: int, half: int = 30) -> None:
    # BGR matching orange mask: R>180, 85<G<175, B<80, R-B>100
    frame[cy - half : cy + half, cx - half : cx + half] = (20, 130, 235)


def test_expanded_12_slot_board_picks_real_gear_and_crops_buttons(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    _paint_orange_box(frame, 1875, 1165, half=35)  # decoy orange hit/effect blob
    _paint_orange_box(frame, 2226, 1103, half=40)  # real shifted START gear on 12-slot bar

    seen_shapes: list[tuple[int, int]] = []
    monkeypatch.setattr(eb, "_compact_lit_gear", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb, "_fielded_bar", lambda _f: (7, 12))
    monkeypatch.setattr("module.expert.screen_state.trial_status_layout", lambda _f: False)
    monkeypatch.setattr("module.expert.screen_state.detect_battle_detail_drawer_bgr", lambda _f: (False, []))

    def fake_ocr(crop: np.ndarray, **_kw) -> str:
        seen_shapes.append(crop.shape[:2])
        return "START 胜率 伤害"

    monkeypatch.setattr(eb, "_default_ocr_text", fake_ocr)

    gear = eb._detect_orange_gear_center(frame, 1.0)
    assert gear is not None
    assert abs(gear[0] - 2226) <= 2
    assert abs(gear[1] - 1103) <= 2

    crop = eb._battle_button_crop(frame, 1.0, gear)
    assert crop.shape[:2] == (320, 2520 - (gear[0] - 120))

    assert eb._selection_buttons(frame, 1.0) is True
    assert eb._wheel_board_visible(frame, 1.0, drawer_checked=True) is True
    assert seen_shapes and seen_shapes[-1] == crop.shape[:2]


def test_standard_7_slot_board_keeps_legacy_gear_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    _paint_orange_box(frame, 1875, 1165, half=35)
    _paint_orange_box(frame, 2226, 1103, half=40)

    monkeypatch.setattr(eb, "_compact_lit_gear", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb, "_fielded_bar", lambda _f: (7, 7))

    gear = eb._detect_orange_gear_center(frame, 1.0)
    assert gear is not None
    assert abs(gear[0] - 1875) <= 2
    assert abs(gear[1] - 1165) <= 2

    legacy_crop = eb._battle_button_crop(frame, 1.0, gear)
    assert legacy_crop.shape[:2] == (1405 - 1030, 2260 - 1920)


def test_empty_detection_filter_only_drops_empty_det_warnings() -> None:
    flt = _EmptyDetectionFilter()
    rec_empty = logging.LogRecord(
        name="RapidOCR",
        level=logging.WARNING,
        pathname="main.py",
        lineno=118,
        msg="The text detection result is empty",
        args=(),
        exc_info=None,
    )
    rec_real = logging.LogRecord(
        name="RapidOCR",
        level=logging.WARNING,
        pathname="main.py",
        lineno=118,
        msg="ONNXRuntime session error",
        args=(),
        exc_info=None,
    )
    assert flt.filter(rec_empty) is False
    assert flt.filter(rec_real) is True
