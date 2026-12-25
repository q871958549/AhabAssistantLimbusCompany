"""Offline tests verifying page-first return guards in back_init_menu and run_mirror_cycle."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tasks.base import back_init_menu as bim


def _fake_image() -> np.ndarray:
    return np.zeros((1440, 2560, 3), dtype=np.uint8)


def _patch_bim(monkeypatch, texts: list[str], *, found: dict[str, tuple[int, int]] | None = None):
    events: list[tuple[str, object]] = []
    found_map = found or {}
    monkeypatch.setattr(bim, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(bim, "retry", lambda: True)
    monkeypatch.setattr(bim, "handle_mirror_save_prompt", lambda *_a, **_kw: None)
    monkeypatch.setattr(bim, "get_task_stall_timeout", lambda: 5.0)
    monkeypatch.setattr(bim, "ocr", SimpleNamespace(run=lambda _img: SimpleNamespace(txts=list(texts))))
    monkeypatch.setattr(bim.auto, "check_stop", lambda: None)
    monkeypatch.setattr(bim.auto, "get_restore_time", lambda: None)
    monkeypatch.setattr(bim.auto, "sleep", lambda _s: None)
    monkeypatch.setattr(bim.auto, "screenshot", _fake_image())
    monkeypatch.setattr(bim.auto, "take_screenshot", lambda *_a, **_kw: _fake_image())
    monkeypatch.setattr(bim.auto, "mouse_click_blank", lambda: events.append(("blank", None)))
    monkeypatch.setattr(bim.auto, "mouse_click", lambda x, y: events.append(("click_xy", (x, y))))
    monkeypatch.setattr(bim.auto, "key_press", lambda k: events.append(("key", k)))
    monkeypatch.setattr(bim.auto, "find_element", lambda target, **_kw: found_map.get(target))
    monkeypatch.setattr(
        bim.auto,
        "click_element",
        lambda target, **_kw: (events.append(("click", target)) or True) if target in found_map else False,
    )
    return events


def test_back_init_menu_returns_immediately_on_lobby_without_keys(monkeypatch) -> None:
    events = _patch_bim(monkeypatch, ["玻璃窗", "驾驶席", "罪人", "提取"])
    assert bim.back_init_menu(allow_restart=False, preserve_mirror_checks=True) is True
    assert events == []


@pytest.mark.parametrize(
    "texts",
    [
        ["玻璃窗", "驾驶席", "消耗狂气", "购买"],
        ["放弃", "确认"],
    ],
)
def test_back_init_menu_stops_on_danger_without_clicking_or_esc(monkeypatch, texts: list[str]) -> None:
    events = _patch_bim(
        monkeypatch,
        texts,
        found={"home/back_assets.png": (120, 100), "home/window_assets.png": (1600, 1300)},
    )
    assert bim.back_init_menu(allow_restart=False, preserve_mirror_checks=True) is False
    assert events == []


def test_back_init_menu_event_popup_clicks_close_x_only(monkeypatch) -> None:
    events = _patch_bim(
        monkeypatch,
        ["EV062", "Christmas Attendance Check Event", "COMPLETE", "玻璃窗", "驾驶席"],
        found={"home/event_close_x_assets.png": (2313, 328), "home/window_assets.png": (1600, 1300)},
    )
    calls = {"n": 0}
    frames = [
        ["EV062", "Christmas Attendance Check Event", "COMPLETE", "玻璃窗", "驾驶席"],
        ["玻璃窗", "驾驶席", "罪人", "提取"],
    ]

    def fake_ocr(_img):
        res = SimpleNamespace(txts=frames[min(calls["n"], 1)])
        calls["n"] += 1
        return res

    monkeypatch.setattr(bim, "ocr", SimpleNamespace(run=fake_ocr))
    assert bim.back_init_menu(allow_restart=False, preserve_mirror_checks=True) is True
    assert events == [("click_xy", (2313, 328))]


def test_back_init_menu_sinners_uses_window_never_back_or_esc(monkeypatch) -> None:
    events = _patch_bim(
        monkeypatch,
        ["预设#1", "SINICOST", "全人格", "玻璃窗", "驾驶席"],
        found={"home/window_assets.png": (1648, 1320), "home/back_assets.png": (174, 100)},
    )
    calls = {"n": 0}
    frames = [
        ["预设#1", "SINICOST", "全人格", "玻璃窗", "驾驶席"],
        ["玻璃窗", "驾驶席", "罪人", "提取"],
    ]
    monkeypatch.setattr(
        bim,
        "ocr",
        SimpleNamespace(run=lambda _img: SimpleNamespace(txts=frames[min((calls.__setitem__("n", calls["n"] + 1) or calls["n"] - 1), 1)])),
    )
    assert bim.back_init_menu(allow_restart=False, preserve_mirror_checks=True) is True
    assert events == [("click", "home/window_assets.png")]


def test_back_init_menu_identity_list_uses_dedicated_back_template(monkeypatch) -> None:
    events = _patch_bim(
        monkeypatch,
        ["编队#4", "已拥有", "外观投影", "ALL", "SINICOST"],
        found={"home/back_list_assets.png": (132, 120), "home/back_assets.png": (174, 100)},
    )
    calls = {"n": 0}
    frames = [
        ["编队#4", "已拥有", "外观投影", "ALL", "SINICOST"],
        ["玻璃窗", "驾驶席", "罪人", "提取"],
    ]
    monkeypatch.setattr(
        bim,
        "ocr",
        SimpleNamespace(run=lambda _img: SimpleNamespace(txts=frames[min((calls.__setitem__("n", calls["n"] + 1) or calls["n"] - 1), 1)])),
    )
    assert bim.back_init_menu(allow_restart=False, preserve_mirror_checks=True) is True
    assert events == [("click_xy", (132, 120))]


@pytest.mark.parametrize(
    "protected_texts",
    [
        ["事件选项", "判定", "优势", "选择"],
        ["探索完成", "探索结果"],
    ],
)
def test_safe_page_guard_blocks_esc_and_back_on_protected_pages(monkeypatch, protected_texts: list[str]) -> None:
    fake_auto = SimpleNamespace(screenshot=_fake_image())
    fake_ocr = SimpleNamespace(run=lambda _img: SimpleNamespace(txts=protected_texts))
    assert bim.safe_page_guard(fake_auto, fake_ocr, "press_esc") is False
    assert bim.safe_page_guard(fake_auto, fake_ocr, "click_back_template") is False
    assert bim.safe_page_guard(fake_auto, fake_ocr, "click_window") is False


def test_run_mirror_cycle_ensure_in_lobby_does_not_press_esc_on_danger(monkeypatch) -> None:
    from scripts.ops import run_mirror_cycle as rmc

    keys: list[str] = []
    fake_auto = SimpleNamespace(
        screenshot=_fake_image(),
        take_screenshot=lambda: _fake_image(),
        find_element=lambda target, **_kw: (10, 10) if isinstance(target, list) else None,
        input_handler=SimpleNamespace(key_press=lambda k: keys.append(k)),
    )
    monkeypatch.setattr(
        rmc,
        "_load_runtime",
        lambda: {"auto": fake_auto, "back_init_menu": lambda **_kw: False},
    )
    monkeypatch.setattr(bim, "ocr", SimpleNamespace(run=lambda _img: SimpleNamespace(txts=["消耗狂气", "购买"])))
    assert rmc._ensure_in_lobby() is False
    assert keys == []
