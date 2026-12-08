from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux X11 input backend")
def test_x11_mouse_click_uses_pyautogui_for_move_and_click(monkeypatch) -> None:
    """X11 must use the original pyautogui path instead of split XTEST injection."""

    clicks = []
    fake_pyautogui = ModuleType("pyautogui")
    fake_pyautogui.FAILSAFE = False
    fake_pyautogui.click = lambda *args, **_kwargs: clicks.append(args)
    fake_pyautogui.position = lambda: (0, 0)
    fake_pyautogui.moveTo = Mock()
    fake_pyautogui.mouseDown = Mock()
    fake_pyautogui.mouseUp = Mock()
    fake_pyautogui.scroll = Mock()
    fake_pyautogui.press = Mock()
    fake_pyperclip = ModuleType("pyperclip")

    automation_module = ModuleType("module.automation")
    automation_module.__path__ = ["module/automation"]
    config_module = ModuleType("module.config")
    config_module.cfg = SimpleNamespace(set_win_size=1080)
    logger_module = ModuleType("module.logger")
    logger_module.log = SimpleNamespace(
        debug=lambda *_args, **_kwargs: None,
        warning=lambda *_args, **_kwargs: None,
        info=lambda *_args, **_kwargs: None,
    )
    screen_module = ModuleType("module.game_and_screen")
    screen_module.screen = SimpleNamespace(
        handle=SimpleNamespace(rect=lambda _client: (100, 200, 1540, 1280))
    )

    monkeypatch.setitem(sys.modules, "pyautogui", fake_pyautogui)
    monkeypatch.setitem(sys.modules, "pyperclip", fake_pyperclip)
    monkeypatch.setitem(sys.modules, "module.automation", automation_module)
    monkeypatch.setitem(sys.modules, "module.config", config_module)
    monkeypatch.setitem(sys.modules, "module.logger", logger_module)
    monkeypatch.setitem(sys.modules, "module.game_and_screen", screen_module)
    monkeypatch.delitem(sys.modules, "module.automation.input_handlers.linux_input", raising=False)

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")

    linux_input = importlib.import_module("module.automation.input_handlers.linux_input")
    handler = object.__new__(linux_input.LinuxInput)
    handler.wait_pause = lambda: None

    assert handler.mouse_click(10, 20) is True
    assert clicks == [(110, 220)]


def _load_search_road(monkeypatch, *, keyboard_nav: bool = True):
    """Import tasks.mirror.search_road with isolated fake automation, config, and retry stubs."""
    drag_calls: list[tuple[float, float, float, float, float]] = []
    key_calls: list[str] = []

    class FakeAuto:
        def __init__(self) -> None:
            self.find_results: list[object] = []
            self.click_results: list[bool] = []

        def find_element(self, *_args, **_kwargs):
            return self.find_results.pop(0) if self.find_results else None

        def click_element(self, *_args, **_kwargs):
            return self.click_results.pop(0) if self.click_results else False

        def mouse_drag(self, x, y, drag_time=0.1, dx=0, dy=0, **_kwargs):
            drag_calls.append((x, y, dx, dy, drag_time))

        def mouse_to_blank(self, *_args, **_kwargs):
            return None

        def key_press(self, key, *_args, **_kwargs):
            key_calls.append(key)

        def get_restore_time(self):
            return None

        def take_screenshot(self, **_kwargs):
            return object()

    fake_auto = FakeAuto()

    automation_mod = ModuleType("module.automation")
    automation_mod.auto = fake_auto

    config_mod = ModuleType("module.config")
    config_mod.cfg = SimpleNamespace(set_win_size=1440, mirror_keyboard_navigation=keyboard_nav)

    logger_mod = ModuleType("module.logger")
    logger_mod.log = SimpleNamespace(
        debug=lambda *_args, **_kwargs: None,
        warning=lambda *_args, **_kwargs: None,
        info=lambda *_args, **_kwargs: None,
    )

    my_error_mod = ModuleType("module.my_error.my_error")

    class InputAttributeError(Exception):
        pass

    my_error_mod.InputAttributeError = InputAttributeError

    retry_mod = ModuleType("tasks.base.retry")
    retry_mod.retry = lambda *_args, **_kwargs: True
    retry_mod.check_times = lambda *_args, **_kwargs: False

    monkeypatch.setitem(sys.modules, "cv2", ModuleType("cv2"))
    monkeypatch.setitem(sys.modules, "module.automation", automation_mod)
    monkeypatch.setitem(sys.modules, "module.config", config_mod)
    monkeypatch.setitem(sys.modules, "module.logger", logger_mod)
    monkeypatch.setitem(sys.modules, "module.my_error.my_error", my_error_mod)
    monkeypatch.setitem(sys.modules, "tasks.base.retry", retry_mod)
    monkeypatch.delitem(sys.modules, "tasks.mirror.search_road", raising=False)

    mod = importlib.import_module("tasks.mirror.search_road")
    monkeypatch.setattr(mod, "sleep", lambda _sec: None)
    return mod, fake_auto, drag_calls, key_calls


def test_pan_bus_skips_drag_when_already_in_safe_zone(monkeypatch) -> None:
    """Bus already within Hard Mode safe bounds must not emit any map drags."""
    mod, _auto, drag_calls, _key_calls = _load_search_road(monkeypatch)

    pos = mod._pan_bus_into_safe_zone(
        (700, 700),
        target_x=420,
        target_y=690,
        x_bounds=(180, 1300),
        y_bounds=(280, 1120),
        scale=1.0,
        start_time=0.0,
        max_drags=3,
    )
    assert pos == (700, 700)
    assert drag_calls == []


def test_pan_bus_damps_clamps_and_stops_on_border_stall(monkeypatch) -> None:
    """Large offsets are damped/clamped inside the viewport and abort on border stalls."""
    mod, fake_auto, drag_calls, _key_calls = _load_search_road(monkeypatch)
    fake_auto.find_results = [(2200, 700)]

    pos = mod._pan_bus_into_safe_zone(
        (2200, 700),
        target_x=420,
        target_y=690,
        x_bounds=(180, 1300),
        y_bounds=(280, 1120),
        scale=1.0,
        start_time=0.0,
        max_drags=3,
    )
    assert pos == (2200, 700)
    assert len(drag_calls) == 1
    sx, sy, dx, dy, _dt = drag_calls[0]
    assert abs(dx) <= 420
    assert abs(dy) <= 360
    assert 360 <= sx <= 2200 and 360 <= sx + dx <= 2200
    assert 280 <= sy <= 1100 and 280 <= sy + dy <= 1100


def test_pan_bus_undoes_drag_when_bus_leaves_screen(monkeypatch) -> None:
    """When dragging pushes the Bus off-screen, a damped reverse drag recovers it."""
    mod, fake_auto, drag_calls, _key_calls = _load_search_road(monkeypatch)
    fake_auto.find_results = [None, (900, 690)]

    pos = mod._pan_bus_into_safe_zone(
        (1600, 690),
        target_x=420,
        target_y=690,
        x_bounds=(180, 1300),
        y_bounds=(280, 1120),
        scale=1.0,
        start_time=0.0,
        max_drags=3,
    )
    assert pos == (900, 690)
    assert len(drag_calls) == 2
    assert drag_calls[1][2] > 0  # Reversed sign compared to negative initial dx


def test_search_road_from_road_map_recovers_without_nonetype_crash(monkeypatch) -> None:
    """Off-screen Bus triggers keyboard recovery or clean empty return without TypeError."""
    mod, fake_auto, drag_calls, key_calls = _load_search_road(monkeypatch, keyboard_nav=True)
    # 1) Initial off-screen Bus recovers via Enter after keyboard navigation
    fake_auto.click_results = [False, True]
    fake_auto.find_results = [None, None]
    assert mod.search_road_from_road_map(hard_mode=True) == (True, True)
    assert "left" in key_calls and "right" in key_calls

    # 2) Even if Bus stays invisible everywhere, returns ([], []) with no TypeError
    drag_calls.clear()
    key_calls.clear()
    fake_auto.click_results = [False, False, False, False]
    fake_auto.find_results = [None] * 10
    assert mod.search_road_from_road_map(hard_mode=True) == ([], [])
    assert len(drag_calls) == 2
