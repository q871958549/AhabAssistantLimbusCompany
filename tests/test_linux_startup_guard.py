from __future__ import annotations

import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

if not sys.platform.startswith("linux"):
    pytest.skip("Linux desktop backend", allow_module_level=True)

from module.automation import automation as automation_module
from module.automation import screenshot as screenshot_module
from module.automation.input_handlers import linux_input
from module.game_and_screen.x11_handle import X11Handle


def _set_linux_window(monkeypatch, rect: tuple[int, int, int, int]) -> None:
    handle = SimpleNamespace(
        rect=Mock(return_value=rect),
        bring_window_into_view=Mock(),
    )
    monkeypatch.setattr(screenshot_module.screen, "handle", handle)
    monkeypatch.setattr(linux_input.screen, "handle", handle)


def test_linux_screenshot_returns_none_without_valid_window(monkeypatch) -> None:
    _set_linux_window(monkeypatch, (0, 0, 0, 0))
    monkeypatch.setattr(screenshot_module, "IS_WINDOWS", False)

    capture = Mock(side_effect=AssertionError("截图不应在无窗口时执行"))
    monkeypatch.setattr(screenshot_module.ScreenShot, "take_screenshot_x11", capture)

    assert screenshot_module.ScreenShot.take_screenshot() is None
    capture.assert_not_called()


def test_linux_screenshot_returns_none_for_empty_startup_frame(monkeypatch) -> None:
    _set_linux_window(monkeypatch, (100, 100, 1540, 1180))
    monkeypatch.setattr(screenshot_module, "IS_WINDOWS", False)
    monkeypatch.setattr(
        screenshot_module.ScreenShot,
        "take_screenshot_x11",
        Mock(return_value=Image.new("L", (1440, 1080), 0)),
    )

    assert screenshot_module.ScreenShot.take_screenshot() is None


def test_linux_blank_click_is_skipped_without_window(monkeypatch) -> None:
    _set_linux_window(monkeypatch, (0, 0, 0, 0))
    handler = object.__new__(linux_input.LinuxInput)
    handler.wait_pause = lambda: None
    click = Mock()
    monkeypatch.setattr(linux_input, "pyautogui", SimpleNamespace(click=click))

    assert handler.mouse_click_blank() is False
    click.assert_not_called()


def test_linux_window_match_does_not_accept_aalc_title() -> None:
    expected = X11Handle._normalize_window_name("LimbusCompany")

    assert X11Handle._normalize_window_name("Limbus Company") == expected
    assert X11Handle._normalize_window_name("Ahab Assistant Limbus Company - DEFAULT VERSION") != expected
    assert X11Handle._normalize_window_name("Mofusigil/AhabAssistantLimbusCompany: AALC") != expected


def test_linux_window_lookup_ignores_aalc_window() -> None:
    handle = object.__new__(X11Handle)
    handle._hwnd = 0
    handle._enum_windows_list = []
    handle._enum_windows = lambda: [
        {
            "wid": 101,
            "cls": "AALC.AALC",
            "title": "Ahab Assistant Limbus Company - DEFAULT VERSION",
            "depth": 1,
        },
        {
            "wid": 102,
            "cls": "chromium.Chromium",
            "title": "Mofusigil/AhabAssistantLimbusCompany: AALC",
            "depth": 1,
        },
    ]

    assert X11Handle.init_handle(handle, "LimbusCompany") == 0


def test_linux_init_game_does_not_start_steam_twice(monkeypatch) -> None:
    from tasks.base import script_task_scheme

    game = SimpleNamespace(start_game=Mock())
    screen = SimpleNamespace(init_handle=Mock(return_value=True), set_win=Mock())
    auto = SimpleNamespace(init_input=Mock(), prepare_input=Mock())
    cfg = SimpleNamespace(simulator=False, set_windows=False)

    monkeypatch.setattr(script_task_scheme, "IS_LINUX", True)
    monkeypatch.setattr(script_task_scheme, "game_process", game)
    monkeypatch.setattr(script_task_scheme, "screen", screen)
    monkeypatch.setattr(script_task_scheme, "auto", auto)
    monkeypatch.setattr(script_task_scheme, "cfg", cfg)

    script_task_scheme.init_game()

    game.start_game.assert_not_called()
    screen.init_handle.assert_called_once_with()
    auto.prepare_input.assert_called_once_with()


@pytest.mark.parametrize("gate_changed", [False, True])
def test_linux_team_scroll_uses_input_gate_and_existing_swipe(monkeypatch, gate_changed) -> None:
    handler = object.__new__(linux_input.LinuxInput)
    drag = Mock()
    monkeypatch.setattr(handler, "pos_offset", lambda x, y: (x + 100, y + 200))
    monkeypatch.setattr(handler, "_drag_path", drag)
    monkeypatch.setattr(linux_input, "LinuxInput", lambda: handler)
    monkeypatch.setattr(automation_module, "IS_WINDOWS", False)
    monkeypatch.setattr(
        automation_module,
        "cfg",
        SimpleNamespace(simulator=False, win_input_type="foreground", memory_protection=False),
    )

    auto = object.__new__(automation_module.Automation)
    auto.input_handler = None
    auto._input_lock = threading.RLock()
    auto._interaction_gate = Mock()
    auto._interaction_gate.wait.return_value = True
    auto._interaction_gate.is_set.side_effect = [False, True] if gate_changed else [True]
    auto.init_input()

    auto.mouse_swipe_for_team_scroll(10, 20, duration=0.3, dy=-400, move_back=False)

    assert auto._interaction_gate.wait.call_count == (2 if gate_changed else 1)
    drag.assert_called_once()
    plan = drag.call_args.args[0]
    assert plan[0][0] == (110, 220)
    assert plan[-1][0] == (110, -180)
    assert drag.call_args.kwargs["move_back"] is False


@pytest.mark.parametrize("ready", [(False,), (True, False), (True, True)])
def test_linux_shop_scroll_positions_pointer_inside_one_gate(monkeypatch, ready):
    handler = object.__new__(linux_input.LinuxInput)
    events = []
    backend = SimpleNamespace(moveTo=lambda x, y: events.append(("move", x, y)),
                              scroll=lambda steps: events.append(("scroll", steps)))
    monkeypatch.setattr(linux_input.LinuxInput, "backend", property(lambda self: backend))
    monkeypatch.setattr(handler, "_window_is_ready", Mock(side_effect=ready))
    monkeypatch.setattr(handler, "pos_offset", lambda x, y: (x + 100, y + 200))
    monkeypatch.setattr(handler, "_clamp_to_active_monitor", lambda x, y: (x, y))
    monkeypatch.setattr(handler, "wait_pause", lambda: None)
    monkeypatch.setattr(linux_input, "LinuxInput", lambda: handler)
    monkeypatch.setattr(automation_module, "IS_WINDOWS", False)
    monkeypatch.setattr(automation_module, "cfg",
                        SimpleNamespace(simulator=False, win_input_type="foreground", memory_protection=False))
    auto = object.__new__(automation_module.Automation)
    auto.input_handler = None
    auto._input_lock = threading.RLock()
    auto._interaction_gate = Mock()
    auto._interaction_gate.wait.return_value = True
    auto._interaction_gate.is_set.side_effect = [False, True]
    auto.init_input()
    assert auto.mouse_scroll_at(1710, 700, -6) is all(ready)
    assert auto._interaction_gate.wait.call_count == 2
    assert events == [("move", 1810, 900), ("scroll", -6)][:sum(ready)]


def test_x11_handle_resets_poisoned_display_on_broken_pipe_typeerror() -> None:
    handle = object.__new__(X11Handle)
    handle._hwnd = 0
    handle._enum_windows_list = []
    handle._display_name = ":2"
    closed_calls: list[str] = []
    close_calls: list[str] = []
    fake_inner = SimpleNamespace(close_internal=lambda whom: closed_calls.append(whom))
    handle._disp = SimpleNamespace(display=fake_inner, close=lambda: close_calls.append("close"))
    handle._enum_windows = lambda: (_ for _ in ()).throw(
        TypeError("'BrokenPipeError' object is not subscriptable")
    )

    assert X11Handle.init_handle(handle, "LimbusCompany") == 0
    assert handle._disp is None
    assert handle._display_name is None
    assert closed_calls == ["client"]
    assert close_calls == []


def test_x11_handle_hwnd_property_resets_display_on_broken_pipe_typeerror() -> None:
    handle = object.__new__(X11Handle)
    handle._hwnd = 1234
    handle._display_name = ":2"
    closed_calls: list[str] = []
    fake_inner = SimpleNamespace(close_internal=lambda whom: closed_calls.append(whom))
    fake_disp = SimpleNamespace(display=fake_inner, close=Mock())
    handle._disp = fake_disp
    handle._is_simulator_mode = lambda: False
    handle._window_obj = lambda _wid=None: SimpleNamespace(
        get_attributes=lambda: (_ for _ in ()).throw(TypeError("'BrokenPipeError' object is not subscriptable"))
    )

    def fake_init_handle(*_a, **_kw) -> int:
        handle._hwnd = 0
        return 0

    handle.init_handle = Mock(side_effect=fake_init_handle)

    assert handle.hwnd == 0
    assert handle._disp is None
    assert closed_calls == ["client"]
    fake_disp.close.assert_not_called()
    handle.init_handle.assert_called_once_with()


def test_x11_init_game_handle_no_property_reentry_and_isolated_guard(monkeypatch) -> None:
    import module.game_and_screen.x11_handle as x11_mod

    handle = object.__new__(X11Handle)
    handle._hwnd = 0
    handle._disp = None
    handle._display_name = None
    handle.init_handle = Mock(return_value=0)
    monkeypatch.setattr(x11_mod, "get_isolated_x11_display", lambda: ":2")
    game = SimpleNamespace(check_game_alive=Mock(return_value=False), start_game=Mock())

    assert X11Handle.init_game_handle(handle, "LimbusCompany", game) is False
    assert handle.init_handle.call_count == 1
    game.start_game.assert_not_called()
