from __future__ import annotations

import base64
import runpy
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

if not sys.platform.startswith("linux"):
    pytest.skip("Linux desktop integration", allow_module_level=True)

from app import linux_toast, windows_toast
from module import hotkey_listener, platform_compat, system_actions
from module.automation.input_handlers import linux_input
from utils import schedule_helper, utils


@pytest.fixture(autouse=True)
def use_x11_input(monkeypatch):
    monkeypatch.setattr(linux_input, "is_wayland_session", lambda: False)


@pytest.mark.parametrize("failure_at_start", [False, True])
def test_drag_failure_never_leaves_mouse_pressed(monkeypatch, failure_at_start):
    monkeypatch.setattr(linux_input.screen, "handle", SimpleNamespace(rect=lambda _: (100, 200, 1540, 1280)))
    backend = SimpleNamespace(
        moveTo=Mock(side_effect=[RuntimeError("move failed")] if failure_at_start else [None, RuntimeError("move failed")]),
        mouseDown=Mock(), mouseUp=Mock(),
    )
    monkeypatch.setattr(linux_input, "pyautogui", backend)
    handler = object.__new__(linux_input.LinuxInput)
    with pytest.raises(RuntimeError, match="move failed"):
        handler._drag_path([((110, 220), 0), ((210, 220), 0.2)], move_back=False)
    assert backend.mouseDown.call_count == (0 if failure_at_start else 1)
    assert backend.mouseUp.call_count == (0 if failure_at_start else 1)



def test_drag_failed_press_still_attempts_release(monkeypatch):
    monkeypatch.setattr(linux_input.screen, "handle", SimpleNamespace(rect=lambda _: (100, 200, 1540, 1280)))
    backend = SimpleNamespace(moveTo=Mock(), mouseDown=Mock(side_effect=RuntimeError("press failed")), mouseUp=Mock())
    monkeypatch.setattr(linux_input, "pyautogui", backend)
    handler = object.__new__(linux_input.LinuxInput)
    with pytest.raises(RuntimeError, match="press failed"):
        handler._drag_path([((110, 220), 0), ((210, 220), 0.2)], move_back=False)
    backend.mouseUp.assert_called_once()


def test_windows_notification_still_uses_original_template(monkeypatch):
    monkeypatch.setattr(windows_toast, "IS_WINDOWS", True)
    monkeypatch.setattr(windows_toast, "IMPORT_SUCCESS", True)
    windows = Mock(return_value=True)
    linux = Mock()
    monkeypatch.setattr(windows_toast, "_send_template_toast", windows)
    monkeypatch.setattr(linux_toast, "send_linux_toast", linux)
    assert windows_toast.send_toast("title", "body", template=windows_toast.TemplateToast.NormalTemplate)
    windows.assert_called_once()
    linux.assert_not_called()


@pytest.mark.parametrize("action,custom_callback", [("close", False), ("confirm", False), ("close", True)])
def test_linux_notification_buttons_use_original_actions(monkeypatch, action, custom_callback):
    monkeypatch.setattr(linux_toast.shutil, "which", lambda _: "/usr/bin/notify-send")
    monkeypatch.setattr(linux_toast.threading, "Thread", lambda target, **_: SimpleNamespace(start=target))
    run = Mock(return_value=subprocess.CompletedProcess([], 0, action + "\n", ""))
    monkeypatch.setattr(linux_toast.subprocess, "run", run)
    emit, callback = Mock(), Mock()
    monkeypatch.setattr(linux_toast, "mediator", SimpleNamespace(kill_signal=SimpleNamespace(emit=emit)))
    assert linux_toast.send_linux_toast(
        "title", ["line 1", "line 2"], "AALC", "", windows_toast.TemplateToast.NormalTemplate,
        callback if custom_callback else None,
    )
    assert "--wait" in run.call_args.args[0]
    assert run.call_args.args[0][-2:] == ["title", "line 1\nline 2"]
    assert emit.call_count == int(action == "close" and not custom_callback)
    if custom_callback:
        callback.assert_called_once_with(action)


def test_linux_notification_reports_missing_backend(monkeypatch):
    monkeypatch.setattr(linux_toast.shutil, "which", lambda _: None)
    assert not linux_toast.send_linux_toast("title", "body", "AALC", "", windows_toast.TemplateToast.NoneTemplate, None)


def test_hotkey_unavailable_backend_can_start_and_stop(monkeypatch):
    # The module-level import can cache the real X11 backend even with a stub parent.
    monkeypatch.delitem(sys.modules, "pynput.keyboard", raising=False)
    monkeypatch.setitem(sys.modules, "pynput", ModuleType("pynput"))
    module = runpy.run_path(hotkey_listener.__file__)
    assert module["keyboard"] is None
    listener = module["ExactGlobalHotKeys"]({"<ctrl>+x": Mock()})
    listener.start()
    listener.stop()
    listener.join()


def test_hotkey_requires_exact_modifiers_and_ignores_injected_input(monkeypatch):
    class Listener:
        def __init__(self, **_kwargs):
            pass

        def canonical(self, key):
            return key

    keyboard = SimpleNamespace(
        Key=SimpleNamespace(alt="alt", alt_gr="alt_gr", cmd="cmd", ctrl="ctrl", shift="shift"),
        Listener=Listener,
        HotKey=SimpleNamespace(parse=lambda _: ["ctrl", "x"]),
    )
    pynput = ModuleType("pynput")
    pynput.keyboard = keyboard
    monkeypatch.setitem(sys.modules, "pynput", pynput)
    module = runpy.run_path(hotkey_listener.__file__)
    callback = Mock()
    listener = module["ExactGlobalHotKeys"]({"<ctrl>+x": callback})
    listener._on_press("ctrl")
    listener._on_press("shift")
    listener._on_press("x")
    callback.assert_not_called()
    listener._on_release("shift")
    listener._on_press("x", injected=True)
    callback.assert_not_called()
    listener._on_press("x")
    callback.assert_called_once_with()


def test_linux_secrets_persist_are_randomized_and_detect_tampering(monkeypatch, tmp_path):
    key_file = tmp_path / "key"
    monkeypatch.setattr(utils, "_KEY_FILE", str(key_file))
    monkeypatch.setattr(utils, "IS_WINDOWS", False)
    first = utils.encrypt_string("测试 config")
    assert first != utils.encrypt_string("测试 config")
    assert utils.decrypt_string(first) == "测试 config"
    assert key_file.stat().st_mode & 0o777 == 0o600
    data = bytearray(base64.b64decode(first[5:]))
    data[-1] ^= 1
    modified = "LNX2:" + base64.b64encode(data).decode()
    assert utils.decrypt_string(modified) == modified
    assert utils.decrypt_string(first, entropy=b"other configuration") == first


def test_linux_empty_process_name_does_not_terminate_processes(monkeypatch):
    import psutil

    processes = Mock()
    monkeypatch.setattr(psutil, "process_iter", processes)
    assert not platform_compat.kill_process_by_name(" ")
    processes.assert_not_called()


def test_linux_keep_awake_reuses_and_releases_one_inhibitor(monkeypatch):
    monkeypatch.setattr(system_actions, "_linux_inhibit_depth", 0)
    monkeypatch.setattr(system_actions, "_linux_inhibit_process", None)
    monkeypatch.setattr(system_actions.shutil, "which", lambda _: "/usr/bin/systemd-inhibit")
    process = Mock()
    process.poll.return_value = None
    popen = Mock(return_value=process)
    monkeypatch.setattr(system_actions.subprocess, "Popen", popen)
    system_actions._apply_linux_power_keep_awake(True)
    system_actions._apply_linux_power_keep_awake(True)
    popen.assert_called_once()
    system_actions._apply_linux_power_keep_awake(False)
    process.terminate.assert_not_called()
    system_actions._apply_linux_power_keep_awake(False)
    process.terminate.assert_called_once()


def test_linux_scheduler_preserves_paths_with_spaces(monkeypatch, tmp_path):
    monkeypatch.setattr(schedule_helper, "_SYSTEMD_USER_DIR", str(tmp_path))
    monkeypatch.setattr(schedule_helper, "_AUTOSTART_DIR", str(tmp_path))
    monkeypatch.setattr(schedule_helper, "_app_command_args", lambda _: ["/opt/AALC App/AALC", "start", "preset with spaces"])
    monkeypatch.setattr(schedule_helper, "_app_working_dir", lambda: "/opt/AALC App")
    systemctl = Mock(return_value=True)
    monkeypatch.setattr(schedule_helper, "_run_systemctl", systemctl)
    scheduler = schedule_helper.ScheduleHelper_Linux()
    scheduler.register_daily_task("AALC Daily", "start", 8, 5)
    service = (tmp_path / "aalc-daily-aalc-daily.service").read_text()
    assert 'ExecStart="/opt/AALC App/AALC" "start" "preset with spaces"' in service
    assert 'WorkingDirectory="/opt/AALC App"' in service
    assert "OnCalendar=*-*-* 08:05:00" in (tmp_path / "aalc-daily-aalc-daily.timer").read_text()
    scheduler.register_onstart_task("AALC Autostart", "start")
    assert 'Exec="/opt/AALC App/AALC" "start" "preset with spaces"' in (tmp_path / "aalc-autostart.desktop").read_text()
    scheduler.unregister_task("AALC Autostart")
    assert not (tmp_path / "aalc-autostart.desktop").exists()
    scheduler.unregister_task("AALC Daily")
    assert not (tmp_path / "aalc-daily-aalc-daily.service").exists()



def test_linux_secrets_read_legacy_lnx1_configuration(monkeypatch, tmp_path):
    key_file = tmp_path / "key"
    key_file.write_bytes(b"test-local-key")
    monkeypatch.setattr(utils, "_KEY_FILE", str(key_file))
    monkeypatch.setattr(utils, "IS_WINDOWS", False)
    assert utils.decrypt_string("LNX1:mDllyJCAhNlpmA==") == "legacy cdk"


def test_key_press_deactivates_fcitx5_before_pressing(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(linux_input.shutil, "which", lambda cmd: "/usr/bin/fcitx5-remote" if cmd == "fcitx5-remote" else None)

    def fake_run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(linux_input.subprocess, "run", fake_run)
    monkeypatch.setattr(linux_input.screen, "handle", SimpleNamespace(_hwnd=1, isActive=True, rect=lambda _: (0, 0, 2560, 1440)))
    backend = SimpleNamespace(press=Mock(side_effect=lambda k: calls.append(["press", k])))
    handler = object.__new__(linux_input.LinuxInput)
    monkeypatch.setattr(linux_input.LinuxInput, "backend", property(lambda _self: backend))

    handler.key_press("p")
    assert calls == [["/usr/bin/fcitx5-remote", "--check", "-c"], ["press", "p"]]


def test_deactivate_ime_fallbacks_to_fcitx_and_ibus(monkeypatch):
    # Fallback to fcitx-remote when fcitx5-remote is unavailable
    monkeypatch.setattr(linux_input.shutil, "which", lambda cmd: "/usr/bin/fcitx-remote" if cmd == "fcitx-remote" else None)
    run_fcitx = Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(linux_input.subprocess, "run", run_fcitx)
    assert linux_input.deactivate_linux_ime() is True
    assert run_fcitx.call_args.args[0] == ["/usr/bin/fcitx-remote", "-c"]

    # Fallback to ibus: switches non-xkb engine to xkb:us::eng, skips already-xkb
    monkeypatch.setattr(linux_input.shutil, "which", lambda cmd: "/usr/bin/ibus" if cmd == "ibus" else None)
    ibus_calls: list[list[str]] = []

    def fake_ibus(cmd, **_kwargs):
        ibus_calls.append(cmd)
        if cmd == ["/usr/bin/ibus", "engine"]:
            return subprocess.CompletedProcess(cmd, 0, "rime\n", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(linux_input.subprocess, "run", fake_ibus)
    assert linux_input.deactivate_linux_ime() is True
    assert ibus_calls == [["/usr/bin/ibus", "engine"], ["/usr/bin/ibus", "engine", "xkb:us::eng"]]

    ibus_calls.clear()
    monkeypatch.setattr(
        linux_input.subprocess,
        "run",
        lambda cmd, **_kw: ibus_calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "xkb:us::eng\n", ""),
    )
    assert linux_input.deactivate_linux_ime() is False
    assert ibus_calls == [["/usr/bin/ibus", "engine"]]


def test_key_press_ignores_ime_errors_and_missing_tools(monkeypatch):
    monkeypatch.setattr(linux_input.shutil, "which", lambda _cmd: None)
    monkeypatch.setattr(linux_input.screen, "handle", SimpleNamespace(_hwnd=0, rect=lambda _: (0, 0, 2560, 1440)))
    backend = SimpleNamespace(press=Mock())
    handler = object.__new__(linux_input.LinuxInput)
    monkeypatch.setattr(linux_input.LinuxInput, "backend", property(lambda _self: backend))
    handler.key_press("p")
    backend.press.assert_called_once_with("p")

    monkeypatch.setattr(linux_input.shutil, "which", lambda cmd: "/usr/bin/fcitx5-remote" if cmd == "fcitx5-remote" else None)
    monkeypatch.setattr(linux_input.subprocess, "run", Mock(side_effect=subprocess.TimeoutExpired("fcitx5-remote", 0.5)))
    handler.key_press("enter")
    backend.press.assert_called_with("enter")


@pytest.mark.parametrize("case", [
    "ok", "not_ready", "new_display", "moved", "moved_window", "interrupted", "paused", "during", "error", "desktop",
])
def test_settled_card_click_is_a_single_short_press_on_the_same_display(monkeypatch, case):
    import threading

    from module.automation.automation import Automation
    from module.automation.input_handlers import AbstractInput, isolated_x11
    from module.my_error.my_error import ScriptStopInterrupt

    clock = [0.]
    calls = []
    handler = object.__new__(linux_input.LinuxInput)
    AbstractInput.__init__(handler)
    stop = threading.Event()
    handler.bind_stop_event(stop)
    ui = Automation.__new__(Automation)
    ui._stop_event, ui.input_handler = stop, handler
    ui._input_lock, ui._interaction_gate = threading.RLock(), threading.Event()
    ui._interaction_gate.set()
    display = [None if case == "desktop" else ":7"]
    delta = [0]

    def wait(delay):
        clock[0] += delay
        if not calls:
            if case == "new_display":
                display[0] = ":8"
            if case == "interrupted":
                stop.set()
            if case == "paused":
                handler.is_pause = True
            if case == "moved_window":
                delta[0] = 800
        elif case == "during":
            stop.set()
        elif case == "error":
            raise RuntimeError("interrupted")
        return stop.is_set()

    moved = []
    backend = SimpleNamespace(
        moveTo=lambda x, y: moved.append((x, y)), position=lambda: (36, 72) if case == "moved" else moved[-1],
        mouseDown=lambda: calls.append(("down", clock[0])), mouseUp=lambda: calls.append(("up", clock[0])),
    )
    monkeypatch.setattr(stop, "wait", wait)
    monkeypatch.setattr(linux_input, "get_isolated_x11_display", lambda: display[0])
    monkeypatch.setattr(isolated_x11, "get_isolated_x11_backend", lambda d: backend if d == ":7" else pytest.fail(d))
    monkeypatch.setattr(handler, "_window_is_ready", lambda: case != "not_ready")
    monkeypatch.setattr(handler, "pos_offset", lambda x, y: (x+10+delta[0], y+8))
    monkeypatch.setattr(handler, "_clamp_to_active_monitor", lambda *xy: xy)
    monkeypatch.setattr(handler, "mouse_click", lambda *p: calls.append(p) or True)
    click = ui._run_business_interaction("mouse_click_settled")
    if case in ("interrupted", "during", "error"):
        with pytest.raises(RuntimeError if case == "error" else ScriptStopInterrupt):
            click(1572, 420)
    else:
        assert click(1572, 420) is (case in ("ok", "desktop"))
    if case == "desktop":
        assert not moved and calls == [(1572, 420)]
    elif case in ("ok", "during", "error"):
        assert moved == [(1582, 428)]
        assert [action for action, _ in calls] == ["down", "up"]
        assert .12 <= calls[0][1] <= .25 and .08 <= calls[1][1]-calls[0][1] < .18
    else:
        assert not calls


@pytest.mark.parametrize("mode", ["ready", "weak", "stop", "exception", "window", "desktop", "shift"])
def test_drag_only_releases_over_enemy_after_verified_preview(monkeypatch, mode):
    import threading

    from module.automation.input_handlers import AbstractInput, isolated_x11

    h = object.__new__(linux_input.LinuxInput)
    AbstractInput.__init__(h)
    stop = threading.Event()
    h.bind_stop_event(stop)
    display = [None if mode == "desktop" else ":2"]
    pos = [(0, 0)]
    releases = []
    backend = SimpleNamespace(moveTo=lambda x, y: pos.append((x,y)), position=lambda: pos[-1],
                              mouseDown=lambda: None, mouseUp=lambda: releases.append(pos[-1]))
    monkeypatch.setattr(linux_input, "get_isolated_x11_display", lambda: display[0])
    monkeypatch.setattr(isolated_x11, "get_isolated_x11_backend", lambda _: backend)
    monkeypatch.setattr(h, "_window_is_ready", lambda: mode != "window")
    monkeypatch.setattr(h, "pos_offset", lambda x,y: (x,y))
    monkeypatch.setattr(h, "_clamp_to_active_monitor", lambda x,y: (x,y))

    def preview():
        if mode == "exception":
            raise RuntimeError("interrupted")
        if mode == "stop":
            stop.set()
        if mode == "shift":
            display[0] = ":3"
        return mode != "weak"

    if mode == "exception":
        with pytest.raises(RuntimeError):
            h.mouse_drag_verified((882,1145), (1740,443), lambda: True, preview)
    else:
        assert h.mouse_drag_verified((882,1145), (1740,443), lambda: True, preview) == (mode == "ready")
    assert releases == ([] if mode in ("desktop", "window") else
                        [(1740,443)] if mode == "ready" else [(882,1145)])


@pytest.mark.parametrize("case", ["valid", "lost", "popup", "stale", "shift", "stop", "failed", "closed",
                                  "moved", "desktop", "busy", "pause"])
def test_playback_releases_on_original_display_and_never_clicks(monkeypatch, case):
    import threading

    from module.automation.input_handlers import AbstractInput, isolated_x11
    from module.my_error.my_error import ScriptStopInterrupt

    h = object.__new__(linux_input.LinuxInput)
    AbstractInput.__init__(h)
    stop = threading.Event()
    h.bind_stop_event(stop)
    display = [None if case == "desktop" else ":7"]
    clock = [0.]
    events = []
    backend = SimpleNamespace(moveTo=lambda x, y: events.append(("move", x, y)),
                              position=lambda: (2100, 36) if case != "moved" else (101, 55),
                              mouseDown=lambda: events.append("down"), mouseUp=lambda: events.append("up"))
    monkeypatch.setattr(linux_input, "get_isolated_x11_display", lambda: display[0])
    monkeypatch.setattr(isolated_x11, "get_isolated_x11_backend", lambda d: backend if d == ":7" else pytest.fail(d))
    monkeypatch.setattr(h, "_window_is_ready", lambda: case != "closed")
    monkeypatch.setattr(h, "pos_offset", lambda x, y: (x, y))
    monkeypatch.setattr(h, "_clamp_to_active_monitor", lambda *p: p)
    monkeypatch.setattr(linux_input.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(h, "mouse_click", lambda *p: pytest.fail("ordinary click"))
    if case == "busy":
        h.is_pause = True

    def wait(dt):
        clock[0] += dt
        if case == "shift":
            display[0] = ":3"
        if case == "stop":
            stop.set()
        if case == "pause":
            h.is_pause = True
        if case == "failed":
            raise RuntimeError("lost frame")
        return stop.is_set()

    def check():
        return case != "popup" and (case != "lost" or "down" not in events)

    monkeypatch.setattr(stop, "wait", wait)
    if case == "pause":
        monkeypatch.setattr(h, "wait_pause", lambda: events.append("pause"))
    if case in ("failed", "stop"):
        with pytest.raises(RuntimeError if case == "failed" else ScriptStopInterrupt):
            h.mouse_hold_playback(":7", lambda: True, check)
    else:
        duration = h.mouse_hold_playback(":7", lambda: case != "stale", check)
        if case == "valid":
            assert 2.3 < duration < 2.51
    if case in ("valid", "lost", "stop", "failed", "shift", "pause"):
        assert events == [("move", 2100, 36), "down", "up"] + (["pause"] if case == "pause" else [])
    else:
        assert "down" not in events and "up" not in events
