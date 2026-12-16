"""Replay the connection check without loading a desktop or sending input."""
from types import SimpleNamespace

import pytest

from tasks.base import retry as connection
from utils.path_manager import path_manager

COUNTDOWN = "base/retry_countdown.png"
BUTTON = "base/retry.png"
MESSAGE = "base/try_again.png"
CONNECTING = "base/connecting_assets.png"


@pytest.fixture
def check(monkeypatch):
    def run(*frames, isolated=True, theme="default", language="zh_cn", limit=100):
        pending = iter(frames)
        calls, clicks, captures = [], [], []
        current = None

        def capture():
            nonlocal current
            current = next(pending)
            captures.append(current)
            return current

        def find(target, threshold=.8, **kw):
            assert current is not None
            if target in (BUTTON, COUNTDOWN, MESSAGE, CONNECTING):
                calls.append((len(captures), target, threshold))
            return (190, 240) if current.get(target, 0.) >= threshold else None

        def click(target, **kw):
            if not find(target, **kw):
                return False
            clicks.append((len(captures), target, kw.get("threshold")))
            return True

        controller = SimpleNamespace(
            check_stop=lambda: None, take_screenshot=capture, find_element=find, click_element=click,
            get_restore_time=lambda: None, mouse_to_blank=lambda: clicks.append("blank"),
            sleep=lambda n: clicks.append(("wait", n)),
            mouse_click=lambda x, y, times: clicks.append((x, y, times)),
        )
        monkeypatch.setattr(connection, "auto", controller)
        monkeypatch.setattr(connection, "cfg", SimpleNamespace(config=SimpleNamespace(simulator=False)))
        monkeypatch.setattr(connection, "screen", SimpleNamespace(handle=SimpleNamespace(hwnd=1)))
        monkeypatch.setattr(connection, "ensure_simulator_game_started", lambda: False)
        monkeypatch.setattr(connection, "check_times", lambda _: len(captures) >= limit)
        monkeypatch.setattr(connection, "check_game_running", lambda: True)
        monkeypatch.setattr(connection, "get_isolated_x11_display", lambda: ":2" if isolated else None)
        monkeypatch.setattr(path_manager, "current_theme", theme)
        monkeypatch.setattr(path_manager, "current_language", language)
        result = connection.retry()
        return result, calls, clicks, captures

    return run


@pytest.mark.parametrize("language", ["zh_cn", "en"])
def test_clean_mirror_frame_searches_each_template_once(check, language):
    result, calls, clicks, frames = check({}, language=language)
    assert result is None and frames == [{}] and not clicks
    assert calls == [(1, CONNECTING, .74), (1, COUNTDOWN, .8), (1, BUTTON, .8), (1, MESSAGE, .8)]


@pytest.mark.parametrize("score", [.799, .8, .899, .9, .99])
def test_only_a_strong_button_can_request_input(check, score):
    first = {BUTTON: score}
    result, calls, clicks, frames = check(first, {})
    assert result is None and frames == ([first] if score < .8 else [first, {}])
    assert clicks == ([(1, BUTTON, .9), "blank"] if score >= .9 else [])
    if score >= .8:
        assert calls.count((1, BUTTON, .9)) == 1


def test_each_new_frame_rechecks_connection_and_countdown_before_button(check):
    screens = (None, {CONNECTING: .74, BUTTON: 1}, {COUNTDOWN: .8, BUTTON: 1},
               {MESSAGE: .95}, {BUTTON: .81}, {BUTTON: .98}, {})
    result, calls, clicks, captured = check(*screens)
    assert result is None and captured == list(screens)
    assert clicks == [("wait", 5), (190, 240, 3), (6, BUTTON, .9), "blank"]
    assert [n for n, name, _ in calls if name == COUNTDOWN] == [3, 4, 5, 6, 7]


def test_weak_retry_or_message_yields_to_timeout_without_clicks(check):
    result, _, clicks, captured = check({BUTTON: .86}, {MESSAGE: .88}, limit=2)
    assert result is False and not clicks and len(captured) == 2


def test_waiting_for_retry_does_not_consume_an_unrelated_prompt(check):
    marker = "base/only_option_assets.png"
    update = "base/update_confirm_assets.png"
    result, _, clicks, captured = check(
        {MESSAGE: .9, marker: 1}, {BUTTON: .89, marker: 1},
        {"base/clear_all_caches_assets.png": .95, update: 1}, {marker: 1}, {},
    )
    assert result is None and len(captured) == 5
    assert clicks == [(3, update, None), (4, marker, None), ("wait", 5)]


@pytest.mark.parametrize("options", [{"theme": None}, {"language": None}, {"isolated": False}])
def test_during_discovery_and_outside_isolation_keep_strict_match_first(check, options):
    result, calls, clicks, _ = check({BUTTON: .94}, {}, **options)
    assert result is None and clicks == [(1, BUTTON, .9), "blank"]
    assert calls[:3] == [(1, CONNECTING, .74), (1, COUNTDOWN, .8), (1, BUTTON, .9)]


@pytest.mark.parametrize("case", [
    "ready", "timeout", "simulator", "other_display", "language", "theme", "stale", "future", "changed",
    "monitor", "clicked", "restore", "invalidated", "late", "wheel", "card_only", "stopped",
    CONNECTING, COUNTDOWN, MESSAGE, BUTTON, "base/clear_all_caches_assets.png", "base/only_option_assets.png",
])
def test_only_an_unchanged_ready_turn_can_skip_one_capture(monkeypatch, case):
    from PIL import Image

    frame = Image.new("L", (1280, 720))
    next_frame = frame.copy()
    captures, stops = [], []
    templates = {"battle/turn_assets.png", "battle/win_rate_card.png", case}
    if case == "wheel":
        templates.remove("battle/win_rate_card.png")
    if case == "card_only":
        templates.remove("battle/turn_assets.png")

    def grab():
        assert not captures
        captures.append(True)
        ctrl.screenshot = next_frame
        return next_frame

    def stop():
        stops.append(True)
        if case == "stopped" and len(stops) == 2:
            raise InterruptedError

    def find(name, **kwargs):
        if captures:
            return None
        if name == "base/only_option_assets.png" and case == "late":
            ctrl._latest_screenshot_monotonic = 7
        if name == CONNECTING:
            assert kwargs.get("threshold") == .74
        return name in templates

    ctrl = SimpleNamespace(
        screenshot=next_frame if case == "changed" else frame,
        _latest_screenshot=next_frame if case == "monitor" else frame,
        _latest_screenshot_monotonic={"invalidated": 0, "future": 11, "stale": 9}.get(case, 9.9),
        last_click_time=100 if case == "clicked" else 97, last_screenshot_time=99.9,
        get_restore_time=lambda: 100 if case == "restore" else None,
        check_stop=stop, take_screenshot=grab, find_element=find, click_element=lambda *a, **kw: False,
    )
    monkeypatch.setattr(connection, "time", SimpleNamespace(time=lambda: 100, monotonic=lambda: 10))
    monkeypatch.setattr(connection, "auto", ctrl)
    monkeypatch.setattr(connection, "screen", SimpleNamespace(handle=SimpleNamespace(hwnd=1)))
    monkeypatch.setattr(connection, "cfg", SimpleNamespace(config=SimpleNamespace(simulator=case == "simulator")))
    monkeypatch.setattr(connection, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(connection, "check_times", lambda _: case == "timeout")
    monkeypatch.setattr(connection, "get_isolated_x11_display", lambda: ":3" if case == "other_display" else ":2")
    monkeypatch.setattr(path_manager, "current_theme", None if case == "theme" else "default")
    monkeypatch.setattr(path_manager, "current_language", None if case == "language" else "zh_cn")
    if case == "stopped":
        with pytest.raises(InterruptedError):
            connection.retry(battle_frame=frame)
        assert not captures
        return
    result = connection.retry(battle_frame=frame)
    assert result is (False if case == "timeout" else None)
    assert len(captures) == (0 if case in {"ready", "timeout"} else 1)
