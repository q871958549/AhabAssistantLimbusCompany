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
