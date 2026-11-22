from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from app import farming_interface
from app.widget.emergency_stop_bar import EmergencyStopOverlay, to_qt_key_sequence
from tasks.base import retry as retry_module
from tasks.daily import get_prize
from tasks.teams import team_formation


@pytest.fixture(autouse=True)
def _reset_team_anchor():
    team_formation.clear_team_list_anchor()
    yield
    team_formation.clear_team_list_anchor()


def test_retry_uses_season_connecting_threshold(monkeypatch):
    seen_thresholds = []
    monkeypatch.setattr(retry_module.auto, "get_restore_time", lambda: None)
    monkeypatch.setattr(retry_module, "check_times", lambda _start: False)
    monkeypatch.setattr(retry_module.auto, "take_screenshot", lambda: Image.new("L", (64, 64)))

    def fake_find_element(target, *_args, threshold=0.8, **_kwargs):
        if target == "base/connecting_assets.png":
            seen_thresholds.append((target, threshold))
            return len(seen_thresholds) == 1
        return None

    monkeypatch.setattr(retry_module.auto, "find_element", fake_find_element)

    assert retry_module.retry() is not False
    assert seen_thresholds == [
        ("base/connecting_assets.png", 0.74),
        ("base/connecting_assets.png", 0.74),
    ]


def test_get_pass_prize_uses_ocr_fallback_and_throttles_missions_click(monkeypatch):
    shot = Image.new("L", (2560, 1440), color=30)
    now = [100.0]

    def fake_sleep(seconds):
        now[0] += seconds

    monkeypatch.setattr(get_prize, "time", lambda: now[0])
    monkeypatch.setattr(get_prize, "sleep", fake_sleep)
    monkeypatch.setattr(get_prize, "check_times", lambda _start: False)
    monkeypatch.setattr(get_prize, "retry", lambda: True)
    monkeypatch.setattr(get_prize.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(get_prize.auto, "get_restore_time", lambda: None)
    monkeypatch.setattr(get_prize.auto, "get_template_position", lambda *_args: (200, 200))
    monkeypatch.setattr(get_prize.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(get_prize.auto, "mouse_click", lambda *_args: None)
    monkeypatch.setattr(get_prize.auto, "mouse_to_blank", lambda: None)

    mission_clicks = []
    ocr_checks = [0]

    def fake_find_element(target, model=None, find_type="image"):
        if target == "pass/pass_coin.png":
            return [(900, 500)]
        if target == "pass/pass_missions_assets.png":
            return (735, 112)
        return None

    def fake_click_element(target):
        if target == "pass/pass_missions_assets.png":
            mission_clicks.append(now[0])
            return (735, 112)
        return False

    def fake_find_language_text(zh_text, _en_text, my_crop=None):
        ocr_checks[0] += 1
        # 前两轮仍在切页加载，直到第 3 轮界面稳定后才识别到“日常任务”。
        if isinstance(zh_text, list):
            if ocr_checks[0] >= 3:
                return [40.0, 50.0]
            return False
        if zh_text == "日常任务":
            assert my_crop is not None
            return [40.0, 50.0]
        return False

    dot_calls = {"Daily": 0, "Weekly": 0, "Seasonal": 0}

    def fake_find_regions_by_color(roi, *_args, **_kwargs):
        if roi == get_prize.PASS_DAILY_DOT_ROI:
            dot_calls["Daily"] += 1
            return [(560, 400, 600)] if dot_calls["Daily"] == 1 else []
        return []

    tab_clicks = []
    monkeypatch.setattr(get_prize.auto, "find_element", fake_find_element)
    monkeypatch.setattr(get_prize.auto, "click_element", fake_click_element)
    monkeypatch.setattr(get_prize.auto, "find_language_text", fake_find_language_text)
    monkeypatch.setattr(get_prize.auto, "find_regions_by_color", fake_find_regions_by_color)
    monkeypatch.setattr(
        get_prize.auto,
        "mouse_action_with_pos",
        lambda pos, **_kw: tab_clicks.append(pos) or True,
    )

    assert get_prize.get_pass_prize(claim_missions=True, claim_rewards=False) is True
    # 冷却窗内不会狂点“通行证任务”，只点了一次。
    assert len(mission_clicks) == 1
    assert tab_clicks == [(510.0, 410.0)]


def _make_dropdown_shot(color=40, stripe=False):
    img = Image.new("L", (2560, 1440), color=color)
    if stripe:
        draw = ImageDraw.Draw(img)
        draw.rectangle((100, 350, 350, 500), fill=200)
    return img


def test_select_battle_team_ordered_skips_reset_when_team1_visible(monkeypatch):
    shot = _make_dropdown_shot()
    swipes = []
    clicks = []

    monkeypatch.setattr(team_formation, "sleep", lambda _s: None)
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "select_team_by_order", True)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (2400, 100) if target == "teams/identify_assets.png" else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: ["编队#1", "编队#2"] if only_text else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_swipe_for_team_scroll",
        lambda x, y, dy=0, duration=0.3: swipes.append((x, y, dy, duration)),
    )
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_click",
        lambda x, y: clicks.append((x, y)),
    )

    assert team_formation.select_battle_team(1) is True
    assert swipes == []

    assert team_formation.select_battle_team(8) is True
    # 跳过了向下的复位拖拽，只保留一次向上的翻页滑动。
    assert len(swipes) == 1
    assert swipes[0][2] < 0


def test_select_battle_team_reset_stops_early_when_frames_unchanged(monkeypatch):
    shot = _make_dropdown_shot(color=55, stripe=True)
    swipes = []

    monkeypatch.setattr(team_formation, "sleep", lambda _s: None)
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "select_team_by_order", True)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (2400, 100) if target == "teams/identify_assets.png" else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: ["蜘蛛巢", "烧伤队", "破裂队"] if only_text else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_swipe_for_team_scroll",
        lambda x, y, dy=0, duration=0.3: swipes.append((x, y, dy, duration)),
    )
    monkeypatch.setattr(team_formation.auto, "mouse_click", lambda *_args: None)

    assert team_formation.select_battle_team(1) is True
    assert len(swipes) == 1
    assert 0 < swipes[0][2] <= team_formation._RESET_PROBE_MAX_DISTANCE

    # 第 2 次进入时已命中顶部锚点，即使全部队伍都已改名也不再拖拽。
    assert team_formation.select_battle_team(1) is True
    assert len(swipes) == 1


@pytest.mark.parametrize(
    "rows",
    [
        ["蜘蛛巢", "编队 #2", "编队 #3"],
        ["蜘蛛巢", "编队 #3", "编队 #4", "编队 #5"],
    ],
)
def test_select_battle_team_ordered_skips_reset_when_renamed_top_proven_by_following_slots(
    monkeypatch, rows
):
    shot = _make_dropdown_shot(color=45)
    swipes = []

    monkeypatch.setattr(team_formation, "sleep", lambda _s: None)
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "select_team_by_order", True)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (2400, 100) if target == "teams/identify_assets.png" else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: rows if only_text else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_swipe_for_team_scroll",
        lambda x, y, dy=0, duration=0.3: swipes.append((x, y, dy, duration)),
    )
    monkeypatch.setattr(team_formation.auto, "mouse_click", lambda *_args: None)

    assert team_formation.select_battle_team(1) is True
    assert swipes == []


def test_select_battle_team_scrolled_down_runs_reset_until_top_detected(monkeypatch):
    frames = [
        _make_dropdown_shot(color=30, stripe=False),
        _make_dropdown_shot(color=70, stripe=True),
        _make_dropdown_shot(color=110, stripe=False),
    ]
    ocr_pages = [
        ["编队 #10", "编队 #11", "编队 #12"],
        ["编队 #5", "编队 #6", "编队 #7"],
        ["蜘蛛巢", "编队 #3", "编队 #4"],
    ]
    idx = [0]
    swipes = []

    def current_shot():
        return frames[min(idx[0], len(frames) - 1)]

    def fake_swipe(x, y, dy=0, duration=0.3):
        swipes.append((x, y, dy, duration))
        idx[0] += 1

    monkeypatch.setattr(team_formation, "sleep", lambda _s: None)
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "select_team_by_order", True)
    monkeypatch.setattr(team_formation.auto, "screenshot", frames[0], raising=False)

    def fake_take():
        shot = current_shot()
        team_formation.auto.screenshot = shot
        return shot

    monkeypatch.setattr(team_formation.auto, "take_screenshot", fake_take)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (2400, 100) if target == "teams/identify_assets.png" else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: ocr_pages[min(idx[0], len(ocr_pages) - 1)]
        if only_text
        else None,
    )
    monkeypatch.setattr(team_formation.auto, "mouse_swipe_for_team_scroll", fake_swipe)
    monkeypatch.setattr(team_formation.auto, "mouse_click", lambda *_args: None)

    assert team_formation.select_battle_team(1) is True
    # 第 1 下为温和试探，发现列表确实滚动后第 2 下用完整复位距离，到位即停。
    assert len(swipes) == 2
    assert swipes[0][2] == team_formation._RESET_PROBE_MAX_DISTANCE
    assert swipes[1][2] > team_formation._RESET_PROBE_MAX_DISTANCE


def test_select_battle_team_named_clicks_visible_team_without_reset(monkeypatch):
    shot = _make_dropdown_shot()
    swipes = []
    actions = []

    monkeypatch.setattr(team_formation, "sleep", lambda _s: None)
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "select_team_by_order", False)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (2400, 100) if target == "teams/identify_assets.png" else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: ["编队#1", "编队#2"] if only_text else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "find_language_text",
        lambda *_args, **_kw: [50.0, 20.0],
    )
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_swipe_for_team_scroll",
        lambda *args, **kwargs: swipes.append((args, kwargs)),
    )
    monkeypatch.setattr(team_formation.auto, "mouse_click", lambda *_args: None)
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_action_with_pos",
        lambda pos, offset=True: actions.append((pos, offset)) or True,
    )

    assert team_formation.select_battle_team(1) is True
    assert swipes == []
    # position=(250, 315) -> list_bbox[0]=30, list_bbox[1]=345 -> (80.0, 365.0)
    assert actions == [((80.0, 365.0), False)]


def test_select_battle_team_named_matches_remark_name_and_closes_when_missing(monkeypatch):
    shot = _make_dropdown_shot()
    swipes = []
    actions = []
    clicks = []

    monkeypatch.setattr(team_formation, "sleep", lambda _s: None)
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "select_team_by_order", False)
    monkeypatch.setattr(
        team_formation.cfg,
        "config",
        SimpleNamespace(teams={"1": SimpleNamespace(team_number=1, remark_name="蜘蛛巢")}),
    )
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (2400, 100) if target == "teams/identify_assets.png" else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: ["蜘蛛巢", "编队 #3"] if only_text else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "find_language_text",
        lambda zh, *_args, **_kw: [40.0, 25.0] if zh == "蜘蛛巢" else False,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_swipe_for_team_scroll",
        lambda *args, **kwargs: swipes.append((args, kwargs)),
    )
    monkeypatch.setattr(team_formation.auto, "mouse_click", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_action_with_pos",
        lambda pos, offset=True: actions.append((pos, offset)) or True,
    )

    assert team_formation.select_battle_team(1) is True
    assert swipes == []
    assert actions == [((70.0, 370.0), False)]

    # 未找到目标编队时到达底部即早停并关闭下拉框。
    assert team_formation.select_battle_team(9) is False
    assert clicks[-1] == (1, 1)


def test_emergency_stop_overlay_and_hotkey_translation():
    assert to_qt_key_sequence("<ctrl>+q") == "Ctrl+Q"
    assert to_qt_key_sequence("<ctrl>+<shift>+s") == "Ctrl+Shift+S"
    assert to_qt_key_sequence("f12") == "F12"

    app = QApplication.instance() or QApplication([])
    assert app is not None

    overlay = EmergencyStopOverlay(shortcut_hint="Ctrl+Q")
    stops = []
    pauses = []
    overlay.stop_requested.connect(lambda: stops.append(True))
    overlay.pause_toggled.connect(lambda: pauses.append(True))

    overlay.show_overlay(paused=False)
    assert overlay.isVisible() is True
    assert overlay.pause_button.text() == "暂停"
    assert overlay.stop_button.text() == "急停"

    overlay.sync_state(paused=True)
    assert overlay.pause_button.text() == "继续"
    assert "已暂停" in overlay.status_label.text()

    overlay.pause_button.click()
    overlay.stop_button.click()
    assert pauses == [True]
    assert stops == [True]

    overlay.hide_overlay(close=True)
    assert overlay.isVisible() is False


def test_stop_path_skips_simulator_cleanup_when_simulator_disabled(monkeypatch):
    fake = SimpleNamespace(
        my_script=SimpleNamespace(isRunning=lambda: True, terminate=Mock(), wait=Mock()),
        link_start_button=SimpleNamespace(get_text=lambda: "S t o p !", set_text=Mock()),
        parent=lambda: None,
        _enable_setting=Mock(),
        reset_pause_resume_button=Mock(),
        hide_emergency_stop_overlay=Mock(),
        stop_script=lambda: farming_interface.FarmingInterfaceLeft.stop_script(fake),
    )

    monkeypatch.setattr(farming_interface.cfg, "simulator", False)
    monkeypatch.setattr(farming_interface.cfg, "set_reduce_miscontact", False)
    reset_win_mock = Mock()
    reset_locks_mock = Mock()
    clear_cache_mock = Mock()
    monkeypatch.setattr(farming_interface.screen, "reset_win", reset_win_mock)
    monkeypatch.setattr(farming_interface.auto, "reset_safety_locks", reset_locks_mock)
    monkeypatch.setattr(farming_interface.auto, "clear_img_cache", clear_cache_mock)

    sim_clean_mock = Mock(side_effect=AssertionError("simulator cleanup must not run"))
    monkeypatch.setattr(
        "module.automation.input_handlers.simulator.simulator_control.SimulatorControl.clean_connect",
        sim_clean_mock,
    )

    farming_interface.FarmingInterfaceLeft.start_and_stop_tasks(fake)

    fake.hide_emergency_stop_overlay.assert_called_once()
    fake.my_script.terminate.assert_called_once()
    fake.my_script.wait.assert_called_once_with(1500)
    reset_locks_mock.assert_called_once()
    clear_cache_mock.assert_called_once()
    reset_win_mock.assert_not_called()
    sim_clean_mock.assert_not_called()
