from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from app import farming_interface
from app.widget.emergency_stop_bar import (
    EmergencyStopOverlay,
    format_elapsed_duration,
    to_qt_key_sequence,
)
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
    monkeypatch.setattr(get_prize.auto, "sleep", fake_sleep)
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
    blank_clicks = []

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
    monkeypatch.setattr(team_formation.auto, "mouse_click", lambda *_args: None)
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_click_blank",
        lambda *_args, **_kw: blank_clicks.append(True) or True,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "mouse_action_with_pos",
        lambda pos, offset=True: actions.append((pos, offset)) or True,
    )

    assert team_formation.select_battle_team(1) is True
    assert swipes == []
    assert actions == [((70.0, 370.0), False)]

    # 未找到目标编队时到达底部即早停并点击安全空白处关闭下拉框。
    assert team_formation.select_battle_team(9) is False
    assert len(blank_clicks) >= 2


def test_emergency_stop_overlay_and_hotkey_translation():
    assert to_qt_key_sequence("<ctrl>+q") == "Ctrl+Q"
    assert to_qt_key_sequence("<ctrl>+<shift>+s") == "Ctrl+Shift+S"
    assert to_qt_key_sequence("f12") == "F12"
    assert format_elapsed_duration(0) == "00:00"
    assert format_elapsed_duration(65) == "01:05"
    assert format_elapsed_duration(3661) == "1:01:01"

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
    assert overlay.shortcut_label.text() == "Ctrl+Q"
    assert overlay.shortcut_label.isVisible() is True
    assert overlay.elapsed_label.text() == "00:00"
    assert overlay.container.property("state") == "running"

    overlay.sync_state(paused=True)
    assert overlay.pause_button.text() == "继续"
    assert "已暂停" in overlay.status_label.text()
    assert overlay.container.property("state") == "paused"

    overlay.pause_button.click()
    overlay.stop_button.click()
    assert pauses == [True]
    assert stops == [True]

    overlay.sync_state(paused=False, stopping=True)
    assert "正在急停" in overlay.status_label.text()
    assert overlay.stop_button.text() == "停止中..."
    assert overlay.stop_button.isEnabled() is False
    assert overlay.pause_button.isEnabled() is False
    assert overlay.container.property("state") == "stopping"
    overlay.pause_button.click()
    overlay.stop_button.click()
    assert pauses == [True]
    assert stops == [True]

    overlay.set_shortcut_hint("")
    assert overlay.shortcut_label.isHidden() is True

    overlay.hide_overlay(close=True)
    assert overlay.isVisible() is False


def test_stop_path_skips_simulator_cleanup_when_simulator_disabled(monkeypatch):
    running = [True]

    def _terminate():
        running[0] = False

    fake = SimpleNamespace(
        my_script=SimpleNamespace(
            isRunning=lambda: running[0],
            terminate=Mock(side_effect=_terminate),
            wait=Mock(),
        ),
        link_start_button=SimpleNamespace(get_text=lambda: "S t o p !", set_text=Mock()),
        parent=lambda: None,
        _enable_setting=Mock(),
        reset_pause_resume_button=Mock(),
        hide_emergency_stop_overlay=Mock(),
        stop_script=lambda: farming_interface.FarmingInterfaceLeft.stop_script(fake),
        _STOP_SYNC_WAIT_MS=200,
        _SIMULATOR_CLEANUP_RETRIES=3,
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
    reset_locks_mock.assert_called_once()
    clear_cache_mock.assert_called_once()
    reset_win_mock.assert_not_called()
    sim_clean_mock.assert_not_called()


def test_daily_task_wrapper_uses_continuous_combat_when_select_is_default_1(monkeypatch):
    from tasks.base import script_task_scheme

    exp_calls = []
    thread_calls = []
    monkeypatch.setattr(script_task_scheme, "back_init_menu", lambda: None)
    monkeypatch.setattr(script_task_scheme, "make_enkephalin_module", lambda: None)
    monkeypatch.setattr(script_task_scheme, "query_thread_daily_bonus", lambda: None)
    monkeypatch.setattr(script_task_scheme, "onetime_EXP_process", lambda combat_count=1: exp_calls.append(combat_count))
    monkeypatch.setattr(
        script_task_scheme, "onetime_thread_process", lambda combat_count=1: thread_calls.append(combat_count)
    )
    monkeypatch.setattr(script_task_scheme.cfg, "set_EXP_count", 2)
    monkeypatch.setattr(script_task_scheme.cfg, "set_thread_count", 3)
    monkeypatch.setattr(
        script_task_scheme.cfg,
        "config",
        SimpleNamespace(use_continuous_combat=True, use_continuous_combat_select=1),
    )

    script_task_scheme.Daily_task_wrapper()()
    assert exp_calls == [2]
    assert thread_calls == [3]

    # 显式限定单场最大 2 次时，3 次纽本应拆分为 2 + 1。
    exp_calls.clear()
    thread_calls.clear()
    monkeypatch.setattr(script_task_scheme.cfg.config, "use_continuous_combat_select", 2)
    script_task_scheme.Daily_task_wrapper()()
    assert exp_calls == [2]
    assert thread_calls == [2, 1]


def test_daily_task_wrapper_skips_exp_and_caps_thread_from_daily_bonus(monkeypatch):
    from tasks.base import script_task_scheme

    exp_calls = []
    thread_calls = []
    bonus_value = [(2, 3)]
    bonus_queries = [0]

    def fake_bonus():
        bonus_queries[0] += 1
        return bonus_value[0]

    monkeypatch.setattr(script_task_scheme, "back_init_menu", lambda: None)
    monkeypatch.setattr(script_task_scheme, "make_enkephalin_module", lambda: None)
    monkeypatch.setattr(script_task_scheme, "query_thread_daily_bonus", fake_bonus)
    monkeypatch.setattr(script_task_scheme, "onetime_EXP_process", lambda combat_count=1: exp_calls.append(combat_count))
    monkeypatch.setattr(
        script_task_scheme, "onetime_thread_process", lambda combat_count=1: thread_calls.append(combat_count)
    )
    monkeypatch.setattr(script_task_scheme.cfg, "set_EXP_count", 1)
    monkeypatch.setattr(script_task_scheme.cfg, "set_thread_count", 3)
    monkeypatch.setattr(
        script_task_scheme.cfg,
        "config",
        SimpleNamespace(use_continuous_combat=True, use_continuous_combat_select=1),
    )

    # 剩余 2/3 加成 -> 说明今天已刷过前置经验本 + 1 次纽本，跳过经验本，纽本仅刷剩余 2 次
    script_task_scheme.Daily_task_wrapper()()
    assert exp_calls == []
    assert thread_calls == [2]

    # 满加成 3/3 -> 正常先刷经验本再刷 3 次纽本
    exp_calls.clear()
    thread_calls.clear()
    bonus_value[0] = (3, 3)
    script_task_scheme.Daily_task_wrapper()()
    assert exp_calls == [1]
    assert thread_calls == [3]

    # 加成耗尽 0/3 -> 经验本与纽本全部跳过
    exp_calls.clear()
    thread_calls.clear()
    bonus_value[0] = (0, 3)
    script_task_scheme.Daily_task_wrapper()()
    assert exp_calls == []
    assert thread_calls == []

    # 仅刷经验本 (set_thread_count=0) 时不查询纺锤本加成
    exp_calls.clear()
    thread_calls.clear()
    before_queries = bonus_queries[0]
    monkeypatch.setattr(script_task_scheme.cfg, "set_thread_count", 0)
    script_task_scheme.Daily_task_wrapper()()
    assert bonus_queries[0] == before_queries
    assert exp_calls == [1]
    assert thread_calls == []


def test_read_thread_daily_bonus_handles_ocr_fraction_and_gold_bars(monkeypatch):
    from tasks.daily import luxcavation

    monkeypatch.setattr(luxcavation.cfg, "set_win_size", 1440)

    def make_bonus_shot(lit_slots: int):
        img = Image.new("RGB", (2560, 1440), (30, 25, 20))
        arr = np.array(img)
        for idx, (x1, x2) in enumerate(luxcavation._THREAD_BONUS_BAR_SLOTS_X_REF):
            color = (215, 178, 30) if idx < lit_slots else (54, 36, 21)
            arr[luxcavation._THREAD_BONUS_BAR_Y_REF[0] : luxcavation._THREAD_BONUS_BAR_Y_REF[1], x1:x2] = color
        return Image.fromarray(arr)

    # 1. 标准 X/3 识别
    monkeypatch.setattr(luxcavation.auto, "screenshot", make_bonus_shot(2), raising=False)
    monkeypatch.setattr(
        luxcavation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: ["每日加成", "2/3"] if only_text else None,
    )
    assert luxcavation._read_thread_daily_bonus(1.0) == (2, 3)
    assert luxcavation._read_thread_daily_bonus(1.0, verified_only=True) == (2, 3)
    monkeypatch.setattr(luxcavation.auto, "find_text_element", lambda *a, **kw: ["每日加成", "3/3", "0/3"])
    assert luxcavation._read_thread_daily_bonus(1.0, verified_only=True) is None

    # 2. RapidOCR 把 "2/3" 误识为 "2/月" 时，通过 3 格金色进度条点亮数精准读出
    for expected in (3, 2, 1, 0):
        monkeypatch.setattr(luxcavation.auto, "screenshot", make_bonus_shot(expected), raising=False)
        monkeypatch.setattr(
            luxcavation.auto,
            "find_text_element",
            lambda _t, my_crop=None, only_text=False: ["每日加成", "2/月"] if only_text else None,
        )
        assert luxcavation._read_thread_daily_bonus(1.0) == (expected, 3)
        assert luxcavation._read_thread_daily_bonus(1.0, verified_only=True) == (expected, 3)

    # 3. 离散噪点（非从左到右连续点亮）不应被误判
    arr = np.array(make_bonus_shot(0))
    arr[124:136, 1241:1346] = (215, 178, 30)
    monkeypatch.setattr(luxcavation.auto, "screenshot", Image.fromarray(arr), raising=False)
    monkeypatch.setattr(
        luxcavation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: ["每日加成"] if only_text else None,
    )
    assert luxcavation._read_thread_daily_bonus(1.0) is None


def test_read_thread_daily_bonus_rejects_swapped_cyan_and_handles_flipped_full_ocr(monkeypatch):
    from tasks.daily import luxcavation

    monkeypatch.setattr(luxcavation.cfg, "set_win_size", 1440)

    def make_bar_shot(slot_color: tuple[int, int, int]):
        img = Image.new("RGB", (2560, 1440), (30, 25, 20))
        arr = np.array(img)
        for x1, x2 in luxcavation._THREAD_BONUS_BAR_SLOTS_X_REF:
            arr[luxcavation._THREAD_BONUS_BAR_Y_REF[0] : luxcavation._THREAD_BONUS_BAR_Y_REF[1], x1:x2] = slot_color
        return Image.fromarray(arr)

    # 1. OCR 将倒置 "3/3" 误识为 "E/E"，正常金色进度条读出 (3, 3)
    monkeypatch.setattr(luxcavation.auto, "screenshot", make_bar_shot((215, 178, 30)), raising=False)
    monkeypatch.setattr(
        luxcavation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: ["E/E", "每日加成"] if only_text else None,
    )
    assert luxcavation._read_thread_daily_bonus(1.0) == (3, 3)
    assert luxcavation._read_thread_daily_bonus(1.0, verified_only=True) == (3, 3)
    monkeypatch.setattr(luxcavation.auto, "screenshot", make_bar_shot((54, 36, 21)), raising=False)
    assert luxcavation._read_thread_daily_bonus(1.0, verified_only=True) is None

    # 2. 若进度条被红蓝反转为蓝青色 (30, 178, 215)，金条计数返回 None 绝不误报 0/3
    cyan_shot = make_bar_shot((30, 178, 215))
    assert luxcavation._count_thread_bonus_gold_bars(cyan_shot, 1.0) is None
    monkeypatch.setattr(luxcavation.auto, "screenshot", cyan_shot, raising=False)
    assert luxcavation._read_thread_daily_bonus(1.0) == (3, 3)
    assert luxcavation._read_thread_daily_bonus(1.0, verified_only=True) is None

    # 3. 纯黑 / 高亮空白非金条区域不得触发 0/3，必须返回 None；仅真实暗槽才返回 0/3
    monkeypatch.setattr(
        luxcavation.auto,
        "find_text_element",
        lambda _t, my_crop=None, only_text=False: ["每日加成"] if only_text else None,
    )
    for bad_color in ((0, 0, 0), (200, 200, 200)):
        bad_shot = make_bar_shot(bad_color)
        assert luxcavation._count_thread_bonus_gold_bars(bad_shot, 1.0) is None
        monkeypatch.setattr(luxcavation.auto, "screenshot", bad_shot, raising=False)
        assert luxcavation._read_thread_daily_bonus(1.0) is None

    unlit_shot = make_bar_shot((54, 36, 21))
    assert luxcavation._count_thread_bonus_gold_bars(unlit_shot, 1.0) == 0
    monkeypatch.setattr(luxcavation.auto, "screenshot", unlit_shot, raising=False)
    assert luxcavation._read_thread_daily_bonus(1.0) == (0, 3)


def test_prepare_continuous_combat_count_reads_ocr_and_tops_up(monkeypatch):
    from tasks.daily import luxcavation

    shot = _make_dropdown_shot()
    clicks = []
    ocr_calls = [0]

    monkeypatch.setattr(luxcavation, "sleep", lambda _s: None)
    monkeypatch.setattr(luxcavation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(luxcavation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(luxcavation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        luxcavation.auto,
        "click_element",
        lambda target, **_kw: (955, 450) if target == "luxcavation/thread_continuous_combat_show_box.png" else None,
    )
    monkeypatch.setattr(
        luxcavation.auto,
        "find_element",
        lambda target, **_kw: (873, 519) if target == "luxcavation/continuous_combat_up_box.png" else None,
    )

    def fake_ocr(_t, my_crop=None, only_text=False):
        if not only_text:
            return None
        ocr_calls[0] += 1
        # 第1次(打开前): ×1；第2次(补点验证时模拟丢了一次点击): ×2
        return ["连续进行×1"] if ocr_calls[0] == 1 else ["连续进行×2"]

    monkeypatch.setattr(luxcavation.auto, "find_text_element", fake_ocr)
    monkeypatch.setattr(luxcavation.auto, "mouse_click", lambda x, y: clicks.append((x, y)))

    assert luxcavation._prepare_continuous_combat_count(3, "Thread") is True
    # 展开点 1 次 (955, 450) + 初次加 2 次 + 补点 1 次 = 4 次点击
    assert clicks[0] == (955, 450)
    assert clicks[1:] == [(873, 519), (873, 519), (873, 519)]


def test_thread_luxcavation_skips_unnecessary_scroll_and_prefers_bottom_lv60(monkeypatch):
    from tasks.daily import luxcavation

    modal_shot = _make_dropdown_shot(color=110, stripe=True)
    clicks = []
    swipes = []
    modal_opened = [False]
    cont_count = [1]
    entered = [False]

    monkeypatch.setattr(luxcavation, "sleep", lambda _s: None)
    monkeypatch.setattr(luxcavation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(luxcavation.auto, "screenshot", modal_shot, raising=False)

    def fake_find_element(target, find_type="image", **_kw):
        if target == "teams/identify_assets.png":
            return (2400, 355) if entered[0] else None
        if target == "luxcavation/thread_consume.png":
            if not modal_opened[0]:
                return None
            if find_type == "image_with_multiple_targets":
                # 即使最下方 Lv60 OCR 识别失败而中间行读出 Lv50，仍应优先点最下方 Lv60 且不做多余滑动
                return [(1614, 797), (1614, 1002), (1614, 593)]
            return (1614, 797)
        if target == "luxcavation/continuous_combat_up_box.png":
            return (873, 519)
        return None

    def fake_click_element(target, **_kw):
        if target == "luxcavation/thread_enter_up80_assets.png":
            return (849, 874)
        if target == "luxcavation/thread_continuous_combat_show_box.png":
            return (955, 450)
        return None

    def fake_ocr(_t, my_crop=None, only_text=False):
        if not only_text or my_crop is None:
            return None
        y_mid = (my_crop[1] + my_crop[3]) / 2
        if y_mid < 160:
            # 顶部加成 2/3 时，即使传入 combat_count=3 也应限制为 2 次连战
            return ["每日加成", "2/3"]
        if y_mid < 500:
            return [f"连续进行×{cont_count[0]}"]
        if y_mid < 650:
            return ["推荐等级Lv40"]
        if y_mid < 850:
            return ["推荐等级Lv50"]
        # 故意模拟最下栏 OCR 读乱码，验证仍严格按最下边优先点击 (1596, 957)
        return ["VLn", "流浪狐狸"]

    def fake_click(x, y):
        clicks.append((x, y))
        if (x, y) == (873, 519):
            cont_count[0] += 1
        elif (round(x), round(y)) == (849, 954):
            modal_opened[0] = True
        elif y > 920 and x > 1500 and modal_opened[0]:
            entered[0] = True

    monkeypatch.setattr(luxcavation.auto, "take_screenshot", lambda: modal_shot)
    monkeypatch.setattr(luxcavation.auto, "find_element", fake_find_element)
    monkeypatch.setattr(luxcavation.auto, "click_element", fake_click_element)
    monkeypatch.setattr(luxcavation.auto, "find_text_element", fake_ocr)
    monkeypatch.setattr(luxcavation.auto, "mouse_swipe_for_scroll", lambda *a, **kw: swipes.append((a, kw)))
    monkeypatch.setattr(luxcavation.auto, "mouse_click", fake_click)
    monkeypatch.setattr(luxcavation.auto, "mouse_to_blank", lambda: None)

    luxcavation.thread_luxcavation(combat_count=3)

    # 最下边入口已在画面中，不应有多余滑动
    assert swipes == []
    # 顶部加成仅剩 2 次，连战增加按钮只能点 1 次 (1 -> 2)，而非 2 次 (1 -> 3)
    assert cont_count[0] == 2
    assert clicks.count((873, 519)) == 1
    # 首个尝试点击的关卡入口必须是最下方 Lv60 (cx=1614, cy=1002 -> click=(1596, 957))
    assert (1596, 957) in clicks


def test_exp_luxcavation_switches_from_thread_tab_via_left_exp_tab(monkeypatch):
    from tasks.daily import luxcavation

    shot = _make_dropdown_shot(color=80)
    clicks = []
    on_exp_tab = [False]
    entered = [False]

    def fake_find_element(target, find_type="image", **_kw):
        if target == "teams/identify_assets.png":
            return (2400, 355) if entered[0] else None
        if target == "luxcavation/thread_enter_up80_assets.png":
            return None if on_exp_tab[0] else (849, 874)
        if target == "luxcavation/exp_enter.png":
            if not on_exp_tab[0]:
                return None
            return [(2118, 959), (1435, 959)] if find_type == "image_with_multiple_targets" else (2118, 959)
        return None

    def fake_lang_text(zh, _en, my_crop=None, **_kw):
        if zh == "经验" and my_crop is not None:
            return [200, 100]
        return False

    def fake_click(x, y):
        clicks.append((x, y))
        if x < 500:
            on_exp_tab[0] = True
        elif round(x) == 2118 and round(y) == 959:
            entered[0] = True

    monkeypatch.setattr(luxcavation, "sleep", lambda _s: None)
    monkeypatch.setattr(luxcavation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(luxcavation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(luxcavation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(luxcavation.auto, "find_element", fake_find_element)
    monkeypatch.setattr(luxcavation.auto, "click_element", lambda *_a, **_kw: False)
    monkeypatch.setattr(luxcavation.auto, "find_language_text", fake_lang_text)
    monkeypatch.setattr(luxcavation.auto, "mouse_click", fake_click)
    monkeypatch.setattr(luxcavation.auto, "mouse_to_blank", lambda: None)

    luxcavation.EXP_luxcavation(combat_count=1)

    assert clicks[0] == (260, 520)
    assert (2118, 959) in clicks


@pytest.mark.parametrize("use_relaxed_match", [True, False])
def test_thread_luxcavation_detects_bottom_lv60_when_default_match_misses_bottom(monkeypatch, use_relaxed_match):
    from tasks.daily import luxcavation

    modal_shot = _make_dropdown_shot(color=110, stripe=True)
    clicks = []
    swipes = []
    entered = [False]

    def fake_find_element(target, find_type="image", threshold=0.8, **_kw):
        if target == "teams/identify_assets.png":
            return (2400, 355) if entered[0] else None
        if target == "luxcavation/thread_consume.png":
            if find_type == "image_with_multiple_targets":
                if threshold < 0.75:
                    return [(1614, 1002)] if use_relaxed_match else []
                # 复现实际日志：高阈值仅匹配到 Lv50 (797) 与 Lv40 (592)，漏掉最下边 Lv60
                return [(1614, 797), (1614, 592)]
            return (1614, 797)
        return None

    def fake_ocr(_t, my_crop=None, only_text=False):
        if not only_text or my_crop is None:
            return None
        y_mid = (my_crop[1] + my_crop[3]) / 2
        if y_mid < 160:
            return ["每日加成", "3/3"]
        if y_mid < 650:
            return ["VLn", "流浪狐狸"]
        if y_mid < 850:
            return ["推荐等级LV50", "流浪狐狸"]
        return ["推荐等级LV60", "流浪狐狸"]

    def fake_click(x, y):
        clicks.append((x, y))
        if y > 920 and x > 1500:
            entered[0] = True

    monkeypatch.setattr(luxcavation, "sleep", lambda _s: None)
    monkeypatch.setattr(luxcavation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(luxcavation.auto, "screenshot", modal_shot, raising=False)
    monkeypatch.setattr(luxcavation.auto, "take_screenshot", lambda: modal_shot)
    monkeypatch.setattr(luxcavation.auto, "find_element", fake_find_element)
    monkeypatch.setattr(
        luxcavation.auto,
        "click_element",
        lambda target, **_kw: (849, 874) if target == "luxcavation/thread_enter_up80_assets.png" else None,
    )
    monkeypatch.setattr(luxcavation.auto, "find_text_element", fake_ocr)
    monkeypatch.setattr(luxcavation.auto, "mouse_swipe_for_scroll", lambda *a, **kw: swipes.append((a, kw)))
    monkeypatch.setattr(luxcavation.auto, "mouse_click", fake_click)
    monkeypatch.setattr(luxcavation.auto, "mouse_to_blank", lambda: None)

    luxcavation.thread_luxcavation(combat_count=1)

    assert swipes == []
    assert (1596, 957) in clicks


def test_thread_luxcavation_scrolls_only_when_modal_starts_at_top_tiers(monkeypatch):
    from tasks.daily import luxcavation

    top_shot = _make_dropdown_shot(color=30, stripe=True)
    bottom_shot = _make_dropdown_shot(color=110, stripe=True)
    frames = [top_shot, bottom_shot]
    swipe_idx = [0]
    clicks = []
    swipes = []
    entered = [False]

    def fake_swipe(x, y, dy=0, duration=0.25):
        swipes.append((x, y, dy, duration))
        swipe_idx[0] = 1

    def fake_take():
        shot = frames[swipe_idx[0]]
        luxcavation.auto.screenshot = shot
        return shot

    def fake_find_element(target, find_type="image", **_kw):
        if target == "teams/identify_assets.png":
            return (2400, 355) if entered[0] else None
        if target == "luxcavation/thread_consume.png":
            if find_type == "image_with_multiple_targets":
                return [(1614, 1002), (1614, 797), (1614, 592)]
            return (1614, 797)
        return None

    def fake_ocr(_t, my_crop=None, only_text=False):
        if not only_text or my_crop is None:
            return None
        y_mid = (my_crop[1] + my_crop[3]) / 2
        if y_mid < 160:
            return ["每日加成", "3/3"]
        if swipe_idx[0] == 0:
            if y_mid < 650:
                return ["推荐等级Lv20"]
            if y_mid < 850:
                return ["推荐等级Lv30"]
            return ["推荐等级Lv40"]
        if y_mid < 650:
            return ["推荐等级Lv40"]
        if y_mid < 850:
            return ["推荐等级Lv50"]
        return ["推荐等级Lv60"]

    def fake_click(x, y):
        clicks.append((x, y))
        if y > 920 and x > 1500:
            entered[0] = True

    monkeypatch.setattr(luxcavation, "sleep", lambda _s: None)
    monkeypatch.setattr(luxcavation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(luxcavation.auto, "screenshot", top_shot, raising=False)
    monkeypatch.setattr(luxcavation.auto, "take_screenshot", fake_take)
    monkeypatch.setattr(luxcavation.auto, "find_element", fake_find_element)
    monkeypatch.setattr(
        luxcavation.auto,
        "click_element",
        lambda target, **_kw: (849, 874) if target == "luxcavation/thread_enter_up80_assets.png" else None,
    )
    monkeypatch.setattr(luxcavation.auto, "find_text_element", fake_ocr)
    monkeypatch.setattr(luxcavation.auto, "mouse_swipe_for_scroll", fake_swipe)
    monkeypatch.setattr(luxcavation.auto, "mouse_click", fake_click)
    monkeypatch.setattr(luxcavation.auto, "mouse_to_blank", lambda: None)

    luxcavation.thread_luxcavation(combat_count=1)

    assert len(swipes) == 2
    assert (1596, 957) in clicks


def test_linux_blank_coordinates_avoid_top_left_corner_and_block_desktop_clicks(monkeypatch):
    from module.automation.input_handlers import linux_input

    monkeypatch.setattr(linux_input, "is_wayland_session", lambda: False)
    monkeypatch.setattr(linux_input, "get_isolated_x11_display", lambda: None)
    monkeypatch.setattr(linux_input.cfg, "set_win_size", 1440)
    handler = object.__new__(linux_input.LinuxInput)
    handler.wait_pause = lambda: None
    handler.get_mouse_position = lambda: (500, 500)

    clicked = []
    moved = []
    backend = SimpleNamespace(
        click=lambda x, y: clicked.append((x, y)),
        moveTo=lambda x, y, duration=0: moved.append((x, y)),
    )
    monkeypatch.setattr(linux_input, "pyautogui", backend)

    # 1. 前台游戏窗口：默认空白点远离左上角 (0..50, 0..50) 开始菜单
    active_handle = SimpleNamespace(
        _hwnd=12345,
        rect=lambda _c=True: (0, 0, 2560, 1440),
        monitor_info={"Monitor": (0, 0, 2560, 1440)},
        isMinimized=False,
        isActive=True,
    )
    monkeypatch.setattr(linux_input.screen, "handle", active_handle)
    assert handler.mouse_click_blank() is True
    assert 20 <= clicked[0][0] <= 70
    assert clicked[0][1] >= 250

    handler.mouse_to_blank()
    assert moved[0] == (40, 320)

    # 2. 最小化到桌面时禁止输入并尝试恢复窗口
    restore_mock = Mock()
    minimized_handle = SimpleNamespace(
        _hwnd=12345,
        rect=lambda _c=True: (0, 0, 2560, 1440),
        monitor_info={"Monitor": (0, 0, 2560, 1440)},
        isMinimized=True,
        restore=restore_mock,
    )
    monkeypatch.setattr(linux_input.screen, "handle", minimized_handle)
    assert handler.mouse_click_blank() is False
    restore_mock.assert_called_once_with(activate=True)

    # 3. 切到桌面/非前台时禁止向桌面触发空白点击
    fg_mock = Mock()
    bg_handle = SimpleNamespace(
        _hwnd=12345,
        rect=lambda _c=True: (0, 0, 2560, 1440),
        monitor_info={"Monitor": (0, 0, 2560, 1440)},
        isMinimized=False,
        isActive=False,
        setForeground=fg_mock,
    )
    monkeypatch.setattr(linux_input.screen, "handle", bg_handle)
    assert handler.mouse_click_blank() is False
    fg_mock.assert_called_once()


def test_farming_center_daily_page_fits_without_clipping_and_window_resizes(monkeypatch):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    from app import farming_interface, my_app

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(farming_interface.FarmingInterface, "_listener_start", lambda _self: None)
    monkeypatch.setattr(my_app, "IS_LINUX", True)

    fi = farming_interface.FarmingInterface()
    fi.interface_center.switch_to_page("daily_task")
    fi.resize(1100, 720)
    fi.show()
    app.processEvents()
    p = fi.interface_center.daily_task
    assert p.page_general.minimumSizeHint().width() <= p.scroll_general.viewport().width()

    # 验证 MainWindow 边缘拖拽缩放事件过滤器逻辑
    from PySide6.QtWidgets import QWidget

    win_stub = QWidget()
    win_stub.resize(1160, 760)
    win_stub._isResizeEnabled = True
    win_stub._edge_resize_cursor_active = False
    resize_calls = []
    win_handle = SimpleNamespace(startSystemResize=lambda edges: resize_calls.append(edges) or True)
    monkeypatch.setattr(win_stub, "windowHandle", lambda: win_handle)

    press = QMouseEvent(
        QEvent.MouseButtonPress,
        QPointF(1158, 758),
        QPointF(1158, 758),
        Qt.LeftButton,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    handled = my_app.MainWindow.eventFilter(win_stub, win_stub, press)
    assert handled is True
    assert resize_calls == [Qt.RightEdge | Qt.BottomEdge]
    win_stub.close()
    fi.close()


def test_lunacy_to_enkephalin_clears_hover_and_fast_chains_purchases(monkeypatch):
    from tasks.base import make_enkephalin_module as mem

    shot = Image.new("L", (2560, 1440), 40)
    craft_calls = []
    take_calls = [0]
    stage = [0]  # 0: 26, 1: 52, 2: 78
    hovered_confirm = [False]

    def fake_craft(cancel=True, skip=True, *, task_name="体力换饼"):
        craft_calls.append((cancel, skip, task_name))
        return True

    def fake_take():
        take_calls[0] += 1
        return shot

    def fake_find(target, **_kw):
        costs = {0: "26", 1: "52", 2: "78"}
        return (1227, 586) if target == f"enkephalin/lunacy_spend_{costs[stage[0]]}_assets.png" else None

    def fake_click_element(target, **_kw):
        if target == "enkephalin/enkephalin_confirm_assets.png":
            # 模拟未移开光标导致确认按钮悬停变橙（相似度 0.27 无法匹配）
            if hovered_confirm[0]:
                return False
            hovered_confirm[0] = True
            stage[0] += 1
            return True
        if target in ("enkephalin/use_lunacy_assets.png", "enkephalin/enkephalin_cancel_assets.png"):
            return True
        return False

    def fake_to_blank():
        hovered_confirm[0] = False

    monkeypatch.setattr(mem.auto, "sleep", lambda _s: None)
    monkeypatch.setattr(mem, "make_enkephalin_module", fake_craft)
    monkeypatch.setattr(mem, "retry", lambda: True)
    monkeypatch.setattr(mem.cfg, "Dr_Grandet_mode", False)
    monkeypatch.setattr(mem.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mem.auto, "take_screenshot", fake_take)
    monkeypatch.setattr(mem.auto, "find_element", fake_find)
    monkeypatch.setattr(mem.auto, "click_element", fake_click_element)
    monkeypatch.setattr(mem.auto, "mouse_to_blank", fake_to_blank)
    monkeypatch.setattr(mem.auto, "find_language_text", lambda *_a, **_kw: False)

    mem.lunacy_to_enkephalin(times=2)

    assert stage[0] == 2
    # retry() 后复用截图，仅首轮调用一次 take_screenshot，无 27 秒悬停死循环
    assert take_calls[0] == 1
    assert craft_calls == [(False, False, "狂气换体"), (True, False, "体力换饼")]


def test_lunacy_to_enkephalin_falls_back_to_confirm_ocr_when_hovered(monkeypatch):
    from tasks.base import make_enkephalin_module as mem

    shot = Image.new("L", (2560, 1440), 40)
    stage = [0]
    ocr_clicks = []

    def fake_find(target, **_kw):
        costs = {0: "26", 1: "52", 2: "78"}
        return (1227, 586) if target == f"enkephalin/lunacy_spend_{costs[stage[0]]}_assets.png" else None

    def fake_click_element(target, **_kw):
        if target == "enkephalin/enkephalin_confirm_assets.png":
            return False
        return target in ("enkephalin/use_lunacy_assets.png", "enkephalin/enkephalin_cancel_assets.png")

    def fake_mouse_click(x, y):
        ocr_clicks.append((x, y))
        stage[0] += 1
        return True

    monkeypatch.setattr(mem.auto, "sleep", lambda _s: None)
    monkeypatch.setattr(mem, "make_enkephalin_module", lambda **_kw: True)
    monkeypatch.setattr(mem, "retry", lambda: True)
    monkeypatch.setattr(mem.cfg, "Dr_Grandet_mode", False)
    monkeypatch.setattr(mem.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mem.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(mem.auto, "find_element", fake_find)
    monkeypatch.setattr(mem.auto, "click_element", fake_click_element)
    monkeypatch.setattr(mem.auto, "mouse_to_blank", lambda: None)
    monkeypatch.setattr(
        mem.auto,
        "find_language_text",
        lambda zh, _en, my_crop=None: [170, 50] if zh == "确认" and my_crop is not None else False,
    )
    monkeypatch.setattr(mem.auto, "mouse_click", fake_mouse_click)

    mem.lunacy_to_enkephalin(times=2)

    assert stage[0] == 2
    assert ocr_clicks == [(1470, 1065), (1470, 1065)]


def test_lunacy_to_enkephalin_skips_second_craft_if_nothing_purchased(monkeypatch):
    from tasks.base import make_enkephalin_module as mem

    shot = Image.new("L", (2560, 1440), 40)
    craft_calls = []

    monkeypatch.setattr(mem.auto, "sleep", lambda _s: None)
    monkeypatch.setattr(mem, "make_enkephalin_module", lambda **kw: craft_calls.append(kw) or True)
    monkeypatch.setattr(mem, "retry", lambda: True)
    monkeypatch.setattr(mem.cfg, "Dr_Grandet_mode", False)
    monkeypatch.setattr(mem.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(mem.auto, "find_element", lambda *_a, **_kw: None)
    monkeypatch.setattr(mem.auto, "click_element", lambda *_a, **_kw: True)
    monkeypatch.setattr(mem.auto, "mouse_to_blank", lambda: None)

    mem.lunacy_to_enkephalin(times=2)

    assert len(craft_calls) == 1


def test_build_script_task_plan_runs_refill_and_daily_before_rewards(monkeypatch):
    from tasks.base import script_task_scheme

    monkeypatch.setattr(script_task_scheme.cfg, "buy_enkephalin", True)
    monkeypatch.setattr(script_task_scheme.cfg, "daily_task", True)
    monkeypatch.setattr(script_task_scheme.cfg, "get_reward", True)
    monkeypatch.setattr(script_task_scheme.cfg, "mirror", True)

    plan = script_task_scheme.build_script_task_plan()
    assert len(plan) == 4
    assert plan[0] is script_task_scheme.Buy_enkephalin
    assert plan[1].__name__ == "wrapper"  # Daily_task_wrapper closure
    assert plan[2] is script_task_scheme.to_get_reward
    assert plan[3] is script_task_scheme.Mirror_task

    # 验证左侧 UI 选项排布与实际执行顺序一致
    app = QApplication.instance() or QApplication([])
    assert app is not None
    monkeypatch.setattr(farming_interface.FarmingInterface, "_listener_start", lambda _self: None)
    fi = farming_interface.FarmingInterface()
    layout = fi.interface_left.setting_options
    widgets = [layout.itemAt(i).widget() for i in range(layout.count())]
    assert widgets.index(fi.interface_left.buy_enkephalin) < widgets.index(fi.interface_left.daily_task)
    assert widgets.index(fi.interface_left.daily_task) < widgets.index(fi.interface_left.get_reward)
    assert widgets.index(fi.interface_left.get_reward) < widgets.index(fi.interface_left.mirror)
    fi.close()


def test_emergency_stop_unwinds_worker_without_deadlocking_logging_rlock(monkeypatch):
    import threading

    from module.logger import log
    from module.my_error.my_error import userStopError
    from tasks.base import script_task_scheme

    app = QApplication.instance() or QApplication([])
    assert app is not None

    monkeypatch.setattr(script_task_scheme.cfg, "get_value", lambda key, default=None: False)

    for round_idx in range(5):
        entered = threading.Event()

        def noisy_worker():
            entered.set()
            counter = 0
            while True:
                log.debug(f"stress-log-{round_idx}-{counter}")
                counter += 1
                script_task_scheme.auto.sleep(0.002)

        monkeypatch.setattr(script_task_scheme, "script_task", noisy_worker)
        worker = script_task_scheme.my_script_task()
        worker.start()
        assert entered.wait(timeout=2.0) is True

        worker.terminate()
        assert worker.wait(3000) is True
        assert isinstance(worker.exception, userStopError)

        # 若线程被强杀并泄漏 logging.Handler.lock，此处会立即永久死锁。
        log.debug(f"main-thread-after-stop-{round_idx}")
        script_task_scheme.auto.clear_img_cache()


def test_emergency_stop_immediately_blocks_inputs_and_wakes_paused_worker(monkeypatch):
    import threading
    import time

    from module.automation import auto
    from module.automation.input_handlers import AbstractInput
    from module.my_error.my_error import ScriptStopInterrupt

    clicks = []

    class DummyInput(AbstractInput):
        def mouse_click(self, x, y, times=1, move_back=False):
            clicks.append((x, y, times))
            return True

    original_handler = auto.input_handler
    dummy = DummyInput()
    dummy.bind_stop_event(auto._stop_event)
    monkeypatch.setattr(auto, "input_handler", dummy)
    monkeypatch.setattr(auto, "mouse_click", auto._run_business_interaction("mouse_click"))

    try:
        auto.clear_stop()
        assert auto.mouse_click(10, 20) is True
        assert clicks == [(10, 20, 1)]

        # 触发急停后所有后续输入、截图与等待均被立即拦截
        auto.request_stop()
        with pytest.raises(ScriptStopInterrupt):
            auto.mouse_click(30, 40)
        with pytest.raises(ScriptStopInterrupt):
            auto.take_screenshot()
        with pytest.raises(ScriptStopInterrupt):
            auto.sleep(5)
        assert auto.monitor_mouse_click(50, 60) is False
        assert clicks == [(10, 20, 1)]

        # 处于暂停等待的线程在急停时应被毫秒级唤醒并抛出 ScriptStopInterrupt
        auto.clear_stop()
        dummy.set_pause()
        assert dummy.is_pause is True
        caught: list[BaseException] = []
        started = threading.Event()

        def paused_runner():
            started.set()
            try:
                dummy.wait_pause()
            except BaseException as exc:
                caught.append(exc)

        thread = threading.Thread(target=paused_runner, daemon=True)
        thread.start()
        assert started.wait(timeout=1.0) is True
        time.sleep(0.05)

        t0 = time.monotonic()
        auto.request_stop()
        thread.join(timeout=1.0)
        elapsed = time.monotonic() - t0
        assert thread.is_alive() is False
        assert elapsed < 0.5
        assert len(caught) == 1 and isinstance(caught[0], ScriptStopInterrupt)
    finally:
        auto.clear_stop()
        auto.input_handler = original_handler


def test_farming_interface_async_stop_keeps_ui_responsive_until_thread_exits(monkeypatch):
    app = QApplication.instance() or QApplication([])
    assert app is not None

    monkeypatch.setattr(farming_interface.cfg, "simulator", False)
    monkeypatch.setattr(farming_interface.cfg, "set_reduce_miscontact", False)
    monkeypatch.setattr(farming_interface.auto, "reset_safety_locks", Mock())
    clear_cache_mock = Mock()
    monkeypatch.setattr(farming_interface.auto, "clear_img_cache", clear_cache_mock)

    left = farming_interface.FarmingInterfaceLeft()
    running = [True]
    nudges = []
    fake_script = SimpleNamespace(
        isRunning=lambda: running[0],
        terminate=Mock(),
        wait=Mock(),
        nudge_stop=lambda: nudges.append(True) or True,
    )
    left.my_script = fake_script
    left._set_link_start_visual_state("running")
    left.sync_pause_resume_button()
    left.show_emergency_stop_overlay()

    # 第一次点击急停：线程尚未在 200ms 内退出，UI 应立即进入“停止中...”且保持响应
    left.start_and_stop_tasks()
    assert left._stopping is True
    assert left.link_start_button.get_text() == "停止中..."
    assert left.link_start_button.button.isEnabled() is False
    assert left.pause_resume_button.button.isEnabled() is False
    assert left._emergency_stop_overlay.isVisible() is True
    assert left._emergency_stop_overlay.stop_button.isEnabled() is False
    assert "正在急停" in left._emergency_stop_overlay.status_label.text()
    assert left._stop_poll_timer.isActive() is True
    fake_script.terminate.assert_called_once()
    fake_script.wait.assert_called_once_with(left._STOP_SYNC_WAIT_MS)

    # 停止中重复按急停快捷键只补发中断，不重置或重复切换状态
    left.my_stop_shortcut()
    assert len(nudges) == 1
    assert left._stopping is True

    # 轮询时线程仍运行则继续补发中断
    left._poll_script_stop()
    assert len(nudges) == 2
    assert left._stopping is True

    # 线程最终退出后，UI 立即完成收尾恢复可操作状态
    running[0] = False
    left._poll_script_stop()
    assert left._stopping is False
    assert left._stop_poll_timer.isActive() is False
    assert left.link_start_button.get_text() == "Link Start!"
    assert left.link_start_button.button.isEnabled() is True
    assert left._emergency_stop_overlay.isVisible() is False
    clear_cache_mock.assert_called_once()

    left.hide_emergency_stop_overlay(close=True)
    left.close()
