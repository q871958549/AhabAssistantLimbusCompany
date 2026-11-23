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


def test_daily_task_wrapper_uses_continuous_combat_when_select_is_default_1(monkeypatch):
    from tasks.base import script_task_scheme

    exp_calls = []
    thread_calls = []
    monkeypatch.setattr(script_task_scheme, "back_init_menu", lambda: None)
    monkeypatch.setattr(script_task_scheme, "make_enkephalin_module", lambda: None)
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


def test_thread_luxcavation_scrolls_and_prefers_lv60_over_lv50(monkeypatch):
    from tasks.daily import luxcavation

    top_shot = _make_dropdown_shot(color=30, stripe=True)
    mid_shot = _make_dropdown_shot(color=70, stripe=False)
    bottom_shot = _make_dropdown_shot(color=110, stripe=True)
    frames = [top_shot, mid_shot, bottom_shot]
    swipe_idx = [0]
    clicks = []
    swipes = []

    def fake_swipe(x, y, dy=0, duration=0.25):
        swipes.append((x, y, dy, duration))
        if swipe_idx[0] < len(frames) - 1:
            swipe_idx[0] += 1

    monkeypatch.setattr(luxcavation, "sleep", lambda _s: None)
    monkeypatch.setattr(luxcavation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(luxcavation.auto, "screenshot", bottom_shot, raising=False)

    entered = [False]

    def fake_take():
        shot = frames[swipe_idx[0]]
        luxcavation.auto.screenshot = shot
        return shot

    def fake_find_element(target, find_type="image", **_kw):
        if target == "teams/identify_assets.png":
            return (2400, 355) if entered[0] else None
        if target == "luxcavation/thread_consume.png":
            if find_type == "image_with_multiple_targets":
                # 故意把 Lv50 放在 Lv60 前面，验证按等级降序优先点 Lv60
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
        if y_mid < 420:
            return ["连续进行×3"]
        if y_mid < 650:
            return ["推荐等级Lv40"]
        if y_mid < 850:
            return ["推荐等级Lv50"]
        return ["推荐等级Lv60"]

    def fake_click(x, y):
        clicks.append((x, y))
        if y > 920 and x > 1500:
            entered[0] = True

    monkeypatch.setattr(luxcavation.auto, "take_screenshot", fake_take)
    monkeypatch.setattr(luxcavation.auto, "find_element", fake_find_element)
    monkeypatch.setattr(luxcavation.auto, "click_element", fake_click_element)
    monkeypatch.setattr(luxcavation.auto, "find_text_element", fake_ocr)
    monkeypatch.setattr(luxcavation.auto, "mouse_swipe_for_scroll", fake_swipe)
    monkeypatch.setattr(luxcavation.auto, "mouse_click", fake_click)
    monkeypatch.setattr(luxcavation.auto, "mouse_to_blank", lambda: None)

    luxcavation.thread_luxcavation(combat_count=3)

    # 滚动到底部（经历 3 帧变化后 1 次不变停止）
    assert len(swipes) == 3
    # 首个尝试点击的关卡入口必须对应 Lv60 (cx=1614, cy=1002 -> click=(1596, 957))
    assert (1596, 957) in clicks


def test_linux_blank_coordinates_avoid_top_left_corner_and_block_desktop_clicks(monkeypatch):
    from module.automation.input_handlers import linux_input

    monkeypatch.setattr(linux_input, "is_wayland_session", lambda: False)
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
