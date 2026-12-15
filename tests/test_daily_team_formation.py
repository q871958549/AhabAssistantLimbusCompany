import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from module.config import TeamSetting
from tasks.base import script_task_scheme
from tasks.teams import team_formation


def _dummy_shot(width: int = 2560, height: int = 1440):
    return Image.new("L", (width, height), 0)


@pytest.mark.parametrize("words, expected", [
    (["参战人数", "12/12"], (12, 12)),
    (["1/12", "参战人数"], (1, 12)),
    (["参战人数", "2/12", "2"], (2, 12)),
    (["2", "2/12", "参战人数"], (2, 12)),
    (["2", "/12"], (2, 12)),
    (["1", "/", "12"], (1, 12)),
    (["/12", "参战人数"], (0, 12)),
    (["参战人数", "0/12"], (0, 12)),
    (["12", "2/1", "12", "参战人数"], (None, None)),
    (["/1", "12", "参战人数"], (None, None)),
    (["/12", "2", "参战人数"], (None, None)),
    (["2/1"], (None, None)),
    (["1/12", "2/12"], (None, None)),
    (["123/12"], (None, None)),
    (["12/13"], (None, None)),
    (["参战人数", "0/0"], (None, None)),
    (["奖励", "65"], (None, None)),
])
def test_deployment_count_rejects_clipped_and_overlapping_limits(words, expected):
    assert team_formation._parse_sinner_count_texts(words) == expected


def test_resolve_daily_sinner_order_priority(monkeypatch):
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", [0, 2, 0, 1] + [0] * 8, raising=False)
    order, source = team_formation.resolve_daily_sinner_order(team_number=1, max_sinners=12)
    assert order == [0, 2, 0, 1] + [0] * 8
    assert source == "daily"

    # 日常未单独指定时，优先沿用已启用的镜牢同编号队伍
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", [0] * 12, raising=False)
    monkeypatch.setattr(team_formation.cfg, "teams_be_select", [False, True], raising=False)
    teams_dict = {
        "1": TeamSetting(team_number=3, sinner_order=[1, 2, 3, 4, 5] + [0] * 7),
        "2": TeamSetting(team_number=3, sinner_order=[0, 0, 1, 2, 3] + [0] * 7),
    }
    monkeypatch.setattr(team_formation.cfg.config, "teams", teams_dict)
    order, source = team_formation.resolve_daily_sinner_order(team_number=3, max_sinners=12)
    assert order == [0, 0, 1, 2, 3] + [0] * 7
    assert source == "mirror:2"

    # 没有同编号镜牢队伍时，回退到按参战上限默认顺选
    order_fb, source_fb = team_formation.resolve_daily_sinner_order(team_number=9, max_sinners=6)
    assert order_fb == [1, 2, 3, 4, 5, 6, 0, 0, 0, 0, 0, 0]
    assert source_fb == "fallback"


def test_ensure_daily_team_formation_skips_when_selected_badges_present(monkeypatch):
    shot = _dummy_shot()
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", [0] * 12, raising=False)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(team_formation.auto, "find_element", lambda target, **_kw: [(450, 500)] if target in ("teams/identify_assets.png", "teams/selected.png") else None)
    monkeypatch.setattr(team_formation.auto, "find_text_element", lambda *_a, **_kw: pytest_fail_if_called())

    called = []
    monkeypatch.setattr(team_formation, "team_formation", lambda *a, **kw: called.append((a, kw)))
    monkeypatch.setattr(team_formation, "clean_team", lambda: called.append(("clean",)))

    assert team_formation.ensure_daily_team_formation(1) is False
    assert called == []


def pytest_fail_if_called():
    raise AssertionError("selected.png 命中后不应再触发冗余的 OCR 检查")


def test_ensure_daily_team_formation_skips_when_ocr_shows_nonzero_count(monkeypatch):
    shot = _dummy_shot()
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", [0] * 12, raising=False)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: [] if target == "teams/selected.png" else ((2390, 355) if target == "teams/identify_assets.png" else None),
    )
    monkeypatch.setattr(team_formation.auto, "find_text_element", lambda *_a, **_kw: ["参战人数", "6/12"])

    called = []
    monkeypatch.setattr(team_formation, "team_formation", lambda *a, **kw: called.append((a, kw)))

    assert team_formation.ensure_daily_team_formation(1) is False
    assert called == []


def test_ensure_daily_team_formation_forms_team_without_clean_when_empty(monkeypatch):
    shot = _dummy_shot()
    custom_order = [0, 2, 0, 1, 0, 0, 3, 4, 0, 0, 0, 0]
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", custom_order, raising=False)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: [] if target == "teams/selected.png" else ((2390, 355) if target == "teams/identify_assets.png" else None),
    )
    # 模拟游戏截图红字 0 在灰度图里被吞字，仅返回 '/12'
    monkeypatch.setattr(team_formation.auto, "find_text_element", lambda *_a, **_kw: ["/12", "参战人数"])

    form_calls = []
    clean_calls = []
    monkeypatch.setattr(team_formation, "clean_team", lambda: clean_calls.append(True))
    monkeypatch.setattr(
        team_formation,
        "team_formation",
        lambda order, clear_first=True: form_calls.append((list(order), clear_first)),
    )

    assert team_formation.ensure_daily_team_formation(1) is True
    assert clean_calls == []
    assert form_calls == [(custom_order, False)]


def test_ensure_daily_team_formation_dismisses_popup_and_forms_team(monkeypatch):
    shot = _dummy_shot()
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", [1, 2, 3, 4, 5, 6] + [0] * 6, raising=False)
    monkeypatch.setattr(team_formation, "sleep", lambda _s: None)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)

    clicks = []
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (1230, 986) if target == "teams/none_sinner_assets.png" else None,
    )
    monkeypatch.setattr(
        team_formation.auto,
        "click_element",
        lambda target, **_kw: clicks.append(target) or (1230, 986),
    )
    monkeypatch.setattr(team_formation.auto, "find_text_element", lambda *_a, **_kw: ["/12", "参战人数"])

    form_calls = []
    monkeypatch.setattr(
        team_formation,
        "team_formation",
        lambda order, clear_first=True: form_calls.append((list(order), clear_first)),
    )

    assert team_formation.ensure_daily_team_formation(1) is True
    assert clicks == ["teams/none_sinner_assets.png"]
    assert form_calls == [([1, 2, 3, 4, 5, 6] + [0] * 6, False)]


def test_enter_daily_battle_recovers_if_popup_appears_after_click(monkeypatch):
    monkeypatch.setattr(script_task_scheme, "ensure_daily_team_formation", lambda _team: False)
    dismiss_seq = iter([True, False])
    monkeypatch.setattr(script_task_scheme, "dismiss_no_sinner_popup", lambda take_screenshot=False: next(dismiss_seq))
    monkeypatch.setattr(
        script_task_scheme,
        "resolve_daily_sinner_order",
        lambda _team: ([1, 2, 3, 4, 5, 0, 0, 0, 0, 0, 0, 0], "daily"),
    )

    form_calls = []
    monkeypatch.setattr(
        script_task_scheme,
        "team_formation",
        lambda order, clear_first=True: form_calls.append((list(order), clear_first)),
    )
    to_battle_calls = []
    monkeypatch.setattr(script_task_scheme.battle, "to_battle", lambda: to_battle_calls.append(True) or True)

    assert script_task_scheme._enter_daily_battle(1) is True
    assert len(to_battle_calls) == 2
    assert form_calls == [([1, 2, 3, 4, 5] + [0] * 7, False)]

    # 正常无弹窗时只调用一次 battle.to_battle()，无任何重编队
    to_battle_calls.clear()
    form_calls.clear()
    monkeypatch.setattr(script_task_scheme, "dismiss_no_sinner_popup", lambda take_screenshot=False: False)
    assert script_task_scheme._enter_daily_battle(1) is True
    assert len(to_battle_calls) == 1
    assert form_calls == []


def test_daily_formation_dialog_and_page_daily_task_integration(monkeypatch):
    from app import farming_interface, page_card
    from app.widget.daily_formation_dialog import DailyFormationDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None

    monkeypatch.setattr(farming_interface.FarmingInterface, "_listener_start", lambda _self: None)
    monkeypatch.setattr(page_card.cfg, "daily_teams", 1, raising=False)
    monkeypatch.setattr(page_card.cfg, "daily_sinner_order", [0] * 12, raising=False)
    monkeypatch.setattr(page_card.cfg, "teams_be_select", [True], raising=False)
    monkeypatch.setattr(
        page_card.cfg.config,
        "teams",
        {"1": TeamSetting(team_number=1, sinner_order=[2, 0, 1] + [0] * 9)},
    )

    saved_calls = []

    def fake_set_value(key, val, **_kw):
        if key == "daily_sinner_order":
            saved_calls.append((key, list(val)))
            monkeypatch.setattr(page_card.cfg, key, list(val), raising=False)

    monkeypatch.setattr(page_card.cfg, "set_value", fake_set_value)
    monkeypatch.setattr(page_card.cfg, "flush", lambda: None)

    dialog = DailyFormationDialog([0] * 12, team_number=1)
    # 选中第 0、3 位，再取消第 0 位验证顺延重排
    dialog.toggle_sinner(0)
    dialog.toggle_sinner(3)
    assert dialog.get_sinner_order()[:4] == [1, 0, 0, 2]
    dialog.toggle_sinner(0)
    assert dialog.get_sinner_order()[:4] == [0, 0, 0, 1]

    # 同步镜牢同编号队伍
    assert dialog.sync_from_mirror_team() is True
    assert dialog.get_sinner_order() == [2, 0, 1] + [0] * 9

    # 清空后恢复自动匹配
    dialog.clear_order()
    assert dialog.get_sinner_order() == [0] * 12

    # 模拟点击按钮弹窗保存并校验 PageDailyTask 按钮文本刷新与宽度不溢出
    fi = farming_interface.FarmingInterface()
    fi.interface_center.switch_to_page("daily_task")
    fi.resize(1100, 720)
    fi.show()
    app.processEvents()

    daily_page = fi.interface_center.daily_task
    assert daily_page.daily_formation_button.text() == "自动(沿用镜牢队伍)"
    assert daily_page.page_general.minimumSizeHint().width() <= daily_page.scroll_general.viewport().width()

    class _FakeDialog:
        def __init__(self, *_a, **_kw):
            pass

        def exec(self):
            return True

        def get_sinner_order(self):
            return [1, 2, 0, 3] + [0] * 8

    monkeypatch.setattr(page_card, "DailyFormationDialog", _FakeDialog)
    daily_page.open_daily_formation_dialog()
    assert saved_calls == [("daily_sinner_order", [1, 2, 0, 3] + [0] * 8)]
    assert daily_page.daily_formation_button.text() == "已选 3 人"
    dialog.close()
    fi.close()


def _slot_center(slot: int, identify_pos=(2400, 355), scale: float = 1.0):
    first_x = identify_pos[0] - 1800 * scale
    first_y = identify_pos[1] + 130 * scale
    return (int(first_x + 270 * (slot % 6) * scale), int(first_y + 500 * (slot // 6) * scale))


def test_ensure_daily_team_formation_reforms_with_clear_when_only_1_sinner_selected_but_6_configured(monkeypatch):
    shot = _dummy_shot()
    user_order = [0, 3, 0, 1, 5, 0, 0, 0, 6, 2, 0, 4]
    identify_pos = (2400, 355)
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", user_order, raising=False)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (
            [(855, 499)]
            if target == "teams/selected.png"
            else (identify_pos if target == "teams/identify_assets.png" else None)
        ),
    )
    monkeypatch.setattr(team_formation.auto, "find_text_element", lambda *_a, **_kw: ["参战人数", "1/12"])

    form_calls = []
    monkeypatch.setattr(
        team_formation,
        "team_formation",
        lambda order, clear_first=True: form_calls.append((list(order), clear_first)),
    )

    assert team_formation.ensure_daily_team_formation(1) is True
    assert form_calls == [(user_order, True)]


def test_ensure_daily_team_formation_skips_with_zero_ocr_when_all_6_configured_slots_match(monkeypatch):
    shot = _dummy_shot()
    user_order = [0, 3, 0, 1, 5, 0, 0, 0, 6, 2, 0, 4]
    identify_pos = (2400, 355)
    expected_badges = [_slot_center(slot, identify_pos) for slot in (1, 3, 4, 8, 9, 11)]
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", user_order, raising=False)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (
            expected_badges
            if target == "teams/selected.png"
            else (identify_pos if target == "teams/identify_assets.png" else None)
        ),
    )
    monkeypatch.setattr(team_formation.auto, "find_text_element", lambda *_a, **_kw: pytest_fail_if_called())

    called = []
    monkeypatch.setattr(team_formation, "team_formation", lambda *a, **kw: called.append((a, kw)))
    monkeypatch.setattr(team_formation, "clean_team", lambda: called.append(("clean",)))

    assert team_formation.ensure_daily_team_formation(1) is False
    assert called == []


def test_ensure_daily_team_formation_skips_when_stage_caps_configured_sinners(monkeypatch):
    shot = _dummy_shot()
    configured_8 = [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0]
    identify_pos = (2400, 355)
    badges_6 = [_slot_center(slot, identify_pos) for slot in range(6)]
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", configured_8, raising=False)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (
            badges_6
            if target == "teams/selected.png"
            else (identify_pos if target == "teams/identify_assets.png" else None)
        ),
    )
    monkeypatch.setattr(team_formation.auto, "find_text_element", lambda *_a, **_kw: ["参战人数", "6/6"])

    called = []
    monkeypatch.setattr(team_formation, "team_formation", lambda *a, **kw: called.append((a, kw)))

    assert team_formation.ensure_daily_team_formation(1) is False
    assert called == []


def test_ensure_daily_team_formation_reforms_when_backup_count_short(monkeypatch):
    shot = _dummy_shot()
    configured_8 = [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0]
    identify_pos = (2400, 355)
    badges_7 = [_slot_center(slot, identify_pos) for slot in range(7)]
    monkeypatch.setattr(team_formation.cfg, "set_win_size", 1440)
    monkeypatch.setattr(team_formation.cfg, "daily_sinner_order", configured_8, raising=False)
    monkeypatch.setattr(team_formation.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(team_formation.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(
        team_formation.auto,
        "find_element",
        lambda target, **_kw: (
            badges_7
            if target == "teams/selected.png"
            else (identify_pos if target == "teams/identify_assets.png" else None)
        ),
    )

    form_calls = []
    monkeypatch.setattr(
        team_formation,
        "team_formation",
        lambda order, clear_first=True: form_calls.append((list(order), clear_first)),
    )

    # 7/12：前线 7 个相同，但缺少第 8 号替补 -> 清空重编
    monkeypatch.setattr(team_formation.auto, "find_text_element", lambda *_a, **_kw: ["参战人数", "7/12"])
    assert team_formation.ensure_daily_team_formation(1) is True
    assert form_calls == [(configured_8, True)]

    # 8/12：替补也齐了 -> 直接跳过
    form_calls.clear()
    monkeypatch.setattr(team_formation.auto, "find_text_element", lambda *_a, **_kw: ["参战人数", "8/12"])
    assert team_formation.ensure_daily_team_formation(1) is False
    assert form_calls == []
