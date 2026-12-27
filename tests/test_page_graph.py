"""Offline unit tests for the six-page OCR recognizer and guarded return navigator."""

from __future__ import annotations

from pathlib import Path

import pytest

from module.navigation import (
    CORE_PAGES,
    PAGES,
    NavStep,
    classify_page,
    is_return_action_allowed,
    is_settings_overlay,
    next_return_step,
    normalize,
    plan_return_action,
    return_to_lobby,
)

LOBBY_SAMPLE = [
    "复制",
    "SEASON8LIMBUSPASS",
    "Christmas Attendance Check Euent",
    "LUNACY",
    "LV",
    "罪人",
    "驾驶席",
    "放映室",
    "提取",
    "玻璃窗",
    "自动贩卖机",
    "23/136",
    "背包",
]

SINNERS_SAMPLE = [
    "预设#1",
    "流血·镜像迷宫",
    "《",
    "详情",
    "SINICOST",
    "000",
    "阿赖耶",
    "全人格",
    "编队",
    "LV.65",
    "全E.G.O",
    "高级定制",
    "外观投影",
    "罪人",
    "驾驶席",
    "玻璃窗",
    "提取",
]

IDENTITY_LIST_SAMPLE = [
    "编队#4",
    "人格",
    "E.G.0",
    "外观投影",
    "详情",
    "已拥有",
    "ALL",
    "SELECTED",
    "LV.65",
    "高级定制",
]

IDENTITY_DETAIL_SAMPLE = [
    "良秀",
    "蜘蛛巢之刃",
    "LV65",
    "IV",
    "0/0",
    "MAX",
    "MAX",
    "总览",
    "技能",
    "E.G.O",
    "理智值",
]

REFLECTRIAL_SAMPLE = [
    "VS",
    "Reflectrial",
    "醉手夜客",
    "切琢春",
    "8.5-1",
    "生效的效果",
    "查看",
    "推荐配置",
    "敌方详情",
    "流程说明",
    "-E.G.O：异想解析4阶段",
    "进入战斗",
]

BATTLE_SAMPLE = ["胜率", "伤害", "1600"]
SETTINGS_SAMPLE = ["设置", "画面", "声音", "退出游戏"]
MIRROR_MENU_SAMPLE = ["镜像迷宫", "开始探索", "难度"]


def test_normalize_collapses_whitespace_and_ocr_variants() -> None:
    assert normalize("  e.g.0  Lv. 65 ") == "E.G.OLV65"


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (LOBBY_SAMPLE, "lobby"),
        (SINNERS_SAMPLE, "sinners"),
        (IDENTITY_LIST_SAMPLE, "identity_list"),
        (IDENTITY_DETAIL_SAMPLE, "identity_detail"),
        (REFLECTRIAL_SAMPLE, "reflectrial_menu"),
        (MIRROR_MENU_SAMPLE, "mirror_menu"),
        (BATTLE_SAMPLE, "battle"),
        (SETTINGS_SAMPLE, "danger"),
    ],
)
def test_classify_page_real_samples(texts: list[str], expected: str) -> None:
    match = classify_page(texts)
    assert match.name == expected


def test_sinners_is_never_misclassified_as_lobby() -> None:
    assert classify_page(SINNERS_SAMPLE).name == "sinners"
    assert classify_page(SINNERS_SAMPLE).name != "lobby"


def test_identity_list_tolerates_bleed_through_sinicost() -> None:
    assert classify_page([*IDENTITY_LIST_SAMPLE, "SINICOST"]).name == "identity_list"
    assert classify_page(SINNERS_SAMPLE).name == "sinners"


def test_attendance_event_popup_overrides_lobby() -> None:
    popup_sample = [
        "EV062",
        "Christmas Attendance Check Event",
        "Collectmore attendance checks during the event and unlockgreaterrewards.",
        "第2天",
        "COMPLETE",
        "玻璃窗",
        "驾驶席",
    ]
    match = classify_page(popup_sample)
    assert match.name == "event_popup"
    assert match.name != "lobby"
    step = next_return_step("event_popup")
    assert step is not None
    assert step.kind == "click_template"
    assert step.target == "home/event_close_x_assets.png"


@pytest.mark.parametrize(
    ("texts", "expected"),
    [
        (["迷宫进度", "暂停探索", "返回玻璃窗"], "mirror_pause_dialog"),
        (["探索完成", "探索结果"], "mirror_result"),
        (["领取奖励", "奖励选择"], "mirror_reward"),
        (["事件选项", "判定", "优势", "选择"], "event_choice"),
        (["攻击等级", "防御等级", "硬币威力"], "battle_detail_drawer"),
        (["经费", "E.G.O饰品", "商店", "3层"], "mirror_map"),
        (["LOADING", "连接中"], "loading"),
        (["TOUCH TO SCREEN"], "title_screen"),
    ],
)
def test_classify_extended_return_pages(texts: list[str], expected: str) -> None:
    assert classify_page(texts).name == expected


def test_action_whitelist_and_settings_distinction() -> None:
    assert is_settings_overlay(SETTINGS_SAMPLE) is True
    assert is_settings_overlay([*LOBBY_SAMPLE, "购买"]) is False

    settings_plan = plan_return_action(SETTINGS_SAMPLE)
    assert settings_plan.page == "danger"
    assert settings_plan.is_settings is True
    assert settings_plan.allow_esc is True
    assert settings_plan.allow_back_template is False

    purchase_plan = plan_return_action([*LOBBY_SAMPLE, "消耗狂气", "购买"])
    assert purchase_plan.page == "danger"
    assert purchase_plan.is_settings is False
    assert purchase_plan.allow_esc is False
    assert purchase_plan.allow_window is False
    assert purchase_plan.stop_reason is not None

    for protected in ("lobby", "sinners", "event_popup", "event_choice", "mirror_result", "mirror_reward", "battle"):
        assert is_return_action_allowed(protected, "press_esc") is False
        assert is_return_action_allowed(protected, "click_back_template") is False

    assert is_return_action_allowed("event_popup", "click_event_close") is True
    assert is_return_action_allowed("lobby", "click_event_close") is False
    assert is_return_action_allowed("identity_list", "click_back_template") is True
    assert is_return_action_allowed("battle_detail_drawer", "press_esc") is True


def test_lobby_with_exit_dialog_is_danger() -> None:
    assert classify_page([*LOBBY_SAMPLE, "退出游戏"]).name == "danger"


def test_empty_ocr_is_unknown_with_no_step() -> None:
    match = classify_page([])
    assert match.name == "unknown"
    assert next_return_step(match.name) is None


def test_next_return_steps_and_no_keyboard_kinds() -> None:
    assert set(CORE_PAGES).issubset(PAGES)

    sinners_step = next_return_step("sinners")
    assert sinners_step is not None
    assert sinners_step.kind == "click_text"
    assert sinners_step.target == "玻璃窗"
    assert sinners_step.region[1] >= 0.8

    for page_name in ("identity_list", "identity_detail"):
        step = next_return_step(page_name)
        assert step is not None
        assert step.kind == "click_template"
        assert "back" in step.target

    for stop_page in ("lobby", "danger", "battle", "unknown"):
        assert next_return_step(stop_page) is None

    for spec in PAGES.values():
        if spec.back_step is not None:
            assert spec.back_step.kind in ("click_text", "click_template")
            if spec.back_step.kind == "click_template":
                asset = Path("assets/images/default/share") / spec.back_step.target
                assert asset.is_file(), f"missing template asset: {asset}"

    with pytest.raises(ValueError):
        NavStep(kind="key", target="esc", region=(0, 0, 1, 1), reason="forbidden")  # type: ignore[arg-type]


def test_return_to_lobby_walks_chain() -> None:
    frames = [IDENTITY_DETAIL_SAMPLE, IDENTITY_LIST_SAMPLE, SINNERS_SAMPLE, LOBBY_SAMPLE]
    idx = [0]
    actions: list[str] = []

    def observe() -> list[tuple[str, int, int]]:
        frame = frames[idx[0]]
        idx[0] += 1
        return [(t, 100, 100) for t in frame]

    def act(step: NavStep, _items: list[tuple[str, int, int]]) -> bool:
        actions.append(f"{step.kind}:{step.target}")
        return True

    res = return_to_lobby(observe, act)
    assert res.ok is True
    assert res.path == ["identity_detail", "identity_list", "sinners", "lobby"]
    assert len(actions) == 3


def test_return_to_lobby_stops_when_stuck() -> None:
    calls = [0]

    def observe() -> list[tuple[str, int, int]]:
        return [(t, 100, 100) for t in SINNERS_SAMPLE]

    def act(_step: NavStep, _items: list[tuple[str, int, int]]) -> bool:
        calls[0] += 1
        return True

    res = return_to_lobby(observe, act, max_same_page=2)
    assert res.ok is False
    assert res.reason == "stuck"
    assert calls[0] <= 2


@pytest.mark.parametrize("stop_sample,expected_reason", [(SETTINGS_SAMPLE, "danger"), (BATTLE_SAMPLE, "battle")])
def test_return_to_lobby_stops_immediately_on_danger_or_battle(
    stop_sample: list[str], expected_reason: str
) -> None:
    frames = [IDENTITY_DETAIL_SAMPLE, stop_sample]
    idx = [0]
    calls = [0]

    def observe() -> list[tuple[str, int, int]]:
        frame = frames[idx[0]]
        idx[0] += 1
        return [(t, 100, 100) for t in frame]

    def act(_step: NavStep, _items: list[tuple[str, int, int]]) -> bool:
        calls[0] += 1
        return True

    res = return_to_lobby(observe, act)
    assert res.ok is False
    assert res.reason == expected_reason
    assert res.path == ["identity_detail", expected_reason]
    assert calls[0] == 1


def test_pass_menu_ignores_static_promo_copy_while_real_purchase_stays_danger() -> None:
    pass_sample = [
        "战斗通行证",
        "通行证任务",
        "日常任务",
        "周常任务",
        "赛季任务",
        "边狱通行证组合包",
        "购买后立即提升10级通行证等级",
        "LIMBUSPASS生效中",
        "通行证等级",
    ]
    match = classify_page(pass_sample)
    assert match.name == "pass_menu"
    plan = plan_return_action(pass_sample)
    assert plan.page == "pass_menu"
    assert plan.step is not None and plan.step.target == "home/back2_assets.png"
    assert plan.allow_back_template is True
    assert plan.stop_reason is None

    for dialog in (["确认购买", "取消"], ["购买", "消耗狂气"]):
        d_plan = plan_return_action(dialog)
        assert d_plan.page == "danger"
        assert d_plan.allow_back_template is False


def test_drive_menu_is_not_misclassified_as_lobby_and_returns_via_window() -> None:
    drive_114355 = [
        "0124合包肉",
        "Cultivation",
        "活动开启",
        "切球馨",
        "折射轨道",
        "REWARD EXCHANGE",
        "玻璃窗",
        "驾驶席",
        "放映室",
        "提取",
        "自动贩卖机",
    ]
    match = classify_page(drive_114355)
    assert match.name == "drive_menu"
    step = next_return_step("drive_menu")
    assert step is not None and step.kind == "click_text" and step.target == "玻璃窗"
    plan = plan_return_action(drive_114355)
    assert plan.page == "drive_menu"
    assert plan.allow_window is True
    assert plan.allow_to_window is False
    assert plan.allow_back_template is False
    assert plan.stop_reason is None

    clean_lobby = ["SEASON8LIMBUSPASS", "玻璃窗", "驾驶席", "罪人", "自动贩卖机"]
    assert classify_page(clean_lobby).name == "lobby"


def test_back_init_menu_clicks_window_on_drive_menu_instead_of_returning_early(monkeypatch) -> None:
    from types import SimpleNamespace

    from tasks.base import back_init_menu as bim

    plans = iter([plan_return_action(["折射轨道", "REWARD EXCHANGE", "玻璃窗", "驾驶席"]), plan_return_action(["SEASON8LIMBUSPASS", "玻璃窗", "驾驶席", "罪人", "自动贩卖机"])])
    clicked: list[str] = []

    monkeypatch.setattr(bim, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(bim, "retry", lambda: True)
    monkeypatch.setattr(bim, "handle_mirror_save_prompt", lambda *_a, **_kw: None)
    monkeypatch.setattr(bim, "_observe_page_plan", lambda *_a, **_kw: next(plans))
    monkeypatch.setattr(bim, "auto", SimpleNamespace(
        model="clam",
        check_stop=lambda: None,
        find_element=lambda asset, **_kw: asset == "home/window_assets.png",
        click_element=lambda asset, **_kw: (clicked.append(asset) or True) if asset == "home/window_assets.png" else False,
        sleep=lambda _s: None,
        screenshot=None,
    ))

    assert bim.back_init_menu(allow_restart=False) is True
    assert clicked == ["home/window_assets.png"]


def test_mail_modal_is_classified_and_returns_via_close_button(monkeypatch) -> None:
    from types import SimpleNamespace

    from tasks.base import back_init_menu as bim

    mail_115054 = [
        "邮箱",
        "暂无邮件",
        "保管中的邮件",
        "0/100",
        "领取记录",
        "关闭",
        "全部领取",
        "玻璃窗",
        "驾驶席",
    ]
    match = classify_page(mail_115054)
    assert match.name == "mail_modal"
    step = next_return_step("mail_modal")
    assert step is not None and step.kind == "click_text" and step.target == "关闭"
    plan = plan_return_action(mail_115054)
    assert plan.page == "mail_modal"
    assert plan.allow_window is False
    assert plan.allow_to_window is False
    assert plan.stop_reason is None

    plans = iter([plan, plan_return_action(["SEASON8LIMBUSPASS", "玻璃窗", "驾驶席", "罪人", "自动贩卖机"])])
    closed: list[str] = []
    monkeypatch.setattr(bim, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(bim, "retry", lambda: True)
    monkeypatch.setattr(bim, "handle_mirror_save_prompt", lambda *_a, **_kw: None)
    monkeypatch.setattr(bim, "_observe_page_plan", lambda *_a, **_kw: next(plans))
    monkeypatch.setattr(bim, "_click_ocr_text_in_region", lambda txt, _reg: (closed.append(f"ocr:{txt}") or True))
    monkeypatch.setattr(bim, "auto", SimpleNamespace(
        model="clam",
        check_stop=lambda: None,
        find_element=lambda *_a, **_kw: False,
        click_element=lambda *_a, **_kw: False,
        sleep=lambda _s: None,
        screenshot=None,
    ))

    assert bim.back_init_menu(allow_restart=False) is True
    assert closed == ["ocr:关闭"]
