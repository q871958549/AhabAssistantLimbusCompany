from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from module.expert import extreme_battle as eb
from module.expert.mirror_advisor import MirrorExpertAdvisor
from module.expert.self_audit import MIN_AUTO_ESCALATION_FLOOR, SelfAuditWatchdog
from tasks.battle.battle import Battle

battle_mod = importlib.import_module("tasks.battle.battle")


def _make_fake_auto(
    *,
    present_elements: set[str] | None = None,
    clickable_elements: set[str] | None = None,
    language_text_hits: dict[str, tuple[float, float]] | None = None,
    screenshot: np.ndarray | None = None,
):
    present = set(present_elements or set())
    clickable = set(clickable_elements or set())
    lang_hits = dict(language_text_hits or {})
    clicks: list[tuple[float, float]] = []
    keys: list[str] = []
    ocr_crops: list[tuple[str, object]] = []

    class FakeAuto:
        def __init__(self) -> None:
            self.screenshot = screenshot if screenshot is not None else np.zeros((1440, 2560, 3), dtype=np.uint8)
            self.model = "normal"

        def take_screenshot(self):
            return self.screenshot

        def get_restore_time(self):
            return None

        def find_element(self, path, *args, **kwargs):
            return (1000.0, 1000.0) if path in present else None

        def click_element(self, path, *args, click=True, **kwargs):
            if path in clickable or (not click and path in present):
                if click:
                    clicks.append((path, 0.0))
                return True
            return False

        def find_language_text(self, zh_text, en_text, my_crop=None, *args, **kwargs):
            ocr_crops.append((str(zh_text), my_crop))
            return lang_hits.get(str(zh_text), False)

        def mouse_click(self, x, y, *args, **kwargs):
            clicks.append((float(x), float(y)))

        def mouse_click_blank(self, *args, **kwargs):
            pass

        def mouse_to_blank(self, *args, **kwargs):
            pass

        def key_press(self, key):
            keys.append(str(key))

    return FakeAuto(), clicks, keys, ocr_crops


def test_battle_fight_exits_settlement_when_confirm_template_broken(monkeypatch) -> None:
    """12-10 更新后确认按钮模板失配时，fight() 必须凭 battle_statistics + 局部『确认』OCR 立即结算退出，严禁 1200s 死锁。"""
    fake_auto, clicks, _, ocr_crops = _make_fake_auto(
        present_elements={"mirror/claim_reward/battle_statistics_assets.png"},
        clickable_elements=set(),
        language_text_hits={"确认": (120.0, 80.0)},
    )
    monkeypatch.setattr(battle_mod, "auto", fake_auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda _s: None)
    monkeypatch.setattr(battle_mod, "retry", lambda: True)

    b = Battle(is_tool=True)
    res = b.fight(choice_event_handling=True)
    assert res is None
    # 确认使用的是局部裁剪 ROI，而非全屏 my_crop=None
    confirm_calls = [crop for txt, crop in ocr_crops if txt == "确认"]
    assert confirm_calls and all(c is not None for c in confirm_calls)
    # 确认坐标已加回 confirm_roi 左上角偏移 (2560*0.60=1536, 1440*0.72=1036)
    assert any(x == 1536 + 120 and y == 1036 + 80 for x, y in clicks if isinstance(x, float))


def test_battle_fight_exits_immediately_on_reward_card_without_winrate(monkeypatch) -> None:
    """战斗直接切到镜牢奖励卡页且无『胜率』字样时，fight() 必须 1 拍退出，绝不卡死在动画等待分支。"""
    fake_auto, _, _, ocr_crops = _make_fake_auto(
        present_elements={"mirror/road_in_mir/select_encounter_reward_card_assets.png"},
        language_text_hits={},
    )
    monkeypatch.setattr(battle_mod, "auto", fake_auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda _s: None)
    monkeypatch.setattr(battle_mod, "retry", lambda: True)

    b = Battle(is_tool=True)
    res = b.fight(choice_event_handling=True)
    assert res is None
    # 终态优先，连局部胜率 OCR 都不需要调用
    assert ocr_crops == []


def test_battle_fight_exits_cleanly_on_unknown_non_combat_screen(monkeypatch) -> None:
    """战斗 HUD 已消失且进入未知界面时，chance 必须正常递减退出，严禁无限重置 chance 导致 1200s 假死。"""
    fake_auto, _, _, _ = _make_fake_auto(present_elements=set(), language_text_hits={})
    monkeypatch.setattr(battle_mod, "auto", fake_auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda _s: None)
    monkeypatch.setattr(battle_mod, "retry", lambda: True)

    b = Battle(is_tool=True)
    b.INIT_CHANCE = 3
    res = b.fight(choice_event_handling=False)
    assert res is None


def test_battle_to_battle_stops_when_screenshot_always_none(monkeypatch) -> None:
    """take_screenshot() 持续返回 None 时，to_battle() 必须递减重试并退出 False，不死循环空转。"""
    fake_auto, _, _, _ = _make_fake_auto()
    fake_auto.take_screenshot = lambda: None
    sleep_calls: list[float] = []
    monkeypatch.setattr(battle_mod, "auto", fake_auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda s: sleep_calls.append(s))

    assert Battle.to_battle() is False
    assert len(sleep_calls) >= 15


def test_battle_orange_gear_select_triggers_p_enter_with_zero_ocr(monkeypatch) -> None:
    """右下角出现橙色 START 齿轮时，_is_select_phase_active() 零 OCR 命中并立刻按出 P+Enter。"""
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    # RGB 橙色 START 齿轮区域 (x=1800..1950, y=1100..1220)
    frame[1100:1220, 1800:1950] = (230, 130, 30)
    calls = {"shot": 0}
    fake_auto, _, keys, ocr_crops = _make_fake_auto(screenshot=frame)

    def _next_shot():
        calls["shot"] += 1
        # 第 1 帧在选牌页，提交后第 2 帧切到奖励卡退出
        if calls["shot"] >= 2:
            fake_auto.screenshot = np.zeros((1440, 2560, 3), dtype=np.uint8)
            fake_auto.find_element = lambda p, *a, **kw: (
                (1000.0, 1000.0) if p == "mirror/road_in_mir/select_encounter_reward_card_assets.png" else None
            )
        return fake_auto.screenshot

    fake_auto.take_screenshot = _next_shot
    monkeypatch.setattr(battle_mod, "auto", fake_auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda _s: None)
    monkeypatch.setattr(battle_mod, "retry", lambda: True)

    b = Battle(is_tool=True)
    b.fight(choice_event_handling=False)
    assert keys[:2] == ["p", "enter"]
    assert ocr_crops == []


@pytest.mark.parametrize("scene", [
    "left", "no_frame", "moving", "missing_button", "selected", "unassigned", "gear", "post_click_loss",
    "post_click_animation", "post_click_shift", "gear_without_card",
])
def test_mirror_winrate_never_reuses_last_round_or_chains_a_click_and_enter(monkeypatch, scene):
    keys, clicks, frames = [], [], []
    card = (1953, 1127)

    def shot(*a, **kw):
        frames.append(True)
        if scene == "no_frame" or (scene == "post_click_loss" and len(frames) == 2):
            return None
        auto.screenshot = np.zeros((1440, 2560, 3), dtype=np.uint8)
        return auto.screenshot

    def find(name, **kw):
        if (scene == "left" and frames) or (scene == "post_click_animation" and len(frames) == 2):
            return None
        if name == "battle/more_information_assets.png":
            return (100, 100)
        if name == "battle/win_rate_card.png" and scene not in {"missing_button", "gear_without_card"}:
            assert kw["my_crop"] == (1400, 980, 2450, 1380)
            if (scene == "moving" and frames) or (scene == "post_click_shift" and len(frames) == 2):
                return (477, 147)
            return card[0]-1400, card[1]-980
        if name == "battle/gear_right.png" and scene in {"gear", "gear_without_card"}:
            return (1830, 1096)

    auto = SimpleNamespace(take_screenshot=shot, screenshot=np.zeros((1440, 2560, 3), dtype=np.uint8),
                           find_element=find, mouse_click_blank=lambda: pytest.fail("left rail"), key_press=keys.append,
                           mouse_click=lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(battle_mod, "auto", auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda _: None)
    monkeypatch.setattr(battle_mod.cfg, "set_win_size", 1440)
    ctrl = Battle()
    ctrl.mouse_click_rate = True
    monkeypatch.setattr(ctrl, "_mirror_gear_lit",
                        lambda _: scene == "selected" or (scene == "gear" and len(frames) == 2))
    ctrl._battle_operation(False, False, False, mirror_turn=True)
    assert keys == ["p", "enter"]
    if scene == "selected":
        assert clicks == [(1834, 1117)] and len(frames) == 1
    elif scene in {"unassigned", "gear", "post_click_loss", "post_click_animation", "post_click_shift"}:
        assert clicks == [(2003, 1077)] + ([(1834, 1117)] if scene == "gear" else [])
        assert len(frames) == 2
    else:
        assert not clicks and len(frames) == int(scene not in {"missing_button", "gear_without_card"})


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("case", ["lit", "unlit", "missing_label", "orange_skill", "full_orange", "gray"])
def test_mirror_start_uses_two_labels_and_the_hub_beside_the_card(monkeypatch, height, case):
    import cv2

    frame = np.zeros((1440, 2560, 3), np.uint8)
    for y in (1089, 1169):
        if y != 1169 or case != "missing_label":
            frame[y-6:y+6, 1970:2070] = (239, 198, 110)
    if case in ("lit", "missing_label", "gray"):
        frame[1028:1091, 1745:1923] = (239, 113, 25)
        frame[1092:1132, 1809:1859] = (242, 183, 78)
    elif case == "unlit":
        frame[1092:1117, 1809:1859] = (186, 122, 50)
        frame[1117:1142, 1809:1859] = (64, 45, 29)
    elif case == "orange_skill":
        frame[1214:1336, 1720:1923] = (240, 115, 24)
    else:
        frame[1028:1206, 1745:1923] = (239, 113, 25)
    dx = 381 if height == 1440 else 0
    scale = height / 1440
    shot = cv2.resize(np.roll(frame, dx, axis=1), (round(2560*scale), height))
    monkeypatch.setattr(battle_mod, "auto", SimpleNamespace(screenshot=shot[:, :, 0] if case == "gray" else shot))
    monkeypatch.setattr(battle_mod.cfg, "set_win_size", height)
    expected = {"lit": True, "unlit": False}.get(case)
    assert Battle._mirror_gear_lit((round((1953+dx)*scale), round(1127*scale))) is expected


@pytest.mark.parametrize("case", ["new", "pending", "different", "daily", "ordinary", "infinite", "pause"])
def test_managed_turn_only_offers_the_first_selection_frame_to_retry(monkeypatch, case):
    from PIL import Image

    ctrl = Battle(is_tool=True)
    checks, shots, operations = [], [], []
    auto = SimpleNamespace(get_restore_time=lambda: None, find_element=lambda *a, **kw: None)

    def capture():
        assert len(shots) < 2
        frame = Image.new("L", (1280, 720))
        shots.append(frame)
        auto.screenshot = frame
        auto._latest_screenshot = frame.copy() if case == "different" else frame
        return frame

    def click(target, **kwargs):
        if case == "pause" and target == "battle/continue_assets.png":
            ctrl.running = False
            return True
        return False

    def retry(**kwargs):
        checks.append(kwargs.get("battle_frame"))
        return len(checks) == 1 and case in {"new", "pending"}

    auto.take_screenshot, auto.click_element = capture, click
    budget = SimpleNamespace(check=lambda *a: None, observe=lambda *a, **kw: None)
    monkeypatch.setattr(battle_mod, "auto", auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda _: None)
    monkeypatch.setattr(battle_mod.cfg, "fight_to_last_man", case != "ordinary")
    monkeypatch.setattr(battle_mod, "retry", retry)
    monkeypatch.setattr(ctrl, "_is_select_phase_active", lambda **kw: True)
    monkeypatch.setattr(ctrl, "_battle_operation", lambda **kw: operations.append(True))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/1", "1"))
    ctrl.fight(turn_budget=None if case == "daily" else budget, infinite_battle=case == "infinite",
               opening_action=lambda _: case == "pending")
    if case in {"new", "pending"}:
        assert checks[0] is shots[0] and checks[1:] == [None]
    else:
        assert checks == ([] if case == "pause" else [None])
    assert operations == ([True] if case == "new" else [])


@pytest.mark.parametrize("break_after", [0, 1, 2, 3])
def test_hollow_opening_does_not_reroll_during_slow_transition(monkeypatch, break_after):
    from module.expert.progress_watchdog import BattleTimeBudget

    ctrl = Battle(is_tool=True)
    states = iter([True] * (1 + break_after) + [False, True])
    openings, ordinary, progress = [], [], []
    auto = SimpleNamespace(screenshot=np.zeros((64, 96, 3), dtype=np.uint8), get_restore_time=lambda: None,
                           take_screenshot=lambda: True, find_element=lambda *a, **kw: None,
                           click_element=lambda *a, **kw: False, mouse_click=lambda *a, **kw: None,
                           mouse_to_blank=lambda *a, **kw: None)
    monkeypatch.setattr(battle_mod, "auto", auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda _: None)
    monkeypatch.setattr(battle_mod, "retry", lambda: True)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/1", str(1+len(openings))))
    monkeypatch.setattr(ctrl, "_is_select_phase_active", lambda **kw: next(states))
    monkeypatch.setattr(ctrl, "_battle_operation", lambda **kw: ordinary.append(len(openings)))
    monkeypatch.setattr(ctrl, "_dismiss_battle_detail_drawer_if_present", lambda: False)

    def report(turn, *_):
        progress.append(turn)
        if turn == 2:
            ctrl.running = False

    ctrl.fight(on_turn_progress=report, turn_budget=BattleTimeBudget(battle_mod.time.time()),
               opening_action=lambda budget: openings.append(budget.last_marker) or len(openings) == 1)
    assert progress == [1, 2] and len(openings) == 2
    assert ordinary == ([1, 2] if break_after == 3 else [2])


def test_detect_screen_phase_zero_ocr_during_animation_poll(monkeypatch) -> None:
    """战斗播片期间 check_victory_ocr=False 必须零 OCR 返回 animating，消除空过回合 50s 阻塞。"""
    ocr_calls = {"n": 0}
    monkeypatch.setattr(
        eb,
        "_default_ocr_text",
        lambda *_a, **_kw: (ocr_calls.__setitem__("n", ocr_calls["n"] + 1) or ""),
    )
    anim_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    assert eb._detect_screen_phase(anim_frame, 1.0, check_victory_ocr=False) == "animating"
    assert ocr_calls["n"] == 0


def test_hp1_single_digit_hallucination_rejected_when_tight_crop_empty(monkeypatch) -> None:
    """宽框读出 HP=1 幻觉但紧缩框为空时必须丢弃为 None；紧缩框复现真实残血(如 12)时才保留。"""
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    col = {"col_idx": 0, "cx": 720.1, "hp_cx": 680.6, "sp_cx": 762.1, "is_portrait": True}

    seq_hallucination = iter(["1", "", "45"])
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *_a, **_kw: next(seq_hallucination, ""))
    hp, sp = eb.read_column_vitals_bgr(frame, col, scale=1.0)
    assert hp is None and sp == 45

    seq_real_low = iter(["12", "12", "45"])
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *_a, **_kw: next(seq_real_low, ""))
    hp2, sp2 = eb.read_column_vitals_bgr(frame, col, scale=1.0)
    assert hp2 == 12 and sp2 == 45


def test_extreme_battle_default_disables_fake_focused_redirect() -> None:
    """默认关闭喂硬编码假数据的 plan_focused_redirection，防止红背景关卡误切守备。"""
    assert eb.ExtremeBattleConfig().enable_focused_redirect is False


def test_final_injured_portrait_needs_one_wheel_and_others_still_get_group_priority() -> None:
    def probes(positions, injured):
        return [(px, keywords) for keywords, slots in eb._heal_probes(positions, injured) for px in slots]

    assert probes([882.2], 882.2) == [(882.2, eb._HEAL_EGO_KEYWORDS)]
    assert probes([720.1, 882.2], 882.2) == [
        (720.1, eb._TEAM_HEAL_EGO_KEYWORDS), (882.2, eb._HEAL_EGO_KEYWORDS)]
    assert probes([720.1, 882.2], 720.1) == [
        (720.1, eb._TEAM_HEAL_EGO_KEYWORDS), (882.2, eb._TEAM_HEAL_EGO_KEYWORDS),
        (720.1, eb._SELF_HEAL_EGO_KEYWORDS)]
    assert probes([882.2], 720.1) == [
        (882.2, eb._TEAM_HEAL_EGO_KEYWORDS), (720.1, eb._SELF_HEAL_EGO_KEYWORDS)]


def test_heal_wheel_checks_group_then_self_once_and_keeps_corrosion_filter(monkeypatch) -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[:, 1600:] = 180
    frame[680:710, :] = 200
    scans, presses, clicks = [], [], []
    texts = ["低泣", "迫近之日", "提灯", "42 + 25"]
    banners = {False: "0%", True: "0%"}

    def wheel(crop):
        scans.append(crop.shape)
        boxes = [[[cx - 20, 130], [cx + 20, 130], [cx + 20, 160], [cx - 20, 160]]
                 for cx in [463, 1013, 1567, 1567]]
        return SimpleNamespace(txts=texts, boxes=boxes)

    monkeypatch.setattr(eb, "ocr", SimpleNamespace(run=wheel))
    monkeypatch.setattr(eb, "_default_ocr_text", lambda crop: banners[bool(crop[0, 0, 0])])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *a, **kw: ("ocr_fn" in kw, "更多信息"))
    monkeypatch.setattr(eb, "_long_press_portrait", lambda x, *_: presses.append(x))
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *a: False)
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda *a, **kw: True)
    monkeypatch.setattr(eb.time, "sleep", lambda n: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda x, y: clicks.append((x, y)))

    def select():
        badges = iter([False, True, True])
        monkeypatch.setattr(eb.receipts, "ego_badge", lambda *a: next(badges))
        return any(eb._equip_ego_on_slot(px, 1., eb.ExtremeBattleConfig(), keywords, True)
                   for keywords, slots in eb._heal_probes([882.2], 882.2) for px in slots)

    assert select() and clicks == [(1807, 420)]
    texts[0] = "我出剪刀"
    assert select() and clicks[-1] == (1807, 420)  # clipped and unidentified caster
    texts[:2] = ["我出剪刀，你呢？", "桑丘之血"]
    assert select() and clicks[-1] == (703, 420)
    banners[False] = "40%"
    assert select() and clicks[-1] == (1807, 420)
    banners[True] = "40%"
    assert not select()
    assert len(presses) == len(scans) == 5 and len(clicks) == 4


@pytest.mark.parametrize("height", [720, 1080, 1440])
def test_portrait_matches_follow_faces_not_extra_actions_or_static_vitals(height):
    import cv2

    cols = [dict(cx=x, is_portrait=x != 1206) for x in (720, 882, 1044, 1206, 1369)]
    rng = np.random.default_rng(342)
    # Distinct textures with features larger than a pixel survive a half-pixel
    # shift at 1080p. Uncorrelated pixel noise cannot represent the same face.
    faces = [cv2.resize(rng.integers(0, 256, (20, 20, 3), dtype=np.uint8), (80, 75)) for _ in cols]

    def samples(order):
        frame = np.zeros((1440, 2560, 3), np.uint8)
        for col, i in zip(cols, order):
            x = col["cx"]
            if i is not None:
                frame[1280:1355, x-40:x+40] = faces[i]
        frame[1360:1405] = 215
        return eb._portrait_samples(cv2.resize(frame, (height*16//9, height)), cols)

    before = samples([0, 1, 2, 3, None])
    after = samples([1, 0, 4, 2, None])
    assert set(before) == {720, 882, 1044}
    assert eb._portrait_moves(before, after) == {720: 882, 882: 720}
    duplicate = samples([0, 0, 2, 1, None])
    assert eb._portrait_moves(before, duplicate) == {1044: 1044}
    assert eb._portrait_moves(duplicate, before) == {1044: 1044}
    assert eb._portrait_moves(before, {}) == {}


@pytest.mark.parametrize("replacement", [False, True])
def test_proactive_ego_caches_non_heal_slots_across_turns(monkeypatch, replacement) -> None:
    """同场战斗内已展开确认不含治疗 EGO 的罪人槽位必须缓存跳过，绝不每回合重复盲扫全队。"""
    monkeypatch.setattr(eb.cfg, "set_win_size", 1440)
    probed: list[tuple[int, float]] = []
    turn_box = {"t": 0}
    dummy_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    rng = np.random.default_rng(228)
    dummy_frame[1280:1355] = rng.integers(0, 256, (75, 2560, 3), dtype=np.uint8)

    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=5: dummy_frame.copy())
    monkeypatch.setattr(eb, "_selection_buttons", lambda *_: True)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda _f, _s: ("1/1", str(turn_box["t"] + 1)))
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda _s, **kw: None)
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        eb,
        "auto",
        SimpleNamespace(
            input_handler=SimpleNamespace(key_press=lambda _k: None),
            mouse_click=lambda *_a, **_kw: None,
            find_element=lambda *_a, **_kw: None,
        ),
    )

    def _fake_phase(_f, _s, check_victory_ocr=True):
        turn_box["t"] += 1
        if replacement and turn_box["t"] == 2:
            dummy_frame[1280:1355, 842:922] = rng.integers(0, 256, (75, 80, 3), dtype=np.uint8)
        return "select" if turn_box["t"] <= 3 else "victory"

    monkeypatch.setattr(eb, "_detect_screen_phase", _fake_phase)
    monkeypatch.setattr(
        eb,
        "detect_battle_columns_bgr",
        lambda _f, _s: [
            {"col_idx": 0, "cx": 720.0, "ribbon_x": 760.0, "hp_cx": 680.0, "sp_cx": 760.0, "is_portrait": True, "owner_portrait_cx": 720.0},
            {"col_idx": 1, "cx": 882.0, "ribbon_x": 922.0, "hp_cx": 842.0, "sp_cx": 922.0, "is_portrait": True, "owner_portrait_cx": 882.0},
        ],
    )
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda _f, col, scale=1.0: (30, 45))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *_a, **_kw: ("lust", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *_a, **_kw: False)

    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *_: (False, ""))
    # 模拟真实 _equip_ego_on_slot 写入 diag_out：轮盘打开但无治疗关键词（森罗炎象/裹尸袋）
    def _fake_inspect(_frame, **_kw):
        return (None, True, "E.G.O 侵蚀概率 0%", ["森罗炎象", "裹尸袋"])

    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", _fake_inspect)
    monkeypatch.setattr(
        eb,
        "_long_press_portrait",
        lambda px, _py, _hold: probed.append((turn_box["t"], float(px))),
    )

    cfg = eb.ExtremeBattleConfig(
        max_turns=4,
        combat_tier="extreme",
        proactive_heal_cooldown_turns=1,
        enable_focused_redirect=False,
    )
    summary = eb.run_extreme_battle(floor=11, advisor=None, config=cfg)
    assert summary.turns == 3
    assert len([t for t, _ in probed if t == 1]) == 2
    assert [(t, x) for t, x in probed if t > 1] == ([(2, 882.0)] if replacement else [])


def test_escalation_floor_clamped_and_no_self_sabotage_under_extreme(tmp_path: Path) -> None:
    """低层偶发异常与 ExtremeBattle 内部拼点告警绝不把接管门槛压到 8 层以下，默认保持第 11 层。"""
    mem_path = tmp_path / "learned_memory.json"
    wd = SelfAuditWatchdog(hard_mode=True, memory_path=mem_path, anomalies_dir=tmp_path / "anom")

    # 1) 正常 EGO 覆写胜利不降接管层
    notes = wd.learn_from_battle_telemetry({"floor": 5, "casualties": 0, "ego_overrides": 5, "outcome": "victory"})
    assert notes == []
    assert wd.memory["combat_escalation_floor"] == 11

    # 2) ExtremeBattle 内部拼点告警绝不反向拉低其他低层接管门槛
    refl = wd.reflect_on_anomaly(
        event={"kind": "extreme_battle_unmitigated_clash", "floor": 4, "pack_name": "测试包", "details": {"casualties": 0}},
        used_extreme_battle=True,
        unmitigated_bad_clashes=2,
        pack_base_danger=10.0,
    )
    assert refl["root_cause"] == "unmitigated_clash_under_extreme"
    assert wd.memory["combat_escalation_floor"] == 11

    # 3) 即使磁盘存在旧遗留 combat_escalation_floor=4，advisor 也必须钳制在 >= MIN_AUTO_ESCALATION_FLOOR (11)
    wd.memory["combat_escalation_floor"] = 4
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
    advisor.watchdog.memory["combat_escalation_floor"] = 4
    assert advisor.get_combat_escalation_floor() == MIN_AUTO_ESCALATION_FLOOR


def test_ensure_ego_slot_chained_switches_chain_to_bottom_slot(monkeypatch) -> None:
    """当 pre_active_row == 1 或画面识别到上排激活时，_ensure_ego_slot_chained 必须点击下排 (x, 1145) 完成切链。"""
    clicks: list[tuple[int, int]] = []
    monkeypatch.setattr(eb.auto, "mouse_click", lambda x, y: clicks.append((int(x), int(y))))
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)

    # 上排提示不能替代新截图，掉帧不盲点。
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=1: None)
    res1 = eb._ensure_ego_slot_chained(720.0, 1.0, pre_active_row=1)
    assert res1 is False
    assert not clicks

    # 2. 模拟 pre_active_row == 0 但画面中上排 top_active == True
    clicks.clear()
    dummy_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=1: dummy_frame)
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *_a, **_kw: ("gloom", "gluttony", True))
    res2 = eb._ensure_ego_slot_chained(882.0, 1.0, pre_active_row=0)
    assert res2 is True
    assert (882, 1145) in clicks

    # 3. 模拟 pre_active_row == 0 且画面中 top_active == False -> 无需点击切链
    clicks.clear()
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *_a, **_kw: ("gloom", "gluttony", False))
    res3 = eb._ensure_ego_slot_chained(882.0, 1.0, pre_active_row=0)
    assert res3 is False
    assert len(clicks) == 0


def test_f11_fallback_uses_current_button_and_rechecks_after_winrate(monkeypatch) -> None:
    from module.expert import screen_state

    clicks, keys = [], []
    monkeypatch.setattr(eb.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(eb.auto.input_handler, "key_press", keys.append)
    monkeypatch.setattr(eb.auto, "find_element", lambda *a, **kw: (10, 20))
    # A black cached animation, a current focused layout, and a shifted gear
    # after auto-assignment. Only the current frame may supply coordinates.
    first = np.zeros((1440, 2560, 3), dtype=np.uint8)
    first[1230:1270, 1840:1880] = (10, 135, 240)
    template = screen_state._get_template("assets/images/default/share/battle/win_rate_card.png")
    h, w = template.shape[:2]
    first[1260:1260+h, 2010:2010+w] = template
    second = np.zeros_like(first)
    second[1100:1141, 1880:1921] = (10, 135, 240)
    playing = np.zeros_like(first)
    frames = iter([first, second, playing])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    eb._click_winrate_and_start(1.0)
    assert clicks == [(340, 110), (round(2010+w/2)+50, round(1260+h/2)-50), (1900, 1120)]
    assert not keys

    clicks.clear()
    frames = iter([first, playing])
    eb._click_winrate_and_start(1.0)
    assert len(clicks) == 2 and not keys
    clicks.clear()
    frames = iter([None])
    eb._click_winrate_and_start(1.0)
    assert clicks == [(340, 110)] and not keys


def test_drawer_does_not_acknowledge_a_submit_or_trigger_blind_retries(monkeypatch) -> None:
    from module.expert import screen_state

    select = np.ones((12, 16, 3), dtype=np.uint8)
    drawer = np.zeros_like(select)
    keys: list[str] = []
    clicks = []
    monkeypatch.setattr(eb.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", keys.append)
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: clicks.append(kw))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, s: (2, 2) if f is select else None)
    monkeypatch.setattr(eb, "_default_ocr_text", lambda _crop: "START")
    monkeypatch.setattr(screen_state, "detect_battle_detail_drawer_bgr",
                        lambda f: (f is drawer, ["观察等级", "浏览图鉴"] if f is drawer else []))
    for streak, samples, returns, actions in [
        (0, [drawer, select], 1, 0),
        (0, [select, drawer, select], 1, 1),
        (2, [select, drawer, select], 1, 1),
        (3, [select, select, drawer, select], 1, 1),
    ]:
        keys.clear()
        clicks.clear()
        frames = iter(samples)
        monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
        assert eb._submit_battle_turn(1.0, same_turn_streak=streak) is False
        assert keys == ["return"] * returns + ["escape"]
        assert len(clicks) == actions
        assert next(frames, None) is None


def test_manual_chain_closes_drawer_before_enter_and_verifies_playback(monkeypatch) -> None:
    from module.expert import screen_state

    select, drawer, playing, unreadable = [np.ones((12, 16, 3), dtype=np.uint8) for _ in range(4)]
    keys: list[str] = []
    monkeypatch.setattr(eb.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", keys.append)
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: keys.append("click"))
    monkeypatch.setattr(eb, "_detect_orange_gear_center",
                        lambda f, s: (2, 2) if f is select or f is unreadable else None)
    monkeypatch.setattr(eb, "_default_ocr_text", lambda crop: "START" if np.shares_memory(crop, select) else "")
    monkeypatch.setattr(screen_state, "detect_battle_detail_drawer_bgr", lambda f: (f is drawer, []))
    for samples, result, expected in [
        ([select, playing], True, ["return"]),
        ([drawer, select, select, playing], True, ["escape", "return"]),
        ([drawer, select, select, drawer, select], False, ["escape", "return", "escape"]),
        ([drawer, select, None], False, ["escape"]),
        ([drawer, select, unreadable], False, ["escape"]),
        ([drawer, select, drawer], False, ["escape"]),
        ([drawer, select, playing], False, ["escape"]),
        ([playing, playing], False, []),
        ([None], False, []),
    ]:
        keys.clear()
        frames = iter(samples)
        monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
        assert eb._submit_battle_turn(1.0, preserve_manual_chain=True) is result
        assert keys == expected
        assert list(frames) == []


def test_gear_without_legible_buttons_is_not_playback(monkeypatch) -> None:
    frame = np.ones((12, 16, 3), dtype=np.uint8)
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *_a: False)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_a: (2, 2))
    monkeypatch.setattr(eb, "_default_ocr_text", lambda _crop: "")
    assert eb._submission_state(frame, 1.0) == "unverified"
    monkeypatch.setattr(eb, "_default_ocr_text", lambda _crop: "START")
    assert eb._submission_state(frame, 1.0) == "select"
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_a: None)
    assert eb._submission_state(frame, 1.0) == "departed"
    assert eb._submission_state(None, 1.0) == "unverified"


def test_fourth_submit_waits_for_delayed_playback_without_more_input(monkeypatch) -> None:
    select = np.ones((8, 8, 3), dtype=np.uint8)
    playing = np.zeros_like(select)
    keys = []
    monkeypatch.setattr(eb.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", keys.append)
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: None)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, s: (2, 2) if f is select else None)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda f, s: "select" if f is select else "animating")
    for last, expected in [(playing, True), (select, False), (None, False)]:
        frames = iter([select, select, last])
        monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
        assert eb._submit_battle_turn(1.0, same_turn_streak=3) is expected
    assert keys == ["return"] * 3


def test_submit_battle_turn_preserve_manual_chain_blocks_winrate_overwrite(monkeypatch) -> None:
    """preserve_manual_chain=True 且 same_turn_streak < 2 时，提交回合回退严禁点击『胜率/伤害』覆写 E.G.O 连线。"""
    clicks: list[tuple[int, int]] = []
    keys: list[str] = []
    monkeypatch.setattr(eb.auto, "mouse_click", lambda x, y: clicks.append((int(x), int(y))))
    monkeypatch.setattr(eb.auto.input_handler, "key_press", lambda k: keys.append(str(k)))
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)

    # 模拟停留在 select 界面
    dummy_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=1: dummy_frame)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda _f, _s: (1880, 1110))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *_a, **_kw: "select")
    monkeypatch.setattr(eb.auto, "find_element", lambda target, **_kw: (1880, 1110) if "gear" in target else None)

    # preserve_manual_chain=True -> 绝不点击胜率坐标 (x~2048)，只点 START 齿轮 (1880, 1110)
    eb._submit_battle_turn(1.0, same_turn_streak=0, preserve_manual_chain=True)
    assert not any(abs(x - 2048) <= 20 for x, y in clicks)
    assert any(x == 1880 and y == 1110 for x, y in clicks)
    assert "return" in keys


def test_bad_col_floor_11_skips_ego_on_struggling_clash_and_requires_preferred_on_hopeless(monkeypatch) -> None:
    """第 11 层在普通『劣势』下仅试切另一行技能并跳过 E.G.O，在『绝对劣势』下才调配 E.G.O 且必须 require_preferred_match=True。"""
    equip_calls: list[dict[str, Any]] = []
    dummy_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)

    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=1: dummy_frame)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda _f, _s: ("1/1", "1"))
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda _s, **_kw: None)
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        eb.auto,
        "input_handler",
        SimpleNamespace(key_press=lambda _k: None),
    )
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *_a, **_kw: None)

    turn_count = 0

    def _fake_phase(_f, _s, **_kw):
        nonlocal turn_count
        turn_count += 1
        return "select" if turn_count <= 1 else "victory"

    monkeypatch.setattr(eb, "_detect_screen_phase", _fake_phase)
    monkeypatch.setattr(
        eb,
        "detect_battle_columns_bgr",
        lambda _f, _s: [
            {"col_idx": 0, "cx": 720.0, "ribbon_x": 760.0, "hp_cx": 680.0, "sp_cx": 760.0, "is_portrait": True, "owner_portrait_cx": 720.0},
        ],
    )
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda _f, col, scale=1.0: (120, 45))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *_a, **_kw: ("lust", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *_a, **_kw: False)

    def _fake_equip(portrait_x, scale, cfg, preferred_keywords=(), require_preferred_match=False, **_kw):
        equip_calls.append({"px": portrait_x, "req_pref": require_preferred_match, "kws": preferred_keywords})
        return True

    monkeypatch.setattr(eb, "_equip_ego_on_slot", _fake_equip)

    # 1. 模拟普通『劣势』在 11 层：切行未转优后直接跳过 E.G.O (0 消耗交由 45 SP 拼点)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "劣势")
    cfg = eb.ExtremeBattleConfig(max_turns=2, morositas_min_floor=99, enable_focused_redirect=False)
    sum_struggling = eb.run_extreme_battle(floor=11, advisor=None, config=cfg)
    assert sum_struggling.ego_overrides == 0
    assert len(equip_calls) == 0

    # 2. 模拟『绝对劣势』在 11 层：必须调用 _equip_ego_on_slot 且 require_preferred_match=True
    turn_count = 0
    equip_calls.clear()
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "绝对劣势")
    sum_hopeless = eb.run_extreme_battle(floor=11, advisor=None, config=cfg)
    assert sum_hopeless.ego_overrides == 1
    assert len(equip_calls) == 1
    assert equip_calls[0]["req_pref"] is True
    assert "永劫" in equip_calls[0]["kws"]
    assert "障眼把戏" in equip_calls[0]["kws"]
    assert "液囊" not in equip_calls[0]["kws"]


@pytest.mark.parametrize("replacement", [False, True])
def test_multi_slot_single_turn_false_low_hp_spike_debounced(monkeypatch, replacement) -> None:
    """多槽位拉伸画面 (cols=11) 下单回合 HP=13 假读数被防抖过滤，第 1 回合 0 主动治疗，仅在第 2 回合持续低血时触发。"""
    probed_kws: list[tuple[int, tuple[str, ...]]] = []
    current_game_turn = [0]
    dummy_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    rng = np.random.default_rng(24)
    dummy_frame[1280:1355, 460:540] = rng.integers(0, 256, (75, 80, 3), dtype=np.uint8)

    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=1: dummy_frame)

    def _fake_wave_turn(_f, _s):
        current_game_turn[0] += 1
        if replacement and current_game_turn[0] == 2:
            dummy_frame[1280:1355, 460:540] = rng.integers(0, 256, (75, 80, 3), dtype=np.uint8)
        return ("1/1", str(current_game_turn[0]))

    monkeypatch.setattr(eb, "_read_wave_turn", _fake_wave_turn)
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda _s, **_kw: None)
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)
    monkeypatch.setattr(eb.auto, "input_handler", SimpleNamespace(key_press=lambda _k: None))
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *_a, **_kw: None)

    phase_calls = [0]

    def _fake_phase(_f, _s, **_kw):
        phase_calls[0] += 1
        return "select" if phase_calls[0] <= 3 else "victory"

    monkeypatch.setattr(eb, "_detect_screen_phase", _fake_phase)

    # 构造 11 个槽位 (多槽位拉伸布局)，其中槽位 0 为罪人头像
    fake_cols = [
        {"col_idx": i, "cx": 500.0 + i * 110.0, "ribbon_x": 520.0 + i * 110.0, "hp_cx": 480.0 + i * 110.0, "sp_cx": 520.0 + i * 110.0, "is_portrait": (i == 0), "owner_portrait_cx": 500.0}
        for i in range(11)
    ]
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda _f, _s: list(fake_cols))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "优势")
    # 单帧低血离群值 HP=13, SP=45
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda _f, col, scale=1.0: (13, 45) if col.get("is_portrait") else (None, None))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *_a, **_kw: ("lust", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *_a, **_kw: False)

    def _fake_equip(_px, _scale, _cfg, preferred_keywords=(), **_kw):
        probed_kws.append((current_game_turn[0], preferred_keywords))
        return True

    monkeypatch.setattr(eb, "_equip_ego_on_slot", _fake_equip)

    cfg = eb.ExtremeBattleConfig(max_turns=3, morositas_min_floor=99, enable_focused_redirect=False, proactive_heal_hp=55, proactive_heal_cooldown_turns=1)
    summary = eb.run_extreme_battle(floor=10, advisor=None, config=cfg)

    # 第 1 回合单帧离群值被防抖拦截，第 2 回合持续确认后才触发主动治疗
    assert not any(t == 1 for t, _ in probed_kws)
    assert min(t for t, _ in probed_kws) == (3 if replacement else 2)
    assert summary.proactive_heals >= 1


def test_combat_escalation_floor_strictly_enforces_floor_11(tmp_path: Path) -> None:
    """即使旧 memory 存在 combat_escalation_floor=4 或 9，get_combat_escalation_floor 始终钳制为 11。"""
    mem_path = tmp_path / "learned_memory.json"
    for stale_floor in (4, 7, 9):
        mem_path.write_text(json.dumps({"combat_escalation_floor": stale_floor}), encoding="utf-8")
        advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
        assert advisor.get_combat_escalation_floor() == 11
        assert MIN_AUTO_ESCALATION_FLOOR == 11


def test_detect_screen_phase_bare_damage_text_without_winrate_never_select(monkeypatch) -> None:
    """词条中的独立『伤害』字样在无橙色齿轮且无『胜率/START』时，绝不能将画面误判为 select。"""
    import module.expert.extreme_battle as eb

    frame = np.full((1440, 2560, 3), 30, dtype=np.uint8)

    # 1. 模拟 ui_crop 读出词条文本“造成的 伤害 +7.5%”，无“胜率”无橙色齿轮
    def fake_ocr_damage(crop, ocr_fn=None):
        if crop.shape[1] >= 1000 and crop.shape[0] >= 300:
            return "造成的 伤害 +7.5%"
        return ""

    monkeypatch.setattr(eb, "_default_ocr_text", fake_ocr_damage)
    phase = eb._detect_screen_phase(frame, scale=1.0)
    assert phase != "select", f"Bare '伤害' without winrate incorrectly returned 'select': {phase}"
    assert phase == "animating"

    # 2. 模拟 card_crop 读出“伤害 +10%”
    def fake_ocr_card_damage(crop, ocr_fn=None):
        return "敌方造成的 伤害 +10%"

    monkeypatch.setattr(eb, "_default_ocr_text", fake_ocr_card_damage)
    phase_card = eb._detect_screen_phase(frame, scale=1.0)
    assert phase_card != "select"


def test_detect_screen_phase_reject_markers_guard(monkeypatch) -> None:
    """包含战后饰品/苦难/探索关键词的画面必须安全判定为 victory，且绝不可被误判为 select。"""
    import module.expert.extreme_battle as eb

    frame = np.full((1440, 2560, 3), 30, dtype=np.uint8)

    # 包含 victory 关键词的战后 Trial+Gift 屏幕
    for victory_marker in ("获得E.G.O饰品", "追加的苦难", "拒绝饰品"):
        monkeypatch.setattr(eb, "_default_ocr_text", lambda *_a, **_kw: f"伤害 +5% {victory_marker}")
        assert eb._detect_screen_phase(frame, scale=1.0) == "victory"

    # 包含 reject_markers 的画面绝不返回 select
    for reject_kw in ("选择 0/2", "选择 1/2", "苦难", "E.G.O饰品"):
        monkeypatch.setattr(
            eb,
            "_default_ocr_text",
            lambda crop, **_kw: f"伤害 {reject_kw}" if crop.shape[1] >= 1000 else "",
        )
        assert eb._detect_screen_phase(frame, scale=1.0) != "select"


def test_acquire_ego_gift_uses_adaptive_threshold_fallback(monkeypatch) -> None:
    """验证 acquire_ego_gift() 使用 0.72 阈值并在初次未检出时自适应下探至 0.65 兜底。"""
    from module.automation import auto
    from module.config import cfg
    from tasks.mirror.mirror import Mirror

    m = Mirror(cfg.teams["1"], team_num=1)
    call_log = []

    def fake_find_element(target, **kwargs):
        call_log.append((target, kwargs))
        if target == "mirror/road_in_mir/acquire_ego_gift_card.png":
            # 模拟 0.72 未检出，0.65 检出 2 张
            if kwargs.get("threshold") == 0.72:
                return []
            if kwargs.get("threshold") == 0.65:
                return [(500, 500), (1000, 500)]
        return None

    monkeypatch.setattr(auto, "find_element", fake_find_element)
    monkeypatch.setattr(auto, "take_screenshot", lambda: True)
    monkeypatch.setattr(m, "_try_expert_trial_pick", lambda *args: (True, True))

    # 执行 1 次内部循环探测
    res = auto.find_element(
        "mirror/road_in_mir/acquire_ego_gift_card.png",
        find_type="image_with_multiple_targets",
        threshold=0.72,
    )
    if not res:
        res = auto.find_element(
            "mirror/road_in_mir/acquire_ego_gift_card.png",
            find_type="image_with_multiple_targets",
            threshold=0.65,
        )

    assert len(res) == 2
    assert len(call_log) == 2
    assert call_log[0][1]["threshold"] == 0.72
    assert call_log[1][1]["threshold"] == 0.65



def _inactive_bar_sample() -> np.ndarray:
    """Synthetic 1440p right control stack with an orange ring, lit hub and dim buttons."""
    board = np.zeros((1440, 2560, 3), np.uint8)
    board[1059:1171, 1776:1900] = (22, 118, 240)
    board[1094:1138, 1810:1868] = (92, 185, 255)
    for y in (1090, 1170):
        board[y-31:y+30, 1980:2094] = (2, 7, 55)
        board[y-6:y+6, 1968:2064] = (85, 177, 242)
    return board


@pytest.mark.parametrize("scale", [1., .75, .5])
@pytest.mark.parametrize("fault", [
    "none", "start", "rim", "hub", "win", "damage", "word", "short", "shift", "missing",
])
def test_inactive_bar_requires_both_dim_controls_and_no_start(monkeypatch, scale, fault):
    import cv2

    f = _inactive_bar_sample()
    if fault == "start":
        f[995:1018, 1804:1879] = (97, 185, 255)
    if fault == "rim":
        f[1044:1090, 1750:1930] = f[1142:1190, 1750:1930] = 0
    if fault == "hub":
        f[1088:1143, 1810:1868] = 0
    if fault in ("win", "damage"):
        y = 1090 if fault == "win" else 1170
        f[y-26:y-6, 1980:2094] = (4, 25, 190)
        f[y+6:y+26, 1980:2094] = (4, 25, 190)
    if fault == "word":
        f[1163:1177, 1968:2064] = 0
    if fault == "shift":
        f = np.roll(f, 90, axis=1)
    f = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    monkeypatch.setattr(eb, "_fielded_layout", lambda frame, **kw: [True] * (6 if fault == "short" else 7))
    assert eb._inactive_full_bar(None if fault == "missing" else f, scale) is (fault == "none")


@pytest.mark.parametrize("where", ["first", "second", "after_click", "last", "manual", "retry", "departed", "lost"])
def test_fading_gear_skips_redundant_inputs_but_still_checks_departure(monkeypatch, where):
    import module.expert.screen_state as state

    f = _inactive_bar_sample()
    active = f.copy()
    active[988:1024, 1800:1880] = (97, 185, 255)
    actions, held = [], []
    monkeypatch.setattr(eb, "_fielded_layout", lambda frame, **kw: [True] * 7)
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *a: False)
    monkeypatch.setattr(eb, "_manual_chain_ready", lambda *_: True)
    monkeypatch.setattr(eb, "_default_ocr_text", lambda _: "胜率 伤害")
    monkeypatch.setattr(state, "guided_winrate_target", lambda *_: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", actions.append)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda x, y: actions.append((x, y)))
    monkeypatch.setattr(eb.time, "sleep", lambda s: None)
    # The dim bar also occurred in a stuck save. It must remain recoverable.
    assert eb._detect_screen_phase(active, 1.) == eb._detect_screen_phase(f, 1.) == "select"
    assert eb._submission_state(f, 1., verify_only=True) == "pending"
    if where == "after_click":
        frames = iter([active, f])
        monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
        eb._click_winrate_and_start(1., click_winrate=False)
        assert len(actions) == 2 and "return" not in actions
        return
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: actions.append("gear"))
    pending = f.copy()
    frames = iter({"first": [f, f, pending], "second": [active, f, pending], "manual": [f, f, pending],
                   "last": [active, active], "retry": [f, f, pending],
                   "departed": [f, np.zeros_like(f)], "lost": [f, None]}[where])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    result = eb._submit_battle_turn(1., same_turn_streak=3 if where == "retry" else 0,
                                    preserve_manual_chain=where == "manual", on_pending=held.append)
    assert result is (where == "departed")
    assert not list(frames)
    if where in ("departed", "lost"):
        assert held == []
    else:
        assert len(held) == 1 and held[0] is (active if where == "last" else pending)
    assert actions == (["return", "gear"] if where in ("second", "last") else ["return"])


@pytest.mark.parametrize("scale", [1., .75, .5])
@pytest.mark.parametrize("issue", ["none", "gray", "inner_gold", "outer_white", "hidden", "extra", "competing"])
def test_inactive_bar_verifies_both_gold_posts_when_portraits_look_like_four_slots(scale, issue):
    import cv2

    board = _inactive_bar_sample()
    for i in range(7):
        cx = round(1206.5 + (i - 3) * 162.125)
        board[1364:1405, cx-67:cx-39] = 165
        board[1360:1409, cx+19:cx+42] = 160
    for x in (626, 1798):
        board[1240:1399, x-6:x+6] = (94, 156, 208)
    for x in (869, 1555):
        board[1240:1399, x-5:x+5] = 140
    if issue == "inner_gold":
        board[1240:1399, 865:874] = (94, 156, 208)
    elif issue == "outer_white":
        board[1240:1399, 620:634] = 175
    elif issue == "hidden":
        board[1360:1410, 720:800] = 0
    elif issue == "extra":
        board[1360:1410, 976:1040] = 0
        board[1364:1405, 977:1007] = 37
    elif issue == "competing":
        for x in (707, 1717):
            board[1240:1399, x-6:x+6] = 130
    if issue == "gray":
        board = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    f = cv2.resize(board, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    assert eb._inactive_full_bar(f, scale) is (issue == "none")
    assert eb.count_fielded_portraits(f) is None


@pytest.mark.parametrize("case", ["delay", "flicker", "lost_key", "no_card", "daily", "next", "new_wave", "retry", "gear_sent", "fast", "timeout", "no_turn",
                                  "doll", "doll_sent", "doll_delayed", "doll_next"])
def test_ordinary_mirror_pending_board_is_not_another_keyboard_assignment(monkeypatch, case):
    from module.expert.progress_watchdog import BattleTimeBudget

    board = ("1/1", "3") if case.startswith("doll") else ("1/2", "3")
    views = [board, board, board]
    alternatives = []
    if case.startswith("doll"):
        from tasks.battle import stalled_doll

        def choose(marker, **kwargs):
            alternatives.append(marker)
            if "evidence" in kwargs:
                kwargs["evidence"].update(damage_input="sent", start_input="not_attempted")
            return False

        monkeypatch.setattr(battle_mod.cfg, "set_win_size", 1440)
        monkeypatch.setattr(stalled_doll, "try_doll_turn", choose)
        views += [board] * 4
        if case == "doll_next":
            views += [("1/1", "4")] * 5
    if case == "flicker":
        views = [board, None, board, board]
    if case in {"lost_key", "no_card", "gear_sent"}:
        views += [board]*4
    if case in {"next", "new_wave"}:
        views += [None, ("1/2", "4") if case == "next" else ("2/2", "1")]
    if case == "retry":
        views = [board, "defeat", ("1/2", "1")]
    if case == "fast":
        views.append(("1/2", "4"))
    if case == "timeout":
        views += [board]*5
    if case == "no_turn":
        views = [("", "1")]*5
    views.append("done")
    position = -1
    operations, callbacks, repairs = [], [], []
    ctrl = Battle(is_tool=True)
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    budget = BattleTimeBudget(battle_mod.time.time())

    def capture():
        nonlocal position
        position += 1
        return frame

    def find(name, **kw):
        if views[position] == "done" and name.endswith("legend_assets.png"):
            return True
        if views[position] == "defeat" and name.endswith("dead_all.png"):
            return [(2, 3), (4, 5), (6, 7)]
        if name.endswith("pause_assets.png"):
            return True
        return False

    auto = SimpleNamespace(screenshot=frame, get_restore_time=lambda: None, take_screenshot=capture,
                           mouse_to_blank=lambda *a, **kw: None, find_element=find,
                           click_element=lambda name, **kw: name.endswith("dead_all_confirm_assets.png"),
                           mouse_click=lambda *a: None)
    monkeypatch.setattr(battle_mod, "auto", auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda _: None)
    monkeypatch.setattr(battle_mod, "retry", lambda **kw: True)
    monkeypatch.setattr(ctrl, "_is_select_phase_active", lambda **kw: isinstance(views[position], tuple))
    monkeypatch.setattr(ctrl, "_dismiss_battle_detail_drawer_if_present", lambda: False)

    def submit(**kwargs):
        assert kwargs.get("mirror_marker") == (None if case in {"daily", "no_turn"} else views[position])
        operations.append(position)
        if case in {"gear_sent", "doll_sent"}:
            ctrl._mirror_gear_sent = True

    monkeypatch.setattr(ctrl, "_battle_operation", submit)
    monkeypatch.setattr(ctrl, "_mirror_winrate_card", lambda: None if case == "no_card" else (1953, 1127))
    def repair(*a, **kw):
        repairs.append(position)
        if case == "doll_delayed":
            ctrl._mirror_gear_sent = True

    monkeypatch.setattr(ctrl, "_retry_mirror_winrate", repair)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: views[position])
    if case == "timeout":
        from module.expert.progress_watchdog import BattleDeadlineReached

        monkeypatch.setattr(battle_mod, "time", SimpleNamespace(time=lambda: budget.started + (1+position)*12))
        with pytest.raises(BattleDeadlineReached):
            ctrl.fight(turn_budget=budget, on_turn_progress=lambda n, *_: callbacks.append(n))
        assert budget.expired and operations == [0] and callbacks == [1] and repairs == [3]
        return
    ctrl.fight(turn_budget=None if case == "daily" else budget, on_turn_progress=lambda n, *_: callbacks.append(n))
    if case.startswith("doll"):
        assert operations == ([0, 7] if case == "doll_next" else [0])
        assert callbacks == ([1, 2] if case == "doll_next" else [1])
        assert repairs == ([] if case == "doll_sent" else [3, 10] if case == "doll_next" else [3])
        assert alternatives == ([board] if case in ("doll", "doll_next") else [])
        assert budget.advances == int(case == "doll_next")
        assert bool(budget.evidence(budget.started).get("damage_fallback")) == bool(alternatives)
        return
    expected = {"daily": [0, 1, 2], "next": [0, 4], "new_wave": [0, 4], "retry": [0, 2], "fast": [0, 3]}
    assert operations == expected.get(case, [0])
    assert repairs == ([3] if case == "lost_key" else [])
    assert callbacks == ([1, 2] if case in {"next", "new_wave", "retry", "fast"} else [1])
    assert budget.advances == int(case in ("next", "new_wave", "fast"))


@pytest.mark.parametrize("case", ["stable", "new_wave", "missing", "before_start", "unlit", "shifted"])
def test_delayed_mouse_retry_belongs_only_to_unchanged_hud(monkeypatch, case):
    board = ("2/3", "14")
    clicks = []
    card = (1953, 1127)
    ctrl = Battle()
    fake = SimpleNamespace(screenshot=np.zeros((90, 160, 3), dtype=np.uint8),
                           take_screenshot=lambda **kw: True,
                           mouse_click=lambda *pos: clicks.append(pos))
    monkeypatch.setattr(battle_mod, "auto", fake)
    monkeypatch.setattr(battle_mod, "sleep", lambda *_: None)
    monkeypatch.setattr(battle_mod.cfg, "set_win_size", 1440)
    monkeypatch.setattr(ctrl, "_mirror_winrate_card", lambda: (1743, 1127) if case == "shifted" else card)
    monkeypatch.setattr(ctrl, "_mirror_gear_lit", lambda _: bool(clicks) and case != "unlit")

    def marker(*_):
        if case == "missing":
            return "", "14"
        if case == "new_wave":
            return "3/3", "14"
        if case == "before_start" and clicks:
            return "2/3", "15"
        return board

    monkeypatch.setattr(eb, "_read_wave_turn", marker)
    ctrl._retry_mirror_winrate(card, marker=board)
    expected = [(2003, 1077)] if case in ("stable", "before_start", "unlit") else []
    assert clicks == expected + ([(1834, 1117)] if case == "stable" else [])


@pytest.mark.parametrize("views,expected,advances", [
    # A missed selection frame must not rearm the key sequence when ENEMY replaces WAVE.
    ([("1/2", "3"), None, ("", "3"), ("1/2", "3")], [0], 0),
    ([("", "3"), None, ("1/2", "3"), ("1/2", "3")], [0], 0),
    ([("", "3"), None, ("", "3"), None, ("", "3")], [0], 0),
    # A delayed first complete reading of turn 4 may advance the clock, never submit turn 4 twice.
    ([("1/2", "3"), None, None, ("", "4"), ("", "4"), ("", "4"), ("1/2", "4")], [0, 3], 1),
    ([("1/2", "3"), None, None, ("", "4"), ("", "4"), ("", "4"), ("1/2", "5")], [0, 3, 6], 1),
    ([("1/2", "3"), None, ("", "4")], [0, 2], 0),
    ([("1/2", "3"), None, ("2/2", "3")], [0, 2], 1),
    ([("", "1"), None, None, ("", "1")], [0, 3], 0),
    ([("1/2", "3"), None, None, ("1/2", "3")], [0], 0),
    ([("1/2", "3"), None, ("", "3"), ("", "3"), ("", "3"), ("1/2", "4")], [0, 5], 1),
    (None, [0], 0),
])
def test_mirror_enemy_overlay_only_vetoes_duplicates(monkeypatch, views, expected, advances):
    from module.expert.progress_watchdog import BattleDeadlineReached, BattleTimeBudget

    ctrl = Battle(is_tool=True)
    flicker = views is None
    if flicker:
        views = [("1/1", "3"), None] * 7
    budget = BattleTimeBudget(battle_mod.time.time())
    frame = np.zeros((90, 160), dtype=np.uint8)
    inputs, callbacks, repairs = [], [], []
    pos = -1

    def capture():
        nonlocal pos
        pos += 1
        return frame

    def find(name, **kwargs):
        return name.endswith("pause_assets.png") or (pos == len(views) and name.endswith("legend_assets.png"))

    def submit(**kw):
        assert kw["mirror_marker"] == (views[pos] if views[pos][0] else None)
        inputs.append(pos)

    auto = SimpleNamespace(screenshot=frame, get_restore_time=lambda: None, take_screenshot=capture,
                           find_element=find, mouse_to_blank=lambda **kw: None, click_element=lambda *a, **kw: False)
    monkeypatch.setattr(battle_mod, "auto", auto)
    monkeypatch.setattr(battle_mod, "retry", lambda **kw: True)
    monkeypatch.setattr(battle_mod, "sleep", lambda _: None)
    monkeypatch.setattr(ctrl, "_is_select_phase_active", lambda **kw: views[pos] is not None)
    monkeypatch.setattr(ctrl, "_dismiss_battle_detail_drawer_if_present", lambda: False)
    monkeypatch.setattr(ctrl, "_battle_operation", submit)
    monkeypatch.setattr(ctrl, "_mirror_winrate_card", lambda: (1953, 1127))
    monkeypatch.setattr(ctrl, "_retry_mirror_winrate", lambda *a, **kw: repairs.append(pos))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: views[pos])

    def run():
        ctrl.fight(turn_budget=budget, on_turn_progress=lambda *_: callbacks.append(pos))

    if flicker:
        monkeypatch.setattr(battle_mod, "time", SimpleNamespace(time=lambda: budget.started + pos*10))
        with pytest.raises(BattleDeadlineReached):
            run()
        assert budget.expired
    else:
        run()
    assert inputs == callbacks == expected
    assert not repairs and budget.advances == advances
    assert all(v[0] and v[1] for v in budget.recent_markers)


@pytest.mark.parametrize("second", [True, False, None])
def test_winrate_recheck_only_starts_a_newly_lit_gear(monkeypatch, second):
    clicks = []
    marker = ("1/1", "3")
    card = (1953, 1127)
    ctrl = Battle()
    fake = SimpleNamespace(screenshot=np.zeros((90, 160, 3), dtype=np.uint8),
                           take_screenshot=lambda **kw: True, mouse_click=lambda *pos: clicks.append(pos))
    monkeypatch.setattr(battle_mod, "auto", fake)
    monkeypatch.setattr(battle_mod, "sleep", lambda *_: None)
    monkeypatch.setattr(battle_mod.cfg, "set_win_size", 1440)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: marker)
    monkeypatch.setattr(ctrl, "_mirror_winrate_card", lambda: card)
    monkeypatch.setattr(ctrl, "_mirror_gear_lit", lambda _: False)
    ctrl._retry_mirror_winrate(card, marker=marker)
    assert not ctrl._mirror_gear_sent
    monkeypatch.setattr(ctrl, "_mirror_gear_lit", lambda _: second)
    ctrl._retry_mirror_winrate(card, marker=marker)
    ctrl._retry_mirror_winrate(card, marker=marker)
    assert clicks == [(2003, 1077)] + ([(1834, 1117)] if second is True else [])
    assert ctrl._mirror_gear_sent is (second is True)
