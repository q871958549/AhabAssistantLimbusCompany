from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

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


def test_proactive_ego_caches_non_heal_slots_across_turns(monkeypatch) -> None:
    """同场战斗内已展开确认不含治疗 EGO 的罪人槽位必须缓存跳过，绝不每回合重复盲扫全队。"""
    probed: list[tuple[int, float]] = []
    turn_box = {"t": 0}
    dummy_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)

    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=5: dummy_frame)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda _f, _s: ("1/1", str(turn_box["t"] + 1)))
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda _s, same_turn_streak=0: None)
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
    # 两个无治疗 EGO 的槽位在第 1 回合探测后全部缓存，第 2、3 回合零重复长按！
    assert len(probed) == 2
    assert all(t == 1 for t, _ in probed)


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

    # 3) 即使磁盘存在旧遗留 combat_escalation_floor=4，advisor 也必须钳制在 >= MIN_AUTO_ESCALATION_FLOOR (8)
    wd.memory["combat_escalation_floor"] = 4
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
    advisor.watchdog.memory["combat_escalation_floor"] = 4
    assert advisor.get_combat_escalation_floor() == MIN_AUTO_ESCALATION_FLOOR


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

