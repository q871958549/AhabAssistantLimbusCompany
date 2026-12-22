from __future__ import annotations

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from module.expert import ExpertEngine
from module.expert.actuator import FocusedBattleActuator
from module.expert.mirror_advisor import MirrorExpertAdvisor
from module.expert.perception import BattleFramePerceptor, BattleSlotGeometry
from module.expert.recorder import GameplayRecorder
from tasks.mirror import mirror as mirror_module
from tasks.mirror import select_theme_pack


def test_rust_analyze_rgb_rois_and_parse_trial_effects():
    engine = ExpertEngine()
    # 构造 4x1 像素条：[红币像素, 绿血条像素, 琥珀选中像素, 青色替补像素]
    rgb = bytes(
        [
            230,
            25,
            25,
            30,
            210,
            40,
            235,
            165,
            30,
            30,
            210,
            210,
        ]
    )
    metrics = engine.analyze_rgb_rois(
        rgb,
        4,
        1,
        [
            {"x": 0, "y": 0, "w": 1, "h": 1},
            {"x": 1, "y": 0, "w": 1, "h": 1},
            {"x": 2, "y": 0, "w": 1, "h": 1},
            {"x": 3, "y": 0, "w": 1, "h": 1},
        ],
    )
    assert len(metrics) == 4
    assert metrics[0]["red_coin_ratio"] > 0.99
    assert metrics[1]["green_hp_ratio"] > 0.99
    assert metrics[2]["amber_ratio"] > 0.99
    assert metrics[3]["teal_ratio"] > 0.99

    effects = engine.parse_trial_effects("硬币威力 +1，攻击等级 +4，不可破坏硬币")
    kinds = {eff["kind"] for eff in effects}
    assert {"coin_power", "offense_level", "unbreakable_coins"} <= kinds


def test_wrapped_damage_is_preserved_in_next_trial_request(monkeypatch, tmp_path):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    recorder = GameplayRecorder(root_dir=tmp_path, session_name="damage_trial", enabled=False)
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, recorder=recorder)
    growth = "追加的苦难\n生长VIII\n攻击等级+3，体力上限\n+45%，造成的伤害\n+7.5%"
    sharp = "追加的苦难\n锐利VIII\n攻击等级+6，体力上限\n+30%，造成的伤害\n+7.5%"
    advisor.record_picked_trial("盛情款待", growth, floor=8, has_trial=True)
    assert advisor.trial_ledger["damage_dealt_pct"] == 7.5
    order = advisor.choose_trial_gift_order(
        floor=9, cards=[{"gift_name": "甲", "trial_text": sharp},
                        {"gift_name": "乙", "trial_text": sharp.replace("+7.5%", "+2.5%")}],
        pick_count=1,
    )
    assert order[0] == 1
    advisor.record_picked_trial("重叠的创可贴", sharp, floor=8, has_trial=True)
    assert advisor.trial_ledger["damage_dealt_pct"] == 15
    assert advisor.trial_ledger["offense_level"] == 9
    assert advisor.trial_ledger["max_hp_pct"] == 75


def test_split_hp_from_two_picks_is_scored_without_rounding(monkeypatch, tmp_path):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    recorder = GameplayRecorder(root_dir=tmp_path, session_name="hp_trial", enabled=False)
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, recorder=recorder)
    growth = "追加的苦难\n拼点威力+1，攻击等级\n+3，防御等级+3，体力\n上限+72.5%，造成的伤害"
    armor = "追加的苦难\n拼点威力+1，攻击等级\n+6，防御等级+7，体力上\n限+35%，造成的伤害"
    advisor.record_picked_trial("强压的重担", growth, floor=10, has_trial=True)
    advisor.record_picked_trial("翻新的商品", armor, floor=10, has_trial=True)
    assert advisor.trial_ledger["max_hp_pct"] == 107.5
    assert advisor.trial_ledger["clash_power"] == 2
    assert advisor.trial_ledger["offense_level"] == 9
    assert advisor.trial_ledger["defense_level"] == 10
    order = advisor.choose_trial_gift_order(
        floor=11, cards=[{"gift_name": "甲", "trial_text": growth},
                         {"gift_name": "乙", "trial_text": growth.replace("72.5%", "72%")}],
        pick_count=1,
    )
    assert order == [1]


def test_mirror_expert_advisor_accumulates_trial_ledger_across_floors(monkeypatch, tmp_path):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", True, raising=False)

    recorder = GameplayRecorder(root_dir=tmp_path, session_name="trial_test", enabled=True, max_frames=20)
    advisor = MirrorExpertAdvisor(archetype="poise", hard_mode=True, recorder=recorder)
    assert advisor.is_enabled is True

    # 记录前期选过的苦难（硬币威力+2）
    advisor.record_picked_trial("四叶草", "硬币威力 +2，攻击等级 +3")
    assert advisor.trial_ledger["coin_power"] == 2
    assert advisor.trial_ledger["offense_level"] == 3
    assert "四叶草" in advisor.owned_gifts

    # 第 13 层遇到“再+1硬币威力”陷阱 vs “体力上限+25%”：应主动避雷选安全项
    ordered = advisor.choose_trial_gift_order(
        floor=13,
        cards=[
            {"gift_name": "普通剑柄", "gift_tier": 1, "trial_text": "硬币威力 +1，最终威力 +2"},
            {"gift_name": "普通纪念品", "gift_tier": 1, "trial_text": "体力上限 +25%"},
        ],
        pick_count=1,
        screenshot=Image.new("RGB", (32, 18), (20, 20, 20)),
    )
    assert ordered is not None
    assert ordered[0] == 1
    assert len(list((tmp_path / "trial_test").glob("*.json"))) == 1


def test_select_theme_pack_uses_expert_advisor_for_floor_13_safety_and_refresh(monkeypatch):
    monkeypatch.setattr(select_theme_pack.cfg, "set_win_size", 1080)
    monkeypatch.setattr(select_theme_pack.cfg, "select_event_pack", False)
    monkeypatch.setattr(select_theme_pack.cfg, "skip_event_pack", False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", False, raising=False)
    monkeypatch.setattr(select_theme_pack.auto, "screenshot", Image.new("RGB", (1920, 1080), (0, 0, 0)), raising=False)
    monkeypatch.setattr(select_theme_pack.auto, "sleep", lambda _s: None)
    monkeypatch.setattr(select_theme_pack.auto, "check_stop", lambda: None)
    monkeypatch.setattr(select_theme_pack.auto, "mouse_to_blank", lambda **_kw: None)
    monkeypatch.setattr(select_theme_pack.theme_list, "preferred_thresholds", 0)
    monkeypatch.setattr(
        select_theme_pack.theme_list,
        "get_effective_theme_pack_list",
        lambda *_a, **_kw: {"深渊": 0, "妖精": 0, "未知": -5},
    )

    packs_coords = [(400, 500), (960, 500)]
    monkeypatch.setattr(
        select_theme_pack.auto,
        "find_element",
        lambda target, **_kw: list(packs_coords) if target == "mirror/theme_pack/theme_pack_features.png" else None,
    )
    monkeypatch.setattr(select_theme_pack.auto, "take_screenshot", lambda: select_theme_pack.auto.screenshot)

    names = iter(["深渊/人皮预言者 abyss", "妖精/震动 seismic"])
    monkeypatch.setattr(
        select_theme_pack.auto,
        "find_language_text",
        lambda *_a, **_kw: select_theme_pack.TextMatchResult(0, next(names), [0.0, 0.0, 10.0, 10.0]),
    )

    dragged = []
    monkeypatch.setattr(select_theme_pack.auto, "mouse_drag_down", lambda x, y: dragged.append((x, y)))

    advisor = MirrorExpertAdvisor(archetype="poise", hard_mode=True)
    select_theme_pack.select_theme_pack(hard_mode=True, floor=13, team_num=1, expert_advisor=advisor)
    assert dragged == [(960, 500)]

    # 第 2 场景：全为高危卡包且偏好阈值为 5 时，应触发刷新并随后选中安全包
    monkeypatch.setattr(select_theme_pack.theme_list, "preferred_thresholds", 5)
    round2 = iter([
        "深渊/人皮预言者 abyss",
        "深夜清扫/深渊 abyss",
        "妖精/震动 seismic",
        "深渊/人皮预言者 abyss",
    ])
    monkeypatch.setattr(
        select_theme_pack.auto,
        "find_language_text",
        lambda *_a, **_kw: select_theme_pack.TextMatchResult(0, next(round2), [0.0, 0.0, 10.0, 10.0]),
    )
    refreshed = []
    monkeypatch.setattr(
        select_theme_pack.auto,
        "click_element",
        lambda target, **_kw: (refreshed.append(target) or True) if "refresh" in target else False,
    )
    dragged.clear()
    select_theme_pack.select_theme_pack(hard_mode=True, floor=13, team_num=1, expert_advisor=advisor)
    assert refreshed == ["mirror/theme_pack/refresh_assets.png"]
    assert dragged == [(400, 500)]


def test_mirror_acquire_ego_gift_uses_expert_advisor_to_avoid_coin_power_trial(monkeypatch):
    monkeypatch.setattr(mirror_module.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror_module.cfg, "not_skip_whitegossypium", True)
    monkeypatch.setattr(mirror_module.cfg, "mouse_action_interval", 0.0)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", False, raising=False)

    m = mirror_module.Mirror.__new__(mirror_module.Mirror)
    m.floor = 13
    m.system = "poise"
    m.hard_mode = True
    m.expert_advisor = MirrorExpertAdvisor(archetype="poise", hard_mode=True)
    m.expert_advisor.trial_ledger["coin_power"] = 2

    shot = Image.new("RGB", (2560, 1440), (0, 0, 0))
    monkeypatch.setattr(mirror_module.auto, "screenshot", shot, raising=False)
    monkeypatch.setattr(mirror_module.auto, "take_screenshot", lambda: shot)
    monkeypatch.setattr(mirror_module.auto, "mouse_to_blank", lambda **_kw: None)
    monkeypatch.setattr(mirror_module.auto, "sleep", lambda _s: None)
    monkeypatch.setattr(mirror_module, "retry", lambda: True)

    card_coords = [(500, 700), (1100, 700)]
    monkeypatch.setattr(
        mirror_module.auto,
        "find_element",
        lambda target, **_kw: list(card_coords) if target == "mirror/road_in_mir/acquire_ego_gift_card.png" else None,
    )
    monkeypatch.setattr(
        mirror_module.auto,
        "find_text_element",
        lambda *_a, my_crop=None, **_kw: (
            ["普通剑柄", "硬币威力 +1，最终威力 +2"]
            if my_crop and my_crop[0] < 700
            else ["普通纪念品", "体力上限 +20%"]
        ),
    )

    clicks = []
    monkeypatch.setattr(mirror_module.auto, "mouse_click", lambda x, y: clicks.append((x, y)))
    def click_gift(target, **_kw):
        clicks.append(target)
        if target == "mirror/road_in_mir/acquire_ego_gift_select_assets.png":
            return (1100, 700) in clicks
        if target == "mirror/road_in_mir/ego_gift_get_confirm_assets.png":
            return "mirror/road_in_mir/acquire_ego_gift_select_assets.png" in clicks
        return False

    monkeypatch.setattr(mirror_module.auto, "click_element", click_gift)
    monkeypatch.setattr(mirror_module.ImageUtils, "load_image", lambda *_a, **_kw: None)

    m.acquire_ego_gift(type=1)
    assert (1100, 700) in clicks
    assert (500, 700) not in clicks
    assert m._last_gift_pick_exited is True
    assert m.expert_advisor.trial_ledger["max_hp_pct"] == 20


def test_perception_to_solver_to_actuator_closed_loop():
    engine = ExpertEngine()
    geom = BattleSlotGeometry(win_height=1440)
    perceptor = BattleFramePerceptor(engine=engine, geometry=geom)

    # 构造带绿血条与敌人不可破坏红币像素的 2560x1440 测试截图
    img = Image.new("RGB", (2560, 1440), (20, 20, 24))
    # Slot 0: 85% 绿血；Slot 1: 22% 绿血（脆皮残血）
    for slot_idx, frac in ((0, 0.85), (1, 0.22)):
        roi = geom.ally_hp_roi(slot_idx)
        fill_w = max(1, int(roi["w"] * frac))
        for x in range(roi["x"], roi["x"] + fill_w):
            for y in range(roi["y"], roi["y"] + roi["h"]):
                img.putpixel((x, y), (30, 210, 45))

    # Enemy slot 1: 涂上明显红框触发不可破坏硬币识别
    enemy_roi = geom.enemy_coin_roi(1)
    for x in range(enemy_roi["x"], enemy_roi["x"] + enemy_roi["w"] // 2):
        for y in range(enemy_roi["y"], enemy_roi["y"] + enemy_roi["h"]):
            img.putpixel((x, y), (225, 25, 25))

    state = perceptor.perceive_frame(
        image=img,
        ally_specs=[
            {
                "slot_id": 0,
                "sinner_name": "良秀",
                "speed": 7,
                "sanity": 35,
                "skills": [
                    {
                        "slot_row": 0,
                        "kind": "skill1",
                        "sin": "wrath",
                        "damage_type": "slash",
                        "clash_estimate": "hopeless",
                        "expected_damage": 18.0,
                    }
                ],
                "egos": [
                    {
                        "name": "森罗炎象",
                        "sin": "wrath",
                        "cost": {"wrath": 3, "pride": 2},
                        "sanity_cost": 20,
                        "clash_estimate": "dominating",
                        "expected_damage": 70.0,
                    }
                ],
            },
            {
                "slot_id": 1,
                "sinner_name": "默尔索",
                "speed": 6,
                "sanity": 20,
                "skills": [
                    {
                        "slot_row": 0,
                        "kind": "skill1",
                        "sin": "sloth",
                        "damage_type": "blunt",
                        "clash_estimate": "struggling",
                        "expected_damage": 14.0,
                    }
                ],
                "defense": {
                    "slot_row": 1,
                    "kind": "evade",
                    "sin": "sloth",
                    "damage_type": "blunt",
                    "expected_damage": 0.0,
                },
                "egos": [],
            },
        ],
        enemy_specs=[
            {
                "slot_id": 0,
                "enemy_name": "Boss",
                "part_name": "躯干",
                "speed": 5,
                "incoming_damage": 60.0,
                "target_ally_slot": 0,
            },
            {
                "slot_id": 1,
                "enemy_name": "Boss",
                "part_name": "重臂",
                "speed": 4,
                "incoming_damage": 55.0,
                "target_ally_slot": 1,
            },
        ],
        sin_pool={"wrath": 5, "pride": 4, "sloth": 3},
        turn=3,
        floor=13,
        mode="endless_high_floor",
    )

    assert state["allies"][1]["hp_pct"] < 0.30
    assert state["enemies"][1]["coin_kind"] == "unbreakable"

    plan = engine.solve_battle_turn(state, beam_width=8)
    by_ally = {a["ally_slot_id"]: a for a in plan["assignments"]}
    assert by_ally[0]["action"] == "ego"
    assert by_ally[1]["action"] == "evade"

    class _DummyDriver:
        def __init__(self):
            self.events = []

        def mouse_hold(self, x, y, duration=0.5):
            self.events.append(("hold", x, y, duration))

        def mouse_click(self, x, y):
            self.events.append(("click", x, y))

        def mouse_drag(self, x, y, drag_time=0.2, dx=0, dy=0):
            self.events.append(("drag", x, y, dx, dy))

        def key_press(self, key):
            self.events.append(("key", key))

        def sleep(self, _s):
            pass

    driver = _DummyDriver()
    # 模拟第 1 条预览校验失败一次后重试成功
    verify_calls = []

    def verify(assignment):
        verify_calls.append(assignment["ally_slot_id"])
        return len(verify_calls) > 1

    actuator = FocusedBattleActuator(driver, geometry=geom, verify_clash_fn=verify)
    summary = actuator.execute_turn_plan(plan, submit=True)
    assert summary.submitted is True
    assert summary.executed_steps[0].retries == 1
    assert summary.executed_steps[0].verified is True
    assert any(ev[0] == "hold" for ev in driver.events)
    assert driver.events[-1] == ("key", "enter")


def test_setting_interface_exposes_rust_expert_and_recorder_switches(monkeypatch):
    from app import setting_interface

    app = QApplication.instance() or QApplication([])
    assert app is not None

    monkeypatch.setattr(setting_interface.cfg, "experimental_rust_expert", True, raising=False)
    monkeypatch.setattr(setting_interface.cfg, "experimental_record_keyframes", False, raising=False)
    page = setting_interface.SettingInterface()
    assert page.rust_expert_card.config_name == "experimental_rust_expert"
    assert page.record_keyframes_card.config_name == "experimental_record_keyframes"
    page.retranslateUi()
    page.close()


def test_half_incoming_damage_and_long_fight_trial_pair(monkeypatch, tmp_path):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    recorder = GameplayRecorder(root_dir=tmp_path, session_name="long_fight", enabled=False)
    advisor = MirrorExpertAdvisor(archetype="charge", hard_mode=True, recorder=recorder)
    advisor.secondary_archetype = "tremor"
    cards = [dict(gift_name=name, gift_tier=2, trial_text=f"追加的苦难\n敌方等级增加\n+{lvl}\n{effect}")
             for name, lvl, effect in [
                 ("古木陷阱", 1, "攻击等级强化\n攻击等级+2"),
                 ("新品小册", 2, "顽强\n受到的伤害-7.5%，造成\n的伤害+7.5%"),
                 ("解除限制的除颤仪", 1, "肉体强化\n攻击等级+1，防御等级+1，体力上限+2.5%"),
                 ("郁火", 2, "强韧\n防御等级+2，体力上限+5%"),
             ]]
    advisor.record_picked_trial("新品小册", cards[1]["trial_text"], floor=2, has_trial=True)
    assert advisor.trial_ledger["damage_taken_pct"] == -7.5
    assert advisor.trial_ledger["damage_dealt_pct"] == 7.5
    assert 1 not in advisor.choose_trial_gift_order(floor=2, cards=cards, pick_count=2)


@pytest.mark.parametrize("team", [("charge", "tremor"), ("bleed", "charge")])
@pytest.mark.parametrize("fault", ["ok", "owned", "label", "cost", "weaker", "incomplete", "wrong_title",
                                   "breadth", "wrong_effect", "not_dual", "farm", "higher", "hollow"])
def test_free_reward_tie_respects_the_whole_offer_and_never_pays_for_power(tmp_path, team, fault):
    advisor = MirrorExpertAdvisor(archetype=team[0], hard_mode=True, memory_path=tmp_path / "memo")
    advisor.secondary_archetype = team[1] if fault != "not_dual" else None
    advisor.dual_farm = fault == "farm"
    advisor.hollow_farm = fault == "hollow"
    records = []
    advisor.record_stage = lambda stage, result, **kw: records.append(result)
    options = [
        ("强压的重担", "回合结束时，若没有除自身以外的友方单位存活，则下回合消耗剩余体力5%的体力"),
        ("异想狩猎", "集中遭遇战开始时，使全体友\n方单位获得2层伤害强化。"),
        ("试用计划指南", "商店技能替换所需经费减少30%（不包括技能观测的消耗）"),
    ]
    cards = [dict(gift_name=name, gift_tier=2, trial_text=f"获得E.G.O饰品\n{name}\n{effect}")
             for name, effect in options]
    if fault == "owned":
        advisor.owned_gifts = ["异想狩猎+"]
    if fault == "label":
        cards[1]["trial_text"] = "已持有\n" + cards[1]["trial_text"]
    if fault == "cost":
        cards[2]["trial_text"] += "\n追加的苦难\n敌方等级增加\n+2\n拼点威力+1"
    if fault == "weaker":
        cards[1]["gift_tier"] = 1
    if fault == "higher":
        cards[0]["gift_tier"] = 4
    if fault == "incomplete":
        cards[2]["trial_text"] = ""
    if fault == "wrong_title":
        cards[1]["trial_text"] = cards[1]["trial_text"].replace("异想狩猎", "其他")
    if fault == "wrong_effect":
        cards[1]["trial_text"] = cards[1]["trial_text"].replace("伤害强化", "伤害降低")
    if fault == "breadth":
        cards.pop()
    gifts, ledger = list(advisor.owned_gifts), dict(advisor.trial_ledger)
    order = advisor.choose_trial_gift_order(5, cards)
    assert order == ([1] if fault == "ok" else [0])
    assert bool(records[0]["result"].get("free_gift_priority")) == (fault == "ok")
    assert advisor.owned_gifts == gifts and advisor.trial_ledger == ledger


@pytest.mark.parametrize("name,request_text,original", [
    ("便携式急救包", "回合开始时，使体力不高于50%的1名友方单位恢复其体力上限25%的体力", "包装缎带"),
    ("星象盘碎片", "回合开始时，上回合每使用一个暴食以外属性的E.G.O技能，随机获得1个E.G.O资源。", "预约优惠券"),
])
def test_free_reward_prefers_observed_healing_and_resources(tmp_path, name, request_text, original):
    advisor = MirrorExpertAdvisor(archetype="charge", hard_mode=True, memory_path=tmp_path / "memo")
    advisor.secondary_archetype = "tremor"
    advisor.record_stage = lambda *a, **kw: None
    cards = [dict(gift_name=title, gift_tier=2, trial_text=f"获得E.G.O饰品\n{title}\n{text}")
             for title, text in [(original, "泛用加成"), (name, request_text), ("试用计划指南", "商店技能替换")]]
    assert advisor.choose_trial_gift_order(5, cards) == [1]
