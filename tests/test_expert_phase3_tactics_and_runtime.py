from __future__ import annotations

from PIL import Image

from module.expert import ExpertEngine
from module.expert.battle_controller import FocusedBattleController, load_playbook
from module.expert.calibration import inspect_battle_frame
from module.expert.mirror_advisor import MirrorExpertAdvisor
from module.expert.perception import BattleCalibrationProfile, BattleFramePerceptor, BattleSlotGeometry
from module.expert.recorder import GameplayRecorder
from tasks.mirror import mirror as mirror_module


def test_rust_sin_classifier_hud_parsers_and_event_scorer():
    engine = ExpertEngine()
    rgb = bytes(
        [
            230, 30, 30,
            235, 115, 25,
            230, 200, 30,
            45, 200, 60,
            30, 195, 225,
            35, 75, 225,
            165, 45, 220,
            40, 40, 40,
        ]
    )
    rois = [{"x": i, "y": 0, "w": 1, "h": 1} for i in range(8)]
    classes = engine.classify_sin_rois(rgb, 8, 1, rois)
    assert [item["sin"] for item in classes] == [
        "wrath",
        "lust",
        "sloth",
        "gluttony",
        "gloom",
        "pride",
        "envy",
        None,
    ]

    assert engine.parse_signed_int("SP: -25") == -25
    assert engine.parse_fraction_pair("参战人数 6/12") == (6, 12)

    ev = engine.score_event_choices(
        {
            "floor": 13,
            "hard_mode": True,
            "archetype": "poise",
            "avg_hp_pct": 0.55,
            "solo_mode": True,
            "options": [
                {"index": 0, "text": "未知 ??? 房间", "is_unknown": True},
                {"index": 1, "text": "直接战斗并受到伤害", "is_unknown": False},
                {"index": 2, "text": "极高概率判定获得四叶草饰品", "is_unknown": False},
            ],
        }
    )
    assert ev["recommended_index"] == 2


def test_rust_tactical_solver_aoe_weakness_and_sin_generation():
    engine = ExpertEngine()

    # 1. 多敌群时广域 E.G.O (attack_weight=5) 应优先于单体技能
    aoe_plan = engine.solve_battle_turn(
        {
            "turn": 1,
            "wave": 1,
            "floor": 11,
            "mode": "endless_high_floor",
            "sin_pool": {"gloom": 5, "lust": 4},
            "allies": [
                {
                    "slot_id": 0,
                    "sinner_name": "浮士德",
                    "speed": 6,
                    "hp_pct": 0.95,
                    "sanity": 35,
                    "skills": [
                        {
                            "slot_row": 0,
                            "kind": "skill2",
                            "sin": "gloom",
                            "damage_type": "blunt",
                            "clash_estimate": "favored",
                            "expected_damage": 28.0,
                            "attack_weight": 1,
                        }
                    ],
                    "egos": [
                        {
                            "name": "水袋",
                            "sin": "gloom",
                            "cost": {"gloom": 3, "lust": 2},
                            "sanity_cost": 18,
                            "clash_estimate": "dominating",
                            "expected_damage": 45.0,
                            "is_healing": True,
                            "attack_weight": 5,
                        }
                    ],
                }
            ],
            "enemies": [
                {"slot_id": 0, "speed": 4, "incoming_damage": 20.0, "target_ally_slot": 0},
                {"slot_id": 1, "speed": 3, "incoming_damage": 18.0},
                {"slot_id": 2, "speed": 2, "incoming_damage": 16.0},
            ],
        }
    )
    assert aoe_plan["assignments"][0]["action"] == "ego"
    assert aoe_plan["assignments"][0]["ego_name"] == "水袋"

    # 2. 弱打击抗斩击时应优先打击技能
    weak_plan = engine.solve_battle_turn(
        {
            "turn": 1,
            "mode": "focused",
            "allies": [
                {
                    "slot_id": 0,
                    "sinner_name": "默尔索",
                    "speed": 6,
                    "skills": [
                        {
                            "slot_row": 0,
                            "kind": "skill1",
                            "sin": "wrath",
                            "damage_type": "slash",
                            "clash_estimate": "favored",
                            "expected_damage": 30.0,
                        },
                        {
                            "slot_row": 1,
                            "kind": "skill2",
                            "sin": "sloth",
                            "damage_type": "blunt",
                            "clash_estimate": "favored",
                            "expected_damage": 30.0,
                        },
                    ],
                }
            ],
            "enemies": [
                {
                    "slot_id": 0,
                    "speed": 4,
                    "weak_damage_types": ["blunt"],
                    "resist_damage_types": ["slash"],
                    "target_ally_slot": 0,
                }
            ],
        }
    )
    assert weak_plan["assignments"][0]["action"] == "skill2"

    # 3. 蓄积下一波次稀缺的保留罪孽时加分
    sin_plan = engine.solve_battle_turn(
        {
            "turn": 1,
            "mode": "railway",
            "sin_pool": {"wrath": 5, "gloom": 0},
            "preserve_sin": {"gloom": 3},
            "allies": [
                {
                    "slot_id": 0,
                    "sinner_name": "以实玛利",
                    "speed": 6,
                    "skills": [
                        {
                            "slot_row": 0,
                            "kind": "skill1",
                            "sin": "wrath",
                            "clash_estimate": "favored",
                            "expected_damage": 24.0,
                        },
                        {
                            "slot_row": 1,
                            "kind": "skill2",
                            "sin": "gloom",
                            "clash_estimate": "favored",
                            "expected_damage": 24.0,
                        },
                    ],
                }
            ],
            "enemies": [{"slot_id": 0, "speed": 3, "target_ally_slot": 0}],
        }
    )
    assert sin_plan["assignments"][0]["sin"] == "gloom"


def test_mirror_advisor_shop_event_and_mirror_event_hook(monkeypatch, tmp_path):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", True, raising=False)

    recorder = GameplayRecorder(root_dir=tmp_path, session_name="mirror_p3", enabled=True)
    advisor = MirrorExpertAdvisor(archetype="poise", hard_mode=True, recorder=recorder)
    advisor.owned_gifts.append("四叶草")

    plan = advisor.choose_shop_actions(
        floor=4,
        cost=420,
        shop_items=[
            {"slot": 0, "name": "血雾", "price": 380, "tier": 4, "owned": False},
            {"slot": 1, "name": "绿松石", "price": 180, "tier": 2, "owned": False},
        ],
    )
    assert plan is not None
    assert any(act["action"] == "buy" and act["name"] == "绿松石" for act in plan["actions"])

    monkeypatch.setattr(mirror_module.cfg, "set_win_size", 1440)
    m = mirror_module.Mirror.__new__(mirror_module.Mirror)
    m.floor = 13
    m.defense_for_solo = True
    m.expert_advisor = advisor

    monkeypatch.setattr(mirror_module.auto, "screenshot", Image.new("RGB", (64, 36), (0, 0, 0)), raising=False)
    monkeypatch.setattr(
        mirror_module.auto,
        "find_text_element",
        lambda *_a, my_crop=None, **_kw: (
            ["进入 ??? 未知事件"]
            if my_crop and my_crop[1] < 350
            else ["进行极高概率判定获得饰品"]
        ),
    )
    clicked = []
    monkeypatch.setattr(mirror_module.auto, "mouse_click", lambda x, y: clicked.append((x, y)))

    ok = m._try_expert_event_choice([(800, 300), (800, 520)], my_scale=1.0)
    assert ok is True
    assert clicked == [(800, 520)]


def test_focused_battle_controller_closed_loop_and_retry(monkeypatch, tmp_path):
    class FakeDriver:
        def __init__(self):
            self.clicks = []
            self.drags = []
            self.keys = []

        def sleep(self, _s):
            pass

        def mouse_click(self, x, y):
            self.clicks.append((x, y))

        def mouse_drag(self, x, y, drag_time=0.2, dx=0, dy=0):
            self.drags.append((x, y, dx, dy))

        def mouse_hold(self, x, y, duration=0.6):
            self.clicks.append(("hold", x, y))

        def key_press(self, key):
            self.keys.append(key)

    img = Image.new("RGB", (2560, 1440), (15, 15, 18))
    geom = BattleSlotGeometry(win_height=1440)
    hp_roi = geom.ally_hp_roi(0)
    for x in range(hp_roi["x"], hp_roi["x"] + hp_roi["w"]):
        for y in range(hp_roi["y"], hp_roi["y"] + hp_roi["h"]):
            img.putpixel((x, y), (30, 210, 45))

    ally_specs = [
        {
            "slot_id": 0,
            "sinner_name": "良秀",
            "speed": 6,
            "sanity": 25,
            "skills": [
                {
                    "slot_row": 0,
                    "kind": "skill2",
                    "sin": "wrath",
                    "clash_estimate": "favored",
                    "expected_damage": 35.0,
                }
            ],
            "egos": [],
        }
    ]
    enemy_specs = [
        {
            "slot_id": 0,
            "enemy_name": "Boss",
            "part_name": "核心",
            "speed": 4,
            "incoming_damage": 30.0,
            "target_ally_slot": 0,
        }
    ]

    raw_playbook = load_playbook("assets/knowledge/railway_playbooks/rr_endless_boss_template.json")
    assert raw_playbook is not None
    playbook = {
        **raw_playbook,
        "fallback": {**raw_playbook["fallback"], "min_alive_allies": 1},
    }

    driver = FakeDriver()
    recorder = GameplayRecorder(root_dir=tmp_path, session_name="ctrl_test", enabled=True)
    controller = FocusedBattleController(playbook=playbook, recorder=recorder)

    # 开关关闭时应返回 None 交由旧逻辑兜底
    monkeypatch.setattr("module.expert.battle_controller.cfg.experimental_rust_expert", False, raising=False)
    assert controller.execute_turn(img, ally_specs, enemy_specs, {"wrath": 3}, driver) is None
    assert driver.keys == []

    # 开关开启时先因首次拼点预览为“惨败”重试一次，二次校验变为“占优”后成功提交
    monkeypatch.setattr("module.expert.battle_controller.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.battle_controller.cfg.experimental_record_keyframes", True, raising=False)
    clash_texts = iter(["惨败 Hopeless", "拼点 占优"])

    res = controller.execute_turn(
        img,
        ally_specs,
        enemy_specs,
        {"wrath": 3},
        driver,
        turn=2,
        wave=1,
        mode="railway",
        ocr_reader=lambda _roi: next(clash_texts),
    )
    assert res is not None
    assert res["plan"]["used_playbook"] is True
    assert res["summary"].submitted is True
    assert res["summary"].executed_steps[0].retries == 1
    assert res["summary"].executed_steps[0].verified is True
    assert driver.keys == ["enter"]
    assert len(list((tmp_path / "ctrl_test").glob("*.json"))) == 1

    # 顺便验证 Perceptor 罪孽批量分类 helper
    perceptor = BattleFramePerceptor(engine=ExpertEngine(), geometry=geom)
    s0_roi = geom.ally_skill_roi(0, 0)
    for x in range(s0_roi["x"], s0_roi["x"] + s0_roi["w"]):
        for y in range(s0_roi["y"], s0_roi["y"] + s0_roi["h"]):
            img.putpixel((x, y), (30, 195, 225))
    assert perceptor.classify_skill_sins(img, [s0_roi]) == ["gloom"]


def test_calibration_profile_roundtrip_and_overlay_cli(tmp_path):
    profile = BattleCalibrationProfile(ally_x0=445, ego_select_offsets={"水袋": (10, -140)})
    profile_path = tmp_path / "profile.json"
    profile.to_json_file(profile_path)
    loaded = BattleCalibrationProfile.from_json_file(profile_path)
    assert loaded.ally_x0 == 445
    assert loaded.ego_select_offsets == {"水袋": (10, -140)}

    img = Image.new("RGB", (1280, 720), (24, 24, 28))
    geom = loaded.to_geometry(win_height=720)
    coin_roi = geom.enemy_coin_roi(0)
    for x in range(coin_roi["x"], coin_roi["x"] + coin_roi["w"]):
        for y in range(coin_roi["y"], coin_roi["y"] + coin_roi["h"]):
            img.putpixel((x, y), (225, 25, 25))

    src_png = tmp_path / "battle.png"
    out_png = tmp_path / "overlay.png"
    img.save(src_png)

    report = inspect_battle_frame(
        image_path=src_png,
        output_overlay_path=out_png,
        ally_count=2,
        enemy_count=1,
        calibration_path=profile_path,
    )
    assert out_png.is_file()
    assert report["win_height"] == 720
    assert report["enemy_coins"][0]["red_coin_ratio"] > 0.9
