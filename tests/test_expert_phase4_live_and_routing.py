from __future__ import annotations

from PIL import Image

from module.expert import ExpertEngine
from module.expert.battle_controller import FocusedBattleController
from module.expert.calibration import dryrun_battle_frame
from module.expert.mirror_advisor import MirrorExpertAdvisor
from module.expert.perception import BattleSlotGeometry, LiveBattleFrameExtractor
from module.expert.recorder import GameplayRecorder


def test_rust_route_planner_and_mirror_advisor_choose_next_node(monkeypatch, tmp_path):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", True, raising=False)

    recorder = GameplayRecorder(root_dir=tmp_path, session_name="route_test", enabled=True)
    advisor = MirrorExpertAdvisor(archetype="poise", hard_mode=True, recorder=recorder)
    advisor.trial_ledger["coin_power"] = 2

    nodes = [
        {"id": "risky_1", "kind": "risky_battle", "is_reachable": True, "next_ids": ["boss"], "label": "高危遇敌"},
        {"id": "rest_1", "kind": "rest_stop", "is_reachable": True, "next_ids": ["event_2"], "label": "休息站"},
        {"id": "event_2", "kind": "abnormality_event", "is_reachable": False, "next_ids": ["boss"], "label": "异想体"},
        {"id": "boss", "kind": "boss", "is_reachable": False, "next_ids": [], "label": "关底Boss"},
    ]
    decision = advisor.choose_next_node(floor=13, nodes=nodes, avg_hp_pct=0.52, cost=400)
    assert decision is not None
    assert decision["recommended_node_id"] == "rest_1"
    assert decision["best_path"] == ["rest_1", "event_2", "boss"]
    assert len(list((tmp_path / "route_test").glob("*.json"))) == 1


def test_hard_f3_replay_keeps_both_normal_exits_on_the_equal_middle_branch():
    engine = ExpertEngine()
    # Two visible columns on the same map. The next move is scored again after entry.
    nodes = [
        dict(id="1-TOP", kind="risky_battle", is_reachable=True, next_ids=["2-TOP", "2-MID"]),
        dict(id="1-MID", kind="normal_battle", is_reachable=True, next_ids=["2-MID", "2-BOTTOM"]),
        dict(id="1-BOTTOM", kind="normal_battle", is_reachable=True, next_ids=["2-BOTTOM"]),
        *[dict(id="2-" + key, kind="normal_battle") for key in ("TOP", "MID", "BOTTOM")],
    ]
    request = dict(floor=3, hard_mode=True, avg_hp_pct=.7, nodes=nodes)
    result = engine.plan_mirror_route(request)
    assert result["recommended_node_id"] == result["ranked"][0]["id"] == "1-MID"
    assert result["best_path"] == ["1-MID", "2-MID"]
    assert [option["total_score"] for option in result["ranked"]] == [24.5, 24.5, -3.5]
    nodes[4]["kind"] = "focused_battle"
    assert engine.plan_mirror_route(request)["recommended_node_id"] == "1-BOTTOM"
    nodes[4]["kind"] = "abnormality_event"
    assert engine.plan_mirror_route(request)["recommended_node_id"] == "1-MID"


def test_rust_tactics_rescue_stagger_and_tank_counter():
    engine = ExpertEngine()

    # 1. 高速队友截击拯救 28% 血量队友
    rescue_plan = engine.solve_battle_turn(
        {
            "turn": 2,
            "floor": 13,
            "mode": "endless_high_floor",
            "allies": [
                {
                    "slot_id": 0,
                    "sinner_name": "良秀",
                    "speed": 7,
                    "hp_pct": 0.95,
                    "skills": [
                        {"slot_row": 0, "kind": "skill2", "sin": "wrath", "clash_estimate": "favored", "expected_damage": 30.0}
                    ],
                },
                {
                    "slot_id": 1,
                    "sinner_name": "堂吉诃德",
                    "speed": 2,
                    "hp_pct": 0.28,
                    "skills": [
                        {"slot_row": 0, "kind": "skill1", "sin": "lust", "clash_estimate": "hopeless", "expected_damage": 14.0}
                    ],
                },
            ],
            "enemies": [
                {"slot_id": 0, "enemy_name": "护卫", "speed": 4, "incoming_damage": 32.0, "target_ally_slot": 0},
                {"slot_id": 1, "enemy_name": "收割者", "speed": 5, "incoming_damage": 28.0, "target_ally_slot": 1},
            ],
        }
    )
    ryoshu = next(a for a in rescue_plan["assignments"] if a["ally_slot_id"] == 0)
    assert ryoshu["target_enemy_slot"] == 1

    # 2. 濒临混乱目标优先集火打入混乱
    stagger_plan = engine.solve_battle_turn(
        {
            "turn": 2,
            "floor": 10,
            "mode": "focused",
            "allies": [
                {
                    "slot_id": 0,
                    "sinner_name": "希斯克利夫",
                    "speed": 6,
                    "skills": [
                        {"slot_row": 0, "kind": "skill2", "sin": "envy", "clash_estimate": "favored", "expected_damage": 32.0}
                    ],
                }
            ],
            "enemies": [
                {"slot_id": 0, "enemy_name": "目标A", "speed": 4, "stagger_distance": 0.90, "target_ally_slot": 0},
                {"slot_id": 1, "enemy_name": "目标B", "speed": 4, "stagger_distance": 0.18},
            ],
        }
    )
    assert stagger_plan["assignments"][0]["target_enemy_slot"] == 1

    # 3. 高血线重坦在常规拼点惨败时启用反击换伤
    counter_plan = engine.solve_battle_turn(
        {
            "turn": 3,
            "floor": 9,
            "mode": "focused",
            "allies": [
                {
                    "slot_id": 0,
                    "sinner_name": "默尔索",
                    "speed": 3,
                    "hp_pct": 0.88,
                    "skills": [
                        {"slot_row": 0, "kind": "skill1", "sin": "pride", "clash_estimate": "hopeless", "expected_damage": 12.0}
                    ],
                    "defense": {
                        "slot_row": 0,
                        "kind": "counter",
                        "sin": "pride",
                        "clash_estimate": "neutral",
                        "expected_damage": 26.0,
                    },
                }
            ],
            "enemies": [{"slot_id": 0, "speed": 5, "incoming_damage": 24.0, "target_ally_slot": 0}],
        }
    )
    assert counter_plan["assignments"][0]["action"] == "counter"


def _paint_box(img: Image.Image, roi: dict[str, int], color: tuple[int, int, int], width_frac: float = 1.0) -> None:
    fill_w = max(1, int(roi["w"] * width_frac))
    for x in range(roi["x"], roi["x"] + fill_w):
        for y in range(roi["y"], roi["y"] + roi["h"]):
            img.putpixel((x, y), color)


def _build_synthetic_focused_frame() -> tuple[Image.Image, BattleSlotGeometry]:
    geom = BattleSlotGeometry(win_height=1440)
    img = Image.new("RGB", (2560, 1440), (15, 15, 18))

    # 2 名出战我方：槽位 0 与槽位 1
    _paint_box(img, geom.ally_hp_roi(0), (30, 210, 45), width_frac=0.85)
    _paint_box(img, geom.ally_hp_roi(1), (30, 210, 45), width_frac=0.45)

    _paint_box(img, geom.ally_skill_roi(0, 0), (230, 30, 30))  # wrath
    _paint_box(img, geom.ally_skill_roi(0, 1), (30, 195, 225))  # gloom
    _paint_box(img, geom.ally_skill_roi(1, 0), (230, 200, 30))  # sloth
    _paint_box(img, geom.ally_skill_roi(1, 1), (165, 45, 220))  # envy

    # 2 个敌方目标：槽位 0 含红币，槽位 1 为普通高亮度目标
    _paint_box(img, geom.enemy_coin_roi(0), (225, 25, 25), width_frac=0.6)
    _paint_box(img, geom.enemy_coin_roi(1), (190, 190, 195), width_frac=0.8)
    return img, geom


def test_live_battle_frame_extractor_and_dryrun(tmp_path):
    engine = ExpertEngine()
    blank = Image.new("RGB", (2560, 1440), (15, 15, 18))
    extractor = LiveBattleFrameExtractor(engine=engine, geometry=BattleSlotGeometry(win_height=1440))
    assert extractor.is_focused_encounter(blank) is False

    img, geom = _build_synthetic_focused_frame()
    assert extractor.is_focused_encounter(img) is True

    def fake_ocr(crop):
        if crop == geom.ally_speed_roi(0):
            return "7"
        if crop == geom.ally_sp_roi(0):
            return "SP: 25"
        if crop == geom.enemy_speed_roi(0):
            return "5"
        return ""

    state = extractor.extract_battle_state(img, ocr_reader=fake_ocr, floor=13, turn=2, mode="endless_high_floor")
    assert [a["slot_id"] for a in state["allies"]] == [0, 1]
    assert [e["slot_id"] for e in state["enemies"]] == [0, 1]
    assert state["allies"][0]["speed"] == 7
    assert state["allies"][0]["sanity"] == 25
    assert state["allies"][0]["skills"][0]["sin"] == "wrath"
    assert state["allies"][0]["skills"][1]["sin"] == "gloom"
    assert state["allies"][1]["skills"][1]["sin"] == "envy"
    assert state["enemies"][0]["coin_kind"] == "unbreakable"
    assert state["enemies"][0]["speed"] == 5
    assert state["enemies"][1]["coin_kind"] == "normal"

    src_png = tmp_path / "live_frame.png"
    out_png = tmp_path / "dryrun_overlay.png"
    img.save(src_png)
    dryrun = dryrun_battle_frame(src_png, output_overlay_path=out_png, floor=13, turn=2)
    assert out_png.is_file()
    assert len(dryrun["plan"]["assignments"]) == 2


def test_focused_battle_controller_execute_live_frame(monkeypatch, tmp_path):
    class FakeDriver:
        def __init__(self):
            self.drags = []
            self.clicks = []
            self.keys = []

        def sleep(self, _s):
            pass

        def mouse_click(self, x, y):
            self.clicks.append((x, y))

        def mouse_drag(self, x, y, drag_time=0.2, dx=0, dy=0):
            self.drags.append((x, y, dx, dy))

        def key_press(self, key):
            self.keys.append(key)

    img, _ = _build_synthetic_focused_frame()
    blank = Image.new("RGB", (2560, 1440), (15, 15, 18))
    driver = FakeDriver()
    recorder = GameplayRecorder(root_dir=tmp_path, session_name="live_exec", enabled=True)
    controller = FocusedBattleController(recorder=recorder)

    monkeypatch.setattr("module.expert.battle_controller.cfg.experimental_rust_expert", False, raising=False)
    assert controller.execute_live_frame(img, driver) is None

    monkeypatch.setattr("module.expert.battle_controller.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.battle_controller.cfg.experimental_record_keyframes", True, raising=False)
    assert controller.execute_live_frame(blank, driver) is None

    res = controller.execute_live_frame(img, driver, floor=13, turn=3, mode="endless_high_floor")
    assert res is not None
    assert len(res["summary"].executed_steps) == 2
    assert res["summary"].submitted is True
    assert driver.keys == ["enter"]
    assert len(list((tmp_path / "live_exec").glob("*.json"))) == 1
