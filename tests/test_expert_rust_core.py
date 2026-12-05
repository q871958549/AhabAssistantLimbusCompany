from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from module.expert import DEFAULT_KB_PATH, ExpertEngine, knowledge_sync, replay_harness
from module.expert.recorder import GameplayRecorder


def _synthetic_llc_dir(base: Path) -> Path:
    llc_dir = base / "LLC_zh-CN"
    (llc_dir / "Info").mkdir(parents=True, exist_ok=True)
    (llc_dir / "Info" / "version.json").write_text(json.dumps({"version": 2026120501}), encoding="utf-8")
    (llc_dir / "EGOgift_MirrorDungeon.json").write_text(
        json.dumps(
            {
                "dataList": [
                    {"id": 9001, "name": "四叶草", "desc": "获得[Breath]威力与暴击伤害加成"},
                    {"id": 9002, "name": "绿松石", "desc": "拥有[Breath]时拼点威力 +1，造成的伤害提升"},
                    {"id": 9003, "name": "明镜止水", "desc": "强力[Breath]核心，拼点威力 +2，暴击伤害大幅提升"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return llc_dir


def test_knowledge_sync_builds_structured_kb(tmp_path: Path):
    llc_dir = _synthetic_llc_dir(tmp_path)
    out = tmp_path / "llc_knowledge.json"
    kb = knowledge_sync.sync_knowledge_to_file(output_path=out, llc_dir=llc_dir)
    assert out.is_file()
    assert kb["version"] == "2026120501"
    assert len(kb["gifts"]) == 3
    by_name = {g["name"]: g for g in kb["gifts"]}
    assert by_name["四叶草"]["archetype"] == "poise"
    assert by_name["绿松石"]["clash_power_bonus"] >= 1.0
    assert by_name["明镜止水"]["tier"] == 4
    clear_recipe = next(r for r in kb["recipes"] if r["result_name"] == "明镜止水")
    assert clear_recipe["result_id"] == 9003


def test_rust_expert_engine_macro_tactics_perception_and_latency():
    assert DEFAULT_KB_PATH.is_file()
    engine = ExpertEngine()
    assert engine.version == "0.1.0"

    assert engine.parse_clash_label("拼点 占优") == "dominating"
    assert engine.parse_clash_label("Struggling") == "struggling"

    rgb = bytes([225, 20, 20, 40, 40, 40, 210, 30, 30, 100, 100, 100])
    assert abs(engine.detect_red_coin_ratio(rgb, 2, 2) - 0.5) < 1e-5

    # 15-floor trial avoidance
    trial_res = engine.score_trial_choices(
        {
            "floor": 14,
            "archetype": "poise",
            "owned_gifts": [],
            "ledger": {"coin_power": 2},
            "choices": [
                {"index": 0, "gift_name": "明镜止水", "gift_tier": 4, "trial_text": "硬币威力 +1，最终威力 +2"},
                {"index": 1, "gift_name": "普通饰品", "gift_tier": 1, "trial_text": "体力上限 +20%"},
            ],
        }
    )
    assert trial_res["recommended_index"] == 1

    # 15-floor shop synthesis & pack ranking
    shop_plan = engine.plan_shop(
        {
            "floor": 4,
            "cost": 400,
            "archetype": "poise",
            "owned_gifts": ["四叶草", "福荫"],
            "shop_items": [{"slot": 0, "name": "绿松石", "price": 180, "tier": 2, "owned": False}],
        }
    )
    assert any(act["action"] == "synthesize" and act["target_name"] == "明镜止水" for act in shop_plan["actions"])

    pack_res = engine.rank_theme_packs(
        {
            "floor": 14,
            "hard_mode": True,
            "archetype": "poise",
            "owned_gifts": [],
            "refreshes_left": 1,
            "candidates": [
                {"index": 0, "name": "终末 ending", "reward_gifts": ["四叶草"]},
                {"index": 1, "name": "妖精 seismic", "reward_gifts": []},
            ],
        }
    )
    assert pack_res["recommended_index"] == 1

    # 7v6 focused encounter benchmark (< 20ms)
    allies = [
        {
            "slot_id": idx,
            "sinner_name": f"Sinner_{idx}",
            "speed": 7 - (idx % 3),
            "hp_pct": 0.85,
            "sanity": 30,
            "is_staggered": False,
            "skills": [
                {
                    "slot_row": 0,
                    "kind": "skill1",
                    "sin": "wrath",
                    "damage_type": "slash",
                    "clash_estimate": "neutral",
                    "expected_damage": 20.0,
                },
                {
                    "slot_row": 1,
                    "kind": "skill2",
                    "sin": "pride",
                    "damage_type": "slash",
                    "clash_estimate": "favored",
                    "expected_damage": 35.0,
                },
            ],
            "egos": [
                {
                    "name": "TestEGO",
                    "sin": "wrath",
                    "cost": {"wrath": 3},
                    "sanity_cost": 15,
                    "clash_estimate": "dominating",
                    "expected_damage": 65.0,
                }
            ],
        }
        for idx in range(7)
    ]
    enemies = [
        {
            "slot_id": idx,
            "enemy_name": "Boss",
            "part_name": "核心" if idx == 0 else f"部位_{idx}",
            "speed": 4,
            "hp_pct": 0.75,
            "stagger_distance": 0.3,
            "is_staggered": False,
            "incoming_damage": 35.0,
            "coin_kind": "normal",
            "unbreakable_coins": 0,
            "target_ally_slot": idx,
            "priority_weight": 1.0,
        }
        for idx in range(6)
    ]
    plan = engine.solve_battle_turn(
        {
            "turn": 2,
            "wave": 1,
            "floor": 12,
            "mode": "focused",
            "sin_pool": {"wrath": 6, "pride": 5},
            "allies": allies,
            "enemies": enemies,
            "priority_parts": ["核心"],
        },
        beam_width=8,
    )
    assert len(plan["assignments"]) == 7
    assert plan["solve_time_us"] < 20_000


def test_offline_replay_harness_suite_passes():
    report = replay_harness.run_offline_suite()
    assert report["total"] >= 5
    assert report["failed"] == 0


def test_gameplay_recorder_captures_and_caps_frames(tmp_path: Path):
    disabled = GameplayRecorder(root_dir=tmp_path, enabled=False)
    assert disabled.record("battle", {"turn": 1}) is None

    recorder = GameplayRecorder(root_dir=tmp_path, session_name="cap_test", enabled=True, max_frames=2)
    img = Image.new("RGB", (16, 16), (120, 40, 40))
    for turn in (1, 2, 3):
        frame = recorder.record("battle", {"turn": turn}, screenshot=img)
        assert frame is not None
        assert frame.meta_path.is_file()

    assert len(list((tmp_path / "cap_test").glob("*.json"))) == 2
    assert len(list((tmp_path / "cap_test").glob("*.png"))) == 2
