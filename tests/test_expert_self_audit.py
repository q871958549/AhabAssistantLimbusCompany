"""Tests for Rust trial/pack bugfixes, SelfAuditWatchdog, and GeminiCoach."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from module.expert import ExpertEngine
from module.expert.extreme_battle import (
    classify_clash_badge_bgr,
    detect_ego_wheel_card_target,
    slot_has_s3_glow,
)
from module.expert.gemini_coach import GeminiCoach, parse_gemini_coaching_payload
from module.expert.mirror_advisor import MirrorExpertAdvisor
from module.expert.self_audit import (
    SelfAuditWatchdog,
    count_alive_sinners_from_bar,
    load_learned_memory,
)
from tasks.mirror.mirror import Mirror


def test_recorded_f6_to_f9_trials_avoid_lethal_power_and_update_ledger(tmp_path: Path) -> None:
    advisor = MirrorExpertAdvisor(
        archetype="poise",
        hard_mode=True,
        memory_path=tmp_path / "learned_memory.json",
    )

    f6_cards = [
        {
            "gift_name": "血香降临",
            "gift_tier": 2,
            "trial_text": "获得E.G.O饰品\n血香降临\n追加的苦难\n敌方等级增加\n+2\n强韧VI",
        },
        {
            "gift_name": "吞噬一切的魔方",
            "gift_tier": 2,
            "trial_text": "获得E.G.O饰品\n吞噬一切的魔方\n追加的苦难\n敌方等级增加\n+2\n破坏力川",
        },
        {
            "gift_name": "留恋",
            "gift_tier": 2,
            "trial_text": "获得E.G.O饰品\n留恋\n[第1、第2顺位人格专属]\n拼点威力+1并获得1层伤害强化\n追加的苦难\n敌方等级增加\n+2\n肉体强化VI",
        },
        {
            "gift_name": "胜利之证",
            "gift_tier": 2,
            "trial_text": "获得E.G.O饰品\n胜利之证\n追加的苦难\n敌方等级增加\n+1\n生长VI",
        },
    ]
    order_f6 = advisor.choose_trial_gift_order(floor=6, cards=f6_cards, pick_count=2)
    assert order_f6 is not None
    # Index 1 (破坏力川) MUST NOT be selected over safe 强韧VI / 肉体强化VI / 生长VI
    assert 1 not in order_f6

    f9_cards = [
        {
            "gift_name": "翻新的商品",
            "gift_tier": 2,
            "trial_text": "已持有\n获得E.G.O饰品\n翻新的商品\n追加的苦难\n敌方等级增加\n+2\n最终威力增强VI",
        },
        {
            "gift_name": "融化的眼球",
            "gift_tier": 2,
            "trial_text": "已持有\n获得E.G.O饰品\n融化的眼球\n下回合对其施加5层攻击等级降低\n追加的苦难\n敌方等级增加\n+2\n强韧X",
        },
        {
            "gift_name": "齿轮发条",
            "gift_tier": 2,
            "trial_text": "获得E.G.O饰品\n齿轮发条\n拼点威力+1\n追加的苦难\n敌方等级增加\n+2\n生长IX",
        },
        {
            "gift_name": "幻痛",
            "gift_tier": 2,
            "trial_text": "已持有\n获得E.G.O饰品\n幻痛\n追加的苦难\n敌方等级增加\n+2\n拼点威力增强VI",
        },
    ]
    order_f9 = advisor.choose_trial_gift_order(floor=9, cards=f9_cards, pick_count=2)
    assert order_f9 is not None
    assert set(order_f9) == {1, 2}

    before = dict(advisor.trial_ledger)
    advisor.record_picked_trial("融化的眼球", f9_cards[1]["trial_text"], floor=9, has_trial=True)
    assert advisor.trial_ledger != before
    assert advisor.trial_ledger["defense_level"] > 0 or advisor.trial_ledger["max_hp_pct"] > 0


def test_pure_gift_cards_without_trial_header_have_zero_threat(tmp_path: Path) -> None:
    engine = ExpertEngine()
    res = engine.score_trial_choices(
        {
            "floor": 1,
            "archetype": "poise",
            "owned_gifts": [],
            "ledger": {},
            "choices": [
                {
                    "index": 0,
                    "gift_name": "齿轮发条",
                    "gift_tier": 2,
                    "trial_text": "获得E.G.O饰品\n齿轮发条\n[第1、第2顺位人格专属]\n拼点威力+1",
                }
            ],
        }
    )
    assert res["ranked"][0]["threat_penalty"] == 0.0


def test_chinese_theme_pack_keywords_produce_nonzero_danger_ranking() -> None:
    engine = ExpertEngine()
    dec = engine.rank_theme_packs(
        {
            "floor": 11,
            "hard_mode": True,
            "archetype": "poise",
            "owned_gifts": [],
            "refreshes_left": 2,
            "candidates": [
                {"index": 0, "name": "终焉", "reward_gifts": []},
                {"index": 1, "name": "观望", "reward_gifts": []},
                {"index": 2, "name": "地震", "reward_gifts": []},
                {"index": 3, "name": "解放的", "reward_gifts": []},
                {"index": 4, "name": "纷繁", "reward_gifts": []},
            ],
        }
    )
    by_name = {item["name"]: item for item in dec["ranked"]}
    assert by_name["终焉"]["danger_penalty"] > 40.0
    assert by_name["观望"]["danger_penalty"] > 40.0
    assert by_name["解放的"]["danger_penalty"] > 40.0
    assert by_name["纷繁"]["danger_penalty"] > by_name["地震"]["danger_penalty"]
    assert dec["recommended_index"] == 2


def test_self_audit_watchdog_reranks_misscored_trial_and_persists_casualties(tmp_path: Path) -> None:
    mem_path = tmp_path / "learned_memory.json"
    watchdog = SelfAuditWatchdog(
        hard_mode=True,
        memory_path=mem_path,
        anomalies_dir=tmp_path / "anomalies",
    )

    cards = [
        {"gift_name": "魔方", "trial_text": "获得E.G.O饰品\n魔方\n追加的苦难\n破坏力IV"},
        {"gift_name": "急救包", "trial_text": "获得E.G.O饰品\n急救包\n追加的苦难\n生长VII"},
    ]
    bad_result = {
        "recommended_index": 0,
        "ranked": [
            {"index": 0, "gift_name": "魔方", "net_score": 14.0, "threat_penalty": 0.0, "reason": "bad"},
            {"index": 1, "gift_name": "急救包", "net_score": 5.0, "threat_penalty": 9.0, "reason": "safe"},
        ],
    }
    fixed, anomalies = watchdog.audit_trial_decision(floor=8, cards=cards, result=bad_result)
    assert len(anomalies) == 1
    assert anomalies[0]["kind"] == "trial_zero_threat_mismatch"
    assert fixed["recommended_index"] == 1

    ev = watchdog.audit_battle_outcome(
        floor=10,
        pack_name="纷繁",
        pre_alive=7,
        post_alive=5,
        elapsed_sec=80.0,
        trial_ledger={"coin_power": 2},
    )
    assert ev is not None
    assert ev["kind"] == "battle_casualty"
    reloaded = load_learned_memory(mem_path)
    assert reloaded["pack_danger_overrides"]["纷繁"] == 16.0
    assert reloaded["needs_shop_revive"] is True
    assert list((tmp_path / "anomalies").glob("postmortem_*.json"))


def test_duration_alone_is_not_evidence_of_stall_in_battle_or_run(tmp_path: Path) -> None:
    # F12 reached the encounter rewards after 1010.93 s. The party was hidden
    # by the reward panel and the extreme controller had handed off to normal.
    wd = SelfAuditWatchdog(hard_mode=True, memory_path=tmp_path / "memory.json",
                           anomalies_dir=tmp_path / "anomalies")
    event = wd.audit_battle_outcome(floor=12, pack_name="", pre_alive=None, post_alive=None,
                                    elapsed_sec=1010.93, trial_ledger={})
    assert event["kind"] == "battle_slow" and event["severity"] == "warning"
    reflection = wd.reflect_on_anomaly(event=event, used_extreme_battle=True)
    assert reflection["root_cause"] == "battle_slow"
    assert not wd.memory.get("needs_shop_revive")
    telemetry = tmp_path / "battle.jsonl"
    wd.record_battle_telemetry({"floor": 12, "elapsed_sec": 1010.93, "outcome": "victory"}, telemetry)
    wd.record_extreme_battle_summary(floor=12, summary={"outcome": "stalled"})

    def findings():
        report = wd.generate_run_postmortem(archetype="bleed", max_floor=12, trial_ledger={},
                                            owned_gifts=[], telemetry_path=telemetry, output_dir=tmp_path)
        return {finding["kind"] for finding in report["causal_findings"]}

    assert "battle_slow" in findings()
    assert "battle_exit_or_turn_stall" not in findings()
    wd.record_extreme_battle_summary(floor=12, summary={"outcome": "timeout"})
    assert "battle_exit_or_turn_stall" in findings()


def test_extract_trial_card_fields_splits_gift_name_and_trial_section() -> None:
    gift_name, trial_sec, has_trial = Mirror._extract_trial_card_fields(
        ["已持有", "获得E.G.O饰品", "融化的眼球", "下回合施加5层攻击等级降低", "追加的苦难", "敌方等级增加", "+2", "强韧X"]
    )
    assert gift_name == "融化的眼球"
    assert has_trial is True
    assert "追加的苦难" in trial_sec and "强韧X" in trial_sec

    pure_name, pure_sec, pure_has = Mirror._extract_trial_card_fields(["获得E.G.O饰品", "内啡肽试剂组", "呼吸法强度+1"])
    assert pure_name == "内啡肽试剂组"
    assert pure_has is False
    assert pure_sec == ""


def test_count_alive_sinners_from_bar_detects_bright_vs_dark_slots() -> None:
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    y1, y2 = int(360 * 0.855), int(360 * 0.925)
    x_start, x_end = int(640 * 0.145), int(640 * 0.855)
    slot_w = (x_end - x_start) // 12
    # Illuminate first 7 sinner slots vividly, leave last 5 dark
    for i in range(7):
        sx1 = x_start + i * slot_w
        img[y1:y2, sx1 : sx1 + slot_w] = [180, 110, 50]
    assert count_alive_sinners_from_bar(img) == 7
    assert count_alive_sinners_from_bar(None) is None


def test_gemini_coach_parses_envelope_and_merges_validated_overrides(tmp_path: Path, monkeypatch) -> None:
    mem_path = tmp_path / "learned_memory.json"
    fake_inner = json.dumps(
        {
            "diagnosis": "第6-9层误将破坏力苦难判为0威胁",
            "suspected_code_bug": "trial.rs",
            "pack_danger_overrides": {"纷繁": 22.0, "非法超大值": 999.0},
            "trial_keyword_overrides": {"破坏力": 50.0},
            "tactical_advice": ["优先选凤皇或地震"],
        },
        ensure_ascii=False,
    )
    fake_envelope = json.dumps({"session_id": "test", "response": f"```json\n{fake_inner}\n```"})
    parsed = parse_gemini_coaching_payload(fake_envelope)
    assert parsed is not None
    assert parsed["suspected_code_bug"] == "trial.rs"

    def fake_run(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout=fake_envelope, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    coach = GeminiCoach(gemini_bin="/fake/gemini", learned_memory_path=mem_path)
    res = coach.analyze_anomaly({"kind": "trial_zero_threat_mismatch", "floor": 7}, learned_memory_path=mem_path)
    assert res is not None
    mem = load_learned_memory(mem_path)
    assert mem["pack_danger_overrides"]["纷繁"] == 22.0
    assert "非法超大值" not in mem["pack_danger_overrides"]
    assert mem["trial_keyword_overrides"]["破坏力"] == 50.0


def test_mirror_run_checks_infinity_modal_before_search_road_legend() -> None:
    import inspect

    src = inspect.getsource(Mirror.run)
    idx_inf = src.find('mirror/infinity_mirror_assets.png')
    idx_leg = src.find('mirror/road_in_mir/legend_assets.png')
    assert idx_inf != -1 and idx_leg != -1
    assert idx_inf < idx_leg


def test_try_escape_hidden_encounter_detects_and_clicks_escape(tmp_path: Path, monkeypatch) -> None:
    import tasks.mirror.mirror as mirror_mod

    m = object.__new__(Mirror)
    m.floor = 11
    m.expert_advisor = MirrorExpertAdvisor(archetype="poise", hard_mode=True, memory_path=tmp_path / "mem.json")

    clicks: list[tuple[int, int]] = []
    fake_auto = SimpleNamespace(
        screenshot=np.zeros((1440, 2560, 3), dtype=np.uint8),
        find_element=lambda path, **kw: path.endswith("legend_assets.png" if clicks else "enter_assets.png"),
        take_screenshot=lambda: np.zeros((1440, 2560, 3), dtype=np.uint8),
        mouse_click=lambda x, y, **kw: clicks.append((x, y)),
        sleep=lambda _s: None,
    )
    fake_ocr = SimpleNamespace(
        run=lambda _img: SimpleNamespace(
            txts=("次元反转区域 - 认知错误警告", "脱离", "进入战斗"),
            boxes=[
                np.array([[100, 50], [400, 50], [400, 90], [100, 90]]),
                np.array([[700, 760], [760, 760], [760, 810], [700, 810]]),
                np.array([[980, 760], [1060, 760], [1060, 810], [980, 810]]),
            ],
        )
    )
    monkeypatch.setattr(mirror_mod, "auto", fake_auto)
    monkeypatch.setattr("tasks.mirror.node_entry.ocr", fake_ocr)

    assert Mirror._try_escape_hidden_encounter(m) is True
    assert len(clicks) == 1
    cx, cy = clicks[0]
    assert cx > 1900 and cy > 900
    assert m.expert_advisor.watchdog.memory["run_stats"]["hidden_encounters_avoided"] == 1

    clicks.clear()
    # Normal battle node (no 次元反转 / 脱离) must return False
    fake_ocr.run = lambda _img: SimpleNamespace(txts=("常规遭遇战", "进入战斗"), boxes=[])
    assert Mirror._try_escape_hidden_encounter(m) is False


def test_extreme_battle_detectors_and_watchdog_persistence(tmp_path: Path) -> None:
    # 1. detect_ego_wheel_card_target: 3-card WAW 0% -> right, 3-card Ryoshu 25% -> center, 3-card Yi Sang 25% -> left
    frame_3 = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame_3[288:605, 640:972] = 120
    frame_3[288:605, 1664:1996] = 120
    t_waw0 = detect_ego_wheel_card_target(
        frame_3,
        ocr_fn=lambda crop: (
            "侵蚀概率"
            if crop.shape[0] > 200
            else ("侵蚀概率 0%" if crop.shape[0] > 155 else "三千大世界")
        ),
    )
    assert t_waw0 == (1830, 420)
    t_waw20 = detect_ego_wheel_card_target(
        frame_3,
        ocr_fn=lambda crop: (
            "侵蚀概率"
            if crop.shape[0] > 200
            else ("侵蚀概率 20%" if crop.shape[0] > 155 else "乌瞰刀")
        ),
    )
    assert t_waw20 == (730, 420)
    t_waw100 = detect_ego_wheel_card_target(
        frame_3,
        ocr_fn=lambda crop: (
            "侵蚀概率"
            if crop.shape[0] > 200
            else ("侵蚀概率 100%" if crop.shape[0] > 155 else "乌瞰刀")
        ),
    )
    assert t_waw100 == (730, 420)
    t_match = detect_ego_wheel_card_target(
        frame_3,
        ocr_fn=lambda crop: (
            "侵蚀概率"
            if crop.shape[0] > 200
            else ("侵蚀概率 25%" if crop.shape[0] > 155 else "第四根火柴之焰")
        ),
    )
    assert t_match == (1280, 420)
    t_left3 = detect_ego_wheel_card_target(
        frame_3,
        ocr_fn=lambda crop: (
            "侵蚀概率"
            if crop.shape[0] > 200
            else ("侵蚀概率 25%" if crop.shape[0] > 155 else "乌瞰刀")
        ),
    )
    assert t_left3 == (730, 420)

    frame_2 = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame_2[288:605, 640:972] = 120
    t_left2 = detect_ego_wheel_card_target(frame_2, ocr_fn=lambda _c: "侵蚀概率 0% 更多信息")
    assert t_left2 == (986, 420)

    frame_1 = np.zeros((1440, 2560, 3), dtype=np.uint8)
    t_one = detect_ego_wheel_card_target(frame_1, ocr_fn=lambda _c: "侵蚀概率 0% 更多信息")
    assert t_one == (1280, 420)
    assert detect_ego_wheel_card_target(frame_1, ocr_fn=lambda _c: "") is None

    from unittest.mock import patch

    from module.expert import extreme_battle as eb

    with patch.object(
        eb,
        "_default_ocr_text",
        side_effect=[
            "",
            "当前阶层 8/10 参加战斗的全体罪人已经死亡 前往关卡入场界面",
            "",
            "[拼点胜利] 使自身获得1层呼吸法",
            "",
            "[拼点失败] 受到额外烧伤",
            "",
            "VICTORY",
            "",
            "DEFEAT",
            "伤害强化 2",
            "",
            "胜率",
        ],
    ):
        blank_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        assert eb._detect_screen_phase(blank_frame, 1.0) == "defeat"
        assert eb._detect_screen_phase(blank_frame, 1.0) == "animating"
        assert eb._detect_screen_phase(blank_frame, 1.0) == "animating"
        assert eb._detect_screen_phase(blank_frame, 1.0) == "victory"
        assert eb._detect_screen_phase(blank_frame, 1.0) == "defeat"
        assert eb._detect_screen_phase(blank_frame, 1.0) == "animating"
        assert eb._detect_screen_phase(blank_frame, 1.0) == "select"

    class _EmptyOcr:
        txts = None

    assert eb._default_ocr_text(np.zeros((20, 20, 3), dtype=np.uint8), ocr_fn=lambda _c: _EmptyOcr()) == ""
    assert eb._read_wave_turn(
        np.zeros((1440, 2560, 3), dtype=np.uint8),
        1.0,
        ocr_fn=lambda _c: "WAVE 1/3 TURN 7",
    ) == ("1/3", "7")
    assert eb.ExtremeBattleConfig(debug_dir=str(tmp_path)).debug_dir == str(tmp_path)
    assert eb.ExtremeBattleConfig().morositas_min_floor == 8
    assert eb.ExtremeBattleConfig().turn_poll_timeout_sec == 165.0

    # 2. classify_clash_badge_bgr & slot_has_s3_glow
    red_badge = np.zeros((60, 90, 3), dtype=np.uint8)
    red_badge[10:30, 10:30] = [20, 30, 220]  # BGR red text
    assert classify_clash_badge_bgr(red_badge, ocr_fn=lambda _c: "绝对劣势") == "绝对劣势"
    assert classify_clash_badge_bgr(np.zeros((60, 90, 3), dtype=np.uint8)) == "favorable"

    glow_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    glow_frame[970:1030, 1520:1590] = [240, 170, 50]  # BGR cyan 5-petal aura at x=1555
    assert slot_has_s3_glow(glow_frame, 1555, 1.0) is True
    assert slot_has_s3_glow(glow_frame, 730, 1.0) is False

    # 3. SelfAuditWatchdog persistence for hidden encounters & extreme battles
    mem_path = tmp_path / "learned_memory.json"
    wd = SelfAuditWatchdog(hard_mode=True, memory_path=mem_path, anomalies_dir=tmp_path / "anomalies")
    assert wd.record_hidden_encounter(floor=11, avoided=True, detail="次元反转") is None
    ev = wd.record_extreme_battle_summary(
        floor=12,
        summary={"turns": 4, "ego_overrides": 6, "morositas_used": False, "outcome": "victory"},
    )
    assert ev is None
    ev_def = wd.record_extreme_battle_summary(
        floor=13,
        summary={"turns": 5, "ego_overrides": 9, "morositas_used": True, "outcome": "defeat"},
    )
    assert ev_def is not None and ev_def["kind"] == "extreme_battle_defeat"
    reloaded = load_learned_memory(mem_path)
    assert reloaded["run_stats"]["hidden_encounters_avoided"] == 1
    assert len(reloaded["extreme_battles"]) == 2


def test_unknown_pack_penalized_on_high_hard_floor(tmp_path: Path) -> None:
    advisor = MirrorExpertAdvisor(
        archetype="poise",
        hard_mode=True,
        memory_path=tmp_path / "learned_memory.json",
    )
    choice = advisor.choose_theme_pack(
        floor=8,
        hard_mode=True,
        pack_names=["unknown", "地震"],
        legacy_weights=[0, 0],
        refreshes_left=1,
    )
    assert choice is not None
    assert choice[0] == 1


@pytest.mark.parametrize("card,route,matched", [
    ("Customers", "Difficult Customers", True),
    ("去海边激蟹", "去·海·边·激·蟹", True),
    ("Customers", "Other Customers", False),
    ("Customer", "Difficult Customers", False),
    ("去海边激蟹", "去·海·边·激·蟹复刻", False),
])
def test_confirmed_card_and_route_spellings_share_only_exact_battle_results(
        tmp_path, monkeypatch, card, route, matched):
    monkeypatch.setattr(MirrorExpertAdvisor, "record_stage", lambda *a, **kw: None)
    monkeypatch.setattr(MirrorExpertAdvisor, "_lookup_pack_base_danger", lambda *a: None)
    engine = SimpleNamespace(rank_theme_packs=lambda req: {
        "ranked": [{"index": i, "score": -64, "reason": "test"} for i in range(2)]
    })
    memory = tmp_path / "memory.json"

    def fresh():
        return MirrorExpertAdvisor(archetype="bleed", hard_mode=True, engine=engine, memory_path=memory)

    def pick(advisor, name=card):
        return advisor.choose_theme_pack(14, True, [name, "其他主题"], [-5, -5], 0)

    advisor = fresh()
    assert pick(advisor) == (0, False)
    advisor.record_action_verification(floor=14, stage="theme_pack", action=card, verified=True)
    advisor.current_pack_name = route
    for floor in (13, 14):
        entry = advisor.on_extreme_battle_finished(floor=floor, summary={"outcome": "defeat"})
        assert entry["pack_name"] == (route if floor == 14 and matched else "")
    for label in (card, route):
        assert pick(fresh(), label) == (int(matched), False)
    advisor.on_extreme_battle_finished(floor=14, summary={"outcome": "victory"})
    assert pick(fresh()) == (0, False)


def test_confirmed_defeat_breaks_only_same_floor_and_archetype_ties(tmp_path, monkeypatch):
    memory = tmp_path / "memory.json"
    monkeypatch.setattr(MirrorExpertAdvisor, "record_stage", lambda *args, **kwargs: None)
    monkeypatch.setattr(MirrorExpertAdvisor, "_lookup_pack_base_danger", lambda *a: None)
    names = ["充满祝福的嘉年华", "新主题"]
    engine = SimpleNamespace(rank_theme_packs=lambda req: {
        "ranked": [{"index": i, "score": -43, "reason": "test"} for i in range(2)]
    })

    def new(archetype="bleed"):
        return MirrorExpertAdvisor(archetype=archetype, hard_mode=True, engine=engine, memory_path=memory)

    def choose(advisor, floor=11, weights=(0, 0)):
        return advisor.choose_theme_pack(floor, True, names, list(weights), 0)

    a = new()
    assert choose(a) == (0, False)
    a.record_action_verification(floor=11, stage="theme_pack", action=names[0], verified=False)
    missing = a.on_extreme_battle_finished(floor=11, summary={"outcome": "defeat"})
    assert not missing["pack_name"]
    assert choose(a) == (0, False)
    a.record_action_verification(floor=11, stage="theme_pack", action=names[0], verified=True)
    event = a.on_extreme_battle_finished(floor=11, summary={"outcome": "defeat"})
    assert event["pack_name"] == names[0]
    assert load_learned_memory(memory)["reflections"][-1]["pack"] == names[0]
    assert choose(new()) == (1, False)
    assert choose(new("burn")) == (0, False)
    assert choose(new(), floor=12) == (0, False)
    assert choose(new(), weights=(1, 0)) == (0, False)
    a.on_extreme_battle_finished(floor=11, summary={"outcome": "timeout"})
    assert choose(new()) == (1, False)
    a.on_extreme_battle_finished(floor=11, summary={"outcome": "victory"})
    assert choose(new()) == (0, False)


def test_pure_gift_ocr_includes_the_title_and_stops_before_the_refusal_button(monkeypatch):
    from tasks.mirror import mirror

    for scale in (0.5, 0.75, 1.0):
        monkeypatch.setattr(mirror.cfg, "set_win_size", int(1440 * scale))
        for x in (553, 1082, 1611):
            for shift in (-10, 0, 10):
                bounds = Mirror._gift_card_bbox((x * scale, (720 + shift) * scale), scale)
                assert bounds[0] == (x - 50) * scale and bounds[2] == (x + 450) * scale
                assert bounds[1] <= 300 * scale and 1040 * scale < bounds[3] < 1100 * scale
        trial = Mirror._gift_card_bbox((286 * scale, 591 * scale), scale)
        assert trial == tuple(n * scale for n in (236, 291, 736, 1411))


def test_gift_footer_and_description_never_become_owned_gifts(tmp_path: Path):
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=tmp_path / "memory.json")
    for label in ("拒绝饰品", "遭遇战奖励卡中的第一张变为"):
        assert Mirror._extract_trial_card_fields([label, "拒绝饰品"]) == ("", "", False)
        advisor.record_picked_trial(label, "", floor=1, has_trial=False)
        advisor.record_acquired_gift(label, source="resume")
    assert advisor.owned_gifts == []
    for name in ("撕裂的血囊", "锈蚀的美工刀", "烟霾与铁丝网", "魔鬼所享", "追忆吊坠", "明日的运势"):
        lines = ["获得E.G.O饰品", name, "遭遇战奖励卡中的第一张变为", "拒绝饰品"]
        assert Mirror._extract_trial_card_fields(lines) == (name, "", False)
        advisor.record_picked_trial(name, "", floor=1, has_trial=False)
    assert len(advisor.owned_gifts) == 6


def test_trial_card_and_gift_ledger_filter_ocr_descriptions(tmp_path: Path) -> None:
    assert Mirror._extract_trial_card_fields(
        ["回合开始时，随机对1名敌方", "单位造成首次对敌方单位造成", "使带有"]
    ) == ("", "", False)
    assert Mirror._extract_trial_card_fields(
        ["获得E.G.O饰品", "经费（不受通过战斗时获得经费", "若该技能为色欲技能"]
    ) == ("", "", False)
    assert Mirror._extract_trial_card_fields(
        ["获得E.G.O饰品", "朱红蛾群", "回合开始时，随机对1名敌方"]
    ) == ("朱红蛾群", "", False)

    advisor = MirrorExpertAdvisor(
        archetype="bleed",
        hard_mode=True,
        memory_path=tmp_path / "learned_memory.json",
    )
    advisor.record_picked_trial("回合开始时，随机对1名敌方", "", floor=2, has_trial=False)
    advisor.record_acquired_gift("使带有", source="shop")
    advisor.record_acquired_gift("曾加3级破裂强度并对其放", source="resume")
    advisor.record_acquired_gift("增加1级流血层数", source="shop")
    advisor.record_acquired_gift("经费（不受通过战斗时获得经费", source="event")
    advisor.record_picked_trial("染血铁钉", "追加的苦难\n攻击等级 +1", floor=1, has_trial=True)
    advisor.record_acquired_gift("由血而成之肉，由肉而成之血", source="shop")

    assert advisor.owned_gifts == ["染血铁钉", "由血而成之肉，由肉而成之血"]


def test_hud_starlight_ocr_rejects_letter_corrupted_tokens() -> None:
    assert Mirror._parse_hud_int("G40 ? X+") is None
    assert Mirror._parse_hud_int("O40") is None
    assert Mirror._parse_hud_int("64O") is None
    assert Mirror._parse_hud_int("640") == 640
    assert Mirror._parse_hud_int("本 640") == 640
    assert Mirror._parse_hud_int("1,250") == 1250
    assert Mirror._parse_hud_int("50%") is None


def _opening_page(monkeypatch, frames, system="poise"):
    import tasks.mirror.mirror as mirror_mod

    mirror = Mirror.__new__(Mirror)
    mirror.system = "bleed"
    mirror.opening_items = True
    mirror.opening_items_system = {"poise": 4, "bleed": 1, "slash": 7}[system]
    mirror.opening_items_select = 3
    mirror.observe_ego_gift = False
    mirror.observe_bbox = (0, 0, 10, 10)
    clicks = []
    pages = iter(frames)

    def capture():
        fake.page = next(pages)
        return fake.page

    def find(name, **kwargs):
        if kwargs.get("take_screenshot"):
            capture()
        page = fake.page
        if "feature_theme_pack" in name:
            return page == "pack"
        if "ego_gift_get_confirm" in name:
            return page == "received"
        if page not in {"initial", "ready", "pending", "loading", "partial", "drag", "unknown"}:
            return False
        if "activate_gift_search_off" in name:
            return (100, 300) if page != "unknown" else False
        if name.endswith(f"/{system}_gift_assets.png"):
            return (200, 400)
        if "slash_gift_1.png" in name:
            return (500, 500) if page == "drag" else False
        if "select_init_ego_gifts_confirm" in name:
            return False if page == "pending" else (940, 890)
        if page in {"ready", "partial", "pending", "unknown"} and f"select_init_gift/{system}_ego_gift_" in name:
            row = int(Path(name).stem[-1])
            if page != "partial" or row == 2 or row == 3 and kwargs.get("threshold") == 0.7:
                return (600, 240 + row * 160)
        return False

    def click(name, **kwargs):
        if not find(name, **kwargs):
            return False
        clicks.append(Path(name).stem)
        return True

    def click_pos(pos):
        clicks.append("observe" if pos[0] == 100 else f"{system}_ego_gift_{int((pos[1] - 240) / 160)}")

    fake = SimpleNamespace(take_screenshot=capture, find_element=find, click_element=click,
                           mouse_action_with_pos=click_pos,
                           mouse_to_blank=lambda **kw: None, sleep=lambda *_: None,
                           mouse_drag=lambda *a, **kw: clicks.append("drag"))
    monkeypatch.setattr(mirror_mod, "auto", fake)
    monkeypatch.setattr(mirror_mod, "cfg", SimpleNamespace(set_win_size=1080))
    monkeypatch.setattr(mirror_mod, "retry", lambda: True)
    return mirror, clicks


@pytest.mark.parametrize("system", ["poise", "bleed"])
@pytest.mark.parametrize("transition", [[], ["loading"], ["loading", "ready", "ready"]])
def test_starting_gifts_wait_for_the_requested_rows_and_submit_once(monkeypatch, system, transition):
    frames = ["initial", *transition, "ready", "pending", "ready", "ready", "received", "pack"]
    mirror, clicks = _opening_page(monkeypatch, frames, system)
    mirror.select_init_ego_gift()
    assert clicks == [
        f"{system}_gift_assets", *(f"{system}_ego_gift_{i}" for i in (2, 3, 1)),
        "select_init_ego_gifts_confirm_assets", "ego_gift_get_confirm_assets",
    ]


def test_starting_gifts_reuse_rows_and_keep_observation_and_fallback(monkeypatch):
    mirror, clicks = _opening_page(monkeypatch, ["unknown", "partial", "pending", "ready", "pack"])
    mirror.observe_ego_gift = True
    mirror.observe_ego_gift_selected = [1]
    mirror.select_init_ego_gift()
    assert clicks == [
        "poise_ego_gift_2", "poise_ego_gift_3", "poise_ego_gift_1", "observe", "select_init_ego_gifts_confirm_assets",
    ]


def test_starting_gifts_retry_a_missed_tab_but_never_select_unverified_rows(monkeypatch):
    mirror, clicks = _opening_page(monkeypatch, ["initial", "loading", "initial", "ready", "ready", "pack"])
    mirror.select_init_ego_gift()
    assert clicks == [
        "poise_gift_assets", "poise_gift_assets", "poise_ego_gift_2", "poise_ego_gift_3",
        "poise_ego_gift_1", "select_init_ego_gifts_confirm_assets",
    ]


def test_starting_gifts_honor_stop_on_unrecognized_panel(monkeypatch):
    import tasks.mirror.mirror as mirror_mod

    mirror, clicks = _opening_page(monkeypatch, ["unknown", "ready"])
    monkeypatch.setattr(mirror_mod, "retry", lambda: False)
    assert mirror.select_init_ego_gift() is False
    assert not clicks


@pytest.mark.parametrize("wanted,shown,rows,accept", [
    ("poise", "poise", (1, 2, 3), True),
    ("bleed", "bleed", (1, 2, 3), True),
    ("bleed", "sinking", (1, 2, 3), False),
    ("poise", "poise", (2,), False),
    ("poise", "poise", (3, 2, 1), False),
])
def test_starting_gift_templates_cannot_reuse_an_icon_or_another_system(monkeypatch, wanted, shown, rows, accept):
    import cv2

    import tasks.mirror.mirror as mirror_mod
    from utils.image_utils import ImageUtils

    root = Path(__file__).resolve().parents[1] / "assets/images/default/share/mirror/road_to_mir/select_init_gift"

    def icon(system, row):
        return cv2.imread(str(root / f"{system}_ego_gift_{row}.png"), cv2.IMREAD_GRAYSCALE)

    panel = np.zeros((860, 400), dtype=np.uint8)
    for index, row in enumerate(rows):
        src = icon(shown, row)
        y = 100 + index * 212
        panel[y:y + src.shape[0], 80:80 + src.shape[1]] = src

    def find(row, threshold=0.8):
        if not isinstance(row, int):
            return (600, 840)
        center, score = ImageUtils.match_template(panel, icon(wanted, row), None)
        return center if score >= threshold else None

    monkeypatch.setattr(mirror_mod, "cfg", SimpleNamespace(set_win_size=1440))
    monkeypatch.setattr(mirror_mod, "auto", SimpleNamespace(find_element=find))
    hits = Mirror._initial_gift_positions([(i, i) for i in (2, 3, 1)])
    assert bool(hits) is accept
    if accept:
        assert hits[1][1] < hits[2][1] < hits[3][1]


@pytest.mark.parametrize("page", [None, "drag", "ready"])
def test_starting_gifts_cannot_bypass_the_retry_limit(monkeypatch, page):
    from tasks.mirror.mirror import cannotOperateGameError

    mirror, clicks = _opening_page(monkeypatch, [page] * 30, "slash" if page == "drag" else "poise")
    with pytest.raises(cannotOperateGameError):
        mirror.select_init_ego_gift()
    assert clicks.count("select_init_ego_gifts_confirm_assets") == (1 if page == "ready" else 0)
    if page != "ready":
        assert set(clicks) <= {"drag"}


@pytest.mark.parametrize("text,expected", [
    ("获得E.G.O饰品\n技能命中时施加出血", 0),
    ("获得E.G.O饰品\n命中施加出血\n追加的苦难\n敌方等级增加\n+1\n防御等级+3", 0),
    ("获得E.G.O饰品\n无\n追加的苦难\n敌方等级增加\n+2\n体力上限+5%", 12),
    ("体力上限+5%", 12),
    ("获得 E.G.O 饰品\n出血\n追加的苦\n敌方等级增加\n+1\n体力上限+2.5%", 12),
    ("获得E.G.O饰品\n出血\n追加的苦\n体力上限+2.5%", 0),
])
def test_learned_trial_penalty_excludes_gift_description(tmp_path, text, expected):
    watchdog = SelfAuditWatchdog(memory_path=tmp_path / "memory.json")
    watchdog.memory["trial_keyword_overrides"] = {"出血": 36, "体力上限": 12}
    assert watchdog.extra_trial_penalty(text) == expected
