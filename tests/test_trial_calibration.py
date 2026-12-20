"""Calibrate older keyword memory on recorded dual-system offers without touching the live policy."""
from copy import deepcopy

import pytest

from module.expert.mirror_advisor import MirrorExpertAdvisor

HEADER = "追加的苦难\n敌方等级增加\n"
F2 = [
    ("倒错症", "+1\n生长I\n体力上限+10%"),
    ("采血包", "+1\n攻击等级强化\n攻击等级+2"),
    ("便携式电源插座", "+2\n强韧I\n防御等级+1，体力上限\n+7.5%"),
    ("生存的里程标", "+2\n强韧川I\n防御等级+2，体力上限\n+5%"),
]
MEMORY = {"攻击等级": 46, "体力上限": 45, "防御等级": 30, "基础威力": 24, "拼点威力": 30}


def select(tmp_path, board=F2, memory=None, floor=2):
    adv = MirrorExpertAdvisor("charge", True, memory_path=tmp_path / "memory")
    adv.secondary_archetype = "tremor"
    adv.watchdog.memory["trial_keyword_overrides"] = dict(memory or MEMORY)
    adv.owned_gifts = ["倒错症", "便携式电源插座", "偏见"]
    seen = []
    adv.record_stage = lambda stage, metadata, screenshot: seen.append(metadata)
    before = deepcopy((adv.trial_ledger, adv.owned_gifts, adv.watchdog.memory["trial_keyword_overrides"]))
    picked = adv.choose_trial_gift_order(floor, [dict(gift_name=k, trial_text=HEADER + v) for k, v in board], 2)
    assert before == (adv.trial_ledger, adv.owned_gifts, adv.watchdog.memory["trial_keyword_overrides"])
    return picked, {r["index"]: r for r in seen[0]["result"]["ranked"]}


def test_old_tank_memory_cannot_buy_enemy_attack(tmp_path):
    picked, ranks = select(tmp_path)
    assert 1 not in picked and 3 in picked
    assert ranks[3]["memory_raw"] == 75
    assert 0 < ranks[3]["memory_applied"] <= 1
    assert ranks[1]["memory_applied"] > ranks[3]["memory_applied"]


def test_noir_prefers_offense_two_over_base_or_clash_one_at_same_level(tmp_path):
    board = [("偏见", "+1\n攻击等级+2，体力上限+7.5%"), ("鲜血装饰", "+1\n拼点威力+1，体力上限+7.5%"),
             ("明日的运势", "+1\n基础威力+1，体力上限+2.5%"), ("膏血", "+2\n体力上限+15%")]
    picked, _ = select(tmp_path, board, floor=3)
    assert set(picked) == {0, 3}


@pytest.mark.parametrize("old", [60, 500, "nan", "bad", -40, "inf"])
def test_memory_cannot_erase_a_compounding_coin_cost(tmp_path, old):
    cards = [(f"未知{i}", "+2\n" + v) for i, v in enumerate(("硬币威力+1", "硬币威力+1", "体力上限+160%"))]
    _, ranked = select(tmp_path, cards, {"体力上限": old}, 8)
    assert 0 <= ranked[2].get("memory_applied", 0) <= 6
    assert ranked[2]["net_score"] > -100


def test_emergency_audit_runs_before_memory(tmp_path, monkeypatch):
    from module.expert import ExpertEngine
    monkeypatch.setattr(ExpertEngine, "score_trial_choices", lambda *a: dict(ranked=[
        dict(index=0, threat_penalty=0, net_score=35), dict(index=1, threat_penalty=1, net_score=3),
        dict(index=2, threat_penalty=1, net_score=4)]))
    picked, ranked = select(tmp_path, [("甲", "+2\n破坏力"), ("乙", "+1\n体力上限+5%"), ("丙", "+1\n防御等级+1")],
                            {"破坏力": 3}, 12)
    assert 0 not in picked
    assert ranked[0]["threat_penalty"] >= 95


def test_level_cost_requires_a_complete_unambiguous_board(tmp_path):
    _, ranked = select(tmp_path)
    assert [ranked[n]["level_cost"] for n in range(4)] == [0, 0, 3, 3]
    for missing in ("+3", "+?", "+1\n追加的苦难\n敌方等级增加\n+1"):
        _, uncertain = select(tmp_path, [("甲", missing), *F2[1:]])
        assert not any(i.get("level_cost") for i in uncertain.values())


def test_close_seventh_floor_pair_must_not_pay_for_a_new_gift_with_coin_power(tmp_path):
    adv = MirrorExpertAdvisor("charge", True, memory_path=tmp_path / "memory")
    adv.secondary_archetype = "tremor"
    adv.watchdog.memory["trial_keyword_overrides"] = {**MEMORY, "硬币威力": 20}
    adv.trial_ledger["offense_level"] = 7
    adv.record_stage = lambda *a, **kw: None
    rows = [
        ("融化的眼球", "+2\n破坏力IV\n加算硬币威力+1，减算硬币威力-1，造成的伤害+7.5%"),
        ("熄灭的提灯", "+1\n最终威力强化IV\n最终威力+1，攻击等级+2，体力上限+17.5%，造成的伤害+7.5%"),
        ("烟霾与铁丝网", "+2\n肉体强化VII\n攻击等级+5，防御等级+2，体力上限+15%，造成的伤害+7.5%"),
        ("特别合约", "+2\n强韧VII\n攻击等级+2，防御等级+6，体力上限+20%，造成的伤害+7.5%"),
    ]
    cards = [dict(gift_name=k, trial_text=("已持有\n" if i in (1, 2) else "") + f"获得E.G.O饰品\n{k}\n" + HEADER + v)
             for i, (k, v) in enumerate(rows)]
    assert set(adv.choose_trial_gift_order(7, cards, 2)) == {2, 3}
