"""Trial memory follows the signed enemy modifier, never the gift above it."""
from copy import deepcopy

import pytest

from module.expert import ExpertEngine
from module.expert.mirror_advisor import MirrorExpertAdvisor
from module.expert.self_audit import SelfAuditWatchdog

WEIGHTS = {"造成伤害": 60, "受到伤害": 50}
TITLE = "获得E.G.O饰品\n生存的里程标\n通过阶层头目时，额外获得经费\n追加的苦难\n敌方等级增加\n+1\n"
HARDY = "顽强Ⅱ\n受到的伤害-25%，造成\n的伤害+25%"


@pytest.mark.parametrize("text,expected", [
    (TITLE + HARDY, 110),
    (TITLE + "受到的伤害-7.5%，造成的伤害+7.5%", 110),
    (TITLE + "受到伤害-7.5%，造成伤害+7.5%", 110),
    (TITLE + "受到的伤害-25%，造\n成的伤害+25%", 110),
    (TITLE + "造成的伤害\n+7.5%", 60),
    (TITLE + "受到的伤害-25%", 50),
    (TITLE + "造成的伤害+25%，造成的伤害+25%", 60),
    (TITLE + "受到的伤害+25%，造成的伤害-25%", 0),
    (TITLE + "受到伤害+25%，造成伤害-25%", 0),
    (TITLE + "造成的伤害+0%，受到的伤害-0%", 0),
    (TITLE + "造成的伤害\n00000000", 0),
    (TITLE + "造成的伤害\n选择 0/2", 0),
    ("获得E.G.O饰品\n新道具\n造成的伤害+25%\n追加的苦难\n防御等级+2", 0),
    ("获得E.G.O饰品\n新道具\n受到的伤害-25%，造成的伤害+25%", 0),
    (TITLE + "强化\n体力上限+7.5%", 0),
])
def test_trial_memory_signed_effects(tmp_path, text, expected):
    watch = SelfAuditWatchdog(hard_mode=True, memory_path=tmp_path / "memo")
    watch.memory["trial_keyword_overrides"] = dict(WEIGHTS)
    data = ExpertEngine().parse_trial_effects(text)
    raw, applied = watch.calibrated_trial_penalty(text, 13.25, effects=data)
    assert raw == expected
    assert applied == pytest.approx(2.65 if raw else 0)
    assert watch.memory["trial_keyword_overrides"] == WEIGHTS


@pytest.mark.parametrize("effects", [None, [], [{"kind": "damage_taken_pct", "value": 25}],
                                   [{"kind": "damage_dealt_pct", "value": -25}],
                                   [{"kind": "damage_dealt_pct", "value": 2.5}],
                                   [{"kind": "damage_dealt_pct", "value": float("nan")}],
                                   [{"kind": "damage_dealt_pct", "value": True}]])
def test_trial_memory_rejects_missing_or_conflicting_parse(tmp_path, effects):
    watch = SelfAuditWatchdog(hard_mode=True, memory_path=tmp_path / "memo")
    watch.memory["trial_keyword_overrides"] = dict(WEIGHTS)
    assert watch.calibrated_trial_penalty(TITLE + HARDY, 13.25, effects=effects) == (0, 0)
    assert watch.extra_trial_penalty(TITLE + HARDY) == 0


@pytest.mark.parametrize("case", [
    "current", "after_trap_fix", "farm", "red", "disabled", "bad_parse", "no_memory", "power",
])
def test_trial_memory_replays_both_choices_without_rewriting_the_ledger(monkeypatch, tmp_path, case):
    engine = ExpertEngine()
    adv = MirrorExpertAdvisor("bleed" if case == "red" else "charge", case != "disabled",
                              engine=engine, memory_path=tmp_path / "memo")
    adv.secondary_archetype = "charge" if case == "red" else "tremor"
    adv.dual_farm = case == "farm"
    adv.noir_push = not adv.dual_farm and case != "red"
    adv.watchdog.memory["trial_keyword_overrides"] = {} if case == "no_memory" else {
        **WEIGHTS, "攻击等级": 60, "防御等级": 60, "体力上限": 60,
    }
    adv.trial_ledger.update(final_power=1, offense_level=1, defense_level=3, max_hp_pct=37.5)
    if case == "after_trap_fix":
        adv.trial_ledger.update(final_power=0, offense_level=3, max_hp_pct=40)
    board = [
        ("高弹性钢鞋", 1, "肉体强化II\n攻击等级+2，防御等级\n+3，体力上限+10%"),
        ("生存的里程标", 1, HARDY),
        ("蓝色芝宝牌打火机", 1, "肉体强化III\n攻击等级+3，防御等级\n+2，体力上限+10%"),
        ("咖啡与纸鹤", 2, "生长IV\n体力上限+30%"),
    ]
    if case == "power":
        board[2] = ("蓝色芝宝牌打火机", 1, "加算硬币威力+2，减算硬币威力-2")
    cards = [dict(gift_name=name, gift_tier=2,
                  trial_text=("已持有\n" if i == 0 else "") + TITLE.replace("生存的里程标", name).replace(
                      "+1", f"+{level}") + text) for i, (name, level, text) in enumerate(board)]
    readings = []
    parse = engine.parse_trial_effects

    def tracked(text):
        readings.append(text)
        if case == "bad_parse" and "生存的里程标" in text:
            raise RuntimeError("unavailable")
        return parse(text)

    monkeypatch.setattr(engine, "parse_trial_effects", tracked)
    records = []
    adv.record_stage = lambda stage, data, **kw: records.append(data)
    before = deepcopy((adv.trial_ledger, adv.owned_gifts, adv.watchdog.memory["trial_keyword_overrides"]))
    order = adv.choose_trial_gift_order(4, cards, pick_count=2)
    assert before == (adv.trial_ledger, adv.owned_gifts, adv.watchdog.memory["trial_keyword_overrides"])
    result = records[0]["result"]
    offer = next(item for item in result["ranked"] if item["index"] == 1)
    if case in ("disabled", "no_memory", "bad_parse"):
        assert not offer.get("memory_applied")
    else:
        assert offer["memory_raw"] == 110
        assert offer["memory_applied"] == pytest.approx(2.65)
    assert len(readings) <= 4
    if case in ("current", "after_trap_fix"):
        assert order == [3, 2]
        assert max(q[-1] for q in result["exposure_costs"]) <= 12
    if case == "power":
        assert 2 not in order
    if case == "farm":
        # The farm prices bulk as well, but cannot buy a shorter fight
        # by stacking another three offense levels on this board.
        costs = {(i, j): cost for i, j, cost in result["exposure_costs"]}
        assert len(costs) == 6 and costs[1, 3] == 12 and costs[2, 3] == 0
        assert order == [3, 1] and result["farm_pressure_guard"] == 5
        assert result["pair_net_score"] == pytest.approx(
            sum(row["net_score"] for row in result["ranked"][:2]) - costs[1, 3]
        )


def test_trial_damage_memory_caps_and_ignores_invalid_hints(tmp_path):
    watch = SelfAuditWatchdog(hard_mode=True, memory_path=tmp_path / "memo")
    text = TITLE + HARDY
    parsed = ExpertEngine().parse_trial_effects(text)
    watch.memory["trial_keyword_overrides"] = {"造成伤害": 500, "受到伤害": 80}
    assert watch.calibrated_trial_penalty(text, 70, effects=parsed) == (580, 6)
    assert watch.calibrated_trial_penalty(text, 0, effects=parsed) == (580, 0)
    watch.memory["trial_keyword_overrides"] = {"造成伤害": -3, "受到伤害": float("inf"), None: 18}
    assert watch.calibrated_trial_penalty(text, 70, effects=parsed) == (0, 0)
