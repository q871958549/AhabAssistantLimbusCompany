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


@pytest.mark.parametrize("fault", [
    "ok", "different_pair", "one", "twice", "missing", "unknown", "foreign", "farm", "hollow",
    "free", "reset", "changed_page", "duplicate_pair", "unconfirmed", "clipped",
])
def test_enemy_levels_count_confirmations_on_one_page_only(tmp_path, fault):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    a = MirrorExpertAdvisor("charge", True, memory_path=tmp_path/"memory")
    a.secondary_archetype = "tremor"
    a.noir_push = True
    a.dual_farm = fault == "farm"
    a.hollow_farm = fault == "hollow"
    a.decision_ledger = DecisionLedger(tmp_path)
    a.record_stage = lambda *args, **kw: None
    cards = [dict(gift_name=k, trial_text=HEADER + v) for k, v in F2]
    if fault == "missing":
        cards[0]["trial_text"] = "攻击等级+2"
    if fault == "unknown":
        cards[0]["trial_text"] = HEADER + "+3"
    if fault == "clipped":
        cards[0]["trial_text"] = "追加的苦\n敌方等级增加\n+2\n锐利VI\n攻击等级+5，体力上限\n+10%，造成的伤害+5%"
    a.choose_trial_gift_order(2, cards, 1 if fault=="free" else 2)
    assert not compact_decisions(tmp_path)
    if fault == "reset":
        a.reset()
    for idx in ([0, 2, 0, 2] if fault == "duplicate_pair" else [0, 0] if fault == "twice" else
                [0] if fault == "one" else [1, 0] if fault == "different_pair" else [0, 2]):
        if fault == "changed_page" and idx == 2:
            a.choose_trial_gift_order(2, cards, 2)
        a.record_picked_trial(**cards[idx], floor=3 if fault == "foreign" else 2,
                              has_trial=not (fault=="unconfirmed" or (fault=="clipped" and idx==0)))
    rows = compact_decisions(tmp_path)
    expected = {"ok": [1, 2], "different_pair": [1, 1], "clipped": [2, 2], "duplicate_pair": []}.get(fault)
    assert (rows[0].get("enemy_levels") if rows else None) == expected
    assert "enemy_level" not in a.trial_ledger


@pytest.mark.parametrize("fault", ["ok", "signed", "ambiguous", "stale", "missing", "wrong", "extra", "duplicate"])
def test_enemy_levels_replay_requires_unique_pair_on_every_floor(fault):
    from scripts.ops.trial_replay import verified_levels

    rows = []
    ledger = dict(offense_level=0, defense_level=0, damage_taken_pct=0)
    cards = [dict(index=i, trial_text=HEADER+s) for i,s in enumerate([
        "+1\nfoo\n攻击等级+1", "+2\nbar\n防御等级+2", "+2\nother\n受到的伤害-5%", "+1\nname\n攻击等级+4"])]
    table = [("offense_level", 1), ("defense_level", 2), ("damage_taken_pct",-5), ("offense_level", 4)]
    class Parser:
        def parse_trial_effects(self, text):
            key, value = next(table[c["index"]] for c in cards if c["trial_text"] == text)
            return [dict(kind=key, value=value)]
    for f in range(1,15):
        row = dict(floor=f, archetype="charge", secondary_archetype="tremor", hollow_farm=False,
                   ledger=dict(ledger), choices=deepcopy(cards))
        rows.append(dict(request=row, pick_count=2))
        ledger["offense_level"] += 1
        ledger["damage_taken_pct"] -= 5
    if fault == "ambiguous":
        table[3] = table[0]
    if fault == "signed":
        ledger["damage_taken_pct"] = 0
    if fault == "stale":
        rows[7]["request"]["ledger"]["offense_level"] = 8
    if fault == "missing":
        del rows[2]
    if fault == "wrong":
        rows[6]["request"]["archetype"] = "bleed"
    if fault == "extra":
        rows.append(rows[-1])
    if fault == "duplicate":
        rows[1]["request"]["floor"] = 1
    assert verified_levels(Parser(), rows, ledger) == (42 if fault=="ok" else None)


@pytest.mark.parametrize("fault", ["ok", "bool", "float", "invalid", "duplicate", "incomplete", "missing",
                                   "missing_level", "farm", "repeated", "bad_history"])
def test_enemy_levels_report_only_complete_distinct_pairs(tmp_path, fault):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from scripts.ops.mirror_report import analyze
    from scripts.ops.trial_replay import final_enemy_level

    summary = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge","tremor"],
                   max_floor=15, start_floor=0, outcome="completed")
    d = DecisionLedger(tmp_path)
    for f in range(1, 15):
        if f == 6 and fault == "missing":
            continue
        levels = [1,2]
        if f == 5:
            levels = {"bool": [True, 2], "float": [1., 2], "invalid": [0, 2], "incomplete": [1],
                      "missing_level": None}.get(fault, levels)
        d.record(f, "trial_levels", levels=levels)
    if fault == "repeated":
        d.record(5, "trial_levels", levels=[1, 2])
    if fault == "farm":
        summary["mode"] = "farm_hard"
    rows = compact_decisions(tmp_path, all_floors=True)
    if fault == "duplicate":
        rows.append(rows[0])
    if fault == "bad_history":
        rows[2]["enemy_levels"] = [1, 8]
    r = analyze(summary, rows)
    assert r.get("enemy_level_bonus") == (42 if fault=="ok" else None)
    assert any("敌方等级 +42" in note for note in r["review"]) is (fault=="ok")
    if fault != "farm":
        assert final_enemy_level(tmp_path, summary, rows) == (42 if fault=="ok" else None)
