"""Off-system passives do not buy a permanent enemy power increase for the managed Noir seven."""
import json

import pytest

from module.expert import DEFAULT_KB_PATH, ExpertEngine
from module.expert.mirror_advisor import MirrorExpertAdvisor


def _board():
    return [
        dict(gift_name=gift, gift_tier=2, trial_text=f"{header}获得E.G.O饰品\n{gift}\n追加的苦难\n敌方等级增加\n+1\n{effect}")
        for gift, header, effect in [
            ("古木陷阱", "", "最终威力增幅\n最终威力+1，体力上限\n+5%"),
            ("巫毒娃娃", "", "生长川\n体力上限+15%"),
            ("蓝色芝宝牌打火机", "", "拼点威力增幅\n拼点威力+1，体力上限\n+7.5%"),
            ("贪婪之锤", "已持有\n", "锐利川\n攻击等级+2，体力上限\n+7.5%"),
        ]
    ]


@pytest.mark.parametrize("case", [
    "push", "unmanaged", "pair", "red", "other", "farm", "hollow", "not_hard", "no_trial", "owned",
    "attack", "upgrade", "maxed", "matching_label_only", "matching_id_only", "no_secondary", "no_keyword",
])
def test_conditional_sinking_gift_under_noir_pressure(tmp_path, case):
    data = json.loads(DEFAULT_KB_PATH.read_text())
    trap = next(v for v in data["gifts"] if v["id"] == 9122)
    cards = _board()
    if case == "matching_label_only":
        trap["id"] = 1099122
    if case == "matching_id_only":
        trap["name"] = cards[0]["gift_name"] = "未知饰品"
    if case == "no_keyword":
        trap["archetype"] = "universal"
    if case in ("upgrade", "maxed"):
        cards[0]["gift_name"] += "+" if case == "upgrade" else "++"
    if case == "no_trial":
        cards[0]["trial_text"] = "获得E.G.O饰品\n古木陷阱"
    if case == "attack":
        cards[0]["trial_text"] = "追加的苦难\n敌方等级增加\n+1\n攻击等级强化\n攻击等级+2"
    engine = ExpertEngine(kb_json=json.dumps(data, ensure_ascii=False))
    adv = MirrorExpertAdvisor(archetype={"red": "bleed", "other": "sinking"}.get(case, "charge"),
                              hard_mode=case != "not_hard", engine=engine, memory_path=tmp_path / "memo")
    adv.secondary_archetype = {"red": "charge", "no_secondary": None}.get(case, "tremor")
    if case != "unmanaged":
        adv.noir_push = True
    adv.dual_farm = case == "farm"
    adv.hollow_farm = case == "hollow"
    adv.trial_ledger.update(offense_level=1, defense_level=3, max_hp_pct=17.5)
    adv.owned_gifts = ["古木陷阱+"] if case == "owned" else []
    records = []
    adv.record_stage = lambda stage, decision, **kw: records.append(decision)
    picks = adv.choose_trial_gift_order(3, cards, pick_count=2)
    req = records[0]["request"]
    if case == "pair":
        assert picks == [1, 3]
    prior = dict(req)
    prior.pop("noir_push", None)
    before = {v["index"]: v for v in engine.score_trial_choices(prior)["ranked"]}
    after = {v["index"]: v for v in engine.score_trial_choices(req)["ranked"]}
    assert all(before[i] == after[i] for i in (1, 2, 3))
    assert before[0]["threat_penalty"] == after[0]["threat_penalty"]
    if case in ("push", "pair", "owned", "attack", "upgrade", "maxed"):
        assert before[0]["gift_value"] == pytest.approx(17.1 if case == "owned" else 38.)
        assert after[0]["gift_value"] == pytest.approx(7.2 if case == "owned" else 16.)
        assert "沉沦" in after[0]["reason"]
    else:
        assert before == after
