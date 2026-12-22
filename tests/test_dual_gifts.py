"""Exercise the deployed knowledge and native planner, including shop handoffs."""
from __future__ import annotations

import json

import pytest

from module.expert import DEFAULT_KB_PATH, ExpertEngine
from module.expert.knowledge_sync import _CURATED_RECIPES, build_knowledge_base

MIST = ["烟霾与铁丝网", "锈蚀的笼头", "虔诚"]
T1 = ["护腕", "1B型八角螺栓", "物理屏蔽力场"]
T5 = ["简历", "避雷针", "绝缘子"]
INSULATOR = ["不间断电源装置", "微型电线杆"]
DEVOTION = ["被扣留的颂歌", "蜜拉卡"]


def test_localized_gift_catalogue_and_regeneration_agree(tmp_path):
    kb = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))
    by_id = {g["id"]: g for g in kb["gifts"]}
    ids = [9042, 9089, 9161, 9069, 9182, 9099, 9106, 9159, 9090, 9100, 9062, 9072, 9183, 9132, 9181, 9184]
    assert [by_id[i]["name"] for i in ids] == MIST + T1 + DEVOTION + ["血雾", "第一类永动机"] + T5 + INSULATOR + ["第五类永动机"]
    recipes = {r["result_name"]: r for r in kb["recipes"]}
    for name, ingredients in (("血雾", MIST), ("虔诚", DEVOTION), ("第一类永动机", T1),
                              ("绝缘子", INSULATOR), ("第五类永动机", T5)):
        assert recipes[name]["ingredients"] == ingredients
        assert by_id[recipes[name]["result_id"]]["name"] == name
        assert dict(next(x for x in _CURATED_RECIPES if x["result_name"] == name),
                    result_id=recipes[name]["result_id"]) == recipes[name]
    (tmp_path / "EGOgift_MirrorDungeon.json").write_text(json.dumps({"dataList": [
        {"id": i, "name": by_id[i]["name"], "desc": by_id[i]["summary"]} for i in ids
    ]}))
    generated = {g["id"]: g for g in build_knowledge_base(tmp_path)["gifts"]}
    for gifts in (by_id, generated):
        assert [gifts[i]["tier"] for i in (9069, 9182, 9099, 9100)] == [1, 2, 3, 4]
        assert all(gifts[i]["archetype"] == "charge" for i in (9069, 9182, 9099, 9100))
        assert [(gifts[i]["tier"], gifts[i]["price"]) for i in (9132, 9181, 9183, 9184)] == [
            (1, 156), (2, 205), (3, 254), (4, 410)]
        assert not any(gifts[i]["enhanceable"] for i in (9100, 9181, 9183, 9184))


def test_mirror_tiers_survive_localization_and_upgrades_without_repricing_other_ids(tmp_path):
    from module.expert.knowledge_sync import _core_metadata

    catalog = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))["gifts"]
    expected = {
        1: {9003, 9008, 9017, 9049, 9062, 9069, 9074, 9089, 9106, 9112, 9138},
        2: {9043, 9051, 9057, 9134, 9145, 9159, 9182, 9185, 9415},
        3: {9011, 9042, 9048, 9068, 9072, 9099, 9109, 9160, 9161, 9705},
        4: {9050, 9075, 9090, 9100, 9162, 9200},
    }
    tiers = {i: tier for tier, ids in expected.items() for i in ids}
    rows = [g for g in catalog if g["id"] % 10000 in tiers and g["id"] < 30000]
    assert {g["id"] for g in rows if g["id"] < 10000} == set(tiers)
    (tmp_path / "EGOgift_MirrorDungeon.json").write_text(json.dumps({"dataList": [
        dict(id=g["id"], name=g["name"], desc=g["summary"]) for g in rows]}))
    regenerated = build_knowledge_base(tmp_path)["gifts"]
    assert len(regenerated) == len(rows)
    for group in (rows, regenerated):
        assert all(g["tier"] == tiers[g["id"] % 10000] for g in group)
        prices = {g["id"]: g["price"] for g in group}
        assert (prices[9182], prices[9043], prices[9200]) == (198, 195, 407)
        assert prices[9050] == prices[19050] == prices[29050]
    for entry in (dict(id=9050, name="其他饰品"), dict(id=9900, name="红染棉花"),
                  dict(id=39050, name="红染棉花"), dict(id=9706, name="锐利的针与线")):
        _core_metadata(entry)
        assert "tier" not in entry and "price" not in entry


def plan(owned, offers=(), **overrides):
    req = dict(floor=3, cost=500, archetype="bleed", secondary_archetype="charge", owned_gifts=owned,
               shop_items=[dict(slot=i, name=n, price=180, tier=2) for i, n in enumerate(offers)])
    return ExpertEngine().plan_shop(req | overrides)["actions"]


def targets(actions):
    return [a["target_name"] for a in actions if a["action"] == "synthesize"]


@pytest.mark.parametrize("owned", [
    ["红染棉花", "烟霾与铁丝网"], MIST[:2], MIST[:2]+["虔"], T1[:2], T1[:2]+["力场"],
    MIST[:2]+["蜜拉卡"], T5[:2], T5[:2] + ["绝缘"], INSULATOR[:1] + T5[:2],
])
def test_missing_or_partial_materials_do_not_unlock_recipes(owned):
    assert not targets(plan(owned))


def test_both_cores_can_be_planned_with_an_intermediate_and_no_duplicate_spend():
    result = plan(MIST[:2] + DEVOTION[:1] + T1[:2], [DEVOTION[1], T1[2]])
    assert set(targets(result)) == {"虔诚", "血雾", "第一类永动机"}
    assert targets(result).index("虔诚") < targets(result).index("血雾")
    assert sum(a["price"] for a in result if a["action"] == "buy") == 360
    assert not targets(plan(T1, secondary_archetype=None))
    assert not targets(plan([*T1, "第一类永动机", *MIST, "血雾"]))
    assert targets(plan(["护腕++", *T1[1:]])) == ["第一类永动机"]


def test_t5_has_an_independent_path_and_consumed_materials_are_not_requested_twice():
    assert targets(plan(T5)) == ["第五类永动机"]
    assert targets(plan(T5 + INSULATOR)) == ["第五类永动机"]
    assert targets(plan(T5[:2] + INSULATOR)) == ["绝缘子", "第五类永动机"]
    assert not targets(plan(T5, secondary_archetype=None))
    assert not targets(plan(["第五类永动机", *INSULATOR, *T5]))
    assert not targets(plan(["血雾", *DEVOTION]))
    assert targets(plan([*T1, *T5])) == ["第一类永动机", "第五类永动机"]
    actions = plan([*T5[:2], "不间断电源装置+"], [*INSULATOR, "微型电线杆++"])
    assert [a["name"] for a in actions if a["action"] == "buy"] == ["微型电线杆"]
    assert targets(actions) == ["绝缘子", "第五类永动机"]
    assert not [a for a in plan(T5[:2]+INSULATOR, INSULATOR) if a["action"] == "buy"]
    assert not [a for a in plan(T5, floor=9) if a["action"] == "enhance"]


def test_auxiliary_charge_route_does_not_displace_primary_or_reward_a_finished_recipe():
    from module.expert.gift_routes import core_progress, keyword_order, refresh_order

    almost = T5[:2] + INSULATOR[:1]
    view = core_progress(almost, include_alternative=True)
    assert view["第五类永动机"] == dict(seen=False, unseen=["微型电线杆"])
    assert view["第一类永动机"]["unseen"] == T1
    assert keyword_order(almost) == refresh_order(almost, 3, "charge") == ("charge", "bleed")
    assert keyword_order(almost + MIST[:2] + DEVOTION[:1]) == ("bleed", "charge")
    assert keyword_order(almost + T1) == ("bleed", "charge")
    assert keyword_order(almost + ["第一类永动机"]) == ("bleed", "charge")
    assert core_progress(T5, include_alternative=True)["第五类永动机"] == dict(seen=False, unseen=[])
    req = dict(floor=8, archetype="bleed", secondary_archetype="charge", owned_gifts=almost,
               choices=[dict(index=0, gift_name="微型电线杆", gift_tier=2)])
    engine = ExpertEngine()
    assert "缺口" in str(engine.score_trial_choices(req)["ranked"])
    for owned in (["第五类永动机"], ["绝缘子+"]):
        assert "缺口" not in str(engine.score_trial_choices(dict(req, owned_gifts=owned))["ranked"])
    req["choices"][0]["trial_text"] = "追加的苦难\n基础威力+2"
    assert "缺口" not in str(engine.score_trial_choices(req)["ranked"])


def test_charging_gap_wins_without_overriding_trial_risk():
    req = dict(floor=12, archetype="bleed", secondary_archetype="charge", owned_gifts=T1[:2], choices=[
        dict(index=0, gift_name="夜视镜", gift_tier=2),
        dict(index=1, gift_name=T1[2], gift_tier=2),
    ])
    engine = ExpertEngine()
    result = engine.score_trial_choices(req)
    assert result["recommended_index"] == 1 and "缺口" in result["ranked"][0]["reason"]
    assert "缺口" not in str(engine.score_trial_choices(dict(req, owned_gifts=["第一类永动机"]))["ranked"])
    other = engine.score_trial_choices(dict(req, secondary_archetype=None))
    assert result["ranked"][0]["gift_value"] > other["ranked"][0]["gift_value"]
    req["choices"][1]["trial_text"] = "硬币威力 +3，最终威力 +4，攻击等级 +10"
    assert engine.score_trial_choices(req)["recommended_index"] == 0


@pytest.mark.parametrize("effect", [
    "加算硬币威力+1，减算硬币威力-1", "最终威力+1", "拼点威力+1", "基础威力+1",
    "不可破坏硬币", "复活",
])
@pytest.mark.parametrize("gift,team", [
    ("物理屏蔽力场", "bleed"), ("锈蚀的笼头", "bleed"), ("盛情款待", "poise"),
])
def test_no_route_bonus_when_the_trial_strengthens_enemy_power(effect, gift, team):
    choices = [dict(index=0, gift_name="红染棉花", gift_tier=2),
               dict(index=1, gift_name=gift, gift_tier=2, trial_text="追加的苦难\n" + effect)]
    req = dict(floor=6, archetype=team, choices=choices, hollow_farm=team == "poise",
               secondary_archetype="charge" if team == "bleed" else None)
    result = ExpertEngine().score_trial_choices(req)
    risk = next(r for r in result["ranked"] if r["index"] == 1)
    assert risk["threat_penalty"] > 0
    assert not any(tag in risk["reason"] for tag in ["缺口", "第二体系", "空洞凶弹"])
    if effect.startswith("加算"):
        assert result["recommended_index"] == 0


def test_charge_recipe_bonus_requires_a_named_offer_and_is_not_a_health_discount():
    engine = ExpertEngine()
    req = dict(floor=10, hard_mode=True, archetype="bleed", secondary_archetype="charge",
               owned_gifts=T1[:2], candidates=[dict(index=i, name="相同主题", reward_gifts=[g])
                                             for i, g in enumerate(("护腕", "力场", T1[2]))])
    ranked = engine.rank_theme_packs(req)["ranked"]
    assert ranked[0]["index"] == 2 and "缺口" in ranked[0]["reason"]
    assert all("缺口" not in row["reason"] for row in ranked[1:])
    assert len({row["danger_penalty"] for row in ranked}) == 1


def test_material_history_guides_order_but_does_not_grant_a_core():
    from module.expert.gift_routes import core_progress, keyword_order

    observed = ["蜜拉卡", "烟霾与铁丝网", "锈蚀的笼头", "红染棉花", "避雷针", "简历"]
    view = core_progress(observed)
    assert view["血雾"] == {"seen": False, "unseen": ["被扣留的颂歌"]}
    assert view["第一类永动机"]["unseen"] == T1
    assert keyword_order(observed) == ("bleed", "charge")
    assert keyword_order(T1[:2]) == ("charge", "bleed")
    assert keyword_order(["血雾", "护腕+"]) == ("charge", "bleed")
    assert keyword_order([]) == keyword_order(["第一类永动机", "血雾"]) == ("bleed", "charge")
    assert core_progress(MIST)["血雾"] == {"seen": False, "unseen": []}
    assert core_progress(["虔诚"])["血雾"]["unseen"] == MIST[:2]


@pytest.mark.parametrize("seen,floor,previous,first", [
    ([], 1, None, "bleed"), ([], 2, None, "charge"), ([], 3, "bleed", "charge"),
    ([], 2, "charge", "bleed"), (T1[:2], 3, "charge", "charge"),
    (MIST[:1] + DEVOTION, 2, "bleed", "bleed"), (MIST, 1, None, "charge"),
    (T1, 2, "bleed", "bleed"), (["血雾"], 1, "charge", "charge"),
    (["第一类永动机"], 2, "bleed", "bleed"), ([], None, "bleed", "bleed"),
    ([], 16, None, "bleed"), (T1[:2] + MIST[:2] + DEVOTION[:1], 2, None, "bleed"),
])
def test_dual_refresh_schedule_preserves_near_complete_recipes(seen, floor, previous, first):
    from module.expert.gift_routes import refresh_order

    order = refresh_order(seen, floor, previous)
    assert order[0] == first
    assert set(order) == {"bleed", "charge"}


def test_only_exact_rewards_count_as_fusion_receipts():
    from scripts.ops.mirror_report import analyze

    summary = dict(mode="endless_15f", team=2, gift_systems=["bleed", "charge"], owned_gifts=MIST + T1)
    shop = dict(entry=400, exit=400, returned=True, unconfirmed=0, fusion_prompts=[
        dict(method="system", recipe="血雾", gift="失血性休克"), dict(method="system", recipe="charge_1.png"),
        dict(method="system", gift="第一类永动机"), dict(method="system", gift="第一类永动机+")
    ])
    rows = [dict(floor=9, shops=[shop], fallbacks=0)]
    result = analyze(summary, rows)
    assert result["core_gifts"]["血雾"]["receipts"] == 0
    assert result["core_gifts"]["第一类永动机"]["receipts"] == 1
    assert "core_gifts" not in analyze(dict(summary, gift_systems=["bleed", "slash"]), rows)


def test_live_advisor_only_passes_the_enabled_secondary(tmp_path):
    from module.expert.mirror_advisor import MirrorExpertAdvisor

    calls = []
    class Recorder:
        def score_trial_choices(self, request):
            calls.append(request)
            return {"ranked": []}

        def plan_shop(self, request):
            calls.append(request)
            return {"actions": []}

    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, engine=Recorder(), memory_path=tmp_path / "learn")
    advisor.choose_trial_gift_order(1, [{"gift_name": "护腕"}])
    assert calls[-1].get("secondary_archetype") is None
    advisor.secondary_archetype = "charge"
    advisor.choose_trial_gift_order(1, [{"gift_name": "护腕"}])
    advisor.choose_shop_actions(1, 300, [])
    assert all(req["secondary_archetype"] == "charge" for req in calls[1:])


def test_hollow_solo_prefers_fuel_and_cannot_activate_five_person_gifts():
    engine = ExpertEngine()
    options = [dict(index=i, gift_name=g, gift_tier=2)
               for i, g in enumerate(("福袋", "追忆", "盛情款待", "四叶草", "锐利的针与线"))]
    request = dict(archetype="poise", floor=4, hollow_farm=True, choices=options)
    ranked = engine.score_trial_choices(request)["ranked"]
    assert {r["gift_name"] for r in ranked[:2]} == {"盛情款待", "锐利的针与线"}
    assert {r["gift_name"] for r in ranked[-2:]} == {"福袋", "追忆"}
    standard = engine.score_trial_choices(dict(request, hollow_farm=False))["ranked"]
    assert next(r for r in standard if r["gift_name"] == "福袋")["gift_value"] > ranked[-1]["gift_value"]
    request["owned_gifts"] = ["盛情款待", "锐利的针与线"]
    assert engine.score_trial_choices(request)["recommended_index"] == 3


@pytest.mark.parametrize("case", [
    "pure", "trial", "canonical_text", "owned", "no_title", "unrelated", "loose", "different_number",
    "different_effect", "truncated", "body_is_trial", "two_cards", "other_team", "not_hard",
    "no_trial_profile", "another_name", "power", "unknown_text", "two_trials", "blank_trial",
])
def test_cairn_requires_both_effects_before_hollow_ranking_and_recording(tmp_path, case):
    from module.expert.mirror_advisor import MirrorExpertAdvisor

    description = ("获得E.G.O饰品\n石家\n友方单位通过技能效果获得的\n%呼吸法强度变为1.5倍。\n"
                   "若友方单位使用了怠情技能击\n杀了敌方单位，则下回合开始\n时使其增加2级%呼吸法强度")
    if case == "blank_trial":
        description += "\n追加的苦难"
    elif case == "two_trials":
        description += "\n追加的苦难\n攻击等级+2\n追加的苦难\n敌人"
    elif case == "trial":
        description += "\n追加的苦难\n敌方等级增加\n+1\n攻击等级+2，体力上限+7.5%"
    elif case == "power":
        description += "\n追加的苦难\n基础威力+2"
    else:
        description += "\n并获得2层呼吸法。（每回合\n最多1次）"
    if case == "owned":
        description = "已持有\n" + description
    if case == "canonical_text":
        description = description.replace("怠情", "怠惰").replace("%", "")
    if case == "two_cards":
        description += "\n获得E.G.O饰品\n护腕"
    if case == "unknown_text":
        description = ""
    replacements = {
        "no_title": ("获得E.G.O饰品\n", ""), "loose": ("石家", "石冢+"),
        "unrelated": ("呼吸法", "充能"), "different_number": ("1.5", "1.2"),
        "different_effect": ("2层", "3层"), "body_is_trial": ("友方单位", "追加的苦难\n友方单位"),
        "truncated": ("时使其增加2级%呼吸法强度", ""),
    }
    if case in replacements:
        description = description.replace(*replacements[case])
    advisor = MirrorExpertAdvisor(archetype="bleed" if case == "other_team" else "poise",
                                  hard_mode=case != "not_hard", memory_path=tmp_path / "learn")
    advisor.hollow_farm = case != "no_trial_profile"
    records = []
    advisor.record_stage = lambda stage, metadata, screenshot: records.append(metadata)
    original = "石像" if case == "another_name" else "石家"
    cards = [dict(gift_name="木工用长钉"), dict(gift_name=original, trial_text=description)]
    result = advisor.choose_trial_gift_order(3, cards)
    corrected = case in ("pure", "trial", "canonical_text", "owned", "power")
    expected = "石冢" if corrected else original
    choice = records[0]["request"]["choices"][1]
    assert choice["gift_name"] == expected and choice["trial_text"] == description.replace(original, expected, 1)
    assert records[0].get("gift_title_reads", []) == ([dict(index=1, raw=description)] if corrected else [])
    assert cards[1]["gift_name"] == original and cards[1]["trial_text"] == description and not advisor.owned_gifts
    ranked = next(r for r in records[0]["result"]["ranked"] if r["index"] == 1)
    if case == "pure":
        assert result == [1] and "空洞凶弹路线" in ranked["reason"]
    elif case in ("owned", "power"):
        assert "空洞凶弹路线" not in ranked["reason"]
    if case == "owned":
        assert "已持有仅作合成胚" in ranked["reason"]
    if case == "power":
        assert ranked["threat_penalty"] > 0
    advisor.record_picked_trial(original, description, floor=3, has_trial=case in ("power", "trial"))
    assert advisor.owned_gifts == [expected]
    if case == "power":
        assert advisor.trial_ledger["base_power"] == 2


def test_lucky_pouch_requires_the_intermediate_not_a_matching_prefix():
    base = ["四叶草", "马蹄铁饰物", "追忆吊坠"]
    assert not targets(plan(base, archetype="poise"))
    assert targets(plan([*base, "某日的记忆"], archetype="poise")) == ["追忆", "福袋"]


def test_hollow_keeps_keyword_fusion_without_the_fixed_team_recipe_scan():
    from types import SimpleNamespace

    from scripts.ops.run_mirror_cycle import _configure_mirror_team

    template = SimpleNamespace(model_copy=lambda deep: SimpleNamespace())
    trial = _configure_mirror_team(template, 1, "farm_hard", hollow=True)
    assert trial.do_not_system_fuse and not trial.only_system_fuse
    assert not _configure_mirror_team(template, 2, "endless_15f").do_not_system_fuse


@pytest.mark.parametrize(
    "observed,expected",
    [
        (T5[:2] + INSULATOR[:1], "微型电线杆"),
        (T5[:2] + INSULATOR[1:], "不间断电源装置"),
        (T5[1:], "简历"),
        (["简历", "绝缘子++"], "避雷针"),
        (["绝缘子", "避雷针+"], "简历"),
        (T5[:2], None),
        (T5[:2] + ["微型电线杆++", "不间断电源装置"], None),
        (T5[:2] + ["第五类永动机++", "不间断电源装置"], None),
        (T5, None),
        ([], None),
    ],
)
def test_noir_t5_last_part_needs_both_finished_cores_and_one_gap(observed, expected):
    from module.expert.gift_routes import material_targets, noir_charge_finisher

    for pair in ([], ["第一类永动机"], ["暴雨"], T1 + ["暴雨"]):
        assert noir_charge_finisher(pair + observed) is None
    full = ["第一类永动机+", "暴雨", *observed]
    assert noir_charge_finisher(full) == expected
    # This hint cannot authorize new rolls, even in the final shop.
    assert material_targets(full, noir=True, farm=False, finishing_only=True) == {"charge": set(), "tremor": set()}
