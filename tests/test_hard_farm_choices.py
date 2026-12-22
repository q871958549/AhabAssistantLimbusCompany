from types import SimpleNamespace

import pytest


def test_short_route_only_uses_verified_edges_and_respects_survival():
    from module.expert.hard_farm import short_route

    nodes = [
        dict(id="left", kind="abnormality_event", is_reachable=True, next_ids=["fight"]),
        dict(id="right", kind="shop", is_reachable=True, next_ids=["event"]),
        dict(id="event", kind="abnormality_event", is_reachable=False, next_ids=[]),
        dict(id="fight", kind="focused_battle", is_reachable=False, next_ids=[]),
    ]
    original = dict(
        recommended_node_id="left",
        best_path=["left", "fight"],
        ranked=[dict(id="left", best_path=["left", "fight"]), dict(id="right", best_path=["right", "event"])],
    )
    assert short_route(original, nodes, cost=160, alive=12)["recommended_node_id"] == "right"
    assert original["recommended_node_id"] == "left"
    nodes[1]["next_ids"] = []
    assert short_route(original, nodes, cost=160, alive=12) == original
    nodes[1]["next_ids"] = ["event"]
    nodes[1]["is_reachable"] = False
    assert short_route(original, nodes, cost=160, alive=12) == original
    nodes[1]["is_reachable"] = True
    nodes[0]["kind"], nodes[1]["kind"] = "shop", "abnormality_event"
    for cost, alive in [(300, 12), (150, 11), (0, None)]:
        assert short_route(original, nodes, cost=cost, alive=alive) == original


def test_core_trial_only_transfers_preference_without_buying_risk():
    from module.expert.hard_farm import prefer_material

    gifts = ["震荡手环"]
    ranking = [
        dict(index=0, gift_name="地狱蝶之梦", threat_penalty=10, net_score=24),
        dict(index=1, gift_name="黏性淤浆", threat_penalty=10, net_score=17),
    ]
    assert prefer_material(ranking, gifts, noir=True)[0]["index"] == 1
    assert prefer_material(ranking, gifts + ["暴雨"], noir=True) == ranking
    assert prefer_material(ranking, gifts, noir=False) == ranking
    ranking[1]["threat_penalty"] += 1
    assert prefer_material(ranking, gifts, noir=True) == ranking


def test_short_farm_budget_keeps_useful_rolls():
    from module.expert.hard_farm import shop_plan

    for noir, owned, partial in [
        (True, ["第一类永动机", "暴雨"], ["震荡手环"]),
        (False, ["血雾", "第一类永动机"], ["护腕", "物理屏蔽力场"]),
    ]:
        assert shop_plan(5, owned, noir=noir).rolls == (0, 0)
        assert shop_plan(5, partial, noir=noir).rolls == (1, 0)
        assert shop_plan(5, [], noir=noir).rolls == (0, 0)
        assert shop_plan(4, [], noir=noir).rolls == (1, 1)
        assert shop_plan(2, [], noir=noir).rolls == (1, 2)
        assert shop_plan(5, partial, noir=noir).fixed_only
        assert not shop_plan(1, partial, noir=noir).fixed_only


def test_farm_v2_is_separate_in_net_rate():
    from scripts.ops.mirror_validation import _strategy

    current = dict(mode="farm_hard", team=1, farm_policy="dual-v3", starlight_preset="value")
    assert _strategy(current)["farm_policy"] == "dual-v3"
    assert "farm_policy" not in _strategy({"starlight_preset": "value"})


def test_noir_map_budget_agrees_on_both_crops(monkeypatch):
    from tasks.mirror import search_road as roads

    adv = SimpleNamespace(hard_mode=True, archetype="charge", secondary_archetype="tremor")
    values = iter([["1,273"], ["1273"], ["12"], ["1273"]])
    monkeypatch.setattr(roads.auto, "find_text_element", lambda *a, **kw: next(values))
    img = SimpleNamespace(size=(2560, 1440))
    assert roads._battle_resources(adv, 8, img, "normal_battle") == {}
    assert roads._battle_resources(adv, 8, img, "boss") == {"pack_funds": 1273}
    assert roads._battle_resources(adv, 8, img, "boss") == {}


@pytest.mark.parametrize("case", ["normal", "danger", "unknown", "no_funds", "invalid", "revive", "lethal"])
def test_verified_recipe_budget_and_old_memory(monkeypatch, tmp_path, case):
    from module.expert.mirror_advisor import MirrorExpertAdvisor

    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    adv = MirrorExpertAdvisor(archetype="charge", hard_mode=True, memory_path=tmp_path / "mem")
    adv.secondary_archetype = "tremor"
    adv.record_stage = lambda *a, **kw: None
    names = ["暴食重临", "时间杀人时间复刻", "破竹之势", "经验记忆", "WARP快车谋杀案复刻"]
    adv.watchdog.memory["pack_danger_overrides"] = {names[1]: 40 if case == "danger" else 24}
    adv.watchdog.memory["needs_shop_revive"] = case == "revive"
    row = dict(map_alive=12, path=["boss"], enter_clicked=True, pack_funds=700 if case == "no_funds" else 1200)
    adv.decision_ledger = SimpleNamespace(floors={8: dict(routes=[row])}, record=lambda *a, **kw: None)
    if case == "unknown":
        names[1] = "时间杀人日时间复刻"
    if case == "invalid":
        row["map_alive"] = None
    if case == "lethal":
        adv._lookup_pack_rule(names[1])
        for rule in adv._kb_pack_rules:
            if "时间杀人" in rule["keyword"]:
                rule["lethal_unbreakable"] = True
    assert (adv.choose_theme_pack(9, True, names, [-3, -5, -5, -5, -5], 3) == (1, False)) == (case == "normal")


def test_two_pick_recipe_limits_and_tied_material():
    from module.expert.hard_farm import prefer_material, prefer_pair

    offers = [
        dict(index=i, gift_name=n, net_score=s, threat_penalty=v)
        for i, (n, s, v) in enumerate([("夜视镜", 20, 2), ("金瓮", 18, 1), ("震荡手环", 13, 1), ("仿造发电机", 8, 2)])
    ]
    costs = [[i, j, 0] for i in range(4) for j in range(i + 1, 4)]
    assert prefer_pair(offers, costs, ["黏性淤浆"], noir=True)[0][1]["index"] == 2
    assert prefer_pair(offers, costs, [], noir=True) is None
    assert prefer_pair(offers, [], ["黏性淤浆"], noir=True) is None
    costs[1][-1] = costs[3][-1] = 2
    assert prefer_pair(offers, costs, ["黏性淤浆"], noir=True) is None
    costs[1][-1] = costs[3][-1] = 0
    offers[2]["threat_penalty"] = 3
    assert prefer_pair(offers, costs, ["黏性淤浆"], noir=True) is None
    tied = [
        dict(index=i, gift_name=name, net_score=16, threat_penalty=0)
        for i, name in enumerate(("熔化的石蜡", "黏性淤浆", "绿光果实"))
    ]
    assert prefer_material(tied, [], noir=True)[0]["index"] == 1
    assert prefer_material(tied, ["黏性淤浆"], noir=True) == tied


def test_farm_rates_are_per_verified_run_not_last_map(monkeypatch):
    from scripts.ops.mirror_validation import _interval_run

    row = dict(source="a", run="b", opened=60, reopened=4560, delta=125, team=2)
    assert _interval_run(row)["net_starlight_per_hour"] == 100.0


def test_badge_matched_pack_icons_and_secondary_machine_gaps(monkeypatch):
    import numpy as np

    from module.expert.gift_routes import missing_pack_materials
    from tasks.mirror import pack_rewards as vision

    signatures = {
        "震荡手环": ("tremor", 0x7a1bc05a0e9a41ca5f478e73f23b851ce0d6),
        "简历": ("charge", 0x2d7af57e9a9231e2026461fef05468c7d708),
        "避雷针": ("charge", 0xe0ff1fd4bac11240d464bc23cd37cc3644ba),
    }
    art = np.random.default_rng(123).integers(0, 255, (64, 64), dtype=np.uint8)
    for name, (system, signature) in signatures.items():
        monkeypatch.setattr(vision, "_art_hash", lambda _, key=signature: key)
        assert vision._ingredient(system, art) == name
        assert vision._ingredient("bleed", art) is None
    lane = [[{"system": system, "owned": False, "ingredient": n}] for n, (system, _) in signatures.items()]
    owned = ["避雷针", "绝缘子"]
    assert missing_pack_materials(owned, lane, noir=True) == [["震荡手环"], [], []]
    assert missing_pack_materials(owned, lane, noir=True, farm=True) == [["震荡手环"], ["简历"], []]
    for history in [[], ["避雷针"], owned + ["第一类永动机"], owned + ["第五类永动机"], owned + ["护腕", "物理屏蔽力场"]]:
        assert missing_pack_materials(history, lane, farm=True) == [[], [], []]


def test_downpour_needs_exact_pierce_ingredient_and_does_not_redirect_normal_search():
    from module.expert.gift_routes import missing_pack_materials, refresh_order

    rewards = [[dict(ingredient=name, system=system, owned=owned)] for name, system, owned in [
        ("黏性淤浆", "pierce", False), ("黏性淤浆", "tremor", False), ("黏性淤浆", "pierce", True),
        ("夜视镜", "pierce", False), ("震荡手环", "tremor", False)]]
    assert missing_pack_materials(["震荡手环"], rewards, noir=True) == [["黏性淤浆"], [], [], [], []]
    for history in [["黏性淤浆", "震荡手环"], ["暴雨"]]:
        assert missing_pack_materials(history, rewards, noir=True) == [[]] * 5
    assert missing_pack_materials([], rewards, noir=False) == [[]] * 5
    assert "pierce" not in refresh_order(["震荡手环"], 4, None, noir=True)


def test_farm_never_adds_a_spike_or_pays_for_a_redundant_machine():
    from module.expert.hard_farm import prefer_pair, shop_plan

    offers = [dict(index=i, gift_name=n, net_score=20, threat_penalty=v)
              for i, (n, v) in enumerate([("夜视镜", 4), ("金瓮", 4), ("震荡手环", 6), ("仿造发电机", 0)])]
    costs = [[i, j, 0] for i in range(4) for j in range(i + 1, 4)]
    assert prefer_pair(offers, costs, ["黏性淤浆"], noir=True) is None
    assert not shop_plan(5, ["第一类永动机", "暴雨", "避雷针", "简历"], noir=True).one_away


@pytest.mark.parametrize("team", ["charge","bleed"])
@pytest.mark.parametrize("case", ["ok","low","one_left","no_roll","endless","positive","threshold",
                                   "repeat","finished","other_floor","unmatched","missing","other_pack"])
def test_f4_amber_uses_remaining_roll_only_for_a_slow_unpreferred_page(team,case,tmp_path,monkeypatch):
    from module.expert.mirror_advisor import MirrorExpertAdvisor
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert",True,raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes",False,raising=False)
    a=MirrorExpertAdvisor(archetype=team,hard_mode=True,memory_path=tmp_path/"memo")
    a.dual_farm=case!="endless"
    a.secondary_archetype="tremor" if team=="charge" else "charge"
    a.decision_ledger=DecisionLedger(tmp_path)
    names,weights,selected=(["黄昏","保存的","时间杀人","虚张声势","落的忧"],[-5,-3,-5,-5,0],0) if team=="charge" else (
        ["寒微","谋杀","黄昏","清扫","纷繁"],[0,-5,-5,-5,-3],2)
    a.watchdog.memory["pack_danger_overrides"]={"琥珀色的黄昏":8,"时间杀人":24,"保存的":8,"落的忧":24,
                                              "寒微":36,"清扫":12,"谋杀":8}
    if case=="positive":
        weights[selected]=2
    if case=="low":
        a.watchdog.memory["pack_danger_overrides"].clear()
    if case=="repeat":
        names[1]="黄昏"
    if case=="other_pack":
        names[selected]="虚张声势"
    rewards=[[] for _ in names]
    if team=="bleed":
        rewards[selected]=[dict(ingredient="锈蚀的笼头",system="bleed",owned=False)]
        if case=="finished":
            a.owned_gifts=["烟霾与铁丝网","被扣留的颂歌","蜜拉卡"]
    elif case=="finished":
        a.owned_gifts=["护腕","1B型八角螺栓"]
        rewards[selected]=[dict(ingredient="物理屏蔽力场",system="charge",owned=False)]
    floor=3 if case=="other_floor" else 4
    left={"no_roll":0,"one_left":1}.get(case,3)
    sec="burn" if case=="unmatched" else a.secondary_archetype
    choice=a.choose_theme_pack(floor,True,names,weights,left,preferred_threshold=-1 if case=="threshold" else 0,
                               pack_rewards=[] if case=="missing" else rewards,secondary_reward_system=sec)
    tag=case in ("ok","one_left")
    if tag:
        assert choice==(selected,True)
        assert not a.current_pack_name and not a.confirmed_pack
    page=compact_decisions(tmp_path)[0]["last_pack"]
    assert page.get("farm_refresh_reason")==("amber_duration" if tag else None)
    if case in ("no_roll","endless","other_floor","threshold","finished","positive"):
        assert choice==(selected,False)


@pytest.mark.parametrize("case", [
    "actual", "rgb", "noir", "fifteen", "missing", "cropped", "blur", "two", "unequal",
    "shifted", "fourth", "touching", "tilt", "short", "wide", "misplaced", "no_button", "nan",
    "trial", "unparsed", "conflict", "multi", "title", "truncated", "wrong_header", "foreign",
    "hollow", "easy", "other", "all_owned", "reordered", "unknown_title",
])
def test_read_actual_tier_on_complete_three_card_free_page(tmp_path, monkeypatch, case):
    """F4 after the paid pair. A duplicate was beating an unowned III read as the fallback II."""
    from copy import deepcopy

    import numpy as np
    from PIL import Image

    from module.expert.mirror_advisor import MirrorExpertAdvisor

    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", False, raising=False)
    advisor = MirrorExpertAdvisor(archetype="charge" if case == "noir" else "bleed", hard_mode=case != "easy",
                                  memory_path=tmp_path / "memo")
    advisor.secondary_archetype = {"noir": "tremor", "other": "slash"}.get(case, "charge")
    advisor.hollow_farm = case == "hollow"
    advisor.dual_farm = case != "fifteen"
    advisor.noir_push = False
    advisor.owned_gifts = ["烟霾与铁丝网"]
    records = []
    advisor.record_stage = lambda stage, metadata, screenshot: records.append(metadata)
    pixels = np.zeros((1440, 2560), dtype=np.uint8)
    cards = []
    for i, title in enumerate(("包装缎带", "破碎罗盘", "烟霾与铁丝网")):
        x = 553 + 529*i
        for j in range(3):
            left = x + 169 + 10*j
            pixels[441:475, left:left+5] = 187
        prefix = "已持有\n" if i != 1 or case == "all_owned" else ""
        cards.append(dict(button=(x, 720), gift_tier=2, gift_name=title, has_trial=False,
                          trial_text=f"{prefix}获得E.G.O饰品\n{title}\n波次的首个回合开始时，施加效果。"))
    x = cards[1]["button"][0]
    if case == "blur":
        pixels[441:475, x+169:x+174] = 124
    if case in ("two", "unequal"):
        for i in (range(3) if case == "two" else [2]):
            pixels[441:475, 553+529*i+189:553+529*i+194] = 0
    if case == "shifted":
        pixels = np.roll(pixels, 6, axis=0)
    if case == "fourth":
        pixels[441:475, x+159:x+164] = 187
    if case == "touching":
        pixels[447:457, x+173:x+180] = 187
    if case == "tilt":
        pixels[456:475] = np.roll(pixels[456:475], 3, axis=1)
    if case == "short":
        pixels[441:449, x+165:x+195] = 0
    if case == "wide":
        pixels[441:475, x+177:x+187] = 187
    if case == "misplaced":
        cards[0]["button"] = (553, 591)
    if case == "no_button":
        cards[2].pop("button")
    if case == "nan":
        cards[1]["button"] = (float("nan"), 720)
    if case == "trial":
        cards[2]["has_trial"] = True
    if case == "unparsed":
        cards[0]["trial_text"] += "\n追加的苦难\n敌方等级增加+2"
    if case == "conflict":
        cards[2]["gift_tier"] = 4
    if case == "title":
        cards[0]["gift_name"] = "其他"
    if case == "truncated":
        cards[1]["trial_text"] = "获得E.G.O饰品\n破碎罗盘\n"
    if case == "wrong_header":
        cards[1]["trial_text"] += "\n获得E.G.O饰品\n另一张"
    if case == "foreign":
        cards[1]["trial_text"] += "\n敌方等级增加"
    if case == "reordered":
        cards.reverse()
    if case == "unknown_title":
        cards[1].update(gift_name="未识别", trial_text="获得E.G.O饰品\n未识别\n无法读取")
    frame = Image.fromarray(pixels)
    if case == "missing":
        frame = None
    if case == "cropped":
        frame = frame.crop((0, 0, 2560, 1190))
    if case == "rgb":
        frame = frame.convert("RGB")
    original = deepcopy(cards)
    picked = advisor.choose_trial_gift_order(12 if case == "fifteen" else 4, cards,
                                              2 if case == "multi" else 1, screenshot=frame)
    applied = case in ("actual", "rgb", "noir", "fifteen")
    rec, = records
    tiers = [c["gift_tier"] for c in rec["request"]["choices"]]
    assert tiers == ([3]*3 if applied else [c["gift_tier"] for c in original])
    assert rec.get("visible_reward_tier") == (3 if applied else None)
    assert cards == original and advisor.owned_gifts == ["烟霾与铁丝网"]
    if applied:
        assert picked == [1] and rec["result"]["ranked"][0]["gift_value"] == 24
        assert all(r["threat_penalty"] == 0 for r in rec["result"]["ranked"])
