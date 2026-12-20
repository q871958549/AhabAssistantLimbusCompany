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

    current = dict(mode="farm_hard", team=1, farm_policy="dual-v2", starlight_preset="value")
    assert _strategy(current)["farm_policy"] == "dual-v2"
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
