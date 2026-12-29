"""The hard farm values a short, survivable boss more than a shorter menu."""

from types import SimpleNamespace

import pytest

from scripts.ops.mirror_state import write_json


def _actor(tmp_path, monkeypatch, noir=False):
    from module.expert import mirror_advisor as ma

    monkeypatch.setattr(ma.cfg, "experimental_rust_expert", True)
    monkeypatch.setattr(ma.cfg, "experimental_record_keyframes", False)
    actor = ma.MirrorExpertAdvisor(
        archetype="charge" if noir else "bleed", hard_mode=True, memory_path=tmp_path / "test.json"
    )
    actor.secondary_archetype = "tremor" if noir else "charge"
    actor.dual_farm = True
    log = []
    actor.record_stage = lambda k, v, **kw: log.append(v)
    return actor, log


def _trial(name, level, body, tip=""):
    return dict(
        gift_name=name,
        gift_tier=2,
        trial_text=f"获得E.G.O饰品\n{name}\n{tip}\n追加的苦难\n敌方等级增加\n+{level}\n{body}",
    )


@pytest.mark.parametrize("case", ["red", "black", "wrong", "missing", "hollow", "single", "high", "notfarm"])
def test_complete_dual_pages_apply_pressure_and_pair_interactions_once(tmp_path, monkeypatch, case):
    actor, log = _actor(tmp_path, monkeypatch, case == "black")
    actor.dual_farm = case != "notfarm"
    actor.hollow_farm = case == "hollow"
    if case == "wrong":
        actor.secondary_archetype = "slash"
    cards = [
        _trial("返利礼券", 2, "锐利IV\n攻击等级+3，体力上限+15%", "在商店进行强化时，以20%的概率返还消耗的经费。"),
        _trial("明日的运势", 1, "生长IV\n体力上限+30%", "遭遇战奖励卡中的第一张变为其可能出现的最高等级。"),
        _trial("灰色大衣", 1, "拼点威力增强\n拼点威力+1，体力上限+15%"),
    ]
    if case == "missing":
        cards[-1]["trial_text"] = "未读清"
    actor.trial_ledger.update(base_power=1, offense_level=5, max_hp_pct=20.0, damage_dealt_pct=20.0)
    saved = dict(actor.trial_ledger)
    actor.choose_trial_gift_order(8 if case == "high" else 4, cards, pick_count=1 if case == "single" else 2)
    result = log[-1]["result"]
    by_id = {r["index"]: r for r in result["ranked"]}
    if case in ("red", "black"):
        assert by_id[0]["level_cost"] == 3 and by_id[1]["level_cost"] == 0
        assert len(result["exposure_costs"]) == 3 and max(v for i, j, v in result["exposure_costs"]) > 0
        assert by_id[0]["farm_late_discount"] == 7 and by_id[1]["farm_late_discount"] == 7
        assert "farm_late_discount" not in by_id[2]
        assert 14 <= by_id[0]["threat_penalty"] < 36
    else:
        assert not any("farm_late_discount" in r or "level_cost" in r for r in result["ranked"])
        if case != "notfarm":
            assert "exposure_costs" not in result
    assert saved == actor.trial_ledger and not actor.owned_gifts


def _summary():
    event = dict(
        floor=5,
        elapsed_sec=1800.4,
        verified_advances=30,
        attempt_advances=14,
        battle_restarts=1,
        last_restart_from=[3, 3, 17],
        last_wave_turn=[3, 3, 15],
        hard_limit_remaining_sec=0,
        last_advance_age_sec=98.82,
        stalled=True,
        deadline_reached=True,
        deadline_kind="hard_limit",
    )
    name = "DAWN Walpurgis Night WED"
    row = dict(
        floor=5,
        last_pack=dict(candidate=name, refresh=False),
        pack_exit=dict(title=name, left_screen=True),
        last_route=dict(path=["boss"], enter_clicked=True),
    )
    return dict(
        mode="farm_hard",
        team=2,
        formation_number=2,
        gift_systems=["bleed", "charge"],
        farm_policy="dual-v3",
        starlight_preset="value",
        outcome="stuck_battle_timeout",
        max_floor=5,
        floor_decisions=[row],
        battle_events=[event],
    )


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "new",
        "mismatch",
        "other",
        "unknown",
        "no_retry",
        "timer",
        "wrong",
        "shop",
        "no_debit",
        "clean",
        "faster",
        "pause",
        "menu",
        "rejected",
        "future",
        "malformed",
    ],
)
def test_only_same_route_retry_that_spent_the_whole_boss_budget_is_charged(tmp_path, case):
    from scripts.ops.mirror_decisions import recent_farm_boss_costs

    run = tmp_path / "farm_20261229_202255"
    run.mkdir()
    old = tmp_path / ("farm_20261229_215500" if case == "future" else "farm_20261229_131058")
    old.mkdir()
    s = _summary()
    event = s["battle_events"][0]
    row = s["floor_decisions"][0]
    if case == "new":
        s["farm_policy"] = "dual-v4"
    if case == "mismatch":
        s["formation_number"] = 1
    if case == "unknown":
        row["last_pack"]["candidate"] = "unknown"
    if case == "no_retry":
        event["battle_restarts"] = 0
    if case == "timer":
        event["deadline_kind"] = "stage_timeout"
    if case == "wrong":
        s["gift_systems"] = ["bleed", "slash"]
    if case == "shop":
        row["last_route"]["path"] = ["shop"]
    if case == "faster":
        event["elapsed_sec"] = 650
    if case == "pause":
        event["interrupted_by"] = "cycle_timeout"
    if case == "menu":
        s["outcome"] = "timeout"
    if case == "rejected":
        row["pack_exit"]["left_screen"] = False
    if case == "malformed":
        s["battle_events"] = [None]
    write_json(old / "cycle_summary.json", s)
    if case in ("no_debit", "clean"):
        other = tmp_path / "farm_20261229_145011"
        other.mkdir()
        event.update(
            battle_restarts=0,
            attempt_advances=30,
            last_restart_from=None,
            elapsed_sec=375,
            deadline_kind=None,
            hard_limit_remaining_sec=1425,
            stalled=False,
            deadline_reached=False,
            exit_scene="mirror_map",
        )
        s.update(outcome="completed", modules_before=60, modules_after=55 if case == "clean" else None)
        write_json(other / "cycle_summary.json", s)
    signal = recent_farm_boss_costs(run, 1 if case == "other" else 2)
    assert signal == ({(5, "DAWN Walpurgis Night WED")} if case in ("ok", "new", "no_debit") else set())


@pytest.mark.parametrize(
    "case", ["risk", "outside", "positive", "mixed", "unreadable", "no_time", "other_floor", "duplicate"]
)
def test_recent_farm_boss_is_costed_without_overriding_explicit_priority(tmp_path, monkeypatch, case):
    actor, log = _actor(tmp_path, monkeypatch)
    actor.dual_farm = case != "outside"
    actor.hollow_farm = case == "mixed"
    names = ["琢春", "血海", "DAWN Walpurgis Night WED", "漫溢的暴食", "终焉"]
    actor.long_pack_floors = {(5, names[2])} if case != "no_time" else set()
    actor.watchdog.memory["pack_danger_overrides"] = {"漫溢的暴食": 12.0, "切磋琢春 复刻": 15.0}
    weights = [-4, -5, 2 if case == "positive" else -5, -3, -5]
    if case == "duplicate":
        names[1] = names[2]
    if case == "unreadable":
        names[2] = "unknown"
    pick = actor.choose_theme_pack(4 if case == "other_floor" else 5, True, names, weights, 0)
    data = log[-1]
    if case == "risk":
        assert pick == (3, False)
        assert data["farm_boss_costs"] == [dict(index=2, cost=7)]
    else:
        assert not data.get("farm_boss_costs")
        if case == "no_time":
            assert pick == (2, False)


@pytest.mark.parametrize(
    "case",
    [
        "eligible",
        "earlier",
        "paid",
        "unconfirmed",
        "low",
        "degraded",
        "reserve",
        "missing",
        "wrong_mode",
        "no_liquidity",
        "low_pressure",
        "unknown",
        "hollow",
        "fresh",
    ],
)
def test_final_clash_upgrade_search_preserves_shop_guards(case):
    from module.expert.hard_farm import allow_final_search

    ledger = dict(base_power=1, offense_level=8, max_hp_pct=65)
    if case == "low_pressure":
        ledger = dict(offense_level=1)
    shop = dict(returned=False, entry=440, debits=[], unconfirmed=0)
    if case == "paid":
        shop["debits"] = [dict(kind="skill_replacement")]
    if case == "unconfirmed":
        shop["unconfirmed"] = 1
    if case == "degraded":
        shop["unattributed_delta"] = 40
    if case == "fresh":
        shop["entry"] = None
    balance = {"low": 389, "unknown": None, "no_liquidity": 0}.get(case, 440)
    advisor = SimpleNamespace(
        trial_ledger=ledger,
        dual_farm=True,
        hollow_farm=case == "hollow",
        decision_ledger=SimpleNamespace(floors={5: dict(shops=[shop])}),
    )
    if case == "missing":
        advisor.decision_ledger = None
    assert allow_final_search(
        advisor,
        floor=4 if case == "earlier" else 5,
        balance=balance,
        posted_balance=lambda visit: 440,
        mode=1 if case == "wrong_mode" else 0,
        one_away=case == "reserve",
        minimum=390,
    ) is (case == "eligible")


@pytest.mark.parametrize("kind", ["offense_level", "coin_power", "level", "base_power", "clash_power", "final_power"])
def test_bulk_and_damage_exposure_must_not_buy_worse_clashes(kind):
    from module.expert.hard_farm import compare_farm_pairs

    candidates = [_trial("礼物" + str(i), 2 if i == 2 and kind == "level" else 1, "生长") for i in range(3)]
    rows = [
        dict(index=i, gift_name=c["gift_name"], net_score=n, threat_penalty=3)
        for i, (c, n) in enumerate(zip(candidates, [25.0, 20.0, 19.9]))
    ]
    effects = [
        [dict(kind="damage_taken_pct", value=-25.0)],
        [dict(kind="damage_dealt_pct", value=25.0)],
        [dict(kind=kind if kind != "level" else "max_hp_pct", value=1)],
    ]
    result = dict(ranked=rows, recommended_index=0, pair_costs=[])
    compare_farm_pairs(result, candidates, effects, {}, [], 4, noir=True, pressure=lambda effects, ledger: 0.0)
    assert [c["index"] for c in result["ranked"][:2]] == [0, 1]
    assert result["farm_pressure_guard"] >= 1


@pytest.mark.parametrize("case", ["ok", "missing", "prior", "after_debit", "unpaid", "unexpected_balance", "uncertain"])
def test_last_search_uses_real_shop_balance_and_observed_recipe_parts(case):
    from module.expert.hard_farm import shop_plan, skip_extra_search
    from tasks.mirror.in_shop import Shop

    debits = [dict(kind="party_heal", before=510, after=410, cost=100)]
    if case == "prior":
        debits[0]["kind"] = "skill_replacement"
    if case == "after_debit":
        debits[0]["after"] = 411
    shop = dict(entry=510, exit=None, returned=False, debits=debits, unconfirmed=1 if case == "unpaid" else 0)
    advisor = SimpleNamespace(
        dual_farm=True,
        hollow_farm=False,
        trial_ledger=dict(offense_level=9),
        decision_ledger=SimpleNamespace(floors={5: dict(shops=[shop])}),
    )
    owner = SimpleNamespace(
        _decision_floor=5,
        expert_advisor=advisor,
        skill_replacement_mode=0,
        _posted_shop_balance=Shop._posted_shop_balance,
        _farm_plan=lambda: shop_plan(5, ["震荡手环"] if case == "missing" else [], noir=True),
    )
    balance = 411 if case == "unexpected_balance" else None if case == "uncertain" else 410
    assert skip_extra_search(owner, balance, 390, 100) is (case != "ok")


def test_farm_trial_levels_recorded_only_after_both_confirmations(tmp_path, monkeypatch):
    from scripts.ops.mirror_decisions import DecisionLedger

    actor, log = _actor(tmp_path, monkeypatch)
    actor.decision_ledger = DecisionLedger(tmp_path)
    cards = [
        _trial("甲", 2, "锐利IV\n攻击等级+3，体力上限+15%"),
        _trial("乙", 1, "生长IV\n体力上限+30%"),
        _trial("丙", 1, "拼点威力增强\n拼点威力+1，体力上限+15%"),
    ]
    actor.choose_trial_gift_order(4, cards, 2)
    assert not actor.decision_ledger.floors
    actor.record_picked_trial(cards[0]["gift_name"], cards[0]["trial_text"], floor=4, has_trial=True)
    assert not actor.decision_ledger.floors
    actor.record_picked_trial(cards[1]["gift_name"], cards[1]["trial_text"], floor=4, has_trial=True)
    assert actor.decision_ledger.floors[4]["enemy_levels"] == [2, 1]
    assert "level" not in actor.trial_ledger


@pytest.mark.parametrize(
    "effect",
    [dict(kind="revive", value=1), dict(kind="coin_power", value=float("nan")), dict(kind="unrecognized", value=0), {}],
)
def test_unknown_trial_effect_preserves_original_ranking(effect):
    from module.expert.hard_farm import complete_pair_page

    assert not complete_pair_page(3, [_trial("测试", 1, "生长")] * 3, [[effect]] * 3)
