"""High-floor trial suffixes, scoring order and receipt-only accumulation."""
from __future__ import annotations

import json

import pytest

from module.expert.mirror_advisor import MirrorExpertAdvisor
from scripts.ops.mirror_recovery import _restore_history

HEADER = "追加的苦难\n敌方等级增加\n+2\n"
CLIPPED = HEADER + "强韧XI川\n加算硬币威力+1，减算硬\n币威力-1，攻击等级+5，\n防御等级+12，体力上限"
SECOND = HEADER + "基础威力增强V川l\n加算硬币威力+1，减算硬\n币威力-1，基础威力+2，\n攻击等级+2，防御等级"
F13 = HEADER + "生长XV\n攻击等级+3，防御等级+3，体力上限+90%，造成的伤害+10%，头目遭"
ROWS = [
    dict(id="MD6112", name="强韧XIII", desc="加算硬币威力+1，减算硬币威力-1，攻击等级+5，防御等级+12，体力上限+42.5%，造成的伤害+10%，头目遭遇战体力上限+30%"),
    dict(id="MD6117", name="基础威力增强VIII", desc="加算硬币威力+1，减算硬币威力-1，基础威力+2，攻击等级+2，防御等级+2，体力上限+35%，造成的伤害+12.5%，头目遭遇战体力上限+30%"),
    dict(id="MD6134", name="生长XV", desc="攻击等级+3，防御等级+3，体力上限+90%，造成的伤害+10%，头目遭遇战体力上限+40%"),
]


def _advisor(tmp_path, monkeypatch):
    from module.expert import knowledge_sync

    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr(knowledge_sync, "resolve_llc_dir", lambda: tmp_path)
    for f in ("BattleKeywords", "Bufs"):
        (tmp_path / f"{f}_Mirror6.json").write_text(json.dumps(dict(dataList=ROWS)), encoding="utf-8")
    adv = MirrorExpertAdvisor("bleed", True, memory_path=tmp_path / "memory.json")
    adv.secondary_archetype = "charge"
    return adv


def test_confirmed_high_trial_keeps_boss_effect_out_of_ordinary_hp(tmp_path, monkeypatch):
    adv = _advisor(tmp_path, monkeypatch)
    adv.record_picked_trial("磨破的衣袖", CLIPPED, floor=11, has_trial=True)
    adv.record_picked_trial("血香降临", SECOND, floor=11, has_trial=True)
    stats = adv.trial_ledger
    assert stats["max_hp_pct"] == 77.5 and stats["boss_hp_pct"] == 60
    assert stats["coin_power"] == stats["base_power"] == 2
    assert stats["damage_dealt_pct"] == 22.5 and stats["defense_level"] == 14
    adv.record_picked_trial("锈蚀的美工刀", F13 + "\n00000000", floor=13, has_trial=True)
    assert stats["max_hp_pct"] == 167.5 and stats["boss_hp_pct"] == 100
    assert stats["damage_dealt_pct"] == 32.5
    adv.reset()
    assert "boss_hp_pct" not in adv.trial_ledger


@pytest.mark.parametrize("bad", [
    "file", "broken", "duplicate", "conflict", "wrong_name", "number", "short",
    "other_rank", "floor", "other_team", "no_trial", "bad_tail", "footer", "unknown",
])
def test_no_trial_completion_from_unverified_labels(tmp_path, monkeypatch, bad):
    adv = _advisor(tmp_path, monkeypatch)
    path = tmp_path / "Bufs_Mirror6.json"
    if bad == "file":
        path.unlink()
    if bad == "broken":
        path.write_text("{", encoding="utf-8")
    if bad in ("duplicate", "conflict", "wrong_name"):
        row = dict(ROWS[0])
        if bad == "conflict":
            row["desc"] = row["desc"].replace("42.5", "49.5")
        if bad == "wrong_name":
            row["name"] = "强韧XIV"
        path.write_text(json.dumps(dict(dataList=[row] * (2 if bad == "duplicate" else 1))), encoding="utf-8")
    if bad == "other_team":
        adv.secondary_archetype = "slash"
    text = {"number": CLIPPED.replace("+12", "+13"), "short": CLIPPED.split("，")[0],
            "other_rank": CLIPPED.replace("XI川", "XII"), "bad_tail": CLIPPED + "+44%",
            "footer": CLIPPED + "\n拒绝饰品\n选择\n+9%", "unknown": CLIPPED.replace("XI川", "??")}.get(bad, CLIPPED)
    adv.record_picked_trial("磨破的衣袖", text, floor=12 if bad == "floor" else 11, has_trial=bad != "no_trial")
    assert "boss_hp_pct" not in adv.trial_ledger
    assert adv.trial_ledger["damage_dealt_pct"] == 0


@pytest.mark.parametrize("mixed", [False, True])
def test_score_only_complete_boards_and_keep_source_readings(tmp_path, monkeypatch, mixed):
    adv = _advisor(tmp_path, monkeypatch)
    saved = []
    adv.record_stage = lambda tag, metadata, **kw: saved.append(metadata)
    cards = [dict(gift_name="磨破的衣袖", trial_text=CLIPPED), dict(gift_name="血香降临", trial_text=SECOND)]
    if mixed:
        cards[1]["trial_text"] = SECOND.replace("攻击等级+2", "攻击等级+5")
    adv.choose_trial_gift_order(11, cards, 2)
    payload, = saved
    choice = payload["request"]["choices"][0]
    assert cards[0]["trial_text"] == CLIPPED and not any(adv.trial_ledger.values())
    if mixed:
        assert choice["trial_text"] == CLIPPED and "catalog_matches" not in payload
    else:
        assert "体力上限+42.5%" in choice["trial_text"] and "头目遭" not in choice["trial_text"]
        assert payload["catalog_matches"][0] == dict(code="MD6112", raw=CLIPPED, boss_hp_pct=30)
        assert payload["result"]["ranked"][0]["threat_penalty"] > 0


@pytest.mark.parametrize("value,expected", [(60, True), (None, True), (True, False), ("60", False),
                                           (2.5, False), (-30, False), (40000, False)])
def test_legacy_trial_history_and_optional_boss_total(tmp_path, monkeypatch, value, expected):
    adv = _advisor(tmp_path, monkeypatch)
    data = dict(adv.trial_ledger, max_hp_pct=135)
    if value is not None:
        data["boss_hp_pct"] = value
    assert _restore_history(adv, dict(trial_ledger=data, owned_gifts=[])) is expected
    if expected:
        assert adv.trial_ledger == data
        assert not _restore_history(adv, dict(trial_ledger=data, owned_gifts=[]))
    else:
        assert not any(adv.trial_ledger.values())


@pytest.mark.parametrize("tail", ["遇战体力上限+40%", "遇战体力上限\n+40%"])
def test_fully_visible_boss_modifier_is_not_counted_twice(tmp_path, monkeypatch, tail):
    adv = _advisor(tmp_path, monkeypatch)
    adv.record_picked_trial("锈蚀的美工刀", F13 + tail, floor=13, has_trial=True)
    assert adv.trial_ledger["max_hp_pct"] == 90
    assert adv.trial_ledger["boss_hp_pct"] == 40


@pytest.mark.parametrize("main,boss", [(107.5, 60), (135, None), (135, -4), (float("nan"), 30), (False, 30)])
def test_review_only_shows_separate_confirmed_totals(main, boss):
    from scripts.ops.mirror_report import analyze

    summary = dict(mode="endless_15f", team=2, gift_systems=["bleed", "charge"],
                   trial_ledger=dict(max_hp_pct=main, boss_hp_pct=boss))
    review = analyze(summary, [])
    if main == 107.5:
        assert review["trial_hp"] == {"max_hp_pct": main, "boss_hp_pct": boss}
        assert any("107.5%" in r and "60%" in r for r in review["review"])
    else:
        assert "trial_hp" not in review
    assert "trial_hp" not in analyze(dict(summary, mode="farm_hard"), [])


def test_pair_scoring_prices_second_coin_against_first_without_booking(tmp_path, monkeypatch):
    adv = _advisor(tmp_path, monkeypatch)
    cards = [
        dict(gift_name=f"未知饰品{i}", gift_tier=2, trial_text=HEADER + text)
        for i, text in enumerate(("加算硬币威力+1", "加算硬币威力+1", "体力上限+160%"))
    ]
    # Individually the two coin cards cost less. Together their second
    # increment costs more than the HP card.
    assert adv.choose_trial_gift_order(8, cards, 2) == [0, 2]
    assert adv.choose_trial_gift_order(8, cards, 1) == [0]
    assert not any(adv.trial_ledger.values()) and not adv.owned_gifts
    adv.watchdog.memory["trial_keyword_overrides"] = {"体力上限": 100}
    # Even a legacy weight beyond the current cap cannot hide the cost of a second coin.
    assert adv.choose_trial_gift_order(8, cards, 2) == [0, 2]
    assert adv.watchdog.memory["trial_keyword_overrides"]["体力上限"] == 100


@pytest.mark.parametrize("floor,code,title,raw,prefix,tail", [
    (10, "MD6107", "基础威力增强VII", "基础威力增强V川I",
     "拼点威力+1，基础威力+2，攻击等级+2，防御等级+2，体力上限", "+32.5%，造成的伤害+10%"),
    (11, "MD6116", "最终威力增强VIII", "最终威力增强VI",
     "加算硬币威力+1，减算硬币威力-1，最终威力+2，攻击等级+2，防御等级", "+2，体力上限+40%，造成的伤害+12.5%"),
])
@pytest.mark.parametrize("issue", ["ok", "wrong_floor", "short", "different", "conflict", "other", "partial"])
def test_trial_exact_clipped_ranks_need_the_observed_effects(
        tmp_path, monkeypatch, floor, code, title, raw, prefix, tail, issue):
    from module.expert.trial_text import complete_trial

    _advisor(tmp_path, monkeypatch)
    for table in ("BattleKeywords", "Bufs"):
        desc = prefix + tail + "，头目遭遇战体力上限+30%"
        if issue == "conflict" and table == "Bufs":
            desc = desc.replace("30%", "40%")
        row = dict(id=code, name=title, desc=desc)
        if issue == "other":
            row["name"] = "其他VIII"
        (tmp_path / f"{table}_Mirror6.json").write_text(json.dumps(dict(dataList=[row])), encoding="utf8")
    body = prefix.replace("，防御等级", "，防御\n等级")
    if issue == "short":
        body = prefix.split("，防御")[0]
    elif issue == "different":
        body = body.replace("攻击等级+2", "攻击等级+3")
    elif issue == "partial":
        body = prefix + tail
    text = HEADER + raw + "\n" + body + "\n00000000"
    m = complete_trial(floor + (issue=="wrong_floor"), text)
    if issue == "ok":
        assert m and m.code == code and m.text.endswith(tail) and m.boss_hp_pct == 30
    else:
        assert m is None


def test_trial_pair_cost_preserves_differences_after_bulk_saturates():
    from itertools import permutations

    from module.expert.trial_text import pair_exposure

    # Green Forest, F12. All six costs were 12 even though the last card adds 90% HP.
    ledger = dict(max_hp_pct=477.5, boss_hp_pct=120, damage_dealt_pct=115)
    effects = [[dict(kind="max_hp_pct",value=hp),dict(kind="damage_dealt_pct",value=damage)]
               for hp, damage in ((35,15),(40,15),(45,15),(90,10))]
    before = ledger.copy()
    pairs = pair_exposure(effects, ledger, 12)
    costs = {(i,j):v for i,j,v in pairs}
    assert len(set(costs.values())) == 6 and min(costs.values()) >= 0 and max(costs.values()) <= 12
    assert costs[0,1] < costs[0,2] < costs[1,2] < costs[0,3] < costs[1,3] < costs[2,3]
    for order in permutations(range(4)):
        reordered = pair_exposure([effects[i] for i in order], ledger, 12)
        for i, j, value in reordered:
            assert value == pytest.approx(costs[tuple(sorted((order[i],order[j])))])
    assert ledger == before


@pytest.mark.parametrize("bulk", [0, 200, 900])
def test_trial_pair_cost_never_inflates_small_gaps_or_erases_ties(bulk):
    from module.expert.trial_text import pair_exposure

    def effect(hp):
        return [dict(kind="max_hp_pct",value=hp), dict(kind="damage_dealt_pct",value=10)]

    ledger = dict(max_hp_pct=bulk, damage_dealt_pct=bulk)
    pairs = pair_exposure([effect(20),effect(20),effect(30),effect(200)],ledger,10)
    values = {(i,j):value for i,j,value in pairs}
    assert 0 <= min(values.values()) <= max(values.values()) <= 12
    assert values[0,1] < values[0,2] == values[1,2] < values[0,3] == values[1,3]
    assert values[0,2] - values[0,1] <= .1 * (bulk/100+.2) * 23 + 1e-8
    assert pair_exposure([], ledger, 10)==[]
    assert pair_exposure([effect(20)], ledger, 10)==[]
    assert pair_exposure([effect(20),effect(20)], {}, 10)[0][2] == pytest.approx(1.84)


@pytest.mark.parametrize("bad", ["ok", "missing", "wrong", "stack", "sibling", "count", "farm", "sparse", "other"])
def test_trial_single_clipped_header_preserves_complete_level_board(tmp_path, monkeypatch, bad):
    adv = _advisor(tmp_path, monkeypatch)
    adv.archetype, adv.secondary_archetype = "charge", "tremor"
    adv.dual_farm = bad=="farm"
    cards = [dict(gift_name="归途",trial_text=HEADER.replace("+2","+1")+"强韧V\n防御等级+4，体力上限+5%")
             for _ in range(3)]
    partly = "获得E.G.O饰品\n次元知觉变体\n追加的苦\n敌方等级增加\n+2\n锐利川I\n攻击等级+3，体力上限\n+5%"
    if bad=="missing":
        partly=partly.replace("追加的苦","")
    if bad=="wrong":
        partly=partly.replace("+2","+3")
    if bad=="stack":
        partly+=HEADER
    if bad=="sibling":
        cards[1]["trial_text"]=partly
    if bad=="sparse":
        partly=partly.split("攻击等级")[0]
    if bad=="other":
        partly=partly.replace("追加的苦","追加的苦X")
    cards.append(dict(gift_name="次元知觉变体",trial_text=partly))
    log=[]
    adv.record_stage=lambda k,v,**kw:log.append(v)
    adv.choose_trial_gift_order(3,cards,1 if bad=="count" else 2)
    meta,=log
    assert cards[-1]["trial_text"]==partly
    if bad=="ok":
        assert len(meta["result"]["exposure_costs"])==6
        assert next(d for d in meta["result"]["ranked"] if d["index"]==3)["level_cost"]==3
        assert meta["trial_header_reads"]==[dict(index=3,raw=partly)]
    else:
        assert "trial_header_reads" not in meta


def test_trial_pair_relative_risk_breaks_close_offers_without_overriding_power():
    from module.expert.mirror_advisor import _best_trial_pair
    from module.expert.trial_text import pair_exposure

    ledger = dict(max_hp_pct=477.5, boss_hp_pct=120, damage_dealt_pct=115)
    effects = [[dict(kind="max_hp_pct", value=hp), dict(kind="damage_dealt_pct", value=damage)]
               for hp, damage in ((35,15), (40,15), (45,15), (90,10))]
    exposure = pair_exposure(effects, ledger, 12)
    # Hold the first pick fixed. A one-point gift lead should not choose a
    # longer fight, but the bounded adjustment cannot reverse a 14-point lead.
    for lead, expected in ((1,1), (14,3)):
        board = dict(ranked=[dict(index=i, net_score=score) for i, score in enumerate((100,0,-1,lead))],
                     exposure_costs=exposure)
        _best_trial_pair(board)
        assert [row["index"] for row in board["ranked"][:2]] == [0, expected]
