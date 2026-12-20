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
