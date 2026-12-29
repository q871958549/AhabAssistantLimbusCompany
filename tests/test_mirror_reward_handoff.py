"""A real reward after the battle controller stopped is a new stage, not a retry."""

from types import SimpleNamespace

import pytest

from scripts.ops import mirror_recovery as rc
from scripts.ops import mirror_repair as repair
from scripts.ops import mirror_reward_handoff as reward
from scripts.ops.mirror_state import write_json


def _panel():
    return dict(
        source="live_display",
        display=":2",
        scene="mirror_map",
        display_alive=True,
        danger_flags=[],
        image_size=[2560, 1440],
        processes=dict(limbus=[{}], ops_runners=[]),
        ocr_items=[
            dict(text=t, cx=x, cy=y, score=0.98)
            for t, x, y in (
                ("选择遭遇战奖励卡", 1069, 271),
                ("可选择0/1", 1952, 271),
                ("遭遇战奖励卡指南", 2275, 218),
                ("获得100~150经费", 906, 791),
                ("最少的2种E.G.0资源", 1317, 773),
                ("随机获得一件1~2级", 1726, 773),
                ("×取消", 1023, 1057),
                ("确认", 1643, 1057),
            )
        ],
    )


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "pay",
        "spent",
        "other",
        "moved",
        "stale",
        "danger",
        "busy",
        "hidden",
        "prior",
        "abandon",
        "active",
        "duplicate",
        "manual",
        "shift",
        "weak",
    ],
)
def test_only_untouched_encounter_reward_is_recognized(case):
    s = _panel()
    if case == "pay":
        s["ocr_items"].append(dict(text="购买", cx=1280, cy=832, score=1.0))
    if case == "spent":
        s["ocr_items"][1]["text"] = "可选择1/1"
    if case == "other":
        s["scene"] = "battle"
    if case == "moved":
        s["ocr_items"][3]["cx"] = 1165
    if case == "stale":
        s["source"] = "offline_image"
    if case == "danger":
        s["danger_flags"] = ["unsafe"]
    if case == "busy":
        s["processes"]["ops_runners"] = [dict(pid=42)]
    if case == "hidden":
        s["display_alive"] = False
    if case == "prior":
        s["ocr_items"].pop(2)
    if case == "abandon":
        s["ocr_items"].append(dict(text="放弃", cx=1280, cy=832, score=1.0))
    if case == "active":
        s["ocr_items"].append(dict(text="终止探索", cx=1280, cy=832, score=1.0))
    if case == "duplicate":
        s["ocr_items"].append(s["ocr_items"][-1])
    if case == "manual":
        s["display"] = ":0"
    if case == "shift":
        s["image_size"] = [1920, 1080]
    if case == "weak":
        s["ocr_items"][0]["score"] = 0.42
    assert reward.panel(s, ":2") is (case == "ok")


def _example(tmp_path, monkeypatch):
    parent = tmp_path / "ops"
    source = parent / "farm_20260101_010020"
    target = parent / "farm_20260101_010030"
    source.mkdir(parents=True)
    origin = parent / "farm_20260101_010000"
    root = dict(owned_gifts=["简历"], trial_ledger=dict(offense_level=3))
    write_json(origin / "cycle_summary.json", root)
    monkeypatch.setattr(repair, "OPS", parent)
    monkeypatch.setattr(repair, "STATE", tmp_path / "private")
    monkeypatch.setattr(repair, "game_start", lambda: 100.0)
    monkeypatch.setattr(repair, "now", lambda: 1000.0)
    monkeypatch.setattr(repair, "_owned", lambda *args: True)
    monkeypatch.setattr(reward, "current_panel", lambda *_: True)
    plan = dict(
        kind="relogged_doll",
        origin=origin.name,
        ledger=origin.name,
        team=2,
        game=100.0,
        floor=3,
        pack="破坏性外力",
        map_stars=688,
        map_coins=41,
    )
    old = dict(
        source="farm_20260101_010010",
        floor=3,
        team=2,
        entry_starlight=620,
        attempt=4,
        mode="farm_hard",
        preset="value",
        repair=plan,
    )
    write_json(repair._path(plan), dict(target=source.name, checkpoint=old, at=140.0))
    rec = dict(old, resumed_scene="mirror_map", confirmed_at=150.0, landing_modules=77)
    event = dict(
        floor=3,
        stalled=True,
        last_wave_turn=[1, 1, 3],
        recent_wave_turns=[[1, 1, 1], [1, 1, 2], [1, 1, 3]],
        deadline_reached=True,
        deadline_kind="progress_window",
        verified_advances=2,
        attempt_advances=2,
        last_restart_from=None,
        battle_restarts=0,
        exit_scene=None,
        last_advance_age_sec=182.0,
        hard_limit_remaining_sec=1350.0,
        damage_fallback=dict(damage_input="sent", ready=False, start_input="not_attempted", marker=[1, 1, 3]),
    )
    result = dict(
        root,
        mode="farm_hard",
        team=2,
        formation_number=2,
        gift_systems=["bleed", "charge"],
        starlight_preset="value",
        max_floor=3,
        start_floor=3,
        outcome="stuck_battle_timeout",
        modules_before=77,
        modules_after=None,
        entry_starlight=620,
        last_map_starlight=688,
        opening_cost=0,
        interrupted_at=610.0,
        advisor_source=rec["source"],
        recovery=rec,
        battle_events=[event],
    )
    beat = dict(
        floor=3,
        modules_before=77,
        scene="battle",
        started_at=152.0,
        last_progress_at=423.0,
        battle=dict(last_wave_turn=[1, 1, 3], verified_advances=2),
    )
    for name, data in [("cycle_summary", result), ("recovery", rec), ("last_progress", beat)]:
        write_json(source / (name + ".json"), data)
    return source, target, result


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "old",
        "reboot",
        "not_observed",
        "pressed",
        "other_stage",
        "owner",
        "no_receipt",
        "rewards",
        "mismatch",
        "health",
        "changed",
        "repeat",
        "history",
        "time",
    ],
)
def test_reward_continuation_cannot_retry_the_battle(tmp_path, monkeypatch, case):
    source, out, s = _example(tmp_path, monkeypatch)
    if case == "old":
        monkeypatch.setattr(repair, "now", lambda: 8200.0)
    if case == "reboot":
        monkeypatch.setattr(repair, "game_start", lambda: 800.0)
    if case == "not_observed":
        monkeypatch.setattr(reward, "current_panel", lambda *_: False)
    if case == "pressed":
        s["battle_events"][0]["damage_fallback"]["start_input"] = "sent"
    if case == "other_stage":
        s["recovery"]["repair"]["kind"] = "other"
    if case == "owner":
        s["advisor_source"] = "other"
    if case == "no_receipt":
        repair._path(s["recovery"]["repair"]).unlink()
    if case == "rewards":
        s["modules_after"] = 72
    if case == "mismatch":
        s["entry_starlight"] = 621
    if case == "health":
        s["modules_before"] = 14
    if case == "history":
        s["owned_gifts"] = []
    if case == "time":
        s["interrupted_at"] = 80.0
    write_json(source / "cycle_summary.json", s)

    def read():
        return rc.checkpoint(source, "farm_hard", 2, "value")

    if case not in ("ok", "changed", "repeat"):
        with pytest.raises(rc.RecoveryDenied):
            read()
        return
    receipt = read()
    assert receipt["repair"]["kind"] == "encounter_reward"
    out.mkdir()
    if case == "changed":
        monkeypatch.setattr(reward, "current_panel", lambda *_: False)
        with pytest.raises(rc.RecoveryDenied):
            repair.land(source, out, receipt, _panel(), ":2", None, None, 20)
        assert not repair._path(receipt["repair"]).exists()
        return
    monkeypatch.setattr(rc, "time", SimpleNamespace(time=lambda: 1001.0))
    assert repair.land(source, out, receipt, _panel(), ":2", None, None, 20) == (True, 77)
    assert receipt["reward_only_landing"] is True
    assert repair._path(s["recovery"]["repair"]).exists()
    with pytest.raises(rc.RecoveryDenied):
        read()
    adv = SimpleNamespace(owned_gifts=[], trial_ledger=dict(offense_level=0), current_pack_name="")
    adv.record_acquired_gift = lambda gift, source: adv.owned_gifts.append(gift)
    assert rc.restore_advisor(adv, source, out, receipt)
    assert (
        adv.owned_gifts == ["简历"]
        and adv.trial_ledger == s["trial_ledger"]
        and adv.confirmed_pack == (3, "破坏性外力")
    )
