"""A reconnected shop may have multiple read-only checks between real dispatches."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
from scripts.ops.mirror_report import review_cycle
from scripts.ops.mirror_state import read_json, write_json


def stamp(path: Path, at: int) -> None:
    path.write_bytes(b"receipt")
    os.utime(path, (at, at))


def fusion_runs(root: Path) -> tuple[Path, Path, Path, dict]:
    from scripts.ops.mirror_recovery import FUSION_STOP, checkpoint

    first, probe, final = [root / "mirror_loop" / f"run_20260101_00000{i}" for i in range(3)]
    for path in (first, probe, final):
        path.mkdir(parents=True)
    common = dict(mode="endless_15f", team=2, gift_systems=["bleed", "charge"], starlight_preset="full_3",
                  entry_starlight=1221, modules_before=108, starlight_after=None)
    before = dict(scene="shop", floor=12, progress_seq=12, started_at=100, last_progress_at=490,
                  last_touch_at=499, detail="in_shop step", modules_before=108)
    write_json(first / "last_progress.json", before)
    stamp(first / "verified_opening.png", 105)
    ledger = DecisionLedger(first)
    ledger.record(12, "pack", refresh=False, candidate="插翅虎")
    ledger.record(12, "pack_exit", left_screen=True, title="插翅虎")
    ledger.record(12, "route", path=["shop"], enter_clicked=True, direction="U")
    ledger.record(12, "shop_open", amount=2600)
    ledger.record(12, "purchase", before=2600, after=2420, gift="护腕")
    stamp(first / "unverified_after.png", 500)
    saved = dict(**common, start_floor=0, max_floor=12, outcome=FUSION_STOP, owned_gifts=["护腕"],
                 error_detail="已提交一次充能配方，未核实永动机回执，不重复提交", modules_after=None,
                 elapsed_sec=400, opening_cost=930, floor_decisions=compact_decisions(first),
                 battle_events=[dict(floor=11, elapsed_sec=200, battle_restarts=0, stalled=False)])
    write_json(first / "cycle_summary.json", saved)
    os.utime(first / "cycle_summary.json", (501, 501))
    write_json(first / "handoff_packet.json", dict(timestamp=501, last_progress=before, max_floor=12,
                                                  outcome=FUSION_STOP, mode="endless_15f"))
    write_json(probe / "cycle_summary.json", dict(mode="endless_15f", team=2, outcome="recovery_denied",
                                                 timestamp="t", error_detail="历史画面无法核实为同一暂停商店"))
    os.utime(probe / "cycle_summary.json", (520, 520))
    receipt = dict(checkpoint(first, "endless_15f", 2, "full_3"), confirmed_at=560, resumed_scene="shop", gap_sec=70)
    write_json(final / "recovery.json", receipt)
    stamp(final / "resume_before.png", 561)
    stamp(final / "unverified_receipt.png", 677)
    stamp(final / "lobby_after.png", 680)
    write_json(final / "last_progress.json", dict(started_at=562, last_progress_at=675, floor=14,
                                                 scene="extreme_battle", modules_before=108))
    ledger = DecisionLedger(final)
    ledger.record(12, "shop_open", amount=2420)
    ledger.record(12, "shop_close", amount=2420)
    s = dict(**common, max_floor=14, start_floor=12, advisor_source=first.name, recovery=receipt,
             modules_after=103, elapsed_sec=125, opening_cost=0, pass_coins=30, last_map_starlight=415,
             telemetry=dict(defeats=1, hopeless_aborts=0), outcome="exception:cannotOperateGameError",
             error_detail="无法核实奖励回执，保留当前画面",
             battle_events=[dict(floor=14, elapsed_sec=85, stalled=True, battle_restarts=1)])
    write_json(final / "cycle_summary.json", s)
    os.utime(final / "cycle_summary.json", (680, 680))
    return first, probe, final, s


def test_fusion_receipt_includes_original_clock_and_single_shop_charge(tmp_path):
    first, probe, final, summary = fusion_runs(tmp_path)
    review = review_cycle(final, summary)
    assert review == review_cycle(final, summary, reuse=True)
    assert review["elapsed_sec"] == 125 and review["resources"]["starlight_after"] is None
    assert review["outcome"] == summary["outcome"]
    part, = review["before_recovery"]
    assert part["run"] == first.name
    assert part["shop_stop"]["entrance_checks"] == [probe.name]
    assert part["shop_stop"]["paid_balance"] == 2420
    linked = review["linked_evidence"]
    assert linked["observed_window_sec"] == 580
    assert linked["segments"] == linked["battle_samples"] == 2
    assert linked["battle_sample_sec"] == 285 and linked["slowest_battle"]["elapsed_sec"] == 200
    assert linked["confirmed_debits"] == dict(count=1, spent=180)
    assert linked["restarts"] == 1


@pytest.mark.parametrize("case", ["source", "late", "denial", "active", "relabeled", "symlink", "modules",
                                  "paid", "broken_shelf", "clock", "receipt", "changed_source", "new_profile", "bonus"])
def test_fusion_review_drops_conflicting_links_even_on_reuse(tmp_path, case):
    first, probe, final, summary = fusion_runs(tmp_path)
    initial = review_cycle(final, summary)
    assert "linked_evidence" in initial
    if case == "source":
        summary["advisor_source"] = probe.name
    elif case == "late":
        stamp(final / "resume_before.png", 569)
    elif case == "denial":
        os.utime(probe / "cycle_summary.json", (562, 562))
    elif case == "active":
        write_json(probe / "last_progress.json", dict(floor=12))
    elif case == "relabeled":
        write_json(probe / "cycle_summary.json", {})
    elif case == "symlink":
        (first / "unverified_after.png").unlink()
        (first / "unverified_after.png").symlink_to(final / "resume_before.png")
    elif case == "modules":
        summary["modules_before"] = 113
    elif case == "paid":
        summary["recovery"]["paid_shop_balance"] = 123
        write_json(final / "recovery.json", summary["recovery"])
    elif case == "broken_shelf":
        DecisionLedger(final).record(12, "shop_open", amount=2400)
    elif case == "clock":
        write_json(first / "handoff_packet.json", {})
    elif case == "receipt":
        write_json(final / "recovery.json", {})
    elif case == "changed_source":
        DecisionLedger(first).record(12, "shop_open", amount=2420)
    elif case == "new_profile":
        summary["gift_systems"] = ["bleed", "slash"]
    elif case == "bonus":
        summary["recovery"]["charge_bonus"] = True
        write_json(final / "recovery.json", summary["recovery"])
    checked = review_cycle(final, summary, reuse=True)
    assert checked["run"] == final.name and "linked_evidence" not in checked
    assert "before_recovery" not in checked


@pytest.mark.parametrize("case", ["no_offer", "unverified", "amount", "stale", "no_loss"])
def test_unverified_exit_never_yields_a_whole_run_duration(tmp_path, case):
    _, _, last, summary = fusion_runs(tmp_path)
    if case == "no_offer":
        (last / "unverified_receipt.png").unlink()
    elif case == "unverified":
        summary["modules_after"] = None
    elif case == "amount":
        summary["modules_after"] = 100
    elif case == "stale":
        stamp(last / "lobby_after.png", 480)
    elif case == "no_loss":
        summary["telemetry"]["defeats"] = 0
    review = review_cycle(last, summary)
    assert "observed_window_sec" not in review["linked_evidence"]


def example(tmp_path: Path, *, timeout: bool) -> tuple[Path, Path, Path, dict]:
    root = tmp_path / "mirror_loop"
    source, landing, denied, run = [root / f"run_20260101_00000{i}" for i in range(4)]
    for p in (source, landing, denied, run):
        p.mkdir(parents=True)
    common = dict(mode="endless_15f", team=2, starlight_preset="full_3", entry_starlight=1221)
    beat = dict(floor=9, started_at=100, last_progress_at=500, progress_seq=7,
                scene="shop", modules_before=105, detail="buy_gifts pass 1")
    write_json(source / "last_progress.json", beat)
    stamp(source / "verified_opening.png", 102)
    stamp(source / "starlight_entry.png", 101)
    ledger = DecisionLedger(source)
    ledger.record(9, "pack", candidate="地狱鸡", refresh=False)
    ledger.record(9, "pack_exit", title="地狱鸡", left_screen=True)
    ledger.record(9, "route", path=["shop"], direction="M", enter_clicked=True)
    ledger.record(9, "shop_open", amount=1800)
    ledger.record(9, "skill_replacement", before=1800, after=1700)
    ledger.record(9, "skill_replacement", before=1700, after=1500)
    if timeout:
        ledger.record(9, "party_heal", before=1500, after=None)
        ledger.record(9, "shop_open", amount=1500)
    else:
        ledger.record(9, "party_heal", before=1500, after=1400, quote=100)
        ledger.record(9, "purchase", before=1400, after=1200, gift="礼物")
    state = "stuck_stale_heartbeat" if timeout else "game_lost"
    interrupt = 1000 if timeout else None
    orig = dict(**common, outcome=state, start_floor=0, max_floor=9, modules_before=105,
                modules_after=None, interrupted_at=interrupt, stalled_scene="shop" if timeout else None,
                floor_decisions=compact_decisions(source), battle_events=[dict(floor=8, elapsed_sec=300)])
    write_json(source / "cycle_summary.json", orig)
    os.utime(source / "cycle_summary.json", (1002, 1002))
    if timeout:
        write_json(source / "handoff_packet.json", dict(outcome=state, max_floor=9, mode=common["mode"],
                   timestamp=1000, last_progress=dict(beat, is_stale=True, stale_sec=500)))
        stamp(source / "stuck_watchdog.png", 1001)
    receipt = dict(source=source.name, team=2, floor=9, mode=common["mode"], preset="full_3",
                   entry_starlight=1221, modules_before=105, started_at=100, last_progress_at=500,
                   interrupted_at=interrupt, last_scene="shop", confirmed_pack="地狱鸡", attempt=1,
                   skip_skill_floor=9 if timeout else None, last_wave_turn=None)
    if timeout:
        receipt.update(timeout_shop_slots=[0, 2], heal_unconfirmed=True, skill_balance=1500)
    menu = dict(receipt, infinity_menu=True, menu_verified_at=1100, continue_position=[1280, 790])
    if timeout:
        menu["landing_modules"] = 106
    write_json(landing / "recovery.json", menu)
    rejection = dict(mode=common["mode"], team=2, outcome="recovery_denied", error_detail="继续后未确认原局落点")
    write_json(landing / "cycle_summary.json", rejection)
    write_json(denied / "cycle_summary.json", dict(rejection, error_detail="商店续局的主题或地图资源不符"))
    for i, name in enumerate(("lobby_before", "recover_lobby", "recover_menu", "recover_dialog", "recover_after")):
        stamp(landing / f"{name}.png", 1093 + 2 * i)
    receipt.update(landing_source=landing.name, landing_modules=106, menu_verified_at=1100,
                   confirmed_at=1150, gap_sec=650, resumed_scene="mirror_map" if timeout else "shop")
    if timeout:
        receipt.update(recovery_sec=150, map_starlight=397, map_coins=1312)
        stamp(run / "recover_map.png", 1149)
    else:
        receipt.update(paid_shop_balance=1200)
        stamp(run / "recover_after.png", 1149)
        DecisionLedger(run).record(9, "shop_open", amount=1200)
    stamp(run / "resume_before.png", 1151)
    stamp(run / "lobby_after.png", 1450)
    write_json(run / "last_progress.json", dict(started_at=1152, last_progress_at=1445, modules_before=106))
    write_json(run / "recovery.json", receipt)
    summary = dict(**common, recovery=receipt, advisor_source=source.name, modules_before=106, modules_after=100,
                   start_floor=9, max_floor=15, outcome="completed", elapsed_sec=301, opening_cost=0,
                   battle_events=[dict(floor=10, elapsed_sec=30)])
    return source, landing, run, summary


@pytest.mark.parametrize("timeout", [False, True])
def test_shop_history_carries_the_earlier_fights_without_adding_missing_debits(tmp_path, timeout):
    source, landing, run, summary = example(tmp_path, timeout=timeout)
    result = review_cycle(run, summary)
    linked = result["linked_evidence"]
    assert linked["segments"] == 2 and linked["battle_samples"] == 2
    assert linked["slowest_battle"]["run"] == source.name
    assert linked["confirmed_debits"]["spent"] == (300 if timeout else 600)
    assert linked["unconfirmed_debits"] == int(timeout)
    assert result["elapsed_sec"] == 301 and result["resources"]["modules_before"] == 106
    stop = result["before_recovery"][0]["shop_stop"]
    assert stop["last_progress_to_resume_sec"] == 650
    if timeout:
        assert stop["unattributed_drop"] == 188
    else:
        assert "unattributed_drop" not in stop
    assert linked["observed_window_sec"] == 1350
    assert review_cycle(run, summary, reuse=True) == result
    (landing / "recover_dialog.png").unlink()
    assert "linked_evidence" not in review_cycle(run, summary, reuse=True)


@pytest.mark.parametrize("fault", ["progress", "different", "moved", "changed", "duplicate", "floor",
                                    "wrong_team", "debit", "entry", "wrong_source", "after", "clock", "pack",
                                    "missing", "unrelated", "evidence", "settled", "malformed"])
def test_unverified_intervals_never_join_two_cycles(tmp_path, fault):
    source, landing, run, summary = example(tmp_path, timeout=True)
    denied = landing.parent / "run_20260101_000002"
    if fault == "progress":
        write_json(denied / "last_progress.json", dict(scene="battle"))
    if fault == "different":
        write_json(denied / "cycle_summary.json", dict(outcome="completed"))
    if fault == "moved":
        summary["recovery"]["map_coins"] = 1501
    if fault == "changed":
        summary["recovery"]["gap_sec"] = 640
    if fault == "duplicate":
        write_json(denied / "recovery.json", summary["recovery"])
    if fault == "floor":
        summary["start_floor"] = 8
    if fault == "wrong_team":
        summary["team"] = 1
    if fault == "debit":
        summary["modules_before"] = 104
    if fault == "entry":
        summary["entry_starlight"] = 1222
    if fault == "wrong_source":
        summary["advisor_source"] = "../unsafe"
    if fault == "after":
        summary["opening_cost"] = 930
    if fault == "clock":
        stamp(run / "resume_before.png", 999)
    if fault == "pack":
        summary["recovery"]["confirmed_pack"] = "其他"
    if fault == "missing":
        (source / "handoff_packet.json").unlink()
    if fault == "unrelated":
        summary["recovery"]["landing_source"] = denied.name
    if fault == "settled":
        saved = read_json(source / "cycle_summary.json")
        write_json(source / "cycle_summary.json", dict(saved, modules_after=101))
    if fault == "malformed":
        summary["recovery"]["landing_modules"] = []
    if fault != "evidence":
        write_json(run / "recovery.json", summary["recovery"])
    else:
        (run / "recovery.json").unlink()
    result = review_cycle(run, summary)
    assert result["battle_samples"] == 1 and "linked_evidence" not in result


@pytest.mark.parametrize("issue", [
    "ok", "dialog", "quantity", "second", "owner", "wrong_floor", "wrong_label", "wrong_location", "weak",
    "not_paid", "changed", "other_game", "danger", "no_header", "missing", "same_name", "click", "moved",
])
def test_farm_reentry_matches_only_the_exact_sold_gift(tmp_path, issue, monkeypatch):
    from scripts.ops import mirror_recovery as rec

    source = tmp_path / "farm_20261220_214554"
    source.mkdir()
    info = dict(source=source.name, mode="farm_hard", floor=2, team=1, skip_skill_floor=2, last_scene="shop",
                entry_starlight=926, preset="value", modules_before=88)
    receipt = dict(kind="purchase", before=456, after=301, cost=155, gift="简历")
    refusal = dict(slot=0, before=301, offer=["替换鸿璐的技能", 120], reason="当前余额未读清")
    shop = dict(entry=556, exit=None, returned=False, unconfirmed=1, skill_refusal=refusal, debits=[
        dict(kind="party_heal", before=556, after=456, cost=100), receipt])
    if issue == "not_paid":
        receipt["cost"] = 145
    if issue == "wrong_label":
        receipt["gift"] = "护腕"
    if issue == "changed":
        refusal["before"] += 1
    if issue == "other_game":
        info["mode"] = "endless_15f"
    if issue == "wrong_floor":
        info["floor"] = 3
    write_json(source / "floor_decisions.json", dict(run=source.name, floors=[dict(floor=2, shops=[shop], routes=[dict(path=["shop"], enter_clicked=True)])]))
    words = [("商店", 514, 248), ("301", 1186, 272), ("替换鸿璐的技能", 1250, 683), ("已购买", 1557, 764),
             ("简历", 1556, 993), ("离开", 2268, 1297), ("治疗罪人", 432, 948), ("合成饰品", 570, 783),
             ("刷新", 2031, 245)]
    items = [dict(text=w, cx=x, cy=y, score=.99) for w, x, y in words]
    if issue in ("dialog", "quantity", "second", "same_name", "click"):
        items.append(dict(text={"dialog": "确认", "quantity": "300", "second": "已购买",
                               "same_name": "简历", "click": "购买"}[issue], cx=1186, cy=272, score=.99))
    if issue == "wrong_location":
        items[3]["cy"] += 70
    if issue == "moved":
        items[4]["cx"] += 305
    if issue == "weak":
        items[3]["score"] = .72
    if issue in ("no_header", "missing"):
        items.pop(0 if issue == "no_header" else 4)
    screen = dict(ocr_items=items, image_size=[2560, 1440], scene="shop", display=":2", display_alive=True,
                  source="live_display", processes=dict(limbus=[1], ops_runners=[1] if issue == "owner" else []),
                  danger_flags=["unknown"] if issue == "danger" else [])
    with pytest.raises(rec.RecoveryDenied):
        rec.check_screen(screen)
    assert rec._sold_farm_gift(source, info, screen) == ((301, "简历", 1558) if issue == "ok" else None)
    if issue != "ok":
        return
    from copy import deepcopy

    run = tmp_path / "farm_20261221_091000"
    run.mkdir()
    for fault in ("stale", "change", "modal", "other_window", "wrong_game", "source_changed", "clean"):
        probe = dict(info)
        second = screen if fault == "stale" else deepcopy(screen)
        if fault == "change":
            second["ocr_items"][1]["text"] = "302"
        if fault == "modal":
            second["ocr_items"].append(dict(text="确定", cx=1200, cy=688, score=.99))
        if fault == "other_window":
            second["display"] = ":3"
        starts = iter([31, 32 if fault == "wrong_game" else 31])
        monkeypatch.setattr(rec, "current_game_start", lambda **kw: next(starts))
        monkeypatch.setattr(rec, "inspect_screen", lambda **kw: (second, 0))
        monkeypatch.setattr(rec, "checkpoint", lambda *args: {"floor": 3 if fault == "source_changed" else 2})
        if fault != "clean":
            with pytest.raises(rec.RecoveryDenied):
                rec._confirm_sold_farm_gift(probe, run, ":2", screen)
            assert "paid_shop_balance" not in probe
        else:
            assert rec._confirm_sold_farm_gift(probe, run, ":2", screen)
            assert probe["paid_shop_balance"] == 301


@pytest.mark.parametrize("issue", [
    "ok", "duplicate", "stars", "formation", "recipe", "prompt", "balance", "quote", "purchase", "paid",
    "stale", "remaining", "missing", "unexpected", "wrong_gift", "mismatched",
])
def test_tremor_bonus_only_reconciles_the_original_paid_shop(tmp_path, issue):
    from scripts.ops import mirror_recovery as recovery

    source, _, _, _ = fusion_runs(tmp_path)
    saved = read_json(source / "cycle_summary.json")
    gifts = ["护腕", "震颤耦合"]
    if issue == "duplicate":
        gifts.insert(0, "翻新的商品")
    if issue == "wrong_gift":
        gifts.reverse()
    saved.update(team=3, formation_number=2 if issue == "formation" else 3,
                 gift_systems=["charge", "tremor"], last_map_starlight=None if issue == "stars" else 342,
                 interrupted_at=460 if issue == "stale" else 499.5, owned_gifts=gifts,
                 error_detail="未核实残影奖励或返回合成页，保留画面，停止后续合成")
    path = source / "floor_decisions.json"
    record = read_json(path)
    record["floors"][-1]["routes"][-1]["map_alive"] = 12
    shop, = record["floors"][-1]["shops"]
    shop["debits"].append(dict(kind="purchase", before=2420, after=2219, cost=201, gift="", selection=None))
    prompt = dict(method="system", recipe="tremor_hard_1.png", gift="震颤耦合")
    shop.update(fusion_prompts=[prompt], unconfirmed=1, unconfirmed_actions=[
        dict(kind="normal_refresh", before=2219, after=None, quote=0, shelf_changed=False)])
    action, = shop["unconfirmed_actions"]
    if issue == "recipe":
        prompt["recipe"] = "other"
    if issue == "prompt":
        shop["fusion_prompts"].append(prompt)
    if issue == "balance":
        shop["debits"][1]["after"] = 2218
    if issue == "quote":
        action["quote"] = 1
    if issue == "paid":
        action["after"] = 2209
    if issue == "purchase":
        action["kind"] = "purchase"
    if issue == "remaining":
        action["before"] -= 1
    if issue == "missing":
        del shop["unconfirmed_actions"]
    if issue == "unexpected":
        shop["debits"][0]["gift"] = "未入账的饰品"
    write_json(path, record)
    if issue != "mismatched":
        saved["floor_decisions"] = compact_decisions(source)
    write_json(source / "cycle_summary.json", saved)
    if issue == "ok":
        info = recovery.checkpoint(source, "endless_15f", 3, "full_3")
        assert info["discount_bonus"] and info["fusion_stop"] and info["skip_skill_floor"] == 12
        assert info["paid_shop_balance"] == 2219 and info["bonus_stars"] == 342
        assert "pending_charge" not in info and "paid_items" not in info
        assert read_json(path) == record
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(source, "endless_15f", 3, "full_3")


@pytest.mark.parametrize("issue", ["ok", "duplicate", "payment", "stars", "confidence", "position", "danger", "scene"])
@pytest.mark.parametrize("poise,rebate", [(False, False), (True, False), (False, True)])
def test_check_bonus_screen_is_unique_and_free(issue, poise, rebate):
    from scripts.ops.mirror_recovery import _bonus_panel

    fields = [("合成E.G.O饰品", 1282, 212), ("本342", 2039, 211), ("合成指南", 1921, 323),
              ("按等级排序", 2148, 324), ("获得E.G.O饰品！", 1265, 366),
              ("商店强化E.G.O饰品所需经费减少30%", 1392, 527), ("翻新的商品", 821, 896),
              ("预期结果", 492, 934), ("确认", 1293, 1068)]
    if poise:
        fields[5:7] = [("回合结束时，8呼吸法强度高于20级的友方单", 1465, 526),
                       ("位消耗1级%呼吸法强度并获得1层呼吸法", 1435, 577), ("天使所私", 822, 894)]
    if rebate:
        fields[5:7] = [("在商店进行强化时，以20%的概率返还消耗的经", 1475, 527),
                       ("费。", 1107, 578), ("返利礼券", 822, 894)]
        fields.extend([("CUSTOM LANGUAGE", 2468, 1421), ("Sh 05e5h E52", 872, 1345)])
    items = [dict(text=text, cx=x, cy=y, score=.99) for text, x, y in fields]
    if rebate:
        items[1]["score"] = .8016
        items.extend([dict(text="开", cx=2268, cy=1304, score=.55), dict(text="Sh记", cx=1714, cy=1345, score=.61)])
    confirm = next(i for i in items if i["text"] == "确认")
    if poise:
        items[1]["score"] = .7333
    if issue == "duplicate":
        items.append(confirm)
    if issue == "payment":
        items.append(dict(text="消耗", cx=1366, cy=1358, score=.98))
    if issue == "position":
        confirm["cx"] += 120
    if issue == "confidence":
        confirm["score"] = .76
    scene = "battle" if poise else "shop"
    screen = dict(image_size=[2560, 1440], scene=scene if issue != "scene" else "unknown",
                  danger_flags=["has_abandon_button"] if issue == "danger" else [], ocr_items=items)
    assert _bonus_panel(screen, 343 if issue == "stars" else 342, poise=poise, rebate=rebate) == (issue == "ok")
    assert not _bonus_panel(screen, 342, poise=not poise)
    assert not _bonus_panel(dict(screen, wave_hint="WAVE 1/1"), 342, poise=poise, rebate=rebate)


@pytest.mark.parametrize("fault", [
    "ok", "wrong_floor", "wrong_team", "duplicate", "charge", "refresh", "receipt", "wrong_pack",
    "unpaid", "gift", "wrong_opening", "missing", "skill", "early", "payment", "fresh", "clock",
])
def test_early_insulator_reward_needs_original_full_opening_and_balanced_debits(tmp_path, monkeypatch, fault):
    from scripts.ops import mirror_credit as credit
    from scripts.ops import mirror_recovery as rec

    run = tmp_path / "mirror_loop/run_20261221_145910"
    floor = 3 if fault == "wrong_floor" else 2
    beat = dict(scene="shop", floor=floor, progress_seq=15, started_at=100, last_progress_at=412,
                last_touch_at=490, detail="in_shop step", modules_before=92)
    write_json(run / "last_progress.json", beat)
    stamp(run / "unverified_after.png", 500)
    stamp(run / "starlight_entry.png", 101)
    if fault != "missing":
        stamp(run / "verified_opening.png", 99 if fault == "early" else 103)
    monkeypatch.setattr(credit, "_ocr", lambda p: p.name)
    monkeypatch.setattr(credit, "_opening", lambda page, amount: amount == 1179 and
                        (fault != "wrong_opening" or page != "verified_opening.png"))
    book = DecisionLedger(run)
    book.record(floor, "pack", refresh=False, candidate="情感压迫")
    book.record(floor, "pack_exit", left_screen=True, title="其他" if fault == "wrong_pack" else "情感压迫")
    book.record(floor, "route", path=["shop"], direction="M", enter_clicked=True, map_alive=12)
    book.record(floor, "shop_open", amount=1138)
    book.record(floor, "skill_replacement", before=1138, after=1018, selection=dict(sinner="良秀", source="shelf"))
    book.record(floor, "skill_replacement", before=1018, after=778, selection=dict(sinner="堂吉诃德", source="search"))
    book.record(floor, "party_heal", before=778, after=678, quote=100)
    book.record(floor, "purchase", before=678, after=522, gift="不间断电源装置")
    book.record(floor, "purchase", before=521 if fault == "payment" else 522, after=375, gift="解除限制的除颤仪")
    book.record(floor, "purchase", before=375, after=214, gift="" if fault == "unpaid" else "护腕")
    if fault == "refresh":
        book.record(floor, "normal_refresh", before=214, after=None, quote=0)
    if fault == "skill":
        book.record(floor, "skill_refusal", before=214, offer=["替换良秀的技能", 120], slot=0, reason="不明")
    book.record(floor, "fusion_prompt", method="system", recipe="other" if fault == "charge" else "charge_1.png",
                gift="其他" if fault == "receipt" else "绝缘子")
    gifts = ["微型电线杆", "不间断电源装置", "解除限制的除颤仪", "护腕", "绝缘子"]
    if fault == "duplicate":
        gifts.insert(0, "天使所私")
    if fault == "gift":
        gifts.pop(0)
    saved = dict(mode="endless_15f", team=3, formation_number=2 if fault == "wrong_team" else 3,
                 starlight_preset="full_3", entry_starlight=1179, modules_before=92, modules_after=None,
                 opening_cost=0 if fault == "fresh" else 930, last_map_starlight=324, gift_systems=["charge", "tremor"],
                 start_floor=0, max_floor=floor, outcome=rec.FUSION_STOP, interrupted_at=450 if fault == "clock" else 499,
                 owned_gifts=gifts, floor_decisions=compact_decisions(run),
                 error_detail="未核实残影奖励或返回合成页，保留画面，停止后续合成")
    write_json(run / "cycle_summary.json", saved)
    if fault == "ok":
        result = rec.checkpoint(run, "endless_15f", 3, "full_3")
        assert result["poise_bonus"] and result["fusion_stop"] and result["skip_skill_floor"] == 2
        assert result["paid_shop_balance"] == 214 and result["bonus_stars"] == 324
        assert "pending_charge" not in result and "discount_bonus" not in result
    else:
        with pytest.raises(rec.RecoveryDenied):
            rec.checkpoint(run, "endless_15f", 3, "full_3")


@pytest.mark.parametrize("fault", ["ok", "mixed", "missing", "different", "unpaid", "fresh", "other", "clock",
                                   "heal", "wrong_cost", "star", "receipt", "pack", "newer", "changed_team"])
def test_unreadable_charge_then_mist_preconditions(tmp_path, monkeypatch, fault):
    from scripts.ops import mirror_credit as credit
    from scripts.ops import mirror_recovery as rec

    parent = tmp_path / "mirror_loop"
    first, run = [parent / f"run_20261222_{s}" for s in ("125406", "132059")]
    base = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge", "tremor"],
                starlight_preset="full_3", entry_starlight=1159, modules_before=65, modules_after=None)
    write_json(first / "cycle_summary.json", dict(base, outcome="running", start_floor=0,
                                                  team=2 if fault == "changed_team" else 3))
    write_json(first / "last_progress.json", dict(floor=3, scene="theme_pack", progress_seq=40, modules_before=65,
                                                  started_at=100, last_touch_at=386, last_progress_at=386))
    stamp(first / "starlight_entry.png", 103)
    if fault != "missing":
        stamp(first / "verified_opening.png", 105)
    monkeypatch.setattr(credit, "_ocr", lambda path: path.name)
    monkeypatch.setattr(credit, "_opening", lambda page, value: value == 1159 and fault != "different")
    if fault == "newer":
        (parent / "run_20261222_130001").mkdir()
    write_json(run / "last_progress.json", dict(scene="shop", floor=4, progress_seq=47, started_at=400,
                                               last_progress_at=620, last_touch_at=671, detail="in_shop step",
                                               modules_before=65))
    stamp(run / "resume_before.png", 396)
    stamp(run / "unverified_after.png", 680)
    book = DecisionLedger(run)
    book.record(4, "pack", refresh=False, candidate="电闪雷鸣")
    book.record(4, "pack_exit", left_screen=True, title="其他" if fault == "pack" else "电闪雷鸣")
    book.record(4, "route", path=["shop"], direction="D", enter_clicked=True, map_alive=12)
    book.record(4, "shop_open", amount=971)
    book.record(4, "skill_replacement", before=971, after=731, selection=dict(sinner="堂吉诃德", source="search"))
    book.record(4, "party_heal", before=730 if fault == "heal" else 731, after=None)
    book.record(4, "purchase", before=731, after=476, gift="安息之地")
    book.record(4, "purchase", before=475 if fault == "wrong_cost" else 476, after=278, gift="1B型八角螺栓")
    book.record(4, "purchase", before=278, after=19, gift="撕裂的血囊")
    book.record(4, "fusion_prompt", method="system", recipe="charge_hard_1.png" if fault != "other" else "charge_1.png",
                gift="第一类永动机" if fault == "receipt" else None)
    gifts = ["安息之地", "1B型八角螺栓", "撕裂的血囊", "充能式手套", "物理屏蔽力场"]
    if fault == "mixed":
        gifts.append("烟霾与铁丝网")
    if fault == "unpaid":
        gifts.pop(2)
    saved = dict(base, start_floor=3, opening_cost=0, advisor_source=None if fault == "fresh" else first.name,
                 last_map_starlight=None if fault == "star" else 298, max_floor=4, outcome=rec.FUSION_STOP,
                 interrupted_at=590 if fault == "clock" else 679, owned_gifts=gifts, floor_decisions=compact_decisions(run),
                 error_detail="未核实残影奖励或返回合成页，保留画面，停止后续合成")
    write_json(run / "cycle_summary.json", saved)
    if fault == "ok":
        info = rec.checkpoint(run, "endless_15f", 3, "full_3")
        assert info["mist_receipt"] and info["fusion_stop"] and info["skip_skill_floor"] == 4
        assert info["paid_shop_balance"] == 19 and info["bonus_stars"] == 298
        assert not info.get("pending_charge") and not info.get("charge_bonus")
    else:
        with pytest.raises(rec.RecoveryDenied):
            rec.checkpoint(run, "endless_15f", 3, "full_3")


@pytest.mark.parametrize("fault", ["ok", "missing", "extra", "wrong", "weak", "battle", "dialog", "coins"])
def test_mist_panel_is_a_single_identified_receipt(fault):
    from scripts.ops.mirror_fusion_receipt import mist_panel

    texts = [("合成E.G.O饰品", 1282, 212), ("合成指南", 1921, 323), ("按等级排序", 2148, 324),
             ("获得E.G.O饰品！", 1265, 366), ("友方单位通过技能效果使敌方单位增加的流血", 1473, 527),
             ("强度变为2倍。", 1192, 579), ("回合结束时，使带有流血或特殊流血的敌方单", 1474, 677),
             ("位在下回合速度值-2。", 1257, 727), ("烟霾与铁丝网", 821, 894), ("预期结果", 492, 934),
             ("确认", 1293, 1068), ("CUSTOM LANGUAGE", 2468, 1421)]
    if fault == "missing":
        texts.pop(6)
    if fault == "extra":
        texts.append(("消耗", 1000, 1150))
    if fault == "wrong":
        texts[8] = ("血雾", 821, 894)
    if fault == "coins":
        texts.append(("299", 2068, 210))
    screen = dict(image_size=[2560, 1440], scene="battle", danger_flags=[],
                  wave_hint="WAVE 1/1" if fault == "battle" else None,
                  ocr_items=[dict(text=t, cx=x, cy=y, score=.82 if fault == "weak" else .99) for t, x, y in texts])
    if fault == "dialog":
        screen["danger_flags"].append("has_abandon_button")
    assert mist_panel(screen, 298) == (fault == "ok")


@pytest.mark.parametrize("fault", ["ok", "wrong_source", "nonzero", "missing", "duplicate", "wrong_team", "tampered"])
def test_review_can_cross_a_verified_reload_after_a_fusion_stop(tmp_path, fault):
    from scripts.ops.mirror_report import _review_history

    first, probe, retired, summary = fusion_runs(tmp_path)
    summary.update(formation_number=2, outcome="running", modules_after=None, elapsed_sec=0)
    summary.pop("opening_cost")
    if fault == "tampered":
        summary["opening_cost"] = 930
    write_json(retired / "cycle_summary.json", summary)
    write_json(retired / "last_progress.json", dict(started_at=562, last_progress_at=670, last_touch_at=670,
               floor=14, scene="theme_pack", modules_before=108, progress_seq=88))
    source = probe if fault == "wrong_source" else first
    team = 3 if fault == "wrong_team" else 2
    cost = 930 if fault == "nonzero" else 0
    start = (f"[RECOVERY] restored advisor history from {source.name}\n"
             f"[CYCLE_START] mode=endless_15f team={team} preset=full_3 opening_cost={cost} "
             "gift_systems=bleed+charge observe_gift=False modules_before=108 max_minutes=210.0\n")
    if fault != "missing":
        retired.with_suffix(".log").write_text(start * (2 if fault == "duplicate" else 1))
    run = retired.parent / "run_20260101_000003"
    run.mkdir()
    stamp(run / "resume_before.png", 672)
    current = dict(summary, advisor_source=retired.name, start_floor=14, opening_cost=0,
                   recovery=None, outcome="timeout")
    write_json(run / "cycle_summary.json", current)
    earlier, reloads = _review_history(run, current)
    assert reloads == [retired]
    assert [d for d, _ in earlier] == ([first] if fault == "ok" else [])
    assert read_json(retired / "cycle_summary.json") == summary


@pytest.mark.parametrize("fault", ["ok", "split", "one", "wrong", "same", "stale", "open", "other",
                                   "image", "receipt", "sequence", "timestamp", "source", "no_team",
                                   "other_session", "conflicting", "late", "identical", "symlink", "further"])
def test_held_core_in_two_recorded_visits_is_only_scoring_history(tmp_path, monkeypatch, fault):
    import time

    from scripts.ops import mirror_inventory as inventory

    root = tmp_path / "recordings"
    run = tmp_path / "mirror_loop" / "run_20261222_135050"
    first = int(time.mktime(time.strptime("20261222_135050", "%Y%m%d_%H%M%S")))
    base = ["护腕", "物理屏蔽力场", "1B型八角螺栓", "简历", "避雷针", "烟霾与铁丝网", "星象盘碎片", "卡蜜拉"]
    observed = base + ["剧毒外皮", "暴雨"]
    if fault == "receipt":
        observed.append("第一类永动机")
    saved = dict(mode="endless_15f", team=3, formation_number=2 if fault == "no_team" else 3,
                 gift_systems=["charge", "tremor"], starlight_preset="full_3", owned_gifts=observed,
                 modules_before=65, entry_starlight=1159, outcome="running")
    write_json(run / "cycle_summary.json", saved)
    write_json(run / "last_progress.json", dict(floor=7, started_at=first, last_progress_at=first+550,
                                               modules_before=65 if fault != "source" else 51))
    book = DecisionLedger(run)
    for i, floor in enumerate((5, 6)):
        book.record(floor, "shop_open", amount=400)
        if fault != "open" or i == 0:
            book.record(floor, "shop_close", amount=400)
        if i and fault == "one":
            break
        session = "20261222_135327" if not i or fault != "split" else "20261222_135515"
        if fault == "other_session":
            session = "20261222_121315"
        folder = root / f"session_{session}"
        for j, view in enumerate(("list", "labels", "trial")):
            num = 10 + 10 * i + j
            at = first + 260 + 100 * i + (8 if j == 2 else 0)
            stage = f"mirror_{'trial' if j == 2 else 'recipe_gap'}_f{floor}"
            path = folder / f"{num:05}_{stage}.json"
            if j < 2:
                meta = dict(view=view, floor=floor, labels=1, targets=["第一类永动机"], below=[])
                if i and fault == "conflicting":
                    meta["labels"] = 2
            else:
                names = observed[:9 + i]
                if i and fault == "wrong":
                    names[0] = "其他"
                if i and fault == "identical":
                    names = base + ["剧毒外皮"]
                meta = dict(request=dict(floor=floor, archetype="charge",
                                         secondary_archetype="bleed" if i and fault=="other" else "tremor",
                                         owned_gifts=names, hollow_farm=False))
            when = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(at + (9 if i and fault=="timestamp" else 0)))
            write_json(path, dict(frame_index=num+int(i and fault=="sequence"), image_file=path.with_suffix(".png").name,
                                  stage=stage, metadata=meta, timestamp=when))
            os.utime(path, (at, at))
            stamp(path.with_suffix(".png"), at - (5 if i and fault=="stale" else 0))
            if i and j == 0 and fault == "symlink":
                image = path.with_suffix(".png")
                other = image.rename(image.with_suffix(".old"))
                image.symlink_to(other)
    if fault == "further":
        book.record(7, "shop_open", amount=350)
        book.record(7, "shop_close", amount=350)
        write_json(folder / "00030_mirror_recipe_gap_f7.json", dict(
            frame_index=30, metadata=dict(floor=7, view="list", targets=["第一类永动机"])))

    def recognize(a, b):
        if fault == "image" and "gap_f6" in a.name:
            return None
        return (1475 if "gap_f5" in a.name or fault == "same" else 1283, 879)

    monkeypatch.setattr(inventory, "_inventory_pair", recognize)
    assert inventory.previous_hourglass(run, 5 if fault == "late" else 7, root) == (fault in {"ok", "further"})
    assert read_json(run / "cycle_summary.json") == saved


@pytest.mark.parametrize("fault", ["ok", "already", "closed", "other", "wrong_visit", "unsafe"])
def test_inventory_and_fusion_restore_have_separate_sources(tmp_path, monkeypatch, fault):
    from types import SimpleNamespace

    from scripts.ops import mirror_inventory as inventory
    from scripts.ops import mirror_recovery as rec

    book = DecisionLedger(tmp_path)
    book.record(5, "shop_open", amount=132)
    if fault != "ok":
        book.record(5, "inventory_core", gift="其他" if fault == "other" else "第一类永动机")
    if fault != "unsafe":
        book.record(5, "shop_close", amount=132)
    gained = []
    advisor = SimpleNamespace(owned_gifts=["第一类永动机"] if fault == "already" else [],
                              record_acquired_gift=lambda name, source: gained.append((name, source)))
    monkeypatch.setattr(inventory, "previous_hourglass", lambda *args: fault == "ok")
    rec._restore_fusion_history(advisor, tmp_path, 4 if fault == "wrong_visit" else 6)
    assert gained == ([("第一类永动机", "inventory_resume")] if fault in ("ok", "closed") else [])


@pytest.mark.parametrize("fault", ["ok", "wrong_pack", "wrong_team", "opening", "gift", "duplicate", "receipt",
                                    "history", "clock", "spent", "other", "low", "missing", "stale", "unconfirmed"])
def test_rebate_stop_requires_original_fifth_shop_and_matching_debits(tmp_path, monkeypatch, fault):
    from PIL import Image

    from scripts.ops import inspect_screen, mirror_credit
    from scripts.ops import mirror_recovery as rec

    run = tmp_path / "mirror_loop/run_20261228_111658"
    beat = dict(scene="shop", floor=5, progress_seq=15, started_at=100, last_progress_at=412,
                last_touch_at=490, detail="in_shop step", modules_before=63)
    write_json(run / "last_progress.json", beat)
    stamp(run / "unverified_after.png", 500)
    stamp(run / "starlight_entry.png", 101)
    stamp(run / "verified_opening.png", 103)
    monkeypatch.setattr(mirror_credit, "_ocr", lambda p: ([], (2560, 1440)))
    monkeypatch.setattr(mirror_credit, "matched_push_opening", lambda *args: fault != "opening")
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda im, quiet: [
        dict(text="其他" if fault == "other" else "膏血", score=.87 if fault == "low" else .98, cx=70, cy=36)])
    book = DecisionLedger(run)
    title = "其他" if fault == "wrong_pack" else "区的奇"
    book.record(5, "pack", refresh=False, candidate=title)
    book.record(5, "pack_exit", left_screen=True, title=title)
    book.record(5, "route", path=["shop"], direction="M", enter_clicked=True, map_alive=12)
    book.record(5, "shop_open", amount=1155)
    book.record(5, "skill_replacement", before=1155, after=1035, selection=dict(sinner="以实玛利", source="shelf"))
    book.record(5, "party_heal", before=1035, after=935, quote=100)
    shot = Image.new("L", (2560, 1440))
    book.record(5, "purchase", before=935, after=735, gift="", purchase_frames=(shot, shot.copy()))
    for label in ("offer", "receipt"):
        path = run / f"item_f5_visit1_1_{label}.png"
        os.utime(path, (449, 449) if label == "offer" else (450, 450))
    if fault == "missing":
        path.unlink()
    if fault == "stale":
        os.utime(path, (99, 99))
    book.record(5, "purchase", before=734 if fault == "spent" else 735, after=582, gift="宝石振子")
    book.record(5, "purchase", before=582, after=377, gift="微型电线杆")
    book.record(5, "purchase", before=377, after=192, gift="酸味的酒香")
    if fault == "unconfirmed":
        book.record(5, "party_heal", before=192, after=None, quote=100)
    book.record(5, "fusion_prompt", method="system", recipe="charge_1.png", gift=None if fault == "receipt" else "绝缘子")
    gifts = ["不间断电源装置", "宝石振子", "微型电线杆", "酸味的酒香", "绝缘子"]
    if fault == "duplicate":
        gifts.insert(0, "返利礼券")
    if fault == "gift":
        gifts.pop(1)
    saved = dict(mode="endless_15f", team=3, formation_number=3, starlight_preset="full_3", entry_starlight=1146,
                 noir_dyehouse=True, noir_faust="10216" if fault == "wrong_team" else "10212", modules_before=63,
                 modules_after=None, opening_cost=930, last_map_starlight=300, gift_systems=["charge", "tremor"],
                 start_floor=0, max_floor=5, outcome=rec.FUSION_STOP, interrupted_at=450 if fault == "clock" else 499,
                 owned_gifts=gifts, floor_decisions=compact_decisions(run), advisor_source="older" if fault == "history" else None,
                 error_detail="未核实残影奖励或返回合成页，保留画面，停止后续合成")
    write_json(run / "cycle_summary.json", saved)
    if fault == "ok":
        result = rec.checkpoint(run, "endless_15f", 3, "full_3")
        assert result["rebate_bonus"] and result["fusion_stop"] and result["skip_skill_floor"] == 5
        assert result["paid_shop_balance"] == 192 and result["bonus_stars"] == 300
        assert result["first_started_at"] == 100 and "pending_charge" not in result
    else:
        with pytest.raises(rec.RecoveryDenied):
            rec.checkpoint(run, "endless_15f", 3, "full_3")
