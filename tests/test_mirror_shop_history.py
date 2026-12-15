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
