"""Only original, receipted segments can contribute to the Hollow timing report."""
import os
from hashlib import sha256
from pathlib import Path

import pytest

from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_report import review_cycle
from scripts.ops.mirror_state import read_json, write_json


def _stamp(path: Path, at: int) -> None:
    path.touch()
    os.utime(path, (at, at))


def _farm(tmp_path, monkeypatch):
    first, mid, denied, last = [tmp_path / f"farm_20261216_0{i}0000" for i in range(4)]
    for p in (first, mid, denied, last):
        p.mkdir()
    common = dict(mode="farm_hard", team=1, formation_number=9, farm_profile="hollow",
                  gift_systems=["poise", "sinking"], starlight_preset="value", entry_starlight=784, max_floor=1)
    old = dict(**common, outcome="hollow_unverified", elapsed_sec=100, start_floor=0, modules_before=119,
               error_detail="困五首回合未确认胜率和伤害按钮，保留当前画面",
               battle_events=[dict(floor=1, elapsed_sec=48, battle_restarts=0, stalled=False),
                              dict(floor=1, elapsed_sec=1, battle_restarts=0, interrupted_by="hollow_unverified")])
    a = dict(source=first.name, floor=1, attempt=1, hollow_controls=True, modules_before=119,
             entry_starlight=784, interrupted_at=200., started_at=100., last_progress_at=195.)
    b = dict(source=mid.name, floor=1, attempt=2, original_farm=first.name, hollow_restart=True,
             modules_before=119, entry_starlight=784, interrupted_at=330., started_at=320., last_progress_at=320.)
    receipts = {first: a, mid: b}
    monkeypatch.setattr(recovery, "checkpoint", lambda p, *args: receipts[p])
    resume = dict(a, confirmed_at=319., resumed_scene="battle", gap_sec=124.)
    stop = dict(old, start_floor=1, recovery=resume, advisor_source=first.name, elapsed_sec=10,
                error_detail="自动选牌后未确认相同战斗栏", lineup_actions=[],
                battle_events=[dict(floor=1, elapsed_sec=2, battle_restarts=0, interrupted_by="hollow_unverified")])
    write_json(mid / "recovery.json", resume)
    write_json(denied / "cycle_summary.json", dict(mode="farm_hard", team=1, outcome="recovery_denied",
                                                  error_detail="一层困难卡包或重登进程与原局不符", timestamp="t"))
    for index, name in enumerate(("lobby_before.png", "recover_lobby.png", "recover_drive.png", "recover_menu.png",
                                  "cycle_summary.json")):
        _stamp(denied / name, 390 + index)
    reload = dict(b, confirmed_at=450., resumed_scene="mirror_map", gap_sec=130., landing_source=denied.name,
                  landing_game=350., landing_modules=113, hollow_menu=True,
                  daily_exp_debits=[dict(number=2, before=119, after=116), dict(number=3, before=116, after=113)])
    write_json(last / "recovery.json", reload)
    end = dict(**common, start_floor=1, elapsed_sec=160, outcome="hopeless_forfeit_failed", advisor_source=mid.name,
               modules_before=113, modules_after=113, recovery=reload, opening_cost=0,
               battle_events=[dict(floor=1, elapsed_sec=120, battle_restarts=4, stalled=True)])
    for path, data, start, progress, finish in ((first, old, 100, 195, 200), (mid, stop, 320, 320, 330),
                                                (last, end, 451, 590, 610)):
        write_json(path / "cycle_summary.json", data)
        write_json(path / "last_progress.json", dict(floor=1, started_at=start, last_progress_at=progress,
                                                    modules_before=data["modules_before"]))
        _stamp(path / "cycle_summary.json", finish)
    _stamp(first / "starlight_entry.png", 110)
    _stamp(mid / "recover_battle_1.png", 300)
    _stamp(mid / "recover_battle_2.png", 310)
    _stamp(mid / "resume_before.png", 319)
    _stamp(mid / "hollow_assignment_空洞.png", 327)
    reload["frozen_hashes"] = [sha256((mid / f).read_bytes()).hexdigest() for f in (
        "recover_battle_1.png", "recover_battle_2.png", "recovery.json", "resume_before.png",
        "last_progress.json", "hollow_assignment_空洞.png", "cycle_summary.json",
    )]
    write_json(last / "recovery.json", reload)
    write_json(last / "cycle_summary.json", end)
    os.utime(last / "cycle_summary.json", (610, 610))
    _stamp(last / "recover_menu.png", 420)
    _stamp(last / "recover_dialog.png", 430)
    _stamp(last / "recover_after.png", 440)
    _stamp(last / "unverified_receipt.png", 604)
    _stamp(last / "lobby_after.png", 609)
    return first, mid, denied, last, end


def test_restart_preserves_original_start_and_separates_daily_costs(tmp_path, monkeypatch):
    first, mid, _, last, summary = _farm(tmp_path, monkeypatch)
    review = review_cycle(last, summary)
    assert review_cycle(last, summary, reuse=True) == review
    assert [s["run"] for s in review["before_recovery"]] == [first.name, mid.name]
    linked = review["linked_evidence"]
    assert linked["observed_window_sec"] == 509
    assert linked["runner_elapsed_sec"] == 270
    assert linked["daily_exp_modules"] == 6 and linked["restarts"] == 4
    assert linked["battle_samples"] == 4 and linked["interrupted_openings"] == 2
    assert review["elapsed_sec"] == 160 and review["resources"]["modules_before"] == 113
    assert review["resources"]["starlight_after"] is None


@pytest.mark.parametrize("issue", ["new_run", "wrong_floor", "missing_receipt", "conflicting_daily", "source",
                                   "duplicate", "wrong_team", "wrong_balance", "later_clock", "before_entry", "moved",
                                   "changed_frame", "different_boss"])
def test_farm_history_drops_broken_link(tmp_path, monkeypatch, issue):
    first, mid, check, last, summary = _farm(tmp_path, monkeypatch)
    assert "linked_evidence" in review_cycle(last, summary)
    r = summary["recovery"]
    if issue == "new_run":
        (check / "last_progress.json").touch()
    elif issue == "wrong_floor":
        summary["start_floor"] = 2
    elif issue == "missing_receipt":
        (mid / "recovery.json").unlink()
    elif issue == "conflicting_daily":
        r["daily_exp_debits"][-1]["before"] = 118
    elif issue == "source":
        r["source"] = "../" + mid.name
    elif issue == "duplicate":
        r["daily_exp_debits"].append(r["daily_exp_debits"][0])
    elif issue == "wrong_team":
        summary["team"] = 2
    elif issue == "wrong_balance":
        r["landing_modules"] = 115
    elif issue == "later_clock":
        r["confirmed_at"] = 453
    elif issue == "before_entry":
        _stamp(last / "recover_after.png", 400)
    elif issue == "moved":
        _stamp(check / "cycle_summary.json", 460)
    elif issue == "changed_frame":
        (mid / "hollow_assignment_空洞.png").write_bytes(b"other board")
    elif issue == "different_boss":
        r["original_farm"] = last.name
    write_json(last / "recovery.json", r)
    fresh = review_cycle(last, summary, reuse=True)
    assert "linked_evidence" not in fresh and "before_recovery" not in fresh
    assert read_json(last / "cycle_summary.json")["outcome"] == "hopeless_forfeit_failed"
