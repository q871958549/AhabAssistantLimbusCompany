"""Offline replay for a stalled floor, unavailable capacity and review receipts."""

import json
import os
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from types import SimpleNamespace

import pytest

from scripts.ops import mirror_loop as loop
from scripts.ops import mirror_report as report
from scripts.ops import mirror_review as review
from scripts.ops import run_mirror_cycle as cycle

BASE = "a" * 40
FIX = "b" * 40


def test_in_place_battle_save_runs_only_after_fight_and_never_retries_on_io_error():
    seen = []
    events = []
    mirror = SimpleNamespace(floor=8, battle_total_time=0, progress_heartbeat=SimpleNamespace(progress_seq=0))

    def fight():
        mirror.progress_heartbeat.progress_seq += 5
        mirror.battle_total_time += 11
        return True

    def snapshot():
        seen.append((len(events), events[-1]["elapsed_sec"], events[-1]["progress_updates"]))
        raise OSError("disk write failed")

    mirror._fight = fight
    cycle.watch_battles(mirror, events, on_record=snapshot)
    assert not seen and mirror._fight() and mirror._fight()
    assert seen == [(1, 11, 5), (2, 11, 5)]


def _reload_fixtures(tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger

    first, middle, last = [tmp_path / "mirror_loop" / f"run_20261214_0{k}1000" for k in (3, 4, 5)]
    shared = dict(team=2, mode="endless_15f", starlight_preset="full_3", modules_before=100, entry_starlight=1233)
    for index, run in enumerate((first, middle)):
        saved = dict(shared, outcome="running", start_floor=5 + index, max_floor=5 + index)
        if index:
            saved.update(advisor_source=first.name, battle_events=[
                dict(floor=6, elapsed_sec=221, battle_restarts=2, stalled=True, verified_advances=5),
                dict(floor=7, elapsed_sec=110, battle_restarts=0),
            ])
        review.write_json(run / "cycle_summary.json", saved)
        review.write_json(run / "last_progress.json", dict(
            floor=6 + index, started_at=100 + 100 * index, last_progress_at=190 + 100 * index,
            last_touch_at=190 + 100 * index, modules_before=100, progress_seq=32, scene="search_road",
            recent_transitions=[dict(scene="battle", floor=6, duration_sec=52),
                                dict(scene="battle", floor=6, duration_sec=None),
                                dict(scene="shop", floor=6, duration_sec=43)],
        ))
        ledger = DecisionLedger(run)
        ledger.record(6 + index, "shop_open", amount=3506)
        ledger.record(6 + index, "shop_close", amount=3506)
    for run, stamp in ((middle, 192), (last, 292)):
        run.mkdir(parents=True, exist_ok=True)
        shot = run / "resume_before.png"
        shot.touch()
        os.utime(shot, (stamp, stamp))
    final = dict(shared, advisor_source=middle.name, outcome="completed", start_floor=7, max_floor=15,
                 modules_after=95, battle_events=[dict(floor=15, elapsed_sec=190, battle_restarts=0)])
    review.write_json(last / "cycle_summary.json", final)
    return first, middle, last, final


def test_dual_core_receipts_follow_verified_visits_across_reload(tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger

    first, middle, last, summary = _reload_fixtures(tmp_path)
    summary.update(gift_systems=["bleed", "charge"], owned_gifts=["血雾", "第一类永动机"])
    review.write_json(last / "cycle_summary.json", summary)
    for run, floor, product in [(first, 6, "失血性休克"), (middle, 7, "血雾"), (last, 15, "第一类永动机")]:
        if run != last:
            path = run / "cycle_summary.json"
            review.write_json(path, dict(review.read_json(path), gift_systems=["bleed", "charge"]))
        ledger = DecisionLedger(run)
        ledger.record(floor, "shop_open", amount=310)
        ledger.record(floor, "fusion_prompt", method="system", recipe="血雾", gift=None)
        ledger.record(floor, "fusion_prompt", method="system", recipe="label.png", gift=product)
        ledger.record(floor, "shop_close", amount=310)
    data = report.review_cycle(last, summary)
    receipts = data["linked_evidence"]["core_receipts"]
    assert data["core_gifts"]["血雾"]["receipts"] == 0
    assert receipts == {"血雾": [{"run": middle.name, "floor": 7, "visit": 1}],
                        "第一类永动机": [{"run": last.name, "floor": 15, "visit": 1}], "第五类永动机": []}
    assert report.review_cycle(last, summary, reuse=True) == data
    source = middle / "cycle_summary.json"
    review.write_json(source, dict(review.read_json(source), gift_systems=["bleed", "slash"]))
    mixed = report.review_cycle(last, summary, reuse=True)
    assert mixed["linked_evidence"]["core_receipts"] == dict(receipts, 血雾=[])
    (last / "resume_before.png").unlink()
    # Seeing both names in carried history never verifies a prior segment.
    updated = report.review_cycle(last, summary, reuse=True)
    assert "linked_evidence" not in updated
    assert updated["core_gifts"]["血雾"]["receipts"] == 0


def test_verified_reloads_retain_earlier_evidence_without_counting_it_as_another_clear(tmp_path, monkeypatch):
    first, middle, last, summary = _reload_fixtures(tmp_path)
    current = report.review_cycle(last, summary)
    older, recent = current["before_reload"]
    assert [older["run"], recent["run"]] == [first.name, middle.name]
    assert older["recent_dispatches"] == [dict(floor=6, seconds=52)]
    assert "battle_samples" not in older and "stalls" not in older and "restarts" not in older
    assert recent["battle_samples"] == 2 and recent["stalls"] == 1 and recent["restarts"] == 2
    assert recent["slowest_battle"]["elapsed_sec"] == 221 and recent["decisions"][0]["floor"] == 7
    assert current["battle_samples"] == 1 and current["slowest_battle"]["floor"] == 15
    assert current["restarts"] == 0 and current["resources"]["modules_after"] == 95
    linked = current["linked_evidence"]
    assert linked["segments"] == 3 and linked["battle_samples"] == 3
    assert linked["without_battle_samples"] == [first.name]
    assert linked["restarts"] is None and linked["stalls"] is None
    assert linked["slowest_battle"]["run"] == middle.name
    assert linked["slowest_battle"]["elapsed_sec"] == 221
    assert "resources" not in linked and "outcome" not in linked
    for run in (first, middle):
        assert review.read_json(run / "cycle_summary.json")["outcome"] == "running"
        assert not (run / "cycle_review.json").exists()
    with monkeypatch.context() as patch:
        patch.setattr(report, "_reload_segment", lambda *a: pytest.fail("duplicate review"))
        assert report.review_cycle(last, summary, reuse=True) == current
    (middle / "floor_decisions.json").unlink()
    updated = report.review_cycle(last, summary, reuse=True)
    assert updated["before_reload"][-1]["decisions"] == [] and updated["review_key"] != current["review_key"]
    (middle / "resume_before.png").unlink()
    assert len(report.review_cycle(last, summary, reuse=True)["before_reload"]) == 1


@pytest.mark.parametrize("title,refresh,left,expected", [
    ("地狱鸡", False, True, "地狱鸡"),
    ("地狱鸡", True, True, None),
    ("地狱鸡", False, False, None),
    ("不同标题", False, True, None),
])
def test_cross_segment_review_links_observed_pack_and_keeps_debits_separate(tmp_path, title, refresh, left, expected):
    from scripts.ops.mirror_decisions import DecisionLedger

    first, middle, last, summary = _reload_fixtures(tmp_path)
    path = first / "cycle_summary.json"
    review.write_json(path, dict(review.read_json(path), battle_events=[
        dict(floor=5, elapsed_sec=33, battle_restarts=1),
    ]))
    start = DecisionLedger(first)
    start.record(6, "pack", refresh=refresh, candidate="地狱鸡")
    start.record(6, "pack_exit", left_screen=left, title=title)
    start.record(6, "route", direction="U")
    start.record(6, "shop_open", amount=1100)
    start.record(6, "party_heal", before=1100, after=1000, quote=100)
    start.record(6, "purchase", before=1000, after=800)
    start.record(6, "shop_close", amount=800)
    end = DecisionLedger(last)
    end.record(15, "route", direction=None)
    end.record(15, "shop_open", amount=800)
    end.record(15, "normal_refresh", before=800, after=800, quote=0, shelf_changed=True)
    end.record(15, "keyword_refresh", before=800, after=None, quote=0)
    end.record(15, "enhance", before=800, after=716, quote=84)
    end.record(15, "shop_close", amount=709)
    data = report.review_cycle(last, summary)
    linked = data["linked_evidence"]
    assert linked["slowest_battle"]["pack_title"] == expected
    assert linked["battle_samples"] == 4 and linked["restarts"] == 3 and linked["stalls"] == 1
    assert linked["pack_screens"] == 1 and linked["refresh_recommendations"] == int(refresh)
    assert linked["routes"] == 2 and linked["route_fallbacks"] == 1
    assert linked["confirmed_debits"] == {"count": 3, "spent": 384}
    assert linked["unconfirmed_debits"] == 1
    assert linked["shop_discrepancies"] == [dict(run=last.name, floor=15, visit=1, delta=-7)]
    assert data["battle_samples"] == 1 and data["restarts"] == 0

    # Changing the upstream selection must invalidate the cached attribution.
    start.record(6, "pack_exit", left_screen=False, title="地狱鸡")
    rebuilt = report.review_cycle(last, summary, reuse=True)
    assert rebuilt["linked_evidence"]["slowest_battle"]["pack_title"] is None
    assert rebuilt["linked_evidence"]["confirmed_debits"] == linked["confirmed_debits"]


def test_linked_review_without_decisions_does_not_invent_zero_spend_or_attempts(tmp_path):
    first, middle, last, summary = _reload_fixtures(tmp_path)
    for prior in (first, middle):
        (prior / "floor_decisions.json").unlink()
    linked = report.review_cycle(last, summary)["linked_evidence"]
    assert all(linked[name] is None for name in (
        "pack_screens", "refresh_recommendations", "routes", "route_fallbacks",
        "confirmed_debits", "unconfirmed_debits",
    ))


@pytest.mark.parametrize("fault", ["recovery", "floor", "team", "balance", "stars", "source", "settled", "active",
                                    "unknown", "late", "gap", "another_game", "unreadable", "mismatch"])
def test_ambiguous_reloads_cannot_contaminate_the_last_battle_report(tmp_path, fault):
    first, middle, last, summary = _reload_fixtures(tmp_path)
    src = middle / "cycle_summary.json"
    beat = middle / "last_progress.json"
    if fault == "recovery":
        summary.update(recovery={"source": middle.name})
    elif fault == "floor":
        summary.update(start_floor=8)
    elif fault == "team":
        summary.update(team=1)
    elif fault == "balance":
        summary.update(modules_before=98)
    elif fault == "stars":
        summary.update(entry_starlight=1122)
    elif fault == "source":
        summary.update(advisor_source=first.name)
    elif fault == "settled":
        review.write_json(src, dict(review.read_json(src), outcome="completed"))
    elif fault == "active":
        review.write_json(beat, dict(review.read_json(beat), last_touch_at=291))
    elif fault == "unknown":
        review.write_json(beat, dict(review.read_json(beat), scene="battle"))
    elif fault == "late":
        os.utime(last / "resume_before.png", (350, 350))
    elif fault == "gap":
        (middle.parent / "run_20261214_041001").mkdir()
    elif fault == "another_game":
        os.utime(last / "resume_before.png", (51, 51))
    elif fault == "unreadable":
        beat.write_text("{}")
    else:
        review.write_json(src, dict(review.read_json(src), battle_events=["malformed"]))
    current = report.review_cycle(last, summary)
    assert "before_reload" not in current and current["battle_samples"] == 1
    assert "linked_evidence" not in current


def _event_resume(source, target, floor, start, base):
    progress, stop, confirmed = start + 180, start + 670, start + 702
    shared = dict(mode="endless_15f", team=2, modules_before=100, entry_starlight=1233)
    stopped = dict(outcome="stuck_stale_heartbeat", max_floor=floor, mode=shared["mode"])
    beat = dict(floor=floor, scene="event", progress_seq=5, last_progress_at=progress, modules_before=100)
    saved = dict(base, **stopped, stalled_scene="event", interrupted_at=stop, modules_after=None,
                 battle_events=[dict(floor=floor, elapsed_sec=120, battle_restarts=1)])
    review.write_json(source / "cycle_summary.json", saved)
    review.write_json(source / "last_progress.json", dict(beat, started_at=start, last_touch_at=progress+100))
    review.write_json(source / "handoff_packet.json",
                      dict(stopped, timestamp=stop, last_progress=dict(beat, is_stale=True, stale_sec=490)))
    receipt = dict(shared, source=source.name, preset="full_3", event_stop=True, floor=floor,
                   last_scene="event", resumed_scene="event", started_at=start, last_progress_at=progress,
                   interrupted_at=stop, confirmed_at=confirmed, gap_sec=522, recovery_sec=32)
    review.write_json(target / "recovery.json", receipt)
    review.write_json(target / "last_progress.json", dict(started_at=confirmed+2))
    shot = target / "resume_before.png"
    shot.touch()
    os.utime(shot, (confirmed+1, confirmed+1))
    return dict(shared, advisor_source=source.name, recovery=receipt, start_floor=floor,
                starlight_preset="full_3", outcome="completed", max_floor=15, modules_after=95, elapsed_sec=80,
                battle_events=[dict(floor=15, elapsed_sec=58, battle_restarts=0)])


def test_two_event_stops_between_reloads_are_linked_once_without_changing_settlement(tmp_path, monkeypatch):
    first, second, third, base = _reload_fixtures(tmp_path)
    fourth, fifth, last = [third.parent / f"run_20261214_0{h}1000" for h in (6, 7, 8)]
    stage = _event_resume(third, fourth, 7, 294, base)
    stop = _event_resume(fourth, fifth, 7, 998, stage)
    review.write_json(fifth / "cycle_summary.json", dict(stop, outcome="running", modules_after=None))
    review.write_json(fifth / "last_progress.json", dict(
        started_at=1702, floor=8, modules_before=100, last_progress_at=1788, last_touch_at=1788,
        scene="search_road", progress_seq=9))
    last.mkdir()
    shot = last / "resume_before.png"
    shot.touch()
    os.utime(shot, (1791, 1791))
    summary = dict(stop, advisor_source=fifth.name, recovery=None, start_floor=8)
    data = report.review_cycle(last, summary)
    assert [r["run"] for r in data["before_reload"]] == [fifth.name]
    earlier = data["before_recovery"]
    assert [r["run"] for r in earlier] == [p.name for p in (first, second, third, fourth)]
    assert [r["event_stop"] for r in earlier if "event_stop" in r] == [
        dict(floor=7, no_progress_sec=490, recovery_sec=32)] * 2
    assert earlier[1]["decisions"][0]["shops"][0]["entry"] == 3506
    assert earlier[-1]["restarts"] == 1 and data["restarts"] == 0
    assert data["elapsed_sec"] == 80 and data["resources"]["modules_after"] == 95
    assert data["battle_samples"] == 1 and data["slowest_battle"]["floor"] == 15
    linked = data["linked_evidence"]
    assert linked["segments"] == 6 and linked["battle_samples"] == 6
    assert linked["slowest_battle"]["run"] == second.name
    assert any("980.00" in note and "64.00" in note for note in data["review"])
    with monkeypatch.context() as patch:
        patch.setattr(report, "turn_evidence", lambda *_: pytest.fail("duplicate log scan"))
        assert report.review_cycle(last, summary, reuse=True) == data
    (third / "handoff_packet.json").unlink()
    trimmed = report.review_cycle(last, summary, reuse=True)
    assert [r["run"] for r in trimmed["before_recovery"]] == [fourth.name]
    assert trimmed["review_key"] != data["review_key"]
    assert all(not (p / "cycle_review.json").exists() for p in (first, second, third, fourth, fifth))


@pytest.mark.parametrize("fault", ["receipt", "source", "floor", "time", "gap", "stars", "settled", "overlay",
                                    "sequence", "threshold", "missing", "invalid", "foreign", "resumed"])
def test_unverified_event_never_imports_another_segments_records(tmp_path, fault):
    _, _, prior, base = _reload_fixtures(tmp_path)
    current = prior.parent / "run_20261214_061000"
    summary = _event_resume(prior, current, 7, 294, base)
    initial = report.review_cycle(current, summary)
    assert len(initial["before_recovery"]) == 3
    if fault == "receipt":
        (current / "recovery.json").unlink()
    elif fault == "source":
        summary["advisor_source"] = "run_20261214_041000"
    elif fault == "floor":
        summary["start_floor"] = 8
    elif fault == "time":
        os.utime(current / "resume_before.png", (55, 55))
    elif fault == "gap":
        (prior.parent / "run_20261214_051001").mkdir()
    elif fault == "stars":
        summary["entry_starlight"] = 1234
    elif fault == "settled":
        path = prior / "cycle_summary.json"
        review.write_json(path, dict(review.read_json(path), modules_after=95))
    elif fault in ("overlay", "resumed"):
        summary["recovery"].update({"resumed_scene": "shop"} if fault == "overlay" else {"recovery_sec": 99})
        review.write_json(current / "recovery.json", summary["recovery"])
    else:
        path = prior / "handoff_packet.json"
        packet = review.read_json(path)
        if fault == "invalid":
            packet["last_progress"] = [False]
        elif fault == "missing":
            packet.pop("timestamp")
        else:
            key = {"sequence": "progress_seq", "foreign": "floor", "threshold": "stale_sec"}[fault]
            packet["last_progress"][key] = 10
        review.write_json(path, packet)
    checked = report.review_cycle(current, summary, reuse=True)
    assert "before_recovery" not in checked
    assert checked["battle_samples"] == 1 and checked["resources"]["modules_after"] == 95


@pytest.mark.parametrize("case", [
    "ok", "direct", "different receipt", "wrong wave", "old turn", "no handoff", "other source", "other pack",
    "wrong team", "paid", "wrong floor", "no restart", "progress", "denial after landing", "other denial",
    "early ok", "early missing", "early issue", "early started", "early late", "early other", "early changed",
    "active segment", "extra segment", "missing frame", "late frame", "wrong balance", "stale", "no credit",
])
def test_pending_retry_links_only_a_proven_battle_across_one_read_only_denial(tmp_path, case):
    from scripts.ops.mirror_decisions import DecisionLedger
    from scripts.ops.mirror_recovery import checkpoint

    source, denied, run = [tmp_path / "mirror_loop" / f"run_20261215_0{n}1000" for n in (1, 2, 3)]
    shared = dict(mode="endless_15f", team=2, starlight_preset="full_3", modules_before=102, entry_starlight=1221)
    pack = "充满祝福的嘉年华"
    ledger = DecisionLedger(source)
    ledger.record(13, "pack", candidate=pack, refresh=False)
    ledger.record(13, "pack_exit", title=pack, left_screen=True)
    marker, pending = [1, 1, 4], [1, 1, 1]
    battle = dict(last_wave_turn=marker, unconfirmed_wave_turn=pending, battle_restarts=3)
    last = dict(battle, floor=13, recent_wave_turns=[marker, pending], elapsed_sec=1802, deadline_kind="hard_limit",
                hard_limit_remaining_sec=0, deadline_reached=True, stalled=True)
    stopped = dict(shared, max_floor=13, outcome="stuck_battle_timeout", interrupted_at=521,
                   floor_decisions=report.compact_decisions(source), battle_events=[last])
    beat = dict(floor=13, scene="extreme_battle", started_at=100, last_progress_at=500, modules_before=102,
                detail="floor 13 fallback_turn_submit #31", progress_seq=69, battle=battle)
    packet = dict(mode=shared["mode"], outcome=stopped["outcome"], max_floor=13,
                  last_progress=beat.copy(), last_battle=last.copy(), timestamp=522)
    review.write_json(source / "cycle_summary.json", stopped)
    review.write_json(source / "last_progress.json", beat)
    review.write_json(source / "handoff_packet.json", packet)

    def stamp(path, at):
        path.touch()
        os.utime(path, (at, at))

    def reject():
        review.write_json(denied / "cycle_summary.json", dict(mode=shared["mode"], team=2, outcome="recovery_denied",
                          error_detail="未确认同一局战斗或空闲大厅"))
        stamp(denied / "recover_battle_1.png", 580)
        stamp(denied / "cycle_summary.json", 581)

    if case != "direct":
        reject()
    receipt = checkpoint(source, "endless_15f", 2, "full_3")
    receipt.update(verified_hud=["WAVE 1/1", 2], resumed_scene="battle", confirmed_at=750,
                   recovery_sec=229, gap_sec=250)
    review.write_json(run / "recovery.json", receipt)
    review.write_json(run / "last_progress.json", dict(started_at=752, modules_before=102))
    stamp(run / "recover_battle_1.png", 748)
    stamp(run / "recover_battle_2.png", 749)
    stamp(run / "resume_before.png", 751)
    summary = dict(shared, start_floor=13, opening_cost=0, max_floor=13, outcome="hopeless_forfeit_failed",
                   advisor_source=source.name, recovery=receipt, modules_after=102,
                   battle_events=[dict(floor=13, elapsed_sec=465, battle_restarts=0)])
    initial = report.review_cycle(run, summary)
    assert [part["run"] for part in initial["before_recovery"]] == [source.name]
    timing = initial["before_recovery"][0]["battle_stop"]
    assert timing["recovery_sec"] == 229 and timing["pack"] == pack
    assert timing.get("denied_run") == (None if case == "direct" else denied.name)
    assert initial["restarts"] == 0 and initial["battle_samples"] == 1
    linked = initial["linked_evidence"]
    assert linked["segments"] == linked["battle_samples"] == 2
    assert linked["cross_segment_restarts"] == 1 and linked["restarts"] == 4
    assert linked["slowest_battle"]["run"] == source.name
    assert any("跨段重试" in line for line in initial["review"])
    assert not any("事件超时" in line for line in initial["review"])
    if case in ("ok", "direct"):
        assert report.review_cycle(run, summary, reuse=True) == initial
        return
    if case.startswith("early "):
        (denied / "recover_battle_1.png").unlink()
        declined = review.read_json(denied / "cycle_summary.json")
        review.save_case(denied, declined, "a"*40, "stuck_battle_timeout:F13", 1)
        record = denied / "review-case.json"
        case_data = review.read_json(record)
        if case == "early issue":
            case_data["previous_issue"] = "stuck_battle_timeout:F12"
        if case == "early other":
            case_data["run"] = source.name
        if case == "early started":
            case_data["battles"] = [last]
        review.write_json(record, case_data)
        stamp(record, 749 if case == "early late" else 640)
        stamp(denied / "cycle_review.json", 641)
        if case == "early missing":
            record.unlink()
        if case in ("early ok", "early changed"):
            assert report.review_cycle(run, summary, reuse=True)["linked_evidence"] == linked
            if case == "early ok":
                return
            case_data["expected"] = "STARTING"
            review.write_json(record, case_data)
            stamp(record, 640)
    elif case == "different receipt":
        (run / "recovery.json").unlink()
    elif case in ("wrong wave", "old turn", "other pack", "stale"):
        receipt.update({"wrong wave": dict(verified_hud=["WAVE 1/2", 2]), "old turn": dict(verified_hud=["WAVE 1/1", 4]),
                        "other pack": dict(confirmed_pack="其他"), "stale": dict(gap_sec=500)}[case])
        review.write_json(run / "recovery.json", receipt)
    elif case == "no handoff":
        (source / "handoff_packet.json").unlink()
    elif case == "other source":
        summary["advisor_source"] = denied.name
    elif case == "wrong team":
        summary["team"] = 1
    elif case == "wrong floor":
        summary["battle_events"][0]["floor"] = 14
    elif case in ("paid", "no restart"):
        if case == "paid":
            stopped["modules_consumed"] = 5
        else:
            last["battle_restarts"] = 0
        review.write_json(source / "cycle_summary.json", stopped)
    elif case == "progress":
        packet["last_progress"]["progress_seq"] -= 1
        review.write_json(source / "handoff_packet.json", packet)
    elif case == "denial after landing":
        stamp(denied / "cycle_summary.json", 760)
    elif case == "other denial":
        review.write_json(denied / "cycle_summary.json", dict(outcome="recovery_denied", mode=shared["mode"], team=2))
        stamp(denied / "cycle_summary.json", 581)
    elif case == "active segment":
        review.write_json(denied / "last_progress.json", beat)
    elif case == "extra segment":
        (run.parent / "run_20261215_015500").mkdir()
    elif case == "missing frame":
        (run / "recover_battle_1.png").unlink()
    elif case == "late frame":
        stamp(run / "recover_battle_2.png", 753)
    elif case == "wrong balance":
        review.write_json(run / "last_progress.json", dict(started_at=752, modules_before=99))
    elif case == "no credit":
        summary["opening_cost"] = 930
    trimmed = report.review_cycle(run, summary, reuse=True)
    assert "before_recovery" not in trimmed and "linked_evidence" not in trimmed
    assert trimmed["outcome"] == summary["outcome"] and trimmed["resources"]["modules_after"] == 102
    assert trimmed["review_key"] != initial["review_key"]


@pytest.mark.parametrize("fault", [
    None, "receipt", "wrong floor", "other pack", "settled", "missing quote", "late shelf", "no shelf",
    "wrong amount", "changed refusal", "second attempt", "no first shop", "different team", "clock", "event",
])
def test_cancelled_skill_handoff_links_original_run_only_on_verified_landing(tmp_path, fault):
    from scripts.ops.mirror_decisions import DecisionLedger
    from scripts.ops.mirror_recovery import SKILL_REFUSAL, checkpoint

    base, stop, run = [tmp_path / "mirror_loop" / f"run_20261214_0{n}1000" for n in (1, 2, 3)]
    shared = dict(mode="endless_15f", team=2, starlight_preset="full_3", modules_before=102, entry_starlight=1221,
                  trial_ledger={}, owned_gifts=["信念"])
    review.write_json(base / "cycle_summary.json", dict(shared, outcome="running", battle_events=[
        dict(floor=11, elapsed_sec=750, battle_restarts=0)]))
    review.write_json(base / "last_progress.json", dict(floor=12, started_at=100, last_progress_at=200,
                      last_touch_at=200, scene="search_road", modules_before=102, progress_seq=2))
    ledger = DecisionLedger(base)
    ledger.record(12, "pack", refresh=False, candidate="绽放的绿林")
    ledger.record(12, "pack_exit", title="绽放的绿林", left_screen=True)
    ledger = DecisionLedger(stop)
    ledger.record(12, "route", direction="U", path=["shop"], enter_clicked=True)
    ledger.record(12, "shop_open", amount=1558)
    frame = SimpleNamespace(save=lambda path: path.touch())
    ledger.record(12, "skill_refusal", reason="预计余额与报价不符", before=1558, slot=1,
                  offer=["替换希斯克利夫的技能", 84], choice_frame=frame, quote_frame=frame)
    stopped = dict(shared, outcome=SKILL_REFUSAL, error_detail="技能替换报价或画面不符，未提交购买",
                   advisor_source=base.name, start_floor=12, max_floor=12, floor_decisions=report.compact_decisions(stop),
                   interrupted_at=240, opening_cost=0, modules_after=None, starlight_after=None)
    review.write_json(stop / "cycle_summary.json", stopped)
    review.write_json(stop / "last_progress.json", dict(floor=12, scene="shop", started_at=205, last_progress_at=225,
                      last_touch_at=237, modules_before=102))
    ledger = DecisionLedger(run)
    ledger.record(12, "shop_open", amount=1558)
    ledger.record(12, "party_heal", before=1558, after=1458, quote=100)
    ledger.record(12, "shop_close", amount=1458)
    for path, stamp in ((stop/"resume_before.png", 203), (stop/"skill_refusal_choice_frame.png", 238),
                        (stop/"skill_refusal_quote_frame.png", 239), (stop/"unverified_after.png", 245),
                        (run/"recover_skill_shelf.png", 271), (run/"resume_before.png", 273)):
        path.touch()
        os.utime(path, (stamp, stamp))
    receipt = checkpoint(stop, "endless_15f", 2, "full_3")
    receipt.update(confirmed_at=272, resumed_scene="shop", gap_sec=47, recovery_sec=32)
    review.write_json(run / "recovery.json", receipt)
    review.write_json(run / "last_progress.json", dict(started_at=274, modules_before=102))
    summary = dict(shared, outcome="completed", recovery=receipt, advisor_source=stop.name,
                   start_floor=12, max_floor=15, modules_after=97, battle_events=[dict(floor=15, elapsed_sec=420)])
    initial = report.review_cycle(run, summary)
    assert [part["run"] for part in initial["before_recovery"]] == [base.name, stop.name]
    assert initial["before_recovery"][-1]["skill_stop"] == dict(floor=12, skill_balance=1558, recovery_sec=32)
    assert not any("事件超时" in note for note in initial["review"])
    assert any("余额仍为 1558" in note for note in initial["review"])
    linked = initial["linked_evidence"]
    assert linked["segments"] == 3 and linked["battle_samples"] == 2 and linked["slowest_battle"]["floor"] == 11
    assert linked["confirmed_debits"] == dict(count=1, spent=100) and linked["unconfirmed_debits"] == 0
    assert initial["resources"]["modules_after"] == 97
    if not fault:
        assert report.review_cycle(run, summary, reuse=True) == initial
        return
    if fault == "receipt":
        (run/"recovery.json").unlink()
    elif fault == "missing quote":
        (stop/"skill_refusal_quote_frame.png").unlink()
    elif fault == "late shelf":
        os.utime(run/"recover_skill_shelf.png", (275, 275))
    elif fault == "no shelf":
        (run/"recover_skill_shelf.png").unlink()
    elif fault == "settled":
        review.write_json(stop/"cycle_summary.json", stopped | dict(modules_consumed=5))
    elif fault == "wrong floor":
        summary["start_floor"] = 11
    elif fault == "different team":
        summary["team"] = 1
    elif fault == "changed refusal":
        (stop/"floor_decisions.json").unlink()
    elif fault == "no first shop":
        (run/"floor_decisions.json").unlink()
    elif fault == "wrong amount":
        DecisionLedger(run).record(12, "shop_open", amount=1474)
    else:
        receipt.update({"clock": dict(recovery_sec=12), "event": dict(event_stop=True),
                        "other pack": dict(confirmed_pack="精灵童话"), "second attempt": dict(attempt=2)}[fault])
        review.write_json(run/"recovery.json", receipt)
    checked = report.review_cycle(run, summary, reuse=True)
    assert "before_recovery" not in checked and "linked_evidence" not in checked
    assert checked["resources"]["modules_after"] == 97


@pytest.fixture
def pending(tmp_path, monkeypatch):
    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    review.write_json(run_dir / "cycle_summary.json", {"outcome": "timeout", "max_floor": 7})
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "LOG_PATH", tmp_path / "loop.log")
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(loop, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([], [12]))
    monkeypatch.setattr(loop, "resolve_analyst_session", lambda: "analyst")
    monkeypatch.setattr(loop, "analyst_route", lambda: "subscription")
    monkeypatch.setattr(loop, "notify_executor", lambda msg: None)
    monkeypatch.setattr(loop, "ensure_game_and_start", lambda state: pytest.fail("unreviewed launch"))
    calls = []
    resources = {"local": {"ready": True}, "gemini_min_pct": 0, "claude_min_pct": 90}

    def command(name, args, timeout):
        calls.append(name)
        if name == "agy-quota":
            return resources
        if "--no-llm" in args:
            return {"triage": {"mode": "deterministic"}}
        return {"triage": {"mode": "local", "analysis": "Check stalled turns."}}

    def run(cmd, **kwargs):
        calls.append("send" if "send" in cmd else cmd[0])
        if "send" in cmd:
            receipt = {"orcaSessionId": "analyst", "requestId": "id1", "delivery": "admitted_queued"}
            return CompletedProcess(cmd, 0, json.dumps({
                "ok": True, "id": "envelope", "result": {"status": "accepted", "receipt": receipt},
            }), "")
        return CompletedProcess(cmd, 0, FIX if cmd[-1] == "origin/linux-support" else BASE, "")

    monkeypatch.setattr(loop, "_run", run)
    monkeypatch.setattr(review, "_local_command", command)
    loop.save_state({"phase": "HANDOFF", "run_dir": str(run_dir), "commit_at_launch": BASE})
    return SimpleNamespace(run=run_dir, resources=resources, calls=calls)


def test_last_nights_stalls_stop_after_two_without_reaching_third(tmp_path):
    mirror = SimpleNamespace(floor=7, battle_total_time=0, progress_heartbeat=SimpleNamespace(progress_seq=0))
    elapsed = iter([1215.7, 1216.5, 1215.2])

    def fight():
        mirror.battle_total_time += next(elapsed)

    mirror._fight = fight
    events = []
    cycle.watch_battles(mirror, events)
    mirror._fight()
    with pytest.raises(cycle.RepeatedBattleStall):
        mirror._fight()
    assert len(events) == 2
    folder = tmp_path / "run_f7"
    review.save_case(folder, {"outcome": "stuck_repeated_battle", "battle_events": events}, BASE)
    assert review.replay_history(tmp_path) == {"tested": 1, "legacy_timeouts": 0, "failures": []}
    events[1]["stalled"] = False
    review.save_case(folder, {"outcome": "stuck_repeated_battle", "battle_events": events}, BASE)
    assert review.replay_history(tmp_path)["failures"] == ["run_f7"]


def test_wave_rosters_follow_only_accepted_hud_readings(tmp_path):
    budget = cycle.BattleTimeBudget(0)
    budget.observe("2/4", "22", 1, visible=3)
    snapshot = budget.evidence(1)
    budget.observe("2/4", "22", 2, visible=1)
    budget.observe("2/4", "25", 3, visible=1)
    budget.observe("3/4", "26", 4, visible=1)
    budget.observe("3/4", "27", 5, visible=None)
    budget.observe("3/4", "96", 6, visible=7)
    assert snapshot["wave_rosters"][0]["last_visible"] == 3
    assert budget.advances == 3 and budget.last_advance == 5
    budget.expect_retry()
    budget.observe("1/4", "1", 7, visible=7)
    assert len(budget.evidence(7)["wave_rosters"]) == 2
    budget.observe("1/4", "2", 8, visible=6)
    budget.observe("1/4", "3", 9, visible=True)
    budget.observe("1/4", "4", 10, visible=13)
    event = dict(budget.evidence(10), floor=13, stalled=False, deadline_reached=False)
    rows = event["wave_rosters"]
    assert rows == [
        dict(attempt=1, wave=2, first_turn=22, first_visible=3, last_turn=25, last_visible=1),
        dict(attempt=1, wave=3, first_turn=26, first_visible=1, last_turn=26, last_visible=1),
        dict(attempt=2, wave=1, first_turn=1, first_visible=7, last_turn=2, last_visible=6),
    ]
    review.save_case(tmp_path, {"outcome": "timeout", "battle_events": [event]}, BASE)
    case = review.read_json(tmp_path / "review-case.json")
    assert review.replay_case(case)
    for change in (dict(first_visible=True), dict(last_visible=0), dict(attempt=3), dict(last_turn=5),
                   dict(first_turn=2), dict(wave=2), dict(last_visible=13)):
        bad = dict(event, wave_rosters=rows[:-1] + [dict(rows[-1], **change)])
        assert not review.replay_case(dict(case, battles=[bad]))


def test_replay_checks_battle_budget_and_attempt_evidence(tmp_path):
    budget = cycle.BattleTimeBudget(0)
    for n in (31, 32, 33):
        budget.observe("3/4", str(n), n)
    budget.expect_retry()
    budget.observe("1/4", "1", 1700)
    budget.observe("1/4", "2", 1710)
    budget.observe("1/4", "96", 1720)  # rejected raw jump
    with pytest.raises(cycle.BattleDeadlineReached):
        budget.check(0, 1800, 1801)
    event = dict(budget.evidence(1801), floor=13, stalled=True, deadline_reached=True,
                 exit_scene=None, fallback_recovered=False, recent_wave_turns=budget.recent_markers,
                 turn_advances=37)
    review.save_case(tmp_path, {"outcome": "stuck_battle_timeout", "battle_events": [event]}, BASE)
    case = review.read_json(tmp_path / "review-case.json")
    assert review.replay_case(case)
    assert case["battles"][0]["last_wave_turn"] == [1, 4, 2]
    assert case["battles"][0]["attempt_advances"] == 1
    for change in (
        {"hard_limit_remaining_sec": 12}, {"deadline_kind": None}, {"deadline_kind": "unrecognized"},
        {"verified_advances": True}, {"last_wave_turn": [5, 4, 2]}, {"last_advance_age_sec": -1},
        {"attempt_advances": 0}, {"battle_restarts": 0}, {"last_restart_from": [3, 5, 33]},
        {"deadline_kind": "progress_window", "last_advance_age_sec": 181},
    ):
        assert not review.replay_case(dict(case, battles=[dict(event, **change)])), change
    partial = dict(event)
    del partial["last_restart_from"]
    assert not review.replay_case(dict(case, battles=[partial]))


def test_replay_keeps_pre_retry_clock_and_legacy_events(tmp_path):
    event = dict(floor=13, stalled=True, deadline_reached=True, last_wave_turn=[1, 4, 8],
                 verified_advances=2, deadline_kind="progress_window", hard_limit_remaining_sec=400,
                 last_advance_age_sec=180)
    review.save_case(tmp_path, {"outcome": "stuck_battle_timeout", "battle_events": [event]}, BASE)
    case = review.read_json(tmp_path / "review-case.json")
    assert review.replay_case(case)
    assert not review.replay_case(dict(case, battles=[dict(event, last_advance_age_sec=179)]))
    for key in ("deadline_kind", "last_advance_age_sec", "hard_limit_remaining_sec"):
        del event[key]
    assert review.replay_case(dict(case, battles=[event]))


def test_replay_distinguishes_queued_debit_decision_from_current_review(tmp_path):
    event = dict(floor=14, stalled=True, battle_restarts=1, last_restart_from=[1, 1, 4],
                 attempt_advances=4, verified_advances=7, last_wave_turn=[1, 1, 5],
                 deadline_reached=False, deadline_kind=None, hard_limit_remaining_sec=953, last_advance_age_sec=31)
    summary = dict(outcome="exception:cannotOperateGameError", max_floor=14, battle_events=[event],
                   error_detail="无法核实奖励回执，保留当前画面")
    review.save_case(tmp_path, summary, BASE, previous_issue="exception:FusionDialogBlocked:F13")
    current = review.read_json(tmp_path / "review-case.json")
    assert current["expected"] == "HANDOFF" and review.replay_case(current)
    assert not review.replay_case(dict(current, expected="STARTING"))
    legacy = dict(current, expected="STARTING")
    legacy.pop("decision_version", None)
    assert review.replay_case(legacy)
    assert not review.replay_case(dict(legacy, expected="HANDOFF"))
    assert not review.replay_case(dict(legacy, battles=[dict(event, attempt_advances=0)]))
    assert not review.replay_case(dict(current, decision_version=999))
    assert not review.replay_case(dict(current, decision_version=True))
    assert not review.replay_case(dict(current, detail="其他异常"))
    assert review.recovery_action(dict(summary, decision_version=1), None) == "HANDOFF"


def test_different_floor_or_healthy_battle_resets_streak():
    stall = {"floor": 7, "stalled": True}
    assert not cycle.repeated_stall([stall, {"floor": 8, "stalled": True}])
    assert not cycle.repeated_stall([stall, {"floor": 7, "stalled": False}, stall])
    assert cycle.repeated_stall([stall, stall])


def test_same_infra_failure_escalates_on_second_and_is_replayable(pending):
    state = loop.load_state()
    review.write_json(pending.run / "cycle_summary.json", {"outcome": "lobby_ocr_failed"})
    assert loop._handle_runner_dead(state, 1) == "STARTING"
    assert loop._handle_runner_dead(state, 2) == "HANDOFF"
    case = review.read_json(pending.run / "review-case.json")
    assert case["expected"] == "HANDOFF" and review.replay_case(case)


def test_missing_summary_never_uses_old_result(pending):
    assert loop.latest_summary({"run_dir": str(pending.run.parent / "run_new")}) is None
    assert loop.latest_summary({}) is None


def test_wait_persist_resume_cache_and_exact_receipt(pending, monkeypatch):
    loop.tick()
    queued = loop.load_state()
    assert queued["phase"] == "WAIT_RESOURCES"
    assert "send" not in pending.calls
    assert "analyst_dispatched_at" not in queued
    loop.pause()
    loop.resume()
    loop.tick()
    assert loop.load_state()["last_bundle"] == queued["last_bundle"]
    pending.resources["gemini_min_pct"] = 73
    loop.tick()
    active = loop.load_state()
    assert active["phase"] == "ANALYZING" and active["request_id"] == "id1"
    assert active["quota_empty_pool"] == active["accepted_pool"] == "gemini"
    assert active["quota_empty_at"] <= active["quota_ready_at"] <= active["accepted_at"]
    assert pending.calls.count("aalc-triage") == 1
    assert pending.calls.count("send") == 1
    ticket = active["ticket"]
    assert loop.report("old", "fixed", "stale", FIX) == 2
    assert loop.report(ticket, "unchanged", "timeout", "") == 2
    assert loop.report(ticket, "fixed", "wrong", BASE) == 2
    loop.tick()
    assert loop.load_state()["phase"] == "ANALYZING"
    assert loop.report(ticket, "fixed", "verified", FIX) == 0
    assert loop.report(ticket, "fixed", "verified", FIX) == 0
    assert loop.report(ticket, "blocked", "stale", "") == 2
    monkeypatch.setattr(loop, "ensure_game_and_start", lambda state: True)
    loop.tick()
    assert loop.load_state()["phase"] == "RUNNING"
    assert pending.calls.count("send") == 1


@pytest.mark.parametrize(("override", "expected"), [
    ({}, "subscription"),
    ({"chatKeyOnAgy": True, "chatUsesAgy": False}, "paid_api"),
    ({"chatKeyOnAgy": True}, "paid_api"),
    ({"chatUsesAgy": False}, "unknown"),
    ({"chatKeyOnAgy": None}, "unknown"),
    ({"chatAgySignedOut": True}, "signed_out"),
    ({"agyAdcAuth": True}, "unknown"),
    ({"currentAccount": None}, "unknown"),
    ({"currentAccount": {"authMethod": "other"}}, "unknown"),
])
def test_chat_billing_independent_of_terminal_login(monkeypatch, override, expected):
    result = {"currentAccount": {"authMethod": "consumer"}, "chatKeyOnAgy": False,
              "chatUsesAgy": True, "chatAgySignedOut": False, **override}

    def status(args, timeout):
        assert args == ["account", "list", "--agent", "antigravity"]
        return {"ok": True, "result": result}

    monkeypatch.setattr(loop, "_orca_json", status)
    assert loop.analyst_route() == expected
    monkeypatch.setattr(loop, "_orca_json", lambda *a, **kw: None)
    assert loop.analyst_route() == "unknown"


def test_paid_or_unknown_chat_waits_and_resumes_same_ticket(pending, monkeypatch):
    pending.resources["gemini_min_pct"] = 1.6
    routes = iter(["paid_api", "unknown", "signed_out", "subscription"])
    monkeypatch.setattr(loop, "analyst_route", lambda: next(routes))
    tickets = set()
    for mode in ("paid_api", "unknown", "signed_out"):
        loop.tick()
        state = loop.load_state()
        assert state["phase"] == "WAIT_RESOURCES" and state["analyst_route"] == mode
        assert "send" not in pending.calls and "accepted_at" not in state
        assert "quota_empty_at" not in state and state["base_commit"] == BASE
        tickets.add(state["ticket"])
    loop.tick()
    state = loop.load_state()
    assert state["phase"] == "ANALYZING" and tickets == {state["ticket"]}
    assert pending.calls.count("send") == pending.calls.count("aalc-triage") == 1


@pytest.mark.parametrize("crash", [False, True])
def test_independent_review_while_waiting_has_no_cloud_receipt(pending, monkeypatch, crash):
    loop.tick()
    state = loop.load_state()
    assert loop.report(state["ticket"], "unchanged", "not completed", "") == 2
    assert loop.report("old", "fixed", "stale", FIX) == 2
    assert loop.report(state["ticket"], "fixed", "verified fix", FIX) == 0
    if crash:
        loop.save_state(state)
        pending.resources["gemini_min_pct"] = 80
        loop.tick()
    assert loop.load_state()["phase"] == "ANALYZING"
    monkeypatch.setattr(loop, "ensure_game_and_start", lambda state: True)
    loop.tick()
    final = loop.load_state()
    assert final["phase"] == "RUNNING" and final["last_review"]["commit"] == FIX
    assert "send" not in pending.calls and "accepted_at" not in final and "request_id" not in final
    assert "git" in pending.calls and loop.sys.executable in pending.calls


@pytest.mark.parametrize("verdict", ["accepted", "corrected"])
def test_pre_review_verdict_is_separate_from_fix_and_delivery(pending, monkeypatch, verdict):
    loop.tick()
    state = loop.load_state()
    ticket = state["ticket"]
    assert loop.report(ticket, "blocked", "busy", "", triage_verdict=verdict) == 2
    assert loop.report(ticket, "fixed", "verified", FIX, triage_verdict="unknown") == 2
    assert loop.report(ticket, "fixed", "verified", FIX, triage_verdict=verdict) == 0
    assert loop.report(ticket, "fixed", "verified", FIX, triage_verdict=verdict) == 0
    monkeypatch.setattr(loop, "ensure_game_and_start", lambda state: True)
    loop.tick()
    result = loop.load_state()["last_review"]
    assert result["triage_verdict"] == verdict and result["completion"] == "independent"
    assert result["triage_digest"] == state["triage_digest"] and len(result["triage_digest"]) == 64


@pytest.mark.parametrize("change", [{"analysis": "new draft"}, {"mode": "deterministic"}, {"run": "run_other"}])
def test_foreign_pre_review_cannot_get_credit_or_block_ungraded_report(pending, change):
    loop.tick()
    state = loop.load_state()
    path = Path(state["last_bundle"]).with_name("local-review.json")
    review.write_json(path, {**review.read_json(path), **change})
    assert loop.report(state["ticket"], "fixed", "checked", FIX, triage_verdict="accepted") == 2
    assert not path.with_name("review.json").exists()
    assert loop.report(state["ticket"], "fixed", "checked", FIX) == 0
    assert "triage_verdict" not in review.read_json(path.with_name("review.json"))


def test_busy_local_retries_when_ready_without_charging_cloud(pending):
    pending.resources["local"]["ready"] = False
    loop.tick()
    assert loop.load_state()["triage_mode"] == "deterministic"
    pending.resources["local"]["ready"] = True
    loop.tick()
    assert loop.load_state()["triage_mode"] == "local"
    assert "send" not in pending.calls


def test_slot_race_does_not_exhaust_review_or_duplicate_dispatch(pending, monkeypatch):
    original = review._local_command
    attempts = []

    def competing_worker(name, args, timeout):
        if name == "aalc-triage" and len(attempts) < 3:
            attempts.append(name)
            return {"digest_markdown": "F12", "triage": {
                "mode": "deterministic-fallback", "capacity_wait": True, "analysis": "",
            }}
        return original(name, args, timeout)

    monkeypatch.setattr(review, "_local_command", competing_worker)
    for i in range(3):
        loop.tick()
        state = loop.load_state()
        saved = review.read_json(pending.run.parent / state["ticket"] / "local-review.json")
        assert saved["model_attempts"] == 0 and saved["capacity_deferrals"] == i + 1
        assert saved["digest"] == "F12"
    pending.resources["gemini_min_pct"] = 20
    loop.tick()
    active = loop.load_state()
    assert active["ticket"] == state["ticket"] and active["phase"] == "ANALYZING"
    saved = review.read_json(pending.run.parent / active["ticket"] / "local-review.json")
    assert saved["model_attempts"] == 1 and saved["mode"] == "local"
    assert pending.calls.count("send") == 1


@pytest.mark.parametrize("success", [False, True])
def test_fallback_text_allows_one_retry_and_keeps_evidence(pending, monkeypatch, success):
    replies = iter([
        {"digest_markdown": "F12", "triage": {"mode": "deterministic-fallback", "analysis": "evidence"}},
        {"triage": {"mode": "direct", "analysis": "ranked"}} if success else {},
    ])
    monkeypatch.setattr(review, "_local_command", lambda *args: next(replies))
    bundle = pending.run.parent / "bundle.md"
    for _ in range(3):
        result = review.local_review(pending.run, bundle, pending.resources)
    assert result["model_attempts"] == 2 and result["digest"] == "F12"
    assert result["analysis"] == ("ranked" if success else "evidence")
    assert result["mode"] == ("direct" if success else "deterministic-fallback")


@pytest.mark.parametrize(("before", "after", "sent"), [(80, 0, False), (80, None, False), (0, 40, True)])
def test_slow_local_review_rechecks_capacity_on_same_ticket(pending, monkeypatch, before, after, sent):
    times = iter([100.0, 171.0])
    monkeypatch.setattr(loop.time, "monotonic", lambda: next(times))
    estimates = iter([before, after])
    monkeypatch.setattr(review, "capacity", lambda: dict(pending.resources, gemini_min_pct=next(estimates)))
    original = review.local_review

    def inspect_bound_ticket(run_dir, bundle, resources):
        staged = loop.load_state()
        assert staged["base_commit"] == BASE and staged["ticket"] == bundle.parent.name
        return original(run_dir, bundle, resources)

    monkeypatch.setattr(review, "local_review", inspect_bound_ticket)
    loop.tick()
    state = loop.load_state()
    assert pending.calls.count("send") == int(sent)
    assert pending.calls.count("aalc-triage") == 1
    if sent:
        assert state["quota_empty_at"] <= state["quota_ready_at"] <= state["accepted_at"]
    else:
        assert state["phase"] == "WAIT_RESOURCES" and "analyst_route" not in state


def test_short_review_once_while_regular_workers_are_deferred(pending):
    pending.resources["local"]["ready"] = False
    pending.resources["local_short_text"] = {"ready": True}
    loop.tick()
    loop.tick()
    state = loop.load_state()
    assert state["phase"] == "WAIT_RESOURCES" and state["triage_mode"] == "local"
    assert pending.calls.count("aalc-triage") == 1 and "send" not in pending.calls


def test_failed_short_review_stops_at_two_and_keeps_digest(pending, monkeypatch):
    bundle = pending.run.parent / "bundle.md"
    calls = []

    def attempt(name, args, timeout):
        calls.append(name)
        if len(calls) == 1:
            return {"digest_markdown": "F7 timeout", "triage": {"mode": "deterministic-fallback"}}
        return {}

    monkeypatch.setattr(review, "_local_command", attempt)
    for _ in range(4):
        result = review.local_review(pending.run, bundle, pending.resources)
    assert result["digest"] == "F7 timeout" and not result["analysis"]
    assert result["model_attempts"] == len(calls) == 2
    fresh = review.local_review(pending.run.parent / "run_2", bundle, pending.resources)
    assert fresh["model_attempts"] == 1 and fresh["digest"] == ""


def test_ambiguous_send_never_dispatches_twice(pending, monkeypatch):
    pending.resources["gemini_min_pct"] = 50
    original = loop._run

    def timeout(cmd, **kwargs):
        if "send" in cmd:
            pending.calls.append("sent")
            raise TimeoutExpired(cmd, 60)
        return original(cmd, **kwargs)

    monkeypatch.setattr(loop, "_run", timeout)
    loop.tick()
    loop.tick()
    assert pending.calls.count("sent") == 1
    assert loop.load_state()["phase"] == "ANALYZING"


def test_confirmed_delivery_failure_gets_one_retry(pending, monkeypatch):
    pending.resources["gemini_min_pct"] = 50
    monkeypatch.setattr(loop, "_orca_json", lambda *a, **kw: {"result": {"status": "done", "outcome": "error"}})
    for _ in range(4):
        loop.tick()
    assert loop.load_state()["phase"] == "STALLED"
    assert pending.calls.count("send") == 2
    assert pending.calls.count("aalc-triage") == 1


def test_review_follows_the_specific_successful_dispatch_and_replay(pending, monkeypatch):
    pending.resources["gemini_min_pct"] = 50
    calls = []
    original = loop._run
    replies = iter([("timed_out", "", 2), ("done", "success", 0)])

    def cli(cmd, **kw):
        if "send" in cmd:
            calls.append(cmd[-2])
        if "wait" in cmd:
            status, outcome, rc = next(replies)
            payload = {"ok": True, "result": {"requestId": "id1", "status": status, "outcome": outcome}}
            return CompletedProcess(cmd, rc, json.dumps(payload), "")
        return original(cmd, **kw)

    monkeypatch.setattr(loop, "_run", cli)
    loop.tick()
    active = loop.load_state()
    dispatch = active["dispatch_id"]
    assert f"--dispatch-id {dispatch}" in calls[0]
    assert loop.report(active["ticket"], "fixed", "reviewed", FIX, dispatch) == 0
    loop.tick()
    waiting = loop.load_state()
    assert waiting["phase"] == "ANALYZING" and "last_review" not in waiting
    monkeypatch.setattr(loop, "ensure_game_and_start", lambda state: True)
    loop.tick()
    result = loop.load_state()["last_review"]
    assert result["completion"] == "success" and result["reviewed_run"] == "run_1"
    assert result["dispatch_id"] == dispatch and result["verified_commit"] == FIX
    assert len(calls) == 1


def test_previous_attempt_cannot_file_report_after_retry(pending, monkeypatch):
    pending.resources["gemini_min_pct"] = 50
    loop.tick()
    first = loop.load_state()
    monkeypatch.setattr(loop, "_orca_json", lambda *a, **kw: {"result": {"status": "refused"}})
    loop.tick()
    assert loop.report(first["ticket"], "fixed", "late", FIX, first["dispatch_id"]) == 2
    loop.tick()
    second = loop.load_state()
    assert first["ticket"] == second["ticket"] and first["dispatch_id"] != second["dispatch_id"]
    assert loop.report(second["ticket"], "fixed", "late", FIX, first["dispatch_id"]) == 2
    assert loop.report(second["ticket"], "fixed", "reviewed", FIX, second["dispatch_id"]) == 0
    loop.tick()
    assert loop.load_state()["phase"] == "STALLED"
    assert "last_review" not in loop.load_state()


@pytest.mark.parametrize("outcome", ["unproven", "independent", "wrong_request"])
def test_verified_patch_does_not_imply_automatic_review(pending, monkeypatch, outcome):
    pending.resources["gemini_min_pct"] = 50
    loop.tick()
    active = loop.load_state()
    dispatch = "" if outcome == "independent" else active["dispatch_id"]
    assert loop.report(active["ticket"], "fixed", "verified", FIX, dispatch) == 0
    original = loop._run

    def cli(cmd, **kw):
        if "wait" in cmd:
            wrong = outcome == "wrong_request"
            result = {"requestId": "other" if wrong else "id1", "status": "done" if wrong else "unproven",
                      "outcome": "success"}
            return CompletedProcess(cmd, 0 if wrong else 1, json.dumps({"ok": True, "result": result}), "")
        return original(cmd, **kw)

    monkeypatch.setattr(loop, "_run", cli)
    monkeypatch.setattr(loop, "ensure_game_and_start", lambda state: True)
    loop.tick()
    assert loop.load_state()["last_review"]["completion"] == ("unconfirmed" if dispatch else "independent")


def test_old_timeout_log_replays_only_paired_postmortems(tmp_path):
    folder = tmp_path / "run_old"
    review.write_json(folder / "cycle_summary.json", {"outcome": "timeout"})
    log = folder.with_suffix(".log")
    log.write_text("开始执行 一次战斗\n已卡死超过1200秒\n第 7 层战后自检触发\n" * 9, encoding="utf-8")
    assert review.replay_history(tmp_path)["legacy_timeouts"] == 1
    log.write_text("开始执行 一次战斗\n第 7 层战后自检触发\n" * 9, encoding="utf-8")
    assert review.replay_history(tmp_path)["legacy_timeouts"] == 0


def test_runner_matching_excludes_editors_and_shells():
    assert loop.wd.is_runner_argv(["/usr/bin/python3", "-u", "/repo/scripts/ops/run_mirror_cycle.py"])
    assert not loop.wd.is_runner_argv(["bash", "-c", "cat scripts/ops/run_mirror_cycle.py"])
    assert not loop.wd.is_runner_argv(["python3", "-m", "pytest", "run_mirror_cycle.py"])
    assert not loop.wd.is_runner_argv(["python", "helper.py", "run_mirror_cycle.py"])


def test_runner_does_not_signal_old_or_concurrent_controllers(tmp_path, monkeypatch):
    import os

    from scripts.ops import inspect_screen as probe

    monkeypatch.setattr(cycle, "ROOT", tmp_path)
    monkeypatch.setattr(os, "kill", lambda *args: pytest.fail("must never signal other processes"))
    owners = [{"pid": 123}]
    monkeypatch.setattr(probe, "collect_processes", lambda: {"ops_runners": owners})
    monkeypatch.setattr(cycle, "_run_cycle", lambda args: pytest.fail("must not open game"))
    assert cycle._run_exclusively(None) == os.EX_TEMPFAIL
    owners.clear()

    def inside(args):
        assert cycle._run_exclusively(args) == os.EX_TEMPFAIL
        return 0

    monkeypatch.setattr(cycle, "_run_cycle", inside)
    assert cycle._run_exclusively(None) == 0
    assert cycle._run_exclusively(None) == 0


def test_passive_probe_distinguishes_script_from_text(monkeypatch):
    import io

    from scripts.ops import inspect_screen as probe

    commands = {
        "1": b"bash\x00-c\x00cat run_mirror_cycle.py",
        "2": b"python\x00-c\x00print('run_mirror_cycle.py')",
        "3": b"python3\x00-u\x00/app/run_mirror_cycle.py",
        "4": b"python\x00/app/run_15f_chunk.py",
        "5": b"python\x00/app/run_daily_once.py",
    }
    monkeypatch.setattr(probe.os, "listdir", lambda path: list(commands))
    monkeypatch.setattr(probe.os, "getpid", lambda: 10)
    monkeypatch.setattr(probe, "open", lambda path, mode: io.BytesIO(commands[path.split("/")[2]]), raising=False)
    assert [p["pid"] for p in probe.collect_processes()["ops_runners"]] == [3, 4, 5]


@pytest.mark.parametrize("props", ["", "LoadState=loaded\nActiveState=active\nMainPID=12",
                                   "LoadState=loaded\nActiveState=activating\nMainPID=0"])
def test_launch_does_not_stop_an_existing_or_unknown_unit(monkeypatch, props):
    def probe(cmd, **kw):
        assert cmd[:3] == ["systemctl", "--user", "show"]
        return CompletedProcess(cmd, 0, props, "")

    monkeypatch.setattr(loop, "_run", probe)
    monkeypatch.setattr(loop, "log", lambda msg: None)
    monkeypatch.setattr(loop.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected command"))
    assert not loop._launch_runner({})


def test_wait_for_systemd_to_collect_transient_runner(monkeypatch):
    states = iter(["loaded", "not-found"])
    monkeypatch.setattr(loop.time, "sleep", lambda seconds: None)

    def probe(cmd, **kw):
        assert cmd[:3] == ["systemctl", "--user", "show"]
        return CompletedProcess(cmd, 0, f"LoadState={next(states)}\nActiveState=inactive\nMainPID=0", "")

    monkeypatch.setattr(loop, "_run", probe)
    assert loop._runner_slot_available()


def test_no_change_only_releases_successful_reviewed_run(pending, monkeypatch):
    review.write_json(pending.run / "cycle_summary.json", {"outcome": "completed"})
    pending.resources["gemini_min_pct"] = 55
    loop.tick()
    state = loop.load_state()
    assert loop.report(state["ticket"], "unchanged", "verified healthy", "") == 0
    monkeypatch.setattr(loop, "_run", lambda cmd, **kw: CompletedProcess(cmd, 0, BASE, ""))
    assert loop._handle_analyzing(state, state["analyst_dispatched_at"] + 1) == "STARTING"


def test_foreign_commit_does_not_release_run(pending):
    pending.resources["gemini_min_pct"] = 55
    loop.tick()
    state = loop.load_state()
    assert loop.report(state["ticket"], "fixed", "verified", "f" * 40) == 0
    loop.tick()
    assert loop.load_state()["phase"] == "STALLED"


@pytest.mark.parametrize(("status", "rc", "request_id", "retry"), [
    ("refused", 1, "id1", True),
    ("fenced", 1, "id1", True),
    ("timed_out", 2, "id1", False),
    ("unproven", 1, "id1", False),
    ("shared", 1, "id1", False),
    ("refused", 1, "foreign", False),
    ("refused", 2, "id1", False),
])
def test_orca_wait_preserves_nonzero_receipts_without_duplicate_delivery(
    pending, monkeypatch, status, rc, request_id, retry,
):
    pending.resources["gemini_min_pct"] = 55
    original = loop._run

    def cli(cmd, **kw):
        if "wait" in cmd:
            payload = {"ok": True, "result": {"requestId": request_id, "status": status}}
            return CompletedProcess(cmd, rc, json.dumps(payload), "")
        return original(cmd, **kw)

    monkeypatch.setattr(loop, "_run", cli)
    loop.tick()
    ticket = loop.load_state()["ticket"]
    loop.tick()
    assert loop.load_state()["phase"] == ("WAIT_RESOURCES" if retry else "ANALYZING")
    loop.tick()
    assert loop.load_state()["ticket"] == ticket
    assert pending.calls.count("send") == (2 if retry else 1)


def test_replaced_analyst_must_match_role_and_project(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    review.write_json(config, {"analyst_session_id": "old"})
    monkeypatch.setattr(loop, "CONFIG_PATH", config)
    analyst = {"title": "分析官", "agent": "antigravity", "kind": "chat", "repo": "AALC"}
    agents = [
        dict(analyst, orcaSessionId="old", title="财务专员"),
        dict(analyst, orcaSessionId="other", repo="other", worktreeId="/home/me/Projects/AALC-other"),
    ]
    monkeypatch.setattr(loop, "_orca_json", lambda *a: {"result": {"agents": agents}})
    monkeypatch.setattr(loop, "log", lambda *a: None)
    assert loop.resolve_analyst_session() is None
    agents.append(dict(analyst, orcaSessionId="current"))
    assert loop.resolve_analyst_session() == "current"


@pytest.mark.parametrize("next_floor,expected", [(11, "WAIT_RESOURCES"), (12, "STARTING")])
def test_game_exit_after_new_turns_preserves_same_floor_limit(pending, monkeypatch, next_floor, expected):
    state = loop.load_state()
    monkeypatch.setattr(loop, "_owns_push", lambda state, pids: pids == [111])
    monkeypatch.setattr(loop.wd, "kill_runner", lambda pids: None)
    monkeypatch.setattr(loop, "check_heartbeat_staleness", lambda *a, **kw: (False, {}))
    for i, floor in enumerate((11, next_floor), 1):
        directory = pending.run.parent / f"run_{i}"
        directory.mkdir(exist_ok=True)
        review.write_json(directory / "cycle_summary.json", {"outcome": "running", "max_floor": 0})
        review.write_json(directory / "last_progress.json", {"floor": floor, "progress_seq": 5, "elapsed_sec": 125})
        state.update(phase="RUNNING", run_dir=str(directory))
        loop.save_state(state)
        monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([111], [222]))
        loop.tick()
        monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([111], []))
        loop.tick()
        state = loop.load_state()
        assert state["phase"] == ("STARTING" if i == 1 else expected)
        case = review.read_json(directory / "review-case.json")
        assert case["issue"] == f"game_lost:F{floor}" and review.replay_case(case)
        assert loop.latest_summary(state)["elapsed_sec"] == 125
    assert "send" not in pending.calls


def test_mixed_failure_replay_checks_the_actual_stop_decision(pending):
    state = dict(loop.load_state(), infra_strikes=2, previous_issue="display_lost:F7")
    review.write_json(pending.run / "cycle_summary.json", {"outcome": "runner_lost", "max_floor": 7})
    assert loop._handle_runner_dead(state, 1) == "STALLED"
    case = review.read_json(pending.run / "review-case.json")
    assert case["expected"] == "STALLED" and review.replay_case(case)
    assert not review.replay_case(dict(case, prior_strikes=0))


def test_reload_requires_completed_dispatch_not_a_shop_touch(tmp_path):
    path = tmp_path / "last_progress.json"
    hb = cycle.ProgressHeartbeat(path, now=100)
    hb.mark_progress("start", floor=13, now=100)
    hb.touch("shop", floor=13, detail="in_shop step", now=104)

    def ready(now):
        _, heartbeat = loop.check_heartbeat_staleness(path, now=now)
        return loop._reload_boundary(heartbeat, now)

    assert not ready(104)
    hb.mark_progress("shop", floor=13, detail="floor 13", now=205)
    assert ready(206)
    assert not ready(220)
    hb.touch("shop", floor=13, detail="in_shop step", now=207)
    assert not ready(207)
    hb.mark_progress("battle", floor=13, now=210)
    assert not ready(210)
    assert not loop._reload_boundary({"status": "corrupt"}, 211)


def test_coordinator_only_change_does_not_restart_game(monkeypatch):
    files = ["scripts/ops/mirror_loop.py", "scripts/ops/mirror_review.py", "tests/test_mirror_review.py"]
    monkeypatch.setattr(loop, "_run", lambda cmd, **kw: CompletedProcess(cmd, 0, "\n".join(files), ""))
    assert loop._coordinator_only_change(BASE, FIX)
    files.append("tasks/mirror/mirror.py")
    assert not loop._coordinator_only_change(BASE, FIX)


def test_missing_or_foreign_receipts_never_confirm_delivery(pending, monkeypatch):
    foreign = {"requestId": "x", "orcaSessionId": "not-analyst"}
    assert loop._send_receipt({"result": {"status": "accepted", "receipt": foreign}}, "analyst") is None
    assert loop._send_receipt({"ok": False, "requestId": "x"}, "analyst") is None
    assert loop._send_receipt({"result": {"requestId": "older-id"}}, "analyst") == "older-id"
    pending.resources["gemini_min_pct"] = None
    loop.tick()
    assert "quota_empty_at" not in loop.load_state()
    pending.resources["gemini_min_pct"] = 20
    original = loop._run

    def send_without_id(cmd, **kw):
        if "send" in cmd:
            pending.calls.append("send")
            return CompletedProcess(cmd, 0, '{"id":"envelope","result":{"status":"accepted"}}', "")
        return original(cmd, **kw)

    monkeypatch.setattr(loop, "_run", send_without_id)
    loop.tick()
    loop.tick()
    state = loop.load_state()
    assert state["phase"] == "ANALYZING" and "accepted_at" not in state
    assert pending.calls.count("send") == 1


def test_f11_time_budget_requires_real_turn_advances_and_has_hard_limit():
    budget = cycle.BattleTimeBudget(0)
    # Actual extreme phase got six submissions for two game turns.
    for marker in ("1", "1", "2", "2", "2", "2", "", "1", "95"):
        budget.observe("1/3", marker, 1199)
    assert budget.advances == 1
    with pytest.raises(cycle.BattleDeadlineReached):
        budget.check(0, 1200, 1201)
    assert budget.deadline_kind == "stage_timeout"

    active = cycle.BattleTimeBudget(0)
    for ts, wave, turn in [(1030, "1/3", "18"), (1090, "1/3", "19"), (1180, "2/3", "1")]:
        active.observe(wave, turn, ts)
    assert active.advances == 2
    active.check(0, 1200, 1300)
    with pytest.raises(cycle.BattleDeadlineReached):
        active.check(0, 1200, 1360)
    assert active.deadline_kind == "progress_window"
    capped = cycle.BattleTimeBudget(0)
    for i in range(1, 4):
        capped.observe("2/3", str(i), 1760 + i)
    with pytest.raises(cycle.BattleDeadlineReached):
        capped.check(400, 1200, 1800)
    assert capped.evidence(1800) == dict(deadline_kind="hard_limit", hard_limit_remaining_sec=0,
                                         battle_restarts=0, last_restart_from=None, attempt_advances=2,
                                         last_advance_age_sec=37, verified_advances=2, last_wave_turn=(2, 3, 3))


@pytest.mark.parametrize(("confirmed", "expected"), [(True, (1, 4, 2)), (False, (3, 4, 33))])
@pytest.mark.parametrize(("asset", "scene", "lost_again"), [
    (None, None, False),
    ("legend_assets.png", "mirror_map", False),
    ("select_encounter_reward_card_assets.png", "reward_card", False),
    ("acquire_ego_gift_card.png", "gift_card", False),
    ("legend_assets.png", None, True),
])
def test_f13_retry_needs_defeat_confirmation_and_two_distinct_markers(
    monkeypatch, confirmed, expected, asset, scene, lost_again,
):
    import importlib
    import time

    import numpy as np

    import module.expert.extreme_battle as eb

    mod = importlib.import_module("tasks.battle.battle")
    battle = mod.Battle(is_tool=True)
    frame = np.zeros((90, 160, 3), dtype=np.uint8)
    pages = iter(["defeat", "select", "animation", "select"] + (["defeat"] if lost_again else []) + ["exit"])
    turns = iter(["1", "2"])
    budget = cycle.BattleTimeBudget(time.time() - 1650)
    for n in range(31, 34):
        budget.observe("3/4", str(n), time.time() - 120)

    def take():
        auto.page = next(pages)
        return frame

    def find(asset, **kwargs):
        if auto.page == "defeat" and asset == "battle/dead_all.png":
            return [(5, 9), (5, 3), (5, 6)]
        if auto.page == "exit" and asset == exit_asset:
            return (7, 9)
        return None

    auto = SimpleNamespace(screenshot=frame, get_restore_time=lambda: None, take_screenshot=take,
                           mouse_click=lambda *_: None, mouse_to_blank=lambda: None, find_element=find,
                           click_element=lambda asset, **kw: confirmed and asset == "battle/dead_all_confirm_assets.png")
    exit_asset = f"mirror/road_in_mir/{asset}"
    monkeypatch.setattr(mod, "auto", auto)
    monkeypatch.setattr(mod, "sleep", lambda *_: None)
    monkeypatch.setattr(mod, "retry", lambda: True)
    monkeypatch.setattr(battle, "_is_select_phase_active", lambda **kw: auto.page == "select")
    monkeypatch.setattr(battle, "_battle_operation", lambda **kw: True)
    monkeypatch.setattr(battle, "_dismiss_battle_detail_drawer_if_present", lambda: False)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: ("1/4", next(turns)))
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda _: 7)
    seen = []

    def record(*args):
        seen.append(budget.last_marker)
        assert battle.fail_times == 1 and budget.exit_scene is None
        if len(seen) == 2 and asset is None:
            battle.running = False

    battle.fight(turn_budget=budget, on_turn_progress=record)
    assert seen == [(3, 4, 33), expected]
    assert budget.restarts == int(confirmed) and budget.advances == 2 + int(confirmed)
    assert budget.last_restart_from == ((3, 4, 33) if confirmed else None)
    assert budget.evidence(time.time())["attempt_advances"] == (1 if confirmed else 2)
    assert ("wave_rosters" in budget.evidence(time.time())) is confirmed
    # A resolved loss must not reach Mirror's one-failure settlement branch.
    # A later loss still needs its own confirmed restart and terminal scene.
    assert budget.exit_scene == (scene if confirmed else None)
    assert battle.fail_times == (0 if confirmed and scene else 1 + int(lost_again))
    with pytest.raises(cycle.BattleDeadlineReached):
        budget.check(time.time(), 1200, budget.started + 1800)
    assert budget.deadline_kind == "hard_limit"


def test_duplicate_and_conflicting_retry_markers_do_not_reset_or_extend_the_clock():
    budget = cycle.BattleTimeBudget(0)
    for n in range(31, 34):
        budget.observe("3/4", str(n), 1100)
    budget.expect_retry()
    for wave, number in (("1/4", "1"), ("1/4", "1"), ("1/5", "2"), ("1/4", "2"), ("1/4", "3")):
        budget.observe(wave, number, 1180)
    assert budget.last_marker == (3, 4, 33) and budget.restarts == 0
    assert budget.last_advance == 1100
    budget.expect_retry()
    budget.observe("1/4", "1", 1190)
    budget.observe("1/4", "2", 1198)
    with pytest.raises(cycle.BattleDeadlineReached):
        budget.check(0, 1200, 1200)
    assert budget.deadline_kind == "stage_timeout"


@pytest.mark.parametrize("case", [
    "continued", "submitted", "other board", "unchanged", "pending", "same dispatch", "stale",
    "zero", "wrong detail", "exited", "retry", "expired", "hard limit", "same signature",
])
def test_redispatch_needs_verified_forward_turn_without_resetting_battle_clock(tmp_path, case):
    beat = cycle.ProgressHeartbeat(tmp_path / "last_progress.json", now=100)
    first = beat.battle_budget = cycle.BattleTimeBudget(100)
    first.observe("1/3", "3", 110)
    first.observe("1/3", "5", 120)
    sig = "0" * 32
    assert beat.record_turn_progress("extreme_battle", floor=12, turn=7, action="observed wave=1/3 game_turn=5",
                                     frame_sig=sig, now=120)
    if case == "same signature":
        for i in range(3):
            assert beat.record_turn_progress("extreme_battle", floor=12, turn=8+i, frame_sig=sig, now=130+i)
    beat.battle_budget = None
    beat.mark_progress("extreme_battle", floor=12, detail="floor 12", now=326)
    if case == "exited":
        first.exit_scene = "mirror_map"
    second = beat.battle_budget = first if case == "same dispatch" else cycle.BattleTimeBudget(330)
    second.observe("1/3", "4" if case == "other board" else "5", 335)
    if case != "unchanged":
        second.observe("2/3", "6", 345)
    if case == "pending":
        second.observe("2/3", "98", 346)
    if case == "retry":
        second.restarts = 1
    if case == "expired":
        second.expired = True
    action = {"submitted": "turn_submit", "wrong detail": "observed wave=1/3 game_turn=6"}.get(
        case, "observed wave=2/3 game_turn=6")
    before = beat.progress_seq
    now = {"stale": 343, "hard limit": 1921}.get(case, 350)
    accepted = beat.record_turn_progress("extreme_battle", floor=12, turn=0 if case == "zero" else 2,
                                         action=action, frame_sig=sig, now=now)
    assert accepted == (case == "continued")
    assert beat.progress_seq == before + int(accepted)
    assert beat.last_progress_at == (350 if accepted else 326)
    if accepted:
        saved = review.read_json(beat.path)
        assert saved["battle"]["last_wave_turn"] == [2, 3, 6]
        assert saved["battle"]["verified_advances"] == 1
        assert not beat.record_turn_progress("extreme_battle", floor=12, turn=2, action=action, now=351)
        assert not beat.record_turn_progress("extreme_battle", floor=12, turn=3, now=1921)


@pytest.mark.parametrize("case", [
    "retry", "direct", "no retry", "event", "floor", "extra dispatch", "no stall", "exited",
    "wrong total", "wrong wave", "late", "duplicate", "jump", "reversed", "stale", "expired",
])
def test_retry_redispatch_needs_two_fresh_first_wave_readings(tmp_path, monkeypatch, case):
    now = 100
    monkeypatch.setattr(cycle, "time", SimpleNamespace(time=lambda: now))
    beat = cycle.ProgressHeartbeat(tmp_path / "last_progress.json", now=now)
    mirror = SimpleNamespace(floor=12, battle_total_time=0, progress_heartbeat=beat)
    events = []

    def fight():
        nonlocal now
        budget = mirror._battle_budget
        if not events:
            budget.observe("3/3", "16", 101)
            budget.observe("3/3", "17", 108)
            assert beat.record_turn_progress("extreme_battle", floor=12, turn=15, now=109,
                                             action="observed wave=3/3 game_turn=17")
            if case != "no retry":
                budget.expect_retry()
            if case == "exited":
                budget.exit_scene = "mirror_map"
            mirror._last_battle_stalled = case != "no stall"
            mirror.battle_total_time += 950
            now = 1050
            return
        mirror._last_battle_stalled = False
        wave = {"wrong total": "1/4", "wrong wave": "2/3"}.get(case, "1/3")
        first = {"late": "4", "reversed": "2"}.get(case, "1")
        second = {"late": "5", "reversed": "1", "duplicate": first, "jump": "9"}.get(case, "2")
        budget.observe(wave, first, 1053, visible=7)
        budget.observe(wave, first, 1054, visible=7)
        assert not budget.restarts and not budget.advances
        if case not in ("event", "floor"):
            assert not beat.record_turn_progress("extreme_battle", floor=12, turn=2, now=1054)
        budget.observe(wave, second, 1060, visible=6)
        if case == "expired":
            budget.expired = True
            budget.deadline_kind = "stage_timeout"
        assert bool(budget.restarts) == (case in ("retry", "direct", "stale", "expired"))
        if case not in ("event", "floor"):
            action = f"observed wave={wave} game_turn={second}"
            accepted = beat.record_turn_progress("extreme_battle", floor=12, turn=3, action=action,
                                                 now=1059 if case == "stale" else 1061)
            assert accepted == (case in ("retry", "direct"))
            if accepted:
                assert not beat.record_turn_progress("extreme_battle", floor=12, turn=3, action=action, now=1062)
                assert not beat.record_turn_progress("extreme_battle", floor=12, turn=4, now=1910)
        mirror.battle_total_time += 20
        now = 1072

    mirror._fight = fight
    cycle.watch_battles(mirror, events)
    mirror._fight()
    if case == "floor":
        mirror.floor = 13
    if case == "event":
        beat.mark_progress("event", floor=12, now=1051)
        beat.touch("extreme_battle", floor=12, now=1051.5)
    elif case != "direct":
        if case == "extra dispatch":
            beat.mark_progress("battle", floor=12, now=1050.5)
        beat.mark_progress("extreme_battle", floor=mirror.floor, now=1051)
    now = 1052
    if case == "expired":
        with pytest.raises(cycle.RepeatedBattleStall):
            mirror._fight()
    else:
        mirror._fight()
    assert events[0]["battle_restarts"] == 0
    assert all(review._valid_battle_budget(event) for event in events)
    if case in ("retry", "direct"):
        retry = events[1]
        assert retry["progress_updates"] == retry["verified_advances"] == retry["attempt_advances"] == 1
        assert retry["last_restart_from"] == (3, 3, 17)
        assert retry["wave_rosters"] == [dict(attempt=2, wave=1, first_turn=1, first_visible=7,
                                                last_turn=2, last_visible=6)]


def test_fallback_reports_observed_turn_separately_from_submission_and_clears_on_exit(tmp_path):
    beat = cycle.ProgressHeartbeat(tmp_path / "last_progress.json")
    mirror = SimpleNamespace(floor=13, battle_total_time=0, progress_heartbeat=beat)

    def fight():
        budget = mirror._battle_budget
        t = budget.started
        budget.observe("2/4", "27", t)
        assert budget.evidence(t)["last_advance_age_sec"] is None
        budget.observe("2/4", "28", t + 20)
        budget.observe("2/4", "92", t + 35)
        beat.record_turn_progress(scene="extreme_battle", floor=13, turn=37, action="fallback_turn_submit", now=t + 40)
        saved = review.read_json(beat.path)
        assert saved["battle"]["last_wave_turn"] == [2, 4, 28]
        assert saved["battle"]["unconfirmed_wave_turn"] == [2, 4, 92]
        assert saved["battle"]["last_advance_age_sec"] == 20
        assert saved["battle"]["hard_limit_remaining_sec"] == 1760
        assert saved["battle"]["verified_advances"] == saved["progress_seq"] == 1
        assert saved["detail"] == "floor 13 fallback_turn_submit #37"
        assert not beat.record_turn_progress(scene="extreme_battle", floor=13, turn=37, now=t + 41)
        assert beat.snapshot(t + 50)["battle"]["last_advance_age_sec"] == 30
        assert beat.progress_seq == 1

    mirror._fight = fight
    events = []
    cycle.watch_battles(mirror, events)
    mirror._fight()
    assert events[0]["last_wave_turn"] == (2, 4, 28)
    assert events[0]["progress_updates"] == 1 and events[0]["unconfirmed_wave_turn"] == (2, 4, 92)
    assert events[0]["deadline_kind"] is None
    assert "battle" not in beat.snapshot()
    beat.mark_progress("shop", floor=13)
    assert "battle" not in review.read_json(beat.path)


def test_sparse_f5_observations_do_not_change_time_limits_or_imply_turn_count(tmp_path):
    # 17 heartbeat updates, four HUD samples and no verified incremental advance.
    budget = cycle.BattleTimeBudget(0)
    for at, observed in enumerate((2, 8, 12, 16), start=1):
        budget.observe("1/1", str(observed), at * 130)
    event = dict(budget.evidence(718), floor=5, elapsed_sec=717.56, progress_updates=17)
    report = review.review_cycle(tmp_path, dict(outcome="completed", battle_events=[event]))
    slow = report["slowest_battle"]
    assert slow["last_wave_turn"] == [1, 1, 2] and slow["unconfirmed_wave_turn"] == [1, 1, 16]
    assert slow["progress_updates"] == 17 and slow["verified_advances"] == 0
    assert "turn_advances" not in slow
    assert any("未通过连续校验" in note for note in report["review"])
    assert report["stalls"] == 0
    with pytest.raises(cycle.BattleDeadlineReached):
        budget.check(0, 1200, 1200)
    assert budget.deadline_kind == "stage_timeout"


@pytest.mark.parametrize("latest,show", [
    ([1, 1, 16], True), ((1, 1, 2), False), (None, False), ("1/1", False),
    ([0, 1, 2], False), ([1, 1, False], False), ([4, 2, 1], False),
])
def test_legacy_activity_count_and_turn_readings_remain_distinct(tmp_path, latest, show):
    event = dict(floor=5, elapsed_sec=718, turn_advances=17, last_wave_turn=(1, 1, 2),
                 verified_advances=0, recent_wave_turns=[[1, 1, 2], latest])
    snapshot = json.dumps(event)
    report = review.review_cycle(tmp_path, dict(outcome="completed", battle_events=[event]))
    slow = report["slowest_battle"]
    assert slow["last_wave_turn"] == [1, 1, 2] and slow["progress_updates"] == 17
    assert ("unconfirmed_wave_turn" in slow) is show
    assert json.dumps(event) == snapshot


def test_unconfirmed_marker_clears_after_two_consistent_reads():
    budget = cycle.BattleTimeBudget(0)
    budget.observe("1/1", "2", 10)
    budget.observe("1/1", "16", 20)
    assert budget.evidence(21)["unconfirmed_wave_turn"] == (1, 1, 16)
    budget.observe("1/1", "17", 30)
    verified = budget.evidence(31)
    assert "unconfirmed_wave_turn" not in verified
    assert verified["last_wave_turn"] == (1, 1, 17) and verified["verified_advances"] == 1


def test_f11_cumulative_turns_across_waves_keep_a_live_battle_running():
    budget = cycle.BattleTimeBudget(0)
    # The failed run stopped accepting progress at wave 1, turn 10.
    # The next screen inspection showed wave 3, turn 20.
    for turn in range(9, 21):
        wave = 1 if turn <= 10 else 2 if turn <= 16 else 3
        budget.observe(f"{wave}/3", str(turn), 600 + 60 * (turn - 9))
    assert budget.last_marker == (3, 3, 20)
    assert budget.advances == 11 and budget.resyncs == 0
    budget.check(125, 1200, 1325.5)
    with pytest.raises(cycle.BattleDeadlineReached):
        budget.check(125, 1200, 1440)


def test_missed_wave_needs_two_distinct_confirmations_and_does_not_invent_turns():
    budget = cycle.BattleTimeBudget(0)
    budget.observe("1/3", "10", 1000)
    for wave, number in [("3/3", "20"), ("3/3", "20"), ("3/4", "21"), ("1/3", "9"), ("3/3", "20")]:
        budget.observe(wave, number, 1100)
    assert budget.last_marker == (1, 3, 10) and budget.advances == 0
    budget.observe("3/3", "21", 1160)
    assert budget.last_marker == (3, 3, 21) and budget.advances == budget.resyncs == 1
    budget.observe("3/3", "22", 1190)
    budget.check(0, 1200, 1300)
    for i in range(20):
        budget.observe("3/3", "22", 1300 + i)
        budget.observe("1/3", "5", 1300 + i)
    assert budget.last_advance == 1190 and len(budget.recent_markers) == 12
    with pytest.raises(cycle.BattleDeadlineReached):
        budget.check(0, 1200, 1370)


@pytest.mark.parametrize("second_floor", [11, 12])
@pytest.mark.parametrize(("asset", "scene"), [
    ("select_encounter_reward_card_assets.png", "reward_card"),
    ("acquire_ego_gift_card.png", "gift_card"),
    ("legend_assets.png", "mirror_map"),
    (None, None),
])
def test_fallback_streak_uses_final_scene_and_same_floor(tmp_path, monkeypatch, second_floor, asset, scene):
    import importlib

    import module.expert.extreme_battle as eb
    import tasks.mirror.mirror as mir

    battle_mod = importlib.import_module("tasks.battle.battle")
    mirror = object.__new__(mir.Mirror)
    mirror.hard_mode = mirror.endless_mode = mirror.settle_on_hopeless = True
    mirror._request_forfeit_settle = False
    mirror._pre_battle_map_alive = 12
    mirror._read_settled_map_alive = lambda **kw: (None, None)
    mirror.battle_total_time = 0
    mirror.avoid_skill_3 = mirror.prioritize_skill_3 = mirror.defense_first_round = False
    mirror.defense_for_solo_state = None
    mirror.expert_advisor = SimpleNamespace(is_enabled=True, get_combat_escalation_floor=lambda: 8,
                                            on_battle_finished=lambda **kw: None)
    mirror.progress_heartbeat = cycle.ProgressHeartbeat(tmp_path / "last_progress.json")
    mirror._dismiss_battle_detail_drawer_if_present = lambda: False
    mirror._save_forensic_screenshot = lambda: None
    mirror._consecutive_battle_stalls = 0
    monkeypatch.setattr(eb, "run_extreme_battle",
                        lambda floor, **kw: eb.ExtremeBattleSummary(floor=floor, outcome="stalled"))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: None)
    reward = f"mirror/road_in_mir/{asset}"
    fake_auto = SimpleNamespace(take_screenshot=lambda: object(), get_restore_time=lambda: None,
                                find_element=lambda asset, **kw: asset == reward)
    monkeypatch.setattr(battle_mod, "auto", fake_auto)
    monkeypatch.setattr(mir, "battle", battle_mod.Battle(is_tool=True))
    if asset is None:
        monkeypatch.setattr(mir.battle, "fight", lambda **kw: None)
    events = []
    cycle.watch_battles(mirror, events)
    mirror.floor = 11
    mirror._fight()
    mirror.floor = second_floor
    if asset is None and second_floor == 11:
        with pytest.raises(cycle.RepeatedBattleStall):
            mirror._fight()
    else:
        mirror._fight()
    assert not mirror._request_forfeit_settle
    assert mirror._last_battle_stalled is (scene is None)
    assert len(events) == 2 and all(e["stalled"] is (scene is None) for e in events)
    assert all(e["fallback_recovered"] is bool(scene) and e["exit_scene"] == scene for e in events)
    outcome = "stuck_repeated_battle" if scene is None and second_floor == 11 else "timeout"
    review.save_case(tmp_path, {"outcome": outcome, "battle_events": events}, BASE)
    assert review.replay_case(review.read_json(tmp_path / "review-case.json"))


@pytest.mark.parametrize("change", [
    {"stalled": True},
    {"exit_scene": None},
    {"exit_scene": "unknown"},
    {"fallback_recovered": "false"},
])
def test_replay_rejects_contradictory_recovery_even_across_floors(tmp_path, change):
    win = dict(floor=11, stalled=False, deadline_reached=False, exit_scene="reward_card", fallback_recovered=True)
    events = [dict(win, **change), dict(floor=12, stalled=True)]
    review.save_case(tmp_path, {"outcome": "timeout", "battle_events": events}, BASE)
    assert not review.replay_case(review.read_json(tmp_path / "review-case.json"))


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_lower_winrate_guide_requires_matching_control_positions_and_arrow(scale):
    import numpy as np

    from module.expert import screen_state as ss

    def px(n):
        return round(n * scale)

    def box(x, y):
        return [[px(x - 10), px(y - 4)], [px(x + 10), px(y - 4)],
                [px(x + 10), px(y + 4)], [px(x - 10), px(y + 4)]]

    frame = np.zeros((px(1440), px(2560), 3), dtype=np.uint8)
    gear = frame[px(1230):px(1290), px(1820):px(1910)]
    arrow = frame[px(1310):px(1350), px(1965):px(1990)]
    gear[:] = [0, 122, 245]
    reply = {"txts": ["酷率", "伤害"], "boxes": [box(152, 98), box(110, 166)]}

    def locate():
        return ss.guided_winrate_target(frame, ocr_fn=lambda _: reply)

    assert locate() is None
    arrow[:] = [0, 235, 255]
    assert locate() == (px(1900) + px(152), px(1235) + px(98))
    reply["txts"][0] = "率"
    assert locate() is not None
    arrow[:px(26)] = 0
    assert locate() is None
    arrow[:] = [0, 235, 255]
    reply["boxes"][0] = box(120, 98)
    assert locate() is None
    reply["boxes"][0] = box(152, 98)
    reply["txts"][0] = "胜率"
    assert locate() is not None
    reply["txts"][1] = "取消"
    assert locate() is None
    reply["txts"][1] = "伤害"
    reply["boxes"].reverse()
    assert locate() is None
    reply["boxes"].reverse()
    gear[:] = 0
    assert locate() is None
    gear[:] = [0, 122, 245]
    reply.pop("boxes")
    assert locate() is None


@pytest.mark.parametrize("scale", [.5, .75, 1.0])
def test_trial_status_rejects_missing_anchors_and_unrelated_confirmations(monkeypatch, scale):
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    def px(n):
        return round(n * scale)

    frame = np.zeros((px(1440), px(2560), 3), dtype=np.uint8)
    for top in (951, 1019):
        frame[px(top):px(top + 12), px(1066):px(1494)] = (0, 160, 245)
    assert ss.trial_status_target(frame, lambda _: pytest.fail("skip OCR without the trial icon")) is None
    frame[px(468):px(565), px(842):px(933)] = (110, 0, 230)

    def locate(*items):
        reply = {"txts": [name for name, x, y in items],
                 "boxes": [[[px(x + dx) - px(760), px(y + dy) - px(170)] for dx, dy in
                            ((-8, -4), (8, -4), (8, 4), (-8, 4))] for name, x, y in items]}
        return ss.trial_status_target(frame, lambda _: reply)

    labels = [("状态效果", 1280, 245), ("追加的苦难", 1042, 485), ("层数", 1616, 488), ("确认", 1314, 990)]
    # Use the measured box center. Rounding its two edges at 1080p gives y=743.
    assert locate(*labels) == ((px(1306) + px(1322)) // 2, (px(986) + px(994)) // 2)
    for i in range(len(labels)):
        assert locate(*labels[:i], *labels[i + 1:]) is None
    assert locate(*labels, labels[-1]) is None
    assert locate(*labels, ("放弃", 1200, 670)) is None
    assert locate(*labels, ("另一个选项", 1420, 980)) is None
    assert locate(*labels[:-1], ("确认", 1190, 990)) is None
    assert ss.trial_status_target(frame, lambda _: {"txts": ["确认"], "boxes": []}) is None
    assert eb._detect_screen_phase(frame, scale) == "trial_status"
    assert eb._submission_state(frame, scale, verify_only=True) == "unverified"
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "auto", SimpleNamespace())
    assert not eb._submit_battle_turn(scale, preserve_manual_chain=True)


@pytest.mark.parametrize("second, drawer, expected", [
    ((1314, 990), False, [(1314, 990)]),
    ((1314, 990), True, []),
    ((1334, 990), False, []),
    (None, False, []),
])
def test_trial_status_cannot_repeat_or_consume_a_turn(monkeypatch, second, drawer, expected):
    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    frames = iter(["panel", "second", "persistent", "persistent", "finished", "finished"])
    actions, checked = [], []
    monkeypatch.setattr(eb, "auto", SimpleNamespace(
        input_handler=SimpleNamespace(key_press=actions.append), mouse_click=lambda *xy: actions.append(xy),
    ))
    monkeypatch.setattr(eb, "_scale", lambda: 1.0)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda f, _: "victory" if f == "finished" else "trial_status")
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(ss, "guided_winrate_target", lambda f: None)
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (drawer, []))

    def target(f):
        checked.append(f)
        return {"panel": (1314, 990), "second": second}.get(f)

    monkeypatch.setattr(ss, "trial_status_target", target)
    result = eb.run_extreme_battle(11)
    assert result.outcome == "victory" and result.turns == 0
    assert actions == expected
    assert checked == ["panel", "second"] + ([] if expected else ["persistent"])


@pytest.mark.parametrize("second, drawer, expected", [
    ((2054, 1335), False, [(2054, 1335)]),
    ((2054, 1335), True, []),
    ((2090, 1355), False, []),
    (None, False, []),
])
def test_guided_winrate_only_clicks_a_confirmed_pair_once(monkeypatch, second, drawer, expected):
    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    actions = []
    frames = iter(["guide", "check", "guide", "check", "finished", "finished"])
    monkeypatch.setattr(eb, "auto", SimpleNamespace(
        input_handler=SimpleNamespace(key_press=actions.append),
        mouse_click=lambda *xy: actions.append(xy),
    ))
    monkeypatch.setattr(eb, "_scale", lambda: 1.0)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda frame, _: "victory" if frame == "finished" else "select")
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(ss, "guided_winrate_target", lambda f: {
        "guide": (2052, 1333), "check": second, "finished": None,
    }[f])
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (drawer, []))
    result = eb.run_extreme_battle(13)
    assert result.outcome == "victory"
    assert actions == expected


@pytest.mark.parametrize("scale", [0.5, 0.75, 1])
@pytest.mark.parametrize("case", ["disabled", "active", "faded", "title", "cancel", "different", "none"])
def test_sapling_never_confirms_a_disabled_or_changed_panel(monkeypatch, scale, case):
    import numpy as np

    from module.expert import extreme_battle as eb

    frame = np.zeros((round(1440 * scale), round(2560 * scale), 3), np.uint8)
    frame[round(1027*scale):round(1076*scale), round(1867*scale):round(1970*scale)] = 230 if case == "active" else 68
    frame[round(1027*scale):round(1076*scale), round(1410*scale):round(1518*scale)] = 75 if case == "faded" else 239
    after = frame.copy()
    if case == "different":
        after[:] = 0
    words = iter(["请选择" if case == "title" else "选择光之树苗能力",
                  "购买" if case == "cancel" else "取消", "发动"] * 2)
    clicks = []
    moves = []
    monkeypatch.setattr(eb, "_default_ocr_text", lambda _: next(words))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: None if case == "none" else after)
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "auto", SimpleNamespace(mouse_click=lambda *p: clicks.append(p),
                                                   input_handler=SimpleNamespace(mouse_to_blank=moves.append)))
    assert eb.close_disabled_sapling(frame) == (case == "disabled")
    assert clicks == ([(round(1461*scale), round(1052*scale))] if case == "disabled" else [])
    assert moves == ([(round(340*scale), round(110*scale))] if case == "disabled" else [])


@pytest.mark.parametrize("requested", [True, False])
def test_sapling_selection_must_return_to_the_board_after_activation(monkeypatch, requested):
    from module.expert import extreme_battle as eb

    frames = iter(["panel", "wait", "board"])
    calls = []
    monkeypatch.setattr(eb, "_request_morositas", lambda _: requested)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    monkeypatch.setattr(eb, "disabled_sapling_cancel", lambda f: (1461, 1052) if f == "panel" else None)
    monkeypatch.setattr(eb, "close_disabled_sapling", calls.append)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda f, _: "select" if f == "board" else "loading")
    assert eb._try_activate_morositas(1) is None
    assert eb._try_activate_morositas(1) is None
    assert eb._try_activate_morositas(1) is requested
    assert calls == ["panel"]


@pytest.mark.parametrize("scale", [0.5, 0.75, 1])
def test_pending_aim_requires_tip_tail_and_two_skill_panels(monkeypatch, scale):
    import cv2
    import numpy as np

    from module.expert import extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[175:204, 737:783] = [0, 210, 255]

    def scaled():
        return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    assert not eb._aim_at_probe(scaled(), scale)
    frame[271:389, 767:781] = [0, 98, 249]
    assert eb._aim_at_probe(scaled(), scale)
    frame[175:204] = 0
    assert not eb._aim_at_probe(scaled(), scale)
    for title, panels, ok in [
        ("绝对优势", "绝对优势 技能效果 技能效果", True), ("优势", "绝对优势 技能效果 技能效果", False),
        ("绝对优势", "绝对优势 技能效果", False), ("绝对优势", "绝对劣势 技能效果 技能效果", False),
    ]:
        monkeypatch.setattr(eb, "_default_ocr_text", lambda box: title if len(box) == 82 else panels)
        assert eb._dominant_clash_preview(scaled()) is ok


@pytest.mark.parametrize("case", [
    "ok", "guide", "no_pointer", "changed_slot", "drawer", "status", "missing_frame", "bad_preview",
    "tooltip", "still_lowered", "no_portraits", "not_select",
])
def test_targeting_pointer_cannot_submit_an_unverified_chain(monkeypatch, case):
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    frames = [np.full((2, 2, 3), i, np.uint8) for i in range(7)]
    if case == "missing_frame":
        frames[2] = None
    shots = iter(frames[1:])
    moves, clicks = [], []
    monkeypatch.setattr(eb, "auto", SimpleNamespace(input_handler=SimpleNamespace(mouse_to_blank=moves.append),
                                                   mouse_click=lambda *p: clicks.append(p)))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **_: next(shots))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: f is frames[3] and case == "status")
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (f is frames[2] and case == "drawer", []))
    monkeypatch.setattr(ss, "guided_winrate_target", lambda f: (2050, 1332) if case == "guide" else None)
    monkeypatch.setattr(eb, "_aim_at_probe", lambda f, _: case not in ("guide", "no_pointer") and f is not frames[0])
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, _:
                        (1879, 1253) if f[0, 0, 0] < 5 or case == "still_lowered" else (1850, 1132))
    monkeypatch.setattr(eb, "_detect_focused_enemy_slots_bgr", lambda f, _:
                        [(1440 if case == "changed_slot" and f is frames[2] else 1418, 495)])
    monkeypatch.setattr(eb, "_dominant_clash_preview", lambda f:
                        case != "tooltip" and (case != "bad_preview" or f is frames[3]))
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda f: None if case == "no_portraits" else 7)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: "loading" if case == "not_select" else "select")
    result = eb._resolve_lower_pointer(frames[0], (2053, 1333), 1, lambda: None)
    assert result == {"ok": "linked", "guide": "guide"}.get(case, "uncertain")
    assert moves[0] == (740, 153)
    assert clicks == ([(1418, 495)] if case in ("ok", "still_lowered", "no_portraits", "not_select") else [])


def test_verified_pending_aim_submits_once_without_reassigning(monkeypatch):
    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    actions = []
    shots = iter(["guide", "check", "finished", "finished"])
    monkeypatch.setattr(eb, "auto", SimpleNamespace(
        input_handler=SimpleNamespace(key_press=actions.append), mouse_click=lambda *xy: actions.append(xy)))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(shots))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda frame, _: "victory" if frame == "finished" else "select")
    monkeypatch.setattr(eb, "_resolve_lower_pointer", lambda *a: "linked")
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(ss, "guided_winrate_target", lambda f: (2054, 1335) if f != "finished" else None)
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (False, []))
    result = eb.run_extreme_battle(12)
    assert result.outcome == "victory" and actions == ["return"]


@pytest.fixture
def tracked_extreme(tmp_path, monkeypatch):
    import time

    import numpy as np

    import module.expert.extreme_battle as eb
    import tasks.mirror.mirror as mir

    mirror = object.__new__(mir.Mirror)
    mirror.hard_mode = mirror.endless_mode = mirror.settle_on_hopeless = True
    mirror.floor = 13
    mirror.battle_total_time = 0.0
    mirror._pre_battle_map_alive = 12
    mirror._request_forfeit_settle = False
    mirror.avoid_skill_3 = mirror.prioritize_skill_3 = mirror.defense_first_round = False
    mirror.defense_for_solo_state = None
    mirror.progress_heartbeat = cycle.ProgressHeartbeat(tmp_path / "last_progress.json")
    mirror.expert_advisor = SimpleNamespace(is_enabled=True, on_battle_finished=lambda **kw: None)
    mirror._dismiss_battle_detail_drawer_if_present = lambda: False
    mirror._read_settled_map_alive = lambda **kw: (None, None)
    shots, actions, events = [], [], []
    mirror._save_forensic_screenshot = lambda: shots.append("saved")
    clock = SimpleNamespace(time=time.time, monotonic=time.monotonic, sleep=lambda _: None)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    monkeypatch.setattr(eb, "time", clock)
    monkeypatch.setattr(eb, "auto", SimpleNamespace(input_handler=SimpleNamespace(key_press=actions.append)))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: "select")
    monkeypatch.setattr(eb, "_default_ocr_text", lambda crop: "")
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda *_a, **_kw: False)
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_a: [])
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_manual_chain_ready", lambda *_a: True)
    original_submit = eb._submit_battle_turn
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda *a, **kw: actions.append("submit") or True)
    monkeypatch.setattr(mir, "battle", SimpleNamespace(fight=lambda **kw: pytest.fail("unexpected fallback")))
    cycle.watch_battles(mirror, events)
    return SimpleNamespace(mirror=mirror, eb=eb, clock=clock, battle=mir.battle, actions=actions,
                           events=events, shots=shots, original_submit=original_submit)


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_focused_target_scan_only_extends_for_lowered_controls(monkeypatch, scale):
    import cv2
    import numpy as np

    from module.expert import extreme_battle as eb

    image = np.zeros((1440, 2560, 3), dtype=np.uint8)
    rim = np.array([[4, -49], [23, -49], [49, -14], [37, 29], [12, 42]], dtype=np.int32)
    cv2.polylines(image, [rim + [1022, 626]], False, (45, 55, 155), 10)
    image[469:498, 1003:1041] = (160, 190, 220)
    image[525:555, 1018:1025] = (160, 190, 220)
    scaled = cv2.resize(image, None, fx=scale, fy=scale)
    monkeypatch.setattr(eb, "_lowered_controls", lambda *a: False)
    assert not eb._detect_focused_enemy_slots_bgr(scaled, scale)
    monkeypatch.setattr(eb, "_lowered_controls", lambda *a: True)
    point, = eb._detect_focused_enemy_slots_bgr(scaled, scale)
    assert abs(point[0] / scale - 1022) < 8 and abs(point[1] / scale - 626) < 8


@pytest.mark.parametrize("text,expected", [
    ("全体罪人获得呼吸法", False), ("敌人已经死亡", False), ("接受结果", False),
    ("[On Defeat] gain 1", False), ("前往关卡入场界面", False),
    ("全体罪人已经死亡", False), ("全体罪人已经死亡，重试关卡 消耗狂气", False),
    ("参加战斗的全体罪人 已经死亡。接受结果并前往关卡入场界面", True),
    ("全体罪人已经死亡。 重试关卡", True), ("DEFEAT", True),
])
def test_defeat_needs_a_result_not_a_skill_description(text, expected):
    from module.expert.progress_watchdog import has_defeat_markers
    assert has_defeat_markers(text) is expected


@pytest.mark.parametrize("wave,phase,reported", [
    ("1/3", "victory", "unknown"), ("2/3", "victory", "unknown"),
    ("3/3", "victory", "victory"), ("1/1", "victory", "victory"), ("1/3", "defeat", "defeat"),
])
def test_mid_battle_handoff_does_not_teach_a_pack_victory(monkeypatch, tracked_extreme, wave, phase, reported):
    from tasks.battle import battle

    eb = tracked_extreme.eb
    reports = []
    advisor = SimpleNamespace(on_extreme_battle_finished=lambda **kw: reports.append(kw["summary"]))
    screens = iter(["select", "select", phase, phase])
    turns = iter(["6", "7"])
    monkeypatch.setattr(battle, "fail_times", 0)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(screens))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: (wave, next(turns)))
    result = eb.run_extreme_battle(12, advisor=advisor)
    assert result.outcome == phase
    report, = reports
    assert report["outcome"] == reported
    if reported == "unknown":
        assert report["controller_outcome"] == "victory"
        assert report["last_wave_turn"] == (int(wave[0]), 3, 7)
    else:
        assert "controller_outcome" not in report


@pytest.mark.parametrize("case", ["single", "changed", "stale", "first", "second", "new_battle", "deadline"])
def test_extreme_retry_stays_in_the_same_budget_and_requires_a_real_restart(monkeypatch, tracked_extreme, case):
    from module.expert.progress_watchdog import BattleDeadlineReached, BattleTimeBudget
    from tasks.base import back_init_menu as menu
    from tasks.battle import battle

    t = tracked_extreme
    eb = t.eb
    budget = BattleTimeBudget(t.clock.time())
    budget.observe("1/1", "3", t.clock.time())
    start = budget.started
    clicks, reports = [], []
    monkeypatch.setattr(battle, "fail_times", 0)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *p: clicks.append(p), raising=False)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *a: (1820, 1100))
    phases = ["defeat", "animating" if case == "single" else "defeat"]
    if case in ("first", "second", "new_battle"):
        phases.extend(["defeat", "defeat", "select"])
        if case != "first":
            phases.append("select")
        if case == "second":
            phases.extend(["defeat", "defeat"])
    sequence = iter(phases + ["victory"])
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(sequence))
    turns = iter(["1", "2"])
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/1", next(turns)))
    controls = ((1300, 666), (1300, 1050))
    probes = iter([controls, None if case == "changed" else controls, None if case == "stale" else controls])
    monkeypatch.setattr(menu, "defeat_retry_controls", lambda _: next(probes))
    if case == "deadline":
        monkeypatch.setattr(eb.time, "time", lambda: start+1801)
        with pytest.raises(BattleDeadlineReached):
            eb.run_extreme_battle(12, turn_budget=budget)
        assert clicks == []
        return
    advisor = SimpleNamespace(on_extreme_battle_finished=lambda **kw: reports.append(kw))
    result = eb.run_extreme_battle(12, advisor=advisor, turn_budget=budget)
    assert clicks == ([] if case in ("single", "changed") else [controls[0]] if case == "stale" else list(controls))
    assert budget.restarts == int(case in ("new_battle", "second")) and budget.started == start
    assert battle.fail_times == int(case == "second")
    assert budget.defeat_confirmed is (case == "second")
    assert result.outcome == ("defeat" if case == "second" else "victory")
    if case == "second":
        assert hasattr(reports[0]["screenshot"], "save")


@pytest.mark.parametrize("scale", [1, .75, .5])
@pytest.mark.parametrize("case", [
    "ok", "wrong bar", "lower gear", "no gear", "guide", "pointer", "trial", "labels", "shift", "duplicate",
])
def test_retry_board_verifies_normal_unlit_gear_and_both_button_positions(monkeypatch, scale, case):
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    image = np.zeros((round(1440 * scale), round(2560 * scale), 3), np.uint8)
    monkeypatch.setattr(eb, "_fielded_bar", lambda f: (7, 8) if case == "wrong bar" else (7, 7))
    monkeypatch.setattr(ss, "guided_winrate_target", lambda f: (1, 2) if case == "guide" else None)
    monkeypatch.setattr(eb, "_aim_at_probe", lambda *_: case == "pointer")
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: case == "trial")
    gear = (1830 * scale, (1203 if case == "lower gear" else 1096) * scale)
    monkeypatch.setattr(eb, "_unlit_battle_gear", lambda *a: None if case == "no gear" else gear)
    labels = ["胜率", "伤害"]
    points = [(round(74 * scale), round(y * scale)) for y in (80, 160)]
    if case == "labels":
        labels.reverse()
    if case == "shift":
        points[0] = points[1]
    if case == "duplicate":
        labels.append("胜率")
    monkeypatch.setattr(ss, "_safe_ocr", lambda f: (labels, points))
    assert eb._unlit_retry_board(image, scale) is (case == "ok")
    assert not eb._unlit_retry_board(None, scale)


@pytest.mark.parametrize("second", ["dim", "lit", "missing", "drawer", "trial", "lowered"])
def test_manual_chain_does_not_submit_an_unassigned_gear(monkeypatch, second):
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    actions = []
    monkeypatch.setattr(eb, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(eb, "auto", SimpleNamespace(input_handler=SimpleNamespace(key_press=actions.append)))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *args, **kw: "select")
    dark, next_frame = [np.zeros((48, 64, 3), np.uint8) for _ in range(2)]
    frames = iter([dark, next_frame if second != "missing" else None])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kwargs: next(frames))
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *_: False)
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (second == "drawer" and f is next_frame, []))
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: second == "trial" and f is next_frame)
    monkeypatch.setattr(eb, "lowered_six_targets", lambda f, s: second == "lowered" and f is next_frame)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *a: (1837, 1244))
    monkeypatch.setattr(eb, "_unlit_retry_board", lambda f, s: f is dark or second == "dim")
    if second == "lit":
        assert eb._manual_chain_ready(1.0)
    else:
        assert not eb._submit_battle_turn(1.0, preserve_manual_chain=True)
    assert not actions and list(frames) == []


@pytest.mark.parametrize("second", ["pending", "departed", "unverified"])
def test_pending_frame_is_reused_only_on_confirmed_failed_departure(monkeypatch, second):
    from module.expert import extreme_battle as eb

    captures, actions = [], []
    final = object()
    frames = iter([object(), object(), final])
    states = iter(["select", "pending", second])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    monkeypatch.setattr(eb, "_manual_chain_ready", lambda scale: True)
    monkeypatch.setattr(eb, "_submission_state", lambda *args, **kw: next(states))
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *args, **kw: actions.append("gear"))
    monkeypatch.setattr(eb, "auto", SimpleNamespace(input_handler=SimpleNamespace(key_press=actions.append)))
    monkeypatch.setattr(eb, "time", SimpleNamespace(sleep=lambda _: None))
    result = eb._submit_battle_turn(1, same_turn_streak=3, preserve_manual_chain=True, on_pending=captures.append)
    assert result == (second == "departed") and actions == ["return", "gear"]
    assert captures == ([final] if second == "pending" else [])
    assert list(frames) == []


@pytest.mark.parametrize("case", [
    "winrate", "damage", "wrong owner", "guide", "trial", "no template", "moved", "no card",
    "wrong labels", "drawer", "press only", "stale orange",
])
@pytest.mark.parametrize("owners", [1, 4])
def test_dim_five_actions_only_allow_verified_reassignment(monkeypatch, case, owners):
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    board = np.zeros((1440, 2560, 3), np.uint8)
    for y in (1090, 1170):
        board[y-5:y+5, 1813:1911] = (106, 198, 251)
    actions = []
    monkeypatch.setattr(eb, "auto", SimpleNamespace(mouse_click=lambda *p: actions.append(p)))
    monkeypatch.setattr(eb, "time", SimpleNamespace(sleep=lambda *_: None))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: board)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_: (1865, 1138) if case == "stale orange" else None)
    monkeypatch.setattr(eb, "_fielded_bar", lambda *_: (2, 5) if case == "wrong owner" else (owners, 5))
    monkeypatch.setattr(ss, "guided_winrate_target", lambda *_: (12, 24) if case == "guide" else None)
    monkeypatch.setattr(ss, "trial_status_layout", lambda *_: case == "trial")
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda *_: (case == "drawer", []))
    monkeypatch.setattr(ss, "_safe_ocr", lambda img: (
        ["胜率", "重试" if case == "wrong labels" else "伤害"], [(96, 90), (96, 170)]))

    def match(frame, file, **kw):
        if "gear_right" in file:
            pt = None if case == "no template" else (1678, 1198 if case == "moved" else 1100)
        else:
            pt = None if case == "no card" else (1801, 1128)
        return bool(pt), .96 if pt else 0, pt

    monkeypatch.setattr(ss, "_match_template_presence", match)
    allowed = case in ("winrate", "damage", "stale orange")
    result = eb._click_winrate_and_start(1, use_damage=case == "damage", click_winrate=case != "press only",
                                         press_start=False)
    assert result == allowed
    assert actions == [(340, 110)] + ([(1862, 1170 if case == "damage" else 1090)] if allowed else [])
    if allowed:
        monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *_: False)
        assert not eb._manual_chain_ready(1)
        assert eb._submission_state(board, 1, verify_only=True) == "pending"
        assert not eb._click_winrate_and_start(1, click_winrate=False)


def test_record_pending_assignment_has_only_attempt_metadata(monkeypatch, tracked_extreme):
    import numpy as np

    eb = tracked_extreme.eb
    records = []
    advisor = SimpleNamespace(record_stage=lambda stage, meta, screenshot: records.append(
        (stage, meta, screenshot.getpixel((0, 0)))))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: pytest.fail("unexpected extra capture"))
    before = np.full((48, 64, 3), [5, 19, 35], dtype=np.uint8)
    after = before.copy()
    after[0, 0] = (13, 14, 15)
    row = dict(turn=3, wave="1/1", game_turn="2", ego_equipped=[882.0])
    eb._record_pending_assignment(advisor, 12, row, before, after)
    assert [r[0] for r in records] == ["battle_assigned_f12", "battle_pending_f12"]
    assert [r[2] for r in records] == [(35, 19, 5), (15, 14, 13)]
    assert all(r[1] == dict(selection=3, wave="1/1", game_turn="2", ego_slots=[882.0]) for r in records)
    assert not tracked_extreme.actions


@pytest.mark.parametrize("case", ["ok", "stale", "missing", "moved", "modal", "unconfirmed"])
def test_false_lowered_retry_requires_two_fresh_boards_after_confirm(monkeypatch, tracked_extreme, case):
    import numpy as np

    from tasks.base import back_init_menu as menu

    eb = tracked_extreme.eb
    frame = np.zeros((48, 64, 3), np.uint8)
    monkeypatch.setattr(eb, "_scale", lambda: 1.)
    parked = []
    monkeypatch.setattr(eb.auto.input_handler, "mouse_to_blank", parked.append, raising=False)
    clicks = []
    controls = ((1300, 666), (1300, 1050))
    probes = iter([controls, controls, None if case == "unconfirmed" else controls])
    phases = ["defeat", "defeat", "select"]
    if case in ("ok", "modal"):
        phases.append("select" if case == "ok" else "trial_status")
    steps = iter(phases + ["victory"])
    boards = iter([case != "missing", case != "moved"])
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(steps))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame if case == "stale" else frame.copy())
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *a: (1860, 1230))
    monkeypatch.setattr(eb, "_lowered_controls", lambda *a: True)
    monkeypatch.setattr(eb, "_unlit_retry_board", lambda *a: next(boards))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/3", "1"))
    monkeypatch.setattr(menu, "defeat_retry_controls", lambda _: next(probes))
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *p: clicks.append(p), raising=False)
    budget = cycle.BattleTimeBudget(tracked_extreme.clock.time())
    budget.observe("3/3", "17", budget.started)
    eb.run_extreme_battle(12, turn_budget=budget)
    assert parked == ([] if case == "unconfirmed" else [(340, 110)])
    assert clicks == list(controls[:1] if case == "unconfirmed" else controls)
    assert tracked_extreme.actions == (["p", "submit"] if case == "ok" else [])
    assert budget.restarts == 0 and budget.last_marker == (3, 3, 17)


def test_first_turn_preserves_verified_target_and_consumes_the_resume_marker(monkeypatch, tracked_extreme):
    record = tracked_extreme
    eb = record.eb
    phases = iter(["select", "victory"])
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_lowered_controls", lambda *a: False)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/3", "14"))
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda f: 5)
    advisor = record.mirror.expert_advisor
    advisor.resume_assigned_turn = ("1/3", "14")
    outcome = eb.run_extreme_battle(15, advisor=advisor)
    assert outcome.outcome == "victory" and advisor.resume_assigned_turn is None
    assert record.actions == ["return"]


@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_assignment_uses_real_controls_over_shifted_orange_centroid(monkeypatch, scale):
    import numpy as np

    import module.expert.extreme_battle as eb
    from module.expert import screen_state as ss

    # F13 TURN 21 had its orange centroid at 1203, but the gear template at 1096.
    actions = []
    frame = np.zeros((round(1440 * scale), round(2560 * scale), 3), dtype=np.uint8)
    points = {"gear_right": (1828, 1096)}

    def xy(x, y):
        return round(x * scale), round(y * scale)

    def match(frame, name, **kw):
        pt = points.get(Path(name).stem)
        return (True, 0.95, xy(*pt)) if pt else (False, 0.5, None)

    monkeypatch.setattr(ss, "_match_template_presence", match)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_: xy(1883, 1203))
    monkeypatch.setattr(eb, "auto", SimpleNamespace(mouse_click=lambda *args: actions.append(args)))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    for damage, expected in [(False, (2048, 1085)), (True, (2040, 1170))]:
        assert eb._click_winrate_and_start(scale, use_damage=damage, press_start=False)
        assert actions[-1] == xy(*expected)
    points["win_rate_card"] = (1954, 1128)
    assert eb._click_winrate_and_start(scale, use_damage=True, press_start=False)
    assert actions[-1] == xy(2004, 1170)
    points.clear()
    labels = ["胜率", "伤害"]
    centers = [xy(164, 342), xy(110, 400)]
    monkeypatch.setattr(ss, "_safe_ocr", lambda *_: (labels, centers))
    for damage, expected in [(False, (2064, 1342)), (True, (2010, 1400))]:
        assert eb._click_winrate_and_start(scale, use_damage=damage, press_start=False)
        assert actions[-1] == xy(*expected)
    labels.append("胜率")
    centers.append(xy(114, 92))
    actions.clear()
    assert not eb._click_winrate_and_start(scale)
    assert actions == [xy(340, 110)]
    monkeypatch.setattr(ss, "guided_winrate_target", lambda _: xy(2064, 1342))
    assert not eb._click_winrate_and_start(scale, use_damage=True)
    assert actions == [xy(340, 110)] * 2


@pytest.mark.parametrize(("second", "expected"), [
    ("WAVE 2/4 TURN 21", ("2/4", "21")),
    ("WAVE 2/4 TURN 22", ("", "21")),
    ("WAVE 2/4", ("", "21")),
])
def test_padded_turn_read_requires_agreement(second, expected):
    import numpy as np

    import module.expert.extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    labels = {(180, 220): "h2 WAVE TURN 21", (190, 235): second}
    assert eb._read_wave_turn(frame, ocr_fn=lambda crop: labels[crop.shape[:2]]) == expected


@pytest.mark.parametrize(("darkest", "expected"), [
    ("1/4 WAVE TURN 4 建", "4"),
    ("1/4 WAVE TURN 5 建", ""),
    ("2/4 WAVE TURN 4 建", ""),
    ("1/4 WAVE TURN 建 4", ""),
    ("1/4 WAVE TURN 4 TURN 4", ""),
    ("1/4 WAVE TURN 0", ""),
    ("1/4 WAVE TURN 4000", ""),
    ("TURN 4", ""),
])
def test_glare_requires_matching_wave_and_turn_on_both_dimmed_crops(darkest, expected):
    import numpy as np

    import module.expert.extreme_battle as eb

    frame = np.full((720, 1280, 3), 200, dtype=np.uint8)
    labels = {200: "巢 1/4 WAVE TURN 建", 100: "巢 1/4 WAVE TURN 4 建", 52: darkest}
    assert eb._read_wave_turn(frame, scale=0.5, ocr_fn=lambda crop: labels[crop[0, 0, 0]]) == ("1/4", expected)
    assert frame.min() == 200


@pytest.mark.parametrize(("first", "dark", "brighter", "expected"), [
    ("WAVE 1/1 TURN 4", "WAVE 1/1 TURN", "1/1 WAVE TURN 4", "4"),
    ("1/1 WAVE TURN 14", "1/1 WAVE TURN", "WAVE 1/1 TURN 14", "14"),
    ("WAVE 1/1 TURN 4", "WAVE 1/1 TURN", "WAVE 1/1 TURN 5", ""),
    ("WAVE 1/1 TURN 4", "WAVE 1/1 TURN", "WAVE 1/2 TURN 4", ""),
    ("WAVE 1/1 TURN 4", "WAVE 1/1 TURN", "ENEMY 1/1 TURN 4", ""),
    ("WAVE 1/1 TURN 4", "WAVE 1/1 TURN", "WAVE 1/1 TURN 4 5", ""),
    ("WAVE 1/1 TURN 4", "WAVE 1/1 TURN 5", None, ""),
    ("WAVE 1/1 TURN 4", "WAVE 1/1 TURN 0", None, ""),
    ("WAVE 1/1 TURN 4", "WAVE 1/2 TURN", None, ""),
    ("WAVE 1/1 TURN 4", "WAVE 1/1 TURN TURN", None, ""),
    ("WAVE 1/1 TURN 4 5", "WAVE 1/1 TURN", None, ""),
    ("WAVE 1/1 TURN 4", "WAVE 1/1 TURN 4", None, "4"),
])
def test_grayscale_turn_recovers_only_a_missing_digit_with_two_matching_reads(first, dark, brighter, expected):
    import numpy as np

    import module.expert.extreme_battle as eb

    frame = np.full((206, 247), 200, dtype=np.uint8)
    labels = {200: "WAVE 1/1 TURN", 100: first, 52: dark}
    if brighter is not None:
        labels[130] = brighter
    reads = []

    def read(crop):
        reads.append(int(crop[0, 0]))
        return labels[reads[-1]]

    assert eb._read_wave_turn(frame, ocr_fn=read) == ("1/1", expected)
    assert reads == [200, 200, 100, 52] + ([130] if brighter is not None else [])
    assert frame.min() == 200


@pytest.mark.parametrize("case", ["ok", "other", "uncertain", "noise", "conflict", "other_wave", "enemy"])
def test_color_turn_confirms_a_faint_number_without_scanning_full_hud_again(monkeypatch, case):
    import numpy as np

    from module.expert import extreme_battle as eb

    bare = "1/1 WAVE TURN"
    dark = {"conflict": bare + " 5", "other_wave": "1/2 WAVE TURN", "enemy": "1/1 ENEMY TURN"}.get(case, bare)
    reads = iter([bare + " ?" if case == "noise" else bare, bare, bare + " 4", dark])
    calls = []

    def digit(crop):
        calls.append(crop.shape)
        return {"other": "5", "uncertain": ""}.get(case, "4")

    monkeypatch.setattr(eb, "_read_turn_digits", digit)
    frame = np.zeros((206, 247, 3), np.uint8)
    assert eb._read_wave_turn(frame, ocr_fn=lambda _: next(reads)) == ("1/1", "4" if case == "ok" else "")
    assert calls == ([(180, 220, 3)] if case in ("ok", "other", "uncertain") else [])


@pytest.mark.parametrize(("second", "score", "expected"), [
    ("9", .99, "9"), ("9", .97, ""), ("8", .99, ""), ("99", .99, ""),
    ("9", float("nan"), ""), ("9", 1.1, ""), ("9?", .99, ""),
])
def test_turn_digit_needs_two_confident_upright_reads(monkeypatch, second, score, expected):
    import numpy as np

    import module.expert.extreme_battle as eb

    calls = []

    class Engine:
        use_det = use_cls = True

        def __call__(self, pixels, *, use_det, use_cls):
            self.use_det, self.use_cls = use_det, use_cls
            calls.append((pixels.shape, use_det, use_cls))
            return SimpleNamespace(txts=("9" if len(calls) == 1 else second,), scores=(score,))

    monkeypatch.setattr(eb, "ocr", SimpleNamespace(engine=Engine()))
    frame = np.zeros((206, 247), np.uint8)
    frame[128:163, 135:150] = 200
    frame[134:146, 140:145] = 0
    labels = iter(["WAVE 1/1 TURN", "1/1 WAVE TURN", "WAVE 1/1 TURN"])
    wave, turn = eb._read_wave_turn(frame, ocr_fn=lambda _: next(labels))
    assert (wave, turn) == ("1/1", expected)
    assert eb.ocr.engine.use_det and eb.ocr.engine.use_cls
    assert all(not det and not cls for _, det, cls in calls)
    if expected:
        assert [shape for shape, *_ in calls] == [(43, 25, 3), (55, 35, 3)]
    budget = cycle.BattleTimeBudget(0)
    for n in ("2", "7", turn, "11"):
        budget.observe(wave, n, 100)
    assert budget.advances == (2 if expected else 0)


@pytest.mark.parametrize("bad", ["WAVE 1/1 TURN ?", "WAVE 1/1 TURN 0", "WAVE 1/2 TURN", "ENEMY 1/1 TURN"])
def test_turn_digit_never_overrides_an_ambiguous_marker(monkeypatch, bad):
    import numpy as np

    import module.expert.extreme_battle as eb

    monkeypatch.setattr(eb, "_read_turn_digits", lambda _: pytest.fail("unexpected digit read"))
    labels = iter(["WAVE 1/1 TURN", "1/1 WAVE TURN", bad])
    assert eb._read_wave_turn(np.zeros((206, 247), np.uint8), ocr_fn=lambda _: next(labels)) == ("1/1", "")


def test_turn_digits_reject_clipped_noise_and_missing_leading_one(monkeypatch):
    import numpy as np

    import module.expert.extreme_battle as eb

    crop = np.zeros((180, 220, 3), np.uint8)
    crop[113:148, 112:121] = 210
    crop[113:148, 127:141] = 210
    crop[119:133, 131:137] = 0
    reader = SimpleNamespace(txts=("12",), scores=(.999,))
    monkeypatch.setattr(eb, "ocr", SimpleNamespace(engine=lambda *_a, **_kw: reader))
    assert eb._read_turn_digits(crop) == "12"
    for wrong in ("2", "02", "22", "11", "1/2"):
        reader.txts = (wrong,)
        assert eb._read_turn_digits(crop) == ""
    reader.txts = ("12",)
    assert eb._read_turn_digits(np.roll(crop, 8, axis=1)) == ""
    crop[125, 95] = 255
    assert eb._read_turn_digits(crop) == ""


@pytest.mark.parametrize(("labels", "expected"), [
    (["1/4 WAVE TURN 4"], ("1/4", "4")),
    (["1/4 WAVE TURN", "1/4 WAVE TURN 4"], ("1/4", "4")),
    (["1/4 WAVE TURN", "2/4 WAVE TURN"], ("1/4", "")),
    (["1/4 WAVE", "1/4 WAVE TURN"], ("1/4", "")),
    (["5/4 WAVE TURN"], ("", "")),
    (["ENEMY 7/10 TURN 5"], ("", "5")),
    (["ENEMY 1/2 TURN 5"], ("", "5")),
    (["0/10 TURN 2"], ("", "2")),
    (["AWENE 17/24 TURN 11"], ("", "11")),
    (["AWENE 3/10 TURN 3"], ("", "3")),
    (["AWENE 1/1 WAVE TURN 3"], ("", "3")),
    (["1/1 TURN 3", "AWENE 1/1 WAVE TURN 3"], ("", "3")),
    (["13/24 TURN 9"], ("", "9")),
    (["7/10 TURN 5", "ENEMY 7/10 TURN 5"], ("", "5")),
    (["7/10 TURN 5", "7/10 TURN 5"], ("", "5")),
    (["1/1 TURN 10", "WAVE 1/1 TURN 10"], ("1/1", "10")),
    (["1/1 TURN 10", "WAVE 1/2 TURN 10"], ("", "10")),
    (["1/1 TURN 10", "WAVE 1/1 TURN 11"], ("", "10")),
    (["1/1 WAVE TURN", "ENEMY 1/1 TURN 11"], ("", "")),
    (["ENEMY 7/10 WAVE 1/1 TURN 8"], ("", "8")),
])
def test_no_extra_glare_reads_for_complete_or_ambiguous_labels(labels, expected):
    import numpy as np

    import module.expert.extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    reads = iter(labels)
    assert eb._read_wave_turn(frame, ocr_fn=lambda _: next(reads)) == expected


@pytest.mark.parametrize("text,expected", [
    ("TURN 9", "9"), ("TURN9", "9"), ("TURN 0", ""), ("TURN 9 10", ""), ("ENEMY 9", ""),
])
def test_enemy_counter_only_recovers_an_unambiguous_turn_row(text, expected):
    import numpy as np

    import module.expert.extreme_battle as eb

    frame = np.zeros((1440, 2560), dtype=np.uint8)
    labels = {(180, 220): "AWENE 13/24 TURN", (77, 191): text}
    wave, turn = eb._read_wave_turn(frame, ocr_fn=lambda crop: labels[crop.shape[:2]])
    assert (wave, turn) == ("", expected)
    budget = cycle.BattleTimeBudget(0)
    budget.observe("1/1", "4", 12)
    budget.observe(wave, turn, 30)
    assert budget.last_marker == (1, 1, 4) and budget.advances == 0


@pytest.mark.parametrize("value", [
    "0/10 game_turn=1", "13/24 game_turn=9", "5/4 game_turn=8", "1/1 game_turn=0",
    "1/1 game_turn=1000", "1//3 game_turn=2", "1/2/3 game_turn=2", "? game_turn=9",
])
def test_historical_invalid_turns_are_neither_readable_nor_repeat_submissions(tmp_path, value):
    from scripts.ops.mirror_report import turn_evidence

    path = tmp_path / "battle.log"
    path.write_text(f"[ExtremeBattle F5 T1] cols=6 ego=1 (wave={value})\n"
                    f"[ExtremeBattle F5 T2] cols=6 retry=1 (wave={value})\n"
                    "[ExtremeBattle F5 T3] cols=6 (wave=1/1 game_turn=10)\n")
    assert turn_evidence(path)[5] == dict(samples=3, readable=1, reassignments=0, after_ego=0)


def test_missing_wave_keeps_explicit_rejections_separate_from_reassignments(tmp_path):
    select = "[ExtremeBattle F11 T1] cols=7 ego=1 def=0 (wave=? game_turn=1)\n"
    failure = "[ExtremeBattle F11 T1] 回合提交未离开选牌界面 (submit_failed_streak=1, game_turn=1)\n"
    path = tmp_path / "run.log"
    path.write_text(select + failure + failure
                    + select.replace("T1", "T2").replace("ego=1", "ego=0").replace("turn=1", "turn=?")
                    + failure + failure.replace("T1", "T2").replace("F11", "F12")
                    + failure.replace("T1", "T2").replace("turn=1", "turn=?"))
    assert report.turn_evidence(path) == {11: dict(
        samples=2, readable=0, reassignments=0, after_ego=0, unconfirmed_submissions=2, unconfirmed_after_ego=1,
    )}


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.0])
@pytest.mark.parametrize("width,x", [(3, 1534), (4, 1610), (5, 1686)])
def test_short_action_bar_tracks_gear_and_both_buttons(monkeypatch, scale, width, x):
    import cv2
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    # The bar width includes bonus actions, independent of the survivor count.
    monkeypatch.setattr(eb, "_fielded_bar", lambda _: (2 if width == 3 else 1, width))
    board = np.zeros((1440, 2560, 3), np.uint8)
    gold = (106, 198, 251)
    board[1035:1105, x-86:x+94] = (23, 110, 248)
    board[1105:1145, x-31:x+31] = gold
    for y in (1090, 1170):
        board[y-5:y+5, x+127:x+225] = gold
    frame = cv2.resize(board, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gear = (round(x * scale), round(1121 * scale))
    assert eb._detect_orange_gear_center(frame, scale) == gear
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *_: False)
    monkeypatch.setattr(eb, "_default_ocr_text", lambda _: "胜率 伤害")
    monkeypatch.setattr(eb.time, "sleep", lambda *_: None)
    assert eb._submission_state(frame, scale) == "select"
    assert eb._submission_state(frame, scale, verify_only=True) == "pending"
    points = [(round(96*scale), round(y*scale)) for y in (90, 170)]
    clicks = []
    monkeypatch.setattr(eb, "auto", SimpleNamespace(mouse_click=lambda *xy: clicks.append(xy)))
    monkeypatch.setattr(ss, "_safe_ocr", lambda _: (["胜率", "伤害"], points))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    for damage, y in [(False, 1090), (True, 1170)]:
        assert eb._click_winrate_and_start(scale, use_damage=damage, press_start=False)
        assert abs(clicks[-1][0]/scale - (x+176)) < 3 and abs(clicks[-1][1]/scale - y) < 3
    clicks.clear()
    sequence = iter([frame, np.zeros_like(frame)])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(sequence))
    assert eb._click_winrate_and_start(scale, click_winrate=False)
    assert clicks == [(round(340*scale), round(110*scale)), gear]

    for x1, y1, x2, y2 in [(x-33, 1090, x+33, 1152), (x-90, 1030, x+97, 1090),
                           (x+125, 1060, x+227, 1118), (x+125, 1142, x+227, 1198)]:
        hidden = frame.copy()
        hidden[round(y1*scale):round(y2*scale), round(x1*scale):round(x2*scale)] = 0
        assert eb._compact_lit_gear(hidden, scale) is None
    monkeypatch.setattr(eb, "_fielded_bar", lambda _: (1, width+1))
    assert eb._compact_lit_gear(frame, scale) is None


@pytest.mark.parametrize("case", ["missing", "reversed", "shifted", "extra", "changed", "after start", "guide"])
def test_compact_reassignment_never_uses_unverified_controls(monkeypatch, case):
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    frame = np.zeros((1440, 2560, 3), np.uint8)
    gear = (1610, 1121)
    sequence = iter([gear, (1686, 1121) if case == "changed" else gear, (1830, 1100)])
    tokens, points = ["胜率", "伤害"], [(96, 90), (96, 170)]
    if case == "missing":
        tokens.pop()
    if case == "reversed":
        tokens.reverse()
    if case == "shifted":
        points[1] = (42, 170)
    if case == "extra":
        tokens.append("胜率")
    actions = []
    monkeypatch.setattr(eb, "auto", SimpleNamespace(mouse_click=lambda *xy: actions.append(xy),
                                                   input_handler=SimpleNamespace(key_press=actions.append)))
    monkeypatch.setattr(eb.time, "sleep", lambda *_: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_: next(sequence))
    monkeypatch.setattr(ss, "guided_winrate_target", lambda _: (1, 1) if case == "guide" else None)
    monkeypatch.setattr(ss, "_safe_ocr", lambda _: (tokens, points))
    assert not eb._click_winrate_and_start(1)
    expected = [(340, 110)]
    if case in ("changed", "after start"):
        expected.append((1786, 1090))
    if case == "after start":
        expected.append(gear)
    assert actions == expected


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.0])
@pytest.mark.parametrize("gear_x", [1754, 1982])
def test_shifted_board_requires_both_labels_when_orange_is_missing(monkeypatch, scale, gear_x):
    import cv2
    import numpy as np

    import module.expert.extreme_battle as eb
    from module.expert import screen_state as ss

    # The six- and nine-action boards move the entire stack left and right.
    # Both can show the gear before it turns orange.
    template = ss._get_template("assets/images/default/share/battle/gear_right.png")
    h, w = template.shape[:2]
    base = np.zeros((1440, 2560, 3), dtype=np.uint8)
    base[1096-h//2:1096-h//2+h, gear_x-w//2:gear_x-w//2+w] = template

    def resized():
        return cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *_: False)
    monkeypatch.setattr(eb.time, "sleep", lambda *_: None)
    monkeypatch.setattr(eb, "_default_ocr_text", lambda _: "胜率 伤害")
    clicks = []
    monkeypatch.setattr(eb, "auto", SimpleNamespace(mouse_click=lambda *xy: clicks.append(xy)))
    assert eb._detect_orange_gear_center(resized(), scale) is None
    base[1081:1101, gear_x+146:gear_x+222] = (100, 193, 254)
    assert eb._detect_orange_gear_center(resized(), scale) is None
    base[1160:1180, gear_x+146:gear_x+222] = (100, 193, 254)
    board = resized()
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: board)
    assert eb._manual_chain_ready(scale)
    assert eb._submission_state(board, scale) == "select"
    assert eb._submission_state(board, scale, verify_only=True) == "pending"
    for damage, y in [(False, 1091), (True, 1170)]:
        assert eb._click_winrate_and_start(scale, use_damage=damage, press_start=False)
        x_hit, y_hit = clicks[-1]
        assert 136 < x_hit / scale - gear_x < 236 and abs(y_hit / scale - y) < 13

    # Labels alone never authorize the fallback, nor does an old gear after playback.
    base[:, :gear_x+126] = 0
    assert eb._detect_orange_gear_center(resized(), scale) is None
    frames = iter([board, board, np.zeros_like(board)])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    assert eb._click_winrate_and_start(scale)
    assert abs(clicks[-1][0] / scale - gear_x) <= 2


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.0])
@pytest.mark.parametrize("case", ["ok", "single", "extra", "reversed", "shift", "low"])
def test_wide_lit_board_requires_both_labels_at_the_same_column(monkeypatch, scale, case):
    import numpy as np

    import module.expert.extreme_battle as eb
    from module.expert import screen_state as ss

    tokens = ["胜率", "伤害"]
    positions = [(265, 91), (268, 169)]
    if case == "single":
        tokens.pop()
        positions.pop()
    if case == "extra":
        tokens.append("胜率")
        positions.append((267, 93))
    if case == "reversed":
        tokens.reverse()
    if case == "shift":
        positions[1] = (292, 169)
    if case == "low":
        positions[1] = (265, 212)
    coords = [(round(x * scale), round(y * scale)) for x, y in positions]
    monkeypatch.setattr(ss, "_safe_ocr", lambda _: (tokens, coords))
    frame = np.zeros((round(1440 * scale), round(2560 * scale), 3), dtype=np.uint8)
    for damage in (False, True):
        result = eb._assignment_target(frame, scale, use_damage=damage, card=None, gear=None)
        if case == "ok":
            assert result == (round(1900 * scale) + coords[damage][0], round(1000 * scale) + coords[damage][1])
        else:
            assert result is None


@pytest.mark.parametrize("case", [
    "ok", "wrong wave", "wrong turn", "no gear", "no bar", "extra action", "stale",
    "other slot", "paired only", "unreadable", "different hp", "very low",
])
def test_verify_critical_drop_on_another_selection_frame(tracked_extreme, monkeypatch, case):
    import numpy as np

    eb = tracked_extreme.eb
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    fresh = frame if case == "stale" else frame.copy()
    col = dict(is_portrait=True, col_idx=3 if case == "other slot" else 4, cx=1368.6,
               paired_hp_only=case == "paired only")
    marker = ("1/1", "5")
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: fresh)
    monkeypatch.setattr(eb, "_fielded_bar", lambda f: None if case == "no bar" and f is frame else
                        (7, 8) if case == "extra action" and f is fresh else (7, 7))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, _: None if case == "no gear" else (1858, 1130))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: {"wrong turn": ("1/1", "6"), "wrong wave": ("", "5")}.get(case, marker))
    monkeypatch.setattr(eb, "_read_paired_vitals", lambda *_: {"unreadable": None, "different hp": (19, 45)}.get(case, (16, 45)))
    assert eb._confirm_hp_drop(frame, col, 6 if case == "very low" else 16, 1, marker) == (case == "ok")


@pytest.mark.parametrize("case", [
    "ok", "stripe", "digit beside", "wrong center", "ambiguous", "weak", "letter", "other number", "no text",
])
def test_one_hp_requires_a_single_hooked_digit_and_confident_numeric_read(monkeypatch, case):
    import numpy as np

    from module.expert import extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), np.uint8)
    x = 1350 if case == "wrong center" else 1334
    ink = (25, 85, 221)
    frame[1371:1397, x+3:x+6] = ink
    if case != "stripe":
        frame[1372:1376, x:x+3] = ink
    if case == "digit beside":
        frame[1371:1397, 1314:1320] = ink

    def read(view, *, use_det, use_cls):
        assert not use_det and not use_cls
        texts = {"letter": ("I",), "other number": ("7",), "no text": None, "ambiguous": ("1", "1")}
        return SimpleNamespace(txts=texts.get(case, ("1",)), scores=(.98 if case == "weak" else .999,))

    monkeypatch.setattr(eb, "ocr", SimpleNamespace(engine=read))
    assert eb._one_hp_glyph(frame, 1368.6, 1) == (case == "ok")


@pytest.mark.parametrize("case", [
    "ok", "no gear", "other turn", "wrong index", "stale", "no marker", "missing", "repeat", "layout", "healed",
])
def test_one_hp_recheck_needs_the_same_actor_and_board(tracked_extreme, monkeypatch, case):
    import numpy as np

    eb = tracked_extreme.eb
    frame = np.zeros((14, 25, 3), np.uint8)
    fresh = frame if case == "stale" else frame.copy()
    layout = [True, False, True, False, True, False, False]
    col = dict(is_portrait=case != "repeat", col_idx=2 if case == "wrong index" else 4, cx=1368.6)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: None if case == "missing" else fresh)
    monkeypatch.setattr(eb, "_one_hp_glyph", lambda f, *_: f is frame or case != "healed")
    monkeypatch.setattr(eb, "_fielded_layout", lambda f: layout[::-1] if f is fresh and case == "layout" else layout)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, _: None if case == "no gear" else (1858, 1130))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: ("1/1", "6" if case == "other turn" else "5"))
    marker = ("1/1", "" if case == "no marker" else "5")
    assert eb._confirm_one_hp(frame, col, 1, marker) == (case == "ok")


@pytest.mark.parametrize("case", ["ok", "uncertain", "known", "rejected"])
def test_confirmed_one_hp_is_protected_once_without_clicking_extra_actions(tracked_extreme, monkeypatch, case):
    eb = tracked_extreme.eb
    phases = iter(["select", "select", "victory"] if case == "rejected" else ["select", "victory"])
    clicks = []
    slots = [dict(col_idx=i, cx=x, is_portrait=i == 0, owner_portrait_cx=1368.6, ribbon_x=x + 48)
             for i, x in enumerate((1368.6, 1530.8, 1692.9))]
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: ("1/1", "5"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: slots)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *a: (350 if case == "known" else None, 45))
    monkeypatch.setattr(eb, "_confirm_one_hp", lambda f, c, *_: c["is_portrait"] and case != "uncertain")
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *p: clicks.append(p), raising=False)
    if case == "rejected":
        monkeypatch.setattr(eb, "_submit_battle_turn", lambda *a, **kw: False)
    result = eb.run_extreme_battle(13, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False))
    assert result.min_hp_seen == {"known": 350, "uncertain": None}.get(case, 1)
    assert [x for r in result.turn_logs for x in r["defense_fallbacks"]] == (
        [1368.6] if case in ("ok", "rejected") else [])
    assert len(clicks) == int(case in ("ok", "rejected"))


@pytest.mark.parametrize("verified", [True, False])
def test_f11_protects_confirmed_drop_in_same_turn(tracked_extreme, monkeypatch, verified):
    eb = tracked_extreme.eb
    phases = iter(["select", "select", "victory"])
    turns = iter(["4", "5"])
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x + 40)
             for i, x in enumerate([720, 882, 1044, 1206, 1368.6, 1531, 1693])]
    readings = iter([100, 16])
    checks, clicks = [], []
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: ("1/1", next(turns)))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: slots)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda f, c, s: (next(readings) if c["col_idx"] == 4 else 200, 45))
    monkeypatch.setattr(eb, "_confirm_hp_drop", lambda f, c, hp, s, t: checks.append((c["col_idx"], hp, t)) or verified)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *p: clicks.append(p), raising=False)
    result = eb.run_extreme_battle(11, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False, proactive_heal_hp=70))
    assert checks == [(4, 16, ("1/1", "5"))]
    assert result.turn_logs[1]["defense_fallbacks"] == ([1368.6] if verified else [])
    assert len(clicks) == int(verified)


@pytest.mark.parametrize("case", ["ok", "missing", "wrong wave", "wrong turn", "new turn", "changed bar", "no gear"])
def test_masked_retry_requires_full_current_selection_without_claiming_progress(tracked_extreme, monkeypatch, case):
    eb = tracked_extreme.eb
    before, after = object(), object()
    prior = dict(wave="1/1", game_turn="5")
    monkeypatch.setattr(eb, "_fielded_bar", lambda f: (6, 7) if f is after and case == "changed bar" else (7, 7))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, _: None if case == "no gear" else (1858, 1130))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: {
        "missing": ("", "5"), "wrong wave": ("2/2", "5"), "wrong turn": ("1/1", "6")
    }.get(case, ("1/1", "5")))
    assert eb._same_rejected_selection(prior, before, after, 1, "", "6" if case == "new turn" else "5") == (case == "ok")


@pytest.mark.parametrize("hud,row,expected", [
    ("6/12 NEM TURN", "TURN", "4"), ("6/12 TURN", "TURN", "4"), ("NEM 7/10 TURN", "TURN", "4"),
    ("6/12 NEM TURN", "TURN 3 4", ""), ("6/12 TURN", "", ""), ("6/12 TURN", "TURN 0", ""),
    ("6/12 NEM TURN B", "TURN", ""), ("6/12 3 TURN", "TURN", ""),
])
def test_masked_crab_counter_can_recover_only_a_turn(tracked_extreme, monkeypatch, hud, row, expected):
    import numpy as np

    eb = tracked_extreme.eb
    monkeypatch.setattr(eb, "_read_turn_digits", lambda _: "4")
    monkeypatch.setattr(eb, "_default_ocr_text", lambda f, **kw: row if f.shape[0] == 77 else hud)
    assert eb._read_wave_turn(np.zeros((200, 250, 3), np.uint8)) == ("", expected)


@pytest.mark.parametrize("scale", [.5, .75, 1.])
@pytest.mark.parametrize("x", [0, 720.1, 1206.5, 1692.9, 2553])
def test_tactical_color_scan_passes_only_the_original_pixels_in_row_order(scale, x):
    import numpy as np

    from module.expert import extreme_battle as eb

    h, w = round(1440 * scale), round(2560 * scale)
    frame = np.zeros((h, w, 3), np.uint8)
    half = round(25 * scale)
    left = max(0, round(x * scale) - half)
    width = min(w - left, half * 2)
    sources = []
    for y, base in ((1120, 30), (1005, 130)):
        top = round(y * scale)
        view = frame[top:top+2*half, left:left+width]
        view[..., 0] = base
        view[..., 1] = np.arange(width)
        view[..., 2] = np.arange(len(view))[:, None]
        sources.append(view[:, :, ::-1].copy())
    calls = []

    def measure(raw, width, height, rois):
        rgb = np.frombuffer(raw, np.uint8).reshape((height, width, 3))
        calls.append((len(raw), [rgb[r["y"]:r["y"]+r["h"], r["x"]:r["x"]+r["w"]] for r in rois]))
        return [dict(sin="pride"), dict(sin="envy")]

    bot, top, active = eb.classify_column_sins_bgr(frame, x, scale, engine=SimpleNamespace(classify_sin_rois=measure))
    assert (bot, top) == ("pride", "envy")
    assert active == eb.classify_column_sins_bgr(frame, x, scale)[-1]
    assert len(calls) == 1 and len(calls[0][1]) == 2
    assert all(np.array_equal(a, b) for a, b in zip(sources, calls[0][1]))
    assert calls[0][0] <= 50 * 166 * 3


@pytest.mark.parametrize("answer", [None, [{}], [dict(sin="invalid"), dict(sin="pride")], "error"])
def test_color_crop_falls_back_to_the_original_slot_on_failed_rust_read(answer):
    import numpy as np

    from module.expert import extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), np.uint8)
    frame[1005:1055, 700:750] = (10, 20, 222)
    frame[1120:1170, 700:750] = (220, 150, 12)

    def fail(*_):
        if answer == "error":
            raise ValueError
        return answer

    direct = eb.classify_column_sins_bgr(frame, 725, 1.)
    assert eb.classify_column_sins_bgr(frame, 725, 1., engine=SimpleNamespace(classify_sin_rois=fail)) == direct


@pytest.mark.parametrize(("assigned", "ready"), [(True, True), (False, True), (True, False)])
def test_same_rejected_turn_never_repeats_low_hp_toggle(tracked_extreme, monkeypatch, assigned, ready):
    eb = tracked_extreme.eb
    phases = iter(["select"] * 4 + ["victory"])
    turns = iter([("2/4", "21"), ("2/4", "21"), ("2/4", "21"), ("2/4", "22")])
    slots = [dict(col_idx=0, cx=1368.6, owner_portrait_cx=1368.6, is_portrait=True, ribbon_x=1424.6)]
    toggles, submissions = [], []
    scans, vitals = [], []
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *a, **kw: scans.append("colors") or ("pride", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *a, **kw: scans.append("glow") or False)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: next(turns))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: slots)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: vitals.append("read") or (64, 30))
    monkeypatch.setattr(eb, "_equip_ego_on_slot", lambda *a, **kw: False)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *p: toggles.append(p), raising=False)
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: assigned)
    monkeypatch.setattr(eb, "_manual_chain_ready", lambda *_: ready)
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda *a, **kw: submissions.append(kw["same_turn_streak"]) or False)
    result = eb.run_extreme_battle(13, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False))
    assert len(toggles) == 2
    assert [entry["defense_fallbacks"] for entry in result.turn_logs] == [[1368.6], [], [], [1368.6]]
    assert submissions == ([0, 1, 2, 0] if assigned and ready else [0, 0])
    assert scans == ["colors", "glow"] * 2
    assert len(vitals) == 4
    assert result.outcome == "victory"


@pytest.mark.parametrize("case", [
    "matched", "both masked", "prior unknown", "wrong wave", "wrong turn", "no gear", "different bar", "next turn",
])
def test_first_rejected_assignment_can_use_its_own_pre_assignment_wave(tracked_extreme, monkeypatch, case):
    import numpy as np

    eb = tracked_extreme.eb
    phases = iter(["select", "select", "victory"])
    first, assigned, second, rebuilt = [np.full((48, 64, 3), i, np.uint8) for i in range(4)]
    raw = iter([first, assigned, second, rebuilt])
    toggled = []
    reads = [("1/1", "5"), ("", "5"), ("1/1", "5"), ("1/1", "5")]
    if case == "both masked":
        reads[3] = ("", "5")
    if case == "prior unknown":
        reads[0] = ("", "5")
    if case == "wrong wave":
        reads[0] = ("1/3", "5")
    if case == "wrong turn":
        reads[0] = ("1/1", "4")
    if case == "next turn":
        reads[3] = ("1/1", "6")
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(raw, rebuilt))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda image, *_: reads[image[0, 0, 0]])
    monkeypatch.setattr(eb, "_fielded_bar", lambda image: (6, 7) if case == "different bar" and image is first else (7, 7))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda image, _: None if case == "no gear" else (1858, 1130))
    slot = dict(col_idx=0, cx=1368.6, owner_portrait_cx=1368.6, is_portrait=True, ribbon_x=1424.6)
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: [slot])
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (64, 30))
    monkeypatch.setattr(eb, "_equip_ego_on_slot", lambda *a, **kw: False)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *p: toggled.append(p), raising=False)
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda *a, **kw: False)
    budget = cycle.BattleTimeBudget(tracked_extreme.clock.time())
    result = eb.run_extreme_battle(11, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False), turn_budget=budget)
    matched = case in ("matched", "both masked")
    assert len(toggled) == (1 if matched else 2)
    assert bool(result.turn_logs[1].get("retry_assignment")) == matched
    assert result.turn_logs[0]["wave"] == "" and budget.advances == 0
    if case == "both masked":
        assert budget.last_marker is None and result.turn_logs[1]["wave"] == ""


@pytest.mark.parametrize("case", [
    "rebuilt", "no_capture", "pending_missing", "same_frame", "different_portrait", "six_portraits",
    "next_turn", "wrong_wave", "invalid_counter", "no_gear", "progress_only", "contradiction",
])
def test_rejected_ego_can_recover_wave_without_advancing_the_watchdog(tracked_extreme, monkeypatch, case):
    import numpy as np

    eb = tracked_extreme.eb
    phases = iter(["select", "select", "victory"])
    start, assigned, switched, changed, pending, select, rebuilt = [
        np.full((48, 64, 3), i, np.uint8) for i in range(7)]
    shots = iter([start, assigned, switched, changed, select, rebuilt, switched, changed])
    reads = [("", "4"), ("", "4"), ("", ""), ("", ""), ("1/1", "4"), ("1/1", "4"), ("1/1", "4")]
    if case == "contradiction":
        reads[0] = ("1/2", "4")
    if case == "invalid_counter":
        reads[4] = ("7/12", "4")
    if case == "wrong_wave":
        reads[4] = ("1/2", "4")
    if case == "no_capture":
        reads[4] = ("1/1", "")
    if case == "next_turn":
        reads[6] = ("1/1", "5")
    if case == "progress_only":
        reads[6] = ("", "4")
        reads[5] = ("", "4")
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x+42)
             for i, x in enumerate((720.1, 882.2, 1044.4, 1206.5, 1368.6, 1530.8, 1692.9))]
    attempts, sent = [], []

    def submit(scale, **kwargs):
        sent.append((kwargs.get("preserve_manual_chain", False), kwargs["same_turn_streak"]))
        if len(sent) == 1:
            if case != "pending_missing":
                kwargs["on_pending"](assigned if case == "same_frame" else pending)
            return False
        return True

    def faces(frame, columns):
        return {c["cx"]: frame for c in columns}

    def moves(before, after):
        assert len(before) == len(after) == 7
        return {x: x if case != "different_portrait" else x + 162 for x in before}

    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(shots, changed))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda frame, *_: reads[frame[0, 0, 0]])
    monkeypatch.setattr(eb, "_fielded_bar", lambda f: (6, 7) if case == "six_portraits" and f is pending else (7, 7))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, _: None if case == "no_gear" and f is pending
                        else (1858, 1130))
    monkeypatch.setattr(eb, "_portrait_samples", faces)
    monkeypatch.setattr(eb, "_portrait_moves", lambda a, b: moves(a, b) if len(a) == 7 else {})
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: slots)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda f, **kw:
                        "绝对劣势" if f is not changed and kw["col_x_1440"] == 882.2 else "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (214, 45))
    monkeypatch.setattr(eb, "_equip_ego_on_slot", lambda *a, **kw: attempts.append(1) or True)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *a: None, raising=False)
    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    budget = cycle.BattleTimeBudget(tracked_extreme.clock.time())
    budget.observe("1/1", "2", tracked_extreme.clock.time(), visible=7)
    result = eb.run_extreme_battle(11, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False), turn_budget=budget)
    matched = case == "rebuilt"
    assert bool(result.turn_logs[1].get("retry_assignment")) == matched
    assert result.turn_logs[0]["wave"] == ""
    assert len(attempts) == (1 if matched else 2)
    assert sent[0] == (True, 0) and sent[1][0] is not matched
    if matched:
        assert sent[1] == (False, 1)
    assert budget.advances == (0 if case == "progress_only" else 1)
    assert budget.last_marker == (1, 1, 2 if case == "progress_only" else int(reads[6][1]))


def test_real_advance_refreshes_heartbeat_once_even_when_next_submit_fails(tracked_extreme, monkeypatch):
    test = tracked_extreme
    monkeypatch.setattr(test.eb, "count_fielded_portraits", lambda _: 5)
    # F13 had two rejected submissions on TURN 7 and another two on TURN 8.
    # Failed inputs alone never imply progress. A confirmed increase does.
    turns = iter(["7", "7", "8", "8", "9"])
    results = iter([False, False, False, False, True])
    phases = iter(["select"] * 5 + ["victory"])
    monkeypatch.setattr(test.eb, "_read_wave_turn", lambda *_: ("1/4", next(turns)))
    monkeypatch.setattr(test.eb, "_submit_battle_turn", lambda *a, **kw: next(results))
    monkeypatch.setattr(test.eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    test.mirror._fight()
    beat = test.mirror.progress_heartbeat
    assert beat.progress_seq == 2
    assert "observed wave=1/4 game_turn=9" in beat.detail
    assert test.events[0]["verified_advances"] == 2
    assert test.events[0]["wave_rosters"] == [
        dict(attempt=1, wave=1, first_turn=7, last_turn=9, first_visible=5, last_visible=5),
    ]


@pytest.mark.parametrize("scene", ["reward_card", None])
def test_extreme_selection_limit_does_not_restart_mid_wave(tracked_extreme, monkeypatch, scene):
    test = tracked_extreme
    seen = []

    def capped(*args, turn_budget, **kwargs):
        turn_budget.observe("1/4", "9", test.clock.time())
        turn_budget.observe("1/4", "10", test.clock.time())
        seen.append(turn_budget)
        return test.eb.ExtremeBattleSummary(floor=13, outcome="max_turns", turns=25)

    def fallback(*, turn_budget, **kw):
        assert seen == [turn_budget] and seen[0] is turn_budget
        turn_budget.exit_scene = scene
        seen.append("finished")

    monkeypatch.setattr(test.eb, "run_extreme_battle", capped)
    test.battle.fight = fallback
    test.mirror._fight()
    assert seen[-1] == "finished" and len(test.events) == 1
    event = test.events[0]
    assert event["verified_advances"] == 1
    assert event["stalled"] is (scene is None)
    assert event["fallback_recovered"] is bool(scene)
    assert not test.mirror._request_forfeit_settle


def test_extreme_and_fallback_share_verified_turns_without_resetting_heartbeat(tracked_extreme, monkeypatch):
    test = tracked_extreme
    turns = iter(["1", "1", "2", "3", "3", "3", "3", "3"])
    monkeypatch.setattr(test.eb, "_read_wave_turn", lambda *_: ("1/4", next(turns)))

    def fallback(*, turn_budget, on_turn_progress, **kw):
        assert turn_budget.last_marker == (1, 4, 3) and turn_budget.advances == 2
        assert turn_budget.last_advance >= turn_budget.started
        before = test.mirror.progress_heartbeat.progress_seq
        assert before >= 2
        on_turn_progress(1, "turn_submit", "")
        assert test.mirror.progress_heartbeat.progress_seq == before + 1
        on_turn_progress(1, "turn_submit", "")
        assert test.mirror.progress_heartbeat.progress_seq == before + 1
        turn_budget.observe("1/4", "3", test.clock.time())
        assert turn_budget.advances == 2
        turn_budget.observe("1/4", "4", test.clock.time())
        turn_budget.exit_scene = "reward_card"

    test.battle.fight = fallback
    test.mirror._fight()
    assert len(test.events) == 1
    event = test.events[0]
    assert event["verified_advances"] == 3 and event["last_wave_turn"] == (1, 4, 4)
    assert event["recent_wave_turns"] == [(1, 4, n) for n in range(1, 5)]
    assert event["fallback_recovered"] and not event["stalled"] and not test.mirror._request_forfeit_settle


@pytest.mark.parametrize("expired_at", ["poll", "selection"])
def test_extreme_budget_expiration_stops_before_input_and_keeps_evidence(tracked_extreme, monkeypatch, expired_at):
    test = tracked_extreme
    elapsed = 1800 if expired_at == "poll" else 1799
    test.clock.time = lambda: test.mirror._battle_budget.started + elapsed

    def expire():
        nonlocal elapsed
        elapsed = 1800
        return "1/4", "7"

    monkeypatch.setattr(test.eb, "_read_wave_turn", lambda *_: expire())
    with pytest.raises(cycle.BattleDeadlineReached):
        test.mirror._fight()
    assert test.actions == ([] if expired_at == "poll" else ["p"])
    assert test.shots == ["saved"] and not test.mirror._request_forfeit_settle
    assert test.mirror._battle_budget is None and len(test.events) == 1
    assert test.events[0]["deadline_reached"] and test.events[0]["stalled"]


def test_stalled_extreme_fallback_preserves_game_and_writes_evidence(tmp_path, monkeypatch):
    import importlib

    import numpy as np

    import module.expert.extreme_battle as eb
    import tasks.mirror.mirror as mir

    battle_mod = importlib.import_module("tasks.battle.battle")
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    mirror = object.__new__(mir.Mirror)
    mirror.hard_mode = mirror.endless_mode = mirror.settle_on_hopeless = True
    mirror.floor = 11
    mirror._request_forfeit_settle = False
    mirror._pre_battle_map_alive = 12
    mirror.battle_total_time = 0.0
    mirror.avoid_skill_3 = mirror.prioritize_skill_3 = mirror.defense_first_round = False
    mirror.defense_for_solo_state = None
    mirror.expert_advisor = SimpleNamespace(is_enabled=True, get_combat_escalation_floor=lambda: 8)
    mirror.progress_heartbeat = cycle.ProgressHeartbeat(tmp_path / "last_progress.json")
    mirror._dismiss_battle_detail_drawer_if_present = lambda: False
    monkeypatch.setattr(eb, "run_extreme_battle", lambda *a, **kw: eb.ExtremeBattleSummary(floor=11, outcome="stalled"))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: None)
    fake_auto = SimpleNamespace(screenshot=frame, take_monitor_screenshot=lambda **kw: frame, get_restore_time=lambda: None)
    monkeypatch.setattr(mir, "auto", fake_auto)
    monkeypatch.setattr(battle_mod, "auto", fake_auto)
    monkeypatch.setattr("tasks.base.retry.check_times", lambda *a, **kw: pytest.fail("unguarded fallback"))
    monkeypatch.setattr("tasks.base.back_init_menu.back_init_menu", lambda: pytest.fail("must not leave the game"))
    monkeypatch.setattr(mir, "battle", battle_mod.Battle(is_tool=True))
    # Force the real fallback deadline path before any UI action.
    self_check = cycle.BattleTimeBudget.check
    monkeypatch.setattr(cycle.BattleTimeBudget, "check", lambda self, *a: self_check(self, 0, 1200, 1201))
    events = []
    cycle.watch_battles(mirror, events)
    with pytest.raises(cycle.BattleDeadlineReached):
        mirror._fight()
    assert mirror._request_forfeit_settle is False and mirror._battle_budget is None
    assert len(events) == 1 and events[0]["deadline_reached"] and events[0]["stalled"]
    assert events[0]["verified_advances"] == 0 and list(tmp_path.glob("*.jpg"))
    summary = {"outcome": "stuck_battle_timeout", "max_floor": 11, "battle_events": events}
    review.save_case(tmp_path, summary, BASE)
    case = review.read_json(tmp_path / "review-case.json")
    assert case["expected"] == "HANDOFF" and review.replay_case(case)


@pytest.mark.parametrize("credited", [False, True])
def test_farm_cycle_limit_preserves_last_battle_without_double_counting(tmp_path, monkeypatch, credited):
    beat = SimpleNamespace(progress_seq=1)
    mirror = SimpleNamespace(floor=5, battle_total_time=3495.37, progress_heartbeat=beat)
    clock = iter([100.0, 1810.0, 1810.0])
    monkeypatch.setattr(cycle, "time", SimpleNamespace(time=lambda: next(clock)))

    def fight():
        budget = mirror._battle_budget
        budget.observe("1/1", "29", 1700)
        budget.observe("1/1", "30", 1780)
        if credited:
            mirror.battle_total_time += 1600
            budget.exit_scene = "mirror_map"
        raise cycle._CycleTimeout("max_minutes=120.0 reached")

    mirror._fight = fight
    events = []
    cycle.watch_battles(mirror, events)
    with pytest.raises(cycle._CycleTimeout, match="max_minutes"):
        mirror._fight()
    event, = events
    assert not event["deadline_reached"] and not event["stalled"]
    assert event["last_wave_turn"] == (1, 1, 30) and event["verified_advances"] == 1
    assert event["elapsed_sec"] == (1600 if credited else 1710)
    assert mirror.battle_total_time == pytest.approx(3495.37 + event["elapsed_sec"])
    assert beat.battle_budget is None and mirror._battle_budget is None
    run = tmp_path / "run_farm"
    summary = dict(mode="farm_hard", outcome="timeout", max_floor=5, elapsed_sec=7230.07,
                   battle_total_time=mirror.battle_total_time, battle_events=events)
    review.save_case(run, summary, BASE)
    report = review.read_json(run / "cycle_review.json")
    assert report["slowest_battle"]["interrupted_by"] == (None if credited else "cycle_timeout")
    assert any("全局时限" in note for note in report["review"]) is not credited
    assert report["battle_percent"] > 70 and report["stalls"] == 0
    assert review.replay_case(review.read_json(run / "review-case.json"))


def test_legacy_farm_timeout_cannot_blame_shop_for_missing_battle_time(tmp_path):
    summary = dict(mode="farm_hard", outcome="timeout", max_floor=5, elapsed_sec=7230.07,
                   battle_total_time=3495.37, shop_total_time=721.92, battle_events=[])
    report = review.review_cycle(tmp_path, summary)
    assert report["battle_percent"] is None
    assert "漏计最后一战" in report["review"][0]
    assert not any("商店最慢" in note for note in report["review"])


@pytest.mark.parametrize("missing", [None, "label", "speed", "rim", "pointer", "gear", "row", "brightness"])
def test_lowered_six_attack_row_requires_all_observed_markers(monkeypatch, missing):
    import cv2
    import numpy as np

    from module.expert import extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), np.uint8)
    centers = (1069, 1149, 1228, 1307, 1387, 1466)
    for x in centers:
        frame[673:695, x-11:x+11] = (140, 183, 211)
        frame[709:727, x-2:x+2] = (101, 145, 165)
        rim = np.array([[2, -31], [14, -31], [33, -6], [27, 22], [8, 30]], dtype=np.int32)
        cv2.polylines(frame, [rim + [x, 771]], False, (42, 60, 165), 7)
    if missing == "label":
        frame[664:700, 1115:1180] = 0
    if missing == "speed":
        frame[700:736, 1115:1180] = 0
    if missing == "rim":
        frame[736:812, 1115:1188] = 0
    if missing == "row":
        frame = np.roll(frame, 45, axis=0)
    if missing == "brightness":
        frame[670:800] = (140, 183, 211)
    monkeypatch.setattr(eb, "_lowered_controls", lambda *a: missing != "gear")
    monkeypatch.setattr(eb, "_aim_at_probe", lambda *a: missing != "pointer")
    assert eb.lowered_six_targets(frame, 1.0) == ([] if missing else [(x, 771) for x in centers])


@pytest.mark.parametrize("case", ["linked", "moved", "bad", "panel", "shift", "missing"])
def test_pending_probe_only_commits_after_two_matching_previews(monkeypatch, case):
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    frames = [np.full((4, 4, 3), i, np.uint8) for i in range(7)]
    positions = [(1069, 771)]
    clicks = []
    shots = iter(frames[1:])
    monkeypatch.setattr(eb, "auto", SimpleNamespace(input_handler=SimpleNamespace(mouse_to_blank=lambda p: None),
                                                   mouse_click=lambda *p: clicks.append(p)))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(shots, None))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: False)
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (case == "panel" and f is frames[2], []))
    monkeypatch.setattr(eb, "_aim_at_probe", lambda f, _: f is frames[0] or f is frames[1])
    monkeypatch.setattr(eb, "_lowered_controls", lambda f, _: int(f[0, 0, 0]) <= 3 or case == "shift")
    monkeypatch.setattr(eb, "lowered_six_targets", lambda f, _: [] if case == "missing" else
                        ([(1095, 770)] if f is frames[1] and case == "moved" else positions))
    monkeypatch.setattr(eb, "_dominant_clash_preview", lambda f: case != "bad" or f is frames[2])
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda f: 7)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: "select")
    assert eb._resolve_lower_pointer(frames[0], None, 1, lambda: None) == (
        "linked" if case == "linked" else "uncertain")
    assert clicks == (positions if case in ("linked", "shift") else [])


@pytest.mark.parametrize("case", ["moved", "obscured", "ambiguous", "unrelated", "excluded", "partial_name"])
def test_liquid_sac_wheel_hint_follows_the_face_without_hiding_other_candidates(case):
    import numpy as np

    from module.expert import extreme_battle as eb

    rng = np.random.default_rng(76)
    faces = {x: rng.integers(0, 255, (69, 68), dtype=np.uint8) for x in (720., 882., 1044., 1206.)}
    original = {720.: faces[1206.]}
    names = ["表象放射器", "液囊"] if case != "partial_name" else ["使用液囊时"]
    cache = {}
    eb._remember_liquid_sac(cache, original, 720., names)
    order = [720., 882., 1044., 1206.]
    if case == "obscured":
        faces.pop(1206.)
    if case == "ambiguous":
        faces[1044.] = faces[1206.]
    if case == "excluded":
        order.pop()
    keywords = eb._CLASH_BREAK_EGO_KEYWORDS if case == "unrelated" else eb._TEAM_HEAL_EGO_KEYWORDS
    ordered = eb._support_wheel_order(cache, faces, keywords, order)
    assert ordered == ([1206., 720., 882., 1044.] if case == "moved" else order)
    if case == "moved":
        assert eb._support_wheel_order(cache, faces, eb._SP_EGO_KEYWORDS, order) == ordered
    assert order[0] == 720.
    assert sorted(ordered) == sorted(order)


def test_manual_chain_does_not_submit_on_lowered_six_target_board(monkeypatch):
    from module.expert import extreme_battle as eb

    frame = object()
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "lowered_six_targets", lambda *a: [(1069, 771)])
    monkeypatch.setattr(eb.auto.input_handler, "key_press", lambda *a: pytest.fail("pending aim"))
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *a: False)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *a: (1886, 1246))
    from module.expert import screen_state as ss
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: False)
    assert not eb._submit_battle_turn(1., preserve_manual_chain=True)
    assert eb._submission_state(frame, 1.) == "unverified"


def test_resolving_turn_persistent_dim_bar_can_still_rebuild(tracked_extreme, monkeypatch):
    test = tracked_extreme
    eb = test.eb
    phases = iter(["select", "select", "victory"])
    states = iter(["dim_controls", "pending", "departed"])
    actions = []
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: ("1/3", "1"))
    monkeypatch.setattr(eb, "_submit_battle_turn", tracked_extreme.original_submit)
    monkeypatch.setattr(eb, "_submission_state", lambda *a, **kw: next(states))
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: actions.append(kw) or True)
    test.mirror._fight()
    assert actions == [dict(use_damage=False, press_start=False)]
    assert test.actions == ["p", "return", "return"]
    assert test.mirror.progress_heartbeat.progress_seq == 0
    assert test.events[0]["verified_advances"] == 0
    assert test.events[0]["battle_restarts"] == 0


@pytest.mark.parametrize("path", ["ordinary", "guard", "rebuilt"])
@pytest.mark.parametrize("case", ["same", "next", "new_wave", "masked", "late_change", "source_masked"])
def test_extreme_gear_only_retries_the_submitted_assignment(tracked_extreme, monkeypatch, path, case):
    import numpy as np

    from module.expert import screen_state as ss

    eb = tracked_extreme.eb
    retries = 2 if path == "rebuilt" else 0
    phases = iter(["select"] * (retries + 1) + ["victory"])
    source = ("", "4") if case == "source_masked" else ("1/2", "4")
    seen = {"next": ("1/2", "5"), "new_wave": ("2/2", "4"), "masked": ("", "4")}.get(case, ("1/2", "4"))
    board, after, fresh = [np.full((48, 64, 3), i, np.uint8) for i in range(3)]
    gear = (1850, 1130)
    clicks, reassignments = [], []

    def capture(**kwargs):
        if tracked_extreme.actions.count("return") <= retries:
            return board
        return fresh if after_seen else after

    after_seen = []

    def state(frame, scale, *, verify_only=False):
        if frame is board:
            return "pending" if verify_only else "dim_controls"
        if frame is after:
            after_seen.append(True)
        return "departed" if verify_only else "select"

    def read(frame, scale):
        if frame is board:
            return source
        if frame is fresh and case == "late_change":
            return ("1/2", "5")
        return seen

    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_safe_color_screenshot", capture)
    monkeypatch.setattr(eb, "_submission_state", state)
    monkeypatch.setattr(eb, "_read_wave_turn", read)
    monkeypatch.setattr(eb, "_submit_battle_turn", tracked_extreme.original_submit)
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: reassignments.append(kw) or True)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *a: gear)
    monkeypatch.setattr(eb, "_unlit_retry_board", lambda *a: False)
    monkeypatch.setattr(eb, "_inactive_full_bar", lambda *a: False)
    monkeypatch.setattr(ss, "guided_winrate_target", lambda f: None)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *p: clicks.append(p), raising=False)
    result = eb.run_extreme_battle(12, config=eb.ExtremeBattleConfig(
        combat_tier="guard" if path == "guard" else "extreme", enable_post_p_tactics=False,
    ))
    assert result.outcome == "victory"
    assert bool(result.turn_logs[-1].get("retry_assignment")) == (path == "rebuilt" and bool(source[0]))
    assert tracked_extreme.actions == ["p"] + ["return"] * (retries + 1)
    assert reassignments == [dict(use_damage=i > 0, press_start=False) for i in range(retries)]
    assert clicks == ([gear] if case == "same" else [])


def test_failed_submit_callback_cannot_send_a_second_key(tracked_extreme, monkeypatch):
    eb = tracked_extreme.eb
    submitted = []

    def submit(scale, **kw):
        submitted.append(kw)
        raise TypeError("error after input")

    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: ("1/2", "4"))
    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    with pytest.raises(TypeError, match="after input"):
        eb.run_extreme_battle(12, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False))
    assert len(submitted) == 1


@pytest.mark.parametrize("label,bar,expected", [
    ("伤害 +10%", None, False), ("伤害", None, False), ("伤害", (1, 5), True), ("胜率", None, True),
])
def test_orange_damage_flash_is_not_a_start_gear(monkeypatch, label, bar, expected):
    import numpy as np

    from module.expert import extreme_battle as eb

    image = np.zeros((1440, 2560, 3), np.uint8)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_: (1886, 1249))
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *_: label)
    monkeypatch.setattr(eb, "_fielded_bar", lambda *_: bar)
    assert (eb._detect_screen_phase(image, 1., check_victory_ocr=False) == "select") == expected


@pytest.mark.parametrize("case", ["playback", "masked", "solo", "legible", "no_controls"])
def test_transition_during_assignment_cannot_submit_or_report_an_animation(tracked_extreme, monkeypatch, case):
    import numpy as np

    test = tracked_extreme
    eb = test.eb
    frame = np.zeros((1440, 2560, 3), np.uint8)
    phases = iter(["select", "select", "victory"])
    markers = iter([("1/3", "2") if case == "legible" else ("", ""), ("1/3", "3")])
    progress = []
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: next(markers))
    monkeypatch.setattr(eb, "_fielded_bar", lambda *_: (1, 5) if case == "solo" else None)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_: None if case == "no_controls" else (1886, 1249))
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *a, **kw: "胜率 伤害" if case == "masked" else "18")
    budget = cycle.BattleTimeBudget(test.clock.time())
    result = eb.run_extreme_battle(
        12, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False), turn_budget=budget,
        on_turn_progress=lambda *p: progress.append(p),
    )
    skip = case in ("playback", "no_controls")
    assert test.actions == (["p", "p", "submit"] if skip else ["p", "submit", "p", "submit"])
    assert len(progress) == len(result.turn_logs) == (1 if skip else 2)
    assert result.outcome == "victory" and result.turn_logs[-1]["game_turn"] == "3"


@pytest.mark.parametrize("case", [
    "valid", "stale", "different", "settled", "floor", "missing", "refresh", "reselected", "symlink",
    "wrong_origin", "gifts", "ledger", "landing", "wrong_team", "new_entry", "no_retry", "contradiction",
])
def test_pending_turn_two_requires_the_adjacent_verified_theme_reload(tmp_path, case):
    from scripts.ops.mirror_decisions import DecisionLedger
    from scripts.ops.mirror_recovery import checkpoint

    parent = tmp_path / "mirror_loop"
    old, source = [parent / f"run_20261220_{n}0000" for n in (10, 11)]
    shared = dict(mode="endless_15f", team=2, starlight_preset="full_3", modules_before=91, entry_starlight=1311,
                  owned_gifts=["创可贴"], trial_ledger={"clash_power": 3})
    pack = "习蛮的顾客"
    book = DecisionLedger(old)
    book.record(13, "pack", candidate=pack, refresh=case == "refresh")
    book.record(13, "pack_exit", title=pack, left_screen=case != "missing")
    before = dict(shared, outcome="running")
    if case == "settled":
        before["modules_after"] = 86
    if case == "wrong_team":
        before["team"] = 1
    if case == "gifts":
        before["owned_gifts"] = []
    if case == "ledger":
        before["trial_ledger"] = {"clash_power": 2}
    review.write_json(old / "cycle_summary.json", before)
    review.write_json(old / "last_progress.json", dict(
        floor=12 if case == "floor" else 13, scene="theme_pack", started_at=10, last_progress_at=100,
        last_touch_at=100, progress_seq=22, modules_before=91,
    ))
    if case == "symlink":
        (old / "floor_decisions.json").rename(old / "renamed.json")
        (old / "floor_decisions.json").symlink_to(old / "renamed.json")
    if case == "different":
        (parent / "run_20261220_103000").mkdir()
    book = DecisionLedger(source)
    book.record(13, "route", direction="M", map_alive=12)
    if case == "reselected":
        book.record(13, "pack", candidate="别的卡包", refresh=False)
    signal = dict(last_wave_turn=[1, 1, 5], unconfirmed_wave_turn=[1, 1, 1], battle_restarts=3)
    last = dict(signal, floor=13, recent_wave_turns=[[1, 1, 5], [1, 1, 1]], deadline_kind="hard_limit",
                hard_limit_remaining_sec=0, deadline_reached=True, stalled=True)
    summary = dict(shared, outcome="stuck_battle_timeout", max_floor=13, interrupted_at=1920, start_floor=13,
                   opening_cost=930 if case == "new_entry" else 0, advisor_source="other" if case == "wrong_origin" else old.name,
                   floor_decisions=report.compact_decisions(source), battle_events=[last])
    if case == "contradiction":
        summary["floor_decisions"] = []
    beat = dict(floor=13, scene="extreme_battle", started_at=140 if case == "stale" else 110,
                last_progress_at=1910, modules_before=91, battle=signal,
                detail="floor 13 fallback_turn_submit #30" if case != "no_retry" else "floor 13 turn_submit #4")
    review.write_json(source / "cycle_summary.json", summary)
    review.write_json(source / "last_progress.json", beat)
    when = 133 if case == "stale" else 114 if case == "landing" else 106
    (source / "resume_before.png").touch()
    os.utime(source / "resume_before.png", (when, when))
    info = checkpoint(source, "endless_15f", 2, "full_3")
    assert info.get("pending_retry", False) == (case == "valid")
    assert info.get("confirmed_pack") == (pack if case == "valid" else None)
    assert info["last_wave_turn"] == [1, 1, 5] and info["attempt"] == 1


@pytest.mark.parametrize("mode", ["blocked", "legacy", "unrelated", "sent", "late", "unmatched"])
def test_unready_manual_chain_is_not_an_attempted_submission(tmp_path, mode):
    row = "[ExtremeBattle F11 T1] cols=7 ego=1 def=1 (wave=1/3 game_turn=1)\n"
    fail = "[ExtremeBattle F11 T1] 回合提交未离开选牌界面 (submit_failed_streak=1, game_turn=1)\n"
    blocked = "[ExtremeBattle F11 T1] 手动连线未就绪，未发回车 (chain_blocked_streak=1, game_turn=1)\n"
    old = "[ExtremeBattle] 手动连线未就绪，保留等待或补链\n"
    retry = "[ExtremeBattle F11 T2] cols=7 ego=0 def=0 retry=1 (wave=1/3 game_turn=1)\n"
    lines = {"blocked": blocked * 2, "legacy": old + fail * 2, "sent": fail, "unrelated": old + "other\n" + fail,
             "late": blocked.replace("turn=1", "turn=3"), "unmatched": blocked.replace("T1", "T3")}
    path = tmp_path / "first.log"
    path.write_text(row + lines[mode] + retry)
    counts = report.turn_evidence(path)[11]
    assert counts["after_ego"] == counts["reassignments"] == 1
    assert counts.get("blocked_before_submit", 0) == int(mode in {"blocked", "legacy"})
    assert counts.get("unconfirmed_submissions", 0) == int(mode in {"sent", "unrelated"})


@pytest.mark.parametrize("scale", [1., .75, .5])
@pytest.mark.parametrize("case", ["ok", "true_two", "weak_post", "no_hp", "no_sp", "third", "gray", "bad_labels"])
def test_retry_seven_needs_colored_posts_and_all_seven_vitals_when_two_looks_possible(monkeypatch, scale, case):
    import cv2
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    image = np.zeros((1440, 2560, 3), np.uint8)
    for x in (626, 1798):
        image[1240:1399, x-6:x+6] = (94, 156, 208)
    for x in (1031, 1393):
        image[1240:1399, x-5:x+5] = 140
    for i in range(-3, 4):
        cx = round(1206.5 + i*162.125)
        image[1364:1405, cx-63:cx-46] = (24, 112, 239)
        image[1360:1409, cx+19:cx+42] = (235, 159, 48)
    if case == "true_two":
        image[1240:1399, 1025:1037] = (94, 156, 208)
    if case == "weak_post":
        image[1240:1399, 620:633] = 175
    if case == "no_hp":
        image[1364:1405, 1143:1161] = 151
    if case == "no_sp":
        image[1360:1409, 1225:1249] = 160
    if case == "third":
        for x in (869, 1555):
            image[1240:1399, x-5:x+5] = 140
    if case == "gray":
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    monkeypatch.setattr(eb, "_unlit_battle_gear", lambda *_: (round(1830*scale), round(1096*scale)))
    monkeypatch.setattr(ss, "_safe_ocr", lambda *a, **kw: (
        ["伤害", "胜率"] if case == "bad_labels" else ["胜率", "伤害"],
        [(round(74*scale), round(y*scale)) for y in (80, 160)]))
    assert eb._fielded_bar(image) is None
    assert eb._unlit_retry_board(image, scale) is (case == "ok")


@pytest.mark.parametrize("case", ["confirmed", "flag_only", "no_settlement", "expired", "previous_request"])
def test_terminal_defeat_is_not_a_second_stall(case):
    mirror = SimpleNamespace(floor=12, battle_total_time=0, progress_heartbeat=SimpleNamespace(progress_seq=0),
                             settle_on_hopeless=True, _request_forfeit_settle=case == "previous_request")

    def fight():
        mirror._last_battle_stalled = True
        mirror._battle_budget.defeat_confirmed = case != "flag_only"
        mirror._battle_budget.expired = case == "expired"
        mirror._request_forfeit_settle = case != "no_settlement"
        mirror.battle_total_time += 1105

    mirror._fight = fight
    events = [dict(floor=12, stalled=True)]
    cycle.watch_battles(mirror, events)
    if case != "confirmed":
        with pytest.raises(cycle.RepeatedBattleStall):
            mirror._fight()
        return
    mirror._fight()
    assert events[-1]["outcome"] == "defeat" and not cycle.repeated_stall(events)
    assert not events[-1]["fallback_recovered"] and not events[-1]["exit_scene"]
    assert mirror._request_forfeit_settle and events[0]["stalled"]


def _dead_page(floor=12):
    words = {"当前阶层": (928, 552), f"{floor}/15": (927, 627), "参加战斗的全体罪人已经死亡。": (918, 778),
             "当前剩余人员：": (825, 872), "0/12": (992, 870), "前往关卡入场界面": (1405, 485),
             "重试关卡": (1338, 667), "接受结果并前往关卡入场界面": (1489, 850), "确认": (1330, 1053)}
    return dict(display=":2", display_alive=True, danger_flags=[], source="live_display",
                scene="unknown", image_size=[2560, 1440], processes=dict(limbus=[{}], ops_runners=[]),
                ocr_items=[dict(text=t, cx=x, cy=y, score=.96) for t, (x, y) in words.items()])


@pytest.mark.parametrize("case", ["valid", "wrong_floor", "missing", "living", "extra", "moved", "confidence",
                                  "duplicate", "foreign", "runner", "stale", "conflict", "capture"])
def test_resume_needs_full_wipe_and_one_safe_retry(case):
    from scripts.ops import mirror_recovery as r

    screen = _dead_page(13 if case == "wrong_floor" else 12)
    rows = screen["ocr_items"]
    if case == "missing":
        rows.pop(5)
    if case == "living":
        rows[4]["text"] = "1/12"
    if case == "extra":
        rows.append(dict(rows[-1], text="是否花费"))
    if case == "moved":
        rows[6]["cy"] = 872
    if case == "confidence":
        rows[-1]["score"] = .75
    if case == "duplicate":
        rows.append(rows[-1])
    if case == "foreign":
        screen["display"] = ":99"
    if case == "runner":
        screen["processes"]["ops_runners"] = [{}]
    if case == "stale":
        screen["source"] = "image"
    if case == "conflict":
        screen["danger_flags"] = ["purchase"]
    if case == "capture":
        screen["capture_error"] = "lost"
    assert r.matches_retry_page(screen, 12, ":2") is (case == "valid")


@pytest.mark.parametrize("case", ["ok", "stale", "other_game", "heartbeat", "settled", "unverified",
                                  "retry", "expired", "old", "no_progress", "wrong_slot", "pack", "changed"])
def test_defeat_retry_checkpoint_is_bound_to_one_unsettled_run(tmp_path, monkeypatch, case):
    from scripts.ops import mirror_recovery as r

    src = tmp_path / "mirror_loop" / "run_20261220_141109"
    dst = src.parent / "run_20261220_154000"
    src.mkdir(parents=True)
    dst.mkdir()
    h = dict(scene="extreme_battle", floor=12, modules_before=94, started_at=100, last_progress_at=2100, progress_seq=103)
    last = dict(floor=12, stalled=True, battle_restarts=2, deadline_reached=False, verified_advances=9,
                last_wave_turn=[1, 1, 4], recent_wave_turns=[[1, 1, 3], [1, 1, 4]], attempt_advances=3,
                elapsed_sec=1105, hard_limit_remaining_sec=690)
    s = dict(mode="endless_15f", team=2, starlight_preset="full_3", outcome="stuck_repeated_battle", max_floor=12,
             modules_before=94, modules_after=None, starlight_after=None, entry_starlight=1311,
             gift_systems=["bleed", "charge"], error_detail="floor=12 consecutive_stalls=2",
             telemetry=dict(defeats=1, hopeless_aborts=0), battle_events=[dict(last, battle_restarts=0), last])
    packet = dict(timestamp=2300, last_progress=h, outcome=s["outcome"], reason=s["error_detail"], max_floor=12,
                  telemetry=s["telemetry"], last_battle={k: v for k, v in last.items() if k != "recent_wave_turns"})
    if case == "settled":
        s["modules_after"] = 89
    if case == "unverified":
        s["telemetry"]["defeats"] = 0
    if case == "retry":
        s["recovery"] = {"attempt": 1}
    if case == "expired":
        last["hard_limit_remaining_sec"] = packet["last_battle"]["hard_limit_remaining_sec"] = 0
    if case == "no_progress":
        last["attempt_advances"] = packet["last_battle"]["attempt_advances"] = 1
    if case == "wrong_slot":
        s["team"] = 1
    if case == "heartbeat":
        packet["last_progress"] = dict(h, modules_before=91)
    for name, item in (("last_progress", h), ("handoff_packet", packet), ("cycle_summary", s)):
        (src / (name + ".json")).write_text(json.dumps(item))
    (tmp_path / "latest_progress.json").write_text(json.dumps(h if case != "stale" else {}))
    monkeypatch.setattr(r, "time", SimpleNamespace(time=lambda: 5000 if case == "old" else 2500))
    monkeypatch.setattr(r, "current_game_start", lambda: 150 if case == "other_game" else 50)
    monkeypatch.setattr(r, "_selected_pack", lambda *a: None if case == "pack" else "充满祝福的嘉年华")

    def inspect(*, quiet=True, **kwargs):
        assert not quiet, "a silent probe disables the remaining battle log"
        return _dead_page(11 if case == "changed" else 12), 0

    monkeypatch.setattr(r, "inspect_screen", inspect)

    def start():
        info = r.checkpoint(src, "endless_15f", 2, "full_3")
        r.verify_retry_page(src, dst, info, _dead_page(), ":2")
        return info

    if case == "ok":
        info = start()
        assert info["defeat_retry"] and info["retry_remaining"] == 690 and info["resumed_scene"] == "battle"
    else:
        with pytest.raises(r.RecoveryDenied):
            start()
        assert not (dst / "recovery.json").exists()


def test_defeat_retry_checkpoint_carries_remaining_budget_once(monkeypatch):
    clock = [9000.]
    monkeypatch.setattr(cycle, "time", SimpleNamespace(time=lambda: clock[0]))
    mirror = SimpleNamespace(floor=12, battle_total_time=0, progress_heartbeat=SimpleNamespace(progress_seq=0))

    def fight():
        clock[0] += 10
        mirror.battle_total_time += 10

    mirror._fight = fight
    events = []
    cycle.watch_battles(mirror, events, retry_remaining=690)
    mirror._fight()
    mirror._fight()
    assert [e["hard_limit_remaining_sec"] for e in events] == [680, 1790]
    assert mirror.battle_total_time == 20


@pytest.mark.parametrize("case", ["none", "eligible", "changed", "unsafe", "critical"])
def test_confirmed_clash_card_does_not_reopen_an_empty_wheel(monkeypatch, tracked_extreme, case):
    eb = tracked_extreme.eb
    wheels, defenses = [], []
    phases = iter(["select", "victory"])
    slot = dict(col_idx=0, cx=1044.4, owner_portrait_cx=1044.4, is_portrait=True, ribbon_x=1100.4)

    def equip(x, *a, diag_out, **kw):
        wheels.append(kw.get("exclude_x_centers"))
        if len(wheels) == 1:
            diag_out.update(confirmed=True, target_x=1250, clash_alternative=case in {"eligible", "changed", "unsafe"})
            return True
        if case == "changed":
            return False
        diag_out.update(confirmed=True, target_x=1807)
        return True

    checks = iter([None if case == "unsafe" else "绝对劣势", "favorable"])
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/1", "2"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: [slot])
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "绝对劣势")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (17 if case == "critical" else 210, 45))
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *a: False)
    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", equip)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_loaded_clash_recheck", lambda *a: next(checks))
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *p: defenses.append(p), raising=False)
    eb.run_extreme_battle(12, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False))
    assert wheels == ([] if case == "critical" else [None, (1250,)] if case in {"eligible", "changed"} else [None])
    assert len(defenses) == int(case in {"none", "critical"})


@pytest.mark.parametrize("fault", ["ok", "other", "malformed", "dry", "remote", "stale", "different", "paid",
                                   "wrong_model", "missing", "unbound", "symlink", "no_text", "pending", "shop",
                                   "changed", "timeout", "other_segment", "wrong_mode", "not_ready", "other_report"])
def test_busy_worker_reuses_only_same_local_postmortem_without_new_inference(tmp_path, monkeypatch, fault):
    import time

    from module.expert.local_coach import LocalCoach

    run = tmp_path / "logs/ops/mirror_loop/run_20261220_155354"
    run.mkdir(parents=True)
    bundle = run.parent / "handoff_20261220_160712_1974501/bundle.md"
    bundle.parent.mkdir()
    bundle.touch()
    loss = "hopeless_forfeit_failed"
    event = dict(floor=12, outcome="defeat", stalled=False, battle_restarts=0, last_restart_from=None,
                 deadline_reached=fault == "timeout", fallback_recovered=False, exit_scene=None, verified_advances=5,
                 attempt_advances=5, last_wave_turn=[1, 1, 6], last_advance_age_sec=60,
                 hard_limit_remaining_sec=68, deadline_kind=None, elapsed_sec=617.44,
                 wave_rosters=[dict(attempt=1, wave=1, first_turn=1, first_visible=7, last_turn=6, last_visible=2)])
    summary = dict(mode="endless_15f", team=2, max_floor=12, modules_before=94, modules_after=89 if fault=="paid" else 94,
                   starlight_preset="full_3", entry_starlight=1311, outcome=loss,
                   telemetry=dict(defeats=1, hopeless_aborts=0), battle_events=[event],
                   floor_decisions=[dict(floor=12)] if fault == "shop" else [])
    if fault == "pending":
        summary["outcome"] = "running"
    review.write_json(run/"cycle_summary.json", summary)
    review.write_json(run/"cycle_review.json", dict(run=run.name if fault != "other_report" else "other",
                      outcome=loss, mode="endless_15f", team=2, max_floor=12, decisions=[],
                      slowest_battle=dict(floor=12, elapsed_sec=617.44, last_wave_turn=[1, 1, 6], verified_advances=5)))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    link = tmp_path / "recordings/proposals/applied" / f"{stamp}_{run.name}.json"
    link.parent.mkdir(parents=True)
    model = "qwen4-35b-a3b-think"
    row = dict(run_dir=str(run), run_id=run.name if fault != "other" else "other", outcome=loss,
               mode="farm_hard" if fault == "wrong_mode" else "endless_15f", max_floor=12, model=model,
               diagnosis="本局需要复核攻击等级。" if fault != "no_text" else "",
               verified_notes=["- 战损观测覆盖 0/1 场。"], created_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    if fault == "other_segment":
        row["run_dir"] = str(tmp_path / run.name)
    if fault == "wrong_model":
        row["model"] = "other"
    review.write_json(link, row)
    if fault == "symlink":
        link.symlink_to(link.rename(link.with_suffix(".copy")))
    if fault == "missing":
        link.unlink()
    if fault == "stale":
        os.utime(link, (50, 50))
    (run/"postmortem.md").write_text(LocalCoach._render_postmortem_md(row, run, link.parent.parent/link.name)
                                      if fault != "different" else "mismatch")
    text = (f"[POSTMORTEM] status=ok run_dir={run} model={model} endpoint=http://127.0.0.1:7842/v1 "
            f"dry_run=False parsed=True gate=applied:v22 latency_s=42.449 proposal={link}")
    for name, old, new in (("dry", "dry_run=False", "dry_run=True"), ("remote", "127.0.0.1", "example.com"),
                           ("malformed", "parsed=True", "parsed=False"), ("unbound", "applied:v22", "rejected")):
        if name == fault:
            text = text.replace(old, new)
    (run/"postmortem.log").write_text(text+"\n")
    path = bundle.with_name("local-review.json")
    previous = dict(mode="deterministic", analysis="", run=run.name, digest="战后回合", model_attempts=0)
    review.write_json(path, previous)
    monkeypatch.setattr(review, "_local_command", lambda *a: pytest.fail("must not start another model"))
    ready = {"local_short_text": {"ready": False, "reason": "前台忙"}}
    if fault == "not_ready":
        (run/"postmortem.log").unlink()
    result = review.local_review(run, bundle, ready)
    if fault not in ("ok", "changed"):
        assert result == previous and not loop._triage_digest(result, run.name)
        return
    assert result["source"] == "postmortem" and result["model_attempts"] == 0 and result["model"] == model
    assert row["diagnosis"] in result["analysis"] and "7" in result["analysis"] and "2" in result["analysis"]
    assert result["digest"] == previous["digest"] and loop._triage_digest(result, run.name)
    if fault == "changed":
        link.write_text("{}")
        assert not loop._triage_digest(review.local_review(run, bundle, ready), run.name)
    else:
        assert review.local_review(run, bundle, ready) == result == review.read_json(path)


@pytest.mark.parametrize("case", ["retained", "badge_lost", "no_cast", "identity_lost", "clash"])
def test_high_floor_evidence_through_actual_dispatch(tracked_extreme, monkeypatch, case):
    t = tracked_extreme
    eb = t.eb
    phases = iter(["select", "animating", "select", "victory"])
    steps = iter(["1", "2"])
    hp = iter([38, 206, 97, 200])
    t.mirror.expert_advisor.archetype, t.mirror.expert_advisor.secondary_archetype = "charge", "tremor"
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x+56) for i, x in enumerate((720., 880.))]
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/1", "1" if isinstance(a[0], str) else next(steps)))
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda _: 2)
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: slots)
    monkeypatch.setattr(eb, "_portrait_samples", lambda *_: {720.: "a", 880.: "b"})
    monkeypatch.setattr(eb, "_portrait_moves", lambda a, b: {720.: 720., 880.: 880.} if a and case != "identity_lost" else {})
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw:
                        "绝对劣势" if case == "clash" and kw["col_x_1440"] == 880 and not kw.get("strict") else "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (next(hp), 45))
    monkeypatch.setattr(eb, "plan_post_p_board", lambda *a, **kw: {"actions": []})
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *_: False)
    monkeypatch.setattr(eb.auto, "find_element", lambda *_a, **_kw: None, raising=False)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *_: None, raising=False)

    def equip(x, *args, diag_out, preferred_keywords, **kw):
        healing = preferred_keywords in (eb._TEAM_HEAL_EGO_KEYWORDS, eb._DIRECT_TEAM)
        if case == "clash" and healing:
            return False
        diag_out.update(target_x=1060, confirmed=True, selected_title="液囊" if healing else "迫近之日")
        return True

    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", equip)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_manual_chain_ready", lambda s, frames=None: frames is None or not frames.append("ready"))
    monkeypatch.setattr(eb.receipts, "ego_badge", lambda f, *a: isinstance(f, str) and case != "badge_lost")
    monkeypatch.setattr(eb, "_submission_state", lambda *_a, **kw: "unverified" if case == "no_cast" else "departed")
    monkeypatch.setattr(eb, "_submit_battle_turn", t.original_submit)
    t.mirror._fight()
    stats = report.analyze(dict(mode="endless_15f", battle_events=t.events), [])["high_floor_clashes"]
    assert stats["boards"] == 2
    if case == "clash":
        assert stats["hopeless"] == 2 and stats["ego_favorable"] > 0
        action = t.events[0]["clash_observations"][0]["clash_cards"][0]
        assert action["title"] == "迫近之日" and action["loaded"] and action["before"] == "绝对劣势"
        assert not action["defense_requested"] and action["recheck"] == "favorable"
    else:
        assert stats["support_loaded"] == 1
        assert stats["higher_hp"] == int(case == "retained")
        assert stats["support_departed"] == int(case in ("retained", "identity_lost"))


@pytest.mark.parametrize("bad,expected", [(True, [880.]), (False, [720.])])
def test_morale_request_cannot_block_a_hopeless_caster_defense(tracked_extreme, monkeypatch, bad, expected):
    t = tracked_extreme
    eb = t.eb
    phases = iter(["select", "victory"])
    probes = []
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x+56) for i, x in enumerate((720., 880.))]
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: ("1/1", "2"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: slots)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw:
                        "绝对劣势" if bad and kw["col_x_1440"] == 720 else "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (230, 15))
    monkeypatch.setattr(eb, "plan_post_p_board", lambda *a, **kw:
                        {"actions": [dict(slot_idx=0, action="use_sp_ego")]})
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *_: False)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *_: None, raising=False)
    def equip(x, *a, preferred_keywords, **kw):
        if preferred_keywords == eb._SP_EGO_KEYWORDS:
            probes.append(x)
            return True
        assert "表象放射器" not in preferred_keywords
        return False
    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    result = eb.run_extreme_battle(11)
    assert probes == expected
    assert result.turn_logs[0]["defense_fallbacks"] == ([720.] if bad else [])


@pytest.mark.parametrize("case", ["known", "conflict", "unproven", "other", "defer", "alone"])
def test_liquid_sac_hint_requires_faust_and_falls_back_after_an_unconfirmed_target(case):
    import numpy as np

    from module.expert import extreme_battle as eb
    rng = np.random.default_rng(12)
    faces = {x: rng.integers(0, 255, (69, 68), dtype=np.uint8) for x in (720., 882., 1044.)}
    hint = {}
    names = {"conflict": ["表象放射器", "桑丘之血", "液囊"], "unproven": ["液囊"],
             "other": ["桑丘之血", "液囊"]}.get(case, ["表象放射器", "液囊", "空洞"])
    eb._remember_liquid_sac(hint, faces, 1044., names)
    assert bool(hint) == (case in ("known", "defer", "alone"))
    delayed = {882.: faces[1044.]} if case in ("defer", "alone") else {}
    order = [1044.] if case == "alone" else [720., 1044., 882.]
    actual = eb._support_wheel_order(hint, faces, eb._TEAM_HEAL_EGO_KEYWORDS, order, delayed)
    assert actual == {"known": [1044., 720., 882.], "defer": [720., 882., 1044.]}.get(case, order)
    assert not (set(actual) ^ set(order))


def test_clash_scan_informs_next_heal_without_replaying_a_failed_card(tracked_extreme, monkeypatch):
    """Reproduce F13. Only another turn can change the caster, and then only by current portrait."""
    import numpy as np
    t = tracked_extreme
    eb = t.eb
    phases = iter(["select", "select", "select", "victory"])
    slot_x = (720., 882., 1044.)
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x+56) for i, x in enumerate(slot_x)]
    team = np.random.default_rng(110).integers(0, 255, (3, 69, 68), dtype=np.uint8)
    reader = {"n": 0}
    calls = []
    def marker(*a):
        if isinstance(a[0], str):
            return "2/2", str(6+reader["n"])
        reader["n"] += 1
        return "2/2", str(6+reader["n"])
    def scan(x, *a, preferred_keywords, diag_out, **kw):
        n = reader["n"]
        if preferred_keywords == eb._CLASH_BREAK_EGO_KEYWORDS:
            diag_out.update(wheel_open=True, wheel_txts=["表象放射器", "液囊", "空洞"])
            return False
        calls.append((n, x))
        diag_out.update(wheel_open=True, target_x=1252, confirmed=n == 3, selected_title="我出剪刀，你呢？" if n == 1 else "液囊")
        return n == 3
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", marker)
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: slots)
    monkeypatch.setattr(eb, "_portrait_samples", lambda *_: dict(zip(slot_x, team)))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw:
                        "绝对劣势" if reader["n"] == 1 and kw["col_x_1440"] == 1044. else "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (180, 42))
    monkeypatch.setattr(eb, "plan_post_p_board", lambda *a, **kw:
                        {"actions": [dict(slot_idx=0, action="use_heal_ego")]})
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *_: False)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *_: None, raising=False)
    monkeypatch.setattr(eb, "_equip_ego_on_slot", scan)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", scan)
    monkeypatch.setattr(eb, "_submit_battle_turn", t.original_submit)
    monkeypatch.setattr(eb, "_manual_chain_ready", lambda s, frames=None: frames is None or not frames.append("ready"))
    monkeypatch.setattr(eb.receipts, "ego_badge", lambda f, *a: isinstance(f, str))
    monkeypatch.setattr(eb, "_submission_state", lambda *_a, **kw: "departed")
    result = eb.run_extreme_battle(13)
    assert result.turn_logs[-1]["heal_submitted"]
    assert calls == [(1, 720.), (2, 1044.), (3, 720.)]
    assert result.proactive_heals == 1


def test_reload_never_uses_a_route_click_as_a_safe_boundary(tmp_path):
    path = tmp_path / "last_progress.json"
    hb = cycle.ProgressHeartbeat(path, now=100, modules_before=90)
    hb.mark_progress("shop", floor=11, now=102)
    hb.mark_progress("search_road", floor=11, detail="floor 11", now=108)
    for now in (108, 117.2):
        _, info = loop.check_heartbeat_staleness(path, now=now)
        assert not loop._reload_boundary(info, now)
    hb.touch("extreme_battle", floor=11, now=117.3)
    _, info = loop.check_heartbeat_staleness(path, now=117.4)
    assert not loop._reload_boundary(info, 117.4)
    hb.mark_progress("theme_pack", floor=12, now=200)
    _, info = loop.check_heartbeat_staleness(path, now=201)
    assert loop._reload_boundary(info, 201)
    assert not loop._reload_boundary(info, 210)


@pytest.mark.parametrize("fault", ["ok", "new_team", "wrong_cut", "later_game", "changed_receipt"])
def test_verified_reload_before_timeout_retains_opening_and_waves(tmp_path, fault):
    first, middle, last, summary = _reload_fixtures(tmp_path)
    for folder in (first, middle):
        path = folder / "cycle_summary.json"
        saved = review.read_json(path)
        saved.update(formation_number=2, gift_systems=["bleed", "charge"])
        if folder == first:
            saved.update(start_floor=0, battle_events=[dict(floor=1, elapsed_sec=90, battle_restarts=0)])
        if fault == "new_team" and folder == first:
            saved["team"] = 3
        review.write_json(path, saved)
    if fault == "wrong_cut":
        os.utime(middle / "resume_before.png", (175, 175))
    if fault == "later_game":
        (first.parent / "run_20261214_031100").mkdir()
    summary.update(gift_systems=["bleed", "charge"], formation_number=2,
                   outcome="stuck_battle_timeout", interrupted_at=415, modules_after=None)
    review.write_json(last / "cycle_summary.json", summary)
    review.write_json(last / "last_progress.json", dict(floor=15, started_at=300, last_progress_at=410))
    final = tmp_path / "mirror_loop" / "run_20261214_061000"
    receipt = dict(mode="endless_15f", preset="full_3", source=last.name, team=2, floor=15, started_at=300,
                   last_progress_at=410, interrupted_at=415, confirmed_at=427, resumed_scene="battle",
                   entry_starlight=1233, modules_before=100)
    review.write_json(final / "recovery.json", receipt)
    if fault == "changed_receipt":
        receipt["last_progress_at"] = 414
    resumed = dict(summary, start_floor=15, outcome="completed", opening_cost=0,
                   recovery=receipt, advisor_source=last.name, modules_after=95,
                   battle_events=[dict(floor=15, elapsed_sec=300, battle_restarts=1,
                                       clash_observations=[dict(marker=[2,2,16], slots=7, hopeless=3, attempt=1)])])
    review.write_json(final / "cycle_summary.json", resumed)
    history, reloads = report._review_history(final, resumed)
    assert not reloads
    expected = [first, middle, last] if fault == "ok" else [] if fault == "changed_receipt" else [middle, last]
    assert [p for p, _ in history] == expected
    current = report.review_cycle(final, resumed)
    if fault=="ok":
        assert current["linked_evidence"]["segments"] == 4
        assert current["linked_evidence"]["restarts"] == 3
        assert current["final_waves"]["2/2"]["hopeless"] == 3


@pytest.mark.parametrize("floor,verified,recovered", [
    (13, True, "绝对劣势"), (14, False, "绝对劣势"), (14, True, None),
    (14, True, "绝对劣势"), (14, True, "favorable"), (15, True, None), (15, True, "favorable"),
])
def test_late_clash_readback_does_not_resubmit_a_wheel(monkeypatch, tracked_extreme, floor, verified, recovered):
    eb = tracked_extreme.eb
    phases = iter(["select", "victory"])
    slot = dict(col_idx=0, cx=1044.4, owner_portrait_cx=1044.4, is_portrait=True, ribbon_x=1100.4)
    wheels, checks, defenses = [], [], []
    budget = eb.BattleTimeBudget(eb.time.time())

    def equip(x, *args, diag_out, **kwargs):
        wheels.append(x)
        diag_out.update(confirmed=verified, target_x=1250, selected_title="障眼把戏", clash_alternative=False)
        return verified

    def recheck(frame, scale, marker, x, ribbon):
        checks.append((marker, x, ribbon))
        return recovered

    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("2/3", "14"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: [slot])
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "unknown" if wheels else "绝对劣势")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (205, 45))
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *a: False)
    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", equip)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_recover_unreadable_clash", recheck)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *p: defenses.append(p), raising=False)
    eb.run_extreme_battle(floor, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False), turn_budget=budget)
    eligible = verified and floor in (14, 15)
    assert wheels == [1044.4]
    assert checks == ([(("2/3", "14"), 1044.4, 1100.4)] if eligible else [])
    assert len(defenses) == int(eligible and recovered == "绝对劣势")
    card, = budget.clash_observations[0]["clash_cards"]
    assert card.get("initially_unreadable", False) is eligible
    if eligible:
        assert card.get("recheck") == card.get("recovered_forecast") == recovered
        assert card["loaded"] is True


def test_readback_in_review_counts_first_confirmed_skill_only():
    action = dict(initially_unreadable=True, loaded=True, recovered_forecast="绝对劣势",
                  alternative_loaded=True, recheck="favorable")
    row = dict(marker=[2, 3, 14], attempt=0, slots=7, bad=2, hopeless=1,
               clash_cards=[action, dict(action, loaded=False), dict(action, recovered_forecast=None)])
    event = dict(floor=14, clash_observations=[row, row, dict(row, marker=None)])
    now = report.analyze(dict(mode="endless_15f", battle_events=[event]), [])
    counters = now["high_floor_clashes"]
    assert counters["initially_unreadable"] == 2 and counters["restored_labels"] == 1
    assert counters["restored_favorable"] == 0
    assert any("读清 1/2" in note for note in now["review"])
    prior = report.analyze(dict(mode="endless_15f", battle_events=[dict(event, floor=13)]), [])
    assert "initially_unreadable" not in prior["high_floor_clashes"]
    for a,b in ((now, prior), (prior, now)):
        joined = report._linked_evidence([dict(a,run="first"), dict(b,run="last")])["high_floor_clashes"]
        assert joined["restored_labels"] == 1 and joined["initially_unreadable"] == 2 and joined["boards"] == 2


@pytest.mark.parametrize("case", ["unreadable", "closed", "off_floor", "pending", "readable", "empty_other", "ready"])
def test_injured_faust_keeps_direct_heal_on_last_existing_probe(tracked_extreme, monkeypatch, case):
    t = tracked_extreme
    eb = t.eb
    phases = iter(["select", "victory"])
    t.mirror.floor = 13 if case == "off_floor" else 15
    t.mirror.expert_advisor.archetype, t.mirror.expert_advisor.secondary_archetype = "charge", "tremor"
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x+56)
             for i, x in enumerate((720., 882., 1692.9))]
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("2/3", "7"))
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda _: 3)
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: slots)
    hp = iter([302, 206, 39])
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (next(hp), 45))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "favorable")
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *_: False)
    monkeypatch.setattr(eb, "plan_post_p_board", lambda *a, **kw: {"actions":[dict(slot_idx=2, action="use_heal_ego")]})
    monkeypatch.setattr(eb.auto, "find_element", lambda *_a, **_kw: None, raising=False)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *_a, **_kw: None, raising=False)
    probes = []

    def equip(x, *args, diag_out, preferred_keywords, **kw):
        probes.append((x, preferred_keywords))
        diag_out.update(wheel_open=case != "closed", wheel_txts=[])
        if len(probes) == 1 and case in ("pending", "ready"):
            diag_out.update(target_x=1200, confirmed=case=="ready", selected_title="液囊")
            return case == "ready"
        if len(probes) == 1 and case in ("readable", "empty_other"):
            diag_out.update(wheel_txts=["障眼把戏", "提灯"])
        if case == "readable" and x != 1692.9:
            diag_out.update(wheel_txts=["乌瞰刀"])
        if x==1692.9 and len(probes)>1 and "液囊" in preferred_keywords:
            assert "我出剪刀" not in preferred_keywords
            diag_out.update(wheel_open=True, wheel_txts=["表象放射器", "液囊"], target_x=1200,
                            selected_title="液囊", confirmed=True)
            return True
        return False

    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", equip)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    t.mirror._fight()
    row = t.events[0]["clash_observations"][0]
    assert [x for x, _ in probes] == ([1692.9] if case in ("ready","pending") else [1692.9,720.,882.,1692.9])
    if case not in ("pending", "ready"):
        assert probes[-1][1] == (eb._DIRECT_HEAL if case in ("unreadable","closed") else eb._SELF_HEAL_EGO_KEYWORDS)
    assert bool(row.get("support",{}).get("loaded")) == (case in ("unreadable","closed","ready"))


@pytest.mark.parametrize("case", ["stable", "unready", "changed", "not_loaded", "not_final", "next_turn"])
def test_delayed_f15_heal_is_verified_in_same_turn_before_reassignment(tracked_extreme, monkeypatch, case):
    t, eb = tracked_extreme, tracked_extreme.eb
    t.mirror.floor = 14 if case=="not_final" else 15
    t.mirror.expert_advisor.archetype, t.mirror.expert_advisor.secondary_archetype = "charge", "tremor"
    follow = case=="next_turn"
    phases = iter(["select"] * (3 if follow else 1) + ["victory"])
    slots = [dict(col_idx=i,cx=x,owner_portrait_cx=x,is_portrait=True,ribbon_x=x+56)
             for i,x in enumerate((720.1,882.2,1044.4,1206.5,1368.6,1530.8,1692.9))]
    confirmed = object()
    checks=[]
    monkeypatch.setattr(eb,"_scale",lambda:1.)
    monkeypatch.setattr(eb,"_detect_screen_phase",lambda *a,**kw:next(phases,"victory"))
    markers=iter(["8","8","9"])
    monkeypatch.setattr(eb,"_read_wave_turn",lambda *a:("2/3",next(markers)))
    calls=[]
    if follow:
        import numpy as np

        portraits=np.random.default_rng(8).integers(0,255,(7,69,68),dtype=np.uint8)
        def samples(frame,cols):
            order=[0,1,2,3,4,5,6] if len(calls)==0 else [0,1,2,4,3,5,6]
            return {c["cx"]:portraits[i] for c,i in zip(cols,order)}
        monkeypatch.setattr(eb, "_portrait_samples", samples)
    monkeypatch.setattr(eb,"count_fielded_portraits",lambda _:7)
    monkeypatch.setattr(eb,"detect_battle_columns_bgr",lambda *_:slots)
    monkeypatch.setattr(eb,"read_column_vitals_bgr",lambda f,c,*a:(39 if c["col_idx"]==1 else 291,45))
    monkeypatch.setattr(eb,"_classify_ribbon_at_cx_bgr",lambda *a,**kw:"favorable")
    monkeypatch.setattr(eb,"plan_post_p_board",lambda *a,**kw:dict(actions=[dict(slot_idx=4,action="use_heal_ego")]))
    monkeypatch.setattr(eb,"_try_verified_toggle",lambda *_:False)
    monkeypatch.setattr(eb.auto,"find_element",lambda *a,**kw:None,raising=False)
    monkeypatch.setattr(eb.auto,"mouse_click",lambda *_:None,raising=False)
    def equip(x,*args,diag_out,**kw):
        calls.append(x)
        if len(calls)>1:
            diag_out.update(target_x=1258, confirmed=False, selected_title="液囊")
            return False
        assert x==1368.6
        diag_out.update(wheel_open=True, wheel_txts=["表象放射器","液囊","空洞"])
        diag_out.update(target_x=1258, confirmed=case!="not_loaded", selected_title="液囊")
        if diag_out.get("keep_heal_board") and case!="not_loaded":
            diag_out["heal_board"]=confirmed
        return case!="not_loaded"

    def recheck(image, pos, mark, check):
        assert image is confirmed and pos==1368.6 and mark==("2/3","8")
        checks.append(True)
        return {"stable":"ready", "changed":"changed"}.get(case, "chain")

    monkeypatch.setattr(eb,"_equip_ego_on_slot",equip)
    monkeypatch.setattr(eb,"_ORIG_EQUIP_EGO_ON_SLOT",equip)
    monkeypatch.setattr(eb,"_ensure_ego_slot_chained",lambda *a,**kw:True)
    monkeypatch.setattr(eb,"_manual_chain_ready",lambda *a:False)
    monkeypatch.setattr(eb,"_recheck_heal",recheck)
    monkeypatch.setattr(eb,"_submission_state",lambda *a,**kw:"departed")
    monkeypatch.setattr(eb,"_submit_battle_turn",t.original_submit)
    t.mirror._fight()
    row=t.events[0]["clash_observations"][0]
    assert len(checks)==int(case not in ("not_final","not_loaded"))
    if follow:
        # Same turn is rebuilt without a second heal. On T9, the portrait moved to slot 4.
        assert calls == [1368.6, 1206.5]
        assert row["support"]["recheck"]=="chain" and row["key"] is False
        return
    assert t.actions.count("return")==int(case=="stable")
    assert row["support"]["retained"]==row["departed"]==(case=="stable")
    assert row["support"].get("recheck") == {"stable":"ready", "changed":"changed", "unready":"chain"}.get(case)
    assert json.dumps(t.events)


@pytest.mark.parametrize("case", [
    "rescue", "healthy", "new_face", "ambiguous", "new_wave", "red", "normal", "other_floor",
    "group_loaded", "group_pending", "lost_marker", "late_failure", "no_submit",
])
def test_noir_wheel_order_w3_t24_keeps_group_first_and_follows_healthy_scissors(monkeypatch, tracked_extreme, case):
    import numpy as np

    eb = tracked_extreme.eb
    phases = iter(["select", "select", "victory"])
    advisor = SimpleNamespace(archetype="charge" if case != "red" else "bleed", secondary_archetype="tremor")
    xs = (720., 882., 1369., 1531.)
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x+56) for i, x in enumerate(xs)]
    faces = np.random.default_rng(24).integers(0, 255, (5, 69, 68), dtype=np.uint8)
    probes = []
    turns = []

    def marker(*args):
        turns.append(1)
        if len(turns) == 1:
            return "2/3" if case=="new_wave" else "3/3", "23"
        return "3/3", "" if case=="lost_marker" else "24"

    def portraits(*args):
        order = [0,1,2,3] if len(turns)==1 else [2,0,1,3]
        if len(turns) == 2 and case in ("new_face", "ambiguous"):
            order[1] = 4 if case == "new_face" else 1
        return dict(zip(xs, faces[order]))

    def scan(x, *args, preferred_keywords, diag_out, **kw):
        n = len(turns)
        probes.append((n, x, diag_out.get("personal_lantern")))
        diag_out.update(wheel_open=True, wheel_txts=[])
        if x == (720. if n==1 else 882.):
            diag_out["wheel_txts"] = ["我出剪刀，你呢？", "玫瑰猎人"]
        if x == (1369. if n==1 else 720.):
            diag_out["wheel_txts"] = ["障眼把戏", "提灯"]
            if diag_out.get("personal_lantern"):
                assert preferred_keywords == eb._DIRECT_HEAL
                if case != "late_failure":
                    diag_out.update(target_x=1200, selected_title="提灯", confirmed=True)
                    return True
        if n == 2 and x == 1369. and case.startswith("group_"):
            diag_out.update(target_x=1200, selected_title="液囊", confirmed=case=="group_loaded")
            return case == "group_loaded"
        return False

    def vitals(frame, col, *args):
        hp = [347, 290, 100, 46] if len(turns)==1 else [145, 347, 194, 62]
        if case == "normal":
            hp = [300, 300, 300, 300]
        elif len(turns) == 2 and case == "healthy":
            hp[0] = 233
        return hp[col["col_idx"]], 45

    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", marker)
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: slots)
    monkeypatch.setattr(eb, "_portrait_samples", portraits)
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda _: 4)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", vitals)
    monkeypatch.setattr(eb, "plan_post_p_board", lambda *a, **kw: {"actions":[dict(slot_idx=0, action="use_heal_ego")]})
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *_: False)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_equip_ego_on_slot", scan)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", scan)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *a: None, raising=False)
    monkeypatch.setattr(eb.auto, "find_element", lambda *a, **k: None, raising=False)
    def submit(scale, turn_log, **kw):
        if case != "no_submit":
            turn_log.update(submit_key_attempted=True, support_badge=True)
        return True

    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    budget = eb.BattleTimeBudget(eb.time.time())
    result = eb.run_extreme_battle(14 if case == "other_floor" else 15, advisor=advisor, turn_budget=budget)
    actual = [x for n, x, _ in probes if n == 2]
    row = budget.clash_observations[-1]
    if case in ("rescue", "late_failure", "no_submit"):
        assert actual == [1369., 1531., 720.]
        assert probes[-1][-1] is True and row["personal_lantern_probe"]
        assert result.proactive_heals == int(case == "rescue")
        if case != "late_failure":
            assert row["support"]["loaded"] and row["support"]["title"] == "提灯"
            assert result.turn_logs[-1]["heal_submitted"] == (case == "rescue")
    elif case.startswith("group_"):
        assert actual == [1369.]
        assert result.proactive_heals == int(case=="group_loaded")
    elif case == "healthy":
        assert actual == [720., 1369., 1531.]
    elif case in ("new_face", "ambiguous"):
        assert 882. in actual and (2,720.,True) in probes
    else:
        assert actual == list(xs)
        assert not row.get("personal_lantern_probe")
    assert bool(row.get("conditional_heal_skipped")) == (case in (
        "rescue", "late_failure", "no_submit", "group_pending", "group_loaded", "healthy"))


@pytest.mark.parametrize("case", ["kept", "dark", "no_key", "unreadable", "lower", "other", "no_evidence", "no_recorder"])
def test_noir_clash_assignment_checks_real_submit_after_load(tracked_extreme, monkeypatch, case):
    import numpy as np

    eb = tracked_extreme.eb
    marks, links, submits, saved = [], [], [], []
    frames = (np.zeros((48,64,3),np.uint8), np.ones((48,64,3),np.uint8))
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x+45.)
             for i, x in enumerate((720.1,882.2,1044.4,1206.5,1368.6,1530.8,1692.9))]
    advisor = SimpleNamespace(archetype="bleed" if case=="other" else "charge", secondary_archetype="tremor",
                              record_stage=lambda stage,meta,screenshot: saved.append((stage,meta)))
    phases = iter(["select", "victory"])
    target = 1044.4

    def equip(x, *args, diag_out, **kwargs):
        marks.append(x)
        diag_out.update(confirmed=True, target_x=942, selected_title="障眼把戏")
        if diag_out.get("keep_clash_frames") and case!="no_evidence":
            diag_out["clash_frames"] = frames
        return True

    def verify(pair, marker, x, ribbon):
        assert pair is frames and marker==("2/3","12") and x==target and ribbon==target+45.
        return case in ("kept","no_key")

    def label(*args, col_x_1440, **kw):
        if col_x_1440 != target:
            return "favorable"
        if not marks:
            return "绝对劣势"
        return "unknown" if case in ("unreadable","no_recorder") else "favorable"

    def submit(*a, turn_log, preserve_manual_chain, **kw):
        submits.append(preserve_manual_chain)
        sent = case not in ("no_key","unreadable","no_recorder")
        turn_log["submit_key_attempted"] = sent
        return sent

    monkeypatch.setattr(eb, "_scale", lambda:1.)
    monkeypatch.setattr(eb, "cfg", SimpleNamespace(experimental_record_keyframes=case!="no_recorder"))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a,**kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("2/3","12"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *a: slots)
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *a: False)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", label)
    monkeypatch.setattr(eb, "_recover_unreadable_clash", lambda *a: None)
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *a: (202,45))
    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", equip)
    monkeypatch.setattr(eb, "_intact_clash_link", verify)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda x,*a,**kw: links.append(x) or True)
    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    budget = eb.BattleTimeBudget(eb.time.time())
    eb.run_extreme_battle(14 if case=="lower" else 15, advisor=advisor,
                          config=eb.ExtremeBattleConfig(enable_post_p_tactics=False), turn_budget=budget)
    row = budget.clash_observations[0]
    card, = row["clash_cards"]
    retained = case in ("kept","no_key")
    assert marks == [target] and submits == [True] and links == ([] if retained else [target])
    assert card.get("kept_link",False) is retained
    assert row["departed"] is (case not in ("no_key","unreadable","no_recorder"))
    captures = [name for name, meta in saved if name.startswith("battle_clash_")]
    assert captures == (["battle_clash_loaded_f15","battle_clash_recheck_f15"]
                        if case in ("no_key","unreadable") else [])
    json.dumps(row)


def test_noir_clash_link_review_requires_original_and_departure():
    card = dict(kept_link=True, loaded=True, recheck="favorable", defense_requested=False)
    first = dict(marker=[2,3,12],attempt=0,slots=7,bad=1,key=True,departed=True,clash_cards=[card])
    rows = [first, first, dict(first, marker=None), dict(first, marker=[2,3,13],key=False),
            dict(first,marker=[2,3,14],departed=False)]
    for turn, change in enumerate([dict(kept_link=False), dict(recheck=None), dict(loaded=False),
                                   dict(alternative_loaded=True), dict(defense_requested=True)], 15):
        rows.append(dict(first,marker=[2,3,turn],clash_cards=[dict(card,**change)]))
    event = dict(floor=15, clash_observations=rows)
    result = report.analyze(dict(mode="endless_15f", battle_events=[event,dict(event,floor=14)]),[])
    counts = result["high_floor_clashes"]
    assert counts["link_checks"]==7 and counts["links_kept"]==6 and counts["kept_departed"]==1
    assert any("保留原连线 6/7" in text and "选牌 1 次" in text for text in result["review"])


@pytest.mark.parametrize("key,leave", [(True, True), (True, False), (False, False)])
def test_high_floor_rebuild_preserves_first_submission_result(tracked_extreme, monkeypatch, key, leave):
    eb = tracked_extreme.eb
    phases = iter(["select", "select", "victory"])
    slot = dict(col_idx=0, cx=1368.6, owner_portrait_cx=1368.6, is_portrait=True, ribbon_x=1424.6)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_: ("1/3", "5"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: [slot])
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (314, 45))
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_manual_chain_ready", lambda *a: key)
    calls = []

    def submit(*args, turn_log, **kw):
        calls.append(kw["same_turn_streak"])
        turn_log["submit_key_attempted"] = True
        return len(calls) == 2 and leave

    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    budget = cycle.BattleTimeBudget(tracked_extreme.clock.time())
    result = eb.run_extreme_battle(13, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False), turn_budget=budget)
    assert len(calls) == 1 + int(key)
    assert result.turn_logs[-1]["retry_assignment"] and result.turn_logs[-1]["submit_departed"] is leave
    assert budget.advances == 0 and budget.restarts == 0
    [row] = budget.clash_observations
    assert row["key"] and not row["departed"]
    assert row["reassignments"] == [dict(key=key, departed=leave)]


@pytest.mark.parametrize("case", ["verified", "no_pair", "changed", "missing", "refused", "other_team",
                                   "lower_floor", "one_bad", "ordinary", "already_pressed", "unconfirmed"])
def test_green_forest_guard_after_fire_match_preview(tracked_extreme, monkeypatch, case):
    """F15 T1 had four hopeless slots, slot two reserved and HP 355 -> 233 on T2."""
    import numpy as np

    eb = tracked_extreme.eb
    xs = (720.1, 882.2, 1044.4, 1206.5, 1368.6, 1530.8, 1692.9)
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True,
                  ribbon_x=eb._perspective_ribbon_x_1440(x)) for i, x in enumerate(xs)]
    advisor = SimpleNamespace(archetype="bleed" if case == "other_team" else "charge", secondary_archetype="tremor")
    target, base = xs[1], np.zeros((48, 64, 3), np.uint8)
    probes, checks, clicks, submitted = [], [], [], []
    phases = iter(["select", "victory"])

    def equip(x, *args, diag_out, **kwargs):
        probes.append(x)
        if x != target:
            return False
        diag_out.update(confirmed=False, wheel_open=True, selected_title="第四根火柴之焰", target_x=1258,
                        preview_check="pressed" if case == "already_pressed" else "target_or_risk",
                        preview_block="changed_card" if case == "changed" else "no_candidate")
        if case not in ("missing", "unconfirmed"):
            diag_out["dismissed_clash"] = base
        if case == "unconfirmed":
            diag_out.pop("preview_check")
        return False

    def recheck(before, marker, x, ribbon):
        assert before is base and marker == ("1/3", "1") and x == target
        checks.append(x)
        return case != "no_pair"

    def label(*args, col_x_1440, **kw):
        if col_x_1440 == target:
            return "劣势" if case == "ordinary" else "绝对劣势"
        if col_x_1440 in xs[:4] and case != "one_bad":
            return "绝对劣势" if not kw.get("strict") else "favorable"
        return "favorable"

    def submit(*a, turn_log, preserve_manual_chain, **kw):
        submitted.append(preserve_manual_chain)
        turn_log["submit_key_attempted"] = True
        return True

    monkeypatch.setattr(eb, "_scale", lambda: 1.)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/3", "1"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *a: slots)
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *a: False)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", label)
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *a: (355, 45))
    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", equip)
    monkeypatch.setattr(eb, "_recheck_dismissed_clash", recheck, raising=False)
    monkeypatch.setattr(eb.auto, "check_stop", lambda: None, raising=False)
    monkeypatch.setattr(eb.auto, "mouse_click_settled",
                        lambda *xy: clicks.append(xy) or case != "refused", raising=False)
    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    budget = eb.BattleTimeBudget(eb.time.time())
    result = eb.run_extreme_battle(14 if case == "lower_floor" else 15, advisor=advisor,
                                   config=eb.ExtremeBattleConfig(enable_post_p_tactics=False), turn_budget=budget)
    assert probes.count(target) == 1 and submitted == [True] and result.ego_overrides == 0
    log = result.turn_logs[0]
    row = budget.clash_observations[0]
    card, = row["clash_cards"]
    eligible = case in ("verified", "one_bad", "no_pair", "refused")
    guard = case in ("verified", "one_bad")
    assert checks == ([target] if eligible else [])
    assert clicks == ([(882, 1305)] if guard or case == "refused" else [])
    assert log["defense_fallbacks"] == ([target] if guard else [])
    assert target in log["reserved_portraits"] and log["unmitigated_bad_clashes"] == []
    assert not row.get("ego_rechecks") and card["loaded"] is False and row["departed"] is True
    assert card.get("defense_requested", False) is guard
    assert not card.get("recheck")
    json.dumps(row)


@pytest.mark.parametrize("case", [
    "recover", "cool", "no_detail", "weak", "not_red", "ordinary", "badge", "staggered", "wrong_row",
    "fewer", "fallback", "red_team", "other_floor", "no_wave", "missing_post", "upper_bad", "rejected_input", "lost_restore", "no_change",
])
def test_noir_last_floor_checks_red_lower_banner_before_giving_up_on_the_slot(tracked_extreme, monkeypatch, case):
    """F15 W1 T5. The sixth portrait's upper neighbour had 133 red pixels and masked the actual lower label."""
    import numpy as np

    eb = tracked_extreme.eb
    xs = (720.1, 882.2, 1044.4, 1206.5, 1368.6, 1530.8, 1692.9)
    index, x = 5, xs[5]
    board = np.zeros((1440, 2560, 3), np.uint8)
    if case != "no_detail":
        board[1011:1040, 1444:1481:2] = 51
    board[1128:1170, 1488:1546:4] = 220
    if case != "cool":
        board[1176:1201, 1547:1580] = (0, 0, 222)
    slots = [dict(col_idx=i, cx=cx, ribbon_x=round(eb._perspective_ribbon_x_1440(cx), 1),
                  owner_portrait_cx=cx, is_portrait=True) for i, cx in enumerate(xs)]
    if case == "fallback":
        slots[0]["bar_adjusted"] = True
    presses, reads, keys, wheels = [], [], [], []
    phases = iter(["select", "victory"])
    marker = ("", "5") if case == "no_wave" else ("1/2", "5")
    floor = 14 if case == "other_floor" else 15
    advisor = SimpleNamespace(archetype="bleed" if case == "red_team" else "charge", secondary_archetype="tremor")

    def forecast(img, *, col_x_1440, ribbon_cx_1440, strict=False, expected_row=None, **kw):
        if col_x_1440 != x or not strict:
            return "favorable"
        reads.append((ribbon_cx_1440, expected_row))
        if expected_row == 1:
            return "绝对劣势" if case in ("upper_bad", "lost_restore") else "favorable"
        return {"weak": "unknown", "not_red": "favorable", "ordinary": "劣势"}.get(case, "绝对劣势")

    def pressed(px, py):
        presses.append((px, py))
        return case != "rejected_input"

    def capture(**kw):
        if (presses and case == "missing_post") or (len(presses) > 1 and case == "lost_restore"):
            return None
        return board.copy()

    def submit(*a, turn_log, **kw):
        keys.append("enter")
        turn_log["submit_key_attempted"] = True
        return True

    def row(f, a, *_a, **kw):
        return "lust", "pride", (a == x and (case == "wrong_row" or (len(presses) == 1 and case != "no_change")))

    monkeypatch.setattr(eb, "_safe_color_screenshot", capture)
    monkeypatch.setattr(eb, "_scale", lambda: 1.)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: marker)
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *a: slots)
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda *a: 6 if case == "fewer" else 7)
    monkeypatch.setattr(eb, "_fielded_bar", lambda *a: (7, 7))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *a: (1854, 1137))
    monkeypatch.setattr(eb, "_loaded_chain_gear", lambda f: (1854, 1137))
    monkeypatch.setattr(eb, "_portrait_samples", lambda f, c: {x: f})
    monkeypatch.setattr(eb, "_portrait_moves", lambda a, b: {x: x} if a else {})
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", forecast)
    monkeypatch.setattr(eb, "classify_column_sins_bgr", row)
    monkeypatch.setattr(eb, "_bright_upper_skill", lambda f, a, *args: row(f, a)[2])
    monkeypatch.setattr(eb.receipts, "ego_badge", lambda f, a, *args: a == x and case == "badge")
    monkeypatch.setattr(eb.receipts, "staggered", lambda f, a, *args: a == x and case == "staggered")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *a: (355, 45))
    monkeypatch.setattr(eb, "_equip_ego_on_slot", lambda *a, **kw: wheels.append(a[0]) or False)
    monkeypatch.setattr(eb.auto, "check_stop", lambda: None, raising=False)
    monkeypatch.setattr(eb.auto, "mouse_click", pressed, raising=False)
    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    budget = eb.BattleTimeBudget(eb.time.time())
    result = eb.run_extreme_battle(floor, advisor=advisor,
                                   config=eb.ExtremeBattleConfig(enable_post_p_tactics=False), turn_budget=budget)
    assert keys == ["enter"] and result.ego_overrides == 0
    assert result.resonance_toggles == int(case == "recover")
    assert result.turn_logs[0]["toggled_slots"] == ([x] if case == "recover" else [])
    if case in {"recover", "missing_post", "upper_bad", "rejected_input", "lost_restore", "no_change"}:
        obs, = budget.clash_observations
        assert obs["hopeless"] == 1 and obs["switched"] == int(case == "recover")
        assert obs["upper_switches"][0]["slot"] == index + 1
        # When the restored lower skill still reads hopeless, keep the normal single guard request.
        expected = [(1462, 1025)]
        if case in {"upper_bad", "lost_restore"}:
            expected.append((1517, 1189))
        if case in {"upper_bad", "no_change"}:
            expected.append((1531, 1305))
        assert presses == expected
        assert wheels == ([x] if case in {"upper_bad", "no_change"} else [])
        assert (x in result.turn_logs[0]["reserved_portraits"]) is (
            case in {"missing_post", "rejected_input", "lost_restore"})
        assert obs["lower_warnings"] == [6]
        if case == "recover":
            assert reads == [(1564.2, 0)]*2 + [(1527, 1)]*2
        json.dumps(obs)
    else:
        assert not presses
        if case not in ("weak", "not_red", "ordinary"):
            assert not reads


@pytest.mark.parametrize("kind", ["farm", "event", "clock", "roster"])
def test_cycle_review_does_not_import_the_coordinator_at_settlement(monkeypatch, tmp_path, kind):
    """A deployment during a long battle must not reload the runner to check a clock."""
    import sys

    monkeypatch.setitem(sys.modules, "scripts.ops.mirror_review", None)
    floor = 5 if kind == "farm" else 15
    a = dict(floor=floor, elapsed_sec=312.8, last_wave_turn=[1, 3, 5], recent_wave_turns=[[1, 3, 5]],
             battle_restarts=0, verified_advances=4, attempt_advances=4, last_restart_from=None,
             deadline_kind=None, deadline_reached=False, last_advance_age_sec=20, stalled=False,
             hard_limit_remaining_sec=1487.2)
    b = dict(a, elapsed_sec=335., last_wave_turn=[2, 3, 8], recent_wave_turns=[[2, 3, 6], [2, 3, 8]],
             hard_limit_remaining_sec=1152.2, verified_advances=1, attempt_advances=1)
    if kind != "farm":
        b.update(after_battle_event=a["last_wave_turn"], event_first_turn=b["recent_wave_turns"][0])
    if kind == "clock":
        b["hard_limit_remaining_sec"] = 1465.
    if kind == "roster":
        b["wave_rosters"] = [dict(attempt=1, wave=2, first_turn=7, last_turn=9, first_visible=7, last_visible=7)]
    summary = dict(mode="farm_hard" if kind == "farm" else "endless_15f", outcome="completed", team=3,
                   elapsed_sec=708, max_floor=floor, battle_events=[a, b], battle_total_time=647.8)
    data = report.review_cycle(tmp_path, summary)
    assert data["battle_samples"] == 2 and data["slowest_battle"]["elapsed_sec"] == 335.
    assert data.get("event_continuations", 0) == int(kind == "event")
    assert json.loads((tmp_path / "cycle_review.json").read_text()) == data
    assert report.review_cycle(tmp_path, summary, reuse=True) == data


@pytest.mark.parametrize("case", ["removed", "retained", "refused", "unclear", "no_frame", "alternative", "plain"])
def test_noir_guard_receipt_does_not_retry_or_train_on_unverified_input(tracked_extreme, monkeypatch, case):
    import numpy as np

    eb = tracked_extreme.eb
    phases = iter(["select", "victory"])
    xs = (720.1, 882.2, 1044.4, 1206.5, 1368.6, 1530.8, 1692.9)
    target = xs[0]
    slots = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x+45.) for i,x in enumerate(xs)]
    advisor = SimpleNamespace(archetype="charge", secondary_archetype="tremor")
    clicks, probes, checks, submits, remembered = [], [], [], [], []
    original, second, after = [np.full((48, 64, 3), i, np.uint8) for i in (1, 2, 3)]

    def equip(x, *a, diag_out, **kw):
        probes.append(x)
        if case == "plain":
            return False
        alt = len(probes) > 1
        diag_out.update(confirmed=True, target_x=1257 if alt else 942, selected_title="太虚幻境" if alt else "覆水难收",
                        clash_alternative=case == "alternative")
        return True

    def guard(before, board, marker, x, check):
        assert marker == ("1/3", "1") and x == target and callable(check)
        assert before is (second if case == "alternative" else original)
        checks.append(x)
        assert board is (None if case == "no_frame" else after)
        return {"alternative": "removed", "no_frame": "unclear"}.get(case, case)

    def current(**kw):
        if clicks:
            return None if case == "no_frame" else after
        return second if len(probes) > 1 else original

    def submit(*args, turn_log, preserve_manual_chain, **kwargs):
        submits.append(preserve_manual_chain)
        turn_log["submit_key_attempted"] = True
        return True

    def label(board, *args, col_x_1440, **kw):
        return "绝对劣势" if col_x_1440 == target and board is not after else "favorable"

    monkeypatch.setattr(eb, "_scale", lambda: 1.)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_safe_color_screenshot", current)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/3", "1"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *a: slots)
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *a: False)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", label)
    monkeypatch.setattr(eb, "_loaded_clash_recheck", lambda *a: "绝对劣势")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *a: (350, 45))
    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", equip)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_guard_receipt", guard, raising=False)
    monkeypatch.setattr(eb.receipts, "ego_badge", lambda *a: False)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *xy: clicks.append(xy) or case not in ("refused", "plain"), raising=False)
    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    monkeypatch.setattr("module.expert.endgame.ClashMemory.observe", lambda self, x, t, a: remembered.append(x))
    budget = eb.BattleTimeBudget(eb.time.time())
    result = eb.run_extreme_battle(15, advisor=advisor, config=eb.ExtremeBattleConfig(enable_post_p_tactics=False),
                                   turn_budget=budget)
    assert clicks == [(720, 1305)] and submits == [True]
    assert probes == [target] * (2 if case == "alternative" else 1)
    row, = budget.clash_observations
    log, = result.turn_logs
    assert row["departed"] is True
    refused = case in ("refused", "plain")
    assert log["defense_fallbacks"] == ([] if refused else [target])
    assert checks == ([] if refused else [target])
    assert log["unmitigated_bad_clashes"] == []
    assert remembered == ([target] if case == "removed" else [])
    assert log["ego_equipped"] == ([] if case in ("removed", "alternative", "plain") else [target])
    if case == "plain":
        assert not row.get("clash_cards") and target in log["reserved_portraits"]
        return
    card, = row["clash_cards"]
    assert card["defense_requested"] is not refused
    assert card["guard_result"] == {"no_frame": "unclear", "alternative": "removed"}.get(case, case)
    assert card.get("badge_gone", False) is (case in ("removed", "alternative"))
    analysis = report.analyze(dict(outcome="completed", battle_events=[
        dict(floor=15, clash_observations=[json.loads(json.dumps(row))])]), [])
    counts = analysis["high_floor_clashes"]
    assert counts["guard_checks"] == 1
    assert counts["guard_removed"] == int(case in ("removed", "alternative"))
    assert counts["guard_refused"] == int(refused)
    assert any("守备" in text and "徽记" in text for text in analysis["review"])


@pytest.mark.parametrize("fault", [
    "ok", "refused", "retained", "unknown", "no_click", "untargeted", "no_load", "good_label",
    "no_disappearance", "legacy", "not_final", "no_marker",
])
def test_guard_receipt_report_excludes_inconsistent_or_legacy_evidence(fault):
    card = dict(loaded=True, recheck="绝对劣势", defense_requested=True, guard_result="removed", badge_gone=True)
    if fault in ("refused", "retained", "unknown"):
        card["guard_result"] = fault
    if fault == "no_click":
        card["defense_requested"] = False
    if fault == "untargeted":
        card.pop("defense_requested")
    if fault == "no_load":
        card["loaded"] = False
    if fault == "good_label":
        card["recheck"] = "favorable"
    if fault == "no_disappearance":
        card.pop("badge_gone")
    if fault == "legacy":
        card.pop("guard_result")
    row = dict(marker=None if fault == "no_marker" else [1, 3, 1], attempt=0, slots=7, bad=4,
               hopeless=4, clash_cards=[card])
    event = dict(floor=14 if fault=="not_final" else 15, clash_observations=[row, dict(row)])
    r = report.analyze(dict(outcome="completed", battle_events=[event]), [])
    counts = r.get("high_floor_clashes", {})
    assert counts.get("guard_checks", 0) == counts.get("guard_removed", 0) == int(fault == "ok")
    assert any("守备" in text and "徽记" in text for text in r["review"]) is (fault == "ok")

@pytest.mark.parametrize("source", ["healing", "morale", "clash", "alternative", "rose"])
@pytest.mark.parametrize("hold", ["unresolved", "unseen", "refused"])
def test_f15_wheel_hold_blocks_remaining_inputs_until_reassignment(tracked_extreme, monkeypatch, source, hold):
    import numpy as np

    eb = tracked_extreme.eb
    advisor = SimpleNamespace(archetype="charge", secondary_archetype="tremor")
    xs = (720.1, 882.2, 1044.4, 1206.5, 1368.6, 1530.8, 1692.9)
    slots = [dict(col_idx=i, cx=x, ribbon_x=x+45, is_portrait=True, owner_portrait_cx=x) for i, x in enumerate(xs)]
    board = np.full((48, 64, 3), 80, np.uint8)
    wheel, recovered = board.copy(), board.copy()
    calls, actions, submits, closes = [], [], [], []
    alt = source == "alternative"
    faces = iter([wheel, recovered, recovered, recovered])

    def grab(**kw):
        if len(calls) <= int(alt):
            return board
        return next(faces, recovered)

    def scan(x, *a, preferred_keywords, diag_out=None, **kw):
        calls.append(x)
        if alt and len(calls) == 1:
            diag_out.update(target_x=942, confirmed=True, selected_title="覆水难收", clash_alternative=True)
            return True
        if diag_out is not None:
            diag_out.update(wheel_hold=hold, confirmed=False, wheel_open=True, wheel_txts=["表象放射器"])
        return False

    def plan(*a, **kw):
        kinds = {"healing": "use_heal_ego", "morale": "use_sp_ego"}
        return {"actions": [dict(slot_idx=1, action=kinds[source]),
                            dict(slot_idx=3, action="toggle_row", target_row=1)] if source in kinds else []}

    def phase(frame, *a, **kw):
        return "victory" if submits else "select"

    def submit(*a, turn_log, **kw):
        submits.append(turn_log["turn"])
        turn_log["submit_key_attempted"] = True
        return True

    monkeypatch.setattr(eb, "_scale", lambda: 1.)
    monkeypatch.setattr(eb, "_safe_color_screenshot", grab)
    monkeypatch.setattr(eb, "_detect_screen_phase", phase)
    monkeypatch.setattr(eb, "_selection_buttons", lambda f, *a: f is recovered)
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (f is wheel, ""))
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda f, *a, **kw: closes.append(f is wheel) or True)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/3", "1"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *a: slots)
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda f, c, s: (65 if source == "healing" else 310, 45))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, col_x_1440, **kw:
                        "绝对劣势" if col_x_1440 in (xs[0], xs[2]) else "favorable")
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *a: actions.append("switch") or False)
    monkeypatch.setattr(eb, "plan_post_p_board", plan)
    monkeypatch.setattr(eb._RoseSign, "observe", lambda *a: (source == "rose", False))
    monkeypatch.setattr(eb, "_equip_ego_on_slot", scan)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", scan)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_loaded_clash_recheck", lambda *a: "绝对劣势")
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *a: actions.append("guard") or True, raising=False)
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: actions.append("assignment") or True)
    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    budget = eb.BattleTimeBudget(eb.time.time())
    result = eb.run_extreme_battle(15, advisor=advisor, turn_budget=budget, config=eb.ExtremeBattleConfig(max_turns=3))
    assert len(calls) == 1 + int(alt) and submits == [2]
    assert closes == ([] if hold == "unresolved" else [True])
    assert actions == (["switch"] if source in ("clash", "alternative") else []) + ["assignment"]
    first, second = result.turn_logs
    assert first["wheel_hold"] == hold and first["submit_key_attempted"] is False
    assert second["retry_assignment"] and not second.get("wheel_hold")
    row, = budget.clash_observations
    assert row["wheel_hold"] == hold and not row["key"] and not row["departed"]
    assert row["reassignments"] == [dict(key=True, departed=True)]
    assert result.outcome == "victory"

@pytest.mark.parametrize("case", ["lost", "still_open", "terminal", "stale_button", "trial", "drawer"])
def test_wheel_hold_observes_a_real_transition_or_the_original_deadline(tracked_extreme, monkeypatch, case):
    import numpy as np

    from module.expert import screen_state as ss

    t = tracked_extreme
    eb = t.eb
    board = np.full((48, 64, 3), 10, np.uint8)
    obstructed = board.copy()
    now = [0.]
    presses = []
    xs = [720.1, 882.2, 1044.4, 1206.5, 1368.6, 1530.8, 1692.9]
    columns = [dict(col_idx=i, cx=x, ribbon_x=x+45, is_portrait=True, owner_portrait_cx=x)
               for i, x in enumerate(xs)]

    def blocked(x, *a, diag_out, **kw):
        presses.append(x)
        diag_out["wheel_hold"] = "unresolved"
        return False

    def advance(seconds):
        now[0] += max(.01, seconds)

    monkeypatch.setattr(t.clock, "monotonic", lambda: now[0])
    monkeypatch.setattr(t.clock, "sleep", advance)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw:
                        (None if case == "lost" else obstructed) if presses else board)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw:
                        "victory" if presses and case == "terminal" else "select")
    monkeypatch.setattr(eb, "_selection_buttons", lambda f, s: case in ("drawer", "trial"))
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: f is obstructed and case == "trial")
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (f is obstructed and case == "drawer", ""))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (f is obstructed and case == "still_open", ""))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/3", "1"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *a: columns)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, col_x_1440, **kw:
                        "绝对劣势" if col_x_1440 == xs[0] else "favorable")
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *a: False)
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *a: (305, 45))
    monkeypatch.setattr(eb, "_equip_ego_on_slot", blocked)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", blocked)
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: pytest.fail("stale board"))
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda *a, **kw: pytest.fail("second close budget"))
    result = eb.run_extreme_battle(15, config=eb.ExtremeBattleConfig(
        enable_post_p_tactics=False, turn_poll_interval_sec=.2, turn_poll_timeout_sec=1., max_turns=3))
    assert result.outcome == ("victory" if case == "terminal" else "timeout")
    assert t.actions == ["p"] and presses == [xs[0]]
    assert len(result.turn_logs) == 1 and result.turn_logs[0]["submit_key_attempted"] is False
    assert now[0] < 2.1
