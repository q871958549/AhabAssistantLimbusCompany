"""One battle can have a controller result and a later roster observation."""

import json
from datetime import datetime

import pytest

from module.expert.battle_telemetry import iter_battles
from module.expert.mirror_advisor import MirrorExpertAdvisor
from module.expert.telemetry_benchmark import collect_benchmark_metrics
from scripts.ops.mirror_report import analyze
from scripts.ops.mirror_state import write_json
from scripts.ops.mirror_validation import compare
from scripts.ops.run_mirror_cycle import _summarize_telemetry_slice

CONTROL = dict(
    source="extreme_battle", floor=5, archetype="poise", pack="A", ts="2026-12-13T18:12:14",
    turns=17, ego_overrides=2, proactive_heals=1, outcome="defeat", casualties=1,
)
POST = dict(
    source="extreme_battle_post", floor=5, archetype="poise", pack="A", ts="2026-12-13T18:12:19",
    elapsed_sec=985.05, pre_alive=12, post_alive=None, casualties=0, used_extreme_battle=True, outcome="victory",
)


def _lines(*records):
    return [json.dumps(r) + "\n" for r in records]


def _advisor(tmp_path):
    adv = MirrorExpertAdvisor(archetype="poise", hard_mode=True, memory_path=tmp_path / "memory.json")
    adv.current_pack_name = "A"
    adv.health_gate.reset_floor(5)
    return adv


@pytest.mark.parametrize("before,after,loss", [(12, None, None), (None, 12, None), (12, 12, 0), (12, 10, 2)])
def test_slow_fight_keeps_missing_roster_distinct_from_zero(tmp_path, before, after, loss):
    wd = _advisor(tmp_path).watchdog
    event = wd.audit_battle_outcome(floor=3, pre_alive=before, post_alive=after, pack_name="落泪者们",
                                    elapsed_sec=343.25, trial_ledger={})
    assert event["details"]["casualties"] == loss
    assert event["kind"] == ("battle_casualty" if loss else "battle_slow")
    saved, = (tmp_path / "anomalies").glob("postmortem*.json")
    assert json.loads(saved.read_text())["details"]["casualties"] == loss
    assert wd.reflect_on_anomaly(event=event, used_extreme_battle=False)["casualties"] == loss
    assert bool(wd.memory.get("needs_shop_revive")) == bool(loss)


def test_hidden_roster_does_not_prove_legacy_victory(tmp_path):
    unknown = dict(source="legacy_battle", pre_alive=12, post_alive=None, casualties=0, outcome="victory")
    raw = _lines(unknown, dict(unknown, outcome="defeat"), dict(unknown, post_alive=12))
    records = list(iter_battles(raw))
    assert [(r["outcome"], r["casualties"]) for r in records] == [
        ("unknown", None), ("defeat", None), ("victory", 0),
    ]
    path = tmp_path / "telemetry.jsonl"
    path.write_text("".join(raw))
    stats = _advisor(tmp_path).watchdog.analyze_telemetry_log(path)
    assert stats["total_battles"] == 3 and stats["casualty_samples"] == 1 and stats["defeats"] == 1
    assert path.read_text() == "".join(raw)


@pytest.mark.parametrize("case", [
    "match", "missing", "duplicate", "time", "wrong_total", "wrong_max", "wrong_average", "controller",
    "missing_post", "bad_read", "outside_window", "mixed_floors", "already_recorded",
])
def test_legacy_rosters_require_complete_fight_evidence(tmp_path, case):
    run, log = tmp_path / "farm_1", tmp_path / "telemetry.jsonl"
    start = datetime(2026, 12, 13, 6, 40).timestamp()
    window = dict(start=start - 1, end=start + 150, renderer="Direct3D 12")
    stats = dict(battles_count=2, avg_battle_sec=55, max_battle_sec=60, extreme_battles_count=0)
    summary = dict(outcome="timeout", mode="farm_hard", team=1, max_floor=1, telemetry=stats,
                   elapsed_sec=140, battle_total_time=110.01)
    rows = [dict(source="legacy_battle", floor=1, ts="2026-12-13T06:41:01", elapsed_sec=60, post_alive=12),
            dict(source="legacy_battle", floor=1, ts="2026-12-13T06:42:02", elapsed_sec=50, post_alive=None)]
    if case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows.append(rows[-1])
    elif case == "time":
        rows[0]["ts"] = "2026-12-13T06:39:59"
    elif case == "wrong_total":
        summary["battle_total_time"] = 110.5
    elif case == "wrong_max":
        stats["max_battle_sec"] = 80
    elif case == "wrong_average":
        stats["avg_battle_sec"] = 50
    elif case == "controller":
        rows[0]["source"] = "extreme_battle"
    elif case == "missing_post":
        del rows[1]["post_alive"]
    elif case == "bad_read":
        rows[1]["post_alive"] = 18
    elif case == "outside_window":
        window["end"] = start + 135
    elif case == "mixed_floors":
        rows[0]["floor"] = 2
    elif case == "already_recorded":
        stats.update(roster_samples=2, roster_reads=2)
    write_json(run / "last_progress.json", dict(started_at=start))
    write_json(run / "cycle_summary.json", summary)
    original = (run / "cycle_summary.json").read_bytes()
    log.write_text("".join(_lines(*rows)))
    group, = compare(tmp_path, [window], history_path=log)
    assert group["post_battle_roster_read_pct"] == {"match": 50, "already_recorded": 100}.get(case)
    assert ("recovered_rosters" in group) == (case == "match")
    assert (run / "cycle_summary.json").read_bytes() == original


@pytest.mark.parametrize("outcome", ["defeat", "timeout", "max_turns", "stalled", "hopeless_abort", "victory"])
def test_old_map_observation_never_overrides_controller(outcome):
    (rec,) = iter_battles(_lines(dict(CONTROL, outcome=outcome), POST))
    assert rec["outcome"] == outcome and rec["elapsed_sec"] == 985.05
    assert rec["ego_overrides"] == 2 and rec["casualties"] is None


@pytest.mark.parametrize("patch", [
    dict(floor=6), dict(archetype="bleed"), dict(pack="B"), dict(ts="bad"),
    dict(ts="2026-12-13T18:12:13"), dict(ts="2026-12-13T22:12:19"),
    dict(used_extreme_battle=False), dict(battle_id="different"),
])
def test_unrelated_observations_are_not_joined(patch):
    assert list(iter_battles(_lines(CONTROL, POST | patch))) == [CONTROL, POST | patch]


def test_interruption_and_bad_rows_do_not_shift_subsequent_pairs():
    a = dict(CONTROL, battle_id="1")
    b = dict(POST, battle_id="2")
    assert list(iter_battles(_lines(a, b))) == [a, b]
    assert list(iter_battles(_lines(CONTROL) + ["truncated"] + _lines(POST))) == [CONTROL, POST]
    assert list(iter_battles(_lines(CONTROL))) == [CONTROL]


def test_companion_record_preserves_loss_and_trains_only_once(tmp_path, monkeypatch):
    adv = _advisor(tmp_path)
    calls = []
    monkeypatch.setattr(adv.watchdog, "learn_from_battle_telemetry", calls.append)
    adv.on_extreme_battle_finished(floor=5, summary=CONTROL)
    adv.on_battle_finished(floor=5, pre_alive=12, post_alive=None, elapsed_sec=985.05,
                           used_extreme_battle=True, async_coach=False)
    path = tmp_path / "telemetry" / "battle_telemetry.jsonl"
    raw = [json.loads(line) for line in path.read_text().splitlines()]
    assert raw[0]["battle_id"] == raw[1]["battle_id"] and len(calls) == 1
    assert raw[1]["outcome"] == "defeat" and raw[1]["casualties"] is None
    assert adv.health_gate.battles_count == 1
    (battle,) = iter_battles(path.read_text().splitlines())
    assert battle["outcome"] == "defeat"
    adv.on_battle_finished(floor=5, pre_alive=12, post_alive=None, elapsed_sec=9, async_coach=False)
    assert calls[-1]["outcome"] == "unknown" and calls[-1]["battle_id"] != raw[0]["battle_id"]


def test_new_casualty_evidence_keeps_prior_healing_and_counts_once(tmp_path, monkeypatch):
    adv = _advisor(tmp_path)
    calls = []
    monkeypatch.setattr(adv.watchdog, "learn_from_battle_telemetry", calls.append)
    adv.on_extreme_battle_finished(floor=5, summary=dict(CONTROL, outcome="victory"))
    adv.on_battle_finished(floor=5, pre_alive=12, post_alive=10, elapsed_sec=55.0,
                           used_extreme_battle=True, async_coach=False)
    assert calls[-1]["casualties"] == 2 and calls[-1]["proactive_heals"] == 1
    assert adv.health_gate.battles_count == 1 and adv.health_gate.casualties == 2


def test_run_review_benchmark_and_training_agree_without_rewriting_history(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    earlier = _lines(dict(source="legacy_battle", floor=1, elapsed_sec=30, post_alive=11, casualties=1))[0]
    raw = earlier + "".join(_lines(CONTROL, POST))
    path.write_text(raw)
    metrics = _summarize_telemetry_slice(path, len(earlier.encode()))
    assert metrics["defeats"] == metrics["battles_count"] == metrics["extreme_battles_count"] == 1
    assert metrics["ego_overrides"] == 2 and metrics["avg_battle_sec"] == 985.05
    assert metrics["roster_samples"] == 1 and metrics["roster_reads"] == metrics["casualty_samples"] == 0
    report = analyze({"telemetry": metrics}, [])
    assert report["battle_observations"]["defeats"] == 1
    assert any("战败" in note for note in report["review"])
    bench = collect_benchmark_metrics(tmp_path, path)
    assert bench.floor_stats[5]["battles"] == 1 and bench.avg_ego_overrides == 1
    stats = _advisor(tmp_path).watchdog.analyze_telemetry_log(path)
    assert stats["total_battles"] == 2 and stats["defeats"] == 1
    assert stats["total_casualties"] == 1 and stats["total_proactive_heals"] == 1
    assert path.read_text() == raw


def test_incomplete_controller_duration_is_not_measured_as_zero(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    path.write_text("".join(_lines(CONTROL, POST, CONTROL)))
    stats = _advisor(tmp_path).watchdog.analyze_telemetry_log(path)
    assert stats["total_battles"] == 2 and stats["avg_elapsed_sec"] == 985.05


def test_roster_readability_excludes_unsampled_runs(tmp_path):
    windows = [dict(start=100, end=300, renderer="Direct3D 11")]
    for i, telemetry in enumerate([{}, dict(roster_samples=3, roster_reads=2), dict(roster_samples=1, roster_reads=0)]):
        root = tmp_path / f"run{i}"
        write_json(root / "last_progress.json", dict(started_at=105))
        write_json(root / "cycle_summary.json", dict(telemetry=telemetry, outcome="timeout", elapsed_sec=20))
    (group,) = compare(tmp_path, windows)
    assert group["post_battle_roster_read_pct"] == 50.0
    assert group["turn_read_pct"] is None


def test_benchmark_distinguishes_guarded_stops_aliases_and_preflight_failures(tmp_path):
    a = tmp_path / "ops" / "run_1"
    b = tmp_path / "loop" / "run_1"
    write_json(a / "cycle_summary.json", dict(outcome="completed", modules_before=16, modules_after=11))
    write_json(b / "cycle_summary.json", dict(outcome="lobby_ocr_failed", health_gate=dict(status="warning")))
    write_json(b / "handoff_packet.json", dict(outcome="completed"))
    write_json(tmp_path / "latest_handoff_packet.json", dict(outcome="completed"))
    write_json(tmp_path / "current/cycle_summary.json", dict(outcome="running"))
    write_json(tmp_path / "low/cycle_summary.json", dict(outcome="stopped_low_modules"))
    write_json(tmp_path / "other/cycle_summary.json", dict(outcome="completed", modules_before=11, modules_after=11))
    write_json(tmp_path / "old/handoff_packet.json", dict(outcome="stuck_battle_timeout", health_gate=dict(status="halt")))
    bench = collect_benchmark_metrics(tmp_path, tmp_path / "empty").to_dict()
    assert bench["total_runs"] == 4 and bench["completed_runs"] == 2 and bench["debited_settlements"] == 1
    assert bench["unfinished"] == bench["guarded_stops"] == bench["health_halts"] == 1
    assert bench["stuck_rate"] == 0.5 and bench["lobby_failures"] == 1
