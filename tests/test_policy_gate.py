"""Unit tests for PolicyGate versioning, replay gating, KPI ledger, auto-rollback, and CLI wiring."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from module.expert.local_coach import LocalLLMClient
from module.expert.policy_gate import PolicyGate, compute_run_score
from module.expert.self_audit import load_learned_memory, save_learned_memory
from scripts.ops import policy_gate as policy_gate_cli
from scripts.ops import postmortem as postmortem_cli

ROOT = Path(__file__).resolve().parents[1]


def _write_proposal(path: Path, *, pack_overrides: dict | None = None, trial_overrides: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "diagnosis": "test diagnosis",
        "root_causes": ["cause_1"],
        "pack_danger_overrides": pack_overrides or {},
        "trial_keyword_overrides": trial_overrides or {},
        "notes": ["note_1"],
        "run_id": path.stem,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_run_dir(run_dir: Path, summary: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "cycle_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_dir


def test_apply_pass_creates_snapshot_updates_memory_and_moves_proposal(tmp_path: Path) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    mem = load_learned_memory(mem_path)
    mem["pack_danger_overrides"]["切磋"] = 10.0
    mem["pack_danger_overrides"]["可放松包"] = 30.0
    mem["pack_danger_overrides"]["可降幅包"] = 20.0
    save_learned_memory(mem, mem_path)

    prop_path = _write_proposal(
        tmp_path / "recordings" / "proposals" / "20261217_run1.json",
        pack_overrides={"切磋": 24.0, "可放松包": 5.0, "可降幅包": 12.0, "归零负值": -5.0, "布尔": True},
        trial_overrides={"破坏力": 15.0},
    )

    gate = PolicyGate(memory_path=mem_path, replay_runner=lambda: True)
    res = gate.apply(prop_path)

    assert res["accepted"] is True
    assert res["version"] == 2
    assert res["previous_version"] == 1
    assert not prop_path.exists()
    assert (tmp_path / "recordings" / "proposals" / "applied" / prop_path.name).is_file()
    assert (tmp_path / "recordings" / "history" / "v0001.json").is_file()
    assert (tmp_path / "recordings" / "history" / "v0002.json").is_file()

    updated = load_learned_memory(mem_path)
    assert updated["pack_danger_overrides"] == {
        "切磋": 24.0,
        "可放松包": 15.0,  # 30 -> 5 clamped by |delta| <= 15
        "可降幅包": 12.0,  # directly lowered
        "归零负值": 0.0,  # clamped to [0, 60]
    }
    assert updated["trial_keyword_overrides"] == {"破坏力": 15.0}

    status = gate.status()
    assert status["current_version"] == 2
    assert status["previous_version"] == 1
    assert status["accepted_versions"] == [1, 2]
    assert status["pending_proposals"] == []


def test_apply_fail_and_exception_restores_memory_and_marks_rejected(tmp_path: Path) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    mem = load_learned_memory(mem_path)
    mem["pack_danger_overrides"]["血雾包"] = 12.0
    save_learned_memory(mem, mem_path)

    prop1 = _write_proposal(
        tmp_path / "recordings" / "proposals" / "p1.json",
        pack_overrides={"血雾包": 30.0},
    )
    gate_fail = PolicyGate(memory_path=mem_path, replay_runner=lambda _p: {"passed": False, "reason": "boom"})
    res1 = gate_fail.apply(prop1)

    assert res1["accepted"] is False
    assert res1["version"] == 1
    assert not prop1.exists()
    assert (tmp_path / "recordings" / "proposals" / "rejected" / "p1.json").is_file()
    assert load_learned_memory(mem_path)["pack_danger_overrides"] == {"血雾包": 12.0}

    def exploding_runner():
        raise RuntimeError("runner crashed")

    prop2 = _write_proposal(
        tmp_path / "recordings" / "proposals" / "p2.json",
        trial_overrides={"拼点威力": 20.0},
    )
    gate_err = PolicyGate(memory_path=mem_path, replay_runner=exploding_runner)
    res2 = gate_err.apply(prop2)
    assert res2["accepted"] is False
    assert load_learned_memory(mem_path)["trial_keyword_overrides"] == {}
    assert (tmp_path / "recordings" / "proposals" / "rejected" / "p2.json").is_file()


def test_apply_pending_processes_only_top_level_proposals(tmp_path: Path) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    _write_proposal(tmp_path / "recordings" / "proposals" / "001.json", pack_overrides={"甲主题包": 10.0})
    _write_proposal(tmp_path / "recordings" / "proposals" / "002.json", pack_overrides={"乙主题包": 20.0})
    _write_proposal(tmp_path / "recordings" / "proposals" / "applied" / "old.json", pack_overrides={"Old": 5.0})

    calls = {"n": 0}

    def runner():
        calls["n"] += 1
        return calls["n"] == 1

    gate = PolicyGate(memory_path=mem_path, replay_runner=runner)
    summary = gate.apply_pending(force=True)

    assert summary["total"] == 2
    assert summary["applied"] == 1
    assert summary["rejected"] == 1
    assert (tmp_path / "recordings" / "proposals" / "applied" / "001.json").is_file()
    assert (tmp_path / "recordings" / "proposals" / "rejected" / "002.json").is_file()
    assert gate.status()["current_version"] == 2


def test_record_evaluate_keep_and_auto_rollback_same_mode(tmp_path: Path) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    mem = load_learned_memory(mem_path)
    mem["pack_danger_overrides"]["旧包"] = 10.0
    save_learned_memory(mem, mem_path)

    gate = PolicyGate(memory_path=mem_path, replay_runner=lambda: True)

    # Record 2 strong endless_15f runs under baseline v1
    r1 = _write_run_dir(
        tmp_path / "run_v1_a",
        {"mode": "endless_15f", "max_floor": 15, "outcome": "completed", "telemetry": {"casualties": 0}, "elapsed_sec": 900, "net_starlight_est": 300},
    )
    r2 = _write_run_dir(
        tmp_path / "run_v1_b",
        {"mode": "endless_15f", "max_floor": 14, "outcome": "completed", "telemetry": {"casualties": 1}, "elapsed_sec": 950, "net_starlight_est": 250},
    )
    assert gate.record_run(r1)["version"] == 1
    assert gate.record_run(r2)["version"] == 1
    assert gate.record_run({"mode": "endless_15f", "outcome": "stopped_low_modules"})["skipped"] is True

    # Apply proposal -> v2 (new key 35.0 clamped by |delta| <= 15 from 0.0 -> 15.0)
    apply_res = gate.apply({"pack_danger_overrides": {"新包": 35.0}})
    assert apply_res["version"] == 2
    assert load_learned_memory(mem_path)["pack_danger_overrides"] == {"旧包": 10.0, "新包": 15.0}

    # Only 1 run on v2 -> insufficient_runs (no rollback)
    gate.record_run(
        {"mode": "endless_15f", "max_floor": 6, "outcome": "hopeless_settled", "telemetry": {"casualties": 4}, "battle_events": [{"stalled": True}]}
    )
    eval_short = gate.evaluate(min_runs=2)
    assert eval_short["action"] == "keep"
    assert eval_short["reason"] == "insufficient_runs"

    # Different mode (farm_hard) runs on v2 must not trigger rollback against endless_15f v1
    gate.record_run({"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "telemetry": {"casualties": 0}})
    gate.record_run({"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "telemetry": {"casualties": 0}})
    eval_diff_mode = gate.evaluate(min_runs=2, mode="farm_hard")
    assert eval_diff_mode["action"] == "keep"
    assert eval_diff_mode["reason"] == "insufficient_runs"

    # Second poor endless_15f run on v2 -> clearly worse -> auto-rollback to v1
    gate.record_run(
        {"mode": "endless_15f", "max_floor": 5, "outcome": "exception:RuntimeError", "telemetry": {"casualties": 3}, "battle_events": [{"deadline_reached": True}]}
    )
    eval_bad = gate.evaluate(min_runs=2, rollback_margin=10.0, mode="endless_15f")
    assert eval_bad["action"] == "rollback"
    assert eval_bad["rolled_back"] is True
    assert eval_bad["from_version"] == 2
    assert eval_bad["to_version"] == 1
    assert gate.status()["current_version"] == 1
    assert load_learned_memory(mem_path)["pack_danger_overrides"] == {"旧包": 10.0}

    # Ledger recorded baseline, runs, apply, rollback
    events = [json.loads(line)["event"] for line in gate.ledger_path.read_text(encoding="utf-8").splitlines()]
    assert "baseline" in events
    assert "apply" in events
    assert "run" in events
    assert "rollback" in events


def test_evaluate_keeps_when_within_margin_and_manual_rollback(tmp_path: Path) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    gate = PolicyGate(memory_path=mem_path, replay_runner=lambda: True)

    gate.record_run({"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "casualties": 0})
    gate.record_run({"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "casualties": 1})
    gate.apply({"pack_danger_overrides": {"新包": 20.0}})
    gate.record_run({"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "casualties": 0})
    gate.record_run({"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "casualties": 0})

    res = gate.evaluate(min_runs=2)
    assert res["action"] == "keep"
    assert res["rolled_back"] is False
    assert res["current_version"] == 2

    rb = gate.rollback(to_version=1)
    assert rb["rolled_back"] is True
    assert gate.status()["current_version"] == 1
    assert load_learned_memory(mem_path)["pack_danger_overrides"] == {}


def test_compute_run_score_ordering() -> None:
    clean_15f = compute_run_score({"max_floor": 15, "outcome": "completed", "casualties": 0})
    forfeit_12f = compute_run_score({"max_floor": 12, "outcome": "forfeited", "casualties": 3})
    stalled_6f = compute_run_score(
        {"max_floor": 6, "outcome": "stuck_battle_timeout", "casualties": 4, "battle_timeouts": 1, "battle_stalls": 1}
    )
    assert clean_15f > forfeit_12f > stalled_6f


def test_policy_gate_cli_subcommands_and_no_hardcodes(tmp_path: Path, capsys) -> None:
    script = ROOT / "scripts" / "ops" / "policy_gate.py"
    text = script.read_text(encoding="utf-8")
    assert ".gemini/antigravity/brain" not in text
    assert "/home/timmy/Projects/AALC" not in text

    help_proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr

    mem_path = tmp_path / "recordings" / "learned_memory.json"
    assert policy_gate_cli.main(["--memory-path", str(mem_path), "status"]) == 0
    out_status = capsys.readouterr().out
    assert "command=status" in out_status
    assert "current_version=v0" in out_status

    run_dir = _write_run_dir(
        tmp_path / "run_cli",
        {"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "telemetry": {"casualties": 0}},
    )
    assert policy_gate_cli.main(["record", str(run_dir), "--memory-path", str(mem_path)]) == 0
    out_rec = capsys.readouterr().out
    assert "command=record status=ok version=v1" in out_rec

    assert policy_gate_cli.main(["evaluate", "--memory-path", str(mem_path)]) == 0
    out_eval = capsys.readouterr().out
    assert "command=evaluate action=noop" in out_eval


def test_postmortem_cli_applies_via_policy_gate_and_no_apply_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    run_dir = _write_run_dir(
        tmp_path / "run_pm",
        {"mode": "endless_15f", "max_floor": 11, "outcome": "forfeited", "telemetry": {"casualties": 2}},
    )
    mem_path = tmp_path / "recordings" / "learned_memory.json"

    valid_json = json.dumps(
        {
            "diagnosis": "测试复盘自动入闸",
            "root_causes": ["高危卡包"],
            "pack_danger_overrides": {"切磋": 12.0},
            "trial_keyword_overrides": {},
            "notes": ["提升切磋危险度"],
        },
        ensure_ascii=False,
    )
    monkeypatch.setattr(LocalLLMClient, "chat", lambda self, *a, **kw: valid_json)
    monkeypatch.setattr(
        PolicyGate,
        "_run_replay_gate",
        lambda self, _cand, **_kw: {"passed": True, "violations": []},
    )

    rc_apply = postmortem_cli.main(["--run-dir", str(run_dir), "--memory-path", str(mem_path)])
    assert rc_apply == 0
    out_apply = capsys.readouterr().out
    assert "gate=applied:v2" in out_apply
    assert load_learned_memory(mem_path)["pack_danger_overrides"] == {"切磋": 12.0}

    run_dir2 = _write_run_dir(
        tmp_path / "run_pm2",
        {"mode": "endless_15f", "max_floor": 10, "outcome": "forfeited", "telemetry": {"casualties": 1}},
    )
    rc_no_apply = postmortem_cli.main(["--run-dir", str(run_dir2), "--memory-path", str(mem_path), "--no-apply"])
    assert rc_no_apply == 0
    out_no_apply = capsys.readouterr().out
    assert "gate=skipped" in out_no_apply
    assert len(list((tmp_path / "recordings" / "proposals").glob("*.json"))) == 1


def test_drops_safe_pack_and_invalid_keys_while_applying_valid_and_noisy_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    mem = load_learned_memory(mem_path)
    # Pre-existing legacy safe-pack override must not block unrelated valid pack updates.
    mem["pack_danger_overrides"] = {"电闪雷鸣": 16.0, "魅惑、彷徨、猜疑": 36.0, "地狱鸡": 40.0}
    save_learned_memory(mem, mem_path)

    seen_env: dict[str, str] = {}

    def fake_subprocess_run(cmd, **kwargs):
        seen_env.update(kwargs.get("env") or {})
        return subprocess.CompletedProcess(cmd, 0, stdout="17/17 passed\n", stderr="")

    monkeypatch.setattr("module.expert.policy_gate.subprocess.run", fake_subprocess_run)

    prop = _write_proposal(
        tmp_path / "recordings" / "proposals" / "mixed.json",
        pack_overrides={
            "地狱鸡": 30.0,
            "魅惑、 仿徨、 猜疑": 28.0,
            "刀与作品": 32.0,
            "经验记忆": 34.0,
            "布尔": True,
        },
    )
    gate = PolicyGate(memory_path=mem_path)
    res = gate.apply(prop)

    assert res["accepted"] is True
    assert res["version"] == 2
    assert res["gate"]["memory_path"] == str(mem_path)
    assert res["gate"]["mutated_live_before_gate"] is False
    # Live memory_path must NOT be passed directly to the replay subprocess before promotion.
    assert seen_env.get("AALC_LEARNED_MEMORY_PATH")
    assert seen_env.get("AALC_LEARNED_MEMORY_PATH") != str(mem_path)
    assert seen_env.get("AALC_BASELINE_MEMORY_PATH")
    assert seen_env.get("AALC_BASELINE_MEMORY_PATH") != str(mem_path)

    dropped = {d["key"]: d["reason"] for d in res["dropped_keys"]}
    assert dropped == {"地狱鸡": "safe_pack_protected", "布尔": "invalid_type"}

    updated = load_learned_memory(mem_path)["pack_danger_overrides"]
    assert updated["魅惑、彷徨、猜疑"] == 28.0
    assert updated["经验记忆"] == 15.0  # 0 -> 34 clamped to +15; not blocked as safe pack
    assert updated["刀与作品"] == 15.0  # 0 -> 32 clamped to +15
    assert updated["电闪雷鸣"] == 16.0  # untouched legacy entry preserved

    ledger_rows = [json.loads(line) for line in gate.ledger_path.read_text(encoding="utf-8").splitlines()]
    apply_row = [r for r in ledger_rows if r["event"] == "apply"][-1]
    assert len(apply_row["dropped_keys"]) == 2


def test_rejects_when_all_proposed_overrides_are_dropped(tmp_path: Path) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    prop = _write_proposal(
        tmp_path / "recordings" / "proposals" / "only_safe.json",
        pack_overrides={"地狱鸡": 45.0},
    )
    gate = PolicyGate(memory_path=mem_path, replay_runner=lambda: True)
    res = gate.apply(prop)

    assert res["accepted"] is False
    assert res["version"] == 1
    assert not prop.exists()
    assert (tmp_path / "recordings" / "proposals" / "rejected" / "only_safe.json").is_file()
    assert res["dropped_keys"][0]["key"] == "地狱鸡"
    assert res["dropped_keys"][0]["reason"] == "safe_pack_protected"


def test_apply_empty_or_zero_delta_proposal_is_noop_without_version_bump(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    mem = load_learned_memory(mem_path)
    mem["pack_danger_overrides"]["切磋"] = 15.0
    save_learned_memory(mem, mem_path)

    gate = PolicyGate(
        memory_path=mem_path,
        replay_runner=lambda: pytest.fail("replay gate must not run for no-op proposals"),
    )

    empty_prop = _write_proposal(tmp_path / "recordings" / "proposals" / "empty.json")
    res_empty = gate.apply(empty_prop)
    assert res_empty["accepted"] is True
    assert res_empty["noop"] is True
    assert res_empty["version"] == 1
    assert res_empty["snapshot"] is None
    assert gate.status()["current_version"] == 1
    assert (tmp_path / "recordings" / "proposals" / "applied" / "empty.json").is_file()

    zero_delta_prop = _write_proposal(
        tmp_path / "recordings" / "proposals" / "same.json",
        pack_overrides={"切磋": 15.0},
    )
    res_same = gate.apply(zero_delta_prop)
    assert res_same["accepted"] is True
    assert res_same["noop"] is True
    assert res_same["version"] == 1
    assert res_same["snapshot"] is None
    assert gate.status()["current_version"] == 1
    assert load_learned_memory(mem_path)["pack_danger_overrides"] == {"切磋": 15.0}

    ledger_rows = [json.loads(line) for line in gate.ledger_path.read_text(encoding="utf-8").splitlines()]
    assert [r for r in ledger_rows if r["event"] == "noop"] != []

    run_dir = _write_run_dir(
        tmp_path / "run_noop",
        {"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "telemetry": {"casualties": 0}},
    )
    noop_json = json.dumps(
        {
            "diagnosis": "无需调整",
            "root_causes": ["环境稳定"],
            "pack_danger_overrides": {},
            "trial_keyword_overrides": {},
            "notes": ["继续观察"],
        },
        ensure_ascii=False,
    )
    monkeypatch.setattr(LocalLLMClient, "chat", lambda self, *a, **kw: noop_json)
    rc = postmortem_cli.main(["--run-dir", str(run_dir), "--memory-path", str(mem_path)])
    assert rc == 0
    assert "gate=noop:v1" in capsys.readouterr().out
    assert gate.status()["current_version"] == 1



def _push_evidence(tmp_path, *, outcome="hopeless_settled", terminal_version=1):
    from scripts.ops.mirror_state import write_json

    a, b = (tmp_path / "mirror_loop" / f"run_20261222_{x}" for x in ("061041", "065951"))
    team = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge", "tremor"],
                entry_starlight=1277, modules_before=81, max_floor=15, starlight_preset="full_3")
    beat = dict(started_at=100., last_progress_at=184., floor=15)
    rec = dict(beat, source=a.name, confirmed_at=210., team=3, entry_starlight=1277, preset="full_3",
               resumed_scene="battle", mode="endless_15f", modules_before=81, interrupted_at=200.)
    first = dict(team, start_floor=0, outcome="stuck_battle_timeout", opening_cost=930, policy_version=1,
                 elapsed_sec=100., interrupted_at=200., battle_events=[dict(
                     floor=15, deadline_reached=True, stalled=True, battle_restarts=1)])
    last = dict(team, start_floor=15, opening_cost=0, outcome=outcome, recovery=rec, elapsed_sec=65.,
                advisor_source=a.name, policy_version=terminal_version, modules_after=76,
                starlight_after=810, telemetry={"casualties": 3}, battle_events=[dict(
                    floor=15, deadline_reached=False, stalled=False, battle_restarts=0)])
    write_json(a / "cycle_summary.json", first)
    write_json(a / "last_progress.json", beat)
    write_json(b / "cycle_summary.json", last)
    write_json(b / "recovery.json", rec)
    return a, b


def test_managed_retry_and_receipt_are_one_kpi_not_two_rollbacks(tmp_path):
    from scripts.ops.mirror_metrics import record_cycle

    gate = PolicyGate(memory_dir=tmp_path / "isolated")
    a, b = _push_evidence(tmp_path)
    assert record_cycle(gate, a)["skipped"]
    assert not gate.ledger_path.exists()
    sample = record_cycle(gate, b)
    assert sample["event"] == "run" and sample["opening_run"] == a.name
    assert sample["segments"] == 2 and sample["elapsed_sec"] == 165.
    assert sample["battle_timeouts"] == 1 and sample["battle_stalls"] == 1
    assert sample["defeats"] == 1 and sample["casualties"] == 3
    assert sample["net_starlight"] == -467 and sample["team"] == 3
    assert record_cycle(gate, b)["reason"] == "already_recorded"
    assert record_cycle(gate, b / "cycle_summary.json")["skipped"]
    assert gate.status()["runs_recorded"] == 1


@pytest.mark.parametrize("fault", ["mixed", "orphan", "running", "manual", "faux_win", "no_policy", "unverified"])
def test_bad_or_mixed_evidence_is_not_attributed_to_one_version(tmp_path, fault):
    from scripts.ops.mirror_metrics import record_cycle
    from scripts.ops.mirror_state import read_json, write_json

    gate = PolicyGate(memory_dir=tmp_path / "isolated")
    a, b = _push_evidence(tmp_path, terminal_version=2 if fault == "mixed" else 1)
    s = read_json(b/"cycle_summary.json")
    if fault == "orphan":
        (b/"recovery.json").unlink()
    if fault == "running":
        s["outcome"] = "running"
    if fault == "manual":
        s["manual_settlement"] = {"source": b.name}
    if fault == "faux_win":
        s["outcome"] = "completed"
    if fault == "no_policy":
        s.pop("policy_version")
    if fault == "unverified":
        s["modules_after"] = None
    write_json(b/"cycle_summary.json", s)
    assert record_cycle(gate, b)["skipped"]
    assert not gate.ledger_path.exists()


def test_policy_comparison_never_counts_a_legacy_partial_or_other_team(tmp_path):
    gate = PolicyGate(memory_dir=tmp_path / "recordings", replay_runner=lambda: True)
    gate.record_run(dict(mode="farm_hard", max_floor=5, outcome="completed"))
    gate.apply(dict(pack_danger_overrides={"测试": 6.}))
    for ver in (1, 2):
        for i in range(2):
            gate._append_ledger(dict(event="run", version=ver, mode="endless_15f", score=160 if ver==1 else 15,
                                     run_id=f"run_20261222_02000{i}", run_dir=str(tmp_path/"mirror_loop"/f"run_20261222_02000{i}"),
                                     outcome="stuck_battle_timeout"))
            gate._append_ledger(dict(event="run", version=ver, mode="endless_15f", score=160 if ver==1 else 15,
                                     run_id=f"new_{ver}_{i}", opening_run=f"new_{ver}_{i}", team=ver+1))
    result = gate.evaluate(mode="endless_15f")
    assert result["reason"] == "insufficient_runs" and not result["rolled_back"]
    assert result["current_runs"] == 2 and result["previous_runs"] == 0


def test_verified_completion_needs_a_receipt_and_linked_fights(tmp_path, monkeypatch):
    from scripts.ops import mirror_metrics

    a, b = _push_evidence(tmp_path, outcome="completed")
    gate = PolicyGate(memory_dir=tmp_path / "memory")
    checked = []
    monkeypatch.setattr(mirror_metrics, "_has_receipt",
                        lambda folder, data: not checked.append(folder) and data["max_floor"] == 15)
    sample = mirror_metrics.record_cycle(gate, b)
    assert sample["outcome"] == "completed" and checked == [b]
    assert sample["opening_run"] == a.name and gate.status()["comparable_runs"] == 1


def test_legacy_segments_cannot_vote_but_verified_same_team_can_still_roll_back(tmp_path):
    gate = PolicyGate(memory_dir=tmp_path / "history", replay_runner=lambda: True)
    gate.record_run(dict(mode="farm_hard", outcome="completed", max_floor=5))
    gate.apply(dict(pack_danger_overrides={"样例": 8.}))
    for v in (1, 2):
        for i in range(2):
            gate._append_ledger(dict(event="run", version=v, mode="endless_15f", team=3, score=160 if v==1 else 30,
                                     run_id=f"sample_{v}_{i}", opening_run=f"sample_{v}_{i}"))
        gate._append_ledger(dict(event="run", version=v, mode="endless_15f", team=3, score=199,
                                 run_id=f"copy_{v}", opening_run=f"sample_{v}_0"))
    assert gate.status()["runs_recorded"] == 7 and gate.status()["comparable_runs"] == 5
    result = gate.evaluate(mode="endless_15f")
    assert result["rolled_back"] is True and result["current_runs"] == result["previous_runs"] == 2


@pytest.mark.parametrize("outcome", ["exception:cannotOperateGameError", "hopeless_forfeit_failed"])
def test_ambiguous_payment_and_missing_defeat_never_train_gate(tmp_path, outcome):
    from scripts.ops.mirror_metrics import record_cycle

    gate = PolicyGate(memory_dir=tmp_path / "memory")
    _, b = _push_evidence(tmp_path, outcome=outcome)
    assert record_cycle(gate, b)["skipped"] and not gate.ledger_path.exists()


@pytest.mark.parametrize("previous,accepted", [(40, 55), (40, 25), (50, 60)])
@pytest.mark.parametrize("source", ["hidden", "battle", "shop"])
def test_watchdog_cannot_revert_the_previous_runs_review(tmp_path, previous, accepted, source):
    from module.expert.self_audit import SelfAuditWatchdog

    path = tmp_path / "learned_memory.json"
    key = "拼点威力" if accepted == 25 else "受到伤害"
    initial = load_learned_memory(path)
    initial["trial_keyword_overrides"][key] = previous
    initial["pack_danger_overrides"]["同层"] = 3
    save_learned_memory(initial, path)
    wd = SelfAuditWatchdog(memory_path=path)
    gate = PolicyGate(memory_path=path, replay_runner=lambda: True)
    result = gate.apply(dict(trial_keyword_overrides={key: accepted, "硬币威力": 7},
                             pack_danger_overrides={"同层": 12, "前局": 5}))
    assert result["accepted"]
    if source == "hidden":
        wd.record_hidden_encounter(floor=12, avoided=True)
    elif source == "battle":
        wd.audit_battle_outcome(floor=6, pack_name="本局", pre_alive=12, post_alive=11, elapsed_sec=90, trial_ledger={})
    else:
        # Both map observations and the shop persist the revive flag directly.
        wd.memory["needs_shop_revive"] = True
        save_learned_memory(wd.memory, path)
    expected = {"同层": 12, "前局": 5}
    if source == "battle":
        expected["本局"] = 8
    for mem in (wd.memory, load_learned_memory(path)):
        assert mem["trial_keyword_overrides"] == {key: accepted, "硬币威力": 7}
        assert mem["pack_danger_overrides"] == expected
        if source == "hidden":
            assert mem["run_stats"]["hidden_encounters_avoided"] == 1
        else:
            assert mem["needs_shop_revive"]
    assert wd.extra_trial_penalty(key) == accepted
    # The next observation in this process may still update a rebased pack.
    wd.audit_battle_outcome(floor=7, pack_name="同层", pre_alive=12, post_alive=11, elapsed_sec=80, trial_ledger={})
    assert load_learned_memory(path)["pack_danger_overrides"]["同层"] == 20
    assert set(json.loads(path.read_text())) == set(initial)


def test_watchdog_keeps_rollback_and_unrelated_battle_data(tmp_path):
    from module.expert.self_audit import SelfAuditWatchdog

    path = tmp_path / "learned_memory.json"
    gate = PolicyGate(memory_path=path, replay_runner=lambda: True)
    assert gate.apply(dict(trial_keyword_overrides={"拼点威力": 10}, pack_danger_overrides={"同层": 9}))["accepted"]
    wd = SelfAuditWatchdog(memory_path=path)
    assert gate.rollback()["rolled_back"]
    wd.audit_battle_outcome(floor=7, pack_name="同层", pre_alive=12, post_alive=11, elapsed_sec=80, trial_ledger={})
    for mem in (wd.memory, load_learned_memory(path)):
        assert not mem["trial_keyword_overrides"] and not mem["pack_danger_overrides"]
        assert mem["needs_shop_revive"] and mem["run_stats"]["total_casualties"] == 1


def test_watchdog_reloads_only_real_overrides_and_does_not_limit_an_explicit_save(tmp_path):
    from module.expert.self_audit import SelfAuditWatchdog

    path = tmp_path / "learned_memory.json"
    wd = SelfAuditWatchdog(memory_path=path)
    assert not path.exists()
    gate = PolicyGate(memory_path=path, replay_runner=lambda: True)
    gate.apply(dict(trial_keyword_overrides={"拼点威力": 10}))
    wd.reload()
    gate.apply(dict(trial_keyword_overrides={"拼点威力": 17}), force=True)
    wd.memory["trial_keyword_overrides"]["硬币威力"] = 5
    save_learned_memory(wd.memory, path)
    assert load_learned_memory(path)["trial_keyword_overrides"] == {"拼点威力": 17, "硬币威力": 5}
    save_learned_memory({"trial_keyword_overrides": {"拼点威力": 15}}, path)
    assert load_learned_memory(path)["trial_keyword_overrides"] == {"拼点威力": 15}


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("operation", ["read", "write"])
def test_watchdog_cannot_see_or_overwrite_an_unverified_candidate(tmp_path, monkeypatch, operation, accepted):
    import fcntl
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from module.expert.self_audit import SelfAuditWatchdog

    path = tmp_path / "learned_memory.json"
    save_learned_memory({"trial_keyword_overrides": {"基础威力": 12}}, path)
    live = SelfAuditWatchdog(memory_path=path)
    waiting = threading.Event()
    replaying = threading.Event()
    decide = threading.Event()
    flock = fcntl.flock
    pending = fcntl.LOCK_SH if operation == "read" else fcntl.LOCK_EX

    def observed_lock(fd, flags):
        if flags == pending and replaying.is_set():
            waiting.set()
        return flock(fd, flags)

    def replay():
        replaying.set()
        assert decide.wait(timeout=5)
        return accepted

    def observe():
        if operation == "read":
            return live.reload()
        live.record_hidden_encounter(floor=11, avoided=True)
        return live.memory

    monkeypatch.setattr(fcntl, "flock", observed_lock)
    gate = PolicyGate(memory_path=path, replay_runner=replay)
    with ThreadPoolExecutor(max_workers=2) as pool:
        policy = pool.submit(gate.apply, {"trial_keyword_overrides": {"基础威力": 19}})
        try:
            assert replaying.wait(timeout=5)
            check = pool.submit(observe)
            assert waiting.wait(timeout=5) and not check.done()
        finally:
            decide.set()
        assert policy.result(timeout=5)["accepted"] is accepted
        memory = check.result(timeout=5)
    for mem in (memory, load_learned_memory(path)):
        assert mem["trial_keyword_overrides"] == {"基础威力": 19 if accepted else 12}
        if operation == "write":
            assert mem["run_stats"]["hidden_encounters_avoided"] == 1


def test_soak_gate_defers_until_min_runs_and_supersedes_old_pending(tmp_path: Path) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    gate = PolicyGate(memory_path=mem_path, replay_runner=lambda: True)

    p1 = _write_proposal(tmp_path / "recordings" / "proposals" / "001.json", pack_overrides={"刀与作品": 12.0})
    r1 = gate.apply(p1)  # v1 -> v2 bypasses soak gate (baseline)
    assert r1["accepted"] is True and r1["version"] == 2

    p2 = _write_proposal(tmp_path / "recordings" / "proposals" / "002.json", pack_overrides={"束缚的色欲": 10.0})
    p2_data = json.loads(p2.read_text(encoding="utf-8"))
    p2_data["mode"] = "farm_hard"
    p2.write_text(json.dumps(p2_data, ensure_ascii=False), encoding="utf-8")

    r2 = gate.apply(p2)  # v2 has 0 runs -> deferred
    assert r2["accepted"] is False and r2["deferred"] is True and r2["status"] == "deferred_soak"
    assert p2.is_file()

    gate.record_run({"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "telemetry": {}}, version=2)
    assert gate.apply(p2)["status"] == "deferred_soak"

    # Add an even newer pending proposal; once v2 has 2 runs, apply_pending applies newest and supersedes older.
    p3 = _write_proposal(tmp_path / "recordings" / "proposals" / "003.json", pack_overrides={"破竹之势": 14.0})
    p3_data = json.loads(p3.read_text(encoding="utf-8"))
    p3_data["mode"] = "farm_hard"
    p3.write_text(json.dumps(p3_data, ensure_ascii=False), encoding="utf-8")

    gate.record_run({"mode": "farm_hard", "max_floor": 5, "outcome": "completed", "telemetry": {}}, version=2)
    pend = gate.apply_pending()
    assert pend["applied"] == 1 and pend["superseded"] == 1 and pend["deferred"] == 0
    assert (tmp_path / "recordings" / "proposals" / "superseded" / "002.json").is_file()
    assert (tmp_path / "recordings" / "proposals" / "applied" / "003.json").is_file()
    assert gate.status()["current_version"] == 3


def test_canonicalize_durability_cap_and_sanitize(tmp_path: Path) -> None:
    import sqlite3

    kb_db = tmp_path / "game_kb.sqlite"
    conn = sqlite3.connect(kb_db)
    conn.execute("CREATE TABLE records (kind TEXT, id TEXT, name TEXT, text TEXT, keywords TEXT)")
    conn.executemany(
        "INSERT INTO records VALUES (?, ?, ?, ?, ?)",
        [
            ("theme_pack", "1529", "刁蛮的顾客", "", ""),
            ("theme_pack", "1050", "时间杀人时间 复刻", "", ""),
            ("theme_pack", "1001", "电闪雷鸣", "", ""),
        ],
    )
    conn.commit()
    conn.close()

    mem_path = tmp_path / "recordings" / "learned_memory.json"
    mem = load_learned_memory(mem_path)
    mem["pack_danger_overrides"] = {
        "习蛮的顾客": 12.0,
        "寸蛮的顾客": 15.0,
        "时间杀人日时间复刻": 12.0,
        "时间杀人时间复刻": 24.0,
        "Spring Cultivation Sprin": 24.0,
        "电闪雷鸣": 16.0,
    }
    mem["trial_keyword_overrides"] = {"体力上限": 60.0, "防御等级": 50.0, "硬币威力": 45.0}
    save_learned_memory(mem, mem_path)

    gate = PolicyGate(memory_path=mem_path, replay_runner=lambda: True)
    res = gate.sanitize(game_kb_path=kb_db)
    assert res["accepted"] is True and res["version"] == 2
    cleaned = load_learned_memory(mem_path)
    assert cleaned["pack_danger_overrides"] == {
        "刁蛮的顾客": 15.0,
        "时间杀人时间 复刻": 24.0,
        "电闪雷鸣": 16.0,
    }
    assert cleaned["trial_keyword_overrides"] == {"体力上限": 25.0, "防御等级": 25.0, "硬币威力": 45.0}
    assert any(d["key"] == "Spring Cultivation Sprin" and d["reason"] == "ocr_noise_pack_key" for d in res["dropped_keys"])

