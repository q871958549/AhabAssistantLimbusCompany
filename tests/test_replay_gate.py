"""Tests for the four-layer historical replay gate and non-mutating PolicyGate integration."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from module.expert.gemini_coach import _merge_validated_overrides
from module.expert.policy_gate import PolicyGate
from module.expert.replay_gate import (
    DEFAULT_CORPUS_PATH,
    corpus_digest,
    evaluate_replay_gate,
)
from module.expert.self_audit import SelfAuditWatchdog, load_learned_memory, save_learned_memory

ROOT = Path(__file__).resolve().parents[1]


def test_tracked_historical_corpus_passes_clean_baseline() -> None:
    assert DEFAULT_CORPUS_PATH.is_file()
    corpus = json.loads(DEFAULT_CORPUS_PATH.read_text(encoding="utf-8"))
    assert corpus["corpus_hash"] == corpus_digest(corpus)
    assert len(corpus["macro_cases"]) >= 10
    assert len(corpus["trial_cases"]) >= 5
    assert len(corpus["tactics_cases"]) >= 4

    report = evaluate_replay_gate(candidate_memory={}, baseline_memory={})
    assert report["passed"] is True, report["violations"]
    assert report["corpus_hash"] == corpus["corpus_hash"]
    assert report["cases_evaluated"] >= 30
    assert report["rust_failed"] == 0
    assert report["fatal_picks_introduced"] == 0
    assert report["lethal_trial_picks_introduced"] == 0
    assert report["ego_waste_violations"] == 0
    assert report["rescue_misses"] == 0
    assert report["mutated_live_before_gate"] is False


def test_replay_gate_rejects_bad_candidates_and_protects_rescue_and_safe_packs() -> None:
    # 1. Safe pack pollution
    bad_safe = evaluate_replay_gate(
        candidate_memory={"pack_danger_overrides": {"电闪雷鸣": 45.0}},
        baseline_memory={"pack_danger_overrides": {}},
    )
    assert bad_safe["passed"] is False
    assert any("安全卡包" in v for v in bad_safe["violations"])

    # 2. Out-of-bounds proactive_heal_hp_threshold
    bad_heal_hi = evaluate_replay_gate(
        candidate_memory={"tactical_params": {"proactive_heal_hp_threshold": 150}},
        baseline_memory={"tactical_params": {"proactive_heal_hp_threshold": 55}},
    )
    assert bad_heal_hi["passed"] is False
    assert any("proactive_heal_hp_threshold" in v for v in bad_heal_hi["violations"])

    # 3. Dropping heal threshold too low misses low-HP rescue even if invariants bypassed
    bad_heal_lo = evaluate_replay_gate(
        candidate_memory={"tactical_params": {"proactive_heal_hp_threshold": 10}},
        baseline_memory={"tactical_params": {"proactive_heal_hp_threshold": 55}},
        check_invariants=False,
    )
    assert bad_heal_lo["passed"] is False
    assert bad_heal_lo["rescue_misses"] > 0

    # 4. Macro replay catches dropping fatal-pack protection into a lethal pick (synthetic corpus)
    synthetic = {
        "schema_version": 1,
        "macro_cases": [
            {
                "id": "syn_1",
                "floor": 9,
                "hard_mode": True,
                "archetype": "charge",
                "secondary_archetype": "tremor",
                "refreshes_left": 0,
                "pack_names": ["终焉/桑丘", "普通未知"],
                "legacy_weights": [5, -5],
                "owned_gifts": [],
            }
        ],
        "trial_cases": [],
        "tactics_cases": [
            {
                "id": f"syn_t{i}",
                "kind": "clash_ego",
                "floor": 13,
                "verdict": "绝对劣势" if i % 2 == 0 else "优势",
                "bad_count": 2 if i % 2 == 0 else 0,
                "hp": 110,
                "sp": 10,
                "expect_ego": i % 2 == 0,
            }
            for i in range(10)
        ],
    }
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        syn_path = Path(td) / "syn.json"
        syn_path.write_text(json.dumps(synthetic, ensure_ascii=False), encoding="utf-8")
        res_flip = evaluate_replay_gate(
            candidate_memory={"pack_danger_overrides": {"终焉/桑丘": 0.0, "普通未知": 60.0}},
            baseline_memory={"pack_danger_overrides": {"终焉/桑丘": 40.0}},
            corpus_path=syn_path,
            check_invariants=False,
        )
        assert res_flip["passed"] is False
        assert res_flip["fatal_picks_introduced"] >= 1


def test_policy_gate_never_mutates_live_memory_on_reject_and_force_still_gates(tmp_path: Path) -> None:
    mem_path = tmp_path / "recordings" / "learned_memory.json"
    initial = load_learned_memory(mem_path)
    initial["pack_danger_overrides"] = {"切磋": 10.0}
    save_learned_memory(initial, mem_path)
    before_bytes = mem_path.read_bytes()

    # Reject via replay gate even with force=True (force must only skip soak runs)
    gate_reject = PolicyGate(
        memory_path=mem_path,
        replay_runner=lambda _cand: {"passed": False, "violations": ["synthetic_regression"], "corpus_hash": "abc"},
    )
    res_rej = gate_reject.apply({"pack_danger_overrides": {"束缚的色欲": 20.0}}, force=True)
    assert res_rej["accepted"] is False
    assert mem_path.read_bytes() == before_bytes
    ledger_rej = json.loads(gate_reject.ledger_path.read_text(encoding="utf-8").splitlines()[-1])
    assert ledger_rej["event"] == "reject"
    assert ledger_rej["replay_report"]["corpus_hash"] == "abc"

    # Real default replay gate accepts safe proposal and records corpus_hash
    gate_real = PolicyGate(memory_path=mem_path)
    res_ok = gate_real.apply({"pack_danger_overrides": {"束缚的色欲": 14.0}}, force=True)
    assert res_ok["accepted"] is True, res_ok
    assert res_ok["gate"]["mutated_live_before_gate"] is False
    assert res_ok["gate"]["corpus_hash"]
    assert res_ok["gate"]["cases_evaluated"] >= 30
    assert load_learned_memory(mem_path)["pack_danger_overrides"]["束缚的色欲"] == 14.0

    ledger_ok = json.loads(gate_real.ledger_path.read_text(encoding="utf-8").splitlines()[-1])
    assert ledger_ok["event"] == "apply"
    assert ledger_ok["replay_report"]["corpus_hash"] == res_ok["gate"]["corpus_hash"]
    assert ledger_ok["replay_report"]["passed"] is True


def test_replay_harness_and_cli_read_env_candidate_and_fail_nonzero(tmp_path: Path) -> None:
    good_path = tmp_path / "good.json"
    bad_path = tmp_path / "bad.json"
    base_path = tmp_path / "base.json"
    base_mem = load_learned_memory(None)
    save_learned_memory(base_mem, base_path)
    save_learned_memory(base_mem, good_path)

    bad_mem = load_learned_memory(base_path)
    bad_mem["pack_danger_overrides"]["电闪雷鸣"] = 55.0
    save_learned_memory(bad_mem, bad_path)

    env_good = os.environ.copy()
    env_good["AALC_LEARNED_MEMORY_PATH"] = str(good_path)
    env_good["AALC_BASELINE_MEMORY_PATH"] = str(base_path)
    p_good = subprocess.run(
        [sys.executable, "-m", "module.expert.replay_harness", "--json"],
        cwd=str(ROOT),
        env=env_good,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_good.returncode == 0, p_good.stdout + p_good.stderr
    rep_good = json.loads(p_good.stdout)
    assert rep_good["passed"] is True and rep_good["corpus_hash"]

    env_bad = os.environ.copy()
    env_bad["AALC_LEARNED_MEMORY_PATH"] = str(bad_path)
    env_bad["AALC_BASELINE_MEMORY_PATH"] = str(base_path)
    p_bad = subprocess.run(
        [sys.executable, "-m", "module.expert.replay_harness"],
        cwd=str(ROOT),
        env=env_bad,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_bad.returncode != 0
    assert "FAIL" in p_bad.stdout

    p_cli_bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.ops.replay_gate",
            "check",
            "--candidate",
            str(bad_path),
            "--baseline",
            str(base_path),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p_cli_bad.returncode == 1
    assert "status=FAIL" in p_cli_bad.stdout


def test_direct_writers_block_safe_pack_pollution(tmp_path: Path) -> None:
    mem_path = tmp_path / "learned_memory.json"
    initial = load_learned_memory(mem_path)
    save_learned_memory(initial, mem_path)
    before_bytes = mem_path.read_bytes()

    # Gemini coach rejects unsafe override without mutating file
    _merge_validated_overrides(mem_path, {"pack_danger_overrides": {"电闪雷鸣": 50.0}})
    assert mem_path.read_bytes() == before_bytes

    # Watchdog skips penalizing safe packs in audit_battle_outcome & reflect_on_anomaly
    wd = SelfAuditWatchdog(hard_mode=True, memory_path=mem_path, anomalies_dir=tmp_path / "anomalies")
    wd.audit_battle_outcome(
        floor=5,
        pack_name="电闪雷鸣",
        pre_alive=12,
        post_alive=11,
        elapsed_sec=60.0,
        trial_ledger={},
    )
    assert "电闪雷鸣" not in load_learned_memory(mem_path)["pack_danger_overrides"]

    wd.reflect_on_anomaly(
        event={"floor": 5, "kind": "clash_bad", "pack_name": "地狱鸡", "details": {}},
        used_extreme_battle=True,
        unmitigated_bad_clashes=2,
        pack_base_danger=None,
    )
    assert "地狱鸡" not in load_learned_memory(mem_path)["pack_danger_overrides"]
