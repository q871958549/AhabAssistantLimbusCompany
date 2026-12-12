"""Offline replay for a stalled floor, unavailable capacity and review receipts."""

from subprocess import CompletedProcess, TimeoutExpired
from types import SimpleNamespace

import pytest

from scripts.ops import mirror_loop as loop
from scripts.ops import mirror_review as review
from scripts.ops import run_mirror_cycle as cycle

BASE = "a" * 40
FIX = "b" * 40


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
    monkeypatch.setattr(loop, "notify_executor", lambda msg: None)
    monkeypatch.setattr(loop, "_orca_json", lambda *a, **kw: None)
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
            return CompletedProcess(cmd, 0, '{"result":{"requestId":"id1"}}', "")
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


def test_busy_local_retries_when_ready_without_charging_cloud(pending):
    pending.resources["local"]["ready"] = False
    loop.tick()
    assert loop.load_state()["triage_mode"] == "deterministic"
    pending.resources["local"]["ready"] = True
    loop.tick()
    assert loop.load_state()["triage_mode"] == "local"
    assert "send" not in pending.calls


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
