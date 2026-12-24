"""Offline settlement recognition and a controller that stays paused until resumed."""

import os
from subprocess import CompletedProcess

import pytest

from scripts.ops import inspect_screen as probe
from scripts.ops import mirror_loop as loop
from scripts.ops import mirror_settlement as settlement
from scripts.ops.mirror_state import write_json


def _screen(*tokens):
    items = [dict(text=t, score=0.99, cx=50, cy=60) for t in tokens]
    return {**probe.classify_screen(items), "image_size": [2560, 1440], "ocr_items": items}


def test_final_floor_excludes_background_history_and_preserves_abandon_warning():
    completed = _screen("探索完成", "迷宫进度", "6层", "10层", "13层[EXTREME]", "总进度", "领取奖励")
    assert (completed["scene"], completed["floor_hint"]) == ("mirror_result", 13)
    assert _screen("获得奖励", "确认", "星芒")["scene"] != "mirror_reward_received"
    assert _screen("探索完成", "领取奖励", "星芒")["scene"] != "mirror_reward_received"
    assert _screen("迷宫进度", "继续", "放弃")["scene"] == "pause_dialog"
    assert _screen("探索完成", "领取", "探索结束奖励", "放弃奖励")["danger_flags"] == ["has_abandon_button"]
    assert _screen("探索完成", "13层[", "12层[", "领取", "探索结束奖励")["floor_hint"] is None
    assert _screen("探索完成", "获得奖励", "确认", "退出游戏")["scene"] == "settings_overlay"


@pytest.fixture
def paused(monkeypatch, tmp_path):
    run = tmp_path / "mirror_loop" / "run_20261213_052305"
    monkeypatch.setattr(loop, "LOOP_DIR", run.parent)
    monkeypatch.setattr(loop, "STATE_PATH", run.parent / "loop_state.json")
    monkeypatch.setattr(loop, "LOG_PATH", run.parent / "loop.log")
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([], [77]))
    monkeypatch.setattr(loop, "ensure_game_and_start", lambda *a: pytest.fail("unexpected launch"))
    monkeypatch.setattr(loop, "notify_executor", lambda *a: pytest.fail("unexpected external message"))
    monkeypatch.setattr(loop, "_orca_json", lambda *a, **kw: pytest.fail("unexpected external request"))
    write_json(run / "cycle_summary.json", {"mode": "endless_15f", "outcome": "running", "max_floor": 13})
    write_json(run / "last_progress.json", {"floor": 13, "last_progress_at": 150.0})
    loop.save_state({"phase": "PAUSED", "paused_phase": "RUNNING", "run_dir": str(run), "run_started_at": 100.0,
                     "commit_at_launch": "1" * 40, "ticket": "prior"})
    offer, received = tmp_path / "offer.png", tmp_path / "claim.png"
    for i, path in enumerate((offer, received)):
        path.write_bytes(path.name.encode())
        os.utime(path, (180 + i, 180 + i))
    frames = {
        offer: _screen("探索完成", "探索结束奖励", "13层[", "星芒", "领取", "放弃奖励"),
        received: _screen("探索完成", "迷宫进度", "13层[EXTREME]", "获得奖励", "确认", "领取奖励"),
    }
    for p, x, y, text in [(offer, 995, 940, "-518"), (offer, 1938, 1090, "-5"),
                           (received, 2177, 658, "-518"), (received, 2026, 975, "=500"),
                           (received, 485, 1075, "85%")]:
        frames[p]["ocr_items"].append(dict(text=text, score=0.98, cx=x, cy=y))
    live = {"scene": "lobby", "source": "live_display", "display_alive": True, "danger_flags": [],
            "processes": {"limbus": [77], "ops_runners": []}}
    monkeypatch.setattr(settlement, "inspect_screen", lambda image_path, no_save: (frames[image_path], 0))
    monkeypatch.setattr(probe, "inspect_screen", lambda no_save: (live, 0))
    return run, offer, received, frames, live


def test_paused_reconciliation_preserves_stub_and_only_resumes_to_review(paused, monkeypatch):
    run, offer, received, _, _ = paused
    original = loop.load_state()
    raw = (run / "cycle_summary.json").read_bytes()
    assert loop.record_settlement(run.name, offer, received, preview=True) == 0
    assert loop.load_state() == original
    assert loop.record_settlement(run.name, offer, received) == 0
    assert loop.tick() == 0
    state = loop.load_state()
    assert state["phase"] == "PAUSED" and state["paused_phase"] == "HANDOFF"
    result = loop.latest_summary(state)
    assert result["outcome"] == "forfeited" and result["max_floor"] == 13
    assert result["manual_settlement"]["progress_pct"] == 85
    assert result["manual_settlement"]["claim_module_cost"] == 5
    assert result["net_starlight"] == -518 and result["starlight_after"] == 500
    assert (run / "cycle_summary.json").read_bytes() == raw
    assert loop.record_settlement(run.name, offer, received) == 2
    assert loop.latest_summary(dict(state, run_started_at=99))["outcome"] == "running"
    assert loop.resume() == 0 and loop.load_state()["phase"] == "HANDOFF"
    monkeypatch.setattr(loop, "_run", lambda *a, **kw: CompletedProcess([], 0, "sample", ""))
    bundle = loop.package_handoff(loop.load_state())
    assert '"outcome": "forfeited"' in bundle.read_text()
    write_json(run / "cycle_summary.json", {"outcome": "completed"})
    assert loop.latest_summary(state)["outcome"] == "completed"


def test_manual_handoff_keeps_receipt_and_launch_base_while_waiting_for_quota(paused, monkeypatch):
    run, offer, received, _, _ = paused
    assert loop.record_settlement(run.name, offer, received) == 0
    assert loop.resume() == 0
    state = loop.load_state()
    monkeypatch.setattr(loop, "_run", lambda *a, **kw: CompletedProcess([], 0, "2" * 40, ""))
    monkeypatch.setattr(loop, "load_config", lambda: {})
    monkeypatch.setattr(loop, "_pool_observation", lambda *a: ({}, 0))
    monkeypatch.setattr(loop.review, "local_review", lambda *a: {"mode": "deterministic"})
    bundle = loop.package_handoff(state)
    assert not loop.dispatch_analyst(state, bundle)
    assert state["base_commit"] == "1" * 40
    record = loop.review.read_json(bundle.with_name("local-review.json"))
    assert record["manual_settlement"]["run"] == run.name
    assert not state["triage_digest"]


@pytest.mark.parametrize("error", [
    "older", "different_floor", "contradiction", "complete", "ambiguous", "running", "no_lobby",
    "missing_receipt", "wrong_run", "active_controller", "bad_time", "live_offline", "new_summary",
])
def test_invalid_or_unrelated_evidence_cannot_close_a_run(paused, monkeypatch, error):
    run, offer, received, frames, live = paused
    state = loop.load_state()
    name = run.name
    if error == "older":
        os.utime(offer, (140, 140))
    elif error == "different_floor":
        frames[received]["floor_hint"] = 12
    elif error == "contradiction":
        frames[received]["ocr_items"][-3]["text"] = "-517"
    elif error == "complete":
        frames[received]["ocr_items"][-1]["text"] = "100%"
    elif error == "ambiguous":
        frames[received]["ocr_items"].append(frames[received]["ocr_items"][-1])
    elif error == "running":
        monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([55], [77]))
    elif error == "no_lobby":
        live["scene"] = "mirror_map"
    elif error == "missing_receipt":
        frames[received]["scene"] = "mirror_reward_offer"
    elif error == "wrong_run":
        name = "run_20261213_000000"
    elif error == "active_controller":
        live["processes"]["ops_runners"] = [76]
    elif error == "bad_time":
        os.utime(received, (165, 165))
    elif error == "live_offline":
        live["source"] = "offline_image"
    elif error == "new_summary":
        write_json(run / "cycle_summary.json", {"outcome": "timeout"})
    assert loop.record_settlement(name, offer, received) == 2
    assert loop.load_state() == state
