"""Unit tests for anti-deadlock watchdog and automated-handoff core module."""

from __future__ import annotations

import json
from pathlib import Path

from module.expert.progress_watchdog import (
    NON_COMBAT_REJECT_MARKERS,
    SELECT_STRONG_MARKERS_EN,
    SELECT_STRONG_MARKERS_ZH,
    VICTORY_SETTLEMENT_MARKERS_EN,
    VICTORY_SETTLEMENT_MARKERS_ZH,
    OscillationBreaker,
    OscillationVerdict,
    ProgressHeartbeat,
    build_handoff_packet,
    check_heartbeat_staleness,
    write_handoff_packet,
)


def test_screen_marker_tuples_integrity() -> None:
    """Verify shared marker tuples match extreme_battle requirements."""
    assert "拒绝饰品" in NON_COMBAT_REJECT_MARKERS
    assert "追加的苦难" in NON_COMBAT_REJECT_MARKERS
    assert "苦难" in NON_COMBAT_REJECT_MARKERS
    assert "选择 0/" in NON_COMBAT_REJECT_MARKERS

    assert "VICTORY" in VICTORY_SETTLEMENT_MARKERS_EN
    assert "BATTLE STATISTICS" in VICTORY_SETTLEMENT_MARKERS_EN

    assert "战斗胜利" in VICTORY_SETTLEMENT_MARKERS_ZH
    assert "遭遇战奖励" in VICTORY_SETTLEMENT_MARKERS_ZH
    assert "领取奖励" in VICTORY_SETTLEMENT_MARKERS_ZH

    assert "WIN RATE" in SELECT_STRONG_MARKERS_EN
    assert "WINRATE" in SELECT_STRONG_MARKERS_EN
    assert "胜率" in SELECT_STRONG_MARKERS_ZH


def test_progress_heartbeat_in_memory() -> None:
    """Test ProgressHeartbeat in-memory operations and transition deque bounds."""
    hb = ProgressHeartbeat(max_history=3, now=100.0)
    assert hb.progress_seq == 0
    assert hb.floor == 0
    assert hb.scene == "init"

    # Step 1: mark progress
    seq1 = hb.mark_progress("mirror_map", floor=1, detail="node 1", duration_sec=4.2, now=100.0)
    assert seq1 == 1
    assert hb.progress_seq == 1
    assert hb.floor == 1
    assert hb.scene == "mirror_map"
    assert hb.last_progress_at == 100.0
    assert hb.last_touch_at == 100.0

    # Step 2: touch without progress sequence advance
    hb.touch("battle", floor=1, detail="wave 1/2", now=110.0)
    assert hb.progress_seq == 1  # Unchanged!
    assert hb.scene == "battle"
    assert hb.last_progress_at == 100.0  # Unchanged!
    assert hb.last_touch_at == 110.0

    # Fill beyond max_history=3
    hb.mark_progress("battle_win", floor=1, now=120.0)
    hb.mark_progress("mirror_map", floor=1, now=130.0)
    hb.mark_progress("shop", floor=1, now=140.0)

    snap = hb.snapshot(now=150.0)
    assert snap["progress_seq"] == 4
    assert snap["history_len"] == 3
    assert len(snap["recent_transitions"]) == 3
    assert snap["recent_transitions"][0]["seq"] == 2
    assert snap["recent_transitions"][-1]["seq"] == 4
    assert snap["elapsed_sec"] == 50.0
    assert snap["time_since_progress_sec"] == 10.0
    assert snap["time_since_touch_sec"] == 10.0


def test_progress_heartbeat_atomic_file_persistence(tmp_path: Path) -> None:
    """Test atomic writing to primary and mirror path with directory creation."""
    primary_file = tmp_path / "sub" / "last_progress.json"
    mirror_file = tmp_path / "mirror" / "latest.json"

    hb = ProgressHeartbeat(primary_file, mirror_latest_path=mirror_file, max_history=5)
    hb.mark_progress("floor_start", floor=8, detail="Floor 8 entered", now=1000.0)

    assert primary_file.is_file()
    assert mirror_file.is_file()

    data_primary = json.loads(primary_file.read_text(encoding="utf-8"))
    data_mirror = json.loads(mirror_file.read_text(encoding="utf-8"))

    assert data_primary["floor"] == 8
    assert data_primary["scene"] == "floor_start"
    assert data_primary["progress_seq"] == 1
    assert data_mirror["floor"] == 8
    assert data_mirror["progress_seq"] == 1

    # Touch updates file
    hb.touch("battle", floor=8, detail="fighting boss", now=1050.0)
    data_after = json.loads(primary_file.read_text(encoding="utf-8"))
    assert data_after["progress_seq"] == 1
    assert data_after["scene"] == "battle"
    assert data_after["last_touch_at"] == 1050.0


def test_oscillation_verdict_dataclass() -> None:
    """Test OscillationVerdict default fields."""
    v = OscillationVerdict(action="ok")
    assert v.action == "ok"
    assert v.reason == ""
    assert v.pattern == ""
    assert v.window_events == []


def test_oscillation_breaker_f8_rapid_same_scene_spin() -> None:
    """Simulate Floor 8 3-second rapid battle loop triggering recover then abort."""
    breaker = OscillationBreaker(
        same_scene_max_hits=5,
        same_scene_window_sec=45.0,
        short_dispatch_sec=5.0,
        max_recoveries=1,
    )

    t = 1000.0
    # 4 quick dispatches should be ok
    for _ in range(4):
        v = breaker.record_dispatch("battle", duration_sec=3.0, floor=8, now=t)
        assert v.action == "ok"
        t += 3.0

    # 5th quick dispatch trips the breaker -> Stage 1: recover!
    v5 = breaker.record_dispatch("battle", duration_sec=3.0, floor=8, now=t)
    assert v5.action == "recover"
    assert v5.pattern == "rapid_same_scene"
    assert "Rapid same-scene spin detected" in v5.reason
    assert len(v5.window_events) == 5

    # Breaker window was cleared on recovery trip
    assert breaker.recovery_count == 1
    assert len(breaker.dispatches) == 0

    # Simulate continued spinning after recovery action fails
    t += 3.0
    for _ in range(4):
        v = breaker.record_dispatch("battle", duration_sec=3.0, floor=8, now=t)
        assert v.action == "ok"
        t += 3.0

    # 5th hit after recovery -> Stage 2: abort!
    v_abort = breaker.record_dispatch("battle", duration_sec=3.0, floor=8, now=t)
    assert v_abort.action == "abort"
    assert v_abort.pattern == "rapid_same_scene"
    assert breaker.recovery_count == 1


def test_oscillation_breaker_2_scene_ping_pong() -> None:
    """Simulate 2-scene rapid ping-pong deadlock (A, B, A, B, A, B)."""
    breaker = OscillationBreaker(
        pingpong_max_hits=6,
        pingpong_window_sec=60.0,
        short_dispatch_sec=5.0,  # pingpong short threshold = 5.0 * 2 = 10.0s
        max_recoveries=1,
    )

    t = 2000.0
    scenes = ["battle", "victory", "battle", "victory", "battle"]
    for sc in scenes:
        v = breaker.record_dispatch(sc, duration_sec=6.0, floor=5, now=t)
        assert v.action == "ok"
        t += 6.0

    # 6th dispatch completes 6-hit ping-pong
    v6 = breaker.record_dispatch("victory", duration_sec=6.0, floor=5, now=t)
    assert v6.action == "recover"
    assert v6.pattern == "pingpong"
    assert "2-scene ping-pong detected" in v6.reason
    assert len(v6.window_events) == 6


def test_oscillation_breaker_progress_reset() -> None:
    """Verify progress_advanced clears recovery count and dispatches window."""
    breaker = OscillationBreaker(same_scene_max_hits=5, max_recoveries=1)

    t = 3000.0
    for _ in range(4):
        breaker.record_dispatch("battle", duration_sec=3.0, floor=8, now=t)
        t += 3.0

    assert len(breaker.dispatches) == 4

    # Real progress occurs
    v_prog = breaker.record_dispatch("battle", duration_sec=3.0, floor=8, progress_advanced=True, now=t)
    assert v_prog.action == "ok"
    assert breaker.recovery_count == 0
    # Dispatches window has only the post-barrier event
    assert len(breaker.dispatches) == 1


def test_oscillation_breaker_no_false_positive_for_slow_or_diverse_scenes() -> None:
    """Verify normal longer battles or diverse scenes do not trip the breaker."""
    breaker = OscillationBreaker(
        same_scene_max_hits=5,
        short_dispatch_sec=5.0,
        pingpong_max_hits=6,
    )

    t = 4000.0
    # 5 dispatches of battle, but duration > short_dispatch_sec (e.g. 15s each)
    for _ in range(10):
        v = breaker.record_dispatch("battle", duration_sec=15.0, floor=3, now=t)
        assert v.action == "ok"
        t += 15.0

    # 3 distinct scenes in rotation: A, B, C, A, B, C...
    scenes = ["battle", "shop", "event"] * 4
    for sc in scenes:
        v = breaker.record_dispatch(sc, duration_sec=4.0, floor=3, now=t)
        assert v.action == "ok"
        t += 4.0


def test_check_heartbeat_staleness(tmp_path: Path) -> None:
    """Test heartbeat staleness checks for missing, normal, and extreme battle floors."""
    hb_file = tmp_path / "last_progress.json"

    # Case 1: Missing file
    stale, info = check_heartbeat_staleness(hb_file)
    assert not stale
    assert info["status"] == "missing"

    # Case 2: Corrupt file
    hb_file.write_text("NOT_JSON{[[", encoding="utf-8")
    stale, info = check_heartbeat_staleness(hb_file)
    assert not stale
    assert info["status"] == "corrupt"

    # Case 3: Normal floor (< 8), threshold = 480.0
    hb = ProgressHeartbeat(hb_file)
    hb.mark_progress("battle", floor=5, now=1000.0)

    # 400s elapsed -> not stale
    stale, info = check_heartbeat_staleness(hb_file, now=1400.0)
    assert not stale
    assert info["threshold_sec"] == 480.0
    assert info["stale_sec"] == 400.0

    # 500s elapsed -> stale
    stale, info = check_heartbeat_staleness(hb_file, now=1500.0)
    assert stale
    assert info["stale_sec"] == 500.0

    # Case 4: Extreme battle floor (>= 8), threshold = 720.0
    hb.mark_progress("battle", floor=8, now=2000.0)

    # 600s elapsed -> NOT stale for F8 battle (under 720s)
    stale, info = check_heartbeat_staleness(hb_file, now=2600.0)
    assert not stale
    assert info["threshold_sec"] == 720.0
    assert info["stale_sec"] == 600.0

    # 750s elapsed -> stale for F8 battle
    stale, info = check_heartbeat_staleness(hb_file, now=2750.0)
    assert stale
    assert info["threshold_sec"] == 720.0
    assert info["stale_sec"] == 750.0

    # Case 5: Floor >= 8 non-battle scene (e.g. mirror_map) uses default 480.0
    hb.mark_progress("mirror_map", floor=8, now=3000.0)
    stale, info = check_heartbeat_staleness(hb_file, now=3500.0)
    assert stale
    assert info["threshold_sec"] == 480.0


def test_handoff_packet_serialization_and_compactness(tmp_path: Path) -> None:
    """Test build_handoff_packet, write_handoff_packet, and compact size (< 3 KB)."""
    transitions = [
        {"seq": i, "scene": f"scene_{i}", "floor": i // 2 + 1, "timestamp": 1000.0 + i * 10} for i in range(25)
    ]

    packet = build_handoff_packet(
        mode="endless_15f",
        outcome="hopeless_settled",
        reason="Rapid same-scene spin on Floor 8 boss",
        max_floor=8,
        elapsed_sec=2450.5,
        battle_total_time=1820.0,
        telemetry={"nodes_cleared": 42, "cost": 120},
        health_gate={"floor_8": "warning"},
        last_progress={"floor": 8, "scene": "battle"},
        transitions=transitions,
        forensic_image_path="/tmp/forensic.png",
        timestamp=1700000000.0,
    )

    assert packet["schema_version"] == 1
    assert packet["mode"] == "endless_15f"
    assert packet["outcome"] == "hopeless_settled"
    assert packet["max_floor"] == 8
    # Retains only last 12 transitions
    assert len(packet["recent_transitions"]) == 12
    assert packet["recent_transitions"][0]["seq"] == 13
    assert packet["recent_transitions"][-1]["seq"] == 24

    dest = tmp_path / "packet.json"
    written = write_handoff_packet(dest, packet)
    assert written == dest
    assert dest.is_file()

    raw_bytes = dest.read_bytes()
    # Ensure compact size (< 3 KB = 3072 bytes, strictly < 4 KB requirement)
    assert len(raw_bytes) < 3072, f"Packet size {len(raw_bytes)} bytes exceeds 3 KB"

    # Round-trip verify
    loaded = json.loads(raw_bytes.decode("utf-8"))
    assert loaded["schema_version"] == 1
    assert loaded["outcome"] == "hopeless_settled"


def test_extreme_battle_imports_shared_markers() -> None:
    """Verify extreme_battle imports single-source-of-truth marker constants."""
    from module.expert import extreme_battle

    assert extreme_battle.NON_COMBAT_REJECT_MARKERS is NON_COMBAT_REJECT_MARKERS
    assert extreme_battle.VICTORY_SETTLEMENT_MARKERS_EN is VICTORY_SETTLEMENT_MARKERS_EN
    assert extreme_battle.VICTORY_SETTLEMENT_MARKERS_ZH is VICTORY_SETTLEMENT_MARKERS_ZH
    assert extreme_battle.SELECT_STRONG_MARKERS_EN is SELECT_STRONG_MARKERS_EN
    assert extreme_battle.SELECT_STRONG_MARKERS_ZH is SELECT_STRONG_MARKERS_ZH


def test_mirror_record_scene_dispatch_f8_spin(tmp_path: Path, monkeypatch) -> None:
    """Simulate Floor 8 3s battle hijack spin in Mirror runner: recover then abort."""
    from PIL import Image

    from module.automation import auto
    from module.config import TeamSetting
    from tasks.mirror.mirror import Mirror

    fake_img = Image.new("RGB", (200, 200), color=(10, 20, 30))
    monkeypatch.setattr(auto, "screenshot", fake_img)
    monkeypatch.setattr(auto, "take_screenshot", lambda: fake_img)
    monkeypatch.setattr(auto, "mouse_click", lambda *a, **kw: None)
    monkeypatch.setattr(auto, "sleep", lambda *a, **kw: None)
    monkeypatch.setattr(auto, "find_element", lambda *a, **kw: False)

    hb_file = tmp_path / "last_progress.json"
    m = Mirror(TeamSetting(), team_num=1)
    m.floor = 8
    m.progress_heartbeat = ProgressHeartbeat(hb_file, now=1000.0)

    # 4 short dispatches -> OK (returns False)
    t = 1000.0
    for _ in range(4):
        monkeypatch.setattr("time.time", lambda t_val=t: t_val)
        aborted = m._record_scene_dispatch("battle", 3.0, advanced=False, detail="boss loop")
        assert not aborted
        t += 3.0

    # 5th short dispatch -> trips recover (returns False, saves forensic jpg)
    monkeypatch.setattr("time.time", lambda t_val=t: t_val)
    aborted_recover = m._record_scene_dispatch("battle", 3.0, advanced=False, detail="boss loop")
    assert not aborted_recover
    assert m.oscillation_abort_reason is None
    assert m.last_forensic_image_path is not None
    assert Path(m.last_forensic_image_path).is_file()
    assert m.oscillation_breaker.recovery_count == 1

    # Simulate continued spinning after recovery action
    t += 3.0
    for _ in range(4):
        monkeypatch.setattr("time.time", lambda t_val=t: t_val)
        aborted = m._record_scene_dispatch("battle", 3.0, advanced=False, detail="boss loop")
        assert not aborted
        t += 3.0

    # 5th short dispatch after recovery -> trips abort (returns True, sets abort reason)
    monkeypatch.setattr("time.time", lambda t_val=t: t_val)
    aborted_final = m._record_scene_dispatch("battle", 3.0, advanced=False, detail="boss loop")
    assert aborted_final
    assert m.oscillation_abort_reason is not None
    assert "Rapid same-scene spin detected" in m.oscillation_abort_reason


def test_mirror_loop_stale_heartbeat_detection(tmp_path: Path, monkeypatch) -> None:
    """Test mirror_loop.py tick() detection of stale runner heartbeats."""
    from scripts.ops import mirror_loop

    run_dir = tmp_path / "run_test"
    run_dir.mkdir(parents=True)
    hb_file = run_dir / "last_progress.json"

    state_file = tmp_path / "loop_state.json"
    state = {
        "phase": "RUNNING",
        "run_dir": str(run_dir),
        "mode": "endless_15f",
    }
    state_file.write_text(json.dumps(state), encoding="utf-8")

    monkeypatch.setattr(mirror_loop, "STATE_PATH", state_file)
    monkeypatch.setattr(mirror_loop, "load_state", lambda: json.loads(state_file.read_text(encoding="utf-8")))
    monkeypatch.setattr(mirror_loop, "save_state", lambda s: state_file.write_text(json.dumps(s), encoding="utf-8"))
    monkeypatch.setattr(mirror_loop.wd, "scan_procs", lambda: ([1234], [5678]))
    monkeypatch.setattr(mirror_loop.wd, "kill_runner", lambda pids: None)
    monkeypatch.setattr(mirror_loop, "package_handoff", lambda s: tmp_path / "bundle.md")
    monkeypatch.setattr(mirror_loop, "dispatch_analyst", lambda s, b: True)
    monkeypatch.setattr(
        mirror_loop,
        "_run",
        lambda *a, **kw: type("Proc", (), {"returncode": 0, "stdout": "abc1234", "stderr": ""})(),
    )

    # 1. Missing last_progress.json -> stays RUNNING
    mirror_loop.tick()
    assert json.loads(state_file.read_text(encoding="utf-8"))["phase"] == "RUNNING"

    # 2. Fresh last_progress.json -> stays RUNNING
    hb = ProgressHeartbeat(hb_file, now=1000.0)
    hb.mark_progress("battle", floor=8, now=1000.0)
    monkeypatch.setattr(mirror_loop.time, "time", lambda: 1050.0)
    mirror_loop.tick()
    assert json.loads(state_file.read_text(encoding="utf-8"))["phase"] == "RUNNING"

    # 3. Stale last_progress.json (> 720s for floor 8 battle) -> triggers handoff & ANALYZING
    monkeypatch.setattr(mirror_loop.time, "time", lambda: 1850.0)  # 850s elapsed
    stopped_units: list[list[str]] = []
    monkeypatch.setattr(
        mirror_loop.subprocess,
        "run",
        lambda cmd, **kw: (stopped_units.append(cmd), type("Proc", (), {"returncode": 0})())[1],
    )

    mirror_loop.tick()
    final_state = json.loads(state_file.read_text(encoding="utf-8"))
    assert final_state["phase"] == "ANALYZING"
    assert (run_dir / "handoff_packet.json").is_file()
    pkt = json.loads((run_dir / "handoff_packet.json").read_text(encoding="utf-8"))
    assert pkt["outcome"] == "stuck_stale_heartbeat"
    assert (run_dir / "cycle_summary.json").is_file()

