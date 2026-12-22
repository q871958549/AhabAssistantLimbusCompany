"""Unit tests for anti-deadlock watchdog and automated-handoff core module."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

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
    compute_frame_signature,
    frame_signature_distance,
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
        same_scene_repeat_max=0,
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
    breaker = OscillationBreaker(same_scene_max_hits=5, same_scene_repeat_max=0, max_recoveries=1)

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
        v = breaker.record_dispatch("battle", duration_sec=15.0, floor=3, progress_advanced=True, now=t)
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


def test_timeout_packet_preserves_final_budget_without_duplicating_heartbeat(tmp_path: Path) -> None:
    history = [{"seq": i, "floor": 13, "scene": "extreme_battle", "timestamp": 1000.0 + i,
                "frame_sig": "a" * 32, "detail": "选牌回合" * 20} for i in range(20)]
    progress = {"detail": "floor 13 turn 32 (fallback_turn_submit)", "recent_transitions": history}
    final = {"floor": 13, "last_wave_turn": [2, 4, 21], "verified_advances": 16, "turn_advances": 22,
             "deadline_kind": "hard_limit", "deadline_reached": True, "hard_limit_remaining_sec": 0.0,
             "last_advance_age_sec": 24.22, "recent_wave_turns": [[2, 4, 20], [2, 4, 21]]}
    packet = build_handoff_packet(
        outcome="stuck_battle_timeout", last_progress=progress, last_battle=final,
        transitions=history, health_gate={"status": "healthy"}, telemetry={"battles_count": 0},
    )
    path = write_handoff_packet(tmp_path / "handoff.json", packet)
    assert path.stat().st_size < 3072
    saved = json.loads(path.read_text())
    assert saved["last_battle"] == {k: v for k, v in final.items() if k != "recent_wave_turns"}
    assert saved["last_progress"] == {"detail": progress["detail"]}
    assert [r["seq"] for r in saved["recent_transitions"]] == list(range(8, 20))
    assert saved["history_compacted"] is True
    assert len(progress["recent_transitions"]) == 20 and "frame_sig" in history[-1]
    assert "recent_wave_turns" in final
    stale = build_handoff_packet(outcome="stuck_stale_heartbeat", last_progress=progress, transitions=[])
    assert "last_battle" not in stale and stale["recent_transitions"][-1]["seq"] == 19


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
    monkeypatch.setattr(auto, "screenshot", Image.new("RGB", (200, 200), "black"))
    monkeypatch.setattr(auto, "take_monitor_screenshot", lambda *, gray, max_age: fake_img if not gray and not max_age else None)
    monkeypatch.setattr(auto, "take_screenshot", lambda: fake_img)
    monkeypatch.setattr(auto, "mouse_click", lambda *a, **kw: None)
    monkeypatch.setattr(auto, "sleep", lambda *a, **kw: None)
    monkeypatch.setattr(auto, "find_element", lambda *a, **kw: False)

    hb_file = tmp_path / "last_progress.json"
    m = Mirror(TeamSetting(), team_num=1)
    m.floor = 8
    m.progress_heartbeat = ProgressHeartbeat(hb_file, now=1000.0)
    m.oscillation_breaker = OscillationBreaker(same_scene_max_hits=5, same_scene_repeat_max=0)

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
    with Image.open(m.last_forensic_image_path) as fresh:
        assert fresh.getpixel((0, 0))[2] > 20
    monkeypatch.setattr(auto, "take_monitor_screenshot", lambda **kw: None)
    assert m._save_forensic_screenshot() is None
    assert m.last_forensic_image_path is None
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
    monkeypatch.setattr(mirror_loop, "LOG_PATH", tmp_path / "mirror_loop.log")
    monkeypatch.setattr(mirror_loop, "LOOP_DIR", tmp_path / "loop_dir")
    monkeypatch.setattr(mirror_loop, "ROOT", tmp_path)
    (tmp_path / "logs" / "ops").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(mirror_loop, "load_state", lambda: json.loads(state_file.read_text(encoding="utf-8")))
    monkeypatch.setattr(mirror_loop, "save_state", lambda s: state_file.write_text(json.dumps(s), encoding="utf-8"))
    monkeypatch.setattr(mirror_loop.wd, "scan_procs", lambda: ([1234], [5678]))
    monkeypatch.setattr(mirror_loop, "_owns_push", lambda state, pids: pids == [1234])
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


def test_frame_signature_and_distance() -> None:
    """(a) Test compute_frame_signature and frame_signature_distance."""
    import numpy as np
    from PIL import Image

    assert compute_frame_signature(None) == ""
    assert compute_frame_signature("invalid") == ""
    assert compute_frame_signature(np.zeros((0, 0), dtype=np.uint8)) == ""

    # Valid PIL Image
    pil_img = Image.new("RGB", (100, 100), (255, 0, 0))
    sig1 = compute_frame_signature(pil_img)
    assert len(sig1) == 32
    assert int(sig1, 16) >= 0

    # Valid NumPy Array
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    arr[50:, :] = 255
    sig2 = compute_frame_signature(arr)
    assert len(sig2) == 32

    # Distances
    assert frame_signature_distance(sig1, sig1) == 0
    assert frame_signature_distance(sig1, sig2) > 0
    assert frame_signature_distance("", sig1) == 128
    assert frame_signature_distance(sig1, "xyz") == 128


def test_slow_14s_ego_gift_repeat_loop_recover_and_abort() -> None:
    """(b) Test slow 14s ego_gift repeat loop tripping recover at #4 and abort at #6."""
    breaker = OscillationBreaker(
        same_scene_repeat_max=4,
        same_scene_repeat_window_sec=180.0,
        max_recoveries=1,
    )

    t = 1000.0
    # Dispatches 1, 2, 3: ok
    for _ in range(3):
        v = breaker.record_dispatch("ego_gift", duration_sec=14.0, floor=9, now=t)
        assert v.action == "ok"
        t += 14.0

    # Dispatch 4: trips recover
    v4 = breaker.record_dispatch("ego_gift", duration_sec=14.0, floor=9, now=t)
    assert v4.action == "recover"
    assert v4.pattern == "same_scene_repeat"
    assert breaker.recovery_count == 1
    t += 14.0

    # Dispatch 5: first post-recovery dispatch -> ok
    v5 = breaker.record_dispatch("ego_gift", duration_sec=14.0, floor=9, now=t)
    assert v5.action == "ok"
    t += 14.0

    # Dispatch 6: second post-recovery dispatch -> abort!
    v6 = breaker.record_dispatch("ego_gift", duration_sec=14.0, floor=9, now=t)
    assert v6.action == "abort"
    assert v6.pattern == "same_scene_repeat"


@pytest.mark.parametrize("language,words,expected,identified", [
    ("zh_cn", ["白 棉 花", "稀有"], True, "zh_cn"),
    ("zh_cn", ["white", "护腕", "护腕"], False, "zh_cn"),
    ("en", ["WHITE", "Gossypium"], True, "en"),
    ("en", ["gos sy pium"], True, "en"),
    ("en", ["白棉花"], False, "en"),
    (None, ["我的饰品", "WHITE"], False, "zh_cn"),
    (None, ["WHITE"], True, "en"),
    (None, ["白 棉花"], True, "zh_cn"),
    (None, [], False, None),
])
def test_language_filter_keeps_ordered_ocr_lines_once(monkeypatch, language, words, expected, identified):
    from types import SimpleNamespace

    from PIL import Image

    from module.automation import auto
    from module.ocr import ocr
    from utils.path_manager import path_manager

    reads = []

    def recognize(image):
        reads.append(image.size)
        return SimpleNamespace(txts=words, boxes=[[[2, 4], [4, 4], [4, 6], [2, 6]]] * len(words))

    monkeypatch.setattr(ocr, "run", recognize)
    monkeypatch.setattr(auto, "screenshot", Image.new("L", (140, 140)))
    monkeypatch.setattr(auto, "check_stop", lambda: None)
    monkeypatch.setattr(path_manager, "current_language", language)
    monkeypatch.setattr(path_manager, "set_language", lambda name, **kw: setattr(path_manager, "current_language", name))
    monkeypatch.setattr(path_manager, "eliminate_zh_cn_paths", lambda: False)
    lines = ["previous"]
    result = auto.find_language_text("白棉花", ["white", "gossypium"], (15, 15, 95, 115), lines_out=lines)
    assert result == ([3., 5.] if expected else False)
    assert lines == words and reads == [(80, 100)]
    assert path_manager.current_language == identified


@pytest.mark.parametrize("skip_white", [True, False])
@pytest.mark.parametrize("ratio,count", [
    ("0/2", 2), ("0 / 3", 3), ("02", 2), ("选择 02", 2), ("择0 2", 2), ("Select 02", 2),
    ("", 1), ("无", 1), ("1202", 1), ("2026", 1), ("编号02", 1),
])
def test_expert_cards_filter_and_score_the_same_read(monkeypatch, skip_white, ratio, count):
    from types import SimpleNamespace

    from PIL import Image

    from module.ocr import ocr
    from tasks.mirror import mirror as mod
    from utils.path_manager import path_manager

    run = mod.Mirror.__new__(mod.Mirror)
    run.floor = 10
    reads, proposals = [], []
    cards = [["护腕", "追加的苦难", "最大体力+5%", "最大体力+5%"],
             ["白 棉花"], ["被扣留的颂歌"], ["1B型八角螺栓"]]
    frame = Image.new("L", (2560, 1440))
    buttons = [(286+529*i, 591) for i in range(4)]
    for i, (x, y) in enumerate(buttons):
        frame.putpixel((x-50, y-300), i+1)

    def recognize(image):
        marker = image.getpixel((0, 0))
        reads.append(marker)
        lines = cards[marker-1] if marker else ([ratio] if ratio else [])
        return SimpleNamespace(txts=lines, boxes=[[[2, 4], [4, 4], [4, 6], [2, 6]]] * len(lines))

    def score(**kwargs):
        proposals.append(kwargs)
        return []

    run.expert_advisor = SimpleNamespace(is_enabled=True, choose_trial_gift_order=score)
    monkeypatch.setattr(mod.auto, "screenshot", frame)
    monkeypatch.setattr(mod.auto, "check_stop", lambda: None)
    monkeypatch.setattr(mod.auto, "mouse_click", lambda *a: pytest.fail("no recommendation"))
    monkeypatch.setattr(mod.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mod.cfg, "not_skip_whitegossypium", not skip_white)
    monkeypatch.setattr(path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(ocr, "run", recognize)
    monkeypatch.setattr(mod.ImageUtils, "load_image", lambda *_: object())
    monkeypatch.setattr(mod.ImageUtils, "get_bbox", lambda *_: (2220, 1100, 2350, 1200))
    assert run._try_expert_trial_pick(buttons, 1) == (False, True)
    assert reads == [1, 2, 3, 4, 0]
    assert len(proposals) == 1 and proposals[0]["pick_count"] == count
    expected = [cards[i] for i in range(4) if i != 1 or not skip_white]
    assert [row["trial_text"] for row in proposals[0]["cards"]] == ["\n".join(lines) for lines in expected]
    assert [row["gift_name"] for row in proposals[0]["cards"]] == [lines[0] for lines in expected]


def test_try_expert_trial_pick_closed_loop_recording(monkeypatch: pytest.MonkeyPatch) -> None:
    """(c) Test _try_expert_trial_pick does NOT record picked trial if exit fails, and records once on exit."""
    from unittest.mock import MagicMock

    from tasks.mirror.mirror import Mirror

    # Create dummy Mirror instance without full constructor
    mirror = object.__new__(Mirror)
    mirror.floor = 8
    mirror._last_gift_pick_exited = False

    advisor = MagicMock()
    advisor.is_enabled = True
    advisor.choose_trial_gift_order.return_value = [0, 1]
    recorded_calls = []
    advisor.record_picked_trial.side_effect = lambda *a, **kw: recorded_calls.append((a, kw))
    mirror.expert_advisor = advisor

    from module.automation import auto

    # Mock OCR and element finding
    monkeypatch.setattr(auto, "find_language_text", lambda *a, **kw: None)
    monkeypatch.setattr(auto, "find_text_element", lambda *a, **kw: ["选择 0/2"])
    monkeypatch.setattr(auto, "mouse_click", lambda *a, **kw: None)
    monkeypatch.setattr(auto, "sleep", lambda *a, **kw: None)
    monkeypatch.setattr(auto, "take_screenshot", lambda *a, **kw: None)
    monkeypatch.setattr(mirror, "_extract_trial_card_fields", lambda texts: ("TestGift", "TestTrial", True))

    acquire_card = [(286, 591), (815, 591), (1344, 591), (1873, 591)]

    # Case 1: Page fails to exit (acquire_ego_gift_card remains visible)
    monkeypatch.setattr(auto, "click_element", lambda *a, **kw: False)
    monkeypatch.setattr(auto, "find_element", lambda target, **kw: [(100, 100)] if "acquire_ego_gift_card" in target else None)

    handled, page_exited = mirror._try_expert_trial_pick(acquire_card, my_scale=1.0)
    assert handled is True
    assert page_exited is False
    assert mirror._last_gift_pick_exited is False
    assert len(recorded_calls) == 0, f"Expected 0 recorded trials on failed exit, got {len(recorded_calls)}"

    # Case 2: two observed selections, then a clean exit.
    from utils.image_utils import ImageUtils

    ratios = iter(["0/2", "1/2", "2/2"])
    monkeypatch.setattr(ImageUtils, "load_image", lambda *_: object())
    monkeypatch.setattr(ImageUtils, "get_bbox", lambda *_: (2220, 1100, 2350, 1200))
    monkeypatch.setattr(auto, "find_text_element", lambda *a, **kw:
                        [next(ratios)] if kw["my_crop"][0] > 2000 else ["TestGift"])
    monkeypatch.setattr(auto, "take_screenshot", lambda **kw: object())
    monkeypatch.setattr(auto, "click_element", lambda *a, **kw: True)
    monkeypatch.setattr(auto, "find_element", lambda target, **kw: None)

    handled, page_exited = mirror._try_expert_trial_pick(acquire_card, my_scale=1.0)
    assert handled is True
    assert page_exited is True
    assert mirror._last_gift_pick_exited is True
    assert len(recorded_calls) == 2, f"Expected 2 recorded trials on successful exit, got {len(recorded_calls)}"


@pytest.mark.parametrize("initial,counts,submitted,receipt,expected", [
    ("2/2", [], True, True, []),
    ("1/1", [], True, False, []),
    ("0/2", ["1/2", "2/2"], False, False, []),
    ("0/2", ["1/2", "2/2"], True, False, ["护腕", "虔诚"]),
    ("0/2", ["0/2", "1/2"], True, True, []),
    ("0/2", ["1/2", "2/3"], True, True, []),
    ("0/2", ["1/2", ""], True, True, []),
    ("0/2", ["0/2", "0/2"], True, True, []),
    ("0/2", ["1/3", "2/3"], True, True, []),
    ("0/2", ["2/2"], True, False, []),
    ("1/2", ["2/2"], True, False, ["护腕"]),
    ("1/2", [""], True, False, []),
    ("", [""], True, False, []),
    ("", [""], True, True, ["护腕"]),
    ("", [""], False, True, []),
    ("", ["1/1"], True, True, ["护腕"]),
    ("", ["1/1"], True, False, []),
])
def test_trial_attributes_only_new_choices_after_confirmation(monkeypatch, initial, counts, submitted, receipt, expected):
    from unittest.mock import MagicMock

    from tasks.mirror import mirror

    run = mirror.Mirror.__new__(mirror.Mirror)
    run.floor = 5
    advisor = run.expert_advisor = MagicMock()
    advisor.is_enabled = True
    advisor.choose_trial_gift_order.return_value = [0, 1]
    frames = iter([initial, *counts])
    cards = [(286, 591), (815, 591)]
    clicked = []

    def read(text, *, my_crop, only_text=False):
        if not only_text:
            return False
        if my_crop[0] > 2000:
            return [next(frames)]
        return ["护腕" if my_crop[0] < 700 else "虔诚", "追加的苦难", "基础威力+1"]

    def click(target, **kw):
        if isinstance(target, list):
            return False
        return receipt if "ego_gift_get_confirm" in target else submitted

    monkeypatch.setattr(mirror.cfg, "not_skip_whitegossypium", True)
    monkeypatch.setattr(mirror.ImageUtils, "load_image", lambda *_: object())
    monkeypatch.setattr(mirror.ImageUtils, "get_bbox", lambda *_: (2220, 1100, 2350, 1200))
    monkeypatch.setattr(mirror.auto, "find_text_element", read)
    monkeypatch.setattr(mirror.auto, "mouse_click", lambda *pos: clicked.append(pos))
    monkeypatch.setattr(mirror.auto, "click_element", click)
    monkeypatch.setattr(mirror.auto, "sleep", lambda *_: None)
    monkeypatch.setattr(mirror.auto, "take_screenshot", lambda: object())
    monkeypatch.setattr(mirror.auto, "find_element", lambda *a, **kw: None)
    assert run._try_expert_trial_pick(cards, 1) == (True, True)
    assert [call.args[0] for call in advisor.record_picked_trial.call_args_list] == expected
    if initial in ("1/1", "2/2"):
        assert not clicked
        advisor.choose_trial_gift_order.assert_not_called()


@pytest.mark.parametrize("missing", ["selected", "restored", "exit"])
def test_truncated_trial_capture_stops_before_using_stale_controls(monkeypatch, missing):
    from unittest.mock import MagicMock

    from tasks.mirror import mirror

    run = mirror.Mirror.__new__(mirror.Mirror)
    run.floor = 5
    run.expert_advisor = MagicMock()
    run.expert_advisor.choose_trial_gift_order.return_value = [0, 1]
    ratios = iter(["1/2", "0/2"] if missing == "restored" else ["0/1", "1/1"])
    frames = iter([None] if missing == "selected" else [object(), None])
    inputs = []
    def read(*a, my_crop, **kw):
        return [next(ratios)] if my_crop[0] > 2000 else ["护腕"]

    monkeypatch.setattr(mirror.cfg, "not_skip_whitegossypium", True)
    monkeypatch.setattr(mirror.ImageUtils, "load_image", lambda *_: object())
    monkeypatch.setattr(mirror.ImageUtils, "get_bbox", lambda *_: (2220, 1100, 2350, 1200))
    monkeypatch.setattr(mirror.auto, "find_text_element", read)
    monkeypatch.setattr(mirror.auto, "mouse_click", lambda *a: inputs.append("card"))
    monkeypatch.setattr(mirror.auto, "sleep", lambda *a: None)
    monkeypatch.setattr(mirror.auto, "click_element", lambda target, **kw: inputs.append(target) or True)
    monkeypatch.setattr(mirror.auto, "take_screenshot", lambda: next(frames))
    assert run._try_expert_trial_pick([(286, 591), (815, 591)], 1) == (True, False)
    assert inputs == {"selected": ["card"], "restored": ["card", "card"],
                      "exit": ["card", "mirror/road_in_mir/acquire_ego_gift_select_assets.png"]}[missing]
    run.expert_advisor.record_picked_trial.assert_not_called()


def test_mirror_loop_code_drift_hot_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """(d) Test mirror_loop safe-boundary code-drift hot-reload (triggers on theme_pack, skips on battle)."""
    from scripts.ops import mirror_loop

    state_file = tmp_path / "loop_state.json"
    run_dir = tmp_path / "run_test"
    run_dir.mkdir(parents=True, exist_ok=True)
    hb_file = run_dir / "last_progress.json"

    state = {
        "phase": "RUNNING",
        "runner_git_head": "oldhead1",
        "run_dir": str(run_dir),
    }
    state_file.write_text(json.dumps(state), encoding="utf-8")

    monkeypatch.setattr(mirror_loop, "STATE_PATH", state_file)
    monkeypatch.setattr(mirror_loop, "LOG_PATH", tmp_path / "mirror_loop.log")
    monkeypatch.setattr(mirror_loop, "LOOP_DIR", tmp_path / "loop_dir")
    monkeypatch.setattr(mirror_loop, "ROOT", tmp_path)
    (tmp_path / "logs" / "ops").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(mirror_loop, "load_state", lambda: json.loads(state_file.read_text(encoding="utf-8")))
    monkeypatch.setattr(mirror_loop, "save_state", lambda s: state_file.write_text(json.dumps(s), encoding="utf-8"))
    monkeypatch.setattr(mirror_loop.wd, "scan_procs", lambda: ([1234], [5678]))
    monkeypatch.setattr(mirror_loop, "_owns_push", lambda state, pids: pids == [1234])
    monkeypatch.setattr(mirror_loop.wd, "kill_runner", lambda pids: None)
    monkeypatch.setattr(mirror_loop, "_current_git_head", lambda: "newhead2")

    relaunched: list[dict[str, Any]] = []
    monkeypatch.setattr(
        mirror_loop,
        "_launch_runner",
        lambda s, resume_floor=None: (relaunched.append({"resume_floor": resume_floor}), True)[1],
    )

    # 1. Scene is 'battle' -> unsafe boundary, hot-reload must SKIP!
    hb_data_battle = {
        "scene": "battle",
        "floor": 8,
        "last_progress_at": 1000.0,
        "last_touch_at": 1000.0,
    }
    hb_file.write_text(json.dumps(hb_data_battle), encoding="utf-8")
    monkeypatch.setattr(mirror_loop.time, "time", lambda: 1010.0)

    mirror_loop.tick()
    assert len(relaunched) == 0, "Hot-reload should NOT trigger during battle!"
    s = json.loads(state_file.read_text(encoding="utf-8"))
    assert s["runner_git_head"] == "oldhead1"

    # 2. Scene is 'theme_pack' -> safe boundary, hot-reload MUST trigger!
    hb_data_tp = {
        "scene": "theme_pack",
        "floor": 9,
        "last_progress_at": 1000.0,
        "last_touch_at": 1000.0,
    }
    hb_file.write_text(json.dumps(hb_data_tp), encoding="utf-8")

    mirror_loop.tick()
    assert len(relaunched) == 1, "Hot-reload MUST trigger on theme_pack!"
    assert relaunched[0]["resume_floor"] == 9
    s = json.loads(state_file.read_text(encoding="utf-8"))
    assert s["runner_git_head"] == "newhead2"


def test_record_turn_progress_advances_staleness_and_prevents_false_kill(tmp_path: Path) -> None:
    """Active multi-turn battle refreshes ProgressHeartbeat so >480s battles are NOT falsely killed."""
    hb_file = tmp_path / "last_progress.json"
    hb = ProgressHeartbeat(hb_file, now=1000.0, modules_before=72)
    hb.mark_progress("battle", floor=7, detail="Entered F7 Boss", now=1000.0)

    # After 450s: not stale yet (< 480.0s threshold)
    is_stale, info = check_heartbeat_staleness(hb_file, now=1450.0)
    assert not is_stale
    assert info["modules_before"] == 72
    assert info["stale_sec"] == 450.0

    # Turn 1 progresses at 1460.0
    sig1 = "a" * 32
    assert hb.record_turn_progress("battle", floor=7, turn=1, action="turn_submit", frame_sig=sig1, now=1460.0)
    assert hb.last_progress_at == 1460.0

    # At 1545.59s (545.59s since battle entered - where old watchdog killed run_20261212_070454)
    # With turn-level heartbeat: stale_sec is only 1545.59 - 1460.0 = 85.59s << 480.0s -> NOT STALE!
    is_stale, info = check_heartbeat_staleness(hb_file, now=1545.59)
    assert not is_stale
    assert info["stale_sec"] == 85.59

    # Turn 2 progresses at 1550.0
    sig2 = "b" * 32
    assert hb.record_turn_progress("battle", floor=7, turn=2, action="turn_submit", frame_sig=sig2, now=1550.0)
    assert hb.last_progress_at == 1550.0

    # If game freezes at 1550.0 and no more turns are submitted:
    # At 2031.0s (481.0s since last turn progress): watchdog catches the REAL deadlock!
    is_stale, info = check_heartbeat_staleness(hb_file, now=2031.0)
    assert is_stale
    assert info["stale_sec"] == 481.0


def test_record_turn_progress_guards_and_anti_oscillation(tmp_path: Path) -> None:
    """Turn progress suppresses duplicate turns, static frame freezes, and >30min infinite loops."""
    hb_file = tmp_path / "last_progress.json"
    hb = ProgressHeartbeat(hb_file, now=1000.0)
    hb.mark_progress("battle", floor=7, now=1000.0)

    sig1 = "0123456789abcdef0123456789abcdef"
    # Turn 1 succeeds
    assert hb.record_turn_progress("battle", floor=7, turn=1, frame_sig=sig1, now=1010.0)

    # Duplicate turn 1 is suppressed
    assert not hb.record_turn_progress("battle", floor=7, turn=1, frame_sig=sig1, now=1015.0)

    # Identical frame signature repeated 4 times triggers anti-oscillation suppression
    assert hb.record_turn_progress("battle", floor=7, turn=2, frame_sig=sig1, now=1020.0)
    assert hb.record_turn_progress("battle", floor=7, turn=3, frame_sig=sig1, now=1030.0)
    assert hb.record_turn_progress("battle", floor=7, turn=4, frame_sig=sig1, now=1040.0)
    assert not hb.record_turn_progress("battle", floor=7, turn=5, frame_sig=sig1, now=1050.0)

    # Frame signature changes -> allowed again
    sig2 = "fedcba9876543210fedcba9876543210"
    assert hb.record_turn_progress("battle", floor=7, turn=6, frame_sig=sig2, now=1060.0)

    # Single battle exceeding 1800s (30 min) is suppressed
    assert not hb.record_turn_progress("battle", floor=7, turn=7, frame_sig=sig2, now=2850.0)


def test_battle_fight_turn_progress_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Battle.fight() dispatches on_turn_progress on verified turns after animation."""
    import importlib
    from types import SimpleNamespace

    battle_mod = importlib.import_module("tasks.battle.battle")
    Battle = battle_mod.Battle

    b = Battle(is_tool=True)
    b.INIT_CHANCE = 3

    select_states = [True, False, True, False]
    state_idx = 0

    def mock_is_select(allow_ocr=True):
        nonlocal state_idx
        if state_idx < len(select_states):
            val = select_states[state_idx]
            state_idx += 1
            return val
        b.running = False
        return False

    dispatched_turns: list[tuple[int, str]] = []

    def on_progress(turn: int, action: str, sig: str) -> None:
        dispatched_turns.append((turn, action))
        if len(dispatched_turns) >= 2:
            b.running = False

    fake_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    fake_auto = SimpleNamespace(
        screenshot=fake_frame,
        take_screenshot=lambda: fake_frame,
        get_restore_time=lambda: None,
        find_element=lambda *_a, **_kw: None,
        click_element=lambda *_a, **_kw: False,
        mouse_click=lambda *_a, **_kw: None,
        mouse_to_blank=lambda *_a, **_kw: None,
        key_press=lambda *_a, **_kw: None,
    )

    monkeypatch.setattr(battle_mod, "auto", fake_auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda *_a: None)
    monkeypatch.setattr(battle_mod, "retry", lambda: True)
    monkeypatch.setattr(b, "_is_select_phase_active", mock_is_select)
    monkeypatch.setattr(b, "_battle_operation", lambda **_kw: True)
    monkeypatch.setattr(b, "_dismiss_battle_detail_drawer_if_present", lambda: False)

    b.fight(on_turn_progress=on_progress)

    # Exactly 2 verified turns dispatched: turn 1 then turn 2 (after animation)
    assert dispatched_turns == [(1, "turn_submit"), (2, "turn_submit")]


def test_extreme_battle_turn_progress_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_extreme_battle() dispatches on_turn_progress on turn submit."""
    import module.expert.extreme_battle as eb

    dispatched: list[tuple[int, str]] = []

    def on_progress(turn: int, action: str, sig: str) -> None:
        dispatched.append((turn, action))

    fake_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **_kw: fake_img)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *_a, **_kw: "select")
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_a, **_kw: [])
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_a, **_kw: ("1/1", "1"))
    monkeypatch.setattr(eb.auto.input_handler, "key_press", lambda *_a, **_kw: None)

    cfg = eb.ExtremeBattleConfig(max_turns=2, turn_poll_timeout_sec=1.0)
    summary = eb.run_extreme_battle(floor=8, config=cfg, on_turn_progress=on_progress)

    assert summary.turns >= 1
    assert len(dispatched) >= 1
    assert dispatched[0][0] == 1
    assert dispatched[0][1] == "turn_submit"


def test_mirror_loop_infra_strikes_persistence_and_progress_reset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test mirror_loop infra_strikes persist across STARTING/RUNNING cycles to STALLED, and reset on progress."""
    from scripts.ops import mirror_loop

    state_file = tmp_path / "loop_state.json"
    run_dir = tmp_path / "run_test"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_file = run_dir / "cycle_summary.json"

    state = {
        "phase": "STARTING",
        "run_dir": str(run_dir),
    }
    state_file.write_text(json.dumps(state), encoding="utf-8")

    monkeypatch.setattr(mirror_loop, "STATE_PATH", state_file)
    monkeypatch.setattr(mirror_loop, "LOG_PATH", tmp_path / "mirror_loop.log")
    monkeypatch.setattr(mirror_loop, "LOOP_DIR", tmp_path / "loop_dir")
    monkeypatch.setattr(mirror_loop, "ROOT", tmp_path)
    monkeypatch.setattr(mirror_loop, "load_state", lambda: json.loads(state_file.read_text(encoding="utf-8")))
    monkeypatch.setattr(mirror_loop, "save_state", lambda s: state_file.write_text(json.dumps(s), encoding="utf-8"))
    monkeypatch.setattr(mirror_loop, "ensure_game_and_start", lambda s: True)

    notifications = []
    monkeypatch.setattr(mirror_loop, "notify_executor", lambda msg: notifications.append(msg))

    now = 1000.0
    monkeypatch.setattr(mirror_loop.time, "time", lambda: now)

    # Cycle 1: STARTING -> RUNNING -> dead with lobby_ocr_failed
    monkeypatch.setattr(mirror_loop.wd, "scan_procs", lambda: ([], [5678]))
    mirror_loop.tick()
    s = json.loads(state_file.read_text(encoding="utf-8"))
    assert s["phase"] == "RUNNING"

    summary_file.write_text(json.dumps({"outcome": "lobby_ocr_failed"}), encoding="utf-8")
    monkeypatch.setattr(mirror_loop.wd, "scan_procs", lambda: ([], [5678]))  # runner dead
    mirror_loop.tick()
    s = json.loads(state_file.read_text(encoding="utf-8"))
    assert s["phase"] == "STARTING"
    assert s.get("infra_strikes") == 1

    # Mixed failure types still use the global three-strike ceiling.
    summary_file.write_text(json.dumps({"outcome": "display_lost"}), encoding="utf-8")
    mirror_loop.tick()
    s = json.loads(state_file.read_text(encoding="utf-8"))
    assert s["phase"] == "RUNNING"
    assert s.get("infra_strikes") == 1  # Crucial: NOT wiped on launch!

    mirror_loop.tick()
    s = json.loads(state_file.read_text(encoding="utf-8"))
    assert s["phase"] == "STARTING"
    assert s.get("infra_strikes") == 2

    summary_file.write_text(json.dumps({"outcome": "lobby_ocr_failed"}), encoding="utf-8")
    mirror_loop.tick()
    mirror_loop.tick()
    s = json.loads(state_file.read_text(encoding="utf-8"))
    assert s["phase"] == "STALLED"
    assert s.get("infra_strikes") == 3
    assert len(notifications) == 1
    assert "基建类失败连击 3 次" in notifications[0]

    monkeypatch.setattr(mirror_loop, "_owns_push", lambda state, pids: pids == [1234])
    # Verify progress_seq >= 2 clears strikes
    s["phase"] = "RUNNING"
    s["infra_strikes"] = 2
    state_file.write_text(json.dumps(s), encoding="utf-8")
    monkeypatch.setattr(mirror_loop.wd, "scan_procs", lambda: ([1234], [5678]))
    hb_file = run_dir / "last_progress.json"
    hb_file.write_text(json.dumps({"progress_seq": 2}), encoding="utf-8")
    mirror_loop.tick()
    s = json.loads(state_file.read_text(encoding="utf-8"))
    assert "infra_strikes" not in s


@pytest.mark.usefixtures("golden_1440p")
def test_try_expert_trial_pick_toggle_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test _try_expert_trial_pick starting at 1/2 restores card if clicking it toggles to 0/2."""
    from unittest.mock import MagicMock

    from module.automation import auto
    from tasks.mirror.mirror import Mirror

    mirror = object.__new__(Mirror)
    mirror.floor = 7
    mirror._last_gift_pick_exited = False

    advisor = MagicMock()
    advisor.is_enabled = True
    advisor.choose_trial_gift_order.return_value = [0, 1, 2, 3]
    recorded_calls = []
    advisor.record_picked_trial.side_effect = lambda *a, **kw: recorded_calls.append((a, kw))
    mirror.expert_advisor = advisor

    monkeypatch.setattr(auto, "find_language_text", lambda *a, **kw: None)
    monkeypatch.setattr(mirror, "_extract_trial_card_fields", lambda texts: ("TestGift", "TestTrial", True))
    monkeypatch.setattr(auto, "sleep", lambda *a: None)
    monkeypatch.setattr(auto, "take_screenshot", lambda *a, **kw: object())

    acquire_card = [(286, 591), (815, 591), (1344, 591), (1873, 591)]

    clicked_coords: list[tuple[int, int]] = []
    monkeypatch.setattr(auto, "mouse_click", lambda x, y: clicked_coords.append((x, y)))

    # Ratio simulation for select_bbox:
    # 0: initial ratio -> 1/2
    # 1: after clicking card 0 -> toggles OFF to 0/2!
    # 2: after clicking card 1 -> reaches 2/2!
    ratio_sequence = [
        ["选择 1/2"],
        ["选择 0/2"],
        ["选择 2/2"],
    ]
    seq_idx = 0

    def mock_find_text(targets, **kw):
        nonlocal seq_idx
        crop = kw.get("my_crop")
        # Only answer ratio queries for select_bbox (x > 2000)
        if crop and crop[0] > 2000:
            if kw.get("only_text"):
                if seq_idx < len(ratio_sequence):
                    res = ratio_sequence[seq_idx]
                    seq_idx += 1
                    return res
                return ["选择 2/2"]
            return []
        # Normal card text queries
        if kw.get("only_text"):
            return ["TestGift", "TestTrial"]
        return []

    monkeypatch.setattr(auto, "find_text_element", mock_find_text)
    monkeypatch.setattr(auto, "click_element", lambda *a, **kw: True)
    monkeypatch.setattr(auto, "find_element", lambda target, **kw: None)

    handled, page_exited = mirror._try_expert_trial_pick(acquire_card, my_scale=1.0)
    assert handled is True
    assert page_exited is True
    assert mirror._last_gift_pick_exited is True

    # Card 0 clicked twice (toggle off + restore), card 1 clicked once (1/2 -> 2/2)
    assert clicked_coords == [acquire_card[0], acquire_card[0], acquire_card[1]]
    assert len(recorded_calls) == 1
    assert recorded_calls[0][0][0] == "TestGift"


def test_run_mirror_cycle_detect_in_dungeon_resume_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test _detect_in_dungeon_resume_scene detects in-dungeon scene and auto-resume triggers."""
    from types import SimpleNamespace

    from scripts.ops import run_mirror_cycle

    rt = run_mirror_cycle._load_runtime()
    monkeypatch.setattr(
        rt["ScreenShot"],
        "take_screenshot",
        lambda gray=False: SimpleNamespace(convert=lambda mode: np.zeros((100, 100, 3), dtype=np.uint8)),
    )

    import module.expert.screen_state as ss
    monkeypatch.setattr(ss, "classify_mirror_screen", lambda bgr: SimpleNamespace(scene="ego_gift"))

    scene = run_mirror_cycle._detect_in_dungeon_resume_scene()
    assert scene == "ego_gift"


def test_resolve_analyst_session_strict_pin_and_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test resolve_analyst_session prioritizes pinned ID, then title='分析官', and rejects mis-routing."""
    from scripts.ops import mirror_loop

    mock_agents = [
        {
            "orcaSessionId": "financial-111",
            "agent": "antigravity",
            "kind": "chat",
            "title": "财务专员",
            "repo": "AALC",
            "updatedAt": 1000,
        },
        {
            "orcaSessionId": "porter-222",
            "agent": "antigravity",
            "kind": "chat",
            "title": "搬运工",
            "repo": "AALC",
            "updatedAt": 2000,
        },
        {
            "orcaSessionId": "analyst-333",
            "agent": "antigravity",
            "kind": "chat",
            "title": "分析官",
            "repo": "AALC",
            "updatedAt": 1500,
        },
    ]

    monkeypatch.setattr(mirror_loop, "LOG_PATH", tmp_path / "loop.log")
    monkeypatch.setattr(mirror_loop, "_orca_json", lambda cmd: {"result": {"agents": mock_agents}})

    # Case 1: Pinned analyst_session_id exists -> returns pinned ID
    monkeypatch.setattr(mirror_loop, "load_config", lambda: {"analyst_session_id": "analyst-333"})
    assert mirror_loop.resolve_analyst_session() == "analyst-333"

    # Case 2: No pinned config -> resolves by title '分析官' (never porter/financial even if newer!)
    monkeypatch.setattr(mirror_loop, "load_config", lambda: {})
    assert mirror_loop.resolve_analyst_session() == "analyst-333"

    # Case 3: Only financial & porter exist, no analyst -> returns None (refuses mis-routing!)
    monkeypatch.setattr(
        mirror_loop,
        "_orca_json",
        lambda cmd: {"result": {"agents": [mock_agents[0], mock_agents[1]]}},
    )
    assert mirror_loop.resolve_analyst_session() is None


def test_package_handoff_recovers_commit_from_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When state lacks commit_at_launch, package_handoff recovers commit from summary or falls back cleanly."""
    import subprocess

    from scripts.ops import mirror_loop

    run_dir = tmp_path / "run_20261212_153944"
    run_dir.mkdir(parents=True)
    summary_file = run_dir / "cycle_summary.json"
    summary_file.write_text(json.dumps({"outcome": "stuck", "commit": "4d902f91abc"}), encoding="utf-8")

    monkeypatch.setattr(mirror_loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(mirror_loop, "LOG_PATH", tmp_path / "loop.log")
    monkeypatch.setattr(mirror_loop, "latest_summary", lambda s: {"outcome": "stuck"})
    monkeypatch.setattr(mirror_loop, "_run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "4d902f9 test", ""))

    state = {"run_dir": str(run_dir)}
    bundle_path = mirror_loop.package_handoff(state)
    assert bundle_path is not None
    content = bundle_path.read_text(encoding="utf-8")
    assert "4d902f91abc" in content


def test_find_language_text_does_not_flip_to_en_when_cjk_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """中文界面包含英文徽标（如 !CHAINBATTLE! / line）时，find_language_text 绝不能误切 en 并淘汰 zh_cn 路径。"""
    from module.automation import auto
    from utils.path_manager import path_manager

    prev_paths = path_manager.active_paths.copy()
    prev_dark = path_manager.is_dark_eliminated
    prev_zh = path_manager.is_zh_cn_eliminated
    prev_theme = path_manager.current_theme
    prev_lang = path_manager.current_language

    try:
        # Case 1: CJK + English badge on an unknown F11 pack -> lock zh_cn, never eliminate zh_cn!
        path_manager.initialize_paths(reset_eliminations=True)
        monkeypatch.setattr(
            auto,
            "_run_ocr_for_text",
            lambda **_kw: {"!CHAINBATTLE! 长线战斗 无洗成为血": (100, 100), "line": (100, 120)},
        )
        res = auto.find_language_text({"未收录旧包": 1}, {"line": -5})
        assert res is False
        assert path_manager.current_language == "zh_cn"
        assert path_manager.is_zh_cn_eliminated is False
        assert any(p.endswith("/zh_cn") for p in path_manager.pic_path)

        # Case 2: Genuine English screen (no CJK) -> cleanly resolves to en
        path_manager.initialize_paths(reset_eliminations=True)
        monkeypatch.setattr(
            auto,
            "_run_ocr_for_text",
            lambda **_kw: {"Refraction Railway Line": (100, 100)},
        )
        res_en = auto.find_language_text({"未收录旧包": 1}, {"line": -5})
        assert res_en is not False
        assert path_manager.current_language == "en"
        assert path_manager.is_zh_cn_eliminated is True
    finally:
        path_manager.active_paths = prev_paths
        path_manager.is_dark_eliminated = prev_dark
        path_manager.is_zh_cn_eliminated = prev_zh
        path_manager.current_theme = prev_theme
        path_manager.current_language = prev_lang


def test_event_handling_never_loops_on_disabled_skip_and_picks_option(monkeypatch: pytest.MonkeyPatch) -> None:
    """事件选项界面 SKIP 灰暗不可点且 choices_assets 未命中时，event_handling 必须点击选项而非死循环狂点 SKIP。"""
    import numpy as np

    from tasks.mirror import mirror as mirror_mod

    m = object.__new__(mirror_mod.Mirror)
    m.defense_for_solo = False
    m.floor = 11
    m.event_total_time = 0.0
    m.event_times = 0
    m.progress_heartbeat = None
    m._try_expert_event_choice = lambda _opts: False

    dark_frame = np.full((1440, 2560, 3), 18, dtype=np.uint8)
    step = {"n": 0}
    clicked: list[str] = []

    def fake_take_screenshot(*_a, **_kw):
        mirror_mod.auto.screenshot = dark_frame
        return dark_frame

    def fake_find_element(target, **kw):
        if target == "mirror/road_in_mir/legend_assets.png":
            return (100, 100) if step["n"] >= 1 else None
        if target == "event/select_first_option_assets.png":
            if kw.get("find_type") == "image_with_multiple_targets":
                return [(1397, 393), (1397, 640)]
            return (1397, 393)
        if target == "event/skip_assets.png":
            return (2264, 1296)
        return None

    def fake_click_element(target, **_kw):
        clicked.append(target)
        if target == "event/select_first_option_assets.png":
            step["n"] += 1
        return True

    monkeypatch.setattr(mirror_mod.auto, "take_screenshot", fake_take_screenshot)
    monkeypatch.setattr(mirror_mod.auto, "find_element", fake_find_element)
    monkeypatch.setattr(mirror_mod.auto, "click_element", fake_click_element)
    monkeypatch.setattr(mirror_mod, "retry", fake_take_screenshot)

    m.event_handling()

    assert "event/select_first_option_assets.png" in clicked
    assert "event/skip_assets.png" not in clicked


def test_mirror_loop_analyzing_fast_forward_launches_same_tick(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """ANALYZING 拉取分析官新提交后应在同一 tick 立即拉起 runner，不再空等下一个 5 分钟周期。"""
    from scripts.ops import mirror_loop

    state_file = tmp_path / "loop_state.json"
    state_file.write_text(json.dumps({"phase": "ANALYZING", "base_commit": "old111"}), encoding="utf-8")

    monkeypatch.setattr(mirror_loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(mirror_loop, "STATE_PATH", state_file)
    monkeypatch.setattr(mirror_loop, "LOG_PATH", tmp_path / "loop.log")
    monkeypatch.setattr(mirror_loop.wd, "scan_procs", lambda: ([], [12345]))
    monkeypatch.setattr(mirror_loop, "_handle_analyzing", lambda _s, _now: "STARTING")

    launched = {"called": 0}

    def fake_start(state: dict) -> bool:
        launched["called"] += 1
        state["run_dir"] = str(tmp_path / "run_new")
        return True

    monkeypatch.setattr(mirror_loop, "ensure_game_and_start", fake_start)

    rc = mirror_loop.tick()
    assert rc == 0
    assert launched["called"] == 1
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved["phase"] == "RUNNING"


def test_equip_ego_on_slot_dismisses_wheel_via_safe_margin_not_bare_esc(monkeypatch: pytest.MonkeyPatch) -> None:
    """When require_preferred_match rejects generic ZAYIN EGO, _equip_ego_on_slot must click safe blank margin and verify close."""
    import numpy as np

    from module.expert import extreme_battle as eb

    clicks: list[tuple[int, int]] = []
    esc_calls: list[int] = []
    wheel_states = iter([(True, "更多信息 侵蚀概率 0%"), (False, "")])
    fake_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)

    monkeypatch.setattr(eb, "_long_press_portrait", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **_kw: fake_frame.copy())
    monkeypatch.setattr(eb, "_selection_buttons", lambda *_: True)
    monkeypatch.setattr(
        eb,
        "_inspect_ego_wheel_once",
        lambda *_a, **_kw: (None, True, "更多信息 侵蚀概率 0%", ["捕鲸叉"]),
    )
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *_a, **_kw: next(wheel_states, (False, "")))
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *_a, **_kw: False)
    monkeypatch.setattr(eb, "_send_escape_key", lambda: esc_calls.append(1))
    monkeypatch.setattr(eb.auto, "mouse_click", lambda x, y: clicks.append((int(x), int(y))))
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)

    diag: dict[str, object] = {}
    ok = eb._equip_ego_on_slot(
        1044.4,
        1.0,
        eb.ExtremeBattleConfig(),
        preferred_keywords=("障眼把戏", "液囊", "水袋"),
        require_preferred_match=True,
        diag_out=diag,
    )
    assert ok is False
    assert diag.get("wheel_open") is True
    assert (340, 110) in clicks
    assert (2380, 1280) in clicks
    assert clicks == [(340, 110), (2380, 1280)] and "wheel_hold" not in diag
    assert esc_calls == []


def test_stalled_battle_does_not_emit_fake_progress_heartbeat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Timeout/stalled battle with unchanged frame must NOT mark progress_seq forward (prevents masking watchdog)."""
    import numpy as np

    from module.expert.progress_watchdog import OscillationBreaker, ProgressHeartbeat
    from tasks.mirror import mirror as mirror_mod

    hb_path = tmp_path / "last_progress.json"
    hb = ProgressHeartbeat(hb_path)
    hb.mark_progress("extreme_battle", floor=11, detail="initial")
    seq_before = hb.progress_seq

    m = object.__new__(mirror_mod.Mirror)
    m.floor = 11
    m.hard_mode = True
    m.progress_heartbeat = hb
    m.oscillation_breaker = OscillationBreaker()
    m._last_scene_name = "extreme_battle"
    m._last_floor_seen = 11
    m._last_battle_stalled = True
    static_frame = np.full((144, 256, 3), 42, dtype=np.uint8)
    monkeypatch.setattr(mirror_mod.auto, "screenshot", static_frame, raising=False)
    m._last_frame_sig = mirror_mod.compute_frame_signature(static_frame)

    m._record_scene_dispatch("extreme_battle", 166.5, detail="floor 11")
    assert hb.progress_seq == seq_before


def test_clash_ego_pool_separation_tier_ranking_and_exclude_retry() -> None:
    """拼点池必须剥离低拼点纯奶(液囊/水袋/提灯)，轮盘优先选 WAW 高点数卡，且支持 exclude_x_centers 二次换卡。"""
    import numpy as np

    from module.expert import extreme_battle as eb

    for heal_kw in ("液囊", "水袋", "提灯"):
        assert heal_kw not in eb._CLASH_BREAK_EGO_KEYWORDS
    for team_heal_kw in ("液囊", "水袋"):
        assert team_heal_kw in eb._TEAM_HEAL_EGO_KEYWORDS

    assert '表象放射器' not in eb._CLASH_BREAK_EGO_KEYWORDS
    assert '表象放射器' in eb._SP_EGO_KEYWORDS

    # Build a synthetic 3-card wheel where left=迫近之日(19 +4), right=盲目(WAW, 29 +10)
    frame = np.full((1440, 2560, 3), 60, dtype=np.uint8)
    left_cx = int(round(0.285 * 2560))
    right_cx = int(round(0.715 * 2560))

    # Track crop positions via distinct sentinel intensity values (full card width ±0.09w = ±230px)
    frame[int(0.35 * 1440) : int(0.47 * 1440), left_cx - 220 : left_cx + 220] = 111
    frame[int(0.35 * 1440) : int(0.47 * 1440), right_cx - 220 : right_cx + 220] = 222

    def fake_ocr(crop: np.ndarray) -> str:
        if crop.shape[1] > 1000:
            return "更多信息 侵蚀概率 0%"
        mx = int(crop.max())
        if mx == 111:
            return "迫近之日 19 +4"
        if mx == 222:
            return "盲目 29 +10"
        return "0%"

    # 1. Must pick rightmost WAW 盲目 over leftmost 迫近之日!
    best = eb.detect_ego_wheel_card_target(
        frame,
        ocr_fn=fake_ocr,
        preferred_keywords=eb._CLASH_BREAK_EGO_KEYWORDS,
        require_preferred_match=True,
    )
    assert best is not None
    assert abs(best[0] - right_cx) < 10

    # 2. Excluding first tried card (right_cx) cleanly selects the second distinct candidate (left_cx)
    alt = eb.detect_ego_wheel_card_target(
        frame,
        ocr_fn=fake_ocr,
        preferred_keywords=eb._CLASH_BREAK_EGO_KEYWORDS,
        require_preferred_match=True,
        exclude_x_centers=(best[0],),
    )
    assert alt is not None
    assert abs(alt[0] - left_cx) < 10


def test_click_winrate_and_start_uses_safe_top_left_margin(monkeypatch: pytest.MonkeyPatch) -> None:
    """_click_winrate_and_start 必须点击左上角安全空白 (340, 110)，不再点击场中 (1280, 120) 触发 Boss 详情抽屉。"""
    import numpy as np

    from module.expert import extreme_battle as eb

    clicks: list[tuple[int, int]] = []
    monkeypatch.setattr(eb.auto, "mouse_click", lambda x, y: clicks.append((int(x), int(y))))
    monkeypatch.setattr(eb.auto, "find_element", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **_kw: np.zeros((1440, 2560, 3), dtype=np.uint8))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_a, **_kw: (2300, 1100))
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)

    eb._click_winrate_and_start(1.0, click_winrate=False, press_start=True)
    assert (340, 110) in clicks
    assert (1280, 120) not in clicks


def test_submit_battle_turn_returns_false_when_stuck_and_escalates_on_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """聚焦战齿轮未消失时 _submit_battle_turn 必须返回 False，且 streak>=2 时强制补点胜率/伤害脱困。"""
    import numpy as np

    from module.expert import extreme_battle as eb

    dummy_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    winrate_calls: list[tuple[bool, bool]] = []
    monkeypatch.setattr(eb.auto.input_handler, "key_press", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=1: dummy_frame)
    monkeypatch.setattr(
        eb,
        "_click_winrate_and_start",
        lambda _s, *, use_damage=False, press_start=True, click_winrate=True: winrate_calls.append(
            (bool(click_winrate), bool(use_damage))
        ),
    )

    # Case 1: Orange gear stays on screen -> returns False, and streak=0 preserves manual chain (click_winrate=False)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda _f, _s: (1850, 1132))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *_a, **_kw: "select")
    ok_stuck = eb._submit_battle_turn(1.0, same_turn_streak=0, preserve_manual_chain=True)
    assert ok_stuck is False
    assert winrate_calls == [(False, False)]

    # Case 2: Streak >= 2 overrides preserve_manual_chain (click_winrate=True, use_damage=True) and returns True once gear leaves
    winrate_calls.clear()
    # The manual chain must still be on the selection screen before the first Enter.
    gear = iter([(1850, 1132), None])
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda _f, _s: next(gear, None))
    phases = iter(["select", "animating"])
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *_a, **_kw: next(phases, "animating"))
    ok_unstuck = eb._submit_battle_turn(1.0, same_turn_streak=2, preserve_manual_chain=True)
    assert ok_unstuck is True
    assert winrate_calls == [(True, True)]









