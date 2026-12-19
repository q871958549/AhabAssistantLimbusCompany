"""Map movement requires stronger evidence than a changed overlay."""

from types import SimpleNamespace

import pytest
from PIL import Image

from module.expert.progress_watchdog import OscillationBreaker, ProgressHeartbeat
from scripts.ops.mirror_decisions import DecisionLedger
from tasks.mirror import search_road as roads
from tasks.mirror.mirror import Mirror


def _mirror(monkeypatch, tmp_path):
    ledger = DecisionLedger(tmp_path)
    for _ in range(4):
        ledger.record(1, "route", direction="M", available={"M": "shop"}, path=["shop"], enter_clicked=False)
    m = Mirror.__new__(Mirror)
    m.floor = 1
    m.expert_advisor = SimpleNamespace(decision_ledger=ledger)
    m.progress_heartbeat = ProgressHeartbeat(tmp_path / "beat.json")
    m.oscillation_breaker = OscillationBreaker()
    m.oscillation_abort_reason = None
    m._last_floor_seen, m._last_scene_name, m._last_frame_sig = 1, "search_road", ""
    monkeypatch.setattr(m, "_save_forensic_screenshot", lambda: None)
    monkeypatch.setattr(roads.auto, "mouse_click", lambda *a: pytest.fail("unverified click"))
    monkeypatch.setattr(roads.auto, "sleep", lambda *a: None)
    return m


def test_map_and_save_overlay_never_reset_recovery(monkeypatch, tmp_path):
    m = _mirror(monkeypatch, tmp_path)
    m.expert_advisor = None
    shots = iter(["f"*32]*4 + ["0"*32]*2)
    monkeypatch.setattr("tasks.mirror.mirror.compute_frame_signature", lambda _: next(shots))
    assert not any(m._record_scene_dispatch("search_road", 2) for _ in range(4))
    assert m.oscillation_breaker.recovery_count == 1
    assert not m._record_scene_dispatch("search_road", 40)
    assert m._record_scene_dispatch("search_road", 40)
    assert m.oscillation_abort_reason and m.progress_heartbeat.progress_seq == 0


def test_new_floors_and_real_scene_transitions_reset_map_guard(monkeypatch, tmp_path):
    m = _mirror(monkeypatch, tmp_path)
    for floor in range(1, 6):
        m.floor = floor
        assert not m._record_scene_dispatch("search_road", 2)
        assert not m._record_scene_dispatch("search_road", 3)
        assert not m._record_scene_dispatch("shop", 90)
        assert not m._record_scene_dispatch("search_road", 4)
    assert m.progress_heartbeat.progress_seq >= 10


@pytest.mark.parametrize("issue", [
    None, "rejected", "not_shop", "branch", "no_road", "already_sent", "shifted", "covered", "no_menu",
    "late", "no_frame", "dim", "changed_bus", "unknown",
])
def test_only_one_retry_on_stable_single_shop(monkeypatch, tmp_path, issue):
    m = _mirror(monkeypatch, tmp_path)
    row = m.expert_advisor.decision_ledger.floors[1]["routes"][-1]
    if issue == "already_sent":
        row["enter_clicked"] = True
    if issue == "not_shop":
        row["path"] = ["event"]
    monkeypatch.setattr(roads.cfg, "set_win_size", 1440)
    auto = roads.auto
    calls = []
    frames = [Image.new("RGB", (2560, 1440), "white") for _ in range(3)]
    if issue == "dim":
        frames[1] = Image.new("RGB", (2560, 1440), "black")
    current = -1

    def capture(**kwargs):
        nonlocal current
        current += 1
        if current == 1 and issue == "no_frame":
            return None
        auto.screenshot = frames[current]
        return frames[current]

    def locate(asset, **kwargs):
        if asset.endswith("legend_assets.png"):
            return (2464, 202) if issue != "no_menu" else None
        if asset.endswith("mybus_default_distance.png"):
            return (860 if current == 1 and issue == "changed_bus" else 938, 528)
        if asset.endswith("enter_assets.png"):
            return (2200, 1084) if issue == "late" or (current == 2 and issue != "rejected") else None
        if "towindow&forfeit" in asset:
            return issue == "covered" and current == 1
        if "claim_rewards_confirm" in asset:
            return issue == "unknown" and current == 2
        return None

    def nodes(x, *, frame):
        if issue == "branch":
            return [("shop", (1446, 565)), ("battle", (1446, 1000))]
        return [("shop", (1480 if issue == "shifted" and current else 1446, 565))]

    monkeypatch.setattr(auto, "take_screenshot", capture)
    monkeypatch.setattr(auto, "find_element", locate)
    monkeypatch.setattr(auto, "mouse_click", lambda x, y: calls.append((x, y)) or True)
    monkeypatch.setattr(roads, "identify_nodes", nodes)
    monkeypatch.setattr(roads, "identify_road", lambda *a, **kw:
                        [] if issue == "no_road" else [(1, roads.Row.MID, roads.Row.MID)])
    for _ in range(4):
        assert not m._record_scene_dispatch("search_road", 2)
    expected = [(1446, 565)] if issue in (None, "rejected", "unknown") else []
    if issue is None:
        expected.append((2200, 1084))
    assert calls == expected
    assert row["enter_clicked"] is (issue in (None, "already_sent"))
    assert m.progress_heartbeat.progress_seq == 0


@pytest.mark.parametrize("covered", [True, False])
def test_map_stop_never_falls_through_to_claim_or_default_input(monkeypatch, tmp_path, covered):
    from tasks.mirror import mirror

    run = _mirror(monkeypatch, tmp_path)
    run.current_floor_start_time = None
    run.find_road_total_time = 0
    run.LOOP_COUNT = 200
    run._sample_map_alive_count = lambda: 12
    run._read_map_hud_telemetry = lambda: None
    attempted = []
    run.search_road = lambda **kw: attempted.append(1) or False
    run.expert_advisor = None
    frame = Image.new("L", (2560, 1440), 40)
    auto = roads.auto
    monkeypatch.setattr(auto, "mouse_to_blank", lambda: None)
    monkeypatch.setattr(auto, "screenshot", frame)
    monkeypatch.setattr(auto, "take_screenshot", lambda **kw: frame)
    monkeypatch.setattr(auto, "find_element", lambda path, **kw:
                        path.endswith("legend_assets.png") or (covered and "towindow&forfeit" in path))
    monkeypatch.setattr(mirror, "retry", lambda: True)
    monkeypatch.setattr(mirror, "cfg", SimpleNamespace(floor_3_exit=False))
    monkeypatch.setattr(mirror, "ImageUtils", SimpleNamespace(get_bbox=lambda _: (), load_image=lambda _: None))

    def click(path, **kw):
        assert path in {"home/drive_assets.png", "mirror/road_in_mir/event_effect_button.png",
                        "mirror/road_in_mir/ego_gift_get_confirm_assets.png"}
        if covered:
            assert "ego_gift_get" not in path
        return False

    monkeypatch.setattr(auto, "click_element", click)
    assert run.run() is False
    assert run.oscillation_abort_reason and run._last_scene_name == "search_road"
    assert len(attempted) == (0 if covered else 6)
