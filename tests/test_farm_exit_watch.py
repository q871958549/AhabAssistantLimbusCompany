"""Bound loss of the actual game. Never requeue a farm on a speculative star total."""

import subprocess
from types import SimpleNamespace

import pytest

from scripts.ops import farm_chain as farm
from scripts.ops import mirror_credit as credit


@pytest.mark.parametrize(
    "case", ["ok", "new", "wrong", "stop", "running", "host", "game", "fresh", "report", "socket", "pid", "moved"]
)
def test_parent_can_only_retire_its_own_orphaned_farm(tmp_path, monkeypatch, case):
    from scripts.ops.mirror_state import write_json

    d = tmp_path / "farm_20261231_085042"
    state = dict(phase="PAUSED", wait_reason="星芒不足转困五")
    report = dict(outcome="running", mode="farm_hard", team=1)
    beat = dict(scene="battle", last_progress_at=100.0, started_at=10.0, floor=2)
    if case == "fresh":
        beat["last_progress_at"] = 195.0
    if case == "report":
        report["outcome"] = "completed"
    if case == "stop":
        state["user_stop"] = True
    if case == "running":
        state["phase"] = "RUNNING"
    write_json(d / "cycle_summary.json", report)
    write_json(d / "last_progress.json", beat)
    monkeypatch.setattr(farm, "OPS", tmp_path)
    monkeypatch.setattr(farm.loop, "load_state", lambda: state)
    monkeypatch.setattr(farm, "still_authorized", lambda s: case != "new")
    monkeypatch.setattr(
        farm.loop.wd, "scan_procs", lambda: ([99] if case != "host" else [99, 88], [44] if case == "game" else [])
    )
    monkeypatch.setattr(farm, "_missing_display", lambda d: case != "socket")
    args = ["py", "-u", "scripts/ops/run_mirror_cycle.py", "--mode", "farm_hard", "--out-dir", str(d)]
    if case == "wrong":
        args[4] = "endless_15f"
    if case == "moved":
        args[-1] = "other"
    child = SimpleNamespace(pid=99, args=args, poll=lambda: None if case != "pid" else 1)
    assert farm._lost_farm(d, child, 123, ":2", 200.0) is (case == "ok")


@pytest.mark.parametrize("case", ["gone", "temporary", "alive", "exited"])
def test_watch_waits_for_two_lost_checks_and_terminates_once(tmp_path, monkeypatch, case):
    calls = []
    ticks = iter([True, False] if case == "temporary" else [case == "gone"] * 2)

    def wait(timeout=None):
        calls.append(timeout)
        if case != "exited" and timeout and len(calls) <= 2:
            raise subprocess.TimeoutExpired("test", timeout)
        return -15 if case == "gone" else 0

    child = SimpleNamespace(wait=wait, terminate=lambda: calls.append("term"), pid=99)
    monkeypatch.setattr(farm, "_lost_farm", lambda *a: next(ticks))
    assert farm._wait_farm_child(tmp_path, child, 1, ":2") == (-15 if case == "gone" else 0)
    assert calls.count("term") == int(case == "gone")


@pytest.mark.parametrize(
    "case", ["ok", "heading", "short", "wrong_team", "price", "floor", "after", "changed", "mixed", "paid", "no_origin"]
)
def test_paid_resumed_farm_can_only_request_an_entrance_probe(monkeypatch, tmp_path, case):
    from scripts.ops.mirror_state import write_json

    origin = tmp_path / "farm_20261231_072041"
    source = tmp_path / "farm_20261231_074221"
    d = tmp_path / "farm_20261231_084521"
    prev = dict(
        last_map_starlight=1064,
        team=2,
        outcome="stuck_battle_timeout",
        max_floor=5,
        entry_starlight=1008,
        modules_before=42,
    )
    saved = dict(
        team=2,
        max_floor=5,
        modules_after=37,
        modules_before=42,
        entry_starlight=1008,
        start_floor=5,
        opening_cost=0,
        advisor_source=source.name,
        recovery=dict(source=source.name, floor=5, resumed_scene="battle"),
    )
    if case == "wrong_team":
        prev["team"] = 1
    if case == "after":
        saved["modules_after"] = 38
    if case == "no_origin":
        saved["advisor_source"] = "different"
    if case == "paid":
        prev["modules_after"] = 37
    if case == "floor":
        prev["max_floor"] = 4
    write_json(source / "cycle_summary.json", prev)
    write_json(d / "cycle_summary.json", saved)
    origin.mkdir()
    pages = [("1008", 0), ("offer", 1), ("receipt", 2), ("pass", 3), ("lobby", 4)]
    import os

    for i, p in enumerate(
        [
            origin / "starlight_entry.png",
            d / "reward_offer.png",
            d / "reward_pending_total.png",
            d / "reward_after_receipt.png",
            d / "lobby_after.png",
        ]
    ):
        p.touch()
        os.utime(p, (100 + i,) * 2)

    def field(page, x, *a):
        return {
            994: "星芒" if a[0] == 872 else "60" if case == "short" else "142",
            470: "100%",
            471: "5层[HARD]",
            1280: "其他" if case == "heading" else "通行证等级提升",
        }.get(x)

    monkeypatch.setattr(credit, "_field", field)
    monkeypatch.setattr(credit, "_claim_price", lambda *args: case != "price")
    monkeypatch.setattr(credit, "_item_only_receipt", lambda *args: case != "mixed")
    monkeypatch.setattr(credit, "_lobby_modules", lambda *args: case != "changed")
    monkeypatch.setattr(credit, "_ocr", lambda p: pages[0])
    assert credit._resumed_item_probe(d, saved, source, pages[2], 102, 105) is (case == "ok")
