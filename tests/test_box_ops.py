import fcntl

import pytest

from module.box_sync import queue_scan, status
from module.state_store import get_state_store
from scripts.ops import box_sync


@pytest.mark.parametrize("lock_name", ["runner_lock", "stockpile_lock", "mirror_loop_lock"])
def test_busy_never_probes_or_consumes(lock_name, monkeypatch):
    store = get_state_store()
    store.ensure_dirs()
    queue_scan(store, "manual")
    before = status(store)
    monkeypatch.setattr(box_sync, "run_idle", lambda *a, **kw: pytest.fail("active game touched"))
    with getattr(store, lock_name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert box_sync.tick(store) == 75
    assert status(store) == before


def test_no_display_leaves_manual_pending(monkeypatch):
    store = get_state_store()
    queue_scan(store, "manual")
    monkeypatch.setattr(box_sync, "session", lambda: None)
    assert box_sync.tick(store) == 75
    assert status(store)["pending"]["reasons"] == ["manual"]


def test_auto_requests_merge_and_weekly_is_a_full_idle_scan(monkeypatch):
    from module.box_sync import WEEK, claim, complete_scan

    store = get_state_store()
    store.ensure_dirs()
    store.box_evidence.mkdir(exist_ok=True)
    (store.box_evidence / "controls.npz").touch()
    clock = [2_000_000_000]
    monkeypatch.setattr("time.time", lambda: clock[0])
    queue_scan(store, "manual", full=True)
    complete_scan(store, claim(store), {"state": "complete"})
    for trigger in ("daily", "mirror"):
        box_sync.enqueue_after(trigger)
        job = claim(store)
        assert not job["full"] and job["reasons"] == [trigger]
        complete_scan(store, job, {"state": "complete"})
    box_sync.enqueue_after("daily")
    box_sync.enqueue_after("mirror")
    assert status(store)["pending"]["reasons"] == ["daily", "mirror"]
    complete_scan(store, claim(store), {"state": "complete"})
    clock[0] += WEEK - 1
    assert not box_sync.due(store)
    clock[0] += 1
    assert box_sync.due(store)
    with store.runner_lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert box_sync.tick(store) == 75
        assert "running" not in status(store)
    job = claim(store)
    assert job["full"] and job["reasons"] == ["weekly"]
    complete_scan(store, job, {"state": "partial"})
    assert not box_sync.due(store)
    clock[0] += 86400
    assert claim(store)["full"]


@pytest.mark.parametrize("trigger", ["daily", "mirror", "weekly", "manual"])
def test_automatic_scan_records_verified_counts_and_returns_idle(monkeypatch, trigger):
    from types import SimpleNamespace

    import numpy as np

    from module.box_sync import Reading, claim, complete_scan
    from module.expert.team_data import load_roster, save_roster

    store = get_state_store()
    store.ensure_dirs()
    store.box_evidence.mkdir(exist_ok=True)
    (store.box_evidence / "controls.npz").touch()
    np.savez(store.box_evidence / "faces.npz", **{"10906": np.ones((40, 32), np.uint8)})
    save_roster({"teams": {"same": True}, "owned_identities": ["10906"]}, store.account_roster)
    if trigger != "weekly":
        queue_scan(store, "manual", full=True)
        complete_scan(store, claim(store), {"state": "complete"})
        if trigger == "manual":
            queue_scan(store, "manual", full=True)
        else:
            box_sync.enqueue_after(trigger)

    class Replay:
        def __init__(self, io, reader, notes, full, cache):
            assert full == (trigger in {"weekly", "manual"})
            assert bool(cache) == (trigger != "manual")
            self.entered = False
            self.rows = [Reading("10906", 8, 2)]
            self.seen = {"10906"}
            self.missed = []
            self.list_confirmed = 0
            self.detail_count = 1
            self.faces = cache

        def run(self):
            assert status(store)["running"]["reasons"] == [trigger]

    monkeypatch.setattr(box_sync, "session", lambda: (123, ":2"))
    monkeypatch.setattr(box_sync, "send_ops_alert", lambda *args, **kwargs: None)
    monkeypatch.setattr("module.automation.box_display.BoxDisplay", lambda *_: SimpleNamespace(capture=lambda: None))
    reader = SimpleNamespace(page=lambda _: "lobby", names={})
    monkeypatch.setattr("module.perception.box_reader.live_reader", lambda _: reader)
    monkeypatch.setattr("tasks.box_sync.Scanner", Replay)
    assert box_sync.tick(store) == 0
    result = status(store)["last"]
    assert result["state"] == "complete" and result["list_confirmed"] == 0 and result["details"] == 1
    assert not box_sync.due(store)
    data = load_roster(store.account_roster)
    assert data["identity_notes"]["10906"]["uptie"] == 2 and data["teams"] == {"same": True}


def test_in_progress_mirror_and_non_lobby_never_claim(monkeypatch):
    from types import SimpleNamespace

    store = get_state_store()
    store.ensure_dirs()
    store.box_evidence.mkdir(exist_ok=True)
    (store.box_evidence / "controls.npz").touch()
    box_sync.enqueue_after("mirror")
    before = status(store)
    monkeypatch.setattr(box_sync, "scan_procs", lambda: ([123], [456]))
    assert box_sync.tick(store) == 75 and status(store) == before
    monkeypatch.setattr(box_sync, "session", lambda: (456, ":2"))
    pages = iter(["lobby", "unknown"])
    reader = SimpleNamespace(page=lambda _: next(pages))
    monkeypatch.setattr("module.perception.box_reader.live_reader", lambda _: reader)
    monkeypatch.setattr("module.automation.box_display.BoxDisplay", lambda *_: SimpleNamespace(capture=lambda: None))
    assert box_sync.tick(store) == 75 and status(store) == before
