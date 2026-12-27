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
