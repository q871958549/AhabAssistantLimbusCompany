"""Never treat a guessed pearl, an unlinked support, or a click as a complete turn."""

import numpy as np
import pytest

from tasks.battle import pearl_assignment as pearl


def test_only_one_exposed_pearl_cell():
    frame = np.zeros((1440, 2560, 3), np.uint8)
    assert pearl.core(frame) is None
    frame[460:490, 1320:1362] = (0, 156, 239)
    # One fragment, even at the right point, is insufficient.
    assert pearl.core(frame) is None
    frame[460:490, 1398:1482] = (0, 156, 239)
    assert pearl.core(frame) is None


@pytest.mark.parametrize(
    "case",
    ["complete", "busy", "wrong_slot", "changed", "unverified", "exhausted", "repeat", "unlit", "failed", "missing"],
)
def test_single_pass_on_seven_slots(case, monkeypatch):
    calls = []
    next_count = [0]
    original = object()
    proof = {
        "marker": [1, 1, 3],
        "before": ["unknown"],
        "after": [],
        "damage_input": "not_attempted",
        "start_input": "not_attempted",
        "ready": False,
    }
    if case == "repeat":
        proof["pearl"] = {}
    if case == "busy":
        proof["start_input"] = "sent"
    monkeypatch.setattr(pearl, "initial", lambda f: case != "missing")
    monkeypatch.setattr(pearl, "on_board", lambda f, o, n: case != "changed" and n == next_count[0])
    monkeypatch.setattr(pearl, "source", lambda *a: case != "wrong_slot")
    monkeypatch.setattr(pearl, "target", lambda *a: (1440, 520))
    monkeypatch.setattr(pearl, "preview", lambda *a: case != "unverified")
    monkeypatch.setattr(pearl, "ready", lambda *a: case != "unlit")
    monkeypatch.setattr(pearl, "same_pair", lambda *a: True)

    def drag(display, src, lift, park, check, locate, accept):
        assert display == ":2"
        if not check() or not locate() or not accept():
            return False
        calls.append(src)
        next_count[0] += 1
        return True

    def click(*args, **kwargs):
        calls.append("start")
        return case != "failed"

    ticks = iter([0] + [90 if case == "exhausted" else 1] * 300)
    result = pearl.assign(
        original, proof, lambda: object(), lambda s: None, drag, click, ":2", clock=lambda: next(ticks)
    )
    assert result is (case == "complete")
    assert calls.count("start") == int(case in ("complete", "failed"))
    if case in ("complete", "failed"):
        assert len(set(calls[:-1])) == 6 + 1
        assert proof["start_input"] == ("sent" if case == "complete" else "unconfirmed")
    elif case != "unlit":
        assert not calls
