"""A stalled fourth turn can change assignment once. Never mistake the orange rim for START."""

import numpy as np
import pytest

from tasks.battle import stalled_fish as fish


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "prepared",
        "changed",
        "unknown",
        "same",
        "single",
        "shift",
        "not_lit",
        "receipt",
        "wrong",
        "ready_changed",
        "refused",
    ],
)
def test_damage_then_start_or_keep_current(case):
    states = ["empty", "empty", "ready", "ready"]
    if case == "prepared":
        states = states[2:]
    if case == "changed":
        states[1] = "ready"
    if case == "unknown":
        states[0] = None
    if case == "not_lit":
        states[2] = "empty"
    if case == "ready_changed":
        states[3] = "empty"
    events = []
    frames = [np.array([i]) for i in range(len(states))]
    if case == "same":
        frames[1] = frames[0]
    if case == "single":
        frames[1] = None
    it = iter(frames)
    proof = {"fish": {}} if case == "receipt" else {}

    def click(x, y):
        events.append((x, y))
        return case != "refused"

    ok = fish.choose(
        lambda: next(it),
        lambda a: states[int(a[0])],
        lambda a, b, **kwargs: case != "shift",
        click,
        proof,
        marker=("1/1", "3" if case == "wrong" else "4"),
        prepared=case == "prepared",
    )
    assert ok == (case in ("ok", "prepared"))
    assert events == {
        "ok": [(2021, 1170), (1834, 1117)],
        "prepared": [(1834, 1117)],
        "ready_changed": [(2021, 1170)],
        "not_lit": [(2021, 1170)],
        "refused": [(2021, 1170)],
    }.get(case, [])


def test_unrequested_assignment_cannot_start():
    sent = []
    assert not fish.choose(
        lambda: np.ones(1),
        lambda a: "ready",
        lambda *a, **kw: True,
        lambda *p: sent.append(p),
        {},
        marker=("1/1", "4"),
        prepared=False,
    )
    assert not sent
