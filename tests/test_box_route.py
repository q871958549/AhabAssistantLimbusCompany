from types import SimpleNamespace

import numpy as np
import pytest

from module.box_sync import Reading
from tasks.box_sync import Scanner, ScanStopped


def test_block_popup_and_list_mismatch():
    calls = []
    io = SimpleNamespace(capture=lambda: np.zeros((720, 1280, 3), np.uint8), click=lambda *args: calls.append(args))
    reader = SimpleNamespace(page=lambda frame: "unknown", slots=lambda *args: 0)
    scan = Scanner(io, reader, {}, True, {}, budget=1)
    with pytest.raises(ScanStopped):
        scan.check("lobby")
    reader.page = lambda f: "identity_list"
    with pytest.raises(ScanStopped):
        scan.open_detail(5, 0, 1)
    assert not calls


def test_card_has_right_click_only(monkeypatch):
    calls = []
    image = np.ones((720, 1280, 3), np.uint8)
    io = SimpleNamespace(capture=lambda: image, click=lambda *args: calls.append(args))
    reader = SimpleNamespace(
        page=lambda f: "identity_list" if len(calls) != 1 else "identity_detail",
        slots=lambda *args: 1,
        detail=lambda frame: Reading("10512", 65, 4),
    )
    scan = Scanner(io, reader, {}, True, {}, budget=10)
    monkeypatch.setattr("tasks.box_sync.time.sleep", lambda *_: None)
    assert scan.open_detail(5, 0, 1) == Reading("10512", 65, 4)
    assert [c[2] for c in calls] == [3, 1]
    assert calls[-1][0] < 100 and calls[-1][1] < 100


def test_complete_route_never_left_clicks_cards_and_refreshes_only_needed(monkeypatch):
    import time

    from module.automation.box_display import LEFT, RIGHT
    from module.box_sync import needs_detail

    image = np.ones((720, 1280, 3), np.uint8)

    class World:
        page_name = "lobby"
        role = 0
        detail_slot = 0
        inspections = 0

        def capture(self):
            return image

        def page(self, frame):
            return self.page_name

        def slots(self, frame, role, ego=False):
            return (2 if role == 5 and not ego else 1) if self.role == role else 0

        def detail(self, frame):
            key = "10512" if self.detail_slot else f"1{self.role:02d}01"
            return Reading(key, 65, 4)

        def egos(self, frame, role, n):
            return [Reading(f"2{role:02d}01", None, 3)]

        def card_level(self, frame, index):
            return 65

        def click(self, x, y, button):
            if button == 3:
                assert self.page_name == "identity_list" and (x, y) in RIGHT
                self.detail_slot = (x - 250) // 137
                self.inspections += 1
                self.page_name = "identity_detail"
                return
            assert button == 1 and (x, y) in LEFT
            dest = {
                ("lobby", 901): "sinners",
                ("sinners", 1198): "identity_list",
                ("identity_detail", 83): "identity_list",
                ("identity_list", 539): "ego_list",
                ("ego_list", 440): "identity_list",
                ("identity_list", 66): "sinners",
                ("sinners", 823): "lobby",
            }
            if x in (68, 136):
                assert self.page_name in ("ego_list", "identity_list")
                self.role = (y - 192) // 61 * 2 + (x // 68)
            else:
                self.page_name = dest[(self.page_name, x)]

    world = World()
    monkeypatch.setattr("tasks.box_sync.time.sleep", lambda *_: None)
    run = Scanner(world, world, {"10512": {"uptie": 3}}, True, {}, budget=60)
    run.run()
    assert world.page_name == "lobby" and world.inspections == 13
    assert len(run.rows) == 25 and not run.missed
    notes = {k: dict(uptie=4, visual_at=time.time(), level=65) for k in run.faces}
    assert not needs_detail(notes["10512"], 65, False, time.time())
    # Identical mock thumbnails for role 5 are ambiguous and must be revisited.
    incremental = Scanner(world, world, notes, False, run.faces, budget=60)
    incremental.run()
    assert world.page_name == "lobby" and world.inspections == 15
    assert len(incremental.seen) == 25


def test_sidebar_row_pitch_and_failed_frame_preserved(monkeypatch):
    from module.automation.box_display import LEFT

    # All 12 left-sidebar portrait centers use 61px vertical pitch (192..497).
    for role in range(1, 13):
        x = 68 + 68 * ((role - 1) % 2)
        y = 192 + 61 * ((role - 1) // 2)
        assert (x, y) in LEFT
        assert 166 <= y <= 523

    lobby_img = np.zeros((720, 1280, 3), np.uint8)
    list_img = np.full((720, 1280, 3), 77, np.uint8)
    state = {"page": "lobby"}

    def capture():
        return list_img if state["page"] == "identity_list" else lobby_img

    def click(x, y, button):
        assert button == 1 and (x, y) in LEFT
        if state["page"] == "lobby" and x == 901:
            state["page"] = "sinners"
        elif state["page"] == "sinners" and x == 1198:
            state["page"] = "identity_list"
        elif state["page"] == "identity_list" and x == 66:
            state["page"] = "sinners"
        elif state["page"] == "sinners" and x == 823:
            state["page"] = "lobby"

    io = SimpleNamespace(capture=capture, click=click)
    reader = SimpleNamespace(page=lambda f: state["page"], slots=lambda *args: 0)
    clock = [0.0]

    def monotonic():
        clock[0] += 2.5
        return clock[0]

    monkeypatch.setattr("tasks.box_sync.time.sleep", lambda *_: None)
    monkeypatch.setattr("tasks.box_sync.time.monotonic", monotonic)
    scan = Scanner(io, reader, {}, True, {}, budget=60)
    with pytest.raises(ScanStopped):
        scan.run()
    assert state["page"] == "lobby"
    assert scan.last is lobby_img
    assert scan.failed_frame is list_img
