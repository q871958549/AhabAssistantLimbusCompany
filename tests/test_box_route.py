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


def test_card_uses_verified_hold(monkeypatch):
    calls = []
    image = np.ones((720, 1280, 3), np.uint8)

    def hold(x, y, ready):
        calls.append((x, y, "hold"))
        return ready()

    io = SimpleNamespace(capture=lambda: image, click=lambda *args: calls.append(args), hold_card=hold)
    reader = SimpleNamespace(
        page=lambda f: "identity_list" if len(calls) != 1 else "identity_detail",
        slots=lambda *args: 1,
        detail=lambda frame: Reading("10512", 65, 4),
        selected_first=lambda frame: True,
        team_matches=lambda *args: True,
    )
    scan = Scanner(io, reader, {}, True, {}, budget=10)
    monkeypatch.setattr("tasks.box_sync.time.sleep", lambda *_: None)
    assert scan.open_detail(5, 0, 1) == Reading("10512", 65, 4)
    assert [c[2] for c in calls] == ["hold", 1]
    assert calls[-1][0] < 100 and calls[-1][1] < 100


def test_complete_route_never_left_clicks_cards_and_refreshes_only_needed(monkeypatch):
    import time

    from module.automation.box_display import CARDS, LEFT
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

        def list_card(self, frame, index, role, cached):
            return Reading(cached, 65, 4) if cached else None

        def selected_first(self, frame):
            return True

        def team_matches(self, previous, current):
            return True

        def hold_card(self, x, y, ready):
            assert self.page_name == "identity_list" and (x, y) in CARDS
            if self.inspections == 0:
                assert self.role == 5 and x == 250
            self.detail_slot = (x - 250) // 137
            self.inspections += 1
            self.page_name = "identity_detail"
            return ready()

        def click(self, x, y, button):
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


def test_hold_moves_off_card_before_release_even_on_failure(monkeypatch):
    from module.automation.box_display import BoxDisplay

    calls = []

    class Pointer:
        def moveTo(self, x, y):
            self.pos = (x, y)
            calls.append(("move", x, y))

        def position(self):
            return self.pos

        def mouseDown(self, button):
            calls.append(("down", button))

        def mouseUp(self, button):
            calls.append(("up", button))

    ui = object.__new__(BoxDisplay)
    ui.backend = Pointer()
    ui.rect = (0, 0, 2560, 1440)
    ui.check = lambda: None
    monkeypatch.setattr("module.automation.box_display.time.sleep", lambda secs: None)
    with pytest.raises(ValueError):
        ui.click(250, 155, 1)
    with pytest.raises(ValueError):
        ui.hold_card(850, 201, lambda: True)

    def error():
        raise RuntimeError("capture lost")

    with pytest.raises(RuntimeError, match="capture lost"):
        ui.hold_card(250, 155, error)
    assert calls == [("move", 500, 310), ("down", 1), ("move", 2068, 1160), ("up", 1)]
    calls.clear()
    assert not ui.hold_card(250, 155, lambda: False)
    assert calls.count(("down", 1)) == 1 and calls[-2:] == [("move", 2068, 1160), ("up", 1)]


def test_no_hold_before_selected_meursault_and_stop_on_mismatch(monkeypatch):
    calls = []
    img = np.ones((720, 1280, 3), np.uint8)
    page = ["identity_list"]

    def hold(x, y, ready):
        calls.append("hold")
        page[0] = "identity_detail"
        return ready()

    def click(*args):
        page[0] = "identity_list"

    io = SimpleNamespace(capture=lambda: img, hold_card=hold, click=click)
    reader = SimpleNamespace(
        page=lambda f: page[0],
        slots=lambda *args: 2,
        selected_first=lambda f: False,
        team_matches=lambda a, b: False,
        detail=lambda f: Reading("10512", 65, 4),
    )
    s = Scanner(io, reader, {}, True, {})
    monkeypatch.setattr("tasks.box_sync.time.sleep", lambda *_: None)
    for role, idx in [(1, 0), (5, 1), (5, 0)]:
        with pytest.raises(ScanStopped):
            s.open_detail(role, idx, 2)
    assert not calls
    reader.selected_first = lambda f: True
    with pytest.raises(ScanStopped, match="编队"):
        s.open_detail(5, 0, 2)
    assert calls == ["hold"]


@pytest.mark.parametrize("mode", ["settles", "conflict", "empty"])
def test_detail_needs_two_consecutive_readings_after_transition(monkeypatch, mode):
    page = ["identity_list"]
    frames = []
    calls = []
    sample = Reading("10512", 65, 4)

    def capture():
        if page[0] == "identity_list":
            return np.zeros((10, 10), np.uint8)
        return np.ones((10, 10), np.uint8)

    def hold(x, y, ready):
        calls.append((x, y))
        page[0] = "identity_detail"
        return ready()

    def click(x, y, button):
        assert (x, y, button) == (83, 47, 1)
        page[0] = "identity_list"

    def detail(img):
        frames.append(img)
        if mode == "empty" or len(frames) == 1 and mode == "settles":
            return None
        if mode == "conflict" and len(frames) == 1:
            return Reading("10512", 65, 3)
        return sample

    reader = SimpleNamespace(
        page=lambda f: page[0],
        slots=lambda *args: 1,
        selected_first=lambda f: True,
        team_matches=lambda a, b: True,
        detail=detail,
    )
    io = SimpleNamespace(capture=capture, hold_card=hold, click=click)
    monkeypatch.setattr("tasks.box_sync.time.sleep", lambda *_: None)
    scan = Scanner(io, reader, {}, True, {})
    if mode == "settles":
        assert scan.open_detail(5, 0, 1) == sample
        assert len(frames) == 3
    else:
        with pytest.raises(ScanStopped, match="双帧"):
            scan.open_detail(5, 0, 1)
        assert scan.failed_frame is frames[-1]
        assert not scan.hold_verified
    assert len({id(x) for x in frames}) == len(frames) <= 4
    assert calls == [(250, 155)] and page[0] == "identity_list"


@pytest.mark.parametrize(
    "mode,details",
    [
        ("stable", 0),
        ("new", 1),
        ("level", 1),
        ("promoted", 1),
        ("ambiguous", 1),
        ("disagree", 1),
        ("weekly", 0),
        ("weekly_no_title", 1),
    ],
)
def test_list_pair_never_infers_a_change(monkeypatch, mode, details):
    import time

    from module.perception.box_reader import face

    rng = np.random.default_rng(27)
    frame = rng.integers(0, 255, (1440, 2560, 3), dtype=np.uint8)
    captures, reads, holds = [], [], []
    key = "10906"
    before = Reading(key, 8, 2)
    current = Reading(key, 9 if mode == "level" else 8, 3 if mode == "promoted" else 2)

    def capture():
        captures.append(True)
        return frame.copy()

    def read(large, index, role, cached):
        reads.append(cached)
        if mode in {"ambiguous", "weekly_no_title"}:
            return None
        if mode == "disagree" and len(reads) == 2:
            return Reading(key, 8, 1)
        return current

    reader = SimpleNamespace(
        page=lambda f: "identity_list",
        slots=lambda *args: 1,
        team_matches=lambda *_: True,
        list_card=read,
    )
    notes = {} if mode == "new" else {key: dict(level=8, uptie=2, visual_at=time.time())}
    scan = Scanner(SimpleNamespace(capture=capture), reader, notes, mode.startswith("weekly"), {key: face(frame, 0)})
    scan.hold_verified = True
    monkeypatch.setattr("tasks.box_sync.time.sleep", lambda *_: None)
    monkeypatch.setattr(scan, "open_detail", lambda *args: holds.append(args) or current)
    scan.identities(9)
    assert len(holds) == details
    assert scan.rows == [current] and scan.seen == {key}
    if mode.startswith("weekly"):
        assert reads and not any(reads)
    if mode == "stable":
        assert reads == [key, key] and len(captures) >= 2 and scan.rows == [before]
