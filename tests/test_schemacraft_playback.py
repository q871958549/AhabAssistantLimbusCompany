"""Only the Schemacraft in-battle cinematic may receive the playback hold."""

import json

import pytest
from PIL import Image

from module.navigation.schema_types import Observation, Word
from module.perception.schema_playback import banner, equipped, title_at
from scripts.ops.schema_playback import Playback


def sample(shade=100):
    frame = Image.new("RGB", (2560, 1440))
    for box in [(0, 40, 406, 200), (2120, 1250, 2560, 1440)]:
        frame.paste((227, 95, 12), box)
    frame.paste((shade, 72, 55), (700, 500, 1600, 1000))
    return frame


def test_equipped_only_reads_current_auto_use_grid():
    words = (
        Word("ZAYIN桑丘之血", 234, 428, 0.88),
        Word("魔弹", 1690, 558, 0.98),
        Word("盲目", 2045, 1202, 1),
        Word("套索", 760, 558, 0.43),
    )
    names = {"桑丘之血", "魔弹", "盲目", "套索"}
    assert equipped(Observation("strategy_on", words), names) == {"桑丘之血", "魔弹"}
    assert not equipped(Observation("cards", words), names)
    assert not equipped(Observation("strategy_off", words), names)


def test_playback_needs_both_corner_bands_and_an_empty_press_point():
    frame = sample()
    assert banner(frame)
    assert not banner(frame.resize((1280, 720)))
    for region in [(0, 0, 512, 210), (2000, 1100, 2560, 1440), (2082, 20, 2119, 53)]:
        other = frame.copy()
        other.paste((220, 220, 220), region)
        assert not banner(other)
    good = Word("桑丘之血", 2320, 1350, 0.99)
    assert title_at((good,), {"桑丘之血"}) == "桑丘之血"
    assert not title_at((good,), {"电线杆"})
    for bad in (Word("桑丘之血", 2320, 1350, 0.82), Word("桑丘之血", 1400, 1350, 1), Word("确认", 2300, 1352, 1)):
        assert not title_at((bad,), {"桑丘之血"})


@pytest.mark.parametrize("case", ["play", "busy", "repeat", "wrong", "frozen", "expired", "lost", "no_grid", "popup"])
def test_hold_has_a_second_live_title_and_releases_on_scene_change(tmp_path, monkeypatch, case):
    import scripts.ops.schema_playback as speed

    first = sample()
    second = sample(130)
    end = Image.new("RGB", (2560, 1440))
    shots = iter([first, first if case == "frozen" else second, second, end])
    detected = iter(["魔弹", "套索" if case == "wrong" else "魔弹"])
    monkeypatch.setattr(speed, "read_title", lambda *a: next(detected))
    monkeypatch.setattr(speed, "load_titles", lambda *_: set() if case == "no_grid" else {"魔弹"})
    events = []

    def hold(display, confirm, live):
        assert display == ":7"
        if confirm() and live():
            events.append("down")
            assert not live()
            events.append("up")
            return 0.84
        return 0.0

    p = Playback(tmp_path, lambda: next(shots), None, ":7", lambda: case != "busy", lambda: case != "lost", hold)
    if case == "popup":
        second.paste((7, 7, 7), (2100, 1230, 2560, 1440))
    if case == "repeat":
        p.blocked = True
    ok = p.attempt("124-fight", 0 if case == "expired" else float("inf"))
    assert ok == (case == "play")
    assert events == (["down", "up"] if ok else [])
    if ok:
        row = json.loads((tmp_path / "playback.jsonl").read_text())
        assert row["title"] == "魔弹" and row["held_seconds"] == 0.84
        assert p.blocked


@pytest.mark.parametrize("case", ["live", "care", "prior_run", "lost_owner", "reward", "modal", "not_fighting"])
def test_runner_only_watches_a_fight_it_sent(tmp_path, monkeypatch, case):
    from tasks.schemacraft import Run

    watched = []
    run = Run(
        tmp_path,
        lambda: None,
        lambda _: None,
        lambda _: None,
        care_only=case == "care",
        playback=lambda *a: watched.append(a),
    )
    run.fight_shot = None if case == "prior_run" else "91-fight"
    run.state = {
        "evidence": "89-fight" if case == "lost_owner" else "91-fight",
        "active": True,
        "after": "map" if case == "not_fighting" else "battle",
    }
    run.last = Observation({"reward": "cards", "modal": "blocked"}.get(case, "unknown"), ())
    results = iter(["unknown", "defer"])
    monkeypatch.setattr(run, "step", lambda: next(results))
    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    assert run.play(12) == "defer"
    assert bool(watched) == (case == "live")


def test_glare_does_not_permit_start_or_a_second_press(monkeypatch, tmp_path):
    import scripts.ops.schema_playback as speed

    frame = sample()
    frame.paste((174, 174, 174), (2083, 23, 2118, 50))
    assert not banner(frame) and banner(frame, holding=True)
    monkeypatch.setattr(speed, "load_titles", lambda *_: {"覆水难收"})
    monkeypatch.setattr(speed, "read_title", lambda *_: "覆水难收")
    monkeypatch.setattr(speed.time, "monotonic", lambda: 10.0)
    p = Playback(tmp_path, sample, None, ":7", lambda: True, lambda: True, lambda *_: pytest.fail("duplicate hold"))
    p.last_hold = ("9-fight", "覆水难收", 7.5)
    assert not p.attempt("9-fight", 12.0)


def test_input_check_only_rechecks_a_missing_owner(monkeypatch):
    from scripts.ops import schemacraft as cli

    game = (111, ":2")
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    answers = iter([None, game, game, (222, ":2")])
    monkeypatch.setattr(cli.box_sync, "session", lambda: next(answers))
    monkeypatch.setattr(cli.mirror_input_guard, "idle", lambda _: True)
    assert cli.input_available(game)
    assert not cli.input_available(game)
    monkeypatch.setattr(cli.mirror_input_guard, "idle", lambda _: False)
    assert not cli.input_available(game)
