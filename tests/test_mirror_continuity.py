"""The local observer never drives the game, even on stale or conflicting evidence."""

import json
from types import SimpleNamespace

import pytest

from scripts.ops import mirror_continuity as watch

RUN = "farm_20261220_043726"
SIG = "ab" * 16


def heartbeat(turn=2, seq=1):
    return {"scene": "battle", "floor": 5, "progress_seq": seq, "detail": f"turn_submit #{seq}",
            "battle": {"last_wave_turn": [1, 1, turn], "verified_advances": turn-1, "battle_restarts": 0}}


def test_submit_pulse_cannot_hide_static_battle():
    start = watch.advance({}, "A", heartbeat(), 100, lambda: pytest.fail("early probe"))
    one = watch.advance(start, "A", heartbeat(seq=2), 250, lambda: SIG)
    two = watch.advance(one, "A", heartbeat(seq=3), 255, lambda: SIG)
    assert not one["alert"] and not two["alert"]
    stuck = watch.advance(two, "A", heartbeat(seq=4), 310, lambda: SIG)
    assert stuck["alert"] == "stationary" and stuck["since"] == 100
    assert watch.advance(stuck, "A", heartbeat(seq=5), 370, lambda: SIG)["since"] == 100
    for identity, sample in [("A", heartbeat(turn=3)), ("B", heartbeat()), ("A", dict(heartbeat(), floor=6)),
                            ("A", dict(heartbeat(), scene="reward"))]:
        new = watch.advance(stuck, identity, sample, 370, lambda: pytest.fail("reset"))
        assert not new["alert"] and new["since"] == 370


@pytest.mark.parametrize("scene", ["event", "shop", "battle", "extreme_battle", "start"])
def test_animation_or_lost_display_never_proves_stationary(scene):
    h = dict(heartbeat(), scene=scene)
    first = watch.advance({}, "A", h, 100, lambda: "")
    second = watch.advance(first, "A", h, 260, lambda: SIG)
    moved = watch.advance(second, "A", h, 320, lambda: "ff"*16)
    assert not moved["alert"]
    absent = watch.advance(moved, "A", h, 380, lambda: "")
    assert absent["alert"] != "stationary" and not absent.get("sig")
    again = watch.advance(absent, "A", h, 440, lambda: SIG)
    assert again["alert"] != "stationary"


def test_long_activity_without_confirmed_turn_and_recovery():
    old = watch.advance({}, "A", heartbeat(), 100, lambda: "")
    for at in range(160, 461, 60):
        old = watch.advance(old, "A", heartbeat(seq=at), at, lambda: f"{at % 19:02x}"*16)
    assert old["alert"] == "progress"
    assert not watch.advance(old, "A", heartbeat(turn=3), 520, lambda: "")["alert"]


def test_dispatch_between_samples_resets_even_on_same_floor():
    old = watch.advance({}, "A", heartbeat(), 100, lambda: SIG)
    h = dict(heartbeat(), recent_transitions=[{"scene": "search_road", "seq": 21}, {"scene": "battle", "seq": 22}])
    assert watch.advance(old, "A", h, 250, lambda: pytest.fail("new fight"))["since"] == 250


def test_malformed_or_stale_samples_do_not_join_incidents():
    old = watch.advance({}, "A", heartbeat(), 100, lambda: SIG)
    for now in (90, 1500):
        assert watch.advance(old, "A", heartbeat(), now, lambda: pytest.fail("old sample"))["since"] == now


@pytest.mark.parametrize("kind", ["stray", "editor", "relative", "foreign", "extra", "valid", "push"])
def test_runner_bound_to_this_tree_and_exact_out_dir(kind):
    path = watch.OPS / RUN
    args = ["python", "-u", "scripts/ops/run_mirror_cycle.py", "--out-dir"]
    if kind == "stray":
        path = watch.OPS / "farm_backup"
    elif kind == "foreign":
        args[2] = "/tmp/run_mirror_cycle.py"
    elif kind == "relative":
        path = watch.OPS / ".." / RUN
    elif kind == "editor":
        args[0] = "vim"
    elif kind == "extra":
        args.extend([str(path), "--out-dir"])
    elif kind == "push":
        path = watch.OPS / "mirror_loop" / "run_20261220_014321"
    actual = watch.runner_dir(args+[str(path)], watch.ROOT)
    assert actual == (path if kind in ("valid", "push") else None)


def test_only_unique_visible_player_window():
    def window(pid=101, title="LimbusCompany", visible=2):
        return SimpleNamespace(get_wm_name=lambda: title, get_attributes=lambda: SimpleNamespace(map_state=visible),
                               get_full_property=lambda *_: SimpleNamespace(value=[pid]))
    ok = window()
    other = [window(102), window(title="Other game"), window(visible=0)]
    assert watch.game_window(other+[ok], 101, 42) is ok
    assert watch.game_window(other, 101, 42) is None
    assert watch.game_window([ok, window()], 101, 42) is None


def test_tick_rechecks_ownership_and_only_notifies_once(monkeypatch, tmp_path):
    run = tmp_path / RUN
    run.mkdir()
    state = tmp_path / "sample.json"
    (run / "last_progress.json").write_text(json.dumps(heartbeat()))
    current = (run, 55, 77)
    calls = []
    monkeypatch.setattr(watch, "live", lambda: current)
    monkeypatch.setattr(watch, "signature", lambda pid: SIG)
    monkeypatch.setattr(watch, "notify_once", lambda *a, **kw: calls.append(a))
    for at in (100, 250, 310, 370):
        watch.tick(state, at)
    assert len(calls) == 1 and json.loads(state.read_text())["alert"] == "stationary"
    current = None
    watch.tick(state, 400)
    assert json.loads(state.read_text()) == {"idle": True}
    assert len(calls) == 1
    assert not list(run.glob("*.png"))


@pytest.mark.parametrize("changed", ["owner", "heartbeat", "daily"])
def test_never_notify_after_rollover_or_during_daily(monkeypatch, tmp_path, changed):
    run = tmp_path / RUN
    run.mkdir()
    state = tmp_path / "sample.json"
    current = (run, 55, 77)
    monkeypatch.setattr(watch, "live", lambda: current)
    monkeypatch.setattr(watch, "notify_once", lambda *a, **kw: pytest.fail("obsolete alert"))
    if changed == "daily":
        monkeypatch.setattr(watch, "signature", lambda *_: pytest.fail("preflight probe"))
        for at in (100, 250, 310, 440, 500):
            watch.tick(state, at)
        assert json.loads(state.read_text()) == {"idle": True}
        return
    beat = run / "last_progress.json"
    beat.write_text(json.dumps(heartbeat()))
    monkeypatch.setattr(watch, "signature", lambda _: SIG)
    watch.tick(state, 100)
    watch.tick(state, 250)

    def raced(_):
        nonlocal current
        if changed == "owner":
            current = (run, 56, 77)
        else:
            beat.write_text(json.dumps(heartbeat(turn=3)))
        return SIG

    monkeypatch.setattr(watch, "signature", raced)
    watch.tick(state, 310)
    assert not json.loads(state.read_text())["alert"]


def test_hash_reads_only_nine_small_bands():
    pytest.importorskip("Xlib")
    reads = []

    def read(x, y, w, h, *_):
        assert x == 0 and w == 2560 and h == 8
        reads.append(y)
        return SimpleNamespace(data=bytes([y // 8 % 255]) * (w*h*4))

    result = watch.sample_bands(SimpleNamespace(get_image=read), 2560, 1440)
    assert reads == list(range(76, 1440, 160))
    assert len(result) == 32 and int(result, 16) != 0
