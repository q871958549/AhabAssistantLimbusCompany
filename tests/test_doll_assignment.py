"""One verified alternative to two ineffective auto-assignment buttons."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("case", ["empty", "hover_empty", "unknown", "lit", "missing", "damage_lost", "stale"])
def test_only_a_sent_damage_click_can_offer_one_fresh_observation(case):
    from tasks.battle.stalled_doll import select_damage

    seen, clicks = [], []
    data = [np.full((2, 2), i) for i in range(4)]
    states = ["empty", "empty", case, "unknown"]
    frames = iter([data[0], data[1], None if case == "missing" else data[2], data[3]])
    proof = {"targeting": {}} if case == "stale" else {}

    def assist(original):
        seen.append(original)
        return True

    result = select_damage(
        lambda: next(frames),
        lambda f: states[f[0, 0]],
        lambda *a, **kw: True,
        lambda *p: not clicks.append(p) and case != "damage_lost",
        marker=("1/1", "3"),
        evidence=proof,
        assist=assist,
    )
    expected = case in ("empty", "hover_empty", "unknown")
    assert clicks == ([] if case == "stale" else [(2021, 1170)])
    assert result == expected and len(seen) == int(expected)
    if seen:
        assert seen[0] is data[1]


@pytest.mark.parametrize("case", ["ok", "desktop", "pause", "wrong", "lost", "shift", "stop", "exception", "weak"])
def test_track_under_lock_returns_to_origin_if_not_verified(monkeypatch, case):
    from module.automation.input_handlers import AbstractInput, isolated_x11, linux_input

    adapter = object.__new__(linux_input.LinuxInput)
    AbstractInput.__init__(adapter)
    stop = threading.Event()
    adapter.bind_stop_event(stop)
    monkeypatch.setattr(stop, "wait", lambda _: stop.is_set())
    monkeypatch.setattr(linux_input.time, "sleep", lambda _: None)
    display = [None if case == "desktop" else ":2"]
    monkeypatch.setattr(linux_input, "get_isolated_x11_display", lambda: display[0])
    monkeypatch.setattr(adapter, "_window_is_ready", lambda: True)
    monkeypatch.setattr(adapter, "pos_offset", lambda x, y: (x, y))
    monkeypatch.setattr(adapter, "_clamp_to_active_monitor", lambda x, y: (x, y))
    adapter.is_pause = case == "pause"
    moves, ups = [], []
    mouse = SimpleNamespace(
        moveTo=lambda x, y, **kw: moves.append((x, y)),
        position=lambda: moves[-1],
        mouseDown=lambda: None,
        mouseUp=lambda: ups.append(moves[-1]),
    )
    monkeypatch.setattr(isolated_x11, "get_isolated_x11_backend", lambda _: mouse)
    origin, target = (889, 1145), (1407, 796)

    def preview():
        if case == "exception":
            raise ValueError("preview")
        if case == "stop":
            stop.set()
        if case == "shift":
            display[0] = ":3"
        return case != "weak"

    def attempt():
        return adapter.mouse_drag_tracked(
            ":2",
            origin,
            (889, 991),
            (2138, 950),
            lambda: case != "wrong",
            lambda: None if case == "lost" else target,
            preview,
        )

    if case == "exception":
        with pytest.raises(ValueError):
            attempt()
    else:
        assert attempt() is (case == "ok")
    assert ups == ([] if case in ("desktop", "pause", "wrong") else [target if case == "ok" else origin])
    if case == "desktop":
        assert not moves
        assert adapter.mouse_click_settled(1, 1, isolated=":2") is False
    assert not adapter.mouse_click_settled(1, 1, isolated=":2", expires=-1)


def proof():
    return dict(
        marker=[1, 1, 3],
        before=["empty", "empty"],
        damage_input="sent",
        after=["unknown"],
        start_input="not_attempted",
        ready=False,
    )


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "late",
        "weak",
        "target",
        "dead",
        "sp",
        "roster",
        "read",
        "mixed",
        "lit",
        "shared",
        "lost",
        "moving",
        "mismatch",
        "partial",
        "unknown",
        "click",
        "repeat",
    ],
)
def test_verified_badges_and_two_complete_frames_before_one_start(monkeypatch, case):
    from tasks.battle import doll_assignment as assign

    base = np.zeros((1440, 2560, 3), np.uint8)
    base[193:232, 1507:1944:2] = 255
    state = proof()
    if case == "lit":
        state["after"] = ["lit", "unknown"]
    if case == "repeat":
        state["targeting"] = {}
    sent, starts, frames = [], [], []
    hp = [260] * 7
    monkeypatch.setattr(assign, "_empty", lambda f, r: case != "roster")
    monkeypatch.setattr(assign.battle, "detect_battle_columns_bgr", lambda *a: [])
    monkeypatch.setattr(
        assign.battle,
        "read_columns_vitals_batch_bgr",
        lambda *a: {i: (x if case != "dead" else 15, 10 if case == "sp" else 45) for i, x in enumerate(hp)},
    )
    monkeypatch.setattr(assign, "_source", lambda *a: case != "read")
    monkeypatch.setattr(assign, "_board", lambda f, r, n: case != "partial" or n < 3)
    clock = [100]
    monkeypatch.setattr(assign, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    anchors = iter([(1401, 794), (1430, 793)] if case == "moving" else [(1402, 793)] * 14)
    monkeypatch.setattr(assign, "_anchor", lambda *a: None if case == "target" else next(anchors))
    verdicts, checks = [], []

    def assess(*args):
        verdicts.append(1)
        if case == "late":
            clock[0] += 80
        if case == "weak":
            return ""
        return "绝对优势" if case == "mixed" and len(verdicts) == 2 else "优势"

    def ready(*args):
        checks.append(1)
        return case != "mismatch" or len(checks) < 2

    def capture():
        frames.append(1)
        return None if case == "unknown" else base if case == "shared" else base.copy()

    def drag(display, p, lift, park, source, locate, preview):
        assert display == ":2" and p == assign.PLAN[len(sent)].source
        if source() and locate() and preview():
            sent.append(p)
            return case != "lost"
        return False

    monkeypatch.setattr(assign, "_verdict", assess)
    monkeypatch.setattr(assign, "_ready", ready)

    def attempt():
        return assign.assign(
            base,
            state,
            capture,
            lambda t: None,
            drag,
            lambda *p, **k: not starts.append((p, k)) and case != "click",
            ":2",
        )

    assert attempt() is (case == "ok")
    assert starts == ([((1834, 1117), {"isolated": ":2", "expires": 105})] if case in ("ok", "click") else [])
    if starts:
        assert len(verdicts) == 14 and len(checks) == 2 and len(state["targeting"]["confirmed"]) == 7
        assert state["start_input"] == ("sent" if case == "ok" else "unconfirmed")
    if "targeting" in state:
        before = (len(sent), len(frames), len(starts))
        assert not attempt() and before == (len(sent), len(frames), len(starts))
    if case == "partial":
        assert len(sent) == 3 and len(state["targeting"]["confirmed"]) == 2


@pytest.mark.parametrize(
    "header,enemy,who,expected",
    [
        ("优势", "积累诅咒", "环指父辈鸿璐", True),
        ("劣势", "积累诅咒", "环指父辈鸿璐", False),
        ("单方面攻击", "积累诅咒", "环指父辈鸿璐", False),
        ("优势", "转移符咒", "环指父辈鸿璐", False),
        ("优势", "积累诅咒", "广播室鸿璐", False),
        ("优势", "确认积累诅咒", "环指父辈鸿璐", False),
    ],
)
def test_only_matching_favorable_attack_preview(monkeypatch, header, enemy, who, expected):
    from tasks.battle import doll_assignment as assign

    texts = iter([header, who + "技能效果", enemy + "技能效果"])
    monkeypatch.setattr(assign, "_text", lambda _: next(texts))
    assert bool(assign._verdict(np.empty((1, 1)), assign.PLAN[0])) == expected


def test_gear_can_light_after_three_cards_and_cannot_prove_seven():
    from tasks.battle import doll_assignment as assign

    f = np.zeros((1440, 2560, 3), np.uint8)
    for i, card in enumerate(assign.PLAN):
        x, y = card.badge
        f[y - 8 : y, x - 10 : x + 10] = 230
        assert assign._badges(f) == (True,) * (i + 1) + (False,) * (6 - i)


def test_a_partial_assignment_is_neither_an_empty_board_nor_a_restart_receipt(tmp_path):
    from scripts.ops import mirror_repair, mirror_report
    from scripts.ops.mirror_state import write_json

    info = proof()
    info.update(after=["empty"], targeting={"confirmed": ["A", "B"], "stage": "preview"})
    event = dict(
        last_wave_turn=[1, 1, 3],
        recent_wave_turns=[[1, 1, 3]],
        verified_advances=0,
        damage_fallback=info,
        floor=3,
        battle_restarts=0,
        deadline_reached=True,
        stalled=True,
    )
    write_json(tmp_path / "cycle_summary.json", dict(battle_events=[event], outcome="stuck_battle_timeout"))
    assert not mirror_repair._unchanged_failure(tmp_path, last=False)
    assert "2/7" in mirror_report._damage_fallback_note(event)
    info.update(ready=True, start_input="sent", targeting={"confirmed": list("ABCDEFG"), "stage": "start"})
    assert "未确认回合推进" in mirror_report._damage_fallback_note(event)
    event["exit_scene"] = "reward"
    assert not mirror_report._damage_fallback_note(event)
