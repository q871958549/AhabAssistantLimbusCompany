from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("case", ["clash", "heal", "failed", "pending", "no_card", "defense", "empty", "blocked",
                                  "wrong_slot", "wheel", "changed", "retry", "dropped"])
def test_only_retained_ego_after_departure_can_arm(case):
    from module.expert.ego_playback import submitted_titles

    cast = dict(title="第四根火柴之焰", loaded=case != "pending", x=800, defense_requested=case == "defense")
    row = dict(marker=(1, 1, 2), departed=case != "failed", key=case != "blocked", clash_cards=[cast])
    if case in ("heal", "dropped"):
        row.update(support=dict(x=800, title="液囊", loaded=True, retained=case == "heal"), clash_cards=[])
    if case == "empty":
        row["marker"] = None
    if case == "changed":
        cast["alternative"] = "液囊"
    log = dict(wheel_hold=case == "wheel", retry_assignment=case == "retry",
               ego_equipped=[] if case == "no_card" else [901 if case == "wrong_slot" else 800])
    assert submitted_titles(row, log) == {"clash": {"第四根火柴之焰"}, "heal": {"液囊"}}.get(case, set())


@pytest.mark.parametrize("case", ["title", "subtitle", "other", "loading", "wheel", "frozen", "reused", "popup",
                                  "no_display", "missing", "changed", "weak", "dim", "wrong_size", "no_context"])
def test_fast_forward_requires_two_live_playback_frames(monkeypatch, case):
    from module.expert import ego_playback as speed

    title, line = "第四根火柴之焰", "用于测试演出字幕的示例"
    monkeypatch.setattr(speed, "_captions", lambda: {title: {title, line}})
    first = np.zeros((1440, 2560, 3), np.uint8)
    if case == "dim":
        first[25:48, 2085:2114] = 180
    other = first.copy()
    if case != "frozen":
        other[320:650, 700:900] = 98
    if case == "reused":
        other = first
    frames = iter([None if case == "missing" else other])
    results = []

    def scan(_):
        text = {"subtitle": line, "other": "普通技能"}.get(case, title)
        if case == "changed" and results:
            text = "普通技能"
        results.append(text)
        words = [text, "更多信息"] if case == "popup" else [text]
        return SimpleNamespace(txts=words, scores=[.73 if case == "weak" else .998] * len(words))

    held = []

    def hold(display, confirm, check):
        assert display == ":7"
        if confirm():
            held.append(1)
            return 1.253
        return 0

    expected = set() if case == "no_context" else {title}
    out = speed.try_playback(
        first[:720] if case == "wrong_size" else first, expected, SimpleNamespace(run=scan), lambda: next(frames),
        lambda f: case != "loading" and not (f is other and case == "wheel"),
        hold, None if case == "no_display" else ":7", lambda: None,
    )
    ok = case in ("title", "subtitle")
    assert held == ([1] if ok else [])
    assert out == ((title, 1.253) if ok else None)
    if ok:
        assert not expected
    if case in ("no_context", "no_display", "loading", "wrong_size", "dim"):
        assert results == []


@pytest.mark.parametrize("mode", ["rebuilt", "late", "retry", "other_wave", "next", "wheel",
                                  "switched", "declined", "partial", "changed"])
def test_rebuilt_chain_only_allows_looking_for_the_unreplaced_ego_caption(mode):
    from module.expert.ego_playback import reassigned_titles

    row = dict(marker=[1, 1, 12], attempt=0, key=False, departed=False,
               clash_cards=[dict(title="障眼把戏", loaded=True, defense_requested=True),
                            dict(title="空即是色", loaded=True, defense_requested=mode == "switched")],
               reassignments=[dict(key=True, departed=mode != "declined")])
    if mode == "changed":
        row["clash_cards"][1]["alternative"] = "另一张卡"
    new = dict(wave="2/2" if mode == "other_wave" else "1/1", game_turn="13" if mode == "next" else "12",
               retry_assignment=mode != "late", submit_key_attempted=True, submit_departed=mode != "partial",
               wheel_hold=mode == "wheel")
    assert reassigned_titles(row, new, int(mode == "retry")) == ({"空即是色"} if mode == "rebuilt" else set())
