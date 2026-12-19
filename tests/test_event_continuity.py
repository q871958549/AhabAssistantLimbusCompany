"""Idle question and post-roll transitions must stay on verified event pages."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tasks.event.event_handling import EventHandling as Events


def _read(text):
    return SimpleNamespace(txts=(text,), scores=(.99,))


@pytest.mark.parametrize("title,pair,heading,x", [
    ("谁来放下石头？", "怠惰/忧郁有利", "怠情/忧郁有利", 349),
    ("应该让谁去呢？", "傲慢/嫉妒有利", "业姿傲慢/嫉妒有利", 224),
])
@pytest.mark.parametrize("fault", [
    "ok", "shift", "low", "changed", "price", "button", "active", "dark", "still", "one_region", "different",
])
def test_bright_intro_needs_both_printed_lines_and_independent_motion(monkeypatch, title, pair, heading, x, fault):
    from module.ocr import ocr

    f = np.zeros((1440, 2560), dtype=np.uint8)
    f[207:504, 1450:2310] = 80 if fault == "dark" else 170
    if fault == "button":
        f[560:730, 1499:2285] = 154
    if fault == "active":
        f[312:326, 35:56] = 150
    f[242:322, 273:400] = np.tile(np.arange(127, dtype=np.uint8)+80, (80, 1))
    f[255:306, 1120:1180] = np.tile(np.arange(60, dtype=np.uint8)*3, (51, 1))
    boxes = np.array([[[x, 66], [646, 66], [646, 116], [x, 116]],
                      [[296, 160], [546, 160], [546, 206], [296, 206]]])
    header = SimpleNamespace(txts=(heading, title), scores=(.91, .7 if fault == "low" else .99),
                             boxes=boxes + (65 if fault == "shift" else 0))

    def read(image):
        h, w = np.asarray(image).shape[:2]
        if w > 800:
            return header
        if w > 450:
            return _read("消耗狂气？" if fault == "price" else title)
        if w >= 300:
            return _read("色欲/暴食有利" if fault == "changed" else pair)
        return _read("")

    monkeypatch.setattr(ocr, "run", read)
    first = Events.check_question(Image.fromarray(f))
    if fault not in ("ok", "still", "one_region", "different"):
        assert first is None
        return
    assert first[:2] == (title, pair)
    if fault != "still":
        f[242:322, 273:400] += 10
    if fault not in ("still", "one_region"):
        f[255:306, 1120:1180] += 12
    second = Events.check_question(Image.fromarray(f))
    if fault == "different":
        second = ("其他", *second[1:])
    assert Events.question_advanced(first, second) is (fault == "ok")


@pytest.mark.parametrize("case", [
    "ok", "stale", "changed_score", "other", "clock_back", "paused", "pending", "continue", "not_selected",
])
def test_post_roll_requires_new_narration_and_never_repeats(monkeypatch, case):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 5, None, False
    run.event_total_time = run.event_times = 0
    count, clicks = [], []

    def find(name, **kwargs):
        if name == "event/skip_assets.png":
            return (2264, 1296)
        if name == "event/perform_the_check_feature_assets.png":
            return len(count) == 1 and case != "not_selected"
        return name == "mirror/road_in_mir/legend_assets.png" and len(count) == 29

    def roll(_):
        i = len(count)
        later = i > 9
        score = "18" if later and case == "changed_score" else "16"
        return "11", score, (10 if later and case == "clock_back" else 100+i*10), not later

    def story(_):
        if case == "other":
            return None
        return case == "stale" or len(count) > 9

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        find_element=find, screenshot=object(), mouse_to_blank=lambda **kw: None, click_element=lambda *a, **kw: False,
        mouse_click_blank=lambda **kw: clicks.append((len(count), kw))))
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror, "retry", lambda: count.append(True))
    monkeypatch.setattr(mirror.event_handling, "decision_event_handling", lambda: True)
    monkeypatch.setattr(mirror.event_handling, "pending_sinner_check",
                        lambda _: case == "pending" and len(count) > 9)
    monkeypatch.setattr(mirror.event_handling, "check_continue_visible", lambda _: case == "continue")
    monkeypatch.setattr(mirror.event_handling, "completed_roll", roll)
    monkeypatch.setattr(mirror.event_handling, "rabbit_story", story)
    monkeypatch.setattr(mirror.event_handling, "check_question", lambda _: None)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: case == "paused" and len(count) > 9)
    run.event_handling()
    expected = 0 if case == "not_selected" else 2 if case == "ok" else 1
    assert len(clicks) == expected
    assert all(kw == {"coordinate": (35, 315), "times": 1} for _, kw in clicks)


@pytest.mark.parametrize("case", [
    "ok", "stale", "single_region", "incomplete", "other", "low", "price", "heading", "dark", "no_rec", "choice",
])
def test_chicken_debate_needs_full_page_cue_and_two_moving_regions(monkeypatch, case):
    from module.ocr import ocr

    lines = ["几个人挡住了前进的路线。", "他们坐在桌前，互相大声争吵着。", "看这多肉的一块！丰富的汁水正在顺着那些甘美肉质的纤维流淌",
             "这就是鸡肉存在的意义！", "大错特错。这一块有着纯净的口味，没有一点油脂会玷污你的舌尖。",
             "这才是真正的好货。", "两个人同时转身看向了过来。", "“嘿，那边的！告诉我们哪个更好！"]
    if case == "incomplete":
        lines.pop()
    if case == "other":
        lines[-1] = "另外一句话！"
    if case == "price":
        lines[4] = "是否消耗经费？"

    def read(image):
        h, w = np.asarray(image).shape[:2]
        if w == 860:
            return _read("确认") if case == "heading" else SimpleNamespace(txts=(), scores=())
        if w == 99:
            return _read("RE" if case == "no_rec" else "REC")
        return SimpleNamespace(txts=lines, scores=[.99]*(len(lines)-1)+[.72 if case == "low" else .99])

    f = np.zeros((1440, 2560), dtype=np.uint8)
    f[1011:1030, 157:694:2] = 180
    if case == "choice":
        f[677:712, 1699:2144] = 165
    f[242:322, 273:400] = np.tile(np.arange(127, dtype=np.uint8), (80, 1))
    f[255:306, 1120:1180] = np.tile(np.arange(60, dtype=np.uint8), (51, 1))
    monkeypatch.setattr(ocr, "run", read)
    marker = iter([case != "dark", False])
    monkeypatch.setattr(Events, "_page_marker", staticmethod(lambda _: next(marker)))
    first = Events.check_question(Image.fromarray(f))
    if case in {"incomplete", "price", "low", "other", "choice", "heading", "no_rec"}:
        assert first is None
        return
    assert first is not None
    if case != "stale":
        f[242:322, 273:400] += 9
    if case not in ("stale", "single_region"):
        f[255:306, 1120:1180] += 5
    second = Events.check_question(Image.fromarray(f))
    assert second is not None
    assert Events.question_advanced(first, second) is (case == "ok")
