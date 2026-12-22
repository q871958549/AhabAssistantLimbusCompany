"""The walkie-talkie event has the same heading as other checks but a distinct affinity pair."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tasks.event.event_handling import EventHandling as Events

QUESTION = "让哪位罪人上前？"
AFFINITY = "色欲/忧郁有利"


def _boxes(rows):
    return np.array([[[x, y], [r, y], [r, b], [x, b]] for x, y, r, b in rows], dtype=float)


@pytest.mark.parametrize("fault", [
    "ok", "shift", "nan", "weak", "heading", "weak_title", "second_pair", "second_title", "rec",
    "extra", "dim", "covered", "panel", "choice", "partial", "backwards", "stale", "time_missing",
    "jump", "unverified", "order", "scale", "mixed",
])
def test_intercom_question_requires_the_same_printed_affinities_and_live_clock(monkeypatch, fault):
    from module.ocr import ocr

    image = np.zeros((1440, 2560), np.uint8)
    image[338:378, 1532:2242] = 100 if fault == "dim" else 180
    if fault == "covered":
        image[315, 1405] = 55
    if fault == "panel":
        image[620:770, 1630:2100] = 160
    if fault == "scale":
        image = image[::2, ::2]
    bounds = _boxes([(351, 68, 645, 115), (279, 161, 566, 202)])
    if fault == "shift":
        bounds[1] += 27
    if fault == "nan":
        bounds[0, 2, 0] = np.nan

    def read(roi):
        width = roi.shape[1]
        if width in (860, 430):
            lines = [AFFINITY, QUESTION]
            if fault == "extra":
                lines.insert(0, "确认")
            if fault == "choice":
                lines[1] = "让哪位罪人放弃？"
            if fault == "partial":
                lines[-1] = "让哪位罪人止前？"
            if fault == "order":
                lines[0] = "忧郁/色欲有利"
            scores = [.93 if fault == "heading" else .985, .89 if fault == "weak" else .924]
            return SimpleNamespace(txts=lines, scores=scores, boxes=bounds if fault != "unverified" else None)
        value = {88: "RE" if fault == "rec" else "REC", 520: "让谁上前？" if fault == "second_title" else QUESTION,
                 328: "色欲/暴食有利" if fault == "second_pair" else AFFINITY}.get(width, "")
        return SimpleNamespace(txts=(value,), scores=(.944 if fault == "weak_title" and width == 520 else .99,))

    monkeypatch.setattr(ocr, "run", read)
    stamps = iter([1917, {"stale": 1917, "backwards": 1910, "jump": 3000, "time_missing": None}.get(fault, 1929)])
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda _: next(stamps)))
    first, second = Events.check_question(image), Events.check_question(image.copy())
    if fault in ("ok", "stale", "backwards", "jump", "mixed"):
        assert first == (QUESTION, AFFINITY, 1917)
        if fault == "mixed":
            second = (QUESTION, "暴怒/色欲有利", 1929)
        assert Events.question_advanced(first, second) is (fault == "ok")
    else:
        assert second is None


@pytest.mark.parametrize("fault", [
    "ok", "correct_quote", "no_story", "wrong_score", "other_story", "mixed", "pending", "stale",
    "no_marker", "flashing", "bad_timer", "early", "jump", "reverse", "slow", "panel", "faded", "price",
    "wrong_character", "weak_character", "truncated", "weak_title", "weak_text", "unknown", "bounds", "extra",
    "wrong_roll", "wrong_threshold", "wrong_digit", "weak_digit", "no_result", "needle", "wrong_before",
])
def test_intercom_success_only_ends_a_passive_wait(monkeypatch, fault):
    from module.ocr import ocr
    from tasks.mirror import mirror

    def make(n):
        pixels = np.zeros((1440, 2560), np.uint8)
        pixels[207:504, 1450:2310] = 100 if n == 2 and fault == "faded" else 170
        if n == 1 and fault == "panel":
            pixels[279:330, 2319:2340] = 60
        if n == 2 and fault == "price":
            pixels[1230, 2222] = 161
        pixels[0, 0] = n
        return Image.fromarray(pixels)

    frames = [make(i) for i in range(3)]
    waits, seen = [], []
    t1 = {"early": 3764, "slow": 5500}.get(fault, 5057)
    t2 = {"jump": t1+340, "reverse": t1-30}.get(fault, t1+16)

    def take():
        ctrl.screenshot = frames[1 if len(waits) < 6 or fault == "stale" else 2]
        return ctrl.screenshot

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return 2264, 1296
        return name == "event/choices_assets.png" and fault == "pending" and len(waits) == 3

    def roll(frame):
        i = frame.getpixel((0, 0))
        score = "16" if fault == "needle" or (i == 1 and fault == "mixed") else "12" if fault == "wrong_score" else "15"
        stamp = (3749, t1, t2)[i] + int(i == 2 and fault == "bad_timer")
        flash = (i == 0 and fault != "no_marker") or (i == 2 and fault == "flashing")
        return "14", score, stamp, flash

    def read(crop):
        h, w = crop.shape[:2]
        if (h, w) == (231, 1184):
            seen.append(1)
            words = ['罪人希斯克利夫以“优“的结果完成了工作。', '离开收容单元的罪人胸前，多了一台会发出与收容单元内部类似的杂', '音的对讲机。']
            if fault == "correct_quote":
                words[0] = words[0].replace("优“", "优”")
            if fault == "wrong_character":
                words[0] = words[0].replace("希斯克利夫", "堂吉诃德")
            if fault == "other_story" or (fault == "wrong_before" and len(seen) == 1):
                words[1] = "获得脏污的针与线。"
            if fault == "truncated" and len(seen) == 3:
                words.pop()
            if fault == "extra":
                words.append("确认")
            scores = [.89 if fault == "weak_title" else .934, .995, .92 if fault == "weak_text" else .996]
            boxes = _boxes([(24, 31, 651, 70), (25, 79, 1049, 115), (26, 126, 208, 162)])
            return SimpleNamespace(txts=words, scores=scores, boxes=boxes+30 if fault == "bounds" else boxes)
        if (h, w) == (163, 700):
            return SimpleNamespace(txts=("高级定制", "红派裁缝之王希斯克利夫" if fault != "unknown" else "红派"),
                                   scores=(.995, .92 if fault == "weak_character" else .998))
        if (h, w) == (128, 147):
            return SimpleNamespace(txts=("13" if fault == "wrong_threshold" else "14",), scores=(.99,))
        assert (h, w) == (129, 176)
        return SimpleNamespace(txts=("16" if fault == "wrong_digit" else "15",),
                               scores=(.94 if fault == "weak_digit" else .99,))

    ctrl = SimpleNamespace(find_element=find, sleep=waits.append, take_screenshot=take)
    run = object.__new__(mirror.Mirror)
    monkeypatch.setattr(mirror, "auto", ctrl)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda *a, **kw: t1 if len(waits) == 3 else t2+len(waits)-6)
    monkeypatch.setattr(mirror.event_handling, "new_roll_story", lambda *a: False)
    monkeypatch.setattr(mirror.event_handling, "check_result_visible", lambda _: True)
    monkeypatch.setattr(Events, "completed_roll", staticmethod(roll))
    monkeypatch.setattr(ocr, "run", read)
    story = None if fault == "no_story" else (frames[0], "11" if fault == "wrong_roll" else "14", ("14", "15", 3741, False))
    assert run._wait_for_event_transition(
        3600, 1, result=fault != "no_result", story=story, allow_hint=False) is None
    if fault in ("ok", "correct_quote"):
        assert len(waits) == 6 and len(seen) == 3
    elif fault == "reverse":
        assert len(waits) == 6 and not seen
    else:
        assert len(waits) == 36
