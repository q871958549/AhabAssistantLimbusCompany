"""Offline F8 question under a saturated clock. No selection, skill or dialog inputs."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from tasks.event.event_handling import EventHandling as Events

QUESTION = "让哪位罪人去获取许可？"
PAIR = "色欲/怠情有利"


def _frames(fault):
    rng = np.random.default_rng(8)
    shot = np.zeros((1440, 2560), np.uint8)
    shot[338:378, 1532:2242] = 174
    shot[242:322, 273:400] = 239
    marks = [shot[242:320, 146:232], shot[244:319, 1160:1270]]
    for part in marks:
        y, x = np.indices(part.shape)
        part[:] = 110 + 44 * np.sin(x / 6.0) + 12 * np.cos(y / 3.0) + rng.integers(0, 17, part.shape)
    second = shot.copy()
    for i, part in enumerate((second[242:320, 146:232], second[244:319, 1160:1270])):
        if fault in ("still", "one" if i == 0 else "other"):
            continue
        if fault == "shift":
            part[:] = np.roll(part, 3, axis=0)
        elif fault == "flash":
            part[:] += 7
        elif fault == "unrelated":
            part[:] = rng.integers(45, 178, part.shape)
        else:
            part[::2] += 7
            part[1::2] -= 7
            part[:] = np.roll(part, 3, axis=0)
    if fault == "dim":
        second[338:378, 1532:1574] = 20
    if fault == "cover":
        second[662:807, 1552:2222] = 120
    if fault == "dialog":
        second[300:320, 1402:1444] = 120
    if fault == "no_glare":
        second[242:322, 273:400] = 12
    if fault == "blank_margin":
        second[305:325, 34:48] = 120
    return Image.fromarray(shot), Image.fromarray(second)


def _ocr(monkeypatch, fault):
    from module.ocr import ocr

    boxes = np.array(
        [[[x, y], [r, y], [r, b], [x, b]] for x, y, r, b in ((353, 68, 645, 113), (222, 162, 623, 201))], float
    )
    if fault == "box":
        boxes[1, :, 1] += 32
    if fault == "nonfinite":
        boxes[0, 0, 1] = float("nan")
    pair = "色欲/怠惰有利" if fault == "clear_sloth" else PAIR

    def read(crop):
        width = crop.shape[1]
        if width == 860:
            text = [
                "色欲/忧郁有利" if fault == "bad_pair" else pair,
                "让哪位罪人上前？" if fault == "other_heading" else QUESTION,
            ]
            conf = [0.81 if fault == "low_pair" else 0.916, 0.9 if fault == "low_title" else 0.989]
            if fault == "extra":
                text.insert(0, "其他")
                conf.insert(0, 0.99)
            if fault == "modal":
                text.insert(0, "确认")
                conf.insert(0, 0.99)
            return NS(txts=text, scores=conf, boxes=boxes)
        labels = {520: QUESTION, 335: pair, 86: "00", 110: "REC"}
        wrong = {"mismatch": 520, "affinity": 335, "prefix": 86, "rec": 110}
        low = {"recheck": 520, "weak_rec": 110, "weak_prefix": 86, "weak_pair": 335}
        return NS(
            txts=["其他" if wrong.get(fault) == width else labels.get(width, "")],
            scores=[0.83 if low.get(fault) == width else 0.995],
        )

    monkeypatch.setattr(ocr, "run", read)


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "clear_sloth",
        "box",
        "nonfinite",
        "bad_pair",
        "other_heading",
        "low_pair",
        "low_title",
        "extra",
        "modal",
        "mismatch",
        "affinity",
        "prefix",
        "rec",
        "recheck",
        "weak_rec",
        "weak_prefix",
        "weak_pair",
        "dim",
        "cover",
        "dialog",
        "no_glare",
        "blank_margin",
        "still",
        "shift",
        "flash",
        "one",
        "other",
        "unrelated",
        "mixed",
        "fake_time",
    ],
)
def test_permit_requires_a_clear_card_and_two_independently_moving_marks(monkeypatch, case):
    _ocr(monkeypatch, case)
    first, second = _frames(case)
    a, b = Events.check_question(first), Events.check_question(second)
    if case == "mixed" and b:
        b = (QUESTION, "色欲/怠惰有利", b[2])
    if case == "fake_time":
        a, b = (QUESTION, PAIR, 22), (QUESTION, PAIR, 23)
    assert bool(a and b and Events.question_advanced(a, b)) == (case in ("ok", "clear_sloth"))


@pytest.mark.parametrize("case", ["ok", "frozen", "choices", "pending", "no_skip", "missing", "repeat"])
def test_permit_advances_only_the_empty_panel_once(monkeypatch, case):
    from tasks.mirror import mirror

    _ocr(monkeypatch, "")
    a, b = _frames("still" if case == "frozen" else "ok")
    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 8, None, False
    run.event_total_time = run.event_times = 0
    steps, clicks = [], []

    def capture():
        steps.append(1)
        fake.screenshot = a if len(steps) % 2 else b

    def find(path, **kw):
        if path.endswith("legend_assets.png") and len(steps) == 27:
            return (10, 12)
        if path == "event/choices_assets.png" and case == "choices":
            return (22, 12)
        if path == "event/skip_assets.png" and case != "missing" and not (case == "no_skip" and "threshold" in kw):
            return (2264, 1296)
        return None

    fake = NS(
        screenshot=a,
        find_element=find,
        click_element=lambda *a, **kw: False,
        mouse_to_blank=lambda **kw: None,
        mouse_click=lambda *a: pytest.fail("unexpected selection"),
        mouse_click_blank=lambda **kw: clicks.append(kw),
    )
    monkeypatch.setattr(mirror, "auto", fake)
    monkeypatch.setattr(mirror, "retry", capture)
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror, "back_init_menu", lambda: pytest.fail("unexpected exit"))
    monkeypatch.setattr(mirror.event_handling, "pending_sinner_check", lambda _: case == "pending")
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    run.event_handling()
    assert clicks == ([dict(coordinate=(35, 315), times=1)] if case in ("ok", "repeat") else [])


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "split",
        "damaged",
        "untouched",
        "mismatch",
        "weaker",
        "wrong",
        "multi",
        "stale",
        "unknown",
        "offset",
        "wrong_route",
        "not_observed",
        "floor",
        "moved",
        "malformed",
        "nan",
        "wrong_size",
    ],
)
def test_watch_title_retry_needs_current_route_and_distinct_complete_text(monkeypatch, case):
    from tasks.mirror import mirror

    target = "时间杀人时间复刻"
    frame = np.zeros((1440, 2560), np.uint8) if case != "wrong_size" else np.zeros((1080, 1920), np.uint8)
    task = mirror.Mirror.__new__(mirror.Mirror)
    task.floor, task._last_hud_sample_ts = 8, -100
    task._capture_bar_shot = lambda: frame
    monkeypatch.setattr(task, "_map_starlight", lambda _: None)
    mark = (7 if case == "stale" else 8, target)
    choice = dict(left_screen=case != "not_observed", title="其他" if case == "wrong_route" else target)
    task.expert_advisor = NS(
        is_enabled=True,
        current_pack_name=target,
        confirmed_pack=mark if case != "unknown" else None,
        decision_ledger=NS(floors={7 if case == "floor" else 8: dict(pack_exit=choice)}),
    )
    initial = {
        "split": ["时间杀人时", "时间"],
        "damaged": ["时间杀时间刻"],
        "untouched": [target],
        "mismatch": ["时间杀人时间复刻2"],
        "wrong": ["另一卡包"],
    }.get(case, ["时间杀人时间"])
    texts = ["时间杀人时间" if case == "moved" else target]
    if case == "multi":
        texts.append("其他")
    areas = np.array([[[22, 13], [270, 13], [270, 60], [22, 60]]], float)
    if case == "offset":
        areas[:, :, 0] += 30
    if case == "nan":
        areas[0, 0, 1] = float("nan")
    retries = []

    def read(crop):
        if crop.shape == (78, 400):
            retries.append(True)
            return NS(
                txts=texts, scores=[0.91 if case == "weaker" else 0.999], boxes=None if case == "malformed" else areas
            )
        return NS(txts=initial if crop.shape in ((60, 410), (45, 308)) else [])

    monkeypatch.setattr(mirror, "ocr", NS(run=read))
    hud = task._read_map_hud_telemetry()
    low = "".join(initial)
    repaired = case in ("missing", "split", "damaged")
    assert hud.get("pack") == task.expert_advisor.current_pack_name == (target if repaired else low)
    assert hud.get("pack_observed") == (low if repaired else None)
    assert len(retries) == int(repaired or case in ("weaker", "multi", "offset", "nan", "moved", "malformed"))
