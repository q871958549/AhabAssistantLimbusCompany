"""The F2 dance has a second narration after a choice and a blinking receipt."""

from types import SimpleNamespace

import pytest
from PIL import Image

from tasks.mirror import mirror

DANCE = (
    "闪耀的灯光照射着一片嘈杂的地方。似乎正在举办一场鸡群的舞会这是探戈啊。"
    "看着它们那像是跳舞又像是摔跤的动作，注意到其中一只鸡身上流出了酱汁。它似乎并没有注意到这一点"
)


def stage(monkeypatch, run):
    from tasks.event.event_handling import EventHandling

    monkeypatch.setattr(mirror, "event_handling", EventHandling())
    run.floor, run.progress_heartbeat, run.defense_for_solo = 2, None, False
    run.event_total_time = run.event_times = 0
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *args: False)
    monkeypatch.setattr(mirror, "back_init_menu", lambda: pytest.fail("no lobby recovery"))


@pytest.mark.parametrize("case", ["ok", "short", "old", "no_choice", "changed", "other", "reset", "panel"])
def test_needle_after_dance_needs_two_new_frames(monkeypatch, case):
    run = object.__new__(mirror.Mirror)
    stage(monkeypatch, run)
    frames, waits, clicks = [], [], []
    event = mirror.event_handling
    needle = "".join(event.NEEDLE_LINES)

    def step():
        frames.append(True)
        auto.screenshot = object()
        return True

    def capture():
        waits.append(True)
        auto.screenshot = object()
        return True

    def find(name, **kwargs):
        if name == "event/skip_assets.png":
            return 2264, 1296
        if name == "mirror/road_in_mir/legend_assets.png" and len(frames) == 36:
            return 12, 44
        if name == "event/select_to_gain_ego.png" and case != "no_choice" and len(frames) == 26:
            return [(1500, 400)]
        if name == "event/perform_the_check_feature_assets.png" and case == "panel" and waits:
            return True

    def clock(image, **kwargs):
        return 1100 + len(frames) + len(waits)

    def question(image):
        if len(frames) in (24, 25):
            return DANCE[:-1] if case == "short" else DANCE, "narration", clock(image)
        if not waits:
            return None
        if case == "old":
            return DANCE, "narration", clock(image)
        if case == "other" or (case == "changed" and len(frames) == 34):
            return "另一段故事。", "narration", clock(image)
        return needle, "narration", 500 if case == "reset" and len(frames) > 32 else clock(image)

    auto = SimpleNamespace(
        find_element=find,
        screenshot=None,
        take_screenshot=capture,
        sleep=lambda _: None,
        click_element=lambda *a, **kw: False,
        mouse_to_blank=lambda **kw: None,
        mouse_click=lambda *a: None,
        mouse_click_blank=lambda **kw: clicks.append(len(frames)),
    )
    monkeypatch.setattr(mirror, "auto", auto)
    monkeypatch.setattr(mirror, "retry", step)
    monkeypatch.setattr(type(event), "intro_clock", staticmethod(clock))
    monkeypatch.setattr(type(event), "check_question", staticmethod(question))
    monkeypatch.setattr(type(event), "decision_event_handling", staticmethod(lambda: False))
    run.event_handling()
    assert clicks == ([25, 34] if case == "ok" else [25])
    if case == "ok":
        assert len(waits) == 3
    if case in ("old", "other", "no_choice", "short"):
        assert len(waits) == 36


@pytest.mark.parametrize("case", ["lit", "dark", "changed", "interrupted", "reset", "wrong", "pending", "stale"])
def test_dark_needle_pair_waits_for_a_fresh_lit_pair_once(monkeypatch, case):
    run = object.__new__(mirror.Mirror)
    stage(monkeypatch, run)
    run._pending_needle_award = (2, 2000, mirror.time.monotonic())
    frames, clicks = [], []
    event = mirror.event_handling

    def step():
        frames.append(True)
        if len(frames) >= 26 and case == "stale":
            return True
        auto.screenshot = Image.new("L", (2560, 1440), len(frames))
        return True

    def find(name, **kwargs):
        if name == "event/skip_assets.png":
            return 2264, 1296
        if name == "mirror/road_in_mir/legend_assets.png":
            return len(frames) == 29
        return False

    def roll(image):
        i = image.getpixel((0, 0))
        return (
            "14",
            "12" if case == "wrong" else "16",
            (2200 if case == "reset" and i >= 26 else 2400) + i,
            i >= 26 and case != "dark",
        )

    def receipt(a, b, clock):
        return a is not b and case != "changed" and roll(a)[3] and roll(b)[3] and clock == 2000

    auto = SimpleNamespace(
        find_element=find,
        screenshot=None,
        mouse_to_blank=lambda **kw: None,
        click_element=lambda name, **kw: case == "interrupted"
        and len(frames) == 26
        and name == "event/proceed_assets.png",
        mouse_click_blank=lambda **kw: clicks.append(len(frames)),
    )
    monkeypatch.setattr(mirror, "auto", auto)
    monkeypatch.setattr(mirror, "retry", step)
    monkeypatch.setattr(type(event), "check_question", staticmethod(lambda _: None))
    monkeypatch.setattr(type(event), "completed_roll", staticmethod(roll))
    monkeypatch.setattr(type(event), "needle_award_advanced", staticmethod(receipt))
    monkeypatch.setattr(type(event), "pending_sinner_check", staticmethod(lambda _: case == "pending"))
    monkeypatch.setattr(type(event), "check_continue_visible", staticmethod(lambda _: False))
    run.event_handling()
    assert clicks == ([27] if case == "lit" else [])
