"""Regression evidence from the floor 12 repeated selection and stalled E.G.O wheel."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from module.expert import battle_receipts as receipts
from module.expert import extreme_battle as eb

GOLDEN = Path(__file__).parent / "fixtures/golden"


@pytest.mark.parametrize("scale", [1., .75, .5])
def test_badge_is_bound_to_the_actual_skill_column(scale):
    frame = cv2.imread(str(GOLDEN / "f11_focused_unlinked_ego_slots.jpg"))
    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    found = [i for i in range(7) if receipts.ego_badge(frame, 720.1 + i * 162.125, scale)]
    assert found == [1, 3]
    assert not receipts.ego_badge(None, 1206.5, scale)
    assert not receipts.ego_badge(np.zeros_like(frame), 1206.5, scale)
    assert not receipts.ego_badge(frame[:100], 1206.5, scale)


@pytest.mark.parametrize("case", ["missing", "drawer", "wrong", "same", "transient", "delayed", "ok", "wheel"])
def test_only_a_new_stable_badge_can_confirm_equip(monkeypatch, case):
    board, wheel, drawer, other, equipped = range(5)
    last = dict(missing=None, drawer=drawer, wrong=other, same=equipped, transient=board,
                delayed=equipped, ok=equipped, wheel=wheel)[case]
    first = equipped if case in ("ok", "transient") else board if case == "delayed" else last
    shots = iter([equipped if case == "same" else board, wheel, first, last, last])
    clicks = []
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(shots, last))
    monkeypatch.setattr(eb, "_long_press_portrait", lambda *a: None)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *xy: clicks.append(xy))
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", lambda *a, **kw: ((1200, 420), True, "", ["液囊"]))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (f == wheel, ""))
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda f, s: f == drawer)
    monkeypatch.setattr(receipts, "ego_badge", lambda f, x, s: f == equipped or (f == other and x != 720))
    diag = {}
    ok = eb._equip_ego_on_slot(720, 1., eb.ExtremeBattleConfig(), diag_out=diag)
    assert ok is (case in ("ok", "delayed"))
    assert len(clicks) == (0 if case == "same" else 1)
    assert diag["confirmed"] == ok


@pytest.mark.parametrize("case", ["lost", "fading", "still_dim", "manual_ready", "drawer"])
def test_dim_board_never_triggers_a_second_submit(monkeypatch, case):
    actions = []
    board, dim, gone, drawer = [np.full((14, 16, 3), i, np.uint8) for i in range(4)]
    final = dict(lost=None, fading=gone, still_dim=dim, manual_ready=board, drawer=drawer)[case]
    frames = iter([dim, dim, final])
    monkeypatch.setattr(eb, "_manual_chain_ready", lambda *_: True)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames, final))
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda f, s: f is drawer)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, s: None if f is gone else (8, 7))
    monkeypatch.setattr(eb, "_inactive_full_bar", lambda f, s: f is dim)
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", actions.append)
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: actions.append("gear"))
    assert eb._submit_battle_turn(1, same_turn_streak=2, preserve_manual_chain=True) is (case == "fading")
    assert actions == ["return"]


def test_critical_group_care_excludes_staggered_casters_without_forgetting_patient():
    assert receipts.rescue_threshold(12, 55, [300, 67, 21], 1) == 100
    assert receipts.rescue_threshold(12, 55, [300, 98, None], 0) == 55
    assert receipts.rescue_threshold(12, 55, [300, 98, None], 2) == 100
    assert receipts.rescue_threshold(5, 55, [300, 67, 21], 2) == 55
    assert receipts.rescue_threshold(12, 55, [0, None, 111], 2) == 55


def test_retry_reserves_only_same_owner_and_turn_without_inventing_a_wave():
    prior = dict(turn=5, game_turn="11", wave="1/1", defense_fallbacks=[720, 882], reserved_portraits=[1044])
    moved = {720: 720, 882: 882, 1044: 1044}
    assert receipts.repeated_edits(prior, 6, "", "11", moved, rejected=True) == set(moved)
    for wave, number, moves, rejected in [
        ("1/2", "11", moved, True), ("", "12", moved, True), ("", "", moved, True),
        ("", "11", {720: 720, 882: 1044}, True), ("", "11", moved, False),
    ]:
        assert not receipts.repeated_edits(prior, 6, wave, number, moves, rejected=rejected)


def test_gold_portrait_alone_never_proves_stagger():
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[1270:1340, 655:785] = (10, 175, 220)
    assert receipts.staggered(frame, 720, 1, lambda _: "陷入混乱")
    assert not receipts.staggered(frame, 720, 1, lambda _: "45")
    assert not receipts.staggered(frame, 882, 1, lambda _: "陷入混乱")
