from types import SimpleNamespace

import numpy as np
import pytest

from module.expert import battle_receipts as receipts
from module.expert import extreme_battle as eb
from module.expert.battle_telemetry import summarize_clashes


def _board():
    frame = np.zeros((1440, 2560, 3), np.uint8)
    # F12 turn 12 and F15 turn 23. Four light characters over a dark red burst.
    frame[1270:1340, 1628:1758] = (40, 35, 160)
    for i in range(4):
        left = 1643 + 25*i
        frame[1305:1325, left:left+8] = (170, 165, 240)
    for x in (1648, 1663):
        frame[1371:1397, x:x+11] = (10, 102, 218)
    frame[1361:1408, 1713:1758] = (85, 100, 110)
    frame[1375:1390, 1723:1748] = (240, 245, 250)
    return frame


@pytest.mark.parametrize("text,valid", [
    ("陷入混乱", True), ("陷 入 混 乱 +", True), ("陷入混乱＋", True),
    ("混乱", False), ("陷入", False), ("45", False), ("", False),
])
def test_red_overlay_still_requires_the_caption(text, valid):
    frame = _board()
    assert receipts.staggered(frame, 1692.9, 1., lambda _: text) is valid


@pytest.mark.parametrize("fault", ["face", "top", "no_red", "crop", "adjacent", "blank"])
def test_red_portrait_does_not_trigger_a_read_without_all_four_characters(fault):
    frame = _board()
    if fault == "face":
        frame[1302:1330, 1643:1668] = 0
    if fault == "top":
        frame[1270:1295, 1643:1733] = 240
    if fault == "no_red":
        frame[frame[:, :, 2] == 160] = 0
    if fault == "crop":
        frame = frame[:-50]
    if fault == "blank":
        frame[:] = 0
    x = 1530.8 if fault == "adjacent" else 1692.9
    assert not receipts.staggered(frame, x, 1., lambda _: pytest.fail("unexpected read"))


def _reader(monkeypatch, raw="34", mask="34", confidence=.998):
    def read(img, *, use_det, use_cls):
        assert not use_det and not use_cls
        value = raw if img.ndim == 3 else mask
        return SimpleNamespace(txts=(value,), scores=(confidence,))
    monkeypatch.setattr(eb, "ocr", SimpleNamespace(engine=read))


@pytest.mark.parametrize("fault", ["ok", "mismatch", "low", "nonfinite", "third", "badge", "overlay_only",
                                   "adjusted", "single", "suspicious", "other", "joined", "suffix", "shift"])
def test_stagger_health_needs_two_independent_digit_reads(monkeypatch, fault):
    frame = _board()
    if fault == "third":
        frame[1371:1397, 1632:1643] = (10, 102, 218)
    if fault == "badge":
        frame[1361:1408, 1713:1758] = 0
    if fault == "overlay_only":
        frame[1358:1410] = 0
    value = {"single": "4", "suspicious": "24", "other": "81", "joined": "334", "suffix": "34+"}.get(fault, "34")
    _reader(monkeypatch, value, "39" if fault == "mismatch" else value,
            {"nonfinite": float("nan"), "low": .98}.get(fault, .999))
    col = dict(cx=1695.9 if fault == "shift" else 1692.9, col_idx=6, owner_portrait_cx=1692.9,
               bar_adjusted=fault == "adjusted", is_portrait=True)
    assert eb._stagger_health(frame, col) == (34 if fault == "ok" else None)


@pytest.mark.parametrize("planner", ["fallback", "stale_nomination"])
def test_group_care_uses_recovered_hp_but_never_operates_the_staggered_slot(monkeypatch, planner):
    frame = _board()
    cols = [dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x+42,
                 hp_cx=x-40, sp_cx=x+40)
            for i in range(7) for x in [round(1206.5 + (i-3)*162.125, 1)]]
    rows, probes, clicks = [], [], []
    phases = iter(["select", "victory"])
    _reader(monkeypatch)

    original = eb.plan_post_p_board

    def plan(states, **kw):
        rows.append([s.copy() for s in states])
        if planner == "fallback":
            return original(states, **dict(kw, engine=None))
        return dict(actions=[dict(slot_idx=6, action="use_heal_ego")])

    monkeypatch.setattr(eb.cfg, "set_win_size", 1440)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/1", "12"))
    monkeypatch.setattr(eb, "_fielded_bar", lambda f: (7, 7))
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *a, **kw: "陷入混乱")
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *a: cols)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "优势")
    monkeypatch.setattr(eb, "read_column_vitals_bgr",
                        lambda f, c, sc: (None if c["col_idx"] == 6 else 209, 45))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *a, **kw: ("lust", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *a: False)
    monkeypatch.setattr(eb, "plan_post_p_board", plan)
    monkeypatch.setattr(eb, "_equip_ego_on_slot", lambda x, *a, **kw: probes.append(x) or True)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: None)
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda *a, **kw: True)
    monkeypatch.setattr(eb.time, "sleep", lambda s: None)
    monkeypatch.setattr(eb, "auto", SimpleNamespace(
        input_handler=SimpleNamespace(key_press=lambda *a, **kw: None),
        find_element=lambda *a, **kw: False, mouse_click=lambda *a: clicks.append(a)))
    result = eb.run_extreme_battle(floor=12, config=eb.ExtremeBattleConfig(max_turns=1, combat_tier="extreme"))
    assert rows[0][-1]["hp"] == result.min_hp_seen == 34
    assert not any(rows[0][-1][key] for key in ("can_defense", "has_heal_ego", "has_sp_ego"))
    assert probes and 1692.9 not in probes and not clicks
    assert result.turn_logs[-1]["defense_fallbacks"] == []


def test_report_preserves_unreadable_hp_and_deduplicates_rebuilt_turns():
    row = dict(marker=[3, 3, 23], attempt=0, staggered_hp=[None, 46], staggered_recovered=0)
    prior = dict(marker=[1, 1, 12], attempt=0, staggered_hp=[34], staggered_recovered=1)
    summary = summarize_clashes([dict(floor=15, clash_observations=[row, row]),
                                 dict(floor=12, clash_observations=[prior])])
    assert summary["staggered"] == 3 and summary["staggered_critical"] == 2
    assert summary["staggered_recovered"] == 1
    assert "staggered" not in summarize_clashes([dict(floor=12, clash_observations=[dict(marker=[1, 1, 2], attempt=0)])])
