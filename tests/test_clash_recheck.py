"""Action verification after the first clash forecast."""
from types import SimpleNamespace

import numpy as np
import pytest

from module.expert import extreme_battle as eb

COL = dict(cx=720.0, ribbon_x=772.0, owner_portrait_cx=720.0, is_portrait=True, col_idx=0)


@pytest.mark.parametrize("observed,ok", [
    ([(True, "favorable"), (True, "favorable")], True),
    ([(True, "favorable"), (True, "绝对劣势")], False),
    ([(False, "favorable")], False), ([(True, "unknown")], False),
    ([(True, "favorable"), None], False), ([None], False),
])
def test_switch_requires_two_safe_reads_and_correct_row(monkeypatch, observed, ok):
    captures = iter(observed)
    clicks = []
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "auto", SimpleNamespace(mouse_click=lambda x, y: clicks.append((x, y))))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(captures))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda img, *a: ("lust", "pride", img[0]))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda img, **kw: img[1] if kw["strict"] else "favorable")
    assert eb._try_verified_toggle(COL, 1, 1.0) is ok
    assert clicks[0] == (720, 1025)
    assert len(clicks) == 1 + (not ok and observed[-1] is not None and observed[-1][0])


def test_blank_or_conflicting_banner_cannot_confirm_a_switch():
    blank = np.zeros((1440, 2560, 3), dtype=np.uint8)
    for text in ("", "看不清", "攻击", "优势 绝对劣势"):
        assert eb._classify_ribbon_at_cx_bgr(
            blank, 772, 720, ocr_fn=lambda _: text, strict=True) != "favorable"


@pytest.mark.parametrize("floor,bad,hp,sp,expected", [
    (11, 1, 120, 45, False), (12, 1, 240, 45, False), (12, 3, 240, 45, True),
    (12, 1, 98, 45, True), (12, 1, None, None, False), (13, 1, None, 45, True),
])
def test_ordinary_disadvantage_escalates_only_with_risk(floor, bad, hp, sp, expected):
    assert eb._needs_clash_ego(floor, "劣势", bad, hp, sp) is expected
    assert eb._needs_clash_ego(floor, "绝对劣势", bad, hp, sp)


@pytest.mark.parametrize("scale", [1., .75, .5])
@pytest.mark.parametrize("case", ["raised", "lower", "both", "dim", "flat", "ambiguous", "shifted", "extra_slot"])
def test_bright_upper_skill_needs_color_and_edge_contrast_on_standard_bar(monkeypatch, scale, case):
    import cv2

    f = np.full((1440, 2560, 3), 85, np.uint8)
    # An opaque upper icon over a bright stage. The empty lower row
    # remains too bright to satisfy the old darkness heuristic.
    stripe = np.full((81, 90, 3), (187, 40, 13), np.uint8)
    stripe[:, ::5] = 230  # Preserve visible edges after 2:1 area downsampling.
    if case == "flat":
        stripe[:] = (187, 40, 13)
    elif case == "dim":
        stripe //= 2
    if case != "lower":
        f[1030:1111, 1173:1263] = stripe
    if case in ("both", "lower"):
        f[1154:1210, 1173:1263] = stripe[:56]
    bar = {"ambiguous": None, "extra_slot": (7, 8)}.get(case, (7, 7))
    monkeypatch.setattr(eb, "_fielded_bar", lambda _: bar)
    frame = cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    x = 1218.5 if case == "shifted" else 1206.5
    assert bool(eb.classify_column_sins_bgr(frame, x, scale)[2]) is (case == "raised")


@pytest.mark.parametrize("case", [
    "no_target", "no_target_only", "after_guard", "guard_unreadable", "guard_no_frame", "verified_switch", "late_reversal",
    "unknown", "unconfirmed", "two_unmitigated", "floor_15",
])
def test_all_bad_opening_requires_failed_clashes_after_the_last_action(monkeypatch, tmp_path, case):
    """Replay the seven-column retry without allowing game input."""
    frame = np.full((1440, 2560, 3), 40, np.uint8)
    xs = [720.1, 882.2, 1044.4, 1206.5, 1368.6, 1530.8, 1692.9]
    attempts, defense, stops, submitted = [], [], [], []
    phases = iter(["select", "victory"])
    monkeypatch.setattr(eb, "_scale", lambda: 1.)
    monkeypatch.setattr(eb, "auto", SimpleNamespace(
        mouse_click=lambda x, y: defense.append(x), find_element=lambda *_a, **_kw: False,
        input_handler=SimpleNamespace(key_press=lambda *_a: None)))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *_a: ("1/1", "1"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_a, **_kw: [
        dict(COL, col_idx=i, cx=x, owner_portrait_cx=x, ribbon_x=x+40, hp_cx=x-40, sp_cx=x+40)
        for i, x in enumerate(xs)])
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *a, **kw: (300, 45))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *a, **kw: ("lust", "pride", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *a, **kw: False)
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda col, *_a: case == "verified_switch" and col["cx"] == xs[0])
    monkeypatch.setattr(eb, "_try_activate_morositas", lambda *_a: False)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: None if defense and case == "guard_no_frame" else frame)
    monkeypatch.setattr(eb, "_save_debug_jpeg", lambda *a: None)
    monkeypatch.setattr(eb, "_give_up_hopeless_battle", lambda _: stops.append(len(attempts)))
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda *_a, **kw: submitted.append(True) or True)
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.chdir(tmp_path)

    def try_ego(x, *a, diag_out, **kw):
        attempts.append(x)
        selected = x == xs[0] and case in {"no_target", "unconfirmed"}
        diag_out.update(wheel_open=True, wheel_txts=["液囊"] if not selected else ["第四根火柴之焰"],
                        target_x=1257 if selected else None, confirmed=False)
        return False

    def forecast(frame, *, col_x_1440, strict=False, **kw):
        if not attempts:
            return "绝对劣势"
        if case in ("no_target", "no_target_only"):
            return "favorable"
        if case == "late_reversal" and col_x_1440 == xs[1]:
            return "favorable"
        if round(col_x_1440) in defense:
            if case == "after_guard":
                return "favorable"
            if case == "guard_unreadable":
                return "unknown" if strict else "绝对劣势"
        return "unknown" if case == "unknown" else "绝对劣势"

    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", forecast)
    monkeypatch.setattr(eb, "_equip_ego_on_slot", try_ego)
    monkeypatch.setattr(eb, "_ORIG_EQUIP_EGO_ON_SLOT", try_ego)
    config = eb.ExtremeBattleConfig(max_turns=2, turn_poll_interval_sec=0., enable_post_p_tactics=False,
                                    enable_focused_redirect=False, morositas_min_floor=99)
    result = eb.run_extreme_battle(15 if case == "floor_15" else 12, advisor=None, config=config)
    if case == "two_unmitigated":
        assert stops == [2] and not submitted and result.outcome == "hopeless_abort"
    else:
        assert not stops and submitted == [True] and result.outcome == "victory"
    assert len(attempts) >= 2 and result.ego_overrides == 0
    if case in ("no_target", "no_target_only", "after_guard", "guard_unreadable", "guard_no_frame", "unknown"):
        assert not result.turn_logs[0]["unmitigated_bad_clashes"]


@pytest.mark.parametrize("index,button,banner,restore", [
    (0, 837, 846, 752), (1, 962, 982, 905), (2, 1087, 1118, 1058),
    (4, 1337, 1390, 1364), (5, 1462, 1527, 1517), (6, 1587, 1663, 1670),
])
def test_raised_skill_is_not_directly_above_its_portrait(index, button, banner, restore):
    x = round(1206.5 + (index - 3) * 162.125, 1)
    col = dict(COL, cx=x, col_idx=index, owner_portrait_cx=x, ribbon_x=round(eb._perspective_ribbon_x_1440(x), 1))
    assert eb._upper_lane(col) == (button, banner, restore)
    for key, value in [("is_portrait", False), ("owner_portrait_cx", x + 162), ("cx", x + 5),
                       ("col_idx", 3), ("bar_adjusted", True), ("solo_chain", True), ("ribbon_x", x)]:
        assert eb._upper_lane(dict(col, **{key: value})) is None


@pytest.mark.parametrize("case", [
    "safe", "stale", "denied", "wrong_face", "new_turn", "unlit", "badge", "not_raised", "same_row",
    "red", "blank", "reversed", "not_fresh", "missing", "no_upper", "before_badge", "dim",
    "misplaced", "another_row", "false_bar", "rejected_restore", "old_board", "different_skill", "expired",
])
def test_noir_raised_switch_requires_two_matching_forecasts(monkeypatch, case):
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[1011:1040, 819:856:2] = 47
    frame[1128:1170, 723:781:2] = 175
    if case == "no_upper":
        frame[1011:1040] = 0
    if case == "dim":
        frame[1128:1170] = 0
    current = frame if case == "old_board" else frame.copy()
    first, second = frame.copy(), frame.copy()
    frames = iter([current, None if case == "missing" else frame if case == "stale" else first,
                   first if case == "not_fresh" else second, frame.copy()])
    calls, reads = [], []
    col = dict(COL, cx=720.1, owner_portrait_cx=720.1, ribbon_x=776.2, verdict="绝对劣势")
    if case == "misplaced":
        col["ribbon_x"] = 872.
    review = dict(marker=(1, 3, 2))

    def click(x, y):
        calls.append((x, y))
        return case != "denied" and not (case == "rejected_restore" and len(calls) == 2)

    def verdict(board, *, col_x_1440, ribbon_cx_1440, scale, strict, expected_row):
        assert scale == 1. and strict and col_x_1440 == 720.1
        reads.append(ribbon_cx_1440)
        if board is current or case == "same_row":
            assert expected_row == 0 and ribbon_cx_1440 == 776.2
            return "unknown" if case == "another_row" else "绝对劣势"
        assert expected_row == 1 and ribbon_cx_1440 == 846
        if case == "red" or (case == "reversed" and board is second):
            return "绝对劣势"
        if case in ("blank", "rejected_restore"):
            return "unknown"
        return "favorable"

    def raised(board, *args):
        return board is not frame and board is not current and case != "same_row"

    monkeypatch.setattr(eb, "auto", SimpleNamespace(mouse_click=click, check_stop=lambda: None))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    if case == "expired":
        ticks = iter((0., 2.6))
        monkeypatch.setattr(eb, "time", SimpleNamespace(monotonic=lambda: next(ticks), sleep=lambda _: None))
    monkeypatch.setattr(eb.receipts, "same_skill_art", lambda *a: case != "different_skill")
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", verdict)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, *_: ("1/3", "3" if case == "new_turn" and f is second else "2"))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *a: (1850, 1130))
    monkeypatch.setattr(eb, "_loaded_chain_gear", lambda f:
                        None if case == "false_bar" or (case == "unlit" and f is first) else (1850, 1130))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda f, *_: ("lust", "pride", raised(f)))
    monkeypatch.setattr(eb, "_bright_upper_skill", lambda f, *_: raised(f) and case != "not_raised")
    monkeypatch.setattr(eb.receipts, "ego_badge", lambda f, *_:
                        (case == "badge" and f is second) or (case == "before_badge" and f is frame))
    monkeypatch.setattr(eb, "_portrait_samples", lambda f, *_: {720.1: f})
    monkeypatch.setattr(eb, "_portrait_moves", lambda a, b:
                        {} if case == "wrong_face" and b[720.1] is second else {720.1: 720.1})
    ok = eb._try_verified_toggle(col, 1, 1., (frame, review))
    assert ok is (case == "safe")
    if case in ("no_upper", "before_badge", "dim", "misplaced", "another_row", "false_bar", "old_board",
                "different_skill", "expired"):
        assert not calls
    elif case in ("blank", "red", "reversed", "rejected_restore"):
        assert calls == [(837, 1025), (752, 1189)]
        assert review["upper_switches"][0]["restore_sent"] is (case != "rejected_restore")
    else:
        assert calls == [(837, 1025)]
    if ok:
        assert reads == [776.2, 846, 846]
        assert review["upper_switches"] == [dict(slot=1, state="favorable")]
    if case == "denied":
        assert review["upper_switches"] == [dict(slot=1, state="rejected")]
