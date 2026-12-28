"""Regression evidence from the floor 12 repeated selection and stalled E.G.O wheel."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from module.expert import battle_receipts as receipts
from module.expert import extreme_battle as eb
from module.expert import screen_state as ss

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
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *xy: clicks.append(xy))
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", lambda *a, **kw: ((1200, 420), True, "", ["液囊"]))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (f == wheel, ""))
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda f, s: f == drawer)
    monkeypatch.setattr(receipts, "ego_badge", lambda f, x, s: f == equipped or (f == other and x != 720))
    diag = {"keep_clash_frames": True}
    ok = eb._equip_ego_on_slot(720, 1., eb.ExtremeBattleConfig(), diag_out=diag)
    assert diag.get("clash_frames") == ((equipped, equipped) if ok else None)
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


@pytest.mark.parametrize("scale", [1., .75, .5])
@pytest.mark.parametrize("purpose, titles, pick", [
    ("team", ["低泣", "迫近之日", "提灯"], 2),
    ("team", ["知识树之枝", "提灯"], 1),
    ("team", ["障眼把戏", "提灯"], None),
    ("team", ["提灯"], None),
    ("team", ["迫近之日", "障眼把戏", "提灯"], None),
    ("team", ["荆棘花园", "提灯"], 0),
    ("team", ["表象放射器", "液囊"], 1),
    ("team", ["桑丘之血", "液囊"], None),
    ("team", ["表象放射器", "桑丘之血", "液囊"], None),
    ("team", ["液囊"], None),
    ("self", ["障眼把戏", "提灯"], 1),
    ("sp", ["桑丘之血", "液囊"], None),
    ("sp", ["森罗炎象", "盲目"], None),
    ("sp", ["捕鲸叉", "盲目"], 1),
    ("sp", ["表象放射器", "空洞"], 0),
    ("sp", ["表象放射器", "液囊", "空洞"], 1),
    ("clash", ["表象放射器", "液囊", "空洞"], None),
    ("clash", ["表象放射器"], None),
    ("clash", ["表象放射器", "拘束"], 1),
    ("clash", ["森罗炎象", "第四根火柴之焰", "轻蔑，敬畏"], 2),
    ("clash", ["森罗炎象", "轻蔑,敬畏"], 1),
    ("team", ["触发后执行攻击"], None),
])
def test_wheel_uses_owners_and_titles_not_skill_descriptions(monkeypatch, scale, purpose, titles, pick):
    from types import SimpleNamespace

    keys = dict(team=eb._TEAM_HEAL_EGO_KEYWORDS, self=eb._SELF_HEAL_EGO_KEYWORDS,
                clash=eb._CLASH_BREAK_EGO_KEYWORDS, sp=eb._SP_EGO_KEYWORDS)[purpose]
    frame = np.zeros((round(1440*scale), round(2560*scale), 3), np.uint8)
    boxes = []
    for i in range(len(titles)):
        x = 704 + i*552
        frame[round(688*scale):round(701*scale), round((x-20)*scale):round((x+20)*scale)] = (95, 213, 255)
        left, top = x-240, 695-550
        boxes.append([[left-12, top-6], [left+12, top-6], [left+12, top+6], [left-12, top+6]])
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *a, **kw: "更多信息 侵蚀概率 0%")
    monkeypatch.setattr(eb, "ocr", SimpleNamespace(run=lambda c: SimpleNamespace(txts=titles, boxes=boxes)))
    target = eb.detect_ego_wheel_card_target(frame, preferred_keywords=keys, require_preferred_match=True)
    assert target == (None if pick is None else (round((704+pick*552)*scale), round(frame.shape[0]*.292)))


@pytest.mark.parametrize("case", ["lit", "dim", "effect", "weak", "excluded", "unsafe", "no_percent", "wrong_row",
                                 "split", "mixed"])
def test_emergency_heal_needs_visible_available_card_and_safe_banner(monkeypatch, case):
    from types import SimpleNamespace

    frame = np.zeros((1440, 2560, 3), np.uint8)
    y = 906 if case == "effect" else 695
    frame[y-9:y+9, 1520:1630] = 93 if case == "dim" else 208

    def box(x, row):
        cx, cy = x-240, row-550
        return [[cx-30, cy-12], [cx+30, cy-12], [cx+30, cy+12], [cx-30, cy+12]]

    raw = SimpleNamespace(txts=["迫近之日", "提灯"], scores=[.99, .4 if case == "weak" else .96],
                          boxes=[box(940, 905 if case == "wrong_row" else 695), box(1574, y)])
    monkeypatch.setattr(eb, "ocr", SimpleNamespace(run=lambda c: raw))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *a, **kw: (True, "更多信息"))
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *a, **kw: {
        "unsafe": "侵蚀概率 40%", "no_percent": "更多信息", "split": "4 0%", "mixed": "0% D%",
    }.get(case, "侵蚀概率 0%"))
    keys = eb._TEAM_HEAL_EGO_KEYWORDS
    target = eb.detect_ego_wheel_card_target(frame, preferred_keywords=keys, require_preferred_match=True,
                                             exclude_x_centers=(1574,) if case == "excluded" else ())
    assert target == ((1574, 420) if case == "lit" else None)


@pytest.mark.parametrize("case", ["same", "next", "wave", "masked", "missing", "obscured", "stale", "no_source"])
def test_only_verified_same_board_allows_one_rescue_gear_fallback(monkeypatch, case):
    frame = np.zeros((1440, 2560, 3), np.uint8)
    clicks, keys = [], []
    source = ("1/2", "5") if case != "no_source" else ("", "5")
    marker = {"wave": ("2/2", "5"), "next": ("1/2", "6"), "masked": ("", "5")}.get(case, source)
    probe = None if case == "missing" else frame.copy()
    shots = iter([frame, probe, None, None])
    monkeypatch.setattr(eb, "_manual_chain_ready", lambda s: True)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(shots, None))
    monkeypatch.setattr(eb, "_submission_state", lambda f, s, **kw:
                        "unverified" if f is None or (case == "obscured" and f is probe) else "select")
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, s:
                        ("1/2", "6") if case == "stale" and f is frame else marker)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, s: (1850, 1110) if f is not None else None)
    monkeypatch.setattr(eb.time, "sleep", lambda s: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", keys.append)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *xy: clicks.append(xy))
    assert not eb._submit_battle_turn(1, same_turn_streak=3, preserve_manual_chain=True, rescue_turn=source)
    assert keys == ["return"]
    assert clicks == ([(1850, 1110)] if case == "same" else [])


def _wheel_image():
    rng = np.random.default_rng(17)
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[1096:1230, 415:524] = rng.integers(35, 240, (134, 109, 3), dtype=np.uint8)
    frame[375:611, 1440:1680] = rng.integers(25, 230, (236, 240, 3), dtype=np.uint8)
    for x in (1375, 1814):
        frame[340:840, x-3:x+4] = (0, 172, 254)
    return frame


@pytest.mark.parametrize("case", [
    "ok", "leading", "gap", "dim", "no_digit", "weak", "disagree", "no_engine", "excluded",
    "other_slot", "overclock", "mixed", "wrong_title", "split", "high", "changed", "stale", "turn",
])
def test_selected_zero_corrosion_requires_both_digit_reads_and_an_unchanged_preview(monkeypatch, case):
    from types import SimpleNamespace

    x, y = 1572, 697
    target = (x, 420)
    wheel = _wheel_image()
    wheel[y-8:y+8, x-20:x+20] = 220
    field = wheel[320:365, x-27:x+43]
    field[13:33, 34:43, 1] = 195
    field[17:29, 38, 1] = 0
    field[13:33, 45:64, 1] = 195
    field[14:21, 46:57, 1] = 0
    field[25:32, 51:62, 1] = 0
    if case == "leading":
        field[13:33, 21:30, 1] = 195
    if case == "gap":
        field[13:33, 21:30, 2] = 195
    if case == "no_digit":
        field[13:33, 34:43] = 0
    if case == "dim":
        field //= 3
    a, b, fresh = [wheel.copy() for _ in range(3)]
    if case == "changed":
        fresh[335:350, x-3:x+1, 1] = 190
    if case == "stale":
        fresh = b
    clicks, reads = [], []

    def digits(im, **kw):
        assert not kw["use_det"] and not kw["use_cls"]
        reads.append(im)
        value = "40%" if case == "disagree" and len(reads) == 2 else "0%"
        return SimpleNamespace(txts=[value], scores=[.82 if case == "weak" else .98])

    offset = 45 if case == "other_slot" else 0
    title = "别的卡" if case == "wrong_title" else "空即是色"
    result = SimpleNamespace(txts=[title], scores=[.99], boxes=[[(x-240+offset, y-550)]*4])
    monkeypatch.setattr(eb, "ocr", SimpleNamespace(run=lambda _: result, engine=None if case == "no_engine" else digits))
    text = {"mixed": "0% 侵蚀概率 D%", "split": "侵蚀概率 4 D%", "high": "侵蚀概率 40%"}.get(case, "侵蚀概率 D%")
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *a, **kw: text)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, _: ("1/2", "2" if case == "turn" and f is fresh else "1"))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda _, **kw: (True, "超频 侵蚀" if case == "overclock" else "侵蚀概率 D%"))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: fresh)
    monkeypatch.setattr(eb.auto, "check_stop", lambda: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *xy: clicks.append(xy) or True)
    keys = eb._CLASH_BREAK_EGO_KEYWORDS
    assert eb.detect_ego_wheel_card_target(wheel, preferred_keywords=keys, require_preferred_match=True) is None
    assert not reads
    assert eb._confirm_card_preview(wheel, a, b, target, 1., keys, (x,) if case == "excluded" else ()) is (case == "ok")
    assert clicks == ([target] if case == "ok" else [])
    if case == "ok":
        assert len(reads) == 2 and not np.array_equal(*reads)


@pytest.mark.parametrize("case", [
    "same", "owner", "other", "unlit", "partial", "duplicate", "wrong_slot", "moving", "no_card", "blur",
])
def test_selected_card_requires_both_edges_the_same_owner_and_art(case):
    wheel = _wheel_image()
    a, b = wheel.copy(), wheel.copy()
    x = 1572
    if case == "owner":
        b[1100:1220, 423:510] = 120
    if case == "other":
        b[380:610, 1450:1670] = 150
    if case == "unlit":
        a[:, 1365:1386] = 0
    if case == "partial":
        b[430:840, 1800:1826] = 0
    if case == "duplicate":
        b = a.view()
    if case == "wrong_slot":
        x = 942
    if case == "moving":
        b = np.roll(b, 14, axis=1)
    if case == "no_card":
        b = None
    if case == "blur":
        for f in (wheel, a, b):
            f[380:610, 1450:1670] = 128
    assert bool(receipts.same_card_preview(wheel, a, b, (x, 420))) == (case == "same")


@pytest.mark.parametrize("case", [
    "ok", "blocked", "changed", "masked", "faded", "released", "unsafe", "stale", "still_open", "transient", "swapped", "moved", "drawer", "original",
])
def test_only_an_explicit_stable_preview_can_be_confirmed_once(monkeypatch, case):
    wheel = _wheel_image()
    board = np.zeros_like(wheel)
    first, second, fresh, good = [wheel.copy() for _ in range(4)]
    final = [good, good, board]
    if case == "still_open":
        final = [wheel.copy() for _ in range(3)]
    if case == "transient":
        final = [good, board, board]
    if case == "stale":
        fresh = second
    if case == "original":
        fresh = first
    if case == "swapped":
        fresh[275:360, 1420:1720] = 175
    if case == "faded":
        fresh[340:840, 1360:1385] = 0
    shots = iter([board, wheel, first, second, fresh, *final])
    clicks = []
    target = (1572, 420)

    def read(f, **kw):
        assert kw["require_preferred_match"] and kw["preferred_keywords"] == eb._CLASH_BREAK_EGO_KEYWORDS
        if f is not wheel and case == "blocked":
            return target, True, "确认", []
        if f is not wheel and case == "moved":
            return (1260, 420), True, "侵蚀概率 0%", ["空即是色"]
        if f is not wheel and case == "unsafe":
            return None, True, "侵蚀概率 50%", []
        return target, True, "侵蚀概率 0%", ["空即是色"]

    def marker(f, s):
        if case == "masked":
            return ("", "2")
        return ("1/1", "3" if f is not wheel and case == "changed" else "2")

    monkeypatch.setattr(eb, "_read_wave_turn", marker)
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(shots, board))
    monkeypatch.setattr(eb, "_long_press_portrait", lambda *a: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *xy: clicks.append(xy) or True)
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", read)
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (f is not board and f is not good
                        and not (case == "released" and f is first), ""))
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *a: False)
    monkeypatch.setattr(receipts, "ego_badge", lambda f, x, s: f is good)
    diag = {}
    if case == "drawer":
        monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (f is not fresh, ""))
    ok = eb._equip_ego_on_slot(1044.4, 1., eb.ExtremeBattleConfig(), eb._CLASH_BREAK_EGO_KEYWORDS, True, diag)
    assert clicks == [target] * (2 if case in ("ok", "still_open", "transient") else 1)
    assert ok == diag["confirmed"] == (case == "ok")


@pytest.mark.parametrize("scale", [1., .75, .5])
@pytest.mark.parametrize("case", ["animation", "board", "dim", "missing", "one_bar", "moved", "drawer", "trial"])
def test_pause_badge_disambiguates_orange_attack_effects_after_enter(monkeypatch, scale, case):

    asset = ss._get_template("assets/images/default/share/battle/pause_assets.png")
    frame = np.zeros((1440, 2560, 3), np.uint8)
    x = 2300 if case == "moved" else 2322
    frame[42:121, x:x+76] = asset[42:121, 2322:2398]
    if case == "one_bar":
        frame[55:112, 2360:2385] = 0
    if case == "dim":
        frame //= 2
    if case == "missing":
        monkeypatch.setattr(ss, "_get_template", lambda _: None)
    frame[1315:1360, 1787:1837] = (12, 131, 239)
    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    inputs = []
    monkeypatch.setattr(eb, "_fielded_bar", lambda _: (7, 9) if case == "board" else None)
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *_: case == "drawer")
    monkeypatch.setattr(ss, "trial_status_layout", lambda _: case == "trial")
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_default_ocr_text", lambda _: "")
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", inputs.append)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *xy: inputs.append(xy), raising=False)
    assert eb._detect_orange_gear_center(frame, scale) is not None
    assert eb._submit_battle_turn(scale, rescue_turn=("", "3")) is (case == "animation")
    assert inputs == ["return"]
    assert (eb._submission_state(frame, scale, verify_only=True) == "departed") is (case == "animation")


@pytest.mark.parametrize("case", ["animation", "late_animation", "unconfirmed", "sent"])
def test_manual_chain_records_only_an_actual_submit_key(monkeypatch, case):
    keys, log = [], {}
    first, last = np.zeros((16, 16, 3), np.uint8), np.ones((16, 16, 3), np.uint8)
    shots = iter([first, last, last])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(shots, None))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", keys.append)
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *_: False)
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda *_: (False, []))
    monkeypatch.setattr(eb, "_dim_five_controls", lambda *_: False)
    monkeypatch.setattr(eb, "_unlit_retry_board", lambda *_: False)
    monkeypatch.setattr(eb, "_inactive_full_bar", lambda *_: False)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, s:
                        None if f is first and case == "late_animation" else (1800, 1320))
    monkeypatch.setattr(eb, "_playback_without_bar", lambda f, s:
                        case == "animation" or (case == "late_animation" and f is last))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: "select")
    monkeypatch.setattr(eb, "_submission_state", lambda *_: "unverified" if case == "unconfirmed" else "departed")
    assert eb._submit_battle_turn(1., preserve_manual_chain=True, turn_log=log) is (case == "sent")
    assert log["submit_key_attempted"] is (case in ("sent", "unconfirmed"))
    assert keys == (["return"] if log["submit_key_attempted"] else [])


@pytest.mark.parametrize("case", [
    "ok", "clash", "wrong_resource", "partial", "unchanged", "weak", "wrong_card", "wrong_turn", "owner",
    "no_gear", "drawer", "wheel", "wrong_bar", "lower", "extra", "missing", "stale", "same",
    "lost_after", "not_equipped", "only_one", "already", "staggered", "late", "badge_before", "overlay", "reused",
])
def test_only_a_verified_covered_skill_can_get_one_lower_row_selection(monkeypatch, case):
    cx = 1206.5
    before = np.zeros((1440, 2560, 3), np.uint8)
    wheel = before.copy()
    a = before.copy()
    for row in ((0, 1) if case == "clash" else (1, 4, 6)):
        y = round(305 + 65.5*row)
        a[y-9:y+9, 2483:2498] = 200
    if case == "wrong_resource":
        a[300:312, 2483:2498] = 200
    if case == "partial":
        a[685:737, 2475:2516] = 0
    if case == "unchanged":
        a[:] = 0
    b, fresh = a.copy(), a.copy()
    if case == "late":
        fresh[555:578, 2475:2516] = 0
    if case == "same":
        b = a
    one, two = a.copy(), a.copy()
    live = fresh if case == "reused" else fresh.copy()
    if case == "overlay":
        live[445:820, 890:1610] = 196
    seq = iter([b if case == "stale" else None if case == "missing" else fresh, live, one,
                None if case == "lost_after" else two])
    clicks = []
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(seq))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb.auto, "check_stop", lambda: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *p: clicks.append(p) or True)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, _: ("1/3", "6" if case == "wrong_turn" and f is fresh else "5"))
    monkeypatch.setattr(eb, "_fielded_bar", lambda f: (6, 7) if case == "wrong_bar" and f is b else (7, 7))
    monkeypatch.setattr(eb, "_selection_buttons", lambda f, s: not (case == "no_gear" and f is fresh))
    monkeypatch.setattr(eb, "_detect_focused_enemy_slots_bgr", lambda *_: [(1600, 580)])
    monkeypatch.setattr(eb, "_bright_upper_skill", lambda f, x, s: not (
        (case == "lower" and f is fresh) or f is one or f is two))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (case == "wheel" and f is fresh, ""))
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (case == "drawer" and f is fresh, []))
    monkeypatch.setattr(eb, "_portrait_samples", lambda f, _: f)
    monkeypatch.setattr(eb, "_portrait_moves", lambda f, g: {cx: 882.2 if case == "owner" and g is fresh else cx})
    monkeypatch.setattr(receipts, "possible_stagger", lambda f, x, s: case == "staggered")
    monkeypatch.setattr(receipts, "ego_badge", lambda f, x, s: (
        (case == "badge_before" and f is before) or (case == "already" and f is a)
        or (f is one and case != "not_equipped") or (f is two and case not in ("not_equipped", "only_one"))))
    name = "迫近之日" if case == "clash" else "其他卡片" if case == "wrong_card" else "液囊"
    result = type("Result", (), dict(txts=(name,), scores=(.91 if case == "weak" else .99,)))()
    monkeypatch.setattr(eb.ocr, "run", lambda *_: result)
    target = (1807, 420) if case == "extra" else (1258, 420)
    assert eb._reveal_covered_ego(before, wheel, a, b, cx, target) is (case in ("ok", "clash"))
    assert clicks == ([(1206, 1145)] if case in ("ok", "clash", "only_one", "lost_after", "not_equipped") else [])


@pytest.mark.parametrize("case", ["covered", "miss", "badge_once", "never_confirmed", "wheel_returned", "replace"])
def test_hidden_row_inspection_only_follows_verified_preview_and_three_misses(monkeypatch, case):
    frames = [np.full((16, 16, 3), i, np.uint8) for i in range(7)]
    before, wheel, _, preview, _, previous, last = frames
    samples = iter(frames)
    calls, cards = [], []
    target = (1256, 420)

    def inspect_row(start, card, a, b, slot, pick):
        assert start is before and card is preview and a is previous and b is last
        assert slot == 1206.5 and pick == target
        calls.append(True)
        return case == "covered"

    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(samples))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "_long_press_portrait", lambda *a: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *xy: cards.append(xy) or True)
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", lambda *a, **kw: (target, True, "侵蚀概率 0%", ["迫近之日"]))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (int(f[0, 0, 0]) <= 3
                        or (case == "wheel_returned" and f is last), ""))
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *a: False)
    monkeypatch.setattr(eb, "_confirm_card_preview", lambda *a: case != "never_confirmed")
    monkeypatch.setattr(receipts, "ego_badge", lambda f, *a: (case == "replace" and f is before)
                        or (case == "badge_once" and f is previous))
    monkeypatch.setattr(eb, "_reveal_covered_ego", inspect_row)
    diag = {}
    ok = eb._equip_ego_on_slot(1206.5, 1., eb.ExtremeBattleConfig(), eb._CLASH_BREAK_EGO_KEYWORDS,
                               True, diag, (941,) if case == "replace" else ())
    assert ok == diag["confirmed"] == (case == "covered")
    assert calls == ([True] if case in ("covered", "miss") else [])
    assert cards == [target]


@pytest.mark.parametrize("case", ["another", "only", "dim", "unsafe", "overlap", "personal", "emitter"])
def test_clash_alternative_requires_a_distinct_eligible_card_in_first_scan(monkeypatch, case):
    from types import SimpleNamespace

    wheel = np.zeros((1440, 2560, 3), np.uint8)
    x = 1325 if case == "overlap" else 1807

    def box(cx):
        a = cx - 240
        return [(a-42, 130), (a+42, 130), (a+42, 160), (a-42, 160)]

    raw = SimpleNamespace(txts=["永劫", "液囊" if case == "personal" else "迫近之日"],
                          scores=[.99, .99], boxes=[box(1257), box(x)])
    if case == "emitter":
        raw.txts[1] = "表象放射器"
    if case == "only":
        raw.txts.pop()
    monkeypatch.setattr(eb, "ocr", SimpleNamespace(run=lambda c: raw))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *a, **kw: (True, "更多信息"))
    monkeypatch.setattr(receipts, "lit_title", lambda f, cx, cy: case != "dim" or cx == 1257)
    banners = iter(["侵蚀概率 0%", "侵蚀概率 40%" if case == "unsafe" else "侵蚀概率 20%"])
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *a, **kw: next(banners))
    diag = {}
    target = eb._inspect_ego_wheel_once(wheel, preferred_keywords=eb._CLASH_BREAK_EGO_KEYWORDS,
                                        require_preferred_match=True, diag_out=diag)[0]
    assert target == (1257, 420)
    assert diag["clash_alternative"] is (case == "another")
    assert diag["selected_title"] == "永劫"


@pytest.mark.parametrize("case", ["same", "unsafe", "stale", "turn", "absent", "gone", "replaced", "uncertain", "improved"])
def test_avoid_cancelling_loaded_ego_on_transient_disadvantage(monkeypatch, case):
    initial = np.zeros((720, 1280, 3), np.uint8)
    after = initial if case == "stale" else None if case == "absent" else initial.copy()
    monkeypatch.setattr(receipts, "different_skill", lambda a, b: case == "replaced")
    monkeypatch.setattr(eb.time, "sleep", lambda *_: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: after)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, s: ("1/1", "2" if case == "turn" and f is after else "1"))
    monkeypatch.setattr(eb, "_selection_buttons", lambda f, s: case != "unsafe")
    monkeypatch.setattr(receipts, "ego_badge", lambda f, x, s: case != "gone" or f is initial)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw:
                        {"improved": "favorable", "uncertain": "unknown"}.get(case, "劣势"))
    result = eb._loaded_clash_recheck(initial, .5, ("1/1", "1"), 1044.4, 1070.)
    assert result == {"same": "劣势", "improved": "favorable"}.get(case)


def test_deep_rescue_moves_before_mass_stagger():
    assert receipts.rescue_threshold(13, 70, [314, 190, 222, 320], 2, noir=True) == 190
    assert receipts.rescue_threshold(13, 70, [314, None, 222, 320], 2, noir=True) == 70
    assert receipts.rescue_threshold(13, 70, [314, 190, 222, 320], 1, noir=True) == 70
    assert receipts.rescue_threshold(13, 70, [314, 190, 222, 320], 1, noir=True, staggered=2) == 190
    assert receipts.rescue_threshold(9, 70, [314, 190, 222, 320], 2, noir=True) == 70
    assert not receipts.support_card("我出剪刀，你呢？", {"我出剪刀，你呢？"})
    assert not receipts.support_card("我出剪刀，你呢？", {"致奥德修斯", "我出剪刀，你呢？"})
    assert receipts.support_card("我出剪刀，你呢？", {"桑丘之血", "我出剪刀，你呢？"})


@pytest.mark.parametrize("case", ["lost", "late", "unknown", "changed", "ready"])
def test_support_requires_badge_before_single_submit(monkeypatch, case):
    log = {"support_x": 1044.4}
    inputs = []
    frames = iter([1, 2])
    def ready(scale, result):
        result.append(next(frames))
        return True
    monkeypatch.setattr(eb, "_manual_chain_ready", ready)
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", inputs.append)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: 3)
    monkeypatch.setattr(eb, "_submission_state", lambda *a, **kw: "departed")
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, s:
                        ("", "") if case == "unknown" else ("1/1", "5" if case == "changed" and f == 2 else "4"))
    monkeypatch.setattr(receipts, "ego_badge", lambda f, x, s: case == "ready" or (f == 2 and case != "lost"))
    sent = eb._submit_battle_turn(1, preserve_manual_chain=True, rescue_turn=("1/1", "4"), turn_log=log)
    assert sent is (case in ("late", "ready"))
    assert inputs == (["return"] if sent else [])
    assert log["submit_key_attempted"] is sent
    assert log["support_badge"] is sent


@pytest.mark.parametrize("fault", [
    "safe", "stale", "wrong_size", "unknown", "bad", "moved", "unmarked", "shift", "face", "art", "missing",
    "drawer", "trial", "dark", "gear_move", "upper", "wheel", "not_seven", "no_labels", "dim", "same_memory",
])
def test_noir_clash_keeps_only_a_readable_active_assignment(monkeypatch, fault):
    first = np.zeros((1440, 2560, 3), dtype=np.uint8)
    last = first.copy()
    marker, x = ("2/3", "12"), 1044.4
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda f, s:
                        None if fault == "dark" and f is last else (1840 + int(fault == "gear_move" and f is last), 1096))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, s: ("2/3","13") if fault=="moved" and f is last else marker)
    monkeypatch.setattr(eb, "_fielded_bar", lambda f: (7,8) if fault=="not_seven" else (7,7))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (fault=="wheel" and f is last, ""))
    monkeypatch.setattr(eb, "_selection_buttons", lambda *a: fault!="no_labels")
    for name in ("_inactive_full_bar", "_unlit_retry_board", "_playback_without_bar",
                 "_dim_five_controls", "lowered_six_targets"):
        monkeypatch.setattr(eb, name, lambda *a: fault=="dim")
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: fault=="trial" and f is first)
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda f: (fault=="drawer", ""))
    monkeypatch.setattr(eb, "_portrait_samples", lambda f, cols: {x:first})
    monkeypatch.setattr(eb, "_portrait_moves", lambda *args: {} if fault=="face" else {x:x})
    monkeypatch.setattr(receipts, "ego_badge", lambda f, *a: not (fault=="missing" and f is last))
    icon = np.random.default_rng(9).integers(0,255,(25,30,3),dtype=np.uint8)
    monkeypatch.setattr(receipts, "skill_icon", lambda f,*a: 255-icon if fault=="art" and f is last else icon)
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda f,*a: ("", "", fault=="upper" and f is last))
    reads = []

    def forecast(f, *, ribbon_cx_1440, col_x_1440, scale, strict, expected_row):
        assert strict and scale==1 and expected_row==0 and col_x_1440==x and ribbon_cx_1440==1091.5
        reads.append(id(f))
        return {"bad":"绝对劣势", "unknown":"unknown"}.get(fault, "favorable") if f is last else "favorable"

    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", forecast)
    pair = (first, {"stale":first, "wrong_size":last[:720], "same_memory":first.view()}.get(fault,last))
    test_marker = ("","12") if fault=="unmarked" else marker
    assert eb._intact_clash_link(pair, test_marker, 1020. if fault=="shift" else x, 1091.5) is (fault=="safe")
    if fault=="safe":
        assert reads==[id(first),id(last)]


def test_noir_clash_never_preserves_real_unlinked_cards():
    board = cv2.imread(str(GOLDEN / "f11_focused_unlinked_ego_slots.jpg"))
    assert board.shape == (1440,2560,3)
    for x in (882.2,1206.5):
        assert receipts.ego_badge(board,x,1.)
        assert not eb._intact_clash_link((board,board.copy()), ("2/3","12"), x, eb._perspective_ribbon_x_1440(x))


@pytest.mark.parametrize("case", [
    "enemy", "clipped", "enemy_without_label", "mixed", "different_turn", "lost_wave",
    "before_missing", "before_changed", "before_alias", "first_changed", "different_card",
    "blocked_card", "changed_header", "overclock", "stale", "other_keywords", "missing_title",
    "different_wave", "unknown_fresh", "blank_header", "ordinary", "lower_scale", "unreadable",
])
def test_selected_enemy_counter_needs_same_wave_on_both_sides_and_live_card(monkeypatch, case):
    """F14 T23. The first wheel reads NEM 9/12 TURN 23, the preview WAVE 3/3 TURN 23."""
    wheel = _wheel_image()
    board, first, second, fresh = (wheel.copy() for _ in range(4))
    if case == "before_alias":
        board = wheel
    if case == "stale":
        fresh = board
    marker = ("3/3", "23")
    card = "空即是色"
    target = (1572, 420)
    excluded = ("障眼把戏",)
    diag = {"selected_title": card, "avoid_titles": excluded}
    if case == "missing_title":
        diag.pop("selected_title")
    if case == "blocked_card":
        diag["avoid_titles"] = (card,)

    def read(f, _):
        if f is wheel:
            return marker if case == "ordinary" else ("", "23")
        if f is board:
            return ("3/3", "22") if case == "before_changed" else marker
        if f is first and case == "first_changed":
            return ("2/3", "23")
        if f is second and case in ("lost_wave", "different_wave"):
            return ("" if case == "lost_wave" else "1/2", "23")
        if f is fresh and case == "unknown_fresh":
            return ("", "23")
        return marker

    raw = {"clipped": "NEM 9/12 TURN 23", "enemy_without_label": "9/12 TURN 23",
           "mixed": "ENEMY 9/12 WAVE 3/3 TURN 23", "different_turn": "ENEMY 9/12 TURN 24",
           "unreadable": ""}.get(case, "ENEMY 9/12 TURN 23")
    calls, inspected = [], []

    def inspect(f, **kw):
        inspected.append(kw["diag_out"].get("avoid_titles"))
        kw["diag_out"]["selected_title"] = "迫近之日" if case == "different_card" else card
        return target, True, "侵蚀概率 0%", [card]

    hdr = {"overclock": "更多信息 超频", "changed_header": "更多信息 确认",
           "blank_header": ""}.get(case, "侵蚀概率 0%")
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *_: raw)
    monkeypatch.setattr(eb, "_read_wave_turn", read)
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", inspect)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: fresh)
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda _: (True, hdr))
    monkeypatch.setattr(eb.auto, "check_stop", lambda: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *xy: calls.append(xy) or True)
    keys = eb._TEAM_HEAL_EGO_KEYWORDS if case == "other_keywords" else eb._CLASH_BREAK_EGO_KEYWORDS
    ok = case in ("enemy", "clipped", "ordinary")
    result = eb._confirm_card_preview(
        wheel, first, second, target, .75 if case == "lower_scale" else 1., keys, (), False, diag,
        None if case == "before_missing" else board,
    )
    assert result is ok and calls == ([target] if ok else [])
    if not ok:
        assert diag["preview_check"] not in ("pressed", "pressed_after_counter")
    else:
        assert diag["preview_check"] == ("pressed" if case == "ordinary" else "pressed_after_counter")
        assert inspected == [excluded]


@pytest.mark.parametrize("reason", ["ok", "heal", "new_title", "guard", "no_badge", "counter_masked", "late_confirm"])
def test_equipping_keeps_the_original_choice_and_requires_two_badges_after_counter(monkeypatch, reason):
    wheel = _wheel_image()
    board, first, second, fresh, badge, after = (wheel.copy() for _ in range(6))
    shots = iter([board, wheel, first, second, fresh, badge, after, after])
    clicks = []
    x = (1572, 420)
    heal = reason == "heal"
    title = "液囊" if heal else "空即是色"
    avoid = () if heal else ("障眼把戏",)
    diag = {"avoid_titles": avoid}

    def scan(frame, **kw):
        assert kw["diag_out"].get("avoid_titles", ()) == avoid
        name = "迫近之日" if reason == "new_title" and frame is second else title
        kw["diag_out"]["selected_title"] = name
        return x, True, "侵蚀概率 0%", [name]

    def header(frame):
        return (any(frame is v for v in (wheel, first, second, fresh)),
                "更多信息 取消" if reason == "late_confirm" and frame is fresh else "侵蚀概率 0%")

    def marker(frame, scale):
        if frame is wheel and reason not in ("guard", "late_confirm"):
            return "", "23"
        return "3/3", "23"

    text = "9/12 TURN 23" if reason == "counter_masked" else "NEM 9/12 TURN 23"
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *_: text)
    monkeypatch.setattr(eb, "_read_wave_turn", marker)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(shots))
    monkeypatch.setattr(eb, "_long_press_portrait", lambda *a: None)
    monkeypatch.setattr(eb.time, "sleep", lambda *_: None)
    monkeypatch.setattr(eb, "_is_ego_wheel_open", header)
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", scan)
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *_: False)
    monkeypatch.setattr(eb.auto, "check_stop", lambda: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *xy: clicks.append(xy) or True)
    monkeypatch.setattr(receipts, "ego_badge", lambda f, *_: f is badge or (f is after and reason != "no_badge"))
    keys = eb._TEAM_HEAL_EGO_KEYWORDS if heal else eb._CLASH_BREAK_EGO_KEYWORDS
    ok = eb._equip_ego_on_slot(1044.4, 1., eb.ExtremeBattleConfig(), keys, True, diag)
    assert len(clicks) == (2 if reason in ("ok", "heal", "guard", "no_badge") else 1)
    assert ok == diag["confirmed"] == (reason in ("ok", "heal", "guard"))
    assert diag["selected_title"] == title
    assert diag.get("preview_check")


@pytest.mark.parametrize("check", ["pressed_after_counter", "target_or_risk", "live_frame", "unverified_counter"])
def test_preview_does_not_count_as_a_loaded_support_skill(check):
    from module.expert.battle_telemetry import BattleObservations

    tracking = BattleObservations([], None)
    row = tracking.start([1, 1, 5], 0, [], [], {})
    tracking.support(1530.8, dict(target_x=1258, selected_title="液囊", confirmed=False, preview_check=check), True)
    tracking.finish(row, dict(submit_key_attempted=True), True, [])
    assert row["support"] == dict(x=1530.8, healing=True, title="液囊", loaded=False, retained=False,
                                  preview_check=check)
    assert tracking.pending is None


@pytest.mark.parametrize("fault", [
    "safe", "turn", "missing_turn", "owner", "badge_before", "badge", "skill", "faded", "upper",
    "unknown", "improved", "only_bad", "ambiguous", "geometry", "shifted", "not_ready", "gear_moved",
    "duplicate", "alias", "height", "wrong_dtype", "absent", "late", "stagger", "upper_before",
    "sin_change", "sin_unreadable", "two_fresh", "board_missing",
])
def test_dismissed_fire_match_requires_original_skill_and_fresh_hopeless_pair(monkeypatch, fault):
    """Green Forest wave one, no confirmation after the slot-two E.G.O preview."""
    x, marker = 882.2, ("1/3", "1")
    base, first, last = (np.empty((1440, 2560, 3), np.uint8) for _ in range(3))
    art = np.random.default_rng(12).integers(0, 255, (25, 30, 3), dtype=np.uint8)
    boards = [first, {"duplicate": first, "alias": base.view(), "absent": None,
                      "height": last[:720], "wrong_dtype": last.view(np.int8)}.get(fault, last)]
    calls = []

    def ribbon(f, *, ribbon_cx_1440, col_x_1440, scale, strict, expected_row):
        assert strict and scale == 1 and expected_row == 0 and col_x_1440 == x
        assert abs(ribbon_cx_1440 - eb._perspective_ribbon_x_1440(x)) < .1
        calls.append(id(f))
        if f is first and fault == "unknown":
            return "unknown"
        if f is last:
            return {"improved": "favorable", "only_bad": "劣势"}.get(fault, "绝对劣势")
        return "绝对劣势"

    def gear(f):
        if fault == "board_missing" and f is base:
            return None
        if fault == "two_fresh" and f is not base:
            now[0] += 1.5
        if f is last and fault == "not_ready":
            return None
        return (1900 + int(f is last and fault == "gear_moved") * 20, 1140)

    def icon(f, *_):
        if f is last and fault == "skill":
            return 255 - art
        return np.zeros_like(art) if f is first and fault == "faded" else art

    now = [1.]
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(eb, "_loaded_chain_gear", gear)
    monkeypatch.setattr(eb, "_portrait_samples", lambda f, _: {x: f})
    monkeypatch.setattr(eb, "_portrait_moves", lambda a, b: {} if fault == "owner" and b[x] is last else {x: x})
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, _: ("1/3", "2") if fault == "turn" and f is last else marker)
    monkeypatch.setattr(receipts, "ego_badge", lambda f, *_: (
        fault == "badge" and f is last or fault == "badge_before" and f is base))
    monkeypatch.setattr(receipts, "skill_icon", icon)
    monkeypatch.setattr(receipts, "changed_sin_rows", lambda b, f: {"sin_change": (3,), "sin_unreadable": None}.get(
        fault, ()) if f is last else ())
    monkeypatch.setattr(receipts, "staggered", lambda f, *_: fault == "stagger" and f is last)
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda f, *_: ("lust", "pride", (
        fault == "upper" and f is first or fault == "upper_before" and f is base or fault == "ambiguous" and f is last)))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", ribbon)

    def read(**kw):
        if fault == "late":
            now[0] += 3
        return boards.pop(0)

    monkeypatch.setattr(eb, "_safe_color_screenshot", read)
    found = eb._recheck_dismissed_clash(base, ("", "1") if fault == "missing_turn" else marker,
                                        899. if fault == "geometry" else x,
                                        eb._perspective_ribbon_x_1440(x) + (50 if fault == "shifted" else 0))
    assert found is (fault in ("safe", "two_fresh"))
    if found:
        assert not boards and calls[-2:] == [id(first), id(last)]


@pytest.mark.parametrize("case", ["no_candidate", "unsafe_header", "other_card", "missing_header",
                                   "no_title", "support", "not_open", "not_dismissed"])
def test_rejected_preview_only_supplies_the_original_board_after_dismissal(monkeypatch, case):
    wheel = _wheel_image()
    base, first, second, last = (wheel.copy() for _ in range(4))
    frames = iter([base, wheel, first, second, last])
    title = "液囊" if case == "support" else "第四根火柴之焰"
    keys = eb._TEAM_HEAL_EGO_KEYWORDS if case == "support" else eb._CLASH_BREAK_EGO_KEYWORDS
    target = 1572, 420
    clicks = []

    def inspect(f, *, diag_out, **kw):
        if case != "no_title":
            diag_out["selected_title"] = title
        if f is wheel:
            return target, True, "侵蚀概率 0%", [title]
        header = {"unsafe_header": "确认 侵蚀概率 0%", "missing_header": "更多信息"}.get(case, "侵蚀概率 50%")
        return ((940, 420) if case == "other_card" else None), case != "not_open", header, [title]

    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, s: ("1/3", "1"))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames))
    monkeypatch.setattr(eb, "_long_press_portrait", lambda *a: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *xy: clicks.append(xy) or True)
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", inspect)
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (True, ""))
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open", lambda *a, **kw: case != "not_dismissed")
    monkeypatch.setattr(receipts, "ego_badge", lambda *a: False)
    diag = {}
    assert not eb._equip_ego_on_slot(882.2, 1., eb.ExtremeBattleConfig(), keys, True, diag)
    assert clicks == [target] and diag["confirmed"] is False and diag["preview_check"] == "target_or_risk"
    assert (diag.get("dismissed_clash") is base) is (case == "no_candidate")
    assert diag["preview_block"] == ({"unsafe_header": "header", "missing_header": "header",
                                      "not_open": "header", "other_card": "changed_card"}.get(case, "no_candidate"))


@pytest.mark.parametrize("fault", [
    "ok", "no_frame", "duplicate", "lost", "late", "wrong_turn", "portrait", "different_post", "unchanged",
    "loading", "dark", "faded_badge", "missing_badge", "retained", "reappeared", "bad_owner", "wrong_size",
])
def test_guard_receipt_requires_two_clean_post_click_frames(monkeypatch, fault):
    x = 1044.4
    old, after, last = [np.full((1440, 2560, 3), n, np.uint8) for n in range(3)]
    marker = ("1/3", "1")
    scans = []

    def shot(retries):
        scans.append(retries)
        if fault == "lost":
            return None
        return after.view() if fault == "duplicate" else last

    def badge(f, *args):
        if f is old:
            return fault != "missing_badge"
        return fault == "retained" or (fault == "reappeared" and f is last) or (fault == "faded_badge" and f is after)

    def wave(f, *args):
        return ("1/3", "2") if fault == "wrong_turn" and f is last else marker

    def gear(f):
        if fault == "dark" and f is after:
            return None
        return (1818 if fault == "loading" and f is last else 1858, 1090)

    def faces(f, cols):
        return {} if fault == "portrait" and f is last else {x: True}

    monkeypatch.setattr(eb.time, "sleep", lambda n: None)
    monkeypatch.setattr(eb.time, "monotonic", iter([0., 3. if fault == "late" else .2, .3, .4, .5]).__next__)
    monkeypatch.setattr(eb, "_read_wave_turn", wave)
    monkeypatch.setattr(eb, "_loaded_chain_gear", gear)
    monkeypatch.setattr(eb, "_portrait_samples", faces)
    monkeypatch.setattr(eb, "_portrait_moves", lambda a, b: {x: x} if a and b else {})
    monkeypatch.setattr(eb, "_safe_color_screenshot", shot)
    monkeypatch.setattr(receipts, "ego_badge", badge)
    monkeypatch.setattr(receipts, "skill_icon", lambda f, *a: f)
    monkeypatch.setattr(receipts, "different_skill", lambda a, b: fault not in ("unchanged", "retained"))
    monkeypatch.setattr(receipts, "same_skill_art", lambda a, b: fault != "different_post")
    ref = old[:720] if fault == "wrong_size" else old
    result = eb._guard_receipt(ref, None if fault == "no_frame" else after, marker,
                               1300. if fault == "bad_owner" else x, lambda: None)
    assert result == {"ok": "removed", "retained": "retained"}.get(fault, "unclear")
    assert len(scans) <= 1
    if result != "unclear":
        assert scans == [1]

@pytest.mark.parametrize("case", [
    "clear", "second", "third", "missing", "stale", "shared", "wrong_size", "blocked", "drawer",
    "trial", "no_controls", "refused", "not_open",
])
def test_wheel_exit_needs_a_new_visible_board(monkeypatch, case):
    wheel = np.full((720, 1280, 3), 44, np.uint8)
    clear = np.full_like(wheel, 85)
    extra = {"second": 1, "third": 2, "blocked": 3}.get(case, 0)
    last = {"stale": wheel, "shared": wheel.view(), "missing": None, "wrong_size": clear[:80]}.get(case, clear)
    frames = iter([wheel.copy() for _ in range(extra)] + [last])
    actions = []
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(frames, last))
    monkeypatch.setattr(eb, "_send_escape_key", lambda: actions.append("esc"))
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *xy: actions.append(xy) or case != "refused")
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda *a: case == "drawer")
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda *a: (case == "drawer", ""))
    monkeypatch.setattr(ss, "trial_status_layout", lambda f: case == "trial")
    monkeypatch.setattr(eb, "_selection_buttons", lambda *a: case != "no_controls")
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: "animating" if case == "no_controls" else "select")
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (
        case != "not_open" and f is not None and int(f[0, 0, 0]) == 44, "侵蚀概率 0%"))
    result = eb._dismiss_ego_wheel_if_open(wheel, .5)
    expected = {"not_open": False, "clear": True, "second": True, "third": True}.get(case)
    assert result is expected
    assert actions == [(170, 55), (1190, 640), (380, 55)][:0 if case == "not_open" else 1 + extra]


@pytest.mark.parametrize("case", ["empty", "refused", "missing_wheel", "missing_after", "pending", "closed"])
def test_wheel_hold_survives_unconfirmed_input_and_preview(monkeypatch, case):
    original = np.zeros((720, 1280, 3), np.uint8)
    wheel = original.copy()
    frames = iter([original, None if case == "missing_wheel" else wheel])
    clicks, exits = [], []
    monkeypatch.setattr(eb.time, "sleep", lambda *_: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot",
                        lambda **kw: next(frames, None if case == "missing_after" else wheel))
    monkeypatch.setattr(eb, "_long_press_portrait", lambda *args: None)
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", lambda f, **kw: (
        None if case in ("empty", "missing_wheel") else (540, 210), f is wheel, "", []))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (f is wheel, ""))
    monkeypatch.setattr(eb, "_confirm_card_preview", lambda *a: False)
    monkeypatch.setattr(eb, "_dismiss_ego_wheel_if_open",
                        lambda *a, **kw: exits.append(True) or (True if case == "closed" else None))
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *xy: clicks.append(xy) or case != "refused")
    diag = {}
    assert not eb._equip_ego_on_slot(720, .5, eb.ExtremeBattleConfig(), eb._CLASH_BREAK_EGO_KEYWORDS, True, diag)
    assert diag["confirmed"] is False and "dismissed_clash" not in diag
    assert diag.get("wheel_hold") == {"refused": "refused", "closed": None,
                                      "missing_wheel": "unseen", "missing_after": "unseen"}.get(case, "unresolved")
    assert len(clicks) == int(case not in ("empty", "missing_wheel"))
    assert len(exits) == int(case in ("closed", "pending", "empty"))


@pytest.mark.parametrize("case", ["wheel", "turn", "first_mask", "refused", "masked", "bad_turn", "other_wave", "stale",
                                  "changed", "no_anchor", "overclock", "conflict", "timeout"])
def test_crab_waits_for_wave_to_return_without_pressing_twice(monkeypatch, case):
    wheel = _wheel_image()
    before, first, current, next1, next2, live = (wheel.copy() for _ in range(6))
    clean = ("1/1", "8")
    readings = {id(f): clean for f in [before, wheel, first, current, next1, next2, live]}
    readings[id(current)] = ("", "8")
    if case == "wheel":
        readings[id(wheel)] = ("", "8")
    if case == "first_mask":
        readings[id(wheel)] = readings[id(first)] = ("", "8")
        readings[id(current)] = clean
    if case == "no_anchor":
        readings[id(before)] = ("", "8")
    if case == "other_wave":
        readings[id(next1)] = ("1/2", "8")
    if case == "conflict":
        readings[id(first)] = ("1/1", "9")
    if case == "timeout":
        readings[id(next1)] = readings[id(next2)] = readings[id(live)] = ("", "8")
    if case == "changed":
        next1[1110:1205, 427:506] = 0
    images = iter([current if case == "stale" else next1, next2, live])
    clicks = []
    raw = {"bad_turn": "ENEMY 6/12 TURN 7", "masked": "6/12 TURN 8"}.get(case, "ENEMY 6/12 TURN 8")
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *_: raw)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, s: readings[id(f)])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(images, None))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda f: (True, "侵蚀概率 0%" if case != "overclock" else "超频"))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb.auto, "check_stop", lambda: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda *xy: clicks.append(xy) or case != "refused")
    target = (1572, 420)
    def inspect(frame, **kw):
        kw["diag_out"]["selected_title"] = "空即是色"
        return target, True, "侵蚀概率 0%", ["空即是色"]
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", inspect)
    diag = dict(selected_title="空即是色")
    confirmed = eb._confirm_visible_preview(wheel, first, current, target, 1., eb._CLASH_BREAK_EGO_KEYWORDS,
                                            (), False, diag, before)
    ok = case in {"wheel", "turn", "first_mask"}
    assert confirmed is ok
    assert clicks == ([target] if ok or case == "refused" else [])
    if case == "refused":
        assert diag["preview_check"] == "not_pressed"
    assert not diag.get("confirmed")


@pytest.mark.parametrize("raw,valid", [
    ("9/12 NEM TURN 7", True), ("9/12 ENEM TURN 7", True), ("ENEMY 9/12 TURN 7", True),
    ("NEM 9/12 TURN 7", True), ("TURN 7", False), ("9/12 TURN 7", False),
    ("9/12 NEM TURN 8", False), ("9/12 ENEM WAVE 1/1 TURN 7", False),
    ("9/12 ENEM 3/4 TURN 7", False), ("13/12 NEM TURN 7", False), ("9/12 WAVE TURN 7", False),
])
def test_crab_counter_ocr_reading_order_is_not_a_wave(raw, valid):
    from module.expert.ego_preview import enemy_label
    assert enemy_label(raw, "7") is valid
    if valid:
        assert not eb._wave_fraction(raw)
    assert not eb._wave_fraction("6/7 ENEM TURN 7")
