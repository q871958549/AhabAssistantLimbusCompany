from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from module.expert.extreme_battle import (
    _classify_ribbon_at_cx_bgr,
    detect_battle_columns_bgr,
    read_column_vitals_bgr,
)
from tasks.mirror.in_shop import detect_revivable_sinner_slots

GOLDEN_DIR = Path(__file__).resolve().parent / "fixtures" / "golden"

_BAD_LABELS = {"劣势", "绝对劣势"}


@pytest.mark.parametrize(
    ("filename", "expected_bad_indices"),
    [
        ("run4_f11_t2_p.png", {1, 2, 3, 4, 5, 6}),
        ("run5_f8_p.png", {0, 2, 3, 5}),
        ("rien_opt_t1_p.png", {0, 1, 2, 5, 6}),
        ("live_s8_unopposed.png", {0}),
    ],
)
def test_golden_battle_columns_and_clash_classification(
    filename: str, expected_bad_indices: set[int]
) -> None:
    """Real Classic & Season-8 2560x1440 screenshots yield 7 true portraits and 0 clash drift."""
    img = cv2.imread(str(GOLDEN_DIR / filename))
    assert img is not None, f"Missing golden fixture: {filename}"
    scale = img.shape[0] / 1440.0

    cols = detect_battle_columns_bgr(img, scale=scale)
    assert len(cols) == 7
    assert all(bool(col["is_portrait"]) for col in cols)

    verdicts = [
        _classify_ribbon_at_cx_bgr(
            img,
            ribbon_cx_1440=float(col["ribbon_x"]),
            col_x_1440=float(col["cx"]),
            scale=scale,
        )
        for col in cols
    ]
    bad_indices = {idx for idx, verdict in enumerate(verdicts) if verdict in _BAD_LABELS}
    assert bad_indices == expected_bad_indices, f"{filename}: verdicts={verdicts}"


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.0])
def test_split_hp_digits_and_dim_sanity_mark_a_real_portrait(monkeypatch, scale):
    from types import SimpleNamespace

    from module.expert import extreme_battle as eb

    # F13 1/4 TURN 8. The 40 and 22 HP columns have narrow, separated digits.
    # Their negative or low SP badges do not form the usual wide blue run.
    base = np.zeros((1440, 2560, 3), np.uint8)
    for x in (720, 882, 1044, 1207, 1369, 1531, 1693):
        base[1120:1175, x-35:x+35] = 125
        base[1260:1310, x-38:x+38] = 180
        if x in (720, 1693):
            base[1365:1405, x+20:x+62] = (210, 120, 30)
        if x in (882, 1044, 1369):
            for offset in (-39, -23):
                base[1371:1397, x+offset-5:x+offset+5] = (30, 107, 234)
        if x in (882, 1369, 1531):
            color = (43, 32, 180) if x == 882 else (131, 113, 98)
            cv2.circle(base, (x+42, 1384), 26, color, -1)
            base[1373:1395, x+35:x+48] = (10, 10, 30)
    frame = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cols = detect_battle_columns_bgr(frame, scale)
    assert [c["is_portrait"] for c in cols] == [True, True, False, False, True, False, True]
    assert [round(c["owner_portrait_cx"]) for c in cols] == [720, 882, 882, 882, 1369, 1369, 1693]

    # An unreadable batch may use the isolated pair. No single digit, stray
    # third stroke, or sub-15 value can bypass the existing low-HP checks.
    heights = []
    monkeypatch.setattr(eb, "ocr", SimpleNamespace(run=lambda img: heights.append(img.shape[0])))
    monkeypatch.setattr(eb, "_read_vitals_at_centers_bgr", lambda *a, **kw: (None, None))
    reads = iter(["40", "-38", "22", "B"])
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *_a, **_kw: next(reads))
    vitals = eb.read_columns_vitals_batch_bgr(frame, cols, scale)
    eb.read_columns_vitals_batch_bgr(frame, [cols[0], cols[-1]], scale)
    assert len(heights) == 2 and heights[0] == heights[1]
    assert vitals[1] == (40, -38) and vitals[4] == (22, None)
    assert vitals[0] == (None, None) and 2 not in vitals and 5 not in vitals
    for text in ("4", "221", "11", "4O"):
        monkeypatch.setattr(eb, "_default_ocr_text", lambda *_a, **_kw: text)
        assert eb.read_columns_vitals_batch_bgr(frame, [cols[1]], scale)[1][0] is None

    # Without any strong blue anchor the remaining red badge still identifies
    # its own portrait. The neighboring bonus slot has no badge.
    base[:, :800] = 0
    base[:, 1160:] = 0
    solo = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    assert [round(c["cx"]) for c in detect_battle_columns_bgr(solo, scale) if c["is_portrait"]] == [882]


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.0])
def test_fielded_portraits_ignore_extra_actions_and_hidden_bars(scale):
    from module.expert.extreme_battle import count_fielded_portraits

    for name, expected in (("run4_f11_t2_p.png", 7), ("live_s8_unopposed.png", 7),
                           ("shop_revive_screen2.png", None), ("f11_ego_wheel_snagharpoon.jpg", None)):
        frame = cv2.imread(str(GOLDEN_DIR / name))
        small = cv2.resize(frame, (round(2560 * scale), round(1440 * scale)), interpolation=cv2.INTER_AREA)
        assert count_fielded_portraits(small) == expected
        assert count_fielded_portraits(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)) == expected

    # Six action columns, one combatant. The five extra columns have neither
    # HP text nor a sanity badge. One missing post invalidates the whole bar.
    frame = np.zeros((1440, 2560), np.uint8)
    for post in (707, 1717):
        frame[1235:1397, post-4:post+4] = 165
    for x in (801, 963, 1125, 1288, 1450, 1612):
        frame[1364:1405, x-67:x-36] = 42
    frame[1364:1405, 734:765] = 95
    frame[1360:1409, 820:866] = 130
    frame[1360:1409, 820:845] = 60
    assert count_fielded_portraits(cv2.resize(frame, None, fx=scale, fy=scale)) == 1
    frame[:, 1713:1721] = 0
    assert count_fielded_portraits(cv2.resize(frame, None, fx=scale, fy=scale)) is None


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.0])
@pytest.mark.parametrize("issue", ["none", "post", "badge", "skill", "flat", "mismatch"])
def test_team_bar_cross_checks_portraits_before_adding_dark_bonus_slots(scale, issue):
    frame = np.zeros((1440, 2560, 3), np.uint8)
    centers = [315, 477, 639, 801, 963, 1125, 1288, 1450, 1612, 1774, 1936, 2098]
    portraits = {315, 639, 801, 1125, 1450, 1774, 1936}
    for x in (221, 2203):
        frame[1235:1397, x-4:x+4] = 165
    for x in centers:
        frame[1110:1185, x-40:x] = 135
        frame[1364:1405, x-67:x-36] = 42
        if x in portraits:
            frame[1364:1405, x-67:x-36] = 95
            frame[1360:1409, x+19:x+65] = (220, 150, 30)
            frame[1360:1409, x+19:x+44] = (170, 60, 10)
    if issue == "post":
        frame[:, 2199:2207] = 0
    elif issue == "badge":
        frame[1364:1405, 2031:2092] = 0
    elif issue in {"skill", "flat"}:
        frame[1110:1185, 2058:2138] = 0 if issue == "skill" else 135
    elif issue == "mismatch":
        # Leave the luminance evidence but remove the independent color anchor.
        panel = frame[1360:1409, 820:866]
        panel[:] = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)[:, :, None]
    image = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cols = detect_battle_columns_bgr(image, scale)
    if issue in {"post", "badge", "mismatch"}:
        assert not any(c["bar_adjusted"] for c in cols)
        return
    wanted = centers if issue == "none" else centers[:-1]
    assert [round(c["cx"]) for c in cols] == wanted
    assert [round(c["cx"]) for c in cols if c["is_portrait"]] == sorted(portraits)
    for c in cols:
        assert c["bar_adjusted"] and not c["solo_chain"]
        assert round(c["owner_portrait_cx"]) == max(x for x in portraits if x <= round(c["cx"]))
        if not c["is_portrait"]:
            assert read_column_vitals_bgr(image, c, scale) == (None, None)


def test_start_gear_outside_right_post_is_not_a_bonus_skill():
    frame = np.zeros((1440, 2560, 3), np.uint8)
    for x in (626, 1798):
        frame[1235:1397, x-4:x+4] = 165
    for x in (720, 882, 1044, 1207, 1369, 1531, 1693):
        frame[1364:1405, x-67:x-36] = 95
        frame[1360:1409, x+19:x+65] = (220, 150, 30)
        frame[1360:1409, x+19:x+44] = (170, 60, 10)
    frame[1110:1185, 1815:1855] = 155
    frame[1215:1290, 1815:1895] = 155
    cols = detect_battle_columns_bgr(frame)
    assert len(cols) == 7 and all(c["is_portrait"] and c["bar_adjusted"] for c in cols)
    frame[:, 1794:1802] = 0
    assert len(detect_battle_columns_bgr(frame)) == 8


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.0])
@pytest.mark.parametrize("issue", ["none", "missing_post", "missing_skill", "covered_badge"])
def test_solo_five_action_bar_needs_both_posts_and_all_skills(scale, issue):
    from module.expert.extreme_battle import count_fielded_portraits

    frame = np.zeros((1440, 2560, 3), np.uint8)
    for post in (788, 1636):
        frame[1235:1397, post-4:post+4] = 165
    for x in (882, 1044, 1206, 1369, 1531):
        frame[1364:1405, x-67:x-36] = 42
        frame[1110:1185, x-40:x] = 135
    frame[1364:1405, 815:846] = 95
    frame[1360:1409, 901:947] = (220, 150, 30)
    frame[1360:1409, 901:926] = (170, 60, 10)
    if issue == "missing_post":
        frame[:, 1632:1640] = 0
    elif issue == "missing_skill":
        frame[1110:1185, 1150:1250] = 0
    elif issue == "covered_badge":
        frame[1360:, 1110:1300] = 0
    image = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cols = detect_battle_columns_bgr(image, scale)
    if issue != "none":
        assert not any(c["solo_chain"] for c in cols)
        return
    assert count_fielded_portraits(image) == 1
    assert [c["is_portrait"] for c in cols] == [True, False, False, False, False]
    assert all(c["solo_chain"] and round(c["owner_portrait_cx"]) == 882 for c in cols)
    assert all(read_column_vitals_bgr(image, c, scale) == (None, None) for c in cols[1:])


def test_golden_battle_vitals_classic_and_season8() -> None:
    """True-RGB Classic and Season-8 screenshots decode low HP and SP accurately."""
    s8_img = cv2.imread(str(GOLDEN_DIR / "live_s8_unopposed.png"))
    assert s8_img is not None
    s8_cols = detect_battle_columns_bgr(s8_img, scale=s8_img.shape[0] / 1440.0)
    s8_vitals = [read_column_vitals_bgr(s8_img, col, scale=s8_img.shape[0] / 1440.0) for col in s8_cols]
    assert [sp for _, sp in s8_vitals] == [45, 45, 15, 45, 45, 45, 45]
    assert [hp for hp, _ in s8_vitals] == [296, 143, 185, 263, 30, 113, 191]

    classic_img = cv2.imread(str(GOLDEN_DIR / "run4_f11_t2_p.png"))
    assert classic_img is not None
    classic_cols = detect_battle_columns_bgr(classic_img, scale=classic_img.shape[0] / 1440.0)
    classic_vitals = [
        read_column_vitals_bgr(classic_img, col, scale=classic_img.shape[0] / 1440.0)
        for col in classic_cols
    ]
    assert [sp for _, sp in classic_vitals] == [45, 45, 45, 45, 17, 45, 45]
    assert classic_vitals[0][0] == 305
    assert classic_vitals[3][0] == 241
    assert classic_vitals[4][0] == 246


def test_golden_red_bg_unopposed_zero_false_positive_and_no_hp1_hallucination() -> None:
    """红背景单方面攻击/守备/对话气泡帧零误报绝对劣势，且遮挡血条绝不幻觉为 HP=1。"""
    from module.expert.extreme_battle import read_columns_vitals_batch_bgr

    red_img = cv2.imread(str(GOLDEN_DIR / "f4_t9_red_bg_unopposed.jpg"))
    assert red_img is not None
    red_scale = red_img.shape[0] / 1440.0
    red_cols = detect_battle_columns_bgr(red_img, scale=red_scale)
    assert len(red_cols) == 7
    red_verdicts = [
        _classify_ribbon_at_cx_bgr(
            red_img,
            ribbon_cx_1440=float(col["ribbon_x"]),
            col_x_1440=float(col["cx"]),
            scale=red_scale,
        )
        for col in red_cols
    ]
    assert {idx for idx, v in enumerate(red_verdicts) if v in _BAD_LABELS} == set(), (
        f"Red-bg unopposed frame triggered false bad clash: {red_verdicts}"
    )

    occ_img = cv2.imread(str(GOLDEN_DIR / "f4_t6_hp_occlusion.jpg"))
    assert occ_img is not None
    occ_scale = occ_img.shape[0] / 1440.0
    occ_cols = detect_battle_columns_bgr(occ_img, scale=occ_scale)
    assert len(occ_cols) == 7
    batch_vitals = read_columns_vitals_batch_bgr(occ_img, occ_cols, scale=occ_scale)
    hps = [batch_vitals[int(c["col_idx"])][0] for c in occ_cols]
    # 遮挡槽允许返回 None，但绝不能幻觉为 HP=1（<15）
    assert all(hp is None or hp >= 50 for hp in hps), f"Unexpected low-HP hallucination: {hps}"
    assert hps[0] == 113 and hps[1] == 283 and hps[2] == 255


def test_golden_shop_revive_screen2_slots() -> None:
    """Screen-2 '选择要复活' true-RGB screenshot identifies all 6 dead slots even without blue SP."""
    shop_img = cv2.imread(str(GOLDEN_DIR / "shop_revive_screen2.png"))
    assert shop_img is not None
    slots = detect_revivable_sinner_slots(shop_img)
    assert [idx for idx, _, _ in slots] == [1, 2, 5, 6, 9, 11]

    # Simulate a sinner dying at SP <= 0 on dead slot 5 by masking out blue SP orb pixels
    no_blue_sp_img = shop_img.copy()
    h, w = no_blue_sp_img.shape[:2]
    scale = h / 1440.0
    cx5 = int(round((182.0 + 5 * 155.5) * scale))
    y1, y2 = int(0.865 * h), int(0.955 * h)
    x1, x2 = max(0, cx5 - int(round(65 * scale))), min(w, cx5 + int(round(65 * scale)))
    roi = no_blue_sp_img[y1:y2, x1:x2]
    blue = roi[:, :, 0].astype(int)
    red = roi[:, :, 2].astype(int)
    roi[(blue > 95) & ((blue - red) > 30)] = (40, 40, 40)
    assert [idx for idx, _, _ in detect_revivable_sinner_slots(no_blue_sp_img)] == [1, 2, 5, 6, 9, 11]


@pytest.mark.usefixtures("golden_1440p")
def test_golden_f8_boss_trial_gift_select_real_frame() -> None:
    """真实 F8 Boss 战后 Trial+EGO 饰品四选二界面不误判为战斗 select，并精确识别全部 4 张卡牌。"""
    from PIL import Image

    from module.automation import auto
    from module.expert.extreme_battle import _detect_screen_phase

    fixture_path = GOLDEN_DIR / "f8_boss_trial_gift_select.jpg"
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None
    assert bgr.shape == (1440, 2560, 3), f"Unexpected shape: {bgr.shape}"

    # 1. 战后 Trial+EGO 饰品界面绝不返回 select，必须安全判定为 victory
    phase = _detect_screen_phase(bgr, scale=1.0)
    assert phase != "select", f"_detect_screen_phase hallucinated 'select' on trial/gift screen: {phase}"
    assert phase == "victory", f"Expected victory on boss post-combat screen, got: {phase}"

    # 2. 多目标模板匹配必须可靠检出全部 4 张 E.G.O 饰品卡牌
    pil_img = Image.open(str(fixture_path))
    auto.screenshot = pil_img.convert("RGB")
    cards = auto.find_element(
        "mirror/road_in_mir/acquire_ego_gift_card.png",
        find_type="image_with_multiple_targets",
    )
    assert cards is not None
    assert len(cards) == 4, f"Expected 4 gift cards, found {len(cards)}: {cards}"
    xs = sorted(pt[0] for pt in cards)
    # 4 张卡应分别位于四列 (x ~= 286, 815, 1344, 1873)
    assert xs[0] < 500 and 600 < xs[1] < 1000 and 1100 < xs[2] < 1550 and xs[3] > 1700


def test_golden_f7_partial_1of2_gift_select_real_frame() -> None:
    """真实 F7 Boss 战后 Trial+EGO 饰品 1/2 部分选中界面精确分类与解析。"""
    from module.expert.screen_state import classify_mirror_screen

    fixture_path = GOLDEN_DIR / "f7_partial_1of2_gift_select.jpg"
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None
    assert bgr.shape == (1440, 2560, 3), f"Unexpected shape: {bgr.shape}"

    state = classify_mirror_screen(bgr)
    assert state.scene == "ego_gift"
    assert len(state.cards) == 4
    assert state.selected_count == 1
    assert state.required_count == 2


def test_golden_f8_challenge_constraints_screen_detection() -> None:
    """Golden frame regression: Floor 8 challenge constraints modal (设置制约/挑战) must be accurately classified."""
    from module.expert.screen_state import classify_mirror_screen

    fixture_path = GOLDEN_DIR / "f8_challenge_constraints_screen.jpg"
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None
    assert bgr.shape == (1440, 2560, 3)

    state = classify_mirror_screen(bgr)
    assert state.scene == "challenge_constraints"
    assert state.confirm_pos is not None
    # confirm_pos must be bottom-right challenge button
    assert state.confirm_pos[0] > 2000
    assert state.confirm_pos[1] > 1200
    assert state.confidence >= 0.90


def test_golden_f11_event_choice_screen_detection() -> None:
    """Golden frame regression: Floor 11 abnormality event choice screen must be classified and detect dark SKIP."""
    import numpy as np

    from module.expert.screen_state import classify_mirror_screen
    from scripts.ops import inspect_screen
    from tasks.mirror.mirror import Mirror

    fixture_path = GOLDEN_DIR / "f11_event_choice_screen.jpg"
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None
    assert bgr.shape == (1440, 2560, 3)

    state = classify_mirror_screen(bgr)
    assert state.scene == "event", f"Expected event, got {state}"
    assert state.confidence >= 0.80

    # inspect_screen.classify_screen must also recognize Chinese '选项' + 'SKIP' event screens
    classified = inspect_screen.classify_screen(
        [
            {"text": "选项", "cx": 1515, "cy": 254, "score": 0.99},
            {"text": "切断电缆。", "cx": 1554, "cy": 424, "score": 0.99},
            {"text": "选择后，获得1件斩击E.G.O饰品", "cx": 1679, "cy": 472, "score": 0.94},
            {"text": "SKIP", "cx": 2271, "cy": 1297, "score": 0.99},
        ]
    )
    assert classified["scene"] == "event_choice"

    # Disabled dark SKIP button on choice screen must return False; bright enabled SKIP must return True
    assert Mirror._is_event_skip_button_active(bgr, (2264, 1296), 1.0) is False
    bright_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    bright_frame[1240:1350, 2140:2390] = (40, 120, 185)
    assert Mirror._is_event_skip_button_active(bright_frame, (2264, 1296), 1.0) is True


def test_golden_f11_ego_wheel_snagharpoon_detection() -> None:
    """Golden frame regression: F11 ZAYIN Snagharpoon EGO wheel must be recognized, rejected as non-preferred, and resumable."""
    from module.expert.extreme_battle import _inspect_ego_wheel_once, _is_ego_wheel_open
    from module.expert.screen_state import classify_mirror_screen
    from scripts.ops import inspect_screen

    fixture_path = GOLDEN_DIR / "f11_ego_wheel_snagharpoon.jpg"
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None
    assert bgr.shape == (1440, 2560, 3)

    wheel_open, hdr = _is_ego_wheel_open(bgr)
    assert wheel_open is True, f"Expected open EGO wheel, hdr={hdr!r}"

    target, w_open, _hdr, w_txts = _inspect_ego_wheel_once(
        bgr,
        preferred_keywords=("障眼把戏", "液囊", "水袋"),
        require_preferred_match=True,
    )
    assert w_open is True
    assert target is None, f"Should refuse generic ZAYIN Snagharpoon, got target={target}, txts={w_txts}"

    state = classify_mirror_screen(bgr)
    assert state.scene == "battle_select"
    assert state.reason == "ego_wheel_overlay"

    classified = inspect_screen.classify_screen(
        [
            {"text": "更多信息", "cx": 1410, "cy": 320, "score": 0.99},
            {"text": "侵蚀概率 0%", "cx": 1200, "cy": 380, "score": 0.99},
            {"text": "捕鲸叉", "cx": 1280, "cy": 700, "score": 0.99},
            {"text": "抗性信息", "cx": 670, "cy": 1135, "score": 0.99},
            {"text": "技能", "cx": 500, "cy": 1180, "score": 0.90},
        ]
    )
    assert classified["scene"] == "battle"


def test_golden_f11_focused_enemy_slots_and_ego_drag_link(monkeypatch: pytest.MonkeyPatch) -> None:
    """Golden frame regression: F11 focused encounter must detect overhead enemy slots and drag EGO slot to target."""
    from module.expert import extreme_battle as eb

    fixture_path = GOLDEN_DIR / "f11_focused_unlinked_ego_slots.jpg"
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None
    assert bgr.shape == (1440, 2560, 3)

    slots = eb._detect_focused_enemy_slots_bgr(bgr, 1.0)
    assert len(slots) >= 3, f"Expected >=3 overhead enemy slots, got {slots}"
    assert all(1050 <= cx <= 1900 and 350 <= cy <= 545 for cx, cy in slots)

    drags: list[tuple[int, int, int, int]] = []
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=1: bgr)
    monkeypatch.setattr(
        eb,
        "_drag_slot_to_enemy_target",
        lambda sx, sy, dx, dy: drags.append((int(sx), int(sy), int(dx), int(dy))),
    )
    assert eb._ensure_ego_slot_chained(1206.5, 1.0, pre_active_row=1) is True
    assert len(drags) == 1
    sx, sy, dx, dy = drags[0]
    assert sx == 1206 and sy == 1145
    assert (dx, dy) in slots


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.0])
@pytest.mark.parametrize(("filename", "centers"), [
    ("f11_focused_unlinked_ego_slots.jpg", [(1142, 480), (1374, 433), (1486, 433), (1598, 433)]),
    ("f4_t9_red_bg_unopposed.jpg", [(1272, 520)]),
    ("f11_ego_wheel_snagharpoon.jpg", []),
    ("f11_event_choice_screen.jpg", []),
])
def test_enemy_target_centers_require_rim_part_and_speed(filename, centers, scale):
    from module.expert import extreme_battle as eb

    bgr = cv2.imread(str(GOLDEN_DIR / filename))
    frame = cv2.resize(bgr, (round(2560 * scale), round(1440 * scale)), interpolation=cv2.INTER_AREA)
    points = eb._detect_focused_enemy_slots_bgr(frame, scale)
    assert len(points) == len(centers)
    for (x, y), (cx, cy) in zip(points, centers, strict=True):
        assert max(abs(x / scale - cx), abs(y / scale - cy)) <= 8


def _closeup_six_slots():
    image = np.zeros((1440, 2560, 3), dtype=np.uint8)
    red, gold = (45, 55, 155), (100, 165, 210)
    for x in (1034, 1136, 1237, 1339, 1440, 1542):
        image[612:638, x-14:x+14] = gold
        image[662:692, x-6:x+6] = gold
        image[703:710, x-21:x+22] = red
        image[729:751, x+35:x+42] = red
        image[729:751, x-44:x-35] = red
        image[777:781, x+5:x+23] = red
    return image


@pytest.mark.parametrize("case", [
    "ok", "missing_badge", "missing_speed", "missing_edge", "connected", "false_color", "blocked_label",
    "too_few", "shifted", "moved_gear", "different_bar",
])
def test_closeup_requires_whole_row_but_returns_only_clear_slots(monkeypatch, case):
    from module.expert import extreme_battle as eb

    frame = _closeup_six_slots()
    monkeypatch.setattr(eb, "_fielded_bar", lambda _: (6, 7) if case == "different_bar" else (7, 7))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_: (1850, 1230 if case == "moved_gear" else 1120))
    if case == "missing_badge":
        frame[610:645, 1110:1159] = 0
    if case == "missing_speed":
        frame[660:695, 1020:1052] = 0
    if case == "missing_edge":
        frame[717:759, 1068:1082] = 0
    if case == "connected":
        frame[696:702, 1014:1052] = (100, 165, 210)
    if case == "false_color":
        frame[701:791, 970:1590] = (45, 55, 155)
    if case == "shifted":
        frame = np.roll(frame, 14, axis=1)
    if case in ("blocked_label", "too_few"):
        for x in ([1034] if case == "blocked_label" else [1034, 1136, 1237, 1339]):
            frame[610:640, x-47:x-31] = (100, 165, 210)
    expected = [1034, 1136, 1237, 1339, 1440, 1542]
    if case == "blocked_label":
        expected.pop(0)
    elif case != "ok":
        expected.clear()
    assert eb._zoomed_focused_slots(frame, 1) == [(x, 746) for x in expected]


@pytest.mark.parametrize("case", [
    "ok", "moved", "stale", "missing", "turn_changed", "wave_changed", "unknown", "drawer", "pause",
    "wheel", "guide", "far", "ordinary",
])
def test_closeup_ego_rechecks_the_same_turn_and_does_not_click_a_stale_board(monkeypatch, case):
    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    old = _closeup_six_slots()
    new = old.copy()
    if case == "moved":
        new = np.roll(new, 15, axis=0)
    shots = iter([old, {"stale": old, "missing": None}.get(case, new)])
    drags = []
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: next(shots))
    monkeypatch.setattr(eb, "_fielded_bar", lambda _: (7, 7))
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_: (1850, 1120))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda f, _: (
        "1/2" if case == "wave_changed" and f is new else "1/1",
        "" if case == "unknown" else "2" if case == "turn_changed" and f is new else "1"))
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda f, *a, **kw:
                        "trial_status" if case == "pause" and f is new else "select")
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda _: (case == "wheel", ""))
    monkeypatch.setattr(ss, "guided_winrate_target", lambda _: (100, 50) if case == "guide" else None)
    monkeypatch.setattr(ss, "detect_battle_detail_drawer_bgr", lambda _: (case == "drawer", []))
    monkeypatch.setattr(eb, "_detect_focused_enemy_slots_bgr", lambda *_: [(1500, 447)] if case == "ordinary" else [])
    monkeypatch.setattr(eb, "_drag_slot_to_enemy_target", lambda *args: drags.append(args))
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *args: pytest.fail("unexpected extra click"))
    picked = eb._ensure_ego_slot_chained(720.1 if case == "far" else 1044.4, 1., pre_active_row=1)
    assert picked == (case in ("ok", "ordinary"))
    assert drags == {"ok": [(1044, 1145, 1034, 746)], "ordinary": [(1044, 1145, 1500, 447)]}.get(case, [])


def test_no_ego_drag_when_only_color_or_unlabelled_rims_are_visible(monkeypatch):
    from module.expert import extreme_battle as eb

    frame = cv2.imread(str(GOLDEN_DIR / "f11_focused_unlinked_ego_slots.jpg"))
    # Cover the overhead labels without disturbing the skill icons or the rest of the HUD.
    frame[270:420, 1080:1640] = 0
    frame[350:445, 1730:1840] = (220, 60, 10)
    frame[455:540, 1900:2000] = (45, 55, 155)
    assert eb._detect_focused_enemy_slots_bgr(frame) == []
    monkeypatch.setattr(eb, "_drag_slot_to_enemy_target", lambda *_: pytest.fail("unconfirmed target"))
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *_: pytest.fail("unconfirmed row"))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *_: (None, None, False))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **_: frame)
    assert not eb._ensure_ego_slot_chained(1206.5, 1.0)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **_: None)
    assert not eb._ensure_ego_slot_chained(1206.5, 1.0, pre_active_row=None)


@pytest.mark.parametrize("last_capture", ["drawer", None])
def test_card_uses_newest_capture_without_clicking_again(monkeypatch, last_capture):
    from module.expert import extreme_battle as eb

    frames = iter(["before", "initial", "wheel", last_capture])
    checked = []
    clicks = []
    monkeypatch.setattr(eb, "_long_press_portrait", lambda *_: None)
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda x, y: clicks.append((x, y)))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **_: next(frames))
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", lambda *a, **kw: ((1500, 900), True, "", []))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda frame: (frame == "wheel", ""))
    monkeypatch.setattr(eb, "_dismiss_battle_detail_drawer_if_present", lambda frame, _: checked.append(frame) or frame == "drawer")
    assert eb._equip_ego_on_slot(900, 1, eb.ExtremeBattleConfig()) is False
    assert clicks == [(1500, 900)]
    # The pre-press check is mandatory too. After selection only the newest
    # capture may authorize dismissing a drawer, never a cached wheel frame.
    assert checked == (["before", last_capture] if last_capture else ["before"])


@pytest.mark.parametrize("filename", ["f8_boss_trial_gift_select.jpg", "f9_boss_trial_gift_12pts_trap.jpg"])
@pytest.mark.parametrize("threshold", [0.72, 0.65])
@pytest.mark.usefixtures("golden_1440p")
def test_golden_gift_card_nms_suppression_exactly_4_cards(filename: str, threshold: float) -> None:
    """2D box-aware NMS 必须在阈值 0.72 与 0.65 下均严格检出恰好 4 张卡牌（绝非 12/15 张重叠幽灵点）。"""
    from utils.image_utils import ImageUtils

    fixture_path = GOLDEN_DIR / filename
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    img = cv2.imread(str(fixture_path))
    assert img is not None

    tpl = ImageUtils.load_from_specific_path("mirror/road_in_mir/acquire_ego_gift_card.png", "default/share")
    assert tpl is not None

    cards = ImageUtils.match_template_with_multiple_targets(img, tpl, threshold=threshold, min_dist=10)
    assert len(cards) == 4, f"{filename} at th={threshold} returned {len(cards)} cards (expected 4): {cards}"
    xs = sorted(pt[0] for pt in cards)
    assert xs[0] < 500 and 600 < xs[1] < 1000 and 1100 < xs[2] < 1550 and xs[3] > 1700


