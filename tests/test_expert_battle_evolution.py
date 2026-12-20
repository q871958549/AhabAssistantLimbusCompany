"""四层战斗进化（Post-P、Rust 棋盘求解、集中重连与闭环自学习）单元测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module.expert import ExpertEngine  # noqa: E402
from module.expert.extreme_battle import (  # noqa: E402
    classify_column_ribbon_bgr,
    classify_slot_sins_bgr,
    detect_battle_columns_bgr,
    detect_ego_wheel_card_target,
    plan_focused_redirection,
    plan_post_p_board,
    read_column_vitals_bgr,
    read_slot_vitals_bgr,
)
from module.expert.mirror_advisor import MirrorExpertAdvisor  # noqa: E402
from module.expert.self_audit import (  # noqa: E402
    SelfAuditWatchdog,
    count_alive_sinners_from_bar,
)


def _slot(
    slot_idx: int,
    *,
    hp: int = 260,
    max_hp: int = 300,
    sp: int = 35,
    active_row: int = 0,
    bot_sin: str = "wrath",
    top_sin: str = "lust",
    bot_is_s3: bool = False,
    top_is_s3: bool = False,
    clash_outcome: str = "favored",
    has_heal_ego: bool = False,
    has_sp_ego: bool = False,
    can_defense: bool = True,
    is_rouge_drain: bool = False,
) -> dict:
    return {
        "slot_idx": slot_idx,
        "hp": hp,
        "max_hp": max_hp,
        "sp": sp,
        "active_row": active_row,
        "bot_sin": bot_sin,
        "top_sin": top_sin,
        "bot_is_s3": bot_is_s3,
        "top_is_s3": top_is_s3,
        "clash_outcome": clash_outcome,
        "has_heal_ego": has_heal_ego,
        "has_sp_ego": has_sp_ego,
        "can_defense": can_defense,
        "is_rouge_drain": is_rouge_drain,
    }


def test_rust_post_p_board_solver_decisions() -> None:
    engine = ExpertEngine()

    # 1. 色欲共鸣 + 全晕保留 S3 + 主动奶 24HP + 主动 SP E.G.O + Rouge 低血守备
    slots = [
        _slot(0, hp=24, sp=35, has_heal_ego=False, clash_outcome="favored", bot_sin="lust", top_sin="sloth"),
        _slot(1, hp=250, sp=30, has_heal_ego=True, active_row=0, bot_sin="gloom", top_sin="lust", clash_outcome="favored"),
        _slot(2, hp=240, sp=5, has_sp_ego=True, clash_outcome="favored", bot_sin="sloth", top_sin="lust"),
        _slot(3, hp=280, sp=40, active_row=0, bot_sin="wrath", top_sin="lust", bot_is_s3=True, top_is_s3=False, clash_outcome="favored"),
        _slot(4, hp=60, sp=20, clash_outcome="hopeless", can_defense=True, is_rouge_drain=True, bot_sin="lust", top_sin="lust"),
        _slot(5, hp=260, sp=40, active_row=0, bot_sin="pride", top_sin="lust", clash_outcome="favored"),
    ]
    plan = plan_post_p_board(
        slots,
        archetype="bleed",
        floor=9,
        turn=1,
        enemy_all_staggered=True,
        proactive_heal_hp=85,
        proactive_sp_threshold=10,
        engine=engine,
    )
    by_slot = {a["slot_idx"]: a for a in plan["actions"]}
    assert by_slot[1]["action"] == "use_heal_ego"
    assert by_slot[3]["action"] == "toggle_row"
    assert by_slot[3]["target_row"] == 1
    assert by_slot[4]["action"] == "use_defense"
    # Slot 5 should toggle to Lust (1) to extend Lust resonance when enemy not preventing toggle
    assert by_slot[5]["action"] == "toggle_row"
    assert by_slot[5]["target_row"] == 1

    # 2. 全队血量健康时，低理智队友触发主动 SP E.G.O
    healthy_slots = [
        _slot(0, hp=260, sp=35, has_heal_ego=False, clash_outcome="favored", bot_sin="lust", top_sin="sloth"),
        _slot(1, hp=250, sp=30, has_heal_ego=True, active_row=0, bot_sin="lust", top_sin="lust", clash_outcome="favored"),
        _slot(2, hp=240, sp=5, has_sp_ego=True, clash_outcome="favored", bot_sin="sloth", top_sin="lust"),
    ]
    plan_sp = plan_post_p_board(
        healthy_slots,
        archetype="bleed",
        floor=9,
        turn=1,
        enemy_all_staggered=False,
        proactive_heal_hp=85,
        proactive_sp_threshold=10,
        engine=engine,
    )
    by_slot2 = {a["slot_idx"]: a for a in plan_sp["actions"]}
    assert by_slot2[2]["action"] == "use_sp_ego"


def test_read_slot_vitals_bgr_and_classify_slot_sins() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    # _SLOT_X_1440[0] == 730: bot_hex y=1120..1170, top_hex y=1005..1055, x=705..755
    frame[1120:1170, 705:755] = (20, 95, 220)   # BGR orange-red -> RGB (220, 95, 20) Lust
    frame[1005:1055, 705:755] = (225, 135, 30)  # BGR blue -> RGB (30, 135, 225) Gloom

    engine = ExpertEngine()
    bot_sin, top_sin, top_active = classify_slot_sins_bgr(frame, 0, scale=1.0, engine=engine)
    assert bot_sin == "lust"
    assert top_sin == "gloom"
    assert top_active is False

    # Synthetic OCR mapping based on horizontal ROI center: HP ~688, SP ~762 for slot 0
    seen_crops: list[tuple[int, int]] = []

    def fake_ocr(crop: np.ndarray) -> SimpleNamespace:
        seen_crops.append(crop.shape[:2])
        if len(seen_crops) == 1:
            return SimpleNamespace(txts=["24"], boxes=[[0, 0]])
        return SimpleNamespace(txts=["-12"], boxes=[[0, 0]])

    hp, sp = read_slot_vitals_bgr(frame, 0, scale=1.0, ocr_fn=fake_ocr)
    assert hp == 24
    assert sp == -12


def test_detect_ego_wheel_card_target_prefers_keywords() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    # 触发 3 卡轮盘分支 (far_right_probe mean > 38.0)
    frame[int(0.20 * 1440) : int(0.42 * 1440), int(0.72 * 2560) : int(0.80 * 2560)] = (80, 80, 80)
    # 在三张卡各自 name_crop (y=0.35h..0.47h -> 504..677) 的底缘中心写入唯一 B 通道标记
    for frac, tag in ((0.285, 10), (0.500, 20), (0.715, 30)):
        cx = int(round(frac * 2560))
        frame[630:665, cx - 20 : cx + 20] = (tag, 0, 0)

    def fake_ocr(crop: np.ndarray) -> SimpleNamespace:
        if crop.shape[1] > 1000:
            return SimpleNamespace(txts=["更多信息 0% 侵蚀"], boxes=[[0, 0]])
        tag = int(crop[-15, crop.shape[1] // 2, 0])
        if tag == 10:
            txt = "WAW 凶弹"
        elif tag == 20:
            txt = "HE 提灯·流体袋"
        elif tag == 30:
            txt = "ZAYIN 表象放射器"
        else:
            txt = "0% 侵蚀"
        return SimpleNamespace(txts=[txt], boxes=[[0, 0]])

    heal_target = detect_ego_wheel_card_target(
        frame,
        ocr_fn=fake_ocr,
        preferred_keywords=("提灯", "低泣"),
    )
    assert heal_target == (int(round(0.500 * 2560)), int(round(0.292 * 1440)))

    sp_target = detect_ego_wheel_card_target(
        frame,
        ocr_fn=fake_ocr,
        preferred_keywords=("表象放射器", "太虚幻境"),
    )
    assert sp_target == (int(round(0.715 * 2560)), int(round(0.292 * 1440)))

    # Strict preferred match returns None instead of casting a random E.G.O
    miss_target = detect_ego_wheel_card_target(
        frame,
        ocr_fn=fake_ocr,
        preferred_keywords=("不存在的治疗",),
        require_preferred_match=True,
    )
    assert miss_target is None


def test_classify_column_ribbon_fixes_juedui_and_no_raw_red_false_positive() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    col_cx = 1206.5
    ribbon_cx = int(round(col_cx + 56.0))
    # Paint raw red/crimson pixels (e.g., Wrath skill behind ribbon) at bottom ribbon y=1189
    frame[1170:1208, ribbon_cx - 45 : ribbon_cx + 45] = (15, 25, 220)

    assert classify_column_ribbon_bgr(frame, col_cx, 1.0, ocr_fn=lambda _c: "绝对优势") == "favorable"
    assert classify_column_ribbon_bgr(frame, col_cx, 1.0, ocr_fn=lambda _c: "") == "favorable"
    assert classify_column_ribbon_bgr(frame, col_cx, 1.0, ocr_fn=lambda _c: "劣势") == "劣势"
    assert classify_column_ribbon_bgr(frame, col_cx, 1.0, ocr_fn=lambda _c: "绝对劣势") == "绝对劣势"


def test_detect_battle_columns_and_read_vitals() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    # Place 6 portraits at even-column lattice centers + 1 extra slot on column index 3 (portrait 2 owns col 2 & 3)
    pitch = 162.125
    base = 1206.5
    # Test odd/even lattice: place 4 portraits at k+0.5 offsets (-1.5, -0.5, +1.5, +2.5) and 1 extra non-portrait at +0.5
    portrait_cxs = [base + off * pitch for off in (-1.5, -0.5, 1.5, 2.5)]
    extra_cx = base + 0.5 * pitch

    for cx in portrait_cxs:
        sp_cx = int(round(cx + 42.0))
        frame[1365:1405, sp_cx - 18 : sp_cx + 18] = (210, 120, 30)  # blue SP badge BGR
        hx1, hx2 = int(round(cx - 40)), int(round(cx + 40))
        frame[1260:1340, hx1:hx2] = (180, 180, 180)
        frame[1280:1320, hx1 + 10 : hx2 - 10] = (40, 40, 40)

    # Extra slot at +0.5 has no blue SP circle, but has skill hex + hex variance
    ex1, ex2 = int(round(extra_cx - 35)), int(round(extra_cx + 35))
    frame[1120:1175, ex1:ex2] = (120, 90, 40)
    frame[1260:1340, ex1:ex2] = (170, 170, 170)
    frame[1280:1320, ex1 + 10 : ex2 - 10] = (35, 35, 35)

    cols = detect_battle_columns_bgr(frame, scale=1.0)
    assert len(cols) == 5
    assert [c["is_portrait"] for c in cols] == [True, True, False, True, True]
    # Non-portrait column inherits previous portrait's owner_portrait_cx
    assert cols[2]["owner_portrait_cx"] == cols[1]["cx"]

    # Non-portrait column returns (None, None) without OCR
    assert read_column_vitals_bgr(frame, cols[2], scale=1.0, ocr_fn=lambda _c: "200") == (None, None)
    # Portrait column reads HP and SP
    calls = {"n": 0}

    def fake_ocr(_c: np.ndarray) -> SimpleNamespace:
        calls["n"] += 1
        return SimpleNamespace(txts=["185" if calls["n"] == 1 else "45"], boxes=[[0, 0]])

    assert read_column_vitals_bgr(frame, cols[1], scale=1.0, ocr_fn=fake_ocr) == (185, 45)


def test_plan_focused_redirection_uses_rust_solver() -> None:
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    # Paint red-coin hazard in enemy band slot 0 (x=700..850, y=150..290) in BGR -> bright red
    frame[150:290, 700:850] = (18, 22, 235)
    slots = [
        _slot(0, hp=280, sp=35, clash_outcome="favored", can_defense=True),
        _slot(1, hp=260, sp=40, clash_outcome="favored", can_defense=True),
    ]
    engine = ExpertEngine()
    assignments = plan_focused_redirection(frame, slots, scale=1.0, engine=engine)
    assert len(assignments) == 2
    assert any(a["target_enemy_slot"] == 0 for a in assignments)


def test_closed_loop_telemetry_and_auto_tuner(tmp_path: Path) -> None:
    mem_path = tmp_path / "learned_memory.json"
    telemetry_path = tmp_path / "telemetry" / "battle_telemetry.jsonl"
    watchdog = SelfAuditWatchdog(hard_mode=True, memory_path=mem_path, anomalies_dir=tmp_path / "anomalies")

    # Initial threshold 55 -> casualty on floor 9 without proactive heal should raise threshold (+15)
    # Floor 10 or lower casualties clamp at MIN_AUTO_ESCALATION_FLOOR (11) so F1-F10 stay on fast brainless P
    rec1 = {
        "floor": 9,
        "pack": "极度凶险测试",
        "archetype": "bleed",
        "casualties": 1,
        "proactive_heals": 0,
        "ego_overrides": 2,
        "min_hp_seen": 28,
        "elapsed_sec": 34.5,
        "outcome": "casualty",
    }
    watchdog.record_battle_telemetry(rec1, telemetry_path=telemetry_path)
    notes = watchdog.learn_from_battle_telemetry(rec1)
    assert "proactive_heal_hp_threshold:55->70" in notes
    assert not any("combat_escalation_floor" in n for n in notes)

    # Analyze JSONL log
    rec2 = {
        "floor": 10,
        "casualties": 0,
        "proactive_heals": 2,
        "proactive_sp_egos": 1,
        "resonance_toggles": 3,
        "focused_redirects": 1,
        "elapsed_sec": 51.0,
        "outcome": "victory",
    }
    watchdog.record_battle_telemetry(rec2, telemetry_path=telemetry_path)
    summary = watchdog.analyze_telemetry_log(telemetry_path)
    assert summary["total_battles"] == 2
    assert summary["total_casualties"] == 1
    assert summary["total_proactive_heals"] == 2
    assert summary["total_focused_redirects"] == 1
    assert summary["worst_floor"] == 9

    # Advisor reads escalation cap (11 default, clamped to >=11) & persists telemetry cleanly
    advisor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=mem_path)
    assert advisor.get_combat_escalation_floor() == 11
    advisor_normal = MirrorExpertAdvisor(archetype="bleed", hard_mode=False, memory_path=mem_path)
    assert advisor_normal.get_combat_escalation_floor() == 11
    assert advisor.get_tactical_params()["proactive_heal_hp_threshold"] == 70

    advisor.on_battle_finished(floor=8, pre_alive=6, post_alive=6, elapsed_sec=22.0, async_coach=False)
    lines = [json.loads(line) for line in telemetry_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 3
    assert lines[-1]["floor"] == 8
    assert lines[-1]["outcome"] == "victory"


def test_count_alive_sinners_supports_grayscale() -> None:
    h, w = 1440, 2560
    gray = np.full((h, w), 10, dtype=np.uint8)
    y1, y2 = int(h * 0.855), int(h * 0.925)
    x_start, x_end = int(w * 0.145), int(w * 0.855)
    slot_w = (x_end - x_start) // 12
    for idx in range(12):
        sx1 = x_start + idx * slot_w
        sx2 = x_start + (idx + 1) * slot_w
        if idx == 6:
            # Dead/greyed slot
            gray[y1:y2, sx1:sx2] = 32
        else:
            gray[y1:y2, sx1:sx2] = 90
            gray[y1 + 5 : y2 - 5, sx1 + slot_w // 4 : sx2 - slot_w // 4] = 165

    assert count_alive_sinners_from_bar(gray) == 11
    dark = np.full((h, w), 8, dtype=np.uint8)
    assert count_alive_sinners_from_bar(dark) is None


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("case", ["ok", "weak", "wrong card", "no suffix", "duplicate", "incomplete"])
def test_rouge_formation_needs_exact_titles_in_their_own_cards(monkeypatch, height, case):
    from PIL import Image

    import module.expert.extreme_battle as eb

    pixels = np.zeros((1440, 2560), np.uint8)
    rng = np.random.default_rng(1234)
    pixels[1289:1355] = rng.integers(0, 256, (66, 2560), dtype=np.uint8)
    image = Image.fromarray(pixels).resize((height*16//9, height))
    rows = [("红派 裁缝之王", 600, 1026), ("红派精品店", 884, 1026), ("红派赤红之神", 1394, 1026),
            ("红派 B2F 线团", 1922, 994), ("之巢", 1988, 1026), ("蜘蛛巢", 1180, 993)]
    expected = {7, 8, 10, 12}
    if case == "weak":
        expected.remove(7)
    elif case == "wrong card":
        rows[1] = ("红派精品店", 1180, 1026)
        expected.remove(8)
    elif case == "no suffix":
        rows.pop(4)
        expected.remove(12)
    elif case == "duplicate":
        rows.append(rows[2])
        expected.remove(10)
    scale = height / 1440
    centers = np.array([(x, y) for _, x, y in rows]) * scale - [round(450*scale), round(925*scale)]
    result = SimpleNamespace(txts=[t for t, _, _ in rows], scores=[.99]*len(rows),
                             boxes=None if case == "incomplete" else np.repeat(centers[:, None, :], 4, axis=1))
    if case == "weak":
        result.scores[0] = .7
    monkeypatch.setattr(eb.ocr, "run", lambda _: result)
    roster = eb.read_rouge_formation(image)
    if case == "incomplete":
        assert roster is None
        return
    refs, confirmed = roster
    assert confirmed == expected and len(refs) == 12
    assert eb._rouge_positions(roster, {720: refs[10], 1044: refs[4], 1693: refs[7]}) == {
        x for x, slot in [(720, 10), (1693, 7)] if slot in expected}
    assert not eb._rouge_positions(roster, {720: refs[10], 882: refs[10]})
    assert not eb._rouge_positions(None, {1044: refs[4]})


@pytest.mark.parametrize("roster_known", [True, False])
def test_extreme_planner_receives_rouge_by_face_even_after_a_swap(monkeypatch, roster_known):
    import module.expert.extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), np.uint8)
    centers = [720, 882, 1044, 1206, 1369, 1531, 1693]
    columns = [dict(col_idx=i, cx=x, owner_portrait_cx=x, ribbon_x=x+40, is_portrait=True)
               for i, x in enumerate(centers)]
    rng = np.random.default_rng(20)
    frame[1280:1356] = rng.integers(0, 256, (76, 2560, 3), dtype=np.uint8)
    samples = eb._portrait_samples(frame, columns)
    refs = dict(zip([10, 12, 4, 7, 3, 11, 8], samples.values()))
    advisor = SimpleNamespace(rouge_formation=(refs, {7, 8, 10, 12}) if roster_known else None,
                              on_extreme_battle_finished=lambda **kw: None)
    plans = []

    def plan(slots, **kw):
        plans.append([s["slot_idx"] for s in slots if s["is_rouge_drain"]])
        if len(plans) == 1:
            a, b = frame[1280:1356, 680:760], frame[1280:1356, 1004:1084]
            a[:], b[:] = b.copy(), a.copy()
        return {"actions": []}

    phases = iter(["select", "select", "victory"])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/1", str(len(plans)+1)))
    monkeypatch.setattr(eb, "_click_winrate_and_start", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda *a, **kw: True)
    monkeypatch.setattr(eb, "auto", SimpleNamespace(input_handler=SimpleNamespace(key_press=lambda _: None)))
    monkeypatch.setattr(eb.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *_: columns)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "优势")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_: (200, 45))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *a, **kw: ("lust", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *_: False)
    monkeypatch.setattr(eb, "plan_post_p_board", plan)
    eb.run_extreme_battle(13, advisor=advisor, config=eb.ExtremeBattleConfig(enable_focused_redirect=False))
    assert plans == ([[0, 1, 3, 6], [1, 2, 3, 6]] if roster_known else [[], []])


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("healer", [5, 6])
def test_extreme_battle_proactive_heal_probes_seven_and_remembers_healer(monkeypatch, swap, healer) -> None:
    """Extreme tier probes up to 7 unique portrait slots and remembers last_heal_portrait_x on retry."""
    import module.expert.extreme_battle as eb

    cols = [
        {
            "col_idx": i,
            "cx": 600.0 + i * 186.0,
            "ribbon_x": 656.0 + i * 186.0,
            "hp_cx": 560.0 + i * 186.0,
            "sp_cx": 635.0 + i * 186.0,
            "is_portrait": True,
            "owner_portrait_cx": 600.0 + i * 186.0,
        }
        for i in range(7)
    ]
    healer_cx = cols[healer]["owner_portrait_cx"]

    frame = np.full((1440, 2560, 3), 20, dtype=np.uint8)
    frame[1280:1355] = np.random.default_rng(58).integers(0, 256, (75, 2560, 3), dtype=np.uint8)
    moved_cx = cols[1]["cx"]
    turn_idx = {"n": 0}
    phases = iter(
        [
            "select",
            "animating",
            "select",
            "animating",
            "select",
            "animating",
            "select",
            "victory",
        ]
    )

    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=2: frame)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda _fr, _sc: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda _fr, _sc: ("1/1", "1"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda _fr, _sc: list(cols))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda _fr, col, _sc: (40 if col["col_idx"] == 0 else 250, 45))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *_a, **_kw: ("lust", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *_a, **_kw: False)
    monkeypatch.setattr(
        eb,
        "plan_post_p_board",
        lambda slots, **kw: {
            "actions": [
                {"slot_idx": 0, "action": "use_heal_ego" if slots[0].get("has_heal_ego") else "keep", "target_row": 0}
            ]
        },
    )
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)
    monkeypatch.setattr(eb.auto, "find_element", lambda *_a, **_kw: False)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *_a, **_kw: True)

    probed_history: list[float] = []

    def fake_equip(slot_x, *_a, **_kw) -> bool:
        probed_history.append(float(slot_x))
        target = moved_cx if swap and turn_idx["n"] else healer_cx
        if abs(float(slot_x) - target) < 1e-6:
            if swap and turn_idx["n"] == 0:
                x, y = int(healer_cx), int(moved_cx)
                a, b = frame[1280:1355, x-40:x+40], frame[1280:1355, y-40:y+40]
                a[:], b[:] = b.copy(), a.copy()
            turn_idx["n"] += 1
            return True
        return False

    monkeypatch.setattr(eb, "_equip_ego_on_slot", fake_equip)

    summary = eb.run_extreme_battle(
        floor=8,
        advisor=None,
        config=eb.ExtremeBattleConfig(max_turns=4, combat_tier="extreme", proactive_heal_hp=75),
    )
    # On turn 3 the healer should be found immediately, even after moving.
    assert summary.proactive_heals == 2
    assert probed_history == [c["cx"] for c in cols[:healer + 1]] + [moved_cx if swap else healer_cx]


@pytest.mark.parametrize("scenario", ["injured", "unknown", "defend_first", "defend_last", "toggle_first", "toggle_last"])
def test_heal_probe_distinguishes_caster_from_injured_and_respects_defense(monkeypatch, scenario):
    import module.expert.extreme_battle as eb

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    # The first portrait gets the planner's heal action. The middle column
    # is another action of that same sinner. Only the last portrait is hurt.
    cols = [
        {"col_idx": i, "cx": x, "owner_portrait_cx": x if i != 1 else 720.0,
         "is_portrait": i != 1, "ribbon_x": x + 55, "hp_cx": x - 40, "sp_cx": x + 40}
        for i, x in enumerate([720.0, 882.0, 1044.0])
    ]
    defending = scenario.startswith("defend")
    actions = [{"slot_idx": 0, "action": "use_heal_ego"}]
    if defending:
        actions.insert(int(scenario == "defend_last"), {"slot_idx": 2, "action": "use_defense"})
    toggling = scenario.startswith("toggle")
    if toggling:
        actions.insert(int(scenario == "toggle_last"), {"slot_idx": 2, "action": "toggle_row", "target_row": 1})
    phases = iter(["select", "victory"])
    probes, clicks = [], []

    def equip(x, *args, preferred_keywords, **kwargs):
        probes.append((x, preferred_keywords))
        return (toggling and x == 1044.0 and "液囊" in preferred_keywords) or "提灯" in preferred_keywords

    monkeypatch.setattr(eb.cfg, "set_win_size", 1440)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *a, **kw: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/1", "2"))
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda *a: cols)
    monkeypatch.setattr(eb, "_rouge_positions", lambda *a: {1044.0})
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *a, **kw: "优势")
    hp = [318, None, None if scenario == "unknown" else 40]
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda f, col, sc: (hp[col["col_idx"]], 45))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *a, **kw: ("lust", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *a: False)
    monkeypatch.setattr(eb, "plan_post_p_board", lambda *a, **kw: {"actions": actions})
    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: None)
    monkeypatch.setattr(eb, "_submit_battle_turn", lambda *a, **kw: True)
    monkeypatch.setattr(eb.time, "sleep", lambda s: None)
    monkeypatch.setattr(eb, "auto", SimpleNamespace(
        input_handler=SimpleNamespace(key_press=lambda *a, **kw: None),
        find_element=lambda *a, **kw: False, mouse_click=lambda x, y: clicks.append((x, y))))
    result = eb.run_extreme_battle(
        floor=13, config=eb.ExtremeBattleConfig(max_turns=1, combat_tier="extreme", enable_resonance_toggle=True))
    expected = [(720.0, eb._TEAM_HEAL_EGO_KEYWORDS)]
    if not defending:
        expected.append((1044.0, eb._TEAM_HEAL_EGO_KEYWORDS if scenario == "unknown" else eb._HEAL_EGO_KEYWORDS))
    assert probes == expected
    assert result.proactive_heals == int(scenario == "injured" or toggling)
    assert [xy for xy in clicks if xy[0] == 1044] == ([(1044, eb._SLOT_PORTRAIT_Y_1440)] if defending else [])


def test_hard_floor8_pack_refresh_line_ban_and_rose_event(tmp_path: Path) -> None:
    from module.expert.mirror_advisor import MirrorExpertAdvisor

    advisor = MirrorExpertAdvisor(
        archetype="bleed",
        hard_mode=True,
        memory_path=tmp_path / "learned_memory.json",
    )

    # 8层 含「时间杀人」时不浪费唯一刷新
    choice_tkt = advisor.choose_theme_pack(
        floor=8,
        hard_mode=True,
        pack_names=["暴食", "时间杀人", "破竹"],
        legacy_weights=[-3, -5, -5],
        refreshes_left=1,
        preferred_threshold=0,
    )
    assert choice_tkt == (1, False)

    # 8层 全高危含「2号线」必须触发刷新且尽量避开号线
    choice_line = advisor.choose_theme_pack(
        floor=8,
        hard_mode=True,
        pack_names=["2号线", "盛火", "4号线"],
        legacy_weights=[-5, -5, -5],
        refreshes_left=1,
        preferred_threshold=0,
    )
    assert choice_line is not None and choice_line[1] is True

    choice_avoid_line = advisor.choose_theme_pack(
        floor=8,
        hard_mode=True,
        pack_names=["2号线", "地震", "盛火"],
        legacy_weights=[-5, -5, -5],
        refreshes_left=0,
        preferred_threshold=0,
    )
    assert choice_avoid_line == (1, False)

    # 玫瑰告示牌事件「拒绝」vs「C 接受」优先选择接受提议
    ev_idx = advisor.choose_event_option(
        floor=8,
        options=[
            {"index": 0, "text": "拒绝", "is_unknown": False},
            {"index": 1, "text": "C 接受", "is_unknown": False},
        ],
    )
    assert ev_idx == 1


def test_dismiss_battle_defeat_modal_ocr_fallback(monkeypatch) -> None:
    from PIL import Image

    import tasks.base.back_init_menu as bim

    clicks: list[tuple[int, int]] = []
    monkeypatch.setattr(
        bim,
        "auto",
        SimpleNamespace(
            screenshot=Image.new("RGB", (2560, 1440), (0, 0, 0)),
            take_screenshot=lambda: bim.auto.screenshot,
            find_element=lambda *_a, **_kw: None,
            mouse_click=lambda x, y: clicks.append((int(x), int(y))),
            click_element=lambda *_a, **_kw: False,
            sleep=lambda _s: None,
        ),
    )
    monkeypatch.setattr(
        bim.ocr,
        "run",
        lambda _arr: SimpleNamespace(
            txts=np.array(["前往关卡入场界面", "重试关卡", "参加战斗的全体罪人已经死亡。", "接受结果并前往关卡入场界面", "确认"]),
            scores=np.ones(5),
            boxes=np.array(
                [
                    [[1300, 470], [1510, 470], [1510, 500], [1300, 500]],
                    [[1288, 650], [1388, 650], [1388, 684], [1288, 684]],
                    [[750, 760], [1080, 760], [1080, 796], [750, 796]],
                    [[1320, 836], [1650, 836], [1650, 866], [1320, 866]],
                    [[1290, 1036], [1370, 1036], [1370, 1070], [1290, 1070]],
                ]
            ),
        ),
    )

    assert bim.dismiss_battle_defeat_modal() is True
    assert clicks == [(1338, 667), (1330, 1053)]


@pytest.mark.parametrize("issue", ["single_word", "missing_retry", "missing_confirm", "duplicate", "paid",
                                   "moved", "weak", "stale", "no_boxes", "no_scores", "other_screen"])
def test_retry_modal_never_guesses_controls_or_confirms_a_changed_prompt(monkeypatch, issue):
    import tasks.base.back_init_menu as bim

    clicks = []
    frame = np.zeros((1440, 2560, 3), np.uint8)

    def read(_):
        text = ["前往关卡入场界面", "重试关卡", "参加战斗的全体罪人已经死亡。", "确认"]
        if issue == "single_word":
            text[2] = "全体罪人受到治疗"
        if issue == "missing_retry":
            text[1] = "重试"
        if issue == "missing_confirm":
            text[-1] = "继续"
        if issue == "duplicate":
            text.append("确认")
        if issue == "paid" or (issue == "stale" and clicks):
            text.append("消耗狂气")
        if issue == "other_screen":
            text.append("战斗胜利")
        boxes = np.array([[[1300, y]]*4 for y in (460, 666, 785, 1050, 1100)])[:len(text)]
        if issue == "moved":
            boxes[1, :, 1] = 270
        return SimpleNamespace(txts=text, boxes=None if issue == "no_boxes" else boxes,
                               scores=None if issue == "no_scores" else [.8 if issue == "weak" else .99]*len(text))

    monkeypatch.setattr(bim.ocr, "run", read)
    monkeypatch.setattr(bim, "auto", SimpleNamespace(screenshot=frame, take_screenshot=lambda: frame,
                        find_element=lambda *a, **kw: None, mouse_click=lambda *pt: clicks.append(pt), sleep=lambda _: None))
    assert not bim.dismiss_battle_defeat_modal()
    assert clicks == ([(1300, 666)] if issue == "stale" else [])


def test_railway_checks_current_boss_and_forgets_previous_wave(monkeypatch) -> None:
    import module.expert.extreme_battle as eb

    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    observed = iter(["悲泣蟾蜍", "2号线 玫瑰猎手", "WAW 玫瑰 告示牌", "", "悲泣蟾蜍", "Sign of Roses"])
    monkeypatch.setattr(eb, "_default_ocr_text", lambda crop: next(observed))
    sign = eb._RoseSign(railway=True)
    assert sign.observe(frame, "1/4") == (False, False)
    assert sign.observe(frame, "1/4") == (False, False)
    assert sign.observe(frame, "2/4") == (True, True)
    assert sign.observe(frame, "2/4") == (True, False)
    assert sign.observe(frame, "") == (False, False)
    assert sign.observe(frame, "3/4") == (False, False)
    assert sign.observe(frame, "4/4") == (True, True)
    assert not list(observed)


def test_railway_late_sign_gets_a_second_chance_without_scanning_every_turn(monkeypatch) -> None:
    import module.expert.extreme_battle as eb

    frame = np.zeros((72, 128, 3), dtype=np.uint8)
    observed = iter(["", "2号线", "玫瑰告示牌"])
    monkeypatch.setattr(eb, "_default_ocr_text", lambda crop: next(observed))
    sign = eb._RoseSign(railway=True)
    assert [sign.observe(frame, "1/4") for _ in range(3)] == [(False, False)] * 3
    assert sign.observe(frame, "1/4") == (True, True)


def test_extreme_battle_rose_aoe_overdrive_and_col_fallback_probe(monkeypatch) -> None:
    import module.expert.extreme_battle as eb

    # col #2 (972.0) 故意设为 is_portrait=False, owner_portrait_cx=786.0，验证 cx>=90 兜底探测能捞回浮士德水袋
    cols = [
        {"col_idx": 0, "cx": 600.0, "ribbon_x": 656.0, "hp_cx": 560.0, "sp_cx": 635.0, "is_portrait": True, "owner_portrait_cx": 600.0},
        {"col_idx": 1, "cx": 786.0, "ribbon_x": 842.0, "hp_cx": 746.0, "sp_cx": 821.0, "is_portrait": True, "owner_portrait_cx": 786.0},
        {"col_idx": 2, "cx": 972.0, "ribbon_x": 1028.0, "hp_cx": 932.0, "sp_cx": 1007.0, "is_portrait": False, "owner_portrait_cx": 786.0},
        {"col_idx": 3, "cx": 1158.0, "ribbon_x": 1214.0, "hp_cx": 1118.0, "sp_cx": 1193.0, "is_portrait": True, "owner_portrait_cx": 1158.0},
        {"col_idx": 4, "cx": 1344.0, "ribbon_x": 1400.0, "hp_cx": 1304.0, "sp_cx": 1379.0, "is_portrait": True, "owner_portrait_cx": 1344.0},
    ]
    frame = np.full((1440, 2560, 3), 20, dtype=np.uint8)
    phases = iter(["select", "victory"])

    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=2: frame)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda _fr, _sc: next(phases, "victory"))
    monkeypatch.setattr(eb, "_read_wave_turn", lambda _fr, _sc: ("1/1", "1"))
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *_a, **_kw: "WAW-06 玫瑰告示牌")
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", lambda _fr, _sc: list(cols))
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", lambda *_a, **_kw: "favorable")
    monkeypatch.setattr(eb, "read_column_vitals_bgr", lambda *_a, **_kw: (220, 45))
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *_a, **_kw: ("lust", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *_a, **_kw: False)
    monkeypatch.setattr(eb, "plan_post_p_board", lambda slots, **kw: {"actions": []})
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)
    monkeypatch.setattr(eb.auto, "find_element", lambda *_a, **_kw: False)
    monkeypatch.setattr(eb.auto.input_handler, "key_press", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb.auto, "mouse_click", lambda *_a, **_kw: True)

    calls: list[tuple[float, tuple[str, ...]]] = []

    def fake_equip(slot_x, _scale, _cfg, preferred_keywords=(), require_preferred_match=False) -> bool:
        calls.append((float(slot_x), tuple(preferred_keywords)))
        if "液囊" in preferred_keywords and "第四根火柴" not in preferred_keywords:
            return abs(float(slot_x) - 972.0) < 1e-6
        if "第四根火柴" in preferred_keywords:
            return abs(float(slot_x) - 600.0) < 1e-6 or abs(float(slot_x) - 1158.0) < 1e-6
        return False

    monkeypatch.setattr(eb, "_equip_ego_on_slot", fake_equip)

    advisor = SimpleNamespace(current_pack_name="2号线", archetype="bleed")
    summary = eb.run_extreme_battle(
        floor=8,
        advisor=advisor,
        config=eb.ExtremeBattleConfig(max_turns=2, combat_tier="extreme", enable_focused_redirect=False),
    )

    assert summary.proactive_heals == 1
    assert summary.ego_overrides == 2
    assert any(abs(sx - 972.0) < 1e-6 for sx, _ in calls)
    assert len(summary.turn_logs[0]["ego_equipped"]) == 3

    # A railway title alone previously spent the same three actions on the toad.
    calls.clear()
    phases = iter(["select", "victory"])
    monkeypatch.setattr(eb, "_read_wave_turn", lambda _fr, _sc: ("1/4", "1"))
    monkeypatch.setattr(eb, "_default_ocr_text", lambda *_a, **_kw: "ZAYIN 悲泣蟾蜍")
    ordinary = eb.run_extreme_battle(
        floor=13,
        advisor=advisor,
        config=eb.ExtremeBattleConfig(max_turns=2, combat_tier="extreme", enable_focused_redirect=False),
    )
    assert ordinary.turns == 1 and not ordinary.turn_logs[0]["ego_equipped"]
    assert not calls


# ============================================================================
# 敌方/角色详情检查抽屉（battle_detail_drawer）检测与 ESC 自动关闭
# ============================================================================

from module.expert import extreme_battle as eb  # noqa: E402
from module.expert import screen_state as screen_state_mod  # noqa: E402

_F10_BOSS_DRAWER_TOKENS = [
    "观察等级V",
    "TETH",
    "绅士精灵",
    "-03",
    "浏览图鉴",
    "F-01-11-12",
    "95",
    "LV",
    "体力",
    "8000/13865",
    "总览",
    "技能",
    "被动技能",
]


def test_has_battle_detail_drawer_markers_positive_and_negative() -> None:
    """确定性标记规则：异想体/罪人/英文抽屉命中；普通战斗、暂停、商店、事件、奖励、结算、赠礼、卡包不命中。"""
    # 正例：F10 异想体 Boss 抽屉（实测 OCR tokens）
    assert screen_state_mod.has_battle_detail_drawer_markers(_F10_BOSS_DRAWER_TOKENS) is True
    # 正例：罪人/人形敌人抽屉（无 浏览图鉴，靠 被动技能+总览 共现）
    assert screen_state_mod.has_battle_detail_drawer_markers(["总览", "技能", "被动技能"]) is True
    # 正例：英文客户端
    assert screen_state_mod.has_battle_detail_drawer_markers(["Observation Level V", "Overview", "Passives"]) is True
    # 负例：普通选牌战斗 HUD
    assert screen_state_mod.has_battle_detail_drawer_markers(["胜率", "优势", "WAVE 1/2", "放弃", "回合"]) is False
    # 负例：暂停弹窗（迷宫进度）
    assert screen_state_mod.has_battle_detail_drawer_markers(["迷宫进度", "继续", "放弃"]) is False
    # 负例：商店
    assert screen_state_mod.has_battle_detail_drawer_markers(["商店", "强化", "合成", "刷新"]) is False
    # 负例：事件判定
    assert screen_state_mod.has_battle_detail_drawer_markers(["异想体事件", "进行判定", "通过"]) is False
    # 负例：奖励卡 / 结算 / E.G.O 赠礼 / 主题卡包
    assert screen_state_mod.has_battle_detail_drawer_markers(["获得奖励", "确认"]) is False
    assert screen_state_mod.has_battle_detail_drawer_markers(["战斗胜利", "参加战斗的全体罪人", "接受结果"]) is False
    assert screen_state_mod.has_battle_detail_drawer_markers(["选择 E.G.O", "确认选择"]) is False
    assert screen_state_mod.has_battle_detail_drawer_markers(["主题卡包", "选择", "经费"]) is False
    # 负例：空输入
    assert screen_state_mod.has_battle_detail_drawer_markers([]) is False
    assert screen_state_mod.has_battle_detail_drawer_markers(["", "  "]) is False


def test_detect_battle_detail_drawer_bgr_roi_and_empty_frames() -> None:
    """抽屉检测：None/空帧直接 False；2560x1440 帧按 8%..48% x 1%..46% ROI 裁剪后 OCR 命中。"""
    assert screen_state_mod.detect_battle_detail_drawer_bgr(None) == (False, [])
    assert screen_state_mod.detect_battle_detail_drawer_bgr(np.zeros((0, 0, 3), dtype=np.uint8)) == (False, [])

    captured: list[tuple[int, ...]] = []

    def fake_ocr(crop: np.ndarray) -> list[str]:
        captured.append(tuple(crop.shape))
        return list(_F10_BOSS_DRAWER_TOKENS)

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    matched, texts = screen_state_mod.detect_battle_detail_drawer_bgr(frame, ocr_fn=fake_ocr)
    assert matched is True
    assert texts == _F10_BOSS_DRAWER_TOKENS
    # ROI: y 115..691 (576px), x 25..1177 (1152px)
    assert captured == [(576, 1152, 3)]

    # OCR 无命中文本 -> False
    empty_frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    matched2, texts2 = screen_state_mod.detect_battle_detail_drawer_bgr(empty_frame, ocr_fn=lambda _c: [])
    assert matched2 is False
    assert texts2 == []


@pytest.mark.parametrize("scale", [1, .75, .5])
@pytest.mark.parametrize("case", ["ok", "gray", "dim", "shift", "duplicate", "no stats", "no points", "no tabs"])
def test_right_sinner_drawer_needs_both_anchored_regions(monkeypatch, scale, case):
    frame = np.zeros((round(1440 * scale), round(2560 * scale), 3), dtype=np.uint8)
    tabs = [("总览", 1432), ("技能", 1670), ("E.G.O", 1907), ("理智值", 2144)]
    for _, x in tabs:
        frame[round(508 * scale):round(556 * scale), round((x-90)*scale):round((x+90)*scale)] = 22
        frame[round(508 * scale):round(556 * scale), round((x-10)*scale):round((x+10)*scale)] = 95 if case == "dim" else 209
    if case == "gray":
        frame = frame[:, :, 0]
    calls = []

    def read(roi, **kw):
        calls.append(roi.shape)
        if len(calls) == 1:
            return ["11"], [(40, 80)]
        if len(calls) == 2:
            tokens = [name for name, _ in tabs]
            points = [(round((x - 1290) * scale), round(88 * scale)) for _, x in tabs]
            if case == "shift":
                points[0], points[1] = points[1], points[0]
            if case == "duplicate":
                tokens.append(tokens[-1])
                points.append(points[-1])
            if case == "no tabs":
                tokens[1] = "确认"
            return tokens, [] if case == "no points" else points
        return (["能力值", "伤害" if case == "no stats" else "抗性信息"],
                [(round(x * scale), round(68 * scale)) for x in (133, 682)])

    monkeypatch.setattr(screen_state_mod, "_safe_ocr", read)
    matched, texts = screen_state_mod.detect_battle_detail_drawer_bgr(frame)
    assert matched is (case in ("ok", "gray"))
    assert ("抗性信息" in texts) is matched
    if case == "dim":
        assert len(calls) == 1


def test_classify_mirror_screen_returns_battle_detail_drawer(monkeypatch) -> None:
    """classify_mirror_screen 在其余场景全部排除后兜底识别 battle_detail_drawer，且绝不劫持其它场景。"""
    drawer_crop_shape = (576, 1152, 3)

    def shape_dispatch_ocr(crop: np.ndarray) -> list[str]:
        if tuple(crop.shape) == drawer_crop_shape:
            return list(_F10_BOSS_DRAWER_TOKENS)
        return []

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    state = screen_state_mod.classify_mirror_screen(frame, ocr_fn=shape_dispatch_ocr)
    assert state.scene == "battle_detail_drawer"
    assert state.confidence == 0.92
    assert state.reason == "battle_detail_drawer_ocr"
    assert "浏览图鉴" in state.ocr_tokens

    # 无抽屉标记时仍回落到 unknown（不劫持）
    state2 = screen_state_mod.classify_mirror_screen(frame, ocr_fn=lambda _c: [])
    assert state2.scene == "unknown"


def test_extreme_battle_wait_loop_recovers_from_detail_drawer(monkeypatch) -> None:
    """极难战斗等待循环：详情抽屉遮挡导致 phase 一直 loading 时，节流 ESC 关闭后恢复 select，不再超时。"""
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    keys: list[str] = []
    drawer_calls = {"n": 0}

    def fake_detect(_frame: np.ndarray | None, ocr_fn=None):
        drawer_calls["n"] += 1
        if drawer_calls["n"] == 1:
            return True, list(_F10_BOSS_DRAWER_TOKENS)
        return False, []

    phases = iter(["loading", "loading", "select"])
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=1: frame)
    monkeypatch.setattr(eb, "_detect_screen_phase", lambda *_a, **_kw: next(phases, "loading"))
    monkeypatch.setattr(screen_state_mod, "detect_battle_detail_drawer_bgr", fake_detect)
    monkeypatch.setattr(eb.auto, "input_handler", SimpleNamespace(key_press=lambda k, **_kw: keys.append(str(k))))
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)

    summary = eb.run_extreme_battle(
        floor=10,
        advisor=None,
        config=eb.ExtremeBattleConfig(max_turns=1, enable_focused_redirect=False, morositas_min_floor=99),
    )
    # 第一次抽屉检测命中 -> 发送 ESC；恢复后 phase=select 正常推进回合
    assert drawer_calls["n"] >= 1
    assert "escape" in keys
    assert summary.turns == 1
    assert summary.outcome != "timeout"


def test_equip_ego_on_slot_dismisses_detail_drawer_after_click(monkeypatch) -> None:
    """EGO 点击后若误中 Boss 本体弹出详情抽屉，_equip_ego_on_slot 只关闭抽屉，不把误点计作装填。"""
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    keys: list[str] = []
    drawer_calls = {"n": 0}

    def fake_detect(_frame: np.ndarray | None, ocr_fn=None):
        drawer_calls["n"] += 1
        if drawer_calls["n"] == 1:
            return True, list(_F10_BOSS_DRAWER_TOKENS)
        return False, []

    monkeypatch.setattr(eb, "_long_press_portrait", lambda *_a, **_kw: None)
    monkeypatch.setattr(eb.time, "sleep", lambda _s: None)
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries=1: frame)
    monkeypatch.setattr(eb, "_inspect_ego_wheel_once", lambda _fr, **_kw: ((1500, 900), True, "", []))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda _fr: (False, ""))
    monkeypatch.setattr(eb.auto, "mouse_click_settled", lambda x, y, **_kw: True)
    monkeypatch.setattr(eb.auto, "input_handler", SimpleNamespace(key_press=lambda k, **_kw: keys.append(str(k))))
    monkeypatch.setattr(screen_state_mod, "detect_battle_detail_drawer_bgr", fake_detect)

    res = eb._equip_ego_on_slot(
        900.0,
        1.0,
        eb.ExtremeBattleConfig(),
        preferred_keywords=("测试关键词",),
        require_preferred_match=False,
    )
    assert res is False
    assert drawer_calls["n"] >= 1
    assert "escape" in keys


def test_battle_fight_dismisses_detail_drawer_and_recovers(monkeypatch) -> None:
    """Battle.fight()：轮询命中详情抽屉时 ESC 关闭并重置 chance，随后正常退出，不死锁。"""
    import importlib

    battle_mod = importlib.import_module("tasks.battle.battle")
    Battle = battle_mod.Battle

    keys: list[str] = []
    drawer_calls = {"n": 0}

    def fake_detect(_frame: np.ndarray | None, ocr_fn=None):
        drawer_calls["n"] += 1
        return drawer_calls["n"] == 1, (list(_F10_BOSS_DRAWER_TOKENS) if drawer_calls["n"] == 1 else [])

    fake_auto = SimpleNamespace(
        screenshot=SimpleNamespace(convert=lambda _mode: np.zeros((1440, 2560, 3), dtype=np.uint8)),
        model="normal",
        input_handler=SimpleNamespace(key_press=lambda k, **_kw: keys.append(str(k))),
        take_screenshot=lambda: np.zeros((1440, 2560, 3), dtype=np.uint8),
        get_restore_time=lambda: None,
        find_element=lambda _path, *a, **kw: (1000.0, 1000.0)
        if _path == "mirror/road_in_mir/legend_assets.png" and fake_auto._legend_visible
        else None,
        click_element=lambda *_a, **_kw: False,
        mouse_click=lambda x, y, *a, **kw: None,
        mouse_click_blank=lambda *a, **kw: None,
        mouse_to_blank=lambda *a, **kw: None,
        find_language_text=lambda *_a, **_kw: False,
        key_press=lambda k: keys.append(str(k)),
    )
    fake_auto._legend_visible = False

    # 前 3 次轮询不出现 legend；抽屉关闭后第 4 次轮询 legend 出现 -> fight() 干净退出
    original_find = fake_auto.find_element

    def legend_after_recovery(_path, *a, **kw):
        if _path == "mirror/road_in_mir/legend_assets.png" and drawer_calls["n"] >= 1:
            return (1000.0, 1000.0)
        return original_find(_path, *a, **kw)

    fake_auto.find_element = legend_after_recovery

    monkeypatch.setattr(battle_mod, "auto", fake_auto)
    monkeypatch.setattr(battle_mod, "sleep", lambda _s: None)
    monkeypatch.setattr(battle_mod, "retry", lambda: True)
    monkeypatch.setattr(screen_state_mod, "detect_battle_detail_drawer_bgr", fake_detect)

    b = Battle(is_tool=True)
    b.INIT_CHANCE = 6
    res = b.fight(choice_event_handling=False)
    assert res is False
    assert "escape" in keys
    assert drawer_calls["n"] >= 1
