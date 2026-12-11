"""Unit and golden regression tests for Phase P1 (ScreenState) and P2 (Telemetry Benchmark)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from module.expert.screen_state import (
    ScreenState,
    classify_mirror_screen,
    dedup_card_anchors,
    detect_gift_cards_bgr,
    parse_selection_ratio,
)
from module.expert.telemetry_benchmark import (
    BaselineThresholds,
    BenchmarkMetrics,
    collect_benchmark_metrics,
    evaluate_vs_baseline,
    format_markdown_report,
)
from scripts.ops.capture_golden_frame import capture_golden_frame, generate_pytest_snippet

GOLDEN_DIR = Path(__file__).resolve().parent / "fixtures" / "golden"


# ============================================================================
# P1: Pure Helper Unit Tests
# ============================================================================


def test_dedup_card_anchors_horizontal_suppression_and_sorting() -> None:
    """dedup_card_anchors suppresses points within min_dx, preserves priority order, and sorts left-to-right."""
    # 4 distinct columns, each with duplicate/echo points
    points = [
        (815.0, 591.0),
        (820.0, 600.0),
        (286.0, 590.0),
        (290.0, 605.0),
        (1873.0, 592.0),
        (1344.0, 591.0),
        (1348.0, 580.0),
    ]
    anchors = dedup_card_anchors(points, min_dx=180.0)
    assert len(anchors) == 4
    # Returned points must be sorted strictly ascending by X
    xs = [pt[0] for pt in anchors]
    assert xs == sorted(xs)
    assert xs == [286, 815, 1344, 1873]

    # Edge cases
    assert dedup_card_anchors([]) == []
    assert dedup_card_anchors([(500.0, 300.0)]) == [(500, 300)]


@pytest.mark.parametrize(
    ("tokens", "expected"),
    [
        (["0/2"], (0, 2)),
        (["1/2"], (1, 2)),
        (["2/2"], (2, 2)),
        (["0/3"], (0, 3)),
        (["择/2"], (0, 2)),
        (["/2"], (0, 2)),
        (["/3"], (0, 3)),
        (["选择 0/2"], (0, 2)),
        (["已选择 1/3"], (1, 3)),
        (["7.5%", "选择", "0/2"], (0, 2)),
        (["伤害+10%", "择/2"], (0, 2)),
        (["随机文本", "无任何数字"], None),
        ([], None),
    ],
)
def test_parse_selection_ratio_various_patterns(tokens: list[str], expected: tuple[int, int] | None) -> None:
    """parse_selection_ratio parses standard and OCR-degraded ratio strings cleanly."""
    assert parse_selection_ratio(tokens) == expected


# ============================================================================
# P1: Real Golden Frame Visual Regression Tests
# ============================================================================


def test_golden_f8_boss_trial_gift_select() -> None:
    """F8 Boss post-battle 4-card gift screen classifies as ego_gift with 4 cards and 0/2 ratio."""
    fixture_path = GOLDEN_DIR / "f8_boss_trial_gift_select.jpg"
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None

    cards = detect_gift_cards_bgr(bgr)
    assert len(cards) == 4, f"Expected 4 cards, found {len(cards)}: {cards}"

    state = classify_mirror_screen(bgr)
    assert state.scene == "ego_gift"
    assert len(state.cards) == 4
    assert state.selected_count == 0
    assert state.required_count == 2
    assert state.confidence >= 0.90
    assert state.confirm_pos is not None
    # Confirm button in bottom-right corner
    assert state.confirm_pos[0] > 2000 and state.confirm_pos[1] > 1000


def test_golden_f9_boss_trial_gift_12pts_trap() -> None:
    """F9 Boss trial gift screen collapses 12-point vertical echoes into strictly 4 cards, scene=ego_gift, 0/2."""
    fixture_path = GOLDEN_DIR / "f9_boss_trial_gift_12pts_trap.jpg"
    assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None

    cards = detect_gift_cards_bgr(bgr)
    assert len(cards) == 4, f"Expected 4 cards, found {len(cards)}: {cards}"

    state = classify_mirror_screen(bgr)
    assert state.scene == "ego_gift"
    assert len(state.cards) == 4
    assert state.selected_count == 0
    assert state.required_count == 2
    assert state.confidence >= 0.90
    assert state.confirm_pos is not None


def test_golden_battle_select_frames() -> None:
    """Combat selection frames classify as battle_select with non-zero orange gear pos and zero cards."""
    for filename in ["run4_f11_t2_p.png", "f4_t9_red_bg_unopposed.jpg"]:
        fixture_path = GOLDEN_DIR / filename
        assert fixture_path.is_file(), f"Missing fixture: {fixture_path}"

        bgr = cv2.imread(str(fixture_path))
        assert bgr is not None

        state = classify_mirror_screen(bgr)
        assert state.scene == "battle_select", f"{filename} misclassified as: {state.scene} ({state.reason})"
        assert len(state.cards) == 0
        assert state.confirm_pos is not None
        assert state.confidence >= 0.90


def test_screen_state_serialization() -> None:
    """ScreenState converts cleanly to dictionary."""
    st = ScreenState(
        scene="ego_gift",
        cards=[(286, 592), (816, 592)],
        selected_count=0,
        required_count=2,
        confirm_pos=(2264, 1158),
        confidence=0.95,
        reason="test",
        ocr_tokens=["0/2"],
    )
    d = st.to_dict()
    assert d["scene"] == "ego_gift"
    assert d["cards"] == [[286, 592], [816, 592]]
    assert d["selected_count"] == 0
    assert d["required_count"] == 2
    assert d["confirm_pos"] == [2264, 1158]


# ============================================================================
# P1: Golden Replay Factory CLI & Normalizer Tests
# ============================================================================


def test_capture_golden_frame_normalizes_and_generates_snippet(tmp_path: Path) -> None:
    """capture_golden_frame normalizes source image to JPEG, extracts state, and generates snippet."""
    source_img = GOLDEN_DIR / "f8_boss_trial_gift_select.jpg"
    assert source_img.is_file()

    out_dir = tmp_path / "fixtures" / "golden"
    slug = "test_f8_trial"

    res = capture_golden_frame(source_img, slug, out_dir=out_dir, quality=90)
    assert res["slug"] == slug
    assert Path(res["output_path"]).is_file()
    assert res["state"]["scene"] == "ego_gift"
    assert len(res["state"]["cards"]) == 4

    snippet = generate_pytest_snippet(slug, res)
    assert f"def test_golden_{slug}() -> None:" in snippet
    assert 'assert state.scene == "ego_gift"' in snippet
    assert "assert len(state.cards) == 4" in snippet


# ============================================================================
# P2: Macro Telemetry Benchmark & Baseline Regression Tests
# ============================================================================


def test_telemetry_benchmark_aggregation_and_baseline_gate(tmp_path: Path) -> None:
    """BenchmarkMetrics aggregates runs and telemetry correctly, and evaluate_vs_baseline enforces limits."""
    # Verify BenchmarkMetrics instance and types
    empty_bm = BenchmarkMetrics()
    assert isinstance(empty_bm.to_dict(), dict)
    assert np.isclose(empty_bm.avg_battle_sec, 0.0)
    logs_dir = tmp_path / "logs" / "ops"
    run1 = logs_dir / "run_completed"
    run1.mkdir(parents=True)
    (run1 / "cycle_summary.json").write_text(
        json.dumps({
            "outcome": "completed",
            "max_floor": 10,
            "elapsed_sec": 1200.0,
            "health_gate": {"status": "healthy"},
        }),
        encoding="utf-8",
    )

    run2 = logs_dir / "run_stuck"
    run2.mkdir(parents=True)
    (run2 / "handoff_packet.json").write_text(
        json.dumps({
            "outcome": "stuck_stale_heartbeat",
            "max_floor": 6,
            "last_progress": {"floor": 6},
            "health_gate": {"status": "healthy"},
        }),
        encoding="utf-8",
    )

    # 2. Setup mock telemetry file
    telemetry_file = tmp_path / "battle_telemetry.jsonl"
    lines = [
        {"ts": "2026-12-12T01:00:00", "floor": 1, "pack": "PackA", "elapsed_sec": 60.0, "casualties": 0, "ego_overrides": 1, "outcome": "victory"},
        {"ts": "2026-12-12T01:05:00", "floor": 2, "pack": "PackA", "elapsed_sec": 80.0, "casualties": 0, "ego_overrides": 0, "outcome": "victory"},
        {"ts": "2026-12-12T01:10:00", "floor": 3, "pack": "PackB", "elapsed_sec": 120.0, "casualties": 1, "ego_overrides": 2, "outcome": "casualty"},
    ]
    telemetry_file.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    metrics = collect_benchmark_metrics(logs_dir=logs_dir, telemetry_path=telemetry_file)
    assert metrics.total_runs == 2
    assert metrics.completed_runs == 1
    assert metrics.stuck_runs == 1
    assert metrics.max_floor_reached == 10
    assert metrics.avg_max_floor == 8.0
    assert metrics.avg_battle_sec == pytest.approx((60.0 + 80.0 + 120.0) / 3.0, rel=1e-2)
    assert metrics.total_casualties == 1
    assert metrics.casualties_per_run == 0.5
    assert len(metrics.floor_stats) == 3
    assert "PackA" in metrics.pack_stats
    assert "PackB" in metrics.pack_stats

    # Evaluate against permissive baseline (should pass)
    pass_eval = evaluate_vs_baseline(
        metrics,
        BaselineThresholds(
            max_avg_battle_sec=200.0,
            max_stuck_rate=0.60,
            max_casualties_per_run=2.0,
            min_avg_max_floor=5.0,
        ),
    )
    assert pass_eval["passed"] is True
    assert len(pass_eval["violations"]) == 0

    # Evaluate against strict baseline (stuck_rate = 0.5 > 0.2, should fail)
    fail_eval = evaluate_vs_baseline(
        metrics,
        BaselineThresholds(
            max_avg_battle_sec=200.0,
            max_stuck_rate=0.20,
            max_casualties_per_run=2.0,
            min_avg_max_floor=5.0,
        ),
    )
    assert fail_eval["passed"] is False
    assert any("stuck_rate" in v for v in fail_eval["violations"])

    # Test Markdown formatting
    report = format_markdown_report(pass_eval)
    assert "# Mirror Dungeon Macro Telemetry Benchmark: ✅ PASSED" in report
    assert "| F1 | 1 |" in report
