"""Offline unit tests for per-run KPI ledger, E.G.O waste extraction, and trend rendering."""

from __future__ import annotations

import json
from pathlib import Path

from module.expert.run_metrics import (
    RunMetricsLedger,
    extract_ego_waste,
    extract_run_metrics,
    render_metrics_trend,
)
from scripts.ops.run_metrics import record_and_refresh


def _write_run(rdir: Path, summary: dict, review: dict | None = None) -> Path:
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "cycle_summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    if review is not None:
        (rdir / "cycle_review.json").write_text(json.dumps(review, ensure_ascii=False), encoding="utf-8")
    return rdir


def test_extract_ego_waste_counts_favored_cancelled_and_blocked() -> None:
    summary = {
        "telemetry": {"ego_overrides": 3, "proactive_heals": 1, "proactive_sp_egos": 0},
        "battle_events": [
            {
                "floor": 12,
                "clash_observations": [
                    {
                        "marker": [1, 1, 1],
                        "attempt": 0,
                        "departed": True,
                        "clash_cards": [
                            {"before": "优势", "loaded": True, "defense_requested": False, "recheck": "favorable"},
                            {"before": "绝对劣势", "loaded": True, "defense_requested": True, "recheck": "hopeless"},
                            {"before": "绝对劣势", "loaded": True, "defense_requested": False, "recheck": "favorable"},
                        ],
                        "support": {"loaded": True, "block": True, "retained": False},
                    },
                    # Duplicate turn marker should not double-count
                    {
                        "marker": [1, 1, 1],
                        "attempt": 0,
                        "departed": True,
                        "clash_cards": [{"before": "优势", "loaded": True}],
                    },
                ],
            }
        ],
    }
    ego = extract_ego_waste(summary)
    assert ego["ego_casts"] == 4
    assert ego["ego_waste_count"] == 3
    assert ego["ego_waste_breakdown"] == {"favored_cast": 1, "cancelled_or_failed": 1, "heal_blocked": 1}
    assert ego["ego_waste_rate"] == 0.75
    assert ego["ego_telemetry_available"] is True


def test_ledger_backfill_upsert_is_idempotent_and_skips_non_dungeon(tmp_path: Path) -> None:
    ops = tmp_path / "ops"
    _write_run(
        ops / "farm_20261224_004242",
        {"mode": "farm_hard", "outcome": "completed", "max_floor": 5, "elapsed_sec": 3600, "telemetry": {"casualties": 0}},
    )
    _write_run(
        ops / "mirror_loop" / "run_20261224_020937",
        {"mode": "endless_15f", "outcome": "forfeited", "max_floor": 14, "elapsed_sec": 5400, "telemetry": {"casualties": 1, "ego_overrides": 2}},
    )
    _write_run(ops / "run_skip", {"mode": "farm_hard", "outcome": "stopped_low_modules", "max_floor": 0})

    ledger = RunMetricsLedger(tmp_path / "run_metrics.jsonl")
    first = ledger.backfill(ops)
    assert first == {"found": 3, "added": 2, "skipped": 1, "total": 2}
    second = ledger.backfill(ops)
    assert second["added"] == 0 and second["total"] == 2

    rows = ledger.load_all()
    assert [r["run_id"] for r in rows] == ["farm_20261224_004242", "run_20261224_020937"]
    assert rows[1]["max_floor"] == 14
    assert rows[1]["casualties"] == 1
    assert rows[1]["ego_casts"] == 2


def test_render_metrics_trend_writes_svg_png_and_md(tmp_path: Path) -> None:
    rows = [
        {"run_id": f"run_{i}", "mode": "endless_15f" if i % 2 else "farm_hard", "outcome": "completed",
         "max_floor": 5 + (i % 11), "elapsed_min": 40 + i * 3, "casualties": i % 2, "ego_casts": 3, "ego_waste_count": i % 2}
        for i in range(6)
    ]
    res = render_metrics_trend(
        rows,
        out_svg=tmp_path / "t.svg",
        out_png=tmp_path / "t.png",
        out_md=tmp_path / "t.md",
    )
    assert res["runs"] == 6
    assert (tmp_path / "t.svg").read_text(encoding="utf-8").startswith("<svg")
    assert (tmp_path / "t.png").stat().st_size > 5000
    assert "最近 20 局明细" in (tmp_path / "t.md").read_text(encoding="utf-8")


def test_record_and_refresh_updates_ledger_and_charts(tmp_path: Path) -> None:
    ops = tmp_path / "ops"
    rdir = _write_run(
        ops / "run_20261225_010000",
        {"mode": "endless_15f", "outcome": "completed", "max_floor": 15, "elapsed_sec": 4800, "telemetry": {"casualties": 0, "ego_overrides": 4}},
    )
    rec = record_and_refresh(rdir, ledger_path=tmp_path / "m.jsonl", ops_dir=ops)
    assert rec is not None and rec["max_floor"] == 15
    assert (ops / "metrics_trend.svg").is_file()
    assert (ops / "metrics_trend.png").is_file()
    assert (ops / "metrics_trend.md").is_file()
    assert extract_run_metrics(tmp_path / "missing") is None
