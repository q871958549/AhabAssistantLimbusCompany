"""Data-Driven Macro ROI Telemetry & Baseline Regression Gate.

Aggregates operational logs, cycle summaries, handoff packets, and fine-grained
battle telemetry into structured macro benchmarks and enforces non-regression
gates against calibrated baseline thresholds.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .battle_telemetry import iter_battles
else:
    from battle_telemetry import iter_battles

logger = logging.getLogger("aalc.telemetry_benchmark")

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class BenchmarkMetrics:
    """Structured macro benchmark metrics aggregated across runs and telemetry."""

    total_runs: int = 0
    completed_runs: int = 0
    stuck_runs: int = 0
    max_floor_reached: int = 0
    avg_max_floor: float = 0.0
    avg_battle_sec: float = 0.0
    p95_battle_sec: float = 0.0
    total_casualties: int = 0
    casualties_per_run: float = 0.0
    avg_ego_overrides: float = 0.0
    floor_stats: dict[int, dict[str, Any]] = field(default_factory=dict)
    pack_stats: dict[str, dict[str, Any]] = field(default_factory=dict)
    health_halts: int = 0
    unfinished: int = 0
    guarded_stops: int = 0
    lobby_failures: int = 0
    debited_settlements: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to JSON-serializable dictionary."""
        stuck_rate = (self.stuck_runs / self.total_runs) if self.total_runs > 0 else 0.0
        return {
            "total_runs": self.total_runs,
            "completed_runs": self.completed_runs,
            "debited_settlements": self.debited_settlements,
            "unfinished": self.unfinished,
            "guarded_stops": self.guarded_stops,
            "lobby_failures": self.lobby_failures,
            "stuck_runs": self.stuck_runs,
            "stuck_rate": round(stuck_rate, 3),
            "max_floor_reached": self.max_floor_reached,
            "avg_max_floor": round(self.avg_max_floor, 2),
            "avg_battle_sec": round(self.avg_battle_sec, 2),
            "p95_battle_sec": round(self.p95_battle_sec, 2),
            "total_casualties": self.total_casualties,
            "casualties_per_run": round(self.casualties_per_run, 2),
            "avg_ego_overrides": round(self.avg_ego_overrides, 2),
            "floor_stats": {int(k): v for k, v in sorted(self.floor_stats.items())},
            "pack_stats": dict(sorted(self.pack_stats.items())),
            "health_halts": self.health_halts,
        }


@dataclass
class BaselineThresholds:
    """Standard non-regression thresholds for marathon mirror dungeon runs."""

    max_avg_battle_sec: float = 240.0
    max_stuck_rate: float = 0.20
    max_casualties_per_run: float = 2.0
    min_avg_max_floor: float = 5.0


def collect_benchmark_metrics(
    logs_dir: Path | str | None = None,
    telemetry_path: Path | str | None = None,
) -> BenchmarkMetrics:
    """Scan and compute benchmark metrics across operational runs and battle logs."""
    root_logs = Path(logs_dir) if logs_dir else REPO_ROOT / "logs" / "ops"
    telemetry_file = Path(telemetry_path) if telemetry_path else REPO_ROOT / "recordings" / "telemetry" / "battle_telemetry.jsonl"

    runs: dict[Path, dict[str, Any]] = {}

    # 1. Collect cycle_summary.json and handoff_packet.json
    if root_logs.is_dir():
        summary_files = list(root_logs.glob("**/cycle_summary.json"))
        # latest_handoff_packet.json is a copy of the last run, not another attempt.
        handoff_files = list(root_logs.glob("**/handoff_packet.json"))

        for s_path in summary_files:
            run_key = s_path.parent
            try:
                data = json.loads(s_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    runs[run_key] = data
            except Exception as exc:
                logger.debug("Failed reading %s: %s", s_path, exc)

        for h_path in handoff_files:
            run_key = h_path.parent
            if runs.get(run_key, {}).get("outcome") in (None, "", "running"):
                try:
                    data = json.loads(h_path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        runs[run_key] = data
                except Exception as exc:
                    logger.debug("Failed reading %s: %s", h_path, exc)

    total_runs = 0
    unfinished = guarded_stops = lobby_failures = debited_settlements = 0
    completed_runs = 0
    stuck_runs = 0
    health_halts = 0
    max_floors: list[int] = []

    for r_data in runs.values():
        outcome = str(r_data.get("outcome") or "").lower()
        if outcome in ("", "running"):
            unfinished += 1
            continue
        if outcome in ("stopped_low_modules", "recovery_denied"):
            guarded_stops += 1
            continue
        total_runs += 1
        # Keep lobby failures in the reliability gate but expose them separately.
        lobby_failures += int(outcome == "lobby_ocr_failed")
        if outcome == "completed":
            completed_runs += 1
            before, after = r_data.get("modules_before"), r_data.get("modules_after")
            if type(before) is int and type(after) is int and before > after >= 0:
                debited_settlements += 1
        elif any(k in outcome for k in ("stuck", "stale", "error", "abort", "fail", "timeout")):
            stuck_runs += 1

        hg = r_data.get("health_gate", {})
        if isinstance(hg, dict) and hg.get("status") == "halt":
            health_halts += 1

        floor_val = r_data.get("max_floor")
        if floor_val is None:
            lp = r_data.get("last_progress")
            if isinstance(lp, dict):
                floor_val = lp.get("floor")
        if floor_val is not None:
            try:
                max_floors.append(int(floor_val))
            except (ValueError, TypeError):
                pass

    max_floor_reached = max(max_floors, default=0)
    avg_max_floor = float(np.mean(max_floors)) if max_floors else 0.0

    # 2. Collect battle_telemetry.jsonl
    durations: list[float] = []
    total_casualties = 0
    total_ego_overrides = 0
    battles_count = 0

    floor_raw = defaultdict(lambda: {"battles": 0, "durations": [], "casualties": 0})
    pack_raw = defaultdict(lambda: {"battles": 0, "casualties": 0, "stalls": 0})

    if telemetry_file.is_file():
        try:
            with open(telemetry_file, encoding="utf-8", errors="replace") as f:
                for entry in iter_battles(f):
                    battles_count += 1
                    fl = int(entry.get("floor") or 0)
                    pack_name = str(entry.get("pack") or "unknown")
                    elapsed = float(entry.get("elapsed_sec") or 0.0)
                    cas = int(entry.get("casualties") or 0)
                    egos = int(entry.get("ego_overrides") or 0)
                    outc = str(entry.get("outcome") or "").lower()

                    if elapsed > 0:
                        durations.append(elapsed)
                        if fl > 0:
                            floor_raw[fl]["durations"].append(elapsed)

                    total_casualties += cas
                    total_ego_overrides += egos

                    if fl > 0:
                        floor_raw[fl]["battles"] += 1
                        floor_raw[fl]["casualties"] += cas

                    pack_raw[pack_name]["battles"] += 1
                    pack_raw[pack_name]["casualties"] += cas
                    if any(s in outc for s in ("stuck", "stall", "timeout")):
                        pack_raw[pack_name]["stalls"] += 1

        except Exception as exc:
            logger.debug("Error processing telemetry file %s: %s", telemetry_file, exc)

    avg_battle_sec = float(np.mean(durations)) if durations else 0.0
    p95_battle_sec = float(np.percentile(durations, 95)) if durations else 0.0
    casualties_per_run = (total_casualties / total_runs) if total_runs > 0 else float(total_casualties)
    avg_ego_overrides = (total_ego_overrides / max(1, battles_count)) if battles_count > 0 else 0.0

    floor_stats: dict[int, dict[str, Any]] = {}
    for fl, item in floor_raw.items():
        dur_list = item["durations"]
        floor_stats[fl] = {
            "battles": item["battles"],
            "avg_duration": round(float(np.mean(dur_list)), 2) if dur_list else 0.0,
            "max_duration": round(float(np.max(dur_list)), 2) if dur_list else 0.0,
            "casualties": item["casualties"],
        }

    pack_stats: dict[str, dict[str, Any]] = {}
    for pk, p_item in pack_raw.items():
        pack_stats[pk] = {
            "battles": p_item["battles"],
            "casualties": p_item["casualties"],
            "stalls": p_item["stalls"],
        }

    return BenchmarkMetrics(
        total_runs=total_runs,
        completed_runs=completed_runs,
        debited_settlements=debited_settlements,
        unfinished=unfinished,
        guarded_stops=guarded_stops,
        lobby_failures=lobby_failures,
        stuck_runs=stuck_runs,
        max_floor_reached=max_floor_reached,
        avg_max_floor=avg_max_floor,
        avg_battle_sec=avg_battle_sec,
        p95_battle_sec=p95_battle_sec,
        total_casualties=total_casualties,
        casualties_per_run=casualties_per_run,
        avg_ego_overrides=avg_ego_overrides,
        floor_stats=floor_stats,
        pack_stats=pack_stats,
        health_halts=health_halts,
    )


def evaluate_vs_baseline(
    metrics: dict[str, Any] | BenchmarkMetrics,
    baseline: BaselineThresholds | None = None,
) -> dict[str, Any]:
    """Evaluate benchmark metrics against baseline regression thresholds."""
    if baseline is None:
        baseline = BaselineThresholds()

    m = metrics.to_dict() if isinstance(metrics, BenchmarkMetrics) else dict(metrics)

    violations: list[str] = []
    total_runs = int(m.get("total_runs", 0))
    stuck_runs = int(m.get("stuck_runs", 0))
    stuck_rate = float(m.get("stuck_rate", (stuck_runs / total_runs) if total_runs > 0 else 0.0))
    avg_battle_sec = float(m.get("avg_battle_sec", 0.0))
    casualties_per_run = float(m.get("casualties_per_run", 0.0))
    avg_max_floor = float(m.get("avg_max_floor", 0.0))

    if avg_battle_sec > baseline.max_avg_battle_sec:
        violations.append(
            f"avg_battle_sec ({avg_battle_sec:.1f}s) exceeded baseline ({baseline.max_avg_battle_sec:.1f}s)"
        )

    if total_runs > 0 and stuck_rate > baseline.max_stuck_rate:
        violations.append(
            f"stuck_rate ({stuck_rate * 100:.1f}%) exceeded baseline ({baseline.max_stuck_rate * 100:.1f}%)"
        )

    if casualties_per_run > baseline.max_casualties_per_run:
        violations.append(
            f"casualties_per_run ({casualties_per_run:.2f}) exceeded baseline ({baseline.max_casualties_per_run:.2f})"
        )

    if total_runs > 0 and avg_max_floor < baseline.min_avg_max_floor:
        violations.append(
            f"avg_max_floor ({avg_max_floor:.1f}) below baseline ({baseline.min_avg_max_floor:.1f})"
        )

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "metrics": m,
    }


def format_markdown_report(eval_result: dict[str, Any]) -> str:
    """Format benchmark evaluation into a readable Markdown report."""
    passed = eval_result.get("passed", False)
    violations = eval_result.get("violations", [])
    m = eval_result.get("metrics", {})

    status_icon = "✅ PASSED" if passed else "❌ REGRESSION VIOLATION"
    lines = [
        f"# Mirror Dungeon Macro Telemetry Benchmark: {status_icon}",
        "",
        "## Overall Macro Metrics",
        "",
        "| Metric | Measured Value | Standard Target | Status |",
        "|---|---|---|---|",
        f"| Finished attempts | {m.get('total_runs', 0)} | N/A | - |",
        f"| Reported clears / verified debits | {m.get('completed_runs', 0)} / {m.get('debited_settlements', 0)} | N/A | - |",
        f"| Unfinished / guarded stops | {m.get('unfinished', 0)} / {m.get('guarded_stops', 0)} | Excluded | - |",
        f"| Failed or stuck attempts | {m.get('stuck_rate', 0.0) * 100:.1f}% ({m.get('stuck_runs', 0)} including {m.get('lobby_failures', 0)} lobby reads) | <= 20.0% | {'✅' if m.get('stuck_rate', 0.0) <= 0.20 else '❌'} |",
        f"| Max Floor Reached | Floor {m.get('max_floor_reached', 0)} (Avg: {m.get('avg_max_floor', 0.0):.1f}) | Avg >= 5.0 | {'✅' if m.get('avg_max_floor', 0.0) >= 5.0 or m.get('total_runs', 0) == 0 else '❌'} |",
        f"| Avg Battle Duration | {m.get('avg_battle_sec', 0.0):.1f}s (P95: {m.get('p95_battle_sec', 0.0):.1f}s) | <= 240.0s | {'✅' if m.get('avg_battle_sec', 0.0) <= 240.0 else '❌'} |",
        f"| Casualties / Run | {m.get('casualties_per_run', 0.0):.2f} (Total: {m.get('total_casualties', 0)}) | <= 2.0 | {'✅' if m.get('casualties_per_run', 0.0) <= 2.0 else '❌'} |",
        f"| Health Halts | {m.get('health_halts', 0)} | 0 | {'✅' if m.get('health_halts', 0) == 0 else '⚠️'} |",
        "",
    ]

    if violations:
        lines.append("### Violations")
        for v in violations:
            lines.append(f"- ❌ {v}")
        lines.append("")

    floor_stats = m.get("floor_stats", {})
    if floor_stats:
        lines.append("## Per-Floor Progression")
        lines.append("")
        lines.append("| Floor | Battles | Avg Duration | Max Duration | Casualties |")
        lines.append("|---|---|---|---|---|")
        for fl, f_info in sorted(floor_stats.items(), key=lambda x: int(x[0])):
            lines.append(
                f"| F{fl} | {f_info.get('battles', 0)} | {f_info.get('avg_duration', 0.0):.1f}s | {f_info.get('max_duration', 0.0):.1f}s | {f_info.get('casualties', 0)} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Mirror Dungeon macro telemetry vs baseline gate.")
    parser.add_argument("--logs-dir", help="Path to logs/ops directory")
    parser.add_argument("--telemetry", help="Path to battle_telemetry.jsonl file")
    parser.add_argument("--json", action="store_true", help="Output raw JSON instead of markdown")
    parser.add_argument("--check-baseline", action="store_true", help="Exit code 1 if baseline gate fails")

    args = parser.parse_args()

    metrics = collect_benchmark_metrics(logs_dir=args.logs_dir, telemetry_path=args.telemetry)
    eval_result = evaluate_vs_baseline(metrics)

    if args.json:
        sys.stdout.write(json.dumps(eval_result, ensure_ascii=False, indent=2) + "\n")
    else:
        sys.stdout.write(format_markdown_report(eval_result) + "\n")
    sys.stdout.flush()

    if args.check_baseline and not eval_result["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
