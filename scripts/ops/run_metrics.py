"""CLI for per-run KPI ledger backfill, recording, and 4-panel trend rendering."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from module.expert.run_metrics import (
    DEFAULT_METRICS_LEDGER_PATH,
    DEFAULT_OPS_DIR,
    RunMetricsLedger,
    extract_run_metrics,
    render_metrics_trend,
)


def record_and_refresh(
    run_dir: Path | str,
    *,
    ledger_path: Path | str = DEFAULT_METRICS_LEDGER_PATH,
    ops_dir: Path | str = DEFAULT_OPS_DIR,
    refresh_trend: bool = True,
) -> dict[str, Any] | None:
    """Record one completed run into `run_metrics.jsonl` and refresh trend charts."""
    rec = extract_run_metrics(run_dir)
    if rec is None:
        return None
    ledger = RunMetricsLedger(ledger_path)
    ledger.upsert(rec)
    if refresh_trend:
        rows = ledger.load_all(last=60)
        out_root = Path(ops_dir)
        render_metrics_trend(
            rows,
            out_svg=out_root / "metrics_trend.svg",
            out_png=out_root / "metrics_trend.png",
            out_md=out_root / "metrics_trend.md",
        )
    return rec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Manage AALC per-run KPI ledger and trend charts.")
    parser.add_argument("--ledger", default=str(DEFAULT_METRICS_LEDGER_PATH))
    parser.add_argument("--ops-dir", default=str(DEFAULT_OPS_DIR))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("backfill", help="Scan logs/ops for historical cycle_summary.json files.")

    p_rec = sub.add_parser("record", help="Record a single run directory and refresh charts.")
    p_rec.add_argument("run_dir")
    p_rec.add_argument("--no-trend", action="store_true")

    p_tr = sub.add_parser("trend", help="Render 4-panel SVG, PNG, and Markdown trend charts.")
    p_tr.add_argument("--mode", default=None)
    p_tr.add_argument("--last", type=int, default=60)

    p_sum = sub.add_parser("summary", help="Print JSON summary of recent runs.")
    p_sum.add_argument("--mode", default=None)
    p_sum.add_argument("--last", type=int, default=10)

    args = parser.parse_args(argv)
    ledger = RunMetricsLedger(args.ledger)
    ops_dir = Path(args.ops_dir)

    if args.cmd == "backfill":
        res = ledger.backfill(ops_dir)
        sys.stdout.write(json.dumps(res, ensure_ascii=False, indent=2) + "\n")
        return 0
    if args.cmd == "record":
        rec = record_and_refresh(args.run_dir, ledger_path=args.ledger, ops_dir=ops_dir, refresh_trend=not args.no_trend)
        sys.stdout.write(json.dumps(rec, ensure_ascii=False, indent=2) + "\n")
        return 0 if rec is not None else 1
    if args.cmd == "trend":
        rows = ledger.load_all(mode=args.mode, last=args.last)
        out = render_metrics_trend(
            rows,
            out_svg=ops_dir / "metrics_trend.svg",
            out_png=ops_dir / "metrics_trend.png",
            out_md=ops_dir / "metrics_trend.md",
        )
        sys.stdout.write(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
        return 0
    rows = ledger.load_all(mode=args.mode, last=args.last)
    sys.stdout.write(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
