"""Policy Gate CLI for versioned learned_memory snapshots, replay gating, KPI recording, and rollback."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module.expert.policy_gate import (  # noqa: E402
    DEFAULT_MIN_EVAL_RUNS,
    DEFAULT_MIN_SOAK_RUNS,
    DEFAULT_ROLLBACK_MARGIN,
    PolicyGate,
)


def _emit(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--memory-path",
        type=Path,
        default=argparse.SUPPRESS,
        help="Override learned_memory.json path",
    )

    parser = argparse.ArgumentParser(
        description="Manage learned_memory versions, offline replay gating, KPI ledger, and rollback."
    )
    parser.add_argument(
        "--memory-path",
        type=Path,
        default=None,
        help="Override learned_memory.json path",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status", parents=[common], help="Show current policy version, snapshots, and KPI counts")

    p_apply = sub.add_parser("apply", parents=[common], help="Apply a proposal JSON through the replay gate")
    p_apply.add_argument("proposal", type=Path, help="Path to proposal JSON file")
    p_apply.add_argument("--force", action="store_true", help="Bypass minimum soak-run gate")
    p_apply.add_argument(
        "--min-soak-runs",
        type=int,
        default=DEFAULT_MIN_SOAK_RUNS,
        help="Minimum recorded runs on current version before applying (default: 2)",
    )

    p_pending = sub.add_parser(
        "apply-pending", parents=[common], help="Apply pending proposals in <memory_dir>/proposals/"
    )
    p_pending.add_argument("--force", action="store_true", help="Bypass minimum soak-run gate")
    p_pending.add_argument(
        "--min-soak-runs",
        type=int,
        default=DEFAULT_MIN_SOAK_RUNS,
        help="Minimum recorded runs on current version before applying (default: 2)",
    )

    sub.add_parser(
        "sanitize",
        parents=[common],
        help="Canonicalize OCR duplicate pack keys and clamp durability trial keywords",
    )

    p_record = sub.add_parser("record", parents=[common], help="Record run KPI from run directory or summary JSON")
    p_record.add_argument("run_dir", type=Path, help="Path to run directory or cycle_summary.json")
    p_record.add_argument("--version", type=int, default=None, help="Explicit version override for KPI row")

    p_eval = sub.add_parser("evaluate", parents=[common], help="Evaluate current vs previous version and auto-rollback")
    p_eval.add_argument("--min-runs", type=int, default=DEFAULT_MIN_EVAL_RUNS, help="Minimum runs per version/mode")
    p_eval.add_argument("--margin", type=float, default=DEFAULT_ROLLBACK_MARGIN, help="Score regression margin")
    p_eval.add_argument("--mode", default=None, help="Explicit mode filter (default: latest run mode)")

    p_rb = sub.add_parser("rollback", parents=[common], help="Rollback learned_memory to previous or target version")
    p_rb.add_argument("--to", type=int, default=None, help="Target version number N (default: previous accepted)")
    p_rb.add_argument("--reason", default="manual_rollback", help="Reason recorded in ledger")

    args = parser.parse_args(argv)
    gate = PolicyGate(memory_path=getattr(args, "memory_path", None))

    if args.command == "status":
        res = gate.status()
        _emit(
            f"[POLICY_GATE] command=status current_version=v{res['current_version']} "
            f"pending={len(res['pending_proposals'])} runs={res['runs_recorded']}"
        )
        _emit(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "apply":
        try:
            res = gate.apply(args.proposal, min_soak_runs=args.min_soak_runs, force=bool(args.force))
        except (FileNotFoundError, ValueError, TypeError) as exc:
            _emit(f"[POLICY_GATE] command=apply status=error error={exc}")
            return 1
        if res.get("deferred") or res.get("status") == "deferred_soak":
            _emit(
                f"[POLICY_GATE] command=apply status=deferred_soak version=v{res.get('version')} "
                f"runs={res.get('runs_on_current')}/{res.get('min_soak_runs')} proposal={args.proposal}"
            )
            _emit(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        status_tag = "applied" if res.get("accepted") else "rejected"
        _emit(
            f"[POLICY_GATE] command=apply status={status_tag} version=v{res.get('version')} "
            f"proposal={res.get('proposal_dest') or args.proposal}"
        )
        _emit(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("accepted") else 1

    if args.command == "apply-pending":
        res = gate.apply_pending(min_soak_runs=args.min_soak_runs, force=bool(args.force))
        _emit(
            f"[POLICY_GATE] command=apply-pending total={res['total']} "
            f"applied={res['applied']} rejected={res['rejected']} "
            f"deferred={res.get('deferred', 0)} superseded={res.get('superseded', 0)}"
        )
        _emit(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "sanitize":
        res = gate.sanitize()
        status_tag = "noop" if res.get("noop") else ("applied" if res.get("accepted") else "rejected")
        _emit(
            f"[POLICY_GATE] command=sanitize status={status_tag} version=v{res.get('version')} "
            f"dropped={len(res.get('dropped_keys') or [])}"
        )
        _emit(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("accepted") else 1

    if args.command == "record":
        from scripts.ops.mirror_metrics import record_cycle

        res = record_cycle(gate, args.run_dir, version=args.version)
        if res is None:
            _emit(f"[POLICY_GATE] command=record status=no_summary path={args.run_dir}")
            return 1
        if res.get("skipped"):
            _emit(f"[POLICY_GATE] command=record status=skipped reason={res.get('reason')}")
            return 0
        _emit(
            f"[POLICY_GATE] command=record status=ok version=v{res['version']} "
            f"mode={res['mode']} score={res['score']}"
        )
        _emit(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "evaluate":
        res = gate.evaluate(min_runs=args.min_runs, rollback_margin=args.margin, mode=args.mode)
        _emit(
            f"[POLICY_GATE] command=evaluate action={res.get('action')} "
            f"rolled_back={bool(res.get('rolled_back'))}"
        )
        _emit(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.command == "rollback":
        try:
            res = gate.rollback(to_version=args.to, reason=args.reason)
        except (FileNotFoundError, ValueError) as exc:
            _emit(f"[POLICY_GATE] command=rollback status=error error={exc}")
            return 1
        if not res.get("rolled_back"):
            _emit(f"[POLICY_GATE] command=rollback status=noop reason={res.get('reason')}")
            return 1
        _emit(
            f"[POLICY_GATE] command=rollback status=ok from=v{res['from_version']} "
            f"to=v{res['to_version']}"
        )
        _emit(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
