"""Offline Local Qwen4 postmortem CLI for Mirror Dungeon run directories."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module.expert.local_coach import DEFAULT_COACH_MODEL, LocalCoach, LocalLLMClient  # noqa: E402
from module.expert.policy_gate import PolicyGate  # noqa: E402


def _emit(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run local Qwen4 postmortem analysis on a Mirror Dungeon run directory."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to Mirror cycle output directory")
    parser.add_argument("--model", default=DEFAULT_COACH_MODEL, help=f"Local model name (default: {DEFAULT_COACH_MODEL})")
    parser.add_argument("--dry-run", action="store_true", help="Call LLM and validate without writing proposal files")
    parser.add_argument(
        "--memory-path",
        type=Path,
        default=None,
        help="Override learned_memory.json path (proposals go to <memory-path parent>/proposals/)",
    )
    parser.add_argument("--timeout", type=float, default=90.0, help="HTTP timeout in seconds per endpoint")
    parser.add_argument(
        "--apply",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply written proposal through PolicyGate replay check (default: on)",
    )
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not (run_dir / "cycle_summary.json").is_file():
        _emit(f"[POSTMORTEM] status=no_summary run_dir={run_dir} parsed=False latency_s=0.000")
        return 0

    client = LocalLLMClient(default_model=args.model, timeout=args.timeout)
    coach = LocalCoach(client=client, memory_path=args.memory_path, model=args.model)

    t0 = time.monotonic()
    proposal = coach.postmortem(run_dir, dry_run=bool(args.dry_run), model=args.model, timeout=args.timeout)
    latency = round(time.monotonic() - t0, 3)

    if proposal is None:
        status = getattr(coach, "last_status", "offline") or "offline"
        _emit(
            f"[POSTMORTEM] status={status} run_dir={run_dir} "
            f"model={args.model} endpoint={client.last_endpoint or '-'} "
            f"finish_reason={coach.last_finish_reason or '-'} "
            f"retried_nothink={coach.last_retried_nothink} "
            f"dry_run={bool(args.dry_run)} parsed=False latency_s={latency:.3f}"
        )
        return 0

    proposal_path = proposal.get("proposal_path") or "(dry-run)"
    gate_status = "skipped"
    if proposal.get("proposal_path") and not args.dry_run and getattr(args, "apply", True):
        try:
            gate_res = PolicyGate(memory_path=args.memory_path).apply(Path(proposal["proposal_path"]))
            if gate_res.get("status") == "deferred_soak" or gate_res.get("deferred"):
                gate_status = (
                    f"deferred_soak:v{gate_res['version']}"
                    f"({gate_res.get('runs_on_current', 0)}/{gate_res.get('min_soak_runs', 2)})"
                )
            elif gate_res.get("noop"):
                gate_status = f"noop:v{gate_res['version']}"
            elif gate_res.get("accepted"):
                gate_status = f"applied:v{gate_res['version']}"
            else:
                gate_status = "rejected"
            if gate_res.get("proposal_dest"):
                proposal_path = gate_res["proposal_dest"]
        except Exception as exc:
            gate_status = f"error:{type(exc).__name__}"

    _emit(
        f"[POSTMORTEM] status=ok run_dir={run_dir} model={proposal.get('model', args.model)} "
        f"endpoint={client.last_endpoint or '-'} dry_run={bool(args.dry_run)} "
        f"parsed=True gate={gate_status} latency_s={latency:.3f} proposal={proposal_path}"
    )
    if args.dry_run:
        _emit(json.dumps(proposal, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
