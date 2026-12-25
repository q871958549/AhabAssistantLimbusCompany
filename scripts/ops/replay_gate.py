"""Historical Replay Gate CLI: build real corpus and gate policy candidates before promotion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module.expert import DEFAULT_KB_PATH  # noqa: E402
from module.expert.replay_gate import (  # noqa: E402
    DEFAULT_CORPUS_PATH,
    DEFAULT_SUITE_PATH,
    build_historical_corpus,
    evaluate_replay_gate,
)
from module.expert.self_audit import DEFAULT_LEARNED_MEMORY_PATH  # noqa: E402


def _emit(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建历史对局回放语料并执行四层离线回放硬门禁")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-corpus", help="从真实 logs/ops 与 recordings 构建回放语料 JSON")
    p_build.add_argument("--ops-dir", type=Path, default=ROOT / "logs" / "ops")
    p_build.add_argument("--recordings-dir", type=Path, default=ROOT / "recordings")
    p_build.add_argument("--kb", type=Path, default=DEFAULT_KB_PATH)
    p_build.add_argument("--out", type=Path, default=DEFAULT_CORPUS_PATH)
    p_build.add_argument("--limit-macro", type=int, default=36)
    p_build.add_argument("--limit-trial", type=int, default=16)
    p_build.add_argument("--limit-tactics", type=int, default=20)

    p_check = sub.add_parser("check", help="对比 candidate 与 baseline 在历史语料上的回放门禁结果")
    p_check.add_argument("--candidate", type=Path, default=DEFAULT_LEARNED_MEMORY_PATH)
    p_check.add_argument("--baseline", type=Path, default=None)
    p_check.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    p_check.add_argument("--kb", type=Path, default=DEFAULT_KB_PATH)
    p_check.add_argument("--suite", type=Path, default=DEFAULT_SUITE_PATH)
    p_check.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)

    if args.command == "build-corpus":
        corpus = build_historical_corpus(
            ops_dir=args.ops_dir,
            recordings_dir=args.recordings_dir,
            kb_path=args.kb,
            limit_macro=args.limit_macro,
            limit_trial=args.limit_trial,
            limit_tactics=args.limit_tactics,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(corpus, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        size_kb = args.out.stat().st_size / 1024.0
        stats = corpus["source_stats"]
        _emit(
            f"[REPLAY_GATE] built corpus={args.out} hash={corpus['corpus_hash']} "
            f"macro={stats['macro_cases']} trial={stats['trial_cases']} tactics={stats['tactics_cases']} "
            f"size_kb={size_kb:.1f}"
        )
        return 0

    if args.command == "check":
        baseline = args.baseline if args.baseline is not None else args.candidate
        report = evaluate_replay_gate(
            candidate_memory=args.candidate,
            baseline_memory=baseline,
            corpus_path=args.corpus,
            kb_path=args.kb,
            suite_path=args.suite,
        )
        if args.as_json:
            _emit(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            status = "PASS" if report["passed"] else "FAIL"
            _emit(
                f"[REPLAY_GATE] status={status} hash={report['corpus_hash']} "
                f"cases={report['cases_evaluated']} rust={report['rust_passed']}/{report['rust_total']} "
                f"macro={report['macro_cases']}(changed={report['macro_changed']},fatal={report['fatal_picks_introduced']},d={report['danger_regression']}) "
                f"trial={report['trial_cases']}(lethal={report['lethal_trial_picks_introduced']}) "
                f"tactics={report['tactics_cases']}(waste={report['ego_waste_violations']},miss={report['rescue_misses']})"
            )
            for msg in report["violations"]:
                _emit(f"  - VIOLATION: {msg}")
        return 0 if report["passed"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
