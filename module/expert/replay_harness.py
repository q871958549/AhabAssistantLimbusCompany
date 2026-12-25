"""离线回放与高难战术基准测试台。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from module.expert import DEFAULT_KB_PATH, ExpertEngine
from module.expert.replay_gate import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_SUITE_PATH,
    check_candidate_invariants,
    evaluate_replay_gate,
)
from module.expert.replay_gate import (
    matches_safe_pack as _matches_safe_pack,
)
from module.expert.self_audit import load_learned_memory

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_offline_suite(
    suite_path: Path = DEFAULT_SUITE_PATH,
    kb_path: Path = DEFAULT_KB_PATH,
) -> dict:
    """加载场景集与知识库并调用 Rust 核心执行全套离线基准测试。"""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    engine = ExpertEngine(kb_path=kb_path)
    return engine.run_replay_suite(suite)


def evaluate_full_regression(
    *,
    suite_path: Path = DEFAULT_SUITE_PATH,
    kb_path: Path = DEFAULT_KB_PATH,
    corpus_path: Path = DEFAULT_CORPUS_PATH,
    candidate_memory: dict[str, Any] | Path | str | None = None,
    baseline_memory: dict[str, Any] | Path | str | None = None,
) -> dict[str, Any]:
    """执行四层回放硬门禁（不变式 / Rust 基准 / 历史宏观+苦难回放 / 战术回放）。"""
    if candidate_memory is None:
        env_cand = os.environ.get("AALC_LEARNED_MEMORY_PATH", "").strip()
        if env_cand:
            candidate_memory = Path(env_cand)
    if baseline_memory is None:
        env_base = os.environ.get("AALC_BASELINE_MEMORY_PATH", "").strip()
        if env_base:
            baseline_memory = Path(env_base)

    resolved_corpus = Path(corpus_path)
    if resolved_corpus == DEFAULT_CORPUS_PATH:
        env_corpus = os.environ.get("AALC_REPLAY_CORPUS_PATH", "").strip()
        if env_corpus:
            resolved_corpus = Path(env_corpus)

    report = evaluate_replay_gate(
        candidate_memory=candidate_memory,
        baseline_memory=baseline_memory,
        corpus_path=resolved_corpus,
        kb_path=kb_path,
        suite_path=suite_path,
        check_invariants=candidate_memory is not None,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 AALC 四层离线回放与历史对局回归门禁")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE_PATH), help="Rust 回放场景 JSON 路径")
    parser.add_argument("--kb", default=str(DEFAULT_KB_PATH), help="知识库 JSON 路径")
    parser.add_argument(
        "--corpus",
        default=os.environ.get("AALC_REPLAY_CORPUS_PATH", "").strip() or str(DEFAULT_CORPUS_PATH),
        help="历史对局回放语料 JSON 路径",
    )
    parser.add_argument(
        "--candidate",
        default=os.environ.get("AALC_LEARNED_MEMORY_PATH", "").strip() or None,
        help="候选 learned_memory.json 路径（默认读 AALC_LEARNED_MEMORY_PATH）",
    )
    parser.add_argument(
        "--baseline",
        default=os.environ.get("AALC_BASELINE_MEMORY_PATH", "").strip() or None,
        help="基线 learned_memory.json 路径（默认读 AALC_BASELINE_MEMORY_PATH）",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="输出结构化 JSON 门禁报告")
    args = parser.parse_args(argv)

    cand_path = Path(args.candidate) if args.candidate else None
    base_path = Path(args.baseline) if args.baseline else None
    cand_mem = load_learned_memory(cand_path) if cand_path is not None else None
    base_mem = load_learned_memory(base_path) if base_path is not None else None

    if cand_mem is None and base_mem is None:
        report = evaluate_full_regression(
            suite_path=Path(args.suite),
            kb_path=Path(args.kb),
            corpus_path=Path(args.corpus),
            candidate_memory=None,
            baseline_memory=None,
        )
    else:
        report = evaluate_full_regression(
            suite_path=Path(args.suite),
            kb_path=Path(args.kb),
            corpus_path=Path(args.corpus),
            candidate_memory=cand_mem,
            baseline_memory=base_mem if base_mem is not None else cand_mem,
        )

    if args.as_json:
        sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    else:
        status = "PASS" if report["passed"] else "FAIL"
        sys.stdout.write(
            f"离线回放门禁: {status} | hash={report['corpus_hash']} | "
            f"cases={report['cases_evaluated']} | "
            f"rust={report['rust_passed']}/{report['rust_total']} | "
            f"macro={report['macro_cases']}(changed={report['macro_changed']},fatal={report['fatal_picks_introduced']},d={report['danger_regression']}) | "
            f"trial={report['trial_cases']}(lethal={report['lethal_trial_picks_introduced']}) | "
            f"tactics={report['tactics_cases']}(waste={report['ego_waste_violations']},miss={report['rescue_misses']})\n"
        )
        for msg in report["violations"]:
            sys.stdout.write(f"  [VIOLATION] {msg}\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "DEFAULT_CORPUS_PATH",
    "DEFAULT_KB_PATH",
    "DEFAULT_SUITE_PATH",
    "_matches_safe_pack",
    "check_candidate_invariants",
    "evaluate_full_regression",
    "main",
    "run_offline_suite",
]
