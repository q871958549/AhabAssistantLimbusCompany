"""离线回放与高难战术基准测试台。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from module.expert import DEFAULT_KB_PATH, ExpertEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE_PATH = REPO_ROOT / "assets" / "knowledge" / "replay_scenarios.json"


def run_offline_suite(
    suite_path: Path = DEFAULT_SUITE_PATH,
    kb_path: Path = DEFAULT_KB_PATH,
) -> dict:
    """加载场景集与知识库并调用 Rust 核心执行全套离线基准测试。"""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    engine = ExpertEngine(kb_path=kb_path)
    return engine.run_replay_suite(suite)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 AALC Rust 专家决策引擎离线回放基准")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE_PATH), help="回放场景 JSON 路径")
    parser.add_argument("--kb", default=str(DEFAULT_KB_PATH), help="知识库 JSON 路径")
    args = parser.parse_args(argv)

    report = run_offline_suite(suite_path=Path(args.suite), kb_path=Path(args.kb))
    sys.stdout.write(
        f"离线回放结果: {report['passed']}/{report['total']} passed, "
        f"total_elapsed={report['total_elapsed_us']} us\n"
    )
    for case in report["cases"]:
        mark = "PASS" if case["passed"] else "FAIL"
        sys.stdout.write(f"  [{mark}] ({case['kind']}, {case['elapsed_us']} us) {case['name']}: {case['summary']}\n")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
