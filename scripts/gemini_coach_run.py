"""本地 Google Gemini CLI 15 牢自检教练与回放审计脚本。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module.expert.gemini_coach import GeminiCoach  # noqa: E402
from module.expert.self_audit import DEFAULT_LEARNED_MEMORY_PATH  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AALC Gemini CLI 15F 自检复盘教练")
    parser.add_argument(
        "--audit-recordings",
        type=str,
        default=None,
        help="离线回放检查指定 recordings 目录并输出自检异常报告",
    )
    parser.add_argument(
        "--with-gemini",
        action="store_true",
        help="当发现异常时调用本地 gemini CLI 生成归因并更新 learned_memory.json",
    )
    parser.add_argument(
        "--memory-path",
        type=str,
        default=str(DEFAULT_LEARNED_MEMORY_PATH),
        help="持久化 learned_memory.json 路径",
    )
    parser.add_argument("--timeout", type=int, default=60, help="Gemini CLI 单次诊断超时（秒）")
    args = parser.parse_args(argv)

    coach = GeminiCoach(learned_memory_path=Path(args.memory_path))
    if args.audit_recordings:
        report = coach.audit_recordings_dir(
            Path(args.audit_recordings),
            run_gemini=bool(args.with_gemini),
            timeout=args.timeout,
        )
        sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
