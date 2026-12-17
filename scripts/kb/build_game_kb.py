"""从 LLC_zh-CN 构建《边狱巴士》SQLite 游戏知识库的 CLI 入口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module.expert.game_kb import DEFAULT_KB_PATH, build_game_kb  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 LLC_zh-CN 构建游戏知识库 (SQLite + FTS5)")
    parser.add_argument("--lang-dir", default=None, help="LLC_zh-CN 目录路径（默认自动探测）")
    parser.add_argument("--out", default=str(DEFAULT_KB_PATH), help="输出 SQLite 文件路径")
    args = parser.parse_args(argv)

    try:
        counts = build_game_kb(lang_dir=args.lang_dir, out_path=args.out)
    except FileNotFoundError as exc:
        sys.stderr.write(f"错误: {exc}\n")
        return 1

    total = sum(counts.values())
    sys.stdout.write(
        f"游戏知识库构建完成: total={total}, counts={json.dumps(counts, ensure_ascii=False)} -> {args.out}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
