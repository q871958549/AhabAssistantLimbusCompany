"""从 LLC_zh-CN 构建《边狱巴士》SQLite 游戏知识库的 CLI 入口。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module.expert.game_kb import DEFAULT_KB_PATH, build_game_kb, is_kb_stale  # noqa: E402
from module.expert.team_data import DEFAULT_COMMUNITY_STATS_DIR  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 LLC_zh-CN 构建游戏知识库 (SQLite + FTS5)")
    parser.add_argument("--lang-dir", default=None, help="LLC_zh-CN 目录路径（默认自动探测）")
    parser.add_argument("--out", default=str(DEFAULT_KB_PATH), help="输出 SQLite 文件路径")
    parser.add_argument("--stats-dir", default=None, help="结构化战斗数值目录（默认自动探测 ~/.local/share/aalc/community_stats）")
    parser.add_argument("--no-stats", action="store_true", help="跳过合并结构化战斗数值")
    parser.add_argument("--if-stale", action="store_true", help="仅当知识库缺失或落后于游戏 JSON 时重建")
    args = parser.parse_args(argv)

    if args.if_stale and not is_kb_stale(lang_dir=args.lang_dir, db_path=args.out):
        sys.stdout.write(f"status=fresh path={args.out}\n")
        return 0

    stats_dir = None
    if not args.no_stats:
        if args.stats_dir is not None:
            stats_dir = args.stats_dir
        elif DEFAULT_COMMUNITY_STATS_DIR.is_dir():
            stats_dir = DEFAULT_COMMUNITY_STATS_DIR

    try:
        counts = build_game_kb(lang_dir=args.lang_dir, out_path=args.out, stats_dir=stats_dir)
    except FileNotFoundError as exc:
        sys.stderr.write(f"错误: {exc}\n")
        return 1

    total = sum(counts.values())
    sys.stdout.write(
        f"游戏知识库构建完成: total={total}, counts={json.dumps(counts, ensure_ascii=False)} "
        f"(stats_dir={stats_dir or 'none'}) -> {args.out}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
