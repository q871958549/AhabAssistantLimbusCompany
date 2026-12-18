"""同步社区公开的结构化人格/E.G.O战斗数值并可选重建本地知识库。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module.expert.game_kb import DEFAULT_KB_PATH, build_game_kb  # noqa: E402
from module.expert.team_data import DEFAULT_COMMUNITY_STATS_DIR, sync_community_stats  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="同步《边狱巴士》人格/E.G.O 结构化数值数据")
    parser.add_argument("--out-dir", default=str(DEFAULT_COMMUNITY_STATS_DIR), help="数值 JSON 保存目录")
    parser.add_argument("--kb-path", default=str(DEFAULT_KB_PATH), help="重建知识库输出路径")
    parser.add_argument("--no-details", action="store_true", help="仅下载总览文件，不拉取单人格详情")
    parser.add_argument("--force", action="store_true", help="强制覆盖本地已缓存文件")
    parser.add_argument("--workers", type=int, default=8, help="并发下载线程数")
    parser.add_argument("--rebuild-kb", action="store_true", help="同步后立即重建 game_kb.sqlite")
    args = parser.parse_args(argv)

    summary = sync_community_stats(
        out_dir=args.out_dir,
        with_details=not args.no_details,
        force=bool(args.force),
        max_workers=args.workers,
    )
    sys.stdout.write(f"数值同步完成: {json.dumps(summary, ensure_ascii=False)}\n")

    if args.rebuild_kb:
        counts = build_game_kb(out_path=args.kb_path, stats_dir=args.out_dir)
        sys.stdout.write(f"知识库重建完成: {json.dumps(counts, ensure_ascii=False)} -> {args.kb_path}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
