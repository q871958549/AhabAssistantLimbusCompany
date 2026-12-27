"""个人账号人格池导入与官方编队码定量审计 CLI。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from module.expert.game_kb import DEFAULT_KB_PATH, GameKB  # noqa: E402
from module.expert.team_data import (  # noqa: E402
    DEFAULT_COMMUNITY_STATS_DIR,
    DEFAULT_ROSTER_PATH,
    add_owned_to_roster,
    analyze_team,
    import_team_code_to_roster,
    load_roster,
    parse_team_code,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="账号人格池与官方编队码定量审计工具")
    parser.add_argument("--roster", default=str(DEFAULT_ROSTER_PATH), help="账号人格池 JSON 路径")
    parser.add_argument("--stats-dir", default=str(DEFAULT_COMMUNITY_STATS_DIR), help="战斗数值目录")
    parser.add_argument("--kb", default=str(DEFAULT_KB_PATH), help="本地知识库 SQLite 路径")
    sub = parser.add_subparsers(dest="command", required=True)

    p_import = sub.add_parser("import-code", help="导入官方编队码并合并到已拥有人格池")
    p_import.add_argument("--team", required=True, help="队伍名称（如 team1 / team2）")
    p_import.add_argument("--code", required=True, help="游戏内复制的编队码")
    p_import.add_argument("--notes", default="", help="可选备注")

    p_analyze = sub.add_parser("analyze", help="按已保存队伍或直接传编队码进行定量审计")
    group = p_analyze.add_mutually_exclusive_group(required=True)
    group.add_argument("--team", help="已导入的队伍名称")
    group.add_argument("--code", help="直接传入编队码分析")
    p_analyze.add_argument("--field-size", type=int, default=6, help="前排出战人数（默认 6）")

    p_owned = sub.add_parser("add-owned", help="批量补充已拥有人格或 E.G.O ID")
    p_owned.add_argument("--ids", default="", help="逗号分隔的人格 ID（如 10105,10210）")
    p_owned.add_argument("--egos", default="", help="逗号分隔的 E.G.O ID（如 20101,20202）")

    sub.add_parser("status", help="查看当前已保存人格池与队伍概览")

    args = parser.parse_args(argv)
    kb = GameKB.load(args.kb)

    try:
        if args.command == "import-code":
            saved = import_team_code_to_roster(
                args.team,
                args.code,
                roster_path=args.roster,
                kb=kb,
                notes=args.notes,
            )
            audit = analyze_team(
                saved["identities"],
                deployment_order=saved["deployment_order"],
                egos=saved["egos"],
                stats_dir=args.stats_dir,
                roster_path=args.roster,
                kb=kb,
            )
            sys.stdout.write(json.dumps({"team": saved, "audit": audit}, ensure_ascii=False, indent=2) + "\n")
            return 0

        if args.command == "analyze":
            if args.code:
                decoded = parse_team_code(args.code)
                if decoded is None:
                    sys.stderr.write("错误: 无法解码该编队码\n")
                    return 1
                identities = decoded["identities"]
                order = decoded["deployment_order"]
                egos = decoded["egos"]
            else:
                roster = load_roster(args.roster)
                team_entry = roster["teams"].get(args.team)
                if not isinstance(team_entry, dict):
                    sys.stderr.write(f"错误: 未找到队伍 {args.team}\n")
                    return 1
                identities = team_entry["identities"]
                order = team_entry.get("deployment_order")
                egos = team_entry.get("egos")

            audit = analyze_team(
                identities,
                deployment_order=order,
                egos=egos,
                stats_dir=args.stats_dir,
                roster_path=args.roster,
                kb=kb,
                field_size=args.field_size,
            )
            sys.stdout.write(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
            return 0

        if args.command == "add-owned":
            ids = [x.strip() for x in args.ids.split(",") if x.strip()]
            egos = [x.strip() for x in args.egos.split(",") if x.strip()]
            updated = add_owned_to_roster(ids, ego_ids=egos, roster_path=args.roster)
            sys.stdout.write(
                json.dumps(
                    {
                        "owned_identities": len(updated["owned_identities"]),
                        "owned_egos": len(updated["owned_egos"]),
                        "teams": sorted(updated["teams"]),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )
            return 0

        roster = load_roster(args.roster)
        summary = {
            "roster_path": str(Path(args.roster).expanduser()),
            "owned_identities": len(roster["owned_identities"]),
            "owned_egos": len(roster["owned_egos"]),
            "teams": {
                name: {
                    "deployed": len(entry.get("deployment_order") or ()),
                    "notes": entry.get("notes", ""),
                }
                for name, entry in roster["teams"].items()
            },
        }
        sys.stdout.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        return 0
    except ValueError as exc:
        sys.stderr.write(f"错误: {exc}\n")
        return 1
    finally:
        if kb is not None:
            kb.close()


if __name__ == "__main__":
    sys.exit(main())
