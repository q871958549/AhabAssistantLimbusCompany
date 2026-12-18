"""Idle-lobby collector that captures official 560-bit team codes and audits loadouts."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.ops.inspect_screen import inspect_screen  # noqa: E402
from scripts.ops.mirror_state import write_json  # noqa: E402

_SINNER_TAB_LABELS = ("罪人", "sinners")


def _find_sinners_tab_pos(ocr_items: list[dict[str, Any]], size: tuple[int, int]) -> tuple[int, int] | None:
    """Locate the bottom-bar Sinners button on the Lobby screen via OCR."""
    w, h = size
    for item in ocr_items:
        txt = "".join(str(item.get("text") or "").split()).lower()
        if not any(lbl in txt for lbl in _SINNER_TAB_LABELS):
            continue
        cx, cy = int(item.get("cx", 0)), int(item.get("cy", 0))
        if 0.05 * w <= cx <= 0.60 * w and 0.78 * h <= cy <= 0.99 * h:
            return cx, cy
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在空闲大厅自动采集并审计指定队伍的编队码")
    parser.add_argument("--teams", default="1,2", help="逗号分隔的队伍编号（默认 1,2）")
    parser.add_argument("--display", default=":2", help="隔离 X11 显示器（默认 :2）")
    args = parser.parse_args(argv)

    teams = [int(t.strip()) for t in args.teams.split(",") if t.strip().isdigit()]
    if not teams:
        sys.stderr.write("错误: --teams 必须包含至少一个数字队号\n")
        return 1

    os.environ["AALC_ISOLATED_DISPLAY"] = args.display
    lock_path = ROOT / "logs" / "ops" / "mirror-runner.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as lock_fh:
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.stderr.write("已有自动化脚本持有运行锁，安全退出\n")
            return 75

        live, rc = inspect_screen(display=args.display, no_save=True)
        if rc or not live.get("display_alive") or live.get("danger_flags"):
            sys.stderr.write(f"画面不可安全接管: rc={rc} scene={live.get('scene')} danger={live.get('danger_flags')}\n")
            return 2

        from module.automation import auto
        from module.expert.game_kb import GameKB
        from module.expert.team_data import analyze_team, import_team_code_to_roster
        from tasks.base.back_init_menu import back_init_menu
        from tasks.teams.team_formation import capture_team_code_in_game, select_battle_team

        if auto.take_screenshot() is None:
            sys.stderr.write("无法读取隔离屏画面\n")
            return 2

        on_team_screen = bool(
            auto.find_element("teams/identify_assets.png")
            and auto.find_element("teams/team_code_assets.png")
        )
        if not on_team_screen:
            if live.get("scene") != "lobby":
                sys.stderr.write(f"当前既不在大厅也不在选队界面（scene={live.get('scene')}），拒绝盲点\n")
                return 2
            tab_pos = _find_sinners_tab_pos(list(live.get("ocr_items") or ()), tuple(live.get("image_size") or (2560, 1440)))
            if tab_pos is None:
                sys.stderr.write("大厅未识别到「罪人」入口按钮，拒绝盲点\n")
                return 2
            auto.mouse_click(*tab_pos)
            time.sleep(1.5)
            for _ in range(8):
                if auto.take_screenshot() is not None and auto.find_element("teams/team_code_assets.png"):
                    on_team_screen = True
                    break
                time.sleep(0.5)
            if not on_team_screen:
                back_init_menu(allow_restart=False)
                sys.stderr.write("点击罪人后未进入带编队码按钮的界面，已返回大厅\n")
                return 3

        results: dict[str, Any] = {}
        kb = GameKB.load()
        try:
            for num in teams:
                if not select_battle_team(num):
                    results[f"team{num}"] = {"ok": False, "error": "select_battle_team failed"}
                    continue
                code = capture_team_code_in_game(display=args.display)
                if not code:
                    results[f"team{num}"] = {"ok": False, "error": "capture_team_code_in_game failed"}
                    continue
                saved = import_team_code_to_roster(f"team{num}", code, kb=kb)
                audit = analyze_team(
                    saved["identities"],
                    deployment_order=saved["deployment_order"],
                    egos=saved["egos"],
                    kb=kb,
                )
                entry = {"ok": True, "team": saved, "audit": audit}
                results[f"team{num}"] = entry
                write_json(ROOT / "logs" / "ops" / f"team{num}_audit_latest.json", entry)
        finally:
            if kb is not None:
                kb.close()
            back_init_menu(allow_restart=False)

        write_json(ROOT / "logs" / "ops" / "team_audit_latest.json", results)
        sys.stdout.write(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        return 0 if any(v.get("ok") for v in results.values()) else 4


if __name__ == "__main__":
    sys.exit(main())
