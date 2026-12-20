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


def _parse_team_specs(raw: str) -> list[int]:
    """Parse comma-separated team numbers and ranges (1-40) into a deduplicated ordered list."""
    tokens = [part.strip() for part in str(raw or "").split(",") if part.strip()]
    if not tokens:
        return []
    seen: set[int] = set()
    out: list[int] = []
    for token in tokens:
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                return []
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start < 1 or end > 40 or start > end:
                return []
            nums: Any = range(start, end + 1)
        elif token.isdigit():
            val = int(token)
            if not 1 <= val <= 40:
                return []
            nums = (val,)
        else:
            return []
        for num in nums:
            if num not in seen:
                seen.add(num)
                out.append(num)
    return out


def _is_default_empty_team(saved: dict[str, Any]) -> bool:
    """Return True when a decoded formation has no deployment order and only LCB starter IDs."""
    if saved.get("deployment_order"):
        return False
    identities = saved.get("identities") or ()
    return all(str(iid).endswith("01") for iid in identities if iid)


def _read_selected_team_name(auto: Any, cfg: Any) -> str:
    """Best-effort OCR read of the currently selected team's custom header label."""
    try:
        scale = float(getattr(cfg, "set_win_size", 1440) or 1440) / 1440.0
        roi = (round(400 * scale), round(210 * scale), round(960 * scale), round(290 * scale))
        texts = auto.find_text_element("", my_crop=roi, only_text=True)
        if not isinstance(texts, list):
            return ""
        return " ".join(str(t).strip() for t in texts if str(t).strip())
    except Exception:
        return ""


def _save_diag_screenshot(auto: Any, path: Path) -> None:
    try:
        shot = getattr(auto, "screenshot", None) or auto.take_screenshot()
        if shot is not None and hasattr(shot, "save"):
            path.parent.mkdir(parents=True, exist_ok=True)
            shot.save(path)
    except Exception:
        pass


def _codes_match(expected: dict[str, Any], actual: dict[str, Any] | None) -> bool:
    return bool(
        actual is not None
        and actual.get("identities") == expected.get("identities")
        and actual.get("deployment_order") == expected.get("deployment_order")
        and actual.get("egos") == expected.get("egos")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="在空闲大厅自动采集、写入并审计指定队伍的编队码")
    parser.add_argument("--teams", default="1,2", help="逗号或区间分隔的队伍编号（默认 1,2，如 1-10）")
    parser.add_argument("--display", default=":2", help="隔离 X11 显示器（默认 :2）")
    parser.add_argument("--apply-slot", type=int, default=None, help="写入编队码的目标槽位（2-40，禁止写入 1 号编队）")
    parser.add_argument("--code", default=None, help="配合 --apply-slot 使用的 560 位官方编队码")
    args = parser.parse_args(argv)

    expected_apply: dict[str, Any] | None = None
    teams: list[int] = []
    if args.apply_slot is not None or args.code is not None:
        if args.apply_slot is None or not args.code:
            sys.stderr.write("错误: --apply-slot 与 --code 必须成对传入\n")
            return 1
        if args.apply_slot < 2 or args.apply_slot > 40:
            if args.apply_slot == 1:
                sys.stderr.write("拒绝写入 1 号编队（保留给用户自由配置）\n")
            else:
                sys.stderr.write("错误: --apply-slot 必须在 2-40 范围内\n")
            return 1
        from module.expert import team_data

        expected_apply = team_data.parse_team_code(args.code)
        if expected_apply is None:
            sys.stderr.write("错误: 无法解码 --code 传入的 560 位编队码\n")
            return 1
    else:
        teams = _parse_team_specs(args.teams)
        if not teams:
            sys.stderr.write("错误: --teams 必须包含 1-40 范围内的有效队号或区间\n")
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
        from module.config import cfg
        from module.expert import team_data
        from module.expert.game_kb import GameKB
        from module.game_and_screen import screen
        from tasks.base.back_init_menu import back_init_menu
        from tasks.daily.luxcavation import EXP_luxcavation
        from tasks.teams.team_formation import (
            capture_team_code_in_game,
            load_team_code_in_game,
            select_battle_team,
        )
        from utils.path_manager import path_manager

        # Guarantee capture never writes back to config.yaml on disk.
        for attr in ("_save_config", "save_config", "_schedule_save", "_save_now", "save", "flush"):
            setattr(cfg, attr, lambda *a, **kw: None)

        path_manager.initialize_paths(reset_eliminations=False)
        screen.init_handle()
        if getattr(auto, "input_handler", None) is not None and hasattr(auto.input_handler, "prepare"):
            auto.input_handler.prepare()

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
            entered = EXP_luxcavation(combat_count=1)
            if entered is not False:
                for _ in range(8):
                    if auto.take_screenshot() is not None and auto.find_element("teams/team_code_assets.png"):
                        on_team_screen = True
                        break
                    time.sleep(0.5)
            if not on_team_screen:
                _save_diag_screenshot(auto, ROOT / "logs" / "ops" / "capture_diag.png")
                back_init_menu(allow_restart=False)
                sys.stderr.write("进入经验本选队后未识别到带编队码按钮的界面，已返回大厅\n")
                return 3

        if expected_apply is not None:
            slot = int(args.apply_slot)
            cleaned_code = "".join(str(args.code).split())
            load_diag = ROOT / "logs" / "ops" / "load_code_diag.png"
            kb = GameKB.load()
            try:
                if not select_battle_team(slot):
                    _save_diag_screenshot(auto, load_diag)
                    sys.stderr.write(f"选中目标编队槽位 {slot} 失败\n")
                    return 5
                if not load_team_code_in_game(cleaned_code):
                    _save_diag_screenshot(auto, load_diag)
                    sys.stderr.write(f"向编队槽位 {slot} 载入编队码失败\n")
                    return 5
                auto.take_screenshot()
                team_label = _read_selected_team_name(auto, cfg)
                captured = capture_team_code_in_game(display=args.display)
                actual = team_data.parse_team_code(captured or "")
                if not _codes_match(expected_apply, actual):
                    _save_diag_screenshot(auto, load_diag)
                    sys.stderr.write(f"编队槽位 {slot} 回读校验不一致\n")
                    return 5
                saved = team_data.import_team_code_to_roster(
                    f"team{slot}",
                    captured,
                    roster_path=team_data.DEFAULT_ROSTER_PATH,
                    kb=kb,
                    notes=team_label,
                )
                audit = team_data.analyze_team(
                    saved["identities"],
                    deployment_order=saved["deployment_order"],
                    egos=saved["egos"],
                    stats_dir=team_data.DEFAULT_COMMUNITY_STATS_DIR,
                    kb=kb,
                )
                entry = {"ok": True, "applied_slot": slot, "in_game_name": team_label, "team": saved, "audit": audit}
                write_json(ROOT / "logs" / "ops" / f"team{slot}_audit_latest.json", entry)
                sys.stdout.write(json.dumps(entry, ensure_ascii=False, indent=2) + "\n")
                return 0
            finally:
                if kb is not None:
                    kb.close()
                back_init_menu(allow_restart=False)

        results: dict[str, Any] = {}
        diag_saved = False
        kb = GameKB.load()
        try:
            for num in teams:
                if not select_battle_team(num):
                    if not diag_saved:
                        _save_diag_screenshot(auto, ROOT / "logs" / "ops" / "capture_diag.png")
                        diag_saved = True
                    results[f"team{num}"] = {"ok": False, "error": "select_battle_team failed"}
                    continue
                auto.take_screenshot()
                team_label = _read_selected_team_name(auto, cfg)
                code = capture_team_code_in_game(display=args.display)
                if not code:
                    if not diag_saved:
                        _save_diag_screenshot(auto, ROOT / "logs" / "ops" / "capture_diag.png")
                        diag_saved = True
                    results[f"team{num}"] = {"ok": False, "in_game_name": team_label, "error": "capture_team_code_in_game failed"}
                    continue
                decoded = team_data.parse_team_code(code)
                if decoded is None:
                    if not diag_saved:
                        _save_diag_screenshot(auto, ROOT / "logs" / "ops" / "capture_diag.png")
                        diag_saved = True
                    results[f"team{num}"] = {"ok": False, "in_game_name": team_label, "error": "parse_team_code failed"}
                    continue
                if _is_default_empty_team(decoded):
                    results[f"team{num}"] = {"ok": True, "empty": True, "team_number": num, "in_game_name": team_label}
                    continue
                saved = team_data.import_team_code_to_roster(
                    f"team{num}",
                    code,
                    roster_path=team_data.DEFAULT_ROSTER_PATH,
                    kb=kb,
                    notes=team_label,
                )
                audit = team_data.analyze_team(
                    saved["identities"],
                    deployment_order=saved["deployment_order"],
                    egos=saved["egos"],
                    field_size=7 if num in (2, 3) else 6,
                    stats_dir=team_data.DEFAULT_COMMUNITY_STATS_DIR,
                    kb=kb,
                )
                entry = {"ok": True, "in_game_name": team_label, "team": saved, "audit": audit}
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
