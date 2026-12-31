"""Recover an interrupted dungeon only from its own recorded attempt and a confirmed save."""

from __future__ import annotations

import logging
import math
import os
import re
import tempfile
import time
from copy import copy
from pathlib import Path

import psutil

from scripts.ops import farm_doll, managed_display, mirror_dawn_finish, mirror_farm_stage, mirror_repair, noir_surge
from scripts.ops import mirror_calendar as calendar_board
from scripts.ops import noir_five as five
from scripts.ops import noir_rejoin as rejoin
from scripts.ops import noir_tiger as tiger
from scripts.ops.inspect_screen import inspect_screen
from scripts.ops.mirror_stalled_board import crab_board as _crab_board
from scripts.ops.mirror_state import read_json, write_json
from scripts.ops.mirror_teams import push_matches  # noqa: E402

SKILL_REFUSAL = "exception:SkillQuoteRejected"
FUSION_STOP = "exception:FusionDialogBlocked"
INTERRUPTED = {"timeout", "display_lost", "game_lost", "stuck_battle_timeout", SKILL_REFUSAL, FUSION_STOP}
MAX_SAME_FLOOR = 2

class RecoveryDenied(RuntimeError):
    pass


def owned_starlight(screen, *, opening: Path | None = None, expected: int | None = None):
    """Read the owned balance, never the available bonus or the coin conversion."""
    check_screen(screen)
    if not {"西西弗的星之恩惠", "拥有", "可用"} <= set(_words(screen)):
        raise RecoveryDenied("未确认星芒加护页")
    width, height = screen["image_size"]
    values = [
        i for i in screen["ocr_items"]
        if 1560 <= i["cx"] * 2560 / width <= 1775 and 60 <= i["cy"] * 1440 / height <= 125
        and re.fullmatch(r"[0-9]{1,5}", i["text"])
    ]
    if len(values) != 1 or (values[0].get("score") or 0) < 0.85:
        from scripts.ops.mirror_credit import matched_push_opening

        if (opening is None or type(expected) is not int or len(values) > 1 or (values and values[0]["text"] != str(expected))
                or not matched_push_opening(opening, screen, expected)):
            raise RecoveryDenied("星芒余额不明确")
        logging.info("已核实两帧拥有星芒数额，四次局部读数与入口一致")
    return int(values[0]["text"]) if values else expected


def record_opening(summary, value, out_dir, display, *, resuming):
    """Save the opening evidence before any bonus selection can be made."""
    if resuming:
        raise RecoveryDenied("续局意外进入新局加护页，停止选择加成")
    if summary.get("starlight_preset") == "full_3":
        if type(value) is not int or value < 1100:
            raise RecoveryDenied("未确认拥有至少 1100 星芒，停止满加成")
        # The blessing page can return 91 tokens. Its final action and
        # any late modal must be checked along with the amount at the top.
        screen, rc = inspect_screen(display=display, save_path=out_dir / "verified_opening.png",
                                    max_lines=256, quiet=False)
        if rc or screen.get("ocr_total", len(screen["ocr_items"])) != len(screen["ocr_items"]):
            raise RecoveryDenied("未完整读取星芒加护页")
        fresh = (summary.get("mode") == "endless_15f" and summary.get("team") == 3
                 and summary.get("formation_number") == 3 and summary.get("gift_systems") == ["charge", "tremor"]
                 and summary.get("start_floor") == 0 and summary.get("opening_cost") == 930
                 and summary.get("outcome") == "running" and summary.get("entry_starlight") is None
                 and not summary.get("recovery") and type(summary.get("modules_before")) is int
                 and summary["modules_before"] >= 10 and screen.get("display") == display)
        if owned_starlight(screen, opening=out_dir if fresh else None, expected=value) != value:
            raise RecoveryDenied("两次星芒读数不符，停止满加成")
    if type(value) is not int or value < 0:
        return
    if summary.get("entry_starlight") is not None:
        if summary["entry_starlight"] != value:
            raise RecoveryDenied("开局余额已变化，避免重复选择加成")
        return
    summary["entry_starlight"] = value
    write_json(out_dir / "cycle_summary.json", summary)


def skipped_skill_quote(s):
    """Only a pre-submit refusal can resume. A stuck purchase is a different failure."""
    full = push_matches(s) and s.get("starlight_preset") == "full_3"
    if not full and (s.get("mode") != "farm_hard" or s.get("starlight_preset") != "value"):
        return False
    if s.get("outcome") != SKILL_REFUSAL and not (
        s.get("outcome") == "exception:RuntimeError"
        and s.get("error_detail") == "技能替换报价或画面不符，未提交购买"
    ):
        return False
    floors = s.get("floor_decisions") or []
    last = floors[-1] if floors else {}
    shops = last.get("shops") or []
    shop = shops[-1] if shops else {}
    if full:
        refusal = shop.get("skill_refusal")
        if (s.get("outcome") != SKILL_REFUSAL or s.get("error_detail") != "技能替换报价或画面不符，未提交购买"
                or not isinstance(refusal, dict) or not refusal.get("reason")
                or type(refusal.get("before")) is not int or refusal["before"] < 0
                or type(s.get("modules_after")) is not int):
            return False
    return (
        type(s.get("modules_before")) is int and s["modules_before"] >= 10
        and s.get("modules_after") == s["modules_before"]
        and type(s.get("entry_starlight")) is int and s["entry_starlight"] >= (1100 if full else 30)
        and s.get("starlight_after") is None
        and last.get("floor") == s.get("max_floor")
        and type(shop.get("entry")) is int and shop["entry"] >= 0
        and shop.get("returned") is False and shop.get("exit") is None and shop.get("unconfirmed") == 1
    )


def _previous_run(source):
    return max((p for p in source.parent.glob("run_*") if p.is_dir() and p.name < source.name
                and re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", p.name)), default=None)


def _reload_origin(source: Path, s, h, *, watchdog=False):
    """Bind a legacy in-place reload to its adjacent, still-running opening segment."""
    from scripts.ops.mirror_credit import _ocr, _opening

    try:
        if (not push_matches(s)
                or (s.get("starlight_preset") != "full_3" and not (watchdog and "starlight_preset" not in s))
                or s.get("entry_starlight") is not None or (not watchdog and s.get("modules_before") is not None)
                or s.get("recovery") or (s.get("opening_cost") != 0 and not (watchdog and "opening_cost" not in s))
                or not s.get("start_floor")
                or not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", source.name)):
            return None
        prior = _previous_run(source)
        if not prior:
            return None
        prev = read_json(prior / "cycle_summary.json")
        beat = read_json(prior / "last_progress.json")
        before, balance = prev.get("modules_before"), prev.get("entry_starlight")
        stop = beat.get("last_progress_at")
        game = current_game_start()
        if (not game or prev.get("outcome") != "running" or prev.get("start_floor") != 0
                or prev.get("recovery") or prev.get("modules_after") is not None
                or not push_matches(prev) or prev.get("team") != s["team"] or prev.get("starlight_preset") != "full_3"
                or (watchdog and before != s.get("modules_before"))
                or type(before) is not int or before < 10 or before != beat.get("modules_before")
                or type(balance) is not int or balance < 1100
                or beat.get("scene") not in {"shop", "theme_pack", "search_road"}
                or beat.get("floor") != s["start_floor"] or beat.get("last_touch_at") != stop
                or not 1 <= s["start_floor"] <= h["floor"] <= 15):
            return None
        first, verified = prior / "starlight_entry.png", prior / "verified_opening.png"
        resumed = (source / "resume_before.png").stat().st_mtime
        if not (game <= beat["started_at"] <= first.stat().st_mtime < verified.stat().st_mtime
                <= stop <= resumed <= h["started_at"] <= stop + 30
                and h["started_at"] <= h["last_progress_at"] <= s["interrupted_at"]
                and _opening(_ocr(first), balance) and _opening(_ocr(verified), balance)):
            return None
        return dict(entry_starlight=balance, modules_before=before, opening_source=prior.name)
    except (OSError, TypeError, ValueError, KeyError, AttributeError, RuntimeError):
        return None


def checkpoint(source: Path, mode: str, team: int, preset: str) -> dict:
    s, h = read_json(source / "cycle_summary.json"), read_json(source / "last_progress.json")
    if mirror_dawn_finish.stopped(s):
        return mirror_dawn_finish.checkpoint(source, s, h, mode, team, preset)
    info = _describe_interruption(source, mode, team, preset, s, h)
    return mirror_repair.consider(source, s, h, info, MAX_SAME_FLOOR)


def _watchdog_interruption(source, s, h, *, scene):
    """Bind a watchdog timeout to the original process, heartbeat and resources."""
    packet = read_json(source / "handoff_packet.json")
    last = packet.get("last_progress") or {}
    stop = packet.get("timestamp")
    start = current_game_start()
    before = s.get("modules_before")
    if (not start or not isinstance(last, dict) or last.get("is_stale") is not True
            or h.get("scene") != scene or not h.get("progress_seq")
            or not push_matches(s)
            or packet.get("outcome") != s.get("outcome") or packet.get("max_floor") != h.get("floor")
            or packet.get("mode") != s.get("mode") or s.get("modules_after") is not None
            or s.get("starlight_after") is not None or type(before) is not int or before < 10
            or h.get("modules_before") != before
            or any(last.get(k) != h.get(k) for k in ("scene", "floor", "progress_seq", "last_progress_at", "modules_before"))
            or not all(type(t) in (int, float) for t in (stop, h.get("started_at"), h.get("last_progress_at")))
            or not start <= h["started_at"] <= h["last_progress_at"] <= stop - 480
            or s.get("interrupted_at", stop) != stop):
        raise RecoveryDenied("未核实当前游戏中的超时记录")
    origin = {}
    if scene == "event" and "starlight_preset" not in s and "entry_starlight" not in s:
        # Older watchdogs dropped the opening. Only recover it from two
        # original screenshots tied to the adjacent in-place handover.
        origin = _reload_origin(source, dict(s, interrupted_at=stop), h, watchdog=True)
        if not origin:
            raise RecoveryDenied("无法核实被旧看门狗截断的开局记录")
        s = dict(s, **origin, starlight_preset="full_3")
    if (s.get("starlight_preset") != "full_3" or type(s.get("entry_starlight")) is not int
            or s["entry_starlight"] < 1100):
        raise RecoveryDenied("续局缺少开局星芒或加护记录")
    return dict(s, interrupted_at=stop), origin


def matches_retry_page(screen, floor, display):
    """Permit only the unspent, three-option wipe panel, never a generic confirmation."""
    fields = {
        "当前阶层": (928, 552), f"{floor}/15": (927, 627), "参加战斗的全体罪人已经死亡。": (918, 778),
        "当前剩余人员：": (825, 872), "0/12": (992, 870), "前往关卡入场界面": (1405, 485),
        "重试关卡": (1338, 667), "接受结果并前往关卡入场界面": (1489, 850), "确认": (1330, 1053),
    }
    descriptions = {"前往关卡入场界面。", "您可在此重新设定编队顺序。", "从第一波次开始重新挑战关卡。继续保持编队界面中的",
                    "编队顺序。", "接受罪人死亡等当前的战斗结果，并前往关卡入场界面"}
    try:
        rows = screen["ocr_items"]
        if (screen["source"] != "live_display" or screen["display"] != display or not screen["display_alive"]
                or screen["danger_flags"] or screen.get("capture_error") or screen["scene"] != "unknown"
                or screen["processes"]["ops_runners"] or not screen["processes"]["limbus"]
                or screen["image_size"] != [2560, 1440] or screen.get("ocr_total", len(rows)) != len(rows)):
            return False
        for row in rows:
            word = row["text"].strip()
            if word in descriptions:
                descriptions.remove(word)
                continue
            x, y = fields.pop(word)
            if not (.90 <= row["score"] <= 1 and abs(row["cx"]-x) < 50 and abs(row["cy"]-y) < 22):
                return False
        return not fields
    except (TypeError, ValueError, KeyError, AttributeError):
        return False


def _defeat_retry_checkpoint(source, s, h):
    """Legacy runner stopped between a confirmed loss and the next screenshot.

    Only an explicit --recover-from may send this old, unclaimed attempt back
    through ExtremeBattle. A new run, a prior recovery or any debit invalidates it.
    """
    packet = read_json(source / "handoff_packet.json")
    try:
        stop = packet["timestamp"]
        floor = h["floor"]
        first, last = s["battle_events"][-2:]
        stats = s["telemetry"]
        game = current_game_start()
        if (source.is_symlink() or source.parent.name != "mirror_loop" or not game
                or not push_matches(s) or s.get("starlight_preset") != "full_3"
                or s.get("recovery") or not push_matches(s, exact=True)
                or s["modules_after"] is not None or s["starlight_after"] is not None
                or type(s["modules_before"]) is not int or not 10 <= s["modules_before"] == h["modules_before"]
                or type(s["entry_starlight"]) is not int or s["entry_starlight"] < 1100
                or h["scene"] != "extreme_battle" or not 11 <= floor <= 15 or not _selected_pack(source, floor)
                or not game <= h["started_at"] <= h["last_progress_at"] <= stop <= time.time() <= stop + 1800
                or read_json(source.parent.parent / "latest_progress.json") != h
                or any(packet["last_progress"][key] != h[key] for key in
                       ("floor", "scene", "progress_seq", "started_at", "last_progress_at", "modules_before"))
                or packet["outcome"] != s["outcome"] or packet["max_floor"] != floor
                or packet["reason"] != s["error_detail"] or packet["reason"] != f"floor={floor} consecutive_stalls=2"
                or stats != packet["telemetry"] or stats["defeats"] != 1 or stats["hopeless_aborts"] != 0
                or any(e["floor"] != floor or e["stalled"] is not True or e["deadline_reached"] is not False
                       or e.get("exit_scene") or e.get("interrupted_by") or e.get("outcome")
                       or e["verified_advances"] < 2 for e in (first, last))
                or first["battle_restarts"] or last["battle_restarts"] != 2 or last["attempt_advances"] < 2
                or type(last["hard_limit_remaining_sec"]) not in (int, float)
                or not 0 < last["hard_limit_remaining_sec"] <= 1800 - last["elapsed_sec"] + 1
                or packet["last_battle"] != {k: v for k, v in last.items() if k != "recent_wave_turns"}
                or last["last_wave_turn"] != last["recent_wave_turns"][-1] or last["last_wave_turn"][:2] != [1, 1]):
            raise RecoveryDenied("战败记录与当前未结算原局不符")
        return dict(s, interrupted_at=stop), "defeat_retry", last["last_wave_turn"]
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
        raise RecoveryDenied("战败记录不全") from exc


def verify_retry_page(source, out_dir, info, screen, display):
    game = current_game_start()
    if (not game or game > info["started_at"] or source.parent != out_dir.parent
            or _previous_run(out_dir) != source or not matches_retry_page(screen, info["floor"], display)):
        raise RecoveryDenied("无法核实原局重试页")
    fresh, rc = inspect_screen(display=display, save_path=out_dir / "retry_page.png", quiet=False)
    if (rc or not matches_retry_page(fresh, info["floor"], display) or current_game_start() != game
            or checkpoint(source, info["mode"], info["team"], info["preset"]) != info):
        raise RecoveryDenied("原战败页或记录已变化")
    record_resume(info, out_dir, "battle")


def _stalled_battle_interruption(source, s, h):
    """Require the stopped battle and its last capture to agree before recovery."""
    import cv2

    from module.expert import extreme_battle as battle
    packet = read_json(source / "handoff_packet.json")
    last, stop, game = packet.get("last_progress"), packet.get("timestamp"), current_game_start()
    events, stats, floor = s.get("battle_events"), s.get("telemetry"), s.get("max_floor")
    if (not game or not push_matches(s) or s.get("starlight_preset") != "full_3"
            or floor not in (11, 13, 14, 15) or h.get("floor") != floor or h.get("scene") != "extreme_battle"
            or s.get("modules_after") is not None or s.get("starlight_after") is not None
            or type(s.get("modules_before")) is not int or s["modules_before"] < 10
            or type(s.get("entry_starlight")) is not int or s["entry_starlight"] < 1100
            or s["modules_before"] != h.get("modules_before")
            or not isinstance(stats, dict) or stats.get("defeats") != 0 or stats.get("hopeless_aborts") != 0
            or not isinstance(last, dict) or packet.get("outcome") != s["outcome"] or packet.get("max_floor") != floor
            or any(last.get(k) != h.get(k) for k in ("floor", "scene", "progress_seq", "last_progress_at", "started_at"))
            or not all(type(t) in (int, float) for t in (stop, h.get("started_at"), h.get("last_progress_at")))
            or not (game <= h["started_at"] or (floor == 14 and game > stop)) or not h["started_at"] <= h["last_progress_at"] <= stop <= time.time()
            or not isinstance(events, list) or len(events) < 2
            or any(not isinstance(e, dict) or e.get("floor") != floor or e.get("stalled") is not True
                   or e.get("battle_restarts") != 0
                   or e.get("deadline_reached") is not False for e in events[-2:])
            or (events[-1].get("verified_advances") != 0 and not five.candidate(s))):
        raise RecoveryDenied("未核实高层停滞记录")
    shot = Path(str(packet.get("forensic_image_path") or ""))
    if (shot.parent != source or not re.fullmatch(rf"stuck_oscillation_f{floor}_\d+\.jpg", shot.name)
            or shot.is_symlink() or not shot.is_file() or not h["last_progress_at"] <= shot.stat().st_mtime <= stop):
        raise RecoveryDenied("未核实高层停滞图")
    frame = cv2.imread(str(shot))
    prior = s.get("recovery") or {}
    first, second = events[-2:]
    marker = first.get("last_wave_turn")
    from scripts.ops.mirror_stalled_board import final_crab_stop, solo_stop
    if five.candidate(s):
        return five.stopped(source, s, h, packet, shot, frame)
    if floor == 15 and marker == [1, 3, 1] == second.get("last_wave_turn") and prior.get("noir_deployment"):
        return calendar_board.stopped(source, s, h, packet, shot, frame)
    if floor == 15 and prior.get("boss_map"):
        return final_crab_stop(source, s, h, packet, shot, frame)
    if floor in (13, 14):
        return (rejoin.stopped(source, s, h, packet, shot, frame, game) if floor == 14
                else solo_stop(source, s, h, packet, shot, frame, _selected_pack(source, floor)))
    if floor == 11:
        captures = sorted(source.glob("stuck_oscillation_f11_*.jpg"))
        if (prior.get("floor") == floor or _selected_pack(source, floor) != "去海边激蟹"
                or not isinstance(marker, list) or len(marker) != 3 or marker[:2] != [1, 1]
                or type(marker[2]) is not int or marker[2] < 1 or second.get("last_wave_turn") is not None
                or second.get("progress_updates") != 0 or second.get("recent_wave_turns")
                or packet.get("last_battle") != {k: v for k, v in second.items() if k != "recent_wave_turns"}
                or len(captures) != 2 or captures[1] != shot or captures[0].is_symlink()
                or not re.fullmatch(r"stuck_oscillation_f11_\d+\.jpg", captures[0].name)
                or not captures[0].is_file()
                or not h["started_at"] <= captures[0].stat().st_mtime <= h["last_progress_at"]):
            raise RecoveryDenied("未核实十一层两次选目标停滞")
        board = _crab_board(frame, targeting=True)
        if (not board or board[0] < marker[2] or _crab_board(cv2.imread(str(captures[0])), targeting=True) != board):
            raise RecoveryDenied("十一层首领、血量或回合不符")
        return dict(s, interrupted_at=stop, crab_hp=board[1]), "crab_stop", [1, 1, board[0]]
    if (marker == [1, 3, 1] and first.get("verified_advances") == 0 and second.get("last_wave_turn") is None
            and prior.get("floor") != 15 and _selected_pack(source, 15)
            and battle.disabled_sapling_cancel(frame)):
        return dict(s, interrupted_at=stop), "sapling_stop", marker
    # A later targeting stall after a sapling recovery requires the same relinked board.
    if (not isinstance(marker, list) or len(marker) != 3 or marker[:2] != [1, 3]
            or type(marker[2]) is not int or marker[2] < 3 or marker != second.get("last_wave_turn")
            or type(first.get("verified_advances")) is not int or first["verified_advances"] < 2
            or prior.get("sapling_stop") is not True or prior.get("attempt") != 1
            or prior.get("floor") != 15 or prior.get("resumed_scene") != "battle"
            or not prior.get("confirmed_pack") or prior != read_json(source / "recovery.json")
            or prior.get("entry_starlight") != s["entry_starlight"] or prior.get("modules_before") != s["modules_before"]
            or frame is None):
        raise RecoveryDenied("未核实十五层选目标中断记录")
    scale = frame.shape[0] / 1440
    if (not battle._lowered_controls(frame, scale) or not battle._aim_at_probe(frame, scale)
            or not battle._detect_focused_enemy_slots_bgr(frame, scale)
            or battle._read_wave_turn(frame, scale) != ("1/3", str(marker[2]))):
        raise RecoveryDenied("未核实十五层目标槽和回合")
    return dict(s, interrupted_at=stop), "aim_stop", marker


def _farm_event_timeout(source, s, h):
    """A cycle timeout may leave an unselected event intact. Require the original handoff."""
    if (s.get("mode") != "farm_hard" or s.get("starlight_preset") != "value" or s.get("outcome") != "timeout"
            or s.get("error_detail") != "max_minutes=120.0 reached" or h.get("scene") != "event"
            or s.get("modules_after") is not None or s.get("starlight_after") is not None
            or type(s.get("modules_before")) is not int or s["modules_before"] < 10
            or h.get("modules_before") != s["modules_before"] or type(s.get("entry_starlight")) is not int
            or s["entry_starlight"] < 30 or not h.get("progress_seq")):
        return False
    packet = read_json(source / "handoff_packet.json")
    last = packet.get("last_progress")
    times = (h.get("started_at"), h.get("last_progress_at"), h.get("last_touch_at"),
             s.get("interrupted_at"), packet.get("timestamp"))
    return (packet.get("mode") == "farm_hard" and packet.get("outcome") == "timeout"
            and packet.get("max_floor") == h.get("floor") and isinstance(last, dict)
            and all(last.get(k) == h.get(k) for k in ("floor", "scene", "progress_seq", "modules_before",
                                                      "started_at", "last_progress_at", "last_touch_at"))
            and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in times)
            and list(times) == sorted(times) and times[3] - times[0] >= 7190 and times[4] - times[3] <= 180)


def _farm_quote_stop(source, s, h):
    """Fresh team-two farm. Both shelf skills were paid, the search quote was not."""
    from scripts.ops.mirror_credit import _digest
    from scripts.ops.mirror_decisions import compact_decisions

    try:
        floor, stop = h["floor"], s["interrupted_at"]
        visit = read_json(source / "floor_decisions.json")["floors"][-1]
        shop, = visit["shops"]
        refusal = shop["skill_refusal"]
        title, price = refusal["offer"]
        route = visit["routes"][-1]
        pack = _selected_pack(source, floor)
        if (not re.fullmatch(r"farm_\d{8}_\d{6}", source.name) or source.parent.name != "ops"
                or (s["mode"], s["team"], s["starlight_preset"]) != ("farm_hard", 2, "value")
                or s["start_floor"] != 0 or s["opening_cost"] != 30 or s.get("advisor_source") or s.get("recovery")
                or s.get("farm_profile") or s["gift_systems"] != ["bleed", "slash"] or not pack
                or s["outcome"] != SKILL_REFUSAL or s["error_detail"] != "技能替换报价或画面不符，未提交购买"
                or s["modules_after"] is not None or s.get("modules_consumed") is not None or s["starlight_after"] is not None
                or type(s["entry_starlight"]) is not int or s["entry_starlight"] < 30
                or type(s["modules_before"]) is not int or s["modules_before"] < 10 or h["modules_before"] != s["modules_before"]
                or floor != 4 or s["max_floor"] != floor or h["scene"] != "shop" or visit["floor"] != floor
                or not h["started_at"] <= h["last_progress_at"] <= h["last_touch_at"] <= stop
                or stop - h["last_touch_at"] > 30 or s["floor_decisions"] != compact_decisions(source)
                or route["path"] != ["shop"] or route["enter_clicked"] is not True
                or route["direction"] not in ("U", "M", "D") or route["available"][route["direction"]] != "shop"
                or shop["returned"] is not False or shop["exit"] is not None or shop["unconfirmed"] != 1
                or shop.get("unconfirmed_actions") or shop.get("fusion_prompts") or len(shop["debits"]) != 2
                or refusal["reason"] != "当前余额与货架不符" or refusal["slot"] != 0
                or not re.fullmatch(r"替换[一-鿿·]{1,12}的技能", title)):
            return None
        balance = shop["entry"]
        owners = set()
        for debit in shop["debits"]:
            selection = debit["selection"]
            if (debit["kind"] != "skill_replacement" or selection["source"] != "shelf" or not selection["sinner"]
                    or not all(type(x) is int for x in (balance, debit["before"], debit["cost"], debit["after"]))
                    or debit["before"] != balance or not 0 < debit["cost"] <= balance
                    or balance - debit["cost"] != debit["after"]):
                return None
            owners.add(selection["sinner"])
            balance = debit["after"]
        if (len(owners) != 2 or title[2:-3] in owners or type(refusal["before"]) is not int
                or refusal["before"] != balance or not 100 <= balance <= 999
                or type(price) is not int or price % 10 or not 0 <= balance-price < 10):
            return None
        files = [source / "floor_decisions.json", source / "cycle_summary.json", source / "last_progress.json"]
        for name in ("choice", "quote"):
            path = source / f"skill_refusal_{name}_frame.png"
            if refusal[name + "_frame"] != path.name or not 0 <= stop - path.stat().st_mtime <= 10:
                return None
            files.append(path)
        files.append(source / "unverified_after.png")
        if (not 0 <= files[-1].stat().st_mtime - stop <= 30
                or any(f.is_symlink() or not f.is_file() for f in files)):
            return None
        return dict(paused_quote=[title, price], confirmed_pack=pack, skill_balance=balance,
                    farm_quote_hashes=[_digest(f) for f in files])
    except (KeyError, ValueError, TypeError, IndexError, OSError, AttributeError):
        return None


def _paused_skill_stop(source, s, h):
    """A rejected quote under the pause menu never reached the lobby. Bind it to the original shop."""
    try:
        floor = h["floor"]
        visit = s["floor_decisions"][-1]
        shop, = visit["shops"]
        refusal = shop["skill_refusal"]
        title, price = refusal["offer"]
        before = refusal["before"]
        prior = _previous_run(source)
        stop = s["interrupted_at"]
        if (source.parent.name != "mirror_loop" or not prior or s.get("advisor_source") != prior.name
                or s.get("recovery") or not push_matches(s) or s.get("starlight_preset") != "full_3"
                or s["outcome"] != SKILL_REFUSAL or s["error_detail"] != "技能替换报价或画面不符，未提交购买"
                or s["modules_after"] is not None or s["starlight_after"] is not None or s["opening_cost"] != 0
                or type(s["entry_starlight"]) is not int or s["entry_starlight"] < 1100
                or type(s["modules_before"]) is not int or s["modules_before"] < 10
                or h["modules_before"] != s["modules_before"] or not 11 <= floor <= 15
                or s["start_floor"] != floor or visit["floor"] != floor or h["scene"] != "shop"
                or visit["last_route"]["path"] != ["shop"] or visit["last_route"]["enter_clicked"] is not True
                or shop["returned"] is not False or shop["exit"] is not None or shop["unconfirmed"] != 1
                or type(before) is not int or before != shop["entry"] or type(price) is not int or not 0 < price <= before
                or refusal["reason"] != "预计余额与报价不符" or not re.fullmatch(r"替换[一-鿿·]{1,12}的技能", title)
                or not h["started_at"] <= h["last_progress_at"] <= h["last_touch_at"] <= stop
                or stop - h["last_touch_at"] > 30):
            return None
        previous = read_json(prior / "cycle_summary.json")
        if (previous.get("outcome") != "running" or any(previous.get(k) != s[k] for k in
                ("mode", "team", "starlight_preset", "modules_before", "entry_starlight", "trial_ledger", "owned_gifts"))):
            return None
        pack = _selected_pack(prior, floor)
        if not pack:
            return None
        for name in ("choice", "quote"):
            path = source / f"skill_refusal_{name}_frame.png"
            if refusal[name + "_frame"] != path.name or not 0 <= stop - path.stat().st_mtime <= 10:
                return None
        if not 0 <= (source / "unverified_after.png").stat().st_mtime - stop <= 30:
            return None
        return dict(paused_quote=[title, price], confirmed_pack=pack)
    except (KeyError, ValueError, TypeError, IndexError, OSError, AttributeError):
        return None


def unassigned_hollow_stop(summary):
    """Only this guard runs before Win Rate, wheel opening and turn submission."""
    return (summary.get("outcome") == "hollow_unverified"
            and summary.get("error_detail") == "困五首回合未确认胜率和伤害按钮，保留当前画面"
            and summary.get("farm_profile") == "hollow" and summary.get("formation_number") == 9
            and summary.get("mode") == "farm_hard" and summary.get("team") == 1
            and summary.get("starlight_preset") == "value" and not summary.get("recovery")
            and summary.get("start_floor") == 0 and summary.get("max_floor") == 1)


def _unassigned_hollow_checkpoint(source, s, h):
    from scripts.ops.mirror_credit import _digest
    from scripts.ops.mirror_decisions import compact_decisions

    try:
        events, actions = s["battle_events"], s["lineup_actions"]
        last = events[-1]
        opening = last["farm_opening"]
        last_action = actions[-1]
        route = compact_decisions(source)[-1]["last_route"]
        before, stars = s["modules_before"], s["entry_starlight"]
        if (h["scene"] != "battle" or h["floor"] != 1 or h["detail"] != "floor 1"
                or type(before) is not int or before < 10 or before != h["modules_before"]
                or type(stars) is not int or not 30 <= stars < 1100 or s.get("modules_after") is not None
                or s.get("modules_consumed") is not None or s.get("starlight_after") is not None
                or s["gift_systems"] != ["poise", "sinking"] or not _selected_pack(source, 1)
                or route.get("path") != ["boss"] or route.get("enter_clicked") is not True
                or route["available"].get(route["direction"]) != "boss"
                or actions[0] != dict(action="roster_verified", floor=0, ego=None)
                or actions[-2] not in [dict(action=k, floor=1, ego="空洞") for k in ("retained", "formed")]
                or last_action != dict(action="bar_unconfirmed", floor=1, ego="空洞")
                or last["floor"] != 1 or last["interrupted_by"] != "hollow_unverified"
                or last["progress_updates"] != 0 or last["last_wave_turn"] != [1, 1, 1]
                or last["recent_wave_turns"] != [[1, 1, 1]] or last.get("unconfirmed_wave_turn")
                or last["verified_advances"] != 0 or last["battle_restarts"] != 0 or last["exit_scene"]
                or last["deadline_reached"] or last["stalled"]
                or last["wave_rosters"] != [dict(attempt=1, wave=1, first_turn=1, last_turn=1,
                                                first_visible=1, last_visible=1)]
                or opening["actions"] != ["bar_unconfirmed"] or opening["ego"] != "空洞" or opening["floor"] != 1):
            return None
        files = [source / name for name in ("lobby_before.png", "hollow_roster_verified.png", "starlight_entry.png",
                                            "floor_decisions.json", "last_progress.json", "hollow_controls_空洞.png",
                                            "cycle_summary.json")]
        if source.is_symlink() or any(p.is_symlink() or not p.is_file() for p in files):
            return None
        lobby, roster, entry, routes, beat, board, report = (p.stat().st_mtime for p in files)
        if not (lobby <= h["started_at"] <= roster <= entry <= routes <= h["last_touch_at"] <= beat
                <= board <= report <= beat + 30 and h["started_at"] <= h["last_progress_at"] <= beat):
            return None
        return dict(interrupted_at=report, controls_hashes=[_digest(p) for p in files])
    except (KeyError, TypeError, ValueError, AttributeError, OSError, IndexError):
        return None


def frozen_hollow_stop(s):
    """Candidate only. Never replay an assignment in the old game process."""
    return (s.get("outcome") == "hollow_unverified" and s.get("error_detail") == "自动选牌后未确认相同战斗栏"
            and s.get("farm_profile") == "hollow" and s.get("formation_number") == 9
            and s.get("mode") == "farm_hard" and s.get("team") == 1 and s.get("starlight_preset") == "value"
            and s.get("start_floor") == s.get("max_floor") == 1 and s.get("lineup_actions") == []
            and isinstance(s.get("recovery"), dict) and s["recovery"].get("hollow_controls") is True)


def _frozen_hollow_checkpoint(source, s, h):
    """Bind a no-progress stop to the original deployment, pack and unchanged pre/post frames."""
    import cv2
    import numpy as np

    from scripts.ops.mirror_credit import _digest

    try:
        prior = s["recovery"]
        if not re.fullmatch(r"farm_\d{8}_\d{6}", prior["source"]) or prior["source"] >= source.name:
            return None
        first = source.parent / prior["source"]
        if not unassigned_hollow_stop(read_json(first / "cycle_summary.json")):
            return None
        old = checkpoint(first, "farm_hard", 1, "value")
        pack = _selected_pack(first, 1)
        last, = s["battle_events"]
        opening = last["farm_opening"]
        if (not pack or not old.get("hollow_controls") or prior != read_json(source / "recovery.json")
                or any(prior.get(k) != v for k, v in old.items()) or prior["attempt"] != 1
                or prior["resumed_scene"] != "battle" or s["advisor_source"] != first.name
                or s["entry_starlight"] != old["entry_starlight"] or s["gift_systems"] != ["poise", "sinking"]
                or s["modules_before"] != old["modules_before"] or h["modules_before"] != old["modules_before"]
                or any(s.get(k) is not None for k in ("modules_after", "modules_consumed", "starlight_after"))
                or h["scene"] != "battle" or h["progress_seq"] != 1 or h["detail"] != "Cycle started"
                or last["floor"] != 1 or last["interrupted_by"] != "hollow_unverified"
                or last["last_wave_turn"] != [1, 1, 1] or last["recent_wave_turns"] != [[1, 1, 1]]
                or last.get("unconfirmed_wave_turn") or last["exit_scene"] or last["deadline_reached"]
                or any(last[k] != 0 for k in ("progress_updates", "verified_advances", "battle_restarts"))
                or last["wave_rosters"] != [dict(attempt=1, wave=1, first_turn=1, last_turn=1,
                                                first_visible=1, last_visible=1)]
                or opening["actions"] != [] or opening["ego"] != "空洞" or opening["floor"] != 1):
            return None
        files = [source / name for name in ("recover_battle_1.png", "recover_battle_2.png", "recovery.json",
                                            "resume_before.png", "last_progress.json", "hollow_assignment_空洞.png",
                                            "cycle_summary.json")]
        if source.is_symlink() or any(p.is_symlink() or not p.is_file() for p in files):
            return None
        one, two, receipt, start, beat, end, report = (p.stat().st_mtime for p in files)
        if not (old["interrupted_at"] <= one <= two <= prior["confirmed_at"] <= start <= h["started_at"]
                <= h["last_progress_at"] <= h["last_touch_at"] <= beat <= end <= report <= beat + 30
                and two <= receipt <= start and 3 <= end - one <= 30):
            return None
        ref = cv2.imread(str(first / "hollow_controls_空洞.png"))
        still = cv2.imread(str(files[0]))
        between = [p for p in source.parent.glob("farm_*") if first < p < source and p.is_dir()]
        if (not _unassigned_solo_frame(still, ref) or len(between) > 1
                or (between and not _rejected_solo_probe(between[0], old, ref))
                or not all(np.array_equal(still, cv2.imread(str(files[i]))) for i in (1, 3, 5))):
            return None
        # This pack's selection key omits 之物. Both save screens must show the full title.
        title = "当斩之物" if pack == "当斩" else pack
        return dict(interrupted_at=report, confirmed_pack=title, original_farm=first.name,
                    frozen_hashes=[_digest(p) for p in files])
    except (KeyError, TypeError, ValueError, AttributeError, OSError, IndexError, RecoveryDenied):
        return None


def _recheck_refused_skill(source: Path, s: dict, h: dict) -> dict:
    """Fill an absent after-balance only in memory, from both original lobbies."""
    from scripts.ops.mirror_credit import _offer_region, _unchanged_drive_balance

    try:
        if (not push_matches(s) or s.get("starlight_preset") != "full_3"
                or s.get("outcome") != SKILL_REFUSAL or s.get("modules_after") is not None
                or s.get("modules_consumed") is not None or s.get("starlight_after") is not None
                or s.get("start_floor") != 0 or s.get("recovery") or h.get("scene") != "shop"
                or h["floor"] != s["max_floor"] or type(s["modules_before"]) is not int
                or s["modules_before"] < 10 or h["modules_before"] != s["modules_before"]
                or source.is_symlink() or (source / "unverified_after.png").exists()):
            return s
        refusal = s["floor_decisions"][-1]["shops"][-1]["skill_refusal"]
        files = [source / name for name in ("lobby_before.png", "skill_refusal_choice_frame.png",
                                            "skill_refusal_quote_frame.png", "lobby_after.png", "cycle_summary.json")]
        game = current_game_start()
        if (not game or refusal["choice_frame"] != files[1].name or refusal["quote_frame"] != files[2].name
                or any(p.is_symlink() or not p.is_file() for p in files)):
            return s
        before, choice, quote, after, report = [p.stat().st_mtime for p in files]
        stop = s["interrupted_at"]
        if not (game <= before <= h["started_at"] <= before+30 and h["started_at"] <= h["last_touch_at"]
                <= choice <= quote <= stop <= after <= report and stop-choice <= 10
                and after-stop <= 30 and report-after <= 5):
            return s
        digits = _offer_region(files[3], (854, 1245, 976, 1315), strict=True)
        if digits != [str(s["modules_before"])]:
            return s
        verified = dict(s, modules_after=int(digits[0]))
        if (skipped_skill_quote(verified) and _unchanged_drive_balance([files[0], files[3]], verified["modules_after"])
                and game == current_game_start()):
            return verified
    except (AttributeError, KeyError, IndexError, OSError, RuntimeError, TypeError, ValueError):
        pass
    return s


def _theme_reload_pack(source, saved, heartbeat, floor):
    """A hard-limit retry can straddle the verified handoff just after pack selection."""
    from scripts.ops.mirror_decisions import compact_decisions
    from scripts.ops.mirror_report import _reload_chain

    try:
        if (source.is_symlink() or saved.get("opening_cost") != 0 or saved.get("start_floor") != floor
                or not push_matches(saved) or saved.get("modules_after") is not None
                or saved.get("starlight_after") is not None or saved.get("modules_consumed") is not None
                or heartbeat.get("modules_before") != saved.get("modules_before")):
            return None
        prior = _previous_run(source)
        if (not prior or prior.is_symlink() or prior.name != saved.get("advisor_source")
                or any((path / name).is_symlink() for path in (source, prior)
                       for name in ("floor_decisions.json", "cycle_summary.json", "last_progress.json", "resume_before.png"))
                or _reload_chain(source, saved)[-1:] != [prior]):
            return None
        before = read_json(prior / "cycle_summary.json")
        landed = (source / "resume_before.png").stat().st_mtime
        if (read_json(prior / "last_progress.json").get("scene") != "theme_pack"
                or not landed <= heartbeat["started_at"] <= landed + 30
                or not isinstance(saved.get("owned_gifts"), list) or not isinstance(saved.get("trial_ledger"), dict)
                or any(before.get(key) != saved[key] for key in ("owned_gifts", "trial_ledger"))):
            return None
        rows = compact_decisions(source)
        if (rows != saved.get("floor_decisions") or len(rows) != 1 or rows[0]["floor"] != floor
                or rows[0]["pack_screens"] or rows[0]["pack_exit"] or rows[0]["last_pack"]
                or not rows[0]["routes"]):
            return None
        return _selected_pack(prior, floor)
    except (KeyError, TypeError, ValueError, OSError, IndexError):
        return None


def _last_unlabelled_turn(source, saved, heartbeat, event, marker):
    """Keep a partial TURN separate from verified wave progress. It cannot renew any clock."""
    if saved.get("outcome") != "stuck_battle_timeout" or not isinstance(marker, list) or len(marker) != 3:
        return None
    try:
        floor = heartbeat["floor"]
        wave, total, number = marker
        detail = re.fullmatch(rf"floor {floor} turn_submit #(\d+)", heartbeat["detail"])
        log = source.with_suffix(".log")
        if (not detail or floor < 11 or saved.get("modules_consumed") is not None
                or not push_matches(saved, exact=True) or saved.get("modules_after") is not None
                or heartbeat["scene"] != "extreme_battle" or heartbeat["battle"]["battle_restarts"] != 0
                or not all(type(n) is int for n in marker) or not 2 <= wave == total <= 9 or not 1 <= number <= 997
                or event["floor"] != floor or event["last_wave_turn"] != marker or event["battle_restarts"] != 0
                or event["attempt_advances"] < 2 or event.get("interrupted_by") or event.get("exit_scene")
                or event["deadline_kind"] != "hard_limit" or event["hard_limit_remaining_sec"] != 0
                or event["deadline_reached"] is not True or event["stalled"] is not True
                or not 0 <= saved["interrupted_at"] - heartbeat["last_progress_at"] <= 180
                or source.is_symlink() or log.is_symlink() or not log.is_file() or log.stat().st_size > 8_000_000):
            return None
        prior, last = event["clash_observations"][-2:]
        if (prior["marker"] != marker or last["marker"] is not None
                or prior["departed"] is not True or last["departed"] is not True):
            return None
        # A controller sequence number is not a game TURN. Require the unique
        # assignment record immediately before the matching submit heartbeat.
        prefix = f"[INFO] [ExtremeBattle F{floor} T{detail[1]}] cols="
        line, = (row for row in log.read_text(encoding="utf-8").splitlines() if row[10:].startswith(prefix))
        times = {time.strftime("[%H:%M:%S]", time.localtime(heartbeat["last_progress_at"] - i)) for i in range(16)}
        if line[:10] in times and line.endswith(f" tier=extreme (wave=? game_turn={number + 1})"):
            return number + 1
    except (AttributeError, IndexError, KeyError, TypeError, OSError, OverflowError, ValueError):
        pass
    return None


def _describe_interruption(source, mode, team, preset, s, h):
    from scripts.ops import mirror_noir_opening

    if mirror_noir_opening.stopped(s):
        return mirror_noir_opening.describe(source, s, h, mode, team, preset)
    floor, pack_left = h.get("floor"), None
    if floor == 14 and s.get("max_floor") == 15 and s.get("outcome") == "timeout":
        from scripts.ops.mirror_pack_cutoff import pending

        pack_left = pending(source, s, h)
        if pack_left is not None:
            floor = 15
    origin = {}
    watchdog = s.get("outcome") == "stuck_stale_heartbeat"
    shop_stop = watchdog and h.get("scene") == "shop"
    event_stop = watchdog and not shop_stop
    if watchdog:
        s, origin = _watchdog_interruption(source, s, h, scene="shop" if shop_stop else "event")
    elif mode == "farm_hard":
        event_stop = _farm_event_timeout(source, s, h)
    panel = None
    marker = (h.get("battle") or {}).get("last_wave_turn")
    if s.get("outcome") == "stuck_repeated_battle":
        stats = s.get("telemetry")
        if isinstance(stats, dict) and stats.get("defeats") == 1:
            s, panel, marker = _defeat_retry_checkpoint(source, s, h)
        else:
            s, panel, marker = _stalled_battle_interruption(source, s, h)
    if unassigned_hollow_stop(s):
        proof = _unassigned_hollow_checkpoint(source, s, h)
        if not proof:
            raise RecoveryDenied("未核实九队首领战在首次操作前停止")
        s = dict(s, interrupted_at=proof["interrupted_at"])
        origin = {}
        panel, marker = "hollow_controls", [1, 1, 1]
    elif frozen_hollow_stop(s):
        frozen = _frozen_hollow_checkpoint(source, s, h)
        if not frozen:
            raise RecoveryDenied("九队选牌前后画面、回合或原编队不一致")
        s = dict(s, interrupted_at=frozen["interrupted_at"])
        panel, marker = "hollow_restart", [1, 1, 1]
    if s.get("outcome") == SKILL_REFUSAL and mode == "endless_15f":
        s = _recheck_refused_skill(source, s, h)
        origin = _reload_origin(source, s, h) or {}
        s = s | origin
    paused = _paused_skill_stop(source, s, h) if s.get("outcome") == SKILL_REFUSAL and mode == "endless_15f" else None
    if mode == "farm_hard" and s.get("outcome") == SKILL_REFUSAL and s.get("modules_after") is None:
        paused = _farm_quote_stop(source, s, h)
    skip_skill = bool(paused) or skipped_skill_quote(s)
    if (
        (not skip_skill and not event_stop and not shop_stop and not panel
         and (s.get("outcome") == SKILL_REFUSAL or s.get("outcome") not in INTERRUPTED))
        or (skip_skill and h.get("scene") != "shop")
        or mode not in ("farm_hard", "endless_15f")
        or (team not in (1, 2) if mode == "farm_hard" else not push_matches(s))
        or (s.get("mode"), s.get("team"), s.get("starlight_preset")) != (mode, team, preset)
        or type(floor) is not int
        or not 1 <= floor <= (5 if mode == "farm_hard" else 15)
        or s.get("max_floor") != floor
        or not h.get("last_progress_at")
    ):
        raise RecoveryDenied("中断记录、楼层或队伍不匹配")
    before, after = s.get("modules_before"), s.get("modules_after")
    if after is not None and (after < 10 or (before is not None and before > after)):
        raise RecoveryDenied("模块不足或已扣除结算费用")
    prior = s.get("recovery") or {}
    count = prior.get("attempt", 0) if prior.get("floor") == floor else 0
    if type(count) is not int or count < 0 or (skip_skill and count):
        raise RecoveryDenied("同一层续局次数已达上限")
    pack = _selected_pack(source, floor) if floor > 5 or (event_stop and floor == 2 and mode == "endless_15f") else None
    shop = {}
    if s.get("outcome") == FUSION_STOP:
        if not push_matches(s) or preset != "full_3" or (floor <= 5 and floor not in (2, 4, 5)):
            raise RecoveryDenied("无法核实充能合成中断的原局")
        if floor in (2, 4, 5):
            pack = _selected_pack(source, floor)
            if (count or not pack or prior or (floor == 4 and pack != "电闪雷鸣")
                    or (floor == 5 and pack != "区的奇")):
                raise RecoveryDenied("未确认低层合成原局或卡包")
            shop = _fusion_stop(source, s, h)
        elif count == 1 and not pack and prior.get("pending_charge") == "orbit":
            pack, shop = _charge_bonus_stop(source, s, h, prior)
        elif count or not pack:
            raise RecoveryDenied("无法核实充能合成中断的原局")
        else:
            shop = _fusion_stop(source, s, h)
    if shop_stop:
        if count or not pack or floor <= 5 or prior.get("skip_skill_floor") == floor:
            raise RecoveryDenied("商店超时缺少首轮无限层卡包记录")
        shop = _timed_out_shop(source, s, h)
        # The pack selection crop can clip the first glyph. Require the full title on both save screens.
        if pack == "明后贯穿而来之楔":
            pack = "黎明后贯穿而来之楔"
    if paused and pack and pack != paused["confirmed_pack"]:
        raise RecoveryDenied("原店与接续卡包不符")
    if not pack and event_stop and floor == 2 and mode == "endless_15f" and count == 1:
        pack = _resumed_event_pack(source, s, h, prior)
    if panel in ("aim_stop", "crab_six"):
        pack = prior["confirmed_pack"]
    if panel == "solo_stop":
        shop["solo_hp"] = s["solo_hp"]
    if panel == "hollow_restart":
        pack = frozen["confirmed_pack"]
        shop.update(original_farm=frozen["original_farm"], frozen_hashes=frozen["frozen_hashes"])
    # Only a battle interrupted during playback may support a new wave.
    events = s.get("battle_events")
    last = events[-1] if isinstance(events, list) and events and isinstance(events[-1], dict) else {}
    partial = _last_unlabelled_turn(source, s, h, last, marker) if mode == "endless_15f" and preset == "full_3" else None
    # A fallback retry may show TURN 1 just before the absolute deadline.
    # Keep the last confirmed turn. Only a live, stable TURN 2 may complete
    # that observation, and only on this same one-wave encounter.
    beat = h.get("battle") or {}
    pending_retry = (
        mode == "endless_15f" and preset == "full_3" and floor >= 11
        and s.get("outcome") == "stuck_battle_timeout" and h.get("scene") == "extreme_battle"
        and re.fullmatch(rf"floor {floor} fallback_turn_submit #\d+", str(h.get("detail", "")))
        and isinstance(marker, list) and len(marker) == 3 and all(type(n) is int for n in marker)
        and marker[:2] == [1, 1] and 3 <= marker[2] <= 999 and last.get("floor") == floor
        and last.get("last_wave_turn") == marker and last.get("deadline_kind") == "hard_limit"
        and last.get("deadline_reached") is True and last.get("stalled") is True and not last.get("exit_scene")
        and last.get("hard_limit_remaining_sec") == 0 and not last.get("interrupted_by")
        and type(last.get("battle_restarts")) is int and last["battle_restarts"] >= 1
        and last["battle_restarts"] == beat.get("battle_restarts")
        and last.get("unconfirmed_wave_turn") == beat.get("unconfirmed_wave_turn") == [1, 1, 1]
        and isinstance(last.get("recent_wave_turns"), list) and last["recent_wave_turns"][-2:] == [marker, [1, 1, 1]]
        and type(s.get("interrupted_at")) in (float, int) and type(h["last_progress_at"]) in (float, int)
        and 0 <= s["interrupted_at"] - h["last_progress_at"] <= 180
    )
    if pending_retry and not pack:
        pack = _theme_reload_pack(source, s, h, floor)
        pending_retry = bool(pack)
    transition = (mode == "endless_15f" and s.get("outcome") == "timeout" and h.get("scene") == "extreme_battle"
                  and last.get("floor") == floor and last.get("interrupted_by") == "cycle_timeout"
                  and last.get("deadline_reached") is False and last.get("last_wave_turn") == marker
                  and type(last.get("attempt_advances")) is int and last["attempt_advances"] >= 2
                  and type(s.get("interrupted_at")) in (float, int)
                  and 0 <= s["interrupted_at"] - h["last_progress_at"] <= 180)
    result = dict(
        source=source.name,
        **({"pack_left": pack_left} if pack_left is not None else {}),
        **({"submitted_turn_only": partial} if partial else {}),
        **({"cycle_playback": True} if transition else {}),
        **({"pending_retry": True} if pending_retry else {}),
        **(paused or ({"confirmed_pack": pack} if pack else {})),
        **({"event_stop": True} if event_stop else {}),
        **shop,
        **({panel: s[panel] if panel == rejoin.KIND else True} if panel else {}),
        **({"retry_remaining": last["hard_limit_remaining_sec"]} if panel == "defeat_retry" else {}),
        **({"controls_hashes": proof["controls_hashes"]} if panel == "hollow_controls" else {}),
        **({"crab_hp": s["crab_hp"]} if panel == "crab_stop" else {}),
        **({"opening_source": origin["opening_source"]} if origin else {}),
        **({"skill_balance": s["floor_decisions"][-1]["shops"][-1]["skill_refusal"]["before"]}
           if skip_skill and mode == "endless_15f" else {}),
        mode=mode, team=team, preset=preset, floor=floor, attempt=count + 1,
        entry_starlight=s.get("entry_starlight"), interrupted_at=s.get("interrupted_at"),
        last_progress_at=h["last_progress_at"], started_at=h.get("started_at"), last_scene=h.get("scene"),
        skip_skill_floor=floor if skip_skill or shop_stop or shop.get("fusion_stop")
        or prior.get("skip_skill_floor") == floor else None,
        modules_before=before,
        **mirror_farm_stage.marker_fields(source, s, h, marker),
    )
    if floor == 15 and marker == [1, 2, 8]:
        from scripts.ops.mirror_charge_status import counted
        return counted(source, result)
    return result


def _resumed_event_pack(source, summary, heartbeat, prior):
    """A resumed event has no second pack selection. Verify its original receipt and selection."""
    previous = _previous_run(source)
    if (not previous or prior.get("team") not in (2, 3) or summary.get("team", prior["team"]) != prior["team"]
            or previous.name != summary.get("advisor_source") or previous.name != prior.get("source")
            or prior.get("confirmed_pack") != "地狱鸡" or prior.get("resumed_scene") != "event"
            or prior.get("event_stop") is not True or prior != read_json(source / "recovery.json")
            or summary.get("modules_before") != prior.get("modules_before")
            or summary.get("entry_starlight") != prior.get("entry_starlight")
            or type(prior.get("confirmed_at")) not in (int, float)
            or not 0 <= heartbeat["started_at"] - prior["confirmed_at"] <= 30
            or read_json(source / "floor_decisions.json").get("floors") != []):
        return None
    # Resolve the original first interruption, never an unbounded chain of resumes.
    if (read_json(previous / "cycle_summary.json").get("recovery")
            or _selected_pack(previous, 2) != prior["confirmed_pack"]):
        return None
    try:
        receipt = checkpoint(previous, "endless_15f", prior["team"], "full_3")
    except RecoveryDenied:
        return None
    if receipt.get("event_stop") and all(prior.get(k) == v for k, v in receipt.items()):
        return prior["confirmed_pack"]
    return None


def restore_advisor(advisor, source: Path, out_dir: Path, info: dict) -> bool:
    """Carry the advisor's observations only after an independently verified save landing."""
    times = [info.get(k) for k in ("started_at", "last_progress_at", "confirmed_at")]
    if (source == out_dir or source.parent != out_dir.parent or source.name != info.get("source")
            or info.get("resumed_scene") not in ({"deployment"} if info.get("noir_deployment") else {"shop", "battle", "mirror_map", "event", "theme_pack"})
            or type(info.get("entry_starlight")) is not int or info["entry_starlight"] < 0
            or not all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in times)
            or not times[0] <= times[1] <= times[2]
            or read_json(out_dir / "recovery.json") != info):
        return False
    if info.get("repair"):
        return mirror_repair.restore(advisor, source, out_dir, info)
    # Verify a recorded landing without requesting another attempt.
    saved = read_json(source / "cycle_summary.json")
    heartbeat = read_json(source / "last_progress.json")
    try:
        expected = _describe_interruption(source, info["mode"], info["team"], info["preset"], saved, heartbeat)
    except (RecoveryDenied, KeyError, TypeError, AttributeError):
        return False
    if ((expected["attempt"] > MAX_SAME_FLOOR and not farm_doll.confirmed_history(source, saved, heartbeat, info))
            or ("pack_left" in expected) != (info.get("resumed_scene") == "theme_pack")
            or any((k in info) != (k in expected) for k in ("pack_left", "noir_deployment"))
            or any(info.get(key) != value for key, value in expected.items())):
        return False
    if not _restore_history(advisor, saved):
        return False
    _restore_fusion_history(advisor, source, info["floor"])
    _restore_selected_pack(advisor, source, info["floor"])
    if (info["mode"] == "endless_15f" and info["team"] in (2, 3)
            and hasattr(advisor, "exhausted_s1") and source.parent.name == "mirror_loop"):
        from scripts.ops.mirror_endurance import restore_decisions

        restore_decisions(advisor, source, info["floor"])
    if (expected.get("noir_opening") or expected.get("pending_retry") or info.get("aim_stop") or info.get("paused_quote") or info.get("charge_bonus") or info.get("hollow_restart") or (
            info.get("event_stop") and info.get("confirmed_pack"))) and not advisor.current_pack_name:
        advisor.current_pack_name = info["confirmed_pack"]
        advisor.confirmed_pack = (info["floor"], info["confirmed_pack"])
    return True


def _restore_selected_pack(advisor, source, floor):
    """Restore only the source's own confirmed selection for the resumed floor."""
    if not getattr(advisor, "current_pack_name", "") and (name := _selected_pack(source, floor)):
        advisor.current_pack_name = name
        advisor.confirmed_pack = (floor, name)


def _selected_pack(source, floor):
    from scripts.ops.mirror_decisions import compact_decisions

    rows = compact_decisions(source)
    if not rows or rows[-1]["floor"] != floor:
        return
    pick, exit_record = rows[-1].get("last_pack"), rows[-1].get("pack_exit")
    if not isinstance(pick, dict) or not isinstance(exit_record, dict):
        return
    name = exit_record.get("title")
    if (exit_record.get("left_screen") is True and pick.get("refresh") is False
            and isinstance(name, str) and name == pick.get("candidate") and name == name.strip()
            and 1 < len(name) < 48 and name.lower() not in ("unknown", "未知")):
        return name


def valid_trial_ledger(template, ledger):
    def valid_stat(key, value):
        if key == "boss_hp_pct":
            return type(value) is int and 0 < value <= 32767 and value % 10 == 0
        # Damage and HP modifiers include half percentages. Older saves use integers.
        if key in ("damage_dealt_pct", "damage_taken_pct", "max_hp_pct") and type(value) is float:
            return math.isfinite(value) and abs(value) <= 32767
        return type(value) is int and abs(value) <= 32767

    expected = template.keys()
    return (isinstance(ledger, dict) and ledger.keys() in (expected, expected | {"boss_hp_pct"})
            and all(valid_stat(key, value) for key, value in ledger.items()))


def _restore_history(advisor, saved):
    ledger = saved.get("trial_ledger")
    gifts = saved.get("owned_gifts")

    if (not valid_trial_ledger(advisor.trial_ledger, ledger)
            or not isinstance(gifts, list) or not all(isinstance(g, str) for g in gifts)
            or any(advisor.trial_ledger.values()) or advisor.owned_gifts):
        return False
    # Replace once. Never import pending inputs, attempts, warnings or an old HUD.
    advisor.trial_ledger.update(ledger)
    for gift in gifts:
        advisor.record_acquired_gift(gift, source="resume")
    return True


def _restore_fusion_history(advisor, source, floor):
    """Older runners recorded receipts only in the shop log. Call after verifying the handoff."""
    from scripts.ops.mirror_decisions import compact_decisions

    if source.is_symlink() or (source / "floor_decisions.json").is_symlink():
        return
    try:
        # These are scoring observations, never proof that a recipe is
        # ready to click. Skip pending visits and never infer a recipe result.
        observed = []
        inventory = False
        for row in compact_decisions(source, all_floors=True):
            if row["floor"] > floor:
                continue
            for visit in row["shops"]:
                if visit.get("returned") is not True:
                    continue
                inventory |= visit.get("inventory_cores") == ["第一类永动机"]
                for receipt in visit.get("fusion_prompts", []):
                    if not isinstance(receipt, dict) or receipt.get("method") not in ("normal", "aggressive", "system"):
                        continue
                    name = receipt.get("gift")
                    if isinstance(name, str) and name and name not in advisor.owned_gifts:
                        observed.append(name)
        if observed:
            from tasks.mirror.in_shop import _gift_names

            catalogue = _gift_names()
            for name in dict.fromkeys(observed):
                if name in catalogue:
                    advisor.record_acquired_gift(name, source="fusion_resume")
        if "第一类永动机" not in advisor.owned_gifts and floor >= 3:
            from scripts.ops.mirror_inventory import previous_hourglass

            if inventory or previous_hourglass(source, floor, Path(__file__).resolve().parents[2] / "recordings"):
                advisor.record_acquired_gift("第一类永动机", source="inventory_resume")
                logging.info("同局所持列表已核实第一类永动机，仅恢复观察，不补记合成")
    except (AttributeError, ImportError, KeyError, OSError, TypeError, ValueError) as exc:
        logging.warning("无法补全合成回执，保留已核实的饰品记录 %s", exc)


def _advanced_battle_history(prior, saved, beat, target, floor):
    """A stopped dispatch may have been unblocked in place. Prove a later turn, not another fight."""
    events = saved.get("battle_events")
    transitions = beat.get("recent_transitions")
    if (not managed_display.matches(os.environ.get("AALC_ISOLATED_DISPLAY"))
            or not isinstance(events, list) or not events or not isinstance(transitions, list)
            or len(transitions) < 2 or floor < 11 or not _selected_pack(prior, floor)):
        return False
    event, observed, end = events[-1], transitions[-2], transitions[-1]
    marker = event.get("last_wave_turn")
    if (not isinstance(marker, list) or len(marker) != 3 or not all(type(n) is int and n > 0 for n in marker)
            or marker[0] > marker[1] or event.get("floor") != floor or event.get("stalled") is not True
            or event.get("deadline_reached") is not False or event.get("verified_advances", 0) < 1
            or event.get("battle_restarts") != 0 or end.get("seq") != beat["progress_seq"]
            or observed.get("seq") != end["seq"] - 1 or end.get("timestamp") != beat["last_progress_at"]
            or not all(t.get("scene") == "extreme_battle" and t.get("floor") == floor for t in (observed, end))
            or not observed.get("detail", "").startswith(
                f"floor {floor} observed wave={marker[0]}/{marker[1]} game_turn={marker[2]} #")):
        return False
    wave = f"WAVE {marker[0]}/{marker[1]}"
    seen = None
    matches = 0
    for i in range(8):
        path = target / f"reload_battle_{i}.png"
        screen, rc = inspect_screen(display=managed_display.required(), save_path=path, quiet=False)
        if (rc or screen.get("scene") != "battle" or screen.get("danger_flags") != []
                or screen.get("floor_hint") not in (None, floor) or screen.get("wave_hint") not in (None, wave)
                or screen.get("saved_path") != str(path)):
            return False
        hud = _battle_hud(path)
        if (not hud or hud[0] not in (wave, "ENEMY", "FADE") or not 1 <= hud[1] - marker[2] <= 2
                or (seen is not None and seen != hud[1])):
            return False
        seen = hud[1]
        matches += int(hud[0] == wave)
        if matches == 2:
            return True
        time.sleep(.25)
    return False


def replayed_dance_page(prior, beat, target):
    """Read only. Require three long event returns and the same unfinished event on two fresh frames."""
    history = beat.get("recent_transitions")
    if (not managed_display.matches(os.environ.get("AALC_ISOLATED_DISPLAY")) or beat.get("scene") != "event"
            or beat.get("floor") != 2 or _selected_pack(prior, 2) != "地狱鸡"
            or not isinstance(history, list) or len(history) < 3
            or beat.get("last_touch_at") != beat.get("last_progress_at")):
        return False
    end = beat["last_progress_at"]
    for offset, step in enumerate(reversed(history[-3:])):
        if (not isinstance(step, dict) or step.get("scene") != "event" or step.get("floor") != 2
                or step.get("seq") != beat["progress_seq"] - offset
                or not 180 <= step.get("duration_sec", 0) <= 420
                or not 0 <= end - step.get("timestamp", 0) <= (60 if offset else 0)):
            return False
        end = step["timestamp"] - step["duration_sec"]
    if end < beat["started_at"]:
        return False
    return _live_dance_page(target, idle=False)


def _live_dance_page(target, *, idle):
    from PIL import Image

    from tasks.event import event_handling

    first = None
    for i in (1, 2):
        path = target / f"reload_event_{i}.png"
        screen, code = inspect_screen(display=managed_display.required(), save_path=path, quiet=False)
        if idle:
            if code or not managed_display.matches(screen.get("display")):
                return False
            check_screen(screen)
        if (code or screen.get("source") != "live_display" or screen.get("saved_path") != str(path)
                or screen.get("scene") != "unknown" or screen.get("danger_flags") != []
                or screen.get("floor_hint") is not None or screen.get("wave_hint") is not None
                or not any(o["text"] == "SKIP" for o in screen.get("ocr_items", []))):
            return False
        try:
            with Image.open(path) as image:
                page = event_handling.check_question(image.convert("L"))
        except OSError:
            return False
        known = page and (page[:2] == event_handling.NEEDLE_QUESTION or (
            page[1] == "narration" and ("鸡群的舞会" in page[0] or page[0] == "".join(event_handling.NEEDLE_LINES))))
        if (not known
                or (first and (first[:2] != page[:2] or not 0 < page[2] - first[2] <= 300))):
            return False
        first = page
    return True


def _route_boss_history(source: Path, saved: dict, beat: dict, game: float, *, terminal: bool = False) -> dict | None:
    """Reconcile one interrupted route dispatch, only after its boss was played.

    The old coordinator could observe a completed route, then retire the runner
    during the first battle touch. The next segment started with empty history.
    Rebuild observations in memory, never synthesize a payment or retry receipt.
    """
    prior = _previous_run(source)
    scenes = ("extreme_battle",) if terminal else ("theme_pack", "shop")
    if (not prior or not game or source.parent.name != "mirror_loop"
            or not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", source.name)
            or any(path.is_symlink() for root in (source, prior) for path in (
                root, root / "last_progress.json", root / "cycle_summary.json", root / "floor_decisions.json",
                root / "resume_before.png", root / "recovery.json"))
            or (source / "recovery.json").exists() or (source / "starlight_entry.png").exists()
            or saved.get("recovery") or saved.get("advisor_source") or saved.get("trial_sources") != []
            or saved.get("entry_starlight") is not None or saved.get("modules_before") is not None
            or beat.get("modules_before") is not None or beat.get("scene") not in scenes):
        return None
    origin = read_json(prior / "cycle_summary.json")
    old = read_json(prior / "last_progress.json")
    receipt = read_json(prior / "recovery.json")
    previous = _previous_run(prior)
    floor = saved["start_floor"]
    if (not previous or previous.is_symlink() or not 11 <= floor < beat["floor"] <= 15
            or type(origin["modules_before"]) is not int or origin["modules_before"] < 10
            or type(origin["entry_starlight"]) is not int or origin["entry_starlight"] < 1100
            or origin["outcome"] != "running" or origin.get("modules_after") is not None
            or saved["outcome"] != ("hopeless_forfeit_failed" if terminal else "running")
            or saved.get("modules_after") != (origin["modules_before"] if terminal else None)
            or any(not push_matches(row, exact=True) or row["team"] != saved["team"]
                   or row["starlight_preset"] != "full_3"
                   or any(row.get(k) is not None for k in ("starlight_after", "modules_consumed"))
                   for row in (origin, saved))
            or origin.get("recovery") != receipt or receipt["source"] != previous.name
            or origin["advisor_source"] != previous.name or receipt.get("resumed_scene") != "shop"
            or receipt.get("fusion_stop") is not True or not origin["start_floor"] == receipt["floor"] < floor
            or origin["modules_before"] != old["modules_before"] or not 0 <= old["started_at"] - receipt["confirmed_at"] <= 30
            or any(origin[k] != receipt[k] for k in ("team", "modules_before", "entry_starlight"))
            or any(receipt.get(k) != v for k, v in checkpoint(previous, "endless_15f", saved["team"], "full_3").items())):
        return None
    transition = old["recent_transitions"][-1]
    landing = source / "resume_before.png"
    stamp = landing.stat().st_mtime
    decision = read_json(prior / "floor_decisions.json")
    row = decision["floors"][-1]
    route = row["routes"][-1]
    fight = saved["battle_events"][0]
    if (old.get("scene") != "extreme_battle" or old.get("battle")
            or transition["scene"] != "search_road" or transition["seq"] != old["progress_seq"]
            or not transition["floor"] == old["floor"] == row["floor"] == fight["floor"] == floor
            or not game <= old["started_at"] <= transition["timestamp"] == old["last_progress_at"]
            < old["last_touch_at"] <= stamp <= beat["started_at"] <= old["last_progress_at"] + 30
            or old["last_touch_at"] - old["last_progress_at"] > 15 or stamp - old["last_touch_at"] > 5
            or decision["run"] != prior.name or route["path"] != ["boss"] or route["enter_clicked"] is not True
            or not _selected_pack(prior, floor) or fight.get("stalled") is not False
            or fight["battle_restarts"] != 0 or fight["verified_advances"] < 1
            or fight["last_wave_turn"][:2] != [1, 1] or fight["last_wave_turn"][2] <= 1
            or _battle_hud(landing) != ("WAVE 1/1", 1) or old != read_json(prior / "last_progress.json")
            or origin != read_json(prior / "cycle_summary.json") or decision != read_json(prior / "floor_decisions.json")):
        return None
    from module.expert.mirror_advisor import _empty_trial_ledger

    template = _empty_trial_ledger()
    earlier, later = origin["trial_ledger"], saved["trial_ledger"]
    if any(not valid_trial_ledger(template, ledger) for ledger in (earlier, later)):
        return None
    combined = {k: earlier.get(k, 0) + later.get(k, 0) for k in earlier.keys() | later.keys()}
    if not valid_trial_ledger(template, combined) or any(
            not isinstance(row["owned_gifts"], list) or not all(isinstance(x, str) and x for x in row["owned_gifts"])
            for row in (origin, saved)):
        return None
    return dict(saved, modules_before=origin["modules_before"], entry_starlight=origin["entry_starlight"],
                trial_ledger=combined, owned_gifts=list(dict.fromkeys(origin["owned_gifts"] + saved["owned_gifts"])))


def reload_memory_ready(source: Path) -> bool:
    """Keep a live runner if the next process would lose the opening and the ledger."""
    from module.expert.mirror_advisor import _empty_trial_ledger

    try:
        saved = read_json(source / "cycle_summary.json")
        beat = read_json(source / "last_progress.json")
        game = current_game_start()
        receipt = saved.get("recovery")
        if (source.is_symlink() or source.parent.name != "mirror_loop"
                or not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", source.name)
                or not game or not game <= beat["started_at"] <= beat["last_progress_at"]
                or beat["scene"] not in ("theme_pack", "shop") or beat["last_touch_at"] != beat["last_progress_at"]
                or not push_matches(saved) or saved.get("starlight_preset") != "full_3" or saved.get("outcome") != "running"
                or saved.get("modules_after") is not None or saved.get("starlight_after") is not None
                or beat != read_json(source.parent.parent / "latest_progress.json")
                or not valid_trial_ledger(_empty_trial_ledger(), saved["trial_ledger"])
                or not isinstance(saved["owned_gifts"], list) or not all(isinstance(s, str) for s in saved["owned_gifts"])
                or (receipt and (receipt != read_json(source / "recovery.json") or not receipt.get("confirmed_at")
                                 or receipt.get("entry_starlight") != saved["entry_starlight"]))):
            return False
        if saved.get("modules_before") is None:
            return _route_boss_history(source, saved, beat, game) is not None
        return (type(saved["modules_before"]) is int and saved["modules_before"] >= 10
                and saved["modules_before"] == beat.get("modules_before")
                and type(saved["entry_starlight"]) is int and saved["entry_starlight"] >= 1100)
    except (OSError, TypeError, ValueError, KeyError, IndexError, AttributeError, RuntimeError):
        return False


def restore_reload(advisor, out_dir, floor, *, team=2):
    """Read an adjacent 15F handover before the new runner publishes its first heartbeat.

    No gameplay input, new bonus selection, or retry permission is granted here.
    A manual resume without complete evidence keeps its normal empty history.
    """
    try:
        if (out_dir.parent.name != "mirror_loop" or not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", out_dir.name)
                or not 1 <= floor <= 15 or (out_dir / "last_progress.json").exists()):
            return None
        prior = _previous_run(out_dir)
        if not prior:
            return None
        saved = read_json(prior / "cycle_summary.json")
        beat = read_json(prior / "last_progress.json")
        latest = out_dir.parent.parent / "latest_progress.json"
        if saved.get("outcome") == "stuck_stale_heartbeat" and beat.get("scene") == "event":
            from scripts.ops.mirror_rejoin import rejoined_map

            game = current_game_start()
            landing = out_dir / "resume_before.png"
            match = rejoined_map(prior, landing, saved, beat, floor, team, game, time.time(), _selected_pack(prior, floor))
            if (not match or current_game_start() != game or beat != read_json(latest)
                    or _previous_run(out_dir) != prior or saved != read_json(prior / "cycle_summary.json")
                    or time.time() - landing.stat().st_mtime > 30 or not _restore_history(advisor, saved)):
                return None
            before, pack = match
            _restore_fusion_history(advisor, prior, floor)
            advisor.current_pack_name = pack
            advisor.confirmed_pack = (floor, pack)
            return dict(source=prior.name, entry_starlight=saved["entry_starlight"], modules_before=before,
                        skip_skill_floor=None)
        if (saved.get("outcome") != "running" or saved.get("mode") != "endless_15f"
                or not push_matches(saved) or saved.get("team") != team or saved.get("starlight_preset") != "full_3"
                or saved.get("modules_after") is not None or saved.get("starlight_after") is not None
                or not beat or beat != read_json(latest) or beat.get("floor") != floor
                or beat.get("scene") not in {"shop", "theme_pack", "search_road", "extreme_battle", "event"}
                or beat.get("progress_seq", 0) < 2 or beat.get("last_touch_at") != beat.get("last_progress_at")):
            return None
        before, balance = saved.get("modules_before"), saved.get("entry_starlight")
        game, stop = current_game_start(), beat["last_progress_at"]
        landing = (out_dir / "resume_before.png").stat().st_mtime
        battle = beat["scene"] == "extreme_battle"
        event = beat["scene"] == "event"
        limit = 900 if battle else 240 if event else 30
        history = saved
        if before is None:
            history = _route_boss_history(prior, saved, beat, game)
            if not history or current_game_start() != game:
                return None
            before, balance = history["modules_before"], history["entry_starlight"]
        elif before != beat.get("modules_before"):
            return None
        if (type(before) is not int or before < 10 or type(balance) is not int or balance < 1100 or not game
                or not game <= beat["started_at"] <= stop <= landing <= time.time() <= stop + limit):
            return None
        recovery = saved.get("recovery") or {}
        if recovery and (recovery != read_json(prior / "recovery.json") or not recovery.get("confirmed_at")
                         or recovery.get("entry_starlight") != balance):
            return None
        if battle and (time.time() > landing + 30 or not _advanced_battle_history(prior, saved, beat, out_dir, floor)
                       or current_game_start() != game or time.time() > landing + 30):
            return None
        if event and (time.time() > landing + 30 or not replayed_dance_page(prior, beat, out_dir)
                      or current_game_start() != game or time.time() > landing + 30):
            return None
        if saved != read_json(prior / "cycle_summary.json") or beat != read_json(latest):
            return None
        if not _restore_history(advisor, history):
            return None
        if history is not saved:
            logging.info("已核实寻路进战交接，合并两段饰品及苦难记录，未重放任何操作")
        _restore_fusion_history(advisor, prior, floor)
        _restore_selected_pack(advisor, prior, floor)
        if push_matches(saved, exact=True) and history is saved:
            from scripts.ops.mirror_endurance import restore_closed_stock
            from scripts.ops.mirror_report import _reload_chain

            restore_closed_stock(advisor, prior, floor)
            for retired in _reload_chain(prior, saved):
                if push_matches(read_json(retired / "cycle_summary.json"), exact=True):
                    restore_closed_stock(advisor, retired, floor)
        return dict(source=prior.name, entry_starlight=balance, modules_before=before,
                    skip_skill_floor=floor if recovery.get("skip_skill_floor") == floor else None)
    except (OSError, TypeError, ValueError, KeyError, IndexError, AttributeError, RuntimeError):
        return None


def save_advisor_changes(advisor, summary: dict, out_dir: Path) -> None:
    """Preserve scoring history in the running report, without writing on every frame."""
    if (summary.get("outcome") != "running" or
            (summary.get("trial_ledger") == advisor.trial_ledger and summary.get("owned_gifts") == advisor.owned_gifts)):
        return
    snapshot = dict(trial_ledger=dict(advisor.trial_ledger), owned_gifts=list(advisor.owned_gifts))
    try:
        write_json(out_dir / "cycle_summary.json", {**summary, **snapshot})
    except OSError as exc:
        logging.warning("无法保存续局决策记录，下次采样重试 %s", exc)
    else:
        summary.update(snapshot)


def _words(screen):
    return [item["text"].replace(" ", "") for item in screen["ocr_items"]]


def _event_panel(info, screen):
    check_screen(screen)
    if (screen.get("scene") != "event_choice" or screen.get("floor_hint") not in (None, info["floor"])
            or screen.get("wave_hint") or not screen.get("image_size")):
        return None
    w, h = screen["image_size"]
    if h < 720 or abs(w / h - 16 / 9) > .02:
        return None
    anchors = {"选择一位罪人来进行判定": (1932, 637), "预计数值": (2133, 753), "SKIP": (2270, 1297)}
    found = set()
    prompts = []
    for item in screen["ocr_items"]:
        label = item["text"].replace(" ", "").rstrip("：:")
        x, y = item["cx"] * 2560 / w, item["cy"] * 1440 / h
        if not .9 <= (item.get("score") or 0) <= 1:
            continue
        if label in anchors:
            px, py = anchors[label]
            if label in found or abs(x - px) > 75 or abs(y - py) > 40:
                return None
            found.add(label)
        if 1450 < x < 2280 and 345 < y < 432 and label.endswith(("?", "？")):
            prompts.append(label)
    return prompts[0] if found == anchors.keys() and len(prompts) == 1 else None


def _moving_intro(screen):
    """An event can stop before any portraits appear. No input is issued by this check."""
    if (screen.get("scene") != "unknown" or screen.get("floor_hint") is not None
            or screen.get("wave_hint") or not screen.get("image_size")):
        return None
    w, h = screen["image_size"]
    if h < 720 or abs(w / h - 16 / 9) > .02:
        return None
    rec = skip = 0
    clock = None
    lines = []
    affinity = question = None
    mansion_icons = False
    for item in screen["ocr_items"]:
        label = item["text"].replace(" ", "")
        x, y = item["cx"] * 2560 / w, item["cy"] * 1440 / h
        if (x < 260 and y < 160) or (label == "CUSTOMLANGUAGE" and x > 2300 and y > 1390):
            continue
        # The full-screen reader may join one icon to both intact names.
        # This only permits a second observation and resuming the controller.
        # The action path independently crops the names on fresh frames.
        if 1680 < x < 2050 and 252 < y < 335 and affinity is None:
            # The mansion's two icons joined both names in the full-screen read.
            # Only this prompt can use that observation. The action path checks
            # the printed names independently on two new frames.
            if label == "馨必色欲/暴食有利" and .80 <= (item.get("score") or 0) <= 1:
                mansion_icons = True
                affinity = "色欲/暴食有利"
                continue
            sin = r"(?:暴怒|色欲|怠惰|暴食|忧郁|傲慢|嫉妒)"
            pair = re.fullmatch(rf"[一-鿿]?({sin}/{sin}有利)", label)
            if not pair or not .85 <= (item.get("score") or 0) <= 1:
                return None
            affinity = pair[1]
            continue
        if not .9 <= (item.get("score") or 0) <= 1:
            return None
        if label == "REC" and 1130 < x < 1280 and 235 < y < 330:
            rec += 1
        elif label == "SKIP" and 2180 < x < 2350 and 1240 < y < 1350:
            skip += 1
        elif 160 < x < 365 and 235 < y < 330 and clock is None:
            stamp = re.fullmatch(r"00:00:([0-5][0-9])[:.]([0-9]{2})", label)
            if not stamp:
                return None
            clock = int(stamp[1]) * 100 + int(stamp[2])
        elif 135 < x < 1220 and 655 < y < 1010:
            lines.append(label)
        elif 1650 < x < 2070 and 346 < y < 430 and question is None:
            question = label.replace("?", "？")
        else:
            return None
    if rec != 1 or skip != 1 or clock is None:
        return None
    if question is not None or affinity is not None:
        if lines or not affinity:
            return None
        if question == "应该让谁完成？":
            return ((question, affinity), clock) if affinity == "色欲/暴食有利" else None
        if mansion_icons or question not in {"应该让谁去呢？", "让谁去交谈？", "让哪位罪人靠近？", "让哪位罪人带上礼物？"}:
            return None
        return (question, affinity), clock
    text = "".join(lines)
    if (not 1 <= len(lines) <= 6
            or not re.fullmatch(r"[一-鿿，。、“”…！]{10,160}[。！”]", text)
            or any(k in text for k in ("取消", "消耗", "退出", "选择"))):
        return None
    return text, clock


def pending_sapling_ready(info, display, *, initial=None):
    """Verify the exact panel twice without input. The runner verifies disabled colors before cancelling."""
    start = current_game_start()
    if (not info.get("sapling_stop") or not managed_display.matches(display) or info.get("floor") != 15
            or not start or start > (info.get("started_at") or 0)):
        return False
    for i in range(2):
        if not i and initial is not None:
            screen = initial
        else:
            screen, rc = inspect_screen(display=display, no_save=True, quiet=False)
            if rc:
                return False
        check_screen(screen)
        if screen.get("scene") not in ("unknown", "battle") or screen.get("floor_hint") not in (None, 15):
            return False
        w, h = screen["image_size"]
        for label, x, y in (("选择光之树苗能力", 1280, 274), ("MOROSITAS", 1341, 464),
                            ("取消", 1440, 1054), ("发动", 1922, 1053)):
            matches = [item for item in screen["ocr_items"] if item["text"].strip().lstrip("×") == label]
            if (len(matches) != 1 or abs(matches[0]["cx"] * 2560 / w - x) > 45
                    or abs(matches[0]["cy"] * 1440 / h - y) > 30 or (matches[0].get("score") or 0) < .80):
                return False
    return current_game_start() == start


def verify_short_board(source, out_dir, info, display):
    from scripts.ops.mirror_stalled_board import verify_final_crab, verify_solo
    for name, handler in (("calendar_six", calendar_board), ("tiger_pair", tiger), (five.KIND, five)):
        if info.get(name):
            return handler.verify(source, out_dir, info, display)
    verify = verify_final_crab if info.get("crab_six") else verify_solo if info.get("solo_stop") else verify_crab_board
    return verify(source, out_dir, info, display)


def verify_crab_board(source, out_dir, info, display):
    """No input. Require two fresh views of the same restored five-action board."""
    import cv2

    game = current_game_start()
    if (not game or game > info["started_at"] or not managed_display.matches(display) or _previous_run(out_dir) != source
            or info.get("source") != source.name or not info.get("crab_stop") or info.get("floor") != 11
            or info.get("attempt") != 1 or info.get("confirmed_pack") != "去海边激蟹"):
        return False
    expected = info["last_wave_turn"][2], info["crab_hp"]
    matches = 0
    # The top label alternates ENEMY and WAVE. An enemy count cannot
    # confirm a wave, even if the turn and health labels remain visible.
    for i in range(12):
        path = out_dir / f"recover_battle_{i}.png"
        screen, rc = inspect_screen(display=display, save_path=path, quiet=False)
        if rc or screen.get("saved_path") != str(path) or screen.get("scene") != "battle":
            return False
        check_screen(screen)
        if (screen.get("floor_hint") not in (None, 11) or screen.get("wave_hint") not in (None, "WAVE 1/1")
                or not {"胜率", "伤害"} <= set(_words(screen))):
            return False
        board = _crab_board(cv2.imread(str(path)), targeting=False)
        if board is not None and board != expected:
            return False
        matches += int(board == expected)
        if matches == 2:
            return current_game_start() == game
        time.sleep(.3)
    return False


def verify_sapling_board(source, out_dir, info, display, *, already_closed=False):
    """Validate the exact turn after menu cancellation or restoration of a pending target."""
    import cv2

    from module.expert.extreme_battle import _lowered_controls, _read_wave_turn, count_fielded_portraits

    start = current_game_start()
    marker = info["last_wave_turn"]
    relinked = info.get("aim_stop") is True
    if (not start or start > info["started_at"] or not managed_display.matches(display) or info["source"] != source.name
            or (relinked and (already_closed or marker[:2] != [1, 3] or marker[2] < 3))
            or (not relinked and (not info.get("sapling_stop") or marker != [1, 3, 1]))):
        return False
    prior = _previous_run(out_dir)
    reference = None
    if already_closed:
        if not prior or _previous_run(prior) != source:
            return False
        failed = read_json(prior / "cycle_summary.json")
        shot = prior / "recover_battle_1.png"
        if (failed.get("outcome") != "recovery_denied" or failed.get("team") != info["team"]
                or failed.get("mode") != info["mode"] or failed.get("error_detail") != "关闭光之树苗后未核实同一战斗"
                or (prior / "last_progress.json").exists() or (prior / "recovery.json").exists()
                or not shot.is_file() or not info["interrupted_at"] <= shot.stat().st_mtime <= time.time()):
            return False
        reference = cv2.imread(str(shot))
        if count_fielded_portraits(reference) != 7:
            return False
    elif prior != source:
        return False

    def roster(image):
        h, w = image.shape[:2]
        return image[round(.867 * h):round(.98 * h), round(.25 * w):round(.70 * w)]

    matches = 0
    visible = None
    for i in range(1, 7):
        path = out_dir / f"recover_battle_{i}.png"
        screen, rc = inspect_screen(display=display, save_path=path, quiet=False)
        if rc or screen.get("saved_path") != str(path) or screen.get("scene") != "battle":
            return False
        check_screen(screen)
        if screen.get("wave_hint") not in (None, "WAVE 1/3") or screen.get("floor_hint") not in (None, 15):
            return False
        image = cv2.imread(str(path))
        now_visible = count_fielded_portraits(image)
        if not now_visible or (not relinked and now_visible != 7) or (visible and now_visible != visible):
            return False
        visible = now_visible
        if relinked and (_lowered_controls(image, image.shape[0] / 1440)
                         or not {"胜率", "伤害", "START"} <= set(_words(screen))):
            return False
        if reference is not None and (image.shape != reference.shape
                                      or cv2.absdiff(roster(reference), roster(image)).mean() > 10):
            return False
        reference = image
        wave, turn = _read_wave_turn(image, image.shape[0] / 1440)
        if wave not in ("", "1/3") or turn not in ("", str(marker[2])):
            return False
        matches += int((wave, turn) == ("1/3", str(marker[2])))
        if matches == 2:
            return current_game_start() == start
        time.sleep(.3)
    return False


def pending_event_ready(info, display, *, initial=None, out_dir=None):
    """Verify a check panel or moving narration twice before launch and again in the locked child."""
    start = current_game_start()
    if (not info.get("event_stop") or info.get("last_scene") != "event"
            or not start or start > (info.get("started_at") or 0)):
        return False
    first = None
    for i in (1, 2):
        if i == 1 and initial is not None:
            screen = initial
        else:
            path = out_dir / f"recover_event_{i}.png" if out_dir else None
            screen, rc = inspect_screen(display=display, no_save=path is None, save_path=path, quiet=False)
            if rc:
                return False
        # _event_panel always checks ownership, live display and modal guards.
        # The runner independently checks the advance cue on fresh frames.
        prompt = _event_panel(info, screen)
        if info.get("mode") == "farm_hard":
            if not managed_display.matches(display) or screen.get("display") != display or not prompt:
                return False
        else:
            prompt = prompt or _moving_intro(screen)
            # A blinking dot can turn REC into ·REC on the second frame.
            # For this saved pack re-read both timers and pages together,
            # even if the first full-screen read recognized the narration.
            if (i == 1 and screen.get("scene") == "unknown" and managed_display.matches(display)
                    and screen.get("display") == display and info.get("mode") == "endless_15f"
                    and info.get("floor") == 2 and info.get("confirmed_pack") == "地狱鸡"
                    and screen.get("floor_hint") is None and not screen.get("wave_hint")):
                from tasks.event import event_handling

                if not prompt or prompt[0] == "".join(event_handling.NEEDLE_LINES):
                    with tempfile.TemporaryDirectory(prefix="aalc-event-") as tmp:
                        return (_live_dance_page(out_dir or Path(tmp), idle=True)
                                and start == current_game_start())
        if not prompt or (first and type(first) is not type(prompt)):
            return False
        if first:
            if isinstance(prompt, tuple):
                if first[0] != prompt[0] or not 0 < prompt[1] - first[1] <= 300:
                    return False
            elif first != prompt:
                return False
        first = prompt
    return start == current_game_start()


def _farm_extension(screen):
    """Identify only the optional sixth floor. Return the left Cancel label, never Confirm."""
    if (screen.get("source") != "live_display" or not managed_display.matches(screen.get("display"))
            or screen.get("scene") != "mirror_map" or screen.get("floor_hint") != 5
            or screen.get("wave_hint") or not screen.get("image_size")
            or screen.get("ocr_total") != len(screen.get("ocr_items", []))):
        return None
    w, h = screen["image_size"]
    if h < 720 or abs(w / h - 16 / 9) > .02:
        return None
    targets = {
        "正在探索第5层": (280, 210), "平行叠加模式": (1282, 403),
        "平行叠加模式当前可用。": (1268, 640), "要应用平行叠加模式并进入下一层吗？": (1272, 724),
        "取消": (1106, 943), "确认": (1512, 940),
    }
    seen = {}
    pack = stars = None
    for item, text in zip(screen["ocr_items"], _words(screen)):
        x, y = item["cx"] * 2560 / w, item["cy"] * 1440 / h
        text = text.replace("?", "？")
        if text in targets:
            px, py = targets[text]
            if (text in seen or abs(x - px) > 55 or abs(y - py) > 28
                    or not .90 <= (item.get("score") or 0) <= 1):
                return None
            seen[text] = (round(item["cx"]), round(item["cy"]))
        elif 60 < x < 385 and 242 < y < 300:
            if pack or not re.fullmatch("[一-鿿]{2,12}", text) or not .90 <= (item.get("score") or 0) <= 1:
                return None
            pack = text
        elif 2015 < x < 2135 and 52 < y < 125:
            if stars is not None or not re.fullmatch("[0-9]{1,5}", text) or not .90 <= (item.get("score") or 0) <= 1:
                return None
            stars = int(text)
        elif (720 < x < 1840 and 350 < y < 1040) or "取消" in text or "平行叠加" in text:
            return None
    if seen.keys() != targets.keys() or not pack or stars is None:
        return None
    # Keep all normal ownership and hazard checks. Only the verified right
    # button is expected here and it must never be the click target.
    check_screen(dict(screen, ocr_items=[i for i in screen["ocr_items"] if i["text"].replace(" ", "") != "确认"]))
    return pack, stars, seen["取消"]


def pending_farm_extension(source, info, screen):
    """Bind a timed-out fifth-floor prompt to its pack, map balance and live game."""
    if (info.get("mode") != "farm_hard" or info.get("floor") != 5 or info.get("preset") != "value"
            or info.get("last_scene") != "search_road" or info.get("source") != source.name
            or info.get("attempt") != 1 or not (prompt := _farm_extension(screen))):
        return False
    saved = read_json(source / "cycle_summary.json")
    pack = _selected_pack(source, 5)
    fights = saved.get("battle_events") or []
    last = fights[-1] if fights and isinstance(fights[-1], dict) else {}
    start = current_game_start()
    return bool(start and start <= (info.get("started_at") or 0)
                and saved.get("team") == info.get("team") and saved.get("mode") == info["mode"]
                and saved.get("modules_before") == info.get("modules_before")
                and saved.get("entry_starlight") == info.get("entry_starlight")
                and saved.get("outcome") == "timeout" and saved.get("modules_after") is None
                and saved.get("starlight_after") is None and type(info.get("modules_before")) is int
                and info["modules_before"] >= 10 and type(info.get("entry_starlight")) is int
                and info["entry_starlight"] >= 30 and last.get("floor") == 5
                and last.get("exit_scene") == "mirror_map" and last.get("stalled") is False
                and not last.get("deadline_reached") and not last.get("interrupted_by")
                and pack and pack in prompt[0] and saved.get("last_map_starlight") == prompt[1])


def _extension_controls(shot):
    """Cheap check for the bright cross, tick and title before reading any text."""
    import numpy as np

    frame = np.asarray(shot)
    if frame.ndim not in (2, 3) or frame.shape[0] < 720:
        return False
    scale = frame.shape[0] / 1440
    for x, y, radius, minimum in ((1030, 942, 27, .25), (1435, 940, 32, .06), (1280, 402, 112, .15)):
        region = frame[round((y-25)*scale):round((y+25)*scale), round((x-radius)*scale):round((x+radius)*scale)]
        if not region.size or (region > 165).mean() < minimum:
            return False
    return True


def decline_farm_extension(mirror, auto, *, expected=None):
    """One cancellation under the runner lock. Let the ordinary reward path prove the result."""
    if mirror.floor != 5 or not mirror.hard_mode or mirror.endless_mode:
        return False
    required = expected and not getattr(mirror, "_extension_declined", False)
    if not required and not _extension_controls(auto.screenshot):
        return False
    start, first = current_game_start(), None
    for _ in range(2):
        screen, prompt = mirror_dawn_finish.read_prompt(managed_display.required())
        if not prompt:
            if required or first or any("平行叠加" in word for word in _words(screen)):
                raise RecoveryDenied("五层加层提示未通过复核，保留现场")
            return False
        if (not start or (expected and prompt[:2] != expected)
                or (first and (first[:2] != prompt[:2] or math.dist(first[2], prompt[2]) > 5))):
            raise RecoveryDenied("五层加层提示或原局已变化，保留现场")
        first = prompt
    if getattr(mirror, "_extension_declined", False) or start != current_game_start():
        raise RecoveryDenied("五层加层提示已处理或游戏已切换，不重复操作")
    mirror._extension_declined = True
    auto.mouse_click(*first[2])
    auto.sleep(1.5)
    return True


def check_screen(screen):
    if (
        screen.get("source") != "live_display"
        or not screen.get("display_alive")
        or screen.get("danger_flags")
        or screen.get("capture_error")
        or screen["processes"]["ops_runners"]
        or not screen["processes"]["limbus"]
        or any(k in "".join(_words(screen)) for k in ("是否", "购买", "确认", "确定", "退出游戏", "放弃"))
    ):
        raise RecoveryDenied("界面不明或已有控制程序")


def check_save(info, screen, *, dialog):
    check_screen(screen)
    return _save_fields(info, screen, dialog=dialog)


def _late_playback(info):
    """A verified cycle cutoff during a late fight, on the same game process."""
    mark = info.get("last_wave_turn")
    start, progress, stop = (info.get(k) for k in ("started_at", "last_progress_at", "interrupted_at"))
    return (info.get("cycle_playback") is True and info.get("last_scene") == "extreme_battle"
            and info.get("mode") == "endless_15f" and info.get("preset") == "full_3" and info.get("team") in (2, 3)
            and type(info.get("floor")) is int and 11 <= info["floor"] <= 15 and info.get("attempt") == 1
            and type(info.get("modules_before")) is int and info["modules_before"] >= 10
            and type(info.get("entry_starlight")) is int and info["entry_starlight"] >= 1100
            and isinstance(mark, list) and len(mark) == 3 and all(type(n) is int and n > 0 for n in mark)
            and mark[0] <= mark[1] and all(type(t) in (int, float) and math.isfinite(t) for t in (start, progress, stop))
            and (current_game_start() or math.inf) <= start <= progress <= stop <= time.time()
            and stop - progress <= 180)


def _infinity_save(info, screen):
    """Use the active pack row, never the Infinity switch or the history of cleared floors."""
    pack = info.get("confirmed_pack")
    if (info.get("mode") != "endless_15f" or not 6 <= info["floor"] <= 15
            or not pack or type(info.get("entry_starlight")) is not int):
        return False
    width, height = screen["image_size"]
    row = [i for i in screen["ocr_items"]
           if .73 * width < i["cx"] < .96 * width and .242 * height < i["cy"] < .32 * height]
    title = f'西西弗之镜第{info["floor"]}层'
    if title not in _words(screen):
        return False
    if "".join(i["text"].replace(" ", "") for i in row) == pack.replace(" ", "") + "[INFINITY]":
        return True
    # Some 11+ saves display only the title. Never use the OFF/ON switch,
    # the list of cleared floors, or an unverified recommendation as the pack.
    shop = (info.get("last_scene") == "shop" and info.get("skip_skill_floor") == info["floor"]
            and type(info.get("skill_balance")) is int)
    if (info["floor"] < 11 or info.get("team") not in (2, 3) or info.get("preset") != "full_3"
            or info["entry_starlight"] < 1100 or not (shop or _late_playback(info))
            or len(row) != 1 or row[0]["text"] != pack or (row[0].get("score") or 0) < .90):
        return False
    if not shop:
        # The entry and the progress dialog both show the opening balance.
        # A second amount, a weak reading or an unrelated UI is not evidence.
        stars = [i for i in screen["ocr_items"] if .86 * width < i["cx"] < .96 * width
                 and .11 * height < i["cy"] < .20 * height]
        if (len(stars) != 1 or stars[0]["text"] != str(info["entry_starlight"])
                or not .95 <= (stars[0].get("score") or 0) <= 1):
            return False
    headers = [i for i in screen["ocr_items"] if .79 * width < i["cx"] < .94 * width
               and .19 * height < i["cy"] < .24 * height and "西西弗之镜" in i["text"]]
    if len(headers) != 1 or headers[0]["text"] != title or (headers[0].get("score") or 0) < .90:
        return False
    if screen["scene"] == "pause_dialog":
        return any(i["text"] == "[HARD]" and .34 * width < i["cx"] < .66 * width
                   and .43 * height < i["cy"] < .49 * height and (i.get("score") or 0) >= .9
                   for i in screen["ocr_items"])
    return True


def _save_fields(info, screen, *, dialog):
    tokens = _words(screen)
    infinity = ("[INFINITY]" in "".join(tokens) or info.get("infinity_menu")
                or (info.get("mode") == "endless_15f" and info["floor"] >= 11))
    verified = (_infinity_save(info, screen) if infinity
                else any("[HARD]" in t or "[EXTREME]" in t for t in tokens))
    if (
        screen["scene"] != ("pause_dialog" if dialog else "mirror_map")
        or screen["floor_hint"] != info["floor"]
        or "探索状态" not in tokens
        or not any("西西弗之镜" in t for t in tokens)
        or not verified
        or not any(re.search(r"第\d+层", t) for t in tokens)
    ):
        raise RecoveryDenied("无法核实同一困难镜牢存档")
    width, height = screen["image_size"]
    if info.get("hollow_restart"):
        row = "".join(i["text"].replace(" ", "") for i in screen["ocr_items"]
                      if .73 * width < i["cx"] < .96 * width and .242 * height < i["cy"] < .32 * height)
        if (not info.get("landing_game") or not info.get("confirmed_pack")
                or row != info["confirmed_pack"].replace(" ", "") + "[HARD]"
                or current_game_start() != info.get("landing_game")):
            raise RecoveryDenied("一层困难卡包或重登进程与原局不符")
    if info["entry_starlight"] is not None:
        values = [
            int(i["text"])
            for i in screen["ocr_items"]
            if i["text"].isdigit() and i["cx"] > width * 0.86 and 0.11 * height < i["cy"] < 0.20 * height
        ]
        if values != [info["entry_starlight"]]:
            raise RecoveryDenied("入口星芒与中断局不符")
    if not dialog:
        if "进入" not in tokens or "终止探索" in tokens:
            raise RecoveryDenied("未确认镜牢入口")
        return None
    buttons = [
        (i["cx"], i["cy"])
        for i in screen["ocr_items"]
        if i["text"] == "继续" and 0.42 * width < i["cx"] < 0.58 * width and 0.45 * height < i["cy"] < 0.69 * height
    ]
    if not {"迷宫进度", "终止探索", "取消"} <= set(tokens) or len(buttons) != 1:
        raise RecoveryDenied("未确认唯一的继续按钮")
    return buttons[0]


class _FallbackStop(dict):
    """In-memory only. A serialized summary cannot grant an entrance probe."""

    def __init__(self, summary, game):
        super().__init__(summary)
        self.game = game


class _VerifiedLoss(_FallbackStop):
    """Bind archived evidence to this process and the unmodified source summary."""

    def __init__(self, summary: dict, game: float):
        from copy import deepcopy

        super().__init__(summary, game)
        self.original = deepcopy(summary)


class _DebitedLoss(_VerifiedLoss):
    """In-memory evidence for a stopped, debited run, not a reward receipt."""


class _SettledLoss(_DebitedLoss):
    """Paid loss with an independently verified reward and a matching lobby debit."""


class _TrialLoss(_VerifiedLoss):
    """A verified early formation 9 defeat, no debit and an observed lobby."""


def _recheck_route_exit(run: Path, summary: dict) -> dict:
    """A stopped split run can only request an empty-entrance check. Never infer a reward."""
    import json

    from scripts.ops.mirror_credit import _field, _ocr
    from scripts.ops.mirror_review import _valid_battle_budget

    try:
        game = current_game_start()
        report, progress, lobby, log = (run / "cycle_summary.json", run / "last_progress.json",
                                         run / "lobby_after.png", run.with_suffix(".log"))
        if (not game or run.is_symlink() or any(p.is_symlink() or not p.is_file() for p in (report, progress, lobby, log))
                or any((run / name).exists() for name in (
                    "reward_offer.png", "reward_pending_total.png", "verified_reward.png", "unverified_receipt.png"))
                or any(p.name > run.name and p.is_dir() for p in run.parent.glob("run_*"))
                or summary != read_json(report) or summary.get("opening_cost") != 0 or summary.get("pass_coins") is not None
                or summary.get("error_detail") or summary.get("modules_consumed") is not None
                or summary.get("starlight_after") is not None or type(summary["modules_after"]) is not int
                or summary["modules_after"] < 10 or summary["telemetry"]["hopeless_aborts"] != 1
                or summary["telemetry"]["defeats"] != 0):
            return summary
        beat = read_json(progress)
        last = summary["battle_events"][-1]
        stamp = time.mktime(time.strptime(summary["timestamp"], "%Y-%m-%d %H:%M:%S"))
        end = report.stat().st_mtime
        home = lobby.stat().st_mtime
        if (beat != read_json(run.parent.parent / "latest_progress.json") or beat["scene"] != "extreme_battle"
                or not last["floor"] == beat["floor"] == summary["max_floor"]
                or not game <= beat["started_at"] < beat["last_progress_at"] == beat["last_touch_at"] < home <= end
                or not 0 <= home - beat["last_progress_at"] <= 120
                or max(abs(stamp - end), abs(end - home), abs(log.stat().st_mtime - end),
                       abs(progress.stat().st_mtime - beat["last_progress_at"]),
                       abs(end - beat["started_at"] - summary["elapsed_sec"])) > 3
                or last.get("stalled") is not True or last.get("deadline_reached") is not False
                or last.get("exit_scene") is not None or last.get("fallback_recovered") is not False
                or not _valid_battle_budget(last) or last["verified_advances"] < 1):
            return summary
        text, separator, raw = log.read_text(encoding="utf-8").rpartition("[CYCLE_SUMMARY] ")
        stop = "[HopelessSettle] 极难战斗 outcome=hopeless_abort，触发放弃镜牢直接结算"
        if (not separator or json.loads(raw) != summary or text.count("[HopelessSettle]") != 1
                or not 0 <= text.find(stop) < text.rfind("开始进行镜牢奖励领取")):
            return summary
        merged = _route_boss_history(run, summary, beat, game, terminal=True)
        if not merged or merged["modules_before"] != summary["modules_after"]:
            return summary
        screen = _ocr(lobby)
        if (any(word in i["text"].replace(" ", "") for i in screen[0]
                for word in ("放弃", "确认", "取消", "购买", "领取", "退出", "是否", "确定", "获得奖励"))
                or _field(screen, 922, 1282, 80, 36) != str(summary["modules_after"])
                or _field(screen, 1963, 1311, 70, 35) != "驾驶席" or _field(screen, 1648, 1322, 70, 35) != "玻璃窗"
                or read_json(report) != summary or read_json(progress) != beat or current_game_start() != game):
            return summary
        checked = _VerifiedLoss(dict(summary, modules_before=merged["modules_before"],
                                     entry_starlight=merged["entry_starlight"], route_probe=True), game)
        return checked if loss_candidate(checked) else summary
    except (OSError, TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError, RuntimeError):
        return summary


def recheck_exit_balance(run_dir, summary):
    """Re-read a late lobby transition without rewriting the report or inferring any rewards."""
    from PIL import Image

    from scripts.ops.inspect_screen import _run_ocr_on_image
    from scripts.ops.mirror_credit import (
        confirmed_fallback_stop,
        confirmed_first_boss_loss,
        confirmed_paid_defeat,
        confirmed_second_floor_loss,
        paid_defeat_candidate,
    )

    if summary.get("outcome") == "hopeless_settled" and summary.get("early_settlement"):
        from scripts.ops.mirror_stop import confirmed_stop

        game = current_game_start()
        if game and confirmed_stop(run_dir, summary, game) and current_game_start() == game:
            return _SettledLoss(summary, game)
        return summary

    if (summary.get("mode") == "endless_15f" and summary.get("outcome") == "hopeless_forfeit_failed"
            and summary.get("modules_before") is None and summary.get("entry_starlight") is None
            and summary.get("modules_after") is not None):
        return _recheck_route_exit(run_dir, summary)

    if (summary.get("mode") == "farm_hard" and summary.get("outcome") == "hopeless_forfeit_failed"
            and summary.get("max_floor") in (1, 2) and summary.get("farm_profile") == "hollow"):
        game = current_game_start()
        verify = confirmed_first_boss_loss if summary["max_floor"] == 1 else confirmed_second_floor_loss
        if game and verify(run_dir, summary, game) and current_game_start() == game:
            return _TrialLoss(summary, game)
        return summary

    if paid_defeat_candidate(summary):
        game = current_game_start()
        if game and confirmed_paid_defeat(run_dir, summary, game) and current_game_start() == game:
            return _DebitedLoss(summary, game)
        return summary

    stats = summary.get("telemetry")
    if (summary.get("mode") == "endless_15f" and summary.get("outcome") == "hopeless_forfeit_failed"
            and isinstance(stats, dict) and stats.get("defeats") == stats.get("hopeless_aborts") == 0
            and type(summary.get("modules_after")) is int and summary["modules_after"] == summary.get("modules_before")):
        game = current_game_start()
        if game and confirmed_fallback_stop(run_dir, summary, game):
            return _FallbackStop(summary, game)
        return summary

    if (summary.get("mode") != "endless_15f" or summary.get("outcome") != "hopeless_forfeit_failed"
            or summary.get("modules_after") is not None or summary.get("starlight_after") is not None
            or summary.get("modules_consumed") is not None or summary.get("error_detail")):
        return summary
    frame = run_dir / "unverified_after.png"
    try:
        ended = time.mktime(time.strptime(summary["timestamp"], "%Y-%m-%d %H:%M:%S"))
        if frame.is_symlink() or abs(frame.stat().st_mtime - ended) > 3:
            return summary
        screen, rc = inspect_screen(image_path=frame, no_save=True, quiet=False)
        if (rc or screen.get("source") != "offline_image" or screen.get("scene") != "lobby"
                or screen.get("danger_flags") or screen.get("capture_error")
                or not {"驾驶席", "玻璃窗", "背包", "LUNACY"} <= set(_words(screen))
                or any(t in "".join(_words(screen)) for t in ("购买", "退出游戏", "取消", "确认", "放弃"))):
            return summary
        with Image.open(frame) as image:
            w, h = image.size
            if h < 720 or abs(w / h - 16 / 9) > .02:
                return summary
            region = tuple(round(v * h / 1440) for v in (840, 1240, 1020, 1325))
            digits = _run_ocr_on_image(image.convert("RGB").crop(region))
        values = [i for i in screen["ocr_items"] if region[0] <= i["cx"] <= region[2]
                  and region[1] <= i["cy"] <= region[3]]
        narrow = [i for i in digits if re.search(r"[0-9]", i["text"])]
        if (len(values) != 1 or len(narrow) != 1
                or not all(.90 <= (i.get("score") or 0) <= 1 for i in values + narrow)
                or not re.fullmatch(r"[0-9]{1,4}", values[0]["text"])
                or values[0]["text"] != narrow[0]["text"]):
            return summary
        checked = dict(summary, modules_after=int(values[0]["text"]))
        return checked if loss_candidate(checked) else summary
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, OverflowError):
        return summary


def loss_candidate(summary):
    """A failed run may warrant a read-only check of the entrance, never a presumed clear."""
    if isinstance(summary, (_DebitedLoss, _TrialLoss)):
        return bool(summary.game and summary == summary.original and current_game_start() == summary.game)
    if summary.get("route_probe") or type(summary) is _VerifiedLoss:
        if (type(summary) is not _VerifiedLoss or summary != summary.original
                or not summary.game or current_game_start() != summary.game):
            return False
    balance = summary.get("entry_starlight")
    modules = summary.get("modules_after")
    if (summary.get("outcome") != "hopeless_forfeit_failed" or summary.get("error_detail")
            or type(modules) is not int or modules < 10 or modules != summary.get("modules_before")
            or type(balance) is not int or summary.get("starlight_after") is not None):
        return False
    if summary.get("mode") == "endless_15f":
        floor = summary.get("max_floor")
        stats = summary.get("telemetry")
        if not isinstance(stats, dict) or type(stats.get("defeats")) is not int:
            return False
        # A controller-requested stop is not a recorded defeat. Both may
        # check the entrance, but neither may assume that the save is empty.
        stopped = (stats["defeats"] == 0 and type(stats.get("hopeless_aborts")) is int
                   and (stats["hopeless_aborts"] == 1
                        or (stats["hopeless_aborts"] == 0 and isinstance(summary, _FallbackStop)
                            and summary.game is not None and current_game_start() == summary.game)))
        events = summary.get("battle_events")
        if (not push_matches(summary) or summary.get("starlight_preset") != "full_3"
                or balance < 1100 or type(floor) is not int or not 11 <= floor <= 15
                or not isinstance(events, list) or not events or not isinstance(events[-1], dict)):
            return False
        # An earlier stall must not stand in for the last explicit result.
        if any(isinstance(event, dict) and "outcome" in event for event in events):
            from scripts.ops.mirror_credit import explicit_defeat

            return (stats["defeats"] == 1 and type(stats.get("hopeless_aborts")) is int
                    and stats["hopeless_aborts"] == 0 and summary.get("modules_consumed") in (None, 0)
                    and explicit_defeat(events[-1], floor))
        return ((stats["defeats"] > 0 or stopped)
                and any(isinstance(e, dict) and e.get("floor") == floor and e.get("stalled") is True for e in events))
    return (
        summary.get("mode") == "farm_hard"
        and summary.get("starlight_preset") == "value"
        and summary.get("team") in (1, 2)
        and summary.get("max_floor") == 5
        and 30 <= balance < 1100
        and any(e.get("floor") == 5 and e.get("stalled") for e in (summary.get("battle_events") or []))
    )


def upright_digits(engine, pixels):
    """Read one fixed upright number without changing later OCR calls."""
    # RapidOCR remembers use_cls on the engine. A shallow copy keeps its
    # model sessions but isolates this override, even if inference fails.
    upright = copy(engine)
    result = upright(pixels, use_cls=False)
    if result.txts is None or result.scores is None or len(result.txts) != len(result.scores):
        return None
    # Ignore faint non-digit icon artifacts next to the balance, never digits or readable text.
    kept = [
        (str(text), float(score))
        for text, score in zip(result.txts, result.scores, strict=True)
        if any(ch.isdigit() for ch in str(text)) or float(score) >= 0.75
    ]
    if len(kept) != 1 or not .95 <= kept[0][1] <= 1 or not re.fullmatch("[0-9]+", kept[0][0]):
        return None
    return kept[0][0]


def _menu_digits(path, size):
    """Independently read the upright balance twice when full-frame OCR inverted the digits."""
    import numpy as np
    from PIL import Image

    from module.ocr import ocr

    if not path or Path(path).is_symlink():
        return None
    try:
        with Image.open(path) as shot:
            if shot.size != tuple(size) or shot.height < 720 or abs(shot.width / shot.height - 16/9) > .02:
                return None
            scale = shot.height / 1440
            values = []
            for box in ((2255, 182, 2366, 270), (2238, 184, 2381, 267)):
                crop = shot.crop(tuple(round(v*scale) for v in box)).convert("RGB")
                digits = upright_digits(ocr.engine, np.asarray(crop))
                if not digits or not re.fullmatch("[1-9][0-9]{2}", digits):
                    return None
                values.append(int(digits))
            return values[0] if values[0] == values[1] else None
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
        return None


def empty_menu_value(screen, *, expected=None, image=None):
    """Parse a menu for live or archival use. Only the live path can authorize input."""
    words = _words(screen)
    width, height = screen["image_size"]
    balances = [
        i for i in screen["ocr_items"] if i["text"].isdigit()
        and i["cx"] > width * 0.86 and 0.11 * height < i["cy"] < 0.20 * height
    ]
    if (
        screen["scene"] != "mirror_map"
        or screen.get("floor_hint") is not None
        or not {"西西弗之镜", "探索状态", "探索前", "进入"} <= set(words)
        or any(t in "".join(words) for t in ("继续", "终止探索", "迷宫进度", "取消", "探索中",
                                            "[HARD]", "[EXTREME]", "[INFINITY]"))
        or len(balances) != 1 or (balances[0].get("score") or 0) < 0.85
        or not re.fullmatch(r"[0-9]{1,5}", balances[0]["text"])
    ):
        raise RecoveryDenied("未能确认空存档和余额，停止换队")
    text = balances[0]["text"]
    if str(int(text)) != text:
        raise RecoveryDenied("入口余额含前导零，停止换队")
    if type(expected) is int and 100 <= expected <= 999 and int(text) != expected:
        # Never reverse a number based on the prediction. Two independently
        # segmented upright crops must agree with the paid offer, on this frame.
        x = balances[0]["cx"] * 2560 / width
        y = balances[0]["cy"] * 1440 / height
        if (len(text) == 3 and abs(x-2317) < 24 and abs(y-230) < 20
                and _menu_digits(image, screen["image_size"]) == expected):
            return expected
    return int(text)


def check_empty_entrance(summary, screen, *, after_clear=False, debit_balance=None):
    from scripts.ops.mirror_credit import allows_entrance_probe, push_clear_candidate

    check_screen(screen)
    amount = empty_menu_value(screen, expected=debit_balance, image=screen.get("saved_path"))
    if debit_balance is not None:
        if (after_clear or not allows_entrance_probe(summary, debit_balance) or type(debit_balance) is not int
                or not summary["entry_starlight"] < amount <= summary["entry_starlight"] + 250
                or amount != debit_balance):
            raise RecoveryDenied("五层入口余额与扣款前报价不符，停止换队")
        return amount
    if not (push_clear_candidate(summary) if after_clear else loss_candidate(summary)):
        raise RecoveryDenied("上局结果不支持入口交接")
    if after_clear:
        if (amount < max(30, summary["entry_starlight"] - 930)
                or summary.get("starlight_after") not in (None, amount)):
            raise RecoveryDenied("十五层通关后入口余额与回执不符，停止换队")
    elif isinstance(summary, _SettledLoss):
        if (amount < max(30, summary["entry_starlight"] - 930)
                or summary.get("starlight_after") not in (None, amount)):
            raise RecoveryDenied("止损回执与当前入口星芒不符")
    elif summary["mode"] == "endless_15f":
        # A defeat can leave the original opening balance intact. A low
        # balance allows farming, an unchanged one requires a new 15F preflight.
        opening = summary["entry_starlight"]
        if isinstance(summary, _DebitedLoss) and amount < summary["last_map_starlight"]:
            raise RecoveryDenied("入口余额低于末次地图读数，停止换队")
        if amount != opening and not max(30, opening - 930) <= amount < 1100:
            raise RecoveryDenied("十五层战败后入口余额无法核对，停止换队")
    elif amount != summary["entry_starlight"]:
        raise RecoveryDenied("未能确认未扣费余额，停止换队")
    return amount


def _compact_quote_matches(info, path, original):
    """The hanging chain obscures a character. Compare the exposed name and both prices to the saved quote."""
    import cv2
    import numpy as np
    from PIL import Image

    from tasks.mirror.in_shop import compact_skill_balance

    if not path or not original:
        return False
    try:
        with Image.open(path) as image, Image.open(original) as reference:
            if image.size != reference.size or not compact_skill_balance(
                    image, info["skill_balance"], info["paused_quote"][1]):
                return False
            for rect in ((510, 229, 836, 319), (1887, 220, 2206, 323)):
                a, b = (np.asarray(i.convert("L").crop(rect)) for i in (image, reference))
                if min(a.std(), b.std()) < 5 or not cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= .995:
                    return False
        return True
    except (TypeError, ValueError, OSError, AttributeError):
        return False


def _skill_panel(info, screen, *, image=None, original=None):
    """Recognize the stopped stack. The only possible targets are Continue and Cancel."""
    if (screen.get("capture_error") or screen.get("floor_hint") not in (None, info["floor"])
            or screen.get("wave_hint") or not screen.get("image_size")):
        return None
    width, height = screen["image_size"]
    if height < 720 or abs(width / height - 16 / 9) > .02:
        return None
    items = screen["ocr_items"]
    words = _words(screen)

    def locate(word, x, y, threshold=.94):
        if words.count(word) != 1:
            return None
        i = items[words.index(word)]
        if ((i.get("score") or 0) >= threshold and abs(i["cx"] * 2560 / width - x) <= 30
                and abs(i["cy"] * 1440 / height - y) <= 25):
            return i["cx"], i["cy"]

    title, price = info["paused_quote"]
    amount = info["skill_balance"]
    farm = bool(info.get("farm_quote_hashes"))
    quote = locate(f"{amount}-{amount - price}", 2084, 278, .89)
    if farm:
        if (width, height) != (2560, 1440) or info["floor"] != 4:
            return None
        if screen["scene"] == "pause_dialog" or "购买" in words:
            if not _compact_quote_matches(info, image or screen.get("saved_path"), original):
                return None
            quote = True
    if screen["scene"] == "pause_dialog":
        # A chain obscures part of the name. Require the same visible text as
        # the interruption frame, then verify the full name on the quote.
        names = [w for w in words if re.fullmatch(r"替换[一-鿿·]{1,12}的技能", w)]
        if farm:
            if (not locate("4层", 1421, 610) or not locate("5层", 1561, 610)
                    or not any(w == "[HARD]" and abs(i["cx"]-1421) < 24 and abs(i["cy"]-645) < 16
                               and (i.get("score") or 0) >= .90 for w, i in zip(words, items))):
                return None
            names = [w for w in words if w.startswith("替换")]
            allowed = {title, title.replace("的技能", "的支能")}
        else:
            allowed = {title, *(title[:i] + title[i+1:] for i in range(2, len(title) - 3))}
        if (screen["danger_flags"] != ["has_abandon_button"] or len(names) != 1
                or names[0] not in allowed
                or not locate(names[0], 784, 277) or not quote
                or any(w in words for w in ("确定", "取消", "确认", "购买", "退出游戏"))
                or not locate("迷宫进度", 1281, 455) or not locate("当前进度", 888, 922)
                or not locate("放弃", 1084, 922) or not locate("游戏设置", 1673, 922)):
            return None
        point = locate("继续", 1281, 922)
        return ("pause", point, names[0]) if point else None
    cancel = locate("取消", 1025, 1089)
    if (not cancel or screen["danger_flags"] or not locate(title, 784, 277)
            or any(w in words for w in ("确定", "退出游戏", "放弃", "继续", "迷宫进度"))):
        return None
    if (quote and locate("购买", 1597, 1088) and "确认" not in words
            and locate(f"是否消耗{price}经费进行技能替换？", 1266, 1001)):
        return "quote", cancel, title
    if (locate(str(amount), 2128 if farm else 2084, 280) and locate("确认", 1596, 1088)
            and (not farm or locate(str(price), 2173, 433))
            and "购买" not in words and not any("是否" in w for w in words)):
        return "choice", cancel, title
    return None


def _farm_cancel_attempt(source, info, out_dir):
    """At most one later run, ending on the cancelled shelf without starting a cycle."""
    later = [p for p in source.parent.glob("farm_*") if p.is_dir() and p.name > source.name
             and re.fullmatch(r"farm_\d{8}_\d{6}", p.name) and p != out_dir]
    return checked_cancel_attempt(later, info, out_dir)


def checked_cancel_attempt(later: list[Path], info: dict, out_dir: Path | None) -> Path | None:
    """Verify one cancelled quote from the supplied interval. No live observation or input."""
    if not later:
        return None
    if len(later) != 1:
        raise RecoveryDenied("原店之后存在其他运行")
    attempt, = later
    end = read_json(attempt / "cycle_summary.json")
    if (attempt.is_symlink() or (out_dir and attempt.name >= out_dir.name)
            or end.get("mode") != "farm_hard" or end.get("team") != 2 or end.get("outcome") != "recovery_denied"
            or end.get("error_detail") != "未核实取消后的原货架与经费"
            or any((attempt / f).exists() for f in ("last_progress.json", "recovery.json", "floor_decisions.json"))):
        raise RecoveryDenied("原店之后已有操作，不能重放技能窗口")
    stamp = info["interrupted_at"]
    for f in ("recover_initial.png", "recover_skill_pause.png", "recover_skill_pause_after.png",
              "recover_skill_quote.png", "recover_skill_quote_after.png", "recover_skill_choice.png",
              "recover_skill_choice_after.png", "cycle_summary.json"):
        path = attempt / f
        if (not path.is_file() or path.is_symlink() or not 0 < path.stat().st_mtime - stamp <=
                (1800 if f == "recover_initial.png" else 15)):
            raise RecoveryDenied("取消技能报价的原始截图不连续")
        stamp = path.stat().st_mtime
    return attempt


def farm_quote_current(source, info, *, out_dir=None):
    """Only the immediately paused farm, with the same coordinator and no intervening run."""
    state = source.parent / "mirror_loop/loop_state.json"
    try:
        _farm_cancel_attempt(source, info, out_dir)
        return bool(info.get("farm_quote_hashes")
                    and read_json(state).get("phase") == "PAUSED" and state.stat().st_mtime < info["started_at"]
                    and read_json(source / "last_progress.json") == read_json(source.parent / "latest_progress.json")
                    and 0 < current_game_start() <= info["started_at"] <= info["last_progress_at"]
                    and 0 <= time.time() - info["interrupted_at"] <= 1800
                    and checkpoint(source, "farm_hard", 2, "value") == info)
    except (TypeError, OSError, KeyError, ValueError, RecoveryDenied):
        return False


def return_from_paused_skill(auto, source, out_dir, info, initial, display):
    """Cancel the known, unsubmitted quote in the original game, without leaving the dungeon."""
    game = current_game_start()
    farm = info.get("mode") == "farm_hard"
    if farm:
        if not farm_quote_current(source, info, out_dir=out_dir):
            raise RecoveryDenied("困五暂停后记录或控制权变化")
    elif (source != _previous_run(out_dir)
          or read_json(source / "last_progress.json") != read_json(source.parent.parent / "latest_progress.json")):
        raise RecoveryDenied("无法核实技能替换中断时的原局")
    if (not managed_display.matches(display) or not game or game > info["started_at"] or info["source"] != source.name
            or source.parent != out_dir.parent
            or not 0 <= time.time() - info["interrupted_at"] <= 1800):
        raise RecoveryDenied("无法核实技能替换中断时的原局")
    original = source / "skill_refusal_quote_frame.png"
    saved = {}
    for kind, name in (("choice", "skill_refusal_choice_frame"), ("quote", "skill_refusal_quote_frame"),
                       ("pause", "unverified_after")):
        # Quiet probes silence the process-wide runner log, including subsequent battles.
        shot, rc = inspect_screen(image_path=source / f"{name}.png", no_save=True, quiet=False)
        panel = (_skill_panel(info, shot, image=source / f"{name}.png", original=original)
                 if not rc and shot["source"] == "offline_image" else None)
        if not panel or panel[0] != kind:
            raise RecoveryDenied("无法核实原技能选择、报价或暂停页")
        saved[kind] = panel

    def live(shot):
        if (shot.get("source") != "live_display" or shot.get("display") != display or not shot.get("display_alive")
                or shot.get("capture_error") or shot["processes"]["ops_runners"] or not shot["processes"]["limbus"]
                or current_game_start() != game):
            raise RecoveryDenied("原游戏或控制权已变化")
        return shot

    def capture(tag):
        shot, rc = inspect_screen(display=display, save_path=out_dir / f"recover_skill_{tag}.png", quiet=False)
        if rc:
            raise RecoveryDenied("无法读取技能替换页面")
        return live(shot)

    shot = live(initial)
    if farm and (prior := _farm_cancel_attempt(source, info, out_dir)):
        # The previous worker already cancelled the quote. Never click the stack again.
        _recheck_cancelled_shelf(info, prior, original, saved, shot, capture)
        if not farm_quote_current(source, info, out_dir=out_dir):
            raise RecoveryDenied("原货架确认期间控制权变化")
        info["cancelled_quote_source"] = prior.name
        record_resume(info, out_dir, "shop")
        return
    for kind in ("pause", "quote", "choice"):
        if kind == "choice" and _returned_to_shelf(info, shot):
            break
        first = _skill_panel(info, shot, original=original)
        if not first or first[0] != kind:
            raise RecoveryDenied("技能替换页面不符，停止操作")
        second = _skill_panel(info, capture(kind), original=original)
        for panel in (first, second):
            if (not panel or panel[::2] != saved[kind][::2]
                    or max(abs(a - b) for a, b in zip(panel[1], saved[kind][1])) > 12):
                raise RecoveryDenied("技能替换按钮或报价发生变化")
        if farm and not farm_quote_current(source, info, out_dir=out_dir):
            raise RecoveryDenied("原店或控制权已变化，停止操作")
        auto.mouse_click(*second[1])
        time.sleep(.85)
        shot = capture(kind + "_after")
    if not _returned_to_shelf(info, shot) or not _returned_to_shelf(info, capture("shelf")):
        raise RecoveryDenied("未核实取消后的原货架与经费")
    record_resume(info, out_dir, "shop")


def _recheck_cancelled_shelf(info, prior, original, saved, initial, capture):
    from PIL import Image

    for kind, names in (("pause", ("initial", "skill_pause")), ("quote", ("skill_pause_after", "skill_quote")),
                        ("choice", ("skill_quote_after", "skill_choice"))):
        for name in names:
            path = prior / f"recover_{name}.png"
            shot, rc = inspect_screen(image_path=path, no_save=True, quiet=False)
            panel = _skill_panel(info, shot, original=original, image=path)
            if (rc or shot["source"] != "offline_image" or not panel or panel[::2] != saved[kind][::2]
                    or max(abs(a-b) for a, b in zip(panel[1], saved[kind][1])) > 12):
                raise RecoveryDenied("未核实此前取消的技能报价")
    old = prior / "recover_skill_choice_after.png"
    # Compare money, sold markers, skill labels and team, excluding particle effects.
    def regions(path):
        with Image.open(path) as opened:
            if opened.size != (2560, 1440):
                raise RecoveryDenied("原货架分辨率不符")
            return [opened.crop(box).convert("L").tobytes() for box in (
                (1081, 211, 1300, 315), (1440, 416, 1940, 488), (1092, 655, 2320, 729), (95, 1240, 1955, 1340))]

    try:
        reference = regions(old)
        for screen in (initial, capture("shelf")):
            if (not _returned_to_shelf(info, screen) or not screen.get("saved_path")
                    or regions(screen["saved_path"]) != reference):
                raise RecoveryDenied("原货架、经费或队伍不符")
    except (OSError, ValueError) as exc:
        raise RecoveryDenied("无法复核取消后的原货架") from exc


def _farm_shelf_balance(screen, amount):
    """A full-frame OCR rotation can read 249 as '6h2'. Never translate or override a competing number."""
    from PIL import Image

    from scripts.ops.inspect_screen import _run_ocr_on_image

    if (screen.get("scene") != "shop" or screen.get("source") != "live_display"
            or screen.get("danger_flags") or screen.get("capture_error")
            or tuple(screen.get("image_size") or ()) != (2560, 1440)
            or "特殊商店" not in _words(screen) or _sold_slots(screen) != [1, 2]):
        return False
    readings = [i for i in screen["ocr_items"] if 1080 <= i["cx"] <= 1300 and 212 <= i["cy"] <= 325]
    if len(readings) != 1 or type(amount) is not int:
        return False
    raw = readings[0]["text"]
    if raw.isdigit():
        return raw == str(amount) and (readings[0].get("score") or 0) >= .90
    if not re.fullmatch(r"[0-9]h[0-9]", raw) or not screen.get("saved_path"):
        return False
    try:
        with Image.open(screen["saved_path"]) as shot:
            if shot.size != (2560, 1440):
                return False
            for box in ((1123, 218, 1254, 326), (1140, 226, 1244, 324)):
                items = _run_ocr_on_image(shot.crop(box), quiet=False)
                if len(items) != 1 or items[0]["text"] != str(amount) or not .98 <= items[0]["score"] <= 1:
                    return False
    except (OSError, TypeError, ValueError):
        return False
    return True


def _returned_to_shelf(info, screen) -> bool | None:
    """None means only the balance is missing during the shop fade-in."""
    if info.get("skip_skill_floor") != info["floor"] or info.get("last_scene") != "shop":
        return False
    if info.get("farm_quote_hashes") and not _farm_shelf_balance(screen, info.get("skill_balance")):
        return False
    return _check_shelf(info, screen, info.get("skill_balance"))


def _discount_stop(saved, shop, last, balance, stamp):
    """An exact Tremor receipt can lead to one free bonus, never another shop action."""
    # Missing item OCR is not proof of ownership. Match the debit separately and
    # require at least one identified purchase in the restored history.
    sales = [d for d in shop["debits"] if d["kind"] == "purchase"]
    named = [d["gift"] for d in sales if d["gift"]]
    stars = saved["last_map_starlight"]
    attempt, = shop["unconfirmed_actions"]
    if (saved["team"] != 3 or type(stars) is not int or stars < 0
            or not 0 <= stamp - saved["interrupted_at"] <= 10
            or not isinstance(saved["owned_gifts"], list) or saved["owned_gifts"][-1] != "震颤耦合"
            or "翻新的商品" in saved["owned_gifts"] or last["last_route"].get("map_alive") != 12
            or shop.get("fusion_prompts") != [dict(method="system", recipe="tremor_hard_1.png", gift="震颤耦合")]
            or shop["unconfirmed"] != 1 or type(attempt.get("quote")) is not int
            or attempt != dict(kind="normal_refresh", before=balance, after=None, quote=0, shelf_changed=False)
            or any(d["kind"] not in ("party_heal", "purchase") or type(d["before"]) is not int
                   or type(d["after"]) is not int for d in shop["debits"])
            or not named or len(sales) - len(named) > 1 or not set(named) <= set(saved["owned_gifts"])
            or last["shops"][0]["purchase"] != dict(count=len(sales), spent=sum(d["cost"] for d in sales))):
        raise RecoveryDenied("震颤配方、赠品或原店扣款不一致")
    return dict(fusion_stop=True, discount_bonus=True, paid_shop_balance=balance, pause_at=stamp, bonus_stars=stars)


def _fusion_stop(source, saved, beat):
    """Only a fully accounted paid shop with a recorded pause can be exited in place."""
    from scripts.ops.mirror_decisions import compact_decisions

    try:
        visits = compact_decisions(source)
        last = visits[-1]
        shop, = read_json(source / "floor_decisions.json")["floors"][-1]["shops"]
        stamp = (source / "unverified_after.png").stat().st_mtime
        bonus = saved.get("error_detail") == "未核实残影奖励或返回合成页，保留画面，停止后续合成"
        if ((not bonus and saved.get("error_detail") != "已提交一次充能配方，未核实永动机回执，不重复提交")
                or not push_matches(saved, exact=True)
                or saved.get("modules_after") is not None or saved.get("starlight_after") is not None
                or type(saved.get("modules_before")) is not int or saved["modules_before"] < 10
                or saved["modules_before"] != beat["modules_before"] or type(saved["entry_starlight"]) is not int
                or saved["entry_starlight"] < 1100 or beat["scene"] != "shop" or beat["detail"] != "in_shop step"
                or not beat["started_at"] <= beat["last_progress_at"] <= beat["last_touch_at"] <= stamp
                or stamp - beat["last_touch_at"] > 90 or visits != saved["floor_decisions"]
                or last["floor"] != beat["floor"] or last["last_route"]["path"] != ["shop"]
                or last["last_route"]["enter_clicked"] is not True or shop["returned"] is not False
                or shop["exit"] is not None or (not bonus and shop["unconfirmed"] != 0) or shop.get("skill_refusal")):
            raise RecoveryDenied("未核实原局商店、余额或中断现场")
        balance = shop["entry"]
        purchases = []
        for debit in shop["debits"]:
            cost = debit["cost"]
            if (type(balance) is not int or type(cost) is not int or cost <= 0 or debit["before"] != balance
                    or balance - cost != debit["after"] or cost > balance):
                raise RecoveryDenied("商店扣款无法逐笔核对")
            balance -= cost
            if debit["kind"] == "purchase" and debit.get("gift") in saved["owned_gifts"]:
                purchases.append([debit["gift"], cost])
        if beat["floor"] == 4:
            from scripts.ops.mirror_fusion_receipt import mist_stop

            if not bonus:
                raise RecoveryDenied("四层仅允许复核烟霾与铁丝网获得页")
            return mist_stop(source, saved, shop, last, balance, stamp)
        if beat["floor"] in (2, 5):
            from scripts.ops.mirror_fusion_receipt import insulator_stop

            if not bonus:
                raise RecoveryDenied("仅允许核实绝缘子后的额外赠品")
            return insulator_stop(source, saved, beat, shop, last, balance, stamp)
        if bonus:
            return _discount_stop(saved, shop, last, balance, stamp)
        if purchases and len(purchases) == last["shops"][0]["purchase"]["count"]:
            return dict(fusion_stop=True, paid_shop_balance=balance, paid_items=purchases, pause_at=stamp)
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        raise RecoveryDenied("合成中断缺少付款或暂停凭据") from exc
    raise RecoveryDenied("无法核实原店已购买饰品")


def _fusion_panel(info, screen, *, paused):
    """Bind the paid shelf to a visible item, its price, sold marker and the exact remaining balance."""
    if (screen.get("scene") != ("pause_dialog" if paused else "shop") or screen.get("capture_error")
            or screen.get("danger_flags") != (["has_abandon_button"] if paused else [])
            or screen.get("floor_hint") not in (None, info["floor"]) or screen.get("wave_hint")
            or screen.get("image_size") != [2560, 1440]):
        return None
    items = screen["ocr_items"]
    words = _words(screen)

    def at(text, x, y, tolerance=24):
        found = [(i["cx"], i["cy"]) for i in items if i["text"].strip() == text
                 and (i.get("score") or 0) >= .9 and abs(i["cx"]-x) <= tolerance and abs(i["cy"]-y) <= tolerance]
        return found[0] if len(found) == 1 else None

    if (not at("特殊商店", 515, 248) or not at(str(info["paid_shop_balance"]), 1203, 272)
            or any("购买" in word and word != "已购买" for word in words)
            or not {"刷新", "合成饰品", "治疗罪人", "强化饰品"} <= set(words)
            or any(k in "".join(words) for k in ("是否", "取消", "确认", "确定", "重试", "退出游戏", "获得E", "祈愿"))
            or not any(at(name, 2179, 997, 44) and at(str(price), 2164, 950, 28)
                       for name, price in info["paid_items"])
            or not at("已购买", 2171, 770, 30)):
        return None
    if paused:
        if (words.count("继续") == words.count("放弃") == 1 and at("迷宫进度", 1281, 458)
                and at("当前进度", 889, 926) and at("放弃", 1085, 928) and at("游戏设置", 1672, 926)):
            return at("继续", 1281, 928)
    elif "放弃" not in words and "继续" not in words and "迷宫进度" not in words:
        return at("离开", 2270, 1297, 36)
    return None


def _charge_bonus_stop(source, saved, beat, prior):
    """One interrupted follow-up, linked to the paid shop and a real T-5 receipt."""
    try:
        receipt_team = prior.get("team")
        if (receipt_team not in (2, 3) or saved.get("team", receipt_team) != receipt_team
                or prior != read_json(source / "recovery.json") or prior.get("fusion_stop") is not True
                or prior.get("resumed_scene") != "shop" or not prior.get("confirmed_pack")
                or not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", prior["source"])
                or prior["source"] >= source.name or saved["advisor_source"] != prior["source"]
                or not 0 <= beat["started_at"] - prior["confirmed_at"] <= 30
                or saved["error_detail"] != "未核实残影奖励或返回合成页，保留画面，停止后续合成"
                or saved["start_floor"] != prior["floor"] or beat["scene"] != "start" or beat["progress_seq"] != 1
                or saved.get("battle_events") or saved.get("floor_decisions") or saved.get("opening_cost") != 0
                or saved.get("modules_after") is not None or saved.get("starlight_after") is not None
                or not push_matches({"mode": prior.get("mode"), "team": receipt_team, **saved}, exact=True)
                or saved["modules_before"] != beat["modules_before"]
                or not 0 <= saved["interrupted_at"] - beat["started_at"] <= 60):
            raise RecoveryDenied("额外奖励与刚完成的合成不符")
        origin = source.parent / prior["source"]
        old = read_json(origin / "cycle_summary.json")
        if ((old.get("recovery") or {}).get("floor") == prior["floor"] or old.get("outcome") != FUSION_STOP
                or old.get("trial_ledger") != saved["trial_ledger"]
                or "第五类永动机" in old["owned_gifts"]
                or saved["owned_gifts"] != [*old["owned_gifts"], "第五类永动机"]
                or any(saved[key] != old[key] for key in ("modules_before", "entry_starlight", "max_floor"))):
            raise RecoveryDenied("额外奖励前的原店账本不符")
        expected = checkpoint(origin, "endless_15f", receipt_team, "full_3")
        if any(prior.get(key) != val for key, val in expected.items()):
            raise RecoveryDenied("原店记录在合成后发生变化")
        stamp = (source / "unverified_after.png").stat().st_mtime
        if not 0 <= stamp - saved["interrupted_at"] <= 10:
            raise RecoveryDenied("额外奖励缺少原始画面")
        return prior["confirmed_pack"], dict(
            fusion_stop=True, charge_bonus=True, pause_at=stamp,
            paid_shop_balance=expected["paid_shop_balance"], paid_items=expected["paid_items"])
    except (KeyError, TypeError, OSError, AttributeError, ValueError) as exc:
        raise RecoveryDenied("缺少原合成记录") from exc


def _charge_bonus_pair(source, info, recordings):
    from PIL import Image

    from tasks.mirror.in_shop import _fusion_receipt_name

    try:
        dialog = Image.open(source / "unverified_after.png").convert("L")
        if _fusion_receipt_name(dialog, verify_bonus=True) != "宣判之刻":
            raise RecoveryDenied("未核实原额外奖励的名称与效果")
        found = []
        for p in recordings.glob(f"session_*/*_mirror_charge_reward_f{info['floor']}.json"):
            stamp = p.stat().st_mtime
            if not info["started_at"] <= stamp <= info["interrupted_at"]:
                continue
            meta = read_json(p)
            image = p.with_suffix(".png")
            if (meta.get("image_file") != image.name or abs(image.stat().st_mtime - stamp) > 2
                    or meta.get("metadata") != dict(floor=info["floor"], shape="orbit", name="第五类永动机")):
                continue
            reward = Image.open(image).convert("L")
            if _fusion_receipt_name(reward) == "第五类永动机":
                found.append(reward)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise RecoveryDenied("无法读取原永动机获得页") from exc
    if len(found) != 1:
        raise RecoveryDenied("无法唯一关联永动机获得页")
    return found[0], dialog, "orbit"


def _pending_charge_panel(screen):
    """Recognize only the intermediate three-item question, never a purchase or a reward."""
    if (screen.get("scene") != "unknown" or screen.get("capture_error") or screen.get("danger_flags")
            or screen.get("floor_hint") or screen.get("wave_hint") or screen.get("image_size") != [2560, 1440]):
        return False
    required = {"合成E.G.O饰品": (1282, 207), "选择饰品": (880, 380), "3/5": (1217, 382),
                "预期": (1985, 381), "是否合成E.G.O饰品？": (1269, 1016),
                "×取消": (984, 1167), "确认": (1609, 1167)}
    found = set()
    for item in screen["ocr_items"]:
        if item["cy"] >= 1300:
            continue
        text = item["text"].strip()
        if text not in required or text in found or not .80 <= (item.get("score") or 0) <= 1:
            return False
        x, y = required[text]
        if abs(item["cx"] - x) > 14 or abs(item["cy"] - y) > 10:
            return False
        found.add(text)
    return found == required.keys()


def _charge_pair(source, info, recordings):
    """Recover the original free preview paired with this exact interrupted confirmation."""
    from PIL import Image

    from tasks.mirror.fusion_preview import matches_confirmation
    from tasks.mirror.in_shop import _same_charge_dialog

    stop = info["interrupted_at"]
    if type(stop) not in (int, float) or not 0 <= info["pause_at"] - stop <= 10:
        raise RecoveryDenied("材料确认缺少本次合成的中断时间")
    floor = info["floor"]
    pairs = []
    try:
        for path in recordings.glob(f"session_*/*_mirror_charge_unverified_f{floor}.json"):
            if not 0 <= stop - path.stat().st_mtime <= 5:
                continue
            meta = read_json(path)
            number = meta["frame_index"]
            first = path.with_name(f"{number-1:05d}_mirror_charge_preview_f{floor}.json")
            prev = read_json(first)
            shape = meta["metadata"]["shape"]
            if (shape not in ("orbit", "hourglass") or meta["metadata"].get("confirmed") is not None
                    or meta["metadata"]["floor"] != floor or prev["frame_index"] != number - 1
                    or prev["metadata"] != dict(floor=floor, shape=shape, matched=True)
                    or not info["last_progress_at"] <= first.stat().st_mtime <= path.stat().st_mtime
                    or stop - first.stat().st_mtime > 30
                    or any(data["image_file"] != f.with_suffix(".png").name
                           or abs(f.with_suffix(".png").stat().st_mtime - f.stat().st_mtime) > 2
                           for f, data in ((first, prev), (path, meta)))):
                continue
            preview = Image.open(first.with_suffix(".png")).convert("L")
            dialog = Image.open(path.with_suffix(".png")).convert("L")
            if (matches_confirmation(preview, dialog, shape)
                    and _same_charge_dialog(dialog, Image.open(source / "unverified_after.png").convert("L"))):
                pairs.append((preview, dialog, shape))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise RecoveryDenied("未能复核原始充能配方") from exc
    if len(pairs) != 1:
        raise RecoveryDenied("无法唯一核实合成材料与预期图案")
    return pairs[0]


def _bonus_panel(screen: dict, stars: int, *, poise: bool = False, rebate: bool = False) -> bool:
    """The Poise effect begins with 回合. The coarse detector calls that card a battle."""
    if (screen.get("scene") != ("battle" if poise else "shop") or screen.get("capture_error") or screen.get("danger_flags") != []
            or screen.get("image_size") != [2560, 1440] or screen.get("wave_hint") or screen.get("floor_hint")
            or type(stars) is not int or stars < 0):
        return False
    expected = {
        "合成E.G.O饰品": (1282, 212), str(stars): (2039, 211), "合成指南": (1921, 323),
        "按等级排序": (2148, 324), "获得E.G.O饰品！": (1265, 366),
        "预期结果": (492, 934), "确认": (1293, 1068),
    }
    if rebate:
        expected.update({"在商店进行强化时，以20%的概率返还消耗的经": (1475, 527),
                         "费。": (1107, 578), "返利礼券": (822, 894)})
    elif poise:
        expected.update({"回合结束时，8呼吸法强度高于20级的友方单": (1465, 526),
                         "位消耗1级%呼吸法强度并获得1层呼吸法": (1435, 577), "天使所私": (822, 894)})
    else:
        expected.update({"商店强化E.G.O饰品所需经费减少30%": (1392, 527), "翻新的商品": (821, 896)})
    for item in screen.get("ocr_items") or ():
        text = item["text"]
        if rebate:
            x, y = item["cx"], item["cy"]
            if ((1320 <= y <= 1370 and x < 2000 and (re.fullmatch(r"[A-Za-z0-9 -]+", text)
                                                     or (text == "Sh记" and item["score"] < .65)))
                    or (text == "CUSTOM LANGUAGE" and x > 2300 and y > 1390)
                    or (text == "开" and abs(x - 2267) <= 10 and abs(y - 1304) <= 8 and item["score"] < .65)):
                continue
        elif item["cy"] >= 1300 and not re.search(r"[一-鿿]", text):
            continue
        key = str(stars) if text == f"本{stars}" else text
        pos = expected.pop(key, None)
        # Merged star icon reads .733 on F2 and .801 on F5. Digits must pass
        # both independent crops and match the two live frames pixel for pixel.
        merged = .73 if poise else .80 if rebate else .86
        star_threshold = merged if text == f"本{stars}" else .86
        if (not pos or abs(item["cx"] - pos[0]) > 25 or abs(item["cy"] - pos[1]) > 20
                or not (star_threshold if key == str(stars) else .94) <= (item.get("score") or 0) <= 1):
            return False
    return not expected


def _bonus_dialog(source: Path, info: dict, initial: dict):
    from PIL import Image

    from scripts.ops.inspect_screen import _run_ocr_on_image

    path = source / "unverified_after.png"
    from scripts.ops.mirror_fusion_receipt import mist_panel

    rebate = info.get("rebate_bonus") is True
    poise = info.get("poise_bonus") is True
    mist = info.get("mist_receipt") is True

    def matches(screen):
        if mist:
            return mist_panel(screen, info["bonus_stars"])
        return _bonus_panel(screen, info["bonus_stars"], poise=poise, rebate=rebate)

    if (path.is_symlink() or not path.is_file() or not matches(initial)
            or sum((rebate, poise, mist, bool(info.get("discount_bonus")))) != 1):
        raise RecoveryDenied("未核实原店赠品")
    old, rc = inspect_screen(image_path=path, no_save=True, quiet=False)
    if rc or old.get("source") != "offline_image" or not matches(old):
        raise RecoveryDenied("原店赠品画面不一致")
    with Image.open(path) as shot:
        regions = [(2024, 152, 2168, 265)]
        if poise or mist or rebate:
            regions.append((2031, 148, 2171, 262))
        for box in regions:
            digits = _run_ocr_on_image(shot.convert("RGB").crop(box), quiet=False)
            if (len(digits) != 1 or digits[0]["text"] != str(info["bonus_stars"])
                    or not .98 <= digits[0]["score"] <= 1):
                raise RecoveryDenied("未核实原店星芒余额")
        return shot.convert("L")


def pending_receipt_ready(source: Path, info: dict, display: str) -> bool:
    """Inspect the interrupted shop without input before the original controller retries."""
    flag = {4: "mist_receipt", 5: "rebate_bonus"}.get(info.get("floor"))
    if (not flag or info.get(flag) is not True or info.get("source") != source.name
            or not 0 <= time.time() - info["pause_at"] <= 1800
            or read_json(source / "last_progress.json") != read_json(source.parent.parent / "latest_progress.json")):
        return False
    screen, rc = inspect_screen(display=display, no_save=True, quiet=True)
    if (rc or screen.get("source") != "live_display" or screen.get("display") != display
            or not screen.get("display_alive") or screen["processes"]["ops_runners"]):
        return False
    game = current_game_start(candidates=screen["processes"]["limbus"])
    if not game or game > info["first_started_at"]:
        return False
    _bonus_dialog(source, info, screen)
    return current_game_start() == game and 0 <= time.time() - info["pause_at"] <= 1800


def verify_charge_owner(game):
    from scripts.ops.inspect_screen import collect_processes

    procs = collect_processes()
    if not game or procs["ops_runners"] or current_game_start(candidates=procs["limbus"]) != game:
        raise RecoveryDenied("合成前游戏或控制权变化")


def resume_paid_fusion(auto, source, out_dir, info, initial, display):
    """Dismiss only a recognized pause. The normal shop handler can then leave without trading."""
    game = current_game_start()
    prior = _previous_run(out_dir)
    if (source.parent != out_dir.parent or source.name != info["source"] or not managed_display.matches(display) or not game
            or game > info["started_at"] or not 0 <= time.time() - info["pause_at"] <= 1800):
        raise RecoveryDenied("无法关联原商店进程和本局记录")
    evidence = [source / "unverified_after.png"]
    # An older process check counted Proton wrappers as additional games.
    # Allow one pre-input refusal only, never a run that reached a live action.
    if prior and prior != source:
        stop = read_json(prior / "cycle_summary.json")
        if (set(stop) == {"mode", "team", "outcome", "error_detail", "timestamp"}
                and (stop["mode"], stop["team"]) == (info["mode"], info["team"])
                and stop["outcome"] == "recovery_denied"
                and (stop["error_detail"] == "游戏、控制权或本局进度已变化"
                     or (stop["error_detail"] == "历史画面无法核实为同一暂停商店" and _pending_charge_panel(initial)))
                and {p.name for p in prior.iterdir()} <= {"cycle_summary.json", "cycle_review.json", "review-case.json"}):
            prior = _previous_run(prior)
    if prior != source:
        # Older controllers made one lobby check before stopping. It must
        # have left the same pause on screen without starting another cycle.
        refused = read_json(prior / "cycle_summary.json") if prior else {}
        if (not prior or _previous_run(prior) != source or (prior / "last_progress.json").exists()
                or set(refused) != {"mode", "team", "outcome", "error_detail", "timestamp"}
                or (refused["mode"], refused["team"]) != (info["mode"], info["team"])
                or refused["outcome"] != "recovery_denied"
                or refused["error_detail"] != "没有确认回到大厅，保留当前画面"):
            raise RecoveryDenied("原店之后出现其他运行记录")
        evidence.append(prior / "unverified_before.png")
    extra = any(info.get(k) for k in ("discount_bonus", "poise_bonus", "mist_receipt", "rebate_bonus"))
    if extra or info.get("charge_bonus") or _pending_charge_panel(initial):
        if (len(evidence) != 1 or initial.get("source") != "live_display" or initial.get("display") != display
                or not initial.get("display_alive") or initial["processes"]["ops_runners"]
                or current_game_start(candidates=initial["processes"]["limbus"]) != game
                or read_json(source / "last_progress.json") != read_json(source.parent.parent / "latest_progress.json")
                or checkpoint(source, info["mode"], info["team"], info["preset"]) != info):
            raise RecoveryDenied("无法关联原店材料确认页面")
        if extra:
            if (_previous_run(out_dir) != source or info.get("charge_bonus") or info.get("pending_charge")
                    or source.is_symlink()):
                raise RecoveryDenied("赠品前出现其他运行或合成请求")
            if (info.get("mist_receipt") or info.get("rebate_bonus")) and game > info["first_started_at"]:
                raise RecoveryDenied("原局游戏进程已变化")
            dialog = _bonus_dialog(source, info, initial)
            verify_charge_owner(game)
            record_resume(info, out_dir, "shop")
            return None, dialog, "mist" if info.get("mist_receipt") else "bonus", game
        bonus = info.get("charge_bonus")
        if bonus:
            words = _words(initial)
            if (prior != source or initial.get("scene") != "unknown" or initial.get("danger_flags")
                    or initial.get("capture_error") or initial.get("image_size") != [2560, 1440]
                    or any(words.count(k) != 1 for k in ("获得E.G.O饰品！", "合成E.G.O饰品", "宣判之刻", "确认"))
                    or any(k in "".join(words) for k in ("是否", "取消", "购买", "放弃", "重试", "消耗"))):
                raise RecoveryDenied("未确认原店的额外赠品页")
        load_pair = _charge_bonus_pair if bonus else _charge_pair
        preview, dialog, shape = load_pair(source, info, Path(__file__).resolve().parents[2] / "recordings")
        # This is a landing on a pending question. It grants no gift and
        # sends no input until the shop has restored the original history.
        if not bonus:
            info.update(pending_charge=shape)
        record_resume(info, out_dir, "shop")
        return preview, dialog, shape, game
    for path in evidence:
        if not path.is_file():
            raise RecoveryDenied("缺少原店截图")
        shot, rc = inspect_screen(image_path=path, no_save=True, quiet=False)
        if rc or shot.get("source") != "offline_image" or not _fusion_panel(info, shot, paused=True):
            raise RecoveryDenied("历史画面无法核实为同一暂停商店")

    def live(shot, paused):
        if (shot.get("source") != "live_display" or shot.get("display") != display or not shot.get("display_alive")
                or shot["processes"]["ops_runners"] or not shot["processes"]["limbus"]
                or current_game_start(candidates=shot["processes"]["limbus"]) != game
                or read_json(source / "last_progress.json")
                != read_json(source.parent.parent / "latest_progress.json")):
            raise RecoveryDenied("游戏、控制权或本局进度已变化")
        position = _fusion_panel(info, shot, paused=paused)
        if not position:
            raise RecoveryDenied("未核实已付款商店或暂停菜单，保持现场")
        return position

    def capture(tag, paused):
        shot, rc = inspect_screen(display=display, save_path=out_dir / f"recover_fusion_{tag}.png", quiet=False)
        if rc:
            raise RecoveryDenied("无法读取原店画面")
        return live(shot, paused)

    target = live(initial, True)
    if checkpoint(source, info["mode"], info["team"], info["preset"]) != info or capture("pause", True) != target:
        raise RecoveryDenied("原商店或继续位置变化")
    auto.mouse_click(*target)
    time.sleep(.8)
    if capture("first", False) != capture("second", False):
        raise RecoveryDenied("未核实返回原商店，未重复交易")
    record_resume(info, out_dir, "shop")


def _sold_farm_gift(source, info, screen):
    """Reconcile one lower-row sold label after a pre-submit skill refusal. No input."""
    if (info.get("mode") != "farm_hard" or info.get("preset") != "value"
            or info.get("last_scene") != "shop" or info.get("farm_quote_hashes")
            or info.get("source") != source.name or source.is_symlink()
            or not re.fullmatch(r"farm_[0-9]{8}_[0-9]{6}", source.name)
            or info.get("skip_skill_floor") != info.get("floor") or info.get("floor") not in range(1, 6)
            or screen.get("scene") != "shop" or tuple(screen.get("image_size", ())) != (2560, 1440)):
        return None
    try:
        ledger = read_json(source / "floor_decisions.json")
        row = ledger["floors"][-1]
        route = row["routes"][-1]
        visit, = row["shops"]
        refusal = visit["skill_refusal"]
        actor, price = refusal["offer"]
        if (ledger["run"] != source.name or row["floor"] != info["floor"] or route["path"] != ["shop"]
                or route["enter_clicked"] is not True or visit["returned"] is not False or visit["exit"] is not None
                or visit.get("fusion_prompts") or visit.get("unconfirmed_actions") or visit["unconfirmed"] != 1
                or refusal["slot"] != 0 or not refusal["reason"] or not re.fullmatch("替换.+的技能", actor)
                or type(price) is not int or price < 1):
            return None
        heal, purchase = visit["debits"]
        if heal["kind"] != "party_heal" or purchase["kind"] != "purchase":
            return None
        balance = visit["entry"]
        for debit in (heal, purchase):
            if (not all(type(n) is int for n in (balance, debit["before"], debit["after"], debit["cost"]))
                    or not 0 < debit["cost"] <= balance or balance != debit["before"]
                    or balance - debit["cost"] != debit["after"]):
                return None
            balance = debit["after"]
        name = purchase["gift"]
        if not name or balance != refusal["before"] or type(refusal["before"]) is not int:
            return None

        items = screen["ocr_items"]
        sold, = [i for i in items if i["text"] == "已购买"]
        column, = [x for x in (1248, 1558, 1866, 2174) if abs(x - sold["cx"]) <= 15]
        amounts = [i["text"] for i in items if 1080 <= i["cx"] <= 1300 and 212 <= i["cy"] <= 325]
        if amounts != [str(balance)]:
            return None
        # Only exempt the actual badge above the same named, paid card.
        # Preserve the ordinary guard for every other word, including 购买.
        for text, x, y in (("商店", 514, 248), (str(balance), 1186, 272), (actor, 1250, 683),
                           ("已购买", column, 764), (name, column, 993), ("离开", 2268, 1297)):
            hit, = [i for i in items if i["text"] == text]
            if (not .93 <= hit["score"] <= 1 or abs(hit["cx"]-x) > 22 or abs(hit["cy"]-y) > 18):
                return None
        filtered = dict(screen, ocr_items=[i for i in items if i is not sold])
        if (any(t in "".join(_words(screen)).upper() for t in ("取消", "CONNECTING", "服务器", "重试"))
                or not _check_shelf(info, filtered, balance)):
            return None
        return balance, name, column
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OSError, RecoveryDenied):
        return None


def _confirm_sold_farm_gift(info, out_dir, display, first):
    if (info.get("mode") != "farm_hard" or first.get("scene") != "shop"
            or "已购买" not in _words(first) or not re.fullmatch(r"farm_[0-9]{8}_[0-9]{6}", info.get("source", ""))):
        return False
    source = out_dir.parent / info["source"]
    match = _sold_farm_gift(source, info, first)
    if match is None:
        return False
    game = current_game_start(candidates=first["processes"]["limbus"])
    second, rc = inspect_screen(display=display, save_path=out_dir / "recover_shelf.png", quiet=False)
    if (not game or rc or second is first or _sold_farm_gift(source, info, second) != match
            or current_game_start(candidates=second["processes"]["limbus"]) != game
            or first["display"] != display or second["display"] != display
            or any(info.get(k) != v for k, v in checkpoint(source, "farm_hard", info["team"], "value").items())):
        raise RecoveryDenied("原店扣费、货架或控制权已变，停止续局")
    info["paid_shop_balance"] = match[0]
    return True


def _check_shelf(info, screen, balance):
    if (screen.get("scene") != "shop" or screen.get("floor_hint") not in (None, info["floor"])
            or not {"离开", "治疗罪人", "合成饰品", "刷新"} <= set(_words(screen))):
        return False
    width, height = screen["image_size"]
    items = []
    balances = []
    for i in screen["ocr_items"]:
        x, y = i["cx"] * 2560 / width, i["cy"] * 1440 / height
        if (i["text"] == "已购买" and 1000 <= x <= 2310 and 400 <= y <= 520
                and (i.get("score") or 0) >= 0.90):
            continue
        items.append(i)
        if 1080 <= x <= 1300 and 212 <= y <= 325 and re.fullmatch(r"[0-9]{1,5}", i["text"]):
            balances.append(int(i["text"]) if (i.get("score") or 0) >= 0.90 else None)
    check_screen(dict(screen, ocr_items=items))
    if info.get("mode") == "endless_15f":
        if not balances and type(balance) is int:
            return None
        return type(balance) is int and balances == [balance]
    return True


def _sold_slots(screen):
    """Special shop skill cards have three fixed columns, independent of the gift shelf."""
    width, height = screen["image_size"]
    slots = []
    for item in screen["ocr_items"]:
        if item["text"] != "已购买":
            continue
        x, y = item["cx"] * 2560 / width, item["cy"] * 1440 / height
        hit = [col for col, cx in enumerate((1248, 1558, 1866)) if abs(cx - x) <= 20]
        if not hit or not 425 <= y <= 490 or (item.get("score") or 0) < .9:
            return []
        slots.extend(hit)
    return sorted(slots) if len(set(slots)) == len(slots) else []


def _timed_out_shop(source, saved, beat):
    """Prove two skill debits, then read-only re-entries during a stalled heal. Never infer a heal."""
    from scripts.ops.mirror_decisions import compact_decisions

    try:
        rows = compact_decisions(source)
        row = read_json(source / "floor_decisions.json")["floors"][-1]
        path = source / "stuck_watchdog.png"
        packet = read_json(source / "handoff_packet.json")
        if (beat.get("detail") != "buy_gifts pass 1" or saved.get("stalled_scene") != "shop"
                or beat != read_json(source.parent.parent / "latest_progress.json")
                or not rows or rows != saved.get("floor_decisions") or row["floor"] != beat["floor"]
                or row["routes"][-1]["path"] != ["shop"] or row["routes"][-1]["enter_clicked"] is not True
                or packet.get("forensic_image_path") != str(path.resolve())
                or not 0 <= path.stat().st_mtime - saved["interrupted_at"] <= 15):
            raise RecoveryDenied("无法关联商店超时的原始画面和路线")
        first, *repeats = row["shops"]
        if (not repeats or len(first["debits"]) != 2 or first["unconfirmed"] != 1
                or any(v["returned"] is not False or v["exit"] is not None
                       or v.get("skill_refusal") or v.get("fusion_prompts") for v in row["shops"])):
            raise RecoveryDenied("商店访问记录不完整")
        balance = first["entry"]
        for d in first["debits"]:
            if (d["kind"] != "skill_replacement"
                    or not all(type(n) is int for n in (balance, d["before"], d["after"], d["cost"]))
                    or d["before"] != balance or not 0 < d["cost"] <= balance or balance - d["cost"] != d["after"]):
                raise RecoveryDenied("技能扣款与商店经费不符")
            balance = d["after"]
        pending = [{"kind": "party_heal", "before": balance, "after": None}]
        if (first["unconfirmed_actions"] != pending or any(
                v["entry"] != balance or v["debits"] != [] or v["unconfirmed"] != 0 or v.get("unconfirmed_actions")
                for v in repeats)):
            raise RecoveryDenied("未确认治疗之后出现额外交易")
        frame, rc = inspect_screen(image_path=path, no_save=True, quiet=False)
        slots = _sold_slots(frame)
        if (rc or frame["source"] != "offline_image" or frame["scene"] != "shop" or frame.get("danger_flags")
                or "CONNECTING" not in _words(frame) or len(slots) != 2
                or not _paid_shop_labels(frame, balance, slots=slots)):
            raise RecoveryDenied("超时画面未核实原货架和经费")
        return dict(timeout_shop_slots=slots, skill_balance=balance, heal_unconfirmed=True)
    except (OSError, KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        raise RecoveryDenied("商店超时凭据不完整") from exc


def _paid_shop_balance(source, info):
    """Only a complete debit chain on the last open visit can justify skipping purchases."""
    try:
        if (info.get("mode") != "endless_15f" or info.get("team") not in (2, 3) or info.get("preset") != "full_3"
                or info.get("last_scene") != "shop" or not info.get("confirmed_pack") or info["attempt"] != 1
                or type(info.get("entry_starlight")) is not int or info["entry_starlight"] < 1100
                or info.get("skip_skill_floor") is not None or not 6 <= info["floor"] <= 15):
            return None
        saved = read_json(source / "cycle_summary.json")
        beat = read_json(source / "last_progress.json")
        if (saved.get("outcome") != "game_lost" or saved.get("modules_after") is not None
                or saved.get("starlight_after") is not None or beat.get("floor") != info["floor"]
                or beat.get("scene") != "shop" or beat.get("modules_before") != info["modules_before"]
                or not re.fullmatch(r"buy_gifts pass [1-9]\d*", beat.get("detail", ""))
                or beat != read_json(source.parent.parent / "latest_progress.json")):
            return None
        row = read_json(source / "floor_decisions.json")["floors"][-1]
        visit, = row["shops"]
        route = row["routes"][-1]
        if (row["floor"] != info["floor"] or route["enter_clicked"] is not True
                or route["path"] != ["shop"] or visit["returned"] is not False or visit["exit"] is not None
                or visit["unconfirmed"] != 0 or visit.get("skill_refusal") or visit.get("unconfirmed_actions")
                or visit.get("fusion_prompts")):
            return None
        balance = visit["entry"]
        kinds = [d["kind"] for d in visit["debits"]]
        if (kinds[:3] != ["skill_replacement", "skill_replacement", "party_heal"]
                or len(kinds) <= 3 or any(k != "purchase" for k in kinds[3:])):
            return None
        for d in visit["debits"]:
            if (not all(type(n) is int for n in (balance, d["before"], d["after"], d["cost"]))
                    or d["before"] != balance or not 0 < d["cost"] <= balance
                    or balance - d["cost"] != d["after"]):
                return None
            balance = d["after"]
        return balance
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return None


def _paid_shop_matches(info, screen, balance):
    return _check_shelf(info, screen, balance) and _paid_shop_labels(screen, balance)


def _paid_shop_labels(screen, balance, *, slots=None):
    if screen.get("scene") != "shop" or type(balance) is not int or "特殊商店" not in _words(screen):
        return False
    width, height = screen["image_size"]
    values = [i["text"] for i in screen["ocr_items"] if 1080 <= i["cx"] * 2560 / width <= 1300
              and 212 <= i["cy"] * 1440 / height <= 325 and (i.get("score") or 0) >= .9]
    return values == [str(balance)] and _sold_slots(screen) == ([1, 2] if slots is None else slots)


def _verify_paid_shop(source, out_dir, info, initial, display, read_resources, balance):
    """Revalidate the saved menu and both lobby receipts across a real game restart."""
    prior = _previous_run(out_dir)
    game = current_game_start()
    previous = read_json(prior / "recovery.json") if prior else {}
    try:
        stopped = read_json(prior / "cycle_summary.json")
        lost = (source / "cycle_summary.json").stat().st_mtime
        menu_time = previous["menu_verified_at"]
        if (source.parent != out_dir.parent or prior <= source or not game
                or not info["last_progress_at"] <= lost < game <= menu_time <= time.time()
                or stopped.get("outcome") != "recovery_denied" or stopped.get("team") != info["team"]
                or stopped.get("mode") != info["mode"] or (prior / "last_progress.json").exists()
                or any(previous.get(k) != v for k, v in info.items())
                or previous.get("confirmed_at") or previous.get("infinity_menu") is not True
                or not _paid_shop_matches(info, initial, balance)):
            raise RecoveryDenied("游戏重启后原店凭据不符")
        modules = _landing_modules(prior, info, menu_time, read_resources, not_before=game)
        for part in ("menu", "dialog", "after"):
            path = prior / f"recover_{part}.png"
            stamp = path.stat().st_mtime
            if not (game <= stamp <= menu_time if part != "after" else menu_time <= stamp <= time.time()):
                raise RecoveryDenied("商店续局时间不符")
            frame, rc = inspect_screen(image_path=path, no_save=True, quiet=False)
            if rc or frame.get("source") != "offline_image" or frame.get("danger_flags"):
                raise RecoveryDenied("原店续局凭据无法读取")
            if part == "after":
                if not _paid_shop_labels(frame, balance):
                    raise RecoveryDenied("首次回店经费或已购标识不符")
            else:
                pos = _save_fields(info, frame, dialog=part == "dialog")
                if not _infinity_save(info, frame) or (part == "dialog" and list(pos) != previous["continue_position"]):
                    raise RecoveryDenied("原店卡包或继续按钮不符")
    except (OSError, AttributeError, TypeError, KeyError, IndexError, ValueError) as exc:
        raise RecoveryDenied("缺少游戏重启后的原店证据") from exc
    second, rc = inspect_screen(display=display, save_path=out_dir / "recover_after.png", quiet=False)
    if (rc or not _paid_shop_matches(info, second, balance) or current_game_start() != game
            or _paid_shop_balance(source, info) != balance):
        raise RecoveryDenied("原店余额或游戏进程发生变化")
    info.update(landing_source=prior.name, menu_verified_at=menu_time, landing_modules=modules,
                paid_shop_balance=balance)
    record_resume(info, out_dir, "shop")


def _landing_modules(prior, info, menu_time, read_resources, *, not_before=None):
    """A daily run may have converted stamina between the interrupted shop and re-entry."""
    from PIL import Image

    values = []
    if not_before is None:
        not_before = info["interrupted_at"]
    try:
        for name in ("lobby_before.png", "recover_lobby.png"):
            frame = prior / name
            if not not_before <= frame.stat().st_mtime <= menu_time:
                raise RecoveryDenied("续局大厅画面与存档时间不符")
            with Image.open(frame) as shot:
                values.append(read_resources(shot)[0])
    except OSError as exc:
        raise RecoveryDenied("续局大厅画面缺失或损坏") from exc
    if (any(type(n) is not int for n in values) or values[0] != values[1]
            or values[0] < max(10, info["modules_before"])):
        raise RecoveryDenied("续局大厅两次模块数不符或减少")
    return values[0]


def verify_in_place_shop(source, out_dir, info, initial, display, *, read_resources):
    """Continue a save that already landed on the shelf before the last runner stopped."""
    if (balance := _paid_shop_balance(source, info)) is not None:
        return _verify_paid_shop(source, out_dir, info, initial, display, read_resources, balance)
    if (info.get("mode") != "endless_15f" or not _returned_to_shelf(info, initial)
            or not (current_game_start() or math.inf) <= info["started_at"]
            or source.parent != out_dir.parent):
        raise RecoveryDenied("未核实原商店和经费")
    prior = max((d for d in out_dir.parent.glob("run_*") if d.is_dir() and source.name < d.name < out_dir.name),
                default=None)
    if not prior:
        raise RecoveryDenied("缺少上次续局记录")
    previous = read_json(prior / "recovery.json")
    stopped = read_json(prior / "cycle_summary.json")
    if (stopped.get("outcome") != "recovery_denied" or stopped.get("team") != info["team"]
            or stopped.get("mode") != info["mode"] or (prior / "last_progress.json").exists()
            or any(previous.get(k) != v for k, v in info.items() if k != "skill_balance")
            or previous.get("skill_balance", info["skill_balance"]) != info["skill_balance"]
            or previous.get("confirmed_at") or not previous.get("continue_position")
            or type(previous.get("menu_verified_at")) not in (int, float)
            or not info["interrupted_at"] <= previous["menu_verified_at"] <= time.time()
            or not all((prior / f"recover_{name}.png").is_file() for name in ("menu", "dialog", "after"))):
        raise RecoveryDenied("上次继续记录与当前商店不一致")
    if previous.get("landing_source"):
        # The immediately preceding attempt confirmed the menu but never went
        # through the lobby. Its own predecessor holds the two module readings.
        lobby = _previous_run(prior)
        if (not lobby or lobby.name != previous["landing_source"] or _previous_run(lobby) != source
                or previous.get("infinity_menu") is not True
                or stopped.get("error_detail") != "继续后未确认原局落点"):
            raise RecoveryDenied("原店续局入口记录不连续")
        saved, rc = inspect_screen(image_path=prior / "recover_menu.png", no_save=True, quiet=False)
        if rc or saved.get("source") != "offline_image" or saved.get("danger_flags"):
            raise RecoveryDenied("未确认上次入口画面")
        checked = dict(info)
        _save_fields(checked, saved, dialog=False)
        _verify_prior_menu(source, prior, checked, read_resources)
        modules = checked["landing_modules"]
        if modules != previous.get("landing_modules"):
            raise RecoveryDenied("上次入口模块数与大厅不符")
    else:
        modules = _landing_modules(prior, info, previous["menu_verified_at"], read_resources)
    second, rc = inspect_screen(display=display, save_path=out_dir / "recover_after.png", quiet=False)
    if rc or not _returned_to_shelf(info, second):
        raise RecoveryDenied("原店第二次经费或画面核对失败")
    info.update(landing_source=prior.name, menu_verified_at=previous["menu_verified_at"], landing_modules=modules)
    record_resume(info, out_dir, "shop")


def _map_title_crop(path: Path) -> str:
    """Read the dim pack subtitle at 2x. Native reference is the isolated 2560x1440 map."""
    from PIL import Image, ImageOps

    from scripts.ops.inspect_screen import _run_ocr_on_image

    try:
        with Image.open(path) as image:
            if image.size != (2560, 1440):
                return ""
            strip = image.convert("RGB").crop((55, 237, 465, 305))
            rows = _run_ocr_on_image(ImageOps.autocontrast(strip).resize((820, 136)), quiet=False)
    except (OSError, ValueError, RuntimeError):
        return ""
    if len(rows) != 1 or (rows[0].get("score") or 0) < .95:
        return ""
    return rows[0]["text"].replace(" ", "")


def _shop_map_values(info: dict, screen: dict, *, path: Path | None = None,
                     require_clipped: bool = False) -> tuple[int, int]:
    """Match active map labels and both counters. The save menu also reports mirror_map."""
    if (screen.get("scene") != "mirror_map" or screen.get("floor_hint") != info["floor"]
            or screen.get("danger_flags") or screen.get("capture_error")
            or any(t in "".join(_words(screen)).upper() for t in
                   ("探索状态", "CONNECTING", "服务器", "重试", "取消", "继续", "商店", "放弃", "确认", "购买"))):
        raise RecoveryDenied("未确认商店结束后的清晰地图")
    width, height = screen["image_size"]

    def value(x1, x2, y1, y2):
        matches = [i for i in screen["ocr_items"] if x1 <= i["cx"] * 2560 / width <= x2
                   and y1 <= i["cy"] * 1440 / height <= y2]
        if len(matches) != 1 or (matches[0].get("score") or 0) < .9:
            raise RecoveryDenied("地图标题或资源读数不唯一")
        return matches[0]["text"].replace(" ", "")

    stars, coins = value(2010, 2130, 60, 120), value(2190, 2310, 60, 120)
    title, expected = value(75, 535, 243, 293), info["confirmed_pack"].replace(" ", "")
    clipped = len(expected) >= 5 and title == expected[:-1]
    if require_clipped and not clipped:
        raise RecoveryDenied("上次拒绝与标题截断不符")
    if clipped:
        # A prefix never suffices. Re-read only the same frame, never a newer screenshot.
        if screen.get("source") == "live_display" and screen.get("saved_path"):
            path = Path(screen["saved_path"])
        title = _map_title_crop(path) if path else ""
    if (value(90, 510, 175, 235) != f'正在探索第{info["floor"]}层' or title != expected
            or not all(re.fullmatch("[0-9]{1,5}", v) for v in (stars, coins))
            or int(coins) > info["skill_balance"]):
        raise RecoveryDenied("商店续局的主题或地图资源不符")
    return int(stars), int(coins)


def _confirm_shop_map(info, initial, reference, out_dir, display):
    import cv2

    check_screen(initial)
    expected = _shop_map_values(info, initial)
    path = out_dir / "recover_map.png"
    current, rc = inspect_screen(display=display, save_path=path, quiet=False)
    if rc or current.get("saved_path") != str(path) or _shop_map_values(info, current) != expected:
        raise RecoveryDenied("续局地图两次读数不一致")
    check_screen(current)
    before, after = (cv2.imread(str(p)) for p in (reference, path))
    if before is None or after is None or before.shape != after.shape or before.shape[:2] != (1440, 2560):
        raise RecoveryDenied("缺少原局落点队列画面")
    for slot in range(12):
        x = 430 + slot * 155
        a, b = (img[1270:1360, x-43:x+43] for img in (before, after))
        if a.std() < 15 or cv2.absdiff(a, b).mean() > 8:
            raise RecoveryDenied("原局落点的罪人队列发生变化")
    # A lower balance could include a delayed purchase. Do not attribute the difference to healing.
    info.update(map_starlight=expected[0], map_coins=expected[1])
    record_resume(info, out_dir, "mirror_map")


def verify_in_place_shop_map(source, out_dir, info, initial, display, *, read_resources):
    """An earlier entrance check can land beyond the shop. Never open the save twice."""
    prior, modules, when = shop_map_origin(source, out_dir, info, initial, display, read_resources=read_resources)
    info.update(landing_source=prior.name, landing_modules=modules, menu_verified_at=when)
    _confirm_shop_map(info, initial, prior / "recover_after.png", out_dir, display)


def _map_read_rejection(prior: Path, info: dict, *, captured: bool) -> bool:
    failed = read_json(prior / "cycle_summary.json")
    files = {p.name for p in prior.iterdir()}
    allowed = {"cycle_summary.json", "cycle_review.json", "review-case.json"}
    if captured:
        allowed.add("recover_initial.png")
    return (failed.get("outcome") == "recovery_denied" and failed.get("mode") == info["mode"]
            and failed.get("team") == info["team"] and failed.get("error_detail") == "商店续局的主题或地图资源不符"
            and files <= allowed and ("recover_initial.png" in files) == captured)


def shop_map_origin(source, out_dir, info, initial, display, *, read_resources):
    """Reconcile a captured, clipped title and at most one earlier legacy pre-input rejection."""
    prior = _previous_run(out_dir)
    if prior and info.get("timeout_shop_slots"):
        if _map_read_rejection(prior, info, captured=True):
            path = prior / "recover_initial.png"
            shot, rc = inspect_screen(image_path=path, no_save=True, quiet=False)
            if (rc or shot.get("source") != "offline_image" or not info["interrupted_at"] <= path.stat().st_mtime <= time.time()
                    or _shop_map_values(info, shot, path=path, require_clipped=True) != _shop_map_values(info, initial)):
                raise RecoveryDenied("截断标题的原始截图与当前地图不一致")
            prior = _previous_run(prior)
        if prior and _map_read_rejection(prior, info, captured=False):
            prior = _previous_run(prior)
    if (not managed_display.matches(display) or not info.get("timeout_shop_slots") or not prior or _previous_run(prior) != source
            or (prior / "last_progress.json").exists() or not (current_game_start() or math.inf) <= info["started_at"]):
        raise RecoveryDenied("没有相邻的商店断线续局记录")
    check_screen(initial)
    stopped = read_json(prior / "cycle_summary.json")
    prev = read_json(prior / "recovery.json")
    when = prev.get("menu_verified_at")
    if (stopped.get("outcome") != "recovery_denied" or stopped.get("error_detail") != "继续后未确认原局落点"
            or stopped.get("team") != info["team"] or stopped.get("mode") != info["mode"]
            or prev.get("confirmed_at") or prev.get("infinity_menu") is not True
            or any(prev.get(k) != v for k, v in info.items()) or type(when) not in (int, float)
            or not info["interrupted_at"] <= when <= time.time()):
        raise RecoveryDenied("上次商店落点核验记录不一致")
    modules = _landing_modules(prior, info, when, read_resources)
    if modules != prev.get("landing_modules"):
        raise RecoveryDenied("上次大厅模块与记录不符")
    for tag in ("menu", "dialog", "after"):
        path = prior / f"recover_{tag}.png"
        low, high = (when, when + 90) if tag == "after" else (info["interrupted_at"], when)
        if not path.is_file() or not low <= path.stat().st_mtime <= min(high, time.time()):
            raise RecoveryDenied("上次商店续局截图时间不符")
        shot, rc = inspect_screen(image_path=path, no_save=True, quiet=False)
        if rc or shot.get("source") != "offline_image" or shot.get("danger_flags"):
            raise RecoveryDenied("无法核对上次商店续局截图")
        if tag == "after":
            if _shop_map_values(info, shot, path=path) != _shop_map_values(info, initial):
                raise RecoveryDenied("地图与上次续局的落点不一致")
        else:
            pos = _save_fields(info, shot, dialog=tag == "dialog")
            if tag == "dialog" and list(pos) != prev.get("continue_position"):
                raise RecoveryDenied("原局继续位置不符")
    return prior, modules, when


def verify_in_place_menu(source, out_dir, info, initial, *, read_resources, display=None):
    """An in-dungeon map is already past the save entrance. Do not click Enter there."""
    if (floor := initial.get("floor_hint")) in (14, 15) and f"正在探索第{floor}层" in _words(initial):
        from scripts.ops import mirror_boss_map

        mirror_boss_map.verify(source, out_dir, info, initial, display)
        return True
    check_save(info, initial, dialog=False)
    if not _infinity_save(info, initial):
        raise RecoveryDenied("未核实无限镜牢当前主题")
    _verify_prior_menu(source, out_dir, info, read_resources)
    return False


def _verify_prior_menu(source, out_dir, info, read_resources):
    prior = _previous_run(out_dir)
    shop = info.get("last_scene") == "shop" and info.get("skip_skill_floor") == info["floor"]
    if (not prior or _previous_run(prior) != source
            or not (current_game_start() or math.inf) <= (info.get("started_at") or 0)
            or not (shop or _late_playback(info))
            or type(info.get("interrupted_at")) not in (float, int) or type(info.get("modules_before")) is not int):
        raise RecoveryDenied("无法关联上次暂停的无限镜牢入口")
    stopped = read_json(prior / "cycle_summary.json")
    if (stopped.get("mode") != info["mode"] or stopped.get("team") != info["team"]
            or stopped.get("outcome") != "recovery_denied"
            or stopped.get("error_detail") != "无法核实同一困难镜牢存档"
            or any((prior / name).exists() for name in ("last_progress.json", "recovery.json", "recover_dialog.png",
                                                        "recover_after.png"))):
        raise RecoveryDenied("上次续局并非停在未进入的入口")
    menu = prior / "recover_menu.png"
    if not menu.is_file() or not info["interrupted_at"] <= menu.stat().st_mtime <= time.time():
        raise RecoveryDenied("上次入口时间不符")
    saved, rc = inspect_screen(image_path=menu, no_save=True, quiet=False)
    if (rc or saved.get("source") != "offline_image" or saved.get("danger_flags")
            or not _infinity_save(info, saved)):
        raise RecoveryDenied("上次入口画面与本局不匹配")
    _save_fields(info, saved, dialog=False)
    modules = _landing_modules(prior, info, menu.stat().st_mtime, read_resources)
    info.update(landing_source=prior.name, landing_modules=modules, infinity_menu=True)


def enter_save(auto, info, out_dir, display, *, after_loss=False, after_clear=False, debit_balance=None,
               read_resources=None):
    """After a terminal run only verify a fresh entrance. Otherwise require the matching save."""

    def frame(stage):
        screen, rc = inspect_screen(display=display, save_path=out_dir / f"recover_{stage}.png", quiet=False)
        if rc:
            raise RecoveryDenied("无法截图")
        check_screen(screen)
        return screen

    def click(target, *, verify_drive=False):
        if auto.take_screenshot() is None:
            raise RecoveryDenied(f"未确认导航按钮 {target}")
        if verify_drive and not auto.find_element(target, model="normal"):
            # Drive can still show the old window after the first transition.
            # Recheck the live page once before any Mirror input. Do not tap Drive again.
            ready = frame("drive_ready")
            if (ready["scene"] != "lobby" or not {"玻璃窗", "驾驶席"} <= set(_words(ready))
                    or auto.take_screenshot() is None or not auto.find_element(target, model="normal")):
                raise RecoveryDenied(f"未确认导航按钮 {target}")
        if not auto.click_element(target, offset=False, model="normal"):
            raise RecoveryDenied(f"未确认导航按钮 {target}")
        auto.mouse_to_blank()
        auto.sleep(2)

    check_empty = after_loss or after_clear or debit_balance is not None
    slots = info.get("timeout_shop_slots")
    if slots and (not read_resources or not managed_display.matches(display) or check_empty or info.get("infinity_menu")
                  or _previous_run(out_dir) != out_dir.parent / info["source"]):
        raise RecoveryDenied("商店超时仅允许从原局相邻的空闲大厅续局")
    if not check_empty and (info.get("infinity_menu") or info.get("hollow_menu")):
        menu = frame("menu")
    else:
        lobby = frame("lobby")
        if lobby["scene"] != "lobby":
            raise RecoveryDenied("大厅被遮挡")
        if slots:
            info["landing_modules"] = _landing_modules(out_dir, info, time.time(), read_resources)
        drove = not auto.find_element("home/mirror_dungeons_assets.png", take_screenshot=True)
        if drove:
            click("home/drive_assets.png")
        menu = frame("drive")
        if menu["scene"] == "lobby":
            verify = (drove and debit_balance is not None and managed_display.matches(display)
                      and {"玻璃窗", "驾驶席"} <= set(_words(menu)))
            click("home/mirror_dungeons_assets.png", verify_drive=verify)
            menu = frame("menu")
    if check_empty:
        options = dict(after_clear=after_clear, debit_balance=debit_balance)
        balance = check_empty_entrance(info, menu, **options)
        auto.sleep(0.5)
        if check_empty_entrance(info, frame("empty"), **options) != balance:
            raise RecoveryDenied("两次入口余额不一致，停止换队")
        return balance
    check_save(info, menu, dialog=False)
    if _infinity_save(info, menu):
        info["infinity_menu"] = True
        if "[INFINITY]" not in "".join(_words(menu)):
            auto.sleep(.35)
            check_save(info, frame("menu_check"), dialog=False)
    click("mirror/road_to_mir/enter_assets.png")
    dialog = frame("dialog")
    pos = check_save(info, dialog, dialog=True)
    info.update(menu_verified_at=time.time(), continue_position=list(pos))
    write_json(out_dir / "recovery.json", info)
    auto.mouse_click(*pos)
    auto.mouse_to_blank()
    auto.sleep(2)

    for _ in range(8):
        d, rc = inspect_screen(display=display, save_path=out_dir / "recover_after.png", quiet=False)
        if not rc:
            if _confirm_sold_farm_gift(info, out_dir, display, d):
                record_resume(info, out_dir, "shop")
                return
            shelf = _returned_to_shelf(info, d)
            if shelf is None:
                # Already checked the scene and modal guard. Wait without clicking again.
                auto.sleep(1)
                continue
            if shelf:
                if slots:
                    second, rc2 = inspect_screen(display=display, save_path=out_dir / "recover_shelf.png", quiet=False)
                    if rc2 or not all(
                        _returned_to_shelf(info, shot)
                        and not any(x in "".join(_words(shot)).upper() for x in ("CONNECTING", "服务器", "重试"))
                        and _paid_shop_labels(shot, info["skill_balance"], slots=slots) for shot in (d, second)
                    ):
                        raise RecoveryDenied("原商店重连后经费或货架不符")
                    info["paid_shop_balance"] = info["skill_balance"]
                record_resume(info, out_dir, "shop")
                return
            check_screen(d)
            # A battle tip about passive skills can match the detail drawer.
            # Wait for the landing without clicking or closing anything.
            text = "".join(_words(d)).replace(" ", "")
            if d["scene"] == "battle_detail_drawer" and "战斗小贴士" in text and "NOWLOADING" in text.upper():
                auto.sleep(1)
                continue
            landed = d["scene"] == "mirror_map" and d.get("floor_hint") == info["floor"] and "探索状态" not in _words(d)
            if info.get("hollow_restart") and (landed or d["scene"] == "battle"):
                if current_game_start() != info["landing_game"]:
                    raise RecoveryDenied("九队继续后游戏进程发生变化")
                if not landed:
                    if not _live_solo_pair(out_dir.parent / info["original_farm"], out_dir, display,
                                           info["landing_game"]):
                        raise RecoveryDenied("继续后未核实同一首领初始战斗栏，停止操作")
                    info["hollow_controls"] = True
                record_resume(info, out_dir, d["scene"])
                return
            if slots and landed:
                _confirm_shop_map(info, d, out_dir / "recover_after.png", out_dir, display)
                return
            if not slots and (landed or (d["scene"] == "battle" and d.get("wave_hint"))):
                record_resume(info, out_dir, d["scene"])
                return
            if d["scene"] not in ("unknown", "loading", "pause_dialog"):
                break
        auto.sleep(1)
    raise RecoveryDenied("继续后未确认原局落点")


def record_resume(info, out_dir, scene):
    now = time.time()
    info.update(confirmed_at=now, resumed_scene=scene, gap_sec=round(now - info["last_progress_at"], 2))
    interrupted = info.get("interrupted_at")
    if type(interrupted) in (float, int) and info["last_progress_at"] <= interrupted <= now:
        info["recovery_sec"] = round(now - interrupted, 2)
    write_json(out_dir / "recovery.json", info)


def same_battle(info, screen, game_start):
    """A surviving battle must match the last wave and predate this run. No input here."""
    check_screen(screen)
    marker = info.get("last_wave_turn")
    if (
        info.get("last_scene") not in {"battle", "extreme_battle"}
        or screen["scene"] != "battle"
        or not game_start
        or not info.get("started_at")
        or game_start > info["started_at"]
        or not isinstance(marker, (tuple, list))
        or len(marker) != 3
        or (info.get("modules_before") or 0) < 10
        or screen.get("floor_hint") not in (None, info["floor"])
    ):
        return False
    return screen.get("wave_hint") == f"WAVE {marker[0]}/{marker[1]}"


def _battle_hud(path, *, pending_retry=False, allow_slide=False, same_turn_two=False):
    """The full-screen OCR can keep WAVE and TURN but drop the fraction between them."""
    from PIL import Image

    from scripts.ops.inspect_screen import _run_ocr_on_image

    try:
        with Image.open(path) as image:
            w, h = image.size
            if h < 720 or abs(w / h - 16 / 9) > .02:
                return None
            crop = image.crop((0, 0, round(236 * h / 1440), round(195 * h / 1440)))
            items = _run_ocr_on_image(crop, quiet=False)
            # The top panel can slide entirely off screen instead of dimming.
            # A labelled TURN alone can only delay a second read, never confirm WAVE.
            if (allow_slide and len(items) == 2 and items[0].get("text") == "TURN"
                    and re.fullmatch(r"[1-9][0-9]{0,2}", items[1].get("text", ""))
                    and all(.90 <= (item.get("score") or 0) <= 1 for item in items)):
                return "SLIDE", int(items[1]["text"])
            # F13 retry and F10 continuing turn read "2" at only 70-76%.
            # Require both upright digit crops to agree with the original
            # token. Never repair an unlabeled, competing or ENEMY reading.
            if ((pending_retry or same_turn_two) and len(items) == 4
                    and [r.get("text") for r in items[:3]] == ["WAVE", "1/1", "TURN"]
                    and all(.90 <= (r.get("score") or 0) <= 1 for r in items[:3])
                    and items[3].get("text") == "2" and .70 <= (items[3].get("score") or 0) < .90):
                import numpy as np

                from module.expert.extreme_battle import _read_turn_digits

                tight = crop.convert("L").resize((236, 195)).crop((15, 15, 235, 195))
                if _read_turn_digits(np.asarray(tight)) == "2":
                    return "WAVE 1/1", 2
            # The top row fades out between WAVE and ENEMY, while TURN
            # stays bright. A fade is a reason to wait, never wave evidence.
            header = crop.convert("L").resize((236, 195))
            if (2 <= len(items) <= 4 and header.crop((20, 40, 210, 102)).getextrema()[1] < 135
                    and header.crop((20, 118, 210, 176)).getextrema()[1] >= 175
                    and all((item.get("score") or 0) < .90 for item in items[:-2])
                    and all(.9 <= (item.get("score") or 0) <= 1 for item in items[-2:])
                    and items[-2]["text"].strip() == "TURN"
                    and re.fullmatch(r"[1-9][0-9]{0,2}", items[-1]["text"].strip())):
                return "FADE", int(items[-1]["text"].strip())
    except (OSError, RuntimeError, ValueError):
        return None
    if len(items) not in (3, 4) or any(not .90 <= (item.get("score") or 0) <= 1 for item in items[-3:]):
        return None
    *labels, fraction, turn, number = (item["text"].strip() for item in items)
    if turn != "TURN" or not re.fullmatch(r"[1-9][0-9]{0,2}", number):
        return None
    # ENEMY alternates with WAVE at the same coordinates. During the fade
    # the red caption can vanish. A two-digit denominator is never a wave.
    if labels != ["WAVE"] and re.fullmatch(r"[0-9]{1,2}/[1-9][0-9]", fraction):
        # The red ENEMY text can be misread even while the count is clear.
        badge = crop.convert("RGB").resize((236, 195)).crop((16, 52, 94, 99))
        red = sum(r > 100 and g < 50 and b < 50 for r, g, b in badge.getdata())
        if labels in ([], ["ENEM"], ["ENEMY"]) or red >= 180:
            return "ENEMY", int(number)
    if (labels != ["WAVE"] or not .90 <= (items[0].get("score") or 0) <= 1
            or not re.fullmatch(r"[1-9]/[1-9]", fraction)):
        return None
    return f"WAVE {fraction}", int(number)


def _unassigned_solo_frame(frame, reference):
    """Require the same unlit first turn, portrait, skill, target and resources."""
    import cv2
    import numpy as np

    from module.expert import extreme_battle as battle

    if (frame is None or frame.shape != (1440, 2560, 3) or reference is None
            or reference.shape != frame.shape or not battle._opening_assignment_visible(frame, 1)
            or battle._compact_lit_gear(frame, 1., opening_slots=1)
            or battle._read_wave_turn(frame, 1.) != ("1/1", "1") or battle._is_ego_wheel_open(frame)[0]):
        return False
    for x1, y1, x2, y2, drift in ((1150, 1250, 1260, 1370, 0), (1160, 1100, 1260, 1190, 0),
                                  (1460, 1040, 1660, 1220, 0), (1910, 687, 2210, 801, 12),
                                  (2423, 258, 2559, 915, 0)):
        a = reference[y1:y2, x1:x2]
        dx = dy = 0
        if drift:
            # The floating enemy name and HP moved together by (6,4).
            # Only align this panel. All HUD controls stay at fixed positions.
            patch = frame[y1-drift:y2+drift, x1-drift:x2+drift]
            _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(patch, a, cv2.TM_CCOEFF_NORMED))
            dx, dy = x - drift, y - drift
        b = frame[y1+dy:y2+dy, x1+dx:x2+dx]
        if (np.std(a) < 12 or cv2.absdiff(a, b).mean() > 8
                or cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] < .95):
            return False
    return True


def _rejected_solo_probe(path, info, reference):
    """Only a read-only rejection at the first comparison may bridge a run."""
    import cv2

    frame, summary = path / "recover_battle_1.png", path / "cycle_summary.json"
    if (path.is_symlink() or frame.is_symlink() or summary.is_symlink()
            or set(path.iterdir()) != {frame, summary} or not frame.is_file() or not summary.is_file()):
        return False
    s = read_json(summary)
    return (set(s) == {"mode", "team", "outcome", "error_detail", "timestamp"}
            and s["mode"] == "farm_hard" and s["team"] == 1 and s["outcome"] == "recovery_denied"
            and s["error_detail"] == "九队首领战操作栏与中断时不一致，保留现场"
            and info["interrupted_at"] < frame.stat().st_mtime <= summary.stat().st_mtime <= time.time()
            and _unassigned_solo_frame(cv2.imread(str(frame)), reference))


def _verify_hollow_menu(prior, info, initial):
    """Only bridge a single rejection before the entrance button, in the same relaunched game."""
    from scripts.ops.mirror_credit import _field, _ocr

    check_save(info, initial, dialog=False)
    names = ("lobby_before.png", "recover_lobby.png", "recover_drive.png", "recover_menu.png", "cycle_summary.json")
    files = [prior / name for name in names]
    if (prior.is_symlink() or set(prior.iterdir()) != set(files)
            or any(f.is_symlink() or not f.is_file() for f in files)):
        raise RecoveryDenied("上次入口核验已有其他操作或缺失画面")
    times = [f.stat().st_mtime for f in files]
    stop = read_json(files[-1])
    if (not info["landing_game"] <= times[0] <= times[-1] <= time.time()
            or sorted(times) != times or times[-1] - times[0] > 60
            or set(stop) != {"mode", "team", "outcome", "error_detail", "timestamp"}
            or (stop["mode"], stop["team"], stop["outcome"]) != ("farm_hard", 1, "recovery_denied")
            or stop["error_detail"] != "一层困难卡包或重登进程与原局不符"):
        raise RecoveryDenied("上次中断不在九队原存档入口")
    saved, rc = inspect_screen(image_path=files[3], no_save=True, quiet=False)
    if rc or saved.get("source") != "offline_image" or saved.get("danger_flags"):
        raise RecoveryDenied("无法验证历史入口")
    _save_fields(info, saved, dialog=False)
    amounts = []
    for path in files[:2]:
        frame = _ocr(path)
        text = _field(frame, 922, 1282, 80, 36)
        if not text or not text.isdecimal() or _field(frame, 1963, 1311, 70, 35) != "驾驶席":
            raise RecoveryDenied("未核实重登大厅资源")
        amounts.append(int(text))
    if amounts[0] != amounts[1]:
        raise RecoveryDenied("上次入口的两次模块数不符")
    verify_hollow_balance(info, amounts[0])
    info.update(hollow_menu=True, landing_source=prior.name)


def verify_hollow_restart(source, info, initial, out_dir, display):
    """Check a relaunched game at the lobby or its verified, untouched save menu."""
    from module.expert.hollow_farm import roster_matches
    from scripts.ops.mirror_credit import _field, _ocr

    check_screen(initial)
    game = current_game_start(candidates=initial["processes"]["limbus"])
    later = [p for p in source.parent.glob("farm_*") if p > source and p != out_dir and p.is_dir()]
    if (not managed_display.matches(display) or not info.get("hollow_restart")
            or not game or not info["interrupted_at"] < game <= time.time() <= info["interrupted_at"] + 1800
            or source.name != info["source"] or source.parent != out_dir.parent or not source < out_dir
            or (later and (len(later) != 1 or later[0] >= out_dir or initial["scene"] != "mirror_map"))
            or (not later and initial["scene"] != "lobby")):
        raise RecoveryDenied("未核实重登后的空闲大厅与最近的九队存档")
    first = source.parent / info["original_farm"]
    lobby = _ocr(first / "lobby_before.png")
    roster, size = _ocr(first / "hollow_roster_verified.png")
    if (_field(lobby, 922, 1282, 80, 36) != str(info["modules_before"])
            or _field(lobby, 1963, 1311, 70, 35) != "驾驶席" or size != (2560, 1440)
            or not roster_matches(roster, deployment=True) or current_game_start() != game):
        raise RecoveryDenied("未确认首场第九编队与大厅凭据")
    info["landing_game"] = game
    if later:
        _verify_hollow_menu(later[0], info, initial)


def verify_hollow_balance(info, balance):
    """Do not attribute separately receipted daily EXP debits to the Mirror run."""
    from scripts.ops.daily_schedule import EXP_MODULES, EXP_TARGET, DailyPlan

    plan = DailyPlan()
    if (type(balance) is not int or balance < 10 or plan.status() != "complete"
            or not info.get("landing_game") or current_game_start() != info["landing_game"]):
        raise RecoveryDenied("未核实九队重登进程、日常或模块下限")
    original = info["modules_before"]
    if balance != original:
        payments = plan.data.get("exp_receipts")
        if (not isinstance(payments, list) or len(payments) != EXP_TARGET or plan.data.get("modules") != balance
                or not info["landing_game"] <= plan.data.get("updated_at", 0) <= time.time()):
            raise RecoveryDenied("九队重登后模块发生未确认的变化")
        for n in range(1, EXP_TARGET + 1):
            expected = [dict(number=EXP_TARGET-n+i+1, before=original-i*EXP_MODULES,
                             after=original-(i+1)*EXP_MODULES) for i in range(n)]
            if payments[-n:] == expected and expected[-1]["after"] == balance:
                info["daily_exp_debits"] = expected
                break
        else:
            raise RecoveryDenied("经验本凭据不能解释原局期间的模块变化")
    info["landing_modules"] = balance


def verify_hollow_controls(source, info, initial, out_dir, display):
    """An interrupted trial can only return to its original, untouched solo selection."""
    import cv2

    from module.expert.hollow_farm import roster_matches
    from scripts.ops.mirror_credit import _field, _ocr

    check_screen(initial)
    game = current_game_start()
    if (not info.get("hollow_controls") or not managed_display.matches(display) or not game or game > info["started_at"]
            or initial["scene"] != "battle" or initial.get("floor_hint") not in (None, 1)
            or initial.get("wave_hint") not in (None, "WAVE 1/1")
            or source.parent != out_dir.parent or source.name != info["source"] or out_dir <= source
            or not 0 <= time.time() - info["interrupted_at"] <= 1800):
        return False
    between = [p for p in source.parent.glob("farm_*") if source < p < out_dir and p.is_dir()]
    if len(between) > 1:
        return False
    lobby = _ocr(source / "lobby_before.png")
    roster, size = _ocr(source / "hollow_roster_verified.png")
    if (_field(lobby, 922, 1282, 80, 36) != str(info["modules_before"])
            or _field(lobby, 1963, 1311, 70, 35) != "驾驶席" or size != (2560, 1440)
            or not roster_matches(roster, deployment=True)):
        return False
    reference = cv2.imread(str(source / "hollow_controls_空洞.png"))
    if not _unassigned_solo_frame(reference, reference):
        return False
    if between and not _rejected_solo_probe(between[0], info, reference):
        return False
    return (_live_solo_pair(source, out_dir, display, game)
            and checkpoint(source, "farm_hard", 1, "value") == info)


def _live_solo_pair(source, out_dir, display, game):
    """The HUD must match, but a pixel-identical whole battle may be a frozen renderer."""
    import cv2
    import numpy as np

    reference = cv2.imread(str(source / "hollow_controls_空洞.png"))
    previous = None
    for index in (1, 2):
        path = out_dir / f"recover_battle_{index}.png"
        if path.exists() or path.is_symlink():
            return False
        screen, rc = inspect_screen(display=display, save_path=path, quiet=False)
        check_screen(screen)
        current = cv2.imread(str(path))
        if (rc or screen["scene"] != "battle" or screen.get("wave_hint") not in (None, "WAVE 1/1")
                or screen.get("floor_hint") not in (None, 1)
                or current_game_start(candidates=screen["processes"]["limbus"]) != game
                or np.array_equal(previous, current) or not _unassigned_solo_frame(current, reference)):
            return False
        previous = current
    return current_game_start() == game


def _corner_items(screen):
    return [t for t in screen["ocr_items"] if 0 <= t.get("cx", -1) < 215 and 38 <= t.get("cy", -1) < 186]


def _matches_split_header(screen, hud):
    """Require the full-frame labels and digits to agree with the independent corner crop."""
    if list(screen.get("image_size") or []) != [2560, 1440]:
        return False
    header = _corner_items(screen)
    words = ["TURN", str(hud[1])]
    positions = [(58, 147), (143, 147)]
    if hud[0] != "SLIDE":
        words[:0] = ["WAVE", hud[0].removeprefix("WAVE ")]
        positions[:0] = [(58, 74), (143, 74)]
    if [t.get("text") for t in header] != words or not all(.90 <= (t.get("score") or 0) <= 1 for t in header):
        return False
    return all(abs(t["cx"] - x) <= 20 and abs(t["cy"] - y) <= 15
               for t, (x, y) in zip(header, positions, strict=True))


def verify_surviving_battle(info, initial, out_dir, display):
    if "farm_stage" in info or noir_surge.applies(info):
        return (mirror_farm_stage if "farm_stage" in info else noir_surge).verify(info, initial, out_dir, display)
    start, pending, partial = current_game_start(), info.get("pending_retry") is True, info.get("submitted_turn_only")
    matched = same_battle(info, initial, start)
    if matched and not pending and partial is None:
        return True
    marker = info.get("last_wave_turn")
    if (not start or start > (info.get("started_at") or 0) or (info.get("modules_before") or 0) < 10
            or info.get("last_scene") not in {"battle", "extreme_battle"}
            or initial["scene"] != "battle"
            or initial.get("floor_hint") not in (None, info["floor"])
            or not isinstance(marker, (list, tuple)) or len(marker) != 3
            or not all(type(n) is int and n >= 1 for n in marker) or marker[0] > marker[1]):
        return False
    next_wave = None
    if info.get("cycle_playback") is True and marker[0] < marker[1]:
        next_wave = f"WAVE {marker[0] + 1}/{marker[1]}"
    if partial is not None:
        header = _corner_items(initial)
        first = [t.get("text") for t in header if t["cy"] < 110]
        turn = [t for t in header if t["cy"] >= 110]
        if (pending or next_wave or marker[0] != marker[1] or type(partial) is not int or partial != marker[2] + 1
                or not 0 <= time.time() - info["interrupted_at"] <= 1800
                or [t.get("text") for t in turn] != ["TURN", str(partial + 1)]
                or not all(.90 <= (t.get("score") or 0) <= 1 for t in turn)
                or ("WAVE" in first and first != ["WAVE", f"{marker[0]}/{marker[1]}"])
                or (initial.get("wave_hint") is not None and not matched)):
            return False
    elif initial.get("wave_hint") not in (None, next_wave) and not (pending and initial.get("wave_hint") == "WAVE 1/1"):
        return False
    previous = seen_turn = None
    confirm_last = False
    # A known second turn can use digit verification, never the retry's turn rollback.
    same_two = (not pending and partial is None and marker == [1, 1, 2] and info.get("mode") == "endless_15f"
                and info["last_scene"] == "extreme_battle" and 10 <= info["floor"] <= 15)
    for i in range(1, 8):
        # A full ENEMY animation can take five captures. One more read may
        # confirm an exact final-wave pair, never supply the first WAVE.
        if i == 7 and not confirm_last:
            return False
        path = out_dir / f"recover_battle_{i}.png"
        screen, rc = inspect_screen(display=display, save_path=path, quiet=False)
        if rc or screen.get("saved_path") != str(path):
            return False
        check_screen(screen)
        options = {"pending_retry": True} if pending else ({"allow_slide": True} if partial is not None else {})
        if same_two:
            options["same_turn_two"] = True
        hud = _battle_hud(path, **options)
        hud = hud or (mirror_farm_stage.split_hud(path, screen, info) if not options else None)
        if (not hud or screen["scene"] != "battle" or screen.get("floor_hint") not in (None, info["floor"])
                or (seen_turn is not None and hud[1] != seen_turn)):
            return False
        seen_turn = hud[1]
        if same_two and hud == ("WAVE 1/1", 2) and any(
                t["text"] != "2" for view in (initial, screen) for t in _corner_items(view)
                if t["cy"] >= 110 and t["cx"] >= 100):
            return False
        if hud[0] == "SLIDE":
            if (partial is None or hud[1] != partial + 1 or screen.get("wave_hint") is not None
                    or not _matches_split_header(screen, hud)):
                return False
            continue
        if hud[0] in ("ENEMY", "FADE") and screen.get("wave_hint") is None:
            if partial is not None and (hud[1] != partial + 1 or any(t.get("text") == "WAVE" for t in _corner_items(screen))):
                return False
            time.sleep(.35)
            continue
        if ((previous and previous != hud) or initial.get("wave_hint") not in (None, hud[0])
                or screen.get("wave_hint") not in (None, hud[0])):
            return False
        expected = info
        if partial is not None:
            if hud[1] != partial + 1 or not _matches_split_header(screen, hud):
                return False
        elif next_wave and hud[0] == next_wave:
            if not 1 <= hud[1] - marker[2] <= 3:
                return False
            expected = dict(info, last_wave_turn=[marker[0] + 1, marker[1], hud[1]])
        elif (hud[1] not in (marker[2], marker[2] + 1)
              and not (pending and marker[:2] == [1, 1] and marker[2] >= 3 and hud == ("WAVE 1/1", 2))):
            return False
        if not same_battle(expected, dict(screen, wave_hint=hud[0]), start):
            return False
        if previous:
            break
        previous = hud
        confirm_last = partial is not None and i == 6
    else:
        return False
    if current_game_start() != start:
        return False
    info["verified_hud"] = list(previous)
    return True


def current_game_start(*, candidates=None):
    """Require one actual executable. The screen probe also lists wrappers that mention it."""
    from scripts.ops.watchdog_mirror import scan_procs

    _, games = scan_procs()
    if len(games) != 1 or (candidates is not None and not any(p.get("pid") == games[0] for p in candidates)):
        return None
    try:
        return psutil.Process(games[0]).create_time()
    except psutil.Error:
        return None
