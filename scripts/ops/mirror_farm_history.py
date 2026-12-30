"""Reconcile archived Hard 5 runs without issuing game input or editing their receipts."""

from __future__ import annotations

import math
import re
from pathlib import Path

from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_decisions import compact_decisions
from scripts.ops.mirror_state import read_json


def _frozen_link(prior: Path, saved: dict, receipt: dict) -> bool:
    """Check the exact evidence bound at restart. Reporting must not reopen the OCR or input stack."""
    from scripts.ops.mirror_credit import _digest

    if not recovery.frozen_hollow_stop(saved):
        return False
    files = [prior / name for name in ("recover_battle_1.png", "recover_battle_2.png", "recovery.json",
                                       "resume_before.png", "last_progress.json", "hollow_assignment_空洞.png",
                                       "cycle_summary.json")]
    if any(f.is_symlink() or not f.is_file() for f in files):
        return False
    beat = read_json(prior / "last_progress.json")
    return (receipt["original_farm"] == saved["recovery"]["source"]
            and receipt["modules_before"] == saved["modules_before"] == beat["modules_before"]
            and receipt["interrupted_at"] == files[-1].stat().st_mtime
            and receipt["started_at"] == beat["started_at"]
            and receipt["last_progress_at"] == beat["last_progress_at"]
            and receipt["frozen_hashes"] == [_digest(p) for p in files])


def _trial(s: dict) -> bool:
    return (s.get("mode") == "farm_hard" and s.get("team") == 1 and s.get("starlight_preset") == "value"
            and s.get("farm_profile") == "hollow" and s.get("formation_number") == 9
            and s.get("gift_systems") == ["poise", "sinking"])


def _daily_cost(receipt: dict, balance: int) -> int | None:
    prior = receipt["modules_before"]
    items = receipt.get("daily_exp_debits", [])
    if type(balance) is not int or balance < 10 or not isinstance(items, list) or len(items) > 3:
        return None
    for number, row in enumerate(items, 4 - len(items)):
        if row != dict(number=number, before=prior, after=prior - 3):
            return None
        prior -= 3
    return 3 * len(items) if prior == balance == receipt.get("landing_modules") else None


def _check_only(probe: Path, restart: bool, receipt: dict, end: float) -> bool:
    denial = read_json(probe / "cycle_summary.json")
    if restart:
        if not receipt.get("hollow_menu") or receipt.get("landing_source") != probe.name:
            return False
        files = ["lobby_before.png", "recover_lobby.png", "recover_drive.png", "recover_menu.png"]
        reason = "一层困难卡包或重登进程与原局不符"
    else:
        files = ["recover_battle_1.png"]
        reason = "九队首领战操作栏与中断时不一致，保留现场"
    paths = [probe / name for name in [*files, "cycle_summary.json"]]
    if (probe.is_symlink() or set(paths) != set(probe.iterdir()) or any(f.is_symlink() for f in paths)
            or set(denial) != {"mode", "team", "outcome", "error_detail", "timestamp"}
            or (denial["mode"], denial["team"], denial["outcome"], denial["error_detail"])
            != ("farm_hard", 1, "recovery_denied", reason)):
        return False
    times = [receipt["landing_game"] if restart else receipt["interrupted_at"],
             *(f.stat().st_mtime for f in paths), end]
    return times == sorted(times)


def _quote_history(run: Path, summary: dict, names: list[Path]) -> list[tuple[Path, dict]]:
    """Only the actual return to the unpaid quote's original shelf can join two segments."""
    receipt = summary["recovery"]
    if (not isinstance(receipt, dict) or summary.get("team") != 2 or not receipt.get("farm_quote_hashes")
            or summary.get("farm_profile") or summary.get("formation_number") is not None
            or summary.get("gift_systems") != ["bleed", "slash"] or summary.get("starlight_preset") != "value"
            or summary.get("opening_cost") != 0 or summary.get("mode") != "farm_hard"
            or receipt != read_json(run / "recovery.json") or receipt.get("resumed_scene") != "shop"
            or summary != read_json(run / "cycle_summary.json") or summary.get("floor_decisions") != compact_decisions(run)):
        return []
    # A rejected verification may have cancelled the order. It never entered
    # another battle or received a new opening bonus.
    intervening = [names.pop()] if receipt.get("cancelled_quote_source") else []
    source = names.pop()
    if (source.is_symlink() or source.name != receipt["source"] or source.name != summary.get("advisor_source")
            or (source / "resume_before.png").exists() or (source / "recovery.json").exists()):
        return []
    expected = recovery.checkpoint(source, "farm_hard", 2, "value")
    if (not expected.get("farm_quote_hashes") or any(receipt.get(k) != v for k, v in expected.items())
            or summary["start_floor"] != expected["floor"] or expected["floor"] != 4
            or summary["entry_starlight"] != expected["entry_starlight"]
            or summary["modules_before"] != expected["modules_before"]):
        return []
    saved = read_json(source / "cycle_summary.json")
    beat = read_json(run / "last_progress.json")
    row = compact_decisions(run, all_floors=True)[0]
    visit = row["shops"][0]
    if (row["floor"] != expected["floor"] or visit["entry"] != expected["skill_balance"]
            or any(v.get("skill_replacement") or v.get("skill_refusal") for v in row["shops"])
            or beat["modules_before"] != expected["modules_before"]
            or type(saved["elapsed_sec"]) not in (int, float) or not 0 < saved["elapsed_sec"] < math.inf):
        return []
    denied = recovery.checked_cancel_attempt(intervening, expected, run)
    frames = []
    if denied:
        if denied.name != receipt["cancelled_quote_source"]:
            return []
        frames.extend([denied / "recover_initial.png", denied / "cycle_summary.json"])
    frames.append(run / "recover_initial.png")
    if not denied:
        for name in ("pause", "pause_after", "quote", "quote_after"):
            frames.append(run / f"recover_skill_{name}.png")
        if any((run / f"recover_skill_{name}.png").exists() for name in ("choice", "choice_after")):
            frames.extend([run / "recover_skill_choice.png", run / "recover_skill_choice_after.png"])
    elif any(p.name != "recover_skill_shelf.png" for p in run.glob("recover_skill_*.png")):
        return []
    frames.append(run / "recover_skill_shelf.png")
    opening, landing = source / "starlight_entry.png", run / "resume_before.png"
    if any(p.is_symlink() or not p.is_file() for p in (
            *frames, opening, landing, run / "last_progress.json", run / "cycle_summary.json",
            run / "recovery.json", run / "floor_decisions.json")):
        return []
    stop, confirmed = expected["interrupted_at"], receipt["confirmed_at"]
    times = [expected["started_at"], opening.stat().st_mtime, expected["last_progress_at"], stop,
             (source / "cycle_summary.json").stat().st_mtime, *(p.stat().st_mtime for p in frames),
             confirmed, landing.stat().st_mtime, beat["started_at"]]
    if (times != sorted(times) or not 0 <= beat["started_at"] - confirmed <= 30
            or not 0 <= confirmed - stop <= 1800 or receipt["recovery_sec"] != round(confirmed - stop, 2)
            or receipt["gap_sec"] != round(confirmed - expected["last_progress_at"], 2)):
        return []
    timing = dict(floor=expected["floor"], skill_balance=expected["skill_balance"],
                  runner_sec=saved["elapsed_sec"], recovery_sec=receipt["recovery_sec"])
    if denied:
        timing["denied_run"] = denied.name
    return [(source, timing)]


def farm_history(run: Path, summary: dict) -> list[tuple[Path, dict]]:
    """Follow verified F1 resumptions or one farm shop interruption, never arbitrary siblings."""
    if not summary.get("recovery") or run.is_symlink() or summary.get("mode") != "farm_hard":
        return []
    try:
        names = sorted(p for p in run.parent.glob("farm_*") if p <= run and p.is_dir()
                       and re.fullmatch(r"farm_\d{8}_\d{6}", p.name))
        if not names or names.pop() != run:
            return []
        if not _trial(summary):
            return _quote_history(run, summary, names)
        parts = []
        original = None
        for _ in range(2):
            r = summary["recovery"]
            if (not _trial(summary) or summary.get("start_floor") != 1 or r != read_json(run / "recovery.json")
                    or not r or r.get("source") != summary.get("advisor_source") or r["floor"] != 1
                    or r["entry_starlight"] != summary["entry_starlight"]):
                return []
            prior = names.pop()
            check = None
            if prior.name != r["source"]:
                check, prior = prior, names.pop()
            if prior.name != r["source"] or prior.is_symlink():
                return []
            saved = read_json(prior / "cycle_summary.json")
            restart = r.get("hollow_restart") is True
            current = read_json(run / "last_progress.json")
            before = summary["modules_before"]
            if current["modules_before"] != before:
                return []
            cost = 0
            if restart:
                if (parts or r["attempt"] != 2 or not _frozen_link(prior, saved, r)
                        or r.get("resumed_scene") not in ("mirror_map", "battle")
                        or not r["interrupted_at"] < r["landing_game"] < r["confirmed_at"]
                        or bool(check) != bool(r.get("hollow_menu"))):
                    return []
                original = r["original_farm"]
                cost = _daily_cost(r, before)
                if cost is None:
                    return []
                images = ("recover_menu.png", "recover_dialog.png", "recover_after.png")
            else:
                if not recovery.unassigned_hollow_stop(saved):
                    return []
                expected = recovery.checkpoint(prior, "farm_hard", 1, "value")
                if (any(r.get(k) != v for k, v in expected.items()) or not expected.get("hollow_controls")
                        or r["attempt"] != 1 or r["resumed_scene"] != "battle"
                        or before != r["modules_before"] or original and original != prior.name):
                    return []
                images = ("recover_battle_1.png", "recover_battle_2.png")
            paths = [run / name for name in images]
            if any(p.is_symlink() or not p.is_file() for p in [*paths, run / "recovery.json", run / "last_progress.json"]):
                return []
            times = [r["interrupted_at"], *(p.stat().st_mtime for p in paths), r["confirmed_at"], current["started_at"]]
            if (times != sorted(times) or not 0 <= times[-1] - times[-2] <= 30
                    or not 0 <= times[-2] - times[0] <= 1800
                    or r["gap_sec"] != round(r["confirmed_at"] - r["last_progress_at"], 2)
                    or (check and not _check_only(check, restart, r, times[1]))):
                return []
            seconds = saved["elapsed_sec"]
            if (not _trial(saved) or type(seconds) not in (int, float) or not 0 < seconds < math.inf
                    or saved.get("modules_after") is not None or saved.get("entry_starlight") != r["entry_starlight"]):
                return []
            timing = dict(farm_pause=True, runner_sec=seconds, daily_exp_modules=cost,
                          recovery_sec=round(r["confirmed_at"] - r["interrupted_at"], 2))
            if check:
                timing["denied_run"] = check.name
            parts.append((prior, timing))
            if not restart:
                return parts[::-1] if saved.get("start_floor") == 0 and not saved.get("recovery") else []
            run, summary = prior, saved
    except (recovery.RecoveryDenied, KeyError, TypeError, OSError, IndexError, ValueError, AttributeError):
        return []
    return []


def farm_window(first: Path, last: Path, summary: dict) -> float | None:
    """Opening heartbeat to the final lobby. A verified interval does not prove a reward."""
    if (summary.get("outcome"), summary.get("max_floor")) not in (
            ("hopeless_forfeit_failed", 1), ("completed", 5)):
        return None
    try:
        before, after = summary["modules_before"], summary["modules_after"]
        if type(after) is not int or before - after != (0 if summary["max_floor"] == 1 else 5):
            return None
        start = read_json(first / "last_progress.json")["started_at"]
        beat = read_json(last / "last_progress.json")
        opening = (first / "starlight_entry.png").stat().st_mtime
        home = (last / "lobby_after.png").stat().st_mtime
        saved = (last / "cycle_summary.json").stat().st_mtime
        if (beat["floor"] == summary["max_floor"] and read_json(last / "cycle_summary.json") == summary
                and not (last / "lobby_after.png").is_symlink()
                and 0 < start <= opening <= beat["started_at"] <= beat["last_progress_at"] <= home <= saved <= home + 5):
            return round(home - start, 2)
    except (KeyError, TypeError, ValueError, OSError):
        return None
    return None


def battle_debit_origin(run, summary, session_start):
    """Match both same-process battle resumptions to their single paid opening. No input."""

    try:
        names=sorted(p for p in run.parent.glob("farm_*") if p.is_dir() and p<=run
                     and re.fullmatch(r"farm_\d{8}_\d{6}",p.name))
        first,middle,last=names[-3:]
        if (last!=run or any(p.is_symlink() for p in (first,middle,last))
                or read_json(run/"cycle_summary.json")!=summary
                or summary.get("modules_after",0)<20 or summary["modules_before"]-summary["modules_after"]!=5):
            return None
        files=[]
        identity=("mode","team","formation_number","entry_starlight","starlight_preset","modules_before",
                  "gift_systems","noir_dyehouse","noir_faust","farm_policy")
        for path in (first,middle,last):
            files.extend(path/n for n in ("cycle_summary.json","last_progress.json"))
            part=read_json(path/"cycle_summary.json")
            if (any(part[k]!=summary[k] for k in identity) or part.get("starlight_after") is not None
                or read_json(path/"last_progress.json")["modules_before"]!=summary["modules_before"]):
                return None
            if path!=last and (part["outcome"]!="stuck_battle_timeout" or part["modules_after"] is not None
                or any(path.glob("reward*.png")) or any((path/n).exists() or (path/n).is_symlink()
                for n in ("verified_reward.png","lobby_after.png"))):
                return None
            if path==first:
                if (part["start_floor"]!=0 or part["opening_cost"]!=30 or part.get("recovery") or part.get("advisor_source")
                    or (path/"recovery.json").exists() or (path/"recovery.json").is_symlink()):
                    return None
                continue
            if any((path/n).exists() or (path/n).is_symlink() for n in ("lobby_before.png","starlight_entry.png")):
                return None
            prior,floor=(first,3) if path==middle else (middle,5)
            files.extend((path/"recovery.json",path/"resume_before.png"))
            receipt=read_json(path/"recovery.json")
            expected=recovery.checkpoint(prior,"farm_hard",1,"value")
            start=read_json(path/"last_progress.json")["started_at"]
            if (part["opening_cost"]!=0 or part["start_floor"]!=floor or part.get("advisor_source")!=prior.name
                or receipt!=part.get("recovery") or receipt["source"]!=prior.name or receipt["floor"]!=floor
                or receipt["resumed_scene"]!="battle" or receipt.get("repair") or receipt["attempt"]!=1
                or receipt["last_scene"]!="battle" or not receipt.get("last_wave_turn")
                or any(receipt.get(k)!=v for k,v in expected.items())
                or not session_start<=receipt["started_at"]<receipt["interrupted_at"]<=receipt["confirmed_at"]<=start
                or start-receipt["confirmed_at"]>30):
                return None
            if path==middle and (receipt["farm_stage"]["kind"]!="labelled_seven"
                                  or receipt["farm_stage"]["game"]!=session_start):
                return None
        if any(p.is_symlink() or not p.is_file() for p in files):
            return None
        return first, tuple(files)
    except (OSError,TypeError,AttributeError,IndexError,ValueError,KeyError,recovery.RecoveryDenied):
        return None
