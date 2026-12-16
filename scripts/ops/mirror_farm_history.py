"""Reconcile archived Hollow trials without issuing game input or editing their receipts."""

from __future__ import annotations

import math
import re
from pathlib import Path

from scripts.ops import mirror_recovery as recovery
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


def farm_history(run: Path, summary: dict) -> list[tuple[Path, dict]]:
    """Follow at most two guarded F1 resumptions. A broken first link invalidates the whole chain."""
    if not _trial(summary) or not summary.get("recovery") or run.is_symlink():
        return []
    try:
        names = sorted(p for p in run.parent.glob("farm_*") if p <= run and p.is_dir()
                       and re.fullmatch(r"farm_\d{8}_\d{6}", p.name))
        if not names or names.pop() != run:
            return []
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
