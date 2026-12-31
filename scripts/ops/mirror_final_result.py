"""Recheck a late final-wave result without input. Never infer payment from a victory."""

from __future__ import annotations

import re
import time
from functools import lru_cache
from pathlib import Path

from module.expert.battle_evidence import valid_battle_budget
from scripts.ops import game_runtime, managed_display, mirror_repair, mirror_teams
from scripts.ops.mirror_state import read_json

EVIDENCE = ("clear1", "clear2", "price1", "price2", "won1", "won2", "lobby1", "lobby2")


def full(items):
    from scripts.ops.mirror_credit import _field
    from scripts.ops.mirror_stop import control

    page = items, (2560, 1440)
    return bool(
        control("summary", items, 15)
        and _field(page, 470, 1076, 80, 36) == "100%"
        and _field(page, 1946, 439, 62, 25) == "-930"
        and not any(t["text"] in {"获得奖励", "探索结束奖励", "通行证等级提升", "重新连接", "重试"} for t in items)
    )


def live_clear():
    """Two independently captured result pages. No navigation or claim."""
    from scripts.ops import mirror_recovery as rc

    try:
        display = managed_display.active()
        game = rc.current_game_start()
        if not game or not display:
            return False
        for _ in (1, 2):
            screen, code = rc.inspect_screen(display=display, no_save=True, quiet=False)
            rc.check_screen(screen)
            if (
                code
                or screen.get("display") != display
                or screen["floor_hint"] != 15
                or screen["scene"] != "mirror_result"
                or tuple(screen["image_size"]) != (2560, 1440)
                or not full(screen["ocr_items"])
            ):
                return False
        return rc.current_game_start() == game and managed_display.active() == display
    except (*mirror_repair.ERRORS, RuntimeError):
        return False


def check_exit(mirror, budget, *, blocked):
    mark = budget.last_marker
    if (
        not blocked
        and not budget.expired
        and not budget.exit_scene
        and getattr(mirror, "floor", 0) == 15
        and getattr(mirror, "endless_mode", False)
        and getattr(mirror, "hard_mode", False)
        and getattr(mirror, "_last_battle_stalled", False)
        and not getattr(budget, "defeat_confirmed", False)
        and budget.advances
        and mark
        and len(mark) == 3
        and mark[0] == mark[1]
        and mark[2] > 0
        and live_clear()
    ):
        budget.exit_scene = "mirror_result"


class PaidFinal(dict):
    """A transient view for the entrance guard only. Keep the recorded stall intact."""


@lru_cache(maxsize=3)
def _amounts(folder, signature, entry):
    from scripts.ops.mirror_credit import _field, _ocr
    from scripts.ops.mirror_report import receipt_balance
    from scripts.ops.mirror_stop import control

    net = total = modules = None
    for n, name in enumerate(EVIDENCE):
        page = _ocr(folder / (name + ".png"))
        items, size = page
        if tuple(size) != (2560, 1440):
            return None
        if n < 2:
            delta = _field(page, 2177, 659, 82, 46)
            if not full(items) or not delta or not re.fullmatch(r"[+-]?\d{1,5}", delta) or (n and int(delta) != net):
                return None
            net = int(delta)
        elif n < 4:
            if (
                not control("offer", items, 15)
                or _field(page, 995, 940, 66, 38) != str(net)
                or _field(page, 1938, 1090, 60, 32) != "-5"
            ):
                return None
        elif n < 6:
            if (
                not control("received", items, 15)
                or _field(page, 471, 843, 125, 33) != "15层[EXTREME]"
                or _field(page, 470, 1075, 90, 40) != "100%"
                or receipt_balance(*page, entry) != entry + net
            ):
                return None
            total = entry + net
        else:
            count = _field(page, 922, 1282, 80, 36)
            if (
                not count
                or not count.isdigit()
                or (modules is not None and int(count) != modules)
                or _field(page, 1963, 1311, 70, 35) != "驾驶席"
                or "玻璃窗" not in {i["text"] for i in items}
            ):
                return None
            modules = int(count)
    return total, modules


def reconcile(run, s, game):
    """A fresh child repeats the checks on the original images before inspecting the empty entrance."""
    if (
        not game
        or not s
        or s.get("outcome") != "stuck_repeated_battle"
        or s.get("max_floor") != 15
        or s.get("mode") != "endless_15f"
        or not mirror_teams.push_matches(s, exact=True)
    ):
        return s
    try:
        run = Path(run)
        folder = game_runtime.STATE / run.name / "final-result"
        if (
            not folder.is_dir()
            or folder.is_symlink()
            or folder.parent.is_symlink()
            or mirror_repair._files(run, True)[-1:] != [run]
            or s["entry_starlight"] < 1100
            or s["starlight_preset"] != "full_3"
            or s["modules_before"] < 20
            or any(s.get(k) is not None for k in ("modules_after", "starlight_after", "modules_consumed"))
            or s.get("early_settlement")
            or s.get("manual_settlement")
        ):
            return s
        report = run / "cycle_summary.json"
        beat = read_json(run / "last_progress.json")
        last = s["battle_events"][-1]
        marker = last["last_wave_turn"]
        if (
            read_json(report) != s
            or report.is_symlink()
            or (run / "last_progress.json").is_symlink()
            or not valid_battle_budget(last)
            or not last["verified_advances"]
            or not last["stalled"]
            or last["deadline_reached"]
            or last.get("exit_scene")
            or last.get("interrupted_by")
            or last.get("loss_requested")
            or last.get("outcome")
            or s["telemetry"]["hopeless_aborts"]
            or s["telemetry"]["defeats"]
            or last["floor"] != 15
            or beat["floor"] != 15
            or beat["scene"] != "extreme_battle"
            or not beat["detail"].startswith("floor 15 fallback_turn_submit ")
            or not marker
            or marker != beat["battle"]["last_wave_turn"]
            or marker[0] != marker[1]
            or beat["modules_before"] != s["modules_before"]
            or not game <= beat["started_at"] <= beat["last_progress_at"] <= report.stat().st_mtime
        ):
            return s
        from scripts.ops.mirror_credit import _digest

        paths = [folder / (name + ".png") for name in EVIDENCE]
        previous = report.stat().st_mtime
        for p in paths:
            if (
                not p.is_file()
                or p.is_symlink()
                or not previous < p.stat().st_mtime <= time.time()
                or not 0 < p.stat().st_size < 24 * 1024**2
            ):
                return s
            previous = p.stat().st_mtime
        if previous - report.stat().st_mtime > 1800:
            return s
        sig = tuple(_digest(p) for p in paths)
        amounts = _amounts(folder, sig, s["entry_starlight"])
        if (
            not amounts
            or amounts[1] != s["modules_before"] - 5
            or amounts[1] < 20
            or amounts[0] < s["entry_starlight"] - 930
            or sig != tuple(_digest(p) for p in paths)
            or read_json(report) != s
            or read_json(run / "last_progress.json") != beat
        ):
            return s
        return PaidFinal(
            s,
            outcome="completed",
            error_detail=None,
            modules_after=amounts[1],
            modules_consumed=5,
            starlight_after=amounts[0],
            net_starlight=amounts[0] - s["entry_starlight"],
            late_receipts=list(sig),
        )
    except (*mirror_repair.ERRORS, RuntimeError):
        return s
