"""Link completed shop recoveries for reporting only. Never authorize game input here."""
from __future__ import annotations

import math
from pathlib import Path

from scripts.ops.mirror_decisions import DEBIT_KINDS, _picked_title, compact_decisions
from scripts.ops.mirror_recovery import _previous_run
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches  # noqa: E402

_NO_INPUT = {"界面不明或已有控制程序", "商店续局的主题或地图资源不符", "继续后未确认原局落点"}


def _intervening(run: Path, source: str, landing: str, team: int) -> tuple[Path, list[Path]] | None:
    """Walk actual adjacent entries. Untrusted receipt identifiers never become paths."""
    checks = []
    for _ in range(5):
        run = _previous_run(run)
        if not run or run.is_symlink():
            return None
        if run.name == source:
            return (run, checks) if any(p.name == landing for p in checks) else None
        stopped = read_json(run / "cycle_summary.json")
        if (stopped.get("outcome") != "recovery_denied" or stopped.get("error_detail") not in _NO_INPUT
                or stopped.get("team") != team or stopped.get("mode") != "endless_15f"
                or any((run / name).exists() for name in ("last_progress.json", "floor_decisions.json"))
                or run.name != landing and (run / "recovery.json").exists()):
            return None
        checks.append(run)
    return None


def _map_gap(source: Path, saved: dict, beat: dict, receipt: dict, visits: list[dict]) -> dict | None:
    packet = read_json(source / "handoff_packet.json")
    last = packet.get("last_progress") or {}
    stop = saved.get("interrupted_at")
    before, current = receipt.get("skill_balance"), receipt.get("map_coins")
    if (saved.get("outcome") != "stuck_stale_heartbeat" or saved.get("stalled_scene") != "shop"
            or packet.get("outcome") != saved["outcome"] or packet.get("max_floor") != receipt["floor"]
            or packet.get("mode") != saved["mode"] or last.get("is_stale") is not True
            or any(last.get(k) != beat[k] for k in ("scene", "progress_seq", "floor", "modules_before", "last_progress_at"))
            or not beat["progress_seq"] or packet.get("timestamp") != stop or stop != receipt.get("interrupted_at")
            or not beat["last_progress_at"] + 480 <= stop <= receipt["menu_verified_at"]
            or round(stop - beat["last_progress_at"], 2) != last.get("stale_sec")
            or round(receipt["confirmed_at"] - stop, 2) != receipt.get("recovery_sec")
            or not stop <= (source / "stuck_watchdog.png").stat().st_mtime <= stop + 15
            or receipt.get("heal_unconfirmed") is not True or receipt.get("skip_skill_floor") != receipt["floor"]
            or type(before) is not int or type(current) is not int or not 0 <= current <= before
            or type(receipt.get("map_starlight")) is not int or len(visits) < 2
            or visits[0].get("unconfirmed_actions") != [dict(kind="party_heal", before=before, after=None)]
            or visits[0].get("unconfirmed") != 1 or any(v["entry"] != before or v["unconfirmed"] for v in visits[1:])
            or compact_decisions(source) != saved.get("floor_decisions")):
        return None
    return dict(unattributed_drop=before - current, no_progress_sec=last["stale_sec"],
                recovery_sec=receipt["recovery_sec"])


def shop_history(run: Path, summary: dict) -> tuple[Path, dict] | None:
    """Accept only the two supported landings with verified lobby receipts and an open shop ledger."""
    receipt = summary["recovery"]
    floor, scene = receipt.get("floor"), receipt.get("resumed_scene")
    if (receipt.get("last_scene") != "shop" or scene not in ("shop", "mirror_map")
            or receipt.get("attempt") != 1 or type(floor) is not int or not 6 <= floor <= 15
            or summary.get("start_floor") != floor or summary.get("advisor_source") != receipt.get("source")
            or receipt.get("preset") != "full_3" or summary.get("opening_cost", 0) != 0
            or receipt != read_json(run / "recovery.json")):
        return None
    chain = _intervening(run, receipt["source"], receipt["landing_source"], summary["team"])
    if not chain:
        return None
    source, checks = chain
    landing = next(p for p in checks if p.name == receipt["landing_source"])
    prior = read_json(landing / "recovery.json")
    saved = read_json(source / "cycle_summary.json")
    beat = read_json(source / "last_progress.json")
    next_beat = read_json(run / "last_progress.json")
    stars, modules, resumed = receipt["entry_starlight"], receipt["modules_before"], receipt["landing_modules"]
    if (not push_matches(summary) or not push_matches(saved)
            or any(d.get("mode") != "endless_15f" or d.get("team") != summary["team"] or d.get("entry_starlight") != stars
            for d in (summary, receipt, saved)) or type(stars) is not int or stars < 1100
            or type(modules) is not int or type(resumed) is not int or not 10 <= modules <= resumed
            or next_beat.get("modules_before") != resumed or summary.get("modules_before") != resumed
            or saved.get("modules_before") != modules or saved.get("starlight_preset") != "full_3"
            or saved.get("max_floor") != floor or beat.get("scene") != "shop"
            or any(saved.get(k) is not None for k in ("modules_after", "modules_consumed", "starlight_after"))
            or any(beat.get(k) != receipt[k] for k in ("floor", "modules_before", "started_at", "last_progress_at"))
            or any(prior.get(k) != receipt[k] for k in ("mode", "team", "preset", "source", "floor", "started_at",
                   "last_scene", "last_progress_at", "modules_before", "entry_starlight", "menu_verified_at",
                   "confirmed_pack", "attempt", "interrupted_at", "skip_skill_floor"))
            or prior.get("confirmed_at") or not prior.get("continue_position") or prior.get("infinity_menu") is not True):
        return None
    progress, menu, confirmed = receipt["last_progress_at"], receipt["menu_verified_at"], receipt["confirmed_at"]
    stamp = (source / "cycle_summary.json").stat().st_mtime
    past = [(landing / f"{name}.png").stat().st_mtime for name in
            ("lobby_before", "recover_lobby", "recover_menu", "recover_dialog")]
    after = (landing / "recover_after.png").stat().st_mtime
    frame = (run / ("recover_map.png" if scene == "mirror_map" else "recover_after.png")).stat().st_mtime
    entry = (run / "resume_before.png").stat().st_mtime
    if (not all(type(t) in (int, float) and math.isfinite(t) for t in (progress, menu, confirmed))
            or not 0 < beat["started_at"] <= progress <= stamp <= min(past) <= max(past) <= menu <= after <= frame
            or not frame <= confirmed <= entry <= next_beat["started_at"] <= confirmed + 30
            or round(confirmed - progress, 2) != receipt.get("gap_sec")):
        return None
    rows = compact_decisions(source)
    title = _picked_title(rows[-1]) if rows else None
    if title == "明后贯穿而来之楔" and scene == "mirror_map":
        title = "黎明后贯穿而来之楔"
    if not title or title != receipt["confirmed_pack"] or rows[-1]["floor"] != floor:
        return None
    visits = rows[-1]["shops"]
    if not visits or any(v.get("returned") is not False or v.get("exit") is not None for v in visits):
        return None
    timing = dict(floor=floor, last_progress_to_resume_sec=receipt["gap_sec"],
                  entrance_checks=[p.name for p in reversed(checks)])
    if scene == "mirror_map":
        gap = _map_gap(source, saved, beat, receipt, visits)
        if not gap or prior.get("landing_modules") != resumed or prior.get("skill_balance") != receipt["skill_balance"]:
            return None
        timing.update(gap)
    else:
        current = compact_decisions(run, all_floors=True)
        balance = receipt.get("paid_shop_balance")
        if (saved.get("outcome") != "game_lost" or len(visits) != 1 or visits[0]["unconfirmed"]
                or type(balance) is not int or balance < 0 or not current or current[0]["floor"] != floor
                or not current[0]["shops"] or current[0]["shops"][0]["entry"] != balance
                or visits[0]["entry"] - sum(visits[0][k]["spent"] for k in DEBIT_KINDS if k in visits[0]) != balance):
            return None
    return source, timing


def fusion_history(run: Path, summary: dict) -> tuple[Path, dict] | None:
    """Join a paid shop only when the handoff, the balance and the new visit agree."""
    from scripts.ops.mirror_credit import fusion_predecessor
    from scripts.ops.mirror_recovery import FUSION_STOP, RecoveryDenied, checkpoint

    if (run.is_symlink() or not push_matches(summary, exact=True)):
        return None
    try:
        link = fusion_predecessor(run, summary, summary)
        if not link:
            return None
        source, checks = link
        receipt = summary["recovery"]
        floor, balance = receipt["floor"], receipt["paid_shop_balance"]
        beat = read_json(source / "last_progress.json")
        saved = read_json(source / "cycle_summary.json")
        packet = read_json(source / "handoff_packet.json")
        live = read_json(run / "last_progress.json")
        last, resumed = beat["last_progress_at"], receipt["confirmed_at"]
        bonus_only = receipt.get("charge_bonus") is True
        if bonus_only and (receipt.get("attempt") != 2 or beat["scene"] != "start"
                           or saved.get("battle_events") != [] or saved.get("battle_total_time") != 0):
            return None
        if (saved["outcome"] != FUSION_STOP or packet["outcome"] != FUSION_STOP
                or packet["mode"] != summary["mode"] or packet["max_floor"] != floor
                or live["modules_before"] != summary["modules_before"]
                or any(packet["last_progress"][key] != beat[key] for key in
                       ("floor", "scene", "progress_seq", "modules_before", "last_progress_at", "started_at"))
                or round(resumed - last, 2) != receipt["gap_sec"]):
            return None
        files = [source / "unverified_after.png", source / "cycle_summary.json",
                 *(p / "cycle_summary.json" for p in checks), run / "resume_before.png"]
        if any(f.is_symlink() or not f.is_file() for f in files):
            return None
        pause, end, *refused, entry = [p.stat().st_mtime for p in files]
        ordered = [last, pause, end, packet["timestamp"], *refused, resumed, entry, live["started_at"]]
        if (not all(type(t) in (float, int) and math.isfinite(t) and t > 0 for t in ordered)
                or ordered != sorted(ordered) or packet["timestamp"] - end > 5 or pause != receipt["pause_at"]):
            return None
        # A reward-only stop has no new shop row. Require the linked charge
        # checkpoint, including the exact acquired item and original debits.
        rows = compact_decisions(run, all_floors=True)
        if not rows:
            if (summary.get("outcome") != FUSION_STOP or summary.get("battle_events") != []
                    or summary.get("battle_total_time") != 0 or not receipt.get("pending_charge")
                    or not checkpoint(run, "endless_15f", summary["team"], "full_3").get("charge_bonus")):
                return None
        elif (rows[0]["floor"] != floor or not rows[0]["shops"]
              or rows[0]["shops"][0]["entry"] != balance):
            return None
        return source, dict(floor=floor, paid_balance=balance, last_progress_to_resume_sec=receipt["gap_sec"],
                            fusion_pause_sec=round(resumed - pause, 2), charge_bonus=bonus_only,
                            entrance_checks=[p.name for p in checks])
    except (RecoveryDenied, OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


def _debit_window(last: Path, summary: dict) -> bool:
    """Time a stopped push ending at the lobby, without certifying rewards or a clear."""
    from scripts.ops.mirror_credit import paid_defeat_candidate

    if (not paid_defeat_candidate(summary) or not push_matches(summary, exact=True)
            or summary.get("starlight_preset") != "full_3"
            or summary.get("starlight_after") is not None or type(summary.get("modules_after")) is not int
            or type(summary.get("modules_before")) is not int or summary["modules_before"] - summary["modules_after"] != 5
            or type((summary.get("telemetry") or {}).get("defeats")) is not int or summary["telemetry"]["defeats"] != 1):
        return False
    beat = read_json(last / "last_progress.json")
    evidence = [last / name for name in ("unverified_receipt.png", "lobby_after.png", "cycle_summary.json")]
    if (beat.get("floor") != summary["max_floor"] or beat.get("scene") != "extreme_battle"
            or beat.get("modules_before") != summary["modules_before"] or read_json(evidence[-1]) != summary
            or any(p.is_symlink() or not p.is_file() for p in evidence)):
        return False
    page, lobby, end = [p.stat().st_mtime for p in evidence]
    return beat["last_progress_at"] <= page < lobby <= end <= page + 30


def observed_window(first: Path, last: Path, summary: dict) -> float | None:
    """Report from the original opening heartbeat to the settlement lobby, including interruptions."""
    start = read_json(first / "cycle_summary.json")
    try:
        clear = summary.get("outcome") == "completed" and summary.get("max_floor") == 15
        if (start.get("start_floor") != 0 or start.get("advisor_source") or start.get("recovery")
                or not (clear or _debit_window(last, summary))
                or type(summary.get("modules_after")) is not int or summary["modules_after"] >= summary["modules_before"]):
            return None
        begin = read_json(first / "last_progress.json")["started_at"]
        if (first / "verified_opening.png").is_symlink() or (last / "lobby_after.png").is_symlink():
            return None
        opening = (first / "verified_opening.png").stat().st_mtime
        landing = (last / "lobby_after.png").stat().st_mtime
        final = read_json(last / "last_progress.json")
        if 0 < begin <= opening <= final["started_at"] <= final["last_progress_at"] <= landing:
            return round(landing - begin, 2)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return None
    return None
