"""Join verified 15F battle segments for strategy and review. Never authorize input or rewards."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from module.expert.battle_evidence import (
    BATTLE_HARD_LIMIT_SEC,
    single_unreadable_submit,
    valid_battle_budget,
    valid_marker,
)
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches


def final_cutoff_budget(events):
    """Unchanged F15 gate, independent of earlier floors."""
    return _active_limit(events, 15)


def _active_limit(events: list, floor: int) -> float | None:
    """Only an unfinished, advancing boss fight may retain the balance of its battle clock."""
    last = events[-1] if isinstance(events, (list, tuple)) and events else None
    if (not isinstance(last, dict) or type(last.get("floor")) is not int or last["floor"] != floor
            or last.get("interrupted_by") != "cycle_timeout" or last.get("exit_scene")
            or last.get("stalled") is not False or last.get("deadline_reached") is not False
            or type(last.get("attempt_advances")) is not int or last["attempt_advances"] < 2
            or not valid_battle_budget(last) or last["last_advance_age_sec"] > 180):
        return None
    remaining = last["hard_limit_remaining_sec"]
    return remaining if remaining > 0 else None


def continues_after_event(before: dict, after: dict) -> bool:
    """Validate an explicit live link. Old rows without a link remain separate."""
    previous, start = after.get("after_battle_event"), after.get("event_first_turn")
    floor = before.get("floor")
    history, recent = before.get("recent_wave_turns"), after.get("recent_wave_turns")
    if (not isinstance(history, list) or not history or not valid_marker(history[-1])
            or not isinstance(recent, list) or not 1 <= len(recent) <= 12 or not valid_marker(recent[0])):
        return False
    gap = after.get("unreadable_event_submit") is True
    if gap:
        rows = after.get("clash_observations")
        if (not isinstance(rows, list) or not single_unreadable_submit(rows[:1])
                or (len(rows) > 1 and (not isinstance(rows[1], dict) or not valid_marker(rows[1].get("marker"))
                                      or not valid_marker(start) or tuple(rows[1]["marker"]) != tuple(start)))):
            return False
    single = valid_marker(previous) and tuple(previous[:2]) == (1, 1) and not gap
    if (not valid_marker(previous) or not valid_marker(start) or type(floor) is not int
            or not (11 <= floor <= 15 or (floor == 9 and single) or (floor == 5 and not single and not gap)) or after.get("floor") != floor
            or not valid_marker(before.get("last_wave_turn")) or tuple(previous) != tuple(before["last_wave_turn"])
            or tuple(history[-1]) != tuple(previous) or (len(recent) < 12 and tuple(recent[0]) != tuple(start))
            or (previous[0] >= previous[1] and not single) or start[0] not in (previous[0], previous[0] + 1)
            or start[1] != previous[1] or (gap and start[0] != previous[0]) or start[2] != previous[2] + (2 if gap else 1)
            or before.get("stalled") is not False or before.get("battle_restarts") != 0
            or before.get("exit_scene") or before.get("interrupted_by") or before.get("loss_requested")
            or before.get("outcome") or not valid_battle_budget(before) or not valid_battle_budget(after)):
        return False
    left, end = before.get("hard_limit_remaining_sec"), after.get("hard_limit_remaining_sec")
    prior, duration = before.get("elapsed_sec"), after.get("elapsed_sec")
    # The last expired F15 HUD sample arrived 0.81s after the clock hit zero.
    # Only join the retrospective record. Never extend a live battle or a recovery.
    expired = (floor == 15 and end == 0 and after.get("deadline_kind") == "hard_limit"
               and after.get("stalled") is True and after.get("deadline_reached") is True
               and not after.get("interrupted_by") and not after.get("exit_scene"))
    return (all(type(n) in (int, float) and 0 < n <= BATTLE_HARD_LIMIT_SEC for n in (left, prior, duration))
            and type(end) in (int, float) and 0 <= end < left
            and prior + left <= BATTLE_HARD_LIMIT_SEC + .1 and duration + end <= left + (1 if expired else .1))


def exhausted_final_events(fights: list[dict]) -> bool:
    """An uninterrupted F15 boss can span several segments without a single retry."""
    if (len(fights) < 2 or fights[0].get("after_battle_event")
            or any(e.get("floor") != 15 or e.get("battle_restarts") != 0 or e.get("map_replay")
                   or e.get("exit_scene") or e.get("interrupted_by") or e.get("loss_requested")
                   or e.get("outcome") or not valid_battle_budget(e) or not e.get("verified_advances")
                   for e in fights)):
        return False
    last = fights[-1]
    if (last.get("deadline_kind") != "hard_limit" or last.get("deadline_reached") is not True
            or last.get("stalled") is not True or last.get("hard_limit_remaining_sec") != 0
            or not all(continues_after_event(a, b) for a, b in zip(fights, fights[1:]))):
        return False
    # Dispatch setup is charged to the clock but excluded from elapsed_sec
    # (3.76s and 3.74s on the first two segments of the observed F15).
    left = BATTLE_HARD_LIMIT_SEC
    for fight in fights:
        if left - fight["elapsed_sec"] - fight["hard_limit_remaining_sec"] > 5:
            return False
        left = fight["hard_limit_remaining_sec"]
    return True


def boss_cutoff_budget(summary: dict) -> float | None:
    """Preserve only a verified first F14 boss or an eligible F15 encounter."""
    from scripts.ops.mirror_decisions import _picked_title

    floor = summary.get("max_floor")
    events = summary.get("battle_events")
    if type(floor) is not int:
        return None
    if floor == 15:
        return final_cutoff_budget(events)
    prior = summary.get("recovery")
    rows = summary.get("floor_decisions")
    if (floor != 14 or not push_matches(summary, exact=True) or summary["team"] != 3
            or summary.get("starlight_preset") != "full_3" or summary.get("outcome") != "timeout"
            or summary.get("modules_after") is not None or summary.get("starlight_after") is not None
            or type(summary.get("modules_before")) is not int or summary["modules_before"] < 10
            or type(summary.get("entry_starlight")) is not int or summary["entry_starlight"] < 1100
            or type(summary.get("start_floor")) is not int or not 0 <= summary["start_floor"] < floor
            or (prior is not None and (not isinstance(prior, dict) or prior.get("floor") == floor))
            or not isinstance(rows, list) or not rows or not isinstance(rows[-1], dict)
            or rows[-1].get("floor") != floor or not _picked_title(rows[-1])):
        return None
    route = rows[-1].get("last_route")
    if (not isinstance(route, dict) or route.get("path") != ["boss"] or route.get("enter_clicked") is not True
            or not isinstance(events, list) or not events or any(not isinstance(e, dict) for e in events)):
        return None
    # A second dispatch is not a new fight only with an unbroken,
    # explicit event chain. Never give the last segment a fresh allowance.
    first = next((i for i, event in enumerate(events) if event.get("floor") == floor), len(events) - 1)
    if (events[first].get("after_battle_event") is not None
            or any(not continues_after_event(a, b) for a, b in zip(events[first:], events[first + 1:]))):
        return None
    last = events[-1]
    remaining = _active_limit(events, floor)
    elapsed = last.get("elapsed_sec")
    allowance = events[-2]["hard_limit_remaining_sec"] if first < len(events) - 1 else BATTLE_HARD_LIMIT_SEC
    # No prior retry. Both counters were rounded to hundredths.
    if (remaining is not None and last.get("battle_restarts") == 0 and last.get("fallback_recovered") is False
            and type(elapsed) in (int, float) and elapsed > 0
            and abs(elapsed + remaining - allowance) <= .1):
        return remaining
    return None


def _farm_clock(resume: dict, saved: dict) -> float:
    """A same-game landing was already authorized. Only recover the last fight's remaining seconds."""
    from scripts.ops.mirror_recovery import RecoveryDenied

    events = saved.get("battle_events")
    event = events[-1] if isinstance(events, list) and events else {}
    left, elapsed = event.get("hard_limit_remaining_sec"), event.get("elapsed_sec")
    marker, hud = event.get("last_wave_turn"), resume.get("verified_hud")
    if not (
        saved.get("mode") == "farm_hard"
        and resume.get("team") == saved.get("team") in (1, 2)
        and resume.get("preset") == saved.get("starlight_preset") == "value"
        and type(resume.get("floor")) is int and 1 <= resume["floor"] <= 5
        and resume["floor"] == saved.get("max_floor") == event.get("floor")
        and type(resume.get("modules_before")) is int
        and resume["modules_before"] >= 20 and resume["modules_before"] == saved.get("modules_before")
        and type(resume.get("entry_starlight")) is int
        and resume["entry_starlight"] == saved.get("entry_starlight")
        and saved.get("modules_after") is None and saved.get("starlight_after") is None
        and valid_battle_budget(event) and valid_marker(marker)
        and marker == resume.get("last_wave_turn")
        and (hud is None or hud == [f"WAVE {marker[0]}/{marker[1]}", marker[2]])
        and event.get("deadline_kind") in ("stage_timeout", "progress_window")
        and not event.get("exit_scene") and not event.get("interrupted_by")
        and type(left) in (int, float) and type(elapsed) in (int, float)
        and left > 0 and elapsed > 0 and left + elapsed <= BATTLE_HARD_LIMIT_SEC + .1
    ):
        raise RecoveryDenied("困五原战斗时限、回合或队伍不一致，禁止重置计时")
    return left


def carried_budget(resume, saved):
    """Only after the normal same-game, same-fight verification. A map landing is a new fight."""
    if resume and resume.get("blood_five"):
        from scripts.ops import noir_five

        return noir_five.clock(resume, saved)
    if resume and resume.get("tiger_reload"):
        from scripts.ops import noir_rejoin

        return noir_rejoin.clock(resume, saved)
    if resume and resume.get("tiger_pair"):
        from scripts.ops import noir_tiger

        return noir_tiger.clock(resume, saved)
    if resume and resume.get("surge_turn"):
        from scripts.ops import noir_surge
        from scripts.ops.mirror_recovery import RecoveryDenied

        left = noir_surge.remaining(resume, saved)
        if not left or resume.get("verified_hud") != list(noir_surge.HUD) or resume.get("resumed_scene") != "battle":
            raise RecoveryDenied("九层原战斗计时或回合不一致，不重置时限")
        return left
    if resume and "charge_status_remaining" in resume:
        from scripts.ops import mirror_charge_status as charge

        left = charge.remaining(resume, saved)
        charge.require(resume.get("resumed_scene") == "battle" and left == resume["charge_status_remaining"])
        return left
    if resume and (resume.get("farm_stage") or {}).get("kind") == "labelled_seven":
        from scripts.ops.mirror_recovery import RecoveryDenied

        proof = resume["farm_stage"]
        last = ((saved or {}).get("battle_events") or [{}])[-1]
        if (resume.get("resumed_scene") != "battle" or resume.get("attempt") != 1
                or resume.get("mode") != "farm_hard" or resume.get("floor") != last.get("floor") or not valid_battle_budget(last)
                or not valid_marker(last.get("last_wave_turn")) or last["last_wave_turn"] != resume.get("last_wave_turn")
                or resume.get("verified_hud") != ["WAVE 1/1", last["last_wave_turn"][2]]
                or not last.get("hard_limit_remaining_sec") or last["hard_limit_remaining_sec"] != proof.get("remaining")):
            raise RecoveryDenied("困五同局时限或核验回合不符")
        return proof["remaining"]
    if (resume and saved and resume.get("mode") == "farm_hard" and resume.get("resumed_scene") == "battle"
            and resume.get("last_scene") == "battle" and saved.get("outcome") == "stuck_battle_timeout"
            and not any(resume.get(k) for k in ("repair", "defeat_retry", "hollow_restart", "hollow_controls",
                                               "pending_retry", "farm_stage"))):
        return _farm_clock(resume, saved)
    if resume and resume.get("calendar_six"):
        from scripts.ops import mirror_calendar as calendar

        calendar.require(saved and resume.get("resumed_scene") == "battle" and resume.get("last_wave_turn") == calendar.MARKER
                         and resume.get("confirmed_pack") == calendar.PACK and resume.get("attempt") == 1
                         and resume.get("floor") == saved.get("max_floor") == 15 and resume.get("team") == saved.get("team") == 3
                         and saved.get("outcome") == "stuck_repeated_battle" and saved.get("modules_after") is None)
        return calendar.remaining(saved.get("battle_events"))
    if (resume and saved and resume.get("crab_six") is True and resume.get("resumed_scene") == "battle"
            and resume.get("floor") == saved.get("max_floor") == 15 and saved.get("outcome") == "stuck_repeated_battle"
            and resume.get("last_wave_turn") == saved["battle_events"][-1]["last_wave_turn"]):
        return saved["battle_events"][-1]["hard_limit_remaining_sec"]
    if (not resume or not saved or resume.get("resumed_scene") != "battle"
            or resume.get("last_scene") != "extreme_battle" or resume.get("cycle_playback") is not True
            or not resume.get("floor") == saved.get("max_floor") in (14, 15)
            or not resume.get("mode") == saved.get("mode") == "endless_15f"
            or not resume.get("preset") == saved.get("starlight_preset") == "full_3"
            or not resume.get("team") == saved.get("team") in (2, 3)
            or saved.get("modules_after") is not None or saved.get("outcome") != "timeout"):
        return None
    events = saved.get("battle_events")
    remaining = boss_cutoff_budget(saved)
    if remaining and saved["max_floor"] == 14:
        from scripts.ops.mirror_decisions import _picked_title

        if (resume.get("attempt") != 1 or resume.get("modules_before") != saved["modules_before"]
                or resume.get("entry_starlight") != saved["entry_starlight"]
                or resume.get("confirmed_pack") != _picked_title(saved["floor_decisions"][-1])):
            return None
    if remaining and events[-1]["last_wave_turn"] == resume.get("last_wave_turn"):
        return remaining
    return None


def previous_segment(run: Path, summary: dict, *, review_conversion=None) -> Path | None:
    from scripts.ops.mirror_recovery import _previous_run

    source = summary.get("advisor_source")
    if (not isinstance(source, str) or not re.fullmatch(r"run_\d{8}_\d{6}", source)
            or run.parent.name != "mirror_loop" or run.is_symlink() or source >= run.name
            or not push_matches(summary, exact=True) or summary.get("starlight_preset") != "full_3"
            or summary.get("opening_cost") != 0):
        return None
    prior = run.parent / source
    if prior.is_symlink() or any((p / f).is_symlink() for p in (run, prior)
                                for f in ("cycle_summary.json", "recovery.json", "last_progress.json")):
        return None
    try:
        saved = read_json(prior / "cycle_summary.json")
        beat = read_json(prior / "last_progress.json")
        floor = summary["start_floor"]
        receipt = summary.get("recovery")
        playback = (receipt and receipt.get("cycle_playback") is True and receipt.get("infinity_menu") is True
                    and receipt.get("resumed_scene") == "mirror_map" and saved.get("outcome") == "timeout"
                    and saved.get("modules_before") == saved.get("modules_after")
                    and all((run / p).is_file() and not (run / p).is_symlink()
                            for p in ("recover_menu.png", "recover_dialog.png", "recover_after.png")))
        if (not push_matches(saved, exact=True) or type(floor) is not int or not 1 <= floor <= 15
                or not floor == beat["floor"] == saved["max_floor"]
                or (saved.get("modules_after") is not None and not playback)
                or any(saved.get(k) is not None for k in ("modules_consumed", "starlight_after"))
                or saved["outcome"] not in ("timeout", "stuck_battle_timeout", "stuck_stale_heartbeat")
                or any(summary[k] != saved[k] for k in ("entry_starlight", "team", "starlight_preset"))
                or type(saved["entry_starlight"]) is not int or saved["entry_starlight"] < 1100):
            return None
        cursor = _previous_run(run)
        if not receipt:
            # A verified in-place watchdog reload can have only an advisor source.
            # No combat retry or shop decisions may be restored from this legacy edge.
            if (cursor == prior and saved["outcome"] == "stuck_stale_heartbeat"
                    and (run / "resume_before.png").is_file() and not (run / "recovery.json").exists()
                    and 0 < saved["interrupted_at"] <= (run / "resume_before.png").stat().st_mtime
                    <= saved["interrupted_at"] + 7200):
                return prior
            return None
        boss_map = (receipt.get("boss_map") is True and receipt.get("cycle_playback") is True
                    and receipt.get("resumed_scene") == "mirror_map" and saved["outcome"] == "timeout"
                    and floor in (14, 15) and receipt.get("map_starlight") == saved.get("last_map_starlight")
                    and all((run / name).is_file() and not (run / name).is_symlink()
                            for name in ("recover_boss_map_1.png", "recover_boss_map_2.png")))
        if (receipt != read_json(run / "recovery.json") or receipt["source"] != source
                or receipt["floor"] != floor or receipt["preset"] != "full_3"
                or (not playback and not boss_map and receipt["resumed_scene"] not in ("battle", "settlement_check"))
                or any(receipt[k] != saved[k] for k in ("team", "mode", "entry_starlight", "interrupted_at", "modules_before"))
                or (receipt.get("landing_modules", receipt["modules_before"]) != summary["modules_before"]
                    and not (playback and review_conversion and review_conversion(run, prior, summary, saved)))
                or any(receipt[k] != beat[k] for k in ("started_at", "last_progress_at"))
                or not 0 < beat["started_at"] <= beat["last_progress_at"] <= saved["interrupted_at"]
                <= receipt["confirmed_at"] <= saved["interrupted_at"] + 7200):
            return None
        # Denied preflights contain no fight, debit or transfer of ownership.
        for _ in range(4):
            if cursor == prior:
                return prior
            if not cursor or cursor.is_symlink() or cursor.name < source:
                break
            check = read_json(cursor / "cycle_summary.json")
            if (check.get("outcome") != "recovery_denied" or check.get("team") != summary["team"]
                    or check.get("mode") != summary["mode"] or check.get("battle_events")
                    or check.get("modules_after") is not None or check.get("entry_starlight") is not None):
                break
            cursor = _previous_run(cursor)
    except (TypeError, KeyError, OSError, ValueError, AttributeError):
        return None
    return None


def restore_closed_stock(advisor, prior: Path, floor: int) -> None:
    """Use only a finished shop from the verified same run. Never inherit a pending selection."""
    from scripts.ops.mirror_decisions import compact_decisions

    stock = getattr(advisor, "exhausted_s1", None)
    if not isinstance(stock, set) or prior.is_symlink() or (prior / "floor_decisions.json").is_symlink():
        return
    for row in compact_decisions(prior, all_floors=True):
        if row["floor"] > floor:
            continue
        for shop in row["shops"]:
            ids = shop.get("empty_s1")
            if shop["returned"] is True and isinstance(ids, list):
                stock.update(n for n in ids if type(n) is int and 0 <= n < 12)


def restore_decisions(advisor, prior: Path, floor: int) -> None:
    """Called after restore_advisor verifies the latest landing. No previous screen position is retained."""
    from scripts.ops.mirror_decisions import _picked_title, compact_decisions

    history = []
    boards = []
    for _ in range(16):
        summary = read_json(prior / "cycle_summary.json")
        if not push_matches(summary, exact=True) or prior.is_symlink():
            break
        if compact_decisions(prior) != summary.get("floor_decisions"):
            break
        restore_closed_stock(advisor, prior, floor)
        for row in compact_decisions(prior, all_floors=True):
            if row["floor"] == floor and not advisor.current_pack_name and (name := _picked_title(row)):
                advisor.current_pack_name = name
                advisor.confirmed_pack = (floor, name)
        if floor == 15 and summary.get("outcome") == "stuck_battle_timeout":
            for fight in reversed(summary.get("battle_events") or []):
                if (fight.get("floor") == floor and fight.get("battle_restarts") == 1
                        and fight.get("deadline_kind") == "hard_limit" and valid_battle_budget(fight)):
                    history.insert(0, fight["last_restart_from"])
                    # Carry no click coordinates, forecasts or queued actions into the live fight.
                    boards = [{k: row.get(k) for k in ("attempt", "marker", "slots", "fielded", "front_hp", "departed")}
                              for row in (fight.get("clash_observations") or []) if isinstance(row, dict)]
        if not summary.get("recovery"):
            from scripts.ops.mirror_report import _reload_chain

            for retired in _reload_chain(prior, summary):
                old = read_json(retired / "cycle_summary.json")
                if push_matches(old, exact=True) and old.get("team") == summary["team"]:
                    restore_closed_stock(advisor, retired, floor)
            break
        if not (prior := previous_segment(prior, summary)):
            break
    advisor.last_floor_retries = history
    advisor.last_loss_boards = boards if len(history) == 1 else []


def final_fights(segments):
    """Keep a verified return from the saved map separate from in-battle defeat retries."""
    fights = []
    for segment in segments:
        rows = [e for e in segment.get("battle_events") or [] if isinstance(e, dict) and e.get("floor") == 15]
        receipt = segment.get("recovery") or {}
        if (rows and fights and receipt.get("cycle_playback") is True
                and (receipt.get("infinity_menu") is True or receipt.get("boss_map") is True)
                and receipt.get("resumed_scene") == "mirror_map" and segment.get("start_floor") == 15
                and receipt.get("floor") == 15 and segment.get("opening_cost") == 0
                and segment.get("advisor_source") and segment["advisor_source"] == receipt.get("source")
                and fights[-1].get("interrupted_by") == "cycle_timeout"):
            prior = receipt.get("last_wave_turn")
            first = next((row for e in rows for row in e.get("clash_observations") or [] if row.get("marker")), {})
            if (isinstance(prior, list) and len(prior) == 3 and prior == fights[-1].get("last_wave_turn")
                    and all(type(n) is int and n >= 1 for n in prior)
                    and (1 < prior[0] <= prior[1]
                         or (receipt.get("boss_map") is True and prior[:2] == [1, 1] and prior[2] > 1))
                    and first.get("attempt") == 0 and first.get("marker") == [1, prior[1], 1]):
                rows[0] = dict(rows[0], map_replay=True)
        fights.extend(rows)
    return fights


def wave_review(events: list[dict]) -> dict:
    """One forecast per attempt and labelled turn, even if the process changed during selection."""
    from module.expert.battle_telemetry import count_followup
    from module.expert.endgame import checked_health

    result = {}
    seen = set()
    base = 0
    for event in events:
        if event.get("floor") != 15:
            continue
        if event.get("map_replay") is True:
            base += 1
        rows = event.get("clash_observations") or []
        for idx, r in enumerate(rows):
            mark = r.get("marker")
            if (not isinstance(mark, (tuple, list)) or len(mark) != 3
                    or not all(type(n) is int and n > 0 for n in mark) or mark[0] > mark[1]
                    or type(r.get("attempt")) is not int or type(r.get("slots")) is not int):
                continue
            key = (base + r["attempt"], *mark)
            if key in seen:
                continue
            seen.add(key)
            part = result.setdefault(f"{mark[0]}/{mark[1]}", dict(
                boards=0, slots=0, hopeless=0, switched=0, targeted=0, loaded=0, favorable=0,
                still_bad=0, unknown=0, heal_target=0, heal_miss=0, lowest_fielded=None, min_hp=None, cover={}))
            count_followup(part, r, rows[idx+1] if idx+1 < len(rows) else None)
            hp = checked_health(r)
            # A three-wave finale can lose the front line in wave two.
            # Use only a verified portrait bar in the same wave and attempt.
            if hp and 2 <= mark[0] <= mark[1] <= 10:
                samples = part.setdefault("frontline", [])
                attempt = key[0] + 1
                if not samples or samples[-1]["attempt"] != attempt:
                    samples.append(dict(attempt=attempt, first_turn=mark[2], entry_hp=hp))
                elif mark[2] == samples[-1]["first_turn"] + 2:
                    samples[-1]["after_two_hp"] = hp
            if r.get("cover") in ("no_candidate", "ambiguous_targets", "unverified_portraits", "unverified_board",
                                  "no_spare", "no_patient", "unreadable_target", "ambiguous", "changed",
                                  "no_advantage", "released", "improved"):
                tag = r["cover"]
                part["cover"][tag] = part["cover"].get(tag, 0) + 1
            part["boards"] += 1
            for field in ("slots", "hopeless", "switched", "heal_target", "heal_miss"):
                part[field] += r.get(field, 0)
            for value, field in ((r.get("fielded"), "lowest_fielded"), (r.get("min_hp"), "min_hp")):
                if type(value) is int and value > 0:
                    part[field] = min(value, part[field] or value)
            for card in r.get("clash_cards") or []:
                part["targeted"] += 1
                if card.get("loaded") is True:
                    part["loaded"] += 1
                    label = card.get("recheck")
                    part["favorable" if label == "favorable" else
                         "still_bad" if label in ("绝对劣势", "劣势") else "unknown"] += 1
        base += event.get("battle_restarts") or 0
    return result


@dataclass(frozen=True)
class BossMapClock:
    """A verified map only identifies the next boss. The old encounter's time is spent."""

    floor: int
    title: str
    alive: int

    def node(self, mirror, *, first):
        advisor = getattr(mirror, "expert_advisor", None)
        floors = getattr(getattr(advisor, "decision_ledger", None), "floors", None)
        if (mirror.floor != self.floor or not getattr(mirror, "hard_mode", False)
                or not getattr(mirror, "endless_mode", False)
                or getattr(advisor, "confirmed_pack", None) != (self.floor, self.title)
                or not isinstance(floors, dict) or set(floors) != {self.floor}):
            return None
        if first:
            history = list(getattr(mirror.progress_heartbeat, "transitions", ()))
            if [(h.get("seq"), h.get("scene"), h.get("floor")) for h in history] != [
                    (1, "start", self.floor), (2, "search_road", self.floor)]:
                return None
        row = floors[self.floor]
        if (not isinstance(row, dict) or row.get("floor") != self.floor or row.get("packs") != []
                or row.get("shops") != [] or row.get("pack_exit")
                or row.get("routes") != [dict(direction=None, map_alive=self.alive)]):
            return None
        # The fallback keyboard route has no click acknowledgement. Its object
        # identity binds adjacent events only. Never copy the former route's click.
        return self.floor, self.title, row["routes"][0]


def _farm_boss_node(resume: dict, saved: dict, source: str):
    """A restored farm has an empty decision ledger. Only carry its own confirmed boss node."""
    from scripts.ops.mirror_decisions import _picked_title
    from scripts.ops.mirror_recovery import RecoveryDenied

    try:
        if (not source or source != resume["source"] or not re.fullmatch(r"farm_\d{8}_\d{6}", source)
                or not resume["confirmed_at"] or resume["resumed_scene"] != resume["last_scene"] or resume["last_scene"] != "battle"
                or resume["attempt"] not in (1, 2) or saved["outcome"] != "stuck_battle_timeout"
                or saved["farm_policy"] != "dual-v4" or saved["max_floor"] != 5
                or (saved["team"], saved["formation_number"]) not in ((1, 3), (2, 2))
                or not resume.get("verified_hud") or not _farm_clock(resume, saved)):
            return None
        row = saved["floor_decisions"][-1]
        route = row["last_route"]
        title = _picked_title(row)
        if (row["floor"] == 5 and title and route["path"] == ["boss"] and route["enter_clicked"] is True
                and type(route["map_alive"]) is int and 1 <= route["map_alive"] <= 12):
            return 5, title, route
    except (TypeError, IndexError, KeyError, AttributeError, RecoveryDenied):
        return None


def resumed_boss_node(resume, saved, advisor_source):
    """Clock identity only. Map re-entry and a retained fight have different time origins."""
    from scripts.ops.mirror_decisions import _picked_title

    if resume and resume.get("mode") == "farm_hard" and resume.get("floor") == 5:
        return _farm_boss_node(resume, saved, advisor_source)
    mapped = bool(resume and resume.get("resumed_scene") == "mirror_map" and resume.get("boss_map") is True)
    surge = bool(resume and resume.get("surge_turn") is True and resume.get("floor") == 9)
    if (not resume or not saved or not advisor_source or resume.get("source") != advisor_source
            or (not mapped and resume.get("resumed_scene") != "battle") or not resume.get("confirmed_at")
            or not (surge or resume.get("blood_five") or resume.get("calendar_six") or resume.get("crab_six") or resume.get("cycle_playback"))
            or resume.get("mode") != "endless_15f" or saved.get("mode") != "endless_15f"
            or resume.get("preset") != "full_3" or saved.get("starlight_preset") != "full_3"
            or saved.get("modules_after") is not None or saved.get("starlight_after") is not None
            or any(saved.get(k) is None or saved.get(k) != resume.get(k)
                   for k in ("team", "entry_starlight", "modules_before"))):
        return None
    rows = saved.get("floor_decisions")
    if not isinstance(rows, list) or not rows or not isinstance(rows[-1], dict):
        return None
    row = rows[-1]
    title, route = _picked_title(row), row.get("last_route")
    floor = resume.get("floor")
    if (type(floor) is not int or not (surge or 11 <= floor <= 15) or floor != saved.get("max_floor")
            or row.get("floor") != floor or not title or title != resume.get("confirmed_pack")
            or not isinstance(route, dict) or route.get("path") != ["boss"] or route.get("enter_clicked") is not True):
        return None
    if resume.get("blood_five"):
        from scripts.ops import noir_five

        if mapped or not noir_five.clock(resume, saved):
            return None
    if surge:
        from scripts.ops import noir_surge

        if (mapped or title != noir_surge.PACK or resume.get("verified_hud") != list(noir_surge.HUD)
                or not noir_surge.remaining(resume, saved)):
            return None
    if mapped:
        shops = row.get("shops")
        if (floor != 14 or title != "永劫的锁" or route.get("map_alive") != 12
                or resume.get("team") != 3 or resume.get("cycle_playback") is not True or resume.get("attempt") != 1
                or saved.get("opening_cost") != 930 or saved.get("outcome") != "timeout"
                or resume.get("landing_modules") != saved["modules_before"]
                or type(resume.get("map_starlight")) is not int or resume["map_starlight"] != saved.get("last_map_starlight")
                or not isinstance(shops, list) or len(shops) != 1 or not isinstance(shops[0], dict)
                or shops[0].get("returned") is not True or shops[0].get("unattributed_delta")
                or type(resume.get("map_coins")) is not int or resume["map_coins"] != shops[0].get("exit")):
            return None
        return BossMapClock(floor, title, route["map_alive"])
    return floor, title, route


def active_boss_node(mirror, restored=None):
    """Prefer the actual route. A fresh ledger may use the verified prior entry until any new route."""
    from scripts.ops.mirror_decisions import _boss_pack

    floor = getattr(mirror, "floor", None)
    endless = getattr(mirror, "endless_mode", False)
    farm = floor == 5 and not endless and getattr(getattr(mirror, "shop", None), "farm_hard", False) is True
    if (type(floor) is not int or not (farm or (endless and (floor == 9 or 11 <= floor <= 15)))
            or not getattr(mirror, "hard_mode", False)):
        return None
    advisor = getattr(mirror, "expert_advisor", None)
    floors = getattr(getattr(advisor, "decision_ledger", None), "floors", None)
    if not isinstance(floors, dict):
        return None
    if not floors and restored and (floor == restored[0] and getattr(advisor, "confirmed_pack", None) == restored[:2]
                                    and restored[2].get("path") == ["boss"] and restored[2].get("enter_clicked") is True):
        return restored
    row = floors.get(floor)
    # A relog restores the occupied boss without selecting the pack again.
    # Keep the new route object so an intervening move breaks event continuity.
    if (floor == 14 and isinstance(row, dict) and row.get("floor") == floor
            and row.get("packs") == [] and row.get("shops") == [] and not row.get("pack_exit")
            and getattr(advisor, "confirmed_pack", None) == (floor, "插翅虎")
            and row.get("routes") == [dict(direction="current", path=["boss"], map_alive=12,
                                          enter_clicked=True, rejoined_pack="插翅虎")]):
        return floor, "插翅虎", row["routes"][0]
    if not isinstance(row, dict) or not (title := _boss_pack(row)):
        return None
    if farm and getattr(advisor, "confirmed_pack", None) != (floor, title):
        return None
    if floor == 9 and title != "循环呼吸":
        return None
    return floor, title, row["routes"][-1]


def same_event_return(heartbeat, last_seq, old, node):
    """An event panel may need repeated dispatches. No missing transition or other scene is safe."""
    if not node or node[:2] != old[:2] or node[2] is not old[2]:
        return False
    span = heartbeat.progress_seq - last_seq
    history = list(getattr(heartbeat, "transitions", ()))
    battle = "battle" if node[0] == 5 else "extreme_battle"
    return 2 <= span <= len(history) and all(
        item.get("scene") == (battle if i == 1 else "event")
        and item.get("seq") == last_seq + i and item.get("floor") == node[0]
        for i, item in enumerate(history[-span:], 1)
    )


def link_boss_time(budget, prior, ended: float, heartbeat, seq: int, node: tuple) -> None:
    """Called only on the same verified route and uninterrupted sequence of event records."""
    if node[0] != 5:
        budget.expect_event_return(prior, ended, single_wave=True)
        return
    spent = 0.0
    if budget.started - ended > 180:
        events = list(heartbeat.transitions)[-(heartbeat.progress_seq - seq - 1):]
        previous = ended
        for item in events:
            stamp, duration = item.get("timestamp"), item.get("duration_sec")
            if (type(stamp) not in (float, int) or type(duration) not in (float, int)
                    or not previous < stamp <= budget.started or not 0 < duration <= stamp - previous + .01):
                return
            previous, spent = stamp, spent + duration
        # The observed two event handlers took 220.7s. Reject missing or unrelated idle time.
        if not 0 <= budget.started - ended - spent <= 20:
            return
    budget.expect_event_return(prior, ended, event_seconds=spent)
