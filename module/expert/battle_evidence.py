"""Pure checks for persisted battle observations, shared by reports and recovery.

A runner can finish hours after its launch. Reading the clock must not
import the latest coordinator into a process holding an older watchdog.
"""

from __future__ import annotations

import math

BATTLE_HARD_LIMIT_SEC = 1800.0


def valid_marker(value: object) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 3
            and all(type(n) is int for n in value)
            and 1 <= value[0] <= value[1] <= 10 and 1 <= value[2] <= 999)


def single_unreadable_submit(rows) -> bool:
    """Only for debiting time after an event. This is not evidence of a turn number."""
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        return False
    row = rows[0]
    return ("marker" in row and row["marker"] is None and row.get("attempt") == 0
            and type(row.get("slots")) is int and 1 <= row["slots"] <= 12
            and row.get("key") is True and row.get("departed") is True
            and not row.get("reassignments") and not row.get("wheel_hold"))


def valid_wave_rosters(event: dict) -> bool:
    """Validate optional first and last bar readings against their attempt's accepted clock."""
    if "wave_rosters" not in event:
        return True
    rows = event["wave_rosters"]
    marker = event.get("last_wave_turn")
    retries = event.get("battle_restarts")
    if not isinstance(rows, list) or not rows or not valid_marker(marker) or type(retries) is not int:
        return False
    previous = (0, 0)
    keys = ("attempt", "wave", "first_turn", "last_turn", "first_visible", "last_visible")
    for row in rows:
        if not isinstance(row, dict) or not all(type(row.get(k)) is int for k in keys):
            return False
        attempt, wave, first, last, start_n, end_n = (row[k] for k in keys)
        if not (previous < (attempt, wave) and 1 <= attempt <= retries + 1 and 1 <= wave <= marker[1]
                and 1 <= first <= last <= 999 and 1 <= start_n <= 12 and 1 <= end_n <= 12):
            return False
        if first == last and start_n != end_n:
            return False
        if attempt >= retries:
            bound = marker if attempt == retries + 1 else event.get("last_restart_from")
            if not valid_marker(bound) or (wave, last) > (bound[0], bound[2]):
                return False
        previous = (attempt, wave)
    return True


def valid_battle_budget(event: dict) -> bool:
    """Replay a recorded clock. Raw OCR and script submission counts are not accepted advances."""
    retry_fields = {"attempt_advances", "battle_restarts", "last_restart_from"}
    clock_fields = {"deadline_kind", "hard_limit_remaining_sec", "last_advance_age_sec"}
    if not valid_wave_rosters(event):
        return False
    if not (retry_fields | clock_fields).intersection(event):
        return True  # Legacy runs did not record the clock.
    if not clock_fields.issubset(event):
        return False
    kind, remaining = event["deadline_kind"], event["hard_limit_remaining_sec"]
    if (kind not in (None, "hard_limit", "stage_timeout", "progress_window")
            or event.get("deadline_reached") is not (kind is not None)
            or (kind and event.get("stalled") is not True)
            or type(remaining) not in (int, float) or not 0 <= remaining <= BATTLE_HARD_LIMIT_SEC
            or (kind == "hard_limit" and remaining != 0)):
        return False
    advances, age = event.get("verified_advances"), event["last_advance_age_sec"]
    marker = event.get("last_wave_turn")
    if type(advances) is not int or advances < 0 or (marker is not None and not valid_marker(marker)):
        return False
    if advances:
        if marker is None or type(age) not in (int, float) or age < 0 or not math.isfinite(age):
            return False
    elif age is not None:
        return False
    current = advances
    if retry_fields.intersection(event):
        if not retry_fields.issubset(event):
            return False
        retries, current, prior = event["battle_restarts"], event["attempt_advances"], event["last_restart_from"]
        if type(retries) is not int or type(current) is not int or not 0 <= retries <= advances:
            return False
        if retries:
            if not (1 <= current <= advances and valid_marker(prior) and prior[1] == marker[1]):
                return False
        elif prior is not None or current != advances:
            return False
    # A retry preserves the absolute limit but cannot borrow the prior attempt's extension.
    return kind != "progress_window" or (current >= 2 and age >= 180)
