"""Recover an unchanged E.G.O preview across the alternating WAVE / ENEMY label."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from module.expert import battle_receipts as receipts
from module.expert import ego_wheel


def enemy_label(text: str, turn: str) -> bool:
    """An enemy counter is evidence of the turn only, never the wave."""
    # The two HUD boxes are reported in either order. The crab replay also
    # clips ENEMY to NEM or ENEM. A bare fraction is never sufficient.
    parts = text.upper().split()
    if len(parts) != 4 or parts[2] != "TURN" or parts[3] != turn or not re.fullmatch(r"[1-9]\d{0,2}", turn):
        return False
    labels = {"ENEMY", "ENEM", "NEM"}
    if parts[0] not in labels and parts[1] not in labels:
        return False
    fraction = parts[1] if parts[0] in labels else parts[0]
    match = re.fullmatch(r"([1-9]\d?)/([1-9]\d?)", fraction)
    return bool(match and int(match[1]) <= int(match[2]))


def wave_pair(
    before: np.ndarray, original: np.ndarray, first: np.ndarray, second: np.ndarray, target: tuple[int, int],
    marker: Callable[[np.ndarray, float], tuple[str, str]], text: Callable[[np.ndarray], str],
    capture: Callable[[], np.ndarray | None], header: Callable[[np.ndarray], tuple[bool, str]],
    clock: Callable[[], float],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read only. Return two independent, current WAVE previews or reject the whole sequence."""
    if (not isinstance(before, np.ndarray) or before.dtype != np.uint8
            or not receipts.same_card_preview(original, first, second, target) or before.shape != original.shape):
        return None
    start = clock()
    anchor = marker(before, 1.)
    if not all(anchor):
        return None

    def state(frame: np.ndarray) -> str:
        event = marker(frame, 1.)
        if event == anchor:
            return "wave"
        if event == ("", anchor[1]) and enemy_label(text(frame[15:195, 15:235]), anchor[1]):
            return "enemy"
        return "reject"

    seen = [before]
    labels = []
    for frame in (original, first, second):
        if any(np.shares_memory(frame, old) for old in seen):
            return None
        seen.append(frame)
        labels.append(state(frame))
    if "reject" in labels or "enemy" not in labels[1:]:
        return None

    previous = second if labels[-1] == "wave" else None
    # One HUD transition only. Never click, dismiss, or reselect while looking for the wave.
    for _ in range(3):
        if clock() - start > 2.5:
            return None
        frame = capture()
        if (frame is None or any(np.shares_memory(frame, old) for old in seen)
                or not receipts.same_card_preview(original, seen[-1], frame, target)):
            return None
        seen.append(frame)
        opened, title = header(frame)
        if not opened or "侵蚀" not in title or any(k in title for k in ("确认", "超频", "取消", "放弃")):
            return None
        label = state(frame)
        if label == "reject" or clock() - start > 2.5:
            return None
        if label == "wave" and previous is not None:
            return previous, frame
        previous = frame if label == "wave" else None
    return None


def _wheel_counter_bracket(
    before: np.ndarray | None, original: np.ndarray, previous: np.ndarray, current: np.ndarray,
    turn: str, scale: float, title: str | None, keywords: tuple[str, ...],
    _read_wave_turn: Callable, _default_ocr_text: Callable, personal: bool,
) -> tuple[str, str] | None:
    """F14 T23 alternated NEM 9/12 and WAVE 3/3. Only accept WAVE reads around the counter."""
    if (scale != 1. or not title or not re.fullmatch(r"[1-9]\d{0,2}", turn)
            or not isinstance(before, np.ndarray) or before.shape != original.shape
            or before.dtype != np.uint8 or any(np.shares_memory(before, f) for f in (original, previous, current))
            or not (keywords == ego_wheel.CLASH_BREAK_EGO_KEYWORDS and any(k in title for k in keywords)
                    or (personal and title == "提灯" and keywords in (ego_wheel.HEAL_EGO_KEYWORDS, ego_wheel.DIRECT_HEAL))
                    or title == "液囊" and keywords in (ego_wheel.TEAM_HEAL_EGO_KEYWORDS, ego_wheel.HEAL_EGO_KEYWORDS,
                                                      ego_wheel.DIRECT_TEAM, ego_wheel.DIRECT_HEAL))):
        return None
    if not enemy_label(_default_ocr_text(original[15:195, 15:235]), turn):
        return None
    anchor = _read_wave_turn(before, scale)
    if (not anchor[0] or anchor[1] != turn or _read_wave_turn(previous, scale) != anchor
            or _read_wave_turn(current, scale) != anchor):
        return None
    return anchor


def ready_to_confirm(
    original: np.ndarray, previous: np.ndarray | None, current: np.ndarray, target: tuple[int, int],
    scale: float, keywords: tuple[str, ...], excluded: tuple[int, ...], personal: bool = False,
    selection: dict[str, Any] | None = None, before: np.ndarray | None = None,
    *, _read_wave_turn: Callable, _default_ocr_text: Callable, _inspect_ego_wheel_once: Callable,
    _is_ego_wheel_open: Callable, _safe_color_screenshot: Callable,
) -> bool:
    """Only the exact live selection may be confirmed. Record a press separately from an equip."""
    def reject(reason: str) -> bool:
        if selection is not None:
            selection["preview_check"] = reason
        return False

    if not receipts.same_card_preview(original, previous, current, target):
        return reject("card_or_owner")
    marker = _read_wave_turn(original, scale)
    title = (selection or {}).get("selected_title")
    avoid = (selection or {}).get("avoid_titles", ())
    if title and title in avoid:
        return reject("avoided")
    counter = not marker[0]
    if counter:
        marker = _wheel_counter_bracket(before, original, previous, current, marker[1], scale, title, keywords,
                                        _read_wave_turn, _default_ocr_text, personal)
        if marker is None:
            return reject("unverified_counter")
    elif not marker[1] or _read_wave_turn(current, scale) != marker:
        return reject("turn")
    diagnostics = {"avoid_titles": avoid}
    if personal:
        diagnostics["personal_lantern"] = True
    checked, opened, header, _ = _inspect_ego_wheel_once(
        current, preferred_keywords=keywords, require_preferred_match=True, exclude_x_centers=excluded,
        diag_out=diagnostics, preview_target=target,
    )
    unsafe = ("确认", "超频", "取消", "放弃")
    if not opened or "侵蚀" not in header or any(k in header for k in unsafe):
        block = "header"
    elif not checked:
        block = "no_candidate"
    elif (checked[1] != target[1] or abs(checked[0]-target[0]) > 4
          or (title and diagnostics.get("selected_title") != title)):
        block = "changed_card"
    else:
        block = None
    if block:
        if selection is not None:
            selection["preview_block"] = block
        return reject("target_or_risk")
    # Reacquire after OCR. Never confirm from a saved picture, a closing
    # wheel, another turn, or a changed banner (including overclock).
    started = time.monotonic()
    fresh = _safe_color_screenshot(retries=1)
    if (not receipts.same_card_preview(original, current, fresh, target) or np.shares_memory(previous, fresh)
            or (counter and np.shares_memory(before, fresh)) or _read_wave_turn(fresh, scale) != marker):
        return reject("live_frame")
    opened, live_header = _is_ego_wheel_open(fresh)
    if not opened or any(k in live_header for k in unsafe) or (counter and "侵蚀" not in live_header):
        return reject("live_header")
    x = target[0]
    zero = diagnostics.get("zero_field")
    if zero is not None and any(cv2.absdiff(f[zero], current[zero]).max() > 3 for f in (previous, fresh)):
        return reject("changed_percent")
    for box in (np.s_[260:380, x-165:x+165], np.s_[669:720, x-132:x+132]):
        if cv2.absdiff(fresh[box], current[box]).mean() > 4:
            return reject("changed_banner")
    if time.monotonic() - started > 2.5:
        return reject("expired")
    if selection is not None:
        selection["_counter_ok"] = counter
    return True
