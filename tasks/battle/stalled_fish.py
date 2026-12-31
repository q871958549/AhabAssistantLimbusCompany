"""One verified damage assignment after a stalled win-rate selection against 断首鱼."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

TURN = ("1/1", "4")


def state(frame: np.ndarray | None) -> str | None:
    """2560×1440. Only the full seven-action bar, with both labels and the actual boss."""
    from module.expert import extreme_battle as b
    from module.expert import screen_state as ss

    if (
        not isinstance(frame, np.ndarray)
        or frame.dtype != np.uint8
        or frame.shape != (1440, 2560, 3)
        or ss.trial_status_layout(frame)
        or ss.detect_battle_detail_drawer_bgr(frame)[0]
        or b._fielded_layout(frame) != [True] * 7
        or b._read_wave_turn(frame, 1.0) != TURN
        or b._read_turn_digits(frame[15:195, 15:235]) != "4"
        or b._is_ego_wheel_open(frame)[0]
        or "断首鱼" not in b._default_ocr_text(frame[708:802, 1536:1860]).replace(" ", "")
    ):
        return None
    words, centers = ss._safe_ocr(frame[954:1225, 1695:2140])
    lit = words == ["START", "胜率", "伤害"]
    positions = [(145, 54), (320, 137), (319, 215)]
    if not lit:
        if words != ["胜率", "伤害"]:
            return None
        positions = positions[1:]
    if len(centers) != len(positions) or any(
        abs(x - u) > 13 or abs(y - v) > 12 for (x, y), (u, v) in zip(centers, positions)
    ):
        return None

    def red(y: int) -> float:
        return float((cv2.inRange(frame[y : y + 50, 1958:2100], (0, 0, 175), (115, 100, 255)) > 0).mean())

    # The red winning button before assignment measured .47–.49. The damage button was .52 after.
    win, damage = red(1060), red(1140)
    rim = frame[1028:1206, 1745:1923]
    hub = frame[1092:1142, 1809:1859]
    glow = (cv2.inRange(rim, (0, 85, 180), (80, 175, 255)) > 0).mean()
    gold = (cv2.inRange(hub, (50, 135, 207), (181, 232, 255)) > 0).mean()
    if lit:
        return (
            "ready" if 0.35 <= damage <= 0.75 and win < 0.06 and 0.50 <= gold <= 0.97 and 0.23 <= glow <= 0.52 else None
        )
    if (
        glow < 0.06
        and gold < 0.10
        and 0.35 <= win <= 0.75
        and damage < 0.06
        and b._unlit_battle_gear(frame, 1.0) == (1830, 1096)
    ):
        return "empty"
    return None


def match(first: np.ndarray, second: np.ndarray, *, changed: bool) -> bool:
    """Only the selected skills and the button state may change on assignment."""
    if np.shares_memory(first, second) or first.shape != (1440, 2560, 3) or second.shape != first.shape:
        return False
    boxes = [(21, 30, 207, 186), (665, 1255, 1820, 1421), (2431, 256, 2538, 732)]
    if not changed:
        boxes.extend([(655, 1045, 1765, 1253), (1775, 1028, 1936, 1215)])
    for x, y, right, bottom in boxes:
        left, right_roi = (cv2.cvtColor(f[y:bottom, x:right], cv2.COLOR_BGR2GRAY) for f in (first, second))
        if (
            min(left.std(), right_roi.std()) < 12
            or cv2.matchTemplate(left, right_roi, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.98
        ):
            return False
    return True


def choose(
    capture: Callable,
    classify: Callable,
    compare: Callable,
    click: Callable,
    proof: dict,
    *,
    marker: tuple[str, str] | None,
    prepared: bool,
) -> bool:
    if marker != TURN or "fish" in proof:
        return False
    record = proof["fish"] = dict(prepared=prepared, marker=[1, 1, 4], damage="not_attempted", start="not_attempted")
    before = None
    for expected, action, pos in (("empty", "damage", (2021, 1170)), ("ready", "start", (1834, 1117))):
        if prepared and action == "damage":
            continue
        one = capture()
        if one is None or classify(one) != expected:
            return False
        two = capture()
        if (
            two is None
            or np.shares_memory(one, two)
            or classify(two) != expected
            or not compare(one, two, changed=False)
            or (before is not None and not compare(before, two, changed=True))
        ):
            return False
        record[action] = "unconfirmed"
        if click(*pos) is not True:
            return False
        record[action] = "sent"
        before = two
    return True


def attempt(auto: Any, budget: Any, marker: tuple[str, str] | None, *, prepared: bool) -> bool:
    from module.expert.extreme_battle import _safe_color_screenshot
    from module.platform_compat import get_isolated_x11_display

    display = get_isolated_x11_display()
    if not display or budget.expired or budget.last_marker != (1, 1, 4):
        return False

    def capture() -> np.ndarray | None:
        auto.check_stop()
        return _safe_color_screenshot(retries=1) if get_isolated_x11_display() == display else None

    def send(x: int, y: int) -> bool:
        auto.check_stop()
        if budget.expired or get_isolated_x11_display() != display:
            return False
        sent = auto.mouse_click_settled(x, y, isolated=display) is True
        if sent:
            auto.sleep(0.75)
        return sent

    return choose(capture, state, match, send, budget.damage_fallback, marker=marker, prepared=prepared)
