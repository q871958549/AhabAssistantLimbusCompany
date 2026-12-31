"""Handle a known informational overlay in an isolated Mirror battle without submitting skills."""

from __future__ import annotations

from typing import Any

import numpy as np

from module.expert import material_sheet, screen_state
from module.platform_compat import get_isolated_x11_display as display


def capture() -> np.ndarray | None:
    from module.expert.extreme_battle import _safe_color_screenshot

    return _safe_color_screenshot(retries=1)


def marker(frame: np.ndarray) -> tuple[str, str]:
    from module.expert.extreme_battle import _read_wave_turn

    return _read_wave_turn(frame)


def target(frame: np.ndarray) -> tuple[int, int] | None:
    if not material_sheet.layout(frame) or screen_state.detect_battle_detail_drawer_bgr(frame)[0]:
        return None
    return screen_state.trial_status_target(frame)


def dismiss(auto: Any, budget: Any, used: set[tuple[str, str]]) -> bool:
    """At most one press per matching turn. Return to the outer loop for a fresh frame."""
    owner = display()
    if not owner or budget.expired:
        return False
    auto.check_stop()
    first = capture()
    if first is None or not (pos := target(first)):
        return False
    wave, number = turn = marker(first)
    if not wave or not number or not number.isdigit() or turn in used:
        return False
    last = budget.last_marker
    if last and (f"{last[0]}/{last[1]}", str(last[2])) != turn:
        return False
    second = capture()
    if second is None or np.shares_memory(first, second) or marker(second) != turn:
        return False
    next_pos = target(second)
    if not next_pos or any(abs(x - y) > 5 for x, y in zip(pos, next_pos)) or display() != owner or budget.expired:
        return False
    auto.check_stop()
    used.add(turn)
    return auto.mouse_click_settled(*next_pos, isolated=owner) is True
