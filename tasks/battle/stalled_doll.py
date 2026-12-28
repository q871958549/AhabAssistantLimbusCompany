"""One alternative assignment on a stationary seven-portrait doll turn."""
from __future__ import annotations

import time
from collections.abc import Callable

import cv2
import numpy as np

from module.logger import log


def controls(frame: np.ndarray) -> str:
    """Only the verified standard 1440p controls, never a shifted or obstructed bar."""
    from module.expert import extreme_battle as battle
    from module.expert.screen_state import _match_template_presence

    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != (1440, 2560, 3)
            or battle.count_fielded_portraits(frame) != 7 or battle._read_wave_turn(frame) != ("1/1", "3")):
        return "unknown"
    for y, name in ((1090,"胜率"),(1170,"伤害")):
        if battle._default_ocr_text(frame[y-36:y+36,1954:2114]).strip() != name:
            return "unknown"
    if "因而无人哭泣" not in battle._default_ocr_text(frame[744:805,1496:1850]).replace(" ", ""):
        return "unknown"
    # The two top-left digits are the scene, not evidence of an assignment.
    hub = frame[1092:1142,1809:1859]
    rim = frame[1028:1206,1745:1923]
    glow = (cv2.inRange(rim, (0,85,180), (80,175,255)) > 0).mean()
    gold = (cv2.inRange(hub, (50,135,207), (181,232,255)) > 0).mean()
    if .50 <= gold <= .97 and .23 <= glow <= .52:
        return "lit"
    _, _, gear = _match_template_presence(
        frame, "assets/images/default/share/battle/gear_right.png", threshold=.96, roi=(1660,1000,2060,1220))
    if (gear and abs(gear[0]-1830)<=3 and abs(gear[1]-1096)<=3 and glow < .10
            and 117 <= hub[:,:,2].mean() <= 134 and hub.std() > 50):
        return "empty"
    return "unknown"


def same_board(first: np.ndarray, second: np.ndarray, *, assigned: bool) -> bool:
    """All portraits and the unused cards must be in the same position."""
    if first.shape != (1440,2560,3) or second.shape != first.shape or np.shares_memory(first,second):
        return False
    for x in (727,889,1051,1213,1375,1537,1699):
        # The speed dice and portraits stay still across the combat animation.
        # In the archived JPEG to live comparison the weakest die scored .986.
        def die(frame: np.ndarray) -> np.ndarray:
            return cv2.cvtColor(frame[1193:1243,x-29:x+29], cv2.COLOR_BGR2GRAY)
        a, b = die(first), die(second)
        if min(a.std(), b.std()) < 15 or cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0] < .98:
            return False
        for y in ((1315,) if assigned else (1315, 1118)):
            a, b = (f[y-25:y+25,x-29:x+29] for f in (first,second))
            # Card animation varied by up to 9.57 levels in the F3 capture pair.
            if a.std() < 20 or cv2.absdiff(a,b).mean() > (6 if y == 1315 else 10):
                return False
    return True


def select_damage(capture: Callable, classify: Callable, match: Callable, click: Callable, *,
                  marker: tuple[str,str] | None) -> bool:
    """Read two idle frames, assign by damage once, never submit an unlit or moving gear."""
    if marker != ("1/1","3"):
        return False
    for stage in ("empty","lit"):
        first = capture()
        if first is None or classify(first) != stage:
            return False
        started = time.monotonic()
        last = capture()
        if (last is None or np.shares_memory(first,last) or classify(last) != stage
                or not match(first,last,assigned=stage=="lit") or time.monotonic()-started>3):
            return False
        if stage == "empty":
            original = last
            if click(2021,1170) is not True:
                return False
            log.info("木偶第三回合仍未分配，已按一次伤害，等待齿轮亮起")
        elif match(original, last, assigned=True):
            return click(1834,1117) is True
    return False


def try_doll_turn(marker: tuple[str,str] | None) -> bool:
    from module.automation import auto
    from module.expert.extreme_battle import _safe_color_screenshot

    def capture() -> np.ndarray | None:
        auto.check_stop()
        return _safe_color_screenshot(retries=1)

    return select_damage(capture, controls, same_board, auto.mouse_click_settled, marker=marker)
