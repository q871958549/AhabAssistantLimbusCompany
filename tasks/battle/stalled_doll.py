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
    if battle._default_ocr_text(frame[1054:1126, 1954:2114]).strip() != "胜率":
        return "unknown"
    damage = battle._default_ocr_text(frame[1134:1206, 1954:2114]).strip()
    # Hover adds a white triangle to the red button. A highlight alone is
    # neither an assignment nor permission to send another damage input.
    arrow = frame[1151:1186, 2060:2101]
    white = (cv2.inRange(arrow, (132, 196, 221), (255, 255, 255)) > 0).mean()
    red = (cv2.inRange(frame[1140:1190, 1958:2100], (0, 0, 175), (115, 100, 255)) > 0).mean()
    hovered = .14 <= white <= .34 and .35 <= red <= .78
    if damage != "伤害" and not (hovered and damage in ("伤害 △", "伤害△")):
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
        return "hover_empty" if hovered else "empty"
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
                  marker: tuple[str, str] | None, evidence: dict | None = None,
                  assist: Callable | None = None) -> bool:
    """Record input and visual confirmation separately. Neither advances the battle clock."""
    if marker != ("1/1", "3") or (evidence and "targeting" in evidence):
        return False
    proof = evidence if evidence is not None else {}
    proof.update(marker=[1, 1, 3], before=[], after=[], ready=False,
                 damage_input="not_attempted", start_input="not_attempted")

    def observe(frame, stage):
        state = "missing" if frame is None else classify(frame)
        proof["after" if stage == "lit" else "before"].append(state)
        return state == stage

    def send(key, x, y):
        proof[key] = "unconfirmed"
        if click(x, y) is not True:
            return False
        proof[key] = "sent"
        return True

    original = None
    for stage in ("empty", "lit"):
        first = capture()
        if not observe(first, stage):
            if (stage == "lit" and assist and proof["after"] in (["empty"], ["hover_empty"], ["unknown"])):
                return assist(original)
            return False
        started = time.monotonic()
        last = capture()
        if (last is not None and np.shares_memory(first, last)) or not observe(last, stage):
            return False
        if not match(first, last, assigned=stage == "lit") or time.monotonic() - started > 3:
            return False
        if stage == "empty":
            original = last
            if not send("damage_input", 2021, 1170):
                return False
            log.info("木偶第三回合仍未分配，已按一次伤害，等待齿轮亮起")
        elif match(original, last, assigned=True):
            proof["ready"] = True
            return send("start_input", 1834, 1117)
    return False


def try_doll_turn(marker: tuple[str, str] | None, *, evidence: dict | None = None) -> bool:
    from module.automation import auto
    from module.expert.extreme_battle import _safe_color_screenshot
    from module.platform_compat import get_isolated_x11_display

    proof = evidence if evidence is not None else {}
    display = get_isolated_x11_display()

    def capture() -> np.ndarray | None:
        auto.check_stop()
        return _safe_color_screenshot(retries=1)

    def assist(original: np.ndarray) -> bool:
        from tasks.battle.doll_assignment import assign

        if not display or display != get_isolated_x11_display():
            return False
        return assign(original, proof, capture, auto.sleep, auto.mouse_drag_tracked,
                      auto.mouse_click_settled, display)

    if "pearl" in proof:
        return False
    if select_damage(capture, controls, same_board, auto.mouse_click_settled, marker=marker,
                     evidence=proof, assist=assist):
        return True
    if marker == ("1/1", "3") and display and proof.get("before") == ["unknown"]:
        from tasks.battle import pearl_assignment

        return pearl_assignment.assign(capture(), proof, capture, auto.sleep, auto.mouse_drag_tracked,
                                       auto.mouse_click_settled, display)
    return False
