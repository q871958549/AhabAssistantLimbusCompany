"""One reversible alternative for the verified seven-card doll opening at 2560×1440.

The original board supplies the tracking template. Never reuse a saved target
after the camera follows a card. Partial assignments do not authorize START.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import NamedTuple

import cv2
import numpy as np

from module.expert import extreme_battle as battle
from module.logger import log


class Card(NamedTuple):
    identity: str
    source: tuple[int, int]
    badge: tuple[int, int]
    enemy: int


# Take the two attacks first, then target guards. Avoid Sinclair's locked lower card.
PLAN = (
    Card("环指父辈鸿璐", (889, 1145), (889, 1187), 4),
    Card("染色室以实玛利", (1213, 1145), (1192, 1187), 3),
    Card("线团之巢格里高尔", (1502, 1083), (1462, 1126), 1),
    Card("干燥室李箱", (1639, 1083), (1596, 1126), 2),
    Card("环指子辈浮士德", (1091, 1083), (1060, 1126), 1),
    Card("裁缝之王希斯克利夫", (1365, 1083), (1329, 1126), 2),
    Card("赤红之神辛克莱", (817, 1083), (790, 1126), 1),
)


def _text(pixels: np.ndarray) -> str:
    return "".join(battle._default_ocr_text(pixels).split())


def _valid(frame: np.ndarray | None) -> bool:
    return isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and frame.shape == (1440, 2560, 3)


def _badges(frame: np.ndarray) -> tuple[bool, ...]:
    # On the recorded turn each attack-type icon lit independently, before 0–15% vs after 26–39%.
    return tuple(
        bool((frame[y - 8 : y + 8, x - 10 : x + 10].min(axis=2) >= 105).mean() >= 0.22) for _, _, (x, y), _ in PLAN
    )


def _roster(frame: np.ndarray, original: np.ndarray) -> bool:
    for x in range(727, 1700, 162):
        a, b = (f[1285:1345, x - 27 : x + 27] for f in (frame, original))
        if a.std() < 20 or cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.975:
            return False
    return True


def _health(frame: np.ndarray) -> tuple[int, ...]:
    # The red Sinclair skill consumes ally HP. Require the healthy, full-SP starting lineup.
    cols = battle.detect_battle_columns_bgr(frame, 1.0)
    vitals = battle.read_columns_vitals_batch_bgr(frame, cols)
    if set(vitals) != set(range(7)):
        return ()
    return tuple(hp for hp, sp in vitals.values() if type(hp) is int and 240 <= hp <= 500 and sp == 45)


def _empty(frame: np.ndarray, original: np.ndarray) -> bool:
    from tasks.battle.stalled_doll import controls, same_board

    return (
        controls(frame) in ("empty", "hover_empty")
        and same_board(original, frame, assigned=False)
        and not any(_badges(frame))
        and any(abs(x - 1823) <= 5 and abs(y - 322) <= 5 for x, y in battle._detect_focused_enemy_slots_bgr(frame, 1.0))
    )


def _anchor(frame: np.ndarray, template: np.ndarray) -> tuple[int, int] | None:
    # The four torso labels followed by one hand zoom by 1.245 while held.
    # Require a unique row: positive pairs .704–.873, next-best offsets at least .11 behind.
    scores = cv2.matchTemplate(frame[180:850, 130:2390], template, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if best < 0.68:
        return None
    scores[max(0, y - 45) : y + 46, max(0, x - 65) : x + 66] = 0
    if best - scores.max() < 0.08:
        return None
    return 130 + x + 392, 180 + y + 158


def _target(pair: tuple, template: np.ndarray, enemy: int) -> tuple[int, int] | None:
    a, b = (_anchor(f, template) for f in pair)
    if a is None or b is None or max(abs(u - v) for u, v in zip(a, b)) > 8:
        return None
    x, y = b
    if 1320 <= x <= 1510 and 730 <= y <= 850:
        return x - 119 * (4 - enemy), y
    return None


def _source(frame: np.ndarray, original: np.ndarray, card: Card) -> bool:
    if not _valid(frame) or not _roster(frame, original):
        return False
    title = _text(frame[:410, 40:1300])
    return card.identity in title and "技能效果" in title and "无法改变目标" not in title


def _verdict(frame: np.ndarray, card: Card) -> str:
    header = _text(frame[:82, 1148:1410])
    attack = card.enemy >= 3
    if header not in (("优势", "绝对优势") if attack else ("单方面攻击",)):
        return ""
    own, foe = _text(frame[:150, :1116]), _text(frame[90:319, 1325:2030])
    if (
        card.identity not in own
        or "技能效果" not in own
        or "技能效果" not in foe
        or ("积累诅咒" if attack else "转移符咒") not in foe
        or any(t in own + foe for t in ("劣势", "确认", "取消", "放弃", "无法改变目标"))
    ):
        return ""
    return header


def _board(frame: np.ndarray, original: np.ndarray, count: int) -> bool:
    return (
        _valid(frame)
        and _roster(frame, original)
        and _badges(frame) == (True,) * count + (False,) * (len(PLAN) - count)
        and battle._read_wave_turn(frame) == ("1/1", "3")
        and _text(frame[1054:1126, 1954:2114]) == "胜率"
        and _text(frame[1134:1206, 1954:2114]) == "伤害"
    )


def _ready(frame: np.ndarray, original: np.ndarray) -> bool:
    if not _board(frame, original, len(PLAN)) or _text(frame[972:1040, 1760:1930]) != "START":
        return False
    rim, hub = frame[1028:1206, 1745:1923], frame[1092:1142, 1809:1859]
    glow = (cv2.inRange(rim, (0, 85, 180), (80, 175, 255)) > 0).mean()
    gold = (cv2.inRange(hub, (50, 135, 207), (181, 232, 255)) > 0).mean()
    return bool(0.23 <= glow <= 0.52 and 0.50 <= gold <= 0.97)


def assign(
    original: np.ndarray, proof: dict, capture: Callable, pause: Callable, drag: Callable, click: Callable, display: str
) -> bool:
    """A single pass. The battle budget still requires a real turn transition or exit."""
    if (
        not display
        or not _valid(original)
        or proof.get("marker") != [1, 1, 3]
        or proof.get("before") != ["empty", "empty"]
        or proof.get("damage_input") != "sent"
        or proof.get("after") not in (["unknown"], ["empty"], ["hover_empty"])
        or proof.get("start_input") != "not_attempted"
        or proof.get("ready") is not False
        or "targeting" in proof
    ):
        return False
    deadline = time.monotonic() + 75

    def pair() -> tuple:
        first = capture()
        pause(0.21)
        second = capture()
        if not _valid(first) or not _valid(second) or np.shares_memory(first, second) or time.monotonic() >= deadline:
            return ()
        return first, second

    pause(0.55)
    idle = pair()
    if not idle or not all(_empty(f, original) for f in idle):
        return False
    hp = _health(idle[0])
    if len(hp) != 7 or hp != _health(idle[1]):
        return False
    template = cv2.resize(idle[0][193:232, 1507:1944], None, fx=1.245, fy=1.245)
    if template.std() < 15:
        return False
    trace = proof["targeting"] = dict(confirmed=[], stage="source")
    log.info("木偶第三回合自动分配无效，开始逐槽核对目标和拼点")
    for i, card in enumerate(PLAN):
        trace.update(slot=i + 1, stage="source")

        def source() -> bool:
            return _source(capture(), original, card) and time.monotonic() < deadline

        def locate() -> tuple[int, int] | None:
            trace["stage"] = "tracking"
            frames = pair()
            return _target(frames, template, card.enemy) if frames else None

        def preview() -> bool:
            trace["stage"] = "preview"
            frames = pair()
            if not frames:
                return False
            a, b = (_verdict(f, card) for f in frames)
            if not a or a != b or time.monotonic() >= deadline:
                return False
            trace["stage"] = "release"
            return True

        x, y = card.source
        if (
            time.monotonic() >= deadline
            or drag(display, card.source, (x, y - 154), (2138, 950), source, locate, preview) is not True
        ):
            return False
        trace["stage"] = "badge"
        if not _board(capture(), original, i + 1):
            return False
        trace["confirmed"].append(card.identity)
    trace["stage"] = "start"
    expires = min(deadline, time.monotonic() + 5)
    final = pair()
    if not final or not all(_ready(f, original) for f in final) or time.monotonic() >= expires:
        return False
    proof.update(ready=True, start_input="unconfirmed")
    if click(1834, 1117, isolated=display, expires=expires) is not True:
        return False
    proof["start_input"] = "sent"
    return True
