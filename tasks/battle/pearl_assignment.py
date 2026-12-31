"""One checked pass on the Noir Walking Pearl board. No guesses for a different roster or zoom."""

from __future__ import annotations

import time
from collections.abc import Callable

import cv2
import numpy as np

from tasks.battle import doll_assignment as shared

# The sixth attacker lands before the seventh (dual-purpose support). The
# selected attack icons stay on the upper row even when the camera pans.
SLOTS = (
    (808, "浮士德"),
    (944, "堂吉诃德"),
    (1077, "以实玛利"),
    (1215, "李箱"),
    (1345, "良秀"),
    (1476, "鸿璐"),
    (1614, "改衣室罗佳"),
)


ORDER = (1, 0, 2, 3, 4, 5, 6)


def marked(frame: np.ndarray) -> tuple[bool, ...]:
    active = []
    for x, _ in SLOTS:
        box = frame[1044:1135, x - 48 : x + 48]
        high, low = box.max(axis=2), box.min(axis=2)
        active.append(
            bool(
                (
                    ((low < 4) & (high < 35)).mean() > 0.014
                    and (low > 102).mean() > 0.082
                    and (high - low > 142).mean() > 0.042
                )
            )
        )
    return tuple(active)


def same_pair(first: np.ndarray, second: np.ndarray) -> bool:
    return shared._valid(first) and shared._valid(second) and not np.shares_memory(first, second)


def initial(frame: np.ndarray) -> bool:
    from module.expert import extreme_battle as battle
    from module.expert.screen_state import _match_template_presence

    if not shared._valid(frame) or any(marked(frame)) or battle._read_wave_turn(frame) != ("1/1", "3"):
        return False
    if battle.count_fielded_portraits(frame) != 7 or len(shared._health(frame)) != 7:
        return False
    gear = _match_template_presence(
        frame, "assets/images/default/share/battle/gear_right.png", threshold=0.96, roi=(1660, 1000, 2060, 1220)
    )[2]
    return bool(
        gear
        and abs(gear[0] - 1830) <= 3
        and abs(gear[1] - 1096) <= 3
        and "陆行珍珠" in shared._text(frame[720:970, 1774:2172])
        and shared._text(frame[1054:1126, 1954:2114]) == "胜率"
        and shared._text(frame[1134:1206, 1954:2114]) == "伤害"
    )


def on_board(frame: np.ndarray, original: np.ndarray, count: int) -> bool:
    from module.expert import extreme_battle as battle

    return bool(
        shared._valid(frame)
        and shared._roster(frame, original)
        and marked(frame) == tuple(i in ORDER[:count] for i in range(7))
        and battle._read_wave_turn(frame) == ("1/1", "3")
        and shared._text(frame[1054:1126, 1954:2114]) == "胜率"
        and shared._text(frame[1134:1206, 1954:2114]) == "伤害"
    )


def source(frame: np.ndarray, original: np.ndarray, index: int) -> bool:
    if not shared._valid(frame) or not shared._roster(frame, original):
        return False
    title = shared._text(frame[:460, 18:1320])
    support = index == 6
    return bool(
        SLOTS[index][1] in title
        and "技能效果" in title
        and not any(k in title for k in ("确认", "取消", "放弃"))
        and (
            ("无法改变目标" in title and "无法拼点" in title and "修衣" in title)
            if support
            else not any(k in title for k in ("无法改变目标", "支援"))
        )
    )


def core(frame: np.ndarray) -> tuple[int, int] | None:
    """The exposed pearl has a unique broken yellow arch. Validate its tooltip separately."""
    if not shared._valid(frame):
        return None
    roi = frame[340:885, 700:2260]
    mask = cv2.inRange(roi, (0, 138, 176), (118, 251, 255))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    hits = [
        (x + 700 + w // 2, y + 340 + h // 2 + 32)
        for x, y, w, h, size in stats.tolist()
        if 78 <= w <= 90 and 27 <= h <= 34 and 1050 < size < 1480
    ]
    return hits[0] if len(hits) == 1 and 1050 < hits[0][0] < 1765 and 433 < hits[0][1] < 859 else None


def target(frame: np.ndarray, index: int) -> tuple[int, int] | None:
    from module.expert import extreme_battle as battle

    if index < 6:
        return core(frame)
    if not shared._valid(frame):
        return None
    hits = [p for p in battle._detect_focused_enemy_slots_bgr(frame, 1) if 2120 <= p[0] <= 2260 and 524 <= p[1] <= 614]
    return tuple(map(int, hits[0])) if len(hits) == 1 else None


def preview(frame: np.ndarray, hover: np.ndarray, index: int) -> bool:
    if (
        not shared._valid(frame)
        or not shared._valid(hover)
        or cv2.matchTemplate(frame[24:85, :524], hover[24:85, :524], cv2.TM_CCOEFF_NORMED)[0, 0] <= 0.96
    ):
        return False
    header = shared._text(frame[:82, 1155:1415])
    if any(k in header for k in ("劣势", "支援", "确认", "取消", "放弃")):
        return False
    if index == 6:
        return "绿色黏液" in shared._text(frame[810:1009, 2021:2507])
    for box in (frame[970:1110, 1362:1670], frame[919:1110, 1315:1800]):
        text = shared._text(box)
        if "壳" in text or "陆行" in text:
            return False
        if "珍珠" in text:
            return True
    return False


def ready(frame: np.ndarray, original: np.ndarray) -> bool:
    if not on_board(frame, original, 7) or "START" not in shared._text(frame[966:1042, 1750:1932]):
        return False
    rim, hub = frame[1028:1206, 1745:1923], frame[1092:1142, 1809:1859]
    return bool(
        0.23 <= (cv2.inRange(rim, (0, 85, 180), (80, 175, 255)) > 0).mean() <= 0.52
        and 0.50 <= (cv2.inRange(hub, (50, 135, 207), (181, 232, 255)) > 0).mean() <= 0.97
    )


def assign(
    original: np.ndarray,
    proof: dict,
    capture: Callable,
    pause: Callable,
    drag: Callable,
    click: Callable,
    display: str,
    *,
    clock: Callable = time.monotonic,
) -> bool:
    """Do not replay a completed drag or infer a turn from a lit gear."""
    if (
        not display
        or proof.get("marker") != [1, 1, 3]
        or proof.get("before") != ["unknown"]
        or proof.get("damage_input") != "not_attempted"
        or proof.get("start_input") != "not_attempted"
        or "pearl" in proof
        or "targeting" in proof
        or not initial(original)
    ):
        return False
    deadline = clock() + 55
    trace = proof["pearl"] = {"confirmed": [], "stage": "source"}
    for count, i in enumerate(ORDER):
        x, name = SLOTS[i]
        if clock() >= deadline or not on_board(capture(), original, count):
            return False
        trace.update(slot=i + 1, stage="source")
        hover = None

        def check() -> bool:
            nonlocal hover
            hover = capture()
            return source(hover, original, i) and clock() < deadline

        def locate() -> tuple[int, int] | None:
            trace["stage"] = "track"
            a, b = capture(), capture()
            if not same_pair(a, b):
                return None
            p, q = target(a, i), target(b, i)
            if p and q and max(abs(m - n) for m, n in zip(p, q)) <= 8 and clock() < deadline:
                return q
            return None

        def accept() -> bool:
            trace["stage"] = "preview"
            a, b = capture(), capture()
            return same_pair(a, b) and preview(a, hover, i) and preview(b, hover, i) and clock() < deadline

        if drag(display, (x, 1075), (x, 921), (2138, 950), check, locate, accept) is not True:
            return False
        trace["stage"] = "badge"
        if not on_board(capture(), original, count + 1):
            return False
        trace["confirmed"].append(name)
    trace["stage"] = "start"
    a = capture()
    pause(0.15)
    b = capture()
    if not same_pair(a, b) or not ready(a, original) or not ready(b, original) or clock() >= deadline:
        return False
    proof.update(ready=True, start_input="unconfirmed")
    if click(1834, 1117, isolated=display, expires=deadline) is not True:
        return False
    proof["start_input"] = "sent"
    return True
