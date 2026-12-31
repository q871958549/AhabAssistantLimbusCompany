"""Identify the red 活体材料 battle tooltip. All locations refer to a 2560×1440 frame."""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np


# The full-height tooltip shows the beginning of the next entry just above OK.
# Grayscale samples were 186–189 at each side of the button and 8 at the title edges.
def quick(frame: Any) -> bool:
    if getattr(frame, "size", None) != (2560, 1440) or not callable(getattr(frame, "crop", None)):
        return False
    for x, y, low, high in ((1082, 969, 162, 237), (1400, 969, 162, 237), (1049, 219, 0, 30), (1480, 219, 0, 30)):
        a = np.asarray(frame.crop((x, y, x + 35, y + 39)).convert("L"))
        if not low <= a.mean() <= high or a.std() > 17:
            return False
    return True


def layout(frame: np.ndarray | None) -> bool:
    if not isinstance(frame, np.ndarray) or frame.shape != (1440, 2560, 3) or frame.dtype != np.uint8:
        return False
    if int(frame[977, 1089, 2]) < 150 or int(frame[977, 1411, 2]) < 150:
        return False
    for x in (1082, 1400):
        field = cv2.cvtColor(frame[969:1012, x : x + 70], cv2.COLOR_BGR2HSV)
        if (cv2.inRange(field, (8, 38, 169), (31, 121, 255)) > 0).mean() < 0.93:
            return False
    # Red emblem and cyan consumption line cover 31–33% and 23–25% respectively.
    icon = cv2.cvtColor(frame[468:566, 841:934], cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(icon)
    cyan = cv2.cvtColor(frame[724:773, 938:1210], cv2.COLOR_BGR2HSV)
    return bool(
        0.22 < (((h < 10) | (h > 160)) & (s > 125) & (v > 115)).mean() < 0.55
        and 0.14 < (cv2.inRange(cyan, (79, 135, 100), (107, 255, 255)) > 0).mean() < 0.45
    )


def button(tokens: list[str], centers: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Require exact labels inside the known sheet crop, including all text above OK."""
    expected = [
        ("状态效果", 521, 75),
        ("活体材料", 264, 314),
        ("强度", 732, 318),
        (r"(?:[1-9]|1[0-9]|20)?层数(?:[1-9]|1[0-9]|20)?", 852, 318),
        ("-?最大层数：20", 292, 372),
        ("-?特殊充能", 258, 415),
        ("-?本效果强度与层数的增减同样受普通充能影响", 492, 457),
        ("-?回合结束时，本效果的层数减少1层", 422, 498),
        (r"累计消耗层数：[0-9]{1,3}", 302, 582),
        ("铁处女", 244, 749),
        ("确认", 555, 820),
    ]
    if len(tokens) != len(expected) or len(tokens) != len(centers):
        return None
    for text, (cx, cy), (pattern, x, y) in zip(tokens, centers, expected):
        if not re.fullmatch(pattern, text) or abs(cx - x) > 22 or abs(cy - y) > 12:
            return None
    return centers[-1][0] + 760, centers[-1][1] + 170
