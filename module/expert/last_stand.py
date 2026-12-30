"""Pure evidence for an exhausted chain battle. Never infer deaths from missing slots."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Collapse:
    marker: tuple[int, int, int]
    hp: int
    enemy: str
    actions: int


@dataclass(frozen=True)
class DeploymentWipe:
    """The battle ended in defeat. The reserve count is not a combat roster reading."""
    marker: tuple[int, int, int]
    reserves: int


class HopelessSettle(Exception):
    """ExtremeBattle has verified an unwinnable selection. Stop dispatching combat inputs."""

    def __init__(self, floor, evidence):
        self.floor = floor
        self.evidence = evidence
        if isinstance(evidence, DeploymentWipe):
            super().__init__(f"F{floor} deployment defeated, {evidence.reserves} reserves after {evidence.marker}")
        else:
            super().__init__(f"F{floor} last survivor, {evidence.enemy} HP={evidence.hp} at {evidence.marker}")


def deaths(frame):
    if not isinstance(frame, np.ndarray) or frame.shape != (1440, 2560, 3) or frame.dtype != np.uint8:
        return False
    # All eleven red defeat emblems, not the number of highlighted skill cards.
    strip = frame[368:1028, 29:91]
    blue, green, red = strip.reshape(11, 60, 62, 3).transpose(3, 0, 1, 2)
    ink = (red > 110) & (green < 60) & (blue < 60)
    counts = ink.sum(axis=(1, 2))
    return bool(np.all((counts >= 150) & (counts <= 1900)))


def evidence(floor, frame, items, bar):
    """Require a labelled final wave, a complete deployment bar and a six-digit enemy HP bar."""
    if not 11 <= floor <= 15 or not bar or bar[0] != 1 or not 1 <= bar[1] <= 7 or not deaths(frame):
        return None
    words = [str(t["text"]).replace(" ", "") for t in items]
    if any(k in "".join(words) for k in ("确定", "确认", "取消", "放弃", "是否", "侵蚀", "更多信息",
                                         "战斗胜利", "领取", "观察等级", "设置", "继续游戏", "购买")):
        return None
    header = [t for t in items if 0 <= t["cx"] < 215 and 38 <= t["cy"] <= 186]
    if (len(header) != 4 or header[0]["text"] != "WAVE" or header[2]["text"] != "TURN"
            or not all(.9 <= t["score"] <= 1 for t in header)
            or not re.fullmatch(r"([1-9])/\1", header[1]["text"])
            or not re.fullmatch(r"[1-9]\d{0,2}", header[3]["text"])):
        return None
    wave, turn = int(header[1]["text"][0]), int(header[3]["text"])
    if turn < 2:
        return None
    buttons = [t for t in items if t["text"] in ("胜率", "伤害")]
    if (len(buttons) != 2 or {t["text"] for t in buttons} != {"胜率", "伤害"}
            or abs(buttons[0]["cx"] - buttons[1]["cx"]) > 15
            or not all(t["score"] >= .90 and 1430 <= t["cx"] <= 2250
                       and abs(t["cy"] - (1090 if t["text"] == "胜率" else 1170)) < 28 for t in buttons)):
        return None
    numbers = [t for t in items if 1310 <= t["cx"] <= 2370 and 360 <= t["cy"] <= 971
               and re.fullmatch(r"[1-9]\d{5}", t["text"])]
    if len(numbers) != 1 or numbers[0]["score"] < .97:
        return None
    hp = numbers[0]
    x, y = hp["cx"], hp["cy"]
    names = [t for t in items if 15 <= t["cx"] - x <= 150 and 18 <= t["cy"] - y <= 45
             and re.fullmatch(r"[一-鿿·]{4,24}", t["text"]) and t["score"] >= .95]
    # The HP text sits at the left edge of a long red bar, directly above its title.
    band = frame[y-3:y+12, x+30:x+180]
    b, g, r = band.astype(np.int16).transpose(2, 0, 1)
    red = (r > 55) & (r > g+35) & (r > b+35)
    if len(names) != 1 or (red.sum(axis=1) >= 100).sum() < 5:
        return None
    return Collapse((wave, wave, turn), int(hp["text"]), names[0]["text"], bar[1])
