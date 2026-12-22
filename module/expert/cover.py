"""Bounded F15 cover via the live clash panel. No synthetic speeds or inferred targets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Cover:
    patient: tuple[int, int]
    source: tuple[int, int]


def cover_candidate(cols: list[dict], states: list[dict], blocked: set[float]) -> Cover | None:
    """Only nominate a portrait. The unopposed ribbon and enemy still need independent checks."""
    if len(cols) != len(states) or not 3 <= len(cols) <= 7 or any(not c.get("is_portrait") for c in cols):
        return None
    hurt, ready = [], []
    for col, state in zip(cols, states):
        x, hp, sp, row = col["cx"], state.get("hp"), state.get("sp"), state.get("active_row")
        if (x in blocked or col.get("owner_portrait_cx") != x or type(hp) is not int or not 0 < hp <= 999
                or row not in (0, 1)):
            continue
        point = round(x), (1145, 1025)[row]
        if col.get("verdict") == "绝对劣势" and hp <= 145:
            hurt.append((hp, point))
        if col.get("verdict") == "favorable" and hp > 190 and type(sp) is int and 0 < sp <= 45:
            ready.append((hp, point))
    if not hurt or not ready:
        return None
    return Cover(min(hurt)[1], max(ready)[1])


def try_cover(offer: Cover, before: object, targets: list[tuple[int, int]], *, capture: Callable,
              same_board: Callable, move: Callable, identify: Callable, drag: Callable,
              dominant: Callable) -> str:
    """Inspect at most three target slots. An ambiguous enemy, turn or donor cancels the probe."""
    if not 1 <= len(targets) <= 3 or not same_board(before):
        return "unverified_board"
    last = before

    def fresh() -> object | None:
        nonlocal last
        frame = capture()
        if frame is None or frame is last or not same_board(frame):
            return None
        last = frame
        return frame

    def hover(point: tuple[int, int]) -> str | None:
        move(point)
        sample = fresh()
        if sample is not None:
            return identify(sample, point)
        return None

    if hover(offer.source) != "单方面攻击":
        return "no_spare"
    foe = hover(offer.patient)
    if not foe or foe == "单方面攻击":
        return "no_patient"
    hits = []
    for target in targets:
        found = hover(target)
        if not found:
            return "unreadable_target"
        if found == foe:
            hits.append(target)
    if len(hits) != 1:
        return "ambiguous"
    if hover(offer.patient) != foe:
        return "changed"

    def verify() -> bool:
        for _ in range(2):
            current = fresh()
            if current is None or not dominant(current, foe):
                return False
        return True

    def check() -> bool:
        return hover(offer.source) == "单方面攻击"

    return "released" if drag(offer.source, hits[0], check, verify) else "no_advantage"


def preview_id(frame, read: Callable, *, required: str) -> str | None:
    """Use the right-hand skill panel. Never link a slot from a colour or inferred speed."""
    import re

    if getattr(frame, "shape", ()) != (1440, 2560, 3):
        return None
    label = read(frame[:82, 1148:1410]).strip()
    if label != required:
        return None
    panels = read(frame[:207, 460:2100])
    if (panels.count("技能效果") != 2 or required not in panels
            or any(k in panels for k in ("取消", "放弃", "确认", "单方面攻击"))):
        return None
    title = re.sub(r"\s+", "", read(frame[:200, 1420:2370]))
    return title if "技能效果" in title and len(re.findall("[一-鿿]", title)) >= 9 else None
