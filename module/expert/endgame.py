"""Battle-local evidence. No coordinates persist without a matched portrait."""
from __future__ import annotations

import re


def wave_care(floor: int, wave: str, turn: str, hp: list[int | None], threshold: int, bad: int) -> tuple[int, bool]:
    """F15 lost most of the roster within two turns after reaching wave two at 51 HP."""
    raw = re.fullmatch(r"([1-9])/([1-9])", wave or "")
    valid = [h for h in hp if type(h) is int and h > 0]
    if floor != 15 or not raw or not re.fullmatch(r"[1-9][0-9]{0,2}", turn or "") or len(valid) < 2:
        return threshold, False
    at, total = map(int, raw.groups())
    if total < 2 or at > total or (at < total and int(turn) < 10):
        return threshold, False
    # First wave T14: 114, T15: 53. Look for help before another 60 HP drop.
    limit = 190 if at == total and bad >= 2 else 145
    if min(valid) > limit:
        return threshold, False
    return max(threshold, limit), bad >= 2 and (min(valid) <= 70 or sum(h <= 115 for h in valid) >= 2)


class ClashMemory:
    """Remember only verified failures on different turns of the same wave and owner."""

    def __init__(self) -> None:
        self.wave = ""
        self.losses: dict[float, dict[str, set[str]]] = {}

    def move(self, wave: str, moved: dict[float, float]) -> None:
        self.losses = {moved[x]: d for x, d in self.losses.items() if wave and wave == self.wave and x in moved}
        self.wave = wave

    def observe(self, x: float, turn: str, card: dict) -> None:
        name = card.get("title")
        if (not self.wave or not turn or not name or card.get("loaded") is not True
                or card.get("alternative_loaded") or card.get("recheck") != "绝对劣势"
                or card.get("badge_gone") is not True):
            return
        self.losses.setdefault(x, {}).setdefault(name, set()).add(turn)

    def avoid(self, x: float) -> tuple[str, ...]:
        return tuple(k for k, turns in self.losses.get(x, {}).items() if len(turns) >= 2)


def retry_progress(history: list, marker: tuple | None) -> bool:
    """One normal retry. After a handoff require deeper progress, then a new wave at most once."""
    if not history:
        return True
    if not marker or len(history) >= 3 or any(old[1] != marker[1] for old in history):
        return False
    furthest = max((m[0], m[2]) for m in history)
    return marker[0] > furthest[0] or (len(history) == 1 and (marker[0], marker[2]) > furthest)
