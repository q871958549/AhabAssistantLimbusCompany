"""Battle-local evidence. No coordinates persist without a matched portrait."""
from __future__ import annotations

import re


def wave_care(floor: int, wave: str, turn: str, hp: list[int | None], threshold: int, bad: int,
              *, noir: bool = False) -> tuple[int, bool]:
    """F15 lost most of the roster within two turns after reaching wave two at 51 HP."""
    raw = re.fullmatch(r"([1-9])/([1-9])", wave or "")
    valid = [h for h in hp if type(h) is int and h > 0]
    if floor != 15 or not raw or not re.fullmatch(r"[1-9][0-9]{0,2}", turn or "") or len(valid) < 2:
        return threshold, False
    at, total = map(int, raw.groups())
    # The two-wave encounter can change waves by TURN 8. Seek a group
    # heal before that transition, without treating missing HP as damage.
    early = noir and total == 2 and at == 1 and int(turn) >= 6 and len(valid) >= 4 and min(valid) <= 115
    if total < 2 or at > total or (at < total and int(turn) < 10 and not early):
        return threshold, False
    # First wave T14: 114, T15: 53. Look for help before another 60 HP drop.
    limit = 190 if at == total and bad >= 2 else 145
    # Both clashes were hopeless at 193 and 200 HP on the last six-person board.
    # Only expand the search threshold. Preserve the emergency cooldown and actual E.G.O checks.
    if (noir and at == total == 2 and bad >= 2 and len(valid) >= 4
            and min(valid) > 190 and sum(h <= 210 for h in valid) >= 2):
        limit = 210
    if min(valid) > limit:
        return threshold, False
    return max(threshold, limit), bad >= 2 and (min(valid) <= 70 or sum(h <= 115 for h in valid) >= 2)


def repeat_threat(prior: dict | None, current: dict, cols: list[dict], inactive: set[float],
                  threshold: int) -> int | None:
    """A second hopeless forecast after a large net loss may warrant earlier support."""
    if (not prior or current.get("bad") != 1 or current.get("hopeless") != 1 or len(cols) != 7
            or any(not c.get("is_portrait") or c.get("owner_portrait_cx") != c.get("cx") for c in cols)):
        return None
    wave, total, turn = current["marker"]
    if total < 2 or (wave < total and turn < 10):
        return None
    old, new = checked_health(prior), checked_health(current)
    if (not old or not new or len(old) != 7 or len(new) != 7
            or any(type(v) is not int or not 1 <= v <= 500 for v in old + new)):
        return None
    for pair in prior.get("hopeless_hp", []):
        i, j = pair["slot"] - 1, pair["next_slot"] - 1
        if not (0 <= i < 7 and 0 <= j < 7) or cols[j]["verdict"] != "绝对劣势" or cols[j]["cx"] in inactive:
            continue
        before, after = old[i], new[j]
        # Between the existing 145 single-patient and 190 multi-threat thresholds,
        # another loss of this size would reach the 80 HP emergency guard range.
        if (before == pair["before"] and after == pair["after"] == min(new)
                and max(threshold, 145) < after <= 190 and after - (before - after) <= 80):
            return after
    return None


class HealWheels:
    """Track two wheel types by matched portrait within one wave. Never cache a click."""

    def __init__(self) -> None:
        self.wave = ""
        self.conditional: set[float] = set()
        self.personal: set[float] = set()

    def move(self, wave: str, moved: dict[float, float]) -> None:
        if not wave or wave != self.wave or len(set(moved.values())) != len(moved):
            moved = {}
        self.conditional = {moved[x] for x in self.conditional if x in moved}
        self.personal = {moved[x] for x in self.personal if x in moved}
        self.wave = wave

    def see(self, x: float, diag: dict) -> None:
        from module.expert.battle_receipts import personal_lantern

        self.conditional.discard(x)
        self.personal.discard(x)
        if not self.wave or diag.get("wheel_open") is not True or diag.get("target_x") is not None:
            return
        names = diag.get("wheel_txts")
        if not isinstance(names, list) or not all(isinstance(title, str) for title in names):
            return
        titles = set(names)
        # Both users of Scissors require a conditional trigger. A conflicting title
        # must preserve the direct search, including both versions of Lantern.
        if (titles & {"我出剪刀，你呢？", "我出剪刀，你呢?"}
                and not titles.intersection({"液囊", "水袋", "执行", "荆棘花园", "提灯", "表象放射器", "障眼把戏"})):
            self.conditional.add(x)
        elif personal_lantern(names):
            self.personal.add(x)

    def fallback(self, candidates: list[float], hp: dict[float, int | None], threshold: int,
                 losing: set[float], injured: float | None) -> float | None:
        if len(self.personal) != 1 or injured is None:
            return None
        owner = next(iter(self.personal))
        health = hp.get(owner)
        # W3 T24: Gregor at 145, a different ally at 62. Preserve that ally's
        # fallback and do not turn the 190 HP party threshold into a personal one.
        if (owner in candidates and owner != injured and owner not in losing
                and type(health) is int and 0 < health <= min(145, threshold)):
            return owner
        return None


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
                or ("guard_result" in card and (card["guard_result"] != "removed"
                                                or card.get("defense_requested") is not True))
                or card.get("badge_gone") is not True):
            return
        self.losses.setdefault(x, {}).setdefault(name, set()).add(turn)

    def avoid(self, x: float) -> tuple[str, ...]:
        return tuple(k for k, turns in self.losses.get(x, {}).items() if len(turns) >= 2)


def front_health(cols, states, visible):
    """Count portraits only when the independent bar read agrees. Preserve unknown HP in place."""
    if type(visible) is not int or not 1 <= visible <= 7 or len(cols) != len(states):
        return None
    hp = [s.get("hp") for c, s in zip(cols, states) if c.get("is_portrait")]
    if len(hp) != visible:
        return None
    return [n if type(n) is int and 0 < n <= 9999 else None for n in hp]


def checked_health(row):
    hp, count = row.get("front_hp"), row.get("fielded")
    if (type(count) is int and 1 <= count <= 7 and isinstance(hp, list) and len(hp) == count
            and all(n is None or (type(n) is int and 0 < n <= 9999) for n in hp)):
        return list(hp)
    return None


def _closing_bars(rows, wave, total, turn):
    """Use the same attempt and the same turns near the previous loss, never a skill count."""
    bars = {}
    if not isinstance(rows, (list, tuple)):
        return bars
    for row in rows:
        if not isinstance(row, dict) or type(row.get("attempt")) is not int or row["attempt"] != 0:
            continue
        key = row.get("marker")
        if (not isinstance(key, (list, tuple)) or len(key) != 3 or not all(type(i) is int for i in key)
                or tuple(key[:2]) != (wave, total) or not max(1, turn - 2) <= key[2] <= turn):
            continue
        hp = checked_health(row)
        if (key[2] in bars or not hp or not any(hp) or row.get("departed") is not True
                or type(row.get("slots")) is not int or not len(hp) <= row["slots"] <= 12):
            return {}
        bars[key[2]] = len(hp)
    return bars


def retry_progress(history: list, marker: tuple | None, prior_rows=(), current_rows=()) -> bool:
    """Keep the first retry. Beyond that, a longer attempt alone does not justify repeating it."""
    if not history:
        return True
    if (len(history) >= 3 or any(not isinstance(m, (tuple, list)) or len(m) != 3
                                or not all(type(v) is int and 1 <= v <= 999 for v in m)
                                or not m[0] <= m[1] <= 9 for m in [marker, *history])
            or any(old[1] != marker[1] for old in history)):
        return False
    furthest = max((m[0], m[2]) for m in history)
    if marker[0] != furthest[0]:
        return marker[0] > furthest[0]
    if len(history) != 1 or marker[2] <= furthest[1]:
        return False
    prior = _closing_bars(prior_rows, *history[0])
    current = _closing_bars(current_rows, *history[0])
    improved = {turn for turn in prior.keys() & current.keys() if current[turn] > prior[turn]}
    return any(turn - 1 in improved for turn in improved)
