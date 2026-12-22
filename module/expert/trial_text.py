"""Complete clipped high-floor trial rows from two matching local game tables."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

_HEADER = re.compile(r"(?m)^追加的苦难\n敌方等级增加\n\+[12]\n([^\n]+)\n")
_FOOTER = re.compile(r"(?:\n(?:拒绝饰品|选择|[0oO]{5,}))+\Z")
# Verified on F11 cards where three narrow strokes are read as 川. Only
# consider these spellings when the entire visible description also agrees.
_ROMAN = {"XIII": {"XI川", "XI川I", "X川I"}, "VIII": {"V川", "V川l"}, "XI": {"×I"}}


# Two photographed exceptions. VI is itself a valid rank, so do not map it
# across names, floors, or cards with different visible effect lines.
_CLIPPED_TITLES = {
    ("MD6107", "基础威力增强VII", "基础威力增强V川I"): "拼点威力+1，基础威力+2，攻击等级+2，防御等级+2，体力上限",
    ("MD6116", "最终威力增强VIII", "最终威力增强VI"): "加算硬币威力+1，减算硬币威力-1，最终威力+2，攻击等级+2，防御等级",
}


def enemy_level(text: str) -> int | None:
    """Read the enemy level line only. Offense level and gift descriptions are distinct."""
    if (not isinstance(text, str) or text.count("追加的苦") != 1 or text.count("敌方等级增加") != 1):
        return None
    match = re.search(r"(?m)^追加的苦难\n敌方等级增加\n\+([12])$", text)
    return int(match[1]) if match else None


def level_total(rows: list[dict]) -> int | None:
    """Only an entire fourteen-floor history can qualify a final offer."""
    pairs = {}
    for row in rows:
        f = row.get("floor")
        if type(f) is not int or not 1 <= f <= 15 or f in pairs:
            return None
        if f == 15:
            continue
        levels = row.get("enemy_levels")
        if (not isinstance(levels, list) or len(levels) != 2
                or not all(type(n) is int and n in (1, 2) for n in levels)):
            return None
        pairs[f] = sum(levels)
    return sum(pairs.values()) if len(pairs) == 14 else None


def clipped_header_index(choices: list[dict]) -> int | None:
    """Only restore the single missing 难 beside three complete trial headers."""
    if len(choices) != 4:
        return None
    missing = None
    for index, choice in enumerate(choices):
        text = choice.get("trial_text") or ""
        if text.count("追加的苦") != 1:
            return None
        if _HEADER.search(text):
            continue
        if missing is not None or not re.search(
            r"(?m)^追加的苦\n敌方等级增加\n\+[12]\n(?:锐利|强韧|最终威力增强)[IVX川]*\n"
            r"(?:攻击等级|防御等级|最终威力)\+[1-9]，体力上限\n?\+\d+(?:\.5)?%", text,
        ):
            return None
        missing = index
    return missing


class TrialMatch(NamedTuple):
    code: str
    text: str
    boss_hp_pct: int


@lru_cache(maxsize=4)
def _table(path: Path, stamp: int) -> dict[str, tuple[str, str]]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))["dataList"]
    result = {}
    for row in rows:
        code = row["id"]
        if not re.fullmatch(r"MD61[0-4][1-7]", code):
            continue
        if code in result or not isinstance(row["name"], str) or not isinstance(row["desc"], str):
            return {}
        result[code] = row["name"], row["desc"]
    return result


def _matches_title(title: str, actual: str) -> bool:
    if title == actual:
        return True
    rank = re.fullmatch(r"([^IVX]+)([IVX]+)", actual)
    return bool(rank and title.startswith(rank[1]) and title[len(rank[1]):] in _ROMAN.get(rank[2], ()))


def complete_trial(floor: int, text: str) -> TrialMatch | None:
    """Retain the visible prefix. Do not attribute a boss-only bonus to ordinary enemies."""
    if type(floor) is not int or not 10 <= floor <= 14 or text.count("追加的苦难") != 1:
        return None
    header = _HEADER.search(text)
    if not header:
        return None
    body = _FOOTER.sub("", text[header.end():].strip())
    visible = body.replace("\n", "")
    clipped = visible.endswith(("防御等级", "体力上限", "造成的伤", "造成的伤害", "头目遭", "头目遭遇"))
    if visible.count("，") < 2 or not (clipped or visible.endswith("%")):
        return None

    from module.expert.knowledge_sync import resolve_llc_dir

    try:
        root = resolve_llc_dir()
        paths = (root / "BattleKeywords_Mirror6.json", root / "Bufs_Mirror6.json")
        left, right = (_table(p, p.stat().st_mtime_ns) for p in paths)
    except (OSError, KeyError, TypeError, ValueError):
        return None
    candidates = []
    for code, (title, desc) in left.items():
        if (not code.startswith(f"MD6{floor}") or right.get(code) != (title, desc)
                or not (_matches_title(header[1], title)
                        or _CLIPPED_TITLES.get((code, title, header[1])) == visible)
                or not desc.startswith(visible)
                or (not clipped and desc != visible)):
            continue
        ordinary, sep, bonus = desc.partition("，头目遭遇战体力上限+")
        if not sep or not re.fullmatch(r"(30|40|50)%", bonus):
            continue
        # Keep the original line breaks in observed effects. Only append a
        # literal suffix from the matched definition, never a guessed tier.
        completed = re.split("，\n?头目遭", body, maxsplit=1)[0] + ordinary[len(visible):]
        if completed.replace("\n", "") == ordinary:
            candidates.append(TrialMatch(code, text[:header.end()] + completed, int(bonus[:-1])))
    return candidates[0] if len(candidates) == 1 else None


def pair_exposure(effects: list[list[dict]], ledger: dict, floor: int) -> list[list]:
    """Bound the extra risk of mutually amplifying bulk and damage, not a damage forecast."""
    from itertools import combinations

    def exposure(stats: dict) -> float:
        hp = max(0, stats.get("max_hp_pct", 0) + stats.get("boss_hp_pct", 0)) / 100
        damage = max(0, stats.get("damage_dealt_pct", 0)) / 100
        # Enemy mitigation is more expensive when long fights already cost several extra turns.
        reduction = min(.8, max(0, -stats.get("damage_taken_pct", 0) / 100))
        return hp * damage + (1 + hp) * (1 + damage) * reduction / (1 - reduction)

    prior = exposure(ledger)
    costs = []
    for i, j in combinations(range(len(effects)), 2):
        after = dict(ledger)
        for effect in effects[i] + effects[j]:
            key = effect.get("kind")
            if key in ("max_hp_pct", "damage_dealt_pct", "damage_taken_pct"):
                after[key] = after.get(key, 0) + (effect.get("value") or 0)
        # F2: opposite 7.5% modifiers together must outweigh a 1.7 point trinket lead.
        # Limit the swing to less than a base-power penalty. Score both picks as a pair.
        costs.append([i, j, max(0., exposure(after) - prior) * (18 + max(0, 15-floor))])

    # F9–14 Green Forest: clipping each pair erased every distinction. Remove
    # only common pressure first. Compress the spread only if it exceeds 12.
    high = max((row[2] for row in costs), default=0.)
    if high <= 12.:
        return costs
    shift = min(min(row[2] for row in costs), high - 12.)
    factor = min(1., 12. / (high - shift))
    return [[i, j, min(12., (value - shift) * factor)] for i, j, value in costs]
