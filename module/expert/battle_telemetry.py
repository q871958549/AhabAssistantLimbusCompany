"""Read one battle per dispatch while retaining the controller and subsequent map evidence."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from datetime import datetime


def _same_battle(primary: dict, post: dict) -> bool:
    if post.get("source") != "extreme_battle_post":
        return False
    if primary.get("battle_id") or post.get("battle_id"):
        return primary.get("battle_id") == post.get("battle_id")
    # Older files have no IDs. Only pair adjacent, compatible records within
    # the elapsed time of this fight, allowing for the final map read.
    if post.get("used_extreme_battle") is not True or not primary.get("floor"):
        return False
    if any(primary.get(k) != post.get(k) for k in ("floor", "pack", "archetype")):
        return False
    try:
        gap = datetime.fromisoformat(post["ts"]) - datetime.fromisoformat(primary["ts"])
        elapsed = float(post["elapsed_sec"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    return elapsed >= 0 and 0 <= gap.total_seconds() <= elapsed + 5


def merge_battle(primary: dict, post: dict) -> dict:
    """Map OCR adds timing and roster evidence. It cannot overturn an explicit result."""
    result = {**primary, **post, "source": "extreme_battle"}
    result["outcome"] = primary.get("outcome") or "unknown"
    # Older primary records used 1 as a defeat alarm, not a measured casualty.
    if post.get("pre_alive") is None or post.get("post_alive") is None:
        result["casualties"] = None
    return result


def iter_battles(lines: Iterable[str]) -> Iterator[dict]:
    """Keep unmatched records, including a final controller result interrupted before OCR."""
    pending = None
    for line in lines:
        try:
            record = json.loads(line)
        except (ValueError, TypeError):
            record = None
        if pending is not None:
            if isinstance(record, dict) and _same_battle(pending, record):
                yield merge_battle(pending, record)
                pending = None
                continue
            yield pending
            pending = None
        if not isinstance(record, dict):
            continue
        if record.get("source") == "extreme_battle":
            pending = record
        else:
            # Old standard battles inferred victory from zero losses even
            # when the map was hidden. Preserve explicit controller results.
            if (record.get("source") == "legacy_battle" and record.get("casualties") == 0
                    and any(k in record and record[k] is None for k in ("pre_alive", "post_alive"))):
                record["casualties"] = None
                if record.get("outcome") == "victory":
                    record["outcome"] = "unknown"
            yield record
    if pending is not None:
        yield pending
