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


class BattleObservations:
    """Observe existing high-floor frames. Nothing here authorizes input or extends the clock."""

    def __init__(self, rows, match_faces):
        self.rows = rows
        self.match_faces = match_faces
        self.last = None
        self.pending = None

    def start(self, marker, attempt, cols, states, faces):
        hp = {float(c["owner_portrait_cx"]): s["hp"] for c, s in zip(cols, states)
              if c.get("is_portrait") and type(s.get("hp")) is int and s["hp"] > 0}
        if self.pending:
            earlier, old_hp, portraits = self.pending
            self.pending = None
            prior = earlier["marker"]
            if (marker and attempt == earlier["attempt"] and marker[:2] == prior[:2]
                    and marker[2] == prior[2] + 1):
                moved = self.match_faces(portraits, faces) if portraits and faces else {}
                earlier["support"]["hp_pairs"] = [[old_hp[x], hp[y]] for x, y in moved.items()
                                                  if x in old_hp and y in hp]
        bad = {float(c["cx"]) for c in cols if c.get("verdict") in ("绝对劣势", "劣势")}
        row = dict(marker=marker, attempt=attempt, slots=len(cols), bad=len(bad),
                   hopeless=sum(c.get("verdict") == "绝对劣势" for c in cols))
        self.last = row, hp, faces, bad
        self.rows.append(row)
        return row

    def support(self, x, diag, healing):
        if self.last and diag.get("target_x") is not None:
            self.last[0]["support"] = dict(x=x, healing=healing, title=diag.get("selected_title"),
                                          loaded=diag.get("confirmed") is True)

    def finish(self, row, turn_log, departed, toggled):
        current, hp, faces, bad = self.last
        self.last = None
        if row is not current:
            return
        row["switched"] = len(bad.intersection(toggled))
        row["key"] = turn_log.get("submit_key_attempted") is True
        row["departed"] = row["key"] and departed is True
        support = row.get("support")
        if support:
            support["retained"] = turn_log.get("support_badge") is True
            if support.get("healing") and support.get("loaded") and turn_log.get("support_block"):
                support["block"] = turn_log["support_block"]
                if turn_log.get("heal_recheck"):
                    support["recheck"] = turn_log["heal_recheck"]
            if (row["marker"] and row["departed"] and support["loaded"] and support["retained"]
                    and (support["healing"] or support["title"] in ("液囊", "水袋"))):
                self.pending = (row, hp, faces)


def summarize_clashes(events):
    """Count one initial forecast per verified turn. A prediction is not an actual clash result."""
    counts = dict(boards=0, slots=0, bad=0, hopeless=0, switched=0, ego_rechecks=0, ego_favorable=0,
                  support_targeted=0, support_loaded=0, support_departed=0, hp_pairs=0, higher_hp=0)
    for event in events:
        if type(event.get("floor")) is not int or not 11 <= event["floor"] <= 15:
            continue
        seen = set()
        for row in event.get("clash_observations") or []:
            marker = row.get("marker")
            if marker and (key := (row["attempt"], *marker)) not in seen:
                seen.add(key)
                counts["boards"] += 1
                for field in ("slots", "bad", "hopeless", "switched"):
                    counts[field] += row.get(field, 0)
                patients = row.get("staggered_hp")
                if isinstance(patients, list) and 1 <= len(patients) <= 7:
                    critical = sum(type(v) is int and 1 <= v <= 80 for v in patients)
                    counts["staggered"] = counts.get("staggered", 0) + len(patients)
                    counts["staggered_critical"] = counts.get("staggered_critical", 0) + critical
                    recovered = row.get("staggered_recovered")
                    valid = type(recovered) is int and 0 <= recovered <= critical
                    counts["staggered_recovered"] = counts.get("staggered_recovered", 0) + (recovered if valid else 0)
                for forecast in row.get("ego_rechecks", []):
                    counts["ego_rechecks"] += forecast in ("劣势", "绝对劣势", "favorable")
                    counts["ego_favorable"] += forecast == "favorable"
                if event["floor"] in (14, 15):
                    for card in row.get("clash_cards") or []:
                        if not isinstance(card, dict) or card.get("loaded") is not True:
                            continue
                        if event["floor"] == 15 and type(card.get("kept_link")) is bool:
                            kept = card["kept_link"]
                            left = (kept and card.get("recheck") == "favorable"
                                    and card.get("defense_requested") is False and not card.get("alternative_loaded")
                                    and row.get("key") is True and row.get("departed") is True)
                            counts["link_checks"] = counts.get("link_checks", 0) + 1
                            counts["links_kept"] = counts.get("links_kept", 0) + kept
                            counts["kept_departed"] = counts.get("kept_departed", 0) + left
                        if card.get("initially_unreadable") is not True:
                            continue
                        label = card.get("recovered_forecast")
                        counts["initially_unreadable"] = counts.get("initially_unreadable", 0) + 1
                        readable = label in ("劣势", "绝对劣势", "favorable")
                        counts["restored_labels"] = counts.get("restored_labels", 0) + readable
                        counts["restored_favorable"] = counts.get("restored_favorable", 0) + (label == "favorable")
            # Receipts count distinct card selections, not deduplicated boards.
            if support := row.get("support"):
                counts["support_targeted"] += 1
                if support["loaded"]:
                    counts["support_loaded"] += 1
                    if (event["floor"] == 15 and marker and support.get("healing") is True and support.get("block")):
                        counts["heal_blocked"] = counts.get("heal_blocked", 0) + 1
                        chain = support["block"] == "chain"
                        counts["heal_chain_blocked"] = counts.get("heal_chain_blocked", 0) + chain
                        kept = (support.get("recheck") == "ready" and support.get("retained") is True
                                and row.get("departed") is True)
                        counts["heal_recovered"] = counts.get("heal_recovered", 0) + kept
                    if support.get("retained") and row.get("departed"):
                        counts["support_departed"] += 1
                        for before, after in support.get("hp_pairs", []):
                            counts["hp_pairs"] += 1
                            counts["higher_hp"] += after > before
    return counts if counts["boards"] or counts["support_targeted"] else {}
