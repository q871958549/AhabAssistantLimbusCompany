"""Reconcile historical wrapped modifiers against confirmed consecutive trial ledgers."""
from __future__ import annotations

import re
from collections import Counter
from itertools import combinations
from pathlib import Path

from scripts.ops.mirror_state import read_json

RECORDINGS = Path(__file__).resolve().parents[2] / "recordings"
_SPLIT = re.compile(r"(基础威力\n|防御\n等级)(\+\d+)(?=，|$)")


def _delta(engine, board, after):
    before = board["request"]["ledger"]
    delta = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}
    choices = board["request"]["choices"]
    catalog = board["catalog_matches"]
    if len(choices) != 4 or len(catalog) != 4 or board["pick_count"] != 2:
        return None
    rows = []
    for card, match in zip(choices, catalog):
        text = card["trial_text"].split("追加的苦难")[-1]
        current = Counter(boss_hp_pct=match["boss_hp_pct"])
        missed = Counter()
        for effect in engine.parse_trial_effects(text):
            current[effect["kind"]] += effect["value"]
        for label, value in _SPLIT.findall(text):
            missed["base_power" if label.startswith("基础") else "defense_level"] += int(value)
        rows.append((current, missed))
    # Require a unique pair that reproduces every old statistic. Never
    # infer a selection from recommendations or patch an already correct pair.
    matches = []
    for (a, ma), (b, mb) in combinations(rows, 2):
        if a + b == delta:
            return Counter()
        if a + b - ma - mb == delta:
            matches.append(ma + mb)
    return matches[0] if len(matches) == 1 else None


def reconcile_wrapped(engine, started, stopped, ledger):
    """Only a complete chain of high-floor readings ending at this exact snapshot qualifies."""
    if engine is None or not ledger.get("boss_hp_pct"):
        return ledger
    try:
        batches = []
        for session in RECORDINGS.glob("session_*"):
            if session.is_symlink():
                continue
            files = sorted(f for f in session.glob("*_mirror_trial_f1[0-4].json")
                           if not f.is_symlink() and started <= f.stat().st_mtime <= stopped)
            if files:
                batches.append(files)
        files, = batches
        boards = [read_json(f)["metadata"] for f in files]
        corrections = Counter()
        expected = boards[0]["request"]["ledger"]
        for i, board in enumerate(boards):
            if board["request"]["ledger"] != expected:
                return ledger
            if "catalog_matches" not in board:
                continue
            following = boards[i + 1]["request"]["ledger"]
            expected = following
            missed = _delta(engine, board, following)
            if missed is None:
                return ledger
            corrections.update(missed)
        if boards[-1]["request"]["ledger"] == ledger and corrections:
            return {k: v + corrections[k] for k, v in ledger.items()}
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError, OSError):
        pass
    return ledger


def verified_levels(engine, boards: list[dict], final: dict) -> int | None:
    """Only accept one pair per floor matching all signed changes. Ignore the proposed ranking."""
    from module.expert.trial_text import enemy_level

    if len(boards) != 14 or any(boards[0]["request"]["ledger"].values()):
        return None
    total = 0
    for floor, board in enumerate(boards, 1):
        req = board["request"]
        choices = req["choices"]
        if (board["pick_count"] != 2 or req["floor"] != floor or req["archetype"] != "charge"
                or req["secondary_archetype"] != "tremor" or req.get("hollow_farm") is not False
                or [c["index"] for c in choices] != list(range(4))):
            return None
        before = req["ledger"]
        after = boards[floor]["request"]["ledger"] if floor < 14 else final
        if (not before.keys() <= after.keys() or any(type(v) not in (int, float)
                                                    for v in (*before.values(), *after.values()))):
            return None
        delta = Counter({k: v - before.get(k, 0) for k, v in after.items()})
        cards = []
        catalogue = board.get("catalog_matches")
        if catalogue is not None and len(catalogue) != 4:
            return None
        for idx, card in enumerate(choices):
            text = card["trial_text"]
            number = enemy_level(text)
            effects = Counter()
            if number is None:
                return None
            for effect in engine.parse_trial_effects(text):
                effects[effect["kind"]] += effect["value"]
            if not effects:
                return None
            if catalogue:
                bonus = catalogue[idx]["boss_hp_pct"]
                if type(bonus) is not int or bonus not in (30, 40, 50) or floor < 10:
                    return None
                effects["boss_hp_pct"] = bonus
            cards.append((number, effects))
        matches = []
        for (a, first), (b, second) in combinations(cards, 2):
            # Addition of Counters drops negative damage-taken modifiers.
            combined = first.copy()
            combined.update(second)
            if combined == delta:
                matches.append(a + b)
        if len(matches) != 1:
            return None
        total += matches[0]
    return total


def final_enemy_level(run: Path, summary: dict, rows: list[dict]) -> int | None:
    """Read complete confirmations or recheck an older uninterrupted climb to the F15 pack."""
    from module.expert import ExpertEngine
    from module.expert.trial_text import level_total
    from scripts.ops.mirror_decisions import compact_decisions
    from scripts.ops.mirror_pack_cutoff import review_handoff

    if summary.get("start_floor") == 15:
        source = summary.get("advisor_source")
        if not isinstance(source, str) or not re.fullmatch(r"run_\d{8}_\d{6}", source):
            return None
        origin = run.parent / source
        if not review_handoff(run, summary, origin):
            return None
        saved = read_json(origin / "cycle_summary.json")
        if saved.get("trial_ledger") != summary.get("trial_ledger"):
            return None
        run, summary, rows = origin, saved, compact_decisions(origin, all_floors=True)
    if any("enemy_levels" in row for row in rows):
        return level_total(rows)
    if (summary.get("start_floor") != 0 or summary.get("opening_cost") != 930 or summary.get("recovery")
            or summary.get("trial_sources") or summary.get("advisor_source")):
        return None
    beat = read_json(run / "last_progress.json")
    start, stop = beat["started_at"], beat["last_progress_at"]
    batches = []
    for directory in RECORDINGS.glob("session_*"):
        if directory.is_symlink():
            continue
        paths = sorted(f for f in directory.glob("*_mirror_trial_f*.json") if not f.is_symlink()
                       and start <= f.stat().st_mtime <= stop)
        if paths:
            batches.append(paths)
    if len(batches) != 1:
        return None
    pages = []
    for path in batches[0]:
        entry = read_json(path)
        board = entry["metadata"]
        if board.get("pick_count") == 2:
            if entry["stage"] != f"mirror_trial_f{board['request']['floor']}":
                return None
            pages.append(board)
    return verified_levels(ExpertEngine(), pages, summary["trial_ledger"])
