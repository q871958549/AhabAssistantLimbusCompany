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
