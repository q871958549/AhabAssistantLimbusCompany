"""Recognize a submitted E.G.O in progress, never infer playback from an open wheel."""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache

import cv2
import numpy as np


def submitted_titles(row, turn_log):
    """A re-assignment can lose the card. A failed or unverified submit grants nothing."""
    if (not row or row.get("key") is not True or row.get("departed") is not True
            or not row.get("marker") or turn_log.get("retry_assignment") or turn_log.get("wheel_hold")):
        return set()
    slots = set(turn_log.get("ego_equipped") or ())
    titles = set()
    support = row.get("support") or {}
    if support.get("retained") and support.get("loaded") and support.get("x") in slots:
        titles.add(support.get("title"))
    for card in row.get("clash_cards", ()):
        if (card.get("loaded") is True and card.get("x") in slots and not card.get("defense_requested")
                and not card.get("alternative") and not card.get("preview_block")):
            titles.add(card.get("title"))
    return {s for s in titles if isinstance(s, str) and 2 <= len(s) <= 40}


def reassigned_titles(row, rebuilt, attempt):
    """Candidates for caption recognition only. A rebuilt chain cannot confirm a cast."""
    marker = row.get("marker") if row else None
    tries = row.get("reassignments") if row else None
    if (not marker or len(marker) != 3 or not tries or row.get("attempt") != attempt
            or row.get("departed") is not False or rebuilt.get("retry_assignment") is not True
            or rebuilt.get("submit_key_attempted") is not True or rebuilt.get("submit_departed") is not True
            or rebuilt.get("wheel_hold") or rebuilt.get("wave") != f"{marker[0]}/{marker[1]}"
            or rebuilt.get("game_turn") != str(marker[2]) or tries[-1] != {"key": True, "departed": True}):
        return set()
    return {c["title"] for c in row.get("clash_cards", ()) if c.get("loaded") is True
            and not c.get("defense_requested") and not c.get("alternative") and not c.get("preview_block")
            and isinstance(c.get("title"), str) and 2 <= len(c["title"]) <= 40}


def normalized(text):
    return re.sub(r"[\s，。？！、.?!…~·\-]", "", text)


@lru_cache(maxsize=1)
def _captions():
    """Use only the installed locale's player awakening lines and exact titles."""
    from module.expert.game_kb import resolve_lang_dir

    def entries(path):
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig")).get("dataList")
        except (OSError, ValueError, AttributeError):
            return []
        return [v for v in data if isinstance(v, dict)] if isinstance(data, list) else []

    try:
        root = resolve_lang_dir()
    except (FileNotFoundError, RuntimeError):
        return {}
    heroes = {str(v["id"]): v["name"] for v in entries(root / "Egos.json")
              if re.fullmatch(r"2(?:0[1-9]|1[0-2])\d\d", str(v.get("id"))) and isinstance(v.get("name"), str)}
    lines = {name: {normalized(name)} if len(normalized(name)) >= 4 else set() for name in heroes.values()}
    for path in (root / "EGOVoiceDig").glob("Voice_EGO_*.json"):
        for row in entries(path):
            match = re.fullmatch(r"battle_awaken_(\d{5})_\d+", str(row.get("id")))
            if match and match[1] in heroes and isinstance(row.get("dlg"), str):
                line = normalized(row["dlg"])
                if len(line) >= 7:
                    lines[heroes[match[1]]].add(line)
    return lines


def identify(frame, titles, reader):
    if not titles or not isinstance(frame, np.ndarray) or frame.shape != (1440, 2560, 3):
        return None
    expected = {s: title for title in titles for s in _captions().get(title, ())}
    if not expected:
        return None
    try:
        crop = cv2.resize(frame[110:1320, 170:2390], (1110, 605), interpolation=cv2.INTER_AREA)
        result = reader.run(crop)
        if result.txts is None or result.scores is None or len(result.txts) != len(result.scores):
            return None
        found = set()
        for word, score in zip(result.txts, result.scores):
            if not isinstance(word, str) or any(k in word for k in ("取消", "确认", "重试", "放弃", "购买", "详情", "更多信息",
                                                                     "侵蚀概率", "守备技能", "胜率", "获得E.G.O", "继续")):
                return None
            label = normalized(word)
            if label in expected and .96 <= float(score) <= 1:
                found.add(expected[label])
        return found.pop() if len(found) == 1 else None
    except (TypeError, ValueError, AttributeError, RuntimeError, cv2.error):
        return None


def try_playback(frame, titles, reader, capture, playing, hold, display, check_deadline):
    """Only act on two independent matching playback captions. Never click a selection."""
    if not titles or not display or not callable(hold):
        return None
    start = time.monotonic()

    def visible(shot):
        return (isinstance(shot, np.ndarray) and shot.shape == (1440, 2560, 3)
                and playing(shot) and np.percentile(shot[24:49, 2084:2116], 95) < 54)

    if not visible(frame):
        return None
    title = identify(frame, titles, reader)
    if not title:
        return None
    last = frame

    def fresh():
        nonlocal last
        check_deadline()
        new = capture()
        if (not visible(new) or np.shares_memory(last, new)
                or np.array_equal(last[::8, ::8], new[::8, ::8])):
            return False
        last = new
        return True

    def confirm():
        return (time.monotonic() - start < 1.2 and fresh()
                and identify(last, titles, reader) == title and time.monotonic() - start < 1.6)

    duration = hold(display, confirm, fresh)
    if duration and duration > 0:
        titles.discard(title)
        return title, round(duration, 3)
    return None
