"""Bounded playback holds under the Schemacraft runner's three exclusive locks."""

from __future__ import annotations

import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

from module.navigation.schema_types import Observation, Word
from module.perception.schema_playback import banner, changed, equipped, read_title


@lru_cache(maxsize=1)
def load_titles(folder: Path, shot: str) -> set[str]:
    from module.expert.ego_playback import _captions

    if not re.fullmatch(r"[0-9]+-fight", shot):
        return set()
    try:
        page = json.loads((folder / (shot + ".json")).read_text())
        words = tuple(Word(**w) for w in page["words"])
        return equipped(Observation(page["page"], words), set(_captions()))
    except (OSError, TypeError, ValueError, KeyError):
        return set()


class Playback:
    def __init__(self, folder, capture, reader, display, idle, owned, hold):
        self.folder, self.capture, self.reader = folder, capture, reader
        self.display, self.idle, self.owned, self.hold = display, idle, owned, hold
        self.blocked = False
        self.last_hold = None

    def attempt(self, shot, deadline) -> bool:
        if time.monotonic() >= deadline or not self.display or not self.owned():
            return False
        titles = load_titles(self.folder, shot)
        if not titles:
            return False
        first = self.capture()
        if not banner(first):
            self.blocked = False
            return False
        if self.blocked:
            return False
        started = time.monotonic()
        title = read_title(first, titles, self.reader)
        if not title or title not in titles or not self.idle():
            return False
        if self.last_hold and self.last_hold[:2] == (shot, title) and started - self.last_hold[2] < 5:
            return False
        seen = []

        def fresh(holding=False):
            if time.monotonic() >= deadline or not self.owned():
                return None
            frame = self.capture()
            return frame if banner(frame, holding=holding) and self.owned() else None

        def confirm():
            frame = fresh()
            return bool(
                frame is not None
                and changed(first, frame)
                and read_title(frame, titles, self.reader) == title
                and time.monotonic() - started < 1.8
            )

        def live():
            # The first call precedes mouseDown. Mid-cast flashes can
            # illuminate the press point, but both ribbons must persist.
            frame = fresh(holding=bool(seen))
            if frame is None:
                return False
            if len(seen) < 6:
                seen.append(frame)
            return True

        duration = self.hold(self.display, confirm, live)
        if not duration or duration <= 0:
            return False
        self.blocked = True
        self.last_hold = (shot, title, time.monotonic())
        key = str(time.time_ns()) + "-cast"
        row = dict(at=time.time(), fight=shot, title=title, held_seconds=round(duration, 3), evidence=key)
        with (self.folder / "playback.jsonl").open("a") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        # Retain the before and held frames separately. A hold receipt by
        # itself does not prove the game's multiplier was displayed.
        first.save(self.folder / (key + ".jpg"), quality=91)
        if len(seen) > 1:
            seen[-1].save(self.folder / (key + "-held.jpg"), quality=93)
        sys.stdout.write(f"E.G.O {title} held and released {duration:.3f}s\n")
        return True

    def watch(self, shot: str, deadline: float) -> None:
        # Replace part of the existing idle wait, never run a second input worker.
        stop = min(deadline, time.monotonic() + 4)
        while time.monotonic() < stop:
            self.attempt(shot, deadline)
            time.sleep(min(0.32, max(0.0, stop - time.monotonic())))
