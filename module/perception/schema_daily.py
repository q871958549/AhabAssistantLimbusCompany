"""Independent lobby receipt checks for interrupted daily EXP battles."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from module.perception.schemacraft import read_words


def xp_edge(frame: Image.Image) -> int | None:
    # The same level-64 bar measured 51 after the first clear with or
    # without the daily reward poster (peak red 34 vs 161), versus 54 before.
    if frame.size != (2560, 1440):
        return None
    bar = np.asarray(frame.crop((245, 1268, 253, 1360)).convert("RGB"), dtype=np.int16)
    red = (bar[:, :, 0] - bar[:, :, 1]).mean(axis=1)
    filled = red > red.max() * 0.5
    if red.max() < 28 or not filled[-6:].all() or filled[:6].any() or np.count_nonzero(np.diff(filled)) != 1:
        return None
    return int(np.argmax(filled))


def lobby_debit_sample(frame: Image.Image, read: Callable[..., Any]) -> tuple[int, int, int, int] | None:
    edge = xp_edge(frame)
    if edge is None:
        return None
    count = read_words(frame, read, (840, 1240, 998, 1324))
    stamina = read_words(frame, read, (704, 1310, 912, 1384))
    if len(count) != 1 or count[0].score < 0.98 or not count[0].text.isdecimal() or not stamina:
        return None
    if any(w.score < 0.84 for w in stamina):
        return None
    if len(stamina) == 2 and all(w.text.isdecimal() for w in stamina):
        current, cap = (int(w.text) for w in sorted(stamina, key=lambda t: t.x))
    elif m := re.fullmatch(
        r"([0-9]{1,3})/([0-9]{3})$", "".join(w.text for w in sorted(stamina, key=lambda t: t.x)).replace(" ", "")
    ):
        current, cap = int(m[1]), int(m[2])
    else:
        return None
    if current > cap:
        return None
    return int(count[0].text), current, cap, edge
