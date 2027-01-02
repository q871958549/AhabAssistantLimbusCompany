"""Schemacraft only. A cast has opposing corner banners and a title on the lower right."""

from __future__ import annotations

import numpy as np
from PIL import Image

from module.navigation.page_graph import normalize
from module.navigation.schema_types import Observation, Word
from module.perception.schemacraft import read_words


def equipped(obs: Observation, known: set[str]) -> set[str]:
    if obs.page != "strategy_on":
        return set()
    result = set()
    for w in obs.words:
        if (
            w.score < 0.80
            or not 140 < w.x < 2440
            or min(abs(w.y - y) for y in (428, 492, 559, 626, 803, 868, 935, 1000)) > 20
        ):
            continue
        label = normalize(w.text)
        matches = [t for t in known if label.endswith(normalize(t))]
        if matches:
            result.add(max(matches, key=len))
    return result


def banner(img: Image.Image, *, holding: bool = False) -> bool:
    if img.size != (2560, 1440):
        return False
    if not holding and np.percentile(np.asarray(img.crop((2084, 24, 2116, 49)).convert("RGB")), 95) >= 54:
        return False
    # Measured 76–100% saturated pixels for two casts, 0–19% for regular
    # combat. A TOTAL damage banner appears at the lower right alone.
    for box in ((20, 60, 304, 184), (2228, 1284, 2556, 1404)):
        patch = np.asarray(img.crop(box).convert("RGB"), dtype=np.int16)[::3, ::3]
        if (np.ptp(patch, axis=2) > 55).mean() < 0.48 or (patch.max(axis=2) > 118).mean() < 0.59:
            return False
    return True


def title_at(words: tuple[Word, ...], titles: set[str]) -> str | None:
    hits = {
        t
        for w in words
        if 1970 < w.x < 2490 and 1300 < w.y < 1401 and w.score >= 0.94
        for t in titles
        if normalize(w.text) == normalize(t)
    }
    return hits.pop() if len(hits) == 1 else None


def read_title(img: Image.Image, titles: set[str], reader) -> str | None:
    return title_at(read_words(img, reader, (1680, 1204, 2559, 1439)), titles)


def changed(first: Image.Image, second: Image.Image) -> bool:
    if first is second:
        return False

    def center(frame):
        return np.asarray(frame.crop((480, 280, 2080, 1120)).resize((128, 72)).convert("RGB"), dtype=np.int16)

    return bool((np.abs(center(first) - center(second)) > 5).mean() > 0.002)
