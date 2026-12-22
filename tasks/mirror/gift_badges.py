"""Read an existing ownership label without treating its card as a new selection."""
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image


def _matches_header(row: Any, name: str, scale: float) -> bool:
    # In the 1440p three- and four-card headers the badge, banner and title
    # sit at (85,35), (371,43), (245,95). Never accept a caption in the body.
    if tuple(row.txts or ()) != ("已持有", "获得E.G.O饰品", name):
        return False
    scores = np.asarray(row.scores)
    boxes = np.asarray(row.boxes)
    # All 23 catalogue matches in the initial 1440p replay cleared .98
    # on each field. Keep uncertain names out of subsequent recipe hints.
    if (scores.shape != (3,) or not np.issubdtype(scores.dtype, np.floating)
            or not np.all((scores >= .98) & (scores <= 1))
            or boxes.shape != (3, 4, 2) or boxes.dtype.kind not in "iuf"
            or not np.isfinite(boxes).all()):
        return False
    points = boxes / scale
    centers = points.mean(axis=1)
    sizes = np.ptp(points, axis=1)
    return bool(np.all(abs(centers - [(85, 35), (371, 43), (245, 95)]) <= [20, 14])
                and np.all((sizes[:, 1] >= 22) & (sizes[:, 1] <= 56))
                and 65 <= sizes[0, 0] <= 130 and 130 <= sizes[1, 0] <= 208
                and 43 <= sizes[2, 0] <= 465)


def observed_badges(cards: list[dict], picked: list[int], owned: list[str], first: Image.Image,
                    selected: Image.Image, read: Callable[[Image.Image], Any]) -> list[str]:
    """Use the card OCR and the existing final selection frame, with no further capture."""
    if (not isinstance(first, Image.Image) or not isinstance(selected, Image.Image)
            or first is selected or first.size != selected.size or not 720 <= first.height <= 1440
            or abs(first.width / first.height - 16 / 9) > .01
            or (len(cards), len(picked)) not in ((4, 2), (3, 1))
            or len(set(picked)) != len(picked) or not set(picked) <= set(range(len(cards)))):
        return []
    scale = first.height / 1440
    origin, height = (286, 591) if len(cards) == 4 else (553, 720)
    names = [card["gift_name"] for card in cards]
    known = {s.strip().rstrip("+").strip().casefold() for s in owned}
    seen = []
    for i, card in enumerate(cards):
        name = names[i]
        text = card["trial_text"]
        if (i in picked or not name or "+" in name or names.count(name) != 1 or name.casefold() in known
                or not text.startswith(f"已持有\n获得E.G.O饰品\n{name}\n")
                or text.count("已持有") != 1 or text.count("获得E.G.O饰品") != 1):
            continue
        x = origin + 529 * i
        bx, by = card["button"]
        if abs(bx / scale - x) > 18 or abs(by / scale - height) > 24:
            continue
        try:
            from tasks.mirror.in_shop import _observed_gift_name

            if not _observed_gift_name(name):
                continue
            region = tuple(round(v * scale) for v in (x - 48, 287, x + 449, 425))
            if _matches_header(read(selected.crop(region)), name, scale):
                seen.append(name)
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError):
            continue
    return seen
