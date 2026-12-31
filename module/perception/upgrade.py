"""Number recognition for a verified upgrade panel. Never initiates a purchase."""
from copy import copy
from typing import Any

import numpy as np
from PIL import Image, ImageOps


def exact_number(reader: Any, crop: Image.Image, expected: int, *, upright: bool = False) -> bool:
    """Require a single high-confidence value, with orientation chosen before OCR."""
    try:
        if upright:
            # On a narrow 71 → -49 panel the classifier rotates 49 into 6h.
            # RapidOCR retains use_cls on the instance, so isolate the override.
            result = copy(reader.engine)(np.asarray(crop.convert("RGB")), use_cls=False)
        else:
            result = reader.run(crop)
        return (
            tuple(result.txts or ()) == (str(expected),)
            and len(result.scores or ()) == 1
            and .98 <= float(result.scores[0]) <= 1
        )
    except (AttributeError, OSError, TypeError, ValueError, RuntimeError):
        return False


def repeated_coin(reader, initial, button, tokens, masked, start, digit_fields):
    """Verify a clipped coin preceding an unchanged 3 → 2 digit tier-III preview."""
    first, balance = initial
    if (type(balance) is not int or not 160 <= balance <= 249 or start != 1918
            or tokens != ["?", str(balance), str(balance - 150)] or list(masked.txts or ()) != tokens
            or first is button or any(getattr(f, "size", None) != (2560, 1440) for f in (first, button))):
        return False
    boxes = np.asarray(getattr(masked, "boxes", None))
    if (boxes.shape != (3, 4, 2) or not np.issubdtype(boxes.dtype, np.number)
            or not np.isfinite(boxes).all()):
        return False
    # Masked strip starts 118 px into the saved header. Only a mark at
    # its left edge, ending before the first digit, can be the coin.
    mark = boxes[0]
    early, late = [f.crop((1800, 130, 2260, 280)).convert("L") for f in (first, button)]
    if early.tobytes() != late.tobytes():
        return False
    fields = digit_fields(late, (3, 2))
    if not fields:
        return False
    owned, preview = fields
    if (not 0 <= mark[:, 0].min() <= 2 or not 44 <= mark[:, 0].max() <= owned[0][0] - 118 - 12
            or not 0 <= mark[:, 1].min() <= 12 or not 78 <= mark[:, 1].max() <= 90):
        return False
    for frame, side, margin, pad in ((early, 5, 31, 13), (late, 12, 26, 10)):
        for digits, value in ((owned, balance), (preview, balance - 150)):
            left, right = digits[0][0] - side, digits[-1][0] + digits[-1][2] + side
            crop = ImageOps.expand(frame.crop((left, margin, right, 150-margin)), border=pad, fill=0)
            if not exact_number(reader, crop, value):
                return False
    return True


def token_over_arrow(reader, shot, amounts, left, right):
    """Confirm the trailing OCR token covers the detected separator, not a digit."""
    scale = shot.height / 1440
    box = tuple(round(v * scale) for v in (1830, 151, 2248, 257))
    result = reader.run(shot.crop(box))
    if [str(t).strip().replace(",", "") for t in (result.txts or ())] != amounts:
        return False
    boxes = np.asarray(getattr(result, "boxes", None))
    if boxes.shape != (len(amounts), 4, 2) or not np.issubdtype(boxes.dtype, np.number):
        return False
    points = (boxes[-1] + box[:2]) / scale
    x, y = points.mean(axis=0)
    return (abs(x - (left + right) / 2) <= 5 and abs(y - 205) <= 9
            and left - 16 <= points[:, 0].min() <= left
            and right <= points[:, 0].max() <= right + 16)


def overlapping_quote(reader, first, button, balance, tokens, left, right, digit_fields):
    """Recheck a dim, three-digit balance merged with the arrow on an initial tier-II quote."""
    reject = (-1, None)
    if (first is button or any(getattr(frame, "size", None) != (2560, 1440) for frame in (first, button))
            or balance - int(tokens[1]) != 120 or abs(left-2084) > 2 or abs(right-2104) > 2):
        return reject
    early, late = [frame.crop((1800, 130, 2260, 280)).convert("L") for frame in (first, button)]
    if early.tobytes() != late.tobytes():
        return reject
    fields = digit_fields(late, (3, 2))
    if not fields:
        return reject
    current, preview = fields
    edges = [current[0][0], current[-1][0] + current[-1][2], preview[0][0], preview[-1][0] + preview[-1][2]]
    if max(abs(x-y) for x, y in zip(edges, (193, 267, 320, 374), strict=True)) > 2:
        return reject
    # The weak token spans the entire arrow and overlaps the preview. A separate
    # numeric field, even a weak one, must continue to veto the transaction.
    whole = reader.run(button.crop((1830, 151, 2248, 257)))
    boxes = np.asarray(getattr(whole, "boxes", None))
    if (list(whole.txts or ()) != tokens or len(whole.scores or ()) != 2
            or not .5 <= whole.scores[0] < .70 or not .98 <= whole.scores[1] <= 1
            or boxes.shape != (2, 4, 2) or not np.issubdtype(boxes.dtype, np.number)
            or not np.isfinite(boxes).all()):
        return reject
    bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
    if np.max(np.abs(bounds - [[145, 11, 291, 98], [277, 15, 358, 92]])) > 4:
        return reject
    for frame, owned_box, preview_box in (
        (early, (180, 30, 274, 116), (312, 30, 389, 114)),
        (late, (177, 31, 279, 115), (310, 28, 394, 117)),
    ):
        if not (exact_number(reader, frame.crop(owned_box), balance)
                and exact_number(reader, frame.crop(preview_box), int(tokens[1]))):
            return reject
    return balance, balance - int(tokens[1])


def single_debit(reader: Any, panels: list[tuple[str, Image.Image]], before: int, cost: int,
                 positive: Any, negative: Any, ring_span: Any) -> int | None:
    """Verify a 75-cost receipt ending in one digit. The dim negative number is the next preview."""
    if cost != 75 or not 76 <= before <= 84:
        return None
    quoted, first, second = [im.crop((1800, 130, 2260, 280)).convert("L") for _, im in panels]
    strip = np.asarray(first)
    if not np.array_equal(strip, np.asarray(second)):
        return None
    ring = ring_span(strip)
    if not ring:
        return None
    fields = negative(strip, 1, 3, ring=ring)
    prior = positive(quoted, (2, 1), receipt=True)
    if not fields or not prior:
        return None
    left, arrow, start, end = fields
    amount, preview = prior
    x0, x1 = amount[0][0], amount[-1][0] + amount[-1][2]
    x, _, width, _ = preview[0]
    balance = before - cost
    if not exact_number(reader, ImageOps.expand(quoted.crop((x0-6, 32, x1+9, 118)), border=10, fill=0), before):
        return None

    def one(shot: Image.Image, a: int, b: int, y: int, pad: int, cutoff: int) -> bool:
        # The OCR detector needs horizontal context, but neither arrow nor minus is a digit.
        glyph = shot.crop((a, y, b, 150-y)).point(lambda p: 255 if p >= cutoff else 0)
        tiled = Image.fromarray(np.tile(np.asarray(glyph), (1, 3)))
        return exact_number(reader, ImageOps.expand(tiled, border=pad, fill=0), balance * 111)

    if not one(quoted, x-8, x+width+8, 32, 10, 100):
        return None
    for shot, y, pad in ((first, 32, 10), (second, 30, 12)):
        if not one(shot, left-7, arrow-10, y, pad, 70):
            return None
        deficit = shot.crop((start-5, y, end+7, 150-y)).point(lambda p: 255 if p >= 37 else 0)
        if not exact_number(reader, ImageOps.expand(deficit, border=pad, fill=0), 2 * cost - balance):
            return None
    return balance
