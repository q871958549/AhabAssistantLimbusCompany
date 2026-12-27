"""Read a card from a previously matched shelf badge without sending input."""

import numpy as np
from PIL import Image


def keyword_card_center(frame: Image.Image | None, badge: tuple[int, int]) -> tuple[int, int] | None:
    """Check all four sides of one fully visible 1440p card. Never search other slots."""
    if not isinstance(frame, Image.Image) or frame.size != (2560, 1440):
        return None
    x, y = map(round, badge)
    if min(abs(x - col) for col in (1295, 1602, 1909, 2216)) > 6 or not 420 <= y <= 939:
        return None
    # The keyword emblem is in the lower right of a 162 x 142 px border.
    # Use only the straight sections between the corners. A solid panel,
    # missing side, or darkened frame behind a dialog cannot locate a card.
    cx, cy = x - 47, y - 43
    tile = np.asarray(frame.crop((cx - 96, cy - 86, cx + 97, cy + 87)).convert("L"))
    for band in (tile[45:128, :31].T, tile[45:128, -31:].T, tile[:31, 55:138], tile[-31:, 55:138]):
        line = np.median(band, axis=1)
        peak = int(line.argmax())
        if (abs(peak - 15) > 7 or np.mean(band[peak] >= 90) < .85
                or min(line[peak] - line[peak - 7], line[peak] - line[peak + 7]) < 60):
            return None
    return cx, cy


def shelf_has_more_below(screenshot) -> bool:
    """Detect the beige down-arrow indicator showing hidden shop shelf rows below."""
    if screenshot is None:
        return False
    width, height = screenshot.size
    if not width or not height:
        return False
    roi = (
        int(round(0.650 * width)),
        int(round(0.690 * height)),
        int(round(0.686 * width)),
        int(round(0.732 * height)),
    )
    arr = np.asarray(screenshot.crop(roi).convert("RGB"))
    if arr.size == 0:
        return False
    red = arr[:, :, 0].astype(np.int16)
    green = arr[:, :, 1].astype(np.int16)
    blue = arr[:, :, 2].astype(np.int16)
    mask = (red >= 190) & (green >= 165) & (blue >= 120) & (red >= blue + 30)
    return float(np.mean(mask)) >= 0.10


def reserve_price(reader, shelf: Image.Image, panel: Image.Image, point, source: str, button,
                  before: int, reserve: int, name: str) -> int | None:
    """Verify a three-digit shelf cost against the four-digit debit preview. No input."""
    if (not name or source not in ("keyword", "tier") or not point or not button
            or type(before) is not int or type(reserve) is not int or not 1000 <= reserve < before <= 9999
            or not isinstance(shelf, Image.Image) or not isinstance(panel, Image.Image)
            or shelf is panel or shelf.size != (2560, 1440) or panel.size != shelf.size
            or abs(button[0] - 1507) > 6 or abs(button[1] - 968) > 6):
        return None
    x, y = map(round, point)
    if source == "tier":
        x, y = x + 84, y + 80
    if min(abs(x - col) for col in (1295, 1602, 1909, 2216)) > 6 or not 420 <= y <= 939:
        return None
    arrow = np.asarray(panel.crop((1715, 321, 1738, 352)).convert("L")) > 144
    if (arrow[:4].any() or arrow[-2:].any() or not 13 <= arrow.sum(axis=1).max() <= 22
            or arrow[:, 4:8].sum() <= arrow[:, 14:18].sum()):
        return None

    def read(image, box):
        value = reader.run(image.crop(box).convert("L"))
        if (value.txts is None or value.scores is None or len(value.txts) != 1
                or len(value.scores) != 1 or not .97 <= float(value.scores[0]) <= 1):
            return ""
        return str(value.txts[0]).strip()

    try:
        price = read(shelf, (x-72, y+34, x+10, y+92))
        if not (len(price) == 3 and price.isascii() and price.isdecimal() and price[0] != "0"):
            return None
        left = before - int(price)
        if (left >= reserve and read(shelf, (x-183, y+74, x+97, y+147)) == name
                and read(panel, (906, 295, 1302, 401)) == "购买E.G.O饰品"
                and read(panel, (1367, 923, 1647, 1043)) == "购买"
                and read(panel, (1622, 282, 1738, 384)) == str(before)
                and read(panel, (1739, 282, 1848, 384)) == str(left)):
            return int(price)
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, OSError):
        return None
    return None
