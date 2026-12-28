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


def region_enabled_bright(
    screenshot,
    center: tuple[float, float] | list[float],
    half_w: float,
    half_h: float,
    p95_threshold: float = 150.0,
) -> bool:
    """Return True when the button crop has bright enabled foreground pixels."""
    if screenshot is None or not center:
        return True
    width, height = screenshot.size
    if not width or not height:
        return True
    cx, cy = float(center[0]), float(center[1])
    x1 = max(0, int(round(cx - half_w)))
    y1 = max(0, int(round(cy - half_h)))
    x2 = min(width, int(round(cx + half_w)))
    y2 = min(height, int(round(cy + half_h)))
    if x2 <= x1 or y2 <= y1:
        return True
    arr = np.asarray(screenshot.crop((x1, y1, x2, y2)).convert("RGB"))
    if arr.size == 0:
        return True
    max_rgb = np.max(arr, axis=2)
    return float(np.percentile(max_rgb, 95)) >= p95_threshold


def reserve_price(reader, shelf: Image.Image, panel: Image.Image, point, source: str, button,
                  before: int, reserve: int, name: str) -> int | None:
    """Reconcile a fully visible card, the approved title and the four-digit debit preview."""
    pack = source == "priority" and name == "采血包"
    # A named Noir ingredient can be discounted below 100. Both balances must
    # still fit the verified four-digit fields and agree with the same shelf slot.
    part = source == "keyword" and name in {"护腕", "宝石振子", "锈蚀的指针", "银色的表壳"}
    if (not name or (not pack and source not in ("keyword", "tier")) or not point or not button
            or type(before) is not int or type(reserve) is not int or not 1000 <= before <= 9999
            or not (0 if pack or part else 1000) <= reserve < before
            or not isinstance(shelf, Image.Image) or not isinstance(panel, Image.Image)
            or shelf is panel or shelf.size != (2560, 1440) or panel.size != shelf.size
            or abs(button[0] - 1507) > 6 or abs(button[1] - 968) > 6):
        return None
    x, y = map(round, point)
    if source == "tier":
        x, y = x + 84, y + 80
    if pack:
        # The priority template is the icon, not its lower-right keyword.
        # On a partial row the price is visible but the name is still hidden.
        if min(abs(x - col) for col in (1253, 1560, 1867, 2174)) > 6 or not 420 <= y <= 850:
            return None
        price_box = x-35, y+86, x+36, y+146
        title_box = x-146, y+132, x+138, y+201
    else:
        if min(abs(x - col) for col in (1295, 1602, 1909, 2216)) > 6 or not 420 <= y <= 939:
            return None
        price_box = x-72, y+34, x+10, y+92
        title_box = x-183, y+74, x+97, y+147
    # The arrow can move five pixels with the coin header during its entrance.
    strip = np.asarray(panel.crop((1711, 321, 1744, 352)).convert("L")) > 144
    left_edge = np.flatnonzero(strip.sum(axis=0) >= 13)
    if not len(left_edge) or not 2 <= left_edge[0] <= 14:
        return None
    start = int(left_edge[0])
    arrow = strip[:, start:start+20]
    if (arrow[:4].any() or arrow[-2:].any() or not 13 <= arrow.sum(axis=1).max() <= 20
            or arrow[:, :4].sum() <= arrow[:, 10:14].sum() or strip[:, :start].sum() > 10):
        return None

    def read(image, box):
        value = reader.run(image.crop(box).convert("L"))
        if (value.txts is None or value.scores is None or len(value.txts) != 1
                or len(value.scores) != 1 or not .97 <= float(value.scores[0]) <= 1):
            return ""
        return str(value.txts[0]).strip()

    try:
        price = read(shelf, price_box)
        if not price and not pack:
            # A cropped coin can make the digits ambiguous. Require the whole
            # plate and a separate digits-only read to agree before using it.
            pair = reader.run(shelf.crop((x-154, y+32, x+56, y+143)).convert("L"))
            if (pair.txts is None or pair.scores is None or len(pair.txts) != 2 or len(pair.scores) != 2
                    or not all(.98 <= float(n) <= 1 for n in pair.scores) or pair.txts[1] != name):
                return None
            price = read(shelf, (x-65, y+32, x+6, y+91))
            if price != pair.txts[0]:
                return None
        if not (price.isascii() and price.isdecimal() and price[0] != "0"
                and (len(price) == 3 or ((pack or part) and len(price) == 2 and int(price) >= 50))):
            return None
        left = before - int(price)
        if (left >= max(1000, reserve) and read(shelf, title_box) == name
                and read(panel, (906, 295, 1302, 401)) == "购买E.G.O饰品"
                and read(panel, (1367, 923, 1647, 1043)) == "购买"
                and read(panel, (1622, 282, 1738, 384)) == str(before)
                and read(panel, (1739, 282, 1848, 384)) == str(left)):
            return int(price)
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, OSError):
        return None
    return None
