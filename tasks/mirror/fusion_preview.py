"""Offline recognition of the two dark Charge IV silhouettes on the 1440p fusion page."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from tasks.mirror.pack_rewards import _art_hash

# The hourglass matches charge_hard_1. The F13 receipt verified the orbit
# as T-5. Preserve the planner's T-1 then T-5 priority, independent of position.
CHARGE_RESULTS = {"hourglass": "第一类永动机", "orbit": "第五类永动机"}


def eligible_charge_shapes(observed: list[str]) -> tuple[str, ...]:
    """Narrow the visible recipes by name history. Never claim a result from an icon."""
    from module.expert.gift_routes import core_progress

    history = core_progress(observed, include_alternative=True)
    return tuple(shape for shape, name in CHARGE_RESULTS.items()
                 if not history[name]["seen"] and not history[name]["unseen"])


# Paired top-row observations, not proof of receiving either result.
# Each has a distinct shape even when the game hides the color artwork.
_SHAPES = {
    "orbit": (0xE09E09C0D0E41F41E03D32AC7561EE7F91DE, 0xFC1FC1FA1FC0C5E80E10A03F5A38F1F93892),
    "hourglass": (0xE09E0582D0F01F41E43573ACF5F1FC3B81D2, 0xF81FC1F81F91C3E01E13707644BED8E46E60),
}
_IV = 0xCAB64F3469AF19C8AF3D4C2F5908536D0E6
_CHARGE = 0x2AC7A242EB42F2B8C81DEF3104F4DCF0BF0A
_SLOTS = ((472, 530), (474, 733), (734, 433), (991, 530), (991, 733))


@dataclass(frozen=True)
class RecipeIcon:
    shape: str
    x: int
    y: int = 590


def _free_panel(shot) -> np.ndarray | None:
    if getattr(shot, "mode", None) != "L" or shot.size != (2560, 1440):
        return None
    image = np.asarray(shot)
    # An empty 祈愿 checkbox must have both a visible rim and an unmarked center.
    box = image[983:1038, 521:576]
    if (box[9:45, 11:44].max() > 36 or box[9:45, 11:44].min() < 14
            or any(np.count_nonzero(edge > 120) < 58
                   for edge in (box[:6], box[-6:], box[:, :6], box[:, -6:]))):
        return None
    return image


def _shape(card: np.ndarray) -> str | None:
    center = card[25:122, 24:133]
    if not .34 < (center < 8).mean() < .52:
        return None
    if ((_art_hash(card[3:55, 2:40]) ^ _IV).bit_count() > 10
            or (_art_hash(card[106:154, 110:157]) ^ _CHARGE).bit_count() > 10):
        return None
    full, inner = _art_hash(card), _art_hash(center)
    matched = [shape for shape, (a, b) in _SHAPES.items()
               if (a ^ full).bit_count() <= 10 and (b ^ inner).bit_count() <= 10]
    return matched[0] if len(matched) == 1 else None


def _slot_counts(image):
    count = 0
    for x, y in _SLOTS:
        region = image[y-43:y+43, x-43:x+43]
        if np.count_nonzero(region > 12) < 40:
            continue
        if (region > 16).mean() < .22 or region.std() < 12:
            return None
        count += 1
    return count


def _stable_recipe_list(a: np.ndarray, b: np.ndarray) -> bool:
    # Between the list and label captures a few antialiased glyph edges can
    # vary by 1–2 gray levels. Every pixel in the recipe row must still match.
    diff = cv2.absdiff(a[411:789, 1240:2210], b[411:789, 1240:2210])
    changed = cv2.countNonZero(diff)
    if not changed:
        return True
    if changed > 200 or diff.max() > 2:
        return False
    for top, bottom in ((439, 490), (702, 764)):
        diff[top-411:bottom-411, 1280-1240:1480-1240] = 0
    return not cv2.countNonZero(diff)


def available_icons(before, after, labels) -> list[RecipeIcon]:
    """Reject inventory matches, animated rows, and any pre-existing selection."""
    if before is after or any(sum(abs(x-1269) <= 5 and abs(y-cy) <= 5 for x, y in labels) != 1
                              for cy in (462, 731)):
        return []
    a, b = _free_panel(before), _free_panel(after)
    if a is None or b is None or _slot_counts(a) != 0 or _slot_counts(b) != 0:
        return []
    if not _stable_recipe_list(a, b):
        return []
    icons = []
    for x in range(1356, 2125, 192):
        if shape := _shape(b[510:670, x-80:x+80]):
            icons.append(RecipeIcon(shape, x))
    if len({item.shape for item in icons}) != len(icons):
        return []
    return icons


def matches_preview(before, after, icon: RecipeIcon) -> bool:
    """Require three populated sockets and a scaled copy of that specific art in the result slot."""
    a, b = _free_panel(before), _free_panel(after)
    if a is None or b is None or _slot_counts(b) != 3:
        return False
    card = a[510:670, icon.x-80:icon.x+80]
    if _shape(card) != icon.shape:
        return False
    return _same_preview(card, b)


def _same_preview(card, b):
    # The preview sits between the sockets. Match only the inner picture,
    # excluding the frame, level, and emblems shared by both recipes.
    preview = b[585:820, 615:851]
    for width in range(184, 225, 4):
        scaled = cv2.resize(card, (width, width), interpolation=cv2.INTER_LINEAR)
        quarter = width // 5
        art = scaled[quarter:-quarter, quarter:-quarter]
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(preview, art, cv2.TM_CCOEFF_NORMED))
        if score >= .91 and abs(x + art.shape[1]/2 - 118) <= 12 and abs(y + art.shape[0]/2 - 117) <= 12:
            return True
    return False


def _same_art(source, sheet, x, y, size):
    scaled = cv2.resize(source, (size, size), interpolation=cv2.INTER_LINEAR)
    margin = size // 5
    art = scaled[margin:-margin, margin:-margin]
    radius = art.shape[0] // 2 + 10
    region = sheet[y-radius:y+radius, x-radius:x+radius]
    return bool(art.std() >= 12 and region.std() >= 12
                and cv2.minMaxLoc(cv2.matchTemplate(region, art, cv2.TM_CCOEFF_NORMED))[1] >= .94)


def matches_confirmation(preview, dialog, shape: str) -> bool:
    """Match all three actual inputs and the enlarged output, independently of button text."""
    if (shape not in _SHAPES or getattr(dialog, "mode", None) != "L"
            or dialog.size != (2560, 1440) or dialog is preview):
        return False
    before = _free_panel(preview)
    if before is None or _slot_counts(before) != 3:
        return False
    # The selection highlight covers the two badge corners. Require the
    # original inner silhouette AND the same art in the center of the preview.
    cards = [before[510:670, x-80:x+80] for x in range(1356, 2125, 192)]
    if sum((_art_hash(c[25:122, 24:133]) ^ _SHAPES[shape][1]).bit_count() <= 6
           and _same_preview(c, before) for c in cards) != 1:
        return False
    sheet = np.asarray(dialog)
    if any(sheet[564:676, x-56:x+56].max() > 12 for x in (1172, 1430)):
        return False
    # The game presents the three occupied sockets in reverse order.
    for (x, y), target in zip(reversed(_SLOTS[2:]), (400, 658, 914), strict=True):
        if not _same_art(before[y-90:y+90, x-90:x+90], sheet, target, 620, 198):
            return False
    return _same_art(before[585:819, 616:850], sheet, 1989, 657, 342)


def held_hourglass(before, after, template):
    """Match one IV hourglass in the held inventory. Caller must still verify the section title."""
    if (before is after or not isinstance(template, np.ndarray) or template.shape != (149, 149)
            or template.dtype != np.uint8):
        return None
    a, b = _free_panel(before), _free_panel(after)
    if a is None or b is None or not np.array_equal(a[411:980, 1240:2210], b[411:980, 1240:2210]):
        return None

    def similar(actual, ref, threshold, bits):
        return (actual.std() > 12 and cv2.matchTemplate(actual, ref, cv2.TM_CCOEFF_NORMED)[0, 0] >= threshold
                and (_art_hash(actual) ^ _art_hash(ref)).bit_count() <= bits)

    # The third row ends just below the hourglass. Do not let the common
    # inventory frame or IV emblem identify an item without its inner art.
    matches = []
    for y in (512, 695, 879):
        for x in range(1283, 2052, 192):
            part = b[y:y+100, x:x+149]
            if (similar(part, template[:100], .94, 9)
                    and similar(part[19:96, 19:-19], template[19:96, 19:-19], .92, 8)
                    and similar(part[:52, :38], template[:52, :38], .96, 12)):
                matches.append((x, y))
    return matches[0] if len(matches) == 1 else None
