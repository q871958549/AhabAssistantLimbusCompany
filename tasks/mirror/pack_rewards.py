"""Read the four reward emblems below each Infinity pack, without naming the gifts."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tasks import all_systems

_BADGES = Path(__file__).resolve().parents[2] / "assets/images/default/share/mirror/shop/enhance_gifts"


@lru_cache(maxsize=1)
def _templates():
    # Shop badges share the clear-bonus artwork. Keep the competing systems
    # as negative examples even when the team only wants one of them.
    templates = {}
    for system in all_systems.values():
        with Image.open(_BADGES / f"shop_{system}.png") as icon:
            raw = np.asarray(icon.convert("L"))
        h, w = raw.shape
        templates[system] = tuple(
            cv2.resize(raw, (round(w * ratio), round(h * ratio)), interpolation=cv2.INTER_AREA)
            for ratio in (0.68, 0.71, 0.74)
        )
    return templates


def _match_badge(region):
    matches = []
    for system, templates in _templates().items():
        score = max(float(cv2.matchTemplate(region, t, cv2.TM_CCOEFF_NORMED).max()) for t in templates)
        matches.append((score, system))
    matches.sort(reverse=True)
    score, system = matches[0]
    if score < 0.87 or score - matches[1][0] < 0.06:
        return None
    return system, round(score, 3)


def read_pack_rewards(screenshot, packs):
    """Only use the calibrated five-card layout. Unknown slots have no influence."""
    if screenshot is None or len(packs) != 5:
        return []
    w, h = screenshot.size
    if h < 1080 or abs(w - h * 16 / 9) > 2:
        return []
    scale = h / 1440
    # The cards tilt, but the reward grid remains stationary. Require one
    # magnifier per lane, in order, before attributing a badge to any card.
    if any(abs(x / scale - (543 + 421 * idx)) > 20 or abs(y / scale - 450) > 24
           for idx, (x, y) in enumerate(packs)):
        return []
    strip = screenshot.crop((0, round(1136 * scale), w, round(1200 * scale))).convert("L")
    pixels = np.asarray(strip.resize((2560, 64), Image.Resampling.BILINEAR))
    rewards = []
    for lane in range(5):
        offers = []
        for slot in range(4):
            center = 313 + 421 * lane + 87 * slot
            match = _match_badge(pixels[1:35, center + 9:center + 53])
            if not match:
                continue
            # The text below an owned gift is bright even on dark artwork.
            # Partial labels and animation frames are not evidence of a new gift.
            label = pixels[38:63, center - 36:center + 36]
            ink = np.count_nonzero(label > 100)
            if 15 < ink < 110:
                continue
            system, confidence = match
            offers.append({"slot": slot, "system": system, "owned": bool(ink >= 110), "confidence": confidence})
        rewards.append(offers)
    return rewards
