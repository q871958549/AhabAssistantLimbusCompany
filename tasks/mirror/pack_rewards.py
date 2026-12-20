"""Read reward emblems and a small set of calibrated dual-team ingredients."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tasks import all_systems

_BADGES = Path(__file__).resolve().parents[2] / "assets/images/default/share/mirror/shop/enhance_gifts"

# Perceptual hashes of the 64px clear-bonus art, checked against named trial cards.
# The emblem is a separate prerequisite. A similar-looking rupture item is not a bolt.
_ART_HASHES = {
    "bleed": {
        "烟霾与铁丝网": 0xEA7E07D4BC7B16095E8553C6C1CFA0BAA01A,
        "锈蚀的笼头": 0x9EEFF9FC2E9804F849192CC1E5874391C332,
        "被扣留的颂歌": 0xF3EFFDFE1A160EC08461387599C7C24E1032,
        "蜜拉卡": 0x7A1F81FA0A9405E07FCDFCACCC4D402CE66C,
    },
    # The second Downpour ingredient actually carries the Pierce emblem.
    "pierce": {
        "黏性淤浆": 0xbaaffcddcf7016d803032e8c7fc9644e0c02,
    },
    "tremor": {
        "震荡手环": 0x7A1BC05A0E9A51CA5F478E73F33B851C60D2,
    },
    "charge": {
        "简历": 0x2d7af57e9a9231e2026461fef05468c7d708,
        "避雷针": 0xE0FF1FD4BAC11240D464BC23CD37CC3644BA,
        "护腕": 0x3FBFFEDEC2B424A2061156B8E597899240CA,
        "物理屏蔽力场": 0xC0F7CEF56FB442486AC5BC9138166F887328,
        "1B型八角螺栓": 0xFA1F81D40BD507A0AE14F5A0DF57A32945AA,
    },
}


def _art_hash(art: np.ndarray) -> int:
    small = cv2.resize(art, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype(np.float32))[:12, :12].flatten()[1:]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def _ingredient(system: str, art: np.ndarray) -> str | None:
    refs = _ART_HASHES.get(system)
    if not refs or art.shape != (64, 64) or art[9:55, 9:55].std() < 4:
        return None
    key = _art_hash(art)
    # At 1440p the matching clusters ended at 12 bit differences and
    # the nearest competing cluster began at 28. Reject ambiguous artwork.
    matches = [name for name, ref in refs.items() if (key ^ ref).bit_count() <= 12]
    return matches[0] if len(matches) == 1 else None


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
    strip = screenshot.crop((0, round(1092 * scale), w, round(1200 * scale))).convert("L")
    row = np.asarray(strip.resize((2560, 108), Image.Resampling.BILINEAR))
    pixels = row[44:]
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
            offer = {"slot": slot, "system": system, "owned": bool(ink >= 110), "confidence": confidence}
            if not offer["owned"] and (name := _ingredient(system, row[:64, center-31:center+33])):
                offer["ingredient"] = name
            offers.append(offer)
        rewards.append(offers)
    return rewards
