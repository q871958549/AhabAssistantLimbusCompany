"""Read-only evidence for E.G.O selection and emergency care."""
from __future__ import annotations

from copy import copy

import cv2
import numpy as np


def _ego_letters() -> np.ndarray:
    # Block capitals above the lower skill. Use stroke geometry, independent
    # of the background art and sin colour. Subpixel edges vary with scale.
    mask = np.zeros((16, 25), np.uint8)
    for start, stop in ((0, 6), (8, 15), (18, 25)):
        mask[:, start:start+2] = 255
        mask[:2, start:stop] = mask[-2:, start:stop] = 255
        if start:
            mask[:, stop-2:stop] = 255
    mask[6:8, :5] = 255
    mask[5:8, 13:15] = 0
    mask[8:10, 11:15] = 255
    return cv2.GaussianBlur(mask, (3, 3), .65)


_LETTERS = _ego_letters()


def _crop(frame, x, scale, box):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or not .5 <= scale <= 1
            or frame.shape != (round(1440*scale), round(2560*scale), 3) or not 90 <= x <= 2470):
        return None
    left, top, right, bottom = box
    return frame[round(top*scale):round(bottom*scale), round((x+left)*scale):round((x+right)*scale)]


def ego_badge(frame: np.ndarray | None, x: float, scale: float) -> bool:
    """Look only at the perspective-adjusted label of this slot, never the wheel header."""
    roi = _crop(frame, x, scale, (-65, 1058, 65, 1106))
    if roi is None:
        return False
    gray = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (130, 48), interpolation=cv2.INTER_CUBIC)
    # The badge sits higher on the raised skill. On both rows the x
    # displacement falls by about ten pixels per 162-pixel skill column.
    offset = round(5 + (1206.5-x)*.061)
    mid = 65 + offset
    area = gray[:, mid-19:mid+20]
    if area.shape[1] < 25:
        return False
    scores = cv2.matchTemplate(area, _LETTERS, cv2.TM_CCOEFF_NORMED)
    for y in (13, 24):
        _, score, _, (sx, dy) = cv2.minMaxLoc(scores[y-2:y+3])
        sy = y - 2 + dy
        label = area[sy:sy+16, sx:sx+25]
        if score >= (.44 if scale <= .55 else .5) and label.std() >= 14 and label.mean() >= 78:
            return True
    return False


def skill_icon(frame, x, scale):
    """Interior of the lower skill, excluding the label and the moving chain."""
    crop = _crop(frame, x, scale, (-30, 1111, 30, 1161))
    return None if crop is None else cv2.resize(crop, (30, 25))


def same_skill_art(before: np.ndarray | None, after: np.ndarray | None) -> bool:
    """Require a positive match, including visible detail on both icons, before keeping a delayed heal."""
    if before is None or after is None or before.shape != (25, 30, 3) or after.shape != before.shape:
        return False
    a, b = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (before, after))
    # Use the icon detail floor below and the existing same-portrait match threshold.
    return bool(min(a.std(), b.std()) >= 14 and cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0] >= .93)


def different_skill(before, after) -> bool:
    if before is None or after is None:
        return False
    # A different background or a dimmed copy of the same artwork does
    # not establish that a second E.G.O replaced the first one.
    a, b = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in (before, after))
    return (min(a.std(), b.std()) >= 14 and cv2.absdiff(a, b).mean() >= 27
            and cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] < .55)


def possible_stagger(frame, x, scale) -> bool:
    """Gate a narrow OCR read of the gold or red stagger caption."""
    patch = _crop(frame, x, scale, (-65, 1270, 65, 1340))
    if patch is None:
        return False
    b, g, r = cv2.split(patch.astype(np.int16))
    if ((r > 130) & (g > 95) & (b < 72) & (g > b+72) & (r > b+90)).mean() > .13:
        return True
    # The red variant on F12 T12 and F15 T23 has four white glyphs.
    # Red artwork alone (including the adjacent portrait) is not a caption.
    if scale != 1. or ((r > 114) & (r > g+65) & (r > b+50)).mean() < .11:
        return False
    light = (r > 180) & (b > 120) & (g > 120)
    line = light[32:60, 15:115]
    return bool(light[:28, 10:120].mean() < .01 and .15 < line.mean() < .33
                and line.reshape(28, 4, 25).mean(axis=(0, 2)).min() > .08)


def rescue_threshold(floor: int, normal: int, hp: list[int | None], bad: int, *, noir: bool = False,
                     staggered: int = 0) -> int:
    """Raise the threshold only when several portraits or clashes are at risk."""
    valid = [v for v in hp if type(v) is int and 0 < v]
    # F13: the minimum fell from 190 to 86 while two clashes were
    # already losing. Trigger one turn earlier only on a populated board.
    if noir and floor >= 11 and len(valid) >= 4 and (bad >= 2 or staggered >= 2) and min(valid) <= 190:
        return max(normal, 190)
    if noir and floor >= 8:
        wounded = sum(v <= 115 for v in valid)
        if wounded >= 2 or (wounded and bad >= 2) or any(v <= 40 for v in valid):
            return max(normal, 115)
    wounded = sum(v <= 100 for v in valid)
    if floor >= 11 and (wounded >= 2 or (wounded and bad >= 2)):
        return max(normal, 100)
    return normal


def staggered(frame, x, scale, read_text) -> bool:
    """The injured portrait still counts for group healing, but cannot act."""
    if not possible_stagger(frame, x, scale):
        return False
    crop = _crop(frame, x, scale, (-69, 1270, 69, 1340))
    return "陷入混乱" in read_text(cv2.resize(crop, (414, 210))).replace(" ", "")


def repeated_edits(prior, turn, wave, number, moved, *, rejected):
    """Avoid flipping the same portrait on an ENEMY-masked retry.

    This is a veto only. It cannot attest to a wave, a player's HP or a
    successful submission. Do not carry it through a roster change.
    """
    previous_wave = prior.get("wave") or prior.get("rejected_selection_wave")
    if (not rejected or not number or prior.get("game_turn") != number or prior.get("turn") != turn - 1
            or (previous_wave and wave and previous_wave != wave)
            or len(moved) < 2 or any(x != y for x, y in moved.items())):
        return set()
    return {x for key in ("defense_fallbacks", "reserved_portraits")
            for x in prior.get(key, []) if x in moved}


def wheel_title(text: str) -> str:
    """Keep the original clash ranking for the localized Ryoshu card (20407)."""
    text = "".join(text.split())
    return "蔑视与敬畏" if text in {"轻蔑，敬畏", "轻蔑,敬畏"} else text


def lit_title(frame: np.ndarray, cx: int, cy: int) -> bool:
    """Veto dim titles before touching the wheel. No inference about equip success."""
    scale = frame.shape[0] / 1440
    dx, dy = round(55 * scale), round(13 * scale)
    crop = frame[cy-dy:cy+dy, cx-dx:cx+dx]
    if not crop.size:
        return False
    # 1440p dual wheel: dim title peaks at 93, active at 208. A few
    # bright background pixels beside a short title do not light a card.
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return bool((gray >= 130).mean() >= .01)


def personal_lantern(titles: list[str]) -> bool:
    """A second injured owner may use only Gregor's own Lantern after the party search."""
    conflicts = {"迫近之日", "知识树之枝", "荆棘花园", "执行", "表象放射器", "液囊", "水袋",
                 "桑丘之血", "致奥德修斯", "我出剪刀，你呢？", "我出剪刀，你呢?"}
    return titles.count("障眼把戏") == titles.count("提灯") == 1 and conflicts.isdisjoint(titles)


def group_lantern(names: set[str]) -> bool:
    """21004 heals two allies on hit. 21203 only heals Gregor."""
    return bool(names & {"迫近之日", "知识树之枝"}) and not names.intersection(
        {"障眼把戏", "某一日，突然", "某一日,突然", "荆棘花园"}
    )


def support_card(name: str, names: set[str]) -> bool:
    """The same localized title can belong to a different sinner on the current wheel."""
    if name.startswith("我出剪刀"):
        # Outis needs a hit with an unbroken coin and eligible recipients.
        # Do not promote it as a generic heal based on the title alone.
        return name in {"我出剪刀，你呢？", "我出剪刀，你呢?"} and "桑丘之血" in names and "致奥德修斯" not in names
    if name in {"液囊", "水袋"}:
        return "表象放射器" in names and "桑丘之血" not in names
    if name == "盲目":
        return "捕鲸叉" in names and "森罗炎象" not in names
    return True


def preview_zero_field(frame, x, y, engine):
    """Locate an isolated green zero and percent sign on a raised 1440p card."""
    if engine is None or frame.shape != (1440, 2560, 3) or not 690 <= y <= 702 or not 320 <= x <= 2240:
        return None
    box = np.s_[y-377:y-332, x-27:x+43]
    field = frame[box]
    blue, green, red = cv2.split(field)
    # Include the space for a tens digit, even if its colour differs.
    if field[8:39, :30].max() >= 100 or green[10:36, 32:44].max() < 160:
        return None
    ink = (green.astype(np.int16) - np.maximum(blue, red) > 50).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    if len(stats) != 3:
        return None
    (left, top, w, h, area), (right, row, pw, ph, pct) = sorted(stats[1:].tolist())
    if (not 32 <= left <= 36 or not 11 <= top <= 15 or not 8 <= w <= 10 or not 19 <= h <= 21
            or not 140 <= area <= 175 or not 1 <= right-left-w <= 3 or abs(row-top) > 1
            or not 18 <= pw <= 20 or not 19 <= ph <= 21 or not 190 <= pct <= 255 or right+pw+4 > field.shape[1]):
        return None
    try:
        # Bypass detection only on a private reader. Both polarities must
        # independently read the entire token, never substitute D for 0.
        reader = copy(engine)
        for channel, pad in ((green, 4), (255-green, 2)):
            crop = channel[top-pad:top+h+pad, left-4:right+pw+4]
            view = cv2.resize(crop, (90, 48), interpolation=cv2.INTER_CUBIC)
            result = reader(cv2.cvtColor(view, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
            if (tuple(result.txts) != ("0%",) or len(result.scores) != 1
                    or not .97 <= float(result.scores[0]) <= 1):
                return None
    except (AttributeError, IndexError, TypeError, RuntimeError, ValueError, cv2.error):
        return None
    return box


def same_card_preview(original, previous, current, target) -> bool:
    """Verify the two gold rails of one highlighted card, independently of the player's portrait."""
    if any(not isinstance(f, np.ndarray) or f.dtype != np.uint8 or f.shape != (1440, 2560, 3)
           for f in (original, previous, current)):
        return False
    if (np.shares_memory(previous, current) or np.shares_memory(original, previous)
            or np.shares_memory(original, current)):
        return False
    x, y = target
    if y != 420 or not 320 <= x <= 2240:
        return False
    for center in (x-201, x+241):
        rails = []
        for f in (previous, current):
            gold = cv2.inRange(f[340:840, center-14:center+15], (0, 127, 220), (76, 225, 255))
            columns = np.flatnonzero((gold > 0).mean(axis=0) >= .80)
            if not 3 <= len(columns) <= 10:
                return False
            rails.append(columns.mean())
        if abs(rails[0] - rails[1]) > 3:
            return False
    # The portrait is independent of the hover animation. Card art can
    # shift slightly as the highlighted panel expands.
    for left, top, right, bottom, pad in ((427, 1110, 506, 1205, 3), (x-70, 423, x+75, 560, 18)):
        patch = original[top:bottom, left:right]
        if cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).std() < 14:
            return False
        for f in (previous, current):
            area = f[top-pad:bottom+pad, left-pad:right+pad]
            if cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED).max() < (.91 if pad == 3 else .80):
                return False
    return True


def changed_sin_rows(before, after) -> tuple[int, ...] | None:
    """Which right-hand counters changed? Never use this as proof of equip or spend."""
    if any(not isinstance(f, np.ndarray) or f.shape != (1440, 2560, 3) or f.dtype != np.uint8
           for f in (before, after)):
        return None
    changed = []
    for row in range(7):
        cy = round(305 + 65.5 * row)
        region = np.s_[cy-24:cy+24, 2475:2516]
        diff = cv2.absdiff(before[region], after[region]).mean(axis=2)
        # An unchanged digit bank stays nearly identical under combat lighting.
        if (diff > 45).sum() <= 8 and diff.mean() <= 3:
            continue
        if not (100 <= (diff > 45).sum() <= 940 and (diff > 100).sum() >= 55):
            return None
        changed.append(row)
    return tuple(changed)


SHIFTED_COUNTS = {(1525, 1121): 5, (1368, 1121): 4, (1211, 1121): 3, (1054, 1121): 2}


def shifted_gear(frame, scale):
    """Two to five live slots anchored left of the crossed-out cards on a former seven-slot bar."""
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != (1440, 2560, 3) or scale != 1.0:
        return None
    for (x, _), n in SHIFTED_COUNTS.items():
        start = frame[987:1024, x - 42 : x + 41]
        if not 0.31 < cv2.countNonZero(cv2.inRange(start, (50, 135, 207), (181, 232, 255))) / (37 * 83) < 0.58:
            continue
        strip = cv2.cvtColor(frame[1230:], cv2.COLOR_BGR2GRAY)
        vertical = (strip[14:165] >= 93).mean(axis=0)
        if not all(np.count_nonzero(vertical[p - 8 : p + 9] >= 0.76) >= 5 for p in (626, x - 62)):
            continue

        def living(i):
            center = round(1206.5 + (i - 3) * 162.125)
            hp = strip[134:175, center - 67 : center - 6]
            sp = strip[130:179, center + 19 : center + 65]
            return hp.std() >= 28 and 53 <= sp.mean() <= 140 and sp.std() >= 17

        if not all(living(i) for i in range(n)):
            continue

        def crossed(center):
            b, g, r = cv2.split(frame[1243:1386, center - 76 : center + 76])
            return 0.035 < ((r > 92) & (g < 55) & (b < 60)).mean() < 0.11

        if not all(crossed(x + 199 + 162 * i) for i in range(7 - n)):
            continue
        from module.expert.screen_state import _safe_ocr

        words, xy = _safe_ocr(frame[956:1230, x - 84 : x + 288])
        if (
            words == ["START", "胜率", "伤害"]
            and len(xy) == 3
            and all(
                abs(a - b) <= 13 and abs(c - d) <= 12 for (a, c), (b, d) in zip(xy, ((86, 52), (260, 135), (260, 214)))
            )
        ):
            return x, 1121
    return None


def trim_empty_gear(frame, scale, columns):
    """A bright shifted hub looks like a bonus skill for the last standing portrait."""
    if (
        len(columns) not in (3, 4, 5, 6)
        or columns[-1].get("is_portrait") is not False
        or any(not c.get("is_portrait") for c in columns[:-1])
    ):
        return columns
    gear = shifted_gear(frame, scale)
    if (
        gear
        and abs(gear[0] - columns[-1]["cx"]) < 10
        and all(abs(c["cx"] - (720.125 + i * 162.125)) < 2 for i, c in enumerate(columns[:-1]))
    ):
        return columns[:-1]
    return columns


def same_shifted_turn(first, second, read_marker):
    """Caller has independently verified the same shortened controls on both frames."""
    if first is second:
        return False
    marker = read_marker(first, 1.)
    return bool(marker and all(marker) and marker == read_marker(second, 1.))
