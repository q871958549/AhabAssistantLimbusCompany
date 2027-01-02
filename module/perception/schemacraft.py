"""Isolated OCR for the Schemacraft mode. Reject uncalibrated window sizes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from module.navigation.schemacraft import Observation, Word, identify, section

Box = tuple[int, int, int, int]


def read_words(img: Image.Image, ocr: Callable[..., Any], box: Box | None = None) -> tuple[Word, ...]:
    crop = img.crop(box) if box else img
    dx, dy = box[:2] if box else (0, 0)
    result = ocr(np.asarray(crop.convert("RGB")))
    if result.txts is None or result.boxes is None or result.scores is None:
        return ()
    return tuple(
        Word(t.strip(), round(p[:, 0].mean()) + dx, round(p[:, 1].mean()) + dy, float(s))
        for t, p, s in zip(result.txts, result.boxes, result.scores)
    )


def yellow(img: Image.Image, box: Box) -> float:
    r, g, b = np.asarray(img.crop(box).convert("RGB")).transpose(2, 0, 1)
    return float(((r > 220) & (g > 155) & (b < 110)).mean())


def observe(img: Image.Image, ocr: Callable[..., Any]) -> Observation:
    if img.size != (2560, 1440):
        return Observation("unsupported", ())
    words = read_words(img, ocr)
    # Full-screen OCR drops this glowing label. Both areas lit in 8 Drive frames,
    # neither lit on 27 non-Drive frames, including a still transitioning lobby.
    drive = False
    if yellow(img, (1913, 1302, 2016, 1344)) > 0.035 and yellow(img, (801, 610, 966, 658)) > 0.035:
        title = read_words(img, ocr, (798, 602, 968, 662))
        drive = len(title) == 1 and title[0].text == "图式构筑" and title[0].score >= 0.95
    obs = identify(words, drive=drive)
    if obs.page == "empty_draft":
        # The remaining count is inside a small ring. The full-page read
        # normally omits it; a zero or partial history must never spend a roll.
        count = read_words(img, ocr, (1784, 1282, 1830, 1337))
        if len(count) == 1 and count[0].score > 0.96 and count[0].text in {"1", "2", "3"}:
            return Observation("empty_draft", words, count[0].text)
    if obs.page == "prep":
        # Only the mode-specific twelve-slot encounter screen. The announcer
        # and standard team presets are outside the measured grid.
        bands = []
        for y in (500, 897):
            for x in (593, 866, 1139, 1413, 1686, 1959):
                r, g, b = np.asarray(
                    img.crop((x - 110, y - 18, x + 110, y + 18)).convert("RGB"), dtype=np.int16
                ).transpose(2, 0, 1)
                front = ((r > 145) & (g > 90) & (r - b > 105)).mean()
                reserve = ((b > 110) & (g > 105) & (g - r > 50) & (b - r > 80)).mean()
                bands.append("F" if front > 0.72 else "B" if reserve > 0.47 else "-")
        count = 12 - bands.count("-")
        if (
            bands.count("F") == 8
            and count in (11, 12)
            and any(
                w.text == f"{count}/12" and w.score > 0.9 and abs(w.x - 1389) < 45 and abs(w.y - 112) < 28
                for w in words
            )
        ):
            return Observation("prep", words, "".join(bands))
    if obs.page == "tempt":
        return temptation(img, obs)
    if obs.page == "sinner_pack":
        rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
        blue = rgb[:, :, 2] - rgb[:, :, 0]
        if (blue[1270:1350, 2150:2420] > 80).mean() > 0.5:
            # Measured 73% blue on the selected Gregor tile, <10% elsewhere.
            targets = [
                (x, y)
                for y in (490, 850)
                for x in range(376, 2192, 363)
                if (blue[y - 116 : y + 116, x - 116 : x + 116] > 50).mean() > 0.38
            ]
            if len(targets) == 1:
                x, y = targets[0]
                return Observation("sinner_ready", words, f"{x},{y}")
            return Observation("blocked", words)
    if obs.page == "elite_train":
        button = np.asarray(img.crop((2100, 1317, 2410, 1409)).convert("RGB"), dtype=np.int16)
        if ((button[:, :, 2] - button[:, :, 0]) > 90).mean() > 0.5:
            # Verify that growth takes effect on the chosen identity itself.
            marks = [
                w
                for w in words
                if w.text == "可同步"
                and w.score > 0.90
                and any(
                    v.text.startswith("构筑力+")
                    and v.text[4:].isdigit()
                    and int(v.text[4:]) > 0
                    and abs(v.x - w.x - 50) < 25
                    and abs(v.y - w.y + 305) < 24
                    for v in words
                )
            ]
            if len(marks) == 1:
                mark = marks[0]
                return Observation("elite_trained", words, f"{mark.x},{mark.y - 217}")
            return Observation("blocked", words)
    if obs.page == "elite":
        # Selecting Growth raises that card and lights up the common confirm
        # button. A blue button alone could commit a roster replacement.
        button = np.asarray(img.crop((2100, 1317, 2410, 1409)).convert("RGB"), dtype=np.int16)
        if ((button[:, :, 2] - button[:, :, 0]) > 90).mean() > 0.5:
            card = np.asarray(img.crop((1350, 985, 1750, 1090)).convert("RGB"), dtype=np.int16)
            if ((card[:, :, 2] - card[:, :, 0]) > 36).mean() > 0.55:
                return Observation("elite_ready", words)
            return Observation("blocked", words)
    if obs.page == "pack":
        button = np.asarray(img.crop((2180, 1270, 2480, 1370)).convert("RGB")).astype(int)
        if ((button[:, :, 2] - button[:, :, 0]) > 80).mean() > 0.5:
            return Observation("pack_ready", words)
    if obs.page == "limit":
        rgb = np.asarray(img.convert("RGB"))
        button = rgb[1260:1320, 1320:1520].astype(int)
        if (button[:, :, 2] - button[:, :, 0]).mean() > 95:
            targets = []
            for w in words:
                if w.text.startswith("构筑力+") and 350 < w.y < 870 and 460 < w.x < 2100:
                    if all(
                        (rgb[w.y + 39 : w.y + 283, x - 9 : x + 9].min(axis=2) > 180).mean() > 0.11
                        for x in (w.x - 110, w.x + 110)
                    ):
                        targets.append(w)
            if len(targets) == 1:
                w = targets[0]
                return Observation("swap_ready", words, f"{w.x},{w.y + 130}")
    if obs.page == "cards":
        return Observation(
            "cards",
            words,
            selected=selected_cards(np.asarray(img.convert("RGB")), words),
            offers=identity_offers(img, words),
        )
    if obs.page in {"boss_reward", "boss_train"}:
        button = np.asarray(img.crop((2160, 1280, 2440, 1350)).convert("RGB")).astype(int)
        if ((button[:, :, 2] - button[:, :, 0]) > 80).mean() > 0.5:
            return Observation("boss_ready" if obs.page == "boss_reward" else "boss_trained", words)
    if obs.page == "analysis":
        return analysis_slots(img, obs)
    if obs.page == "rest":
        use = np.asarray(img.crop((480, 1165, 790, 1219)).convert("RGB"), dtype=np.int16)
        if ((use[:, :, 2] - use[:, :, 0]) > 96).mean() > 0.48:
            return Observation("rest_slivers", words)
        shard_panel = np.asarray(img.crop((480, 1064, 790, 1119)).convert("RGB"), dtype=np.int16)
        if (
            ((shard_panel[:, :, 2] - shard_panel[:, :, 0]) > 96).mean() > 0.48
            and obs.button("E.G.O泛用残片")
            and obs.button("E.G.O异想解析")
        ):
            return Observation("rest_ego", words)
        if any(
            w.text.startswith("没有可提高同步阶段的人")
            and abs(w.x - 1467) < 60
            and abs(w.y - 540) < 25
            and w.score > 0.93
            for w in words
        ):
            button = np.asarray(img.crop((2070, 1165, 2400, 1240)).convert("RGB"), dtype=np.int16)
            if ((button[:, :, 2] - button[:, :, 0]) > 80).mean() > 0.5:
                extra = np.asarray(img.crop((1910, 365, 2350, 812)).convert("RGB"), dtype=np.int16)
                edges = extra[:, :, 2] - extra[:, :, 0] > 36
                if min(edges[:, :45].mean(), edges[:, -45:].mean()) > 0.36:
                    return Observation("extra_ready", words)
                return Observation("blocked", words)
            return Observation("rest_capped", words)
        # Returning from the sliver panel leaves the cursor on Select.
        # The hovered button has a black fill and two bright blue edges.
        border = np.asarray(img.crop((2045, 1175, 2445, 1230)).convert("RGB"), dtype=np.int16)
        rails = border[:, :, 2] - border[:, :, 0] > 70
        if rails[:, :10].mean() > 0.42 and rails[:, -10:].mean() > 0.42:
            growth = np.asarray(img.crop((1248, 345, 1677, 871)).convert("RGB"), dtype=np.int16)
            if ((growth[:, :, 2] - growth[:, :, 0]) > 36).mean() > 0.13:
                return Observation("rest_ready", words)
    if obs.page in {"rest", "growth", "slivers"}:
        button = np.asarray(img.crop((2070, 1165, 2400, 1240)).convert("RGB")).astype(int)
        if ((button[:, :, 2] - button[:, :, 0]) > 80).mean() > 0.5:
            return Observation(obs.page + "_ready", words)
    if obs.page in {"growth", "boss_train", "slivers"}:
        return growth_slots(img, obs)
    if obs.page == "loss":
        r, g, b = np.asarray(img.crop((1937, 1302, 1964, 1335)).convert("RGB"), dtype=np.int16).transpose(2, 0, 1)
        digit = (b > 130) & (b - r > 47) & (b - g > 25)
        # A count is only actionable when both the text and blue glyph agree.
        width = digit.any(axis=0).sum()
        if obs.detail == "1" and not (120 <= digit.sum() <= 154 and 6 <= width <= 11):
            return obs
        if obs.detail == "2" and not (184 <= digit.sum() <= 225 and 14 <= width <= 17):
            return obs
        band = np.asarray(img.crop((800, 1090, 1720, 1210)).convert("RGB"), dtype=np.int16)
        if ((band[:, :, 0] - band[:, :, 2]) > 24).mean() > 0.08 and (
            (band[:, :, 2] - band[:, :, 0]) > 24
        ).mean() < 0.02:
            return Observation("retry", words, obs.detail)
    if obs.page == "report":
        # Separate the blue SUCCESS lettering from the blue confirm button.
        band = np.asarray(img.crop((800, 1090, 1720, 1210)).convert("RGB")).astype(int)
        if ((band[:, :, 2] - band[:, :, 0]) > 24).mean() > 0.20:
            return Observation("report", words, "won")
        # Confirm only exhausted defeats: red FAILED, the third attempt
        # highlighted, and no remaining retry control even if OCR missed it.
        if (
            ((band[:, :, 0] - band[:, :, 2]) > 24).mean() > 0.08
            and any(w.text == "#3" and abs(w.x - 781) < 30 and abs(w.y - 168) < 22 and w.score > 0.93 for w in words)
            and not any("剩余" in w.text and w.y > 1250 for w in words)
        ):
            tab = np.asarray(img.crop((720, 148, 845, 189)).convert("RGB"), dtype=np.int16)
            blank = np.asarray(img.crop((1700, 1290, 2020, 1345)).convert("RGB"))
            if ((tab[:, :, 2] - tab[:, :, 0]) > 75).mean() > 0.64 and (blank.max(axis=2) > 100).mean() < 0.005:
                return Observation("report", words, "exhausted")
    if obs.page == "visited" and any(w.text.startswith("普通遭遇战") for w in obs.words):
        # A preview recenters the board. An unvisited sword formerly under
        # the portrait bar can now be reachable on the very same roll.
        rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
        r, g, b = rgb.transpose(2, 0, 1)
        blue = (b - r > 54) & (b > 125) & (b - g > 27)
        if (
            all(
                blue[y - 12 : y + 12, x - 12 : x + 12].mean() > 0.48
                for x, y in ((1280, 555), (1280, 885), (1445, 1050))
            )
            # The board pulses. The dim frame still fills 92% of this
            # square with blue, but only 43% is as bright as an edge.
            and ((b - r > 30) & (b > 85) & (b - g > 15))[995:1105, 1555:1665].mean() > 0.79
            and sword_icon(b[1005:1095, 1565:1655], minimum=10)
        ):
            return Observation("visited", words, eligible=((1610, 1050),))
    if obs.page == "map":
        strip = np.asarray(img.crop((2203, 1050, 2430, 1115)).convert("RGB")).astype(int)
        blue = ((strip[:, :, 2] > 130) & (strip[:, :, 2] - strip[:, :, 0] > 45)).mean()
        die = np.asarray(img.crop((2115, 1040, 2163, 1120)).convert("RGB"))
        # The boss pointer can sit directly on the grid with a blue arrow.
        # A white question mark precedes rolling, only cyan digits unlock paths.
        red, _, cyan = die.astype(np.int16).transpose(2, 0, 1)
        digit = ((cyan - red > 45) & (cyan > 150)).mean()
        if blue > 0.6 and digit < 0.05 and (die.min(axis=2) > 160).mean() > 0.12:
            return Observation("map", words, "ready")
        if digit > 0.2:
            target = route(np.asarray(img.convert("RGB")), stage=section(obs))
            if target:
                return Observation("routes", words, f"{target[0]},{target[1]}")
    return obs


def route(rgb: np.ndarray, *, stage: int | None = None) -> tuple[int, int] | None:
    # Measured lattice pitch on the centered map. Ignore the dice and portrait bar.
    r, g, b = rgb[:1190].astype(np.int16).transpose(2, 0, 1)
    blue = (b - r > 54) & (b > 125) & (b - g > 27)
    red = (r > 150) & (g < 65) & (b < 85)
    # The previous boss emblem is still beneath the player at a new section.
    red[585:855, 1145:1415] = False
    y, x = np.nonzero(red)
    if len(x) < 300:
        # When covered by a discovered room, the off-board direction marker
        # fades. Exclude Elite badges and cleared bosses aligned to the grid.
        ys, xs = np.nonzero((r > 85) & (r - g > 35) & (r - b > 25) & (g < 85) & (g - b < 12))
        off_grid = (abs((xs - 1280 + 165) % 330 - 165) > 94) | (abs((ys - 720 + 165) % 330 - 165) > 94)
        x, y = xs[off_grid], ys[off_grid]
        if len(x) < 200:
            return None
    tx, ty = float(np.median(x)), float(np.median(y))
    options = []
    boss = None
    for i in range(-3, 4):
        for j in (-2, -1, 0, 1):
            if not 1 <= abs(i) + abs(j) <= 3 or (i == 3 and j == 1):
                continue
            cx, cy = 1280 + i * 330, 720 + j * 330
            # Stage 3 can display both an alley (red question mark) and
            # a boss. Their median can be an empty cell. On live frames the
            # luminous question mark had 495-566 white pixels versus 1-103
            # on an emblem. A top-row boss is partly clipped by the viewport.
            region = red[max(0, cy - 117) : cy + 117, cx - 117 : cx + 117]
            emblem = region.sum() > 2600 and (rgb[cy - 54 : cy + 55, cx - 40 : cx + 40].min(axis=2) > 100).sum() < 200
            if emblem:
                for dx, dy in ((0, 165), (0, -165), (-165, 0), (165, 0)):
                    x0, y0 = cx + dx, cy + dy
                    if (x0 - 1280) ** 2 + (y0 - 720) ** 2 >= (cx - 1280) ** 2 + (cy - 720) ** 2:
                        continue
                    if not 0 < y0 < 1170 or not 0 < x0 < 2560:
                        continue
                    if blue[y0 - 13 : y0 + 13, x0 - 13 : x0 + 13].mean() > 0.26:
                        boss = (cx, cy)
            if j >= -1 and blue[cy - 55 : cy + 55, cx - 55 : cx + 55].mean() > 0.42:
                options.append(((cx - tx) ** 2 + (cy - ty) ** 2, cx, cy))
    if boss:
        if has_spare_roll(rgb):
            if stage == 5 and (training := final_detour(rgb, blue, boss, options)):
                return training
            for _, cx, cy in sorted(options):
                # One more roll always reaches the boss from an adjacent cross
                # with a highlighted connecting edge, even on a 1.
                bx, by = boss
                if abs(cx - bx) + abs(cy - by) != 330:
                    continue
                mx, my = (cx + bx) // 2, (cy + by) // 2
                if blue[my - 13 : my + 13, mx - 13 : mx + 13].mean() <= 0.26:
                    continue
                cross = rgb[cy - 48 : cy + 48, cx - 48 : cx + 48].min(axis=2) > 138
                if sum(cross.sum(axis=1) > 30) >= 2 and sum(cross.sum(axis=0) > 30) >= 2:
                    return cx, cy
        return boss
    if stage == 5 and options and early_rolls(rgb):
        # At level 60 our party went 7/52 against a level 68 Elite.
        # Prefer a normal encounter while there are 3-4 rolls left,
        # and allow up to two tiles of detour from the closest option.
        limit = min(options)[0] ** 0.5 + 660
        fights = [(d, x, y) for d, x, y in options if d <= limit**2 and sword_icon(b[y - 45 : y + 45, x - 45 : x + 45])]
        if fights:
            # Take a nearby sword first instead of jumping across multiple
            # fights on a 3. Never spend this turn on an unlit tile.
            _, cx, cy = min(fights, key=lambda item: (abs(item[1] - 1280) + abs(item[2] - 720), item[0]))
            return cx, cy
    if not options:
        # A vertical spur can have only two dark, visited neighbours.
        # The next reachable room is then hidden by the lower portrait bar.
        # Require blue on both links and past the lower room, with no
        # continuation above the upper room. Never click under the bar.
        if (
            all(blue[y - 10 : y + 10, 1268:1292].mean() > 0.45 for y in (555, 885, 1160, 1178))
            and blue[220:250, 1268:1292].mean() < 0.06
            and all((rgb[y - 75 : y + 75, 1205:1355].max(axis=2) < 40).mean() > 0.35 for y in (390, 1050))
        ):
            return (1280, 1050)
        # On a roll of 1 after the alley, all three neighbors were cleared
        # (dark diamonds). A blue incoming segment still reaches the one
        # next to the boss. Require strictly decreasing distance to avoid loops.
        for cx, cy in ((950, 720), (1610, 720), (1280, 390), (1280, 1050)):
            dist = (cx - tx) ** 2 + (cy - ty) ** 2
            if dist >= (1280 - tx) ** 2 + (720 - ty) ** 2:
                continue
            mx, my = (cx + 1280) // 2, (cy + 720) // 2
            if blue[my - 13 : my + 13, mx - 13 : mx + 13].mean() < 0.45:
                continue
            tile = rgb[cy - 75 : cy + 75, cx - 75 : cx + 75]
            if (tile.max(axis=2) < 40).mean() > 0.35:
                options.append((dist, cx, cy))
    if not options:
        return None
    _, cx, cy = min(options)
    return cx, cy


def final_detour(rgb: np.ndarray, blue: np.ndarray, boss: tuple[int, int], options: list) -> tuple[int, int] | None:
    """The last boss was level 70. Spend spare rolls on experience first.

    Trace lit edges back from the boss. Budget one roll per edge even
    if every subsequent roll is a 1. Keep the direct route when unsure.
    """
    distances = {boss: 0}
    frontier = [boss]
    steps = max(3 if early_rolls(rgb) else 2, extra_rolls(rgb))
    for distance in range(1, steps + 1):
        following = []
        for x, y in frontier:
            for dx, dy in ((0, 330), (0, -330), (330, 0), (-330, 0)):
                pt = x + dx, y + dy
                if pt in distances or not (0 < pt[0] < 2560 and 0 < pt[1] < 1190):
                    continue
                mx, my = x + dx // 2, y + dy // 2
                if blue[my - 13 : my + 13, mx - 13 : mx + 13].mean() > 0.36:
                    distances[pt] = distance
                    following.append(pt)
        frontier = following
    fights = []
    for _, x, y in options:
        if (x, y) not in distances or (x, y) == boss:
            continue
        r, g, b = rgb[y - 45 : y + 45, x - 45 : x + 45].astype(np.int16).transpose(2, 0, 1)
        elite = ((r - b > 25) & (r > 125) & (r > g)).sum() > 2400
        if elite or sword_icon(b):
            fights.append((elite, distances[x, y], x, y))
    if fights:
        _, _, x, y = min(fights)
        return x, y
    return None


def selected_cards(rgb: np.ndarray, words: tuple[Word, ...]) -> tuple[int, ...]:
    """Blue rails flank the selected card. Ignore glints on a single edge."""
    result = []
    for word in words:
        if word.text != "刷新" or not (1020 < word.y < 1090 and 210 < word.x < 2380):
            continue
        center = word.x - 18

        def rail(offset: int) -> bool:
            r, g, b = rgb[425:1000, center + offset - 8 : center + offset + 8].astype(int).transpose(2, 0, 1)
            # Earlier E.G.O picks dim to thin rails (15% area, 91% rows).
            blue = (b - r > 55) & (b > 134) & (g > 50)
            return blue.mean() > 0.095 and blue.any(axis=1).mean() > 0.72

        if rail(-156) and rail(156):
            result.append(center)
    return tuple(sorted(result))


def growth_slots(img: Image.Image, obs: Observation) -> Observation:
    # Inspect the destination tier glyph, not the current "同步" label: the
    # latter is readable even through the "ineligible" red banner.
    boss = obs.page == "boss_train"
    xs = [292, 694, 1095, 1497, 1898, 2298] if boss else [393, 751, 1109, 1466, 1825, 2185]
    ys = [626, 1002] if boss else [540, 908]
    rgb = np.asarray(img.convert("RGB")).astype(np.int16)
    eligible, locked = [], []
    for index in (3, 1, 8, 9, 4, 6, 0, 2, 5, 7, 10, 11):
        x, y = xs[index % 6], ys[index // 6]
        dest = rgb[y - 20 : y + 20, x + 64 : x + 114]
        amount = ((dest[:, :, 0] > 170) & (dest[:, :, 1] > 100) & (dest[:, :, 2] < 65)).sum()
        r, g, b = rgb[y - 175 : y - 64, x - 80 : x + 80].transpose(2, 0, 1)
        point = (x, y - 110)
        if amount >= 100 and any(
            w.text.startswith("同步") and abs(w.x - x) < 115 and abs(w.y - y) < 24 for w in obs.words
        ):
            eligible.append(point)
        elif amount < 25 and ((r > 105) & (r - g > 55) & (g < 75)).mean() > 0.27:
            locked.append(point)
    return Observation(obs.page, obs.words, eligible=tuple(eligible), ineligible=tuple(locked))


def identity_offers(img: Image.Image, words: tuple[Word, ...]) -> tuple[tuple[int, int, int], ...]:
    """Only inspect identity rewards with an explicit recruit control."""
    offers = []
    for w in words:
        if w.text != "编队" or not 345 < w.y < 415 or not 190 < w.x < 2220:
            continue
        x = w.x + 70
        brand = np.asarray(img.crop((x - 154, 435, x - 56, 492)).convert("RGB"))
        gold = (brand[:, :, 0] > 202) & (brand[:, :, 1] > 130) & (brand[:, :, 2] < 90)
        # Third emblem: 512+ gold pixels vs <=116 on two-star cards.
        rank = 3 if gold[:, 62:89].sum() > 300 else 2 if gold[:, 31:58].sum() > 200 else 1
        glyph = np.asarray(img.crop((x + 30, 889, x + 120, 927)).convert("RGB"))
        strokes = ((glyph[:, :, 0] > 177) & (glyph[:, :, 1] > 115) & (glyph[:, :, 2] < 65)).sum()
        # Measured I 116–148 and II 240–299 on section 1–2 cards.
        sync = 3 if strokes > 335 else 2 if strokes > 190 else 1
        offers.append((x, rank, sync))
    return tuple(offers)


def sword_icon(blue: np.ndarray, *, minimum: int = 18) -> bool:
    # Blue-channel diagonal contrast on real rolled frames: sword 14-55,
    # event 7, temptation 9, rest -4..4. Leave the faintest swords undecided.
    yy, xx = np.indices((90, 90))
    band = (yy > 20) & (yy < 75)
    sword = blue[band & (abs(yy + xx - 89) < 11)]
    other = blue[band & (abs(yy - xx) < 11)]
    return bool(other.mean() - sword.mean() > minimum)


def early_rolls(rgb: np.ndarray) -> bool:
    digit = rgb[1059:1107, 2361:2382].min(axis=2) > 170
    top = digit[:8].sum(axis=1).max()
    middle = digit[16:32].sum(axis=1).max()
    # 4 has a full crossbar and narrow top. The right curve of 3 is
    # narrower in the lower half than the left stem and baseline of 2.
    return bool(
        (490 <= digit.sum() <= 545 and top <= 9 and middle >= 19)
        or (590 <= digit.sum() <= 635 and top >= 19 and middle >= 12 and digit[30:41].sum(axis=1).max() >= 11)
    )


def has_spare_roll(rgb: np.ndarray) -> bool:
    # The remaining count is a 21x48 fixed glyph on this client. Whole-frame
    # OCR read 2 as "21". Require broad top and middle strokes (2/3/5).
    glyph = rgb[1059:1107, 2361:2382].min(axis=2) > 170
    if early_rolls(rgb):
        return True
    if 475 <= glyph.sum() <= 720 and (glyph[:8].sum(axis=1) >= 17).sum() >= 3 and glyph[16:32].sum(axis=1).max() >= 12:
        return True
    return extra_rolls(rgb) >= 2


def extra_rolls(rgb: np.ndarray) -> int:
    # Extra rolls carry over. The blue plus and its digit are independent
    # of the red zero above. Use only the observed middle strokes of 2/3/4.
    r, g, b = rgb[1125:1172, 2370:2430].astype(np.int16).transpose(2, 0, 1)
    mask = (b - r > 54) & (b > 125) & (b - g > 27)
    if mask[22:30, 10:31].sum(axis=1).max() < 17 or mask[15:37, 17:25].sum(axis=0).max() < 20:
        return 0
    if not 210 <= mask[9:38, 33:49].sum() <= 265:
        return 0
    middle = tuple(mask[20:27, 33:49].sum(axis=1))
    return {
        (7, 9, 10, 9, 9, 7, 5): 2,
        (8, 8, 8, 5, 5, 5, 5): 3,
        (10, 11, 13, 13, 13, 13, 13): 4,
    }.get(middle, 0)


def temptation(img: Image.Image, obs: Observation) -> Observation:
    """Offer 3 has no die cost in the measured 2/1/free/decline layout."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
    blue = rgb[:, :, 2] - rgb[:, :, 0]
    selected = ""
    if (blue[1165:1240, 2070:2400] > 80).mean() > 0.5:
        targets = [
            x
            for x in (1547, 2042)
            if all((blue[540:1030, x + offset : x + offset + 35] > 36).mean() > 0.24 for offset in (-229, 194))
        ]
        if len(targets) == 1:
            selected = f"{targets[0]},600"
        else:
            return Observation("blocked", obs.words)
    charges = []
    for x in (558, 1052, 1547):
        r, g, b = rgb[300:367, x - 95 : x + 95].transpose(2, 0, 1)
        charges.append(((r > 90) & (g < 45) & (b < 45)).sum())
    # The second portrait is only eligible for a known same-sinner upgrade
    # in the temporary party. Unknown replacements retain the current team.
    lower = (rgb[755:1015, 1389:1705].max(axis=2) > 93).mean()
    replacement = lower > 0.08 and all(
        any(w.text == label and abs(w.x - 1547) < 46 and abs(w.y - y) < 20 and w.score >= floor for w in obs.words)
        for label, y, floor in (
            ("G公司部长奥提斯", 642, 0.94),
            ("蜘蛛巢中指父辈奥提斯", 908, 0.94),
            ("同步2阶段的人格+E.G.O", 424, 0.94),
        )
    )
    free = (
        min(charges[:2]) > 300
        and charges[2] < 20
        and (rgb[460:675, 1387:1707].max(axis=2) > 93).mean() > 0.1
        and (lower < 0.01 or replacement)
        and any(
            w.text.startswith("构筑力+")
            and w.text[4:].isdigit()
            and int(w.text[4:]) > 0
            and abs(w.x - 1547) < 60
            and abs(w.y - 1068) < 24
            and w.score > 0.93
            for w in obs.words
        )
    )
    return Observation(
        "tempt_ready" if selected else "tempt", obs.words, selected, eligible=((1547, 600),) if free else ()
    )


def analysis_slots(img: Image.Image, obs: Observation) -> Observation:
    # Tier III often reads as II and tier I as an empty suffix. Count gold strokes.
    rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
    picks = []
    for y in (570, 978):
        for x in (786, 1093, 1400, 1706, 2014, 2321):
            label = next(
                (w.text for w in obs.words if abs(w.x - x) < 39 and abs(w.y - y + 46) < 16 and w.score > 0.93), None
            )
            if not label or not any(
                w.text.startswith("异想解析") and abs(w.y - y) < 14 and abs(w.x - x) < 54 for w in obs.words
            ):
                continue
            r, g, b = rgb[y - 15 : y + 15, x + 13 : x + 60].transpose(2, 0, 1)
            bars = (r > 190) & (g > 110) & (b < 90)
            cols = np.flatnonzero(bars.sum(axis=0) >= 11) + 13
            if 2 <= len(cols) <= 5 and 27 <= cols.min() <= cols.max() <= 36 and 50 <= bars.sum() <= 130:
                picks.append((label != "魔弹", x, y - 146))
    blue = rgb[:, :, 2] - rgb[:, :, 0]
    selected = [
        (x, y - 146)
        for x in (786, 1093, 1400, 1706, 2014, 2321)
        for y in (570, 978)
        if all((blue[y - 327 : y + 14, x + d : x + d + 16] > 55).mean() > 0.18 for d in (-149, 131))
    ]
    eligible = tuple((x, y) for _, x, y in sorted(picks))
    if selected:
        if (
            len(selected) == 1
            and selected[0] in eligible
            and (blue[1270:1360, 2220:2430] > 80).mean() > 0.5
            and (debit := (shard_digit(rgb, 1255), shard_digit(rgb, 1351, True))) in {(4, 2), (2, 0)}
        ):
            x, y = selected[0]
            return Observation("analysis_ready", obs.words, f"{x},{y}", selected=debit)
        return Observation("blocked", obs.words)
    return Observation("analysis", obs.words, str(shard_digit(rgb, 1303)), eligible=eligible)


def shard_digit(rgb: np.ndarray, x: int, red: bool = False) -> int:
    # The full OCR read joins the arrow and balance or drops the current
    # balance. Compare two fixed-size glyphs, white before and red after.
    r, g, b = rgb[109:158, x - 10 : x + 11].transpose(2, 0, 1)
    ink = (r > 145) & (((g < 118) & (b < 118)) if red else ((g > 145) & (b > 145)))
    cells = ink.reshape(7, 7, 3, 7).mean(axis=(1, 3))
    glyph = "".join("1" if v > 0.4 else "0" for v in cells.ravel())
    if glyph == ("111101101101101111111" if red else "111101101101101101110"):
        return 0
    return {"100100101111001001001": 4, "111101001110100100111": 2}.get(glyph, -1)
