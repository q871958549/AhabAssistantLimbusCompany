"""Pure rules for the optional Hollow / Fell Bullet Hard 5 lineup."""
from __future__ import annotations

import numpy as np

HOLLOW = "空洞"
FELL_BULLET = "凶弹"
BOSS_PAIR = "浮士德与李箱"
PRIDE_PAIR = "李箱与浮士德"
FORMATION_NUMBER = 9
_OWNERS = {HOLLOW: (1,), FELL_BULLET: (0, 4), BOSS_PAIR: (1, 0), PRIDE_PAIR: (0, 1)}
_BASE = {HOLLOW: "表象放射器", FELL_BULLET: "乌瞰刀"}


def is_trial(mode: str, team: int, preset: str, *, explicit: bool, fresh: bool, saved: dict | None) -> bool:
    """Keep the alternate farm, the resource gate and existing saves independent of the trial."""
    if (mode, team, preset) != ("farm_hard", 1, "value"):
        return False
    if fresh:
        return explicit and saved is None
    return bool(saved and saved.get("farm_profile") == "hollow" and saved.get("formation_number") == FORMATION_NUMBER
                and (saved.get("mode"), saved.get("team"), saved.get("starlight_preset")) == (mode, team, preset))


def _entered(route: dict | None, kind: str) -> bool:
    if not isinstance(route, dict):
        return False
    direction = route.get("direction")
    options, path = route.get("available"), route.get("path")
    return (route.get("enter_clicked") is True and direction in ("U", "M", "D")
            and isinstance(options, dict) and options.get(direction) == kind
            and isinstance(path, list) and path[:1] == [kind])


def lineup_plan(floor: int, route: dict | None) -> tuple[str | None, bool]:
    """Choose a lineup and flag a visible shortfall before any on-entry grants."""
    if type(floor) is not int or not 1 <= floor <= 5:
        return None, False
    if _entered(route, "normal_battle"):
        # Ring Faust has no Pride attack. Index Yi Sang's S2 can fund
        # the next Hollow. Grand Welcome may cover the cost on entry.
        counts = route.get("map_sins")
        pride = counts.get("pride") if isinstance(counts, dict) else None
        if (type(pride) is int and 0 <= pride < 2 and route.get("grand_welcome_seen") is False
                and type(route.get("map_alive")) is int and route["map_alive"] == 12):
            return PRIDE_PAIR, True
        return HOLLOW, False
    if not _entered(route, "boss"):
        return HOLLOW, False
    if floor == 1:
        # Solo Faust restarted the Long-Legs encounter on turns 3 and 4.
        # Keep her first and add the other levelled unit without overclocking.
        return BOSS_PAIR, False
    if floor not in (4, 5):
        return HOLLOW, False
    counts = route.get("map_sins")
    if isinstance(counts, dict) and any(type(counts.get(name)) is int and 0 <= counts[name] < cost
                                        for name, cost in (("wrath", 2), ("pride", 6))):
        return HOLLOW, True
    return FELL_BULLET, False


def choose_lineup(floor: int, route: dict | None) -> str | None:
    return lineup_plan(floor, route)[0]


def order_for(ego: str) -> list[int]:
    order = [0] * 12
    for rank, slot in enumerate(_OWNERS[ego], 1):
        order[slot] = rank
    return order


def verified_slots(slots: set[int], count: int | None, ego: str) -> bool:
    expected = set(_OWNERS[ego])
    return slots == expected and count in (None, len(expected))


def second_floor_pair(floor: int, route: dict | None, slots: set[int], count: int | None,
                      *, missed: bool, solo_restarts: int) -> bool:
    """A missed F1 opening can keep a duo. Adding Yi Sang requires two F2 restarts."""
    if floor != 2 or not _entered(route, "normal_battle") or type(count) is not int:
        return False
    # The recorded F2 solo fight took 617.69 s across three attempts.
    # A second deployment read can already contain both verified slots.
    repeated = type(solo_restarts) is int and solo_restarts >= 2
    if not ((missed or repeated) and verified_slots(slots, count, BOSS_PAIR)
            or repeated and verified_slots(slots, count, HOLLOW)):
        return False
    reserves = route.get("map_sins")
    pride = reserves.get("pride") if isinstance(reserves, dict) else None
    return (type(pride) is int and 2 <= pride <= 9 and route.get("grand_welcome_seen") is False
            and type(route.get("map_alive")) is int and route["map_alive"] == 12)


def exact_ego_target(rows: list[dict], ego: str) -> tuple[int, int] | None:
    """The 1440p wheel shows names on a band below the art. Require a matching base and one other card."""
    if ego not in _BASE:
        return None
    texts = [row["text"].replace(" ", "") for row in rows]
    if not any("侵蚀" in t or "更多信息" in t for t in texts):
        return None
    if ego == HOLLOW:
        # The localized card includes its French name. A skill description
        # can say "[无法拼点]" below the card, even when the wheel is usable.
        aliases = [i for i, text in enumerate(texts)
                   if text.replace("（", "(").replace("）", ")").lower() == "空洞(letrou)"]
        captions = [i for i, text in enumerate(texts) if text == "[无法拼点]"]
        if aliases or captions:
            names = aliases + [i for i, text in enumerate(texts) if text == HOLLOW]
            if len(names) != 1 or len(captions) > 1:
                return None
            card = rows[names[0]]
            x, y = card["cx"], card["cy"]
            if not any(text in ("侵蚀概率", "更多信息") and (r.get("score") or 0) >= .90
                       and abs(r["cx"] - x) <= 180 and 250 <= r["cy"] <= 390
                       for r, text in zip(rows, texts)):
                return None
            texts[names[0]] = HOLLOW
            if captions:
                caption = rows[captions[0]]
                if not ((caption.get("score") or 0) >= .90 and abs(caption["cx"] - x) <= 150
                        and 825 <= caption["cy"] <= 960 and 120 <= caption["cy"] - y <= 230):
                    return None
                texts[captions[0]] = ""
    if any(word in "".join(texts) for word in ("不足", "无法", "取消", "放弃", "购买", "确认", "重试", "终止")):
        return None

    def centers(name: str) -> list[int]:
        return [row["cx"] for row, text in zip(rows, texts) if text == name and (row.get("score") or 0) >= .90
                and 580 <= row["cy"] <= 825 and 320 <= row["cx"] <= 2240]

    base, named = centers(_BASE[ego]), centers(ego)
    if len(base) != 1 or len(named) != 1 or abs(base[0] - named[0]) < 270:
        return None
    return named[0], 420


def hollow_overclock_target(frame: np.ndarray, rows: list[dict], before: tuple[int, int]) -> tuple[int, int] | None:
    """Identify the post-hold red Hollow card, never its regular or dimmed face."""
    if (not isinstance(frame, np.ndarray) or frame.shape != (1440, 2560, 3) or frame.dtype != np.uint8
            or blocked_ui(rows) or before[1] != 420):
        return None
    target = exact_ego_target(rows, HOLLOW)
    if not target or abs(target[0] - before[0]) > 20 or abs(target[0] - 1574) > 48:
        return None
    x = target[0]
    # At 1440p the post-hold title loses "(le trou)" and the attack
    # description replaces the old unclashable description below it.
    for label, dx, y in (("表象放射器", -633, 695), (HOLLOW, 0, 697), ("OVERCLOCK", -4, 600),
                         ("[无差别攻击]", -77, 877), ("随机指定目标", -73, 908), ("抗性信息", -910, 1130)):
        tokens = [r for r in rows if r["text"].replace(" ", "") == label]
        if (len(tokens) != 1 or not .90 <= (tokens[0].get("score") or 0) <= 1
                or abs(tokens[0]["cx"] - x - dx) > 30 or abs(tokens[0]["cy"] - y) > 14):
            return None
    if not any(r["text"] == "侵蚀概率" and abs(r["cx"] - x + 96) <= 25
               and abs(r["cy"] - 346) <= 12 and .90 <= (r.get("score") or 0) <= 1 for r in rows):
        return None
    # The live panel had 42–57% orange along each rim and a red warning
    # with 30% pale lettering. The original blue card had no such rim.
    for band in (frame[394:762, x-208:x-186], frame[394:762, x+230:x+252], frame[1011:1027, x-164:x+196]):
        b, g, r = band.transpose(2, 0, 1)
        if ((r > 208) & (g > 105) & (g < 230) & (b < 98)).mean() < .22:
            return None
    b, g, r = frame[387:629, x-124:x+116].astype(np.int16).transpose(2, 0, 1)
    red = (r > 175) & (r > g+46) & (r > b+48)
    pale = (r > 190) & (g > 160) & (b > 149)
    return target if red.mean() > .35 and pale.mean() > .12 else None


def blocked_ui(rows: list[dict]) -> bool:
    text = "".join(row["text"] for row in rows).replace(" ", "").upper()
    return any(word in text for word in ("是否", "确认", "确定", "取消", "放弃", "购买", "终止", "服务器", "重试", "CONNECTING"))


def roster_matches(rows: list[dict], *, deployment: bool = False) -> bool:
    """Verify the active roster at 2560x1440. Only the deployment view can start a trial."""
    buttons = [r for r in rows if r["text"] == "确认" and 2180 < r["cx"] < 2410
               and 1110 < r["cy"] < 1250 and (r.get("score") or 0) >= .9]
    if len(buttons) > 1 or (deployment and not buttons) or blocked_ui([r for r in rows if r not in buttons]):
        return False
    # The selected title is above the first card (510, 250). Entries in
    # the scrolling team list are at x=260, including the same team name.
    headers = [r for r in rows if 410 <= r["cx"] <= 900 and 207 <= r["cy"] <= 287]
    if (len(headers) != 1 or headers[0]["text"].replace(" ", "") != f"编队#{FORMATION_NUMBER}"
            or not .90 <= (headers[0].get("score") or 0) <= 1):
        return False

    def at(text: str, x: int, y: int, radius: int) -> bool:
        return sum(abs(r["cx"]-x) <= radius and abs(r["cy"]-y) <= 32
                   and .83 <= (r.get("score") or 0) <= 1
                   and r["text"].upper().replace(" ", "").replace(".", "") == text for r in rows) == 1

    # Both team 2 and team 9 carry the same first two identities. Check
    # each named card against its own level line, not a nearby 65.
    for name, x in (("食指父辈", 633), ("环指子辈", 894)):
        if not at(name, x, 629, 70) or not at("LV65", x + 28, 556, 70):
            return False
    # The second Fell Bullet slot is Meursault. Its neighbors may also
    # be LCB identities, so only the fifth column establishes the partner.
    return not deployment or (at("LCB", 1724, 594, 70) and at("罪人", 1721, 627, 70))


def first_attempt(marker: tuple[int, int, int] | None, layout: list[bool] | None, ego: str | None) -> bool:
    """Only the opening turn, before bonus actions, has a predictable one- or two-person bar."""
    return bool(ego in _BASE and marker and marker[0] == 1 and marker[2] == 1
                and layout == [True] * len(_OWNERS[ego]))
