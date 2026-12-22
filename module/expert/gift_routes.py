"""Named observations for the two endless cores. These are not live inventory or click authorizations."""
from __future__ import annotations

import json
from functools import cache

from module.expert import DEFAULT_KB_PATH

CORE_NAMES = ("血雾", "第一类永动机")
NOIR_CORES = ("第一类永动机", "暴雨")
CHARGE_ALTERNATIVE = "第五类永动机"


@cache
def _recipes() -> dict[str, tuple[str, ...]]:
    try:
        cargo = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))
        return {r["result_name"]: tuple(r["ingredients"]) for r in cargo["recipes"]
                if r["archetype"] in ("bleed", "charge", "tremor")}
    except (KeyError, ValueError, TypeError, OSError):
        return {}


def core_progress(observed: list[str], *, include_alternative: bool = False, noir: bool = False) -> dict[str, dict]:
    """Expand intermediate ingredients only until the observed name of that intermediate."""
    seen = {s.strip().rstrip("+") for s in observed if isinstance(s, str)}
    recipes = _recipes()

    def unseen(name: str, parents: set[str]) -> list[str]:
        if name in seen:
            return []
        if name not in recipes or name in parents:
            return [name]
        return [part for ing in recipes[name] for part in unseen(ing, parents | {name})]

    names = NOIR_CORES if noir else CORE_NAMES
    if include_alternative:
        names = (*names, CHARGE_ALTERNATIVE)
    return {name: dict(seen=name in seen, unseen=unseen(name, set())) for name in names}


def noir_charge_finisher(observed: list[str]) -> str | None:
    """Rank one existing Charge offer, never infer stock or change the roll budget."""
    view = core_progress(observed, include_alternative=True, noir=True)
    if not all(view[core]["seen"] for core in NOIR_CORES):
        return None
    gap = view[CHARGE_ALTERNATIVE]["unseen"]
    if len(gap) == 1 and gap[0] in {"简历", "避雷针", "不间断电源装置", "微型电线杆"}:
        return gap[0]
    return None


def keyword_order(observed: list[str], *, noir: bool = False) -> tuple[str, str]:
    """Prefer a near-complete recipe on a tie for funds. Keep both keywords eligible."""
    view = core_progress(observed, include_alternative=True, noir=noir)
    if noir:
        charge, tremor = (view[n] for n in NOIR_CORES)
        # Finish the last visible gap. An equally close Charge core has priority.
        if not tremor["seen"] and (charge["seen"] or (
                len(tremor["unseen"]) == 1 < len(charge["unseen"])
                and len(view[CHARGE_ALTERNATIVE]["unseen"]) != 1)):
            return "tremor", "charge"
        return "charge", "tremor"
    bleed, charge = (view[n] for n in CORE_NAMES)
    fallback = view[CHARGE_ALTERNATIVE]
    # The T-5 path can break a tie only if both main recipes still need
    # multiple inputs. Do not divert rolls from one remaining T-1 or Mist part.
    if (len(bleed["unseen"]) > 1 and len(charge["unseen"]) > 1
            and CHARGE_ALTERNATIVE in _recipes() and len(fallback["unseen"]) == 1):
        return "charge", "bleed"
    # One remaining named input is the only actionable lead. No sightings
    # or two equally promising recipes keep the default bleed-first order.
    if (not charge["seen"] and charge["unseen"] and
            (bleed["seen"] or not bleed["unseen"] or len(charge["unseen"]) == 1 < len(bleed["unseen"]))):
        return "charge", "bleed"
    return "bleed", "charge"


def refresh_order(observed: list[str], floor: int | None, previous: str | None, *, noir: bool = False) -> tuple[str, str]:
    """Rotate the first roll across short visits, without reordering visible purchases."""
    view = core_progress(observed, include_alternative=True, noir=noir)
    # In the Green Forest run the shop finished T-5 at F10,
    # but the next five single rolls stayed on Charge.
    # An empty T-1 shopping list is not a receipt.
    # Rotate only a verified previous target, leaving the shelf order intact.
    if (noir and type(floor) is int and 11 <= floor <= 15 and previous in ("charge", "tremor")
            and view["暴雨"]["seen"] and view[CHARGE_ALTERNATIVE]["seen"]
            and not view["第一类永动机"]["unseen"]):
        return ("tremor", "charge") if previous == "charge" else ("charge", "tremor")
    if (type(floor) is not int or not 1 <= floor <= 15
            or any(len(view[name]["unseen"]) < 2 for name in (NOIR_CORES if noir else CORE_NAMES))
            or (CHARGE_ALTERNATIVE in _recipes() and len(view[CHARGE_ALTERNATIVE]["unseen"]) == 1)):
        return keyword_order(observed, noir=noir)
    # An earlier runner may have no keyword history. Even floors give the
    # secondary recipe a turn until a confirmed refresh is available.
    first, second = ("charge", "tremor") if noir else ("bleed", "charge")
    if previous == first or (previous is None and floor % 2 == 0):
        return second, first
    return first, second


def confirmed_keyword_roll(before: int | None, after: int | None, quote: int | None, changed: bool) -> bool:
    """Verify the roll, not its results. A free roll also needs a different shelf."""
    return (all(type(x) is int and 0 <= x <= 99999 for x in (before, after, quote))
            and before - after == quote and (quote > 0 or changed is True))


def material_targets(observed: list[str], *, noir: bool, farm: bool,
                     finishing_only: bool = False) -> dict[str, set[str]]:
    """Match the ingredient's own badge, which may differ from the output's."""
    view = core_progress(observed, noir=noir, include_alternative=farm)
    systems = ("charge", "tremor") if noir else ("bleed", "charge")
    needed = {system: set(view[core]["unseen"]) for system, core in zip(systems, view)}
    if finishing_only:
        needed = {system: names if len(names) == 1 else set() for system, names in needed.items()}
    if noir and "黏性淤浆" in needed["tremor"]:
        needed["tremor"].remove("黏性淤浆")
        needed["pierce"] = {"黏性淤浆"}
    if (farm and len(view["第一类永动机"]["unseen"]) > 1 and len(view[CHARGE_ALTERNATIVE]["unseen"]) == 1):
        needed["charge"].update(view[CHARGE_ALTERNATIVE]["unseen"])
    return needed


def missing_pack_materials(observed: list[str], offers: list[list[dict]], *, noir: bool = False,
                           farm: bool = False) -> list[list[str]]:
    """Names on eligible cards are hints only. Never mutate the acquisition ledger."""
    needed = material_targets(observed, noir=noir, farm=farm)
    return [
        sorted({name for offer in lane if offer.get("owned") is False
                and isinstance(name := offer.get("ingredient"), str)
                and name in needed.get(offer.get("system"), ())})
        for lane in offers
    ]


# Pack-specific two-piece recipes. Keep these separate from universal three-piece cores.
# Only a live selection and an acquisition screen prove inventory and production.
RERUN_PAIRS = {
    "永动伺服电机": ("心脏反应模块", "义体关节伺服电机"),
    "过度充能电池": ("生物发电电池", "血液结晶"),
    "怀表：Type E": ("锈蚀的指针", "银色的表壳"),
    "怀表：Type Y": ("蚀刻的指针", "褪色的表壳"),
    "怀表：Type P": ("锈蚀的指针", "褪色的表壳"),
    "怀表：Type L": ("蚀刻的指针", "银色的表壳"),
    "自动式关节": ("义体关节伺服电机", "生物发电电池"),
    "心动力宝石": ("心脏反应模块", "血液结晶"),
}
RERUN_TARGETS = {
    "WARP快车谋杀案复刻": ("charge", "永动伺服电机"),
    "时间杀人时间复刻": ("tremor", "怀表：Type E"),
}


def special_pairs(observed: list[str]) -> tuple[str, ...]:
    """Reserve disjoint pairs in priority order without double counting consumed materials."""
    seen = {g.strip().rstrip("+") for g in observed if isinstance(g, str)}
    for result, pair in RERUN_PAIRS.items():
        if result in seen:
            seen.difference_update(pair)
    planned = []
    for result, pair in RERUN_PAIRS.items():
        if result not in seen and seen.issuperset(pair):
            planned.append(result)
            seen.difference_update(pair)
    return tuple(planned)


def special_keyword(title: str, observed: list[str]) -> str | None:
    route = RERUN_TARGETS.get(title)
    if route and route[1] not in observed and route[1] not in special_pairs(observed):
        return route[0]
    return None


@cache
def _reward_names() -> frozenset[str]:
    try:
        catalogue = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))
        return frozenset(g["name"] for g in catalogue["gifts"] if g["name"])
    except (KeyError, ValueError, TypeError, OSError):
        return frozenset()


def visible_reward_tier(cards: list[dict], screenshot: object, owned: list[str]) -> int | None:
    """Recover a higher printed tier on a free page, never transfer a neighbor's tier."""
    import numpy as np
    from PIL import Image

    if (not isinstance(screenshot, Image.Image) or screenshot.size != (2560, 1440)
            or screenshot.mode not in ("L", "RGB", "RGBA") or len(cards) != 3):
        return None
    names = [card.get("gift_name") for card in cards]
    if (not all(isinstance(name, str) and name in _reward_names() for name in names)
            or len(set(names)) != 3):
        return None
    seen = {name.strip().rstrip("+").strip() for name in owned if isinstance(name, str)}
    fresh = False
    for i, (card, title) in enumerate(zip(cards, names)):
        label, pos = card.get("trial_text"), card.get("button")
        if (card.get("has_trial") is not False or card.get("gift_tier") != 2
                or not isinstance(label, str) or "苦难" in label or "敌方等级" in label
                or label.count("获得E.G.O饰品") != 1 or not isinstance(pos, (list, tuple)) or len(pos) != 2):
            return None
        text = label.removeprefix("已持有\n")
        heading = f"获得E.G.O饰品\n{title}\n"
        if not text.startswith(heading) or not text[len(heading):].strip() or "已持有" in text:
            return None
        fresh |= label == text and title not in seen

        # Same three fixed anchors as the ownership badges. The four-card trial row is higher.
        x = 553 + i*529
        if (any(not isinstance(n, (int, float, np.integer, np.floating)) for n in pos)
                or not abs(float(pos[0])-x) <= 18 or not abs(float(pos[1])-720) <= 24):
            return None
        # F4 rerun: the white III has 34px strokes, 3–5px wide and 10px apart.
        # Reject extra ink, joined strokes, truncated numerals and the adjacent artwork.
        patch = np.asarray(screenshot.crop((x+157, 437, x+196, 479)).convert("L"))
        ink = patch > 155
        edges = np.diff(np.r_[0, ink.sum(axis=0) >= 30, 0])
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        if (len(starts) != 3 or np.max(abs(starts - [12, 22, 32])) > 1
                or not np.all((ends-starts >= 3) & (ends-starts <= 5))):
            return None
        for left, right in zip(starts, ends):
            if not ink[5:37, left+1:right-1].all():
                return None
            ink[3:39, left:right] = False
        if ink.any():
            return None
    # If all three are duplicates, keep the existing material preference.
    return 3 if fresh else None


# Only break an existing tie. In particular, a useful effect cannot offset a harder trial.
_FREE_EFFECTS = {
    "便携式急救包": ("体力不高于50%", "友方单位恢复其体力上限25%的体力"),
    "异想狩猎": ("集中遭遇战开始时", "使全体友方单位获得2层伤害强化"),
    "星象盘碎片": ("暴食以外属性的E.G.O技能", "随机获得1个E.G.O资源"),
}


def free_gift_tie(ranked: list[dict], choices: list[dict], owned: list[str]) -> dict | None:
    """First place was determined by card position on the free three-gift screen."""
    if (len(ranked) != 3 or len(choices) != 3
            or any(type(r.get("index")) is not int for r in ranked)
            or {r["index"] for r in ranked} != {0, 1, 2}
            or len({c.get("gift_name") for c in choices}) != 3):
        return None
    top = ranked[0]
    fallback = top.get("gift_name")
    if (fallback not in ("强压的重担", "试用计划指南", "预约优惠券", "包装缎带")
            or type(top.get("net_score")) not in (float, int) or top["net_score"] <= 0):
        return None
    for row in ranked:
        card = choices[row["index"]]
        text, title = card["trial_text"], card["gift_name"]
        if (not title or title != row.get("gift_name") or "苦难" in text or "敌方等级" in text
                or not text.removeprefix("已持有\n").startswith(f"获得E.G.O饰品\n{title}\n")
                or row.get("threat_penalty") != 0):
            return None
    seen = {s.strip().rstrip("+") for s in owned if isinstance(s, str)}
    for name, effects in _FREE_EFFECTS.items():
        if name in seen or (fallback == "包装缎带" and name != "便携式急救包"):
            continue
        for row in ranked[1:]:
            text = choices[row["index"]]["trial_text"].replace("\n", "")
            if (row["gift_name"] == name and row.get("net_score") == top["net_score"]
                    and choices[row["index"]]["gift_tier"] == choices[top["index"]]["gift_tier"]
                    and "已持有" not in text and all(e in text for e in effects)):
                return row
    return None
