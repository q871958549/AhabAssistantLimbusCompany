"""Noir pack opportunities. Only the map can supply the preceding floor's spending context."""

from __future__ import annotations

from module.expert.gift_routes import RERUN_TARGETS, special_keyword

# A rerun can take several purchases. Use the rich-shop boundary for routing only.
# Every purchase must still check the current shelf price and balance.
_MIN_ROUTE_COST = 1000
_DEEP = {"即刻处刑时间": "中指规矩", "仲春夜之梦2": "全队续航", "精灵童话": "充能循环"}


def preboss_funds(ledger, floor: int) -> int | None:
    routes = getattr(ledger, "floors", {}).get(floor - 1, {}).get("routes") or []
    if not routes:
        return None
    route = routes[-1]
    if "post_alive" in route and route["post_alive"] != 12:
        return None
    funds = route.get("post_funds", route.get("pack_funds"))
    if (
        route.get("path") == ["boss"]
        and route.get("enter_clicked") is True
        and route.get("map_alive") == 12
        and type(funds) is int
        and 0 <= funds <= 99999
    ):
        return funds
    return None


def assess_offer(
    floor: int, title: str, inventory: list[str], funds: int | None, rule: dict | None, learned: float, *, proven: bool
) -> tuple[str | None, str]:
    """Report the first gate on the special-route bonus, not a verdict on the underlying pack."""
    if rule and not (rule.get("min_safe_floor", 99) <= floor <= rule.get("max_safe_floor", 0)):
        return None, "unsafe_floor"
    if title == "精灵童话" and floor != 15:
        return None, "final_only"
    if 11 <= floor <= 15 and title in _DEEP:
        if learned:
            return None, "history_risk"
        if rule and rule.get("lethal_unbreakable") is not False:
            return None, "unsafe_battle"
        if floor == 15 and title != "精灵童话" and not proven:
            return None, "no_clear"
        if _DEEP[title] in inventory:
            return None, "core_seen"
        return _DEEP[title], "eligible"
    if not 6 <= floor <= 10 or title not in RERUN_TARGETS:
        return None, "outside_route"
    if not rule:
        return None, "rule_unknown"
    if funds is None:
        return None, "funds_unknown"
    if funds < (_PAIR_BUDGET if title == "时间杀人时间复刻" and _mature(inventory) else _MIN_ROUTE_COST):
        return None, "funds_low"
    if learned > 24:
        return None, "history_risk"
    target = RERUN_TARGETS[title][1]
    if not special_keyword(title, inventory):
        return None, "core_seen" if target in inventory else "pair_seen"
    if rule.get("lethal_unbreakable") is not False:
        if not proven:
            return None, "no_clear"
        if "第一类永动机" not in inventory:
            return None, "no_shield"
    return target, "eligible"


def goal_for(
    floor: int, title: str, inventory: list[str], funds: int | None, rule: dict | None, learned: float, *, proven: bool
) -> str | None:
    return assess_offer(floor, title, inventory, funds, rule, learned, proven=proven)[0]


def costly_final_pack(floor: int, name: str) -> bool:
    # Two observed readings of the first glyph on the F14/F15 cards.
    # Use them only for the cost tie-break, never as a save or win/loss identity.
    return floor >= 14 and (name in {"刁蛮的顾客", "寸蛮的顾客", "习蛮的顾客", "5号线"} or name.startswith("6号线"))


# Both Type E materials list at 180. Ring-fence another 240 for a roll
# and recovery. This is a routing threshold only, never a purchase receipt.
_PAIR_BUDGET = 2 * 180 + 240


def _mature(inventory: list[str]) -> bool:
    return {"第一类永动机", "暴雨"}.issubset(inventory)


def special_materials(floor: int, pack: tuple[int, str] | None, inventory: list[str]) -> dict[str, set[str]]:
    """Only the confirmed current rerun unlocks priority for its named parts."""
    from module.expert.gift_routes import RERUN_PAIRS

    if not pack or pack[0] != floor or not (key := special_keyword(pack[1], inventory)):
        return {}
    pair = RERUN_PAIRS[RERUN_TARGETS[pack[1]][1]]
    missing = set(pair).difference(item.rstrip("+") for item in inventory)
    return {key: missing} if missing else {}


def route_reserve(floor: int | None, pack: tuple[int, str] | None, inventory: list[str]) -> int:
    """Save for the next opportunity only after both universal cores are observed."""
    if (type(floor) is not int or not 5 <= floor <= 9 or not pack or pack[0] != floor
            or pack[1] in RERUN_TARGETS or not _mature(inventory)):
        return 0
    return _PAIR_BUDGET if any(special_keyword(title, inventory) for title in RERUN_TARGETS) else 0

def track_offer(title: str) -> bool:
    return title in _DEEP or title in RERUN_TARGETS


def offer_priority(title: str) -> int:
    # Change order only for qualifying equal-score choices. Keep higher scores first.
    return {"即刻处刑时间": 0, "WARP快车谋杀案复刻": 0,
            "仲春夜之梦2": 1, "精灵童话": 1}.get(title, 2)


def pack_key(name: str) -> str:
    """Only alias the three observed customer readings, never store the alias as a save title."""
    return "刁蛮的顾客" if name in {"寸蛮的顾客", "习蛮的顾客"} else name


def final_cost(name: str, retries: dict, stalls: set, history: float, tier_risk: float) -> float:
    """Separate a same-team F15 retry at the time limit from cross-floor advice."""
    key = pack_key(name)
    attempts = max((n for (f, title), n in retries.items() if f == 15 and pack_key(title) == key), default=0)
    if attempts <= 0 or not any(f == 15 and pack_key(title) == key for f, title in stalls):
        return 0.
    # A retry plus a full timeout costs more than the observed three-point history gap.
    # Do not bridge the danger gap to a known lethal encounter.
    return min(24., 8. + 4. * attempts + min(4., max(0., history) / 4)) if tier_risk >= -100 else 0.


def recipe_credit(name: str, inventory: list[str], proven: bool) -> float:
    """Opportunity value after goal_for checked route, reserves, survival and acquisition."""
    if name not in RERUN_TARGETS or "第一类永动机" not in inventory:
        return 0.
    if name == "WARP快车谋杀案复刻":
        return 22. if proven else 0.
    return 15. if "暴雨" in inventory or "第五类永动机" in inventory else 0.


def final_purchase(name: str, source: str, system: str | None, *, noir: bool) -> bool:
    """The last shelf follows skill search. Require an immediate combat use or a named recipe."""
    from module.expert.hard_farm import _catalogue

    if not name or name in {"试用计划指南", "新品小册", "预约优惠券", "翻新的商品", "贵宾卡",
                            "盛情款待", "赤红纠缠", "白棉花", "剧毒外皮"}:
        return False
    if name in {"保密协议", "中指规矩", "便携式急救包", "采血包", "紧握的雕像", "口袋助记卡",
                "绝缘子", "物理屏蔽力场", "解除限制的除颤仪", "锈蚀的纪念币", "充能循环"}:
        return True
    if source == "priority":
        return True
    archetype = _catalogue().get(name)
    team = ("charge", "tremor") if noir else ("bleed", "charge")
    return archetype in team and (source == "tier" or (source == "keyword" and system == archetype))
