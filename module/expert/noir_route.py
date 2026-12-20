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
    funds = route.get("pack_funds")
    if (
        route.get("path") == ["boss"]
        and route.get("enter_clicked") is True
        and route.get("map_alive") == 12
        and type(funds) is int
        and 0 <= funds <= 99999
    ):
        return funds
    return None


def goal_for(
    floor: int, title: str, inventory: list[str], funds: int | None, rule: dict | None, learned: float, *, proven: bool
) -> str | None:
    """Exact names only. Never cancel a retry/defeat veto or infer a receipt from a title."""
    if rule and not (rule.get("min_safe_floor", 99) <= floor <= rule.get("max_safe_floor", 0)):
        return None
    if 11 <= floor <= 15 and title in _DEEP and not learned:
        if rule and rule.get("lethal_unbreakable") is not False:
            return None
        if floor == 15 and title != "精灵童话" and not proven:
            return None
        return _DEEP[title] if _DEEP[title] not in inventory else None
    if (
        not 6 <= floor <= 10
        or not rule
        or funds is None
        or funds < _MIN_ROUTE_COST
        or learned > 24
        or not special_keyword(title, inventory)
    ):
        return None
    # In-range WARP still contains lethal unbreakable attacks. Do not promote it
    # without prior same-floor success or the opening shield.
    if rule.get("lethal_unbreakable") is not False and (not proven or "第一类永动机" not in inventory):
        return None
    return RERUN_TARGETS[title][1]


def costly_final_pack(floor: int, name: str) -> bool:
    return floor >= 14 and (name in {"刁蛮的顾客", "5号线"} or name.startswith("6号线"))
