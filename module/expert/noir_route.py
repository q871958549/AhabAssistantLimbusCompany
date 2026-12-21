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


def goal_for(
    floor: int, title: str, inventory: list[str], funds: int | None, rule: dict | None, learned: float, *, proven: bool
) -> str | None:
    """Exact names only. Never cancel a retry/defeat veto or infer a receipt from a title."""
    if rule and not (rule.get("min_safe_floor", 99) <= floor <= rule.get("max_safe_floor", 0)):
        return None
    if title == "精灵童话" and floor != 15:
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
        or funds < (_PAIR_BUDGET if title == "时间杀人时间复刻" and _mature(inventory) else _MIN_ROUTE_COST)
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
