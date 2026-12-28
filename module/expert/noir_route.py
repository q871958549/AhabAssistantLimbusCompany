"""Noir pack opportunities. Only the map can supply the preceding floor's spending context."""

from __future__ import annotations

import re

from module.expert.gift_routes import RERUN_TARGETS, special_keyword

# A rerun can take several purchases. Use the rich-shop boundary for routing only.
# Every purchase must still check the current shelf price and balance.
_MIN_ROUTE_COST = 1000
# Portrait-indexed ranks for the temporary, battle-only Don/Ishmael opening.
SIX_RANKS = (3, 0, 1, 4, 0, 5, 0, 2, 6, 0, 0, 0)
_DEEP = {"即刻处刑时间": "中指规矩", "仲春夜之梦2": "全队续航", "精灵童话": "充能循环"}


def dyehouse_opening(names: list[str], weights: list[int], selected: int, rewards: list[list[dict]] | None,
                     peers: list[int], full_counter: bool) -> tuple[int, bool]:
    """The verified Dyehouse starters have 30 blunt cards, 12 slash and no pierce.

    Keep useful ingredients, including pierce-tagged 黏性淤浆. Never promote a
    lower-rated pack. Only an isolated neutral pick can use a free first roll.
    """
    if (not rewards or not len(names) == len(weights) == len(rewards) == 5
            or names[selected] not in ("当贯", "当贯之物") or len(set(names)) != 5
            or any(not isinstance(n, str) or not n.strip() or n.strip().lower() == "unknown" for n in names)
            or weights[selected] != 0 or max(weights) != 0):
        return selected, False
    visible = rewards[selected]
    if not visible or not all(
        item.get("system") == "pierce" and item.get("owned") is False and not item.get("ingredient")
        and type(item.get("confidence")) in (float, int) and .90 <= item["confidence"] <= 1
        for item in visible
    ):
        return selected, False
    for name in ("钉与锤", "信仰", "工坊", "宅邸"):
        if name in names and names.index(name) in peers:
            return names.index(name), False
    return selected, full_counter is True and weights.count(0) == 1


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
    floor: int, title: str, inventory: list[str], funds: int | None, rule: dict | None, learned: float, *,
    proven: bool, dyehouse_push: bool = False,
) -> tuple[str | None, str]:
    """Report the first gate on the special-route bonus, not a verdict on the underlying pack."""
    if rule and not (rule.get("min_safe_floor", 99) <= floor <= rule.get("max_safe_floor", 0)):
        return None, "unsafe_floor"
    if title == "精灵童话" and floor != 15:
        if dyehouse_push and fairy_opportunity(floor, inventory, learned, rule):
            return "再来一杯！", "eligible"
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
    budget = watch_budget(inventory) if title == "时间杀人时间复刻" else 0
    if funds < (budget or _MIN_ROUTE_COST):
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
    return floor >= 14 and (pack_key(name) in {"刁蛮的顾客", "5号线"} or name.startswith("6号线"))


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
    """Reserve for a reachable watch without consuming the last charge part's budget."""
    if (type(floor) is not int or not 5 <= floor <= 9 or not pack or pack[0] != floor
            or pack[1] in RERUN_TARGETS):
        return 0
    if special_keyword("时间杀人时间复刻", inventory):
        return watch_budget(inventory)
    return _PAIR_BUDGET if _mature(inventory) and special_keyword("WARP快车谋杀案复刻", inventory) else 0

def track_offer(title: str) -> bool:
    return title in _DEEP or title in RERUN_TARGETS


def offer_priority(title: str) -> int:
    # Change order only for qualifying equal-score choices. Keep higher scores first.
    return {"即刻处刑时间": 0, "WARP快车谋杀案复刻": 0,
            "仲春夜之梦2": 1, "精灵童话": 1}.get(title, 2)


def pack_key(name: str) -> str:
    """Reconcile observed card readings for routing costs only, never saves or win/loss identity."""
    if name in {"永劫的咖锁", "永劫的锁"}:
        return "永劫的枷锁"
    return "刁蛮的顾客" if name in {"寸蛮的顾客", "习蛮的顾客", "可蛮的顾客"} else name


def final_victory_tie(
    names: list[str], best: int, peers: list[int], ranked: list[dict], results: dict[str, str],
    timeouts: set[str], stalls: set[tuple[int, str]], retries: dict, revivals: dict,
) -> int:
    """Among equal-risk forced choices, prefer a recorded victory to a timed-out event chain."""
    if pack_key(names[best]) not in timeouts or results.get(names[best]) == "victory":
        return best
    danger = {int(row["index"]): row.get("danger_penalty") for row in ranked}
    if danger.get(best) is None:
        return best
    for idx in peers:
        name = names[idx]
        key = 15, name
        if (danger.get(idx) == danger[best] and names.count(name) == 1 and results.get(name) == "victory"
                and pack_key(name) not in timeouts and key not in stalls
                and key not in revivals and not retries.get(key)):
            return idx
    return best


# The three-wave clear had four principal charge/tremor gifts and the F11 drop.
FOREST_CORES = frozenset({"暴雨", "第一类永动机", "震颤耦合", "第五类永动机", "中指规矩"})


def index_wipe_cost(name: str, history: float, timeout: float, recent: dict[str, str]) -> float:
    """Neutral, unrated Noir F15 only. Never canonicalize a save or attach the result to a sibling pack."""
    def index_offer(text):
        flat = re.sub(r"\s+", "", str(text)).casefold().replace("：", ":")
        return (flat.endswith(("spiders:theindex", "spiders:thelndex"))
                and flat.count("spiders:") == 1
                and not any(s in flat for s in ("thumb", "middle", "ring", "pinky")))

    if not index_offer(name) or any(result == "victory" and index_offer(key) for key, result in recent.items()):
        return 0.
    # Eleven losses at the last boss. Cap one observation at three casualty
    # increments and never add it on top of a larger learned or timeout cost.
    return max(0., 3 * 8. - history - timeout)


def advanced_final_page(ledger, names: list[str], left: int) -> bool:
    floors = getattr(ledger, "floors", {})
    routes = floors.get(14, {}).get("routes") or []
    row = floors.get(15, {})
    packs = row.get("packs", [])
    if not packs or row.get("pack_exit") or not routes or not all(isinstance(p, dict) for p in packs):
        return False
    last, prior = routes[-1], packs[-1]
    shown = prior.get("alternatives")
    return (last.get("path") == ["boss"] and last.get("enter_clicked") is True
            and last.get("map_alive") == 12 and last.get("post_alive", 12) == 12
            and last.get("confirmed_alive") in (None, 12)
            and prior.get("refresh") is True and prior.get("left") == left + 1
            and isinstance(shown, list) and len(shown) == 5 and shown != names
            and prior.get("candidate") in shown and "绽放的绿林" not in shown)


def repeated_final_offer(ledger, names: list[str], best: int, score: float) -> bool:
    """One roll left. Verify four real changes with the same best risk, not four reads of one page."""
    from module.expert.policy_gate import _load_known_pack_names

    title = names[best]
    if (not advanced_final_page(ledger, names, 1) or not all(isinstance(n, str) and n.strip() for n in names)
            or len(set(names)) != 5 or "绽放的绿林" in names
            or costly_final_pack(15, title) or title in _DEEP):
        return False
    pages = ledger.floors[15]["packs"]
    if len(pages) != 4 or pages[-1].get("candidate") != title:
        return False
    seen = {frozenset(names)}
    for left, page in zip(range(5, 1, -1), pages):
        offers, scores = page.get("alternatives"), page.get("noir_scores")
        if (page.get("refresh") is not True or page.get("left") != left
                or not isinstance(offers, list) or len(offers) != 5 or not all(isinstance(n, str) for n in offers)
                or len(set(offers)) != 5 or frozenset(offers) in seen or page.get("candidate") not in offers
                or not isinstance(scores, list) or len(scores) != 5 or not all(isinstance(s, dict) for s in scores)):
            return False
        highest = scores[offers.index(page["candidate"])]
        if highest.get("base") != score or highest.get("total") != score or highest.get("history") != 0:
            return False
        seen.add(frozenset(offers))
    official, _ = _load_known_pack_names()
    return title in official


def comparable_final(ledger: dict, previous: dict) -> bool:
    """Do not exchange a worse clash modifier for lower enemy health or vice versa."""
    import math

    keys = {"base_power", "final_power", "coin_power", "clash_power", "offense_level", "defense_level",
            "revive_count", "unbreakable_count", "damage_taken_pct", "damage_dealt_pct", "max_hp_pct", "boss_hp_pct"}
    for row in (ledger, previous):
        if (not isinstance(row, dict) or row.keys() != keys
                or not all(type(v) in (int, float) and math.isfinite(v) for v in row.values())
                or row["boss_hp_pct"] <= 0 or row["max_hp_pct"] <= 0
                or any(row[k] < 0 for k in keys - {"damage_taken_pct"})
                or row["revive_count"] or row["unbreakable_count"]):
            return False
    return all(ledger[k] >= previous[k] if k == "damage_taken_pct" else ledger[k] <= previous[k] for k in keys)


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
    if name == "时间杀人时间复刻" and watch_budget(inventory):
        return 15.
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


def watch_budget(inventory: list[str]) -> int:
    """Two 180 watch parts and 240 emergency funds. Leave 180 for the missing wristband."""
    if _mature(inventory):
        return _PAIR_BUDGET
    if ({"暴雨", "震颤耦合", "物理屏蔽力场", "1B型八角螺栓"}.issubset(inventory)
            and {"第五类永动机", "解除限制的除颤仪"}.intersection(inventory)
            and "护腕" not in inventory):
        return _PAIR_BUDGET + 180
    return 0


def fairy_opportunity(floor: int, inventory: list[str], history: float, rule: dict | None) -> bool:
    """A known mid-run reward only. Do not transfer this benefit to a final boss."""
    return (11 <= floor <= 14 and 0 <= history <= 15
            and {"暴雨", "震颤耦合", "中指规矩"}.issubset(inventory)
            and bool({"第一类永动机", "第五类永动机"}.intersection(inventory))
            and not {"再来一杯！", "再来一杯", "充能循环"}.intersection(inventory)
            and (not rule or (rule.get("lethal_unbreakable") is False
                              and rule.get("min_safe_floor", 99) <= floor <= rule.get("max_safe_floor", 0))))


def hold_final(name: str, names: list[str], inventory: list[str], result: str | None,
               learned: float, rule: dict | None) -> bool:
    """Only stop a roll for the existing top pick. No spelling aliases or score changes."""
    return (name in {"身负重担者们", "血腥味", "N公司新九人会"} and names.count(name) == 1
            and not learned and result != "defeat"
            and (not rule or (rule.get("lethal_unbreakable") is False
                              and rule.get("min_safe_floor", 99) <= 15 <= rule.get("max_safe_floor", 0)))
            and {"暴雨", "震颤耦合", "中指规矩"}.issubset(inventory)
            and bool({"第一类永动机", "第五类永动机"}.intersection(inventory)))


def upgrade_budget(floor: int, pack: tuple[int, str] | None, inventory: list[str], row: dict,
                   rule: dict | None, learned: float) -> int:
    """Retain the watch budget only on a verified current shop route."""
    reserve = route_reserve(floor, pack, inventory)
    if not reserve or not pack:
        return 0
    routes, shops = row.get("routes"), row.get("shops")
    exit_info = row.get("pack_exit") or {}
    if (exit_info.get("left_screen") is not True or exit_info.get("title") != pack[1]
            or not routes or routes[-1].get("path") != ["shop"] or routes[-1].get("enter_clicked") is not True
            or routes[-1].get("map_alive") != 12 or routes[-1].get("confirmed_alive") not in (None, 12)
            or not shops or shops[-1].get("returned") is not False):
        return 0
    goal, _ = assess_offer(floor + 1, "时间杀人时间复刻", inventory, reserve, rule, learned, proven=False)
    return reserve if goal else 0
