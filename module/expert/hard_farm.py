"""Five-floor decisions for the two managed full teams. No input or projected receipts."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from math import isfinite
from typing import Any

from module.expert import DEFAULT_KB_PATH
from module.expert.gift_routes import core_progress, material_targets


@dataclass(frozen=True)
class FarmShop:
    rolls: tuple[int, int]
    fixed_only: bool
    one_away: frozenset[str]


def shop_plan(floor: int, owned: list[str], *, noir: bool) -> FarmShop:
    """Late refreshes should lead to a usable gift before the last fight."""
    targets = material_targets(owned, noir=noir, farm=True, finishing_only=True)
    gaps = frozenset().union(*targets.values())
    if floor == 5:
        return FarmShop((int(bool(gaps)), 0), True, gaps)
    return FarmShop((1, 1 if floor == 4 else 2), False, gaps)


@cache
def _catalogue() -> dict[str, str]:
    try:
        gifts = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))["gifts"]
        return {g["name"]: g["archetype"] for g in gifts if g.get("name") and g.get("archetype")}
    except (KeyError, TypeError, ValueError, OSError):
        return {}


def optional_purchase(name: str, source: str, keyword: str | None) -> bool:
    """A badge alone cannot justify spending the upgrade budget."""
    system = _catalogue().get(name)
    if not system or name in {"盛情款待", "赤红纠缠", "白棉花"}:
        return False
    return source == "tier" or (source == "keyword" and system == keyword)


def _recipe_gain(names: set[str], progress: dict) -> int:
    # Eight points is the planner's small generic gift bonus. Unfinished
    # material only breaks a tie. It never counts as an active core.
    gain = 0
    for item in progress.values():
        need = set(item["unseen"])
        if not item["seen"] and need.intersection(names):
            gain = max(gain, 8 if need <= names else 1)
    return gain


def refresh_amber(
    names: list[str], weights: list[int], index: int, score: float, left: int,
    materials: list[list[str]], owned: list[str], *, noir: bool,
) -> bool:
    """The 4F Amber boss alone took 1,134s and 1,442s on the two farm teams."""
    if (not 0 < left <= 3 or not len(names) == len(weights) == len(materials) == 5
            or not 0 <= index < 5 or weights[index] != -5 or max(weights) != 0 or not score < -18):
        return False
    # A zero-weight alternative blocked refreshing even though it lost the
    # comparison. Never discard a visible finishing ingredient for a time estimate.
    label = names[index]
    if label not in ("黄昏", "琥珀色的黄昏") or names.count(label) != 1:
        return False
    progress = core_progress(owned, noir=noir, include_alternative=True)
    return not any(item["unseen"] and set(item["unseen"]).issubset(materials[index]) for item in progress.values())


def _scored(row: dict) -> bool:
    return (type(row.get("index")) is int and isinstance(row.get("gift_name"), str)
            and all(type(row.get(field)) in (int, float) for field in ("net_score", "threat_penalty")))


def prefer_material(ranked: list[dict], owned: list[str], *, noir: bool) -> list[dict]:
    if len(ranked) < 2 or not all(_scored(row) for row in ranked):
        return ranked
    progress = core_progress(owned, noir=noir, include_alternative=True)
    top = ranked[0]

    def score(row: dict) -> tuple[float, int]:
        value = _recipe_gain({row["gift_name"]}, progress)
        return row["net_score"] + (value if value == 8 else 0), value

    eligible = [row for row in ranked if row["threat_penalty"] <= top["threat_penalty"]]
    best = max(eligible, key=score)
    return [best, *(r for r in ranked if r is not best)]


def prefer_pair(ranked: list[dict], costs: list, owned: list[str], *, noir: bool) -> tuple[list[dict], float] | None:
    """Compare actual pairs including their interaction penalty. Never raise total threat."""
    if len(ranked) < 3 or not costs or not all(_scored(row) for row in ranked):
        return None
    penalty = {tuple(sorted((a, b))): value for a, b, value in costs}
    progress = core_progress(owned, noir=noir, include_alternative=True)
    worst = max(ranked[0]["threat_penalty"], ranked[1]["threat_penalty"])
    winner = None
    for i, (left, right) in enumerate(combinations(ranked, 2)):
        extra = penalty.get(tuple(sorted((left["index"], right["index"]))))
        if extra is None:
            return None
        risk = left["threat_penalty"] + right["threat_penalty"] + extra
        net = left["net_score"] + right["net_score"] - extra
        gain = _recipe_gain({left["gift_name"], right["gift_name"]}, progress)
        if i == 0:
            ceiling = risk
            baseline = net
        if max(left["threat_penalty"], right["threat_penalty"]) > worst or risk > ceiling or (gain < 8 and net < baseline):
            continue
        key = (net + (8 if gain == 8 else 0), gain)
        if winner is None or key > winner[0]:
            winner = (key, i, [left, right], net)
    if not winner or not winner[1]:
        return None
    chosen = winner[2]
    return chosen + [row for row in ranked if row not in chosen], winner[3]


def short_route(decision: dict, nodes: list[dict], *, cost: int, alive: int | None) -> dict:
    """Compare two real connected steps. Do not replace rest, revival, boss or unknown routes."""
    graph = {n["id"]: n for n in nodes}
    if len(graph) != len(nodes):
        return decision
    battles = {"normal_battle", "focused_battle", "risky_battle"}
    ordinary = battles | {"abnormality_event", "shop"}

    def route(path: list[str]) -> list[str]:
        if len(path) != 2 or any(key not in graph for key in path):
            return []
        a, b = (graph[k] for k in path)
        if (
            not a.get("is_reachable")
            or b.get("is_reachable")
            or path[1] not in a.get("next_ids", ())
            or {a["kind"], b["kind"]} - ordinary
        ):
            return []
        return [a["kind"], b["kind"]]

    selected = route(decision.get("best_path", []))
    if not selected or ("shop" in selected and (cost >= 250 or alive != 12)):
        return decision
    count = sum(k in battles for k in selected)
    for item in decision.get("ranked", []):
        path = item.get("best_path", [])
        kinds = route(path)
        if (
            not kinds
            or item["id"] != path[0]
            or "risky_battle" in kinds
            or "focused_battle" in kinds
            or sum(k in battles for k in kinds) >= count
        ):
            continue
        return dict(
            decision,
            recommended_node_id=path[0],
            best_path=path,
            farm_choice="fewer_battles",
            previous_path=decision["best_path"],
        )
    return decision


def complete_pair_page(floor: int, choices: list[dict], effects: list[list[dict]]) -> bool:
    """Compare risks across one fully read board. Never score a missing modifier as free."""
    from module.expert.trial_text import enemy_level

    supported = {
        "base_power",
        "final_power",
        "clash_power",
        "coin_power",
        "offense_level",
        "defense_level",
        "max_hp_pct",
        "damage_taken_pct",
        "damage_dealt_pct",
    }
    return (
        1 <= floor <= 4
        and 3 <= len(choices) == len(effects) <= 4
        and all(enemy_level(card.get("trial_text")) is not None for card in choices)
        and all(
            row
            and all(
                isinstance(e, dict)
                and e.get("kind") in supported
                and type(e.get("value")) in (float, int)
                and isfinite(e["value"])
                for e in row
            )
            for row in effects
        )
    )


def discount_late_economy(ranked: list[dict], choices: list[dict]) -> None:
    """Before the final floor, discount indirect benefits by at most one native gift tier."""
    for row in ranked:
        index = row.get("index")
        if type(index) is not int or not 0 <= index < len(choices):
            continue
        name = row.get("gift_name")
        marker = {"返利礼券": "返还消耗的经费", "明日的运势": "遭遇战奖励卡中的第一张"}.get(name)
        card = choices[index]
        if not marker or card.get("gift_name") != name or card["trial_text"].startswith("已持有"):
            continue
        if marker not in "".join(card["trial_text"].split("追加的苦难")[0].split()):
            continue
        value = row.get("gift_value")
        if type(value) not in (int, float) or value <= 0:
            continue
        penalty = min(value, 7)
        row["farm_late_discount"] = penalty
        row["net_score"] -= penalty
        row["reason"] = f"[末层间接收益 -{penalty}] " + str(row.get("reason") or "")


def apply_recipe_priority(result: dict, owned: list[str], count: int, *, noir: bool) -> None:
    """Keep the original recipe-aware pick as the benchmark, even on partial pages."""
    ranked = result["ranked"]
    if count == 1:
        adjusted = prefer_material(ranked, owned, noir=noir)
        if adjusted[0] != ranked[0]:
            result.update(ranked=adjusted, recommended_index=adjusted[0]["index"], farm_choice="recipe_material")
    elif count == 2:
        option = prefer_pair(ranked, result.get("pair_costs") or [], owned, noir=noir)
        if option:
            pair, net = option
            result.update(
                ranked=pair, recommended_index=pair[0]["index"], pair_net_score=net, farm_choice="recipe_pair"
            )


def allow_final_search(
    advisor: Any,
    *,
    floor: int,
    balance: int | None,
    posted_balance: Callable[[dict], int | None],
    mode: int,
    one_away: bool,
    minimum: int,
) -> bool:
    """Only use surplus in a verified high-pressure last shop with no known finisher."""
    if (
        floor != 5
        or mode != 0
        or one_away
        or type(balance) is not int
        or balance < minimum
        or getattr(advisor, "dual_farm", False) is not True
        or getattr(advisor, "hollow_farm", False)
    ):
        return False
    visits = getattr(getattr(advisor, "decision_ledger", None), "floors", {}).get(5, {}).get("shops") or []
    ledger = getattr(advisor, "trial_ledger", None)
    if not isinstance(visits, list) or not visits or not isinstance(visits[-1], dict) or not isinstance(ledger, dict):
        return False
    shop = visits[-1]
    if (
        shop.get("returned") is not False
        or shop.get("exit") is not None
        or type(shop.get("entry")) is not int
        or shop.get("unconfirmed") != 0
        or shop.get("unattributed_delta")
        or shop.get("balance_gap")
        or not isinstance(shop.get("debits"), list)
        or any(not isinstance(d, dict) or d.get("kind") == "skill_replacement" for d in shop["debits"])
        or posted_balance(shop) != balance
    ):
        return False
    # Same units as the planner. A costly boss already has at least three
    # power-equivalents or a coin buff. Do not infer enemy levels from HP.
    stats = [ledger.get(k, 0) for k in ("coin_power", "base_power", "final_power", "clash_power", "offense_level")]
    if not all(type(v) is int and v >= 0 for v in stats):
        return False
    coins, base, final, clash, offense = stats
    return coins > 0 or 3 * (base + final + clash) + offense >= 9


def skip_extra_search(shop: Any, balance: int | None, minimum: int, gift_reserve: int) -> bool:
    """Keep normal reserves except when an audited last shop has no one-away ingredient."""
    if type(balance) is not int or balance < minimum:
        return True
    if balance >= minimum + gift_reserve:
        return False
    if shop._decision_floor != 5:
        return True
    plan = shop._farm_plan()
    if plan is None:
        return True
    return not allow_final_search(
        shop.expert_advisor,
        floor=shop._decision_floor,
        balance=balance,
        mode=shop.skill_replacement_mode,
        posted_balance=shop._posted_shop_balance,
        one_away=bool(plan.one_away),
        minimum=minimum,
    )


def compare_farm_pairs(
    result: dict,
    choices: list[dict],
    effects: list[list[dict]],
    ledger: dict,
    owned: list[str],
    floor: int,
    *,
    noir: bool,
    pressure: Callable[[list[dict], dict], float],
) -> None:
    """Rank a complete offer against its original pick. Never add clash pressure for a recipe."""
    from module.expert.trial_text import enemy_level, pair_exposure

    rows = result["ranked"]
    if (
        len(rows) != len(choices)
        or not all(_scored(row) for row in rows)
        or set(r["index"] for r in rows) != set(range(len(rows)))
    ):
        return
    levels = [enemy_level(c["trial_text"]) for c in choices]
    if not all(levels):
        return
    try:
        exposure = pair_exposure(effects, ledger, floor)
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return
    ranked = [dict(r) for r in rows]
    if not noir:
        # The charge team has already paid these costs in the shared advisor.
        for r in ranked:
            i = r["index"]
            risk = pressure(effects[i], ledger)
            level = 3 * (levels[i] - min(levels))
            r["level_cost"] = level
            r["net_score"] -= level + risk
            r["threat_penalty"] += level + risk
            if level + risk:
                r["reason"] = f"[困五拼点及等级风险 +{risk + level:.2f}] " + str(r.get("reason") or "")
    if floor == 4:
        discount_late_economy(ranked, choices)

    def limits(pair: tuple[dict, dict] | list[dict]) -> tuple[float, float, float]:
        a, b = pair
        i, j = a["index"], b["index"]

        def add(kind: str) -> float:
            return sum(max(0, e["value"]) for e in effects[i] + effects[j] if e["kind"] == kind)

        power = 3 * sum(add(k) for k in ("base_power", "clash_power", "final_power")) + add("offense_level")
        return add("coin_power"), power, power + levels[i] + levels[j]

    cap = limits(rows[:2])

    def eligible(pair: tuple[dict, dict] | list[dict]) -> bool:
        return all(a <= b for a, b in zip(limits(pair), cap, strict=True))

    costs = {tuple(sorted((i, j))): v for i, j, v in result.get("pair_costs") or []}
    for i, j, value in exposure:
        costs[i, j] = costs.get((i, j), 0.0) + value

    def net(pair: tuple[dict, dict]) -> float:
        a, b = pair
        return a["net_score"] + b["net_score"] - costs[tuple(sorted((a["index"], b["index"])))]

    ranked.sort(key=lambda r: (-r["net_score"], r["index"]))
    pairs = list(combinations(ranked, 2))
    safe = [p for p in pairs if eligible(p)]
    best = max(safe, key=net)
    ranked = [*best, *(row for row in ranked if row not in best)]
    result.pop("farm_choice", None)
    result.update(
        ranked=ranked,
        exposure_costs=exposure,
        recommended_index=best[0]["index"],
        pair_net_score=net(best),
        farm_pressure_guard=len(pairs) - len(safe),
    )
    material = prefer_pair(ranked, [(i, j, v) for (i, j), v in costs.items()], owned, noir=noir)
    if material and eligible(material[0][:2]):
        pair, score = material
        result.update(ranked=pair, recommended_index=pair[0]["index"], pair_net_score=score, farm_choice="recipe_pair")
