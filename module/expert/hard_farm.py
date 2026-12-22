"""Five-floor decisions for the two managed full teams. No input or projected receipts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from itertools import combinations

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
