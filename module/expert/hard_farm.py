"""Five-floor decisions for the two managed full teams. No input or projected receipts."""

from __future__ import annotations

from dataclasses import dataclass

from module.expert.gift_routes import core_progress


@dataclass(frozen=True)
class FarmShop:
    rolls: tuple[int, int]
    fixed_only: bool
    one_away: frozenset[str]


def shop_plan(floor: int, owned: list[str], *, noir: bool) -> FarmShop:
    """Late refreshes should lead to a usable gift before the last fight."""
    view = core_progress(owned, noir=noir, include_alternative=True)
    gaps = frozenset(c["unseen"][0] for c in view.values() if not c["seen"] and len(c["unseen"]) == 1)
    if floor == 5:
        return FarmShop((int(bool(gaps)), 0), True, gaps)
    return FarmShop((1, 1 if floor == 4 else 2), False, gaps)


def prefer_material(ranked: list[dict], owned: list[str], *, noir: bool) -> list[dict]:
    """A final ingredient can outweigh a small generic bonus, never a risk increase."""
    if len(ranked) < 2:
        return ranked
    needed = shop_plan(5, owned, noir=noir).one_away
    top = ranked[0]
    if not needed or top.get("gift_name") in needed:
        return ranked
    for i, row in enumerate(ranked[1:], 1):
        if (
            row.get("gift_name") in needed
            and row.get("threat_penalty", float("inf")) <= top.get("threat_penalty", -1)
            and row.get("net_score", -1e6) >= top.get("net_score", 1e6) - 8
        ):
            return [row, *ranked[:i], *ranked[i + 1 :]]
    return ranked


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
