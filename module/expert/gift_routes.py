"""Named observations for the two endless cores. These are not live inventory or click authorizations."""
from __future__ import annotations

import json
from functools import cache

from module.expert import DEFAULT_KB_PATH

CORE_NAMES = ("血雾", "第一类永动机")


@cache
def _recipes() -> dict[str, tuple[str, ...]]:
    try:
        cargo = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))
        return {r["result_name"]: tuple(r["ingredients"]) for r in cargo["recipes"]
                if r["archetype"] in ("bleed", "charge")}
    except (KeyError, ValueError, TypeError, OSError):
        return {}


def core_progress(observed: list[str]) -> dict[str, dict]:
    """Expand intermediate ingredients only until the observed name of that intermediate."""
    seen = {s.strip().rstrip("+") for s in observed if isinstance(s, str)}
    recipes = _recipes()

    def unseen(name: str, parents: set[str]) -> list[str]:
        if name in seen:
            return []
        if name not in recipes or name in parents:
            return [name]
        return [part for ing in recipes[name] for part in unseen(ing, parents | {name})]

    return {name: dict(seen=name in seen, unseen=unseen(name, set())) for name in CORE_NAMES}


def keyword_order(observed: list[str]) -> tuple[str, str]:
    """Prefer a near-complete recipe on a tie for funds. Keep both keywords eligible."""
    view = core_progress(observed)
    bleed, charge = (view[n] for n in CORE_NAMES)
    # One remaining named input is the only actionable lead. No sightings
    # or two equally promising recipes keep the default bleed-first order.
    if (not charge["seen"] and charge["unseen"] and
            (bleed["seen"] or not bleed["unseen"] or len(charge["unseen"]) == 1 < len(bleed["unseen"]))):
        return "charge", "bleed"
    return "bleed", "charge"


def missing_pack_materials(observed: list[str], offers: list[list[dict]]) -> list[list[str]]:
    """Names on eligible cards are hints only. Never mutate the acquisition ledger."""
    view = core_progress(observed)
    needed = {system: set(view[core]["unseen"]) for system, core in zip(("bleed", "charge"), CORE_NAMES)}
    return [
        sorted({name for offer in lane if offer.get("owned") is False
                and isinstance(name := offer.get("ingredient"), str)
                and name in needed.get(offer.get("system"), ())})
        for lane in offers
    ]
