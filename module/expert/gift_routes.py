"""Named observations for the two endless cores. These are not live inventory or click authorizations."""
from __future__ import annotations

import json
from functools import cache

from module.expert import DEFAULT_KB_PATH

CORE_NAMES = ("血雾", "第一类永动机")
CHARGE_ALTERNATIVE = "第五类永动机"


@cache
def _recipes() -> dict[str, tuple[str, ...]]:
    try:
        cargo = json.loads(DEFAULT_KB_PATH.read_text(encoding="utf-8"))
        return {r["result_name"]: tuple(r["ingredients"]) for r in cargo["recipes"]
                if r["archetype"] in ("bleed", "charge")}
    except (KeyError, ValueError, TypeError, OSError):
        return {}


def core_progress(observed: list[str], *, include_alternative: bool = False) -> dict[str, dict]:
    """Expand intermediate ingredients only until the observed name of that intermediate."""
    seen = {s.strip().rstrip("+") for s in observed if isinstance(s, str)}
    recipes = _recipes()

    def unseen(name: str, parents: set[str]) -> list[str]:
        if name in seen:
            return []
        if name not in recipes or name in parents:
            return [name]
        return [part for ing in recipes[name] for part in unseen(ing, parents | {name})]

    names = (*CORE_NAMES, CHARGE_ALTERNATIVE) if include_alternative else CORE_NAMES
    return {name: dict(seen=name in seen, unseen=unseen(name, set())) for name in names}


def keyword_order(observed: list[str]) -> tuple[str, str]:
    """Prefer a near-complete recipe on a tie for funds. Keep both keywords eligible."""
    view = core_progress(observed, include_alternative=True)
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


def refresh_order(observed: list[str], floor: int | None, previous: str | None) -> tuple[str, str]:
    """Rotate the first roll across short visits, without reordering visible purchases."""
    view = core_progress(observed, include_alternative=True)
    if (type(floor) is not int or not 1 <= floor <= 15
            or any(len(view[name]["unseen"]) < 2 for name in CORE_NAMES)
            or (CHARGE_ALTERNATIVE in _recipes() and len(view[CHARGE_ALTERNATIVE]["unseen"]) == 1)):
        return keyword_order(observed)
    # An earlier runner may have no keyword history. Even floors give the
    # secondary recipe a turn until a confirmed refresh is available.
    if previous == "bleed" or (previous is None and floor % 2 == 0):
        return "charge", "bleed"
    return "bleed", "charge"


def confirmed_keyword_roll(before: int | None, after: int | None, quote: int | None, changed: bool) -> bool:
    """Verify the roll, not its results. A free roll also needs a different shelf."""
    return (all(type(x) is int and 0 <= x <= 99999 for x in (before, after, quote))
            and before - after == quote and (quote > 0 or changed is True))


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
