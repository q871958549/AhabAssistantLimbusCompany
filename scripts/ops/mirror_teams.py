"""Managed physical rows and legacy runner identifiers. No gameplay input."""

from collections.abc import Callable

PUSH_TEAM = 3
SYSTEMS = {2: ["bleed", "charge"], 3: ["charge", "tremor"]}


def farm_after(team: int) -> int:
    # Farm key 1 is physical row 3. A fresh run never selects physical row 1.
    return {1: 2, 2: 1, 3: 2}[team]


def push_matches(summary: dict, *, exact: bool = False) -> bool:
    """Require a full signature for Noir. Older red handoffs may lack a formation or gifts."""
    team = summary.get("team")
    if type(team) is not int or team not in SYSTEMS or summary.get("mode") != "endless_15f":
        return False
    if team == 3 and summary.get("formation_number") != 3:
        return False
    if summary.get("formation_number", team) != team:
        return False
    systems = summary.get("gift_systems")
    return systems == SYSTEMS[team] or (
        team == 2 and not exact and ("gift_systems" not in summary or systems == ["bleed", "slash"])
    )


# Codes store the sinner at each rank. Formation input uses the inverse.
NOIR_PREVIOUS = (4, 3, 6, 1, 9, 7, 2, 12, 8, 10, 5, 11)
NOIR_LINE = (3, 1, 4, 6, 9, 7, 2, *NOIR_PREVIOUS[7:])
NOIR_DYEHOUSE = (3, 1, 4, 6, 9, 8, 2, 7, 10, 5, 11, 12)


def noir_frontline(decoded: dict, order: list[int]) -> bool:
    """Require the matching Noir core, Liquid Sac and the dedicated sixth starter."""
    identities = decoded.get("identities", [])
    egos = decoded.get("egos", [])
    if len(identities) != 12 or len(egos) != 12 or "20202" not in egos[1]:
        return False
    if ([identities[i] for i in (3, 2, 5, 0, 8, 6, 1)]
            != ["10416", "10315", "10617", "10117", "10917", "10717", "10216"]):
        return False
    if order == list(NOIR_DYEHOUSE):
        return identities[7] == "10817" and decoded.get("deployment_order") == order
    return order == list(NOIR_LINE) and identities[7] != "10817"


def use_dyehouse(previous: dict | None) -> bool:
    """A resumed battle must keep its original starters even after the saved team changes."""
    if previous is not None:
        return previous.get("noir_dyehouse") is True
    from module.expert.team_data import load_roster

    team = load_roster().get("teams", {}).get("team3") or {}
    return noir_frontline(team, list(NOIR_DYEHOUSE))


def reorder_noir(code: str, saved: dict, apply: Callable[[str], str | None] | None) -> str | None:
    """Migrate only the previously approved order. A write is never its own receipt."""
    from module.expert.team_data import construct_team_code, parse_team_code

    current = parse_team_code(code)
    if not current:
        return None
    if saved.get("deployment_order") == list(NOIR_DYEHOUSE):
        # An operator-verified loadout, never a migration target for the older team.
        if (noir_frontline(current, list(NOIR_DYEHOUSE))
                and all(current[k] == saved.get(k) for k in ("identities", "egos", "deployment_order"))):
            return code
        return None
    if current["identities"][7] == "10817":
        return None
    before = list(NOIR_PREVIOUS)
    target = list(NOIR_LINE)
    if (saved.get("deployment_order") not in (before, target)
            or any(current.get(k) != saved.get(k) for k in ("identities", "egos"))):
        return None
    if current.get("deployment_order") == target:
        return code
    if current.get("deployment_order") != before or saved.get("deployment_order") != before or apply is None:
        return None
    plan = construct_team_code(current["identities"], current["egos"], target)
    expected = {**current, "deployment_order": target}
    if parse_team_code(plan) != expected:
        return None
    actual = apply(plan)
    return actual if actual and parse_team_code(actual) == expected else None
