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


def reorder_noir(code: str, saved: dict, apply: Callable[[str], str | None] | None) -> str | None:
    """Migrate only the previously approved order. A write is never its own receipt."""
    from module.expert.team_data import construct_team_code, parse_team_code

    current = parse_team_code(code)
    if not current:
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
