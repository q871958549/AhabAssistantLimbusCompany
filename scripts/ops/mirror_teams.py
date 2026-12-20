"""Managed physical rows and legacy runner identifiers. No gameplay input."""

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
