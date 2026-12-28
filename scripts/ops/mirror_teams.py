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
DAWN_FAUST = "10216"
MAO_FAUST = "10212"


def noir_frontline(decoded: dict, order: list[int]) -> bool:
    """Require the matching Noir core, Liquid Sac and the dedicated sixth starter."""
    identities = decoded.get("identities", [])
    egos = decoded.get("egos", [])
    if len(identities) != 12 or len(egos) != 12 or "20202" not in egos[1]:
        return False
    if ([identities[i] for i in (3, 2, 5, 0, 8, 6)]
            != ["10416", "10315", "10617", "10117", "10917", "10717"]):
        return False
    if order == list(NOIR_DYEHOUSE):
        return (identities[7] == "10817" and identities[1] in (DAWN_FAUST, MAO_FAUST)
                and decoded.get("deployment_order") == order)
    return order == list(NOIR_LINE) and identities[7] != "10817" and identities[1] == DAWN_FAUST


def dyehouse_faust(previous: dict | None) -> str | None:
    """Only Dawn was supported before Dyehouse runs started recording the Faust variant."""
    if previous is not None:
        if previous.get("noir_dyehouse") is not True:
            return None
        faust = previous.get("noir_faust", DAWN_FAUST)
        if faust not in (DAWN_FAUST, MAO_FAUST):
            raise ValueError("三队存档中的浮士德人格不明")
        return faust
    from module.expert.team_data import load_roster

    team = load_roster().get("teams", {}).get("team3") or {}
    return team["identities"][1] if noir_frontline(team, list(NOIR_DYEHOUSE)) else None


def use_dyehouse(previous: dict | None) -> bool:
    return dyehouse_faust(previous) is not None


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


def configure_noir(mirror: object, profile: dict, faust: str, *, push: bool, fresh: bool,
                   managed: bool, saved: dict | None) -> None:
    """Keep the verified twelve-person roster separate from the temporary battle order."""
    mirror.shop.noir_dyehouse = True
    mirror.expert_advisor.noir_dyehouse = True
    profile.update(noir_dyehouse=True, noir_faust=faust)
    if not (push and managed and faust == MAO_FAUST and profile["formation_number"] == 3
            and list(mirror.sinner_team) == [NOIR_DYEHOUSE.index(i) + 1 for i in range(1, 13)]):
        return
    from tasks.mirror.noir_lineup import NoirLineup

    evidence = (saved or {}).get("noir_six")
    if fresh and saved is None:
        evidence = {"state": "pending"}
    if not isinstance(evidence, dict) or evidence.get("state") not in ("pending", "verified", "reserves"):
        return
    profile["noir_six"] = dict(evidence)
    if evidence["state"] != "reserves":
        mirror.noir_lineup = NoirLineup(mirror, profile["noir_six"])
