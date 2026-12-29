"""The six-person trial changes battle deployment only, never the user's saved code."""
from types import SimpleNamespace

import pytest

from scripts.ops import mirror_teams


def state():
    ranks = [mirror_teams.NOIR_DYEHOUSE.index(i) + 1 for i in range(1, 13)]
    return SimpleNamespace(sinner_team=ranks, shop=SimpleNamespace(sinner_team=ranks),
                           expert_advisor=SimpleNamespace(), first_battle=True)


@pytest.mark.parametrize("case", ["new", "saved", "old", "manual", "dawn", "farm", "other", "small", "reverted"])
def test_noir_six_requires_a_full_new_verified_push_or_matching_saved_trial(case):
    m = state()
    base = m.sinner_team.copy()
    saved = {"noir_six": {"state": "verified"}} if case in ("saved", "reverted") else None
    if case == "old":
        saved = {}
    if case == "reverted":
        saved["noir_six"]["state"] = "reserves"
    profile = {"formation_number": 3}
    actor = mirror_teams.MAO_FAUST if case != "dawn" else mirror_teams.DAWN_FAUST
    mirror_teams.configure_noir(m, profile, actor, push=case not in ("other", "farm"),
                               fresh=case not in ("old", "saved", "manual", "reverted"),
                               managed=case != "small", saved=saved)
    assert (getattr(m, "noir_lineup", None) is not None) == (case in ("new", "saved"))
    assert m.sinner_team == base and m.shop.sinner_team == base
    assert profile["noir_faust"] == actor and m.expert_advisor.noir_dyehouse


@pytest.mark.parametrize("case", ["new", "retained", "injury", "short", "ambiguous", "stale"])
def test_noir_six_reads_formation_before_submitting_or_returning_to_reserves(case):
    from tasks.mirror.noir_lineup import NoirLineup

    m = state()
    baseline = m.sinner_team.copy()
    ranks = [3, 0, 1, 4, 0, 5, 0, 2, 6, 0, 0, 0]
    slots = {0, 2, 3, 5, 7, 8}
    actions = []
    info = {"state": "pending"}
    trial = NoirLineup(m, info)
    if case in ("injury", "retained"):
        info["state"] = "verified"
        m.first_battle = False
    normal = (slots, 6)
    frames = iter([normal, normal, normal])
    if case == "short":
        frames = iter([normal, (slots - {8}, 5), (slots - {8}, 5), (set(range(12)), 12)])
    if case == "ambiguous":
        frames = iter([None])
    if case == "stale":
        frames = iter([normal, normal, None])
    trial.read = lambda: next(frames)
    trial.select = lambda order: actions.append(order)
    if case in ("ambiguous", "stale"):
        with pytest.raises(RuntimeError):
            trial.prepare(3, dict(map_alive=12))
        assert actions == ([] if case == "ambiguous" else [ranks])
        assert info["state"] != "verified"
        return
    trial.prepare(3, dict(map_alive=11 if case == "injury" else 12))
    assert m.sinner_team == baseline
    if case in ("short", "injury"):
        assert actions[-1] == baseline and info["state"] == "reserves"
        assert m.shop.sinner_team == baseline and not trial
    else:
        assert actions == ([ranks] if case == "new" else [])
        assert info["state"] == "verified" and m.shop.sinner_team == ranks


@pytest.mark.parametrize(
    "case",
    [
        "reserve",
        "six",
        "bad_count",
        "other_slot",
        "shift",
        "anchor",
        "early",
        "inconsistent",
        "duplicate",
        "wrong_size",
        "stale",
    ],
)
def test_frontline_badges_and_total_reserves_are_separate_readings(monkeypatch, case):
    from module import automation
    from tasks.mirror.noir_lineup import NoirLineup
    from tasks.teams import team_formation as teams

    m = state()
    slots = {0, 1, 2, 3, 5, 7, 8}
    if case == "other_slot":
        slots.remove(1)
        slots.add(6)
    if case == "six":
        slots.remove(1)
    calls = []
    first = SimpleNamespace(size=(2560, 1440))

    def capture():
        calls.append(1)
        if case == "stale":
            return first
        return SimpleNamespace(size=(1280, 720) if case == "wrong_size" else (2560, 1440))

    fake = SimpleNamespace(
        check_stop=lambda: None,
        take_screenshot=capture,
        sleep=lambda _: None,
        find_element=lambda p: None if case == "anchor" or (case == "early" and len(calls) == 1) else (2200, 180),
    )
    monkeypatch.setattr(automation, "auto", fake)
    monkeypatch.setattr(teams, "_find_selected_badges", lambda _: [*slots, *([1] if case == "duplicate" else [])])
    monkeypatch.setattr(teams, "_map_selected_matches_to_slots", lambda *a: slots)

    def count(_):
        if case == "inconsistent" and len(calls) > 1:
            return 11, 12
        if case == "shift":
            return 12, 13
        return (6 if case == "six" else 9 if case == "bad_count" else 12), 12

    monkeypatch.setattr(teams, "read_battle_sinner_counts", count)
    trial = NoirLineup(m, dict(state="pending"))
    result = trial.read()
    if case in ("reserve", "early", "six"):
        assert result == (slots, 6 if case == "six" else 12)
        if case != "six":
            assert len(calls) >= 2
    else:
        assert result is None
