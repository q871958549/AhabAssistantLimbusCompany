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
