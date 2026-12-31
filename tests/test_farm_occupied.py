"""A failed keyboard route must not turn a lost ordinary fight into a new event."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.ops import farm_occupied as occ
from scripts.ops import mirror_recovery as recovery


def _case():
    original = dict(
        mode="farm_hard",
        team=1,
        formation_number=3,
        starlight_preset="value",
        max_floor=2,
        outcome="game_lost",
        opening_cost=30,
        entry_starlight=1150,
        modules_before=38,
        owned_gifts=["护腕"],
        trial_ledger={"defense_level": 2},
        noir_faust="10212",
        noir_dyehouse=True,
    )
    saved = dict(
        original,
        outcome=occ.STOP,
        opening_cost=0,
        modules_before=39,
        battle_total_time=0,
        battle_events=[],
        recovery=dict(attempt=1, resumed_scene="mirror_map"),
    )
    beat = dict(
        scene="battle",
        floor=2,
        battle=dict(last_wave_turn=[1, 1, 2], verified_advances=1, battle_restarts=0, hard_limit_remaining_sec=1718.26),
    )
    new = dict(scene="search_road", floor=2, progress_seq=2)
    entered = dict(
        floor=2,
        routes=[
            dict(
                direction="M",
                path=["normal_battle", "abnormality_event"],
                available={"M": "normal_battle"},
                enter_clicked=True,
            )
        ],
    )
    missed = dict(
        direction="M",
        path=["abnormality_event"],
        available={"M": "abnormality_event"},
        map_alive=12,
        enter_clicked=False,
    )
    stopped = dict(floor=2, shops=[], routes=[deepcopy(missed) for _ in range(6)])
    return original, saved, beat, new, entered, stopped


@pytest.mark.parametrize(
    "case",
    [
        "valid",
        "paid",
        "wrong",
        "reset",
        "cap",
        "moved",
        "deadline",
        "bad_marker",
        "different_team",
        "interaction",
        "shop",
        "old",
        "no_battle",
        "changed_ledger",
        "other_node",
        "boss",
        "unknown",
    ],
)
def test_only_reenter_unresolved_ordinary_node(case):
    before, after, first, last, old, new = _case()
    if case == "paid":
        after["modules_after"] = 34
    if case == "wrong":
        after["entry_starlight"] = 1130
    if case == "cap":
        after["recovery"]["attempt"] = 2
    if case == "reset":
        first["battle"]["battle_restarts"] = 1
    if case == "moved":
        last["scene"] = "shop"
    if case == "deadline":
        first["battle"]["hard_limit_remaining_sec"] = 0
    if case == "bad_marker":
        first["battle"]["last_wave_turn"] = None
    if case == "different_team":
        after["formation_number"] = 2
    if case == "interaction":
        new["routes"][1]["enter_clicked"] = True
    if case == "shop":
        new["shops"] = [{}]
    if case == "old":
        before["outcome"] = "completed"
    if case == "no_battle":
        after["battle_events"] = [{}]
    if case == "changed_ledger":
        after["trial_ledger"] = {}
    if case == "other_node":
        new["routes"][0]["direction"] = "U"
    if case == "boss":
        old["routes"][0]["path"][0] = "boss"
    if case == "unknown":
        new["routes"][0]["enter_clicked"] = None
    assert occ.same_unfinished(before, after, first, last, old, new) is (case == "valid")


@pytest.mark.parametrize("state", ["ok", "different", "unknown", "stopped", "unsafe"])
def test_same_button_must_match_twice_before_one_click(state):
    calls = []

    def owner():
        if state == "stopped" and len(frames) == 0:
            raise recovery.RecoveryDenied()

    frames = [object(), object()]
    points = [(930, 528), dict(different=(996, 530), unknown=None).get(state, (930, 528))]
    auto = SimpleNamespace(
        sleep=lambda _: None, mouse_click_settled=lambda *args, **kw: calls.append(args) or state != "unsafe"
    )

    def press():
        occ.press_pair(auto, ":2", owner, lambda n: frames.pop(), lambda f: points.pop())

    if state == "ok":
        press()
    else:
        with pytest.raises(recovery.RecoveryDenied):
            press()
    assert calls == ([(930, 528)] if state in ("unsafe", "ok") else [])


@pytest.mark.parametrize(
    "change", ["ok", "another_pack", "changed_balance", "dialog", "wrong_floor", "bad_score", "moving"]
)
def test_live_map_must_retain_both_balances_and_floor(change):
    proof = {"title": "受情感压迫者", "star": "1194", "funds": "461"}
    rows = [
        dict(text=t, cx=x, cy=y, score=0.99)
        for t, x, y in (("正在探索第2层", 279, 210), ("受情感压迫者", 172, 269), ("1194", 2068, 94), ("461", 2258, 94))
    ]
    if change == "another_pack":
        rows[1]["text"] = "情感困惑"
    if change == "wrong_floor":
        rows[0]["text"] = "正在探索第3层"
    if change == "changed_balance":
        rows[3]["text"] = "450"
    if change == "dialog":
        rows.append(dict(text="取消", cx=1024, cy=1024, score=0.91))
    if change == "bad_score":
        rows[2]["score"] = 0.77
    if change == "moving":
        rows[1]["cy"] = 635
    for shape in ([2560, 1440], (2560, 1440)):
        assert occ._map((rows, shape), proof) is (change == "ok")


def test_no_prior_segment_reuse_on_repair(tmp_path, monkeypatch):
    source = tmp_path / "farm_20261231_123942"
    target = tmp_path / "farm_20261231_125000"
    old = tmp_path / "farm_20261231_085042"
    other = tmp_path / "farm_20261231_124900"
    monkeypatch.setattr(occ.mirror_repair, "_files", lambda *a: [old, source, other, target])
    with pytest.raises(recovery.RecoveryDenied):
        occ._plan(source, target)
    with pytest.raises(recovery.RecoveryDenied):
        occ._plan(source, None)
