"""Verify clash observations, healing receipts and same-patient follow-up."""
import pytest

from module.expert.battle_telemetry import BattleObservations, summarize_clashes


def samples(hp=(40, 160)):
    cols = [dict(is_portrait=True, cx=x, owner_portrait_cx=x, verdict=v)
            for x, v in zip([700, 860], ["绝对劣势", "劣势"])]
    return cols, [dict(hp=value) for value in hp]


@pytest.mark.parametrize("fault", ["ok", "same", "new_wave", "retry", "skip", "unreadable", "no_key",
                                   "no_badge", "no_departure", "missing_face", "lost_patient", "swap"])
def test_heal_only_links_the_same_portrait_in_the_next_confirmed_turn(fault):
    rows = []
    monitor = BattleObservations(rows, lambda a, b: {} if fault == "missing_face" else {700: 860, 860: 700})
    t = monitor.start((1, 2, 3), 0, *samples(), {700: "a", 860: "b"})
    monitor.support(860, {"target_x": 1300, "selected_title": "液囊", "confirmed": True}, True)
    log = dict(submit_key_attempted=fault != "no_key", support_badge=fault != "no_badge")
    monitor.finish(t, log, fault != "no_departure", [700])
    next_marker = {"same": (1, 2, 3), "new_wave": (2, 2, 4), "skip": (1, 2, 5), "unreadable": None}
    hp = (150, None if fault == "lost_patient" else 89)
    monitor.start(next_marker.get(fault, (1, 2, 4)), int(fault == "retry"), *samples(hp), {700: "b", 860: "a"})
    if fault in ("ok", "swap"):
        assert [40, 89] in rows[0]["support"]["hp_pairs"]
        assert [160, 150] in rows[0]["support"]["hp_pairs"]
    else:
        assert [40, 89] not in rows[0]["support"].get("hp_pairs", [])
    assert rows[0]["hopeless"] == 1 and rows[0]["bad"] == 2


def test_ambiguous_load_and_repeated_boards_do_not_create_credit():
    rows = []
    monitor = BattleObservations(rows, lambda *_: {700: 700, 860: 860})
    for _ in range(2):
        t = monitor.start((1, 1, 3), 0, *samples(), {})
        monitor.support(860, {"target_x": 1200, "selected_title": "液囊", "confirmed": False}, True)
        monitor.finish(t, dict(submit_key_attempted=True), False, [])
    assert summarize_clashes([dict(floor=11, clash_observations=rows)]) == {
        "boards": 1, "slots": 2, "bad": 2, "hopeless": 1, "switched": 0, "ego_rechecks": 0,
        "ego_favorable": 0, "support_targeted": 2, "support_loaded": 0, "support_departed": 0,
        "hp_pairs": 0, "higher_hp": 0,
    }


def test_report_includes_only_real_eligible_observations():
    from scripts.ops.mirror_report import analyze
    rows = []
    m = BattleObservations(rows, lambda *_: {700: 700, 860: 860})
    t = m.start((1, 1, 3), 0, *samples(), {})
    t["ego_rechecks"] = ["unknown", "绝对劣势", "favorable"]
    m.finish(t, {"submit_key_attempted": True}, True, [700])
    s = dict(mode="endless_15f", team=3, battle_events=[dict(floor=12, clash_observations=rows)])
    counts = analyze(s, [])["high_floor_clashes"]
    assert counts["ego_rechecks"] == 2 and counts["ego_favorable"] == 1 and counts["switched"] == 1
    from scripts.ops.mirror_report import _linked_evidence
    part = dict(run="test", decisions=[], battle_samples=1, route_fallbacks=0, shop_discrepancies=[])
    linked = _linked_evidence([part, dict(part, high_floor_clashes=counts)])
    assert linked["segments_with_clashes"] == 1 and linked["high_floor_clashes"] == counts
    assert "high_floor_clashes" not in analyze(dict(s, battle_events=[dict(floor=12)]), [])
