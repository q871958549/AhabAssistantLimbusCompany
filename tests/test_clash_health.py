"""Net HP evidence after an initial hopeless forecast, never a clash verdict."""

import json

import numpy as np
import pytest

from module.expert.battle_telemetry import BattleObservations, summarize_clashes


def _board(xs=(720.0, 882.0), hp=(300, 170)):
    return [
        dict(is_portrait=True, cx=x, owner_portrait_cx=x, verdict="绝对劣势" if i == 0 else "劣势")
        for i, x in enumerate(xs)
    ], [dict(hp=v) for v in hp]


def _pair(fault="", action="other"):
    rows = []
    old_cols, old_states = _board()
    new_cols, new_states = _board(hp=(300, 65))
    old_faces = {720.0: "a", 882.0: "b"}
    new_faces = {882.0: "a", 720.0: "b"}
    links = {720.0: 882.0, 882.0: 720.0}
    if fault == "ambiguous":
        links[882.0] = 882.0
    if fault == "new":
        new_faces.clear()
    if fault == "missing":
        old_faces.pop(720.0)
    if fault == "bonus":
        old_cols[0]["is_portrait"] = False
    if fault == "extra":
        new_cols[1]["is_portrait"] = False
    if fault == "adjusted":
        old_cols[1]["bar_adjusted"] = True
    if fault == "changed":
        new_cols[0]["bar_adjusted"] = True
    if fault == "old_hp":
        old_states[0]["hp"] = None
    if fault == "bool":
        new_states[1]["hp"] = True
    if fault == "new_hp":
        new_states[1]["hp"] = None
    if fault == "no_match":
        links.clear()
    observer = BattleObservations(rows, lambda *args: links)
    row = observer.start((2, 3, 16), 0, old_cols, old_states, old_faces)
    log = dict(submit_key_attempted=fault != "no_key")
    if action == "guard":
        log["defense_fallbacks"] = [720.0]
    if action == "load":
        log["ego_equipped"] = [720.0]
        row["clash_cards"] = [dict(x=720.0, loaded=True)]
    if action == "heal":
        observer.support(882.0, dict(target_x=1280, confirmed=True, selected_title="液囊"), True)
        log["support_badge"] = True
    observer.finish(row, log, fault != "pending", [720.0] if action == "switch" else [])
    marker = {"unknown": None, "jump": (2, 3, 18), "same": (2, 3, 16), "wave": (3, 3, 17)}.get(fault, (2, 3, 17))
    observer.start(marker, int(fault == "retry"), new_cols, new_states, new_faces)
    return rows


@pytest.mark.parametrize("action", ["switch", "guard", "load", "other", "heal"])
def test_match_one_actual_portrait_across_swapped_slots(action):
    rows = _pair(action=action)
    tag = action if action != "heal" else "other"
    assert rows[0]["hopeless_hp"] == [dict(slot=1, next_slot=2, before=300, after=65, action=tag)]
    if action == "heal":
        assert [300, 65] in rows[0]["support"]["hp_pairs"]
    s = summarize_clashes([dict(floor=14, clash_observations=json.loads(json.dumps(rows)))])
    assert (s["risk_pairs"], s["risk_lower"], s["risk_critical"]) == (1, 1, 1)
    assert s["risk_" + tag] == s["risk_" + tag + "_lower"] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "unknown",
        "jump",
        "same",
        "wave",
        "retry",
        "no_key",
        "pending",
        "old_hp",
        "new_hp",
        "extra",
        "bonus",
        "adjusted",
        "changed",
        "missing",
        "new",
        "no_match",
        "bool",
        "ambiguous",
    ],
)
def test_missing_or_conflicting_pair_is_not_an_outcome(fault):
    rows = _pair(fault)
    assert "hopeless_hp" not in rows[0]
    assert "risk_pairs" not in summarize_clashes([dict(floor=15, clash_observations=rows)])


def test_matching_real_face_algorithm_and_no_pending_leak():
    from module.expert.extreme_battle import _portrait_moves

    rng = np.random.default_rng(11)
    a, b, c = rng.integers(0, 255, (3, 69, 68), dtype=np.uint8)
    rows = []
    obs = BattleObservations(rows, _portrait_moves)
    r = obs.start((1, 2, 13), 0, *_board(), {720.0: a, 882.0: b})
    obs.finish(r, dict(submit_key_attempted=True), True, [])
    t = obs.start((1, 2, 14), 0, *_board(hp=(280, 181)), {720.0: c, 882.0: a.copy()})
    assert rows[0]["hopeless_hp"][0]["after"] == 181
    obs.finish(t, dict(submit_key_attempted=True), True, [])
    obs.start((1, 2, 15), 0, *_board(), {720.0: c.copy(), 882.0: c.copy()})
    assert "hopeless_hp" not in t


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "bad_hp",
        "wrong_slot",
        "duplicate",
        "no_next",
        "wrong_attempt",
        "no_departure",
        "duplicated_board",
        "bad_label",
        "fewer",
        "late",
        "extra",
    ],
)
def test_wave_and_coach_check_pairs_without_recounting_or_exposing_slots(fault):
    from module.expert.local_coach import _wave_facts
    from scripts.ops.mirror_endurance import wave_review
    from scripts.ops.mirror_report import analyze

    rows = _pair(action="guard")
    first = rows[0]
    cell = first["hopeless_hp"][0]
    if fault == "bad_hp":
        cell["after"] = False
    if fault == "wrong_slot":
        cell["next_slot"] = 3
    if fault == "duplicate":
        first["hopeless_hp"].append(dict(cell))
    if fault == "no_next":
        rows.pop()
    if fault == "wrong_attempt":
        rows[1]["attempt"] = 1
    if fault == "no_departure":
        first["departed"] = False
    if fault == "duplicated_board":
        rows.extend(rows[:])
    if fault == "bad_label":
        cell["action"] = "unknown"
    if fault == "fewer":
        first["hopeless"] = 0
    if fault == "late":
        rows[1]["marker"] = (2, 3, 19)
    if fault == "extra":
        cell["before"] = 5000
    fights = [dict(floor=15, clash_observations=rows)]
    waves = wave_review(fights)
    report = analyze(dict(mode="endless_15f", team=3, battle_events=fights), [])
    totals = report["high_floor_clashes"]
    brief = dict(mode="endless_15f", max_floor=15, final_waves=waves)
    coach = _wave_facts(brief)["2/3"]
    if fault in ("ok", "duplicated_board"):
        assert totals["risk_pairs"] == waves["2/3"]["risk_pairs"] == 1
        assert coach["after_hopeless"] == dict(pairs=1, lower=1, critical=1)
        assert any("同一头像" in line and "净掉血" in line for line in report["review"])
        waves["2/3"]["risk_lower"] = 2
        assert "after_hopeless" not in _wave_facts(brief)["2/3"]
    else:
        assert "risk_pairs" not in totals and "risk_pairs" not in waves["2/3"]
        assert "after_hopeless" not in coach


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "wrong_owner",
        "no_previous",
        "unclear",
        "early",
        "same_hp",
        "mild",
        "inactive",
        "closer",
        "safe",
        "already",
        "old_hp",
        "short",
        "not_ready",
        "bonus",
        "many",
    ],
)
def test_only_a_repeat_threat_to_the_same_injured_owner_can_bring_care_forward(fault):
    from module.expert.endgame import repeat_threat

    after = {"same_hp": 290, "safe": 191, "already": 145}.get(fault, 170)
    current = dict(marker=(2, 3, 17), fielded=7, front_hp=[298, after, 300, 325, 245, 299, 201], bad=1, hopeless=1)
    before = 220 if fault == "mild" else 290
    prior = dict(
        fielded=7,
        front_hp=[before, 310, 314, 300, 201, 251, 318],
        hopeless_hp=[dict(slot=1, next_slot=2, before=before, after=after, action="guard")],
    )
    cols = [
        dict(is_portrait=True, cx=x, owner_portrait_cx=x, verdict="绝对劣势" if x == 2 else "favorable")
        for x in range(1, 8)
    ]
    if fault == "unclear":
        current["front_hp"][6] = None
    if fault == "early":
        current["marker"] = (1, 2, 4)
    if fault == "closer":
        current["front_hp"][0] = 110
    if fault == "old_hp":
        prior["front_hp"][0] = 210
    if fault == "short":
        current["fielded"] = 6
    if fault == "bonus":
        cols[1]["is_portrait"] = False
    if fault == "wrong_owner":
        cols[1]["verdict"], cols[2]["verdict"] = "favorable", "绝对劣势"
    if fault == "many":
        current["bad"] = 2
    assert repeat_threat(
        None if fault == "no_previous" else prior,
        current,
        cols,
        {2} if fault == "inactive" else set(),
        190 if fault == "not_ready" else 70,
    ) == (170 if fault == "ok" else None)


@pytest.mark.parametrize("case", ["ok", "moved", "red", "partial", "no_caster", "changed", "cooldown", "stale", "f14"])
def test_actual_loop_rechecks_renewed_threat_with_no_extra_inputs_on_weak_evidence(monkeypatch, case):
    import time
    from types import SimpleNamespace as NS

    from module.expert import extreme_battle as eb

    rng = np.random.default_rng(424)
    portraits = rng.integers(0, 255, (7, 69, 68), dtype=np.uint8)
    current = 0
    probes, thresholds, selected = [], [], []

    def phase(*args, **kw):
        nonlocal current
        current += 1
        return "select" if current <= 2 else "victory"

    def board(*args):
        return [
            dict(col_idx=i, cx=x, owner_portrait_cx=x, is_portrait=True, ribbon_x=x + 32, hp_cx=x - 40, sp_cx=x + 40)
            for i in range(7)
            for x in [round(1206.5 + (i - 3) * 162.125, 1)]
        ]

    def faces(*args):
        items = {c["cx"]: portraits[i] for i, c in enumerate(board())}
        if current == 2:
            items[720.1], items[882.2] = items[882.2], items[720.1]
            if case == "partial":
                items.pop(1692.9)
        return items

    def vitals(f, c, s):
        if case == "cooldown" and current == 1 and c["col_idx"] == 4:
            return 30, 45
        return ([290, 170][current - 1] if c["col_idx"] == current - 1 else 300), 45

    def verdict(*args, col_x_1440, **kw):
        target = 720.1 if current == 1 or case == "moved" else 882.2
        return "绝对劣势" if col_x_1440 == target else "favorable"

    def plan(states, **kw):
        thresholds.append(kw["proactive_heal_hp"])
        if case == "cooldown" and current == 1:
            return dict(actions=[dict(slot_idx=4, action="use_heal_ego")])
        return dict(actions=[])

    def equip(x, *args, preferred_keywords, **kw):
        if "液囊" in preferred_keywords:
            probes.append(current)
            return True
        return False

    def submit(*args, turn_log, **kw):
        selected.append(current)
        turn_log["submit_key_attempted"] = True
        return case != "stale"

    frame = np.zeros((1440, 2560, 3), np.uint8)
    monkeypatch.setattr(eb.cfg, "set_win_size", 1440)
    monkeypatch.setattr(
        eb,
        "auto",
        NS(
            input_handler=NS(key_press=lambda *a: None),
            mouse_click=lambda *a: None,
            find_element=lambda *a, **kw: False,
        ),
    )
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda **kw: frame)
    monkeypatch.setattr(eb, "_detect_screen_phase", phase)
    monkeypatch.setattr(
        eb, "_read_wave_turn", lambda *a: ("2/3", str(15 + current + (case == "changed" and current == 2)))
    )
    monkeypatch.setattr(eb, "_portrait_samples", faces)
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda f: 7)
    monkeypatch.setattr(eb, "detect_battle_columns_bgr", board)
    monkeypatch.setattr(eb, "read_column_vitals_bgr", vitals)
    monkeypatch.setattr(eb, "_classify_ribbon_at_cx_bgr", verdict)
    monkeypatch.setattr(eb, "_try_verified_toggle", lambda *a: False)
    monkeypatch.setattr(eb, "_needs_clash_ego", lambda *a: False)
    monkeypatch.setattr(eb, "classify_column_sins_bgr", lambda *a, **kw: ("lust", "lust", False))
    monkeypatch.setattr(eb, "slot_has_s3_glow", lambda *a: False)
    monkeypatch.setattr(eb, "plan_post_p_board", plan)
    monkeypatch.setattr(eb, "_equip_ego_on_slot", equip)
    monkeypatch.setattr(eb, "_ensure_ego_slot_chained", lambda *a, **kw: None)
    monkeypatch.setattr(eb, "_submit_battle_turn", submit)
    monkeypatch.setattr(eb.time, "sleep", lambda s: None)
    if case == "no_caster":
        monkeypatch.setattr(eb.receipts, "staggered", lambda *a: True)
    budget = eb.BattleTimeBudget(time.time())
    eb.run_extreme_battle(
        floor=14 if case == "f14" else 15,
        turn_budget=budget,
        advisor=NS(archetype="bleed" if case == "red" else "charge", secondary_archetype="tremor"),
        config=eb.ExtremeBattleConfig(max_turns=2, combat_tier="extreme", enable_focused_redirect=False),
    )
    assert selected == [1, 2]
    if case == "ok":
        assert thresholds[-1] == 170 and probes == [2] and budget.clash_observations[-1]["repeat_care"] is True
    else:
        assert 2 not in probes
