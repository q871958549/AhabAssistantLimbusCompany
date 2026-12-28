"""Contracts for the roster-specific Hard 5 trial. No desktop bindings."""
from __future__ import annotations

import pytest

from module.expert.hollow_farm import (
    FELL_BULLET,
    HOLLOW,
    PRIDE_PAIR,
    choose_lineup,
    exact_ego_target,
    is_trial,
    order_for,
    verified_slots,
)


@pytest.mark.parametrize("mode,team,preset,expected", [
    ("endless_15f", 2, "full_3", False), ("farm_hard", 1, "value", True),
    ("farm_hard", 2, "value", False), ("farm_normal", 1, "value", False),
    ("farm_hard", 1, "full_3", False),
])
def test_profile_uses_only_the_first_farm_rotation(mode, team, preset, expected):
    assert is_trial(mode, team, preset, explicit=True, fresh=True, saved=None) is expected
    assert not is_trial(mode, team, preset, explicit=False, fresh=True, saved=None)
    assert not is_trial(mode, team, preset, explicit=True, fresh=False, saved={})
    assert not is_trial(mode, team, preset, explicit=True, fresh=False,
                        saved={"farm_profile": "hollow", "formation_number": 1})


def test_existing_dungeon_never_inherits_a_different_profile():
    saved = dict(farm_profile="hollow", formation_number=9, mode="farm_hard", team=1, starlight_preset="value")
    assert is_trial("farm_hard", 1, "value", explicit=False, fresh=False, saved=saved)
    assert not is_trial("farm_hard", 1, "value", explicit=True, fresh=False, saved=dict(saved, team=2))


@pytest.mark.parametrize("floor,kind,picked", [
    (1, "normal_battle", HOLLOW), (3, "boss", HOLLOW), (4, "boss", FELL_BULLET),
    (5, "boss", FELL_BULLET), (5, "normal_battle", HOLLOW),
])
def test_lineup_is_based_on_the_entered_node(floor, kind, picked):
    route = dict(direction="M", available={"M": kind}, enter_clicked=True, path=[kind, "boss"])
    assert choose_lineup(floor, route) == picked
    assert choose_lineup(floor, dict(route, enter_clicked=False)) == HOLLOW
    assert choose_lineup(floor, dict(route, available={"M": "normal_battle"})) == HOLLOW
    assert choose_lineup(5, None) == HOLLOW
    assert choose_lineup(6, None) is None


@pytest.mark.parametrize("wrath,pride,expected", [
    (2, 6, FELL_BULLET), (2, 5, HOLLOW), (1, 9, HOLLOW), (0, None, HOLLOW),
    (None, 0, HOLLOW), (0, 0, HOLLOW), (False, True, FELL_BULLET), ("1", "4", FELL_BULLET),
    (None, None, FELL_BULLET), (3, 9, FELL_BULLET),
])
def test_fell_shortfall_only_vetoes_the_confirmed_boss(wrath, pride, expected):
    route = dict(direction="U", available={"U": "boss"}, enter_clicked=True, path=["boss"],
                 map_sins={"wrath": wrath, "pride": pride})
    assert choose_lineup(4, route) == choose_lineup(5, route) == expected
    assert choose_lineup(3, route) == HOLLOW
    assert choose_lineup(5, dict(route, enter_clicked=False)) == HOLLOW
    assert choose_lineup(5, dict(route, map_sins=[])) == FELL_BULLET


def _map_strip(wrath, pride):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (2560, 1440))
    draw = ImageDraw.Draw(image)
    draw.rectangle((870, 64, 896, 94), fill=(145, 7, 8))
    draw.rectangle((1482, 64, 1508, 94), fill=(35, 68, 98))
    for center, rows in ((945, wrath), (1555, pride)):
        # 6 x 10 occupancy on the existing map font. One is narrower.
        width = 2 if rows[0] == ".#####" else 3
        for y, row in enumerate(rows):
            for x, cell in enumerate(row):
                if cell == "#":
                    left = center + (x-3)*width
                    draw.rectangle((left, 59+4*y, left+width-1, 62+4*y), fill=(210, 179, 125))
    return image


def test_map_sin_counts_reject_missing_icons_ambiguous_digits_and_signs():
    from tasks.mirror.hollow_farm import read_map_sins

    zero = ["######"] + ["##..##"] * 7 + ["######"] * 2
    one = [".#####", "######"] + ["...###"] * 8
    eight = zero.copy()
    eight[4:6] = ["######", "######"]
    five = ["######"] + ["##...."]*3 + ["######"] + ["....##"]*3 + ["######"]*2
    frame = _map_strip(one, five)
    assert read_map_sins(frame) == {"wrath": 1, "pride": 5}
    assert read_map_sins(_map_strip(zero, eight)) == {"wrath": 0, "pride": 8}
    uncertain = zero.copy()
    uncertain[4] = "######"
    assert read_map_sins(_map_strip(uncertain, five)) == {"pride": 5}
    assert read_map_sins(frame.convert("L")) == read_map_sins(frame.resize((1280, 720))) == {}
    assert read_map_sins(None) == {}
    frame.paste((210, 179, 125), (918, 75, 931, 82))
    assert read_map_sins(frame) == {"pride": 5}
    frame.paste((0, 0, 0), (1470, 52, 1514, 107))
    assert read_map_sins(frame) == {}


@pytest.mark.parametrize("case", ["single", "multiple", "not_trial", "ordinary", "early", "unconfirmed"])
def test_hollow_boss_reserve_uses_the_exact_frame_and_entered_route(monkeypatch, tmp_path, case):
    from types import SimpleNamespace

    from scripts.ops.mirror_decisions import DecisionLedger
    from tasks.mirror import search_road as roads

    zero = ["######"] + ["##..##"] * 7 + ["######"] * 2
    frame = _map_strip(zero, zero)
    grabs = []
    floor = 3 if case == "early" else 5
    ledger = DecisionLedger(tmp_path)
    advisor = SimpleNamespace(hollow_farm=case != "not_trial", is_enabled=True, decision_ledger=ledger,
                              choose_next_node=lambda **kw: dict(recommended_node_id="1-MID", best_path=["1-MID"]))
    monkeypatch.setattr(roads.cfg, "mirror_keyboard_navigation", True)
    monkeypatch.setattr(roads, "auto", SimpleNamespace(
        take_screenshot=lambda **kw: grabs.append(kw) or frame,
        find_element=lambda *a, **kw: (420, 700)))
    nodes = [("battle" if case == "ordinary" else "boss_battle", (940, 700))]
    edges = [(1, roads.Row.MID, roads.Row.MID)]
    if case == "multiple":
        nodes.append(("battle", (940, 263)))
        edges.append((1, roads.Row.MID, roads.Row.TOP))
    monkeypatch.setattr(roads, "identify_nodes", lambda *a, **kw: nodes)
    monkeypatch.setattr(roads, "identify_road", lambda *a, **kw: edges)
    assert roads.plan_keyboard_step(advisor, floor) == "M"
    assert grabs == [{"gray": False}]
    route = ledger.floors[floor]["routes"][-1]
    if case in ("not_trial", "ordinary", "early"):
        assert "map_sins" not in route
    else:
        assert route["map_sins"] == {"wrath": 0, "pride": 0}
    ledger.record(floor, "route_click", clicked=case != "unconfirmed")
    from module.expert.hollow_farm import lineup_plan
    assert lineup_plan(floor, route)[1] == (case in ("single", "multiple"))


def test_reuse_verified_slots_without_resetting():
    assert order_for(HOLLOW) == [0, 1] + [0] * 10
    assert order_for(FELL_BULLET) == [1, 0, 0, 0, 2] + [0] * 7
    assert verified_slots({1}, 1, HOLLOW)
    assert verified_slots({0, 4}, 2, FELL_BULLET)
    assert not verified_slots({1}, 2, HOLLOW)
    assert not verified_slots({0}, 2, FELL_BULLET)


@pytest.mark.parametrize("pride", [0, 1, 2, 9, None, -1, False, "0", 1.0])
@pytest.mark.parametrize("floor", [1, 2, 3, 4, 5])
def test_pride_pair_only_on_a_confirmed_low_normal_encounter(pride, floor):
    route = dict(direction="U", available={"U": "normal_battle"}, path=["normal_battle", "boss"],
                 enter_clicked=True, map_sins={"pride": pride}, grand_welcome_seen=False, map_alive=12)
    expected = PRIDE_PAIR if type(pride) is int and pride in (0, 1) else HOLLOW
    assert choose_lineup(floor, route) == expected
    for change in (dict(enter_clicked=False), dict(direction="D"), dict(path=["boss"]), dict(map_alive=11),
                   dict(map_alive=None), dict(map_sins=[]), dict(grand_welcome_seen=True), dict(grand_welcome_seen=None),
                   dict(path=["abnormality_event"], available={"U": "abnormality_event"})):
        assert choose_lineup(floor, route | change) == HOLLOW


@pytest.mark.parametrize("case", ["single", "choices", "grand", "other_team", "unknown", "lost", "unconfirmed"])
def test_pride_decision_uses_each_map_once_and_preserves_the_following_read(monkeypatch, tmp_path, case):
    from types import SimpleNamespace

    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions
    from tasks.mirror import search_road as roads

    zero = ["######"] + ["##..##"] * 7 + ["######"] * 2
    five = ["######"] + ["##...."]*3 + ["######"] + ["....##"]*3 + ["######"]*2
    frames = [_map_strip(zero, zero), _map_strip(zero, five)]
    ledger = DecisionLedger(tmp_path)
    gifts = {"grand": ["盛情款待"], "unknown": None}.get(case, [])
    advisor = SimpleNamespace(hollow_farm=case != "other_team", is_enabled=True, decision_ledger=ledger,
                              owned_gifts=gifts, choose_next_node=lambda **kw: dict(
                                  recommended_node_id="1-MID", best_path=["1-MID"]))
    monkeypatch.setattr(roads.cfg, "mirror_keyboard_navigation", True)
    monkeypatch.setattr(roads, "auto", SimpleNamespace(
        take_screenshot=lambda **kw: frames.pop(0), find_element=lambda *a, **kw: (420, 700)))
    nodes = [("battle", (940, 700))]
    edges = [(1, roads.Row.MID, roads.Row.MID)]
    if case == "choices":
        nodes.append(("event", (940, 263)))
        edges.append((1, roads.Row.MID, roads.Row.TOP))
    monkeypatch.setattr(roads, "identify_nodes", lambda *a, **kw: nodes)
    monkeypatch.setattr(roads, "identify_road", lambda *a, **kw: edges)
    assert roads.plan_keyboard_step(advisor, 1, map_alive=11 if case == "lost" else 12) == "M"
    ledger.record(1, "route_click", clicked=case != "unconfirmed")
    route = ledger.floors[1]["routes"][-1]
    assert choose_lineup(1, route) == (PRIDE_PAIR if case in ("single", "choices") else HOLLOW)
    nodes[:] = [("event", (940, 700))]
    edges[:] = edges[:1]
    assert roads.plan_keyboard_step(advisor, 1, map_alive=12) == "M"
    assert not frames
    balances = compact_decisions(tmp_path)[0].get("route_pride")
    if case in ("unknown", "other_team"):
        assert balances is None
    else:
        assert balances == [0, None if case == "unconfirmed" else 5]


def test_low_pride_pair_uses_no_wheel_then_returns_to_solo_without_reusing_a_boss(monkeypatch):
    import importlib
    from types import SimpleNamespace

    import module.automation
    from scripts.ops.mirror_report import analyze
    from tasks.mirror.hollow_farm import HollowFarm, TrialStopped

    teams = importlib.import_module("tasks.teams.team_formation")
    slots, inputs, records = set(), [], []
    ui = SimpleNamespace(take_screenshot=lambda: True, find_element=lambda name: (50, 50), screenshot=None)
    monkeypatch.setattr(module.automation, "auto", ui)
    monkeypatch.setattr(teams, "_find_selected_badges", lambda scale: list(slots))
    monkeypatch.setattr(teams, "_map_selected_matches_to_slots", lambda *args: slots.copy())
    monkeypatch.setattr(teams, "read_battle_sinner_counts", lambda scale: (len(slots), 12))

    def select(order, *, clear_first):
        inputs.append((order, clear_first))
        if clear_first:
            slots.clear()
        slots.update(i for i, rank in enumerate(order) if rank)

    monkeypatch.setattr(teams, "team_formation", select)
    trial = HollowFarm(lambda _: pytest.fail("wheel"), lambda a, f, e: records.append(
        dict(action=a, floor=f, ego=e)), lambda *args: True)
    route = dict(direction="D", available={"D": "normal_battle"}, path=["normal_battle"], enter_clicked=True,
                 map_alive=12, grand_welcome_seen=False, map_sins={"pride": 0})
    with pytest.raises(TrialStopped):
        trial.restore_first_boss(dict(hollow_restart=True, resumed_scene="mirror_map", floor=1, attempt=2,
                                      last_wave_turn=[1, 1, 1], confirmed_pack="当斩之物"), route)
    for n in (0, 1):
        trial.prepare(1, dict(route, map_sins={"pride": n}))
        trial.start_battle()
        assert not trial.play_turn(object()) and trial.ego is None and slots == {0, 1}
    assert inputs == [([1, 2] + [0]*10, False)]
    trial.prepare(1, dict(route, map_sins={"pride": 2}))
    assert trial.ego == HOLLOW and trial._prepared and slots == {1}
    assert inputs[-1] == (order_for(HOLLOW), True)
    trial.prepare(1, route)
    assert inputs[-1] == ([1] + [0]*11, False)
    report = analyze(dict(mode="farm_hard", team=1, farm_profile="hollow", formation_number=9,
                          lineup_actions=records, outcome="running"), [])
    assert report["farm_trial"]["pride_pair_floors"] == [1, 1, 1]
    assert "first_boss_pairs" not in report["farm_trial"] and "fell_shortfalls" not in report["farm_trial"]
    assert report["farm_trial"][HOLLOW]["hold_attempt"] == 0
    assert not verified_slots({0, 4, 6}, 2, FELL_BULLET)


@pytest.mark.parametrize("case", [
    "target_unverified", "slot_unchanged", "wheel_open_after_hold", "wheel_not_open", "changed",
    "no_submit", "no_exit", "expired", "no_opening", "swapped_budget", "next_success", "no_pair", "wrong_pair",
    "lost", "unknown", "wrong_path", "not_entered", "grand", "unknown_grant", "short", "missing_cost",
    "first", "third", "boss", "fell", "missing_count",
])
def test_missed_hollow_can_retain_the_existing_pair_only_on_a_verified_second_floor_fight(monkeypatch, case):
    import importlib
    from types import SimpleNamespace

    import module.automation
    from scripts.ops.mirror_report import analyze
    from tasks.mirror.hollow_farm import HollowFarm

    if case == "fell":
        # The lazy portrait import would otherwise cache this test's fake
        # automation object in the battle module for every following test.
        from module.expert import extreme_battle

        monkeypatch.setattr(extreme_battle, "deployment_portraits", lambda _: {})
    teams = importlib.import_module("tasks.teams.team_formation")
    state = {"slots": {1}, "count": 1}
    ui = SimpleNamespace(take_screenshot=lambda: True, find_element=lambda name: (50, 50), screenshot=None)
    monkeypatch.setattr(module.automation, "auto", ui)
    monkeypatch.setattr(teams, "_find_selected_badges", lambda scale: list(state["slots"]))
    monkeypatch.setattr(teams, "_map_selected_matches_to_slots", lambda *args: state["slots"])
    monkeypatch.setattr(teams, "read_battle_sinner_counts", lambda scale: (state["count"], 12))
    inputs, records = [], []

    def select(order, *, clear_first):
        inputs.append(order)
        desired = {i for i, rank in enumerate(order) if rank}
        state["slots"] = desired if clear_first else state["slots"] | desired
        state["count"] = len(state["slots"])

    monkeypatch.setattr(teams, "team_formation", select)
    trial = HollowFarm(lambda _: pytest.fail("unexpected wheel"), lambda a, f, e: records.append(
        dict(action=a, floor=f, ego=e)), lambda *a: True)
    route = dict(direction="M", available={"M": "normal_battle"}, path=["normal_battle", "normal_battle"],
                 enter_clicked=True, map_alive=12, grand_welcome_seen=False, map_sins={"wrath": 0, "pride": 5})
    boss = dict(route, available={"M": "boss"}, path=["boss"])

    def prior(reason):
        trial.prepare(1, route)
        trial.start_battle()
        budget = SimpleNamespace(exit_scene=None if case == "no_exit" else "mirror_map", expired=case == "expired")

        def dispatch(_):
            trial._note("wheel_probe")
            if reason in ("slot_unchanged", "wheel_open_after_hold", "skill_changed"):
                trial._note("hold_attempt")
            trial._note(reason)
            if case != "no_submit":
                trial._note("submitted")
            return True

        monkeypatch.setattr(trial, "_play_opening", dispatch)
        assert trial.play_turn(budget)
        trial.opening_for(object() if case == "swapped_budget" else budget)

    misses = ("target_unverified", "slot_unchanged", "wheel_open_after_hold", "wheel_not_open")
    if case != "no_opening":
        prior(case if case in misses else "skill_changed" if case == "changed" else "target_unverified")
    if case == "next_success":
        prior("skill_changed")
    trial.prepare(1, boss)
    trial.start_battle()
    assert not trial.play_turn(object()) and state["slots"] == {0, 1}
    inputs.clear()
    if case in ("wrong_pair", "no_pair"):
        state["slots"] = {0, 4} if case == "wrong_pair" else {1}
        state["count"] = len(state["slots"])
    if case == "missing_count":
        state["count"] = None
    floor = {"first": 1, "third": 3, "fell": 4}.get(case, 2)
    changes = {
        "lost": dict(map_alive=11), "unknown": dict(map_alive=None), "wrong_path": dict(path=["shop"]),
        "not_entered": dict(enter_clicked=False), "grand": dict(grand_welcome_seen=True),
        "unknown_grant": dict(grand_welcome_seen=None), "missing_cost": dict(map_sins={}),
        "short": dict(map_sins={"pride": 1}), "boss": boss, "fell": dict(boss, map_sins={"pride": 6, "wrath": 2}),
    }
    trial.prepare(floor, route | changes.get(case, {}))
    if case in misses:
        assert trial.ego is None and not inputs and state["slots"] == {0, 1}
        trial.start_battle()
        assert not trial.play_turn(object())
        trial.prepare(3, route)
        assert trial.ego == HOLLOW and state["slots"] == {1}
    elif case == "short":
        assert trial.ego is None and records[-2]["action"] == "pride_pair"
    else:
        assert trial.ego == (FELL_BULLET if case == "fell" else HOLLOW)
    report = analyze(dict(mode="farm_hard", farm_profile="hollow", outcome="running", lineup_actions=records), [])
    assert report["farm_trial"].get("retained_after_miss", 0) == int(case in misses)
    assert report["farm_trial"]["first_boss_pairs"] == 1
    assert any("保留一层双人" in s for s in report["review"]) == (case in misses)


@pytest.mark.parametrize("case", [
    "twice", "three", "zero", "once", "unknown", "expired", "no_exit", "swapped", "unsubmitted",
    "first", "third", "boss", "not_entered", "grand", "lost", "unknown_cost", "unknown_count",
    "wrong_slots", "no_badge", "no_count",
])
def test_second_floor_solo_restarts_can_add_yi_sang_once_on_the_next_normal_fight(monkeypatch, case):
    import importlib
    from types import SimpleNamespace

    import module.automation
    from scripts.ops.mirror_report import analyze
    from tasks.mirror.hollow_farm import HollowFarm, TrialStopped

    teams = importlib.import_module("tasks.teams.team_formation")
    ui = SimpleNamespace(take_screenshot=lambda: True, find_element=lambda name: (50, 50), screenshot=None)
    monkeypatch.setattr(module.automation, "auto", ui)
    slots, inputs, records = {1}, [], []
    monkeypatch.setattr(teams, "_find_selected_badges", lambda scale: list(slots))
    monkeypatch.setattr(teams, "_map_selected_matches_to_slots", lambda *args: slots.copy())
    monkeypatch.setattr(teams, "read_battle_sinner_counts", lambda scale: (
        None if case == "unknown_count" or (inputs and case == "no_count") else len(slots), 12))

    def select(order, *, clear_first):
        inputs.append((order, clear_first))
        if clear_first:
            slots.clear()
        if case != "no_badge":
            slots.update(i for i, rank in enumerate(order) if rank)

    monkeypatch.setattr(teams, "team_formation", select)
    trial = HollowFarm(lambda _: pytest.fail("unexpected wheel"), lambda a, f, e: records.append(
        dict(action=a, floor=f, ego=e)), lambda *args: True)
    route = dict(direction="D", available={"D": "normal_battle"}, path=["normal_battle", "focused_battle"],
                 enter_clicked=True, map_alive=12, grand_welcome_seen=False, map_sins={"wrath": 0, "pride": 5})
    trial.prepare(1 if case == "first" else 2, route)
    trial.start_battle()
    budget = SimpleNamespace(exit_scene=None if case == "no_exit" else "mirror_map", expired=case == "expired",
                             restarts={"zero": 0, "once": 1, "three": 3, "unknown": None}.get(case, 2))

    def dispatch(_):
        trial._note("wheel_probe")
        trial._note("hold_attempt")
        if case != "unsubmitted":
            trial._note("submitted")
        return case != "unsubmitted"

    monkeypatch.setattr(trial, "_play_opening", dispatch)
    trial.play_turn(budget)
    trial.opening_for(object() if case == "swapped" else budget)
    if case == "wrong_slots":
        slots.add(4)
    changes = {"boss": dict(available={"D": "boss"}, path=["boss"]), "not_entered": dict(enter_clicked=False),
               "grand": dict(grand_welcome_seen=True), "lost": dict(map_alive=11), "unknown_cost": dict(map_sins={})}
    if case in ("no_badge", "no_count"):
        with pytest.raises(TrialStopped):
            trial.prepare(2, route)
        assert inputs == [([1] + [0] * 11, False)]
        assert "support_after_retries" not in [r["action"] for r in records]
        return
    trial.prepare(3 if case == "third" else 2, route | changes.get(case, {}))
    paired = case in ("twice", "three")
    if paired:
        trial.prepare(2, route)  # The same deployment may be dispatched twice before battle.
        assert inputs == [([1] + [0] * 11, False)] and slots == {0, 1}
        trial.start_battle()
        assert trial.ego is None and not trial.play_turn(object())
        trial.prepare(3, route)
    assert trial.ego == HOLLOW and slots == {1}
    stats = analyze(dict(mode="farm_hard", farm_profile="hollow", outcome="running", lineup_actions=records), [])
    assert stats["farm_trial"].get("support_after_retries", 0) == int(paired)
    assert any("重试后增派李箱" in line for line in stats["review"]) == paired
    assert "first_boss_pairs" not in stats["farm_trial"] and "retained_after_miss" not in stats["farm_trial"]


@pytest.mark.parametrize("direction", ["M", "U", "D"])
def test_first_boss_keeps_the_two_levelled_sinners_off_the_corrosion_wheel(direction):
    from module.expert.hollow_farm import first_attempt

    route = dict(direction=direction, available={direction: "boss"}, path=["boss"], enter_clicked=True)
    pair = choose_lineup(1, route)
    assert pair and pair not in (HOLLOW, FELL_BULLET)
    assert order_for(pair) == [2, 1] + [0] * 10
    assert verified_slots({0, 1}, 2, pair)
    assert not first_attempt((1, 1, 1), [True, True], pair)
    for slots, count in [({1}, 1), ({0, 4}, 2), ({1, 4}, 2), ({0, 1}, 3), ({0, 1, 4}, 3)]:
        assert not verified_slots(slots, count, pair)
    for change in ({"enter_clicked": False}, {"available": {direction: "abnormality_event"}},
                   {"path": ["normal_battle", "boss"]}, {"direction": "unknown"}, {"path": []}):
        assert choose_lineup(1, route | change) == HOLLOW
    assert choose_lineup(2, route) == choose_lineup(3, route) == HOLLOW
    assert choose_lineup(4, route) == choose_lineup(5, route) == FELL_BULLET


@pytest.mark.parametrize("case", ["solo", "retained", "failed", "wrong", "duplicate", "saved", "no_route"])
def test_first_boss_pair_verifies_formation_and_does_not_inherit_a_solo_wheel(monkeypatch, case):
    import importlib
    from types import SimpleNamespace

    import module.automation
    from scripts.ops.mirror_report import analyze
    from tasks.mirror.hollow_farm import HollowFarm, TrialStopped

    teams = importlib.import_module("tasks.teams.team_formation")
    ui = SimpleNamespace(take_screenshot=lambda: True, find_element=lambda name: (50, 50), screenshot=None)
    monkeypatch.setattr(module.automation, "auto", ui)
    state = {"slots": {0, 1} if case == "retained" else {1}}
    inputs, records = [], []

    def select(order, *, clear_first):
        inputs.append((order, clear_first))
        desired = {i for i, rank in enumerate(order) if rank}
        result = desired if clear_first else state["slots"] | desired
        state["slots"] = {"failed": {1}, "wrong": {0, 4}}.get(case, result)

    monkeypatch.setattr(teams, "_find_selected_badges", lambda scale: [1, 1] if case == "duplicate" else list(state["slots"]))
    monkeypatch.setattr(teams, "_map_selected_matches_to_slots", lambda *args: state["slots"])
    monkeypatch.setattr(teams, "read_battle_sinner_counts", lambda scale: (len(state["slots"]), 2))
    monkeypatch.setattr(teams, "team_formation", select)
    trial = HollowFarm(lambda _: pytest.fail("unexpected wheel OCR"),
                       lambda act, f, ego: records.append(dict(action=act, floor=f, ego=ego)), lambda *a: True)
    trial.ego, trial._prepared = HOLLOW, True
    route = dict(direction="M", available={"M": "boss"}, enter_clicked=True, path=["boss"])
    if case in ("saved", "no_route"):
        trial.restore_first_boss(dict(hollow_restart=True, resumed_scene="mirror_map", floor=1, attempt=2,
                                      last_wave_turn=[1, 1, 1], confirmed_pack="当斩之物"), route)
        route = dict(direction=None, map_alive=12) if case == "saved" else None
    if case in ("failed", "wrong", "duplicate"):
        with pytest.raises(TrialStopped):
            trial.prepare(1, route)
        assert not records
        return
    trial.prepare(1, route)
    trial.start_battle()
    assert not trial.play_turn(object()) and trial.ego is None
    assert inputs == ([] if case == "retained" else [([1] + [0] * 11, False)])
    review = analyze(dict(mode="farm_hard", team=1, farm_profile="hollow", formation_number=9,
                          lineup_actions=records, outcome="running"), [])
    assert any("一层首领" in line and "李箱" in line for line in review["review"])
    trial.prepare(1, dict(direction=None, map_alive=12))
    assert trial.ego == HOLLOW and trial._prepared


@pytest.mark.parametrize("change", [
    dict(hollow_restart=False), dict(resumed_scene="battle"), dict(floor=2), dict(confirmed_pack=""),
    dict(attempt=1), dict(last_wave_turn=[1, 1, 2]),
])
def test_first_boss_map_reentry_does_not_apply_to_a_different_checkpoint(change):
    from tasks.mirror.hollow_farm import HollowFarm, TrialStopped

    info = dict(hollow_restart=True, resumed_scene="mirror_map", floor=1, attempt=2,
                last_wave_turn=[1, 1, 1], confirmed_pack="当斩之物")
    route = dict(direction="U", available={"U": "boss"}, path=["boss"], enter_clicked=True)
    ctrl = HollowFarm(None, None, None)
    with pytest.raises(TrialStopped):
        ctrl.restore_first_boss(info | change, route)
    with pytest.raises(TrialStopped):
        ctrl.restore_first_boss(info, dict(route, enter_clicked=False))


@pytest.mark.parametrize("fault", [None, "base", "text", "name", "duplicate", "score", "info", "locked"])
def test_only_the_named_card_can_be_held(fault):
    rows = [dict(text="侵蚀概率", cx=1100, cy=356, score=.98),
            dict(text="表象放射器", cx=1000, cy=722, score=.99),
            dict(text="空洞", cx=1510, cy=722, score=.98)]
    if fault == "base":
        rows.pop()
    if fault == "text":
        rows[-1]["text"] = "使用空洞"
    if fault == "name":
        rows[-1]["text"] = "凶弹"
    if fault == "duplicate":
        rows.append(dict(rows[-1]))
    if fault == "score":
        rows[-1]["score"] = .6
    if fault == "info":
        rows[0]["text"] = "技能"
    if fault == "locked":
        rows.append(dict(text="资源不足", cx=1500, cy=624, score=.98))
    assert exact_ego_target(rows, HOLLOW) == (None if fault else (1510, 420))
    assert exact_ego_target(rows, FELL_BULLET) is None


@pytest.mark.parametrize("case", [
    "verified", "already_read", "disabled", "missing", "dim", "wrong_size", "different_ego", "wrong_owner",
    "duplicate", "no_header", "no_caption", "weak_caption", "modal", "other_fragment", "conflicting_title",
    "weak", "shifted", "wrong_word", "extra", "missing_piece", "low_piece", "reversed", "split_warning",
])
def test_fragmented_hollow_needs_a_bright_title_and_two_matching_reads(case):
    import numpy as np

    from tasks.mirror.hollow_farm import _wheel_target

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[685:705, 1490:1650] = (145, 190, 223) if case != "dim" else (50, 65, 100)
    rows = [dict(text=t, cx=x, cy=y, score=s) for t, x, y, s in (
        ("更多信息", 1727, 295, .99), ("侵蚀概率", 1497, 354, .99),
        ("表象放射器", 941, 695, .998), ("(", 1572, 694, .65), ("[无法拼点]", 1490, 870, .97))]
    if case == "wrong_size":
        frame = frame[:1080]
    if case == "already_read":
        rows[3].update(text="空洞(le trou)", score=.95)
    if case in {"other_fragment", "wrong_owner"}:
        rows[3 if case == "other_fragment" else 2]["text"] = "乌瞰刀"
    if case == "no_header":
        rows.pop(1)
    if case == "missing":
        rows.pop(3)
    if case == "weak_caption":
        rows[-1]["score"] = .76
    if case == "no_caption":
        rows.pop()
    if case in {"duplicate", "conflicting_title", "modal", "disabled"}:
        rows.append(dict(rows[3], text={"duplicate": "(", "conflicting_title": "别的卡",
                                        "modal": "确认购买", "disabled": "资源不足"}[case]))
    if case == "split_warning":
        rows.extend([dict(rows[-1], text=t) for t in ("无", "法使用")])
    calls = []

    def read(patch):
        calls.append(patch.shape)
        assert np.shares_memory(patch, frame)
        if patch.shape[:2] == (72, 330):
            line = dict(text="空洞（le trou)", cx=166, cy=36, score=.963)
            if case == "weak":
                line["score"] = .84
            if case == "shifted":
                line["cx"] += 38
            if case == "wrong_word":
                line["text"] = "空洞(le truc)"
            return [line, line] if case == "extra" else [line]
        assert patch.shape[:2] == (48, 260)
        pair = [dict(text="空洞(le", cx=98, cy=23, score=.99),
                dict(text="trou)", cx=174, cy=24, score=.997)]
        if case == "missing_piece":
            pair.pop()
        if case == "low_piece":
            pair[0]["score"] = .88
        if case == "reversed":
            pair.reverse()
        return pair

    original = [dict(r) for r in rows]
    result = _wheel_target(frame, rows, FELL_BULLET if case == "different_ego" else HOLLOW, read)
    assert rows == original
    if case == "already_read":
        assert result == (1572, 420) and not calls
    elif case == "verified":
        assert result == (1573, 420) and len(calls) == 2
    else:
        assert result is None
        if case in {"missing", "wrong_size", "different_ego", "dim", "modal", "disabled", "duplicate", "no_header"}:
            assert not calls


@pytest.mark.parametrize("title", ["空洞（le trou)", "空洞(Le Trou)", "空洞（le trou）", "空洞"])
@pytest.mark.parametrize("case", [
    "real", "no_caption", "modal", "unavailable", "funds", "weak", "wrong_owner", "duplicate",
    "lookalike", "wrong_card", "wrong_row", "unbracketed", "weak_caption", "second_warning",
    "doubled_caption", "split_warning", "unseen_header", "wrong_header",
])
def test_hollow_wheel_localized_title_and_unclashable_caption(title, case):
    rows = [dict(text=t, cx=x, cy=y, score=score) for t, x, y, score in [
        ("更多信息", 1068, 300, .999), ("侵蚀概率", 1428, 357, .994),
        ("表象放射器", 915, 696, .997), (title, 1518, 694, .9186), ("[无法拼点]", 1436, 866, .9483),
    ]]
    if case == "no_caption":
        rows.pop()
    elif case == "unseen_header":
        del rows[:2]
    elif case == "wrong_header":
        rows[1].update(cx=815)
    elif case in ("modal", "unavailable", "funds", "second_warning"):
        extra = {"modal": "确认购买", "unavailable": "无法使用", "funds": "资源不足",
                 "second_warning": "[无法拼点]无法激活"}[case]
        rows.append(dict(rows[4], text=extra))
    elif case == "split_warning":
        rows.extend([dict(rows[4], text="无"), dict(rows[4], text="法")])
    elif case == "weak":
        rows[3]["score"] = .89
    elif case == "wrong_owner":
        rows[2]["text"] = "乌瞰刀"
    elif case == "duplicate":
        rows.append(dict(rows[3], text="空洞", cx=2100))
    elif case == "lookalike":
        rows[3]["text"] = "空洞(Boucher un trou)"
    elif case == "wrong_card":
        rows[4].update(cx=900)
    elif case == "wrong_row":
        rows[4].update(cy=625)
    elif case == "unbracketed":
        rows[4].update(text="无法拼点")
    elif case == "weak_caption":
        rows[4].update(score=.68)
    elif case == "doubled_caption":
        rows.append(rows[4].copy())
    assert exact_ego_target(rows, HOLLOW) == ((1518, 420) if case in ("real", "no_caption") else None)
    assert exact_ego_target(rows, FELL_BULLET) is None


def test_team_guard_checks_active_header_and_ordered_identities():
    from module.expert.hollow_farm import roster_matches

    rows = [dict(text=t, cx=x, cy=y, score=.96) for t, x, y in (
        ("编队 #9", 500, 246), ("食指父辈", 632, 617), ("环指子辈", 893, 622),
        ("LV.65", 640, 575), ("LV.65", 915, 577)
    )]
    assert roster_matches(rows)
    confirm = dict(text="确认", cx=2290, cy=1170, score=.99)
    # A visible dropdown row is never the selected title. Both teams
    # actually carry these same two level-65 IDs.
    sidebar = dict(rows[0], cx=254, cy=530)
    assert not roster_matches([sidebar, *rows[1:], confirm])
    assert roster_matches([*rows, sidebar, confirm])
    assert not roster_matches([dict(rows[0], text="流血·镜像迷宫"), *rows[1:], sidebar, confirm])
    assert not roster_matches([*rows, dict(confirm, cx=1410, cy=850)])
    assert not roster_matches([dict(rows[0], text="编队#90"), *rows[1:]])
    assert not roster_matches([dict(rows[0], cy=800), *rows[1:]])
    assert not roster_matches([dict(r, cx=990) if r["text"] == "食指父辈" else r for r in rows])
    assert not roster_matches(rows[:-1])


@pytest.mark.parametrize("issue", [
    "valid", "sidebar_overlap", "duplicate_title", "other_title", "missing_title", "weak_title",
    "save_failed", "covered_save_failed",
    "sidebar_only", "two_confirm", "missing_confirm", "misplaced_confirm", "weak_confirm",
    "unknown_modal", "other_partner", "next_slot", "weak_partner", "missing_partner",
    "shifted_owners", "bad_level", "wrong_row", "wrong_scale",
])
def test_trial_verifies_selected_header_fifth_card_and_entry_on_one_frame(monkeypatch, issue):
    import sys
    from types import SimpleNamespace

    from tasks.mirror.hollow_farm import HollowFarm, TrialStopped

    def item(text, x, y, score=.98):
        return dict(text=text, cx=x, cy=y, score=score)

    rows = [item("编队 #9", 510, 250), item("LV.65", 660, 556, .89), item("食指父辈", 633, 629),
            item("Lv.65", 924, 556), item("环指子辈", 894, 629), item("LV.16", 1723, 555),
            item("LCB", 1724, 594), item("罪人", 1721, 627), item("确认", 2293, 1173),
            item("编队#9", 260, 623 if issue == "sidebar_overlap" else 1011)]
    if issue == "duplicate_title":
        rows.append(item("流血·镜像迷宫", 555, 251))
    elif issue == "other_title":
        rows[0]["text"] = "流血·镜像迷宫"
    elif issue == "missing_title":
        rows.pop(0)
    elif issue == "weak_title":
        rows[0]["score"] = .87
    elif issue == "sidebar_only":
        rows[0].update(cx=260, cy=694)
    elif issue == "two_confirm":
        rows.append(item("确认", 2295, 1172))
    elif issue == "missing_confirm":
        rows.pop(8)
    elif issue == "misplaced_confirm":
        rows[8].update(cx=1300)
    elif issue == "weak_confirm":
        rows[8].update(score=.83)
    elif issue in ("unknown_modal", "covered_save_failed"):
        rows.append(item("是否继续", 1300, 765))
    elif issue == "other_partner":
        rows[6:8] = [item("脑叶公司", 1692, 563), item("黄蜂【变调】", 1656, 629)]
    elif issue == "next_slot":
        rows[6].update(cx=1988)
        rows[7].update(cx=1986)
    elif issue == "weak_partner":
        rows[6].update(score=.68)
    elif issue == "missing_partner":
        rows.pop(7)
    elif issue == "shifted_owners":
        for row in rows[1:5]:
            row["cx"] += 170
    elif issue == "bad_level":
        rows[3]["text"] = "LV.17"
    elif issue == "wrong_row":
        rows[1].update(cy=339)
    shots, reads, notes, captures = [], [], [], []
    frame = SimpleNamespace(size=(1920, 1080) if issue == "wrong_scale" else (2560, 1440))
    auto = SimpleNamespace(take_screenshot=lambda gray: shots.append(gray) or frame)
    monkeypatch.setitem(sys.modules, "module.automation", SimpleNamespace(auto=auto))
    def save(name, image):
        captures.append((name, image))
        if issue.endswith("save_failed"):
            raise OSError("unavailable")

    trial = HollowFarm(lambda image: reads.append(image) or rows, lambda *r: notes.append(r), save)
    if issue in ("valid", "sidebar_overlap", "save_failed"):
        trial.verify_roster()
        assert notes == [("roster_verified", 0, None)]
        assert captures == [("roster_verified", frame)]
    else:
        with pytest.raises(TrialStopped):
            trial.verify_roster()
        assert not notes and captures == [("roster_unknown", frame)]
    assert shots == [False] and reads == ([] if issue == "wrong_scale" else [frame])


def test_ego_unknown_confidence_and_modals_are_not_clickable():
    from module.expert.hollow_farm import blocked_ui

    rows = [dict(text=t, cx=x, cy=y, score=score) for t, x, y, score in (
        ("侵蚀概率", 1010, 346, .95), ("乌瞰刀", 1030, 720, .95), ("凶弹", 1480, 722, None)
    )]
    assert not exact_ego_target(rows, FELL_BULLET)
    rows[2]["score"] = .96
    assert exact_ego_target(rows, FELL_BULLET) == (1480, 420)
    assert blocked_ui(rows + [dict(text="是否继续")])
    assert blocked_ui(rows + [dict(text="CONNECTING")])
    assert not blocked_ui(rows)


def _overclock_panel():
    import numpy as np

    image = np.zeros((1440, 2560, 3), dtype=np.uint8)
    for x in (1372, 1810):
        image[394:762, x:x+9] = (5, 165, 244)
    image[1015:1024, 1410:1770] = (5, 165, 244)
    image[387:629, 1450:1690] = (50, 85, 245)
    image[420:560, 1510:1620] = (210, 232, 255)
    rows = [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in (
        ("更多信息", 1733, 285), ("侵蚀概率", 1478, 346), ("表象放射器", 941, 695),
        ("空洞", 1574, 697), ("OVERCLOCK", 1570, 600), ("[无差别攻击]", 1497, 877),
        ("随机指定目标", 1501, 908), ("抗性信息", 664, 1130))]
    return image, rows


@pytest.mark.parametrize("case", [
    "ready", "missing", "low", "duplicate", "owner", "wrong_ego", "misplaced", "duplicate_card", "wrong_slot",
    "regular", "no_rim", "no_warning", "no_words", "title_only", "small", "prompt", "loss", "no_header",
])
def test_overclock_requires_the_same_localized_card_and_highlight(case):
    from module.expert.hollow_farm import hollow_overclock_target

    frame, rows = _overclock_panel()
    if case == "missing":
        rows.pop(4)
    if case == "low":
        rows[4]["score"] = .83
    if case == "duplicate":
        rows.append(rows[4].copy())
    if case == "duplicate_card":
        rows.append(dict(rows[3], cx=815))
    if case == "owner":
        rows[2]["text"] = "乌瞰刀"
    if case == "wrong_ego":
        rows[3]["text"] = FELL_BULLET
    if case == "misplaced":
        rows[4]["cx"] = 620
    if case == "regular":
        rows[3]["text"] = "空洞(le trou)"
    if case == "no_rim":
        frame[:, 1810:1820] = 0
    if case == "no_warning":
        frame[380:630, 1440:1710] = 0
    if case == "no_words":
        frame[380:630, 1440:1710] = (20, 30, 250)
    if case == "title_only":
        rows.pop(5)
    if case == "small":
        frame = frame[::2, ::2]
    if case in ("prompt", "loss"):
        rows.append(dict(rows[-1], text="确认" if case == "prompt" else "资源不足"))
    if case == "no_header":
        rows.pop(1)
    before = (1518, 420) if case == "wrong_slot" else (1572, 420)
    assert hollow_overclock_target(frame, rows, before) == ((1574, 420) if case == "ready" else None)


@pytest.mark.parametrize("case", [
    "changed", "same", "held", "missing", "prompt", "shifted", "unverified", "wrong_ego", "unclosed", "reused",
    "late", "stopped", "refused",
])
def test_solo_overclock_selects_once_only_on_two_recent_matching_frames(monkeypatch, case):
    from types import SimpleNamespace

    import numpy as np

    import module.automation
    from tasks.mirror import hollow_farm as trial

    held, rows = _overclock_panel()
    fresh = held if case == "reused" else held.copy()
    later = [row.copy() for row in rows]
    if case == "shifted":
        later[3]["cx"] += 10
    if case == "prompt":
        later.append(dict(later[-1], text="确认"))
    if case == "unverified":
        later.pop(4)
    after = np.zeros_like(held)
    if case == "changed":
        after[1090:1190, 1156:1256] = 210
    frames = iter([None if case == "missing" else fresh, held.copy() if case == "unclosed" else after])
    clicks, notes = [], []
    def stop():
        if case == "stopped":
            raise InterruptedError

    monkeypatch.setattr(module.automation, "auto", SimpleNamespace(
        check_stop=stop, mouse_click=lambda x, y: clicks.append((x, y)) or case != "refused"))
    monkeypatch.setattr(trial.time, "sleep", lambda *_: None)
    if case == "late":
        now = iter([10., 13.])
        monkeypatch.setattr(trial, "time", SimpleNamespace(monotonic=lambda: next(now)))
    ctrl = trial.HollowFarm(lambda f: rows if f is held else later,
                            lambda act, *a: notes.append(act), lambda *_: True)
    ctrl.ego = FELL_BULLET if case == "wrong_ego" else HOLLOW
    ctrl._opening = {"actions": ["wheel_probe", "hold_attempt"]}
    battle = SimpleNamespace(_safe_color_screenshot=lambda retries: next(frames),
                             _is_ego_wheel_open=lambda f: (case == "unclosed", ""))
    if case in ("missing", "prompt", "shifted", "unverified", "reused", "late", "stopped", "refused"):
        with pytest.raises(InterruptedError if case == "stopped" else trial.TrialStopped):
            ctrl._select_overclock(battle, held, rows, (1572, 420), 1)
        assert clicks == ([(1574, 420)] if case == "refused" else []) and not notes
    elif case in ("held", "wrong_ego"):
        assert ctrl._select_overclock(battle, held, rows, (1572, 420), 2 if case == "held" else 1) is None
        assert not clicks
    else:
        result = ctrl._select_overclock(battle, held, rows, (1572, 420), 1)
        assert clicks == [(1574, 420)] and notes == ["overclock_tap"]
        assert result is not held and result is not fresh
        assert "skill_changed" not in notes


@pytest.mark.parametrize("case", ["changed", "same", "open", "modal", "missing", "unverified"])
def test_solo_preview_in_fight_requires_its_own_result_before_chaining(monkeypatch, case):
    from types import SimpleNamespace

    import numpy as np

    import module.automation
    from module import expert
    from scripts.ops.mirror_report import analyze
    from tasks.mirror import hollow_farm as trial

    held, rows = _overclock_panel()
    fresh, wheel = held.copy(), np.zeros_like(held)
    initial, assigned, result, ready = [wheel.copy() for _ in range(4)]
    normal = [dict(r) for r in rows[:4]]
    normal[3]["text"] = "空洞(le trou)"
    if case == "changed":
        result[1090:1190, 1156:1256] = 192
    if case == "missing":
        result = None
    elif case == "unverified":
        fresh = wheel.copy()
    shots = iter([initial, assigned, wheel, held, fresh, result, ready])
    actions, keys, holds, clicks, closed, chained = [], [], [], [], [], []

    def read(frame):
        if frame is wheel or (frame is fresh and case == "unverified"):
            return normal
        if frame is result and case == "modal":
            return [*rows, dict(rows[-1], text="确认")]
        return rows

    monkeypatch.setattr(module.automation, "auto", SimpleNamespace(
        check_stop=lambda: None, mouse_click=lambda *xy: clicks.append(xy) or True, key_press=keys.append))
    monkeypatch.setattr(trial.time, "sleep", lambda *_: None)
    battle = SimpleNamespace(
        _safe_color_screenshot=lambda retries: next(shots),
        _fielded_layout=lambda f: [True],
        _compact_lit_gear=lambda *a, **kw: (1350, 1121),
        _LATTICE_CENTER_1440=1206.5, _LATTICE_PITCH_1440=162.125, _SLOT_PORTRAIT_Y_1440=1305,
        _long_press_portrait=lambda *args: holds.append(args),
        _is_ego_wheel_open=lambda f: (f is held or (f is result and case in ("open", "modal")), ""),
        _dismiss_ego_wheel_if_open=lambda f, *a, **kw: closed.append(f is result),
        _ensure_ego_slot_chained=lambda *a: chained.append(True))
    monkeypatch.setattr(expert, "extreme_battle", battle, raising=False)
    ctrl = trial.HollowFarm(read, lambda act, *a: actions.append(act), lambda *a: True)
    ctrl.floor, ctrl.ego, ctrl._prepared = 2, HOLLOW, True
    ctrl.start_battle()
    budget = SimpleNamespace(last_marker=(1, 1, 1))
    if case in ("modal", "missing", "unverified"):
        with pytest.raises(trial.TrialStopped):
            ctrl.play_turn(budget)
        assert keys == ["p"] and not closed
    else:
        assert ctrl.play_turn(budget) and keys == ["p", "enter"]
        ctrl.sample_playback(ready, budget=budget)
        opening = ctrl.opening_for(budget)
        summary = dict(mode="farm_hard", outcome="completed", farm_profile="hollow", lineup_actions=[],
                       battle_events=[dict(floor=2, elapsed_sec=90., farm_opening=opening)])
        report = analyze(summary, [])
        row = report["farm_trial"]["openings"][0]
        assert any("超频预览" in s and "施放待核" in s for s in report["review"])
        assert closed == ([True] if case == "open" else [])
        if case == "changed":
            assert "hollow_selection_overclock_空洞.png" in row["selection"] and len(row["playback"]) == 1
        else:
            assert "playback" not in row and len(row["hold_frames"]) == 3
        opening["actions"].insert(1, "overclock_tap")
        invalid = analyze(summary, [])["farm_trial"]["openings"][0]
        assert not {"hold_frames", "playback", "selection"} & invalid.keys()
    assert not ctrl.play_turn(budget)
    assert len(holds) == 2 and clicks == ([] if case == "unverified" else [(1574, 420)])
    assert chained == ([True] if case == "changed" else [])


def test_same_turn_is_not_overclocked_twice():
    from module.expert.hollow_farm import first_attempt

    assert not first_attempt(None, [], None)
    assert first_attempt((1, 3, 1), [True], HOLLOW)
    assert first_attempt((1, 1, 1), [True, True], FELL_BULLET)
    assert not first_attempt((1, 1, 1), [True, True], HOLLOW)
    assert not first_attempt((1, 1, 1), [True], FELL_BULLET)
    assert not first_attempt((1, 1, 2), [True], HOLLOW)
    assert not first_attempt((1, 1, 1), [True, False, True], FELL_BULLET)


def test_farm_flag_is_local_and_preserves_resume_and_alternate_team(tmp_path, monkeypatch):
    from pathlib import Path

    from scripts.ops.farm_chain import farm_profile_args

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert farm_profile_args(1, []) == []
    marker = tmp_path / ".config/aalc/hollow-farm.enabled"
    marker.parent.mkdir(parents=True)
    marker.touch()
    assert farm_profile_args(1, ["--check-after-clear", "previous"]) == ["--hollow"]
    assert farm_profile_args(1, ["--recover-from", "previous"]) == []
    assert farm_profile_args(2, []) == []


def test_farm_config_only_mutates_a_private_copy():
    from types import SimpleNamespace

    from scripts.ops.run_mirror_cycle import _configure_mirror_team

    original = SimpleNamespace(team_number=1, team_system=0)
    original.model_copy = lambda deep: SimpleNamespace(**vars(original))
    settings = _configure_mirror_team(original, 1, "farm_hard", hollow=True)
    assert settings.team_number == 9 and original.team_number == 1
    assert settings.team_system == 4 and settings.second_system_select == 5
    assert settings.sinner_order == order_for(HOLLOW) and original.team_system == 0
    with pytest.raises(ValueError):
        _configure_mirror_team(original, 2, "endless_15f", hollow=True)


@pytest.mark.parametrize("case", [
    "solo", "boss", "missing", "modal", "same", "partial", "unknown", "still_board", "still_open",
])
def test_turn_does_not_repress_or_claim_a_cast(monkeypatch, case):
    import sys
    from types import SimpleNamespace

    import numpy as np

    from module import expert
    from tasks.mirror import hollow_farm as trial

    observed, captures = [], []
    keys, presses = [], []
    monkeypatch.setattr(trial, "time", SimpleNamespace(sleep=lambda seconds: None, monotonic=lambda: 1.0))
    monkeypatch.setitem(sys.modules, "module.automation", SimpleNamespace(
        auto=SimpleNamespace(key_press=keys.append, screenshot=None)))
    frame = np.zeros((1440, 2560, 3), np.uint8)
    changed = frame.copy()
    if case != "same":
        changed[1090:1190, 1000:1450] = 180
    wheel = frame.copy()
    shots = iter([frame, frame, wheel, wheel if case == "still_open" else changed, frame])
    layout = [True, True] if case == "boss" else [True]
    if case == "partial":
        layout = None
    fake = SimpleNamespace(
        _safe_color_screenshot=lambda retries: next(shots),
        _fielded_layout=lambda image: layout,
        _compact_lit_gear=lambda image, scale, *, opening_slots: (1306 + 76 * opening_slots, 1121),
        _LATTICE_CENTER_1440=1206.5, _LATTICE_PITCH_1440=162.125, _SLOT_PORTRAIT_Y_1440=1305,
        _long_press_portrait=lambda x, y, sec: presses.append((x, y, sec)),
        _is_ego_wheel_open=lambda image: (image is wheel, ""),
        _dismiss_ego_wheel_if_open=lambda *a, **kw: True,
        _ensure_ego_slot_chained=lambda *a: True,
    )
    monkeypatch.setattr(expert, "extreme_battle", fake, raising=False)
    ego = FELL_BULLET if case == "boss" else HOLLOW
    rows = [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in (
        ("侵蚀概率", 1120, 320), ("乌瞰刀" if case == "boss" else "表象放射器", 1050, 718), (ego, 1500, 725))]
    if case == "missing":
        rows.pop()
    if case == "still_board":
        rows = [dict(text=t, cx=1550, cy=y, score=.99) for t, y in (("胜率", 1090), ("伤害", 1170))]
    if case == "modal":
        rows.append(dict(text="确认购买", cx=1400, cy=780, score=.98))
    ctrl = trial.HollowFarm(lambda image: rows, lambda action, *a: observed.append(action),
                            lambda label, frame: captures.append(label) or True)
    ctrl.ego = ego
    ctrl._prepared = True
    ctrl.start_battle()
    from module.expert.progress_watchdog import BattleTimeBudget

    budget = BattleTimeBudget(0, last_marker=None if case == "unknown" else (1, 1, 1))
    if case == "modal":
        with pytest.raises(trial.TrialStopped):
            ctrl.play_turn(budget)
        assert keys == ["p"] and len(presses) == 1
    elif case in ("partial", "unknown"):
        assert not ctrl.play_turn(budget) and not keys and not presses
    else:
        assert ctrl.play_turn(budget)
        assert keys == ["p", "enter"]
        assert len(presses) == (1 if case in ("missing", "still_board") else 2)
        assert presses[0][2] == .95
        assert ("wheel_not_open" in observed) == (case == "still_board")
        assert ("target_unverified" in observed) == (case == "missing")
        assert ("skill_changed" in observed) == (case in ("boss", "solo"))
    assert not ctrl.play_turn(budget)
    assert keys.count("enter") <= 1
    assert "cast" not in observed
    ctrl.sample_playback(frame, budget=budget)
    assert any(tag.startswith("playback_") for tag in captures) == (case in ("boss", "solo"))
    opening = ctrl.opening_for(budget)
    if case in ("same", "still_open"):
        from scripts.ops.mirror_report import analyze

        reason = "wheel_open_after_hold" if case == "still_open" else "slot_unchanged"
        assert opening["actions"] == ["wheel_probe", "hold_attempt", reason, "submitted"]
        assert opening["hold_frames"] == [
            f"hollow_{reason}_空洞_0_{stage}.png" for stage in ("assigned", "wheel", "held")]
        assert len(captures) == 3
        opening["floor"] = 2
        report = analyze(dict(mode="farm_hard", farm_profile="hollow", outcome="completed", lineup_actions=[],
                              battle_events=[dict(floor=2, elapsed_sec=20, farm_opening=opening)]), [])
        assert report["farm_trial"]["openings"][0]["hold_frames"] == opening["hold_frames"]
        assert any(("轮盘仍在" if case == "still_open" else "未检测到下排技能变化") in s for s in report["review"])
    if case in ("missing", "still_board"):
        from scripts.ops.mirror_report import analyze

        opening["floor"] = 1
        result = analyze(dict(mode="farm_hard", farm_profile="hollow", outcome="completed", lineup_actions=[],
                              battle_events=[dict(floor=1, elapsed_sec=20, farm_opening=opening)]), [])
        assert any(("仍在选牌" if case == "still_board" else "未核实目标卡") in line for line in result["review"])
    if case in ("boss", "solo"):
        assert set(opening["selection"]) == {
            f"hollow_selection_{tag}.png" for tag in (f"wheel_{ego}_0", f"held_{ego}", f"assigned_{ego}")
        }
    else:
        assert "selection" not in opening and "playback" not in opening


@pytest.mark.parametrize("ego", [HOLLOW, FELL_BULLET])
def test_changed_opening_keeps_same_fight_proof_after_a_prior_failed_hold(tmp_path, monkeypatch, ego):
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from scripts.ops import mirror_report, run_mirror_cycle
    from tasks.mirror import hollow_farm as trial

    now = 10.
    monkeypatch.setattr(trial, "time", SimpleNamespace(monotonic=lambda: now))
    mirror = SimpleNamespace()
    run_mirror_cycle._attach_hollow_farm(mirror, tmp_path, [])
    ctrl = mirror.farm_strategy
    ctrl.ego, ctrl.floor = ego, 4
    events = []

    def picture(value):
        return np.full((32, 48, 3), value, np.uint8)

    for i in (1, 2, 3):
        budget = object()
        ctrl._prepared = True
        ctrl.start_battle()

        def dispatch(b):
            ctrl._note("wheel_probe")
            ctrl._stills[f"wheel_{ego}_0"] = picture(10 * i)
            ctrl._note("hold_attempt")
            ctrl._stills[f"held_{ego}"] = picture(10 * i + 1)
            if i != 1:
                ctrl._note("skill_changed")
                ctrl._stills[f"assigned_{ego}"] = picture(10 * i + 2)
            ctrl._note("submitted")
            if i != 1:
                ctrl.track_submission()
            return True

        monkeypatch.setattr(ctrl, "_play_opening", dispatch)
        assert ctrl.play_turn(budget)
        ctrl.sample_playback(picture(99), budget=object())
        now += .5
        ctrl.sample_playback(picture(10 * i + 3), budget=budget)
        now += 1.25
        ctrl.sample_playback(picture(10 * i + 4), budget=budget)
        assert ctrl.opening_for(object()) is None
        opening = ctrl.opening_for(budget)
        assert opening == ctrl.opening_for(budget)
        events.append(dict(floor=4, elapsed_sec=35., farm_opening=opening))
    summary = dict(outcome="completed", mode="farm_hard", formation_number=9, farm_profile="hollow",
                   lineup_actions=[], battle_events=events, elapsed_sec=110., battle_total_time=105.)
    report = mirror_report.review_cycle(tmp_path, summary)
    first, second, third = report["farm_trial"]["openings"]
    for other in (first, third):
        assert "playback" not in other and "selection" not in other
    assert second["battle"] == 2 and second["ego"] == ego
    assert [item["after_submit_sec"] for item in second["playback"]] == [.5, 1.75]
    assert not any("cast" in k for k in second)

    def pixels(name):
        with Image.open(tmp_path / name) as img:
            return img.getpixel((0, 0))[0]

    assert sorted(pixels(name) for name in second["selection"]) == [20, 21, 22]
    assert [pixels(row["image"]) for row in second["playback"]] == [23, 24]
    assert pixels(f"hollow_wheel_{ego}_0.png") == 10
    assert mirror_report.review_cycle(tmp_path, summary, reuse=True)["farm_trial"] == report["farm_trial"]


@pytest.mark.parametrize("ego,index", [(HOLLOW, 0), (FELL_BULLET, 0), (FELL_BULLET, 1)])
@pytest.mark.parametrize("case", ["ok", "partial", "unrelated", "duplicate", "wrong_action", "wrong_slot"])
def test_hold_evidence_cannot_mix_battles_or_reuse_an_earlier_wheel(tmp_path, monkeypatch, ego, index, case):
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from scripts.ops import mirror_report, run_mirror_cycle

    mirror = SimpleNamespace()
    run_mirror_cycle._attach_hollow_farm(mirror, tmp_path, [])
    ctrl = mirror.farm_strategy
    ctrl.floor, ctrl.ego = 4, ego
    reason = "wheel_open_after_hold"
    expected = [f"hollow_{reason}_{ego}_{index}_{tag}.png" for tag in ("assigned", "wheel", "held")]
    if case == "partial":
        Image.new("RGB", (4, 4), "red").save(tmp_path / expected[1])
    events = []
    for i in range(3):
        ctrl._prepared = True
        ctrl.start_battle()
        budget = object()

        def dispatch(_budget):
            def picture(n):
                return np.full((10, 20, 3), 10*i+n, np.uint8)

            ctrl._note("wheel_probe")
            ctrl._stills[f"wheel_{ego}_{index}"] = picture(2)
            if not i:
                ctrl._note("target_unverified")
            else:
                ctrl._note("hold_attempt")
                ctrl._stills[f"held_{ego}"] = picture(3)
                ctrl._unverified_hold(reason, index, picture(1))
            ctrl._note("submitted")
            return True

        monkeypatch.setattr(ctrl, "_play_opening", dispatch)
        assert ctrl.play_turn(budget)
        assert len(list(tmp_path.glob("*_assigned.png"))) == int(i == 2)
        entry = ctrl.opening_for(budget)
        assert entry == ctrl.opening_for(budget)
        assert not any(k in entry for k in ("playback", "selection"))
        events.append(dict(floor=4, elapsed_sec=35., farm_opening=entry))
        if i == 1:
            if case != "partial":
                assert entry["hold_frames"] == expected
                with Image.open(tmp_path / expected[1]) as img:
                    assert img.getpixel((0, 0))[0] == 12
            else:
                assert "hold_frames" not in entry
        else:
            assert "hold_frames" not in entry
    with Image.open(tmp_path / f"hollow_wheel_{ego}_{index}.png") as img:
        assert img.getpixel((0, 0))[0] == 2
    middle = events[1]["farm_opening"]
    if case == "duplicate":
        middle["hold_frames"][-1] = middle["hold_frames"][0]
    elif case == "unrelated":
        middle["hold_frames"][-1] = f"../hollow_held_{ego}.png"
    elif case == "wrong_action":
        middle["actions"][-2] = "skill_changed"
    elif case == "wrong_slot":
        middle["hold_frames"][1] = f"hollow_{reason}_{ego}_{1-index}_wheel.png"
    summary = dict(mode="farm_hard", outcome="completed", farm_profile="hollow", lineup_actions=[],
                   battle_events=events, elapsed_sec=165., battle_total_time=105.)
    rows = mirror_report.analyze(summary, [])["farm_trial"]["openings"]
    assert [row["battle"] for row in rows if row.get("hold_frames")] == ([2] if case == "ok" else [])


def test_old_hold_without_comparison_has_no_assumed_wheel_or_skill_result():
    from scripts.ops.mirror_report import analyze

    opening = dict(floor=2, ego=HOLLOW, actions=["wheel_probe", "hold_attempt", "submitted"],
                   elapsed_sec=5.3, hold_frames=["hollow_held_空洞.png"])
    report = analyze(dict(mode="farm_hard", farm_profile="hollow", outcome="completed", lineup_actions=[],
                          battle_events=[dict(floor=2, elapsed_sec=35., farm_opening=opening)]), [])
    assert "hold_frames" not in report["farm_trial"]["openings"][0]
    assert any("长按后没有技能变化记录" in s for s in report["review"])
    assert not any("轮盘仍在" in s for s in report["review"])


def test_hollow_capture_failure_or_existing_file_never_counts_as_new_evidence(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PIL import Image

    from scripts.ops.run_mirror_cycle import _attach_hollow_farm

    mirror = SimpleNamespace()
    _attach_hollow_farm(mirror, tmp_path, [])
    ctrl = mirror.farm_strategy
    old = tmp_path / "hollow_wheel.png"
    old.write_bytes(b"prior")
    img = Image.new("RGB", (8, 8))
    assert ctrl.capture("wheel", img) is False and old.read_bytes() == b"prior"
    assert ctrl.capture("empty", None) is False

    def cannot_save(*a, **kw):
        raise OSError("out of space")

    monkeypatch.setattr(Image.Image, "save", cannot_save)
    assert ctrl.capture("held", img) is False
    assert not (tmp_path / "hollow_held.png").exists()


@pytest.mark.parametrize("change", ["ego", "early", "late", "duplicated", "unfinished", "old_name", "boolean"])
def test_playback_cannot_be_reconstructed_from_a_different_or_incomplete_submission(change):
    from scripts.ops.mirror_report import _opening_costs

    shot = dict(image="hollow_playback_空洞_1.png", after_submit_sec=1.5)
    opening = dict(floor=4, ego=HOLLOW, actions=["hold_attempt", "skill_changed", "submitted"],
                   elapsed_sec=3., playback=[shot], selection=["hollow_selection_held_空洞.png"])
    if change == "ego":
        opening["ego"] = FELL_BULLET
    elif change == "duplicated":
        opening["playback"].append(shot.copy())
    elif change == "unfinished":
        opening["actions"].pop()
    elif change == "old_name":
        shot["image"] = "../hollow_playback_空洞_1.png"
    else:
        shot["after_submit_sec"] = {"early": .5, "late": 9., "boolean": True}[change]
    row, = _opening_costs([dict(floor=4, elapsed_sec=30., farm_opening=opening)])
    assert "playback" not in row and "selection" not in row


@pytest.mark.parametrize("ego", [HOLLOW, FELL_BULLET])
def test_redispatch_needs_another_verified_deployment_even_with_wave_one(monkeypatch, ego):
    import sys
    from types import SimpleNamespace

    from module.expert import extreme_battle as battle
    from tasks.mirror import hollow_farm as trial

    seen = []
    monkeypatch.setitem(sys.modules, "module.automation", SimpleNamespace(auto=SimpleNamespace(key_press=seen.append)))
    monkeypatch.setattr(trial, "time", SimpleNamespace(sleep=lambda _: None, monotonic=lambda: 1.))
    frame = _opening_frame(1 if ego == HOLLOW else 2)
    monkeypatch.setattr(battle, "_safe_color_screenshot", lambda retries: frame)
    monkeypatch.setattr(battle, "_long_press_portrait", lambda *a: seen.append("wheel"))
    monkeypatch.setattr(battle, "_is_ego_wheel_open", lambda *a: (False, ""))
    ctrl = trial.HollowFarm(lambda _: [], lambda *a: None, lambda *a: None)
    ctrl.ego, ctrl.floor = ego, 4
    for prepared in (True, False, True):
        if prepared:
            ctrl._prepared = True
        ctrl.start_battle()
        budget = SimpleNamespace(last_marker=(1, 1, 1))
        assert ctrl.play_turn(budget) is prepared
        assert not ctrl.play_turn(budget)
        assert seen == (["p", "wheel", "enter"] if prepared else [])
        seen.clear()


def test_fallback_preserves_an_unverified_battle_instead_of_retrying(monkeypatch):
    from types import SimpleNamespace

    from PIL import Image

    from module.expert import extreme_battle
    from tasks.mirror import mirror
    from tasks.mirror.hollow_farm import TrialStopped

    run = object.__new__(mirror.Mirror)
    run.floor, run.current_floor_start_time, run.LOOP_COUNT = 1, None, 250
    run._dismiss_battle_defeat_modal = run._try_escape_hidden_encounter = lambda: False
    attempts = []

    def stop():
        attempts.append("dispatch")
        raise TrialStopped("unknown wheel")

    run._dispatch_fight = stop
    frame = Image.new("L", (64, 36))
    controller = SimpleNamespace(screenshot=frame, take_screenshot=lambda: frame,
                                 click_element=lambda *a, **k: False, find_element=lambda *a, **k: False,
                                 find_text_element=lambda *a, **k: False)
    monkeypatch.setattr(mirror, "auto", controller)
    monkeypatch.setattr(mirror, "cfg", SimpleNamespace(floor_3_exit=False, set_win_size=1440))
    monkeypatch.setattr(mirror, "ImageUtils", SimpleNamespace(get_bbox=lambda _: (), load_image=lambda _: None))
    monkeypatch.setattr(mirror, "retry", lambda: None)
    monkeypatch.setattr(mirror, "battle", SimpleNamespace(fail_times=0, identify_keyword_turn=True))
    monkeypatch.setattr(mirror, "event_handling", SimpleNamespace(
        check_continue_visible=lambda _: pytest.fail("a battle stop fell through to the event handler")))
    monkeypatch.setattr(extreme_battle, "_detect_screen_phase", lambda *_: "select")
    with pytest.raises(TrialStopped, match="unknown wheel"):
        run.run()
    assert attempts == ["dispatch"]


def _opening_frame(width):
    import numpy as np

    # Aligned with the two-slot frame and the lit three-to-five slot fixtures.
    board = np.zeros((1440, 2560, 3), np.uint8)
    x = {1: 1382, 2: 1458}[width]
    gold = (106, 198, 251)
    board[1035:1105, x-86:x+94] = (23, 110, 248)
    board[1105:1145, x-31:x+31] = gold
    for y in (1090, 1170):
        board[y-5:y+5, x+127:x+225] = gold
    for post in ((1112, 1312) if width == 1 else (1031, 1393)):
        board[1244:1395, post-2:post+3] = gold
    for cx in ((1206,) if width == 1 else (1125, 1288)):
        board[1364:1405, cx-67:cx-40] = 170
        board[1360:1409, cx+19:cx+42] = 160
    return board


@pytest.mark.parametrize("case,opened", [
    ("right", [1288]), ("left", [1125]), ("unavailable", [1288]), ("modal", [1288]),
    ("missing", [1125, 1288]), ("ambiguous", [1125, 1288]), ("moved", [1125, 1288]),
    ("one_face", [1125, 1288]), ("wrong_partner", [1125, 1288]),
])
def test_duo_skips_only_the_verified_partner_and_rechecks_the_card(monkeypatch, case, opened):
    import sys
    from types import SimpleNamespace

    import cv2
    import numpy as np
    from PIL import Image

    from module.expert import extreme_battle as battle
    from tasks.mirror import hollow_farm as trial

    rng = np.random.default_rng(123)
    deploy = np.zeros((1440, 2560), np.uint8)
    faces = {}
    for slot in range(1, 13):
        x = round(211.5 + (slot-1) * 154.54)
        face = rng.integers(0, 256, (66, 66), dtype=np.uint8)
        if case == "ambiguous" and slot == 7:
            face = deploy[1289:1355, 179:245]
        deploy[1289:1355, x-33:x+33] = face
        faces[slot] = cv2.resize(face, (68, 69))[:, :, None]
    if case == "missing":
        deploy[:] = 0
    keys, holds, notes = [], [], []
    auto = SimpleNamespace(screenshot=Image.fromarray(deploy), take_screenshot=lambda: True,
                           find_element=lambda name: (2000, 200), key_press=keys.append)
    monkeypatch.setitem(sys.modules, "module.automation", SimpleNamespace(auto=auto))
    monkeypatch.setitem(sys.modules, "tasks.teams.team_formation", SimpleNamespace(
        _find_selected_badges=lambda _: [0, 4], _map_selected_matches_to_slots=lambda *_: {0, 4},
        read_battle_sinner_counts=lambda _: (2, 12), team_formation=lambda *_: pytest.fail("already selected")))
    monkeypatch.setattr(trial, "time", SimpleNamespace(sleep=lambda _: None, monotonic=lambda: 1.0))
    assigned = _opening_frame(2)
    partner = 7 if case == "wrong_partner" else 5
    owners = [1, 5] if case == "left" else [partner, 1]
    for x, owner in zip((1125, 1288), owners):
        assigned[1285:1354, x-34:x+34] = faces[owner]
    before = assigned.copy()
    if case == "moved":
        before[1285:1354, 1091:1159] = faces[1]
        before[1285:1354, 1254:1322] = faces[5]
    if case == "one_face":
        before[1285:1354, 1091:1159] = 0
    shot = [before, assigned]

    def read(frame):
        if case == "modal":
            return [dict(text="确认购买")]
        rows = [dict(text="侵蚀概率", cx=1200, cy=260, score=.99)]
        if holds[-1] == (1125 if case == "left" else 1288) and case != "unavailable":
            rows.extend(dict(text=text, cx=x, cy=690, score=.99) for text, x in (("乌瞰刀", 1040), ("凶弹", 1510)))
        return rows

    ctrl = trial.HollowFarm(read, lambda action, *_: notes.append(action), lambda *_: None)
    ctrl.prepare(4, dict(enter_clicked=True, direction="M", available={"M": "boss"}, path=["boss"]))
    ctrl.start_battle()
    monkeypatch.setattr(battle, "_safe_color_screenshot", lambda retries: shot.pop(0) if shot else assigned)
    monkeypatch.setattr(battle, "_long_press_portrait", lambda x, y, duration: holds.append(x))
    monkeypatch.setattr(battle, "_is_ego_wheel_open", lambda frame: (False, ""))
    monkeypatch.setattr(battle, "_dismiss_ego_wheel_if_open", lambda *a, **kw: True)
    budget = SimpleNamespace(last_marker=(1, 1, 1))
    if case == "modal":
        with pytest.raises(trial.TrialStopped):
            ctrl.play_turn(budget)
        assert keys == ["p"]
    else:
        assert ctrl.play_turn(budget)
        assert keys == ["p", "enter"]
    assert holds == opened + ([] if case in ("modal", "unavailable") else [1510])
    assert notes.count("owner_right") == int(opened == [1288])
    assert notes.count("owner_left") == int(opened == [1125])
    assert notes.count("wheel_probe") == len(opened)
    assert "skill_changed" not in notes


@pytest.mark.parametrize("width,x", [(1, 1382), (2, 1458)])
def test_hollow_checks_short_board_without_promoting_unrelated_orange_pixels(width, x):
    from module.expert import extreme_battle as eb

    board = _opening_frame(width)
    assert eb._fielded_layout(board) == [True] * width
    assert eb._compact_lit_gear(board, 1.0) is None
    assert eb._compact_lit_gear(board, 1.0, opening_slots=width) == (x, 1121)
    assert eb._compact_lit_gear(board, 1.0, opening_slots=3-width) is None
    for y1, y2, x1, x2 in [(1090, 1152, x-33, x+33), (1030, 1090, x-90, x+97),
                           (1060, 1118, x+125, x+227), (1142, 1198, x+125, x+227),
                           (1240, 1410, 1020, 1120), (1360, 1410, 1150, 1360)]:
        hidden = board.copy()
        hidden[y1:y2, x1:x2] = 0
        hidden[1060:1140, 1800:1910] = (23, 110, 248)
        assert eb._compact_lit_gear(hidden, 1.0, opening_slots=width) is None
    if width == 2:
        # A solo survivor's second action is not a second combatant.
        board[1364:1405, 1288-67:1288-40] = 38
        assert eb._fielded_layout(board) == [True, False]
        assert eb._compact_lit_gear(board, 1.0, opening_slots=width) is None


@pytest.mark.parametrize("width,x", [(1, 1382), (2, 1458)])
def test_unassigned_opening_only_accepts_anchored_buttons_before_win_rate(monkeypatch, width, x):
    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    frame = _opening_frame(width)
    frame[1010:1220, x-100:x+95] = 0
    assert eb._compact_lit_gear(frame, 1.0, opening_slots=width) is None
    labels = ["胜率", "伤害"]
    monkeypatch.setattr(ss, "_safe_ocr", lambda _: (labels, [(96, 90), (96, 170)]))
    assert not eb._opening_assignment_visible(frame, width)
    card = ss._get_template("assets/images/default/share/battle/win_rate_card.png")
    frame[1053:1053+card.shape[0], x+101:x+101+card.shape[1]] = card
    assert eb._opening_assignment_visible(frame, width)
    assert not eb._opening_assignment_visible(frame, 3-width)
    assert eb._compact_lit_gear(frame, 1.0, opening_slots=width) is None
    labels.reverse()
    assert not eb._opening_assignment_visible(frame, width)
    labels.reverse()
    frame[1140:1200, x+130:x+235] = 0
    assert not eb._opening_assignment_visible(frame, width)


@pytest.mark.parametrize("case", ["ok", "no_red", "weak", "moved", "wrong_label", "two"])
def test_solo_forest_requires_both_control_labels_and_a_fixed_red_edge(monkeypatch, case):
    import numpy as np

    from module.expert import extreme_battle as eb
    from module.expert import screen_state as ss

    width = 2 if case == "two" else 1
    x = 1382 if width == 1 else 1458
    frame = _opening_frame(width)
    frame[1010:1220, x-100:x+95] = 0
    card = ss._get_template("assets/images/default/share/battle/win_rate_card.png").copy()
    if case == "no_red":
        card[:, :, 2] = np.flipud(card[:, :, 2])
    left = x + (110 if case == "moved" else 100)
    frame[1053:1202, left:left+28] = card
    monkeypatch.setattr(ss, "_match_template_presence", lambda *a, **kw: (False, .72 if case == "weak" else .773, None))
    words = ["胜率", "伤害" if case != "wrong_label" else "确认"]
    monkeypatch.setattr(ss, "_safe_ocr", lambda _: (words, [(95, 90), (94, 170)]))
    assert eb._opening_assignment_visible(frame, width) is (case == "ok")
    assert eb._compact_lit_gear(frame, 1., opening_slots=width) is None


@pytest.mark.parametrize("case", [
    "ok", "after_key", "progress", "changed_turn", "two", "prior_resume", "other_profile", "other_team",
    "floor", "lost_roster", "fee", "missing", "early", "late", "wrong_node", "bad_count", "different_ego",
])
def test_solo_resume_only_from_original_pre_input_guard(tmp_path, monkeypatch, case):
    import os

    from scripts.ops import mirror_recovery as r
    from scripts.ops.mirror_decisions import DecisionLedger
    from scripts.ops.mirror_state import write_json
    from tasks.mirror.hollow_farm import HollowFarm, TrialStopped

    source = tmp_path / "farm_check"
    ledger = DecisionLedger(source)
    ledger.record(1, "pack", refresh=False, candidate="当斩")
    ledger.record(1, "pack_exit", title="当斩", left_screen=True)
    ledger.record(1, "route", direction="M", available={"M": "boss"}, path=["boss"])
    ledger.record(1, "route_click", clicked=case != "wrong_node")
    roster = dict(attempt=1, wave=1, first_turn=1, last_turn=1, first_visible=1, last_visible=1)
    opening = dict(ego=HOLLOW, floor=1, actions=["bar_unconfirmed"])
    event = dict(floor=1, progress_updates=0, last_wave_turn=[1, 1, 1], recent_wave_turns=[[1, 1, 1]],
                 verified_advances=0, battle_restarts=0, exit_scene=None, deadline_reached=False,
                 stalled=False, interrupted_by="hollow_unverified", wave_rosters=[roster], farm_opening=opening)
    actions = [dict(action="roster_verified", floor=0, ego=None),
               dict(action="retained", floor=1, ego=HOLLOW), dict(action="bar_unconfirmed", floor=1, ego=HOLLOW)]
    s = dict(outcome="hollow_unverified", error_detail="困五首回合未确认胜率和伤害按钮，保留当前画面",
             mode="farm_hard", team=1, formation_number=9, farm_profile="hollow", gift_systems=["poise", "sinking"],
             start_floor=0, max_floor=1, modules_before=119, starlight_preset="value", entry_starlight=784,
             battle_events=[event], lineup_actions=actions)
    h = dict(floor=1, scene="battle", detail="floor 1", started_at=101, last_touch_at=108,
             last_progress_at=107, modules_before=119)
    if case == "after_key":
        opening["actions"].insert(0, "wheel_probe")
    if case == "progress":
        event["progress_updates"] = 1
    if case == "changed_turn":
        event["last_wave_turn"][-1] = 2
    if case == "two":
        roster["last_visible"] = 2
    if case == "different_ego":
        opening["ego"] = FELL_BULLET
    if case == "lost_roster":
        actions.pop(0)
    s.update({"prior_resume": dict(recovery={"attempt": 1}), "other_profile": dict(farm_profile="default"),
              "other_team": dict(team=2), "floor": dict(max_floor=2), "fee": dict(modules_after=114),
              "bad_count": dict(modules_before=9)}.get(case, {}))
    write_json(source / "cycle_summary.json", s)
    write_json(source / "last_progress.json", h)
    for name, stamp in (("lobby_before.png", 100), ("hollow_roster_verified.png", 102),
                        ("starlight_entry.png", 103), ("floor_decisions.json", 106), ("last_progress.json", 108),
                        ("hollow_controls_空洞.png", 105 if case == "early" else 110),
                        ("cycle_summary.json", 200 if case == "late" else 111)):
        path = source / name
        path.touch()
        os.utime(path, (stamp, stamp))
    if case == "missing":
        (source / "hollow_controls_空洞.png").unlink()
    if case != "ok":
        with pytest.raises(r.RecoveryDenied):
            r.checkpoint(source, "farm_hard", 1, "value")
        return
    info = r.checkpoint(source, "farm_hard", 1, "value")
    assert info["hollow_controls"] and info["last_wave_turn"] == [1, 1, 1]
    trial = HollowFarm(None, None, None)
    with pytest.raises(TrialStopped):
        trial.restore_unassigned(info)
    trial.restore_unassigned(dict(info, resumed_scene="battle"))
    trial.start_battle()
    assert trial.ego == HOLLOW and trial._fresh_opening
    trial.start_battle()
    assert not trial._fresh_opening


@pytest.mark.parametrize("issue", ["none", "stale", "busy", "process", "different", "external", "missing", "low"])
def test_restarted_farm_requires_itemized_daily_receipts(monkeypatch, issue):
    from types import SimpleNamespace

    from scripts.ops import daily_schedule
    from scripts.ops import mirror_recovery as r

    payments = [dict(number=1, before=126, after=123), dict(number=2, before=119, after=116),
                dict(number=3, before=116, after=113)]
    if issue == "different":
        payments[1]["before"] = 120
    balance = 9 if issue == "low" else 114 if issue == "external" else 113
    plan = SimpleNamespace(data=dict(modules=balance, updated_at=10 if issue == "stale" else 20,
                                     exp_receipts=payments[:2] if issue == "missing" else payments),
                           status=lambda: "pending" if issue == "busy" else "complete")
    monkeypatch.setattr(daily_schedule, "DailyPlan", lambda: plan)
    monkeypatch.setattr(r, "current_game_start", lambda: 17 if issue == "process" else 15)
    info = dict(modules_before=119, landing_game=15)
    if issue != "none":
        with pytest.raises(r.RecoveryDenied):
            r.verify_hollow_balance(info, balance)
        return
    r.verify_hollow_balance(info, balance)
    assert info["modules_before"] == 119 and info["landing_modules"] == 113
    assert info["daily_exp_debits"] == payments[1:]


@pytest.mark.parametrize("dialog", [False, True])
@pytest.mark.parametrize("issue", ["none", "wrong_pack", "short_key", "same_name_elsewhere", "wrong_process", "stars"])
def test_frozen_save_checks_pack_in_active_row_on_both_screens(monkeypatch, dialog, issue):
    from scripts.ops import mirror_recovery as r

    monkeypatch.setattr(r, "current_game_start", lambda: 18 if issue == "wrong_process" else 17)
    info = dict(floor=1, mode="farm_hard", hollow_restart=True, confirmed_pack="当斩之物", landing_game=17,
                entry_starlight=784)
    title = {"wrong_pack": "另一主题", "short_key": "当斩"}.get(issue, "当斩之物")
    labels = [("探索状态", 1880, 311), ("西西弗之镜第1层", 2158, 311), ("进入", 2230, 980),
              ("785" if issue == "stars" else "784", 2330, 220),
              (title + " [HARD]", 2100,
               900 if issue == "same_name_elsewhere" else 404)]
    if dialog:
        labels.extend([("迷宫进度", 1280, 500), ("继续", 1280, 790), ("终止探索", 1280, 900), ("取消", 1280, 1000)])
    screen = dict(source="live_display", display_alive=True, scene="pause_dialog" if dialog else "mirror_map",
                  processes=dict(limbus=[dict(pid=1)], ops_runners=[]), floor_hint=1, image_size=(2560, 1440),
                  ocr_items=[dict(text=t, cx=x, cy=y) for t, x, y in labels])
    if issue == "none":
        assert r.check_save(info, screen, dialog=dialog) == ((1280, 790) if dialog else None)
    else:
        with pytest.raises(r.RecoveryDenied):
            r.check_save(info, screen, dialog=dialog)


@pytest.mark.parametrize("case", ["ok", "stale", "later_input", "balance", "other", "danger", "mismatch", "team"])
def test_hollow_saved_menu_bridge_needs_both_lobbies_and_untouched_entrance(tmp_path, monkeypatch, case):
    import os

    from scripts.ops import mirror_credit as c
    from scripts.ops import mirror_recovery as r
    from scripts.ops.mirror_state import write_json

    info = dict(landing_game=15 if case != "stale" else 50)
    for i, name in enumerate(("lobby_before.png", "recover_lobby.png", "recover_drive.png", "recover_menu.png")):
        path = tmp_path / name
        path.touch()
        os.utime(path, (20+i, 20+i))
    path = tmp_path / "cycle_summary.json"
    write_json(path, dict(mode="farm_hard", team=2 if case == "team" else 1, outcome="recovery_denied",
                          timestamp="t", error_detail="一层困难卡包或重登进程与原局不符"))
    os.utime(path, (25, 25))
    if case == "later_input":
        (tmp_path / "recover_dialog.png").touch()
    monkeypatch.setattr(r, "inspect_screen", lambda **kw: (dict(source="offline_image", danger_flags=case == "danger",
                                                                matches=case != "mismatch"), 0))
    reads = []

    def fields(info, screen, *, dialog):
        assert not dialog
        if not screen["matches"]:
            raise r.RecoveryDenied("pack mismatch")
        reads.append(screen["source"])

    monkeypatch.setattr(r, "_save_fields", fields)
    monkeypatch.setattr(c, "_ocr", lambda path: path.name)
    monkeypatch.setattr(c, "_field", lambda name, x, *a: ("驾驶席" if case != "other" else "未知") if x == 1963
                        else "115" if case == "balance" and name == "recover_lobby.png" else "113")
    monkeypatch.setattr(r, "verify_hollow_balance", lambda info, n: info.update(landing_modules=n))
    initial = dict(source="live_display", display_alive=True, processes=dict(limbus=[1], ops_runners=[]),
                   ocr_items=[], matches=True)
    if case != "ok":
        with pytest.raises(r.RecoveryDenied):
            r._verify_hollow_menu(tmp_path, info, initial)
        assert "hollow_menu" not in info
        return
    r._verify_hollow_menu(tmp_path, info, initial)
    assert info["landing_modules"] == 113 and info["hollow_menu"]
    assert reads == ["live_display", "offline_image"]


@pytest.mark.parametrize("issue", [
    "none", "other_game", "owner", "busy", "other_board", "same_file", "wrong_wave", "stale", "new_run",
    "different_report", "missing_roster", "wrong_modules", "other_display", "frozen",
])
def test_solo_recovery_requires_two_new_matching_boards_and_same_game(tmp_path, monkeypatch, issue):
    from types import SimpleNamespace

    import cv2

    from module.expert import hollow_farm
    from scripts.ops import mirror_credit
    from scripts.ops import mirror_recovery as r

    src, out = tmp_path / "farm_01", tmp_path / "farm_03"
    src.mkdir()
    out.mkdir()
    if issue == "new_run":
        (tmp_path / "farm_02").mkdir()
    if issue == "same_file":
        (out / "recover_battle_2.png").touch()
    info = dict(hollow_controls=True, source=src.name, started_at=50., interrupted_at=80., modules_before=119)
    initial = dict(source="live_display", display_alive=True, scene="battle", ocr_items=[],
                   processes=dict(limbus=[dict(pid=1)], ops_runners=[]))
    calls = []

    def inspect(**kw):
        calls.append(kw["save_path"])
        if len(calls) == 2:
            if issue == "owner":
                return dict(initial, processes=dict(limbus=[dict(pid=1)], ops_runners=[2])), 0
            if issue == "busy":
                return dict(initial, danger_flags=["unknown"]), 0
            if issue == "wrong_wave":
                return dict(initial, wave_hint="WAVE 2/2"), 0
        return initial, 0

    monkeypatch.setattr(r, "time", SimpleNamespace(time=lambda: 2000. if issue == "stale" else 99.))
    monkeypatch.setattr(r, "current_game_start", lambda **kw: 51. if issue == "other_game" and calls else 10.)
    monkeypatch.setattr(r, "inspect_screen", inspect)
    monkeypatch.setattr(r, "checkpoint", lambda *a: {} if issue == "different_report" else info)
    monkeypatch.setattr(mirror_credit, "_ocr", lambda p: ([], (2560, 1440)))
    monkeypatch.setattr(mirror_credit, "_field", lambda _, x, *a: (
        "驾驶席" if x == 1963 else "118" if issue == "wrong_modules" else "119"))
    monkeypatch.setattr(hollow_farm, "roster_matches", lambda rows, deployment: deployment and issue != "missing_roster")
    monkeypatch.setattr(cv2, "imread", lambda p: "unchanged" if issue == "frozen" else p)
    monkeypatch.setattr(r, "_unassigned_solo_frame", lambda *a: not (issue == "other_board" and len(calls) == 2))
    try:
        ok = r.verify_hollow_controls(src, info, initial, out, ":1" if issue == "other_display" else ":2")
    except r.RecoveryDenied:
        ok = False
    assert ok is (issue == "none")
    assert len(calls) <= 2
    if ok:
        assert len(set(calls)) == 2


@pytest.mark.parametrize("case", ["still", "moving", "far", "other", "portrait", "skill", "buttons", "resources"])
def test_solo_board_only_aligns_moving_enemy_panel(monkeypatch, case):
    import numpy as np

    from module.expert import extreme_battle as eb
    from scripts.ops.mirror_recovery import _unassigned_solo_frame

    monkeypatch.setattr(eb, "_opening_assignment_visible", lambda *a: True)
    monkeypatch.setattr(eb, "_compact_lit_gear", lambda *a, **kw: None)
    monkeypatch.setattr(eb, "_read_wave_turn", lambda *a: ("1/1", "1"))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *_: (False, ""))
    old = np.random.default_rng(1).integers(0, 256, (1440, 2560, 3), dtype=np.uint8)
    new = old.copy()
    if case != "still":
        dx = 13 if case == "far" else 6
        new[691:805, 1910+dx:2210+dx] = old[687:801, 1910:2210]
    boxes = dict(other=(1920, 691, 2100, 789), portrait=(1150, 1250, 1260, 1370),
                 skill=(1160, 1100, 1260, 1190), buttons=(1460, 1040, 1660, 1220),
                 resources=(2423, 258, 2559, 915))
    if case in boxes:
        x, y, x2, y2 = boxes[case]
        new[y:y2, x:x2] = np.roll(new[y:y2, x:x2], 4, axis=0)
    assert _unassigned_solo_frame(new, old) is (case in ("still", "moving"))


@pytest.mark.parametrize("case", ["ok", "other", "later", "started", "stale", "changed", "wrong_team"])
def test_solo_bridge_only_accepts_first_read_only_rejection(tmp_path, monkeypatch, case):
    import os

    import cv2

    from scripts.ops import mirror_recovery as r
    from scripts.ops.mirror_state import write_json

    path = tmp_path / "farm_02"
    info = dict(interrupted_at=60.)
    summary = path / "cycle_summary.json"
    write_json(summary, dict(mode="farm_hard", team=2 if case == "wrong_team" else 1, outcome="recovery_denied",
                             error_detail="other" if case == "other" else "九队首领战操作栏与中断时不一致，保留现场",
                             timestamp="stamp"))
    frame = path / "recover_battle_1.png"
    frame.touch()
    os.utime(frame, (62, 62))
    os.utime(summary, (63, 63))
    if case == "stale":
        info["interrupted_at"] = 62.
    if case == "started":
        (path / "last_progress.json").touch()
    if case == "later":
        (path / "recover_battle_2.png").touch()
    monkeypatch.setattr(cv2, "imread", lambda p: p)
    monkeypatch.setattr(r, "_unassigned_solo_frame", lambda *a: case != "changed")
    assert r._rejected_solo_probe(path, info, None) is (case == "ok")


@pytest.mark.parametrize("stage", ["before", "after"])
def test_unknown_opening_controls_stop_without_falling_through_to_a_second_assignment(monkeypatch, stage):
    import sys
    from types import SimpleNamespace

    from module.expert import extreme_battle as eb
    from tasks.mirror import hollow_farm as trial

    frame = _opening_frame(1)
    invalid = frame.copy()
    invalid[1010:1220] = 0
    invalid[1060:1140, 1800:1910] = (23, 110, 248)
    shots = iter([invalid] if stage == "before" else [frame, invalid])
    keys = []
    monkeypatch.setattr(trial, "time", SimpleNamespace(sleep=lambda seconds: None, monotonic=lambda: 1.))
    monkeypatch.setattr(eb, "_safe_color_screenshot", lambda retries: next(shots))
    monkeypatch.setitem(sys.modules, "module.automation", SimpleNamespace(auto=SimpleNamespace(key_press=keys.append)))
    ctrl = trial.HollowFarm(None, lambda *a: None, lambda *a: None)
    ctrl.ego = HOLLOW
    ctrl._prepared = True
    ctrl.start_battle()
    with pytest.raises(trial.TrialStopped):
        ctrl.play_turn(SimpleNamespace(last_marker=(1, 1, 1)))
    assert keys == ([] if stage == "before" else ["p"])


def test_trial_evidence_only_samples_existing_frames_during_first_changed_submission(monkeypatch):
    from types import SimpleNamespace

    from tasks.mirror import hollow_farm as trial

    now = 10.
    monkeypatch.setattr(trial, "time", SimpleNamespace(monotonic=lambda: now))
    shots = []
    ctrl = trial.HollowFarm(None, None, lambda name, frame: shots.append((name, frame)) or True)
    ctrl.ego = HOLLOW
    ctrl.sample_playback("idle")
    ctrl.start_battle()
    ctrl.sample_playback("ordinary")
    assert not shots
    ctrl.track_submission()
    ctrl.sample_playback(None)
    ctrl.sample_playback("a")
    ctrl.sample_playback("duplicate")
    now += 1.
    ctrl.sample_playback("b")
    now += 9.
    ctrl.sample_playback("late")
    ctrl.start_battle()
    ctrl.track_submission()
    ctrl.sample_playback("next")
    assert [shot for _, shot in shots] == ["a", "b"]
    ctrl.ego = FELL_BULLET
    ctrl.start_battle()
    ctrl.track_submission()
    ctrl.sample_playback("boss")
    ctrl.start_battle()
    now += 1.
    ctrl.sample_playback("other fight")
    assert [shot for _, shot in shots] == ["a", "b", "boss"]
    assert len({n for n, _ in shots}) == 3


@pytest.mark.parametrize("interrupted", [False, True])
def test_dispatch_evidence_stays_with_its_battle_and_does_not_swallow_stop(tmp_path, monkeypatch, interrupted):
    from types import SimpleNamespace

    from scripts.ops import mirror_report as report
    from scripts.ops import run_mirror_cycle as cycle
    from tasks.mirror import hollow_farm as trial

    now = 55.
    monkeypatch.setattr(trial, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(cycle, "time", SimpleNamespace(time=lambda: now))
    actions, events, snapshots = [], [], []
    ctrl = trial.HollowFarm(None, lambda a, f, e: actions.append(dict(action=a, floor=f, ego=e)), None)
    ctrl.floor, ctrl.ego = 5, HOLLOW
    run = SimpleNamespace(floor=5, progress_heartbeat=SimpleNamespace(progress_seq=1),
                          battle_total_time=0, farm_strategy=ctrl)

    def probe(budget):
        nonlocal now
        ctrl._note("wheel_probe")
        now += 2.25
        if interrupted and ctrl.ego == FELL_BULLET:
            raise trial.TrialStopped("uncertain wheel")
        ctrl._note("hold_attempt")
        ctrl._note("skill_changed")
        ctrl._note("submitted")
        return True

    def fight():
        nonlocal now
        ctrl.start_battle()
        budget = run._battle_budget
        budget.observe("1/1", "1", now)
        ctrl.play_turn(budget)
        now += 21.
        budget.observe("1/1", "2", now)
        budget.exit_scene = "reward_card"
        run.battle_total_time += now - budget.started
        return True

    monkeypatch.setattr(ctrl, "_play_opening", probe)
    run._fight = fight
    cycle.watch_battles(run, events, on_record=lambda: snapshots.append(len(events)))
    ctrl._prepared = True
    assert run._fight()
    assert run._fight()  # identical floor and turn, but no new deployment
    ctrl.ego, ctrl._prepared = FELL_BULLET, True
    if interrupted:
        with pytest.raises(trial.TrialStopped, match="uncertain wheel"):
            run._fight()
    else:
        assert run._fight()
    assert snapshots == [1, 2, 3] and "farm_opening" not in events[1]
    assert run._battle_budget is None and run.progress_heartbeat.battle_budget is None
    assert run.battle_total_time == (46.5 if interrupted else 67.5)
    summary = dict(outcome="hollow_unverified" if interrupted else "completed", battle_events=events,
                   farm_profile="hollow", formation_number=9, lineup_actions=actions, mode="farm_hard",
                   elapsed_sec=now-55., battle_total_time=run.battle_total_time)
    review = report.review_cycle(tmp_path, summary)
    first, last = review["farm_trial"]["openings"]
    assert (first["battle"], last["battle"]) == (1, 3)
    assert (first["ego"], last["ego"]) == (HOLLOW, FELL_BULLET)
    assert first["control_sec"] == last["control_sec"] == 2.25
    assert first["last_wave_turn"] == [1, 1, 2] and first["battle_sec"] == 23.25
    assert first["actions"] == ["wheel_probe", "hold_attempt", "skill_changed", "submitted"]
    assert last["interrupted_by"] == ("hollow_unverified" if interrupted else None)
    assert last["exit_scene"] == (None if interrupted else "reward_card")
    assert last["verified_advances"] == int(not interrupted)
    assert last["actions"] == (["wheel_probe"] if interrupted else first["actions"])
    assert last["battle_sec"] == (2.25 if interrupted else 23.25)
    assert any("未核实而停止" in msg for msg in review["review"]) is interrupted
    assert report.review_cycle(tmp_path, summary, reuse=True)["farm_trial"] == review["farm_trial"]


@pytest.mark.parametrize("change", [
    dict(floor=5), dict(ego="其他"), dict(elapsed_sec=-1), dict(elapsed_sec=12),
    dict(actions="hold_attempt"), dict(elapsed_sec=float("nan")), dict(elapsed_sec=True),
])
def test_operation_costs_do_not_reconstruct_legacy_or_mismatched_battles(change):
    from scripts.ops.mirror_report import analyze

    opening = dict(floor=4, ego=HOLLOW, actions=["hold_attempt"], elapsed_sec=2.)
    summary = dict(farm_profile="hollow", lineup_actions=[dict(action="hold_attempt", ego=HOLLOW, floor=4)],
                   battle_events=[dict(floor=4, elapsed_sec=10.),
                                  dict(floor=4, elapsed_sec=10., farm_opening=dict(opening, **change))])
    assert "openings" not in analyze(summary, [])["farm_trial"]


def test_review_differentiates_a_hold_and_a_visual_change():
    from scripts.ops.mirror_report import analyze

    rows = [dict(action=a, floor=1, ego=HOLLOW) for a in ("formed", "hold_attempt", "submitted", "retained")]
    summary = dict(farm_profile="hollow", formation_number=9, lineup_actions=rows)
    report = analyze(summary, [])
    assert report["farm_trial"]["retained"] == 1
    assert report["farm_trial"][HOLLOW] == {"hold_attempt": 1, "skill_changed": 0}
    assert report["farm_trial"][FELL_BULLET]["hold_attempt"] == 0
    assert "duo" not in report["farm_trial"]
    assert "opening_turn_only" not in report["farm_trial"]
    rows.extend([dict(action="wheel_probe", floor=2, ego=HOLLOW),
                 dict(action="owner_left", floor=5, ego=HOLLOW)])
    rows.extend(dict(action=a, floor=4, ego=FELL_BULLET) for a in (
        "opening_turn_only", "owner_right", "wheel_probe", "hold_attempt", "submitted",
        "wheel_probe", "wheel_probe", "submitted"))
    trial = analyze(summary, [])["farm_trial"]
    assert trial["duo"] == dict(owner_left=0, owner_right=1, wheel_probe=3)
    assert trial["opening_turn_only"] == {HOLLOW: 0, FELL_BULLET: 1}
    assert trial[FELL_BULLET] == dict(hold_attempt=1, skill_changed=0)
    assert "farm_trial" not in analyze({}, [])


@pytest.mark.parametrize("state", ["retained", "change", "missing", "partial", "unmatched"])
def test_verified_formation_is_reused_and_badges_must_agree(monkeypatch, state):
    import sys
    from types import SimpleNamespace

    from tasks.mirror import hollow_farm as trial

    calls, notes = [], []
    slots = {1} if state == "retained" else {0}
    counts = [1, 1 if state != "partial" else 2]
    auto = SimpleNamespace(take_screenshot=lambda: True, screenshot=None, find_element=lambda *a: (2400, 100))
    monkeypatch.setitem(sys.modules, "module.automation", SimpleNamespace(auto=auto))

    def deploy(order, clear_first):
        calls.append((order, clear_first))
        if state == "change":
            slots.clear()
            slots.add(1)
        elif state == "partial":
            slots.add(1)

    fake = SimpleNamespace(
        _find_selected_badges=lambda scale: list(slots),
        _map_selected_matches_to_slots=lambda matches, anchor, scale: set() if state == "unmatched" else set(matches),
        read_battle_sinner_counts=lambda scale: (counts.pop(0), 7), team_formation=deploy,
    )
    monkeypatch.setitem(sys.modules, "tasks.teams.team_formation", fake)
    ctrl = trial.HollowFarm(None, lambda *a: notes.append(a), lambda *a: None)
    if state in ("retained", "change"):
        ctrl.prepare(2, None)
        assert notes == [("retained" if state == "retained" else "formed", 2, HOLLOW)]
        from scripts.ops.mirror_report import analyze

        counts[:] = [1]
        ctrl.prepare(4, dict(direction="M", available={"M": "boss"}, enter_clicked=True, path=["boss"],
                             map_sins={"wrath": 1, "pride": 8}))
        assert notes[1:] == [("fell_shortfall", 4, HOLLOW), ("retained", 4, HOLLOW)]
        actions = [dict(action=a, floor=f, ego=e) for a, f, e in notes]
        report = analyze(dict(farm_profile="hollow", formation_number=9, lineup_actions=actions), [])
        assert report["farm_trial"]["fell_shortfalls"] == 1
        assert report["farm_trial"][FELL_BULLET]["hold_attempt"] == 0
    else:
        with pytest.raises(trial.TrialStopped):
            ctrl.prepare(2, None)
        assert not notes
    assert calls == ([] if state in ("retained", "unmatched") else [(order_for(HOLLOW), True)])

@pytest.mark.parametrize("case,expect", [
    ("zero", True), ("turn_only", True), ("count_first", True), ("different_count", False),
    ("wrong_turn", False), ("positive_kills", False), ("wave", False), ("ambiguous", False),
    ("digit_mismatch", False), ("visible_panel", False), ("same_shot", False),
    ("fresh_missing", False), ("bad_shape", False), ("lost_slot", False), ("stable", True),
    ("stable_bad_digit", False),
])
def test_wave_less_turn_one_requires_two_local_readings(monkeypatch, case, expect):
    from types import SimpleNamespace

    from tasks.mirror.hollow_farm import _opening_without_wave

    board = _opening_frame(1)
    previous = board[:, :, 0].copy()
    # In the two real frames the PIL/OpenCV grayscale conversions differ by one.
    board[51:58, 84:102] = 1 if case.startswith("stable") else 21
    if case == "visible_panel":
        previous[60:68, 59:91] = 163
    if case == "lost_slot":
        previous.fill(0)
    fresh = board if case != "fresh_missing" else None
    if case == "bad_shape":
        previous = previous[1:, :]
    if case == "same_shot":
        previous = fresh
    enemy = "0/8 ENEMY TURN 1"
    rows = {
        "zero": (enemy, enemy), "count_first": (enemy, "ENEMY 0/8 TURN 1"),
        "turn_only": ("TURN 1", "TURN 1"), "visible_panel": ("TURN 1", "TURN 1"),
        "wrong_turn": (enemy, "0/8 ENEMY TURN 11"), "positive_kills": ("1/8 ENEMY TURN 1",) * 2,
        "wave": ("2/3 WAVE TURN 1",) * 2, "ambiguous": ("0/8 TURN 1",) * 2,
        "different_count": (enemy, "0/12 ENEMY TURN 1"),
    }
    reads = iter((enemy,) if case.startswith("stable") else rows.get(case, (enemy, enemy)))
    digits = iter(("11" if case == "stable_bad_digit" else "1",) if case.startswith("stable")
                  else ("1", "11" if case == "digit_mismatch" else "1"))
    from module.expert import extreme_battle

    probe = SimpleNamespace(_default_ocr_text=lambda _: next(reads),
                            _fielded_layout=extreme_battle._fielded_layout,
                            _read_turn_digits=lambda _: next(digits))
    assert _opening_without_wave(probe, previous, fresh, [True]) is expect


@pytest.mark.parametrize("state", ["prepared", "duo", "restart", "handover", "reentry", "later",
                                   "prior", "changed", "extra", "unprepared", "no_frame"])
def test_missing_wave_is_never_fabricated_or_reused(monkeypatch, state):
    import sys
    from types import SimpleNamespace

    from module.expert import extreme_battle as battle
    from module.expert.progress_watchdog import BattleTimeBudget
    from tasks.mirror import hollow_farm as trial

    keys, notes = [], []
    duo = state == "duo"
    image = _opening_frame(2 if duo or state == "extra" else 1)
    frame = None if state == "no_frame" else image[:, :, 0].copy()
    auto = SimpleNamespace(take_screenshot=lambda: True, screenshot=frame,
                           find_element=lambda *a: (2400, 100), key_press=keys.append)
    monkeypatch.setitem(sys.modules, "module.automation", SimpleNamespace(auto=auto))
    slots = {0, 4} if duo else {1}
    module = SimpleNamespace(
        _find_selected_badges=lambda scale: list(slots),
        _map_selected_matches_to_slots=lambda *a: slots,
        read_battle_sinner_counts=lambda scale: (len(slots), 12),
        team_formation=lambda *a, **kw: pytest.fail("unexpected redeployment"))
    monkeypatch.setitem(sys.modules, "tasks.teams.team_formation", module)
    monkeypatch.setattr(battle, "deployment_portraits", lambda shot: {})
    monkeypatch.setattr(trial, "time", SimpleNamespace(sleep=lambda s: None, monotonic=lambda: 1.))
    monkeypatch.setattr(battle, "_safe_color_screenshot", lambda retries: image)
    monkeypatch.setattr(battle, "_long_press_portrait", lambda *a: None)
    monkeypatch.setattr(battle, "_is_ego_wheel_open", lambda *a: (False, ""))
    monkeypatch.setattr(battle, "_default_ocr_text", lambda patch: "0/8 ENEMY TURN 1")
    monkeypatch.setattr(battle, "_read_turn_digits", lambda patch: "2" if state == "changed" else "1")
    ctrl = trial.HollowFarm(lambda img: [], lambda a, *args: notes.append(a), lambda *a: None)
    if state == "unprepared":
        ctrl.floor, ctrl.ego = 1, HOLLOW
    else:
        ctrl.prepare(5, dict(direction="M", available={"M": "boss"}, enter_clicked=True, path=["boss"]) if duo else None)
    ctrl.start_battle()
    if state == "reentry":
        ctrl.start_battle()
    budget = BattleTimeBudget(0)
    if state == "restart":
        budget.restarts = 1
    elif state == "handover":
        budget._handover_retry = (1, 1, 9)
    elif state == "prior":
        budget.recent_markers.append((1, 1, 1))
    elif state == "later":
        budget.observe("1/1", "2", 1.0)
    prior = budget.evidence(1.0)
    accepted = state in ("prepared", "duo")
    assert ctrl.play_turn(budget) is accepted
    assert not ctrl.play_turn(budget)
    assert keys == (["p", "enter"] if accepted else [])
    assert ("opening_turn_only" in notes) is accepted
    assert "hold_attempt" not in notes
    assert prior == budget.evidence(1.0)


def test_solo_second_action_is_not_a_two_person_opening():
    from module.expert import extreme_battle as eb

    board = _opening_frame(2)
    board[1364:1405, 1288-67:1288-40] = 38
    assert eb._fielded_layout(board) == [True, False]
    assert eb._compact_lit_gear(board, 1.) == (1458, 1121)
    assert eb._compact_lit_gear(board, 1., opening_slots=2) is None
    for x1, y1, x2, y2 in [(1425, 1090, 1491, 1152), (1583, 1060, 1685, 1118),
                           (1583, 1142, 1685, 1198), (1386, 1240, 1400, 1404)]:
        hidden = board.copy()
        hidden[y1:y2, x1:x2] = 0
        assert eb._compact_lit_gear(hidden, 1.) is None
    board[1364:1405, 1288-67:1288-40] = 170
    board[1364:1405, 1125-67:1125-40] = 38
    assert eb._compact_lit_gear(board, 1.) is None
