"""Join an unfinished boss across an event only with two adjacent HUD turns."""

from types import SimpleNamespace

import pytest

from scripts.ops import run_mirror_cycle as cycle


def _fight(monkeypatch, tmp_path, case="ok", *, floor=13):
    clock = [1000.0]
    monkeypatch.setattr(cycle, "time", SimpleNamespace(time=lambda: clock[0]))
    beat = cycle.ProgressHeartbeat(tmp_path / "progress.json", now=clock[0])
    route = dict(path=["boss"], enter_clicked=True)
    profile = dict(
        pack_exit=dict(title="永劫的锁", left_screen=True),
        packs=[dict(candidate="永劫的锁", refresh=False)],
        routes=[route],
    )
    ledger = SimpleNamespace(floors={floor: profile})
    advisor = SimpleNamespace(decision_ledger=ledger)
    mir = SimpleNamespace(
        floor=floor,
        hard_mode=True,
        endless_mode=case != "farm",
        expert_advisor=advisor,
        progress_heartbeat=beat,
        battle_total_time=0,
        _save_forensic_screenshot=lambda: None,
    )
    entries = []
    events = []

    def fight():
        task = mir._battle_budget
        entries.append(task)
        if len(entries) == 1:
            task.observe("1/3", "4", 1010, visible=7)
            task.observe("1/3", "5", 1260, visible=7)
            if case == "jump":
                task.observe("1/3", "25", 1262)
            if case == "defeat":
                task.defeat_confirmed = True
            if case == "exit":
                task.exit_scene = "mirror_map"
            if case == "retry":
                task.expect_retry()
            if case == "stalled":
                mir._last_battle_stalled = True
            beat.record_turn_progress(
                "extreme_battle", floor=floor, turn=5, now=1263, action="observed wave=1/3 game_turn=5"
            )
            clock[0] += 333
            mir.battle_total_time += 329
            return
        mir._last_battle_stalled = False
        if len(entries) == 2:
            if case == "blind":
                task.observe("", "6", clock[0] + 1)
            wave = {"total": "1/4", "other_wave": "3/3", "next": "2/3"}.get(case, "1/3")
            number = {"unchanged": "5", "gap": "7", "reset": "1"}.get(case, "6")
            task.observe(wave, number, clock[0] + 2, visible=7)
            if case == "unchanged":
                task.observe(wave, "6", clock[0] + 3, visible=7)
            beat.record_turn_progress("extreme_battle", floor=mir.floor, turn=1, now=clock[0] + 3)
            clock[0] += 66
            mir.battle_total_time += 62
        else:
            task.observe("1/3", "7", clock[0] + 1, visible=7)
            clock[0] += 75
            mir.battle_total_time += 75

    def between():
        beat.mark_progress("extreme_battle", floor=mir.floor, now=clock[0], duration_sec=330)
        clock[0] += 4
        if case == "extra":
            beat.mark_progress("search_road", floor=floor, now=clock[0])
        if case == "changed":
            profile["routes"].append(dict(route))
        if case == "pack":
            profile["pack_exit"]["title"] = "其他"
        if case == "shop":
            route["path"] = ["shop"]
        if case == "unclicked":
            route["enter_clicked"] = False
        if case == "late":
            clock[0] += 205
        if case != "direct":
            beat.mark_progress("shop" if case == "different" else "event", floor=mir.floor, now=clock[0])
        if case == "floor":
            mir.floor = floor + 1
        if case == "event_floor":
            beat.transitions[-1]["floor"] = floor + 1
        beat.touch("extreme_battle", floor=mir.floor, now=clock[0])

    mir._fight = fight
    cycle.watch_battles(mir, events)
    mir._fight()
    between()
    mir._fight()
    return mir, events, entries, between


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "next",
        "different",
        "direct",
        "extra",
        "exit",
        "defeat",
        "stalled",
        "retry",
        "jump",
        "total",
        "gap",
        "other_wave",
        "unchanged",
        "reset",
        "floor",
        "event_floor",
        "pack",
        "changed",
        "shop",
        "unclicked",
        "farm",
        "late",
        "blind",
    ],
)
def test_event_only_spends_prior_clock_for_immediately_continuing_boss(monkeypatch, tmp_path, case):
    mir, events, entries, _ = _fight(monkeypatch, tmp_path, case)
    ok = case in ("ok", "next")
    before, after = events
    assert before["hard_limit_remaining_sec"] == 1467
    assert after["hard_limit_remaining_sec"] == (1401 if ok else 1734)
    assert after["battle_restarts"] == 0 and after["verified_advances"] == int(case == "unchanged")
    assert after.get("after_battle_event") == ([1, 3, 5] if ok else None)
    assert mir.battle_total_time == 391
    assert entries[0] is not entries[1]
    if ok:
        assert [r["first_turn"] for r in after["wave_rosters"]] == [6]
        assert entries[-1].started == 1004
        with pytest.raises(cycle.BattleDeadlineReached):
            entries[-1].check(1337, 1800, 2804)


def test_two_events_cannot_reset_the_budget_or_share_casualties(monkeypatch, tmp_path):
    mir, events, entries, between = _fight(monkeypatch, tmp_path)
    between()
    mir._fight()
    assert events[2]["after_battle_event"] == [1, 3, 6]
    assert [e["hard_limit_remaining_sec"] for e in events] == [1467, 1401, 1326]
    assert mir.battle_total_time == 466 and len(entries) == 3
    assert events[2]["verified_advances"] == 0 and not events[2].get("last_restart_from")
    assert [r["first_turn"] for r in events[2]["wave_rosters"]] == [7]


@pytest.mark.parametrize(
    "response", ["left", "blocked", "unclear", "old", "mask", "next", "different_attempt", "stale", "twice"]
)
def test_reassignment_is_not_another_turn_or_a_second_heal(response):
    from module.expert.battle_telemetry import BattleObservations, summarize_clashes
    from scripts.ops.mirror_report import analyze

    rows = []
    obs = BattleObservations(rows, None)
    row = obs.start((1, 3, 5), 0, [dict(cx=1100.0, verdict="绝对劣势")], [{}], {})
    obs.support(1100.0, dict(target_x=555, confirmed=True, selected_title="液囊"), True)
    obs.finish(row, dict(submit_key_attempted=True, support_badge=True), response == "old", [])
    log = dict(retry_assignment=True, wave="1/3", game_turn="5", submit_key_attempted=response != "blocked")
    if response == "mask":
        log["wave"] = ""
    if response == "next":
        log["game_turn"] = "6"
    if response == "stale":
        log["retry_assignment"] = False
    if response == "twice":
        obs.reassigned(0, log, False)
    obs.reassigned(int(response == "different_attempt"), log, response in ("left", "twice"))
    data = dict(floor=13, clash_observations=rows)
    tally = summarize_clashes([data])
    assert tally["boards"] == tally["slots"] == tally["hopeless"] == tally["support_loaded"] == 1
    assert tally["support_departed"] == int(response == "old")
    assert (row["key"], row["departed"]) == (True, response == "old")
    if response in ("old", "mask", "next", "different_attempt", "stale"):
        assert "reassignments" not in row and not tally.get("reassigned")
        return
    assert tally["reassigned"] == 1 + int(response == "twice")
    assert tally["reassigned_keys"] == tally["reassigned"] - int(response == "blocked")
    assert tally["reassigned_departed"] == int(response in ("left", "twice"))
    report = analyze(dict(mode="endless_15f", team=3, battle_events=[data]), [])
    assert any("重新指派" in note for note in report["review"])


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "changed_origin",
        "next_hud",
        "duplicate_scene",
        "prior_unverified",
        "other_floor",
        "no_event",
        "first_marker",
        "reset",
        "exit",
        "stale",
        "wrong_order",
        "corrupt",
        "count",
    ],
)
def test_event_clock_late_cutoff_is_only_for_one_verified_fight(monkeypatch, tmp_path, fault):
    from scripts.ops.mirror_endurance import boss_cutoff_budget
    from scripts.ops.mirror_report import analyze

    mir, events, entries, between = _fight(monkeypatch, tmp_path, floor=14)
    before, after = events
    after.update(
        elapsed_sec=130.0,
        hard_limit_remaining_sec=1337.0,
        last_wave_turn=[2, 3, 8],
        verified_advances=2,
        last_advance_age_sec=10,
        attempt_advances=2,
        interrupted_by="cycle_timeout",
        recent_wave_turns=[[1, 3, 6], [1, 3, 7], [2, 3, 8]],
    )
    row = dict(
        floor=14,
        last_pack=dict(candidate="永劫的锁", refresh=False),
        pack_exit=dict(title="永劫的锁", left_screen=True),
        last_route=dict(enter_clicked=True, path=["boss"]),
        fallbacks=0,
        shops=[],
    )
    summary = dict(
        team=3,
        formation_number=3,
        entry_starlight=1116,
        modules_before=50,
        modules_after=None,
        mode="endless_15f",
        gift_systems=["charge", "tremor"],
        max_floor=14,
        start_floor=0,
        starlight_preset="full_3",
        battle_events=events,
        floor_decisions=[row],
        outcome="timeout",
    )
    if fault == "next_hud":
        after["recent_wave_turns"][0] = [2, 3, 6]
    if fault == "duplicate_scene":
        after["recent_wave_turns"] = []
    if fault == "prior_unverified":
        before["recent_wave_turns"].append([1, 3, 9])
    if fault == "changed_origin":
        after["after_battle_event"] = [1, 3, 4]
    if fault == "other_floor":
        before["floor"] = 13
    if fault == "no_event":
        after.pop("after_battle_event")
    if fault == "first_marker":
        after["event_first_turn"] = [1, 3, 7]
    if fault == "reset":
        after["hard_limit_remaining_sec"] = 1670.0
    if fault == "exit":
        before["exit_scene"] = "mirror_map"
    if fault == "stale":
        before["deadline_reached"] = True
    if fault == "wrong_order":
        before["last_wave_turn"] = [2, 3, 5]
    if fault == "corrupt":
        before["elapsed_sec"] = 1800
    if fault == "count":
        before["battle_restarts"] = 1
    assert boss_cutoff_budget(summary) == (1337 if fault == "ok" else None)
    report = analyze(summary, [row])
    assert report["battle_samples"] == 2
    if fault == "ok":
        assert report["event_continuations"] == 1
        assert any("战中事件" in msg for msg in report["review"])
    else:
        assert not report.get("event_continuations")


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "map",
        "changed",
        "different",
        "displaced",
        "wrong_pack",
        "skipped",
        "stale",
        "replaced",
        "no_route",
        "other_source",
        "no_enter",
        "no_ledger",
        "wrong_floor",
        "inactive",
        "late",
        "gap",
    ],
)
def test_resumed_calendar_retains_time_over_two_event_dispatches(monkeypatch, tmp_path, case):
    from scripts.ops import mirror_endurance as endurance

    clock = [1000.0]
    monkeypatch.setattr(cycle, "time", SimpleNamespace(time=lambda: clock[0]))
    title = "身负重担者们"
    route = dict(path=["boss"], enter_clicked=True, map_alive=12)
    row = dict(
        floor=15,
        last_route=route,
        pack_exit=dict(title=title, left_screen=True),
        last_pack=dict(candidate=title, refresh=False),
    )
    source = "run_20261230_095201"
    receipt = dict(
        mode="endless_15f",
        team=3,
        preset="full_3",
        floor=15,
        resumed_scene="battle",
        confirmed_at=990,
        source=source,
        confirmed_pack=title,
        entry_starlight=1171,
        modules_before=62,
        calendar_six=True,
    )
    summary = dict(
        mode="endless_15f",
        team=3,
        starlight_preset="full_3",
        max_floor=15,
        entry_starlight=1171,
        modules_before=62,
        floor_decisions=[row],
    )
    if case == "wrong_pack":
        row["last_pack"]["candidate"] = "其他"
    if case == "no_route":
        row.pop("last_route")
    if case == "no_enter":
        route["enter_clicked"] = False
    if case == "inactive":
        receipt["resumed_scene"] = "mirror_map"
    if case == "other_source":
        source = "run_20261230_084838"
    if case == "wrong_floor":
        summary["max_floor"] = 14
    beat = cycle.ProgressHeartbeat(tmp_path / "beat.json", now=clock[0])
    advisor = SimpleNamespace(confirmed_pack=(15, title), decision_ledger=SimpleNamespace(floors={}))
    if case == "no_ledger":
        advisor.decision_ledger = None
    mir = SimpleNamespace(
        floor=15,
        hard_mode=True,
        endless_mode=True,
        expert_advisor=advisor,
        progress_heartbeat=beat,
        battle_total_time=0,
    )
    events = []

    def fight():
        budget = mir._battle_budget
        if not events:
            for n in range(1, 7):
                budget.observe("1/3", str(n), clock[0] + n * 60, visible=6)
            clock[0] += 484.85
            mir.battle_total_time += 480.8
        else:
            budget.observe("1/3", "8" if case == "gap" else "7", clock[0] + 1, visible=6)
            clock[0] += 60
            mir.battle_total_time += 56

    mir._fight = fight
    node = endurance.resumed_boss_node(receipt, summary, source)
    cycle.watch_battles(mir, events, retry_remaining=1443.34, resumed_node=node)
    mir._fight()
    beat.mark_progress("extreme_battle", floor=15, now=clock[0])
    clock[0] += 92
    beat.mark_progress("event", floor=15, now=clock[0])
    if case == "map":
        beat.mark_progress("search_road", floor=15, now=clock[0])
    clock[0] += 100 if case == "late" else 30
    beat.mark_progress("event", floor=14 if case == "different" else 15, now=clock[0])
    if case == "skipped":
        beat.transitions[-1]["seq"] += 1
    if case == "stale":
        beat.transitions.popleft()
    if case == "displaced":
        advisor.confirmed_pack = (15, "其他")
    if case == "changed":
        advisor.decision_ledger.floors[15] = dict(
            routes=[dict(route)], packs=[row["last_pack"]], pack_exit=row["pack_exit"]
        )
    if case == "replaced":
        advisor.decision_ledger.floors[15] = dict(shops=[{}])
    beat.touch("extreme_battle", floor=15, now=clock[0])
    mir._fight()
    assert events[0]["hard_limit_remaining_sec"] == 958.49
    assert events[1]["hard_limit_remaining_sec"] == (898.49 if case == "ok" else 1740)
    assert endurance.continues_after_event(*events) is (case == "ok")
    assert events[1].get("after_battle_event") == ([1, 3, 6] if case == "ok" else None)
    assert not events[1]["battle_restarts"] and events[1]["verified_advances"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "no_exit",
        "wrong_key",
        "retry",
        "duplicate",
        "identified",
        "no_hint",
        "wave",
        "different_total",
        "skip",
        "no_slots",
        "different_amount",
        "unknown_marker",
    ],
)
def test_single_unreadable_submission_after_event_debits_time_but_never_proves_a_turn(fault):
    from module.expert.progress_watchdog import BattleTimeBudget
    from scripts.ops.mirror_endurance import continues_after_event

    original = BattleTimeBudget(1000)
    original.observe("1/3", "5", 1350)
    fresh = BattleTimeBudget(1520)
    if fault != "no_hint":
        fresh.expect_event_return(original, 1400)
    row = dict(marker=None, attempt=0, slots=7, key=True, departed=True)
    if fault == "no_exit":
        row["departed"] = False
    if fault == "wrong_key":
        row["key"] = False
    if fault == "retry":
        row["reassignments"] = [dict(key=True, departed=True)]
    if fault == "identified":
        row["marker"] = [1, 3, 6]
    if fault == "unknown_marker":
        row.pop("marker")
    if fault == "no_slots":
        row["slots"] = 0
    fresh.clash_observations.append(row)
    if fault == "duplicate":
        fresh.clash_observations.append(dict(row))
    wave = "2/3" if fault == "wave" else "1/4" if fault == "different_total" else "1/3"
    fresh.observe(wave, "8" if fault == "skip" else "7", 1600)
    ok = fault in {"ok", "different_amount"}
    assert fresh.advances == 0 and fresh.last_advance == 0 and fresh.restarts == 0
    assert fresh.started == (1120 if ok else 1520)
    assert len(fresh.recent_markers) == 1 and fresh.recent_markers[0][2] != 6
    assert fresh.evidence(1600).get("unreadable_event_submit", False) is ok

    def report(b, t, used):
        return dict(
            floor=14,
            **b.evidence(t),
            elapsed_sec=used,
            recent_wave_turns=b.recent_markers,
            clash_observations=b.clash_observations,
            deadline_reached=False,
            stalled=False,
        )

    left, right = report(original, 1400, 396), report(fresh, 1600, 76)
    if fault == "different_amount":
        right["hard_limit_remaining_sec"] = 1750
    assert continues_after_event(left, right) is (fault == "ok")
    if ok:
        fresh.observe(wave, "8", 1640)
        assert fresh.started == 1120 and fresh.advances == 1
        right.pop("unreadable_event_submit")
        assert not continues_after_event(left, right)


@pytest.mark.parametrize("case", [
    "ok", "unreadable", "no_receipt", "wrong_balance", "wrong_entry", "wrong_team", "no_source",
    "no_route", "stale_route", "extra_route", "new_pack", "shop", "map_transition", "floor",
    "no_enter", "no_search", "lost_title", "different_alive", "turn_gap", "already_completed",
])
def test_verified_f14_map_reentry_starts_fresh_then_charges_both_events(monkeypatch, tmp_path, case):
    from scripts.ops import mirror_endurance as endurance

    clock = [1000.0]
    monkeypatch.setattr(cycle, "time", SimpleNamespace(time=lambda: clock[0]))
    title = "永劫的锁"
    src = "run_20261230_203044"
    original = dict(path=["boss"], enter_clicked=case != "no_enter", map_alive=12)
    old = dict(floor=14, last_route=original, last_pack=dict(candidate=title, refresh=False),
               pack_exit=dict(title=title, left_screen=True), shops=[dict(exit=970, returned=True)])
    shared = dict(team=3, mode="endless_15f", entry_starlight=1253, modules_before=52)
    saved = dict(**shared, starlight_preset="full_3", max_floor=14, floor_decisions=[old],
                 last_map_starlight=521, outcome="timeout", opening_cost=930)
    receipt = dict(**shared, floor=14, source=src, confirmed_at=990, confirmed_pack=title,
                   preset="full_3", boss_map=True, cycle_playback=True, resumed_scene="mirror_map",
                   attempt=1, landing_modules=52, map_coins=970, map_starlight=521)
    if case == "no_receipt":
        receipt.pop("boss_map")
    if case == "wrong_balance":
        receipt["map_coins"] += 1
    if case == "wrong_entry":
        receipt["entry_starlight"] += 1
    if case == "wrong_team":
        receipt["team"] = 2
    if case == "already_completed":
        saved["modules_after"] = 47
    beat = cycle.ProgressHeartbeat(tmp_path / "beat.json", now=clock[0])
    beat.mark_progress("start", floor=14, now=clock[0])
    if case != "no_search":
        beat.mark_progress("search_road", floor=14, now=clock[0])
    route = dict(direction=None, map_alive=12 if case != "different_alive" else 11)
    row = dict(floor=14, routes=[route] if case != "no_route" else [], shops=[], packs=[])
    advisor = SimpleNamespace(confirmed_pack=(14, title), decision_ledger=SimpleNamespace(floors={14: row}))
    mir = SimpleNamespace(floor=14, hard_mode=True, endless_mode=True, expert_advisor=advisor,
                          progress_heartbeat=beat, battle_total_time=0)
    events = []

    def fight():
        budget = mir._battle_budget
        if case == "unreadable" and len(events) == 1:
            budget.clash_observations.append(dict(marker=None, attempt=0, slots=7, key=True, departed=True))
        turns = [[1, 2, 3, 4], [6] if case in ("unreadable", "turn_gap") else [5, 6], [7, 8]]
        for t in turns[len(events)]:
            budget.observe("1/3", str(t), clock[0] + t)
        seconds = [329.36, 163.4, 571.18][len(events)]
        clock[0] += seconds
        mir.battle_total_time += seconds

    mir._fight = fight
    binding = endurance.resumed_boss_node(receipt, saved, src if case != "no_source" else None)
    cycle.watch_battles(mir, events, resumed_node=binding)
    mir._fight()
    if case == "stale_route":
        row["routes"] = [dict(route)]
    if case == "extra_route":
        row["routes"].append(dict(route))
    if case == "new_pack":
        row["packs"].append({})
    if case == "shop":
        row["shops"].append({})
    if case == "lost_title":
        advisor.confirmed_pack = (14, "其他")
    for delay in (11, 40):
        beat.mark_progress("extreme_battle", floor=14, now=clock[0])
        if case == "map_transition":
            beat.mark_progress("search_road", floor=14, now=clock[0])
        clock[0] += delay
        beat.mark_progress("event", floor=13 if case == "floor" else 14, now=clock[0])
        mir._fight()

    ok = case in ("ok", "unreadable")
    assert [row["hard_limit_remaining_sec"] for row in events] == (
        [1470.64, 1307.24, 736.06] if ok else [1470.64, 1636.6, 1228.82])
    for a, b in zip(events, events[1:]):
        assert endurance.continues_after_event(a, b) is ok
    assert events[1]["verified_advances"] == (0 if case in ("unreadable", "turn_gap") else 1)
    assert all("enter_clicked" not in r for r in row["routes"])
