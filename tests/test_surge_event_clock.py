"""The retained six-person boss at 1/1 T2 can return from an event at 1/1 T3."""

from types import SimpleNamespace

import pytest

from scripts.ops import mirror_endurance as endurance
from scripts.ops import run_mirror_cycle as cycle


def fight_pair(monkeypatch, tmp_path, case="ok", *, game=None, proof=None):
    clock = [1000.0]
    monkeypatch.setattr(cycle, "time", SimpleNamespace(time=lambda: clock[0]))
    beat = cycle.ProgressHeartbeat(tmp_path / "trace.json", now=clock[0])
    title = "循环呼吸"
    name = "run_20261231_143802"
    boss = dict(path=["boss"], enter_clicked=True, map_alive=12)
    row = dict(
        floor=9,
        pack_exit=dict(title=title, left_screen=True),
        last_pack=dict(candidate=title, refresh=False),
        last_route=boss,
    )
    last = dict(
        floor=9,
        elapsed_sec=142.96,
        last_wave_turn=[1, 1, 2],
        verified_advances=1,
        attempt_advances=1,
        battle_restarts=0,
        last_restart_from=None,
        last_advance_age_sec=65.06,
        hard_limit_remaining_sec=1657.0,
        deadline_kind="stage_timeout",
        deadline_reached=True,
        stalled=True,
        exit_scene=None,
    )
    saved = game or dict(
        mode="endless_15f",
        team=3,
        formation_number=3,
        gift_systems=["charge", "tremor"],
        entry_starlight=1278,
        starlight_preset="full_3",
        modules_before=35,
        max_floor=9,
        outcome="stuck_battle_timeout",
        noir_six=dict(state="verified", floor=9, selected=[1, 3, 4, 6, 8, 9]),
        floor_decisions=[row],
        battle_events=[last],
    )
    info = proof or dict(
        source=name,
        mode="endless_15f",
        team=3,
        entry_starlight=1278,
        preset="full_3",
        modules_before=35,
        floor=9,
        attempt=1,
        confirmed_pack=title,
        resumed_scene="battle",
        surge_turn=True,
        confirmed_at=997,
        last_scene="extreme_battle",
        last_wave_turn=[1, 1, 2],
        verified_hud=["WAVE 1/1", 2],
    )
    if case == "missing":
        info.pop("surge_turn")
    if case == "replaced":
        boss["path"] = ["shop"]
    if case == "unpaid":
        boss["enter_clicked"] = False
    if case == "pack":
        row["pack_exit"]["title"] = "地震"
    advisor = SimpleNamespace(confirmed_pack=(9, title), decision_ledger=SimpleNamespace(floors={}))
    mir = SimpleNamespace(
        floor=9, hard_mode=True, endless_mode=True, expert_advisor=advisor, progress_heartbeat=beat, battle_total_time=0
    )
    events = []

    def fight():
        budget = mir._battle_budget
        if not events:
            budget.observe("1/1", "2", clock[0] + 5, visible=6)
            clock[0] += 91.14
            mir.battle_total_time += 87.19
            if case == "finish":
                budget.exit_scene = "mirror_map"
        else:
            budget.observe(
                "1/2" if case == "other_wave" else "1/1",
                {"repeat": "2", "reset": "1", "jump": "4"}.get(case, "3"),
                clock[0] + 2,
                visible=6,
            )
            clock[0] += 39.87
            mir.battle_total_time += 39.84
            budget.exit_scene = "reward_card"

    mir._fight = fight
    node = endurance.resumed_boss_node(info, saved, name)
    cycle.watch_battles(mir, events, retry_remaining=1657, resumed_node=node)
    mir._fight()
    beat.mark_progress("extreme_battle", floor=9, now=clock[0])
    clock[0] += 210 if case == "stale" else 12
    if case == "map":
        beat.mark_progress("search_road", floor=9, now=clock[0])
    if case != "no_event":
        beat.mark_progress("event", floor=9, now=clock[0])
    if case == "changed":
        advisor.confirmed_pack = (9, "地震")
    mir._fight()
    return events


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "pack",
        "changed",
        "missing",
        "replaced",
        "unpaid",
        "stale",
        "other_wave",
        "repeat",
        "jump",
        "reset",
        "map",
        "no_event",
        "finish",
    ],
)
def test_one_wave_join_requires_real_boss_event_and_successive_turn(monkeypatch, tmp_path, case):
    left, right = fight_pair(monkeypatch, tmp_path, case)
    assert left["hard_limit_remaining_sec"] == 1565.86
    assert right["hard_limit_remaining_sec"] == (1525.99 if case == "ok" else 1760.13)
    assert endurance.continues_after_event(left, right) is (case == "ok")
    assert right["verified_advances"] == 0 and right["battle_restarts"] == 0


@pytest.mark.parametrize("case", ["unbound", "bound", "last_wave", "wrong_total", "repeat", "jump", "exited"])
def test_single_wave_is_opt_in_and_cannot_link_a_final_multi_wave(case):
    old = cycle.BattleTimeBudget(1000)
    wave = "2/2" if case == "last_wave" else "1/1"
    old.observe(wave, "2", 1001)
    if case == "exited":
        old.exit_scene = "reward_card"
    new = cycle.BattleTimeBudget(1110)
    new.expect_event_return(old, 1100, single_wave=case != "unbound")
    new.observe("1/2" if case == "wrong_total" else wave, {"repeat": "2", "jump": "4"}.get(case, "3"), 1112)
    assert (new.started == 1010) == (case == "bound")
    assert not new.advances
