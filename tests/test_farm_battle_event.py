"""Farm boss checks can dispatch twice. Count only time actually spent fighting."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from PIL import Image

from scripts.ops import mirror_endurance as end
from scripts.ops import run_mirror_cycle as cycle
from tasks.event.event_handling import EventHandling as Events


@pytest.mark.parametrize(
    "case",
    ["ok", "changed", "other", "panel", "extra", "same", "reverse", "weak", "hidden", "bad_title", "moved", "story"],
)
def test_moth_requires_two_complete_matching_intro_frames(monkeypatch, case):
    from module.ocr import ocr

    f = np.zeros((1440, 2560), np.uint8)
    f[338:378, 1532:2242] = 80 if case == "hidden" else 180
    if case == "panel":
        f[611:807, 1600:2150] = 120
    labels = ["暴怒有利" if case == "other" else "暴怒不利", "让哪位罪人触碰黑影？"]
    if case == "extra":
        labels.insert(0, "确认")
    boxes = np.array([[[379, 71], [560, 71], [560, 115], [379, 115]], [[240, 161], [605, 161], [605, 202], [240, 202]]])
    story = [
        "在那形如火焰的飞蛾中心，一道黑影缠绕其中。",
        "它的形态模糊且变幻莫测...但隐隐约约能知道，那黑影就是蛾的核",
        "如果能将其剥离，或许可以暂时熄灭火焰。",
    ]
    if case == "story":
        story[1] = "其他剧情"

    def read(area):
        w = area.shape[1]
        if w == 860:
            return NS(txts=labels, scores=[0.99] * len(labels), boxes=boxes + (31 if case == "moved" else 0))
        if w == 1184:
            return NS(txts=story, scores=[0.99, 0.86 if case == "weak" else 0.937, 0.99])
        return NS(
            txts=[{88: "REC", 250: "暴怒不利", 550: "确认" if case == "bad_title" else labels[-1]}[w]], scores=[0.99]
        )

    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(Events, "event_timer_region", staticmethod(lambda im: np.zeros((80, 160))))
    times = iter((1513, {"same": 1513, "reverse": 1500}.get(case, 1531)))
    monkeypatch.setattr(Events, "intro_clock", staticmethod(lambda im: next(times)))
    one = Events.check_question(Image.fromarray(f))
    if case == "changed":
        story[0] = "已离开页面"
    two = Events.check_question(Image.fromarray(f))
    if case in ("ok", "same", "reverse"):
        assert one == ("让哪位罪人触碰黑影？", "暴怒不利", 1513)
        assert Events.question_advanced(one, two) == (case == "ok")
    else:
        assert two is None


def replay(clock, beat, saved, info, case="ok"):
    origin = info["source"]
    route = dict(path=["boss"], enter_clicked=True, map_alive=12)
    advisor = NS(confirmed_pack=(5, "教材"), decision_ledger=NS(floors={}))
    m = NS(
        floor=5,
        hard_mode=True,
        endless_mode=case == "endless",
        shop=NS(farm_hard=True),
        expert_advisor=advisor,
        progress_heartbeat=beat,
        battle_total_time=0.0,
    )
    if case == "fresh":
        advisor.decision_ledger.floors[5] = dict(
            floor=5,
            packs=[dict(refresh=False, candidate="教材")],
            routes=[route],
            pack_exit=dict(title="教材", left_screen=True),
        )
    events = []

    def fight():
        b = m._battle_budget
        if not events:
            b.observe("1/2", "4", clock[0] + 2, visible=7)
            clock[0] += 100.13
            m.battle_total_time += 96.0
        else:
            b.observe("1/2", "4" if case == "same" else "5", clock[0] + 2, visible=7)
            b.observe("2/2", "7", clock[0] + 70, visible=7)
            clock[0] += 566.15
            m.battle_total_time += 562.21

    m._fight = fight
    node = end.resumed_boss_node(info, saved, origin)
    if case == "fresh":
        node = None
    cycle.watch_battles(m, events, retry_remaining=1450.42 if case == "fresh" else 1404.59, resumed_node=node)
    m._fight()
    beat.mark_progress("battle", floor=5, now=clock[0], duration_sec=100.13)
    clock[0] += 217.09
    beat.mark_progress(
        "search_road" if case == "map" else "event",
        floor=5,
        now=clock[0],
        duration_sec={"missing": None, "overlap": 245.0}.get(case, 212.985),
    )
    clock[0] += 11.38
    beat.mark_progress("event", floor=5, now=clock[0], duration_sec=7.715)
    if case == "changed":
        advisor.confirmed_pack = (5, "地震")
    if case == "stale":
        clock[0] += 200
    m._fight()
    return events


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "same",
        "changed",
        "map",
        "missing",
        "overlap",
        "stale",
        "endless",
        "paid",
        "fresh",
        "pack",
        "floor",
        "bad_advance",
    ],
)
def test_farm_event_only_debits_previously_used_time(monkeypatch, tmp_path, case):
    clock = [1000.0]
    monkeypatch.setattr(cycle, "time", NS(time=lambda: clock[0]))
    beat = cycle.ProgressHeartbeat(tmp_path / "trace.json", now=clock[0])
    common = dict(mode="farm_hard", team=2, entry_starlight=765, modules_before=33)
    last = dict(
        floor=5,
        elapsed_sec=395.36,
        last_wave_turn=[1, 2, 4],
        verified_advances=3,
        attempt_advances=3,
        battle_restarts=0,
        last_restart_from=None,
        last_advance_age_sec=180.2,
        hard_limit_remaining_sec=1404.59,
        deadline_kind="progress_window",
        deadline_reached=True,
        stalled=True,
    )
    row = dict(
        floor=5,
        last_route=dict(path=["boss"], enter_clicked=True, map_alive=12),
        last_pack=dict(refresh=False, candidate="教材"),
        pack_exit=dict(title="教材", left_screen=True),
    )
    saved = dict(
        common,
        outcome="stuck_battle_timeout",
        starlight_preset="value",
        farm_policy="dual-v4",
        gift_systems=["bleed", "charge"],
        formation_number=2,
        max_floor=5,
        floor_decisions=[row],
        battle_events=[last],
    )
    info = dict(
        common,
        source="farm_20261231_212513",
        floor=5,
        preset="value",
        resumed_scene="battle",
        attempt=1,
        last_scene="battle",
        last_wave_turn=[1, 2, 4],
        verified_hud=["WAVE 1/2", 4],
        confirmed_at=980,
    )
    if case == "paid":
        saved["modules_after"] = 28
    if case == "pack":
        row["pack_exit"]["title"] = "地震"
    if case == "floor":
        saved["max_floor"] = 4
    if case == "bad_advance":
        last["attempt_advances"] = 1
    before, after = replay(clock, beat, saved, info, case)
    good = case in ("ok", "fresh")
    assert after["hard_limit_remaining_sec"] == pytest.approx(
        before["hard_limit_remaining_sec"] - 566.15 if good else 1233.85
    )
    assert end.continues_after_event(before, after) == good
    assert after["verified_advances"] == 1
