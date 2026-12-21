"""Replayed advisor-only recovery never grants gameplay or financial permissions."""
import os

import pytest

from module.expert.mirror_advisor import MirrorExpertAdvisor
from scripts.ops import mirror_recovery as recovery
from scripts.ops import trial_history as history
from scripts.ops.mirror_state import write_json


def test_failed_write_retries_without_another_purchase(monkeypatch, tmp_path):
    adv = MirrorExpertAdvisor(memory_path=tmp_path / "memory.json")
    saved = dict(trial_ledger=dict(adv.trial_ledger), owned_gifts=[], outcome="running")
    adv.trial_ledger["base_power"] = 2
    attempts = []

    def write(path, data):
        attempts.append(data.copy())
        if len(attempts) == 1:
            raise OSError("interrupted")

    monkeypatch.setattr(recovery, "write_json", write)
    for _ in range(3):
        recovery.save_advisor_changes(adv, saved, tmp_path)
    assert len(attempts) == 2 and saved["trial_ledger"]["base_power"] == 2


@pytest.mark.parametrize("team", [2, 3])
@pytest.mark.parametrize("case", ["same", "wrong_team", "stale", "settled", "pack", "stars", "coins", "floor",
                                  "different_shelf", "bad_stat", "already_restored", "fresh", "duplicate", "missing"])
def test_scoring_history_needs_unbroken_chain_and_adjacent_landing(tmp_path, monkeypatch, case, team):
    advisor = MirrorExpertAdvisor(memory_path=tmp_path / "memory.json")
    empty = dict(advisor.trial_ledger)
    root = tmp_path / "mirror_loop"

    def run(n, start, end, outcome, **fields):
        path = root / f"run_20261218_0100{n:02d}"
        summary = dict(mode="endless_15f", team=2, starlight_preset="full_3", gift_systems=["bleed", "charge"],
                       start_floor=start, max_floor=end, opening_cost=0, outcome=outcome, modules_after=None, starlight_after=None,
                       interrupted_at=100 * n, trial_ledger=empty, owned_gifts=[])
        if team == 3:
            summary.update(team=3, formation_number=3, gift_systems=["charge", "tremor"])
        summary.update(fields)
        write_json(path / "cycle_summary.json", summary)
        write_json(path / "last_progress.json", dict(floor=end, started_at=100*n-40, last_progress_at=100*n-3))
        (path / "resume_before.png").touch()
        os.utime(path / "resume_before.png", (100*n-41,)*2)
        return path

    a = run(1, 0, 6, recovery.FUSION_STOP, trial_ledger=dict(empty, offense_level=7))
    gifts = ["强压的重担", "追忆吊坠"]
    shop = dict(entry=1400, returned=False, exit=None,
                debits=[dict(kind="purchase", before=1400-i*50, cost=50, after=1350-i*50, gift=g)
                        for i, g in enumerate(gifts)])
    write_json(a / "floor_decisions.json", dict(floors=[dict(floor=6, shops=[shop])]))
    b = run(2, 6, 12, "stuck_battle_timeout", trial_ledger=dict(empty, offense_level=49, base_power=4),
            last_map_starlight=557, floor_decisions=[dict(floor=12, shops=[dict(exit=2119, returned=True)])])
    skipped = run(3, 12, 12, "stuck_battle_timeout", battle_events=[dict(floor=12)])
    out = root / "run_20261218_010004"
    out.mkdir()
    (out / "resume_before.png").touch()
    os.utime(out / "resume_before.png", (355, 355))
    monkeypatch.setattr(history.time, "time", lambda: 357)
    if case in {"wrong_team", "settled", "bad_stat", "already_restored", "stale"}:
        saved = recovery.read_json(b / "cycle_summary.json")
        saved.update({"wrong_team": dict(team=5-team), "settled": dict(modules_after=87),
                      "bad_stat": dict(trial_ledger=dict(empty, base_power=True)),
                      "already_restored": dict(advisor_source=a.name), "stale": dict(interrupted_at=-1)}[case])
        write_json(b / "cycle_summary.json", saved)
    if case == "fresh":
        write_json(skipped / "cycle_summary.json", dict(outcome="running", start_floor=0))
    if case == "duplicate":
        advisor.trial_ledger["base_power"] = 1
    if case == "missing":
        (out / "resume_before.png").unlink()
    monkeypatch.setattr(recovery, "_selected_pack", lambda path, floor: "无尽的死路")

    def item(text, x, y):
        return dict(text=text, cx=x, cy=y, score=1.0)

    def screen(*, image_path, **kwargs):
        s = dict(image_size=[2560, 1440], danger_flags=[], source="offline_image")
        if image_path.parent == b:
            return dict(s, scene="shop", ocr_items=[item("特殊商店", 510, 240), item("1300", 1200, 275),
                        item("已购买", 1250, 465), item("已购买", 1558, 465), item(gifts[0], 1250, 690),
                        item("其他" if case == "different_shelf" else gifts[1], 1558, 690)]), 0
        return dict(s, scene="mirror_map", floor_hint=12, ocr_items=[
            item("558" if case == "stars" else "557", 2070, 94),
            item("2109" if case == "coins" else "2119", 2250, 94),
            item("正在探索第12层", 300, 210), item("其他主题" if case == "pack" else "无尽的死路", 170, 269)]), 0

    monkeypatch.setattr(history, "inspect_screen", screen)
    sources = history.restore_trials(advisor, out, 11 if case == "floor" else 12, team=team)
    assert not advisor.owned_gifts and not (out / "recovery.json").exists()
    if case == "same":
        assert sources == [a.name, b.name] and advisor.trial_ledger["offense_level"] == 56
        assert not history.restore_trials(advisor, out, 12, team=team)
        assert advisor.trial_ledger["base_power"] == 4
    elif case in {"already_restored", "different_shelf"}:
        assert sources == [b.name] and advisor.trial_ledger["offense_level"] == 49
    else:
        assert not sources and advisor.trial_ledger["offense_level"] == 0


@pytest.mark.parametrize("case", ["ok", "wrong_turn", "new_game", "shop", "other_wave", "stale", "modal"])
def test_interrupted_in_place_battle_uses_actual_retry_turn(tmp_path, monkeypatch, case):
    import cv2
    import numpy as np

    from module.expert import extreme_battle

    root = tmp_path / "mirror_loop"
    prior, landing = (root / f"run_20261219_00000{i}" for i in (1, 2))
    write_json(prior / "cycle_summary.json", dict(
        mode="endless_15f", team=2, starlight_preset="full_3", gift_systems=["bleed", "charge"],
        start_floor=12, max_floor=12, outcome="stuck_stale_heartbeat", interrupted_at=300,
        stalled_scene="extreme_battle", trial_ledger={"base_power": 0},
        battle_events=[dict(floor=12, last_wave_turn=[1, 1, 15])],
        floor_decisions=[dict(floor=12, shops=[{}] if case == "shop" else [])]))
    h = dict(scene="extreme_battle", floor=12, started_at=120, last_progress_at=190)
    write_json(prior / "last_progress.json", h)
    write_json(tmp_path / "latest_progress.json", h)
    prior.with_suffix(".log").write_text("[ExtremeBattle F12 T18] cols=7 bad=2 (wave=? game_turn=8)")
    landing.mkdir()
    for path, when in [(prior, 110), (landing, 1600 if case == "stale" else 360)]:
        shot = path / "resume_before.png"
        shot.touch()
        os.utime(shot, (when, when))
    monkeypatch.setattr(history, "inspect_screen", lambda **kw: (
        dict(scene="battle", danger_flags=["modal"] if case == "modal" else []), 0))
    monkeypatch.setattr(recovery, "current_game_start", lambda: 200 if case == "new_game" else 100)
    monkeypatch.setattr(cv2, "imread", lambda _: np.zeros((720, 1280, 3)))
    monkeypatch.setattr(extreme_battle, "_read_wave_turn",
                        lambda *a: ("2/3" if case == "other_wave" else "1/1", "15" if case == "wrong_turn" else "9"))
    assert history._interrupted_map(landing, 12) == (prior if case == "ok" else None)


@pytest.mark.parametrize("case", ["wrapped", "already_correct", "mismatch", "ambiguous", "stale", "gap"])
def test_legacy_correction_only_with_unique_complete_receipt_chain(tmp_path, monkeypatch, case):
    from module.expert import ExpertEngine
    from scripts.ops import trial_replay

    monkeypatch.setattr(trial_replay, "RECORDINGS", tmp_path)
    session = tmp_path / "session_evidence"
    before = dict(base_power=0, defense_level=0, clash_power=0, offense_level=34)
    after = dict(before, clash_power=2, offense_level=39, defense_level=3, boss_hp_pct=60)
    if case == "already_correct":
        after.update(base_power=2, defense_level=5)
    if case == "mismatch":
        after.update(offense_level=38)
    first = "拼点威力+1，基础威力\n+2，攻击等级+2，防御\n等级+2，体力上限"
    options = [first, "拼点威力+1，攻击等级+3，防御等级+3",
               first if case == "ambiguous" else "拼点威力+3", "攻击等级+8"]
    choices = [dict(trial_text="追加的苦难\n"+s) for s in options]
    board = dict(pick_count=2, request=dict(ledger=before, choices=choices), catalog_matches=[dict(boss_hp_pct=30)]*4)
    for i, meta in enumerate((board, dict(request=dict(ledger=after)))):
        path = session / f"0000{i}_mirror_trial_f10.json"
        write_json(path, dict(metadata=meta))
        os.utime(path, (100+i,)*2)
    snapshot = dict(after, offense_level=41) if case == "gap" else after
    actual = trial_replay.reconcile_wrapped(ExpertEngine(), 150 if case == "stale" else 50, 200, snapshot)
    assert actual == (dict(after, base_power=2, defense_level=5) if case == "wrapped" else snapshot)


@pytest.mark.parametrize("issue", [
    "ok", "wrong_floor", "late", "new_game", "recovery", "after_payment", "no_enter", "other_route",
    "changed", "other_pack", "not_first", "receipt", "team", "prior_attempt", "duplicate", "partial",
    "wrong_hud", "intervening", "raw_balance", "no_battle", "bad_stat", "invalid_gift", "old_touch",
])
def test_verified_route_to_boss_reconnect_only_combines_disjoint_history(tmp_path, monkeypatch, issue):
    from scripts.ops.mirror_decisions import DecisionLedger

    root = tmp_path / "mirror_loop"
    first, before, current, target = [root / f"run_20261221_1300{i}0" for i in range(4)]
    first.mkdir(parents=True)
    adv = MirrorExpertAdvisor(memory_path=tmp_path / "memory.json")
    base = dict(adv.trial_ledger)
    shared = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge", "tremor"],
                  outcome="running", starlight_preset="full_3", modules_after=None, starlight_after=None)
    receipt = dict(source=first.name, floor=9, preset="full_3", team=3, mode="endless_15f",
                   confirmed_at=99, resumed_scene="shop", entry_starlight=1179, modules_before=90,
                   fusion_stop=True, discount_bonus=True)
    original = dict(shared, start_floor=9, recovery=receipt, advisor_source=first.name,
                    entry_starlight=1179, modules_before=90, owned_gifts=["雷击木", "震颤耦合"],
                    trial_ledger=dict(base, offense_level=42, max_hp_pct=377.5, boss_hp_pct=60))
    if issue == "team":
        original.update(team=2, formation_number=2, gift_systems=["bleed", "charge"])
    if issue == "after_payment":
        original["modules_after"] = 85
    if issue == "invalid_gift":
        original["owned_gifts"] = [None]
    if issue == "bad_stat":
        original["trial_ledger"]["max_hp_pct"] = "377"
    write_json(before / "cycle_summary.json", original)
    write_json(before / "recovery.json", dict(receipt, modules_before=99) if issue == "receipt" else receipt)
    book = DecisionLedger(before)
    book.record(11, "pack", refresh=False, candidate="仲春夜之梦2")
    book.record(11, "pack_exit", left_screen=True, title="其他" if issue == "other_pack" else "仲春夜之梦2")
    book.record(11, "route", direction="M", path=["shop" if issue == "other_route" else "boss"], enter_clicked=issue != "no_enter")
    road = dict(seq=60, floor=11, scene="search_road", timestamp=300)
    old = dict(started_at=100, last_progress_at=300, last_touch_at=298 if issue == "old_touch" else 309,
               progress_seq=60, floor=11, scene="extreme_battle", recent_transitions=[road], modules_before=90)
    if issue == "prior_attempt":
        old["battle"] = dict(last_wave_turn=[1, 1, 2])
    if issue == "changed":
        road["seq"] = 59
    write_json(before / "last_progress.json", old)
    if issue == "intervening":
        (root / "run_20261221_130015").mkdir()
    event = dict(floor=11, battle_restarts=0, stalled=False, verified_advances=2, last_wave_turn=[1, 1, 3])
    later = dict(shared, start_floor=10 if issue == "wrong_floor" else 11, entry_starlight=None, modules_before=None,
                 trial_ledger=dict(base, offense_level=3), owned_gifts=["雷击木", "简历"], recovery=None,
                 advisor_source=None, trial_sources=[], battle_events=[event])
    if issue == "partial":
        later["modules_before"] = 90
    if issue == "raw_balance":
        later["entry_starlight"] = 1160
    if issue == "duplicate":
        later["trial_sources"] = [before.name]
    if issue == "no_battle":
        later["battle_events"] = []
    if issue == "not_first":
        event["floor"] = 12
    if issue == "recovery":
        later["recovery"] = receipt
    write_json(current / "cycle_summary.json", later)
    beat = dict(started_at=335 if issue == "late" else 311, last_progress_at=500, last_touch_at=500,
                scene="theme_pack", floor=12, progress_seq=10, modules_before=None)
    write_json(current / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", beat)
    target.mkdir()
    for path, t in [(current, 310), (target, 501)]:
        shot = path / "resume_before.png"
        shot.touch()
        os.utime(shot, (t, t))
    monkeypatch.setattr(recovery, "current_game_start", lambda: 160 if issue == "new_game" else 80)
    monkeypatch.setattr(recovery, "time", type("Clock", (), {"time": lambda: 502}))
    monkeypatch.setattr(recovery, "_battle_hud", lambda f: ("WAVE 1/1", 2 if issue == "wrong_hud" else 1))
    monkeypatch.setattr(recovery, "checkpoint", lambda *a: dict(receipt))
    terminal = dict(later, outcome="hopeless_forfeit_failed", modules_after=90)
    finish = dict(beat, scene="extreme_battle")
    assert recovery._route_boss_history(current, terminal, finish, 80) is None
    if issue == "ok":
        joined = recovery._route_boss_history(current, terminal, finish, 80, terminal=True)
        assert joined["modules_before"] == 90 and joined["entry_starlight"] == 1179
        terminal.update(modules_after=85)
        assert recovery._route_boss_history(current, terminal, finish, 80, terminal=True) is None
    assert recovery.reload_memory_ready(current) == (issue == "ok")
    result = recovery.restore_reload(adv, target, 12, team=3)
    if issue == "ok":
        assert result["entry_starlight"] == 1179 and result["modules_before"] == 90
        assert result["source"] == current.name and not result.get("skip_skill_floor")
        assert adv.owned_gifts == ["雷击木", "震颤耦合", "简历"]
        assert adv.trial_ledger == dict(base, offense_level=45, max_hp_pct=377.5, boss_hp_pct=60)
        assert not recovery.restore_reload(adv, target, 12, team=3)
    else:
        assert not result and not adv.owned_gifts and not any(adv.trial_ledger.values())


@pytest.mark.parametrize("case", ["ok", "wrong_source", "in_shop", "modules", "missing_ledger", "missing_receipt",
                                  "partial", "settled", "wrong_game", "wrong_gifts"])
def test_reload_precheck_requires_recoverable_opening_and_history(tmp_path, monkeypatch, case):
    source = tmp_path / "mirror_loop/run_20261221_123456"
    adv = MirrorExpertAdvisor(memory_path=tmp_path / "memory.json")
    beat = dict(scene="shop", started_at=55, last_progress_at=100,
                last_touch_at=101 if case == "in_shop" else 100, modules_before=90)
    write_json(source / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", {} if case == "wrong_source" else beat)
    saved = dict(outcome="running", mode="endless_15f", team=3, formation_number=3, gift_systems=["charge", "tremor"],
                 starlight_preset="full_3", entry_starlight=None if case == "partial" else 1179,
                 modules_before=91 if case == "modules" else 90, modules_after=85 if case == "settled" else None,
                 trial_ledger={} if case == "missing_ledger" else adv.trial_ledger,
                 owned_gifts=[None] if case == "wrong_gifts" else ["雷击木"])
    if case == "missing_receipt":
        saved["recovery"] = dict(confirmed_at=50, entry_starlight=1179)
    write_json(source / "cycle_summary.json", saved)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 57 if case == "wrong_game" else 50)
    assert recovery.reload_memory_ready(source) == (case == "ok")


@pytest.mark.parametrize("fault", [
    "ok", "changed_game", "source", "wrong_balance", "other_ending", "modal", "missing_hud", "paid", "receipt",
    "newer_run", "not_stalled", "no_stop", "changed_summary", "no_history", "wrong_floor", "stale", "budget",
])
def test_boss_handoff_exit_only_supports_the_existing_empty_gate(tmp_path, monkeypatch, fault):
    import json
    import time

    from scripts.ops import mirror_credit as credit
    from scripts.ops.mirror_state import read_json

    run = tmp_path / "mirror_loop/run_20261221_143159"
    event = dict(floor=12, stalled=fault != "not_stalled", verified_advances=5, last_wave_turn=[1, 1, 7],
                 deadline_reached=False, fallback_recovered=False, exit_scene=None)
    if fault == "budget":
        event["deadline_kind"] = "hard_limit"
    saved = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge", "tremor"],
                 starlight_preset="full_3", start_floor=11, max_floor=12, modules_before=None, entry_starlight=None,
                 modules_after=85 if fault == "paid" else 90, modules_consumed=None, opening_cost=0,
                 starlight_after=None, pass_coins=None, elapsed_sec=1131, timestamp=time.strftime(
                     "%Y-%m-%d %H:%M:%S", time.localtime(1231)), battle_events=[dict(floor=11), event],
                 telemetry=dict(defeats=0, hopeless_aborts=0 if fault == "other_ending" else 1),
                 outcome="hopeless_forfeit_failed", error_detail="")
    beat = dict(floor=11 if fault == "wrong_floor" else 12, started_at=100, last_progress_at=1156,
                last_touch_at=1156, scene="extreme_battle", modules_before=None)
    write_json(run / "last_progress.json", beat)
    write_json(run / "cycle_summary.json", saved)
    write_json(tmp_path / "latest_progress.json", beat)
    lobby = run / "lobby_after.png"
    lobby.write_bytes(b"test")
    log = run.with_suffix(".log")
    stop = "[HopelessSettle] 极难战斗 outcome=hopeless_abort，触发放弃镜牢直接结算"
    log.write_text(("" if fault == "no_stop" else stop) + "\n开始进行镜牢奖励领取\n[CYCLE_SUMMARY] " +
                   json.dumps(dict(saved, max_floor=13) if fault == "changed_summary" else saved), encoding="utf-8")
    for path, stamp in [(run / "last_progress.json", 1156), (run / "cycle_summary.json", 1231),
                        (lobby, 1220 if fault == "stale" else 1231), (log, 1231)]:
        os.utime(path, (stamp, stamp))
    if fault == "receipt":
        (run / "reward_offer.png").touch()
    if fault == "newer_run":
        (run.parent / "run_20261221_145959").mkdir()
    if fault == "source":
        write_json(tmp_path / "latest_progress.json", dict(beat, floor=14))

    def history(source, report, heartbeat, game, *, terminal=False):
        assert terminal and source == run and report == saved and beat == heartbeat and game == 50
        return None if fault == "no_history" else dict(saved, entry_starlight=1179, modules_before=90)

    times = iter([50, 60] if fault == "changed_game" else [])
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(times, 50))
    monkeypatch.setattr(recovery, "_route_boss_history", history)
    words = [("玻璃窗", 1648, 1322), ("驾驶席", 1963, 1311), ("89" if fault == "wrong_balance" else "90", 922, 1282)]
    if fault == "modal":
        words.append(("确认", 900, 900))
    if fault == "missing_hud":
        words.pop()
    monkeypatch.setattr(credit, "_ocr", lambda path: (
        [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in words], (2560, 1440)))
    checked = recovery.recheck_exit_balance(run, saved)
    assert read_json(run / "cycle_summary.json") == saved
    if fault == "ok":
        assert recovery.loss_candidate(checked)
        assert checked["entry_starlight"] == 1179 and checked["modules_before"] == checked["modules_after"] == 90
        assert checked["outcome"] == "hopeless_forfeit_failed" and not checked.get("starlight_after")
        assert not recovery.loss_candidate(dict(checked))
        checked["max_floor"] = 13
        assert not recovery.loss_candidate(checked)
    else:
        assert checked is saved and not recovery.loss_candidate(checked)
