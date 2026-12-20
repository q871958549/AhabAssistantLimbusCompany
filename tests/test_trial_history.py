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
