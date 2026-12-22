"""The review must distinguish advice, attempted input and observed money changes."""

from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from module.expert.mirror_advisor import MirrorExpertAdvisor
from scripts.ops import mirror_loop as loop
from scripts.ops import mirror_review
from scripts.ops.mirror_decisions import (
    FILE,
    DecisionLedger,
    compact_decisions,
    recent_mass_revives,
    recent_pack_history,
)
from scripts.ops.mirror_state import write_json


@pytest.mark.parametrize("quote,balance,changed,expected", [
    (0, 600, True, True), (0, 600, False, False), (0, 550, True, False),
    (50, 550, False, True), (60, 550, False, False), (None, 550, False, False), (30, None, False, False),
])
def test_keyword_target_needs_a_reconciled_roll_not_just_the_selection(tmp_path, quote, balance, changed, expected):
    book = DecisionLedger(tmp_path)
    book.record(1, "shop_open", amount=600)
    book.record(1, "keyword_refresh", before=600, after=balance, quote=quote, shelf_changed=changed,
                selection={"requested_system": "charge"})
    assert book.last_keyword_target is None
    book.record(1, "shop_close", amount=balance)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit.get("keyword_requests", []) == (["charge"] if expected else [])
    assert book.last_keyword_target == ("charge" if expected else None)
    book.record(2, "shop_open", amount=1200)
    book.record(2, "keyword_refresh", before=1200, after=1200, quote=0, shelf_changed=True,
                selection={"requested_system": "bleed"})
    book.record(2, "shop_close", amount=None)
    assert book.last_keyword_target == ("charge" if expected else None)


@pytest.mark.parametrize("height", [720, 1080, 1440])
def test_unverified_upgrade_keeps_only_header_pixels_once_per_visit(tmp_path, height):
    from PIL import Image

    book = DecisionLedger(tmp_path)
    book.record(3, "shop_open", amount=139)
    frame = Image.new("RGB", (height * 16 // 9, height), "white")
    frame.paste("black", (0, 0, height, height))
    samples = [("quote", frame), ("unreadable", frame.copy()), ("no_panel", frame.copy())]
    for _ in range(2):
        book.record(3, "enhance", before=139, after=-1, quote=60, upgrade_samples=samples)
    book.record(3, "shop_close", amount=79)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["unconfirmed"] == 2 and visit["enhance"] == dict(count=0, spent=0)
    assert visit["unattributed_delta"] == -60
    first, second = visit["unconfirmed_actions"]
    reads = first["upgrade_readings"]
    assert [r["state"] for r in reads] == ["quote", "unreadable", "no_panel"]
    assert len(list(tmp_path.glob("*.png"))) == 3
    assert "upgrade_readings" not in second
    for r in reads:
        with Image.open(tmp_path / r["header"]) as crop:
            assert crop.mode == "L" and crop.getextrema() == (255, 255)
            assert crop.width <= 460 and crop.height <= 150


@pytest.mark.parametrize("failure", ["missing", "bad_shape", "write_error", "success"])
def test_upgrade_evidence_cannot_change_the_balance_or_break_the_run(tmp_path, monkeypatch, failure):
    from PIL import Image

    book = DecisionLedger(tmp_path)
    book.record(2, "shop_open", amount=139)
    shot = Image.new("L", (1230 if failure == "bad_shape" else 1280, 720))
    if failure == "write_error":
        def fail_write(*a, **kw):
            raise OSError("full")
        monkeypatch.setattr(Image.Image, "save", fail_write)
    samples = [("quote", None if failure == "missing" else shot)]
    book.record(2, "enhance", before=139, after=79 if failure == "success" else 80, quote=60,
                upgrade_samples=samples)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["enhance"]["spent"] == (60 if failure == "success" else 0)
    assert visit["unconfirmed"] == int(failure != "success")
    assert not list(tmp_path.glob("*.png"))


def test_same_floor_revive_cost_requires_chosen_pack_map_and_matching_receipts(tmp_path):
    loop_dir = tmp_path / "mirror_loop"
    current = loop_dir / "run_20261215_045959"
    costly = {(12, "去海边激蟹"): 1100}

    def visit(stamp, *, alive=1, paid=11, chosen=True, returned=True):
        path = loop_dir / f"run_20261214_{stamp}"
        write_json(path / "cycle_summary.json", dict(mode="endless_15f", team=2, starlight_preset="full_3"))
        book = DecisionLedger(path)
        book.record(12, "pack", candidate="去海边激蟹", refresh=False)
        book.record(12, "pack_exit", title="去海边激蟹", left_screen=chosen)
        for n in (12, alive):
            book.record(12, "route", direction="U", map_alive=n)
        book.record(12, "shop_open", amount=4693)
        for i in range(paid):
            book.record(12, "single_revive", before=4693-100*i, after=4593-100*i, quote=100)
        if returned:
            book.record(12, "shop_close", amount=4693-100*paid)
        book.record(12, "route", direction="M", map_alive=12)

    visit("105024", chosen=False)
    visit("105125", alive=None)
    visit("105226", paid=10)
    visit("105327", returned=False)
    assert recent_mass_revives(current, 2) == {}
    visit("203943")
    assert recent_mass_revives(current, 2) == costly
    assert recent_mass_revives(current, 1) == {}
    assert recent_mass_revives(loop_dir / "run_20261214_203943", 2) == {}
    visit("213944", alive=None)
    assert recent_mass_revives(current, 2) == costly
    visit("223945", alive=12, paid=0)
    assert recent_mass_revives(current, 2) == {}


def test_expensive_win_does_not_override_floor_team_or_promote_a_worse_offer(monkeypatch, tmp_path):
    monkeypatch.setattr(MirrorExpertAdvisor, "record_stage", lambda *a, **kw: None)
    monkeypatch.setattr(MirrorExpertAdvisor, "_lookup_pack_base_danger", lambda *a: None)
    engine = SimpleNamespace(rank_theme_packs=lambda req: {
        "should_refresh": True,
        "ranked": [{"index": i, "score": score, "danger_penalty": -score}
                   for i, score in enumerate((-50, -50, -185))],
    })
    actor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, engine=engine, memory_path=tmp_path / "state.json")
    names = ["去海边激蟹", "仲春夜之梦2", "4号线-第3区段"]

    def pick(floor=12, left=5, weight=0):
        return actor.choose_theme_pack(floor, True, names, [weight, -5, -5], left)

    assert pick() == (0, False)
    actor.mass_revives = {(12, names[0]): 1100}
    assert pick() == (0, True)
    assert pick(floor=11) == (0, False)
    assert pick(weight=1) == (0, False)
    assert pick(left=0) == (1, False)
    history = [dict(pack_name=names[2], archetype="bleed", floor=12, outcome="victory")]
    actor.watchdog.memory["extreme_battles"] = history
    assert pick() == (0, True)
    history.append(dict(pack_name=names[1], archetype="bleed", floor=12, outcome="victory"))
    assert pick() == (1, False)
    history.append(dict(pack_name=names[1], archetype="bleed", floor=12, outcome="defeat"))
    assert pick() == (0, True)
    assert pick(left=0) == (0, False)


def test_pack_history_requires_verified_retries_or_a_clear_and_the_actual_card(tmp_path):
    root = tmp_path / "mirror_loop"
    current = root / "run_20261215_190000"

    def visit(n, *, retries=0, hard=False, next_card=False, name="嘉年华", evidence=True, confirmed=True, **change):
        d = root / f"run_20261215_18{n:02}00"
        event = dict(floor=13, last_wave_turn=[1, 1, 8], verified_advances=6, battle_restarts=retries,
                     attempt_advances=2 if retries else 6, last_restart_from=[1, 1, 5] if retries and evidence else None,
                     deadline_kind="hard_limit" if hard else None, deadline_reached=hard, stalled=hard,
                     hard_limit_remaining_sec=0 if hard else 350, last_advance_age_sec=10)
        summary = dict(mode="endless_15f", team=2, starlight_preset="full_3", battle_events=[event],
                       outcome="stuck_battle_timeout" if hard else "timeout", max_floor=14 if next_card else 13)
        write_json(d / "cycle_summary.json", summary | change)
        book = DecisionLedger(d)
        book.record(13, "pack", candidate=name, refresh=False)
        book.record(13, "pack_exit", title=name, left_screen=confirmed)
        if next_card:
            book.record(14, "pack", candidate="下一个卡包", refresh=False)
            book.record(14, "pack_exit", title="下一个卡包", left_screen=True)
        return d

    visit(0, retries=2, team=1)
    visit(1, retries=2, starlight_preset="value")
    visit(2, retries=2, evidence=False)
    visit(3, retries=2, confirmed=False)
    visit(4, hard=True)
    visit(5, retries=2, outcome="running")
    visit(6, next_card=True, max_floor=13)
    visit(7, battle_events=[dict(floor=13, verified_advances=None)])
    assert recent_pack_history(current, 2) == ({}, {})
    visit(8, retries=1, hard=True)
    visit(9, next_card=True, name="仲春夜之梦2")
    assert recent_pack_history(current, 2)[1] == {(13, "嘉年华"): 1, (13, "仲春夜之梦2"): 0}
    visit(10, retries=3)
    assert recent_pack_history(current, 2)[1][13, "嘉年华"] == 3
    visit(11, next_card=True)
    assert recent_pack_history(current, 2)[1][13, "嘉年华"] == 0
    visit(12, retries=2, team=3, formation_number=3, gift_systems=["charge", "tremor"])
    visit(13, retries=3, team=3, formation_number=3, gift_systems=["bleed", "charge"])
    assert recent_pack_history(current, 3)[1] == {(13, "嘉年华"): 2}
    assert recent_pack_history(current, 2)[1][13, "嘉年华"] == 0


def test_pack_history_requires_matching_shop_resume_before_crediting_a_clear(monkeypatch, tmp_path):
    from scripts.ops import mirror_recovery as recovery

    root = tmp_path / "mirror_loop"
    prior, resumed, current = (root / f"run_20261214_23{n:02}00" for n in (2, 15, 25))
    original = dict(source=prior.name, confirmed_pack="仲春夜之梦2", floor=13, last_scene="shop", entry_starlight=1233)
    monkeypatch.setattr(recovery, "checkpoint", lambda *args: original)
    receipt = original | dict(resumed_scene="shop")
    common = dict(mode="endless_15f", team=2, starlight_preset="full_3", entry_starlight=1233)
    write_json(prior / "cycle_summary.json", common | dict(outcome="exception:SkillQuoteRejected", battle_events=[]))
    event = dict(floor=13, last_wave_turn=[1, 1, 8], verified_advances=6, battle_restarts=0,
                 attempt_advances=6, last_restart_from=None, deadline_kind=None, deadline_reached=False,
                 stalled=False, hard_limit_remaining_sec=350, last_advance_age_sec=15)
    summary = common | dict(outcome="timeout", start_floor=13, max_floor=14, battle_events=[event],
                            advisor_source=prior.name, recovery=receipt)
    write_json(resumed / "cycle_summary.json", summary)
    book = DecisionLedger(resumed)
    book.record(13, "route", direction="M")
    book.record(14, "pack", candidate="下一层", refresh=False)
    book.record(14, "pack_exit", title="下一层", left_screen=True)
    assert recent_pack_history(current, 2)[1] == {}
    write_json(resumed / "recovery.json", receipt)
    assert recent_pack_history(current, 2)[1] == {(13, "仲春夜之梦2"): 0}
    write_json(prior / "cycle_summary.json", common | dict(outcome="exception:SkillQuoteRejected", battle_events=[event]))
    assert recent_pack_history(current, 2)[1] == {}
    write_json(prior / "cycle_summary.json", common | dict(outcome="exception:SkillQuoteRejected", battle_events=[]))
    original["confirmed_pack"] = "其他卡包"
    assert recent_pack_history(current, 2)[1] == {}


@pytest.mark.parametrize("case", [
    "observed", "running", "other team", "no retry", "no exit", "short", "untimed", "wrong pack", "cleared",
])
def test_long_pack_history_needs_pick_retry_and_absolute_limit(tmp_path, case):
    root = tmp_path / "mirror_loop"
    name = "充满祝福的嘉年华"
    current = root / "run_20261216_011808"
    def visit(n, floor, clear=False):
        run = root / f"run_20261215_15{n:02}00"
        focus = floor == 11 and not clear
        retry = not clear and not (focus and case == "no retry")
        event = dict(floor=floor, last_wave_turn=[1, 1, 8], verified_advances=6, battle_restarts=int(retry),
                     attempt_advances=2 if retry else 6, last_restart_from=[1, 1, 5] if retry else None,
                     deadline_kind=None if clear else "hard_limit", deadline_reached=not clear, stalled=not clear,
                     hard_limit_remaining_sec=350 if clear else 0, last_advance_age_sec=10,
                     elapsed_sec=100 if clear or (focus and case == "short") else 1800.2)
        if focus and case == "untimed":
            event["verified_advances"] = None
        summary = dict(mode="endless_15f", team=1 if focus and case == "other team" else 2,
                       starlight_preset="full_3", battle_events=[event], max_floor=floor+int(clear),
                       outcome="running" if focus and case == "running" else "timeout" if clear else "stuck_battle_timeout")
        write_json(run / "cycle_summary.json", summary)
        book = DecisionLedger(run)
        book.record(floor, "pack", candidate=name, refresh=False)
        book.record(floor, "pack_exit", title="其他" if focus and case == "wrong pack" else name,
                    left_screen=not (focus and case == "no exit"))
        if clear:
            book.record(floor+1, "pack", candidate="新卡包", refresh=False)
            book.record(floor+1, "pack_exit", title="新卡包", left_screen=True)
    visit(0, 11)
    visit(1, 13)
    if case == "cleared":
        visit(2, 11, clear=True)
    limits = set()
    recent_pack_history(current, 2, long_pack_floors=limits)
    assert (13, name) in limits
    assert ((11, name) in limits) == (case == "observed")


@pytest.mark.parametrize("case", [
    "observed", "one floor", "other floor", "clean", "different weight", "bad alternative", "unreadable",
    "higher danger", "retry", "earlier page", "disabled", "other team",
])
def test_remaining_neutral_tie_avoids_repeated_full_battle_budgets(monkeypatch, tmp_path, case):
    slow = "充满祝福的嘉年华"
    other = "长线战斗" if case == "unreadable" else "血腥味"
    scores = [-50, -50, -185]
    if case == "higher danger":
        scores[0] -= 1
    engine = SimpleNamespace(rank_theme_packs=lambda req: {
        "ranked": [dict(index=i, score=v, danger_penalty=-v) for i, v in enumerate(scores)],
    })
    a = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, engine=engine, memory_path=tmp_path / "memo")
    a.secondary_archetype = "slash" if case == "other team" else "charge"
    a.long_pack_floors = {(11, slow), (13, slow)}
    saved = []
    a.record_stage = lambda _, meta, **kw: saved.append(meta)
    if case == "one floor":
        a.long_pack_floors.remove((11, slow))
    if case == "clean":
        a.pack_retries[12, slow] = 0
    if case == "bad alternative":
        a.mass_revives[12, other] = 1100
    if case == "retry":
        a.pack_retries[12, other] = 2
    rewards = [[], [dict(system="bleed", owned=False, ingredient="蜜拉卡")], []]
    weights = [-5, 1 if case == "different weight" else -5, -5]
    selected = a.choose_theme_pack(13 if case == "other floor" else 12, case != "disabled",
                                   [other, slow, "1号线"], weights, int(case == "earlier page"),
                                   pack_rewards=rewards, secondary_reward_system="charge")
    if case == "observed":
        assert selected == (0, False) and saved[0]["duration_tiebreak"] == slow
    elif case != "disabled":
        assert selected[0] == 1 and "duration_tiebreak" not in saved[0]
    else:
        assert "duration_tiebreak" not in saved[0]


def test_last_page_prefers_a_clean_same_floor_clear_over_repeated_retries(monkeypatch, tmp_path):
    monkeypatch.setattr(MirrorExpertAdvisor, "record_stage", lambda *a, **kw: None)
    monkeypatch.setattr(MirrorExpertAdvisor, "_lookup_pack_base_danger", lambda *a: None)
    scores = [-57, -57, -57, -197]
    engine = SimpleNamespace(rank_theme_packs=lambda req: {
        "ranked": [{"index": i, "score": score} for i, score in enumerate(scores)],
    })
    a = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, engine=engine, memory_path=tmp_path / "memo")
    names = ["充满祝福的嘉年华", "未验证", "仲春夜之梦2", "5号线"]
    rewards = [[dict(system="bleed", owned=False)], [], [], []]

    def pick(floor=13, hard=True, left=0, weights=None):
        return a.choose_theme_pack(floor, hard, names, weights or [-5]*4, left, pack_rewards=rewards)

    assert pick() == (0, False)
    a.pack_retries = {(13, names[0]): 3, (13, names[3]): 0}
    assert pick() == (0, False)
    a.pack_retries[13, names[2]] = 0
    assert pick() == (2, False) and a.current_pack_name == names[2]
    assert pick(left=1) == (0, True)
    assert pick(floor=12) == (0, False)
    assert pick(hard=False) == (0, False)
    assert pick(weights=[2, -5, 2, -5]) == (0, False)
    scores[2] = -58
    assert pick() == (0, False)
    scores[2] = -57
    a.mass_revives[13, names[2]] = 900
    assert pick() == (0, False)
    a.mass_revives.clear()
    a.watchdog.memory["extreme_battles"] = [
        dict(archetype="bleed", floor=13, pack_name=names[2], outcome="defeat")]
    assert pick() == (0, False)


def test_decisions_record_pack_evidence_without_treating_a_refresh_as_execution(monkeypatch, tmp_path):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", False, raising=False)
    actor = MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=tmp_path / "state.json")
    actor.decision_ledger = DecisionLedger(tmp_path)
    assert actor.choose_theme_pack(13, True, ["1号线"], [0], 3)[1]
    assert compact_decisions(tmp_path)[0]["pack_exit"] is None
    assert actor.choose_theme_pack(13, True, ["地震"], [0], 2) == (0, False)
    actor.record_action_verification(floor=13, stage="theme_pack", action="地震", verified=False)
    row, = compact_decisions(tmp_path)
    assert row["pack_screens"] == 2 and row["refresh_recommendations"] == 1
    assert row["last_pack"]["candidate"] == "地震"
    assert row["pack_exit"] == {"title": "地震", "left_screen": False}


def test_per_run_handoff_survives_interruption_and_never_counts_attempts_as_debits(tmp_path, monkeypatch):
    run = tmp_path / "run_interrupted"
    book = DecisionLedger(run)
    book.record(12, "route", direction=None)
    book.record(12, "route", direction="D", path=["shop"])
    book.record(12, "route_click", clicked=False)
    book.record(12, "shop_open", amount=6168)
    for before, after in [(6168, 6168), (6168, -1), (500, 620)]:
        book.record(12, "enhance", before=before, after=after)
    book.record(12, "purchase", before=6168, after=5800, gift="未识别")
    book.record(12, "enhance", before=5800, after=5550)
    book.record(12, "enhance", before=5550, after=5250)
    row, = compact_decisions(run)
    assert row["routes"] == 2 and row["fallbacks"] == 1 and not row["last_route"]["enter_clicked"]
    shop, = row["shops"]
    assert shop == {"entry": 6168, "exit": None, "returned": False, "unconfirmed": 3,
                    "unconfirmed_actions": [{"kind": "enhance", "before": 6168, "after": 6168},
                                            {"kind": "enhance", "before": 6168, "after": None},
                                            {"kind": "enhance", "before": 500, "after": 620}],
                    "purchase": {"count": 1, "spent": 368}, "enhance": {"count": 2, "spent": 550}}
    assert mirror_review.read_json(run / FILE)["recent"] == [row]
    mirror_review.write_json(run / "cycle_summary.json", {"outcome": "timeout"})
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "LOG_PATH", tmp_path / "loop.log")
    monkeypatch.setattr(loop, "_run", lambda *a, **kw: CompletedProcess([], 0, "sample"))
    bundle = loop.package_handoff({"run_dir": str(run)})
    assert isinstance(bundle, Path)
    text = bundle.read_text()
    assert '"floor_decisions"' in text and '"spent": 550' in text and '"exit": null' in text
    other = tmp_path / "other"
    mirror_review.write_json(other / FILE, mirror_review.read_json(run / FILE))
    assert compact_decisions(other) == []
    book.record(12, "shop_close", amount=4970)
    book.record(12, "purchase", before=4970, after=4000)
    book.record(12, "shop_open", amount=-1)
    book.record(12, "shop_close", amount=0)
    first, second = compact_decisions(run)[0]["shops"]
    assert first["exit"] == 4970 and first["returned"]
    assert first["purchase"]["count"] == 1
    assert second["entry"] is None and second["exit"] == 0


def test_route_rosters_are_ordered_observations_not_inferred_from_clicks_or_shop_scores(tmp_path):
    book = DecisionLedger(tmp_path)
    book.record(4, "route", direction="D", confirmed_alive=11)
    assert "route_rosters" not in compact_decisions(tmp_path)[0]
    for n in (12, True, 0, "11", 13, None, 9):
        book.record(4, "route", direction="M", map_alive=n)
        book.record(4, "route_click", clicked=False)
    book.record(5, "route", direction=None, map_alive=None)
    fourth, fifth = compact_decisions(tmp_path)
    assert fourth["route_rosters"] == [None, 12, None, None, None, None, None, 9]
    assert not fourth["last_route"]["enter_clicked"]
    assert fifth["route_rosters"] == [None]


def test_fusion_prompts_stay_with_the_visit_and_never_create_a_debit(tmp_path):
    book = DecisionLedger(tmp_path)
    book.record(4, "shop_open", amount=535)
    book.record(4, "fusion_prompt", method="system", recipe="bleed_2.png", gift=None)
    book.record(4, "fusion_prompt", method="aggressive", recipe=None, gift="骄慢残片")
    book.record(4, "shop_close", amount=535)
    book.record(4, "fusion_prompt", recipe=None, gift="血雾")
    book.record(4, "shop_open", amount=420)
    a, b = compact_decisions(tmp_path)[0]["shops"]
    assert a["fusion_prompts"] == [
        {"method": "system", "recipe": "bleed_2.png", "gift": None},
        {"method": "aggressive", "recipe": None, "gift": "骄慢残片"},
    ]
    assert a["unattributed_delta"] == 0 and a["purchase"]["count"] == 0
    assert "fusion_prompts" not in b


def test_pre_submit_refusal_is_not_an_unverified_charge_even_when_capture_fails(tmp_path):
    from scripts.ops import mirror_recovery, mirror_report

    book = DecisionLedger(tmp_path)
    book.record(5, "shop_open", amount=2377)
    book.record(5, "skill_refusal", reason="购买提示或报价不符", slot=1, before=2377,
                offer=("替换良秀的技能", 120), choice_frame=object(), quote_frame=None)
    decisions = compact_decisions(tmp_path)
    summary = dict(mode="farm_hard", outcome="exception:SkillQuoteRejected", starlight_preset="value",
                   modules_before=101, modules_after=101, entry_starlight=856, max_floor=5, floor_decisions=decisions)
    assert mirror_recovery.skipped_skill_quote(summary)
    report = mirror_report.analyze(summary, decisions)
    assert report["skill_refusals"] == 1 and report["unconfirmed_debits"] == 0
    assert any("未提交" in text and "报价不符" in text for text in report["review"])
    book.record(5, "party_heal", before=2377, after=None)
    summary["floor_decisions"] = compact_decisions(tmp_path)
    assert not mirror_recovery.skipped_skill_quote(summary)
    assert mirror_report.analyze(summary, summary["floor_decisions"])["unconfirmed_debits"] == 1


def test_decision_save_failure_is_nonfatal_and_the_next_write_recovers(tmp_path, monkeypatch):
    book = DecisionLedger(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr("scripts.ops.mirror_decisions.write_json", lambda *a: (_ for _ in ()).throw(OSError("full")))
        book.record(9, "route", direction="U")
    for floor in (10, 11, 12, 13):
        book.record(floor, "route", direction="D")
    assert [f["floor"] for f in compact_decisions(tmp_path)] == [11, 12, 13]
    assert len(mirror_review.read_json(tmp_path / FILE)["floors"]) == 5
    (tmp_path / FILE).write_text("{")
    assert not compact_decisions(tmp_path)


def test_shop_counts_only_observed_refreshes_and_preserves_missing_costs(tmp_path):
    ledger = DecisionLedger(tmp_path)
    ledger.record(3, "shop_open", amount=1203)
    ledger.record(3, "keyword_refresh", before=983, after=893, quote=90)
    ledger.record(3, "normal_refresh", before=893, after=893, quote=0, shelf_changed=True)
    ledger.record(3, "normal_refresh", before=893, after=848, quote=45, shelf_changed=True)
    ledger.record(3, "shop_close", amount=848)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["keyword_refresh"] == {"count": 1, "spent": 90}
    assert visit["normal_refresh"] == {"count": 1, "spent": 45}
    assert visit["free_refreshes"] == 1 and visit["unconfirmed"] == 0
    assert visit["unattributed_delta"] == -220


def test_keyword_refresh_requires_free_quote_changed_stock_and_same_verified_balance(tmp_path):
    from scripts.ops.mirror_report import review_cycle

    ledger = DecisionLedger(tmp_path)
    ledger.record(7, "shop_open", amount=4472)
    for _ in range(2):
        ledger.record(7, "keyword_refresh", before=4472, after=4472, quote=0, shelf_changed=True)
    ledger.record(7, "normal_refresh", before=4472, after=4472, quote=0, shelf_changed=True)
    ledger.record(7, "keyword_refresh", before=4472, after=4352, quote=120)
    for before, after, quote, moved in [
        (4352, 4352, 0, False), (4352, 4352, None, True), (None, None, 0, True),
        (4352, 4352, False, True), (4352, None, 0, True), (4352, 4242, 0, True),
    ]:
        ledger.record(7, "keyword_refresh", before=before, after=after, quote=quote, shelf_changed=moved)
    ledger.record(7, "shop_close", amount=4242)
    report = review_cycle(tmp_path, {"outcome": "completed"})
    visit = report["decisions"][0]["shops"][0]
    assert visit["free_keyword_refreshes"] == 2 and visit["free_refreshes"] == 1
    assert visit["keyword_refresh"] == {"count": 1, "spent": 120}
    assert report["unconfirmed_debits"] == 6 and visit["unattributed_delta"] == -110


def test_quote_mismatch_or_missing_shelf_change_cannot_verify_refresh(tmp_path):
    ledger = DecisionLedger(tmp_path)
    ledger.record(1, "shop_open", amount=520)
    ledger.record(1, "normal_refresh", before=520, after=520, quote=0)
    ledger.record(1, "normal_refresh", before=520, after=None, quote=0, shelf_changed=True)
    ledger.record(1, "normal_refresh", before=520, after=475, quote=0, shelf_changed=True)
    ledger.record(1, "keyword_refresh", before=475, after=340, quote=35)
    ledger.record(1, "shop_close", amount=340)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["unconfirmed"] == 4 and visit["unattributed_delta"] == -180
    assert visit["unconfirmed_actions"][-1] == {
        "kind": "keyword_refresh", "before": 475, "after": 340, "quote": 35,
    }
    assert [a["shelf_changed"] for a in visit["unconfirmed_actions"][:3]] == [False, True, True]
    assert not {"normal_refresh", "keyword_refresh", "free_refreshes"}.intersection(visit)


def test_reconciled_shop_still_reports_unconfirmed_actions_separately(tmp_path):
    from scripts.ops.mirror_report import review_cycle

    ledger = DecisionLedger(tmp_path)
    ledger.record(5, "shop_open", amount=3309)
    ledger.record(5, "party_heal", before=3309, after=3209, quote=100)
    for i in range(15):
        ledger.record(5, "purchase", before=3209, after=3209, gift=str(i))
    ledger.record(5, "keyword_refresh", before=3209, after=3089, quote=120)
    ledger.record(5, "shop_close", amount=3089)
    report = review_cycle(tmp_path, {"outcome": "completed"})
    assert report["unconfirmed_debits"] == 15 and not report["shop_discrepancies"]
    visit = report["decisions"][0]["shops"][0]
    assert visit["purchase"] == {"count": 0, "spent": 0}
    assert [a["gift"] for a in visit["unconfirmed_actions"]] == [str(i) for i in range(3, 15)]


def test_only_matching_upgrade_preview_and_observed_balance_confirm_a_charge(tmp_path):
    ledger = DecisionLedger(tmp_path)
    ledger.record(6, "shop_open", amount=3506)
    ledger.record(6, "enhance", before=3506, after=3454, quote=52)
    ledger.record(6, "enhance", before=3454, after=3412, quote=70)
    ledger.record(6, "shop_close", amount=3412)
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["enhance"] == {"count": 1, "spent": 52}
    assert visit["unconfirmed_actions"] == [{"kind": "enhance", "before": 3454, "after": 3412, "quote": 70}]
    assert visit["unattributed_delta"] == -42


def test_heal_requires_a_quote_and_cannot_absorb_an_unexplained_delta(tmp_path):
    ledger = DecisionLedger(tmp_path)
    ledger.record(5, "shop_open", amount=1764)
    ledger.record(5, "skill_replacement", before=1764, after=1680)
    ledger.record(5, "skill_replacement", before=1680, after=1596)
    ledger.record(5, "skill_replacement", before=1596, after=1356)
    ledger.record(5, "party_heal", before=1356, after=1256, quote=100)
    ledger.record(5, "keyword_refresh", before=1256, after=1166, quote=90)
    ledger.record(5, "normal_refresh", before=1166, after=1166, quote=0, shelf_changed=True)
    ledger.record(5, "normal_refresh", before=1166, after=1121, quote=45)
    ledger.record(5, "shop_close", amount=1121)
    ledger.record(5, "shop_open", amount=485)
    ledger.record(5, "party_heal", before=485, after=385)
    ledger.record(5, "party_heal", before=485, after=385, quote=10)
    ledger.record(5, "shop_close", amount=385)
    resolved, unknown = compact_decisions(tmp_path)[0]["shops"]
    assert resolved["party_heal"] == {"count": 1, "spent": 100}
    assert resolved["unattributed_delta"] == 0 and resolved["unconfirmed"] == 0
    assert unknown["unattributed_delta"] == -100 and "party_heal" not in unknown
    assert unknown["unconfirmed"] == 2


def test_revive_and_party_heal_must_reconcile_separately(tmp_path):
    book = DecisionLedger(tmp_path)
    book.record(10, "shop_open", amount=4612)
    book.record(10, "single_revive", before=4612, after=4512, quote=100)
    book.record(10, "party_heal", before=4512, after=4412, quote=100)
    book.record(10, "shop_close", amount=4412)
    book.record(10, "shop_open", amount=4612)
    book.record(10, "single_revive", before=4612, after=4512)
    book.record(10, "single_revive", before=4612, after=4412, quote=100)
    book.record(10, "single_revive", before=4612, after=None, quote=100)
    book.record(10, "shop_close", amount=4512)
    matched, missing = compact_decisions(tmp_path)[0]["shops"]
    assert matched["single_revive"] == matched["party_heal"] == {"count": 1, "spent": 100}
    assert matched["unattributed_delta"] == 0
    assert "single_revive" not in missing and missing["unconfirmed"] == 3
    assert missing["unattributed_delta"] == -100


def test_shop_difference_never_substitutes_for_itemized_costs(tmp_path):
    from scripts.ops.mirror_report import review_cycle

    ledger = DecisionLedger(tmp_path)
    ledger.record(1, "shop_open", amount=520)
    ledger.record(1, "shop_close", amount=270)
    ledger.record(2, "shop_open", amount=1100)
    ledger.record(2, "normal_refresh", before=1100, after=1050)
    ledger.record(2, "keyword_refresh", before=1050, after=950)
    ledger.record(2, "skill_replacement", before=950, after=800)
    ledger.record(2, "skill_replacement", before=800, after=800)
    ledger.record(2, "shop_close", amount=800)
    ledger.record(2, "shop_open", amount=500)
    ledger.record(2, "shop_close", amount=710)
    ledger.record(2, "shop_open", amount=None)
    ledger.record(2, "shop_close", amount=720)
    report = review_cycle(tmp_path, {"outcome": "completed"})
    first, second = report["decisions"]
    assert first["shops"][0]["purchase"] == {"count": 0, "spent": 0}
    assert first["shops"][0]["unattributed_delta"] == -250
    assert "skill_replacement" not in first["shops"][0]
    assert second["shops"][0]["unattributed_delta"] == 0
    assert second["shops"][0]["skill_replacement"] == {"count": 1, "spent": 150}
    assert "unattributed_delta" not in second["shops"][2]
    assert report["unconfirmed_debits"] == 1
    assert report["shop_discrepancies"] == [
        {"floor": 1, "visit": 1, "delta": -250}, {"floor": 2, "visit": 2, "delta": 210},
    ]
    assert any("-250" in note for note in report["review"])


@pytest.mark.parametrize("case", ["missing", "existing", "cap", "no_charge", "wrong_shape", "named", "read_only"])
def test_unnamed_purchase_never_creates_an_extra_charge(tmp_path, monkeypatch, case):
    from PIL import Image

    book = DecisionLedger(tmp_path)
    book.record(8, "shop_open", amount=900)
    path = tmp_path / "item_f8_visit1_1_offer.png"
    if case == "existing":
        path.write_bytes(b"old")
    if case == "read_only":
        monkeypatch.setattr(Image.Image, "save", lambda *_a, **_kw: (_ for _ in ()).throw(OSError()))
    size = (1280, 720) if case == "wrong_shape" else (2560, 1440)
    offer = Image.new("L", size, 200)
    receipt = None if case == "missing" else Image.new("L", size, 90)
    count = 3 if case == "cap" else 1
    before = 900
    for i in range(count):
        after = before if case == "no_charge" else before - 170
        book.record(
            8,
            "purchase",
            before=before,
            after=after,
            gift="护腕" if case == "named" else "",
            purchase_frames=(offer, receipt),
        )
        before = after
    visit = compact_decisions(tmp_path)[0]["shops"][0]
    assert visit["purchase"] == dict(count=0 if case == "no_charge" else count, spent=900 - before)
    if case in ("no_charge", "named"):
        assert not visit.get("unnamed_purchases") and not list(tmp_path.glob("item*"))
        return
    rows = visit["unnamed_purchases"]
    assert len(rows) == count
    if case == "existing":
        assert path.read_bytes() == b"old" and set(rows[0]["images"]) == {"receipt"}
    if case == "missing":
        assert set(rows[0]["images"]) == {"offer"}
    if case == "cap":
        assert len(list(tmp_path.glob("item*"))) == 4 and not rows[-1]["images"]
    if case in ("wrong_shape", "read_only"):
        assert not rows[0]["images"]
