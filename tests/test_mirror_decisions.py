"""The review must distinguish advice, attempted input and observed money changes."""

from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

from module.expert.mirror_advisor import MirrorExpertAdvisor
from scripts.ops import mirror_loop as loop
from scripts.ops import mirror_review
from scripts.ops.mirror_decisions import FILE, DecisionLedger, compact_decisions, recent_mass_revives
from scripts.ops.mirror_state import write_json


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
