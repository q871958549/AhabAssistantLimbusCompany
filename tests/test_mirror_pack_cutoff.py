import pytest
from PIL import Image

from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_decisions import compact_decisions
from scripts.ops.mirror_state import write_json


def _stop(tmp_path):
    run = tmp_path / "mirror_loop" / "run_20261222_231710"
    run.mkdir(parents=True)
    reference = run / "unverified_after.png"
    Image.new("L", (2560, 1440), 78).save(reference)
    stop = reference.stat().st_mtime - 92
    rows = [
        dict(floor=14, packs=[dict(candidate="去海边激蟹", refresh=False, left=4)],
             pack_exit=dict(title="去海边激蟹", left_screen=True),
             shops=[], routes=[dict(direction="M", path=["boss"], enter_clicked=True)]),
        dict(floor=15, packs=[dict(candidate=name, left=n, refresh=True)
                              for n, name in ((5, "紫色编码"), (4, "血腥味"))], routes=[], shops=[]),
    ]
    write_json(run / "floor_decisions.json", {"run": run.name, "version": 1, "floors": rows})
    scenes = ["extreme_battle", "reward_card", "ego_gift", "challenge_constraints"]
    trail = [dict(floor=14, scene=name, timestamp=stop-18+i, seq=i+23) for i, name in enumerate(scenes)]
    trail[-1]["detail"] = "floor 14 challenge confirmed"
    beat = dict(started_at=stop-12600, last_progress_at=stop-15, last_touch_at=stop-15, modules_before=50,
                progress_seq=26, recent_transitions=trail, floor=14, scene=scenes[-1], detail=trail[-1]["detail"])
    saved = dict(team=3, formation_number=3, mode="endless_15f", starlight_preset="full_3", start_floor=0,
                 entry_starlight=1116, opening_cost=930, opening_bonus=[3]*10, modules_before=50, modules_after=None,
                 gift_systems=["charge", "tremor"], max_floor=15, outcome="timeout", interrupted_at=stop,
                 error_detail="max_minutes=210.0 reached", floor_decisions=compact_decisions(run),
                 battle_events=[dict(floor=14, stalled=False, deadline_reached=False)],
                 owned_gifts=["震颤耦合"], trial_ledger=dict(base_power=1))
    return run, saved, beat, rows


def _verify(run, saved, beat):
    write_json(run / "cycle_summary.json", saved)
    write_json(run / "last_progress.json", beat)
    return recovery.checkpoint(run, "endless_15f", 3, "full_3")


def test_timeout_between_f14_reward_and_f15_pack_is_not_a_completed_pack(tmp_path):
    run, saved, beat, _ = _stop(tmp_path)
    info = _verify(run, saved, beat)
    assert info["pack_left"] == 3 and info["attempt"] == 1 and info["floor"] == 15
    assert info["last_scene"] == "challenge_constraints" and "confirmed_pack" not in info
    assert info["modules_before"] == 50 and info["entry_starlight"] == 1116
    assert recovery.read_json(run / "last_progress.json") == beat


@pytest.mark.parametrize("bad", [
    "formation", "team", "lost", "quote", "bonus", "low", "debit", "repeat", "later", "next", "owned", "ledger",
    "stale", "timeout", "battle", "event", "touched", "hole", "route", "first", "spent", "wrong", "pack", "shop",
    "left", "screen", "symlink", "late", "record", "host", "marker", "partial",
])
def test_conflicts_do_not_advance_a_checkpoint(tmp_path, bad):
    import os

    run, saved, beat, rows = _stop(tmp_path)
    reference = run / "unverified_after.png"
    edits = {
        "formation": dict(formation_number=2), "team": dict(gift_systems=["bleed", "slash"]),
        "lost": dict(outcome="display_lost"), "quote": dict(opening_cost=0),
        "bonus": dict(opening_bonus=[]), "low": dict(modules_before=9), "debit": dict(modules_after=45),
        "repeat": dict(recovery={"floor": 14, "attempt": 1}), "later": dict(start_floor=12),
        "next": dict(advisor_source="other"), "owned": dict(owned_gifts=[]), "ledger": dict(trial_ledger={}),
        "stale": dict(interrupted_at=beat["last_progress_at"]+300),
        "timeout": dict(error_detail="screen_timeout"),
        "battle": dict(battle_events=[dict(floor=15, stalled=False, deadline_reached=False)]),
    }
    saved.update(edits.get(bad, {}))
    if bad == "event":
        beat["recent_transitions"][-2]["scene"] = "event"
    if bad == "touched":
        beat["last_touch_at"] += 1
    if bad == "hole":
        beat["recent_transitions"][1]["seq"] += 2
    if bad == "marker":
        beat["battle"] = {"last_wave_turn": [1, 1, 4]}
    if bad == "route":
        rows[-2]["routes"][0]["enter_clicked"] = False
    if bad == "first":
        rows[-1]["packs"][0]["refresh"] = False
    if bad == "spent":
        rows[-1]["packs"][-1]["left"] = 3
    if bad == "pack":
        rows[-1]["pack_exit"] = {"title": "血腥味", "left_screen": True}
    if bad == "shop":
        rows[-1]["shops"] = [dict(entry=999)]
    if bad == "left":
        rows[-1]["routes"].append(dict(direction="L"))
    if bad == "wrong":
        rows[-1]["packs"][-1]["candidate"] = "改动"
    if bad == "record":
        saved["floor_decisions"] = []
    if bad == "screen":
        reference.unlink()
    if bad == "symlink":
        reference.symlink_to(reference.rename(run / "other.png"))
    if bad == "late":
        os.utime(reference, (1, 1))
    if bad == "host":
        beat["modules_before"] = 49
    if bad == "partial":
        beat["detail"] = "challenge started"
    write_json(run / "floor_decisions.json", {"run": run.name, "version": 1, "floors": rows})
    with pytest.raises(recovery.RecoveryDenied):
        _verify(run, saved, beat)



def _screen(save_path, bad=""):
    img = Image.new("RGB", (2560, 1440), (78, 78, 78))
    if bad == "card":
        img.putpixel((1279, 600), (250, 250, 250))
    img.save(save_path)
    items = [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in [
        ("主题卡包观测", 423, 94), ("选择15层主题卡包", 1281, 237), ("刷新3/5", 2195, 93), ("HARD II", 1899, 91)]]
    if bad == "left":
        items[2]["text"] = "刷新2/5"
    if bad == "title":
        items[1]["text"] = "选择14层主题卡包"
    if bad == "low":
        items[1]["score"] = .8
    if bad == "guard":
        items.append(dict(text="取消", cx=1466, cy=665, score=.99))
    return dict(image_size=[2560, 1440], scene="mirror_map", saved_path=str(save_path),
                ocr_items=items, ocr_total=len(items), display=":2", source="live_display", display_alive=True,
                processes=dict(ops_runners=[1] if bad == "busy" else [], limbus=[dict(pid=70)]),
                danger_flags=["unknown"] if bad == "modal" else [])


@pytest.mark.parametrize("bad", [
    "", "card", "left", "title", "low", "guard", "busy", "modal", "old", "old_game", "shadow", "switch", "elsewhere",
])
def test_live_selection_must_match_the_saved_panel_and_game(tmp_path, monkeypatch, bad):
    from scripts.ops import mirror_pack_cutoff as check

    run, saved, beat, _ = _stop(tmp_path)
    info = _verify(run, saved, beat)
    screen = _screen(tmp_path / "probe.png", bad)
    if bad == "old":
        info["interrupted_at"] -= 1800
    if bad == "shadow":
        screen["saved_path"] = str(run / "unverified_after.png")
    start = beat["started_at"] + (60 if bad == "old_game" else -600)
    monkeypatch.setattr(check.probe, "_managed_probe_display", lambda: ":3" if bad == "elsewhere" else ":2")
    monkeypatch.setattr(recovery, "current_game_start", lambda **kw: start if kw or bad != "switch" else None)
    assert check.verify(run, info, screen, ":2") == (not bad)


@pytest.mark.parametrize("bad", [
    "", "other_runner", "paused", "cap", "delay", "foreign", "more", "card", "override", "wrong", "late_pause",
    "farm", "daily", "blocked", "no_review", "receipt", "no_game",
])
def test_original_coordinator_only_retries_after_checked_report_and_backoff(tmp_path, monkeypatch, bad):
    import time

    from scripts.ops import autoheal, daily_schedule, inspect_screen
    from scripts.ops import mirror_loop as loop

    run, summary, beat, _ = _stop(tmp_path)
    _verify(run, summary, beat)
    record = dict(issue="timeout:F15", run=run.name, outcome="timeout", prior_strikes=0, detail=summary["error_detail"],
                  expected="STALLED", resume_checked=False, battles=summary["battle_events"], max_floor=15,
                  commit="a"*40, decision_version=loop.review.DECISION_VERSION)
    if bad != "receipt":
        write_json(run / "review-case.json", record)
    if bad != "no_review":
        write_json(run / "cycle_review.json", dict(mode="endless_15f", team=3, max_floor=15,
                                                  outcome="timeout", run=run.name, review=[]))
    state = dict(phase="STALLED", previous_issue=record["issue"], run_dir=str(run), infra_strikes=1,
                 commit_at_launch="a"*40, wait_reason="中断记录、楼层或队伍不匹配")
    if bad == "more":
        (run.parent / "run_20261223_030000").mkdir()
    if bad == "wrong":
        state["commit_at_launch"] = "c"*40
    if bad == "paused":
        state["phase"] = "PAUSED"
    if bad == "override":
        state["wait_reason"] = "user stop"
    monkeypatch.setattr(loop, "LOOP_DIR", run.parent)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(loop, "log", lambda *_: None)
    monkeypatch.setattr(loop, "notify_executor", lambda *_: None)
    monkeypatch.setattr(autoheal, "notify_once", lambda *a: None)
    monkeypatch.setattr(autoheal, "probe", lambda *_: ("mirror_map", []))
    monkeypatch.setattr(inspect_screen, "_managed_probe_display", lambda: ":2")
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda games: bad != "foreign")
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([100] if bad == "other_runner" else [],
                                                        [] if bad == "no_game" else [70]))
    monkeypatch.setattr(loop, "_farm_unit_active", lambda: bad == "farm")
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: bad != "blocked")
    monkeypatch.setattr(daily_schedule, "enabled", lambda: bad == "daily")
    monkeypatch.setattr(daily_schedule.DailyPlan, "status", lambda _: "pending")
    monkeypatch.setattr(recovery, "current_game_start", lambda **kw: beat["started_at"]-500)

    def inspect(**kw):
        if bad == "late_pause":
            loop.save_state(dict(state, phase="PAUSED"))
        return _screen(kw["save_path"], bad), 0

    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    rec = autoheal.stall_record(state, time.time())
    rec["stalled_at"] -= 0 if bad == "delay" else 301
    if bad == "cap":
        rec["attempts"] = autoheal.STALL_DAILY_LIMIT
    loop.save_state(state)
    launches = []
    monkeypatch.setattr(loop, "_launch_runner", lambda s, **kw: launches.append(s.get("recover_from")) or True)
    monkeypatch.setattr(loop.wd, "wait_display_ready", lambda: True)
    assert loop.tick() == 0
    assert launches == ([] if bad else [str(run)])
    if bad == "late_pause":
        assert loop.load_state()["phase"] == "PAUSED"


@pytest.mark.parametrize("bad", ["", "changed", "low", "later", "map", "player"])
def test_child_does_not_reenter_or_click_the_previous_challenge(tmp_path, monkeypatch, bad):
    from types import SimpleNamespace

    from scripts.ops import inspect_screen
    from scripts.ops import run_mirror_cycle as cycle

    run, saved, beat, _ = _stop(tmp_path)
    _verify(run, saved, beat)
    out = run.parent / "run_20261223_031500"
    if bad == "later":
        (run.parent / "run_20261223_031400").mkdir()
    monkeypatch.setattr(inspect_screen, "_managed_probe_display", lambda: ":2")
    monkeypatch.setattr(recovery, "current_game_start", lambda **kw: beat["started_at"]-600)
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (_screen(kw["save_path"], "card" if bad=="map" else ""), 0))
    monkeypatch.setattr(cycle, "_attach_stdout_logger", lambda: None)
    shot = Image.new("RGB", (2560, 1440), (78, 78, 78))

    def latest(**kw):
        if bad == "changed":
            shot.putpixel((454, 830), (0, 0, 0))
        if bad == "player":
            monkeypatch.setattr(recovery, "current_game_start", lambda **kw: None)
        return shot

    class Resumed(Exception):
        pass

    def configured(*args):
        raise Resumed

    auto = SimpleNamespace(input_handler=SimpleNamespace(prepare=lambda: None), take_screenshot=latest)
    monkeypatch.setattr(cycle, "_load_runtime", lambda: dict(
        auto=auto, np=None, cfg=SimpleNamespace(unsaved_set_value=configured), ocr=None,
        screen=SimpleNamespace(init_handle=lambda: None), make_enkephalin_module=None,
        mirror_module=None, Mirror=None, path_manager=SimpleNamespace(initialize_paths=lambda **kw: None),
    ))
    args = SimpleNamespace(display=":2", out_dir=out, resume_in_place=False, recover_from=run, check_after_loss=None,
                           mode="endless_15f", team=3, starlight_preset="full_3", min_modules=51 if bad=="low" else 10)
    with pytest.raises(recovery.RecoveryDenied if bad else Resumed):
        cycle._run_cycle(args)
    assert (out/"recovery.json").is_file() == (not bad)
    if not bad:
        record = recovery.read_json(out/"recovery.json")
        assert record["resumed_scene"] == "theme_pack" and args.start_floor == 15
        assert args.resume_in_place and record["pack_left"] == 3 and "confirmed_pack" not in record
        advisor = SimpleNamespace(trial_ledger={"base_power": 0}, owned_gifts=[], current_pack_name="")
        advisor.record_acquired_gift = lambda gift, **kwargs: advisor.owned_gifts.append(gift)
        assert recovery.restore_advisor(advisor, run, out, record)
        assert advisor.owned_gifts == ["震颤耦合"] and advisor.trial_ledger == {"base_power": 1}
        assert not advisor.current_pack_name


def _pack_review_pair(root, monkeypatch):
    import os

    from scripts.ops import mirror_pack_cutoff as check

    prior, saved, beat, _ = _stop(root)
    saved["battle_events"][0].update(elapsed_sec=504.57, battle_restarts=0)
    saved["battle_total_time"] = 504.57
    receipt = _verify(prior, saved, beat)
    run = prior.parent / "run_20261223_030049"
    run.mkdir()
    stop = saved["interrupted_at"]
    for i, name in enumerate(("recover_initial.png", "resume_before.png")):
        page = _screen(run / name)
        os.utime(run / name, (stop+100+i,)*2)
    monkeypatch.setattr(check.probe, "_run_ocr_on_image", lambda *_a, **_kw: page["ocr_items"])
    monkeypatch.setattr(check.probe, "classify_screen", lambda _: {"scene": "mirror_map", "danger_flags": []})
    receipt.update(resumed_scene="theme_pack", confirmed_at=stop+102, gap_sec=117., recovery_sec=102.)
    summary = dict(saved, start_floor=15, max_floor=15, opening_cost=0, outcome="stuck_battle_timeout",
                   advisor_source=prior.name, recovery=receipt, battle_total_time=420.97,
                   battle_events=[dict(floor=15, elapsed_sec=420.97, stalled=False, battle_restarts=0)])
    write_json(run / "recovery.json", receipt)
    write_json(run / "cycle_summary.json", summary)
    write_json(run / "last_progress.json", dict(modules_before=50, started_at=stop+103, floor=15))
    write_json(run / "floor_decisions.json", dict(run=run.name, version=1, floors=[
        dict(floor=15, packs=[dict(candidate="绽放的绿林", left=3, refresh=False)],
             pack_exit=dict(title="绽放的绿林", left_screen=True), shops=[], routes=[])]))
    return run, summary, prior


def test_review_connects_the_actual_opening_but_never_grants_a_clear(tmp_path, monkeypatch):
    from scripts.ops import mirror_report as report

    run, summary, prior = _pack_review_pair(tmp_path, monkeypatch)
    earlier, reloads = report._review_history(run, summary)
    assert not reloads and len(earlier) == 1
    source, timing = earlier[0]
    assert source == prior and timing == {"floor": 15, "pack_left": 3, "recovery_sec": 102.}
    review = report.review_cycle(run, summary)
    assert review["before_recovery"][0]["pack_stop"] == timing
    linked = review["linked_evidence"]
    assert linked["segments"] == 2 and linked["battle_samples"] == 2 and linked["battle_sample_sec"] == 925.54
    assert linked["restarts"] == 0 and review["outcome"] == "stuck_battle_timeout"
    assert "observed_window_sec" not in linked
    assert review["battle_sample_sec"] == 420.97
    assert any("选包" in text and "3/5" in text for text in review["review"])
    assert not any("事件超时" in text or "跨段重试" in text for text in review["review"])
    assert report.review_cycle(run, summary, reuse=True) == review
    (run / "recover_initial.png").unlink()
    remaining = report.review_cycle(run, summary, reuse=True)
    assert not remaining.get("before_recovery") and not remaining.get("linked_evidence")


@pytest.mark.parametrize("bad", [
    "source", "team", "modules", "stars", "charge", "first", "receipt", "gap", "stale", "later", "marker",
    "duplicate", "switched", "symlink", "bad_time", "corrupted", "wrong_title", "wrong_refresh", "candidate",
    "candidate_seen", "elapsed", "missing", "prior_changed", "missing_progress", "wrong_launch", "claim",
])
def test_pack_review_rejects_inconsistent_history(monkeypatch, tmp_path, bad):
    import os

    from scripts.ops import mirror_pack_cutoff as check
    from scripts.ops import mirror_report as report

    run, summary, prior = _pack_review_pair(tmp_path, monkeypatch)
    info = summary["recovery"]
    edits = {"source": dict(advisor_source="run_20261222_231800"), "team": dict(team=2),
             "modules": dict(modules_before=40), "stars": dict(entry_starlight=1130), "charge": dict(opening_cost=930),
             "first": dict(start_floor=14)}
    summary.update(edits.get(bad, {}))
    if bad == "receipt":
        info["attempt"] = 2
    if bad == "gap":
        info["gap_sec"] += 1
    if bad == "marker":
        info["last_scene"] = "theme_pack"
    if bad == "candidate_seen":
        info["confirmed_pack"] = "血腥味"
    if bad == "stale":
        info["confirmed_at"] += 2000
    if bad == "elapsed":
        info["recovery_sec"] = -1
    write_json(run / "cycle_summary.json", summary)
    write_json(run / "recovery.json", info)
    if bad == "later":
        (run.parent/"run_20261223_020200").mkdir()
    initial = run / "recover_initial.png"
    if bad == "duplicate":
        initial.unlink()
        os.link(run / "resume_before.png", initial)
    if bad == "switched":
        Image.new("L", (2560,1440), 120).save(initial)
        os.utime(initial, (info["confirmed_at"]-2,)*2)
    if bad == "symlink":
        initial.symlink_to(initial.rename(run/"other.png"))
    if bad == "bad_time":
        os.utime(initial, (info["confirmed_at"]+5,)*2)
    if bad == "corrupted":
        initial.write_bytes(b"not an image")
        os.utime(initial, (info["confirmed_at"]-2,)*2)
    if bad in ("wrong_title", "wrong_refresh"):
        items = _screen(tmp_path/"bad.png", "title" if bad == "wrong_title" else "left")["ocr_items"]
        monkeypatch.setattr(check.probe, "_run_ocr_on_image", lambda *_a, **_kw: items)
    if bad == "candidate":
        doc = recovery.read_json(run/"floor_decisions.json")
        doc["floors"][0]["packs"][0]["left"] = 5
        write_json(run/"floor_decisions.json", doc)
    if bad == "missing":
        (run / "recovery.json").unlink()
    if bad == "prior_changed":
        (prior / "floor_decisions.json").unlink()
    if bad == "missing_progress":
        (run / "last_progress.json").unlink()
    if bad == "wrong_launch":
        write_json(run/"last_progress.json", dict(modules_before=55, started_at=info["confirmed_at"]+1, floor=15))
    if bad == "claim":
        saved = recovery.read_json(prior/"cycle_summary.json")
        saved["modules_consumed"] = 5
        write_json(prior/"cycle_summary.json", saved)
    assert report._review_history(run, summary) == ([], [])


@pytest.mark.parametrize("gift", ["震颤耦合", "翻新的商品", ""])
def test_pack_report_keeps_the_confirmed_tremor_gift_once_in_its_original_visit(tmp_path, monkeypatch, gift):
    from scripts.ops import mirror_report as report

    run, summary, prior = _pack_review_pair(tmp_path, monkeypatch)
    book = recovery.read_json(prior/"floor_decisions.json")
    shop = dict(entry=300, exit=300, returned=True, unconfirmed=0, debits=[],
                fusion_prompts=[dict(method="system", recipe="tremor_hard_1.png", gift=gift)])
    book["floors"].insert(0, dict(floor=8, packs=[], routes=[], shops=[shop]))
    write_json(prior/"floor_decisions.json", book)
    original = recovery.read_json(prior/"cycle_summary.json")
    original["floor_decisions"] = compact_decisions(prior)
    write_json(prior/"cycle_summary.json", original)
    results = report.review_cycle(run, summary)
    assert results["core_gifts"]["震颤耦合"] == dict(seen=True, unseen=[], receipts=0)
    expected = [dict(run=prior.name, floor=8, visit=1)] if gift == "震颤耦合" else []
    assert results["linked_evidence"]["core_receipts"]["震颤耦合"] == expected
