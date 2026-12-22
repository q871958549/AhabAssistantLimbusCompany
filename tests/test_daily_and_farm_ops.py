"""Daily purchases and review-before-relaunch use simulated UI only."""

from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from PIL import Image

from scripts.ops import daily_refill as ref
from scripts.ops import farm_chain as farm
from scripts.ops.mirror_decisions import DecisionLedger
from scripts.ops.mirror_report import review_cycle
from scripts.ops.mirror_state import read_json, write_json


def test_refills_follow_game_reset():
    start = datetime(2026, 12, 13, 4, 59, tzinfo=ZoneInfo("Asia/Shanghai"))
    assert ref.game_day(start) == "2026-12-12"
    assert ref.game_day(start.replace(hour=5, minute=0)) == "2026-12-13"


@pytest.fixture
def shop(monkeypatch):
    ui = SimpleNamespace(price=26, clicks=[], confirm=True, freeze=False, balance=32028)
    ui.sleep = ui.mouse_to_blank = lambda *args: None
    ui.take_screenshot = lambda **kw: Image.new("L", (2, 2))

    def find(name, **kw):
        if "lunacy_spend" in name:
            return f"_{ui.price}_" in name
        return "lunacy_assets" in name

    def click(name, **kw):
        if name.endswith("/enkephalin_confirm_assets.png"):
            if not ui.confirm:
                return False
            ui.clicks.append(ui.price)
            if not ui.freeze:
                ui.balance -= ui.price
                ui.price += 26
        return True

    ui.find_element, ui.click_element = find, click
    monkeypatch.setattr(ref, "_lobby_balance", lambda auto: ui.balance)
    monkeypatch.setattr(ref, "number", lambda *args: ui.price)
    return ui


@pytest.mark.parametrize(("price", "costs"), [(26, [26, 52, 78]), (52, [52, 78]), (78, [78]), (104, []), (130, [])])
def test_only_outstanding_refills(shop, tmp_path, price, costs):
    shop.price = price
    path = tmp_path / "refill.json"
    receipt = ref.refill(shop, 3, path=path)
    assert receipt["spent"] == sum(costs) and receipt["verified"] and receipt["total"] >= 3
    assert ref.refill(shop, 3, path=path) == receipt
    assert shop.clicks == costs
    assert not ref.due(ref.game_day(), 3, path)
    assert ref.due("2099-01-01", 3, path)


@pytest.mark.parametrize("case", ["freeze", "last", "unknown", "wrong_dialog", "underfunded", "no_confirm", "reset"])
def test_uncertain_refills_do_not_replay(shop, tmp_path, case, monkeypatch):
    path = tmp_path / "receipt.json"
    if case == "freeze":
        shop.freeze = True
    if case == "last":
        shop.price, shop.freeze = 78, True
    if case == "wrong_dialog":
        shop.find_element = lambda *a, **kw: None
    if case == "unknown":
        shop.price = 45
    if case == "no_confirm":
        shop.confirm = False
    if case == "underfunded":
        shop.balance = 25
    if case == "reset":
        days = iter(("before", "after"))
        monkeypatch.setattr(ref, "game_day", lambda: next(days))
    with pytest.raises(RuntimeError):
        ref.refill(shop, 3, path=path)
    assert shop.clicks == {"freeze": [26], "last": [78]}.get(case, [])
    assert not path.exists()


def test_refill_disabled_and_hard_cap(shop, tmp_path):
    assert ref.refill(shop, 0, path=tmp_path / "zero")["disabled"]
    with pytest.raises(ValueError):
        ref.refill(shop, 4, path=tmp_path / "four")
    assert not shop.clicks


@pytest.mark.parametrize(("fresh", "expected"), [
    (26, [26, 52, 78]), (52, [52, 78]), (78, [78]), (104, []), (130, []),
])
def test_reopen_previous_days_fourth_quote_once_after_battles(shop, tmp_path, fresh, expected):
    path = tmp_path / "receipt.json"
    shop.price = 104
    stale = ref.refill(shop, 3, path=path)
    assert ref.needs_post_battle_quote(stale, ref.game_day()) and not shop.clicks
    shop.price = fresh
    result = ref.confirm_after_battles(shop, stale, path=path)
    assert result["post_battle"] is True and result["prices"] == expected
    assert result["spent"] == result["before"] - result["after"] == sum(expected)
    assert not ref.needs_post_battle_quote(result, ref.game_day())
    for receipt in (stale, result):
        with pytest.raises(RuntimeError, match="禁止重复"):
            ref.confirm_after_battles(shop, receipt, path=path)
    assert ref.refill(shop, 3, path=path) == result
    assert shop.clicks == expected


@pytest.mark.parametrize("case", ["prior_debit", "rollover", "inconsistent", "changed", "unsteady"])
def test_requote_excludes_paid_changed_and_ambiguous_cases(shop, tmp_path, monkeypatch, case):
    path = tmp_path / "receipt.json"
    prior = dict(day=ref.game_day(), total=3, spent=0, before=31872, after=31872, verified=True)
    if case == "prior_debit":
        prior.update(spent=156, after=31716)
    if case == "rollover":
        prior.update(day="2020-01-01")
    if case == "inconsistent":
        prior.update(after=31846)
    write_json(path, prior if case != "changed" else dict(prior, spent=156, after=31716))
    if case == "unsteady":
        prices = iter([26, 104])
        monkeypatch.setattr(ref, "quote", lambda *args: next(prices))
    with pytest.raises(RuntimeError):
        ref.confirm_after_battles(shop, prior, path=path)
    assert not shop.clicks


CLEAR = {
    "mode": "farm_hard",
    "outcome": "completed",
    "team": 1,
    "max_floor": 5,
    "entry_starlight": 500,
    "last_map_starlight": 570,
    "modules_before": 15,
    "modules_after": 10,
}


def test_only_real_clears_rotate_and_only_verified_balances_launch_endless():
    assert farm.next_launch(CLEAR) == ("farm_hard", 2)
    assert farm.next_launch(dict(CLEAR, team=2)) == ("farm_hard", 1)
    assert farm.next_launch(dict(CLEAR, entry_starlight=1040, last_map_starlight=1100)) == ("endless_15f", 3)
    for patch in (
        dict(outcome="running"),
        dict(outcome="timeout"),
        dict(max_floor=4),
        dict(modules_after=9),
        dict(modules_after=15),
        dict(modules_after=None),
        dict(last_map_starlight=5500),
    ):
        assert farm.next_launch(CLEAR | patch) is None


def test_farm_review_includes_first_floor_and_excludes_guessed_purchases(tmp_path):
    book = DecisionLedger(tmp_path)
    book.record(1, "route", direction=None)
    book.record(1, "pack_exit", title="A", left_screen=False)
    book.record(1, "shop_open", amount=2000)
    book.record(1, "purchase", before=2000, after=None)
    for floor in range(2, 6):
        book.record(floor, "route", direction="M")
    events = [
        {"floor": 1, "elapsed_sec": 30, "battle_restarts": 0},
        {"floor": 4, "elapsed_sec": 50, "battle_restarts": 1, "stalled": True},
    ]
    s = dict(CLEAR, elapsed_sec=100, battle_total_time=80, battle_events=events)
    report = review_cycle(tmp_path, s)
    assert len(report["decisions"]) == 5
    assert report["slowest_battle"]["floor"] == 4
    assert report["stalls"] == report["restarts"] == report["route_fallbacks"] == report["unconfirmed_debits"] == 1
    assert report["decisions"][0]["shops"][0]["purchase"]["spent"] == 0
    assert report["battle_percent"] == 80
    assert read_json(tmp_path / "cycle_review.json") == report
    assert review_cycle(tmp_path, dict(s, outcome="running")) == {}


@pytest.mark.parametrize("schedule", ["disabled", "pending", "complete"])
def test_return_to_lobby_reviews_before_topping_up_even_when_stopping(tmp_path, monkeypatch, schedule):
    monkeypatch.setattr(farm.loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(farm, "free_lobby", lambda stamp: stamp == 1)
    # Keep the 05:00 reset and the installed timer outside this simulated lobby.
    monkeypatch.setattr(farm.daily_schedule, "enabled", lambda: schedule != "disabled")
    monkeypatch.setattr(farm.daily_schedule, "DailyPlan", lambda: SimpleNamespace(status=lambda: schedule))
    calls = []
    monkeypatch.setattr(farm, "complete_daily_refills", lambda: calls.append(read_json(tmp_path / "cycle_review.json")))
    write_json(tmp_path / "cycle_summary.json", dict(CLEAR, modules_after=9))
    assert farm.follow(tmp_path, 0) == 0 and not calls
    assert farm.follow(tmp_path, 1) == 0
    review = read_json(tmp_path / "cycle_review.json")
    assert review["outcome"] == "completed" and review["stalls"] is None
    assert calls == ([] if schedule == "pending" else [review])


@pytest.mark.parametrize("mode", ["farm_hard", "endless_15f"])
def test_coordinator_keeps_newer_child_review_without_rescanning(tmp_path, monkeypatch, mode):
    from scripts.ops import mirror_report, mirror_review

    summary = dict(CLEAR, mode=mode, max_floor=5 if mode == "farm_hard" else 15,
                   modules_after=9, scores={1: 4, 2: 7})
    write_json(tmp_path / "cycle_summary.json", summary)
    analyze = mirror_report.analyze
    monkeypatch.setattr(mirror_report, "analyze", lambda *a, **kw: {
        **analyze(*a, **kw), "new_field": {"gift": "明镜止水"},
    })
    report = review_cycle(tmp_path, summary)
    path = tmp_path / "cycle_review.json"
    timestamp = path.stat().st_mtime_ns
    assert report["new_field"]["gift"] == "明镜止水" and report["review_key"]
    monkeypatch.setattr(mirror_report, "analyze", analyze)
    monkeypatch.setattr(mirror_report, "turn_evidence", lambda _: pytest.fail("second log scan"))
    monkeypatch.setattr(mirror_report, "compact_decisions", lambda *a, **kw: pytest.fail("second decision scan"))
    if mode == "farm_hard":
        monkeypatch.setattr(farm.loop, "LOOP_DIR", tmp_path)
        monkeypatch.setattr(farm, "free_lobby", lambda stamp: False)
        assert farm.follow(tmp_path, 0) == 0
    else:
        mirror_review.save_case(tmp_path, read_json(tmp_path / "cycle_summary.json"), None)
        assert read_json(tmp_path / "review-case.json")["outcome"] == "completed"
    assert read_json(path) == report and path.stat().st_mtime_ns == timestamp


@pytest.mark.parametrize("change", [
    "summary", "ledger", "log", "heartbeat", "receipt", "lobby", "malformed", "modified", "legacy", "removed",
])
def test_recheck_changed_evidence_before_using_a_review(tmp_path, monkeypatch, change):
    from scripts.ops import mirror_report

    summary = CLEAR.copy()
    log = tmp_path.with_suffix(".log")
    log.write_text("start")
    path = tmp_path / "cycle_review.json"
    initial = review_cycle(tmp_path, summary)
    if change == "summary":
        summary["modules_after"] = 9
    elif change == "ledger":
        DecisionLedger(tmp_path).record(1, "route", direction="M")
    elif change == "log":
        log.write_bytes(b"[ExtremeBattle F5 T1] cols=7 (wave=1/1 game_turn=1)\n")
    elif change == "heartbeat":
        write_json(tmp_path / "last_progress.json", {"floor": 5})
    elif change in {"receipt", "lobby"}:
        (tmp_path / ("verified_reward.png" if change == "receipt" else "lobby_after.png")).touch()
    elif change == "malformed":
        path.write_text("[")
    elif change == "modified":
        write_json(path, dict(initial, review=["invalid"]))
    elif change == "legacy":
        write_json(path, {k: v for k, v in initial.items() if k != "review_key"})
    else:
        log.unlink()
    calls = []
    analyze = mirror_report.analyze
    monkeypatch.setattr(mirror_report, "analyze", lambda *a, **kw: calls.append(1) or analyze(*a, **kw))
    checked = review_cycle(tmp_path, summary, reuse=True)
    assert checked == read_json(path) and checked["review"] != ["invalid"]
    assert checked["resources"]["modules_after"] == summary["modules_after"]
    assert review_cycle(tmp_path, summary, reuse=True) == checked
    assert calls == [1]
    if change == "log":
        assert checked["turn_evidence"]["5"]["readable"] == 1


def test_review_read_during_evidence_change_does_not_seed_reuse(tmp_path, monkeypatch):
    from scripts.ops import mirror_report

    stamps = iter([[], ["new"], ["new"], ["new"]])
    monkeypatch.setattr(mirror_report, "_review_sources", lambda _: next(stamps))
    assert "review_key" not in review_cycle(tmp_path, CLEAR)
    assert review_cycle(tmp_path, CLEAR, reuse=True)["review_key"]


def test_verified_single_edge_skips_shop_ocr_and_scoring(monkeypatch, tmp_path):
    from tasks.mirror import search_road as roads
    from tasks.mirror.mirror import Mirror

    book = DecisionLedger(tmp_path)
    advisor = SimpleNamespace(
        is_enabled=True, decision_ledger=book, choose_next_node=lambda **kw: pytest.fail("unneeded")
    )
    frame = Image.new("RGB", (2560, 1440))
    monkeypatch.setattr(roads.cfg, "set_win_size", 1440)
    monkeypatch.setattr(roads.cfg, "mirror_keyboard_navigation", True)
    monkeypatch.setattr(roads.cfg, "mirror_keyboard_simple_pathfinding", True)
    monkeypatch.setattr(roads.auto, "screenshot", frame)
    monkeypatch.setattr(roads.auto, "take_screenshot", lambda **kw: frame)
    monkeypatch.setattr(roads.auto, "find_element", lambda *a, **kw: (420, 700))
    monkeypatch.setattr(roads.auto, "find_text_element", lambda *a, **kw: pytest.fail("unneeded"))
    monkeypatch.setattr(roads, "identify_nodes", lambda *a, **kw: [("shop", (940, 700))])
    monkeypatch.setattr(roads, "identify_road", lambda *a, **kw: [(1, roads.Row.MID, roads.Row.MID)])
    mirror = SimpleNamespace(
        floor=2,
        expert_advisor=advisor,
        endless_mode=False,
        mirror_map=SimpleNamespace(enter_next_node=lambda direction: direction == "M"),
    )
    assert Mirror.search_road(mirror)
    assert book.floors[2]["routes"][0]["path"] == ["shop"]
    assert book.floors[2]["routes"][0]["enter_clicked"]


def test_handoff_waits_for_old_supervisor(tmp_path, monkeypatch):
    import subprocess
    import sys

    monkeypatch.setattr(farm, "OPS", tmp_path)
    monkeypatch.setattr(farm.loop, "STATE_PATH", tmp_path / "state.json")
    write_json(farm.loop.STATE_PATH, {"phase": "PAUSED"})
    run = tmp_path / "farm_sample"
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(.3)"]) as old:
        monkeypatch.setattr(sys, "argv", ["farm_chain", "--after", str(run), "--wait-pid", str(old.pid)])
        monkeypatch.setattr(farm, "follow", lambda path, stamp: (path, old.poll()))
        assert farm.main() == (run, 0)


def test_farm_holds_daily_gate_until_the_child_owns_the_runner(tmp_path, monkeypatch):
    """The free conversion timer previously won both locks between Popen and child startup."""
    import fcntl
    import os

    from scripts.ops import inspect_screen
    from scripts.ops import run_mirror_cycle as cycle

    ops = tmp_path / "logs" / "ops"
    folder = ops / "mirror_loop"
    folder.mkdir(parents=True)
    source = ops / "farm_prior"
    source.mkdir()
    write_json(source / "cycle_summary.json", CLEAR)
    monkeypatch.setattr(farm, "OPS", ops)
    monkeypatch.setattr(farm.loop, "LOOP_DIR", folder)
    monkeypatch.setattr(cycle, "ROOT", tmp_path)
    monkeypatch.setattr(farm, "free_lobby", lambda stamp: True)
    monkeypatch.setattr(farm, "still_authorized", lambda stamp: True)
    monkeypatch.setattr(farm, "complete_daily_refills", lambda: None)
    monkeypatch.setattr(farm.daily_schedule, "enabled", lambda: False)
    monkeypatch.setattr(inspect_screen, "collect_processes", lambda: {"ops_runners": []})
    calls = []

    def start(cmd, **kw):
        # A duplicate has the same lock lifetime as a passed descriptor after exec.
        if "--farm-gate-fd" not in cmd:
            return None
        fd = int(cmd[cmd.index("--farm-gate-fd") + 1])
        assert kw["pass_fds"] == (fd,) and cmd[cmd.index("--team") + 1] == "2"
        return os.dup(fd)

    def available(path):
        with path.open("a") as attempt:
            try:
                fcntl.flock(attempt, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    def pending(args, lock):
        calls.append("daily")
        assert available(folder / "loop.lock") and not available(ops / "mirror-runner.lock")
        return False

    def exited(dest, fd):
        assert not available(folder / "loop.lock")
        args = SimpleNamespace(mode="farm_hard", team=2, farm_gate_fd=fd, out_dir=None)
        assert cycle._run_exclusively(args) == os.EX_TEMPFAIL
        assert available(folder / "loop.lock") and available(ops / "mirror-runner.lock")
        stop = dict(mode="farm_hard", team=2, outcome="stopped_low_modules", modules_before=9)
        write_json(dest / "cycle_summary.json", stop)
        return {}

    monkeypatch.setattr(farm.subprocess, "Popen", start)
    monkeypatch.setattr(farm, "finished_child", exited)
    monkeypatch.setattr(farm.daily_schedule, "before_mirror", pending)
    monkeypatch.setattr(cycle, "_run_cycle", lambda args: pytest.fail("daily must go first"))
    assert farm.follow(source, 1) == 0 and calls == ["daily"]


@pytest.mark.parametrize("case", ["closed", "other", "wrong_mode", "stdio"])
def test_farm_gate_rejects_unrelated_descriptors_without_input(tmp_path, monkeypatch, case):
    import os

    from scripts.ops import inspect_screen
    from scripts.ops import run_mirror_cycle as cycle

    folder = tmp_path / "logs" / "ops" / "mirror_loop"
    folder.mkdir(parents=True)
    gate = folder / "loop.lock"
    gate.touch()
    monkeypatch.setattr(cycle, "ROOT", tmp_path)
    monkeypatch.setattr(inspect_screen, "collect_processes", lambda: {"ops_runners": []})
    monkeypatch.setattr(farm.daily_schedule, "before_mirror", lambda *a: pytest.fail("foreign gate"))
    mode = "endless_15f" if case == "wrong_mode" else "farm_hard"
    with (folder / "other" if case == "other" else gate).open("a") as other:
        fd = -1 if case == "closed" else 2 if case == "stdio" else other.fileno()
        assert cycle._run_exclusively(SimpleNamespace(mode=mode, farm_gate_fd=fd)) == os.EX_TEMPFAIL
        assert os.fstat(other.fileno())
