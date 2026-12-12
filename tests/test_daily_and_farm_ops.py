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
    assert farm.next_launch(dict(CLEAR, entry_starlight=1040, last_map_starlight=1100)) == ("endless_15f", 2)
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


def test_return_to_lobby_reviews_before_topping_up_even_when_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(farm.loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(farm, "free_lobby", lambda stamp: stamp == 1)
    calls = []
    monkeypatch.setattr(farm, "complete_daily_refills", lambda: calls.append(read_json(tmp_path / "cycle_review.json")))
    write_json(tmp_path / "cycle_summary.json", dict(CLEAR, modules_after=9))
    assert farm.follow(tmp_path, 0) == 0 and not calls
    assert farm.follow(tmp_path, 1) == 0
    assert calls[0]["outcome"] == "completed" and calls[0]["stalls"] is None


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
