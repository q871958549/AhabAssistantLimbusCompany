"""An early pass animation can request an empty-entrance read. It can never authorize a purchase."""

from __future__ import annotations

import os

import pytest

from scripts.ops import mirror_animated_balance as anim
from scripts.ops import mirror_credit as credit
from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_state import read_json, write_json


def row(text, x, y):
    return dict(text=text, cx=x, cy=y, score=0.99)


def clear(run):
    summary = dict(
        mode="farm_hard",
        team=2,
        formation_number=2,
        farm_policy="dual-v4",
        gift_systems=["bleed", "charge"],
        outcome="completed",
        max_floor=5,
        start_floor=0,
        entry_starlight=1038,
        last_map_starlight=1093,
        opening_cost=30,
        modules_before=25,
        modules_after=20,
        starlight_preset="value",
        telemetry=dict(defeats=0, hopeless_aborts=0),
    )
    beat = dict(floor=5, started_at=101, last_progress_at=500, modules_before=25)
    for key, t in zip(anim.FILES, (100, 150, 501, 507, 510, 510.45, 516, 517)):
        path = run / key
        if key == "last_progress.json":
            write_json(path, beat)
        elif key == "cycle_summary.json":
            write_json(path, summary)
        else:
            path.write_bytes(key.encode())
        os.utime(path, (t, t))
    return summary


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "late",
        "conflict",
        "signed",
        "plausible",
        "scene",
        "low",
        "no_delta",
        "withdraw",
        "opening",
        "wrong_game",
        "wrong_lobby",
        "new_frame",
        "active",
        "price",
        "changed",
        "zero",
        "item",
        "modal",
        "frozen",
        "crossing",
        "missing",
        "module_floor",
        "different_team",
        "recovery",
        "already_known",
        "wrong_run",
        "duplicate",
    ],
)
def test_candidate_only_with_early_moving_counter_and_paid_clear(tmp_path, monkeypatch, fault):
    root = tmp_path / "farm_20261231_234504"
    root.mkdir()
    s = clear(root)
    if fault == "late":
        os.utime(root / "reward_after_receipt.png", (514, 514))
    if fault == "missing":
        (root / "reward_pending_total.png").unlink()
    for key, k, v in [
        ("active", "outcome", "running"),
        ("different_team", "formation_number", 3),
        ("recovery", "recovery", {"floor": 2}),
        ("already_known", "starlight_after", 1167),
        ("module_floor", "modules_after", 19),
        ("changed", "modules_before", 27),
    ]:
        if fault == key:
            s[k] = v
            write_json(root / "cycle_summary.json", s)
            os.utime(root / "cycle_summary.json", (517, 517))
    offer = [row("星芒", 995, 874), row("129", 993, 940), row("120", 1936, 729)]
    award = [
        row("探索完成", 473, 257),
        row("获得奖励", 1281, 503),
        row("确认", 1311, 944),
        row("100%", 470, 1075),
        row("5层[HARD]", 471, 843),
        row("总进度", 474, 974),
        row("120", 1310, 749),
    ]
    late = [
        row("探索完成", 473, 257),
        row("通行证等级提升", 1279, 505),
        row("通行证经验", 1172, 656),
        row("确认", 1310, 941),
        row("5层[HARD]", 471, 843),
        row("总进度", 474, 974),
        row("100%", 470, 1075),
        row("星芒奖励", 2175, 357),
        row("总拥有量", 2141, 886),
        row("129", 2175, 659),
        row("771", 2048, 974),
    ]
    if fault == "conflict":
        offer[1]["text"] = "128"
    if fault == "signed":
        late[-1]["text"] = "=771"
    if fault == "plausible":
        late[-1]["text"] = "1080"
    if fault == "low":
        late[-2]["score"] = 0.68
    if fault == "duplicate":
        late.append(dict(late[-1]))
    if fault == "scene":
        late[4]["text"] = "4层[HARD]"
    if fault == "modal":
        late.append(row("确认购买", 888, 513))
    if fault == "frozen":
        late[-1]["text"] = "0"
    if fault == "no_delta":
        late.pop(-2)
    if fault == "item":
        award[-1]["text"] = "60"
    if fault == "crossing":
        offer[1]["text"] = late[-2]["text"] = "58"

    def ocr(p):
        if fault == "new_frame" and p.name == "lobby_after.png":
            (root / "reward_offer.png").write_bytes(b"modified")
        return {"reward_offer": offer, "reward_pending_total": award, "reward_after_receipt": late}.get(p.stem, []), (
            2560,
            1440,
        )

    monkeypatch.setattr(credit, "_ocr", ocr)
    monkeypatch.setattr(credit, "_zero_star_counter", lambda *a: fault != "zero")
    monkeypatch.setattr(
        credit,
        "_lobby_modules",
        lambda p, frame, n: fault != "wrong_lobby" and n == (25 if p.stem == "lobby_before" else 20),
    )
    monkeypatch.setattr(credit, "_claim_price", lambda p, frame, n: fault != "price" and n == 5)
    monkeypatch.setattr(credit, "_archived_opening", lambda *a: fault != "opening")
    monkeypatch.setattr(credit, "_offer_region", lambda p, box, **kw: ["129"] if box[0] == 2080 else ["120"])
    if fault == "wrong_run":
        s = dict(s, entry_starlight=1039)
    if fault == "withdraw":
        s = dict(s, modules_after=25)
    original = read_json(root / "cycle_summary.json")
    assert credit.farm_debit_balance(root, s, 123 if fault == "wrong_game" else 50) == (1167 if fault == "ok" else None)
    assert read_json(root / "cycle_summary.json") == original
    assert not (root / "push_ready.json").exists()


@pytest.mark.parametrize("value", [771, 1038, 1099, 1166, 1167, 1168])
def test_live_menu_must_match_full_predicted_balance(tmp_path, monkeypatch, value):
    s = clear(tmp_path)
    monkeypatch.setattr(recovery, "check_screen", lambda page: None)
    monkeypatch.setattr(recovery, "empty_menu_value", lambda *a, **kw: value)
    if value == 1167:
        assert recovery.check_empty_entrance(s, {}, debit_balance=1167) == 1167
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.check_empty_entrance(s, {}, debit_balance=1167)


@pytest.mark.parametrize("case", ["confirmed", "conflict", "source", "begun", "daily", "missing", "changed"])
def test_counting_clear_only_hands_off_after_live_proof(tmp_path, monkeypatch, case):
    from types import SimpleNamespace

    from scripts.ops import farm_chain as farm

    source = tmp_path / "farm_20261231_234504"
    source.mkdir()
    original = clear(source)
    loop = farm.loop
    monkeypatch.setattr(farm, "OPS", tmp_path)
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    loop.save_state(dict(phase="PAUSED"))
    monkeypatch.setattr(farm, "free_lobby", lambda stamp: True)
    monkeypatch.setattr(farm, "review_cycle", lambda *a, **kw: {"review": "clear"})
    monkeypatch.setattr(farm, "complete_daily_refills", lambda: None)
    monkeypatch.setattr(farm, "check_full_boost_candidate", lambda *a: False)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 50)
    monkeypatch.setattr(anim, "estimate", lambda run, s, game: 1167 if (run, s, game) == (source, original, 50) else None)
    monkeypatch.setattr(farm.daily_schedule, "enabled", lambda: False)
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: True)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([], [123]))
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda games: True)
    monkeypatch.setattr(farm, "_inspect_game", lambda: ({}, 0))
    monkeypatch.setattr(recovery, "check_screen", lambda page: None)
    monkeypatch.setattr(recovery, "empty_menu_value", lambda *a, **kw: 1168 if case == "changed" else 1167)
    events = []
    monkeypatch.setattr(loop, "proceed", lambda: events.append("preflight") or 0)

    def child(argv, **kwargs):
        assert argv[argv.index("--check-after-debit") + 1] == str(source)
        assert argv[argv.index("--team") + 1] == "1"
        assert argv[argv.index("--min-modules") + 1] == "20"
        events.append("probe")
        target = tmp_path / argv[argv.index("--out-dir") + 1]
        if case == "daily":
            monkeypatch.setattr(farm.daily_schedule, "enabled", lambda: True)
            monkeypatch.setattr(farm.daily_schedule, "DailyPlan", lambda: SimpleNamespace(status=lambda: "pending"))
        if case == "begun":
            write_json(target / "last_progress.json", {"floor": 1})
        if case != "missing":
            src = "other" if case == "source" else source.name
            write_json(target / "push_ready.json", dict(source=src, balance=1166 if case == "conflict" else 1167))
        return SimpleNamespace(wait=lambda: 0, returncode=0)

    monkeypatch.setattr(farm.subprocess, "Popen", child)
    assert farm.follow(source, loop.STATE_PATH.stat().st_mtime_ns) == 0
    assert events == (["probe", "preflight"] if case == "confirmed" else ["probe"])
    assert read_json(source / "cycle_summary.json") == original
