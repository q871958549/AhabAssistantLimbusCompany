"""The third attempt has already begun. Old wave 3 is not the surviving HUD."""

from types import SimpleNamespace

import pytest

from scripts.ops import mirror_repair as rr
from scripts.ops.mirror_state import write_json


def archive(tmp_path, monkeypatch):
    from scripts.ops import mirror_dawn_handoff as dawn

    source = tmp_path / "farm_20261229_131058"
    source.mkdir()
    monkeypatch.setattr(rr, "OPS", tmp_path)
    monkeypatch.setattr(rr, "STATE", tmp_path / "receipts")
    monkeypatch.setattr(rr, "game_start", lambda: 100)
    monkeypatch.setattr(rr, "now", lambda: 3500)
    event = dict(
        floor=5,
        last_wave_turn=[3, 3, 15],
        unconfirmed_wave_turn=[1, 3, 1],
        last_restart_from=[3, 3, 17],
        battle_restarts=1,
        verified_advances=30,
        attempt_advances=14,
        wave_resyncs=0,
        last_advance_age_sec=98.8,
        hard_limit_remaining_sec=0,
        deadline_reached=True,
        deadline_kind="hard_limit",
        elapsed_sec=1800.4,
        stalled=True,
        recent_wave_turns=[[3, 3, 14], [3, 3, 15], [1, 3, 1]],
        wave_rosters=[
            dict(attempt=a, wave=w, first_turn=t, last_turn=t + 2, first_visible=7, last_visible=1 if w == 3 else 7)
            for a in (1, 2)
            for w, t in ((1, 1), (2, 6), (3, 13))
        ],
    )
    info = dict(
        mode="farm_hard",
        team=2,
        floor=5,
        preset="value",
        source=source.name,
        attempt=1,
        modules_before=77,
        entry_starlight=620,
        started_at=200,
        interrupted_at=3400,
        last_scene="battle",
        last_wave_turn=[3, 3, 15],
        last_progress_at=3340,
    )
    row = dict(
        floor=5,
        pack_exit=dict(title=dawn.PACK, left_screen=True),
        last_pack=dict(candidate=dawn.PACK, refresh=False),
        last_route=dict(path=["boss"], enter_clicked=True),
    )
    summary = dict(
        mode="farm_hard",
        team=2,
        formation_number=2,
        farm_policy="dual-v3",
        starlight_preset="value",
        max_floor=5,
        start_floor=0,
        opening_cost=30,
        modules_before=77,
        entry_starlight=620,
        gift_systems=["bleed", "charge"],
        interrupted_at=3400,
        outcome="stuck_battle_timeout",
        owned_gifts=["明日的运势"],
        trial_ledger={"base_power": 1},
        battle_events=[event],
        floor_decisions=[row],
    )
    h = dict(
        scene="battle",
        floor=5,
        detail="floor 5 turn_submit #36",
        started_at=200,
        last_progress_at=3340,
        modules_before=77,
        battle=dict(event),
    )
    return dawn, source, summary, h, info


@pytest.mark.parametrize(
    "change",
    [
        "ok",
        "replayed",
        "team",
        "deadline",
        "old",
        "new_game",
        "partial",
        "wave",
        "miss",
        "map",
        "stage",
        "terminal",
        "no_card",
        "different_pack",
        "shop",
        "balance",
        "count",
        "clock",
        "missing",
        "late",
        "moved",
        "pause",
        "early",
    ],
)
def test_only_pending_first_turn_after_confirmed_dawn_loss(tmp_path, monkeypatch, change):
    dawn, source, s, h, info = archive(tmp_path, monkeypatch)
    old = s["battle_events"][0]
    if change == "replayed":
        info["attempt"] = 2
    if change == "team":
        s["team"] = 1
    if change == "deadline":
        old["deadline_kind"] = "stage_timeout"
    if change == "old":
        monkeypatch.setattr(rr, "now", lambda: 5500)
    if change == "new_game":
        monkeypatch.setattr(rr, "game_start", lambda: 3450)
    if change == "partial":
        old["unconfirmed_wave_turn"] = None
    if change == "wave":
        old["last_wave_turn"] = [2, 3, 15]
    if change == "miss":
        h["battle"]["unconfirmed_wave_turn"] = [1, 3, 2]
    if change == "map":
        h["scene"] = "mirror_map"
    if change == "stage":
        old["recent_wave_turns"].pop()
    if change == "terminal":
        old["exit_scene"] = "reward_card"
    if change == "no_card":
        s["owned_gifts"] = []
    if change == "different_pack":
        s["floor_decisions"][-1]["pack_exit"]["title"] = "DAWN?"
    if change == "shop":
        s["floor_decisions"][-1]["last_route"]["path"] = ["shop"]
    if change == "balance":
        s["modules_before"] = 19
    if change == "count":
        old["battle_restarts"] = 0
    if change == "clock":
        old["hard_limit_remaining_sec"] = 9
    if change == "missing":
        old["wave_rosters"].pop()
    if change == "late":
        h["last_progress_at"] = 3000
    if change == "moved":
        h["battle"]["last_wave_turn"] = [3, 3, 14]
    if change == "pause":
        info["skip_skill_floor"] = 5
    if change == "early":
        old["last_restart_from"] = [1, 3, 3]
    plan = dawn.evidence(source, s, h, info)
    assert bool(plan) == (change == "ok")
    if plan:
        assert plan["previous"] == [3, 3, 15] and plan["observed"] == [1, 3, 2] and plan["origin"] == source.name
        assert info["last_wave_turn"] == [3, 3, 15]


def test_restart_does_not_extend_old_ticket(tmp_path, monkeypatch):
    dawn, source, s, h, info = archive(tmp_path, monkeypatch)
    monkeypatch.setattr(rr, "now", lambda: 23400)
    earlier = dict(kind="encounter_reward", origin="farm_20261228_214416", game=100, floor=3, team=2)
    rec = dict(
        repair=earlier,
        floor=3,
        resumed_scene="mirror_map",
        confirmed_at=190,
        team=2,
        entry_starlight=620,
        modules_before=77,
        source="farm_20261229_124743",
    )
    s.update(recovery=rec, start_floor=3, opening_cost=0, advisor_source=rec["source"])
    write_json(source / "recovery.json", rec)
    assert not dawn.evidence(source, s, h, info)
    rr.STATE.mkdir()
    write_json(rr._path(earlier), dict(target=source.name, checkpoint=dict(repair=earlier), at=189))
    assert dawn.evidence(source, s, h, info)["origin"] == earlier["origin"]
    monkeypatch.setattr(rr, "game_start", lambda: 99)
    assert not dawn.evidence(source, s, h, info)


def test_reserved_landing_restores_only_matching_live_turn(tmp_path, monkeypatch):
    from scripts.ops import mirror_recovery as rc

    dawn, source, s, h, info = archive(tmp_path, monkeypatch)
    out = tmp_path / "farm_20261229_191040"
    out.mkdir()
    write_json(source / "cycle_summary.json", s)
    write_json(source / "last_progress.json", h)
    monkeypatch.setattr(rc, "_describe_interruption", lambda *a: dict(info))
    monkeypatch.setattr(rr, "_owned", lambda *a: True)
    monkeypatch.setattr(dawn, "verify", lambda *a: True)
    monkeypatch.setattr(rc, "check_screen", lambda *a: None)
    monkeypatch.setattr(rc.time, "time", lambda: 3501)
    resume = rr.consider(source, s, h, info, 2)
    assert resume["attempt"] == 1 and "repair" in resume
    assert rr.land(source, out, resume, {"display": ":2"}, ":2", None, None, 20) == (True, 77)
    assert resume["resumed_scene"] == "battle" and resume["verified_hud"] == ["WAVE 1/3", 2]
    assert resume["last_wave_turn"] == [3, 3, 15]
    advisor = SimpleNamespace(trial_ledger={"base_power": 0}, owned_gifts=[])
    advisor.record_acquired_gift = lambda gift, **kw: advisor.owned_gifts.append(gift)
    assert not rr.restore(advisor, source, out, dict(resume, verified_hud=["WAVE 1/3", 1]))
    assert rr.restore(advisor, source, out, resume)
    assert advisor.owned_gifts == s["owned_gifts"] and advisor.confirmed_pack == (5, dawn.PACK)
    with pytest.raises(rc.RecoveryDenied):
        rr.consider(source, s, h, info, 2)


@pytest.mark.parametrize(
    "change",
    [
        "ok",
        "first",
        "second",
        "game",
        "popup",
        "button",
        "owner",
        "gear",
        "turn",
        "different",
        "other",
        "floor",
        "name",
        "confidence",
        "shared",
    ],
)
def test_two_independent_idle_selections_with_same_enemies_and_roster(tmp_path, monkeypatch, change):
    import numpy as np

    from scripts.ops import mirror_recovery as rc

    dawn, source, s, h, info = archive(tmp_path, monkeypatch)
    info["repair"] = dawn.evidence(source, s, h, info)
    words = [
        ("WAVE", 57, 75),
        ("1/3", 143, 74),
        ("TURN", 57, 147),
        ("2", 142, 146),
        ("菲利普", 849, 717),
        ("萨尔瓦多", 1038, 806),
        ("胜率", 2016, 1091),
        ("伤害", 2016, 1169),
    ]

    def screen():
        return dict(
            source="live_display",
            display=":2",
            display_alive=True,
            image_size=[2560, 1440],
            scene="battle",
            processes=dict(ops_runners=[], limbus=[1]),
            ocr_items=[dict(text=t, cx=x, cy=y, score=0.99) for t, x, y in words],
        )

    pair = [screen(), screen()]
    if change == "first":
        pair[0]["scene"] = "reward"
    if change == "second":
        pair[1]["wave_hint"] = "WAVE 3/3"
    if change == "button":
        pair[0]["ocr_items"].pop()
    if change == "turn":
        pair[1]["ocr_items"][3]["text"] = "1"
    if change == "name":
        pair[1]["ocr_items"][4]["text"] = "尤娜"
    if change == "floor":
        pair[1]["floor_hint"] = 4
    if change == "confidence":
        pair[1]["ocr_items"][3]["score"] = 0.78
    if change == "popup":
        pair[0]["danger_flags"] = ["放弃"]
    if change == "other":
        pair[1]["processes"]["ops_runners"] = [9]
    checks = iter([change != "owner", change != "game"])
    monkeypatch.setattr(rr, "_owned", lambda *a: next(checks))
    monkeypatch.setattr(rr, "_sample", lambda *a: pair.pop(0))
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[:, ::2] = 255
    cells = [(frame, {}), (frame if change == "shared" else frame.copy(), {"x": 2} if change == "different" else {})]
    if change == "gear":
        cells[-1] = None
    monkeypatch.setattr(dawn, "_board", lambda *a: cells.pop(0))
    if change in ("popup", "other"):
        with pytest.raises(rc.RecoveryDenied):
            dawn.verify(info, ":2", tmp_path, screen())
    else:
        assert dawn.verify(info, ":2", tmp_path, screen()) is (change == "ok")


def test_unverified_board_never_consumes_receipt(tmp_path, monkeypatch):
    from scripts.ops import mirror_recovery as rc

    dawn, source, s, h, info = archive(tmp_path, monkeypatch)
    monkeypatch.setattr(dawn, "preflight", lambda info: False)
    with pytest.raises(rc.RecoveryDenied):
        rr.consider(source, s, h, info, 2)
    assert not rr.STATE.exists()
    monkeypatch.setattr(dawn, "preflight", lambda info: True)
    proposal = rr.consider(source, s, h, info, 2)
    out = tmp_path / "farm_20261229_191040"
    out.mkdir()
    monkeypatch.setattr(rr, "_owned", lambda *a: True)
    monkeypatch.setattr(rc, "check_screen", lambda *a: None)
    monkeypatch.setattr(dawn, "verify", lambda *a: False)
    with pytest.raises(rc.RecoveryDenied):
        rr.land(source, out, proposal, {"display": ":2"}, ":2", None, None, 20)
    assert not rr.STATE.exists() and not (out / "recovery.json").exists()


@pytest.mark.parametrize("case", ["ok", "other", "weak", "multiple", "missing"])
def test_animated_names_need_independent_local_read(monkeypatch, case):
    import numpy as np

    from scripts.ops import inspect_screen
    from scripts.ops import mirror_dawn_handoff as dawn

    first = [dict(text="菲利管" if case == "other" else "菲利普", score=0.72 if case == "weak" else 0.996)]
    names = iter(
        [first * 2 if case == "multiple" else first, [] if case == "missing" else [dict(text="萨尔瓦多", score=0.99)]]
    )
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda *a, **kw: next(names))
    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    assert dawn._names(frame) is (case == "ok")


@pytest.mark.parametrize(
    "case", ["ok", "marker", "foreign", "wrong", "advanced", "one", "stale", "unrelated", "symlink", "empty"]
)
def test_only_two_matching_passive_refusal_images_can_bridge(tmp_path, monkeypatch, case):
    import os

    from scripts.ops import mirror_recovery as rc

    dawn, source, s, h, info = archive(tmp_path, monkeypatch)
    info.update(repair=dawn.evidence(source, s, h, info))
    prior = tmp_path / "farm_20261229_191040"
    prior.mkdir()
    out = tmp_path / "farm_20261229_192020"
    out.mkdir()
    saved = dict(
        mode="farm_hard",
        team=2,
        outcome="recovery_denied",
        error_detail="黎明再战现场已变化",
        timestamp="2026-12-29 19:10:42",
    )
    if case == "wrong":
        saved["error_detail"] = "unrelated"
    if case == "foreign":
        saved["team"] = 1
    if case == "marker":
        saved["recovery"] = {"attempt": 1}
    for i in (1, 2):
        p = prior / f"recover_dawn_{i}.png"
        p.write_bytes(bytes([i]))
        t = 3310 if case == "stale" else 3490 + i
        os.utime(p, (t, t))
    write_json(prior / "cycle_summary.json", saved)
    os.utime(prior / "cycle_summary.json", (3493, 3493))
    if case == "advanced":
        (prior / "last_progress.json").touch()
    if case == "one":
        p.unlink()
    if case == "symlink":
        p.unlink()
        p.symlink_to(prior / "recover_dawn_1.png")
    if case == "unrelated":
        (tmp_path / "farm_20261229_191055").mkdir()
    if case == "empty":
        p.write_bytes(b"")
    if case == "ok":
        assert rr.preflight_balance(source, out, info) is None
    else:
        with pytest.raises(rc.RecoveryDenied):
            rr.preflight_balance(source, out, info)


@pytest.mark.parametrize("case", ["ok", "changed", "unreadable", "move", "claimed"])
def test_archived_and_live_pairs_need_same_cards_and_health(tmp_path, monkeypatch, case):
    from scripts.ops import mirror_dawn_handoff as dawn

    old = tmp_path / "prior"
    out = tmp_path / "current"
    monkeypatch.setattr(rr, "_owned", lambda *a: True)
    monkeypatch.setattr(dawn, "refused", lambda *a: case != "claimed")
    monkeypatch.setattr(rr, "_sample", lambda *a: {})
    monkeypatch.setattr(dawn, "_panel", lambda *a: True)
    monkeypatch.setattr(dawn, "_stable", lambda a, b: a == b)

    def board(path):
        if path.parent == old:
            if case == "unreadable":
                return None
            return "A"
        if case == "move" and path.name.endswith("1.png"):
            return "B"
        return "B" if case == "changed" else "A"

    monkeypatch.setattr(dawn, "_board", board)
    assert dawn.verify({}, ":2", out, {}, old) is (case == "ok")


@pytest.mark.parametrize(
    "fraction,score,ok", [("1/3", 0.8341, True), ("1/3", 0.51, False), ("2/3", 0.999, False), ("1/1", 0.98, False)]
)
def test_full_frame_fraction_is_a_candidate_only(fraction, score, ok):
    from scripts.ops import mirror_dawn_handoff as dawn

    rows = [("WAVE", 57, 75, 0.994), (fraction, 143, 74, score), ("TURN", 57, 147, 0.993), ("2", 142, 146, 0.91)]
    screen = dict(image_size=[2560, 1440], ocr_items=[dict(text=t, cx=x, cy=y, score=c) for t, x, y, c in rows])
    assert dawn._header(screen) is ok
    screen["ocr_items"][0]["text"] = "ENEMY"
    assert not dawn._header(screen)


@pytest.mark.parametrize(
    "words,score,ok",
    [
        (["WAVE", "1/3"], 0.998, True),
        (["WAVE", "1/3"], 0.907, False),
        (["ENEMY", "1/3"], 0.99, False),
        (["WAVE", "3/3"], 0.998, False),
        (["1/3"], 0.999, False),
        (["WAVE", "1/3", "2/3"], 0.999, False),
    ],
)
def test_independent_wave_crop_never_accepts_a_competing_read(monkeypatch, words, score, ok):
    import numpy as np

    from scripts.ops import inspect_screen
    from scripts.ops import mirror_dawn_handoff as dawn

    def scan(img, **kw):
        assert img.size == (412, 168)
        return [dict(text=t, score=score) for t in words]

    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", scan)
    assert dawn._wave(np.zeros((1440, 2560, 3), dtype=np.uint8)) is ok


def test_new_farm_policy_keeps_dawn_recovery_compatible(tmp_path, monkeypatch):
    dawn, source, s, h, info = archive(tmp_path, monkeypatch)
    s["farm_policy"] = "dual-v4"
    assert dawn.evidence(source, s, h, info)["observed"] == [1, 3, 2]
    s["farm_policy"] = "unrelated"
    assert dawn.evidence(source, s, h, info) is None
