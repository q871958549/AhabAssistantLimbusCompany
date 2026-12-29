"""Only decline the identified optional floor on an already defeated Dawn encounter."""

from types import SimpleNamespace

import pytest

from scripts.ops import mirror_recovery as rc


def panel(title="黎明后贯穿而来之楼", stars=688):
    words = [
        ("正在探索第5层", 280, 210),
        (str(stars), 2074, 93),
        (title, 214, 269),
        ("平行叠加模式", 1282, 403),
        ("平行叠加模式当前可用。", 1268, 640),
        ("要应用平行叠加模式并进入下一层吗？", 1272, 724),
        ("取消", 1106, 943),
        ("确认", 1512, 940),
    ]
    return dict(
        source="live_display",
        display_alive=True,
        processes={"ops_runners": [], "limbus": [1]},
        display=":2",
        image_size=[2560, 1440],
        floor_hint=5,
        scene="mirror_map",
        ocr_total=len(words),
        ocr_items=[dict(text=t, cx=x, cy=y, score=0.98) for t, x, y in words],
    )


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "moved",
        "wrong",
        "weak",
        "other",
        "busy",
        "added",
        "stale",
        "session",
        "stars",
        "unknown",
        "low",
        "label",
        "duplicate",
    ],
)
def test_label_drift_needs_corroboration_and_clicks_cancel_only(monkeypatch, case):
    from scripts.ops import mirror_dawn_finish as ext

    first = panel()
    last = panel("黎明后贯穿而来之")
    if case == "moved":
        last["ocr_items"][-2]["cx"] += 9
    if case == "wrong":
        last["ocr_items"][2]["text"] = "别的卡包"
    if case == "weak":
        last["ocr_items"][-2]["score"] = 0.41
    if case == "other":
        last["ocr_items"][-3]["text"] = "是否购买？"
    if case == "busy":
        last["processes"]["ops_runners"] = [123]
    if case == "added":
        last["ocr_items"].append(dict(text="购买", cx=1261, cy=850, score=0.99))
        last["ocr_total"] += 1
    if case == "stars":
        last["ocr_items"][1]["text"] = "889"
    if case == "unknown":
        last["scene"] = "unknown"
    if case == "low":
        last["floor_hint"] = 3
    if case == "label":
        last["ocr_items"][2]["text"] = "黎明后贯穿而来之村"
    monkeypatch.setattr(rc.managed_display, "matches", lambda d: d == ":2")
    monkeypatch.setattr(rc.managed_display, "required", lambda: ":2")
    live = iter([first, last])
    monkeypatch.setattr(rc, "inspect_screen", lambda **kw: (next(live), 0))
    monkeypatch.setattr(ext, "exact_title", lambda *a: case != "stale")
    stamps = iter([100, 100 if case != "session" else 101])
    monkeypatch.setattr(rc, "current_game_start", lambda: next(stamps))
    clicks = []
    auto = SimpleNamespace(mouse_click=lambda *p: clicks.append(p), sleep=lambda _: None)
    m = SimpleNamespace(floor=5, hard_mode=True, endless_mode=False)
    if case == "duplicate":
        m._extension_declined = True
        monkeypatch.setattr(rc, "_extension_controls", lambda _: True)
        auto.screenshot = None
    if case == "ok":
        assert rc.decline_farm_extension(m, auto, expected=(ext.TITLE, 688))
    else:
        with pytest.raises(rc.RecoveryDenied):
            rc.decline_farm_extension(m, auto, expected=(ext.TITLE, 688))
    assert clicks == ([(1106, 943)] if case == "ok" else [])


@pytest.mark.parametrize("case", ["ok", "weak", "unknown", "wrong", "ambiguous"])
def test_title_crop_has_no_fuzzy_suffix_acceptance(tmp_path, monkeypatch, case):
    from PIL import Image

    from scripts.ops import inspect_screen
    from scripts.ops import mirror_dawn_finish as ext

    path = tmp_path / "choice.png"
    Image.new("RGB", (2560, 1440)).save(path)
    labels = [dict(text=ext.TITLE if case != "wrong" else "黎明后贯穿而来之楼", score=0.65 if case == "weak" else 0.96)]
    if case == "unknown":
        labels = []
    if case == "ambiguous":
        labels *= 2
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda *a, **kw: labels)
    assert ext.exact_title(path) is (case == "ok")


@pytest.mark.parametrize("case", ["ok", "lobby", "earlier", "later", "other", "room", "round", "wrong", "duplicate"])
def test_ending_belongs_to_dawn_third_wave_only(case):
    from scripts.ops import mirror_dawn_finish as ext

    events = [
        dict(
            seq=i,
            detail=f"floor 5 observed wave=3/3 game_turn={i + 8} #{i + 1}",
            scene="battle",
            floor=5,
            timestamp=1100 + i,
        )
        for i in range(7, 9)
    ]
    last = dict(seq=9, scene="battle", floor=5, timestamp=1120, detail="floor 5", duration_sec=1000)
    events.append(last)
    h = dict(
        scene="battle",
        detail="floor 5",
        floor=5,
        progress_seq=9,
        recent_transitions=events,
        last_progress_at=1120,
        started_at=120,
        modules_before=77,
    )
    if case == "lobby":
        h["scene"] = "lobby"
    if case == "earlier":
        last["timestamp"] = 1110
    if case == "later":
        last["timestamp"] = 1140
    if case == "other":
        events[-2]["detail"] = "floor 5 observed wave=2/3 game_turn=16 #9"
    if case == "room":
        events[-2]["floor"] = 4
    if case == "round":
        events[-2]["detail"] = "floor 5 observed wave=3/3 game_turn=1 #9"
    if case == "wrong":
        h["modules_before"] = 76
    if case == "duplicate":
        last["seq"] = 8
    assert bool(ext.end_marker(h, dict(confirmed_at=119, modules_before=77), 1125)) is (case == "ok")


@pytest.mark.parametrize(
    "case", ["ok", "duplicate", "game", "wrong", "debit", "missing", "busy", "archived", "earlier", "time", "team"]
)
def test_extension_requires_existing_dawn_receipt_and_fresh_confirmed_map(tmp_path, monkeypatch, case):
    import os

    from scripts.ops import mirror_dawn_finish as ext
    from scripts.ops import mirror_dawn_handoff as dawn
    from scripts.ops import mirror_repair as rr
    from scripts.ops.mirror_state import read_json, write_json

    monkeypatch.setattr(rr, "OPS", tmp_path)
    monkeypatch.setattr(rr, "STATE", tmp_path / "tokens")
    monkeypatch.setattr(rr, "game_start", lambda: 200 if case == "game" else 25)
    monkeypatch.setattr(rr, "now", lambda: 5200 if case == "time" else 1150)
    monkeypatch.setattr(rr, "_owned", lambda *a: case != "busy")
    monkeypatch.setattr(rc.managed_display, "required", lambda: ":2")
    monkeypatch.setattr(rc.managed_display, "matches", lambda d: d == ":2")
    ledger = tmp_path / "farm_20260101_123456"
    source = tmp_path / "farm_20260101_134500"
    ledger.mkdir()
    source.mkdir()
    rr.STATE.mkdir()
    row = dict(kind="dawn_retry", game=25, ledger=ledger.name, origin=ledger.name)
    base = dict(attempt=1, team=2, modules_before=77, entry_starlight=620, source=ledger.name)
    monkeypatch.setattr(rc, "_describe_interruption", lambda *a: base)
    monkeypatch.setattr(dawn, "evidence", lambda *a: None if case == "debit" else row)
    write_json(
        ledger / "cycle_summary.json", dict(last_map_starlight=688, owned_gifts=["A"], trial_ledger={"base_power": 1})
    )
    row["floor"] = 5
    token = dict(target=source.name, checkpoint=dict(base, repair=row), at=118)
    if case != "missing":
        write_json(rr._path(row), token)
    rec = dict(token["checkpoint"], confirmed_at=119, resumed_scene="battle", verified_hud=["WAVE 1/3", 2])
    write_json(source / "recovery.json", rec)
    events = [
        dict(seq=1, scene="battle", detail="floor 5 observed wave=3/3 game_turn=16 #17", floor=5, timestamp=1100),
        dict(seq=2, scene="battle", detail="floor 5", floor=5, timestamp=1120, duration_sec=1000),
    ]
    h = dict(
        scene="battle",
        detail="floor 5",
        floor=5,
        progress_seq=2,
        recent_transitions=events,
        last_progress_at=1120,
        started_at=120,
        modules_before=77,
    )
    write_json(source / "last_progress.json", h)
    s = dict(
        mode="farm_hard",
        team=2,
        outcome="recovery_denied",
        error_detail="五层加层提示或原局已变化，保留现场",
        timestamp="2026-01-01 13:46:00",
    )
    write_json(source / "cycle_summary.json", s)
    os.utime(source / "cycle_summary.json", (1125, 1125))
    if case == "duplicate":
        write_json(rr._path(dict(row, kind=ext.KIND)), token)
    monkeypatch.setattr(
        ext, "read_prompt", lambda *a: (panel(), (ext.TITLE, 689 if case == "wrong" else 688, (1106, 943)))
    )
    if case not in ("ok", "archived", "earlier"):
        with pytest.raises(rc.RecoveryDenied):
            rc.checkpoint(source, "farm_hard", 1 if case == "team" else 2, "value")
        return
    proposed = rc.checkpoint(source, "farm_hard", 2, "value")
    assert proposed["last_wave_turn"] == [3, 3, 16] and proposed["attempt"] == 2
    out = tmp_path / "farm_20260101_151500"
    out.mkdir()
    if case == "earlier":
        (tmp_path / "farm_20260101_140000").mkdir()
        with pytest.raises(rc.RecoveryDenied):
            rr.land(source, out, proposed, panel(), ":2", None, None, 20)
        return
    monkeypatch.setattr(rc.time, "time", lambda: 1151)
    assert rr.land(source, out, proposed, panel(), ":2", None, None, 20) == (True, 77)
    assert read_json(out / "recovery.json")["verified_extension"] == [ext.TITLE, 688]
    assert read_json(rr._path(row)) == token
    advisor = SimpleNamespace(owned_gifts=[], trial_ledger={"base_power": 0})
    advisor.record_acquired_gift = lambda gift, **kw: advisor.owned_gifts.append(gift)
    if case == "archived":
        h["scene"] = "shop"
        write_json(source / "last_progress.json", h)
    assert rc.restore_advisor(advisor, source, out, proposed) is (case == "ok")
    assert advisor.owned_gifts == (["A"] if case == "ok" else [])
    with pytest.raises(rc.RecoveryDenied):
        rc.checkpoint(source, "farm_hard", 2, "value")
