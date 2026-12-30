"""Extra door handoff needs a fresh private approval and one exclusive reservation."""

import os
from types import SimpleNamespace

import pytest

from scripts.ops import mirror_noir_opening as opening
from scripts.ops import mirror_noir_permit as permit
from scripts.ops import mirror_recovery as rc
from scripts.ops import mirror_repair as repair
from scripts.ops.mirror_state import read_json, write_json


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(repair, "STATE", tmp_path / "private")
    monkeypatch.setattr(repair, "OPS", tmp_path)
    monkeypatch.setattr(repair, "now", lambda: 400.0)
    monkeypatch.setattr(repair, "game_start", lambda: 20.0)
    monkeypatch.setattr(rc, "current_game_start", lambda: 20.0)
    monkeypatch.setattr(opening, "_matches_files", lambda *_: True)
    monkeypatch.setattr(permit, "_check_maps", lambda *_: True)
    monkeypatch.setattr(permit, "panel", lambda *_: True)
    root = tmp_path / "mirror_loop"
    src = root / "run_20261230_004400"
    mid = root / "run_20261230_005808"
    target = root / "run_20261230_084800"
    src.mkdir(parents=True)
    mid.mkdir()
    info = dict(
        source=src.name,
        floor=1,
        attempt=2,
        mode="endless_15f",
        preset="full_3",
        team=3,
        modules_before=62,
        started_at=55.0,
        interrupted_at=80.0,
        last_progress_at=60.0,
        last_scene="search_road",
        entry_starlight=1171,
        confirmed_pack="宅邸",
        noir_opening=dict(origin="run_20261230_001855", original_start=31.0, title="宅邸的副产物"),
    )
    write_json(
        mid / "recovery.json",
        dict(info, confirmed_at=103.0, resumed_scene="mirror_map", gap_sec=43.0, recovery_sec=23.0),
    )
    write_json(
        mid / "cycle_summary.json",
        dict(mode=info["mode"], team=3, outcome="recovery_denied", error_detail=opening.MISMATCH, timestamp="time"),
    )
    write_json(
        mid / "last_progress.json",
        dict(scene="start", progress_seq=1, floor=1, started_at=104.5, last_progress_at=104.5, modules_before=62),
    )
    write_json(mid / "floor_decisions.json", dict(run=mid.name, version=1, floors=[], recent=[]))
    for j, name in enumerate(permit.FILES):
        file = mid / name
        if not file.exists():
            file.write_bytes(b"png")
        os.utime(file, (101 + j, 101 + j))
    monkeypatch.setattr(rc, "_describe_interruption", lambda *a: info)
    return src, mid, target, info


def allow(src, mid, info):
    path = permit.permission(src)
    write_json(
        path,
        dict(
            source=src.name,
            stop=mid.name,
            origin=info["noir_opening"]["origin"],
            game=20.0,
            attempt=3,
            files=opening.signature(mid, permit.FILES),
        ),
    )
    path.chmod(0o600)
    os.utime(path, (395, 395))


def test_no_permission_keeps_the_original_limit(saved):
    src, mid, target, info = saved
    assert rc.MAX_SAME_FLOOR == 2
    assert rc.checkpoint(src, "endless_15f", 3, "full_3") == info
    assert not permit.permission(src).exists()


@pytest.mark.parametrize(
    "bad",
    [
        "expired",
        "changed",
        "nonprivate",
        "other_game",
        "replaced",
        "newer",
        "button",
        "link",
        "prior_count",
        "spent",
        "wrong_origin",
        "paid",
        "progress",
        "floor",
        "dialog",
        "map",
        "stale",
    ],
)
def test_no_retry_on_conflicting_evidence(saved, monkeypatch, bad):
    src, mid, target, info = saved
    if bad in ("paid", "progress", "floor", "prior_count"):
        name = {
            "paid": "cycle_summary",
            "progress": "last_progress",
            "floor": "last_progress",
            "prior_count": "recovery",
        }[bad]
        path = mid / f"{name}.json"
        at = path.stat().st_mtime
        old = read_json(path)
        old.update(
            {
                "paid": {"modules_after": 57},
                "progress": {"scene": "battle"},
                "floor": {"floor": 2},
                "prior_count": {"attempt": 1},
            }[bad]
        )
        write_json(path, old)
        os.utime(path, (at, at))
    allow(src, mid, info)
    req = permit.permission(src)
    if bad == "expired":
        os.utime(req, (111, 111))
        monkeypatch.setattr(repair, "now", lambda: 1600.0)
    if bad == "changed":
        (mid / "noir_bus2.png").write_bytes(b"changed")
    if bad == "nonprivate":
        req.chmod(0o644)
    if bad == "other_game":
        monkeypatch.setattr(repair, "game_start", lambda: 24.0)
    if bad == "replaced":
        monkeypatch.setattr(opening, "_matches_files", lambda *_: False)
    if bad == "newer":
        target.mkdir()
        (target / "cycle_summary.json").touch()
    if bad == "button":
        (mid / "noir_door2.png").touch()
    if bad == "link":
        req.rename(req.with_suffix(".real"))
        req.symlink_to(req.with_suffix(".real"))
    if bad == "spent":
        repair._path(dict(origin=info["noir_opening"]["origin"], floor=1)).touch()
    if bad == "wrong_origin":
        info["noir_opening"]["origin"] = "run_20261230_012145"
    if bad == "dialog":
        monkeypatch.setattr(permit, "panel", lambda *_: False)
    if bad == "map":
        monkeypatch.setattr(permit, "_check_maps", lambda *_: False)
    if bad == "stale":
        monkeypatch.setattr(repair, "now", lambda: 95000.0)
        os.utime(req, (94999, 94999))
    with pytest.raises(rc.RecoveryDenied):
        rc.checkpoint(src, "endless_15f", 3, "full_3")


def test_reservation_is_exclusive_and_restores_the_ledger(saved, monkeypatch):
    src, mid, target, info = saved
    allow(src, mid, info)
    expected = rc.checkpoint(src, "endless_15f", 3, "full_3")
    assert expected["attempt"] == 3 and expected["interrupted_at"] == 110 and info["attempt"] == 2
    assert expected["repair"]["stop"] == mid.name
    target.mkdir()
    repair.claim(src, target, expected)
    assert repair._path(expected["repair"]).is_file()
    assert read_json(mid / "recovery.json")["attempt"] == 2
    with pytest.raises(rc.RecoveryDenied):
        repair.claim(src, target, expected)
    with pytest.raises(rc.RecoveryDenied):
        rc.checkpoint(src, "endless_15f", 3, "full_3")
    landed = dict(expected, confirmed_at=402.0, resumed_scene="mirror_map")
    write_json(target / "recovery.json", landed)
    advisor = SimpleNamespace()
    monkeypatch.setattr(rc, "_restore_history", lambda *_: True)
    assert repair.restore(advisor, src, target, landed)
    assert advisor.confirmed_pack == (1, "宅邸")
    assert not repair.restore(advisor, src, target, dict(landed, attempt=2))
    (mid / "noir_door2.png").touch()
    assert not repair.restore(advisor, src, target, landed)


@pytest.mark.parametrize("problem", [None, "authority", "changed", "prior", "low", "modal", "door", "used"])
def test_verified_door_only_issues_one_entry_and_never_replays_map(saved, monkeypatch, problem):
    from PIL import Image

    from scripts.ops import mirror_noir_node as node

    src, mid, out, base = saved
    allow(src, mid, base)
    info = rc.checkpoint(src, "endless_15f", 3, "full_3")
    out.mkdir()
    monkeypatch.setattr(repair, "_owned", lambda *_: problem != "authority")
    monkeypatch.setattr(rc.time, "time", lambda: 402.0)
    monkeypatch.setattr(
        permit, "panel", lambda a, b, p, i: not (problem == "changed" and p.name == "recover_door_2.png")
    )
    monkeypatch.setattr(repair, "_sample", lambda *a: dict(scene="mirror_map", floor_hint=1))
    if problem == "prior":
        (out / "recovery.json").touch()
    im = Image.new("L", (2560, 1440))
    im.save(src / "unverified_after.png")
    clicks = []
    auto = SimpleNamespace(
        take_screenshot=im.copy,
        check_stop=lambda: None,
        sleep=lambda *_: None,
        mouse_click_settled=lambda x, y, **kw: clicks.append((x, y, kw)) or True,
        find_element=lambda *a, **kw: False,
    )
    initial = dict(
        display=":2",
        display_alive=True,
        scene="mirror_map",
        source="live_display",
        processes={"ops_runners": [], "limbus": [123]},
        danger_flags=["dialog"] if problem == "modal" else [],
        ocr_items=[],
    )

    def land():
        return repair.land(src, out, info, initial, ":2", auto, None, 63 if problem == "low" else 20)

    if problem in ("authority", "prior", "changed", "low", "modal"):
        with pytest.raises(rc.RecoveryDenied):
            land()
        assert not repair._path(info["repair"]).exists() and not clicks
        return
    assert land() == (True, 62) and not clicks
    opening.recheck(src, out, info, ":2")
    ledger = SimpleNamespace(floors={}, record=lambda *a, **kw: None)
    a = SimpleNamespace(decision_ledger=ledger)
    monkeypatch.setattr(rc, "_restore_history", lambda *a: True)
    assert rc.restore_advisor(a, src, out, info)
    assert a.confirmed_pack == (1, "宅邸")
    m = SimpleNamespace(floor=1, expert_advisor=a, noir_lineup=SimpleNamespace(evidence=dict(state="pending")))
    seen = []

    def find_door(*args, require_title):
        assert require_title
        seen.append(True)
        if len(seen) == 2 and problem == "door":
            return None
        return 2206, 1084

    monkeypatch.setattr(node, "_door", find_door)
    if problem == "used":
        (out / "noir_door1.png").touch()

    def enter():
        node.enter(m, auto, src, out, info, ":2")

    if problem:
        with pytest.raises(rc.RecoveryDenied):
            enter()
        assert not clicks
    else:
        enter()
        with pytest.raises(rc.RecoveryDenied):
            enter()
        assert clicks == [(2206, 1084, dict(isolated=":2"))] and len(seen) == 2
    assert not (out / "noir_bus1.png").exists()
