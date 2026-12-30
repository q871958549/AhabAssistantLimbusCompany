"""Six distinct fielded attackers after a wheel was dismissed on the final board."""

import time
from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from module.expert import extreme_battle as eb
from module.expert import screen_state
from scripts.ops import mirror_calendar as cal
from scripts.ops import mirror_recovery as rc
from scripts.ops.mirror_state import read_json, write_json


@pytest.mark.parametrize(
    "fault", ["ok", "shift", "dim", "labels", "tap", "drawer", "banner", "slots", "hold", "height", "missing"]
)
def test_full_six_can_see_the_wheel_has_closed_without_moving_clicks(monkeypatch, fault):
    frame = np.zeros((1440, 2560, 3), np.uint8)
    gold = (106, 198, 251)
    x = 1762
    frame[1035:1105, x - 86 : x + 94] = (23, 110, 248)
    if fault != "dim":
        frame[1105:1145, x - 31 : x + 31] = gold
    for y in (1090, 1170):
        if fault != "labels" or y == 1090:
            frame[y - 5 : y + 5, x + 127 : x + 225] = gold
    gear = (1700 if fault == "shift" else 1827, 1131)
    monkeypatch.setattr(eb, "_detect_orange_gear_center", lambda *_: gear)
    monkeypatch.setattr(eb, "_fielded_bar", lambda *_: (5, 6) if fault == "slots" else (6, 6))
    monkeypatch.setattr(eb, "_is_ego_wheel_open", lambda *_: (fault == "hold", ""))
    monkeypatch.setattr(screen_state, "trial_status_layout", lambda *_: fault == "banner")
    monkeypatch.setattr(screen_state, "detect_battle_detail_drawer_bgr", lambda *_: (fault == "drawer", []))
    monkeypatch.setattr(eb, "auto", SimpleNamespace())

    def read(crop):
        if crop.shape[:2] != (290, 438):
            return "率 害"
        if fault == "tap":
            return "胜率 伤害"
        if fault == "missing":
            return "START 胜率"
        return "START 胜率 伤害"

    monkeypatch.setattr(eb, "_default_ocr_text", read)
    assert eb._wheel_board_visible(frame, 0.75 if fault == "height" else 1.0) is (fault == "ok")
    assert eb._detect_orange_gear_center(frame, 1.0) == gear


def failed():
    row = dict(marker=[1, 3, 1], slots=6, fielded=6, key=False, departed=False, switched=0, wheel_hold="unresolved")
    return [
        dict(
            floor=15,
            stalled=True,
            deadline_reached=False,
            deadline_kind=None,
            last_wave_turn=[1, 3, 1],
            recent_wave_turns=[[1, 3, 1]],
            verified_advances=0,
            last_advance_age_sec=None,
            progress_updates=0,
            battle_restarts=0,
            attempt_advances=0,
            last_restart_from=None,
            elapsed_sec=elapsed,
            hard_limit_remaining_sec=left,
            clash_observations=[deepcopy(row)],
        )
        for elapsed, left in [(177.4, 1620.36), (174.87, 1622.98)]
    ]


def proof():
    return dict(
        team=3,
        floor=15,
        confirmed_pack=cal.PACK,
        calendar_six=True,
        resumed_scene="battle",
        last_wave_turn=[1, 3, 1],
        attempt=1,
        modules_before=62,
    )


def test_calendar_restores_both_dispatches_once():
    from scripts.ops.mirror_endurance import carried_budget

    saved = dict(team=3, max_floor=15, outcome="stuck_repeated_battle", battle_events=failed())
    assert carried_budget(proof(), saved) == 1443.34
    for change in (dict(attempt=2), dict(last_wave_turn=[1, 3, 2]), dict(floor=14), dict(confirmed_pack="other")):
        with pytest.raises(rc.RecoveryDenied):
            carried_budget({**proof(), **change}, saved)


@pytest.mark.parametrize(
    "key,value",
    [
        ("key", True),
        ("departed", True),
        ("slots", 7),
        ("fielded", 5),
        ("switched", 1),
        ("marker", [1, 3, 2]),
        ("wheel_hold", None),
        ("reassignments", 1),
        ("progress_updates", 1),
        ("verified_advances", 1),
        ("hard_limit_remaining_sec", 1780),
        ("deadline_reached", True),
        ("exit_scene", "map"),
        ("clash_observations", []),
    ],
)
def test_either_dispatch_must_be_unsubmitted(key, value):
    for i in (0, 1):
        events = failed()
        row = events[i]["clash_observations"][0]
        (row if key in row or key == "reassignments" else events[i])[key] = value
        with pytest.raises(rc.RecoveryDenied):
            cal.remaining(events)


def test_motion_is_local_to_boss_strip():
    ref = np.random.default_rng(19).integers(0, 255, (1440, 2560, 3), dtype=np.uint8)
    moving = ref.copy()
    roi = moving[698:839, 1860:2330]
    roi[:] = np.roll(roi, (5, 6), axis=(0, 1))
    assert cal.same(ref, moving, current=True)
    roi[:] = np.roll(roi, (7, 6), axis=(0, 1))
    assert not cal.same(ref, moving, current=True)
    roi[:] = np.roll(roi, (-7, -6), axis=(0, 1))
    moving[1080:1240, 740:1650] = 0
    assert cal.same(ref, moving, current=False) and not cal.same(ref, moving, current=True)
    for y, x in [(710, 2018), (33, 15), (1270, 780), (1080, 1730), (350, 2420)]:
        changed = ref.copy()
        changed[y : y + 100, x : x + 160] = 0
        assert not cal.same(ref, changed, current=True)


@pytest.fixture
def record(tmp_path, monkeypatch):
    from scripts.ops import mirror_decisions, mirror_repair, mirror_teams
    from scripts.ops.mirror_noir_deployment import FILES, SIX
    from scripts.ops.mirror_noir_opening import signature

    prev, source, out = [tmp_path / f"run_20261230_0{i}0000" for i in (1, 2, 3)]
    for path in (prev, source, out):
        path.mkdir()
    for item in FILES:
        (prev / item).write_bytes(b"receipt")
    for i in (1, 2):
        cv2.imwrite(str(source / f"stuck_oscillation_f15_{i}.jpg"), np.ones((5, 5, 3), np.uint8))
    base = dict(team=3, mode="endless_15f", modules_before=62, entry_starlight=1171)
    prior = dict(
        **base,
        source=prev.name,
        resumed_scene="deployment",
        floor=6,
        attempt=1,
        noir_deployment=dict(game=12, selected=SIX, files=signature(prev, FILES)),
    )
    route = [dict(last_route=dict(path=["boss"], map_alive=12, enter_clicked=True))]
    saved = dict(
        **base,
        formation_number=3,
        gift_systems=mirror_teams.SYSTEMS[3],
        noir_dyehouse=True,
        noir_faust=cal.MAO_FAUST,
        noir_six=dict(state="verified", floor=15, selected=SIX),
        opening_cost=0,
        owned_gifts=["暴雨"],
        trial_ledger={"coin_power": 2},
        advisor_source=prev.name,
        recovery=prior,
        start_floor=6,
        floor_decisions=route,
        battle_events=failed(),
    )
    write_json(source / "recovery.json", prior)
    write_json(source / "cycle_summary.json", saved)
    monkeypatch.setattr(rc, "current_game_start", lambda: 12)
    monkeypatch.setattr(rc, "_selected_pack", lambda *_: cal.PACK)
    monkeypatch.setattr(mirror_decisions, "compact_decisions", lambda _: deepcopy(route))
    monkeypatch.setattr(mirror_repair, "_files", lambda *_: [prev, source, out])
    monkeypatch.setattr(rc.managed_display, "matches", lambda d: d == ":2")
    monkeypatch.setattr(cal, "board", lambda frame: frame is not None)
    monkeypatch.setattr(cal, "same", lambda a, b, **kw: a is not None and b is not None)
    return source, out


@pytest.mark.parametrize("fault", ["ok", "previous", "game", "receipt", "route", "stale", "extra"])
def test_original_deployment_and_stop_required(record, fault):
    src, _ = record
    first, last = cal._frames(src)
    s = read_json(src / "cycle_summary.json")
    beat = dict(started_at=0, last_progress_at=first.stat().st_mtime)
    packet = dict(
        timestamp=time.time(), last_battle={k: v for k, v in s["battle_events"][-1].items() if k != "recent_wave_turns"}
    )
    if fault == "previous":
        (rc._previous_run(src) / "floor_decisions.json").write_text("change")
    if fault == "game":
        s["recovery"]["noir_deployment"]["game"] = 2
        write_json(src / "recovery.json", s["recovery"])
    if fault == "receipt":
        packet["last_battle"]["floor"] = 14
    if fault == "route":
        s["floor_decisions"][0]["last_route"]["map_alive"] = 11
    if fault == "stale":
        packet["timestamp"] -= 7300
    if fault == "extra":
        (src / "stuck_oscillation_f15_3.jpg").touch()
    write_json(src / "cycle_summary.json", s)
    args = (src, s, beat, packet, last, cv2.imread(str(last)))
    if fault == "ok":
        assert cal.stopped(*args)[1:] == ("calendar_six", [1, 3, 1])
    else:
        with pytest.raises(rc.RecoveryDenied):
            cal.stopped(*args)


@pytest.mark.parametrize(
    "fault", ["ok", "owner", "changed", "lost", "frozen", "popup", "floor", "other_board", "third"]
)
def test_pre_input_live_proof(record, monkeypatch, fault):
    src, out = record
    info = dict(proof(), source=src.name, interrupted_at=time.time())
    write_json(out / "recovery.json", info)

    def inspect(*, display, save_path, quiet):
        second = save_path.stem.endswith("2")
        cv2.imwrite(str(save_path), np.full((5, 5, 3), 1 + int(second and fault != "frozen"), np.uint8))
        actors = [1] if second and fault == "owner" else []
        text = ["终末日历", "START", "胜率", "伤害"]
        if second and fault == "popup":
            text.append("放弃")
        if second and fault == "lost":
            text.pop()
        if second and fault == "changed":
            monkeypatch.setattr(rc, "current_game_start", lambda: 13)
        return dict(
            source="live_display",
            display=display,
            display_alive=True,
            saved_path=str(save_path),
            processes=dict(ops_runners=actors, limbus=[1]),
            scene="map" if fault == "other_board" else "battle",
            floor_hint=14 if fault == "floor" else None,
            ocr_items=[dict(text=t) for t in text],
        ), 0

    monkeypatch.setattr(rc, "inspect_screen", inspect)
    if fault in ("ok", "third"):
        assert rc.verify_short_board(src, out, info, ":2")
        cv2.imwrite(str(out / "resume_before.png"), np.ones((5, 5, 3), np.uint8))
        if fault == "third":
            write_json(out / "recovery.json", dict(info, attempt=2))
            with pytest.raises(rc.RecoveryDenied):
                cal.recheck(src, out, info, ":2")
        else:
            cal.recheck(src, out, info, ":2")
    else:
        with pytest.raises(rc.RecoveryDenied):
            rc.verify_short_board(src, out, info, ":2")


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "wrong_game",
        "wrong_owner",
        "wrong_source",
        "late",
        "wrong_attempt",
        "changed_hash",
        "not_private",
        "wrong_mode",
        "held",
        "swapped",
        "missing",
        "unconfirmed",
        "foreign_frame",
    ],
)
def test_win_rate_return_is_bound_to_both_original_frames_and_same_process(record, monkeypatch, tmp_path, fault):
    from scripts.ops import mirror_input_guard, mirror_repair
    from scripts.ops.mirror_noir_opening import signature

    src, out = record
    monkeypatch.setattr(mirror_repair, "STATE", tmp_path)
    monkeypatch.setattr(mirror_input_guard, "idle", lambda d: fault != "held")
    first, last = cal._frames(src)
    f = np.zeros((1440, 2560, 3), np.uint8)
    f[1066:1114, 1885:2025] = (10, 40, 216)
    other = f.copy()
    other[1066:1114, 1885:2025] = 0
    other[1146:1194, 1885:2025] = (10, 40, 216)
    for path, frame in ((first, f), (last, other)):
        cv2.imwrite(str(path), frame)
    assert cal._win_rate(f) and not cal._win_rate(other)
    info = dict(proof(), source=src.name, interrupted_at=time.time() - 1)
    assert cal._reference(src, info)[1] is None
    receipt = dict(
        source=src.name,
        game=12,
        marker=[1, 3, 1],
        attempt=1,
        selection="win_rate",
        interrupted_at=info["interrupted_at"],
        issued_at=time.time(),
        files=signature(src, (first.name, last.name, "cycle_summary.json", "recovery.json")),
    )
    if fault == "wrong_game":
        receipt["game"] = 11
    if fault == "wrong_source":
        receipt["source"] = "other"
    if fault == "wrong_attempt":
        receipt["attempt"] = 2
    if fault == "late":
        receipt["issued_at"] -= 12
    if fault == "wrong_mode":
        receipt["selection"] = "damage"
    if fault == "wrong_owner":
        monkeypatch.setattr(rc.managed_display, "matches", lambda d: False)
    if fault == "changed_hash":
        receipt["files"][1][1] = "no"
    path = cal.handoff_path(src)
    write_json(path, receipt)
    path.chmod(0o644 if fault == "not_private" else 0o600)
    if fault == "missing":
        path.unlink()
    if fault != "unconfirmed":
        info["calendar_win_rate"] = receipt
    write_json(out / "recovery.json", info)
    cv2.imwrite(str(out / "resume_before.png"), f)
    if fault == "foreign_frame":
        monkeypatch.setattr(cal, "same", lambda *a, **kw: False)

    def check():
        cal.recheck(src, out, info, ":2")
        return cal.keep_selection(src, out, info, ":2", other if fault == "swapped" else f)

    if fault == "ok":
        assert check()
    else:
        with pytest.raises(rc.RecoveryDenied):
            check()


def test_returned_win_rate_is_used_only_once_and_still_needs_verification():
    called = []
    advisor = SimpleNamespace(keep_verified_selection=lambda frame: called.append(frame) or True)
    assert not eb._take_verified_selection(advisor, 14, 1, 0, "wrong floor")
    assert not eb._take_verified_selection(advisor, 15, 2, 0, "next turn")
    assert not eb._take_verified_selection(advisor, 15, 1, 1, "retry")
    assert eb._take_verified_selection(advisor, 15, 1, 0, "confirmed")
    assert not eb._take_verified_selection(advisor, 15, 1, 0, "again")
    assert called == ["confirmed"]
    with pytest.raises(RuntimeError, match="胜率盘面"):
        eb._take_verified_selection(SimpleNamespace(keep_verified_selection=lambda f: False), 15, 1, 0, "lost")
