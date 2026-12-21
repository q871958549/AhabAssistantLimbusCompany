"""A manually restored event can contribute strategy history, never input permissions."""

import os
from types import SimpleNamespace

import pytest

from scripts.ops import game_runtime
from scripts.ops import mirror_credit as credit
from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_state import write_json


@pytest.mark.parametrize("case", [
    "ok", "wrong_team", "no_proof", "different_game", "extra_game", "late", "stale", "mutated",
    "other_floor", "wrong_pack", "other_route", "spent", "other_save", "menu_only", "no_map", "funds",
    "wrong_stars", "invalid_trial", "wrong_opening", "duplicate", "bad_packet", "moved", "settled",
])
def test_isolated_rejoin_recovers_the_verified_map_history_only(tmp_path, monkeypatch, case):
    base = tmp_path / "mirror_loop"
    old, new = (base / f"run_20261222_0{i}1743" for i in (0, 1))
    root = tmp_path / "runtime"
    cache = root / old.name / "event_rejoin"
    for d in (old, new, cache):
        d.mkdir(parents=True)
    monkeypatch.setattr(game_runtime, "STATE", root)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 800)
    monkeypatch.setattr(recovery.time, "time", lambda: 1200)
    monkeypatch.setattr(recovery, "_selected_pack", lambda *_: "火车" if case == "wrong_pack" else "动力")
    monkeypatch.setattr(recovery, "_restore_fusion_history", lambda *_: None)
    sessions = [{"started_at": 50, "ended_at": 750}, {"started_at": 799}]
    if case == "extra_game":
        sessions.insert(1, {"started_at": 755, "ended_at": 770})
    write_json(root / "sessions.json", {"sessions": sessions})
    beat = dict(started_at=100, last_progress_at=200, scene="event", floor=3, modules_before=73, progress_seq=7)
    outcome = "stuck_stale_heartbeat"
    summary = dict(team=3, formation_number=3, gift_systems=["charge", "tremor"], mode="endless_15f",
                   starlight_preset="full_3", entry_starlight=1277, start_floor=0, max_floor=3,
                   modules_before=73, modules_after=68 if case == "settled" else None, interrupted_at=700,
                   outcome=outcome, owned_gifts=["避雷针"], trial_ledger={"power": "2" if case == "invalid_trial" else 2})
    write_json(old / "cycle_summary.json", summary)
    write_json(old / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", dict(beat, progress_seq=9) if case == "stale" else beat)
    write_json(old / "handoff_packet.json", dict(timestamp=700, mode="endless_15f", outcome=outcome, max_floor=3,
                                                last_progress=dict(beat, is_stale=case != "bad_packet")))
    write_json(old / "floor_decisions.json", {"floors": []})
    for path, stamp in [(old / "verified_opening.png", 125), (old / "starlight_entry.png", 124),
                        (old / "stuck_watchdog.png", 701), (cache / "route.png", 180), (cache / "lobby.png", 810),
                        (cache / "menu.png", 820), (cache / "dialog.png", 830), (cache / "map.png", 840),
                        (new / "resume_before.png", 1150 if case == "late" else 1195)]:
        path.write_bytes(path.name.encode())
        os.utime(path, (stamp, stamp))
    info = dict(source=old.name, floor=3, team=3, entry_starlight=1277, modules_before=73, started_at=100,
                event_stop=True, last_progress_at=200, interrupted_at=700, attempt=1)
    if case != "no_proof":
        write_json(cache / "proof.json", dict(info=info, game_start=51, at=710, pack="动力",
                   landing_game=803 if case == "different_game" else 800,
                   sha256={p.name: credit._digest(p) for p in old.iterdir()},
                   frames={p.stem: credit._digest(p) for p in cache.glob("*.png")}))
    if case == "mutated":
        (cache / "dialog.png").write_bytes(b"replaced")
    if case == "moved":
        (old / "floor_decisions.json").write_bytes(b"changed")

    def ocr(path):
        rows = {
            "lobby": [("驾驶席", 1963, 1311), ("72" if case == "spent" else "74", 928, 1282)],
            "menu": [("进入", 2217, 990)],
            "dialog": [("迷宫进度", 1280, 472), ("继续" if case != "menu_only" else "取消", 1281, 796)],
            "stuck_watchdog": [("游戏无法运行。", 1268, 645), ("即将关闭游戏。", 1268, 699), ("重试", 1475, 935)],
        }.get(path.stem, [])
        if path.stem in ("menu", "dialog"):
            rows.extend([("1276" if case == "other_save" else "1277", 2312, 230),
                         ("西西弗之镜第3层", 2215, 316), ("动力渐盈[HARD]", 2103, 402)])
        if path.stem in ("route", "map", "resume_before"):
            different = path.stem == "resume_before"
            rows.extend([("正在探索第3层", 282, 212), ("动力渐盈", 142, 270),
                         ("417" if different and case == "wrong_stars" else "416", 2078, 94),
                         ("739" if different and case == "funds" else "738", 2257, 94)])
            if case == "other_route" and path.stem == "route":
                rows[1] = ("动力改变", 142, 270)
            if case == "duplicate":
                rows.append(rows[-1])
            if case == "no_map" and different:
                rows.clear()
        return [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in rows], (2560, 1440)

    monkeypatch.setattr(credit, "_ocr", ocr)
    monkeypatch.setattr(credit, "_opening", lambda *_: case != "wrong_opening")
    adj = SimpleNamespace(trial_ledger={"power": 0}, owned_gifts=[], current_pack_name="")
    adj.record_acquired_gift = lambda gift, **kw: adj.owned_gifts.append(gift)
    with pytest.raises(recovery.RecoveryDenied):
        recovery.checkpoint(old, "endless_15f", 3, "full_3")
    result = recovery.restore_reload(adj, new, 4 if case == "other_floor" else 3, team=2 if case == "wrong_team" else 3)
    if case == "ok":
        assert result == dict(source=old.name, modules_before=74, entry_starlight=1277, skip_skill_floor=None)
        assert adj.trial_ledger["power"] == 2 and adj.owned_gifts == ["避雷针"] and adj.current_pack_name == "动力渐盈"
    else:
        assert result is None and adj.trial_ledger["power"] == 0 and adj.owned_gifts == []
