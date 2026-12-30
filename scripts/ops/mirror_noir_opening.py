"""Rejoin a verified first-floor map after a pre-input Noir deployment stop."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

from scripts.ops import managed_display, mirror_decisions, mirror_noir_node, mirror_repair, mirror_teams
from scripts.ops.mirror_credit import _field, _ocr, _report_opening
from scripts.ops.mirror_state import read_json

DECLINED = "没有确认回到大厅，保留当前画面"
MISMATCH = "黑派首战备战记录、入口或当前地图不符，保留原局"
ERROR = "无法核对黑派备战界面，未提交战斗"
_FILES = (
    "lobby_before.png",
    "team3_audit.json",
    "starlight_entry.png",
    "verified_opening.png",
    "floor_decisions.json",
    "last_progress.json",
    "unverified_after.png",
    "cycle_summary.json",
)


_RETURN_FILES = ("recovery.json", "resume_before.png", *_FILES[4:])


def _unentered(record):
    prior = record.get("recovery")
    return (
        isinstance(prior, dict)
        and prior.get("noir_opening")
        and prior.get("attempt") == 1
        and record.get("outcome")
        == "stuck_oscillation:Same-scene no-progress repeat detected: "
        "2 consecutive dispatches of 'search_road' within 180.0s"
    )


def stopped(record: dict) -> bool:
    return bool(_unentered(record)) or (
        record.get("outcome") == "exception:RuntimeError" and record.get("error_detail") == ERROR
    )


def require(ok):
    if not ok:
        from scripts.ops.mirror_recovery import RecoveryDenied

        raise RecoveryDenied(MISMATCH)


def signature(source: Path, names=_FILES):
    files = [source / name for name in names]
    require(not source.is_symlink() and all(p.is_file() and not p.is_symlink() for p in files))
    return [[p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()] for p in files]


def _matches_files(source, proof):
    if "origin" not in proof:
        return signature(source) == proof["files"]
    return (
        signature(source, _RETURN_FILES) == proof["files"]
        and signature(source.parent / proof["origin"]) == proof["original_files"]
    )


def _return_to_node(source, saved, beat, mode, team, preset):
    """Bind the one unused attempt to a camera reset, never to a second deployment."""
    prior = saved["recovery"]
    require(
        re.fullmatch(r"run_\d{8}_\d{6}", prior["source"])
        and prior["source"] == saved["advisor_source"] < source.name
        and prior == read_json(source / "recovery.json")
        and prior["resumed_scene"] == "mirror_map"
    )
    original = source.parent / prior["source"]
    old = read_json(original / "cycle_summary.json")
    require(not old.get("recovery"))
    first = describe(original, old, read_json(original / "last_progress.json"), mode, team, preset)
    require(all(prior[k] == v for k, v in first.items()))
    _check_intervening(original, source, first)
    files = signature(source, _RETURN_FILES)
    receipt, start, decisions, touch, after, end = [m / 1e9 for m, _ in files]
    require(
        all(
            saved[k] == old[k]
            for k in (
                "team",
                "mode",
                "formation_number",
                "noir_dyehouse",
                "noir_faust",
                "noir_six",
                "starlight_preset",
                "gift_systems",
                "opening_bonus",
                "entry_starlight",
                "starlight_after",
                "modules_before",
                "modules_after",
                "owned_gifts",
                "trial_ledger",
                "floor1_starlight",
                "last_map_starlight",
                "max_floor",
                "battle_events",
                "battle_total_time",
            )
        )
        and not saved.get("error_detail")
        and saved["start_floor"] == beat["floor"] == 1
        and saved["opening_cost"] == saved["event_total_time"] == saved["shop_total_time"] == 0
        and beat["modules_before"] == first["modules_before"]
        and beat["scene"] == "search_road"
        and [(e["scene"], e["floor"]) for e in beat["recent_transitions"]] == [("start", 1), ("search_road", 1)]
        and 0 <= prior["confirmed_at"] - first["interrupted_at"] <= 1800
        and 0 <= beat["started_at"] - prior["confirmed_at"] <= 30
        and prior["confirmed_at"]
        <= receipt
        <= start
        <= beat["started_at"]
        <= beat["last_progress_at"]
        <= decisions
        <= touch
        <= after
        <= end
        and beat["last_progress_at"] <= beat["last_touch_at"] <= touch
        and end - beat["last_touch_at"] <= 10
        and not any(source.glob("reward*.png"))
    )
    history = read_json(source / "floor_decisions.json")
    (floor,) = history["floors"]
    routes = floor["routes"]
    (row,) = saved["floor_decisions"]
    require(
        history["run"] == source.name
        and floor == dict(floor=1, packs=[], routes=routes, shops=[])
        and 3 <= len(routes) <= 6
        and routes[0] == dict(direction=None, map_alive=12)
        and all(
            route
            == dict(
                direction="U",
                available={"U": "normal_battle"},
                path=["normal_battle"],
                map_alive=12,
                enter_clicked=False,
            )
            for route in routes[1:]
        )
        and row["routes"] == len(routes)
        and row["last_route"] == routes[-1]
        and mirror_decisions.compact_decisions(source) == [row]
    )
    before, final = source / "resume_before.png", source / "unverified_after.png"
    proof = first["noir_opening"]
    require(
        same_map(before, original / "unverified_after.png")
        and all(anchors(_ocr(p), proof, False) for p in (before, final))
        and mirror_noir_node.same_node(before, final)
        and signature(source, _RETURN_FILES) == files
    )
    return dict(
        first,
        source=source.name,
        attempt=2,
        started_at=beat["started_at"],
        last_progress_at=beat["last_progress_at"],
        interrupted_at=end,
        noir_opening=dict(
            proof, origin=original.name, original_start=first["started_at"], original_files=proof["files"], files=files
        ),
    )


def describe(source, s, h, mode, team, preset):
    """Only an untouched first battle. A second failed deployment cannot rearm this path."""
    from scripts.ops import mirror_recovery as r

    try:
        if (s.get("noir_six") or {}).get("state") == "verified" and s.get("error_detail") == ERROR:
            from scripts.ops import mirror_noir_deployment

            return mirror_noir_deployment.describe(source, s, h, mode, team, preset)
        if _unentered(s):
            return _return_to_node(source, s, h, mode, team, preset)
        require(
            stopped(s)
            and (mode, team, preset) == ("endless_15f", 3, "full_3")
            and re.fullmatch(r"run_\d{8}_\d{6}", source.name)
            and mirror_teams.push_matches(s, exact=True)
            and s["team"] == team
            and s["starlight_preset"] == preset
            and not s.get("recovery")
            and not s.get("advisor_source")
            and s["start_floor"] == 0
            and s["max_floor"] == 1
            and s["noir_dyehouse"] is True
            and s["noir_faust"] == mirror_teams.MAO_FAUST
            and s["noir_six"] == {"state": "pending"}
            and s["battle_events"] == []
            and s["battle_total_time"] == 0
            and s["opening_cost"] == 930
            and s["opening_bonus"] == [3] * 10
            and type(s["entry_starlight"]) is int
            and 1100 <= s["entry_starlight"] <= 9999
            and s["starlight_after"] is None
            and type(s["modules_before"]) is int
            and s["modules_before"] >= 20
            and s["modules_after"] is None
            and s["owned_gifts"]
            and not any(s["trial_ledger"].values())
            and h["scene"] == "search_road"
            and h["floor"] == 1
            and h["modules_before"] == s["modules_before"]
            and not (source / "resume_before.png").exists()
            and not any(source.glob("reward*.png"))
        )
        files = signature(source)
        (row,) = s["floor_decisions"]
        pack = mirror_decisions._picked_title(row)
        route = row["last_route"]
        require(
            row["floor"] == 1
            and row["routes"] >= 1
            and pack
            and route["path"][0] == "normal_battle"
            and route["enter_clicked"] is True
            and route["map_alive"] == 12
            and row["shops"] == []
            and mirror_decisions.compact_decisions(source) == [row]
        )
        audit = read_json(source / "team3_audit.json")
        require(
            audit["audit"]["deployed_count"] == 12
            and mirror_teams.noir_frontline(audit["team"], list(mirror_teams.NOIR_DYEHOUSE))
            and audit["team"]["identities"][1] == mirror_teams.MAO_FAUST
        )
        before, team_time, entry, verified, decisions, beat, after, end = [m / 1e9 for m, _ in files]
        require(
            before <= h["started_at"] <= team_time <= entry < verified <= decisions <= after <= end
            and verified <= h["last_progress_at"] <= beat <= after
            and 0 <= end - h["last_progress_at"] <= 60
            and s == read_json(source / "cycle_summary.json")
            and h == read_json(source / "last_progress.json")
        )
        star = s["last_map_starlight"]
        require(type(star) is int and 0 < star == s["floor1_starlight"] < s["entry_starlight"])
        for name in ("starlight_entry.png", "verified_opening.png"):
            path = source / name
            require(_report_opening(path, _ocr(path), s["entry_starlight"]))
        page = _ocr(source / "unverified_after.png")
        title = _field(page, 180, 270, 154, 30)
        funds = _field(page, 2245, 93, 62, 32)
        require(title and pack in title and re.fullmatch("[1-9][0-9]{2,3}", funds or ""))
        proof = dict(files=files, title=title, star=star, funds=funds)
        require(anchors(page, proof, False) and signature(source) == files)
        return dict(
            source=source.name,
            mode=mode,
            team=team,
            preset=preset,
            floor=1,
            attempt=1,
            entry_starlight=s["entry_starlight"],
            modules_before=s["modules_before"],
            started_at=h["started_at"],
            last_progress_at=h["last_progress_at"],
            last_scene=h["scene"],
            interrupted_at=end,
            skip_skill_floor=None,
            last_wave_turn=None,
            confirmed_pack=pack,
            noir_opening=proof,
        )
    except (KeyError, AttributeError, OSError, TypeError, ValueError, IndexError) as exc:
        raise r.RecoveryDenied("黑派首战原局信息不完整，暂停恢复") from exc


def anchors(frame, proof, paused):
    """Absolute labels on this layout, independent of any click coordinates."""
    items, size = frame
    words = [str(i["text"]).replace(" ", "") for i in items]
    if tuple(size) != (2560, 1440) or any(
        t in "".join(words) for t in ("是否", "购买", "取消", "确认", "确定", "退出游戏", "终止探索", "领取奖励")
    ):
        return False
    if (
        _field(frame, 274, 209, 110, 32) != "正在探索第1层"
        or _field(frame, 180, 270, 154, 30) != proof["title"]
        or _field(frame, 2098, 93, 52, 32) != str(proof["star"])
        or _field(frame, 2245, 93, 62, 32) != proof["funds"]
    ):
        return False
    if not paused:
        return not any(t in "".join(words) for t in ("放弃", "继续", "迷宫进度", "游戏设置"))
    labels = (
        ("迷宫进度", 1281, 458),
        ("[HARD]", 997, 649),
        ("当前进度", 889, 926),
        ("放弃", 1085, 928),
        ("继续", 1281, 928),
        ("游戏设置", 1673, 926),
        ("平行叠加", 1990, 847),
        ("ON", 1989, 987),
    )
    return (
        all(words.count(t) == 1 and _field(frame, x, y, 32, 21) == t for t, x, y in labels)
        and re.fullmatch("1/[4-9]", _field(frame, 1003, 694, 32, 21) or "") is not None
    )


def same_map(path, reference):
    import cv2

    a, b = (cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in (path, reference))
    if a is None or b is None or a.shape != b.shape or a.shape != (1440, 2560):
        return False
    # Exclude the moving flame and the central progress overlay.
    for x, y, u, v in (
        (337, 1248, 2183, 1411),
        (90, 42, 629, 154),
        (85, 164, 496, 290),
        (1931, 33, 2315, 136),
        (520, 307, 669, 619),
    ):
        lhs, rhs = a[y:v, x:u], b[y:v, x:u]
        if min(lhs.std(), rhs.std()) < 8:
            return False
        if (x, y) == (85, 164):
            # The map glow moves behind the two title rows. Compare the
            # foreground strokes here only, in addition to exact OCR.
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
            lhs, rhs = (cv2.morphologyEx(z, cv2.MORPH_TOPHAT, kernel) for z in (lhs, rhs))
        if min(lhs.std(), rhs.std()) < 5 or not cv2.matchTemplate(lhs, rhs, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.965:
            return False
    return True


def check_live(screen, proof, display, paused):
    require(
        screen.get("source") == "live_display"
        and screen.get("display_alive")
        and screen.get("display") == display
        and screen.get("scene") == ("pause_dialog" if paused else "mirror_map")
        and not screen.get("capture_error")
        and screen.get("danger_flags") == (["has_abandon_button"] if paused else [])
        and not screen["processes"]["ops_runners"]
        and screen["processes"]["limbus"]
        and screen.get("floor_hint") in (None, 1)
        and screen.get("ocr_total", len(screen["ocr_items"])) == len(screen["ocr_items"])
        and anchors((screen["ocr_items"], screen["image_size"]), proof, paused)
    )


def _check_intervening(source, landing, info):
    runs = mirror_repair._files(source, True)
    require(landing in runs)
    _intervening(source, runs[: runs.index(landing)], info)


def adjacent(source, target, info):
    """An existing recovery cannot be reused after a second landing."""
    runs = mirror_repair._files(source, True)
    if target is not None:
        require(target.is_dir() and not target.is_symlink() and runs[-1:] == [target])
        runs = runs[:-1]
    if info.get("attempt") == 2:
        require(runs[-1:] == [source])
    return _intervening(source, runs, info)


def _intervening(source, runs, info):
    if runs[-1:] == [source]:
        return None
    if len(runs) >= 3 and runs[-3] == source:
        # An earlier verifier could have rejected the animated title before
        # acquiring the required second frame. No second frame means no input.
        rejected = runs.pop()
        screen, report = rejected / "recover_progress_1.png", rejected / "cycle_summary.json"
        data = read_json(report)
        require(
            not rejected.is_symlink()
            and all(p.is_file() and not p.is_symlink() for p in (screen, report))
            and all(
                p.name in (screen.name, report.name, "cycle_review.json", "review-case.json")
                for p in rejected.iterdir()
            )
            and data.get("mode") == "endless_15f"
            and data.get("team") == 3
            and data.get("outcome") == "recovery_denied"
            and data.get("error_detail") == MISMATCH
            and not data.get("recovery")
            and not data.get("modules_after")
            and (runs[-1] / report.name).is_file()
            and (runs[-1] / report.name).stat().st_mtime < screen.stat().st_mtime <= report.stat().st_mtime
            and anchors(_ocr(screen), info["noir_opening"], True)
            and same_map(screen, source / "unverified_after.png")
        )
    require(len(runs) >= 2 and runs[-2] == source)
    denied = runs[-1]
    report = read_json(denied / "cycle_summary.json")
    image = denied / "unverified_before.png"
    require(
        not denied.is_symlink()
        and not image.is_symlink()
        and not (denied / "cycle_summary.json").is_symlink()
        and all(
            p.name in ("cycle_summary.json", "unverified_before.png", "cycle_review.json", "review-case.json")
            for p in denied.iterdir()
        )
        and report.get("mode") == "endless_15f"
        and report.get("team") == 3
        and report.get("outcome") == "recovery_denied"
        and report.get("error_detail") == DECLINED
        and not report.get("recovery")
        and not report.get("modules_after")
        and image.is_file()
        and info["interrupted_at"] < image.stat().st_mtime <= (denied / "cycle_summary.json").stat().st_mtime
        and anchors(_ocr(image), info["noir_opening"], True)
        and same_map(image, source / "unverified_after.png")
    )
    return image


def verify(source, info, initial, out, display, *, auto=None):
    """Probe twice. Only an exclusive runner may close its own recorded pause, exactly once."""
    from scripts.ops import mirror_recovery as r

    game = r.current_game_start()
    proof = info["noir_opening"]

    def current():
        require(
            game
            and game <= proof.get("original_start", info["started_at"])
            and r.current_game_start() == game
            and managed_display.active() == display
            and 0 <= time.time() - info["interrupted_at"] <= 1800
            and _matches_files(source, proof)
        )

    current()
    directories = mirror_repair._files(source, True)
    pause = adjacent(source, out if auto is not None else None, info)
    paused = pause is not None
    check_live(initial, proof, display, paused)

    def pair(tag, is_paused):
        for n in (1, 2):
            current()
            path = out / f"recover_{tag}_{n}.png"
            require(not path.exists() and not path.is_symlink())
            sc, rc = r.inspect_screen(display=display, save_path=path, quiet=False)
            require(not rc and sc.get("saved_path") == str(path))
            check_live(sc, proof, display, is_paused)
            require(same_map(path, source / "unverified_after.png"))
        current()
        return sc

    if auto is not None:
        require(r.checkpoint(source, "endless_15f", 3, "full_3") == info)
    frame = pair("progress" if paused else "map", paused)
    if auto is None:
        return True
    if paused:
        require(mirror_repair._files(source, True) == directories and directories[-1:] == [out])
        current()
        (point,) = (i for i in frame["ocr_items"] if i["text"] == "继续")
        auto.check_stop()
        require(auto.mouse_click_settled(round(point["cx"]), round(point["cy"]), isolated=display) is True)
        auto.sleep(0.65)
        pair("map", False)
    r.record_resume(info, out, "mirror_map")
    return True


def recheck(source, out, info, display):
    """Never let an already handled deployment recovery fall back to generic menu input."""
    from scripts.ops import mirror_recovery as r

    final = out / "resume_before.png"
    if info.get("repair"):
        from scripts.ops import mirror_noir_permit

        stop = mirror_noir_permit.owner(source, out, info, display)
        require(info["resumed_scene"] == "mirror_map" and mirror_noir_permit.panel(source, stop, final, info))
        return
    require(
        info["resumed_scene"] == "mirror_map"
        and managed_display.active() == display
        and 0 < (r.current_game_start() or 0) <= info["noir_opening"].get("original_start", info["started_at"])
        and _matches_files(source, info["noir_opening"])
        and anchors(_ocr(final), info["noir_opening"], False)
        and same_map(final, source / "unverified_after.png")
    )
