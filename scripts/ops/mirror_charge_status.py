"""Rejoin a known final-floor status sheet. Never use generic modal confirmation."""

from __future__ import annotations

import time
from pathlib import Path

from scripts.ops import mirror_input_guard
from scripts.ops import mirror_recovery as rc
from scripts.ops.mirror_state import read_json

PACK = "习蛮的顾客"
DENIED = "保存说明窗、原战斗或剩余时限不符，停止接回"


def require(ok):
    if not ok:
        raise rc.RecoveryDenied(DENIED)


def remaining(info, saved):
    """A progress timeout may have battle time left, including an earlier in-game retry."""
    from module.expert.battle_evidence import BATTLE_HARD_LIMIT_SEC, valid_battle_budget
    from scripts.ops.mirror_decisions import _picked_title
    from scripts.ops.mirror_teams import push_matches

    try:
        last = saved["battle_events"][-1]
        row = saved["floor_decisions"][-1]
        left = last["hard_limit_remaining_sec"]
        require(
            info["mode"] == saved["mode"] == "endless_15f"
            and info["team"] == saved["team"] == 3
            and info["preset"] == saved["starlight_preset"] == "full_3"
            and push_matches(saved, exact=True)
            and info["floor"] == saved["max_floor"] == last["floor"] == row["floor"] == 15
            and info["confirmed_pack"] == _picked_title(row) == PACK
            and info["attempt"] == (2 if info.get("charge_closed") else 1)
            and row["last_route"]["path"] == ["boss"]
            and row["last_route"]["enter_clicked"] is True
            and info["last_scene"] == "extreme_battle"
            and not info.get("repair")
            and not info.get("pending_retry")
            and info["entry_starlight"] == saved["entry_starlight"] >= 1100
            and info["modules_before"] == saved["modules_before"] >= 20
            and saved["outcome"] == "stuck_battle_timeout"
            and saved["telemetry"]["defeats"] == 0
            and saved["telemetry"]["hopeless_aborts"] == 0
            and all(saved.get(k) is None for k in ("modules_after", "modules_consumed", "starlight_after"))
            and last["deadline_kind"] == "progress_window"
            and last["deadline_reached"] is True
            and last["stalled"] is True
            and not last.get("exit_scene")
            and not last.get("interrupted_by")
            and last["battle_restarts"] == 1
            and last["last_restart_from"] == [2, 2, 9]
            and last["last_wave_turn"] == info["last_wave_turn"] == [1, 2, 8]
            and not last.get("unconfirmed_wave_turn")
            and last["attempt_advances"] >= 2
            and valid_battle_budget(last)
            and 0 < left < BATTLE_HARD_LIMIT_SEC
            and abs(left + last["elapsed_sec"] - BATTLE_HARD_LIMIT_SEC) <= 0.1
        )
        return left
    except (KeyError, AttributeError, TypeError, IndexError, ValueError) as exc:
        raise rc.RecoveryDenied("缺少原战斗计时证据") from exc


def reference(source, info, now):
    from scripts.ops.mirror_noir_deployment import SIX

    saved = read_json(source / "cycle_summary.json")
    beat = read_json(source / "last_progress.json")
    packet = read_json(source / "handoff_packet.json")
    path = Path(packet["forensic_image_path"])
    game = rc.current_game_start()
    stop = info["interrupted_at"]
    require(
        game
        and game <= info["started_at"] <= info["last_progress_at"] <= stop <= now <= stop + 1800
        and saved["interrupted_at"] == stop
        and stop <= packet["timestamp"] <= stop + 1
        and packet["outcome"] == saved["outcome"]
        and saved["noir_six"] == dict(state="verified", floor=15, selected=SIX)
        and info["source"] == source.name
        and not source.is_symlink()
        and info["last_scene"] == beat["scene"]
        and beat["floor"] == 15
        and beat["battle"]["last_wave_turn"] == info["last_wave_turn"]
        and beat["battle"]["battle_restarts"] == 1
        and not beat["battle"].get("unconfirmed_wave_turn")
        and path.parent == source
        and path.name == f"stuck_oscillation_f15_{int(stop)}.jpg"
        and path.is_file()
        and abs(path.stat().st_mtime - stop) < 5
        and not any(
            (source / name).is_symlink()
            for name in (path.name, "cycle_summary.json", "last_progress.json", "handoff_packet.json")
        )
        and (
            beat == read_json(source.parent.parent / "latest_progress.json")
            or (
                info.get("charge_closed")
                and info["attempt"] == 2
                and read_json(source.parent / info["charge_closed"] / "last_progress.json")
                == read_json(source.parent.parent / "latest_progress.json")
            )
            or (
                info.get("resumed_scene") == "battle"
                and info.get("charge_status_remaining")
                and stop <= info["confirmed_at"] <= now <= info["confirmed_at"] + 90
            )
        )
    )
    return path, game, remaining(info, saved)


def identified(screen, display, game):
    if (
        screen.get("source") != "live_display"
        or not screen.get("display_alive")
        or screen.get("display") != display
        or screen.get("capture_error")
        or screen.get("danger_flags")
        or screen.get("scene") != "battle"
        or screen.get("image_size") != [2560, 1440]
        or screen.get("floor_hint") not in (None, 15)
        or screen.get("wave_hint") not in (None, "WAVE 1/2")
        or screen["processes"]["ops_runners"]
        or not game
        or rc.current_game_start(candidates=screen["processes"]["limbus"]) != game
    ):
        return False
    items = screen["ocr_items"]
    words = [item["text"] for item in items]
    if len(words) != screen["ocr_total"] or any(
        k in "".join(words)
        for k in ("放弃", "购买", "是否", "取消", "确定", "退出", "重试", "结算", "兑换", "服务器", "消耗狂气")
    ):
        return False
    for label, x, y in (
        ("WAVE", 57, 73),
        ("1/2", 143, 74),
        ("TURN", 57, 147),
        ("8", 143, 146),
        ("状态效果", 1280, 243),
        ("保存", 989, 486),
        ("特殊充能", 1023, 543),
        ("最大层数：20", 1055, 586),
        ("累计消耗层数：75", 1069, 751),
        ("确认", 1314, 990),
    ):
        if words.count(label) != 1:
            return False
        item = items[words.index(label)]
        if not (0.90 <= item["score"] <= 1 and abs(item["cx"] - x) <= 24 and abs(item["cy"] - y) <= 16):
            return False
    return True


def target(frame):
    from module.expert import extreme_battle as battle
    from module.expert import screen_state as ss

    require(
        ss.charge_status_layout(frame)
        and battle._read_wave_turn(frame, 1.0) == ("1/2", "8")
        and not ss.detect_battle_detail_drawer_bgr(frame)[0]
    )
    point = ss.trial_status_target(frame)
    require(point is not None)
    return point


def same_board(old, fresh):
    import cv2

    for x, y, r, b in ((7, 36, 207, 185), (712, 136, 1848, 1103), (570, 1159, 2050, 1425), (840, 470, 934, 559)):
        a, c = old[y:b, x:r], fresh[y:b, x:r]
        require(
            a.shape == c.shape
            and a.std() > 5
            and cv2.absdiff(a, c).mean() < 6
            and cv2.matchTemplate(c, a, cv2.TM_CCOEFF_NORMED)[0, 0] > 0.975
        )


def matches(source, info, screen, display, now):
    """No input. Both coordinator and exclusive child inspect the forensic image and live HUD."""
    if info.get("confirmed_pack") != PACK or info.get("last_wave_turn") != [1, 2, 8]:
        return False
    if info.get("charge_closed"):
        rc.check_screen(screen)
        return True  # land() verifies the full receipt and two new frames before recording attempt two.
    import cv2

    try:
        path, game, _ = reference(source, info, now)
        if not identified(screen, display, game) or not mirror_input_guard.idle(display):
            return False
        return bool(target(cv2.imread(str(path))))
    except (OSError, ValueError, KeyError, AttributeError, TypeError, IndexError, rc.RecoveryDenied, cv2.error):
        return False


def repaired(loop, state, case, original):
    from scripts.ops.mirror_local_resume import _BUSY, repair_version

    return (
        not any(state.get(k) for k in _BUSY)
        and state.get("infra_strikes") == 2
        and case.get("prior_strikes") == 1
        and original.get("prior_strikes") == 0
        and case.get("issue") == "recovery_denied:F0"
        and original.get("issue") == "stuck_battle_timeout:F15"
        and bool(repair_version(loop, case["commit"], "charge_status"))
    )


def land(source, folder, info, display):
    from scripts.ops import mirror_victory

    previous = rc._previous_run(folder)
    if info.get("charge_closed"):
        require(previous and previous.name == info["charge_closed"])
        screen, code = rc.inspect_screen(display=display, no_save=True)
        require(not code)
        verify_closed(source, info, screen, display, time.time(), folder)
        previous = rc._previous_run(previous)
    if previous != source:
        require(
            previous
            and not previous.is_symlink()
            and rc._previous_run(previous) == source
            and all(p.is_file() and not p.is_symlink() for p in previous.iterdir())
            and {p.name for p in previous.iterdir()} == {"cycle_summary.json", "review-case.json", "cycle_review.json"}
        )
        denied = read_json(previous / "cycle_summary.json")
        require(
            denied.get("error_detail") == mirror_victory.UNKNOWN_PANEL
            and denied.get("outcome") == "recovery_denied"
            and denied.get("team") == 3
            and denied.get("mode") == "endless_15f"
        )
    require(
        not folder.is_symlink()
        and folder.parent == source.parent
        and rc.managed_display.matches(display)
        and info == rc.checkpoint(source, "endless_15f", 3, "full_3")
    )
    _, _, left = reference(source, info, time.time())
    info.update(charge_status_remaining=left)
    rc.record_resume(info, folder, "battle")


def acknowledge(controller, source, info):
    """A single labelled dismissal after registry, time and identity checks. Never submit a turn."""
    import cv2
    import numpy as np

    from module.expert import extreme_battle as battle
    from module.expert import screen_state as ss

    require(controller is not None and controller.display and mirror_input_guard.idle(controller.display))
    path, game, left = reference(source, info, time.time())
    require(
        game == controller.game
        and left == info["charge_status_remaining"]
        and read_json(controller.folder / "recovery.json") == info
    )
    if info.get("charge_closed"):
        closed = prior_closure(source, info)
        shot = controller.frame()
        require(shot is not None and shot.size == (2560, 1440))
        unlit_board(
            cv2.cvtColor(np.asarray(shot), cv2.COLOR_RGB2BGR), cv2.imread(str(closed / "charge_status_after.png"))
        )
        controller.check()
        return
    old = cv2.imread(str(path))
    point = target(old)
    previous = None
    for _ in range(2):
        shot = controller.frame()
        require(shot is not None and shot.size == (2560, 1440))
        live = cv2.cvtColor(np.asarray(shot), cv2.COLOR_RGB2BGR)
        confirmed = target(live)
        same_board(old, live)
        require(max(abs(a - b) for a, b in zip(point, confirmed)) <= 8)
        if previous is not None:
            require(not np.array_equal(previous, live))
        previous = live
    controller.record("charge_status_before", shot)
    controller.check()
    require(
        controller.auto.mouse_click_settled(*confirmed, isolated=controller.display, expires=time.monotonic() + 1.5)
        is True
    )
    controller.auto.sleep(0.45)
    shot = controller.frame()
    require(shot is not None and shot.size == (2560, 1440))
    frame = cv2.cvtColor(np.asarray(shot), cv2.COLOR_RGB2BGR)
    controller.record("charge_status_after", shot)
    require(
        not ss.trial_status_layout(frame)
        and not ss.detect_battle_detail_drawer_bgr(frame)[0]
        and battle._read_wave_turn(frame, 1.0) == ("1/2", "8")
    )
    if not battle._selection_buttons(frame, 1.0):
        unlit_board(frame)
    controller.check()


def unlit_board(frame, reference=None):
    """Recognize the win-rate and damage controls, not permission to press Start."""
    import cv2

    from module.expert import extreme_battle as battle
    from module.expert import screen_state as ss

    require(
        frame is not None
        and frame.shape == (1440, 2560, 3)
        and not ss.trial_status_layout(frame)
        and not ss.detect_battle_detail_drawer_bgr(frame)[0]
        and not battle._is_ego_wheel_open(frame)[0]
        and battle._read_wave_turn(frame, 1.0) == ("1/2", "8")
    )
    names, xy = ss._safe_ocr(frame[1030:1220, 1750:2000])
    require(
        names == ["胜率", "伤害"]
        and len(xy) == 2
        and all(abs(x - 108) <= 12 and abs(y - target) <= 10 for (x, y), target in zip(xy, (61, 140)))
    )
    if reference is None:
        return
    require(reference.shape == frame.shape)
    for x, y, r, b in ((7, 36, 207, 185), (575, 1213, 1707, 1425), (1400, 1017, 2006, 1189), (790, 1019, 1543, 1197)):
        a, c = reference[y:b, x:r], frame[y:b, x:r]
        require(
            a.std() > 10 and cv2.absdiff(a, c).mean() < 5 and cv2.matchTemplate(c, a, cv2.TM_CCOEFF_NORMED)[0, 0] > 0.99
        )


def counted(source, info):
    """Account for a prior dismissal even if it stopped before the first battle dispatch."""
    from scripts.ops.mirror_repair import _files

    if info.get("confirmed_pack") != PACK or info.get("attempt") != 1 or info.get("last_wave_turn") != [1, 2, 8]:
        return info
    following = [p for p in _files(source, True) if p > source]
    if len(following) < 2:
        return info
    denied, closed = following[:2]
    receipt = read_json(closed / "recovery.json")
    if not receipt.get("charge_status_remaining") or receipt.get("source") != source.name:
        return info
    require(
        not closed.is_symlink()
        and not denied.is_symlink()
        and all(receipt.get(k) == v for k, v in info.items())
        and receipt["resumed_scene"] == "battle"
        and receipt["attempt"] < rc.MAX_SAME_FLOOR
        and len(following) <= 3
        and (
            len(following) == 2
            or not (following[2] / "cycle_summary.json").exists()
            or read_json(following[2] / "cycle_summary.json").get("outcome") == "running"
        )
    )
    return dict(info, attempt=receipt["attempt"] + 1, charge_closed=closed.name)


def prior_closure(source, info):
    from scripts.ops import mirror_victory
    from scripts.ops.mirror_review import replay_case

    closed = source.parent / info["charge_closed"]
    denied = rc._previous_run(closed)
    require(
        closed.parent == source.parent
        and closed.name == info["charge_closed"]
        and denied
        and rc._previous_run(denied) == source
        and not denied.is_symlink()
        and not closed.is_symlink()
    )
    reports = {"review-case.json", "cycle_summary.json", "cycle_review.json"}
    for path, files in (
        (denied, reports),
        (
            closed,
            reports
            | {
                "recovery.json",
                "last_progress.json",
                "charge_status_after.png",
                "charge_status_before.png",
                "resume_before.png",
                "floor_decisions.json",
            },
        ),
    ):
        require(
            all(p.is_file() and not p.is_symlink() for p in path.iterdir())
            and {p.name for p in path.iterdir()} == files
        )
    for i, path in enumerate((source, denied, closed)):
        case = read_json(path / "review-case.json")
        require(case["run"] == path.name and case["prior_strikes"] == i and replay_case(case))
        if i:
            stop = read_json(path / "cycle_summary.json")
            require(
                case["expected"] == "STALLED"
                and case["issue"] == "recovery_denied:F0"
                and case["previous_issue"] == ("stuck_battle_timeout:F15" if i == 1 else "recovery_denied:F0")
                and set(stop) == {"mode", "team", "outcome", "error_detail", "timestamp"}
                and stop["mode"] == "endless_15f"
                and stop["team"] == 3
                and stop["outcome"] == "recovery_denied"
                and stop["error_detail"] == (mirror_victory.UNKNOWN_PANEL if i == 1 else DENIED)
            )
        else:
            require(
                case["expected"] == "STARTING"
                and case["resume_checked"] is True
                and case["issue"] == "stuck_battle_timeout:F15"
            )
    first = read_json(closed / "recovery.json")
    beat = read_json(closed / "last_progress.json")
    require(
        first["source"] == source.name
        and first["attempt"] == 1
        and first["floor"] == 15
        and first["charge_status_remaining"] == remaining(info, read_json(source / "cycle_summary.json"))
        and beat["scene"] == "start"
        and beat["progress_seq"] == 1
        and not beat.get("battle")
        and beat["floor"] == 15
        and first["confirmed_at"]
        <= beat["started_at"]
        <= (closed / "charge_status_before.png").stat().st_mtime
        <= (closed / "charge_status_after.png").stat().st_mtime
        <= (closed / "cycle_summary.json").stat().st_mtime
        and not read_json(closed / "floor_decisions.json").get("floors")
    )
    return closed


def verify_closed(source, info, screen, display, now, folder=None):
    from tempfile import TemporaryDirectory

    import cv2
    import numpy as np

    closed = prior_closure(source, info)
    require(read_json(closed / "last_progress.json") == read_json(source.parent.parent / "latest_progress.json"))
    path, game, _ = reference(source, info, now)
    old = cv2.imread(str(path))
    before = cv2.imread(str(closed / "charge_status_before.png"))
    target(before)
    same_board(old, before)
    post = cv2.imread(str(closed / "charge_status_after.png"))
    unlit_board(post)

    def guard(sc):
        rc.check_screen(sc)
        require(
            sc["display"] == display
            and rc.managed_display.matches(display)
            and sc["scene"] == "battle"
            and sc.get("floor_hint") in (None, 15)
            and sc.get("wave_hint") in (None, "WAVE 1/2")
            and rc.current_game_start(candidates=sc["processes"]["limbus"]) == game
        )

    guard(screen)
    require(mirror_input_guard.idle(display))
    with TemporaryDirectory(prefix="aalc-charge-") as tmp:
        previous = None
        for n in (1, 2):
            png = (folder or Path(tmp)) / f"charge_board_{n}.png"
            require(not png.exists() and not png.is_symlink())
            sc, code = rc.inspect_screen(display=display, save_path=png, quiet=False)
            require(not code and sc["saved_path"] == str(png))
            guard(sc)
            live = cv2.imread(str(png))
            unlit_board(live, post)
            require(previous is None or not np.array_equal(previous, live))
            previous = live
    require(
        rc.current_game_start() == game
        and mirror_input_guard.idle(display)
        and prior_closure(source, info) == closed
        and read_json(closed / "last_progress.json") == read_json(source.parent.parent / "latest_progress.json")
    )


def after_dismissal(loop, state, display, now):
    """Only one new verified build may hand the already-closed board to the normal runner."""
    import cv2

    from scripts.ops.mirror_local_resume import _BUSY, repair_version
    from scripts.ops.mirror_repair import _files

    try:
        last = Path(state["run_dir"])
        if (
            not display
            or state["phase"] != "STALLED"
            or state.get("wait_reason") != DENIED
            or state["previous_issue"] != "recovery_denied:F0"
            or state.get("infra_strikes") != 3
            or any(state.get(k) for k in _BUSY)
            or last.parent != loop.LOOP_DIR
            or read_json(last / "review-case.json")["commit"] != state["commit_at_launch"]
            or not repair_version(loop, state["commit_at_launch"], "charge_status")
        ):
            return None
        denied = rc._previous_run(last)
        source = rc._previous_run(denied)
        require(_files(source, True)[-3:] == [source, denied, last])
        info = rc.checkpoint(source, "endless_15f", 3, "full_3")
        require(info.get("charge_closed") == last.name and info["attempt"] == 2)
        screen, code = rc.inspect_screen(display=display, no_save=True)
        require(not code)
        verify_closed(source, info, screen, display, now)
        return source
    except (TypeError, ValueError, AttributeError, IndexError, OSError, KeyError, rc.RecoveryDenied, cv2.error):
        return None
