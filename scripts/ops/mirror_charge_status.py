"""Rejoin a known final-floor status sheet. Never use generic modal confirmation."""

from __future__ import annotations

import time
from pathlib import Path

from scripts.ops import mirror_input_guard
from scripts.ops import mirror_recovery as rc
from scripts.ops.mirror_state import read_json

PACK = "习蛮的顾客"


def require(ok):
    if not ok:
        raise rc.RecoveryDenied("保存说明窗、原战斗或剩余时限不符，停止接回")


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
            and info["attempt"] == 1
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
        and battle._selection_buttons(frame, 1.0)
    )
    controller.check()
