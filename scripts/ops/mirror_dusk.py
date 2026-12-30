"""Read-only landing after the long five-floor Amber encounter alternates ENEMY and WAVE."""

from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ops import managed_display, mirror_input_guard
from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_decisions import _picked_title
from scripts.ops.mirror_state import read_json


def eligible(info, saved, game, now):
    try:
        e = saved["battle_events"][-1]
        row = saved["floor_decisions"][-1]
        marker = info["last_wave_turn"]
        pending = e["unconfirmed_wave_turn"]
        return bool(
            info["mode"] == saved["mode"] == "farm_hard"
            and info["preset"] == saved["starlight_preset"] == "value"
            and info["team"] == saved["team"] == saved["formation_number"] == 2
            and info["floor"] == saved["max_floor"] == e["floor"] == row["floor"] == 5
            and info["last_scene"] == "battle"
            and info["attempt"] == 1
            and not saved.get("recovery")
            and not info.get("farm_stage")
            and saved["outcome"] == "stuck_battle_timeout"
            and saved["opening_cost"] == 30
            and saved["entry_starlight"] >= 30
            and info["modules_before"] == saved["modules_before"] >= 20
            and all(saved.get(k) is None for k in ("modules_after", "modules_consumed", "starlight_after"))
            and _picked_title(row) in ("黄昏", "琥珀色的黄昏")
            and row["last_route"]["path"] == ["boss"]
            and row["last_route"]["enter_clicked"] is True
            and e["deadline_kind"] == "stage_timeout"
            and e["deadline_reached"] is True
            and e["stalled"] is True
            and not e.get("exit_scene")
            and 0 < e["hard_limit_remaining_sec"] < 1800
            and e["verified_advances"] >= 2
            and e["battle_restarts"] == 0
            and e["wave_rosters"][-1]["last_visible"] == 7
            and e["last_wave_turn"] == marker
            and marker[:2] == pending[:2] == [1, 1]
            and 1 <= marker[2] < pending[2] <= marker[2] + 4
            and 0
            < game
            <= info["started_at"]
            <= saved["interrupted_at"]
            == info["interrupted_at"]
            <= now
            <= info["interrupted_at"] + 1800
        )
    except (KeyError, AttributeError, IndexError, TypeError, ValueError):
        return False


def same_row(a, b):
    import cv2
    import numpy as np

    if a is b or np.array_equal(a, b):
        return False
    for x in (720, 882, 1044, 1207, 1369, 1531, 1693):
        left, right = (f[1280:1358, x - 42 : x + 42] for f in (a, b))
        if min(left.std(), right.std()) < 15 or cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.98:
            return False
    return True


def confirm(capture, minimum, limit):
    """Only actual WAVE readings count. Never synthesize a turn from submit attempts."""
    previous = turn = None
    for n in range(limit):
        sample = capture(n)
        if sample is None and turn is None:
            continue
        if not sample:
            break
        label, value, screen, frame = sample
        if type(value) is not int or not minimum <= value <= minimum + 4 or (turn is not None and value != turn):
            break
        turn = value
        if label in ("ENEMY", "FADE"):
            continue
        if label != "WAVE 1/1":
            break
        if previous is not None:
            if same_row(previous, frame):
                return screen
            break
        previous = frame
    raise recovery.RecoveryDenied("黄昏未取得相同回合的双帧波次和七名队员，保留现场")


def landing(source, info, initial, display):
    """The runner and coordinator each re-bind the source before using existing normal checks."""
    if not source or info.get("mode") != "farm_hard" or info.get("floor") != 5 or info.get("team") != 2:
        return initial
    import cv2

    from module.expert import extreme_battle as battle
    from module.expert.battle_evidence import valid_battle_budget
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, trial_status_layout
    from scripts.ops.mirror_repair import _files

    saved = read_json(source / "cycle_summary.json")
    game = recovery.current_game_start()
    if not eligible(info, saved, game, time.time()):
        return initial
    path = source / "stuck_oscillation_f5_{}.jpg".format(int(info["interrupted_at"]))
    beat = read_json(source / "last_progress.json")
    event = saved["battle_events"][-1]
    if not path.is_file() or path.is_symlink() or not battle._playback_without_bar(cv2.imread(str(path)), 1.0):
        return initial
    if (
        abs(path.stat().st_mtime - info["interrupted_at"]) > 5
        or source.name != info["source"]
        or beat.get("battle", {}).get("unconfirmed_wave_turn") != event["unconfirmed_wave_turn"]
        or not valid_battle_budget(event)
        or beat.get("started_at") != info["started_at"]
        or not mirror_input_guard.idle(display)
    ):
        raise recovery.RecoveryDenied("黄昏原始时限、归属或战斗凭据不一致")

    def owned():
        files = _files(source, False)
        if (
            managed_display.active() != display
            or recovery.current_game_start() != game
            or not display
            or source not in files[-2:]
            or beat != read_json(source.parent / "latest_progress.json")
            or info != recovery.checkpoint(source, "farm_hard", 2, "value")
            or saved != read_json(source / "cycle_summary.json")
            or time.time() > info["interrupted_at"] + 1800
        ):
            raise recovery.RecoveryDenied("黄昏控制权或原战斗记录变化")

    def check(screen):
        recovery.check_screen(screen)
        if (
            screen["display"] != display
            or screen["scene"] not in ("battle", "unknown")
            or screen.get("floor_hint") not in (None, 5)
            or screen.get("wave_hint") not in (None, "WAVE 1/1")
            or recovery.current_game_start(candidates=screen["processes"]["limbus"]) != game
        ):
            raise recovery.RecoveryDenied("黄昏画面与当前游戏不符")

    owned()
    check(initial)
    until = time.monotonic() + 100
    with TemporaryDirectory(prefix="aalc-amber-") as tmp:

        def capture(n):
            if time.monotonic() >= until or managed_display.active() != display:
                raise recovery.RecoveryDenied("黄昏等待结束，不提交操作")
            file = Path(tmp) / f"board{n}.png"
            sc, err = recovery.inspect_screen(display=display, save_path=file, quiet=False)
            if err or sc.get("saved_path") != str(file):
                raise recovery.RecoveryDenied("黄昏画面未保存")
            check(sc)
            f = cv2.imread(str(file))
            if f is None or f.shape != (1440, 2560, 3):
                raise recovery.RecoveryDenied("黄昏尺寸变化")
            if battle._playback_without_bar(f, 1.0):
                time.sleep(1.0)
                return None
            if (
                sc["scene"] != "battle"
                or trial_status_layout(f)
                or detect_battle_detail_drawer_bgr(f)[0]
                or battle._is_ego_wheel_open(f)[0]
                or battle._fielded_layout(f) != [True] * 7
                or not battle._selection_buttons(f, 1.0)
            ):
                raise recovery.RecoveryDenied("黄昏未见七人选牌界面")
            hud = recovery._battle_hud(file)
            if not hud:
                # Animated ENEMY slides through the wave fraction. An isolated
                # TURN can veto a change, but cannot confirm a wave.
                rows = [r for r in recovery._corner_items(sc) if r["cy"] > 110]
                if (len(rows) != 2 or rows[0]["text"] != "TURN" or not rows[1]["text"].isdigit()
                        or min(r["score"] for r in rows) < .90):
                    raise recovery.RecoveryDenied("黄昏未确认回合")
                return "FADE", int(rows[1]["text"]), sc, f
            if hud[0] == "WAVE 1/1" and sc.get("wave_hint") is None:
                return "FADE", hud[1], sc, f
            return *hud, sc, f

        board = confirm(capture, event["unconfirmed_wave_turn"][2], 48)
    owned()
    if not mirror_input_guard.idle(display):
        raise recovery.RecoveryDenied("隔离窗口有输入")
    return board
