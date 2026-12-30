"""Resume the first Calendar wave only after a proven, unsubmitted six-slot wheel stop."""

from __future__ import annotations

import re
import time

import cv2
import numpy as np

from module.expert.battle_evidence import BATTLE_HARD_LIMIT_SEC, valid_battle_budget
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import MAO_FAUST, push_matches

PACK = "身负重担者们"
MARKER = [1, 3, 1]
ERR = "未核实终末日历同一首回合和六人选牌栏，停止接回"


def require(ok):
    if not ok:
        from scripts.ops.mirror_recovery import RecoveryDenied

        raise RecoveryDenied(ERR)


def remaining(events):
    """Both failed dispatches consumed time on one live board."""
    require(isinstance(events, list) and len(events) >= 2)
    left = BATTLE_HARD_LIMIT_SEC
    for ev in events[-2:]:
        require(isinstance(ev, dict))
        observations = ev.get("clash_observations")
        require(isinstance(observations, list) and len(observations) == 1)
        row = observations[0]
        require(isinstance(row, dict))
        spent = ev.get("elapsed_sec")
        remaining = ev.get("hard_limit_remaining_sec")
        require(
            valid_battle_budget(ev)
            and ev.get("floor") == 15
            and ev.get("stalled") is True
            and ev.get("deadline_reached") is False
            and ev.get("last_wave_turn") == MARKER
            and ev.get("recent_wave_turns") == [MARKER]
            and ev.get("verified_advances") == ev.get("battle_restarts") == ev.get("progress_updates") == 0
            and not ev.get("exit_scene")
            and not ev.get("interrupted_by")
            and not ev.get("unconfirmed_wave_turn")
            and row.get("wheel_hold") == "unresolved"
            and row.get("marker") == MARKER
            and row.get("slots") == row.get("fielded") == 6
            and row.get("key") is False
            and row.get("departed") is False
            and row.get("switched") == 0
            and not row.get("reassignments")
            and type(spent) in (float, int)
            and 0 < spent <= BATTLE_HARD_LIMIT_SEC
            and type(remaining) in (float, int)
            and 0 < remaining <= BATTLE_HARD_LIMIT_SEC
            and abs(BATTLE_HARD_LIMIT_SEC - remaining - spent) <= 10
        )
        left -= max(spent, BATTLE_HARD_LIMIT_SEC - remaining)
    require(0 < left < BATTLE_HARD_LIMIT_SEC)
    return round(left, 2)


def board(frame):
    from module.expert import extreme_battle as battle
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, trial_status_layout

    return (
        frame is not None
        and frame.shape == (1440, 2560, 3)
        and not trial_status_layout(frame)
        and not battle._lowered_controls(frame, 1.0)
        and battle._read_wave_turn(frame, 1.0) == ("1/3", "1")
        and battle._fielded_layout(frame) == [True] * 6
        and not detect_battle_detail_drawer_bgr(frame)[0]
        and battle.full_six_controls(frame, 1.0, battle._detect_orange_gear_center(frame, 1.0))
    )


def same(left, right, *, current):
    if left is None or right is None or left.shape != right.shape or left.shape != (1440, 2560, 3):
        return False
    # Win rate and damage produced different initial links. After the second
    # stall the exact selected row, not just the team's portraits, must match.
    rects = [
        (13, 29, 211, 186),
        (718, 1250, 1692, 1416),
        (2418, 265, 2520, 737),
        (1700, 1010, 1853, 1210),
    ]
    if current:
        rects.extend([(730, 1070, 1663, 1244), (1884, 1053, 2039, 1210)])
    for x, y, u, v in rects:
        a, b = (cv2.cvtColor(f[y:v, x:u], cv2.COLOR_BGR2GRAY) for f in (left, right))
        if min(a.std(), b.std()) < 10 or not cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.975:
            return False
    # The title and HP digits drift together while the boss idles. Search
    # just that strip within ten pixels, leaving the HUD and bar fixed.
    ref = cv2.cvtColor(left[709:797, 2018:2160], cv2.COLOR_BGR2GRAY)
    roi = cv2.cvtColor(right[699:807, 2008:2170], cv2.COLOR_BGR2GRAY)
    if min(ref.std(), roi.std()) < 10:
        return False
    match = cv2.matchTemplate(cv2.GaussianBlur(roi, (5, 5), 0), cv2.GaussianBlur(ref, (5, 5), 0), cv2.TM_CCOEFF_NORMED)
    return bool(match.max() >= 0.975)


def _frames(source):
    paths = sorted(source.glob("stuck_oscillation_f15_*.jpg"))
    require(
        len(paths) == 2
        and not source.is_symlink()
        and all(
            f.is_file() and not f.is_symlink() and re.fullmatch(r"stuck_oscillation_f15_\d+\.jpg", f.name)
            for f in paths
        )
    )
    return paths


def stopped(source, saved, beat, packet, shot, frame):
    from scripts.ops import mirror_decisions
    from scripts.ops import mirror_recovery as rc
    from scripts.ops.mirror_noir_deployment import FILES, SIX
    from scripts.ops.mirror_noir_opening import signature

    try:
        prior = saved["recovery"]
        saved_at = packet["timestamp"]
        first, last = _frames(source)
        previous = rc._previous_run(source)
        require(
            saved["team"] == 3
            and push_matches(saved, exact=True)
            and saved["noir_dyehouse"] is True
            and saved["noir_faust"] == MAO_FAUST
            and saved["noir_six"] == dict(state="verified", floor=15, selected=SIX)
            and saved["modules_before"] >= 20
            and saved.get("modules_consumed") is None
            and saved["opening_cost"] == 0
            and saved["owned_gifts"]
            and saved["trial_ledger"]
            and last == shot
            and previous
            and prior["source"] == saved["advisor_source"] == previous.name
            and not previous.is_symlink()
            and prior["resumed_scene"] == "deployment"
            and saved["start_floor"] == prior["floor"] == 6
            and prior["attempt"] == 1
            and not prior.get("repair")
            and prior["noir_deployment"]["game"] == rc.current_game_start()
            and prior["noir_deployment"]["selected"] == SIX
            and signature(previous, FILES) == prior["noir_deployment"]["files"]
            and prior == read_json(source / "recovery.json")
            and not (source / "recovery.json").is_symlink()
            and all(prior[k] == saved[k] for k in ("team", "mode", "entry_starlight", "modules_before"))
            and read_json(source / "cycle_summary.json") == saved
            and rc._selected_pack(source, 15) == PACK
            and mirror_decisions.compact_decisions(source) == saved["floor_decisions"]
            and beat["started_at"]
            <= first.stat().st_mtime
            <= beat["last_progress_at"]
            <= last.stat().st_mtime
            <= saved_at
            and 0 <= time.time() - saved_at <= 7200
            and packet["last_battle"]
            == {k: v for k, v in saved["battle_events"][-1].items() if k != "recent_wave_turns"}
        )
        route = saved["floor_decisions"][-1]["last_route"]
        require(route["path"] == ["boss"] and route["map_alive"] == 12 and route["enter_clicked"] is True)
        remaining(saved["battle_events"])
        old = cv2.imread(str(first))
        require(board(old) and board(frame) and same(old, frame, current=False))
        return dict(saved, interrupted_at=saved_at), "calendar_six", list(MARKER)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OSError) as exc:
        raise rc.RecoveryDenied(ERR) from exc


def _owner(source, out, info, display, live):
    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair

    expected = [source, out] if live else [source]
    require(
        mirror_repair._files(source, True)[-len(expected) :] == expected
        and not out.is_symlink()
        and info.get("calendar_six") is True
        and info.get("attempt") == 1
        and info.get("last_wave_turn") == MARKER
        and info.get("confirmed_pack") == PACK
        and info["floor"] == 15
        and info["team"] == 3
        and info["modules_before"] >= 20
        and info["source"] == source.name
        and 0 <= time.time() - info["interrupted_at"] <= 7200
        and rc.managed_display.matches(display)
        and rc.current_game_start() == read_json(source / "recovery.json")["noir_deployment"]["game"]
    )


def _win_rate(frame):
    """A lit upper selector and unlit lower selector. Labels are checked by board()."""

    def red(y):
        patch = frame[y - 24 : y + 24, 1885:2025]
        return cv2.countNonZero(cv2.inRange(patch, (0, 0, 145), (100, 120, 255))) / (48 * 140)

    return red(1090) > 0.4 and red(1170) < 0.12


def handoff_path(source):
    from scripts.ops import mirror_repair

    return mirror_repair.STATE / f"{source.name}-calendar-win-rate.json"


def _reference(source, info):
    """Ordinary recovery requires the last selection. Only an explicit, bound return
    of control can select the other previously documented, unsubmitted board."""
    import os

    from scripts.ops import mirror_recovery as rc
    from scripts.ops.mirror_noir_opening import signature

    first, last = _frames(source)
    path = handoff_path(source)
    if not path.exists() and not path.is_symlink():
        require(not info.get("calendar_win_rate"))
        return cv2.imread(str(last)), None
    try:
        st = path.lstat()
        require(
            not path.is_symlink()
            and not path.parent.is_symlink()
            and path.is_file()
            and st.st_uid == os.getuid()
            and st.st_nlink == 1
            and not st.st_mode & 0o077
        )
        approval = read_json(path)
        require(
            approval["source"] == source.name == info["source"]
            and approval["selection"] == "win_rate"
            and approval["game"] == rc.current_game_start()
            and approval["attempt"] == info["attempt"] == 1
            and approval["marker"] == info["last_wave_turn"] == MARKER
            and approval["interrupted_at"] == info["interrupted_at"] <= approval["issued_at"] <= st.st_mtime + 1
            and st.st_mtime <= time.time()
            and 0 <= time.time() - info["interrupted_at"] <= 7200
            and approval["files"] == signature(source, (first.name, last.name, "cycle_summary.json", "recovery.json"))
            and ("calendar_win_rate" not in info or approval == info["calendar_win_rate"])
        )
        ref = cv2.imread(str(first))
        require(board(ref) and _win_rate(ref))
        return ref, approval
    except (KeyError, OSError, TypeError, ValueError) as exc:
        raise rc.RecoveryDenied(ERR) from exc


def keep_selection(source, out, info, display, frame):
    """A handoff may preserve an existing link for clash evaluation, never auto-submit it."""
    from scripts.ops import mirror_input_guard

    _owner(source, out, info, display, True)
    require(
        info.get("calendar_win_rate")
        and info == read_json(out / "recovery.json")
        and info.get("resumed_scene") == "battle"
        and not (out / "resume_before.png").is_symlink()
    )
    ref, approval = _reference(source, info)
    require(
        approval
        and board(frame)
        and _win_rate(frame)
        and same(ref, frame, current=True)
        and same(cv2.imread(str(out / "resume_before.png")), frame, current=True)
        and mirror_input_guard.idle(display)
    )
    return True


def verify(source, out, info, display, *, live=True):
    from scripts.ops import mirror_recovery as rc

    _owner(source, out, info, display, live)
    reference, approval = _reference(source, info)
    previous = None
    for i in (1, 2):
        path = out / f"recover_battle_{i}.png"
        require(not path.exists() and not path.is_symlink())
        screen, code = rc.inspect_screen(display=display, save_path=path, quiet=False)
        require(not code and screen.get("saved_path") == str(path))
        rc.check_screen(screen)
        require(
            screen.get("scene") == "battle"
            and screen.get("floor_hint") in (None, 15)
            and screen.get("display") == display
            and {"START", "终末日历", "胜率", "伤害"} <= set(rc._words(screen))
        )
        frame = cv2.imread(str(path))
        require(board(frame) and same(reference, frame, current=True) and (not approval or _win_rate(frame)))
        if previous is not None:
            require(not np.array_equal(frame, previous) and same(previous, frame, current=True))
        previous = frame
        _owner(source, out, info, display, live)
    if approval and live:
        info["calendar_win_rate"] = approval
    return True


def recheck(source, out, info, display):
    _owner(source, out, info, display, True)
    before = out / "resume_before.png"
    require(not before.is_symlink() and info["resumed_scene"] == "battle" and info == read_json(out / "recovery.json"))
    frame = cv2.imread(str(before))
    reference, approval = _reference(source, info)
    require(
        approval == info.get("calendar_win_rate")
        and board(frame)
        and same(reference, frame, current=True)
        and (not approval or _win_rate(frame))
    )
