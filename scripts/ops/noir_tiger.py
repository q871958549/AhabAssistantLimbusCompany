"""Recover the unsubmitted pair on the winged tiger, never infer a loss or an extra skill."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from module.expert.battle_evidence import valid_battle_budget
from scripts.ops import managed_display, mirror_input_guard, mirror_repair, mirror_teams

PACK = "插翅虎"
KIND = "tiger_pair"
MARKER = [1, 1, 10]
HUD = ("WAVE 1/1", 10)


def require(condition: object) -> None:
    mirror_repair._require(condition, "未核实十四层两人原战，保留现场")


def remaining(saved: dict) -> float:
    from scripts.ops.mirror_recovery import RecoveryDenied

    try:
        first, last = saved["battle_events"][-2:]
        require(
            mirror_teams.push_matches(saved, exact=True)
            and saved["team"] == 3
            and saved.get("modules_after") is None
            and saved.get("starlight_after") is None
            and saved["max_floor"] == 14
            and saved["modules_before"] >= 20
            and saved["entry_starlight"] >= 1100
            and saved["starlight_preset"] == "full_3"
            and saved["outcome"] == "stuck_repeated_battle"
            and saved["noir_six"] == dict(state="verified", floor=14, selected=[1, 3, 4, 6, 8, 9])
            and first["verified_advances"] > 0
            and last["verified_advances"] == 0
        )
        for event in (first, last):
            obs = event["clash_observations"][-1]
            require(
                event["floor"] == 14
                and valid_battle_budget(event)
                and event["stalled"] is True
                and event["battle_restarts"] == 0
                and event["deadline_reached"] is False
                and not event.get("exit_scene")
                and not event.get("interrupted_by")
                and not event.get("unconfirmed_wave_turn")
                and event["last_wave_turn"] == event["recent_wave_turns"][-1] == obs["marker"] == MARKER
                and obs.get("wheel_hold") == "unresolved"
                and obs.get("key") is False
                and obs.get("departed") is False
                and obs["slots"] == 3
                and obs["attempt"] == 0
                and obs["switched"] == 0
                and 0 < event["elapsed_sec"] <= 1800.1 - event["hard_limit_remaining_sec"]
            )
        left = first["hard_limit_remaining_sec"] - (1800 - last["hard_limit_remaining_sec"])
        require(0 < left < first["hard_limit_remaining_sec"] <= 1800)
        return round(left, 2)
    except mirror_repair.ERRORS as exc:
        raise RecoveryDenied("原战计时记录不完整") from exc


def clock(info: dict, saved: dict) -> float:
    require(
        info.get("attempt") == 1
        and info.get("resumed_scene") == "battle"
        and info.get("verified_hud") == list(HUD)
        and info.get("floor") == 14
        and info.get("confirmed_pack") == PACK
        and info.get("last_wave_turn") == MARKER
        and info.get("preset") == "full_3"
        and all(info.get(k) == saved.get(k) for k in ("team", "mode", "modules_before", "entry_starlight"))
    )
    return remaining(saved)


def board(frame: np.ndarray) -> bool:
    from module.expert import extreme_battle as b

    if (
        frame is None
        or frame.shape != (1440, 2560, 3)
        or b._read_wave_turn(frame) != ("1/1", "10")
        or b._is_ego_wheel_open(frame)[0]
        or b._detect_orange_gear_center(frame, 1.0) != (1054, 1121)
    ):
        return False
    cols = b.detect_battle_columns_bgr(frame, 1.0)
    return bool(
        len(cols) == 2
        and all(c.get("is_portrait") for c in cols)
        and b.read_columns_vitals_batch_bgr(frame, cols) == {0: (346, 45), 1: (315, -11)}
        and b._detect_screen_phase(frame, 1.0) == "select"
    )


def same(a: np.ndarray, b: np.ndarray) -> bool:
    for x, y, w, h in (
        (641, 1258, 332, 146),
        (1150, 1254, 846, 133),
        (2434, 286, 101, 456),
        (739, 1079, 63, 113),
        (891, 1035, 71, 111),
    ):
        u, v = (cv2.cvtColor(f[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY) for f in (a, b))
        if min(u.std(), v.std()) < 10 or cv2.matchTemplate(u, v, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.9:
            return False
    return True


def stopped(source: Path, s: dict, h: dict, packet: dict, shot: Path, frame: np.ndarray) -> tuple:
    from scripts.ops import mirror_recovery as rc

    row = s["floor_decisions"][-1]
    files = sorted(source.glob("stuck_oscillation_f14_*.jpg"))
    require(
        remaining(s) > 0
        and s["noir_dyehouse"] is True
        and s["noir_faust"] == mirror_teams.MAO_FAUST
        and rc._selected_pack(source, 14) == PACK
        and row["floor"] == 14
        and row["last_route"]["path"] == ["boss"]
        and row["last_route"]["enter_clicked"] is True
        and (s.get("recovery") or {}).get("floor") != 14
        and len(files) == 2
        and not files[0].is_symlink()
        and files[1] == shot
        and h["started_at"] <= files[0].stat().st_mtime <= h["last_progress_at"]
        and packet["last_battle"]["last_wave_turn"] == MARKER
        and board(frame)
    )
    previous = cv2.imread(str(files[0]))
    require(board(previous) and same(previous, frame))
    return dict(s, interrupted_at=packet["timestamp"]), KIND, list(MARKER)


def verify(source: Path, out: Path, info: dict, display: str, *, live: bool = True) -> bool:
    from scripts.ops import mirror_recovery as rc

    try:
        ref = cv2.imread(str(sorted(source.glob("stuck_oscillation_f14_*.jpg"))[-1]))
        game = rc.current_game_start()

        def owned() -> bool:
            paths = mirror_repair._files(source, True)
            return bool(
                game
                and game <= info["started_at"]
                and rc.current_game_start() == game
                and managed_display.matches(display)
                and mirror_input_guard.idle(display)
                and (paths[-2:] == [source, out] if live else paths[-1:] == [source])
                and 0 <= time.time() - info["interrupted_at"] <= 1800
            )

        if not (
            info.get(KIND)
            and info["confirmed_pack"] == PACK
            and info["attempt"] == 1
            and info["last_wave_turn"] == MARKER
            and owned()
            and board(ref)
        ):
            return False
        last = None
        for n in (1, 2):
            path = out / f"tiger_pair_{n}.png"
            if path.exists() or path.is_symlink():
                return False
            sc, ret = rc.inspect_screen(display=display, save_path=path, quiet=False)
            rc.check_screen(sc)
            words = rc._words(sc)
            current = cv2.imread(str(path))
            if (
                ret
                or sc["scene"] != "battle"
                or sc.get("floor_hint") not in (None, 14)
                or sc["display"] != display
                or "雷横" not in words
                or "4387" not in words
                or not board(current)
                or not same(ref, current)
                or (last is not None and np.array_equal(last, current))
                or not owned()
            ):
                return False
            last = current
        if live:
            info.update(verified_hud=list(HUD))
        return True
    except (*mirror_repair.ERRORS, cv2.error, rc.RecoveryDenied):
        return False
