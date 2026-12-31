"""Resume an assigned five-person bar only after proving advancement between two wheel stalls."""

from __future__ import annotations

import time

import cv2
import numpy as np

from module.expert.battle_evidence import BATTLE_HARD_LIMIT_SEC, valid_battle_budget
from scripts.ops import managed_display, mirror_input_guard, mirror_repair, mirror_teams
from scripts.ops.mirror_state import read_json

KIND = "blood_five"
PACK = "血腥味"
HUD = ("WAVE 1/3", 5)
MARKER = [1, 3, 5]


def require(ok):
    mirror_repair._require(ok, "未确认血腥味首波同一五人选牌，禁止重发或重计时")


def candidate(s):
    return (
        s.get("team") == 3
        and s.get("max_floor") == 15
        and s.get("outcome") == "stuck_repeated_battle"
        and isinstance(s.get("recovery"), dict)
        and isinstance(s["recovery"].get("tiger_reload"), dict)
        and s["recovery"].get("floor") == 14
    )


def remaining(events):
    try:
        left = BATTLE_HARD_LIMIT_SEC
        require(isinstance(events, list) and len(events) >= 2)
        for e, turn, start in zip(events[-2:], (4, 5), (1, 4)):
            seq = [[1, 3, i] for i in range(start, turn + 1)]
            obs = e["clash_observations"]
            o = obs[-1]
            duration = e["elapsed_sec"]
            cost = BATTLE_HARD_LIMIT_SEC - e["hard_limit_remaining_sec"]
            require(
                valid_battle_budget(e)
                and e["floor"] == 15
                and e["stalled"] is True
                and e["deadline_reached"] is False
                and e["battle_restarts"] == 0
                and not e.get("wave_resyncs")
                and not e.get("unconfirmed_wave_turn")
                and not e.get("exit_scene")
                and not e.get("interrupted_by")
                and e["verified_advances"] == e["progress_updates"] == turn - start
                and e["recent_wave_turns"] == seq
                and e["last_wave_turn"] == o["marker"] == seq[-1]
                and o["wheel_hold"] == "unresolved"
                and o["slots"] == 6
                and o["fielded"] == 5
                and o["key"] is False
                and o["departed"] is False
                and o["attempt"] == o["switched"] == 0
                and not o.get("reassignments")
                and 0 < duration <= cost + 0.1
                and cost - duration < 10
            )
            if turn == 5:
                require(
                    len(obs) == 2
                    and obs[0]["marker"] == seq[0]
                    and obs[0]["key"] is True
                    and obs[0]["departed"] is True
                    and o["bad"] == 0
                )
            left -= max(cost, duration)
        require(0 < left < BATTLE_HARD_LIMIT_SEC)
        return round(left, 2)
    except mirror_repair.ERRORS as exc:
        from scripts.ops.mirror_recovery import RecoveryDenied

        raise RecoveryDenied("五人轮盘计时缺少连续证据") from exc


def clock(info, s):
    require(
        info.get("resumed_scene") == "battle"
        and info.get("verified_hud") == list(HUD)
        and candidate(s)
        and info.get("attempt") == 1
        and info.get("floor") == 15
        and info.get("last_wave_turn") == MARKER
        and info.get("confirmed_pack") == PACK
        and info.get("preset") == "full_3"
        and all(info.get(k) == s.get(k) for k in ("entry_starlight", "mode", "team", "modules_before"))
    )
    return remaining(s["battle_events"])


def board(f, turn):
    from module.expert import extreme_battle as b

    require(f is not None and f.shape == (1440, 2560, 3))
    wave, num = b._read_wave_turn(f)
    require(
        wave == "1/3"
        and (num == str(turn) or (turn == 4 and not num))
        and b._default_ocr_text(cv2.resize(f[112:179, 92:185], None, fx=3, fy=3)) == str(turn)
        and b._detect_screen_phase(f, 1.0) == "select"
        and not b._is_ego_wheel_open(f)[0]
        and b._wheel_board_visible(f, 1.0)
        and not b._lowered_controls(f, 1.0)
        and b._detect_orange_gear_center(f, 1.0) == (1525, 1121)
    )
    cols = b.detect_battle_columns_bgr(f, 1.0)
    require(len(cols) == 5 and all(c.get("is_portrait") for c in cols))
    vitals = b.read_columns_vitals_batch_bgr(f, cols)
    require(
        len(vitals) == 5
        and all(v[0] and v[0] > 0 for v in vitals.values())
        and (turn == 4 or all(v[1] is not None for v in vitals.values()))
    )
    return vitals


def same(ref, frame):
    for y, h, x, w in ((1249, 155, 625, 842), (1030, 123, 712, 702), (264, 438, 2413, 119), (993, 206, 1606, 191)):
        a, b = (cv2.cvtColor(f[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY) for f in (ref, frame))
        if min(a.std(), b.std()) < 10 or cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.9:
            return False
    return True


def stopped(source, s, h, packet, shot, frame):
    from scripts.ops import mirror_recovery as rc

    try:
        first, last = sorted(source.glob("stuck_oscillation_f15_*.jpg"))
        prior = s["recovery"]
        route = s["floor_decisions"][-1]["last_route"]
        require(
            candidate(s)
            and remaining(s["battle_events"]) > 0
            and mirror_teams.push_matches(s, exact=True)
            and rc._selected_pack(source, 15) == PACK
            and s["noir_dyehouse"] is True
            and s["noir_faust"] == mirror_teams.MAO_FAUST
            and s["noir_six"] == dict(state="verified", floor=15, selected=[1, 3, 4, 6, 8, 9])
            and s["opening_cost"] == 0
            and s["modules_before"] == prior["tiger_reload"]["modules"] >= 20
            and s["entry_starlight"] == prior["entry_starlight"]
            and s["owned_gifts"]
            and s["trial_ledger"]
            and not s.get("modules_consumed")
            and s["advisor_source"] == prior["source"]
            and prior == read_json(source / "recovery.json")
            and prior["tiger_reload"]["game"] == rc.current_game_start()
            and prior["attempt"] == 1
            and prior["confirmed_pack"] == "插翅虎"
            and prior["resumed_scene"] == "mirror_map"
            and route["path"] == ["boss"]
            and route["map_alive"] == 12
            and route["enter_clicked"] is True
            and last == shot
            and not first.is_symlink()
            and h["started_at"] <= first.stat().st_mtime < h["last_progress_at"]
            and h["battle"]["last_wave_turn"] == packet["last_battle"]["last_wave_turn"] == MARKER
            and 0 <= time.time() - packet["timestamp"] <= 1800
        )
        for f, turn, event in zip((cv2.imread(str(first)), frame), (4, 5), s["battle_events"][-2:]):
            require(min(hp for hp, sp in board(f, turn).values()) == event["clash_observations"][-1]["min_hp"])
        return dict(s, interrupted_at=packet["timestamp"]), KIND, list(MARKER)
    except (*mirror_repair.ERRORS, cv2.error) as exc:
        raise rc.RecoveryDenied("五人选牌历史不完整") from exc


def _owner(source, out, info, display, live):
    from scripts.ops import mirror_recovery as rc

    files = mirror_repair._files(source, True)
    game = rc.current_game_start()
    require(
        info.get(KIND)
        and info["source"] == source.name
        and info["attempt"] == 1
        and info["floor"] == 15
        and info["confirmed_pack"] == PACK
        and info["last_wave_turn"] == MARKER
        and game
        and game <= info["started_at"]
        and 0 <= time.time() - info["interrupted_at"] <= 1800
        and (files[-2:] == [source, out] if live else files[-1:] == [source])
        and managed_display.active() == display
        and mirror_input_guard.idle(display)
    )


def verify(source, out, info, display, *, live=True):
    from scripts.ops import mirror_recovery as rc

    _owner(source, out, info, display, live)
    ref = cv2.imread(str(sorted(source.glob("stuck_oscillation_f15_*.jpg"))[-1]))
    stats = board(ref, 5)
    prev = None
    for n in (1, 2):
        path = out / f"blood_five_{n}.png"
        require(not path.is_symlink() and not path.exists())
        sc, code = rc.inspect_screen(display=display, save_path=path, quiet=False)
        rc.check_screen(sc)
        require(
            not code
            and sc["display"] == display
            and sc["scene"] == "battle"
            and sc["floor_hint"] in (None, 15)
            and {"断首鱼", "START", "胜率", "伤害"} <= set(rc._words(sc))
        )
        current = cv2.imread(str(path))
        require(board(current, 5) == stats and same(ref, current) and not np.array_equal(prev, current))
        prev = current
    _owner(source, out, info, display, live)
    if live:
        info.update(verified_hud=list(HUD))
    return True


def recheck(source, out, info, display):
    _owner(source, out, info, display, True)
    require(info == read_json(out / "recovery.json") and info["resumed_scene"] == "battle")
    a, b = (cv2.imread(str(out / p)) for p in ("blood_five_2.png", "resume_before.png"))
    require(board(a, 5) == board(b, 5) and same(a, b))
