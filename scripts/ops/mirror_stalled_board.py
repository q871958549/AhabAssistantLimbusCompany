"""Read-only checks for stalled boss battles with a short action bar."""
from __future__ import annotations

import re
import time

from scripts.ops.mirror_teams import push_matches


def crab_board(frame, *, targeting):
    """Read the turn and boss HP on either side of the targeting overlay."""
    from module.expert import extreme_battle as battle

    if frame is None or frame.ndim != 3 or frame.shape[0] < 720 or abs(frame.shape[1] / frame.shape[0] - 16/9) > .02:
        return None
    scale = frame.shape[0] / 1440
    if targeting:
        if not battle._lowered_controls(frame, scale):
            return None
    elif (battle._lowered_controls(frame, scale) or battle._fielded_bar(frame) != (1, 5)
          or battle._detect_screen_phase(frame, scale, check_victory_ocr=False) != "select"):
        return None
    wave, turn = battle._read_wave_turn(frame, scale)
    if wave not in (("", "1/1") if targeting else ("1/1",)) or not re.fullmatch("[1-9][0-9]{0,2}", turn):
        return None
    panel = frame[round(897 * scale):round(1040 * scale), round(879 * scale):round(1436 * scale)]
    label = battle._default_ocr_text(panel)
    hp = re.match(r"([1-9][0-9]{1,5})\s", label)
    if hp and "帝王废料蟹" in label:
        return int(turn), int(hp[1])


def solo_board(frame):
    """Read the live Index board. A second action must never imply a second survivor."""
    import cv2
    from PIL import Image

    from module.expert import extreme_battle as battle
    from scripts.ops.inspect_screen import _run_ocr_on_image

    if (frame is None or frame.shape != (1440, 2560, 3) or battle._fielded_layout(frame) != [True, False]
            or battle._is_ego_wheel_open(frame)[0] or not battle._wheel_board_visible(frame, 1.)
            or battle._compact_lit_gear(frame, 1.) != (1458, 1121)):
        return None
    wave, turn = battle._read_wave_turn(frame, 1.)
    if wave != "1/1" or not re.fullmatch(r"[1-9][0-9]?", turn):
        return None
    cols = battle.detect_battle_columns_bgr(frame)
    if len(cols) != 2 or not all(col.get("solo_chain") for col in cols):
        return None
    values = []
    # Keep the baseline inside both crops. A 33px strip dropped the leading digit at .996.
    for x, y, right, bottom in ((1585, 690, 1666, 730), (1590, 691, 1662, 731), (1565, 678, 1709, 730)):
        # The small red digits blur into the animated bar in an RGB detection pass.
        red = frame[y:bottom, x:right, 2]
        enlarged = cv2.resize(red, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        tokens = _run_ocr_on_image(Image.fromarray(enlarged).convert("RGB"), quiet=True)
        # Only a missing detection may use a third view. Never outvote a conflicting token.
        if not tokens:
            continue
        if (len(tokens) != 1 or not .98 <= tokens[0]["score"] <= 1
                or not re.fullmatch(r"[1-9][0-9]{4}", tokens[0]["text"])):
            return None
        values.append(int(tokens[0]["text"]))
        if len(values) == 2:
            return (int(turn), values[0]) if values[0] == values[1] else None
    return None


def solo_stop(source, saved, beat, packet, shot, frame, pack):
    """Only the original two unsubmitted stops, with the same boss, health and turn."""
    import cv2

    from scripts.ops.mirror_recovery import RecoveryDenied

    first, last = saved["battle_events"][-2:]
    marker = first.get("last_wave_turn")
    paths = sorted(source.glob("stuck_oscillation_f13_*.jpg"))
    stamp = packet["timestamp"]
    if (not push_matches(saved, exact=True) or saved["team"] != 3 or saved.get("noir_dyehouse") is not True
            or saved.get("noir_faust") != "10212" or saved["modules_before"] < 20 or saved.get("modules_consumed") is not None
            or (saved.get("recovery") or {}).get("floor") == 13 or not re.search(r"The [Il]ndex$", pack or "")
            or not isinstance(marker, list) or len(marker) != 3 or marker[:2] != [1, 1]
            or type(marker[2]) is not int or marker[2] < 2 or last.get("last_wave_turn") != marker
            or first.get("verified_advances", 0) < 2 or last.get("progress_updates") != 0
            or last.get("recent_wave_turns") != [marker]
            or packet.get("last_battle") != {k: v for k, v in last.items() if k != "recent_wave_turns"}
            or source.is_symlink() or len(paths) != 2 or paths[1] != shot or paths[0].is_symlink()
            or not re.fullmatch(r"stuck_oscillation_f13_\d+\.jpg", paths[0].name)
            or not paths[0].is_file() or not beat["started_at"] <= paths[0].stat().st_mtime <= beat["last_progress_at"]
            or not 0 <= time.time() - stamp <= 1800):
        raise RecoveryDenied("未核实十三层同一回合的两次停滞")
    for event in (first, last):
        rows = event.get("clash_observations")
        row = rows[-1] if rows else {}
        if (event.get("exit_scene") or row.get("marker") != marker or row.get("wheel_hold") != "unresolved"
                or row.get("key") is not False or row.get("departed") is not False or row.get("slots") != 1):
            raise RecoveryDenied("未确认原回合未提交")
    board = solo_board(frame)
    if not board or board[0] != marker[2] or solo_board(cv2.imread(str(paths[0]))) != board:
        raise RecoveryDenied("十三层单人行动槽、回合或首领血量不符")
    return dict(saved, interrupted_at=stamp, solo_hp=board[1]), "solo_stop", marker


def solo_source(source, out_dir, info):
    """One denied read with the same original board may separate the two runs."""
    import cv2

    from scripts.ops.mirror_recovery import _previous_run
    from scripts.ops.mirror_state import read_json

    prior = _previous_run(out_dir)
    if (source.is_symlink() or source.parent != out_dir.parent or source.name != info["source"]
            or not prior or prior.is_symlink()):
        return False
    if prior == source:
        return True
    files = {"recover_battle_1.png", "cycle_summary.json", "cycle_review.json", "review-case.json"}
    if _previous_run(prior) != source or any(p.is_symlink() or p.name not in files for p in prior.iterdir()):
        return False
    page, record = prior / "recover_battle_1.png", prior / "cycle_summary.json"
    denied = read_json(record)
    return (set(denied) == {"mode", "team", "outcome", "timestamp", "error_detail"}
            and denied["outcome"] == "recovery_denied" and denied["team"] == info["team"] == 3
            and denied["mode"] == info["mode"] == "endless_15f"
            and denied["error_detail"] == "未核实原战斗与行动槽，保留现场"
            and page.is_file() and info["interrupted_at"] < page.stat().st_mtime <= record.stat().st_mtime <= time.time()
            and solo_board(cv2.imread(str(page))) == (info["last_wave_turn"][2], info["solo_hp"]))


def verify_solo(source, out_dir, info, display):
    """Recheck both controls on two independent captures before returning control to combat."""
    import cv2
    import numpy as np

    from scripts.ops import mirror_recovery as r

    game = r.current_game_start()
    if (not game or game > info["started_at"] or not r.managed_display.matches(display)
            or info.get("solo_stop") is not True or info.get("floor") != 13 or info.get("attempt") != 1
            or not 0 <= time.time()-info["interrupted_at"] <= 1800 or not solo_source(source, out_dir, info)):
        return False
    expected = info["last_wave_turn"][2], info["solo_hp"]
    previous = None
    for i in (1, 2):
        path = out_dir / f"recover_battle_{i}.png"
        screen, rc = r.inspect_screen(display=display, save_path=path, quiet=False)
        if rc or screen.get("saved_path") != str(path) or screen.get("scene") != "battle" or path.is_symlink():
            return False
        r.check_screen(screen)
        if (screen.get("floor_hint") not in (None, 13) or screen.get("wave_hint") not in (None, "WAVE 1/1")
                or not {"胜率", "伤害"} <= set(r._words(screen))):
            return False
        frame = cv2.imread(str(path))
        if solo_board(frame) != expected or (previous is not None and np.array_equal(previous, frame)):
            return False
        previous = frame
    return r.current_game_start() == game and r.managed_display.matches(display)


def crab_six(frame, turn, *, require_wave=True):
    """The right-hand controls move left as the active team shrinks."""
    from module.expert import extreme_battle as battle

    if (frame is None or frame.shape != (1440, 2560, 3)
            or battle._fielded_layout(frame) != [True, False, True, True, False, True]
            or battle._compact_lit_gear(frame, 1.) != (1762, 1121)
            or battle._is_ego_wheel_open(frame)[0] or not battle._wheel_board_visible(frame, 1.)):
        return False
    wave, number = battle._read_wave_turn(frame, 1.)
    return number == str(turn) and wave in (("1/1",) if require_wave else ("", "1/1"))


def matches_six(reference, current):
    import cv2

    # The health digits and title move with the idle boss, independently of the action bar.
    offset = None
    for x, y, right, bottom in ((1676, 620, 1833, 652), (1675, 570, 1745, 610)):
        template = cv2.cvtColor(reference[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
        window = cv2.cvtColor(current[y-12:bottom+12, x-24:right+24], cv2.COLOR_BGR2GRAY)
        _, score, _, at = cv2.minMaxLoc(cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED))
        if template.std() < 10 or score < .9 or (offset and max(abs(a-b) for a, b in zip(offset, at)) > 1):
            return False
        offset = at
    boxes = [(2440, 267, 2522, 723)]
    boxes.extend((x-63, 1264, x+63, 1404) for x in (801, 963, 1125, 1288, 1450, 1612))
    for x, y, right, bottom in boxes:
        a, b = (cv2.cvtColor(f[y:bottom, x:right], cv2.COLOR_BGR2GRAY) for f in (reference, current))
        if a.std() < 10 or cv2.absdiff(a, b).mean() > 10:
            return False
    return True


def final_crab_stop(source, saved, beat, packet, shot, frame):
    """Join a single unsubmitted six-slot turn after a verified final-map recovery."""
    import cv2

    from scripts.ops.mirror_recovery import RecoveryDenied
    from scripts.ops.mirror_state import read_json

    first, second = saved["battle_events"][-2:]
    prior = saved["recovery"]
    marker = first.get("last_wave_turn")
    stamp = packet["timestamp"]
    paths = sorted(source.glob("stuck_oscillation_f15_*.jpg"))
    if (source.is_symlink() or (source / "recovery.json").is_symlink() or not push_matches(saved, exact=True)
            or saved["team"] != 3 or saved.get("start_floor") != 15 or saved.get("opening_cost") != 0
            or saved.get("modules_consumed") is not None or saved["modules_before"] < 20
            or prior != read_json(source / "recovery.json") or prior.get("attempt") != 1
            or prior.get("floor") != 15 or prior.get("resumed_scene") != "mirror_map" or prior.get("boss_map") is not True
            or prior.get("cycle_playback") is not True or prior.get("confirmed_pack") != "去海边激蟹"
            or prior.get("source") != saved.get("advisor_source")
            or any(saved.get(k) != prior.get(k) for k in ("team", "modules_before", "entry_starlight"))
            or not isinstance(marker, list) or len(marker) != 3 or marker[:2] != [1, 1]
            or type(marker[2]) is not int or marker[2] < 2 or second.get("last_wave_turn") != marker
            or first.get("verified_advances", 0) < 2 or second.get("progress_updates") != 0
            or second.get("recent_wave_turns") != [marker] or not 0 < second.get("hard_limit_remaining_sec", 0) <= 1800
            or packet.get("last_battle") != {k: v for k, v in second.items() if k != "recent_wave_turns"}
            or len(paths) != 2 or paths[1] != shot or paths[0].is_symlink() or not paths[0].is_file()
            or not beat["started_at"] <= paths[0].stat().st_mtime <= beat["last_progress_at"]
            or not 0 <= time.time()-stamp <= 7200):
        raise RecoveryDenied("末层废料蟹战斗或原局存档不一致")
    for event in (first, second):
        rows = event.get("clash_observations")
        row = rows[-1] if rows else {}
        if (event.get("exit_scene") or row.get("marker") != marker or row.get("wheel_hold") != "unresolved"
                or row.get("key") is not False or row.get("departed") is not False
                or row.get("slots") != 6 or row.get("fielded") != 4):
            raise RecoveryDenied("末层回合已发送或行动槽不符")
    old = cv2.imread(str(paths[0]))
    if (not crab_six(old, marker[2], require_wave=False) or not crab_six(frame, marker[2])
            or not matches_six(old, frame)):
        raise RecoveryDenied("两次停滞的行动栏、队伍或首领不符")
    return dict(saved, interrupted_at=stamp), "crab_six", marker


def verify_final_crab(source, out_dir, info, display, *, live=True):
    """Require the original game and stable controls. ENEMY cannot prove WAVE."""
    import cv2
    import numpy as np

    from scripts.ops import mirror_recovery as r

    def adjacent():
        if live:
            return r._previous_run(out_dir) == source
        from scripts.ops import mirror_repair

        return mirror_repair._files(source, True)[-1:] == [source]

    game = r.current_game_start()
    if (not game or game > info["started_at"] or not r.managed_display.matches(display)
            or not adjacent() or info["source"] != source.name or info.get("attempt") != 2
            or info.get("floor") != 15 or info.get("confirmed_pack") != "去海边激蟹"):
        return False
    files = sorted(source.glob("stuck_oscillation_f15_*.jpg"))
    if len(files) != 2 or any(p.is_symlink() or not p.is_file() for p in files):
        return False
    ref = cv2.imread(str(files[1]))
    previous = None
    for i in range(1, 8):
        path = out_dir / f"recover_battle_{i}.png"
        screen, rc = r.inspect_screen(display=display, save_path=path, quiet=False)
        if rc or screen.get("saved_path") != str(path) or screen.get("scene") != "battle":
            return False
        r.check_screen(screen)
        if (screen.get("display") != display or r.current_game_start(candidates=screen["processes"]["limbus"]) != game
                or screen.get("floor_hint") not in (None, 15) or screen.get("wave_hint") not in (None, "WAVE 1/1")
                or not {"胜率", "伤害", "START"} <= set(r._words(screen))):
            return False
        frame = cv2.imread(str(path))
        turn = info["last_wave_turn"][2]
        if ref is None or not crab_six(frame, turn, require_wave=False) or not matches_six(ref, frame):
            return False
        if not crab_six(frame, turn):
            continue
        if previous is not None:
            return (not np.array_equal(previous, frame) and r.current_game_start() == game
                    and r.managed_display.matches(display) and adjacent())
        previous = frame
    return False
