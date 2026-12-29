"""Read-only recovery of a farm turn recorded after its last submit heartbeat."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

from module.expert.battle_evidence import valid_battle_budget
from scripts.ops import managed_display, mirror_decisions, mirror_repair
from scripts.ops.mirror_state import read_json

_MARKER = [1, 1, 2]
_HUD = ("WAVE 1/1", 2)
_INVALID = (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError, OverflowError)


def _archive(source: Path, s: dict, h: dict):
    from scripts.ops import mirror_recovery as recovery

    if (
        not re.fullmatch(r"farm_\d{8}_\d{6}", source.name)
        or source.is_symlink()
        or s.get("mode") != "farm_hard"
        or s.get("starlight_preset") != "value"
        or s.get("outcome") != "stuck_battle_timeout"
        or s.get("farm_policy") != "dual-v4"
        or s["team"] != 1
        or s["formation_number"] != 3
        or s["gift_systems"] != ["charge", "tremor"]
        or s["noir_dyehouse"] is not True
        or s["noir_faust"] != "10212"
        or s["max_floor"] != 3
        or not s["owned_gifts"]
        or not s["trial_ledger"]
        or s["modules_after"] is not None
        or type(s["modules_before"]) is not int
        or s["modules_before"] < 20
        or type(s["entry_starlight"]) is not int
        or not 30 <= s["entry_starlight"] < 1100
        or h["floor"] != 3
        or h["scene"] != "battle"
        or h["detail"] != "floor 3 turn_submit #2"
        or h["modules_before"] != s["modules_before"]
        or h["battle"]["last_wave_turn"] is not None
        or h["battle"]["verified_advances"] != 0
        or h["battle"]["battle_restarts"] != 0
    ):
        return None
    # Never turn a second attempt on this floor into the first one.
    prior = s.get("recovery")
    if prior:
        if (
            s["start_floor"] != prior["floor"]
            or not 1 <= prior["floor"] < 3
            or s["opening_cost"] != 0
            or prior["source"] != s["advisor_source"]
            or prior["resumed_scene"] != "battle"
            or prior["mode"] != s["mode"]
            or prior["team"] != s["team"]
            or prior["preset"] != "value"
            or prior["modules_before"] != s["modules_before"]
            or prior["entry_starlight"] != s["entry_starlight"]
            or (source / "recovery.json").is_symlink()
            or read_json(source / "recovery.json") != prior
        ):
            return None
    elif s["start_floor"] != 0 or s["opening_cost"] != 30 or (source / "recovery.json").exists():
        return None
    event = s["battle_events"][-1]
    (roster,) = event["wave_rosters"]
    if (
        event["floor"] != 3
        or not valid_battle_budget(event)
        or event["deadline_kind"] != "stage_timeout"
        or event["last_wave_turn"] != _MARKER
        or event["recent_wave_turns"] != [_MARKER]
        or event["battle_restarts"]
        or event["verified_advances"]
        or event.get("interrupted_by")
        or event.get("exit_scene")
        or event["progress_updates"] != 2
        or event["hard_limit_remaining_sec"] <= 0
        or roster != dict(attempt=1, wave=1, first_turn=2, first_visible=7, last_turn=2, last_visible=7)
    ):
        return None
    row = s["floor_decisions"][-1]
    route = row["last_route"]
    if (
        row["floor"] != 3
        or row["routes"] != 1
        or not mirror_decisions._picked_title(row)
        or route["enter_clicked"] is not True
        or route["path"][0] != "normal_battle"
        or (source / "floor_decisions.json").is_symlink()
        or mirror_decisions.compact_decisions(source)[-1] != row
    ):
        return None
    stop = s["interrupted_at"]
    (shot,) = source.glob("stuck_oscillation_f3_*.jpg")
    report, beat = source / "cycle_summary.json", source / "last_progress.json"
    if (
        any(p.is_symlink() or not p.is_file() for p in (shot, report, beat))
        or shot.name != f"stuck_oscillation_f3_{int(stop)}.jpg"
        or read_json(report) != s
        or read_json(beat) != h
        or not h["started_at"]
        < h["last_progress_at"]
        <= beat.stat().st_mtime
        <= shot.stat().st_mtime
        <= stop
        <= report.stat().st_mtime
        or not 60 <= stop - h["last_progress_at"] <= 90
        or stop - shot.stat().st_mtime > 2
    ):
        return None
    digest = hashlib.sha256(shot.read_bytes()).hexdigest()
    if (
        recovery._battle_hud(shot, same_turn_two=True) != _HUD
        or hashlib.sha256(shot.read_bytes()).hexdigest() != digest
    ):
        return None
    return dict(image=shot.name, digest=digest, pack=mirror_decisions._picked_title(row))


def marker_fields(source: Path, s: dict, h: dict, marker) -> dict:
    """Never infer TURN from the submit count or alter the original heartbeat."""
    if marker is None and s.get("mode") == "farm_hard" and h.get("scene") == "battle":
        try:
            if board := _archive(source, s, h):
                return dict(last_wave_turn=list(_MARKER), farm_stage=board)
        except _INVALID:
            pass
    return dict(last_wave_turn=marker)


def same_board(ref, live) -> bool:
    """Match all eight slots including the bonus action and the unshifted resource panel."""
    import cv2
    import numpy as np

    from module.expert.extreme_battle import count_fielded_portraits

    if any(
        not isinstance(a, np.ndarray)
        or a.shape != (1440, 2560, 3)
        or a.dtype != np.uint8
        or count_fielded_portraits(a) != 7
        for a in (ref, live)
    ) or np.shares_memory(ref, live):
        return False
    regions = [
        (573, 1258, 1855, 1406, 0.97),
        (590, 1032, 1835, 1256, 0.95),
        (2028, 1051, 2184, 1206, 0.97),
        (2426, 253, 2552, 728, 0.97),
    ]
    regions.extend((x - 27, 1280, x + 27, 1350, 0.96) for x in range(643, 1782, 162))
    for x, y, u, v, limit in regions:
        a, b = ref[y:v, x:u], live[y:v, x:u]
        if min(a.std(), b.std()) < 15 or not cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= limit:
            return False
    return True


def _compatible(screen: dict, display: str) -> bool:
    from scripts.ops import mirror_recovery as recovery

    recovery.check_screen(screen)
    row = recovery._corner_items(screen)
    return (
        screen.get("display") == display
        and screen["scene"] == "battle"
        and screen.get("floor_hint") in (None, 3)
        and screen.get("wave_hint") in (None, _HUD[0])
        and tuple(screen["image_size"]) == (2560, 1440)
        and [x["text"] for x in row if x["cy"] >= 110] == ["TURN", "2"]
        and not (
            "WAVE" in [x["text"] for x in row]
            and any("/" in x["text"] and x["text"] != "1/1" for x in row if x["cy"] < 110)
        )
    )


def verify(info, initial, out_dir, display):
    """Coordinator and exclusive runner each need their own two live labelled frames."""
    import cv2

    from scripts.ops import mirror_recovery as recovery

    try:
        game = recovery.current_game_start()
        if (
            not game
            or game > info["started_at"]
            or not display
            or managed_display.active() != display
            or not _compatible(initial, display)
            or not 0 <= time.time() - info["interrupted_at"] <= 1800
            or not re.fullmatch(r"farm_\d{8}_\d{6}", info["source"])
            or info["attempt"] != 1
        ):
            return False
        source = mirror_repair.OPS / info["source"]
        paths = mirror_repair._files(source, False)
        if paths[-1:] != [source] and paths[-2:] != [source, out_dir]:
            return False
        original = recovery.checkpoint(source, "farm_hard", 1, "value")
        if original != info or not original.get("farm_stage"):
            return False
        shot = source / original["farm_stage"]["image"]
        reference = cv2.imread(str(shot))
        labels = 0
        start = time.monotonic()
        for n in range(1, 11):
            path = out_dir / f"recover_battle_{n}.png"
            if path.exists() or path.is_symlink() or time.monotonic() - start > 25:
                return False
            frame, rc = recovery.inspect_screen(display=display, save_path=path, quiet=False)
            if (
                rc
                or frame.get("saved_path") != str(path)
                or not _compatible(frame, display)
                or not same_board(reference, cv2.imread(str(path)))
            ):
                return False
            hud = recovery._battle_hud(path, same_turn_two=True)
            # The alternating ENEMY panel is neither a wave nor a second confirmation.
            if hud is None or hud in (("FADE", 2), ("ENEMY", 2)):
                continue
            if hud != _HUD:
                return False
            labels += 1
            if labels == 2:
                if (
                    recovery.current_game_start() != game
                    or managed_display.active() != display
                    or recovery.checkpoint(source, "farm_hard", 1, "value") != original
                    or not 0 <= time.time() - info["interrupted_at"] <= 1800
                ):
                    return False
                info["verified_hud"] = list(_HUD)
                return True
    except _INVALID:
        pass
    return False
