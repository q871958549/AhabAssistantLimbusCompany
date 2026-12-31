"""Read-only recovery of a farm turn recorded after its last submit heartbeat."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

from module.expert.battle_evidence import valid_battle_budget
from scripts.ops import farm_material, managed_display, mirror_decisions, mirror_repair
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
    if proof := farm_material.archive(source, s, h, marker):
        return dict(last_wave_turn=marker, material_popup=proof)
    if marker is None and s.get("mode") == "farm_hard" and h.get("scene") == "battle":
        try:
            if board := _archive(source, s, h):
                return dict(last_wave_turn=list(_MARKER), farm_stage=board)
        except _INVALID:
            pass
    if marker and s.get("mode") == "farm_hard" and (s.get("team"), s.get("max_floor")) in ((1, 3), (2, 2)):
        try:
            if board := _labelled_stop(source, s, h, marker):
                return dict(last_wave_turn=marker, farm_stage=board)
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
        if (info.get("farm_stage") or {}).get("kind") == "labelled_seven":
            return _verify_labelled(info, initial, out_dir, display)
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


def labelled_header(screen, display):
    from scripts.ops import mirror_recovery as rc

    rc.check_screen(screen)
    rows = rc._corner_items(screen)
    return (
        screen.get("display") == display
        and screen.get("scene") == "battle"
        and screen.get("floor_hint") in (None, 3)
        and screen.get("wave_hint") in (None, "WAVE 1/1")
        and tuple(screen.get("image_size", ())) == (2560, 1440)
        and [row["text"] for row in rows] == ["WAVE", "TURN"]
        and all(0.90 <= row.get("score", 0) <= 1 and 28 <= row["cx"] <= 79 for row in rows)
        and 53 <= rows[0]["cy"] <= 95
        and 123 <= rows[1]["cy"] <= 166
    )


def same_seven(ref, live):
    """The unassigned row, seven portraits and HUD must match. Hover can light the win-rate label."""
    import cv2
    import numpy as np

    if any(
        not isinstance(f, np.ndarray) or f.shape != (1440, 2560, 3) or f.dtype != np.uint8 for f in (ref, live)
    ) or np.shares_memory(ref, live):
        return False
    for x, y, right, bottom in (
        (21, 30, 207, 186),
        (665, 1255, 1820, 1421),
        (655, 1045, 1765, 1253),
        (2431, 256, 2538, 732),
        (1775, 1028, 1936, 1215),
    ):
        a, b = (cv2.cvtColor(f[y:bottom, x:right], cv2.COLOR_BGR2GRAY) for f in (ref, live))
        if min(a.std(), b.std()) < 12 or not cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.98:
            return False
    return True


def verified_outer_seven(frame):
    """Resolve ambiguous grayscale posts only with the two gold edges and all seven HP/SP pairs."""
    from module.expert import extreme_battle as battle

    if (
        frame is None
        or frame.shape != (1440, 2560, 3)
        or battle._fielded_layout(frame) is not None
        or not battle._outer_seven_posts(frame)
        or not battle._outer_seven_posts(frame, two_slot_retry=True)
    ):
        return False
    cols = battle.detect_battle_columns_bgr(frame)
    return len(cols) == 7 and all(
        col.get("is_portrait") is True and abs(col["cx"] - (720.125 + i * 162.125)) <= 1 for i, col in enumerate(cols)
    )


def roster_matches(roster, marker, beat, event, frame):
    if roster == dict(attempt=1, wave=1, first_turn=1, first_visible=7, last_turn=marker[2], last_visible=7):
        return True
    # The ambiguous T3/T4 HUD kept the last complete roster at T2.
    # Do not rewrite that sample or infer survival from the turn number.
    return (
        marker == [1, 1, 4]
        and roster == dict(attempt=1, wave=1, first_turn=1, first_visible=7, last_turn=2, last_visible=7)
        and beat.get("wave_rosters") == [roster]
        and event.get("recent_wave_turns") == [[1, 1, n] for n in range(1, 5)]
        and verified_outer_seven(frame)
    )


def labelled_board(frame, marker):
    from module.expert import extreme_battle as battle
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, trial_status_layout

    return (
        frame is not None
        and frame.shape == (1440, 2560, 3)
        and not trial_status_layout(frame)
        and not detect_battle_detail_drawer_bgr(frame)[0]
        and not battle._is_ego_wheel_open(frame)[0]
        and (battle._fielded_layout(frame) == [True] * 7 or verified_outer_seven(frame))
        and battle._unlit_battle_gear(frame, 1.0) == (1830, 1096)
        and battle._wheel_board_visible(frame, 1.0)
        and battle._read_wave_turn(frame, 1.0) == ("1/1", str(marker[2]))
        and battle._read_turn_digits(frame[15:195, 15:235]) == str(marker[2])
    )


def _heartbeat_ordered(progress, written, shot):
    # In the F3 receipt, Linux mtime preceded the embedded wall clock by
    # 0.652 ms. Both clocks must still precede the archival screenshot.
    return progress - 0.001 <= written <= shot and progress <= shot


def _red_fish_origin(source: Path, s: dict, h: dict, marker: list, game: float | None) -> bool:
    """A prior material-sheet receipt must be the exact preceding handoff, with no new opening."""
    path = source / "recovery.json"
    prev = s.get("recovery")
    return bool(
        game
        and s.get("team") == s.get("formation_number") == s.get("max_floor") == h.get("floor") == 2
        and s.get("start_floor") == 1
        and s.get("opening_cost") == 0
        and marker == [1, 1, 4]
        and s.get("gift_systems") == ["bleed", "charge"]
        and isinstance(prev, dict)
        and not path.is_symlink()
        and path.is_file()
        and read_json(path) == prev
        and prev.get("mode") == "farm_hard"
        and prev.get("preset") == "value"
        and prev.get("team") == 2
        and prev.get("floor") == prev.get("attempt") == 1
        and prev.get("resumed_scene") == "battle"
        and prev.get("verified_hud") == ["WAVE 1/1", 2]
        and (prev.get("material_popup") or {}).get("game") == game
        and game <= prev["confirmed_at"] <= h["started_at"] <= prev["confirmed_at"] + 45
        and all(prev.get(k) == s.get(k) for k in ("entry_starlight", "modules_before"))
    )


def _labelled_stop(source, s, h, marker):
    """Require the actual last turn in all three records, rather than using a submit count."""
    import cv2

    from scripts.ops import mirror_recovery as rc

    game = rc.current_game_start()
    fish = _red_fish_origin(source, s, h, marker, game)
    floor = 2 if fish else 3
    if (
        s.get("outcome") != "stuck_battle_timeout"
        or s.get("mode") != "farm_hard"
        or s.get("starlight_preset") != "value"
        or (
            not fish
            and (
                s.get("team") != 1
                or s.get("formation_number") != 3
                or s.get("start_floor") != 0
                or s.get("opening_cost") != 30
                or s.get("recovery")
                or s.get("gift_systems") != ["charge", "tremor"]
            )
        )
        or s.get("farm_policy") != "dual-v4"
        or s.get("max_floor") != floor
        or h.get("floor") != floor
        or h.get("scene") != "battle"
        or not isinstance(marker, list)
        or marker[:2] != [1, 1]
        or len(marker) != 3
        or type(marker[2]) is not int
        or marker[2] < 3
        or s["modules_before"] != h["modules_before"]
        or s["modules_before"] < 20
        or s["entry_starlight"] < 30
        or s["modules_after"] is not None
        or s.get("starlight_after") is not None
        or not s["owned_gifts"]
        or not s["trial_ledger"]
        or s["telemetry"]["defeats"] != 0
    ):
        return None
    (shot,) = source.glob(f"stuck_oscillation_f{floor}_*.jpg")
    report, beat, packet, decisions = (
        source / name
        for name in ("cycle_summary.json", "last_progress.json", "handoff_packet.json", "floor_decisions.json")
    )
    if source.is_symlink() or any(p.is_symlink() or not p.is_file() for p in (report, beat, packet, decisions, shot)):
        return None
    event = s["battle_events"][-1]
    (roster,) = event["wave_rosters"]
    handoff = read_json(packet)
    stop = s["interrupted_at"]
    row = s["floor_decisions"][-1]
    board = cv2.imread(str(shot))
    if (
        not game
        or not game <= h["started_at"] < h["last_progress_at"]
        or not _heartbeat_ordered(h["last_progress_at"], beat.stat().st_mtime, shot.stat().st_mtime)
        or not shot.stat().st_mtime <= stop <= report.stat().st_mtime
        or shot.name != f"stuck_oscillation_f{floor}_{int(stop)}.jpg"
        or not 0 <= stop - shot.stat().st_mtime <= 2
        or read_json(report) != s
        or read_json(beat) != h
        or (not fish and (source / "recovery.json").exists())
        or handoff.get("forensic_image_path") != str(shot)
        or handoff.get("outcome") != s["outcome"]
        or handoff["last_battle"] != {k: v for k, v in event.items() if k != "recent_wave_turns"}
        or any(handoff["last_progress"][k] != h[k] for k in ("floor", "started_at", "last_progress_at", "progress_seq"))
        or event["floor"] != floor
        or not valid_battle_budget(event)
        or event["last_wave_turn"] != marker
        or event["recent_wave_turns"][-1] != marker
        or event.get("unconfirmed_wave_turn")
        or event["verified_advances"] != h["battle"]["verified_advances"]
        or event["verified_advances"] < 2
        or event["battle_restarts"] != 0
        or h["battle"]["battle_restarts"] != 0
        or event["deadline_kind"] != "progress_window"
        or event.get("exit_scene")
        or event.get("interrupted_by")
        or not 0 < event["hard_limit_remaining_sec"] < 1800
        or abs(event["hard_limit_remaining_sec"] + event["elapsed_sec"] - 1800) > 6
        or not roster_matches(roster, marker, h["battle"], event, board)
        or row["floor"] != floor
        or row["last_route"]["path"] != ["boss"]
        or row["last_route"]["enter_clicked"] is not True
        or row["last_route"]["map_alive"] != 12
        or mirror_decisions.compact_decisions(source)[-1] != row
        or not mirror_decisions._picked_title(row)
        or not labelled_board(board, marker)
    ):
        return None
    if fish:
        from tasks.battle import stalled_fish

        if (
            stalled_fish.state(board) != "empty"
            or event.get("damage_fallback")
            or event.get("loss_requested")
            or s["telemetry"]["hopeless_aborts"]
            or event["recent_wave_turns"] != [[1, 1, t] for t in range(1, 5)]
        ):
            return None
    return dict(
        kind="labelled_seven",
        **({"fish": True} if fish else {}),
        game=game,
        pack=mirror_decisions._picked_title(row),
        image=shot.name,
        digest=hashlib.sha256(shot.read_bytes()).hexdigest(),
        remaining=event["hard_limit_remaining_sec"],
    )


def _verify_labelled(info, initial, out, display):
    """Match a fully visible live board, including both HUD numbers, to the archived timeout."""
    from datetime import datetime, timezone

    import cv2
    import numpy as np

    from scripts.ops import daily_refill, mirror_input_guard
    from scripts.ops import mirror_recovery as rc

    source = mirror_repair.OPS / info["source"]
    proof = info["farm_stage"]
    marker = info["last_wave_turn"]
    fish = proof.get("fish") is True
    team = 2 if fish else 1
    if fish and (
        marker != [1, 1, 4]
        or info.get("team") != team
        or info.get("floor") != 2
        or initial.get("floor_hint") is not None
    ):
        return False
    if (
        not re.fullmatch(r"farm_\d{8}_\d{6}", source.name)
        or info["attempt"] != 1
        or info.get("repair")
        or not labelled_header(initial, display)
        or not mirror_input_guard.idle(display)
    ):
        return False

    def owned():
        paths = mirror_repair._files(source, False)
        return (
            (paths[-1:] == [source] or paths[-2:] == [source, out])
            and not out.is_symlink()
            and managed_display.active() == display
            and rc.current_game_start() == proof["game"]
            and info["interrupted_at"] <= time.time()
            and daily_refill.game_day(datetime.fromtimestamp(info["interrupted_at"], timezone.utc))
            == daily_refill.game_day()
        )

    if not owned() or rc.checkpoint(source, "farm_hard", team, "value") != info:
        return False
    ref = cv2.imread(str(source / proof["image"]))
    previous = None
    for i in (1, 2):
        path = out / f"recover_battle_{i}.png"
        if path.is_symlink() or path.exists():
            return False
        screen, code = rc.inspect_screen(display=display, save_path=path, quiet=False)
        if (
            code
            or screen.get("saved_path") != str(path)
            or not labelled_header(screen, display)
            or rc.current_game_start(candidates=screen["processes"]["limbus"]) != proof["game"]
        ):
            return False
        live = cv2.imread(str(path))
        if not owned():
            return False
        if fish:
            from tasks.battle import stalled_fish

            if (
                screen.get("floor_hint") is not None
                or "断首鱼" not in rc._words(screen)
                or stalled_fish.state(live) != "ready"
                or not stalled_fish.match(ref, live, changed=True)
            ):
                return False
        elif not labelled_board(live, marker) or not same_seven(ref, live):
            return False
        if previous is not None and (np.array_equal(previous, live) or not same_seven(previous, live)):
            return False
        previous = live
    if not mirror_input_guard.idle(display) or not owned() or rc.checkpoint(source, "farm_hard", team, "value") != info:
        return False
    if fish:
        info["fish_ready"] = True
    info["verified_hud"] = ["WAVE 1/1", marker[2]]
    return True


def split_hud(path, screen, info):
    """Check both independently labelled panels when the small crop drops only the turn number."""
    from scripts.ops import mirror_recovery as rc

    marker = info.get("last_wave_turn")
    if (
        info.get("mode") != "farm_hard"
        or info.get("preset") != "value"
        or info.get("team") not in (1, 2)
        or info.get("last_scene") != "battle"
        or screen.get("scene") != "battle"
        or info.get("floor") != 5
        or info.get("attempt") != 1
        or info.get("pending_retry")
        or info.get("repair")
        or info.get("submitted_turn_only")
        or not isinstance(marker, list)
        or len(marker) != 3
        or not all(type(n) is int for n in marker)
        or not 1 <= marker[0] <= marker[1] <= 9
        or not 1 <= marker[2] <= 999
    ):
        return None
    import cv2
    from PIL import Image

    from module.expert import extreme_battle as eb
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, trial_status_layout
    from scripts.ops.inspect_screen import _run_ocr_on_image

    fraction = f"{marker[0]}/{marker[1]}"
    hud = (f"WAVE {fraction}", marker[2])
    try:
        frame = cv2.imread(str(path))
        if not rc._matches_split_header(screen, hud) and not _angular_four(screen, hud, frame):
            return None
        with Image.open(path) as image:
            if image.size != (2560, 1440):
                return None
            items = _run_ocr_on_image(image.crop((0, 0, 236, 195)), quiet=False)
        if [i["text"] for i in items] != ["WAVE", fraction, "TURN"] or any(
            not (0.95 <= i["score"] <= 1 and abs(i["cx"] - x) <= 20 and abs(i["cy"] - y) <= 15)
            for i, (x, y) in zip(items, ((57, 74), (143, 74), (57, 147)), strict=True)
        ):
            return None
        if (
            frame is not None
            and eb._read_turn_digits(frame[15:195, 15:235]) == str(marker[2])
            and not trial_status_layout(frame)
            and not detect_battle_detail_drawer_bgr(frame)[0]
            and not eb._is_ego_wheel_open(frame)[0]
            and eb._fielded_layout(frame) == [True] * 7
            and eb._unlit_battle_gear(frame, 1.0) == (1830, 1096)
        ):
            return hud
    except _INVALID:
        pass
    return None


def _angular_four(screen, hud, frame):
    """Only the Chinese HUD's open-top 4 can resolve a low-confidence 'h', never another number."""
    import cv2
    import numpy as np

    from scripts.ops import mirror_recovery as rc

    if (
        hud != ("WAVE 1/2", 4)
        or screen.get("image_size") != [2560, 1440]
        or frame is None
        or frame.shape != (1440, 2560, 3)
    ):
        return False
    rows = rc._corner_items(screen)
    # A displaced token just beyond the usual header is not a missing digit.
    if any(215 <= r.get("cx", -1) < 236 and 110 <= r.get("cy", -1) < 186 for r in screen["ocr_items"]):
        return False
    if (
        len(rows) not in (3, 4)
        or [r.get("text") for r in rows[:3]] != ["WAVE", "1/2", "TURN"]
        or (len(rows) == 4 and (rows[-1].get("text") not in ("h", "H", "4") or not 0.45 <= rows[-1]["score"] < 0.9))
        or any(not 0.9 <= r["score"] <= 1 for r in rows[:3])
        or any(
            abs(i["cx"] - x) > 15 or abs(i["cy"] - y) > 13
            for i, (x, y) in zip(rows, ((57, 74), (143, 74), (57, 147), (143, 147)))
        )
    ):
        return False
    panel = cv2.cvtColor(frame[117:172, 96:190], cv2.COLOR_BGR2GRAY) > 150
    n, _, stats, _ = cv2.connectedComponentsWithStats(panel.astype(np.uint8))
    if n != 2:
        return False
    x, y, w, h, ink = stats[1]
    if not (38 <= x <= 40 and 10 <= y <= 12 and 14 <= w <= 16 and 34 <= h <= 36 and 240 <= ink <= 290):
        return False
    digit = panel[y : y + h, x : x + w]
    return bool(
        digit[2:17, 1:4].mean() > 0.94
        and digit[:7, 8:].mean() < 0.06
        and digit[17:20, 1:14].mean() > 0.95
        and digit[23:33, :8].mean() < 0.04
        and digit[12:33, 11:14].mean() > 0.93
        and digit[5:14, 6:9].mean() < 0.05
    )
