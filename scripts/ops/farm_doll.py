"""Check one explicit operator approval for an unchanged, unassigned doll battle."""
from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

from scripts.ops import managed_display


def latest_farm(source: Path) -> bool:
    root = Path(__file__).resolve().parents[2] / "logs" / "ops"
    if (source.parent != root or source.is_symlink() or not re.fullmatch(r"farm_\d{8}_\d{6}", source.name)):
        return False
    return source == max((f.parent for f in root.glob("farm_*/cycle_summary.json")
                          if re.fullmatch(r"farm_\d{8}_\d{6}", f.parent.name)), default=None)


def verified_doll(source: Path, game_start: float) -> bool:
    """No input. Recheck saved and live turn, controls and lineup before one operator-only rejoin."""
    import cv2

    from scripts.ops import mirror_recovery as recovery
    from scripts.ops.inspect_screen import inspect_screen
    from tasks.battle.stalled_doll import controls, same_board

    display = managed_display.active()
    stops = list(source.glob("stuck_oscillation_f3_*.jpg"))
    if not display or len(stops) != 1 or stops[0].is_symlink():
        return False
    old = cv2.imread(str(stops[0]))
    if controls(old) != "empty":
        return False
    import tempfile

    with tempfile.TemporaryDirectory(prefix="aalc-doll-check-") as folder:
        for i in range(2):
            path = Path(folder)/f"check-{i}.png"
            screen, rc = inspect_screen(display=display, save_path=path)
            if rc or screen.get("scene") != "battle" or screen.get("wave_hint") not in (None, "WAVE 1/1"):
                return False
            recovery.check_screen(screen)
            current = cv2.imread(str(path))
            # Match the seven portraits and speed dice to the saved JPEG.
            # Only the two fresh frames must also match the animated card art.
            if (recovery._battle_hud(path) != ("WAVE 1/1", 3) or controls(current) != "empty"
                    or not same_board(old, current, assigned=i == 0)):
                return False
            old = current
    return managed_display.active() == display and recovery.current_game_start() == game_start


def approved_extra(source: Path, summary: dict, heartbeat: dict, game_start: float | None, now: float) -> bool:
    """The automatic controller never creates approval files or carries a grant across processes."""
    entry = os.environ.pop("AALC_DOLL_REVIEW_ONCE", "")
    if not entry or not game_start:
        return False
    path = Path(entry)
    try:
        record = path.lstat()
        if (not path.is_absolute() or not stat.S_ISREG(record.st_mode) or record.st_uid != os.getuid()
                or stat.S_IMODE(record.st_mode) != 0o600 or record.st_nlink != 1 or record.st_size > 1024):
            return False
        decision = json.loads(path.read_text())
        prior = summary["recovery"]
        event = summary["battle_events"][-1]
        stop = summary["interrupted_at"]
        approved = decision["approved_at"]
        before = summary["modules_before"]
        stars = summary["entry_starlight"]
        if (type(approved) not in (float, int) or type(before) is not int or before < 20
                or type(stars) is not int or not 30 <= stars < 1100
                or not game_start < prior["confirmed_at"] < stop <= approved <= now <= approved+120
                or now-stop > 1800 or not latest_farm(source)
                or (summary["mode"],summary["starlight_preset"],summary["team"],summary["formation_number"])
                != ("farm_hard","value",2,2)
                or summary.get("outcome") != "stuck_battle_timeout" or summary.get("modules_after") is not None
                or heartbeat["modules_before"] != before or heartbeat["scene"] != "battle"
                or prior.get("attempt") != 2 or not event.get("stalled") or not event.get("deadline_reached")
                or event.get("deadline_kind") != "stage_timeout" or summary.get("max_floor") != 3
                or any(row["floor"] != 3 for row in (heartbeat,prior,event))
                or any(row["last_wave_turn"] != [1,1,3] for row in (heartbeat["battle"],prior,event))
                or any(row["verified_advances"] != 0 for row in (heartbeat["battle"],event))
                or decision != dict(source=str(source), game_start=game_start, interrupted_at=stop, attempt=3,
                                    floor=3, modules_before=before, entry_starlight=stars, team=2,
                                    marker=[1,1,3], approved_at=approved)
                or not verified_doll(source, game_start) or not os.path.samestat(path.lstat(), record)):
            return False
        path.unlink()
        return True
    except (IndexError, KeyError, OSError, TypeError, ValueError):
        return False
