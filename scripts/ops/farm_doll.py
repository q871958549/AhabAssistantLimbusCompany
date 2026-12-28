"""Read-only checks for the historical third landing on the stalled doll turn."""
from __future__ import annotations

from pathlib import Path

from scripts.ops.mirror_state import read_json


def confirmed_history(source: Path, summary: dict, heartbeat: dict, receipt: dict) -> bool:
    """Match both recorded landings. No live probe, input, file consumption or permission to resume."""
    try:
        prior = summary["recovery"]
        event = summary["battle_events"][-1]
        stop, landed = summary["interrupted_at"], receipt["confirmed_at"]
        before, stars = summary["modules_before"], summary["entry_starlight"]
        return (
            not source.is_symlink() and not (source / "recovery.json").is_symlink()
            and prior == read_json(source / "recovery.json")
            and prior["source"] == summary["advisor_source"] and prior["source"] != source.name
            and prior["attempt"] == 2 and receipt["attempt"] == 3
            and type(before) is int and before >= 20 and heartbeat["modules_before"] == before
            and type(stars) is int and 30 <= stars < 1100
            and summary["formation_number"] == 2 and summary["max_floor"] == 3
            and summary["outcome"] == "stuck_battle_timeout" and summary.get("modules_after") is None
            and summary.get("starlight_after") is None and bool(summary["owned_gifts"])
            and 0 < prior["confirmed_at"] <= heartbeat["started_at"] <= heartbeat["last_progress_at"] <= stop
            and 0 <= landed - stop <= 1800 and receipt["recovery_sec"] == round(landed - stop, 2)
            and receipt["gap_sec"] == round(landed - heartbeat["last_progress_at"], 2)
            and all((r["mode"], r["team"], r["preset"], r["floor"]) == ("farm_hard", 2, "value", 3)
                    and r["modules_before"] == before and r["entry_starlight"] == stars
                    and r["resumed_scene"] == r["last_scene"] == "battle" and r["verified_hud"] == ["WAVE 1/1", 3]
                    for r in (prior, receipt))
            and heartbeat["scene"] == "battle" and event["floor"] == heartbeat["floor"] == 3
            and event["stalled"] is True and event["deadline_reached"] is True
            and event["deadline_kind"] == "stage_timeout" and not event.get("exit_scene")
            and event["verified_advances"] == heartbeat["battle"]["verified_advances"] == 0
            and all(r["last_wave_turn"] == [1, 1, 3] for r in (heartbeat["battle"], prior, event, receipt))
        )
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError):
        return False
