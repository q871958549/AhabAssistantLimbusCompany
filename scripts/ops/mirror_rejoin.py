"""Read-only strategy evidence after an operator has already rejoined the same map.

This does not grant permission to enter a save, retry an action or spend resources.
The normal same-process watchdog and input guards remain independent.
"""

import re
from pathlib import Path

from scripts.ops import game_runtime
from scripts.ops import mirror_credit as credit
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches


def _same_map(page, floor, pack):
    if (page[1] != (2560, 1440)
            or credit._field(page, 282, 212, 110, 25) != f"正在探索第{floor}层"
            or credit._field(page, 142, 270, 80, 24) != pack):
        return None
    amounts = tuple(credit._field(page, x, 94, 72, 30) or "" for x in (2078, 2257))
    return amounts if all(re.fullmatch(r"[0-9]{1,4}", n) for n in amounts) else None


def rejoined_map(prior: Path, landing: Path, saved, beat, floor, team, game, now, short_title):
    """Require the immediately adjacent sessions, original proof and a fresh in-place map."""
    cache = game_runtime.STATE / prior.name / "event_rejoin"
    proof = read_json(cache / "proof.json")
    if (not proof or prior.is_symlink() or cache.is_symlink() or landing.is_symlink()
            or not game or proof.get("landing_game") != game or not short_title
            or saved.get("outcome") != "stuck_stale_heartbeat" or not push_matches(saved, exact=True)
            or saved.get("team") != team or saved.get("starlight_preset") != "full_3"
            or saved.get("start_floor") != 0 or saved.get("max_floor") != floor or saved.get("recovery")
            or any(saved.get(k) is not None for k in ("modules_after", "starlight_after", "modules_consumed"))
            or beat.get("scene") != "event" or beat.get("floor") != floor or not beat.get("progress_seq")
            or not 0 <= now - landing.stat().st_mtime <= 30):
        return None
    balance, before = saved["entry_starlight"], saved["modules_before"]
    info = proof["info"]
    if (type(balance) is not int or balance < 1100 or type(before) is not int or before < 10
            or before != beat["modules_before"] or proof.get("pack") != short_title
            or info.get("event_stop") is not True or info.get("attempt") != 1 or info.get("source") != prior.name
            or any(info.get(k) != saved[k] for k in ("team", "entry_starlight", "modules_before", "interrupted_at"))
            or any(info.get(k) != beat[k] for k in ("floor", "started_at", "last_progress_at"))):
        return None
    packet = read_json(prior / "handoff_packet.json")
    last = packet["last_progress"]
    if (last.get("is_stale") is not True or packet.get("timestamp") != saved["interrupted_at"]
            or any(packet.get(k) != saved[k] for k in ("mode", "max_floor", "outcome"))
            or any(last.get(k) != beat[k] for k in ("scene", "floor", "progress_seq", "last_progress_at", "modules_before"))):
        return None

    sessions = read_json(game_runtime.STATE / "sessions.json")["sessions"]
    if len(sessions) < 2:
        return None
    old, live = sessions[-2:]
    files = {prior / name: proof["sha256"][name] for name in (
        "cycle_summary.json", "last_progress.json", "handoff_packet.json", "floor_decisions.json",
        "stuck_watchdog.png", "starlight_entry.png", "verified_opening.png",
    )}
    frames = {key: cache / f"{key}.png" for key in ("route", "lobby", "menu", "dialog", "map")}
    files.update({path: proof["frames"][key] for key, path in frames.items()})
    if (live.get("ended_at") or not old["started_at"] <= proof["game_start"] <= old["started_at"] + 60
            or not live["started_at"] <= game <= live["started_at"] + 60
            or not proof["game_start"] <= beat["started_at"] <= (prior / "starlight_entry.png").stat().st_mtime
            < (prior / "verified_opening.png").stat().st_mtime <= frames["route"].stat().st_mtime
            <= beat["last_progress_at"] <= packet["timestamp"] - 480
            or not packet["timestamp"] <= (prior / "stuck_watchdog.png").stat().st_mtime <= proof["at"]
            <= old["ended_at"] < live["started_at"] or game - old["ended_at"] > 300
            or not game <= frames["lobby"].stat().st_mtime < frames["menu"].stat().st_mtime
            < frames["dialog"].stat().st_mtime < frames["map"].stat().st_mtime < landing.stat().st_mtime
            or any(path.is_symlink() or credit._digest(path) != digest for path, digest in files.items())):
        return None
    files[landing] = credit._digest(landing)
    if not all(credit._opening(credit._ocr(prior / name), balance)
               for name in ("starlight_entry.png", "verified_opening.png")):
        return None
    stopped = credit._ocr(prior / "stuck_watchdog.png")
    if (credit._field(stopped, 1268, 645, 100, 24) != "游戏无法运行。"
            or credit._field(stopped, 1268, 699, 100, 24) != "即将关闭游戏。"
            or credit._field(stopped, 1475, 935, 75, 35) != "重试"):
        return None
    lobby = credit._ocr(frames["lobby"])
    modules = credit._field(lobby, 928, 1282, 70, 26) or ""
    if (not re.fullmatch(r"[1-9][0-9]{1,3}", modules) or int(modules) not in (before, before+1)
            or credit._field(lobby, 1963, 1311, 88, 32) != "驾驶席"):
        return None
    menu, dialog = (credit._ocr(frames[key]) for key in ("menu", "dialog"))
    heading = credit._field(menu, 2103, 402, 120, 32) or ""
    if (not heading.startswith(short_title) or not heading.endswith("[HARD]")
            or credit._field(menu, 2217, 990, 65, 36) != "进入"
            or credit._field(dialog, 1280, 472, 95, 36) != "迷宫进度"
            or credit._field(dialog, 1281, 796, 75, 36) != "继续"
            or any(credit._field(page, 2312, 230, 78, 40) != str(balance)
                   or credit._field(page, 2215, 316, 105, 35) != f"西西弗之镜第{floor}层"
                   or credit._field(page, 2103, 402, 120, 32) != heading for page in (menu, dialog))):
        return None
    pack = heading.removesuffix("[HARD]")
    amounts = _same_map(credit._ocr(frames["route"]), floor, pack)
    if (not amounts or any(_same_map(credit._ocr(path), floor, pack) != amounts for path in (frames["map"], landing))
            or any(path.is_symlink() or credit._digest(path) != digest for path, digest in files.items())
            or proof != read_json(cache / "proof.json")):
        return None
    return int(modules), pack
