"""A full Noir run can reach F15 pack selection before the F14 heartbeat advances."""

from __future__ import annotations

import re
import time
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageChops

from scripts.ops import inspect_screen as probe
from scripts.ops.mirror_decisions import _picked_title, compact_decisions
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches


def pending(source: Path, saved: dict, beat: dict) -> int | None:
    """Return the expected remaining refreshes, never a selected pack or permission to act."""
    try:
        if (source.is_symlink() or source.parent.name != "mirror_loop"
                or not re.fullmatch(r"run_\d{8}_\d{6}", source.name)
                or any((source / f).is_symlink() for f in ("cycle_summary.json", "last_progress.json",
                                                            "floor_decisions.json", "unverified_after.png"))
                or not push_matches(saved, exact=True) or saved["team"] != 3 or saved["starlight_preset"] != "full_3"
                or saved["outcome"] != "timeout" or saved["error_detail"] != "max_minutes=210.0 reached"
                or saved["max_floor"] != 15 or saved["start_floor"] != 0 or saved.get("recovery")
                or saved.get("advisor_source") or saved.get("trial_sources")
                or saved["opening_cost"] != 930 or saved["opening_bonus"] != [3]*10
                or type(saved["entry_starlight"]) is not int or saved["entry_starlight"] < 1100
                or type(saved["modules_before"]) is not int or saved["modules_before"] < 10
                or saved["modules_before"] != beat["modules_before"] or saved["modules_after"] is not None
                or saved.get("starlight_after") is not None or saved.get("early_settlement")
                or not saved["owned_gifts"] or not saved["trial_ledger"]):
            return None

        stop, progress = saved["interrupted_at"], beat["last_progress_at"]
        # The old return routine tried for 90 s before retaining the unverified screen.
        if (beat["floor"] != 14 or beat["scene"] != "challenge_constraints" or beat.get("battle")
                or beat["detail"] != "floor 14 challenge confirmed" or beat["last_touch_at"] != progress
                or not 0 <= stop - progress <= 180 or not 12600 <= stop - beat["started_at"] <= 12630
                or not 0 <= (source / "unverified_after.png").stat().st_mtime - stop <= 180):
            return None
        recent = beat["recent_transitions"]
        i = max(i for i, step in enumerate(recent) if step["scene"] == "extreme_battle")
        trail = recent[i:]
        if (len(trail) < 4 or trail[1]["scene"] != "reward_card"
                or any(step["scene"] != "ego_gift" for step in trail[2:-1])
                or any(row["floor"] != 14 or row["seq"] != beat["progress_seq"]-j or row["timestamp"] > progress
                       for j, row in enumerate(reversed(trail)))
                or any(a["timestamp"] >= b["timestamp"] for a, b in zip(trail, trail[1:]))
                or any(trail[-1][k] != beat[k] for k in ("scene", "detail")) or trail[-1]["timestamp"] != progress):
            return None
        last = saved["battle_events"][-1]
        if (last["floor"] != 14 or last["stalled"] is not False or last["deadline_reached"] is not False
                or last.get("interrupted_by") or any(e["floor"] > 14 for e in saved["battle_events"])):
            return None
        compact = compact_decisions(source)
        previous, row = compact[-2:]
        route = previous["last_route"]
        raw = read_json(source / "floor_decisions.json")["floors"]
        packs = raw[-1]["packs"]
        if (compact != saved["floor_decisions"] or previous["floor"] != 14 or not _picked_title(previous)
                or route["path"] != ["boss"] or route["enter_clicked"] is not True or row["floor"] != 15
                or raw[-1]["floor"] != 15 or any(f["floor"] >= 15 for f in raw[:-1])
                or row["pack_exit"] is not None or row["routes"] or row["shops"] or row.get("entry_checks")
                or not 1 <= len(packs) <= 5 or any(p["refresh"] is not True or p["left"] != 5-j
                                                    for j, p in enumerate(packs))):
            return None
        return 5 - len(packs)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None


def _header(screen: dict, left: int) -> bool:
    if (screen.get("image_size") != [2560, 1440] or screen.get("scene") != "mirror_map"
            or screen.get("floor_hint") not in (None, 15) or screen.get("wave_hint") is not None
            or screen.get("danger_flags") or screen.get("capture_error")
            or screen["ocr_total"] != len(screen["ocr_items"])):
        return False
    items = screen["ocr_items"]
    expected = (("主题卡包观测", 423, 94), ("选择15层主题卡包", 1281, 237), (f"刷新{left}/5", 2195, 93))
    for text, x, y in expected:
        hits = [item for item in items if abs(item["cx"]-x) <= 90 and abs(item["cy"]-y) <= 40]
        if len(hits) != 1 or hits[0]["text"].replace(" ", "") != text or not .96 <= hits[0]["score"] <= 1:
            return False
    words = "".join(i["text"].replace(" ", "") for i in items)
    return (words.count("选择") == words.count("刷新") == 1 and "HARD" in words
            and not any(t in words for t in ("取消", "确认", "确定", "放弃", "退出", "购买", "是否", "继续")))


def same_panel(reference: Path, image: Image.Image) -> bool:
    """Ignore the timer, badges and moving edges. Static card art, titles and controls matched pixel for pixel."""
    with Image.open(reference) as original:
        if original.size != (2560, 1440) or image.size != original.size:
            return False
        diff = ImageChops.difference(original.convert("L"), image.convert("L"))
    boxes = [(200, 50, 670, 137), (950, 180, 1595, 282), (1995, 50, 2360, 137)]
    boxes += [(x-140, 415, x+140, 1000) for x in (454, 864, 1279, 1689, 2100)]
    return not any(diff.crop(box).getbbox() for box in boxes)


def verify(source: Path, info: dict, screen: dict, display: str) -> bool:
    """Use a current render of the same game, never a filename or the map classifier alone."""
    from scripts.ops import mirror_recovery as recovery

    try:
        recovery.check_screen(screen)
        game = recovery.current_game_start(candidates=screen["processes"]["limbus"])
        if (not display or display != screen["display"] or display != probe._managed_probe_display()
                or not game or game > info["started_at"] or not 0 <= time.time()-info["interrupted_at"] <= 1800
                or info["source"] != source.name or info["attempt"] != 1 or info["floor"] != 15
                or info.get("confirmed_pack") or not _header(screen, info["pack_left"])):
            return False
        path = Path(screen["saved_path"])
        if path.is_symlink() or not 0 <= time.time()-path.stat().st_mtime <= 15:
            return False
        original = source / "unverified_after.png"
        if original.is_symlink() or path.samefile(original):
            return False
        with Image.open(path) as image:
            return same_panel(original, image) and recovery.current_game_start() == game
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, recovery.RecoveryDenied):
        return False


@lru_cache(maxsize=4)
def _archived_header(path: Path, left: int, stamp: tuple[int, ...]) -> bool:
    """Cache only the OCR of an unchanged archive. The two independent landing frames are checked afresh."""
    from scripts.ops.mirror_credit import _ocr

    items, size = _ocr(path)
    screen = dict(probe.classify_screen(items), ocr_items=items, ocr_total=len(items), image_size=list(size))
    return _header(screen, left)


def review_handoff(run: Path, summary: dict, prior: Path) -> dict | None:
    """Join the F14 reward and F15 pack for reporting only. Never authorize a retry, payment or clear."""
    from scripts.ops import mirror_recovery as recovery

    try:
        if (prior.parent != run.parent or run.is_symlink() or recovery._previous_run(run) != prior
                or summary.get("advisor_source") != prior.name or not push_matches(summary, exact=True)
                or summary.get("start_floor") != 15 or summary.get("starlight_preset") != "full_3"
                or summary.get("opening_cost") != 0 or summary.get("trial_sources")
                or any((run / name).is_symlink() for name in ("cycle_summary.json", "last_progress.json",
                                                              "recovery.json", "floor_decisions.json"))):
            return None
        info = summary["recovery"]
        expected = recovery.checkpoint(prior, "endless_15f", 3, "full_3")
        left = expected["pack_left"]
        beat = read_json(run / "last_progress.json")
        stop, progress, confirmed = expected["interrupted_at"], expected["last_progress_at"], info["confirmed_at"]
        delay = round(confirmed-stop, 2)
        if (info != read_json(run / "recovery.json") or info != dict(
                expected, confirmed_at=confirmed, resumed_scene="theme_pack",
                gap_sec=round(confirmed-progress, 2), recovery_sec=delay)
                or any(summary[k] != expected[k] for k in ("team", "entry_starlight", "modules_before"))
                or beat["modules_before"] != expected["modules_before"] or beat["floor"] != 15
                or not 0 <= confirmed-stop <= 1800 or not 0 <= beat["started_at"]-confirmed <= 30):
            return None
        saved = read_json(prior / "cycle_summary.json")
        record = read_json(run / "floor_decisions.json")
        if (saved.get("modules_consumed") is not None or record.get("version") != 1
                or record.get("run") != run.name or len(record["floors"]) != 1
                or record["floors"][0]["floor"] != 15 or record["floors"][0]["packs"][0]["left"] != left):
            return None
        reference = prior / "unverified_after.png"
        initial, landing = run / "recover_initial.png", run / "resume_before.png"
        files = (reference, initial, landing)
        if any(p.is_symlink() or not p.is_file() for p in files):
            return None
        original, first, last = [p.stat() for p in files]
        if (len({(s.st_dev, s.st_ino) for s in (original, first, last)}) != 3
                or not stop <= original.st_mtime <= first.st_mtime <= last.st_mtime <= confirmed
                or confirmed-first.st_mtime > 30):
            return None
        for path in (initial, landing):
            with Image.open(path) as frame:
                if not same_panel(reference, frame):
                    return None
        stamp = (original.st_dev, original.st_ino, original.st_size, original.st_mtime_ns, original.st_ctime_ns)
        if _archived_header(reference, left, stamp):
            return dict(floor=15, pack_left=left, recovery_sec=delay)
    except (recovery.RecoveryDenied, OSError, KeyError, ValueError, TypeError, IndexError, AttributeError, RuntimeError):
        return None
    return None
