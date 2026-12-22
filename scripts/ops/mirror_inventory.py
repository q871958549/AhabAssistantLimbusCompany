"""Recover a scoring observation from existing, same-run inventory images. No inputs or receipts."""
from __future__ import annotations

import re
import time
from pathlib import Path

from scripts.ops.mirror_decisions import compact_decisions
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import SYSTEMS, push_matches


def _inventory_pair(first, second):
    import numpy as np
    from PIL import Image

    from module.ocr import ocr
    from tasks.mirror.fusion_preview import held_hourglass

    ref = Path(__file__).resolve().parents[2] / "assets/images/default/share/mirror/shop/fusion_result/charge_hard_1.png"
    with Image.open(first) as a, Image.open(second) as b, Image.open(ref) as template:
        spot = held_hourglass(a, b, np.asarray(template.convert("L")))
        if spot:
            section = ocr.run(np.asarray(b)[411:516, 1241:1632])
            if (tuple(section.txts or ()) == ("所持E.G.O饰品",) and len(section.scores) == 1
                    and .94 <= section.scores[0] <= 1):
                return spot
    return None


def _record(session, index, stage, start, end):
    path = session / f"{index:05}_{stage}.json"
    img = path.with_suffix(".png")
    if any(p.is_symlink() or not p.is_file() for p in (path, img)):
        raise ValueError("recording pair missing")
    meta = read_json(path)
    at = path.stat().st_mtime
    if (meta["stage"] != stage or meta["frame_index"] != index or meta["image_file"] != img.name
            or not start <= at <= end or abs(img.stat().st_mtime - at) > 2
            or abs(time.mktime(time.strptime(meta["timestamp"], "%Y-%m-%dT%H:%M:%S")) - at) > 2):
        raise ValueError("recording clock or index mismatch")
    return meta["metadata"], at, img


def previous_hourglass(source: Path, floor: int, recordings: Path) -> bool:
    """Only consult this after an independently verified landing and a missing T-1 name.

    Two closed shops must agree in the same recording session. Also match each
    following reward's growing inventory prefix to distinguish adjacent runs.
    """
    from module.expert.gift_routes import core_progress

    try:
        saved = read_json(source / "cycle_summary.json")
        if (not push_matches(saved, exact=True) or saved.get("starlight_preset") != "full_3"
                or saved.get("modules_after") is not None or saved.get("starlight_after") is not None
                or source.parent.name != "mirror_loop" or source.is_symlink() or recordings.is_symlink()
                or any((source / n).is_symlink() for n in ("cycle_summary.json", "last_progress.json", "floor_decisions.json"))):
            return False
        names = saved["owned_gifts"]
        beat = read_json(source / "last_progress.json")
        start, end = beat["started_at"], beat["last_progress_at"]
        core = core_progress(names, noir=saved["team"] == 3)["第一类永动机"]
        if (core["seen"] or core["unseen"] or saved["modules_before"] != beat["modules_before"]
                or not 0 < start <= end or not 1 <= floor <= beat["floor"] <= 15):
            return False
        closed = {r["floor"] for r in compact_decisions(source, all_floors=True)
                  if r["floor"] <= floor and len(r["shops"]) == 1 and r["shops"][0]["returned"] is True}
        if len(closed) < 2:
            return False
        sessions = [s for s in recordings.glob("session_*") if re.fullmatch(r"session_\d{8}_\d{6}", s.name)
                    and start <= time.mktime(time.strptime(s.name, "session_%Y%m%d_%H%M%S")) <= end]
        if len(sessions) != 1 or sessions[0].is_symlink():
            return False
        session = sessions[0]
        previous = None
        for p in sorted(session.glob("*_mirror_recipe_gap_f*.json")):
            meta = read_json(p) if not p.is_symlink() else {}
            data = meta.get("metadata") or {}
            level = data.get("floor")
            if level not in closed or data.get("view") != "list" or data.get("targets") != ["第一类永动机"]:
                continue
            num = meta["frame_index"]
            stage = f"mirror_recipe_gap_f{level}"
            left, at, a = _record(session, num, stage, start, end)
            right, when, b = _record(session, num + 1, stage, at, min(at + 2, end))
            if (p != a.with_suffix(".json") or left.get("below") != [] or left.get("labels") != 1
                    or right != dict(left, view="labels")):
                continue
            next_frame, reward_at, _ = _record(session, num + 2, f"mirror_trial_f{level}", when, end)
            request = next_frame["request"]
            items = request["owned_gifts"]
            if (request["floor"] != level or request["hollow_farm"] is not False
                    or [request["archetype"], request["secondary_archetype"]] != SYSTEMS[saved["team"]]
                    or len(items) < 8 or names[:len(items)] != items or not (spot := _inventory_pair(a, b))):
                return False
            if previous:
                last_level, last_reward, count, position = previous
                if last_level + 1 == level and last_reward < at and count < len(items) and position != spot:
                    return read_json(source / "cycle_summary.json") == saved
            previous = level, reward_at, len(items), spot
        return False
    except (KeyError, OSError, ValueError, TypeError, AttributeError, IndexError, RuntimeError, ImportError, OverflowError):
        return False
