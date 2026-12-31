"""An already opened ordinary encounter awaiting deployment. Never re-enter or issue a retry."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from scripts.ops import mirror_noir_node as node
from scripts.ops import mirror_repair, mirror_teams
from scripts.ops.mirror_state import read_json

DENIAL = "重试前未核实同一游戏和原战败页"


def candidate(s: dict) -> bool:
    return (
        (s.get("mode"), s.get("team"), s.get("outcome"), s.get("error_detail"))
        == ("farm_hard", 1, "recovery_denied", DENIAL)
        and s.get("modules_after") is None
        and not s.get("battle_events")
    )


def opened(beat: dict, floors: list) -> bool:
    return (
        beat.get("scene") == "start"
        and beat.get("floor") == 2
        and beat.get("history_len") == beat.get("progress_seq") == 1
        and not beat.get("battle")
        and floors
        == [
            dict(
                floor=2,
                packs=[],
                shops=[],
                routes=[dict(direction="current", path=["normal_battle"], map_alive=12, enter_clicked=True)],
            )
        ]
    )


def matches(rows: list) -> bool:
    from module.perception.noir_selection import _at

    if node._unsafe(rows):
        return False

    def has(label: str, x: int, y: int) -> bool:
        found = [r for r in rows if r["text"].replace(" ", "") == label]
        return len(found) == 1 and _at(found[0], x, y)

    labels = [
        ("待命人员编队5/5", 1293, 254),
        ("重置选择", 2330, 959),
        ("参战人数", 2206, 1046),
        ("12/12", 2351, 1048),
        ("开始战斗", 2292, 1177),
    ]
    badges = [r for r in rows if r["text"] in {"SELECTED", "BACKUP"}]
    return (
        len(badges) == 12
        and all(has(*s) for s in labels)
        and all(
            any(
                r["text"] == ("SELECTED" if i + 1 in mirror_teams.NOIR_DYEHOUSE[:7] else "BACKUP")
                and _at(r, 594 + i % 6 * 264, 501 + i // 6 * 397)
                for r in badges
            )
            for i in range(12)
        )
    )


def plan(source: Path, out: Path | None) -> dict:
    import cv2
    from PIL import Image

    from scripts.ops import farm_occupied as occupied
    from scripts.ops.mirror_credit import _ocr

    require = occupied.require
    files = mirror_repair._files(source, False)
    if out:
        require(files[-2:] == [source, out])
        files = files[:-1]
    require(len(files) >= 3 and files[-1] == source and candidate(read_json(source / "cycle_summary.json")))
    origin, prior = files[-3:-1]
    info = occupied._plan(prior, source, landing=out)
    stamp = read_json(source / "recovery.json")
    beat = read_json(source / "last_progress.json")
    require(
        all(stamp.get(k) == v for k, v in info.items())
        and stamp.get("resumed_scene") == "mirror_map"
        and stamp["attempt"] == 2
        and stamp["interrupted_at"] <= stamp["confirmed_at"] <= beat["started_at"]
        and opened(beat, read_json(source / "floor_decisions.json")["floors"])
    )
    team = read_json(origin / "team3_audit.json")["team"]
    require(
        mirror_teams.noir_frontline(team, list(mirror_teams.NOIR_DYEHOUSE))
        and team["identities"][1] == mirror_teams.MAO_FAUST
    )
    reference = prior / "unverified_after.png"
    ref = cv2.imread(str(reference), 0)
    t = beat["started_at"] - 0.01
    for tag in ("bus1", "bus2", "door1", "door2"):
        p = source / f"occupied_{tag}.png"
        require(not p.is_symlink() and t <= p.stat().st_mtime <= time.time())
        t = p.stat().st_mtime
        if tag.startswith("bus"):
            require(node.same_node(reference, p) and occupied._map(_ocr(p), info["occupied"]))
        else:
            with Image.open(p) as frame:
                require(node.titled_panel(frame, info["occupied"], ref, _ocr(p)[0]))
    require(t <= (source / "cycle_summary.json").stat().st_mtime and 0 <= time.time() - t <= 1800)
    # Same already selected encounter. Do not open anything, renew the clock or increment a counter.
    return dict(
        info,
        source=source.name,
        landed_from=prior.name,
        started_at=beat["started_at"],
        last_scene="deployment",
        last_progress_at=beat["last_progress_at"],
        interrupted_at=t,
    )


def check(path: Path) -> None:
    from scripts.ops.farm_occupied import require
    from scripts.ops.mirror_credit import _ocr

    rows, size = _ocr(path)
    require(size == (2560, 1440) and matches(rows))


def retain(mirror: Any, auto: Any, source: Path, out: Path, info: dict, display: str) -> None:
    from scripts.ops import farm_occupied as occupied
    from scripts.ops.inspect_screen import _run_ocr_on_image

    occupied.owner(source, out, info, display)
    auto.check_stop()
    frame = auto.take_screenshot(gray=False)
    occupied.require(
        frame is not None
        and frame.size == (2560, 1440)
        and matches(_run_ocr_on_image(frame, quiet=False))
        and mirror.floor == 2
        and mirror.expert_advisor.confirmed_pack == (2, info["confirmed_pack"])
        and read_json(out / "recovery.json") == info
    )
    occupied.owner(source, out, info, display)
