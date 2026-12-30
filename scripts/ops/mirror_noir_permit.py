"""User-authorized handoff of an already open first encounter after two normal resumes.

No permission writer in the scheduler. Bind a private one-use approval to the
specific failed door inspection and consume the original floor's repair slot.
"""

from __future__ import annotations

import os
import re
import stat

from scripts.ops.mirror_state import read_json

KIND = "confirmed_noir_door"
FILES = (
    "recover_map_1.png",
    "recover_map_2.png",
    "recovery.json",
    "resume_before.png",
    "last_progress.json",
    "floor_decisions.json",
    "noir_bus1.png",
    "noir_bus2.png",
    "noir_door1.png",
    "cycle_summary.json",
)


def permission(source):
    from scripts.ops import mirror_repair as repair

    return repair.STATE / f"{source.name}-door-approval.json"


def _check_maps(source, stop):
    from scripts.ops.mirror_noir_node import same_node

    reference = source / "unverified_after.png"
    return all(same_node(reference, stop / name) for name in (FILES[0], FILES[1], FILES[3], FILES[6], FILES[7]))


def panel(source, stop, path, info):
    import cv2
    from PIL import Image

    from scripts.ops.inspect_screen import _run_ocr_on_image
    from scripts.ops.mirror_noir_node import _agree, titled_panel

    if not path.is_file() or path.is_symlink():
        return False
    ref = cv2.imread(str(source / "unverified_after.png"), 0)
    before, current = (cv2.imread(str(p), 0) for p in (stop / "noir_door1.png", path))
    if any(a is None or a.shape != (1440, 2560) for a in (before, current)):
        return False
    for x, y, u, v in (
        (440, 300, 860, 840),
        (1440, 480, 2420, 940),
        (1380, 970, 2500, 1190),
        (347, 1248, 2200, 1430),
        (33, 35, 630, 150),
    ):
        if not _agree(before[y:v, x:u], current[y:v, x:u]):
            return False
    with Image.open(path) as shot:
        frame = shot.convert("L")
        return titled_panel(frame, info["noir_opening"], ref, _run_ocr_on_image(frame, quiet=False))


def _check(source, info, stop, game, files, issued):
    from scripts.ops import mirror_noir_opening as gate
    from scripts.ops import mirror_repair as repair

    proof = info["noir_opening"]
    repair._require(
        re.fullmatch(r"run_\d{8}_\d{6}", stop.name)
        and not stop.is_symlink()
        and not source.is_symlink()
        and source.name == info["source"]
        and info["modules_before"] >= 20
        and (info["mode"], info["team"], info["floor"], info["preset"]) == ("endless_15f", 3, 1, "full_3")
        and 0 < game == repair.game_start() <= proof["original_start"]
        and 0 <= repair.now() - issued <= 600
        and not ({p.name for p in stop.iterdir()} - set(FILES) - {"cycle_review.json", "review-case.json"})
        and gate.signature(stop, FILES) == files
        and gate._matches_files(source, proof)
    )


def _approval(source, info):
    from scripts.ops import mirror_repair as repair

    request = permission(source)
    st = request.lstat()
    repair._require(
        stat.S_ISREG(st.st_mode)
        and st.st_uid == os.getuid()
        and st.st_nlink == 1
        and not st.st_mode & 0o077
        and not request.parent.is_symlink()
    )
    approval = read_json(request)
    repair._require(
        approval["source"] == source.name
        and approval["attempt"] == 3
        and approval["origin"] == info["noir_opening"]["origin"]
        and re.fullmatch(r"run_\d{8}_\d{6}", approval["stop"])
    )
    stop = source.parent / approval["stop"]
    _check(source, info, stop, approval["game"], approval["files"], st.st_mtime)
    return stop, dict(approval, kind=KIND, floor=1, team=3, ledger=source.name, issued=st.st_mtime)


def consider(source, expected, *, reserved=False):
    from scripts.ops import mirror_noir_opening as gate
    from scripts.ops import mirror_repair as repair

    try:
        stop, plan = _approval(source, expected)
        paths = repair._files(source, True)
        target = paths[-1]
        repair._require(
            expected["attempt"] == 2
            and (
                paths[-2:] == [source, stop]
                or (
                    paths[-3:] == [source, stop, target]
                    and not target.is_symlink()
                    and not (target / "cycle_summary.json").exists()
                )
            )
            and (reserved or not (repair._path(plan).exists() or repair._path(plan).is_symlink()))
        )
        summary = read_json(stop / "cycle_summary.json")
        receipt = read_json(stop / "recovery.json")
        beat = read_json(stop / "last_progress.json")
        times = [ns / 1e9 for ns, _ in plan["files"]]
        when = receipt["confirmed_at"]
        repair._require(
            all(receipt[k] == v for k, v in expected.items())
            and receipt["resumed_scene"] == "mirror_map"
            and not receipt.get("repair")
            and set(summary) == {"mode", "team", "outcome", "error_detail", "timestamp"}
            and summary["mode"] == expected["mode"]
            and summary["team"] == 3
            and summary["outcome"] == "recovery_denied"
            and summary["error_detail"] == gate.MISMATCH
            and read_json(stop / "floor_decisions.json") == dict(run=stop.name, version=1, floors=[], recent=[])
            and beat["floor"] == 1
            and beat["progress_seq"] == 1
            and beat["scene"] == "start"
            and beat["modules_before"] == expected["modules_before"]
            and times == sorted(times)
            and times[1] <= when <= times[2]
            and expected["interrupted_at"] <= times[0]
            and when - expected["interrupted_at"] <= 1800
            and times[3] <= beat["started_at"] <= beat["last_progress_at"] <= times[4]
            and times[-1] - when <= 60
            and times[-1] <= plan["issued"]
            and repair.now() - times[-1] <= 86400
            and _check_maps(source, stop)
            and panel(source, stop, stop / "noir_door1.png", expected)
        )
        return dict(expected, attempt=3, repair=plan, interrupted_at=times[-1])
    except repair.ERRORS:
        repair._require(False, "黑派本局额外授权或入口证据无效")


def check_target(source, out, info):
    from scripts.ops import mirror_repair as repair

    paths = repair._files(source, True)
    repair._require(
        paths[-3:] == [source, source.parent / info["repair"]["stop"], out]
        and not out.is_symlink()
        and not source.is_symlink()
    )


def owner(source, out, info, display, *, reserved=True):
    from scripts.ops import mirror_repair as repair

    check_target(source, out, info)
    stop, plan = _approval(source, info)
    repair._require(info["attempt"] == 3 and plan == info["repair"] and repair._owned(info, display))
    if reserved:
        token = read_json(repair._path(plan))
        repair._require(
            token["target"] == out.name
            and token["checkpoint"]["repair"] == plan
            and not repair._path(plan).is_symlink()
        )
    return stop


def land(source, out, info, initial, display, minimum):
    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair as repair

    rc.check_screen(initial)
    repair._require(info["modules_before"] >= max(20, minimum) and initial["scene"] == "mirror_map")
    stop = owner(source, out, info, display, reserved=False)
    for tag in ("door_1", "door_2"):
        shot = out / f"recover_{tag}.png"
        repair._require(not shot.exists() and not shot.is_symlink())
        screen = repair._sample(out, tag, display)
        repair._require(
            screen["scene"] == "mirror_map"
            and screen.get("floor_hint") in (1, None)
            and panel(source, stop, shot, info),
            "未确认同一局普通遭遇入口",
        )
    repair._reserve(source, out, info, display)
    rc.record_resume(info, out, "mirror_map")
    return True, info["modules_before"]


def restore(advisor, source, out, info, expected, original, saved):
    from scripts.ops import mirror_recovery as rc

    if info.get("resumed_scene") != "mirror_map" or consider(source, expected, reserved=True) != original:
        return False
    check_target(source, out, info)
    if not rc._restore_history(advisor, saved):
        return False
    advisor.current_pack_name = expected["confirmed_pack"]
    advisor.confirmed_pack = (1, advisor.current_pack_name)
    return True
