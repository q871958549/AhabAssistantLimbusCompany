"""Verified return to stage entry after a six-person defeat. Never select retry or accept deaths."""

from __future__ import annotations

import time

from module.expert.last_stand import DeploymentWipe
from scripts.ops import mirror_recovery as rc
from scripts.ops.inspect_screen import _run_ocr_on_image
from scripts.ops.mirror_input_guard import idle
from scripts.ops.mirror_state import read_json

LABELS = (
    ("前往关卡入场界面", 1405, 485),
    ("当前阶层", 928, 552),
    ("前往关卡入场界面。", 1376, 541),
    ("您可在此重新设定编队顺序。", 1427, 572),
    ("15/15", 928, 627),
    ("重试关卡", 1338, 667),
    ("从第一波次开始重新挑战关卡。继续保持编队界面中的", 1571, 723),
    ("编队顺序。", 1326, 753),
    ("参加战斗的全体罪人已经死亡。", 918, 778),
    ("接受结果并前往关卡入场界面", 1489, 850),
    ("当前剩余人员：", 841, 872),
    ("6/12", 992, 870),
    ("接受罪人死亡等当前的战斗结果，并前往关卡入场界面", 1572, 922),
    ("确认", 1330, 1053),
)


def exact(items):
    if not isinstance(items, list) or len(items) != len(LABELS):
        return False
    try:
        remaining = {k: (x, y) for k, x, y in LABELS}
        for item in items:
            x, y = remaining.pop(item["text"].strip())
            if not (0.9 <= item["score"] <= 1 and abs(item["cx"] - x) < 36 and abs(item["cy"] - y) < 20):
                return False
        return not remaining
    except (TypeError, KeyError, AttributeError, ValueError):
        return False


def _confirm(shot):
    import numpy as np

    if shot is None or shot.size != (2560, 1440):
        return -1
    pixels = np.asarray(shot.convert("RGB"))
    return min(float(pixels[1030:1070, x : x + 70, 0].mean()) for x in (1120, 1370))


def unselected(shot):
    return 25 < _confirm(shot) < 95 and exact(_run_ocr_on_image(shot, quiet=False))


def selected(first, second, items):
    """Disabled -> enabled plus a changed first option and two untouched lower options."""
    import numpy as np

    if not exact(items) or not 25 < _confirm(first) < 95 or not _confirm(second) > 150:
        return False
    delta = np.abs(np.asarray(first.convert("RGB"), dtype="int16") - np.asarray(second.convert("RGB"), dtype="int16"))

    def changed(y):
        return float((delta[y : y + 154, 1247:1910].max(axis=2) > 35).mean())

    return changed(448) > 0.024 and max(changed(631), changed(815)) < 0.014


def exhausted(info, saved, game, now):
    """Extra evidence after mirror_stop.capped, never a standalone admission check."""
    from scripts.ops.mirror_noir_deployment import SIX

    try:
        last = saved["battle_events"][-1]
        marker = info["last_wave_turn"]
        prior = saved["recovery"]
        return bool(
            info["settlement_only"] is True
            and info["mode"] == "endless_15f"
            and info["preset"] == "full_3"
            and info["floor"] == saved["max_floor"] == last["floor"] == prior["floor"] == 15
            and info["team"] == prior["team"] == 3
            and prior["resumed_scene"] == "battle"
            and info["attempt"] == prior["attempt"] == rc.MAX_SAME_FLOOR
            and saved["outcome"] == "stuck_battle_timeout"
            and saved["noir_six"] == dict(state="verified", floor=15, selected=SIX)
            and info["entry_starlight"] == saved["entry_starlight"] >= 1100
            and info["modules_before"] == saved["modules_before"] >= 20
            and all(saved.get(k) is None for k in ("modules_after", "modules_consumed", "starlight_after"))
            and last["stalled"] is True
            and last["deadline_kind"] == "hard_limit"
            and last["deadline_reached"] is True
            and last["hard_limit_remaining_sec"] == 0
            and last["attempt_advances"] >= 2
            and not last.get("exit_scene")
            and marker == last["last_wave_turn"]
            and len(marker) == 3
            and marker[0] == marker[1]
            and marker[2] >= 2
            and 0
            < game
            <= info["started_at"]
            <= info["interrupted_at"]
            == saved["interrupted_at"]
            <= now
            <= info["interrupted_at"] + 7200
        )
    except (IndexError, KeyError, ValueError, TypeError, AttributeError):
        return False


def deployed():
    """A timer may see files while a patch is still being tested. Require a published local build."""
    from scripts.ops import mirror_loop as loop

    paths = ("scripts/ops/mirror_stop.py", "scripts/ops/mirror_wipe.py", "module/expert/last_stand.py")
    return (
        not loop._run([*loop.GIT, "ls-files", "--error-unmatch", *paths], timeout=10).returncode
        and not loop._run([*loop.GIT, "diff", "--quiet", "HEAD", "--", *paths], timeout=10).returncode
    )


def verify(controller, floor, marker, shot):
    """Only the dedicated settlement child can attest to an actual deployment wipe."""
    from scripts.ops.mirror_stop import capped

    if floor != 15 or not marker or not unselected(shot):
        return None
    source = rc._previous_run(controller.folder)
    if not source or source.is_symlink():
        return None
    saved = read_json(source / "cycle_summary.json")
    now = time.time()
    info = capped(source, saved, controller.game, now)
    receipt = read_json(controller.folder / "recovery.json")
    if (
        not exhausted(info, saved, controller.game, now)
        or marker != info["last_wave_turn"]
        or any(receipt.get(k) != v for k, v in info.items())
        or receipt.get("resumed_scene") != "settlement_check"
        or not idle(controller.display)
    ):
        return None
    fresh = controller.frame()
    if not unselected(fresh):
        return None
    controller.record("collapse_first", shot)
    controller.record("collapse_verified", fresh)
    return DeploymentWipe(tuple(marker), 6)


def leave(controller):
    if controller.history or not idle(controller.display):
        raise rc.RecoveryDenied("无法核实原战败页控制权")
    first = controller.frame()
    if not unselected(first):
        raise rc.RecoveryDenied("战败选项变化，不提交")
    controller.send("wipe_entry", (1405, 485))
    for i in range(2):
        controller.auto.sleep(0.35)
        fresh = controller.frame()
        if fresh is None or not selected(first, fresh, _run_ocr_on_image(fresh, quiet=False)):
            if fresh is not None:
                controller.record("wipe_unverified", fresh)
            raise rc.RecoveryDenied("未核实已选择返回入场界面，不确认")
    controller.record("wipe_selected", fresh)
    controller.send("wipe_confirm", (1330, 1053))
