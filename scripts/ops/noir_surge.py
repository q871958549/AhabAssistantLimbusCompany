"""Verify a six-person Dream-Devouring Silt Current turn independently of the weak full-page digit."""

from __future__ import annotations

import fcntl
import re
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from module.expert.battle_evidence import valid_battle_budget
from scripts.ops import managed_display, mirror_input_guard, mirror_repair, mirror_teams
from scripts.ops.mirror_state import read_json

DENIED = "未确认同一局战斗或空闲大厅"
HUD = ("WAVE 1/1", 2)
PACK = "循环呼吸"
KIND = "surge_turn"


def applies(info: dict) -> bool:
    return (
        info.get("mode") == "endless_15f"
        and info.get("team") == 3
        and info.get("preset") == "full_3"
        and info.get("floor") == 9
        and info.get("last_scene") == "extreme_battle"
        and info.get("confirmed_pack") == PACK
        and info.get("last_wave_turn") == [1, 1, 2]
        and info.get("attempt") in (1, 2)
        and not any(
            info.get(k) for k in ("pending_retry", "submitted_turn_only", "repair", "farm_stage", "defeat_retry")
        )
    )


def remaining(info: dict, s: dict) -> float | None:
    try:
        ev = s["battle_events"][-1]
        if not (
            applies(info)
            and mirror_teams.push_matches(s, exact=True)
            and s["team"] == 3
            and s["max_floor"] == ev["floor"] == 9
            and s["starlight_preset"] == "full_3"
            and s["noir_six"] == dict(state="verified", floor=9, selected=[1, 3, 4, 6, 8, 9])
            and s["outcome"] == "stuck_battle_timeout"
            and s["entry_starlight"] == info["entry_starlight"] >= 1100
            and s["modules_before"] == info["modules_before"] >= 20
            and s.get("modules_after") is None
            and s.get("starlight_after") is None
            and valid_battle_budget(ev)
            and ev["deadline_kind"] == "stage_timeout"
            and ev["battle_restarts"] == 0
            and ev["last_wave_turn"] == info["last_wave_turn"]
            and not ev.get("exit_scene")
            and not ev.get("interrupted_by")
            and not ev.get("unconfirmed_wave_turn")
            and 0 < ev["hard_limit_remaining_sec"] <= 1800
            and 0 < ev["elapsed_sec"] <= 1800.1 - ev["hard_limit_remaining_sec"]
        ):
            return None
        return ev["hard_limit_remaining_sec"]
    except mirror_repair.ERRORS:
        return None


def _screen(s: dict, display: str) -> bool:
    from scripts.ops import mirror_recovery as rc

    rc.check_screen(s)
    return (
        s.get("scene") == "battle"
        and s.get("display") == display
        and s.get("floor_hint") in (None, 9)
        and s.get("wave_hint") in (None, HUD[0])
        and list(s.get("image_size", [])) == [2560, 1440]
        and not any(t["cy"] >= 110 and t["cx"] >= 100 and t["text"] != "2" for t in rc._corner_items(s))
    )


def _same(ref: Any, current: Any) -> bool:
    import cv2

    from module.expert import extreme_battle as b

    if current is None or ref is None or current.shape != ref.shape or current.shape != (1440, 2560, 3):
        return False
    for x, y, w, h in [(2438, 252, 84, 471), (1756, 1019, 158, 180)] + [
        (x - 56, 1264, 112, 137) for x in range(727, 1700, 162)
    ]:
        a, d = (cv2.cvtColor(f[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY) for f in (ref, current))
        if min(a.std(), d.std()) < 12 or cv2.matchTemplate(a, d, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.94:
            return False
    return (
        b._read_wave_turn(current) == ("1/1", "2")
        and b.count_fielded_portraits(current) == 6
        and all(
            k in b._default_ocr_text(current[y : y + 72, 1954:2114]).replace(" ", "")
            for k, y in (("胜率", 1054), ("伤害", 1134))
        )
    )


def verify(info: dict, initial: dict, out: Path, display: str, *, probe: Path | None = None) -> bool:
    """Read-only in coordinator and child, independently require two distinct frames and a corroborated 2."""
    import cv2
    import numpy as np

    from scripts.ops import mirror_recovery as rc

    try:
        if not applies(info) or not _screen(initial, display) or not re.fullmatch(r"run_\d{8}_\d{6}", info["source"]):
            return False
        src = mirror_repair.OPS / "mirror_loop" / info["source"]
        s = read_json(src / "cycle_summary.json")
        paths = mirror_repair._files(src, True)
        if probe is None:
            if not paths or paths[-1] != out:
                return False
            paths = paths[:-1]
        if not paths or (paths[-1] != src and (paths[-2:-1] != [src] or not refused(src, paths[-1]))):
            return False
        if probe is not None and paths[-1] != probe:
            return False
        game = rc.current_game_start()
        if (
            not game
            or game > info["started_at"]
            or not 0 <= time.time() - s["interrupted_at"] <= 1800
            or not remaining(info, s)
            or s["floor_decisions"][-1]["pack_exit"] != {"title": PACK, "left_screen": True}
            or s["floor_decisions"][-1]["last_route"]["path"] != ["boss"]
            or s["noir_faust"] != mirror_teams.MAO_FAUST
            or not s["noir_dyehouse"]
        ):
            return False
        archive = src / f"stuck_oscillation_f9_{int(s['interrupted_at'])}.jpg"
        if archive.is_symlink() or not archive.is_file():
            return False
        ref = cv2.imread(str(archive))
        if not _same(ref, ref):
            return False
        if paths[-1] != src:
            old = paths[-1] / "recover_battle_1.png"
            if not _same(ref, cv2.imread(str(old))) or rc._battle_hud(old, same_turn_two=True) != HUD:
                return False
        last = None
        for n in (1, 2):
            path = out / f"recover_battle_{n}.png"
            if path.exists() or path.is_symlink() or not mirror_input_guard.idle(display):
                return False
            sc, code = rc.inspect_screen(display=display, save_path=path, quiet=False)
            if code or not _screen(sc, display) or rc._battle_hud(path, same_turn_two=True) != HUD:
                return False
            frame = cv2.imread(str(path))
            if not _same(ref, frame) or (last is not None and np.array_equal(last, frame)):
                return False
            last = frame
        if (
            not managed_display.matches(display)
            or rc.current_game_start() != game
            or not mirror_input_guard.idle(display)
            or read_json(src / "cycle_summary.json") != s
        ):
            return False
        if probe is None:
            info.update(surge_turn=True, verified_hud=list(HUD))
        return True
    except (*mirror_repair.ERRORS, cv2.error, rc.RecoveryDenied):
        return False


def refused(source: Path, denied: Path) -> bool:
    d = read_json(denied / "cycle_summary.json")
    return (
        not denied.is_symlink()
        and not source.is_symlink()
        and (d.get("mode"), d.get("team"), d.get("outcome"), d.get("error_detail"))
        == ("endless_15f", 3, "recovery_denied", DENIED)
        and (denied / "recover_battle_1.png").is_file()
        and not any(
            (denied / p).is_symlink() for p in ("recover_battle_1.png", "cycle_summary.json", "review-case.json")
        )
        and not any(
            (denied / p).exists()
            for p in ("recover_battle_2.png", "recovery.json", "last_progress.json", "resume_before.png")
        )
    )


def reviewed(state: dict, source: Path, denied: Path) -> bool:
    from scripts.ops.mirror_review import replay_case

    a, b = (read_json(d / "review-case.json") for d in (source, denied))
    s = read_json(source / "cycle_summary.json")
    return (
        refused(source, denied)
        and a["expected"] == "STARTING"
        and a["resume_checked"] is True
        and a["run"] == source.name
        and b["run"] == denied.name
        and a["battles"] == s["battle_events"]
        and a["issue"] == b["previous_issue"] == "stuck_battle_timeout:F9"
        and b["issue"] == state["previous_issue"] == "recovery_denied:F0"
        and b["expected"] == "STALLED"
        and b["detail"] == state["wait_reason"] == DENIED
        and b["prior_strikes"] == a["prior_strikes"] + 1
        and state["infra_strikes"] == b["prior_strikes"] + 1
        and a["commit"] == b["commit"] == state["commit_at_launch"]
        and replay_case(a)
        and replay_case(b)
        and all(read_json(d / "cycle_review.json").get("run") == d.name for d in (source, denied))
    )


def retry(loop: Any, state: dict, games: list) -> bool:
    """A released controller and a tested version change can fix a no-input rejection exactly once."""
    from scripts.ops import daily_schedule as ds
    from scripts.ops import mirror_local_resume as local
    from scripts.ops import mirror_recovery as rc

    try:
        if (
            state.get("phase") != "STALLED"
            or state.get("wait_reason") != DENIED
            or len(games) != 1
            or any(state.get(k) for k in local._BUSY)
        ):
            return False
        denied = Path(state["run_dir"])
        if denied.parent != loop.LOOP_DIR:
            return False
        source = rc._previous_run(denied)
        if not source or not reviewed(state, source, denied):
            return False

        def version() -> str | None:
            head = local.repair_version(loop, state["commit_at_launch"], KIND)
            if (
                not head
                or loop._run([*loop.GIT, "rev-parse", "origin/linux-support"], timeout=8).stdout.strip() != head
                or loop._run(
                    [*loop.GIT, "diff", "--quiet", state["commit_at_launch"], head, "--", "scripts/ops/noir_surge.py"],
                    timeout=8,
                ).returncode
                != 1
                or loop._run(
                    [*loop.GIT, "diff", "--quiet", head, "--", "scripts/ops/noir_surge.py"], timeout=8
                ).returncode
                != 0
            ):
                return None
            return head

        display = managed_display.active()
        current = version()

        def owned() -> bool:
            return (
                local._available(loop, state, games, display)
                and mirror_repair._files(source, True)[-2:] == [source, denied]
                and ds.DailyPlan().status() == "complete"
                and mirror_input_guard.idle(display)
            )

        if not display or not current or not owned():
            return False
        with ds.RUNNER.open("a") as slot, TemporaryDirectory(prefix="aalc-surge-") as folder:
            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
            info = rc.checkpoint(source, "endless_15f", 3, "full_3")
            sc, code = rc.inspect_screen(display=display, no_save=True)
            if code or not verify(info, sc, Path(folder), display, probe=denied):
                return False
        if not owned() or version() != current or not reviewed(state, source, denied):
            return False
        candidate = dict(
            state,
            recover_from=str(source),
            local_recovery=dict(
                source=source.name,
                kind=KIND,
                floor=9,
                attempt=info["attempt"],
                previous=state["commit_at_launch"],
                verified_version=current,
                result="requested",
            ),
        )
        if not loop._launch_runner(candidate):
            return False
        candidate["local_recovery"]["target"] = Path(candidate["run_dir"]).name
        state.update(candidate)
        state.pop("wait_reason", None)
        state.pop("recover_from", None)
        loop.save_state(state)
        loop.log("第九层第二回合原盘面双帧通过，原控制器重新核实未提交的接回")
        return True
    except local._ERRORS:
        return False
