"""Continue verified five-floor clears, reviewing each result before launching the next."""

from __future__ import annotations

import argparse
import fcntl
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from scripts.ops import autoheal, daily_schedule, farm_landing, farm_occupied, managed_display, mirror_dawn_finish
from scripts.ops import mirror_loop as loop
from scripts.ops import mirror_recovery as recovery
from scripts.ops.daily_refill import due, game_day
from scripts.ops.inspect_screen import inspect_screen
from scripts.ops.mirror_credit import (
    allows_entrance_probe,
    check_full_boost_candidate,
    confirmed_push_clear,
    farm_debit_balance,
    farm_debit_candidate,
    push_clear_candidate,
)
from scripts.ops.mirror_final_result import reconcile
from scripts.ops.mirror_report import review_cycle
from scripts.ops.mirror_state import read_json, write_json
from scripts.ops.mirror_teams import PUSH_TEAM, farm_after  # noqa: E402
from scripts.ops.run_mirror_cycle import _emit

OPS = loop.ROOT / "logs" / "ops"

STARLIGHT_MARK = "1100 星芒"

HOLLOW_EARLY_FAIL_OUTCOMES = frozenset({"hopeless_forfeit_failed", "hollow_unverified"})

# Entry pages a starlight-denied 15F run can be parked on instead of the lobby.
# Only these (plus a dead display or a missing game) warrant one kill+relaunch.
ENTRY_RELAUNCH_SCENES = frozenset({"challenge_constraints", "title_screen", "no_display"})

_BLESSING_TITLE_MARKERS = ("星之恩惠", "西西弗")
_BLESSING_ACTION_MARKERS = ("选择全部恩惠", "全部强化")
_DUNGEON_SHOP_MARKERS = ("离开商店", "持有经费", "我的饰品", "进入下一层")


def _is_starlight_blessing_screen(screen: dict) -> bool:
    """Recognize the pre-entry Starlight Blessing page even when '双星商店' triggers scene='shop'."""
    if not isinstance(screen, dict) or screen.get("danger_flags"):
        return False
    texts = "".join(str(item.get("text") or "") for item in (screen.get("ocr_items") or ()))
    if not texts or any(marker in texts for marker in _DUNGEON_SHOP_MARKERS):
        return False
    return (
        any(marker in texts for marker in _BLESSING_TITLE_MARKERS)
        and any(marker in texts for marker in _BLESSING_ACTION_MARKERS)
    )


def _inspect_game() -> tuple[dict, int]:
    display = managed_display.active()
    if display is None:
        return {"scene": "unverified_display", "display_alive": False}, 2
    return inspect_screen(display=display, no_save=True)


def _farm_battle_ready(info: dict, screen: dict, stamp: int) -> bool:
    """Recover a dropped WAVE label without letting a full-frame TURN guess authorize input."""
    start = recovery.current_game_start()
    if info.get("material_popup"):
        from scripts.ops import farm_material

        display = managed_display.active()
        return bool(display and still_authorized(stamp) and farm_material.ready(info, screen, display)
                    and still_authorized(stamp) and recovery.current_game_start() == start)
    if "farm_stage" not in info and recovery.same_battle(info, screen, start):
        return True
    marker = info.get("last_wave_turn")
    display = managed_display.active()
    stopped = info.get("interrupted_at")
    # A fully matched, live seven-person board requires the original labelled
    # screenshot and game process. The short missing-HUD fallback remains separate.
    labelled = (info.get("farm_stage") or {}).get("kind") == "labelled_seven"
    if (not display or display != screen.get("display") or not still_authorized(stamp)
            or info.get("mode") != "farm_hard" or info.get("preset") != "value" or info.get("team") not in (1, 2)
            or info.get("last_scene") != "battle" or screen["scene"] != "battle"
            or (screen.get("wave_hint") is not None and "farm_stage" not in info)
            or not start or start > (info.get("started_at") or 0) or (info.get("modules_before") or 0) < 20
            or screen.get("floor_hint") not in (None, info["floor"])
            or type(stopped) not in (float, int) or (not labelled and not 0 <= time.time() - stopped <= 1800)
            or not isinstance(marker, (list, tuple)) or len(marker) != 3
            or not all(type(n) is int and n > 0 for n in marker) or marker[0] > marker[1]):
        return False
    # Reuse the runner's guarded two-frame check. The runner still has to
    # verify the live battle under its own lock, never inherit our probe.
    probe = dict(info)
    with tempfile.TemporaryDirectory(prefix="aalc-farm-hud-") as folder:
        if not recovery.verify_surviving_battle(probe, screen, Path(folder), display):
            return False
    return (probe.get("verified_hud") == [f"WAVE {marker[0]}/{marker[1]}", marker[2]]
            and still_authorized(stamp) and managed_display.active() == display
            and recovery.current_game_start() == start)


def _relaunch_to_lobby(games):
    """One kill+relaunch round when the run is stuck on an entry page, never clicks."""
    if games:
        # Closing all Wine/Gamescope helpers would also take down other games.
        if (len(games) != 1 or loop.wd.scan_procs() != ([], games) or not loop.game_in_loop_scope(games)
                or not managed_display.active() or not autoheal.close_game(_emit, expected=games[0])):
            return None
    _emit("停在入口页或未在大厅，重开游戏回大厅后再转困五")
    if not loop.wd.relaunch_game():
        return None
    runners, games = loop.wd.scan_procs()
    if runners or len(games) != 1 or not loop.game_in_loop_scope(games):
        return None
    screen, rc = _inspect_game()
    return screen if not rc and screen.get("scene") == "lobby" else None


def farm_profile_args(team: int, resume_args: list[str]) -> list[str]:
    """Only this machine's explicitly prepared first rotation can start the trial."""
    if team == 1 and "--recover-from" not in resume_args and (Path.home() / ".config/aalc/hollow-farm.enabled").is_file():
        return ["--hollow"]
    return []


def hollow_circuit_open(ops_dir: Path | None = None, *, today: str | None = None, limit: int = 2) -> bool:
    """Open circuit breaker after consecutive F1~F2 hollow failures on the same day."""
    root = ops_dir or OPS
    day = today or time.strftime("%Y%m%d")
    streak = 0
    for path in sorted(root.glob(f"farm_{day}_*/cycle_summary.json"), key=lambda p: p.parent.name, reverse=True):
        s = read_json(path)
        if not isinstance(s, dict) or s.get("team") != 1:
            continue
        if s.get("farm_profile") != "hollow" and s.get("formation_number") != 9:
            continue
        outcome = s.get("outcome")
        if outcome == "completed":
            break
        max_floor = s.get("max_floor")
        if type(max_floor) is int and max_floor >= 3:
            break
        if outcome in HOLLOW_EARLY_FAIL_OUTCOMES and (max_floor is None or (type(max_floor) is int and max_floor <= 2)):
            streak += 1
            if streak >= limit:
                return True
    return streak >= limit


def _effective_farm_profile_args(team: int, resume_args: list[str], *, ops_dir: Path | None = None) -> list[str]:
    args = farm_profile_args(team, resume_args)
    if args == ["--hollow"] and hollow_circuit_open(ops_dir or OPS):
        _emit("[HOLLOW_FALLBACK] 今日空洞试验 1~2 层连续失败，1 队回退全员常规编队")
        return []
    return args


def next_launch(s, *, run_dir=None):
    """A timeout, missing debit, or low module balance is not a clean farm completion."""
    if (
        s.get("mode") != "farm_hard"
        or s.get("team") not in (1, 2)
        or s.get("outcome") != "completed"
        or (s.get("max_floor") or 0) < 5
        or (s.get("modules_after") or 0) < 10
        or (s.get("modules_before") or 0) <= s["modules_after"]
    ):
        return None
    paid = s.get("starlight_after")
    if type(paid) is int:
        return ("endless_15f", PUSH_TEAM) if paid >= 1100 else ("farm_hard", 3 - s["team"])
    start, last = s.get("entry_starlight"), s.get("last_map_starlight")
    if isinstance(last, int) and last >= 1100:
        if not isinstance(start, int) or not start - 30 <= last <= start + 250:
            return None
        return "endless_15f", PUSH_TEAM
    # The map precedes the boss reward. A matching offer and 100% receipt
    # can warrant a 15F preflight, but only record_opening can approve full_3.
    if (run_dir is not None and type(start) is int and start + 250 >= 1100
            and check_full_boost_candidate(run_dir, s, recovery.current_game_start())):
        _emit("已核对开局、五层报价和领取回执，转十五层入口复核实际余额")
        return "endless_15f", PUSH_TEAM
    return "farm_hard", 3 - s["team"]


def still_authorized(stamp):
    return loop.STATE_PATH.stat().st_mtime_ns == stamp and loop.load_state().get("phase") == "PAUSED"


def recover_game_if_lost(stamp):
    if not still_authorized(stamp):
        return False
    runners, games = loop.wd.scan_procs()
    if runners:
        return False
    if games:
        return True
    if not loop._runner_slot_available():
        return False
    # No input into a different application, even if it took the previous display number.
    for _ in range(10):
        if managed_display.free_display():
            break
        time.sleep(0.5)
    else:
        return False
    if not still_authorized(stamp):
        return False
    _emit("游戏已退出，重新登录后核对存档")
    return loop.wd.relaunch_game() and still_authorized(stamp)


def free_lobby(stamp):
    if not still_authorized(stamp):
        return False
    d, rc = _inspect_game()
    return (
        not rc
        and d.get("scene") == "lobby"
        and not d["danger_flags"]
        and not d["processes"]["ops_runners"]
        and bool(d["processes"]["limbus"])
        and loop._runner_slot_available()
    )


def complete_daily_refills():
    if not due(game_day(), 3):
        return
    out = OPS / time.strftime("refill_%Y%m%d_%H%M%S")
    subprocess.run(
        [sys.executable, "-u", "scripts/ops/run_daily_once.py", "--refill-only", "--out-dir", str(out)],
        cwd=loop.ROOT,
        check=True,
        timeout=180,
    )


def _missing_display(display):
    return display in managed_display.DISPLAYS and not managed_display._socket(display).exists()


def _lost_farm(run_dir, child, stamp, display, now):
    """Only the parent's own stale farm, with neither the original display nor any game process."""
    try:
        args = child.args
        state = loop.load_state()
        if (not still_authorized(stamp) or state.get("phase") != "PAUSED"
                or any(state.get(k) for k in ("user_stop", "stop", "pause_requested", "stop_reason", "request_id", "dispatch_id"))
                or run_dir.parent != OPS or run_dir.is_symlink() or not run_dir.name.startswith("farm_")
                or args[2] != "scripts/ops/run_mirror_cycle.py" or args[args.index("--mode")+1] != "farm_hard"
                or args[args.index("--out-dir")+1] != str(run_dir) or child.poll() is not None
                or not _missing_display(display) or loop.wd.scan_procs() != ([child.pid], [])):
            return False
        report = read_json(run_dir / "cycle_summary.json")
        beat = read_json(run_dir / "last_progress.json")
        return (report.get("mode") == "farm_hard" and report.get("outcome") == "running"
                and report.get("modules_after") is None and beat.get("scene") == "battle"
                and 1 <= beat["floor"] <= 5 and 0 < beat["started_at"] <= beat["last_progress_at"] <= now - 90)
    except (OSError, TypeError, ValueError, AttributeError, IndexError, KeyError):
        return False


def _wait_farm_child(run_dir, child, stamp, display):
    """The inner window reacquisition loop can sleep past the outer cycle deadline."""
    missing = False
    while True:
        try:
            return child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            lost = _lost_farm(run_dir, child, stamp, display, time.time())
            if lost and missing:
                _emit(f"隔离游戏、窗口与战斗进度持续丢失，只结束失联的本局控制子进程 {run_dir.name}")
                child.terminate()
                return child.wait()
            missing = lost


def finished_child(run_dir, child):
    """Only repair an unfinished report after the specific child has actually exited."""
    display = managed_display.active() if type(getattr(child, "pid", None)) is int else None
    code = (_wait_farm_child(run_dir, child, loop.STATE_PATH.stat().st_mtime_ns, display)
            if display and loop.STATE_PATH.is_file() else child.wait())
    path = run_dir / "cycle_summary.json"
    summary = read_json(path)
    if summary.get("outcome") != "running" or child.poll() is None:
        return summary
    runners, games = loop.wd.scan_procs()
    if runners or games:
        return summary
    beat = read_json(run_dir / "last_progress.json")
    floor = beat.get("floor")
    if type(floor) is not int or not 1 <= floor <= 5 or not beat.get("last_progress_at"):
        return summary
    summary.update(
        outcome="game_lost",
        max_floor=floor,
        elapsed_sec=beat.get("elapsed_sec"),
        error_detail=f"游戏和控制进程均已退出，退出码 {code}",
    )
    write_json(path, summary)
    return summary


def _wait_for_daily(stamp):
    """Wait without holding either lock or sending any input to the game."""
    _emit("等待独立日常任务完成，再核对原定新局")
    while still_authorized(stamp) and daily_schedule.enabled():
        status = daily_schedule.DailyPlan().status()
        if status != "pending":
            return status == "complete"
        time.sleep(60)
    return False


def start_after_push(state, bundle):
    """Called under the coordinator lock only after a local review, before any remote dispatch."""
    if (state.get("phase") != "WAIT_RESOURCES" or not state.get("wait_reason")
            or state.get("ticket") != bundle.parent.name or not state.get("triage_digest")
            or any(state.get(k) for k in ("request_id", "dispatch_id", "accepted_at", "analyst_dispatched_at"))
            or bundle.with_name("review.json").exists()):
        return False
    source = Path(state.get("run_dir") or "").resolve()
    if source.parent != loop.LOOP_DIR or not source.name.startswith("run_"):
        return False
    summary = read_json(source / "cycle_summary.json")
    if summary.get("mode") != "endless_15f":
        return False
    game = recovery.current_game_start()
    if (not recovery.loss_candidate(recovery.recheck_exit_balance(source, summary))
            and not confirmed_push_clear(source, reconcile(source, summary, game), game)):
        return False
    local = read_json(bundle.with_name("local-review.json"))
    if local.get("source") == "postmortem":
        evidence = loop.review.battle_postmortem(source)
        if not evidence or any(local.get(k) != v for k, v in evidence.items()):
            return False
    if (loop._triage_digest(local, source.name) != state["triage_digest"]
            or not review_cycle(source, summary, reuse=True)):
        return False
    runners, games = loop.wd.scan_procs()
    if (runners or len(games) != 1 or not loop.game_in_loop_scope(games) or not loop._runner_slot_available()
            or (daily_schedule.enabled() and daily_schedule.DailyPlan().status() == "pending")):
        return False
    lobby, rc = _inspect_game()
    if rc or lobby.get("scene") != "lobby":
        return False
    try:
        recovery.check_screen(lobby)
    except recovery.RecoveryDenied:
        return False
    # The child verifies the empty entrance twice while owning the runner lock.
    # Pause first so it observes a stable stamp and no second timer can race it.
    display = managed_display.active()
    if not display:
        return False
    loop.save_state(dict(state, phase="PAUSED", paused_phase="WAIT_RESOURCES"))
    cmd = ["systemd-run", "--user", "--collect", "--quiet", "--unit=aalc-mirror-review-farm",
           f"--working-directory={loop.ROOT}", f"--setenv=AALC_ISOLATED_DISPLAY={display}",
           str(loop.wd.PY), "-u", "-m", "scripts.ops.farm_chain", "--after", str(source)]
    try:
        proc = loop._run(cmd, timeout=30)
    except subprocess.TimeoutExpired:
        loop.log("五层交接启动结果不明，保留暂停状态，避免重复启动")
        return True
    if proc.returncode:
        loop.save_state(state)
        loop.log("五层交接启动失败，保留本轮复盘")
        return False
    loop.log(f"已完成本机复盘，交给五层轮换核实局后入口 {source.name}")
    return True


def _latest_farm_team() -> int:
    """Alternate the team of the newest farm summary; fall back to team 1."""
    for path in sorted(OPS.glob("farm_*/cycle_summary.json"), key=lambda p: p.parent.name, reverse=True):
        team = read_json(path).get("team")
        return 3 - team if team in (1, 2) else 1
    return 1


def _lost_source(state, summary, display):
    """After a failed relogin, re-enter the existing review chain, never a fresh rotation."""
    from module.expert.battle_evidence import valid_marker
    from scripts.ops import mirror_input_guard, mirror_repair

    if state.get("phase") != "PAUSED":
        return None
    if (state.get("paused_phase") != "WAIT_RESOURCES" or not str(state.get("wait_reason")).startswith("星芒不足转困五")
            or any(state.get(k) for k in ("user_stop", "stop", "pause_requested", "stop_reason", "request_id",
                                           "accepted_at", "dispatch_id", "analyst_dispatched_at"))):
        raise recovery.RecoveryDenied("不属于自动星芒轮换")
    latest = max(OPS.glob("farm_*/cycle_summary.json"), key=lambda p: p.parent.name, default=None)
    if latest is None:
        return None
    saved = read_json(latest)
    if not saved.get("outcome") or saved["outcome"] == "running":
        raise recovery.RecoveryDenied("上一局记录不完整")
    if saved["outcome"] != "game_lost":
        return None
    source = latest.parent
    review = read_json(source / "cycle_review.json")
    if (mirror_repair._files(source, False)[-1:] != [source] or latest.is_symlink()
            or loop.latest_summary(state) != summary or review.get("run") != source.name
            or any(review.get(k) != saved[k] for k in ("outcome", "mode", "team", "max_floor"))
            or saved.get("modules_after") is not None or saved.get("starlight_after") is not None
            or daily_schedule.DailyPlan().status() != "complete"):
        raise recovery.RecoveryDenied("未核实最新中断局、日常或领取状态")
    info = recovery.checkpoint(source, "farm_hard", saved["team"], "value")
    runners, games = loop.wd.scan_procs()
    game = recovery.current_game_start()
    if (info["source"] != source.name or info["last_scene"] != "battle"
            or not valid_marker(info.get("last_wave_turn")) or info["modules_before"] < 20
            or type(info["entry_starlight"]) is not int or info.get("repair")
            or not game or not 0 < state["run_started_at"] < info["started_at"] <= info["last_progress_at"] < game
            or game_day(datetime.fromtimestamp(info["started_at"], timezone.utc)) != game_day()
            or runners or len(games) != 1 or not loop.game_in_loop_scope(games) or not loop._runner_slot_available()
            or not mirror_input_guard.idle(display) or read_json(latest) != saved):
        raise recovery.RecoveryDenied("原局或隔离窗口未核实")
    return source


def start_for_starlight(state, summary):
    """Divert a starlight-denied 15F run to the five-floor farm instead of stalling."""
    if (summary.get("mode") != "endless_15f" or summary.get("outcome") != "recovery_denied"
            or STARLIGHT_MARK not in str(summary.get("error_detail") or "")):
        return False
    runners, games = loop.wd.scan_procs()
    if (runners or not loop._runner_slot_available()
            or (daily_schedule.enabled() and daily_schedule.DailyPlan().status() == "pending")):
        return False
    lobby, rc = _inspect_game()
    scene = lobby.get("scene")
    if rc or scene != "lobby":
        # A starlight denial parks the game on the new-run blessing page, not
        # the lobby. Only entry pages or a missing game earn one relaunch.
        if games and (
            len(games) != 1
            or not loop.game_in_loop_scope(games)
            or not (scene in ENTRY_RELAUNCH_SCENES or _is_starlight_blessing_screen(lobby))
        ):
            return False
        fresh = _relaunch_to_lobby(games)
        if fresh is None:
            return False
        lobby = fresh
    try:
        recovery.check_screen(lobby)
    except recovery.RecoveryDenied:
        return False
    team = _latest_farm_team()
    run_dir = OPS / time.strftime("farm_%Y%m%d_%H%M%S")
    display = managed_display.active()
    if not display:
        return False
    try:
        lost = _lost_source(state, summary, display)
    except (recovery.RecoveryDenied, KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        loop.log(f"困五接续未通过，保留现场 {exc}")
        return False
    loop.save_state(dict(state, phase="PAUSED", paused_phase="WAIT_RESOURCES",
                         wait_reason=f"星芒不足转困五: {summary.get('error_detail')}"[:200]))
    farm = shlex.join([str(loop.wd.PY), "-u", str(loop.wd.RUNNER_SCRIPT),
                       "--mode", "farm_hard", "--team", str(team), "--starlight-preset", "value",
                       # Managed rotations always use the two dedicated full formations.
                       "--min-modules", "20", "--max-minutes", "120", "--out-dir", str(run_dir)])
    # The chain reviews each finished farm and launches the next rotation or the 15F push.
    review = [str(loop.wd.PY), "-u", "-m", "scripts.ops.farm_chain", "--after", str(lost or run_dir)]
    chain = shlex.join(review)
    log_path = shlex.quote(str(run_dir) + ".log")
    cmd = ["systemd-run", "--user", "--collect", "--quiet", "--unit=aalc-mirror-review-farm",
           f"--working-directory={loop.ROOT}", f"--setenv=AALC_ISOLATED_DISPLAY={display}"]
    cmd += review if lost else ["/bin/sh", "-c", f"{farm} > {log_path} 2>&1; exec {chain} >> {log_path} 2>&1"]
    try:
        proc = loop._run(cmd, timeout=30)
    except subprocess.TimeoutExpired:
        # The unit may already own the game. Keep PAUSED so no second launch can race it.
        loop.log("转困五启动结果不明，保留暂停状态，避免重复启动")
        return True
    if proc.returncode:
        loop.save_state(state)
        loop.log("转困五启动失败，恢复原状态")
        return False
    loop.log(f"困五重登，交由原链复核 {lost.name}" if lost else f"星芒不足，转困五刷取 {run_dir.name} 队伍 {team}")
    return True


def _return_to_push(summary, stamp, *, verified_by_child=False, clear_balance=None, debit_balance=None,
                    settled_balance=None):
    """A separate, locked check for an already empty entrance. Never resume a save here."""
    after_clear = clear_balance is not None
    if settled_balance is not None and (
            not verified_by_child or not isinstance(summary, recovery._SettledLoss)
            or after_clear or debit_balance is not None or type(settled_balance) is not int or settled_balance < 1100):
        return 0
    if after_clear and (not verified_by_child or type(clear_balance) is not int or clear_balance < 1100
                        or not push_clear_candidate(summary)):
        return 0
    if debit_balance is not None:
        if (after_clear or not verified_by_child or type(debit_balance) is not int or debit_balance < 1100
                or not allows_entrance_probe(summary, debit_balance)):
            return 0
    elif summary.get("mode") != "endless_15f" or not (after_clear or recovery.loss_candidate(summary)):
        return 0
    if not still_authorized(stamp) or not loop._runner_slot_available():
        return 0
    runners, games = loop.wd.scan_procs()
    if runners or len(games) != 1 or not loop.game_in_loop_scope(games):
        return 0
    # A child receipt already has two agreeing frames. Only check freshness
    # after that handoff. An interrupted probe needs both reads here.
    for _ in range(1 if verified_by_child else 2):
        screen, rc = _inspect_game()
        if rc:
            return 0
        try:
            balance = recovery.check_empty_entrance(summary, screen, after_clear=after_clear,
                                                    debit_balance=debit_balance)
        except recovery.RecoveryDenied:
            return 0
        if balance != (settled_balance or debit_balance or clear_balance or summary["entry_starlight"]):
            return 0
    if (not still_authorized(stamp) or loop.wd.scan_procs() != ([], games)
            or (daily_schedule.enabled() and daily_schedule.DailyPlan().status() == "pending")):
        return 0
    _emit(f"已核实空入口与当前 {balance} 星芒，交还十五层重新核对模块和加护")
    return loop.proceed()


def _repair_failed_assignment(source, stamp):
    """Do not touch a player owned by another runner or a different pause."""
    from scripts.ops import mirror_repair

    runners,games=loop.wd.scan_procs()
    display=managed_display.active()
    if (runners or len(games)!=1 or not display or not managed_display.enabled()
            or not still_authorized(stamp) or not loop._runner_slot_available()):
        return False
    game=recovery.current_game_start()

    def ours():
        return (still_authorized(stamp) and loop.load_state().get("paused_phase")=="WAIT_RESOURCES"
                and loop.wd.scan_procs()==([],games) and managed_display.matches(display)
                and loop.game_in_loop_scope(games) and game and game==recovery.current_game_start()
                and daily_schedule.enabled() and daily_schedule.DailyPlan().status()=="complete")

    def stable():
        return ours() and mirror_repair.same_idle_board(source,display) and ours()

    def close():
        return ours() and autoheal.close_game(_emit,expected=games[0])

    with daily_schedule.LOOP.open("a") as gate,daily_schedule.RUNNER.open("a") as lock:
        try:
            for handle in (gate,lock):
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if not mirror_repair.reserve_restart(source,stable,close):
            return False
        _emit("同一木偶选牌连续无进展，仅重登隔离游戏一次，重新核对原存档")
        return (still_authorized(stamp) and not loop.wd.scan_procs()[0]
                and loop.wd.relaunch_game() and still_authorized(stamp))


def follow(run_dir, stamp):
    while True:
        original = read_json(run_dir / "cycle_summary.json")
        summary = recovery.recheck_exit_balance(run_dir, original)
        controls = recovery.unassigned_hollow_stop(summary)
        frozen = recovery.frozen_hollow_stop(summary)
        if summary.get("outcome") == "stopped_low_modules":
            from scripts.ops import stamina_stockpile

            sw = stamina_stockpile.enter_stockpile_from_low_modules(
                modules=summary.get("modules_before"),
                stamina_text=summary.get("stamina_after") or summary.get("stamina_before"),
                reason="farm_chain:stopped_low_modules",
                update_loop_state=True,
            )
            if sw.get("switched"):
                _emit(f"[STOCKPILE_SWITCH] {sw['wait_reason']}")
                return 0
        extension_stop = mirror_dawn_finish.stopped(summary)
        if ((summary.get("outcome") in {"stopped_low_modules", "lobby_ocr_failed", "recovery_denied"} and not extension_stop
             and not farm_landing.candidate(summary))
                or (summary.get("outcome") == "hollow_unverified" and not (controls or frozen))):
            _emit(f"保留现场 {run_dir.name} {summary.get('outcome')} {summary.get('error_detail') or ''}")
            return 0
        if summary.get("mode") == "endless_15f" and summary.get("outcome") == "stuck_repeated_battle":
            summary = reconcile(run_dir, summary, recovery.current_game_start())
        after_clear = (push_clear_candidate(summary)
                       and confirmed_push_clear(run_dir, summary, recovery.current_game_start()))
        after_push = summary.get("mode") == "endless_15f" and (after_clear or recovery.loss_candidate(summary))
        if after_push:
            state = loop.load_state()
            if (state.get("phase") != "PAUSED" or state.get("paused_phase") != "WAIT_RESOURCES"
                    or state.get("run_dir") != str(run_dir) or not still_authorized(stamp)):
                _emit("十五层交接状态已变化，保留现场")
                return 0
        if ((summary.get("mode") != "farm_hard" and not after_push)
                or not (report := review_cycle(run_dir, original, reuse=True))):
            raise RuntimeError(f"未确认本局已结束，保留现场 {run_dir.name}")
        _emit(f"{run_dir.name} {report['review']}")
        plan = next_launch(summary, run_dir=run_dir)
        resume_args = []
        debit_balance = None
        if (plan and plan[0] == "farm_hard" and summary.get("outcome") == "completed"
                and summary.get("starlight_after") is None):
            from scripts.ops.mirror_animated_balance import estimate

            debit_balance = estimate(run_dir, summary, recovery.current_game_start())
            if debit_balance is not None:
                _emit("星芒仍在计数，先核实空入口和实际余额，不预记收益")
                resume_args = ["--check-after-debit", str(run_dir)]
        if farm_debit_candidate(summary):
            debit_balance = farm_debit_balance(run_dir, summary, recovery.current_game_start())
            if debit_balance is None:
                _emit("五层回执缺失且扣款证据不完整，保留现场")
                return 0
            plan = ("farm_hard", farm_after(summary["team"]))
            resume_args = ["--check-after-debit", str(run_dir)]
        if after_clear or recovery.loss_candidate(summary):
            # The next child holds the controller lock and checks the actual
            # entrance twice before initiating a different team.
            plan = ("farm_hard", farm_after(summary["team"]))
            resume_args = ["--check-after-clear" if after_clear else "--check-after-loss", str(run_dir)]
        if (extension_stop or controls or frozen or farm_landing.candidate(summary) or summary.get("outcome") == farm_occupied.STOP
                or summary.get("outcome") in recovery.INTERRUPTED or recovery.skipped_skill_quote(summary)):
            try:
                info = farm_occupied.checkpoint(run_dir, "farm_hard", summary.get("team"), "value")
            except recovery.RecoveryDenied as exc:
                if (summary.get("outcome") != "stuck_battle_timeout" or summary.get("max_floor") != 3
                        or not _repair_failed_assignment(run_dir,stamp)):
                    _emit(f"续局停止 {exc}")
                    return 0
                try:
                    info = recovery.checkpoint(run_dir,"farm_hard",summary["team"],"value")
                except recovery.RecoveryDenied as denied:
                    _emit(f"重登后无法核实存档 {denied}")
                    return 0
            plan = ("farm_hard", info["team"])
            resume_args = ["--recover-from", str(run_dir)]
            if not (controls or frozen or info.get("occupied") or info.get("repair") or info.get("farm_quote_hashes")
                    or info.get("farm_stage") or info.get("material_popup")) and not recover_game_if_lost(stamp):
                _emit("已暂停、游戏未就绪或已有其他控制程序")
                return 0
        # A verified loss also leads to a new run. Never convert stamina
        # separately while a prior day's EXP or Thread debit needs reconciling.
        fresh = "--recover-from" not in resume_args
        if (not fresh and summary.get("outcome") == "timeout" and daily_schedule.enabled()
                and daily_schedule.DailyPlan().status() == "pending"
                and daily_schedule.rollover_farm(loop.load_state(), recovery.current_game_start(), game_day(), time.time()) == run_dir):
            if not _wait_for_daily(stamp) or read_json(run_dir/"cycle_summary.json") != original:
                _emit("换日后未核实日常完成或原存档，保留现场")
                return 0
        with (loop.LOOP_DIR / "loop.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (fresh and not plan and summary.get("outcome") == "exception:cannotOperateGameError"
                    and summary.get("max_floor") == 0 and still_authorized(stamp)):
                from scripts.ops import mirror_reset_receipt as reset

                if summary.get("error_detail") == reset.MISSING:
                    try:
                        stars, modules = reset.return_to_farm(run_dir, original, stamp)
                    except (recovery.RecoveryDenied, OSError, TypeError, ValueError, KeyError, IndexError) as exc:
                        _emit(f"旧奖励不再领取，保留现场：{exc}")
                        return 0
                    _emit(f"周刷新旧奖励已核实，剩余 {modules} 模块、{stars} 星芒，不重领")
                    # The interrupted farm ended on the other team. This
                    # preflight collected a reward but never opened a run.
                    plan = ("farm_hard", original["team"])
            if not fresh and info.get("repair"):
                # The exclusive runner verifies both live frames and the single-use reservation.
                if (not still_authorized(stamp) or not loop._runner_slot_available() or loop.wd.scan_procs()[0]
                        or recovery.current_game_start() != info["repair"]["game"]
                        or not managed_display.active() or daily_schedule.DailyPlan().status() != "complete"):
                    _emit("修复接回的控制权、游戏或日常状态发生变化")
                    return 0
            elif not fresh and info.get("occupied"):
                # Only the runner may open the occupied node. Never navigate from a different page.
                if (not still_authorized(stamp) or not loop._runner_slot_available() or loop.wd.scan_procs()[0]
                        or not managed_display.active() or recovery.current_game_start() != info["occupied"]["game"]
                        or daily_schedule.DailyPlan().status() != "complete"):
                    _emit("原节点已变化，保留现场")
                    return 0
            elif controls:
                # No lobby, inputs or relaunch. The locked child must match
                # two fresh frames to the original unassigned battle.
                game = recovery.current_game_start()
                if (not game or game > info["started_at"] or not info.get("hollow_controls")
                        or not still_authorized(stamp) or not loop._runner_slot_available()
                        or loop.wd.scan_procs()[0]):
                    _emit("原游戏或控制权已变化，保留九队现场")
                    return 0
            elif frozen:
                game = recovery.current_game_start()
                if (not game or not info.get("hollow_restart") or game <= info["interrupted_at"]
                        or daily_schedule.DailyPlan().status() != "complete" or not still_authorized(stamp)
                        or not loop._runner_slot_available() or loop.wd.scan_procs()[0]):
                    _emit("九队选牌无反馈，仅允许重登后核对原局")
                    return 0
                # The locked child rechecks the lobby or reconciles the matched menu and both lobby frames.
                live, rc = _inspect_game()
                try:
                    recovery.check_screen(live)
                    if live["scene"] != "lobby":
                        recovery.check_save(dict(info, landing_game=game), live, dialog=False)
                except recovery.RecoveryDenied:
                    _emit("未确认空闲大厅或九队原局入口")
                    return 0
                if rc:
                    return 0
            elif "--recover-from" in resume_args and info.get("farm_quote_hashes"):
                # Never relaunch, visit the lobby or dismiss a dialog in the coordinator.
                # The exclusive child compares the saved quote and two live frames.
                if (not still_authorized(stamp) or not loop._runner_slot_available() or loop.wd.scan_procs()[0]
                        or not recovery.farm_quote_current(run_dir, info)):
                    _emit("困五技能报价中断后原局或控制权变化，保留现场")
                    return 0
            elif not fresh and (info.get("farm_stage") or info.get("material_popup")):
                # A late marker belongs only to the surviving battle. Never navigate
                # from the lobby or relaunch the game to reproduce it.
                if (not still_authorized(stamp) or not loop._runner_slot_available() or loop.wd.scan_procs()[0]
                        or daily_schedule.DailyPlan().status() != "complete"):
                    _emit("困五战斗的控制权或日常状态已变化，保留现场")
                    return 0
                screen, rc = _inspect_game()
                if rc or not _farm_battle_ready(info, screen, stamp):
                    _emit("困五战斗未核实相同波次和牌盘，保留现场")
                    return 0
            elif free_lobby(stamp):
                # A fresh run reconciles interrupted EXP/Thread charges before
                # converting stamina. A separate top-up would hide that debit.
                if not (fresh and daily_schedule.enabled() and daily_schedule.DailyPlan().status() == "pending"):
                    complete_daily_refills()
            elif after_push:
                return _return_to_push(summary, stamp)
            elif summary.get("outcome") in recovery.INTERRUPTED and still_authorized(stamp) and loop._runner_slot_available():
                screen, rc = _inspect_game()
                try:
                    if not rc and info.get("floor") == 5 and info.get("team") == 2:
                        from scripts.ops.mirror_dusk import landing

                        screen = landing(run_dir, info, screen, managed_display.active())
                    ready = not rc and (recovery.pending_event_ready(info, managed_display.required(), initial=screen)
                                        if info.get("event_stop") else
                                        recovery.pending_farm_extension(run_dir, info, screen)
                                        or _farm_battle_ready(info, screen, stamp))
                except recovery.RecoveryDenied:
                    ready = False
                if not ready:
                    _emit("无法核对原战斗、事件或五层提示，保留现场")
                    return 0
            else:
                _emit("调度状态已变或未回空闲大厅，保留现场")
                return 0
            if not plan or not still_authorized(stamp):
                _emit("未满足下一轮启动条件，停止刷取")
                return 0
            mode, team = plan
            if mode == "endless_15f":
                return loop.proceed()
            source = run_dir
            run_dir = OPS / time.strftime("farm_%Y%m%d_%H%M%S")
            run_dir.mkdir(exist_ok=False)
            label = "原局恢复" if "--recover-from" in resume_args else "局后核验入口" if resume_args else "新局"
            _emit(f"{label} {run_dir.name} 队伍 {team}")
            with run_dir.with_suffix(".log").open("x") as log:
                runner = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "scripts/ops/run_mirror_cycle.py",
                        "--farm-gate-fd",
                        str(lock.fileno()),
                        "--mode",
                        mode,
                        "--team",
                        str(team),
                        "--starlight-preset",
                        "value",
                        # A saved recovery selects its original profile from its receipt.
                        *resume_args,
                        "--min-modules",
                        "20",
                        "--max-minutes",
                        "120",
                        "--out-dir",
                        str(run_dir),
                    ],
                    # Keep the daily timer outside the startup gap. The child
                    # drops this copy once it owns the normal runner lock.
                    pass_fds=(lock.fileno(),),
                    cwd=loop.ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        s = finished_child(run_dir, runner)
        if (after_push or debit_balance is not None) and not s:
            ready = read_json(run_dir / "push_ready.json")
            settled = isinstance(summary, recovery._SettledLoss)
            expected = ready.get("balance") if after_clear or settled else (debit_balance or summary["entry_starlight"])
            if (runner.returncode != 0 or type(expected) is not int or expected < 1100
                    or ready != {"source": source.name, "balance": expected}
                    or (run_dir / "last_progress.json").exists()):
                _emit("未核实局后的入口交接，保留现场")
                return 0
            with (loop.LOOP_DIR / "loop.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if after_clear:
                    return _return_to_push(summary, stamp, verified_by_child=True, clear_balance=expected)
                if settled:
                    return _return_to_push(summary, stamp, verified_by_child=True, settled_balance=expected)
                if debit_balance is not None:
                    return _return_to_push(summary, stamp, verified_by_child=True, debit_balance=expected)
                return _return_to_push(summary, stamp, verified_by_child=True)
        if s.get("outcome") == "daily_pending":
            if (not fresh or s.get("mode") != mode or s.get("team") != team
                    or (run_dir / "last_progress.json").exists() or not _wait_for_daily(stamp)):
                _emit("无法复核日常让行前的新局计划，保留现场")
                return 0
            # Reuse the actual clear. A preflight costs no modules and
            # must not count as a failed attempt or rotate teams again.
            run_dir = source
            continue
        if s.get("outcome") and s["outcome"] != "running":
            with (loop.ROOT / ".agents/mirror_marathon_log.md").open("a") as out:
                out.write(
                    f"\n- {time.strftime('%Y-%m-%d %H:%M')} {run_dir.name} 困难镜牢，队伍 {team}，"
                    f"{s['outcome']}，最高 {s.get('max_floor')} 层，模块 {s.get('modules_before')} → "
                    f"{s.get('modules_after')}，末次地图星芒 {s.get('last_map_starlight')}。\n"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after", type=Path, required=True, help="Farm or push directory to review")
    parser.add_argument("--wait-pid", type=int, help="Wait for the previous supervisor to release control")
    args = parser.parse_args()
    run_dir = args.after.resolve()
    if not ((run_dir.parent == OPS and run_dir.name.startswith("farm_"))
            or (run_dir.parent == loop.LOOP_DIR and run_dir.name.startswith("run_")
                and read_json(run_dir / "cycle_summary.json").get("mode") == "endless_15f")):
        parser.error("--after must be a farm or push directory under logs/ops")
    stamp = loop.STATE_PATH.stat().st_mtime_ns
    if args.wait_pid:
        owner = psutil.Process(args.wait_pid)
        _emit(f"等待 {run_dir.name} 退出，局后复盘并检查今日换体")
        owner.wait()
    return follow(run_dir, stamp)


if __name__ == "__main__":
    sys.exit(main())
