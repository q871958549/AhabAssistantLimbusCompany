"""Iterative Marathon Mirror Dungeon cycle runner with Lobby module gate & telemetry."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module.expert.battle_telemetry import iter_battles  # noqa: E402
from module.expert.hollow_farm import FORMATION_NUMBER, HOLLOW, is_trial, order_for  # noqa: E402
from module.expert.last_stand import HopelessSettle  # noqa: E402
from module.expert.progress_watchdog import (  # noqa: E402
    BATTLE_HARD_LIMIT_SEC,
    BattleDeadlineReached,
    BattleTimeBudget,
    ProgressHeartbeat,
    build_handoff_packet,
    write_handoff_packet,
)
from module.perception.lobby import parse_stamina_ratio  # noqa: E402
from module.perception.mirror_gate import MirrorMaintenanceError  # noqa: E402
from scripts.ops import farm_occupied as occupied  # noqa: E402
from scripts.ops import managed_display, mirror_decisions, mirror_repair, mirror_teams, mirror_victory  # noqa: E402
from scripts.ops import mirror_charge_status as charge_status  # noqa: E402
from scripts.ops import mirror_final_result as final_result  # noqa: E402
from scripts.ops import mirror_recovery as recovery  # noqa: E402
from scripts.ops.mirror_credit import capture_offer, confirmed_push_clear, farm_debit_balance  # noqa: E402
from scripts.ops.mirror_report import capture_delayed_total, capture_receipt, review_cycle  # noqa: E402
from scripts.ops.mirror_state import read_json, write_json  # noqa: E402

_STARLIGHT_BONUS_COSTS = (10, 10, 20, 20, 30, 30, 40, 40, 50, 60)
_STARLIGHT_PRESETS: dict[str, list[int]] = {
    "none": [0] * 10,
    "value": [1, 0, 1, 0, 0, 0, 0, 0, 0, 0],  # 30: 起始之星 + 星际旅行
    "balanced": [1, 0, 1, 1, 0, 0, 0, 0, 0, 0],  # 50: 起始之星 + 星际旅行 + 倾落的流星雨
    "full_1": [1] * 10,  # 310
    "full_2": [2] * 10,  # 620
    "full_3": [3] * 10,  # 930
}

_RUNTIME: dict[str, Any] = {}


class RepeatedBattleStall(Exception):
    """Return the current dungeon to the coordinator without abandoning it."""


class _CycleTimeout(Exception):
    """The whole run ran out of time, independent of a single battle's deadline."""


class _DisplayLostError(BaseException):
    """Escape broad perception fallbacks before they send input to an unverified display."""


class _CycleCapture:
    """Bound frame loss across callers. A live X socket does not prove the game is drawing."""

    def __init__(self, auto: Any, socket_path: Path) -> None:
        self.auto = auto
        self.capture = auto.take_screenshot
        self.path = socket_path
        self.socket = self._identity()
        self.absent = 0
        self.empty_since: float | None = None
        self.failure = ""

    def _identity(self) -> tuple[int, int] | None:
        try:
            info = self.path.stat()
            return info.st_dev, info.st_ino
        except OSError:
            return None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.auto.check_stop()
        if self.failure:
            raise _DisplayLostError(self.failure)
        owner = self._identity()
        shot = None
        if owner is not None and owner == self.socket:
            from module.my_error.my_error import withOutGameWinError

            try:
                shot = self.capture(*args, **kwargs)
            except withOutGameWinError as exc:
                self.failure = f"isolated capture unavailable: {exc}"
            owner = self._identity()
        if owner is not None and owner == self.socket and shot is not None:
            self.absent = 0
            self.empty_since = None
            return shot

        # Some callers immediately request another frame. Preserve the miss,
        # discard any previous confirmation and wait through the stop-aware gate.
        self.auto.screenshot = None
        self.auto.invalidate_screenshot_cache()
        self.auto.check_stop()
        now = time.monotonic()
        if self.empty_since is None:
            self.empty_since = now
        self.absent = self.absent + 1 if owner is None else 0
        if owner is not None and owner != self.socket:
            self.failure = f"isolated display {self.path.name} changed during capture"
        elif self.absent >= 3 or (self.absent and now - self.empty_since >= 30):
            self.failure = f"isolated display {self.path.name} vanished"
        elif now - self.empty_since >= 60:
            # Match the automation capture exception timeout for repeated None.
            self.failure = f"isolated display {self.path.name} produced no usable frame for 60s"
        if self.failure:
            raise _DisplayLostError(self.failure)
        self.auto.sleep(.4)
        return None


def repeated_stall(events: list[dict[str, Any]]) -> bool:
    """A floor change or an intervening successful battle clears the streak."""
    if len(events) < 2:
        return False
    previous, latest = events[-2:]
    return (
        previous["floor"] == latest["floor"]
        and previous["stalled"] is True
        and latest["stalled"] is True
    )


def watch_battles(mirror: Any, events: list[dict[str, Any]], *, on_record=None, retry_remaining=None,
                  resumed_node=None, resume_fish=False) -> None:
    """Count one dispatch including any fallback as a single battle."""
    from scripts.ops.mirror_endurance import BossMapClock, active_boss_node, link_boss_time, same_event_return
    from tasks.mirror.hollow_farm import TrialStopped

    fight = mirror._fight
    interrupted_fight = None
    unfinished_boss = None

    def watched_fight():
        nonlocal interrupted_fight, unfinished_boss
        settlement_pending = getattr(mirror, "_request_forfeit_settle", False)
        before = mirror.battle_total_time
        before_seq = mirror.progress_heartbeat.progress_seq
        dispatch_start = time.time()
        budget = BattleTimeBudget(dispatch_start)
        if not events and retry_remaining is not None:
            if resume_fish:
                budget.damage_fallback["resume_fish"] = True
            budget.started -= BATTLE_HARD_LIMIT_SEC - retry_remaining
        # Only this runner owns the same-floor streak. A legacy cross-floor
        # counter must not request settlement before the fallback is assessed.
        if hasattr(mirror, "_consecutive_battle_stalls"):
            mirror._consecutive_battle_stalls = 0
        mirror._battle_budget = budget
        heartbeat = mirror.progress_heartbeat
        # A fresh decision ledger contains no copy of a boss node entered
        # in the prior runner. Keep that identity only on an unbroken chain.
        reentry = isinstance(resumed_node, BossMapClock)
        restored = resumed_node if not reentry and ((not events and retry_remaining is not None) or unfinished_boss) else None
        node = active_boss_node(mirror, restored)
        from_map = False
        if reentry and node is None and retry_remaining is None and (not events or unfinished_boss):
            node = resumed_node.node(mirror, first=not events)
            from_map = node is not None
        if unfinished_boss:
            prior, ended, seq, old = unfinished_boss
            unfinished_boss = None
            if same_event_return(heartbeat, seq, old, node):
                link_boss_time(budget, prior, ended, heartbeat, seq, node)
            elif node is restored or from_map:
                node = None
        if interrupted_fight:
            floor, seq, previous = interrupted_fight
            interrupted_fight = None
            # Only the immediately following battle dispatch can inherit the
            # unanswered retry. Never bridge a map, event or floor transition.
            latest = heartbeat.transitions[-1] if getattr(heartbeat, "transitions", None) else {}
            if (mirror.floor == floor and latest.get("floor") == floor == heartbeat.floor
                    and latest.get("scene") in ("battle", "extreme_battle")
                    and heartbeat.scene in ("battle", "extreme_battle") and before_seq in (seq, seq + 1)):
                budget.inherit_retry(previous)
        heartbeat.battle_budget = budget
        dispatch_error = None
        interrupted = False
        try:
            result = fight()
        except HopelessSettle as exc:
            # Keep all prior turns in the local review. A requested exit is
            # neither a defeat nor a successful claim.
            mirror.battle_total_time += max(0., time.time() - dispatch_start)
            dispatch_error = exc
        except (_CycleTimeout, TrialStopped) as exc:
            # Mirror credits elapsed time before its post-fight map check. Only
            # an unfinished dispatch needs to be added to the running total.
            dispatch_error = exc
            if mirror.battle_total_time == before:
                mirror.battle_total_time += max(0.0, time.time() - dispatch_start)
                interrupted = not budget.exit_scene
        except BattleDeadlineReached:
            budget.expired = True
            mirror.battle_total_time += time.time() - dispatch_start
            mirror._save_forensic_screenshot()
            result = None
        finally:
            mirror._battle_budget = None
            heartbeat.battle_budget = None
        elapsed = mirror.battle_total_time - before
        final_result.check_exit(mirror, budget, blocked=bool(interrupted or dispatch_error or settlement_pending))
        updates = mirror.progress_heartbeat.progress_seq - before_seq
        flagged = bool(getattr(mirror, "_last_battle_stalled", False))
        confirmed = bool(budget.exit_scene) and not budget.expired
        recovered = flagged and confirmed
        if recovered:
            mirror._last_battle_stalled = False
            if hasattr(mirror, "_consecutive_battle_stalls"):
                mirror._consecutive_battle_stalls = 0
        stopping = isinstance(dispatch_error, HopelessSettle)
        stalled = not stopping and (budget.expired or (not interrupted and not confirmed and (flagged or (elapsed >= 1200 and updates == 0))))
        # A double-checked defeat is terminal, not a failed progress probe.
        # Preserve the controller's decision without arming settlement ourselves.
        defeat = (budget.defeat_confirmed and not settlement_pending and not budget.expired
                  and not budget.exit_scene and dispatch_error is None and getattr(mirror, "settle_on_hopeless", False)
                  and getattr(mirror, "_request_forfeit_settle", False))
        if defeat:
            stalled = False
        if stalled and not budget.expired and not interrupted:
            interrupted_fight = (mirror.floor, heartbeat.progress_seq, budget)
        trial = getattr(mirror, "farm_strategy", None)
        opening = trial.opening_for(budget) if trial else None
        interruption = "hollow_unverified" if isinstance(dispatch_error, TrialStopped) else "cycle_timeout"
        ended = time.time()
        if (node is resumed_node or from_map) and events and not budget.after_battle_event:
            node = None
        if node and not (stalled or confirmed or defeat or dispatch_error or settlement_pending):
            unfinished_boss = budget, ended, heartbeat.progress_seq, node
        events.append({
            "floor": int(mirror.floor or 0),
            "elapsed_sec": round(elapsed, 2),
            **({"farm_opening": opening} if opening else {}),
            **({"clash_observations": budget.clash_observations} if budget.clash_observations else {}),
            "progress_updates": updates,
            **budget.evidence(ended),
            "recent_wave_turns": budget.recent_markers,
            "wave_resyncs": budget.resyncs,
            "deadline_reached": budget.expired,
            "exit_scene": budget.exit_scene,
            "fallback_recovered": recovered,
            **({"outcome": "defeat"} if defeat else {}),
            **({"loss_requested": True} if stopping else {}),
            "stalled": stalled,
            **({"interrupted_by": interruption} if interrupted else {}),
        })
        if on_record is not None:
            try:
                on_record()
            except (OSError, TypeError, ValueError) as exc:
                logging.warning("未能保存换版前战斗记录，继续保留内存战报 %s", exc)
        if dispatch_error is not None:
            raise dispatch_error
        if repeated_stall(events):
            raise RepeatedBattleStall(f"floor={mirror.floor} consecutive_stalls=2")
        if budget.expired:
            raise BattleDeadlineReached(f"floor={mirror.floor} marker={budget.last_marker} advances={budget.advances}")
        return result

    mirror._fight = watched_fight


def _emit(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def _spawn_postmortem(out_dir: Path) -> None:
    """Spawn detached local postmortem coach without blocking or failing the runner."""
    try:
        log_path = out_dir / "postmortem.log"
        cmd = [sys.executable, str(ROOT / "scripts" / "ops" / "postmortem.py"), "--run-dir", str(out_dir)]
        # A Popen child stays inside the parent systemd service cgroup and gets killed
        # when the farm/runner service exits. Launch as its own transient unit in prod.
        if not os.environ.get("PYTEST_CURRENT_TEST") and shutil.which("systemd-run"):
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", out_dir.name).strip("-") or "run"
            unit = f"aalc-postmortem-{safe_name}"
            inner = f"exec {shlex.join(cmd)} >> {shlex.quote(str(log_path))} 2>&1"
            proc = subprocess.run(
                [
                    "systemd-run", "--user", "--collect", "--quiet",
                    f"--unit={unit}",
                    f"--working-directory={ROOT}",
                    "/bin/sh", "-c", inner,
                ],
                cwd=str(ROOT),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                return
            logging.warning("systemd-run 启动离线复盘失败 rc=%s: %s", proc.returncode, proc.stderr.strip())
        with log_path.open("ab") as log_file:
            subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
    except Exception as exc:
        logging.warning("启动离线复盘教练失败（已忽略）: %s", exc)


def _finalize_policy_and_postmortem(out_dir: Path, args: argparse.Namespace, m: Any) -> None:
    """Record run KPIs in PolicyGate and launch detached local postmortem."""
    try:
        from module.expert.policy_gate import PolicyGate

        gate = PolicyGate(memory_path=getattr(getattr(m, "expert_advisor", None), "memory_path", None))
        from scripts.ops.mirror_metrics import record_cycle

        sample = record_cycle(gate, out_dir)
        if sample and sample.get("skipped"):
            _emit(f"[POLICY_GATE] 不计作独立样本 {sample['reason']}")
        eval_res = gate.evaluate(mode=sample["mode"]) if sample and not sample.get("skipped") else {}
        if eval_res.get("rolled_back"):
            _emit(
                f"[POLICY_GATE] auto_rollback from=v{eval_res.get('from_version')} "
                f"to=v{eval_res.get('to_version')} mode={eval_res.get('mode')}"
            )
    except Exception as exc:
        logging.warning("策略门禁记录/评估失败（已忽略）: %s", exc)
    try:
        from scripts.ops.run_metrics import record_and_refresh

        record_and_refresh(out_dir)
    except Exception as exc:
        logging.warning("对局关键指标记录/趋势图更新失败（已忽略）: %s", exc)
    if getattr(args, "postmortem", True):
        _spawn_postmortem(out_dir)


def _try_capture_and_audit_team_code(
    team_number: int,
    *,
    display: str,
    out_dir: Path,
    roster_path: Path | None = None,
    stats_dir: Path | None = None,
    kb_path: Path | None = None,
    capturer: Any = None,
    required_order: list[int] | None = None,
    required_faust: str | None = None,
    migrate_noir: bool = False,
) -> bool:
    """Read the selected loadout. A managed run must match its verified roster before updating it."""
    try:
        from module.expert.game_kb import GameKB
        from module.expert.team_data import (
            DEFAULT_COMMUNITY_STATS_DIR,
            DEFAULT_ROSTER_PATH,
            analyze_team,
            import_team_code_to_roster,
        )

        if capturer is None:
            from tasks.teams.team_formation import capture_team_code_in_game

            capturer = capture_team_code_in_game

        code = capturer(display=display)
        if not code:
            return False

        team_name = f"team{int(team_number)}"
        if required_order is not None:
            from module.expert.team_data import load_roster, parse_team_code

            known = load_roster(roster_path or DEFAULT_ROSTER_PATH).get("teams", {}).get(team_name)
            decoded = parse_team_code(code)
            if not decoded or not known:
                return False
            if team_number == 3:
                if (not mirror_teams.noir_frontline(decoded, required_order)
                        or (required_faust is not None and decoded["identities"][1] != required_faust)):
                    _emit("[TEAM_AUDIT] 黑派首发、顺位或水袋不符，保留当前三队")
                    return False
                apply = None
                if migrate_noir:
                    from functools import partial

                    from tasks.teams.team_formation import change_noir_order
                    apply = partial(change_noir_order, display=display)
                code = mirror_teams.reorder_noir(code, known, apply)
                if not code:
                    return False
                if decoded["deployment_order"] != required_order:
                    _emit("[TEAM_AUDIT] 黑派新顺位已在原编队读回，十二人格和 E.G.O 一致")
            elif (decoded["deployment_order"] != required_order
                  or any(decoded[k] != known.get(k) for k in ("identities", "egos", "deployment_order"))):
                return False
        kb = GameKB.load(kb_path)
        try:
            saved = import_team_code_to_roster(
                team_name,
                code,
                roster_path=roster_path or DEFAULT_ROSTER_PATH,
                kb=kb,
            )
            audit = analyze_team(
                saved["identities"],
                deployment_order=saved["deployment_order"],
                egos=saved["egos"],
                field_size=7 if required_order else 6,
                stats_dir=stats_dir or DEFAULT_COMMUNITY_STATS_DIR, roster_path=roster_path,
                kb=kb,
            )
        finally:
            if kb is not None:
                kb.close()

        payload = {"team": saved, "audit": audit, "captured_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_json(out_dir / f"{team_name}_audit.json", payload)
        write_json(ROOT / "logs" / "ops" / f"{team_name}_audit_latest.json", payload)
        ready = ",".join(audit.get("tier4_gift_ready") or ()) or "none"
        _emit(
            f"[TEAM_AUDIT] team={team_name} deployed={audit.get('deployed_count')}/12 "
            f"ready={ready} warnings={len(audit.get('warnings') or ())}"
        )
        return True
    except Exception as exc:
        logging.warning("自动采集编队码失败: %s", exc)
        return False


def _load_runtime() -> dict[str, Any]:
    """Lazily import AALC runtime modules after AALC_ISOLATED_DISPLAY is configured."""
    if _RUNTIME:
        return _RUNTIME

    import numpy as np

    from module.automation import auto
    from module.automation.screenshot import ScreenShot
    from module.config import cfg
    from module.game_and_screen import screen
    from module.logger import log as aalc_log
    from module.ocr import ocr
    from tasks.base.back_init_menu import back_init_menu
    from tasks.base.make_enkephalin_module import make_enkephalin_module
    from tasks.mirror import mirror as mirror_module
    from tasks.mirror.mirror import Mirror
    from utils.path_manager import path_manager

    _RUNTIME.update(
        {
            "np": np,
            "auto": auto,
            "ScreenShot": ScreenShot,
            "cfg": cfg,
            "screen": screen,
            "aalc_log": aalc_log,
            "ocr": ocr,
            "back_init_menu": back_init_menu,
            "make_enkephalin_module": make_enkephalin_module,
            "mirror_module": mirror_module,
            "Mirror": Mirror,
            "path_manager": path_manager,
        }
    )
    return _RUNTIME


def _sync_zh_language_from_tokens(tokens: list[str] | tuple[str, ...], path_manager_obj: Any) -> bool:
    """当原地续跑绕过大厅导致语言未知时，若界面 OCR 已含明显中文字符，主动锁定 zh_cn，防止被英文徽标误切 en。"""
    if path_manager_obj is None or getattr(path_manager_obj, "current_language", None) is not None:
        return False
    cjk_count = sum(1 for t in (tokens or ()) for ch in str(t) if "\u4e00" <= ch <= "\u9fff")
    if cjk_count >= 2:
        return bool(path_manager_obj.set_language("zh_cn"))
    return False


def _detect_in_dungeon_resume_scene() -> str | None:
    """检测当前游戏是否停在镜牢内可恢复界面。若匹配则返回 scene 名字，否则返回 None。"""
    rt = _load_runtime()
    shot_fn = rt.get("ScreenShot")
    shot = shot_fn.take_screenshot(gray=False) if shot_fn else None
    if shot is None:
        return None
    try:
        rgb = shot.convert("RGB") if hasattr(shot, "convert") else shot
        arr = rt["np"].asarray(rgb)
        if arr.ndim != 3 or arr.shape[2] != 3 or not arr.size:
            return None
    except (TypeError, ValueError, OSError) as exc:
        _emit(f"[AUTO_RESUME] invalid capture: {exc}")
        return None

    try:
        from module.expert.screen_state import classify_mirror_screen

        state = classify_mirror_screen(arr[:, :, ::-1].copy())
        _sync_zh_language_from_tokens(getattr(state, "ocr_tokens", ()), rt.get("path_manager"))
        if state.scene in {
            "ego_gift", "reward_card", "theme_pack", "shop", "event", "battle_select",
            "battle_detail_drawer", "map_road", "challenge_constraints",
        }:
            return state.scene
        if state.scene != "unknown":
            return None
    except Exception as exc:
        _emit(f"[AUTO_RESUME] classify_mirror_screen detection error: {exc}")

    # ScreenShot does not populate the automation cache. Matching against a
    # prior pack on a live lobby would incorrectly skip the module gate.
    auto_mod = rt.get("auto")
    if auto_mod is None:
        return None
    try:
        auto_mod.screenshot = rgb.convert("L") if hasattr(rgb, "convert") else rgb
        if auto_mod.find_element("mirror/theme_pack/feature_theme_pack_assets.png"):
            return "theme_pack"
        if auto_mod.find_element("mirror/road_in_mir/acquire_ego_gift_card.png", threshold=0.68):
            return "ego_gift"
    except Exception as exc:
        _emit(f"[AUTO_RESUME] template detection error: {exc}")

    return None


def _release_farm_gate(args: argparse.Namespace | None) -> bool:
    """Close only a verified copy of the coordinator gate after acquiring the runner lock."""
    fd = getattr(args, "farm_gate_fd", None)
    if fd is None:
        return True
    if type(fd) is not int or not 3 <= fd <= 2**31 - 1 or args.mode != "farm_hard":
        return False
    gate = ROOT / "logs" / "ops" / "mirror_loop" / "loop.lock"
    try:
        if not os.path.samestat(os.fstat(fd), gate.stat()):
            return False
        os.close(fd)
    except OSError:
        return False
    return True


def _run_exclusively(args: argparse.Namespace) -> int:
    """Leave the current controller in charge, including during a rolling upgrade."""
    from scripts.ops.inspect_screen import collect_processes

    path = ROOT / "logs" / "ops" / "mirror-runner.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            _emit("[RUNNER_BUSY] Mirror runner already holds the lock")
            return os.EX_TEMPFAIL
        if not _release_farm_gate(args):
            _emit("[RUNNER_BUSY] Invalid farm coordinator lock")
            return os.EX_TEMPFAIL
        # Older runners and daily tasks do not yet take this lock.
        others = [p["pid"] for p in collect_processes()["ops_runners"]]
        if others:
            _emit(f"[RUNNER_BUSY] Active controller PIDs: {others}")
            return os.EX_TEMPFAIL
        try:
            from scripts.ops.daily_schedule import before_mirror

            if args is not None and not before_mirror(args, lock):
                # No dungeon has been opened. Release the slot for the scheduled
                # retry without turning a delayed daily into a rejected save.
                detail = "等待日常完成，保留当前画面，不开新镜牢"
                _emit(f"[DAILY_PENDING] {detail}")
                if args.out_dir:
                    write_json(Path(args.out_dir) / "cycle_summary.json", dict(
                        mode=args.mode, team=args.team, outcome="daily_pending",
                        error_detail=detail, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                    ))
                return os.EX_TEMPFAIL
            return _run_cycle(args)
        except recovery.RecoveryDenied as exc:
            _emit(f"[RECOVERY_STOP] {exc}")
            if args.out_dir:
                write_json(Path(args.out_dir) / "cycle_summary.json", dict(mode=args.mode, team=args.team,
                    outcome="recovery_denied", error_detail=str(exc), timestamp=time.strftime("%Y-%m-%d %H:%M:%S")))
            return 22


def _attach_stdout_logger() -> None:
    rt = _load_runtime()
    aalc_log = rt["aalc_log"]
    aalc_log.setLevel(logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) and getattr(h, "stream", None) is sys.stdout for h in aalc_log.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", "%H:%M:%S"))
        aalc_log.addHandler(handler)
    aalc_log.propagate = False


def _ensure_in_lobby() -> bool:
    rt = _load_runtime()
    auto = rt["auto"]
    back_init_menu = rt["back_init_menu"]

    def _has_overlay() -> bool:
        # A list matches any marker against the same OCR result.
        return bool(auto.find_element(
            ["补充脑啡肽", "要制作脑啡肽模块吗", "取消", "退出游戏", "PC快捷键"],
            find_type="text", model="clam",
        ))

    for attempt in range(2):
        if attempt:
            back_init_menu(allow_restart=False)
            time.sleep(0.8)
        if auto.take_screenshot() is None:
            return False
        if _has_overlay():
            from tasks.base.back_init_menu import safe_page_guard

            if not safe_page_guard(auto, None, "press_esc"):
                from module.navigation import plan_return_action
                from module.ocr.ocr import OCR

                try:
                    import numpy as np

                    shot = getattr(auto, "screenshot", None)
                    res = OCR().run(np.asarray(shot.convert("RGB") if hasattr(shot, "convert") else shot))
                    txts = [str(t).strip() for t in (getattr(res, "txts", None) or ()) if str(t).strip()]
                    pplan = plan_return_action(txts)
                    if pplan.page == "lobby":
                        return True
                    if pplan.page == "event_popup":
                        from scripts.ops import page_nav

                        nav = page_nav.run_return_to_lobby(getattr(auto, "display", None))
                        return bool(nav.ok)
                except Exception:
                    pass
                return False
            auto.input_handler.key_press("escape")
            time.sleep(0.5)
            if auto.take_screenshot() is None or _has_overlay():
                return False
        if auto.find_element("home/enkephalin_box_assets.png", model="clam") and (
            auto.find_element("home/drive_assets.png", model="clam")
            or auto.find_element("home/window_assets.png", model="clam")
        ):
            return True
    return False


def _same_fight_budget(resume: dict | None, saved: dict | None) -> float | None:
    """Do not silently reset the clock if the retained F14 fight no longer reconciles."""
    from scripts.ops.mirror_endurance import carried_budget

    remaining = resume["retry_remaining"] if resume and resume.get("occupied") else carried_budget(resume, saved)
    if (remaining is None and resume and saved and resume.get("resumed_scene") == "battle"
            and resume.get("floor") == 14 and resume.get("mode") == "endless_15f"
            and resume.get("team") == 3 and saved.get("outcome") == "timeout"
            and saved.get("modules_after") is None):
        raise recovery.RecoveryDenied("十四层原战斗计时或身份不匹配，禁止重置计时")
    return remaining


def _hold_boss_at_cutoff(profile: dict, events: list, run: Path, floor: int,
                         entry: int | None, outcome: str) -> bool:
    """A segment can expire before the live boss runs out of battle time."""
    from scripts.ops.mirror_endurance import boss_cutoff_budget

    if (outcome != "timeout" or profile.get("mode") != "endless_15f" or floor not in (14, 15)
            or profile.get("team") not in (2, 3) or profile.get("starlight_preset") != "full_3"):
        return False
    snapshot = dict(profile, outcome=outcome, max_floor=floor, entry_starlight=entry, battle_events=events)
    if floor == 14:
        snapshot["floor_decisions"] = mirror_decisions.compact_decisions(run)
    return boss_cutoff_budget(snapshot) is not None


def _lobby_snapshot(out_dir: Path, stage: str):
    """A failed return must never turn numbers on a dungeon screen into a module balance."""
    if not _ensure_in_lobby():
        shot = getattr(_load_runtime()["auto"], "screenshot", None)
        if shot is not None:
            shot.save(out_dir / f"unverified_{stage}.png")
        if stage == "after":
            _emit("[LOBBY] 未确认结算后已回大厅，模块余额留空")
            return None, None, None, None
        raise recovery.RecoveryDenied("没有确认回到大厅，保留当前画面")
    modules, cur, maximum, shot = read_lobby_resources()
    if shot is not None:
        shot.save(out_dir / f"lobby_{stage}.png")
    return modules, cur, maximum, shot


_ROTATE_180_DIGITS = str.maketrans("0689", "0986")


def _is_rotated_module_pair(a: int, b: int) -> bool:
    """Return True when two distinct numbers are exact 180-degree digit rotations (e.g. 66/99, 86/98, 68/89)."""
    sa, sb = str(a), str(b)
    if a == b or len(sa) != len(sb) or any(ch not in "0689" for ch in sa):
        return False
    return sa[::-1].translate(_ROTATE_180_DIGITS) == sb


def _confirmed_double_four(shot: Any, ocr: Any) -> bool:
    """1440p post-daily lobby: three passes read h, the scaled digits read 44 at 0.83."""
    import numpy as np

    if shot.size != (2560, 1440):
        return False
    # Both open-top fours have a left stem, crossbar and lower right tail.
    # Exclude another leading digit, a joined pair or obscured strokes.
    ink = np.asarray(shot.crop((845, 1260, 946, 1302)).convert("L")) > 162
    if ink[:, :62].any() or ink[:, 79:82].any():
        return False
    for x in (65, 83):
        glyph = ink[6:37, x:x+13]
        if (glyph[2:15, 1:4].mean() < .9 or glyph[17:20, 1:12].mean() < .9
                or glyph[9:30, 10:13].mean() < .9 or glyph[3:7, 9:12].any() or glyph[22:30, :4].any()):
            return False
    try:
        for box, level in (((844, 1241, 982, 1321), 95), ((882, 1243, 959, 1321), 140)):
            patch = shot.crop(box).convert("L").point(lambda v: 255 if v > level else 0).convert("RGB")
            if recovery.upright_digits(ocr.engine, np.asarray(patch)) != "44":
                return False
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False
    return True


def read_lobby_resources(shot_override: Any = None) -> tuple[int | None, int | None, int | None, Any]:
    """Read (modules, stamina_cur, stamina_max, last_shot) from Lobby bottom bar."""
    from PIL import ImageOps

    from module.perception.lobby import (
        is_ambiguous_g_token,
        resolve_ambiguous_g_candidate,
        resolve_subthreshold_module_candidate,
    )
    from module.perception.lobby import (
        parse_module_token as _parse_mod_token,
    )

    rt = _load_runtime()
    auto = rt["auto"]
    ScreenShot = rt["ScreenShot"]
    ocr = rt["ocr"]
    np = rt["np"]

    modules_vals: list[int] = []
    stamina_cur: int | None = None
    stamina_max: int | None = None
    last_shot = None

    def _run_ocr_items(shot_img: Any, crop_coords_1440: tuple[int, int, int, int], *,
                       upscale: bool = False, threshold: int | None = None):
        w, h = shot_img.size
        scale = h / 1440.0
        bx0 = max(0, int(round(crop_coords_1440[0] * scale)))
        by0 = max(0, int(round(crop_coords_1440[1] * scale)))
        bx1 = min(w, int(round(crop_coords_1440[2] * scale)))
        by1 = min(h, int(round(crop_coords_1440[3] * scale)))
        patch = shot_img.crop((bx0, by0, bx1, by1)).convert("RGB")
        if threshold is not None:
            patch = patch.convert("L").point(lambda pixel: 255 if pixel > threshold else 0)
        factor = 2.0 if upscale else 1.0
        pad = 16.0 if upscale else 0.0
        if upscale:
            patch = ImageOps.expand(patch.resize((patch.width * 2, patch.height * 2)), border=16, fill=0)
        if threshold is not None:
            patch = patch.convert("RGB")
        res = ocr.run(np.array(patch))
        txts_raw = getattr(res, "txts", None)
        boxes_raw = getattr(res, "boxes", None)
        scores = getattr(res, "scores", None)
        txts = [str(t).strip() for t in txts_raw] if txts_raw is not None else []
        boxes = list(boxes_raw) if boxes_raw is not None else []
        items: list[tuple[float, float, str]] = []
        for idx, txt in enumerate(txts):
            if not txt:
                continue
            if idx < len(boxes) and boxes[idx] is not None and len(boxes[idx]) > 0:
                pts = boxes[idx]
                mx = sum(float(p[0]) for p in pts) / len(pts)
                my = sum(float(p[1]) for p in pts) / len(pts)
                cx_1440 = (bx0 + (mx - pad) / factor) / scale
                cy_1440 = (by0 + (my - pad) / factor) / scale
            else:
                cx_1440 = (crop_coords_1440[0] + crop_coords_1440[2]) / 2.0
                cy_1440 = (crop_coords_1440[1] + crop_coords_1440[3]) / 2.0
            if cx_1440 >= 835 and cy_1440 <= 1320 and "/" not in txt:
                quality = float(scores[idx]) if scores is not None and idx < len(scores) else 0.
                balance_tokens.append((txt, cx_1440, cy_1440, quality))
            # A weak rotated 66 in the wide pass must not tie two clear
            # 99 reads. Leave the independent stamina fraction untouched.
            if (cy_1440 <= 1320 and "/" not in txt and scores is not None
                    and (idx >= len(scores) or not float(scores[idx]) >= 0.90)):
                continue
            items.append((cx_1440, cy_1440, txt))
        return items

    attempts = 1 if shot_override is not None else 3
    for attempt in range(attempts):
        if attempt > 0:
            time.sleep(0.4)
        if attempt == 2:
            auto.mouse_to_blank()
            time.sleep(0.4)
        shot = shot_override if shot_override is not None else ScreenShot.take_screenshot(gray=False)
        if shot is None:
            continue
        last_shot = shot
        w, h = shot.size
        if not w or not h:
            continue

        # The wide bar can consistently read 89 as 68 even on two live
        # frames. Check the isolated digits before accepting this frame.
        votes = []
        balance_tokens = []
        ambiguous = set()
        for up in (False, True):
            try:
                items = _run_ocr_items(shot, (650, 1235, 1020, 1390), upscale=up)
            except Exception:
                items = []
            wide = [_parse_mod_token(txt) for cx, cy, txt in items
                    if cx >= 835.0 and cy <= 1320.0 and "/" not in txt]
            if len(wide) == 1 and wide[0] is not None:
                votes.append(wide[0])

            if stamina_cur is None:
                stam_parts = [txt for cx, cy, txt in sorted(items, key=lambda it: it[0]) if cy >= 1300.0]
                if stam_ratio := parse_stamina_ratio(" ".join(stam_parts)):
                    stamina_cur, stamina_max = stam_ratio

            try:
                isolated = _run_ocr_items(shot, (840, 1240, 1020, 1325), upscale=up)
            except Exception:
                isolated = []
            digits = [int(txt) for _, _, txt in isolated if re.fullmatch(r"[0-9]{1,4}", txt)]
            if len(digits) == 1:
                votes.append(digits[0])
            elif not digits and len(isolated) == 1 and is_ambiguous_g_token(isolated[0][2]):
                ambiguous.add(isolated[0][2].replace("G", "6"))
            if len(votes) == 2 and votes[0] == votes[1] and stamina_cur is not None:
                break

        winners = {v for v in votes if votes.count(v) >= 2}
        # The letter is not a vote. Only attempt shape verification for
        # the observed failure, with no conflicting token even at low confidence.
        if (not votes and stamina_cur is not None and len(balance_tokens) == 4
                and [item[0] for item in balance_tokens] == ["h", "h", "h", "44"]
                and all(abs(x-927) <= 5 and abs(y-1282) <= 5 and (.90 if token == "h" else .80) <= score <= 1
                        for token, x, y, score in balance_tokens)
                and _confirmed_double_four(shot, ocr)):
            winners.add(44)
        if (len(winners) == 2 and len(votes) == 4 and votes[:2] == votes[2:]
                and _is_rotated_module_pair(votes[0], votes[1]) and h >= 720 and abs(w / h - 16 / 9) <= .02):
            # The orientation classifier can consistently turn 99 into 66
            # in the wide bar. Only break this specific tie on two upright
            # crops confirming the isolated digits at independent bounds.
            scale = h / 1440
            for bounds in ((854, 1245, 976, 1315), (876, 1250, 963, 1310)):
                try:
                    patch = shot.crop(tuple(round(v * scale) for v in bounds)).convert("RGB")
                    if recovery.upright_digits(ocr.engine, np.asarray(patch)) != str(votes[1]):
                        break
                except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                    break
            else:
                winners = {votes[1]}
        # A single clean isolated 91 can be surrounded by weak "LG" reads.
        # Require two independent upright confirmations, never a tie breaker.
        if (len(votes) == 1 and not ambiguous and 10 <= votes[0] <= 99
                and stamina_cur is not None and h >= 720 and abs(w / h - 16 / 9) <= .02):
            scale = h / 1440
            try:
                for bounds in ((854, 1245, 976, 1315), (876, 1250, 963, 1310)):
                    pixels = np.asarray(shot.crop(tuple(round(v * scale) for v in bounds)).convert("RGB"))
                    if recovery.upright_digits(ocr.engine, pixels) != str(votes[0]):
                        break
                else:
                    winners.add(votes[0])
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                pass
        if not winners and not ambiguous and len(set(votes)) <= 1:
            cand_g = resolve_ambiguous_g_candidate(balance_tokens)
            if cand_g is None and stamina_cur is not None:
                cand_g = resolve_subthreshold_module_candidate(balance_tokens)
            if cand_g is not None:
                ambiguous.add(cand_g)
        if not winners and len(ambiguous) == 1 and len(set(votes)) <= 1:
            # A dim trailing 6 can read as G (106 after compression). The
            # letter is not a vote. Require two clean, differently cropped
            # binary reads, with no conflicting number or change of prefix.
            candidate = ambiguous.pop()
            if not votes or votes[0] == int(candidate):
                for bounds, cutoff in (((840, 1240, 1020, 1325), 90), ((854, 1245, 976, 1315), 135)):
                    try:
                        clean = _run_ocr_items(shot, bounds, upscale=True, threshold=cutoff)
                    except Exception:
                        break
                    if [txt for _, _, txt in clean] != [candidate]:
                        break
                else:
                    winners.add(int(candidate))
        if len(winners) != 1:
            continue
        modules_vals.append(winners.pop())

        # A caller-supplied still image has exactly one sample. Live spending
        # decisions require agreement across frames, not two crops of one frame.
        agreed = len(modules_vals) >= 2 and modules_vals[-1] == modules_vals[-2]
        if shot_override is not None or agreed:
            return modules_vals[-1], stamina_cur, stamina_max, last_shot

    return None, stamina_cur, stamina_max, last_shot


def _summarize_telemetry_slice(telemetry_path: Path, start_offset: int) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "battles_count": 0,
        "extreme_battles_count": 0,
        "defeats": 0,
        "roster_samples": 0,
        "roster_reads": 0,
        "casualty_samples": 0,
        "ego_overrides": 0,
        "proactive_heals": 0,
        "proactive_sp_egos": 0,
        "casualties": 0,
        "hopeless_aborts": 0,
        "avg_battle_sec": 0.0,
        "max_battle_sec": 0.0,
    }
    if not telemetry_path.is_file():
        return metrics
    try:
        with open(telemetry_path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            seek_pos = start_offset if start_offset <= size else 0
            f.seek(seek_pos)
            chunk = f.read().decode("utf-8", errors="replace")
    except OSError:
        return metrics

    durations: list[float] = []
    for rec in iter_battles(chunk.splitlines()):
        src = str(rec.get("source") or "")
        metrics["battles_count"] += 1
        if src in {"extreme_battle", "extreme_battle_post"}:
            metrics["extreme_battles_count"] += 1
            metrics["ego_overrides"] += int(rec.get("ego_overrides", 0) or 0)
            metrics["proactive_heals"] += int(rec.get("proactive_heals", 0) or 0)
            metrics["proactive_sp_egos"] += int(rec.get("proactive_sp_egos", 0) or 0)
            if str(rec.get("outcome") or "").lower() == "hopeless_abort":
                metrics["hopeless_aborts"] += 1
        metrics["defeats"] += int(rec.get("outcome") == "defeat")
        if "post_alive" in rec:
            metrics["roster_samples"] += 1
            metrics["roster_reads"] += int(rec["post_alive"] is not None)
        if rec.get("casualties") is not None:
            metrics["casualty_samples"] += 1
            metrics["casualties"] += int(rec.get("casualties", 0) or 0)
        if rec.get("elapsed_sec") is not None and float(rec["elapsed_sec"]) > 0:
            durations.append(float(rec["elapsed_sec"]))

    if durations:
        metrics["avg_battle_sec"] = round(sum(durations) / len(durations), 2)
        metrics["max_battle_sec"] = round(max(durations), 2)
    return metrics


def _ocr_header_floor() -> int:
    rt = _load_runtime()
    auto = rt["auto"]
    try:
        lines = auto.find_text_element("", my_crop=(850, 140, 1710, 310), only_text=True)
        if isinstance(lines, list):
            joined = "".join(str(x) for x in lines)
            m = re.search(r"(\d+)\s*层", joined)
            if m:
                val = int(m.group(1))
                if 1 <= val <= 15:
                    return val
    except Exception:
        pass
    return 0


def _display_socket_path(display: str) -> Path:
    num = display.lstrip(":") or "2"
    return Path(f"/tmp/.X11-unix/X{num}")


DEDICATED_BLEED_CHARGE_FORMATION = 2
DEDICATED_CHARGE_TREMOR_FORMATION = 3
DEDICATED_BLEED_CHARGE_ORDER = [6, 5, 8, 9, 11, 4, 1, 7, 12, 2, 10, 3]
DEDICATED_CHARGE_TREMOR_ORDER = [mirror_teams.NOIR_LINE.index(i) + 1 for i in range(1, 13)]


def _configure_mirror_team(
    base_team: Any, team_num: int, mode: str, *, hollow: bool = False, dyehouse: bool = False,
) -> Any:
    """Apply Mirror-only overrides to a private copy, never touching Formation #1."""
    team = base_team.model_copy(deep=True)
    if hollow:
        if (mode, team_num) != ("farm_hard", 1):
            raise ValueError("空洞试跑只适用困五第一轮换位")
        team.team_number = FORMATION_NUMBER
        team.team_system = team.opening_items_system = 4  # Poise
        team.opening_items = True
        team.second_system = True
        team.second_system_select, team.second_system_setting = 5, 1  # Sinking
        team.sinners_be_select = 1
        team.sinner_order = order_for(HOLLOW)
        team.chosen_sinners = team.sinner_order.copy()
        team.defense_for_solo = team.defense_first_round = False
        team.avoid_skill_3 = team.prioritize_skill_3 = False
        # Skip the generic fixed recipe sweep on a one- or two-person team.
        # Keep keyword fusion for the individual poise and sinking gifts.
        team.only_aggressive_fuse = team.only_system_fuse = False
        team.do_not_system_fuse = True
    elif team_num == 2:
        # Row 2 (流血·镜像迷宫): Bleed 5 + Charge 5 Dual Tier-4 (legacy 15F & Hard-5 red)
        team.team_number = DEDICATED_BLEED_CHARGE_FORMATION
        team.remark_name = ""
        team.team_system = team.opening_items_system = 1  # Bleed
        team.opening_items = True
        team.second_system = True
        team.second_system_select = 6  # Charge
        team.second_system_setting = 1
        team.only_aggressive_fuse = team.do_not_system_fuse = False
        team.sinners_be_select = 12
        team.chosen_sinners = [1] * 12
        team.sinner_order = list(DEDICATED_BLEED_CHARGE_ORDER)
        team.defense_for_solo = False
    else:
        # Row 3 (编队 #4): Charge 5 + Tremor 5 Dual Tier-4 (15F push & Hard-5 black)
        team.team_number = DEDICATED_CHARGE_TREMOR_FORMATION
        team.remark_name = ""
        team.team_system = team.opening_items_system = 6  # Charge
        team.opening_items = True
        team.second_system = True
        team.second_system_select = 2  # Tremor
        team.second_system_setting = 1
        team.only_aggressive_fuse = team.do_not_system_fuse = False
        team.sinners_be_select = 12
        team.chosen_sinners = [1] * 12
        team.sinner_order = ([mirror_teams.NOIR_DYEHOUSE.index(i) + 1 for i in range(1, 13)]
                             if dyehouse else list(DEDICATED_CHARGE_TREMOR_ORDER))
        team.skill_replacement_mode = 0  # S1 -> S3 only. Preserve S2.
        team.skill_replacement_select = 2
        team.defense_for_solo = False
    if mode == "farm_hard" and not hollow:
        team.aggressive_also_enhance = True
        team.do_not_enhance = False
        team.skill_replacement_mode = 0
        team.skill_replacement_select = 2
    team.second_system_action = [1, 1, 1, 1]
    team.aggressive_save_systems = True
    return team


def _attach_hollow_farm(mirror: Any, out_dir: Path, notes: list[dict]) -> None:
    from PIL import Image

    from scripts.ops.inspect_screen import _run_ocr_on_image
    from tasks.mirror.hollow_farm import HollowFarm

    def image(frame: Any) -> Image.Image:
        return frame if isinstance(frame, Image.Image) else Image.fromarray(frame[:, :, ::-1])

    def record(action: str, floor: int, ego: str | None) -> None:
        notes.append(dict(action=action, floor=floor, ego=ego))
        _emit(f"[HOLLOW] F{floor} {ego or '-'} {action}")

    def capture(tag: str, frame: Any) -> bool:
        path = out_dir / f"hollow_{tag}.png"
        if frame is None:
            return False
        created = False
        try:
            with path.open("xb") as stream:
                created = True
                image(frame).save(stream, format="PNG", compress_level=2)
            return True
        except FileExistsError:
            return False
        except OSError as exc:
            if created:
                try:
                    path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    logging.warning("困五残缺画面清理失败 %s: %s", tag, cleanup_error)
            logging.warning("困五画面未保存 %s: %s", tag, exc)
            return False

    mirror.farm_strategy = HollowFarm(lambda f: _run_ocr_on_image(image(f), quiet=False), record, capture)


DEFAULT_MIN_MODULES = 20


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one Mirror Dungeon cycle with module gate & telemetry.")
    parser.add_argument("--farm-gate-fd", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=["farm_normal", "farm_hard", "endless_15f"], default="farm_hard")
    parser.add_argument("--team", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument(
        "--starlight-preset",
        choices=["none", "value", "balanced", "full_1", "full_2", "full_3"],
        default="value",
    )
    parser.add_argument("--observe-gift", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--hollow", action="store_true", help="Use verified formation #9 on a fresh Hard 5 farm")
    parser.add_argument("--start-floor", type=int, default=0)
    parser.add_argument("--resume-in-place", action="store_true")
    parser.add_argument("--recover-from", type=Path, help="Require the same saved dungeon after an interruption")
    parser.add_argument("--settle-only", action="store_true", help="Verify an exhausted chain, never replay it")
    probe = parser.add_mutually_exclusive_group()
    probe.add_argument("--check-after-loss", type=Path, help="Require an empty farm entrance after a failed boss")
    probe.add_argument("--check-after-clear", type=Path, help="Recheck the 15F receipt and an empty entrance")
    probe.add_argument("--check-after-debit", type=Path, help="Reconcile a paid farm with a missing final receipt")
    parser.add_argument("--min-modules", type=int, default=DEFAULT_MIN_MODULES)
    parser.add_argument("--max-minutes", type=float, default=55.0)
    parser.add_argument("--display", help="Isolated X11 display (defaults to the managed game)")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output telemetry/screenshot directory (default: logs/ops/run_<timestamp>)",
    )
    parser.add_argument(
        "--postmortem",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Spawn detached local postmortem coach after cycle_summary.json is written",
    )
    parser.add_argument(
        "--event-advisor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable local Qwen4 + GameKB mirror event advisor wrapper",
    )
    parser.add_argument(
        "--capture-team-code",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Capture the selected team code (mandatory for managed Hard and 15F runs)",
    )
    args = parser.parse_args()

    display = managed_display.active()
    if not display or (managed_display.enabled() and args.display and display != args.display):
        _emit("未核实独立游戏窗口，保留现场")
        return os.EX_TEMPFAIL
    args.display = args.display or display
    if args.hollow and (args.resume_in_place or args.start_floor or args.recover_from or not managed_display.matches(args.display)
                        or (args.mode, args.team, args.starlight_preset) != ("farm_hard", 1, "value")):
        parser.error("Hollow requires a fresh isolated Hard 5 farm with team 1 and the value preset")
    if (args.check_after_loss or args.check_after_clear or args.check_after_debit) and (
        args.recover_from or args.resume_in_place or args.start_floor
        or args.mode != "farm_hard" or args.starlight_preset != "value"
    ):
        parser.error("An entrance check requires a fresh five-floor farm with the value preset")
    if args.settle_only and (not args.recover_from or args.mode != "endless_15f" or args.starlight_preset != "full_3"):
        parser.error("Settlement-only requires the original full push")
    if args.recover_from and (args.resume_in_place or args.start_floor):
        parser.error("Recovery resolves its own floor and requires a verified save")
    if args.team == 3 and (args.mode != "endless_15f" or args.starlight_preset != "full_3"):
        parser.error("第三编队推深仅用于十五层满增益，困五轮换仍使用 1 与 2")
    args.min_modules = max(DEFAULT_MIN_MODULES, args.min_modules)
    return _run_exclusively(args)


def _run_cycle(args: argparse.Namespace) -> int:
    from scripts.ops import mirror_input_guard, mirror_noir_deployment, mirror_noir_node, mirror_noir_opening
    from scripts.ops import noir_rejoin as rejoin
    os.environ["AALC_ISOLATED_DISPLAY"] = args.display
    socket_path = _display_socket_path(args.display)

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "logs" / "ops" / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rt = _load_runtime()
    auto = rt["auto"]
    cfg = rt["cfg"]
    screen = rt["screen"]
    ocr = rt["ocr"]
    np = rt["np"]
    make_enkephalin_module = rt["make_enkephalin_module"]
    mirror_module = rt["mirror_module"]
    Mirror = rt["Mirror"]
    path_manager = rt["path_manager"]

    _attach_stdout_logger()

    # Guarantee in-memory overrides never flush back to config.yaml on disk.
    cfg._save_config = lambda *a, **kw: None
    cfg.save_config = lambda *a, **kw: None
    cfg._schedule_save = lambda *a, **kw: None
    cfg._save_now = lambda *a, **kw: None
    cfg.save = lambda *a, **kw: None
    cfg.flush = lambda *a, **kw: None

    path_manager.initialize_paths(reset_eliminations=False)
    screen.init_handle()
    auto.input_handler.prepare()

    run_t0 = time.monotonic()
    modules_before: int | None = None
    stam_cur = stam_max = shot_before = None

    resume = farm_prompt = pending_charge = None
    reload_requested = args.resume_in_place and not args.recover_from
    check_clear, check_debit = getattr(args, "check_after_clear", None), getattr(args, "check_after_debit", None)
    debit_balance = None
    previous_dir = check_clear or check_debit or args.check_after_loss
    if previous_dir:
        previous = read_json(previous_dir / "cycle_summary.json")
        if check_clear:
            previous = final_result.reconcile(previous_dir, previous, recovery.current_game_start())
            valid = confirmed_push_clear(previous_dir, previous, recovery.current_game_start())
        elif check_debit:
            debit_balance = farm_debit_balance(previous_dir, previous, recovery.current_game_start())
            valid = debit_balance is not None
        else:
            previous = recovery.recheck_exit_balance(previous_dir, previous)
            valid = recovery.loss_candidate(previous)
        if not valid or args.team != mirror_teams.farm_after(previous["team"]):
            raise recovery.RecoveryDenied("上一局记录不支持换队")
        initial, rc = recovery.inspect_screen(display=args.display, no_save=True, quiet=False)
        if rc or initial["scene"] != "lobby":
            raise recovery.RecoveryDenied("未确认上一局已回到大厅")
        recovery.check_screen(initial)
    stop_only = getattr(args, "settle_only", False)
    previous_exit = None
    game = recovery.current_game_start() if getattr(args, "mode", None) == "endless_15f" else None
    if stop_only:
        from scripts.ops.mirror_stop import capped, pending_award

        source = args.recover_from
        resume = capped(source, read_json(source / "cycle_summary.json"), game, time.time())
        if (not resume or source.parent != out_dir.parent
                or (args.mode, args.team, args.starlight_preset) != (resume["mode"], resume["team"], resume["preset"])
                or resume["modules_before"] < args.min_modules):
            raise recovery.RecoveryDenied("未确认同局止损凭据")
        prior = recovery._previous_run(out_dir)
        if prior != source:
            proof = pending_award(source, prior, resume) if prior else None
            if not proof:
                raise recovery.RecoveryDenied("前次止损凭据不符，保留现场")
            previous_exit = prior, proof
        args.start_floor = resume["floor"]
        args.resume_in_place = True
        modules_before = resume["modules_before"]
        recovery.record_resume(resume, out_dir, "settlement_check")
    elif args.recover_from:
        resume = occupied.checkpoint(args.recover_from, args.mode, args.team, args.starlight_preset, out=out_dir)
        mirror_input_guard.require_idle(args.display, resume)
        farm_prompt = tuple(resume.get("verified_extension", ())) or None
        args.start_floor = resume["floor"]
        map_check = resume.get("timeout_shop_slots") or resume.get("farm_quote_hashes") or "pack_left" in resume
        initial, rc = recovery.inspect_screen(display=args.display, no_save=not map_check, quiet=False,
                                              save_path=out_dir / "recover_initial.png" if map_check else None)
        if rc or ("farm_stage" in resume and initial.get("scene") != "battle"):
            raise recovery.RecoveryDenied("续局前无法读取画面")
        if resume.get("repair") or resume.get("material_popup"):
            handler = mirror_repair if resume.get("repair") else recovery.mirror_farm_stage.farm_material
            args.resume_in_place, modules_before = handler.land(
                args.recover_from, out_dir, resume, initial, args.display, auto, read_lobby_resources, args.min_modules)
        elif "pack_left" in resume:
            from scripts.ops import mirror_pack_cutoff

            if (recovery._previous_run(out_dir) != args.recover_from
                    or resume["modules_before"] < args.min_modules
                    or not mirror_pack_cutoff.verify(args.recover_from, resume, initial, args.display)):
                raise recovery.RecoveryDenied("十五层选包与中断时不一致，保留现场")
            args.resume_in_place, modules_before = True, resume["modules_before"]
        elif any(resume.get(k) for k in ("noir_opening", "noir_deployment", "occupied", "tiger_reload")):
            noir = (rejoin if resume.get("tiger_reload") else occupied if resume.get("occupied") else
                    mirror_noir_deployment if resume.get("noir_deployment") else mirror_noir_opening)
            noir.verify(args.recover_from, resume, initial, out_dir, args.display, auto=auto)
            args.resume_in_place, modules_before = True, resume.get("tiger_reload", {}).get("modules", resume["modules_before"])
        elif charge_status.matches(args.recover_from, resume, initial, args.display, time.time()):
            charge_status.require(resume["modules_before"] >= args.min_modules)
            charge_status.land(args.recover_from, out_dir, resume, args.display)
            args.resume_in_place, modules_before = True, resume["modules_before"]
        elif mirror_victory.matches(args.recover_from, resume, initial, args.display, time.time()):
            args.resume_in_place, modules_before = True, resume["modules_before"]
            resume["final_victory"] = True
            recovery.record_resume(resume, out_dir, "battle")
        elif resume.get("hollow_restart"):
            recovery.verify_hollow_restart(args.recover_from, resume, initial, out_dir, args.display)
            if resume.get("hollow_menu"):
                modules_before = resume["landing_modules"]
                _sync_zh_language_from_tokens(recovery._words(initial), path_manager)
        elif resume.get("hollow_controls"):
            if not recovery.verify_hollow_controls(args.recover_from, resume, initial, out_dir, args.display):
                raise recovery.RecoveryDenied("九队首领战操作栏与中断时不一致，保留现场")
            args.resume_in_place, modules_before = True, resume["modules_before"]
            recovery.record_resume(resume, out_dir, "battle")
        elif resume.get("fusion_stop"):
            pending_charge = recovery.resume_paid_fusion(auto, args.recover_from, out_dir, resume, initial, args.display)
            args.resume_in_place, modules_before = True, resume["modules_before"]
        elif resume.get("timeout_shop_slots") and (initial["scene"] != "lobby" or not managed_display.matches(args.display)):
            recovery.verify_in_place_shop_map(args.recover_from, out_dir, resume, initial, args.display,
                                              read_resources=read_lobby_resources)
            modules_before = resume["landing_modules"]
            if modules_before < args.min_modules:
                raise recovery.RecoveryDenied("原局地图模块不足")
            args.resume_in_place = True
        elif resume.get("paused_quote"):
            recovery.return_from_paused_skill(auto, args.recover_from, out_dir, resume, initial, args.display)
            args.resume_in_place, modules_before = True, resume["modules_before"]
        elif resume.get("defeat_retry"):
            recovery.verify_retry_page(args.recover_from, out_dir, resume, initial, args.display)
            args.resume_in_place, modules_before = True, resume["modules_before"]
        elif any(resume.get(k) for k in ("crab_stop", "solo_stop", "crab_six", "calendar_six", "tiger_pair", "blood_five")):
            recovery.check_screen(initial)
            if initial["scene"] != "battle" or not recovery.verify_short_board(args.recover_from, out_dir, resume, args.display):
                raise recovery.RecoveryDenied("未核实原战斗与行动槽，保留现场")
            args.resume_in_place, modules_before = True, resume["modules_before"]
            recovery.record_resume(resume, out_dir, "battle")
        elif resume.get("aim_stop"):
            recovery.check_screen(initial)
            if initial["scene"] != "battle" or not recovery.verify_sapling_board(
                args.recover_from, out_dir, resume, args.display
            ):
                raise recovery.RecoveryDenied("未核实恢复连线后的同一波次和回合")
            args.resume_in_place, modules_before = True, resume["modules_before"]
            recovery.record_resume(resume, out_dir, "battle")
        elif resume.get("sapling_stop"):
            from module.expert.extreme_battle import _safe_color_screenshot, close_disabled_sapling

            panel = recovery.pending_sapling_ready(resume, args.display, initial=initial)
            if panel and not close_disabled_sapling(_safe_color_screenshot(retries=2)):
                raise recovery.RecoveryDenied("光之树苗状态变化，保留现场")
            if (not panel and initial["scene"] != "battle") or not recovery.verify_sapling_board(
                args.recover_from, out_dir, resume, args.display, already_closed=not panel
            ):
                raise recovery.RecoveryDenied("关闭光之树苗后未核实同一战斗")
            args.resume_in_place, modules_before = True, resume["modules_before"]
            recovery.record_resume(resume, out_dir, "battle")
        elif resume.get("event_stop"):
            if not recovery.pending_event_ready(resume, args.display, initial=initial, out_dir=out_dir):
                raise recovery.RecoveryDenied("未确认原局判定面板，停止续局")
            args.resume_in_place, modules_before = True, resume["modules_before"]
            recovery.record_resume(resume, out_dir, "event")
        elif initial["scene"] == "shop":
            recovery.verify_in_place_shop(args.recover_from, out_dir, resume, initial, args.display,
                                          read_resources=read_lobby_resources)
            args.resume_in_place = True
            modules_before = resume["landing_modules"]
        elif managed_display.matches(args.display) and recovery.pending_farm_extension(args.recover_from, resume, initial):
            farm_prompt = recovery._farm_extension(initial)[:2]
            args.resume_in_place = True
            modules_before = resume["modules_before"]
            recovery.record_resume(resume, out_dir, "mirror_map")
        elif initial["scene"] == "mirror_map":
            args.resume_in_place = recovery.verify_in_place_menu(args.recover_from, out_dir, resume, initial,
                                                                 read_resources=read_lobby_resources, display=args.display)
            modules_before = resume["landing_modules"]
            if modules_before < args.min_modules:
                raise recovery.RecoveryDenied("无限镜牢入口模块不足")
        else:
            recovery.check_screen(initial)
            if initial["scene"] != "lobby":
                from scripts.ops.mirror_stop import after_playback
                initial = after_playback(resume, initial, args.display, args.recover_from)
                if not recovery.verify_surviving_battle(resume, initial, out_dir, args.display):
                    raise recovery.RecoveryDenied("未确认同一局战斗或空闲大厅")
                args.resume_in_place = True
                modules_before = resume["modules_before"]
                recovery.record_resume(resume, out_dir, "battle")
    if not args.resume_in_place and not resume:
        auto_scene = _detect_in_dungeon_resume_scene()
        if auto_scene is not None:
            _emit(f"[AUTO_RESUME] 检测到游戏当前停在镜牢内页面 (scene={auto_scene})，自动切换为原地续跑，跳过返回大厅")
            args.resume_in_place = True
            if int(args.start_floor) <= 0:
                prog_file = ROOT / "logs" / "ops" / "latest_progress.json"
                if prog_file.is_file():
                    try:
                        prog_data = json.loads(prog_file.read_text(encoding="utf-8"))
                        prog_floor = int(prog_data.get("floor", 0) or 0)
                        prog_ts = float(prog_data.get("last_progress_at") or prog_data.get("started_at") or 0.0)
                        if prog_floor > 0 and (time.time() - prog_ts) < 12 * 3600:
                            args.start_floor = prog_floor
                            _emit(f"[AUTO_RESUME] 从 latest_progress.json 继承楼层提示: floor={prog_floor}")
                    except Exception as e:
                        _emit(f"[AUTO_RESUME] 读取 floor 提示异常 (将由 Mirror.run 自检): {e}")

    if args.resume_in_place:
        shot_resume = auto.take_screenshot(gray=False)
        if shot_resume is None:
            raise recovery.RecoveryDenied("续局前未取得新画面，保留现场")
        shot_resume.save(out_dir / "resume_before.png")
        if resume:
            mirror_input_guard.require_idle(args.display, resume)
        if stop_only:
            _emit("[HopelessSettle] 仅核验原局止损条件，不启用常规续局")
        elif resume and "pack_left" in resume:
            if (not mirror_pack_cutoff.same_panel(args.recover_from / "unverified_after.png", shot_resume)
                    or game != recovery.current_game_start()
                    or recovery.checkpoint(args.recover_from, args.mode, args.team, args.starlight_preset) != resume):
                raise recovery.RecoveryDenied("接回前主题卡包、游戏或存档已变化")
            recovery.record_resume(resume, out_dir, "theme_pack")
            _emit(f"[RECOVERY] 核实十五层原选包页面，剩余刷新 {resume['pack_left']}/5")
        elif resume and any(resume.get(k) for k in ("noir_opening", "noir_deployment", "occupied", "tiger_reload")):
            noir.recheck(args.recover_from, out_dir, resume, args.display)
        elif resume and (resume.get("calendar_six") or resume.get("blood_five")):
            (recovery.five if resume.get("blood_five") else recovery.calendar_board).recheck(args.recover_from, out_dir, resume, args.display)
        elif resume and resume.get("final_victory"):
            _emit("[RECOVERY] 末波超时后出现战斗胜利，跳过暂停菜单，需再次核验")
        elif resume and resume.get("defeat_retry"):
            # Never feed a defeat dialog to the generic pause/menu handler.
            _emit("[RECOVERY] 两帧全灭页吻合，仅由极难战斗核对重试")
        elif auto.find_element("mirror/theme_pack/feature_theme_pack_assets.png"):
            _emit("[RESUME_IN_PLACE] Detected theme-pack page; handing over to Mirror.run() without lobby reset")
        else:
            r_res = ocr.run(np.asarray(shot_resume.convert("RGB")))
            r_txts_raw = getattr(r_res, "txts", None)
            r_boxes_raw = getattr(r_res, "boxes", None)
            r_txts = [str(t).strip() for t in r_txts_raw] if r_txts_raw is not None else []
            r_boxes = list(r_boxes_raw) if r_boxes_raw is not None else []
            _sync_zh_language_from_tokens(r_txts, path_manager)
            if any(k in " ".join(r_txts) for k in ("迷宫进度", "Dungeon Progress")):
                if resume and (resume.get("fusion_stop") or resume.get("paused_quote")):
                    raise recovery.RecoveryDenied("再次出现进度页，不重复点击继续")
                cont_pos = None
                for t_it, b_it in zip(r_txts, r_boxes):
                    if t_it in {"继续", "Continue"}:
                        cont_pos = (
                            int(round(sum(float(p[0]) for p in b_it) / len(b_it))),
                            int(round(sum(float(p[1]) for p in b_it) / len(b_it))),
                        )
                        break
                if cont_pos is None:
                    raise recovery.RecoveryDenied("未读到继续按钮，保留进度页")
                auto.mouse_click(cont_pos[0], cont_pos[1])
                _emit(f"[RESUME_IN_PLACE] Dismissed pause dialog via 继续 pos={cont_pos}")
                time.sleep(0.8)
    if not args.resume_in_place and not (resume and (resume.get("infinity_menu") or resume.get("hollow_menu"))):
        modules_before, stam_cur, stam_max, shot_before = _lobby_snapshot(out_dir, "before")

        if modules_before is not None and modules_before >= args.min_modules and stam_cur is not None and stam_cur >= 20:
            cfg.unsaved_set_value("skip_enkephalin", False)
            try:
                make_enkephalin_module(cancel=True, skip=False)
            finally:
                cfg.unsaved_set_value("skip_enkephalin", True)
            time.sleep(0.6)
            modules_before, stam_cur, stam_max, shot_before = _lobby_snapshot(out_dir, "before")

        _emit(f"[PRE_CHECK] modules={modules_before} stamina={stam_cur}/{stam_max} min_modules={args.min_modules}")

        if modules_before is None:
            if shot_before is not None:
                shot_before.save(out_dir / "lobby_ocr_failed.png")
            summary = {
                "mode": args.mode,
                "team": int(args.team),
                "starlight_preset": args.starlight_preset,
                "opening_bonus": list(_STARLIGHT_PRESETS[args.starlight_preset]),
                "opening_cost": sum(
                    _STARLIGHT_BONUS_COSTS[i] * int(_STARLIGHT_PRESETS[args.starlight_preset][i]) for i in range(10)
                ),
                "observe_gift": bool(args.observe_gift),
                "modules_before": None,
                "stamina_before": None,
                "outcome": "lobby_ocr_failed",
                "elapsed_sec": round(time.monotonic() - run_t0, 2),
            }
            (out_dir / "cycle_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            _emit(f"[CYCLE_SUMMARY] {json.dumps(summary, ensure_ascii=False)}")
            return 21

        if modules_before < int(args.min_modules):
            if shot_before is not None:
                shot_before.save(out_dir / "lobby_stop.png")
            summary = {
                "mode": args.mode,
                "team": int(args.team),
                "starlight_preset": args.starlight_preset,
                "opening_bonus": list(_STARLIGHT_PRESETS[args.starlight_preset]),
                "opening_cost": sum(
                    _STARLIGHT_BONUS_COSTS[i] * int(_STARLIGHT_PRESETS[args.starlight_preset][i]) for i in range(10)
                ),
                "observe_gift": bool(args.observe_gift),
                "modules_before": modules_before,
                "stamina_before": f"{stam_cur}/{stam_max}" if stam_cur is not None else None,
                "modules_after": modules_before,
                "stamina_after": f"{stam_cur}/{stam_max}" if stam_cur is not None else None,
                "outcome": "stopped_low_modules",
                "elapsed_sec": round(time.monotonic() - run_t0, 2),
            }
            (out_dir / "cycle_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            _emit(f"[CYCLE_SUMMARY] {json.dumps(summary, ensure_ascii=False)}")
            return 20

    if resume and not args.resume_in_place:
        if resume.get("hollow_restart"):
            recovery.verify_hollow_balance(resume, modules_before)
        if resume.get("skip_skill_floor") == resume["floor"] and modules_before < resume["modules_before"]:
            raise recovery.RecoveryDenied("技能未提交后模块减少，停止续局")
        recovery.enter_save(auto, resume, out_dir, args.display, read_resources=read_lobby_resources)
        _emit(f"[RECOVERY] source={resume['source']} floor={args.start_floor} team={args.team}")
    if previous_dir:
        if modules_before < previous["modules_after"]:
            raise recovery.RecoveryDenied("上局结束后模块减少，保留现场")
        balance = recovery.enter_save(auto, previous, out_dir, args.display, after_loss=bool(args.check_after_loss),
                                      after_clear=bool(check_clear), debit_balance=debit_balance)
        if (previous["mode"] == "endless_15f" or check_debit) and balance >= 1100:
            # No farm was started. The coordinator alone can start a fresh
            # push, including the lobby module check and two opening reads.
            write_json(out_dir / "push_ready.json", dict(source=previous_dir.name, balance=balance))
            _emit(f"[ENTRANCE_CHECK] empty entrance has {balance}, returning to 15F preflight")
            return 0
        _emit(f"[ENTRANCE_CHECK] source={previous_dir.name} empty entrance verified, team={args.team}")

    # In-memory Mirror configuration (never modify config.yaml)
    cfg.unsaved_set_value("hard_mirror", args.mode != "farm_normal")
    cfg.endless_15f_mode = args.mode == "endless_15f"
    cfg.unsaved_set_value("floor_3_exit", False)
    cfg.unsaved_set_value("save_rewards", False)
    cfg.unsaved_set_value("skip_enkephalin", True)
    cfg.unsaved_set_value("experimental_rust_expert", True)
    cfg.unsaved_set_value("experimental_record_keyframes", True)
    cfg.unsaved_set_value("fight_to_last_man", args.mode == "endless_15f")

    team_num = int(args.team)
    base_team = cfg.teams.get("2" if team_num == 3 else str(team_num)) or cfg.teams.get("1") or next(iter(cfg.teams.values()))
    saved = occupied.strategy_record(args.recover_from, resume) if args.recover_from else None
    hollow = is_trial(args.mode, team_num, args.starlight_preset, explicit=getattr(args, "hollow", False),
                      fresh=not (resume or args.resume_in_place or args.start_floor), saved=saved)
    if (getattr(args, "hollow", False) or (saved or {}).get("farm_profile") == "hollow") and (
            not hollow or not managed_display.matches(args.display) or cfg.set_win_size != 1440):
        raise recovery.RecoveryDenied("无法关联第九编队与本局，保留现场")
    faust = mirror_teams.dyehouse_faust(saved) if not hollow and team_num in (1, 3) else None
    dyehouse = faust is not None
    team_setting = _configure_mirror_team(base_team, team_num, args.mode, hollow=hollow, dyehouse=dyehouse)

    opening_bonus = list(_STARLIGHT_PRESETS[args.starlight_preset])
    opening_cost = 0 if resume or args.resume_in_place else sum(_STARLIGHT_BONUS_COSTS[i] * int(opening_bonus[i]) for i in range(10))
    team_setting.opening_bonus = opening_bonus
    team_setting.use_starlight = False
    team_setting.shop_fuse_use_starlight = False
    team_setting.observe_ego_gift = bool(args.observe_gift)
    team_setting.reward_cards = True
    team_setting.reward_cards_select = 0
    team_setting.shopping_strategy = False
    if args.mode == "endless_15f":
        # 仅在 15 牢运行时内存开启激进合成后同步强化，不回写磁盘 config.yaml
        team_setting.aggressive_also_enhance = True
        team_setting.do_not_enhance = False
    team_setting.after_level_IV = True
    team_setting.after_level_IV_select = 2
    team_setting.do_not_heal = False
    team_setting.skill_replacement = True
    team_setting.max_keyword_refresh = 1
    team_setting.max_normal_refresh = 2

    profile = dict(formation_number=team_setting.team_number)
    # Slot names and physical row numbers can diverge when a roster was deleted.
    cfg.unsaved_set_value("select_team_by_order", not hollow)
    if hollow:
        cfg.unsaved_set_value("fight_to_last_man", True)
        team_setting.skill_replacement = False
        team_setting.max_normal_refresh = team_setting.max_keyword_refresh = 0
        profile = dict(farm_profile="hollow", formation_number=FORMATION_NUMBER, lineup_actions=[])
    m = Mirror(team_setting, team_num=team_setting.team_number)
    if dyehouse:
        mirror_teams.configure_noir(m, profile, faust, push=team_num == 3 and args.mode == "endless_15f",
                                    fresh=not (resume or args.resume_in_place or args.start_floor),
                                    managed=cfg.set_win_size == 1440 and managed_display.matches(args.display),
                                    saved=saved)
    if args.mode == "endless_15f":
        from module.expert.policy_gate import PolicyGate

        gate = PolicyGate(memory_path=getattr(getattr(m, "expert_advisor", None), "memory_path", None))
        version = read_json(gate.state_path).get("current_version")
        if type(version) is int and version > 0:
            profile["policy_version"] = version
    if hollow:
        _attach_hollow_farm(m, out_dir, profile["lineup_actions"])
    m.hard_mode = args.mode != "farm_normal"
    m.endless_mode = args.mode == "endless_15f"
    m.hard_reward_eligible = m.hard_mode
    m.mirror_map.hard_mode = m.hard_mode
    m.expert_advisor.hard_mode = m.hard_mode
    m.expert_advisor.health_gate.use_starlight = False
    m.shop.expert_advisor = m.expert_advisor
    m.shop.farm_hard = args.mode == "farm_hard"
    m.shop.endless_rich_shop = args.mode == "endless_15f"
    m.shop.hollow_farm = hollow
    if m.shop.farm_hard and not hollow:
        m.expert_advisor.dual_farm = True
        profile["farm_policy"] = "dual-v4"
        m.expert_advisor.long_pack_floors = mirror_decisions.recent_farm_boss_costs(out_dir, team_num)
    m.expert_advisor.hollow_farm = hollow
    m.expert_advisor.noir_push = team_num == 3 and m.endless_mode and not hollow
    m.managed_formation = not hollow
    if not hollow and m.shop.second_system and m.shop.second_system_setting == 1:
        m.expert_advisor.secondary_archetype = m.shop.second_system_select
    m.settle_on_hopeless = True
    restore_event_advisor = None
    if getattr(args, "event_advisor", True):
        try:
            from module.expert.event_advisor import EventAdvisor, install_event_advisor

            restore_event_advisor = install_event_advisor(
                EventAdvisor(cache_path=m.expert_advisor.memory_path.parent / "event_cache.json")
            )
        except Exception as exc:
            logging.warning("安装本地事件顾问失败（已忽略）: %s", exc)
    advisor_source = None
    trial_sources = []
    if resume:
        m.entry_starlight = resume["entry_starlight"]
        if resume.get("calendar_win_rate"):
            m.expert_advisor.keep_verified_selection = lambda frame: recovery.calendar_board.keep_selection(
                args.recover_from, out_dir, resume, args.display, frame)
        if resume.get("aim_stop") or resume.get("tiger_pair") or resume.get("blood_five"):
            m.expert_advisor.resume_assigned_turn = ("1/1" if resume.get("tiger_pair") else "1/3", str(resume["last_wave_turn"][2]))
        if resume.get("sapling_stop") or resume.get("aim_stop"):
            m.expert_advisor.skip_morositas_floor = resume["floor"]
        m.shop.skip_skill_floor = resume.get("skip_skill_floor")
        if resume.get("timeout_shop_slots") and resume.get("resumed_scene") == "mirror_map":
            m.shop.paid_shop_floor = resume["floor"]
            _emit(f"[RECOVERY] 商店已返回地图，经费 {resume['map_coins']}，不推断治疗结果，不重复交易")
        if resume.get("resumed_scene") == "shop" and type(resume.get("paid_shop_balance")) is int:
            m.shop.paid_shop_floor = resume["floor"]
            if resume.get("fusion_stop"):
                m.shop.exit_only_floor = resume["floor"]
                _emit("[RECOVERY] 原店只核实免费赠品及余额" if "bonus_stars" in resume
                      else "[RECOVERY] 原店等待核对材料确认" if pending_charge
                      else "[RECOVERY] 已确认原店和扣款，合成结果未知，直接离店")
            if resume.get("heal_unconfirmed"):
                _emit("[RECOVERY] 治疗无回执，经费和技能栏已核对，不重复交易")
        if stop_only:
            if not recovery._restore_history(m.expert_advisor, saved):
                raise recovery.RecoveryDenied("止损前无法核实原局账本")
            advisor_source = resume["source"]
        elif occupied.restore(m.expert_advisor, args.recover_from, out_dir, resume):
            advisor_source = resume["source"]
            _emit(f"[RECOVERY] restored advisor history from {advisor_source}")
        elif (resume.get("tiger_reload") or resume.get("noir_deployment") or resume.get("noir_opening") or resume.get("repair") or resume.get("fusion_stop") or resume.get("hollow_restart") or resume.get("defeat_retry") or resume.get("solo_stop")
              or resume.get("charge_status_remaining") or resume.get("blood_five") or resume.get("tiger_pair") or resume.get("final_victory") or resume.get("boss_map") or resume.get("crab_six") or resume.get("calendar_six") or "pack_left" in resume):
            raise recovery.RecoveryDenied("中断后无法恢复原局账本，停止操作")
        if resume.get("hollow_controls"):
            if not advisor_source:
                raise recovery.RecoveryDenied("无法恢复九队首领战前记录")
            m.farm_strategy.restore_unassigned(resume)
        elif resume.get("hollow_restart") and resume.get("resumed_scene") == "mirror_map":
            from tasks.mirror.hollow_farm import TrialStopped

            rows = mirror_decisions.compact_decisions(args.recover_from.parent / resume["original_farm"])
            try:
                m.farm_strategy.restore_first_boss(resume, rows[-1].get("last_route") if rows else None)
            except TrialStopped as exc:
                raise recovery.RecoveryDenied(str(exc)) from exc
        # An interrupted late boss should get the monitored clash controller on re-entry.
        if args.start_floor >= 5 and not resume.get("event_stop"):
            m._force_extreme_next_battle = True
    elif (args.resume_in_place and args.mode == "endless_15f" and team_num in (2, 3) and args.starlight_preset == "full_3"
          and out_dir.parent.resolve() == (ROOT / "logs/ops/mirror_loop").resolve()):
        history = recovery.restore_reload(m.expert_advisor, out_dir, args.start_floor, team=team_num) if reload_requested else None
        if history:
            advisor_source = history["source"]
            modules_before = history["modules_before"]
            m.entry_starlight = history["entry_starlight"]
            m.shop.skip_skill_floor = history["skip_skill_floor"]
            _emit(f"[RELOAD] restored opening and advisor history from {advisor_source}")
        elif (m.shop.system, m.expert_advisor.secondary_archetype) in (("bleed", "charge"), ("charge", "tremor")):
            from scripts.ops.trial_history import restore_trials

            trial_sources = restore_trials(m.expert_advisor, out_dir, args.start_floor, team=team_num)
            _emit(f"[RELOAD] 仅恢复已核实苦难记录 {trial_sources or '无匹配'}")
    m.observe_receipt = lambda shot: capture_receipt(m, out_dir, shot)
    if args.mode == "endless_15f" and args.starlight_preset == "full_3" and args.team in (2, 3):
        from scripts.ops.mirror_credit import moved_award

        m.observe_offer = lambda shot: capture_offer(out_dir, shot) if m.floor == 15 else None
        m.review_moved_award = lambda first: moved_award(m, out_dir, first, auto)
    if args.mode == "farm_hard" and (resume or not args.start_floor):
        m.observe_offer = lambda shot: capture_offer(out_dir, shot)
        if managed_display.matches(args.display):
            m.decline_extension = lambda: recovery.decline_farm_extension(m, auto, expected=farm_prompt)
    m._entry_starlight_shot_path = str(out_dir / "starlight_entry.png")
    if int(args.start_floor) > 0:
        m.floor = int(args.start_floor)
        m.mirror_map.refresh_floor(m.floor)

    m.progress_heartbeat = ProgressHeartbeat(
        out_dir / "last_progress.json",
        mirror_latest_path=ROOT / "logs" / "ops" / "latest_progress.json",
        modules_before=modules_before,
    )
    m.progress_heartbeat.mark_progress("start", floor=m.floor, detail="Cycle started")
    battle_events: list[dict[str, Any]] = []
    m.expert_advisor.decision_ledger = mirror_decisions.DecisionLedger(out_dir)
    if args.mode == "endless_15f" and args.starlight_preset == "full_3":
        m.expert_advisor.mass_revives, m.expert_advisor.pack_retries = mirror_decisions.recent_pack_history(
            out_dir, args.team, long_pack_floors=m.expert_advisor.long_pack_floors if team_num in (2, 3) else None,
            proven_reruns=getattr(m.expert_advisor, "proven_reruns", None),
            final_event_timeouts=getattr(m.expert_advisor, "final_event_timeouts", None),
        )

    gift_systems = [m.shop.system] + ([m.shop.second_system_select] if m.shop.second_system else [])
    provisional_summary = {
        **profile,
        "gift_systems": gift_systems,
        "recovery": resume,
        "advisor_source": advisor_source,
        "trial_sources": trial_sources,
        "trial_ledger": dict(m.expert_advisor.trial_ledger),
        "owned_gifts": list(m.expert_advisor.owned_gifts),
        "entry_starlight": m.entry_starlight,
        "mode": args.mode,
        "team": team_num,
        "start_floor": int(args.start_floor),
        "max_floor": int(args.start_floor),
        "opening_cost": opening_cost,
        "outcome": "running",
        "elapsed_sec": 0.0,
        "battle_total_time": 0.0,
        "starlight_preset": args.starlight_preset,
        "modules_before": modules_before,
        "modules_after": None,
        "modules_consumed": None,
        "error_detail": None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(out_dir / "cycle_summary.json", provisional_summary)

    def persist_fights():
        # A Linux in-place reload retires the previous runner between scenes,
        # before its normal terminal report. Save once per dispatch, never per frame.
        provisional_summary.update(battle_events=battle_events, battle_total_time=round(m.battle_total_time, 2))
        write_json(out_dir / "cycle_summary.json", provisional_summary)

    from scripts.ops.mirror_endurance import resumed_boss_node

    retry_remaining = resume["retry_remaining"] if resume and resume.get("defeat_retry") else None
    watch_battles(m, battle_events, on_record=persist_fights if args.mode == "endless_15f" or hollow else None,
                  retry_remaining=retry_remaining if retry_remaining is not None else _same_fight_budget(resume, saved),
                  resumed_node=resumed_boss_node(resume, saved, advisor_source), resume_fish=bool(resume and resume.get("fish_ready")))
    def check_opening(value):
        if debit_balance is not None and value != debit_balance:
            raise recovery.RecoveryDenied("加护页与五层入口星芒不一致，停止选择加成")
        return recovery.record_opening(
            provisional_summary, value, out_dir, args.display,
            resuming=bool(resume or args.resume_in_place or args.start_floor),
        )
    m.check_opening = check_opening
    telemetry_path = m.expert_advisor.memory_path.parent / "telemetry" / "battle_telemetry.jsonl"
    telemetry_start_offset = telemetry_path.stat().st_size if telemetry_path.is_file() else 0

    deadline = time.monotonic() + float(args.max_minutes) * 60.0
    orig_take = auto.take_screenshot
    orig_get_floor = mirror_module.get_floor
    orig_back_menu = mirror_module.back_init_menu

    capture_frame = _CycleCapture(auto, socket_path)

    def guarded_take(*a, **kw):
        recovery.save_advisor_changes(m.expert_advisor, provisional_summary, out_dir)
        # Perception fallback handlers can catch a dispatch exception.
        if repeated_stall(battle_events):
            raise RepeatedBattleStall(f"floor={m.floor} consecutive_stalls=2")
        if battle_events and battle_events[-1].get("deadline_reached"):
            raise BattleDeadlineReached(f"floor={m.floor} deadline reached")
        if time.monotonic() >= deadline:
            raise _CycleTimeout(f"max_minutes={args.max_minutes} reached")
        shot = capture_frame(*a, **kw)
        if hollow and getattr(m, "_battle_budget", None) is not None:
            m.farm_strategy.sample_playback(shot, budget=m._battle_budget)
        if getattr(m, "_awaiting_farm_total", False):
            capture_delayed_total(m, out_dir, shot)
        return shot

    def guarded_get_floor(previous_floor: int = 0, setting_assets: str = "mirror/road_in_mir/setting_assets.png") -> int:
        hf = _ocr_header_floor()
        if hf > 0:
            return hf
        rf = orig_get_floor(previous_floor, setting_assets)
        return rf if rf > 0 else max(1, (previous_floor or 0) + 1)

    def guarded_back_menu(*a, **kw):
        kw["allow_restart"] = False
        kw["preserve_mirror_checks"] = True
        return orig_back_menu(*a, **kw)

    orig_select_battle_team = mirror_module.select_battle_team

    def guarded_select_battle_team(num: int, *a, **kw):
        ok = orig_select_battle_team(num, *a, **kw)
        if ok and not hollow and (getattr(args, "capture_team_code", True) or args.mode in ("farm_hard", "endless_15f")):
            order = [team_setting.sinner_order.index(rank) + 1 for rank in range(1, 13)]
            if int(num) != team_setting.team_number or not _try_capture_and_audit_team_code(
                    int(num), display=args.display, out_dir=out_dir, required_order=order, required_faust=faust,
                    migrate_noir=(num == 3 and not (resume or args.resume_in_place or args.start_floor))):
                raise recovery.RecoveryDenied("未核实原编队、出战顺序或 E.G.O，未提交队伍")
        return ok

    auto.take_screenshot = guarded_take
    mirror_module.get_floor = guarded_get_floor
    mirror_module.back_init_menu = guarded_back_menu
    mirror_module.select_battle_team = guarded_select_battle_team

    max_floor_seen = max(0, int(args.start_floor))
    orig_refresh = m.mirror_map.refresh_floor

    def tracked_refresh(fl, *a, **kw):
        nonlocal max_floor_seen
        if fl and int(fl) > max_floor_seen:
            max_floor_seen = int(fl)
        return orig_refresh(fl, *a, **kw)

    m.mirror_map.refresh_floor = tracked_refresh

    outcome = "completed"
    error_detail = ""
    settlement = None
    controller = None
    if (game and args.mode == "endless_15f" and args.starlight_preset == "full_3"
            and args.team in (2, 3) and out_dir.parent == ROOT / "logs/ops/mirror_loop"):
        from scripts.ops.mirror_stop import Settlement
        controller = Settlement(auto, out_dir, args.display, game, m.progress_heartbeat)
        controller.prior = previous_exit
        m.expert_advisor.loss_controller = controller
    _emit(
        f"[CYCLE_START] mode={args.mode} team={team_num} preset={args.starlight_preset} "
        f"opening_cost={opening_cost} gift_systems={'+'.join(gift_systems)} observe_gift={bool(args.observe_gift)} "
        f"modules_before={modules_before} max_minutes={args.max_minutes}"
    )
    try:
        if resume and resume.get("noir_deployment"):
            mirror_noir_deployment.retain(m, resume)
        elif resume and (resume.get("noir_opening") or resume.get("occupied") or resume.get("tiger_reload")):
            (mirror_noir_node if resume.get("noir_opening") else noir).enter(m, auto, args.recover_from, out_dir, resume, args.display)
        if resume and resume.get("charge_status_remaining"):
            mirror_victory.wait_for_registration(controller)
            charge_status.acknowledge(controller, args.recover_from, resume)
        if resume and resume.get("final_victory"):
            mirror_victory.wait_for_registration(controller)
            mirror_victory.acknowledge(controller, m, auto)
        if stop_only:
            from module.expert.extreme_battle import hopeless_settle
            hopeless_settle(args.start_floor, controller, marker=resume["last_wave_turn"])
            raise recovery.RecoveryDenied("止损证据不足，不发战斗或结算输入")
        if pending_charge:
            preview, dialog, shape, game = pending_charge
            if shape in ("bonus", "mist"):
                def verify_bonus():
                    recovery.verify_charge_owner(game)
                    if not 0 <= time.time() - resume["pause_at"] <= 1800:
                        raise recovery.RecoveryDenied("原店赠品已超过续局时限")

                if shape == "mist":
                    m.shop.finish_pending_mist(m.floor, dialog, resume["paid_shop_balance"], resume["bonus_stars"],
                                               check_owner=verify_bonus)
                else:
                    name = "返利礼券" if resume.get("rebate_bonus") else "天使所私" if resume.get("poise_bonus") else "翻新的商品"
                    m.shop.finish_pending_reward(m.floor, dialog, resume["paid_shop_balance"], bonus=name,
                                                 check_owner=verify_bonus)
            else:
                m.shop.finish_pending_charge(m.floor, preview, dialog, shape, bonus_only=bool(resume.get("charge_bonus")),
                                             check_owner=lambda: recovery.verify_charge_owner(game))
        if hollow:
            from tasks.mirror.hollow_farm import TrialStopped

            try:
                res_ok = bool(m.run())
            except TrialStopped as exc:
                _emit(f"[HOLLOW] {exc}")
                provisional_summary.update(outcome="hollow_unverified", error_detail=str(exc), max_floor=m.floor,
                                           elapsed_sec=round(time.monotonic() - run_t0, 2))
                write_json(out_dir / "cycle_summary.json", provisional_summary)
                review_cycle(out_dir, provisional_summary)
                _finalize_policy_and_postmortem(out_dir, args, m)
                return 22
        else:
            if retry_remaining is not None:
                # ExtremeBattle must still see two labelled controls and recheck
                # after selection. Never route a missed retry to generic clicks.
                fresh, rc = recovery.inspect_screen(display=args.display, no_save=True, quiet=False)
                game = recovery.current_game_start()
                if (rc or not recovery.matches_retry_page(fresh, m.floor, args.display) or not game
                        or game > resume["started_at"] or not m.expert_advisor.is_enabled or not m.hard_mode):
                    raise recovery.RecoveryDenied("重试前未核实同一游戏和原战败页")
                if m._dispatch_fight() or not battle_events or battle_events[-1]["stalled"]:
                    raise RepeatedBattleStall("未核实新战局完成，保留现场")
            res_ok = bool(m.run())
        max_floor_seen = max(max_floor_seen, int(getattr(m, "floor", 0) or 0))
        if getattr(m, "oscillation_abort_reason", None):
            outcome = f"stuck_oscillation:{m.oscillation_abort_reason}"
        elif getattr(m, "_request_forfeit_settle", False):
            outcome = "hopeless_settled" if res_ok else "hopeless_forfeit_failed"
        elif not res_ok:
            outcome = "forfeited"
    except HopelessSettle as exc:
        try:
            if not controller or exc.floor != m.floor or not m.settle_on_hopeless:
                raise recovery.RecoveryDenied("止损控制器或战斗楼层不一致")
            _emit(f"[HopelessSettle] {exc}")
            settlement = controller.finish(exc, m.entry_starlight)
            m.confirmed_starlight = controller.total
            outcome = "hopeless_settled"
        except Exception as failure:
            raise recovery.RecoveryDenied(f"自动止损已停止，禁止重复领取：{failure}") from failure
    except RepeatedBattleStall as exc:
        outcome = "stuck_repeated_battle"
        error_detail = str(exc)
    except BattleDeadlineReached as exc:
        outcome = "stuck_battle_timeout"
        error_detail = str(exc)
    except _CycleTimeout as exc:
        outcome = "timeout"
        error_detail = str(exc)
    except _DisplayLostError as exc:
        outcome = "display_lost"
        error_detail = str(exc)
    except MirrorMaintenanceError as exc:
        outcome = "maintenance"
        error_detail = str(exc)
    except recovery.RecoveryDenied:
        # Leave the blocked opening untouched. The exclusive caller writes the stop report.
        raise
    except Exception as exc:
        outcome = f"exception:{type(exc).__name__}" if socket_path.exists() else "display_lost"
        error_detail = str(exc)
    finally:
        auto.take_screenshot = orig_take
        mirror_module.get_floor = orig_get_floor
        mirror_module.back_init_menu = orig_back_menu
        mirror_module.select_battle_team = orig_select_battle_team
        if restore_event_advisor is not None:
            restore_event_advisor()

    # Never send lobby or settlement input after a terminal capture failure.
    if capture_frame.failure:
        outcome, error_detail = "display_lost", capture_frame.failure
    interrupted_at = time.time() if outcome in recovery.INTERRUPTED else None
    max_floor_seen = max(max_floor_seen, int(getattr(m, "floor", 0) or 0))
    blocked_road = outcome.startswith("stuck_oscillation:") and getattr(m, "_last_scene_name", None) == "search_road"
    if settlement:
        modules_after, stam_after_cur, stam_after_max, shot = read_lobby_resources()
        if shot is not None:
            shot.save(out_dir / "lobby_after.png")
        if modules_after != modules_before - settlement["cost"]:
            raise recovery.RecoveryDenied("已有止损回执，大厅余额待核实，禁止重复扣款")
    elif _hold_boss_at_cutoff(provisional_summary, battle_events, out_dir, max_floor_seen,
                              getattr(m, "entry_starlight", None), outcome):
        # Lobby navigation would reset every wave of the live boss.
        modules_after, stam_after_cur, stam_after_max = None, None, None
        _emit(f"[TIMEOUT] 第{max_floor_seen}层战斗仍推进，本段到时原地停止，等待核验同一战斗")
    elif (outcome == recovery.FUSION_STOP or blocked_road or mirror_noir_deployment.hold(profile, outcome, error_detail)) and socket_path.exists():
        # An unresolved map or fusion may still have a modal. Do not let the
        # return-to-lobby routine press Escape or dismiss it.
        shot = auto.take_screenshot(gray=False)
        if shot is not None:
            shot.save(out_dir / "unverified_after.png")
        modules_after, stam_after_cur, stam_after_max = None, None, None
    elif outcome not in {"display_lost", "stuck_repeated_battle", "stuck_battle_timeout"} and socket_path.exists():
        time.sleep(1.0)
        modules_after, stam_after_cur, stam_after_max, _ = _lobby_snapshot(out_dir, "after")
    else:
        modules_after, stam_after_cur, stam_after_max = None, None, None

    t_metrics = _summarize_telemetry_slice(telemetry_path, telemetry_start_offset)
    entry_sl = getattr(m, "entry_starlight", None)
    f1_sl = getattr(m, "floor1_starlight", None)
    last_sl = getattr(m, "last_map_starlight", None)
    net_sl = (last_sl - entry_sl) if (last_sl is not None and entry_sl is not None) else None

    health_report = None
    try:
        health_report = m.expert_advisor.evaluate_floor_health(max(1, max_floor_seen))
    except Exception:
        pass

    summary = {
        **profile,
        **({"early_settlement": settlement} if settlement else {}),
        "gift_systems": gift_systems,
        "recovery": resume,
        "advisor_source": advisor_source,
        "trial_sources": trial_sources,
        "interrupted_at": interrupted_at,
        "start_floor": args.start_floor,
        "mode": args.mode,
        "team": team_num,
        "starlight_preset": args.starlight_preset,
        "opening_bonus": opening_bonus,
        "opening_cost": opening_cost,
        "observe_gift": bool(args.observe_gift),
        "modules_before": modules_before,
        "modules_after": modules_after,
        "stamina_before": f"{stam_cur}/{stam_max}" if stam_cur is not None else None,
        "stamina_after": f"{stam_after_cur}/{stam_after_max}" if stam_after_cur is not None else None,
        "entry_starlight": entry_sl,
        "starlight_after": getattr(m, "confirmed_starlight", None),
        "floor1_starlight": f1_sl,
        "last_map_starlight": last_sl,
        "net_starlight_est": net_sl,
        "max_floor": max_floor_seen,
        "pass_coins": getattr(m, "pass_coins", None),
        "outcome": outcome,
        "error_detail": error_detail,
        "elapsed_sec": round(time.monotonic() - run_t0, 2),
        "battle_total_time": round(float(getattr(m, "battle_total_time", 0.0) or 0.0), 2),
        "shop_total_time": round(float(getattr(m, "shop_total_time", 0.0) or 0.0), 2),
        "event_total_time": round(float(getattr(m, "event_total_time", 0.0) or 0.0), 2),
        "find_road_total_time": round(float(getattr(m, "find_road_total_time", 0.0) or 0.0), 2),
        "owned_gifts": list(getattr(m.expert_advisor, "owned_gifts", []) or []),
        "trial_ledger": dict(getattr(m.expert_advisor, "trial_ledger", {}) or {}),
        "health_gate": health_report,
        "telemetry": t_metrics,
        "battle_events": battle_events,
        "floor_decisions": mirror_decisions.compact_decisions(out_dir),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(out_dir / "cycle_summary.json", summary)
    _emit(f"[CYCLE_SUMMARY] {json.dumps(summary, ensure_ascii=False)}")

    review_cycle(out_dir, summary)
    if outcome in {"completed", "hopeless_settled"} and modules_after is not None:
        from scripts.ops.box_sync import enqueue_after
        enqueue_after("mirror")
    handoff_pkt = build_handoff_packet(
        mode=args.mode,
        outcome=outcome,
        reason=error_detail or getattr(m, "oscillation_abort_reason", "") or "",
        max_floor=max_floor_seen,
        elapsed_sec=summary["elapsed_sec"],
        battle_total_time=summary["battle_total_time"],
        telemetry=t_metrics,
        health_gate=health_report if isinstance(health_report, dict) else (
            health_report.to_dict() if hasattr(health_report, "to_dict") else {}),
        last_progress=m.progress_heartbeat.snapshot() if m.progress_heartbeat else {},
        last_battle=battle_events[-1] if battle_events else None,
        transitions=list(m.progress_heartbeat.transitions) if m.progress_heartbeat else [],
        forensic_image_path=getattr(m, "last_forensic_image_path", None),
    )
    write_handoff_packet(out_dir / "handoff_packet.json", handoff_pkt)
    write_handoff_packet(ROOT / "logs" / "ops" / "latest_handoff_packet.json", handoff_pkt)

    # POLICY_GATE_HOOK
    _finalize_policy_and_postmortem(out_dir, args, m)

    return 0 if outcome in {"completed", "hopeless_settled"} else 1


if __name__ == "__main__":
    sys.exit(main())
