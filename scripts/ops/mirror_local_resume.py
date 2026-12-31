"""Revalidate interrupted Mirror runs inside the existing coordinator's exclusive tick.

A model recommendation, a git change or elapsed time alone cannot authorize gameplay.
The child repeats the scene checks under the normal runner lock.
"""

from __future__ import annotations

import fcntl
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.ops import mirror_input_guard as inputs
from scripts.ops import mirror_noir_opening as opening
from scripts.ops import mirror_recovery as recovery
from scripts.ops import mirror_review as review
from scripts.ops.mirror_state import read_json

_BUSY = (
    "user_stop",
    "stop",
    "stop_reason",
    "pause_requested",
    "request_id",
    "accepted_at",
    "dispatch_id",
    "analyst_dispatched_at",
    "recover_from",
)
_BATTLE = ("module/expert/extreme_battle.py", "scripts/ops/mirror_calendar.py", "scripts/ops/mirror_stalled_board.py")
_OPENING = (
    "scripts/ops/mirror_noir_opening.py",
    "scripts/ops/mirror_noir_node.py",
    "scripts/ops/mirror_noir_deployment.py",
    "tasks/mirror/noir_lineup.py",
)
_CHECKS = ("scripts/ops/mirror_recovery.py", "scripts/ops/run_mirror_cycle.py", "scripts/ops/mirror_endurance.py")
_ERRORS = (
    recovery.RecoveryDenied,
    OSError,
    TypeError,
    ValueError,
    AttributeError,
    KeyError,
    IndexError,
    subprocess.SubprocessError,
)


def repair_version(loop, original, kind):
    """A new timer tick or an unrelated commit is not a repair."""
    if not re.fullmatch(r"[a-f0-9]{40}", str(original)):
        return None

    def git(*args):
        return loop._run([*loop.GIT, *args], timeout=10)

    current = git("rev-parse", "HEAD")
    head = current.stdout.strip()
    if current.returncode or head == original or not re.fullmatch(r"[a-f0-9]{40}", head):
        return None
    relevant = _BATTLE if kind in ("calendar_six", "crab_six") else _OPENING
    if kind in ("tiger_pair", "tiger_reload", "blood_five"):
        gate = {"tiger_pair": "scripts/ops/noir_tiger.py", "tiger_reload": "scripts/ops/noir_rejoin.py",
                "blood_five": "scripts/ops/noir_five.py"}[kind]
        if kind == "blood_five" and git("diff", "--quiet", original, head, "--", "module/expert/battle_receipts.py").returncode != 1:
            return None
        relevant = (*_BATTLE, gate, "module/expert/battle_receipts.py")
        if (git("rev-parse", "origin/linux-support").stdout.strip() != head
                or git("diff", "--quiet", original, head, "--", gate).returncode != 1):
            return None
    if kind == "charge_status":
        relevant = ("scripts/ops/mirror_charge_status.py", "module/expert/screen_state.py")
    if (
        git("merge-base", "--is-ancestor", original, head).returncode
        or git("diff", "--quiet", head, "--", "scripts/ops", "tasks/mirror", "module/expert").returncode
        or git("diff", "--quiet", original, head, "--", *relevant, *_CHECKS).returncode != 1
    ):
        return None
    return head


def _evidence(loop, state, source, saved, *, stalled):
    case = read_json(source / "review-case.json")
    cycle = read_json(source / "cycle_review.json")
    if (
        source.parent != loop.LOOP_DIR
        or not re.fullmatch(r"run_\d{8}_\d{6}", source.name)
        or source.is_symlink()
        or any(
            (source / name).is_symlink()
            for name in ("review-case.json", "cycle_summary.json", "cycle_review.json", "last_progress.json")
        )
        or any(state.get(k) for k in _BUSY)
        or saved.get("mode") != "endless_15f"
        or saved.get("starlight_preset") != "full_3"
        or saved.get("modules_after") is not None
        or saved.get("starlight_after") is not None
        or type(saved.get("modules_before")) is not int
        or saved["modules_before"] < 20
        or type(saved.get("entry_starlight")) is not int
        or saved["entry_starlight"] < 1100
        or not isinstance(cycle.get("review"), list)
        or any(cycle.get(k) != saved[k] for k in ("mode", "team", "max_floor", "outcome"))
        or not case.get("commit")
        or case["commit"] != state.get("commit_at_launch")
        or case.get("run") != source.name
        or cycle.get("run") != source.name
        or case.get("issue") != review.issue_key(saved)
        or case.get("outcome") != saved["outcome"]
        or case.get("max_floor") != saved["max_floor"]
        or case.get("battles") != (saved.get("battle_events") or [])
        or case.get("detail") != str(saved.get("error_detail") or "")[:500]
        or not review.replay_case(case)
    ):
        return False
    if stalled:
        return (
            case.get("expected") == "STALLED"
            and case.get("resume_checked") is False
            and state.get("previous_issue") == case["issue"]
            and state.get("wait_reason") == opening.MISMATCH
            and type(case.get("prior_strikes")) is int
            and case["prior_strikes"] >= 0
            and state.get("infra_strikes") == case["prior_strikes"] + 1
        )
    return case.get("expected") == "HANDOFF"


def _reviewed(loop, state, source, bundle, *, allow_fallback):
    if (
        not bundle
        or bundle.parent.name != state.get("ticket")
        or not bundle.is_file()
        or bundle.is_symlink()
        or bundle.parent.is_symlink()
        or bundle.with_name("review.json").exists()
        or bundle.with_name("review.json").is_symlink()
        or bundle.with_name("local-review.json").is_symlink()
    ):
        return False
    local = read_json(bundle.with_name("local-review.json"))
    digest = state.get("triage_digest")
    if digest:
        return digest == loop._triage_digest(local, source.name)
    # Local inference can be unavailable. Only a matching deterministic receipt
    # plus the independently replayed native case can take the repair path.
    return (
        allow_fallback
        and local.get("run") == source.name
        and local.get("mode") == state.get("triage_mode") in ("deterministic", "deterministic-fallback")
        and not loop._triage_digest(local, source.name)
    )


def _available(loop, state, games, display):
    from scripts.ops.inspect_screen import _managed_probe_display

    return (
        loop.load_state() == state
        and loop.wd.scan_procs() == ([], games)
        and loop.game_in_loop_scope(games)
        and _managed_probe_display() == display
        and not loop._farm_unit_active()
        and loop._runner_slot_available()
    )


def _probe(source, info, display, kind):
    from scripts.ops import mirror_calendar, mirror_noir_deployment, mirror_stalled_board

    with TemporaryDirectory(prefix="aalc-return-") as folder:
        out = Path(folder)
        if kind == "tiger_reload":
            from scripts.ops import noir_rejoin

            return noir_rejoin.probe(source, out, info, display)
        if kind == "tiger_pair":
            from scripts.ops import noir_tiger

            return noir_tiger.verify(source, out, info, display, live=False)
        if kind == "blood_five":
            return recovery.five.verify(source, out, info, display, live=False)
        if kind == "calendar_six":
            return mirror_calendar.verify(source, out, info, display, live=False)
        if kind == "crab_six":
            return mirror_stalled_board.verify_final_crab(source, out, info, display, live=False)
        initial, code = recovery.inspect_screen(display=display, no_save=True)
        if code:
            return False
        gate = mirror_noir_deployment if kind == "noir_deployment" else opening
        return gate.verify(source, info, initial, out, display)


def _repair(loop, state, source, bundle, saved, games, display, *, stalled):
    from scripts.ops import daily_schedule, mirror_repair

    if (state.get("local_recovery") or {}).get("source") == source.name or not _evidence(
        loop, state, source, saved, stalled=stalled
    ):
        return False

    def current():
        return (
            _available(loop, state, games, display)
            and mirror_repair._files(source, True)[-1:] == [source]
            and (stalled or _reviewed(loop, state, source, bundle, allow_fallback=True))
            and saved == read_json(source / "cycle_summary.json")
        )

    if not current():
        return False
    mode, team, preset = saved["mode"], saved["team"], saved["starlight_preset"]
    # Never acquire the runner slot for the child. Release the passive check's
    # lock before launch. The outer loop lock remains held by the coordinator.
    with daily_schedule.RUNNER.open("a") as slot:
        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = recovery.checkpoint(source, mode, team, preset)
        kinds = [k for k in ("blood_five", "tiger_reload", "tiger_pair", "calendar_six", "crab_six", "noir_deployment", "noir_opening") if info.get(k)]
        if (
            len(kinds) != 1
            or info.get("repair")
            or info.get("source") != source.name
            or (info.get("mode"), info.get("team"), info.get("preset")) != (mode, team, preset)
            or info.get("floor") != saved["max_floor"]
            or type(info.get("attempt")) is not int
            or not 1 <= info["attempt"] <= recovery.MAX_SAME_FLOOR
            or any(info.get(k) != saved[k] for k in ("modules_before", "entry_starlight"))
        ):
            return False
        kind = kinds[0]
        version = repair_version(loop, state["commit_at_launch"], kind)
        if (
            not version
            or not inputs.idle(display)
            or not current()
            or not _probe(source, info, display, kind)
            or not inputs.idle(display)
            or recovery.checkpoint(source, mode, team, preset) != info
            or not _evidence(loop, state, source, saved, stalled=stalled)
            or repair_version(loop, state["commit_at_launch"], kind) != version
        ):
            return False
    if not current():
        return False
    # Evidence describes a request, never a successful turn or a reset.
    candidate = dict(
        state,
        recover_from=str(source),
        local_recovery=dict(
            source=source.name,
            kind=kind,
            attempt=info["attempt"],
            floor=info["floor"],
            previous=state["commit_at_launch"],
            verified_version=version,
            result="requested",
        ),
    )
    if not loop._launch_runner(candidate):
        return False
    candidate["local_recovery"]["target"] = Path(candidate["run_dir"]).name
    state.update(candidate)
    state.pop("recover_from", None)
    state.pop("wait_reason", None)
    loop.save_state(state)
    loop.log(f"本地核实同局修复，已请求第 {info['floor']} 层第 {info['attempt']} 次接回，待验证推进")
    return True


def pending(loop, state, bundle=None, *, stalled=False):
    """Preserve existing panel recovery. Never promote an uncertain live screen."""
    from scripts.ops.inspect_screen import _managed_probe_display

    try:
        source = Path(state.get("run_dir") or "")
        if (
            state.get("phase") != ("STALLED" if stalled else "WAIT_RESOURCES")
            or source.parent != loop.LOOP_DIR
            or source.is_symlink()
            or any(state.get(k) for k in _BUSY)
            or loop.load_state() != state
        ):
            return False
        saved = loop.latest_summary(state) or {}
        outcome = saved.get("outcome")
        noir = opening.stopped(saved)
        tiger = (outcome == "stuck_repeated_battle" and saved.get("max_floor") == 14
                 and saved.get("team") == 3 and recovery._selected_pack(source, 14) == "插翅虎")
        repair = noir or tiger or recovery.five.candidate(saved) or (
            outcome == "stuck_repeated_battle"
            and saved.get("max_floor") == 15
            and saved.get("team") == 3
            and ((saved.get("recovery") or {}).get("noir_deployment") or (saved.get("recovery") or {}).get("boss_map"))
        )
        if stalled:
            if not noir:
                return False
        elif (not noir and outcome not in ("stuck_stale_heartbeat", "stuck_repeated_battle")) or not _reviewed(
            loop, state, source, bundle, allow_fallback=bool(repair)
        ):
            return False
        runners, games = loop.wd.scan_procs()
        if runners or len(games) != 1 or not loop.game_in_loop_scope(games) or not loop._runner_slot_available():
            return False
        display = _managed_probe_display()
        if not display:
            return False
        if repair:
            if not stalled and (state.get("last_bundle") != str(bundle) or bundle.parent.parent != loop.LOOP_DIR):
                return False
            return _repair(loop, state, source, bundle, saved, games, display, stalled=stalled)
        info = recovery.checkpoint(source, "endless_15f", saved.get("team"), "full_3")
        ready = (
            recovery.pending_sapling_ready(info, display)
            if info.get("sapling_stop")
            else info.get("event_stop") and recovery.pending_event_ready(info, display)
        )
        if (
            not ready
            or _managed_probe_display() != display
            or loop.wd.scan_procs() != ([], games)
            or not loop.game_in_loop_scope(games)
            or loop.load_state() != state
            or not _reviewed(loop, state, source, bundle, allow_fallback=False)
        ):
            return False
    except _ERRORS as exc:
        if isinstance(exc, recovery.RecoveryDenied):
            return False
        loop.log(f"本地接回未核实，保留现场 ({type(exc).__name__})")
        return False
    state["recover_from"] = str(source)
    if loop._launch_runner(state):
        state.pop("wait_reason", None)
        loop.save_state(state)
        label = "光之树苗" if info.get("sapling_stop") else "事件判定"
        loop.log(f"{label}面板已出现，交回同局第 {info['floor']} 层，启动后再次核实")
        return True
    state.pop("recover_from", None)
    return False


def note_progress(loop, state):
    """Observe the existing runner only. No timer, screen input or retry accounting."""
    from module.expert.battle_evidence import valid_battle_budget, valid_marker
    from scripts.ops.mirror_endurance import carried_budget

    request = state.get("local_recovery")
    if not isinstance(request, dict) or request.get("result") != "requested":
        return
    try:
        run = Path(state["run_dir"])
        if (
            run.parent != loop.LOOP_DIR
            or run.name != request["target"]
            or run.is_symlink()
            or state["commit_at_launch"] != request["verified_version"]
        ):
            return
        summary = read_json(run / "cycle_summary.json")
        receipt = read_json(run / "recovery.json")
        source = run.parent / request["source"]
        if (
            not re.fullmatch(r"run_\d{8}_\d{6}", source.name)
            or source.parent != run.parent
            or source.name >= run.name
            or source.is_symlink()
            or (run / "recovery.json").is_symlink()
            or not receipt
            or receipt != summary.get("recovery")
            or not receipt.get(request["kind"])
            or not receipt.get("confirmed_at")
            or summary.get("advisor_source") != receipt["source"]
            or summary.get("opening_cost") != 0
            or summary.get("start_floor") != request["floor"]
            or any(request[k] != receipt[k] for k in ("source", "attempt", "floor"))
        ):
            return
        original = read_json(source / "cycle_summary.json")
        if not all(
            original[k] == receipt[k] == summary[k] for k in ("mode", "team", "modules_before", "entry_starlight")
        ):
            return
        floor = receipt["floor"]
        events = summary.get("battle_events") or []
        if not events:
            return
        first = events[0]
        if (
            first["floor"] != floor
            or first.get("battle_restarts") != 0
            or first.get("unconfirmed_wave_turn")
            or not valid_battle_budget(first)
        ):
            return
        if receipt["resumed_scene"] == "battle":
            before, after = receipt.get("last_wave_turn"), first.get("last_wave_turn")
            remaining = carried_budget(receipt, original)
            if (
                not remaining
                or not 0 <= first["hard_limit_remaining_sec"] <= remaining
                or not valid_marker(before)
                or not valid_marker(after)
                or before[1] != after[1]
                or (after[0], after[2]) <= (before[0], before[2])
                or first.get("verified_advances", 0) < 1
                or after not in first.get("recent_wave_turns", [])
            ):
                return
            request["confirmed_marker"] = after
        elif not (summary["max_floor"] > floor and first.get("stalled") is False):
            return
        request["result"] = "advanced"
        loop.log(f"第 {floor} 层本地接回后已核实推进，保留原续局次数")
    except _ERRORS:
        return
