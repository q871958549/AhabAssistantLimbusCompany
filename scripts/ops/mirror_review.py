"""Resource checks, compact local diagnosis and replayable 15F incidents."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

from scripts.ops.mirror_report import review_cycle, valid_marker
from scripts.ops.mirror_state import read_json, write_json
from scripts.ops.run_mirror_cycle import repeated_stall

MAX_CONSECUTIVE = 3
DECISION_VERSION = 2  # v1 predates handoff on a late defeat with no reward receipt.
LOCAL_REVIEW_MODES = {"local", "direct", "cadence-managed (warm)", "cadence-managed (woken)"}


def _local_command(name: str, args: list[str], timeout: int) -> dict:
    # The user timer runs without the interactive shell's PATH.
    tool = Path.home() / ".local" / "bin" / name
    try:
        proc = subprocess.run([str(tool), *args], capture_output=True, text=True,
                              stdin=subprocess.DEVNULL, timeout=timeout, check=True)
        data = json.loads(proc.stdout)
        return data if isinstance(data, dict) else {}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}


def capacity() -> dict:
    return _local_command("agy-quota", ["--dispatch-json", "--refresh"], 20)


def battle_postmortem(run_dir: Path) -> dict:
    """Read a finished, local, battle-only review. Never request inference or accept a settlement here."""
    from module.expert.local_coach import LocalCoach
    from scripts.ops.mirror_credit import explicit_defeat
    from scripts.ops.mirror_recovery import loss_candidate

    if (not re.fullmatch(r"run_\d{8}_\d{6}", run_dir.name)
            or run_dir.parts[-4:-1] != ("logs", "ops", "mirror_loop") or not run_dir.is_absolute()):
        return {}
    summary, report, md, log = [run_dir / name for name in (
        "cycle_summary.json", "cycle_review.json", "postmortem.md", "postmortem.log")]
    try:
        if any(p.is_symlink() or not p.is_file() or p.resolve() != p for p in (summary, report, md, log)):
            return {}
        saved, review = read_json(summary), read_json(report)
        if (saved.get("mode") != "endless_15f" or not loss_candidate(saved)
                or len(saved["battle_events"]) != 1 or saved["floor_decisions"] != [] or review["decisions"] != []
                or review["run"] != run_dir.name or any(review[k] != saved[k] for k in ("mode", "outcome", "max_floor", "team"))):
            return {}
        fight = saved["battle_events"][0]
        if (not explicit_defeat(fight, saved["max_floor"]) or any(
                review["slowest_battle"][k] != fight[k] for k in ("floor", "elapsed_sec", "verified_advances", "last_wave_turn"))):
            return {}

        # Only a local, parsed and applied proposal can supply the analysis.
        # The controller's caller still checks the digest, locks, lobby and two empty menus.
        model = "qwen4-35b-a3b-think"
        folder = run_dir.parents[3] / "recordings/proposals/applied"
        line = log.read_text(encoding="utf-8").strip()
        accepted = re.fullmatch(
            rf"\[POSTMORTEM\] status=ok run_dir={re.escape(str(run_dir))} model={model} "
            r"endpoint=http://127\.0\.0\.1:7842/v1 dry_run=False parsed=True gate=applied:v\d+ "
            rf"latency_s=\d+\.\d+ proposal={re.escape(str(folder))}/(\d{{8}}_\d{{6}})_{run_dir.name}\.json", line)
        if not accepted:
            return {}
        proposal = folder / f"{accepted[1]}_{run_dir.name}.json"
        if (not proposal.is_file() or proposal.is_symlink() or proposal.resolve() != proposal
                or not summary.stat().st_mtime <= proposal.stat().st_mtime <= md.stat().st_mtime <= log.stat().st_mtime):
            return {}
        data = read_json(proposal)
        diagnosis = data.get("diagnosis")
        if (data["run_id"] != run_dir.name or data["run_dir"] != str(run_dir) or data["model"] != model
                or any(data[k] != saved[k] for k in ("mode", "outcome", "max_floor"))
                or not isinstance(diagnosis, str) or not diagnosis.strip()
                or LocalCoach._render_postmortem_md(data, run_dir, folder.parent/proposal.name) != md.read_text(encoding="utf-8")):
            return {}
        roster = fight["wave_rosters"]
        first, last = roster[0]["first_visible"], roster[-1]["last_visible"]
        facts = (f"首条在场记录 {first} 人，末条 {last} 人，不能据此推断原始编队人数或阵亡数。"
                 f"实际核实 {fight['verified_advances']} 次推进，战败后模块未变。")
        return dict(source="postmortem", model=model, proposal=proposal.name, mode="local",
                    summary_digest=hashlib.sha256(json.dumps(saved, sort_keys=True).encode()).hexdigest(),
                    analysis=f"{facts}\n本地逐局复盘推测，人数以实测为准。\n{diagnosis[:500]}")
    except (KeyError, ValueError, TypeError, IndexError, AttributeError, OSError, RuntimeError, OverflowError):
        return {}


def local_review(run_dir: Path, bundle: Path, resources: dict) -> dict:
    """Cache successful local work across quota waits. Keep generated text advisory."""
    path = bundle.with_name("local-review.json")
    previous = read_json(path)
    if previous.get("run") != run_dir.name:
        previous = {}
    attempts = int(previous.get("model_attempts", 0))
    completed = (previous.get("mode") in LOCAL_REVIEW_MODES
                 and bool(str(previous.get("analysis") or "").strip()))
    capacity_info = resources.get("local_short_text") or resources.get("local") or {}
    ready = capacity_info.get("ready") is True
    cached = previous.get("source") == "postmortem"
    if cached or (previous.get("mode") == "deterministic" and not ready and not attempts):
        evidence = battle_postmortem(run_dir)
        if evidence or cached:
            bound = dict(run=run_dir.name, model_attempts=attempts,
                         capacity_deferrals=int(previous.get("capacity_deferrals", 0)), digest=previous.get("digest", ""))
            bound.update(evidence or dict(mode="deterministic", analysis=""))
            if bound != previous:
                write_json(path, bound)
            return bound
    if completed or attempts >= 2:
        return previous
    if previous and not ready:
        return previous
    args = ["--run-dir", str(run_dir), "--log", str(run_dir.with_suffix(".log")), "--json"]
    if not ready:
        args.append("--no-llm")
    result = _local_command("aalc-triage", args, 85 if ready else 10)
    triage = result.get("triage")
    if not isinstance(triage, dict):
        triage = {}
    # Capacity can disappear after the preflight. Only an explicit admission
    # refusal is free. Timeouts and malformed replies still count as attempts.
    deferred = (ready and triage.get("mode") == "deterministic-fallback"
                and triage.get("capacity_wait") is True and not triage.get("analysis"))
    mode = triage.get("mode") or "summary-only"
    analysis = str(triage.get("analysis") or "").strip()[:1800]
    if not analysis and previous.get("mode") == "deterministic-fallback" and previous.get("analysis"):
        mode, analysis = previous["mode"], previous["analysis"]
    review = {
        "run": run_dir.name,
        "model_attempts": attempts + int(ready and not deferred),
        "capacity_deferrals": int(previous.get("capacity_deferrals", 0)) + int(deferred),
        "mode": mode,
        "analysis": analysis,
        "digest": str(result.get("digest_markdown") or previous.get("digest") or "")[:3500],
    }
    write_json(path, review)
    return review


def issue_key(summary: dict) -> str:
    outcome = str(summary.get("outcome") or "missing_summary")
    name = outcome if outcome.startswith("exception:") else outcome.partition(":")[0]
    return f"{name}:F{summary.get('max_floor') or 0}"


def recovery_action(summary: dict, previous_issue: str | None, prior_strikes: int = 0) -> str:
    return _recovery_action(summary, previous_issue, prior_strikes, DECISION_VERSION)


def _recovery_action(summary: dict, previous_issue: str | None, prior_strikes: int, version: int) -> str:
    outcome = str(summary.get("outcome") or "missing_summary")
    if outcome in {"recovery_denied", "stopped_low_modules"}:
        return "STALLED"
    if summary.get("resume_checked") is False:
        return "STALLED"
    if version >= 2 and outcome == "exception:cannotOperateGameError":
        from scripts.ops.mirror_credit import paid_defeat_candidate

        if paid_defeat_candidate(summary):
            return "HANDOFF"
    if outcome == "exception:SkillQuoteRejected":
        return "STARTING" if summary.get("resume_checked") is True and prior_strikes + 1 < MAX_CONSECUTIVE else "STALLED"
    if outcome == "daily_pending":
        # This is a preflight, never a lost save or a battle to hand off.
        if (summary.get("resume_checked") is not None or summary.get("max_floor") is not None
                or summary.get("battle_events") or summary.get("battles")):
            return "STALLED"
        # Allow one fresh preflight, then let the independent timer catch up
        # during the coordinator's normal cooldown instead of relaunching in a loop.
        return "COOLDOWN" if previous_issue == issue_key(summary) or prior_strikes else "STARTING"
    if summary.get("resume_checked") is True and outcome in {"game_lost","display_lost","timeout","stuck_battle_timeout"}:
        return "STARTING" if prior_strikes + 1 < MAX_CONSECUTIVE else "STALLED"
    if outcome in {"completed", "timeout", "hopeless_settled", "hopeless_forfeit_failed", "forfeited"}:
        return "HANDOFF"
    if outcome.startswith("stuck_") or issue_key(summary) == previous_issue:
        return "HANDOFF"
    if prior_strikes + 1 >= MAX_CONSECUTIVE:
        return "STALLED"
    return "STARTING"


def save_case(run_dir: Path, summary: dict, commit: str | None, previous_issue: str | None = None,
              prior_strikes: int = 0) -> None:
    """Keep inputs and the expected decision together so later code can replay them."""
    case = {
        "decision_version": DECISION_VERSION,
        "run": run_dir.name,
        "commit": commit,
        "issue": issue_key(summary),
        "resume_checked": summary.get("resume_checked"),
        "previous_issue": previous_issue,
        "prior_strikes": prior_strikes,
        "outcome": summary.get("outcome"),
        "max_floor": summary.get("max_floor"),
        "battles": summary.get("battle_events") or [],
        "detail": str(summary.get("error_detail") or "")[:500],
        "expected": recovery_action(summary, previous_issue, prior_strikes),
    }
    write_json(run_dir / "review-case.json", case)
    review_cycle(run_dir, summary, reuse=True)


def _valid_wave_rosters(event: dict) -> bool:
    if "wave_rosters" not in event:
        return True
    rows = event["wave_rosters"]
    marker = event.get("last_wave_turn")
    retries = event.get("battle_restarts")
    if not isinstance(rows, list) or not rows or not valid_marker(marker) or type(retries) is not int:
        return False
    previous = (0, 0)
    keys = ("attempt", "wave", "first_turn", "last_turn", "first_visible", "last_visible")
    for row in rows:
        if not isinstance(row, dict) or not all(type(row.get(k)) is int for k in keys):
            return False
        attempt, wave, first, last, start_n, end_n = (row[k] for k in keys)
        if not (previous < (attempt, wave) and 1 <= attempt <= retries + 1 and 1 <= wave <= marker[1]
                and 1 <= first <= last <= 999 and 1 <= start_n <= 12 and 1 <= end_n <= 12):
            return False
        if first == last and start_n != end_n:
            return False
        if attempt >= retries:
            bound = marker if attempt == retries + 1 else event.get("last_restart_from")
            if not valid_marker(bound) or (wave, last) > (bound[0], bound[2]):
                return False
        previous = (attempt, wave)
    return True


def _valid_battle_budget(event: dict) -> bool:
    """Replay a recorded clock. Raw OCR and script submission counts are not accepted advances."""
    retry_fields = {"attempt_advances", "battle_restarts", "last_restart_from"}
    clock_fields = {"deadline_kind", "hard_limit_remaining_sec", "last_advance_age_sec"}
    if not _valid_wave_rosters(event):
        return False
    if not (retry_fields | clock_fields).intersection(event):
        return True  # Legacy runs did not record the clock.
    if not clock_fields.issubset(event):
        return False
    kind, remaining = event["deadline_kind"], event["hard_limit_remaining_sec"]
    if (kind not in (None, "hard_limit", "stage_timeout", "progress_window")
            or event.get("deadline_reached") is not (kind is not None)
            or (kind and event.get("stalled") is not True)
            or type(remaining) not in (int, float) or not 0 <= remaining <= 1800
            or (kind == "hard_limit" and remaining != 0)):
        return False
    advances, age = event.get("verified_advances"), event["last_advance_age_sec"]
    marker = event.get("last_wave_turn")
    if type(advances) is not int or advances < 0 or (marker is not None and not valid_marker(marker)):
        return False
    if advances:
        if marker is None or type(age) not in (int, float) or age < 0 or not math.isfinite(age):
            return False
    elif age is not None:
        return False
    current = advances
    if retry_fields.intersection(event):
        if not retry_fields.issubset(event):
            return False
        retries, current, prior = event["battle_restarts"], event["attempt_advances"], event["last_restart_from"]
        if type(retries) is not int or type(current) is not int or not 0 <= retries <= advances:
            return False
        if retries:
            if not (1 <= current <= advances and valid_marker(prior) and prior[1] == marker[1]):
                return False
        elif prior is not None or current != advances:
            return False
    # A retry preserves the absolute limit but cannot borrow the prior attempt's extension.
    return kind != "progress_window" or (current >= 2 and age >= 180)


def replay_case(case: dict) -> bool:
    # A coordinator waiting on the daily lock may write an old decision after deployment.
    # Only replay can select historical rules. Live summaries always use the current ones.
    version = case.get("decision_version", 1)
    if type(version) is not int or version not in (1, DECISION_VERSION):
        return False
    events = case["battles"]
    # Older cases predate exit evidence. For new events, reject a contradictory
    # verdict even when it did not trigger a second stall on the same floor.
    for event in events:
        if not isinstance(event, dict) or not _valid_battle_budget(event):
            return False
        if "exit_scene" not in event and "fallback_recovered" not in event:
            continue
        exit_scene = event["exit_scene"]
        recovered = event["fallback_recovered"]
        if exit_scene not in (None, "mirror_map", "reward_card", "gift_card") or type(recovered) is not bool:
            return False
        if recovered and exit_scene is None:
            return False
        if event["deadline_reached"]:
            if recovered or event["stalled"] is not True:
                return False
        elif exit_scene is not None and event["stalled"] is not False:
            return False
    repeated = any(repeated_stall(events[i - 1:i + 1]) for i in range(1, len(events)))
    deadline = any(event.get("deadline_reached") for event in events)
    return (
        repeated == (case["outcome"] == "stuck_repeated_battle")
        and (deadline and not repeated) == (case["outcome"] == "stuck_battle_timeout")
        and case["issue"] == issue_key(case)
        and _recovery_action(case, case.get("previous_issue"), case.get("prior_strikes", 0), version) == case["expected"]
    )


def legacy_stalls(log: Path) -> list[dict]:
    """Only count explicit timeouts paired with postmortems, never slow wins."""
    events = []
    timeout = False
    with log.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if "开始执行 一次战斗" in line:
                timeout = False
            if re.search(r"已卡死超过\d+秒", line):
                timeout = True
            match = re.search(r"第 (\d+) 层战后自检触发", line)
            if match:
                events.append({"floor": int(match[1]), "stalled": timeout})
                timeout = False
    return events


def replay_history(loop_dir: Path) -> dict:
    failures = []
    tested = 0
    for path in sorted(loop_dir.glob("run_*/review-case.json")):
        case = read_json(path)
        try:
            if not replay_case(case):
                failures.append(path.parent.name)
            tested += 1
        except (KeyError, TypeError, ValueError):
            failures.append(path.parent.name)
    # Earlier builds logged stalls but carried no structured battle events.
    # Replay those timeouts against the new two-strike rule without changing history.
    legacy = 0
    for path in sorted(loop_dir.glob("run_*/cycle_summary.json")):
        if (path.parent / "review-case.json").exists() or read_json(path).get("outcome") != "timeout":
            continue
        log = path.parent.with_suffix(".log")
        if not log.is_file():
            continue
        events = legacy_stalls(log)
        for i, event in enumerate(events[1:], start=1):
            prev = events[i - 1]
            if event["stalled"] and prev == event:
                if not repeated_stall(events[:i + 1]):
                    failures.append(path.parent.name)
                legacy += 1
                break
    return {"tested": tested, "legacy_timeouts": legacy, "failures": failures}
