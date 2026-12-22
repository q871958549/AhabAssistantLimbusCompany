"""One policy observation per managed push. No inputs, settlement or replay permissions."""
from __future__ import annotations

import math
import re
from pathlib import Path

from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches


def _has_receipt(folder: Path, summary: dict) -> bool:
    from scripts.ops.mirror_credit import confirmed_paid_defeat, confirmed_push_clear
    from scripts.ops.mirror_recovery import current_game_start
    from scripts.ops.mirror_stop import confirmed_stop

    game = current_game_start()
    if not game:
        return False
    verify = {"completed": confirmed_push_clear, "exception:cannotOperateGameError": confirmed_paid_defeat}.get(
        summary.get("outcome"), confirmed_stop)
    return bool(verify(folder, summary, game) and game == current_game_start())


def _complete_sample(folder: Path, summary: dict) -> dict | None:
    from scripts.ops.mirror_report import _review_history

    earlier, reloaded = _review_history(folder, summary)
    paths = [p for p, _ in earlier] + reloaded + [folder]
    if len(set(paths)) != len(paths):
        return None
    parts = [read_json(p / "cycle_summary.json") for p in paths]
    if (not parts or parts[-1] != summary or parts[0].get("start_floor") != 0
            or parts[0].get("advisor_source") or parts[0].get("recovery")
            or (paths[0] / "resume_before.png").exists()):
        return None
    version = summary.get("policy_version")
    if type(version) is not int or version < 1:
        return None

    fights = []
    elapsed = 0.
    casualties = defeats = aborted = 0
    for path, part in zip(paths, parts):
        if (path.is_symlink() or (path / "cycle_summary.json").is_symlink()
                or not push_matches(part, exact=True) or part.get("manual_settlement")
                or part.get("starlight_preset") != "full_3" or part.get("team") != summary["team"]
                or part.get("entry_starlight") != summary["entry_starlight"]
                or type(part.get("policy_version")) is not int or part["policy_version"] != version):
            return None
        # Retired runners may not have written their terminal elapsed time.
        seconds = part.get("elapsed_sec")
        if part.get("outcome") == "running" and path != folder:
            seconds = read_json(path / "last_progress.json").get("elapsed_sec")
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            return None
        elapsed += seconds
        batch = part.get("battle_events") or []
        if not isinstance(batch, list) or any(not isinstance(e, dict) for e in batch):
            return None
        fights.extend(batch)
        telemetry = part.get("telemetry") or {}
        counts = [telemetry.get(k, 0) for k in ("casualties", "defeats", "hopeless_aborts")]
        if any(type(n) is not int or n < 0 for n in counts):
            return None
        casualties += counts[0]
        defeats += max(counts[1], sum(int(e.get("battle_restarts") or 0) + (e.get("outcome") == "defeat")
                                      for e in batch))
        aborted += counts[2]
    if not fights or not any(e.get("floor") == summary["max_floor"] for e in fights):
        return None
    if summary["outcome"] == "hopeless_forfeit_failed":
        from scripts.ops.mirror_credit import explicit_defeat
        from scripts.ops.mirror_recovery import loss_candidate

        if not loss_candidate(summary) or not explicit_defeat(fights[-1], summary["max_floor"]):
            return None
    if summary["outcome"] in ("completed", "exception:cannotOperateGameError") or summary.get("early_settlement"):
        if not _has_receipt(folder, summary):
            return None
    if summary.get("early_settlement"):
        # The early settlement path checks eleven death emblems and a single surviving portrait.
        casualties = max(11, casualties)
        aborted = max(1, aborted)
    if any(read_json(p / "cycle_summary.json") != part for p, part in zip(paths, parts)):
        return None
    paid = summary.get("starlight_after")
    return dict(mode="endless_15f", outcome=summary["outcome"], max_floor=summary["max_floor"],
                team=summary["team"], opening_run=paths[0].name, run_id=folder.name, run_dir=str(folder),
                segments=len(parts), elapsed_sec=round(elapsed, 2), battle_events=fights, casualties=casualties,
                defeats=defeats + sum(bool(t and "pack" in t) for _, t in earlier), hopeless_aborts=aborted,
                net_starlight=paid-summary["entry_starlight"] if type(paid) is int else None)


def record_cycle(gate, path: Path, version: int | None = None) -> dict | None:
    """Keep terminal evidence separate from unresolved timeouts, training runs and other teams."""
    folder = path.parent if path.name == "cycle_summary.json" else path
    if folder.parent.name != "mirror_loop" or not re.fullmatch(r"run_\d{8}_\d{6}", folder.name):
        return gate.record_run(path, version=version)
    summary = read_json(folder / "cycle_summary.json")
    if not summary:
        return None
    if summary.get("mode") != "endless_15f":
        return gate.record_run(path, version=version)
    if summary.get("outcome") not in ("completed", "hopeless_settled", "forfeited", "hopeless_forfeit_failed",
                                      "exception:cannotOperateGameError"):
        return dict(skipped=True, reason="non_terminal_push")
    try:
        if (type(summary.get("entry_starlight")) is not int or summary["entry_starlight"] < 1100
                or type(summary.get("modules_before")) is not int or type(summary.get("modules_after")) is not int
                or summary["modules_before"] < 10 or summary["modules_before"] - summary["modules_after"] not in (0, 5)
                or (summary.get("outcome") in ("completed", "hopeless_settled")
                    and summary["modules_before"] - summary["modules_after"] != 5)
                or type(summary.get("max_floor")) is not int or not 1 <= summary["max_floor"] <= 15
                or (version is not None and summary.get("policy_version") != version)):
            return dict(skipped=True, reason="unverified_push")
        sample = _complete_sample(folder, summary)
    except (KeyError, OSError, TypeError, ValueError, AttributeError, OverflowError):
        sample = None
    if not sample:
        return dict(skipped=True, reason="incomplete_or_mixed_push")
    return gate.record_run(sample, version=summary["policy_version"])
