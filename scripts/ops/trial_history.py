"""Restore scoring only from verified in-place landings, independently of retry permissions."""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

from scripts.ops import mirror_recovery as recovery
from scripts.ops.inspect_screen import inspect_screen
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches  # noqa: E402
from scripts.ops.trial_replay import reconcile_wrapped


def _same_shelf(prior, floor, screen):
    """Match the balance and the exact sold gift cards after a blocked fusion."""
    rows = read_json(prior / "floor_decisions.json")["floors"]
    if rows[-1]["floor"] != floor or "特殊商店" not in recovery._words(screen):
        return False
    shop = rows[-1]["shops"][-1]
    if shop["returned"] is not False or shop["exit"] is not None:
        return False
    balance = shop["entry"]
    paid = []
    for debit in shop["debits"]:
        if debit["before"] != balance or not 0 < debit["cost"] <= balance:
            return False
        balance -= debit["cost"]
        if balance != debit["after"]:
            return False
        if debit["kind"] == "purchase":
            paid.append(debit["gift"])
    if len(set(paid)) < 2:
        return False
    width, height = screen["image_size"]
    reads = [(i["text"], i["cx"]*2560/width, i["cy"]*1440/height) for i in screen["ocr_items"]
             if i.get("score", 0) >= .9]
    if [v for v, x, y in reads if 1080 <= x <= 1300 and 212 <= y <= 325] != [str(balance)]:
        return False
    sold = []
    for text, x, y in reads:
        if text == "已购买":
            name, = [v for v, nx, ny in reads if abs(nx-x) <= 32 and 205 <= ny-y <= 245]
            sold.append(name)
    return sorted(sold) == sorted(paid)


def _matches(prior, saved, floor, shot):
    screen, rc = inspect_screen(image_path=shot, no_save=True, quiet=False)
    if rc or screen.get("source") != "offline_image" or screen.get("danger_flags") != [] or screen.get("capture_error"):
        return False
    if screen["scene"] == "shop" and saved["outcome"] == recovery.FUSION_STOP:
        return _same_shelf(prior, floor, screen)
    pack = recovery._selected_pack(prior, floor)
    if screen["scene"] != "mirror_map" or not pack:
        return False
    row = saved["floor_decisions"][-1]
    shop = row["shops"][-1]
    stars, coins = saved["last_map_starlight"], shop["exit"]
    if (row["floor"] != floor or shop["returned"] is not True
            or type(stars) is not int or type(coins) is not int or min(stars, coins) <= 0):
        return False
    info = dict(floor=floor, confirmed_pack=pack, skill_balance=coins)
    return recovery._shop_map_values(info, screen, path=shot) == (stars, coins)


def _segment(landing, floor, team=2):
    shot = landing / "resume_before.png"
    if shot.is_symlink() or not shot.is_file():
        return None
    stamp = shot.stat().st_mtime
    prior = landing
    for _ in range(10):
        prior = recovery._previous_run(prior)
        if not prior or prior.is_symlink() or any((prior / f).is_symlink() for f in (
                "cycle_summary.json", "last_progress.json", "floor_decisions.json")):
            return None
        s = read_json(prior / "cycle_summary.json")
        if (s.get("mode"), s.get("team")) != ("endless_15f", team):
            return None
        if (s.get("outcome") == "recovery_denied" and not (prior / "last_progress.json").exists()
                and set(s) <= {"mode", "team", "outcome", "timestamp", "error_detail"}):
            continue
        h = read_json(prior / "last_progress.json")
        if (s["outcome"] not in recovery.INTERRUPTED | {"stuck_stale_heartbeat"}
                or s["starlight_preset"] != "full_3" or not push_matches(s, exact=True)
                or s["max_floor"] != floor or h["floor"] != floor or s["modules_after"] is not None
                or s["starlight_after"] is not None or not 0 <= s["start_floor"] <= floor
                or not 0 < h["started_at"] <= h["last_progress_at"] <= s["interrupted_at"] <= stamp
                or stamp - s["interrupted_at"] > 12 * 3600):
            return None
        if any(s["trial_ledger"].values()):
            if _matches(prior, s, floor, shot) and read_json(prior / "cycle_summary.json") == s:
                return prior, s
            return None
        # Only pass empty same-floor battle retries. A new opening, unknown
        # stop, purchase or changed floor is a hard boundary even on the same team.
        if (s["start_floor"] != floor or s.get("opening_cost") not in (None, 0)
                or s.get("entry_starlight") is not None or s["owned_gifts"] or s.get("floor_decisions")
                or not s.get("battle_events") or any(e["floor"] != floor for e in s["battle_events"])):
            return None
        stamp = h["started_at"]
    return None


def _interrupted_map(landing, floor, team=2):
    """A late watchdog can interrupt a retry after its heartbeat budget expired.
    Match the actual last logged turn, never the earlier attempt's final turn.
    """
    prior = recovery._previous_run(landing)
    if not prior or prior.is_symlink():
        return None
    s = read_json(prior / "cycle_summary.json")
    if s.get("outcome") != "stuck_stale_heartbeat" or s.get("stalled_scene") != "extreme_battle":
        return None
    h = read_json(prior / "last_progress.json")
    log = prior.with_suffix(".log")
    shot = landing / "resume_before.png"
    origin = prior / "resume_before.png"
    if (any(p.is_symlink() for p in [log, shot, origin, prior / "cycle_summary.json", prior / "last_progress.json"])
            or (s.get("mode"), s.get("team"), s.get("starlight_preset")) != ("endless_15f", team, "full_3")
            or not push_matches(s, exact=True) or s.get("modules_after") is not None
            or s.get("starlight_after") is not None or s.get("recovery") or s.get("advisor_source")
            or s.get("owned_gifts") or any(s["trial_ledger"].values()) or h["scene"] != "extreme_battle"
            or s["start_floor"] != floor or s["max_floor"] != floor or h["floor"] != floor
            or h != read_json(prior.parent.parent / "latest_progress.json")
            or not s["battle_events"] or any(e["floor"] != floor for e in s["battle_events"])
            or any(row["floor"] != floor or row["shops"] or row.get("pack_exit") for row in s["floor_decisions"])):
        return None
    game = recovery.current_game_start()
    if (not game or not game <= origin.stat().st_mtime <= h["started_at"] <= h["last_progress_at"]
            <= s["interrupted_at"] <= shot.stat().st_mtime <= s["interrupted_at"] + 900):
        return None
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 32768))
        turns = re.findall(rb"\[ExtremeBattle F(\d+) T\d+\] cols=\d+ .*game_turn=(\d+)\)", stream.read())
    if not turns or int(turns[-1][0]) != floor:
        return None
    screen, rc = inspect_screen(image_path=shot, no_save=True, quiet=False)
    if rc or screen.get("scene") != "battle" or screen.get("danger_flags") != [] or screen.get("floor_hint") not in (None, floor):
        return None
    import cv2

    from module.expert.extreme_battle import _read_wave_turn

    frame = cv2.imread(str(shot))
    if frame is None:
        return None
    wave, turn = _read_wave_turn(frame, frame.shape[0] / 1440)
    if (wave == "1/1" and turn.isdigit() and int(turn) - int(turns[-1][1]) in (0, 1)
            and recovery.current_game_start() == game):
        return prior
    return None


def restore_trials(advisor, out_dir: Path, floor: int, *, team=2) -> list[str]:
    """Use only additive, disjoint historical segments. Never restore inventory,
    a payment, a retry, an opening balance or a control/settlement receipt.
    """
    if (out_dir.parent.name != "mirror_loop" or out_dir.is_symlink()
            or not re.fullmatch(r"run_[0-9]{8}_[0-9]{6}", out_dir.name)
            or (out_dir / "last_progress.json").exists() or not 2 <= floor <= 15
            or any(advisor.trial_ledger.values()) or advisor.owned_gifts):
        return []
    sources = []
    total = dict(advisor.trial_ledger)
    try:
        if not 0 <= time.time() - (out_dir / "resume_before.png").stat().st_mtime <= 120:
            return []
        while floor >= 2:
            match = _segment(out_dir, floor, team)
            if not match and not sources and (prior := _interrupted_map(out_dir, floor, team)):
                match = _segment(prior, floor, team)
            if not match:
                break
            path, saved = match
            ledger = saved["trial_ledger"]
            if not recovery.valid_trial_ledger(advisor.trial_ledger, ledger):
                break
            if "trial_sources" not in saved and ledger.get("boss_hp_pct"):
                started = read_json(path / "last_progress.json")["started_at"]
                ledger = reconcile_wrapped(advisor._get_engine(), started, saved["interrupted_at"], ledger)
            merged = {k: total.get(k, 0) + ledger.get(k, 0) for k in total.keys() | ledger.keys()}
            if not recovery.valid_trial_ledger(advisor.trial_ledger, merged):
                break
            total = merged
            sources.append(path.name)
            # New summaries are snapshots, as are all verified older recoveries.
            if (saved.get("advisor_source") or saved.get("recovery") or "trial_sources" in saved
                    or saved["start_floor"] >= floor or saved.get("opening_cost") != 0):
                break
            out_dir, floor = path, saved["start_floor"]
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, RuntimeError) as exc:
        logging.info("苦难记录无法继续核实，保留已核实部分 %s", exc)
    if sources:
        advisor.trial_ledger.update(total)
    return sources[::-1]
