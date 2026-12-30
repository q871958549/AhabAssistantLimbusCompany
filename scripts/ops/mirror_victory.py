"""A final boss can die during the last animation after the battle clock has stopped."""
from pathlib import Path

from scripts.ops import mirror_recovery as rc
from scripts.ops.inspect_screen import _managed_probe_display
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches


def matches(source: Path, info, screen, display, now):
    """Read only. A single-battle result cannot prove a reward, a debit or completion."""
    from scripts.ops.mirror_review import _valid_battle_budget
    from scripts.ops.mirror_stop import control

    try:
        if (info.get("floor") != 15 or info.get("last_scene") != "extreme_battle"
                or info.get("pending_retry") or info.get("defeat_retry") or info.get("cycle_playback")
                or info.get("source") != source.name or source.parent.name != "mirror_loop"
                or source.is_symlink() or (source/"cycle_summary.json").is_symlink()
                or screen.get("source") != "live_display" or screen.get("display_alive") is not True
                or screen.get("display") != display or not display or _managed_probe_display() != display
                or screen["processes"]["ops_runners"] or screen.get("capture_error") or screen.get("danger_flags")
                or screen.get("scene") not in ("unknown", "battle") or screen.get("floor_hint") not in (None, 15)
                or tuple(screen["image_size"]) != (2560, 1440)):
            return False
        items = screen["ocr_items"]
        words = "".join(rc._words(screen))
        if (not control("mvp", items, 15) or any(x in words for x in
                ("消耗", "领取", "获得奖励", "退出", "探索完成", "抽取", "重试", "继续", "结算"))):
            return False
        saved = read_json(source/"cycle_summary.json")
        game = rc.current_game_start(candidates=screen["processes"]["limbus"])
        event = saved["battle_events"][-1]
        marker = info["last_wave_turn"]
        return bool(game and push_matches(saved, exact=True) and saved["outcome"] == "stuck_battle_timeout"
                    and saved["starlight_preset"] == info["preset"] == "full_3"
                    and all(info[k] == saved[k] for k in ("mode","team","entry_starlight","modules_before","interrupted_at"))
                    and saved["mode"] == "endless_15f" and saved["team"] in (2, 3)
                    and saved["modules_before"] >= 10 and saved["entry_starlight"] >= 1100
                    and not any(saved.get(k) is not None for k in ("modules_after","modules_consumed","starlight_after"))
                    and 0 < game <= info["started_at"] <= info["last_progress_at"] <= info["interrupted_at"] <= now
                    and info["interrupted_at"] - info["last_progress_at"] <= 180 and now - info["interrupted_at"] <= 1800
                    and event["floor"] == saved["max_floor"] == 15 and not event.get("exit_scene")
                    and event["deadline_kind"] == "hard_limit" and _valid_battle_budget(event)
                    and event["attempt_advances"] >= 2 and event["last_wave_turn"] == marker
                    and marker[0] == marker[1] and marker[1] >= 1)
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OSError):
        return False


def acknowledge(controller, mirror, auto):
    """Require ownership and the existing two-frame victory guard. No generic confirm."""
    if controller is None or getattr(mirror, "_victory_ack_at", None) is not None:
        raise rc.RecoveryDenied("胜利页归属或前次确认不明")
    controller.check()
    shot = auto.take_screenshot()
    if (shot is None or shot.size != (2560,1440) or mirror._victory_ack_position(shot) is None
            or not auto.find_element("mirror/claim_reward/battle_statistics_assets.png")):
        raise rc.RecoveryDenied("十五层胜利页已变化")
    controller.check()
    if not mirror._dismiss_battle_victory() or mirror._victory_ack_at is None:
        raise rc.RecoveryDenied("胜利页未通过单次确认校验")
    controller.check()


UNKNOWN_PANEL = "界面不明或已有控制程序"
OWNER_CHANGED = "止损时控制权、独立窗口或原游戏已变化"


def wait_for_registration(controller):
    """The runner can reach its first screen before systemd and the loop publish the new run."""
    from scripts.ops import mirror_loop as loop

    if controller is None:
        raise rc.RecoveryDenied("胜利页未绑定控制器")
    for _ in range(25):
        controller.auto.check_stop()
        state = loop.load_state()
        if controller.display != _managed_probe_display():
            break
        if state.get("phase") == "RUNNING":
            if state.get("run_dir") == str(controller.folder):
                return
            break
        if state.get("phase") not in ("STARTING", "STALLED"):
            break
        controller.auto.sleep(.2)
    raise rc.RecoveryDenied("胜利页控制器尚未登记，未执行确认")


def _early_refusal(path, state, failed, case):
    """The failed runner's report must predate publication, when no confirmation was possible."""
    from scripts.ops.mirror_review import replay_case

    allowed = {"review-case.json","cycle_summary.json","cycle_review.json","last_progress.json",
               "recovery.json","resume_before.png","floor_decisions.json"}
    log = path.with_suffix(".log")
    if (log.is_symlink() or any(p.is_symlink() or p.name not in allowed for p in path.iterdir())
            or case["previous_issue"] != "recovery_denied:F0" or case["expected"] != "STALLED"
            or case["run"] != path.name or case["commit"] != state["commit_at_launch"] or not replay_case(case)
            or failed["mode"] != "endless_15f" or failed["outcome"] != "recovery_denied"
            or failed["error_detail"] != OWNER_CHANGED or failed.get("battle_events")
            or failed.get("modules_after") is not None or read_json(path/"floor_decisions.json").get("floors") != []):
        return None
    receipt = read_json(path/"recovery.json")
    beat = read_json(path/"last_progress.json")
    stopped = (path/"cycle_summary.json").stat().st_mtime
    recorded = state["run_started_at"]
    text = log.read_text(encoding="utf-8")
    if (beat["progress_seq"] != 1 or beat["scene"] != "start" or beat["floor"] != 15
            or receipt.get("final_victory") is not True or receipt["resumed_scene"] != "battle"
            or receipt["modules_before"] != beat["modules_before"] or receipt["team"] != failed["team"]
            or not receipt["confirmed_at"] <= (path/"resume_before.png").stat().st_mtime
            <= beat["started_at"] <= stopped < recorded <= receipt["confirmed_at"] + 10
            or text.count("[CYCLE_START]") != 1 or "已提交单场确认" in text
            or not text.rstrip().endswith("[RECOVERY_STOP] " + OWNER_CHANGED)):
        return None
    return receipt


def denied_source(folder, state, now, display):
    """One legacy refusal directly after a final battle. Never retry a runner that submitted input."""
    from scripts.ops.mirror_review import replay_case

    try:
        path = Path(state["run_dir"])
        if (state.get("phase") != "STALLED" or state.get("recover_from")
                or state.get("wait_reason") not in (UNKNOWN_PANEL, OWNER_CHANGED)
                or state.get("previous_issue") != "recovery_denied:F0" or path.parent != folder
                or path.is_symlink() or not display):
            return None
        early = None
        if state["wait_reason"] == OWNER_CHANGED:
            early = _early_refusal(path, state, read_json(path/"cycle_summary.json"), read_json(path/"review-case.json"))
            path = rc._previous_run(path)
            if not early or not path or path.is_symlink():
                return None
        if any(p.is_symlink() or p.name not in {"review-case.json","cycle_summary.json","cycle_review.json"}
               for p in path.iterdir()):
            return None
        case = read_json(path/"review-case.json")
        failed = read_json(path/"cycle_summary.json")
        if (case["previous_issue"] != "stuck_battle_timeout:F15" or case["expected"] != "STALLED"
                or case["run"] != path.name or (not early and case["commit"] != state["commit_at_launch"])
                or failed["outcome"] != "recovery_denied" or failed["error_detail"] != UNKNOWN_PANEL
                or failed["mode"] != "endless_15f" or failed.get("battle_events")
                or failed.get("modules_after") is not None or not replay_case(case)):
            return None
        source = rc._previous_run(path)
        if not source or source.is_symlink() or (source/"review-case.json").is_symlink():
            return None
        origin = read_json(source/"review-case.json")
        if (origin["run"] != source.name or origin["expected"] != "STARTING"
                or origin.get("resume_checked") is not True or not replay_case(origin)):
            return None
        info = rc.checkpoint(source, "endless_15f", failed["team"], "full_3")
        if early and any(early.get(k) != v for k, v in info.items()):
            return None
        screen, code = rc.inspect_screen(display=display, no_save=True, quiet=True)
        if not code and matches(source, info, screen, display, now):
            return source
        if not code and not early and info.get("last_wave_turn") == [1, 2, 8]:
            from scripts.ops import mirror_charge_status as charge
            from scripts.ops import mirror_loop

            if (charge.repaired(mirror_loop, state, case, origin)
                    and charge.matches(source, info, screen, display, now)):
                return source
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OSError, rc.RecoveryDenied):
        return None
    return None
