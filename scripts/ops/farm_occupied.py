"""A verified re-login can land on the unfinished fight, not its outgoing edge."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from module.expert.battle_evidence import valid_marker
from scripts.ops import managed_display, mirror_input_guard, mirror_repair
from scripts.ops import mirror_noir_node as node
from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_state import read_json

STOP = (
    "stuck_oscillation:Same-scene no-progress repeat detected: 2 consecutive dispatches of 'search_road' within 180.0s"
)
ERRORS = (OSError, TypeError, IndexError, AttributeError, ValueError, KeyError, OverflowError)


def require(ok: object) -> None:
    if not ok:
        raise recovery.RecoveryDenied("未核实二层中断战斗和所在节点，保留原局")


def same_unfinished(before: dict, after: dict, first: dict, last: dict, old: dict, new: dict) -> bool:
    """Only one ordinary encounter, no other map interaction after the recorded landing."""
    try:
        profile = ("farm_hard", 1, 3, "value", 2)
        battle = first["battle"]
        taken = old["routes"][-1]
        misses = new["routes"]
        return bool(
            all(
                (s["mode"], s["team"], s["formation_number"], s["starlight_preset"], s["max_floor"]) == profile
                and s.get("modules_after") is None
                and s.get("starlight_after") is None
                and type(s["modules_before"]) is int
                and s["modules_before"] >= 20
                for s in (before, after)
            )
            and before["outcome"] == "game_lost"
            and not before.get("recovery")
            and after["outcome"] == STOP
            and before["opening_cost"] == 30
            and after["opening_cost"] == 0
            and after["battle_events"] == []
            and after["battle_total_time"] == 0
            and after["recovery"]["resumed_scene"] == "mirror_map"
            and 1 == after["recovery"]["attempt"] < recovery.MAX_SAME_FLOOR
            and after["modules_before"] - before["modules_before"] in (0, 1)
            and all(
                before[k] == after[k]
                for k in ("entry_starlight", "trial_ledger", "owned_gifts", "noir_faust", "noir_dyehouse")
            )
            and first["floor"] == last["floor"] == old["floor"] == new["floor"] == 2
            and first["scene"] == "battle"
            and last["scene"] == "search_road"
            and last["progress_seq"] == 2
            and not last.get("battle")
            and valid_marker(battle["last_wave_turn"])
            and battle["verified_advances"] > 0
            and battle["battle_restarts"] == 0
            and 0 < battle["hard_limit_remaining_sec"] <= 1800
            and taken["enter_clicked"] is True
            and taken["direction"] == "M"
            and taken["available"]["M"] == "normal_battle"
            and taken["path"] == ["normal_battle", "abnormality_event"]
            and not new["shops"]
            and not new.get("packs")
            and len(misses) == 6
            and all(
                r["map_alive"] == 12
                and r["enter_clicked"] is False
                and r["direction"] == "M"
                and r["available"]["M"] == "abnormality_event"
                and r["path"] == ["abnormality_event"]
                for r in misses
            )
        )
    except ERRORS:
        return False


def _map(page: tuple, proof: dict) -> bool:
    from scripts.ops.mirror_rejoin import _same_map

    return not node._unsafe(page[0]) and _same_map((page[0], tuple(page[1])), 2, proof["title"]) == (
        proof["star"],
        proof["funds"],
    )


def _archive(source: Path, origin: Path, saved: dict) -> dict:
    from scripts.ops.mirror_credit import _field, _ocr
    from scripts.ops.mirror_rejoin import _same_map

    title = recovery._selected_pack(origin, 2)
    require(title and len(title) >= 3)
    menu, dialog = (_ocr(source / f"recover_{tag}.png") for tag in ("menu", "dialog"))
    heading = _field(menu, 2103, 402, 120, 32)
    require(
        heading
        and heading.endswith("[HARD]")
        and title in heading.removesuffix("[HARD]")
        and _field(dialog, 1281, 796, 75, 36) == "继续"
        and all(
            _field(page, 2312, 230, 78, 40) == str(saved["entry_starlight"])
            and _field(page, 2215, 316, 105, 35) == "西西弗之镜第2层"
            and _field(page, 2103, 402, 120, 32) == heading
            for page in (menu, dialog)
        )
    )
    title = heading.removesuffix("[HARD]")
    landing = source / "recover_after.png"
    amounts = _same_map(_ocr(landing), 2, title)
    require(amounts and int(amounts[0]) >= saved["entry_starlight"] - 30)
    proof = dict(title=title, star=amounts[0], funds=amounts[1], occupied_floor=2)
    final = source / "unverified_after.png"
    require(_map(_ocr(final), proof) and node.same_node(landing, final))
    return proof


def _plan(source: Path, out: Path | None, *, landing: Path | None = None) -> dict:
    files = mirror_repair._files(source, False)
    if landing:
        require(files[-2:] == [out, landing])
        files = files[:-1]
    if out:
        require(files[-2:] == [source, out])
        files = files[:-1]
    require(len(files) >= 2 and files[-1] == source)
    origin = files[-2]
    before, after = (read_json(d / "cycle_summary.json") for d in (origin, source))
    first, last = (read_json(d / "last_progress.json") for d in (origin, source))
    old, new = (read_json(d / "floor_decisions.json")["floors"][-1] for d in (origin, source))
    require(same_unfinished(before, after, first, last, old, new))
    prior = after["recovery"]
    expected = recovery.checkpoint(origin, "farm_hard", 1, "value")
    game = recovery.current_game_start()
    require(
        game
        and first["last_progress_at"]
        < game
        < prior["menu_verified_at"]
        <= prior["confirmed_at"]
        <= last["started_at"]
        <= last["last_progress_at"]
        <= last["last_touch_at"]
        <= time.time()
        and time.time() - last["last_touch_at"] <= 1800
        and after["advisor_source"] == prior["source"] == origin.name
        and read_json(source / "recovery.json") == prior
        and all(prior[k] == v for k, v in expected.items())
    )
    proof = _archive(source, origin, after)
    proof.update(game=game, origin=origin.name)
    return dict(
        source=source.name,
        mode="farm_hard",
        team=1,
        preset="value",
        floor=2,
        attempt=prior["attempt"] + 1,
        occupied=proof,
        confirmed_pack=recovery._selected_pack(origin, 2),
        entry_starlight=after["entry_starlight"],
        modules_before=after["modules_before"],
        retry_remaining=first["battle"]["hard_limit_remaining_sec"],
        last_scene="search_road",
        started_at=last["started_at"],
        last_progress_at=last["last_progress_at"],
        interrupted_at=last["last_touch_at"],
    )


def checkpoint(source: Path, mode: str, team: int, preset: str, *, out: Path | None = None) -> dict:
    from scripts.ops import farm_landing

    if (mode, team, preset) != ("farm_hard", 1, "value"):
        return recovery.checkpoint(source, mode, team, preset)
    saved = read_json(source / "cycle_summary.json")
    if saved.get("outcome") != STOP and not farm_landing.candidate(saved):
        return recovery.checkpoint(source, mode, team, preset)
    try:
        return farm_landing.plan(source, out) if farm_landing.candidate(saved) else _plan(source, out)
    except ERRORS as exc:
        raise recovery.RecoveryDenied("无法核实原节点的完整记录") from exc


def owner(source: Path, out: Path, info: dict, display: str) -> None:
    from scripts.ops import daily_schedule, mirror_loop

    state = mirror_loop.load_state()
    require(
        state.get("phase") == "PAUSED"
        and state.get("paused_phase") == "WAIT_RESOURCES"
        and str(state.get("wait_reason")).startswith("星芒不足转困五")
        and not any(
            state.get(k) for k in ("user_stop", "stop", "pause_requested", "stop_reason", "request_id", "dispatch_id")
        )
        and mirror_repair._files(source, False)[-2:] == [source, out]
        and daily_schedule.DailyPlan().status() == "complete"
        and 0 <= time.time() - info["interrupted_at"] <= 1800
        and recovery.current_game_start() == info["occupied"]["game"]
        and managed_display.active() == display
        and mirror_input_guard.idle(display)
    )


def verify(source: Path, info: dict, initial: dict, out: Path, display: str, *, auto: Any) -> None:
    owner(source, out, info, display)
    recovery.check_screen(initial)
    if info.get("landed_from"):
        require(
            initial.get("display") == display
            and initial["scene"] == "battle"
            and initial.get("floor_hint") in (2, None)
        )
        return
    require(
        initial.get("display") == display
        and initial["scene"] == "mirror_map"
        and initial.get("floor_hint") == 2
        and _map((initial["ocr_items"], initial["image_size"]), info["occupied"])
    )


def recheck(source: Path, out: Path, info: dict, display: str) -> None:
    from scripts.ops.mirror_credit import _ocr

    path = out / "resume_before.png"
    if info.get("landed_from"):
        from scripts.ops import farm_landing

        farm_landing.check(path)
        owner(source, out, info, display)
        recovery.record_resume(info, out, "deployment")
        return
    require(_map(_ocr(path), info["occupied"]) and node.same_node(source / "unverified_after.png", path))
    owner(source, out, info, display)
    recovery.record_resume(info, out, "mirror_map")


def strategy_record(source: Path, info: dict | None) -> dict:
    if info and info.get("landed_from"):
        source = source.parent / info["landed_from"]
    return read_json(source / "cycle_summary.json")


def restore(advisor: Any, source: Path, out: Path, info: dict) -> bool:
    if not info.get("occupied"):
        return recovery.restore_advisor(advisor, source, out, info)
    origin = source.parent / info["occupied"]["origin"]
    history = source.parent / info["landed_from"] if info.get("landed_from") else source
    require(
        read_json(out / "recovery.json") == info
        and info["resumed_scene"] == ("deployment" if info.get("landed_from") else "mirror_map")
        and recovery.restore_advisor(advisor, origin, history, read_json(history / "recovery.json"))
        and advisor.confirmed_pack == (2, info["confirmed_pack"])
    )
    return True


def press_pair(auto: Any, display: str, check: Callable, capture: Callable, locate: Callable) -> None:
    check()
    first = capture(1)
    target = locate(first)
    require(target)
    auto.sleep(0.2)
    other = capture(2)
    require(other is not first and locate(other) == target)
    check()
    require(auto.mouse_click_settled(*target, isolated=display) is True)


def enter(mirror: Any, auto: Any, source: Path, out: Path, info: dict, display: str) -> None:
    import cv2
    import numpy as np

    from scripts.ops.inspect_screen import _run_ocr_on_image

    if info.get("landed_from"):
        from scripts.ops import farm_landing

        return farm_landing.retain(mirror, auto, source, out, info, display)
    reference = cv2.imread(str(source / "unverified_after.png"), 0)
    proof = info["occupied"]
    ledger = mirror.expert_advisor.decision_ledger
    require(
        ledger is not None
        and mirror.floor == 2
        and mirror.expert_advisor.confirmed_pack == (2, info["confirmed_pack"])
        and not ledger.floors.get(2, {}).get("routes")
        and node.same_node(source / "unverified_after.png", out / "resume_before.png")
    )

    def check() -> None:
        auto.check_stop()
        owner(source, out, info, display)
        require(read_json(out / "recovery.json") == info)

    def capture(tag: str, n: int) -> Any:
        frame = auto.take_screenshot(gray=False)
        path = out / f"occupied_{tag}{n}.png"
        require(frame is not None and frame.size == (2560, 1440) and not path.exists() and not path.is_symlink())
        frame.save(path)
        require(
            not any(
                auto.find_element("mirror/" + f + ".png", model="clam", threshold=0.85)
                for f in ("road_in_mir/towindow&forfeit_confirm_assets", "claim_reward/claim_rewards_confirm_assets")
            )
        )
        return frame

    def locate(frame: Any) -> tuple | None:
        if auto.find_element(node._ENTER) or not _map((_run_ocr_on_image(frame, quiet=False), frame.size), proof):
            return None
        bus = node._matching_bus(reference, np.asarray(frame.convert("L")))
        return bus[:2] if bus else None

    press_pair(auto, display, check, lambda n: capture("bus", n), locate)
    auto.sleep(1.25)
    press_pair(
        auto,
        display,
        check,
        lambda n: capture("door", n),
        lambda frame: node._door(auto, frame, proof, reference, require_title=True),
    )
    ledger.record(2, "route", direction="current", path=["normal_battle"], map_alive=12)
    ledger.record(2, "route_click", clicked=True)
