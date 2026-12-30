"""Verify an already open high-floor boss route after a cycle cutoff. No menu input or saved-action replay."""
from __future__ import annotations

import time

from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_decisions import compact_decisions
from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches


def _require(ok):
    if not ok:
        raise recovery.RecoveryDenied("未核实原局高层首领路线、余额或队伍")


def _adjacent(source, out_dir, *, refused=None):
    prior = refused if refused is not None else recovery._previous_run(out_dir)
    if prior == source:
        return True
    # One earlier build could reject this map as an entrance, before any game input.
    if (not prior or prior.is_symlink() or recovery._previous_run(prior) != source
            or any(p.is_symlink() or p.name not in {"cycle_summary.json", "cycle_review.json", "review-case.json"}
                   for p in prior.iterdir())):
        return False
    stop = read_json(prior / "cycle_summary.json")
    return (set(stop) == {"mode", "team", "timestamp", "outcome", "error_detail"}
            and stop["team"] == 3 and stop["mode"] == "endless_15f" and stop["outcome"] == "recovery_denied"
            and stop["error_detail"] == "无法核实同一困难镜牢存档")


def _fields(screen, stars, coins, *, floor=15):
    _require(screen.get("scene") == "mirror_map" and floor in (14, 15) and screen.get("floor_hint") == floor
             and list(screen["image_size"]) == [2560, 1440] and not screen.get("wave_hint")
             and not screen.get("danger_flags") and not screen.get("capture_error"))
    words = "".join(recovery._words(screen)).upper()
    _require(not any(t in words for t in ("探索状态", "西西弗之镜", "CONNECTING", "服务器", "重试",
                                          "取消", "继续", "商店", "放弃", "确认", "购买", "迷宫进度", "选择")))
    # Full-page OCR is sensitive to the centered dots. Require the complete title and
    # compare its pixels against the original timeout map separately.
    # The full-page reader confuses 枷 with 咖. An independent crop and
    # a match to the exact archived title pixels are mandatory on F14.
    title = ("去·海·边·激·蟹", 172, 269, .85) if floor == 15 else ("永劫的咖锁", 157, 269, .83)
    for label, x, y, confidence in ((f"正在探索第{floor}层", 293, 211, .95), title,
                                    (str(stars), 2066, 94, .85), (str(coins), 2248, 94, .95)):
        hits = [i for i in screen["ocr_items"] if abs(i["cx"]-x) <= 30 and abs(i["cy"]-y) <= 18]
        _require(len(hits) == 1 and hits[0]["text"] == label and confidence <= hits[0]["score"] <= 1)


def _counters(path, stars, coins):
    """The star counter can drop to .88 on full frames. Verify both amounts on every saved frame."""
    from PIL import Image, ImageOps

    from scripts.ops.inspect_screen import _run_ocr_on_image

    with Image.open(path) as shot:
        _require(shot.size == (2560, 1440))
        for box, expected in (((2005, 49, 2117, 125), stars), ((2193, 50, 2303, 127), coins)):
            field = ImageOps.autocontrast(shot.crop(box).convert("RGB"))
            items = _run_ocr_on_image(field.resize((field.width * 3, field.height * 3)), quiet=True)
            _require(len(items) == 1 and items[0]["text"] == str(expected) and .98 <= items[0]["score"] <= 1)


def _match(reference, current):
    import cv2

    _require(current is not None and current.shape == reference.shape == (1440, 2560))
    # Exclude animated flames and backgrounds. Match the team slot by slot, not by count.
    regions = [(85, 38, 600, 122), (850, 45, 1690, 109), (80, 240, 278, 292),
               (2017, 65, 2304, 131), (914, 464, 966, 541), (790, 625, 1082, 716)]
    regions.extend((x-43, 1270, x+43, 1360) for x in range(430, 2200, 155))
    for x, y, right, bottom in regions:
        a, b = (im[y:bottom, x:right] for im in (reference, current))
        _require(a.std() >= 10 and cv2.absdiff(a, b).mean() < 8
                 and cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)[0, 0] >= .98)


def _title_check(path):
    from PIL import Image, ImageOps

    from scripts.ops.inspect_screen import _run_ocr_on_image

    with Image.open(path) as image:
        roi = ImageOps.autocontrast(image.convert("L").crop((60,235,290,313)))
        items = _run_ocr_on_image(roi.resize((460,156)).convert("RGB"), quiet=True)
    _require(len(items)==1 and items[0]["text"] in ("永劫的枷锁","永劫的伽锁")
             and .85 <= items[0]["score"] <= 1)


def _fourteen(saved, beat, info):
    from module.expert.battle_evidence import valid_battle_budget
    from scripts.ops.mirror_decisions import _picked_title
    from scripts.ops.mirror_noir_deployment import SIX

    last = saved["battle_events"][-1]
    row = saved["floor_decisions"][-1]
    _require(info["confirmed_pack"] == _picked_title(row) == "永劫的锁"
             and saved["max_floor"] == beat["floor"] == last["floor"] == 14
             and info["last_wave_turn"] == last["last_wave_turn"] == beat["battle"]["last_wave_turn"]
             and info["last_wave_turn"][:2] == [3,3] and last["interrupted_by"] == "cycle_timeout"
             and last["stalled"] is False and not last.get("exit_scene") and not last.get("unconfirmed_wave_turn")
             and last["battle_restarts"] == 0 and last["verified_advances"] >= 2 and valid_battle_budget(last)
             and saved["entry_starlight"] == info["entry_starlight"] and saved["opening_bonus"] == [3]*10
             and saved["modules_before"] == info["modules_before"] == beat["modules_before"]
             and saved.get("noir_six") == dict(state="verified",floor=14,selected=SIX)
             and saved["owned_gifts"] and saved["trial_ledger"] and saved["telemetry"]["defeats"]==0)


def verify(source, out_dir, info, initial, display, *, refused=None):
    """Require the original heartbeat, paid opening, closed shop and the unchanged live board."""
    import cv2
    import numpy as np

    floor = info.get("floor")
    game = recovery.current_game_start()
    saved = read_json(source / "cycle_summary.json")
    beat = read_json(source / "last_progress.json")
    reference = source / "unverified_after.png"

    def owner():
        if refused is not None:
            from scripts.ops import mirror_repair
            _require(mirror_repair._files(source,True)[-2:] == [source,refused])
        _require(recovery.managed_display.matches(display) and recovery.current_game_start() == game
                 and _adjacent(source, out_dir, refused=refused) and saved == read_json(source / "cycle_summary.json")
                 and beat == read_json(source / "last_progress.json") == read_json(source.parent.parent / "latest_progress.json")
                 and info == recovery.checkpoint(source, "endless_15f", 3, "full_3")
                 and 0 <= time.time() - info["interrupted_at"] <= 7200)

    try:
        _require(game and recovery._late_playback(info) and floor in (14, 15) and info["team"] == 3
                 and info["source"] == source.name and info["modules_before"] >= 20
                 and (floor == 14 or (info["confirmed_pack"] == "去海边激蟹" and info["last_wave_turn"][:2] == [1,1]))
                 and (refused is not None or source.parent == out_dir.parent) and not source.is_symlink() and not out_dir.is_symlink()
                 and not any((source / name).is_symlink() for name in
                             ("last_progress.json", "cycle_summary.json", "floor_decisions.json", "unverified_after.png"))
                 and not any((source / name).exists() for name in
                             ("reward_offer.png", "verified_reward.png", "reward_pending_total.png", "lobby_after.png"))
                 and saved["outcome"] == "timeout" and saved["start_floor"] == 0 and not saved.get("recovery")
                 and saved["opening_cost"] == 930 and push_matches(saved, exact=True)
                 and saved.get("noir_faust") == "10212" and saved.get("noir_dyehouse") is True
                 and all(saved.get(k) is None for k in ("modules_after", "starlight_after", "modules_consumed"))
                 and reference.is_file() and 0 <= reference.stat().st_mtime - info["interrupted_at"] <= 90)
        if floor == 14:
            _fourteen(saved,beat,info)
            _title_check(reference)
        owner()
        rows = compact_decisions(source)
        _require(rows and rows == saved["floor_decisions"] and rows[-1]["floor"] == floor)
        route = rows[-1]["last_route"]
        shop, = rows[-1]["shops"]
        stars, coins = saved["last_map_starlight"], shop["exit"]
        _require(route["path"] == ["boss"] and route["enter_clicked"] is True and route["map_alive"] == 12
                 and shop["returned"] is True and not shop.get("unattributed_delta")
                 and all(type(n) is int and n >= 0 for n in (stars, coins)))
        original, rc = recovery.inspect_screen(image_path=reference, no_save=True, quiet=False)
        _require(not rc and original.get("source") == "offline_image")
        _fields(original, stars, coins, floor=floor)
        _counters(reference, stars, coins)
        old = cv2.imread(str(reference), cv2.IMREAD_GRAYSCALE)
        _require(old is not None)

        def live(screen):
            recovery.check_screen(screen)
            _require(screen.get("display") == display and recovery.current_game_start(
                candidates=screen["processes"]["limbus"]) == game)
            _fields(screen, stars, coins, floor=floor)

        live(initial)
        previous = None
        for n in (1, 2):
            path = out_dir / f"recover_boss_map_{n}.png"
            _require(not path.exists() and not path.is_symlink())
            screen, rc = recovery.inspect_screen(display=display, save_path=path, quiet=False)
            _require(not rc and screen.get("saved_path") == str(path) and path.is_file() and not path.is_symlink())
            live(screen)
            if floor == 14:
                _title_check(path)
            _counters(path, stars, coins)
            current = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            _match(old, current)
            _require(previous is None or not np.array_equal(previous, current))
            previous = current
        owner()
    except (OSError, TypeError, AttributeError, IndexError, KeyError, ValueError, cv2.error) as exc:
        raise recovery.RecoveryDenied("原首领路线凭据不完整") from exc
    if refused is not None:
        return True
    info.update(boss_map=True, landing_modules=info["modules_before"], map_starlight=stars, map_coins=coins)
    recovery.record_resume(info, out_dir, "mirror_map")


def _reviewed_pair(loop, state, source, denied):
    """Only the immediately adjacent no-input refusal may be rechecked after repair."""
    from scripts.ops.mirror_review import replay_case

    failure = read_json(denied / "review-case.json")
    first = read_json(source / "review-case.json")
    saved = read_json(source / "cycle_summary.json")
    report = read_json(source / "cycle_review.json")
    return (
        failure.get("expected") == "STALLED"
        and failure.get("run") == denied.name
        and failure["issue"] == state["previous_issue"] == "recovery_denied:F0"
        and failure["detail"] == state["wait_reason"] == "无法核实同一困难镜牢存档"
        and failure["previous_issue"] == first["issue"] == "timeout:F14"
        and failure["commit"] == state["commit_at_launch"] == first["commit"]
        and first["expected"] == "STARTING"
        and first["resume_checked"] is True
        and first["run"] == source.name
        and first["battles"] == saved["battle_events"]
        and first["max_floor"] == saved["max_floor"] == 14
        and report["run"] == source.name
        and report["outcome"] == saved["outcome"] == "timeout"
        and not any((source / name).is_symlink() for name in ("review-case.json", "cycle_review.json"))
        and failure["prior_strikes"] == first["prior_strikes"] + 1
        and state["infra_strikes"] == failure["prior_strikes"] + 1
        and replay_case(first)
        and replay_case(failure)
        and _adjacent(source, None, refused=denied)
    )


def _route_fix(loop, old):
    import re

    if not re.fullmatch("[0-9a-f]{40}", str(old)):
        return None

    def git(*args):
        return loop._run([*loop.GIT, *args], timeout=10)

    revision = git("rev-parse", "HEAD")
    current = revision.stdout.strip()
    if (
        revision.returncode
        or current == old
        or not re.fullmatch("[0-9a-f]{40}", current)
        or git("merge-base", "--is-ancestor", old, current).returncode
        or git("diff", "--quiet", current, "--", "scripts/ops", "module/expert", "tasks/mirror").returncode
        or git("diff", "--quiet", old, current, "--", "scripts/ops/mirror_boss_map.py").returncode != 1
    ):
        return None
    return current


def retry_map(loop, state, games):
    """Coordinator probe under the loop lock. The exclusive child repeats every live check."""
    import fcntl
    import re
    import subprocess
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from scripts.ops import daily_schedule, mirror_input_guard, mirror_repair
    from scripts.ops.inspect_screen import _managed_probe_display

    try:
        denied = Path(state.get("run_dir") or "")
        if (
            state.get("phase") != "STALLED"
            or state.get("previous_issue") != "recovery_denied:F0"
            or state.get("wait_reason") != "无法核实同一困难镜牢存档"
            or denied.parent != loop.LOOP_DIR
            or not re.fullmatch(r"run_\d{8}_\d{6}", denied.name)
            or len(games) != 1
            or any(
                state.get(k)
                for k in (
                    "user_stop",
                    "stop",
                    "stop_reason",
                    "pause_requested",
                    "request_id",
                    "dispatch_id",
                    "accepted_at",
                    "analyst_dispatched_at",
                    "recover_from",
                )
            )
        ):
            return False
        source = recovery._previous_run(denied)
        if not source or source.is_symlink() or not _reviewed_pair(loop, state, source, denied):
            return False
        version = _route_fix(loop, state["commit_at_launch"])
        display = _managed_probe_display()
        if not version or not display:
            return False

        def owned():
            return (
                loop.load_state() == state
                and loop.wd.scan_procs() == ([], games)
                and loop.game_in_loop_scope(games)
                and _managed_probe_display() == display
                and not loop._farm_unit_active()
                and loop._runner_slot_available()
                and mirror_repair._files(source, True)[-2:] == [source, denied]
            )

        if not owned():
            return False
        with daily_schedule.RUNNER.open("a") as lock, TemporaryDirectory(prefix="aalc-boss-map-") as folder:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            info = recovery.checkpoint(source, "endless_15f", 3, "full_3")
            if (
                not mirror_input_guard.idle(display)
                or not owned()
                or info["floor"] != 14
                or info["attempt"] != 1
                or info.get("repair")
                or info["source"] != source.name
            ):
                return False
            initial, code = recovery.inspect_screen(display=display, no_save=True)
            if (
                code
                or not verify(source, Path(folder), info, initial, display, refused=denied)
                or not mirror_input_guard.idle(display)
                or not _reviewed_pair(loop, state, source, denied)
                or _route_fix(loop, state["commit_at_launch"]) != version
            ):
                return False
        if not owned():
            return False
        candidate = dict(
            state,
            recover_from=str(source),
            local_recovery=dict(
                source=source.name,
                kind="boss_map",
                floor=14,
                attempt=info["attempt"],
                previous=state["commit_at_launch"],
                verified_version=version,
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
        loop.log("十四层原首领地图与两次实拍一致，交由原控制器复核，不进存档菜单")
        return True
    except (
        OSError,
        ValueError,
        AttributeError,
        TypeError,
        KeyError,
        RuntimeError,
        IndexError,
        subprocess.SubprocessError,
    ) as exc:
        loop.log(f"十四层原路线未获确认，保留现场 {str(exc)[:120]}")
        return False
