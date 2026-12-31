"""Bounded recovery after verified progress or an isolated relogin of a stalled farm.

Planning and reading history never consume a recovery. Only the exclusive
runner may reserve it, and the same floor of the original run cannot reserve twice.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from module.expert.battle_evidence import valid_battle_budget, valid_marker
from scripts.ops import (
    farm_doll,
    game_runtime,
    managed_display,
    mirror_dawn_finish,
    mirror_dawn_handoff,
    mirror_noir_permit,
    mirror_reward_handoff,
    pearl_reward,
)
from scripts.ops.mirror_state import read_json

OPS = Path(__file__).resolve().parents[2] / "logs" / "ops"
STATE = game_runtime.STATE / "battle-repairs"
ERRORS = (AttributeError, IndexError, KeyError, TypeError, OSError, ValueError, OverflowError)


def now():
    return time.time()


def game_start():
    from scripts.ops.mirror_recovery import current_game_start

    return current_game_start()


def _require(condition, reason="修复凭据不一致，保留原局"):
    if not condition:
        from scripts.ops.mirror_recovery import RecoveryDenied

        raise RecoveryDenied(reason)


def _files(source, push):
    root = OPS / "mirror_loop" if push else OPS
    prefix = "run" if push else "farm"
    if source.parent.resolve() != root.resolve() or source.parent.is_symlink() or source.is_symlink():
        return []
    return sorted(
        p for p in source.parent.glob(prefix + "_*") if p.is_dir() and re.fullmatch(prefix + r"_\d{8}_\d{6}", p.name)
    )


def _path(plan):
    suffix = "-reward" if plan.get("kind") in ("encounter_reward", pearl_reward.KIND) else ""
    if plan.get("kind")==pearl_reward.KIND and plan.get("prior_gift"):
        suffix="-reward-next"
    if plan.get("kind") == mirror_dawn_finish.KIND:
        suffix = "-extension"
    return STATE / f"{plan['origin']}-f{plan['floor']}{suffix}.json"


def _signature(s):
    return (
        s["mode"],
        s["team"],
        s["formation_number"],
        s["starlight_preset"],
        s["max_floor"],
        s["entry_starlight"],
        s["modules_before"],
        s["gift_systems"],
    )


def _history(source, s, h, count):
    """Trace adjacent landings, including the old segment with a confirmed but unloaded ledger."""
    from scripts.ops import mirror_recovery as rc

    paths = _files(source, s["mode"] == "endless_15f")
    if source not in paths or paths.index(source) < count:
        return
    chain = paths[paths.index(source) - count : paths.index(source) + 1]
    if any(
        p.is_symlink()
        or any((p / f).is_symlink() for f in ("cycle_summary.json", "last_progress.json", "recovery.json"))
        for p in chain
    ):
        return
    ledger = source
    child = source
    row, beat = s, h
    for attempt, parent in zip(range(count, 0, -1), reversed(chain[:-1])):
        rec = row["recovery"]
        saved = read_json(parent / "cycle_summary.json")
        last = read_json(parent / "last_progress.json")
        expected = rc._describe_interruption(parent, s["mode"], s["team"], s["starlight_preset"], saved, last)
        if (
            not rec
            or rec.get("repair")
            or rec != read_json(child / "recovery.json")
            or rec["source"] != parent.name
            or rec["attempt"] != attempt
            or rec["resumed_scene"] != "battle"
            or rec["floor"] != row["max_floor"]
            or row["start_floor"] != rec["floor"]
            or any(rec.get(k) != v for k, v in expected.items())
            or saved.get("outcome") != "stuck_battle_timeout"
            or row["opening_cost"] != 0
            or _signature(saved) != _signature(s)
            or saved.get("modules_after") is not None
            or saved.get("starlight_after") is not None
            or not saved["interrupted_at"] <= rec["confirmed_at"] <= beat["started_at"] <= rec["confirmed_at"] + 30
        ):
            return
        if attempt == 3:
            if not farm_doll.confirmed_history(parent, saved, last, rec):
                return
            if not row.get("advisor_source"):
                if row.get("owned_gifts") != [] or any(row["trial_ledger"].values()):
                    return
                ledger = parent
        if not (attempt == 3 and ledger == parent) and row.get("advisor_source") != parent.name:
            return
        child, row, beat = parent, saved, last
    previous = row.get("recovery") or {}
    if previous.get("floor") == s["max_floor"]:
        return
    saved = read_json(ledger / "cycle_summary.json")
    if not (
        isinstance(saved.get("owned_gifts"), list)
        and saved["owned_gifts"]
        and all(isinstance(g, str) and g for g in saved["owned_gifts"])
        and isinstance(saved.get("trial_ledger"), dict)
        and saved["trial_ledger"]
    ):
        return
    return chain[0], ledger, saved, row


def _progress(s, event, before, current):
    """A new keyboard submission, clock reset or unconfirmed wave cannot qualify."""
    markers = event.get("recent_wave_turns") or []
    return (
        s.get("advisor_source") == s["recovery"]["source"]
        and len(s["battle_events"]) == 1
        and event["verified_advances"] >= 1
        and event["attempt_advances"] == event["verified_advances"]
        and before[1] == current[1]
        and (before[0], before[2]) < (current[0], current[2])
        and markers
        and markers[-1] == current
        and before in markers
        and not event.get("unconfirmed_wave_turn")
        and not event.get("interrupted_by")
        and not s.get("recovery", {}).get("pending_retry")
        and not event.get("wave_resyncs")
    )


def _doll_stop(source, event, origin, saved, base):
    """Require the original boss route, an unchanged empty selection and a real ledger."""
    import cv2

    from tasks.battle.stalled_doll import controls, same_board

    row = base["floor_decisions"][-1]
    if (
        event["recent_wave_turns"] != [[1, 1, 3]]
        or event["verified_advances"] != 0
        or event.get("wave_rosters")
        != [dict(attempt=1, wave=1, first_turn=3, first_visible=7, last_turn=3, last_visible=7)]
        or base["opening_cost"] != 30
        or base["start_floor"] != 0
        or base.get("recovery")
        or row["floor"] != 3
        or row["pack_exit"] != {"title": "破坏性", "left_screen": True}
        or row["last_pack"]["candidate"] != "破坏性"
        or row["last_pack"]["refresh"] is not False
        or row["last_route"]["path"] != ["boss"]
        or row["last_route"]["enter_clicked"] is not True
        or not 0 < base["last_map_starlight"]
        or saved["owned_gifts"] != base["owned_gifts"]
        or saved["trial_ledger"] != base["trial_ledger"]
    ):
        return False
    pair = []
    for folder in (origin, source):
        (shot,) = folder.glob("stuck_oscillation_f3_*.jpg")
        if shot.is_symlink():
            return False
        image = cv2.imread(str(shot))
        if controls(image) not in ("empty", "hover_empty"):
            return False
        pair.append(image)
    return same_board(*pair, assigned=True)


def _plan(source, s, h, info, *, inspect_stall=False):
    from scripts.ops.mirror_recovery import RecoveryDenied

    count = info["attempt"] - 1
    mode, team, formation, preset, floor, stars, modules, systems = _signature(s)
    push = mode == "endless_15f" and team in (2, 3) and preset == "full_3"
    farm = (mode, team, preset, floor) == ("farm_hard", 2, "value", 3)
    if (
        count not in (2, 3)
        or (not push and not farm)
        or team != formation
        or systems != (["charge", "tremor"] if team == 3 else ["bleed", "charge"])
        or s.get("outcome") != "stuck_battle_timeout"
        or s.get("modules_after") is not None
        or s.get("starlight_after") is not None
        or type(modules) is not int
        or modules < 20
        or type(stars) is not int
        or not (stars >= 1100 if push else 30 <= stars < 1100)
        or not isinstance(s["battle_events"], list)
        or len(s["battle_events"]) != 1
        or h.get("scene") != ("extreme_battle" if push else "battle")
        or h["modules_before"] != modules
        or h["floor"] != floor
        or info.get("skip_skill_floor")
        or info.get("pending_retry")
        or not h["started_at"] <= h["last_progress_at"] <= s["interrupted_at"] <= now()
        or now() - s["interrupted_at"] > 86400
    ):
        return
    event, prior, beat = s["battle_events"][-1], s["recovery"], h["battle"]
    old, current = prior["last_wave_turn"], event["last_wave_turn"]
    if (
        not valid_marker(old)
        or not valid_marker(current)
        or not valid_battle_budget(event)
        or event["floor"] != floor
        or event["stalled"] is not True
        or event["deadline_reached"] is not True
        or event["deadline_kind"] != "stage_timeout"
        or event.get("exit_scene")
        or event.get("interrupted_by")
        or event["battle_restarts"] != 0
        or beat["battle_restarts"] != 0
        or beat["last_wave_turn"] != current
        or event["verified_advances"] != beat["verified_advances"]
        or beat.get("unconfirmed_wave_turn")
        or event.get("unconfirmed_wave_turn")
        or prior.get("repair")
    ):
        return
    try:
        history = _history(source, s, h, count)
    except RecoveryDenied:
        return
    if not history:
        return
    origin, ledger, saved, base = history
    game = game_start()
    common = dict(origin=origin.name, floor=floor, team=team, ledger=ledger.name, game=game)
    if not game:
        return
    if (
        count == 2
        and game <= prior["started_at"]
        and now() - s["interrupted_at"] <= 1800
        and _progress(s, event, old, current)
    ):
        return dict(common, kind="turn_advanced", previous=old, observed=current)
    changed_game = s["interrupted_at"] < game <= now()
    if (
        farm
        and old == current == [1, 1, 3]
        and (changed_game or inspect_stall)
        and _doll_stop(source, event, origin, saved, base)
    ):
        shop = base["floor_decisions"][-1]["shops"][-1]
        if (
            shop["returned"] is True
            and not shop["unconfirmed"]
            and not shop["unattributed_delta"]
            and type(shop["exit"]) is int
            and shop["exit"] >= 0
        ):
            return dict(
                common,
                kind="relogged_doll" if changed_game else "still_stalled",
                pack="破坏性外力",
                map_stars=base["last_map_starlight"],
                map_coins=shop["exit"],
            )


def consider(source, saved, heartbeat, info, maximum):
    from scripts.ops.mirror_recovery import RecoveryDenied

    if (info.get("noir_opening") and info["attempt"] == maximum == 2
            and mirror_noir_permit.permission(source).exists()):
        return mirror_noir_permit.consider(source, info)
    if 1 <= info["attempt"] <= maximum:
        plan = mirror_dawn_handoff.evidence(source, saved, heartbeat, info)
        if plan:
            _require(not _path(plan).exists() and not _path(plan).is_symlink(), "本局五层再战已接回")
            proposal = dict(info, repair=plan)
            # The coordinator must not start a child on an unrelated screen.
            # The child independently checks two new frames under its own lock.
            paths = _files(source, False)
            if paths[-1:] == [source]:
                _require(mirror_dawn_handoff.preflight(proposal), "未核实同局黎明再战第二回合")
            elif paths[-2:-1] == [source] and (paths[-1] / "cycle_summary.json").is_file():
                _require(mirror_dawn_handoff.preflight(proposal, paths[-1]), "上次读数与当前黎明盘面不符")
            return proposal
        return info
    try:
        plan = _plan(source, saved, heartbeat, info)
        if not plan and (plan := pearl_reward.evidence(source, saved, heartbeat, info)):
            plan=pearl_reward.next_gift(source,plan)
            _require(not _path(plan).exists() and not _path(plan).is_symlink() and pearl_reward.live(plan),
                     "未见同一场珍珠战后的未确认饰品，不再出战")
            return dict(info, attempt=maximum, repair=plan)
        if not plan and (saved.get("recovery") or {}).get("repair"):
            plan = mirror_reward_handoff.evidence(source, saved, heartbeat, info)
            if plan and not mirror_reward_handoff.current_panel(plan):
                _require(False, "首领战尚未到达奖励页，不重复续接")
        if plan and not _path(plan).exists() and not _path(plan).is_symlink():
            return dict(info, repair=plan)
    except ERRORS:
        pass
    raise RecoveryDenied("同一层续局次数已达上限")


def preflight_balance(source, target, info):
    """Cross one pre-entry stop only if the archive proves a completed free conversion."""
    from scripts.ops.mirror_credit import _field, _ocr

    paths = _files(source, info["mode"] == "endless_15f")
    if info["repair"]["kind"] == mirror_noir_permit.KIND:
        mirror_noir_permit.check_target(source, target, info)
        return None
    if info["repair"]["kind"]==pearl_reward.KIND and info["repair"].get("prior_gift"):
        _require(paths[-3:]==[source,source.parent/info["repair"]["prior_gift"],target])
        return None
    if paths[-2:] == [source, target]:
        return None
    if info["repair"]["kind"] == "dawn_retry":
        _require(len(paths) >= 3 and paths[-3] == source and paths[-1] == target
                 and mirror_dawn_handoff.refused(paths[-2], info), "上次黎明检查不是无输入停止")
        return None
    _require(
        len(paths) >= 3
        and paths[-3] == source
        and paths[-1] == target
        and info["repair"]["kind"] == "relogged_doll"
        and info["repair"]["game"] == game_start()
    )
    prior = paths[-2]
    names = [
        "cycle_summary.json",
        "recover_save_before.png",
        "recover_save_again.png",
        "recover_balance_1.png",
        "recover_balance_2.png",
        "recover_balance_3.png",
    ]
    _require(not prior.is_symlink() and {f.name for f in prior.iterdir()} == set(names))
    for name in names:
        p = prior / name
        _require(
            p.is_file()
            and not p.is_symlink()
            and game_start() <= p.stat().st_mtime <= now()
            and now() - p.stat().st_mtime <= 3600
        )
    stopped = read_json(prior / names[0])
    _require(
        stopped.get("mode") == "farm_hard"
        and stopped.get("team") == 2
        and stopped.get("outcome") == "recovery_denied"
        and not stopped.get("recovery")
        and not stopped.get("max_floor")
        and stopped.get("error_detail") == "界面不明或已有控制程序"
    )
    for name in names[1:3]:
        page = _ocr(prior / name)
        _require(
            page[1] == (2560, 1440)
            and _field(page, 2317, 229, 50, 26) == str(info["entry_starlight"])
            and _field(page, 2102, 400, 165, 36) == info["repair"]["pack"] + "[HARD]"
            and _field(page, 2217, 990, 45, 36) == "进入"
        )

    def totals(page):
        _require(page[1] == (2560, 1440))
        return (_field(page, 929, 1282, 55, 25), _field(page, 782, 1346, 80, 27), _field(page, 1105, 1346, 85, 27))

    pre = totals(_ocr(prior / names[3]))
    _require(pre == totals(_ocr(prior / names[4])))
    count, stamina, lunacy = pre
    _require(
        count
        and stamina
        and lunacy
        and count.isdigit()
        and lunacy.isdigit()
        and int(count) >= 20
        and re.fullmatch(r"[0-9]{1,3}/[0-9]{2,3}", stamina)
    )
    energy, maximum = map(int, stamina.split("/"))
    post = int(count) + energy // 20
    page = _ocr(prior / names[5])
    _require(
        energy >= 20
        and _field(page, 2072, 122, 140, 24) == "脑啡肽模块制作完毕"
        and _field(page, 1585, 622, 70, 22) == f"拥有{post}"
        and totals(page)[1:] == (f"{energy % 20}/{maximum}", lunacy)
    )
    return post


def claim(source, target, info):
    from scripts.ops import mirror_recovery as rc

    plan = info["repair"]
    preflight_balance(source, target, info)
    _require(
        not target.is_symlink()
        and not (target / "recovery.json").exists()
        and not (target / "last_progress.json").exists()
        and info == rc.checkpoint(source, info["mode"], info["team"], info["preset"])
    )
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(_path(plan), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as out:
            json.dump(dict(target=target.name, checkpoint=info, at=now()), out)
            out.flush()
            os.fsync(out.fileno())
    except OSError as exc:
        raise rc.RecoveryDenied("此原局本层修复机会已占用") from exc


def verify_menu(info, screen, *, dialog):
    _require(type(info.get("landing_modules")) is int and info["landing_modules"] >= 20)
    return _save_card(info, screen, dialog=dialog)


def _save_card(info, screen, *, dialog):
    from scripts.ops import mirror_recovery as rc

    plan = info["repair"]
    _require(
        plan["kind"] == "relogged_doll"
        and info["team"] == plan["team"] == 2
        and info["mode"] == "farm_hard"
        and info["preset"] == "value"
        and info["floor"] == 3
        and screen.get("image_size") == [2560, 1440]
    )
    result = rc.check_save(info, screen, dialog=dialog)
    labels = [i for i in screen["ocr_items"] if 1868 < i["cx"] < 2458 and 348 < i["cy"] < 461]
    _require(
        len(labels) == 1
        and labels[0]["text"].replace(" ", "") == plan["pack"] + "[HARD]"
        and labels[0]["score"] >= 0.88,
        "原存档的困难卡包不匹配",
    )
    return result


def changed_turn(summary):
    """One extra coordinator slot, only for the audited turn change; never erase strikes."""
    proof = summary.get("recovery_change")
    events = summary.get("battle_events", summary.get("battles"))
    try:
        if not proof or proof.get("kind") != "turn_advanced" or len(events) != 1:
            return False
        event = events[0]
        old, new = proof["previous"], proof["observed"]
        return (
            valid_marker(old)
            and valid_marker(new)
            and old[1] == new[1]
            and (old[0], old[2]) < (new[0], new[2])
            and old in event["recent_wave_turns"]
            and event["last_wave_turn"] == event["recent_wave_turns"][-1] == new
            and event["floor"] == proof["floor"] == summary["max_floor"]
            and event["verified_advances"] > 0
            and event["battle_restarts"] == 0
            and event["deadline_kind"] == "stage_timeout"
            and not event.get("exit_scene")
            and not event.get("unconfirmed_wave_turn")
            and valid_battle_budget(event)
        )
    except ERRORS:
        return False


def _owned(info, display):
    from scripts.ops import watchdog_mirror as wd

    return (
        managed_display.enabled()
        and managed_display.matches(display)
        and info["repair"]["game"] == game_start()
        and len(wd.scan_procs()[1]) == 1
        and not any(pid != os.getpid() for pid in wd.scan_procs()[0])
    )


def _sample(out, tag, display):
    from scripts.ops import mirror_recovery as rc

    shot = out / f"recover_{tag}.png"
    screen, code = rc.inspect_screen(display=display, save_path=shot, quiet=False)
    _require(not code and screen.get("display") == display and screen.get("saved_path") == str(shot))
    if (
        tag == "balance_3"
        and screen.get("scene") == "lobby_with_modal"
        and not screen.get("danger_flags")
        and "脑啡肽模块制作完毕" in rc._words(screen)
    ):
        # The conversion toast can outlive the UI closing. No confirmation
        # or cancel input is allowed on this intermediate frame.
        time.sleep(0.8)
        return _sample(out, "balance_settled", display)
    rc.check_screen(screen)
    return screen


def _reserve(source, out, info, display):
    _require(_owned(info, display))
    claim(source, out, info)
    _require(_owned(info, display))


def _battle(source, out, info, initial, display):
    from scripts.ops import mirror_recovery as rc

    a, b, turn = info["last_wave_turn"]
    expected = f"WAVE {a}/{b}", turn
    for n in (1, 2):
        tag = f"battle_{n}"
        screen = _sample(out, tag, display)
        for shot in (initial, screen):
            rc.check_screen(shot)
            _require(
                shot["scene"] == "battle"
                and shot.get("floor_hint") in (None, info["floor"])
                and shot.get("wave_hint") in (None, expected[0])
            )
        _require(rc._battle_hud(out / f"recover_{tag}.png") == expected, "未核实原战斗的新回合")
    _reserve(source, out, info, display)
    info["verified_hud"] = list(expected)
    rc.record_resume(info, out, "battle")
    return True, info["modules_before"]


def _button(auto, name, center, info, display):
    target = auto.find_element(name, take_screenshot=True, model="normal")
    _require(
        target and all(abs(a - b) < 65 for a, b in zip(target, center)) and _owned(info, display),
        f"未确认原局导航按钮 {name}",
    )
    auto.mouse_click(int(target[0]), int(target[1]))
    auto.sleep(2)


def _back_arrow(path):
    """The 1440p save page uses a smaller arrow than the normal lobby back button."""
    import cv2

    frame = cv2.imread(str(path))
    if frame is None or frame.shape != (1440, 2560, 3):
        return False
    mask = frame[65:116, 137:237, 2] > 80
    return bool(
        0.18 <= mask.mean() <= 0.25
        and mask[22:33, 24:86].mean() >= 0.94
        and mask[12:42, 35:45].mean() >= 0.84
        and mask[12:20, 54:86].mean() < 0.08
        and max(strip.mean() for strip in (mask[:6], mask[45:], mask[:, 87:], mask[:, :16])) < 0.05
    )


def confirm_modules(read, convert, minimum):
    """Free conversion never hides a pending daily debit or increases an unknown balance."""

    def pair():
        count, stamina = read()
        _require(
            type(count) is int
            and count >= max(20, minimum)
            and type(stamina) is int
            and 0 <= stamina <= 999
            and read() == (count, stamina),
            "大厅模块和体力未通过双读",
        )
        return count, stamina

    count, stamina = pair()
    if stamina < 20:
        return count
    _require(convert() is True, "原局接回前免费压饼未完成")
    after, left = pair()
    _require(
        after == count + stamina // 20 and 0 <= left < 20 and left in (stamina % 20, stamina % 20 + 1),
        "压饼前后账目不一致",
    )
    return after


def _open_menu(auto, out, info, initial, display, read_resources, minimum):
    from scripts.ops import daily_schedule
    from scripts.ops import mirror_recovery as rc

    _require(daily_schedule.DailyPlan().status() == "complete", "先核实今日任务")
    if initial["scene"] == "mirror_map":
        # The entrance has no module counter. Go back only from the identified
        # save card, never from a dungeon map, a shop or a progress dialog.
        _save_card(info, initial, dialog=False)
        for tag in ("save_before", "save_again"):
            _save_card(info, _sample(out, tag, display), dialog=False)
            _require(_back_arrow(out / f"recover_{tag}.png"), "未确认入口左上角返回箭头")
        _require(_owned(info, display) and auto.mouse_click_settled(190, 93) is True)
        auto.sleep(2)
    else:
        _require(initial["scene"] == "lobby")
    reads = iter(range(1, 5))

    def read():
        page = _sample(out, f"balance_{next(reads)}", display)
        _require(page["scene"] == "lobby" and {"驾驶席", "玻璃窗"} <= set(rc._words(page)))
        return read_resources()[:2]

    def convert():
        from tasks.base.make_enkephalin_module import make_enkephalin_module

        _require(_owned(info, display) and daily_schedule.DailyPlan().status() == "complete")
        return make_enkephalin_module(cancel=True, skip=False)

    modules = confirm_modules(read, convert, minimum)
    if not auto.find_element("home/mirror_dungeons_assets.png", take_screenshot=True, model="normal"):
        _button(auto, "home/drive_assets.png", (1963, 1264), info, display)
        _require(_sample(out, "drive", display)["scene"] == "lobby")
    _button(auto, "home/mirror_dungeons_assets.png", (882, 439), info, display)
    return modules


def _landing(screen, info):
    from scripts.ops import mirror_recovery as rc

    rc.check_screen(screen)
    labels = rc._words(screen)
    if screen["scene"] != "mirror_map" or screen.get("floor_hint") != info["floor"]:
        return False
    if not (
        "正在探索第3层" in labels
        and not any(
            k in "".join(labels)
            for k in ("迷宫进度", "继续", "取消", "探索状态", "终止", "选择主题", "重试", "CONNECTING")
        )
    ):
        return False
    items = screen["ocr_items"]
    stars = [
        i["text"]
        for i in items
        if 1995 <= i["cx"] <= 2150 and 59 <= i["cy"] <= 125 and i["text"].isdigit() and i.get("score", 0) >= 0.85
    ]
    coins = [
        i["text"]
        for i in items
        if 2185 <= i["cx"] <= 2330 and 59 <= i["cy"] <= 125 and i["text"].isdigit() and i.get("score", 0) >= 0.85
    ]
    return (
        stars == [str(info["repair"]["map_stars"])]
        and coins == [str(info["repair"]["map_coins"])]
        and any(
            i["text"].replace(" ", "") == info["repair"]["pack"]
            and i.get("score", 0) >= 0.85
            and 50 <= i["cx"] <= 275
            and 240 <= i["cy"] <= 300
            for i in items
        )
    )


def _resume_save(source, out, info, initial, display, auto, read_resources, minimum):
    from scripts.ops import mirror_recovery as rc

    modules = _open_menu(auto, out, info, initial, display, read_resources, minimum)
    context = dict(info, landing_modules=modules)
    for tag in ("menu", "menu_check"):
        verify_menu(context, _sample(out, tag, display), dialog=False)
    _button(auto, "mirror/road_to_mir/enter_assets.png", (2210, 990), info, display)
    buttons = [verify_menu(context, _sample(out, tag, display), dialog=True) for tag in ("dialog", "confirm")]
    _require(all(abs(a - b) <= 5 for a, b in zip(*buttons)))
    _reserve(source, out, info, display)
    button = verify_menu(context, _sample(out, "final", display), dialog=True)
    _require(all(abs(a - b) <= 5 for a, b in zip(button, buttons[-1])) and _owned(info, display))
    info.update(landing_modules=modules, continue_position=list(button), menu_verified_at=now())
    auto.mouse_click(*button)
    auto.sleep(2)
    for _ in range(8):
        current = _sample(out, "after", display)
        if current["scene"] not in ("unknown", "loading", "pause_dialog"):
            break
        auto.sleep(1)
    _require(
        _landing(current, info) and _landing(_sample(out, "after_check", display), info) and _owned(info, display),
        "继续后未核实原困难楼层、卡包和星芒",
    )
    rc.record_resume(info, out, "mirror_map")
    return True, modules


def land(source, out, info, initial, display, auto, read_resources, minimum):
    from scripts.ops import mirror_recovery as rc

    try:
        _require(
            _owned(info, display)
            and initial["display"] == display
            and not out.is_symlink()
            and not (out / "recovery.json").exists()
            and not (out / "last_progress.json").exists()
        )
        previous = preflight_balance(source, out, info)
        if info["repair"]["kind"] == mirror_noir_permit.KIND:
            return mirror_noir_permit.land(source, out, info, initial, display, minimum)
        if info["repair"]["kind"] == mirror_dawn_finish.KIND:
            return mirror_dawn_finish.land(source, out, info, initial, display, minimum)
        if info["repair"]["kind"] == "encounter_reward":
            return mirror_reward_handoff.land(source,out,info,initial,display,minimum)
        if info["repair"]["kind"] == pearl_reward.KIND:
            return pearl_reward.land(source,out,info,initial,display,minimum,auto)
        rc.check_screen(initial)
        if previous is not None:
            _require(initial["scene"] == "lobby" and read_resources()[0] == previous, "前次压饼后的模块余额不一致")
        if info["repair"]["kind"] == "turn_advanced":
            _require(info["modules_before"] >= max(minimum, 20))
            return _battle(source, out, info, initial, display)
        if info["repair"]["kind"] == "dawn_retry":
            _require(info["modules_before"] >= max(minimum, 20))
            prior = _files(source, False)[-2]
            _require(mirror_dawn_handoff.verify(info, display, out, initial, None if prior == source else prior),
                     "黎明再战现场已变化")
            _reserve(source, out, info, display)
            info["verified_hud"] = list(mirror_dawn_handoff.HUD)
            rc.record_resume(info, out, "battle")
            return True, info["modules_before"]
        _require(info["repair"]["kind"] == "relogged_doll")
        return _resume_save(source, out, info, initial, display, auto, read_resources, minimum)
    except ERRORS as exc:
        raise rc.RecoveryDenied("原局修复资料不完整，停止续接") from exc


def restore(advisor, source, out, info):
    """History must match the reservation and landing. Never request permission a second time."""
    from scripts.ops import mirror_recovery as rc

    try:
        plan = info["repair"]
        token = read_json(_path(plan))
        original = token["checkpoint"]
        if (
            token["target"] != out.name
            or out.is_symlink()
            or plan["game"] != game_start()
            or not token["at"] <= info["confirmed_at"] <= token["at"] + 180
            or any(info.get(key) != value for key, value in original.items())
            or plan != original["repair"]
            or _path(plan).is_symlink()
        ):
            return False
        s, h = (read_json(source / f) for f in ("cycle_summary.json", "last_progress.json"))
        if plan["kind"] == mirror_dawn_finish.KIND:
            return mirror_dawn_finish.restore(advisor, source, s, h, info, original)
        expected = rc._describe_interruption(source, info["mode"], info["team"], info["preset"], s, h)
        if plan["kind"] == pearl_reward.KIND:
            return pearl_reward.restore(advisor,source,s,h,info,expected,original)
        if plan["kind"] == mirror_noir_permit.KIND:
            return mirror_noir_permit.restore(advisor, source, out, info, expected, original, s)
        if original != dict(expected, repair=plan):
            return False
        if plan["kind"] == "dawn_retry":
            if (info["resumed_scene"] != "battle" or info["verified_hud"] != list(mirror_dawn_handoff.HUD)
                    or mirror_dawn_handoff.evidence(source, s, h, expected) != plan
                    or not rc._restore_history(advisor, s)):
                return False
            rc._restore_fusion_history(advisor, source, info["floor"])
            advisor.current_pack_name = plan["pack"]
            advisor.confirmed_pack = (info["floor"], plan["pack"])
            return True
        if plan["kind"] == "encounter_reward":
            if (info.get("reward_only_landing") is not True or info["resumed_scene"] != "mirror_map"
                    or mirror_reward_handoff.evidence(source,s,h,expected)!=plan
                    or not rc._restore_history(advisor,s)):
                return False
            advisor.current_pack_name = plan["pack"]
            advisor.confirmed_pack = (info["floor"],plan["pack"])
            return True
        history = _history(source, s, h, info["attempt"] - 1)
        if not history:
            return False
        root, ledger, saved, _ = history
        if (
            root.name != plan["origin"]
            or ledger.name != plan["ledger"]
            or (
                plan["kind"] == "relogged_doll"
                and (
                    info["resumed_scene"] != "mirror_map"
                    or info["landing_modules"] < 20
                    or len(info["continue_position"]) != 2
                )
            )
        ):
            return False
        if plan["kind"] == "turn_advanced":
            a, b, t = info["last_wave_turn"]
            if info["resumed_scene"] != "battle" or info["verified_hud"] != [f"WAVE {a}/{b}", t]:
                return False
        if not rc._restore_history(advisor, saved):
            return False
        rc._restore_fusion_history(advisor, root, info["floor"])
        rc._restore_selected_pack(advisor, root, info["floor"])
        if plan.get("pack"):
            advisor.current_pack_name = plan["pack"]
            advisor.confirmed_pack = (info["floor"], plan["pack"])
        if info["mode"] == "endless_15f" and hasattr(advisor, "exhausted_s1"):
            from scripts.ops.mirror_endurance import restore_decisions

            restore_decisions(advisor, source, info["floor"])
        return True
    except (*ERRORS, rc.RecoveryDenied):
        return False


def _unchanged_failure(folder, *, last):
    row = read_json(folder / "cycle_summary.json")
    (event,) = row["battle_events"]
    proof = event["damage_fallback"]
    sent = (
        proof["damage_input"] == "sent"
        and proof["before"] == ["empty", "empty"]
        and proof["after"] in (["empty"], ["hover_empty"])
    )
    hovered = (
        last
        and proof["damage_input"] == "not_attempted"
        and proof["before"] == ["hover_empty"]
        and proof["after"] == []
    )
    return (
        row["outcome"] == "stuck_battle_timeout"
        and event.get("verified_advances") == 0
        and event["last_wave_turn"] == event["recent_wave_turns"][-1] == proof["marker"] == [1, 1, 3]
        and proof["ready"] is False
        and proof["start_input"] == "not_attempted"
        and "targeting" not in proof and (sent or hovered)
    )


def reserve_restart(source, stable, close):
    """Only a fresh pair of failed, unassigned doll turns warrants a single isolated relogin."""
    from scripts.ops import mirror_recovery as rc

    try:
        if _files(source, False)[-1:] != [source]:
            return False
        s, h = (read_json(source / name) for name in ("cycle_summary.json", "last_progress.json"))
        prior = s["recovery"]
        if (
            prior["attempt"] != rc.MAX_SAME_FLOOR
            or not 0 <= now() - s["interrupted_at"] <= 180
            or not 0 < game_start() <= prior["started_at"]
            or not _unchanged_failure(source, last=True)
        ):
            return False
        info = rc._describe_interruption(source, "farm_hard", 2, "value", s, h)
        plan = _plan(source, s, h, info, inspect_stall=True)
        if (
            not plan
            or plan.get("kind") != "still_stalled"
            or _path(plan).exists()
            or not _unchanged_failure(source.parent / prior["source"], last=False)
        ):
            return False
        marker = _path(plan).with_suffix(".relogin")
        if marker.exists() or not stable() or read_json(source / "cycle_summary.json") != s:
            return False
        STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
        with marker.open("x") as out:
            json.dump(dict(source=source.name, game=plan["game"], at=now()), out)
            out.flush()
            os.fsync(out.fileno())
        return bool(close())
    except (*ERRORS, rc.RecoveryDenied):
        return False


def same_idle_board(source, display):
    import tempfile

    import cv2

    from scripts.ops import mirror_recovery as rc
    from tasks.battle.stalled_doll import controls, same_board

    (shot,) = source.glob("stuck_oscillation_f3_*.jpg")
    previous = cv2.imread(str(shot))
    with tempfile.TemporaryDirectory() as folder:
        for n in (1, 2):
            path = Path(folder) / f"frame-{n}.png"
            screen, code = rc.inspect_screen(display=display, save_path=path)
            rc.check_screen(screen)
            image = cv2.imread(str(path))
            if (
                code
                or screen["scene"] != "battle"
                or screen["display"] != display
                or controls(image) not in ("empty", "hover_empty")
                or not same_board(previous, image, assigned=n == 1)
            ):
                return False
            previous = image
    return True
