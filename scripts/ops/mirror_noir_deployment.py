"""Resume a verified six-person deployment after the first battle without navigating away."""

from __future__ import annotations

import re
import time

from PIL import Image

from module.perception import noir_selection as six
from scripts.ops import managed_display, mirror_repair, mirror_teams
from scripts.ops.mirror_state import read_json

FILES = ("recovery.json", "floor_decisions.json", "last_progress.json", "unverified_after.png", "cycle_summary.json")
SIX = [i + 1 for i in six.SLOTS]
DENIED = "未能核对同局六人备战、队伍或原始进度，保留现场"


def hold(profile, outcome, detail):
    from scripts.ops.mirror_noir_opening import ERROR

    return ((profile.get("noir_six") or {}).get("state") == "verified"
            and outcome == "exception:RuntimeError"
            and detail in (ERROR, "黑派原备战选择已变化，未重排或提交", "黑派备战两帧不一致，保留现场"))


def require(ok):
    mirror_repair._require(ok, DENIED)


def _origin(source, saved):
    """The opening approval is historical evidence only. Never issue it again."""
    from scripts.ops import mirror_noir_opening as gate
    from scripts.ops import mirror_noir_permit

    prior = saved["recovery"]
    proof = prior["noir_opening"]
    plan = prior["repair"]
    require(
        plan["kind"] == mirror_noir_permit.KIND
        and plan["floor"] == prior["floor"] == saved["start_floor"] == 1
        and prior["team"] == plan["team"] == 3
        and plan["attempt"] == prior["attempt"] == 3
        and all(re.fullmatch(r"run_\d{8}_\d{6}", name) for name in (plan["origin"], plan["source"], plan["stop"]))
        and plan["origin"] == proof["origin"]
        and plan["source"] == saved["advisor_source"] == prior["source"]
        and plan["origin"] < plan["source"] < plan["stop"] < source.name
        and prior["modules_before"] == saved["modules_before"]
        and prior["entry_starlight"] == saved["entry_starlight"]
        and prior == read_json(source / "recovery.json")
        and prior["resumed_scene"] == "mirror_map"
        and prior["mode"] == saved["mode"]
        and prior["preset"] == saved["starlight_preset"]
    )
    token = mirror_repair._path(plan)
    receipt = read_json(token)
    old = source.parent / plan["source"]
    stop = source.parent / plan["stop"]
    require(
        not token.is_symlink()
        and receipt["target"] == source.name
        and receipt["checkpoint"]["repair"] == plan
        and all(prior[k] == v for k, v in receipt["checkpoint"].items())
        and 0 <= prior["confirmed_at"] - receipt["at"] <= 180
        and gate._matches_files(old, proof)
        and gate.signature(stop, mirror_noir_permit.FILES) == plan["files"]
        and 0 < plan["game"] <= proof["original_start"] < prior["confirmed_at"]
    )
    return plan["game"]


def describe(source, s, h, mode, team, preset):
    from scripts.ops import mirror_noir_opening as gate
    from scripts.ops import mirror_recovery as rc

    try:
        floor = h["floor"]
        require(
            (mode, team, preset) == ("endless_15f", 3, "full_3")
            and gate.stopped(s)
            and s["error_detail"] == gate.ERROR
            and mirror_teams.push_matches(s, exact=True)
            and s["mode"] == mode
            and s["team"] == team
            and s["formation_number"] == 3
            and s["starlight_preset"] == preset
            and s["noir_dyehouse"] is True
            and s["noir_faust"] == mirror_teams.MAO_FAUST
            and s["noir_six"] == dict(state="verified", floor=floor, selected=SIX)
            and type(floor) is int
            and 2 <= floor == s["max_floor"] <= 15
            and s["opening_cost"] == 0
            and s["opening_bonus"] == [3] * 10
            and s["entry_starlight"] >= 1100
            and s["modules_before"] == h["modules_before"] >= 20
            and s["modules_after"] is s["starlight_after"] is None
            and s["owned_gifts"]
            and s["trial_ledger"]
            and s["telemetry"]["casualties"] == s["telemetry"]["defeats"] == 0
            and h["scene"] == "search_road"
            and not h.get("battle")
            and not any(source.glob("reward*.png"))
            and not (source / "recovery.json").is_symlink()
            and source.name == read_json(source / "floor_decisions.json")["run"]
            and read_json(source / "cycle_summary.json") == s
            and read_json(source / "last_progress.json") == h
        )
        files = gate.signature(source, FILES)
        game = _origin(source, s)
        row = s["floor_decisions"][-1]
        route = row["last_route"]
        event = s["battle_events"][-1]
        pack = rc._selected_pack(source, floor)
        require(
            pack
            and gate.mirror_decisions.compact_decisions(source) == s["floor_decisions"]
            and row["floor"] == floor
            and route["enter_clicked"] is True
            and route["map_alive"] == 12
            and route["path"][0] == "normal_battle"
            and route["available"][route["direction"]] == "normal_battle"
            and all(shop["returned"] is True for shop in row["shops"])
            and event["floor"] == floor
            and event["exit_scene"] == "mirror_map"
            and not event["battle_restarts"]
            and event["stalled"] is False
            and not event.get("interrupted_by")
            and event["deadline_reached"] is False
            and h["recent_transitions"][-1]["scene"] == "search_road"
        )
        start, decisions, touch, after, end = (ns / 1e9 for ns, _ in files)
        require(
            start <= h["started_at"] <= decisions <= h["last_progress_at"] <= touch <= after <= end
            and 0 <= end - h["last_progress_at"] <= 150
            and 0 <= end - after <= 3
        )
        with Image.open(source / "unverified_after.png") as shot:
            require(six.verified(shot))
        require(files == gate.signature(source, FILES))
        return dict(
            source=source.name,
            mode=mode,
            team=team,
            preset=preset,
            floor=floor,
            attempt=1,
            modules_before=s["modules_before"],
            entry_starlight=s["entry_starlight"],
            last_progress_at=h["last_progress_at"],
            last_scene=h["scene"],
            started_at=h["started_at"],
            interrupted_at=end,
            confirmed_pack=pack,
            last_wave_turn=None,
            skip_skill_floor=None,
            noir_deployment=dict(files=files, game=game, selected=SIX),
        )
    except mirror_repair.ERRORS as exc:
        raise rc.RecoveryDenied(DENIED) from exc


def same_board(before, after):
    import cv2

    old, new = (cv2.imread(str(p), 0) for p in (before, after))
    if any(frame is None or frame.shape != (1440, 2560) for frame in (old, new)):
        return False
    # The count glows. Compare the actual identity, order, costs, HP/SP bar
    # and start control separately. The count is read on every new frame.
    for x, y, u, v in (
        (454, 286, 2048, 1076),
        (116, 1252, 1993, 1426),
        (2106, 256, 2304, 838),
        (2137, 1111, 2445, 1232),
    ):
        a, b = old[y:v, x:u], new[y:v, x:u]
        if min(a.std(), b.std()) < 10 or not cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0] >= 0.99:
            return False
    return True


def owner(source, out, info, display):
    from scripts.ops import mirror_noir_opening as gate
    from scripts.ops import mirror_recovery as rc

    proof = info["noir_deployment"]
    chain = [source] if out is None else [source, out]
    require(
        mirror_repair._files(source, True)[-len(chain) :] == chain
        and not any(p.is_symlink() for p in chain)
        and 0 <= time.time() - info["interrupted_at"] <= 1800
        and managed_display.matches(display)
        and rc.current_game_start() == proof["game"]
        and gate.signature(source, FILES) == proof["files"]
    )


def check_live(screen, display):
    from scripts.ops import mirror_recovery as rc

    rc.check_screen(screen)
    require(
        screen.get("display") == display
        and screen["scene"] in ("unknown", "battle", "team_formation")
        and tuple(screen["image_size"]) == (2560, 1440)
        and six.matches(screen["ocr_items"])
    )


def verify(source, info, initial, out, display, *, auto=None):
    from scripts.ops import mirror_recovery as rc

    check_live(initial, display)
    target = out if auto is not None else None
    owner(source, target, info, display)
    require(rc.checkpoint(source, info["mode"], info["team"], info["preset"]) == info)
    for i in (1, 2):
        path = out / f"recover_deployment_{i}.png"
        require(not path.exists() and not path.is_symlink())
        current, status = rc.inspect_screen(display=display, save_path=path, quiet=False)
        require(not status and current.get("saved_path") == str(path))
        check_live(current, display)
        with Image.open(path) as shot:
            require(six.has_six(shot))
        require(same_board(source / "unverified_after.png", path))
        owner(source, target, info, display)
    if auto is not None:
        auto.check_stop()
        rc.record_resume(info, out, "deployment")
    return True


def recheck(source, out, info, display):
    owner(source, out, info, display)
    path = out / "resume_before.png"
    require(
        info["resumed_scene"] == "deployment"
        and read_json(out / "recovery.json") == info
        and not path.is_symlink()
        and same_board(source / "unverified_after.png", path)
    )
    with Image.open(path) as shot:
        require(six.verified(shot))


def retain(mirror, info):
    trial = getattr(mirror, "noir_lineup", None)
    require(
        trial
        and mirror.floor == info["floor"]
        and info["noir_deployment"]["selected"] == SIX
        and trial.evidence == dict(state="verified", floor=mirror.floor, selected=SIX)
        and mirror.expert_advisor.confirmed_pack == (mirror.floor, info["confirmed_pack"])
    )
    trial.resuming_selection = True
    mirror.first_battle = False
