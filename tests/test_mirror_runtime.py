"""No real input, game processes, or network in the recovery and graphics gates."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

from module.automation.isolated_display import detect_limbus_isolated_display
from scripts.ops import farm_chain as farm
from scripts.ops import game_runtime as runtime
from scripts.ops import mirror_loop as loop
from scripts.ops import mirror_recovery as recovery
from scripts.ops import mirror_review as review
from scripts.ops import relaunch_and_login as login
from scripts.ops.mirror_state import read_json, write_json


@pytest.mark.parametrize("first, icon, second, expected, scans", [
    (["Ox30"], None, None, 30, 1),
    (["×", " 120 "], None, None, 120, 1),
    (["120"], (250, 90), ["x30"], 30, 2),
    (None, (250, 90), ["x30"], 30, 2),
    (RuntimeError(), (250, 90), ["x30"], 30, 2),
    (["x30x50"], (250, 90), ["120"], None, 2),
    (["x0"], (250, 90), ["x-5"], None, 2),
    ([], (100, 90), None, None, 1),
    ([], None, None, None, 1),
])
def test_pass_offer_reads_each_distinct_crop_once(monkeypatch, first, icon, second, expected, scans):
    import numpy as np

    from tasks.mirror import mirror

    fixed = (100, 50, 200, 130)
    frame = np.zeros((180, 400), dtype=np.uint8)
    frame[:, 250:] = 100
    reads, lookups, shots = [], [], []

    def recognize(crop):
        reads.append(int(crop[0, 0]))
        value = first if len(reads) == 1 else second
        if isinstance(value, Exception):
            raise value
        return SimpleNamespace(txts=value)

    def find(asset, **kwargs):
        assert asset == "mirror/claim_reward/coins.png" and kwargs == {"take_screenshot": False}
        lookups.append(asset)
        return icon

    monkeypatch.setattr(mirror, "cfg", SimpleNamespace(set_win_size=1440))
    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        take_screenshot=lambda: shots.append(True) or frame, find_element=find))
    monkeypatch.setattr(mirror.ImageUtils, "load_image", lambda path: None)
    monkeypatch.setattr(mirror.ImageUtils, "get_bbox", lambda image: fixed)
    monkeypatch.setattr(mirror, "ocr", SimpleNamespace(run=recognize))
    assert mirror.Mirror._read_pass_offer() == expected
    assert shots == [True] and reads == [0, 100][:scans]
    assert len(lookups) == int(not (scans == 1 and expected))


def test_pass_offer_does_not_read_previous_frame_when_capture_fails(monkeypatch):
    from tasks.mirror import mirror

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(take_screenshot=lambda: None, screenshot=object()))
    assert mirror.Mirror._read_pass_offer() is None


def test_receipt_preserves_quote_and_prevents_any_second_debit(monkeypatch):
    from tasks.mirror import mirror

    instance = object.__new__(mirror.Mirror)
    quotes = iter([30, None])
    instance._read_pass_offer = lambda: next(quotes)
    instance._remember_pass_offer()
    instance._remember_pass_offer()
    assert instance.pass_coins == 30
    instance._receipt_submitted = True
    instance._remember_pass_offer()
    monkeypatch.setattr(mirror, "auto", SimpleNamespace())
    assert instance._claim_with_modules(take_screenshot=True) is False
    assert instance.pass_coins == 30


def _victory_read(scale=1, offset=0):
    points = [(195, 258), (188, 330), (2126, 267), (2295 + offset, 1141)]
    return SimpleNamespace(
        txts=["优秀员工", "累计造成伤害", "战斗胜利", "确认"],
        scores=[.99] * 4,
        boxes=[[(x * scale, y * scale)] * 4 for x, y in points],
    )


@pytest.mark.parametrize("problem", [
    "放弃探索", "取消", "确认", "购买", "领取奖励", "是否消耗", "探索完成",
    "score", "nan", "invalid_box", "missing", "elsewhere", "truncated",
])
def test_victory_never_accepts_a_modal_or_uncertain_text(monkeypatch, problem):
    import numpy as np

    from tasks.mirror import mirror

    result = _victory_read(offset=120 if problem == "elsewhere" else 0)
    if problem == "score":
        result.scores[3] = .89
    elif problem == "nan":
        result.scores[0] = float("nan")
    elif problem == "invalid_box":
        result.boxes[1] = "unknown"
    elif problem == "missing":
        result.txts[1] = "..."
    elif problem == "truncated":
        result.boxes.pop()
    elif problem != "elsewhere":
        result.txts.append(problem)
        result.scores.append(.98)
        result.boxes.append(result.boxes[-1])
    monkeypatch.setattr(mirror, "ocr", SimpleNamespace(run=lambda _: result))
    assert mirror.Mirror._victory_ack_position(np.zeros((1440, 2560), np.uint8)) is None


@pytest.mark.parametrize("change", ["stale", "absent", "icon", "button", "modal", "size"])
def test_victory_requires_a_second_stable_capture_and_bounds_rechecks(monkeypatch, change):
    import numpy as np

    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    first = np.zeros((1440, 2560), np.uint8)
    second = {"absent": None, "stale": first, "size": first[::2, ::2]}.get(change, first.copy())

    def read(image):
        result = _victory_read(offset=15 if change == "button" and image is second else 0)
        if change == "modal" and image is second:
            result.txts[-1] = "放弃"
        return result

    monkeypatch.setattr(mirror, "ocr", SimpleNamespace(run=read))
    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        screenshot=first, take_screenshot=lambda: second, find_element=lambda _: change != "icon",
    ))
    for _ in range(3):
        assert run._dismiss_battle_victory()
    with pytest.raises(mirror.cannotOperateGameError, match="未提交"):
        run._dismiss_battle_victory()


@pytest.mark.parametrize("timeouts", [1, 3])
def test_mirror_connection_timeout_cannot_redispatch_a_visible_start_button(monkeypatch, timeouts):
    from tasks.mirror import mirror

    class Ready(Exception):
        pass

    run = object.__new__(mirror.Mirror)
    run.LOOP_COUNT, run.floor = 250, 5
    captures, dispatches = [], []

    def capture():
        assert len(captures) <= timeouts
        captures.append(len(captures) + 1)
        return object()

    def find(path, **kw):
        # The real CONNECTING overlay still matches both team and start assets.
        if not captures:
            return False
        dispatches.append(len(captures))
        if len(captures) > timeouts:
            raise Ready
        pytest.fail(f"stale selection frame dispatched to {path}")

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        take_screenshot=capture, find_element=find, click_element=find))
    monkeypatch.setattr(mirror, "ImageUtils", SimpleNamespace(get_bbox=lambda _: (), load_image=lambda _: None))
    monkeypatch.setattr(mirror, "retry", lambda: False if len(captures) <= timeouts else None)
    monkeypatch.setattr(mirror, "cfg", SimpleNamespace(floor_3_exit=False))
    with pytest.raises(Ready):
        run.run()
    assert dispatches == [timeouts + 1]


@pytest.mark.parametrize("height", [1440, 1080, 720])
def test_victory_main_loop_acknowledges_once_and_preserves_dungeon_claim(monkeypatch, height):
    import numpy as np

    from tasks.mirror import mirror

    class ReachedClaim(Exception):
        pass

    run = object.__new__(mirror.Mirror)
    run.LOOP_COUNT = 250
    clicks, captures = [], []
    scale = height / 1440

    def capture():
        assert len(captures) < 4
        captures.append(np.zeros((height, height * 16 // 9), np.uint8))
        controller.screenshot = captures[-1]
        return controller.screenshot

    def find(path, **kw):
        return path.endswith("battle_statistics_assets.png") or (
            len(captures) == 4 and path.endswith("claim_rewards_assets.png")
        )

    def click(path):
        if path.endswith("claim_rewards_assets.png"):
            assert len(captures) == 4
            raise ReachedClaim
        assert path == "home/drive_assets.png"
        return False

    controller = SimpleNamespace(
        take_screenshot=capture, find_element=find, click_element=click,
        mouse_click=lambda *xy: clicks.append((len(captures), xy)),
    )
    monkeypatch.setattr(mirror, "auto", controller)
    monkeypatch.setattr(mirror, "ocr", SimpleNamespace(run=lambda _: _victory_read(scale)))
    monkeypatch.setattr(mirror, "ImageUtils", SimpleNamespace(get_bbox=lambda _: (), load_image=lambda _: None))
    monkeypatch.setattr(mirror, "retry", lambda: None)
    monkeypatch.setattr(mirror, "cfg", SimpleNamespace(floor_3_exit=False))
    with pytest.raises(ReachedClaim):
        run.run()
    run._victory_ack_at -= 13
    with pytest.raises(mirror.cannotOperateGameError, match="重复提交"):
        run._dismiss_battle_victory()
    assert clicks == [(2, (round(2295 * scale), round(1141 * scale)))]


@pytest.mark.parametrize("scene,frame_value,expected,scans", [
    ("unknown", 0, None, 2),
    ("unknown", 1, "theme_pack", 1),
    ("unknown", 2, "ego_gift", 2),
    ("exception", 2, "ego_gift", 2),
    ("settlement", 1, None, 0),
    ("shop", 1, "shop", 0),
    ("unknown", None, None, 0),
    ("unknown", "empty", None, 0),
])
def test_resume_templates_use_only_the_captured_frame(monkeypatch, scene, frame_value, expected, scans):
    import numpy as np
    from PIL import Image

    from module.expert import screen_state
    from scripts.ops import run_mirror_cycle as cycle

    captures, matches = [], []
    stale = Image.new("L", (100, 56), 1 if frame_value != 1 else 0)
    auto = SimpleNamespace(screenshot=stale)

    def sample(gray):
        captures.append(gray)
        if frame_value == "empty":
            return np.zeros((0, 0, 3), np.uint8)
        return None if frame_value is None else Image.new("RGB", (100, 56), (frame_value,) * 3)

    def classify(arr):
        assert arr[0, 0].tolist() == [frame_value] * 3
        if scene == "exception":
            raise ValueError("unavailable")
        return SimpleNamespace(scene=scene)

    def match(path, **kwargs):
        assert auto.screenshot is not stale
        value = auto.screenshot.getpixel((0, 0))
        matches.append(value)
        return value == (1 if "theme_pack" in path else 2)

    auto.find_element = match
    monkeypatch.setattr(screen_state, "classify_mirror_screen", classify)
    monkeypatch.setattr(cycle, "_load_runtime", lambda: dict(
        auto=auto, np=np, ScreenShot=SimpleNamespace(take_screenshot=sample),
    ))
    assert cycle._detect_in_dungeon_resume_scene() == expected
    assert captures == [False] and matches == [frame_value] * scans


@pytest.mark.parametrize("available", [True, False])
def test_in_place_resume_uses_one_fresh_frame_or_stops(monkeypatch, tmp_path, available):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as cycle

    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    captures = []
    shot = Image.new("RGB", (100, 56), (2, 3, 4))

    def sample(gray):
        captures.append(gray)
        return shot if available else None

    class ReadFrame(Exception):
        pass

    def recognize(frame):
        assert frame[0, 0].tolist() == [2, 3, 4]
        raise ReadFrame

    auto = SimpleNamespace(input_handler=SimpleNamespace(prepare=lambda: None), take_screenshot=sample,
                           find_element=lambda path: False)
    monkeypatch.setattr(cycle, "_load_runtime", lambda: dict(
        auto=auto, np=np, cfg=SimpleNamespace(), ocr=SimpleNamespace(run=recognize),
        screen=SimpleNamespace(init_handle=lambda: None), make_enkephalin_module=None,
        mirror_module=None, Mirror=None, path_manager=SimpleNamespace(initialize_paths=lambda **kw: None),
    ))
    monkeypatch.setattr(cycle, "_attach_stdout_logger", lambda: None)
    args = SimpleNamespace(display=":2", resume_in_place=True, out_dir=tmp_path, check_after_loss=None,
                           recover_from=None)
    with pytest.raises(ReadFrame if available else recovery.RecoveryDenied):
        cycle._run_cycle(args)
    assert captures == [False]
    assert (tmp_path / "resume_before.png").is_file() == available


def test_renderer_switch_and_safe_local_log_path(tmp_path):
    target = tmp_path / "x y.pipe"
    forced = runtime.player_args("d3d11", target)
    assert forced[0] == "-force-d3d11" and forced[-2] == "-logFile"
    assert forced[-1].startswith("Z:") and forced[-1].endswith("x y.pipe")
    assert runtime.player_args("default", target) == forced[1:]
    with pytest.raises(ValueError):
        runtime.player_args("other", target)


def test_log_retention_noise_and_crash_sample(tmp_path):
    log = tmp_path / "pfx/drive_c/users/steamuser/AppData/LocalLow/ProjectMoon/LimbusCompany/Player.log"
    log.parent.mkdir(parents=True)
    log.write_text("Version: Direct3D 12\nCrash!!!\n")
    dump = (
        tmp_path / "pfx/drive_c/users/steamuser/AppData/Local/Temp/ProjectMoon/LimbusCompany/Crashes/Crash_1/crash.dmp"
    )
    dump.parent.mkdir(parents=True)
    dump.write_bytes(b"fixture")
    root = tmp_path / "runtime"
    data = (
        b"Initialize engine version: 6000.3.12f1\nVersion:  Direct3D 11.0 [level 11.1]\n"
        + b"Material A doesn't have _Stencil property\n" * 5000
        + b"Fatal error: initial\n"
        + b"other messages\n" * 200
        + b"Crash!!!\nPrimary child shut down!\n"
    )
    runtime.capture(io.BytesIO(data), tmp_path, "d3d11", root=root, limit=400)
    (s,) = read_json(root / "sessions.json")["sessions"]
    assert s["previous"]["renderer"] == "Direct3D 12" and s["previous"]["crashed"]
    assert s["observed"] == "Direct3D 11" and s["suppressed"] == 5000
    assert s["first_signal"]["message"] == "Fatal error: initial" and s["crash_at"] <= s["ended_at"]
    assert s["signals"][-1]["message"] == "Primary child shut down!"
    files = list(root.glob("player.log*"))
    assert len(files) == 4 and sum(p.stat().st_size for p in files) <= 1600
    assert dump.read_bytes() == b"fixture" and log.read_text().endswith("Crash!!!\n")


def test_detect_reuses_own_isolated_display_only_with_gamescope(tmp_path, monkeypatch):
    p = tmp_path / "123"
    p.mkdir()
    (p / "cmdline").write_bytes(b"LimbusCompany.exe\x00")
    monkeypatch.setenv("DISPLAY", ":2")
    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    (p / "environ").write_bytes(b"DISPLAY=:2\x00")
    assert detect_limbus_isolated_display(proc_root=tmp_path) is None
    (p / "environ").write_bytes(b"DISPLAY=:2\x00GAMESCOPE_WAYLAND_DISPLAY=game\x00")
    assert detect_limbus_isolated_display(proc_root=tmp_path) == ":2"
    assert detect_limbus_isolated_display(host_display=":2", proc_root=tmp_path) is None


def test_login_never_attaches_to_different_display(tmp_path, monkeypatch):
    monkeypatch.setattr(login.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0, stdout="DISPLAY=:3"))
    monkeypatch.setattr(login.subprocess, "Popen", lambda *a, **kw: pytest.fail("no second game"))
    assert not login.launch_and_detect(tmp_path, ":2")
    assert not login.find_btn([("确认购买", 200, 300)], ["确认"], 2560, 1440)


def _checkpoint(path, mode="farm_hard", outcome="timeout", **changes):
    team = 1 if mode == "farm_hard" else 2
    s = dict(
        mode=mode,
        outcome=outcome,
        team=team,
        starlight_preset="value" if team == 1 else "full_3",
        max_floor=5,
        entry_starlight=500,
        modules_before=87,
        modules_after=87,
    )
    write_json(path / "cycle_summary.json", s | changes)
    write_json(
        path / "last_progress.json",
        dict(floor=5, scene="battle", started_at=100, last_progress_at=500, battle={"last_wave_turn": [1, 1, 30]}),
    )
    return s | changes


@pytest.mark.parametrize("fault", [
    "ok", "gap", "wrong_team", "unknown_debit", "no_payments", "another_pack", "second_attempt",
    "different_floor", "other_mode", "late", "no_receipt", "low_modules", "lost_game", "different_type",
])
def test_fusion_stop_requires_the_exact_paid_shop_chain(tmp_path, monkeypatch, fault):
    import os

    from scripts.ops import mirror_decisions

    shop = dict(entry=2602, exit=None, returned=False, unconfirmed=int(fault == "unknown_debit"),
                debits=[dict(kind="purchase", gift="解除限制的除颤仪", cost=102, before=2602, after=2500),
                        dict(kind="purchase", gift="洞穿的记忆", cost=280, before=2499 if fault == "gap" else 2500,
                             after=2220)])
    if fault == "no_payments":
        shop["debits"].clear()
    row = dict(floor=12, last_route=dict(path=["shop"], enter_clicked=True), shops=[dict(purchase=dict(count=2))])
    write_json(tmp_path / "floor_decisions.json", dict(floors=[dict(floor=12, shops=[shop])]))
    monkeypatch.setattr(mirror_decisions, "compact_decisions", lambda _: [row])
    monkeypatch.setattr(recovery, "_selected_pack", lambda *_: None if fault == "another_pack" else "插翅虎")
    _checkpoint(tmp_path, "endless_15f", recovery.FUSION_STOP, max_floor=12, entry_starlight=1221,
                modules_before=9 if fault == "low_modules" else 87, team=1 if fault == "wrong_team" else 2,
                modules_after=None, starlight_after=None, floor_decisions=[row],
                recovery=dict(floor=12, attempt=1) if fault == "second_attempt" else None,
                owned_gifts=["解除限制的除颤仪", "洞穿的记忆"], gift_systems=["bleed", "charge"],
                error_detail="unknown" if fault == "different_type" else "已提交一次充能配方，未核实永动机回执，不重复提交")
    write_json(tmp_path / "last_progress.json", dict(floor=11 if fault == "different_floor" else 12,
               scene="lobby" if fault == "lost_game" else "shop", started_at=100, last_progress_at=500,
               last_touch_at=600, modules_before=87, detail="in_shop step"))
    if fault != "no_receipt":
        path = tmp_path / "unverified_after.png"
        path.touch()
        os.utime(path, (700, 700) if fault == "late" else (620, 620))
    if fault != "ok":
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(tmp_path, "farm_hard" if fault == "other_mode" else "endless_15f", 2, "full_3")
    else:
        info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
        assert info["paid_shop_balance"] == 2220 and info["skip_skill_floor"] == 12


@pytest.mark.parametrize("fault", [
    "ok", "legacy", "other_run", "other_game", "busy", "moved", "duplicate", "popup", "wrong_item",
    "wrong_balance", "no_sold", "changed", "different_source", "stale", "changed_after", "unreadable",
    "wrapper", "missing_game", "precheck", "after_click", "repeated",
])
def test_resume_paid_fusion_only_continues_matching_shop(tmp_path, monkeypatch, fault):
    from copy import deepcopy

    source = tmp_path / "mirror_loop/run_20261216_044238"
    source.mkdir(parents=True)
    destination = source.parent / "run_20261216_050005"
    info = dict(mode="endless_15f", team=2, preset="full_3", floor=12, started_at=50,
                last_progress_at=80, pause_at=100, source=source.name, paid_shop_balance=2220,
                paid_items=[["解除限制的除颤仪", 102], ["洞穿的记忆", 280]])
    (source / "unverified_after.png").touch()
    if fault in ("legacy", "other_run", "precheck", "after_click", "repeated"):
        denied = source.parent / "run_20261216_045657"
        write_json(denied / "cycle_summary.json", dict(mode="endless_15f", team=2, outcome="recovery_denied",
                   timestamp="2026-12-16 04:57:10", error_detail="没有确认回到大厅，保留当前画面"))
        (denied / "unverified_before.png").touch()
        if fault == "other_run":
            write_json(denied / "last_progress.json", dict(floor=12))
        if fault in ("precheck", "after_click", "repeated"):
            probe = source.parent / "run_20261216_045915"
            refused = dict(mode="endless_15f", team=2, outcome="recovery_denied",
                           timestamp="2026-12-16 04:59:16", error_detail="游戏、控制权或本局进度已变化")
            write_json(probe / "cycle_summary.json", refused)
            if fault == "after_click":
                (probe / "recover_fusion_first.png").touch()
            if fault == "repeated":
                write_json(source.parent / "run_20261216_045935/cycle_summary.json", refused)
    write_json(source / "last_progress.json", dict(floor=12))
    write_json(tmp_path / "latest_progress.json", dict(floor=13 if fault == "stale" else 12))
    from scripts.ops import watchdog_mirror
    monkeypatch.setattr(watchdog_mirror, "scan_procs", lambda: ([], [123]))
    monkeypatch.setattr(recovery, "psutil", SimpleNamespace(
        Process=lambda pid: SimpleNamespace(create_time=lambda: 51 if fault == "other_game" else 20)))
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 115, sleep=lambda _: None))
    monkeypatch.setattr(recovery, "checkpoint", lambda *_: info.copy())
    common = [("特殊商店", 515, 248), ("2220", 1203, 272), ("治疗罪人", 432, 948), ("合成饰品", 593, 785),
              ("强化饰品", 354, 783), ("刷新", 2031, 245), ("已购买", 2171, 770),
              ("102", 2164, 950), ("解除限制的除颤仪", 2179, 997), ("离开", 2270, 1297)]

    def screen(paused):
        words = common + ([("迷宫进度", 1281, 458), ("放弃", 1085, 928), ("当前进度", 889, 926),
                           ("游戏设置", 1672, 926), ("继续", 1281, 928)] if paused else [])
        return dict(_live("pause_dialog" if paused else "shop"), display=":2", image_size=[2560, 1440],
                    floor_hint=None, danger_flags=["has_abandon_button"] if paused else [],
                    ocr_items=[dict(text=t, cx=x, cy=y, score=.99) for t, x, y in words])

    start = screen(True)
    again = deepcopy(start)
    fields = again["ocr_items"]
    if fault == "busy":
        again["processes"]["ops_runners"].append(dict(pid=14))
    if fault in ("wrapper", "missing_game"):
        again["processes"]["limbus"].append(dict(pid=111))
        if fault == "missing_game":
            again["processes"]["limbus"].pop(0)
    if fault == "moved":
        fields[-1]["cx"] = 1085
    if fault == "duplicate":
        fields.append(fields[-1])
    if fault == "popup":
        fields.append(dict(text="确认", cx=1100, cy=500, score=.99))
    if fault == "wrong_item":
        fields[8]["text"] = "其他"
    if fault == "wrong_balance":
        fields[1]["text"] = "2200"
    if fault == "no_sold":
        fields.pop(6)
    if fault == "different_source":
        again["source"] = "offline_image"
    if fault == "changed":
        fields[-1]["cx"] += 2
    shots = iter([again, screen(False), screen(fault == "changed_after")])

    def inspect(**kwargs):
        if kwargs.get("image_path"):
            return dict(start, source="offline_image"), 0
        return next(shots), int(fault == "unreadable")

    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    clicks = []
    auto = SimpleNamespace(mouse_click=lambda *xy: clicks.append(xy))
    if fault in ("ok", "legacy", "wrapper", "precheck"):
        recovery.resume_paid_fusion(auto, source, destination, info, start, ":2")
        assert read_json(destination / "recovery.json")["resumed_scene"] == "shop"
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.resume_paid_fusion(auto, source, destination, info, start, ":2")
        assert not (destination / "recovery.json").exists()
    assert clicks == ([(1281, 928)] if fault in ("ok", "legacy", "wrapper", "precheck", "changed_after") else [])


@pytest.mark.parametrize("fault", [
    "ok", "cost", "other_action", "unknown", "danger", "duplicate", "wrong_count",
    "low_confidence", "misplaced", "no_game", "mismatched", "older_run", "prior_action",
])
def test_pending_charge_landing_requires_exact_question_and_no_input(tmp_path, monkeypatch, fault):
    source = tmp_path / "mirror_loop/run_20261216_050731"
    blocked = source.parent / "run_20261216_053417"
    target = source.parent / "run_20261216_054500"
    write_json(source / "last_progress.json", dict(floor=13))
    write_json(tmp_path / "latest_progress.json", dict(floor=12 if fault == "mismatched" else 13))
    write_json(blocked / "cycle_summary.json", dict(mode="endless_15f", team=2, outcome="recovery_denied",
               timestamp="2026-12-16 05:34:19", error_detail="历史画面无法核实为同一暂停商店"))
    if fault == "prior_action":
        (blocked / "recover_fusion_pause.png").touch()
    info = dict(mode="endless_15f", team=2, preset="full_3", floor=13, started_at=50,
                last_progress_at=80, pause_at=100, source=source.name, paid_shop_balance=2422)
    fields = [("合成E.G.O饰品", 1282, 207), ("选择饰品", 880, 380), ("3/5", 1217, 382), ("预期", 1985, 381),
              ("是否合成E.G.O饰品？", 1269, 1016), ("×取消", 984, 1167), ("确认", 1609, 1167)]
    screen = dict(_live("unknown"), display=":2", image_size=[2560, 1440], floor_hint=None,
                  ocr_items=[dict(text=t, cx=x, cy=y, score=.99) for t, x, y in fields])
    items = screen["ocr_items"]
    if fault == "danger":
        screen["danger_flags"] = ["other"]
    if fault == "cost":
        items.append(dict(text="5星芒", cx=1410, cy=974, score=.99))
    if fault == "duplicate":
        items.append(items[-1])
    if fault == "other_action":
        items[-3]["text"] = "是否购买E.G.O饰品？"
    if fault == "unknown":
        items.pop()
    if fault == "wrong_count":
        items[2]["text"] = "4/5"
    if fault == "low_confidence":
        items[-1]["score"] = .58
    if fault == "misplaced":
        items[-1]["cx"] = 1476
    if fault == "older_run":
        (source.parent / "run_20261216_052000").mkdir()
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 115))
    monkeypatch.setattr(recovery, "current_game_start", lambda **kw: None if fault == "no_game" else 20)
    monkeypatch.setattr(recovery, "checkpoint", lambda *_: info.copy())
    monkeypatch.setattr(recovery, "_charge_pair", lambda *_: ("preview", "question", "orbit"))
    if fault == "ok":
        assert recovery.resume_paid_fusion(None, source, target, info, screen, ":2") == (
            "preview", "question", "orbit", 20)
        assert info["pending_charge"] == "orbit" and info["resumed_scene"] == "shop"
        assert "gift" not in read_json(target / "recovery.json")
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.resume_paid_fusion(None, source, target, info, screen, ":2")
        assert not (target / "recovery.json").exists()


@pytest.mark.parametrize("fault", [
    "ok", "changed_ledger", "wrong_owner", "wrong_balance", "already_claimed", "wrong_name", "prior_battle",
    "late", "wrong_pack", "missing_capture", "other_purchase", "missing_resume",
])
def test_charge_bonus_stop_needs_original_transaction_and_machine(tmp_path, monkeypatch, fault):
    import os

    origin = tmp_path / "run_20261216_050731"
    source = tmp_path / "run_20261216_054019"
    before = dict(source=origin.name, mode="endless_15f", team=2, preset="full_3", floor=13, attempt=1,
                  paid_shop_balance=2422, paid_items=[["蜜拉卡", 142]], confirmed_pack="血腥味", fusion_stop=True,
                  entry_starlight=1221, modules_before=108)
    prior = dict(before, pending_charge="orbit", confirmed_at=100, resumed_scene="shop")
    if fault == "wrong_pack":
        prior["confirmed_pack"] = "其他"
    if fault == "wrong_balance":
        prior["paid_shop_balance"] = 2412
    if fault != "missing_resume":
        write_json(source / "recovery.json", prior)
    machine = "第五类永动机"
    old = dict(owned_gifts=["蜜拉卡"], trial_ledger={"clash_power": 3}, modules_before=108, max_floor=13,
               outcome=recovery.FUSION_STOP, entry_starlight=1221)
    saved = dict(old, recovery=prior, advisor_source=origin.name, start_floor=13, opening_cost=0,
                 gift_systems=["bleed", "charge"], owned_gifts=["蜜拉卡", machine],
                 error_detail="未核实残影奖励或返回合成页，保留画面，停止后续合成", interrupted_at=110)
    if fault == "changed_ledger":
        saved["trial_ledger"] = {}
    if fault == "wrong_owner":
        saved["advisor_source"] = "run_20261216_044238"
    if fault == "wrong_name":
        saved["owned_gifts"] = ["蜜拉卡", "绝缘子"]
    if fault == "already_claimed":
        old["owned_gifts"].append(machine)
    if fault == "prior_battle":
        saved["battle_events"] = [{"floor": 13}]
    if fault == "other_purchase":
        saved["floor_decisions"] = [{"floor": 13}]
    write_json(origin / "cycle_summary.json", old)
    if fault != "missing_capture":
        path = source / "unverified_after.png"
        source.mkdir(exist_ok=True)
        path.touch()
        os.utime(path, (111, 111))
    monkeypatch.setattr(recovery, "checkpoint", lambda *a: before.copy())
    beat = dict(scene="start", progress_seq=1, modules_before=108, started_at=132 if fault == "late" else 101)
    if fault == "ok":
        pack, result = recovery._charge_bonus_stop(source, saved, beat, prior)
        assert pack == "血腥味" and result["charge_bonus"] and result["paid_shop_balance"] == 2422
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery._charge_bonus_stop(source, saved, beat, prior)


def _live(scene, *words):
    return dict(
        source="live_display",
        display_alive=True,
        scene=scene,
        floor_hint=5,
        danger_flags=[],
        processes={"ops_runners": [], "limbus": [{"pid": 123}]},
        image_size=(2560, 1440),
        ocr_items=[dict(text=w, cx=1281, cy=796) for w in words] + [dict(text="500", cx=2314, cy=230)],
    )


SAVE = ("探索状态", "西西弗之镜第5层", "绞丝结线[HARD]", "进入")
DIALOG = (*SAVE, "迷宫进度", "继续", "终止探索", "取消")


@pytest.mark.parametrize(
    "bad",
    [
        dict(outcome="completed"),
        dict(team=2),
        dict(max_floor=4),
        dict(modules_after=82),
        dict(modules_after=9),
        dict(recovery={"floor": 5, "attempt": 2}),
    ],
)
def test_invalid_checkpoint_never_becomes_a_new_run(tmp_path, bad):
    _checkpoint(tmp_path, **bad)
    with pytest.raises(recovery.RecoveryDenied):
        recovery.checkpoint(tmp_path, "farm_hard", 1, "value")


def _skill_checkpoint(path, **changes):
    d = dict(outcome="exception:RuntimeError", error_detail="技能替换报价或画面不符，未提交购买",
             floor_decisions=[dict(floor=5, shops=[dict(entry=1091, exit=None, returned=False, unconfirmed=1)])])
    s = _checkpoint(path, **(d | changes))
    write_json(path / "last_progress.json", dict(floor=5, scene="shop", last_progress_at=500, started_at=100))
    return s


def _advisor(tmp_path):
    from module.expert.mirror_advisor import MirrorExpertAdvisor

    return MirrorExpertAdvisor(memory_path=tmp_path / "memory.json")


@pytest.mark.parametrize("case", [
    "same_wave", "wrong_floor", "wrong_display", "new_game", "old", "future", "unknown_pack",
    "different_wave", "enemy_only", "no_progress", "stall_changed", "changed_turn", "modal", "bad_scene",
])
def test_battle_history_only_after_two_fresh_matching_later_turns(monkeypatch, tmp_path, case):
    import os

    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":3" if case == "wrong_display" else ":2")
    source = tmp_path / "mirror_loop/run_20261214_203943"
    target = tmp_path / "mirror_loop/run_20261214_230700"
    adj = _advisor(tmp_path)
    event = dict(floor=11 if case == "wrong_floor" else 12, last_wave_turn=[1, 1, 5],
                 stalled=case != "stall_changed", deadline_reached=False, verified_advances=3, battle_restarts=0)
    write_json(source / "cycle_summary.json", dict(
        mode="endless_15f", team=2, starlight_preset="full_3", outcome="running", modules_before=107,
        entry_starlight=1233, owned_gifts=["染血铁钉"], trial_ledger=adj.trial_ledger, battle_events=[event]))
    beat = dict(floor=12, scene="extreme_battle", progress_seq=178, started_at=100,
                last_progress_at=500, last_touch_at=500, modules_before=107, recent_transitions=[
                    dict(seq=177, floor=12, scene="extreme_battle", detail="floor 12 observed wave=1/1 game_turn=5 #6"),
                    dict(seq=178, floor=12, scene="extreme_battle", timestamp=500)])
    write_json(source / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", beat)
    target.mkdir()
    shot = target / "resume_before.png"
    shot.touch()
    os.utime(shot, (1000, 1000))
    monkeypatch.setattr(recovery, "_selected_pack", lambda *a: None if case == "unknown_pack" else "去海边激蟹")
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 1500 if case == "old" else 1002,
                                                          sleep=lambda _: None))
    starts = iter([75, 800 if case == "new_game" else 75])
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))
    captures = []

    def screen(*, save_path, **kwargs):
        captures.append(save_path)
        return dict(scene="shop" if case == "bad_scene" else "battle", saved_path=str(save_path),
                    danger_flags=["unknown"] if case == "modal" else []), 0

    def hud(path):
        turn = {"no_progress": 5, "future": 8}.get(case, 7)
        if case == "enemy_only" or len(captures) == 1:
            return "ENEMY", turn
        return "WAVE 2/2" if case == "different_wave" else "WAVE 1/1", (
            6 if case == "changed_turn" and len(captures) == 3 else turn)

    monkeypatch.setattr(recovery, "inspect_screen", screen)
    monkeypatch.setattr(recovery, "_battle_hud", hud)
    info = recovery.restore_reload(adj, target, 12)
    if case == "same_wave":
        assert info["modules_before"] == 107 and info["entry_starlight"] == 1233
        assert len(captures) == 3 and adj.owned_gifts == ["染血铁钉"]
    else:
        assert info is None and not adj.owned_gifts


@pytest.mark.parametrize("case", ["ok", "few", "fast", "unrelated", "moved", "wrong_pack", "overlay",
                                  "changed", "still", "aged", "other_game", "new_progress"])
def test_history_from_replaying_chicken_event_needs_three_returns_and_live_proof(tmp_path, monkeypatch, case):
    import os

    from PIL import Image

    from tasks.event import event_handling

    root = tmp_path / "mirror_loop"
    prior, out = root / "run_20261215_135127", root / "run_20261215_141212"
    adj = _advisor(tmp_path)
    write_json(prior / "cycle_summary.json", dict(outcome="running", mode="endless_15f", team=2,
               starlight_preset="full_3", modules_before=102, entry_starlight=1221,
               owned_gifts=["染血铁钉"], trial_ledger=dict(adj.trial_ledger)))
    steps = [dict(floor=2, seq=i, scene="event", timestamp=100 + i*280, duration_sec=240) for i in (1, 2, 3)]
    if case == "few":
        steps.pop(0)
    if case == "fast":
        steps[1]["duration_sec"] = 4
    if case == "unrelated":
        steps[1]["scene"] = "battle"
    beat = dict(floor=2, scene="event", progress_seq=3, started_at=100, last_progress_at=940,
                last_touch_at=948 if case == "moved" else 940, modules_before=102, recent_transitions=steps)
    write_json(prior / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", beat)
    out.mkdir()
    path = out / "resume_before.png"
    path.touch()
    os.utime(path, (1040, 1040))
    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    monkeypatch.setattr(recovery, "_selected_pack", lambda *_: "地狱鸡" if case != "wrong_pack" else "湖")
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 1200 if case == "aged" else 1044))
    starts = iter([82, 101 if case == "other_game" else 82])
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))

    def capture(*, save_path, **kwargs):
        Image.new("L", (1280, 720)).save(save_path)
        if case == "new_progress":
            write_json(tmp_path / "latest_progress.json", dict(beat, progress_seq=4))
        return dict(scene="unknown", source="live_display", saved_path=str(save_path),
                    danger_flags=["pause"] if case == "overlay" else [], ocr_items=[dict(text="SKIP")]), 0

    monkeypatch.setattr(recovery, "inspect_screen", capture)
    reads = iter([("鸡群的舞会", "narration", 1100),
                  ("鸡群的舞会" if case != "changed" else "鸡群的舞会二", "narration", 1100 if case == "still" else 1130)])
    monkeypatch.setattr(event_handling, "check_question", lambda _: next(reads))
    info = recovery.restore_reload(adj, out, 2)
    assert bool(info) == (case == "ok")
    assert adj.owned_gifts == (["染血铁钉"] if info else [])


@pytest.mark.parametrize("condition", [
    "clean", "recovery", "missing_record", "stale", "later_job", "wrong_floor", "wrong_preset", "new_game",
    "settled", "in_shop", "same_time_battle", "different_resource", "bad_ledger", "old_capture", "already_active",
])
def test_only_the_adjacent_completed_dispatch_can_transfer_history_on_reload(tmp_path, monkeypatch, condition):
    import os

    from scripts.ops.mirror_decisions import DecisionLedger

    root = tmp_path / "mirror_loop"
    source = root / "run_20261214_032450"
    target = root / "run_20261214_033758"
    adj = _advisor(tmp_path)
    ledger = dict(adj.trial_ledger, max_hp_pct=34, offense_level=3)
    header = dict(mode="endless_15f", team=2, starlight_preset="full_3", start_floor=0,
                  outcome="running", modules_before=88, entry_starlight=1233, owned_gifts=["染血铁钉", "拒绝饰品"],
                  trial_ledger=ledger)
    if condition in {"recovery", "missing_record"}:
        header.update(start_floor=4, recovery=dict(confirmed_at=93, entry_starlight=1233, skip_skill_floor=4))
        if condition == "recovery":
            write_json(source / "recovery.json", header["recovery"])
    if condition == "wrong_preset":
        header["starlight_preset"] = "value"
    if condition == "settled":
        header["outcome"] = "completed"
    if condition == "bad_ledger":
        header["trial_ledger"] = dict(ledger, max_hp_pct="34")
    write_json(source / "cycle_summary.json", header)
    book = DecisionLedger(source)
    book.record(3, "shop_open", amount=1439)
    book.record(3, "fusion_prompt", method="aggressive", gift="红染棉花")
    book.record(3, "shop_close", amount=878)
    beat = dict(floor=4, scene="battle" if condition == "same_time_battle" else "shop", progress_seq=21,
                started_at=100, last_progress_at=210, last_touch_at=211 if condition == "in_shop" else 210,
                modules_before=80 if condition == "different_resource" else 88)
    write_json(source / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", beat if condition != "later_job" else dict(beat, progress_seq=30))
    target.mkdir()
    if condition == "already_active":
        write_json(target / "last_progress.json", beat)
    shot = target / "resume_before.png"
    shot.touch()
    at = 90 if condition == "old_capture" else 212
    os.utime(shot, (at, at))
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 251 if condition == "stale" else 214))
    monkeypatch.setattr(recovery, "current_game_start", lambda: 110 if condition == "new_game" else 80)
    info = recovery.restore_reload(adj, target, 3 if condition == "wrong_floor" else 4)
    if condition in ("clean", "recovery"):
        assert info == dict(source=source.name, modules_before=88, entry_starlight=1233,
                            skip_skill_floor=4 if condition == "recovery" else None)
        assert adj.owned_gifts == ["染血铁钉", "红染棉花"] and adj.trial_ledger == ledger
        assert recovery.restore_reload(adj, target, 4) is None
    else:
        assert not info and not adj.owned_gifts and not any(adj.trial_ledger.values())


@pytest.mark.parametrize("issue", ["ok", "different_floor", "missing_exit", "failed", "refresh", "conflict", "unknown"])
def test_battle_resume_carries_the_actual_pack_without_recording_another_pick(tmp_path, issue):
    from scripts.ops.mirror_decisions import DecisionLedger

    prior, current = tmp_path / "prior", tmp_path / "current"
    advisor = _advisor(tmp_path)
    advisor.decision_ledger = DecisionLedger(current)
    book = DecisionLedger(prior)
    name = "unknown" if issue == "unknown" else "充满祝福的嘉年华"
    floor = 4 if issue == "different_floor" else 5
    book.record(floor, "pack", candidate=name, refresh=issue == "refresh")
    if issue != "missing_exit":
        book.record(floor, "pack_exit", title="不同" if issue == "conflict" else name, left_screen=issue != "failed")
    _checkpoint(prior, mode="endless_15f", outcome="stuck_battle_timeout",
                trial_ledger=advisor.trial_ledger, owned_gifts=["染血铁钉"])
    info = recovery.checkpoint(prior, "endless_15f", 2, "full_3")
    assert not recovery.restore_advisor(advisor, prior, current, info)
    assert not advisor.current_pack_name
    recovery.record_resume(info, current, "battle")
    assert recovery.restore_advisor(advisor, prior, current, info)
    assert advisor.current_pack_name == (name if issue == "ok" else "")
    assert advisor.confirmed_pack == ((5, name) if issue == "ok" else None)
    assert not advisor.decision_ledger.floors
    advisor.reset()
    assert not advisor.current_pack_name and not advisor.confirmed_pack


@pytest.mark.parametrize("case", ["ok", "wrong run", "pending", "future", "unknown method", "unreadable", "not listed",
                                  "symlink", "duplicate", "malformed"])
def test_legacy_fusion_history_uses_only_exact_closed_receipts(tmp_path, case):
    from scripts.ops.mirror_decisions import DecisionLedger

    source = tmp_path / "source"
    book = DecisionLedger(source)
    floor = 6 if case == "future" else 3
    book.record(floor, "shop_open", amount=1439)
    name = {"unreadable": None, "not listed": "尚未获得"}.get(case, "红染棉花")
    for _ in range(2 if case == "duplicate" else 1):
        book.record(floor, "fusion_prompt", method="preview" if case == "unknown method" else "system",
                    recipe="血雾", gift=name)
    if case != "pending":
        book.record(floor, "shop_close", amount=878)
    data = read_json(book.path)
    if case == "symlink":
        saved = book.path.rename(tmp_path / "other.json")
        book.path.symlink_to(saved)
    elif case == "wrong run":
        write_json(book.path, dict(data, run="other"))
    elif case == "malformed":
        data["floors"][0]["shops"][0]["fusion_prompts"] = [None, {"gift": ["血雾"], "method": "system"}]
        write_json(book.path, data)
    advisor = _advisor(tmp_path)
    advisor.record_acquired_gift("染血铁钉")
    for _ in range(2):
        recovery._restore_fusion_history(advisor, source, 4)
    assert advisor.owned_gifts == (["染血铁钉", "红染棉花"] if case in ("ok", "duplicate") else ["染血铁钉"])


@pytest.mark.parametrize("mode,scene", [("farm_hard", "shop"), ("farm_hard", "mirror_map"), ("endless_15f", "battle")])
@pytest.mark.parametrize("hp", [5, 107.5])
def test_restore_scoring_history_only_after_verified_landing(tmp_path, mode, scene, hp):
    current, prior = tmp_path / "current", tmp_path / "prior"
    advisor = _advisor(tmp_path)
    ledger = dict(advisor.trial_ledger, offense_level=2, max_hp_pct=hp, damage_taken_pct=-7.5, damage_dealt_pct=7.5)
    fields = dict(trial_ledger=ledger, owned_gifts=["烟霾与铁丝网", "染血铁钉", "烟霾与铁丝网", "回合开始时，使敌方"],
                  opening_cost=930, health_gate={"status": "warning"})
    if scene == "shop":
        summary = _skill_checkpoint(prior, **fields)
    else:
        summary = _checkpoint(prior, mode=mode, **fields)
    info = recovery.checkpoint(prior, mode, summary["team"], summary["starlight_preset"])
    assert not recovery.restore_advisor(advisor, prior, current, info)
    recovery.record_resume(info, current, scene)
    assert recovery.restore_advisor(advisor, prior, current, info)
    assert advisor.trial_ledger == ledger and advisor.owned_gifts == ["烟霾与铁丝网", "染血铁钉"]
    assert advisor.last_health_halt is None
    assert not recovery.restore_advisor(advisor, prior, current, info)
    assert advisor.trial_ledger["max_hp_pct"] == hp
    advisor.trial_ledger["max_hp_pct"] += 15
    assert read_json(prior / "cycle_summary.json")["trial_ledger"]["max_hp_pct"] == hp
    assert read_json(current / "recovery.json") == info


@pytest.mark.parametrize(("field", "value"), [
    ("damage_dealt_pct", float("inf")), ("damage_dealt_pct", float("nan")),
    ("damage_dealt_pct", 32767.5), ("damage_dealt_pct", True),
    ("damage_dealt_pct", "7.5"), ("coin_power", 1.5), ("damage_taken_pct", float("nan")),
    ("damage_taken_pct", False), ("damage_taken_pct", -32768.5),
    ("max_hp_pct", float("inf")), ("max_hp_pct", float("nan")), ("max_hp_pct", 32767.5),
    ("max_hp_pct", "72.5"), ("max_hp_pct", True),
])
def test_restore_rejects_invalid_trial_numbers(tmp_path, field, value):
    advisor = _advisor(tmp_path)
    ledger = dict(advisor.trial_ledger, **{field: value})
    assert not recovery._restore_history(advisor, dict(trial_ledger=ledger, owned_gifts=["染血铁钉"]))
    assert not any(advisor.trial_ledger.values()) and not advisor.owned_gifts


@pytest.mark.parametrize("change", [
    "source", "receipt", "wrong_floor", "wrong_team", "paid", "completed", "entry", "scene", "stale",
    "missing", "extra", "bad_type", "huge", "bad_gifts", "prior_progress", "incomplete",
])
def test_resume_drops_mismatched_or_corrupt_scoring_history(tmp_path, change):
    current, prior = tmp_path / "current", tmp_path / "prior"
    advisor = _advisor(tmp_path)
    initial = advisor.trial_ledger.copy()
    ledger = dict(initial, offense_level=2)
    summary = _checkpoint(prior, trial_ledger=ledger, owned_gifts=["染血铁钉"])
    info = recovery.checkpoint(prior, "farm_hard", 1, "value")
    recovery.record_resume(info, current, "battle")
    if change == "source":
        info["source"] = "unrelated"
    elif change == "wrong_team":
        summary["team"] = 2
    elif change == "wrong_floor":
        summary["max_floor"] = 3
    elif change == "paid":
        summary["modules_after"] -= 5
    elif change == "completed":
        summary["outcome"] = "completed"
    elif change == "entry":
        summary["entry_starlight"] += 1
    elif change == "scene":
        info["resumed_scene"] = "lobby"
    elif change == "stale":
        info["confirmed_at"] = 55
    elif change == "prior_progress":
        info["last_progress_at"] -= 1
    elif change == "missing":
        del ledger["coin_power"]
    elif change == "extra":
        ledger["fake"] = 25
    elif change == "bad_type":
        ledger["offense_level"] = True
    elif change == "huge":
        ledger["offense_level"] = 2**32
    elif change == "bad_gifts":
        summary["owned_gifts"] = [None]
    elif change == "incomplete":
        summary.pop("trial_ledger")
    write_json(prior / "cycle_summary.json", summary)
    write_json(current / "recovery.json", {} if change == "receipt" else info)
    assert not recovery.restore_advisor(advisor, prior, current, info)
    assert advisor.owned_gifts == [] and advisor.trial_ledger == initial


def test_interrupted_child_retains_only_the_latest_advisor_changes(tmp_path, monkeypatch):
    prior, current = tmp_path / "prior", tmp_path / "current"
    advisor = _advisor(tmp_path)
    summary = _checkpoint(prior, outcome="running", modules_after=None, trial_ledger=advisor.trial_ledger.copy(),
                          owned_gifts=[], opening_cost=30)
    writes = []
    monkeypatch.setattr(recovery, "write_json", lambda p, data: writes.append(p) or write_json(p, data))
    recovery.save_advisor_changes(advisor, summary, prior)
    assert not writes
    advisor.trial_ledger["damage_taken_pct"] = -12
    advisor.record_acquired_gift("染血铁钉")
    recovery.save_advisor_changes(advisor, summary, prior)
    for _ in range(100):
        recovery.save_advisor_changes(advisor, summary, prior)
    assert len(writes) == 1
    advisor.record_acquired_gift("烟霾与铁丝网")
    recovery.save_advisor_changes(advisor, summary, prior)
    assert len(writes) == 2
    monkeypatch.setattr(farm.loop.wd, "scan_procs", lambda: ([], []))
    lost = farm.finished_child(prior, SimpleNamespace(wait=lambda: 1, poll=lambda: 1))
    assert lost["outcome"] == "game_lost"
    info = recovery.checkpoint(prior, "farm_hard", 1, "value")
    recovery.record_resume(info, current, "mirror_map")
    other = _advisor(tmp_path)
    assert recovery.restore_advisor(other, prior, current, info)
    assert other.trial_ledger["damage_taken_pct"] == -12 and other.owned_gifts == advisor.owned_gifts
    recovery.save_advisor_changes(_advisor(tmp_path), lost, prior)
    assert read_json(prior / "cycle_summary.json") == lost


@pytest.mark.parametrize("bad", [
    dict(error_detail="技能购买窗口仍在，停止重复提交"), dict(error_detail=""),
    dict(starlight_after=600), dict(modules_after=None), dict(modules_after=82), dict(entry_starlight=None),
    dict(floor_decisions=[]), dict(recovery={"floor": 5, "attempt": 1}),
])
def test_only_unsubmitted_skill_can_recover_once(tmp_path, bad):
    _skill_checkpoint(tmp_path, **bad)
    with pytest.raises(recovery.RecoveryDenied):
        recovery.checkpoint(tmp_path, "farm_hard", 1, "value")


def test_new_skill_stop_requires_shop_heartbeat_and_open_visit(tmp_path):
    s = _skill_checkpoint(tmp_path, outcome="exception:SkillQuoteRejected")
    assert recovery.skipped_skill_quote(s) and farm.next_launch(s) is None
    info = recovery.checkpoint(tmp_path, "farm_hard", 1, "value")
    assert info["skip_skill_floor"] == 5 and info["attempt"] == 1
    write_json(tmp_path / "last_progress.json", dict(floor=5, scene="battle", last_progress_at=500))
    with pytest.raises(recovery.RecoveryDenied):
        recovery.checkpoint(tmp_path, "farm_hard", 1, "value")
    s["floor_decisions"][0]["shops"][0]["returned"] = True
    assert not recovery.skipped_skill_quote(s)
    _checkpoint(tmp_path, outcome="timeout", recovery=info)
    assert recovery.checkpoint(tmp_path, "farm_hard", 1, "value")["skip_skill_floor"] == 5


def _full_refusal(path, **kw):
    data = dict(mode="endless_15f", outcome=recovery.SKILL_REFUSAL, entry_starlight=1233,
                interrupted_at=510, floor_decisions=[dict(floor=5, shops=[dict(
                    entry=2571, exit=None, returned=False, unconfirmed=1,
                    skill_refusal=dict(reason="购买提示或报价不符", before=2331))])])
    return _skill_checkpoint(path, **(data | kw))


def test_full_refusal_only_reenters_checked_shop_once(tmp_path, monkeypatch):
    source = tmp_path / "run_a"
    s = _full_refusal(source)
    assert recovery.skipped_skill_quote(s)
    monkeypatch.setattr(loop, "log", lambda *a: None)
    monkeypatch.setattr(loop, "notify_executor", lambda *a: None)
    state = dict(run_dir=str(source))
    assert loop._handle_runner_dead(state, 560) == "STARTING"
    assert state["recover_from"] == str(source)
    assert review.replay_case(read_json(source / "review-case.json"))
    info = recovery.checkpoint(source, "endless_15f", 2, "full_3")
    assert info["skip_skill_floor"] == info["floor"] == 5
    assert review.recovery_action(s, None) == "STALLED"
    _full_refusal(source, recovery=info)
    assert loop._handle_runner_dead(dict(run_dir=str(source)), 700) == "STALLED"


@pytest.mark.parametrize("bad", [
    dict(team=1), dict(starlight_preset="value"), dict(error_detail="技能购买窗口仍在，停止重复提交"),
    dict(entry_starlight=1099), dict(entry_starlight=None), dict(modules_before=None),
    dict(modules_after=82), dict(modules_after=None), dict(starlight_after=300),
    dict(floor_decisions=[dict(floor=5, shops=[dict(entry=200, returned=False, exit=None, unconfirmed=1)])]),
])
def test_full_refusal_requires_unsubmitted_quote_and_consistent_resources(tmp_path, bad):
    _full_refusal(tmp_path, **bad)
    with pytest.raises(recovery.RecoveryDenied):
        recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")


@pytest.mark.parametrize("case", [
    "ok", "wrong source", "missing capture", "unknown pack", "late", "already paid", "prior attempt", "wrong balance",
])
def test_paused_skill_checkpoint_needs_original_unpaid_shop(tmp_path, monkeypatch, case):
    import os

    prior = tmp_path / "mirror_loop/run_20261215_163813"
    source = prior.parent / "run_20261215_174623"
    refusal = dict(reason="预计余额与报价不符", before=1558, slot=1, offer=["替换希斯克利夫的技能", 84])
    shop = dict(entry=1559 if case == "wrong balance" else 1558, exit=None, returned=False, unconfirmed=1,
                skill_refusal=refusal)
    for name in ("choice", "quote"):
        refusal[name + "_frame"] = f"skill_refusal_{name}_frame.png"
    visit = dict(floor=12, last_route=dict(path=["shop"], enter_clicked=True), shops=[shop])
    s = _full_refusal(source, floor_decisions=[visit], modules_after=82 if case == "already paid" else None,
                      starlight_after=None, advisor_source="other" if case == "wrong source" else prior.name,
                      opening_cost=0, start_floor=12, max_floor=12, trial_ledger={}, owned_gifts=["信念"],
                      recovery=dict(floor=12, attempt=1) if case == "prior attempt" else None)
    write_json(prior / "cycle_summary.json", s | dict(outcome="running"))
    write_json(source / "last_progress.json", dict(started_at=200, last_progress_at=490, last_touch_at=501,
                                                  floor=12, modules_before=87, scene="shop"))
    monkeypatch.setattr(recovery, "_selected_pack", lambda *a: None if case == "unknown pack" else "绽放的绿林")
    for f in (refusal["choice_frame"], refusal["quote_frame"], "unverified_after.png"):
        if f == refusal["quote_frame"] and case == "missing capture":
            continue
        (source / f).touch()
        stamp = (600 if case == "late" else 516) if f == "unverified_after.png" else 509
        os.utime(source / f, (stamp, stamp))
    assert not recovery.skipped_skill_quote(s)
    if case == "ok":
        info = recovery.checkpoint(source, "endless_15f", 2, "full_3")
        assert info["confirmed_pack"] == "绽放的绿林" and info["paused_quote"] == refusal["offer"]
        assert info["skip_skill_floor"] == 12 and info["skill_balance"] == 1558
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(source, "endless_15f", 2, "full_3")


@pytest.mark.parametrize("case", [
    "direct", "choice", "other game", "other runner", "duplicate", "pause moved", "wrong amount",
    "wrong title", "prompt changed", "stale quote", "charged", "changed shelf",
])
def test_paused_skill_only_continues_then_cancels_verified_order(tmp_path, monkeypatch, case):
    import copy

    source = tmp_path / "mirror_loop/run_20261215_174623"
    target = tmp_path / "mirror_loop/run_20261215_175512"
    source.mkdir(parents=True)
    info = dict(mode="endless_15f", floor=12, skip_skill_floor=12, skill_balance=1558, source=source.name,
                started_at=200, interrupted_at=510, last_progress_at=490, last_scene="shop",
                paused_quote=["替换希斯克利夫的技能", 84])
    monkeypatch.setattr(recovery, "current_game_start", lambda: 240 if case == "other game" else 10)
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 550, sleep=lambda t: None))
    write_json(source / "last_progress.json", dict(floor=12, scene="shop"))
    write_json(tmp_path / "latest_progress.json", dict(floor=12, scene="shop"))

    def panel(scene, *tokens):
        items = [dict(text=w, cx=x, cy=y, score=.99) for w, x, y in tokens]
        return _live(scene) | dict(display=":2", floor_hint=None, ocr_items=items)

    name = ("替换希斯克利夫的技能", 784, 277)
    price = ("1558 -1474", 2084, 278)
    cancel = ("取消", 1025, 1089)
    pause = panel("pause_dialog", name, price, ("迷宫进度", 1281, 456), ("当前进度", 888, 922),
                  ("放弃", 1084, 922), ("游戏设置", 1673, 922), ("继续", 1281, 922))
    pause["danger_flags"] = ["has_abandon_button"]
    quote = panel("mirror_map", name, price, cancel, ("购买", 1597, 1088), ("是否消耗84经费进行技能替换？", 1266, 1001))
    choice = panel("unknown", name, ("1558", 2084, 280), cancel, ("确认", 1596, 1088))
    saved = {"unverified_after": copy.deepcopy(pause), "skill_refusal_choice_frame": copy.deepcopy(choice),
             "skill_refusal_quote_frame": copy.deepcopy(quote)}
    shelf = _sold_shelf() | dict(display=":2")
    shelf["ocr_items"][-3]["text"] = "1558"
    newer = copy.deepcopy(shelf)
    if case == "other runner":
        pause["processes"]["ops_runners"].append({"pid": 812})
    if case == "duplicate":
        pause["ocr_items"].append(pause["ocr_items"][-1])
    if case == "pause moved":
        pause["ocr_items"][-1]["cx"] += 19
    if case == "wrong amount":
        pause["ocr_items"][1]["text"] = "1559-1474"
    if case == "wrong title":
        quote["ocr_items"][0]["text"] = "替换李箱的技能"
    if case == "prompt changed":
        quote["ocr_items"][-1]["text"] = "是否消耗184经费进行技能替换？"
    if case == "charged":
        shelf["ocr_items"][-3]["text"] = "1474"
    if case == "changed shelf":
        newer["ocr_items"][-3]["text"] = "1474"
    frames = iter([pause, quote, quote] + ([choice, choice] if case == "choice" else [])
                  + ([quote] if case == "stale quote" else []) + [shelf, newer])

    def inspect(**kw):
        assert kw.get("quiet") is False  # Keep the runner's own activity log enabled.
        if "image_path" in kw:
            return saved[kw["image_path"].stem] | dict(source="offline_image"), 0
        return next(frames), 0

    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    clicks = []
    auto = SimpleNamespace(mouse_click=lambda *xy: clicks.append(xy))
    if case in ("direct", "choice"):
        recovery.return_from_paused_skill(auto, source, target, info, pause, ":2")
        assert clicks == [(1281, 922)] + [(1025, 1089)] * (2 if case == "choice" else 1)
        assert read_json(target / "recovery.json")["resumed_scene"] == "shop"
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.return_from_paused_skill(auto, source, target, info, pause, ":2")
        assert not (target / "recovery.json").exists()
        assert clicks == [(1281, 922), (1025, 1089)][:len(clicks)]


@pytest.mark.parametrize("case", [
    "ok", "low_modules", "changed_game", "prior", "changed_beat", "wrong_debit", "duplicate",
    "paid", "not_shop", "stale", "later", "changed_state", "wrong_team", "changed_image", "weak_pack",
])
def test_farm_quote_requires_two_verified_shelf_debits_and_the_same_pending_shop(tmp_path, monkeypatch, case):
    import os

    from scripts.ops.mirror_decisions import compact_decisions

    root = tmp_path / "ops"
    source = root / "farm_20261216_092333"
    h = dict(floor=4, started_at=200, last_progress_at=480, last_touch_at=490, scene="shop", modules_before=114)
    write_json(source / "last_progress.json", h)
    write_json(root / "latest_progress.json", h | {"last_touch_at": 491} if case == "changed_beat" else h)
    state = root / "mirror_loop/loop_state.json"
    write_json(state, dict(phase="PAUSED"))
    os.utime(state, (100, 300 if case == "changed_state" else 100))
    refusal = dict(reason="当前余额与货架不符", before=249, slot=0, offer=["替换良秀的技能", 240])
    for kind in ("choice", "quote", "pause"):
        name = "unverified_after.png" if kind == "pause" else f"skill_refusal_{kind}_frame.png"
        if kind != "pause":
            refusal[f"{kind}_frame"] = name
        (source / name).write_bytes(b"saved")
        stamp = 506 if kind == "pause" else 499
        os.utime(source / name, (stamp, stamp))
    debits = [dict(kind="skill_replacement", before=v, after=v-120, cost=120,
                   selection=dict(sinner=owner, source="shelf")) for v, owner in
              [(489, "李箱"), (369, "李箱" if case == "duplicate" else "堂吉诃德")]]
    if case == "wrong_debit":
        debits[0]["cost"] = 121
    shop = dict(entry=489, returned=False, exit=None, debits=debits, unconfirmed=1, skill_refusal=refusal)
    route = dict(direction="M", available={"M": "shop"}, path=["shop"], enter_clicked=case != "not_shop")
    visit = dict(floor=4, packs=[dict(refresh=False, candidate="区的奇")], routes=[route], shops=[shop],
                 pack_exit=dict(title="区的奇", left_screen=case != "weak_pack"))
    write_json(source / "floor_decisions.json", dict(version=1, run=source.name, floors=[visit]))
    summary = dict(mode="farm_hard", team=1 if case == "wrong_team" else 2, starlight_preset="value",
                   start_floor=0, max_floor=4, opening_cost=30, gift_systems=["bleed", "slash"],
                   outcome=recovery.SKILL_REFUSAL, error_detail="技能替换报价或画面不符，未提交购买",
                   modules_before=9 if case == "low_modules" else 114, entry_starlight=784, starlight_after=None,
                   modules_after=109 if case == "paid" else None, interrupted_at=500,
                   recovery=dict(floor=4, attempt=1) if case == "prior" else None,
                   floor_decisions=compact_decisions(source))
    write_json(source / "cycle_summary.json", summary)
    if case in ("low_modules", "prior", "wrong_debit", "duplicate", "paid", "not_shop", "wrong_team", "weak_pack"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(source, "farm_hard", 2, "value")
        return
    info = recovery.checkpoint(source, "farm_hard", 2, "value")
    assert info["skill_balance"] == 249 and info["skip_skill_floor"] == 4
    monkeypatch.setattr(recovery, "current_game_start", lambda: 201 if case == "changed_game" else 100)
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 2301 if case == "stale" else 550))
    if case == "later":
        (root / "farm_20261216_101506").mkdir()
    if case == "changed_image":
        path = source / "unverified_after.png"
        path.write_bytes(b"altered")
        os.utime(path, (506, 506))
    assert recovery.farm_quote_current(source, info) is (case == "ok")


@pytest.mark.parametrize("case", ["ok", "wrong_name", "moved", "no_price", "other_runner", "charged", "lost_owner"])
def test_farm_quote_cancel_only_with_matching_screen_and_shelf(tmp_path, monkeypatch, case):
    import copy

    source = tmp_path / "ops/farm_20261216_092333"
    target = source.parent / "farm_20261216_101607"
    info = dict(mode="farm_hard", floor=4, source=source.name, last_scene="shop", skip_skill_floor=4,
                paused_quote=["替换良秀的技能", 240], skill_balance=249, farm_quote_hashes=["saved"],
                started_at=100, last_progress_at=490, interrupted_at=500)
    clicks = []
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 600, sleep=lambda t: None))
    monkeypatch.setattr(recovery, "current_game_start", lambda: 80)
    monkeypatch.setattr(recovery, "farm_quote_current", lambda *a, **kw: not (case == "lost_owner" and clicks))
    monkeypatch.setattr(recovery, "_compact_quote_matches", lambda *a: case != "no_price")

    def frame(scene, *words):
        return _live(scene) | dict(display=":2", floor_hint=None, ocr_items=[
            dict(text=t, cx=x, cy=y, score=.99) for t, x, y in words])

    pause = frame("pause_dialog", ("迷宫进度", 1281, 455), ("当前进度", 888, 922), ("放弃", 1084, 922),
                  ("继续", 1281, 922), ("游戏设置", 1673, 922), ("4层", 1421, 610), ("5层", 1561, 610),
                  ("[HARD]", 1421, 645), ("替换良秀的支能", 784, 277))
    pause["danger_flags"] = ["has_abandon_button"]
    title, cancel = ("替换良秀的技能", 784, 277), ("取消", 1025, 1089)
    quote = frame("mirror_map", title, cancel, ("是否消耗240经费进行技能替换？", 1266, 1001), ("购买", 1597, 1088))
    choice = frame("unknown", title, cancel, ("249", 2128, 280), ("240", 2173, 433), ("确认", 1596, 1088))
    saved = {"skill_refusal_choice_frame": choice, "skill_refusal_quote_frame": quote, "unverified_after": pause}
    verify = copy.deepcopy(quote)
    if case == "wrong_name":
        verify["ocr_items"][0]["text"] = "替换李箱的技能"
    if case == "moved":
        verify["ocr_items"][1]["cx"] += 24
    if case == "other_runner":
        verify["processes"]["ops_runners"].append({"pid": 5})
    shelf = _sold_shelf() | dict(display=":2")
    shelf["ocr_items"][-3]["text"] = "9" if case == "charged" else "249"
    frames = iter([pause, quote, verify, choice, choice, shelf, shelf])

    def inspect(**kw):
        if "image_path" in kw:
            return saved[kw["image_path"].stem] | dict(source="offline_image"), 0
        return next(frames), 0

    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    args = (SimpleNamespace(mouse_click=lambda *xy: clicks.append(xy)), source, target, info, pause, ":2")
    if case == "ok":
        recovery.return_from_paused_skill(*args)
        assert read_json(target / "recovery.json")["resumed_scene"] == "shop"
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.return_from_paused_skill(*args)
        assert not (target / "recovery.json").exists()
    expected = [(1281, 922), (1025, 1089), (1025, 1089)]
    assert clicks == (expected if case in ("ok", "charged") else [] if case == "no_price" else expected[:1])


@pytest.mark.parametrize("case", [
    "ok", "old", "different", "no_trace", "stale", "later", "partial", "heartbeat", "paid", "new_owner",
])
def test_cancelled_skill_shelf_recheck_cannot_replay_the_quote(tmp_path, monkeypatch, case):
    import os

    from PIL import Image

    source = tmp_path / "ops/farm_20261216_092333"
    prior = source.parent / "farm_20261216_102238"
    target = source.parent / "farm_20261216_102712"
    for folder in (source, prior, target):
        folder.mkdir(parents=True)
    info = dict(mode="farm_hard", floor=4, source=source.name, last_scene="shop", skip_skill_floor=4,
                paused_quote=["替换良秀的技能", 240], skill_balance=249, farm_quote_hashes=["saved"],
                started_at=100, last_progress_at=490, interrupted_at=500)
    paths = ["recover_initial.png", "recover_skill_pause.png", "recover_skill_pause_after.png",
             "recover_skill_quote.png", "recover_skill_quote_after.png", "recover_skill_choice.png",
             "recover_skill_choice_after.png", "cycle_summary.json"]
    for i, name in enumerate(paths):
        path = prior / name
        if i == 7:
            write_json(path, dict(mode="farm_hard", team=2, outcome="recovery_denied",
                                  error_detail="其他" if case == "different" else "未核实取消后的原货架与经费"))
        elif i == 6:
            Image.new("L", (2560, 1440), 32).save(path)
        else:
            path.touch()
        stamp = 300 if case == "old" and i == 0 else 599 if case == "stale" and i == 2 else 550+i
        os.utime(path, (stamp, stamp))
    if case == "no_trace":
        (prior / paths[2]).unlink()
    if case == "later":
        (source.parent / "farm_20261216_102331").mkdir()
    if case == "heartbeat":
        (prior / "last_progress.json").touch()
    if case in ("different", "no_trace", "old", "stale", "later", "heartbeat"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery._farm_cancel_attempt(source, info, target)
        return

    frame = Image.new("L", (2560, 1440), 32)
    if case == "partial":
        frame.putpixel((1750, 446), 180)
    frame.save(target / "live.png")
    initial = _sold_shelf() | dict(display=":2", saved_path=str(target / "live.png"))
    initial["ocr_items"][-3]["text"] = "9" if case == "paid" else "249"
    monkeypatch.setattr(recovery, "current_game_start", lambda: 50)
    monkeypatch.setattr(recovery, "farm_quote_current", lambda *a, **kw: True)
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 600))
    monkeypatch.setattr(recovery, "_skill_panel", lambda i, s, **kw: (s["kind"], (1281, 922), "name"))
    phases = iter(["choice", "quote", "pause", "pause", "pause", "quote", "quote", "choice", "choice"])

    def inspect(**kw):
        if "image_path" in kw:
            return dict(source="offline_image", kind=next(phases)), 0
        if case == "new_owner":
            return initial | dict(processes=dict(ops_runners=[{"pid": 2}], limbus=[{}])), 0
        return initial.copy(), 0

    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    no_input = SimpleNamespace(mouse_click=lambda *a: pytest.fail("already cancelled"))
    if case == "ok":
        recovery.return_from_paused_skill(no_input, source, target, info, initial, ":2")
        result = read_json(target / "recovery.json")
        assert result["resumed_scene"] == "shop" and result["cancelled_quote_source"] == prior.name
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.return_from_paused_skill(no_input, source, target, info, initial, ":2")
        assert not (target / "recovery.json").exists()


@pytest.mark.parametrize("case", ["ok", "low", "wrong", "numeric", "two", "unknown", "missing", "slot"])
def test_farm_shelf_balance_requires_sold_cards_and_two_clear_crops(tmp_path, monkeypatch, case):
    from PIL import Image

    from scripts.ops import inspect_screen as probe

    image = tmp_path / "shelf.png"
    if case != "missing":
        Image.new("L", (2560, 1440)).save(image)
    screen = _sold_shelf() | dict(saved_path=str(image))
    screen["ocr_items"][-3]["text"] = {"numeric": "642", "unknown": "?"}.get(case, "6h2")
    if case == "two":
        screen["ocr_items"].append(screen["ocr_items"][-3].copy())
    if case == "slot":
        screen["ocr_items"].pop()
    calls = []

    def ocr(image, quiet):
        assert not quiet
        calls.append(image.size)
        return [dict(text="9" if case == "wrong" and len(calls) > 1 else "249", score=.8 if case == "low" else .99)]

    monkeypatch.setattr(probe, "_run_ocr_on_image", ocr)
    assert recovery._farm_shelf_balance(screen, 249) is (case == "ok")
    if case == "ok":
        assert calls == [(131, 108), (104, 98)]
    if case in ("numeric", "two", "slot", "unknown"):
        assert not calls


def _sold_shelf():
    screen = _live("shop", "特殊商店", "离开", "治疗罪人", "合成饰品", "刷新")
    screen["floor_hint"] = None
    screen["ocr_items"] += [dict(text="2331", cx=1199, cy=273, score=.99),
                            dict(text="已购买", cx=1558, cy=459, score=.99),
                            dict(text="已购买", cx=1866, cy=459, score=.99)]
    return screen


@pytest.mark.parametrize("change", [
    None, "purchase", "other_confirmation", "ambiguous", "low_score", "wrong_slot", "other_runner",
    "wrong_floor", "bad_balance", "partial", "other_display", "exited", "unknown", "low_balance_score",
])
def test_only_actual_sold_shelf_labels_are_exempt_from_the_purchase_guard(change):
    info = dict(mode="endless_15f", floor=4, last_scene="shop", skip_skill_floor=4, skill_balance=2331)
    screen = _sold_shelf()
    before = _sold_shelf()
    with pytest.raises(recovery.RecoveryDenied):
        recovery.check_screen(screen)
    items = screen["ocr_items"]
    if change is None:
        assert recovery._returned_to_shelf(info, screen)
        assert screen == before
        return
    if change in ("purchase", "other_confirmation"):
        items.append(dict(text="购买" if change == "purchase" else "确认", cx=1510, cy=1084, score=1))
    elif change == "ambiguous":
        items.append(items[-3])
    elif change == "low_score":
        items[-1]["score"] = .40
    elif change == "wrong_slot":
        items[-1]["cy"] = 1084
    elif change == "other_runner":
        screen["processes"]["ops_runners"].append(12)
    elif change == "wrong_floor":
        screen["floor_hint"] = 1
    elif change == "bad_balance":
        items[-3]["text"] = "2091"
    elif change == "partial":
        items.pop(1)
    elif change == "other_display":
        screen["source"] = "offline_image"
    elif change == "exited":
        screen["processes"]["limbus"] = []
    elif change == "low_balance_score":
        items[-3]["score"] = .65
    else:
        screen["danger_flags"] = ["unknown"]
    try:
        assert not recovery._returned_to_shelf(info, screen)
    except recovery.RecoveryDenied:
        pass


@pytest.mark.parametrize("fault", [
    None, "amount", "gap", "returned", "unconfirmed", "new_beat", "owner", "old_game", "wrong_menu",
    "wrong_save", "changed_modules", "other_card", "prior_visit", "already_resumed", "wrong_after", "second",
])
def test_paid_shop_after_game_loss_requires_original_receipts_and_two_live_reads(tmp_path, monkeypatch, fault):
    import os

    from PIL import Image

    source, prior, target = [tmp_path / "mirror_loop" / f"run_20261215_{s}" for s in ("211259", "213012", "213700")]
    info = dict(mode="endless_15f", team=2, preset="full_3", floor=7, source=source.name, modules_before=105,
                entry_starlight=1221, confirmed_pack="20区的奇迹复刻", last_scene="shop", attempt=1,
                last_progress_at=400, started_at=300, skip_skill_floor=None)
    saved = dict(outcome="game_lost", mode="endless_15f", team=2)
    write_json(source / "cycle_summary.json", saved)
    os.utime(source / "cycle_summary.json", (450, 450))
    beat = dict(scene="shop", floor=7, modules_before=105, detail="buy_gifts pass 3")
    write_json(source / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", {} if fault == "new_beat" else beat)
    debits = [dict(kind=kind, before=before, after=after, cost=before-after) for kind, before, after in (
        ("skill_replacement", 1400, 1280), ("skill_replacement", 1280, 1160), ("party_heal", 1160, 1060),
        ("purchase", 1060, 858))]
    if fault == "gap":
        debits[2].update(before=1100, cost=40)
    if fault == "amount":
        debits[-1]["cost"] = 201
    visit = dict(entry=1400, exit=None, returned=fault == "returned", unconfirmed=int(fault == "unconfirmed"), debits=debits)
    row = dict(floor=7, shops=[visit], routes=[dict(enter_clicked=True, path=["shop"])])
    write_json(source / "floor_decisions.json", {"floors": [row]})
    write_json(prior / "cycle_summary.json", dict(mode="endless_15f", team=2, outcome="recovery_denied"))
    receipt = dict(info, menu_verified_at=520, continue_position=[1281, 796], infinity_menu=True)
    if fault == "wrong_save":
        receipt["source"] = "different"
    if fault == "already_resumed":
        receipt["confirmed_at"] = 525
    write_json(prior / "recovery.json", receipt)
    for name in ("lobby_before", "recover_lobby", "recover_menu", "recover_dialog", "recover_after"):
        path = prior / f"{name}.png"
        Image.new("RGB", (2, 2)).save(path)
        stamp = 525 if name == "recover_after" else 515
        os.utime(path, (stamp, stamp))
    monkeypatch.setattr(recovery, "current_game_start", lambda: 300 if fault == "old_game" else 500)
    modules = iter([106, 105 if fault == "changed_modules" else 106])

    def shelf(amount):
        screen = _sold_shelf()
        screen["ocr_items"][-3]["text"] = str(amount)
        return screen

    def frame(**kwargs):
        if "image_path" not in kwargs:
            return shelf(857 if fault == "second" else 858), 0
        name = kwargs["image_path"].stem
        if name == "recover_after":
            screen = shelf(859 if fault == "wrong_after" else 858)
        else:
            dialog = name == "recover_dialog"
            words = ["探索状态", "西西弗之镜第7层", "进入"]
            if dialog:
                words.extend(["迷宫进度", "继续", "终止探索", "取消"])
            screen = _live("pause_dialog" if dialog else "mirror_map", *words)
            screen["floor_hint"] = 7
            screen["ocr_items"][-1]["text"] = "1221"
            title = "其他主题" if fault == "wrong_menu" else info["confirmed_pack"]
            screen["ocr_items"].append(dict(text=title + "[INFINITY]", cx=2170, cy=400, score=.99))
        return dict(screen, source="offline_image"), 0

    monkeypatch.setattr(recovery, "inspect_screen", frame)
    initial = shelf(822 if fault == "prior_visit" else 858)
    if fault == "owner":
        initial["processes"]["ops_runners"].append(12)
    if fault == "other_card":
        initial["ocr_items"][-1]["cx"] = 1247

    def verify():
        recovery.verify_in_place_shop(source, target, info, initial, ":2", read_resources=lambda img: (next(modules),))

    if fault:
        with pytest.raises(recovery.RecoveryDenied):
            verify()
        assert not (target / "recovery.json").exists()
        return
    verify()
    assert info["resumed_scene"] == "shop" and info["paid_shop_balance"] == 858
    assert info["landing_modules"] == 106 and info["landing_source"] == prior.name


@pytest.mark.parametrize("issue", [None, "already_landed", "wrong_save", "wrong_team", "no_screen",
                                   "new_game", "missing", "another_attempt", "started", "second_balance",
                                   "no_lobby", "late", "changed", "reduced", "unreadable"])
def test_15f_already_entered_shop_never_resubmits_continue(tmp_path, monkeypatch, issue):
    import os

    from PIL import Image

    source, prior, target = (tmp_path / name for name in ("run_1", "run_2", "run_3"))
    _full_refusal(source)
    info = recovery.checkpoint(source, "endless_15f", 2, "full_3")
    previous = dict(info, menu_verified_at=520, continue_position=[1281, 796])
    previous.pop("skill_balance")
    if issue == "already_landed":
        previous["confirmed_at"] = 528
    if issue == "wrong_save":
        previous["entry_starlight"] = 100
    if issue == "another_attempt":
        (tmp_path / "run_25").mkdir()
    write_json(prior / "cycle_summary.json", dict(mode="endless_15f", team=1 if issue == "wrong_team" else 2,
                                                 outcome="recovery_denied"))
    if issue != "missing":
        write_json(prior / "recovery.json", previous)
    if issue == "started":
        (prior / "last_progress.json").touch()
    for part in ("menu", "dialog", "after"):
        if part != "after" or issue != "no_screen":
            (prior / f"recover_{part}.png").touch()
    for stamp, name in enumerate(("lobby_before.png", "recover_lobby.png"), start=515):
        if issue != "no_lobby" or stamp == 515:
            Image.new("RGB", (2, 2)).save(prior / name)
            os.utime(prior / name, (stamp, 600 if issue == "late" else stamp))
    modules = iter({"changed": [100, 101], "reduced": [9, 9], "unreadable": [None, None]}.get(issue, [100, 100]))

    def read_resources(shot):
        return next(modules), 5, 134, shot

    monkeypatch.setattr(recovery, "current_game_start", lambda: 140 if issue == "new_game" else 30)
    other = _sold_shelf()
    if issue == "second_balance":
        other["ocr_items"][-3]["text"] = "2091"
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (other, 0))
    if issue:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.verify_in_place_shop(source, target, info, _sold_shelf(), ":2", read_resources=read_resources)
        assert not (target / "recovery.json").exists()
        return
    recovery.verify_in_place_shop(source, target, info, _sold_shelf(), ":2", read_resources=read_resources)
    verified = read_json(target / "recovery.json")
    assert verified["landing_source"] == prior.name and verified["resumed_scene"] == "shop"
    assert verified["skip_skill_floor"] == 5 and verified["skill_balance"] == 2331
    assert verified["landing_modules"] == 100 and verified["modules_before"] == info["modules_before"]


@pytest.mark.parametrize("issue", [None, "never_visible", "wrong", "modal", "other_owner", "loading_tip", "drawer"])
def test_restore_15f_waits_only_for_missing_shelf_balance_without_another_click(tmp_path, monkeypatch, issue):
    _full_refusal(tmp_path)
    info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
    menu = _live("mirror_map", *SAVE)
    dialog = _live("pause_dialog", *DIALOG)
    menu["ocr_items"][-1]["text"] = dialog["ocr_items"][-1]["text"] = "1233"
    fade = _sold_shelf()
    fade["ocr_items"].pop(-3)
    if issue == "modal":
        fade["ocr_items"].append(dict(text="确认", cx=1510, cy=1084, score=1))
    if issue == "other_owner":
        fade["processes"]["ops_runners"].append(345)
    if issue == "wrong":
        fade["ocr_items"].append(dict(text="2091", cx=1199, cy=273, score=.99))
    if issue in ("loading_tip", "drawer"):
        fade = _live("battle_detail_drawer", "被动技能", "战斗小贴士",
                     "NOW LOADING..." if issue == "loading_tip" else "浏览图鉴")
    frames = iter([_live("lobby"), _live("lobby"), menu, dialog] +
                  [fade] * (8 if issue == "never_visible" else 1) + [_sold_shelf()])
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (next(frames), 0))
    calls = []
    auto = SimpleNamespace(
        take_screenshot=lambda: True, find_element=lambda *a, **kw: False,
        click_element=lambda t, **kw: calls.append(t) or True,
        sleep=lambda n: None, mouse_click=lambda *xy: calls.append(xy), mouse_to_blank=lambda: None,
    )
    if issue not in (None, "loading_tip"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery.enter_save(auto, info, tmp_path, ":2")
        assert "confirmed_at" not in read_json(tmp_path / "recovery.json")
    else:
        recovery.enter_save(auto, info, tmp_path, ":2")
        assert read_json(tmp_path / "recovery.json")["resumed_scene"] == "shop"
    assert len(calls) == 4 and calls[-1] == (1281, 796)


@pytest.mark.parametrize("issue", [
    None, "late", "different_game", "unrelated", "floor", "another_team", "still_shopping",
    "conflicting_modules", "missing_image", "balance", "intervening", "repeated", "settled",
])
def test_15f_reload_binds_only_adjacent_live_opening_evidence(tmp_path, monkeypatch, issue):
    import os

    from scripts.ops import mirror_credit

    original, source = (tmp_path / ("run_20261214_" + stamp) for stamp in ("032450", "033758"))
    prior = dict(mode="endless_15f", team=1 if issue == "another_team" else 2, starlight_preset="full_3",
                 start_floor=0, outcome="running" if issue != "settled" else "completed",
                 modules_before=87, entry_starlight=1233)
    write_json(original / "cycle_summary.json", prior)
    write_json(original / "last_progress.json", dict(
        started_at=50, last_progress_at=95, last_touch_at=96 if issue == "still_shopping" else 95,
        scene="shop", floor=2 if issue == "floor" else 1, modules_before=87))
    _full_refusal(source, opening_cost=930 if issue == "unrelated" else 0, start_floor=1, entry_starlight=None,
                  modules_before=None, modules_after=86 if issue == "conflicting_modules" else 87,
                  recovery={"floor": 5, "attempt": 1} if issue == "repeated" else None)
    for image, stamp in ((original / "starlight_entry.png", 55), (original / "verified_opening.png", 56),
                         (source / "resume_before.png", 140 if issue == "late" else 97)):
        image.touch()
        os.utime(image, (stamp, stamp))
    if issue == "missing_image":
        (original / "verified_opening.png").unlink()
    if issue == "intervening":
        (tmp_path / "run_20261214_033700").mkdir()
    monkeypatch.setattr(recovery, "current_game_start", lambda: 70 if issue == "different_game" else 30)
    monkeypatch.setattr(mirror_credit, "_ocr", lambda path: path.name)
    monkeypatch.setattr(mirror_credit, "_opening", lambda name, value:
                        value == 1233 and not (name == "verified_opening.png" and issue == "balance"))
    if issue is not None:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(source, "endless_15f", 2, "full_3")
        return
    info = recovery.checkpoint(source, "endless_15f", 2, "full_3")
    assert info["opening_source"] == original.name and info["source"] == source.name
    assert info["modules_before"] == 87 and info["entry_starlight"] == 1233 and info["skip_skill_floor"] == 5
    assert read_json(source / "cycle_summary.json")["modules_before"] is None


@pytest.mark.parametrize("landing", ["mirror_map", "shop", "purchase", "partial"])
def test_restore_after_crash_checks_menu_continue_and_landing(monkeypatch, tmp_path, landing):
    if landing == "mirror_map":
        _checkpoint(tmp_path, outcome="display_lost")
        target = _live("mirror_map", "正在探索第5层")
    else:
        _skill_checkpoint(tmp_path)
        target = _live("shop", "刷新", "离开", "治疗罪人", "合成饰品")
        target["floor_hint"] = None
        if landing == "purchase":
            target["ocr_items"].append(dict(text="购买", cx=1510, cy=1084))
        if landing == "partial":
            target["ocr_items"].pop(0)
    info = recovery.checkpoint(tmp_path, "farm_hard", 1, "value")
    frames = iter(
        [
            _live("lobby"),
            _live("lobby"),
            _live("mirror_map", *SAVE),
            _live("pause_dialog", *DIALOG),
            _live("loading"),
            target,
        ]
    )
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (next(frames), 0))
    calls = []
    auto = SimpleNamespace(
        take_screenshot=lambda: True,
        find_element=lambda *a, **kw: False,
        click_element=lambda t, **kw: calls.append(t) or True,
        sleep=lambda n: None,
        mouse_click=lambda *xy: calls.append(xy),
        mouse_to_blank=lambda: None,
    )
    if landing in ("purchase", "partial"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery.enter_save(auto, info, tmp_path, ":2")
        assert len(calls) == 4 and calls[-1] == (1281, 796)
        assert "confirmed_at" not in read_json(tmp_path / "recovery.json")
        return
    recovery.enter_save(auto, info, tmp_path, ":2")
    assert calls == [
        "home/drive_assets.png",
        "home/mirror_dungeons_assets.png",
        "mirror/road_to_mir/enter_assets.png",
        (1281, 796),
    ]
    receipt = read_json(tmp_path / "recovery.json")
    assert receipt["attempt"] == 1 and receipt["resumed_scene"] == landing and receipt["team"] == 1


@pytest.mark.parametrize("change", ["floor", "button", "two_buttons", "modal", "account", "offline", "other_runner"])
def test_mismatched_or_unknown_dialog_is_never_confirmed(tmp_path, change):
    _checkpoint(tmp_path)
    info = recovery.checkpoint(tmp_path, "farm_hard", 1, "value")
    d = _live("pause_dialog", *DIALOG)
    if change == "floor":
        d["floor_hint"] = 4
    if change == "button":
        d["ocr_items"] = [i for i in d["ocr_items"] if i["text"] != "继续"]
    if change == "two_buttons":
        d["ocr_items"].append(dict(text="继续", cx=1280, cy=790))
    if change == "modal":
        d["ocr_items"].append(dict(text="确认购买", cx=1220, cy=680))
    if change == "account":
        d["ocr_items"][-1]["text"] = "655"
    if change == "offline":
        d["source"] = "screenshot"
    if change == "other_runner":
        d["processes"]["ops_runners"] = [{"pid": 456}]
    with pytest.raises(recovery.RecoveryDenied):
        recovery.check_save(info, d, dialog=True)


def _infinity_screen(dialog=False):
    screen = _live("pause_dialog" if dialog else "mirror_map", "探索状态", "西西弗之镜第8层", "进入")
    screen["floor_hint"] = 8
    screen["ocr_items"].append(dict(text="20区的奇迹 复刻 [INFINITY]", cx=2102, cy=400))
    if dialog:
        screen["ocr_items"].extend(dict(text=t, cx=1281, cy=796)
                                   for t in ("迷宫进度", "继续", "终止探索", "取消", "[HARD]"))
    return screen


@pytest.mark.parametrize("dialog", [False, True])
@pytest.mark.parametrize("change", [None, "mode", "pack", "unknown", "position", "starlight", "floor", "switch"])
def test_infinity_requires_the_active_pack_and_saved_balance(dialog, change):
    info = dict(mode="endless_15f", floor=8, entry_starlight=500, confirmed_pack="20区的奇迹复刻")
    screen = _infinity_screen(dialog)
    row = screen["ocr_items"][4]
    if change == "mode":
        info["mode"] = "farm_hard"
    if change == "pack":
        info["confirmed_pack"] = "深夜清扫复刻"
    if change == "unknown":
        info.pop("confirmed_pack")
    if change == "position":
        row["cy"] = 722
    if change == "starlight":
        info["entry_starlight"] = 550
    if change == "floor":
        info["floor"] = screen["floor_hint"] = 5
        screen["ocr_items"][1]["text"] = "西西弗之镜第5层"
    if change == "switch":
        info["infinity_menu"] = True
        row["text"] = "INFINITY MIRROR"
    if change:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.check_save(info, screen, dialog=dialog)
        return
    assert recovery.check_save(info, screen, dialog=dialog) == ((1281, 796) if dialog else None)


@pytest.mark.parametrize("dialog", [False, True])
@pytest.mark.parametrize("issue", [
    None, "star", "title", "header", "dim", "not_chosen", "misplaced", "wrong_team", "earlier",
    "no_quote", "wrong_mode", "switch", "missing_hard",
])
def test_late_untagged_shop_is_bound_to_the_actual_title_and_header(dialog, issue):
    screen = _infinity_screen(dialog)
    floor = 8 if issue == "earlier" else 13
    screen["floor_hint"] = floor
    items = screen["ocr_items"]
    items[1].update(text=f"西西弗之镜第{floor}层", cx=2215, cy=314, score=.99)
    items[3].update(text="1233", score=.99)
    items[4].update(text="仲春夜之梦2", score=.99)
    items.append(dict(text="平行叠加模式：OFF", cx=2110, cy=690))
    if dialog and issue != "missing_hard":
        items.append(dict(text="[HARD]", cx=1105, cy=657, score=.98))
    info = dict(mode="endless_15f", preset="full_3", team=2, floor=floor, entry_starlight=1233,
                last_scene="shop", skip_skill_floor=floor, skill_balance=2995, confirmed_pack="仲春夜之梦2")
    if issue == "star":
        items[3]["text"] = "1232"
    if issue == "title":
        items[4]["text"] = "仲春夜之梦"
    if issue == "header":
        items[1]["score"] = .84
    if issue == "dim":
        items[4]["score"] = .72
    if issue == "not_chosen":
        del info["confirmed_pack"]
    if issue == "misplaced":
        items[4]["cy"] = 690
    if issue == "wrong_team":
        info["team"] = 1
    if issue == "no_quote":
        del info["skill_balance"]
    if issue == "wrong_mode":
        info["preset"] = "value"
    if issue == "switch":
        items[4]["text"] = "INFINITY MIRROR"
    if issue is None or (issue == "missing_hard" and not dialog):
        assert recovery.check_save(info, screen, dialog=dialog) == ((1281, 796) if dialog else None)
    else:
        # Before floor 11 this unlabelled layout has no proof of difficulty.
        if issue == "earlier":
            info["infinity_menu"] = True
        with pytest.raises(recovery.RecoveryDenied):
            recovery.check_save(info, screen, dialog=dialog)


@pytest.mark.parametrize("issue", [
    "ok", "no_playback", "wrong_scene", "bad_marker", "retry", "changed_game", "stale", "prior_dialog",
    "floor", "wrong_team", "prior_title", "other_title", "weak", "balance", "modules", "spent",
    "no_hard", "moved", "unknown", "duplicate", "dialog_title", "no_proof", "changed_after", "not_full",
])
def test_unlabelled_playback_save_after_a_daily_needs_matching_frames(tmp_path, monkeypatch, issue):
    import time

    from PIL import Image

    source, prior, target = (tmp_path / f"run_20261222_{stamp}" for stamp in ("013322", "052207", "052500"))
    for path in (source, prior, target):
        path.mkdir()
    now = time.time()
    start = now - 13000
    info = dict(source=source.name, mode="endless_15f", team=3, preset="full_3", floor=14, attempt=1,
                confirmed_pack="紫色编码", entry_starlight=1277, modules_before=74, last_scene="extreme_battle",
                cycle_playback=True, last_wave_turn=[1, 3, 5], started_at=start, last_progress_at=now-1205,
                interrupted_at=now-1160)
    for key, value in {"no_playback": ("cycle_playback", False), "wrong_scene": ("last_scene", "shop"),
                       "retry": ("attempt", 2), "bad_marker": ("last_wave_turn", [0, 3, 5]),
                       "stale": ("last_progress_at", now-1600), "wrong_team": ("team", 1),
                       "not_full": ("preset", "value")}.items():
        if issue == key:
            info[value[0]] = value[1]
    write_json(prior / "cycle_summary.json", dict(outcome="recovery_denied", mode="endless_15f", team=3,
                                                  error_detail="无法核实同一困难镜牢存档"))
    for name in ("lobby_before", "recover_lobby", "recover_menu"):
        Image.new("L", (3, 3)).save(prior / f"{name}.png")
    if issue == "prior_dialog":
        (prior / "recover_dialog.png").touch()
    if issue == "no_proof":
        (prior / "recover_menu.png").unlink()

    def screen(dialog=False):
        s = _infinity_screen(dialog)
        s["floor_hint"] = 14
        items = s["ocr_items"]
        items[1].update(text="西西弗之镜第14层", cx=2215, cy=316, score=.99)
        items[3].update(text="1277", score=.99)
        items[4].update(text="紫色编码", score=.99)
        items.append(dict(text="平行叠加模式：OFF", cx=2110, cy=690))
        if dialog and issue != "no_hard":
            items.append(dict(text="[HARD]", cx=1105, cy=657, score=.98))
        return s

    menu, saved, dialog = screen(), screen() | {"source": "offline_image"}, screen(True)
    if issue == "floor":
        menu["floor_hint"] = 13
    if issue == "prior_title":
        saved["ocr_items"][4]["text"] = "另一卡包"
    if issue == "balance":
        saved["ocr_items"][3]["text"] = "1278"
    if issue == "weak":
        menu["ocr_items"][3]["score"] = .4
    if issue == "other_title":
        menu["ocr_items"][4]["text"] = "紫色"
    if issue == "moved":
        menu["ocr_items"][4]["cy"] = 700
    if issue == "unknown":
        menu["danger_flags"].append("unknown_modal")
    if issue == "duplicate":
        dialog["ocr_items"].append(dict(text="继续", cx=1281, cy=796))
    if issue == "dialog_title":
        dialog["ocr_items"][4]["text"] = "另一卡包"
    monkeypatch.setattr(recovery, "current_game_start", lambda: start + (1 if issue == "changed_game" else -1))
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kwargs: (saved, 0))
    amounts = iter([73, 73] if issue == "spent" else [81, 80 if issue == "modules" else 81])

    def check():
        recovery.verify_in_place_menu(source, target, info, menu, read_resources=lambda _: (next(amounts),))
        if issue == "changed_after":
            monkeypatch.setattr(recovery, "current_game_start", lambda: start+1)
        return recovery.check_save(info, dialog, dialog=True)

    if issue == "ok":
        assert check() == (1281, 796)
        assert info["landing_modules"] == 81 and info["landing_source"] == prior.name
    else:
        with pytest.raises(recovery.RecoveryDenied):
            check()


@pytest.mark.parametrize("change", [None, "game", "old", "another", "clicked", "balance", "entry", "saved", "live"])
def test_rejected_infinity_entrance_checks_the_adjacent_attempt_before_entering(monkeypatch, tmp_path, change):
    from PIL import Image

    source, prior, target = (tmp_path / f"run_20261214_{stamp}" for stamp in ("095758", "104929", "105913"))
    for d in (source, prior, target):
        d.mkdir()
    info = dict(mode="endless_15f", team=2, floor=8, entry_starlight=500, confirmed_pack="20区的奇迹复刻",
                last_scene="shop", skip_skill_floor=8, started_at=80, last_progress_at=90, interrupted_at=100,
                modules_before=101, skill_balance=2331)
    write_json(prior / "cycle_summary.json", dict(outcome="recovery_denied", mode="endless_15f", team=2,
                                                 error_detail="无法核实同一困难镜牢存档"))
    for name in ("lobby_before", "recover_lobby", "recover_menu"):
        Image.new("L", (3, 3)).save(prior / f"{name}.png")
    if change == "old":
        info["interrupted_at"] = (prior / "recover_menu.png").stat().st_mtime + 1
    if change == "another":
        (tmp_path / "run_20261214_100000").mkdir()
    if change == "clicked":
        (prior / "recover_dialog.png").touch()
    monkeypatch.setattr(recovery, "current_game_start", lambda: 110 if change == "game" else 30)
    saved = _infinity_screen() | {"source": "offline_image"}
    if change == "saved":
        saved["ocr_items"][4]["text"] = "其他[INFINITY]"
    menu = _infinity_screen()
    if change == "entry":
        menu["ocr_items"][3]["text"] = "501"
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (saved, 0))
    balances = iter([103, 102 if change == "balance" else 103])

    def verify():
        recovery.verify_in_place_menu(source, target, info, menu, read_resources=lambda _: (next(balances),))

    if change not in (None, "live"):
        with pytest.raises(recovery.RecoveryDenied):
            verify()
        assert "infinity_menu" not in info
        return
    verify()
    assert info["landing_modules"] == 103 and info["landing_source"] == prior.name
    if change == "live":
        menu["ocr_items"][4]["text"] = "其他[INFINITY]"
    screens = iter([menu, _infinity_screen(dialog=True), _sold_shelf()])
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (next(screens), 0))
    calls = []
    auto = SimpleNamespace(take_screenshot=lambda: True, click_element=lambda t, **kw: calls.append(t) or True,
                           sleep=lambda n: None, mouse_click=lambda *xy: calls.append(xy), mouse_to_blank=lambda: None)
    if change == "live":
        with pytest.raises(recovery.RecoveryDenied):
            recovery.enter_save(auto, info, target, ":2")
        assert not calls
        return
    recovery.enter_save(auto, info, target, ":2")
    assert calls == ["mirror/road_to_mir/enter_assets.png", (1281, 796)]
    assert info["resumed_scene"] == "shop"


@pytest.mark.parametrize("case", ["ok", "other_attempt", "wrong_amount", "chained", "different_store", "no_lobby"])
def test_loaded_shop_uses_original_lobby_receipts_without_another_continue(tmp_path, monkeypatch, case):
    from PIL import Image

    source, lobby, prior, target = (tmp_path / f"run_20261214_{suffix}" for suffix in
                                   ("230817", "231415", "231835", "232106"))
    info = dict(mode="endless_15f", team=2, floor=8, entry_starlight=500, confirmed_pack="20区的奇迹复刻",
                last_scene="shop", skip_skill_floor=8, started_at=80, last_progress_at=90, interrupted_at=100,
                modules_before=107, skill_balance=2331)
    for path in (source, lobby, prior, target):
        path.mkdir()
    write_json(lobby / "cycle_summary.json", dict(mode=info["mode"], team=2, outcome="recovery_denied",
                                                 error_detail="无法核实同一困难镜牢存档"))
    for name in ("lobby_before", "recover_lobby", "recover_menu"):
        if name != "recover_lobby" or case != "no_lobby":
            Image.new("L", (3, 3)).save(lobby / f"{name}.png")
    write_json(prior / "cycle_summary.json", dict(mode=info["mode"], team=2, outcome="recovery_denied",
                                                 error_detail="继续后未确认原局落点"))
    write_json(prior / "recovery.json", dict(info, menu_verified_at=520, continue_position=[1281, 796],
                                             landing_modules=110 if case == "wrong_amount" else 109,
                                             infinity_menu=True, landing_source=lobby.name if case != "chained" else "x"))
    for part in ("menu", "dialog", "after"):
        (prior / f"recover_{part}.png").touch()
    if case == "other_attempt":
        (tmp_path / "run_20261214_231500").mkdir()
    monkeypatch.setattr(recovery, "current_game_start", lambda: 10)
    frames = []

    def read(**kwargs):
        if "image_path" in kwargs:
            return _infinity_screen() | {"source": "offline_image"}, 0
        frames.append(kwargs["save_path"])
        shelf = _sold_shelf()
        if case == "different_store":
            shelf["ocr_items"][-3]["text"] = "1220"
        return shelf, 0

    monkeypatch.setattr(recovery, "inspect_screen", read)

    def verify():
        recovery.verify_in_place_shop(source, target, info, _sold_shelf(), ":2",
                                      read_resources=lambda _: (109, 5, 134, None))

    if case == "ok":
        verify()
        assert info["landing_modules"] == 109 and info["resumed_scene"] == "shop"
        assert frames == [target / "recover_after.png"]
    else:
        with pytest.raises(recovery.RecoveryDenied):
            verify()
        assert not (target / "recovery.json").exists()


def test_in_place_continuation_requires_same_session_and_wave(tmp_path):
    _checkpoint(tmp_path, outcome="stuck_battle_timeout")
    info = recovery.checkpoint(tmp_path, "farm_hard", 1, "value")
    screen = _live("battle", "胜率") | {"wave_hint": "WAVE 1/1"}
    assert recovery.same_battle(info, screen, 90)
    assert not recovery.same_battle(info, screen, 110)
    assert not recovery.same_battle(info, dict(screen, wave_hint="WAVE 2/3"), 90)
    assert not recovery.same_battle(info, dict(screen, scene="unknown"), 90)


@pytest.mark.parametrize("issue", ["ok", "conflict", "expired", "new", "turn", "wave", "changed", "missing", "danger"])
def test_recheck_missing_wave_requires_two_matching_live_reads(monkeypatch, tmp_path, issue):
    _checkpoint(tmp_path, outcome="stuck_battle_timeout")
    info = recovery.checkpoint(tmp_path, "farm_hard", 1, "value")
    screen = _live("battle", "WAVE", "TURN", "胜率")
    if issue == "conflict":
        screen["wave_hint"] = "WAVE 2/2"
    starts = iter([110 if issue == "new" else 90, 101 if issue == "expired" else 90])
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))
    captures = []

    def inspect(*, save_path, **kw):
        captures.append(save_path)
        return dict(screen, saved_path=str(save_path), danger_flags=["modal"] if issue == "danger" else []), 0

    first = ("WAVE 1/1", 31)
    other = {"turn": ("WAVE 1/1", 32), "wave": ("WAVE 1/2", 31),
             "changed": ("WAVE 1/1", 30), "missing": None}.get(issue, first)
    reads = iter([first, other])
    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    monkeypatch.setattr(recovery, "_battle_hud", lambda path: next(reads))
    if issue == "danger":
        with pytest.raises(recovery.RecoveryDenied):
            recovery.verify_surviving_battle(info, screen, tmp_path, ":2")
        return
    assert recovery.verify_surviving_battle(info, screen, tmp_path, ":2") == (issue == "ok")
    assert info.get("verified_hud") == (list(first) if issue == "ok" else None)
    if issue == "ok":
        assert len(set(captures)) == 2
    if issue in ("conflict", "new"):
        assert not captures


@pytest.mark.parametrize("case", ["ok", "missing", "turn", "back", "total", "changed", "stale", "few",
                                  "battle_timeout", "other_floor", "marker", "different", "hidden"])
def test_cycle_cutoff_can_observe_one_new_wave_without_overwriting_the_last_turn(monkeypatch, tmp_path, case):
    marker = [2, 3, 14]
    event = dict(floor=12 if case == "other_floor" else 13, last_wave_turn=[2, 3, 12] if case == "marker" else marker,
                 interrupted_by="cycle_timeout", deadline_reached=False, attempt_advances=1 if case == "few" else 5)
    _checkpoint(tmp_path, mode="endless_15f", max_floor=13, modules_after=None, battle_events=[event],
                interrupted_at=699 if case == "stale" else 582,
                outcome="stuck_battle_timeout" if case == "battle_timeout" else "timeout")
    write_json(tmp_path / "last_progress.json", dict(floor=13, scene="extreme_battle", started_at=100,
                                                     last_progress_at=500, battle={"last_wave_turn": marker}))
    info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
    screen = _live("battle") | dict(floor_hint=None, wave_hint=None if case == "missing" else "WAVE 3/3")
    if case == "different":
        screen["wave_hint"] = "WAVE 1/3"
    monkeypatch.setattr(recovery, "current_game_start", lambda: 80)
    monkeypatch.setattr(recovery, "inspect_screen", lambda save_path, **kw: (
        dict(screen, saved_path=str(save_path), scene="unknown" if case == "hidden" else "battle"), 0))
    new = {"turn": ("WAVE 3/3", 18), "back": ("WAVE 3/3", 13), "total": ("WAVE 3/4", 16)}.get(case, ("WAVE 3/3", 16))
    reads = iter([new, ("WAVE 3/3", 17) if case == "changed" else new])
    monkeypatch.setattr(recovery, "_battle_hud", lambda _: next(reads))
    ok = case in ("ok", "missing")
    assert recovery.verify_surviving_battle(info, screen, tmp_path, ":2") is ok
    assert info.get("verified_hud") == (list(new) if ok else None)
    assert info["last_wave_turn"] == [2, 3, 14]


@pytest.mark.parametrize("case", [
    "ok", "hint", "wrong turn", "changing", "other wave", "lost process", "pack", "stale", "different run",
    "no retry", "previous turn", "heartbeat", "stage timeout", "exit", "normal submit", "wrong total", "other floor",
])
def test_pending_fallback_retry_rechecks_two_live_turns_after_a_hard_limit(monkeypatch, tmp_path, case):
    from scripts.ops.mirror_decisions import DecisionLedger

    book = DecisionLedger(tmp_path)
    book.record(13, "pack", candidate="充满祝福的嘉年华", refresh=False)
    book.record(13, "pack_exit", title="充满祝福的嘉年华", left_screen=case != "pack")
    marker = [1, 2 if case == "wrong total" else 1, 4]
    first = [1, 1, 1]
    event = dict(floor=12 if case == "other floor" else 13, last_wave_turn=marker,
                 recent_wave_turns=[marker, [1, 1, 3] if case == "previous turn" else first],
                 deadline_kind="stage_timeout" if case == "stage timeout" else "hard_limit",
                 deadline_reached=True, stalled=True, hard_limit_remaining_sec=0,
                 exit_scene="mirror_map" if case == "exit" else None,
                 unconfirmed_wave_turn=first, battle_restarts=0 if case == "no retry" else 3)
    _checkpoint(tmp_path, mode="endless_15f", max_floor=13, modules_after=None, battle_events=[event],
                interrupted_at=700 if case == "stale" else 521, outcome="stuck_battle_timeout")
    write_json(tmp_path / "last_progress.json", dict(
        floor=13, scene="extreme_battle", started_at=100, last_progress_at=500,
        detail="floor 13 turn_submit #31" if case == "normal submit" else "floor 13 fallback_turn_submit #31",
        battle=dict(last_wave_turn=[1, 1, 5] if case == "different run" else marker,
                    unconfirmed_wave_turn=None if case == "heartbeat" else first,
                    battle_restarts=event["battle_restarts"])))
    info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
    screen = _live("battle") | dict(floor_hint=None, wave_hint="WAVE 1/1" if case == "hint" else None)
    starts = iter([80, 81 if case == "lost process" else 80])
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))
    monkeypatch.setattr(recovery, "inspect_screen", lambda save_path, **kw: (
        dict(screen, saved_path=str(save_path)), 0))
    live = ("WAVE 1/2" if case == "other wave" else "WAVE 1/1", 1 if case == "wrong turn" else 2)
    reads = iter([live, ("WAVE 1/1", 3) if case == "changing" else live])
    monkeypatch.setattr(recovery, "_battle_hud", lambda path, **kw: next(reads))
    accepted = case in ("ok", "hint")
    assert recovery.verify_surviving_battle(info, screen, tmp_path, ":2") == accepted
    if accepted:
        assert list(reads) == [] and info["verified_hud"] == ["WAVE 1/1", 2]
        assert info["last_wave_turn"] == [1, 1, 4] and info["attempt"] == 1


@pytest.mark.parametrize("case", ["ok", "not pending", "weak", "wrong", "unreadable", "enemy", "extra", "header"])
def test_retry_second_turn_requires_agreement_from_isolated_digits(monkeypatch, tmp_path, case):
    from PIL import Image

    from module.expert import extreme_battle
    from scripts.ops import inspect_screen

    shot = tmp_path / "retry.png"
    Image.new("RGB", (2560, 1440)).save(shot)
    labels = [dict(text=t, score=.99) for t in ("ENEMY" if case == "enemy" else "WAVE", "1/1", "TURN", "2")]
    labels[3]["score"] = .67 if case == "weak" else .76
    if case == "extra":
        labels.append(dict(text="2", score=.98))
    if case == "header":
        labels[1]["score"] = .83
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda *a, **kw: labels)
    monkeypatch.setattr(extreme_battle, "_read_turn_digits", lambda crop: {
        "wrong": "3", "unreadable": ""}.get(case, "2"))
    assert recovery._battle_hud(shot, pending_retry=case != "not pending") == (
        ("WAVE 1/1", 2) if case == "ok" else None)


def test_battle_hud_requires_unambiguous_labeled_rows(monkeypatch, tmp_path):
    from PIL import Image

    from scripts.ops import inspect_screen

    shot = tmp_path / "battle.png"
    Image.new("RGB", (2560, 1440)).save(shot)
    items = [dict(text=t, score=.99) for t in ("WAVE", "1/1", "TURN", "10")]

    def recognize(crop, **kw):
        assert crop.size == (236, 195)
        return items

    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", recognize)
    assert recovery._battle_hud(shot) == ("WAVE 1/1", 10)
    items[0]["text"] = "ENEMY"
    assert recovery._battle_hud(shot) is None
    items[1]["text"] = "2/12"
    assert recovery._battle_hud(shot) == ("ENEMY", 10)
    items[0]["text"] = "ENEM"
    assert recovery._battle_hud(shot) == ("ENEMY", 10)
    items[0]["text"] = "NHM"
    assert recovery._battle_hud(shot) is None
    red = Image.new("RGB", (2560, 1440))
    red.paste((160, 10, 20), (20, 55, 80, 88))
    red.save(shot)
    assert recovery._battle_hud(shot) == ("ENEMY", 10)
    items[0]["text"] = "WAVE"
    assert recovery._battle_hud(shot) is None
    first = items.pop(0)
    assert recovery._battle_hud(shot) == ("ENEMY", 10)
    items.insert(0, first)
    items[1]["text"] = "1/1"
    items[0].update(text="WAVE", score=.89)
    assert recovery._battle_hud(shot) is None
    items[0]["score"] = .99
    items.append(dict(text="9", score=.99))
    assert recovery._battle_hud(shot) is None


@pytest.mark.parametrize("case", ["dim", "visible", "turn", "conflict"])
def test_dim_wave_row_never_confirms_or_overrides_a_readable_fraction(monkeypatch, tmp_path, case):
    from PIL import Image

    from scripts.ops import inspect_screen

    path = tmp_path / "fade.png"
    image = Image.new("L", (2560, 1440), 30)
    image.paste(210, (100, 122, 165, 170))
    if case == "visible":
        image.paste(190, (100, 58, 165, 90))
    image.save(path)
    items = [dict(text=t, score=s) for t, s in [("MAW", .62), ("8/3", .74), ("TURN", .99), ("16", .99)]]
    if case == "conflict":
        items[1]["score"] = .99
    if case == "turn":
        items[-1]["score"] = .7
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda *args, **kwargs: items)
    assert recovery._battle_hud(path) == (("FADE", 16) if case == "dim" else None)


@pytest.mark.parametrize("labels,valid", [
    (["FADE", "WAVE 1/1", "ENEMY", "FADE", "WAVE 1/1"], True),
    (["FADE"] * 6, False),
    (["ENEMY", "WAVE 1/1", "ENEMY", "WAVE 1/1"], True),
    (["ENEMY"] * 6, False),
    (["WAVE 1/1"] + ["ENEMY"] * 5, False),
    (["WAVE 1/1", "WAVE 2/2", "WAVE 1/1"], False),
    (["WAVE 1/1", "changed", "WAVE 1/1"], False),
])
def test_enemy_counter_is_never_used_as_evidence_of_a_wave(monkeypatch, tmp_path, labels, valid):
    _checkpoint(tmp_path, outcome="stuck_battle_timeout")
    info = recovery.checkpoint(tmp_path, "farm_hard", 1, "value")
    screen = _live("battle", "TURN", "胜率")
    captures = iter(labels)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 90)
    monkeypatch.setattr(recovery.time, "sleep", lambda _: None)
    monkeypatch.setattr(recovery, "inspect_screen", lambda save_path, **kw: (dict(screen, saved_path=str(save_path)), 0))

    def hud(_):
        label = next(captures)
        return ("ENEMY", 30) if label == "changed" else (label, 31)

    monkeypatch.setattr(recovery, "_battle_hud", hud)
    assert recovery.verify_surviving_battle(info, screen, tmp_path, ":2") is valid
    assert info.get("verified_hud") == (["WAVE 1/1", 31] if valid else None)


@pytest.mark.parametrize("fault", [
    None, "game", "receipt", "subsequent", "later", "history", "price", "stop", "pack", "balance",
    "second", "reconnecting", "other_runner", "modal", "intervening", "landing",
])
def test_timed_out_shop_requires_unchanged_special_shelf_and_never_credits_heal(tmp_path, monkeypatch, fault):
    import os

    from scripts.ops.mirror_decisions import compact_decisions

    source = tmp_path / "loop" / "run_20261215_213601"
    target = source.parent / "run_20261215_235557"
    source.mkdir(parents=True)
    target.mkdir()
    if fault == "intervening":
        (source.parent / "run_20261215_235556").mkdir()
    pack = "明后贯穿而来之楔"
    visit = dict(entry=2655, exit=None, returned=False, unconfirmed=1,
                 unconfirmed_actions=[dict(kind="party_heal", before=2331, after=None)],
                 debits=[dict(kind="skill_replacement", before=2655, cost=84, after=2571),
                         dict(kind="skill_replacement", before=2571, cost=240, after=2331)])
    extra = dict(entry=2331, exit=None, returned=False, unconfirmed=0, debits=[])
    if fault == "receipt":
        visit["unconfirmed_actions"][0]["kind"] = "purchase"
    if fault == "price":
        visit["debits"][0]["cost"] -= 1
    if fault == "subsequent":
        extra["entry"] -= 100
    row = dict(floor=8, packs=[dict(refresh=False, candidate=pack)], pack_exit=dict(title=pack, left_screen=True),
               routes=[dict(direction="M", path=["shop"], enter_clicked=True)], shops=[visit, extra])
    write_json(source / "floor_decisions.json", dict(version=1, run=source.name, floors=[row]))
    outcome = "stuck_stale_heartbeat"
    _checkpoint(source, mode="endless_15f", outcome=outcome, modules_after=None, entry_starlight=1221,
                interrupted_at=1000, max_floor=8, stalled_scene="shop", floor_decisions=compact_decisions(source))
    beat = dict(scene="shop", floor=8, progress_seq=50, started_at=100,
                last_progress_at=500, modules_before=87, detail="buy_gifts pass 1")
    write_json(source / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", {} if fault == "later" else beat)
    path = source / "stuck_watchdog.png"
    path.touch()
    os.utime(path, (1001, 1001))
    write_json(source / "handoff_packet.json", dict(mode="endless_15f", outcome=outcome, timestamp=1000,
               max_floor=8, last_progress=dict(beat, is_stale=True), forensic_image_path=str(path)))
    monkeypatch.setattr(recovery, "current_game_start", lambda: 101 if fault == "game" else 50)
    old, first, second = _sold_shelf(), _sold_shelf(), _sold_shelf()
    for shelf in (old, first, second):
        shelf["ocr_items"][-2]["cx"] = 1249
    old["source"] = "offline_image"
    old["ocr_items"].append(dict(text="CONNECTING", cx=2250, cy=140))
    if fault == "history":
        old["ocr_items"][-1]["text"] = "购买"
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (old, 0))
    if fault in ("game", "receipt", "subsequent", "history", "price", "later"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(source, "endless_15f", 2, "full_3")
        return
    info = recovery.checkpoint(source, "endless_15f", 2, "full_3")
    assert info["skip_skill_floor"] == 8 and "paid_shop_balance" not in info
    menu, dialog = _infinity_screen(), _infinity_screen(dialog=True)
    for frame in (menu, dialog):
        frame["ocr_items"][3]["text"] = "1221"
        frame["ocr_items"][4]["text"] = "黎" + pack + "[INFINITY]"
    if fault == "pack":
        dialog["ocr_items"][4]["text"] = pack + "[INFINITY]"
    if fault == "balance":
        first["ocr_items"][-3]["text"] = "2231"
    if fault == "second":
        second["ocr_items"][-2]["cx"] = 1558
    if fault == "reconnecting":
        second["ocr_items"].append(old["ocr_items"][-1])
    if fault == "other_runner":
        second["processes"]["ops_runners"].append(456)
    if fault == "modal":
        second["ocr_items"].append(dict(text="确认", cx=1430, cy=1000))
    if fault == "landing":
        first = _live("battle", "WAVE") | {"wave_hint": 1}
    frames = iter([_live("lobby"), menu, dialog, first, second])
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (next(frames), 0))
    from PIL import Image
    for name in ("lobby_before.png", "recover_lobby.png"):
        Image.new("RGB", (2, 2)).save(target / name)
    clicks = []
    auto = SimpleNamespace(take_screenshot=lambda: True, find_element=lambda *a, **kw: True,
                           click_element=lambda t, **kw: clicks.append(t) or True,
                           sleep=lambda n: None, mouse_click=lambda *xy: clicks.append(xy), mouse_to_blank=lambda: None)
    def enter():
        values = iter([87, 86 if fault == "stop" else 87])
        recovery.enter_save(auto, info, target, ":2", read_resources=lambda image: (next(values),))
    if fault:
        with pytest.raises(recovery.RecoveryDenied):
            enter()
        assert "confirmed_at" not in read_json(target / "recovery.json")
        assert "paid_shop_balance" not in info
    else:
        enter()
        assert info["resumed_scene"] == "shop" and info["paid_shop_balance"] == 2331
        assert info["heal_unconfirmed"] and info["landing_modules"] == 87
    assert clicks == ["mirror/road_to_mir/enter_assets.png", (1281, 796)][:len(clicks)]


@pytest.mark.parametrize("change", [None, "coins", "title", "floor", "low", "team", "modal", "slot", "other",
                                    "restarted", "menu", "missing", "prior", "lobby", "moved", "new_run",
                                    "recheck", "partial", "different", "twice", "clipped", "crop_wrong",
                                    "crop_weak", "ambiguous_crop", "recorded_crop", "recorded_moved"])
def test_shop_map_reentry_rechecks_menu_and_each_portrait(tmp_path, monkeypatch, change):
    from PIL import Image, ImageDraw

    source, prior, target = (tmp_path / f"run_20261215_22000{i}" for i in (1, 2, 3))
    for path in (source, prior, target):
        path.mkdir()
    info = dict(source=source.name, mode="endless_15f", floor=8, team=2, confirmed_pack="20区的奇迹复刻",
                entry_starlight=500, timeout_shop_slots=[0, 2], skill_balance=1508, modules_before=87,
                last_progress_at=400, started_at=200, interrupted_at=1000, heal_unconfirmed=True)
    frames = {"menu": _infinity_screen(), "dialog": _infinity_screen(dialog=True)}
    if change == "menu":
        frames["menu"]["ocr_items"][4]["text"] = "其他[INFINITY]"
    for name in ("recover_menu", "recover_dialog", "lobby_before", "recover_lobby"):
        Image.new("RGB", (2, 2)).save(prior / f"{name}.png")
    when = recovery.time.time()
    write_json(prior / "recovery.json", dict(info, menu_verified_at=when, continue_position=[1281, 796],
               landing_modules=88 if change == "lobby" else 87, infinity_menu=True))
    write_json(prior / "cycle_summary.json", dict(mode="endless_15f", team=1 if change == "team" else 2,
               outcome="recovery_denied", error_detail="继续后未确认原局落点"))
    if change == "new_run":
        (prior / "last_progress.json").touch()
    if change in ("recheck", "partial", "different", "twice", "recorded_crop", "recorded_moved"):
        rejection = dict(mode="endless_15f", team=2, outcome="recovery_denied",
                         error_detail="商店续局的主题或地图资源不符" if change != "different" else "其他错误")
        write_json(target / "cycle_summary.json", rejection)
        if change == "partial":
            (target / "recover_map.png").touch()
        target = tmp_path / "run_20261215_220004"
        target.mkdir()
        if change in ("twice", "recorded_crop", "recorded_moved"):
            write_json(target / "cycle_summary.json", rejection)
            if change != "twice":
                Image.new("RGB", (2560, 1440)).save(target / "recover_initial.png")
            target = tmp_path / "run_20261215_220005"
            target.mkdir()
    image = Image.new("RGB", (2560, 1440))
    ImageDraw.Draw(image).rectangle((0, 1290, 2559, 1330), fill="white")
    if change != "missing":
        image.save(prior / "recover_after.png")
    if change == "slot":
        ImageDraw.Draw(image).rectangle((850, 1270, 894, 1360), fill="red")

    def board():
        result = _live("mirror_map") | dict(floor_hint=8, display=":2")
        result["ocr_items"] = [dict(text=t, cx=x, cy=y, score=.98) for t, x, y in (
            ("正在探索第8层", 282, 210), ("20区的奇迹复刻", 214, 269), ("397", 2078, 94), ("1320", 2242, 93))]
        return result

    frames["after"] = board()
    live = board()
    if change in ("clipped", "crop_wrong", "crop_weak", "ambiguous_crop", "recorded_crop", "recorded_moved"):
        from scripts.ops import inspect_screen as inspect_mod
        clipped = board()
        clipped["ocr_items"][1]["text"] = "20区的奇迹复"
        if change.startswith("recorded"):
            frames["initial"] = clipped
            if change == "recorded_moved":
                clipped["ocr_items"][-1]["text"] = "1200"
        else:
            live = clipped
            live["saved_path"] = str(target / "recover_initial.png")
            image.save(live["saved_path"])
        def read_title(patch, **kw):
            assert patch.size == (820, 136)
            return [dict(text="其他" if change == "crop_wrong" else "20区的奇迹复刻",
                         score=.6 if change == "crop_weak" else .98)] * (2 if change == "ambiguous_crop" else 1)
        monkeypatch.setattr(inspect_mod, "_run_ocr_on_image", read_title)
    if change == "coins":
        live["ocr_items"][-1]["text"] = "2500"
    if change == "title":
        live["ocr_items"][1]["text"] = "地狱鸡"
    if change == "low":
        live["ocr_items"][0]["score"] = .71
    if change == "floor":
        live["floor_hint"] = 6
    if change == "prior":
        frames["after"]["ocr_items"][-1]["text"] = "1255"

    def inspect(**kwargs):
        if "image_path" in kwargs:
            return frames[kwargs["image_path"].stem.split("_")[-1]] | {"source": "offline_image"}, 0
        image.save(kwargs["save_path"])
        second = board() | dict(saved_path=str(kwargs["save_path"]))
        if change == "other":
            second["processes"]["ops_runners"].append(200)
        if change == "modal":
            second["ocr_items"].append(dict(text="确认", cx=1000, cy=700))
        if change == "moved":
            second["ocr_items"][-1]["text"] = "1200"
        return second, 0

    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 299 if change == "restarted" else 100)
    def verify():
        recovery.verify_in_place_shop_map(source, target, info, live, ":2", read_resources=lambda image: (87,))
    if change not in (None, "recheck", "clipped", "recorded_crop"):
        with pytest.raises(recovery.RecoveryDenied):
            verify()
        assert not (target / "recovery.json").exists()
    else:
        verify()
        assert info["map_coins"] == 1320 and info["map_starlight"] == 397
        assert info["resumed_scene"] == "mirror_map" and info["heal_unconfirmed"]
        assert "paid_shop_balance" not in info and read_json(target / "recovery.json") == info


def _stale_check_fixture(tmp_path):
    _checkpoint(tmp_path, mode="endless_15f", outcome="stuck_stale_heartbeat",
                modules_after=None, entry_starlight=1233, interrupted_at=1000)
    beat = dict(scene="event", floor=5, progress_seq=41, started_at=100,
                last_progress_at=500, modules_before=87)
    write_json(tmp_path / "last_progress.json", beat)
    write_json(tmp_path / "handoff_packet.json",
               dict(mode="endless_15f", outcome="stuck_stale_heartbeat", timestamp=1000,
                    max_floor=5, last_progress=dict(beat, is_stale=True)))


@pytest.mark.parametrize("change", ["scene", "timer", "wave", "floor", "module", "retries", "new_game", "missing"])
def test_watchdog_recovery_only_accepts_the_same_event(monkeypatch, tmp_path, change):
    _stale_check_fixture(tmp_path)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 101 if change == "new_game" else 50)
    path = tmp_path / "handoff_packet.json"
    pkt = read_json(path)
    if change == "scene":
        pkt["last_progress"]["scene"] = "shop"
    if change == "timer":
        pkt["timestamp"] = 950
    if change == "wave":
        pkt["last_progress"]["progress_seq"] = 39
    if change == "floor":
        pkt["max_floor"] = 3
    if change == "module":
        pkt["last_progress"]["modules_before"] = 99
    if change == "retries":
        summary = tmp_path / "cycle_summary.json"
        write_json(summary, dict(read_json(summary), recovery={"floor": 5, "attempt": 2}))
    write_json(path, {} if change == "missing" else pkt)
    with pytest.raises(recovery.RecoveryDenied):
        recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")


@pytest.mark.parametrize("issue", ["ok", "mark", "moved", "defeat", "older", "another", "repeated",
                                   "gift", "no_capture", "active", "other_game", "balance", "bad_packet"])
def test_only_verified_sapling_stalls_can_reenter_once(tmp_path, monkeypatch, issue):
    import os

    import cv2
    import numpy as np

    from module.expert import extreme_battle as eb

    shot = tmp_path / "stuck_oscillation_f15_490.jpg"
    cv2.imwrite(str(shot), np.zeros((8, 8, 3), np.uint8))
    os.utime(shot, (490, 490) if issue != "older" else (50, 50))
    monkeypatch.setattr(recovery, "current_game_start", lambda: 230 if issue == "other_game" else 40)
    monkeypatch.setattr(recovery, "_selected_pack", lambda *args: None if issue == "gift" else "嘉年华")
    monkeypatch.setattr(eb, "disabled_sapling_cancel", lambda f: None if issue == "active" else (1461, 1052))
    first = dict(floor=15, stalled=True, last_wave_turn=[1, 3, 1], deadline_reached=False,
                 verified_advances=0, battle_restarts=0)
    last = dict(first, last_wave_turn=None)
    if issue == "mark":
        first["last_wave_turn"] = [1, 3, 2]
    if issue == "moved":
        last["verified_advances"] = 1
    s = dict(mode="endless_15f", team=2, starlight_preset="full_3", outcome="stuck_repeated_battle",
             telemetry=dict(defeats=int(issue == "defeat"), hopeless_aborts=0), max_floor=15, modules_before=109,
             entry_starlight=1233, battle_events=[first, last], recovery=dict(floor=15 if issue == "repeated" else 13))
    h = dict(scene="extreme_battle", started_at=110, last_progress_at=320, floor=15,
             progress_seq=68, modules_before=107 if issue == "balance" else 109)
    packet = dict(outcome=s["outcome"], max_floor=15, timestamp=500, last_progress=dict(h),
                  forensic_image_path=str(shot))
    if issue == "no_capture":
        shot.unlink()
    if issue == "another":
        packet["forensic_image_path"] = str(tmp_path.parent / shot.name)
    if issue == "bad_packet":
        packet["last_progress"]["progress_seq"] = 60
    write_json(tmp_path / "handoff_packet.json", packet)
    write_json(tmp_path / "cycle_summary.json", s)
    write_json(tmp_path / "last_progress.json", h)
    if issue == "ok":
        info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
        assert info["sapling_stop"] and info["last_wave_turn"] == [1, 3, 1] and info["attempt"] == 1
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")


@pytest.mark.parametrize("issue", [
    "ok", "missing", "fresh", "wrong_pack", "turn", "hp", "packet", "progress", "earlier", "defeat", "repeat",
])
def test_crab_stall_must_match_both_saved_targeting_frames(tmp_path, monkeypatch, issue):
    import os

    import cv2
    import numpy as np

    shots = [tmp_path / f"stuck_oscillation_f11_{t}.jpg" for t in (300, 490)]
    for path, t in zip(shots, [300, 490]):
        cv2.imwrite(str(path), np.zeros((8, 8, 3), np.uint8))
        os.utime(path, (t, t))
    if issue == "missing":
        shots[0].unlink()
    monkeypatch.setattr(recovery, "current_game_start", lambda: 150 if issue == "fresh" else 50)
    monkeypatch.setattr(recovery, "_selected_pack", lambda *a: None if issue == "wrong_pack" else "去海边激蟹")
    results = iter([(9, 2670), (8 if issue == "turn" else 9, 2700 if issue == "hp" else 2670)])
    monkeypatch.setattr(recovery, "_crab_board", lambda f, targeting: next(results) if targeting else None)
    first = dict(floor=11, stalled=True, last_wave_turn=[1, 1, 10 if issue == "earlier" else 3],
                 battle_restarts=0, deadline_reached=False)
    second = dict(first, verified_advances=0, progress_updates=int(issue == "progress"), last_wave_turn=None)
    s = dict(mode="endless_15f", team=2, starlight_preset="full_3", outcome="stuck_repeated_battle",
             telemetry=dict(defeats=int(issue == "defeat"), hopeless_aborts=0), max_floor=11, modules_before=100,
             entry_starlight=1221, battle_events=[first, dict(second, recent_wave_turns=[])],
             recovery=dict(floor=11 if issue == "repeat" else 10))
    h = dict(scene="extreme_battle", started_at=110, last_progress_at=320, floor=11, progress_seq=316,
             modules_before=100)
    packet = dict(outcome=s["outcome"], max_floor=11, timestamp=500, last_progress=dict(h),
                  forensic_image_path=str(shots[1]), last_battle={} if issue == "packet" else second)
    write_json(tmp_path / "handoff_packet.json", packet)
    write_json(tmp_path / "cycle_summary.json", s)
    write_json(tmp_path / "last_progress.json", h)
    if issue == "ok":
        info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
        assert info["last_wave_turn"] == [1, 1, 9] and info["crab_hp"] == 2670 and info["crab_stop"]
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")


@pytest.mark.parametrize("issue", [
    "ok", "one", "hp", "turn", "wave", "modal", "new_game", "other", "attempt", "missing_button",
])
def test_solo_crab_reentry_requires_two_live_same_turn_boards(monkeypatch, tmp_path, issue):
    import cv2

    source, target = tmp_path / "run_20261215_095846", tmp_path / "run_20261215_133126"
    source.mkdir()
    target.mkdir()
    if issue == "other":
        (tmp_path / "run_20261215_121212").mkdir()
    info = dict(source=source.name, started_at=110, floor=11, crab_stop=True, crab_hp=2670,
                attempt=2 if issue == "attempt" else 1, confirmed_pack="去海边激蟹", last_wave_turn=[1, 1, 9])
    readings = iter([None, (9, 2670), {"turn": (10, 2670), "hp": (9, 1836), "one": None}.get(issue, (9, 2670))])
    starts = iter([50, 120 if issue == "new_game" else 50])
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))
    monkeypatch.setattr(recovery, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(cv2, "imread", lambda _: object())
    monkeypatch.setattr(recovery, "_crab_board", lambda f, targeting: next(readings, None) if not targeting else None)

    def capture(*, save_path, **kwargs):
        return dict(source="live_display", display_alive=True, scene="battle", saved_path=str(save_path),
                    danger_flags=["unknown"] if issue == "modal" else [], processes=dict(ops_runners=[], limbus=[1]),
                    ocr_items=[dict(text="胜率"), dict(text="?" if issue == "missing_button" else "伤害")],
                    wave_hint="WAVE 1/3" if issue == "wave" else None), 0

    monkeypatch.setattr(recovery, "inspect_screen", capture)
    if issue == "modal":
        with pytest.raises(recovery.RecoveryDenied):
            recovery.verify_crab_board(source, target, info, ":2")
    else:
        assert recovery.verify_crab_board(source, target, info, ":2") == (issue == "ok")


@pytest.mark.parametrize("issue", ["ok", "shift", "modal", "runner", "game", "wrong", "weak", "missing"])
def test_pending_sapling_needs_two_live_readings(monkeypatch, issue):
    screen = _live("unknown")
    screen.update(floor_hint=None, ocr_items=[dict(text=t, cx=x, cy=y, score=.92) for t, x, y in [
        ("选择光之树苗能力", 1280, 274), ("MOROSITAS", 1341, 464), ("×取消", 1439, 1054), ("发动", 1922, 1053)]])
    new = dict(screen, ocr_items=[dict(i) for i in screen["ocr_items"]])
    if issue == "shift":
        new["ocr_items"][2]["cy"] -= 300
    if issue == "weak":
        new["ocr_items"][0]["score"] = .5
    if issue == "wrong":
        new["ocr_items"][1]["text"] = "IRA"
    if issue == "missing":
        new["ocr_items"].pop()
    if issue == "modal":
        new["ocr_items"].append(dict(text="购买", cx=0, cy=0))
    if issue == "runner":
        new["processes"] = dict(screen["processes"], ops_runners=[1])
    starts = iter([50, 90 if issue == "game" else 50])
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (new, 0))
    info = dict(sapling_stop=True, floor=15, started_at=100)
    if issue in ("runner", "modal"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery.pending_sapling_ready(info, ":2", initial=screen)
    else:
        assert recovery.pending_sapling_ready(info, ":2", initial=screen) == (issue == "ok")


@pytest.mark.parametrize("case", ["ok", "closed", "stale", "new_game", "prior_started", "wrong_team",
                                  "unknown", "wave", "turn", "missing", "bad_roster", "other_job",
                                  "linked", "aiming", "wrong_turn", "no_start"])
def test_sapling_board_verifies_both_turns_and_adjacent_rejected_landing(tmp_path, monkeypatch, case):
    import cv2
    import numpy as np

    from module.expert import extreme_battle as eb

    source, prior, target = (tmp_path / f"run_20261215_{suffix}" for suffix in ("002000", "003445", "004030"))
    source.mkdir()
    target.mkdir()
    info = dict(started_at=110, interrupted_at=250, mode="endless_15f", team=2, sapling_stop=True,
                last_wave_turn=[1, 3, 1], source=source.name)
    frames = []
    img = np.zeros((90, 160, 3), np.uint8)
    aim = case in ("linked", "aiming", "wrong_turn", "no_start")
    if aim:
        info.update(aim_stop=True, sapling_stop=False, last_wave_turn=[1, 3, 14])
    if case != "ok" and not aim:
        write_json(prior / "cycle_summary.json", dict(outcome="recovery_denied", mode=info["mode"],
                                                      team=1 if case == "wrong_team" else 2,
                                                      error_detail="关闭光之树苗后未核实同一战斗"))
        cv2.imwrite(str(prior / "recover_battle_1.png"), img)
    if case == "stale":
        info["interrupted_at"] = (prior / "recover_battle_1.png").stat().st_mtime + 1
    if case == "prior_started":
        (prior / "last_progress.json").touch()
    if case == "other_job":
        (tmp_path / "run_20261215_003500").mkdir()

    def inspect(*, save_path, **kw):
        frames.append(save_path)
        cv2.imwrite(str(save_path), img + (100 if case == "bad_roster" else 0))
        return _live("unknown" if case == "unknown" else "battle",
                     "胜率", "伤害", "" if case == "no_start" else "START") | dict(
            floor_hint=None, saved_path=str(save_path)), 0

    def hud(*args):
        if len(frames) == 1 or case == "missing":
            return "", ""
        if aim:
            return "1/3", "15" if case == "wrong_turn" else "14"
        return ("2/3" if case == "wave" else "1/3", "2" if case == "turn" else "1")

    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    monkeypatch.setattr(recovery.time, "sleep", lambda _: None)
    monkeypatch.setattr(eb, "_read_wave_turn", hud)
    monkeypatch.setattr(eb, "count_fielded_portraits", lambda _: 5 if aim else 7)
    monkeypatch.setattr(eb, "_lowered_controls", lambda *a: case == "aiming")
    starts = iter([80, 200 if case == "new_game" else 80])
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))
    ok = recovery.verify_sapling_board(source, target, info, ":2", already_closed=case != "ok" and not aim)
    assert ok == (case in ("ok", "closed", "linked"))
    if ok:
        assert len(frames) == 3


@pytest.mark.parametrize("change", ["same", "selection", "floor", "receipt", "history", "later", "missing", "balance"])
def test_second_event_recovery_needs_adjacent_confirmed_pack(tmp_path, monkeypatch, change):
    from scripts.ops.mirror_decisions import DecisionLedger

    source = tmp_path / "run_20261215_135127"
    resumed = tmp_path / "run_20261215_141852"
    monkeypatch.setattr(recovery, "current_game_start", lambda: 50)
    _stale_check_fixture(source)
    for file, key in [("last_progress.json", "floor"), ("cycle_summary.json", "max_floor"),
                      ("handoff_packet.json", "max_floor")]:
        row = read_json(source / file)
        row[key] = 2
        if file == "handoff_packet.json":
            row["last_progress"]["floor"] = 2
        write_json(source / file, row)
    book = DecisionLedger(source)
    book.record(2, "pack", candidate="地狱鸡", refresh=False)
    book.record(2, "pack_exit", title="地狱鸡", left_screen=True)
    info = recovery.checkpoint(source, "endless_15f", 2, "full_3")
    info.update(confirmed_at=1005, resumed_scene="event")
    receipt = dict(info)
    if change == "receipt":
        receipt["confirmed_pack"] = "湖"
    if change == "floor":
        receipt["floor"] = info["floor"] = 3
    if change != "missing":
        write_json(resumed / "recovery.json", receipt)
    if change == "selection":
        book.record(2, "pack_exit", title="湖", left_screen=True)
    write_json(resumed / "floor_decisions.json", {"floors": [{}] if change == "history" else []})
    if change == "later":
        (tmp_path / "run_20261215_140501").mkdir()
    summary = dict(advisor_source=source.name, modules_before=84 if change == "balance" else 87, entry_starlight=1233)
    pack = recovery._resumed_event_pack(resumed, summary, {"started_at": 1007}, info)
    assert pack == ("地狱鸡" if change == "same" else None)


@pytest.mark.parametrize("case", ["ok", "blink", "different", "paused", "busy", "frozen", "lost", "replacement", "modal"])
def test_stopped_dance_requires_the_saved_pack_and_two_idle_frames(monkeypatch, tmp_path, case):
    from PIL import Image

    from tasks.event import event_handling

    _stale_check_fixture(tmp_path)
    for file, key in [("last_progress.json", "floor"), ("cycle_summary.json", "max_floor"),
                      ("handoff_packet.json", "max_floor")]:
        row = read_json(tmp_path / file)
        row[key] = 2
        if file == "handoff_packet.json":
            row["last_progress"]["floor"] = 2
        write_json(tmp_path / file, row)
    monkeypatch.setattr(recovery, "_selected_pack", lambda *_: "湖" if case == "different" else "地狱鸡")
    monkeypatch.setattr(recovery, "current_game_start", lambda: 51)
    info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
    first = _live("unknown") | dict(display=":2", floor_hint=None, ocr_items=[])
    if case == "blink":
        first["ocr_items"] = [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in [
            ("00:00:36:30", 266, 274), ("REC", 1209, 274), ("SKIP", 2271, 1297),
            (event_handling.NEEDLE_LINES[0], 485, 696), (event_handling.NEEDLE_LINES[1], 518, 742)]]
        assert recovery._moving_intro(first) == ("".join(event_handling.NEEDLE_LINES), 3630)
    if case == "paused":
        first["scene"] = "pause_dialog"
    seen = []

    def capture(*, save_path, **kwargs):
        seen.append(save_path)
        data = dict(first, saved_path=str(save_path), ocr_items=[dict(text="SKIP", cx=2271, cy=1297)])
        if len(seen) == 2:
            if case == "busy":
                data["processes"] = dict(limbus=[dict(pid=100)], ops_runners=[dict(pid=200)])
            if case == "modal":
                data["danger_flags"] = ["has_abandon_button"]
            if case == "replacement":
                monkeypatch.setattr(recovery, "current_game_start", lambda: 200)
        if case != "lost":
            Image.new("L", (1280, 720)).save(save_path)
        return data, 0

    monkeypatch.setattr(recovery, "inspect_screen", capture)
    monkeypatch.setattr(event_handling, "check_question", lambda _: (
        "".join(event_handling.NEEDLE_LINES) if case == "blink" else "鸡群的舞会",
        "narration", 700 if case == "frozen" else 700 + len(seen)))
    if case in ("modal", "busy"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery.pending_event_ready(info, ":2", initial=first)
    else:
        assert recovery.pending_event_ready(info, ":2", initial=first) is (case in {"ok", "blink"})
    if case in ("different", "paused"):
        assert not seen


@pytest.mark.parametrize("change", ["ok", "other", "no_label", "shift", "weak", "menu", "changed", "modal"])
def test_pending_event_needs_two_matching_fresh_panels(monkeypatch, tmp_path, change):
    _stale_check_fixture(tmp_path)
    starts = iter([50, 50, 95 if change == "changed" else 50])
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))
    info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
    assert info["event_stop"] and info["attempt"] == 1 and info["modules_before"] == 87
    screen = _live("event_choice")
    screen["ocr_items"] = [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in [
        ("应该让谁去呢？", 1873, 388), ("选择一位罪人来进行判定：", 1932, 637),
        ("预计数值", 2133, 753), ("SKIP", 2270, 1297),
    ]]
    second = dict(screen, ocr_items=[dict(item) for item in screen["ocr_items"]])
    if change == "other":
        second["ocr_items"][0]["text"] = "让谁去交谈？"
    if change == "no_label":
        second["ocr_items"].pop()
    if change == "shift":
        second["ocr_items"][1]["cx"] = 900
    if change == "weak":
        second["ocr_items"][2]["score"] = .72
    if change == "menu":
        second["scene"] = "mirror_map"
    if change == "modal":
        second["ocr_items"].append(dict(text="确认", cx=850, cy=460, score=1))
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (second, 0))
    if change == "modal":
        with pytest.raises(recovery.RecoveryDenied):
            recovery.pending_event_ready(info, ":2", initial=screen)
    else:
        assert recovery.pending_event_ready(info, ":2", initial=screen) == (change == "ok")


@pytest.mark.parametrize("change", ["ok", "frozen", "jump", "back", "text", "other", "menu", "skip",
                                    "weak", "button", "wave", "partial", "old", "process"])
def test_event_watchdog_can_rejoin_only_a_live_unobstructed_narration(monkeypatch, tmp_path, change):
    _stale_check_fixture(tmp_path)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 30)
    info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
    first = _live("unknown") | {"floor_hint": None}
    first["ocr_items"] = [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in [
        (".G.OIGIF", 149, 103), ("00:00:14:09", 261, 273), ("REC", 1198, 273),
        ("骑士伸出手来，在她冰冷的触摸之下，难以忍受的悲伤如潮水般涌", 648, 695),
        ("来。", 180, 744), ("SKIP", 2271, 1296), ("CUSTOM LANGUAGE", 2468, 1421),
    ]]
    second = dict(first, ocr_items=[dict(item) for item in first["ocr_items"]])
    items = second["ocr_items"]
    items[1]["text"] = {"frozen": "00:00:14:09", "back": "00:00:14:08",
                        "jump": "00:00:18:20"}.get(change, "00:00:14:23")
    if change == "text":
        items[4]["text"] = "去。"
    if change == "other":
        items.append(dict(text="待选项", cx=1660, cy=600, score=.97))
    if change == "menu":
        second["scene"] = "pause_dialog"
    if change == "skip":
        items.pop(5)
    if change == "weak":
        items[2]["score"] = .7
    if change == "button":
        items[5]["cx"] = 1550
    if change == "wave":
        second["wave_hint"] = "WAVE 1/2"
    if change == "partial":
        items[4]["text"] = "来"
    if change == "old":
        second["source"] = "offline_image"
    if change == "process":
        second["processes"] = {"limbus": [{"pid": 123}], "ops_runners": [{"pid": 777}]}
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (second, 0))
    if change in ("old", "process"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery.pending_event_ready(info, ":2", initial=first)
    else:
        assert recovery.pending_event_ready(info, ":2", initial=first) is (change == "ok")


@pytest.mark.parametrize("mansion", [True, False])
@pytest.mark.parametrize("change", ["ok", "replaced", "moved", "unknown", "still", "weak", "choice", "question"])
def test_moving_preselection_requires_matching_question_and_affinity(monkeypatch, tmp_path, change, mansion):
    _stale_check_fixture(tmp_path)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 30)
    info = recovery.checkpoint(tmp_path, "endless_15f", 2, "full_3")
    first = _live("unknown") | dict(floor_hint=None)
    first["ocr_items"] = [dict(text=t, cx=x, cy=y, score=score) for t, x, y, score in [
        ("00:00:07:08", 272, 284, .98), ("REC", 1220, 282, .99),
        ("必嫉妒/暴食有利", 1885, 298, .88), ("应该让谁去呢？", 1873, 390, .99), ("SKIP", 2271, 1295, .99),
    ]]
    if mansion:
        first["ocr_items"][2].update(text="馨必色欲/暴食有利", score=.8198)
        first["ocr_items"][3]["text"] = "应该让谁完成？"
        other = [dict(i) for i in first["ocr_items"]]
        other[3]["text"] = "应该让谁去呢？"
        assert recovery._moving_intro(dict(first, ocr_items=other)) is None
    items = [dict(item) for item in first["ocr_items"]]
    if change != "still":
        items[0]["text"] = "00:00:07:25"
    if change == "replaced":
        items[2]["text"] = "暴怒/暴食有利"
    if change == "moved":
        items[2]["cy"] += 100
    if change == "unknown":
        items[2]["text"] = "未读清/暴食有利"
    if change == "weak":
        items[2]["score"] = .78
    if change == "choice":
        items.append(dict(text="预计数值", cx=2133, cy=753, score=.99))
    if change == "question":
        items[3]["text"] = "怎么处理？"
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (dict(first, ocr_items=items), 0))
    assert recovery.pending_event_ready(info, ":2", initial=first) == (change == "ok")


def test_legacy_event_watchdog_does_not_report_a_battle_timeout():
    from scripts.ops.mirror_report import analyze

    report = analyze(dict(outcome="stuck_stale_heartbeat", max_floor=5,
                          error_detail="stale_heartbeat: scene=event stale_sec=492.38 >= threshold=480.0",
                          elapsed_sec=492.38, battle_total_time=362.72), [])
    assert report["battle_percent"] is None
    assert any("事件超时" in note for note in report["review"])
    assert not any("选牌" in note for note in report["review"])


def test_reload_after_loss_respects_pause_and_never_relaunches_existing_game(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "coordinator.json")
    write_json(loop.STATE_PATH, {"phase": "PAUSED"})
    stamp = loop.STATE_PATH.stat().st_mtime_ns
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([], []))
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: True)
    monkeypatch.setattr(loop.wd, "relaunch_game", lambda: calls.append("login") or True)
    monkeypatch.setattr(farm.managed_display, "free_display", lambda: ":3")
    assert not farm.recover_game_if_lost(stamp - 1)
    assert farm.recover_game_if_lost(stamp)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([], [900]))
    assert farm.recover_game_if_lost(stamp)
    assert calls == ["login"]


@pytest.mark.parametrize("case", [
    "battle", "skill", "busy", "changed", "other_controller", "foreign", "multiple", "no_game", "wrong_team",
    "daily", "ordinary_timeout",
])
def test_reviewed_live_recovery_does_not_consume_an_extra_timer_tick(tmp_path, monkeypatch, case):
    source = tmp_path / "run_1"
    if case == "skill":
        _full_refusal(source)
    elif case == "daily":
        write_json(source / "cycle_summary.json", dict(mode="endless_15f", outcome="daily_pending"))
    else:
        _checkpoint(source, mode="endless_15f", team=1 if case == "wrong_team" else 2,
                    outcome="timeout" if case == "ordinary_timeout" else "stuck_battle_timeout")
    state = dict(phase="RUNNING", run_dir=str(source))
    saves, launches = [], []
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "load_state", lambda: state)
    monkeypatch.setattr(loop, "save_state", lambda current: saves.append(current.copy()))
    monkeypatch.setattr(loop, "log", lambda *a: None)
    monkeypatch.setattr(loop, "notify_executor", lambda *a: None)
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda games: case != "foreign")
    games = {"no_game": [], "multiple": [888, 889]}.get(case, [888])
    probes = iter([([], games), ([11] if case == "other_controller" else [], [887] if case == "changed" else games)])
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: next(probes))

    def launch(current):
        assert (source / "review-case.json").is_file()
        assert saves[-1]["phase"] == "STARTING" and saves[-1]["recover_from"] == str(source)
        launches.append(current["recover_from"])
        if case == "busy":
            return False
        current.update(phase="RUNNING", run_dir=str(tmp_path / "run_2"))
        current.pop("recover_from")
        loop.save_state(current)
        return True

    monkeypatch.setattr(loop, "_launch_runner", launch)
    assert loop.tick() == 0
    assert launches == ([str(source)] if case in ("battle", "skill", "busy") else [])
    assert saves[-1]["phase"] == ("RUNNING" if case in ("battle", "skill") else
                                  "STALLED" if case == "wrong_team" else "STARTING")


@pytest.mark.parametrize("outcome", ["recovery_denied", "stopped_low_modules"])
def test_current_stop_replaces_stale_analyst_wait(tmp_path, monkeypatch, outcome):
    source = tmp_path / "run"
    write_json(source / "cycle_summary.json", dict(outcome=outcome, mode="endless_15f", error_detail="当前原因"))
    messages = []
    monkeypatch.setattr(loop, "log", lambda *a: None)
    monkeypatch.setattr(loop, "notify_executor", messages.append)
    state = dict(run_dir=str(source), wait_reason="上一局原因")
    assert loop._handle_runner_dead(state, 560) == "STALLED"
    assert state["wait_reason"] == "当前原因"
    assert len(messages) == 1 and "当前原因" in messages[0] and "上一局原因" not in messages[0]


@pytest.mark.parametrize("outcome", ["timeout", "game_lost", "display_lost"])
def test_15f_recovery_can_only_reuse_a_checked_attempt(tmp_path, monkeypatch, outcome):
    run = tmp_path / "run_a"
    _checkpoint(run, mode="endless_15f", outcome=outcome)
    monkeypatch.setattr(loop, "log", lambda *a: None)
    monkeypatch.setattr(loop, "notify_executor", lambda *a: None)
    s = {"run_dir": str(run)}
    assert loop._handle_runner_dead(s, 100) == "STARTING"
    assert s["recover_from"] == str(run)
    assert review.replay_case(read_json(run / "review-case.json"))
    _checkpoint(run, mode="endless_15f", outcome=outcome, team=1)
    assert loop._handle_runner_dead({"run_dir": str(run)}, 200) == "STALLED"
    assert review.replay_case(read_json(run / "review-case.json"))
    assert review.recovery_action({"outcome": "stopped_low_modules"}, None) == "STALLED"


def test_validation_only_counts_continuous_verified_dx11(monkeypatch):
    from scripts.ops import mirror_validation as val

    monkeypatch.setattr(val, "baseline", lambda s: None)
    s = {"started_at": 100, "observed": "Direct3D 11"}
    assert not val.session_windows([s], 100 + val.SOAK_SEC, 103)[0]["soak_passed"]
    assert val.session_windows([s], 103 + val.SOAK_SEC, 103)[0]["soak_passed"]
    assert not val.session_windows([dict(s, crash_at=600)], 104 + val.SOAK_SEC, 103)[0]["soak_passed"]
    assert not val.session_windows([s], 104 + val.SOAK_SEC, None)[0]["soak_passed"]
    assert not val.session_windows([dict(s, observed="Direct3D 12")], 104 + val.SOAK_SEC, 103)[0]["soak_passed"]
    short = [dict(s, ended_at=90000), dict(s, started_at=91000)]
    assert not any(w["soak_passed"] for w in val.session_windows(short, 171000, 91005))


def _settlement_sample(run, *, floor=5, lobby=892):
    import os

    last = dict(seq=11, scene="extreme_battle" if floor == 15 else "battle", floor=floor,
                detail=f"floor {floor}", timestamp=100)
    heartbeat = dict(**last, modules_before=45, progress_seq=11, recent_transitions=[last],
                     started_at=10, last_progress_at=100, last_touch_at=100)
    summary = dict(mode="endless_15f" if floor == 15 else "farm_hard", outcome="completed", team=2,
                   max_floor=floor, modules_before=45, modules_after=40, elapsed_sec=lobby - 8,
                   battle_events=[dict(floor=floor, elapsed_sec=60, stalled=False)],
                   shop_total_time=17, battle_total_time=60)
    write_json(run / "cycle_summary.json", summary)
    write_json(run / "last_progress.json", heartbeat)
    for name, at in [("reward_offer.png", lobby - 15), ("reward_pending_total.png", lobby - 9),
                     ("lobby_after.png", lobby), ("cycle_summary.json", lobby + 1)]:
        path = run / name
        path.touch()
        os.utime(path, (at, at))
    return summary, heartbeat


@pytest.mark.parametrize("floor", [5, 15])
def test_slow_settlement_is_separate_from_battle_and_shop_and_never_credits_a_balance(tmp_path, floor):
    from scripts.ops import mirror_report, mirror_validation

    run = tmp_path / "run"
    summary, _ = _settlement_sample(run, floor=floor)
    if floor == 15:
        (run / "reward_offer.png").unlink()
        (run / "reward_pending_total.png").rename(run / "verified_reward.png")
    expected = dict(battle_return_to_lobby_sec=792, battle_return_to_receipt_sec=783, receipt_to_lobby_sec=9)
    if floor == 5:
        expected.update(battle_return_to_offer_sec=777, offer_to_receipt_sec=6)
    report = mirror_report.review_cycle(run, summary)
    assert report["settlement_timing"] == expected and report["timings"]["battle"] == 60
    assert any("胜利页" in note for note in report["review"])
    assert not any("商店最慢" in note for note in report["review"])
    assert report["stalls"] == 0 and report["resources"]["starlight_after"] is None
    assert mirror_report.review_cycle(run, summary) == report
    group, = mirror_validation.compare(tmp_path, [dict(start=1, end=990, renderer="Direct3D 11")])
    assert group["settlement_timings"] == {"run": expected}
    assert group["net_starlight_per_hour"] is None and group["confirmed_net_starlight"] == []


@pytest.mark.parametrize("issue", [
    "unpaid", "early", "stalled", "turn", "other_floor", "touched", "nonfinite",
    "timeout", "bad_order", "missing_lobby", "broken_clock", "no_battle",
])
def test_post_battle_timing_requires_a_consistent_final_dispatch(tmp_path, issue):
    from scripts.ops.mirror_report import settlement_timing

    summary, beat = _settlement_sample(tmp_path)
    if issue == "unpaid":
        summary["modules_after"] = 45
    elif issue == "early":
        summary["max_floor"] = 4
    elif issue == "stalled":
        summary["battle_events"][0]["stalled"] = True
    elif issue == "turn":
        beat["detail"] = beat["recent_transitions"][-1]["detail"] = "floor 5 turn_submit #5"
    elif issue == "other_floor":
        beat["recent_transitions"][-1]["floor"] = 4
    elif issue == "touched":
        beat["last_touch_at"] += 1
    elif issue == "nonfinite":
        summary["elapsed_sec"] = float("inf")
    elif issue == "timeout":
        summary["outcome"] = "timeout"
    elif issue == "bad_order":
        beat["started_at"] = 101
    elif issue == "missing_lobby":
        (tmp_path / "lobby_after.png").unlink()
    elif issue == "broken_clock":
        summary["elapsed_sec"] = 200
    else:
        summary["battle_events"] = []
    assert settlement_timing(tmp_path, summary, beat) == {}


@pytest.mark.parametrize("condition", ["no_receipt", "duplicate", "reversed", "stale"])
def test_missing_or_conflicting_claim_files_never_invent_a_split(tmp_path, condition):
    import os

    from scripts.ops import mirror_report

    summary, _ = _settlement_sample(tmp_path, lobby=122)
    receipt = tmp_path / "reward_pending_total.png"
    if condition == "no_receipt":
        receipt.unlink()
    elif condition == "duplicate":
        (tmp_path / "verified_reward.png").touch()
    elif condition == "reversed":
        os.utime(tmp_path / "reward_offer.png", (115, 115))
    else:
        os.utime(receipt, (99, 99))
    report = mirror_report.review_cycle(tmp_path, summary)
    expected = {"battle_return_to_lobby_sec": 22}
    if condition == "reversed":
        expected.update(battle_return_to_receipt_sec=13, receipt_to_lobby_sec=9)
    assert report["settlement_timing"] == expected
    assert not any("胜利页" in note for note in report["review"])


def test_same_cohort_excludes_unverified_settlement_and_resume_duration(tmp_path):
    from scripts.ops import mirror_validation as val

    windows = [dict(start=99, end=500, renderer="Direct3D 11")]
    for i, kw in enumerate(
        [{}, dict(recovery={"source": "abc"}), dict(modules_after=87), dict(outcome="running"), dict(outcome="timeout")]
    ):
        path = tmp_path / f"farm_{i}"
        _checkpoint(
            path,
            outcome=kw.get("outcome", "completed"),
            elapsed_sec=30,
            **(dict(starlight_after=610, modules_after=82) | {k: v for k, v in kw.items() if k != "outcome"}),
        )
        path.with_suffix(".log").write_bytes(
            b"[ExtremeBattle F5 T1] cols=7 (wave=1/1 game_turn=1)\n"
            b"[ExtremeBattle F5 T2] cols=7 (wave=1/1 game_turn=?)\n"
        )
    (b,) = val.compare(tmp_path, windows)
    assert b["segments"] == 4 and b["settlements"] == 2 and b["timeouts"] == 1
    assert b["full_clear_sec"] == [30] and b["confirmed_net_starlight"] == [110, 110]
    assert b["resumed_settlements"] == 1 and b["resumed_net_starlight"] == [110]
    assert b["run_sec"] == 120 and b["rate_seconds"] == 90
    assert b["settlements_per_hour"] == 40 and b["net_starlight_per_hour"] == 4400
    assert b["turn_read_pct"] == 50 and b["sampled"] == 8


def _award_items():
    return [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in (
        ("获得奖励", 1281, 503), ("确认", 1311, 944), ("探索完成", 473, 257),
        ("-518", 2177, 658), ("=500", 2026, 975),
    )]


def test_receipt_only_accepts_matching_signed_totals_and_uses_actual_balance():
    from scripts.ops.mirror_report import receipt_balance

    items = _award_items()[:3]
    items.extend([dict(text="+100", cx=2170, cy=650, score=0.99), dict(text="=1100", cx=2010, cy=970, score=0.86)])
    assert receipt_balance(items, (2560, 1440), 1000) == 1100
    assert receipt_balance(items[1:], (2560, 1440), 1000) is None
    assert receipt_balance(items, (2560, 1440), 1010) is None
    assert receipt_balance(items + [items[-1]], (2560, 1440), 1000) is None
    assert receipt_balance(items, (2560, 1440), None) is None
    complete = dict(mode="farm_hard", team=1, outcome="completed", max_floor=5, modules_before=87, modules_after=82)
    assert farm.next_launch(dict(complete, starlight_after=1100, last_map_starlight=1060)) == ("endless_15f", 3)
    assert farm.next_launch(dict(complete, starlight_after=1030, last_map_starlight=1100)) == ("farm_hard", 2)


@pytest.mark.parametrize("change", ["duplicate", "wrong_position", "weak", "cancel", "new_cost", "wrong_balance"])
def test_unknown_or_inconsistent_dialog_is_not_acknowledged(monkeypatch, tmp_path, change):
    from PIL import Image

    from scripts.ops import inspect_screen
    from scripts.ops.mirror_report import capture_receipt

    items = _award_items()
    if change == "duplicate":
        items.append(dict(items[1]))
    elif change == "wrong_position":
        items[1]["cx"] = 2154
    elif change == "weak":
        items[0]["score"] = 0.45
    elif change == "wrong_balance":
        items[-1]["text"] = "=510"
    else:
        items.append(dict(items[1], text="取消" if change == "cancel" else "需要狂气"))
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda *a, **kw: items)
    mirror = SimpleNamespace(entry_starlight=1018)
    assert not capture_receipt(mirror, tmp_path, Image.new("L", (2560, 1440)))
    assert not hasattr(mirror, "confirmed_starlight") and not (tmp_path / "verified_reward.png").exists()


@pytest.mark.parametrize("progress,extra,ok", [
    ("100%", [], True),
    ("85%", [], False),
    ("100%", [dict(text="=540", cx=2026, cy=975, score=.95)], False),
    ("100%", [dict(text="=5?", cx=2026, cy=975, score=.42)], False),
    ("100%", [dict(text="放弃奖励", cx=760, cy=1090, score=.98)], False),
    ("100%", [dict(text="确认", cx=2130, cy=1200, score=.96)], False),
])
def test_completed_receipt_animation_never_invents_a_balance(monkeypatch, tmp_path, progress, extra, ok):
    from PIL import Image

    from scripts.ops import inspect_screen
    from scripts.ops.mirror_report import capture_receipt

    items = _award_items()[:3] + [
        dict(text="总进度", cx=474, cy=974, score=.99),
        dict(text=progress, cx=470, cy=1076, score=.99),
        dict(text="100", cx=2177, cy=658, score=.98),
    ] + extra
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda *a, **kw: items)
    mirror = SimpleNamespace(entry_starlight=500)
    assert capture_receipt(mirror, tmp_path, Image.new("L", (2560, 1440))) is ok
    assert not hasattr(mirror, "confirmed_starlight")
    assert (tmp_path / "reward_pending_total.png").exists() is ok
    assert not (tmp_path / "verified_reward.png").exists()


@pytest.mark.parametrize("entry", [1018, None])
def test_shifted_reward_uses_fresh_receipt_once_before_background_claim(monkeypatch, tmp_path, entry):
    from PIL import Image

    from scripts.ops import inspect_screen
    from scripts.ops.mirror_report import capture_receipt
    from tasks.mirror import mirror

    instance = object.__new__(mirror.Mirror)
    instance.entry_starlight = entry
    instance.observe_receipt = lambda shot: capture_receipt(instance, tmp_path, shot)
    first, fresh = (Image.new("L", (2560, 1440), i) for i in (10, 200))
    calls = []

    def find(path, **kw):
        assert path.endswith("/rewards_acquired_assets.png")
        assert kw["model"] == "normal" and kw["threshold"] >= .90
        if kw.get("take_screenshot"):
            fake.screenshot = fresh
        return (1233, 941)

    def read(shot, **kw):
        assert shot is fresh
        return _award_items()

    fake = SimpleNamespace(take_screenshot=lambda: first, screenshot=first, find_element=find,
                           mouse_action_with_pos=lambda pos, **kw: calls.append(pos) or True)
    monkeypatch.setattr(mirror, "auto", fake)
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", read)
    assert instance.get_reward_in_road()
    with pytest.raises(mirror.cannotOperateGameError, match="重复提交"):
        instance._dismiss_reward_receipt()
    assert calls == [(1233, 941)]
    evidence = tmp_path / "verified_reward.png"
    if entry is None:
        assert not evidence.exists() and not hasattr(instance, "confirmed_starlight")
    else:
        assert instance.confirmed_starlight == 500
        with Image.open(evidence) as saved:
            assert saved.getpixel((1, 1)) == 200


@pytest.mark.parametrize("fresh", [None, (1255, 941), (1233, 941)])
def test_unverified_shifted_receipt_never_clicks_a_background_button(monkeypatch, fresh):
    from tasks.mirror import mirror

    instance = object.__new__(mirror.Mirror)
    instance.observe_receipt = lambda shot: False
    positions = iter([(1233, 941), fresh])
    fake = SimpleNamespace(screenshot=object(), take_screenshot=lambda: object(),
                           find_element=lambda *a, **kw: next(positions))
    monkeypatch.setattr(mirror, "auto", fake)
    with pytest.raises(mirror.cannotOperateGameError):
        instance.get_reward_in_road()
    assert not getattr(instance, "_receipt_submitted", False)


@pytest.mark.parametrize("case", [
    "ok", "second_levelup", "danger_abandon", "danger_cancel", "danger_award", "danger_buy", "shifted",
])
def test_pass_levelup_dismissed_once_after_receipt_and_blocks_repeat_or_danger(monkeypatch, tmp_path, case):
    from PIL import Image

    from scripts.ops import inspect_screen
    from scripts.ops.mirror_report import capture_receipt
    from tasks.mirror import mirror

    instance = object.__new__(mirror.Mirror)
    instance.entry_starlight = 1018
    instance.observe_receipt = lambda shot: capture_receipt(instance, tmp_path, shot)
    first, fresh = (Image.new("L", (2560, 1440), i) for i in (10, 200))
    calls = []
    levelup = [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in (
        ("通行证等级提升", 1279, 503), ("通行证等级", 864, 640),
        ("通行证经验", 1171, 654), ("确认", 1311, 944),
    )]
    extra = {
        "danger_abandon": ("放弃", 760, 1090),
        "danger_cancel": ("取消", 1100, 944),
        "danger_award": ("获得奖励", 1281, 503),
        "danger_buy": ("购买", 1500, 650),
    }.get(case)
    if extra:
        levelup.append(dict(text=extra[0], cx=extra[1], cy=extra[2], score=.95))

    stage = {"n": 0}

    def find(path, **kw):
        assert path.endswith("/rewards_acquired_assets.png")
        if kw.get("take_screenshot"):
            fake.screenshot = fresh
            if case == "shifted" and stage["n"] >= 1:
                return (1245, 941)
        return (1233, 941)

    def read(shot, **kw):
        assert shot is fresh
        return _award_items()

    def run_ocr(frame):
        src = list(levelup) if stage["n"] >= 1 else _award_items()
        return SimpleNamespace(
            boxes=[[[i["cx"] - 10, i["cy"] - 10], [i["cx"] + 10, i["cy"] - 10],
                    [i["cx"] + 10, i["cy"] + 10], [i["cx"] - 10, i["cy"] + 10]] for i in src],
            txts=[i["text"] for i in src],
            scores=[i["score"] for i in src],
        )

    fake = SimpleNamespace(take_screenshot=lambda: first, screenshot=first, find_element=find,
                           mouse_action_with_pos=lambda pos, **kw: calls.append(pos) or True)
    monkeypatch.setattr(mirror, "auto", fake)
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", read)
    monkeypatch.setattr(mirror.ocr, "run", run_ocr)
    assert instance._dismiss_reward_receipt() is True
    assert calls == [(1233, 941)] and instance._receipt_submitted is True

    stage["n"] = 1
    if case in ("ok", "second_levelup"):
        assert instance._dismiss_reward_receipt() is True
        assert calls == [(1233, 941), (1233, 941)]
        assert getattr(instance, "_pass_levelup_dismissed", False) is True
        if case == "second_levelup":
            with pytest.raises(mirror.cannotOperateGameError, match="重复提交"):
                instance._dismiss_reward_receipt()
            assert calls == [(1233, 941), (1233, 941)]
    else:
        with pytest.raises(mirror.cannotOperateGameError, match="重复提交"):
            instance._dismiss_reward_receipt()
        assert calls == [(1233, 941)]
        assert not getattr(instance, "_pass_levelup_dismissed", False)


@pytest.mark.parametrize("alive,exit_code", [(False, 1), (True, 1), (False, None)])
def test_only_a_confirmed_lost_child_and_game_can_finalize_placeholder(tmp_path, monkeypatch, alive, exit_code):
    _checkpoint(tmp_path, outcome="running", max_floor=0, modules_after=None)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([], [333] if alive else []))
    child = SimpleNamespace(wait=lambda: exit_code, poll=lambda: exit_code)
    report = farm.finished_child(tmp_path, child)
    assert report == read_json(tmp_path / "cycle_summary.json")
    if not alive and exit_code is not None:
        assert report["outcome"] == "game_lost" and report["max_floor"] == 5
        assert recovery.checkpoint(tmp_path, "farm_hard", 1, "value")["attempt"] == 1
    else:
        assert report["outcome"] == "running"


def _extension_panel(scale=1):
    screen = _live("mirror_map") | dict(display=":2", image_size=(2560*scale, 1440*scale))
    rows = [
        ("807", 2079, 93), ("正在探索第5层", 280, 210), ("经验记忆", 142, 269),
        ("平行叠加模式", 1282, 403), ("平行叠加模式当前可用。", 1268, 640),
        ("要应用平行叠加模式并进入下一层吗？", 1272, 724), ("取消", 1106, 943), ("确认", 1512, 940),
    ]
    screen["ocr_items"] = [dict(text=t, cx=x*scale, cy=y*scale, score=.98) for t, x, y in rows]
    return screen | dict(ocr_total=len(rows))


@pytest.mark.parametrize("case", [
    "ok", "team", "game", "missing_pack", "balance", "battle", "wrong_pack", "debit", "floor", "stale",
    "moved", "unknown", "swap", "duplicate", "weak", "busy", "modal", "clock", "truncated", "different_game",
])
def test_farm_timeout_recovers_only_original_optional_floor_prompt(tmp_path, monkeypatch, case):
    source = tmp_path / "farm_prior"
    source.mkdir()
    last = dict(floor=5, exit_scene="mirror_map", stalled=case == "battle")
    _checkpoint(source, modules_after=82 if case == "debit" else None, entry_starlight=752,
                last_map_starlight=806 if case == "balance" else 807, battle_events=[last])
    info = dict(source=source.name, mode="farm_hard", team=1, floor=5, preset="value", last_scene="search_road",
                modules_before=87, entry_starlight=752, attempt=1, started_at=100)
    screen = _extension_panel()
    items = screen["ocr_items"]
    monkeypatch.setattr(recovery, "_selected_pack", lambda p, n: None if case == "missing_pack" else "经验")
    monkeypatch.setattr(recovery, "current_game_start", lambda: 101 if case == "game" else 1)
    if case == "team":
        info["team"] = 2
    if case == "wrong_pack":
        items[2]["text"] = "绞丝结线"
    if case == "floor":
        screen["floor_hint"] = 6
    if case == "stale":
        screen["source"] = "offline_image"
    if case == "moved":
        items[-2]["cy"] -= 75
    if case == "unknown":
        items[-3]["text"] = "要结算放弃探索吗？"
    if case == "swap":
        items[-2]["text"], items[-1]["text"] = "确认", "取消"
    if case == "weak":
        items[-2]["score"] = .82
    if case == "duplicate":
        items.append(dict(items[-2]))
        screen["ocr_total"] += 1
    if case == "truncated":
        screen["ocr_total"] += 1
    if case == "clock":
        info["last_scene"] = "shop"
    if case == "different_game":
        info["mode"] = "endless_15f"
    if case == "busy":
        screen["processes"]["ops_runners"] = [{"pid": 9}]
    if case == "modal":
        screen["danger_flags"] = ["confirm"]
    if case in {"busy", "modal"}:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.pending_farm_extension(source, info, screen)
    else:
        assert recovery.pending_farm_extension(source, info, screen) == (case == "ok")


@pytest.mark.parametrize("scale", [1, .75, .5])
@pytest.mark.parametrize("case", ["ok", "fresh", "changed", "gone", "unknown", "session", "repeat", "endless", "blank"])
def test_farm_prompt_only_cancels_once_after_matching_frames(monkeypatch, scale, case):
    import numpy as np

    frame = np.zeros((int(1440*scale), int(2560*scale)), np.uint8)
    if case != "blank":
        frame[round(367*scale):round(437*scale), round(1150*scale):round(1400*scale)] = 190
        frame[round(910*scale):round(974*scale), round(990*scale):round(1510*scale)] = 190
    mirror = SimpleNamespace(floor=5, hard_mode=True, endless_mode=case == "endless",
                             _extension_declined=case == "repeat")
    clicks = []
    auto = SimpleNamespace(screenshot=frame, mouse_click=lambda *xy: clicks.append(xy), sleep=lambda t: None)
    first, second = _extension_panel(scale), _extension_panel(scale)
    if case == "changed":
        second["ocr_items"][0]["text"] = "808"
    if case == "gone":
        second["scene"] = "lobby"
    if case == "unknown":
        first["ocr_items"][-3]["text"] = "要购买吗？"
    screens = iter([first, second])
    starts = iter([1, 2 if case == "session" else 1])
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (next(screens), 0))
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))
    expected = None if case in {"fresh", "blank"} else ("经验记忆", 807)
    if case in {"ok", "fresh", "endless", "blank"}:
        assert recovery.decline_farm_extension(mirror, auto, expected=expected) == (case in {"ok", "fresh"})
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.decline_farm_extension(mirror, auto, expected=expected)
    assert clicks == ([(round(1106*scale), round(943*scale))] if case in {"ok", "fresh"} else [])


def _empty_entrance():
    d = _live("mirror_map", "西西弗之镜", "探索状态", "探索前", "进入")
    d["floor_hint"] = None
    d["ocr_items"][-1]["score"] = 0.98
    return d


@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("case", ["ok", "error", "rotated", "weak", "ambiguous"])
def test_upright_probe_does_not_leave_orientation_disabled_for_later_frames(default, case):
    session = object()

    class Engine:
        def __init__(self):
            self.use_cls = default
            self.session = session

        def __call__(self, pixels, *, use_cls):
            assert self.session is session and use_cls is False
            self.use_cls = use_cls
            assert engine.use_cls is default
            if case == "error":
                raise RuntimeError("bad crop")
            if case == "ambiguous":
                return SimpleNamespace(txts=("9", "9"), scores=(.99, .99))
            return SimpleNamespace(txts=("6G" if case == "rotated" else "99",),
                                   scores=(.92 if case == "weak" else .99,))

    engine = Engine()
    if case == "error":
        with pytest.raises(RuntimeError, match="bad crop"):
            recovery.upright_digits(engine, None)
    else:
        assert recovery.upright_digits(engine, None) == ("99" if case == "ok" else None)
    assert engine.use_cls is default


@pytest.mark.parametrize("txts,scores,expected", [
    (("959", "×x"), (.9997, .61), "959"),
    (("1095", "×"), (.998, .55), "1095"),
    (("959", "9"), (.999, .50), None),
    (("959", "确认"), (.999, .75), None),
])
def test_upright_digits_ignores_weak_icon_noise_only(txts, scores, expected):
    class Engine:
        def __init__(self):
            self.use_cls = True

        def __call__(self, pixels, *, use_cls):
            assert use_cls is False
            self.use_cls = use_cls
            assert engine.use_cls is True
            return SimpleNamespace(txts=txts, scores=scores)

    engine = Engine()
    assert recovery.upright_digits(engine, None) == expected
    assert engine.use_cls is True


@pytest.mark.parametrize("case", ["match", "wrong", "weak", "split", "other", "moved", "saved", "missing"])
def test_menu_prediction_cannot_replace_independent_digit_reads(tmp_path, monkeypatch, case):
    from PIL import Image

    from module.ocr import ocr

    menu = _empty_entrance()
    menu["ocr_items"][-1]["text"] = "566"
    path = tmp_path / "recover_menu.png"
    if case != "missing":
        Image.new("RGB", (2560, 1440)).save(path)
    if case == "moved":
        menu["ocr_items"][-1]["cx"] = 2260
    if case == "saved":
        menu["ocr_items"].append(dict(text="继续", cx=2100, cy=980))
    calls = []

    def read(crop, *, use_cls):
        assert not use_cls
        calls.append(crop.shape)
        if case == "split":
            return SimpleNamespace(txts=("99", "5"), scores=(.99, .99))
        value = "566" if case == "wrong" or (case == "other" and len(calls) == 2) else "995"
        return SimpleNamespace(txts=(value,), scores=(.93 if case == "weak" else .99,))

    monkeypatch.setattr(ocr, "engine", read)
    if case == "saved":
        with pytest.raises(recovery.RecoveryDenied):
            recovery.empty_menu_value(menu, expected=995, image=path)
        assert not calls
    else:
        assert recovery.empty_menu_value(menu) == 566 and not calls
        assert recovery.empty_menu_value(menu, expected=995, image=path) == (995 if case == "match" else 566)
        if case == "match":
            assert len(set(calls)) == 2


@pytest.mark.parametrize("case", ["ok", "wrong", "not_paid", "weak", "conflict", "high", "extra", "old"])
def test_failed_receipt_never_reopens_the_paid_save(monkeypatch, tmp_path, case):
    prior = _checkpoint(tmp_path, team=2, start_floor=0, opening_cost=30, entry_starlight=875,
                        modules_after=87 if case == "not_paid" else 82, outcome="exception:cannotOperateGameError",
                        error_detail="无法核实奖励回执，保留当前画面")
    expected = 1100 if case == "high" else 995
    first, second = _empty_entrance(), _empty_entrance()
    first["ocr_items"][-1]["text"] = str(expected)
    second["ocr_items"][-1]["text"] = "994" if case == "wrong" else str(expected)
    if case == "weak":
        second["ocr_items"][-1]["score"] = .71
    if case == "conflict":
        second["ocr_items"].append(dict(text="继续", cx=1280, cy=820))
    if case == "extra":
        first["ocr_items"].append(dict(first["ocr_items"][-1]))
    if case == "old":
        first["source"] = "offline_image"
    frames = iter([_live("lobby"), _live("lobby", "镜像迷宫"), first, second])
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (next(frames), 0))
    clicks = []
    auto = SimpleNamespace(take_screenshot=lambda: True, find_element=lambda *a, **kw: False,
                           mouse_to_blank=lambda: None, sleep=lambda n: None,
                           click_element=lambda target, **kw: clicks.append(target) or True)
    if case in {"ok", "high"}:
        assert recovery.enter_save(auto, prior, tmp_path, ":2", debit_balance=expected) == expected
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.enter_save(auto, prior, tmp_path, ":2", debit_balance=expected)
    assert clicks == ["home/drive_assets.png", "home/mirror_dungeons_assets.png"]


@pytest.mark.parametrize("case", ["ready", "delayed", "modal", "missing", "different", "busy", "old"])
def test_debited_farm_never_reclicks_drive_while_the_lobby_is_changing(monkeypatch, tmp_path, case):
    prior = _checkpoint(tmp_path, team=2, start_floor=0, opening_cost=30, entry_starlight=875,
                        modules_after=82, outcome="exception:cannotOperateGameError",
                        error_detail="无法核实奖励回执，保留当前画面")
    first, second = _empty_entrance(), _empty_entrance()
    first["ocr_items"][-1]["text"], second["ocr_items"][-1]["text"] = "995", "995"
    delayed = _live("lobby", "玻璃窗", "驾驶席")
    ready = _live("lobby", "玻璃窗", "驾驶席")
    if case == "old":
        ready["source"] = "offline_image"
    if case == "busy":
        ready["processes"]["ops_runners"] = [123]
    if case == "modal":
        ready["ocr_items"].append(dict(text="确认"))
    if case == "different":
        ready["scene"] = "battle"
    frames = [_live("lobby"), delayed]
    if case != "ready":
        frames.append(ready)
    frames += [first, second]
    clicks, reads = [], []

    def inspect(**kwargs):
        reads.append(kwargs["save_path"].stem)
        return frames.pop(0), 0

    def find(*args, **kwargs):
        return len(reads) == 2 and case == "ready" or len(reads) == 3 and case != "missing"

    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    auto = SimpleNamespace(take_screenshot=lambda: True, find_element=find,
                           mouse_to_blank=lambda: None, sleep=lambda n: None,
                           click_element=lambda target, **kw: clicks.append(target) or True)
    if case in {"ready", "delayed"}:
        assert recovery.enter_save(auto, prior, tmp_path, ":2", debit_balance=995) == 995
        assert clicks == ["home/drive_assets.png", "home/mirror_dungeons_assets.png"]
        assert not frames
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.enter_save(auto, prior, tmp_path, ":2", debit_balance=995)
        assert clicks == ["home/drive_assets.png"]
    assert reads.count("recover_drive_ready") == int(case != "ready")


def _loss(path):
    return _checkpoint(path, outcome="hopeless_forfeit_failed", battle_events=[dict(floor=5, stalled=True)])


def _failed_push(path):
    return _checkpoint(path, mode="endless_15f", outcome="hopeless_forfeit_failed", max_floor=11,
                       entry_starlight=1233, telemetry={"defeats": 1}, battle_events=[dict(floor=11, stalled=True)])


def _cleared_push(path):
    return _checkpoint(path, mode="endless_15f", outcome="completed", max_floor=15, modules_after=82,
                       entry_starlight=1233, starlight_after=None)


@pytest.mark.parametrize("case", ["verified", "missing", "wrong", "high"])
def test_paid_farm_handoff_verifies_before_switching_teams(tmp_path, monkeypatch, case):
    source = tmp_path / "farm_prior"
    source.mkdir()
    _checkpoint(source, team=2, start_floor=0, opening_cost=30, entry_starlight=875, modules_after=82,
                outcome="exception:cannotOperateGameError", error_detail="无法核实奖励回执，保留当前画面")
    monkeypatch.setattr(farm, "OPS", tmp_path)
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    loop.save_state(dict(phase="PAUSED"))
    monkeypatch.setattr(farm, "free_lobby", lambda stamp: True)
    monkeypatch.setattr(farm, "complete_daily_refills", lambda: None)
    monkeypatch.setattr(farm.daily_schedule, "enabled", lambda: False)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 1)
    balance = {"verified": 995, "wrong": 1101, "high": 1100}.get(case)
    monkeypatch.setattr(farm, "farm_debit_balance", lambda p, s, t: balance)
    probes, pushes = [], []
    monkeypatch.setattr(farm, "_return_to_push", lambda s, stamp, **kw: pushes.append(kw) or 0)

    def child(argv, **kwargs):
        assert argv[argv.index("--check-after-debit")+1] == str(source)
        assert argv[argv.index("--team")+1] == "1"
        probes.append(True)
        if case == "verified":
            # Stop before opening any dungeon.
            return SimpleNamespace(wait=lambda: 1, returncode=1)
        folder = tmp_path / argv[argv.index("--out-dir")+1]
        write_json(folder / "push_ready.json", dict(source=source.name, balance=1100))
        return SimpleNamespace(wait=lambda: 0, returncode=0)

    monkeypatch.setattr(farm.subprocess, "Popen", child)
    assert farm.follow(source, loop.STATE_PATH.stat().st_mtime_ns) == 0
    assert probes == ([] if case == "missing" else [True])
    assert pushes == ([dict(verified_by_child=True, debit_balance=1100)] if case == "high" else [])


@pytest.mark.parametrize("case", [
    "low", "high", "changed", "below", "saved", "wrong_team", "debit", "no_receipt", "conflict",
])
def test_clear_child_only_probes_verified_empty_entrance(tmp_path, monkeypatch, case):
    from scripts.ops import run_mirror_cycle as cycle

    source, new = tmp_path / "run_clear", tmp_path / "farm_probe"
    source.mkdir()
    previous = _cleared_push(source)
    if case == "conflict":
        write_json(source / "cycle_summary.json", dict(previous, starlight_after=1240))
    first, other = _empty_entrance(), _empty_entrance()
    amount = {"below": "302", "low": "450"}.get(case, "1100")
    first["ocr_items"][-1]["text"] = amount
    other["ocr_items"][-1]["text"] = "1101" if case == "changed" else amount
    if case == "saved":
        other["ocr_items"].append(dict(text="继续", cx=1280, cy=830))
    frames = iter([_live("lobby"), _live("lobby"), _live("lobby", "镜像迷宫"), first, other])
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (next(frames), 0))
    monkeypatch.setattr(recovery, "current_game_start", lambda: 1)
    monkeypatch.setattr(cycle, "confirmed_push_clear", lambda p, s, t: p == source and t == 1 and case != "no_receipt")
    monkeypatch.setattr(cycle, "_lobby_snapshot", lambda *a: (81 if case == "debit" else 83, 9, 134, None))
    monkeypatch.setattr(cycle, "_attach_stdout_logger", lambda: None)
    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    actions = []

    class StartFarm(Exception):
        pass

    def on_configure(*args):
        raise StartFarm

    auto = SimpleNamespace(input_handler=SimpleNamespace(prepare=lambda: None), take_screenshot=lambda: True,
                           find_element=lambda *a, **kw: False, mouse_to_blank=lambda: None, sleep=lambda n: None,
                           click_element=lambda target, **kw: actions.append(target) or True)
    monkeypatch.setattr(cycle, "_load_runtime", lambda: dict(
        auto=auto, np=None, ocr=None, cfg=SimpleNamespace(unsaved_set_value=on_configure),
        screen=SimpleNamespace(init_handle=lambda: None), make_enkephalin_module=None, mirror_module=None,
        Mirror=None, path_manager=SimpleNamespace(initialize_paths=lambda **kw: None),
    ))
    args = SimpleNamespace(display=":2", resume_in_place=False, out_dir=new, check_after_loss=None,
                           check_after_clear=source, recover_from=None, min_modules=10, mode="farm_hard",
                           team=2 if case == "wrong_team" else 1)
    if case == "high":
        assert cycle._run_cycle(args) == 0
        assert read_json(new / "push_ready.json") == {"source": source.name, "balance": 1100}
    else:
        with pytest.raises(StartFarm if case == "low" else recovery.RecoveryDenied):
            cycle._run_cycle(args)
        assert not (new / "push_ready.json").exists()
    assert actions == ([] if case in {"debit", "no_receipt", "wrong_team"}
                       else ["home/drive_assets.png", "home/mirror_dungeons_assets.png"])
    assert not (new / "last_progress.json").exists()


@pytest.mark.parametrize("change", [
    dict(max_floor=10), dict(team=1), dict(telemetry={}), dict(telemetry={"defeats": 0}),
    dict(starlight_preset="value"), dict(modules_after=82), dict(entry_starlight=1099),
    dict(modules_after=9, modules_before=9), dict(battle_events=[dict(floor=10, stalled=True)]),
    dict(outcome="stuck_battle_timeout"), dict(error_detail="unknown"), dict(starlight_after=450),
])
def test_push_loss_requires_defeat_and_unspent_modules(tmp_path, change):
    assert not recovery.loss_candidate(_failed_push(tmp_path) | change)


@pytest.mark.parametrize("case", [
    "ok", "missing_stop", "wrong_floor", "old_game", "no_retries", "no_progress", "timeout", "modal",
    "low_score", "debit", "missing_mvp", "stale", "changed", "claim", "conflict", "recovered", "wrong_team",
])
def test_fallback_stop_only_allows_a_same_session_empty_entrance_probe(tmp_path, monkeypatch, case):
    import json
    import os
    import time

    from scripts.ops import mirror_credit as credit

    run = tmp_path / "run_1"
    run.mkdir()
    end = int(time.time())
    event = dict(floor=12, stalled=True, exit_scene=None, fallback_recovered=case == "recovered",
                 battle_restarts=0 if case == "no_retries" else 3, last_restart_from=[1, 1, 5],
                 attempt_advances=0 if case == "no_progress" else 3, verified_advances=16,
                 last_wave_turn=[1, 1, 4], last_advance_age_sec=77, deadline_reached=case == "timeout",
                 deadline_kind=None, hard_limit_remaining_sec=67)
    s = _failed_push(run) | dict(max_floor=12, telemetry={"defeats": 0, "hopeless_aborts": 0},
                                 team=1 if case == "wrong_team" else 2, elapsed_sec=2600, battle_events=[event],
                                 timestamp=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end)))
    beat = dict(started_at=end - 2600, last_progress_at=end - 80, floor=12, modules_before=87, scene="extreme_battle")
    write_json(run / "cycle_summary.json", s)
    write_json(run / "last_progress.json", beat)
    floor = 13 if case == "wrong_floor" else 12
    stop = "[HopelessSettle] 常规战斗失利且开启止损直接结算，跳过重开并进入结算"
    log = run.with_suffix(".log")
    log.write_text(f"[ExtremeBattle] 第 {floor} 层极难控制结束(stalled)，退回常规 battle.fight() 破局一次\n"
                   f"{'' if case == 'missing_stop' else stop}\n开始进行镜牢奖励领取\n"
                   f"[CYCLE_SUMMARY] {json.dumps({} if case == 'conflict' else s)}\n")
    mvp, lobby = run / "unverified_receipt.png", run / "lobby_after.png"
    mvp.touch()
    lobby.touch()
    for p, age in ((mvp, 200 if case == "stale" else 11), (lobby, 1), (run / "last_progress.json", 80),
                   (run / "cycle_summary.json", 0), (log, 0)):
        os.utime(p, (end - age, end - age))
    if case == "claim":
        (run / "verified_reward.png").touch()
    if case == "missing_mvp":
        mvp.unlink()

    def ocr(path):
        if path == mvp:
            fields = [("优秀员工", 195, 258), ("累计造成伤害", 188, 330), ("战斗胜利", 2126, 267), ("确认", 2295, 1141)]
            if case == "modal":
                fields.append(("是否购买", 1200, 900))
        else:
            fields = [("86" if case == "debit" else "87", 922, 1282), ("驾驶席", 1963, 1311), ("玻璃窗", 1648, 1322)]
            if case == "changed":
                mvp.write_bytes(b"changed")
        return [dict(text=t, cx=x, cy=y, score=.87 if case == "low_score" else .99) for t, x, y in fields], (2560, 1440)

    monkeypatch.setattr(credit, "_ocr", ocr)
    monkeypatch.setattr(recovery, "current_game_start", lambda: end - (2000 if case == "old_game" else 3000))
    checked = recovery.recheck_exit_balance(run, s)
    assert checked == s == read_json(run / "cycle_summary.json")
    assert not recovery.loss_candidate(dict(checked))
    assert recovery.loss_candidate(checked) is (case == "ok")
    if case == "ok":
        menu = _empty_entrance()
        assert recovery.check_empty_entrance(checked, menu) == 500
        menu["ocr_items"].append(dict(text="继续", cx=1100, cy=800))
        with pytest.raises(recovery.RecoveryDenied):
            recovery.check_empty_entrance(checked, menu)
        monkeypatch.setattr(recovery, "current_game_start", lambda: end - 10)
        assert not recovery.loss_candidate(checked)


@pytest.mark.parametrize("case", ["ok", "prior", "weak", "different", "debit", "modal", "scene", "stale",
                                  "missing", "second", "low", "no_abort", "bool"])
def test_late_lobby_after_controller_exit_requires_two_matching_digit_reads(tmp_path, monkeypatch, case):
    import time

    from PIL import Image

    from scripts.ops import inspect_screen

    frame = tmp_path / "unverified_after.png"
    Image.new("L", (2560, 1440)).save(frame)
    when = frame.stat().st_mtime - (10 if case == "stale" else 0)
    abort = {"no_abort": 0, "bool": True}.get(case, 1)
    value = "86" if case == "debit" else "87"
    summary = _failed_push(tmp_path) | dict(
        max_floor=15, modules_after=86 if case == "prior" else None,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(when)),
        telemetry=dict(defeats=0, hopeless_aborts=abort), battle_events=[dict(floor=15, stalled=True)])
    screen = _live("lobby", "驾驶席", "玻璃窗", "背包", "LUNACY") | dict(source="offline_image")
    screen["ocr_items"].append(dict(text=value, cx=922, cy=1282, score=.73 if case == "weak" else .99))
    if case == "scene":
        screen["scene"] = "mirror_map"
    if case == "modal":
        screen["ocr_items"].append(dict(text="确认购买", cx=1200, cy=780))
    narrow = [dict(text="85" if case == "different" else value, score=.77 if case == "low" else .99)]
    if case == "missing":
        narrow.clear()
    if case == "second":
        narrow.append(dict(text="88", score=.99))
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (screen, 0))
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", lambda _: narrow)
    checked = recovery.recheck_exit_balance(tmp_path, summary)
    assert summary["modules_after"] == (86 if case == "prior" else None)
    assert recovery.loss_candidate(checked) == (case == "ok")
    if case == "ok":
        assert checked == summary | dict(modules_after=87)
    else:
        assert checked == summary


@pytest.mark.parametrize("second", ["450", "451", "302", "1100", "saved"])
def test_failed_push_rechecks_low_balance_before_farming(tmp_path, monkeypatch, second):
    loss = _failed_push(tmp_path)
    first, other = _empty_entrance(), _empty_entrance()
    first["ocr_items"][-1]["text"] = "450"
    other["ocr_items"][-1]["text"] = second if second != "saved" else "450"
    if second == "saved":
        other["ocr_items"].append(dict(text="继续", cx=1280, cy=830))
    frames = iter([_live("lobby"), _live("lobby", "镜像迷宫"), first, other])
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (next(frames), 0))
    actions = []
    auto = SimpleNamespace(take_screenshot=lambda: True, find_element=lambda *a, **kw: False,
                           mouse_to_blank=lambda: None, sleep=lambda n: None,
                           click_element=lambda target, **kw: actions.append(target) or True)
    if second == "450":
        recovery.enter_save(auto, loss, tmp_path, ":2", after_loss=True)
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.enter_save(auto, loss, tmp_path, ":2", after_loss=True)
    assert actions == ["home/drive_assets.png", "home/mirror_dungeons_assets.png"]


@pytest.mark.parametrize("clear", [True, False])
@pytest.mark.parametrize("second", ["1233", "1100", "1234", "450", "conflict", "paused", "runner", "pending"])
def test_high_balance_entrance_must_be_empty_and_match_before_fresh_push(tmp_path, monkeypatch, second, clear):
    loss = _cleared_push(tmp_path) if clear else _failed_push(tmp_path)
    first, final = _empty_entrance(), _empty_entrance()
    first["ocr_items"][-1]["text"] = "1233"
    final["ocr_items"][-1]["text"] = second if second.isdigit() else "1233"
    if second == "conflict":
        final["ocr_items"].append(dict(text="终止探索", cx=1280, cy=860))
    frames = iter([final] if clear else [first, final])
    procs = iter([([], [123]), ([99] if second == "runner" else [], [123])])
    allowed = iter([True, second != "paused"])
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: (next(frames), 0))
    monkeypatch.setattr(farm, "still_authorized", lambda stamp: next(allowed))
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: True)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: next(procs))
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda games: games == [123])
    monkeypatch.setattr(farm.daily_schedule, "enabled", lambda: second == "pending")
    monkeypatch.setattr(farm.daily_schedule, "DailyPlan", lambda: SimpleNamespace(status=lambda: "pending"))
    launches = []
    monkeypatch.setattr(loop, "proceed", lambda: launches.append(True) or 0)
    kwargs = dict(verified_by_child=True, clear_balance=1100) if clear else {}
    assert farm._return_to_push(loss, 1, **kwargs) == 0
    assert launches == ([True] if second == ("1100" if clear else "1233") else [])


@pytest.mark.parametrize("clear", [True, False])
@pytest.mark.parametrize("issue", ["ready", "wrong_source", "changed", "started", "failed"])
def test_verified_high_balance_probe_is_not_a_farm_attempt(monkeypatch, tmp_path, issue, clear):
    source = tmp_path / "run_prior"
    source.mkdir()
    (_cleared_push if clear else _failed_push)(source)
    monkeypatch.setattr(farm, "confirmed_push_clear", lambda p, s, t: clear and p == source)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 1)
    monkeypatch.setattr(farm, "OPS", tmp_path)
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    loop.save_state(dict(phase="PAUSED", paused_phase="WAIT_RESOURCES", run_dir=str(source)))
    monkeypatch.setattr(farm, "free_lobby", lambda stamp: True)
    monkeypatch.setattr(farm, "complete_daily_refills", lambda: None)
    handoffs = []
    monkeypatch.setattr(farm, "_return_to_push", lambda s, stamp, **kw: handoffs.append(kw) or 0)

    def child(argv, **kwargs):
        assert argv[argv.index("--check-after-clear" if clear else "--check-after-loss") + 1] == str(source)
        assert argv[argv.index("--team") + 1] == "1"
        directory = tmp_path / str(argv[argv.index("--out-dir") + 1])
        write_json(directory / "push_ready.json",
                   dict(source="old" if issue == "wrong_source" else source.name,
                        balance=(1099 if clear else 1232) if issue == "changed" else (1140 if clear else 1233)))
        if issue == "started":
            write_json(directory / "last_progress.json", {"floor": 1})
        code = int(issue == "failed")
        return SimpleNamespace(wait=lambda: code, returncode=code)

    monkeypatch.setattr(farm.subprocess, "Popen", child)
    assert farm.follow(source, loop.STATE_PATH.stat().st_mtime_ns) == 0
    expected = dict(verified_by_child=True, clear_balance=1140) if clear else dict(verified_by_child=True)
    assert handoffs == ([expected] if issue == "ready" else [])
    assert not list(tmp_path.glob("farm_*/cycle_summary.json"))


@pytest.mark.parametrize("clear", [True, False])
@pytest.mark.parametrize("condition", [
    "ok", "changed", "remote", "busy", "wrong_game", "pending", "modal", "no_unit", "rejected", "timeout",
    "missing_postmortem",
])
def test_reviewed_push_handoff_is_exclusive_and_pauses_before_launch(tmp_path, monkeypatch, condition, clear):
    import subprocess

    run, bundle = tmp_path / "run_one", tmp_path / "ticket" / "bundle.md"
    run.mkdir()
    bundle.parent.mkdir()
    bundle.touch()
    (_cleared_push if clear else _failed_push)(run)
    monkeypatch.setattr(farm, "confirmed_push_clear", lambda p, s, t: clear and p == run)
    monkeypatch.setattr(recovery, "current_game_start", lambda: 1)
    local = dict(run=run.name, mode="local", analysis="review")
    if condition == "missing_postmortem":
        local["source"] = "postmortem"
    write_json(bundle.with_name("local-review.json"), local)
    state = dict(phase="WAIT_RESOURCES", ticket="ticket", run_dir=str(run), wait_reason="no route",
                 triage_digest=loop._triage_digest(local, run.name), last_bundle=str(bundle))
    if condition == "changed":
        state["triage_digest"] = "old"
    if condition == "remote":
        state["dispatch_id"] = "not-ours"
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    loop.save_state(state)
    monkeypatch.setattr(loop, "log", lambda msg: None)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([21] if condition == "busy" else [], [123]))
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda p: condition != "wrong_game")
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: condition != "no_unit")
    monkeypatch.setattr(farm.daily_schedule, "enabled", lambda: condition == "pending")
    monkeypatch.setattr(farm.daily_schedule, "DailyPlan", lambda: SimpleNamespace(status=lambda: "pending"))
    lobby = _live("lobby", "确认购买" if condition == "modal" else "驾驶席")
    monkeypatch.setattr(farm, "inspect_screen", lambda **kw: (lobby, 0))
    calls = []

    def launch(cmd, **kw):
        assert loop.load_state()["phase"] == "PAUSED"
        calls.append(cmd)
        if condition == "timeout":
            raise subprocess.TimeoutExpired(cmd, 30)
        return SimpleNamespace(returncode=int(condition == "rejected"))

    monkeypatch.setattr(loop, "_run", launch)
    launched = farm.start_after_push(state, bundle)
    assert launched == (condition in ("ok", "timeout"))
    assert loop.load_state()["phase"] == ("PAUSED" if launched else "WAIT_RESOURCES")
    assert [c[-2:] for c in calls] == ([["--after", str(run)]] if condition in ("ok", "timeout", "rejected") else [])


@pytest.mark.parametrize(
    "change", [dict(team=3), dict(max_floor=3), dict(modules_after=82), dict(entry_starlight=1100),
               dict(entry_starlight=None), dict(outcome="timeout"), dict(starlight_after=500), dict(battle_events=[])]
)
def test_unconfirmed_loss_never_enters_next_farm(tmp_path, change):
    loss = _loss(tmp_path) | change
    assert not recovery.loss_candidate(loss)
    with pytest.raises(recovery.RecoveryDenied):
        recovery.check_empty_entrance(loss, _empty_entrance())


@pytest.mark.parametrize("kind", ["clean", "modal", "saved", "infinity", "balance", "weak", "runner", "floor", "stale"])
def test_loss_needs_two_agreeing_empty_entrance_frames_without_entering(monkeypatch, tmp_path, kind):
    loss = _loss(tmp_path)
    assert recovery.loss_candidate(loss)
    assert farm.next_launch(loss) is None
    final = _empty_entrance()
    if kind == "modal":
        final["ocr_items"].append(dict(text="确认", cx=10, cy=10))
    elif kind == "saved":
        final["ocr_items"].append(dict(text="继续", cx=10, cy=10))
    elif kind == "infinity":
        final["ocr_items"].append(dict(text="20区的奇迹复刻 [INFINITY]", cx=2102, cy=400))
    elif kind == "balance":
        final["ocr_items"][-1]["text"] = "550"
    elif kind == "weak":
        final["ocr_items"][-1]["score"] = 0.2
    elif kind == "runner":
        final["processes"]["ops_runners"] = [123]
    elif kind == "floor":
        final["floor_hint"] = 5
    elif kind == "stale":
        final["source"] = "image"
    frames = iter([_live("lobby"), _empty_entrance(), final])
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (next(frames), 0))
    clicks = []
    auto = SimpleNamespace(
        take_screenshot=lambda: True, find_element=lambda *a, **kw: False, mouse_to_blank=lambda: None,
        click_element=lambda t, **kw: clicks.append(t) or True, sleep=lambda n: None,
    )
    if kind == "clean":
        recovery.enter_save(auto, loss, tmp_path, ":2", after_loss=True)
    else:
        with pytest.raises(recovery.RecoveryDenied):
            recovery.enter_save(auto, loss, tmp_path, ":2", after_loss=True)
    assert clicks == ["home/drive_assets.png"]
    assert list(frames) == []


def test_reassignments_only_count_same_floor_wave_and_readable_turn(tmp_path):
    from scripts.ops.mirror_report import review_cycle

    run = tmp_path / "farm"
    s = _loss(run)
    run.with_suffix(".log").write_bytes(
        b"[ExtremeBattle F5 T1] cols=5 ego=1 def=0 (wave=1/1 game_turn=8)\n"
        b"[ExtremeBattle F5 T2] cols=5 ego=0 def=0 retry=1 (wave=1/1 game_turn=8)\n"
        b"[ExtremeBattle F5 T3] cols=5 ego=1 def=0 retry=1 (wave=1/1 game_turn=9)\n"
        b"[ExtremeBattle F5 T4] cols=5 ego=1 def=0 retry=1 (wave=1/1 game_turn=?)\n"
        b"[ExtremeBattle F5 T5] cols=5 ego=1 def=0 retry=1 (wave=1/1 game_turn=?)\n"
        b"[ExtremeBattle F5 T6] cols=5 ego=0 def=0 retry=1 (wave=1/2 game_turn=9)\n"
        b"[ExtremeBattle F6 T7] cols=5 ego=0 def=0 retry=1 (wave=1/2 game_turn=9)\n"
    )
    review = review_cycle(run, s)
    assert review["turn_evidence"]["5"] == dict(samples=6, readable=4, reassignments=1, after_ego=1)
    assert review["turn_evidence"]["6"]["reassignments"] == 0
    assert review["restarts"] is None
    assert read_json(run / "cycle_review.json") == review


def test_manual_submission_uses_one_key_before_confirmed_gear_fallback(monkeypatch):
    from module.expert import extreme_battle as battle

    keys, inputs = [], []
    monkeypatch.setattr(battle, "_manual_chain_ready", lambda scale: True)
    monkeypatch.setattr(battle, "_safe_color_screenshot", lambda **kw: object())
    monkeypatch.setattr(battle.time, "sleep", lambda t: None)
    monkeypatch.setattr(battle.auto.input_handler, "key_press", keys.append)
    monkeypatch.setattr(battle, "_click_winrate_and_start", lambda *args, **kw: inputs.append(kw))
    states = iter(["select", "departed"])
    monkeypatch.setattr(battle, "_submission_state", lambda *a, **kw: next(states))
    assert battle._submit_battle_turn(1.0, preserve_manual_chain=True)
    assert keys == ["return"]
    assert inputs == [dict(use_damage=False, click_winrate=False)]


@pytest.mark.parametrize("case", ["ok", "stale", "missing", "paid", "count", "team", "clock", "wrong", "lobby"])
def test_farm_event_timeout_needs_matching_handoff_and_live_check(tmp_path, monkeypatch, case):
    s = _checkpoint(tmp_path, modules_after=87 if case == "paid" else None, interrupted_at=7300,
                    error_detail="max_minutes=120.0 reached")
    h = dict(floor=5, scene="event", started_at=100, last_progress_at=7000, last_touch_at=7180,
             modules_before=87, progress_seq=149)
    write_json(tmp_path / "last_progress.json", h)
    packet = dict(outcome="timeout", mode="farm_hard", timestamp=7400, max_floor=5, last_progress=dict(h))
    if case == "clock":
        packet["timestamp"] = 7299
    if case == "count":
        packet["last_progress"]["progress_seq"] = 148
    if case != "missing":
        write_json(tmp_path / "handoff_packet.json", packet)
    if case == "team":
        write_json(tmp_path / "cycle_summary.json", s | dict(team=2))
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(tmp_path, "farm_hard", 1, "value")
        return
    info = recovery.checkpoint(tmp_path, "farm_hard", 1, "value")
    monkeypatch.setattr(recovery, "current_game_start", lambda: 101 if case == "stale" else 1)
    screen = _live("event_choice") | dict(display=":2", floor_hint=None)
    screen["ocr_items"] = [dict(text=t, cx=x, cy=y, score=.99) for t, x, y in [
        ("让哪位罪人上前？", 1873, 390), ("选择一位罪人来进行判定：", 1932, 637),
        ("预计数值", 2133, 753), ("SKIP", 2270, 1297),
    ]]
    second = dict(screen, ocr_items=[dict(t) for t in screen["ocr_items"]])
    if case == "wrong":
        second["ocr_items"][0]["text"] = "应该让谁完成？"
    if case == "lobby":
        second["scene"] = "lobby"
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (second, 0))
    assert recovery.pending_event_ready(info, ":2", initial=screen) == (case == "ok")


@pytest.mark.parametrize("arrival", [1, 2, 3, 4])
@pytest.mark.parametrize("panel", ["sinner", "choices"])
def test_blank_revealing_event_panel_never_followed_by_escape(monkeypatch, arrival, panel):
    import importlib

    from PIL import Image

    menu = importlib.import_module("tasks.base.back_init_menu")
    clicks = []
    frames = []

    def find(target, **kwargs):
        markers = ({"event/perform_the_check_feature_assets.png"} if panel == "sinner"
                   else {"event/choices_assets.png", "event/select_first_option_assets.png"})
        return target == "event/skip_assets.png" or (target in markers and len(frames) >= arrival)

    retries = iter([True, True, False])
    monkeypatch.setattr(menu, "retry", lambda: next(retries))
    monkeypatch.setattr(menu, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(menu, "get_task_stall_timeout", lambda: 90)
    monkeypatch.setattr(menu, "update_model_for_retry", lambda *a, **kw: None)
    monkeypatch.setattr(menu, "dismiss_battle_defeat_modal", lambda: False)
    monkeypatch.setattr(menu, "auto", SimpleNamespace(
        screenshot=Image.new("L", (1280, 720), 210),
        find_element=find, take_screenshot=lambda: frames.append(True) or object(),
        sleep=lambda t: None, check_stop=lambda: None, click_element=lambda *a, **kw: False,
        key_press=lambda key: clicks.append(key), mouse_click_blank=lambda: clicks.append("blank"),
    ))
    assert not menu.back_init_menu(allow_restart=False, preserve_mirror_checks=True)
    assert clicks == ["blank"] and len(frames) == arrival + (panel == "sinner")


@pytest.mark.parametrize("missing", ["choices", "select_first_option", "skip", "paused", "empty", None])
def test_event_header_under_pause_never_counts_as_an_active_choice(missing):
    from PIL import Image

    from tasks.event import event_handling

    image = Image.new("L", (1920, 1080), 28)
    image.paste(130 if missing == "paused" else 206, (1110, 175, 1170, 205))
    controller = SimpleNamespace(screenshot=None if missing == "empty" else image,
                                 find_element=lambda path, **kw: path != f"event/{missing}_assets.png")
    assert event_handling.choices_visible(controller) is (missing is None)


@pytest.mark.parametrize("second", ["check", "missing", "choice", "animation", "disabled"])
def test_only_stable_sinner_check_stops_mirror_recovery_before_escape(monkeypatch, second):
    import importlib

    menu = importlib.import_module("tasks.base.back_init_menu")
    frames = []
    calls = []

    def find(target, **kwargs):
        if target == "event/perform_the_check_feature_assets.png":
            calls.append("check")
            return not frames or second not in ("choice", "animation")
        if target == "event/skip_assets.png":
            return not frames or second != "animation"
        return False

    def next_frame():
        frames.append(second)
        return None if second == "missing" else object()

    retry = iter([True, False])
    monkeypatch.setattr(menu, "retry", lambda: next(retry))
    monkeypatch.setattr(menu, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(menu, "get_task_stall_timeout", lambda: 90)
    monkeypatch.setattr(menu, "update_model_for_retry", lambda *a, **kw: None)
    monkeypatch.setattr(menu, "auto", SimpleNamespace(
        find_element=find, take_screenshot=next_frame, sleep=lambda t: None, check_stop=lambda: None,
        click_element=lambda *a, **kw: False, key_press=lambda key: calls.append(key), mouse_click_blank=lambda: None,
    ))
    monkeypatch.setattr(menu, "dismiss_battle_defeat_modal", lambda: False)
    assert not menu.back_init_menu(allow_restart=False, preserve_mirror_checks=second != "disabled")
    if second == "disabled":
        assert "check" not in calls
    else:
        assert frames == [second] and "esc" not in calls
        assert list(retry) == ([False] if second == "check" else [])


def _opening_screen(balance):
    d = _live("shop", "西西弗的星之恩惠", "拥有", "可用")
    d["ocr_items"][-1:] = [
        dict(cx=x, cy=96, score=0.98, text=str(amount))
        for x, amount in ((1670, balance), (2019, 65), (2267, 325))
    ]
    return d


@pytest.mark.parametrize("case", ["low", "missing", "mismatch", "other", "weak", "multiple", "modal", "resumed"])
def test_full_boost_refused_before_input(monkeypatch, tmp_path, case):
    from tasks.mirror import mirror

    screen = _opening_screen(1100)
    if case == "mismatch":
        screen["ocr_items"][-3]["text"] = "1099"
    elif case == "other":
        screen["ocr_items"].pop(0)
    elif case == "weak":
        screen["ocr_items"][-3]["score"] = 0.5
    elif case == "multiple":
        screen["ocr_items"].append(dict(cx=1600, cy=90, score=1, text="1130"))
    elif case == "modal":
        screen["danger_flags"] = ["unknown_modal"]
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (screen, 0))
    monkeypatch.setattr(mirror, "auto", SimpleNamespace(find_element=lambda *a, **kw: (2000, 100)))
    run = object.__new__(mirror.Mirror)
    run._capture_bar_shot = lambda: None
    run.check_opening = lambda value: recovery.record_opening(
        {"starlight_preset": "full_3"}, value, tmp_path, ":2", resuming=case == "resumed"
    )
    # A missing image must block the real controller before any click.
    with pytest.raises(recovery.RecoveryDenied):
        run.enter_mir_with_star()
    with pytest.raises(recovery.RecoveryDenied):
        run.check_opening({"low": 1099, "missing": None}.get(case, 1100))
    assert not (tmp_path / "cycle_summary.json").exists()


@pytest.mark.parametrize("preset,balance", [("full_3", 1100), ("value", 500)])
def test_opening_checkpoint_survives_a_lost_child_without_assuming_any_charge(monkeypatch, tmp_path, preset, balance):
    summary = dict(mode="farm_hard", outcome="running", starlight_preset=preset, entry_starlight=None)
    checks = []
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: (checks.append(kw) or _opening_screen(balance), 0))
    recovery.record_opening(summary, balance, tmp_path, ":2", resuming=False)
    assert len(checks) == int(preset == "full_3")
    saved = read_json(tmp_path / "cycle_summary.json")
    assert saved == summary and saved["entry_starlight"] == balance and saved["outcome"] == "running"
    assert "starlight_after" not in saved
    with pytest.raises(recovery.RecoveryDenied):
        recovery.record_opening(summary, balance, tmp_path, ":2", resuming=True)


def test_recovery_duration_and_scene_do_not_inherit_old_session_or_late_frames(tmp_path, monkeypatch):
    from scripts.ops import mirror_validation as validation

    _checkpoint(tmp_path / "old", interrupted_at=520)
    info = recovery.checkpoint(tmp_path / "old", "farm_hard", 1, "value")
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 550))
    recovery.record_resume(info, tmp_path / "new", "mirror_map")
    assert info["recovery_sec"] == 30 and info["gap_sec"] == 50
    old = dict(start=50, end=525, crash_at=510, renderer="Direct3D 12")
    new = dict(start=530, end=700, renderer="Direct3D 11")
    write_json(tmp_path / "old" / "last_progress.json", dict(
        started_at=100, last_touch_at=511, scene="late", floor=6,
        recent_transitions=[dict(timestamp=499, scene="battle", floor=5), dict(timestamp=514, scene="late")],
    ))
    _checkpoint(tmp_path / "new", outcome="running", recovery=info)
    write_json(tmp_path / "new" / "last_progress.json", dict(
        started_at=560, last_touch_at=599, scene="event", floor=5,
    ))
    for _ in range(2):
        validation.compare(tmp_path, [old, new])
        assert old["last_mirror_observation"]["scene"] == "battle"
        assert old["last_mirror_observation"]["age_sec"] == 11
        assert new["last_mirror_observation"]["scene"] == "event"
        assert new["last_mirror_observation"]["age_sec"] == 101
        assert len(new["recoveries"]) == 1 and new["recoveries"][0]["recovery_sec"] == 30
    del info["resumed_scene"]
    _checkpoint(tmp_path / "new", outcome="running", recovery=info)
    validation.compare(tmp_path, [old, new])
    assert "recoveries" not in new


def test_incomplete_floor_and_missing_receipts_do_not_inflate_returns(tmp_path):
    from scripts.ops import mirror_validation as validation

    windows = [dict(start=1, end=800, renderer="Direct3D 11")]
    _checkpoint(tmp_path / "first", max_floor=4, modules_after=82, outcome="completed", elapsed_sec=1800, starlight_after=580)
    (group,) = validation.compare(tmp_path, windows)
    assert group["net_starlight_per_hour"] == 160
    assert not group["full_clears"] and group["full_clear_sec"] == []
    _checkpoint(tmp_path / "second", max_floor=4, modules_after=82, outcome="completed", elapsed_sec=900)
    (group,) = validation.compare(tmp_path, windows)
    assert group["net_starlight_per_hour"] is None


@pytest.mark.parametrize("key,old,wide,second,expected", [
    ("落泪", "落泪", "客泪者们", "落泪 者们", "落泪者们"),
    ("落泪", "落泪", "客泪者们", "客泪者们", "客泪者们"),
    ("落泪", "落泪", "客泪者们", "落泪者们C", "客泪者们"),
    ("当斩", "当斩之物", "折物", "当斩之物", "当斩之物"),
    ("地震", "异常地震带", "常地震带", "异常地震带", "异常地震带"),
    ("地震", "异常地震带", "常地震带", "另一地震带", "常地震带"),
    ("地震", "地震", "异常地震带", None, "异常地震带"),
    ("号线", "1号线", "2号线：疯狂", None, "2号线：疯狂"),
    ("unknown", "", "落泪者们", None, "落泪者们"),
])
def test_title_retry_needs_same_floor_exit_and_matching_map_pixels(monkeypatch, key, old, wide, second, expected):
    import numpy as np

    from tasks.mirror import mirror

    task = mirror.Mirror.__new__(mirror.Mirror)
    choice = dict(title=key, left_screen=False)
    task.expert_advisor = SimpleNamespace(
        is_enabled=True, current_pack_name=old, decision_ledger=SimpleNamespace(floors={3: {"pack_exit": choice}}),
    )
    shot = np.zeros((1440, 2560), dtype=np.uint8)
    task._capture_bar_shot = lambda: shot
    calls = []

    def recognize(crop):
        calls.append(crop.shape)
        value = {(60, 410): wide, (61, 265): second}.get(crop.shape, "")
        return SimpleNamespace(txts=[value] if value else [])

    monkeypatch.setattr(mirror, "ocr", SimpleNamespace(run=recognize))
    for floor, verified in [(3, False), (4, True), (3, True)]:
        calls.clear()
        task.floor = floor
        task._last_hud_sample_ts = -100
        task.expert_advisor.current_pack_name = old
        choice["left_screen"] = verified
        hud = task._read_map_hud_telemetry()
        match = verified and floor == 3
        assert hud["pack"] == task.expert_advisor.current_pack_name == (expected if match else wide)
        assert calls.count((60, 410)) == 1
        assert calls.count((61, 265)) == int(match and second is not None)
        assert hud.get("pack_observed") == (wide if match and expected != wide else None)


@pytest.mark.parametrize("scene,wait,expected,reads,delays", [
    ("legend_assets.png", True, 12, 1, []),
    ("enter_assets.png", False, 12, 1, []),
    ("setting_assets.png", False, None, 0, [0.8]),
    ("setting_assets.png", True, None, 0, [0.8]),
    ("loading", True, None, 0, [0.5] * 5 + [0.8]),
    ("acquire_ego_gift_card.png", True, None, 0, []),
    ("select_encounter_reward_card_assets.png", True, None, 0, []),
])
def test_roster_checks_the_same_frame_and_skips_rewards(monkeypatch, scene, wait, expected, reads, delays):
    from PIL import Image

    from module.expert import mirror_advisor
    from tasks.mirror import mirror

    task = mirror.Mirror.__new__(mirror.Mirror)
    old = Image.new("L", (16, 16), 1)
    current = Image.new("RGB", (16, 16), (122, 122, 122))
    task._capture_bar_shot = lambda: current
    waits, observed = [], []
    auto = SimpleNamespace(screenshot=old, sleep=waits.append)

    def find(asset, **kw):
        assert auto.screenshot.mode == "L" and auto.screenshot.getpixel((0, 0)) == 122
        return asset.endswith("/" + scene)

    auto.find_element = find
    monkeypatch.setattr(mirror, "auto", auto)
    monkeypatch.setattr(mirror_advisor, "count_alive_sinners_from_bar", lambda shot, **kw: observed.append(shot) or 12)
    alive, source = task._read_settled_map_alive(wait_for_map=wait)
    assert alive == expected and source is current and auto.screenshot is old
    assert waits == delays and observed == [current] * reads


def test_roster_requires_distinct_partial_frames_and_never_reuses_a_stale_capture(monkeypatch):
    from module.expert import mirror_advisor
    from tasks.mirror import mirror

    task = mirror.Mirror.__new__(mirror.Mirror)
    old = object()
    auto = SimpleNamespace(screenshot=old, sleep=lambda _: None,
                           find_element=lambda asset, **kw: "legend_assets" in asset)
    monkeypatch.setattr(mirror, "auto", auto)
    camera = SimpleNamespace(take_screenshot_x11=lambda **kw: None, take_screenshot=lambda **kw: None)
    monkeypatch.setattr(mirror, "ScreenShot", camera)
    assert task._capture_bar_shot() is None
    frame = object()
    camera.take_screenshot = lambda **kw: frame
    monkeypatch.setattr(mirror_advisor, "count_alive_sinners_from_bar", lambda shot, **kw: 10)
    assert task._read_settled_map_alive(wait_for_map=True) == (None, frame)
    assert auto.screenshot is old


def _starlight_frame(digits):
    import numpy as np

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[34:53, 998:1018] = 70  # fading cost popup
    for i in range(digits):
        frame[35:58, 1045 - 11 * i : 1052 - 11 * i] = 184
    return frame


@pytest.mark.parametrize("read,expected", [
    (["771"], 771), (["1"], None), (["771", "1"], None), (["15771"], None),
    (["LL 1"], None), (["77I"], None), (["71%"], None), ([], None),
])
def test_map_starlight_rejects_overlay_or_incomplete_digits(monkeypatch, read, expected):
    from tasks.mirror import mirror

    def recognize(crop):
        assert crop.shape == (81, 123, 3)
        assert set(crop.ravel()) == {0, 184}
        return SimpleNamespace(txts=read)

    shot = _starlight_frame(3)
    monkeypatch.setattr(mirror, "ocr", SimpleNamespace(run=recognize))
    assert mirror.Mirror._map_starlight(shot) == expected
    assert shot[34, 998, 0] == 70
    shot[34:50, 998] = 184
    assert mirror.Mirror._map_starlight(shot) is None


@pytest.mark.parametrize("first,recheck,expected", [
    ("771", None, 771), ("1,100", None, 1100), ("1", "1", 1), ("0", "0", 0),
    ("710", "710", 710), ("710", "711", None), ("710", "771", None),
    ("710", "missing", None), ("710", "stale", None), ("710", "resized", None),
])
def test_map_starlight_only_reports_a_confirmed_drop(monkeypatch, first, recheck, expected):
    from module.expert.health_gate import FloorHealthGate
    from tasks.mirror import mirror

    gate = FloorHealthGate()
    gate.reset_floor(2, starlight=771)
    task = mirror.Mirror.__new__(mirror.Mirror)
    task.expert_advisor = SimpleNamespace(
        is_enabled=True, health_gate=gate, evaluate_floor_health=lambda floor: gate.evaluate_floor(floor).to_dict(),
    )
    task.floor = 2
    task.last_map_starlight = task.floor1_starlight = 771
    shot = _starlight_frame(len(first.replace(",", "")))
    task._capture_bar_shot = lambda: shot
    reads = iter([first, recheck])
    captures = []

    def capture(*, gray):
        captures.append(gray)
        return {"missing": None, "stale": shot, "resized": shot[::2]}.get(recheck, shot.copy())

    def recognize(crop):
        return SimpleNamespace(txts=[next(reads)] if crop.shape == (81, 123, 3) else [])

    monkeypatch.setattr(mirror, "ocr", SimpleNamespace(run=recognize))
    monkeypatch.setattr(mirror, "ScreenShot", SimpleNamespace(take_screenshot=capture))
    monkeypatch.setattr(mirror, "auto", SimpleNamespace(sleep=lambda _: None))
    hud = task._read_map_hud_telemetry()
    assert hud.get("starlight") == expected
    assert captures == ([] if recheck is None else [False])
    assert task.last_map_starlight == gate.starlight_latest == (771 if expected is None else expected)
    assert task.floor1_starlight == 771
    assert hasattr(task.expert_advisor, "last_health_halt") == (expected is not None and expected < 771)


def test_event_clock_requires_a_blank_panel_and_unambiguous_time(monkeypatch):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    frame = np.zeros((720, 1280), dtype=np.uint8)
    for token, result in [("00:00:09:02", 902), ("00:00:71:01", None), ("???", None)]:
        monkeypatch.setattr(ocr, "run", lambda crop: SimpleNamespace(txts=[token]))
        assert event_handling.intro_clock(frame) == result
    for tokens, result in [
        (["00:", "00:09:10"], 910), (["0O:00:07:42"], 742), (["00", "：00:05:00"], 500),
        (["00", "00:05:98"], 598), (["00:0018:23"], 1823), (["00:00:0O:12"], None),
        (["00:", "：00:06:68"], 668), (["00", "0014:47"], 1447), (["0O:00:15.71"], 1571),
        (["00:00:09:10", "00:00:09:11"], None), (["00:00:09:11", "REC"], None),
    ]:
        monkeypatch.setattr(ocr, "run", lambda crop: SimpleNamespace(txts=tokens))
        assert event_handling.intro_clock(frame) == result
    monkeypatch.setattr(ocr, "run", lambda crop: pytest.fail("no OCR with a visible panel"))
    frame[300:440, 800:1100] = 120
    assert event_handling.intro_clock(frame) is None
    assert event_handling.intro_clock(None) is None


@pytest.mark.parametrize("clock,arrives,expected", [
    ((510, 902), 32, None), ((510, 902), 100, 48), ((510, 510), 100, 32),
    ((510, None), 100, 32), ((900, 100), 100, 32),
])
def test_moving_event_can_wait_once_without_clicking_skip_or_returning_early(monkeypatch, clock, arrives, expected):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor = 2
    run.defense_for_solo = False
    run.event_total_time = run.event_times = 0
    run.progress_heartbeat = None
    returning, frames, waits, moves = [], [], [], []
    readings = iter(clock)

    def find(name, **kw):
        if name == "mirror/road_in_mir/legend_assets.png" and len(frames) >= arrives:
            return (12, 44)
        if name == "event/skip_assets.png":
            return (2264, 1296)
        return None

    def click(name, **kw):
        assert name != "event/skip_assets.png"
        return False

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        find_element=find, take_screenshot=lambda: frames.append(True) or True, screenshot=object(),
        click_element=click, mouse_to_blank=lambda **kw: moves.append(len(frames)),
    ))
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda image: next(readings))
    monkeypatch.setattr(mirror, "retry", lambda: mirror.auto.take_screenshot())
    monkeypatch.setattr(run, "_wait_for_event_transition",
                        lambda stamp, scale, *, result, allow_hint: waits.append((stamp, result)))
    monkeypatch.setattr(mirror, "back_init_menu", lambda: returning.append(len(frames)))
    run.event_handling()
    assert returning == ([] if expected is None else [expected])
    assert waits == ([(902, False)] if clock == (510, 902) else [])
    assert moves == [11]
    assert len(frames) == (expected or arrives)
    assert list(readings) == []


@pytest.mark.parametrize("case", ["ok", "panel", "margin", "low_score", "other", "weak", "confirm", "frozen"])
def test_intro_question_requires_clear_margin_known_header_and_clock(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    image = np.zeros((720, 1280), dtype=np.uint8)
    if case == "margin":
        image[160, 20] = 90
    if case == "panel":
        image[300:431, 800:1100] = 90
    labels = ["忧郁/嫉妒有利", "应该让谁去呢？"]
    if case == "confirm":
        labels.insert(0, "确认购买")
    if case == "other":
        labels[-1] = "要继续吗？"
    if case == "weak":
        labels[0] = "未知"
    monkeypatch.setattr(ocr, "run", lambda crop: SimpleNamespace(
        txts=labels, scores=[.89 if case == "low_score" else .98] * len(labels)))
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: None if case == "frozen" else 5215))
    assert event_handling.check_question(image) == (("应该让谁去呢？", "忧郁/嫉妒有利", 5215) if case == "ok" else None)


@pytest.mark.parametrize("heading,score,crop,valid", [
    ("茗必色欲/暴食有利", .84, "色欲/暴食有利", True),
    ("基必色欲/暴食有利", .84, "色欲/暴食有利", True),
    ("色欲/暴食有利", .98, "色欲/暴食有利", True),
    ("色欲/暴食有利", .98, "嫉妒/暴食有利", False),
    ("嫉妒/暴食有利", .88, "色欲/暴食有利", False),
    ("茗必色欲/暴食有利", .79, "色欲/暴食有利", False),
    ("确认色欲/暴食有利", .91, "色欲/暴食有利", False),
])
def test_mansion_check_needs_matching_printed_pair(monkeypatch, heading, score, crop, valid):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    reads = iter([SimpleNamespace(txts=[heading, "应该让谁完成?"], scores=[score, .99]),
                  SimpleNamespace(txts=[crop], scores=[.97])])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: 1484))
    result = event_handling.check_question(np.zeros((1440, 2560), dtype=np.uint8))
    assert result == (("应该让谁完成？", "色欲/暴食有利", 1484) if valid else None)


@pytest.mark.parametrize("case", ["ok", "typo", "title", "other", "weak", "timer", "extra", "occupied"])
def test_answer_prompt_needs_an_identical_separate_heading_and_clock(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    name = "谁将给出我们的答案？"
    pair = {"typo": "色欲/怠情有利", "other": "色欲/暴食有利"}.get(case, "色欲/怠惰有利")
    words = [pair, name]
    if case == "extra":
        words.insert(0, "是否")
    reads = iter([SimpleNamespace(txts=words, scores=[.98]*len(words)),
                  SimpleNamespace(txts=["谁去交谈？" if case == "title" else name],
                                  scores=[.93 if case == "weak" else .99])])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: None if case == "timer" else 1628))
    image = np.zeros((1440, 2560), dtype=np.uint8)
    if case == "occupied":
        image[540:920, 1580:2190] = 100
    assert event_handling.check_question(image) == ((name, pair, 1628) if case in {"ok", "typo"} else None)


@pytest.mark.parametrize("case", [
    "ok", "icon", "missing_rec", "wrong_pair", "different", "weak", "dark", "gutter", "panel",
    "timer", "purchase", "unrelated", "ambiguous", "unsafe", "wrong_location",
])
def test_unnamed_sinner_question_needs_both_readings_and_card(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    title = {"purchase": "应该让谁购买加成？", "unsafe": "应该让谁花费资源？",
             "unrelated": "要继续探索吗？"}.get(case, "应该让谁把它扯下？")
    pair = "暴怒/暴食有利"
    image = np.zeros((1440, 2560), dtype=np.uint8)
    if case != "dark":
        image[335:390, 1520:2260] = 170
    if case == "gutter":
        image[310:328, 2320:2330] = 165
    if case == "panel":
        image[575:920, 1540:2250] = 92

    def recognize(crop):
        text = {
            860: [("必" if case == "icon" else "")+pair, title],
            110: ["RE" if case == "missing_rec" else "REC"],
            520: ["应该让谁把它拿起？" if case == "different" else title],
            335: ["暴怒/嫉妒有利" if case == "wrong_pair" else pair],
        }[crop.shape[1]]
        if case == "ambiguous" and crop.shape[1] == 860:
            text.append(title)
        if case == "wrong_location" and crop.shape[1] == 335:
            text = [title]
        score = .94 if case == "weak" and crop.shape[1] == 520 else .99
        return SimpleNamespace(txts=text, scores=[score]*len(text))

    monkeypatch.setattr(ocr, "run", recognize)
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: None if case == "timer" else 1902))
    assert event_handling.check_question(image) == ((title, pair, 1902) if case in {"ok", "icon"} else None)


@pytest.mark.parametrize("case", [
    "clean", "large", "medium", "small", "wrong_pair", "different", "prefix", "weak", "dim",
    "purchase", "extra", "misplaced", "bad_boxes", "no_clock", "no_rec", "busy",
])
def test_dispatch_question_needs_matching_printed_names_and_timer(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560), np.uint8)
    frame[338:378, 1532:2242] = 170 if case != "dim" else 80
    if case == "busy":
        frame[555:915, 1500:2200] = 120
    title, pair = "谁将被派上前去？", "暴食/色欲有利"
    joined = {"clean": pair, "medium": "必餐"+pair, "small": "必茗暴食/色饮有利",
              "prefix": "其他"+pair, "purchase": "购买"+pair}.get(case, "慧"+pair)

    def recognize(crop):
        width = crop.shape[1]
        if width == 860:
            boxes = np.zeros((2, 4, 2))
            boxes[0] = [(225, 62), (649, 62), (649, 121), (225, 121)]
            if case == "misplaced":
                boxes[0, :, 0] += 80
            if case == "bad_boxes":
                boxes[0, 0, 1] = np.nan
            score = {"clean": .99, "medium": .799, "weak": .78}.get(case, .85)
            words = [joined, title] if case != "extra" else ["另选", joined, title]
            return SimpleNamespace(txts=words, scores=[score]+[.98]*(len(words)-1), boxes=boxes)
        word = {110: "OREC" if case == "no_rec" else "REC",
                520: "谁将被派出去？" if case == "different" else title,
                335: "暴食/嫉妒有利" if case == "wrong_pair" else pair}[width]
        return SimpleNamespace(txts=[word], scores=[.99])

    monkeypatch.setattr(ocr, "run", recognize)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda _: None if case == "no_clock" else 983))
    expected = (title, pair, 983) if case in ("clean", "large", "medium", "small") else None
    assert e.check_question(frame) == expected
    if expected:
        assert not e.question_advanced(expected, expected)
        assert e.question_advanced(expected, (title, pair, 1186))


@pytest.mark.parametrize("title,state", [
    (title, state)
    for title in ("让哪位罪人追击？", "让谁来拥抱呢？", "应该让谁来安慰它？", "应该让谁阅读？")
    for state in ("separate", "merged", "token", "wrong_area", "weak", "literal", "bad_box", "joined_elsewhere",
                  "missing_rec", "different", "wrong_pair", "busy", "purchase", "missing_time", "extra",
                  "tea", "swapped")
] + [(title, state) for title in ("让谁来拥抱呢？", "应该让谁来安慰它？", "应该让谁阅读？")
     for state in ("shifted_pair", "shifted_question")])
def test_paired_icons_recheck_both_printed_fields(monkeypatch, state, title):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560), np.uint8)
    frame[338:378, 1532:2242] = 170
    if state == "busy":
        frame[550:920, 1550:2210] = 140
    hug = title in ("让谁来拥抱呢？", "应该让谁阅读？")
    comfort = title == "应该让谁来安慰它？"
    pair = "色欲/傲慢有利" if comfort else "暴食/傲慢有利"

    def recognize(crop):
        width = crop.shape[1]
        if width == 860:
            merged = state in ("merged", "joined_elsewhere")
            noise = "基业" if comfort else "必业" if hug else "沙业"
            if state == "swapped":
                noise = "沙业" if hug else "必业"
            if state == "tea":
                noise = "茶茶"
            terms = ["必业"+pair, title] if merged else [noise, pair, title]
            scores = [.943, .98] if merged else [.53, .98, .98]
            if state == "extra":
                terms.insert(0, "另一个选项")
                scores.insert(0, .97)
            if state in ("purchase", "token"):
                terms[0] = "购买" if state == "purchase" else "另选"
            if state == "literal":
                scores[0] = .99
            boxes = np.zeros((len(terms), 4, 2))
            right = 650 if merged else 341
            boxes[0] = [(227, 64), (right, 64), (right, 118), (227, 118)]
            if merged and title == "应该让谁阅读？":
                boxes[1] = [(298, 160), (548, 160), (548, 202), (298, 202)]
            if not merged:
                boxes[1] = [(350, 69), (645, 69), (645, 114), (350, 114)]
                boxes[2] = [(298, 161), (546, 164), (546, 203), (298, 200)]
                if comfort:
                    boxes[2] = [(260, 163), (585, 163), (585, 201), (260, 201)]
                if state in ("shifted_pair", "shifted_question"):
                    boxes[1 if state == "shifted_pair" else 2, :, 1] += 60
            if state in ("wrong_area", "joined_elsewhere"):
                boxes[0, :, 0] += 75
            if state == "bad_box":
                boxes[0, 0, 1] = np.nan
            return SimpleNamespace(txts=terms, scores=scores, boxes=boxes)
        word = {88: "RE" if state == "missing_rec" else "REC",
                520: "让哪位罪人靠近？" if state == "different" else title,
                328: "暴怒/傲慢有利" if state == "wrong_pair" else pair}[width]
        return SimpleNamespace(txts=[word], scores=[.94 if state == "weak" and width == 328 else .99])

    monkeypatch.setattr(ocr, "run", recognize)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda _: None if state == "missing_time" else 1378))
    allowed = state == "separate" or (not comfort and (state == "tea" or (title != "让谁来拥抱呢？" and state == "merged")))
    assert e.check_question(frame) == ((title, pair, 1378) if allowed else None)


@pytest.mark.parametrize("title,pair", [
    ("应该让谁完成？", "色欲/忧郁有利"), ("应该让谁上前？", "暴怒/忧郁有利"),
    ("应该让谁完成？", "暴食/忧郁有利"),
])
@pytest.mark.parametrize("case", [
    "ok", "no_clock", "wrong_rec", "wrong_title", "extra", "wrong_affinity", "low", "offset", "covered",
    "different_pair", "dark", "button", "frozen",
])
def test_extended_affinity_questions_verify_the_card_and_clock(monkeypatch, title, pair, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560), np.uint8)
    if case != "dark":
        frame[338:378, 1532:2242] = 170
    if case == "button":
        frame[530:728, 1500:1660] = 175
    if case == "covered":
        frame[303:326, 1406:1420] = 72
    heading = ["色欲/暴食有利" if case == "different_pair" and title == "应该让谁完成？"
               else "错误/有利" if case == "different_pair" else pair, title]
    boxes = np.array([[(351, 68), (645, 68), (645, 115), (351, 115)],
                      [(298, 161), (546, 161), (546, 202), (298, 202)]])
    if case == "offset":
        boxes[0, :, 0] += 50
    if case == "extra":
        heading.insert(0, "购买")

    def read(crop):
        width = crop.shape[1]
        if width == 860:
            return SimpleNamespace(txts=heading, scores=[.99]*len(heading), boxes=boxes)
        if width == 520:
            word = "应该让谁阅读？" if case == "wrong_title" else title
        elif width < 160:
            word = "RE" if case == "wrong_rec" else "REC"
        else:
            word = "暴食/色欲有利" if case == "wrong_affinity" else pair
        return SimpleNamespace(txts=[word], scores=[.84 if case == "low" else .99])

    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda _: None if case == "no_clock" else 1481))
    result = e.check_question(frame)
    if case in ("ok", "frozen"):
        assert result == (title, pair, 1481)
        assert not e.question_advanced(result, result)
        assert not e.question_advanced(result, (title, pair, 1480))
        assert e.question_advanced(result, (title, pair, 1519))
    else:
        assert result is None


@pytest.mark.parametrize("case", [
    "ok", "no_rec", "lost_letter", "covered", "no_glare", "shifted_heading", "caption", "different_pair",
    "extra", "weak", "other", "frozen", "rec_only", "digits_only", "shake_only", "popup",
])
def test_completed_question_in_glare_needs_all_letters_and_independent_motion(monkeypatch, case):
    import cv2
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    title = "应该让谁完成？"
    pair = "暴食/嫉妒有利"
    heading = ["必姿"+pair, title]
    if case == "extra":
        heading.insert(0, "购买")
    if case == "other":
        heading[0] = "未知"+pair
    boxes = np.array([[(224, 60), (650, 60), (650, 120), (224, 120)],
                      [(298, 161), (546, 161), (546, 202), (298, 202)]])
    if case == "shifted_heading":
        boxes[0, :, 0] -= 35

    def read(crop):
        width = crop.shape[1]
        if width == 860:
            return SimpleNamespace(txts=heading, scores=[.84]+[.99]*(len(heading)-1), boxes=boxes)
        word = {520: "应该让谁上前？" if case == "caption" else title,
                335: "暴食/傲慢有利" if case == "different_pair" else pair}.get(width, "")
        return SimpleNamespace(txts=[word], scores=[.86 if case == "weak" else .99])

    def shot(second):
        frame = np.zeros((1440, 2560), np.uint8)
        frame[338:378, 1532:2242] = 170 if case != "covered" else 60
        if case == "popup":
            frame[607:886, 1500:1870] = 120
        dx = 10 if second else 0
        frame[242:322, 273+dx:400+dx] = 230 if case != "no_glare" else 20
        frame[230:330, 1100+dx:1260+dx] = 200
        frame[260:310, 1110+dx:1176+dx] = 228
        glyphs = cv2.resize(np.asarray(e.REC_LETTERS, np.float32), (51, 23), interpolation=cv2.INTER_CUBIC)
        if case == "lost_letter":
            glyphs[:, 34:] = 0
        if case != "no_rec":
            frame[271:294, 1182+dx:1233+dx] = 200+glyphs*20
        if second and case in ("ok", "digits_only"):
            frame[270:296, 340+dx:382+dx] = 223
        if second and case in ("ok", "rec_only"):
            frame[275:296, 1126+dx:1175+dx] = 223
        return frame

    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda *_: None))
    a = e.check_question(shot(False))
    b = e.check_question(shot(case != "frozen"))
    if case in ("ok", "digits_only", "rec_only", "frozen", "shake_only"):
        assert a is not None and b is not None and a[:2] == b[:2] == (title, pair)
        assert not e.question_advanced(a, a)
        assert e.question_advanced(a, b) == (case == "ok")
    else:
        assert a is None and b is None


@pytest.mark.parametrize("case", ["ok", "masked", "narrow", "other", "wrong", "weak", "split", "clock", "unknown"])
def test_choice_requires_exact_ink_and_independent_weak_pair(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    name = "该如何抉择？"
    pair = "忧郁/怠惰有利"
    labels = [pair, "该如何扶择？" if case in {"masked", "weak"} else name]
    if case == "unknown":
        labels.insert(0, "购买")
    reads = [SimpleNamespace(txts=labels, scores=[.87 if case in {"narrow", "other"} else .92, .88])]
    if case in {"narrow", "other"}:
        reads.append(SimpleNamespace(txts=[pair if case == "narrow" else "色欲/怠惰有利"], scores=[.95]))
    reads.append(SimpleNamespace(txts=["该如何快择？" if case == "wrong" else name],
                                 scores=[.91 if case == "weak" else .97]))
    monkeypatch.setattr(ocr, "run", lambda _: reads.pop(0))
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: None if case == "clock" else 3291))
    image = np.zeros((1440, 2560), dtype=np.uint8)
    if case == "split":
        image[540:860, 1520:2040] = 100
    observed = event_handling.check_question(image)
    assert observed == ((name, pair, 3291) if case in {"ok", "masked", "narrow"} else None)


@pytest.mark.parametrize("case", [
    "ok", "joined", "weak", "split_pair", "other", "partial", "punctuation", "order", "timer", "taken", "modal",
])
def test_bilingual_pride_check_requires_all_english_words_and_chinese_affinity(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    name = "Who will help the child?"
    wide = ["傲慢有利", "Whowillhelp the child?" if case == "joined" else name]
    if case == "modal":
        wide.insert(0, "购买")
    words = {"partial": ["Who"], "punctuation": ["Who will", "help the child"],
             "order": ["child?", "will help the", "Who"]}.get(case, ["Who", "will help the", "child?"])
    pair = {"other": ["色欲有利"], "split_pair": ["傲慢", "有利"]}.get(case, ["傲慢有利"])
    reads = iter([SimpleNamespace(txts=wide, scores=[.98, .92]),
                  SimpleNamespace(txts=words, scores=[.89 if case == "weak" else .91]*len(words)),
                  SimpleNamespace(txts=pair, scores=[.99]*len(pair))])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: None if case == "timer" else 1693))
    image = np.zeros((1440, 2560), dtype=np.uint8)
    if case == "taken":
        image[566:944, 1560:2190] = 84
    assert event_handling.check_question(image) == ((name, "傲慢有利", 1693) if case in {"ok", "joined"} else None)


@pytest.mark.parametrize("case", ["ok", "typo", "bad_title", "wrong", "weak", "no_clock", "unknown", "occupied"])
def test_single_affinity_question_needs_separate_title_and_affinity(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    words = ["茗色饮有利", "让哪位罪人止前？" if case == "typo" else "让哪位罪人上前？"]
    if case == "unknown":
        words.insert(0, "确认")
    reads = iter([SimpleNamespace(txts=words, scores=[.98]*len(words)),
                  SimpleNamespace(txts=["让哪位罪人止前？" if case == "bad_title" else "让哪位罪人上前？"], scores=[.98]),
                  SimpleNamespace(txts=["暴食有利" if case == "wrong" else "色欲有利"],
                                  scores=[.94 if case == "weak" else .99])])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: None if case == "no_clock" else 3812))
    frame = np.zeros((1440, 2560), dtype=np.uint8)
    if case == "occupied":
        frame[540:920, 1530:2200] = 100
    found = event_handling.check_question(frame)
    assert found == (("让哪位罪人上前？", "色欲有利", 3812) if case in {"ok", "typo"} else None)


@pytest.mark.parametrize("value,score,valid", [
    ("嫉妒/暴食有利", .94, True), ("嫉妒/暴食有利", .86, False),
    ("嫉妒/色欲有利", .99, False), ("嫉炉/暴食有利", .99, False), ("有利", .99, False),
])
def test_weak_icon_row_must_be_corroborated_without_the_symbol(monkeypatch, value, score, valid):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    reads = iter([SimpleNamespace(txts=["必嫉炉/暴食有利", "应该让谁去呢？"], scores=[.86, .99]),
                  SimpleNamespace(txts=[value], scores=[score])])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: 725))
    result = event_handling.check_question(np.zeros((1440, 2560), dtype=np.uint8))
    assert result == (("应该让谁去呢？", value, 725) if valid else None)


@pytest.mark.parametrize("height,heading,score", [
    (1440, "必嫉妒/暴食有利", .8772), (1080, "每必嫉妒/暴食有利", .84881), (720, "必嫉炉/暴食有利", .91041),
])
@pytest.mark.parametrize("case", [
    "ok", "frozen", "back", "missing", "weak", "different first", "different second", "typo", "extra", "weak title",
])
def test_gear_event_requires_the_printed_pair_and_advancing_clock(monkeypatch, height, heading, score, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((height, height * 16 // 9), dtype=np.uint8)
    times = iter([412, {"frozen": 412, "back": 385, "missing": None}.get(case, 432)])
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda _: next(times)))

    def recognize(crop):
        if crop.shape[1] > 400:
            words = [heading, "应该让谁去呢？"]
            scores = [score, .92 if case == "weak title" else .99]
            if case == "extra":
                words.insert(0, "其他")
                scores.insert(0, .99)
            return SimpleNamespace(txts=words, scores=scores)
        assert crop.shape == (118, 327, 3)
        pair = {"different first": "怠惰/暴食有利", "different second": "嫉妒/傲慢有利",
                "typo": "嫉炉/暴食有利"}.get(case, "嫉妒/暴食有利")
        return SimpleNamespace(txts=[pair], scores=[.89 if case == "weak" else .92])

    monkeypatch.setattr(ocr, "run", recognize)
    prev, current = e.check_question(frame), e.check_question(frame)
    if case == "ok":
        assert current == ("应该让谁去呢？", "嫉妒/暴食有利", 432)
    assert bool(prev and current and e.question_advanced(prev, current)) == (case == "ok")


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("case", ["ok", "no_arrow", "rectangle", "side", "margin", "partial", "confirm", "weak", "clock"])
def test_narration_requires_triangle_empty_side_and_finished_text(monkeypatch, height, case):
    import cv2
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    image = np.zeros((1440, 2560), dtype=np.uint8)
    if case != "no_arrow":
        cv2.fillConvexPoly(image, np.array([[1216, 996], [1243, 996], [1229, 1019]]), 212)
    if case == "rectangle":
        image[996:1020, 1216:1244] = 212
    if case == "side":
        image[240:320, 1600:1700] = 100
    if case == "margin":
        image[300:324, 30:49] = 65
    text = "骑士伸出手来，在她冰冷的触摸之下，难以忍受的悲伤如潮水般涌来。"
    if case == "partial":
        text = text[:-1]
    if case == "confirm":
        text = "是否确认放弃当前探索并退出。"
    results = iter([SimpleNamespace(txts=None, scores=None),
                    SimpleNamespace(txts=[text], scores=[.80 if case == "weak" else .98])])
    monkeypatch.setattr(ocr, "run", lambda _: next(results))
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: None if case == "clock" else 556))
    got = event_handling.check_question(cv2.resize(image, (height * 16 // 9, height)))
    assert got == ((text, "narration", 556) if case == "ok" else None)


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("case", ["ok", "full", "triangle", "partial", "other", "extra", "dim", "short",
                                  "block", "side", "weak", "no_clock", "confirm"])
def test_chicken_dance_needs_both_complete_text_and_six_terminal_dots(monkeypatch, height, case):
    import cv2
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    frame = np.zeros((1440, 2560), dtype=np.uint8)
    for x in range(566, 615, 9):
        frame[937:941, x:x+4] = 90 if case == "dim" else 202
    if case == "triangle":
        cv2.fillConvexPoly(frame, np.array([[1216, 996], [1243, 996], [1229, 1019]]), 212)
    if case == "short":
        frame[937:941, 610:615] = 0
    if case == "block":
        frame[937:941, 566:615] = 212
    if case == "side":
        frame[220:310, 1610:1700] = 110
    words = ["闪耀的灯光照射着一片嘈杂的地方。", "似乎正在举办一场鸡群的舞会", "这是探戈啊。",
             "看着它们那像是跳舞又像是摔的动作，注意到其中一只鸡身上流出", "了酱汁。", "它似乎并没有注意到这一点"]
    if case == "full":
        words[3] = words[3].replace("摔", "摔跤")
    if case == "partial":
        words[-1] = words[-1][:-1]
    if case == "other":
        words[1] = "这是另外一段叙述。"
    if case == "extra":
        words[2] += "。"
    if case == "confirm":
        words[-1] = "是否确认退出。"
    reads = iter([SimpleNamespace(txts=None, scores=None),
                  SimpleNamespace(txts=words, scores=[.93 if case == "weak" else .98] * 6)])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: None if case == "no_clock" else 224))
    got = event_handling.check_question(cv2.resize(frame, (height * 16 // 9, height)))
    assert got == (("".join(words), "narration", 224) if case in {"ok", "full", "triangle"} else None)


@pytest.mark.parametrize("case", [
    "ok", "colon", "weak", "partial", "extra", "other", "wrong_title", "no_rec", "unrelated",
    "wrong_affinity", "occluded", "offset", "range", "different_clock",
])
def test_snow_gift_fallback_requires_heading_rec_and_complete_moving_digits(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560), np.uint8)
    frame[338:378, 1532:2242] = 170
    if case == "occluded":
        frame[300:340, 1402:1444] = 250
    question = "让哪位罪人带上礼物？"
    affinity = "怠情/暴食有利"
    boxes = np.array([[(280, 63), (648, 63), (648, 118), (280, 118)],
                      [(241, 161), (604, 161), (604, 201), (241, 201)]])
    if case == "offset":
        boxes[1, :, 0] += 50

    def recognize(crop):
        width = crop.shape[1]
        if width == 860:
            return SimpleNamespace(txts=["怠情/色欲有利" if case == "unrelated" else affinity,
                                         "让谁去交谈？" if case == "other" else question],
                                   scores=[.94, .99], boxes=boxes)
        words = {
            520: "应该让谁完成？" if case == "wrong_title" else question,
            335: "色欲/暴食有利" if case == "wrong_affinity" else affinity,
            110: "RE" if case == "no_rec" else "REC",
            138: "06.80" if case == "different_clock" else "06:8",
            150: {"partial": "06:8", "colon": "06:80", "range": "60:50"}.get(case, "06.70"),
        }
        tokens = [words[width]]
        if case == "extra" and width == 150:
            tokens.append("0")
        return SimpleNamespace(txts=tokens, scores=[.79 if case == "weak" and width == 150 else .99]*len(tokens))

    monkeypatch.setattr(ocr, "run", recognize)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda _: None))
    result = e.check_question(frame)
    if case in ("ok", "colon", "different_clock"):
        assert result == (question, affinity, 670 if case == "ok" else 680)
    else:
        assert result is None


def test_real_three_sin_choice_and_typo_dispatch_intros(monkeypatch):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560), np.uint8)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda _: 1458))
    # 1. Three-sin "该如何抉择？" (2026-12-19 F2/F5 timeout capture)
    reads = iter([
        SimpleNamespace(txts=["嫉妒/暴食/怠情有利", "该如何抉择？"], scores=[0.944, 0.877]),
        SimpleNamespace(txts=["该如何抉择？"], scores=[0.963]),
    ])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    assert e.check_question(frame) == ("该如何抉择？", "嫉妒/暴食/怠情有利", 1458)

    # 2. "让哪位罪人止前？" with "怠情/暴食有利" (2026-12-19 F5 timeout capture)
    reads = iter([
        SimpleNamespace(txts=["怠情/暴食有利", "让哪位罪人止前？"], scores=[0.948, 0.930]),
        SimpleNamespace(txts=["让哪位罪人上前？"], scores=[0.988]),
    ])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    assert e.check_question(frame) == ("让哪位罪人上前？", "怠情/暴食有利", 1458)

    # 3. Unrelated affinity must stay rejected
    reads = iter([
        SimpleNamespace(txts=["暴怒/色欲有利", "让哪位罪人止前？"], scores=[0.948, 0.930]),
    ])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    assert e.check_question(frame) is None


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("case", ["ok", "other", "rec", "weak", "seconds", "partial", "extra", "range", "missing"])
def test_gift_question_needs_rec_and_all_changing_digits(monkeypatch, height, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling

    frame = np.zeros((height, height * 16 // 9), dtype=np.uint8)
    label = "让哪位罪人带上礼物？"
    heading = "让谁去交谈？" if case == "other" else label
    reads = iter([
        SimpleNamespace(txts=["怠惰/暴食有利", heading], scores=[.94, .98]),
        SimpleNamespace(txts=["RE" if case == "rec" else "REC"], scores=[.93 if case == "weak" else .99]),
        SimpleNamespace(txts={"partial": ["4.87"], "extra": ["04.87", "1"], "range": ["60.00"],
                              "missing": None}.get(case, ["04.87"]), scores=[.78 if case == "seconds" else .86]),
    ])
    monkeypatch.setattr(type(event_handling), "intro_clock", staticmethod(lambda _: None))
    monkeypatch.setattr(ocr, "run", lambda patch: next(reads))
    got = event_handling.check_question(frame)
    assert got == ((label, "怠惰/暴食有利", 487) if case == "ok" else None)


@pytest.mark.parametrize("case", [
    "ok", "color", "margin", "panel", "extra", "weak", "story", "fragment", "confirm",
    "frozen", "timer only", "REC only", "changed scene",
])
def test_hunter_question_requires_full_idle_story_and_two_moving_areas(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560, 3) if case == "color" else (1440, 2560), dtype=np.uint8)
    if case == "panel":
        frame[540:920, 1530:2200] = 100
    if case == "margin":
        frame[321, 34] = 100
    heading = ["傲慢有利", "应该让谁上前?"]
    if case in ("extra", "confirm"):
        heading.insert(0, "确认" if case == "confirm" else "文字")
    story = list(e.HUNTER_LINES)
    if case == "fragment":
        story[1] = story[1][:-1]
    reads = [SimpleNamespace(txts=heading, scores=[.90 if case == "weak" else .99] * len(heading)),
             SimpleNamespace(txts=story, scores=[.98, .94 if case == "story" else .99])]
    results = iter(reads * 2)
    monkeypatch.setattr(ocr, "run", lambda _: next(results))
    first = e.check_question(frame)
    if case in ("panel", "margin", "confirm", "extra", "weak", "fragment", "story"):
        assert first is None
        return
    assert first[:2] == e.HUNTER_QUESTION
    if case not in ("frozen", "REC only"):
        frame[242:322, 273:400] = 85 if case == "changed scene" else 11
    if case not in ("frozen", "timer only"):
        frame[255:306, 1120:1180] = 5
    assert e.question_advanced(first, e.check_question(frame)) == (case in ("ok", "color"))


@pytest.mark.parametrize("case", ["ok", "partial", "foreign", "weak", "short", "extra", "broken_arrow"])
def test_needle_page_without_triangle_needs_the_full_two_lines(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560), dtype=np.uint8)
    frame[680:711, 156:814] = 206
    frame[726:758, 156:810 if case == "short" else 882] = 206
    if case == "extra":
        frame[800:830, 156:230] = 206
    if case == "broken_arrow":
        frame[1005:1010, 1220:1225] = 206
    words = list(e.NEEDLE_LINES)
    if case == "partial":
        words[-1] = words[-1][:-1]
    if case == "foreign":
        words[-1] = "其余文字也有句号。"
    reads = iter([SimpleNamespace(txts=None), SimpleNamespace(txts=words, scores=[.99, .91 if case == "weak" else .98])])
    monkeypatch.setattr(ocr, "run", lambda _: next(reads))
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda _: 340))
    result = e.check_question(frame)
    assert result == (("".join(words), "narration", 340) if case == "ok" else None)


@pytest.mark.parametrize("case", ["ok", "late", "frozen", "changed", "backward", "missing", "choices", "unverified",
                                  "needle", "needle_same", "needle_other", "needle_reset",
                                  "two_pages", "no_choice", "unchanged", "timer_reset", "different_kind", "unstable"])
def test_event_advances_one_verified_question_without_escape_or_repeating(monkeypatch, case):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 5, None, False
    run.event_total_time = run.event_times = 0
    shots, clicks = [], []
    pages = case in {"two_pages", "no_choice", "unchanged", "timer_reset", "different_kind", "unstable"}

    def find(name, **kw):
        if name == "mirror/road_in_mir/legend_assets.png" and len(shots) == 27:
            return (10, 12)
        if name == "event/choices_assets.png" and case == "choices":
            return (22, 12)
        if pages and case != "no_choice" and name == "event/select_to_gain_ego.png" and len(shots) == 10:
            return [(1500, 400)]
        if name == "event/skip_assets.png" and not (case == "unverified" and "threshold" in kw):
            return (2264, 1296)
        return None

    def question(_):
        i = len(shots)
        if case.startswith("needle"):
            if i < 10 or case == "needle_same":
                return "".join(mirror.event_handling.NEEDLE_LINES), "narration", 1000 + i
            if case == "needle_other":
                return "其他问题？", "色欲有利", 1000 + i
            return (*mirror.event_handling.NEEDLE_QUESTION, i if case == "needle_reset" else 1000 + i)
        if pages:
            if i < 10 or case == "unchanged":
                return "前一页。", "narration", 1000 + i
            if case == "different_kind":
                return "应该让谁去呢？", "忧郁/嫉妒有利", 1000 + i
            return ("变化。" if case == "unstable" and i % 2 else "后一页。",
                    "narration", i if case == "timer_reset" else 1000 + i)
        if case == "missing" or (case == "late" and i < 20):
            return None
        heading = "让谁去交谈？" if case == "changed" and i % 2 else "应该让谁去呢？"
        return heading, "忧郁/嫉妒有利", 1000 + (0 if case == "frozen" else -i if case == "backward" else i)

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        screenshot=object(), find_element=find, click_element=lambda *a, **kw: False, mouse_to_blank=lambda **kw: None,
        mouse_click=lambda *a: None,
        mouse_click_blank=lambda **kw: clicks.append((len(shots), kw))))
    monkeypatch.setattr(mirror, "retry", lambda: shots.append(True))
    monkeypatch.setattr(mirror, "back_init_menu", lambda: pytest.fail("do not open the pause menu"))
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror.event_handling, "check_question", question)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    run.event_handling()
    expected = {"ok": [8], "late": [25], "two_pages": [8, 26]}.get(case, [8] if pages else [])
    if case.startswith("needle"):
        expected = [8, 13] if case == "needle" else [8]
    assert clicks == [(n, {"coordinate": (35, 315), "times": 1}) for n in expected]


@pytest.mark.parametrize("stage", ["question", "result"])
@pytest.mark.parametrize("case", [
    "ok", "frozen", "clock", "lamp", "jump", "weak", "wrong pair", "wrong page", "wrong rec", "mixed",
    "bright", "covered", "conflict", "wrong number", "marker", "changed", "unknown pair", "confirm",
])
def test_prayer_rec_needs_the_exact_page_and_independent_movement(monkeypatch, stage, case):
    import numpy as np
    from PIL import Image

    from module.ocr import ocr
    from tasks.event import event_handling as e

    question = stage == "question"
    a = np.zeros((1440, 2560), dtype=np.uint8)
    a[242:322, 273:400 if case == "bright" else 351] = 225
    a[338:378, 1532:1574] = a[338:378, 2200:2242] = 190
    if question:
        if case == "covered":
            a[550:910, 1480:2160] = 99
    else:
        a[742:780, 1990:2110] = 90 if case == "covered" else 212
    b = a.copy()
    if case not in ("clock", "frozen"):
        b[242:322, 273:400] += 7
    if case not in ("lamp", "frozen"):
        b[248:290, 1155:1178] = 29 if case == "jump" else 6

    def recognize(crop):
        width = crop.shape[1]
        values = {
            860: ["慧暴食/色欲有利", e.PRAYER_QUESTION[0]],
            99: ["RE" if case == "wrong rec" else "REC"],
            335: ["暴食/傲慢有利" if case == "wrong pair" else e.PRAYER_QUESTION[1]],
            520: ["让谁去交谈？" if case == "wrong page" else e.PRAYER_QUESTION[0]],
            722: ["判定阈值", "结果", "10个", "8" if case == "conflict" else "14", "判定成功"],
            147: ["11" if case == "wrong number" else "10"],
            1184: ["别的文字"] if case == "wrong page" else list(e.PRAYER_LINES),
        }[width]
        if case == "confirm" and width in (860, 722):
            values.append("确认")
        if case == "unknown pair" and width == 335:
            values = []
        scores = [(.88 if width == 99 and case == "weak" else .99)] * len(values)
        if width == 860:
            scores[0] = .86
        return SimpleNamespace(txts=values, scores=scores)

    monkeypatch.setattr(ocr, "run", recognize)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda *a, **kw: None))
    monkeypatch.setattr(type(e), "_page_marker", staticmethod(lambda *_: case != "marker"))
    read = e.check_question if question else e.completed_roll
    first, second = read(Image.fromarray(a)), read(Image.fromarray(b))
    if case == "mixed":
        second = (*second[:2], 455, *second[3:])
    if case == "changed":
        second = (second[0], "other", *second[2:])
    changed = e.question_advanced if question else e.roll_advanced
    expected = case == "ok" or (question and case in ("conflict", "wrong number", "marker"))
    assert bool(first and second and changed(first, second)) == expected


@pytest.mark.parametrize("case", ["ok", "frozen", "clock", "rec", "bright", "weak", "wrong", "different",
                                  "obscured", "occupied", "confirm", "mixed", "jump"])
def test_bright_dialogue_needs_fixed_prompt_and_two_moving_regions(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560), dtype=np.uint8)
    if case != "bright":
        frame[242:322, 273:400] = 225
    if case == "occupied":
        frame[550:910, 1480:2160] = 99
    following = frame.copy()
    if case not in ("frozen", "clock"):
        following[242:322, 273:400] += 8
    if case not in ("frozen", "rec"):
        following[255:306, 1120:1180] += 32 if case == "jump" else 8

    def recognize(crop):
        values = {
            860: ["忧郁/傲慢有利", "让谁去交谈？"],
            110: ["RE" if case == "obscured" else "REC"],
            120: ["00:0"],
            335: ["忧郁/嫉妒有利" if case == "wrong" else "忧郁/傲慢有利"],
        }[crop.shape[1]]
        if crop.shape[1] == 860 and case == "confirm":
            values.insert(0, "确认")
        score = .89 if case == "weak" and crop.shape[1] == 120 else .98
        return SimpleNamespace(txts=values, scores=[score]*len(values))

    monkeypatch.setattr(ocr, "run", recognize)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda _: None))
    previous = e.check_question(frame)
    current = e.check_question(following)
    if case == "mixed":
        current = (*previous[:2], 812)
    if case == "different":
        current = ("应该让谁去呢？", *current[1:])
    assert bool(previous and current and e.question_advanced(previous, current)) == (case == "ok")


@pytest.mark.parametrize("case", [
    "ok", "missing_word", "weak", "wrong_affinity", "rec", "panel", "dim", "timer", "lamp", "jump", "extra",
])
def test_teaching_requires_the_complete_lit_bilingual_prompt_and_two_moving_regions(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560), dtype=np.uint8)
    frame[242:322, 273:372] = 230
    frame[338:378, 1532:2242] = 105 if case == "dim" else 169
    if case == "panel":
        frame[620:900, 1510:2200] = 165
    next_frame = frame.copy()
    if case != "timer":
        next_frame[242:322, 153:256] = 10
    if case != "lamp":
        next_frame[248:290, 1155:1178] = 36 if case == "jump" else 6

    def read(patch):
        words = {
            860: ["必暴食有利", e.TEACHING_QUESTION[0]],
            245: ["暴怒有利" if case == "wrong_affinity" else "暴食有利"],
            774: ["Who will", "put his teaching", "into", "practice?"],
            99: ["RE" if case == "rec" else "REC"],
        }[patch.shape[1]]
        if patch.shape[1] == 774 and case == "missing_word":
            words.pop(2)
        if patch.shape[1] == 860 and case == "extra":
            words.insert(0, "确认")
        return SimpleNamespace(txts=words, scores=[.82 if case == "weak" else .98]*len(words))

    monkeypatch.setattr(ocr, "run", read)
    previous, current = map(e.check_question, (frame, next_frame))
    assert bool(previous and current and e.question_advanced(previous, current)) == (case == "ok")


@pytest.mark.parametrize("case", ["ok", "conflict", "no_lamp", "no_timer", "wrong_score", "story_dark",
                                  "changed_story", "no_continue", "unrelated", "unselected"])
def test_teaching_only_advances_verified_stages_once(monkeypatch, case):
    import numpy as np

    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 5, None, False
    run.event_total_time = run.event_times = 0
    e = mirror.event_handling
    state = SimpleNamespace(i=0)
    clicks = []

    def motion(stage):
        delta = 6 if state.i % 2 == 0 else 0
        return tuple(np.full((20, 20), 0 if stage == "roll" and case == skip else delta, np.uint8)
                     for skip in ("no_timer", "no_lamp"))

    def roll(_, *, teaching=False):
        if not teaching:
            return None
        return ("10", "12" if case == "wrong_score" and state.i % 2 else "11", motion("roll"), False)

    def story(_):
        return ("a" if case == "changed_story" and state.i % 2 else "b", "teaching_story",
                motion("story"), case != "story_dark" and state.i % 2 == 0)

    def find(name, **kwargs):
        if name == "event/perform_the_check_feature_assets.png":
            return state.i == 9 and case != "unselected"
        if name == "event/skip_assets.png":
            return (2264, 1296)
        return name == "mirror/road_in_mir/legend_assets.png" and state.i == 29

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        find_element=find, screenshot=object(), mouse_to_blank=lambda **kw: None,
        click_element=lambda name, **kw: name == "event/continue_assets.png" and state.i == 18 and case != "no_continue",
        mouse_click_blank=lambda **kw: clicks.append((state.i, kw))))
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror, "retry", lambda: setattr(state, "i", state.i + 1))
    monkeypatch.setattr(e, "decision_event_handling", lambda: True)
    monkeypatch.setattr(e, "choices_visible", lambda _: state.i == 27)
    monkeypatch.setattr(e, "pending_sinner_check", lambda _: case == "conflict" and state.i > 9)
    monkeypatch.setattr(e, "check_question", lambda _: ("other", "傲慢有利", state.i) if case == "unrelated"
                        else (*e.TEACHING_QUESTION, motion("question")))
    monkeypatch.setattr(e, "completed_roll", roll)
    monkeypatch.setattr(e, "teaching_story", story)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    run.event_handling()
    expected = [8]
    if case in ("ok", "story_dark", "changed_story", "no_continue"):
        expected.append(17)
    if case == "ok":
        expected.append(26)
    assert clicks == [(n, {"coordinate": (35, 315), "times": 1}) for n in expected]


@pytest.mark.parametrize("case", ["ok", "projected", "weak", "extra", "conflict", "overlay", "margin", "shape", "clock"])
def test_completed_roll_excludes_unfinished_or_obscured_checks(monkeypatch, case):
    from PIL import Image

    from module.ocr import ocr
    from tasks.event import event_handling as e

    image = Image.new("L", (2560, 1440))
    image.paste(120 if case == "overlay" else 212, (1990, 742, 2110, 780))
    if case == "margin":
        image.paste(65, (33, 314, 38, 318))
    if case == "shape":
        image.paste(225, (1210, 990, 1250, 1026))
    panel = ["判定阈值", "结果", "14", "16", "判定成功"]
    if case == "projected":
        panel[1:4] = ["预计数值", "14", "4-16"]
    if case == "conflict":
        panel[3] = "9"
    if case == "extra":
        panel.append("确认")
    monkeypatch.setattr(ocr, "run", lambda _: SimpleNamespace(txts=panel, scores=[.90 if case == "weak" else .99]*5))
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda *a, **kw: None if case == "clock" else 5032))
    assert e.completed_roll(image) == (("14", "16", 5032, False) if case == "ok" else None)


@pytest.mark.parametrize("height", [1440, 1080, 720])
@pytest.mark.parametrize("case", ["ok", "equal", "higher", "missing", "weak", "swapped", "off_row",
                                  "no_boxes", "teaching", "paused", "unknown"])
def test_failed_roll_requires_both_columns_and_consistent_outcome(monkeypatch, height, case):
    import numpy as np
    from PIL import Image

    from module.ocr import ocr
    from tasks.event import event_handling as e

    image = Image.new("L", (2560, 1440))
    image.paste(111 if case == "paused" else 215, (1990, 742, 2110, 780))
    words = ["判定值", "结果", "22", {"equal": "22", "higher": "23"}.get(case, "10"), "判定失败"]
    if case == "missing":
        words.pop(2)
    if case == "unknown":
        words[-1] = "判定结束"
    scores = [.99] * len(words)
    if case == "weak":
        scores[2] = .88
    boxes = np.zeros((5, 4, 2))
    boxes[2], boxes[3] = [97, 120], [624, 121]
    if case == "swapped":
        boxes[[2, 3]] = boxes[[3, 2]]
    if case == "off_row":
        boxes[3, :, 1] = 48
    result = SimpleNamespace(txts=words, scores=scores, boxes=None if case == "no_boxes" else boxes * height / 1440)
    monkeypatch.setattr(ocr, "run", lambda _: result)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda *a, **kw: 622))
    got = e.completed_roll(image.resize((height*16//9, height)), teaching=case == "teaching")
    assert got == (("22", "10", 622, False) if case == "ok" else None)


@pytest.mark.parametrize("height", [1440, 1080, 720])
@pytest.mark.parametrize("case", ["ok", "threshold_only", "misplaced", "missing_box", "dark", "weak",
                                  "conflict", "multiple", "nondigit", "missing", "unknown", "declared"])
def test_missing_roll_threshold_requires_right_hand_roll_and_fresh_left_read(monkeypatch, height, case):
    import numpy as np
    from PIL import Image

    from module.ocr import ocr
    from tasks.event import event_handling as e

    image = Image.new("L", (2560, 1440))
    image.paste(51, (1440, 720, 2232, 1076))
    image.paste(210, (1990, 742, 2110, 780))
    if case != "dark":
        for x in (1600, 1624):
            image.paste(69, (x, 809, x+10, 877))
    boxes = np.zeros((4, 4, 2))
    boxes[2, :, :] = [112 if case == "threshold_only" else 622, 32 if case == "misplaced" else 117]
    words = ["判定阀值", "结果", "16", "判定成功"]
    if case == "unknown":
        words[0] = "未知"
    if case == "declared":
        words.insert(2, "19")
    calls = []

    def read(frame):
        calls.append(frame)
        if len(calls) == 1:
            return SimpleNamespace(txts=words, scores=[.99]*len(words),
                                   boxes=None if case == "missing_box" else boxes * (height / 1440))
        assert frame.shape == (129, 147) and set(np.unique(frame)) == {0, 255}
        left = {"conflict": ["19"], "multiple": ["11", "1"], "nondigit": ["1?"], "missing": []}.get(case, ["11"])
        return SimpleNamespace(txts=left, scores=[.78 if case == "weak" else .99] * len(left))

    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda *a, **kw: 454))
    got = e.completed_roll(image.resize((height*16//9, height)))
    assert got == (("11", "16", 454, False) if case == "ok" else None)
    assert len(calls) == (2 if case in ("ok", "weak", "conflict", "multiple", "nondigit", "missing") else 1)


@pytest.mark.parametrize("case", ["blink", "lit", "failed", "dark", "changed", "frozen", "back", "gap", "pending", "missing"])
def test_roll_advance_uses_one_blank_after_two_matching_frames(monkeypatch, case):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 2, None, False
    run.event_total_time = run.event_times = 0
    frames, clicks = [], []

    def find(name, **kw):
        if name == "event/perform_the_check_feature_assets.png":
            return len(frames) == 1
        if name == "event/skip_assets.png":
            return (2264, 1296)
        return name == "mirror/road_in_mir/legend_assets.png" and len(frames) == 29

    def completed(_):
        i = len(frames)
        if case == "missing":
            return None
        if case == "failed":
            return "22", "10", 622 if i == 8 else 864, i == 9
        stamp = {"frozen": 5, "back": 500-i, "gap": i*400}.get(case, i*15)
        lit = case != "dark" and (case != "blink" or i == 9)
        return "14", "17" if case == "changed" and i % 2 else "16", stamp, lit

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        find_element=find, screenshot=object(), mouse_to_blank=lambda **kw: None, click_element=lambda *a, **kw: False,
        mouse_click_blank=lambda **kw: clicks.append((len(frames), kw))))
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror, "retry", lambda: frames.append(True))
    monkeypatch.setattr(mirror.event_handling, "decision_event_handling", lambda: True)
    monkeypatch.setattr(mirror.event_handling, "pending_sinner_check", lambda _: case == "pending")
    monkeypatch.setattr(mirror.event_handling, "completed_roll", completed)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    run.event_handling()
    assert clicks == ([(9, {"coordinate": (35, 315), "times": 1})] if case in ("blink", "lit", "failed") else [])


@pytest.mark.parametrize("stage", ["panel", "map", "battle", "result", "unverified", "missing_skip", "disconnected"])
def test_event_deadline_checks_a_single_fresh_frame_without_submitting(monkeypatch, stage):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 4, None, False
    run.event_total_time = run.event_times = 0
    frames, recovery = [], []

    def sample():
        frames.append(len(frames) + 1)
        return not (len(frames) == 32 and stage == "disconnected")

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return None if len(frames) == 32 and stage in {"missing_skip", "result"} else (2264, 1296)
        if len(frames) == 32 and name == {
            "panel": "event/perform_the_check_feature_assets.png",
            "missing_skip": "event/perform_the_check_feature_assets.png",
            "map": "mirror/road_in_mir/legend_assets.png",
            "battle": "battle/turn_assets.png",
            "result": "event/continue_assets.png",
            "unverified": "event/continue_assets.png",
        }.get(stage):
            return (100, 100)
        return None

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        find_element=find, screenshot=object(), mouse_to_blank=lambda **kw: None,
        click_element=lambda *a, **kw: False,
        get_text_from_screenshot=lambda box: ["判定成功" if stage == "result" and box[0] < 2000 else "继续"],
    ))
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    monkeypatch.setattr(mirror, "retry", sample)
    monkeypatch.setattr(mirror, "back_init_menu", lambda: recovery.append(len(frames)))
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda image: 127)
    status = run.event_handling()
    assert (status is False) == (stage == "disconnected")
    assert len(frames) == 32
    assert recovery == ([32] if stage in {"unverified", "missing_skip"} else [])


@pytest.mark.parametrize("condition,reads,ready", [
    ("late", 2, True), ("immediate", 0, True), ("next", 1, True),
    ("moving", 2, False), ("frozen", 1, False), ("unreadable", 1, False),
    ("visible_panel", 0, False), ("active_skip", 0, False), ("no_skip", 0, False),
])
def test_late_sinner_check_never_clicks_or_waits_indefinitely(monkeypatch, condition, reads, ready):
    import numpy as np

    from tasks.mirror import mirror

    run = mirror.Mirror.__new__(mirror.Mirror)
    frame = np.zeros((720, 1280), dtype=np.uint8)
    if condition == "visible_panel":
        frame[300:470, 800:1050] = 210
    sleeps = []

    def take():
        if condition == "unreadable":
            return None
        if condition != "frozen":
            frame[124:150, 130:180] += 1
        return frame

    def find(name, **kw):
        if name == "event/skip_assets.png" and condition != "no_skip":
            return (1132, 648)
        if name == "event/perform_the_check_feature_assets.png":
            if len(sleeps) == {"immediate": 0, "next": 1, "late": 2}.get(condition):
                return (940, 400)
        return None

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        screenshot=frame, sleep=sleeps.append, take_screenshot=take, find_element=find,
    ))
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *args: condition == "active_skip")
    assert run._late_event_transition(.5) is ready
    assert len(sleeps) == reads and sum(sleeps) <= 4.0


@pytest.mark.parametrize("ticks,panel,expected,extra", [
    ([1636, 1689], 3, True, 1), ([1556, 1613, 1670], 4, True, 2),
    ([1556, 1613, 1613], 4, False, 1), ([1556, 1613, None], 4, False, 1),
    ([1556, 1613, 1670, 10], 5, False, 2), ([100, 150, 200, 250, 300, 300], 7, False, 4),
    ([None, 1689], 3, False, 0), ([1636, None], 3, False, 0),
    ([1636, 1636], 3, False, 0), ([1636, 1], 3, False, 0),
    ([1530, 1589, 1648, 1708, 1765, 1793], 7, True, 5),
    ([1530, 1589, 1648, 1708, 1765], 6, True, 4),
    ([1500, 1556, 1613, 1670, 1725, 1750, 1779], 8, True, 6),
    ([1500, 1556, 1613, 1670, 1725, 1750, 1779, None], 9, False, 6),
    ([1500, 1556, 1613, 1670, 1725, 1750, 1779, 1842], 9, True, 7),
    ([1500, 1556, 1613, 1670, 1725, 1750, 1779, 1842, 1842], 10, False, 7),
    ([1500, 1556, 1613, 1670, 1725, 1750, 1779, 1842, 28], 10, False, 7),
    ([1500, 1556, 1613, 1670, 1725, 1750, 1779, 1842, None], 10, False, 7),
    ([1400 + 28 * i for i in range(42)], 43, True, 41),
    ([1400 + 28 * i for i in range(42)], 44, False, 41),
    ([1710 + 28 * i for i in range(43)], 44, True, 42),
    ([1710 + 28 * i for i in range(48)], 49, True, 47),
    ([1710 + 28 * i for i in range(48)], 50, False, 47),
    ([1710 + 28 * i for i in range(42)] + [2858], 44, False, 41),
    ([1710 + 28 * i for i in range(42)] + [None], 44, False, 41),
    ([1710 + 28 * i for i in range(42)] + [11], 44, False, 41),
    ([1924 + 28 * i for i in range(43)], 44, False, 41),
    ([1530, 1589, 1648, 1708, 1765, 1765], 7, False, 4),
    ([1530, 1589, 1648, 1708, 1765, None], 7, False, 4),
    ([1530, 1589, 1648, 1708, 1765, 100], 7, False, 4),
    ([1530, 1589, 1648, 1708, 1820], 6, True, 4),
    ([1530, 1589, 1648, 1708, 1724], 6, True, 4),
    ([2271, 2329, 2386, 2443, 2501, 2529], 7, True, 5),
    ([2271, 2329, 2386, 2443, 2501, 2501], 7, False, 4),
    ([2271, 2329, 2386, 2443, 2501, None], 7, False, 4),
    ([5710, 5768, 5825, 5882, 5940, 15], 7, False, 4),
])
def test_late_event_wait_requires_advancing_counters(monkeypatch, ticks, panel, expected, extra):
    import numpy as np

    from tasks.mirror import mirror

    waits = []
    frames = [np.zeros((360, 640), dtype=np.uint8) for _ in range(50)]
    for level, frame in enumerate(frames):
        frame[0, 0] = frame[61:80, 40:105] = level
    controller = SimpleNamespace(sleep=waits.append, screenshot=frames[0])

    def capture():
        controller.screenshot = frames[len(waits)]
        return controller.screenshot

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return (566, 324)
        return len(waits) == panel and name == "event/perform_the_check_feature_assets.png"

    controller.take_screenshot = capture
    controller.find_element = find
    run = mirror.Mirror.__new__(mirror.Mirror)
    monkeypatch.setattr(mirror, "auto", controller)
    readings = dict(zip((0, *range(2, 49)), ticks))
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda frame: readings[frame[0, 0]])
    assert run._late_event_transition(.25) is expected
    assert waits == [2, 2] + [4] * min(extra, 3) + [2] * max(0, extra - 3)
    assert sum(waits) <= (104 if extra > 41 else 92)


@pytest.mark.parametrize("condition,count", [
    ("frozen", 3), ("reset", 3), ("missing", 3), ("choice", 2), ("sinner", 2),
    ("continue", 2), ("lost_result", 3), ("active_skip", 2), ("moving", 36),
])
def test_passive_event_wait_is_bounded_and_never_clicks(monkeypatch, condition, count):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    frames = []

    def find(target, **kw):
        if target == "event/skip_assets.png":
            return None if condition == "continue" and len(frames) == 2 else (2264, 1296)
        if len(frames) == 2 and (
            (condition == "sinner" and target == "event/perform_the_check_feature_assets.png")
            or (condition == "choice" and target == "event/select_first_option_assets.png")
        ):
            return (10, 10)
        return None

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        find_element=find, sleep=lambda t: None, take_screenshot=lambda: frames.append(1) or True,
        screenshot=object(),
    ))
    monkeypatch.setattr(run, "_is_event_skip_button_active",
                        lambda *a: condition == "active_skip" and len(frames) == 2)
    monkeypatch.setattr(mirror.event_handling, "check_result_visible", lambda controller: False)
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda *a, **kw: {
        "frozen": 642, "reset": 103, "missing": None,
    }.get(condition, 642 + len(frames)))
    run._wait_for_event_transition(642, 1, result=condition == "lost_result")
    assert len(frames) == count


@pytest.mark.parametrize("case", [
    "timeout", "recovered", "missing_frame", "write_failure", "after_page", "result", "after_result",
    "late_input", "late_choice",
])
def test_timed_out_intro_preserves_only_the_last_unused_probe_pair(monkeypatch, case):
    from PIL import Image

    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 5, None, False
    run.event_total_time = run.event_times = 0
    frames, records, recovery, advances, waits = [], [], [], [], []
    result = case in {"result", "after_result"}

    def sample():
        frames.append(len(frames) + 1)
        controller.screenshot = Image.new("L", (8, 8), len(frames))
        return True

    def find(name, **kw):
        if name == "event/skip_assets.png" and not (case == "missing_frame" and len(frames) == 41):
            return (2264, 1296)
        if name == "event/perform_the_check_feature_assets.png":
            return result and len(frames) == 1
        return name == "event/choices_assets.png" and case == "late_choice" and len(frames) == 43

    def record(stage, metadata, screenshot):
        if case == "write_failure":
            raise OSError("full disk")
        records.append((stage, metadata["phase"], screenshot.getpixel((0, 0))))

    controller = SimpleNamespace(find_element=find,
                                 click_element=lambda name, **kw: case == "late_input" and len(frames) == 43
                                 and name == "event/continue_assets.png",
                                 mouse_click_blank=lambda **kw: advances.append(len(frames)),
                                 mouse_to_blank=lambda **kw: None)
    run.expert_advisor = SimpleNamespace(record_stage=record)
    monkeypatch.setattr(mirror, "auto", controller)
    monkeypatch.setattr(mirror, "retry", sample)
    monkeypatch.setattr(mirror, "back_init_menu", lambda: recovery.append(len(frames)))
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    monkeypatch.setattr(run, "_wait_for_event_transition", lambda *a, **kw: waits.append(kw))
    monkeypatch.setattr(run, "_late_event_transition", lambda *a: case == "recovered")
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda image, **kw: 500 + len(frames))
    monkeypatch.setattr(mirror.event_handling, "check_question", lambda image:
                        ("故事", "narration", len(frames)) if case == "after_page" and len(frames) in (7, 8) else None)
    monkeypatch.setattr(mirror.event_handling, "decision_event_handling", lambda: True)
    monkeypatch.setattr(mirror.event_handling, "pending_sinner_check", lambda _: False)
    monkeypatch.setattr(mirror.event_handling, "check_result_visible", lambda _: True)
    monkeypatch.setattr(mirror.event_handling, "completed_roll",
                        lambda image: (3, 2, len(frames)) if case == "after_result" else None)
    monkeypatch.setattr(mirror.event_handling, "roll_advanced", lambda *a, **kw: True)
    run.event_handling()
    assert recovery == ([] if case == "recovered" else [48 + int(result or case == "late_input")])
    assert advances == {"after_page": [8], "after_result": [9]}.get(case, [])
    assert waits == [{"result": result, "allow_hint": not result and case != "after_page"}]
    phase = "intro" if case == "timeout" else case
    assert records == ([("mirror_intro_timeout_f5", phase, n + int(result)) for n in (40, 41)]
                       if phase in {"intro", "after_page", "result", "after_result"} else [])


@pytest.mark.parametrize("case", [
    "ticks", "colon", "partial", "modal", "other", "weak", "shifted", "no_boxes", "no_rec", "panel",
    "bad_title", "time_disagrees", "low_score", "bad_timer", "still", "backwards", "same_second",
    "changed_scene", "timer_only", "rec_only", "different_question", "one_missing_digit",
])
def test_sloth_envy_question_requires_complete_heading_and_independent_motion(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    frame = np.zeros((1440, 2560), dtype=np.uint8)
    if case == "panel":
        frame[580:875, 1670:2130] = 166
    words = ["怠惰/嫉妒有利" if case != "other" else "嫉妒/怠惰有利", "让哪位罪人上前？"]
    boxes = np.array([[[349, 68], [646, 69], [646, 115], [349, 114]],
                      [[278, 160], [566, 161], [566, 202], [278, 201]]])
    if case == "modal":
        words.append("确认")
    if case == "shifted":
        boxes[0, :, 0] += 30
    partial = case in ("partial", "changed_scene", "timer_only", "rec_only", "same_second")
    stamp = "00:00:03:8" if partial else "00:00:1797"
    if case in ("ticks", "still"):
        stamp = "00:00:17:97"

    def read(image):
        width = image.shape[1]
        if width == 860:
            return SimpleNamespace(txts=words, boxes=None if case == "no_boxes" else boxes,
                                   scores=[.89 if case == "weak" else .93]*len(words))
        token = {520: "让哪位罪人止前？" if case == "bad_title" else "让哪位罪人上前？",
                 99: "RE" if case == "no_rec" else "REC",
                 271: stamp, 288: "00:00:1792" if case == "time_disagrees" else stamp}[width]
        return SimpleNamespace(txts=[token], scores=[.92 if case == "low_score" and width == 288 else .99])

    monkeypatch.setattr(ocr, "run", read)
    first = e.check_question(frame)
    if case in ("modal", "other", "weak", "shifted", "no_boxes", "no_rec", "panel", "bad_title",
                "time_disagrees", "low_score"):
        assert first is None
        return
    assert first is not None and first[:2] == ("让哪位罪人上前？", "怠惰/嫉妒有利")
    if partial:
        if case not in ("rec_only", "same_second"):
            frame[242:322, 273:400] = 82 if case == "changed_scene" else 11
        if case not in ("timer_only", "same_second"):
            frame[255:306, 1120:1180] = 6
        stamp = "00:00:03:0"
    else:
        stamp = {"backwards": "00:00:15:99", "still": stamp, "bad_timer": "00:00:99:21",
                 "one_missing_digit": "00:00:18:0"}.get(case, "00:00:18:07")
    second = e.check_question(frame)
    if case == "different_question":
        second = ("让哪位罪人上前？", "色欲有利", 1807)
    assert bool(second and e.question_advanced(first, second)) == (case in ("ticks", "colon", "partial"))


@pytest.mark.parametrize("case,expected", [
    ("first", 3), ("later", 12), ("last", 24), ("unknown", 36), ("different_clock", 36),
    ("result", 36), ("choices", 36), ("stalled", 3), ("followup", 36),
])
def test_moving_intro_detects_a_late_question_without_issuing_input(monkeypatch, case, expected):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    frames, probes = [], []
    def capture():
        frames.append(len(frames) + 1)
        return True

    def find(name, **kw):
        return name == "event/skip_assets.png" or (name == "event/choices_assets.png" and case == "choices")

    def question(frame):
        probes.append(len(frames))
        if case == "unknown" or len(frames) < {"later": 12, "last": 24}.get(case, 0):
            return None
        return ("让哪位罪人靠近？", "傲慢/暴怒有利", 700 + len(frames) + int(case == "different_clock"))

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        find_element=find, sleep=lambda t: None, take_screenshot=capture, screenshot=object()))
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *args: False)
    monkeypatch.setattr(mirror.event_handling, "check_question", question)
    monkeypatch.setattr(mirror.event_handling, "check_result_visible", lambda _: True)
    monkeypatch.setattr(mirror.event_handling, "intro_clock",
                        lambda *a, **kw: 700 if case == "stalled" else 700 + len(frames))
    ready = run._wait_for_event_transition(700, 1, result=case == "result", allow_hint=case != "followup")
    assert len(frames) == expected
    assert bool(ready) == (case in {"first", "later", "last"})
    assert len(probes) <= 3
    if case in {"result", "choices", "stalled", "followup"}:
        assert not probes


@pytest.mark.parametrize("case", ["pair", "single", "changed", "stale", "none", "no_hint", "other_hint", "reset"])
def test_early_wakeup_requires_two_new_ordinary_frames_before_advancing(monkeypatch, case):
    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run.floor, run.progress_heartbeat, run.defense_for_solo = 5, None, False
    run.event_total_time = run.event_times = 0
    frames, reads, clicks = [], [], []

    def sample():
        frames.append(len(frames) + 1)
        return True

    def find(name, **kw):
        if name == "event/skip_assets.png":
            return (2264, 1296)
        if name == "mirror/road_in_mir/legend_assets.png" and len(frames) == 35:
            return (110, 120)

    def question(frame):
        i = len(frames)
        reads.append(i)
        if i < 32 or case == "none" or (case == "single" and i == 33):
            return None
        return ("变化" if case == "changed" and i == 33 else "应该让谁去呢？",
                "忧郁/嫉妒有利", 560 if case == "stale" else 560 + i)

    monkeypatch.setattr(mirror, "auto", SimpleNamespace(
        find_element=find, screenshot=object(), mouse_to_blank=lambda **kw: None,
        click_element=lambda *a, **kw: False, mouse_click_blank=lambda **kw: clicks.append((len(frames), kw))))
    monkeypatch.setattr(mirror, "retry", sample)
    monkeypatch.setattr(run, "_is_event_skip_button_active", lambda *a: False)
    hint = ("不同问题" if case == "other_hint" else "应该让谁去呢？", "忧郁/嫉妒有利", 894 if case == "reset" else 555)
    monkeypatch.setattr(run, "_wait_for_event_transition", lambda *a, **kw: None if case == "no_hint" else hint)
    monkeypatch.setattr(mirror.event_handling, "check_question", question)
    monkeypatch.setattr(mirror.event_handling, "intro_clock", lambda _: 500 + len(frames))
    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    run.event_handling()
    assert [i for i in reads if i > 31] == ([] if case == "no_hint" else [32, 33])
    assert clicks == ([(33, {"coordinate": (35, 315), "times": 1})] if case == "pair" else [])


@pytest.mark.parametrize("label,button,expected", [
    ("判定成功", "继续", True), ("判定失败", "继续", True), ("判定成功", "SKIP", False),
    ("等待判定", "继续", False), ("判定成功", "放弃", False), ("", "继续", False),
])
def test_only_finished_event_and_continue_together_allow_redispatch(monkeypatch, label, button, expected):
    from tasks.event import event_handling
    from tasks.mirror import mirror

    monkeypatch.setattr(mirror.cfg, "set_win_size", 1440)
    controller = SimpleNamespace(
        find_element=lambda name, **kw: (2262, 1294) if name == "event/continue_assets.png" else None,
        get_text_from_screenshot=lambda box: [button if box[0] == 2090 else label],
    )
    assert event_handling.check_continue_visible(controller) is expected


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("case", ["gift", "button", "title", "template", "empty", "extra", "purchase", "dim", "size"])
def test_direct_gift_requires_lit_result_heading_receipt_and_continue(monkeypatch, height, case):
    from PIL import Image

    from tasks.event import event_handling
    from tasks.mirror import mirror

    monkeypatch.setattr(mirror.cfg, "set_win_size", height)
    scale = height / 1440
    gift = ["获得E.G.O饰品 锐利的针与线！"]
    values = {
        round(2090 * scale): ["继续" if case != "button" else "取消"],
        round(1396 * scale): ["结果" if case != "title" else "选择"],
        round(1371 * scale): {"empty": [], "extra": gift + ["取消"],
                              "purchase": ["获得E.G.O饰品确认购买！"]}.get(case, gift),
    }
    size = (round(2560 * scale), height + int(case == "size"))
    controller = SimpleNamespace(
        screenshot=Image.new("L", size, 70 if case == "dim" else 210),
        find_element=lambda name, **kw: (2262, 1294) if case != "template" else None,
        get_text_from_screenshot=lambda box: values.get(box[0], []),
    )
    assert event_handling.check_continue_visible(controller) is (case == "gift")


@pytest.mark.parametrize("height", [720, 1080, 1440])
@pytest.mark.parametrize("change", [
    "none", "different_title", "forfeit", "no_reward", "low_score", "duplicate",
    "swapped", "missing", "moved", "extra_text", "malformed", "ocr_failed",
    "shifted", "frame_noise", "split_shift",
])
def test_mirror_save_requires_the_same_labelled_prompt_twice(monkeypatch, height, change):
    from PIL import Image

    from tasks.base import back_init_menu as menu

    shot = Image.new("L", (height * 16 // 9, height))
    scale = height / 1440
    clicks = []
    fresh = []

    def read(crop):
        if fresh and change == "ocr_failed":
            raise RuntimeError("no OCR")
        heading = crop.height < 200 * scale
        left, top = (968, 164) if heading else (774, 456)
        lines = [("暂停探索", 1280, 230)] if heading else [
            ("要保存探索进度", 1280, 717), ("并回到主菜单吗?", 1280, 778),
            ("取消", 1072, 1037), ("确认", 1556, 1037),
        ]
        if fresh and heading and change == "different_title":
            lines[0] = ("探索结束奖励", 1280, 230)
        if not heading and change == "shifted":
            # 2026-12-18 client: the whole dialog sits 60px higher (live frame).
            lines = [(t, x, y - 60) for t, x, y in lines]
        if not heading and change == "split_shift":
            lines[-2:] = [(t, x, y - 60) for t, x, y in lines[-2:]]
        if fresh and not heading:
            if change == "forfeit":
                lines[0] = ("要终止迷宫探索吗？", 1280, 717)
            elif change == "no_reward":
                lines[:2] = [("要在不领取奖励的情况下结束探索吗？", 1280, 686)]
            elif change == "swapped":
                lines[-2:] = [("确认", 1072, 1037), ("取消", 1556, 1037)]
            elif change == "moved":
                lines[-1] = ("确认", 1590, 1037)
            elif change == "duplicate":
                lines.append(lines[-1])
            elif change == "extra_text":
                lines.insert(2, ("消耗", 1280, 900))
        boxes = [[(round(x * scale) - round(left * scale), round(y * scale) - round(top * scale))] * 4
                 for _, x, y in lines]
        scores = [1.] * len(lines)
        if heading and change == "frame_noise":
            # Live frame OCR also returned a stray "EOL" fragment at .76.
            lines.insert(0, ("EOL", 1286, 176))
            boxes.insert(0, [(round(1286 * scale) - round(left * scale), round(176 * scale) - round(top * scale))] * 4)
            scores.insert(0, .76)
        if fresh and not heading and change == "low_score":
            scores[0] = .8
        if fresh and not heading and change == "malformed":
            boxes[-1] = [(float("nan"), 0)] * 4
        return SimpleNamespace(txts=[line[0] for line in lines], boxes=boxes, scores=scores)

    def refresh():
        fresh.append(1)
        return None if change == "missing" else shot.copy()

    monkeypatch.setattr(menu.ocr, "run", read)
    controller = SimpleNamespace(screenshot=shot, find_element=lambda *a: None, take_screenshot=refresh,
                                 mouse_click=lambda *pos: clicks.append(pos))
    assert menu.handle_mirror_save_prompt(controller) is None
    accepted = change in ("none", "shifted", "frame_noise")
    assert menu.handle_mirror_save_prompt(controller, requested=True) is accepted
    # An inconsistent layout is refused on the first frame, without a second capture.
    assert fresh == ([] if change == "split_shift" else [1])
    button_y = 1037 - 60 * (change == "shifted")
    assert clicks == ([(round(1556 * scale), round(button_y * scale))] if accepted else [])


@pytest.mark.parametrize("marker", [
    "mirror/road_in_mir/towindow&forfeit_confirm_assets.png",
    "mirror/claim_reward/claim_rewards_confirm_assets.png",
    "battle/setting_assets.png",
])
def test_mirror_lobby_recovery_never_accepts_a_tick_or_abandons_a_battle(monkeypatch, marker):
    from tasks.base import back_init_menu as menu

    def click(name, **kw):
        assert name != marker and "give_up" not in name and "forfeit" not in name
        return False

    monkeypatch.setattr(menu, "retry", lambda: True)
    monkeypatch.setattr(menu, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(menu, "get_task_stall_timeout", lambda: 90)
    monkeypatch.setattr(menu, "update_model_for_retry", lambda *a, **kw: None)
    monkeypatch.setattr(menu, "dismiss_battle_defeat_modal", lambda: False)
    monkeypatch.setattr(menu, "auto", SimpleNamespace(
        check_stop=lambda: None, screenshot=None, click_element=click,
        find_element=lambda name, **kw: name == marker,
    ))
    assert menu.back_init_menu(allow_restart=False, preserve_mirror_checks=True) is False


def test_lobby_recovery_returns_a_completed_check_to_the_mirror_without_esc(monkeypatch):
    import importlib

    menu = importlib.import_module("tasks.base.back_init_menu")
    monkeypatch.setattr(menu.cfg, "set_win_size", 1440)
    monkeypatch.setattr(menu, "retry", lambda: None)
    monkeypatch.setattr(menu, "ensure_simulator_game_started", lambda: False)
    monkeypatch.setattr(menu, "get_task_stall_timeout", lambda: 90)
    monkeypatch.setattr(menu, "update_model_for_retry", lambda *a, **kw: None)
    monkeypatch.setattr(menu, "auto", SimpleNamespace(
        check_stop=lambda: None,
        find_element=lambda name, **kw: (2262, 1294) if name == "event/continue_assets.png" else None,
        get_text_from_screenshot=lambda box: ["继续" if box[0] == 2090 else "判定成功"],
    ))
    assert menu.back_init_menu(allow_restart=False, preserve_mirror_checks=True) is False


@pytest.mark.parametrize("wide,isolated,expected,calls", [
    (("68", "89"), ("89", "89"), 89, 4),
    (("66", "66"), ("99", "99"), 99, 4),
    (("68", "68"), ("89", "89"), None, 4),
    (("19", "9"), ("9", "9"), 9, 4),
    (("9", "9"), ("19", "19"), None, 4),
    (("89", "89"), ("89", "89"), 89, 2),
    (("68", "69"), ("88", "89"), None, 4),
    (("68", "89"), ("?", "?"), None, 4),
    (("?", "?"), ("114", "114"), 114, 4),
])
def test_lobby_digits_require_a_unique_corroborated_value_per_frame(monkeypatch, wide, isolated, expected, calls):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    observed = []

    def detect(patch):
        width = patch.shape[1]
        observed.append(width)
        if width in (370, 772):
            large = int(width == 772)
            x, y = (564, 110) if large else (274, 47)
            stamina = (280, 236) if large else (132, 110)
            score = .81 if wide[large] == "66" and large else .99
            return SimpleNamespace(txts=(wide[large], "1/134"), boxes=([(x, y)], [stamina]), scores=(score, .85))
        assert width in (180, 392)
        return SimpleNamespace(txts=(isolated[int(width == 392)],), boxes=())

    rt = dict(auto=None, ScreenShot=None, np=np, ocr=SimpleNamespace(run=detect))
    monkeypatch.setattr(runner, "_load_runtime", lambda: rt)
    assert runner.read_lobby_resources(Image.new("RGB", (2560, 1440)))[:3] == (expected, 1, 134)
    assert len(observed) == calls


@pytest.mark.parametrize("case", [
    "ok", "reverse", "rot_98", "rot_89", "first", "second", "split", "weak", "no_score", "unrelated", "changed", "bad_ratio",
])
def test_only_upright_crops_can_break_a_stable_rotated_module_tie(monkeypatch, case):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    if case == "reverse":
        wide, digits = ("99", "66")
    elif case == "rot_98":
        wide, digits = ("86", "98")
    elif case == "rot_89":
        wide, digits = ("68", "89")
    else:
        wide, digits = ("66", "99")
    if case == "unrelated":
        wide = "69"
    calls = []

    def detect(patch):
        width = patch.shape[1]
        if width in (370, 772):
            xy = (274, 47) if width == 370 else (564, 110)
            value = digits if width == 772 and case == "changed" else wide
            return SimpleNamespace(txts=(value, "32/134"), boxes=([xy], [(132, 269)]), scores=(.97, .98))
        value = wide if width == 392 and case == "changed" else digits
        return SimpleNamespace(txts=(value,), boxes=(), scores=(.99,))

    def upright(patch, *, use_cls):
        assert use_cls is False
        calls.append(patch.shape[1])
        if case == "split":
            return SimpleNamespace(txts=("9", "9"), scores=(.99, .99))
        if (case == "first" and len(calls) == 1) or (case == "second" and len(calls) == 2):
            return SimpleNamespace(txts=(wide,), scores=(.99,))
        return SimpleNamespace(txts=(digits,), scores=None if case == "no_score" else (.91 if case == "weak" else .99,))

    rt = dict(auto=None, ScreenShot=None, np=np, ocr=SimpleNamespace(run=detect, engine=upright))
    monkeypatch.setattr(runner, "_load_runtime", lambda: rt)
    frame = Image.new("RGB", (2160 if case == "bad_ratio" else 2560, 1440))
    expected = int(digits) if case in {"ok", "reverse", "rot_98", "rot_89"} else None
    assert runner.read_lobby_resources(frame)[:3] == (expected, 32, 134)
    if expected:
        assert calls == [122, 87]
    if case in {"changed", "unrelated", "bad_ratio"}:
        assert not calls


@pytest.mark.parametrize("issue", ["ok", "prefix", "unclear", "original", "weak", "disagree", "split", "low"])
def test_letter_like_module_digit_requires_two_independent_binary_reads(monkeypatch, issue):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    verified = []

    def detect(patch):
        width = patch.shape[1]
        if width in (370, 772):
            digit = "108" if width == 370 and issue == "original" else "106"
            x, y = (564, 110) if width == 772 else (274, 47)
            score = .99 if digit == "108" else .83
            return SimpleNamespace(txts=(digit, "18/134"), boxes=([(x, y)], [(x, 275)]), scores=(score, .97))
        if width == 180:
            return SimpleNamespace(txts=("10G",), boxes=(), scores=(.82,))
        if patch.max() == 100:
            return SimpleNamespace(txts=("10G",), boxes=(), scores=(.85 if issue == "low" else .99,))
        verified.append(width)
        assert width in (392, 276)
        value = {"prefix": "116", "unclear": "10G"}.get(issue, "106")
        if issue == "disagree" and width == 276:
            value = "108"
        if issue == "split":
            return SimpleNamespace(txts=("10", "6"), boxes=(), scores=(.99, .99))
        return SimpleNamespace(txts=(value,), boxes=(), scores=(.80 if issue == "weak" else .99,))

    rt = dict(auto=None, ScreenShot=None, np=np, ocr=SimpleNamespace(run=detect))
    monkeypatch.setattr(runner, "_load_runtime", lambda: rt)
    got = runner.read_lobby_resources(Image.new("RGB", (2560, 1440), (100, 100, 100)))
    assert got[0] == (106 if issue == "ok" else None)
    if issue == "ok":
        assert verified == [392, 276]


@pytest.mark.parametrize("raw,expected,mode", [
    ("G1", 61, "ok"),
    ("GG", 66, "ok"),
    ("1G0", 160, "ok"),
    ("G1", None, "disagree"),
    ("G1", None, "weak"),
    ("G1", None, "split"),
])
def test_leading_and_interior_g_module_recovery_requires_two_binary_reads(monkeypatch, raw, expected, mode):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    digits_target = raw.replace("G", "6")
    verified = []

    def detect(patch):
        width = patch.shape[1]
        if width in (370, 772):
            x, y = (564, 110) if width == 772 else (274, 47)
            return SimpleNamespace(txts=(raw, "135/136"), boxes=([(x, y)], [(x, 275)]), scores=(0.82, 0.97))
        if width == 180:
            return SimpleNamespace(txts=(raw,), boxes=(), scores=(0.93,))
        if patch.max() == 100:
            return SimpleNamespace(txts=(raw,), boxes=(), scores=(0.92,))
        verified.append(width)
        assert width in (392, 276)
        if mode == "split":
            return SimpleNamespace(txts=(digits_target[:1], digits_target[1:]), boxes=(), scores=(0.99, 0.99))
        val = "68" if (mode == "disagree" and width == 276) else digits_target
        score = 0.80 if mode == "weak" else 0.99
        return SimpleNamespace(txts=(val,), boxes=(), scores=(score,))

    rt = dict(auto=None, ScreenShot=None, np=np, ocr=SimpleNamespace(run=detect))
    monkeypatch.setattr(runner, "_load_runtime", lambda: rt)
    got = runner.read_lobby_resources(Image.new("RGB", (2560, 1440), (100, 100, 100)))
    assert got[0] == expected
    if mode == "ok":
        assert verified == [392, 276]


def test_three_pass_low_conf_g1_recovers_only_with_two_binary_reads(monkeypatch):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    scores_seq = iter([0.84, 0.88, 0.80, 0.84])
    verified = []

    def detect(patch):
        width = patch.shape[1]
        if width in (370, 772):
            x, y = (564, 110) if width == 772 else (274, 47)
            return SimpleNamespace(txts=("G1", "17/136"), boxes=([(x, y)], [(x, 275)]), scores=(next(scores_seq), 0.97))
        if width == 180 or patch.max() == 100:
            return SimpleNamespace(txts=("G1",), boxes=(), scores=(next(scores_seq),))
        verified.append(width)
        return SimpleNamespace(txts=("61",), boxes=(), scores=(0.99,))

    rt = dict(auto=None, ScreenShot=None, np=np, ocr=SimpleNamespace(run=detect))
    monkeypatch.setattr(runner, "_load_runtime", lambda: rt)
    got = runner.read_lobby_resources(Image.new("RGB", (2560, 1440), (100, 100, 100)))
    assert got[:3] == (61, 17, 136)
    assert verified == [392, 276]


@pytest.mark.parametrize("mode,expected", [
    ("ok", 66),
    ("disagree", None),
    ("weak", None),
    ("no_stamina", None),
])
def test_subthreshold_unanimous_66_recovers_only_with_two_binary_reads(monkeypatch, mode, expected):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    pass_seq = iter([("66", 0.880), ("66", 0.763), ("66", 0.838), ("6G", 0.696)])
    verified = []

    def detect(patch):
        width = patch.shape[1]
        if width in (370, 772):
            tok, score = next(pass_seq)
            x, y = (564, 110) if width == 772 else (274, 47)
            if mode == "no_stamina":
                return SimpleNamespace(txts=(tok,), boxes=([(x, y)],), scores=(score,))
            return SimpleNamespace(txts=(tok, "72 / 136"), boxes=([(x, y)], [(x, 275)]), scores=(score, 0.94))
        if width == 180 or patch.max() == 100:
            tok, score = next(pass_seq)
            return SimpleNamespace(txts=(tok,), boxes=(), scores=(score,))
        verified.append(width)
        assert width in (392, 276)
        val = "99" if (mode == "disagree" and width == 276) else "66"
        score = 0.85 if mode == "weak" else 0.998
        return SimpleNamespace(txts=(val,), boxes=(), scores=(score,))

    rt = dict(auto=None, ScreenShot=None, np=np, ocr=SimpleNamespace(run=detect))
    monkeypatch.setattr(runner, "_load_runtime", lambda: rt)
    got = runner.read_lobby_resources(Image.new("RGB", (2560, 1440), (100, 100, 100)))
    assert got[0] == expected
    if mode == "ok":
        assert got[:3] == (66, 72, 136)
        assert verified == [392, 276]
    elif mode == "no_stamina":
        assert verified == []


@pytest.mark.parametrize("readings,expected,takes", [
    ([113, 113], 113, 2), ([9, 9], 9, 2), ([9, 19, 9], None, 3), ([19, 9, 9], 9, 3),
    ([None, 85, 85], 85, 3), ([None, 85, None], None, 3), ([85, None, 85], 85, 3),
])
def test_live_module_readings_need_distinct_frames(monkeypatch, readings, expected, takes):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    values = iter(readings)
    captured = []

    def take(**kwargs):
        captured.append(next(values))
        return Image.new("RGB", (2560, 1440))

    def detect(patch):
        if captured[-1] is None:
            return SimpleNamespace(txts=(), boxes=())
        return SimpleNamespace(txts=(str(captured[-1]), "22 / 134"), boxes=([(274, 47)], [(132, 110)]))

    rt = dict(auto=SimpleNamespace(mouse_to_blank=lambda: None), ScreenShot=SimpleNamespace(take_screenshot=take),
              np=np, ocr=SimpleNamespace(run=detect))
    monkeypatch.setattr(runner, "_load_runtime", lambda: rt)
    monkeypatch.setattr(runner, "time", SimpleNamespace(sleep=lambda _: None))
    modules, _, _, shot = runner.read_lobby_resources()
    assert modules == expected and len(captured) == takes
    if readings[-1] is not None:
        assert runner.read_lobby_resources(shot)[:3] == (readings[-1], 22, 134)
        assert len(captured) == takes


@pytest.mark.parametrize("stage", ["before", "after"])
def test_non_lobby_never_produces_a_balance_or_settlement(monkeypatch, tmp_path, stage):
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    auto = SimpleNamespace(screenshot=Image.new("L", (12, 12)))
    monkeypatch.setattr(runner, "_ensure_in_lobby", lambda: False)
    monkeypatch.setattr(runner, "_load_runtime", lambda: dict(auto=auto))
    monkeypatch.setattr(runner, "read_lobby_resources", lambda: pytest.fail("no resource OCR outside lobby"))
    if stage == "before":
        with pytest.raises(recovery.RecoveryDenied):
            runner._lobby_snapshot(tmp_path, stage)
    else:
        assert runner._lobby_snapshot(tmp_path, stage) == (None, None, None, None)
    assert (tmp_path / f"unverified_{stage}.png").exists()
    assert not (tmp_path / f"lobby_{stage}.png").exists()


@pytest.mark.parametrize("visible,has_frame,ok", [
    ({"home/window_assets.png"}, True, False),
    ({"home/enkephalin_box_assets.png"}, True, False),
    ({"home/enkephalin_box_assets.png", "home/drive_assets.png"}, False, False),
    ({"home/enkephalin_box_assets.png", "home/window_assets.png"}, True, True),
    ({"home/enkephalin_box_assets.png", "home/drive_assets.png"}, True, True),
    ({"home/enkephalin_box_assets.png", "home/drive_assets.png", "取消"}, True, False),
])
def test_lobby_requires_fresh_navigation_and_resource_bar(monkeypatch, visible, has_frame, ok):
    from scripts.ops import run_mirror_cycle as runner

    actions = []
    reads = []

    def find(name, **kw):
        if kw.get("find_type") == "text":
            reads.append(name)
            return any(marker in visible for marker in name)
        return name in visible

    auto = SimpleNamespace(take_screenshot=lambda: object() if has_frame else None,
                           input_handler=SimpleNamespace(key_press=actions.append),
                           find_element=find)
    monkeypatch.setattr(runner, "_load_runtime", lambda: dict(auto=auto, back_init_menu=lambda **kw: actions.append("back")))
    monkeypatch.setattr(runner, "time", SimpleNamespace(sleep=lambda _: None))
    assert runner._ensure_in_lobby() is ok
    if ok or not has_frame:
        assert not actions
        assert len(reads) == int(has_frame)
    if "取消" in visible:
        assert actions == ["escape"]


@pytest.mark.parametrize("case", ["matching", "gutter", "panel", "dim", "wrong_name", "equivocal", "weak_title",
                                  "weak_pair", "wrong_question", "wrong_position", "missing_clock", "other_affinity",
                                  "extra", "purchase", "wrong_rec", "conflict", "invalid"])
def test_attempt_question_rechecks_the_full_affinity_text_and_recording(monkeypatch, case):
    import numpy as np

    from module.ocr import ocr
    from tasks.event import event_handling as e

    title, pair = "让哪位罪人尝试？", "暴怒/色欲有利"
    frame = np.zeros((1440, 2560), dtype=np.uint8)
    frame[338:378, 1532:2242] = 80 if case == "dim" else 170
    if case == "panel":
        frame[550:920, 1550:2210] = 140
    if case == "gutter":
        frame[300:340, 1402:1444] = 40

    def read(crop):
        width = crop.shape[1]
        if width == 860:
            words = ["茗" + pair, title]
            if case == "extra":
                words.insert(0, "附加")
            if case in ("wrong_name", "other_affinity", "purchase"):
                words[0] = {"wrong_name": "茶" + pair, "other_affinity": "茗暴食/色欲有利", "purchase": "购买"}[case]
            if case == "wrong_question":
                words[-1] = "让哪位罪人前往？"
            scores = [.81 if case == "equivocal" else .86956, .92 if case == "weak_title" else .98596]
            boxes = np.array([[[274,59],[651,59],[651,124],[274,124]],
                              [[279,161],[566,161],[566,201],[279,202]]], dtype=float)
            if case == "wrong_position":
                boxes[0] += 90
            if case == "invalid":
                boxes[0, 1, 0] = np.nan
            return SimpleNamespace(txts=words, scores=scores, boxes=boxes)
        word = {110: "RE" if case == "wrong_rec" else "REC", 520: title,
                335: "暴怒/傲慢有利" if case == "conflict" else pair}[width]
        return SimpleNamespace(txts=[word], scores=[.94 if case == "weak_pair" and width == 335 else .99])

    monkeypatch.setattr(ocr, "run", read)
    monkeypatch.setattr(type(e), "intro_clock", staticmethod(lambda _: None if case == "missing_clock" else 1985))
    assert e.check_question(frame) == ((title, pair, 1985) if case == "matching" else None)


@pytest.mark.parametrize("fault", ["ok", "unclosed", "bad_index", "future", "replacement"])
def test_reload_exhaustion_and_retry_memory_end_with_one_dungeon(tmp_path, monkeypatch, fault):
    import os

    from scripts.ops.mirror_decisions import DecisionLedger

    parent = tmp_path / "mirror_loop"
    source, dest = [parent / ("run_20261222_" + s) for s in ("125406", "132059")]
    advisor = _advisor(tmp_path)
    saved = dict(mode="endless_15f", team=3, formation_number=3, gift_systems=["charge","tremor"],
                 starlight_preset="full_3", start_floor=0, outcome="running", modules_before=65,
                 entry_starlight=1159, owned_gifts=["震荡手环"], trial_ledger=dict(advisor.trial_ledger))
    write_json(source / "cycle_summary.json", saved)
    book = DecisionLedger(source)
    layer = 4 if fault == "future" else 2
    book.record(layer, "shop_open", amount=1210)
    book.record(layer, "empty_s1", sinner=20 if fault=="bad_index" else 2)
    if fault != "unclosed":
        book.record(layer, "shop_close", amount=500)
    if fault == "replacement":
        write_json(book.path, dict(read_json(book.path), run="changed"))
    beat = dict(floor=3, scene="theme_pack", progress_seq=21, started_at=100, last_progress_at=210,
                last_touch_at=210, modules_before=65)
    write_json(source/"last_progress.json", beat)
    write_json(tmp_path/"latest_progress.json", beat)
    dest.mkdir()
    shot = dest / "resume_before.png"
    shot.touch()
    os.utime(shot, (212,212))
    monkeypatch.setattr(recovery, "current_game_start", lambda: 80)
    monkeypatch.setattr(recovery, "time", SimpleNamespace(time=lambda: 214))
    assert recovery.restore_reload(advisor, dest, 3, team=3)
    assert advisor.exhausted_s1 == ({2} if fault=="ok" else set())
    advisor.last_floor_retries = [[1,2,12]]
    advisor.reset()
    assert not advisor.exhausted_s1 and not advisor.last_floor_retries


@pytest.mark.parametrize("case", ["ok", "title", "other", "crop", "conflict", "second", "wrong_wave",
                                  "wrong_marker", "early", "not_extreme", "new_game", "modal"])
def test_surviving_second_turn_uses_matching_independent_reads_without_retry(monkeypatch, tmp_path, case):
    from PIL import Image

    from module.expert import extreme_battle
    from scripts.ops import inspect_screen

    info = dict(mode="endless_15f", floor=9 if case == "early" else 10, started_at=100, modules_before=63,
                last_scene="battle" if case == "not_extreme" else "extreme_battle",
                last_wave_turn=[1, 1, 1 if case == "wrong_marker" else 2])
    initial = dict(_live("battle"), wave_hint=None, floor_hint=None)
    starts = iter((90, 91 if case == "new_game" else 90))
    monkeypatch.setattr(recovery, "current_game_start", lambda: next(starts))
    captures = []

    def inspect(*, save_path, **kwargs):
        Image.new("RGB", (2560, 1440)).save(save_path)
        captures.append(save_path)
        return dict(initial, saved_path=str(save_path), danger_flags=["modal"] if case == "modal" else [],
                    ocr_items=[dict(text="3" if case == "conflict" else "2", cx=142, cy=146, score=.92)]), 0

    def read(*args, **kwargs):
        labels = ["ENEMY" if case == "title" else "WAVE", "1/2" if case == "wrong_wave" else "1/1", "TURN",
                  "3" if case == "other" else "2"]
        return [dict(text=w, score=.99 if i < 3 else .74) for i, w in enumerate(labels)]

    monkeypatch.setattr(recovery, "inspect_screen", inspect)
    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", read)
    monkeypatch.setattr(extreme_battle, "_read_turn_digits", lambda crop:
                        "3" if case == "crop" or (case == "second" and len(captures) > 1) else "2")
    if case == "modal":
        with pytest.raises(recovery.RecoveryDenied):
            recovery.verify_surviving_battle(info, initial, tmp_path, ":2")
        return
    assert recovery.verify_surviving_battle(info, initial, tmp_path, ":2") == (case == "ok")
    if case == "ok":
        assert len(set(captures)) == 2 and info["verified_hud"] == ["WAVE 1/1", 2]
        assert "pending_retry" not in info and info["last_wave_turn"] == [1, 1, 2]


@pytest.mark.parametrize("fault", ["ok", "pack", "other", "wrong_game", "stale", "missing", "changed", "turn",
                                    "retry", "advanced", "submitted", "unrelated", "newer", "same", "modal"])
def test_solo_second_action_needs_two_stalled_frames_and_two_live_boards(tmp_path, monkeypatch, fault):
    import os
    import time

    import cv2
    import numpy as np

    from scripts.ops import mirror_stalled_board as board

    now = time.time()
    source, target = (tmp_path / name for name in ("run_20261228_140419", "run_20261228_145500"))
    source.mkdir()
    target.mkdir()
    base = now - (3000 if fault == "stale" else 500)
    frames = [source / f"stuck_oscillation_f13_{int(base+t)}.jpg" for t in (300, 490)]
    for n, path in enumerate(frames):
        cv2.imwrite(str(path), np.full((8, 8, 3), n, np.uint8))
        os.utime(path, (base+300+n*190,)*2)
    if fault == "missing":
        frames[0].unlink()
    if fault == "newer":
        (tmp_path / "run_20261228_145000").mkdir()
    marker = [1, 1, 8]
    obs = dict(marker=marker, wheel_hold="unresolved", departed=False, key=False, slots=1)
    first = dict(floor=13, stalled=True, last_wave_turn=marker, verified_advances=6, battle_restarts=0,
                 deadline_reached=False, clash_observations=[obs])
    second = dict(first, verified_advances=int(fault == "advanced"), progress_updates=0,
                  last_wave_turn=[1, 1, 7] if fault == "turn" else marker,
                  clash_observations=[dict(obs, key=fault == "submitted")])
    h = dict(scene="extreme_battle", started_at=base+110, last_progress_at=base+320, floor=13, progress_seq=68,
             modules_before=63)
    s = dict(mode="endless_15f", team=3, formation_number=3, starlight_preset="full_3", outcome="stuck_repeated_battle",
             gift_systems=["charge", "tremor"], noir_dyehouse=True, noir_faust="10212", modules_before=63,
             entry_starlight=1146, telemetry=dict(defeats=0, hopeless_aborts=0), max_floor=13,
             battle_events=[first, dict(second, recent_wave_turns=[marker])], recovery=dict(floor=13 if fault=="retry" else 10))
    packet = dict(outcome=s["outcome"], max_floor=13, timestamp=base+495, last_progress=h,
                  forensic_image_path=str(frames[1]), last_battle=second)
    write_json(source / "handoff_packet.json", packet)
    write_json(source / "cycle_summary.json", s)
    write_json(source / "last_progress.json", h)
    monkeypatch.setattr(recovery, "current_game_start", lambda: base+ (120 if fault == "wrong_game" else 10))
    monkeypatch.setattr(recovery, "_selected_pack", lambda *a: "其他" if fault == "pack" else "Spiders: The Index")
    monkeypatch.setattr(recovery.managed_display, "matches", lambda display: display == ":2")
    reads = []
    def capture(*, save_path, **kw):
        reads.append(save_path)
        cv2.imwrite(str(save_path), np.full((8, 8, 3), 3 if fault == "same" else 2+len(reads), np.uint8))
        return dict(_live("battle", "胜率", "伤害"), floor_hint=None, saved_path=str(save_path),
                    danger_flags=["other"] if fault=="modal" else []), 0

    def counters(frame):
        n = int(frame[0, 0, 0])
        if fault == "other":
            return None
        change = fault == "changed" and n == 1 or fault == "unrelated" and n == 4
        return (8, 43690 + int(change))

    monkeypatch.setattr(board, "solo_board", counters)
    monkeypatch.setattr(recovery, "inspect_screen", capture)
    if fault not in ("ok", "unrelated", "modal", "newer", "same"):
        with pytest.raises(recovery.RecoveryDenied):
            recovery.checkpoint(source, "endless_15f", 3, "full_3")
        return
    info = recovery.checkpoint(source, "endless_15f", 3, "full_3")
    assert info["solo_stop"] and info["last_wave_turn"] == marker and info["solo_hp"] == 43690
    if fault == "modal":
        with pytest.raises(recovery.RecoveryDenied):
            recovery.verify_short_board(source, target, info, ":2")
    else:
        assert recovery.verify_short_board(source, target, info, ":2") == (fault == "ok")
        if fault == "ok":
            assert len(set(reads)) == 2


@pytest.mark.parametrize("fault", ["ok", "short", "other", "weak", "extra", "empty", "twice"])
def test_index_hp_needs_two_independent_views_with_baseline_margin(monkeypatch, fault):
    import numpy as np

    from module.expert import extreme_battle as battle
    from scripts.ops import inspect_screen, mirror_stalled_board

    monkeypatch.setattr(battle, "_fielded_layout", lambda f: [True, False])
    monkeypatch.setattr(battle, "_is_ego_wheel_open", lambda f: (False, ""))
    monkeypatch.setattr(battle, "_wheel_board_visible", lambda *a: True)
    monkeypatch.setattr(battle, "_compact_lit_gear", lambda *a: (1458, 1121))
    monkeypatch.setattr(battle, "_read_wave_turn", lambda *a: ("1/1", "8"))
    monkeypatch.setattr(battle, "detect_battle_columns_bgr", lambda f: [dict(solo_chain=True)]*2)
    sizes = []

    def read(crop, quiet):
        sizes.append(crop.size)
        # With the baseline too close to the edge, the leading 4 was lost at .996.
        if (fault == "empty" and len(sizes) == 1) or fault == "twice":
            return []
        if crop.height < 48:
            return [dict(text="3690", score=.996)]
        if crop.height < 3*40 or crop.convert("RGB").getpixel((5, 5)) != (184, 184, 184):
            return [dict(text="06955", score=.56)]
        if len(sizes) == 1:
            return [dict(text="43690", score=.997)]
        number = {"short": "3690", "other": "43699"}.get(fault, "43690")
        return [dict(text=number, score=.91 if fault == "weak" else .996)] * (2 if fault == "extra" else 1)

    monkeypatch.setattr(inspect_screen, "_run_ocr_on_image", read)
    frame = np.full((1440, 2560, 3), (52, 74, 184), np.uint8)
    result = mirror_stalled_board.solo_board(frame)
    assert result == ((8, 43690) if fault in ("ok", "empty") else None)
    assert len(set(sizes)) == (3 if fault in ("empty", "twice") else 2)


@pytest.mark.parametrize("fault", ["ok", "extra", "payment", "other", "earlier", "wrong_hp", "interloper"])
def test_solo_can_only_cross_a_single_unacted_read_failure(monkeypatch, tmp_path, fault):
    import os
    import time

    import cv2
    import numpy as np

    from scripts.ops import mirror_stalled_board as board

    source, prior, target = [tmp_path / ("run_20261228_" + s) for s in ("140419", "150331", "150833")]
    for folder in (source, prior, target):
        folder.mkdir()
    now = time.time()
    info = dict(source=source.name, team=3, mode="endless_15f", floor=13, solo_hp=43690,
                last_wave_turn=[1, 1, 8], interrupted_at=now-360)
    shot = prior / "recover_battle_1.png"
    cv2.imwrite(str(shot), np.zeros((8, 8, 3), np.uint8))
    os.utime(shot, (now-400,)*2 if fault == "earlier" else (now-10,)*2)
    summary = dict(mode="endless_15f", team=3, outcome="recovery_denied", timestamp="2026-12-28 15:03:39",
                   error_detail="other" if fault == "other" else "未核实原战斗与行动槽，保留现场")
    if fault == "payment":
        summary["modules_after"] = 58
    write_json(prior / "cycle_summary.json", summary)
    if fault == "extra":
        write_json(prior / "recovery.json", info)
    if fault == "interloper":
        (tmp_path / "run_20261228_150101").mkdir()
    monkeypatch.setattr(board, "solo_board", lambda f: (8, 43691 if fault == "wrong_hp" else 43690))
    assert board.solo_source(source, target, info) == (fault == "ok")


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "black",
        "repeat",
        "first_reward",
        "second_purchase",
        "third_cancel",
        "other_floor",
        "not_farm",
        "unmanaged",
        "still_moving",
        "sideways",
        "outside",
        "reused",
        "not_full",
        "wrong_size",
        "lost",
        "no_body",
    ],
)
def test_only_verified_farm_levelup_can_settle_after_vertical_motion(monkeypatch, case):
    from PIL import Image

    from tasks.mirror import mirror

    run = object.__new__(mirror.Mirror)
    run._receipt_submitted = True
    run.observe_receipt = lambda shot: pytest.fail("must never claim again")
    run.shop = SimpleNamespace(farm_hard=case != "not_farm")
    run.expert_advisor = SimpleNamespace(dual_farm=case != "unmanaged")
    run.floor = 4 if case == "other_floor" else 5
    size = (1280, 720) if case == "wrong_size" else (2560, 1440)
    frames = [Image.new("L", size, c) for c in (30, 60, 90)]
    if case == "reused":
        frames[-1] = frames[1]
    points = [(1235, 931) if case == "black" else (1234, 933), (1233, 940), (1233, 940)]
    if case == "sideways":
        points[1] = (1245, 940)
    if case == "outside":
        points[0] = (1234, 914)
    if case == "still_moving":
        points[2] = (1233, 944)
    if case == "lost":
        points[2] = None
    state = SimpleNamespace(i=0)
    clicks = []

    def find(asset, **kw):
        assert asset.endswith("rewards_acquired_assets.png")
        if kw.get("take_screenshot"):
            state.i += 1
            fake.screenshot = frames[state.i]
        return points[state.i]

    def read(pixels):
        tick = int(pixels[0, 0, 0])
        labels = [
            ("通行证等级提升", 1279, 510),
            ("通行证等级", 881, 642),
            ("通行证经验", 1175, 658),
            ("确认", 1310, 936),
            ("探索完成", 474, 257),
            ("5层[HARD]", 471, 843),
            ("总进度", 474, 974),
            ("100%", 470, 1075),
        ]
        if case == "not_full":
            labels.pop()
        if case == "no_body":
            labels.pop(2)
        for name, ts, word in [
            ("first_reward", 30, "获得奖励"),
            ("second_purchase", 60, "购买"),
            ("third_cancel", 90, "取消"),
        ]:
            if case == name and tick == ts:
                labels.append((word, 1205, 850))
        return SimpleNamespace(
            txts=[t for t, _, _ in labels],
            scores=[0.98] * len(labels),
            boxes=[[[x - 8, y - 8], [x + 8, y + 8]] for _, x, y in labels],
        )

    fake = SimpleNamespace(
        screenshot=frames[0], find_element=find, mouse_action_with_pos=lambda pos, **kw: clicks.append(pos) or True
    )
    monkeypatch.setattr(mirror, "auto", fake)
    monkeypatch.setattr(mirror.ocr, "run", read)
    if case in ("ok", "black", "repeat"):
        assert run._dismiss_reward_receipt()
        if case == "repeat":
            with pytest.raises(mirror.cannotOperateGameError):
                run._dismiss_reward_receipt()
        assert clicks == [points[2]] and state.i == 2
    else:
        with pytest.raises(mirror.cannotOperateGameError):
            run._dismiss_reward_receipt()
        assert not clicks
