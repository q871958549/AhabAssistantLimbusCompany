"""A farm, a manual launch or an old directory cannot be adopted as a 15F worker."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.ops import mirror_loop as loop
from scripts.ops.mirror_state import write_json

PUSH = loop.LOOP_DIR / "run_20261220_045300"


@pytest.mark.parametrize("stage", ["STARTING", "RUNNING"])
@pytest.mark.parametrize("games", [[456], []])
def test_stale_coordinator_never_manages_a_different_controller(monkeypatch, tmp_path, stage, games):
    old = tmp_path / "run_previous"
    write_json(old / "last_progress.json", {"floor": 12, "scene": "battle", "last_progress_at": 1})
    state = {"phase": stage, "run_dir": str(old)}
    monkeypatch.setattr(loop, "load_state", lambda: state.copy())
    monkeypatch.setattr(loop, "save_state", lambda s: state.update(s))
    monkeypatch.setattr(loop, "log", lambda *a: None)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([101, 102], games))
    monkeypatch.setattr(loop.wd, "kill_runner", lambda p: pytest.fail("foreign PID"))
    monkeypatch.setattr(loop.subprocess, "run", lambda *a, **kw: pytest.fail("external action"))
    assert loop.tick() == 0
    assert state["phase"] == stage
    assert not (old / "cycle_summary.json").exists()
    assert not (old / "handoff_packet.json").exists()


@pytest.mark.parametrize("case", [
    "own", "resume", "wrong_mode", "wrong_path", "other_run", "farm", "multiple", "unknown",
    "missing_proc", "no_record", "wrong_unit", "different_main", "daily", "ambiguous", "timeout",
])
def test_push_identity_requires_matching_unit_command_and_directory(monkeypatch, tmp_path, case):
    state = {"phase": "RUNNING", "run_dir": str(PUSH)}
    folder = PUSH
    if case == "no_record":
        state.pop("run_dir")
    elif case == "farm":
        folder = loop.LOOP_DIR.parent / "farm_20261220_045300"
        state["run_dir"] = str(folder)
    elif case == "other_run":
        folder = loop.LOOP_DIR / "run_20261220_045301"
    script = str(loop.wd.RUNNER_SCRIPT)
    if case == "daily":
        script = "scripts/ops/run_daily_once.py"
    if case == "wrong_path":
        script = "/tmp/run_mirror_cycle.py"
    args = ["python", "-u", script, *loop.wd.RUNNER_ARGS]
    if case == "wrong_mode":
        args[4] = "farm_hard"
    if case == "ambiguous":
        args += ["--mode", "farm_hard"]
    if case == "resume":
        args += ["--recover-from", str(PUSH.parent / "run_20261220_031000")]
    args += ["--out-dir", str(folder)]
    proc = tmp_path / "101"
    proc.mkdir()
    (proc / "cwd").symlink_to(loop.ROOT, target_is_directory=True)
    if case != "missing_proc":
        (proc / "cmdline").write_bytes(("\0".join(args)+"\0").encode())
    unit = "aalc-mirror-review-farm" if case == "wrong_unit" else loop.RUNNER_UNIT
    (proc / "cgroup").write_text(f"0::/user.slice/app.slice/{unit}.service\n")

    def show(cmd, **kwargs):
        assert cmd[:4] == ["systemctl", "--user", "show", loop.RUNNER_UNIT]
        if case == "timeout":
            raise loop.subprocess.TimeoutExpired(cmd, 5)
        pid = 102 if case == "different_main" else 101
        return SimpleNamespace(returncode=int(case == "unknown"), stdout=f"ActiveState=active\nMainPID={pid}\n")

    monkeypatch.setattr(loop, "_run", show)
    runners = [101, 102] if case == "multiple" else [101]
    assert loop._owns_push(state, runners, proc=tmp_path) is (case in ("own", "resume"))


@pytest.mark.parametrize("changed", ["owner", "paused", "run"])
def test_stale_capture_is_discarded_after_control_changes(tmp_path, monkeypatch, changed):
    directory = tmp_path / "run_previous"
    write_json(directory / "last_progress.json", {"floor": 12, "scene": "battle", "last_progress_at": 1})
    state = {"phase": "RUNNING", "run_dir": str(directory)}
    runners = [101]
    monkeypatch.setattr(loop, "load_state", lambda: state.copy())
    monkeypatch.setattr(loop, "log", lambda *a: None)
    monkeypatch.setattr(loop, "_owns_push", lambda s, p: p == [101])
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: (runners.copy(), [456]))
    monkeypatch.setattr(loop.wd, "kill_runner", lambda p: pytest.fail("no stop"))
    monkeypatch.setattr(loop, "save_state", lambda s: pytest.fail("stale state"))

    def capture(cmd, **kw):
        assert Path(cmd[1]).name == "inspect_screen.py"
        if changed == "owner":
            runners[:] = [102]
        if changed == "paused":
            state["phase"] = "PAUSED"
        if changed == "run":
            state["run_dir"] = str(tmp_path / "run_next")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(loop.subprocess, "run", capture)
    assert loop.tick() == 0
    assert not (directory / "cycle_summary.json").exists()
    assert not (directory / "handoff_packet.json").exists()


@pytest.mark.parametrize("panel", ["event", "sapling"])
@pytest.mark.parametrize("case", [
    "legacy", "managed", "ambiguous", "busy", "displaced", "new_game", "new_owner",
    "scope_lost", "paused", "reviewed", "unconfirmed", "refused",
])
def test_pending_panel_handoff_follows_the_same_isolated_game(tmp_path, monkeypatch, case, panel):
    from scripts.ops import farm_chain, inspect_screen
    from scripts.ops import mirror_recovery as recovery

    run, bundle = tmp_path / "run_previous", tmp_path / "ticket" / "bundle.md"
    local = dict(run=run.name, mode="local", analysis="event")
    write_json(run / "cycle_summary.json", {"outcome": "stuck_stale_heartbeat"})
    write_json(bundle.with_name("local-review.json"), local)
    bundle.touch()
    state = dict(phase="WAIT_RESOURCES", ticket="ticket", run_dir=str(run), wait_reason="no route",
                 triage_digest=loop._triage_digest(local, run.name), last_bundle=str(bundle))
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    loop.save_state(state)
    monkeypatch.setattr(loop, "log", lambda s: None)
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: True)
    calls, launches = [], []
    display = ":2" if case == "legacy" else None if case == "ambiguous" else ":3"

    def scan():
        busy = case == "busy" or (case == "new_owner" and calls)
        return ([101] if busy else [], [789] if calls and case == "new_game" else [456])

    def ready(info, target):
        calls.append(target)
        if case == "paused":
            loop.save_state(dict(state, phase="PAUSED"))
        if case == "reviewed":
            write_json(bundle.with_name("review.json"), dict(ticket="ticket"))
        return case != "unconfirmed"

    def launch(s):
        launches.append(s["recover_from"])
        return case != "refused"

    monkeypatch.setattr(loop.wd, "scan_procs", scan)
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda games: not (calls and case == "scope_lost"))
    monkeypatch.setattr(inspect_screen, "_managed_probe_display",
                        lambda: ":4" if calls and case == "displaced" else display)
    monkeypatch.setattr(recovery, "checkpoint", lambda *a: {f"{panel}_stop": True, "floor": 15})
    monkeypatch.setattr(recovery, f"pending_{panel}_ready", ready)
    monkeypatch.setattr(loop, "_launch_runner", launch)
    if case in {"paused", "reviewed"}:
        monkeypatch.setattr(farm_chain, "start_after_push", lambda *a: pytest.fail("stale handoff"))
        monkeypatch.setattr(loop, "dispatch_analyst", lambda *a: pytest.fail("stale dispatch"))
        loop.handoff(state, 0)
        assert loop.load_state()["phase"] == ("PAUSED" if case == "paused" else "WAIT_RESOURCES")
    else:
        assert loop._resume_pending_event(state, bundle) is (case in {"legacy", "managed"})
    assert calls == ([] if case in {"ambiguous", "busy"} else [display])
    assert launches == ([str(run)] if case in {"legacy", "managed", "refused"} else [])
    if case == "refused":
        assert state == loop.load_state() and "recover_from" not in state


@pytest.mark.parametrize("case", ["ok", "debit", "disagree", "missing", "stale", "bad_menu", "foreign",
                                  "confirmed", "low", "other", "late", "replacement", "returned"])
def test_refused_skill_needs_two_bound_lobbies_before_resuming(tmp_path, monkeypatch, case):
    import os

    from scripts.ops import mirror_credit as credit
    from scripts.ops import mirror_recovery as recovery

    source = tmp_path / "run_20261220_072556"
    source.mkdir()
    for name, stamp in (("lobby_before.png", 99), ("skill_refusal_choice_frame.png", 173),
                        ("skill_refusal_quote_frame.png", 174), ("lobby_after.png", 184),
                        ("cycle_summary.json", 185)):
        f = source / name
        if case == "missing" and name.startswith("lobby_before"):
            continue
        f.touch()
        if case == "stale" and name == "lobby_after.png":
            stamp = 95
        os.utime(f, (stamp, stamp))
    h = dict(scene="shop", floor=3, modules_before=91, started_at=100, last_touch_at=160)
    refusal = dict(before=1287, slot=0, reason="预计余额与报价不符", offer=["替换希斯克利夫的技能", 240],
                   choice_frame="skill_refusal_choice_frame.png", quote_frame="skill_refusal_quote_frame.png")
    shop = dict(entry=1407, exit=None, returned=case == "returned", unconfirmed=1, skill_refusal=refusal)
    s = dict(outcome=recovery.SKILL_REFUSAL, mode="endless_15f", starlight_preset="full_3", team=2, start_floor=0,
             error_detail="技能替换报价或画面不符，未提交购买", modules_before=91, modules_after=None, entry_starlight=1311,
             interrupted_at=175, max_floor=3, floor_decisions=[dict(floor=3, shops=[shop])])
    if case == "late":
        h["last_touch_at"] = 180
    if case == "foreign":
        s["team"] = 1
    if case == "confirmed":
        s["modules_after"] = 86
    if case == "other":
        s["outcome"] = "exception:RuntimeError"
    if case == "low":
        h["modules_before"] = s["modules_before"] = 9
    monkeypatch.setattr(recovery, "current_game_start", lambda: 150 if case == "replacement" else 10)
    monkeypatch.setattr(credit, "_unchanged_drive_balance",
                        lambda files, amount: len(files) == 2 and amount == 91 and case != "bad_menu")
    monkeypatch.setattr(credit, "_offer_region", lambda f, *a, **kw:
                        ["86"] if case == "debit" else ["91", "9"] if case == "disagree" else ["91"])
    checked = recovery._recheck_refused_skill(source, s, h)
    if case == "ok":
        assert checked == dict(s, modules_after=91) and recovery.skipped_skill_quote(checked)
        assert s["modules_after"] is None
    else:
        assert checked == s


@pytest.mark.parametrize("case", ["ok", "weak", "mixed", "no_engine", "conflict", "missing", "rotated"])
def test_isolated_balance_requires_two_upright_reads_without_conflict(monkeypatch, case):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    def detect(patch):
        width = patch.shape[1]
        if width in (370, 772):
            large = width == 772
            x, y = (564, 110) if large else (274, 47)
            stamina = (280, 236) if large else (132, 110)
            return SimpleNamespace(txts=("19" if case == "conflict" and not large else "LG", "13/135"),
                                   boxes=([(x, y)], [stamina]), scores=(.99 if case == "conflict" and not large else .73, .99))
        if width == 180 and case != "missing":
            return SimpleNamespace(txts=("91",), boxes=(), scores=(.83 if case == "weak" else .99,))
        return SimpleNamespace(txts=("LG",), boxes=(), scores=(.68,))

    ocr = SimpleNamespace(run=detect)
    if case != "no_engine":
        ocr.engine = object()
    answers = iter(["91", "19" if case == "mixed" else "16" if case == "rotated" else "91"])
    monkeypatch.setattr(runner.recovery, "upright_digits", lambda engine, pixels: next(answers))
    monkeypatch.setattr(runner, "_load_runtime", lambda: dict(auto=None, ScreenShot=None, np=np, ocr=ocr))
    result = runner.read_lobby_resources(Image.new("RGB", (2560, 1440)))
    assert result[:3] == (91 if case == "ok" else None, 13, 135)


@pytest.mark.parametrize("case", [
    "ok", "conflict", "weak_conflict", "weak_letter", "other_letter", "shift", "other_frame", "bad_height",
    "stamina", "missing", "hundreds", "one_digit", "bad_bar", "shadow", "low", "no_engine", "live", "changed",
])
def test_lobby_double_four_needs_geometry_and_two_upright_reads(monkeypatch, case):
    import numpy as np
    from PIL import Image

    from scripts.ops import run_mirror_cycle as runner

    def sample():
        arr = np.zeros((1440, 2560, 3), np.uint8)
        for x in (910, 928):
            if case == "one_digit" and x == 910:
                continue
            arr[1266:1286, x:x+4] = 219
            arr[1274:1297, x+9:x+13] = 219
            if case != "bad_bar":
                arr[1282:1286, x:x+13] = 219
            if case == "shadow":
                arr[1286:1295, x:x+6] = 219
        if case == "hundreds":
            arr[1266:1296, 896:900] = 210
        return Image.fromarray(arr[:1439] if case == "bad_height" else arr)

    def detect(patch):
        w = patch.shape[1]
        if w in (370, 772):
            x, y = (570, 110) if w == 772 else (277, 47)
            return SimpleNamespace(txts=("h", "?" if case == "stamina" else "2/135"),
                                   boxes=([(x, y)], [(131, 111 if w == 370 else 236)]), scores=(.96, .98))
        if w == 392:
            return SimpleNamespace(txts=("4" if case in ("conflict", "weak_conflict") else "44",),
                                   boxes=([(191, 99)],), scores=(.99 if case == "conflict" else .82,))
        return SimpleNamespace(txts=("b" if case == "other_letter" else "h",),
                               boxes=([(43 if case == "shift" else 86, 42)],),
                               scores=(.72 if case == "weak_letter" else .97,))

    calls = []
    def upright(engine, pixels):
        calls.append(pixels.shape)
        if len(calls) == 2:
            return {"other_frame": "48", "low": "4", "missing": None}.get(case, "44")
        return "44"
    shots = [sample(), sample(), sample()]
    if case == "changed":
        shots[1] = shots[2] = Image.new("RGB", (2560,1440))
    reads = iter(shots)
    rt = dict(auto=SimpleNamespace(mouse_to_blank=lambda: None), np=np,
              ScreenShot=SimpleNamespace(take_screenshot=lambda **kw: next(reads)),
              ocr=SimpleNamespace(run=detect) if case == "no_engine" else SimpleNamespace(run=detect, engine=object()))
    monkeypatch.setattr(runner, "_load_runtime", lambda: rt)
    monkeypatch.setattr(runner.recovery, "upright_digits", upright)
    monkeypatch.setattr(runner.time, "sleep", lambda s: None)
    out = runner.read_lobby_resources(None if case in ("live", "changed") else shots[0])
    assert out[0] == (44 if case in ("ok", "live") else None)
    if case in ("ok", "live"):
        assert calls == [(80, 138, 3), (78, 77, 3)] * (2 if case == "live" else 1)
    if case == "live":
        assert out[3] is shots[1]
