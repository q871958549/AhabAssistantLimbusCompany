"""Local handoff should turn a verified repair into one guarded same-save launch."""

from types import SimpleNamespace

import pytest

from scripts.ops import mirror_calendar as cal
from scripts.ops import mirror_loop as loop
from scripts.ops import mirror_recovery as recovery
from scripts.ops.mirror_state import write_json


@pytest.fixture
def handoff(monkeypatch, tmp_path):
    from scripts.ops import daily_schedule, inspect_screen, mirror_repair

    monkeypatch.setattr(daily_schedule, "RUNNER", tmp_path / "runner.lock")
    monkeypatch.setattr(mirror_repair, "OPS", tmp_path.parent)
    monkeypatch.setattr(mirror_repair, "_files", lambda *_: [source])
    source = tmp_path / "run_20261230_095201"
    bundle = tmp_path / "handoff_20261230_115428_3457618" / "bundle.md"
    mode = "endless_15f"
    name = source.name
    info = dict(
        source=name,
        mode=mode,
        team=3,
        preset="full_3",
        floor=15,
        attempt=1,
        modules_before=62,
        entry_starlight=1171,
        calendar_six=True,
        last_wave_turn=[1, 3, 1],
        confirmed_pack=cal.PACK,
    )
    summary = dict(
        mode=mode,
        team=3,
        outcome="stuck_repeated_battle",
        max_floor=15,
        modules_before=62,
        entry_starlight=1171,
        starlight_preset="full_3",
        battle_events=[],
        recovery={"noir_deployment": {"game": 9}},
    )
    local = dict(run=name, mode="local", analysis="verify saved board")
    old = "1" * 40
    state = dict(
        phase="WAIT_RESOURCES",
        ticket=bundle.parent.name,
        run_dir=str(source),
        wait_reason="local",
        triage_digest=loop._triage_digest(local, name),
        last_bundle=str(bundle),
        base_commit=old,
        commit_at_launch=old,
    )
    write_json(source / "cycle_summary.json", summary)
    write_json(source / "cycle_review.json", dict(summary, run=name, review=["verify"]))
    write_json(
        source / "review-case.json",
        dict(
            run=name,
            commit=old,
            expected="HANDOFF",
            outcome=summary["outcome"],
            issue=loop.review.issue_key(summary),
            max_floor=15,
            battles=[],
            detail="",
            prior_strikes=0,
        ),
    )
    write_json(bundle.with_name("local-review.json"), local)
    bundle.touch()
    monkeypatch.setattr(loop, "LOOP_DIR", tmp_path)
    monkeypatch.setattr(loop, "STATE_PATH", tmp_path / "state.json")
    loop.save_state(state)
    monkeypatch.setattr(loop, "log", lambda s: None)
    monkeypatch.setattr(loop, "_runner_slot_available", lambda: True)
    monkeypatch.setattr(loop, "_farm_unit_active", lambda: False)
    monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([], [89]))
    monkeypatch.setattr(loop, "game_in_loop_scope", lambda g: g == [89])
    monkeypatch.setattr(inspect_screen, "_managed_probe_display", lambda: ":2")
    monkeypatch.setattr(recovery, "checkpoint", lambda *a: dict(info))
    monkeypatch.setattr(loop.review, "replay_case", lambda c: True)
    monkeypatch.setattr(
        loop, "_launch_runner", lambda st: launches.append(st["recover_from"]) or st.update(phase="RUNNING") or True
    )
    launches = []
    return SimpleNamespace(**locals())


def test_native_dispatch_takes_over_after_a_verified_calendar_fix(handoff, monkeypatch):
    from scripts.ops import mirror_input_guard as guard
    from scripts.ops import mirror_local_resume as resume

    f = handoff
    monkeypatch.setattr(guard, "idle", lambda display: True)
    monkeypatch.setattr(resume, "repair_version", lambda *a: "2" * 40)
    monkeypatch.setattr(cal, "verify", lambda src, out, info, d, *, live: src == f.source and not live and d == ":2")
    assert loop._resume_pending_event(f.state, f.bundle)
    assert f.launches == [str(f.source)]
    assert not loop._resume_pending_event(f.state, f.bundle)
    assert f.launches == [str(f.source)]


def test_pointer_motion_is_not_a_lease():
    from scripts.ops.mirror_input_guard import quiet

    def probe(points):
        now = [0.0]

        def wait(n):
            now[0] += n

        it = iter(points)
        return quiet(lambda: next(it), clock=lambda: now[0], wait=wait)

    assert probe([(1, False), (2, False)] + [(3, False)] * 12)
    assert not probe([(x, False) for x in range(22)])
    assert not probe([(1, False), (1, True)] + [(1, False)] * 12)


@pytest.mark.parametrize("fault", ["press", "key", "screen", "other", "safe", "failure"])
def test_isolated_input_only(monkeypatch, fault):
    from Xlib import X, display

    from module.automation.input_handlers import isolated_x11
    from scripts.ops import mirror_input_guard as guard

    monkeypatch.setattr(guard.managed_display, "enabled", lambda: True)
    monkeypatch.setattr(guard.managed_display, "matches", lambda d: d == ":2")
    writes = []

    class Probe:
        def screen(self):
            return SimpleNamespace(root=self)

        def query_pointer(self):
            if fault == "failure":
                raise OSError("lost isolated display")
            return SimpleNamespace(
                same_screen=fault != "screen",
                mask=X.Button1Mask if fault == "press" else X.Mod2Mask,
                root_x=108,
                root_y=532,
            )

        def query_keymap(self):
            return [int(fault == "key")]

    monkeypatch.setattr(display, "Display", lambda d: writes.append(d) or Probe())
    monkeypatch.setattr(isolated_x11, "close_xlib_display_safely", lambda c: writes.append("closed"))
    assert guard.idle(":0" if fault == "other" else ":2") is (fault == "safe")
    assert writes == ([] if fault == "other" else [":2", "closed"])


@pytest.mark.parametrize(
    "fault",
    [
        "offline",
        "mismatched_offline",
        "digest",
        "foreign",
        "submitted",
        "pause",
        "stop",
        "other",
        "forged_case",
        "changed_case",
        "low",
        "low_star",
        "farm",
        "lock",
        "late",
        "later_run",
        "changed_commit",
        "refused",
        "held",
        "held_late",
        "stop_late",
        "retry",
        "old_save",
        "moved",
        "marker",
        "modal",
        "unrelated",
        "absent",
        "after",
        "foreign_display",
    ],
)
def test_wait_revalidates_before_launch(handoff, monkeypatch, fault):
    import fcntl

    from scripts.ops import daily_schedule, mirror_repair
    from scripts.ops import mirror_input_guard as guard
    from scripts.ops import mirror_local_resume as resume
    from scripts.ops.mirror_state import read_json

    f = handoff
    seen = []

    def idle(d):
        seen.append(d)
        return fault != "held" and (fault != "held_late" or len(seen) == 1)

    versions = []

    def version(*args):
        versions.append(1)
        if fault == "unrelated":
            return None
        return "3" * 40 if fault == "changed_commit" and len(versions) > 1 else "2" * 40

    def verify(*a, **kw):
        if fault == "late":
            monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([22], [89]))
        if fault == "later_run":
            monkeypatch.setattr(mirror_repair, "_files", lambda *_: [f.source, f.tmp_path / "run_later"])
        if fault == "stop_late":
            loop.save_state(dict(f.state, phase="PAUSED"))
        if fault == "submitted":
            write_json(f.bundle.with_name("review.json"), dict(ticket=f.state["ticket"]))
        if fault == "changed_case":
            write_json(f.source / "review-case.json", {})
        if fault == "marker":
            f.info["last_wave_turn"] = [1, 3, 2]
        if fault == "modal":
            raise recovery.RecoveryDenied("unsafe")
        if fault == "foreign_display":
            monkeypatch.setattr(f.inspect_screen, "_managed_probe_display", lambda: ":3")
        return fault != "moved"

    monkeypatch.setattr(resume, "repair_version", version)
    monkeypatch.setattr(guard, "idle", idle)
    monkeypatch.setattr(cal, "verify", verify)
    if fault in ("offline", "mismatched_offline"):
        f.state.update(triage_digest="", triage_mode="deterministic")
        write_json(
            f.bundle.with_name("local-review.json"),
            dict(run=f.name if fault == "offline" else "other", mode="deterministic", analysis=""),
        )
    if fault == "digest":
        f.state["triage_digest"] = "wrong"
    if fault == "absent":
        f.bundle.with_name("local-review.json").unlink()
    if fault == "foreign":
        f.state["request_id"] = "in-use"
    if fault == "pause":
        f.state["phase"] = "PAUSED"
    if fault == "stop":
        f.state["user_stop"] = True
    if fault == "other":
        monkeypatch.setattr(loop.wd, "scan_procs", lambda: ([9], [89]))
    if fault == "forged_case":
        write_json(f.source / "review-case.json", dict(read_json(f.source / "review-case.json"), commit="0" * 40))
    if fault == "low":
        f.summary["modules_before"] = f.info["modules_before"] = 19
    if fault == "low_star":
        f.summary["entry_starlight"] = f.info["entry_starlight"] = 1099
    if fault == "after":
        f.summary["modules_after"] = 60
    if fault == "farm":
        monkeypatch.setattr(loop, "_farm_unit_active", lambda: True)
    if fault == "retry":
        f.info["attempt"] = 3
    if fault == "old_save":
        f.info["source"] = "unrelated"
    if fault == "refused":
        monkeypatch.setattr(loop, "_launch_runner", lambda s: False)
    write_json(f.source / "cycle_summary.json", f.summary)
    loop.save_state(f.state)
    with daily_schedule.RUNNER.open("a") as lock:
        if fault == "lock":
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert loop._resume_pending_event(f.state, f.bundle) is (fault == "offline")
    assert f.launches == ([str(f.source)] if fault == "offline" else [])
    if fault == "offline":
        assert f.state["local_recovery"]["attempt"] == 1
        assert not f.bundle.with_name("review.json").exists()
    else:
        assert "local_recovery" not in f.state and "recover_from" not in f.state


@pytest.mark.parametrize("fault", ["ok", "same", "foreign", "unrelated", "dirty", "broken", "not_sha"])
def test_only_a_relevant_committed_change_is_reconsidered(monkeypatch, fault):
    from scripts.ops import mirror_local_resume as resume

    old = "1" * 40
    new = "2" * 40

    def run(command, **kw):
        if "rev-parse" in command:
            return SimpleNamespace(stdout=old if fault == "same" else new, returncode=int(fault == "broken"))
        if "merge-base" in command:
            return SimpleNamespace(returncode=int(fault == "foreign"))
        assert "diff" in command
        if old not in command:
            return SimpleNamespace(returncode=int(fault == "dirty"))
        assert "module/expert/extreme_battle.py" in command
        return SimpleNamespace(returncode=int(fault != "unrelated"))

    monkeypatch.setattr(loop, "_run", run)
    assert resume.repair_version(loop, "HEAD" if fault == "not_sha" else old, "calendar_six") == (
        new if fault == "ok" else None
    )


@pytest.mark.parametrize("fault", ["ok", "removed", "foreign", "held", "retry", "wrong_reason"])
def test_stalled_deployment_needs_replay_and_same_ledger(handoff, monkeypatch, fault):
    from scripts.ops import (
        mirror_input_guard as guard,
    )
    from scripts.ops import (
        mirror_local_resume as resume,
    )
    from scripts.ops import (
        mirror_noir_deployment as deployment,
    )
    from scripts.ops import (
        mirror_noir_opening as noir,
    )
    from scripts.ops.mirror_state import read_json

    f = handoff
    f.info.pop("calendar_six")
    f.info.update(floor=6, noir_deployment=dict(game=9))
    f.summary.update(outcome="exception:RuntimeError", error_detail=noir.ERROR, max_floor=6)
    issue = loop.review.issue_key(f.summary)
    f.state.update(phase="STALLED", previous_issue=issue, infra_strikes=1, wait_reason=noir.MISMATCH)
    if fault == "foreign":
        f.state["dispatch_id"] = "already_owned"
    if fault == "wrong_reason":
        f.state["wait_reason"] = "another reason"
    if fault == "retry":
        f.info["repair"] = dict(kind="other")
    loop.save_state(f.state)
    write_json(f.source / "cycle_summary.json", f.summary)
    write_json(f.source / "cycle_review.json", dict(f.summary, run=f.name, review=["map"]))
    case = f.source / "review-case.json"
    write_json(
        case,
        dict(
            read_json(case),
            max_floor=6,
            issue=issue,
            expected="STALLED",
            resume_checked=False,
            outcome=f.summary["outcome"],
            detail=noir.ERROR,
        ),
    )
    monkeypatch.setattr(guard, "idle", lambda d: fault != "held")
    monkeypatch.setattr(resume, "repair_version", lambda *a: "2" * 40)
    monkeypatch.setattr(recovery, "inspect_screen", lambda **kw: ({}, 0))
    monkeypatch.setattr(deployment, "verify", lambda *a: True)
    if fault == "removed":
        case.unlink()
    assert resume.pending(loop, f.state, stalled=True) is (fault == "ok")
    assert len(f.launches) == int(fault == "ok")
    assert f.state["infra_strikes"] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "unconfirmed",
        "input",
        "count",
        "same",
        "budget",
        "reset",
        "no_source",
        "new_version",
        "restarted",
        "duplicate",
        "foreign",
    ],
)
def test_a_request_cannot_stand_in_for_progress(handoff, monkeypatch, fault):
    from scripts.ops import mirror_local_resume as resume

    f = handoff
    target = f.tmp_path / "run_20261230_124012"
    attempt = 2
    receipt = dict(
        f.info,
        attempt=attempt,
        resumed_scene="battle",
        confirmed_at=10,
        crab_six=True,
        confirmed_pack="去海边激蟹",
        last_wave_turn=[1, 1, 3],
    )
    receipt.pop("calendar_six")
    dispatch = dict(
        source=f.name,
        target=target.name,
        result="requested",
        floor=15,
        attempt=attempt,
        kind="crab_six",
        verified_version="2" * 40,
    )
    f.state.update(run_dir=str(target), local_recovery=dispatch, commit_at_launch="2" * 40, phase="RUNNING")
    before = dict(floor=15, last_wave_turn=[1, 1, 3], hard_limit_remaining_sec=600)
    write_json(f.source / "cycle_summary.json", dict(f.summary, battle_events=[before]))
    event = dict(
        before,
        hard_limit_remaining_sec=540,
        verified_advances=1,
        attempt_advances=1,
        last_restart_from=None,
        battle_restarts=0,
        last_wave_turn=[1, 1, 4],
        recent_wave_turns=[[1, 1, 3], [1, 1, 4]],
        deadline_reached=False,
        deadline_kind=None,
        last_advance_age_sec=1,
        stalled=False,
    )
    if fault == "unconfirmed":
        event["unconfirmed_wave_turn"] = [1, 1, 5]
    if fault == "input":
        event.update(verified_advances=0, attempt_advances=0, last_advance_age_sec=None)
    if fault == "count":
        receipt["attempt"] = 1
    if fault == "same":
        event["last_wave_turn"] = [1, 1, 3]
    if fault == "budget":
        event["hard_limit_remaining_sec"] = 1800
    if fault == "reset":
        event["last_wave_turn"] = [1, 1, 1]
    if fault == "new_version":
        dispatch["verified_version"] = "3" * 40
    if fault == "restarted":
        event["battle_restarts"] = 1
    if fault == "foreign":
        dispatch["source"] = "run_20261230_104050"
    if fault == "duplicate":
        dispatch.update(result="advanced", confirmed_marker=[1, 1, 5])
    if fault != "no_source":
        write_json(target / "recovery.json", receipt)
    write_json(
        target / "cycle_summary.json",
        dict(f.summary, recovery=receipt, battle_events=[event], opening_cost=0, start_floor=15, advisor_source=f.name),
    )
    notices = []
    monkeypatch.setattr(loop, "log", notices.append)
    resume.note_progress(loop, f.state)
    resume.note_progress(loop, f.state)
    assert len(notices) == int(fault == "ok")
    if fault == "ok":
        assert dispatch["confirmed_marker"] == [1, 1, 4] and dispatch["result"] == "advanced"
    elif fault == "duplicate":
        assert dispatch["confirmed_marker"] == [1, 1, 5]
    else:
        assert dispatch["result"] == "requested"
    assert dispatch["attempt"] == 2


@pytest.mark.parametrize("case", ["normal", "dup", "changed", "denied"])
def test_crab_rechecks_second_attempt_without_starting_another_game(handoff, monkeypatch, case):
    from scripts.ops import mirror_input_guard as guard
    from scripts.ops import mirror_local_resume as resume
    from scripts.ops import mirror_stalled_board as board

    f = handoff
    f.info.pop("calendar_six")
    f.info.update(crab_six=True, attempt=2, last_wave_turn=[1, 1, 3], confirmed_pack="去海边激蟹")
    f.summary["recovery"] = {"boss_map": True, "floor": 15, "attempt": 1}
    write_json(f.source / "cycle_summary.json", f.summary)
    if case == "dup":
        f.state["local_recovery"] = dict(source=f.name, result="requested")
        loop.save_state(f.state)

    def pre(src, out, info, display, *, live):
        assert src == f.source and info == f.info and not live and display == ":2"
        if case == "changed":
            write_json(f.source / "cycle_summary.json", dict(f.summary, modules_after=45))
        return case != "denied"

    monkeypatch.setattr(guard, "idle", lambda d: True)
    monkeypatch.setattr(resume, "repair_version", lambda *a: "2" * 40)
    monkeypatch.setattr(board, "verify_final_crab", pre)
    assert loop._resume_pending_event(f.state, f.bundle) is (case == "normal")
    if case == "normal":
        assert f.state["local_recovery"]["attempt"] == 2
        assert f.state["local_recovery"]["result"] == "requested"
    assert len(f.launches) == int(case == "normal")


def test_only_the_recovery_child_uses_a_second_input_gate(monkeypatch):
    from scripts.ops import mirror_input_guard as guard

    monkeypatch.setattr(guard, "idle", lambda d: False)
    guard.require_idle(":2", {"other": True})
    with pytest.raises(recovery.RecoveryDenied):
        guard.require_idle(":2", {"calendar_six": True})
