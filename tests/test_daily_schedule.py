"""No desktop input. Exercise game-day ownership, checkpoints and the actual scheduled task sequence."""

import fcntl
import os
from types import SimpleNamespace

import pytest

from scripts.ops import daily_refill as ref
from scripts.ops import daily_schedule as daily
from scripts.ops import inspect_screen, mirror_loop, run_daily_once
from scripts.ops.mirror_state import read_json, write_json

run_plan = run_daily_once.run_daily


@pytest.fixture
def env(tmp_path, monkeypatch):
    game = SimpleNamespace(day="2026-12-14", calls=[], games=[12], runners=[], safe=True, scene="lobby")
    monkeypatch.setattr(daily, "ROOT", tmp_path)
    monkeypatch.setattr(daily, "OPS", tmp_path / "ops")
    monkeypatch.setattr(daily, "LOOP", tmp_path / "ops" / "loop" / "loop.lock")
    monkeypatch.setattr(mirror_loop, "STATE_PATH", tmp_path / "ops" / "loop" / "loop_state.json")
    monkeypatch.setattr(daily, "RUNNER", tmp_path / "ops" / "runner.lock")
    monkeypatch.setattr(daily, "STATE", tmp_path / "daily")
    monkeypatch.setattr(ref, "STATE", tmp_path / "refill.json")
    monkeypatch.setattr(ref, "game_day", lambda: game.day)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    timer = tmp_path / "scripts/ops/systemd" / daily.TIMER
    timer.parent.mkdir(parents=True)
    timer.touch()
    game.link = tmp_path / "systemd/user/timers.target.wants" / daily.TIMER
    game.link.parent.mkdir(parents=True)
    game.link.symlink_to(timer)
    assert daily.enabled()
    monkeypatch.setattr(mirror_loop.wd, "scan_procs", lambda: (game.runners, game.games))
    monkeypatch.setattr(mirror_loop, "game_in_loop_scope", lambda _: game.safe)
    monkeypatch.setattr(mirror_loop, "_runner_slot_available", lambda: True)
    monkeypatch.setattr(mirror_loop.wd, "relaunch_game", lambda: pytest.fail("unexpected launch"))
    monkeypatch.setattr(inspect_screen, "collect_processes", lambda: {
        "ops_runners": [dict(pid=p) for p in game.runners], "limbus": game.games,
    })
    monkeypatch.setattr(inspect_screen, "inspect_screen", lambda **kw: (dict(
        display_alive=True, scene=game.scene, danger_flags=[], processes=inspect_screen.collect_processes(),
    ), 0))
    monkeypatch.setattr(run_daily_once, "run_daily", lambda args: game.calls.append(args) or 0)
    return game


@pytest.mark.parametrize("issue,expected,n", [
    ("ok", True, 1), ("transition", True, 3), ("capture", True, 2), ("menu", False, 1),
    ("danger", False, 1), ("modal", False, 1), ("stale_modal", False, 1), ("blank", True, 2),
    ("absent", False, 1), ("lost", False, 1), ("unknown", False, 3),
])
def test_verified_lobby_rechecks_only_delayed_rendering(monkeypatch, issue, expected, n):
    reads = []

    def inspect(**kw):
        assert kw == {"display": ":2", "no_save": True}
        reads.append(kw)
        screen = dict(display_alive=issue != "lost", danger_flags=["modal"] if issue == "danger" else [],
                      processes={"limbus": [] if issue == "absent" else [10]}, scene="lobby")
        if issue in ("modal", "stale_modal"):
            return dict(screen, scene="lobby_with_modal", capture_error="stale" if issue == "stale_modal" else None), 1
        if issue == "blank" and len(reads) == 1:
            return dict(screen, scene="no_display", capture_error="screenshot_returned_none"), 2
        if issue == "capture" and len(reads) == 1:
            return dict(screen, capture_error="empty"), 1
        if issue == "transition" and len(reads) < 3:
            screen["scene"] = "loading"
        if issue in ("unknown", "menu"):
            screen["scene"] = issue
        return screen, 0

    monkeypatch.setattr(inspect_screen, "inspect_screen", inspect)
    monkeypatch.setattr(run_daily_once.time, "sleep", lambda _: None)
    assert run_daily_once._verified_lobby(":2") is expected
    assert len(reads) == n


def _finish(plan):
    write_json(ref.STATE, dict(day=plan.day, total=3, verified=True, spent=156))
    plan.save(exp=True, exp_count=3, thread_remaining=0, rewards=True)
    plan.finish(78, 11)


def test_opt_in_start_day_catchup_and_no_duplicate_after_restart(env, monkeypatch):
    write_json(daily.STATE / "schedule.json", dict(first_day="2026-12-15"))
    assert daily.tick() == 0 and not env.calls
    env.day = "2026-12-15"
    env.link.unlink()
    assert daily.tick() == 0 and not env.calls
    env.link.symlink_to(daily.ROOT / "scripts/ops/systemd" / daily.TIMER)

    def run(args):
        env.calls.append(args.plan.day)
        assert daily.tick() == daily.DEFER
        _finish(args.plan)
        return 0

    monkeypatch.setattr(run_daily_once, "run_daily", run)
    assert daily.tick() == daily.tick() == 0
    env.day = "2026-12-16"
    assert daily.tick() == 0
    assert env.calls == ["2026-12-15", "2026-12-16"]


@pytest.mark.parametrize("busy", ["runner", "loop", "controller", "other_game", "other_scope", "modal", "battle"])
def test_never_interrupt_another_owner_or_unknown_scene(env, monkeypatch, busy):
    if busy in ("runner", "loop"):
        path = daily.RUNNER if busy == "runner" else daily.LOOP
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert daily.tick() == daily.DEFER
    else:
        if busy == "controller":
            env.runners.append(34)
        if busy == "other_game":
            env.games.append(44)
        if busy == "other_scope":
            env.safe = False
            # A host-display game that is not idle in the lobby is never closed.
            from scripts.ops import autoheal

            monkeypatch.setattr(autoheal, "probe", lambda _d: ("battle", []))
            monkeypatch.setattr(autoheal, "notify_once", lambda *a, **k: True)
        if busy == "battle":
            env.scene = "battle"
        if busy == "modal":
            monkeypatch.setattr(inspect_screen, "inspect_screen", lambda **kw: (
                dict(scene="lobby", danger_flags=["unknown"]), 0))
        assert daily.tick() == daily.DEFER
    assert not env.calls and not daily.DailyPlan().path.exists()


def test_missing_game_launch_only_when_display_free_and_new_process_has_own_scope(env, monkeypatch):
    env.games.clear()
    monkeypatch.setattr(daily.Path, "exists", lambda path: str(path) == "/tmp/.X11-unix/X2")
    assert daily.tick() == daily.DEFER
    monkeypatch.setattr(daily.Path, "exists", lambda path: False)
    monkeypatch.setattr(mirror_loop.wd, "relaunch_game", lambda: env.games.append(123) or True)
    assert daily.tick() == 4  # A process returning zero without a completion record is insufficient.
    assert len(env.calls) == 1 and env.games == [123]


def test_idle_free_conversion_never_launches_or_repeats_refills(env):
    plan = daily.DailyPlan()
    _finish(plan)
    plan.data["updated_at"] -= 3 * 3600 + 1
    write_json(plan.path, plan.data)
    env.games.clear()
    assert daily.tick() == daily.DEFER and not env.calls
    env.games.append(12)
    assert daily.tick() == daily.tick() == 0
    args, = env.calls
    assert args.no_refill and args.refill_only
    assert daily.DailyPlan().status() == "complete"


@pytest.mark.parametrize("display", [":2", ":3"])
@pytest.mark.parametrize("after_loss", [None, "old"])
def test_fresh_mirror_inherits_exact_lock_and_waits_for_verified_daily(env, monkeypatch, display, after_loss):
    from scripts.ops import managed_display as md

    monkeypatch.setattr(md, "active", lambda: display)
    args = SimpleNamespace(display=display, start_floor=0, recover_from=None, resume_in_place=False,
                           check_after_loss=after_loss)
    env.runners = [os.getppid()]
    daily.RUNNER.parent.mkdir(parents=True)
    with daily.RUNNER.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (daily.OPS / "wrong").open("a") as wrong:
            assert daily.tick(wrong.fileno()) == daily.DEFER

        def spawn(cmd, **kw):
            assert kw["pass_fds"] == (lock.fileno(),)
            assert int(cmd[-1]) == lock.fileno()
            return SimpleNamespace(returncode=daily.tick(lock.fileno()))

        monkeypatch.setattr(daily.subprocess, "run", spawn)
        for key, value in (("start_floor", 10), ("recover_from", "run"), ("resume_in_place", True),
                           ("display", ":1")):
            assert daily.before_mirror(SimpleNamespace(**(vars(args) | {key: value})), lock)
        assert not env.calls
        assert not daily.before_mirror(args, lock)
        assert [call.display for call in env.calls] == [display]
        monkeypatch.setattr(run_daily_once, "run_daily", lambda args: _finish(args.plan) or 0)
        assert daily.before_mirror(args, lock)
        assert daily.DailyPlan().status() == "complete"
        with daily.RUNNER.open("a") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_resume_rechecks_real_thread_bonus_and_never_repeats_exp(env):
    readings = iter([3, 1, 1, 0])
    modules = iter([67, 64, 64, 61, 61, 58, 58, 54, 54, 52])
    steps = dict(modules=lambda: next(modules), experience=lambda: env.calls.append("exp"),
                 remaining=lambda: next(readings), thread=lambda n: env.calls.append(n))
    with pytest.raises(RuntimeError, match="只补剩余"):
        daily.DailyPlan().battles(**steps)
    daily.DailyPlan().battles(**steps)
    daily.DailyPlan().battles(**steps)
    assert env.calls == ["exp"] * 3 + [3, 1]
    assert daily.DailyPlan().status() == "pending"


def test_15f_daily_failure_releases_lock_and_retries_only_preflight(env, monkeypatch):
    from scripts.ops import mirror_review
    from scripts.ops import run_mirror_cycle as runner

    monkeypatch.setattr(runner, "ROOT", daily.ROOT)
    monkeypatch.setattr(daily, "RUNNER", daily.ROOT / "logs/ops/mirror-runner.lock")
    args = SimpleNamespace(mode="endless_15f", team=2, out_dir=str(daily.OPS / "fresh"),
                           display=":2", start_floor=0, recover_from=None, resume_in_place=False,
                           check_after_loss=None)
    monkeypatch.setattr(daily.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=4))
    monkeypatch.setattr(runner, "_run_cycle", lambda args: env.calls.append("entered") or 0)
    assert runner._run_exclusively(args) == daily.DEFER and not env.calls
    report = read_json(daily.OPS / "fresh/cycle_summary.json")
    assert report["outcome"] == "daily_pending"
    assert mirror_review.recovery_action(report, None) == "STARTING"
    assert mirror_review.recovery_action(report, mirror_review.issue_key(report), 1) == "COOLDOWN"
    monkeypatch.setattr(mirror_loop, "log", lambda msg: None)
    monkeypatch.setattr(mirror_loop, "notify_executor", lambda msg: pytest.fail(msg))
    state = {"run_dir": args.out_dir}
    assert mirror_loop._handle_runner_dead(state, 1) == "STARTING"
    assert "recover_from" not in state
    assert mirror_loop._handle_runner_dead(state, 2) == "COOLDOWN"
    assert state["cooldown_until"] == 2 + mirror_loop.COOLDOWN_SECONDS
    assert mirror_review.replay_case(read_json(daily.OPS / "fresh/review-case.json"))
    monkeypatch.setattr(run_daily_once, "run_daily", lambda args: _finish(args.plan) or 0)
    assert daily.tick() == 0 and daily.DailyPlan().status() == "complete"
    args.out_dir = str(daily.OPS / "retry")
    assert runner._run_exclusively(args) == 0 and env.calls == ["entered"]


@pytest.mark.parametrize("change", [
    dict(outcome="recovery_denied"), dict(outcome="stopped_low_modules"),
    dict(resume_checked=False), dict(resume_checked=True), dict(max_floor=2),
    dict(battle_events=[{}]), dict(battles=[{}]),
])
def test_daily_retry_cannot_restart_a_blocked_or_started_dungeon(change):
    from scripts.ops import mirror_review

    assert mirror_review.recovery_action({"outcome": "daily_pending", **change}, None) == "STALLED"


@pytest.mark.parametrize("result", ["done", "paused", "disabled", "busy", "wrong_team", "progress"])
def test_farm_waits_without_lock_and_rechecks_the_same_clear(env, monkeypatch, result):
    from scripts.ops import farm_chain as farm

    source = daily.OPS / "farm_clear"
    daily.LOOP.parent.mkdir(parents=True)
    (daily.ROOT / ".agents").mkdir()
    monkeypatch.setattr(farm.loop, "ROOT", daily.ROOT)
    write_json(source / "cycle_summary.json", dict(
        mode="farm_hard", team=1, outcome="completed", max_floor=5, modules_before=25,
        modules_after=20, entry_starlight=510, last_map_starlight=530,
    ))
    monkeypatch.setattr(farm, "OPS", daily.OPS)
    monkeypatch.setattr(farm.loop, "LOOP_DIR", daily.LOOP.parent)
    monkeypatch.setattr(farm, "still_authorized", lambda stamp: stamp == 42 and env.safe)
    monkeypatch.setattr(farm, "free_lobby", lambda stamp: env.scene == "lobby")
    monkeypatch.setattr(farm, "complete_daily_refills", lambda: env.calls.append("topup"))
    waiting = []

    def wake(seconds):
        assert not waiting and seconds > 0
        waiting.append(seconds)
        if result == "paused":
            env.safe = False
        elif result == "disabled":
            env.link.unlink()
        else:
            assert daily.tick() == 0
            if result == "busy":
                env.scene = "battle"

    def launch(cmd, **kwargs):
        env.calls.append(cmd[cmd.index("--team") + 1])
        return object()

    def exited(path, child):
        if env.calls.count("2") == 2:
            stop = dict(mode="farm_hard", team=2, outcome="stopped_low_modules", modules_before=9)
            write_json(path / "cycle_summary.json", stop)
            return stop
        if result == "progress":
            write_json(path / "last_progress.json", dict(floor=1))
        return dict(mode="farm_hard", team=1 if result == "wrong_team" else 2, outcome="daily_pending")

    names = iter(["farm_wait", "farm_retry", "2026-12-14 05:20"])
    monkeypatch.setattr(farm, "time", SimpleNamespace(sleep=wake, strftime=lambda _: next(names)))
    monkeypatch.setattr(farm, "subprocess", SimpleNamespace(Popen=launch, STDOUT=-2))
    monkeypatch.setattr(farm, "finished_child", exited)
    monkeypatch.setattr(run_daily_once, "run_daily", lambda args: _finish(args.plan) or 0)
    assert farm.follow(source, 42) == 0
    assert env.calls == (["2", "topup", "2"] if result == "done" else ["2"])
    history = daily.ROOT / ".agents/mirror_marathon_log.md"
    assert history.exists() == (result == "done")
    if history.exists():
        assert "farm_wait" not in history.read_text()
    assert len(waiting) == int(result not in {"wrong_team", "progress"})


@pytest.mark.parametrize("bad", [None, 3, False, 4, -1])
def test_thread_debit_with_unreadable_or_stale_bonus_never_repeats_batch(env, bad):
    daily.DailyPlan().save(exp=True, exp_count=3)
    state = SimpleNamespace(balance=60, bonus=3)

    def submit(n):
        env.calls.append(n)
        state.balance -= n * 2
        state.bonus = bad

    steps = dict(modules=lambda: state.balance, experience=lambda: pytest.fail("repeated EXP"),
                 remaining=lambda: state.bonus, thread=submit)
    for _ in range(3):
        with pytest.raises(RuntimeError):
            daily.DailyPlan().battles(**steps)
        assert daily.DailyPlan().data["thread_before"] == 60
        assert env.calls == [3] and state.balance == 54
    state.bonus = 0
    daily.DailyPlan().battles(**steps)
    done = daily.DailyPlan().data
    assert done["thread_before"] is None and done["thread_remaining"] == 0 and done["thread_after"] == 54
    assert env.calls == [3]


@pytest.mark.parametrize("current,bonus", [(60, 0), (62, 0), (58, 3), (62, 3), (59, 4), (None, 0)])
def test_conflicting_thread_receipts_remain_pending_without_input(env, current, bonus):
    plan = daily.DailyPlan()
    plan.save(exp=True, exp_count=3, thread_before=60, thread_remaining=3)
    with pytest.raises(RuntimeError):
        plan.battles(modules=lambda: current, remaining=lambda: bonus,
                     experience=lambda: pytest.fail("EXP"), thread=lambda n: pytest.fail("unverified payment"))
    assert daily.DailyPlan().data["thread_remaining"] == 3


@pytest.mark.parametrize("left,after", [(3, 60), (2, 58), (1, 56), (0, 54)])
def test_interrupted_thread_batch_reconciles_before_topping_up(env, left, after):
    plan = daily.DailyPlan()
    plan.save(exp=True, exp_count=3, thread_before=60, thread_remaining=3)
    modules = iter([after, after, 54])
    counts = iter([left, 0])
    daily.DailyPlan().battles(modules=lambda: next(modules), experience=lambda: pytest.fail("EXP"),
                              remaining=lambda: next(counts), thread=env.calls.append)
    assert env.calls == ([left] if left else [])
    assert daily.DailyPlan().data["thread_remaining"] == 0


def test_same_day_remaining_bonus_cannot_increase(env):
    plan = daily.DailyPlan()
    plan.save(exp=True, exp_count=3, thread_remaining=1)
    with pytest.raises(RuntimeError, match="次数增加"):
        plan.battles(modules=lambda: 52, remaining=lambda: 3, experience=lambda: None, thread=env.calls.append)
    assert not env.calls and daily.DailyPlan().data["thread_remaining"] == 1


def test_one_clear_receipt_resumes_only_two_then_stops(env):
    plan = daily.DailyPlan()
    receipt = dict(day=plan.day, total=3, verified=True, spent=156)
    write_json(ref.STATE, receipt)
    plan.save(exp=True, exp_before=126, exp_after=123, exp_returned=True,
              completed=True, thread_remaining=0, rewards=True, refill=receipt)
    assert plan.status() == "pending" and plan.exp_count() == 1
    with pytest.raises(RuntimeError):
        plan.finish(119, 17)
    values = iter([119, 116, 116, 113])
    steps = dict(modules=lambda: next(values), experience=lambda: env.calls.append("exp"),
                 remaining=lambda: pytest.fail("thread"), thread=lambda n: pytest.fail("thread"))
    for _ in range(2):
        plan = daily.DailyPlan()
        plan.reconcile_experience(lambda: pytest.fail("no outstanding debit"))
        plan.battles(**steps)
    plan.finish(113, 18)
    assert daily.DailyPlan().status() == "complete" and env.calls == ["exp", "exp"]
    assert daily.DailyPlan().data["exp_receipts"] == [
        dict(number=1, before=126, after=123), dict(number=2, before=119, after=116),
        dict(number=3, before=116, after=113),
    ]


@pytest.mark.parametrize("balance", [None, True, 42, 44, 40, 36, -1])
def test_returned_but_unverified_exp_does_not_repeat_or_hide_spend(env, balance):
    plan = daily.DailyPlan()
    plan.save(exp_count=2, exp=False, exp_before=42, exp_returned=True, thread_remaining=0)
    with pytest.raises(RuntimeError):
        plan.reconcile_experience(lambda: balance)
    with pytest.raises(RuntimeError, match="尚有待复核"):
        plan.battles(modules=lambda: 42, experience=lambda: pytest.fail("duplicate"), remaining=None, thread=None)
    assert plan.exp_count() == 2
    daily.DailyPlan().reconcile_experience(lambda: 39)
    daily.DailyPlan().reconcile_experience(lambda: pytest.fail("already counted"))
    assert daily.DailyPlan().exp_count() == 3


@pytest.mark.parametrize("bad", [-1, 4, True, None, "3", 3])
def test_invalid_daily_exp_counter_cannot_launch(env, bad):
    plan = daily.DailyPlan()
    plan.save(exp=False, exp_count=bad, thread_remaining=0)
    with pytest.raises(RuntimeError):
        plan.battles(modules=lambda: 72, experience=lambda: pytest.fail("bad count"), remaining=None, thread=None)


def test_interrupted_exp_reconciled_before_conversion(env):
    plan = daily.DailyPlan()
    plan.save(exp_before=45)
    with pytest.raises(RuntimeError, match="不能重复"):
        daily.DailyPlan().reconcile_experience(lambda: 42)
    plan.save(exp_returned=True)
    daily.DailyPlan().reconcile_experience(lambda: 42)
    assert daily.DailyPlan().exp_count() == 1
    assert daily.DailyPlan().data["exp"] is False
    env.day = "2026-12-15"
    with pytest.raises(RuntimeError, match="换日"):
        plan.save(completed=True)
    assert not daily.DailyPlan().data


@pytest.mark.parametrize("missing", ["day", "refill", "price", "exp", "thread", "rewards", "conversion", "balance"])
def test_completion_requires_each_step(env, missing):
    plan = daily.DailyPlan()
    write_json(ref.STATE, dict(day="yesterday" if missing == "day" else plan.day,
                               verified=missing != "price", total=2 if missing == "refill" else 3))
    plan.save(exp=missing != "exp", exp_count=2 if missing == "exp" else 3,
              thread_remaining=1 if missing == "thread" else 0, rewards=missing != "rewards")
    with pytest.raises(RuntimeError):
        plan.finish(None if missing == "balance" else 72, 20 if missing == "conversion" else 12)
    assert daily.DailyPlan().status() == "pending"


def test_invalid_progress_does_not_trigger_a_new_purchase(env):
    path = daily.DailyPlan().path
    write_json(path, {"day": "wrong"})
    with pytest.raises(RuntimeError, match="记录无法核对"):
        daily.tick()
    assert not env.calls and read_json(path) == {"day": "wrong"}


@pytest.mark.parametrize("failed_at", [
    None, "reward", "bonus", "final", "exp", "after_thread", "stale", "legacy", "late_exp", "late_thread",
])
def test_full_scheduled_path_verifies_lobby_and_retries_only_unfinished_steps(env, monkeypatch, failed_at):
    import module.automation
    import module.config
    import module.game_and_screen
    import tasks.battle
    import utils.path_manager
    from scripts.ops import run_mirror_cycle
    from tasks.base import back_init_menu, make_enkephalin_module
    from tasks.base import script_task_scheme as scheme

    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    state = SimpleNamespace(stamina=439, modules=87, remaining=3, fail=failed_at)
    cfg = SimpleNamespace(config=SimpleNamespace(), buy_enkephalin=True, set_lunacy_to_enkephalin=3)
    auto = SimpleNamespace(clear_stop=lambda: None, prepare_input=lambda: None, take_screenshot=lambda **kw: object())
    monkeypatch.setattr(module.automation, "auto", auto)
    monkeypatch.setattr(module.config, "cfg", cfg)
    monkeypatch.setattr(module.game_and_screen, "screen", SimpleNamespace(init_handle=lambda: True))
    monkeypatch.setattr(tasks.battle, "battle", SimpleNamespace(running=False))
    monkeypatch.setattr(utils.path_manager, "path_manager", SimpleNamespace(initialize_paths=lambda: None))
    monkeypatch.setattr(run_daily_once, "run_daily", run_plan)
    monkeypatch.setattr(run_daily_once, "_save_lobby_shot", lambda *a: None)
    monkeypatch.setattr(back_init_menu, "back_init_menu", lambda **kw: True)
    monkeypatch.setattr(run_mirror_cycle, "read_lobby_resources",
                        lambda *a: (state.modules, state.stamina, 133, None))

    stale = dict(day=env.day, total=3, spent=0, before=31872, after=31872, verified=True)
    if failed_at == "legacy":
        write_json(ref.STATE, stale)
        before = daily.DailyPlan()
        before.save(completed=True, exp=True, thread_remaining=0, rewards=True, refill=stale)
        assert before.status() == "pending"
        with pytest.raises(RuntimeError):
            before.finish(87, 5)
        state.stamina = 5
        state.remaining = 0

    def refill(ui, target):
        assert ui is auto and target == 3 and not cfg.config.buy_enkephalin
        if not ref.STATE.exists():
            env.calls.append("refill")
            write_json(ref.STATE, stale if failed_at == "stale" else dict(day=env.day, total=3, spent=156, verified=True))
        return read_json(ref.STATE)

    def confirm(ui, receipt):
        assert receipt == stale and ui is auto and state.remaining == 0
        assert daily.DailyPlan().data["exp"] is True
        env.calls.append("recheck")
        state.stamina += 402
        write_json(ref.STATE, dict(stale, post_battle=True, spent=156, after=31716))
        return read_json(ref.STATE)

    def compress(**kwargs):
        assert not kwargs["skip"]
        env.calls.append("convert")
        if state.fail != "final" or state.remaining:
            state.modules += state.stamina // 20
            state.stamina %= 20
        return True

    if failed_at in ("late_exp", "late_thread"):
        inspect = inspect_screen.inspect_screen
        transitions = ["unknown", "loading"]

        def returning(**kwargs):
            view, rc = inspect(**kwargs)
            due = env.calls.count("exp") == 3 if failed_at == "late_exp" else "thread" in env.calls
            if due and transitions:
                return dict(view, scene=transitions.pop()), 0
            return view, rc

        monkeypatch.setattr(inspect_screen, "inspect_screen", returning)
        monkeypatch.setattr(run_daily_once.time, "sleep", lambda _: None)
        state.fail = None

    def experience():
        if state.fail == "exp":
            return False
        env.calls.append("exp")
        state.modules -= 3

    def thread(count):
        assert count == state.remaining == 3
        env.calls.append("thread")
        state.remaining = 0
        state.modules -= 6
        if state.fail == "after_thread":
            state.stamina += 133
            raise RuntimeError("lost the post-battle screen")

    def rewards():
        if state.fail == "reward":
            return False
        env.calls.append("rewards")
        if failed_at != "after_thread":
            state.stamina += 133
        return True

    def bonus(*, verified_only):
        assert verified_only
        return None if state.fail == "bonus" else (state.remaining, 3)

    monkeypatch.setattr(ref, "refill", refill)
    monkeypatch.setattr(ref, "confirm_after_battles", confirm)
    monkeypatch.setattr(make_enkephalin_module, "make_enkephalin_module", compress)
    monkeypatch.setattr(scheme, "onetime_EXP_process", experience)
    monkeypatch.setattr(scheme, "onetime_thread_process", thread)
    monkeypatch.setattr(scheme, "query_thread_daily_bonus", bonus)
    monkeypatch.setattr(scheme, "to_get_reward", rewards)
    if failed_at in ("stale", "legacy"):
        assert daily.tick() == daily.tick() == 0
        assert daily.DailyPlan().status() == "complete"
        assert daily.DailyPlan().data["refill"]["spent"] == 156
        if failed_at == "legacy":
            assert env.calls == ["exp", "exp", "recheck", "convert"]
        else:
            assert env.calls == ["refill", "convert", "exp", "exp", "exp", "thread", "recheck", "rewards", "convert"]
        return
    if failed_at in ("late_exp", "late_thread"):
        assert daily.tick() == 0 and not transitions
        assert daily.DailyPlan().exp_count() == 3
    elif failed_at:
        assert daily.tick() != 0 and daily.DailyPlan().status() == "pending"
        state.fail = None
    assert daily.tick() == daily.tick() == 0
    assert [c for c in env.calls if c != "convert"] == ["refill", "exp", "exp", "exp", "thread", "rewards"]
    assert env.calls.count("convert") == 2 + int(failed_at == "final")
    if failed_at == "after_thread":
        assert env.calls[-2:] == ["rewards", "convert"]
    assert daily.DailyPlan().data["stamina"] == 12 and state.modules == 100
    assert cfg.config.daily_teams == 4
    assert all(getattr(cfg.config, f"EXP_day_{suffix}") == 4 for suffix in ("1_2", "3_4", "5_6", "7"))
    assert all(getattr(cfg.config, f"thread_day_{day}") == 4 for day in range(1, 8))
    assert cfg.config.daily_sinner_order == [0, 2, 0, 1, 5, 0, 0, 0, 6, 4, 0, 3]


def test_mission_and_mail_failure_are_not_reported_as_complete(monkeypatch):
    from tasks.base import script_task_scheme as scheme

    monkeypatch.setattr(scheme, "cfg", SimpleNamespace(claim_mission_rewards=True, claim_battle_pass_rewards=False,
                                                       claim_mail_rewards=True))
    monkeypatch.setattr(scheme, "back_init_menu", lambda: True)
    monkeypatch.setattr(scheme, "get_pass_prize", lambda **kw: False)
    monkeypatch.setattr(scheme, "get_mail_prize", lambda: pytest.fail("missions failed"))
    assert scheme.to_get_reward() is False
    monkeypatch.setattr(scheme, "get_pass_prize", lambda **kw: True)
    monkeypatch.setattr(scheme, "get_mail_prize", lambda: False)
    assert scheme.to_get_reward() is False
    monkeypatch.setattr(scheme, "get_mail_prize", lambda: None)
    assert scheme.to_get_reward() is True


def test_idle_host_lobby_game_is_closed_before_isolated_relaunch(env, monkeypatch):
    from scripts.ops import autoheal

    env.safe = False
    closed = []
    monkeypatch.setattr(autoheal, "probe", lambda _d: ("lobby", []))
    monkeypatch.setattr(autoheal, "close_game", lambda _log, *, expected: closed.append(expected) or False)
    monkeypatch.setattr(autoheal, "notify_once", lambda *a, **k: True)
    assert daily.tick() == daily.DEFER
    assert closed == env.games


def test_free_check_never_closes_host_game(env, monkeypatch):
    from scripts.ops import autoheal

    plan = daily.DailyPlan()
    _finish(plan)
    plan.data["updated_at"] -= 3 * 3600 + 1
    write_json(plan.path, plan.data)
    env.safe = False
    monkeypatch.setattr(
        autoheal,
        "heal_host_instance",
        lambda *_a, **_kw: pytest.fail("free_only check must never close host game"),
    )
    assert daily.tick() == daily.DEFER


def test_manual_pause_blocks_host_game_close_but_starlight_pause_allows(env, monkeypatch):
    from scripts.ops import autoheal

    env.safe = False
    write_json(
        mirror_loop.STATE_PATH,
        {"phase": "PAUSED", "wait_reason": "用户接管操作游戏，已手动停止自动化"},
    )
    monkeypatch.setattr(
        autoheal,
        "heal_host_instance",
        lambda *_a, **_kw: pytest.fail("manual PAUSED must block host game close"),
    )
    assert daily.tick() == daily.DEFER

    heal_calls = []
    write_json(
        mirror_loop.STATE_PATH,
        {"phase": "PAUSED", "wait_reason": "星芒不足转困五"},
    )
    monkeypatch.setattr(
        autoheal,
        "heal_host_instance",
        lambda *_a, **_kw: heal_calls.append(1) or False,
    )
    assert daily.tick() == daily.DEFER
    assert heal_calls == [1]


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "twice",
        "blocked",
        "unverified",
        "moved",
        "no_game",
        "not_lobby",
        "busy",
        "manual",
        "paused",
        "pending",
        "unpaid",
        "new_session",
        "unknown",
        "not_isolated",
    ],
)
def test_after_clear_attendance_uses_only_the_verified_close(env, monkeypatch, case):
    from scripts.ops import mirror_credit, mirror_input_guard, mirror_recovery
    from scripts.ops import relaunch_and_login as login

    run = mirror_loop.STATE_PATH.parent / "run_20261230_124403"
    state = dict(run_dir=str(run), phase="WAIT_RESOURCES")
    if case == "paused":
        state["phase"] = "PAUSED"
    if case == "manual":
        state["user_stop"] = True
    if case == "pending":
        state["request_id"] = "reviewer"
    write_json(mirror_loop.STATE_PATH, state)
    write_json(
        run / "cycle_summary.json", dict(mode="endless_15f", outcome="completed", max_floor=15, modules_after=57)
    )
    monkeypatch.setattr(mirror_loop, "LOOP_DIR", run.parent)
    monkeypatch.setattr(daily.managed_display, "enabled", lambda: case != "not_isolated")
    monkeypatch.setattr(daily.managed_display, "active", lambda: ":2")
    monkeypatch.setattr(mirror_recovery, "current_game_start", lambda: None if case == "no_game" else 10.0)
    monkeypatch.setattr(mirror_credit, "confirmed_push_clear", lambda *a: case != "unpaid")
    monkeypatch.setattr(mirror_input_guard, "idle", lambda d: case != "busy")
    clicks = []

    def click(display, x, y):
        clicks.append((display, x, y))
        if case != "not_lobby":
            env.scene = "lobby"
        return case != "blocked"

    monkeypatch.setattr(daily, "_close_poster", click)
    env.scene = "lobby_with_modal"

    def capture(**kw):
        payload = dict(
            display_alive=True,
            display=":2",
            source="live_display",
            scene=env.scene,
            danger_flags=[],
            processes=inspect_screen.collect_processes(),
            ocr_items=[dict(text="圣诞签到活动")],
        )
        return payload, 0

    monkeypatch.setattr(inspect_screen, "inspect_screen", capture)
    monkeypatch.setattr(daily.time, "sleep", lambda n: None)

    def read(display):
        if case == "new_session":
            env.games = [24]
        return object(), []

    monkeypatch.setattr(daily, "_read_poster", read)
    count = []

    def find(img, readings):
        count.append(1)
        if case == "unknown" or case == "moved" and len(count) > 1:
            return None
        if case == "unverified":
            return ("award", 1310, 944)
        return ("close", 2314, 327)

    monkeypatch.setattr(login, "_attendance_target", find)
    result = daily.tick()
    if case == "twice":
        env.scene = "lobby_with_modal"
        assert daily.tick() == daily.DEFER
    allowed = case in ("ok", "twice", "blocked", "not_lobby")
    assert clicks == ([(":2", 2314, 327)] if allowed else [])
    assert len(env.calls) == int(case in ("ok", "twice"))
    if not env.calls:
        assert result == daily.DEFER
