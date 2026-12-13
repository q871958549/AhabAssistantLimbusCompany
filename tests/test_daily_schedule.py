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


def _finish(plan):
    write_json(ref.STATE, dict(day=plan.day, total=3, verified=True, spent=156))
    plan.save(exp=True, thread_remaining=0, rewards=True)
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


def test_fresh_mirror_inherits_exact_lock_and_waits_for_verified_daily(env, monkeypatch):
    args = SimpleNamespace(display=":2", start_floor=0, recover_from=None, resume_in_place=False,
                           check_after_loss=None)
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
                           ("check_after_loss", "old"), ("display", ":1")):
            assert daily.before_mirror(SimpleNamespace(**(vars(args) | {key: value})), lock)
        assert not env.calls
        assert not daily.before_mirror(args, lock)
        monkeypatch.setattr(run_daily_once, "run_daily", lambda args: _finish(args.plan) or 0)
        assert daily.before_mirror(args, lock)
        assert daily.DailyPlan().status() == "complete"
        with daily.RUNNER.open("a") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_resume_rechecks_real_thread_bonus_and_never_repeats_exp(env):
    readings = iter([3, 1, 1, 0])
    modules = iter([61, 58, 58, 54, 54, 52])
    steps = dict(modules=lambda: next(modules), experience=lambda: env.calls.append("exp"),
                 remaining=lambda: next(readings), thread=lambda n: env.calls.append(n))
    with pytest.raises(RuntimeError, match="只补剩余"):
        daily.DailyPlan().battles(**steps)
    daily.DailyPlan().battles(**steps)
    daily.DailyPlan().battles(**steps)
    assert env.calls == ["exp", 3, 1]
    assert daily.DailyPlan().status() == "pending"


@pytest.mark.parametrize("bad", [None, 3, False, 4, -1])
def test_thread_debit_with_unreadable_or_stale_bonus_never_repeats_batch(env, bad):
    daily.DailyPlan().save(exp=True)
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
    plan.save(exp=True, thread_before=60, thread_remaining=3)
    with pytest.raises(RuntimeError):
        plan.battles(modules=lambda: current, remaining=lambda: bonus,
                     experience=lambda: pytest.fail("EXP"), thread=lambda n: pytest.fail("unverified payment"))
    assert daily.DailyPlan().data["thread_remaining"] == 3


@pytest.mark.parametrize("left,after", [(3, 60), (2, 58), (1, 56), (0, 54)])
def test_interrupted_thread_batch_reconciles_before_topping_up(env, left, after):
    plan = daily.DailyPlan()
    plan.save(exp=True, thread_before=60, thread_remaining=3)
    modules = iter([after, after, 54])
    counts = iter([left, 0])
    daily.DailyPlan().battles(modules=lambda: next(modules), experience=lambda: pytest.fail("EXP"),
                              remaining=lambda: next(counts), thread=env.calls.append)
    assert env.calls == ([left] if left else [])
    assert daily.DailyPlan().data["thread_remaining"] == 0


def test_same_day_remaining_bonus_cannot_increase(env):
    plan = daily.DailyPlan()
    plan.save(exp=True, thread_remaining=1)
    with pytest.raises(RuntimeError, match="次数增加"):
        plan.battles(modules=lambda: 52, remaining=lambda: 3, experience=lambda: None, thread=env.calls.append)
    assert not env.calls and daily.DailyPlan().data["thread_remaining"] == 1


def test_interrupted_exp_reconciled_before_conversion(env):
    plan = daily.DailyPlan()
    plan.save(exp_before=45)
    with pytest.raises(RuntimeError, match="不能重复"):
        daily.DailyPlan().reconcile_experience(lambda: 42)
    plan.save(exp_returned=True)
    daily.DailyPlan().reconcile_experience(lambda: 42)
    assert daily.DailyPlan().data["exp"] is True
    env.day = "2026-12-15"
    with pytest.raises(RuntimeError, match="换日"):
        plan.save(completed=True)
    assert not daily.DailyPlan().data


@pytest.mark.parametrize("missing", ["day", "refill", "price", "exp", "thread", "rewards", "conversion", "balance"])
def test_completion_requires_each_step(env, missing):
    plan = daily.DailyPlan()
    write_json(ref.STATE, dict(day="yesterday" if missing == "day" else plan.day,
                               verified=missing != "price", total=2 if missing == "refill" else 3))
    plan.save(exp=missing != "exp", thread_remaining=1 if missing == "thread" else 0, rewards=missing != "rewards")
    with pytest.raises(RuntimeError):
        plan.finish(None if missing == "balance" else 72, 20 if missing == "conversion" else 12)
    assert daily.DailyPlan().status() == "pending"


def test_invalid_progress_does_not_trigger_a_new_purchase(env):
    path = daily.DailyPlan().path
    write_json(path, {"day": "wrong"})
    with pytest.raises(RuntimeError, match="记录无法核对"):
        daily.tick()
    assert not env.calls and read_json(path) == {"day": "wrong"}


@pytest.mark.parametrize("failed_at", [None, "reward", "bonus", "final", "exp", "after_thread"])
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

    def refill(ui, target):
        assert ui is auto and target == 3 and not cfg.config.buy_enkephalin
        if not ref.STATE.exists():
            env.calls.append("refill")
            write_json(ref.STATE, dict(day=env.day, total=3, spent=156, verified=True))
        return read_json(ref.STATE)

    def compress(**kwargs):
        assert not kwargs["skip"]
        env.calls.append("convert")
        if state.fail != "final" or state.remaining:
            state.modules += state.stamina // 20
            state.stamina %= 20
        return True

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
    monkeypatch.setattr(make_enkephalin_module, "make_enkephalin_module", compress)
    monkeypatch.setattr(scheme, "onetime_EXP_process", experience)
    monkeypatch.setattr(scheme, "onetime_thread_process", thread)
    monkeypatch.setattr(scheme, "query_thread_daily_bonus", bonus)
    monkeypatch.setattr(scheme, "to_get_reward", rewards)
    if failed_at:
        assert daily.tick() != 0 and daily.DailyPlan().status() == "pending"
        state.fail = None
    assert daily.tick() == daily.tick() == 0
    assert [c for c in env.calls if c != "convert"] == ["refill", "exp", "thread", "rewards"]
    assert env.calls.count("convert") == 2 + int(failed_at == "final")
    if failed_at == "after_thread":
        assert env.calls[-2:] == ["rewards", "convert"]
    assert daily.DailyPlan().data["stamina"] == 12 and state.modules == 106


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
