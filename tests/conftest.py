"""Shared setup for replaying recorded 2560 × 1440 frames."""

import os

import pytest


@pytest.fixture(autouse=True)
def _block_real_side_effects(monkeypatch, tmp_path_factory):
    """Fail any test that reaches the live game, systemd units or foreign processes.

    A test that legitimately needs one of these primitives must monkeypatch the
    same name itself; its own patch is applied after this gate and wins.
    """
    from scripts.ops import autoheal, stamina_stockpile
    from scripts.ops import mirror_loop as loop

    # Never inherit an installed coordinator's display or a preceding
    # screen probe's destination. Individual tests can opt in explicitly.
    sandbox_root = tmp_path_factory.mktemp("state-sandbox")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.getbasetemp() / "test-config"))
    monkeypatch.setenv("AALC_STATE_ROOT", str(sandbox_root))
    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", "")
    monkeypatch.setattr(stamina_stockpile, "LEDGER_PATH", sandbox_root / "state" / "stamina_ledger.json")
    monkeypatch.setattr(stamina_stockpile, "LOCK_PATH", sandbox_root / "ops" / "stockpile.lock")

    def forbidden(name):
        def _fail(*_args, **_kwargs):
            pytest.fail(f"real side effect in test: {name}")

        return _fail

    for module, name in (
        (loop, "kill_game_chain"),
        (loop.wd, "relaunch_game"),  # alias mirror_loop imports and farm_chain drives
        (autoheal, "close_game"),
        (stamina_stockpile, "_systemctl_user"),
        (stamina_stockpile, "close_managed_game"),
    ):
        monkeypatch.setattr(module, name, forbidden(f"{module.__name__}.{name}"))

    # The watchdog module may carry the same relaunch primitive under another
    # name on some branches; guard it whenever it is actually present.
    from module.expert import progress_watchdog

    if hasattr(progress_watchdog, "relaunch_game"):
        monkeypatch.setattr(progress_watchdog, "relaunch_game",
                            forbidden("module.expert.progress_watchdog.relaunch_game"))

    real_run = loop._run

    def guarded_run(cmd, *args, **kwargs):
        head = str(cmd[0]) if isinstance(cmd, (list, tuple)) and cmd else str(cmd)
        if head.rsplit("/", 1)[-1] in {"systemd-run", "systemctl"}:
            pytest.fail(f"real side effect in test: mirror_loop._run {head}")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(loop, "_run", guarded_run)

    real_kill = os.kill

    def guarded_kill(pid, *args, **kwargs):
        if pid != os.getpid():
            pytest.fail(f"real side effect in test: os.kill({pid})")
        return real_kill(pid, *args, **kwargs)

    monkeypatch.setattr(os, "kill", guarded_kill)


@pytest.fixture
def golden_1440p(monkeypatch):
    from module.config import cfg

    monkeypatch.setattr(cfg, "set_win_size", 1440)
