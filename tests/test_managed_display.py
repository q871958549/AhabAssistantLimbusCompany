"""Isolated game ownership when a second game holds Gamescope display 2."""
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("case", ["valid", "desktop", "other_scope", "wrong_game", "missing",
                                  "host", "no_gamescope", "duplicate", "bad_number", "dead"])
def test_only_a_single_scoped_limbus_process_can_select_a_display(tmp_path, case):
    from scripts.ops import managed_display as md

    proc = tmp_path / "100"
    proc.mkdir()
    display = {"desktop": ":1", "host": ":0", "bad_number": ":3foo"}.get(case, ":3")
    name = "Endfield.exe" if case == "wrong_game" else "LimbusCompany.exe"
    (proc / "cmdline").write_bytes(f"C:\\Games\\{name}\0".encode())
    (proc / "cgroup").write_text("0::/user.slice/" +
                                ("other-aalc-game-relaunch.scope" if case == "other_scope" else "aalc-game-relaunch.scope"))
    if case != "missing":
        (proc / "environ").write_bytes(f"DISPLAY={display}\0".encode() +
                                       (b"" if case == "no_gamescope" else b"GAMESCOPE_WAYLAND_DISPLAY=game\0"))
    games = [100, 200] if case == "duplicate" else [100]
    assert md.scoped_display(games, tmp_path, lambda d: case != "dead") == (":3" if case == "valid" else None)


def test_launch_chooses_a_free_socket_and_never_follows_an_unrelated_app(monkeypatch):
    from scripts.ops import managed_display as md

    monkeypatch.setattr(md, "enabled", lambda: True)
    busy = {"/tmp/.X11-unix/X2", "/tmp/.X3-lock"}
    monkeypatch.setattr(Path, "exists", lambda p: str(p) in busy)
    assert md.free_display() == ":4"
    monkeypatch.setattr(Path, "exists", lambda p: True)
    assert md.free_display() is None


def test_display_setting_is_bound_to_its_checkout(monkeypatch, tmp_path):
    from scripts.ops import managed_display as md

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    marker = tmp_path / "aalc" / "managed-display"
    marker.parent.mkdir()
    assert not md.enabled()
    marker.symlink_to(tmp_path / "other_checkout.py")
    assert not md.enabled()
    marker.unlink()
    marker.symlink_to(Path(md.__file__).resolve())
    assert md.enabled()


@pytest.mark.parametrize("command", ["run_mirror_cycle", "run_daily_once"])
def test_wrong_explicit_display_stops_before_input(monkeypatch, command):
    from importlib import import_module

    from scripts.ops import managed_display as md

    cli = import_module(f"scripts.ops.{command}")
    monkeypatch.setattr(md, "enabled", lambda: True)
    monkeypatch.setattr(md, "active", lambda: ":3")
    monkeypatch.setattr("sys.argv", [command, "--display", ":2"])
    assert cli.main() == 75


def test_display_mismatch_cannot_skip_daily_or_start_mirror(monkeypatch):
    from scripts.ops import daily_schedule as daily
    from scripts.ops import managed_display as md

    monkeypatch.setattr(md, "enabled", lambda: True)
    monkeypatch.setattr(md, "active", lambda: ":3")
    monkeypatch.setattr(daily, "enabled", lambda: True)
    args = SimpleNamespace(display=":2", start_floor=0, recover_from=None, resume_in_place=False,
                           check_after_loss=None)
    assert daily.before_mirror(args, None) is False
    monkeypatch.setattr(md, "active", lambda: None)
    args.display = ":3"
    assert daily.before_mirror(args, None) is False
