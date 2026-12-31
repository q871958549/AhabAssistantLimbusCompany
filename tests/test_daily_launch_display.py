"""A free display is only a hint for a new, controller-owned Gamescope launch."""

from types import SimpleNamespace

import pytest

from scripts.ops import managed_display as md
from scripts.ops import relaunch_and_login as login
from scripts.ops import watchdog_mirror as watchdog


@pytest.mark.parametrize("case", [
    "new", "older", "wrong_group", "foreign_controller", "sibling", "dead", "symlink", "no_steam",
    "not_opted_in", "host", "no_game", "duplicate", "other_runner", "bad_stat", "other_game",
])
def test_only_our_new_game_can_own_a_login_display(tmp_path, monkeypatch, case):
    import socket

    own = "0::/user.slice/app.slice/aalc-game-relaunch.scope"
    proc = tmp_path / "proc"
    player = proc / "310"
    player.mkdir(parents=True)
    (proc / "self").mkdir()
    (proc / "self/cgroup").write_text(own if case != "foreign_controller" else "0::/other.scope")
    scope = {"wrong_group": "0::/other.scope", "sibling": "0::/other/aalc-game-relaunch.scope"}.get(case, own)
    (player / "cgroup").write_text(scope)
    (player / "cmdline").write_bytes(b"Endfield.exe\0" if case == "other_game" else b"LimbusCompany.exe\0")
    (player / "environ").write_bytes(b"DISPLAY=:2\0" + (b"" if case == "no_steam" else b"GAMESCOPE_WAYLAND_DISPLAY=gs\0"))
    (player / "stat").write_text("310 (test player) S " + "0 " * 18 + ("?" if case == "bad_stat" else "12500"))
    games = {"duplicate": [310, 320], "no_game": []}.get(case, [310])
    monkeypatch.setattr(watchdog, "scan_procs", lambda: ([410] if case == "other_runner" else [], games))
    monkeypatch.setattr(md, "enabled", lambda: case != "not_opted_in")
    monkeypatch.setenv("DISPLAY", ":2" if case == "host" else ":0")
    path = tmp_path / "X"
    monkeypatch.setattr(md, "_socket", lambda d: path)
    with socket.socket(socket.AF_UNIX) as server:
        if case == "symlink":
            server.bind(str(tmp_path / "B"))
            path.symlink_to(tmp_path / "B")
        elif case != "dead":
            server.bind(str(path))
        result = md.login_player(12501 if case == "older" else 12400, proc)
        assert result == ((310, 12500, ":2") if case == "new" else None)


@pytest.mark.parametrize("case", [
    "new", "same", "explicit", "existing", "concurrent", "not_bound", "replaced", "wrong_number", "disabled", "outside",
])
def test_launch_hint_is_distinct_from_explicit_target(tmp_path, monkeypatch, case):
    started = []
    new = ":3" if case == "same" else ":2"
    def probe(*a, **kwargs):
        ok = bool(started) or case == "existing"
        return SimpleNamespace(returncode=0 if ok else 1, stdout=f"Detected DISPLAY={new}\n")

    monkeypatch.setattr(login.subprocess, "run", probe)
    monkeypatch.setattr(login.subprocess, "Popen", lambda *a, **kw: started.append(True))
    monkeypatch.setattr(watchdog, "scan_procs", lambda: ([], [12] if case == "concurrent" else []))
    monkeypatch.setattr(md, "enabled", lambda: case != "disabled")
    monkeypatch.setattr(md, "login_scope", lambda: None if case == "outside" else "0::/aalc-game-relaunch.scope")
    bound = None if case == "not_bound" else (311, 151, ":4" if case == "wrong_number" else new)
    monkeypatch.setattr(md, "login_player", lambda *_: bound)
    result = login.launch_and_detect(tmp_path, ":3", is_hint=case != "explicit")
    assert started == ([] if case in {"existing", "concurrent", "disabled", "outside"} else [True])
    if case in {"same", "new", "replaced"}:
        assert result.display == new
        assert result.matches()
        if case == "replaced":
            bound = (311, 152, new)
            assert not result.matches()
    else:
        assert not result


def test_cli_explicit_display_cannot_be_reinterpreted_as_hint(monkeypatch):
    monkeypatch.setattr("sys.argv", ["login", "--display", ":3", "--launch-hint", ":2"])
    monkeypatch.setattr(login, "launch_and_detect", lambda **kw: pytest.fail("ambiguous display"))
    with pytest.raises(SystemExit):
        login.main()


@pytest.mark.parametrize("enabled", [True, False])
def test_automatic_launch_uses_hint_only_for_managed_installation(monkeypatch, enabled):
    calls, notes = [], []

    def run(argv, **kw):
        if argv[0] == "systemctl":
            return SimpleNamespace(stdout="inactive")
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="Managed launch hint=:3 player=42 DISPLAY=:2\na\nb\nready")

    monkeypatch.setattr(watchdog, "log", notes.append)
    monkeypatch.setattr(watchdog, "scan_procs", lambda: ([], []))
    monkeypatch.setattr(md, "enabled", lambda: enabled)
    monkeypatch.setattr(md, "free_display", lambda: ":3" if enabled else ":2")
    monkeypatch.setattr(watchdog.subprocess, "run", run)
    assert watchdog.relaunch_game()
    assert len(calls) == 1
    assert "--unit=aalc-game-relaunch" in calls[0]
    assert calls[0][-2:] == (["--launch-hint", ":3"] if enabled else ["--display", ":2"])
    assert "Managed launch hint=:3 player=42 DISPLAY=:2" in notes[0]
