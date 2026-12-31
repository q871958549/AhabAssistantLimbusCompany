"""Choose the managed Limbus X server, independently of other Gamescope clients."""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

DEFAULT = ":2"
DISPLAYS = tuple(f":{n}" for n in range(2, 10))


def enabled() -> bool:
    """Opt in per installation, as with the daily timer."""
    home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    marker = home / "aalc" / "managed-display"
    return marker.is_symlink() and marker.resolve() == Path(__file__).resolve()


def _socket(display: str) -> Path:
    return Path("/tmp/.X11-unix") / f"X{display[1:]}"


def free_display() -> str | None:
    """A launch hint only. The launcher must still verify which display Limbus got."""
    choices = DISPLAYS if enabled() else (DEFAULT,)
    return next((d for d in choices if not _socket(d).exists()
                 and not Path(f"/tmp/.X{d[1:]}-lock").exists()), None)


def scoped_display(games: list[int], proc: Path, alive: Callable[[str], bool]) -> str | None:
    """Require a unique real player in the dedicated game scope, never the host desktop."""
    if len(games) != 1:
        return None
    player = proc / str(games[0])
    try:
        binary = (player / "cmdline").read_bytes().split(b"\0", 1)[0].replace(b"\\", b"/")
        group = (player / "cgroup").read_text().strip().split("/")
        entries = (player / "environ").read_bytes().split(b"\0")
        env = dict(item.split(b"=", 1) for item in entries if b"=" in item)
        display = env.get(b"DISPLAY", b"").decode("ascii")
    except (OSError, UnicodeError):
        return None
    if (binary.rsplit(b"/", 1)[-1].lower() != b"limbuscompany.exe" or "aalc-game-relaunch.scope" not in group
            or not env.get(b"GAMESCOPE_WAYLAND_DISPLAY", b"").strip() or display not in DISPLAYS
            or display == os.environ.get("DISPLAY", ":0").split(".")[0] or not alive(display)):
        return None
    return display


def active() -> str | None:
    if not enabled():
        return DEFAULT
    from scripts.ops.watchdog_mirror import scan_procs

    return scoped_display(scan_procs()[1], Path("/proc"), lambda d: _socket(d).is_socket())


def login_scope(proc: Path = Path("/proc")) -> str | None:
    try:
        group = (proc / "self/cgroup").read_text().strip()
    except (OSError, ValueError):
        return None
    return group if group.endswith("/aalc-game-relaunch.scope") else None


def login_player(earliest_tick: int, proc: Path = Path("/proc")) -> tuple[int, int, str] | None:
    """Bind login only to a player born in the launcher's own dedicated systemd scope."""
    from scripts.ops.watchdog_mirror import scan_procs

    if not enabled():
        return None
    runners, games = scan_procs()
    if runners or len(games) != 1:
        return None
    player = proc / str(games[0])

    def start_tick():
        # Field 22 follows the parenthesised command name, which can contain spaces.
        return int((player / "stat").read_text().rsplit(")", 1)[1].split()[19])

    try:
        birth = start_tick()
        group = login_scope(proc)
        if birth < earliest_tick or not group or (player / "cgroup").read_text().strip() != group:
            return None
        display = scoped_display(games, proc, lambda d: _socket(d).is_socket())
        if not display:
            return None
        path = _socket(display)
        if path.is_symlink() or path.stat().st_uid != os.getuid() or start_tick() != birth:
            return None
        return games[0], birth, display
    except (OSError, ValueError, IndexError):
        return None


def matches(display: str | None) -> bool:
    return bool(display and display == active())


def required() -> str:
    display = active()
    if not display:
        raise RuntimeError("未能核实边狱巴士独立窗口，停止操作")
    return display
