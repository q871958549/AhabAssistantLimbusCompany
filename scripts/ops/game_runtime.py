"""Bound the isolated player's stdout and keep launch/crash evidence across log rotations."""

from __future__ import annotations

import fcntl
import logging
import os
import re
import subprocess
import sys
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path

from scripts.ops.mirror_state import read_json, write_json

STATE = Path(os.getenv("XDG_STATE_HOME") or Path.home() / ".local/state") / "aalc/runtime"
LOG_BYTES = 4 * 1024**2
BACKUPS = 3
HISTORY = 64
SIGNAL = re.compile(
    r"Crash!!!|Fatal error|DXGI_ERROR|device (?:lost|removed)|out of memory|failed to allocate|"
    r"Unhandled Exception|Primary child shut down",
    re.I,
)
RENDERER = re.compile(r"Version:\s+(Direct3D 1[12])\b")


def player_args(renderer: str, pipe: Path) -> list[str]:
    if renderer not in ("d3d11", "default"):
        raise ValueError(renderer)
    return (["-force-d3d11"] if renderer == "d3d11" else []) + ["-logFile", "Z:" + str(pipe).replace("/", chr(92))]


def previous_player(compat: Path) -> dict:
    data = compat / "pfx/drive_c/users/steamuser/AppData"
    log = data / "LocalLow/ProjectMoon/LimbusCompany/Player.log"
    dumps = data / "Local/Temp/ProjectMoon/LimbusCompany/Crashes"
    result = {}
    try:
        latest = max(dumps.glob("Crash_*/crash.dmp"), key=lambda p: p.stat().st_mtime, default=None)
        if latest:
            result.update(dump=str(latest), dump_time=latest.stat().st_mtime)
        if log.is_file():
            stat = log.stat()
            with log.open("rb") as stream:
                head = stream.read(65536).decode("utf-8", "replace")
                stream.seek(max(0, stat.st_size - 131072))
                tail = stream.read().decode("utf-8", "replace")
            renderer = RENDERER.search(head)
            result.update(
                bytes=stat.st_size,
                mtime=stat.st_mtime,
                crashed="Crash!!!" in tail,
                renderer=renderer[1] if renderer else None,
            )
    except OSError as exc:
        result["read_error"] = str(exc)
    return result


def capture(stream, compat: Path, renderer: str, *, root=STATE, limit=LOG_BYTES):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    history_path = root / "sessions.json"
    sessions = read_json(history_path).get("sessions", [])[-(HISTORY - 1) :]
    if sessions and not sessions[-1].get("ended_at"):
        sessions[-1]["interrupted"] = True
    current = dict(
        started_at=time.time(),
        requested=renderer,
        previous=previous_player(compat),
        observed=None,
        suppressed=0,
        bytes_read=0,
        signals=[],
    )
    sessions.append(current)
    out = RotatingFileHandler(root / "player.log", maxBytes=limit, backupCount=BACKUPS, encoding="utf-8")
    out.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log = logging.Logger("aalc.runtime")
    log.addHandler(out)
    log.info("session started renderer=%s", renderer)

    def checkpoint():
        try:
            write_json(history_path, {"sessions": sessions})
        except OSError:
            # Keep draining the pipe on a transient disk error.
            log.exception("runtime checkpoint unavailable")

    checkpoint()
    saved = time.monotonic()
    try:
        while raw := stream.readline(16384):
            current["bytes_read"] += len(raw)
            line = raw.decode("utf-8", "replace").strip()
            now = time.monotonic()
            changed = False
            if "doesn't have _Stencil property" in line:
                current["suppressed"] += 1
                if current["suppressed"] == 1:
                    log.info("Repeated material warning, further copies counted: %s", line[:250])
            elif line:
                log.info("%s", line)
                if match := RENDERER.search(line):
                    current["observed"] = match[1]
                    changed = True
                if line.startswith("Initialize engine version:"):
                    current["engine"] = line.partition(":")[2].strip()[:80]
                    changed = True
                if SIGNAL.search(line):
                    signal = {"time": time.time(), "message": line[:256]}
                    current.setdefault("first_signal", signal)
                    current["signals"] = (current["signals"] + [signal])[-8:]
                    if "Crash!!!" in line:
                        current["crash_at"] = signal["time"]
                    changed = True
            if changed or now - saved >= 60:
                current["last_output_at"] = time.time()
                checkpoint()
                saved = now
    finally:
        current.update(ended_at=time.time(), final=previous_player(compat))
        checkpoint()
        out.close()


def launch(command: list[str], env: dict, cwd: Path, compat: Path, renderer: str):
    """Keep both processes in the independent gamescope scope. Close the parent's copy of the pipe."""
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (STATE / "launch.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _spawn(command, env, cwd, compat, renderer, guard.fileno())


def _spawn(command, env, cwd, compat, renderer, lock_fd):
    # Wine starts the Windows game with stdout attached to /dev/null.
    # Pass a named pipe through its Z: mapping, kept open by gamescope until exit.
    pipe = STATE / f"unity-{uuid.uuid4().hex}.pipe"
    os.mkfifo(pipe, 0o600)
    try:
        with os.fdopen(os.open(pipe, os.O_RDONLY | os.O_NONBLOCK), "rb") as src, pipe.open("wb") as dest:
            os.set_blocking(src.fileno(), True)
            subprocess.Popen(
                [sys.executable, "-m", "scripts.ops.game_runtime", str(compat), renderer, str(pipe)],
                cwd=Path(__file__).resolve().parents[2],
                stdin=src,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=(lock_fd,),
            )
            return subprocess.Popen(
                command + player_args(renderer, pipe),
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=dest,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError:
        if pipe.is_fifo():
            pipe.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    os.umask(0o077)
    try:
        capture(sys.stdin.buffer, Path(sys.argv[1]), sys.argv[2])
    finally:
        target = Path(sys.argv[3])
        if target.is_fifo():
            target.unlink(missing_ok=True)
