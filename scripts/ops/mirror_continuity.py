"""One passive sample for the local watcher. No inputs, retries or controller ownership.

Run before a local watch tick, never in the game process. Only installations
with an enabled managed display can corroborate a stall with window hashes.
A missing player, ambiguous controller or pre-run daily check is left to the
existing process and scheduling guards.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module.expert.progress_watchdog import compute_frame_signature, frame_signature_distance  # noqa: E402
from scripts.ops import watchdog_mirror as wd  # noqa: E402
from scripts.ops.autoheal import notify_once  # noqa: E402
from scripts.ops.mirror_state import read_json, write_json  # noqa: E402

OPS = ROOT / "logs" / "ops"
STATE = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "aalc" / "continuity.json"
BATTLES = {"battle", "extreme_battle"}


def runner_dir(argv, cwd):
    if cwd != ROOT or not wd.is_runner_argv(argv) or argv.count("--out-dir") != 1:
        return None
    script = next(arg for arg in argv[1:] if not arg.startswith("-"))
    if (cwd / script).resolve() != wd.RUNNER_SCRIPT:
        return None
    index = argv.index("--out-dir") + 1
    if index >= len(argv):
        return None
    path = (cwd / argv[index]).resolve()
    if ((path.parent == OPS and re.fullmatch(r"farm_\d{8}_\d{6}", path.name))
            or (path.parent == OPS / "mirror_loop" and re.fullmatch(r"run_\d{8}_\d{6}", path.name))):
        return path
    return None


def live():
    runners, games = wd.scan_procs()
    if len(runners) != 1 or len(games) != 1:
        return None
    proc = Path("/proc") / str(runners[0])
    try:
        argv = (proc / "cmdline").read_text().rstrip("\0").split("\0")
        folder = runner_dir(argv, (proc / "cwd").resolve(strict=True))
    except (OSError, UnicodeError):
        return None
    return (folder, runners[0], games[0]) if folder and folder.is_dir() else None


def game_window(children, pid, atom):
    matches = []
    for window in children:
        if window.get_attributes().map_state != 2 or window.get_wm_name() not in {"LimbusCompany", "Limbus Company"}:
            continue
        owner = window.get_full_property(atom, 0)
        if owner is not None and list(owner.value) == [pid]:
            matches.append(window)
    return matches[0] if len(matches) == 1 else None


def sample_bands(window, width, height):
    """Sample the centers of the nine hash rows instead of decoding a full X11 frame."""
    from PIL import Image
    from Xlib import X

    rows = Image.new("L", (16, 9))
    for row in range(9):
        y = round((row + .5) * height / 9)
        raw = window.get_image(0, y - 4, width, 8, X.ZPixmap, 0xffffffff)
        band = Image.frombytes("RGB", (width, 8), raw.data, "raw", "BGRX")
        rows.paste(band.convert("L").resize((16, 1)), (0, row))
    return compute_frame_signature(rows)


def _capture_module():
    # Importing module.automation eagerly initializes the desktop input handler
    # and OCR. Load the existing read-only capture adapter without that package.
    path = ROOT / "module/automation/gamescope_capture.py"
    spec = importlib.util.spec_from_file_location("aalc_passive_capture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _usable(sig: str | None) -> bool:
    return bool(isinstance(sig, str) and re.fullmatch(r"[0-9a-f]{32}", sig) and sig not in {"0" * 32, "f" * 32})


def _gamescope_signature(pid: int, *, proc: Path = Path("/proc")) -> str:
    """Gamescope may be presenting via Wayland while all X11 pixels are black."""
    import psutil

    try:
        parents = [p.pid for p in psutil.Process(pid).parents() if p.name() in {"gamescope", "gamescope-wl"}]
        if len(parents) != 1:
            return ""
        group = (proc / str(pid) / "cgroup").read_text().strip()
        if (not group.endswith("/aalc-game-relaunch.scope")
                or (proc / str(parents[0]) / "cgroup").read_text().strip() != group):
            return ""
        capture = _capture_module().KWinWindowCapture(owner_pid=parents[0])
        frame = capture.capture(width=0, height=0)
        sig = compute_frame_signature(frame)
        return sig if _usable(sig) else ""
    except (psutil.Error, OSError, RuntimeError, ValueError):
        return ""


def signature(pid):
    """Opt-in isolated display only. Never read the desktop or save a screenshot."""
    try:
        from Xlib.display import Display

        from scripts.ops import managed_display

        if not managed_display.enabled() or not (target := managed_display.active()):
            return ""
        display = Display(target)
        try:
            windows = display.screen().root.query_tree().children
            window = game_window(windows, pid, display.intern_atom("_NET_WM_PID"))
            if window is None:
                return ""
            g = window.get_geometry()
            if g.depth not in (24, 32) or not (640 <= g.width <= 4096 and 360 <= g.height <= 2304):
                return ""
            sig = sample_bands(window, g.width, g.height)
            if _usable(sig):
                return sig
            if not managed_display.matches(target):
                return ""
            return _gamescope_signature(pid)
        finally:
            display.close()
    except Exception:  # A disappearing X server or window is never evidence of a stationary screen.
        return ""


def advance(old, identity, heartbeat, now, probe):
    """Count actual HUD movement, not submits, touches or repeat dispatches."""
    scene = heartbeat.get("scene")
    if not isinstance(scene, str) or not scene:
        scene = "unknown"
    floor = heartbeat.get("floor")
    battle = heartbeat.get("battle")
    marker = battle.get("last_wave_turn") if scene in BATTLES and isinstance(battle, dict) else None
    family = BATTLES if scene in BATTLES else {scene}
    recent = heartbeat.get("recent_transitions")
    prior = next((r.get("seq") for r in reversed(recent if isinstance(recent, list) else [])
                  if isinstance(r, dict) and r.get("scene") not in family), None)
    sample = {"identity": identity, "at": now, "scene": scene, "floor": floor, "turn": marker,
              "prior": prior, "since": now, "alert": ""}
    if (identity != old.get("identity") or old.get("scene") not in family or floor != old.get("floor")
            or type(old.get("at")) is not int or type(old.get("since")) is not int
            or not 0 <= old["since"] <= old["at"] <= now <= old["at"] + 240
            or (prior is not None and prior != old.get("prior"))
            or (marker is not None and marker != old.get("turn"))):
        return sample
    sample.update(since=old["since"], turn=marker or old.get("turn"), prior=prior or old.get("prior"))
    elapsed = now - sample["since"]
    threshold = 150 if scene in BATTLES or scene in {"shop", "start"} else 60
    if elapsed < threshold:
        return sample
    sig = probe()
    if _usable(sig):
        sample.update(sig=sig, sampled=now)
        if (_usable(old.get("sig")) and type(old.get("sampled")) is int
                and sample["since"] <= old["sampled"] <= old["at"]
                and frame_signature_distance(sig, old["sig"]) <= 4):
            sample["sampled"] = old["sampled"]
            if now - old["sampled"] >= 45:
                sample["alert"] = "stationary"
    if elapsed >= 360 and not sample["alert"]:
        sample["alert"] = "progress"
    return sample


def tick(path=STATE, now=None):
    old = read_json(path)
    current = live()
    heartbeat = read_json(current[0] / "last_progress.json") if current else {}
    if not current or not heartbeat:
        # The daily subprocess may own the lock before the new run's first heartbeat.
        if not old.get("idle"):
            write_json(path, {"idle": True})
        return
    folder, pid, game = current
    now = int(time.time()) if now is None else now
    uid = f"{folder.name}/{pid}/{game}"
    sample = advance(old, uid, heartbeat, now, lambda: signature(game))
    if current != live():
        return
    if sample["alert"]:
        # A real turn change invalidates the sample. A new timestamp alone does not.
        fresh = read_json(folder / "last_progress.json")
        if not fresh or advance(old, uid, fresh, now, lambda: sample.get("sig"))["since"] != sample["since"]:
            return
    if sample["alert"] and (not old.get("alert") or sample["since"] != old.get("since")):
        detail = "两次画面接近静止" if sample["alert"] == "stationary" else "请核对当前界面"
        notify_once(f"{uid}/{sample['since']}", f"镜牢第{sample['floor']}层已{now - sample['since']}秒未核实推进，"
                    f"{detail}，保留原控制器。", now=now, path=path.with_name("continuity-alerts.json"))
    write_json(path, sample)


if __name__ == "__main__":
    tick()
