"""Schemacraft CLI. Passive by default. Invoke via python -m scripts.ops.schemacraft."""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
import time
from contextlib import ExitStack, chdir
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from PIL import Image

from module.navigation.schemacraft import Action
from module.state_store import get_state_store
from scripts.ops import box_sync, mirror_input_guard, schema_care, watchdog_mirror
from scripts.ops.inspect_screen import _capture_live_image, _probe_logging
from tasks.schemacraft import Run


def private_config(runtime: Path) -> None:
    """Isolate Config's import-time rewrite, backup rotation and theme sync in this CLI process."""
    import module

    if "module.config" in sys.modules:
        raise RuntimeError("配置已在隔离前加载")
    runtime = runtime.resolve()
    source = Path(module.CONFIG_PATH)
    private = runtime / "runtime.yaml"
    copyfile(source, private)
    module.CONFIG_PATH = str(private)
    module.VERSION_PATH = str(Path(module.VERSION_PATH).resolve())
    module.EXAMPLE_PATH = str(Path(module.EXAMPLE_PATH).resolve())
    module.THEME_PACK_LIST_EXAMPLE_PATH = str(Path(module.THEME_PACK_LIST_EXAMPLE_PATH).resolve())
    module.THEME_PACK_LIST_PATH = str(runtime / "themes.yaml")
    module.THEME_PACK_WEIGHT_PATH = str(runtime / "weights")
    # Config's initial backup directory is relative and cannot be set before
    # singleton construction. No OCR, input or battle workers are running yet.
    with chdir(runtime):
        from module.config import cfg

        cfg.backup_path = cfg.backup_path.resolve()


def same_capture_owner(owned: tuple[int, str]) -> bool:
    # A single /proc sample can be incomplete. Wait without capturing or
    # sending any input. A different owner always terminates immediately.
    for delay in (0, 0.35, 0.7):
        if delay:
            time.sleep(delay)
        current = box_sync.session()
        if current is not None:
            return current == owned
    return False


def input_available(owned: tuple[int, str]) -> bool:
    # Missing process samples can be transient. Never retry user input
    # contention or a known different game. Re-test idle after any gap.
    if not mirror_input_guard.idle(owned[1]):
        sys.stdout.write("Schemacraft deferred: isolated display busy or unavailable.\n")
        return False
    current = box_sync.session()
    if current is None:
        if same_capture_owner(owned) and mirror_input_guard.idle(owned[1]):
            current = box_sync.session()
    if current != owned:
        sys.stdout.write("Schemacraft deferred: game ownership unavailable or changed.\n")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--care", action="store_true")
    parser.add_argument("--pause-at-map", action="store_true")
    args = parser.parse_args()
    store = get_state_store()
    folder = store.state_dir / "schemacraft"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.care and not schema_care.priority(folder):
        return 0
    with ExitStack() as stack:
        for path in (store.stockpile_lock, store.mirror_loop_lock, store.runner_lock):
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return os.EX_TEMPFAIL
        runtime = stack.enter_context(TemporaryDirectory(prefix="aalc-schema-"))
        private_config(Path(runtime))
        owned = box_sync.session()
        if not owned and args.care and watchdog_mirror.scan_procs() == ([], []):
            if schema_care.priority(folder) in {"daily", "convert"} and watchdog_mirror.relaunch_game():
                owned = box_sync.session()
        if not owned:
            return os.EX_TEMPFAIL
        _, display = owned
        os.environ["AALC_ISOLATED_DISPLAY"] = display
        with _probe_logging(True):
            from module.ocr import ocr
            from module.perception.schemacraft import observe

        def capture() -> Image.Image:
            if not same_capture_owner(owned):
                raise RuntimeError("游戏归属变化")
            img, error = _capture_live_image(display)
            if error == "screenshot_returned_none" and box_sync.session() == owned:
                time.sleep(0.3)
                img, error = _capture_live_image(display)
            if img is None or error or img.size != (2560, 1440):
                raise RuntimeError(error or "分辨率变化")
            return img

        def ready(action: Action) -> bool:
            # A known refusal happens before persisting a click. An error after
            # handing input to X11 must leave the intent pending.
            if not (args.step or args.run or args.care):
                return False
            if action.kind in {
                "open",
                "enter",
                "start",
                "resume",
                "roll",
                "first_ego",
                "random_first",
            } and schema_care.priority(folder):
                return False
            return input_available(owned)

        def click(action: Action) -> None:
            from module.automation.input_handlers.isolated_x11 import get_isolated_x11_backend

            if box_sync.session() != owned:
                raise RuntimeError("隔离窗口归属变化")
            get_isolated_x11_backend(display).click(action.x, action.y)

        def maintain() -> None:
            if not mirror_input_guard.idle(display) or box_sync.session() != owned:
                raise RuntimeError("隔离窗口忙")
            if schema_care.priority(folder) == "daily" and schema_care.reconcile_unpaid_exp(
                folder, capture, ocr, lambda: box_sync.session() == owned and mirror_input_guard.idle(display)
            ):
                sys.stdout.write("Verified unchanged EXP progress and no module debit across five frames.\n")
            schema_care.maintain(folder, display)

        watch = None
        if args.run and not args.care:
            from module.automation.input_handlers.linux_input import LinuxInput
            from scripts.ops.schema_playback import Playback

            watch = Playback(
                folder,
                capture,
                ocr.run,
                display,
                lambda: mirror_input_guard.idle(display),
                lambda: box_sync.session() == owned,
                LinuxInput().mouse_hold_playback,
            ).watch

        run = Run(
            folder,
            capture,
            lambda img: observe(img, ocr.run),
            click,
            ready=ready,
            care=lambda: args.pause_at_map or bool(schema_care.priority(folder)),
            maintain=maintain,
            care_only=args.care,
            playback=watch,
        )
        if args.run or args.care:
            if args.care and not mirror_input_guard.idle(display):
                return os.EX_TEMPFAIL
            if schema_care.priority(folder) == "daily":
                schema_care.resume_attendance(
                    folder,
                    capture,
                    ocr,
                    click,
                    lambda: box_sync.session() == owned and mirror_input_guard.idle(display),
                )
            result = run.play(args.seconds)
            sys.stdout.write(f"{result}\n")
            return 0 if result in {"maintained", "defer", "cleared"} else 2
        result = run.step() if args.step else run.probe().page
        sys.stdout.write(f"{result} {run.state}\n")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
