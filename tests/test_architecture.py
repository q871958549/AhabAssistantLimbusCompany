"""Offline dependency checks. Never import the desktop app or start a game."""

import ast
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Existing reverse imports, down to the imported symbol. Delete entries as callers migrate.
LEGACY_IMPORTS = {
    ("module/automation/automation.py", "tasks.base.script_task_scheme.init_game"),
    ("module/automation/screenshot.py", "tasks.base.script_task_scheme.init_game"),
    ("module/expert/extreme_battle.py", "tasks.base.back_init_menu.defeat_retry_controls"),
    ("module/expert/extreme_battle.py", "tasks.battle.battle"),
    ("module/expert/extreme_battle.py", "tasks.event.event_handling"),
    ("module/game_and_screen/game.py", "tasks.base.retry.kill_game"),
    ("module/game_and_screen/screen.py", "app.mediator"),
    ("module/update/check_update.py", "app.mediator"),
    ("module/update/check_update.py", "app.card.messagebox_custom.BaseInfoBar"),
    ("module/update/check_update.py", "app.card.messagebox_custom.MessageBoxUpdate"),
    ("tasks/base/make_enkephalin_module.py", "app.mediator"),
    ("tasks/base/script_task_scheme.py", "app.mediator"),
    ("tasks/base/script_task_scheme.py", "app.windows_toast.TemplateToast"),
    ("tasks/base/script_task_scheme.py", "app.windows_toast.send_toast"),
}


def _absolute_imports(path: Path) -> Iterator[str]:
    # The application packages are separate top-level packages. Include local and aliased imports.
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and not node.level:
            for alias in node.names:
                yield f"{node.module}.{alias.name}"


def test_dependency_direction() -> None:
    found = set()
    for package in ("app", "tasks", "module", "utils"):
        for path in (ROOT / package).rglob("*.py"):
            rel = path.relative_to(ROOT).as_posix()
            forbidden = {"scripts"}
            if package != "app":
                forbidden.add("app")
            if package in {"module", "utils"}:
                forbidden.add("tasks")
            if rel.startswith(
                ("module/expert/", "tasks/battle/", "tasks/mirror/", "tasks/event/", "tasks/daily/", "tasks/teams/")
            ):
                forbidden.update({"PySide6", "PyQt6", "qfluentwidgets"})
            for target in _absolute_imports(path):
                if target.partition(".")[0] in forbidden:
                    found.add((rel, target))

    assert not found - LEGACY_IMPORTS, f"Move these imports to the caller: {sorted(found - LEGACY_IMPORTS)}"
    assert not LEGACY_IMPORTS - found, f"Remove obsolete exceptions: {sorted(LEGACY_IMPORTS - found)}"


def test_watchdog_import_without_native_engine() -> None:
    # Use a fresh interpreter so a previously loaded extension cannot mask an eager import.
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            """
import sys
sys.modules["module.expert.aalc_core"] = None
from module.expert import ExpertEngine, progress_watchdog

try:
    ExpertEngine()
except RuntimeError as exc:
    assert isinstance(exc.__cause__, ImportError)
else:
    raise AssertionError("Explicit engine construction must report the missing extension")
""",
        ],
        cwd=ROOT,
        check=True,
    )
