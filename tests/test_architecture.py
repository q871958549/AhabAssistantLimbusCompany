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

# Ratchet ceiling: reverse imports may only be retired, never added.
MAX_LEGACY_IMPORTS = 14

# Hard line-count watermarks on legacy monoliths (must only shrink; extract new logic into submodules).
MONOLITH_LINE_BUDGETS: dict[str, int] = {
    "module/expert/extreme_battle.py": 6164,
    "tasks/mirror/in_shop.py": 6039,
    "scripts/ops/mirror_recovery.py": 3956,
    "tasks/mirror/mirror.py": 3578,
    "scripts/ops/run_mirror_cycle.py": 2080,
    "tasks/event/event_handling.py": 1995,
    "scripts/ops/mirror_loop.py": 1690,
}

# Default upper bound for non-grandfathered files in core domain and ops layers.
DEFAULT_LAYER_FILE_BUDGET = 1500
STRICT_NEW_MODULE_BUDGET = 850
STRICT_NEW_PREFIXES = (
    "module/navigation/",
    "module/perception/",
    "module/state_store.py",
    "module/ops_notify.py",
    "scripts/ops/aalcctl.py",
    "scripts/ops/web_console.py",
)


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

    assert len(LEGACY_IMPORTS) <= MAX_LEGACY_IMPORTS, (
        f"LEGACY_IMPORTS grew ({len(LEGACY_IMPORTS)} > {MAX_LEGACY_IMPORTS}); retire imports instead of adding exceptions"
    )
    assert not found - LEGACY_IMPORTS, f"Move these imports to the caller: {sorted(found - LEGACY_IMPORTS)}"
    assert not LEGACY_IMPORTS - found, f"Remove obsolete exceptions: {sorted(LEGACY_IMPORTS - found)}"


def test_monolith_watermarks_and_layer_file_budgets() -> None:
    violations: list[str] = []
    for rel, limit in MONOLITH_LINE_BUDGETS.items():
        path = ROOT / rel
        lines = len(path.read_text(encoding="utf-8").splitlines())
        if lines > limit:
            violations.append(f"{rel}: {lines} lines > monolith watermark {limit} (extract a submodule)")

    for layer in ("module", "scripts/ops"):
        for path in sorted((ROOT / layer).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel in MONOLITH_LINE_BUDGETS:
                continue
            limit = STRICT_NEW_MODULE_BUDGET if rel.startswith(STRICT_NEW_PREFIXES) else DEFAULT_LAYER_FILE_BUDGET
            lines = len(path.read_text(encoding="utf-8").splitlines())
            if lines > limit:
                violations.append(f"{rel}: {lines} lines > budget {limit}")

    assert not violations, "File size budget exceeded:\n  " + "\n  ".join(violations)


def test_ops_log_dir_has_no_stray_python_scripts() -> None:
    ops_dir = ROOT / "logs" / "ops"
    if not ops_dir.is_dir():
        return
    stray = sorted(p.name for p in ops_dir.glob("*.py"))
    assert not stray, f"Move one-off debug scripts out of logs/ops/ into scratch/: {stray}"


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
