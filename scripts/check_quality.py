"""路线 A 本地质量门禁：一键运行全量 Ruff 静态检查与无头 Pytest 回归测试。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUFF_TARGETS = ("app", "module", "tasks", "utils", "tests")


def _venv_bin(name: str) -> str:
    candidate = REPO_ROOT / ".venv" / "bin" / name
    if candidate.is_file():
        return str(candidate)
    return name


def main() -> int:
    ruff_cmd = [
        _venv_bin("ruff"),
        "check",
        "--exclude",
        "tasks/battle/battle.py",
        *RUFF_TARGETS,
    ]
    sys.stdout.write("[1/2] Running ruff check...\n")
    sys.stdout.flush()
    ruff_proc = subprocess.run(ruff_cmd, cwd=REPO_ROOT, check=False)
    if ruff_proc.returncode != 0:
        return ruff_proc.returncode

    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)

    pytest_cmd = [_venv_bin("pytest"), "-ra"]
    sys.stdout.write("[2/2] Running headless pytest...\n")
    sys.stdout.flush()
    pytest_proc = subprocess.run(pytest_cmd, cwd=REPO_ROOT, env=env, check=False)
    return pytest_proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
