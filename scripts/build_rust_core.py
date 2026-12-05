"""编译并将 Rust PyO3 扩展 `aalc_core` 安装到 `module/expert/`。"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_DIR = REPO_ROOT / "rust"
TARGET_DIR = RUST_DIR / "target" / "release"
EXPERT_DIR = REPO_ROOT / "module" / "expert"


def _expected_ext_paths() -> tuple[Path, Path]:
    system = platform.system().lower()
    if system == "windows":
        return TARGET_DIR / "aalc_core.dll", EXPERT_DIR / "aalc_core.pyd"
    if system == "darwin":
        return TARGET_DIR / "libaalc_core.dylib", EXPERT_DIR / "aalc_core.so"
    return TARGET_DIR / "libaalc_core.so", EXPERT_DIR / "aalc_core.so"


def build_rust_core() -> Path:
    """编译 release 版 `aalc-py` 并复制到 `module/expert/`。"""
    env = dict(os.environ)
    env["PYO3_PYTHON"] = sys.executable

    proc = subprocess.run(
        ["cargo", "build", "--release", "-p", "aalc-py"],
        cwd=RUST_DIR,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"cargo build 失败 (rc={proc.returncode})")

    built_path, dest_path = _expected_ext_paths()
    if not built_path.is_file():
        raise FileNotFoundError(f"未找到编译产物: {built_path}")

    EXPERT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_path, dest_path)

    verify = subprocess.run(
        [
            sys.executable,
            "-c",
            "from module.expert import aalc_core; print('aalc_core version:', aalc_core.version())",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        raise RuntimeError(f"导入验证失败: {verify.stderr.strip() or verify.stdout.strip()}")
    sys.stdout.write(verify.stdout)
    return dest_path


if __name__ == "__main__":
    out_path = build_rust_core()
    print(f"已安装 Rust 扩展: {out_path}")
