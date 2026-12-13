"""Linux 下隔离 XWayland / Gamescope 显示器的发现与启动参数工具。"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def parse_proc_environ(raw: bytes) -> dict[str, str]:
    """解析 `/proc/<pid>/environ` 的 NUL 分隔字节流为字典。"""
    env: dict[str, str] = {}
    for entry in raw.split(b"\x00"):
        if b"=" not in entry:
            continue
        k, v = entry.split(b"=", 1)
        key = k.decode("utf-8", errors="ignore").strip()
        if key:
            env[key] = v.decode("utf-8", errors="ignore")
    return env


def detect_limbus_isolated_display(
    host_display: str | None = None,
    proc_root: Path = Path("/proc"),
) -> str | None:
    """扫描 `/proc` 中独立 `DISPLAY` 下运行的 Limbus Company 进程，避免宿主抢鼠标。"""
    host = (host_display if host_display is not None else os.environ.get("DISPLAY", ":0")).strip()
    if not proc_root.exists():
        return None

    for pid_dir in proc_root.iterdir():
        if not pid_dir.name.isdigit():
            continue
        cmdline_path = pid_dir / "cmdline"
        environ_path = pid_dir / "environ"
        try:
            raw_cmd = cmdline_path.read_bytes().decode("utf-8", errors="ignore")
        except OSError:
            continue
        args = [a for a in raw_cmd.split("\x00") if a]
        if not args:
            continue
        argv0_low = args[0].lower()
        if any(tok in argv0_low for tok in ("gamescopereaper", "srt-bwrap", "pv-adverb", "proton")):
            continue
        argv0_base = argv0_low.replace("\\", "/").rsplit("/", 1)[-1]
        if any(tok in argv0_base for tok in ("python", "gamescope")):
            continue
        if argv0_base != "limbuscompany.exe":
            continue
        try:
            env = parse_proc_environ(environ_path.read_bytes())
        except OSError:
            continue
        cand_display = env.get("DISPLAY", "").strip()
        # A worker may already be on the target display. Only a confirmed
        # gamescope process may override the implicit host exclusion.
        same_target = (host_display is None and env.get("GAMESCOPE_WAYLAND_DISPLAY")
                       and os.environ.get("AALC_ISOLATED_DISPLAY") == cand_display)
        if not cand_display or (cand_display == host and not same_target):
            continue
        if proc_root == Path("/proc") and cand_display.startswith(":"):
            disp_num = cand_display[1:].split(".", 1)[0]
            if not disp_num.isdigit() or not Path(f"/tmp/.X11-unix/X{disp_num}").exists():
                continue
        has_gamescope = bool(env.get("GAMESCOPE_WAYLAND_DISPLAY", "").strip())
        if has_gamescope or not env.get("WAYLAND_DISPLAY", "").strip():
            return cand_display
    return None


def resolve_isolated_display() -> str | None:
    """解析目标隔离 X11 DISPLAY：环境变量显式指定优先；pytest 下不触发宿主 `/proc` 自动探测。"""
    explicit = os.environ.get("AALC_ISOLATED_DISPLAY", "").strip()
    if explicit:
        return explicit
    if os.environ.get("AALC_DISABLE_AUTO_ISOLATED_DISPLAY", "").strip() == "1":
        return None
    if os.environ.get("PYTEST_CURRENT_TEST") or "pytest" in sys.modules:
        return None
    return detect_limbus_isolated_display()


def build_gamescope_launch_args(
    game_width: int = 2560,
    game_height: int = 1440,
    output_width: int = 960,
    output_height: int = 540,
    backend: str = "wayland",
) -> list[str]:
    """构建让 Limbus 在独立 XWayland 内渲染并以小窗监控的 gamescope 启动参数。"""
    return [
        "gamescope",
        "--backend",
        str(backend),
        "-W",
        str(int(output_width)),
        "-H",
        str(int(output_height)),
        "-w",
        str(int(game_width)),
        "-h",
        str(int(game_height)),
        "--force-windows-fullscreen",
    ]


def format_steam_launch_options(
    game_width: int = 2560,
    game_height: int = 1440,
    output_width: int = 960,
    output_height: int = 540,
    backend: str = "wayland",
) -> str:
    """生成可直接粘贴进 Steam 游戏属性「启动选项」的字符串。"""
    args = build_gamescope_launch_args(
        game_width=game_width,
        game_height=game_height,
        output_width=output_width,
        output_height=output_height,
        backend=backend,
    )
    return " ".join(args) + " -- %command%"


def is_isolated_display_socket_alive(
    display_name: str | None = None,
    socket_dir: Path = Path("/tmp/.X11-unix"),
) -> bool:
    """检查隔离 X11/XWayland 显示套接字是否仍存活，避免 gamescope 退出后截图无限空转。"""
    target = (display_name if display_name is not None else (resolve_isolated_display() or "")).strip()
    if not target or not target.startswith(":"):
        return True
    disp_num = target[1:].split(".", 1)[0]
    if not disp_num.isdigit():
        return True
    return (socket_dir / f"X{disp_num}").exists()


__all__ = [
    "build_gamescope_launch_args",
    "detect_limbus_isolated_display",
    "format_steam_launch_options",
    "is_isolated_display_socket_alive",
    "parse_proc_environ",
    "resolve_isolated_display",
]
