"""在独立 Gamescope XWayland 显示器内启动 Limbus Company（消除脚本抢鼠标与视频花屏）。"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from module.automation.isolated_display import (  # noqa: E402
    build_gamescope_launch_args,
    detect_limbus_isolated_display,
    format_steam_launch_options,
)

LIMBUS_APP_ID = "1973530"


def _find_steam_paths() -> dict[str, Path] | None:
    """定位 Proton、SteamLinuxRuntime_4、LimbusCompany.exe、compatdata 与视频转码缓存路径。"""
    steam_root = Path.home() / ".local" / "share" / "Steam"
    candidates = [
        Path.home() / "Games" / "SteamLibrary" / "steamapps",
        steam_root / "steamapps",
    ]
    proton_bin: Path | None = None
    exe_path: Path | None = None
    compat_dir: Path | None = None
    runtime_entry: Path | None = None
    shader_dir: Path | None = None
    media_dir: Path | None = None
    steamapps_dir: Path | None = None

    for sa in candidates:
        cand_exe = sa / "common" / "Limbus Company" / "LimbusCompany.exe"
        cand_proton = sa / "common" / "Proton - Experimental" / "proton"
        cand_compat = sa / "compatdata" / LIMBUS_APP_ID
        cand_rt = sa / "common" / "SteamLinuxRuntime_4" / "_v2-entry-point"
        cand_shader = sa / "shadercache" / LIMBUS_APP_ID
        cand_media = cand_shader / "fozmediav1"
        if exe_path is None and cand_exe.is_file():
            exe_path = cand_exe
            steamapps_dir = sa
        if proton_bin is None and cand_proton.is_file():
            proton_bin = cand_proton
        if compat_dir is None and cand_compat.is_dir():
            compat_dir = cand_compat
        if runtime_entry is None and cand_rt.is_file():
            runtime_entry = cand_rt
        if shader_dir is None and cand_shader.is_dir():
            shader_dir = cand_shader
        if media_dir is None and cand_media.is_dir():
            media_dir = cand_media

    if proton_bin is None or exe_path is None or compat_dir is None or steamapps_dir is None:
        return None
    out: dict[str, Path] = {
        "proton_bin": proton_bin,
        "exe_path": exe_path,
        "compat_dir": compat_dir,
        "steam_root": steam_root,
        "steamapps_dir": steamapps_dir,
    }
    if runtime_entry is not None:
        out["runtime_entry"] = runtime_entry
    if shader_dir is not None:
        out["shader_dir"] = shader_dir
    if media_dir is not None:
        out["media_dir"] = media_dir
    return out


def _is_steam_running() -> bool:
    """根据 `~/.steam/steam.pid` 与 `/proc/<pid>/comm` 检查 Steam 客户端是否已在运行。"""
    pid_file = Path.home() / ".steam" / "steam.pid"
    if not pid_file.is_file():
        return False
    try:
        pid_text = pid_file.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return False
    if not pid_text.isdigit():
        return False
    comm_file = Path("/proc") / pid_text / "comm"
    if not comm_file.is_file():
        return False
    try:
        comm = comm_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
    except OSError:
        return False
    return "steam" in comm


def _ensure_steam_running(timeout: float = 45.0) -> bool:
    """若宿主 Steam 未启动则静默拉起并等待 IPC 就绪。"""
    if _is_steam_running():
        return True
    steam_bin = shutil.which("steam")
    if steam_bin is None:
        return False

    log_path = Path("/tmp/steam_silent.log")
    with log_path.open("w", encoding="utf-8") as log_f:
        subprocess.Popen(
            [steam_bin, "-silent", "-nochatui", "-nofriendsui"],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    deadline = time.monotonic() + max(5.0, float(timeout))
    while time.monotonic() < deadline:
        if _is_steam_running():
            helper = subprocess.run(
                ["pgrep", "-x", "steamwebhelper"],
                capture_output=True,
                text=True,
                check=False,
            )
            if helper.returncode == 0:
                time.sleep(6.0)
                return True
        time.sleep(1.0)
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="零抢鼠标：在独立 Gamescope XWayland 内运行 Limbus Company")
    parser.add_argument("--print-steam-options", action="store_true", help="输出 Steam 启动选项（推荐永久写入 Steam 属性）")
    parser.add_argument("--detect", action="store_true", help="探测当前是否已有隔离显示器中的 Limbus 实例")
    parser.add_argument("--launch", action="store_true", help="通过 gamescope + SteamLinuxRuntime 拉起 Limbus Company")
    parser.add_argument("--game-width", type=int, default=2560)
    parser.add_argument("--game-height", type=int, default=1440)
    parser.add_argument("--output-width", type=int, default=1920)
    parser.add_argument("--output-height", type=int, default=1080)
    parser.add_argument("--backend", default="wayland", choices=("wayland", "headless", "sdl"))
    args = parser.parse_args(argv)

    if args.detect:
        iso = detect_limbus_isolated_display()
        if iso:
            sys.stdout.write(f"已检测到隔离显示器上的 Limbus 实例: DISPLAY={iso}\n")
            return 0
        sys.stdout.write("未检测到运行在独立 DISPLAY 上的 Limbus 实例。\n")
        return 1

    if args.print_steam_options or not args.launch:
        sys.stdout.write(
            format_steam_launch_options(
                game_width=args.game_width,
                game_height=args.game_height,
                output_width=args.output_width,
                output_height=args.output_height,
                backend=args.backend,
            )
            + "\n"
        )
        if not args.launch:
            return 0

    if shutil.which("gamescope") is None:
        sys.stderr.write("错误：未找到 gamescope，无法启动隔离显示器。\n")
        return 2

    if not _ensure_steam_running():
        sys.stderr.write("错误：未检测到宿主 Steam 客户端且自动静默启动超时，请先手动登录 Steam。\n")
        return 2

    paths = _find_steam_paths()
    if paths is None:
        sys.stderr.write("错误：未找到 Proton - Experimental / LimbusCompany.exe / compatdata/1973530。\n")
        return 2

    proton_bin = paths["proton_bin"]
    exe_path = paths["exe_path"]
    compat_dir = paths["compat_dir"]
    steam_root = paths["steam_root"]
    steamapps_dir = paths["steamapps_dir"]
    library_root = steamapps_dir.parent

    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    for im_var in (
        "XMODIFIERS",
        "GTK_IM_MODULE",
        "QT_IM_MODULE",
        "SDL_IM_MODULE",
        "GLFW_IM_MODULE",
        "INPUT_METHOD",
    ):
        env.pop(im_var, None)
    env["SteamAppId"] = LIMBUS_APP_ID
    env["SteamGameId"] = LIMBUS_APP_ID
    env["STEAM_COMPAT_APP_ID"] = LIMBUS_APP_ID
    env["STEAM_COMPAT_CLIENT_INSTALL_PATH"] = str(steam_root)
    env["STEAM_COMPAT_DATA_PATH"] = str(compat_dir)
    env["STEAM_COMPAT_INSTALL_PATH"] = str(exe_path.parent)
    env["STEAM_COMPAT_LIBRARY_PATHS"] = str(steamapps_dir)
    env["SteamClientLaunch"] = "1"
    env["SteamEnv"] = "1"
    env["STEAM_COMPAT_PROTON"] = "1"
    env["STEAM_COMPAT_FLAGS"] = "search-cwd"

    mounts = [str(library_root), str(proton_bin.parent)]
    tool_paths = [str(proton_bin.parent)]
    if "runtime_entry" in paths:
        rt_dir = str(paths["runtime_entry"].parent)
        mounts.append(rt_dir)
        tool_paths.append(rt_dir)
    env["STEAM_COMPAT_MOUNTS"] = ":".join(mounts)
    env["STEAM_COMPAT_TOOL_PATHS"] = ":".join(tool_paths)

    if "media_dir" in paths:
        env["STEAM_COMPAT_MEDIA_PATH"] = str(paths["media_dir"])
    if "shader_dir" in paths and (paths["shader_dir"] / "transcoded_video.foz").is_file():
        env["STEAM_COMPAT_TRANSCODED_MEDIA_PATH"] = str(paths["shader_dir"])
    elif "media_dir" in paths:
        env["STEAM_COMPAT_TRANSCODED_MEDIA_PATH"] = str(paths["media_dir"])
    if "shader_dir" in paths:
        env["STEAM_COMPAT_SHADER_PATH"] = str(paths["shader_dir"])
        env["DXVK_STATE_CACHE_PATH"] = str(paths["shader_dir"] / "DXVK_state_cache")

    gs_args = build_gamescope_launch_args(
        game_width=args.game_width,
        game_height=args.game_height,
        output_width=args.output_width,
        output_height=args.output_height,
        backend=args.backend,
    )
    if "runtime_entry" in paths:
        child_cmd = [
            str(paths["runtime_entry"]),
            "--verb=waitforexitandrun",
            "--",
            str(proton_bin),
            "waitforexitandrun",
            str(exe_path),
        ]
    else:
        child_cmd = ["python3", str(proton_bin), "waitforexitandrun", str(exe_path)]

    cmd = gs_args + ["--"] + child_cmd
    log_path = Path("/tmp/gamescope_limbus.log")
    with log_path.open("w", encoding="utf-8") as log_f:
        subprocess.Popen(
            cmd,
            env=env,
            cwd=str(exe_path.parent),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    sys.stdout.write(f"已后台启动 gamescope 隔离 Limbus 实例（日志 {log_path}）：{' '.join(cmd)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
