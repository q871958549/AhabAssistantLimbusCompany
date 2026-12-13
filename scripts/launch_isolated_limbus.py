"""在独立 Gamescope XWayland 显示器内启动 Limbus Company（消除脚本抢鼠标与视频花屏）。"""

from __future__ import annotations

import argparse
import os
import re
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
from scripts.ops import game_runtime  # noqa: E402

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


def parse_appmanifest(acf_path: Path) -> dict[str, str]:
    """解析 Steam appmanifest_*.acf 中的键值对。"""
    try:
        txt = acf_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    return dict(re.findall(r'"([^"]+)"\s+"([^"]*)"', txt))


def is_appmanifest_update_pending(manifest: dict[str, str]) -> bool:
    """判断 Steam manifest 是否显示存在待安装/未完成的客户端更新。"""
    flags = str(manifest.get("StateFlags", "")).strip()
    if flags and flags != "4":
        return True
    # Steam 在更新完成后会把 TargetBuildID 回写为 "0" 占位值；此时下载字节
    # 已对齐且 buildid 非 0，说明更新已完成，不应误判为待更新。
    target_build = str(manifest.get("TargetBuildID", "")).strip()
    cur_build = str(manifest.get("buildid", "")).strip()
    if not target_build or target_build == "0":
        return False
    return bool(cur_build and target_build != cur_build)


def clear_scheduled_auto_update(acf_path: Path) -> bool:
    """清除延迟更新时间戳并设为高优先级立即更新，必要时备份原 manifest。"""
    orig = acf_path.read_text(encoding="utf-8")
    new_txt, _ = re.subn(r'("ScheduledAutoUpdate"\s+")[0-9]+(")', r'"ScheduledAutoUpdate"\t\t"0"', orig)
    new_txt, _ = re.subn(r'("AutoUpdateBehavior"\s+")[0-9]+(")', r'"AutoUpdateBehavior"\t\t"2"', new_txt)
    if new_txt == orig:
        return False
    shutil.copy2(acf_path, acf_path.with_suffix(".acf.bak"))
    acf_path.write_text(new_txt, encoding="utf-8")
    return True


def _shutdown_steam_gracefully(timeout: float = 30.0) -> bool:
    """发送 `steam -shutdown` 优雅关闭宿主 Steam（严禁使用 SIGKILL）。"""
    steam_bin = shutil.which("steam")
    if steam_bin is None:
        return False
    try:
        subprocess.run(
            [steam_bin, "-shutdown"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    deadline = time.monotonic() + max(5.0, float(timeout))
    while time.monotonic() < deadline:
        pg = subprocess.run(["pgrep", "-f", "steamrt64/steam"], capture_output=True, text=True, check=False)
        if not _is_steam_running() and pg.returncode != 0:
            return True
        time.sleep(1.0)
    return False


def ensure_steam_app_updated(
    steamapps_dir: Path,
    app_id: str = LIMBUS_APP_ID,
    timeout: float = 300.0,
) -> bool:
    """在启动隔离游戏前门控：若检测到待更新，清除调度延迟、重启 Steam 并等待更新完成。"""
    acf_path = steamapps_dir / f"appmanifest_{app_id}.acf"
    if not acf_path.is_file():
        return True
    manifest = parse_appmanifest(acf_path)
    if not is_appmanifest_update_pending(manifest):
        return True

    limbus_running = subprocess.run(
        ["pgrep", "-f", "LimbusCompany.exe"],
        capture_output=True,
        text=True,
        check=False,
    )
    if limbus_running.returncode == 0:
        sys.stderr.write("警告：检测到 LimbusCompany.exe 仍在运行且存在待更新，拒绝在锁定状态下更新。\n")
        return False

    if manifest.get("ScheduledAutoUpdate", "0") != "0" or manifest.get("AutoUpdateBehavior", "0") != "2":
        sys.stdout.write("检测到 Steam 延迟自动更新，正在优雅重启 Steam 以强制立即更新...\n")
        if not _shutdown_steam_gracefully(timeout=30.0):
            sys.stderr.write("错误：宿主 Steam 在 30s 内未优雅退出。\n")
            return False
        clear_scheduled_auto_update(acf_path)
        if not _ensure_steam_running():
            sys.stderr.write("错误：重启宿主 Steam 超时。\n")
            return False
        time.sleep(5.0)

    t0 = time.monotonic()
    zero_start = t0
    deadline = t0 + max(10.0, float(timeout))
    while time.monotonic() < deadline:
        cur = parse_appmanifest(acf_path)
        if not is_appmanifest_update_pending(cur):
            time.sleep(2.0)
            if not is_appmanifest_update_pending(parse_appmanifest(acf_path)):
                return True
        if cur.get("BytesDownloaded", "") not in ("", "0") or cur.get("StateFlags", "") != "6":
            zero_start = time.monotonic()
        if cur.get("StateFlags", "") == "6" and cur.get("BytesDownloaded", "") in ("", "0"):
            if time.monotonic() - zero_start >= 60.0:
                sys.stderr.write(f"错误：Steam 更新 {app_id} 在 StateFlags=6 且未开始下载状态停滞超过 60s。\n")
                return False
        time.sleep(4.0)
    sys.stderr.write(f"错误：等待 Steam 更新 {app_id} 超时 ({timeout:.0f}s)。\n")
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="零抢鼠标：在独立 Gamescope XWayland 内运行 Limbus Company")
    parser.add_argument("--print-steam-options", action="store_true", help="输出 Steam 启动选项（推荐永久写入 Steam 属性）")
    parser.add_argument("--detect", action="store_true", help="探测当前是否已有隔离显示器中的 Limbus 实例")
    parser.add_argument("--launch", action="store_true", help="通过 gamescope + SteamLinuxRuntime 拉起 Limbus Company")
    parser.add_argument("--skip-update-check", action="store_true", help="跳过启动前 Steam manifest 更新门控")
    parser.add_argument("--renderer", choices=("d3d11", "default"), default=os.getenv("AALC_RENDERER", "d3d11"))
    parser.add_argument("--update-only", "--ensure-updated", action="store_true", help="仅检查并等待 Steam 更新完成，不启动游戏")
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

    if args.update_only:
        paths = _find_steam_paths()
        if paths is None:
            sys.stderr.write("错误：未找到 Proton - Experimental / LimbusCompany.exe / compatdata/1973530。\n")
            return 2
        return 0 if ensure_steam_app_updated(paths["steamapps_dir"]) else 3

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

    from scripts.ops.watchdog_mirror import scan_procs

    if scan_procs()[1]:
        sys.stderr.write("已有游戏进程，拒绝重复启动。\n")
        return os.EX_TEMPFAIL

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

    if not args.skip_update_check and not ensure_steam_app_updated(paths["steamapps_dir"]):
        sys.stderr.write("错误：Steam 客户端更新未完成或已停滞，拒绝启动旧版本游戏。\n")
        return 3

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
    try:
        proc = game_runtime.launch(cmd, env, exe_path.parent, compat_dir, args.renderer)
    except BlockingIOError:
        sys.stderr.write("另一启动程序正在运行，保留现有实例。\n")
        return os.EX_TEMPFAIL
    sys.stdout.write(f"已后台启动 gamescope pid={proc.pid} renderer={args.renderer} 记录位置 {game_runtime.STATE}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
