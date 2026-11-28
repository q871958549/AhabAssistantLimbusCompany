from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import psutil
import requests

ZEROASSO_VERSION_URL = "https://api.zeroasso.top/v2/resource/get_version"
GITHUB_LATEST_RELEASE_API = (
    "https://api.github.com/repos/LocalizeLimbusCompany/LocalizeLimbusCompany/releases/latest"
)
GITHUB_RELEASE_ZIP_URL = (
    "https://github.com/LocalizeLimbusCompany/LocalizeLimbusCompany/releases/download/{version}/"
    "LimbusLocalize_{version}.zip"
)
GITHUB_RELEASE_7Z_URL = (
    "https://github.com/LocalizeLimbusCompany/LocalizeLimbusCompany/releases/download/{version}/"
    "LimbusLocalize_{version}.7z"
)
GITHUB_FONT_7Z_URL = (
    "https://raw.githubusercontent.com/LocalizeLimbusCompany/LocalizeLimbusCompany/refs/heads/main/Fonts/LLCCN-Font.7z"
)
GITHUB_FONT_TTF_URL = (
    "https://raw.githubusercontent.com/LocalizeLimbusCompany/LocalizeLimbusCompany/refs/heads/main/Fonts/ChineseFont.ttf"
)

LLC_LANG_NAME = "LLC_zh-CN"
PRESERVED_LLC_SUBDIRS = ("Font", "BackupFont")
_FONT_SUFFIXES = (".ttf", ".otf", ".ttc")
DEFAULT_LANG_CONFIG = {
    "lang": LLC_LANG_NAME,
    "titleFont": "",
    "contextFont": "",
    "samplingPointSize": 78,
    "padding": 5,
}
_VDF_PATH_RE = re.compile(r'"path"\s+"([^"]+)"')


@dataclass(frozen=True)
class LLCUpdateCheckResult:
    """零协会汉化包版本检查结果。"""

    game_dir: Path | None
    local_version: int | None
    remote_version: int
    notice: str
    has_update: bool
    download_url: str
    font_installed: bool = True


@dataclass(frozen=True)
class LLCInstallResult:
    """零协会汉化包安装/更新结果。"""

    game_dir: Path
    previous_version: int | None
    installed_version: int
    updated: bool
    game_running: bool
    message: str


def _is_limbus_game_dir(candidate: Path) -> bool:
    return candidate.is_dir() and (candidate / "LimbusCompany_Data").is_dir()


def _parse_library_paths(vdf_path: Path) -> list[Path]:
    if not vdf_path.is_file():
        return []
    try:
        content = vdf_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    libraries: list[Path] = []
    for match in _VDF_PATH_RE.finditer(content):
        raw_path = match.group(1).replace("\\\\", "\\")
        if raw_path:
            libraries.append(Path(raw_path))
    return libraries


def find_limbus_game_dir(
    configured_game_path: str | None = None,
    home: Path | None = None,
) -> Path | None:
    """自动定位《边狱巴士》游戏根目录（包含 LimbusCompany_Data 的目录）。"""
    resolved_home = Path(home) if home is not None else Path.home()
    candidates: list[Path] = []

    if configured_game_path and isinstance(configured_game_path, str):
        cleaned = configured_game_path.strip()
        if cleaned:
            cfg_path = Path(os.path.expanduser(cleaned))
            candidates.append(cfg_path)
            candidates.append(cfg_path.parent)

    vdf_candidates = [
        resolved_home / ".local" / "share" / "Steam" / "steamapps" / "libraryfolders.vdf",
        resolved_home / ".steam" / "steam" / "steamapps" / "libraryfolders.vdf",
        resolved_home
        / ".var"
        / "app"
        / "com.valvesoftware.Steam"
        / ".local"
        / "share"
        / "Steam"
        / "steamapps"
        / "libraryfolders.vdf",
    ]
    if os.name == "nt":
        program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        vdf_candidates.append(Path(program_files_x86) / "Steam" / "steamapps" / "libraryfolders.vdf")

    for vdf_path in vdf_candidates:
        for lib_root in _parse_library_paths(vdf_path):
            candidates.append(lib_root / "steamapps" / "common" / "Limbus Company")

    candidates.extend(
        [
            resolved_home / ".local" / "share" / "Steam" / "steamapps" / "common" / "Limbus Company",
            resolved_home / ".steam" / "steam" / "steamapps" / "common" / "Limbus Company",
            resolved_home / "Games" / "SteamLibrary" / "steamapps" / "common" / "Limbus Company",
        ]
    )

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if _is_limbus_game_dir(cand):
            return cand
    return None


def _parse_version_int(raw_value: object) -> int | None:
    if isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, int):
        return raw_value if raw_value > 0 else None
    if isinstance(raw_value, str):
        digits = raw_value.strip().lstrip("vV")
        if digits.isdigit():
            val = int(digits)
            return val if val > 0 else None
    return None


def _has_font_files(font_dir: Path) -> bool:
    if not font_dir.is_dir():
        return False
    return any(
        path.is_file() and path.suffix.lower() in _FONT_SUFFIXES and path.stat().st_size > 0
        for path in font_dir.rglob("*")
    )


def has_llc_font(game_dir: Path) -> bool:
    """检查 LLC_zh-CN/Font 下是否存在有效字体文件。"""
    font_root = Path(game_dir) / "LimbusCompany_Data" / "Lang" / LLC_LANG_NAME / "Font"
    return _has_font_files(font_root)


def read_local_llc_version(game_dir: Path) -> int | None:
    """读取游戏目录下当前已安装的 LLC_zh-CN 汉化版本号。"""
    version_file = Path(game_dir) / "LimbusCompany_Data" / "Lang" / LLC_LANG_NAME / "Info" / "version.json"
    if not version_file.is_file():
        return None
    try:
        data = json.loads(version_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return _parse_version_int(data.get("version"))


def _pick_release_download_url(assets: object, version: int) -> str:
    zip_url = ""
    sevenz_url = ""
    if isinstance(assets, list):
        for asset in assets:
            if not isinstance(asset, dict):
                continue
            name = str(asset.get("name") or "").lower()
            url = str(asset.get("browser_download_url") or "")
            if not url:
                continue
            if name.endswith(".zip") and not zip_url:
                zip_url = url
            elif name.endswith(".7z") and not sevenz_url:
                sevenz_url = url
    return zip_url or sevenz_url or GITHUB_RELEASE_ZIP_URL.format(version=version)


def fetch_remote_llc_version(timeout: float = 15.0) -> tuple[int, str, str]:
    """查询零协会最新汉化版本，返回 (version, notice, download_url)。"""
    errors: list[str] = []

    try:
        resp = requests.get(
            ZEROASSO_VERSION_URL,
            headers={"User-Agent": "AALC-LLC-Updater"},
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        version = _parse_version_int(payload.get("version") if isinstance(payload, dict) else None)
        if version is None:
            raise ValueError(f"无效的版本响应: {payload!r}")
        notice = str(payload.get("notice") or "")
        return version, notice, GITHUB_RELEASE_ZIP_URL.format(version=version)
    except Exception as exc:
        errors.append(f"zeroasso.top: {exc}")

    try:
        resp = requests.get(
            GITHUB_LATEST_RELEASE_API,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "AALC-LLC-Updater",
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        payload = resp.json()
        version = _parse_version_int(payload.get("tag_name") if isinstance(payload, dict) else None)
        if version is None:
            raise ValueError(f"无效的 GitHub Release 标签: {payload!r}")
        download_url = _pick_release_download_url(payload.get("assets"), version)
        return version, "", download_url
    except Exception as exc:
        errors.append(f"GitHub Releases: {exc}")

    raise RuntimeError("无法获取零协会最新汉化版本：" + "; ".join(errors))


def check_llc_update(
    game_dir: Path | None = None,
    configured_game_path: str | None = None,
    timeout: float = 15.0,
) -> LLCUpdateCheckResult:
    """对比本地已安装版本与零协会线上最新版本。"""
    resolved_dir = (
        Path(game_dir)
        if game_dir is not None and _is_limbus_game_dir(Path(game_dir))
        else find_limbus_game_dir(configured_game_path=configured_game_path)
    )
    local_version = read_local_llc_version(resolved_dir) if resolved_dir is not None else None
    font_installed = has_llc_font(resolved_dir) if resolved_dir is not None else False
    remote_version, notice, download_url = fetch_remote_llc_version(timeout=timeout)
    has_update = local_version is None or remote_version > local_version
    return LLCUpdateCheckResult(
        game_dir=resolved_dir,
        local_version=local_version,
        remote_version=remote_version,
        notice=notice,
        has_update=has_update,
        download_url=download_url,
        font_installed=font_installed,
    )


def is_limbus_company_running() -> bool:
    """检测当前《边狱巴士》游戏进程是否正在运行。"""
    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").casefold()
            if "limbuscompany" in name:
                return True
            cmdline = proc.info.get("cmdline") or []
            joined = " ".join(str(part) for part in cmdline).casefold()
            if "limbuscompany.exe" in joined:
                return True
        except psutil.Error:
            continue
    return False


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    resolved_dest = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            member_path = Path(info.filename)
            if member_path.is_absolute():
                raise ValueError(f"检测到不安全的绝对压缩路径: {info.filename}")
            target_path = (resolved_dest / member_path).resolve()
            if target_path != resolved_dest and resolved_dest not in target_path.parents:
                raise ValueError(f"检测到路径穿越压缩项: {info.filename}")
        zf.extractall(resolved_dest)


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    suffix = archive_path.suffix.lower()
    if suffix == ".zip":
        _safe_extract_zip(archive_path, dest_dir)
        return

    if suffix == ".7z":
        bsdtar_bin = shutil.which("bsdtar")
        if bsdtar_bin:
            proc = subprocess.run(
                [bsdtar_bin, "-xf", str(archive_path), "-C", str(dest_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"解压 7z 失败: {proc.stderr.strip() or proc.stdout.strip()}")
            return
        sevenz_bin = shutil.which("7z") or shutil.which("7zz")
        if sevenz_bin:
            proc = subprocess.run(
                [sevenz_bin, "x", "-y", f"-o{dest_dir}", str(archive_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"解压 7z 失败: {proc.stderr.strip() or proc.stdout.strip()}")
            return
        raise RuntimeError("解压 .7z 需要系统安装 bsdtar 或 7z")

    raise RuntimeError(f"不支持的汉化压缩包格式: {archive_path.name}")


def _locate_extracted_lang_dir(staging_dir: Path) -> Path:
    candidates = [
        staging_dir / "LimbusCompany_Data" / "Lang" / LLC_LANG_NAME,
        staging_dir / LLC_LANG_NAME,
    ]
    for lang_dir in candidates:
        version_file = lang_dir / "Info" / "version.json"
        if version_file.is_file():
            try:
                data = json.loads(version_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"汉化包版本清单损坏: {exc}") from exc
            if _parse_version_int(data.get("version") if isinstance(data, dict) else None) is not None:
                return lang_dir
    raise RuntimeError("解压后的汉化包中未找到有效的 LLC_zh-CN/Info/version.json")


def _download_archive(
    url: str,
    dest_path: Path,
    timeout: float,
    progress_cb: Callable[[str, int | None], None] | None,
    stage: str = "downloading",
) -> None:
    with requests.get(url, headers={"User-Agent": "AALC-LLC-Updater"}, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        total_raw = resp.headers.get("Content-Length")
        total_bytes = int(total_raw) if total_raw and total_raw.isdigit() else 0
        downloaded = 0
        last_pct = -1
        if progress_cb is not None:
            progress_cb(stage, 0 if total_bytes > 0 else None)
        with dest_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                handle.write(chunk)
                downloaded += len(chunk)
                if progress_cb is not None and total_bytes > 0:
                    pct = min(100, int(downloaded * 100 / total_bytes))
                    if pct != last_pct:
                        last_pct = pct
                        progress_cb(stage, pct)


def _ensure_lang_config(lang_root: Path) -> None:
    config_path = lang_root / "config.json"
    if not config_path.exists():
        config_path.write_text(
            json.dumps(DEFAULT_LANG_CONFIG, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(data, dict) and not str(data.get("lang") or "").strip():
        data["lang"] = LLC_LANG_NAME
        config_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _locate_extracted_font_dir(staging_dir: Path) -> Path:
    candidates = [
        staging_dir / "LimbusCompany_Data" / "Lang" / LLC_LANG_NAME / "Font",
        staging_dir / LLC_LANG_NAME / "Font",
        staging_dir / "Font",
    ]
    for font_dir in candidates:
        if _has_font_files(font_dir):
            return font_dir
    raise RuntimeError("解压后的字体包中未找到有效字体文件")


def _install_llc_font(
    game_dir: Path,
    timeout: float = 60.0,
    progress_cb: Callable[[str, int | None], None] | None = None,
) -> None:
    """下载并安装零协会汉化所需中文字体包（优先 .7z，失败或缺少解压工具时回退 .ttf）。"""
    lang_root = Path(game_dir) / "LimbusCompany_Data" / "Lang"
    llc_dir = lang_root / LLC_LANG_NAME
    llc_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".llc_font_", dir=lang_root))

    try:
        installed_from_7z = False
        has_7z_tool = bool(shutil.which("bsdtar") or shutil.which("7z") or shutil.which("7zz"))
        if has_7z_tool:
            archive_path = tmp_dir / "LLCCN-Font.7z"
            staging_dir = tmp_dir / "extracted"
            staging_dir.mkdir(parents=True, exist_ok=True)
            try:
                _download_archive(
                    GITHUB_FONT_7Z_URL,
                    archive_path,
                    timeout=timeout,
                    progress_cb=progress_cb,
                    stage="downloading_font",
                )
                _extract_archive(archive_path, staging_dir)
                new_font_dir = _locate_extracted_font_dir(staging_dir)
                (new_font_dir / "Title").mkdir(parents=True, exist_ok=True)
                (new_font_dir / "Context").mkdir(parents=True, exist_ok=True)
                target_font_dir = llc_dir / "Font"
                if target_font_dir.exists():
                    shutil.rmtree(target_font_dir, ignore_errors=True)
                shutil.move(str(new_font_dir), str(target_font_dir))
                installed_from_7z = True
            except Exception:
                installed_from_7z = False

        if not installed_from_7z:
            ttf_tmp = tmp_dir / "ChineseFont.ttf"
            _download_archive(
                GITHUB_FONT_TTF_URL,
                ttf_tmp,
                timeout=timeout,
                progress_cb=progress_cb,
                stage="downloading_font",
            )
            if not ttf_tmp.is_file() or ttf_tmp.stat().st_size <= 0:
                raise RuntimeError("下载的 ChineseFont.ttf 无效")
            context_dir = llc_dir / "Font" / "Context"
            title_dir = llc_dir / "Font" / "Title"
            context_dir.mkdir(parents=True, exist_ok=True)
            title_dir.mkdir(parents=True, exist_ok=True)
            dest_ttf = context_dir / "ChineseFont.ttf"
            tmp_dest = context_dir / f".ChineseFont.ttf.tmp.{uuid.uuid4().hex}"
            shutil.move(str(ttf_tmp), str(tmp_dest))
            tmp_dest.replace(dest_ttf)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not has_llc_font(game_dir):
        raise RuntimeError("零协会中文字体包安装后校验失败")


def _atomic_replace_lang_dir(lang_root: Path, new_lang_dir: Path) -> None:
    target = lang_root / LLC_LANG_NAME
    if target.is_dir():
        # 汉化文本包不含字体文件；替换目录前必须先迁移保留现有的 Font / BackupFont
        for subdir_name in PRESERVED_LLC_SUBDIRS:
            existing_sub = target / subdir_name
            dest_sub = new_lang_dir / subdir_name
            if existing_sub.is_dir() and not dest_sub.exists():
                shutil.copytree(existing_sub, dest_sub)

    backup = lang_root / f".{LLC_LANG_NAME}.bak.{uuid.uuid4().hex}"
    had_existing = target.exists()
    if had_existing:
        target.rename(backup)
    try:
        shutil.move(str(new_lang_dir), str(target))
    except BaseException:
        if had_existing and backup.exists() and not target.exists():
            backup.rename(target)
        raise
    if had_existing and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)

    _ensure_lang_config(lang_root)


def install_llc_update(
    game_dir: Path | None = None,
    configured_game_path: str | None = None,
    force: bool = False,
    timeout: float = 60.0,
    progress_cb: Callable[[str, int | None], None] | None = None,
) -> LLCInstallResult:
    """下载并干净替换安装最新零协会汉化语言包，保留现有 Font 字体与 Lang/config.json。"""
    if progress_cb is not None:
        progress_cb("checking", None)

    check = check_llc_update(
        game_dir=game_dir,
        configured_game_path=configured_game_path,
        timeout=min(timeout, 20.0),
    )
    if check.game_dir is None:
        raise FileNotFoundError("未找到《边狱巴士》安装目录（请检查 Steam 库或设置中的游戏路径）")

    lang_root = check.game_dir / "LimbusCompany_Data" / "Lang"
    lang_root.mkdir(parents=True, exist_ok=True)
    game_running = is_limbus_company_running()
    font_missing = not has_llc_font(check.game_dir)

    if not check.has_update and not force and not font_missing:
        return LLCInstallResult(
            game_dir=check.game_dir,
            previous_version=check.local_version,
            installed_version=check.remote_version,
            updated=False,
            game_running=game_running,
            message=f"当前汉化包已是最新版本 ({check.remote_version})，无需更新",
        )

    suffix = "（检测到游戏正在运行，重启游戏后生效）" if game_running else ""
    if not check.has_update and not force and font_missing:
        _install_llc_font(check.game_dir, timeout=timeout, progress_cb=progress_cb)
        _ensure_lang_config(lang_root)
        installed_version = check.local_version or check.remote_version
        return LLCInstallResult(
            game_dir=check.game_dir,
            previous_version=check.local_version,
            installed_version=installed_version,
            updated=True,
            game_running=game_running,
            message=f"已自动补全零协会中文字体包（当前汉化版本 {installed_version}）{suffix}",
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix=".llc_update_", dir=lang_root))

    try:
        filename = Path(check.download_url.split("?")[0]).name or f"LimbusLocalize_{check.remote_version}.zip"
        archive_path = tmp_dir / filename
        staging_dir = tmp_dir / "extracted"
        staging_dir.mkdir(parents=True, exist_ok=True)

        _download_archive(check.download_url, archive_path, timeout=timeout, progress_cb=progress_cb)

        if progress_cb is not None:
            progress_cb("extracting", None)
        _extract_archive(archive_path, staging_dir)
        new_lang_dir = _locate_extracted_lang_dir(staging_dir)

        if progress_cb is not None:
            progress_cb("installing", None)
        _atomic_replace_lang_dir(lang_root, new_lang_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    repaired_font = False
    if not has_llc_font(check.game_dir):
        _install_llc_font(check.game_dir, timeout=timeout, progress_cb=progress_cb)
        repaired_font = True

    installed_version = read_local_llc_version(check.game_dir) or check.remote_version
    prev_label = str(check.local_version) if check.local_version is not None else "未安装"
    font_note = "（已同步补全中文字体包）" if repaired_font else ""
    msg = f"零协会汉化包已更新：{prev_label} → {installed_version}{font_note}{suffix}"
    return LLCInstallResult(
        game_dir=check.game_dir,
        previous_version=check.local_version,
        installed_version=installed_version,
        updated=True,
        game_running=game_running,
        message=msg,
    )


def _write_cli(text: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    stream.write(f"{text}\n")
    stream.flush()


def _print_cli_progress(stage: str, pct: int | None) -> None:
    if stage == "checking":
        _write_cli("正在检查零协会最新汉化版本...")
    elif stage == "downloading":
        if pct in (0, 25, 50, 75, 100):
            _write_cli(f"正在下载汉化包: {pct}%")
    elif stage == "downloading_font":
        if pct in (0, 25, 50, 75, 100):
            _write_cli(f"正在下载中文字体包: {pct}%")
        elif pct is None:
            _write_cli("正在下载中文字体包...")
    elif stage == "extracting":
        _write_cli("正在解压汉化包...")
    elif stage == "installing":
        _write_cli("正在干净替换 LLC_zh-CN 语言包（保留 Font 字体与 config.json）...")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="零协会《边狱巴士》汉化包检查与一键更新工具")
    parser.add_argument("--check", action="store_true", help="仅对比本地与线上最新版本号，不执行下载安装")
    parser.add_argument("--force", action="store_true", help="即使本地已是最新版也强制重新下载覆盖")
    parser.add_argument("--game-dir", default=None, help="手动指定《边狱巴士》游戏根目录")
    args = parser.parse_args(argv)

    try:
        if args.check:
            result = check_llc_update(game_dir=Path(args.game_dir) if args.game_dir else None)
            _write_cli(f"游戏目录: {result.game_dir or '未检测到'}")
            _write_cli(f"本地版本: {result.local_version if result.local_version is not None else '未安装'}")
            _write_cli(f"线上最新: {result.remote_version}")
            font_state = "已安装" if result.font_installed else "缺失（可执行 update-llc 自动补全）"
            _write_cli(f"中文字体: {font_state}")
            if result.notice:
                _write_cli(f"公告备注: {result.notice}")
            if result.has_update:
                status_text = "发现新版本，可执行 `update-llc` 一键更新"
            elif not result.font_installed:
                status_text = "文本已是最新，但缺失中文字体包，可执行 `update-llc` 自动补全"
            else:
                status_text = "已是最新版本"
            _write_cli(f"状态结果: {status_text}")
            return 0

        result = install_llc_update(
            game_dir=Path(args.game_dir) if args.game_dir else None,
            force=args.force,
            progress_cb=_print_cli_progress,
        )
        _write_cli(f"游戏目录: {result.game_dir}")
        _write_cli(result.message)
        return 0
    except Exception as exc:
        _write_cli(f"操作失败: {exc}", err=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
