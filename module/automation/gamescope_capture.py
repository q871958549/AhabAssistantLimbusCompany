from __future__ import annotations

import json
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid as uuid_lib
from pathlib import Path

from PIL import Image


def find_gamescope_pipewire_node_id() -> int | None:
    """查询 PipeWire 中 `gamescope` 视频源节点 ID（兼容保留）。"""
    if shutil.which("pw-dump") is None:
        return None
    proc = subprocess.run(
        ["pw-dump"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        items = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None

    for item in items:
        props = item.get("info", {}).get("props", {})
        node_name = str(props.get("node.name", "")).lower()
        media_class = str(props.get("media.class", ""))
        if "gamescope" in node_name and "Video/Source" in media_class:
            node_id = item.get("id")
            if isinstance(node_id, int):
                return node_id
    return None


def _run_kwin_script(js_source: str, tag_prefix: str = "") -> list[str]:
    """通过 KWin Scripting 加载并执行临时 JS，返回 journald 中匹配 tag 的输出行。"""
    if shutil.which("gdbus") is None:
        raise RuntimeError("未找到 gdbus，无法调用 org.kde.KWin /Scripting")

    script_name = f"aalc_kwin_{uuid_lib.uuid4().hex[:10]}"
    fd, tmp_path = tempfile.mkstemp(prefix=f"{script_name}_", suffix=".js")
    script_id: str | None = None
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(js_source)

        load_proc = subprocess.run(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.kde.KWin",
                "--object-path",
                "/Scripting",
                "--method",
                "org.kde.kwin.Scripting.loadScript",
                tmp_path,
                script_name,
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if load_proc.returncode != 0:
            raise RuntimeError(f"KWin loadScript 失败: {load_proc.stderr.strip()}")
        m = re.search(r"\((\d+),", load_proc.stdout.strip())
        if not m:
            raise RuntimeError(f"无法解析 KWin script id: {load_proc.stdout.strip()!r}")
        script_id = m.group(1)

        script_path = f"/Scripting/Script{script_id}"
        run_proc = subprocess.run(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.kde.KWin",
                "--object-path",
                script_path,
                "--method",
                "org.kde.kwin.Script.run",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if run_proc.returncode != 0:
            raise RuntimeError(f"KWin Script.run 失败: {run_proc.stderr.strip()}")

        subprocess.run(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.kde.KWin",
                "--object-path",
                script_path,
                "--method",
                "org.kde.kwin.Script.stop",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )

        if not tag_prefix or shutil.which("journalctl") is None:
            return []

        j_proc = subprocess.run(
            ["journalctl", "--user", "-n", "120", "--no-pager"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if j_proc.returncode != 0:
            return []
        lines: list[str] = []
        for line in j_proc.stdout.splitlines():
            idx = line.find(tag_prefix)
            if idx != -1:
                lines.append(line[idx + len(tag_prefix) :])
        return lines
    finally:
        if script_id is not None:
            subprocess.run(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    "org.kde.KWin",
                    "--object-path",
                    "/Scripting",
                    "--method",
                    "org.kde.kwin.Scripting.unloadScript",
                    script_name,
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
        Path(tmp_path).unlink(missing_ok=True)


def find_kwin_window_info(
    title_keywords: tuple[str, ...] = ("limbuscompany", "gamescope"),
    *, owner_pid: int | None = None,
) -> tuple[str, int, int] | None:
    """查询 KDE KWin 中的目标窗口 `(uuid, client_w, client_h)`，自动排除 `aalc` 自身窗口。"""
    if owner_pid is not None and (type(owner_pid) is not int or owner_pid <= 0):
        return None
    # A larger unrelated Gamescope client must never outrank the isolated player.
    isolated = bool(os.environ.get("AALC_ISOLATED_DISPLAY")) and title_keywords == ("limbuscompany", "gamescope")
    strict = isolated or owner_pid is not None
    only_owner = "" if owner_pid is None else f"  if (w.pid !== {owner_pid}) continue;\n"
    tag = f"AALC_KWIN_{uuid_lib.uuid4().hex[:8]}:"
    js_source = (
        "const wins = workspace.windowList();\n"
        "for (let i = 0; i < wins.length; i++) {\n"
        "  const w = wins[i];\n"
        f"{only_owner}"
        f'  print("{tag}" + JSON.stringify({{\n'
        '    pid: w.pid,\n'
        '    uuid: String(w.internalId || ""),\n'
        '    caption: String(w.caption || ""),\n'
        '    resourceClass: String(w.resourceClass || ""),\n'
        "    w: Math.round(w.clientGeometry ? w.clientGeometry.width : 0),\n"
        "    h: Math.round(w.clientGeometry ? w.clientGeometry.height : 0),\n"
        "  }));\n"
        "}\n"
    )
    payload_lines = _run_kwin_script(js_source, tag_prefix=tag)
    keywords = tuple(k.lower() for k in title_keywords if k)
    candidates: list[tuple[int, str, int, int]] = []
    for raw_json in payload_lines:
        try:
            item = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        win_uuid = str(item.get("uuid", "")).strip()
        res_class = str(item.get("resourceClass", "")).lower()
        caption = str(item.get("caption", "")).lower()
        w = int(item.get("w", 0) or 0)
        h = int(item.get("h", 0) or 0)
        if not win_uuid or w <= 0 or h <= 0:
            continue
        if strict:
            if ((owner_pid is not None and item.get("pid") != owner_pid) or res_class != "gamescope"
                    or caption not in ("limbuscompany", "limbus company")):
                continue
            candidates.append((0, win_uuid, w, h))
            continue
        if res_class == "aalc":
            continue
        if keywords and not any(kw in res_class or kw in caption for kw in keywords):
            continue
        priority = 2 if ("limbuscompany" in caption or "limbuscompany" in res_class) else 1
        candidates.append((priority * (w * h), win_uuid, w, h))

    if not candidates or (strict and len(candidates) != 1):
        return None
    candidates.sort(key=lambda entry: entry[0], reverse=True)
    _, best_uuid, best_w, best_h = candidates[0]
    return best_uuid, best_w, best_h


def set_kwin_window_keep_below(win_uuid: str) -> bool:
    """将指定 KWin 窗口置底（keepBelow=true），防止独立画面遮挡用户桌面工作。"""
    if not win_uuid:
        return False
    target_literal = json.dumps(win_uuid)
    tag = f"AALC_KEEPBELOW_{uuid_lib.uuid4().hex[:8]}:"
    js_source = (
        "const wins = workspace.windowList();\n"
        "for (let i = 0; i < wins.length; i++) {\n"
        "  const w = wins[i];\n"
        f"  if (String(w.internalId || '') === {target_literal}) {{\n"
        "    w.keepBelow = true;\n"
        f'    print("{tag}ok");\n'
        "  }\n"
        "}\n"
    )
    lines = _run_kwin_script(js_source, tag_prefix=tag)
    return "ok" in lines


def _capture_kwin_window_bgrx(win_uuid: str, timeout: float = 2.0) -> bytes:
    """通过 `org.kde.KWin.ScreenShot2.CaptureWindow` 管道读取单帧 BGRX 原始像素。"""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtDBus import QDBusConnection, QDBusMessage, QDBusUnixFileDescriptor

    _app = QCoreApplication.instance() or QCoreApplication([])
    r_fd, w_fd = os.pipe()
    try:
        ufd = QDBusUnixFileDescriptor(w_fd)
        os.close(w_fd)
        w_fd = -1

        msg = QDBusMessage.createMethodCall(
            "org.kde.KWin",
            "/org/kde/KWin/ScreenShot2",
            "org.kde.KWin.ScreenShot2",
            "CaptureWindow",
        )
        msg << win_uuid << {
            "include-decoration": False,
            "include-cursor": False,
            "native-resolution": False,
        } << ufd

        reply = QDBusConnection.sessionBus().call(msg)
        # 必须立刻释放 ufd/msg 持有的写端副本，否则 r_fd EOF 会永久阻塞。
        del ufd, msg

        if reply.type() == QDBusMessage.MessageType.ErrorMessage:
            raise RuntimeError(f"KWin ScreenShot2.CaptureWindow 失败: {reply.errorMessage()}")

        chunks: list[bytes] = []
        deadline = time.monotonic() + max(0.2, float(timeout))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            readable, _, _ = select.select([r_fd], [], [], min(0.5, remaining))
            if not readable:
                continue
            chunk = os.read(r_fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def _kwin_format_to_pil_raw_mode(fmt_id: int | None) -> tuple[str, int]:
    """将 Qt `QImage::Format` 枚举映射为 PIL `frombytes` raw mode 及每像素字节数。"""
    if fmt_id in (4, 5, 6):  # Format_RGB32 / ARGB32 / ARGB32_Premultiplied
        return ("BGRX" if sys.byteorder == "little" else "XRGB", 4)
    if fmt_id in (16, 17, 18):  # Format_RGBX8888 / RGBA8888 / RGBA8888_Premultiplied
        return ("RGBX", 4)
    if fmt_id == 13:  # Format_RGB888
        return ("RGB", 3)
    if fmt_id == 29:  # Format_BGR888
        return ("BGR", 3)
    return ("BGRX", 4)


def _probe_kwin_capture_meta(win_uuid: str) -> dict[str, int]:
    """查询一次 KWin `ScreenShot2.CaptureWindow` 返回的格式/尺寸/步长元数据，失败时返回空字典。"""
    if not win_uuid or shutil.which("gdbus") is None:
        return {}
    try:
        with open(os.devnull, "wb") as dn:
            fd = dn.fileno()
            proc = subprocess.run(
                [
                    "gdbus",
                    "call",
                    "--session",
                    "--dest",
                    "org.kde.KWin",
                    "--object-path",
                    "/org/kde/KWin/ScreenShot2",
                    "--method",
                    "org.kde.KWin.ScreenShot2.CaptureWindow",
                    win_uuid,
                    "{'include-decoration': <false>, 'include-cursor': <false>, 'native-resolution': <false>}",
                    str(fd),
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
                pass_fds=(fd,),
            )
        if proc.returncode != 0 or not proc.stdout:
            return {}
        meta: dict[str, int] = {}
        for key, val in re.findall(r"'(format|width|height|stride)':\s*<uint32\s+(\d+)>", proc.stdout):
            meta[key] = int(val)
        return meta
    except Exception:
        return {}


class KWinWindowCapture:
    """通过 KDE KWin `ScreenShot2.CaptureWindow` 零权限后台抓取独立 gamescope 窗口画面。"""

    def __init__(
        self,
        title_keywords: tuple[str, ...] = ("limbuscompany", "gamescope"),
        cache_ttl: float = 10.0,
        *, owner_pid: int | None = None,
    ) -> None:
        self.owner_pid = owner_pid
        self.title_keywords = title_keywords
        self.cache_ttl = cache_ttl
        self._lock = threading.Lock()
        self._cached_info: tuple[str, int, int] | None = None
        self._cached_at: float = 0.0
        self._cached_meta_key: tuple[str, int, int] | None = None
        self._cached_meta: dict[str, int] = {}

    def _get_window_info(self, force_refresh: bool = False) -> tuple[str, int, int]:
        now = time.monotonic()
        if (
            not force_refresh
            and self._cached_info is not None
            and (now - self._cached_at) < self.cache_ttl
        ):
            return self._cached_info
        info = find_kwin_window_info(self.title_keywords, owner_pid=self.owner_pid)
        if info is None:
            raise RuntimeError(f"未在 KWin 中找到匹配窗口: {self.title_keywords}")
        self._cached_info = info
        self._cached_at = now
        return info

    def _get_capture_meta(self, info: tuple[str, int, int], *, force_refresh: bool = False) -> dict[str, int]:
        if force_refresh or self._cached_meta_key != info:
            self._cached_meta = _probe_kwin_capture_meta(info[0])
            self._cached_meta_key = info
        return self._cached_meta

    def capture(
        self,
        width: int = 2560,
        height: int = 1440,
        timeout: float = 2.0,
    ) -> Image.Image:
        with self._lock:
            win_uuid, cw, ch = self._get_window_info(force_refresh=False)
            meta = self._get_capture_meta((win_uuid, cw, ch), force_refresh=False)
            raw_mode, bpp = _kwin_format_to_pil_raw_mode(meta.get("format"))
            mw = int(meta.get("width") or cw)
            mh = int(meta.get("height") or ch)
            stride = int(meta.get("stride") or (mw * bpp))

            raw = _capture_kwin_window_bgrx(win_uuid, timeout=timeout)
            expected_meta = stride * mh
            expected_win = cw * ch * bpp
            if len(raw) not in (expected_meta, expected_win):
                win_uuid, cw, ch = self._get_window_info(force_refresh=True)
                meta = self._get_capture_meta((win_uuid, cw, ch), force_refresh=True)
                raw_mode, bpp = _kwin_format_to_pil_raw_mode(meta.get("format"))
                mw = int(meta.get("width") or cw)
                mh = int(meta.get("height") or ch)
                stride = int(meta.get("stride") or (mw * bpp))
                raw = _capture_kwin_window_bgrx(win_uuid, timeout=timeout)
                expected_meta = stride * mh
                expected_win = cw * ch * bpp
                if len(raw) not in (expected_meta, expected_win):
                    raise RuntimeError(
                        f"KWin CaptureWindow 字节长度异常: got={len(raw)}, expected={expected_meta} ({mw}x{mh}, stride={stride})"
                    )

            if len(raw) == expected_meta:
                img = Image.frombytes("RGB", (mw, mh), raw, "raw", raw_mode, stride, 1)
                src_w, src_h = mw, mh
            else:
                img = Image.frombytes("RGB", (cw, ch), raw, "raw", raw_mode, cw * bpp, 1)
                src_w, src_h = cw, ch
            if width > 0 and height > 0 and (src_w, src_h) != (width, height):
                img = img.resize((width, height), Image.Resampling.BILINEAR)
            return img


GamescopePipeWireCapture = KWinWindowCapture

_CAPTURES: dict[tuple[str, ...], KWinWindowCapture] = {}


def get_gamescope_capture(
    title_keywords: tuple[str, ...] = ("limbuscompany", "gamescope"),
) -> KWinWindowCapture:
    key = tuple(title_keywords)
    cap = _CAPTURES.get(key)
    if cap is None:
        cap = KWinWindowCapture(title_keywords=key)
        _CAPTURES[key] = cap
    return cap
