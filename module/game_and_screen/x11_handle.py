"""基于 python-xlib / EWMH 的窗口管理实现，接口与 Windows 版 `Handle` 保持一致。

适用于 X11 会话或 XWayland（游戏经 Steam/Proton 运行时默认以 X11 窗口出现）。
不支持的能力（如 Win32 分层窗口的透明/鼠标穿透）以 no-op 方式降级。
"""

import atexit
import ctypes
import functools
import re
import subprocess
import threading
import time

import numpy as np
from Xlib import XK, X, display
from Xlib.error import ConnectionClosedError, XError
from Xlib.ext import randr, xtest
from Xlib.protocol import event as xevent

from module.automation.input_handlers.isolated_x11 import close_xlib_display_safely
from module.config import cfg
from module.game_and_screen.screen import Handle
from module.logger import log
from module.platform_compat import get_isolated_x11_display, is_wayland_session

# WM_STATE 状态码
NormalState = 1
IconicState = 3

_MOTIF_WM_HINTS = "_MOTIF_WM_HINTS"
# Motif hints: MWM_HINTS_DECORATIONS
MWM_HINTS_DECORATIONS = 0x2

_XLIB_LOCK = threading.RLock()
"""python-xlib 的 Display 非线程安全。

业务线程与重试监控线程会并发使用同一条 X 连接（截图/取坐标/点击），
请求交叉会导致应答流错乱（RuntimeError: Request reply to unknown request），
所有 X 操作必须经此锁串行化。可重入，同线程嵌套调用不受影响。
"""


def _serialized(fn):
    """把整个方法置入 X 连接互斥区，保证请求-应答成对完成。"""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _XLIB_LOCK:
            return fn(*args, **kwargs)

    return wrapper


def reset_serialization_lock() -> None:
    """更换互斥锁。

    仅应在脚本线程被 terminate() 硬杀等场景调用：被杀线程若正持有
    _XLIB_LOCK，其计数不会释放，不换锁则后续所有 X 调用永久阻塞。
    """
    global _XLIB_LOCK
    _XLIB_LOCK = threading.RLock()
    _cx11_capture.reset_lock()


class _XImage(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("xoffset", ctypes.c_int),
        ("format", ctypes.c_int),
        ("data", ctypes.POINTER(ctypes.c_char)),
        ("byte_order", ctypes.c_int),
        ("bitmap_unit", ctypes.c_int),
        ("bitmap_bit_order", ctypes.c_int),
        ("bitmap_pad", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("bytes_per_line", ctypes.c_int),
        ("bits_per_pixel", ctypes.c_int),
        ("red_mask", ctypes.c_ulong),
        ("green_mask", ctypes.c_ulong),
        ("blue_mask", ctypes.c_ulong),
        ("obdata", ctypes.c_void_p),
    ]


_XErrorHandlerFunc = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)


def _ignore_x_error(_dpy, _err) -> int:
    return 0


class _CX11Capture:
    """使用 libX11 C 接口执行 XGetImage，避免 python-xlib 纯 Python 逐字节解包导致的数秒级延迟。"""

    def __init__(self) -> None:
        self._lib = None
        self._dpy = None
        self._display_name: str | None = None
        self._init_failed = False
        self._err_cb = _XErrorHandlerFunc(_ignore_x_error)
        self._lock = threading.Lock()

    def _ensure_ready(self) -> bool:
        if self._init_failed:
            return False
        target_display = get_isolated_x11_display()
        if self._dpy and target_display != self._display_name:
            try:
                self._lib.XCloseDisplay(self._dpy)
            except Exception:
                pass
            self._dpy = None
        if self._lib is None:
            try:
                lib = ctypes.CDLL("libX11.so.6")
                lib.XOpenDisplay.restype = ctypes.c_void_p
                lib.XOpenDisplay.argtypes = [ctypes.c_char_p]
                lib.XCloseDisplay.argtypes = [ctypes.c_void_p]
                lib.XSetErrorHandler.restype = ctypes.c_void_p
                lib.XSetErrorHandler.argtypes = [_XErrorHandlerFunc]
                lib.XGetImage.restype = ctypes.POINTER(_XImage)
                lib.XGetImage.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_ulong,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_ulong,
                    ctypes.c_int,
                ]
                lib.XDestroyImage.argtypes = [ctypes.POINTER(_XImage)]
                lib.XSetErrorHandler(self._err_cb)
                self._lib = lib
            except OSError:
                self._init_failed = True
                return False
        if not self._dpy:
            dpy_arg = target_display.encode("utf-8") if target_display else None
            self._dpy = self._lib.XOpenDisplay(dpy_arg)
            self._display_name = target_display
            if not self._dpy:
                return False
        return True

    def capture(self, wid: int, width: int, height: int, mode: str):
        if width <= 0 or height <= 0:
            return None
        from PIL import Image

        with self._lock:
            if not self._ensure_ready():
                return None
            ximg = self._lib.XGetImage(self._dpy, wid, 0, 0, width, height, 0xFFFFFFFF, 2)  # ZPixmap = 2
            if not ximg:
                return None
            try:
                contents = ximg.contents
                buf_size = contents.bytes_per_line * height
                if buf_size <= 0 or not contents.data:
                    return None
                raw = ctypes.string_at(contents.data, buf_size)
                return Image.frombytes("RGB", (width, height), raw, "raw", mode, contents.bytes_per_line, 1)
            finally:
                self._lib.XDestroyImage(ximg)

    def close(self) -> None:
        with self._lock:
            if self._lib is not None and self._dpy:
                try:
                    self._lib.XCloseDisplay(self._dpy)
                except Exception:
                    pass
                self._dpy = None

    def reset_lock(self) -> None:
        """脚本线程被强制终止后更换捕获锁与句柄，避免残留死锁。"""
        self._lock = threading.Lock()
        self._dpy = None


_cx11_capture = _CX11Capture()
atexit.register(_cx11_capture.close)


def _net_wm_state_atoms(disp):
    return [
        disp.intern_atom("_NET_WM_STATE", True),
        disp.intern_atom("_NET_WM_STATE_MAXIMIZED_VERT", True),
        disp.intern_atom("_NET_WM_STATE_MAXIMIZED_HORZ", True),
        disp.intern_atom("_NET_WM_STATE_HIDDEN", True),
        disp.intern_atom("_NET_WM_STATE_ABOVE", True),
        disp.intern_atom("_NET_WM_STATE_FULLSCREEN", True),
    ]


class X11Handle(Handle):
    """提供统一的获取窗口信息的接口（X11 实现）

    说明:
        - `hwnd` 在 X11 下是 X 窗口 XID，保持同名属性以复用上层逻辑。
        - `rect(client=True)` 返回游戏窗口自身几何在屏幕上的投影；
          `rect(client=False)` 额外包含由 `_NET_FRAME_EXTENTS` 报告的窗口装饰边框。
        - `width/height/monitor_size/mouse_pos_to_client_mouse/client_to_window/
          bring_window_into_view` 等纯几何方法直接继承自 `Handle` 基类。
    """

    def __init__(self):
        super().__init__()
        self._hwnd: int = 0
        self._transparent = False
        self._disp: display.Display | None = None
        self._display_name: str | None = get_isolated_x11_display()
        try:
            self._disp = display.Display(self._display_name)
        except Exception as e:
            log.error(f"无法连接 X 显示服务器（请确认 X11/XWayland 会话）: {e}")
        self._enum_windows_list: list[str] = []
        self._content_offset_cache: dict[tuple[int, int], int] = {}

    # ------------------------------------------------------------------ 基础
    def _reset_display(self) -> None:
        """丢弃已断开或状态损坏的 python-xlib Display，绕过 flush() 防止 BrokenPipeError 忙等死循环。"""
        disp = self._disp
        self._disp = None
        self._display_name = None
        close_xlib_display_safely(disp)

    @property
    def _dpy(self) -> display.Display:
        target = get_isolated_x11_display()
        if self._disp is None or target != self._display_name:
            if self._disp is not None:
                self._reset_display()
            self._display_name = target
            self._disp = display.Display(target)
        return self._disp

    @property
    def _root(self):
        return self._dpy.screen().root

    def _window_obj(self, wid: int | None = None):
        """按 XID 取窗口对象，窗口已销毁时抛出 XError"""
        wid = self._hwnd if wid is None else wid
        return self._dpy.create_resource_object("window", wid)

    def _get_atom_value(self, win, atom_name: str):
        atom = self._dpy.intern_atom(atom_name, True)
        prop = win.get_full_property(atom, X.AnyPropertyType)
        if prop is None or prop.value is None or len(prop.value) == 0:
            return None
        return prop.value

    @staticmethod
    def _heuristic_offset(geo_height: int) -> int:
        """按客户区高度与目标分辨率的差值估算内容区偏移"""
        try:
            from module.config import cfg

            target = int(cfg.set_win_size)
        except Exception:
            return 0
        delta = geo_height - target
        if 0 < delta <= 80:
            return delta
        return 0

    def _known_content_offset(self, geo_width: int, geo_height: int) -> int:
        """读取已探测的内容区偏移；未探测时退回算术启发式（不触发探测）"""
        cached = self._content_offset_cache.get((geo_width, geo_height))
        if cached is not None:
            return cached
        return self._heuristic_offset(geo_height)

    def _resolve_content_offset(self, geo_width: int, geo_height: int, img) -> int:
        """探测客户区内游戏画布的垂直偏移（结果按窗口尺寸缓存）。

        Wine/Proton 的窗口装饰行为不稳定：有的启动会把自绘标题栏画进客户区
        （游戏画布比目标分辨率矮一条），有的直接铺满客户区（游戏 UI 按
        非 16:9 重排）。对候选偏移做模板匹配打分，取最优；画面上没有可
        识别的主界面元素时不缓存结论，下一帧重新探测。
        """
        key = (geo_width, geo_height)
        cached = self._content_offset_cache.get(key)
        if cached is not None:
            return cached
        try:
            import cv2

            from module.config import cfg

            scale = int(cfg.set_win_size) / 1440
            gray = np.asarray(img.convert("L"))
        except Exception as e:
            log.debug(f"内容区偏移探测失败: {e}")
            return self._heuristic_offset(geo_height)

        candidates = sorted({0, self._heuristic_offset(geo_height)})
        if len(candidates) == 1:
            self._content_offset_cache[key] = candidates[0]
            return candidates[0]
        scored = []
        for off in candidates:
            if off >= geo_height:
                continue
            sub = gray[off:, :]
            score = 0.0
            for tpl_path in (
                "assets/images/default/share/home/enkephalin_box_assets.png",
                "assets/images/default/share/home/drive_assets.png",
            ):
                tpl = cv2.imread(tpl_path, cv2.IMREAD_GRAYSCALE)
                if tpl is None:
                    continue
                t = cv2.resize(tpl, None, fx=scale, fy=scale)
                if t.shape[0] >= sub.shape[0] or t.shape[1] >= sub.shape[1]:
                    continue
                res = cv2.matchTemplate(sub, t, cv2.TM_CCOEFF_NORMED)
                _, mx, _, _ = cv2.minMaxLoc(res)
                score = max(score, mx)
            scored.append((score, off))
        best_score, best_off = max(scored, default=(0.0, 0))
        if best_score > 0.6:
            self._content_offset_cache[key] = best_off
            log.debug(f"内容区偏移探测: {geo_width}x{geo_height} -> {best_off} (相似度 {best_score:.2f})")
            return best_off
        return self._heuristic_offset(geo_height)

    # ------------------------------------------------------------------ 查找
    @_serialized
    def init_handle(self, title: str = "LimbusCompany", class_name: str = "UnityWndClass") -> int:
        """获取窗口句柄。Linux 下只接受精确的游戏标题或明确的游戏类名。"""
        self._hwnd = 0
        self._enum_windows_list.clear()
        try:
            candidates = self._enum_windows()
        except Exception as e:
            log.error(f"枚举窗口时发生错误: {e}")
            self._reset_display()
            candidates = []

        title_l = self._normalize_window_name(title)
        # 游戏可能显示为 "LimbusCompany" 或 "Limbus Company"；只做格式归一化
        # 后的精确匹配，不能使用 substring，否则 AALC 自己的标题也会命中。
        for info in candidates:
            if title_l and self._normalize_window_name(info["title"]) == title_l:
                self._hwnd = info["wid"]
                break

        # 某些 Wine 窗口没有标题，只暴露包含 Limbus 的 WM_CLASS；仅在标题
        # 为空时启用此兜底，避免匹配 AALC/浏览器标题中的 “Limbus Company”。
        if self._hwnd == 0:
            for info in candidates:
                if not info["title"].strip() and "limbus" in info["cls"].casefold():
                    self._hwnd = info["wid"]
                    break

        if self._hwnd:
            info = next((c for c in candidates if c["wid"] == self._hwnd), None)
            log.debug(
                f"找到游戏窗口: wid={self._hwnd}, class={info['cls'] if info else '?'}, title={info['title'] if info else '?'}",
                stacklevel=3,
            )
        else:
            log.error("未能获取到游戏窗口", stacklevel=3)
            log.debug(f"枚举窗口列表: {self._enum_windows_list}", stacklevel=3)
        return self._hwnd

    @staticmethod
    def _normalize_window_name(value: str) -> str:
        """归一化 X11 窗口标题，兼容游戏标题中的空格和大小写差异。"""
        return "".join(char for char in (value or "").casefold() if char.isalnum())

    def _enum_windows(self) -> list[dict]:
        """遍历窗口树收集窗口信息。

        X11 会话下 KWin 会把受管客户窗口重新父化到框架窗口之下（客户窗口
        是根窗口的“孙子”），因此必须递归遍历，只看根窗口直接子层会漏掉
        全部受管窗口。结果按深度降序排列：同名的框架与客户窗口中，
        更深的是真实客户窗口（几何不含装饰）。
        """
        results: list[dict] = []
        seen: set[int] = set()
        pending: list[tuple[object, int]] = [(self._root, 0)]
        while pending:
            parent, depth = pending.pop(0)
            if depth > 4:
                continue
            try:
                children = parent.query_tree().children
            except XError:
                continue
            for win in children:
                if win.id in seen:
                    continue
                seen.add(win.id)
                pending.append((win, depth + 1))
                try:
                    cls = ""
                    wm_class = win.get_wm_class()
                    if wm_class:
                        cls = f"{wm_class[0]}.{wm_class[1]}"
                    title = self._window_title(win)
                    if not title and not cls:
                        continue
                except XError:
                    continue
                results.append({"wid": win.id, "cls": cls, "title": title or "", "depth": depth})
                if title:
                    self._enum_windows_list.append(f"wid: {win.id}, class_name: {cls}, window_text: {title}")
        results.sort(key=lambda r: -r["depth"])
        return results

    def _window_title(self, win) -> str:
        value = self._get_atom_value(win, "_NET_WM_NAME")
        if value:
            try:
                return value.decode("utf-8", errors="replace")
            except Exception:
                pass
        try:
            name = win.get_wm_name()
            if isinstance(name, bytes):
                return name.decode("utf-8", errors="replace")
            return name or ""
        except Exception:
            return ""

    # ------------------------------------------------------------------ 状态
    @property
    @_serialized
    def hwnd(self) -> int:
        """获取窗口句柄"""
        if self._hwnd == 0:
            if self._is_simulator_mode():
                log.debug("模拟器模式下无法获取窗口句柄", stacklevel=3)
            else:
                self.init_handle()
        else:
            try:
                self._window_obj(self._hwnd).get_attributes()
            except (XError, ConnectionClosedError, RuntimeError, OSError, TypeError) as e:
                # X 连接断连（含 python-xlib BrokenPipeError->TypeError）或应答流错乱，重建连接后重查
                log.warning(
                    f"窗口句柄无效或 X 连接异常（{type(e).__name__}），重新获取, 当前句柄为 {self._hwnd}",
                    stacklevel=3,
                )
                self._hwnd = 0
                self._reset_display()
                self.init_handle()
                if self._hwnd:
                    log.info(f"重新获取窗口句柄成功, 新句柄为 {self._hwnd}", stacklevel=3)
        return self._hwnd

    @staticmethod
    def _is_simulator_mode() -> bool:
        try:
            from module.config import cfg

            return bool(cfg.config.simulator)
        except Exception:
            return False

    @property
    def isTransparent(self) -> bool:
        """判断窗口是否透明（X11 不支持，仅返回内部标记）"""
        return self._transparent

    @property
    @_serialized
    def pid(self) -> int:
        """游戏窗口所属进程 PID（用于结束游戏进程）"""
        if self.hwnd == 0:
            return 0
        try:
            value = self._get_atom_value(self._window_obj(), "_NET_WM_PID")
            return int(value[0]) if value else 0
        except Exception:
            return 0

    @property
    @_serialized
    def isMinimized(self) -> bool:
        """判断窗口是否最小化"""
        if self.hwnd == 0:
            return False
        try:
            state = self._window_obj().get_wm_state()
            if state and "state" in state:
                return state["state"] == IconicState
        except Exception:
            pass
        return False

    @property
    @_serialized
    def isActive(self) -> bool:
        """判断窗口是否为活动窗口"""
        if self.hwnd == 0:
            return False
        try:
            value = self._get_atom_value(self._root, "_NET_ACTIVE_WINDOW")
            return value and int(value[0]) == self._hwnd
        except Exception:
            return False

    # ------------------------------------------------------------------ 几何
    def _frame_extents(self, win) -> tuple[int, int, int, int]:
        """窗口装饰边框 (left, right, top, bottom)"""
        value = self._get_atom_value(win, "_NET_FRAME_EXTENTS")
        if value and len(value) >= 4:
            return int(value[0]), int(value[1]), int(value[2]), int(value[3])
        return 0, 0, 0, 0

    @_serialized
    def rect(self, client: bool = False) -> tuple[int, int, int, int]:
        """获取窗口位置和大小

        Parameters
        ---
        client: bool
            是否获取客户区大小，默认为`False`
        """
        if self.hwnd == 0:
            return (0, 0, 0, 0)
        try:
            win = self._window_obj()
            geo = win.get_geometry()
            pos_x, pos_y = self._root_position(win)
            if client:
                # 返回内容区（扣除 Wine 自绘标题栏）在屏幕上的投影；
                # 底边保持客户区真实底边，高度即 geo.height - offset
                offset = self._known_content_offset(geo.width, geo.height)
                return (pos_x, pos_y + offset, pos_x + geo.width, pos_y + geo.height)
            left, right, top, bottom = self._frame_extents(win)
            return (
                pos_x - left,
                pos_y - top,
                pos_x + geo.width + right,
                pos_y + geo.height + bottom,
            )
        except XError as e:
            log.debug(f"获取窗口几何失败: {e}")
            return (0, 0, 0, 0)

    def _root_position(self, win) -> tuple[int, int]:
        """计算窗口原点在根窗口坐标系下的位置。

        通过父子层级几何偏移累加实现：部分合成器（如 KWin 的 XWayland 缩放）下
        TranslateCoordinates 应答不可靠，逐级累加更稳定。
        """
        x = y = 0
        current = win
        while True:
            geo = current.get_geometry()
            x += geo.x
            y += geo.y
            parent = current.query_tree().parent
            if parent is None or parent.id == self._root.id:
                break
            current = parent
        return x, y

    @property
    @_serialized
    def monitor_info(self) -> dict:
        """获取窗口所在显示器的信息"""
        if self.hwnd == 0:
            return {
                "Monitor": (0, 0, 0, 0),
                "Work": (0, 0, 0, 0),
                "Flags": 0,
                "Device": "Unknown",
            }
        monitors = self._enumerate_monitors()
        rect = self.rect(False)
        cx, cy = (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2
        target = None
        for mon in monitors:
            if mon[0] <= cx < mon[2] and mon[1] <= cy < mon[3]:
                target = mon
                break
        if target is None and monitors:
            target = monitors[0]
        if target is None:
            target = (0, 0, self._root.get_geometry().width, self._root.get_geometry().height)
        return {
            "Monitor": target,
            "Work": target,
            "Flags": 0,
            "Device": f"Monitor {monitors.index(target) + 1}" if target in monitors else "Unknown",
        }

    _XRANDR_MONITOR_RE = re.compile(
        r"^\s*\d+:\s+\S+\s+(\d+)/\d+x(\d+)/\d+([+-]{1,2}\d+)([+-]{1,2}\d+)\s+(\S+)\s*$"
    )

    @classmethod
    def _parse_xrandr_monitors(cls, output: str) -> list[dict]:
        """解析 `xrandr --listmonitors` 输出，规避 python-xlib 0.33 对 GetCrtcInfo 缺少 x/y 的协议解析缺陷。"""
        monitors: list[dict] = []
        for line in output.splitlines():
            match = cls._XRANDR_MONITOR_RE.match(line)
            if not match:
                continue
            width, height = int(match.group(1)), int(match.group(2))
            x, y = int(match.group(3).lstrip("+")), int(match.group(4).lstrip("+"))
            if width <= 0 or height <= 0:
                continue
            monitors.append({"name": match.group(5), "rect": (x, y, x + width, y + height)})
        return monitors

    def _query_monitors(self) -> list[dict]:
        """查询 X11/XWayland 显示器名称与坐标矩形，优先使用 xrandr CLI，必要时回退到 Xlib/Qt。"""
        try:
            res = subprocess.run(
                ["xrandr", "--listmonitors"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if res.returncode == 0:
                monitors = self._parse_xrandr_monitors(res.stdout)
                if monitors:
                    return monitors
        except Exception as e:
            log.debug(f"xrandr --listmonitors 查询失败，尝试回退方式: {e}")

        monitors: list[dict] = []
        try:
            res = randr.get_screen_resources(self._root)
            for output in res.outputs:
                info = randr.get_output_info(self._root, output, res.config_timestamp)
                if not info.crtc:
                    continue
                crtc = randr.get_crtc_info(self._root, info.crtc, res.config_timestamp)
                if not (hasattr(crtc, "x") and hasattr(crtc, "y")) or crtc.width <= 0 or crtc.height <= 0:
                    continue
                raw_name = info.name
                name = raw_name.decode("utf-8") if isinstance(raw_name, bytes) else str(raw_name)
                monitors.append({"name": name, "rect": (crtc.x, crtc.y, crtc.x + crtc.width, crtc.y + crtc.height)})
        except Exception as e:
            log.debug(f"RandR 枚举显示器失败: {e}")
        if monitors:
            return monitors

        try:
            from PySide6.QtGui import QGuiApplication

            app = QGuiApplication.instance()
            if app is not None:
                for scr in app.screens():
                    geo = scr.geometry()
                    if geo.width() > 0 and geo.height() > 0:
                        monitors.append(
                            {"name": scr.name(), "rect": (geo.x(), geo.y(), geo.x() + geo.width(), geo.y() + geo.height())}
                        )
        except Exception as e:
            log.debug(f"Qt 屏幕枚举回退失败: {e}")
        return monitors

    def _enumerate_monitors(self) -> list[tuple[int, int, int, int]]:
        monitors: list[tuple[int, int, int, int]] = []
        for mon in self._query_monitors():
            rect = mon["rect"]
            if rect not in monitors:
                monitors.append(rect)
        if not monitors:
            geo = self._root.get_geometry()
            monitors = [(0, 0, geo.width, geo.height)]
        return monitors

    @_serialized
    def input_monitors(self) -> list[dict]:
        """保留 XRandR 输出名称，供 Wayland portal 按显示器换算坐标。"""
        monitors = self._query_monitors()
        if not monitors:
            raise RuntimeError("XWayland 未返回有效的显示器信息，无法准确定位输入")
        return monitors

    @_serialized
    def get_pointer_position(self) -> tuple[int, int]:
        pointer = self._root.query_pointer()
        return int(pointer.root_x), int(pointer.root_y)

    # ------------------------------------------------------------------ 操作
    def _send_net_wm_state(self, action: int, atoms: list) -> None:
        state_atom = self._dpy.intern_atom("_NET_WM_STATE", True)
        data = [action, atoms[0], atoms[1] if len(atoms) > 1 else 0, 0, 0]
        # 注意：event_mask 只能传给 send_event；放进 ClientMessage 构造参数会
        # 被 rq.Event.__init__ 当作待序列化字段而抛 TypeError（to_binary() ...）
        ev = xevent.ClientMessage(
            window=self._hwnd,
            client_type=state_atom,
            data=(32, data),
        )
        self._root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
        self._dpy.flush()

    def _send_net_active(self) -> None:
        active_atom = self._dpy.intern_atom("_NET_ACTIVE_WINDOW", True)
        ev = xevent.ClientMessage(
            window=self._hwnd,
            client_type=active_atom,
            data=(32, [1, int(time.time() * 1000) & 0xFFFFFFFF, 0, 0, 0]),
        )
        self._root.send_event(ev, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
        self._dpy.flush()

    @_serialized
    def setForeground(self) -> None:
        """将窗口设为前台窗口"""
        if self.hwnd == 0:
            return
        try:
            self._send_net_active()
            self._window_obj().configure(stack_mode=X.Above)
            self._dpy.flush()
        except Exception as e:
            log.debug(f"窗口置前失败: {e}")

    @_serialized
    def setMaximized(self, value: bool = True) -> None:
        """最大化窗口"""
        if self.hwnd == 0:
            return
        state = _net_wm_state_atoms(self._dpy)
        vert, horz = state[1], state[2]
        self._send_net_wm_state(1 if value else 0, [vert, horz])

    @_serialized
    def switchFullScreenMode(self) -> bool:
        """切换全屏模式 (模拟 Alt+Enter，与 Windows 版行为一致)"""
        if self.hwnd == 0:
            return False
        if self.isMinimized:
            self.restore()
            time.sleep(0.5)
        try:
            self.setForeground()
            time.sleep(0.2)
            if is_wayland_session():
                from module.automation.input_handlers.wayland_portal import portal_input

                portal_input.hotkey("alt", "enter")
                return True
            alt_kc = self._dpy.keysym_to_keycode(XK.string_to_keysym("Alt_L"))
            enter_kc = self._dpy.keysym_to_keycode(XK.string_to_keysym("Return"))
            xtest.fake_input(self._dpy, X.KeyPress, alt_kc)
            self._dpy.flush()
            time.sleep(0.05)
            xtest.fake_input(self._dpy, X.KeyPress, enter_kc)
            self._dpy.flush()
            time.sleep(0.05)
            xtest.fake_input(self._dpy, X.KeyRelease, enter_kc)
            self._dpy.flush()
            xtest.fake_input(self._dpy, X.KeyRelease, alt_kc)
            self._dpy.flush()
            return True
        except Exception as e:
            log.error(f"切换全屏模式失败: {e}")
            return False

    @_serialized
    def restore(self, activate: bool = False) -> None:
        """恢复窗口（取消最小化）"""
        if self.hwnd == 0:
            return
        try:
            if self.isMinimized:
                if activate:
                    self._send_net_active()
                else:
                    # EWMH 无“仅取消最小化不聚焦”的标准方式，退而发送状态移除 HIDDEN
                    hidden = _net_wm_state_atoms(self._dpy)[3]
                    self._send_net_wm_state(0, [hidden])
                    self._window_obj().configure(stack_mode=X.Above)
                    self._dpy.flush()
                time.sleep(0.1)
        except Exception as e:
            log.debug(f"恢复窗口失败: {e}")

    @_serialized
    def set_window_pos(self, x: int, y: int) -> None:
        """将窗口移动到屏幕坐标 (x, y)"""
        if self.hwnd == 0:
            return
        x = int(x)
        y = int(y)
        try:
            win = self._window_obj()
            geo = win.get_geometry()
            pos_x, pos_y = self._root_position(win)
            parent_x = pos_x - geo.x
            parent_y = pos_y - geo.y
            win.configure(x=x - parent_x, y=y - parent_y)
            self._dpy.flush()
        except XError as e:
            log.debug(f"移动窗口失败: {e}")

    @_serialized
    def set_window_size(self, width: int, height: int) -> None:
        """设置窗口（外框）大小"""
        if self.hwnd == 0:
            return
        try:
            self._window_obj().configure(width=int(width), height=int(height))
            self._dpy.flush()
        except XError as e:
            log.debug(f"设置窗口大小失败: {e}")

    @_serialized
    def set_topmost(self, topmost: bool) -> None:
        """设置窗口是否始终置顶"""
        if self.hwnd == 0:
            return
        above = _net_wm_state_atoms(self._dpy)[4]
        self._send_net_wm_state(1 if topmost else 0, [above])

    @_serialized
    def set_decorated(self, keep_caption: bool = True) -> None:
        """去除窗口装饰（边框/标题栏/最大化按钮），keep_caption 决定是否保留标题栏。

        通过设置 _MOTIF_WM_HINTS 实现，主流窗口管理器（Mutter/KWin/XFWM）均支持。
        """
        if self.hwnd == 0:
            return
        try:
            win = self._window_obj()
            # MWM_HINTS_DECORATIONS 生效时 decorations=1(MWM_DECOR_ALL) 保留装饰, 0 全部去除
            decorations = 1 if keep_caption else 0
            hints = (MWM_HINTS_DECORATIONS, 0, decorations, 0, 0)
            prop = self._dpy.intern_atom(_MOTIF_WM_HINTS, False)
            from Xlib import Xatom

            win.change_property(prop, Xatom.CARDINAL, 32, hints)
            self._dpy.flush()
        except Exception as e:
            log.debug(f"设置窗口装饰失败: {e}")

    def set_window_transparent(self, transparent: bool = True) -> None:
        """设置窗口透明（X11 下无 Win32 分层窗口等价物，仅记录状态）"""
        if self.hwnd == 0:
            return
        if not self._transparent and transparent:
            log.debug("Linux 下不支持窗口透明/鼠标穿透，已跳过")
        self._transparent = transparent

    @_serialized
    def capture_window_image(self):
        """直接从 X 服务器读取窗口内容（对被遮挡的窗口通常也有效）。

        Returns:
            PIL.Image 或 None
        """
        if self.hwnd == 0:
            return None
        try:
            from PIL import Image

            win = self._window_obj()
            geo = win.get_geometry()
            if geo.depth not in (24, 32, 16):
                log.debug(f"不支持的窗口颜色深度: {geo.depth}")
                return None
            mode = "BGRX" if geo.depth in (24, 32) else "BGR;16"
            full = None
            if get_isolated_x11_display():
                from module.automation.gamescope_capture import get_gamescope_capture

                full = get_gamescope_capture().capture(geo.width, geo.height)
            if full is None:
                full = _cx11_capture.capture(self._hwnd, geo.width, geo.height, mode)
            if full is None:
                img = win.get_image(0, 0, geo.width, geo.height, X.ZPixmap, 0xFFFFFFFF)
                full = Image.frombytes("RGB", (geo.width, geo.height), img.data, "raw", mode)
            # 跳过 Wine 自绘标题栏，保证截图与 1080p 模板对齐
            offset = self._resolve_content_offset(geo.width, geo.height, full)
            return full if offset == 0 else full.crop((0, offset, geo.width, geo.height))
        except Exception as e:
            log.debug(f"读取窗口图像失败: {e}")
            if isinstance(e, (ConnectionClosedError, OSError, TypeError, RuntimeError)):
                self._reset_display()
            return None


    def init_game_handle(self, title: str, game) -> bool:
        """等待 Steam/Proton 的进程及窗口，避免冷启动期间重复拉起游戏。"""
        try:
            self.init_handle(title)
            if self._hwnd == 0:
                if not game.check_game_alive():
                    iso_display = get_isolated_x11_display()
                    if iso_display:
                        log.error(
                            f"隔离显示模式({iso_display})下游戏已退出，跳过 steam:// 宿主拉起，请重新启动隔离 gamescope 实例"
                        )
                        return False
                    log.info(f"未能获取到游戏窗口: {title},尝试启动游戏")
                    game.start_game()
                    for _ in range(12):
                        if game.check_game_alive():
                            break
                        time.sleep(5)
                for _ in range(12):
                    time.sleep(5)
                    self.init_handle(title)
                    if self._hwnd:
                        break
            if not self._hwnd:
                log.error(f"未能获取到游戏窗口: {title}")
            return bool(self._hwnd)
        except Exception as error:
            log.error(f"未能获取到游戏窗口: {error}")
            return False

    def set_client_size(self, width: int, height: int) -> None:
        window = self.rect()
        client = self.rect(True)
        self.set_window_size(
            width + window[2] - window[0] - (client[2] - client[0]),
            height + window[3] - window[1] - (client[3] - client[1]),
        )

    def reset_window(self, activate: bool) -> None:
        try:
            self.set_decorated(keep_caption=True)
            self.set_topmost(False)
            self.set_window_transparent(False)
            self.restore(activate=activate)
        except Exception as error:
            log.error(f"重置窗口失败: {error}")

    def configure_window(self) -> None:
        """Linux：把游戏画布（游戏实际渲染区域）调整到目标分辨率。

        Wine/Proton 可能把自绘标题栏画进客户区，导致客户区高度 ≠ 游戏画布
        高度，且每次启动行为不一致；画布不是 16:9 目标尺寸时游戏 UI 会重排，
        模板全部无法对齐。因此按候选客户区高度依次调整窗口，并用内容探测
        （模板匹配）确认画布恰为目标分辨率。
        """
        if self.isMinimized or not self.isActive:
            self.restore(activate=True)
        self.setForeground()
        if not cfg.set_windows:
            return
        self.set_topmost(True)

        # 全屏下窗口尺寸请求无效，先模拟 Alt+Enter 切回窗口模式
        try:
            if (
                self.width() >= self.monitor_size()[0]
                and self.height() >= self.monitor_size()[1]
            ):
                self.switchFullScreenMode()
                time.sleep(1)
        except Exception as e:
            log.debug(f"全屏检测失败: {e}")

        target_h = int(cfg.set_win_size)
        target_w = int(target_h * 16 / 9)
        content_offset_cache = getattr(self, "_content_offset_cache", None)
        for client_h in (target_h + 50, target_h, target_h + 80, target_h + 30):
            self.set_window_size(target_w, client_h)
            time.sleep(1.2)
            img = self.capture_window_image()
            if img is None or content_offset_cache is None:
                continue
            offset = content_offset_cache.get((target_w, client_h))
            if offset is not None and client_h - offset == target_h:
                log.info(
                    f"游戏画布已对齐目标分辨率: 客户区 {target_w}x{client_h}，内容区偏移 {offset}"
                )
                break
        else:
            log.warning(
                f"未能把游戏画布对齐到 {target_w}x{target_h}（Wine 标题栏宽度不定），"
                "将继续执行任务；若识别异常，请把游戏窗口手动调整为窗口模式后重试"
            )
        time.sleep(0.3)
