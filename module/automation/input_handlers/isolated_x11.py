"""面向独立 X11 / Gamescope XWayland 显示器的零抢占输入后端。"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from Xlib import XK, X, display
from Xlib.error import ConnectionClosedError
from Xlib.ext import xtest

_KEY_ALIASES: dict[str, str] = {
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "space": "space",
    "ctrl": "Control_L",
    "control": "Control_L",
    "shift": "Shift_L",
    "alt": "Alt_L",
    "tab": "Tab",
    "backspace": "BackSpace",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
}

_BACKEND_CACHE: dict[str, IsolatedX11Backend] = {}
_CACHE_LOCK = threading.Lock()


def close_xlib_display_safely(disp: Any) -> None:
    """丢弃已断开或状态损坏的 python-xlib Display，绕过 flush() 防止 BrokenPipeError 忙等死循环。"""
    if disp is None:
        return
    inner = getattr(disp, "display", None)
    if inner is not None:
        if hasattr(inner, "close_internal"):
            try:
                inner.close_internal("client")
                return
            except Exception:
                pass
        sock = getattr(inner, "socket", None)
        if sock is not None:
            try:
                sock.close()
                return
            except Exception:
                pass
    try:
        disp.close()
    except Exception:
        pass


class IsolatedX11Backend:
    """仅向指定隔离 `DISPLAY` 发送 XTest 鼠标与键盘事件，绝不移动宿主桌面光标。"""

    def __init__(self, display_name: str) -> None:
        self.display_name = str(display_name)
        self._lock = threading.RLock()
        self._dpy: Any = None
        self._position: tuple[int, int] | None = None

    def _reset_display(self) -> None:
        disp = self._dpy
        self._dpy = None
        close_xlib_display_safely(disp)

    def _ensure_display(self) -> Any:
        if self._dpy is None:
            self._dpy = display.Display(self.display_name)
        return self._dpy

    @contextmanager
    def _guard_display(self) -> Iterator[Any]:
        with self._lock:
            dpy = self._ensure_display()
            try:
                yield dpy
            except (ConnectionClosedError, OSError, TypeError, RuntimeError):
                self._reset_display()
                raise

    def prepare(self, monitors: Any = None) -> None:
        with self._guard_display():
            pass

    def position(self) -> tuple[int, int]:
        with self._guard_display() as dpy:
            qp = dpy.screen().root.query_pointer()
            self._position = (int(qp.root_x), int(qp.root_y))
            return self._position

    def moveTo(self, x: int | float, y: int | float, duration: float = 0.0) -> None:
        target = (int(round(x)), int(round(y)))
        with self._guard_display() as dpy:
            origin = self._position
            steps = max(1, min(60, int(duration / 0.02))) if origin is not None and duration > 0 else 1
            for step in range(1, steps + 1):
                point = (
                    target
                    if steps == 1
                    else (
                        round(origin[0] + (target[0] - origin[0]) * step / steps),
                        round(origin[1] + (target[1] - origin[1]) * step / steps),
                    )
                )
                xtest.fake_input(dpy, X.MotionNotify, x=int(point[0]), y=int(point[1]))
                dpy.sync()
                self._position = point
                if duration > 0 and steps > 1:
                    time.sleep(duration / steps)

    def mouseDown(self, button: int = 1) -> None:
        with self._guard_display() as dpy:
            xtest.fake_input(dpy, X.ButtonPress, int(button))
            dpy.sync()

    def mouseUp(self, button: int = 1) -> None:
        with self._guard_display() as dpy:
            time.sleep(0.02)
            xtest.fake_input(dpy, X.ButtonRelease, int(button))
            dpy.sync()

    def click(self, x: int | float, y: int | float, button: int = 1) -> None:
        self.moveTo(x, y)
        time.sleep(0.04)
        try:
            self.mouseDown(button=button)
            time.sleep(0.02)
        finally:
            self.mouseUp(button=button)
        time.sleep(0.04)

    def scroll(self, direction: int) -> None:
        clicks = int(direction)
        if clicks == 0:
            return
        btn = 4 if clicks > 0 else 5
        with self._guard_display() as dpy:
            for _ in range(abs(clicks)):
                xtest.fake_input(dpy, X.ButtonPress, btn)
                xtest.fake_input(dpy, X.ButtonRelease, btn)
                dpy.sync()
                time.sleep(0.02)

    @staticmethod
    def _resolve_keycode(dpy: Any, key: str) -> int:
        raw = str(key).strip()
        sym_name = _KEY_ALIASES.get(raw.lower(), raw)
        keysym = XK.string_to_keysym(sym_name)
        if not keysym and len(sym_name) == 1:
            keysym = ord(sym_name)
        if not keysym:
            raise ValueError(f"无法解析按键 keysym: {key!r}")
        keycode = dpy.keysym_to_keycode(keysym)
        if not keycode:
            raise ValueError(f"当前隔离键位映射缺失 keycode: {key!r} (keysym={keysym})")
        return int(keycode)

    def press(self, key: str) -> None:
        with self._guard_display() as dpy:
            kc = self._resolve_keycode(dpy, key)
            xtest.fake_input(dpy, X.KeyPress, kc)
            xtest.fake_input(dpy, X.KeyRelease, kc)
            dpy.sync()

    def hotkey(self, *keys: str) -> None:
        if not keys:
            return
        with self._guard_display() as dpy:
            keycodes = [self._resolve_keycode(dpy, k) for k in keys]
            for kc in keycodes:
                xtest.fake_input(dpy, X.KeyPress, kc)
            dpy.sync()
            for kc in reversed(keycodes):
                xtest.fake_input(dpy, X.KeyRelease, kc)
            dpy.sync()

    def typewrite(self, text: str) -> None:
        with self._guard_display() as dpy:
            for ch in str(text):
                kc = self._resolve_keycode(dpy, ch)
                xtest.fake_input(dpy, X.KeyPress, kc)
                xtest.fake_input(dpy, X.KeyRelease, kc)
            dpy.sync()

    def close(self) -> None:
        with self._lock:
            self._reset_display()


def get_isolated_x11_backend(display_name: str) -> IsolatedX11Backend:
    """获取按 `DISPLAY` 名称复用的 `IsolatedX11Backend` 单例。"""
    key = str(display_name).strip()
    with _CACHE_LOCK:
        inst = _BACKEND_CACHE.get(key)
        if inst is None:
            inst = IsolatedX11Backend(key)
            _BACKEND_CACHE[key] = inst
        return inst


__all__ = ["IsolatedX11Backend", "close_xlib_display_safely", "get_isolated_x11_backend"]
