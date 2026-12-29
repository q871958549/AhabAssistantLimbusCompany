"""Linux 前台输入，复用上游的交互门和列表滚动手势。"""

import os
import random
import shutil
import subprocess
import time
from typing import overload

import pyperclip

from module.config import cfg
from module.logger import log
from module.platform_compat import get_isolated_x11_display, is_wayland_session
from utils.singletonmeta import SingletonMeta

from ...game_and_screen import screen
from . import AbstractInput
from .scroll_swipe import build_windows_scroll_swipe_plan

if os.environ.get("DISPLAY"):
    import pyautogui

    pyautogui.FAILSAFE = False
else:
    pyautogui = None


def deactivate_linux_ime() -> bool:
    """在发送游戏按键前切换为英文状态，避免中文输入法拦截按键（隔离模式下严禁触碰宿主输入法）。"""
    if get_isolated_x11_display():
        return False
    try:
        if fcitx5_remote := shutil.which("fcitx5-remote"):
            proc = subprocess.run(
                [fcitx5_remote, "--check", "-c"],
                capture_output=True,
                text=True,
                check=False,
                timeout=0.5,
            )
            return proc.returncode == 0
        if fcitx_remote := shutil.which("fcitx-remote"):
            proc = subprocess.run(
                [fcitx_remote, "-c"],
                capture_output=True,
                text=True,
                check=False,
                timeout=0.5,
            )
            return proc.returncode == 0
        if ibus := shutil.which("ibus"):
            query = subprocess.run(
                [ibus, "engine"],
                capture_output=True,
                text=True,
                check=False,
                timeout=0.5,
            )
            engine = query.stdout.strip() if query.returncode == 0 else ""
            if engine and not engine.startswith("xkb:"):
                switch = subprocess.run(
                    [ibus, "engine", "xkb:us::eng"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=0.5,
                )
                return switch.returncode == 0
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug(f"切换英文输入状态失败: {exc}")
    return False


class LinuxInput(AbstractInput, metaclass=SingletonMeta):
    """Linux 仅支持前台操作。backend 提供鼠标、键盘的同一坐标空间。"""

    @property
    def backend(self):
        if iso_display := get_isolated_x11_display():
            from .isolated_x11 import get_isolated_x11_backend

            return get_isolated_x11_backend(iso_display)
        if is_wayland_session():
            from .wayland_backend import portal_backend

            return portal_backend
        if pyautogui is None:
            raise RuntimeError("Linux 前台输入需要 X11 会话和 DISPLAY")
        return pyautogui

    def prepare(self) -> None:
        if get_isolated_x11_display():
            self.backend.prepare(screen.handle.input_monitors())
            return
        if is_wayland_session():
            self.backend.prepare(screen.handle.input_monitors())
            screen.handle.setForeground()
        else:
            self.backend
        deactivate_linux_ime()

    @staticmethod
    def _default_blank_coordinate() -> tuple[int, int]:
        """返回远离屏幕角落与桌面顶部面板的安全游戏内空白坐标（1440p 基准缩放）。"""
        scale = max(cfg.set_win_size, 720) / 1440
        return (round(40 * scale), round(320 * scale))

    @staticmethod
    def _window_is_ready() -> bool:
        """窗口重建、冷启动或最小化期间不允许向桌面注入输入。"""
        try:
            left, top, right, bottom = screen.handle.rect(True)
        except Exception as error:
            log.debug(f"读取 Linux 游戏窗口区域失败，跳过输入: {error}")
            return False
        if right <= left or bottom <= top:
            return False
        if getattr(screen.handle, "_hwnd", 0) != 0 and getattr(screen.handle, "isMinimized", False) is True:
            log.debug("检测到游戏窗口已最小化，跳过桌面点击并尝试恢复窗口")
            restore = getattr(screen.handle, "restore", None)
            if callable(restore):
                try:
                    restore(activate=True)
                except Exception:
                    pass
            return False
        return True

    @overload
    def pos_offset(self, x: int, y: int) -> tuple[int, int]: ...
    @overload
    def pos_offset(self, pos: tuple[int, int]) -> tuple[int, int]: ...

    def pos_offset(self, *args) -> tuple[int, int]:
        if len(args) == 2:
            x, y = args
        elif len(args) == 1 and isinstance(args[0], tuple):
            x, y = args[0]
        else:
            raise ValueError("pos_offset 接受两个整数参数或一个包含两个整数的元组")
        real_x, real_y, _, _ = screen.handle.rect(True)
        return x + real_x, y + real_y

    @staticmethod
    def _clamp_to_active_monitor(x, y) -> tuple[int, int]:
        """将绝对坐标限制在游戏所在显示器范围内，防止边缘拖拽越界触发 Wayland portal 报错。"""
        ix, iy = int(x), int(y)
        if getattr(screen.handle, "_hwnd", 0) == 0:
            return ix, iy
        try:
            mon_left, mon_top, mon_right, mon_bottom = screen.handle.monitor_info["Monitor"]
        except Exception:
            return ix, iy
        if mon_right <= mon_left or mon_bottom <= mon_top:
            return ix, iy
        return (
            max(mon_left, min(ix, mon_right - 1)),
            max(mon_top, min(iy, mon_bottom - 1)),
        )

    def get_mouse_position(self) -> tuple[int, int]:
        try:
            x, y = self.backend.position()
            return int(x), int(y)
        except Exception:
            log.debug("获取鼠标位置失败，返回 (0, 0)")
            return (0, 0)

    def mouse_click(self, x, y, times=1, move_back=False) -> bool:
        if not self._window_is_ready():
            return False
        previous = self.get_mouse_position() if move_back else None
        log.debug(f"点击位置:({x},{y})", stacklevel=2)
        x, y = self._clamp_to_active_monitor(*self.pos_offset(x, y))
        for _ in range(times):
            self.backend.click(x, y)
        if previous is not None:
            self.mouse_move(previous)
        self.wait_pause()
        return True

    def mouse_hold_playback(self, display, confirm, still_playing) -> float:
        """Use only the original isolated server. Release before any other input."""
        from .isolated_x11 import get_isolated_x11_backend

        if not display or display != get_isolated_x11_display() or self.is_pause or not self._window_is_ready():
            return 0.
        backend = get_isolated_x11_backend(display)
        origin = (2100, 36)
        target = self.pos_offset(*origin)

        def safe():
            return (not self.is_pause and not (self._stop_event and self._stop_event.is_set())
                    and display == get_isolated_x11_display() and self._window_is_ready()
                    and target == self.pos_offset(*origin) == self._clamp_to_active_monitor(*target))

        if not safe() or not confirm() or not safe():
            return 0.
        backend.moveTo(*target)
        if backend.position() != target or not safe() or not still_playing() or not safe():
            return 0.
        start = time.monotonic()
        try:
            backend.mouseDown()
            while time.monotonic() - start < 2.4 and safe() and backend.position() == target:
                if self._stop_event is None:
                    time.sleep(.08)
                elif self._stop_event.wait(.08):
                    break
                if not safe() or not still_playing():
                    break
        finally:
            backend.mouseUp()
        duration = time.monotonic() - start
        self.wait_pause()
        return duration

    def mouse_click_settled(self, x: int, y: int, *, isolated: str | None = None,
                            expires: float | None = None) -> bool:
        """A short single click for a hover-sensitive card on the isolated server."""
        from module.my_error.my_error import ScriptStopInterrupt

        display = get_isolated_x11_display()
        if expires is not None and (not isolated or time.monotonic() >= expires):
            return False
        if isolated is not None and (not isolated or display != isolated):
            return False
        if not display:
            return super().mouse_click_settled(x, y)
        if self.is_pause or not self._window_is_ready():
            return False
        from .isolated_x11 import get_isolated_x11_backend

        def delay(seconds):
            if self._stop_event is None:
                time.sleep(seconds)
            elif self._stop_event.wait(seconds):
                raise ScriptStopInterrupt("用户手动急停")

        backend = get_isolated_x11_backend(display)
        point = self.pos_offset(x, y)
        if point != self._clamp_to_active_monitor(*point):
            return False
        backend.moveTo(*point)
        # Keep the cursor in place through the hover animation. A normal
        # click can finish while the wheel is still highlighting the card.
        delay(.18)
        if (self.is_pause or display != get_isolated_x11_display() or not self._window_is_ready()
                or (expires is not None and time.monotonic() >= expires)
                or point != self.pos_offset(x, y) or backend.position() != point):
            return False
        try:
            backend.mouseDown()
            delay(.10)
        finally:
            backend.mouseUp()
        self.wait_pause()
        return True

    def mouse_drag_verified(self, start: tuple[int, int], target: tuple[int, int], check, preview) -> bool:
        """Only the isolated server can hold a reversible targeting preview under the input lock."""
        from .isolated_x11 import get_isolated_x11_backend

        display = get_isolated_x11_display()
        if not display or self.is_pause or not self._window_is_ready():
            return False
        backend = get_isolated_x11_backend(display)
        origin, end = self.pos_offset(*start), self.pos_offset(*target)

        def safe() -> bool:
            return (display == get_isolated_x11_display() and self._window_is_ready() and not self.is_pause
                    and not (self._stop_event and self._stop_event.is_set())
                    and origin == self.pos_offset(*start) == self._clamp_to_active_monitor(*origin)
                    and end == self.pos_offset(*target) == self._clamp_to_active_monitor(*end))

        if not safe() or check() is not True or not safe():
            return False
        backend.moveTo(*origin)
        if backend.position() != origin or not safe():
            return False
        commit = False
        try:
            backend.mouseDown()
            if not safe():
                return False
            backend.moveTo(*end)
            commit = (backend.position() == end and safe() and preview() is True
                      and backend.position() == end and safe())
        finally:
            try:
                if not commit:
                    backend.moveTo(*origin)
            finally:
                backend.mouseUp()
        return commit

    def mouse_drag_tracked(self, display: str, start: tuple[int, int], lift: tuple[int, int],
                           park: tuple[int, int], source, locate, preview) -> bool:
        """Hover before grabbing. Resolve the destination only after camera motion settles."""
        from .isolated_x11 import get_isolated_x11_backend

        def safe() -> bool:
            return bool(display and display == get_isolated_x11_display() and not self.is_pause
                        and not (self._stop_event and self._stop_event.is_set()) and self._window_is_ready())

        if not safe():
            return False
        backend = get_isolated_x11_backend(display)
        origin = self.pos_offset(*start)

        def valid(point: tuple[int, int]) -> bool:
            dest = self.pos_offset(*point)
            return (safe() and origin == self.pos_offset(*start) == self._clamp_to_active_monitor(*origin)
                    and dest == self._clamp_to_active_monitor(*dest))

        def settled(point: tuple[int, int], seconds: float) -> bool:
            if seconds:
                if self._stop_event is None:
                    time.sleep(seconds)
                elif self._stop_event.wait(seconds):
                    return False
            return valid(point) and backend.position() == self.pos_offset(*point)

        if not all(valid(p) for p in (start, lift, park)):
            return False
        backend.moveTo(*origin)
        if not settled(start, .45) or source() is not True or not settled(start, 0):
            return False
        commit = False
        try:
            backend.mouseDown()
            # Moving in the press frame pans the camera instead of lifting the card.
            if not settled(start, .14):
                return False
            backend.moveTo(*self.pos_offset(*lift), duration=.16)
            if not settled(lift, .55):
                return False
            target = locate()
            if target is None or not settled(lift, 0) or not valid(target):
                return False
            backend.moveTo(*self.pos_offset(*target), duration=.20)
            commit = settled(target, .50) and preview() is True and settled(target, 0)
        finally:
            try:
                if not commit:
                    backend.moveTo(*origin, duration=.22)
                    time.sleep(.12)
            finally:
                backend.mouseUp()
        if commit and valid(park):
            backend.moveTo(*self.pos_offset(*park))
            return settled(park, .70)
        return False

    def _drag_path(self, plan, settle_duration=0, move_back=True) -> None:
        """移到起点后再按下；途中失败也释放已按下的按钮。"""
        if not self._window_is_ready() or not plan:
            return
        previous = self.get_mouse_position() if move_back else None
        clamped_plan = [(self._clamp_to_active_monitor(*point), duration) for point, duration in plan]
        backend = self.backend
        backend.moveTo(*clamped_plan[0][0])
        try:
            backend.mouseDown()
            for point, duration in clamped_plan[1:]:
                backend.moveTo(*point, duration=duration)
            if settle_duration:
                time.sleep(settle_duration)
        finally:
            backend.mouseUp()
        if previous is not None:
            self.mouse_move(previous)

    def mouse_drag_down(self, x, y, reverse=1, move_back=True) -> None:
        distance = int(300 * cfg.set_win_size / 1080 * reverse)
        self._drag_path(
            [(self.pos_offset(x, y), 0), (self.pos_offset(x, y + distance), 0.4)],
            move_back=move_back,
        )

    def mouse_drag(self, x, y, drag_time=0.1, dx=0, dy=0, move_back=True) -> None:
        self._drag_path(
            [(self.pos_offset(x, y), 0), (self.pos_offset(x + dx, y + dy), drag_time)],
            settle_duration=max(0.5, drag_time * 0.3),
            move_back=move_back,
        )

    def mouse_swipe_for_scroll(self, x, y, duration=0.3, dx=0, dy=0, move_back=True) -> None:
        raw_plan, settle_duration = build_windows_scroll_swipe_plan(x, y, dx, dy, duration)
        plan = [(self.pos_offset(*point), move_duration) for point, move_duration in raw_plan]
        self._drag_path(plan, settle_duration=settle_duration, move_back=move_back)

    def mouse_scroll_at(self, x, y, direction: int = -3) -> bool:
        """Keep the pointer move and wheel under the same interaction lock."""
        if not self._window_is_ready():
            return False
        self.mouse_move(self.pos_offset(x, y))
        return self.mouse_scroll(direction)

    def mouse_scroll(self, direction: int = -3) -> bool:
        if not self._window_is_ready():
            return False
        self.backend.scroll(direction)
        return True

    def mouse_click_blank(
        self,
        coordinate: tuple[int, int] | None = None,
        times: int = 1,
        move_back: bool = False,
    ) -> bool:
        if not self._window_is_ready():
            return False
        if (
            not get_isolated_x11_display()
            and getattr(screen.handle, "_hwnd", 0) != 0
            and getattr(screen.handle, "isActive", True) is False
        ):
            log.debug("游戏窗口未处于前台，跳过空白点击以避免误触桌面/开始菜单")
            set_fg = getattr(screen.handle, "setForeground", None)
            if callable(set_fg):
                try:
                    set_fg()
                except Exception:
                    pass
            return False
        if coordinate is None:
            base_x, base_y = self._default_blank_coordinate()
            x = base_x + random.randint(-8, 8)
            y = base_y + random.randint(-8, 8)
        else:
            x = coordinate[0] + random.randint(0, 10)
            y = coordinate[1] + random.randint(0, 10)
        return self.mouse_click(x, y, times=times, move_back=move_back)

    def mouse_to_blank(
        self,
        coordinate: tuple[int, int] | None = None,
        move_back: bool = False,
    ) -> None:
        if not self._window_is_ready():
            return
        if coordinate is None:
            coordinate = self._default_blank_coordinate()
        previous = self.get_mouse_position() if move_back else None
        self.mouse_move(self.pos_offset(*coordinate))
        if previous is not None:
            self.mouse_move(previous)

    def mouse_move(self, coordinate=(1, 1)) -> None:
        """移动到屏幕绝对坐标。"""
        x, y = self._clamp_to_active_monitor(coordinate[0], coordinate[1])
        self.backend.moveTo(x, y)
        self.wait_pause()

    def mouse_drag_link(self, position: list, drag_time=0.1, move_back=False) -> None:
        self._drag_path([(self.pos_offset(*pos), drag_time) for pos in position], move_back=move_back)

    def key_press(self, key):
        if not self._window_is_ready():
            return
        if not get_isolated_x11_display():
            if getattr(screen.handle, "_hwnd", 0) != 0 and getattr(screen.handle, "isActive", True) is False:
                set_fg = getattr(screen.handle, "setForeground", None)
                if callable(set_fg):
                    try:
                        set_fg()
                    except Exception:
                        pass
            deactivate_linux_ime()
        self.backend.press(key)

    def input_text(self, text: str):
        if not text:
            log.warning("未提供要粘贴的文本")
            return
        if not self._window_is_ready():
            return
        isolated = get_isolated_x11_display()
        if isolated and isolated != ":0" and shutil.which("xclip"):
            try:
                proc = subprocess.run(
                    ["xclip", "-i", "-selection", "clipboard"],
                    input=text.encode("utf-8"),
                    env={**os.environ, "DISPLAY": isolated},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                    check=False,
                )
                if proc.returncode == 0:
                    time.sleep(0.1)
                    self.backend.hotkey("ctrl", "v")
                    return
            except Exception:
                pass
        try:
            pyperclip.copy(text)
        except Exception:
            self.backend.typewrite(text)
            return
        self.backend.hotkey("ctrl", "v")
