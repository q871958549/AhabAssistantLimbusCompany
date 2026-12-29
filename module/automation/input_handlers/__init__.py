import threading
from time import time

from module.logger import log
from module.my_error.my_error import ScriptStopInterrupt


class AbstractInput:
    """输入接口类，定义输入方法的抽象接口

    Tips: 有特殊需求写在对应方法描述中
    """

    def __init__(self) -> None:
        self.is_pause: bool = False
        self.restore_time: float | None = None
        self._stop_event: threading.Event | None = None
        self._pause_event = threading.Event()
        self._pause_event.set()

    def bind_stop_event(self, stop_event: threading.Event) -> None:
        """绑定急停事件，确保暂停等待可被急停立即唤醒。"""
        self._stop_event = stop_event

    def _get_pause_event(self) -> threading.Event:
        event = getattr(self, "_pause_event", None)
        if event is None:
            event = threading.Event()
            if not self.is_pause:
                event.set()
            self._pause_event = event
        return event

    def set_pause(self) -> None:
        """
        设置暂停状态
        """
        self.is_pause = not self.is_pause  # 设置暂停状态
        pause_event = self._get_pause_event()
        if self.is_pause:
            pause_event.clear()
            msg = "操作将在下一次点击时暂停"
        else:
            pause_event.set()
            msg = "继续操作"
        log.info(msg)

    def clear_pause_for_stop(self) -> None:
        """急停时静默解除暂停并立即唤醒 wait_pause。"""
        self.is_pause = False
        self._get_pause_event().set()

    def wait_pause(self) -> None:
        """
        当处于暂停状态时阻塞等待；收到继续或急停信号时立即响应。
        """
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None and stop_event.is_set():
            raise ScriptStopInterrupt("用户手动急停")
        pause_logged = False
        pause_event = self._get_pause_event()
        while self.is_pause:
            if not pause_logged:
                log.info("AALC 已暂停")
                pause_logged = True
            pause_event.wait(timeout=0.1)
            self.restore_time = time()
            if stop_event is not None and stop_event.is_set():
                raise ScriptStopInterrupt("用户手动急停")

    def mouse_click(self, x, y, times=1, move_back=False) -> bool:
        """在指定坐标上执行点击操作

        Args:
            x (int): x坐标
            y (int): y坐标
            times (int): 点击次数
            move_back (bool): 是否在点击后将鼠标移动回原位置
        Returns:
            bool (True) : 总是返回True表示操作执行完毕
        ---
        Extra:<br>
            输出日志: "点击位置:(x,y)"
        """
        raise InterruptedError(f"未实现的输入方法 {self.__class__.__name__}.mouse_click")

    def mouse_drag_verified(self, start: tuple[int, int], target: tuple[int, int], check, preview) -> bool:
        """Optional reversible preview. Unsupported backends never start a drag."""
        return False

    def mouse_drag_tracked(self, display: str, start: tuple[int, int], lift: tuple[int, int],
                           park: tuple[int, int], source, locate, preview) -> bool:
        """A drag with a camera-dependent endpoint requires isolated input."""
        return False

    def mouse_hold_playback(self, display, confirm, still_playing) -> float:
        """Unsupported platforms cannot hold the physical desktop pointer."""
        return 0.

    def mouse_click_settled(self, x: int, y: int, *, isolated: str | None = None,
                            expires: float | None = None) -> bool:
        """移至目标，等待悬停生效后短按一次。默认沿用已有点击方式。"""
        if isolated is not None or expires is not None:
            return False
        return self.mouse_click(x, y)

    def mouse_click_blank(self, coordinate=(1, 1), times=1, move_back=False) -> bool:
        """在空白位置点击鼠标
        Args:
            coordinate (tuple): 坐标元组 (x, y)
            times (int): 点击次数
            move_back (bool): 是否在点击后将鼠标移动回原位置
        Returns:
            bool (True) : 总是返回True表示操作执行完毕
        ---
        Extra:<br>
            输出日志: "点击（1，1）空白位置"
        """
        raise InterruptedError(f"未实现的输入方法 {self.__class__.__name__}.mouse_click_blank")

    # 普通拖拽会在终点停留后再抬起，用于确实需要“拖住”的场景。
    def mouse_drag(self, x, y, drag_time=0.1, dx=0, dy=0, move_back=True) -> None:
        """鼠标从指定位置拖动到另一个位置
        Args:
            x (int): 起始x坐标
            y (int): 起始y坐标
            drag_time (float): 拖动时间
            dx (int): x方向拖动距离
            dy (int): y方向拖动距离
            move_back (bool): 是否在拖动后将鼠标移动回原位置
        """
        raise InterruptedError(f"未实现的输入方法 {self.__class__.__name__}.mouse_drag")

    def mouse_swipe_for_scroll(self, x, y, duration=0.3, dx=0, dy=0, move_back=True) -> None:
        """各输入适配器必须实现的列表滚动手势。

        手势按下后快速脱离长按判定区域，并在到达终点后立即抬起。
        此处是接口占位；实际输入由具体适配器实现。
        """
        raise InterruptedError(
            f"输入适配器 {self.__class__.__name__} 未实现 mouse_swipe_for_scroll"
        )

    def mouse_swipe_for_team_scroll(
        self, x, y, duration=0.3, dx=0, dy=0, move_back=True
    ) -> None:
        """滚动编队列表；适配器可覆盖以规避队伍拖拽判定。"""
        self.mouse_swipe_for_scroll(x, y, duration, dx, dy, move_back)

    def mouse_drag_down(self, x, y, reverse=1, move_back=True) -> None:
        """鼠标从指定位置向下拖动

        Args:
            x (int): x坐标
            y (int): y坐标
            reverse (int): 拖动方向，1表示向下，-1表示向上
            move_back (bool): 是否在拖动后将鼠标移动回原位置
        """
        raise InterruptedError(f"未实现的输入方法 {self.__class__.__name__}.mouse_drag_down")

    def mouse_drag_link(self, position: list, drag_time=0.1, move_back=False) -> None:
        """鼠标从指定位置拖动到指定位置
        Args:
            x (int): 起始x坐标
            y (int): 起始y坐标
            position (list): 目标位置列表
            drag_time (float): 拖动时间
        """
        raise InterruptedError(f"未实现的输入方法 {self.__class__.__name__}.mouse_drag_link")

    def mouse_scroll_at(self, x, y, direction: int = -3) -> bool:
        """滚动游戏窗口内的列表。无定位能力的适配器沿用原滚动方式。"""
        return self.mouse_scroll(direction)

    def mouse_scroll(self, direction: int = -3) -> bool:
        """
        进行鼠标滚动操作
        Args:
            direction (int): 滚动方向，正值表示拉近，负值表示缩小
        Returns:
            bool (True) : 表示是否支持该操作
        ---
        Extra:<br>
            如果`direction`为负数, 输出日志: "鼠标滚动滚轮，远离界面"<br>
            如果`direction`为正数, 输出日志: "鼠标滚动滚轮，拉近界面"
        """
        raise InterruptedError(f"未实现的输入方法 {self.__class__.__name__}.mouse_scroll")

    def mouse_to_blank(self, coordinate=(1, 1), move_back=False) -> None:
        """鼠标移动到空白位置，避免遮挡
        Args:
            coordinate (tuple): 坐标元组 (x, y)
            move_back (bool): 是否在移动后将鼠标移动回原位置
        ---
        Extra:<br>
            输出日志: "鼠标移动到空白，避免遮挡"
        """
        raise InterruptedError(f"未实现的输入方法 {self.__class__.__name__}.mouse_to_blank")

    def key_press(self, key: str) -> None:
        raise InterruptedError(f"未实现的输入方法 {self.__class__.__name__}.key_press")

    def input_text(self, text: str) -> None:
        raise InterruptedError(f"未实现的输入方法 {self.__class__.__name__}.input_text")
