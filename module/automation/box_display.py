"""Game-specific isolated capture and an allowlist of navigation-only controls."""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import cv2
import numpy as np

from module.automation.input_handlers.isolated_x11 import get_isolated_x11_backend

# Coordinates are in the same 1280x720 reference as the scanner.
LEFT = {(901, 643), (823, 643), (1198, 183), (539, 59), (440, 59), (83, 47), (66, 59)}
LEFT.update((x, 192 + 61 * y) for x in (68, 136) for y in range(6))
CARDS = {(250 + 137 * x, 155 + 192 * y) for x in range(6) for y in range(3)}


class BoxDisplay:
    def __init__(self, display: str, owns: Callable[[], bool]):
        if display not in {f":{n}" for n in range(2, 10)} or not owns():
            raise RuntimeError("未确认独立窗口")
        self.owns = owns
        self.display = display
        self.backend = get_isolated_x11_backend(display)
        os.environ["AALC_ISOLATED_DISPLAY"] = display
        from module.game_and_screen import screen

        if not screen.init_handle():
            raise RuntimeError("无可用的游戏窗口")
        self.screen = screen
        self.rect = self.screen.handle.rect(True)
        x, y, x2, y2 = self.rect
        if (x, y) != (0, 0) or x2 < 1280 or x2 * 9 != y2 * 16:
            raise RuntimeError("游戏窗口位置或比例不符")

    def check(self) -> None:
        if (
            not self.owns()
            or os.getenv("AALC_ISOLATED_DISPLAY") != self.display
            or self.rect != self.screen.handle.rect(True)
        ):
            raise RuntimeError("独立窗口已变化")

    def capture(self) -> np.ndarray:
        self.check()
        image = self.screen.handle.capture_window_image()
        if image is None or image.size != self.rect[2:]:
            raise RuntimeError("游戏画面尺寸不符")
        return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    def click(self, x: int, y: int, button: int) -> None:
        if button != 1 or (x, y) not in LEFT:
            raise ValueError("非导航操作")
        self.check()
        self.backend.click(round(x * self.rect[2] / 1280), round(y * self.rect[3] / 720), button=button)

    def hold_card(self, x: int, y: int, opened: Callable[[], bool]) -> bool:
        """Only hold over art. The gap at x=1034 is outside both the list and the detail controls."""
        if (x, y) not in CARDS:
            raise ValueError("仅允许长按已定位的人格图像")
        _, _, width, height = self.rect
        pos = (round(x * width / 1280), round(y * height / 720))
        self.check()
        self.backend.moveTo(*pos)
        time.sleep(0.1)
        self.check()
        if self.backend.position() != pos:
            raise RuntimeError("独立窗口光标已变化")
        try:
            self.backend.mouseDown(button=1)
            time.sleep(0.75)
            for _ in range(5):
                self.check()
                if opened():
                    return True
                time.sleep(0.16)
            return False
        finally:
            # Move before releasing even if capture failed. Never use click() for this.
            try:
                self.backend.moveTo(round(1034 * width / 1280), round(580 * height / 720))
                time.sleep(0.12)
            finally:
                self.backend.mouseUp(button=1)
