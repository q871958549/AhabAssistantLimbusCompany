"""Game-specific isolated capture and an allowlist of navigation-only controls."""

from __future__ import annotations

import os
from collections.abc import Callable

import cv2
import numpy as np

from module.automation.input_handlers.isolated_x11 import get_isolated_x11_backend

# Coordinates are in the same 1280x720 reference as the scanner.
LEFT = {(901, 643), (823, 643), (1198, 183), (539, 59), (440, 59), (83, 47), (66, 59)}
LEFT.update((x, 192 + 76 * y) for x in (68, 136) for y in range(6))
RIGHT = {(250 + 137 * x, 183 + 192 * y) for x in range(6) for y in range(3)}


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
        if (x, y) not in {1: LEFT, 3: RIGHT}.get(button, set()):
            raise ValueError("非导航操作")
        self.check()
        self.backend.click(round(x * self.rect[2] / 1280), round(y * self.rect[3] / 720), button=button)
