"""The chicken dance can lead to the needle story and its 14/16 receipt."""

import re
from collections.abc import Callable

from PIL import Image


def dance_story(text: str) -> bool:
    return bool(
        re.fullmatch(
            r"闪耀的灯光照射着一片嘈杂的地方。似乎正在举办一场鸡群的舞会这是探戈啊。"
            r"看着它们那像是跳舞又像是摔跤?的动作，注意到其中一只鸡身上流出了酱汁。它似乎并没有注意到这一点",
            text,
        )
    )


class NeedleReceipt:
    """Only allow a second pair of ordinary frames after two dark arrow samples."""

    def __init__(self, story: tuple[int, int, float] | None):
        self.story = story
        self.previous: Image.Image | None = None
        self.dark_clock: int | None = None

    def ready(
        self,
        frame: Image.Image,
        floor: int,
        iteration: int,
        idle_ticks: int,
        now: float,
        read_roll: Callable,
        receipt: Callable,
    ) -> bool:
        if (
            not self.story
            or self.story[0] != floor
            or not 0 <= now - self.story[2] <= 180
            or iteration != idle_ticks
            or not 24 <= iteration <= 27
            or not hasattr(frame, "save")
        ):
            return False
        if iteration == 24 or (iteration == 26 and self.dark_clock is not None):
            self.previous = frame
            return False
        first, self.previous = self.previous, None
        if first is None or first is frame or iteration not in (25, 27):
            return False
        if iteration == 27:
            if self.dark_clock is None:
                return False
            # Both ordinary captures must be later than the dark pair, not a stale replay.
            fresh = read_roll(first)
            if (
                not fresh
                or fresh[:2] != ("14", "16")
                or type(fresh[2]) is not int
                or not 0 < fresh[2] - self.dark_clock <= 100
            ):
                return False
        if receipt(first, frame, self.story[1]):
            return True
        if iteration == 25 and first.size == frame.size == (2560, 1440):
            # F2 REC 24.02 and 24.15 both lacked the blinking triangle.
            # They cannot count toward the mandatory two-frame receipt.
            a, b = read_roll(first), read_roll(frame)
            if (
                all(r and r[:2] == ("14", "16") and type(r[2]) is int and r[3] is False for r in (a, b))
                and self.story[1] < a[2]
                and 0 < b[2] - a[2] <= 100
            ):
                self.dark_clock = b[2]
        return False
