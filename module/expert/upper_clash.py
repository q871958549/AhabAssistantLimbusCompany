"""Independent 1440p read of the projected upper skill's clash ribbon."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np


def projected_warning(frame: np.ndarray, x: float, read: Callable[[np.ndarray], str]) -> bool:
    """Return true only for the complete red warning, never for an unreadable patch."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.shape != (1440, 2560, 3)
        or frame.dtype != np.uint8
        or not np.isfinite(x)
    ):
        return False
    # In the first three lanes the raised icon moves 20–63 px right
    # relative to the usual ribbon projection. F5 T11/T13: (839, 975, 1111).
    cx = round(1280 + 0.84 * (x - 1280) + 29)
    matrix = cv2.getRotationMatrix2D((cx, 1128), -25.0, 1.0)
    matrix[:, 2] += np.array((44 - cx, 12 - 1128))
    strip = cv2.warpAffine(frame, matrix, (88, 24))
    b, g, r = cv2.split(strip.astype(np.float32))
    # Saturated red strokes differ from both the orange skill rim and the
    # arena. Limit OCR to four separate glyphs with clear upper/lower margins.
    red = np.clip(r - 2.2 * np.maximum(g, b), 0, 255)
    ink = red > 125
    # The confirmed warnings covered 558–621 pixels with 6.17–6.33
    # horizontal transitions per row. A solid red background is not text.
    if (
        not 425 <= ink.sum() <= 750
        or ink[:3].sum() + ink[-3:].sum() > 35
        or any(block.sum() < 75 for block in np.split(ink[:, 12:76], 4, axis=1))
        or np.count_nonzero(ink[:, 1:] != ink[:, :-1]) < 4 * len(ink)
    ):
        return False
    mask = (255 - np.clip(red * 1.45, 0, 255)).astype(np.uint8)
    enlarged = cv2.resize(mask, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    patch = cv2.copyMakeBorder(enlarged, 18, 18, 28, 28, cv2.BORDER_CONSTANT, value=255)
    return "".join(read(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)).split()) == "绝对劣势"
