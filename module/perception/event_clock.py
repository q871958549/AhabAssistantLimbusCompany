"""Read the recorded timer only after the caller has identified the event question."""

import re

import cv2
import numpy as np


def hug_clock(frame: np.ndarray) -> int | None:
    """Require the complete clock outside the observed low-confidence background boxes."""
    from module.ocr import ocr

    timer = frame[242:322, 153:424]
    if timer.max() < 80:
        return None
    if timer.ndim == 2:
        timer = cv2.cvtColor(timer, cv2.COLOR_GRAY2RGB)
    result = ocr.run(timer)
    boxes = np.asarray(getattr(result, "boxes", None), dtype=float)
    if (len(result.txts or ()) != 2 or result.txts[1] not in ("号", "140", "0号") or len(result.scores or ()) != 2
            or not .95 <= float(result.scores[0]) <= 1 or not 0 < float(result.scores[1]) <= .75
            or boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all()):
        return None
    bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
    layouts = {
        "号": [[27, 25, 218, 56], [243, 62, 259, 75]],
        "140": [[22, 26, 212, 56], [236, 58, 261, 76]],
        "0号": [[15, 22, 205, 53], [195, 55, 212, 69]],
    }
    suffix = result.txts[1]
    if np.max(np.abs(bounds - layouts[suffix])) > (6 if suffix == "号" else 3):
        return None
    stamp = re.fullmatch(r"00:00:([0-5][0-9]):([0-9]{2})", result.txts[0])
    if not stamp:
        return None
    # When the scenery looks numeric, check both independent full-width crops.
    strips = [frame[219:324, 140:391]]
    if suffix != "号":
        strips.append(frame[232:308, 168:397])
    for strip in strips:
        clean = ocr.run(cv2.cvtColor(strip, cv2.COLOR_GRAY2RGB) if strip.ndim == 2 else strip)
        if (tuple(clean.txts or ()) != (stamp[0],) or len(clean.scores or ()) != 1
                or not .95 <= float(clean.scores[0]) <= 1):
            return None
    return int(stamp[1]) * 100 + int(stamp[2])
