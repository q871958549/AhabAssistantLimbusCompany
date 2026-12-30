"""A missing numerator on the 1440p deployment page needs independent evidence."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from module.expert.noir_route import SIX_RANKS

SLOTS = tuple(i for i, rank in enumerate(SIX_RANKS) if rank)
_CENTERS = [(594 + (i % 6) * 264, 501 + (i // 6) * 397) for i in SLOTS]


def has_six(frame):
    """The single visible 6 has one small opening low down. Never infer it from '/12'."""
    if not isinstance(frame, Image.Image) or frame.size != (2560, 1440):
        return False
    area = np.asarray(frame.crop((2260, 1014, 2330, 1081)).convert("L"))
    mask = (area > 165).astype(np.uint8)
    blobs = cv2.connectedComponentsWithStats(mask)[2][1:]
    holes = cv2.connectedComponentsWithStats(1 - mask)[2][2:]
    if len(blobs) != 1 or len(holes) != 1:
        return False
    x, y, w, h, size = blobs[0]
    i, j, u, v, n = holes[0]
    return bool(
        abs(x - 32) <= 1
        and abs(y - 11) <= 1
        and 18 <= w <= 20
        and 44 <= h <= 46
        and 550 <= size <= 612
        and abs(i - 38) <= 1
        and abs(j - 39) <= 1
        and 6 <= u <= 8
        and 10 <= v <= 12
        and 62 <= n <= 85
    )


def matches(rows):
    text = "".join(row["text"].replace(" ", "").upper() for row in rows)
    if any(
        word in text for word in ("确认", "取消", "放弃", "是否", "确定", "退出游戏", "CONNECTING", "重试", "重新连接")
    ):
        return False
    for label, x, y in (
        ("参战人数", 2207, 1047),
        ("6/12", 2357, 1047),
        ("开始战斗", 2292, 1177),
        ("重置选择", 2330, 959),
    ):
        found = [r for r in rows if r["text"].replace(" ", "") == label]
        if len(found) != 1 or not _at(found[0], x, y):
            return False
    badges = [item for item in rows if item["text"] == "SELECTED"]
    return len(badges) == len(_CENTERS) and all(any(_at(r, x, y) for r in badges) for x, y in _CENTERS)


def _at(item, x, y):
    return 0.90 <= item["score"] <= 1 and abs(item["cx"] - x) <= 20 and abs(item["cy"] - y) <= 15


def read_labels(frame):
    from module.ocr import ocr

    result = ocr.run(frame.convert("RGB"))
    if (
        result.boxes is None
        or not result.txts
        or len(result.boxes) != len(result.txts)
        or len(result.scores or ()) != len(result.txts)
    ):
        return []
    return [
        dict(text=str(t), score=float(score), cx=float(center[0]), cy=float(center[1]))
        for t, score, center in zip(result.txts, result.scores, np.mean(result.boxes, axis=1), strict=True)
    ]


def verified(frame):
    return has_six(frame) and matches(read_labels(frame))
