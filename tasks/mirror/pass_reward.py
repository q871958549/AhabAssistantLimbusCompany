"""Read the pass level-up overlay separately from the reward it follows. No input."""

import numpy as np


def settling(first: tuple, second: tuple) -> bool:
    """Allow only the small downward animation into the normal 1440p checkmark."""
    x, y = map(int, first)
    u, v = map(int, second)
    return (
        abs(x - 1234) <= 3
        and 930 <= y <= 934
        and abs(u - 1233) <= 2
        and abs(v - 940) <= 2
        and abs(u - x) <= 3
        and 6 <= v - y <= 11
    )


def levelup_dialog(shot, recognize, *, full_farm: bool = False) -> bool:
    """The moving path requires the same completed farm and both pass labels on all three frames."""
    size = getattr(shot, "size", None)
    if not isinstance(size, tuple) or len(size) != 2 or (full_farm and size != (2560, 1440)):
        return False
    width, height = size
    if height < 720 or abs(width / height - 16 / 9) > 0.02:
        return False
    res = recognize(np.asarray(shot.convert("RGB")))
    boxes, txts, scores = (getattr(res, field, None) for field in ("boxes", "txts", "scores"))
    if boxes is None or txts is None or scores is None or not len(boxes) == len(txts) == len(scores):
        return False
    anchors = {
        "通行证等级提升": (1100, 450, 1460, 555),
        "通行证等级": (780, 580, 1450, 730),
        "通行证经验": (780, 580, 1450, 730),
        "确认": (1200, 890, 1420, 995),
    }
    if full_farm:
        anchors.update(
            {
                "探索完成": (300, 175, 650, 330),
                "5层[HARD]": (375, 812, 575, 875),
                "总进度": (330, 900, 620, 1020),
                "100%": (330, 1020, 620, 1150),
            }
        )
    seen = set()
    for box, raw, score in zip(boxes, txts, scores, strict=True):
        text = str(raw or "").replace(" ", "")
        score = float(score or 0)
        if (full_farm or score >= 0.60) and any(
            t in text for t in ("获得奖励", "探索结束奖励", "放弃", "取消", "是否", "购买", "狂气", "退出游戏")
        ):
            return False
        if text not in anchors:
            continue
        if text in seen or not 0.85 <= score <= 1 or not len(box):
            return False
        x = sum(p[0] for p in box) / len(box) * 2560 / width
        y = sum(p[1] for p in box) / len(box) * 1440 / height
        x1, y1, x2, y2 = anchors[text]
        if not (x1 <= x <= x2 and y1 <= y <= y2):
            return False
        seen.add(text)
    if full_farm:
        return seen == anchors.keys()
    return {"通行证等级提升", "确认"} <= seen and bool(seen & {"通行证等级", "通行证经验"})
