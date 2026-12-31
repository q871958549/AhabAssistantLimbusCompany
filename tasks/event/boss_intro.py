"""Match the pre-check text and the positions of controls in a boss introduction."""

import numpy as np

MOTH_QUESTION = ("让哪位罪人触碰黑影？", "暴怒不利")


def matches(frame: np.ndarray, heading: object, expected: tuple[str, str]) -> bool:
    """Match the complete mid-fight narration before the portrait panel opens."""
    from module.ocr import ocr

    boxes = np.asarray(getattr(heading, "boxes", None), dtype=float)
    if boxes.shape != (2, 4, 2) or not np.isfinite(boxes).all():
        return False
    bounds = np.column_stack((boxes.min(axis=1), boxes.max(axis=1)))
    moth = expected == MOTH_QUESTION
    title_box = [240, 161, 605, 202] if moth else [259, 162, 585, 201]
    if np.max(np.abs(bounds - [[378, 68, 560, 116], title_box])) > 10:
        return False
    if moth and frame[548:828, 1499:2285].max() >= 25:
        return False
    title, affinity = expected
    for patch, word in (
        (frame[235:324, 1176:1264], "REC"),
        (frame[242:342, 1800:2050], affinity),
        (frame[330:453, 1600:2150], title),
    ):
        line = ocr.run(patch)
        if tuple(line.txts or ()) != (word,) or len(line.scores or ()) != 1 or not 0.95 <= float(line.scores[0]) <= 1:
            return False
    story = ocr.run(frame[645:954, 129:1313])
    lines = tuple(story.txts or ())
    if moth:
        # The middle line wraps at the edge of this 1440p crop. Both captures read it at .937.
        return (
            lines
            == (
                "在那形如火焰的飞蛾中心，一道黑影缠绕其中。",
                "它的形态模糊且变幻莫测...但隐隐约约能知道，那黑影就是蛾的核",
                "如果能将其剥离，或许可以暂时熄灭火焰。",
            )
            and len(story.scores or ()) == 3
            and all(lo <= float(v) <= 1 for lo, v in zip((0.95, 0.93, 0.95), story.scores))
        )
    return (
        len(lines) == len(story.scores or ()) == 3
        and all(0.95 <= float(s) <= 1 for s in story.scores)
        and lines[0].removesuffix("。") == "克罗默深深地喘着气。或许正是她成为那副姿态的代价"
        and lines[1] == "她的姿势凌乱，眼神则不知凝视着何方。"
        and lines[2] == "克罗默已经精神涣散，如今正是给她致命一击的时机。"
    )
