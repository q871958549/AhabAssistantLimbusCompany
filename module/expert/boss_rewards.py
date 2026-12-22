"""Read only previously captured victory gift panels. Never drive game input."""
from __future__ import annotations

import numpy as np

DROPS = {"即刻处刑时间": "中指规矩", "插翅虎": "为了指挥官"}


def identify_drop(frame, pack: str, read=None) -> str | None:
    """Require the actual grant, name, decisive effect and acknowledgement on this panel."""
    if pack not in DROPS or getattr(frame, "size", None) != (2560, 1440):
        return None
    try:
        if read is None:
            from module.ocr import ocr
            read = ocr.run

        # Ignore the larger encounter reward selection behind the popup.
        pixels = np.asarray(frame.convert("L"))[258:1132, 585:1973]

        def field(box, score=.94):
            x, y, r, b = box
            result = read(pixels[y:b, x:r])
            text = tuple(result.txts or ())
            if (not text or len(result.scores) != len(text)
                    or not all(score <= v <= 1 for v in result.scores)):
                return ()
            return text

        name = DROPS[pack]
        if (field((405, 29, 965, 176)) != ("获得E.G.O饰品！",)
                or field((42, 590, 423, 701), .98) != (name,)
                or field((51, 583, 404, 690), .98) != (name,)
                or field((477, 747, 918, 874), .98) != ("确认",)):
            return None
        if name == "为了指挥官":
            # Read either side of the skill icons without assigning a combat proc.
            if (field((672, 293, 1196, 346), .98) == ("弹药的技能时，触发以下效果",)
                    and field((507, 494, 1043, 545), .98) == ("拼点胜利后命中时，若目标带有",)):
                return name
            return None
        if name == "中指规矩" and field((470, 220, 1358, 485)) == (
            "打击基础技能的硬币威力+1，属于中指的人格改", "为硬币威力+2",
            "友方单位受到攻击时，下回合使全体友方单位获", "得2层攻击等级提升（每回合最多3次）",
        ):
            return name
    except Exception:
        # A native OCR backend failure must not interrupt reward dispatch.
        return None
    return None
