"""Parse Schemacraft terminal result, pass advancement and retry receipts."""

from __future__ import annotations

import re

from module.navigation.page_graph import normalize
from module.navigation.schema_types import Observation, Word


def result_page(words: tuple[Word, ...], tokens: set[str], joined: str) -> Observation | None:
    # The progress reads 5/5 on a final boss defeat too. Require the actual
    # failure stage and number of defeated bosses, never infer a win from XP.
    loss = next(
        (
            m[1]
            for w in words
            if w.x < 900
            and abs(w.y - 167) < 33
            and w.score > 0.90
            and (m := re.fullmatch(r"构筑失败·失败关卡[-－]第([1-5])图式.*遭遇战", normalize(w.text)))
        ),
        None,
    )
    if "构筑失败" in joined and "构筑成功" in joined:
        return Observation("blocked", words)
    if "通行证等级提升" in tokens:
        if (
            {"最终战斗结果", "图式进度", "图式构筑通行证", "每周经验上限"} <= tokens
            and ({"构筑成功", "5/5"} <= tokens or (loss and loss + "/5" in tokens))
            and "图式构筑通行证经验+" in joined
            and "重新开始" not in joined
            and any(w.text == "通行证等级提升" and abs(w.x - 1280) < 35 and abs(w.y - 566) < 25 for w in words)
            and any(w.text == "图式构筑通行证" and abs(w.x - 1170) < 65 and abs(w.y - 723) < 25 for w in words)
            and all(
                (abs(w.x - 1306) < 43 and abs(w.y - 1025) < 22) or (abs(w.x - 2236) < 45 and abs(w.y - 1319) < 28)
                for w in words
                if "确认" in w.text
            )
            and sum(w.text == "确认" and w.score > 0.93 and abs(w.y - 1025) < 22 for w in words) == 1
        ):
            return Observation("pass_up", words)
        return Observation("blocked", words)
    elif (
        loss
        and {"最终战斗结果", "图式进度", loss + "/5", "战斗次数", "伤害记录", "确认"} <= tokens
        and f"头目遭遇战{int(loss) - 1}次" in joined
        and joined.count("确认") == 1
        and not any(v in joined for v in ("重新开始", "重试", "确定"))
        and any(w.text == "确认" and abs(w.x - 2236) < 45 and abs(w.y - 1319) < 28 for w in words)
    ):
        for w in words:
            if (
                w.score > 0.93
                and abs(w.x - 611) < 80
                and w.y < 150
                and (m := re.fullmatch(r"图式构筑通行证经验[+]([0-9]{1,4})", normalize(w.text)))
            ):
                return Observation("lost", words, "lost:" + loss + "/5+" + m[1])
        return Observation("blocked", words)
    elif (
        {"最终战斗结果", "构筑成功", "图式进度", "5/5", "战斗次数", "参与人格", "伤害记录", "确认"} <= tokens
        and "头目遭遇战5次" in joined
        and joined.count("确认") == 1
        and not any(v in joined for v in ("构筑失败", "重新开始", "重试", "确定"))
        and any(w.text == "构筑成功" and w.score > 0.93 and w.x < 280 and abs(w.y - 166) < 35 for w in words)
        and any(w.text == "5/5" and w.score > 0.95 and abs(w.x - 1799) < 45 and abs(w.y - 96) < 28 for w in words)
        and any(w.text == "确认" and abs(w.x - 2236) < 45 and abs(w.y - 1319) < 28 for w in words)
    ):
        for w in words:
            if (
                w.score > 0.93
                and abs(w.x - 611) < 80
                and w.y < 150
                and (m := re.fullmatch(r"图式构筑通行证经验[+]([0-9]{1,4})", normalize(w.text)))
            ):
                return Observation("clear", words, "5/5+" + m[1])
        return Observation("blocked", words)
    elif (
        {"战斗报告", "双方体力", "战斗记录", "友方单位阵亡", "确认", "重试"} <= tokens
        and "友方单位拼点胜利数" in joined
        and "图式构筑" in joined
        and joined.count("重试") == 1
        and joined.count("确认") == 1
        and "重新开始" not in joined
        and any(w.text == "重试" and abs(w.x - 1763) < 44 and abs(w.y - 1318) < 25 and w.score > 0.94 for w in words)
        and any(w.text == "确认" and abs(w.x - 2286) < 44 and abs(w.y - 1318) < 25 for w in words)
    ):
        counters = [
            m[1]
            for w in words
            if abs(w.x - 1936) < 48
            and abs(w.y - 1318) < 25
            and w.score > 0.85
            and (m := re.fullmatch(r"[（(]剩余([12])次[）)]", normalize(w.text)))
        ]
        return Observation("loss", words, counters[0]) if len(counters) == 1 else Observation("blocked", words)
    return None
