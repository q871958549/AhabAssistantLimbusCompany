"""Pure Schemacraft route. Coordinates refer to the verified 2560 x 1440 client."""

from __future__ import annotations

import re

from module.navigation.page_graph import DANGER_KEYWORDS, normalize
from module.navigation.schema_cards import best_pack, card_action, quota, sinner_pack, sliver_marker
from module.navigation.schema_types import Action, Observation, Word


def identify(words: tuple[Word, ...], *, drive: bool = False) -> Observation:
    # Once retried, the report has a second “重试” as its attempt-history
    # heading. Remove only that label, never a possible modal or action.
    if any(w.text == "战斗报告" and w.x < 390 and w.y < 150 for w in words) and any(
        w.text in {"#2", "#3"} and 520 < w.x < 870 and abs(w.y - 168) < 24 for w in words
    ):
        words = tuple(w for w in words if not (w.text == "重试" and abs(w.x - 120) < 32 and abs(w.y - 168) < 24))
    tokens = {normalize(w.text) for w in words}
    joined = "".join(normalize(w.text) for w in words)
    stop = (
        *DANGER_KEYWORDS,
        "服务器",
        "结束正在",
        "重置已结束",
        "重新连接",
        "正在连接",
        "仍要继续",
        "中断。",
        "取消",
        "RESTART?",
        "FORFEIT",
        "OVERWRITE",
    )
    if (
        {"超出编队人数", "移除", "取消", "所选项目"} <= tokens
        and tokens & {"选择1名人格移除", "选择2名人格移除", "选择3名人格移除"}
        and "图式构筑" in joined
        and "目前的构筑力" in joined
        and "编入" in joined
        and "重新开始" not in joined
        and not any(t in joined for t in stop if t != "取消")
        and any(w.text == "移除" and abs(w.x - 1425) < 40 and abs(w.y - 1290) < 25 for w in words)
    ):
        page = "limit" if "选择1名人格移除" in tokens else "multi_limit"
    elif (
        {"休息", "有未领取的奖励", "使用泛用残片", "确认", "取消"} <= tokens
        and "仍有未使用的泛用残片" in joined
        and "领取休息奖励将会结束休息" in joined
        and "本次休息将无法再次使用" in joined
        and "仍要继续" in joined
        and "重新开始" not in joined
        and not any(t in joined for t in stop if t not in {"取消", "仍要继续"})
        and any(w.text == "确认" and abs(w.x - 1500) < 40 and abs(w.y - 919) < 22 for w in words)
    ):
        page = "rest_surplus"
    elif (
        {"暂时离开", "确认", "取消"} <= tokens
        and "暂停进行中的图式构筑" in joined
        and "返回大厅" in joined
        and "即可继续游玩" in joined
        and "重新开始" not in joined
        and not any(term in joined for term in stop if term != "取消")
        and any(w.text == "取消" and abs(w.x - 1135) < 50 and abs(w.y - 919) < 24 for w in words)
    ):
        page = "leave_dialog"
    elif (
        {"设置", "暂时离开", "放弃图式构筑", "关闭"} <= tokens
        and "剩余投掷" in joined
        and "确认" not in joined
        and not any(term in joined.replace("放弃图式构筑", "") for term in stop)
        and all(
            any(w.text == label and abs(w.x - 1280) < 42 and abs(w.y - y) < 30 and w.score > 0.95 for w in words)
            for label, y in (("暂时离开", 626), ("放弃图式构筑", 783), ("关闭", 933))
        )
    ):
        page = "settings"
    elif any(term in joined.replace("编队确认", "") for term in stop):
        page = "blocked"
    elif "熟悉又陌生的小巷" in tokens:
        # Option A contains the word "confirm" in its story. Only a separate
        # button inside the selected option can send a confirmation.
        if not (
            {"周围暗下来了。取出终端，确认一下时间吧。", "不知何处传来了音乐声。是欢快的曲调。", "某物的吠叫声。"}
            <= tokens
            and "图式构筑" in joined
            and "重新开始" not in joined
            and "代价" not in joined
            and any(
                w.text == "某物的吠叫声。" and w.score > 0.90 and 1590 < w.x < 1790 and abs(w.y - 699) < 35
                for w in words
            )
            and any(
                "最终头目" in w.text and "打击" in w.text and "傲慢" in w.text and 796 < w.y < 884 and w.x > 1630
                for w in words
            )
            and not any("未解锁" in w.text and w.y < 942 for w in words)
        ):
            return Observation("blocked", words)
        if (
            joined.count("确认") == 2
            and any(w.text == "某物的吠叫声。" and abs(w.x - 1639) < 40 for w in words)
            and any(w.text == "确认" and w.score > 0.94 and abs(w.x - 2311) < 35 and abs(w.y - 760) < 22 for w in words)
        ):
            return Observation("alley_ready", words)
        if joined.count("确认") == 1 and any(w.text == "某物的吠叫声。" and abs(w.x - 1745) < 40 for w in words):
            return Observation("alley", words)
        return Observation("blocked", words)
    elif (
        "成长：残片+3枚" in tokens
        and "构筑力" in joined
        and "编队确认" in joined
        and "持有的" in joined
        and "重新开始" not in joined
        and joined.replace("编队确认", "").count("确认") == 1
        and any(w.text == "确认" and abs(w.x - 2250) < 48 and abs(w.y - 1362) < 25 for w in words)
    ):
        page = "elite_train"
    elif (
        "精锐奖励：选择" in tokens
        and "构筑力" in joined
        and "战斗编队内的1名罪人获得3枚残片"
        in "".join(normalize(w.text) for w in words if abs(w.x - 1550) < 130 and 475 < w.y < 590)
        and "用于人格同步" in joined
        and "不领取精锐奖励" in joined
        and "重新开始" not in joined
        and joined.replace("编队确认", "").count("确认") == 1
        and any(w.text == "成长" and abs(w.x - 1550) < 40 and abs(w.y - 411) < 24 and w.score > 0.94 for w in words)
        and any(w.text == "确认" and abs(w.x - 2250) < 48 and abs(w.y - 1362) < 25 for w in words)
    ):
        page = "elite"
    elif (
        "拒绝" in tokens
        and "代价" in joined
        and "图式构筑" in joined
        and joined.count("确认") == 1
        and any(
            w.text == "拒绝"
            and 1550 < w.x < 1750
            and w.score > 0.9
            and any(c.text == "确认" and abs(c.y - w.y) < 25 and 2230 < c.x < 2400 for c in words)
            for w in words
        )
    ):
        page = "event_ready"
    elif (
        "图式通关奖励：罪人卡包" in tokens
        and "图式构筑" in joined
        and "当前编队中" in tokens
        and joined.count("确认") == 1
        and "重新开始" not in joined
        and any(w.text == "确认" and abs(w.x - 2295) < 45 and abs(w.y - 1318) < 24 for w in words)
    ):
        page = "sinner_pack"
    elif (
        "图式通关奖励：成长" in tokens
        and "同步" in joined
        and joined.count("确认") == 1
        and any(w.text == "确认" and w.x > 2160 and w.y > 1240 for w in words)
    ):
        page = "boss_train"
    elif (
        "图式通关奖励" in tokens
        and "卡包" in joined
        and joined.count("确认") == 1
        and any(w.text == "确认" and w.x > 2160 and w.y > 1240 for w in words)
    ):
        page = "boss_reward"
    elif "通行证等级提升" in tokens:
        if (
            {"最终战斗结果", "构筑成功", "图式进度", "5/5", "图式构筑通行证", "每周经验上限"} <= tokens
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
    elif "确认" in joined.replace("编队确认", "") and not (
        {"战斗报告", "确认", "战斗记录"} <= tokens
        and joined.count("确认") == 1
        and any(w.text == "确认" and 2180 < w.x < 2390 and 1270 < w.y < 1360 for w in words)
        and not any(v in joined for v in ("重试", "失败", "再次挑战"))
    ):
        page = "blocked"
    elif "确定" in tokens:
        # Bright company names can mask the pack title. The small source
        # heading and the bottom quota are independent of the name.
        reward = (
            {"编队确认", "构筑力", "刷新次数"} <= tokens
            and any(
                w.text in {"头目清剿奖励", "常规遭遇战清剿奖励", "精锐遭遇战清剿奖励"}
                and w.x < 640
                and w.y < 104
                and w.score > 0.85
                for w in words
            )
            and any(re.fullmatch("人格[0-3]/[1-3]", normalize(w.text)) and w.x > 2320 and w.y > 1220 for w in words)
            and any(w.text == "确定" and abs(w.x - 2246) < 55 and abs(w.y - 1321) < 28 for w in words)
        )
        page = (
            "cards"
            if (
                "所选项目" in tokens
                and ("卡包" in joined or reward)
                and joined.count("确定") == 1
                and "重新开始" not in joined
            )
            else "blocked"
        )
    elif (
        any(w.text == "精锐遭遇战" and abs(w.x - 480) < 70 and abs(w.y - 820) < 25 for w in words)
        and "通关精锐遭遇战后" in joined
        and "选择1份精锐奖励" in joined
        and "赋予残片" in joined
        and "不领取精锐奖励" in joined
        and "重新开始" not in joined
    ):
        page = "elite_help"
    elif "卡包选择" in joined and "拆开卡包" in tokens and "刷新次数" in joined:
        page = "pack"
    elif (
        {"泛用残片", "选择"} <= tokens
        and "同步" in joined
        and "重新开始" not in joined
        and any(w.text == "使用泛用残片" and abs(w.x - 459) < 75 and abs(w.y - 60) < 30 for w in words)
        and any(w.text == "泛用残片" and abs(w.x - 2189) < 80 and abs(w.y - 63) < 30 for w in words)
    ):
        page = "slivers"
    elif (
        "诱惑" in tokens
        and "在诱惑的表象中" in joined
        and "即可保持现有战斗编队" in joined
        and "消耗掷骰次数" in joined
        and "累计图式歪曲" in joined
    ):
        page = "tempt_help"
    elif (
        {"诱惑", "选择", "拒绝", "维持当前战斗编队。"} <= tokens
        and "投掷次数" in joined
        and "图式构筑" in joined
        and "阶段的人格+E.G.O" in joined
        and "重新开始" not in joined
        and any(w.text == "拒绝" and abs(w.x - 2042) < 55 and abs(w.y - 439) < 44 and w.score > 0.94 for w in words)
    ):
        page = "tempt"
    elif "休息" in tokens and "额外投掷" in joined and "使用泛用残片" in tokens and "选择" in tokens:
        page = "rest"
    elif "在休息的表象中" in joined and "使用泛用残片" in joined:
        page = "rest_help"
    elif "休息：成长" in joined and "同步" in joined and "选择" in tokens:
        page = "growth"
    elif (
        "拒绝" in tokens
        and "代价" in joined
        and "获得" in joined
        and "图式构筑" in joined
        and any(
            t in tokens
            for t in (
                "当铺",
                "替考",
                "没有空位的游乐场",
                "伪造名片",
                "破布之丘",
                "空无一人的车站",
                "白夜",
                "贴满传闻之墙",
            )
        )
    ):
        page = "event"
    elif "最终战斗结果" in joined and "构筑成功" in tokens:
        page = "clear"
    elif "构筑失败" in joined or "放弃构筑" in joined:
        page = "failed"
    elif {"开始战斗", "防御策略", "简报"} <= tokens and "AUTO-USE" in joined and "图式构筑" in joined:
        page = "strategy_on" if "ON" in tokens else "strategy_off" if "OFF" in tokens else "unknown"
    elif {"开始战斗", "防御策略", "简报", "参战人数"} <= tokens and "图式构筑" in joined:
        page = "prep"
    elif (
        "图式构筑" in joined
        and "AUTO" in tokens
        and any(1130 < w.x < 1430 and 990 < w.y < 1110 and "TURN" in normalize(w.text) for w in words)
    ):
        page = "battle"
    elif "战斗报告" in joined:
        page = "report"
    elif (
        "图式构筑通行证" in tokens
        and "继续" in tokens
        and "重新开始" in tokens
        and "进入" not in joined
        and "进行中的" in joined
        and "构筑力" in joined
        and any(
            w.text == "重新开始" and abs(w.x - 2177) < 65 and abs(w.y - 1045) < 36 and w.score >= 0.9 for w in words
        )
    ):
        page = "saved"
    elif "重新开始" in joined or "进行中的" in joined:
        page = "blocked"
    elif (
        "图式构筑通行证" in tokens
        and "验上限" in joined
        and "进入" in tokens
        and not any(x in joined for x in ("继续", "正在进行", "中断", "重开"))
    ):
        page = "new"
    elif {
        "初始编队",
        "随机编队",
        "手动编队",
        "构筑开始",
        "刷新随机编队",
        "0/4",
        "随机编队列表0/3",
        "剩余次数",
        "图式构筑通行证经验+40%",
    } <= tokens and all(
        any(w.text == "可编队" and abs(w.x - x) < 80 and abs(w.y - 627) < 55 and w.score > 0.92 for w in words)
        for x in (475, 1014, 1551, 2090)
    ):
        page = "empty_draft"
    elif {"初始编队", "随机编队", "手动编队", "构筑开始", "4/4", "E.G.O刷新"} <= tokens:
        if sum(w.text == "可编队" for w in words) == 4:
            page = "empty_ego"
        elif tokens & {"6/6", "G/G", "G/6", "6/G"} and "经费" in tokens and "·" in joined:
            page = "roster"
        else:
            page = "draft"
    elif "初始编队" in joined and "剩余经费" in joined:
        page = "draft"
    elif (
        "进入表象" in tokens
        and "构筑力" in joined
        and "图式构筑" in joined
        and any(w.x < 420 and w.y < 190 and re.fullmatch("第[1-6]图式", w.text) for w in words)
        and any(
            w.x > 1990
            and w.y < 175
            and w.score > 0.90
            and re.fullmatch(r"(?:休息|事件|精锐遭遇战|普通遭遇战|诱惑)·已造访的房间", w.text)
            for w in words
        )
    ):
        page = "visited"
    elif (
        "进入表象" in tokens
        and "构筑力" in joined
        and "图式" in joined
        and any(w.text in {"休息", "诱惑", "事件"} and w.x > 2050 and w.y < 165 for w in words)
    ):
        page = "special"
    elif (
        "进入表象" in tokens
        and "推荐构筑力" in joined
        and "敌方单位平均等级" in joined
        and any(w.text.endswith("遭遇战") and w.x > 1900 and w.y < 200 for w in words)
    ):
        page = "node"
    elif re.search(r"第[1-6]图式", joined) and "构筑力" in joined and "剩余投掷" in joined:
        page = "map"
    elif (
        {"玻璃窗", "驾驶席", "背包", "罪人", "LUNACY"} <= tokens
        and not drive
        and "复制" in tokens
        and "领取" not in joined
        and "公告" not in joined
    ):
        page = "lobby"
    elif (
        drive
        and "驾驶席" in tokens
        and "玻璃窗" in tokens
        and not any(t in joined for t in ("公告", "领取", "关闭", "签到", "确定"))
    ):
        page = "drive"
    else:
        page = "unknown"
    return Observation(page, words)


def decide(
    obs: Observation, *, pause: bool = False, retry_left: int = 0, returning: bool = False, keep_team: bool = False
) -> Action | None:
    if (
        retry_left in (1, 2)
        and obs.page == "prep"
        and any(w.text.endswith("/12") and w.x > 1200 and w.y < 180 for w in obs.words)
    ):
        if len(obs.detail) != 12:
            return None
        # In this tested lineup the low-cost starters died early against Jun.
        # Promote the waiting Blade Lineage, pirate and captain one at a time.
        labels = {w.text for w in obs.words}
        if {"中指", "剑契组", "双钩海盗团", "蜘蛛巢之刃"} <= labels:
            slots = (4, 6, 9) if retry_left == 2 else ()
            if retry_left == 1 and {"黑兽-卯", "六协会"} <= labels and obs.detail in {"FFFFBFBFFBBF", "FFFFB-BFFBFF"}:
                slots = (5,)
            for index in slots:
                if obs.detail[index] == "B":
                    continue
                if obs.detail[index] == "-" and obs.detail.count("-") == 1:
                    verb = "return"
                elif obs.detail[index] == "F" and "-" not in obs.detail:
                    verb = "bench"
                else:
                    return None
                return Action(f"{verb}_{index}", 593 + 273 * (index % 6), 420 + 397 * (index // 6))
        if "-" in obs.detail:
            return None
    if pause and obs.page == "leave_dialog" and (w := obs.button("确认")):
        if abs(w.x - 1499) < 45 and abs(w.y - 919) < 20:
            return Action("preserve", w.x, w.y)
    if pause and obs.page == "settings" and (w := obs.button("暂时离开")):
        return Action("leave", w.x, w.y)
    if pause and obs.page in {"map", "routes"} and section(obs):
        return Action("settings", 2442, 95)
    if obs.page in {"swap_ready", "limit"}:
        # Preserve the proven carry when a positive alternative is displayed.
        # Check the row underneath the delta, not the same column in row two.
        def named(w: Word, label: str) -> bool:
            return any(
                label in normalize(v.text) and v.score > 0.90 and abs(v.x - w.x) < 60 and abs(v.y - w.y - 207) < 24
                for v in obs.words
            )

        positive = [
            w
            for w in obs.words
            if 350 < w.y < 870 and 460 < w.x < 2100 and w.score > 0.94 and re.fullmatch(r"构筑力[+][1-9][0-9]*", w.text)
        ]
        if any(named(w, "DIECI协会南部4科") for w in positive):
            for choice in positive:
                if named(choice, "G公司部长"):
                    alternate = Action("bench_swap", choice.x, choice.y + 130)
                    if obs.page == "limit":
                        return alternate
                    x, y = map(int, obs.detail.split(","))
                    if abs(x - alternate.x) > 10 or abs(y - alternate.y) > 10:
                        return alternate
    if obs.page == "swap_ready" and (w := obs.button("移除")):
        if any(
            a.score > 0.90
            and abs(a.y - 186) < 32
            and (
                (abs(a.x - 2025) < 63 and re.fullmatch(r"[+][1-9][0-9]*", normalize(a.text)))
                or (abs(a.x - 1873) < 65 and re.fullmatch(r"目前的构筑力[0-9]{2,4}[+][1-9][0-9]*", normalize(a.text)))
            )
            for a in obs.words
        ):
            return Action("swap_done", w.x, w.y)
    if (
        obs.page == "multi_limit"
        and not keep_team
        and (w := obs.button("取消"))
        and abs(w.x - 1121) < 45
        and abs(w.y - 1290) < 22
    ):
        return Action("keep_team", w.x, w.y)
    if obs.page == "limit":
        # Prefer a positive displayed change. Ties go to the later row.
        gains = [
            (int(m[1]), w.y, w.x)
            for w in obs.words
            if w.score > 0.94
            and 460 < w.x < 2100
            and 350 < w.y < 870
            and (m := re.fullmatch(r"构筑力[+]([0-9]+)", normalize(w.text)))
        ]
        if gains:
            _, y, x = max(gains)
            return Action("bench_swap", x, y + 130)
        # No improvement: cancel only this over-capacity prompt and replace
        # the recruit in the pack. Do not remove a current team member.
        losses = [
            w
            for w in obs.words
            if w.score > 0.94 and 460 < w.x < 2100 and 350 < w.y < 870 and re.fullmatch(r"构筑力-[0-9]+", w.text)
        ]
        if (
            not keep_team
            and len(losses) >= 4
            and (w := obs.button("取消"))
            and abs(w.x - 1121) < 45
            and abs(w.y - 1290) < 22
        ):
            return Action("keep_team", w.x, w.y)
    if obs.page == "sinner_ready" and (w := obs.button("确认")):
        return Action("claim_sinner", w.x, w.y)
    if obs.page == "sinner_pack":
        return sinner_pack(obs)
    if obs.page == "boss_train":
        if obs.eligible:
            return Action("upgrade", *obs.eligible[0])
    if obs.page == "boss_trained" and (w := obs.button("确认")):
        return Action("finish_upgrade", w.x, w.y)
    if obs.page == "boss_ready" and (w := obs.button("确认")):
        return Action("boss_claim", w.x, w.y)
    if obs.page == "boss_reward":
        for w in obs.words:
            if "人格同步阶段+" in w.text and 300 < w.y < 600 and 160 < w.x < 1250:
                return Action("boss_up", w.x, 715)
        for w in obs.words:
            if (
                300 < w.y < 600
                and 160 < w.x < 1250
                and w.score > 0.93
                and re.fullmatch(r"(?:刷新次数|泛用残片|额外投掷)[+][1-9]", normalize(w.text))
                and any("所选罪人的卡包" in v.text and abs(v.x - w.x) < 90 and 568 < v.y < 755 for v in obs.words)
            ):
                return Action("boss_bonus", w.x, 715)
    if obs.page == "map" and obs.detail == "ready":
        return Action("roll", 2140, 1080)
    if obs.page == "cards":
        return card_action(obs, keep_team=keep_team)
    if obs.page == "pack":
        return Action("pick_pack", best_pack(obs.words), 600)
    if obs.page == "pack_ready" and (w := obs.button("拆开卡包")) and 2250 < w.x < 2440 and w.y > 1220:
        return Action("unpack", w.x, w.y)
    if obs.page == "rest_surplus" and (w := obs.button("取消")) and abs(w.x - 1134) < 40 and abs(w.y - 919) < 22:
        return Action("back_to_rest", w.x, w.y)
    if (
        obs.page == "rest_slivers"
        and (w := obs.button("使用泛用残片"))
        and abs(w.x - 632) < 48
        and abs(w.y - 1187) < 24
    ):
        return Action("use_slivers", w.x, w.y)
    if obs.page == "slivers" and obs.eligible:
        return Action("sliver_target", *obs.eligible[0])
    if obs.page == "rest":
        if any("名人格的同步" in w.text and 320 < w.y < 530 and abs(w.x - 1470) < 100 for w in obs.words):
            return Action("rest_up", 1470, 580)
    if obs.page == "elite_train":
        # A capped identity converts the reward to generic slivers. Prefer the
        # explicit named counter and avoid cards that already show generic ones.
        for name in (
            "良秀",
            "罗佳",
            "浮士德",
            "堂吉诃德",
            "李箱",
            "辛克莱",
            "以实玛利",
            "默尔索",
            "鸿璐",
            "希斯克利夫",
            "奥提斯",
            "格里高尔",
        ):
            for w in obs.words:
                if (
                    w.text == f"持有的{name}残片"
                    and w.score > 0.92
                    and any(abs(w.x - 344 - 375 * i) < 20 for i in range(6))
                    and min(abs(w.y - 577), abs(w.y - 977)) < 20
                ):
                    return Action("elite_target", w.x, w.y - 105)
    if obs.page == "elite_trained" and (w := obs.button("确认")):
        return Action("elite_finish", w.x, w.y)
    if obs.page == "elite_ready" and (w := obs.button("确认")):
        return Action("elite_claim", w.x, w.y)
    if obs.page == "elite":
        return Action("elite_up", 1550, 600)
    if obs.page == "elite_help":
        return Action("help_elite", 185, 95)
    if obs.page == "tempt_ready" and (w := obs.button("选择")) and abs(w.x - 2233) < 45 and abs(w.y - 1207) < 25:
        return Action("tempt_confirm", w.x, w.y)
    if obs.page == "tempt":
        return Action("tempt_pick", 1547 if obs.eligible else 2042, 600)
    if obs.page == "tempt_help":
        return Action("help_tempt", 185, 95)
    if obs.page == "rest_help":
        return Action("help_rest", 185, 95)
    if (
        obs.page in {"rest_ready", "growth_ready", "slivers_ready"}
        and (w := obs.button("选择"))
        and 2130 < w.x < 2320
        and 1140 < w.y < 1280
    ):
        if obs.page == "slivers_ready":
            return Action("sliver_select", w.x, w.y)
        return Action("apply_growth" if obs.page == "growth_ready" else "rest_select", w.x, w.y)
    if obs.page == "growth":
        if obs.eligible:
            return Action("train", *obs.eligible[0])
    if obs.page == "alley_ready" and (w := obs.button("确认")):
        return Action("alley_confirm", w.x, w.y + 62)
    if obs.page == "alley" and (w := obs.button("某物的吠叫声。")):
        return Action("choose_hounds", w.x, w.y)
    if obs.page == "event_ready" and (w := obs.button("确认")):
        return Action("event_done", w.x, w.y + 62)
    if obs.page == "event" and (w := obs.button("拒绝")) and 1580 < w.x < 2350 and 490 < w.y < 1280:
        return Action("decline", w.x, w.y)
    if obs.page == "retry" and obs.detail in {"1", "2"}:
        for w in obs.words:
            if w.text == "重试" and abs(w.x - 1763) < 44 and abs(w.y - 1318) < 25 and w.score > 0.94:
                return Action(f"retry_{obs.detail}", w.x, w.y)
    if obs.page == "pass_up":
        return Action("dismiss_pass", 1306, 1025)
    if obs.page == "clear" and obs.detail.startswith("5/5+") and (w := obs.button("确认")):
        return Action("settle", w.x, w.y)
    if obs.page == "report" and obs.detail == "won" and (w := obs.button("确认")):
        return Action("reward", w.x, w.y)
    if obs.page == "strategy_off" and (w := obs.button("OFF")) and 1890 < w.x < 2010 and w.y < 160:
        return Action("enable", w.x, w.y)
    if obs.page == "strategy_on" and (w := obs.button("开始战斗")) and 2190 < w.x < 2390 and 1230 < w.y < 1350:
        return Action("fight", w.x, w.y)
    if obs.page == "prep" and (w := obs.button("STRAT.")) and 1680 < w.x < 1820 and 1260 < w.y < 1360:
        return Action("strategy", w.x, w.y)
    if (
        obs.page in {"node", "special", "visited"}
        and (w := obs.button("进入表象"))
        and 2100 < w.x < 2380
        and 1210 < w.y < 1350
    ):
        return Action("revisit" if obs.page == "visited" else "move", w.x, w.y)
    if obs.page == "routes":
        x, y = map(int, obs.detail.split(","))
        return Action("preview", x, y)
    if obs.page == "lobby" and not pause and (w := obs.button("驾驶席")) and w.y > 1240:
        return Action("drive", w.x, w.y)
    if obs.page == "drive" and not pause:
        return Action("open", 880, 632)
    if obs.page == "new" and (w := obs.button("进入")) and 2100 < w.x < 2250 and 1160 < w.y < 1280:
        return Action("result_back", 145, 81) if returning else Action("enter", w.x, w.y)
    if (
        obs.page == "empty_draft"
        and obs.detail in {"1", "2", "3"}
        and (w := obs.button("刷新随机编队"))
        and abs(w.x - 1963) < 44
        and abs(w.y - 1311) < 25
    ):
        return Action("back_empty", 145, 81) if pause else Action("random_first", w.x, w.y)
    if obs.page == "empty_ego" and (w := obs.button("E.G.O刷新")) and 2270 < w.x < 2430 and 1070 < w.y < 1150:
        return Action("first_ego", w.x, w.y)
    if obs.page == "roster" and (w := obs.button("构筑开始")) and 2160 < w.x < 2300 and 1270 < w.y < 1350:
        return Action("start", w.x, w.y)
    if obs.page == "saved" and section(obs) and (w := obs.button("继续")):
        if abs(w.x - 2176) < 60 and abs(w.y - 1217) < 36:
            return Action("to_drive", 145, 81) if pause else Action("resume", w.x, w.y)
    return None


def received(kind: str, obs: Observation) -> bool:
    if kind.startswith(("bench_", "return_")) and kind != "bench_swap":
        verb, i = kind.split("_")
        return obs.page == "prep" and len(obs.detail) == 12 and obs.detail[int(i)] == ("-" if verb == "bench" else "B")
    if kind == "reward" and obs.page == "clear":
        return obs.detail.startswith("5/5+")
    if kind == "revisit":
        return obs.page == "map" and obs.detail == "ready" and section(obs) is not None
    if kind.startswith("undo_"):
        count = quota(obs)[0]
        return (
            obs.page == "cards"
            and count == int(kind.split("_")[1]) - 1
            and obs.selected is not None
            and len(obs.selected) == count + quota(obs, ego=True)[0]
        )
    if kind.startswith(("ego_", "card_")) and obs.selected is not None:
        # A changed count alone can be an OCR error during the selection animation.
        if len(obs.selected) != quota(obs)[0] + quota(obs, ego=True)[0]:
            return False
    if kind.startswith("ego_"):
        return obs.page == "cards" and quota(obs, ego=True)[0] == int(kind.split("_")[1]) + 1
    if kind in {"retry_1", "retry_2"}:
        return obs.page in {"retry_options", "prep", "battle"}
    if kind in {"shard_mode", "convert_ego"}:
        return obs.page == "cards" and sliver_marker(obs, ego=kind == "convert_ego") is not None
    if kind.startswith("card_"):
        return obs.page == "cards" and quota(obs)[0] == int(kind.split("_")[1]) + 1
    return obs.page in {
        "swap_done": {"map", "cards", "elite", "boss_reward"},
        "bench_swap": {"swap_ready"},
        "keep_team": {"cards"},
        "take": {"map", "elite", "elite_help", "boss_reward", "limit", "multi_limit"},
        "help_elite": {"elite"},
        "help_tempt": {"tempt"},
        "tempt_pick": {"tempt_ready"},
        "tempt_confirm": {"map"},
        "elite_up": {"elite_ready", "elite_train"},
        "elite_claim": {"elite_train"},
        "elite_target": {"elite_trained"},
        "elite_finish": {"map"},
        "pick_pack": {"pack_ready"},
        "unpack": {"cards"},
        "rest_select": {"growth", "map", "rest_surplus"},
        "back_to_rest": {"rest_slivers"},
        "use_slivers": {"slivers"},
        "sliver_target": {"slivers_ready"},
        "sliver_select": {"sliver_dialog", "rest", "rest_ready", "rest_slivers"},
        "apply_growth": {"map"},
        "train": {"growth_ready"},
        "event_done": {"map"},
        "to_drive": {"drive", "lobby"},
        "preserve": {"saved", "drive", "lobby"},
        "leave": {"leave_dialog"},
        "settings": {"settings"},
        "decline": {"map", "event_ready"},
        "choose_hounds": {"alley_ready", "map"},
        "alley_confirm": {"map"},
        "drive": {"drive"},
        "open": {"new", "saved"},
        "enter": {"draft", "empty_draft", "empty_ego", "roster"},
        "random_first": {"empty_ego", "roster"},
        "back_empty": {"new"},
        "first_ego": {"roster"},
        "start": {"map"},
        "roll": {"routes"},
        "preview": {"node", "special", "visited"},
        "rest_up": {"rest_ready", "growth"},
        "help_rest": {"rest", "rest_slivers"},
        "move": {"prep", "rest_help", "rest", "rest_slivers", "event", "tempt", "tempt_help", "alley"},
        "strategy": {"strategy_off", "strategy_on"},
        "enable": {"strategy_on"},
        "fight": {"battle", "report"},
        "reward": {"pack", "boss_reward"},
        "settle": {"pass_up", "new", "drive", "lobby"},
        "dismiss_pass": {"new", "drive", "lobby"},
        "result_back": {"drive", "lobby"},
        "upgrade": {"boss_trained"},
        "finish_upgrade": {"cards", "pack", "map"},
        "boss_up": {"boss_train", "boss_ready"},
        "boss_bonus": {"boss_ready"},
        "boss_claim": {"boss_train", "cards", "pack", "sinner_pack"},
        "target_pack": {"sinner_ready"},
        "claim_sinner": {"cards", "pack"},
        "resume": {"map", "report", "battle", "pack", "prep"},
    }.get(kind, set())


def section(obs: Observation) -> int | None:
    for w in obs.words:
        if (
            obs.page == "saved"
            and 1800 < w.x < 2420
            and 890 < w.y < 970
            and w.score > 0.80
            and (m := re.search(r"第([1-6])图式.*构筑力[0-9]+", normalize(w.text)))
        ):
            return int(m[1])
        if w.x < 420 and w.y < 210 and (m := re.fullmatch("第([1-6])图式", normalize(w.text))):
            return int(m[1])
    return None
