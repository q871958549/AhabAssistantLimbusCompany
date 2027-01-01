"""Pure Schemacraft route. Coordinates refer to the verified 2560 x 1440 client."""

from __future__ import annotations

import re
from dataclasses import dataclass

from module.navigation.page_graph import DANGER_KEYWORDS, normalize


@dataclass(frozen=True)
class Word:
    text: str
    x: int
    y: int
    score: float


@dataclass(frozen=True)
class Observation:
    page: str
    words: tuple[Word, ...]
    detail: str = ""
    selected: tuple[int, ...] | None = None
    eligible: tuple[tuple[int, int], ...] = ()
    ineligible: tuple[tuple[int, int], ...] = ()
    offers: tuple[tuple[int, int, int], ...] = ()

    def button(self, label: str) -> Word | None:
        matches = [w for w in self.words if normalize(w.text) == label]
        return matches[0] if len(matches) == 1 and matches[0].score >= 0.90 else None


@dataclass(frozen=True)
class Action:
    kind: str
    x: int
    y: int

    def matches(self, other: Action | None) -> bool:
        return (
            other is not None and self.kind == other.kind and abs(self.x - other.x) <= 6 and abs(self.y - other.y) <= 6
        )


def identify(words: tuple[Word, ...], *, drive: bool = False) -> Observation:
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
        {"超出编队人数", "选择1名人格移除", "移除", "取消", "所选项目"} <= tokens
        and "图式构筑" in joined
        and "目前的构筑力" in joined
        and "编入" in joined
        and "重新开始" not in joined
        and not any(t in joined for t in stop if t != "取消")
        and any(w.text == "移除" and abs(w.x - 1425) < 40 and abs(w.y - 1290) < 25 for w in words)
    ):
        page = "limit"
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
    elif "确认" in joined.replace("编队确认", "") and not (
        {"战斗报告", "确认", "战斗记录"} <= tokens
        and joined.count("确认") == 1
        and any(w.text == "确认" and 2180 < w.x < 2390 and 1270 < w.y < 1360 for w in words)
        and not any(v in joined for v in ("重试", "失败", "再次挑战"))
    ):
        page = "blocked"
    elif "确定" in tokens and not ("所选项目" in tokens and "卡包" in joined):
        page = "blocked"
    elif "所选项目" in tokens and "确定" in tokens and "卡包" in joined:
        page = "cards"
    elif "卡包选择" in joined and "拆开卡包" in tokens and "刷新次数" in joined:
        page = "pack"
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


def decide(obs: Observation, *, pause: bool = False) -> Action | None:
    if pause and obs.page == "leave_dialog" and (w := obs.button("确认")):
        if abs(w.x - 1499) < 45 and abs(w.y - 919) < 20:
            return Action("preserve", w.x, w.y)
    if pause and obs.page == "settings" and (w := obs.button("暂时离开")):
        return Action("leave", w.x, w.y)
    if pause and obs.page in {"map", "routes"} and section(obs):
        return Action("settings", 2442, 95)
    if obs.page == "swap_ready" and (w := obs.button("移除")):
        if any(
            re.fullmatch(r"[+][1-9][0-9]*", a.text) and a.score > 0.9 and abs(a.x - 2025) < 63 and abs(a.y - 186) < 32
            for a in obs.words
        ):
            return Action("swap_done", w.x, w.y)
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
    if obs.page == "map" and obs.detail == "ready":
        return Action("roll", 2140, 1080)
    if obs.page == "cards":
        return card_action(obs)
    if obs.page == "pack":
        return Action("pick_pack", best_pack(obs.words), 600)
    if obs.page == "pack_ready" and (w := obs.button("拆开卡包")) and 2250 < w.x < 2440 and w.y > 1220:
        return Action("unpack", w.x, w.y)
    if obs.page == "rest":
        if any("名人格的同步" in w.text and 320 < w.y < 530 and abs(w.x - 1470) < 100 for w in obs.words):
            return Action("rest_up", 1470, 580)
    if obs.page == "rest_help":
        return Action("help_rest", 185, 95)
    if (
        obs.page in {"rest_ready", "growth_ready"}
        and (w := obs.button("选择"))
        and 2130 < w.x < 2320
        and 1140 < w.y < 1280
    ):
        return Action("apply_growth" if obs.page == "growth_ready" else "rest_select", w.x, w.y)
    if obs.page == "growth":
        if obs.eligible:
            return Action("train", *obs.eligible[0])
    if obs.page == "event_ready" and (w := obs.button("确认")):
        return Action("event_done", w.x, w.y + 62)
    if obs.page == "event" and (w := obs.button("拒绝")) and 1580 < w.x < 2350 and 490 < w.y < 1280:
        return Action("decline", w.x, w.y)
    if obs.page == "report" and obs.detail == "won" and (w := obs.button("确认")):
        return Action("reward", w.x, w.y)
    if obs.page == "strategy_off" and (w := obs.button("OFF")) and 1890 < w.x < 2010 and w.y < 160:
        return Action("enable", w.x, w.y)
    if obs.page == "strategy_on" and (w := obs.button("开始战斗")) and 2190 < w.x < 2390 and 1230 < w.y < 1350:
        return Action("fight", w.x, w.y)
    if obs.page == "prep" and (w := obs.button("STRAT.")) and 1680 < w.x < 1820 and 1260 < w.y < 1360:
        return Action("strategy", w.x, w.y)
    if obs.page in {"node", "special"} and (w := obs.button("进入表象")) and 2100 < w.x < 2380 and 1210 < w.y < 1350:
        return Action("move", w.x, w.y)
    if obs.page == "routes":
        x, y = map(int, obs.detail.split(","))
        return Action("preview", x, y)
    if obs.page == "lobby" and not pause and (w := obs.button("驾驶席")) and w.y > 1240:
        return Action("drive", w.x, w.y)
    if obs.page == "drive" and not pause:
        return Action("open", 880, 632)
    if obs.page == "new" and (w := obs.button("进入")) and 2100 < w.x < 2250 and 1160 < w.y < 1280:
        return Action("enter", w.x, w.y)
    if obs.page == "empty_ego" and (w := obs.button("E.G.O刷新")) and 2270 < w.x < 2430 and 1070 < w.y < 1150:
        return Action("first_ego", w.x, w.y)
    if obs.page == "roster" and (w := obs.button("构筑开始")) and 2160 < w.x < 2300 and 1270 < w.y < 1350:
        return Action("start", w.x, w.y)
    if obs.page == "saved" and section(obs) and (w := obs.button("继续")):
        if abs(w.x - 2176) < 60 and abs(w.y - 1217) < 36:
            return Action("to_drive", 145, 81) if pause else Action("resume", w.x, w.y)
    return None


def received(kind: str, obs: Observation) -> bool:
    if kind.startswith(("ego_", "card_")) and obs.selected is not None:
        # A changed count alone can be an OCR error during the selection animation.
        if len(obs.selected) != quota(obs)[0] + quota(obs, ego=True)[0]:
            return False
    if kind.startswith("ego_"):
        return obs.page == "cards" and quota(obs, ego=True)[0] == int(kind.split("_")[1]) + 1
    if kind == "shard_mode":
        return obs.page == "cards" and any("持有的" in w.text and "残片" in w.text for w in obs.words)
    if kind.startswith("card_"):
        return obs.page == "cards" and quota(obs)[0] == int(kind.split("_")[1]) + 1
    return obs.page in {
        "swap_done": {"map", "cards", "elite", "boss_reward"},
        "bench_swap": {"swap_ready"},
        "take": {"map", "elite", "boss_reward", "limit"},
        "pick_pack": {"pack_ready"},
        "unpack": {"cards"},
        "rest_select": {"growth", "map"},
        "apply_growth": {"map"},
        "train": {"growth_ready"},
        "event_done": {"map"},
        "to_drive": {"drive", "lobby"},
        "preserve": {"saved", "drive", "lobby"},
        "leave": {"leave_dialog"},
        "settings": {"settings"},
        "decline": {"map", "event_ready"},
        "drive": {"drive"},
        "open": {"new", "saved"},
        "enter": {"draft", "empty_ego", "roster"},
        "first_ego": {"roster"},
        "start": {"map"},
        "roll": {"routes"},
        "preview": {"node", "special"},
        "rest_up": {"rest_ready", "growth"},
        "help_rest": {"rest"},
        "move": {"prep", "rest_help", "rest", "event", "tempt"},
        "strategy": {"strategy_off", "strategy_on"},
        "enable": {"strategy_on"},
        "fight": {"battle", "report"},
        "reward": {"pack", "clear", "boss_reward"},
        "upgrade": {"boss_trained"},
        "finish_upgrade": {"cards", "pack", "map"},
        "boss_up": {"boss_train", "boss_ready"},
        "boss_claim": {"boss_train", "cards", "pack"},
        "resume": {"map", "report", "battle", "pack", "prep"},
    }.get(kind, set())


def quota(obs: Observation, *, ego: bool = False) -> tuple[int, int]:
    text = "".join(normalize(w.text) for w in obs.words if w.x > 2260 and w.y > 1220)
    if ego and not any("异想解析" in w.text and 890 < w.y < 1040 for w in obs.words) and "E.G" not in text:
        return (0, 0)
    label = r"E[.]?G[.]?O" if ego else "人格"
    match = re.search(label + r"([0-3])/([1-3])", text)
    return tuple(map(int, match.groups())) if match else (-1, -1)


def card_action(obs: Observation) -> Action | None:
    count, total = quota(obs)
    have, want = quota(obs, ego=True)
    if obs.selected is not None and count + have != len(obs.selected):
        return None

    def picked(x: int) -> bool:
        return any(abs(x - center) < 140 for center in obs.selected or ())

    if count == total and total > 0 and 0 <= have < want:
        # Prefer open slots. A replacement can remove a key basic E.G.O.
        for item in sorted(obs.words, key=lambda w: -w.x):
            if picked(item.x) or not ("异想解析" in item.text and 890 < item.y < 1040):
                continue
            if any(330 < w.y < 430 and "替换" in w.text and abs(w.x - item.x) < 125 for w in obs.words):
                continue
            return Action(f"ego_{have}", item.x + 30, 650)
    if (
        count == total
        and total > 0
        and have == want
        and have >= 0
        and (w := obs.button("确定"))
        and 2120 < w.x < 2360
        and w.y > 1260
    ):
        return Action("take", w.x, w.y)
    if 0 <= count < total:
        for w in obs.words:
            if not picked(w.x) and "持有的" in w.text and "残片" in w.text and 500 < w.y < 800:
                return Action(f"card_{count}", w.x, w.y)
    if 0 <= count < total and (not count or obs.selected):
        choices = [w for w in obs.words if not picked(w.x) and 345 < w.y < 415 and w.text == "编队" and w.score >= 0.90]
        if not choices or any("编入" in w.text and w.y > 1160 for w in obs.words):
            shards = []
            for w in obs.words:
                if picked(w.x) or w.text != "替换人格" or w.score < 0.90 or not 345 < w.y < 415:
                    continue
                for item in obs.words:
                    if (
                        115 < item.x - w.x < 175
                        and abs(w.y - item.y) <= 12
                        and item.score > 0.90
                        and (m := re.fullmatch(r"残片[+]([1-3])", normalize(item.text)))
                    ):
                        shards.append((int(m[1]), item))
            if shards:
                _, best = max(shards, key=lambda pair: pair[0])
                return Action("shard_mode", best.x, best.y)
        if choices:

            def priority(w: Word) -> tuple[int, int]:
                return next(((rank + sync, sync) for x, rank, sync in obs.offers if abs(w.x + 70 - x) < 25), (0, 0))

            w = max(choices, key=priority)
            return Action(f"card_{count}", w.x + 70, 640)
    return None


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


def best_pack(words: tuple[Word, ...]) -> int:
    """Compare displayed cost odds only when the complete distribution was read."""
    scores = {}
    for x in (645, 1280, 1915):
        cost = {}
        picks = 1
        synergy = 0
        for w in words:
            if abs(w.x - x) >= 300:
                continue
            text = normalize(w.text)
            if text in {"2", "3"} and 820 < w.y < 880 and 0 < w.x - x < 65:
                picks = int(text)
            if m := re.search(r"已有(\d+)名", text):
                synergy = min(12, int(m[1]))
            if w.score < 0.80 or not 480 < w.y < 750:
                continue
            if m := re.fullmatch(r"COST(0[~～]1|[1-6])(\d{1,3}(?:[.]\d+)?)%", text):
                # For a combined 0/1 band, use its midpoint.
                value = 0.5 if m[1][0] == "0" else float(m[1])
                cost[value] = float(m[2])
        total = sum(cost.values())
        expected = sum(c * p for c, p in cost.items()) / total if 98 <= total <= 102 else None
        scores[x] = (picks, expected, synergy)
    best_count = max(s[0] for s in scores.values())
    comparable = all(s[1] is not None for s in scores.values() if s[0] == best_count)

    def priority(x: int) -> tuple[float, int]:
        picks, expected, synergy = scores[x]
        # An extra identity slot can give a recruit and an upgrade.
        return ((expected if comparable else 0) + picks, synergy)

    return max((x for x in scores if scores[x][0] == best_count), key=priority)
