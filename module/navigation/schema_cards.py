"""Pure card and pack choices for the current Schemacraft run."""

from __future__ import annotations

import re

from module.navigation.page_graph import normalize
from module.navigation.schema_types import Action, Observation, Word


def sliver_marker(obs: Observation, *, ego: bool = False) -> Word | None:
    label = r"持有(?:的[一-鿿]{1,8})?E[.]G[.]O(?:泛用)?残片" if ego else r"持有(?:的[一-鿿]{1,8}|泛用)残片"
    # A previous pick retains its shard label until the whole pack is claimed.
    markers = [
        w
        for w in obs.words
        if 500 < w.y < 800
        and w.score > 0.87
        and re.fullmatch(label, normalize(w.text))
        and not any(abs(w.x - center) < 140 for center in obs.selected or ())
    ]
    return markers[0] if len(markers) == 1 else None


def quota(obs: Observation, *, ego: bool = False) -> tuple[int, int]:
    text = "".join(normalize(w.text) for w in obs.words if w.x > 2260 and w.y > 1220)
    if ego and not any("异想解析" in w.text and 890 < w.y < 1040 for w in obs.words) and "E.G" not in text:
        return (0, 0)
    if not ego and "人格" not in text and re.fullmatch(r"E[.]?G[.]?O[0-3]/[1-3]", text):
        # Only accept a missing identity quota if *every* refresh control is
        # under an E.G.O. A dropped label on a mixed pack is not zero picks.
        centers = [w.x - 18 for w in obs.words if w.text == "刷新" and 1020 < w.y < 1090]
        # The tier glyphs sometimes merge with the label. III has also
        # appeared as I川. Only accept strokes in the complete E.G.O grid.
        labels = [
            w.x
            for w in obs.words
            if 890 < w.y < 1040
            and (
                ("异想解析" in w.text and w.score > 0.88)
                or (w.score >= 0.8 and re.fullmatch(r"异想解析(?:[1IⅠ|]{1,3}|[ⅡⅢ川]|I川)", normalize(w.text)))
            )
        ]
        if (
            len(centers) == len(labels)
            and len(labels) in (5, 7)
            and all(abs(x - (1300 + 334 * (j - len(labels) // 2))) < 45 for j, x in enumerate(sorted(centers)))
            and all(abs(x - y) < 80 for x, y in zip(sorted(centers), sorted(labels)))
            and not any(w.text in {"编队", "替换人格"} and 340 < w.y < 420 for w in obs.words)
        ):
            return (0, 0)
    label = r"E[.]?G[.]?O" if ego else "人格"
    match = re.search(label + r"([0-3])/([1-3])", text)
    return tuple(map(int, match.groups())) if match else (-1, -1)


def card_action(obs: Observation, *, keep_team: bool = False) -> Action | None:
    count, total = quota(obs)
    have, want = quota(obs, ego=True)
    if obs.selected is not None and count + have != len(obs.selected):
        return None

    def picked(x: int) -> bool:
        return any(abs(x - center) < 140 for center in obs.selected or ())

    if keep_team and count > 0 and any("编入" in w.text and w.y > 1160 for w in obs.words):
        recruits = [w for w in obs.words if 345 < w.y < 415 and w.text == "编队" and w.score >= 0.90 and picked(w.x)]
        if len(recruits) == sum(w.text.count("编入") for w in obs.words if w.y > 1160):
            return Action(f"undo_{count}", recruits[0].x + 70, 640)
        return None
    if count == total and total >= 0 and 0 <= have < want:
        if marker := sliver_marker(obs, ego=True):
            return Action(f"ego_{have}", marker.x, marker.y)
        # Prefer open slots. A replacement can remove a key basic E.G.O.
        for item in sorted(obs.words, key=lambda w: -w.x):
            if picked(item.x) or not ("异想解析" in item.text and 890 < item.y < 1040):
                continue
            if any(330 < w.y < 430 and "替换" in w.text and abs(w.x - item.x) < 125 for w in obs.words):
                continue
            return Action(f"ego_{have}", item.x + 30, 650)
        alternatives = []
        for item in obs.words:
            if not (345 < item.y < 415 and item.score > 0.9 and not picked(item.x)):
                continue
            if not (m := re.fullmatch(r"E[.]G[.]O残片[+]([1-3])", normalize(item.text))):
                continue
            if any(
                normalize(w.text) == "替换E.G.O"
                and w.score > 0.90
                and abs(w.y - item.y) < 14
                and 115 < item.x - w.x < 175
                for w in obs.words
            ):
                alternatives.append((int(m[1]), item))
        if alternatives:
            _, best = max(alternatives, key=lambda pair: pair[0])
            return Action("convert_ego", best.x, best.y)
    if (
        count == total
        and total >= 0
        and total + want > 0
        and have == want
        and have >= 0
        and (w := obs.button("确定"))
        and 2120 < w.x < 2360
        and w.y > 1260
    ):
        return Action("take", w.x, w.y)
    if 0 <= count < total and (w := sliver_marker(obs)):
        return Action(f"card_{count}", w.x, w.y)
    if 0 <= count < total and (not count or obs.selected):
        choices = [w for w in obs.words if not picked(w.x) and 345 < w.y < 415 and w.text == "编队" and w.score >= 0.90]
        if keep_team or not choices or any("编入" in w.text and w.y > 1160 for w in obs.words):
            shards = []
            for w in obs.words:
                if (
                    picked(w.x)
                    or (w.text != "替换人格" and not (keep_team and w.text == "编队"))
                    or w.score < 0.90
                    or not 345 < w.y < 415
                ):
                    continue
                for item in obs.words:
                    if (
                        115 < item.x - w.x < 175
                        and abs(w.y - item.y) <= 12
                        and item.score > 0.90
                        and (m := re.fullmatch(r"(泛用)?残片[+]([1-3])", normalize(item.text)))
                    ):
                        shards.append(((w.text == "替换人格", not m[1], int(m[2])), item))
            if shards:
                _, best = max(shards, key=lambda pair: pair[0])
                return Action("shard_mode", best.x, best.y)
        if choices and not keep_team:

            def priority(w: Word) -> tuple[int, int]:
                return next(((rank + sync, sync) for x, rank, sync in obs.offers if abs(w.x + 70 - x) < 25), (0, 0))

            w = max(choices, key=priority)
            return Action(f"card_{count}", w.x + 70, 640)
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


def sinner_pack(obs: Observation) -> Action | None:
    """Prefer filling a missing slot, then focus the available pack on a regular starter."""
    order = (
        "格里高尔",
        "李箱",
        "奥提斯",
        "良秀",
        "罗佳",
        "希斯克利夫",
        "以实玛利",
        "浮士德",
        "默尔索",
        "堂吉诃德",
        "辛克莱",
        "鸿璐",
    )
    choices = []
    for w in obs.words:
        if w.score < 0.91 or min(abs(w.y - 390), abs(w.y - 749)) > 25:
            continue
        name = next((n for n in order if w.text.endswith(n)), None)
        if name is None:
            continue
        cx = min((376 + 363 * i for i in range(6)), key=lambda x: abs(w.x - x))
        if abs(w.x - cx) > 100:
            continue
        occupied = any(t.text == "当前编队中" and abs(t.x - cx) < 100 and abs(t.y - w.y - 196) < 30 for t in obs.words)
        choices.append((occupied, order.index(name), cx, 490 if w.y < 550 else 850))
    if choices:
        _, _, x, y = min(choices)
        return Action("target_pack", x, y)
    return None


def skip_warning(words: tuple[Word, ...], joined: str, stop: tuple[str, ...]) -> bool:
    labels = (
        ("诱惑", 170, 132),
        ("拒绝", 2042, 430),
        ("维持当前战斗编队。", 2031, 778),
        ("有未领取的奖励", 1281, 512),
        ("不领取3项可领奖励中的任何一项，直接跳过。", 1269, 674),
        ("仍要继续吗？", 1271, 720),
        ("取消", 1135, 919),
        ("确认", 1500, 919),
    )
    return (
        "图式构筑" in joined
        and "重新开始" not in joined
        and joined.count("确认") == joined.count("取消") == 1
        and not any(t in joined for t in stop if t not in {"取消", "仍要继续"})
        and all(
            any(w.text == label and abs(w.x - x) < 45 and abs(w.y - y) < 23 and w.score > 0.92 for w in words)
            for label, x, y in labels
        )
    )


def outis_upgrade(words: tuple[Word, ...], joined: str, stop: tuple[str, ...]) -> bool:
    labels = (
        ("诱惑", 171, 132),
        ("拒绝", 2041, 439),
        ("替换人格", 1281, 336),
        ("要替换奥提斯的人格吗？", 1279, 486),
        ("G公司部长", 1039, 824),
        ("蜘蛛巢中指父辈", 1522, 824),
        ("替换", 1477, 1097),
    )
    return (
        "图式构筑" in joined
        and "投掷次数" in joined
        and not any(t in joined for t in (*stop, "确认", "重新开始") if t != "取消")
        and joined.count("取消") == 1
        and joined.count("替换") == 3
        and any(
            w.text in {"取消", "×取消"} and abs(w.x - 1112) < 50 and abs(w.y - 1097) < 22 and w.score > 0.90
            for w in words
        )
        and all(
            any(w.text == label and abs(w.x - x) < 40 and abs(w.y - y) < 20 and w.score > 0.94 for w in words)
            for label, x, y in labels
        )
    )


def outis_ego(words: tuple[Word, ...], joined: str) -> bool:
    """The two alternative equipment orders award the same three shards."""
    labels = (
        ("诱惑", 171, 132),
        ("持有E.G.O泛用残片", 1635, 179),
        ("替换E.G.O", 1281, 352),
        ("要替换奥提斯的E.G.O吗？", 1279, 439),
        ("魔弹", 1039, 849),
        ("悲惨假日", 1519, 849),
        ("领取残片", 1082, 1052),
        ("替换", 1491, 1052),
    )
    lines = (
        ("替换：装备悲惨假日魔弹→3枚EGO泛用残片", 471),
        ("领取残片：装备魔弹悲惨假日→3枚EGO泛用残片", 503),
    )
    return (
        "图式构筑" in joined
        and "重新开始" not in joined
        and "确认" not in joined
        and joined.count("领取残片") == 2
        and joined.count("替换") == 4
        and all(
            any(
                normalize(w.text) == label and abs(w.x - x) < 44 and abs(w.y - y) < 22 and w.score > 0.94 for w in words
            )
            for label, x, y in labels
        )
        and all(
            any(
                re.sub('[“”"·・.]', "", normalize(w.text)) == text
                and abs(w.x - 1281) < 45
                and abs(w.y - y) < 13
                and w.score > 0.85
                for w in words
            )
            for text, y in lines
        )
    )
