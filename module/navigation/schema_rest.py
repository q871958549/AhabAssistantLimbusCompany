"""Rest, tier growth and temporary E.G.O shard options for Schemacraft."""

from __future__ import annotations

from module.navigation.schema_types import Action, Observation, Word


def analysis_panel(words: tuple[Word, ...], joined: str, stop: tuple[str, ...]) -> bool:
    labels = (
        ("E.G.O异想解析", 257, 114),
        ("E.G.O泛用残片", 1091, 132),
        ("编队确认", 1534, 132),
        ("请选择要进行E.G.O异想解析的罪人。", 335, 173),
        ("取消", 2054, 1318),
        ("确认", 2334, 1318),
    )
    return (
        "图式构筑" in joined
        and "重新开始" not in joined
        and joined.count("确认") == 2
        and joined.count("取消") == 1
        and not any(t in joined for t in stop if t != "取消")
        and all(
            any(w.text == label and abs(w.x - x) < 55 and abs(w.y - y) < 23 and w.score > 0.92 for w in words)
            for label, x, y in labels
        )
    )


def rest_action(obs: Observation) -> Action | None:
    if (
        obs.page in {"rest_capped", "extra_ready"}
        and (roll := obs.button("额外投掷+1"))
        and abs(roll.x - 2136) < 55
        and abs(roll.y - 442) < 35
        and any("未使用的额外投掷可带入" in t.text for t in obs.words)
        and any("无可使用泛用残片同步的人格" in t.text for t in obs.words)
    ):
        if obs.page == "rest_capped":
            return Action("rest_extra", roll.x, 600)
        if (w := obs.button("选择")) and abs(w.x - 2233) < 45 and abs(w.y - 1207) < 25:
            return Action("claim_extra", w.x, w.y)
    if obs.page == "analysis_ready" and (w := obs.button("确认")) and abs(w.x - 2334) < 36 and abs(w.y - 1318) < 24:
        if obs.selected == (4, 2):
            return Action("analysis_apply", w.x, w.y)
        if obs.selected == (2, 0):
            return Action("analysis_last", w.x, w.y)
    if obs.page == "analysis" and obs.detail == "0":
        if not obs.eligible and (w := obs.button("取消")) and abs(w.x - 2054) < 38 and abs(w.y - 1318) < 23:
            return Action("close_analysis", w.x, w.y)
        return None
    if obs.page == "analysis" and obs.eligible:
        return Action("analysis_select", *obs.eligible[0])
    if obs.page == "rest_ego" and (w := obs.button("E.G.O异想解析")) and abs(w.x - 633) < 45 and abs(w.y - 1090) < 22:
        return Action("open_analysis", w.x, w.y)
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
    return None
