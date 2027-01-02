"""Schemacraft defeat and terminal receipts, isolated from ordinary fight rewards."""

from __future__ import annotations

import pytest
from PIL import Image

from module.navigation.schemacraft import Word, decide, identify, received
from module.perception.schemacraft import observe


def loss_words(left: str = "2") -> tuple[Word, ...]:
    return (
        Word("战斗报告", 217, 100, 1),
        Word("双方体力", 150, 410, 1),
        Word("战斗记录", 1356, 407, 1),
        Word("友方单位拼点胜利数20/59[34%]", 1510, 118, 0.98),
        Word("友方单位阵亡", 1424, 167, 1),
        Word("重试", 1763, 1318, 1),
        Word(f"(剩余{left}次）", 1936, 1318, 0.91),
        Word("确认", 2286, 1319, 1),
        Word("测试期间，图式构筑的运行流程与界面展示可能发生调整", 394, 1401, 0.99),
    )


@pytest.mark.parametrize("left", ["0", "3", "S", "", "无限"])
def test_never_guess_remaining_retries(left: str) -> None:
    assert not decide(identify(loss_words(left)))


def test_defeat_report_requires_red_failure_and_never_confirms_end(monkeypatch) -> None:
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: loss_words())
    frame = Image.new("RGB", (2560, 1440))
    assert not decide(observe(frame, None))
    frame.paste((80, 15, 15), (800, 1090, 910, 1210))
    assert not decide(observe(frame, None))
    frame.paste((40, 75, 188), (1942, 1307, 1958, 1320))
    page = observe(frame, None)
    assert decide(page).kind == "retry_2" and decide(page).x == 1763
    assert not received("reward", page)
    for warning in ("取消", "购买", "放弃", "重新开始", "确认", "重试次数已耗尽"):
        assert identify(loss_words() + (Word(warning, 1280, 820, 1),)).page == "blocked"


def retry_prep(count=12):
    return tuple(
        Word(t, 1200, 110, 1)
        for t in ("开始战斗", "参战人数", "防御策略", "简报", "图式构筑", "中指", "剑契组", "双钩海盗团", "蜘蛛巢之刃")
    ) + (
        Word("Strat.", 1750, 1332, 1),
        Word(f"{count}/12", 1389, 110, 1),
    )


def test_rotation_only_after_defeat_and_never_in_regular_teams(monkeypatch) -> None:
    from module.navigation.schemacraft import Observation

    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: retry_prep())
    frame = Image.new("RGB", (2560, 1440))
    for i, code in enumerate("FFBFFFFBFFBB"):
        x, y = 593 + 273 * (i % 6), 500 + 397 * (i // 6)
        frame.paste((221, 169, 26) if code == "F" else (30, 174, 212), (x - 110, y - 20, x + 110, y + 20))
    page = observe(frame, None)
    assert page.detail == "FFBFFFFBFFBB"
    assert decide(page).kind == "strategy"
    drop = decide(page, retry_left=2)
    assert drop.kind == "bench_4" and drop.x > 1500
    assert not received(drop.kind, page)
    changed = Observation("prep", retry_prep(11), "FFFF-FFBFFBB")
    assert received(drop.kind, changed)
    assert decide(changed, retry_left=2).kind == "return_4"
    assert not decide(Observation("prep", retry_prep(11), ""), retry_left=2)
    assert not decide(Observation("lobby", retry_prep(), page.detail), retry_left=2)
    complete = Observation("prep", retry_prep(), "FFFFBFBFFBFB")
    assert decide(complete, retry_left=2).kind == "strategy"


def test_report_retry_history_is_not_a_second_button(monkeypatch) -> None:
    history = (Word("重试", 120, 168, 1), Word("#1", 445, 168, 1), Word("#2", 614, 168, 0.98))
    defeat = loss_words("1") + history
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: defeat)
    frame = Image.new("RGB", (2560, 1440))
    frame.paste((80, 15, 15), (800, 1090, 910, 1210))
    frame.paste((40, 75, 188), (1942, 1307, 1958, 1320))
    assert not decide(observe(frame, None))
    frame.paste((0, 0, 0), (1942, 1307, 1958, 1320))
    frame.paste((40, 75, 188), (1949, 1307, 1955, 1330))
    action = decide(observe(frame, None))
    assert action.kind == "retry_1" and action.x == 1763
    win = tuple(w for w in defeat if w.text != "重试" or w.y < 200)
    assert identify(win).page == "report"
    assert not decide(identify(defeat + (Word("重试", 1450, 920, 1),)))


def test_retry_budget_must_decrease_in_the_same_encounter(tmp_path) -> None:
    from module.navigation.schemacraft import Observation
    from tasks.schemacraft import Run

    page = Observation("retry", loss_words(), "2")
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: page, lambda _: pytest.fail("duplicate attempt"))
    run.record(active=True, retry_left=2)
    assert run.step() == "save_conflict"


def test_last_attempt_promotes_next_backup_only_on_this_lineup() -> None:
    from module.navigation.schemacraft import Observation

    words = retry_prep() + (Word("黑兽-卯", 1729, 1025, 0.99), Word("六协会", 2017, 597, 0.99))
    before = Observation("prep", words, "FFFFBFBFFBBF")
    assert decide(before, retry_left=1).kind == "bench_5"
    assert decide(before, retry_left=2).kind == "strategy"
    assert decide(Observation("prep", words, "FFFFB-BFFBFF"), retry_left=1).kind == "return_5"
    assert decide(Observation("prep", words, "FFFFBBBFFBFF"), retry_left=1).kind == "strategy"


def test_capture_waits_for_same_managed_process_only(monkeypatch) -> None:
    from scripts.ops import schemacraft as cli

    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    owner = (8123, ":2")
    responses = iter((None, owner, None, (9123, ":2"), None, None, None))
    monkeypatch.setattr(cli.box_sync, "session", lambda: next(responses))
    assert cli.same_capture_owner(owner)
    assert not cli.same_capture_owner(owner)
    assert not cli.same_capture_owner(owner)


def result_words() -> tuple[Word, ...]:
    return (
        Word("最终战斗结果", 230, 97, 1),
        Word("图式构筑通行证经验+310", 611, 103, 0.99),
        Word("图式进度", 1677, 98, 0.99),
        Word("5/5", 1799, 96, 1),
        Word("战斗次数", 1957, 99, 1),
        Word("构筑成功", 142, 166, 1),
        Word("参与人格", 128, 243, 1),
        Word("伤害记录", 128, 856, 1),
        Word("常规遭遇战10次，精锐遭遇战2次，头目遭遇战5次", 2212, 858, 0.95),
        Word("确认", 2236, 1319, 1),
    )


def test_settle_exact_complete_progress_with_pass_reward_only() -> None:
    page = identify(result_words())
    assert received("reward", page)
    assert page.detail == "5/5+310"
    assert decide(page).kind == "settle"
    for index in range(len(result_words())):
        words = result_words()[:index] + result_words()[index + 1 :]
        assert not decide(identify(words))
        assert not received("reward", identify(words))
    for bad in ("重新开始", "取消", "放弃", "确认", "构筑失败", "重置已结束"):
        assert not decide(identify(result_words() + (Word(bad, 1260, 930, 1),)))


def test_cannot_settle_without_own_fifth_boss_win(tmp_path, monkeypatch) -> None:
    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    run = Run(
        tmp_path,
        lambda: Image.new("RGB", (8, 8)),
        lambda _: identify(result_words()),
        lambda _: pytest.fail("unexpected"),
    )
    for state in (
        dict(active=True, section=4, before="report", after="clear"),
        dict(active=True, section=5, before="cards", after="clear"),
        dict(active=False, section=5, before="report", after="clear"),
    ):
        run.record(**state)
        assert run.step() == "save_conflict"


def pass_words() -> tuple[Word, ...]:
    return (
        Word("通行证等级提升", 1279, 566, 1),
        Word("图式构筑通行证", 1170, 723, 1),
        Word("每周经验上限", 1126, 858, 1),
        Word("确认", 1306, 1025, 1),
    )


def test_pass_receipt_uses_only_the_foreground_confirmation() -> None:
    page = identify(result_words() + pass_words())
    assert received("settle", page)
    assert not received("reward", page)
    assert decide(page).kind == "dismiss_pass" and decide(page).y == 1025
    assert not decide(identify(pass_words()))
    assert not decide(identify(result_words() + pass_words() + (Word("购买", 1000, 840, 1),)))
    assert not decide(identify(result_words() + pass_words()[:-1]))


@pytest.mark.parametrize("popup", [True, False])
def test_whole_settlement_stops_on_drive_without_entering_another_run(tmp_path, monkeypatch, popup) -> None:
    from module.navigation.schemacraft import Observation
    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    pages = [identify(result_words())]
    if popup:
        pages.append(identify(result_words() + pass_words()))
    new = Observation("new", (Word("进入", 2176, 1216, 1),))
    pages.extend([new, Observation("drive", ())])
    clicks = []
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: pages[len(clicks)], clicks.append)
    run.record(
        before="report",
        after="clear",
        active=True,
        section=5,
        evidence="last-reward",
        entered=run.started_ns if not popup else None,
    )
    assert run.play(10) == "cleared"
    assert [a.kind for a in clicks] == ["settle"] + (["dismiss_pass"] if popup else []) + ["result_back"]
    assert not run.state["active"] and run.state["pending"] is None
    assert run.state["last_clear"]["result"] == "5/5+310"
    assert run.state["last_clear"]["single_process"] is (not popup)


def test_new_entrance_after_partial_result_still_locks_save(tmp_path, monkeypatch) -> None:
    from module.navigation.schemacraft import Observation
    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    new = Observation("new", (Word("进入", 2176, 1216, 1),))
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: new, lambda _: pytest.fail("new game"))
    run.record(active=True, section=5, result="5/5+310", before="report", after="new")
    assert run.step() == "save_conflict"


def test_post_clear_random_draft_needs_four_empty_slots_and_local_count(monkeypatch) -> None:
    words = (
        tuple(
            Word(t, 920, 97, 1)
            for t in (
                "初始编队",
                "随机编队",
                "手动编队",
                "构筑开始",
                "0/4",
                "随机编队列表0/3",
                "剩余次数",
                "图式构筑通行证经验+40%",
            )
        )
        + (Word("刷新随机编队", 1963, 1311, 1),)
        + tuple(Word("可编队", x, 627, 1) for x in (475, 1014, 1551, 2090))
    )
    frame = Image.new("RGB", (2560, 1440))
    count = Word("3", 1807, 1311, 1)
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda a, b, box=None: (count,) if box else words)
    empty = observe(frame, None)
    assert received("enter", empty)
    assert decide(empty).kind == "random_first"
    assert decide(empty, pause=True).kind == "back_empty"
    assert not received("random_first", empty)
    assert not decide(identify(words[:-1]))
    count = Word("0", 1807, 1311, 1)
    assert not decide(observe(frame, None))
    count = Word("3", 1807, 1311, 0.70)
    assert not decide(observe(frame, None))


def test_negative_roster_offers_back_out_and_repick_only_new_recruit() -> None:
    from module.navigation.schemacraft import Observation

    values = tuple(
        Word("构筑力-" + n, x, y, 1)
        for x, y, n in [(995, 422, "2"), (1280, 422, "14"), (1567, 422, "68"), (995, 759, "2"), (1281, 759, "48")]
    )
    cancel = Word("取消", 1121, 1290, 1)
    obs = Observation("limit", values + (cancel,))
    assert decide(obs).kind == "keep_team"
    assert not decide(obs, keep_team=True)
    assert not decide(Observation("limit", values))
    words = (
        Word("编队", 559, 385, 1),
        Word("替换人格", 895, 386, 1),
        Word("替换人格", 1230, 386, 1),
        Word("残片+1", 1372, 386, 1),
        Word("确定", 2247, 1322, 1),
        Word("持有的默尔索残片", 967, 689, 1),
    )
    full = Observation(
        "cards", words + (Word("人格2/2", 2420, 1318, 1), Word("编入堂吉诃德", 500, 1218, 1)), selected=(632, 967)
    )
    assert received("keep_team", full)
    action = decide(full, keep_team=True)
    assert action.kind == "undo_2" and action.x == 629
    assert not received(action.kind, full)
    one = Observation("cards", words + (Word("人格1/2", 2420, 1318, 1),), selected=(967,))
    assert received(action.kind, one)
    assert decide(one, keep_team=True).kind == "shard_mode"


def test_two_excess_recruits_must_cancel_and_undo_one_at_a_time() -> None:
    from module.navigation.schemacraft import Observation

    words = tuple(
        Word(t, 240, 100, 1)
        for t in ("图式构筑", "超出编队人数", "选择2名人格移除", "所选项目", "目前的构筑力", "编入良秀，编入辛克莱")
    ) + (Word("移除", 1425, 1290, 1), Word("取消", 1121, 1290, 1), Word("构筑力+5", 995, 420, 1))
    page = identify(words)
    assert received("take", page)
    assert decide(page).kind == "keep_team"
    assert not decide(identify(words + (Word("放弃", 1220, 800, 1),)))
    base = (
        Word("编队", 894, 385, 1),
        Word("编队", 1561, 385, 1),
        Word("残片+1", 1039, 385, 1),
        Word("残片+1", 1706, 385, 1),
    )
    for i in (2, 1, 0):
        row = base + (
            Word(f"人格{i}/2", 2420, 1319, 1),
            Word("编入良秀，编入辛克莱" if i == 2 else "编入辛克莱" if i else "未选择", 412, 1216, 1),
        )
        current = Observation("cards", row, selected=(966, 1634)[2 - i :])
        assert decide(current, keep_team=True).kind == (f"undo_{i}" if i else "shard_mode")


def test_when_all_ego_slots_are_full_choose_slivers_instead_of_replacing() -> None:
    from module.navigation.schemacraft import Observation

    base = (
        Word("人格1/1", 2422, 1298, 1),
        Word("E.G.O0/1", 2419, 1338, 1),
        Word("替换E.G.O", 1581, 385, 1),
        Word("E.G.O残片+1", 1726, 385, 1),
        Word("替换E.G.O", 1915, 385, 1),
        Word("E.G.O残片+2", 2059, 385, 1),
        Word("异想解析", 1607, 965, 1),
        Word("异想解析", 1941, 965, 1),
    )
    obs = Observation("cards", base, selected=(1281,))
    assert decide(obs).kind == "convert_ego" and decide(obs).x == 2059
    assert not received("convert_ego", obs)
    alternative = Observation("cards", base + (Word("异想解析", 928, 965, 1),), selected=(1281,))
    assert decide(alternative).kind == "ego_0" and decide(alternative).x < 1100
    preview = Observation("cards", base + (Word("持有E.G.O泛用残片", 1986, 689, 0.99),), selected=(1281,))
    assert received("convert_ego", preview)
    assert decide(preview).kind == "ego_0" and decide(preview).x == 1986


def test_merged_gain_is_valid_only_in_the_modal_header() -> None:
    from module.navigation.schemacraft import Observation

    base = (Word("移除", 1425, 1290, 1), Word("构筑力+11", 710, 422, 1))
    page = Observation("swap_ready", base + (Word("目前的构筑力415+33", 1873, 177, 1),), "710,552")
    assert decide(page).kind == "swap_done"
    for bad in ("目前的构筑力415-33", "目前的构筑力415+0", "相关+33"):
        assert not decide(Observation("swap_ready", base + (Word(bad, 1873, 177, 1),), "710,552"))
    assert not decide(Observation("swap_ready", base + (Word("目前的构筑力415+33", 1460, 80, 1),), "710,552"))


def test_protect_dieci_rodion_if_a_positive_alternative_is_shown() -> None:
    from module.navigation.schemacraft import Observation

    words = (
        Word("构筑力+11", 710, 422, 1),
        Word("/Dieci协会南部4科", 708, 629, 0.99),
        Word("构筑力+2", 709, 759, 1),
        Word("G公司部长", 710, 966, 1),
        Word("目前的构筑力415+33", 1873, 177, 1),
        Word("移除", 1425, 1290, 1),
    )
    assert decide(Observation("limit", words)).y == 889
    assert decide(Observation("swap_ready", words, "710,552")).kind == "bench_swap"
    assert decide(Observation("swap_ready", words, "709,889")).kind == "swap_done"


def alley() -> tuple[Word, ...]:
    return (
        Word("熟悉又陌生的小巷", 278, 125, 0.98),
        Word("周围暗下来了。取出终端，确认一下时间吧。", 1957, 136, 1),
        Word("不知何处传来了音乐声。是欢快的曲调。", 1923, 418, 1),
        Word("某物的吠叫声。", 1745, 699, 0.98),
        Word("获得最终头目→？？？[推荐属性：打击·怠情·傲慢]", 1980, 838, 0.93),
        Word("不感兴趣。继续前行吧。", 1808, 981, 1),
        Word("未解锁-需要击败？？？？？？？？？", 1918, 1036, 0.97),
        Word("BETA 图式构筑的运行流程与界面展示可能发生调整", 394, 1402, 1),
    )


def test_alley_confirmation_in_story_is_not_a_button() -> None:
    obs = identify(alley())
    assert received("move", obs)
    assert decide(obs).kind == "choose_hounds"
    assert not decide(identify(alley() + (Word("确认", 1300, 920, 1),)))
    assert not decide(identify(alley() + (Word("取消", 1130, 920, 1),)))
    assert not decide(identify(alley() + (Word("未解锁", 1800, 776, 1),)))
    assert not decide(identify(tuple(w for w in alley() if "推荐属性" not in w.text)))


def test_alley_commit_requires_shifted_option_and_its_own_checkmark() -> None:
    label = Word("确认", 2311, 760, 1)
    assert not decide(identify(alley() + (label,)))
    selected = tuple(Word(w.text, 1639, w.y, w.score) if w.y == 699 else w for w in alley())
    page = identify(selected + (label,))
    assert received("choose_hounds", page)
    assert decide(page).kind == "alley_confirm" and decide(page).y == 822
    assert not decide(identify(selected + (Word("确认", 2311, 477, 1),)))
    assert not decide(identify(selected + (label, Word("放弃", 799, 699, 1))))


def test_one_step_return_through_cleared_node_needs_inbound_blue_edge() -> None:
    import numpy as np

    from module.perception.schemacraft import route

    rgb = np.full((1440, 2560, 3), 100, np.uint8)
    rgb[345:435, 905:995] = (205, 30, 25)
    rgb[710:730, 1320:1520] = (58, 76, 190)
    rgb[645:795, 1535:1685] = 20
    assert route(rgb) is None
    rgb[710:730, 1000:1200] = (58, 76, 190)
    assert route(rgb) is None
    rgb[645:795, 875:1025] = 20
    assert route(rgb) == (950, 720)
    rgb[545:566, 942:958] = (58, 76, 190)
    assert route(rgb) == (950, 390)


def test_visited_rest_is_travel_not_a_second_rest_reward() -> None:
    from module.navigation.schemacraft import Observation

    words = (
        Word("第3图式", 233, 123, 1),
        Word("休息·已造访的房间", 2290, 104, 0.96),
        Word("构筑力519", 381, 1207, 0.94),
        Word("进入表象", 2250, 1288, 1),
        Word("图式构筑", 394, 1402, 1),
    )
    obs = identify(words)
    assert received("preview", obs)
    assert decide(obs).kind == "revisit"
    assert not received("revisit", Observation("map", ()))
    assert received("revisit", Observation("map", words, "ready"))
    assert not decide(identify(words + (Word("确认", 1300, 930, 1),)))
    assert not decide(identify(words[1:]))


def test_when_uptie_reward_is_disabled_take_identified_pack_bonus() -> None:
    from module.navigation.schemacraft import Observation

    words = (
        Word("图式通关奖励", 289, 136, 1),
        Word("刷新次数+3", 379, 490, 1),
        Word("获得3次刷新次数。", 368, 611, 1),
        Word("投有可提高同步阶段的人格。", 994, 612, 0.96),
        Word("+1个所选罪人的卡包（等级4~5）", 369, 653, 1),
        Word("确认", 2295, 1317, 1),
    )
    action = decide(identify(words))
    assert action.kind == "boss_bonus" and action.x == 379
    assert received(action.kind, Observation("boss_ready", words))
    assert not decide(identify(tuple(w for w in words if w.x != 369)))
    assert not decide(identify(words + (Word("取消", 1220, 868, 1),)))


def test_choose_pack_for_unrepresented_sinner_first() -> None:
    words = (
        Word("图式通关奖励：罪人卡包", 640, 131, 1),
        Word("确认", 2295, 1318, 1),
        Word("图式构筑", 394, 1402, 1),
        Word("4-5格里高尔", 2169, 748, 1),
        Word("4-5李箱", 317, 390, 1),
        Word("4-5奥提斯", 1787, 749, 1),
        Word("当前编队中", 765, 586, 1),
        Word("当前编队中", 1128, 586, 1),
    )
    obs = identify(words)
    assert received("boss_claim", obs)
    assert decide(obs).kind == "target_pack" and decide(obs).x > 2000
    assert decide(identify(words + (Word("当前编队中", 2217, 945, 1),))).x < 2000
    assert not decide(identify(words + (Word("取消", 1135, 919, 1),)))


def test_sinner_pack_confirmation_needs_selected_icon_and_matching_target(monkeypatch) -> None:
    from tasks.schemacraft import Run

    words = (
        Word("图式通关奖励：罪人卡包", 640, 131, 1),
        Word("确认", 2295, 1318, 1),
        Word("图式构筑", 394, 1402, 1),
        Word("4-5格里高尔", 2169, 748, 1),
        Word("当前编队中", 765, 586, 1),
    )
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    frame = Image.new("RGB", (2560, 1440))
    frame.paste((30, 48, 160), (2150, 1270, 2420, 1350))
    assert not decide(observe(frame, None))
    frame.paste((40, 60, 165), (2076, 735, 2306, 965))
    page = observe(frame, None)
    assert received("target_pack", page)
    assert decide(page).kind == "claim_sinner"
    assert Run._swap_matches(page, dict(kind="target_pack", x=2191, y=850))
    assert not Run._swap_matches(page, dict(kind="target_pack", x=1828, y=850))


def test_first_temptation_explanation_is_not_a_live_choice() -> None:
    words = tuple(
        Word(t, 375, 909, 1)
        for t in (
            "诱惑",
            "在诱惑的表象中可以接受人格与E.G.O的提案",
            "选择拒绝即可保持现有战斗编队",
            "消耗掷骰次数",
            "累计图式歪曲",
        )
    )
    page = identify(words)
    assert received("move", page)
    assert decide(page).kind == "help_tempt"
    assert not decide(identify(words + (Word("确认", 1304, 915, 1),)))


def tempt_words() -> tuple[Word, ...]:
    return (
        Word("诱惑", 170, 132, 1),
        Word("骰子投掷次数", 2043, 132, 0.98),
        Word("拒绝", 2042, 439, 1),
        Word("维持当前战斗编队。", 2032, 774, 1),
        Word("选择", 2234, 1207, 1),
        Word("图式构筑", 394, 1402, 1),
        Word("构筑力+30", 1548, 1068, 1),
        Word("同步2阶段的人格+E.G.O", 1546, 422, 1),
    )


def test_temptation_keeps_team_when_penalty_or_replacement_present(monkeypatch) -> None:
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: tempt_words())
    frame = Image.new("RGB", (2560, 1440))
    frame.paste((214, 20, 20), (535, 312, 565, 348))
    frame.paste((214, 20, 20), (1032, 312, 1062, 348))
    frame.paste((178, 95, 30), (1410, 488, 1560, 592))
    page = observe(frame, None)
    assert received("help_tempt", page)
    assert decide(page).x == 1547
    frame.paste((144, 100, 30), (1420, 798, 1510, 923))
    assert decide(observe(frame, None)).x == 2042
    frame.paste((0, 0, 0), (1420, 798, 1510, 923))
    frame.paste((214, 20, 20), (1527, 312, 1557, 348))
    assert decide(observe(frame, None)).x == 2042
    assert not decide(identify(tempt_words() + (Word("取消", 1060, 946, 1),)))


def test_confirm_temptation_requires_matching_choice_and_button(monkeypatch) -> None:
    from tasks.schemacraft import Run

    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: tempt_words())
    frame = Image.new("RGB", (2560, 1440))
    frame.paste((30, 40, 160), (2070, 1165, 2400, 1240))
    assert not decide(observe(frame, None))
    for x in (2042 - 229, 2042 + 194):
        frame.paste((32, 39, 95), (x, 540, x + 35, 1030))
    obs = observe(frame, None)
    assert Run._swap_matches(obs, dict(kind="tempt_pick", x=2042, y=600))
    assert not Run._swap_matches(obs, dict(kind="tempt_pick", x=1547, y=600))
    assert decide(obs).kind == "tempt_confirm"


def test_elite_ego_only_seven_offers_require_complete_evidence() -> None:
    from module.navigation.schemacraft import Observation

    centers = (299, 633, 967, 1300, 1634, 1968, 2301)
    words = tuple(Word("刷新", x + 18, 1054, 1) for x in centers) + tuple(
        Word("异想解析", x - 44, 966, 1) for x in centers
    )
    base = (Word("确定", 2246, 1321, 1), Word("替换E.G.O", 2230, 385, 1))
    for n in range(4):
        obs = Observation(
            "cards", words + base + (Word(f"E.G.O {n}/3", 2418, 1317, 0.89),), selected=centers[6 - n : 6]
        )
        action = decide(obs)
        assert action.kind == ("take" if n == 3 else f"ego_{n}")
        if n < 3:
            assert abs(action.x - centers[5 - n]) < 55
    missing = Observation("cards", words[1:-1] + base + (Word("E.G.O0/3", 2418, 1317, 0.89),), selected=())
    assert not decide(missing)


def test_exhausted_report_requires_third_tab_loss_and_absent_retry(monkeypatch) -> None:
    words = tuple(w for w in loss_words() if w.x not in (1763, 1936)) + (
        Word("#3", 781, 168, 1),
        Word("#2", 613, 168, 1),
    )
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    image = Image.new("RGB", (2560, 1440))
    image.paste((80, 15, 15), (800, 1090, 910, 1210))
    assert not decide(observe(image, None))
    image.paste((30, 50, 190), (720, 148, 845, 189))
    assert decide(observe(image, None)).kind == "ack_defeat"
    image.paste((255, 255, 255), (1720, 1300, 1790, 1340))
    assert not decide(observe(image, None))


def defeat_words() -> tuple[Word, ...]:
    body = tuple(
        w for w in result_words() if w.text not in {"构筑成功", "图式构筑通行证经验+310"} and "遭遇战" not in w.text
    )
    return body + (
        Word("构筑失败·失败关卡-第5图式最终头目遭遇战", 481, 167, 0.95),
        Word("图式构筑通行证经验+201", 612, 104, 0.99),
        Word("[常规遭遇战11次，精锐遭遇战3次，头目遭遇战4次】", 2215, 858, 1),
    )


def test_full_progress_and_pass_experience_are_not_a_victory(tmp_path, monkeypatch) -> None:
    from module.navigation.schemacraft import Observation
    from tasks.schemacraft import Run

    page = identify(defeat_words())
    assert page.page == "lost" and page.detail == "lost:5/5+201"
    assert not received("reward", page)
    assert received("ack_defeat", page)
    assert not decide(identify(defeat_words() + (Word("构筑成功", 142, 166, 1),)))
    assert not decide(identify(defeat_words() + (Word("放弃", 2250, 1310, 1),)))
    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    clicks = []
    pages = [
        page,
        identify(defeat_words() + pass_words()),
        Observation("new", (Word("进入", 2176, 1216, 1),)),
        Observation("drive", ()),
    ]
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: pages[len(clicks)], clicks.append)
    run.record(before="report", after="lost", active=True, section=5, evidence="last-ack_defeat", retry_left=1)
    assert run.play(2) == "defeated"
    assert [a.kind for a in clicks] == ["settle_loss", "dismiss_pass", "result_back"]
    assert run.state["last_loss"]["result"] == "lost:5/5+201"
    assert not run.state["active"] and "last_clear" not in run.state


def test_opening_final_board_takes_nearby_normal_fight_over_higher_level_elite() -> None:
    import numpy as np

    from module.perception.schemacraft import route

    rgb = np.zeros((1440, 2560, 3), np.uint8)
    rgb[666:777, 248:336] = (225, 27, 25)
    rgb[995:1105, 895:1005] = (90, 115, 233)
    rgb[995:1105, 1225:1335] = (90, 115, 233)
    yy, xx = np.indices((90, 90))
    rgb[1005:1095, 1235:1325][abs(yy + xx - 89) < 10] = (86, 102, 160)
    assert route(rgb, stage=5) == (950, 1050)
    # Four rolls left, distinguish the thin top and full crossbar from a 1.
    glyph = rgb[1059:1107, 2361:2382]
    glyph[:, 12:19] = 220
    glyph[8:23, :7] = 220
    glyph[22:28, :] = 220
    assert route(rgb, stage=4) == (950, 1050)
    assert route(rgb, stage=5) == (1280, 1050)
    glyph[:] = 0
    glyph[:, 9:16] = 210
    assert route(rgb, stage=5) == (950, 1050)


def test_two_red_nodes_prefer_the_reachable_boss_not_the_alley() -> None:
    import numpy as np

    from module.perception.schemacraft import route

    a = np.zeros((1440, 2560, 3), dtype=np.uint8)
    a[330:450, 1220:1340] = (200, 25, 30)
    a[360:409, 1270:1280] = 205
    a[420:685, 1270:1290] = (60, 97, 196)
    a[:149, 914:986] = (200, 25, 30)
    a[156:362, 941:957] = (62, 96, 193)
    a[665:775, 565:675] = (60, 97, 196)
    assert route(a, stage=3) == (950, 60)
    a[156:362, 941:957] = 0
    assert route(a, stage=3) == (620, 720)
    a[330:450, 1220:1340] = (200, 25, 30)
    assert route(a, stage=3) == (1280, 390)


def test_post_exp_daily_only_recovers_known_award_and_never_resends(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    from scripts.ops import relaunch_and_login as login
    from scripts.ops import schema_care

    plan = SimpleNamespace(day="2027-01-02", data={}, status=lambda: "pending", check_day=lambda: None)
    monkeypatch.setattr(schema_care.daily_schedule, "DailyPlan", lambda: plan)
    monkeypatch.setattr(schema_care.time, "sleep", lambda _: None)
    monkeypatch.setattr(login, "ocr_pairs", lambda *_: [])
    monkeypatch.setattr(login, "_poster_fading", lambda *_: False)
    clicks = []
    targets = iter([("award", 1310, 944)] * 2 + [("close", 2314, 327)] * 2 + [("award", 1310, 944)])
    monkeypatch.setattr(login, "_attendance_target", lambda *_: next(targets))

    def recover() -> None:
        schema_care.resume_attendance(tmp_path, lambda: Image.new("RGB", (8, 8)), None, clicks.append, lambda: True)

    recover()
    assert not clicks
    plan.data.update(exp_returned=True, exp_before=35, exp_after=None)
    recover()
    recover()
    assert [(x.x, x.y) for x in clicks] == [(1310, 944), (2314, 327)]


def test_no_charge_exception_needs_all_five_balances_and_account_xp() -> None:
    from scripts.ops.schema_care import unchanged_experience

    stable = [(32, 14, 137, 51), (32, 14, 137, 51), (32, 15, 137, 51), (32, 15, 137, 51), (32, 15, 137, 51)]
    assert unchanged_experience(stable, 32)
    assert not unchanged_experience(stable[:4], 32)
    for altered in (
        None,
        (29, 14, 137, 51),
        (32, 15, 137, 50),
        (32, 16, 136, 51),
        (32, 31, 137, 51),
        (32, 13, 137, 51),
    ):
        assert not unchanged_experience(stable[:2] + [altered] + stable[3:], 32)


def test_daily_xp_marker_is_invariant_to_poster_but_not_progress() -> None:
    from module.perception.schema_daily import xp_edge

    frame = Image.new("RGB", (2560, 1440))
    assert xp_edge(frame) is None
    frame.paste((161, 2, 2), (245, 1319, 253, 1360))
    assert xp_edge(frame) == 51
    frame.paste((34, 0, 0), (245, 1319, 253, 1360))
    assert xp_edge(frame) == 51
    frame.paste((161, 2, 2), (245, 1316, 253, 1360))
    assert xp_edge(frame) == 48


def test_zero_debit_recovery_needs_same_game_and_does_not_increase_exp_count(tmp_path, monkeypatch) -> None:
    import os
    import time
    from types import SimpleNamespace

    from module.perception import schema_daily
    from scripts.ops import daily_schedule as daily
    from scripts.ops import mirror_recovery, schema_care
    from scripts.ops.mirror_state import write_json

    now = time.time()
    monkeypatch.setattr(daily, "STATE", tmp_path / "daily")
    monkeypatch.setattr(daily, "OPS", tmp_path)
    monkeypatch.setattr(daily.daily_refill, "game_day", lambda *args: "2027-01-02")
    monkeypatch.setattr(mirror_recovery, "current_game_start", lambda: now - 900)
    monkeypatch.setattr(schema_care.time, "sleep", lambda _: None)
    write_json(tmp_path / "attendance.json", dict(day="2027-01-02", sent=["award", "close"]))
    plan = daily.DailyPlan()
    for i, age in enumerate((600, 300, 240)):
        path = tmp_path / f"daily_20270102_050{i}00" / "diag_post_daily_lobby.png"
        path.parent.mkdir()
        Image.new("RGB", (8, 8)).save(path)
        os.utime(path, (now - age, now - age))
    plan.save(
        exp_before=32,
        exp_after=None,
        exp_returned=True,
        exp=False,
        exp_count=1,
        exp_receipts=[dict(number=1, before=35, after=32)],
        run=path.parent.name,
    )
    monkeypatch.setattr(schema_daily, "lobby_debit_sample", lambda *_: (32, 14, 137, 51))

    def attempt() -> bool:
        return schema_care.reconcile_unpaid_exp(
            tmp_path, lambda: Image.new("RGB", (8, 8)), SimpleNamespace(run=None), lambda: True
        )

    monkeypatch.setattr(mirror_recovery, "current_game_start", lambda: now - 480)
    assert not attempt()
    monkeypatch.setattr(mirror_recovery, "current_game_start", lambda: now - 900)
    assert attempt()
    after = daily.DailyPlan()
    assert after.exp_count() == 1 and after.data["uncharged_exp"]["number"] == 2
    assert after.data["exp_receipts"] == plan.data["exp_receipts"]
    after.save(exp_before=32, exp_after=None, exp_returned=True)
    assert not attempt()


def test_schemacraft_bootstrap_keeps_real_config_and_backups_untouched(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    (tmp_path / "assets").symlink_to(Path("assets").resolve(), target_is_directory=True)
    program = """
import sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from scripts.ops.schemacraft import private_config
root = Path.cwd()
source = root / "config.yaml"
source.write_text("daily_teams: 4\\n")
stamp = source.stat().st_mtime_ns
runtime = root / "runtime"
runtime.mkdir()
private_config(runtime)
from module.config import cfg
assert Path.cwd() == root
assert cfg.config.daily_teams == 4
cfg.config.daily_teams = 6
cfg._save_config()
cfg.backup_config()
assert source.stat().st_mtime_ns == stamp
assert source.read_text() == "daily_teams: 4\\n"
assert not (root / "config_backup").exists()
assert not (root / "theme_pack_list.yaml").exists()
"""
    subprocess.run([sys.executable, "-c", program, str(Path.cwd())], cwd=tmp_path, check=True)


def warning_words():
    return tempt_words() + (
        Word("有未领取的奖励", 1281, 512, 1),
        Word("不领取3项可领奖励中的任何一项，直接跳过。", 1269, 674, 1),
        Word("仍要继续吗？", 1271, 720, 1),
        Word("取消", 1135, 919, 1),
        Word("确认", 1500, 919, 1),
    )


def test_tempt_warning_requires_exact_terms_and_a_prior_decline():
    warning = identify(warning_words())
    assert received("tempt_confirm", warning)
    assert not decide(warning)
    assert decide(warning, offer_check="review").kind == "reconsider"
    assert decide(warning, offer_check="keep").kind == "skip_offer"
    assert not received("skip_offer", warning)
    for bad in ("放弃", "购买", "重新开始", "确认"):
        assert not decide(identify(warning.words + (Word(bad, 1100, 911, 1),)), offer_check="keep")
    assert not decide(identify(warning.words[:-1]), offer_check="review")


def test_tempt_free_upgrade_must_match_both_names_and_gain(monkeypatch):
    words = tempt_words() + (
        Word("G公司部长奥提斯", 1548, 642, 1),
        Word("蜘蛛巢中指父辈奥提斯", 1548, 908, 1),
        Word("同步Ⅱ", 1545, 942, 0.79),
    )
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    frame = Image.new("RGB", (2560, 1440))
    for x in (558, 1052):
        frame.paste((214, 20, 20), (x, 312, x + 30, 348))
    frame.paste((178, 95, 30), (1410, 488, 1560, 592))
    frame.paste((144, 100, 30), (1420, 798, 1510, 923))
    assert decide(observe(frame, None)).x == 1547
    frame.paste((30, 40, 160), (2070, 1165, 2400, 1240))
    for x in (2042 - 229, 2042 + 194):
        frame.paste((32, 39, 95), (x, 540, x + 35, 1030))
    assert decide(observe(frame, None)).kind == "tempt_pick"
    words = tuple(w if w.y != 908 else Word("其他人格李箱", 1548, 908, 1) for w in words)
    assert not observe(frame, None).eligible


def test_review_rechecks_declined_frame_before_cancel_and_reselect(tmp_path, monkeypatch):
    from module.navigation.schemacraft import Observation
    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    warning = identify(warning_words())
    selected = Observation("tempt_ready", tempt_words(), "2042,600", eligible=((1547, 600),))
    event = []
    frame = Image.new("RGB", (8, 8), "blue")
    frame.save(tmp_path / "12-tempt_confirm.png")
    shown = Image.new("RGB", (8, 8), "red")

    def read(image):
        return selected if image.getpixel((0, 0))[2] or event else warning

    run = Run(tmp_path, lambda: shown, read, event.append)
    run.record(
        active=True,
        pending=dict(kind="tempt_confirm", x=2233, y=1207),
        before="tempt_ready",
        evidence="12-tempt_confirm",
        selection=dict(kind="tempt_pick", x=2042, y=600),
    )
    assert run.step() == "tempt_ready"
    assert event[0].kind == "reconsider" and event[0].x == 1135
    assert run.step() == "checking_swap"
    assert event[1].kind == "tempt_pick" and event[1].x == 1547
    assert run.step() == "unconfirmed"
    assert len(event) == 2


def test_outis_swap_requires_same_identity_pair_and_offer_receipt():
    words = (
        Word("诱惑", 171, 132, 1),
        Word("骰子投掷次数", 2043, 132, 1),
        Word("替换人格", 1281, 336, 1),
        Word("拒绝", 2041, 439, 1),
        Word("要替换奥提斯的人格吗？", 1279, 486, 1),
        Word("G公司部长", 1039, 824, 1),
        Word("蜘蛛巢中指父辈", 1522, 824, 1),
        Word("×取消", 1112, 1097, 0.92),
        Word("替换", 1477, 1097, 1),
        Word("图式构筑", 393, 1402, 1),
    )
    page = identify(words)
    assert received("tempt_confirm", page)
    assert not decide(page) and not decide(page, offer_check="keep")
    assert decide(page, offer_check="upgrade").kind == "upgrade_outis"
    for missing in words:
        assert not decide(identify(tuple(w for w in words if w != missing)), offer_check="upgrade")
    for risk in ("重新开始", "购买", "放弃", "确认", "替换"):
        assert not decide(identify(words + (Word(risk, 1460, 990, 1),)), offer_check="upgrade")


def test_keep_owned_ego_only_for_an_exact_fragment_exchange():
    modal = (
        Word("诱惑", 171, 132, 1),
        Word("图式构筑", 393, 1401, 1),
        Word("持有E.G.O泛用残片", 1635, 179, 1),
        Word("替换E.G.O", 1281, 352, 1),
        Word("要替换奥提斯的E.G.O吗？", 1279, 439, 1),
        Word("替换：装备“悲惨假日”·“魔弹”→3枚E.G.O泛用残片", 1281, 471, 0.91),
        Word('领取残片：装备“魔弹"."悲惨假日”→3枚E.G.O泛用残片', 1281, 503, 0.90),
        Word("魔弹", 1039, 849, 1),
        Word("悲惨假日", 1519, 849, 1),
        Word("领取残片", 1082, 1052, 1),
        Word("替换", 1491, 1052, 1),
    )
    page = identify(modal)
    assert received("upgrade_outis", page)
    assert decide(page).kind == "keep_outis_ego" and decide(page).x == 1082
    assert not received("keep_outis_ego", page)
    for missing in modal:
        assert not decide(identify(tuple(w for w in modal if w != missing)))
    for risk in ("放弃", "重新开始", "确认", "领取残片", "购买"):
        assert not decide(identify(modal + (Word(risk, 1200, 880, 1),)))


def test_card_badge_is_not_the_swap_modal():
    cards = (
        Word("头目清剿奖励", 341, 60, 1),
        Word("编队确认", 1568, 81, 1),
        Word("构筑力", 1158, 77, 1),
        Word("所选项目", 185, 1218, 1),
        Word("刷新次数", 506, 1151, 1),
        Word("替换人格", 1210, 384, 1),
        Word("人格0/1", 2421, 1297, 1),
        Word("E.G.O0/1", 2419, 1337, 1),
        Word("替换E.G.O", 1915, 385, 1),
        Word("确定", 2246, 1321, 1),
    )
    assert received("finish_upgrade", identify(cards))
    assert not received("finish_upgrade", identify(cards + (Word("要替换奥提斯的E.G.O吗？", 1279, 439, 1),)))
    assert not received("finish_upgrade", identify(cards + (Word("替换E.G.O", 1281, 352, 1),)))


def test_loss_pass_can_use_full_width_dash_but_never_counts_as_a_clear():
    words = tuple(Word(w.text.replace("关卡-", "关卡－"), w.x, w.y, w.score) for w in defeat_words())
    assert identify(words).page == "lost"
    page = identify(words + pass_words())
    assert received("settle_loss", page) and not received("reward", page)
    assert decide(page).kind == "dismiss_pass"


def test_split_title_and_combined_values_still_need_strict_growth():
    from module.navigation.schema_types import Observation

    base = (Word("移除", 1425, 1290, 1), Word("目前的构筑力", 1790, 179, 1))
    value = Word("168 +22", 1982, 181, 0.94)
    assert decide(Observation("swap_ready", base + (value,), "995,889")).kind == "swap_done"
    assert not decide(Observation("swap_ready", base[:1] + (value,), "995,889"))
    for text in ("168 -22", "168+0", "168268", "168 +2x"):
        assert not decide(Observation("swap_ready", base + (Word(text, 1982, 181, 1),), "995,889"))


def test_dim_ego_rank_one_can_be_read_as_a_vertical_stroke():
    from module.navigation.schema_types import Observation

    slots = (633, 967, 1300, 1634, 1968)
    cards = tuple(Word("刷新", x + 18, 1054, 1) for x in slots) + tuple(
        Word("异想解析|", x - 30, 966, 0.84) for x in slots
    )
    buttons = (Word("确定", 2247, 1321, 1), Word("E.G.O2/2", 2418, 1318, 0.96))
    obs = Observation("cards", cards + buttons, selected=slots[-2:])
    assert received("ego_1", obs)
    assert decide(obs).kind == "take"
    assert not received("ego_1", Observation("cards", cards[1:] + buttons, selected=slots[-2:]))
    assert not received("ego_1", Observation("cards", cards + buttons, selected=slots[-1:]))


def test_dim_tier_three_read_as_strokes_needs_the_whole_ego_grid():
    from module.navigation.schema_types import Observation

    slots = (299, 632, 967, 1300, 1634, 1967, 2301)
    cards = tuple(Word("刷新", x + 18, 1054, 1) for x in slots) + tuple(
        Word("异想解析", x - 30, 966, 1) for x in slots[:-1]
    )
    buttons = (Word("确定", 2246, 1321, 1), Word("E.G.03/3", 2418, 1318, 0.94))
    for rank in ("I川", "III", "Ⅱ", "|", "Ⅲ"):
        obs = Observation("cards", cards + buttons + (Word("异想解析" + rank, 2273, 965, 0.84),), selected=slots[-3:])
        assert received("ego_2", obs) and decide(obs).kind == "take"
    for bad in ("异想解析不足", "同步III", "异想解析-"):
        assert not received(
            "ego_2", Observation("cards", cards + buttons + (Word(bad, 2273, 965, 0.84),), selected=slots[-3:])
        )
