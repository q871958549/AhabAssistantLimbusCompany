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
