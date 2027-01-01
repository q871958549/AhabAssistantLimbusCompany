"""Schemacraft decisions use fresh observations, never the Mirror map fallback."""

from __future__ import annotations

import pytest

from module.navigation.schemacraft import Observation, Word, decide, identify


def scene(*texts: str) -> Observation:
    return identify(tuple(Word(s, 1500, 980, 1.0) for s in texts))


@pytest.mark.parametrize(
    "words",
    [
        ["重新开始", "您要结束正在进行的图式构筑，重新开始吗？", "确认"],
        ["图式构筑", "进入", "重新开始"],
        ["构筑失败", "放弃战斗", "确认"],
        ["图式构筑", "继续", "确认"],
        ["图式构筑", "进入", "服务器信息读取中"],
        ["战斗报告", "继续", "拼点胜率"],
        ["剩余经费", "开始"],
        ["继续"],
    ],
)
def test_never_guess_missing_or_unsafe_state(words: list[str]) -> None:
    assert decide(scene(*words)) is None


def test_split_pages() -> None:
    assert scene("初始编队", "手动编队", "剩余经费").page == "draft"
    assert scene("战斗报告", "拼点胜率", "继续").page == "report"
    assert scene("图式构筑", "进入", "继续").page != "new"
    assert scene("构筑成功", "最终战斗结果").page == "clear"
    assert scene("胜利", "图式通关奖励").page != "clear"


def saved() -> Observation:
    return identify(
        (
            Word("进行中的构筑", 2067, 876, 0.99),
            Word("图式构筑通行证", 1913, 87, 0.99),
            Word("第2图式·从路等级28·构筑力194", 2180, 924, 0.91),
            Word("重新开始", 2177, 1045, 0.98),
            Word("继续", 2176, 1217, 0.99),
        )
    )


def test_only_continue_existing_run() -> None:
    obs = saved()
    action = decide(obs)
    assert action and action.kind == "resume"
    assert not decide(scene("进行中的图式构筑", "进入"))
    assert not decide(identify(obs.words[:-1] + (Word("继续", 2177, 1045, 0.99),)))
    assert not decide(identify(obs.words[:-1] + (Word("继续", 2176, 1217, 0.55),)))
    assert not decide(identify(obs.words + (Word("确认", 2000, 1200, 0.99),)))


def test_verified_empty_entrance() -> None:
    base = (
        Word("图式构筑通行证", 1913, 87, 0.98),
        Word("经验上限0/1000", 2186, 231, 0.95),
        Word("进入", 2175, 1216, 0.99),
    )
    assert decide(identify(base)).kind == "enter"
    for label in ("重新开始", "继续", "正在进行", "放弃", "确认", "取消"):
        assert not decide(identify(base + (Word(label, 1500, 980, 0.8),)))


def test_initial_ego_roll_requires_empty_rack() -> None:
    words = ["初始编队", "随机编队", "手动编队", "编队确认", "构筑开始", "4/4", "E.G.O刷新"]
    assert scene(*words, "确认").page == "blocked"
    assert scene(*words, *(["可编队"] * 4)).page == "empty_ego"
    assert scene(*words, "取消").page == "blocked"
    assert not decide(scene(*words))


def test_unreadable_ego_cost_or_incomplete_team_cannot_start() -> None:
    words = ["初始编队", "随机编队", "手动编队", "构筑开始", "E.G.O刷新", "经费"]
    assert scene(*words, "G/G", "4/4", "WAW·鸿璐").page == "roster"
    assert not decide(scene(*words, "0/G", "4/4"))
    assert not decide(scene(*words, "G/G", "3/4"))


def test_dice_requires_board_and_ready_marker() -> None:
    assert not decide(scene("第1图式", "构筑力", "剩余投掷次数", "5"))
    assert not decide(scene("第1图式", "构筑力", "剩余投掷次数", "?", "确认"))


def test_route_excludes_blue_die_and_prefers_boss_direction() -> None:
    import numpy as np

    from module.perception.schemacraft import route

    rgb = np.zeros((1440, 2560, 3), dtype=np.uint8)
    rgb[920:970, 220:280] = (220, 20, 15)
    rgb[1000:1120, 2150:2400] = (50, 95, 200)
    assert route(rgb) is None
    for x, y in [(620, 720), (950, 720), (1280, 1050)]:
        rgb[y - 55 : y + 55, x - 55 : x + 55] = (60, 90, 185)
    assert route(rgb) == (620, 720)


def test_priority_window_and_natural_stamina() -> None:
    from scripts.ops.schema_care import care_due

    seen = {"observed": 100, "stamina": 90, "cap": 137}
    assert care_due("pending", seen, 101) == "daily"
    assert care_due("complete", seen, 101) == ""
    assert care_due("complete", seen, 100 + (137 - 90 - 20) * 360) == "convert"
    assert care_due("complete", {}, 101) == "measure"
    assert care_due("complete", {"observed": 100, "stamina": 120, "cap": 137}, 101) == "convert"


def test_receipts_do_not_confuse_realms() -> None:
    from module.navigation.schemacraft import received

    assert received("open", saved())
    assert not received("resume", scene("初始编队", "剩余经费"))
    assert not received("fight", scene("进入", "图式构筑通行证"))
    assert not received("roll", scene("第2图式", "剩余投掷次数", "构筑力"))


def test_no_refiring_unacknowledged_die(tmp_path, monkeypatch) -> None:
    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    actions = []
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: Observation("map", (), "ready"), actions.append)
    assert run.step() == "unconfirmed"
    again = Run(tmp_path, run.capture, run.read, actions.append)
    assert again.step() == "unconfirmed"
    assert len(actions) == 1


def test_no_new_game_with_active_checkpoint(tmp_path, monkeypatch) -> None:
    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    actions = []
    run = Run(
        tmp_path,
        lambda: Image.new("RGB", (8, 8)),
        lambda _: Observation("new", (Word("进入", 2175, 1216, 0.99),)),
        actions.append,
    )
    run.record(active=True)
    assert run.step() == "save_conflict"
    assert not actions


def test_boss_reward_cannot_be_mistaken_for_final_success() -> None:
    base = (
        Word("图式通关奖励", 289, 136, 1.0),
        Word("人格同步阶段+1", 991, 514, 0.98),
        Word("+1个随机卡包", 980, 654, 0.99),
        Word("确认", 2295, 1317, 0.99),
    )
    assert identify(base).page == "boss_reward"
    assert identify(base + (Word("取消", 2150, 1318, 0.99),)).page == "blocked"


def test_mixed_pack_has_two_independent_quotas() -> None:
    base = (Word("确定", 2246, 1321, 0.99), Word("人格1/1", 2422, 1298, 0.99), Word("异想解析", 1957, 965, 0.95))
    assert decide(Observation("cards", base)) is None
    for label, kind in [("E.G.O0/1", "ego_0"), ("E.G.01/1", "take")]:
        pick = decide(Observation("cards", base + (Word(label, 2420, 1338, 0.99),)))
        assert pick and pick.kind == kind


def test_pause_never_overlaps_abandon() -> None:
    words = tuple(
        Word(t, 1280, y, 0.99)
        for t, y in [("设置", 476), ("暂时离开", 626), ("放弃图式构筑", 783), ("关闭", 933), ("剩余投掷", 1070)]
    )
    assert decide(identify(words), pause=True).y == 626
    assert not decide(identify(words))
    assert not decide(identify(words[2:]), pause=True)
    assert not decide(identify(words + (Word("确认", 1400, 789, 1.0),)), pause=True)


def test_card_border_receipt_survives_animated_labels() -> None:
    import numpy as np

    from module.perception.schemacraft import selected_cards

    a = np.zeros((1440, 2560, 3), dtype=np.uint8)
    words = (Word("刷新", 1318, 1054, 1.0), Word("刷新", 985, 1054, 1.0))
    a[450:975, 1140:1149] = [40, 80, 200]
    assert not selected_cards(a, words)
    a[450:975, 1452:1461] = [40, 80, 200]
    assert selected_cards(a, words) == (1300,)
    # Animation narrows the previous selection to two pixels. Both rails
    # still run the height of the card, unlike a blue patch of art.
    a[450:975, 811:813] = [40, 80, 200]
    a[450:600, 1122:1124] = [40, 80, 200]
    assert selected_cards(a, words) == (1300,)
    a[600:975, 1122:1124] = [40, 80, 200]
    assert selected_cards(a, words) == (967, 1300)


def test_faded_boss_direction_overlaps_a_route() -> None:
    import numpy as np

    from module.perception.schemacraft import route

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    for y in (390, 720, 1050):
        frame[y - 60 : y + 60, 890:1010] = [87, 105, 186]
    frame[910:974, 960:1026] = [114, 41, 55]
    frame[658:766, 1555:1663] = [128, 38, 44]
    assert route(frame) == (950, 1050)


def test_automatic_care_yields_only_at_appropriate_locations(tmp_path, monkeypatch) -> None:
    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    calls = []
    page = Observation("drive", ())
    run = Run(
        tmp_path,
        lambda: Image.new("RGB", (8, 8)),
        lambda _: page,
        calls.append,
        care=lambda: True,
        maintain=lambda: calls.append("daily"),
        care_only=True,
    )
    assert run.step() == "maintained"
    assert calls == ["daily"]
    page = Observation("strategy_on", (Word("开始战斗", 2280, 1290, 0.95),))
    assert run.step() == "defer"
    assert calls == ["daily"]
    assert decide(saved(), pause=True).kind == "to_drive"


def test_stale_resume_checkpoint_stops_before_any_input(tmp_path, monkeypatch) -> None:
    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    clicks = []
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: saved(), clicks.append)
    run.record(section=3, active=True)
    assert run.step() == "save_conflict"
    assert clicks == []


def test_pause_confirmation_requires_positive_evidence() -> None:
    text = ("暂时离开", "要暂停进行中的图式构筑，并返回大厅吗？", "从大厅中选择继续即可继续游玩。")
    buttons = (Word("取消", 1135, 919, 0.97), Word("确认", 1500, 919, 0.99))
    normal = scene(*text).words + buttons
    assert decide(identify(normal), pause=True).kind == "preserve"
    for bad in ("重新开始", "放弃图式构筑", "放弃战斗", "结束正在进行的图式构筑"):
        assert not decide(identify(normal + (Word(bad, 1120, 720, 0.96),)), pause=True)
    assert not decide(identify(buttons), pause=True)


def test_missing_ego_count_does_not_skip_claim() -> None:
    words = (Word("确定", 2246, 1321, 0.99), Word("人格1/1", 2422, 1298, 0.99))
    assert not decide(Observation("cards", words, selected=()))


def test_safety_before_modal_selection() -> None:
    for label in ("重新开始", "领取奖励", "购买", "放弃", "确认", "取消"):
        a = (Word("玻璃窗", 1648, 1312, 1.0), Word("驾驶席", 1965, 1323, 1.0), Word(label, 1170, 720, 1.0))
        assert not decide(identify(a, drive=True))


def test_prevent_early_advance_on_one_frame(tmp_path, monkeypatch) -> None:
    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    clicks = []
    frames = iter([saved(), scene("重新开始", "确认")])
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: next(frames), clicks.append)
    assert run.step() == "unstable"
    assert not clicks


def test_unchanged_deck_is_not_proof_of_a_choice() -> None:
    from module.navigation.schemacraft import received

    obs = Observation("cards", (Word("人格1/2", 2420, 1310, 0.99),), selected=(610,))
    assert not received("card_1", obs)
    assert not received("take", obs)


def test_free_stamina_never_uses_refills(tmp_path, monkeypatch) -> None:
    from scripts.ops import run_daily_once, run_mirror_cycle, schema_care

    class Plan:
        def status(self) -> str:
            return "complete"

        def check_day(self) -> None:
            return None

    calls = []
    readings = iter([(33, 123, 137, None), (39, 3, 137, None)])
    monkeypatch.setattr(schema_care.daily_schedule, "DailyPlan", Plan)
    monkeypatch.setattr(run_mirror_cycle, "read_lobby_resources", lambda: next(readings))
    monkeypatch.setattr(run_daily_once, "run_daily", lambda args: calls.append(args) or 0)
    schema_care.maintain(tmp_path, ":2")
    assert len(calls) == 1 and calls[0].no_refill and calls[0].refill_only
    assert not schema_care.priority(tmp_path)


def test_pending_daily_takes_priority_even_when_nearly_full(tmp_path, monkeypatch) -> None:
    from scripts.ops import run_daily_once, run_mirror_cycle, schema_care

    calls = []

    class Plan:
        def status(self) -> str:
            return "complete" if calls else "pending"

    monkeypatch.setattr(schema_care.daily_schedule, "DailyPlan", Plan)
    monkeypatch.setattr(schema_care.daily_schedule, "execute", lambda plan: calls.append("daily") or 0)
    monkeypatch.setattr(run_mirror_cycle, "read_lobby_resources", lambda: (28, 5, 137, None))
    monkeypatch.setattr(run_daily_once, "run_daily", lambda args: pytest.fail("duplicate daily"))
    assert schema_care.priority(tmp_path) == "daily"
    schema_care.maintain(tmp_path, ":2")
    assert calls == ["daily"]
    assert not schema_care.priority(tmp_path)


def test_only_improving_local_roster_switch() -> None:
    words = (Word("构筑力-76", 1710, 422, 1.0), Word("构筑力+9", 1138, 422, 0.99), Word("构筑力+11", 852, 759, 1.0))
    assert decide(Observation("limit", words)).x == 852
    assert not decide(Observation("limit", words[:1]))
    assert not decide(scene("移除", "取消", "构筑力+11"))


def test_swap_confirms_only_the_previously_selected_card() -> None:
    from tasks.schemacraft import Run

    pending = {"kind": "bench_swap", "x": 852, "y": 889}
    assert Run._swap_matches(Observation("swap_ready", (), "851,889"), pending)
    assert not Run._swap_matches(Observation("swap_ready", (), "1138,889"), pending)
    assert not Run._swap_matches(Observation("limit", ()), pending)


def test_boss_needs_reachable_path() -> None:
    import numpy as np

    from module.perception.schemacraft import route

    frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
    frame[670:770, 900:1000] = [190, 15, 35]
    frame[675:765, 1550:1660] = [60, 95, 192]
    assert route(frame) == (1610, 720)
    frame[711:729, 1010:1260] = [60, 95, 192]
    assert route(frame) == (950, 720)


def test_cannot_select_obscured_sync_card() -> None:
    from PIL import Image, ImageDraw

    from module.perception.schemacraft import growth_slots

    image = Image.new("RGB", (2560, 1440))
    draw = ImageDraw.Draw(image)
    draw.rectangle((1417, 450, 1577, 560), fill=(180, 20, 30))
    draw.rectangle((770, 615, 783, 640), fill=(230, 158, 25))
    words = (Word("同步", 1471, 629, 0.99), Word("同步|", 691, 626, 0.83))
    obs = growth_slots(image, Observation("boss_train", words))
    assert obs.ineligible == ((1497, 516),)
    assert decide(obs).x == 694


def test_pack_odds_break_tie_between_equal_pick_counts() -> None:
    labels = (
        Word("2", 672, 848, 1.0),
        Word("2", 1945, 845, 1.0),
        Word("COST0~120.51%", 753, 515, 0.99),
        Word("COST266.34%", 763, 542, 0.99),
        Word("COST312.74%", 762, 569, 0.99),
        Word("COST40.4%", 761, 599, 0.99),
        Word("COST0~110.62%", 2030, 515, 0.99),
        Word("COST216.43%", 2030, 542, 0.99),
        Word("COST366.11%", 2030, 569, 0.99),
        Word("COST46.57%", 2031, 596, 0.99),
        Word("COST50.25%", 2032, 619, 0.99),
    )
    assert decide(Observation("pack", labels)).x == 1915


def test_recruit_uses_rarity_and_uptie_not_screen_order() -> None:
    from PIL import Image, ImageDraw

    from module.perception.schemacraft import identity_offers

    img = Image.new("RGB", (2560, 1440))
    draw = ImageDraw.Draw(img)
    for x in (630, 1298, 1632):
        draw.rectangle((x - 143, 436, x - 100, 469), fill=(235, 175, 41))
        draw.rectangle((x + 45, 899, x + 49, 923), fill=(212, 141, 27))
    for x in (1298, 1632):
        draw.rectangle((x - 93, 436, x - 74, 467), fill=(235, 175, 41))
    draw.rectangle((1632 + 62, 899, 1632 + 66, 923), fill=(212, 141, 27))
    items = tuple(Word("编队", x - 70, 385, 1.0) for x in (630, 1298, 1632)) + (Word("人格0/2", 2420, 1318, 1.0),)
    offers = identity_offers(img, items)
    assert offers == ((630, 2, 1), (1298, 3, 1), (1632, 3, 2))
    assert decide(Observation("cards", items, offers=offers)).x == 1632


def test_pending_reward_does_not_block_due_maintenance_in_safe_lobby(tmp_path, monkeypatch) -> None:
    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    calls = []
    run = Run(
        tmp_path,
        lambda: Image.new("RGB", (8, 8)),
        lambda _: Observation("lobby", ()),
        calls.append,
        care=lambda: True,
        maintain=lambda: calls.append("maintenance"),
        care_only=True,
    )
    pending = {"kind": "take", "x": 2247, "y": 1320}
    run.record(active=True, pending=pending)
    assert run.step() == "maintained"
    assert calls == ["maintenance"]
    assert run.state["pending"] == pending


def test_yielded_click_never_becomes_pending(tmp_path, monkeypatch) -> None:
    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    clicked = []
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: saved(), clicked.append, ready=lambda _: False)
    assert run.step() == "defer"
    assert not run.state.get("pending")
    assert not clicked


def test_all_replacements_keep_roster_and_collect_best_slivers() -> None:
    base = (
        Word("人格0/1", 2421, 1297, 0.99),
        Word("E.G.O 0/1", 2419, 1337, 0.95),
        Word("替换人格", 876, 386, 0.99),
        Word("残片+1", 1019, 385, 0.99),
        Word("替换人格", 543, 386, 0.99),
        Word("残片+2", 686, 384, 0.99),
        Word("替换E.G.O", 1581, 385, 0.98),
        Word("E.G.O残片+3", 1725, 385, 0.98),
    )
    pick = decide(Observation("cards", base, selected=()))
    assert pick and pick.kind == "shard_mode" and pick.x == 686
    assert not decide(Observation("cards", base[:2] + base[-2:], selected=()))
    ready = decide(Observation("cards", base + (Word("持有的堂吉诃德残片", 614, 689, 0.96),), selected=()))
    assert ready and ready.kind == "card_0" and ready.x == 614


def test_use_rest_next_to_reachable_boss_only_with_spare_roll() -> None:
    import numpy as np

    from module.perception.schemacraft import route

    rgb = np.zeros((1440, 2560, 3), np.uint8)
    rgb[670:770, 1890:1990] = (200, 10, 40)
    rgb[710:730, 1650:1890] = (70, 90, 195)
    rgb[665:775, 1555:1665] = (70, 90, 195)
    rgb[706:709, 1572:1648] = 205
    rgb[682:758, 1596:1599] = 205
    assert route(rgb) == (1940, 720)
    # The remaining-roll box shows two (top, center and bottom strokes).
    for y in (1059, 1080, 1100):
        rgb[y : y + 6, 2361:2382] = 207
    rgb[1063:1082, 2375:2382] = 207
    rgb[1081:1105, 2361:2368] = 207
    assert route(rgb) == (1610, 720)
    rgb[665:775, 1555:1665] = (70, 90, 195)
    assert route(rgb) == (1940, 720)


def test_off_board_pointer_is_neither_roll_nor_node(monkeypatch) -> None:
    import numpy as np
    from PIL import Image

    from module.perception.schemacraft import observe, route

    words = scene("第4图式", "构筑力", "剩余投掷次数").words
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    rgb = np.zeros((1440, 2560, 3), np.uint8)
    rgb[655:760, 2240:2350] = (200, 10, 40)
    rgb[694:743, 2413:2460] = (65, 90, 196)
    assert route(rgb) is None
    rgb[1050:1115, 2203:2430] = (60, 95, 215)
    rgb[665:775, 1555:1665] = (60, 95, 215)
    assert decide(observe(Image.fromarray(rgb), None)) is None
    rgb[1040:1120, 2120:2140] = 210
    assert decide(observe(Image.fromarray(rgb), None)).kind == "roll"
    rgb[1040:1120, 2120:2140] = (80, 130, 210)
    assert observe(Image.fromarray(rgb), None).detail == "1610,720"


def test_rejected_pointer_requires_same_section_before_replan(tmp_path, monkeypatch) -> None:
    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    actions = []
    obs = Observation("map", (Word("第4图式", 210, 125, 1.0),), "ready")
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: obs, actions.append)
    pending = dict(kind="preview", x=2270, y=720)
    run.record(before="routes", pending=pending, section=3)
    assert run.step() == "unconfirmed"
    assert run.state["pending"] == pending
    run.record(section=4)
    assert run.step() == "replan"
    assert run.state["rejected"] == pending and run.state["pending"] is None
    assert actions == []


def test_real_receipt_has_distinct_before_and_after_frames(tmp_path, monkeypatch) -> None:
    import json

    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    actions = []
    before = Observation("map", (Word("第4图式", 210, 122, 1.0),), "ready")
    after = Observation("routes", before.words, "1610,720")
    run = Run(
        tmp_path,
        lambda: Image.new("RGB", (8, 8), "blue" if actions else "black"),
        lambda _: after if actions else before,
        actions.append,
    )
    assert run.step() == "routes"
    assert run.state["pending"] is None
    shot = run.state["evidence"]
    assert json.loads((tmp_path / f"{shot}.json").read_text())["page"] == "map"
    assert json.loads((tmp_path / f"{shot}-after.json").read_text())["page"] == "routes"
    assert Image.open(tmp_path / f"{shot}.png").getpixel((0, 0)) == (0, 0, 0)
    assert Image.open(tmp_path / f"{shot}-after.png").getpixel((0, 0)) == (0, 0, 255)


def test_unstable_page_never_extends_pending_preview_indefinitely(tmp_path, monkeypatch) -> None:
    from itertools import count, cycle

    from tasks.schemacraft import Run

    ticks = count()
    frames = cycle((Observation("map", ()), Observation("routes", (), "950,720")))
    monkeypatch.setattr("tasks.schemacraft.time.monotonic", lambda: next(ticks))
    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    run = Run(tmp_path, lambda: None, lambda _: None, lambda _: pytest.fail("Unexpected action"))
    run.record(pending=dict(kind="preview", x=950, y=720), before="routes", evidence="test-preview")
    monkeypatch.setattr(run, "probe", lambda: setattr(run, "last", next(frames)) or run.last)
    assert run.play(100) == "no_progress"
    assert run.state["pending"]["kind"] == "preview"


def test_elite_tutorial_is_not_an_elite_choice() -> None:
    from module.navigation.schemacraft import received

    words = (
        Word("精锐遭遇战", 480, 820, 0.99),
        Word("通关精锐遭遇战后，除了卡包奖励外还可以选择1份精锐奖励。", 800, 907, 1.0),
        Word("成长：选择编队中的1名罪人，并赋予残片。", 683, 1066, 1.0),
        Word("拒绝：不领取精锐奖励，继续前进。", 626, 1120, 1.0),
    )
    help_page = identify(words)
    assert received("take", help_page)
    assert decide(help_page).kind == "help_elite"
    assert not decide(identify(words + (Word("取消", 1117, 933, 0.99),)))
    assert not decide(identify(words[1:]))


def elite_words() -> tuple[Word, ...]:
    return (
        Word("精锐奖励：选择", 266, 98, 0.99),
        Word("构筑力", 1095, 82, 1),
        Word("编队确认", 1528, 101, 0.99),
        Word("成长", 1552, 411, 1),
        Word("使战斗编队内的1名罪人获", 1550, 513, 1),
        Word("流浪乐队老大", 1051, 555, 1),
        Word("得3枚残片", 1549, 549, 1),
        Word("用于人格同步。", 1543, 708, 0.93),
        Word("不领取精锐奖励", 2050, 693, 0.98),
        Word("确认", 2251, 1362, 1),
    )


def test_elite_prefers_slivers_not_decline_or_replacement() -> None:
    from module.navigation.schemacraft import received

    page = identify(elite_words())
    assert received("help_elite", page)
    assert received("take", page)
    assert decide(page).kind == "elite_up"
    for bad in ("确认", "取消", "放弃", "重新开始", "购买"):
        assert not decide(identify(elite_words() + (Word(bad, 1280, 860, 1),)))


def test_elite_confirm_needs_both_card_and_button(monkeypatch) -> None:
    from PIL import Image

    from module.perception.schemacraft import observe

    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: elite_words())
    frame = Image.new("RGB", (2560, 1440))
    frame.paste((30, 42, 154), (2100, 1317, 2410, 1409))
    assert not decide(observe(frame, None))
    frame.paste((40, 40, 96), (1350, 985, 1750, 1090))
    assert decide(observe(frame, None)).kind == "elite_claim"


def elite_growth_words() -> tuple[Word, ...]:
    return (
        Word("成长：残片+3枚", 554, 94, 0.99),
        Word("构筑力", 1095, 82, 1),
        Word("编队确认", 1528, 101, 0.99),
        Word("持有泛用残片", 344, 577, 1),
        Word("持有的罗佳残片", 1095, 977, 1),
        Word("持有的良秀残片", 1470, 576, 1),
        Word("确认", 2251, 1362, 1),
    )


def test_elite_train_requires_direct_slivers_and_correct_grid() -> None:
    from module.navigation.schemacraft import received

    obs = identify(elite_growth_words())
    assert received("elite_claim", obs)
    assert decide(obs).x == 1470
    assert not decide(identify(elite_growth_words() + (Word("放弃", 1545, 898, 1),)))
    assert not decide(identify(elite_growth_words()[:4] + elite_growth_words()[-1:]))


def test_elite_upgrade_needs_matching_power_and_sync(monkeypatch) -> None:
    from PIL import Image

    from module.perception.schemacraft import observe
    from tasks.schemacraft import Run

    frame = Image.new("RGB", (2560, 1440))
    frame.paste((30, 42, 154), (2100, 1317, 2410, 1409))
    words = elite_growth_words() + (Word("可同步", 1470, 688, 1),)
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    assert not decide(observe(frame, None))
    words += (Word("构筑力+35", 1520, 384, 1),)
    obs = observe(frame, None)
    assert decide(obs).kind == "elite_finish"
    assert Run._swap_matches(obs, dict(kind="elite_target", x=1470, y=472))
    assert not Run._swap_matches(obs, dict(kind="elite_target", x=1095, y=872))


def test_surplus_only_backs_out_of_this_exact_prompt() -> None:
    from module.navigation.schemacraft import received

    body = scene(
        "休息",
        "有未领取的奖励",
        "仍有未使用的泛用残片。",
        "领取休息奖励将会结束休息，本次休息将无法再次使用。",
        "仍要继续吗？",
        "使用泛用残片",
    ).words
    words = body + (Word("取消", 1134, 919, 1), Word("确认", 1500, 919, 1))
    assert received("rest_select", identify(words))
    assert decide(identify(words)).kind == "back_to_rest"
    assert decide(identify(words)).x == 1134
    assert not decide(identify(words[1:]))
    for bad in ("放弃", "购买", "重新开始", "消耗狂气", "结束正在进行"):
        assert not decide(identify(words + (Word(bad, 1400, 820, 1),)))


def test_spend_available_generic_slivers_before_rest_reward(monkeypatch) -> None:
    from PIL import Image

    from module.perception.schemacraft import observe

    words = scene("休息", "额外投掷", "选择").words + (
        Word("使用泛用残片", 632, 1187, 1),
        Word("1名人格的同步阶段", 1468, 401, 1),
    )
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    img = Image.new("RGB", (2560, 1440))
    assert decide(observe(img, None)).kind == "rest_up"
    img.paste((50, 70, 175), (480, 1165, 790, 1219))
    assert decide(observe(img, None)).kind == "use_slivers"


def test_generic_sliver_is_only_used_on_unlocked_tier(monkeypatch) -> None:
    from PIL import Image

    from module.perception.schemacraft import observe

    words = (
        Word("使用泛用残片", 459, 60, 1),
        Word("泛用残片", 2189, 63, 1),
        Word("同步上限：3阶段", 1109, 505, 1),
        Word("同步", 1088, 541, 1),
        Word("同步", 1044, 908, 1),
        Word("选择", 2233, 1207, 1),
    )
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    img = Image.new("RGB", (2560, 1440))
    assert not decide(observe(img, None))
    img.paste((236, 145, 20), (1180, 888, 1200, 922))
    assert decide(observe(img, None)).kind == "sliver_target"
    img.paste((34, 49, 192), (2070, 1165, 2400, 1240))
    assert decide(observe(img, None)).kind == "sliver_select"
    assert not decide(identify(words + (Word("确认", 1550, 790, 1),)))


def test_rest_hover_after_using_slivers_needs_growth_card(monkeypatch) -> None:
    from PIL import Image

    from module.perception.schemacraft import observe

    words = scene("休息", "额外投掷", "使用泛用残片").words + (
        Word("选择", 2233, 1207, 1),
        Word("1名人格的同步阶段", 1468, 401, 1),
    )
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    frame = Image.new("RGB", (2560, 1440))
    for x in (2045, 2435):
        frame.paste((36, 48, 163), (x, 1175, x + 10, 1230))
    assert decide(observe(frame, None)).kind == "rest_up"
    frame.paste((43, 49, 97), (1248, 345, 1348, 871))
    assert decide(observe(frame, None)).kind == "rest_select"


def test_boss_card_reward_without_the_glowing_pack_title() -> None:
    from module.navigation.schemacraft import received

    words = (
        Word("头目清剿奖励", 341, 59, 0.92),
        Word("构筑力", 1158, 77, 0.99),
        Word("编队确认", 1568, 81, 0.99),
        Word("替换人格", 561, 386, 1),
        Word("刷新次数", 506, 1151, 0.99),
        Word("所选项目", 185, 1218, 1),
        Word("确定", 2246, 1321, 0.98),
        Word("人格0/2", 2419, 1319, 1),
    )
    assert received("finish_upgrade", identify(words))
    assert not decide(identify(words[:-1]))
    assert identify(words[1:]).page == "blocked"
    for bad in ("重新开始", "取消", "放弃", "购买", "确认", "确定"):
        assert identify(words + (Word(bad, 1120, 890, 1),)).page == "blocked"


def test_second_pick_takes_generic_slivers_only_after_an_unselected_marker() -> None:
    from module.navigation.schemacraft import received

    words = (
        Word("人格1/2", 2420, 1318, 1.0),
        Word("替换人格", 561, 386, 1.0),
        Word("泛用残片+2", 706, 386, 0.98),
        Word("替换人格", 1562, 385, 1.0),
        Word("泛用残片+1", 1706, 386, 1.0),
        Word("持有的希斯克利夫残片", 1301, 689, 1.0),
    )
    page = Observation("cards", words, selected=(1300,))
    assert not received("shard_mode", page)
    assert decide(page).x == 706
    direct = Observation("cards", words + (Word("残片+1", 1704, 386, 1.0),), selected=(1300,))
    assert decide(direct).x == 1704
    ready = Observation("cards", words + (Word("持有泛用残片", 633, 689, 0.99),), selected=(1300,))
    assert received("shard_mode", ready)
    assert decide(ready).kind == "card_1"
    assert decide(ready).x == 633


@pytest.mark.parametrize("x,success", [(1846, True), (1470, False)])
def test_elite_receipt_allows_small_ocr_jitter_but_not_new_target(tmp_path, monkeypatch, x, success) -> None:
    from PIL import Image

    from tasks.schemacraft import Run

    monkeypatch.setattr("tasks.schemacraft.time.sleep", lambda _: None)
    calls = []
    first = Observation("elite_trained", elite_growth_words(), "1847,873")
    second = Observation("elite_trained", elite_growth_words(), f"{x},872")
    frames = iter([first, first, second, Observation("map", ()), Observation("map", ())])
    run = Run(tmp_path, lambda: Image.new("RGB", (8, 8)), lambda _: next(frames), calls.append)
    run.record(pending=dict(kind="elite_target", x=1845, y=872), before="elite_train")
    assert run.step() == ("map" if success else "unstable")
    assert [c.kind for c in calls] == (["elite_finish"] if success else [])
    if not success:
        resumed = Run(tmp_path, run.capture, lambda _: second, calls.append)
        assert resumed.step() == "unstable"
        assert not calls


def test_ego_only_needs_a_complete_row_and_does_not_replace_equipped() -> None:
    from module.navigation.schemacraft import received

    centers = (633, 966, 1300, 1634, 1968)
    labels = tuple(Word("异想解析", x - 46, 966, 1) for x in centers)
    controls = tuple(Word("刷新", x + 18, 1054, 1) for x in centers)
    base = controls + (Word("替换E.G.O", 1897, 385, 1), Word("确定", 2246, 1321, 1))

    def pack(n, selected, heads=labels):
        return Observation("cards", base + heads + (Word(f"E.G.O{n}/2", 2417, 1318, 1),), selected=selected)

    assert not decide(pack(0, (), labels[:-1]))
    assert not decide(pack(0, (), labels + (Word("替换人格", 560, 385, 1),)))
    assert not decide(pack(0, (), labels + (Word("人格0/1", 2417, 1297, 1),)))
    assert decide(pack(0, ())).kind == "ego_0"
    assert decide(pack(0, ())).x < 1700
    first = pack(1, (1634,))
    assert received("ego_0", first)
    assert decide(first).kind == "ego_1" and decide(first).x < 1400
    assert not decide(pack(2, (1634,)))
    assert decide(pack(2, (1634, 1300))).kind == "take"
    dim = (Word("异想解析1", 585, 965, 0.84),) + labels[1:]
    assert received("ego_1", pack(2, (1634, 1300), dim))
    assert decide(pack(2, (1634, 1300), dim)).kind == "take"
    assert not decide(pack(2, (1634, 1300), (Word("异想解析1", 585, 965, 0.4),) + labels[1:]))


def test_extra_rolls_cover_a_rest_even_when_normal_rolls_run_out() -> None:
    import numpy as np

    from module.perception.schemacraft import has_spare_roll

    rgb = np.zeros((1440, 2560, 3), np.uint8)
    # A counter without the blue plus is not evidence for extra dice.
    digit = rgb[1134:1163, 2403:2419]
    blue = (57, 88, 190)
    digit[0:5, 2:15] = blue
    digit[5:24, 10:15] = blue
    digit[11:14, 7:10] = blue
    digit[24:29, 2:15] = blue
    assert not has_spare_roll(rgb)
    rgb[1140:1162, 2388:2393] = blue
    rgb[1149:1154, 2381:2400] = blue
    assert has_spare_roll(rgb)
    # A pair of vertical strokes like a zero must fail closed.
    digit[:] = 0
    digit[:, 1:5] = blue
    digit[:, 11:15] = blue
    assert not has_spare_roll(rgb)
