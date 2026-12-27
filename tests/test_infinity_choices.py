from types import SimpleNamespace

import pytest
from PIL import Image

from module.expert.mirror_advisor import MirrorExpertAdvisor
from tasks.mirror import search_road as roads
from tasks.mirror import select_theme_pack as packs
from tasks.mirror.mirror import Mirror


def _advisor(monkeypatch, tmp_path):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", False, raising=False)
    return MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=tmp_path / "memory.json")


@pytest.mark.parametrize("lines", [
    ["O", "迎宝", "Spring", "Cultivation", "BokGak"],
    ["切槎球宝", "spring Cultivation", "BokGak"],
    ["buJdg", "Cultivation", "Spring Cultivation", "BokGak"],
])
def test_spring_subtitle_uses_the_configured_chinese_weight_in_one_read(monkeypatch, lines):
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    boxes = []
    monkeypatch.setattr(packs.auto, "find_text_element",
                        lambda _, my_crop, only_text: boxes.append(my_crop) or lines)
    monkeypatch.setattr(packs.auto, "find_language_text", lambda *a: pytest.fail("full title was present"))
    pos, crop = (543, 450), (263, 370, 623, 970)
    weights = {"琢春": -99, "切琢": -4}
    assert packs._read_zh_farm_pack(pos, crop, weights, -5) == ("切磋琢春", -99)
    assert packs._read_infinity_pack(pos, weights, {}, -5) == ("切磋琢春", -99)
    assert boxes == [crop, packs._pack_title_box(pos, 1440)]


def test_spring_logo_does_not_override_a_direct_match_or_change_other_languages(monkeypatch):
    weights = {"切琢": -4, "体检": 5}
    for text in ("Spring", "Cultivation", "Midspring Cultivation", "Spring Cultivations", "BokGak"):
        assert packs._spring_pack([text], weights) is None
    assert packs._spring_pack(["Spring Cultivation"], {}) is None
    assert packs._spring_pack(["Spring Cultivation"], weights) == ("切磋琢春", -4)
    monkeypatch.setattr(packs.auto, "find_text_element", lambda *a, **kw: ["Spring Cultivation", "体检"])
    assert packs._read_zh_farm_pack((543, 450), (1, 2, 3, 4), weights, -5) == ("体检", 5)
    monkeypatch.setattr(packs.path_manager, "current_language", "en")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    assert packs._read_infinity_pack((543, 450), weights, {"spring": 1}, -5) == ("spring", 1)


@pytest.mark.parametrize("floor", [5, 8, 15])
def test_last_all_negative_page_does_not_reward_the_unknown_weight(monkeypatch, tmp_path, floor):
    actor = _advisor(monkeypatch, tmp_path)
    names = ["甲", "乙", "丙"]
    scores = [-26, -20, -28]
    actor._engine = SimpleNamespace(rank_theme_packs=lambda req: {
        "ranked": [{"index": i, "score": s} for i, s in enumerate(scores)], "should_refresh": True,
    })
    actor.watchdog.memory = {}
    monkeypatch.setattr(actor.watchdog, "audit_pack_decision", lambda *a: None)
    monkeypatch.setattr(actor, "_lookup_pack_base_danger", lambda _: None)

    def pick(weights, left=0, hard=True):
        return actor.choose_theme_pack(floor, hard, names, weights, left)[0]

    assert pick([-4, -3, -5]) == 1
    assert pick([-4, -3, -5], left=2) == 2
    assert pick([-4, -3, -5], hard=False) == 2
    assert pick([-4, -99, -5]) == 0
    assert pick([1, -3, -5]) == 0
    assert pick([0, -3, -5]) == 0
    scores[:] = [-26, -26, -26]
    assert pick([-4, -3, -5]) == 1
    actor.mass_revives = {(floor, "乙"): 1100}
    assert pick([-4, -3, -5]) == 0
    actor.mass_revives = {}
    actor.watchdog.memory["pack_danger_overrides"] = {"乙": 36}
    assert pick([-4, -3, -5]) == 0
    actor.watchdog.memory = {}
    scores[2] = -10
    assert pick([-4, -3, -5]) == 2


def test_last_negative_hand_respects_a_verified_same_floor_loss(monkeypatch, tmp_path):
    advisor = _advisor(monkeypatch, tmp_path)
    advisor.watchdog.memory = {"extreme_battles": [
        {"floor": 15, "pack_name": "无尽的死路", "archetype": "bleed", "outcome": "defeat"},
    ]}
    advisor._engine = SimpleNamespace(rank_theme_packs=lambda req: {
        "ranked": [{"index": i, "score": -71} for i in range(2)],
    })
    names = ["充满祝福的嘉年华", "无尽的死路"]
    assert advisor.choose_theme_pack(15, True, names, [-5, -2], 0) == (0, False)
    assert advisor.choose_theme_pack(14, True, names, [-5, -2], 0) == (1, False)


def test_farm_title_retry_restores_known_danger_without_a_second_full_read(monkeypatch, tmp_path):
    advisor = _advisor(monkeypatch, tmp_path)
    advisor.watchdog.memory["pack_danger_overrides"] = {"电闪雷鸣": 16.0}
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    full = (1947, 365, 2307, 965)
    calls = []

    def read(_, my_crop, only_text):
        calls.append(my_crop)
        assert only_text
        return ["O", "ARNING!", "意相"]

    def retry(zh, en, box):
        calls.append(box)
        return packs.TextMatchResult(zh["心意相"], "心意相", [25, 50])

    monkeypatch.setattr(packs.auto, "find_text_element", read)
    monkeypatch.setattr(packs.auto, "find_language_text", retry)
    name, weight = packs._read_zh_farm_pack((2227, 445), full, {"心意相": -5}, -2)
    assert calls == [full, (1940, 866, 2339, 1029)]
    assert (name, weight) == ("心意相", -5)
    assert advisor._lookup_pack_base_danger(name) == 28.0
    offers = ["O Spring Cultivation Spr", "号线", "DAWN lpurg Walpurgis Nig", "电闪雷鸣", name]
    assert advisor.choose_theme_pack(5, True, offers, [-5, -5, -5, 0, weight], 2) == (3, False)


def test_farm_known_keywords_keep_configured_order_and_need_one_read(monkeypatch):
    monkeypatch.setattr(packs.auto, "find_text_element", lambda *a, **kw: ["WAR NING", "LCB定期 体 检"])

    def unexpected_retry(*a, **kw):
        raise AssertionError("do not read an already identified card again")

    monkeypatch.setattr(packs.auto, "find_language_text", unexpected_retry)
    assert packs._read_zh_farm_pack((959, 451), (679, 371, 1039, 971),
                                    {"体检": 0, "LCB": -4}, -9) == ("体检", 0)


def test_farm_failed_title_retry_keeps_original_logo_clues_and_unknown_weight(monkeypatch):
    monkeypatch.setattr(packs.cfg, "set_win_size", 720)
    monkeypatch.setattr(packs.auto, "find_text_element", lambda *a, **kw: ["DAWN", "Walpurgis Night"])
    boxes = []
    monkeypatch.setattr(packs.auto, "find_language_text", lambda zh, en, box: boxes.append(box) or False)
    assert packs._read_zh_farm_pack((272, 223), (132, 183, 312, 483),
                                    {"体检": -5}, -7) == ("DAWN Walpurgis Night", -7)
    assert boxes == [(128, 434, 328, 515)]


def test_infinity_title_ignores_chain_badges_and_keeps_railway_number():
    assert packs._pack_title_box((543, 446), 1440) == (256, 867, 655, 1030)
    assert packs._pack_title_box((272, 223), 720) == (128, 434, 328, 515)
    assert packs._pack_title(["HAINBATTLE!", "!CHAINBATTLE!", "长线战斗"]) == ""
    assert packs._pack_title(["MAI", "1号线：疯狂"]) == "1号线：疯狂"
    assert packs._pack_title(["Midspring", "仲春夜之梦2", "已持有"]) == "仲春夜之梦2"
    assert packs._refresh_count(["C", "刷新", "5/5"]) == 5
    assert packs._refresh_count(["Refresh", "0 / 5"]) == 0
    for bad in (["2/5"], ["刷新", "3/2"], ["刷新", "99/99"], False):
        assert packs._refresh_count(bad) is None


def test_floor13_prefers_recognized_pack_over_neutral_tie_and_refreshes_last_offer(monkeypatch, tmp_path):
    advisor = _advisor(monkeypatch, tmp_path)
    assert advisor._lookup_pack_base_danger("未收录测试包甲") is None
    assert advisor._lookup_pack_base_danger("未收录测试包乙") is None
    third = ["血腥味", "未收录测试包甲", "去海边激蟹", "1号线：疯狂", "无法成为血魔的人们"]
    assert advisor.choose_theme_pack(13, True, third, [-5, -5, 0, -5, -5], 3) == (2, False)
    last = ["1号线：疯狂", "未收录测试包乙", "仲春夜之梦2", "5号线", "3号线"]
    assert advisor.choose_theme_pack(13, True, last, [-5] * 5, 2)[1]
    index, refresh = advisor.choose_theme_pack(13, True, last, [-5] * 5, 0)
    assert not refresh and index in (1, 2)
    assert advisor.choose_theme_pack(13, True, ["1号线：疯狂"], [0], 1) == (0, True)


def test_floor10_stops_after_refreshing_out_of_an_unsafe_pack(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger

    actor = _advisor(monkeypatch, tmp_path)
    actor.decision_ledger = DecisionLedger(tmp_path)
    first = ["绞丝结线", "尸山血海", "梦之终焉", "深夜清扫复刻", "黎明后贯穿而来之楔"]
    second = ["沉沦泛滥", "3号线", "4号线-第4区段", "琥珀色的黄昏", "停滞的怠情"]
    weights = [-5] * 5
    actor.watchdog.memory["pack_danger_overrides"] = {"沉沦泛": 12, "停滞的": 24}
    # Keep the first known in-range offer only when the last page was out of range.
    assert actor.choose_theme_pack(10, True, first, weights, 5)[1]
    assert actor.choose_theme_pack(10, True, second, weights, 4) == (3, False)
    assert actor.current_pack_name == "琥珀色的黄昏"
    assert actor.confirmed_pack is None
    assert [p["refresh"] for p in actor.decision_ledger.floors[10]["packs"]] == [True, False]


@pytest.mark.parametrize("reason", [
    "first", "no_refresh", "same_count", "same_offer", "prior_in_range", "exited", "other_floor",
    "penalty", "revive", "avoid", "threshold", "lethal", "unknown_limit",
])
def test_pack_refresh_exception_requires_clean_in_range_offer(monkeypatch, tmp_path, reason):
    from scripts.ops.mirror_decisions import DecisionLedger

    actor = _advisor(monkeypatch, tmp_path)
    actor.decision_ledger = DecisionLedger(tmp_path)
    name = "琥珀色的黄昏"
    prior = "保存的信念" if reason == "prior_in_range" else "深夜清扫复刻"
    floor = 11 if reason == "other_floor" else 10
    if reason != "first":
        actor.decision_ledger.record(floor, "pack", candidate=prior, refresh=reason != "no_refresh",
                                     left=4 if reason == "same_count" else 5,
                                     alternatives=[prior, name] if reason == "same_offer" else [prior])
    if reason == "exited":
        actor.decision_ledger.record(floor, "pack_exit", title=prior, left_screen=True)
    if reason == "penalty":
        actor.watchdog.memory["pack_danger_overrides"] = {name: 1}
    if reason == "revive":
        actor.mass_revives[(floor, name)] = 900
    if reason in ("lethal", "unknown_limit"):
        actor._lookup_pack_base_danger(name)
        for rule in actor._kb_pack_rules:
            if "黄昏" in rule["keyword"]:
                if reason == "lethal":
                    rule["lethal_unbreakable"] = True
                else:
                    del rule["max_safe_floor"]
    assert actor.choose_theme_pack(floor, True, [name], [-99 if reason == "avoid" else -5], 4,
                                   preferred_threshold=1 if reason == "threshold" else 0) == (0, True)


def test_keyboard_route_uses_verified_edges_and_only_sends_first_step(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    advisor = _advisor(monkeypatch, tmp_path)
    advisor.decision_ledger = DecisionLedger(tmp_path)
    s = Image.new("RGB", (2560, 1440))
    monkeypatch.setattr(roads.cfg, "set_win_size", 1440)
    monkeypatch.setattr(roads.cfg, "mirror_keyboard_simple_pathfinding", True)
    monkeypatch.setattr(roads.cfg, "mirror_keyboard_navigation", True)
    monkeypatch.setattr(roads.auto, "screenshot", s)
    monkeypatch.setattr(roads.auto, "take_screenshot", lambda **kw: s)
    monkeypatch.setattr(roads.auto, "find_element", lambda asset, **kw: (460, 720))
    monkeypatch.setattr(roads.auto, "find_text_element", lambda *a, **kw: ["6168"])
    monkeypatch.setattr(roads, "identify_nodes", lambda *a, **kw: [
        ("risky_encounter", (980, 283)), ("battle", (980, 720)), ("event", (980, 1157)),
        ("focused_encounter", (1500, 283)), ("shop", (1500, 720)),
    ])
    mid, top, bottom = roads.Row.MID, roads.Row.TOP, roads.Row.BOTTOM
    edges = [(1, mid, top), (1, mid, mid), (2, mid, mid), (2, top, top)]
    monkeypatch.setattr(roads, "identify_road", lambda *a, **kw: edges)
    keys = []
    monkeypatch.setattr(roads.auto, "key_press", keys.append)
    monkeypatch.setattr(roads, "sleep", lambda *a: None)
    monkeypatch.setattr(roads, "_keyboard_enter_succeeded", lambda: True)
    mirror = SimpleNamespace(floor=13, expert_advisor=advisor, endless_mode=True,
                             mirror_map=roads.MirrorMap(floor=13, hard_mode=True))
    assert Mirror.search_road(mirror)
    assert keys == ["right"]  # reachable battle -> shop, not risky -> focused
    edges[:] = [(1, mid, bottom)]
    assert Mirror.search_road(mirror, map_alive=12)
    assert keys == ["right", "down"]
    edges.clear()
    assert roads.plan_keyboard_step(advisor, 13) is None
    monkeypatch.setattr("tasks.mirror.mirror.search_road_simple_keyboard", lambda: True)
    assert Mirror.search_road(mirror, map_alive=10)
    row, = compact_decisions(tmp_path)
    assert row["route_rosters"] == [None, 12, 10] and row["fallbacks"] == 1
    assert keys == ["right", "down"]


def test_keyboard_map_does_not_promote_disconnected_or_ambiguous_nodes(monkeypatch):
    monkeypatch.setattr(roads.cfg, "set_win_size", 1440)
    bus = (420, 700)
    mid = roads.Row.MID
    cols = [[("battle", (940, 700))], [("event", (1460, 700))]]
    assert roads._keyboard_options(bus, cols, [(2, mid, mid)]) == ([], {})
    cols[0].append(("shop", (950, 720)))
    assert roads._keyboard_options(bus, cols, [(1, mid, mid)]) == ([], {})


@pytest.mark.parametrize("lang,lines,expected", [
    ("zh_cn", ["Midspring", "仲春夜之梦2", "已持有"], ("仲春夜之梦2", 0)),
    ("zh_cn", ["WARP快 车谋杀案复刻"], ("WARP快车", -9)),
    ("zh_cn", ["WARP快", "车谋杀案"], ("车谋杀案", -5)),
    ("zh_cn", ["历与作品"], ("刀与作品", -14)),
    ("zh_cn", ["永劫的锁"], ("永劫的锁", -5)),
    ("en", ["FAMILY", "recollection"], ("FAMILY recollection", -5)),
    ("en", ["Family Recollection"], ("Family Recollection", -8)),
    ("en", [], ("unknown", -5)),
])
def test_infinity_title_and_preference_share_one_read(monkeypatch, lang, lines, expected):
    monkeypatch.setattr(packs.path_manager, "current_language", lang)
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    reads = []
    monkeypatch.setattr(packs.auto, "find_text_element",
                        lambda _, my_crop, only_text: reads.append(my_crop) or lines)
    monkeypatch.setattr(packs.auto, "find_language_text", lambda *a: pytest.fail("already read"))
    zh = {"仲春": 0, "仲春夜": 8, "WARP快车": -9, "刀与作品": -14}
    assert packs._read_infinity_pack((543, 450), zh, {"family recollection": -8}, -5) == expected
    assert reads == [(256, 871, 655, 1034)]


def test_infinity_keeps_language_detection_and_distinct_railway_retry(monkeypatch):
    monkeypatch.setattr(packs.path_manager, "current_language", None)
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    reads = []

    def detect(zh, en, crop):
        assert zh and en
        packs.path_manager.current_language = "zh_cn"
        return False

    def read(_, my_crop, only_text):
        reads.append(my_crop)
        return ["RON", "LV"] if len(reads) == 1 else ["5号线"]

    monkeypatch.setattr(packs.auto, "find_language_text", detect)
    monkeypatch.setattr(packs.auto, "find_text_element", read)
    assert packs._read_infinity_pack((1382, 453), {"5号线": -20}, {"ron": 7}, -5) == ("5号线", -20)
    assert reads == [(1095, 874, 1494, 1037), (1100, 890, 1472, 1004)]


@pytest.mark.parametrize("counts,expected", [
    ([5], [False]), ([0, 5], [False, False]), ([3, 5], [False, True]), ([2, 0, 5], [False, True, False]),
])
def test_infinity_waits_for_offers_before_refreshing(monkeypatch, counts, expected):
    seen, titles, choices, drags = [], [], [], []
    row = [(543 + i * 421, 450) for i in range(5)]
    frames = iter(counts)

    def detect(name, **kw):
        if name.endswith("/theme_pack_features.png"):
            seen.append(kw.get("take_screenshot"))
            return list(row[:next(frames)])
        if name.endswith("/refresh_assets.png"):
            assert len(titles) == 5
        return False

    def choose(**kwargs):
        choices.append(kwargs["pack_names"])
        return 2, False

    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.theme_list, "get_effective_theme_pack_list", lambda *a: {})
    monkeypatch.setattr(packs, "read_pack_rewards", lambda *a: [])
    monkeypatch.setattr(packs, "_read_infinity_pack", lambda p, *a: titles.append(p) or (str(p[0]), -5))
    monkeypatch.setattr(packs, "auto", SimpleNamespace(
        check_stop=lambda: None, sleep=lambda _: None, take_screenshot=lambda: True, screenshot=object(),
        find_element=detect, mouse_drag_down=lambda *a: drags.append(a),
        click_element=lambda *a, **kw: pytest.fail("unexpected refresh"),
    ))
    packs.select_theme_pack(hard_mode=True, floor=12, team_num=2,
                            expert_advisor=SimpleNamespace(is_enabled=True, choose_theme_pack=choose))
    assert seen == expected and titles == row
    assert choices == [[str(x) for x, y in row]] and drags == [row[2]]


@pytest.mark.parametrize("raw,again,expected", [
    ("血味", "·血腥味", "血腥味"), ("·血腥味", None, "血腥味"),
    ("·插翅虎", None, "插翅虎"), ("插翅虎", None, "插翅虎"),
    ("·插翅虎复刻", None, "·插翅虎复刻"), ("·插翅", None, "·插翅"),
    ("··插翅虎", None, "··插翅虎"), ("·即刻处刑时间", None, "·即刻处刑时间"),
    ("去·海·边·激·蟹", None, "去·海·边·激·蟹"),
    ("血味", "血腥味复刻", "血味"), ("血味", "", "血味"),
    ("仲春夜之梦", "仲春夜之梦2", "仲春夜之梦2"),
    ("仲春夜之梦", "仲春夜之梦", "仲春夜之梦"),
])
def test_f12_clipped_pack_needs_independent_title_read(monkeypatch, raw, again, expected):
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    boxes = []
    monkeypatch.setattr(packs.auto, "find_text_element",
                        lambda *a, my_crop, **kw: boxes.append(my_crop) or [again])
    assert packs._read_infinity_title([raw], (544, 444)) == expected
    assert boxes == ([(274, 886, 612, 1031)] if again is not None else [])


def test_partial_railway_titles_are_rechecked_before_reward_ties(monkeypatch, tmp_path):
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    boxes = []
    monkeypatch.setattr(packs.auto, "find_text_element",
                        lambda _, my_crop, only_text: boxes.append(my_crop) or ["5号线"])
    rail = packs._read_infinity_title(["RON", "LV", "n2"], (1382, 453))
    assert rail == "5号线" and boxes == [(1100, 890, 1472, 1004)]
    assert packs._pack_title(["Finep7", "Recollection"]) == "Line 6 - Recollection"
    assert packs._pack_title(["LiheeTarnishing"]) == "Line 6 - Tarnishing"
    assert packs._pack_title(["mLineb7 Recollection"]) == "Line 6 - Recollection"
    assert packs._pack_title(["办与作品"]) == "刀与作品"
    assert packs._pack_title(["历与作品"]) == "刀与作品"
    assert packs._pack_title(["历与作家"]) == "历与作家"
    assert packs._pack_title(["Family Recollection"]) == "Family Recollection"
    advisor = _advisor(monkeypatch, tmp_path)
    rewards = [[], [{"system": "bleed", "owned": False}]]
    for bad in (rail, "RON LV n2", "Line 6 - Recollection", "Line 6 - Tarnishing", "刀与作品"):
        assert advisor.choose_theme_pack(
            10, True, ["无改变者", bad], [-5, -5], 3, pack_rewards=rewards
        ) == (0, False)


def test_pack_reward_emblems_require_correct_layout_and_exclude_partial_labels():
    from tasks.mirror.pack_rewards import _templates, read_pack_rewards

    packs = [(543 + 421 * i, 445) for i in range(5)]
    frame = Image.new("L", (2560, 1440))
    for slot, kind in enumerate(("bleed", "bleed", "slash", "slash")):
        icon = Image.fromarray(_templates()[kind][1])
        x = 313 + 87 * slot
        frame.paste(icon, (x + 30 - icon.width // 2, 1156 - icon.height // 2))
        if slot == 1:
            frame.paste(240, (x - 25, 1178, x + 26, 1193))
        elif slot == 2:
            frame.paste(240, (x - 2, 1178, x + 2, 1193))
    expected = [(0, "bleed", False), (1, "bleed", True), (3, "slash", False)]
    for height in (1440, 1080):
        scale = height / 1440
        strip = frame.resize((round(2560 * scale), height))
        rows = read_pack_rewards(strip, [(x * scale, y * scale) for x, y in packs])
        assert [(r["slot"], r["system"], r["owned"]) for r in rows[0]] == expected
        assert rows[1:] == [[], [], [], []]
    assert read_pack_rewards(frame, packs[::-1]) == []
    assert read_pack_rewards(frame, packs[1:]) == []
    assert read_pack_rewards(frame.resize((1280, 720)), packs) == []


@pytest.mark.parametrize("case", ["exact", "distant", "wrong system", "owned", "dim", "ambiguous"])
def test_pack_ingredient_needs_both_the_art_and_unowned_badge(monkeypatch, case):
    import numpy as np

    from tasks.mirror import pack_rewards as vision

    frame = Image.new("L", (2560, 1440))
    packs = [(543 + i * 421, 450) for i in range(5)]
    system = "bleed" if case == "wrong system" else "charge"
    icon = Image.fromarray(vision._templates()[system][1])
    x = 313 + 2*421 + 3*87
    frame.paste(icon, (x + 30 - icon.width // 2, 1156 - icon.height // 2))
    if case == "owned":
        frame.paste(240, (x - 25, 1178, x + 26, 1193))
    if case != "dim":
        art = np.random.default_rng(75).integers(0, 200, (64, 64), dtype=np.uint8)
        frame.paste(Image.fromarray(art), (x-31, 1092))
        frame.paste(icon, (x + 30 - icon.width // 2, 1156 - icon.height // 2))
    sample = np.asarray(frame.crop((x-31, 1092, x+33, 1156)))
    key = vision._art_hash(sample)
    refs = {"护腕": key ^ ((1 << (22 if case == "distant" else 6))-1)}
    if case == "ambiguous":
        refs["物理屏蔽力场"] = key
    monkeypatch.setattr(vision, "_ART_HASHES", {"charge": refs})
    offers = vision.read_pack_rewards(frame, packs)
    assert len(offers[2]) == 1 and offers[2][0]["slot"] == 3
    assert offers[2][0].get("ingredient") == ("护腕" if case == "exact" else None)


@pytest.mark.parametrize("case", [
    "early", "late", "owned", "wrong system", "present", "complete", "bad score", "preference",
    "refresh", "disabled", "no second", "old build", "failed", "costly", "partial", "banner", "danger",
])
def test_dual_pack_material_only_breaks_an_existing_safe_tie(monkeypatch, tmp_path, case):
    advisor = _advisor(monkeypatch, tmp_path)
    names = ["甲主题", "乙主题", "丙主题", "丁主题", "戊主题"]
    if case == "banner":
        names[1] = "O !CHAIN BATTLE! 长线战斗 RO"
    scores = [-50 if case == "refresh" else -20] * 5
    if case == "bad score":
        scores[1] -= 1
    advisor._engine = SimpleNamespace(rank_theme_packs=lambda req: {
        "ranked": [dict(index=i, score=s, danger_penalty=-s+int(i == 1 and case == "danger"))
                   for i, s in enumerate(scores)],
        "should_refresh": case == "refresh",
    })
    monkeypatch.setattr(advisor, "_lookup_pack_base_danger", lambda name: None)
    saved = []
    advisor.record_stage = lambda _, meta, **kw: saved.append(meta)
    advisor.secondary_archetype = "slash" if case == "old build" else "charge"
    advisor.owned_gifts = ["1B型八角螺栓", "物理屏蔽力场"]
    if case == "present":
        advisor.owned_gifts.append("护腕+")
    if case == "complete":
        advisor.owned_gifts.append("第一类永动机")
    original = advisor.owned_gifts.copy()
    if case == "failed":
        advisor.pack_retries[12, names[1]] = 2
    if case == "costly":
        advisor.mass_revives[12, names[1]] = 400
    rewards = [[dict(system="bleed", owned=False)], [dict(
        system="bleed" if case == "wrong system" else "charge", owned=case == "owned",
        ingredient="护" if case == "partial" else "护腕")], [], [], []]
    weights = ([2] if case == "preference" else [-5]) + [-5]*4
    choice = advisor.choose_theme_pack(3 if case == "early" else 12, case != "disabled", names, weights,
                                       int(case == "refresh"), pack_rewards=rewards,
                                       secondary_reward_system=None if case == "no second" else "charge")
    changed = case in ("early", "late")
    assert choice == (int(changed), case == "refresh")
    assert advisor.owned_gifts == original
    if changed:
        assert saved[-1]["core_offers"][1] == ["护腕"]
    assert all(not candidate["reward_gifts"] for candidate in saved[-1]["request"]["candidates"])


@pytest.mark.parametrize("dual", [True, False])
def test_early_floor_reads_same_frame_only_for_enabled_charge_route(monkeypatch, dual):
    row = [(543 + i*421, 450) for i in range(5)]
    shot, reads, choices, drags = object(), [], [], []
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.theme_list, "get_effective_theme_pack_list", lambda *a: {})
    monkeypatch.setattr(packs, "_read_zh_farm_pack", lambda *a: ("情感评判", 0))
    monkeypatch.setattr(packs, "read_pack_rewards", lambda frame, anchors: reads.append((frame, anchors)) or [[]]*5)
    monkeypatch.setattr(packs, "auto", SimpleNamespace(
        check_stop=lambda: None, sleep=lambda _: None, take_screenshot=lambda: True, screenshot=shot,
        find_element=lambda name, **kw: row.copy() if name.endswith("/theme_pack_features.png") else False,
        mouse_drag_down=lambda *a: drags.append(a), click_element=lambda *a, **kw: pytest.fail("unexpected refresh"),
    ))
    advisor = SimpleNamespace(is_enabled=True, secondary_archetype="charge" if dual else None,
                              choose_theme_pack=lambda **kw: choices.append(kw["pack_rewards"]) or (2, False))
    packs.select_theme_pack(True, 3, 2, expert_advisor=advisor, secondary_reward_system="charge")
    assert reads == ([(shot, row)] if dual else [])
    assert choices == [[[]]*5 if dual else []] and drags == [row[2]]


def test_reward_priority_uses_only_unowned_systems_without_weakening_pack_safety(monkeypatch, tmp_path):
    advisor = _advisor(monkeypatch, tmp_path)
    assert advisor._lookup_pack_base_danger("未收录测试包甲") is None
    assert advisor._lookup_pack_base_danger("仲春夜之梦2") is None
    saved = []
    advisor.record_stage = lambda _, meta, **kw: saved.append(meta)
    bleed = {"system": "bleed", "owned": False}
    slash = {"system": "slash", "owned": False}
    unknown = {"system": "bleed"}
    names = ["未收录测试包甲", "仲春夜之梦2", "1号线：疯狂"]
    offers = [[{**bleed, "owned": True}, unknown], [slash], [bleed] * 4]
    args = (13, True, names, [-5] * 3, 0)
    assert advisor.choose_theme_pack(*args, pack_rewards=offers) == (0, False)
    assert advisor.choose_theme_pack(*args, pack_rewards=offers, secondary_reward_system="slash") == (1, False)
    assert saved[-1]["new_team_rewards"] == [(0, 0), (0, 1), (4, 0)]
    assert all(item["reward_gifts"] == [] for item in saved[-1]["request"]["candidates"])
    offers[0] = [bleed]
    assert advisor.choose_theme_pack(*args, pack_rewards=offers, secondary_reward_system="slash") == (0, False)
    assert advisor.choose_theme_pack(13, True, names, [-5] * 3, 2, pack_rewards=offers)[1]
    offers[1] = [bleed] * 3
    assert advisor.choose_theme_pack(13, True, names, [1, -5, -5], 0, pack_rewards=offers)[0] == 0
    assert advisor.choose_theme_pack(13, True, ["地震", "1号线"], [0, 0], 1, pack_rewards=[[], [bleed] * 4]) == (0, False)
    assert advisor.choose_theme_pack(13, True, ["1号线"], [0], 1, pack_rewards=[[bleed] * 4]) == (0, True)


def test_pack_and_victory_rewards_follow_secondary_toggle_and_fusion():
    mirror = Mirror.__new__(Mirror)
    mirror.second_system = True
    mirror.second_system_select = 7
    mirror.shop = SimpleNamespace(second_system_action=[1, 1, 1, 1], fuse_IV=False)
    mirror.second_system_setting = 0
    assert mirror._secondary_reward_system() is None
    mirror.shop.fuse_IV = True
    assert mirror._secondary_reward_system() == "slash"
    mirror.shop.fuse_IV = False
    mirror.second_system_setting = 1
    assert mirror._secondary_reward_system() == "slash"
    mirror.shop.second_system_action[2] = 0
    assert mirror._secondary_reward_system() is None
    mirror.shop.second_system_action[2] = 1
    mirror.second_system = False
    assert mirror._secondary_reward_system() is None

def test_shop_path_needs_matching_map_count_or_high_funds(monkeypatch, tmp_path):
    from scripts.ops.mirror_decisions import DecisionLedger, compact_decisions

    advisor = _advisor(monkeypatch, tmp_path)
    advisor.decision_ledger = DecisionLedger(tmp_path)
    advisor.watchdog.memory["needs_shop_revive"] = True  # Persisted signal alone is stale.
    saved = []
    advisor.record_stage = lambda _, meta, **kw: saved.append(meta)
    frame = Image.new("RGB", (2560, 1440), (30, 30, 30))
    step = (int(2560 * 0.855) - int(2560 * 0.145)) // 12
    for idx in range(11):
        x = int(2560 * 0.145) + step * idx
        frame.paste((24, 60, 99), (x, 1274, x + step, 1368))
    monkeypatch.setattr(roads.cfg, "set_win_size", 1440)
    monkeypatch.setattr(roads.cfg, "mirror_keyboard_simple_pathfinding", True)
    monkeypatch.setattr(roads.cfg, "mirror_keyboard_navigation", True)
    monkeypatch.setattr(roads.auto, "screenshot", frame)
    monkeypatch.setattr(roads.auto, "take_screenshot", lambda **kw: frame)
    monkeypatch.setattr(roads.auto, "find_element", lambda *a, **kw: (420, 700))
    monkeypatch.setattr(roads, "identify_nodes", lambda *a, **kw: [
        ("event", (940, 263)), ("shop", (940, 700)),
    ])
    mid = roads.Row.MID
    monkeypatch.setattr(roads, "identify_road", lambda *a, **kw: [(1, mid, roads.Row.TOP), (1, mid, mid)])
    money = ["400"]
    monkeypatch.setattr(roads.auto, "find_text_element", lambda *a, **kw: money)
    moves = []
    mirror = SimpleNamespace(floor=13, expert_advisor=advisor, endless_mode=True,
                             mirror_map=SimpleNamespace(enter_next_node=lambda move: moves.append(move) or True))
    for alive in (None, 9, 12, 11):
        assert Mirror.search_road(mirror, map_alive=alive)
    assert moves == ["U", "U", "U", "M"]
    row, = compact_decisions(tmp_path)
    assert row["routes"] == 4 and row["last_route"]["enter_clicked"]
    assert row["route_rosters"] == [None, 9, 12, 11]
    assert row["last_route"]["path"] == ["shop"] and row["last_route"]["cost"] == 400
    assert [r["request"]["confirmed_alive"] for r in saved] == [None, None, None, 11]
    money[:] = ["2,500"]
    assert roads.plan_keyboard_step(advisor, 13, map_alive=12) == "M"
    for malformed in ([], ["266", "6168"], ["?,500"], ["10,00"], ["25%"], ["123456"]):
        money[:] = malformed
        assert roads.plan_keyboard_step(advisor, 13, map_alive=11) == "U"
    monkeypatch.setattr(roads.auto, "find_text_element", lambda *a, **kw: 1 / 0)
    assert roads.plan_keyboard_step(advisor, 13, map_alive=11) == "U"
    assert saved[-1]["request"]["cost"] == 0


def test_hard_farm_does_not_refresh_safe_first_screen_due_to_old_loss(monkeypatch, tmp_path):
    advisor = _advisor(monkeypatch, tmp_path)
    advisor.watchdog.memory["pack_danger_overrides"] = {"地狱鸡": 40.0}
    offers = ["O 迎宝 Spring Cultivation ", "自以为", "地狱鸡", "号线", "清扫"]
    assert advisor.choose_theme_pack(5, True, offers, [-5] * 5, 3) == (2, False)
    assert advisor.watchdog.extra_pack_danger("地狱鸡") == 40.0
    # An explicit player blacklist and higher-floor risk are still honored.
    assert advisor.choose_theme_pack(5, True, offers, [-5, -5, -99, -5, -5], 3)[0] != 2
    assert advisor.choose_theme_pack(12, True, offers, [-5] * 5, 3) != (2, False)


def test_hard_farm_f5_avoids_or_refreshes_experience_memory_pack(monkeypatch, tmp_path):
    advisor = _advisor(monkeypatch, tmp_path)
    offers = ["琢春", "号线", "割舍", "号线", "经验"]
    assert (advisor._lookup_pack_base_danger("经验") or 0.0) >= 30.0
    assert advisor.choose_theme_pack(5, True, offers, [-5] * 5, 3)[1] is True


@pytest.mark.parametrize("raw", ["RO号ND", "ROUN线", "R号线", "RO号线", "RS号线", "R7号线"])
@pytest.mark.parametrize("lane", range(5))
def test_merry_go_round_fragment_promotes_only_a_reread_line_five(monkeypatch, raw, lane):
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    seen = []
    target = (543 + 421*lane, 451)

    def read(_, my_crop, only_text):
        seen.append(my_crop)
        return [raw] if len(seen) == 1 else ["5号线"]

    monkeypatch.setattr(packs.auto, "find_text_element", read)
    assert packs._read_infinity_pack(target, {"号线": -13}, {}, -5) == ("5号线", -13)
    assert seen == [packs._pack_title_box(target, 1440), (255+421*lane, 890, 626+421*lane, 1004)]


@pytest.mark.parametrize("second", [[], ["5号"], ["号线"], ["4号线"], ["5号线", "3号线"], ["5号线续篇"]])
def test_railway_number_is_not_inferred_from_an_english_logo(monkeypatch, second):
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    boxes = []
    monkeypatch.setattr(packs.auto, "find_text_element",
                        lambda *a, my_crop, **kw: boxes.append(my_crop) or second)
    assert packs._read_infinity_title(["RO号ND"], (550, 452)) == "RO号ND"
    assert len(boxes) == 1
    for name in ("5号线", "4号线", "3号线！终点站", "RO号ND复刻", "1号线", "RO号线A"):
        assert packs._read_infinity_title([name], (550, 452)) == name
    assert packs._read_infinity_title(["RO号ND"], (683, 452)) == "RO号ND"
    monkeypatch.setattr(packs.path_manager, "current_language", "en")
    assert packs._read_infinity_title(["RO号ND"], (550, 452)) == "RO号ND"
    assert len(boxes) == 1


@pytest.mark.parametrize("whole, band", [
    ("历与作品", "办与作品"), ("办与作品", "力与作品"), ("办与作品", "办与作品"), ("历与作品", "方与作品"),
])
def test_last_black_farm_page_keeps_blade_risk_despite_warning_prefix(monkeypatch, tmp_path, whole, band):
    actor = _advisor(monkeypatch, tmp_path)
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    seen = []
    raw = ["O", "VARNING!", "IWARNING!", whole]
    monkeypatch.setattr(packs.auto, "find_text_element", lambda _, my_crop, only_text: seen.append(my_crop) or raw)

    def retry(zh, en, box, *, lines_out=None):
        seen.append(box)
        if lines_out is not None:
            lines_out.extend([band])
        return False

    monkeypatch.setattr(packs.auto, "find_language_text", retry)
    pos, crop = (1807, 444), (1527, 364, 1887, 964)
    name, weight = packs._read_zh_farm_pack(pos, crop, {"刀与作": -9, "刀与作品": -5}, -2)
    assert seen == [crop, (1520, 865, 1919, 1028)]
    assert (name, weight) == ("刀与作品", -9)
    assert actor._lookup_pack_base_danger(name) == 26.0


@pytest.mark.parametrize("first, second", [
    (["历与作品"], []), (["历与作"], ["办与作品"]), (["方与作品展"], ["力与作品"]),
    (["历与作品"], ["历与作家"]), (["历与作品"], ["时间杀人时间"]),
    (["历与作品", "别的标题"], ["办与作品"]), (["历与作品"], ["力与作品", "其他"]),
    (["WARNING!"], ["方与作品"]), (["历与作品"], ["力马作品"]),
])
def test_blade_reread_rejects_ambiguous_incomplete_or_unrelated_titles(monkeypatch, first, second):
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.auto, "find_text_element", lambda *a, **kw: first)

    def retry(zh, en, box, *, lines_out=None):
        if lines_out is not None:
            lines_out.extend(second)
        return False

    monkeypatch.setattr(packs.auto, "find_language_text", retry)
    assert packs._read_zh_farm_pack((543, 451), (1, 2, 3, 4), {"刀与作": -7}, -3) == (" ".join(first), -3)


def test_blade_explicit_weights_and_title_matches_win(monkeypatch):
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.auto, "find_text_element", lambda *a, **kw: ["历与作品"])
    monkeypatch.setattr(packs.auto, "find_language_text", lambda *a, **kw: pytest.fail("unnecessary retry"))
    pos, crop = (543, 451), (263, 371, 623, 971)
    assert packs._read_zh_farm_pack(pos, crop, {"历与作": 3, "刀与作品": -8}, -5) == ("历与作", 3)

    def retry(zh, en, box, *, lines_out=None):
        if lines_out is not None:
            lines_out.append("力与作品")
        return False

    monkeypatch.setattr(packs.auto, "find_language_text", retry)
    assert packs._read_zh_farm_pack(pos, crop, {"琢春": 0}, -3) == ("历与作品", -3)
    assert packs._read_zh_farm_pack(pos, crop, {"刀与作品": 0}, -3) == ("刀与作品", 0)

    def configured_band(zh, en, box, *, lines_out):
        lines_out.append("力与作品")
        return packs.TextMatchResult(value=-1, text="力与作", position=[0, 0])

    monkeypatch.setattr(packs.auto, "find_language_text", configured_band)
    assert packs._read_zh_farm_pack(pos, crop, {"刀与作品": -5, "力与作": -1}, -3) == ("力与作", -1)


@pytest.mark.parametrize("lane", range(5))
@pytest.mark.parametrize("raw, again", [("力与作品", "方与作品"), ("方与作品", "历与作品"), ("力与作品", "力与作品")])
def test_deep_blade_candidate_requires_a_second_read_on_its_own_card(monkeypatch, raw, again, lane):
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    seen = []
    target = (543 + 421 * lane, 451)

    def read(_, my_crop, only_text):
        seen.append(my_crop)
        return [raw] if len(seen) == 1 else [again]

    monkeypatch.setattr(packs.auto, "find_text_element", read)
    assert packs._read_infinity_pack(target, {"刀与作": -12}, {}, -5) == ("刀与作品", -12)
    assert seen == [packs._pack_title_box(target, 1440), (274+421*lane, 886, 612+421*lane, 1031)]


@pytest.mark.parametrize("second", [[], ["方与作"], ["力与作品集"], ["力与作品", "不同卡包"], ["力马作品"]])
def test_deep_blade_reread_preserves_ambiguous_title_and_language(monkeypatch, second):
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    seen = []
    monkeypatch.setattr(packs.auto, "find_text_element", lambda *a, **kw: seen.append(kw["my_crop"]) or second)
    assert packs._read_infinity_title(["力与作品"], (550, 451)) == "力与作品"
    assert packs._read_infinity_title(["方与作品"], (683, 452)) == "方与作品"
    assert packs._read_infinity_title(["其他", "力与作品"], (550, 451)) == "力与作品"
    monkeypatch.setattr(packs.path_manager, "current_language", "en")
    assert packs._read_infinity_title(["力与作品"], (550, 451)) == "力与作品"
    assert len(seen) == 1

@pytest.mark.parametrize(("raw", "pos", "box", "canonical"), [
    ("IARP快车谋杀案复刻", (544, 450), (236, 882, 650, 978), "WARP快车谋杀案复刻"),
    ("VARP快车谋杀案复刻", (544, 449), (236, 882, 650, 978), "WARP快车谋杀案复刻"),
    ("VARP快车谋杀案", (544, 450), (236, 882, 650, 978), "WARP快车谋杀案"),
    ("NARP快车谋杀案", (545, 448), (236, 882, 650, 978), "WARP快车谋杀案"),
    ("NARP快车谋杀案", (2171, 460), (1823, 882, 2237, 978), "WARP快车谋杀案"),
])
@pytest.mark.parametrize("fault", ["none", "other", "extra", "blank", "failure", "title_changed", "wrong_frame"])
def test_warp_exact_card_band_must_confirm_the_same_edition(monkeypatch, raw, pos, box, canonical, fault):
    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    screen = Image.new("L", (2560, 1440))
    monkeypatch.setattr(packs.auto, "screenshot", screen)
    calls = []

    def detect(_, my_crop, only_text):
        calls.append(my_crop)
        if len(calls) == 1:
            return ["EXPRESS", raw]
        assert only_text
        if fault == "failure":
            raise RuntimeError("no text")
        if fault == "wrong_frame":
            packs.auto.screenshot = screen.copy()
        other = canonical.removesuffix("复刻") if canonical.endswith("复刻") else canonical + "复刻"
        return {"other": [other], "extra": [canonical, "时间杀人时间复刻"], "blank": [],
                "title_changed": ["WARP快车谋杀案夏刻"]}.get(fault, [canonical])

    monkeypatch.setattr(packs.auto, "find_text_element", detect)
    got = packs._read_infinity_pack(pos, {"谋杀": -9}, {}, -5)
    assert calls == [packs._pack_title_box(pos, 1440), box]
    assert got == (canonical if fault == "none" else raw, -9)


@pytest.mark.parametrize("case", ["explicit", "normal", "moved", "misaligned", "resized", "other",
                                  "ambiguous", "disabled", "english", "truncated", "marked", "caption"])
def test_warp_recheck_never_rewrites_unrelated_pack_titles(monkeypatch, case):
    monkeypatch.setattr(packs.path_manager, "current_language", "en" if case=="english" else "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1080 if case=="resized" else 1440)
    monkeypatch.setattr(packs.auto, "screenshot", Image.new("L", (1280, 720) if case=="disabled" else (2560, 1440)))
    raw = {"normal": "WARP快车谋杀案复刻", "other": "ZARP快车谋杀案", "truncated": "ARP快车谋杀案",
           "marked": "IARP快车谋杀案复刻?", "caption": "IARP快车谋杀案夏刻"}.get(case, "IARP快车谋杀案复刻")
    reads = []
    lines = (["别的卡包"] if case == "ambiguous" else []) + [raw]
    pos = (638, 450) if case == "moved" else (544, 397) if case == "misaligned" else (544, 450)
    monkeypatch.setattr(packs.auto, "find_text_element", lambda _, my_crop, **kw: reads.append(my_crop) or lines)
    weights = {raw: 11, "谋杀": -5} if case == "explicit" else {"谋杀": -5}
    assert packs._read_infinity_pack(pos, weights, {}, -5) == (raw, 11 if case == "explicit" else -5)
    assert len(reads) == 1


@pytest.mark.parametrize("case", ["standard", "rerun", "no_logo", "conflict", "custom", "ambiguous",
                                  "disabled", "broken", "english_only", "vague_logo"])
def test_farm_warp_edition_preserves_weights_without_another_read(monkeypatch, case):
    raw = "WARP快车谋杀案"
    again = raw + "复刻"
    lines = ["MURDER", "ONTHE", "IYARPEXPRESS", raw]
    if case in ("rerun", "custom", "disabled"):
        lines = ["BokGak", "IURDERT", "ONTHE", "IVARPEXPRESS", again]
    if case == "no_logo":
        lines[-1] = again
    if case == "conflict":
        lines.insert(0, "BokGak")
    if case == "ambiguous":
        lines.append("时间杀人时间")
    if case == "broken":
        lines[-1] = "IARP快车谋杀案"
    if case == "english_only":
        lines[-1] = "谋杀"
    if case == "vague_logo":
        lines = ["MURDER", raw]
    calls = []
    monkeypatch.setattr(packs.auto, "find_text_element", lambda *a, **kw: calls.append(kw["my_crop"]) or lines)
    weights = {again: -7, "谋杀": -5} if case == "custom" else {"谋杀": -5}
    result = packs._read_zh_farm_pack((959,451), (679,371,1039,971), weights, -5, case != "disabled")
    assert result == ({"standard": raw, "rerun": again, "custom": again}.get(case, "谋杀"),
                      -7 if case == "custom" else -5)
    assert calls == [(679,371,1039,971)]

@pytest.mark.parametrize("mode", ["red", "noir", "push", "lower", "hollow", "partial"])
def test_farm_warp_duplicate_keywords_do_not_change_other_teams_or_authorize_a_purchase(monkeypatch, tmp_path, mode):
    from scripts.ops.mirror_decisions import DecisionLedger

    actor = _advisor(monkeypatch, tmp_path)
    actor.dual_farm = mode != "push"
    actor.hollow_farm = mode == "hollow"
    actor.archetype, actor.secondary_archetype = ("charge", "tremor") if mode == "noir" else ("bleed", "charge")
    actor.decision_ledger = DecisionLedger(tmp_path)
    row = [(538+421*i,451) for i in range(5)]
    floor = 4 if mode == "lower" else 5
    clicks, reads = [], []
    weights = {"琢春": -4, "谋杀": -5, "保存的": -3, "束缚的": -5}
    plain = "WARP快车谋杀案"
    rerun = plain+"复刻"
    lines = [["琢春"], ["IYARPEXPRESS", plain], ["保存的信念"],
             ["BokGak","IVARPEXPRESS", rerun if mode!="partial" else "谋杀"], ["束缚的色欲"]]

    def read(_, *, my_crop, only_text):
        reads.append(my_crop)
        return lines[len(reads)-1]

    def detect(name, **kw):
        if name.endswith("/theme_pack_features.png"):
            return list(row)
        if name.endswith("/refresh_assets.png"):
            return (2048, 94)  # A visible dim button, zero remaining refreshes.
        return False

    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.cfg, "skip_event_pack", False)
    monkeypatch.setattr(packs.cfg, "select_event_pack", False)
    monkeypatch.setattr(packs.theme_list, "get_effective_theme_pack_list", lambda *a: weights)
    monkeypatch.setattr(packs, "read_pack_rewards", lambda *a: [[] for _ in row])
    monkeypatch.setattr(packs, "auto", SimpleNamespace(
        check_stop=lambda:None, take_screenshot=lambda:True, screenshot=Image.new("L", (2560,1440)),
        sleep=lambda t:None, find_text_element=read, find_element=detect,
        mouse_drag_down=lambda *a: clicks.append(a), click_element=lambda *a: pytest.fail("unexpected refresh")))
    actor.watchdog.memory["pack_danger_overrides"] = {"束缚的色欲": 45, "WARP快车谋杀案复系刻": 8,
                                                       "切琢春复刻":15, "保存的信念":8}
    packs.select_theme_pack(True, floor, 2, expert_advisor=actor, secondary_reward_system=actor.secondary_archetype)
    page, = actor.decision_ledger.floors[floor]["packs"]
    a,b = ("谋杀","谋杀") if mode in ("push","lower","hollow") else (plain,"谋杀" if mode=="partial" else rerun)
    assert page["alternatives"] == ["琢春",a,"保存的",b,"束缚的"]
    assert "noir_goal" not in page and not actor.owned_gifts
    assert len(reads) == 5 and len(clicks) == 1 and clicks[0] in row
    assert actor.confirmed_pack == (floor, page["candidate"])


@pytest.mark.parametrize("fault,gate", [
    ("eligible","keep"), ("poor","funds_low"), ("roster","funds_unknown"), ("shield","no_shield"),
    ("no_win","no_clear"), ("late","unsafe_floor"), ("danger","history_risk"), ("original",None),
    ("revive","safety_or_preference"), ("paid","core_seen"),
])
def test_warp_verified_spelling_still_requires_the_existing_noir_route(monkeypatch,tmp_path,fault,gate):
    from scripts.ops.mirror_decisions import DecisionLedger

    actor = _advisor(monkeypatch, tmp_path)
    actor.noir_push = True
    actor.archetype,actor.secondary_archetype = "charge","tremor"
    actor.owned_gifts = [] if fault=="shield" else ["第一类永动机"]
    if fault=="paid":
        actor.owned_gifts.append("永动伺服电机")
    floor = 10 if fault=="late" else 7
    actor.decision_ledger = DecisionLedger(tmp_path)
    actor.decision_ledger.record(floor-1, "route", path=["boss"], pack_funds=500 if fault=="poor" else 1800,
                                 map_alive=11 if fault=="roster" else 12, enter_clicked=True)
    warp = "WARP快车谋杀案复刻"
    if fault!="no_win":
        actor.proven_reruns.add((floor,warp))
    actor.watchdog.memory["pack_danger_overrides"] = {warp:25 if fault=="danger" else 8}
    actor.watchdog.memory["needs_shop_revive"] = fault=="revive"
    expected = warp.removesuffix("复刻") if fault=="original" else warp
    monkeypatch.setattr(packs.path_manager,"current_language","zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.auto,"screenshot",Image.new("L",(2560,1440)))
    scans=iter([["EXPRESS", "I"+expected[1:]], [expected]])
    monkeypatch.setattr(packs.auto,"find_text_element",lambda *a,**kw:next(scans))
    title,weight = packs._read_infinity_pack((544,450),{"谋杀":-5},{},-5)
    assert title==expected
    actor.choose_theme_pack(floor,True,[title,"经验记忆","盛火时节","号线","不思观望"],[weight]*5,3)
    page, = actor.decision_ledger.floors[floor]["packs"]
    assert page.get("noir_checks",{}).get(warp)==gate
    assert page.get("noir_goal")==("永动伺服电机" if gate=="keep" else None)
    assert actor.confirmed_pack is None


@pytest.mark.parametrize(
    "case",
    [
        "red",
        "noir",
        "reverse",
        "missing_badge",
        "contradiction",
        "no_logo",
        "partial",
        "extra",
        "duplicate",
        "custom",
        "generic_penalty",
        "original_penalty",
        "hollow",
        "push",
        "other_floor",
        "partial_logo",
    ],
)
def test_time_pair_does_not_charge_rerun_history_to_the_original(monkeypatch, tmp_path, case):
    from scripts.ops.mirror_decisions import DecisionLedger

    adv = _advisor(monkeypatch, tmp_path)
    adv.dual_farm = case != "push"
    adv.hollow_farm = case == "hollow"
    adv.archetype, adv.secondary_archetype = ("charge", "tremor") if case == "noir" else ("bleed", "charge")
    adv.decision_ledger = DecisionLedger(tmp_path)
    names = ["琢春", "时间杀人", "号线", "时间杀人", "解放的"]
    lines = [
        [names[0]],
        ["TIMKKILING", "TIZE", "时间杀人时间"],
        [names[2]],
        ["BokGak", "TIMKKILLING", "TIZE", "时间杀人时间复刻"],
        [names[4]],
    ]
    if case == "missing_badge":
        lines[3].pop(0)
    if case == "contradiction":
        lines[1].insert(0, "BokGak")
    if case == "partial_logo":
        lines[1].insert(0, "BokG")
    if case == "no_logo":
        lines[1] = ["时间杀人时间"]
    if case == "partial":
        lines[3][-1] = "时间杀人"
    if case == "extra":
        lines[1].append("时间杀人时间复刻")
    if case == "duplicate":
        lines[4] = lines[1]
    if case == "reverse":
        lines[1], lines[3] = lines[3], lines[1]
    row = [(538 + 421 * i, 451) for i in range(5)]
    weights = {"琢春": -4, "时间杀人": -9 if case == "custom" else -5, "号线": -5, "解放的": -5}
    learned = {"时间杀人时间 复刻": 24}
    if case == "generic_penalty":
        learned["时间杀人"] = 16
    if case == "original_penalty":
        learned["时间杀人时间"] = 22
    adv.watchdog.memory["pack_danger_overrides"] = learned.copy()
    floor = 4 if case == "other_floor" else 5
    reads, clicks = [], []

    def read(_, *, my_crop, only_text):
        reads.append(my_crop)
        return lines[len(reads) - 1]

    def find(name, **kw):
        if name.endswith("/theme_pack_features.png"):
            return list(row)
        if name.endswith("/refresh_assets.png"):
            return (2048, 94)
        return False

    monkeypatch.setattr(packs.path_manager, "current_language", "zh_cn")
    monkeypatch.setattr(packs.cfg, "set_win_size", 1440)
    monkeypatch.setattr(packs.cfg, "skip_event_pack", False)
    monkeypatch.setattr(packs.cfg, "select_event_pack", False)
    monkeypatch.setattr(packs.theme_list, "get_effective_theme_pack_list", lambda *a: weights)
    monkeypatch.setattr(packs.theme_list, "preferred_thresholds", 0)
    monkeypatch.setattr(packs, "read_pack_rewards", lambda *a: [[] for _ in row])
    monkeypatch.setattr(packs, "_is_refresh_button_active", lambda *a: True)
    monkeypatch.setattr(
        packs,
        "auto",
        SimpleNamespace(
            check_stop=lambda: None,
            take_screenshot=lambda: True,
            screenshot=Image.new("L", (2560, 1440)),
            sleep=lambda t: None,
            find_text_element=read,
            find_element=find,
            mouse_drag_down=lambda *a: clicks.append(a),
            click_element=lambda *a: pytest.fail("unexpected input"),
        ),
    )
    # Stop after recording the first plan, before issuing any further refresh.
    saved = adv.choose_theme_pack
    decisions = []

    def inspect(**kwargs):
        decisions.append(saved(**kwargs))
        return (decisions[-1][0], False)

    monkeypatch.setattr(adv, "choose_theme_pack", inspect)
    packs.select_theme_pack(True, floor, 2, expert_advisor=adv, secondary_reward_system=adv.secondary_archetype)
    assert len(reads) == 5 and len(decisions) == 1 and len(clicks) == 1
    (page,) = adv.decision_ledger.floors[floor]["packs"]
    if case in ("red", "noir", "reverse"):
        idx = 3 if case == "reverse" else 1
        assert decisions == [(idx, False)]
        assert page["alternatives"][idx] == "时间杀人时间"
        assert page["alternatives"][4 - idx] == "时间杀人时间复刻"
    else:
        assert decisions[0][1] is True
    assert adv.watchdog.memory["pack_danger_overrides"] == learned
    assert adv.watchdog.extra_pack_danger("时间杀人时间") == 24
