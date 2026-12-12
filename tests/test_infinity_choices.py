from types import SimpleNamespace

from PIL import Image

from module.expert.mirror_advisor import MirrorExpertAdvisor
from tasks.mirror import search_road as roads
from tasks.mirror import select_theme_pack as packs
from tasks.mirror.mirror import Mirror


def _advisor(monkeypatch, tmp_path):
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_rust_expert", True, raising=False)
    monkeypatch.setattr("module.expert.mirror_advisor.cfg.experimental_record_keyframes", False, raising=False)
    return MirrorExpertAdvisor(archetype="bleed", hard_mode=True, memory_path=tmp_path / "memory.json")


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
    third = ["血腥味", "即刻处刑时间", "去海边激蟹", "1号线：疯狂", "无法成为血魔的人们"]
    assert advisor.choose_theme_pack(13, True, third, [-5, -5, 0, -5, -5], 3) == (2, False)
    last = ["1号线：疯狂", "N公司新九人会", "仲春夜之梦2", "5号线", "3号线"]
    assert advisor.choose_theme_pack(13, True, last, [-5] * 5, 2)[1]
    index, refresh = advisor.choose_theme_pack(13, True, last, [-5] * 5, 0)
    assert not refresh and index in (1, 2)
    assert advisor.choose_theme_pack(13, True, ["1号线：疯狂"], [0], 1) == (0, True)


def test_keyboard_route_uses_verified_edges_and_only_sends_first_step(monkeypatch, tmp_path):
    advisor = _advisor(monkeypatch, tmp_path)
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
    assert Mirror.search_road(mirror)
    assert keys == ["right", "down"]
    edges.clear()
    assert roads.plan_keyboard_step(advisor, 13) is None
    assert keys == ["right", "down"]


def test_keyboard_map_does_not_promote_disconnected_or_ambiguous_nodes(monkeypatch):
    monkeypatch.setattr(roads.cfg, "set_win_size", 1440)
    bus = (420, 700)
    mid = roads.Row.MID
    cols = [[("battle", (940, 700))], [("event", (1460, 700))]]
    assert roads._keyboard_options(bus, cols, [(2, mid, mid)]) == ([], {})
    cols[0].append(("shop", (950, 720)))
    assert roads._keyboard_options(bus, cols, [(1, mid, mid)]) == ([], {})
