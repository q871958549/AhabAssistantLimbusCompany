"""Mode-local E.G.O shards and rest rewards."""

from PIL import Image

from module.navigation.schemacraft import Word, decide, received
from module.perception.schemacraft import observe


def test_rest_ego_panel_precedes_selected_reward_but_never_trade(monkeypatch):
    words = (
        Word("休息", 169, 133, 1),
        Word("额外投掷+1", 2136, 442, 1),
        Word("1名人格的同步阶", 1468, 400, 1),
        Word("使用泛用残片", 632, 1187, 1),
        Word("E.G.O泛用残片", 210, 1096, 1),
        Word("E.G.O异想解析", 633, 1090, 1),
        Word("替换人格泛用残片", 271, 927, 1),
        Word("选择", 2233, 1207, 1),
    )
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    frame = Image.new("RGB", (2560, 1440))
    frame.paste((16, 24, 168), (2070, 1165, 2400, 1240))
    assert decide(observe(frame, None)).kind == "rest_select"
    frame.paste((16, 24, 168), (480, 1064, 790, 1119))
    obs = observe(frame, None)
    assert received("move", obs) and received("back_to_rest", obs)
    assert decide(obs).kind == "open_analysis" and decide(obs).x == 633
    words += (Word("购买", 1210, 920, 1),)
    assert not decide(observe(frame, None))


def analysis_words():
    return (
        Word("E.G.O异想解析", 257, 114, 1),
        Word("E.G.O泛用残片", 1091, 132, 1),
        Word("编队确认", 1534, 132, 1),
        Word("请选择要进行E.G.O异想解析的罪人。", 335, 173, 1),
        Word("裹尸袋", 1093, 524, 1),
        Word("异想解析II", 1068, 568, 0.9),
        Word("魔弹", 786, 933, 1),
        Word("异想解析", 758, 979, 1),
        Word("取消", 2054, 1318, 1),
        Word("确认", 2334, 1318, 1),
        Word("图式构筑", 393, 1402, 1),
    )


def test_rest_analysis_uses_rank_strokes_not_ocr(monkeypatch):
    words = analysis_words()
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    frame = Image.new("RGB", (2560, 1440))
    for dx in (20, 29, 38):
        frame.paste((242, 204, 28), (1093 + dx, 557, 1097 + dx, 583))
    assert not decide(observe(frame, None))
    frame.paste((242, 204, 28), (815, 965, 818, 991))
    obs = observe(frame, None)
    assert received("open_analysis", obs) and decide(obs).kind == "analysis_select"
    assert decide(obs).x == 786
    words += (Word("重新开始", 1482, 1012, 1),)
    assert not decide(observe(frame, None))


def test_selected_analysis_needs_matching_tier_and_fragment_debit(monkeypatch):
    from tasks.schemacraft import Run

    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: analysis_words())
    frame = Image.new("RGB", (2560, 1440))
    frame.paste((242, 204, 28), (815, 965, 818, 991))
    for x in (637, 917):
        frame.paste((30, 50, 184), (x, 651, x + 16, 992))
    frame.paste((26, 44, 193), (2220, 1270, 2430, 1360))
    assert not decide(observe(frame, None))
    for x, ink, mask in (
        (1255, (210, 210, 210), "100100101111001001001"),
        (1351, (228, 65, 65), "111101001110100100111"),
    ):
        for i, c in enumerate(mask):
            if c == "1":
                left, top = x - 10 + (i % 3) * 7, 109 + (i // 3) * 7
                frame.paste(ink, (left, top, left + 6, top + 6))
    obs = observe(frame, None)
    assert Run._swap_matches(obs, dict(kind="analysis_select", x=786, y=832))
    assert not Run._swap_matches(obs, dict(kind="analysis_select", x=1400, y=832))
    assert decide(obs).kind == "analysis_apply"
    frame.paste((0, 0, 0), (1240, 99, 1268, 165))
    assert not decide(observe(frame, None))


def test_analysis_receipt_is_not_the_initial_grid():
    from module.navigation.schema_types import Observation

    assert not received("analysis_apply", Observation("analysis", analysis_words(), "4"))
    assert not received("analysis_apply", Observation("analysis_ready", analysis_words(), "786,832"))
    assert received("analysis_apply", Observation("analysis", analysis_words(), "2"))
    assert not received("analysis_last", Observation("analysis", analysis_words(), "2"))
    assert not decide(Observation("analysis", analysis_words(), "-1"))
    assert decide(Observation("analysis", analysis_words(), "0")).kind == "close_analysis"
    assert received("analysis_last", Observation("analysis", analysis_words(), "0"))
    last = Observation("analysis_ready", analysis_words(), "786,424", selected=(2, 0))
    assert decide(last).kind == "analysis_last"
    assert not decide(Observation("analysis_ready", analysis_words(), "786,424", selected=(2, -1)))


def test_return_from_cleared_vertical_dead_end_only_on_continuous_path():
    import numpy as np

    from module.perception.schemacraft import route

    frame = np.full((1440, 2560, 3), 85, dtype=np.uint8)
    frame[670:770, 1890:1990] = (185, 10, 19)
    for y in (390, 1050):
        frame[y - 66 : y + 60, 1215:1340] = 12
    frame[470:970, 1271:1289] = (40, 64, 167)
    assert route(frame) is None
    frame[1140:1236, 1271:1289] = (40, 64, 167)
    assert route(frame) == (1280, 1050)
    frame[486:590, 1271:1289] = 90
    assert route(frame) is None


def test_visited_preview_can_reveal_final_step_only_on_connected_sword(monkeypatch):
    words = (
        Word("第4图式", 233, 121, 1),
        Word("普通遭遇战已造访的房间", 2221, 104, 0.96),
        Word("构筑力", 355, 1207, 1),
        Word("进入表象", 2250, 1288, 1),
        Word("图式构筑", 393, 1402, 1),
    )
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    frame = Image.new("RGB", (2560, 1440))
    frame.paste((45, 70, 198), (1555, 995, 1665, 1105))
    for i in range(90):
        frame.paste((41, 56, 79), (1644 - i, 1005 + i, 1665 - i, 1006 + i))
    assert decide(observe(frame, None)).kind == "revisit"
    frame.paste((45, 70, 198), (1268, 500, 1292, 954))
    frame.paste((45, 70, 198), (1430, 1038, 1461, 1062))
    obs = observe(frame, None)
    assert received("preview", obs) and decide(obs).kind == "extend_preview"
    assert not received("extend_preview", obs)


def test_final_stage_uses_near_sword_and_chains_elite_with_three_rolls():
    import numpy as np

    from module.perception.schemacraft import route

    a = np.zeros((1440, 2560, 3), np.uint8)
    a[960:1060, 2220:2310] = (186, 17, 28)
    a[710:730, 1320:2290] = (70, 90, 195)
    yy, xx = np.indices((90, 90))
    for x in (1610, 2270):
        a[665:775, x - 55 : x + 55] = (74, 97, 206)
        a[675:765, x - 45 : x + 45][abs(yy + xx - 89) < 10] = (70, 84, 150)
    g = a[1059:1107, 2361:2382]
    g[:, 12:19] = 220
    g[8:23, :7] = 220
    g[22:28, :] = 220
    assert route(a, stage=4) == (2270, 720)
    assert route(a, stage=5) == (1610, 720)
    a[:, :2330] = 0
    a[997:1104, 1560:1660] = (220, 19, 32)
    a[710:730, 950:1610] = (70, 90, 195)
    a[720:1070, 1600:1620] = (70, 90, 195)
    a[665:775, 895:1005] = (70, 90, 195)
    a[690:748, 918:980] = (183, 115, 66)
    assert route(a, stage=5) == (950, 720)
    assert route(a, stage=3) == (1610, 1050)
    a[710:730, 1100:1140] = 0
    assert route(a, stage=5) == (1610, 1050)
    g[:] = 0
    assert route(a, stage=5) == (1610, 1050)


def test_no_uptie_targets_choose_one_extra_roll_and_verify_right_card(monkeypatch):
    words = (
        Word("休息", 169, 133, 1),
        Word("额外投掷+1", 2136, 442, 1),
        Word("1名人格的同步阶", 1468, 400, 1),
        Word("没有可提高同步阶段的人", 1466, 540, 1),
        Word("格。", 1457, 584, 1),
        Word("未使用的额外投掷可带入", 2132, 588, 1),
        Word("下一图式", 2136, 629, 1),
        Word("使用泛用残片", 632, 1187, 1),
        Word("无可使用泛用残片同步的人格。", 1165, 1190, 1),
        Word("选择", 2233, 1207, 1),
    )
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: words)
    frame = Image.new("RGB", (2560, 1440))
    page = observe(frame, None)
    assert received("move", page) and received("rest_up", page)
    assert decide(page).kind == "rest_extra" and decide(page).x == 2136
    assert not received("rest_extra", page)
    frame.paste((25, 65, 210), (2070, 1165, 2400, 1240))
    assert not decide(observe(frame, None))
    frame.paste((34, 36, 112), (1910, 365, 1955, 812))
    assert not decide(observe(frame, None))
    frame.paste((34, 36, 112), (2305, 365, 2350, 812))
    ready = observe(frame, None)
    assert received("rest_extra", ready) and decide(ready).kind == "claim_extra"
    words += (Word("放弃", 1277, 911, 1),)
    assert not decide(observe(frame, None))


def test_final_detour_spends_saved_extra_rolls_but_requires_the_plus():
    import numpy as np

    from module.perception.schemacraft import extra_rolls, route

    a = np.zeros((1440, 2560, 3), np.uint8)
    a[660:780, 1550:1670] = (208, 25, 30)
    a[709:730, 950:1610] = (63, 95, 195)
    a[720:1050, 940:961] = (63, 95, 195)
    a[995:1105, 895:1005] = (63, 95, 195)
    a[1021:1079, 918:980] = (180, 110, 64)
    assert route(a, stage=5) == (1610, 720)
    mark = a[1125:1172, 2370:2430]
    for i, v in enumerate([10, 11, 13, 13, 13, 13, 13]):
        mark[20 + i, 33 : 33 + v] = (63, 95, 195)
    mark[9:20, 33:45] = (63, 95, 195)
    assert extra_rolls(a) == 0
    mark[15:37, 19:24] = (63, 95, 195)
    mark[22:27, 10:30] = (63, 95, 195)
    assert extra_rolls(a) == 4
    assert route(a, stage=5) == (950, 1050)
    assert route(a, stage=4) == (1610, 720)
