"""BOX visual contracts. Private screenshot replays run separately from the suite."""

import numpy as np

from module.perception.box_reader import ego_match, ego_rank, marker, title_match


def test_commanders_title_is_not_rank():
    pool = {"10512": "拇指 东部 指挥官IIII 默尔索", "10501": "LCB 罪人 默尔索"}
    assert title_match("拇指东部指挥官", pool) == "10512"
    assert title_match("拇指东部指挥官川I", pool) == "10512"
    assert not title_match("拇指东部指挥官川II", pool)
    assert not title_match("拇指东部指挥官川I", {**pool, "10513": "拇指 东部 指挥官IIII 默尔索"})
    assert not title_match("指挥官", pool)
    assert not title_match("LCB罪人", dict(pool, **{"10101": "LCB 罪人 李箱"}))
    frame = np.zeros((540, 960, 3), np.uint8)
    for x in (769, 778, 787):
        frame[137:166, x : x + 5] = (0, 195, 250)
    for x in (850, 858, 866, 874):
        frame[85:115, x : x + 5] = (0, 195, 250)
    assert marker(frame) == 3
    assert marker(frame * 0) is None


def test_ego_rank_and_no_assumed_max():
    for n, cols in [(1, [22]), (2, [17, 28]), (3, [11, 22, 33])]:
        glyph = np.zeros((54, 44), np.uint8)
        for x in cols:
            glyph[9:43, x - 2 : x + 3] = 210
        assert ego_rank(glyph) == n
    assert ego_rank(np.zeros_like(glyph)) is None
    assert ego_match("他人之锁", {"20501": "他人之锁"}) == "20501"
    assert not ego_match("弹", {"20107": "凶弹"})


def test_detail_accepts_padded_max_only_with_four_strokes(monkeypatch):
    from types import SimpleNamespace

    from module.box_sync import Reading
    from module.perception.box_reader import Reader

    reader = object.__new__(Reader)
    reader.names = {"10512": "拇指 东部 指挥官IIII 默尔索"}
    reader.emblem = lambda img: (5, 645)
    reader.level = lambda img: 65
    frame = np.zeros((540, 960, 3), np.uint8)
    for stage, label, expected in [(4, "MAX ", Reading("10512", 65, 4)), (3, "MAX ", None), (4, "", None)]:
        words = iter(["拇指东部指挥官川", "拇指东部指挥官川I", label])
        reader.ocr = lambda *args, **kwargs: SimpleNamespace(txts=[next(words)], scores=[0.99])
        monkeypatch.setattr("module.perception.box_reader.marker", lambda img: stage)
        assert reader.detail(frame) == expected


def test_colored_ego_card_keeps_glowing_rank_strokes_separate():
    from module.box_sync import Reading
    from module.perception.box_reader import Reader

    reader = object.__new__(Reader)
    reader.names = {"20501": "他人之锁"}
    reader.read = lambda *args, **kwargs: "他人之锁"
    frame = np.zeros((1440, 2560, 3), np.uint8)
    band = frame[492:546, 621:665]
    band[:, 6:39] = (20, 82, 198)
    for x in (12, 23, 34):
        band[10:43, x - 2 : x + 3] = (50, 220, 255)
    assert reader.egos(frame, 5, 1) == [Reading("20501", None, 3)]


def test_exact_association_precedes_shared_suffix_and_requires_two_scales():
    from module.perception.box_reader import Reader

    pool = {"10205": "Zwei协会 南部4科 浮士德", "10206": "Seven协会 南部4科 浮士德"}
    assert title_match("Zwei协会南部4科", pool) == "10205"
    assert title_match("协会南部4科", pool) is None
    title = np.zeros((30, 160, 3), np.uint8)
    native = np.zeros((80, 426, 3), np.uint8)
    reader = object.__new__(Reader)
    for texts, expected in [
        (["", "Zwei协会南部4科", "Zwei协会南部4科"], "10205"),
        (["Seven协会南部4科", "Zwei协会南部4科", "Zwei协会南部4科"], None),
        (["", "Zwei协会南部4科", "", "", ""], None),
        (["", "", "", "Seven协会南部4科", "Seven协会南部4科"], "10206"),
    ]:
        words = iter(texts)
        reader.read = lambda *args: next(words)
        assert reader.detail_title(title, native, pool) == expected
