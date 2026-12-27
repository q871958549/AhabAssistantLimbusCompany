"""BOX visual contracts. Private screenshot replays run separately from the suite."""

import numpy as np

from module.perception.box_reader import ego_match, ego_rank, marker, title_match


def test_commanders_title_is_not_rank():
    pool = {"10512": "拇指 东部 指挥官IIII 默尔索", "10501": "LCB 罪人 默尔索"}
    assert title_match("拇指东部指挥官", pool) == "10512"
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
