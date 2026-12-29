"""The attendance card covers the lobby even while its navigation bar remains visible."""

import pytest
from PIL import Image

from scripts.ops import relaunch_and_login as login
from scripts.ops.inspect_screen import classify_screen


def _poster():
    return [
        ("圣诞签到活动", 500, 277), ("活动期间，您可以根据累计出勤天数获得相应奖励。", 1192, 370),
        ("第7天", 2152, 480), ("第14天", 2152, 802), ("补签", 1465, 1165),
        ("玻璃窗", 1648, 1323), ("驾驶席", 1964, 1311),
    ]


def _offer():
    return _poster() + [("每天05:00（CST）可进行补签，", 1096, 398), ("以130付费狂气购买已解锁的奖励。", 1117, 423)]


def _award():
    return _poster() + [("获得奖励", 1280, 502), ("确认", 1310, 944)]


def _image(dim=False):
    with Image.open(login.ROOT / "assets/images/default/share" / login.EVENT_CLOSE_TEMPLATE) as img:
        frame = img.convert("RGB")
    return frame.point(lambda x: x // 2) if dim else frame


def test_only_clean_lobby_may_run_dailies():
    for pairs in (_offer(), _poster(), _award()):
        assert classify_screen([{"text": t} for t, _, _ in pairs])["scene"] == "lobby_with_modal"
    assert classify_screen([{"text": t} for t in ("玻璃窗", "驾驶席", "Christmas Attendance Check Event")])["scene"] == "lobby"


@pytest.mark.parametrize("case", [
    "open", "reward", "repeat", "mixed", "modal", "abandon", "wrong_x", "dim", "no_title", "extra_buy",
    "moved_text", "missing", "paid", "duplicate", "wrong_button", "changed", "other_game", "short", "unknown",
])
def test_attendance_only_closes_exact_poster_or_acknowledges_a_free_receipt(case):
    award = case in ("reward", "paid", "duplicate", "wrong_button", "mixed")
    pairs = _award() if award else _offer()
    img = _image(award or case == "dim")
    sent = {"close"} if case == "repeat" else set()
    if case == "modal":
        pairs.append(("确认", 1310, 944))
    if case == "abandon":
        pairs.append(("放弃", 772, 856))
    if case == "wrong_x":
        img = Image.new("RGB", img.size)
    if case == "no_title":
        pairs.pop(0)
    if case == "extra_buy":
        pairs.append(("购买", 1144, 915))
    if case == "moved_text":
        pairs[-1] = (pairs[-1][0], 1350, 700)
    if case == "paid":
        pairs.append(("消耗狂气", 1280, 700))
    if case == "mixed":
        pairs.extend(_offer()[-2:])
    if case == "duplicate":
        pairs.append(pairs[-1])
    if case == "wrong_button":
        pairs[-1] = ("确认", 1281, 855)
    if case == "short":
        img = img.resize((1280, 720))
    if case == "unknown":
        pairs.append(("是否购买补签？", 1200, 400))
    calls = []
    changed = iter([(_image(True), _award()), (img.copy(), pairs.copy())])

    def fresh():
        if case == "missing":
            return None, []
        if case == "changed":
            return next(changed)
        return img.copy(), pairs.copy()
    def click(x, y):
        calls.append((x, y))

    result = login.dismiss_attendance(img, pairs, fresh, click, sent, lambda: case != "other_game")
    expected = {"open": [(2314, 327)], "reward": [(1310, 944)]}
    assert calls == expected.get(case, [])
    assert result == {"open": "close", "reward": "award"}.get(case)
    if calls:
        assert result in sent
        assert not login.dismiss_attendance(img, pairs, fresh, click, sent, lambda: True)
        assert len(calls) == 1


def test_late_reward_replaces_poster_before_the_close_click():
    frames = iter([(_image(True), _award()), (_image(True), _award())])
    calls, sent = [], set()
    assert login.dismiss_attendance(_image(), _offer(), lambda: next(frames), lambda *p: calls.append(p),
                                    sent, lambda: True) == "award"
    assert calls == [(1310, 944)] and sent == {"award"}
    assert login.dismiss_attendance(_image(), _offer(), lambda: (_image(), _offer()), lambda *p: calls.append(p),
                                    sent, lambda: True) == "close"
    assert calls == [(1310, 944), (2314, 327)]
