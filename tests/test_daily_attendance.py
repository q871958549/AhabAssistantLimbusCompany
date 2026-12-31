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


def _opening():
    return [
        ("活动期间，您可以根据墨计出勤天数获得相应奖励", 1210, 373),
        ("每天05:00（CST）可进行补签", 1108, 396),
        ("以130付费狂气购买巴解锁的奖励", 1110, 421),
        ("第14天", 2152, 801),
        ("LUNACY", 1110, 1269),
    ]


@pytest.mark.parametrize("case", [
    "award", "poster", "partial", "one_frame", "wrong_game", "price", "wrong_place", "confirm", "duplicate",
    "missing", "paid", "unknown", "expired", "abandon", "reused", "dim", "late", "intermediate", "stolen", "wallet",
    "second_wallet",
])
def test_login_waits_out_fade_without_making_it_an_actionable_frame(case):
    from PIL import Image

    img = Image.new("RGB", (2560, 1440))
    pairs = _opening()
    if case == "price":
        pairs[2] = ("以260付费狂气购买已解锁的奖励。", 1110, 421)
    if case == "wrong_place":
        pairs[2] = (pairs[2][0], 1100, 810)
    if case == "duplicate":
        pairs.append(pairs[2])
    if case in {"confirm", "paid", "abandon"}:
        pairs.append(({"confirm": "确认", "paid": "是否购买补签", "abandon": "放弃"}[case], 1310, 944))
    if case == "unknown":
        pairs.pop(3)
    if case == "wallet":
        pairs[-1] = ("LUNACY", 1100, 721)
    if case == "second_wallet":
        pairs.append(pairs[-1])
    if case == "intermediate":
        img, pairs = _image(), _offer()
    calls, reads = [], []
    sent = {"award"} if case == "expired" else set()

    def fresh():
        reads.append(True)
        if case == "reused":
            return img, pairs
        if case == "missing":
            return None, []
        if case == "partial" or (case == "intermediate" and len(reads) == 1):
            return img.copy(), _opening()
        if case == "one_frame" and len(reads) > 1:
            return img.copy(), []
        if case == "poster" or (case == "late" and len(reads) == 1):
            return _image(), _offer()
        if case == "dim":
            return _image(True), _offer()
        return _image(True), _award()

    def owner():
        return case != "wrong_game" and not (case == "stolen" and reads)

    result, _ = login.login_attendance(img, pairs, fresh, lambda *pos: calls.append(pos), sent, owner)
    expected = {"poster": "close", "late": "award", "award": "award", "intermediate": "award"}.get(case)
    assert result == expected
    assert calls == {"close": [(2314, 327)], "award": [(1310, 944)]}.get(expected, [])
    if case in {"confirm", "wrong_game", "price", "wrong_place", "duplicate", "paid", "abandon", "unknown",
                "wallet", "second_wallet"}:
        assert not reads
    if case == "partial":
        assert len(reads) == 3
    if expected:
        assert len(reads) == (3 if case in ("intermediate", "late") else 2)


@pytest.mark.parametrize(
    "issue",
    [
        "ok",
        "not_farm",
        "same_day",
        "stale",
        "newer",
        "later_game",
        "modal",
        "missing",
        "settled",
        "wrong_day",
        "wrong_run",
        "other",
        "symlink",
        "unchanged_day",
        "defeat",
    ],
)
def test_rollover_closes_only_an_archived_farm_poster(monkeypatch, tmp_path, issue):
    import os
    from datetime import datetime, timezone

    from scripts.ops import daily_schedule as daily
    from scripts.ops.mirror_state import write_json

    run = tmp_path / "farm_20261231_044010"
    after = 1798670429
    state = dict(phase="PAUSED", paused_phase="WAIT_RESOURCES", wait_reason="星芒不足转困五: 未确认拥有至少 1100 星芒")
    beat = dict(started_at=1798663224, last_progress_at=1798664630, floor=4, scene="reward_card", modules_before=46)
    summary = dict(
        mode="farm_hard",
        outcome="timeout",
        team=1,
        formation_number=3,
        starlight_preset="value",
        entry_starlight=922,
        modules_before=46,
        modules_after=46,
        max_floor=4,
        interrupted_at=after - 4,
        battle_events=[dict(floor=4, exit_scene="reward_card", stalled=False)],
    )
    game = 1798654042
    day = daily.daily_refill.game_day(datetime.fromtimestamp(after, timezone.utc))
    if issue == "not_farm":
        state["phase"] = "WAIT_RESOURCES"
    if issue == "same_day":
        beat["started_at"] = 1798664601
    if issue == "stale":
        after += 8000
    if issue == "newer":
        (tmp_path / "farm_20261231_070000").mkdir()
    if issue == "later_game":
        game = 1798664655
    if issue == "settled":
        summary["modules_after"] = 41
    if issue == "wrong_day":
        day = "2027-01-01"
    if issue == "other":
        state["wait_reason"] = "用户暂停"
    if issue == "unchanged_day":
        beat["last_progress_at"] = 1798663260
    if issue == "defeat":
        summary["battle_events"][0]["exit_scene"] = "defeat"
    write_json(run / "cycle_summary.json", summary)
    write_json(run / "last_progress.json", beat)
    write_json(tmp_path / "latest_progress.json", dict(beat, floor=5) if issue == "wrong_run" else beat)
    if issue != "missing":
        _image().save(run / "lobby_after.png")
        os.utime(run / "lobby_after.png", (1798670429,) * 2)
    if issue == "symlink":
        (run / "lobby_after.png").rename(tmp_path / "image.png")
        (run / "lobby_after.png").symlink_to(tmp_path / "image.png")
    monkeypatch.setattr(daily, "OPS", tmp_path)
    monkeypatch.setattr(login, "ocr_pairs", lambda o, f: _award() if issue == "modal" else _offer())
    assert daily.rollover_farm(state, game, day, after) == (run if issue == "ok" else None)
