"""A visible gift after an exhausted encounter is never a battle retry."""

from copy import deepcopy

import pytest

from scripts.ops import pearl_reward as pearl


def _screen():
    labels = [
        ("1194", 2066, 93),
        ("674", 2258, 94),
        ("正在探索第", 233, 209),
        ("异常地震带", 158, 269),
        ("获得E.G.O饰品！", 1266, 368),
        ("使用暴食技能或突刺技能造成伤害时，对目标施", 1474, 527),
        ("加2层防御等级降低。", 1264, 578),
        ("黏性淤浆", 821, 894),
        ("确认", 1293, 1068),
    ]
    return dict(
        source="live_display",
        display=":2",
        display_alive=True,
        scene="unknown",
        danger_flags=[],
        image_size=[2560, 1440],
        processes=dict(limbus=[{"pid": 123}], ops_runners=[]),
        ocr_items=[dict(text=text, cx=x, cy=y, score=0.96) for text, x, y in labels],
    )


@pytest.mark.parametrize(
    "change",
    [
        "ok",
        "missing",
        "battle",
        "wrong",
        "paid",
        "other",
        "moved",
        "stars",
        "duplicate",
        "warning",
        "runner",
        "dialog",
        "ambiguous",
        "other_pack",
        "save",
        "cropped",
    ],
)
def test_only_accept_verified_sticky_slurry(change):
    s = _screen()
    rows = s["ocr_items"]
    if change == "missing":
        rows.pop()
    if change == "battle":
        s["scene"] = "battle"
    if change == "wrong":
        s["display"] = ":0"
    if change == "paid":
        rows.append(dict(text="消耗", cx=700, cy=544, score=0.98))
    if change == "other":
        rows[-2]["text"] = "血雾"
    if change == "moved":
        rows[-1]["cx"] = 1440
    if change == "stars":
        rows[0]["text"] = "1193"
    if change == "duplicate":
        rows.append(deepcopy(rows[-1]))
    if change == "warning":
        s["danger_flags"] = ["unknown"]
    if change == "runner":
        s["processes"]["ops_runners"] = [{}]
    if change == "dialog":
        rows.append(dict(text="放弃", cx=950, cy=477, score=0.9))
    if change == "ambiguous":
        rows[1]["score"] = 0.42
    if change == "other_pack":
        rows[3]["text"] = "情感压迫"
    if change == "save":
        s["source"] = "file"
    if change == "cropped":
        s["image_size"] = [1920, 1080]
    assert pearl.panel(s, ":2", 1194) == ((1293, 1068, 674) if change == "ok" else None)


@pytest.mark.parametrize("fault", ["ok", "owner", "stale", "input", "claim", "changed", "repeated", "min"])
def test_gift_only_no_replay(monkeypatch, tmp_path, fault):
    from types import SimpleNamespace

    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair as rr

    presses = []
    initial = _screen()
    last = _screen()
    if fault == "changed":
        last["ocr_items"][1]["text"] = "700"
    frames = iter(
        [_screen(), last, _screen() if fault == "repeated" else dict(_screen(), scene="mirror_map", ocr_items=[])]
    )
    info = dict(repair=dict(stars=1194), attempt=2, modules_before=19 if fault == "min" else 39, last_progress_at=100)
    monkeypatch.setattr(rc, "inspect_screen", lambda **kw: (next(frames), 0))
    monkeypatch.setattr(rr, "_owned", lambda *a: fault != "owner")
    monkeypatch.setattr(rr, "_reserve", lambda *a: rr._require(fault != "claim"))
    monkeypatch.setattr(pearl.mirror_input_guard, "idle", lambda d: fault != "input")
    auto = SimpleNamespace(
        check_stop=lambda: None,
        sleep=lambda t: None,
        mouse_click_settled=lambda *args, **kw: presses.append(args) or fault != "stale",
    )

    def act():
        return pearl.land(tmp_path, tmp_path, info, initial, ":2", 20, auto)

    if fault == "ok":
        assert act() == (True, 39)
        assert info["reward_only_landing"] and info["resumed_scene"] == "mirror_map" and info["attempt"] == 2
    else:
        with pytest.raises(rc.RecoveryDenied):
            act()
    assert presses == ([(1293, 1068)] if fault in ("ok", "stale", "repeated") else [])


def _second():
    s = _screen()
    s["ocr_items"][6]["cx"] = 1474
    s["scene"] = "battle"
    for row, text in zip(
        s["ocr_items"][5:8],
        ("带有震颤强度的敌方单位阵亡时，下回合随机", "对1名敌方单位（若是异想体，则改为随机部位）造", "生物剧毒药瓶"),
    ):
        row["text"] = text
    return s


def test_second_requires_different_gift_and_two_new_lines():
    assert pearl.panel(_screen(), ":2", 1194, second=True) is None
    assert pearl.panel(_second(), ":2", 1194) is None
    assert pearl.panel(_second(), ":2", 1194, second=True) == (1293, 1068, 674)
    s = _second()
    s["ocr_items"][5]["text"] = _screen()["ocr_items"][5]["text"]
    assert pearl.panel(s, ":2", 1194, second=True) is None


@pytest.mark.parametrize("rejoin", [True, False])
def test_never_repeat_first_when_two_gifts_arrive(tmp_path, monkeypatch, rejoin):
    from types import SimpleNamespace

    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair as rr

    presses = []
    first = _second() if rejoin else _screen()
    info = dict(repair=dict(stars=1194), modules_before=39, attempt=2, last_progress_at=100)
    if rejoin:
        info["repair"].update(prior_gift="interrupted", funds=674)
    frames = iter(
        [first, first]
        + ([] if rejoin else [_second(), _second()])
        + [dict(_screen(), scene="mirror_map", ocr_items=[])]
    )
    monkeypatch.setattr(rc, "inspect_screen", lambda **kw: (next(frames), 0))
    monkeypatch.setattr(rr, "_owned", lambda *a: True)
    monkeypatch.setattr(rr, "_reserve", lambda *a: None)
    monkeypatch.setattr(pearl.mirror_input_guard, "idle", lambda d: True)
    auto = SimpleNamespace(
        check_stop=lambda: None,
        sleep=lambda t: None,
        mouse_click_settled=lambda *args, **kw: presses.append(args) or True,
    )
    assert pearl.land(tmp_path, tmp_path, info, first, ":2", 20, auto) == (True, 39)
    assert info["second_gift"] is True and len(presses) == (1 if rejoin else 2)
