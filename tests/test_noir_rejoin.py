"""A fresh client can show the saved door. Never replay the old turn here."""

import pytest

from scripts.ops import mirror_endurance, mirror_recovery, noir_rejoin, noir_tiger


def page():
    return [
        dict(text=text, cx=x, cy=y, score=0.97)
        for text, x, y in [
            ("正在探索第14层", 294, 210),
            ("插翅虎", 129, 269),
            ("461", 2096, 94),
            ("896", 2254, 93),
            ("插翅虎", 1746, 609),
            ("通关奖励", 1499, 1015),
            ("进入", 2310, 1084),
        ]
    ]


def test_only_verified_door():
    proof = dict(stars=461, coins=896, modules=38)
    assert noir_rejoin.panel(page(), proof)
    for i in range(len(page())):
        items = page()
        items[i]["score"] = 0.5
        assert not noir_rejoin.panel(items, proof)
    for key in ("coins", "stars"):
        assert not noir_rejoin.panel(page(), dict(proof, **{key: 42}))
    for label in ("进入", "是否", "取消", "放弃", "重试", "终止探索", "购买", "确认", "CONNECTING"):
        assert not noir_rejoin.panel(page() + [dict(text=label, cx=1280, cy=420, score=1)], proof)


def test_saved_buttons_are_distinct_from_fresh_entry():
    items = [
        dict(text=text, cx=x, cy=y, score=0.99)
        for text, x, y in [
            ("西西弗之镜第14层", 2215, 316),
            ("插翅虎", 2104, 402),
            ("1278", 2312, 230),
            ("探索状态", 1874, 314),
            ("进入", 2217, 990),
        ]
    ]
    assert noir_rejoin.saved_page(items, 1278, False)
    assert not noir_rejoin.saved_page(items, 1279, False)
    assert not noir_rejoin.saved_page(items, 1278, True)
    items[0]["text"] = "探索前"
    assert not noir_rejoin.saved_page(items, 1278, False)


def test_no_extra_spend_guesses_or_time(monkeypatch):
    monkeypatch.setattr(noir_tiger, "remaining", lambda s: 733.78)
    saved = dict(team=3, mode="endless_15f", modules_before=35, entry_starlight=1278)
    info = dict(
        saved,
        tiger_reload=dict(game=50, modules=38),
        floor=14,
        preset="full_3",
        attempt=1,
        resumed_scene="mirror_map",
        confirmed_pack="插翅虎",
        last_wave_turn=[1, 1, 10],
        interrupted_at=33,
    )
    assert mirror_endurance.carried_budget(info, saved) == 733.78
    for change in (
        dict(tiger_pair=True),
        dict(modules_before=31),
        dict(attempt=2),
        dict(resumed_scene="battle"),
        dict(confirmed_pack="精灵童话"),
        dict(verified_hud=["WAVE 1/1", 10]),
        dict(tiger_reload=dict(game=32, modules=38)),
        dict(tiger_reload=dict(game=50, modules=34)),
    ):
        with pytest.raises(mirror_recovery.RecoveryDenied):
            mirror_endurance.carried_budget(dict(info, **change), saved)


def test_current_boss_event_bound_to_new_route():
    from types import SimpleNamespace as NS

    route = dict(direction="current", path=["boss"], map_alive=12, enter_clicked=True, rejoined_pack="插翅虎")
    row = dict(floor=14, packs=[], shops=[], routes=[route])
    adv = NS(confirmed_pack=(14, "插翅虎"), decision_ledger=NS(floors={14: row}))
    mirror = NS(expert_advisor=adv, floor=14, endless_mode=True, hard_mode=True)
    first = mirror_endurance.active_boss_node(mirror)
    assert first[:2] == adv.confirmed_pack and first[2] is route
    for key in route:
        row["routes"] = [{k: v for k, v in route.items() if k != key}]
        assert mirror_endurance.active_boss_node(mirror) is None
    row["routes"] = [route, route]
    assert mirror_endurance.active_boss_node(mirror) is None
    row["routes"] = [route]
    adv.confirmed_pack = (14, "永劫的锁")
    assert mirror_endurance.active_boss_node(mirror) is None


def test_relogged_gate_denies_missing_or_duplicated_captures(tmp_path):
    import os

    for n, key in enumerate(noir_rejoin.FILES, 1):
        path = tmp_path / (key + ".png")
        path.write_bytes(bytes([n]))
        os.utime(path, (n, n))
    assert len(noir_rejoin._signature(tmp_path, 0)) == 8
    with pytest.raises(mirror_recovery.RecoveryDenied):
        noir_rejoin._signature(tmp_path, 1)
    path.write_bytes(bytes([1]))
    with pytest.raises(mirror_recovery.RecoveryDenied):
        noir_rejoin._signature(tmp_path, 0)
    path.unlink()
    with pytest.raises(mirror_recovery.RecoveryDenied):
        noir_rejoin._signature(tmp_path, 0)
