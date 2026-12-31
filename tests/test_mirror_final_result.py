"""Late F15 exit is evidence for normal settlement, never a receipt by itself."""

from types import SimpleNamespace as NS

import pytest

from scripts.ops import mirror_final_result as final


def result():
    return [
        dict(text=t, cx=x, cy=y, score=0.98)
        for t, x, y in (
            ("探索完成", 472, 257),
            ("最终探索区域", 473, 669),
            ("总进度", 474, 974),
            ("15层[EXTREME]", 470, 843),
            ("100%", 470, 1076),
            ("领取奖励", 2299, 1198),
            ("初始星芒消耗", 1945, 354),
            ("-930", 1946, 439),
            ("星芒奖励", 2175, 358),
            ("-513", 2177, 659),
        )
    ]


@pytest.mark.parametrize(
    "fault", ["ok", "low", "fourteen", "modal", "missing", "offer", "paid", "duplicated", "challenge"]
)
def test_full_clear_only(fault):
    items = result()
    if fault == "low":
        items[4]["text"] = "98%"
    if fault == "fourteen":
        items[3]["text"] = "14层[EXTREME]"
    if fault == "modal":
        items.append(dict(items[0], text="确认"))
    if fault == "missing":
        items[5]["score"] = 0.5
    if fault == "offer":
        items.append(dict(items[0], text="探索结束奖励"))
    if fault == "paid":
        items.append(dict(items[0], text="获得奖励"))
    if fault == "duplicated":
        items.append(dict(items[5]))
    if fault == "challenge":
        items[7]["text"] = "-30"
    assert final.full(items) is (fault == "ok")


@pytest.mark.parametrize(
    "fault", ["ok", "partial", "earlier", "live", "expired", "settling", "active", "defeat", "new"]
)
def test_last_wave_return_never_adds_attempts_or_erases_expiry(fault, monkeypatch):
    budget = NS(advances=14, last_marker=(3, 3, 25), exit_scene=None, expired=False, defeat_confirmed=False)
    mirror = NS(endless_mode=True, hard_mode=True, floor=15, _last_battle_stalled=True)
    if fault == "earlier":
        mirror.floor = 14
    if fault == "partial":
        budget.last_marker = (2, 3, 15)
    if fault == "live":
        mirror._last_battle_stalled = False
    if fault == "expired":
        budget.expired = True
    if fault == "defeat":
        budget.defeat_confirmed = True
    if fault == "new":
        budget.advances = 0
    monkeypatch.setattr(final, "live_clear", lambda: fault != "active")
    final.check_exit(mirror, budget, blocked=fault == "settling")
    assert budget.exit_scene == ("mirror_result" if fault == "ok" else None)
    assert budget.expired == (fault == "expired")


def test_fails_closed_without_captured_receipts(tmp_path):
    summary = dict(outcome="stuck_repeated_battle", max_floor=15, mode="endless_15f")
    assert final.reconcile(tmp_path, summary, 1) is summary


@pytest.mark.parametrize(
    "fault", ["ok", "amount", "floor", "offer", "price", "cancel", "modules", "ambiguous", "overlay", "total"]
)
def test_claim_and_balance_must_agree(monkeypatch, tmp_path, fault):
    from scripts.ops import mirror_credit

    def fields(*rows):
        return [dict(text=t, cx=x, cy=y, score=0.98) for t, x, y in rows]

    pages = {
        "clear": result(),
        "price": fields(
            ("探索完成", 472, 257),
            ("探索结束奖励", 1280, 244),
            ("星芒", 995, 875),
            ("返回玻璃窗", 1280, 1090),
            ("-5", 1938, 1090),
            ("领取", 1723, 1090),
            ("-513", 995, 940),
        ),
        "won": fields(
            ("探索完成", 472, 257),
            ("获得奖励", 1280, 502),
            ("确认", 1310, 944),
            ("15层[EXTREME]", 471, 843),
            ("100%", 470, 1075),
            ("-513", 2177, 659),
            ("=765", 2025, 975),
        ),
        "lobby": fields(("33", 922, 1282), ("驾驶席", 1963, 1311), ("玻璃窗", 1140, 1300)),
    }

    def ocr(path):
        key = path.stem[:-1]
        page = [dict(i) for i in pages[key]]
        if path.stem == "price2":
            if fault == "offer":
                page[-1]["text"] = "-512"
            if fault == "price":
                page[-3]["text"] = "-9"
            if fault == "cancel":
                page[5]["text"] = "取消"
        if path.stem == "won1":
            if fault == "amount":
                page[-2]["text"] = "-512"
            if fault == "floor":
                page[3]["text"] = "14层[EXTREME]"
            if fault == "total":
                page[-1]["text"] = "=766"
            if fault == "overlay":
                page += fields(("购买", 400, 200))
        if path.stem == "lobby2":
            if fault == "modules":
                page[0]["text"] = "32"
            if fault == "ambiguous":
                page += [page[0]]
        return page, (2560, 1440)

    monkeypatch.setattr(mirror_credit, "_ocr", ocr)
    assert final._amounts(tmp_path, (fault,), 1278) == ((765, 33) if fault == "ok" else None)
