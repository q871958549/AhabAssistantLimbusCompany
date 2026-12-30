"""Never replay an offered weekly bonus when the receipt dialog has already disappeared."""

import pytest

from scripts.ops import mirror_reset_receipt as reset
from scripts.ops.mirror_recovery import RecoveryDenied


def offer():
    fields = [
        ("922", 2315, 228),
        ("探索结束奖励", 1279, 244),
        ("探索完成", 2215, 316),
        ("4层", 700, 842),
        ("[HARD]", 699, 888),
        ("6/6", 701, 940),
        ("星芒", 994, 873),
        ("86", 995, 940),
        ("3/3", 939, 507),
        ("0/1000", 1914, 526),
        ("领取", 1723, 1090),
        ("-18", 1935, 1090),
        ("转到列表", 1281, 1090),
    ]
    return [dict(text=s, cx=x, cy=y, score=0.99) for s, x, y in fields], (2560, 1440)


@pytest.mark.parametrize(
    "issue", ["ok", "cost", "weekly", "floor", "claim", "ambiguous", "delta", "old", "weak", "mode", "size", "over"]
)
def test_only_a_full_fourth_floor_weekly_offer(issue):
    items, size = offer()
    for old, key, new in [
        ("-18", "cost", "-5"),
        ("3/3", "weekly", "2/3"),
        ("6/6", "floor", "5/6"),
        ("领取", "claim", "确认"),
        ("86", "delta", ""),
        ("922", "old", "900"),
        ("[HARD]", "mode", "[EXTREME]"),
        ("86", "over", "300"),
    ]:
        if key == issue:
            next(x for x in items if x["text"] == old)["text"] = new
    if issue == "weak":
        items[1]["score"] = 0.7
    if issue == "ambiguous":
        items.append(items[2])
    if issue == "size":
        size = (1920, 1080)
    assert reset.offer_total((items, size), 922) == (1008 if issue == "ok" else None)


@pytest.mark.parametrize(
    "issue", ["ok", "existing", "not_daily", "balance", "fresh", "wrong", "not_finished", "abandon", "entry", "older"]
)
def test_weekly_credit_is_not_a_new_run(issue):
    saved = dict(
        mode="farm_hard",
        team=2,
        formation_number=2,
        max_floor=0,
        entry_starlight=None,
        modules_before=53,
        modules_after=None,
        starlight_after=None,
        battle_events=[],
        start_floor=0,
        outcome="exception:cannotOperateGameError",
        error_detail="无法核实奖励回执，保留当前画面",
    )
    previous = dict(
        outcome="timeout",
        mode="farm_hard",
        max_floor=4,
        team=1,
        modules_before=46,
        modules_after=46,
        battle_events=[dict(floor=4, stalled=False, exit_scene="reward_card")],
        entry_starlight=922,
    )
    if issue == "existing":
        saved["battle_events"].append({})
    if issue == "balance":
        saved["modules_after"] = 35
    if issue == "fresh":
        saved["entry_starlight"] = 922
    if issue == "wrong":
        saved["team"] = 1
    if issue == "not_finished":
        previous["battle_events"][-1]["stalled"] = True
    if issue == "abandon":
        saved["error_detail"] = "放弃"
    if issue == "entry":
        previous["max_floor"] = 5
    if issue == "older":
        previous["modules_after"] = 41
    assert reset.rollover(saved, previous, 52 if issue == "not_daily" else 53) is (issue == "ok")


@pytest.mark.parametrize("issue", ["ok", "bad_amount", "left_save", "new_owner", "weak", "one_click_only"])
def test_return_cannot_click_reward_or_read_a_single_balance(issue):
    actions = []
    receipts = iter([35, 34 if issue == "bad_amount" else 35])

    def before():
        if issue == "new_owner":
            raise RecoveryDenied("owner")

    def page():
        if issue == "weak":
            raise RecoveryDenied("missing arrow")
        return 1009 if issue == "left_save" else 1008

    def send(x, y):
        actions.append((x, y))
        return issue != "one_click_only"

    if issue == "ok":
        assert reset.back(1008, 35, before, page, send, lambda: next(receipts))
    else:
        with pytest.raises(RecoveryDenied):
            reset.back(1008, 35, before, page, send, lambda: next(receipts))
    assert actions == ([(190, 93)] if issue in ("ok", "bad_amount", "one_click_only") else [])
