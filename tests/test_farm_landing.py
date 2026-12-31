"""Never infer defeat from the clock attached to a legitimate occupied node."""

from copy import deepcopy

import pytest

from scripts.ops import run_mirror_cycle as runner


def test_map_time_does_not_mean_defeat():
    info = dict(occupied={"occupied_floor": 2}, retry_remaining=1718.26, attempt=2, mode="farm_hard", floor=2)
    assert runner._same_fight_budget(info, {}) == 1718.26
    assert runner._same_fight_budget(None, None) is None


def test_unfinished_board_can_only_follow_one_verified_entry():
    from scripts.ops import farm_landing as board

    b = dict(scene="start", floor=2, progress_seq=1, history_len=1)
    row = {
        "floor": 2,
        "packs": [],
        "routes": [{"direction": "current", "path": ["normal_battle"], "map_alive": 12, "enter_clicked": True}],
        "shops": [],
    }
    assert board.opened(b, [row])
    for edit in (dict(progress_seq=2), dict(scene="battle"), dict(history_len=3), dict(floor=3)):
        assert not board.opened(dict(b, **edit), [row])
    assert not board.opened(b, [row, row])
    assert not board.opened(b, [dict(row, shops=[{}])])
    changed = deepcopy(row)
    changed["routes"][0]["enter_clicked"] = False
    assert not board.opened(b, [changed])


@pytest.mark.parametrize(
    "issue", ["ok", "duplicate", "short", "popup", "shifted", "low", "changed", "missing", "wrong", "extra"]
)
def test_deployment_requires_all_twelve_slots(issue):
    from scripts.ops import farm_landing as board

    labels = [
        ("待命人员编队5/5", 1293, 254),
        ("重置选择", 2330, 959),
        ("参战人数", 2206, 1046),
        ("12/12", 2351, 1048),
        ("开始战斗", 2292, 1177),
    ]
    badges = [
        ("SELECTED" if i in (0, 1, 2, 3, 5, 7, 8) else "BACKUP", 594 + (i % 6) * 264, 501 + (i // 6) * 397)
        for i in range(12)
    ]
    rows = [dict(text=label, cx=x, cy=y, score=0.99) for label, x, y in labels + badges]
    if issue == "short":
        rows[3]["text"] = "7/12"
    if issue == "popup":
        rows.append(dict(text="确认", cx=500, cy=500, score=1))
    if issue == "duplicate":
        rows.append(rows[5])
    if issue == "shifted":
        rows[-1]["cy"] += 100
    if issue == "low":
        rows[-1]["score"] = 0.5
    if issue == "changed":
        rows[5]["text"] = "BACKUP"
    if issue == "missing":
        rows.pop()
    if issue == "wrong":
        rows[0]["text"] = "待命人员编队4/5"
    if issue == "extra":
        rows.append(dict(text="开始战斗", cx=500, cy=500, score=0.99))
    assert board.matches(rows) is (issue == "ok")
