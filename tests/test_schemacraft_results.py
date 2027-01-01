"""Schemacraft defeat and terminal receipts, isolated from ordinary fight rewards."""

from __future__ import annotations

import pytest
from PIL import Image

from module.navigation.schemacraft import Word, decide, identify, received
from module.perception.schemacraft import observe


def loss_words(left: str = "2") -> tuple[Word, ...]:
    return (
        Word("战斗报告", 217, 100, 1),
        Word("双方体力", 150, 410, 1),
        Word("战斗记录", 1356, 407, 1),
        Word("友方单位拼点胜利数20/59[34%]", 1510, 118, 0.98),
        Word("友方单位阵亡", 1424, 167, 1),
        Word("重试", 1763, 1318, 1),
        Word(f"(剩余{left}次）", 1936, 1318, 0.91),
        Word("确认", 2286, 1319, 1),
        Word("测试期间，图式构筑的运行流程与界面展示可能发生调整", 394, 1401, 0.99),
    )


@pytest.mark.parametrize("left", ["0", "3", "S", "", "无限"])
def test_never_guess_remaining_retries(left: str) -> None:
    assert not decide(identify(loss_words(left)))


def test_defeat_report_requires_red_failure_and_never_confirms_end(monkeypatch) -> None:
    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: loss_words())
    frame = Image.new("RGB", (2560, 1440))
    assert not decide(observe(frame, None))
    frame.paste((80, 15, 15), (800, 1090, 910, 1210))
    page = observe(frame, None)
    assert decide(page).kind == "retry_2" and decide(page).x == 1763
    assert not received("reward", page)
    for warning in ("取消", "购买", "放弃", "重新开始", "确认", "重试次数已耗尽"):
        assert identify(loss_words() + (Word(warning, 1280, 820, 1),)).page == "blocked"


def retry_prep(count=12):
    return tuple(
        Word(t, 1200, 110, 1)
        for t in ("开始战斗", "参战人数", "防御策略", "简报", "图式构筑", "中指", "剑契组", "双钩海盗团", "蜘蛛巢之刃")
    ) + (
        Word("Strat.", 1750, 1332, 1),
        Word(f"{count}/12", 1389, 110, 1),
    )


def test_rotation_only_after_defeat_and_never_in_regular_teams(monkeypatch) -> None:
    from module.navigation.schemacraft import Observation

    monkeypatch.setattr("module.perception.schemacraft.read_words", lambda *_: retry_prep())
    frame = Image.new("RGB", (2560, 1440))
    for i, code in enumerate("FFBFFFFBFFBB"):
        x, y = 593 + 273 * (i % 6), 500 + 397 * (i // 6)
        frame.paste((221, 169, 26) if code == "F" else (30, 174, 212), (x - 110, y - 20, x + 110, y + 20))
    page = observe(frame, None)
    assert page.detail == "FFBFFFFBFFBB"
    assert decide(page).kind == "strategy"
    drop = decide(page, rotate=True)
    assert drop.kind == "bench_4" and drop.x > 1500
    assert not received(drop.kind, page)
    changed = Observation("prep", retry_prep(11), "FFFF-FFBFFBB")
    assert received(drop.kind, changed)
    assert decide(changed, rotate=True).kind == "return_4"
    assert not decide(Observation("prep", retry_prep(11), ""), rotate=True)
    assert not decide(Observation("lobby", retry_prep(), page.detail), rotate=True)
    complete = Observation("prep", retry_prep(), "FFFFBFBFFBFB")
    assert decide(complete, rotate=True).kind == "strategy"
