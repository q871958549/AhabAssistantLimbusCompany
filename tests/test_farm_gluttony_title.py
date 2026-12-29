"""Retain the observed title so each farm pack gets its own history."""

from types import SimpleNamespace

import pytest

from module.expert.self_audit import SelfAuditWatchdog
from tasks.mirror import select_theme_pack as packs


@pytest.mark.parametrize("band", [False, True])
@pytest.mark.parametrize("title,penalty", [("漫溢的暴食", 12.0), ("暴食重临", 24.0)])
def test_two_different_gluttony_cards_do_not_share_wipe_costs(monkeypatch, band, title, penalty):
    calls = []
    lines = ["ARNING", "WARNING", "ING", title, "IING"]

    def capture(*args, **kwargs):
        calls.append("card")
        return ["WARNING"] if band else lines

    def retry(*args, lines_out=None, **kwargs):
        calls.append("title")
        if lines_out is not None:
            lines_out.extend(lines)
        return packs.TextMatchResult(value=-3, text="暴食", position=[185, 92])

    monkeypatch.setattr(packs.auto, "find_text_element", capture)
    monkeypatch.setattr(packs.auto, "find_language_text", retry)
    name, weight = packs._read_zh_farm_pack((1800, 449), (1520, 369, 1880, 969), {"暴食": -3}, -5, True)
    assert (name, weight) == (title, -3)
    memory = SimpleNamespace(memory={"pack_danger_overrides": {"漫溢的暴食": 12, "暴食重临": 24}})
    assert SelfAuditWatchdog.extra_pack_danger(memory, name) == penalty
    assert calls == (["card", "title"] if band else ["card"])


@pytest.mark.parametrize(
    "lines,weights,keep,expected",
    [
        (["漫溢的暴食"], {"暴食": -3}, False, ("暴食", -3)),
        (["关于暴食"], {"暴食": -3}, True, ("暴食", -3)),
        (["暴食", "漫溢的暴食"], {"暴食": -3}, True, ("暴食", -3)),
        (["漫溢的暴食", "暴食重临"], {"暴食": -3}, True, ("暴食", -3)),
        (["暴食重临复刻"], {"暴食": -3}, True, ("暴食", -3)),
        (["暴食重临"], {"暴食重临": 8, "暴食": -3}, True, ("暴食重临", 8)),
        (["漫溢的暴食"], {"暴食": 4}, True, ("暴食", 4)),
        (["漫溢的暴食"], {"漫溢": -6, "暴食": -3}, True, ("漫溢", -6)),
    ],
)
def test_partial_ambiguous_and_user_preferences_stay_unchanged(monkeypatch, lines, weights, keep, expected):
    monkeypatch.setattr(packs.auto, "find_text_element", lambda *a, **kw: lines)
    monkeypatch.setattr(packs.auto, "find_language_text", lambda *a, **kw: pytest.fail("duplicate read"))
    assert packs._read_zh_farm_pack((1800, 449), (1520, 369, 1880, 969), weights, -5, keep) == expected
