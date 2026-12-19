"""Watchdog evidence must come from the actual game, even with two gamescopes."""
import sys

import pytest

from scripts.ops import inspect_screen


@pytest.mark.parametrize("selected,expected", [([], ":3"), (["--display", ":2"], None)])
def test_live_cli_follows_isolated_display(monkeypatch, selected, expected):
    called = []
    monkeypatch.setattr(sys, "argv", ["inspect_screen.py", "--json", *selected])
    monkeypatch.setattr(inspect_screen, "_managed_probe_display", lambda: ":3")
    monkeypatch.setattr(inspect_screen, "inspect_screen", lambda **kw: (called.append(kw["display"]) or {}, 0))
    assert inspect_screen.main() == (0 if expected else 75)
    assert called == ([expected] if expected else [])


def test_no_managed_game_never_falls_back_to_other_display(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["inspect_screen.py", "--json"])
    monkeypatch.setattr(inspect_screen, "_managed_probe_display", lambda: None)
    monkeypatch.setattr(inspect_screen, "inspect_screen", lambda **kw: pytest.fail("unexpected capture"))
    assert inspect_screen.main() == 75
