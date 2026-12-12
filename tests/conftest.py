"""Shared setup for replaying recorded 2560 × 1440 frames."""

import pytest


@pytest.fixture
def golden_1440p(monkeypatch):
    from module.config import cfg

    monkeypatch.setattr(cfg, "set_win_size", 1440)
