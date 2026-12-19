"""The isolated game's OCR budget must not change calibration or other platforms."""
from __future__ import annotations

import logging

import pytest


@pytest.mark.parametrize("platform,display,cpus,limit", [
    ("linux", ":2", 20, 8), ("linux", ":3", 20, 8), ("linux", ":9", 20, 8),
    ("linux", ":1", 20, None), ("linux", ":3.0", 20, None), ("linux", ":2", 8, None), ("linux", ":2", None, None),
    ("linux", None, 20, None), ("linux", ":0", 20, None), ("win32", ":2", 20, None),
])
def test_only_large_isolated_sessions_bound_worker_threads(platform, display, cpus, limit):
    from module.ocr.ocr import _isolated_options

    opts = _isolated_options(platform, display, cpus)
    assert opts == ({f"EngineConfig.onnxruntime.{name}_op_num_threads": limit
                     for name in ("intra", "inter")} if limit else {})


def test_isolated_options_reach_the_session_without_changing_the_ocr_model(monkeypatch, tmp_path):
    import importlib

    mod = importlib.import_module("module.ocr.ocr")
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(mod, "RapidOCR", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(mod.sys, "platform", "linux")
    monkeypatch.setattr(mod.os, "cpu_count", lambda: 20)
    # Bypass the application singleton without replacing the real shared engine.
    def build():
        mod.OCR.__init__(object.__new__(mod.OCR), logging.getLogger("test-ocr"))
        return calls[-1]

    monkeypatch.delenv("AALC_ISOLATED_DISPLAY", raising=False)
    original = build()
    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    isolated = build()
    assert isolated["config_path"] == original["config_path"]
    assert isolated["params"] == {**original["params"], **mod._isolated_options("linux", ":2", 20)}
    assert "Global.max_side_len" not in isolated["params"]
