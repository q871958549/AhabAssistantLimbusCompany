"""Watchdog evidence must come from the actual game, even with two gamescopes."""
import logging
import sys
from threading import Thread
from types import SimpleNamespace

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


@pytest.mark.parametrize("case", ["wave", "ocr_error", "live", "missing", "live_error", "normal", "nested"])
def test_quiet_capture_does_not_silence_the_rest_of_a_resumed_battle(monkeypatch, case):
    from PIL import Image

    from module import game_and_screen, logger, ocr
    from module.automation.screenshot import ScreenShot

    records = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    log, rapid = (logging.Logger(name, logging.INFO) for name in ("controller", "recognition"))
    for channel in (log, rapid):
        channel.addHandler(Collect())
    monkeypatch.setattr(logger, "log", log)
    monkeypatch.setattr(inspect_screen, "logging", SimpleNamespace(
        getLogger=lambda name: rapid, ERROR=logging.ERROR, WARNING=logging.WARNING,
    ))
    monkeypatch.setenv("AALC_ISOLATED_DISPLAY", ":2")
    image = Image.new("RGB", (2560, 1440))

    def during_probe():
        log.info("probe")
        rapid.info("recognizer")
        log.error("visible error")
        worker = Thread(target=log.info, args=("other battle",))
        worker.start()
        worker.join()
        if case.endswith("_error"):
            raise RuntimeError("interrupted")

    def read(_):
        during_probe()
        return None

    def init():
        if case == "nested":
            inspect_screen._run_ocr_on_image(image)
            log.info("outer probe")
        else:
            during_probe()
        return case != "missing"

    monkeypatch.setattr(game_and_screen, "screen", SimpleNamespace(init_handle=init))
    monkeypatch.setattr(ScreenShot, "take_screenshot", lambda **kw: image)
    monkeypatch.setattr(ocr, "ocr", SimpleNamespace(run=read))
    items = [dict(text=t, cx=x, cy=y, score=.99)
             for t, x, y in (("WAVE", 55, 73), ("TURN", 57, 147), ("2", 142, 146))]
    if case == "wave":
        assert inspect_screen._battle_wave(image, items) is None
    elif case == "ocr_error":
        with pytest.raises(RuntimeError, match="interrupted"):
            inspect_screen._run_ocr_on_image(image)
    elif case == "live_error":
        with pytest.raises(RuntimeError, match="interrupted"):
            inspect_screen._capture_live_image(":2")
    elif case == "normal":
        assert inspect_screen._run_ocr_on_image(image, quiet=False) == []
    else:
        result, error = inspect_screen._capture_live_image(":2")
        assert (result, error) == ((None, "window_handle_not_found") if case == "missing" else (image, None))
    log.info("turn after probe")
    rapid.info("later recognition")
    assert log.level == rapid.level == logging.INFO
    assert log.filters == rapid.filters == []
    assert records == (["probe"] if case == "normal" else []) + [
        "visible error", "other battle", "turn after probe", "later recognition",
    ]
