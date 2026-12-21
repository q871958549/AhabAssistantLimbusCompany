import pytest
from PIL import Image

from scripts.ops import inspect_screen as scan


@pytest.mark.parametrize("issue", ["ok", "enemy", "unknown", "fraction", "weak", "extra", "turn", "conflict"])
def test_wave_crop_requires_agreement_with_live_header(monkeypatch, issue):
    frame = Image.new("RGB", (2560, 1440))
    def token(text, x, y):
        return dict(text=text, cx=x, cy=y, score=.99)
    header = [token("WAVE", 58, 75), token("TURN", 58, 144), token("2", 143, 145)]
    crop = [token("WAVE", 31, 32), token("1/1", 113, 32)]
    if issue == "enemy":
        header[0]["text"] = "ENEMY"
    if issue == "unknown":
        crop.clear()
    if issue == "fraction":
        crop[1]["text"] = "3/2"
    if issue == "weak":
        crop[1]["score"] = .89
    if issue == "extra":
        crop.append(token("1/2", 90, 44))
    if issue == "turn":
        header[2]["text"] = "?"
    if issue == "conflict":
        header.append(token("1/3", 130, 72))
    monkeypatch.setattr(scan, "_run_ocr_on_image", lambda *a, **kw: crop)
    assert scan._battle_wave(frame, header) == ("WAVE 1/1" if issue == "ok" else None)
