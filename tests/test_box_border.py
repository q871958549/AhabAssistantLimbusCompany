"""Synthetic list patches only. No screenshot or roster data in the repository."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from module.perception.box_border import BorderReader, calibrate_borders


def example(rank, shift=0):
    image = np.zeros((1440, 2560, 3), np.uint8)
    corner = image[424:588, 373 + shift : 495 + shift]
    color = (120, 200, 245)
    if rank == 1:
        cv2.polylines(corner, [np.int32([(14, 30), (14, 124), (26, 136), (92, 136)])], False, color, 3)
    if rank == 2:
        for y in range(34, 141, 14):
            cv2.ellipse(corner, (int(10 + (y - 32) ** 2 * 0.0039), y), (6, 10), -25, 0, 360, color, 2)
    if rank == 3:
        cv2.line(corner, (14, 12), (14, 141), color, 4)
        cv2.line(corner, (10, 66), (69, 141), color, 5)
    if rank == 4:
        for y in range(30, 137, 14):
            cv2.circle(corner, (23, y), 8, color, 3)
        for x in range(24, 101, 13):
            cv2.circle(corner, (x, 134), 9, color, 3)
    return image


def test_calibrated_borders_require_positive_evidence(tmp_path: Path):
    assert BorderReader.load(tmp_path) is None
    with pytest.raises(ValueError):
        calibrate_borders(tmp_path, [(4, example(4), 0)])
    calibrate_borders(tmp_path, [(i, example(i), 0) for i in range(1, 5)])
    reader = BorderReader.load(tmp_path)
    for i in range(1, 5):
        assert reader.rank(example(i, 2), 0) == i
    assert reader.rank(example(0), 0) is None
    assert reader.rank(example(4), 1) is None
    assert reader.rank(example(4), 18) is None
    assert reader.rank(example(4)[:720], 0) is None
    (tmp_path / "borders.npz").write_bytes(b"invalid")
    assert BorderReader.load(tmp_path) is None


def test_ambiguous_borders_fail_closed(tmp_path: Path):
    calibrate_borders(tmp_path, [(i, example(max(i, 2)), 0) for i in range(1, 5)])
    assert BorderReader.load(tmp_path).rank(example(2), 0) is None


def test_card_needs_rank_and_level_and_weekly_reads_the_name(tmp_path):
    from module.box_sync import Reading
    from module.perception.box_reader import Reader

    calibrate_borders(tmp_path, [(i, example(i), 0) for i in range(1, 5)])
    reader = object.__new__(Reader)
    reader.borders = BorderReader.load(tmp_path)
    reader.names = {"10906": "Zwei协会 南部5科 罗佳"}
    words = iter(["Lv.08", "Zwei协会", "南部5科", "Lv.08"])
    reader.read = lambda *args, **kwargs: next(words)
    assert reader.list_card(example(2), 0, 9, None) == Reading("10906", 8, 2)
    assert reader.list_card(example(3), 0, 9, "10906") == Reading("10906", 8, 3)
    assert reader.list_card(example(0), 0, 9, "10906") is None
    reader.read = lambda *args, **kwargs: ""
    assert reader.list_card(example(1), 0, 9, "10906") is None
