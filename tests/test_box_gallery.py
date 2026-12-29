"""Optional local gallery. Inputs are anonymised crops or full frames copied to a private test fixture."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import pytest

from module.perception.box_reader import Reader, calibrate


def test_box_history(tmp_path: Path) -> None:
    root = os.environ.get("AALC_BOX_TEST_GALLERY")
    if not root:
        pytest.skip("No private replay gallery provided")
    from rapidocr import RapidOCR

    gallery = Path(root)
    golden = json.loads((gallery / "expected.json").read_text())

    def load(name: str):
        return cv2.imread(str(gallery / name))

    calibrate(tmp_path, *(load(name) for name in golden["reference"]))
    ocr = RapidOCR(
        params={
            "Global.log_level": "error",
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            "Det.limit_side_len": 512,
        }
    )
    reader = Reader(tmp_path, golden["names"], ocr)
    for filename, page in golden["pages"].items():
        assert reader.page(load(filename)) == page
    for filename, expected in golden["detail"].items():
        img = load(filename)
        assert reader.page(img) == "identity_detail"
        row = reader.detail(img)
        assert row and [row.item_id, row.level, row.uptie] == expected
    baseline = load(golden["sinners"][4]["identity_frame"])
    for role, entry in enumerate(golden["sinners"], start=1):
        img = load(entry["identity_frame"])
        assert reader.page(img) == "identity_list"
        assert reader.slots(img, role) == entry["count"]
        assert reader.selected_first(img)
        assert reader.team_matches(baseline, img)
        changed = img.copy()
        h, w = changed.shape[:2]
        changed[int(h * 0.41) : int(h * 0.46), int(w * 0.035) : int(w * 0.07)] = 0
        assert not reader.team_matches(img, changed)
        image = load(entry["ego_frame"])
        assert reader.page(image) == "ego_list"
        n = reader.slots(image, role, True)
        assert n == len(entry["egos"])
        assert [[r.item_id, r.uptie] if r else None for r in reader.egos(image, role, n)] == entry["egos"]
