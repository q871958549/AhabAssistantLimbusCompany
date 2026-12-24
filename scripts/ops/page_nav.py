"""Live adapter for `module.navigation` (defaults to read-only --dry-run)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from module.navigation import NavResult, NavStep, classify_page, next_return_step, normalize, return_to_lobby
from scripts.ops import managed_display


def classify_texts(texts: Sequence[str]) -> str:
    """Thin helper returning the canonical page name for raw OCR strings."""
    return classify_page(texts).name


def _box_center(box: Any) -> tuple[int, int]:
    pts = list(box)
    cx = int(round(sum(float(p[0]) for p in pts) / len(pts)))
    cy = int(round(sum(float(p[1]) for p in pts) / len(pts)))
    return cx, cy


def _in_region(x: int, y: int, region: tuple[float, float, float, float], width: int, height: int) -> bool:
    x0, y0, x1, y1 = region
    return (x0 * width <= x <= x1 * width) and (y0 * height <= y <= y1 * height)


def _observe(auto: Any, ocr: Any) -> tuple[list[tuple[str, int, int]], int, int]:
    import numpy as np

    img = None
    for _ in range(4):
        img = auto.take_screenshot(gray=False)
        if img is not None:
            break
        time.sleep(0.6)
    if img is None:
        raise RuntimeError("take_screenshot returned None")
    rgb = img.convert("RGB")
    width, height = rgb.size
    res = ocr.run(np.array(rgb))
    txts = [] if getattr(res, "txts", None) is None else list(res.txts)
    boxes = [] if getattr(res, "boxes", None) is None else list(res.boxes)
    items: list[tuple[str, int, int]] = []
    for idx, txt in enumerate(txts):
        s = str(txt).strip()
        if not s:
            continue
        cx, cy = _box_center(boxes[idx]) if idx < len(boxes) and boxes[idx] is not None else (0, 0)
        items.append((s, cx, cy))
    return items, width, height


def _act(auto: Any, step: NavStep, items: list[tuple[str, int, int]], width: int, height: int) -> bool:
    if step.kind == "click_text":
        needle = normalize(step.target)
        for txt, cx, cy in items:
            if needle in normalize(txt) and _in_region(cx, cy, step.region, width, height):
                auto.mouse_click(cx, cy)
                time.sleep(1.5)
                return True
        return False

    if step.kind == "click_template":
        pos = auto.find_element(step.target, take_screenshot=True)
        if not pos or len(pos) < 2:
            return False
        px, py = int(pos[0]), int(pos[1])
        if not _in_region(px, py, step.region, width, height):
            return False
        auto.mouse_click(px, py)
        time.sleep(1.5)
        return True

    return False


def run_return_to_lobby(display: str | None = None, *, max_steps: int = 6) -> NavResult:
    """Run guarded page-graph navigation back to `lobby` on the managed display."""
    target_display = display or managed_display.required()
    os.environ.setdefault("DISPLAY", target_display)
    os.environ.setdefault("AALC_ISOLATED_DISPLAY", target_display)

    from module.automation import auto
    from module.ocr.ocr import OCR

    auto.prepare_input()
    ocr = OCR()
    last_size = [2560, 1440]

    def observe_fn() -> list[tuple[str, int, int]]:
        obs, w, h = _observe(auto, ocr)
        last_size[0], last_size[1] = w, h
        return obs

    def act_fn(step: NavStep, items: list[tuple[str, int, int]]) -> bool:
        return _act(auto, step, items, last_size[0], last_size[1])

    return return_to_lobby(observe_fn, act_fn, max_steps=max_steps)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safe page-graph recognizer and lobby return tool.")
    parser.add_argument("--display", default=None, help="Target X display (default: managed_display.required()).")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Observe and print planned step without clicking (default).")
    mode.add_argument("--execute", action="store_true", help="Execute return-to-lobby clicks.")
    args = parser.parse_args(argv)

    display = args.display or managed_display.required()
    os.environ.setdefault("DISPLAY", display)
    os.environ.setdefault("AALC_ISOLATED_DISPLAY", display)

    if not args.execute:
        from module.automation import auto
        from module.ocr.ocr import OCR

        auto.prepare_input()
        ocr = OCR()
        items, _, _ = _observe(auto, ocr)
        match = classify_page([t for t, _, _ in items])
        step = next_return_step(match.name)
        payload = {
            "mode": "dry-run",
            "display": display,
            "page": match.name,
            "matched": list(match.matched),
            "step": asdict(step) if step is not None else None,
        }
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        return 0

    result = run_return_to_lobby(display)
    payload = {
        "mode": "execute",
        "display": display,
        "ok": result.ok,
        "path": result.path,
        "reason": result.reason,
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
