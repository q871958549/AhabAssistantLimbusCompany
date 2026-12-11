#!/usr/bin/env python3
"""Golden Replay Factory CLI.

Normalizes an input image (PNG/JPG) to a standardized high-quality JPEG fixture,
runs ScreenState classification, and outputs structured JSON metadata with a
ready-to-paste pytest assertion snippet.

Usage:
    python scripts/ops/capture_golden_frame.py <input_image> --name <slug> [--out-dir tests/fixtures/golden] [--quality 92]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2

from module.expert.screen_state import classify_mirror_screen

REPO_ROOT = Path(__file__).resolve().parents[2]


def capture_golden_frame(
    input_path: Path | str,
    slug: str,
    *,
    out_dir: Path | str = "tests/fixtures/golden",
    quality: int = 92,
) -> dict:
    """Normalize input image to standardized JPEG golden fixture and run classification."""
    in_file = Path(input_path).resolve()
    if not in_file.is_file():
        raise FileNotFoundError(f"Input image not found: {in_file}")

    target_dir = Path(out_dir)
    if not target_dir.is_absolute():
        target_dir = REPO_ROOT / target_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    dest_jpg = target_dir / f"{slug}.jpg"

    bgr = cv2.imread(str(in_file))
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Failed to decode image from {in_file}")

    # Write normalized JPEG
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), max(1, min(100, int(quality)))]
    success = cv2.imwrite(str(dest_jpg), bgr, encode_params)
    if not success:
        raise IOError(f"Failed to write JPEG golden frame to {dest_jpg}")

    # Reload saved JPEG to ensure classification runs on the exact fixture
    fixture_bgr = cv2.imread(str(dest_jpg))
    if fixture_bgr is None:
        fixture_bgr = bgr

    state = classify_mirror_screen(fixture_bgr)
    filesize = os.path.getsize(dest_jpg)

    result = {
        "output_path": str(dest_jpg),
        "slug": slug,
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
        "filesize_bytes": filesize,
        "quality": int(quality),
        "state": state.to_dict(),
    }
    return result


def generate_pytest_snippet(slug: str, result: dict) -> str:
    """Generate a clean, copy-pasteable pytest assertion snippet."""
    state = result.get("state", {})
    scene = state.get("scene", "unknown")
    cards = state.get("cards", [])
    sel = state.get("selected_count")
    req = state.get("required_count")
    confirm_pos = state.get("confirm_pos")

    lines = [
        f"def test_golden_{slug}() -> None:",
        f'    """Verify {slug} classifies cleanly as {scene}."""',
        f'    fixture_path = GOLDEN_DIR / "{slug}.jpg"',
        "    assert fixture_path.is_file()",
        "    bgr = cv2.imread(str(fixture_path))",
        "    assert bgr is not None",
        "    state = classify_mirror_screen(bgr)",
        f'    assert state.scene == "{scene}"',
    ]

    if cards:
        lines.append(f"    assert len(state.cards) == {len(cards)}")
    if sel is not None and req is not None:
        lines.append(f"    assert state.selected_count == {sel}")
        lines.append(f"    assert state.required_count == {req}")
    if confirm_pos:
        lines.append(f"    assert state.confirm_pos == {tuple(confirm_pos)}")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture and classify golden fixture frames.")
    parser.add_argument("input_image", help="Path to input screenshot or anomaly image")
    parser.add_argument("--name", required=True, help="Slug identifier for fixture output (e.g. f9_boss_trial)")
    parser.add_argument(
        "--out-dir",
        default="tests/fixtures/golden",
        help="Destination directory for golden fixtures (default: tests/fixtures/golden)",
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=92,
        help="JPEG output quality 1-100 (default: 92)",
    )

    args = parser.parse_args()

    try:
        res = capture_golden_frame(
            args.input_image,
            args.name,
            out_dir=args.out_dir,
            quality=args.quality,
        )
    except Exception as exc:
        sys.stderr.write(f"Error capturing golden frame: {exc}\n")
        return 1

    # Output JSON summary
    sys.stdout.write(json.dumps(res, ensure_ascii=False, indent=2) + "\n")

    # Output Pytest assertion snippet
    snippet = generate_pytest_snippet(args.name, res)
    sys.stdout.write("\n# --- READY-TO-PASTE PYTEST ASSERTION SNIPPET ---\n")
    sys.stdout.write(snippet + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
