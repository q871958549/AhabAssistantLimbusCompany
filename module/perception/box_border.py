"""Uptie ornaments in the lower left of owned identity cards (2560 × 1440)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

_CROP = (slice(12, 151), slice(9, 103))


def _ornament(rank: int) -> np.ndarray:
    # Restrict each comparison to the drawing. Gold brightness also depends
    # on rarity, selection and the frame of the glow animation.
    y, x = np.mgrid[:164, :122]
    if rank == 1:  # straight lower edge with a clipped corner
        region = ((x < 26) & (y > 52) & (y < 143)) | ((y >= 122) & (y < 146) & (x < 86))
    elif rank == 2:  # curved diagonal chain through the corner
        region = (np.abs(x - 6 - (y - 32) ** 2 * 0.0039) < 15) & (y < 150)
    else:  # branching strokes (III) or interlaced braid (IV)
        region = (x < 41) | (y > 97)
    return region[_CROP].astype(np.uint8)


def _corner(frame: np.ndarray, index: int) -> np.ndarray:
    x, y = 373 + 275 * (index % 6), 424 + 384 * (index // 6)
    patch = cv2.cvtColor(frame[y : y + 164, x : x + 122], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.GaussianBlur(patch, (3, 3), 0.8) - cv2.GaussianBlur(patch, (0, 0), 4)


def calibrate_borders(folder: Path, samples: Iterable[tuple[int, np.ndarray, int]]) -> None:
    """Build a private set of masked references from independently labelled list slots."""
    rows: dict[int, list[np.ndarray]] = {i: [] for i in range(1, 5)}
    for rank, frame, slot in samples:
        if rank not in rows or frame.shape != (1440, 2560, 3) or not 0 <= slot < 18:
            raise ValueError("无效的边框样本")
        tpl = _corner(frame, slot)[_CROP] * _ornament(rank)
        if tpl.std() < 1:
            raise ValueError("边框样本缺少纹理")
        rows[rank].append(tpl)
    if not all(rows.values()):
        raise ValueError("边框样本未覆盖一至四阶")
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "borders.part"
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **{str(rank): np.stack(group) for rank, group in rows.items()})
    temp.replace(folder / "borders.npz")


class BorderReader:
    def __init__(self, groups: dict[int, np.ndarray]):
        self.groups = [(rank, _ornament(rank), templates) for rank, templates in groups.items()]

    @classmethod
    def load(cls, folder: Path) -> BorderReader | None:
        try:
            with np.load(folder / "borders.npz", allow_pickle=False) as data:
                groups = {i: data[str(i)] for i in range(1, 5)}
            for group in groups.values():
                if (
                    group.ndim != 3
                    or not len(group)
                    or group.shape[1:] != (139, 94)
                    or group.dtype != np.float32
                    or not np.isfinite(group).all()
                ):
                    return None
            return cls(groups)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            return None

    def rank(self, frame: np.ndarray, index: int) -> int | None:
        if frame.shape != (1440, 2560, 3) or not 0 <= index < 18:
            return None
        patch = _corner(frame, index)
        if patch.std() < 1:
            return None
        scores = []
        for rank, mask, group in self.groups:
            best = 0.0
            for template in group:
                match = cv2.matchTemplate(patch, template, cv2.TM_CCORR_NORMED, mask=mask)
                match[~np.isfinite(match)] = 0
                best = max(best, cv2.minMaxLoc(match)[1])
            scores.append((best, rank))
        (score, rank), (runner_up, _) = sorted(scores, reverse=True)[:2]
        return rank if score >= 0.78 and score - runner_up >= 0.12 else None
