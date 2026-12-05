"""高难战斗/镜牢关键帧录制器，用于离线训练与回放回归验证。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class RecordedFrame:
    """单帧录制元信息。"""

    frame_index: int
    stage: str
    image_path: Path | None
    meta_path: Path


class GameplayRecorder:
    """将战斗、苦难、商店关键画面与结构化上下文落盘到 `recordings/`。"""

    def __init__(
        self,
        root_dir: Path | str = Path("recordings"),
        session_name: str | None = None,
        enabled: bool = True,
        max_frames: int = 500,
    ) -> None:
        self.enabled = enabled
        self.max_frames = max(1, int(max_frames))
        self.root_dir = Path(root_dir)
        self.session_name = session_name or datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self.session_dir = self.root_dir / self.session_name
        self._counter = 0

    def record(
        self,
        stage: str,
        metadata: dict[str, Any],
        screenshot: Any = None,
    ) -> RecordedFrame | None:
        """录制单个决策帧；关闭状态直接零开销返回 None。"""
        if not self.enabled:
            return None

        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._enforce_cap()

        self._counter += 1
        safe_stage = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in stage) or "frame"
        stem = f"{self._counter:05d}_{safe_stage}"

        image_path: Path | None = None
        if screenshot is not None and hasattr(screenshot, "save"):
            image_path = self.session_dir / f"{stem}.png"
            screenshot.save(image_path)

        payload = {
            "frame_index": self._counter,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "stage": stage,
            "image_file": image_path.name if image_path else None,
            "metadata": metadata,
        }
        meta_path = self.session_dir / f"{stem}.json"
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return RecordedFrame(
            frame_index=self._counter,
            stage=stage,
            image_path=image_path,
            meta_path=meta_path,
        )

    def _enforce_cap(self) -> None:
        meta_files = sorted(self.session_dir.glob("*.json"))
        overflow = len(meta_files) - self.max_frames + 1
        for old_meta in meta_files[: max(0, overflow)]:
            old_img = old_meta.with_suffix(".png")
            old_meta.unlink(missing_ok=True)
            old_img.unlink(missing_ok=True)
