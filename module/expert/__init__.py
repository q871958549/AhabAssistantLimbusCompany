"""Rust 核心 `aalc_core` 的 Python 门面与知识库加载器。"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

from . import aalc_core as _compiled_core_type  # noqa: F401  # 仅作类型与路径提示，运行时按需导入

DEFAULT_KB_PATH = Path(__file__).resolve().parents[2] / "assets" / "knowledge" / "llc_knowledge.json"


def _load_native_core():
    try:
        return importlib.import_module("module.expert.aalc_core")
    except ImportError as exc:
        raise RuntimeError(
            "未加载到 Rust 原生扩展 `module.expert.aalc_core`，请先执行 `.venv/bin/python scripts/build_rust_core.py`"
        ) from exc


class ExpertEngine:
    """封装 15 牢宏观规划、映射战斗求解与离线回放的 Rust 推理入口。"""

    def __init__(self, kb_path: Path | None = None, kb_json: str | None = None) -> None:
        self.core = _load_native_core()
        if kb_json is not None:
            self.kb_json = kb_json
        else:
            resolved = kb_path or DEFAULT_KB_PATH
            self.kb_json = resolved.read_text(encoding="utf-8") if resolved.is_file() else ""

    @property
    def version(self) -> str:
        return str(self.core.version())

    def score_trial_choices(self, request: dict[str, Any]) -> dict[str, Any]:
        raw = self.core.score_trial_choices_json(json.dumps(request, ensure_ascii=False), self.kb_json)
        return json.loads(raw)

    def plan_shop(self, state: dict[str, Any]) -> dict[str, Any]:
        raw = self.core.plan_shop_json(json.dumps(state, ensure_ascii=False), self.kb_json)
        return json.loads(raw)

    def rank_theme_packs(self, request: dict[str, Any]) -> dict[str, Any]:
        raw = self.core.rank_theme_packs_json(json.dumps(request, ensure_ascii=False), self.kb_json)
        return json.loads(raw)

    def solve_battle_turn(
        self,
        state: dict[str, Any],
        playbook: dict[str, Any] | None = None,
        beam_width: int = 8,
    ) -> dict[str, Any]:
        pb_raw = json.dumps(playbook, ensure_ascii=False) if playbook is not None else None
        raw = self.core.solve_battle_turn_json(
            json.dumps(state, ensure_ascii=False),
            pb_raw,
            beam_width,
        )
        return json.loads(raw)

    def solve_post_p_board(self, request: dict[str, Any]) -> dict[str, Any]:
        raw = self.core.solve_post_p_board_json(json.dumps(request, ensure_ascii=False))
        return json.loads(raw)

    def parse_clash_label(self, text: str) -> str | None:
        return self.core.parse_clash_label(text)

    def detect_red_coin_ratio(self, rgb_bytes: bytes, width: int, height: int) -> float:
        return float(self.core.detect_red_coin_ratio(rgb_bytes, width, height))

    def run_replay_suite(self, suite: dict[str, Any]) -> dict[str, Any]:
        raw = self.core.run_replay_suite_json(json.dumps(suite, ensure_ascii=False), self.kb_json)
        return json.loads(raw)

    def analyze_rgb_rois(
        self,
        rgb_bytes: bytes,
        width: int,
        height: int,
        rois: list[dict[str, int]],
    ) -> list[dict[str, float]]:
        raw = self.core.analyze_rgb_rois_json(rgb_bytes, width, height, json.dumps(rois))
        return json.loads(raw)

    def parse_trial_effects(self, text: str) -> list[dict[str, Any]]:
        raw = self.core.parse_trial_effects_json(text)
        return json.loads(raw)

    def score_event_choices(self, request: dict[str, Any]) -> dict[str, Any]:
        raw = self.core.score_event_choices_json(json.dumps(request, ensure_ascii=False), self.kb_json)
        return json.loads(raw)

    def classify_sin_rois(
        self,
        rgb_bytes: bytes,
        width: int,
        height: int,
        rois: list[dict[str, int]],
    ) -> list[dict[str, Any]]:
        raw = self.core.classify_sin_rois_json(rgb_bytes, width, height, json.dumps(rois))
        return json.loads(raw)

    def parse_signed_int(self, text: str) -> int | None:
        return self.core.parse_signed_int(text)

    def parse_fraction_pair(self, text: str) -> tuple[int, int] | None:
        return self.core.parse_fraction_pair(text)

    def plan_mirror_route(self, request: dict[str, Any]) -> dict[str, Any]:
        raw = self.core.plan_mirror_route_json(json.dumps(request, ensure_ascii=False))
        return json.loads(raw)


__all__ = ["DEFAULT_KB_PATH", "ExpertEngine"]
