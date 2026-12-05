"""集中战斗（Focused Encounter）ROI 视觉感知桥接模块。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from module.expert import ExpertEngine


@dataclass(frozen=True)
class BattleSlotGeometry:
    """以 2560x1440 为基准分辨率计算敌我槽位与 ROI 区域。"""

    win_height: int = 1440

    @property
    def scale(self) -> float:
        return self.win_height / 1440.0

    def ally_portrait_pos(self, slot_idx: int) -> tuple[int, int]:
        x = round((430 + slot_idx * 235) * self.scale)
        y = round(1060 * self.scale)
        return (x, y)

    def ally_skill_pos(self, slot_idx: int, slot_row: int = 0) -> tuple[int, int]:
        x = round((430 + slot_idx * 235) * self.scale)
        base_y = 955 if slot_row == 0 else 865
        return (x, round(base_y * self.scale))

    def ally_defense_pos(self, slot_idx: int) -> tuple[int, int]:
        x = round((430 + slot_idx * 235) * self.scale)
        return (x, round(1135 * self.scale))

    def ally_hp_roi(self, slot_idx: int) -> dict[str, int]:
        cx, _ = self.ally_portrait_pos(slot_idx)
        return {
            "x": max(0, cx - round(70 * self.scale)),
            "y": round(1175 * self.scale),
            "w": max(1, round(140 * self.scale)),
            "h": max(1, round(18 * self.scale)),
        }

    def enemy_target_pos(self, enemy_slot_idx: int) -> tuple[int, int]:
        x = round((780 + enemy_slot_idx * 240) * self.scale)
        y = round(420 * self.scale)
        return (x, y)

    def enemy_coin_roi(self, enemy_slot_idx: int) -> dict[str, int]:
        cx, cy = self.enemy_target_pos(enemy_slot_idx)
        return {
            "x": max(0, cx - round(85 * self.scale)),
            "y": max(0, cy - round(110 * self.scale)),
            "w": max(1, round(170 * self.scale)),
            "h": max(1, round(50 * self.scale)),
        }

    def clash_preview_roi(self) -> tuple[int, int, int, int]:
        return (
            round(980 * self.scale),
            round(160 * self.scale),
            round(1580 * self.scale),
            round(290 * self.scale),
        )


class BattleFramePerceptor:
    """将单帧图像通过 Rust `analyze_rgb_rois` 批处理并生成 `BattleState`。"""

    def __init__(
        self,
        engine: ExpertEngine,
        geometry: BattleSlotGeometry | None = None,
    ) -> None:
        self.engine = engine
        self.geometry = geometry or BattleSlotGeometry()

    def perceive_frame(
        self,
        image: Any,
        ally_specs: list[dict[str, Any]],
        enemy_specs: list[dict[str, Any]],
        sin_pool: dict[str, int],
        turn: int = 1,
        wave: int = 1,
        floor: int = 1,
        mode: str = "focused",
        priority_parts: list[str] | None = None,
        ocr_reader: Callable[[tuple[int, int, int, int]], str] | None = None,
    ) -> dict[str, Any]:
        """提取敌我关键视觉指标并构造供 Rust 求解器使用的 `BattleState`。"""
        rgb_img = image.convert("RGB")
        width, height = rgb_img.size
        rgb_bytes = rgb_img.tobytes()

        rois: list[dict[str, int]] = []
        for idx, ally in enumerate(ally_specs):
            rois.append(ally.get("hp_roi") or self.geometry.ally_hp_roi(int(ally.get("slot_id", idx))))
        for idx, enemy in enumerate(enemy_specs):
            rois.append(enemy.get("coin_roi") or self.geometry.enemy_coin_roi(int(enemy.get("slot_id", idx))))

        metrics = self.engine.analyze_rgb_rois(rgb_bytes, width, height, rois) if rois else []
        ally_metrics = metrics[: len(ally_specs)]
        enemy_metrics = metrics[len(ally_specs) :]

        allies: list[dict[str, Any]] = []
        for idx, spec in enumerate(ally_specs):
            ally = dict(spec)
            ally.pop("hp_roi", None)
            if idx < len(ally_metrics) and "hp_pct" not in ally:
                # HP 条像素绿占比归一化到 [0.05, 1.0]
                raw_green = float(ally_metrics[idx]["green_hp_ratio"])
                ally["hp_pct"] = max(0.05, min(1.0, round(raw_green, 3)))
            if ocr_reader is not None:
                for skill in ally.get("skills", []):
                    clash_roi = skill.get("clash_roi")
                    if clash_roi and not skill.get("clash_estimate"):
                        parsed = self.engine.parse_clash_label(ocr_reader(clash_roi))
                        if parsed:
                            skill["clash_estimate"] = parsed
            allies.append(ally)

        enemies: list[dict[str, Any]] = []
        for idx, spec in enumerate(enemy_specs):
            enemy = dict(spec)
            enemy.pop("coin_roi", None)
            if idx < len(enemy_metrics):
                red_ratio = float(enemy_metrics[idx]["red_coin_ratio"])
                if red_ratio >= 0.08:
                    enemy["coin_kind"] = "unbreakable"
                    enemy["unbreakable_coins"] = max(1, int(enemy.get("unbreakable_coins") or 1))
            enemies.append(enemy)

        return {
            "turn": int(turn),
            "wave": int(wave),
            "floor": int(floor),
            "mode": mode,
            "sin_pool": dict(sin_pool),
            "allies": allies,
            "enemies": enemies,
            "priority_parts": list(priority_parts or []),
        }


__all__ = ["BattleFramePerceptor", "BattleSlotGeometry"]
