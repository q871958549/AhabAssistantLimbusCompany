"""集中战斗（Focused Encounter）ROI 视觉感知桥接模块。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from module.expert import ExpertEngine


@dataclass(frozen=True)
class BattleSlotGeometry:
    """以 2560x1440 为基准分辨率计算敌我槽位与 ROI 区域。"""

    win_height: int = 1440
    ally_x0: int = 430
    ally_dx: int = 235
    ally_portrait_y: int = 1060
    ally_skill_row0_y: int = 955
    ally_skill_row1_y: int = 865
    ally_defense_y: int = 1135
    ally_hp_y: int = 1175
    enemy_x0: int = 780
    enemy_dx: int = 240
    enemy_target_y: int = 420

    @property
    def scale(self) -> float:
        return self.win_height / 1440.0

    def ally_portrait_pos(self, slot_idx: int) -> tuple[int, int]:
        x = round((self.ally_x0 + slot_idx * self.ally_dx) * self.scale)
        y = round(self.ally_portrait_y * self.scale)
        return (x, y)

    def ally_skill_pos(self, slot_idx: int, slot_row: int = 0) -> tuple[int, int]:
        x = round((self.ally_x0 + slot_idx * self.ally_dx) * self.scale)
        base_y = self.ally_skill_row0_y if slot_row == 0 else self.ally_skill_row1_y
        return (x, round(base_y * self.scale))

    def ally_defense_pos(self, slot_idx: int) -> tuple[int, int]:
        x = round((self.ally_x0 + slot_idx * self.ally_dx) * self.scale)
        return (x, round(self.ally_defense_y * self.scale))

    def ally_hp_roi(self, slot_idx: int) -> dict[str, int]:
        cx, _ = self.ally_portrait_pos(slot_idx)
        return {
            "x": max(0, cx - round(70 * self.scale)),
            "y": round(self.ally_hp_y * self.scale),
            "w": max(1, round(140 * self.scale)),
            "h": max(1, round(18 * self.scale)),
        }

    def ally_skill_roi(self, slot_idx: int, slot_row: int = 0) -> dict[str, int]:
        cx, cy = self.ally_skill_pos(slot_idx, slot_row)
        return {
            "x": max(0, cx - round(42 * self.scale)),
            "y": max(0, cy - round(42 * self.scale)),
            "w": max(1, round(84 * self.scale)),
            "h": max(1, round(84 * self.scale)),
        }

    def sin_pool_roi(self, sin_index: int) -> dict[str, int]:
        x = round((2240 + (sin_index % 4) * 70) * self.scale)
        y = round((880 + (sin_index // 4) * 65) * self.scale)
        return {
            "x": max(0, x),
            "y": max(0, y),
            "w": max(1, round(56 * self.scale)),
            "h": max(1, round(44 * self.scale)),
        }

    def ally_speed_roi(self, slot_idx: int) -> tuple[int, int, int, int]:
        cx, _ = self.ally_portrait_pos(slot_idx)
        return (
            max(0, cx - round(35 * self.scale)),
            round(760 * self.scale),
            cx + round(35 * self.scale),
            round(820 * self.scale),
        )

    def ally_sp_roi(self, slot_idx: int) -> tuple[int, int, int, int]:
        cx, _ = self.ally_portrait_pos(slot_idx)
        return (
            max(0, cx + round(35 * self.scale)),
            round(1110 * self.scale),
            cx + round(95 * self.scale),
            round(1165 * self.scale),
        )

    def enemy_speed_roi(self, enemy_slot_idx: int) -> tuple[int, int, int, int]:
        cx, cy = self.enemy_target_pos(enemy_slot_idx)
        return (
            max(0, cx - round(35 * self.scale)),
            max(0, cy - round(165 * self.scale)),
            cx + round(35 * self.scale),
            max(0, cy - round(115 * self.scale)),
        )

    def enemy_target_pos(self, enemy_slot_idx: int) -> tuple[int, int]:
        x = round((self.enemy_x0 + enemy_slot_idx * self.enemy_dx) * self.scale)
        y = round(self.enemy_target_y * self.scale)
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


@dataclass
class BattleCalibrationProfile:
    """可持久化的实机坐标标定配置（按 2560x1440 基准分辨率记录）。"""

    ally_x0: int = 430
    ally_dx: int = 235
    ally_portrait_y: int = 1060
    ally_skill_row0_y: int = 955
    ally_skill_row1_y: int = 865
    ally_defense_y: int = 1135
    ally_hp_y: int = 1175
    enemy_x0: int = 780
    enemy_dx: int = 240
    enemy_target_y: int = 420
    ego_select_offsets: dict[str, tuple[int, int]] = field(default_factory=dict)

    def to_geometry(self, win_height: int = 1440) -> BattleSlotGeometry:
        return BattleSlotGeometry(
            win_height=win_height,
            ally_x0=self.ally_x0,
            ally_dx=self.ally_dx,
            ally_portrait_y=self.ally_portrait_y,
            ally_skill_row0_y=self.ally_skill_row0_y,
            ally_skill_row1_y=self.ally_skill_row1_y,
            ally_defense_y=self.ally_defense_y,
            ally_hp_y=self.ally_hp_y,
            enemy_x0=self.enemy_x0,
            enemy_dx=self.enemy_dx,
            enemy_target_y=self.enemy_target_y,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ally_x0": self.ally_x0,
            "ally_dx": self.ally_dx,
            "ally_portrait_y": self.ally_portrait_y,
            "ally_skill_row0_y": self.ally_skill_row0_y,
            "ally_skill_row1_y": self.ally_skill_row1_y,
            "ally_defense_y": self.ally_defense_y,
            "ally_hp_y": self.ally_hp_y,
            "enemy_x0": self.enemy_x0,
            "enemy_dx": self.enemy_dx,
            "enemy_target_y": self.enemy_target_y,
            "ego_select_offsets": {k: list(v) for k, v in self.ego_select_offsets.items()},
        }

    def to_json_file(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: Path | str) -> BattleCalibrationProfile:
        src = Path(path)
        if not src.is_file():
            return cls()
        data = json.loads(src.read_text(encoding="utf-8"))
        raw_offsets = data.get("ego_select_offsets") or {}
        parsed_offsets = {
            str(k): (int(v[0]), int(v[1]))
            for k, v in raw_offsets.items()
            if isinstance(v, (list, tuple)) and len(v) == 2
        }
        return cls(
            ally_x0=int(data.get("ally_x0", 430)),
            ally_dx=int(data.get("ally_dx", 235)),
            ally_portrait_y=int(data.get("ally_portrait_y", 1060)),
            ally_skill_row0_y=int(data.get("ally_skill_row0_y", 955)),
            ally_skill_row1_y=int(data.get("ally_skill_row1_y", 865)),
            ally_defense_y=int(data.get("ally_defense_y", 1135)),
            ally_hp_y=int(data.get("ally_hp_y", 1175)),
            enemy_x0=int(data.get("enemy_x0", 780)),
            enemy_dx=int(data.get("enemy_dx", 240)),
            enemy_target_y=int(data.get("enemy_target_y", 420)),
            ego_select_offsets=parsed_offsets,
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

    def classify_skill_sins(self, image: Any, rois: list[dict[str, int]]) -> list[str | None]:
        """批量识别技能槽背景对应的七罪色属性。"""
        if not rois:
            return []
        rgb_img = image.convert("RGB")
        width, height = rgb_img.size
        classes = self.engine.classify_sin_rois(rgb_img.tobytes(), width, height, rois)
        return [item.get("sin") for item in classes]

    def read_clash_preview(
        self,
        ocr_reader: Callable[[tuple[int, int, int, int]], str],
    ) -> str | None:
        """读取屏幕上方拼点预览判定文字并归一化为五档结果。"""
        raw_text = ocr_reader(self.geometry.clash_preview_roi())
        return self.engine.parse_clash_label(raw_text)


_SIN_ORDER = ("wrath", "lust", "sloth", "gluttony", "gloom", "pride", "envy")


class LiveBattleFrameExtractor:
    """无预设配置时直接从实机截图扫描槽位、血量、红币与技能罪色生成 `BattleState`。"""

    def __init__(
        self,
        engine: ExpertEngine,
        geometry: BattleSlotGeometry | None = None,
        max_allies: int = 6,
        max_enemies: int = 5,
    ) -> None:
        self.engine = engine
        self.geometry = geometry or BattleSlotGeometry()
        self.max_allies = max(1, int(max_allies))
        self.max_enemies = max(1, int(max_enemies))

    def detect_active_slots(
        self,
        image: Any,
    ) -> tuple[list[int], list[int], list[dict[str, float]], list[dict[str, float]]]:
        """单次批量 ROI 分析探测画面中出战的我方与敌方槽位。"""
        rgb_img = image.convert("RGB")
        width, height = rgb_img.size
        rgb_bytes = rgb_img.tobytes()

        rois = [self.geometry.ally_hp_roi(i) for i in range(self.max_allies)] + [
            self.geometry.enemy_coin_roi(i) for i in range(self.max_enemies)
        ]
        metrics = self.engine.analyze_rgb_rois(rgb_bytes, width, height, rois)
        ally_metrics = metrics[: self.max_allies]
        enemy_metrics = metrics[self.max_allies :]

        active_allies = [
            idx
            for idx, m in enumerate(ally_metrics)
            if float(m["green_hp_ratio"]) >= 0.04 or float(m["mean_luma"]) >= 45.0
        ]
        active_enemies = [
            idx
            for idx, m in enumerate(enemy_metrics)
            if float(m["red_coin_ratio"]) >= 0.05 or float(m["mean_luma"]) >= 35.0
        ]
        return active_allies, active_enemies, ally_metrics, enemy_metrics

    def is_focused_encounter(self, image: Any) -> bool:
        """判断是否处于至少存在 1 名我方与 1 个敌方目标槽位的集中战斗界面。"""
        active_allies, active_enemies, _, _ = self.detect_active_slots(image)
        return bool(active_allies and active_enemies)

    def extract_battle_state(
        self,
        image: Any,
        *,
        ocr_reader: Callable[[tuple[int, int, int, int]], str] | None = None,
        turn: int = 1,
        wave: int = 1,
        floor: int = 1,
        mode: str = "focused",
        priority_parts: list[str] | None = None,
        default_sinner_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """从单帧图像全自动提取敌我槽位、血线、红币与七罪色技能构造 `BattleState`。"""
        active_allies, active_enemies, ally_metrics, enemy_metrics = self.detect_active_slots(image)

        rgb_img = image.convert("RGB")
        width, height = rgb_img.size
        rgb_bytes = rgb_img.tobytes()

        skill_rois = [self.geometry.ally_skill_roi(slot_id, row) for slot_id in active_allies for row in (0, 1)]
        sin_classes = self.engine.classify_sin_rois(rgb_bytes, width, height, skill_rois) if skill_rois else []

        sin_pool: dict[str, int] = {}
        if ocr_reader is not None:
            for idx, sin_name in enumerate(_SIN_ORDER):
                roi_dict = self.geometry.sin_pool_roi(idx)
                crop_box = (roi_dict["x"], roi_dict["y"], roi_dict["x"] + roi_dict["w"], roi_dict["y"] + roi_dict["h"])
                parsed = self.engine.parse_signed_int(ocr_reader(crop_box))
                if parsed is not None and parsed > 0:
                    sin_pool[sin_name] = int(parsed)

        allies: list[dict[str, Any]] = []
        for idx, slot_id in enumerate(active_allies):
            m = ally_metrics[slot_id]
            hp_pct = max(0.05, min(1.0, round(float(m["green_hp_ratio"]), 3)))
            speed = 5
            sanity = 15
            if ocr_reader is not None:
                spd_val = self.engine.parse_signed_int(ocr_reader(self.geometry.ally_speed_roi(slot_id)))
                if spd_val is not None:
                    speed = max(1, min(20, int(spd_val)))
                sp_val = self.engine.parse_signed_int(ocr_reader(self.geometry.ally_sp_roi(slot_id)))
                if sp_val is not None:
                    sanity = max(-45, min(45, int(sp_val)))

            s0_cls = sin_classes[idx * 2] if idx * 2 < len(sin_classes) else {}
            s1_cls = sin_classes[idx * 2 + 1] if idx * 2 + 1 < len(sin_classes) else {}
            sin0 = str(s0_cls.get("sin") or "wrath")
            sin1 = str(s1_cls.get("sin") or "gloom")
            sinner_name = (
                default_sinner_names[slot_id]
                if default_sinner_names and slot_id < len(default_sinner_names)
                else f"Sinner_{slot_id}"
            )
            allies.append(
                {
                    "slot_id": slot_id,
                    "sinner_name": sinner_name,
                    "speed": speed,
                    "hp_pct": hp_pct,
                    "sanity": sanity,
                    "skills": [
                        {
                            "slot_row": 0,
                            "kind": "skill1",
                            "sin": sin0,
                            "clash_estimate": "neutral",
                            "expected_damage": 20.0,
                        },
                        {
                            "slot_row": 1,
                            "kind": "skill2",
                            "sin": sin1,
                            "clash_estimate": "favored",
                            "expected_damage": 30.0,
                        },
                    ],
                    "defense": {
                        "slot_row": 0,
                        "kind": "evade",
                        "sin": sin0,
                        "clash_estimate": "neutral",
                        "expected_damage": 0.0,
                    },
                    "egos": [],
                }
            )

        enemies: list[dict[str, Any]] = []
        for idx, slot_id in enumerate(active_enemies):
            m = enemy_metrics[slot_id]
            red_ratio = float(m["red_coin_ratio"])
            speed = 4
            if ocr_reader is not None:
                spd_val = self.engine.parse_signed_int(ocr_reader(self.geometry.enemy_speed_roi(slot_id)))
                if spd_val is not None:
                    speed = max(1, min(20, int(spd_val)))
            unbreakable = red_ratio >= 0.08
            target_ally = active_allies[idx % len(active_allies)] if active_allies else None
            enemies.append(
                {
                    "slot_id": slot_id,
                    "enemy_name": f"Enemy_{slot_id}",
                    "part_name": f"Slot_{slot_id}",
                    "speed": speed,
                    "incoming_damage": 32.0 if unbreakable else 22.0,
                    "coin_kind": "unbreakable" if unbreakable else "normal",
                    "unbreakable_coins": 2 if unbreakable else 0,
                    "target_ally_slot": target_ally,
                }
            )

        return {
            "turn": int(turn),
            "wave": int(wave),
            "floor": int(floor),
            "mode": mode,
            "sin_pool": sin_pool,
            "allies": allies,
            "enemies": enemies,
            "priority_parts": list(priority_parts or []),
        }


__all__ = [
    "BattleCalibrationProfile",
    "BattleFramePerceptor",
    "BattleSlotGeometry",
    "LiveBattleFrameExtractor",
]
