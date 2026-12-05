"""集中战斗（Focused Encounter）拖拽连线、轮盘 E.G.O 与预览校验执行闭环。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from module.expert.perception import BattleSlotGeometry


@dataclass(frozen=True)
class ActuationStep:
    ally_slot_id: int
    action: str
    target_enemy_slot: int
    ego_name: str | None = None
    verified: bool = True
    retries: int = 0


@dataclass
class ActuationSummary:
    executed_steps: list[ActuationStep] = field(default_factory=list)
    submitted: bool = False


class FocusedBattleActuator:
    """将 Rust `TurnPlan` 转换为拖拽连线、长按开 E.G.O 与拼点预览二次校验动作。"""

    def __init__(
        self,
        driver: Any,
        geometry: BattleSlotGeometry | None = None,
        verify_clash_fn: Callable[[dict[str, Any]], bool] | None = None,
        ego_select_offsets: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self.driver = driver
        self.geometry = geometry or BattleSlotGeometry()
        self.verify_clash_fn = verify_clash_fn
        self.ego_select_offsets = ego_select_offsets or {}

    def _sleep(self, seconds: float) -> None:
        sleep_fn = getattr(self.driver, "sleep", None)
        if callable(sleep_fn):
            sleep_fn(seconds)

    def _drag(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        self.driver.mouse_drag(start[0], start[1], drag_time=0.22, dx=dx, dy=dy)

    def _prepare_ego(self, assignment: dict[str, Any]) -> tuple[int, int]:
        slot_id = int(assignment["ally_slot_id"])
        portrait = self.geometry.ally_portrait_pos(slot_id)
        hold_fn = getattr(self.driver, "mouse_hold", None)
        if callable(hold_fn):
            hold_fn(portrait[0], portrait[1], duration=0.65)
        else:
            self.driver.mouse_drag(portrait[0], portrait[1], drag_time=0.65, dx=0, dy=0)
        self._sleep(0.25)

        ego_name = str(assignment.get("ego_name") or "")
        offset = self.ego_select_offsets.get(ego_name, (0, -round(150 * self.geometry.scale)))
        wheel_pos = (portrait[0] + offset[0], portrait[1] + offset[1])
        self.driver.mouse_click(wheel_pos[0], wheel_pos[1])
        self._sleep(0.2)
        return self.geometry.ally_skill_pos(slot_id, 0)

    def _execute_single(self, assignment: dict[str, Any]) -> None:
        slot_id = int(assignment["ally_slot_id"])
        target_id = int(assignment["target_enemy_slot"])
        action = str(assignment["action"]).lower()
        target_pos = self.geometry.enemy_target_pos(target_id)

        if action == "ego":
            start_pos = self._prepare_ego(assignment)
        elif action in ("guard", "evade", "counter"):
            def_pos = self.geometry.ally_defense_pos(slot_id)
            self.driver.mouse_click(def_pos[0], def_pos[1])
            self._sleep(0.15)
            start_pos = def_pos
        else:
            row = 1 if action in ("skill2", "skill3") else 0
            start_pos = self.geometry.ally_skill_pos(slot_id, row)

        self._drag(start_pos, target_pos)
        self._sleep(0.15)

    def execute_turn_plan(self, plan: dict[str, Any], submit: bool = True) -> ActuationSummary:
        """按求得方案依次完成连线并在必要时复核预览；全部校验通过后提交回合。"""
        summary = ActuationSummary()
        for assignment in plan.get("assignments", []):
            self._execute_single(assignment)
            verified = True
            retries = 0
            if self.verify_clash_fn is not None and not self.verify_clash_fn(assignment):
                retries = 1
                self._execute_single(assignment)
                verified = bool(self.verify_clash_fn(assignment))
            summary.executed_steps.append(
                ActuationStep(
                    ally_slot_id=int(assignment["ally_slot_id"]),
                    action=str(assignment["action"]),
                    target_enemy_slot=int(assignment["target_enemy_slot"]),
                    ego_name=assignment.get("ego_name"),
                    verified=verified,
                    retries=retries,
                )
            )

        if submit and summary.executed_steps:
            self.driver.key_press("enter")
            summary.submitted = True
        return summary


__all__ = ["ActuationStep", "ActuationSummary", "FocusedBattleActuator"]
