"""集中战斗与折射轨道的实时感知→Rust求解→校验执行总控模块。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from module.config import cfg
from module.expert import ExpertEngine
from module.expert.actuator import FocusedBattleActuator
from module.expert.perception import (
    BattleCalibrationProfile,
    BattleFramePerceptor,
    BattleSlotGeometry,
    LiveBattleFrameExtractor,
)
from module.expert.recorder import GameplayRecorder
from module.logger import log


def load_playbook(path: Path | str | None) -> dict[str, Any] | None:
    """加载折射轨道/高层 Boss JSON 战术剧本；文件不存在时返回 None。"""
    if path is None:
        return None
    resolved = Path(path)
    if not resolved.is_file():
        return None
    return json.loads(resolved.read_text(encoding="utf-8"))


class FocusedBattleController:
    """串联单帧视觉感知、Rust Beam Search 求解与拖拽预览二次校验。"""

    def __init__(
        self,
        engine: ExpertEngine | None = None,
        geometry: BattleSlotGeometry | None = None,
        calibration_profile: BattleCalibrationProfile | None = None,
        win_height: int = 1440,
        playbook: dict[str, Any] | None = None,
        recorder: GameplayRecorder | None = None,
        beam_width: int = 8,
    ) -> None:
        self._engine = engine
        self._engine_failed = False
        self.calibration_profile = calibration_profile or BattleCalibrationProfile()
        self.geometry = geometry or self.calibration_profile.to_geometry(win_height=win_height)
        self.playbook = playbook
        self._recorder = recorder
        self.beam_width = max(1, min(32, int(beam_width)))

    def _get_engine(self) -> ExpertEngine | None:
        if self._engine is not None:
            return self._engine
        if self._engine_failed:
            return None
        try:
            self._engine = ExpertEngine()
            return self._engine
        except Exception as exc:
            self._engine_failed = True
            log.debug(f"Rust 战斗控制器不可用（回退旧逻辑）: {exc}")
            return None

    def _get_recorder(self) -> GameplayRecorder | None:
        if not bool(getattr(cfg, "experimental_record_keyframes", False)):
            return None
        if self._recorder is None:
            self._recorder = GameplayRecorder(enabled=True)
        return self._recorder

    def execute_turn(
        self,
        image: Any,
        ally_specs: list[dict[str, Any]],
        enemy_specs: list[dict[str, Any]],
        sin_pool: dict[str, int],
        driver: Any,
        *,
        turn: int = 1,
        wave: int = 1,
        floor: int = 1,
        mode: str = "focused",
        priority_parts: list[str] | None = None,
        ocr_reader: Callable[[tuple[int, int, int, int]], str] | None = None,
        submit: bool = True,
    ) -> dict[str, Any] | None:
        """执行单回合集中战斗决策与连线；禁用或异常时返回 None 交由 P+Enter 兜底。"""
        if not bool(getattr(cfg, "experimental_rust_expert", False)):
            return None
        engine = self._get_engine()
        if engine is None or not ally_specs or not enemy_specs:
            return None

        try:
            perceptor = BattleFramePerceptor(engine=engine, geometry=self.geometry)
            battle_state = perceptor.perceive_frame(
                image=image,
                ally_specs=ally_specs,
                enemy_specs=enemy_specs,
                sin_pool=sin_pool,
                turn=turn,
                wave=wave,
                floor=floor,
                mode=mode,
                priority_parts=priority_parts,
                ocr_reader=ocr_reader,
            )
            plan = engine.solve_battle_turn(
                battle_state,
                playbook=self.playbook,
                beam_width=self.beam_width,
            )
            return self._actuate_and_record(
                engine=engine,
                perceptor=perceptor,
                image=image,
                battle_state=battle_state,
                plan=plan,
                driver=driver,
                wave=wave,
                turn=turn,
                ocr_reader=ocr_reader,
                submit=submit,
            )
        except Exception as exc:
            log.debug(f"Rust 战斗回合执行失败（回退旧逻辑）: {exc}")
            return None

    def execute_live_frame(
        self,
        image: Any,
        driver: Any,
        *,
        ocr_reader: Callable[[tuple[int, int, int, int]], str] | None = None,
        turn: int = 1,
        wave: int = 1,
        floor: int = 1,
        mode: str = "focused",
        priority_parts: list[str] | None = None,
        submit: bool = True,
        max_allies: int = 6,
        max_enemies: int = 5,
    ) -> dict[str, Any] | None:
        """仅依赖游戏截图与可选 OCR 自动识别槽位并执行最优连线；非集中战或异常时返回 None。"""
        if not bool(getattr(cfg, "experimental_rust_expert", False)):
            return None
        engine = self._get_engine()
        if engine is None:
            return None

        try:
            perceptor = BattleFramePerceptor(engine=engine, geometry=self.geometry)
            extractor = LiveBattleFrameExtractor(
                engine=engine,
                geometry=self.geometry,
                max_allies=max_allies,
                max_enemies=max_enemies,
            )
            battle_state = extractor.extract_battle_state(
                image,
                ocr_reader=ocr_reader,
                turn=turn,
                wave=wave,
                floor=floor,
                mode=mode,
                priority_parts=priority_parts,
            )
            if not battle_state.get("allies") or not battle_state.get("enemies"):
                return None

            plan = engine.solve_battle_turn(
                battle_state,
                playbook=self.playbook,
                beam_width=self.beam_width,
            )
            return self._actuate_and_record(
                engine=engine,
                perceptor=perceptor,
                image=image,
                battle_state=battle_state,
                plan=plan,
                driver=driver,
                wave=wave,
                turn=turn,
                ocr_reader=ocr_reader,
                submit=submit,
            )
        except Exception as exc:
            log.debug(f"Rust 实机截帧战斗执行失败（回退旧逻辑）: {exc}")
            return None

    def _actuate_and_record(
        self,
        *,
        engine: ExpertEngine,
        perceptor: BattleFramePerceptor,
        image: Any,
        battle_state: dict[str, Any],
        plan: dict[str, Any],
        driver: Any,
        wave: int,
        turn: int,
        ocr_reader: Callable[[tuple[int, int, int, int]], str] | None,
        submit: bool,
    ) -> dict[str, Any] | None:
        if not plan.get("assignments"):
            return None

        def verify_assignment(assignment: dict[str, Any]) -> bool:
            if ocr_reader is None:
                return True
            clash_label = perceptor.read_clash_preview(ocr_reader)
            if clash_label == "hopeless" and str(assignment.get("action")) not in ("evade", "guard", "counter"):
                return False
            return True

        actuator = FocusedBattleActuator(
            driver=driver,
            geometry=self.geometry,
            verify_clash_fn=verify_assignment if ocr_reader is not None else None,
            ego_select_offsets=self.calibration_profile.ego_select_offsets,
        )
        summary = actuator.execute_turn_plan(plan, submit=submit)

        recorder = self._get_recorder()
        if recorder is not None:
            recorder.record(
                stage=f"battle_w{wave}_t{turn}",
                metadata={
                    "battle_state": battle_state,
                    "plan": plan,
                    "submitted": summary.submitted,
                    "steps": [
                        {
                            "ally_slot_id": step.ally_slot_id,
                            "action": step.action,
                            "target_enemy_slot": step.target_enemy_slot,
                            "ego_name": step.ego_name,
                            "verified": step.verified,
                            "retries": step.retries,
                        }
                        for step in summary.executed_steps
                    ],
                },
                screenshot=image,
            )

        return {
            "battle_state": battle_state,
            "plan": plan,
            "summary": summary,
        }


__all__ = ["FocusedBattleController", "load_playbook"]
