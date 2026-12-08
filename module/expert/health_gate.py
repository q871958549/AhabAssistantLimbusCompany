"""镜牢每层健康体检与在线不变量门禁模块。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class FloorHealthReport:
    """单层运行健康检查摘要。"""

    floor: int
    status: str  # "healthy" | "warning" | "halt"
    violations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FloorHealthGate:
    """实时监控单层商店/星芒/战斗/感知健康指标，异常时触发告警或暂停。"""

    def __init__(self, *, use_starlight: bool = False) -> None:
        self.use_starlight = bool(use_starlight)
        self.current_floor: int = 1
        self.starlight_baseline: int | None = None
        self.starlight_latest: int | None = None
        self.consecutive_cost_failures: int = 0
        self.shop_cost_ocr_failures: int = 0
        self.consecutive_blind_alive_checks: int = 0
        self.unmitigated_bad_clashes: int = 0
        self.ego_overrides: int = 0
        self.battles_count: int = 0
        self.casualties: int = 0
        self.battle_timeouts: int = 0
        self.consecutive_battle_stalls: int = 0
        self.ui_noop_streak: int = 0
        self.action_failures: int = 0
        self.violations: list[str] = []

    def reset_floor(self, floor: int, starlight: int | None = None) -> None:
        """进入新楼层前重置当层健康计数，并记录星芒基线。"""
        self.current_floor = max(1, int(floor or 1))
        self.consecutive_cost_failures = 0
        self.shop_cost_ocr_failures = 0
        self.consecutive_blind_alive_checks = 0
        self.unmitigated_bad_clashes = 0
        self.ego_overrides = 0
        self.battles_count = 0
        self.casualties = 0
        self.battle_timeouts = 0
        self.consecutive_battle_stalls = 0
        self.ui_noop_streak = 0
        self.action_failures = 0
        self.violations = []
        if starlight is not None:
            self.starlight_baseline = int(starlight)
            self.starlight_latest = int(starlight)

    def record_shop_cost_read(self, cost: int | None) -> str | None:
        """校验商店经费 OCR；连续 2 次读取失败触发告警。"""
        if cost is not None and int(cost) >= 0:
            self.consecutive_cost_failures = 0
            return None
        self.shop_cost_ocr_failures += 1
        self.consecutive_cost_failures += 1
        if self.consecutive_cost_failures >= 2:
            msg = f"商店经费 OCR 连续失败 {self.consecutive_cost_failures} 次"
            if msg not in self.violations:
                self.violations.append(msg)
            return msg
        return None

    def record_starlight(self, value: int) -> str | None:
        """校验星芒余额：禁用星芒消耗时若星芒减少，立刻标记阻断级越界。"""
        val = int(value)
        self.starlight_latest = val
        if self.starlight_baseline is None:
            self.starlight_baseline = val
            return None
        if not self.use_starlight and val < self.starlight_baseline:
            msg = f"禁用星芒消耗状态下星芒异常减少: {self.starlight_baseline} -> {val}"
            if msg not in self.violations:
                self.violations.append(msg)
            return msg
        return None

    def record_action_outcome(self, stage: str, action: str, verified: bool, detail: str = "") -> str | None:
        """校验 UI 动作前后状态是否实际变化；连续无响应触发告警或停机。"""
        if verified:
            self.ui_noop_streak = 0
            return None
        self.action_failures += 1
        self.ui_noop_streak += 1
        if self.ui_noop_streak >= 3:
            suffix = f" {detail}" if detail else ""
            msg = f"界面动作连续 {self.ui_noop_streak} 次未生效 ({stage}:{action}{suffix})"
            if msg not in self.violations:
                self.violations.append(msg)
            return msg
        return None

    def record_battle_metrics(
        self,
        *,
        pre_alive: int | None,
        post_alive: int | None,
        casualties: int,
        ego_overrides: int = 0,
        unmitigated_bad_clashes: int = 0,
        elapsed_sec: float = 0.0,
        outcome: str = "victory",
        increment_battle_count: bool = True,
    ) -> list[str]:
        """汇总单场战斗健康指标并返回新增违规项。"""
        added: list[str] = []
        if increment_battle_count:
            self.battles_count += 1
        self.casualties += max(0, int(casualties or 0))
        self.ego_overrides += max(0, int(ego_overrides or 0))
        self.unmitigated_bad_clashes += max(0, int(unmitigated_bad_clashes or 0))

        if pre_alive is None or post_alive is None:
            self.consecutive_blind_alive_checks += 1
            if self.consecutive_blind_alive_checks >= 2:
                msg = f"战后存活人数连续 {self.consecutive_blind_alive_checks} 次未能识别"
                added.append(msg)
        else:
            self.consecutive_blind_alive_checks = 0

        if int(unmitigated_bad_clashes or 0) > 0:
            msg = f"单场存在 {int(unmitigated_bad_clashes)} 个未缓解劣势拼点"
            added.append(msg)

        norm_outcome = str(outcome or "victory").lower()
        if norm_outcome == "timeout":
            self.battle_timeouts += 1
            self.consecutive_battle_stalls += 1
            added.append(f"战斗检测超时退出 (累计 {self.battle_timeouts} 次)")
        elif float(elapsed_sec or 0.0) > 240.0:
            self.consecutive_battle_stalls += 1
            if float(elapsed_sec or 0.0) > 300.0:
                msg = f"单场战斗耗时过长 ({float(elapsed_sec):.1f}s)"
                added.append(msg)
        else:
            self.consecutive_battle_stalls = 0

        for item in added:
            if item not in self.violations:
                self.violations.append(item)
        return added

    def evaluate_floor(self, floor: int | None = None) -> FloorHealthReport:
        """输出单层健康评级：halt / warning / healthy。"""
        resolved_floor = max(1, int(floor or self.current_floor))
        violations = list(self.violations)
        if self.casualties > 0:
            casualty_msg = f"本层累计减员 {self.casualties} 人"
            if casualty_msg not in violations:
                violations.append(casualty_msg)

        has_starlight_leak = any("星芒异常减少" in v for v in violations)
        if (
            has_starlight_leak
            or self.unmitigated_bad_clashes >= 2
            or self.casualties >= 2
            or self.battle_timeouts >= 2
            or self.ui_noop_streak >= 4
        ):
            status = "halt"
        elif violations or self.casualties > 0:
            status = "warning"
        else:
            status = "healthy"

        return FloorHealthReport(
            floor=resolved_floor,
            status=status,
            violations=violations,
            metrics={
                "battles_count": self.battles_count,
                "casualties": self.casualties,
                "ego_overrides": self.ego_overrides,
                "unmitigated_bad_clashes": self.unmitigated_bad_clashes,
                "shop_cost_ocr_failures": self.shop_cost_ocr_failures,
                "consecutive_blind_alive_checks": self.consecutive_blind_alive_checks,
                "battle_timeouts": self.battle_timeouts,
                "consecutive_battle_stalls": self.consecutive_battle_stalls,
                "ui_noop_streak": self.ui_noop_streak,
                "action_failures": self.action_failures,
                "starlight_baseline": self.starlight_baseline,
                "starlight_latest": self.starlight_latest,
            },
        )


__all__ = ["FloorHealthGate", "FloorHealthReport"]
