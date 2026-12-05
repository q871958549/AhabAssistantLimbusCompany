"""镜牢 15 层专家系统的实时自检、战损复盘与闭环持久化记忆模块。"""

from __future__ import annotations

import json
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from module.logger import log

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEARNED_MEMORY_PATH = REPO_ROOT / "recordings" / "learned_memory.json"

_LETHAL_TRIAL_PENALTIES: tuple[tuple[str, float], ...] = (
    ("破坏力", 95.0),
    ("最终威力", 80.0),
    ("拼点威力", 75.0),
    ("基础威力", 65.0),
    ("不可破坏", 70.0),
    ("不可摧毁", 70.0),
    ("锐利", 40.0),
)

_TRIAL_HEADERS: tuple[str, ...] = ("追加的苦难", "additional trial", "mounting trial")


def _default_memory() -> dict[str, Any]:
    return {
        "pack_danger_overrides": {},
        "trial_keyword_overrides": {},
        "combat_escalation_floor": 11,
        "combat_escalation_level": 0,
        "needs_shop_revive": False,
        "anomaly_history": [],
        "run_stats": {
            "total_anomalies": 0,
            "total_casualties": 0,
            "hidden_encounters_avoided": 0,
            "last_updated": "",
        },
        "extreme_battles": [],
    }


def load_learned_memory(path: Path | str | None = None) -> dict[str, Any]:
    """读取持久化记忆文件；损坏或缺失时安全返回默认结构。"""
    resolved = Path(path) if path else DEFAULT_LEARNED_MEMORY_PATH
    base = _default_memory()
    if not resolved.is_file():
        return base
    try:
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return base
    except (OSError, ValueError):
        return base

    for key in ("pack_danger_overrides", "trial_keyword_overrides", "run_stats"):
        if isinstance(raw.get(key), dict):
            base[key].update(raw[key])
    if isinstance(raw.get("combat_escalation_floor"), int):
        base["combat_escalation_floor"] = max(1, min(15, raw["combat_escalation_floor"]))
    if isinstance(raw.get("combat_escalation_level"), int):
        base["combat_escalation_level"] = max(0, raw["combat_escalation_level"])
    if isinstance(raw.get("needs_shop_revive"), bool):
        base["needs_shop_revive"] = raw["needs_shop_revive"]
    if isinstance(raw.get("anomaly_history"), list):
        base["anomaly_history"] = list(raw["anomaly_history"])[-50:]
    if isinstance(raw.get("extreme_battles"), list):
        base["extreme_battles"] = list(raw["extreme_battles"])[-30:]
    return base


def save_learned_memory(memory: dict[str, Any], path: Path | str | None = None) -> Path:
    """持久化学习记忆到本地 JSON。"""
    resolved = Path(path) if path else DEFAULT_LEARNED_MEMORY_PATH
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = deepcopy(memory)
    stats = payload.setdefault("run_stats", {})
    stats["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    resolved.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return resolved


def count_alive_sinners_from_bar(screenshot: Any) -> int | None:
    """粗略统计镜牢底部 12 罪人状态条中的存活人数（不可识别时返回 None）。"""
    if screenshot is None:
        return None
    try:
        arr = np.asarray(screenshot)
    except Exception:
        return None
    if arr.ndim != 3 or arr.shape[0] < 100 or arr.shape[1] < 200:
        return None

    h, w, _ = arr.shape
    # 12 张底部罪人头像槽位大致分布于横向 14%..86%，纵向 85%..93%
    y1, y2 = int(h * 0.855), int(h * 0.925)
    x_start, x_end = int(w * 0.145), int(w * 0.855)
    slot_w = max(1, (x_end - x_start) // 12)

    bar_crop = arr[y1:y2, x_start:x_end, :3].astype(np.float32)
    if bar_crop.size == 0 or float(bar_crop.mean()) < 12.0:
        return None

    alive = 0
    bright_slots = 0
    for idx in range(12):
        sx1 = x_start + idx * slot_w + slot_w // 5
        sx2 = x_start + (idx + 1) * slot_w - slot_w // 5
        patch = arr[y1:y2, sx1:sx2, :3].astype(np.float32)
        if patch.size == 0:
            continue
        mean_val = float(patch.mean())
        chroma = float((patch.max(axis=2) - patch.min(axis=2)).mean())
        if mean_val > 25.0:
            bright_slots += 1
        # 存活角色头像保留高亮度或彩色像素，阵亡角色显著变暗/灰化
        if mean_val >= 42.0 and chroma >= 14.0:
            alive += 1

    # 若整个区域都过暗（例如切屏/弹窗遮挡），不误报阵亡
    if bright_slots == 0:
        return None
    return alive


def _contains_trial_header(text: str) -> bool:
    lower = text.lower()
    return any(tok in text or tok in lower for tok in _TRIAL_HEADERS)


def _extract_trial_section(text: str) -> str:
    lower = text.lower()
    for marker in _TRIAL_HEADERS:
        pos = text.find(marker)
        if pos >= 0:
            return text[pos + len(marker) :]
        pos = lower.find(marker)
        if pos >= 0:
            return text[pos + len(marker) :]
    return text


def _contains_lethal_title(section: str) -> list[str]:
    return [kw for kw, _ in _LETHAL_TRIAL_PENALTIES if kw in section]


@dataclass
class AnomalyEvent:
    kind: str
    floor: int
    severity: str
    details: dict[str, Any]
    pack_name: str = ""
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SelfAuditWatchdog:
    """运行期自检看门狗：阻断误判毒苦难、监控黑盒卡包与战损并写回持久化记忆。"""

    def __init__(
        self,
        *,
        hard_mode: bool = False,
        memory_path: Path | str | None = None,
        anomalies_dir: Path | str | None = None,
    ) -> None:
        self.hard_mode = bool(hard_mode)
        self.memory_path = Path(memory_path) if memory_path else DEFAULT_LEARNED_MEMORY_PATH
        self.anomalies_dir = (
            Path(anomalies_dir) if anomalies_dir else self.memory_path.parent / "anomalies"
        )
        self.memory = load_learned_memory(self.memory_path)

    def reload(self) -> dict[str, Any]:
        self.memory = load_learned_memory(self.memory_path)
        return self.memory

    def _record_anomaly(self, event: AnomalyEvent, *, write_file: bool = True) -> dict[str, Any]:
        payload = event.to_dict()
        history = self.memory.setdefault("anomaly_history", [])
        history.append(payload)
        self.memory["anomaly_history"] = history[-50:]
        stats = self.memory.setdefault("run_stats", {})
        stats["total_anomalies"] = int(stats.get("total_anomalies", 0)) + 1
        save_learned_memory(self.memory, self.memory_path)

        if write_file:
            self.anomalies_dir.mkdir(parents=True, exist_ok=True)
            ts_tag = time.strftime("%Y%m%d_%H%M%S")
            file_path = self.anomalies_dir / f"{event.kind}_f{event.floor}_{ts_tag}.json"
            file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return payload

    def extra_trial_penalty(self, trial_text: str) -> float:
        """结合持久化学习覆盖词条计算额外苦难惩罚。"""
        overrides = self.memory.get("trial_keyword_overrides") or {}
        if not overrides or not trial_text:
            return 0.0
        section = _extract_trial_section(trial_text) if _contains_trial_header(trial_text) else trial_text
        extra = 0.0
        for kw, penalty in overrides.items():
            if kw and kw in section:
                try:
                    extra += max(0.0, float(penalty))
                except (TypeError, ValueError):
                    continue
        return extra

    def extra_pack_danger(self, pack_name: str) -> float:
        """读取战损后自动加权的主题卡包危险惩罚。"""
        overrides = self.memory.get("pack_danger_overrides") or {}
        if not overrides or not pack_name:
            return 0.0
        lower = pack_name.strip().lower()
        max_extra = 0.0
        for kw, val in overrides.items():
            kw_clean = str(kw).strip().lower()
            if kw_clean and (kw_clean in lower or lower in kw_clean):
                try:
                    max_extra = max(max_extra, min(60.0, float(val)))
                except (TypeError, ValueError):
                    continue
        return max_extra

    def audit_trial_decision(
        self,
        floor: int,
        cards: list[dict[str, Any]],
        result: dict[str, Any],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """校验苦难/饰品打分，发现毒苦难被误判 0 威胁时立刻降级纠偏。"""
        ranked = [dict(item) for item in (result.get("ranked") or [])]
        if not cards or not ranked:
            return result, []

        anomalies: list[dict[str, Any]] = []
        trial_indices: list[int] = []
        mismatched: list[dict[str, Any]] = []
        emergency_boost: dict[int, float] = {}

        for item in ranked:
            idx = int(item.get("index", -1))
            if not (0 <= idx < len(cards)):
                continue
            card = cards[idx]
            text = str(card.get("trial_text") or "")
            if not _contains_trial_header(text):
                continue
            trial_indices.append(idx)
            section = _extract_trial_section(text)
            threat = float(item.get("threat_penalty") or 0.0)
            lethal_hits = _contains_lethal_title(section)
            if lethal_hits and threat <= 0.0:
                penalty = sum(val for kw, val in _LETHAL_TRIAL_PENALTIES if kw in lethal_hits)
                emergency_boost[idx] = penalty
                mismatched.append(
                    {
                        "index": idx,
                        "gift_name": card.get("gift_name", ""),
                        "lethal_keywords": lethal_hits,
                        "reported_threat": threat,
                    }
                )

        if mismatched:
            ev = self._record_anomaly(
                AnomalyEvent(
                    kind="trial_zero_threat_mismatch",
                    floor=floor,
                    severity="critical",
                    details={"mismatched": mismatched},
                )
            )
            anomalies.append(ev)
        elif self.hard_mode and floor >= 2 and len(trial_indices) >= 2:
            if all(
                float(item.get("threat_penalty") or 0.0) <= 0.0
                for item in ranked
                if int(item.get("index", -1)) in trial_indices
            ):
                ev = self._record_anomaly(
                    AnomalyEvent(
                        kind="trial_zero_threat_mismatch",
                        floor=floor,
                        severity="warning",
                        details={"reason": "all_trial_cards_zero_threat", "trial_indices": trial_indices},
                    )
                )
                anomalies.append(ev)

        if not emergency_boost:
            return result, anomalies

        # 触发紧急纠偏重排：把误判为 0 威胁的毒苦难强制压到底部
        reranked: list[dict[str, Any]] = []
        for item in ranked:
            idx = int(item.get("index", -1))
            extra = emergency_boost.get(idx, 0.0)
            updated = dict(item)
            if extra > 0:
                updated["threat_penalty"] = float(updated.get("threat_penalty") or 0.0) + extra
                updated["net_score"] = float(updated.get("net_score") or 0.0) - extra
                updated["reason"] = f"[自检纠偏避雷 +{extra:.0f}] {updated.get('reason', '')}"
            reranked.append(updated)
        reranked.sort(key=lambda it: (-float(it.get("net_score") or 0.0), int(it.get("index") or 0)))

        updated_result = dict(result)
        updated_result["ranked"] = reranked
        updated_result["recommended_index"] = int(reranked[0]["index"])
        log.warning(f"第 {floor} 层苦难自检触发紧急避雷纠偏，推荐改选 #{updated_result['recommended_index']}")
        return updated_result, anomalies

    def audit_pack_decision(
        self,
        floor: int,
        candidates: list[str],
        decision: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """校验高层卡包是否存在大面积未命中知识库风险评估（danger=0）。"""
        ranked = decision.get("ranked") or []
        if not self.hard_mode or floor < 5 or not candidates or not ranked:
            return []

        zero_count = sum(1 for item in ranked if float(item.get("danger_penalty") or 0.0) == 0.0)
        ratio = zero_count / max(1, len(ranked))
        if ratio < 0.6:
            return []

        ev = self._record_anomaly(
            AnomalyEvent(
                kind="pack_all_unknown",
                floor=floor,
                severity="warning",
                details={
                    "zero_danger_ratio": round(ratio, 3),
                    "candidates": list(candidates),
                },
            )
        )
        log.warning(f"第 {floor} 层主题卡包自检异常：{zero_count}/{len(ranked)} 个卡包未命中风险库")
        return [ev]

    def audit_ledger_progression(
        self,
        floor: int,
        picked_has_trial: bool,
        before_ledger: dict[str, Any],
        after_ledger: dict[str, Any],
    ) -> dict[str, Any] | None:
        """校验选完苦难卡后 trial_ledger 是否如实累加。"""
        if not picked_has_trial or after_ledger != before_ledger:
            return None
        ev = self._record_anomaly(
            AnomalyEvent(
                kind="ledger_not_updated",
                floor=floor,
                severity="warning",
                details={"before": dict(before_ledger), "after": dict(after_ledger)},
            )
        )
        log.warning(f"第 {floor} 层苦难账本未变化，已记录 self-audit 异常")
        return ev

    def audit_battle_outcome(
        self,
        *,
        floor: int,
        pack_name: str,
        pre_alive: int | None,
        post_alive: int | None,
        elapsed_sec: float,
        trial_ledger: dict[str, Any],
        screenshot_path: str | None = None,
    ) -> dict[str, Any] | None:
        """战后核查：若出现减员或异常超时，写入战报并自动抬高该主题包黑名单权重。"""
        casualties = 0
        if pre_alive is not None and post_alive is not None and pre_alive > 0:
            casualties = max(0, pre_alive - post_alive)

        if casualties <= 0 and elapsed_sec <= 240.0:
            return None

        severity = "critical" if casualties > 0 else "warning"
        if casualties > 0:
            stats = self.memory.setdefault("run_stats", {})
            stats["total_casualties"] = int(stats.get("total_casualties", 0)) + casualties
            self.memory["needs_shop_revive"] = True
            self.memory["combat_escalation_level"] = int(self.memory.get("combat_escalation_level", 0)) + casualties
            if pack_name:
                overrides = self.memory.setdefault("pack_danger_overrides", {})
                cur = float(overrides.get(pack_name, 0.0))
                overrides[pack_name] = min(40.0, cur + 8.0 * casualties)

        ev = self._record_anomaly(
            AnomalyEvent(
                kind="battle_casualty" if casualties > 0 else "battle_stall",
                floor=floor,
                severity=severity,
                pack_name=pack_name,
                details={
                    "casualties": casualties,
                    "pre_alive": pre_alive,
                    "post_alive": post_alive,
                    "elapsed_sec": round(elapsed_sec, 2),
                    "trial_ledger": dict(trial_ledger),
                    "screenshot_path": screenshot_path,
                },
            ),
            write_file=False,
        )
        self.anomalies_dir.mkdir(parents=True, exist_ok=True)
        pm_path = self.anomalies_dir / f"postmortem_f{floor}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        pm_path.write_text(json.dumps(ev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log.warning(
            f"第 {floor} 层战后自检触发（减员={casualties}，耗时={elapsed_sec:.1f}s，卡包={pack_name}）：{pm_path}"
        )
        return ev

    def record_hidden_encounter(
        self,
        *,
        floor: int,
        avoided: bool,
        detail: str = "",
    ) -> dict[str, Any] | None:
        """记录高层『! HIDDEN ! / 次元反转区域』隐藏 Boss 遭遇与脱离结果。"""
        stats = self.memory.setdefault("run_stats", {})
        if avoided:
            stats["hidden_encounters_avoided"] = int(stats.get("hidden_encounters_avoided", 0)) + 1
            save_learned_memory(self.memory, self.memory_path)
            log.info(f"第 {floor} 层已自动识别并脱离隐藏 Boss 节点：{detail or '次元反转区域'}")
            return None

        ev = self._record_anomaly(
            AnomalyEvent(
                kind="hidden_boss_entered",
                floor=floor,
                severity="critical",
                details={"detail": detail},
            )
        )
        log.warning(f"第 {floor} 层未能脱离隐藏 Boss 节点：{detail}")
        return ev

    def record_extreme_battle_summary(
        self,
        *,
        floor: int,
        summary: dict[str, Any],
    ) -> dict[str, Any] | None:
        """持久化 11–15 层极难战斗接管摘要，若出现 DEFEAT 则发出告警。"""
        entries = list(self.memory.get("extreme_battles") or [])
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "floor": int(floor),
            "turns": int(summary.get("turns", 0)),
            "ego_overrides": int(summary.get("ego_overrides", 0)),
            "morositas_used": bool(summary.get("morositas_used", False)),
            "outcome": str(summary.get("outcome", "unknown")),
        }
        entries.append(entry)
        self.memory["extreme_battles"] = entries[-30:]
        save_learned_memory(self.memory, self.memory_path)

        if entry["outcome"] != "defeat":
            return None
        return self._record_anomaly(
            AnomalyEvent(
                kind="extreme_battle_defeat",
                floor=floor,
                severity="critical",
                details=entry,
            )
        )


__all__ = [
    "AnomalyEvent",
    "DEFAULT_LEARNED_MEMORY_PATH",
    "SelfAuditWatchdog",
    "count_alive_sinners_from_bar",
    "load_learned_memory",
    "save_learned_memory",
]
