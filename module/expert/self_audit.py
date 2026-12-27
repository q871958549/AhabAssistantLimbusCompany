"""镜牢 15 层专家系统的实时自检、战损复盘与闭环持久化记忆模块。"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from module.expert.battle_telemetry import iter_battles
from module.logger import log

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEARNED_MEMORY_PATH = REPO_ROOT / "recordings" / "learned_memory.json"
DEFAULT_TELEMETRY_LOG_PATH = REPO_ROOT / "recordings" / "telemetry" / "battle_telemetry.jsonl"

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


DEFAULT_ESCALATION_FLOOR = 11
MIN_AUTO_ESCALATION_FLOOR = 11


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
        "tactical_params": {
            "proactive_heal_hp_threshold": 55,
            "proactive_sp_threshold": -5,
            "min_shop_buy_cost": 100,
            "min_shop_refresh_reserve": 150,
            "resonance_toggle_enabled": False,
        },
        "extreme_battles": [],
        "reflections": [],
        "rejected_patches": [],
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

    for key in ("pack_danger_overrides", "trial_keyword_overrides", "run_stats", "tactical_params"):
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
    if isinstance(raw.get("reflections"), list):
        base["reflections"] = list(raw["reflections"])[-40:]
    if isinstance(raw.get("rejected_patches"), list):
        base["rejected_patches"] = list(raw["rejected_patches"])[-20:]
    return base


@contextmanager
def _watchdog_policy_lock(path: Path, *, writing: bool) -> Iterator[None]:
    """Share PolicyGate's POSIX lock. Its candidate file can still be rejected during replay."""
    lock = path.parent / "history" / ".policy_gate.lock"
    if os.name != "posix" or (not writing and not lock.exists()):
        yield
        return
    import fcntl

    if writing:
        lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+" if writing else "r", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX if writing else fcntl.LOCK_SH)
        yield


class _WatchdogMemory(dict[str, Any]):
    """Keep a private baseline only for the two maps also edited by the offline coach."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with _watchdog_policy_lock(path, writing=False):
            super().__init__(load_learned_memory(path))
        self._remember()

    def _remember(self) -> None:
        self.baseline = {key: dict(self[key]) for key in ("trial_keyword_overrides", "pack_danger_overrides")}

    def save_observation(self) -> Path:
        with _watchdog_policy_lock(self.path, writing=True):
            current = load_learned_memory(self.path)
            payload = dict(self)
            for field, prior in self.baseline.items():
                # Keep independent in-game edits. A later policy decision wins
                # collisions, including a rollback that removed the key.
                merged = dict(self[field])
                for key in prior.keys() | current[field].keys():
                    if prior.get(key) != current[field].get(key):
                        if key in current[field]:
                            merged[key] = current[field][key]
                        else:
                            merged.pop(key, None)
                payload[field] = merged
            saved = _write_memory(payload, self.path)
            for field in self.baseline:
                self[field] = payload[field]
            self._remember()
            return saved


def save_learned_memory(memory: dict[str, Any], path: Path | str | None = None) -> Path:
    """Persist observations without undoing a concurrent review. Explicit replacements stay exact."""
    resolved = Path(path) if path else DEFAULT_LEARNED_MEMORY_PATH
    if isinstance(memory, _WatchdogMemory) and memory.path == resolved:
        return memory.save_observation()
    return _write_memory(memory, resolved)


def _write_memory(memory: dict[str, Any], resolved: Path) -> Path:
    resolved.parent.mkdir(parents=True, exist_ok=True)
    payload = deepcopy(memory)
    stats = payload.setdefault("run_stats", {})
    stats["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    resolved.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return resolved


def count_alive_sinners_from_bar(screenshot: Any, *, max_slots: int = 12) -> int | None:
    """粗略统计镜牢底部状态条中的存活人数（支持 max_slots 限定对比无遮挡槽位，兼容 RGB 与灰度图）。"""
    if screenshot is None:
        return None
    try:
        arr = np.asarray(screenshot)
    except Exception:
        return None
    if arr.ndim not in (2, 3) or arr.shape[0] < 100 or arr.shape[1] < 200:
        return None

    h, w = arr.shape[:2]
    # 12 张底部罪人头像槽位大致分布于横向 14.5%..85.5%，纵向 88.5%..95.0%
    y1, y2 = int(h * 0.885), int(h * 0.950)
    x_start, x_end = int(w * 0.145), int(w * 0.855)
    slot_w = max(1, (x_end - x_start) // 12)

    is_color = arr.ndim == 3 and arr.shape[2] >= 3
    bar_crop = (
        arr[y1:y2, x_start:x_end, :3].astype(np.float32)
        if is_color
        else arr[y1:y2, x_start:x_end].astype(np.float32)
    )
    if bar_crop.size == 0 or float(bar_crop.mean()) < 12.0:
        return None

    limit = min(12, max(1, int(max_slots)))
    alive = 0
    visible_slots = 0
    for idx in range(limit):
        sx1 = x_start + idx * slot_w + slot_w // 5
        sx2 = x_start + (idx + 1) * slot_w - slot_w // 5
        if is_color:
            patch = arr[y1:y2, sx1:sx2, :3].astype(np.float32)
            if patch.size == 0:
                continue
            mean_val = float(patch.mean())
            chroma = float((patch.max(axis=2) - patch.min(axis=2)).mean())
            if mean_val >= 15.0:
                visible_slots += 1
            # 存活角色头像保留高饱和度彩色像素，阵亡角色显著灰化（chroma ~3.7-4.2）
            if mean_val >= 18.0 and chroma >= 10.0:
                alive += 1
        else:
            patch = arr[y1:y2, sx1:sx2].astype(np.float32)
            if patch.size == 0:
                continue
            mean_val = float(patch.mean())
            p90 = float(np.percentile(patch, 90))
            if mean_val > 25.0:
                visible_slots += 1
            if mean_val >= 48.0 and p90 >= 110.0:
                alive += 1

    # 镜牢大地图底栏不会出现 0 名存活罪人；若全灭/无有效头像则视为非大地图页面或被弹窗遮挡
    if visible_slots == 0 or alive == 0:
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


_DAMAGE_KEYS = {"造成伤害": "damage_dealt_pct", "受到伤害": "damage_taken_pct"}


def _confirmed_damage_keys(section: str, effects: list[dict]) -> set[str]:
    """Match coach labels to signed enemy effects. Never infer a missing amount from a title."""
    confirmed = set()
    # The 4F two-card offer wraps 造成 / 的伤害. Collapse whitespace only
    # for this comparison, after isolating the trial from the gift.
    for prefix, amount in re.findall(r"(造成|受到)的?伤害([+-][0-9]{1,3}(?:\.[0-9]{1,2})?)[%％]",
                                     "".join(section.split())):
        value = float(amount)
        if (prefix == "造成" and value <= 0) or (prefix == "受到" and value >= 0):
            continue
        label = prefix + "伤害"
        if any(isinstance(effect, dict) and effect.get("kind") == _DAMAGE_KEYS[label]
               and type(effect.get("value")) in (float, int) and effect["value"] == value for effect in effects):
            confirmed.add(label)
    return confirmed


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
        self.memory = _WatchdogMemory(self.memory_path)

    def reload(self) -> dict[str, Any]:
        self.memory = _WatchdogMemory(self.memory_path)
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

    def _trial_weights(self, trial_text: str, *, effects: list[dict] | None = None) -> list[float]:
        """结合持久化学习覆盖词条计算额外苦难惩罚。"""
        overrides = self.memory.get("trial_keyword_overrides") or {}
        if not overrides or not trial_text:
            return []
        # Match the Rust parser's clipped header guard. Gift text alone
        # must never acquire a trial penalty from the learned overrides.
        if _contains_trial_header(trial_text):
            section = _extract_trial_section(trial_text)
        elif clipped := re.search(r"(?m)^追加的苦\n(?=敌方等级增加\n\+\d{1,3}\s*$)", trial_text):
            section = trial_text[clipped.end():]
        elif any(tag in trial_text.replace(" ", "") for tag in ("获得E.G.O", "已持有", "人格专属")):
            return []
        else:
            section = trial_text
        damage = _confirmed_damage_keys(section, effects) if effects is not None else None
        weights = []
        for kw, penalty in overrides.items():
            if not isinstance(kw, str) or not kw:
                continue
            if kw in (damage if damage is not None and kw in _DAMAGE_KEYS else section):
                try:
                    weight = float(penalty)
                    if math.isfinite(weight) and weight > 0:
                        weights.append(weight)
                except (TypeError, ValueError, OverflowError):
                    continue
        return weights

    def extra_trial_penalty(self, trial_text: str) -> float:
        return sum(self._trial_weights(trial_text))

    def calibrated_trial_penalty(self, trial_text: str, threat: float, *,
                                 effects: list[dict] | None = None) -> tuple[float, float]:
        """Price the strongest prior once. The native planner has already priced every effect."""
        weights = self._trial_weights(trial_text, effects=effects)
        raw = sum(weights)
        # One memory hint stays below one tier of gift value. Cheap HP and defense
        # cards cannot inherit the same cost as stacked coin or power modifiers.
        hint = min(6.0, max(weights, default=0.0) / 10)
        return raw, min(hint, max(0.0, threat) * .2)

    def extra_pack_danger(self, pack_name: str, *, paired_time: bool = False) -> float:
        """读取战损后自动加权的主题卡包危险惩罚（含 CJK 单字 OCR 误差容错）。"""
        overrides = self.memory.get("pack_danger_overrides") or {}
        if not overrides or not pack_name:
            return 0.0
        lower = pack_name.strip().lower()
        cjk_name = "".join(re.findall(r"[\u4e00-\u9fff]", lower))
        max_extra = 0.0
        for kw, val in overrides.items():
            kw_clean = str(kw).strip().lower()
            if not kw_clean:
                continue
            # Only the exact rerun penalty is edition-specific. Keep partial or generic warnings.
            if paired_time and lower == "时间杀人时间" and kw_clean.replace(" ", "") == "时间杀人时间复刻":
                continue
            matched = kw_clean in lower or lower in kw_clean
            if not matched and len(cjk_name) >= 3:
                cjk_kw = "".join(re.findall(r"[\u4e00-\u9fff]", kw_clean))
                if len(cjk_kw) >= 3 and SequenceMatcher(None, cjk_name, cjk_kw).ratio() >= 0.72:
                    matched = True
            if matched:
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
        allow_pack_penalty: bool = True,
    ) -> dict[str, Any] | None:
        """战后记录减员与耗时。单凭耗时无法认定卡死。"""
        casualties = None
        if pre_alive is not None and post_alive is not None and pre_alive > 0:
            casualties = max(0, pre_alive - post_alive)

        if not casualties and elapsed_sec <= 240.0:
            return None

        severity = "critical" if casualties else "warning"
        if casualties:
            stats = self.memory.setdefault("run_stats", {})
            stats["total_casualties"] = int(stats.get("total_casualties", 0)) + casualties
            self.memory["needs_shop_revive"] = True
            self.memory["combat_escalation_level"] = int(self.memory.get("combat_escalation_level", 0)) + casualties
            if pack_name and allow_pack_penalty:
                from module.expert.replay_gate import load_safe_pack_tokens, matches_safe_pack

                if not matches_safe_pack(pack_name, load_safe_pack_tokens()):
                    overrides = self.memory.setdefault("pack_danger_overrides", {})
                    cur = float(overrides.get(pack_name, 0.0))
                    overrides[pack_name] = min(40.0, cur + 8.0 * casualties)

        ev = self._record_anomaly(
            AnomalyEvent(
                kind="battle_casualty" if casualties else "battle_slow",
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
        loss = "未知" if casualties is None else str(casualties)
        log.warning(f"第 {floor} 层战后自检触发（减员={loss}，耗时={elapsed_sec:.1f}s，卡包={pack_name}）：{pm_path}")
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
        if summary.get("pack_name") and summary.get("archetype"):
            entry.update(pack_name=summary["pack_name"], archetype=summary["archetype"])
        entries.append(entry)
        self.memory["extreme_battles"] = entries[-30:]
        save_learned_memory(self.memory, self.memory_path)

        if entry["outcome"] != "defeat":
            return None
        return self._record_anomaly(
            AnomalyEvent(
                kind="extreme_battle_defeat",
                floor=floor,
                pack_name=entry.get("pack_name", ""),
                severity="critical",
                details=entry,
            )
        )

    def get_tactical_params(self) -> dict[str, Any]:
        """返回带默认兜底的战术可调参数。"""
        defaults = dict(_default_memory()["tactical_params"])
        raw = self.memory.get("tactical_params")
        if isinstance(raw, dict):
            defaults.update(raw)
        return defaults

    def record_battle_telemetry(
        self,
        record: dict[str, Any],
        telemetry_path: Path | str | None = None,
    ) -> Path:
        """以 JSONL 追加写入单场战斗遥测记录，用于离线复盘与闭环自调优。"""
        target = Path(telemetry_path) if telemetry_path is not None else DEFAULT_TELEMETRY_LOG_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **dict(record),
        }
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return target

    def learn_from_battle_telemetry(self, record: dict[str, Any]) -> list[str]:
        """根据单场战斗遥测结果执行有界闭环自调优，并返回本次调整说明。"""
        notes: list[str] = []
        source = str(record.get("source", "") or "").lower()
        floor = max(1, min(15, int(record.get("floor", 1) or 1)))
        casualties = max(0, int(record.get("casualties", 0) or 0))
        outcome = str(record.get("outcome", "unknown")).lower()
        proactive_heals = max(0, int(record.get("proactive_heals", 0) or 0))
        min_hp_seen = record.get("min_hp_seen")

        params = self.get_tactical_params()
        changed = False

        # 若非遗留盲打战斗发生减员或战败且未触发主动奶 E.G.O，则温和抬高主动回血阈值（上限 70）
        if source != "legacy_battle" and (casualties > 0 or outcome == "defeat"):
            cur_hp_thr = int(params.get("proactive_heal_hp_threshold", 70))
            low_hp_hint = min_hp_seen is None or int(min_hp_seen) <= cur_hp_thr + 25
            if proactive_heals == 0 and low_hp_hint and cur_hp_thr < 70:
                new_hp_thr = min(70, cur_hp_thr + 15)
                params["proactive_heal_hp_threshold"] = new_hp_thr
                changed = True
                notes.append(f"proactive_heal_hp_threshold:{cur_hp_thr}->{new_hp_thr}")

        # 仅在高层（>= MIN_AUTO_ESCALATION_FLOOR）发生真实减员/战败时适度下移接管楼层；
        # 绝不因 1–10 层偶发事件或正常 EGO 覆写把低层秒杀局拖入 ExtremeBattle。
        cur_floor = int(self.memory.get("combat_escalation_floor", DEFAULT_ESCALATION_FLOOR) or DEFAULT_ESCALATION_FLOOR)
        if floor < cur_floor and (casualties > 0 or outcome == "defeat"):
            new_floor = max(MIN_AUTO_ESCALATION_FLOOR, min(cur_floor, floor))
            if new_floor < cur_floor:
                self.memory["combat_escalation_floor"] = new_floor
                changed = True
                notes.append(f"combat_escalation_floor:{cur_floor}->{new_floor}")

        if changed:
            params["proactive_heal_hp_threshold"] = max(35, min(85, int(params.get("proactive_heal_hp_threshold", 55))))
            self.memory["tactical_params"] = params
            save_learned_memory(self.memory, self.memory_path)
            log.info(f"[SelfAudit] 闭环自调优生效: {', '.join(notes)}")
        return notes

    def analyze_telemetry_log(self, jsonl_path: Path | str | None = None) -> dict[str, Any]:
        """统计历史战斗遥测 JSONL，输出胜率、减员、主动回血与耗时摘要。"""
        target = Path(jsonl_path) if jsonl_path is not None else DEFAULT_TELEMETRY_LOG_PATH
        summary = {
            "total_battles": 0,
            "defeats": 0,
            "casualty_samples": 0,
            "total_casualties": 0,
            "total_proactive_heals": 0,
            "total_proactive_sp_egos": 0,
            "total_resonance_toggles": 0,
            "total_focused_redirects": 0,
            "avg_elapsed_sec": 0.0,
            "worst_floor": None,
        }
        if not target.exists():
            return summary

        elapsed_total = 0.0
        timed_battles = 0
        floor_casualties: dict[int, int] = {}
        for rec in iter_battles(target.read_text(encoding="utf-8", errors="replace").splitlines()):
            summary["total_battles"] += 1
            summary["casualty_samples"] += int(rec.get("casualties") is not None)
            casualties = max(0, int(rec.get("casualties", 0) or 0))
            summary["total_casualties"] += casualties
            if str(rec.get("outcome", "")).lower() == "defeat":
                summary["defeats"] += 1
            summary["total_proactive_heals"] += max(0, int(rec.get("proactive_heals", 0) or 0))
            summary["total_proactive_sp_egos"] += max(0, int(rec.get("proactive_sp_egos", 0) or 0))
            summary["total_resonance_toggles"] += max(0, int(rec.get("resonance_toggles", 0) or 0))
            summary["total_focused_redirects"] += max(0, int(rec.get("focused_redirects", 0) or 0))
            elapsed = float(rec.get("elapsed_sec", 0.0) or 0.0)
            if elapsed > 0:
                timed_battles += 1
                elapsed_total += elapsed
            if casualties > 0 and rec.get("floor") is not None:
                fl = int(rec["floor"])
                floor_casualties[fl] = floor_casualties.get(fl, 0) + casualties

        if timed_battles:
            summary["avg_elapsed_sec"] = round(elapsed_total / timed_battles, 2)
        if floor_casualties:
            summary["worst_floor"] = max(floor_casualties.items(), key=lambda kv: (kv[1], kv[0]))[0]
        return summary

    def reflect_on_anomaly(
        self,
        *,
        event: dict[str, Any],
        used_extreme_battle: bool,
        unmitigated_bad_clashes: int = 0,
        pack_base_danger: float | None = None,
    ) -> dict[str, Any]:
        """确定性本地自省与归因：定位根因、保护安全卡包评分、并落盘策略修正动作。"""
        floor = max(1, min(15, int(event.get("floor", 1) or 1)))
        raw_details = event.get("details")
        details = raw_details if isinstance(raw_details, dict) else {}
        pack_name = str(event.get("pack_name") or details.get("pack_name") or details.get("pack") or "")
        casualties = max(0, int(details.get("casualties", 0) or 0))
        kind = str(event.get("kind") or "anomaly")
        bad_clashes = max(0, int(unmitigated_bad_clashes))
        detail_outcome = str(details.get("outcome", "")).lower()

        actions_taken: list[str] = []
        if casualties > 0 and not used_extreme_battle:
            root_cause = "legacy_combat_not_escalated"
            cur_floor = int(self.memory.get("combat_escalation_floor", DEFAULT_ESCALATION_FLOOR) or DEFAULT_ESCALATION_FLOOR)
            target_floor = max(MIN_AUTO_ESCALATION_FLOOR, min(cur_floor, floor))
            if target_floor < cur_floor:
                self.memory["combat_escalation_floor"] = target_floor
                actions_taken.append(f"combat_escalation_floor:{cur_floor}->{target_floor}")
            self.memory["needs_shop_revive"] = True
            actions_taken.append("needs_shop_revive=True")
            if pack_base_danger is not None and pack_base_danger <= 12.0:
                actions_taken.append("skip_safe_pack_penalty")
        elif bad_clashes > 0:
            root_cause = "unmitigated_clash_under_extreme"
            # 已在 ExtremeBattle 内运行的拼点告警不再反向拉低更低楼层的接管门槛，避免越卡越降级死循环
            from module.expert.replay_gate import load_safe_pack_tokens, matches_safe_pack

            is_safe_pack = (pack_base_danger is not None and pack_base_danger <= 12.0) or (
                bool(pack_name) and matches_safe_pack(pack_name, load_safe_pack_tokens())
            )
            if pack_name and not is_safe_pack:
                overrides = self.memory.setdefault("pack_danger_overrides", {})
                cur_ov = float(overrides.get(pack_name, 0.0))
                next_ov = min(40.0, cur_ov + 6.0)
                overrides[pack_name] = next_ov
                actions_taken.append(f"pack_danger_overrides[{pack_name}]:{cur_ov}->{next_ov}")
            elif is_safe_pack:
                actions_taken.append("skip_safe_pack_penalty")
            if casualties > 0:
                self.memory["needs_shop_revive"] = True
                actions_taken.append("needs_shop_revive=True")
        elif casualties > 0 and used_extreme_battle:
            root_cause = "extreme_combat_casualty"
            self.memory["needs_shop_revive"] = True
            actions_taken.append("needs_shop_revive=True")
            params = self.get_tactical_params()
            cur_hp_thr = int(params.get("proactive_heal_hp_threshold", 55))
            if cur_hp_thr < 70:
                new_hp_thr = min(70, cur_hp_thr + 10)
                params["proactive_heal_hp_threshold"] = new_hp_thr
                self.memory["tactical_params"] = params
                actions_taken.append(f"proactive_heal_hp_threshold:{cur_hp_thr}->{new_hp_thr}")
        elif kind == "battle_stall" or detail_outcome == "timeout":
            root_cause = "battle_exit_or_turn_stall"
            actions_taken.append("log_stall_diagnostic")
            if pack_base_danger is not None and pack_base_danger <= 12.0:
                actions_taken.append("skip_safe_pack_penalty")
        else:
            root_cause = kind

        reflection = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "floor": floor,
            "pack": pack_name,
            "kind": kind,
            "root_cause": root_cause,
            "used_extreme_battle": bool(used_extreme_battle),
            "casualties": casualties if details.get("casualties") is not None else None,
            "unmitigated_bad_clashes": bad_clashes,
            "pack_base_danger": pack_base_danger,
            "actions_taken": actions_taken,
        }
        reflections = list(self.memory.get("reflections") or [])
        reflections.append(reflection)
        self.memory["reflections"] = reflections[-40:]
        save_learned_memory(self.memory, self.memory_path)
        log.info(f"[SelfReflect] F{floor} {kind} -> {root_cause} actions={actions_taken}")
        return reflection

    def generate_run_postmortem(
        self,
        *,
        archetype: str,
        max_floor: int,
        trial_ledger: dict[str, Any],
        owned_gifts: list[str],
        telemetry_path: Path | str | None = None,
        output_dir: Path | str | None = None,
        fixed_filename: bool = False,
    ) -> dict[str, Any]:
        """汇总整局遥测、苦难账本、饰品构筑与自省记录，输出因果复盘报告（JSON + Markdown）。"""
        telemetry = self.analyze_telemetry_log(telemetry_path)
        anomalies = list(self.memory.get("anomaly_history") or [])
        reflections = list(self.memory.get("reflections") or [])
        extreme_battles = list(self.memory.get("extreme_battles") or [])
        ledger = dict(trial_ledger or {})
        gifts = [str(g) for g in (owned_gifts or [])]
        resolved_floor = max(1, int(max_floor or 1))
        arch = str(archetype or "universal").lower()

        causal_findings: list[dict[str, Any]] = []
        coin_power = int(ledger.get("coin_power", 0) or 0)
        clash_power = int(ledger.get("clash_power", 0) or 0)
        final_power = int(ledger.get("final_power", 0) or 0)
        unmitigated_any = any(int(r.get("unmitigated_bad_clashes", 0) or 0) > 0 for r in reflections)
        if (coin_power >= 2 or coin_power + clash_power + final_power >= 3) and (
            telemetry.get("total_casualties", 0) > 0 or unmitigated_any
        ):
            causal_findings.append(
                {
                    "kind": "trial_power_creep",
                    "severity": "high",
                    "detail": (
                        f"苦难威力堆叠过高 (coin={coin_power}, clash={clash_power}, final={final_power}) "
                        "伴随战损或未缓解劣势拼点"
                    ),
                }
            )

        if resolved_floor >= 6 and arch == "bleed" and not any("血雾" in g for g in gifts):
            causal_findings.append(
                {
                    "kind": "missing_core_synthesis",
                    "severity": "medium",
                    "detail": f"第 {resolved_floor} 层仍未持有流血核心合成饰品「血雾」",
                }
            )
        if resolved_floor >= 10 and not any("月之记忆" in g for g in gifts):
            causal_findings.append(
                {
                    "kind": "missing_core_synthesis",
                    "severity": "medium",
                    "detail": f"第 {resolved_floor} 层仍未持有顶级通用合成饰品「月之记忆」",
                }
            )

        has_timeout = any(str(eb.get("outcome", "")).lower() == "timeout" for eb in extreme_battles)
        avg_elapsed = float(telemetry.get("avg_elapsed_sec", 0.0) or 0.0)
        if has_timeout:
            causal_findings.append(
                {
                    "kind": "battle_exit_or_turn_stall",
                    "severity": "high",
                    "detail": "极难战斗记录中有明确的超时退出。",
                }
            )
        elif avg_elapsed > 200.0:
            causal_findings.append(
                {
                    "kind": "battle_slow",
                    "severity": "medium",
                    "detail": f"记录中的平均战斗耗时为 {avg_elapsed:.1f} 秒，需结合回合进度判断原因。",
                }
            )

        for rc_kind in ("legacy_combat_not_escalated", "unmitigated_clash_under_extreme"):
            matched = [r for r in reflections if isinstance(r, dict) and r.get("root_cause") == rc_kind]
            if matched:
                floors = sorted({int(r.get("floor", 0) or 0) for r in matched})
                causal_findings.append(
                    {
                        "kind": rc_kind,
                        "severity": "high",
                        "detail": f"本地自省命中 {len(matched)} 次（波及楼层: {floors}）",
                    }
                )

        target_dir = Path(output_dir) if output_dir is not None else (self.memory_path.parent / "postmortems")
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        stem = "postmortem" if fixed_filename else f"run_postmortem_{stamp}"
        json_path = target_dir / f"{stem}.json"
        md_path = target_dir / f"{stem}.md"

        report: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "archetype": arch,
            "max_floor": resolved_floor,
            "trial_ledger": ledger,
            "owned_gifts_count": len(gifts),
            "owned_gifts": gifts,
            "telemetry_summary": telemetry,
            "extreme_battles_count": len(extreme_battles),
            "anomalies_count": len(anomalies),
            "reflections_count": len(reflections),
            "causal_findings": causal_findings,
            "json_path": str(json_path),
            "md_path": str(md_path),
        }
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        md_lines = [
            f"# 镜牢单局因果复盘报告（第 {resolved_floor} 层 / {arch}）",
            "",
            f"- 生成时间: {report['ts']}",
            f"- 共 {telemetry['total_battles']} 场战斗，平均耗时 {avg_elapsed:.1f}s，主动奶 {telemetry['total_proactive_heals']}",
            f"- 可核实战损的 {telemetry['casualty_samples']} 场中，累计减员 {telemetry['total_casualties']}",
            f"- 已持有饰品 ({len(gifts)}): {', '.join(gifts[:15]) if gifts else '无'}",
            f"- 苦难账本: {json.dumps(ledger, ensure_ascii=False)}",
            "",
            "## 因果归因发现",
        ]
        if causal_findings:
            for item in causal_findings:
                md_lines.append(f"- **[{item['severity']}] {item['kind']}**: {item['detail']}")
        else:
            md_lines.append("- 未检测到显著系统性异常。")
        if reflections:
            md_lines.extend(["", "## 最近本地自省记录"])
            for rf in reflections[-5:]:
                md_lines.append(
                    f"- F{rf.get('floor')} `{rf.get('kind')}` -> `{rf.get('root_cause')}` actions={rf.get('actions_taken')}"
                )
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return report

    def apply_gated_memory_patch(
        self,
        patch: dict[str, Any],
        *,
        kb_path: Path | None = None,
        suite_path: Path | None = None,
    ) -> tuple[bool, list[str]]:
        """离线回放与安全不变式双重门禁：通过才写入 learned_memory，未通过记录至 rejected_patches。"""
        from module.expert import DEFAULT_KB_PATH
        from module.expert.replay_harness import DEFAULT_SUITE_PATH, evaluate_full_regression

        candidate = deepcopy(self.memory)
        for field_name in ("pack_danger_overrides", "trial_keyword_overrides", "tactical_params"):
            incoming = patch.get(field_name)
            if isinstance(incoming, dict):
                target = candidate.setdefault(field_name, {})
                if not isinstance(target, dict):
                    target = {}
                    candidate[field_name] = target
                target.update(deepcopy(incoming))
        if "combat_escalation_floor" in patch:
            candidate["combat_escalation_floor"] = patch["combat_escalation_floor"]

        res = evaluate_full_regression(
            suite_path=suite_path or DEFAULT_SUITE_PATH,
            kb_path=kb_path or DEFAULT_KB_PATH,
            candidate_memory=candidate,
            baseline_memory=self.memory,
        )
        if res["passed"]:
            self.memory = candidate
            save_learned_memory(self.memory, self.memory_path)
            log.info("[SelfAudit] 离线门禁校验通过，已提交策略补丁")
            return True, []

        violations = list(res.get("violations") or [])
        rejected = list(self.memory.get("rejected_patches") or [])
        rejected.append(
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "patch": deepcopy(patch),
                "violations": violations,
            }
        )
        self.memory["rejected_patches"] = rejected[-20:]
        save_learned_memory(self.memory, self.memory_path)
        log.warning(f"[SelfAudit] 离线门禁拒绝策略补丁: {violations}")
        return False, violations


__all__ = [
    "AnomalyEvent",
    "DEFAULT_LEARNED_MEMORY_PATH",
    "DEFAULT_TELEMETRY_LOG_PATH",
    "SelfAuditWatchdog",
    "count_alive_sinners_from_bar",
    "load_learned_memory",
    "save_learned_memory",
]
