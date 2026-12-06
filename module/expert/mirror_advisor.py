"""将 Rust 15 牢专家大脑（苦难避雷、主题卡包风控、自检持久化与 Gemini 教练复盘）接入实际镜牢流程。"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from module.config import cfg
from module.expert import ExpertEngine
from module.expert.gemini_coach import GeminiCoach
from module.expert.recorder import GameplayRecorder
from module.expert.self_audit import (
    DEFAULT_LEARNED_MEMORY_PATH,
    SelfAuditWatchdog,
    count_alive_sinners_from_bar,
)
from module.logger import log

_VALID_ARCHETYPES = frozenset(
    {"burn", "bleed", "tremor", "rupture", "sinking", "poise", "charge", "slash", "pierce", "blunt", "universal"}
)


def _normalize_archetype(raw: str | None) -> str:
    val = str(raw or "").strip().lower()
    return val if val in _VALID_ARCHETYPES else "universal"


def _empty_trial_ledger() -> dict[str, int]:
    return {
        "coin_power": 0,
        "clash_power": 0,
        "final_power": 0,
        "base_power": 0,
        "offense_level": 0,
        "defense_level": 0,
        "max_hp_pct": 0,
        "damage_dealt_pct": 0,
        "damage_taken_pct": 0,
        "revive_count": 0,
        "unbreakable_count": 0,
    }


class MirrorExpertAdvisor:
    """面向实时镜牢任务的 15 层宏观决策适配器（支持不可用时静默回退）。"""

    def __init__(
        self,
        archetype: str = "universal",
        hard_mode: bool = False,
        engine: ExpertEngine | None = None,
        recorder: GameplayRecorder | None = None,
        memory_path: Path | str | None = None,
        coach: GeminiCoach | None = None,
    ) -> None:
        self.archetype = _normalize_archetype(archetype)
        self.hard_mode = bool(hard_mode)
        self._engine = engine
        self._engine_failed = False
        self._recorder = recorder
        self.memory_path = Path(memory_path) if memory_path else DEFAULT_LEARNED_MEMORY_PATH
        self.watchdog = SelfAuditWatchdog(
            hard_mode=self.hard_mode,
            memory_path=self.memory_path,
            anomalies_dir=self.memory_path.parent / "anomalies",
        )
        self._coach = coach
        self.current_pack_name = ""
        self.reset()

    def reset(self) -> None:
        self.trial_ledger = _empty_trial_ledger()
        self.owned_gifts: list[str] = []
        self.current_pack_name = ""
        if hasattr(self, "watchdog"):
            self.watchdog.hard_mode = bool(self.hard_mode)
            self.watchdog.reload()

    @property
    def is_enabled(self) -> bool:
        if not bool(getattr(cfg, "experimental_rust_expert", True)):
            return False
        return self._get_engine() is not None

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
            log.debug(f"Rust 专家引擎未启用（回退旧逻辑）: {exc}")
            return None

    def _get_recorder(self) -> GameplayRecorder | None:
        if not bool(getattr(cfg, "experimental_record_keyframes", False)):
            return None
        if self._recorder is None:
            self._recorder = GameplayRecorder(enabled=True)
        return self._recorder

    def record_stage(self, stage: str, metadata: dict[str, Any], screenshot: Any = None) -> None:
        recorder = self._get_recorder()
        if recorder is not None:
            recorder.record(stage=stage, metadata=metadata, screenshot=screenshot)

    def choose_trial_gift_order(
        self,
        floor: int,
        cards: list[dict[str, Any]],
        pick_count: int = 1,
        screenshot: Any = None,
    ) -> list[int] | None:
        engine = self._get_engine()
        if engine is None or not cards:
            return None

        request = {
            "floor": max(1, int(floor or 1)),
            "archetype": self.archetype,
            "owned_gifts": list(self.owned_gifts),
            "ledger": dict(self.trial_ledger),
            "choices": [
                {
                    "index": idx,
                    "gift_name": str(card.get("gift_name") or ""),
                    "gift_tier": int(card.get("gift_tier") or 2),
                    "trial_text": str(card.get("trial_text") or ""),
                }
                for idx, card in enumerate(cards)
            ],
        }
        try:
            result = engine.score_trial_choices(request)
        except Exception as exc:
            log.debug(f"Rust 苦难评估失败（回退旧逻辑）: {exc}")
            return None

        # 叠加持久化学习词条覆盖并执行自检防毒苦难纠偏
        ranked_items = list(result.get("ranked") or [])
        for item in ranked_items:
            idx = int(item.get("index", -1))
            if 0 <= idx < len(cards):
                extra = self.watchdog.extra_trial_penalty(str(cards[idx].get("trial_text") or ""))
                if extra > 0:
                    item["threat_penalty"] = float(item.get("threat_penalty") or 0.0) + extra
                    item["net_score"] = float(item.get("net_score") or 0.0) - extra
                    item["reason"] = f"[记忆避雷 +{extra:.0f}] {item.get('reason', '')}"
        ranked_items.sort(key=lambda it: (-float(it.get("net_score") or 0.0), int(it.get("index") or 0)))
        result = {**result, "ranked": ranked_items}
        if ranked_items:
            result["recommended_index"] = int(ranked_items[0]["index"])

        self.watchdog.hard_mode = bool(self.hard_mode)
        result, _ = self.watchdog.audit_trial_decision(request["floor"], cards, result)

        ranked = result.get("ranked") or []
        ordered_indices = [int(item["index"]) for item in ranked if 0 <= int(item["index"]) < len(cards)]
        if not ordered_indices:
            return None

        if ranked:
            top = ranked[0]
            log.info(
                f"Rust 专家推荐第 {request['floor']} 层饰品/苦难 #{top['index']} "
                f"({top.get('gift_name') or '未知'}): {top.get('reason', '')}"
            )
        self.record_stage(
            f"mirror_trial_f{request['floor']}",
            {"request": request, "result": result, "pick_count": pick_count},
            screenshot=screenshot,
        )
        return ordered_indices[: max(1, int(pick_count))]

    def record_picked_trial(
        self,
        gift_name: str,
        trial_text: str,
        *,
        floor: int = 1,
        has_trial: bool = False,
    ) -> None:
        cleaned_gift = gift_name.strip()
        if cleaned_gift and cleaned_gift not in self.owned_gifts:
            self.owned_gifts.append(cleaned_gift)

        engine = self._get_engine()
        if engine is None or not trial_text.strip():
            return
        try:
            effects = engine.parse_trial_effects(trial_text)
        except Exception:
            return

        before = dict(self.trial_ledger)
        for eff in effects:
            kind = eff.get("kind")
            val = int(eff.get("value") or 0)
            if kind in (
                "coin_power",
                "clash_power",
                "final_power",
                "base_power",
                "offense_level",
                "defense_level",
                "max_hp_pct",
                "damage_dealt_pct",
                "damage_taken_pct",
            ):
                self.trial_ledger[kind] += val
            elif kind == "revive":
                self.trial_ledger["revive_count"] += 1
            elif kind == "unbreakable_coins":
                self.trial_ledger["unbreakable_count"] += 1
        self.watchdog.audit_ledger_progression(floor, has_trial, before, self.trial_ledger)

    def choose_theme_pack(
        self,
        floor: int,
        hard_mode: bool,
        pack_names: list[str],
        legacy_weights: list[int],
        refreshes_left: int,
        preferred_threshold: int = 0,
        screenshot: Any = None,
    ) -> tuple[int, bool] | None:
        engine = self._get_engine()
        if engine is None or not pack_names:
            return None

        resolved_floor = max(1, int(floor or 1))
        request = {
            "floor": resolved_floor,
            "hard_mode": bool(hard_mode),
            "archetype": self.archetype,
            "owned_gifts": list(self.owned_gifts),
            "refreshes_left": max(0, int(refreshes_left)),
            "candidates": [
                {"index": idx, "name": str(name), "reward_gifts": []}
                for idx, name in enumerate(pack_names)
            ],
        }
        try:
            decision = engine.rank_theme_packs(request)
        except Exception as exc:
            log.debug(f"Rust 主题卡包评估失败（回退旧逻辑）: {exc}")
            return None

        ranked = decision.get("ranked") or []
        if not ranked:
            return None

        self.watchdog.hard_mode = bool(hard_mode)
        self.watchdog.audit_pack_decision(resolved_floor, pack_names, decision)

        rust_scores = {int(item["index"]): float(item["score"]) for item in ranked}
        rust_reasons = {int(item["index"]): str(item.get("reason") or "") for item in ranked}
        combined: list[tuple[float, int]] = []
        for idx, legacy_w in enumerate(legacy_weights):
            # 融合用户自定义卡包权重与 Rust 15 牢风险模型；叠加历史战损卡包黑名单惩罚与 OCR 未识别盲盒惩罚
            legacy_scale = 4.0 if resolved_floor >= 11 else 6.0
            learned_danger = self.watchdog.extra_pack_danger(pack_names[idx])
            raw_name = str(pack_names[idx] or "").strip().lower()
            unknown_penalty = 20.0 if (hard_mode and resolved_floor >= 6 and raw_name in {"", "unknown"}) else 0.0
            total = float(legacy_w) * legacy_scale + rust_scores.get(idx, 0.0) - learned_danger - unknown_penalty
            combined.append((total, idx))
        combined.sort(key=lambda pair: (-pair[0], pair[1]))

        best_score, best_idx = combined[0]
        max_legacy = max(legacy_weights) if legacy_weights else -99
        should_refresh = bool(decision.get("should_refresh", False)) and max_legacy < preferred_threshold
        if not should_refresh and refreshes_left > 0 and max_legacy < preferred_threshold and best_score < -18.0:
            should_refresh = True

        if not should_refresh and 0 <= best_idx < len(pack_names):
            self.current_pack_name = str(pack_names[best_idx])

        log.info(
            f"Rust 专家评估第 {resolved_floor} 层卡包：推荐 #{best_idx}「{pack_names[best_idx]}」"
            f"(综合分 {best_score:.1f}, 刷新={should_refresh}, {rust_reasons.get(best_idx, '')})"
        )
        self.record_stage(
            f"mirror_pack_f{resolved_floor}",
            {
                "request": request,
                "legacy_weights": list(legacy_weights),
                "decision": decision,
                "best_index": best_idx,
                "should_refresh": should_refresh,
            },
            screenshot=screenshot,
        )
        return best_idx, should_refresh

    def choose_shop_actions(
        self,
        floor: int,
        cost: int,
        shop_items: list[dict[str, Any]],
        refresh_cost: int = 80,
        free_refreshes: int = 0,
        screenshot: Any = None,
    ) -> dict[str, Any] | None:
        engine = self._get_engine()
        if engine is None:
            return None

        resolved_floor = max(1, int(floor or 1))
        state = {
            "floor": resolved_floor,
            "cost": max(0, int(cost)),
            "archetype": self.archetype,
            "owned_gifts": list(self.owned_gifts),
            "shop_items": list(shop_items),
            "refresh_cost": max(0, int(refresh_cost)),
            "free_refreshes": max(0, int(free_refreshes)),
        }
        try:
            plan = engine.plan_shop(state)
        except Exception as exc:
            log.debug(f"Rust 商店规划失败（回退旧逻辑）: {exc}")
            return None

        log.info(
            f"Rust 专家生成第 {resolved_floor} 层商店方案：阶段={plan.get('phase')}，"
            f"动作数={len(plan.get('actions') or [])}，预计余款={plan.get('remaining_cost')}"
        )
        self.record_stage(
            f"mirror_shop_f{resolved_floor}",
            {"state": state, "plan": plan},
            screenshot=screenshot,
        )
        return plan

    def choose_event_option(
        self,
        floor: int,
        options: list[dict[str, Any]],
        avg_hp_pct: float = 1.0,
        solo_mode: bool = False,
        screenshot: Any = None,
    ) -> int | None:
        engine = self._get_engine()
        if engine is None or not options:
            return None

        resolved_floor = max(1, int(floor or 1))
        request = {
            "floor": resolved_floor,
            "hard_mode": self.hard_mode,
            "archetype": self.archetype,
            "avg_hp_pct": max(0.05, min(1.0, float(avg_hp_pct))),
            "solo_mode": bool(solo_mode),
            "options": [
                {
                    "index": int(opt.get("index", idx)),
                    "text": str(opt.get("text") or ""),
                    "is_unknown": bool(opt.get("is_unknown", False)),
                }
                for idx, opt in enumerate(options)
            ],
        }
        try:
            result = engine.score_event_choices(request)
        except Exception as exc:
            log.debug(f"Rust 事件抉择失败（回退旧逻辑）: {exc}")
            return None

        rec_idx = int(result.get("recommended_index", 0))
        ranked = result.get("ranked") or []
        if ranked:
            log.info(f"Rust 专家建议第 {resolved_floor} 层事件选择 #{rec_idx}: {ranked[0].get('reason', '')}")
        self.record_stage(
            f"mirror_event_f{resolved_floor}",
            {"request": request, "result": result},
            screenshot=screenshot,
        )
        return rec_idx

    def choose_next_node(
        self,
        floor: int,
        nodes: list[dict[str, Any]],
        avg_hp_pct: float = 1.0,
        cost: int = 0,
        screenshot: Any = None,
    ) -> dict[str, Any] | None:
        engine = self._get_engine()
        if engine is None or not nodes:
            return None

        resolved_floor = max(1, int(floor or 1))
        request = {
            "floor": resolved_floor,
            "hard_mode": self.hard_mode,
            "avg_hp_pct": max(0.05, min(1.0, float(avg_hp_pct))),
            "cost": max(0, int(cost)),
            "ledger": dict(self.trial_ledger),
            "nodes": list(nodes),
        }
        try:
            decision = engine.plan_mirror_route(request)
        except Exception as exc:
            log.debug(f"Rust 路线规划失败（回退旧逻辑）: {exc}")
            return None

        log.info(
            f"Rust 专家第 {resolved_floor} 层路线建议：首选节点「{decision.get('recommended_node_id')}」，"
            f"前瞻路径={decision.get('best_path')}"
        )
        self.record_stage(
            f"mirror_route_f{resolved_floor}",
            {"request": request, "decision": decision},
            screenshot=screenshot,
        )
        return decision

    def on_battle_finished(
        self,
        *,
        floor: int,
        pre_alive: int | None,
        post_alive: int | None,
        elapsed_sec: float,
        screenshot: Any = None,
        async_coach: bool = True,
    ) -> dict[str, Any] | None:
        """战后核查：检测减员或卡顿并持久化，必要时后台触发 Gemini CLI 复盘。"""
        ev = self.watchdog.audit_battle_outcome(
            floor=max(1, int(floor or 1)),
            pack_name=self.current_pack_name,
            pre_alive=pre_alive,
            post_alive=post_alive,
            elapsed_sec=float(elapsed_sec),
            trial_ledger=self.trial_ledger,
        )
        if ev and ev.get("kind") == "battle_casualty":
            self.record_stage(
                f"battle_casualty_f{max(1, int(floor or 1))}",
                ev,
                screenshot=screenshot,
            )
            if self._coach is None:
                self._coach = GeminiCoach(learned_memory_path=self.memory_path)
            if async_coach:
                t = threading.Thread(
                    target=self._coach.analyze_anomaly,
                    args=(ev,),
                    kwargs={"learned_memory_path": self.memory_path},
                    daemon=True,
                )
                t.start()
            else:
                self._coach.analyze_anomaly(ev, learned_memory_path=self.memory_path)
        return ev

    def on_hidden_encounter(
        self,
        *,
        floor: int,
        avoided: bool,
        detail: str = "",
        screenshot: Any = None,
    ) -> dict[str, Any] | None:
        ev = self.watchdog.record_hidden_encounter(
            floor=max(1, int(floor or 11)),
            avoided=bool(avoided),
            detail=detail,
        )
        self.record_stage(
            f"hidden_encounter_f{max(1, int(floor or 11))}",
            {"avoided": bool(avoided), "detail": detail, "anomaly": ev},
            screenshot=screenshot,
        )
        return ev

    def on_extreme_battle_finished(
        self,
        *,
        floor: int,
        summary: dict[str, Any],
        screenshot: Any = None,
    ) -> dict[str, Any] | None:
        ev = self.watchdog.record_extreme_battle_summary(
            floor=max(1, int(floor or 11)),
            summary=summary,
        )
        self.record_stage(
            f"extreme_battle_f{max(1, int(floor or 11))}",
            {"summary": dict(summary), "anomaly": ev},
            screenshot=screenshot,
        )
        return ev


__all__ = ["MirrorExpertAdvisor", "count_alive_sinners_from_bar"]
