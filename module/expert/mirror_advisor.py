"""将 Rust 15 牢专家大脑（苦难避雷、主题卡包风控、自检持久化与 Gemini 教练复盘）接入实际镜牢流程。"""

from __future__ import annotations

import json
import os
import re
import threading
from itertools import combinations
from pathlib import Path
from typing import Any
from uuid import uuid4

from module.config import cfg
from module.expert import DEFAULT_KB_PATH, ExpertEngine
from module.expert.battle_telemetry import merge_battle
from module.expert.gemini_coach import GeminiCoach
from module.expert.health_gate import FloorHealthGate
from module.expert.noir_route import assess_offer, costly_final_pack, offer_priority, preboss_funds, track_offer
from module.expert.recorder import GameplayRecorder
from module.expert.self_audit import (
    DEFAULT_LEARNED_MEMORY_PATH,
    SelfAuditWatchdog,
    count_alive_sinners_from_bar,
)
from module.expert.trial_text import TrialMatch, complete_trial, enemy_level, level_total
from module.logger import log

_VALID_ARCHETYPES = frozenset(
    {"burn", "bleed", "tremor", "rupture", "sinking", "poise", "charge", "slash", "pierce", "blunt", "universal"}
)


_GIFT_DESC_MARKERS = (
    "拒绝饰品",
    "遭遇战奖励卡",
    "。",
    "（",
    "(",
    "%",
    "回合",
    "敌方",
    "友方",
    "使带有",
    "使目标",
    "使其",
    "攻击技能",
    "造成",
    "恢复",
    "触发",
    "通过阶层",
    "通过技能",
    "经费",
    "固定伤害",
    "若该",
    "关卡开始",
    "战斗开始",
)


def _normalize_archetype(raw: str | None) -> str:
    val = str(raw or "").strip().lower()
    return val if val in _VALID_ARCHETYPES else "universal"


def _battle_pack_title(name: str) -> str:
    """Only reconcile literal card/route pairs observed on the same floor."""
    return {"Customers": "Difficult Customers", "去海边激蟹": "去·海·边·激·蟹"}.get(name, name)


def _readable_pack_offer(name: str) -> bool:
    """Never promote an OCR fragment of the chain battle or ownership banners."""
    text = re.sub(r"\s+", "", str(name or "")).casefold()
    return len(text) >= 2 and not any(marker in text for marker in (
        "unknown", "chainbattle", "battle!", "warning", "长线战斗", "已持有", "选择主题卡包",
    ))


def _is_valid_gift_name(name: str) -> bool:
    """校验传入账本的 E.G.O 饰品名是否为有效名称，过滤效果描述 OCR 片段。"""
    cleaned = str(name or "").strip()
    if not cleaned or cleaned.isdigit() or len(cleaned) > 16 or re.search(r"\d+级.{0,8}(?:强度|层数)", cleaned):
        return False
    return not any(marker in cleaned for marker in _GIFT_DESC_MARKERS)


def _empty_trial_ledger() -> dict[str, int | float]:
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


def noir_trial_penalty(effects, ledger):
    """Penalize stacking enemy clash sources before the deep floors. Never credit unknown benefits."""
    # Weight repeated coin effects above two flat power increases in close offers.
    power = {"coin_power": 2.25, "base_power": 1, "clash_power": 1, "final_power": 1, "offense_level": 1 / 3}
    prior = sum(max(0, ledger.get(k, 0)) * weight for k, weight in power.items())
    added = sum(max(0, e.get("value") or 0) * power.get(e.get("kind"), 0) for e in effects)
    damage = sum(max(0, e.get("value") or 0) for e in effects if e.get("kind") == "damage_dealt_pct")
    # Long fights compound damage exposure. Limit the correction to less
    # than one point of base power, even late in a high-HP run.
    hp = sum(max(0, e.get("value") or 0) for e in effects if e.get("kind") == "max_hp_pct")
    exposure = (hp * min(1, max(0, ledger.get("damage_dealt_pct", 0)) / 100) * .12
                + damage * min(1, max(0, ledger.get("max_hp_pct", 0)) / 300) * .4)
    return added * (14 + min(10, prior)) + damage * (.5 if prior + added >= 3 else .2) + min(12, exposure)


def _relative_level_costs(choices):
    """Only compare complete enemy-level rows. Do not add levels to the observed offense ledger."""
    levels = {}
    for choice in choices:
        text = choice["trial_text"]
        level = enemy_level(text)
        if level is None:
            return {}
        levels[choice["index"]] = level
    # About the base planner's cost of one additional attack level.
    lowest = min(levels.values(), default=0)
    return {i: 3 * (value - lowest) for i, value in levels.items()}


def _best_trial_pair(result: dict[str, Any]) -> None:
    """Preserve learned penalties and audit overrides when comparing two-card offers."""
    ranked = result["ranked"]
    costs = {(i, j): cost for i, j, cost in result.get("pair_costs", [])}
    for i, j, burden in result.get("exposure_costs", []):
        costs[i, j] = costs.get((i, j), 0.) + burden
    if not costs or len(ranked) < 3:
        return

    def net(pair):
        a, b = pair
        key = tuple(sorted((a["index"], b["index"])))
        return a["net_score"] + b["net_score"] - costs.get(key, 0.0)

    best = max(combinations(ranked, 2), key=net)
    result.update(ranked=[*best, *(r for r in ranked if r not in best)],
                  recommended_index=best[0]["index"], pair_net_score=net(best))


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
        self.secondary_archetype: str | None = None
        self.hollow_farm = False
        self.hard_mode = bool(hard_mode)
        self._engine = engine
        self._engine_failed = False
        self.dual_farm = False
        self.noir_push = False
        self.noir_dyehouse = self._opening_roll_requested = False
        self.proven_reruns: set[tuple[int, str]] = set()
        self.final_event_timeouts: set[str] = set()
        self._recorder = recorder
        self.decision_ledger = None
        self.mass_revives: dict[tuple[int, str], int] = {}
        self.pack_retries: dict[tuple[int, str], int] = {}
        self.long_pack_floors: set[tuple[int, str]] = set()
        self.memory_path = Path(memory_path) if memory_path else DEFAULT_LEARNED_MEMORY_PATH
        self.watchdog = SelfAuditWatchdog(
            hard_mode=self.hard_mode,
            memory_path=self.memory_path,
            anomalies_dir=self.memory_path.parent / "anomalies",
        )
        self._coach = coach
        self.current_pack_name = ""
        self._kb_pack_rules: list[dict[str, Any]] | None = None
        self.last_health_halt: dict[str, Any] | None = None
        self.health_gate = FloorHealthGate()
        self._pending_extreme: dict[str, Any] | None = None
        self.reset()

    def reset(self) -> None:
        self.exhausted_s1: set[int] = set()
        self.last_floor_retries: list[list[int]] = []
        self.last_loss_boards: list[dict] = []
        self.trial_ledger = _empty_trial_ledger()
        self._level_page: tuple[int, dict[str, tuple[int | None, bool]], list[int]] | None = None
        self.owned_gifts: list[str] = []
        self.current_pack_name = ""
        self.confirmed_pack: tuple[int, str] | None = None
        self.last_health_halt = None
        self._pending_extreme = None
        self._pending_boss_drop: tuple[int, str] | None = None
        if hasattr(self, "health_gate"):
            self.health_gate.reset_floor(1)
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

    def _dual_route(self):
        return (self.archetype, self.secondary_archetype) in (("bleed", "charge"), ("charge", "tremor"))

    def _high_trial(self, floor: int, text: str) -> TrialMatch | None:
        if self.hard_mode and self._dual_route():
            return complete_trial(floor, text)
        return None

    def _trial_gift_name(self, name: str, text: str) -> str:
        """Verify the observed Cairn title error against the gift section only."""
        if not (self.hollow_farm and self.hard_mode and self.archetype == "poise" and name == "石家"):
            return name
        lines = [line.strip() for line in text.splitlines()]
        if lines[:1] == ["已持有"]:
            lines = lines[1:]
        if (lines[:2] != ["获得E.G.O饰品", name] or lines.count("获得E.G.O饰品") != 1
                or lines.count("追加的苦难") > 1):
            return name
        # The shorter trial layout cuts the second effect off at the
        # strength increase. Pure gift cards also show the count and cap.
        trial = "追加的苦难" in lines
        end = lines.index("追加的苦难") if trial else len(lines)
        if trial and not any(lines[end+1:]):
            return name
        body = "".join(lines[2:end])
        pattern = (r"友方单位通过技能效果获得的%?呼吸法强度变为1\.5倍。"
                   r"若友方单位使用了怠[情惰]技能击杀了敌方单位，则下回合开始时使其增加2级%?呼吸法强度")
        if not trial:
            pattern += r"并获得2层呼吸法。（每回合最多1次）"
        return "石冢" if re.fullmatch(pattern, body) else name

    def choose_trial_gift_order(
        self,
        floor: int,
        cards: list[dict[str, Any]],
        pick_count: int = 1,
        screenshot: Any = None,
    ) -> list[int] | None:
        self._level_page = None
        engine = self._get_engine()
        if engine is None or not cards:
            return None

        request = {
            "floor": max(1, int(floor or 1)),
            "archetype": self.archetype,
            "secondary_archetype": self.secondary_archetype,
            "hollow_farm": self.hollow_farm,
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
        if (self.noir_push and self.hard_mode and not self.dual_farm and not self.hollow_farm
                and (self.archetype, self.secondary_archetype) == ("charge", "tremor")):
            request["noir_push"] = True
        # Avoid making a card with a truncated description look safer than a
        # neighbor whose risk could be reconstructed. Score the whole board alike.
        choices = request["choices"]
        printed_tier = None
        if self.hard_mode and self._dual_route() and not self.hollow_farm and pick_count == 1:
            from module.expert.gift_routes import visible_reward_tier

            printed_tier = visible_reward_tier(cards, screenshot, self.owned_gifts)
            if printed_tier is not None:
                for choice in choices:
                    choice["gift_tier"] = printed_tier
        corrected = []
        for choice in choices:
            raw, name = choice["trial_text"], choice["gift_name"]
            verified = self._trial_gift_name(name, raw)
            if verified != name:
                # The native owned-badge check compares the third line to
                # gift_name. Keep them identical without rewriting any trial.
                corrected.append(dict(index=choice["index"], raw=raw))
                choice.update(gift_name=verified, trial_text=raw.replace(name, verified, 1))
        header_reads = []
        if (self.hard_mode and self._dual_route() and not self.dual_farm and not self.hollow_farm
                and pick_count == 2 and 1 <= floor <= 6):
            from module.expert.trial_text import clipped_header_index

            clipped = clipped_header_index(choices)
            if clipped is not None:
                raw = choices[clipped]["trial_text"]
                header_reads.append(dict(index=clipped, raw=raw))
                choices[clipped]["trial_text"] = raw.replace("追加的苦", "追加的苦难", 1)
        matches = [self._high_trial(floor, c["trial_text"]) for c in choices]
        evidence = []
        if all(matches) and len({m.boss_hp_pct for m in matches if m}) == 1:
            for choice, match in zip(choices, matches):
                evidence.append(dict(code=match.code, raw=choice["trial_text"], boss_hp_pct=match.boss_hp_pct))
                choice["trial_text"] = match.text
        try:
            result = engine.score_trial_choices(request)
        except Exception as exc:
            log.debug(f"Rust 苦难评估失败（回退旧逻辑）: {exc}")
            return None

        calibrated = self.hard_mode and self._dual_route()
        level_costs = {}
        noir_costs = {}
        effects = []
        if calibrated and (self.archetype == "charge" or any("追加的苦" in c["trial_text"] for c in choices)):
            try:
                # Preserve card order. Memory, Noir pressure and pair costs
                # must all refer to the same parsed enemy modifiers.
                effects = [engine.parse_trial_effects(c["trial_text"]) for c in choices]
                if self.archetype == "charge":
                    noir_costs = {i: noir_trial_penalty(rows, self.trial_ledger) for i, rows in enumerate(effects)}
                    level_costs = _relative_level_costs(choices)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                effects = []
                noir_costs = {}
        # A learned cost must never mask a native zero on a lethal trial.
        self.watchdog.hard_mode = bool(self.hard_mode)
        result, _ = self.watchdog.audit_trial_decision(request["floor"], cards, result)
        ranked_items = list(result.get("ranked") or [])
        for item in ranked_items:
            idx = int(item.get("index", -1))
            if 0 <= idx < len(cards):
                if calibrated:
                    raw, extra = self.watchdog.calibrated_trial_penalty(
                        choices[idx]["trial_text"], float(item.get("threat_penalty") or 0),
                        effects=effects[idx] if effects else None)
                    item.update(memory_raw=raw, memory_applied=round(extra, 3))
                else:
                    extra = self.watchdog.extra_trial_penalty(str(cards[idx].get("trial_text") or ""))
                cost = level_costs.get(idx, 0)
                if level_costs:
                    item["level_cost"] = cost
                risk = noir_costs.get(idx, 0.0)
                total = cost + risk + extra
                if total:
                    item["threat_penalty"] = float(item.get("threat_penalty") or 0.0) + total
                    item["net_score"] = float(item.get("net_score") or 0.0) - total
                    reasons = (("记忆避雷", extra), ("充震拼点与伤害风险", risk), ("敌方等级差惩罚", cost))
                    prefix = "".join(f"[{name} +{value:.2f}] " for name, value in reasons if value)
                    item["reason"] = prefix + str(item.get("reason", ""))
        ranked_items.sort(key=lambda it: (-float(it.get("net_score") or 0.0), int(it.get("index") or 0)))
        result = {**result, "ranked": ranked_items}
        if ranked_items:
            result["recommended_index"] = int(ranked_items[0]["index"])

        if pick_count == 2:
            if (effects and all(effects) and not self.dual_farm
                    and all("追加的苦难" in c["trial_text"] for c in choices)):
                from module.expert.trial_text import pair_exposure
                try:
                    result["exposure_costs"] = pair_exposure(effects, self.trial_ledger, floor)
                except (AttributeError, TypeError, ValueError, RuntimeError):
                    # Incomplete native perception retains the original pair ranking.
                    pass
            _best_trial_pair(result)
        if calibrated and self.dual_farm and not self.hollow_farm and 1 <= floor <= 4 and ranked_items:
            from module.expert import hard_farm

            noir = self.archetype == "charge"
            hard_farm.apply_recipe_priority(result, self.owned_gifts, pick_count, noir=noir)
            if pick_count == 2 and hard_farm.complete_pair_page(floor, choices, effects):
                hard_farm.compare_farm_pairs(result, choices, effects, self.trial_ledger, self.owned_gifts,
                                             floor, noir=noir, pressure=noir_trial_penalty)

        if calibrated and not self.dual_farm and not self.hollow_farm and pick_count == 1:
            from module.expert.gift_routes import free_gift_tie

            if winner := free_gift_tie(ranked_items, choices, self.owned_gifts):
                original = ranked_items[0]["gift_name"]
                winner["reason"] = f"[免费同分，优先团队收益，原首选{original}] " + str(winner.get("reason", ""))
                result.update(ranked=[winner, *(row for row in ranked_items if row is not winner)],
                              recommended_index=winner["index"], free_gift_priority=winner["gift_name"])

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
            {"request": request, "result": result, "pick_count": pick_count,
             **({"visible_reward_tier": printed_tier} if printed_tier is not None else {}),
             **({"gift_title_reads": corrected} if corrected else {}),
             **({"trial_header_reads": header_reads} if header_reads else {}),
             **({"catalog_matches": evidence} if evidence else {})},
            screenshot=screenshot,
        )
        # Bind each confirmation to the raw card, including an independently
        # repaired header. Recommendations never count as selections.
        farm_page = self.dual_farm and not self.noir_push and "farm_pressure_guard" in result
        if (self.decision_ledger is not None and calibrated and not self.hollow_farm and pick_count == 2
                and (farm_page or (not self.dual_farm and len(cards) == 4 and 1 <= floor <= 14))):
            repaired = {r["index"] for r in header_reads}
            levels = {str(card.get("trial_text") or ""): (enemy_level(choices[i]["trial_text"]), i in repaired)
                      for i, card in enumerate(cards)}
            if len(levels) == len(cards) and all(v for v, _ in levels.values()):
                self._level_page = floor, levels, []
        return ordered_indices[: max(1, int(pick_count))]

    def record_picked_trial(
        self,
        gift_name: str,
        trial_text: str,
        *,
        floor: int = 1,
        has_trial: bool = False,
    ) -> None:
        if self._level_page and self.decision_ledger is not None:
            page, candidates, picked = self._level_page
            value, repaired = candidates.pop(trial_text, (None, False))
            if page != floor or not value or not (has_trial or repaired) or len(picked) >= 2:
                if len(picked) == 2:
                    self.decision_ledger.record(page, "trial_levels", levels=[])
                self._level_page = None
            else:
                picked.append(value)
                if len(picked) == 2:
                    self.decision_ledger.record(page, "trial_levels", levels=picked.copy())
        cleaned_gift = self._trial_gift_name(gift_name.strip(), trial_text)
        if _is_valid_gift_name(cleaned_gift) and cleaned_gift not in self.owned_gifts:
            self.owned_gifts.append(cleaned_gift)

        engine = self._get_engine()
        if engine is None or not trial_text.strip():
            return
        match = self._high_trial(floor, trial_text) if has_trial else None
        try:
            effects = engine.parse_trial_effects(match.text if match else trial_text)
        except Exception:
            return

        before = dict(self.trial_ledger)
        if match and effects:
            self.trial_ledger["boss_hp_pct"] = before.get("boss_hp_pct", 0) + match.boss_hp_pct
        for eff in effects:
            kind = eff.get("kind")
            value = eff.get("value") or 0
            val = float(value) if kind in ("damage_dealt_pct", "damage_taken_pct", "max_hp_pct") else int(value)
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

    def _recent_pack_results(self, resolved_floor: int) -> dict[str, str]:
        recent = {}
        for result in (getattr(self.watchdog, "memory", {}).get("extreme_battles") or []):
            if (isinstance(result, dict) and result.get("floor") == resolved_floor
                    and result.get("archetype") == self.archetype and isinstance(result.get("pack_name"), str)
                    and result.get("outcome") in ("defeat", "victory")):
                recent[_battle_pack_title(result["pack_name"])] = result["outcome"]
        return recent

    def upgrade_route_reserve(self, floor: int) -> int:
        """Keep the watch budget only while a healthy next-floor route is still possible."""
        from module.expert.noir_route import upgrade_budget

        if (not self.noir_push or not self.hard_mode or self.dual_farm or self.hollow_farm
                or (self.archetype, self.secondary_archetype) != ("charge", "tremor")
                or self.watchdog.memory.get("needs_shop_revive")):
            return 0
        name = "时间杀人时间复刻"
        key = floor + 1, name
        if (self.mass_revives.get(key) or self.pack_retries.get(key) or key in self.long_pack_floors
                or self._recent_pack_results(floor + 1).get(name) == "defeat"):
            return 0
        return upgrade_budget(floor, self.confirmed_pack, self.owned_gifts,
                              getattr(self.decision_ledger, "floors", {}).get(floor, {}),
                              self._lookup_pack_rule(name), self.watchdog.extra_pack_danger(name))

    def choose_theme_pack(
        self,
        floor: int,
        hard_mode: bool,
        pack_names: list[str],
        legacy_weights: list[int],
        refreshes_left: int,
        preferred_threshold: int = 0,
        screenshot: Any = None,
        *,
        pack_rewards: list[list[dict[str, Any]]] | None = None,
        secondary_reward_system: str | None = None,
        paired_time: bool = False,
        opening_roll: bool = False,
    ) -> tuple[int, bool] | None:
        engine = self._get_engine()
        if engine is None or not pack_names:
            return None

        resolved_floor = max(1, int(floor or 1))
        request = {
            "floor": resolved_floor,
            "hard_mode": bool(hard_mode),
            "archetype": self.archetype,
            "secondary_archetype": self.secondary_archetype,
            "owned_gifts": list(self.owned_gifts),
            "refreshes_left": max(0, int(refreshes_left)),
            "candidates": [
                {"index": idx, "name": str(name), "reward_gifts": []}
                for idx, name in enumerate(pack_names)
            ],
        }
        if (self.dual_farm and hard_mode and self._dual_route() and 1 <= resolved_floor <= 5
                and pack_rewards and len(pack_rewards) == len(pack_names) == len(legacy_weights) == 5
                and secondary_reward_system == self.secondary_archetype):
            from module.expert.gift_routes import missing_pack_materials

            missing = missing_pack_materials(self.owned_gifts, pack_rewards, noir=self.archetype == "charge", farm=True)
            for i, names in enumerate(missing):
                rule = self._lookup_pack_rule(pack_names[i])
                if (names and legacy_weights[i] in (-5, 0) and rule and rule.get("lethal_unbreakable") is False
                        and rule.get("min_safe_floor", 99) <= resolved_floor <= rule.get("max_safe_floor", 0)
                        and rule["base_danger"] <= 10 and not self.watchdog.extra_pack_danger(pack_names[i])):
                    request["candidates"][i]["reward_gifts"] = names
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
        noir = hard_mode and self.archetype == "charge" and self.secondary_archetype == "tremor"
        from module.expert import noir_route

        noir_scores, farm_costs = [], []
        recent = self._recent_pack_results(resolved_floor) if hard_mode and (resolved_floor >= 11 or noir) else {}
        dyehouse_push = (noir and self.noir_push and self.noir_dyehouse and not self.dual_farm
                         and not self.hollow_farm and secondary_reward_system == "tremor"
                         and not self.watchdog.memory.get("needs_shop_revive"))
        neutral_final = (noir and self.noir_push and not self.dual_farm and not self.hollow_farm
                         and resolved_floor == 15 and len(pack_names) == len(legacy_weights) == 5
                         and preferred_threshold == 0 and all(w == -5 for w in legacy_weights))
        # The -5 fallback is neutral while deciding whether to refresh. On
        # a forced all-negative page that would penalize -3 more than -5.
        # Compare risk first, then use the actual weights to break ties.
        forced_avoid = (hard_mode and not request["refreshes_left"] and bool(legacy_weights)
                        and min(legacy_weights) <= -5 < max(legacy_weights) < 0)
        for idx, legacy_w in enumerate(legacy_weights):
            # 融合用户自定义卡包权重与 Rust 15 牢风险模型；默认未知权重 -5 视为中立 0，避免把安全包拖到刷新线以下
            legacy_scale = 4.0 if resolved_floor >= 11 else 6.0
            if legacy_w == -5 or (forced_avoid and legacy_w > -5):
                legacy_delta = 0.0
            elif legacy_w < -5:
                legacy_delta = float(legacy_w + 5) * legacy_scale
            else:
                legacy_delta = float(legacy_w) * legacy_scale
            if (paired_time and hard_mode and resolved_floor == 5 and self.dual_farm and self._dual_route()
                    and not self.hollow_farm and legacy_w == -5 and pack_names[idx] == "时间杀人时间"
                    and len(pack_names) == 5 and pack_names.count(pack_names[idx]) == 1
                    and pack_names.count("时间杀人时间复刻") == 1):
                learned_danger = self.watchdog.extra_pack_danger(pack_names[idx], paired_time=True)
            else:
                learned_danger = self.watchdog.extra_pack_danger(pack_names[idx])
            raw_name = str(pack_names[idx] or "").strip().lower()
            unknown_penalty = 10.0 if (hard_mode and resolved_floor >= 6 and raw_name in {"", "unknown"}) else 0.0
            early_bonus = 0.0
            if resolved_floor <= 5 and raw_name:
                base_danger = self._lookup_pack_base_danger(pack_names[idx])
                # Later-floor losses are shared across teams and difficulties.
                # Retain a tie-break cost, but do not let that history push a
                # known low-risk farm offer below the refresh line by itself.
                if hard_mode and base_danger is not None and base_danger <= 10.0:
                    learned_danger = min(learned_danger, max(0.0, 18.0 - base_danger))
                if base_danger is None or base_danger <= 10.0:
                    early_synergy_tokens = ("地狱鸡", "当斩", "渗出的", "凤皇", "地震",
                                            "电闪雷鸣", "经验", "动力", "工坊", "情感")
                    if any(tok in raw_name for tok in early_synergy_tokens):
                        early_bonus = 4.0
            total = legacy_delta + rust_scores.get(idx, 0.0) + early_bonus - learned_danger - unknown_penalty
            if (self.dual_farm and hard_mode and not self.hollow_farm and self._dual_route()
                    and resolved_floor == 5 and legacy_w in (-5, 0) and len(pack_names) == 5
                    and pack_names.count(pack_names[idx]) == 1 and (5, pack_names[idx]) in self.long_pack_floors):
                total -= 7  # One gift tier for a real full-budget boss retry; no inferred defeat.
                farm_costs.append(dict(index=idx, cost=7))
            late_cost = wipe_cost = 0.
            if noir and resolved_floor == 15 and legacy_w == -5 and max(legacy_weights) <= 0:
                late_cost = noir_route.final_cost(pack_names[idx], self.pack_retries, self.long_pack_floors,
                                                  learned_danger, rust_scores.get(idx, -999))
                if neutral_final and self._lookup_pack_rule(pack_names[idx]) is None:
                    wipe_cost = noir_route.index_wipe_cost(pack_names[idx], learned_danger, late_cost, recent)
                total -= late_cost + wipe_cost
            combined.append((total, idx))
            if noir and resolved_floor >= 14 and idx < 5:
                # Preserve the displayed order and the pre-review risk. Subsequent
                # postmortems can change the learned cost for the very same page.
                noir_scores.append(dict(base=rust_scores.get(idx), history=learned_danger, total=total,
                                        timeout_cost=late_cost, wipe_cost=wipe_cost,
                                        costly=costly_final_pack(resolved_floor, pack_names[idx])))
        # An emblem is not a named gift or evidence of a recipe ingredient.
        # Keep it outside the Rust name lookup. It can only resolve a tie,
        # never cancel a refresh or offset a risk or user preference penalty.
        priority = [(0, 0)] * len(pack_names)
        if hard_mode and resolved_floor >= 6 and pack_rewards and len(pack_rewards) == len(pack_names):
            for idx, offers in enumerate(pack_rewards):
                missing = [o["system"] for o in offers if o.get("owned") is False and o.get("system")]
                primary = missing.count(self.archetype)
                secondary = missing.count(secondary_reward_system) if secondary_reward_system != self.archetype else 0
                priority[idx] = (primary, secondary)
        # Break score ties only. A defeat on another floor or another
        # archetype, or a controller timeout, says nothing about this offer.
        def safety_key(pair):
            score, idx = pair
            known = hard_mode and resolved_floor >= 6 and self._lookup_pack_base_danger(pack_names[idx]) is not None
            lost = recent.get(_battle_pack_title(pack_names[idx])) == "defeat"
            costly = forced_avoid and (lost or (resolved_floor, pack_names[idx]) in self.mass_revives)
            return (-score, costly, -legacy_weights[idx],
                    noir and (lost or costly_final_pack(resolved_floor, pack_names[idx])), not known, lost)

        def rank_key(pair):
            primary, secondary = priority[pair[1]]
            return (*safety_key(pair), -primary, -secondary, pair[1])

        combined.sort(key=rank_key)

        best_score, best_idx = combined[0]
        # A neutral legacy weight must not veto a refresh after a near wipe.
        # Never promote a lower-scoring pack or override a positive preference.
        initial_weight = legacy_weights[best_idx]
        revive_cost = self.mass_revives.get((resolved_floor, pack_names[best_idx]), 0) if hard_mode else 0
        retry_risk = False
        if resolved_floor >= 11 and revive_cost and initial_weight in (-5, 0):
            peers = [i for score, i in combined if score == best_score and legacy_weights[i] in (-5, 0)
                     and (resolved_floor, pack_names[i]) not in self.mass_revives
                     and recent.get(_battle_pack_title(pack_names[i])) != "defeat"
                     and str(pack_names[i]).strip().lower() not in ("", "unknown")]
            proven = [i for i in peers if recent.get(_battle_pack_title(pack_names[i])) == "victory"]
            if proven:
                best_idx = proven[0]
            elif refreshes_left > 0 and decision.get("should_refresh") is True:
                retry_risk = True
            elif peers:
                best_idx = peers[0]
            log.info(f"第 {resolved_floor} 层原首选上次复活花费 {revive_cost}，复核同分卡包和刷新次数")
        max_legacy = max(legacy_weights) if legacy_weights else -99
        if hard_mode and resolved_floor >= 6:
            floor_mult = 1.0 + 0.16 * max(0, resolved_floor - 5)
            best_base = self._lookup_pack_base_danger(pack_names[best_idx]) if 0 <= best_idx < len(pack_names) else None
            should_refresh = bool(
                refreshes_left > 0
                and (retry_risk or (best_base is not None and best_base >= 22.0)
                     or (initial_weight < preferred_threshold and best_score < -(21.0 * floor_mult)))
            )
            # On F10 the 22-point refresh threshold also catches the last
            # in-range offers. Keep a neutral one after escaping a page
            # outside the safe range, without overriding learned penalties.
            if (should_refresh and resolved_floor == 10 and best_base == 22.0
                    and initial_weight == -5 and max_legacy <= 0 and preferred_threshold == 0
                    and not revive_cost and best_score >= -best_base * floor_mult
                    and self._back_in_pack_range(resolved_floor, pack_names, best_idx, refreshes_left)):
                should_refresh = False
        else:
            should_refresh = bool(decision.get("should_refresh", False)) and max_legacy < preferred_threshold
            if not should_refresh and refreshes_left > 0 and max_legacy < preferred_threshold and best_score < -18.0:
                should_refresh = True

        # Consult battle history only on a forced, neutral tie. Leave the
        # regular risk score, explicit preferences and refresh decision intact.
        original = best_idx
        if (hard_mode and resolved_floor >= 11 and not request["refreshes_left"]
                and legacy_weights[original] in (-5, 0)
                and self.pack_retries.get((resolved_floor, pack_names[original]), 0) > 0):
            for score, i in combined:
                key = resolved_floor, pack_names[i]
                if (score == best_score and legacy_weights[i] == legacy_weights[original]
                        and self.pack_retries.get(key) == 0 and key not in self.mass_revives
                        and recent.get(_battle_pack_title(pack_names[i])) != "defeat"):
                    best_idx = i
                    log.info(f"第 {resolved_floor} 层同分，避开上次多次重试或重试后超时的「{pack_names[original]}」，"
                             f"选用曾无重试过关的「{pack_names[i]}」")
                    break

        # Keep the engine's danger and refresh calculations independent of
        # the image match. A visible ingredient cannot pay down battle risk.
        materials = []
        retry_choice = best_idx
        if (hard_mode and self._dual_route()
                and secondary_reward_system == self.secondary_archetype and pack_rewards
                and len(pack_rewards) == len(pack_names) == 5):
            from module.expert.gift_routes import missing_pack_materials

            materials = missing_pack_materials(self.owned_gifts, pack_rewards, noir=self.archetype == "charge",
                                               farm=self.dual_farm and 1 <= resolved_floor <= 5)
            if not should_refresh and original == best_idx and not revive_cost and any(materials):
                danger = {int(item["index"]): item.get("danger_penalty") for item in ranked}
                baseline = safety_key((best_score, best_idx))
                best_count = len(materials[best_idx])
                for pair in combined:
                    idx = pair[1]
                    key = resolved_floor, pack_names[idx]
                    if (len(materials[idx]) <= best_count or safety_key(pair) != baseline
                            or danger.get(idx) is None or danger[idx] != danger.get(original)
                            or not _readable_pack_offer(pack_names[idx])
                            or key in self.mass_revives or self.pack_retries.get(key, 0) > 0):
                        continue
                    best_idx, best_count = idx, len(materials[idx])

        # Only a forced, neutral tie between equally rated packs is eligible.
        # Repeated full budgets on BOTH adjacent floors are a time cost, not
        # evidence of defeat. A clean clear on this floor takes precedence.
        timed_choice = best_idx
        if (noir and self.noir_push and not self.dual_farm and not self.hollow_farm
                and resolved_floor == 15 and not request["refreshes_left"] and not should_refresh
                and len(pack_names) == len(legacy_weights) == 5 and all(w == -5 for w in legacy_weights)
                and best_idx == original and not any(materials) and not any(any(p) for p in priority)
                and self.final_event_timeouts):
            baseline = safety_key((best_score, best_idx))
            peers = [idx for score, idx in combined if safety_key((score, idx)) == baseline
                     and rust_scores.get(idx) == rust_scores.get(best_idx) and _readable_pack_offer(pack_names[idx])]
            best_idx = noir_route.final_victory_tie(
                pack_names, best_idx, peers, ranked, recent, self.final_event_timeouts,
                self.long_pack_floors, self.pack_retries, self.mass_revives,
            )
        if (hard_mode and self._dual_route()
                and 12 <= resolved_floor <= 14 and not request["refreshes_left"] and not should_refresh
                and legacy_weights[best_idx] == -5 and best_idx == retry_choice == original
                and self.pack_retries.get((resolved_floor, pack_names[best_idx])) != 0
                and recent.get(_battle_pack_title(pack_names[best_idx])) != "victory"
                and all((f, pack_names[best_idx]) in self.long_pack_floors
                        for f in (resolved_floor - 1, resolved_floor + 1))):
            baseline = safety_key((best_score, best_idx))
            danger = {int(item["index"]): item.get("danger_penalty") for item in ranked}
            for pair in combined:
                idx = pair[1]
                name = pack_names[idx]
                key = resolved_floor, name
                if (safety_key(pair) != baseline or danger.get(idx) is None or danger[idx] != danger.get(best_idx)
                        or not _readable_pack_offer(name) or name in ("血味", "仲春夜之梦")
                        or key in self.mass_revives or self.pack_retries.get(key, 0) > 0
                        or recent.get(_battle_pack_title(name)) == "defeat"
                        or any((f, name) in self.long_pack_floors for f in range(resolved_floor-1, resolved_floor+2))):
                    continue
                best_idx = idx
                break

        # A free reroll also discards the whole offer. A verified route can keep
        # a neutral page, but cannot undo a more specific existing safety decision.
        target = {}
        if (noir and self.noir_dyehouse and resolved_floor == 1 and not self.hollow_farm
                and self.dual_farm != self.noir_push and secondary_reward_system == "tremor"
                and not should_refresh and not revive_cost and preferred_threshold == 0 and original == best_idx):
            peers = [idx for score, idx in combined if safety_key((score, idx)) == safety_key(combined[0])
                     and rust_scores.get(idx) == rust_scores.get(original)
                     and not self.pack_retries.get((1, pack_names[idx])) and (1, pack_names[idx]) not in self.mass_revives]
            full = opening_roll and not self._opening_roll_requested and refreshes_left == (3 if self.dual_farm else 5)
            best_idx, should_refresh = noir_route.dyehouse_opening(
                pack_names, legacy_weights, original, pack_rewards, peers, full,
            )
            if should_refresh or best_idx != original:
                target["dyehouse_opening"] = "refresh" if should_refresh else "blunt_tie"
                self._opening_roll_requested |= should_refresh
        if (hard_mode and self.dual_farm and not self.hollow_farm and self._dual_route()
                and resolved_floor == 4 and preferred_threshold == 0 and not should_refresh):
            from module.expert.hard_farm import refresh_amber

            if refresh_amber(pack_names, legacy_weights, best_idx, best_score, request["refreshes_left"],
                             materials, self.owned_gifts, noir=noir):
                should_refresh = True
                target["farm_refresh_reason"] = "amber_duration"
                log.info("困五第四层首选黄昏且没有成型材料，使用剩余刷新寻找较短路线")
        checks = {n: "safety_or_preference" for n in pack_names if noir and track_offer(n)}
        funds = preboss_funds(self.decision_ledger, resolved_floor) if checks else None
        if (noir and resolved_floor >= 6 and preferred_threshold == 0 and max_legacy <= 0
                and original == best_idx == retry_choice == timed_choice and not revive_cost
                and len(pack_names) == len(legacy_weights) == 5 and not retry_risk
                and (resolved_floor >= 11 or not self.watchdog.memory.get("needs_shop_revive"))):
            for score, idx in sorted(combined, key=lambda p: (-p[0], offer_priority(pack_names[p[1]]))):
                name = pack_names[idx]
                if name not in checks:
                    continue
                key = resolved_floor, name
                past = recent.get(_battle_pack_title(name))
                if (legacy_weights[idx] != -5 or past == "defeat" or self.mass_revives.get(key)
                        or self.pack_retries.get(key) or key in self.long_pack_floors or pack_names.count(name) != 1):
                    checks[name] = "history_or_weight"
                    continue
                learned = self.watchdog.extra_pack_danger(name)
                proven = past == "victory" or (past is None and key in self.proven_reruns)
                goal, reason = assess_offer(resolved_floor, name, self.owned_gifts, funds,
                                            self._lookup_pack_rule(name), learned, proven=proven,
                                            dyehouse_push=dyehouse_push)
                if not goal:
                    checks[name] = reason
                    continue
                if self.watchdog.memory.get("needs_shop_revive") and name not in ("仲春夜之梦2", "精灵童话"):
                    checks[name] = "revive"
                    continue
                # Prior penalties are shared by all teams. Apply a bounded part only
                # to a funded recipe opportunity, without changing stored history.
                adjusted = score + learned - min(6, learned / 10)
                # Cap this missing combat gift at the existing watch opportunity value.
                credit = 15. if goal == "再来一杯！" else noir_route.recipe_credit(name, self.owned_gifts, proven)
                if credit and legacy_weights[best_idx] == -5:
                    adjusted += credit
                if adjusted < best_score or (not should_refresh and adjusted == best_score and idx != best_idx):
                    checks[name] = "lower_score"
                    continue
                checks[name] = "keep"
                best_idx, best_score, should_refresh = idx, adjusted, False
                target = dict(noir_goal=goal, pack_funds=funds, history_cost=learned, recipe_credit=credit)
                break
        # F15: a tied Forest was discarded with two rolls left. Every card
        # on the following page cost 220.7. A recorded victory alone is insufficient.
        forest = "绽放的绿林"
        can_hold = (should_refresh and neutral_final and 1 <= request["refreshes_left"] <= 4
                    and not revive_cost and not retry_risk and not any(materials)
                    and secondary_reward_system == "tremor" and not self.watchdog.memory.get("needs_shop_revive")
                    and all(pair == (0, 0) for pair in priority))
        if (can_hold and pack_names.count(forest) == 1 and recent.get(forest) == "victory"
                and (15, forest) not in self.mass_revives and not self.pack_retries.get((15, forest))
                and (15, forest) not in self.long_pack_floors and not self.watchdog.extra_pack_danger(forest)):
            idx = pack_names.index(forest)
            prior = getattr(self.decision_ledger, "prior_noir_final", None)
            if (callable(prior) and noir_route.FOREST_CORES.issubset(self.owned_gifts)
                    and self._lookup_pack_rule(forest) is None and self._lookup_pack_rule(pack_names[best_idx]) is None
                    and rust_scores.get(idx) == best_score == rust_scores.get(best_idx)
                    and sum(score == best_score for score, _ in combined) >= 2
                    and noir_route.advanced_final_page(self.decision_ledger, pack_names, request["refreshes_left"])):
                levels = level_total(list(self.decision_ledger.floors.values()))
                ref = prior(forest) if levels is not None else None
                if (ref and len(ref) == 3 and type(ref[2]) is int and levels <= ref[2] <= 56
                        and noir_route.comparable_final(self.trial_ledger, ref[1])):
                    target.update(final_reference=ref[0], final_levels=[levels, ref[2]])
                    best_idx, should_refresh = idx, False
                    log.info("第 15 层绿林与首选风险同分，核实上次三波通关及本局苦难后保留当前页")
        name = pack_names[best_idx]
        if (can_hold and should_refresh and request["refreshes_left"] == 1 and len(materials) == 5
                and noir_route.FOREST_CORES.issubset(self.owned_gifts) and best_idx == original
                and _readable_pack_offer(name) and self._lookup_pack_rule(name) is None
                and rust_scores.get(best_idx) == best_score and recent.get(_battle_pack_title(name)) != "defeat"
                and (15, name) not in self.long_pack_floors and not self.pack_retries.get((15, name))
                and name not in self.final_event_timeouts
                and noir_route.repeated_final_offer(self.decision_ledger, pack_names, best_idx, best_score)):
            should_refresh = False
            target["held_repeat"] = name
            log.info(f"第 15 层四次刷新风险未改善，保留连续两页同分首选「{name}」")
        if (can_hold and should_refresh and dyehouse_push and best_idx == original == timed_choice == retry_choice
                and rust_scores.get(best_idx) == best_score and name not in self.final_event_timeouts
                and (15, name) not in self.long_pack_floors and (15, name) not in self.mass_revives
                and not self.pack_retries.get((15, name)) and _readable_pack_offer(name)
                and noir_route.hold_final(name, pack_names, self.owned_gifts, recent.get(_battle_pack_title(name)),
                                          self.watchdog.extra_pack_danger(name), self._lookup_pack_rule(name))):
            should_refresh = False
            target["held_safe"] = name
            log.info(f"第 15 层保留当前首选「{name}」，停止刷新")
        if checks:
            target.update(noir_checks=checks, pack_funds=funds)
        if noir_scores:
            target["noir_scores"] = noir_scores
        duration_note = {"farm_boss_costs": farm_costs} if farm_costs else {}
        if timed_choice != best_idx and not target.keys() & {"noir_goal", "final_reference", "dyehouse_opening"}:
            duration_note["duration_tiebreak"] = pack_names[timed_choice]
        if self.decision_ledger is not None:
            self.decision_ledger.record(
                resolved_floor, "pack", refresh=should_refresh, left=request["refreshes_left"],
                candidate=str(pack_names[best_idx])[:48], missing=list(priority[best_idx]),
                **({"core_offers": materials[best_idx]} if materials and materials[best_idx] else {}),
                **duration_note, **target,
                alternatives=[str(name)[:48] for name in pack_names[:5]],
            )
        self.confirmed_pack = None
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
                "reward_emblems": pack_rewards or [],
                "secondary_reward_system": secondary_reward_system,
                "new_team_rewards": priority,
                **({"core_offers": materials} if materials else {}),
                **({"ingredient_tiebreak": pack_names[retry_choice]} if retry_choice != timed_choice else {}),
                **duration_note, **target,
                "initial_revive_cost": revive_cost,
                **({"retry_tiebreak": {"original": pack_names[original],
                    "retries": self.pack_retries[resolved_floor, pack_names[original]]}}
                   if original != retry_choice else {}),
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
            "secondary_archetype": self.secondary_archetype,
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
        top_score = float(ranked[0].get("score", 0.0)) if ranked else 0.0
        if (
            0 <= rec_idx < len(options)
            and "拒绝" in str(options[rec_idx].get("text") or "")
            and top_score <= 0.0
        ):
            accept_opt = next(
                (opt for opt in options if "接受" in str(opt.get("text") or "")),
                None,
            )
            if accept_opt is not None:
                rec_idx = int(accept_opt.get("index", rec_idx))
                log.info("[EventRule] 玫瑰告示牌事件优先选择接受提议（避免全队-10%降伤）")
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
        *,
        confirmed_alive: int | None = None,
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
            "confirmed_alive": confirmed_alive if confirmed_alive in range(1, 13) else None,
            "ledger": dict(self.trial_ledger),
            "nodes": list(nodes),
        }
        try:
            decision = engine.plan_mirror_route(request)
        except Exception as exc:
            log.debug(f"Rust 路线规划失败（回退旧逻辑）: {exc}")
            return None

        if self.dual_farm and self.hard_mode and self._dual_route() and resolved_floor <= 5:
            from module.expert.hard_farm import short_route

            decision = short_route(decision, nodes, cost=cost, alive=confirmed_alive)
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

    def _back_in_pack_range(self, floor: int, names: list[str], best: int, left: int) -> bool:
        """A recommendation alone does not prove the page was refreshed."""
        row = getattr(self.decision_ledger, "floors", {}).get(floor, {})
        pages = row.get("packs", [])
        if not pages or row.get("pack_exit"):
            return False
        previous = pages[-1]
        offers = previous.get("alternatives")
        if (previous.get("refresh") is not True or previous.get("left") != left + 1
                or not isinstance(offers, list) or previous.get("candidate") not in offers or names[best] in offers):
            return False
        prior = self._lookup_pack_rule(previous.get("candidate", ""))
        current = self._lookup_pack_rule(names[best])
        return bool(prior and current and current.get("lethal_unbreakable") is False
                    and type(prior.get("max_safe_floor")) is int and prior["max_safe_floor"] < floor
                    and type(current.get("min_safe_floor")) is int and current["min_safe_floor"] <= floor
                    and current.get("max_safe_floor") == floor)

    def _lookup_pack_base_danger(self, pack_name: str) -> float | None:
        rule = self._lookup_pack_rule(pack_name)
        return rule["base_danger"] if rule else None

    def _lookup_pack_rule(self, pack_name: str) -> dict[str, Any] | None:
        cleaned = str(pack_name or "").strip().lower()
        if not cleaned:
            return None

        if self._kb_pack_rules is None:
            rules: list[dict[str, Any]] = []
            raw_kb = ""
            if self._engine is not None and isinstance(getattr(self._engine, "kb_json", None), str):
                raw_kb = self._engine.kb_json
            elif DEFAULT_KB_PATH.is_file():
                try:
                    raw_kb = DEFAULT_KB_PATH.read_text(encoding="utf-8")
                except OSError:
                    raw_kb = ""
            if raw_kb:
                try:
                    parsed = json.loads(raw_kb)
                    raw_rules = (parsed.get("dangerous_packs") or parsed.get("pack_rules")) if isinstance(parsed, dict) else None
                    if isinstance(raw_rules, list):
                        rules = [r for r in raw_rules if isinstance(r, dict)]
                except ValueError:
                    rules = []
            self._kb_pack_rules = rules

        for rule in self._kb_pack_rules:
            keywords = str(rule.get("keyword") or "")
            for raw_tok in keywords.split("/"):
                tok = raw_tok.strip().lower()
                if tok and tok in cleaned and rule.get("base_danger") is not None:
                    try:
                        return dict(rule, base_danger=float(rule["base_danger"]))
                    except (TypeError, ValueError):
                        break
        return None

    def get_combat_escalation_floor(self) -> int:
        """返回专家局内战斗接管触发楼层（默认第 11 层，自动下探保底不低于第 11 层，1–10 层始终高速无脑 P）。"""
        from module.expert.self_audit import MIN_AUTO_ESCALATION_FLOOR

        cap = 11
        raw = int(self.watchdog.memory.get("combat_escalation_floor", cap) or cap)
        return max(MIN_AUTO_ESCALATION_FLOOR, min(cap, raw))

    def get_tactical_params(self) -> dict[str, Any]:
        """返回闭环持久化的战术阈值参数。"""
        return self.watchdog.get_tactical_params()

    def record_acquired_gift(self, gift_name: str, source: str = "shop") -> None:
        """统一同步商店/事件/合成新获取的 E.G.O 饰品至全局 owned_gifts 账本。"""
        cleaned = str(gift_name or "").strip()
        if _is_valid_gift_name(cleaned) and cleaned not in self.owned_gifts:
            self.owned_gifts.append(cleaned)
            log.debug(f"[Ledger:{source}] 新增持有饰品: {cleaned} (总计 {len(self.owned_gifts)})")

    def evaluate_floor_health(self, floor: int) -> dict[str, Any]:
        """执行单层健康门禁校验并在 warning/halt 时落盘诊断报告。"""
        report = self.health_gate.evaluate_floor(floor)
        payload = report.to_dict()
        if report.status != "healthy":
            anom_dir = self.memory_path.parent / "anomalies"
            anom_dir.mkdir(parents=True, exist_ok=True)
            out_path = anom_dir / f"health_gate_f{report.floor}_{report.status}.json"
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            log.warning(f"[HealthGate] 第 {report.floor} 层健康检查={report.status}: {report.violations}")
        return payload

    def _battle_pack(self, floor: int) -> str:
        """Unverified events before a boss cannot train the theme's win/loss history."""
        if floor < 11 or self.decision_ledger is None:
            return self.current_pack_name
        routes = getattr(self.decision_ledger, "floors", {}).get(floor, {}).get("routes") or []
        if not routes or routes[-1].get("path") != ["boss"] or routes[-1].get("enter_clicked") is not True:
            return ""
        if not self.confirmed_pack or self.confirmed_pack[0] != floor:
            return ""
        title = _battle_pack_title(self.confirmed_pack[1])
        return title if title == _battle_pack_title(self.current_pack_name) else ""

    def observe_boss_reward(self, floor, screenshot, *, final=False):
        """Keep a failed read unknown. The existing reward acknowledgement may supply the last frame."""
        from module.expert import boss_rewards

        expected = self._pending_boss_drop
        if not expected:
            return
        self._pending_boss_drop = None
        if (floor != expected[0] or not self.decision_ledger or self._battle_pack(floor) != expected[1]
                or self.confirmed_pack != expected):
            return
        pack = expected[1]
        check_pack = getattr(self.decision_ledger, "confirmed_boss_pack", None)
        if not callable(check_pack) or check_pack(floor) != pack:
            return
        name = boss_rewards.identify_drop(screenshot, pack)
        if not name or name != boss_rewards.DROPS.get(pack):
            if not final:
                self._pending_boss_drop = expected
            return
        self.record_acquired_gift(name, source="boss_reward")
        self.decision_ledger.record(floor, "boss_reward", pack=pack, gift=name)
        log.info(f"第 {floor} 层「{pack}」首领奖励已核实：{name}")
        try:
            self.record_stage(f"mirror_boss_reward_f{floor}", dict(floor=floor, pack=pack, gift=name),
                              screenshot=screenshot)
        except (OSError, ValueError, RuntimeError) as exc:
            log.warning(f"未能保存首领奖励画面 {exc}")

    def on_battle_finished(
        self,
        *,
        floor: int,
        pre_alive: int | None,
        post_alive: int | None,
        elapsed_sec: float,
        screenshot: Any = None,
        async_coach: bool = True,
        used_extreme_battle: bool = False,
        unmitigated_bad_clashes: int = 0,
    ) -> dict[str, Any] | None:
        """战后核查：检测减员或卡顿并持久化，触发本地自省与单层健康门禁。"""
        floor_num = max(1, int(floor or 1))
        battle_pack = self._battle_pack(floor_num)
        casualties = (
            max(0, int(pre_alive) - int(post_alive))
            if (pre_alive is not None and post_alive is not None)
            else 0
        )
        pending, self._pending_extreme = self._pending_extreme, None
        if not (used_extreme_battle and pending and pending["floor"] == floor_num
                and pending["pack"] == battle_pack and pending["archetype"] == self.archetype):
            pending = None
        self._pending_boss_drop = None
        if (pending and pending.get("outcome") == "victory" and self.hard_mode and not self.dual_farm
                and not self.hollow_farm and self._dual_route() and self.decision_ledger and 11 <= floor_num <= 15):
            from module.expert.boss_rewards import DROPS

            if battle_pack in DROPS and self.confirmed_pack == (floor_num, battle_pack):
                self._pending_boss_drop = self.confirmed_pack
                self.observe_boss_reward(floor_num, screenshot)
        already_counted_extreme = pending is not None and self.health_gate.battles_count > 0
        prior_loss = int(already_counted_extreme and pending["outcome"] == "defeat")
        recorded_casualties = max(0, casualties - prior_loss)
        bad_clashes = max(0, int(unmitigated_bad_clashes or 0))
        pack_base_danger = self._lookup_pack_base_danger(battle_pack)
        allow_pack_penalty = bool(
            used_extreme_battle or (pack_base_danger is None) or (pack_base_danger > 12.0)
        )
        self.health_gate.record_battle_metrics(
            pre_alive=pre_alive,
            post_alive=post_alive,
            casualties=recorded_casualties,
            elapsed_sec=float(elapsed_sec),
            unmitigated_bad_clashes=0 if used_extreme_battle else bad_clashes,
            increment_battle_count=not already_counted_extreme,
        )
        ev = self.watchdog.audit_battle_outcome(
            floor=floor_num,
            pack_name=battle_pack,
            pre_alive=pre_alive,
            post_alive=post_alive,
            elapsed_sec=float(elapsed_sec),
            trial_ledger=self.trial_ledger,
            allow_pack_penalty=allow_pack_penalty,
        )
        roster_known = pre_alive is not None and post_alive is not None
        result = "casualty" if casualties else "victory" if roster_known else "unknown"
        telemetry_rec = {
            "source": "extreme_battle_post" if used_extreme_battle else "legacy_battle",
            "floor": floor_num,
            "pack": battle_pack,
            "archetype": self.archetype,
            "pre_alive": pre_alive,
            "post_alive": post_alive,
            "casualties": casualties if roster_known else None,
            "used_extreme_battle": bool(used_extreme_battle),
            "unmitigated_bad_clashes": bad_clashes,
            "elapsed_sec": round(float(elapsed_sec), 2),
            "outcome": pending["outcome"] if pending else result,
            "battle_id": pending["battle_id"] if pending else uuid4().hex,
        }
        self.watchdog.record_battle_telemetry(
            telemetry_rec,
            telemetry_path=self.memory_path.parent / "telemetry" / "battle_telemetry.jsonl",
        )
        if not pending:
            self.watchdog.learn_from_battle_telemetry(telemetry_rec)
        elif casualties and pending["outcome"] != "defeat":
            # Only new loss evidence can warrant another update. Retain the
            # original healing actions so a map read cannot invent a missed heal.
            self.watchdog.learn_from_battle_telemetry(merge_battle(pending, telemetry_rec))
        # The extreme summary already charged this same clash. A second
        # slow-battle event is not another lost clash.
        if already_counted_extreme and bad_clashes:
            bad_clashes = 0
        if ev is not None or casualties > 0 or bad_clashes > 0:
            self.watchdog.reflect_on_anomaly(
                event=ev
                or {
                    "kind": "battle_anomaly",
                    "floor": floor_num,
                    "details": {"pack_name": battle_pack, "casualties": casualties},
                },
                used_extreme_battle=bool(used_extreme_battle),
                unmitigated_bad_clashes=bad_clashes,
                pack_base_danger=pack_base_danger,
            )
        health_report = self.evaluate_floor_health(floor_num)
        if health_report.get("status") == "halt":
            self.last_health_halt = health_report
        if ev and ev.get("kind") == "battle_casualty":
            self.record_stage(
                f"battle_casualty_f{floor_num}",
                ev,
                screenshot=screenshot,
            )
            if os.environ.get("AALC_ENABLE_GEMINI_COACH") == "1":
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
        floor_num = max(1, int(floor or 11))
        battle_pack = self._battle_pack(floor_num)
        verified_name = ""
        if self.hard_mode and self.confirmed_pack and self.confirmed_pack[0] == floor_num:
            name = _battle_pack_title(self.confirmed_pack[1])
            if name == _battle_pack_title(battle_pack):
                verified_name = name
        ev = self.watchdog.record_extreme_battle_summary(
            floor=floor_num,
            summary=dict(summary, pack_name=verified_name, archetype=self.archetype),
        )
        telemetry_rec = {
            "source": "extreme_battle",
            "battle_id": uuid4().hex,
            "floor": floor_num,
            "pack": battle_pack,
            "archetype": self.archetype,
            "turns": int(summary.get("turns", 0) or 0),
            "ego_overrides": int(summary.get("ego_overrides", 0) or 0),
            "proactive_heals": int(summary.get("proactive_heals", 0) or 0),
            "proactive_sp_egos": int(summary.get("proactive_sp_egos", 0) or 0),
            "resonance_toggles": int(summary.get("resonance_toggles", 0) or 0),
            "focused_redirects": int(summary.get("focused_redirects", 0) or 0),
            "min_hp_seen": summary.get("min_hp_seen"),
            "casualties": None,
            "outcome": str(summary.get("outcome", "unknown")),
        }
        unmitigated = sum(
            len(t.get("unmitigated_bad_clashes") or [])
            for t in (summary.get("turn_logs") or [])
            if isinstance(t, dict)
        )
        casualties_cnt = 1 if str(summary.get("outcome", "")) == "defeat" else 0
        battle_outcome = str(summary.get("outcome", "unknown"))
        self.health_gate.record_battle_metrics(
            pre_alive=6,
            post_alive=0 if casualties_cnt else 6,
            casualties=casualties_cnt,
            ego_overrides=int(summary.get("ego_overrides", 0) or 0),
            unmitigated_bad_clashes=unmitigated,
            outcome=battle_outcome,
            increment_battle_count=True,
        )
        self._pending_extreme = telemetry_rec
        self.watchdog.record_battle_telemetry(
            telemetry_rec,
            telemetry_path=self.memory_path.parent / "telemetry" / "battle_telemetry.jsonl",
        )
        self.watchdog.learn_from_battle_telemetry(telemetry_rec)
        if ev is not None or unmitigated > 0 or casualties_cnt > 0 or battle_outcome.lower() == "timeout":
            self.watchdog.reflect_on_anomaly(
                event=ev
                or {
                    "kind": "battle_stall" if battle_outcome.lower() == "timeout" else "extreme_battle_unmitigated_clash",
                    "floor": floor_num,
                    "pack_name": battle_pack,
                    "details": {
                        "pack_name": battle_pack,
                        "casualties": casualties_cnt,
                        "outcome": battle_outcome,
                    },
                },
                used_extreme_battle=True,
                unmitigated_bad_clashes=unmitigated,
                pack_base_danger=self._lookup_pack_base_danger(battle_pack),
            )
        health_report = self.evaluate_floor_health(floor_num)
        if health_report.get("status") == "halt":
            self.last_health_halt = health_report
        self.record_stage(
            f"extreme_battle_f{floor_num}",
            {"summary": dict(summary), "anomaly": ev, "credited_pack": verified_name},
            screenshot=screenshot,
        )
        return ev

    def record_action_verification(
        self,
        *,
        floor: int,
        stage: str,
        action: str,
        verified: bool,
        detail: str = "",
        screenshot: Any = None,
    ) -> dict[str, Any] | None:
        """记录关键 UI 动作的落盘后效验；连续失败时取证并触发健康门禁停机。"""
        floor_num = max(1, int(floor or 1))
        if stage == "theme_pack":
            self.confirmed_pack = None
            if (verified is True and action == self.current_pack_name and 1 < len(action) < 48
                    and action.strip().lower() not in ("", "unknown", "未知")):
                self.confirmed_pack = (floor_num, action)
            if self.decision_ledger is not None:
                self.decision_ledger.record(floor_num, "pack_exit", title=str(action)[:48], left_screen=bool(verified))
        msg = self.health_gate.record_action_outcome(stage, action, bool(verified), detail)
        if not verified and screenshot is not None:
            self.record_stage(
                f"action_fail_{stage}_f{floor_num}",
                {"stage": stage, "action": action, "detail": detail, "violation": msg},
                screenshot=screenshot,
            )
        if msg or not verified:
            report = self.evaluate_floor_health(floor_num)
            if report.get("status") == "halt":
                self.last_health_halt = report
            return report
        return None


__all__ = ["MirrorExpertAdvisor", "count_alive_sinners_from_bar"]
