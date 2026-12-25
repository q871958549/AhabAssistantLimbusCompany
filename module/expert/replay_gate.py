"""历史对局回放语料构建与硬门禁评估模块。

在写入任何策略权重、苦难词条或战术参数前，基于真实历史镜牢决策与战斗遥测，
在隔离临时文件中对比 candidate 与 baseline 的表现，杜绝未测先上与污染 live 记忆。
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from module.expert import DEFAULT_KB_PATH, ExpertEngine
from module.expert.extreme_battle import _needs_clash_ego, plan_post_p_board
from module.expert.mirror_advisor import MirrorExpertAdvisor
from module.expert.self_audit import DEFAULT_LEARNED_MEMORY_PATH, load_learned_memory

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS_PATH = REPO_ROOT / "assets" / "knowledge" / "historical_replay_corpus.json"
DEFAULT_SUITE_PATH = REPO_ROOT / "assets" / "knowledge" / "replay_scenarios.json"
SCHEMA_VERSION = 1
MIN_CORPUS_CASES = 10
MAX_DANGER_REGRESSION = 5.0
MAX_SINGLE_DANGER_JUMP = 15.0
FATAL_BASE_DANGER = 30.0
SAFE_PACK_MAX_DANGER = 12.0
DURABILITY_TRIAL_KEYWORDS: frozenset[str] = frozenset({"防御等级", "体力上限", "受到伤害", "强韧", "肉体", "生长"})
DURABILITY_OVERRIDE_MAX = 25.0
OVERRIDE_MIN = 0.0
OVERRIDE_MAX = 60.0

_LETHAL_TRIAL_TOKENS: tuple[str, ...] = ("破坏力", "硬币威力", "最终威力", "拼点威力", "不可破坏", "不可摧毁")


def _load_kb_pack_rules(kb_path: Path = DEFAULT_KB_PATH) -> list[dict[str, Any]]:
    if not kb_path.is_file():
        return []
    try:
        kb_data = json.loads(kb_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rules = kb_data.get("dangerous_packs")
    return [r for r in rules if isinstance(r, dict)] if isinstance(rules, list) else []


def load_safe_pack_tokens(kb_path: Path = DEFAULT_KB_PATH) -> list[str]:
    """加载知识库中 base_danger <= 12 的安全卡包关键词。"""
    tokens: list[str] = []
    for rule in _load_kb_pack_rules(kb_path):
        try:
            base_danger = float(rule.get("base_danger", 99.0))
        except (TypeError, ValueError):
            continue
        if base_danger <= SAFE_PACK_MAX_DANGER:
            for raw_tok in str(rule.get("keyword") or "").split("/"):
                tok = raw_tok.strip().lower()
                if tok:
                    tokens.append(tok)
    return tokens


def matches_safe_pack(pack_key: str, safe_tokens: list[str]) -> bool:
    """判断卡包名或关键词是否命中安全卡包集合。"""
    low = str(pack_key or "").strip().lower()
    if not low:
        return False
    return any(tok in low or (len(low) >= 2 and low in tok) for tok in safe_tokens)


def lookup_pack_rule(pack_name: str, rules: list[dict[str, Any]]) -> dict[str, Any] | None:
    """按知识库关键词匹配最相关（危险度最高）的主题卡包规则。"""
    low = str(pack_name or "").strip().lower()
    if not low:
        return None
    best: dict[str, Any] | None = None
    best_danger = -1.0
    for rule in rules:
        tokens = [t.strip().lower() for t in str(rule.get("keyword") or "").split("/") if t.strip()]
        if any(tok in low for tok in tokens):
            try:
                danger = float(rule.get("base_danger", 0.0))
            except (TypeError, ValueError):
                danger = 0.0
            if danger > best_danger:
                best_danger = danger
                best = rule
    return best


def _pack_risk_profile(pack_name: str, floor: int, hard_mode: bool, rules: list[dict[str, Any]]) -> tuple[float, bool]:
    rule = lookup_pack_rule(pack_name, rules)
    if rule is None:
        return 0.0, False
    try:
        base_danger = float(rule.get("base_danger", 0.0))
    except (TypeError, ValueError):
        base_danger = 0.0
    try:
        max_safe_floor = int(rule.get("max_safe_floor", 15))
    except (TypeError, ValueError):
        max_safe_floor = 15
    lethal = bool(rule.get("lethal_unbreakable", False))
    is_fatal = bool(
        hard_mode
        and (base_danger >= FATAL_BASE_DANGER or (lethal and floor > max_safe_floor and base_danger >= 18.0))
    )
    return base_danger, is_fatal


def check_candidate_invariants(
    candidate_memory: dict[str, Any],
    kb_path: Path = DEFAULT_KB_PATH,
    *,
    baseline_memory: dict[str, Any] | None = None,
) -> list[str]:
    """校验候选 learned_memory 的数值边界、安全卡包零污染与战术参数范围。"""
    violations: list[str] = []
    safe_tokens = load_safe_pack_tokens(kb_path)
    base_packs = (
        baseline_memory.get("pack_danger_overrides")
        if isinstance(baseline_memory, dict) and isinstance(baseline_memory.get("pack_danger_overrides"), dict)
        else {}
    )
    base_trials = (
        baseline_memory.get("trial_keyword_overrides")
        if isinstance(baseline_memory, dict) and isinstance(baseline_memory.get("trial_keyword_overrides"), dict)
        else {}
    )

    for field_name in ("pack_danger_overrides", "trial_keyword_overrides"):
        raw_map = candidate_memory.get(field_name)
        if raw_map is None:
            continue
        if not isinstance(raw_map, dict):
            violations.append(f"{field_name} 必须为字典")
            continue
        for key, raw_val in raw_map.items():
            if isinstance(raw_val, bool):
                violations.append(f"{field_name}[{key}] 非法布尔值")
                continue
            try:
                num = float(raw_val)
            except (TypeError, ValueError):
                violations.append(f"{field_name}[{key}] 非数值: {raw_val}")
                continue
            if not math.isfinite(num) or not (OVERRIDE_MIN <= num <= OVERRIDE_MAX):
                violations.append(f"{field_name}[{key}] 超出安全范围 [0, 60]: {num}")
            elif (
                field_name == "trial_keyword_overrides"
                and key in DURABILITY_TRIAL_KEYWORDS
                and num > DURABILITY_OVERRIDE_MAX
            ):
                if baseline_memory is not None and key in base_trials:
                    try:
                        if float(base_trials[key]) == num:
                            continue
                    except (TypeError, ValueError):
                        pass
                violations.append(
                    f"生存向苦难词条超过上限 {DURABILITY_OVERRIDE_MAX}: {key}={num}"
                )
            elif (
                field_name == "pack_danger_overrides"
                and matches_safe_pack(key, safe_tokens)
                and num > SAFE_PACK_MAX_DANGER
            ):
                if baseline_memory is not None and key in base_packs:
                    try:
                        if float(base_packs[key]) == num:
                            continue
                    except (TypeError, ValueError):
                        pass
                violations.append(f"禁止污染安全卡包权重: {key}={num}")

    if "combat_escalation_floor" in candidate_memory:
        raw_esc = candidate_memory["combat_escalation_floor"]
        if isinstance(raw_esc, bool):
            violations.append("combat_escalation_floor 必须为整数")
        else:
            try:
                esc_floor = int(raw_esc)
                if not (1 <= esc_floor <= 15):
                    violations.append(f"combat_escalation_floor 超出 [1, 15]: {esc_floor}")
            except (TypeError, ValueError):
                violations.append("combat_escalation_floor 必须为整数")

    tactical = candidate_memory.get("tactical_params")
    if isinstance(tactical, dict):
        if "proactive_heal_hp_threshold" in tactical:
            raw_heal = tactical["proactive_heal_hp_threshold"]
            if isinstance(raw_heal, bool):
                violations.append("proactive_heal_hp_threshold 必须为整数")
            else:
                try:
                    heal_thr = int(raw_heal)
                    if not (35 <= heal_thr <= 85):
                        violations.append(f"proactive_heal_hp_threshold 超出 [35, 85]: {heal_thr}")
                except (TypeError, ValueError):
                    violations.append("proactive_heal_hp_threshold 必须为整数")
        if "proactive_sp_threshold" in tactical:
            raw_sp = tactical["proactive_sp_threshold"]
            if isinstance(raw_sp, bool):
                violations.append("proactive_sp_threshold 必须为整数")
            else:
                try:
                    sp_thr = int(raw_sp)
                    if not (-45 <= sp_thr <= 25):
                        violations.append(f"proactive_sp_threshold 超出 [-45, 25]: {sp_thr}")
                except (TypeError, ValueError):
                    violations.append("proactive_sp_threshold 必须为整数")

    return violations


def corpus_digest(corpus: dict[str, Any]) -> str:
    """对语料核心用例集合计算稳定 SHA-256 摘要（忽略 built_at 时间戳）。"""
    payload = {
        "schema_version": corpus.get("schema_version", SCHEMA_VERSION),
        "macro_cases": corpus.get("macro_cases") or [],
        "trial_cases": corpus.get("trial_cases") or [],
        "tactics_cases": corpus.get("tactics_cases") or [],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _select_diverse(items: list[dict[str, Any]], limit: int, key_fn: Any) -> list[dict[str, Any]]:
    if len(items) <= limit:
        return items
    by_bucket: dict[Any, list[dict[str, Any]]] = {}
    for item in items:
        by_bucket.setdefault(key_fn(item), []).append(item)
    picked: list[dict[str, Any]] = []
    buckets = [by_bucket[k] for k in sorted(by_bucket.keys(), key=lambda x: str(x))]
    idx = 0
    while len(picked) < limit and any(buckets):
        bucket = buckets[idx % len(buckets)]
        idx += 1
        if bucket:
            picked.append(bucket.pop(0))
    return picked


def _collect_macro_cases(
    recordings_dir: Path,
    ops_dir: Path,
    rules: list[dict[str, Any]],
    limit: int,
) -> tuple[list[dict[str, Any]], int]:
    """从实录 session mirror_pack 与 floor_decisions.json 提取去重且覆盖高/低层的卡包用例。"""
    seen: set[tuple[int, bool, tuple[str, ...]]] = set()
    high_risk_cases: list[dict[str, Any]] = []
    regular_cases: list[dict[str, Any]] = []
    scanned = 0

    for path in sorted(recordings_dir.glob("session_*/*mirror_pack*.json"), reverse=True):
        scanned += 1
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        meta = doc.get("metadata") if isinstance(doc, dict) else None
        if not isinstance(meta, dict):
            continue
        req = meta.get("request")
        if not isinstance(req, dict):
            continue
        candidates = req.get("candidates")
        if not isinstance(candidates, list) or len(candidates) < 2:
            continue
        names = [str(c.get("name") or "").strip() for c in candidates if isinstance(c, dict)]
        if len(names) < 2 or any(not n or n.lower() == "unknown" for n in names):
            continue
        floor = max(1, min(15, int(req.get("floor", 1) or 1)))
        hard_mode = bool(req.get("hard_mode", True))
        dedup_key = (floor, hard_mode, tuple(sorted(names)))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        raw_weights = meta.get("legacy_weights")
        if isinstance(raw_weights, list) and len(raw_weights) == len(names):
            legacy_weights = [int(w) for w in raw_weights]
        else:
            legacy_weights = [-5] * len(names)

        owned = req.get("owned_gifts")
        compact_owned = [str(g) for g in owned[:12]] if isinstance(owned, list) else []
        fatal_flags = [_pack_risk_profile(n, floor, hard_mode, rules)[1] for n in names]
        has_mixed_risk = any(fatal_flags) and not all(fatal_flags)

        case = {
            "id": f"pack_f{floor}_{len(high_risk_cases) + len(regular_cases) + 1:03d}",
            "source": str(path.relative_to(recordings_dir.parent)) if recordings_dir.parent in path.parents else path.name,
            "floor": floor,
            "hard_mode": hard_mode,
            "archetype": str(req.get("archetype") or "charge"),
            "secondary_archetype": req.get("secondary_archetype"),
            "refreshes_left": max(0, int(req.get("refreshes_left", 0) or 0)),
            "pack_names": names,
            "legacy_weights": legacy_weights,
            "owned_gifts": compact_owned,
            "baseline_best_index": meta.get("best_index"),
            "baseline_should_refresh": bool(meta.get("should_refresh", False)),
            "has_mixed_fatal_risk": has_mixed_risk,
        }
        if has_mixed_risk:
            high_risk_cases.append(case)
        else:
            regular_cases.append(case)
        if len(high_risk_cases) >= limit and len(regular_cases) >= limit:
            break

    if len(high_risk_cases) + len(regular_cases) < limit and ops_dir.is_dir():
        for fd_path in sorted(ops_dir.glob("**/floor_decisions.json"), reverse=True):
            try:
                doc = json.loads(fd_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            floors = doc.get("floors")
            if not isinstance(floors, list):
                continue
            for fl_entry in floors:
                if not isinstance(fl_entry, dict):
                    continue
                floor = max(1, min(15, int(fl_entry.get("floor", 1) or 1)))
                for pack_entry in fl_entry.get("packs") or []:
                    if not isinstance(pack_entry, dict):
                        continue
                    alts = pack_entry.get("alternatives")
                    if not isinstance(alts, list) or len(alts) < 2:
                        continue
                    names = [str(n or "").strip() for n in alts if str(n or "").strip()]
                    if len(names) < 2:
                        continue
                    dedup_key = (floor, True, tuple(sorted(names)))
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)
                    fatal_flags = [_pack_risk_profile(n, floor, True, rules)[1] for n in names]
                    has_mixed_risk = any(fatal_flags) and not all(fatal_flags)
                    case = {
                        "id": f"fd_f{floor}_{len(high_risk_cases) + len(regular_cases) + 1:03d}",
                        "source": fd_path.parent.name,
                        "floor": floor,
                        "hard_mode": True,
                        "archetype": "charge",
                        "secondary_archetype": "tremor",
                        "refreshes_left": max(0, int(pack_entry.get("left", 0) or 0)),
                        "pack_names": names,
                        "legacy_weights": [-5] * len(names),
                        "owned_gifts": [],
                        "baseline_best_index": None,
                        "baseline_should_refresh": bool(pack_entry.get("refresh", False)),
                        "has_mixed_fatal_risk": has_mixed_risk,
                    }
                    if has_mixed_risk:
                        high_risk_cases.append(case)
                    else:
                        regular_cases.append(case)

    risk_quota = min(len(high_risk_cases), max(limit // 2, 12))
    chosen_risk = _select_diverse(high_risk_cases, risk_quota, lambda c: c["floor"])
    chosen_reg = _select_diverse(regular_cases, max(0, limit - len(chosen_risk)), lambda c: (c["floor"], c["archetype"]))
    merged = sorted(chosen_risk + chosen_reg, key=lambda c: (c["floor"], c["id"]))
    for idx, case in enumerate(merged, 1):
        case["id"] = f"macro_{idx:03d}_f{case['floor']}"
    return merged, scanned


def _trial_is_lethal(text: str) -> bool:
    return any(tok in str(text or "") for tok in _LETHAL_TRIAL_TOKENS)


def _collect_trial_cases(recordings_dir: Path, limit: int) -> tuple[list[dict[str, Any]], int]:
    """从实录 session mirror_trial 提取覆盖高低层及含致命苦难选项的去重用例。"""
    seen: set[tuple[int, tuple[str, ...]]] = set()
    lethal_cases: list[dict[str, Any]] = []
    regular_cases: list[dict[str, Any]] = []
    scanned = 0

    for path in sorted(recordings_dir.glob("session_*/*mirror_trial*.json"), reverse=True):
        scanned += 1
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        meta = doc.get("metadata") if isinstance(doc, dict) else None
        req = meta.get("request") if isinstance(meta, dict) else None
        if not isinstance(req, dict):
            continue
        choices = req.get("choices")
        if not isinstance(choices, list) or len(choices) < 2:
            continue
        compact_cards: list[dict[str, Any]] = []
        for card in choices:
            if not isinstance(card, dict):
                continue
            compact_cards.append(
                {
                    "gift_name": str(card.get("gift_name") or "").strip(),
                    "gift_tier": int(card.get("gift_tier", 1) or 1),
                    "trial_text": str(card.get("trial_text") or "")[:180],
                }
            )
        if len(compact_cards) < 2:
            continue
        floor = max(1, min(15, int(req.get("floor", 1) or 1)))
        dedup_key = (floor, tuple(c["gift_name"] for c in compact_cards))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        lethal_flags = [_trial_is_lethal(c["trial_text"]) for c in compact_cards]
        has_mixed_lethal = any(lethal_flags) and not all(lethal_flags)
        case = {
            "id": f"trial_f{floor}_{len(lethal_cases) + len(regular_cases) + 1:03d}",
            "source": str(path.relative_to(recordings_dir.parent)) if recordings_dir.parent in path.parents else path.name,
            "floor": floor,
            "archetype": str(req.get("archetype") or "charge"),
            "pick_count": max(1, min(len(compact_cards) - 1, int(meta.get("pick_count", 1) or 1))),
            "cards": compact_cards,
            "has_mixed_lethal": has_mixed_lethal,
        }
        if has_mixed_lethal:
            lethal_cases.append(case)
        else:
            regular_cases.append(case)
        if len(lethal_cases) >= limit and len(regular_cases) >= limit:
            break

    lethal_quota = min(len(lethal_cases), max(limit // 2, 8))
    chosen_lethal = _select_diverse(lethal_cases, lethal_quota, lambda c: c["floor"])
    chosen_reg = _select_diverse(regular_cases, max(0, limit - len(chosen_lethal)), lambda c: c["floor"])
    merged = sorted(chosen_lethal + chosen_reg, key=lambda c: (c["floor"], c["id"]))
    for idx, case in enumerate(merged, 1):
        case["id"] = f"trial_{idx:03d}_f{case['floor']}"
    return merged, scanned


def _collect_tactics_cases(recordings_dir: Path, limit: int) -> tuple[list[dict[str, Any]], int]:
    """基于 battle_telemetry.jsonl 与极难战斗异常构建 E.G.O 救拼点/防浪费/主动治疗回放用例。"""
    tel_path = recordings_dir / "telemetry" / "battle_telemetry.jsonl"
    cases: list[dict[str, Any]] = []
    scanned = 0

    low_hp_floors: list[dict[str, Any]] = []
    bad_clash_floors: list[dict[str, Any]] = []
    healthy_floors: list[dict[str, Any]] = []
    if tel_path.is_file():
        for line in tel_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            scanned += 1
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            floor = max(1, min(15, int(rec.get("floor", 1) or 1)))
            min_hp = rec.get("min_hp_seen")
            if rec.get("unmitigated_bad_clashes") or rec.get("casualties") or rec.get("outcome") == "defeat":
                bad_clash_floors.append(rec)
            if isinstance(min_hp, (int, float)) and 0 < int(min_hp) <= 95:
                low_hp_floors.append(rec)
            elif isinstance(min_hp, (int, float)) and int(min_hp) >= 150 and floor <= 10:
                healthy_floors.append(rec)

    anom_dir = recordings_dir / "anomalies"
    if anom_dir.is_dir():
        for p in sorted(anom_dir.glob("extreme_battle_defeat_f*.json"))[-3:]:
            try:
                ev = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            fl = max(1, min(15, int(ev.get("floor", 12) or 12)))
            bad_clash_floors.append({"floor": fl, "pack": ev.get("pack_name", ""), "source": p.name, "outcome": "defeat"})

    seen_clash: set[tuple[int, str, int]] = set()
    for rec in bad_clash_floors[-12:]:
        fl = max(1, min(15, int(rec.get("floor", 11) or 11)))
        key_h = (fl, "绝对劣势", 2)
        if key_h not in seen_clash:
            seen_clash.add(key_h)
            cases.append(
                {
                    "id": f"tac_{len(cases) + 1:03d}_rescue_f{fl}",
                    "kind": "clash_ego",
                    "source": str(rec.get("source") or "battle_telemetry"),
                    "floor": fl,
                    "verdict": "绝对劣势",
                    "bad_count": 2,
                    "hp": 110,
                    "sp": 5,
                    "expect_ego": True,
                    "label": "rescue_hopeless",
                }
            )
        if fl <= 10:
            key_n = (fl, "优势", 0)
            if key_n not in seen_clash:
                seen_clash.add(key_n)
                cases.append(
                    {
                        "id": f"tac_{len(cases) + 1:03d}_nowaste_f{fl}",
                        "kind": "clash_ego",
                        "source": str(rec.get("source") or "battle_telemetry"),
                        "floor": fl,
                        "verdict": "优势",
                        "bad_count": 0,
                        "hp": 180,
                        "sp": 30,
                        "expect_ego": False,
                        "label": "avoid_ego_waste_favored",
                    }
                )

    for rec in healthy_floors[-6:]:
        fl = max(1, min(10, int(rec.get("floor", 6) or 6)))
        key_m = (fl, "劣势", 1)
        if key_m not in seen_clash:
            seen_clash.add(key_m)
            cases.append(
                {
                    "id": f"tac_{len(cases) + 1:03d}_mild_f{fl}",
                    "kind": "clash_ego",
                    "source": str(rec.get("source") or "battle_telemetry"),
                    "floor": fl,
                    "verdict": "劣势",
                    "bad_count": 1,
                    "hp": int(rec.get("min_hp_seen", 180)),
                    "sp": 25,
                    "expect_ego": False,
                    "label": "avoid_ego_waste_early_mild",
                }
            )

    seen_heal_floors: set[tuple[str, int]] = set()
    for rec in low_hp_floors[-4:]:
        fl = max(1, min(15, int(rec.get("floor", 12) or 12)))
        if ("low", fl) in seen_heal_floors:
            continue
        seen_heal_floors.add(("low", fl))
        hp_val = min(35, max(15, int(rec.get("min_hp_seen", 35))))
        cases.append(
            {
                "id": f"tac_{len(cases) + 1:03d}_heal_low_f{fl}",
                "kind": "post_p_heal",
                "source": str(rec.get("source") or "battle_telemetry"),
                "floor": fl,
                "archetype": str(rec.get("archetype") or "charge"),
                "slot_states": [
                    {"slot_idx": 0, "hp": hp_val, "sp": 10, "clash_outcome": "favored", "has_heal_ego": False, "active_row": 0},
                    {"slot_idx": 1, "hp": 160, "sp": 25, "clash_outcome": "favored", "has_heal_ego": True, "active_row": 0},
                ],
                "expect_heal": True,
                "label": "rescue_low_hp",
            }
        )

    for rec in healthy_floors[-4:]:
        fl = max(1, min(15, int(rec.get("floor", 6) or 6)))
        if ("high", fl) in seen_heal_floors:
            continue
        seen_heal_floors.add(("high", fl))
        cases.append(
            {
                "id": f"tac_{len(cases) + 1:03d}_heal_skip_f{fl}",
                "kind": "post_p_heal",
                "source": str(rec.get("source") or "battle_telemetry"),
                "floor": fl,
                "archetype": str(rec.get("archetype") or "charge"),
                "slot_states": [
                    {"slot_idx": 0, "hp": max(150, int(rec.get("min_hp_seen", 180))), "sp": 30, "clash_outcome": "favored", "has_heal_ego": False, "active_row": 0},
                    {"slot_idx": 1, "hp": 210, "sp": 35, "clash_outcome": "dominating", "has_heal_ego": True, "active_row": 0},
                ],
                "expect_heal": False,
                "label": "avoid_heal_waste",
            }
        )

    # 若低血遥测不足，补 1 条保底致命低血与 1 条满血防浪费样本
    if not any(c.get("kind") == "post_p_heal" and c.get("expect_heal") for c in cases):
        cases.append(
            {
                "id": f"tac_{len(cases) + 1:03d}_heal_low_f13",
                "kind": "post_p_heal",
                "source": "telemetry_floor_template",
                "floor": 13,
                "archetype": "charge",
                "slot_states": [
                    {"slot_idx": 0, "hp": 30, "sp": 5, "clash_outcome": "favored", "has_heal_ego": False, "active_row": 0},
                    {"slot_idx": 1, "hp": 160, "sp": 25, "clash_outcome": "favored", "has_heal_ego": True, "active_row": 0},
                ],
                "expect_heal": True,
                "label": "rescue_low_hp",
            }
        )
    if not any(c.get("kind") == "post_p_heal" and not c.get("expect_heal") for c in cases):
        cases.append(
            {
                "id": f"tac_{len(cases) + 1:03d}_heal_skip_f5",
                "kind": "post_p_heal",
                "source": "telemetry_floor_template",
                "floor": 5,
                "archetype": "charge",
                "slot_states": [
                    {"slot_idx": 0, "hp": 190, "sp": 35, "clash_outcome": "favored", "has_heal_ego": False, "active_row": 0},
                    {"slot_idx": 1, "hp": 210, "sp": 35, "clash_outcome": "dominating", "has_heal_ego": True, "active_row": 0},
                ],
                "expect_heal": False,
                "label": "avoid_heal_waste",
            }
        )

    return cases[:limit], scanned


def build_historical_corpus(
    ops_dir: Path | str = REPO_ROOT / "logs" / "ops",
    recordings_dir: Path | str = REPO_ROOT / "recordings",
    *,
    kb_path: Path | str = DEFAULT_KB_PATH,
    limit_macro: int = 36,
    limit_trial: int = 16,
    limit_tactics: int = 20,
) -> dict[str, Any]:
    """从真实历史决策日志与战斗遥测构建紧凑可入库的历史回放语料。"""
    rec_root = Path(recordings_dir)
    ops_root = Path(ops_dir)
    rules = _load_kb_pack_rules(Path(kb_path))

    macro_cases, scanned_packs = _collect_macro_cases(rec_root, ops_root, rules, max(1, int(limit_macro)))
    trial_cases, scanned_trials = _collect_trial_cases(rec_root, max(1, int(limit_trial)))
    tactics_cases, scanned_tel = _collect_tactics_cases(rec_root, max(1, int(limit_tactics)))

    corpus: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "source_stats": {
            "scanned_mirror_packs": scanned_packs,
            "scanned_mirror_trials": scanned_trials,
            "scanned_telemetry_lines": scanned_tel,
            "macro_cases": len(macro_cases),
            "trial_cases": len(trial_cases),
            "tactics_cases": len(tactics_cases),
        },
        "macro_cases": macro_cases,
        "trial_cases": trial_cases,
        "tactics_cases": tactics_cases,
    }
    corpus["corpus_hash"] = corpus_digest(corpus)
    return corpus


def _eval_pack_pick(
    advisor: MirrorExpertAdvisor,
    case: dict[str, Any],
) -> tuple[int | None, bool, str]:
    advisor.archetype = str(case.get("archetype") or "charge")
    advisor.secondary_archetype = case.get("secondary_archetype")
    advisor.hard_mode = bool(case.get("hard_mode", True))
    advisor.owned_gifts = list(case.get("owned_gifts") or [])
    advisor.watchdog.hard_mode = advisor.hard_mode
    names = list(case.get("pack_names") or [])
    weights = list(case.get("legacy_weights") or ([-5] * len(names)))
    res = advisor.choose_theme_pack(
        floor=int(case.get("floor", 1) or 1),
        hard_mode=advisor.hard_mode,
        pack_names=names,
        legacy_weights=weights,
        refreshes_left=int(case.get("refreshes_left", 0) or 0),
    )
    if res is None:
        return None, False, ""
    idx, should_refresh = res
    picked = names[idx] if 0 <= idx < len(names) else ""
    return idx, bool(should_refresh), picked


def _eval_trial_picks(advisor: MirrorExpertAdvisor, case: dict[str, Any]) -> list[int]:
    advisor.archetype = str(case.get("archetype") or "charge")
    advisor.hard_mode = True
    advisor.trial_ledger = {}
    advisor.owned_gifts = []
    advisor.watchdog.hard_mode = True
    order = advisor.choose_trial_gift_order(
        floor=int(case.get("floor", 1) or 1),
        cards=list(case.get("cards") or []),
        pick_count=int(case.get("pick_count", 1) or 1),
    )
    return list(order or [])


def _coerce_memory_dict(mem: dict[str, Any] | Path | str | None) -> dict[str, Any]:
    if mem is None:
        return load_learned_memory(None)
    if isinstance(mem, dict):
        return deepcopy(mem)
    return load_learned_memory(Path(mem))


def evaluate_replay_gate(
    candidate_memory: dict[str, Any] | Path | str | None,
    baseline_memory: dict[str, Any] | Path | str | None = None,
    *,
    corpus_path: Path | str = DEFAULT_CORPUS_PATH,
    kb_path: Path | str = DEFAULT_KB_PATH,
    suite_path: Path | str = DEFAULT_SUITE_PATH,
    check_invariants: bool = True,
) -> dict[str, Any]:
    """在临时目录隔离运行四层硬门禁（不变式 / Rust 基准 / 历史宏观+苦难回放 / 战术回放）。"""
    resolved_kb = Path(kb_path)
    resolved_suite = Path(suite_path)
    resolved_corpus = Path(corpus_path)

    cand_dict = _coerce_memory_dict(candidate_memory)
    base_dict = _coerce_memory_dict(baseline_memory) if baseline_memory is not None else None
    compare_base = base_dict if base_dict is not None else cand_dict

    violations: list[str] = []
    failures: list[dict[str, Any]] = []

    if check_invariants:
        inv_violations = check_candidate_invariants(cand_dict, kb_path=resolved_kb, baseline_memory=base_dict)
        violations.extend(inv_violations)
        for msg in inv_violations:
            failures.append({"layer": "invariant", "reason": msg})

    rust_passed = 0
    rust_total = 0
    rust_failed = 0
    engine: ExpertEngine | None = None
    try:
        engine = ExpertEngine(kb_path=resolved_kb)
        suite = json.loads(resolved_suite.read_text(encoding="utf-8"))
        rust_report = engine.run_replay_suite(suite)
        rust_passed = int(rust_report.get("passed", 0) or 0)
        rust_total = int(rust_report.get("total", 0) or 0)
        rust_failed = int(rust_report.get("failed", 0) or 0)
        if rust_failed > 0:
            msg = f"Rust 离线基准失败 {rust_failed}/{rust_total} 项"
            violations.append(msg)
            failures.append({"layer": "rust_suite", "reason": msg})
    except Exception as exc:
        msg = f"Rust 离线基准执行异常: {exc}"
        violations.append(msg)
        failures.append({"layer": "rust_suite", "reason": msg})

    if not resolved_corpus.is_file():
        msg = f"历史回放语料缺失: {resolved_corpus}"
        violations.append(msg)
        failures.append({"layer": "corpus", "reason": msg})
        return {
            "passed": False,
            "corpus_path": str(resolved_corpus),
            "corpus_hash": "",
            "cases_evaluated": rust_total,
            "rust_passed": rust_passed,
            "rust_total": rust_total,
            "rust_failed": rust_failed,
            "macro_cases": 0,
            "macro_changed": 0,
            "fatal_picks_introduced": 0,
            "danger_regression": 0.0,
            "max_single_danger_jump": 0.0,
            "trial_cases": 0,
            "trial_changed": 0,
            "lethal_trial_picks_introduced": 0,
            "tactics_cases": 0,
            "ego_waste_violations": 0,
            "rescue_misses": 0,
            "mutated_live_before_gate": False,
            "violations": violations,
            "failures": failures,
        }

    corpus = json.loads(resolved_corpus.read_text(encoding="utf-8"))
    macro_cases = list(corpus.get("macro_cases") or [])
    trial_cases = list(corpus.get("trial_cases") or [])
    tactics_cases = list(corpus.get("tactics_cases") or [])
    c_hash = corpus_digest(corpus)
    total_corpus_cases = len(macro_cases) + len(trial_cases) + len(tactics_cases)
    if total_corpus_cases < MIN_CORPUS_CASES:
        msg = f"历史回放语料用例不足: {total_corpus_cases} < {MIN_CORPUS_CASES}"
        violations.append(msg)
        failures.append({"layer": "corpus", "reason": msg})

    rules = _load_kb_pack_rules(resolved_kb)
    macro_changed = 0
    fatal_picks_introduced = 0
    base_danger_sum = 0.0
    cand_danger_sum = 0.0
    max_single_danger_jump = 0.0
    trial_changed = 0
    lethal_trial_picks_introduced = 0
    ego_waste_violations = 0
    rescue_misses = 0

    with tempfile.TemporaryDirectory(prefix="aalc_replay_gate_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        cand_path = tmp_dir / "candidate.json"
        base_path = tmp_dir / "baseline.json"
        cand_path.write_text(json.dumps(cand_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        base_path.write_text(json.dumps(compare_base, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        if engine is not None:
            adv_cand = MirrorExpertAdvisor(engine=engine, memory_path=cand_path)
            adv_base = MirrorExpertAdvisor(engine=engine, memory_path=base_path)

            for case in macro_cases:
                floor = int(case.get("floor", 1) or 1)
                hard_mode = bool(case.get("hard_mode", True))
                names = list(case.get("pack_names") or [])
                b_idx, _b_ref, b_name = _eval_pack_pick(adv_base, case)
                c_idx, _c_ref, c_name = _eval_pack_pick(adv_cand, case)
                if b_idx != c_idx:
                    macro_changed += 1

                b_danger, b_fatal = _pack_risk_profile(b_name, floor, hard_mode, rules)
                c_danger, c_fatal = _pack_risk_profile(c_name, floor, hard_mode, rules)
                base_danger_sum += b_danger
                cand_danger_sum += c_danger
                delta = c_danger - b_danger
                if delta > max_single_danger_jump:
                    max_single_danger_jump = delta

                alt_safe_exists = any(not _pack_risk_profile(n, floor, hard_mode, rules)[1] for n in names)
                if c_fatal and not b_fatal and alt_safe_exists:
                    fatal_picks_introduced += 1
                    failures.append(
                        {
                            "layer": "macro_pack",
                            "case_id": case.get("id"),
                            "floor": floor,
                            "reason": f"引入致命卡包选择: {b_name} -> {c_name}",
                        }
                    )
                elif delta > MAX_SINGLE_DANGER_JUMP:
                    failures.append(
                        {
                            "layer": "macro_pack",
                            "case_id": case.get("id"),
                            "floor": floor,
                            "reason": f"单局卡包风险陡增: {b_name}({b_danger:.1f}) -> {c_name}({c_danger:.1f})",
                        }
                    )

            for case in trial_cases:
                b_order = _eval_trial_picks(adv_base, case)
                c_order = _eval_trial_picks(adv_cand, case)
                if b_order != c_order:
                    trial_changed += 1
                cards = list(case.get("cards") or [])
                b_lethal = sum(1 for i in b_order if 0 <= i < len(cards) and _trial_is_lethal(cards[i].get("trial_text", "")))
                c_lethal = sum(1 for i in c_order if 0 <= i < len(cards) and _trial_is_lethal(cards[i].get("trial_text", "")))
                if c_lethal > b_lethal:
                    lethal_trial_picks_introduced += c_lethal - b_lethal
                    failures.append(
                        {
                            "layer": "trial",
                            "case_id": case.get("id"),
                            "floor": case.get("floor"),
                            "reason": f"引入更多高危苦难选项: lethal {b_lethal} -> {c_lethal}",
                        }
                    )

    danger_regression = round((cand_danger_sum - base_danger_sum) / len(macro_cases), 3) if macro_cases else 0.0
    if fatal_picks_introduced > 0:
        violations.append(f"宏观卡包回放引入致命选择 {fatal_picks_introduced} 项")
    if danger_regression > MAX_DANGER_REGRESSION:
        violations.append(f"宏观卡包平均风险回归 {danger_regression:.2f} > {MAX_DANGER_REGRESSION:.2f}")
    if max_single_danger_jump > MAX_SINGLE_DANGER_JUMP:
        violations.append(f"单局卡包风险陡增 {max_single_danger_jump:.1f} > {MAX_SINGLE_DANGER_JUMP:.1f}")
    if lethal_trial_picks_introduced > 0:
        violations.append(f"苦难回放引入高危词条选择 {lethal_trial_picks_introduced} 项")

    tactical_params = cand_dict.get("tactical_params") if isinstance(cand_dict.get("tactical_params"), dict) else {}
    try:
        eff_heal_hp = int(tactical_params.get("proactive_heal_hp_threshold", 55))
    except (TypeError, ValueError):
        eff_heal_hp = 55
    try:
        eff_sp_thr = int(tactical_params.get("proactive_sp_threshold", -5))
    except (TypeError, ValueError):
        eff_sp_thr = -5

    for case in tactics_cases:
        kind = case.get("kind")
        if kind == "clash_ego":
            got_ego = _needs_clash_ego(
                floor=int(case.get("floor", 1) or 1),
                verdict=str(case.get("verdict") or ""),
                bad_count=int(case.get("bad_count", 0) or 0),
                hp=case.get("hp"),
                sp=case.get("sp"),
            )
            expect_ego = bool(case.get("expect_ego", False))
            if expect_ego and not got_ego:
                rescue_misses += 1
                failures.append({"layer": "tactics", "case_id": case.get("id"), "reason": "劣势救场漏开 E.G.O"})
            elif not expect_ego and got_ego:
                ego_waste_violations += 1
                failures.append({"layer": "tactics", "case_id": case.get("id"), "reason": "安全/优势局误开 E.G.O 浪费"})
        elif kind == "post_p_heal":
            plan = plan_post_p_board(
                list(case.get("slot_states") or []),
                archetype=str(case.get("archetype") or "charge"),
                floor=int(case.get("floor", 1) or 1),
                proactive_heal_hp=eff_heal_hp,
                proactive_sp_threshold=eff_sp_thr,
            )
            got_heal = any(a.get("action") == "use_heal_ego" for a in (plan.get("actions") or []))
            expect_heal = bool(case.get("expect_heal", False))
            if expect_heal and not got_heal:
                rescue_misses += 1
                failures.append(
                    {
                        "layer": "tactics",
                        "case_id": case.get("id"),
                        "reason": f"残血未触发主动治疗 (thr={eff_heal_hp})",
                    }
                )
            elif not expect_heal and got_heal:
                ego_waste_violations += 1
                failures.append(
                    {
                        "layer": "tactics",
                        "case_id": case.get("id"),
                        "reason": f"健康血线误开治疗 E.G.O 浪费 (thr={eff_heal_hp})",
                    }
                )

    if ego_waste_violations > 0:
        violations.append(f"战术回放发现 E.G.O 浪费违规 {ego_waste_violations} 项")
    if rescue_misses > 0:
        violations.append(f"战术回放发现救场漏触发 {rescue_misses} 项")

    return {
        "passed": len(violations) == 0,
        "corpus_path": str(resolved_corpus),
        "corpus_hash": c_hash,
        "cases_evaluated": rust_total + total_corpus_cases,
        "rust_passed": rust_passed,
        "rust_total": rust_total,
        "rust_failed": rust_failed,
        "macro_cases": len(macro_cases),
        "macro_changed": macro_changed,
        "fatal_picks_introduced": fatal_picks_introduced,
        "danger_regression": danger_regression,
        "max_single_danger_jump": round(max_single_danger_jump, 3),
        "trial_cases": len(trial_cases),
        "trial_changed": trial_changed,
        "lethal_trial_picks_introduced": lethal_trial_picks_introduced,
        "tactics_cases": len(tactics_cases),
        "ego_waste_violations": ego_waste_violations,
        "rescue_misses": rescue_misses,
        "mutated_live_before_gate": False,
        "violations": violations,
        "failures": failures,
    }


__all__ = [
    "DEFAULT_CORPUS_PATH",
    "DEFAULT_LEARNED_MEMORY_PATH",
    "DEFAULT_SUITE_PATH",
    "MIN_CORPUS_CASES",
    "build_historical_corpus",
    "check_candidate_invariants",
    "corpus_digest",
    "evaluate_replay_gate",
    "load_safe_pack_tokens",
    "lookup_pack_rule",
    "matches_safe_pack",
]
