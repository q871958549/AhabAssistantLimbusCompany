"""离线回放与高难战术基准测试台。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from module.expert import DEFAULT_KB_PATH, ExpertEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUITE_PATH = REPO_ROOT / "assets" / "knowledge" / "replay_scenarios.json"


def run_offline_suite(
    suite_path: Path = DEFAULT_SUITE_PATH,
    kb_path: Path = DEFAULT_KB_PATH,
) -> dict:
    """加载场景集与知识库并调用 Rust 核心执行全套离线基准测试。"""
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    engine = ExpertEngine(kb_path=kb_path)
    return engine.run_replay_suite(suite)


def _matches_safe_pack(pack_key: str, safe_tokens: list[str]) -> bool:
    low = str(pack_key or "").strip().lower()
    if not low:
        return False
    return any(tok in low or (len(low) >= 2 and low in tok) for tok in safe_tokens)


def evaluate_full_regression(
    *,
    suite_path: Path = DEFAULT_SUITE_PATH,
    kb_path: Path = DEFAULT_KB_PATH,
    candidate_memory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """执行 Rust 离线基准测试并校验候选 learned_memory 安全不变式。"""
    report = run_offline_suite(suite_path=suite_path, kb_path=kb_path)
    rust_passed = int(report.get("passed", 0) or 0)
    rust_total = int(report.get("total", 0) or 0)
    rust_failed = int(report.get("failed", 0) or 0)
    violations: list[str] = []
    if rust_failed > 0:
        violations.append(f"Rust 离线基准失败 {rust_failed}/{rust_total} 项")

    if candidate_memory is not None:
        safe_tokens: list[str] = []
        if kb_path.is_file():
            try:
                kb_data = json.loads(kb_path.read_text(encoding="utf-8"))
                for rule in kb_data.get("dangerous_packs") or []:
                    if not isinstance(rule, dict):
                        continue
                    try:
                        base_danger = float(rule.get("base_danger", 99.0))
                    except (TypeError, ValueError):
                        continue
                    if base_danger <= 12.0:
                        for raw_tok in str(rule.get("keyword") or "").split("/"):
                            tok = raw_tok.strip().lower()
                            if tok:
                                safe_tokens.append(tok)
            except (OSError, ValueError):
                safe_tokens = []

        for field_name in ("pack_danger_overrides", "trial_keyword_overrides"):
            raw_map = candidate_memory.get(field_name)
            if raw_map is None:
                continue
            if not isinstance(raw_map, dict):
                violations.append(f"{field_name} 必须为字典")
                continue
            for key, raw_val in raw_map.items():
                try:
                    num = float(raw_val)
                except (TypeError, ValueError):
                    violations.append(f"{field_name}[{key}] 非数值: {raw_val}")
                    continue
                if not math.isfinite(num) or not (0.0 <= num <= 60.0):
                    violations.append(f"{field_name}[{key}] 超出安全范围 [0, 60]: {num}")
                elif field_name == "pack_danger_overrides" and _matches_safe_pack(key, safe_tokens) and num > 12.0:
                    violations.append(f"禁止污染安全卡包权重: {key}={num}")

        if "combat_escalation_floor" in candidate_memory:
            try:
                esc_floor = int(candidate_memory["combat_escalation_floor"])
                if not (1 <= esc_floor <= 15):
                    violations.append(f"combat_escalation_floor 超出 [1, 15]: {esc_floor}")
            except (TypeError, ValueError):
                violations.append("combat_escalation_floor 必须为整数")

        tactical = candidate_memory.get("tactical_params")
        if isinstance(tactical, dict) and "proactive_heal_hp_threshold" in tactical:
            try:
                heal_thr = int(tactical["proactive_heal_hp_threshold"])
                if not (35 <= heal_thr <= 85):
                    violations.append(f"proactive_heal_hp_threshold 超出 [35, 85]: {heal_thr}")
            except (TypeError, ValueError):
                violations.append("proactive_heal_hp_threshold 必须为整数")

    return {
        "passed": len(violations) == 0 and rust_failed == 0,
        "rust_passed": rust_passed,
        "rust_total": rust_total,
        "rust_failed": rust_failed,
        "violations": violations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="运行 AALC Rust 专家决策引擎离线回放基准")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE_PATH), help="回放场景 JSON 路径")
    parser.add_argument("--kb", default=str(DEFAULT_KB_PATH), help="知识库 JSON 路径")
    args = parser.parse_args(argv)

    report = run_offline_suite(suite_path=Path(args.suite), kb_path=Path(args.kb))
    sys.stdout.write(
        f"离线回放结果: {report['passed']}/{report['total']} passed, "
        f"total_elapsed={report['total_elapsed_us']} us\n"
    )
    for case in report["cases"]:
        mark = "PASS" if case["passed"] else "FAIL"
        sys.stdout.write(f"  [{mark}] ({case['kind']}, {case['elapsed_us']} us) {case['name']}: {case['summary']}\n")
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
