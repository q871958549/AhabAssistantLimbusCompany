"""本地 Google Gemini CLI 教练桥接模块：异常归因、录像离线复盘与安全策略覆盖学习。"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from module.expert import ExpertEngine
from module.expert.self_audit import (
    DEFAULT_LEARNED_MEMORY_PATH,
    SelfAuditWatchdog,
    load_learned_memory,
    save_learned_memory,
)
from module.logger import log

_FALLBACK_GEMINI_PATH = "/home/timmy/.local/bin/gemini"


def resolve_gemini_binary() -> str | None:
    """按环境变量 -> PATH -> 默认用户路径查找本地 gemini CLI 可执行文件。"""
    env_bin = os.environ.get("GEMINI_CLI_BIN", "").strip()
    if env_bin and Path(env_bin).is_file():
        return env_bin
    on_path = shutil.which("gemini")
    if on_path:
        return on_path
    if Path(_FALLBACK_GEMINI_PATH).is_file():
        return _FALLBACK_GEMINI_PATH
    return None


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    first = text.find("{")
    last = text.rfind("}")
    if first >= 0 and last > first:
        return text[first : last + 1]
    return text


def parse_gemini_coaching_payload(stdout: str) -> dict[str, Any] | None:
    """解析 `gemini -p ... --output-format json` 外层信封及内层 JSON 建议。"""
    if not stdout or not stdout.strip():
        return None
    try:
        envelope = json.loads(stdout)
    except ValueError:
        envelope = None

    inner_text = stdout
    if isinstance(envelope, dict) and isinstance(envelope.get("response"), str):
        inner_text = envelope["response"]
    elif isinstance(envelope, dict) and "diagnosis" in envelope:
        return envelope

    cleaned = _strip_code_fences(inner_text)
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _merge_validated_overrides(memory_path: Path, coach_json: dict[str, Any]) -> dict[str, Any]:
    from copy import deepcopy

    from module.expert.replay_gate import evaluate_replay_gate

    mem = load_learned_memory(memory_path)
    candidate = deepcopy(mem)
    changed = False
    for field_name in ("pack_danger_overrides", "trial_keyword_overrides"):
        raw_map = coach_json.get(field_name)
        if not isinstance(raw_map, dict):
            continue
        target = candidate.setdefault(field_name, {})
        for key, val in raw_map.items():
            clean_key = str(key).strip()
            if not clean_key:
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if 0.0 <= num <= 60.0:
                next_val = max(float(target.get(clean_key, 0.0)), round(num, 2))
                if target.get(clean_key) != next_val:
                    target[clean_key] = next_val
                    changed = True
    if not changed:
        return mem
    report = evaluate_replay_gate(candidate, baseline_memory=mem)
    if not report.get("passed"):
        log.warning(f"Gemini 教练建议未通过历史回放门禁，已拒绝写入: {report.get('violations')}")
        return mem
    save_learned_memory(candidate, memory_path)
    return candidate


class GeminiCoach:
    """用本地 Google Gemini CLI 担任 15 牢高玩战术教练并自动更新长期记忆。"""

    def __init__(
        self,
        *,
        gemini_bin: str | None = None,
        model: str | None = None,
        learned_memory_path: Path | str | None = None,
    ) -> None:
        self.gemini_bin = gemini_bin or resolve_gemini_binary()
        self.model = model or os.environ.get("GEMINI_CLI_MODEL", "").strip() or None
        self.learned_memory_path = (
            Path(learned_memory_path) if learned_memory_path else DEFAULT_LEARNED_MEMORY_PATH
        )

    def _build_prompt(self, payload: dict[str, Any]) -> str:
        serialized = json.dumps(payload, ensure_ascii=False)[:6000]
        return (
            "You are a Limbus Company Season 8 15-Floor HARD Mirror Dungeon expert tactician. "
            "Analyze the telemetry anomaly/audit below concisely and return ONLY strict JSON with no markdown prose:\n"
            "{\n"
            '  "diagnosis": "short root cause in Chinese",\n'
            '  "suspected_code_bug": "module/function or none",\n'
            '  "pack_danger_overrides": {"pack_keyword": number_between_0_and_60},\n'
            '  "trial_keyword_overrides": {"trial_keyword": number_between_0_and_60},\n'
            '  "tactical_advice": ["actionable item 1", "actionable item 2"]\n'
            "}\n\n"
            f"Telemetry:\n{serialized}"
        )

    def analyze_anomaly(
        self,
        anomaly: dict[str, Any],
        *,
        learned_memory_path: Path | str | None = None,
        timeout: int = 45,
    ) -> dict[str, Any] | None:
        """调用本地 `gemini -p` 分析单条战损/自检异常，并将校验通过的策略权重落盘。"""
        mem_path = Path(learned_memory_path) if learned_memory_path else self.learned_memory_path
        binary = self.gemini_bin
        if not binary:
            log.debug("未检测到本地 gemini CLI，跳过远程教练诊断")
            return None

        prompt = self._build_prompt(anomaly)
        cmd = [binary]
        if self.model:
            cmd.extend(["-m", self.model])
        cmd.extend(["-p", prompt, "--output-format", "json"])
        env = os.environ.copy()
        env["TERM"] = "dumb"
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                env=env,
                start_new_session=True,
                capture_output=True,
                text=True,
                timeout=max(5, int(timeout)),
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning(f"Gemini CLI 教练调用超时或失败：{exc}")
            return None

        if proc.returncode != 0:
            err_tail = proc.stderr.strip()[-260:] if proc.stderr else ""
            log.warning(f"Gemini CLI 返回非零退出码 ({proc.returncode})：{err_tail}")
            return None

        coach_json = parse_gemini_coaching_payload(proc.stdout)
        if not coach_json:
            log.warning("Gemini CLI 返回体未能解析为结构化教练 JSON")
            return None

        _merge_validated_overrides(mem_path, coach_json)
        anomalies_dir = mem_path.parent / "anomalies"
        anomalies_dir.mkdir(parents=True, exist_ok=True)
        out_path = anomalies_dir / f"coach_{time.strftime('%Y%m%d_%H%M%S')}.json"
        out_path.write_text(json.dumps(coach_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log.info(f"Gemini 教练诊断已落盘：{out_path} -> {coach_json.get('diagnosis', '')}")
        return coach_json

    def audit_recordings_dir(
        self,
        recordings_dir: Path | str,
        *,
        run_gemini: bool = False,
        timeout: int = 60,
    ) -> dict[str, Any]:
        """离线回放 `recordings/` 中的苦难与主题包决策日志，统计并学习异常。"""
        root = Path(recordings_dir)
        files = sorted(
            p
            for p in root.rglob("*.json")
            if p.name != "learned_memory.json" and "anomalies" not in p.parts
        )

        engine = ExpertEngine()
        watchdog = SelfAuditWatchdog(
            hard_mode=True,
            memory_path=self.learned_memory_path,
            anomalies_dir=self.learned_memory_path.parent / "anomalies",
        )

        inspected = 0
        all_anomalies: list[dict[str, Any]] = []
        trial_checks = 0
        pack_checks = 0

        for json_file in files:
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            stage = str(data.get("stage") or "")
            meta = data.get("metadata") or {}
            req = meta.get("request") or {}
            inspected += 1

            if stage.startswith("mirror_trial_") and req.get("choices"):
                trial_checks += 1
                floor = int(req.get("floor") or 1)
                # 审计原始录像里保存的旧打分结果，捕捉历史漏判
                recorded_res = meta.get("result") or {}
                if recorded_res:
                    _, found = watchdog.audit_trial_decision(floor, req["choices"], recorded_res)
                    for item in found:
                        item["source"] = str(json_file)
                        item["phase"] = "recorded_legacy"
                        all_anomalies.append(item)

                # 同时用当前最新 Rust 引擎重算，校验 Bug 是否已被修复
                fresh_res = engine.score_trial_choices(req)
                _, fresh_found = watchdog.audit_trial_decision(floor, req["choices"], fresh_res)
                for item in fresh_found:
                    item["source"] = str(json_file)
                    item["phase"] = "current_engine"
                    all_anomalies.append(item)

            elif stage.startswith("mirror_pack_") and req.get("candidates"):
                pack_checks += 1
                floor = int(req.get("floor") or 1)
                recorded_dec = meta.get("decision") or {}
                cands = [str(c.get("name") or "") for c in req["candidates"]]
                if recorded_dec:
                    found = watchdog.audit_pack_decision(floor, cands, recorded_dec)
                    for item in found:
                        item["source"] = str(json_file)
                        item["phase"] = "recorded_legacy"
                        all_anomalies.append(item)

                fresh_dec = engine.rank_theme_packs(req)
                fresh_found = watchdog.audit_pack_decision(floor, cands, fresh_dec)
                for item in fresh_found:
                    item["source"] = str(json_file)
                    item["phase"] = "current_engine"
                    all_anomalies.append(item)

        summary: dict[str, Any] = {
            "recordings_dir": str(root),
            "files_inspected": inspected,
            "trial_checks": trial_checks,
            "pack_checks": pack_checks,
            "anomalies_found": len(all_anomalies),
            "legacy_anomalies": sum(1 for a in all_anomalies if a.get("phase") == "recorded_legacy"),
            "current_engine_anomalies": sum(1 for a in all_anomalies if a.get("phase") == "current_engine"),
            "anomalies": all_anomalies[:30],
        }

        if run_gemini and all_anomalies:
            gemini_report = self.analyze_anomaly(
                {
                    "summary": {k: v for k, v in summary.items() if k != "anomalies"},
                    "sample_anomalies": all_anomalies[:6],
                },
                learned_memory_path=self.learned_memory_path,
                timeout=timeout,
            )
            summary["gemini_report"] = gemini_report

        return summary


__all__ = [
    "GeminiCoach",
    "parse_gemini_coaching_payload",
    "resolve_gemini_binary",
]
