"""策略门禁模块：管理 learned_memory 版本快照、离线回放校验、KPI 账本与自动回滚。"""

from __future__ import annotations

import fcntl
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from module.expert.local_coach import MAX_OVERRIDE_DELTA, OVERRIDE_MAX, OVERRIDE_MIN
from module.expert.replay_harness import DEFAULT_KB_PATH, _matches_safe_pack
from module.expert.self_audit import DEFAULT_LEARNED_MEMORY_PATH, load_learned_memory, save_learned_memory
from module.logger import log

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MIN_EVAL_RUNS = 2
DEFAULT_ROLLBACK_MARGIN = 10.0
DEFAULT_REPLAY_TIMEOUT_SEC = 60.0

_SKIP_OUTCOMES = frozenset({"stopped_low_modules", "lobby_ocr_failed", "running"})

ReplayRunner = Callable[..., bool | int | dict[str, Any]]


def compute_run_score(metrics: dict[str, Any]) -> float:
    """根据楼层推进、战损、卡死超时与异常结局计算可审计的单局 KPI 分数。

    评分规则（分值越高越好）：
    - 基础楼层分：`+10.0 * max_floor`
    - 正常通关奖励：`+15.0`（当 `outcome == "completed"`）
    - 减员惩罚：`-6.0 * casualties`
    - 战斗超时/卡死惩罚：`-8.0 * battle_timeouts - 5.0 * battle_stalls`
    - 战败/无望撤退惩罚：`-8.0 * defeats - 4.0 * hopeless_aborts`
    - 异常结局惩罚：
      - `hopeless_forfeit_failed`: `-25.0`
      - 其他 `hopeless*` / `exception:*` / `stuck_*` / `timeout`: `-20.0`
      - `forfeited`: `-12.0`
      - `display_lost`: `-10.0`
    """
    max_floor = max(0, int(metrics.get("max_floor") or 0))
    casualties = max(0, int(metrics.get("casualties") or 0))
    battle_timeouts = max(0, int(metrics.get("battle_timeouts") or 0))
    battle_stalls = max(0, int(metrics.get("battle_stalls") or 0))
    defeats = max(0, int(metrics.get("defeats") or 0))
    hopeless_aborts = max(0, int(metrics.get("hopeless_aborts") or 0))
    outcome = str(metrics.get("outcome") or "").strip().lower()

    score = 10.0 * max_floor
    if outcome == "completed":
        score += 15.0
    elif outcome == "hopeless_forfeit_failed":
        score -= 25.0
    elif (
        outcome.startswith("hopeless")
        or outcome.startswith("exception:")
        or outcome.startswith("stuck_")
        or outcome == "timeout"
    ):
        score -= 20.0
    elif outcome == "forfeited":
        score -= 12.0
    elif outcome == "display_lost":
        score -= 10.0

    score -= 6.0 * casualties
    score -= 8.0 * battle_timeouts
    score -= 5.0 * battle_stalls
    score -= 8.0 * defeats
    score -= 4.0 * hopeless_aborts
    return round(score, 2)


def _load_safe_pack_tokens(kb_path: Path = DEFAULT_KB_PATH) -> list[str]:
    """从知识库加载 base_danger <= 12.0 的安全主题包匹配词条。"""
    safe_tokens: list[str] = []
    if not kb_path.is_file():
        return safe_tokens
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
        return []
    return safe_tokens


def _check_candidate_invariants(
    candidate_memory: dict[str, Any],
    kb_path: Path = DEFAULT_KB_PATH,
    *,
    baseline_memory: dict[str, Any] | None = None,
) -> list[str]:
    """校验候选 learned_memory 的安全边界与新增/变更安全卡包零污染不变式。"""
    violations: list[str] = []
    safe_tokens = _load_safe_pack_tokens(kb_path)
    base_packs = (
        baseline_memory.get("pack_danger_overrides")
        if isinstance(baseline_memory, dict) and isinstance(baseline_memory.get("pack_danger_overrides"), dict)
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
            if not math.isfinite(num) or not (0.0 <= num <= 60.0):
                violations.append(f"{field_name}[{key}] 超出安全范围 [0, 60]: {num}")
            elif field_name == "pack_danger_overrides" and _matches_safe_pack(key, safe_tokens) and num > 12.0:
                # 既有记忆中未被本轮提案改动的历史条目不阻塞其他有效字段升级
                if baseline_memory is not None and key in base_packs:
                    try:
                        if float(base_packs[key]) == num:
                            continue
                    except (TypeError, ValueError):
                        pass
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

    return violations


def _default_replay_gate(
    memory_path: Path,
    candidate_memory: dict[str, Any],
    *,
    baseline_memory: dict[str, Any] | None = None,
    timeout: float = DEFAULT_REPLAY_TIMEOUT_SEC,
) -> dict[str, Any]:
    """默认离线门禁：校验目标路径候选记忆不变式并运行 `.venv/bin/python -m module.expert.replay_harness`。"""
    target_memory = load_learned_memory(memory_path) if memory_path.is_file() else candidate_memory
    violations = _check_candidate_invariants(target_memory, baseline_memory=baseline_memory)
    if violations:
        return {
            "passed": False,
            "returncode": 1,
            "violations": violations,
            "reason": "; ".join(violations[:4]),
            "memory_path": str(memory_path),
        }

    venv_py = REPO_ROOT / ".venv" / "bin" / "python"
    python_bin = str(venv_py) if venv_py.is_file() else sys.executable
    env = os.environ.copy()
    env["AALC_LEARNED_MEMORY_PATH"] = str(memory_path)
    try:
        proc = subprocess.run(
            [python_bin, "-m", "module.expert.replay_harness"],
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=max(5.0, float(timeout)),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "passed": False,
            "returncode": -1,
            "violations": [f"replay_harness 执行失败: {exc}"],
            "reason": str(exc),
            "memory_path": str(memory_path),
        }

    passed = proc.returncode == 0
    return {
        "passed": passed,
        "returncode": proc.returncode,
        "violations": [] if passed else [f"replay_harness 返回退出码 {proc.returncode}"],
        "output_tail": (proc.stdout or proc.stderr or "").strip()[-400:],
        "memory_path": str(memory_path),
    }


def _filter_proposal_overrides(
    proposal: dict[str, Any],
    current_memory: dict[str, Any],
    *,
    kb_path: Path = DEFAULT_KB_PATH,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool, int]:
    """筛选并钳位提案覆写字段：丢弃非法键或受保护安全卡包键并记录原因，保留其余有效键。"""
    safe_tokens = _load_safe_pack_tokens(kb_path)
    filtered: dict[str, dict[str, float]] = {}
    dropped: list[dict[str, Any]] = []
    had_raw_overrides = False
    surviving_count = 0

    for field_name in ("pack_danger_overrides", "trial_keyword_overrides"):
        raw_map = proposal.get(field_name)
        if not isinstance(raw_map, dict):
            continue
        if raw_map:
            had_raw_overrides = True
        cur_map = current_memory.get(field_name) if isinstance(current_memory.get(field_name), dict) else {}
        kept: dict[str, float] = {}
        for raw_key, raw_val in raw_map.items():
            if not isinstance(raw_key, str) or not raw_key.strip() or len(raw_key.strip()) > 80:
                dropped.append({"field": field_name, "key": str(raw_key), "value": raw_val, "reason": "invalid_key"})
                continue
            clean_key = raw_key.strip()
            if isinstance(raw_val, bool):
                dropped.append({"field": field_name, "key": clean_key, "value": raw_val, "reason": "invalid_type"})
                continue
            try:
                num = float(raw_val)
            except (TypeError, ValueError):
                dropped.append({"field": field_name, "key": clean_key, "value": raw_val, "reason": "non_numeric"})
                continue
            if not math.isfinite(num):
                dropped.append({"field": field_name, "key": clean_key, "value": str(raw_val), "reason": "non_finite"})
                continue

            try:
                cur_val = float(cur_map.get(clean_key, 0.0))
            except (TypeError, ValueError):
                cur_val = 0.0
            if not math.isfinite(cur_val):
                cur_val = 0.0
            delta = max(-MAX_OVERRIDE_DELTA, min(MAX_OVERRIDE_DELTA, num - cur_val))
            bounded = round(max(OVERRIDE_MIN, min(OVERRIDE_MAX, cur_val + delta)), 2)

            if field_name == "pack_danger_overrides" and _matches_safe_pack(clean_key, safe_tokens) and bounded > 12.0:
                dropped.append(
                    {
                        "field": field_name,
                        "key": clean_key,
                        "value": round(num, 2),
                        "clamped": bounded,
                        "reason": "safe_pack_protected",
                    }
                )
                continue

            kept[clean_key] = bounded
            surviving_count += 1
        filtered[field_name] = kept

    return filtered, dropped, had_raw_overrides, surviving_count


def _merge_clamped_overrides(memory_path: Path, proposal: dict[str, Any]) -> dict[str, Any]:
    """按 [0, 60] 与单次 |delta| <= 15 钳位并直接覆写权重（允许双向升降学习）。"""
    mem = load_learned_memory(memory_path)
    for field_name in ("pack_danger_overrides", "trial_keyword_overrides"):
        raw_map = proposal.get(field_name)
        if not isinstance(raw_map, dict):
            continue
        target = mem.setdefault(field_name, {})
        for key, val in raw_map.items():
            if not isinstance(key, str) or isinstance(val, bool):
                continue
            clean_key = key.strip()
            if not clean_key:
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(num):
                continue
            try:
                cur_val = float(target.get(clean_key, 0.0))
            except (TypeError, ValueError):
                cur_val = 0.0
            if not math.isfinite(cur_val):
                cur_val = 0.0
            delta = max(-MAX_OVERRIDE_DELTA, min(MAX_OVERRIDE_DELTA, num - cur_val))
            bounded = max(OVERRIDE_MIN, min(OVERRIDE_MAX, cur_val + delta))
            target[clean_key] = round(bounded, 2)
    save_learned_memory(mem, memory_path)
    return mem


def _extract_run_metrics(
    run_dir_or_summary: Path | str | dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """从运行目录或摘要字典提取标准化 KPI 指标；返回 (summary, run_id, run_dir)。"""
    if isinstance(run_dir_or_summary, dict):
        summary = run_dir_or_summary
        run_dir_str = str(summary.get("run_dir")) if summary.get("run_dir") else None
        run_id = str(summary.get("run_id") or (Path(run_dir_str).name if run_dir_str else "") or "")
        return summary, (run_id or None), run_dir_str

    path = Path(run_dir_or_summary)
    if path.is_dir():
        summary_path = path / "cycle_summary.json"
        run_dir_str = str(path)
        run_id = path.name
    else:
        summary_path = path
        run_dir_str = str(path.parent)
        run_id = path.parent.name if path.name == "cycle_summary.json" else path.stem

    if not summary_path.is_file():
        return None, run_id, run_dir_str
    try:
        parsed = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, run_id, run_dir_str
    if not isinstance(parsed, dict):
        return None, run_id, run_dir_str
    return parsed, run_id, run_dir_str


def _comparable_rows(rows: list[dict]) -> list[dict]:
    """Legacy managed entries counted interruptions and settlement segments as separate runs."""
    seen = set()
    result = []
    for row in rows:
        if row.get("event") != "run":
            continue
        if row.get("mode") == "endless_15f":
            opening = row.get("opening_run")
            if opening:
                if not isinstance(opening, str) or opening in seen:
                    continue
                seen.add(opening)
            elif Path(str(row.get("run_dir") or "")).parent.name == "mirror_loop":
                continue
        result.append(row)
    return result


class PolicyGate:
    """管理 learned_memory 版本化快照、离线门禁应用、KPI 账本与性能退化自动回滚。"""

    def __init__(
        self,
        *,
        memory_path: Path | str | None = None,
        memory_dir: Path | str | None = None,
        replay_runner: ReplayRunner | None = None,
        replay_timeout: float = DEFAULT_REPLAY_TIMEOUT_SEC,
    ) -> None:
        if memory_path is not None:
            self.memory_path = Path(memory_path)
            self.memory_dir = self.memory_path.parent
        elif memory_dir is not None:
            self.memory_dir = Path(memory_dir)
            self.memory_path = self.memory_dir / "learned_memory.json"
        else:
            self.memory_path = DEFAULT_LEARNED_MEMORY_PATH
            self.memory_dir = self.memory_path.parent

        self.history_dir = self.memory_dir / "history"
        self.state_path = self.history_dir / "state.json"
        self.ledger_path = self.memory_dir / "ledger.jsonl"
        self.proposals_dir = self.memory_dir / "proposals"
        self.lock_path = self.history_dir / ".policy_gate.lock"
        self.replay_runner = replay_runner
        self.replay_timeout = max(5.0, float(replay_timeout))

    @staticmethod
    def _version_filename(version: int) -> str:
        return f"v{int(version):04d}.json"

    def _snapshot_path(self, version: int) -> Path:
        return self.history_dir / self._version_filename(version)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cur = int(raw.get("current_version", 0) or 0)
                    nxt = int(raw.get("next_version", max(1, cur + 1)) or max(1, cur + 1))
                    accepted = [int(v) for v in (raw.get("accepted_versions") or []) if int(v) > 0]
                    return {
                        "current_version": max(0, cur),
                        "next_version": max(cur + 1, nxt),
                        "accepted_versions": accepted,
                        "updated_at": str(raw.get("updated_at") or ""),
                    }
            except (OSError, ValueError, TypeError):
                pass
        return {
            "current_version": 0,
            "next_version": 1,
            "accepted_versions": [],
            "updated_at": "",
        }

    def _save_state(self, state: dict[str, Any]) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "current_version": int(state["current_version"]),
            "next_version": int(state["next_version"]),
            "accepted_versions": [int(v) for v in state.get("accepted_versions", [])],
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.state_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _append_ledger(self, record: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **record,
        }
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _read_ledger(self) -> list[dict[str, Any]]:
        if not self.ledger_path.is_file():
            return []
        rows: list[dict[str, Any]] = []
        try:
            for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                    if isinstance(item, dict):
                        rows.append(item)
                except ValueError:
                    continue
        except OSError:
            return []
        return rows

    def _write_snapshot(self, version: int, memory: dict[str, Any]) -> Path:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        snap = self._snapshot_path(version)
        snap.write_text(json.dumps(memory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return snap

    def _ensure_baseline_locked(self) -> dict[str, Any]:
        state = self._load_state()
        if state["current_version"] > 0:
            return state
        baseline_mem = load_learned_memory(self.memory_path)
        self._write_snapshot(1, baseline_mem)
        state = {
            "current_version": 1,
            "next_version": 2,
            "accepted_versions": [1],
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        self._save_state(state)
        self._append_ledger(
            {
                "event": "baseline",
                "version": 1,
                "snapshot": self._version_filename(1),
            }
        )
        return state

    def _run_replay_gate(
        self,
        candidate_memory: dict[str, Any],
        *,
        baseline_memory: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.replay_runner is None:
            return _default_replay_gate(
                self.memory_path,
                candidate_memory,
                baseline_memory=baseline_memory,
                timeout=self.replay_timeout,
            )

        try:
            sig = inspect.signature(self.replay_runner)
            params = [
                p
                for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            if len(params) == 0 and not has_varargs:
                raw_res = self.replay_runner()
            elif len(params) == 1:
                arg = candidate_memory if params[0].name in {"memory", "candidate", "candidate_memory"} else self.memory_path
                raw_res = self.replay_runner(arg)
            else:
                raw_res = self.replay_runner(self.memory_path, candidate_memory)
        except Exception as exc:
            return {
                "passed": False,
                "returncode": -1,
                "violations": [f"replay_runner 异常: {exc}"],
                "reason": str(exc),
            }

        if isinstance(raw_res, dict):
            passed = bool(raw_res.get("passed", False))
            return {"passed": passed, **raw_res}
        if isinstance(raw_res, bool):
            return {"passed": raw_res, "violations": [] if raw_res else ["replay_runner 返回 False"]}
        if isinstance(raw_res, int):
            passed = raw_res == 0
            return {"passed": passed, "returncode": raw_res, "violations": [] if passed else [f"exit={raw_res}"]}
        passed = bool(raw_res)
        return {"passed": passed, "violations": [] if passed else ["replay_runner 未通过"]}

    def _move_proposal_file(self, prop_path: Path | None, *, accepted: bool) -> str | None:
        if prop_path is None or not prop_path.is_file():
            return None
        dest_dir = self.proposals_dir / ("applied" if accepted else "rejected")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / prop_path.name
        if dest.exists():
            dest = dest_dir / f"{prop_path.stem}_{int(time.time() * 1000) % 100000:05d}{prop_path.suffix}"
        shutil.move(str(prop_path), str(dest))
        return str(dest)

    def _noop_apply(
        self,
        prop_path: Path | None,
        pre_version: int,
        proposal: dict[str, Any],
        dropped_keys: list[dict[str, Any]],
    ) -> dict[str, Any]:
        gate_res: dict[str, Any] = {
            "passed": True,
            "violations": [],
            "reason": "no_effective_override_changes",
            "memory_path": str(self.memory_path),
        }
        dest = self._move_proposal_file(prop_path, accepted=True)
        self._append_ledger(
            {
                "event": "noop",
                "version": pre_version,
                "run_id": proposal.get("run_id"),
                "reason": "no_effective_override_changes",
                "dropped_keys": dropped_keys,
                "proposal_dest": dest,
            }
        )
        return {
            "accepted": True,
            "noop": True,
            "version": pre_version,
            "snapshot": None,
            "proposal_dest": dest,
            "dropped_keys": dropped_keys,
            "gate": gate_res,
        }

    def apply(self, proposal_path_or_dict: Path | str | dict[str, Any]) -> dict[str, Any]:
        """快照当前记忆、合并提案权重、运行离线回放门禁；通过则落版，失败则恢复原记忆。"""
        prop_path: Path | None = None
        if isinstance(proposal_path_or_dict, (str, Path)):
            prop_path = Path(proposal_path_or_dict)
            if not prop_path.is_file():
                raise FileNotFoundError(f"Proposal file not found: {prop_path}")
            proposal = json.loads(prop_path.read_text(encoding="utf-8"))
            if not isinstance(proposal, dict):
                raise ValueError(f"Proposal JSON must be an object: {prop_path}")
        elif isinstance(proposal_path_or_dict, dict):
            proposal = dict(proposal_path_or_dict)
        else:
            raise TypeError("proposal_path_or_dict must be a Path, str, or dict")

        with self._locked():
            state = self._ensure_baseline_locked()
            pre_version = int(state["current_version"])
            had_memory_file = self.memory_path.is_file()
            pre_bytes = self.memory_path.read_bytes() if had_memory_file else None
            pre_memory = load_learned_memory(self.memory_path)

            filtered_proposal, dropped_keys, had_raw_overrides, surviving_count = _filter_proposal_overrides(
                proposal, pre_memory
            )

            if had_raw_overrides and surviving_count == 0:
                gate_res: dict[str, Any] = {
                    "passed": False,
                    "violations": [f"all_proposed_overrides_dropped:{len(dropped_keys)}"],
                    "reason": "all proposed overrides violated safety invariants or were invalid",
                    "memory_path": str(self.memory_path),
                }
                dest = self._move_proposal_file(prop_path, accepted=False)
                self._append_ledger(
                    {
                        "event": "reject",
                        "version": pre_version,
                        "run_id": proposal.get("run_id"),
                        "violations": gate_res["violations"],
                        "dropped_keys": dropped_keys,
                        "proposal_dest": dest,
                    }
                )
                return {
                    "accepted": False,
                    "version": pre_version,
                    "snapshot": None,
                    "proposal_dest": dest,
                    "dropped_keys": dropped_keys,
                    "gate": gate_res,
                }

            if surviving_count == 0:
                return self._noop_apply(prop_path, pre_version, proposal, dropped_keys)

            try:
                merged_mem = _merge_clamped_overrides(self.memory_path, filtered_proposal)
                candidate_memory = load_learned_memory(self.memory_path)
                if (
                    candidate_memory.get("pack_danger_overrides") == pre_memory.get("pack_danger_overrides")
                    and candidate_memory.get("trial_keyword_overrides") == pre_memory.get("trial_keyword_overrides")
                ):
                    if had_memory_file and pre_bytes is not None:
                        self.memory_path.write_bytes(pre_bytes)
                    elif not had_memory_file:
                        self.memory_path.unlink(missing_ok=True)
                    return self._noop_apply(prop_path, pre_version, proposal, dropped_keys)
                gate_res = self._run_replay_gate(candidate_memory, baseline_memory=pre_memory)
            except Exception as exc:
                if had_memory_file and pre_bytes is not None:
                    self.memory_path.write_bytes(pre_bytes)
                elif not had_memory_file:
                    self.memory_path.unlink(missing_ok=True)
                gate_res = {"passed": False, "violations": [str(exc)], "reason": str(exc)}
                merged_mem = {}

            if gate_res.get("passed"):
                new_version = int(state["next_version"])
                state["next_version"] = new_version + 1
                state["current_version"] = new_version
                accepted = list(state.get("accepted_versions") or [])
                accepted.append(new_version)
                state["accepted_versions"] = accepted
                snap_path = self._write_snapshot(new_version, candidate_memory)
                self._save_state(state)
                dest = self._move_proposal_file(prop_path, accepted=True)
                self._append_ledger(
                    {
                        "event": "apply",
                        "version": new_version,
                        "previous_version": pre_version,
                        "snapshot": snap_path.name,
                        "run_id": proposal.get("run_id"),
                        "pack_danger_overrides": merged_mem.get("pack_danger_overrides", {}),
                        "trial_keyword_overrides": merged_mem.get("trial_keyword_overrides", {}),
                        "dropped_keys": dropped_keys,
                        "proposal_dest": dest,
                    }
                )
                return {
                    "accepted": True,
                    "version": new_version,
                    "previous_version": pre_version,
                    "snapshot": str(snap_path),
                    "proposal_dest": dest,
                    "dropped_keys": dropped_keys,
                    "gate": gate_res,
                }

            if had_memory_file and pre_bytes is not None:
                self.memory_path.write_bytes(pre_bytes)
            elif not had_memory_file:
                self.memory_path.unlink(missing_ok=True)

            dest = self._move_proposal_file(prop_path, accepted=False)
            self._append_ledger(
                {
                    "event": "reject",
                    "version": pre_version,
                    "run_id": proposal.get("run_id"),
                    "violations": gate_res.get("violations", []),
                    "dropped_keys": dropped_keys,
                    "proposal_dest": dest,
                }
            )
            return {
                "accepted": False,
                "version": pre_version,
                "snapshot": None,
                "proposal_dest": dest,
                "dropped_keys": dropped_keys,
                "gate": gate_res,
            }

    def apply_pending(self) -> dict[str, Any]:
        """按文件名顺序依次将 `proposals/*.json` 待审提案送入策略门禁。"""
        if not self.proposals_dir.is_dir():
            return {"total": 0, "applied": 0, "rejected": 0, "results": []}
        pending = sorted(self.proposals_dir.glob("*.json"))
        results: list[dict[str, Any]] = []
        applied = 0
        rejected = 0
        for prop_file in pending:
            try:
                res = self.apply(prop_file)
                if res.get("accepted"):
                    applied += 1
                else:
                    rejected += 1
                results.append({"file": prop_file.name, **res})
            except Exception as exc:
                rejected += 1
                log.warning(f"应用待审提案失败 ({prop_file}): {exc}")
                results.append({"file": prop_file.name, "accepted": False, "error": str(exc)})
        return {"total": len(pending), "applied": applied, "rejected": rejected, "results": results}

    def record_run(
        self,
        run_dir_or_summary: Path | str | dict[str, Any],
        version: int | None = None,
    ) -> dict[str, Any] | None:
        """提取单局运行摘要 KPI 并按当前策略版本号追加至 `ledger.jsonl`。"""
        summary, run_id, run_dir_str = _extract_run_metrics(run_dir_or_summary)
        if summary is None:
            return None

        outcome = str(summary.get("outcome") or "unknown").strip()
        if outcome.lower() in _SKIP_OUTCOMES:
            return {"skipped": True, "reason": f"non_dungeon_outcome:{outcome}", "outcome": outcome}

        telemetry = summary.get("telemetry") if isinstance(summary.get("telemetry"), dict) else {}
        battle_events = summary.get("battle_events") if isinstance(summary.get("battle_events"), list) else []

        casualties_raw = summary.get("casualties")
        if casualties_raw is None:
            casualties_raw = telemetry.get("casualties", 0)
        defeats_raw = summary.get("defeats")
        if defeats_raw is None:
            defeats_raw = telemetry.get("defeats", 0)
        hopeless_raw = summary.get("hopeless_aborts")
        if hopeless_raw is None:
            hopeless_raw = telemetry.get("hopeless_aborts", 0)

        if summary.get("battle_stalls") is not None:
            battle_stalls = int(summary["battle_stalls"] or 0)
        else:
            battle_stalls = sum(1 for ev in battle_events if isinstance(ev, dict) and ev.get("stalled") is True)
            if battle_stalls == 0 and outcome.lower() == "stuck_repeated_battle":
                battle_stalls = 1

        if summary.get("battle_timeouts") is not None:
            battle_timeouts = int(summary["battle_timeouts"] or 0)
        else:
            battle_timeouts = sum(1 for ev in battle_events if isinstance(ev, dict) and ev.get("deadline_reached") is True)
            if battle_timeouts == 0 and outcome.lower() in {"stuck_battle_timeout", "timeout"}:
                battle_timeouts = 1

        net_starlight = summary.get("net_starlight")
        if net_starlight is None:
            net_starlight = summary.get("net_starlight_est")

        with self._locked():
            state = self._ensure_baseline_locked()
            used_version = int(version) if version is not None else int(state["current_version"])
            row: dict[str, Any] = {
                "event": "run",
                "version": used_version,
                "mode": str(summary.get("mode") or "unknown"),
                "run_id": run_id,
                "run_dir": run_dir_str,
                "max_floor": int(summary.get("max_floor") or 0),
                "outcome": outcome,
                "casualties": max(0, int(casualties_raw or 0)),
                "battle_stalls": max(0, battle_stalls),
                "battle_timeouts": max(0, battle_timeouts),
                "defeats": max(0, int(defeats_raw or 0)),
                "hopeless_aborts": max(0, int(hopeless_raw or 0)),
                "elapsed_sec": round(float(summary.get("elapsed_sec") or 0.0), 2),
                "net_starlight": net_starlight,
            }
            if row["mode"] == "endless_15f" and summary.get("opening_run"):
                opening = summary["opening_run"]
                if any(old.get("opening_run") == opening for old in self._read_ledger() if old.get("event") == "run"):
                    return {"skipped": True, "reason": "already_recorded", "opening_run": opening}
                row.update(opening_run=opening, segments=summary["segments"], team=summary["team"])
            row["score"] = compute_run_score(row)
            self._append_ledger(row)
            return row

    def evaluate(
        self,
        min_runs: int = DEFAULT_MIN_EVAL_RUNS,
        *,
        rollback_margin: float = DEFAULT_ROLLBACK_MARGIN,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """对比同模式下当前版本与上一可接受版本的平均 KPI 分数，明显退化时自动回滚。"""
        eff_min_runs = max(1, int(min_runs))
        eff_margin = max(0.0, float(rollback_margin))

        with self._locked():
            state = self._load_state()
            accepted = [int(v) for v in state.get("accepted_versions", [])]
            cur_ver = int(state["current_version"])
            if cur_ver <= 0 or len(accepted) < 2 or cur_ver not in accepted:
                return {
                    "action": "noop",
                    "rolled_back": False,
                    "reason": "no_previous_version",
                    "current_version": cur_ver,
                }

            idx = accepted.index(cur_ver)
            if idx == 0:
                return {
                    "action": "noop",
                    "rolled_back": False,
                    "reason": "no_previous_version",
                    "current_version": cur_ver,
                }
            prev_ver = accepted[idx - 1]

            rows = self._read_ledger()
            run_rows = _comparable_rows(rows)

            target_mode = mode
            if not target_mode:
                cur_all = [r for r in run_rows if int(r.get("version") or 0) == cur_ver]
                if not cur_all:
                    return {
                        "action": "keep",
                        "rolled_back": False,
                        "reason": "insufficient_runs",
                        "current_version": cur_ver,
                        "previous_version": prev_ver,
                    }
                target_mode = str(cur_all[-1].get("mode") or "unknown")

            cur_runs = [
                r
                for r in run_rows
                if int(r.get("version") or 0) == cur_ver and str(r.get("mode") or "unknown") == target_mode
            ]
            prev_runs = [
                r
                for r in run_rows
                if int(r.get("version") or 0) == prev_ver and str(r.get("mode") or "unknown") == target_mode
            ]

            if target_mode == "endless_15f" and cur_runs:
                # Compare the most recent push only with the same formation.
                team = cur_runs[-1].get("team")
                cur_runs = [r for r in cur_runs if r.get("team") == team]
                prev_runs = [r for r in prev_runs if r.get("team") == team]
            if len(cur_runs) < eff_min_runs or len(prev_runs) < eff_min_runs:
                return {
                    "action": "keep",
                    "rolled_back": False,
                    "reason": "insufficient_runs",
                    "mode": target_mode,
                    "current_version": cur_ver,
                    "previous_version": prev_ver,
                    "current_runs": len(cur_runs),
                    "previous_runs": len(prev_runs),
                    "min_runs": eff_min_runs,
                }

            cur_avg = sum(float(r.get("score") if r.get("score") is not None else compute_run_score(r)) for r in cur_runs) / len(cur_runs)
            prev_avg = sum(float(r.get("score") if r.get("score") is not None else compute_run_score(r)) for r in prev_runs) / len(prev_runs)

            if cur_avg < prev_avg - eff_margin:
                rb_res = self._rollback_locked(
                    state,
                    to_version=prev_ver,
                    reason=f"auto_rollback:{target_mode}:curr={cur_avg:.2f}<prev={prev_avg:.2f}-margin={eff_margin:.2f}",
                )
                return {
                    "action": "rollback",
                    "rolled_back": bool(rb_res.get("rolled_back")),
                    "mode": target_mode,
                    "from_version": cur_ver,
                    "to_version": prev_ver,
                    "current_avg_score": round(cur_avg, 2),
                    "previous_avg_score": round(prev_avg, 2),
                    "margin": eff_margin,
                    "current_runs": len(cur_runs),
                    "previous_runs": len(prev_runs),
                }

            return {
                "action": "keep",
                "rolled_back": False,
                "reason": "within_margin",
                "mode": target_mode,
                "current_version": cur_ver,
                "previous_version": prev_ver,
                "current_avg_score": round(cur_avg, 2),
                "previous_avg_score": round(prev_avg, 2),
                "margin": eff_margin,
                "current_runs": len(cur_runs),
                "previous_runs": len(prev_runs),
            }

    def _rollback_locked(
        self,
        state: dict[str, Any],
        *,
        to_version: int | None,
        reason: str,
    ) -> dict[str, Any]:
        cur_ver = int(state["current_version"])
        accepted = [int(v) for v in state.get("accepted_versions", [])]

        if to_version is None:
            if cur_ver in accepted:
                idx = accepted.index(cur_ver)
                if idx == 0:
                    return {"ok": False, "rolled_back": False, "reason": "no_previous_version", "current_version": cur_ver}
                target = accepted[idx - 1]
            elif accepted:
                target = accepted[-1]
            else:
                return {"ok": False, "rolled_back": False, "reason": "no_previous_version", "current_version": cur_ver}
        else:
            target = int(to_version)

        snap_path = self._snapshot_path(target)
        if not snap_path.is_file():
            raise FileNotFoundError(f"Snapshot not found for version {target}: {snap_path}")

        snap_data = json.loads(snap_path.read_text(encoding="utf-8"))
        self.memory_path.parent.mkdir(parents=True, exist_ok=True)
        self.memory_path.write_text(json.dumps(snap_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        if target in accepted:
            new_accepted = accepted[: accepted.index(target) + 1]
        else:
            new_accepted = [*accepted, target]

        state["current_version"] = target
        state["accepted_versions"] = new_accepted
        self._save_state(state)
        self._append_ledger(
            {
                "event": "rollback",
                "from_version": cur_ver,
                "to_version": target,
                "snapshot": snap_path.name,
                "reason": reason,
            }
        )
        return {
            "ok": True,
            "rolled_back": True,
            "from_version": cur_ver,
            "to_version": target,
            "current_version": target,
            "snapshot": str(snap_path),
            "reason": reason,
        }

    def rollback(self, to_version: int | None = None, *, reason: str = "manual_rollback") -> dict[str, Any]:
        """将 learned_memory 回滚到上一可接受版本或指定版本号。"""
        with self._locked():
            state = self._load_state()
            return self._rollback_locked(state, to_version=to_version, reason=reason)

    def status(self) -> dict[str, Any]:
        """返回当前策略版本、历史快照、待审提案与账本运行统计。"""
        state = self._load_state()
        accepted = [int(v) for v in state.get("accepted_versions", [])]
        cur_ver = int(state["current_version"])
        prev_ver: int | None = None
        if cur_ver in accepted:
            idx = accepted.index(cur_ver)
            if idx > 0:
                prev_ver = accepted[idx - 1]
        elif len(accepted) >= 1:
            prev_ver = accepted[-1]

        rows = self._read_ledger()
        runs_by_version: dict[str, int] = {}
        run_count = 0
        for row in rows:
            if row.get("event") == "run":
                run_count += 1
                v_key = str(row.get("version", 0))
                runs_by_version[v_key] = runs_by_version.get(v_key, 0) + 1

        mem = load_learned_memory(self.memory_path)
        snapshots = [p.name for p in sorted(self.history_dir.glob("v*.json"))] if self.history_dir.is_dir() else []
        pending = [p.name for p in sorted(self.proposals_dir.glob("*.json"))] if self.proposals_dir.is_dir() else []

        return {
            "memory_path": str(self.memory_path),
            "history_dir": str(self.history_dir),
            "ledger_path": str(self.ledger_path),
            "current_version": cur_ver,
            "previous_version": prev_ver,
            "accepted_versions": accepted,
            "snapshots": snapshots,
            "pending_proposals": pending,
            "runs_recorded": run_count,
            "comparable_runs": len(_comparable_rows(rows)),
            "runs_by_version": runs_by_version,
            "overrides_count": {
                "pack_danger_overrides": len(mem.get("pack_danger_overrides") or {}),
                "trial_keyword_overrides": len(mem.get("trial_keyword_overrides") or {}),
            },
        }


__all__ = [
    "DEFAULT_MIN_EVAL_RUNS",
    "DEFAULT_REPLAY_TIMEOUT_SEC",
    "DEFAULT_ROLLBACK_MARGIN",
    "PolicyGate",
    "compute_run_score",
]
