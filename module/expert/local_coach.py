"""本地 Qwen4 离线教练模块：基于 Mirror 运行摘要与知识库生成有界策略提案。"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from module.expert.gemini_coach import parse_gemini_coaching_payload
from module.expert.progress_watchdog import valid_wave_rosters
from module.expert.self_audit import DEFAULT_LEARNED_MEMORY_PATH, load_learned_memory
from module.logger import log

DEFAULT_ENDPOINTS: tuple[str, ...] = (
    "http://127.0.0.1:7842/v1",
    "http://127.0.0.1:18080/v1",
)
DEFAULT_API_KEY = "cadence-local"
DEFAULT_COACH_MODEL = "qwen4-35b-a3b-think"
FALLBACK_LLAMA_MODEL = "qwen4-35b-a3b"
DEFAULT_NOTHINK_MODEL = "qwen4-35b-a3b"
DEFAULT_MAX_TOKENS = 4096

OVERRIDE_MIN = 0.0
OVERRIDE_MAX = 60.0
DURABILITY_OVERRIDE_MAX = 25.0
DURABILITY_TRIAL_KEYWORDS = frozenset({"体力上限", "最大体力", "防御等级"})
MAX_OVERRIDE_DELTA = 15.0
MAX_OVERRIDE_KEYS = 8
MAX_OVERRIDE_KEY_LEN = 80
MAX_PROMPT_CHARS = 6500

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _try_load_game_kb(kb_path: Path | str | None = None) -> Any | None:
    """尝试加载可选的 GameKB；未构建或模块缺失时静默降级为 None。"""
    try:
        from module.expert.game_kb import GameKB
    except Exception:
        return None
    try:
        return GameKB.load(Path(kb_path) if kb_path else None)
    except Exception as exc:
        log.debug(f"GameKB 加载失败，跳过知识库增强: {exc}")
        return None


def extract_json_payload(raw: str | None) -> dict[str, Any] | None:
    """从本地 LLM 输出中剥离 `<think>` 推理与 Markdown 围栏，提取结构化 JSON。"""
    if not raw or not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = _THINK_BLOCK_RE.sub("", raw)
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[-1]
    return parse_gemini_coaching_payload(cleaned)


def validate_and_clamp_proposal(
    raw_payload: dict[str, Any],
    current_memory: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """校验教练 JSON 结构、剔除未知字段并按有界幅度钳位权重覆写。"""
    if not isinstance(raw_payload, dict):
        return None

    raw_diag = raw_payload.get("diagnosis")
    diagnosis = raw_diag.strip()[:500] if isinstance(raw_diag, str) else ""

    raw_causes = raw_payload.get("root_causes")
    root_causes = (
        [item.strip()[:240] for item in raw_causes if isinstance(item, str) and item.strip()][:10]
        if isinstance(raw_causes, list)
        else []
    )

    raw_notes = raw_payload.get("notes")
    notes = (
        [item.strip()[:240] for item in raw_notes if isinstance(item, str) and item.strip()][:10]
        if isinstance(raw_notes, list)
        else []
    )

    clamped_fields: dict[str, dict[str, float]] = {}
    mem = current_memory if isinstance(current_memory, dict) else {}
    for field_name in ("pack_danger_overrides", "trial_keyword_overrides"):
        cur_map = mem.get(field_name) if isinstance(mem.get(field_name), dict) else {}
        raw_map = raw_payload.get(field_name)
        target: dict[str, float] = {}
        if isinstance(raw_map, dict):
            for key, val in raw_map.items():
                if len(target) >= MAX_OVERRIDE_KEYS:
                    break
                if not isinstance(key, str):
                    continue
                clean_key = key.strip()
                if not clean_key or len(clean_key) > MAX_OVERRIDE_KEY_LEN:
                    continue
                if isinstance(val, bool):
                    continue
                try:
                    num = float(val)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(num):
                    continue
                try:
                    cur_val = float(cur_map.get(clean_key, 0.0))
                except (TypeError, ValueError):
                    cur_val = 0.0
                if not math.isfinite(cur_val):
                    cur_val = 0.0
                delta = max(-MAX_OVERRIDE_DELTA, min(MAX_OVERRIDE_DELTA, num - cur_val))
                upper = (
                    DURABILITY_OVERRIDE_MAX
                    if field_name == "trial_keyword_overrides" and clean_key in DURABILITY_TRIAL_KEYWORDS
                    else OVERRIDE_MAX
                )
                bounded = max(OVERRIDE_MIN, min(upper, cur_val + delta))
                target[clean_key] = round(bounded, 2)
        clamped_fields[field_name] = target

    pack_overrides = clamped_fields["pack_danger_overrides"]
    trial_overrides = clamped_fields["trial_keyword_overrides"]
    if not (diagnosis or root_causes or notes or pack_overrides or trial_overrides):
        return None

    return {
        "diagnosis": diagnosis,
        "root_causes": root_causes,
        "pack_danger_overrides": pack_overrides,
        "trial_keyword_overrides": trial_overrides,
        "notes": notes,
    }


class LocalLLMClient:
    """OpenAI 兼容本地推理客户端（支持 Cadence 7842 -> llama-server 18080 故障回退）。"""

    def __init__(
        self,
        *,
        endpoints: Sequence[str] | None = None,
        api_key: str = DEFAULT_API_KEY,
        default_model: str = DEFAULT_COACH_MODEL,
        timeout: float = 90.0,
    ) -> None:
        raw_eps = endpoints if endpoints is not None else DEFAULT_ENDPOINTS
        self.endpoints = [ep.rstrip("/") for ep in raw_eps if ep and ep.strip()]
        self.api_key = api_key
        self.default_model = default_model
        self.timeout = max(1.0, float(timeout))
        self.last_endpoint: str | None = None
        self.last_model: str | None = None
        self.last_latency_sec: float | None = None
        self.last_finish_reason: str | None = None
        self.last_status: str = "idle"
        self.last_error: str | None = None

    @staticmethod
    def _model_for_endpoint(endpoint: str, requested_model: str) -> str:
        if ":18080" in endpoint and requested_model.startswith("qwen4-35b-a3b-"):
            return FALLBACK_LLAMA_MODEL
        return requested_model

    @staticmethod
    def _post_json(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("LLM response is not a JSON object")
        return parsed

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.2,
        timeout: float | None = None,
    ) -> str | None:
        """发送 chat completions 请求；所有本地端点均离线或超时时返回 None。"""
        if not messages or not self.endpoints:
            self.last_status = "offline"
            return None

        requested_model = model or self.default_model
        eff_timeout = max(1.0, float(timeout)) if timeout is not None else self.timeout
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        self.last_finish_reason = None
        self.last_error = None
        saw_empty_response = False

        for endpoint in self.endpoints:
            ep_model = self._model_for_endpoint(endpoint, requested_model)
            payload = {
                "model": ep_model,
                "messages": messages,
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
            }
            url = f"{endpoint}/chat/completions"
            t0 = time.monotonic()
            try:
                data = self._post_json(url, payload, headers, eff_timeout)
                choices = data.get("choices")
                if not isinstance(choices, list) or not choices:
                    saw_empty_response = True
                    raise ValueError("empty choices")
                first = choices[0] if isinstance(choices[0], dict) else {}
                finish_reason = first.get("finish_reason")
                msg = first.get("message") if isinstance(first.get("message"), dict) else {}
                raw_content = msg.get("content")
                reasoning = msg.get("reasoning_content")
                content = raw_content if isinstance(raw_content, str) and raw_content.strip() else None
                if content is None and isinstance(reasoning, str) and reasoning.strip():
                    content = reasoning
                if content is not None:
                    self.last_endpoint = endpoint
                    self.last_model = ep_model
                    self.last_latency_sec = round(time.monotonic() - t0, 3)
                    self.last_finish_reason = str(finish_reason) if finish_reason is not None else None
                    self.last_status = "ok"
                    return content
                saw_empty_response = True
                self.last_finish_reason = str(finish_reason) if finish_reason is not None else None
                raise ValueError("empty message content")
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                OSError,
                ValueError,
                TypeError,
            ) as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                log.debug(f"本地 LLM 端点不可用 ({endpoint}): {exc}")
                continue

        self.last_status = "empty" if saw_empty_response else "offline"
        return None


def _tail_text(path: Path, max_chars: int) -> str:
    if not path.is_file() or max_chars <= 0:
        return ""
    try:
        size = path.stat().st_size
        read_bytes = min(size, max_chars * 4)
        with path.open("rb") as fh:
            if size > read_bytes:
                fh.seek(size - read_bytes)
            text = fh.read().decode("utf-8", errors="replace")
        return text[-max_chars:]
    except OSError:
        return ""


_TRIAL_LABELS = {
    "coin_power": "硬币威力", "clash_power": "拼点威力", "final_power": "最终威力", "base_power": "基础威力",
    "offense_level": "攻击等级", "defense_level": "防御等级", "max_hp_pct": "体力上限",
    "boss_hp_pct": "首领体力上限", "damage_dealt_pct": "造成伤害", "damage_taken_pct": "受到伤害",
    "revive_count": "复活", "unbreakable_count": "不可破坏",
}


def _enemy_modifiers(summary: dict[str, Any]) -> dict[str, int | float]:
    """Only active trial effects can support a new keyword penalty."""
    ledger = summary.get("trial_ledger")
    result = {}
    if isinstance(ledger, dict):
        for field, value in ledger.items():
            if type(value) not in (int, float) or not value or not math.isfinite(value):
                continue
            label = _TRIAL_LABELS.get(field)
            if not label:
                # Older summaries used the printed trial text, e.g. 破坏力+3.
                match = re.fullmatch(r"([一-鿿]{2,16})[+-]\d+(?:\.\d+)?%?", str(field))
                if not match:
                    continue
                label = match[1]
            result[label] = value
    return result


def _frontline_samples(samples, boards):
    """Keep the initial bar and its exact +2 turn counterpart separate per attempt."""
    from module.expert.endgame import checked_health

    clean = []
    if not isinstance(samples, list) or len(samples) > min(boards, 4):
        return []
    for row in samples:
        if not isinstance(row, dict):
            return []
        attempt, turn = row.get("attempt"), row.get("first_turn")
        if (type(attempt) is not int or not 1 <= attempt <= 4 or type(turn) is not int or not 1 <= turn <= 999
                or (clean and attempt <= clean[-1]["attempt"])):
            return []
        item = dict(attempt=attempt, first_turn=turn)
        for key in ("entry_hp", "after_two_hp"):
            if key == "after_two_hp" and key not in row:
                continue
            hp = row.get(key)
            if not isinstance(hp, list) or not checked_health(dict(front_hp=hp, fielded=len(hp))):
                return []
            item[key] = list(hp)
        clean.append(item)
    return clean if sum(1 + int("after_two_hp" in r) for r in clean) <= boards else []


def _wave_facts(review: dict) -> dict:
    """Accept compact numeric evidence, not inferred wins or arbitrary text from an old segment."""
    waves = review.get("final_waves")
    if (review.get("mode") != "endless_15f" or review.get("max_floor") != 15
            or not isinstance(waves, dict) or not 1 <= len(waves) <= 9):
        return {}
    result = {}
    for name, row in waves.items():
        if not re.fullmatch(r"[1-9]/[1-9]", name) or name[0] > name[2] or not isinstance(row, dict):
            return {}
        fields = ("boards", "slots", "hopeless", "loaded", "favorable", "still_bad", "unknown")
        if any(type(row.get(k)) is not int or not 0 <= row[k] <= 9999 for k in fields):
            return {}
        if (not 0 < row["boards"] <= row["slots"] <= row["boards"] * 12 or row["hopeless"] > row["slots"]
                or row["loaded"] != row["favorable"] + row["still_bad"] + row["unknown"]
                or row["loaded"] > row["slots"]):
            return {}
        result[name] = {k: row[k] for k in fields}
        pairs, lower, critical = (row.get(k) for k in ("risk_pairs", "risk_lower", "risk_critical"))
        if (all(type(n) is int for n in (pairs, lower, critical)) and 0 <= critical <= lower <= pairs <= row["hopeless"]
                and 0 < pairs <= 7 * (row["boards"] - 1)):
            result[name]["after_hopeless"] = dict(pairs=pairs, lower=lower, critical=critical)
        if name[0] != "1" and (samples := _frontline_samples(row.get("frontline"), row["boards"])):
            result[name]["frontline"] = samples
        # target_x is set by the wheel scan, before load, submission and next-turn HP checks.
        if (all(type(row.get(k)) is int and 0 <= row[k] < 10000 for k in ("heal_target", "heal_miss"))
                and row["heal_target"] + row["heal_miss"] > 0):
            result[name]["heal_card_search"] = {"located": row["heal_target"], "not_located": row["heal_miss"]}
        # The former adjacent scalar fields led the coach to report seven HP
        # for a seven-person bar whose lowest observed HP was 233.
        hp, count = row.get("min_hp"), row.get("lowest_fielded")
        if type(hp) is int and 0 < hp < 10000:
            result[name]["最低可见体力"] = hp
        if type(count) is int and 1 <= count <= 7:
            result[name]["最少在场人数"] = f"{count}人"
        if isinstance(row.get("cover"), dict):
            for kind in ("released", "improved"):
                count = row["cover"].get(kind, 0)
                if type(count) is int and 0 <= count <= row["boards"]:
                    result[name]["cover_" + kind] = count
    return result


def _stalled_rejoin(summary: dict) -> tuple[str, bool]:
    """A single unchanged turn after rejoining gives no new evidence for strategy weights."""
    receipt, battles = summary.get("recovery"), summary.get("battle_events")
    if (summary.get("outcome") != "stuck_battle_timeout" or not isinstance(receipt, dict)
            or receipt.get("resumed_scene") != "battle" or not isinstance(battles, list) or len(battles) != 1):
        return "", False
    battle, marker, floor = battles[0], receipt.get("last_wave_turn"), receipt.get("floor")
    if (not isinstance(battle, dict) or not isinstance(marker, list) or len(marker) != 3
            or not all(type(n) is int and n > 0 for n in marker) or marker[0] > marker[1]
            or type(floor) is not int or not 1 <= floor <= 15 or floor != summary.get("max_floor")
            or battle.get("floor") != floor or battle.get("last_wave_turn") != marker
            or battle.get("recent_wave_turns") != [marker] or battle.get("stalled") is not True
            or battle.get("deadline_reached") is not True or battle.get("exit_scene")
            or battle.get("verified_advances") != 0 or battle.get("battle_restarts") != 0):
        return "", False
    source = receipt.get("source")
    missing = not isinstance(source, str) or not source or source != summary.get("advisor_source")
    note = f"第{floor}层第{marker[2]}回合接回后未确认推进，本段不调整卡包和苦难。"
    if missing:
        note += "未核实续局前的饰品和苦难，不能据此断定缺少饰品或输出不足。"
    return note, missing


def _settlement_only(summary: dict) -> bool:
    receipt = summary.get("recovery")
    if summary.get("mode") != "endless_15f" or not isinstance(receipt, dict) or summary.get("battle_events"):
        return False
    if receipt.get("settlement_only") is True:
        return True
    counters = summary.get("telemetry") or {}
    return (receipt.get("final_victory") is True and summary.get("max_floor") == 15
            and isinstance(counters, dict) and not summary.get("battle_total_time")
            and not counters.get("battles_count") and not counters.get("extreme_battles_count"))


def _prior_combat(summary: dict, review: dict) -> dict:
    """Use only a matched review whose segment totals independently agree. No win inference."""
    if not _settlement_only(summary) or review.get("settlement_only") is not True:
        return {}
    parts = review.get("before_recovery")
    linked = review.get("linked_evidence")
    if (not isinstance(linked, dict) or linked.get("without_battle_samples") != []
            or not isinstance(parts, list) or not parts or review.get("before_reload")
            or not all(isinstance(part, dict) for part in parts)
            or not parts[-1].get("run") or parts[-1]["run"] != summary["recovery"].get("source")):
        return {}
    names = [part.get("run") for part in parts]
    if (not all(isinstance(n, str) and re.fullmatch(r"run_\d{8}_\d{6}", n) for n in names)
            or names != sorted(set(names)) or names[-1] >= review["run"]):
        return {}
    for data in [*parts, linked]:
        count, seconds = data.get("battle_samples"), data.get("battle_sample_sec")
        if (type(count) is not int or count <= 0 or type(seconds) not in (int, float)
                or not 0 < seconds < math.inf):
            return {}
    if (sum(p["battle_samples"] for p in parts) != linked["battle_samples"]
            or round(sum(p["battle_sample_sec"] for p in parts), 2) != linked["battle_sample_sec"]):
        return {}
    timing = {"samples": linked["battle_samples"], "seconds": linked["battle_sample_sec"]}
    if all(type(p.get("battle_deadlines_reached")) is int
           and 0 <= p["battle_deadlines_reached"] <= p["battle_samples"] for p in parts):
        timing["battle_deadlines_reached"] = sum(p["battle_deadlines_reached"] for p in parts)
    return timing


def _positive_seconds(value: Any) -> bool:
    return type(value) in (int, float) and 0 < value < math.inf


def _one_boss_timing(summary: dict, review: dict) -> dict:
    """Use only the review's verified event links, cross-checked against the current segment."""
    from module.expert.progress_watchdog import BATTLE_HARD_LIMIT_SEC

    events = summary.get("battle_events")
    joins = review.get("event_continuations")
    if (summary.get("mode") != "endless_15f" or summary.get("max_floor") != 15
            or not isinstance(events, list) or len(events) < 2 or type(joins) is not int
            or joins != len(events)-1 or review.get("battle_samples") != len(events)
            or review.get("restarts") != 0 or any(not isinstance(e, dict) for e in events)):
        return {}
    remaining = BATTLE_HARD_LIMIT_SEC
    total = 0.
    prior = None
    start = None
    for e in events:
        seconds = e.get("elapsed_sec")
        left = e.get("hard_limit_remaining_sec")
        end = e.get("last_wave_turn")
        if (e.get("floor") != 15 or not _positive_seconds(seconds) or not _positive_seconds(left)
                or seconds+left > remaining+.1 or e.get("stalled") is not False
                or e.get("deadline_reached") is not False or e.get("battle_restarts") != 0
                or e.get("interrupted_by") or not isinstance(end, list) or len(end) != 3
                or not all(type(n) is int for n in end) or not 1 <= end[0] <= end[1] <= 10 or not 1 <= end[2] <= 999):
            return {}
        if prior:
            marker = e.get("event_first_turn")
            if (prior.get("exit_scene") or prior.get("outcome") or prior.get("loss_requested")
                    or e.get("after_battle_event") != start or not isinstance(marker, list)
                    or len(marker) != 3 or not all(type(n) is int for n in marker)
                    or start[0] >= start[1] or marker[0] not in (start[0], start[0]+1)
                    or marker[1] != start[1] or marker[2] != start[2]+1
                    or end[0] < marker[0] or end[1] != marker[1] or end[2] < marker[2]):
                return {}
        elif e.get("after_battle_event") is not None or e.get("event_first_turn") is not None:
            return {}
        total += seconds
        prior, start, remaining = e, end, left
    if (round(total, 2) != review.get("battle_sample_sec") or not _positive_seconds(summary.get("battle_total_time"))
            or abs(summary["battle_total_time"] - total) > .01*len(events)):
        return {}
    return dict(samples=len(events), seconds=round(total, 2), event_returns=joins)


def _pack_run_timing(summary: dict, review: dict, boss: dict) -> dict:
    """The original run and the returned F15 shelf share one elapsed window, including the gap."""
    parts, linked = review.get("before_recovery"), review.get("linked_evidence")
    resume = summary.get("recovery")
    if (not isinstance(parts, list) or len(parts) != 1 or not isinstance(parts[0], dict)
            or not isinstance(linked, dict) or linked.get("segments") != 2 or linked.get("without_battle_samples") != []
            or summary.get("start_floor") != 15 or summary.get("team") != 3 or summary.get("opening_cost") != 0
            or summary.get("outcome") != "completed" or review.get("before_reload")
            or not isinstance(resume, dict) or resume.get("resumed_scene") != "theme_pack"
            or resume.get("attempt") != 1 or resume.get("floor") != 15):
        return {}
    first = parts[0]
    source = first.get("run")
    delay, left = resume.get("recovery_sec"), resume.get("pack_left")
    count, duration = linked.get("battle_samples"), linked.get("battle_sample_sec")
    elapsed = linked.get("observed_window_sec")
    if (not isinstance(source, str) or not re.fullmatch(r"run_\d{8}_\d{6}", source)
            or not source == summary.get("advisor_source") == resume.get("source") or source >= review["run"]
            or type(left) is not int or not 0 <= left <= 4 or not _positive_seconds(delay) or delay > 1800
            or first.get("pack_stop") != dict(floor=15, pack_left=left, recovery_sec=delay)
            or type(count) is not int or type(first.get("battle_samples")) is not int or first["battle_samples"] <= 0
            or count != first["battle_samples"]+boss["samples"] or not _positive_seconds(first.get("battle_sample_sec"))
            or not _positive_seconds(duration) or duration != round(first["battle_sample_sec"]+boss["seconds"], 2)
            or not _positive_seconds(elapsed) or not _positive_seconds(summary.get("elapsed_sec"))
            or elapsed < duration+delay or elapsed < summary["elapsed_sec"]):
        return {}
    return dict(samples=count, battle_sec=duration, elapsed_sec=elapsed, recovery_sec=delay)


def _review_decisions(run: Path, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """The summary has only the last three floors. Use a matching full review for context."""
    path = run / "cycle_review.json"
    if path.is_symlink() or not path.is_file():
        return []
    try:
        review = json.loads(path.read_text(encoding="utf-8"))
        if review["run"] != run.name or any(
            review[k] != summary[k] for k in ("team", "mode", "outcome", "elapsed_sec", "max_floor")
        ):
            return []
        rows = review["decisions"]
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            return []
        if boss := _one_boss_timing(summary, review):
            summary["boss_timing"] = boss
            if linked := _pack_run_timing(summary, review, boss):
                summary["linked_run"] = linked
        if timing := _prior_combat(summary, review):
            summary["prior_combat"] = timing
        if waves := _wave_facts(review):
            summary["final_waves"] = waves
        return rows
    except (OSError, ValueError, KeyError, TypeError):
        return []


def _confirmed_debits(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Never attribute a balance difference alone to a specific operation."""
    totals: dict[str, dict[str, int]] = {}
    try:
        seen = set()
        for floor in rows:
            if type(floor["floor"]) is not int or floor["floor"] in seen:
                return {}
            seen.add(floor["floor"])
            for shop in floor["shops"]:
                if (shop["returned"] is not True or shop["unattributed_delta"] != 0
                        or any(type(shop[k]) is not int or shop[k] < 0
                               for k in ("entry", "exit", "unconfirmed", "unattributed_delta"))):
                    return {}
                # A missed free reroll is not a receipt. It need not hide
                # other paid, reconciled actions from the same visit.
                attempts = shop.get("unconfirmed_actions", [])
                if not isinstance(attempts, list) or len(attempts) != shop["unconfirmed"]:
                    return {}
                for attempt in attempts:
                    if (attempt["kind"] not in ("normal_refresh", "keyword_refresh")
                            or type(attempt["quote"]) is not int or attempt["quote"] != 0
                            or type(attempt["before"]) is not int or attempt["before"] < 0
                            or attempt["after"] not in (None, attempt["before"])):
                        return {}
                spent = 0
                for kind, item in shop.items():
                    if not isinstance(item, dict) or "spent" not in item:
                        continue
                    count, cost = item["count"], item["spent"]
                    if (kind not in {"purchase", "enhance", "keyword_refresh", "normal_refresh",
                                     "skill_replacement", "party_heal", "single_revive"}
                            or type(count) is not int or type(cost) is not int
                            or min(count, cost) < 0 or bool(count) != bool(cost)):
                        return {}
                    if count:
                        subtotal = totals.setdefault(kind, {"count": 0, "spent": 0})
                        subtotal["count"] += count
                        subtotal["spent"] += cost
                        spent += cost
                if shop["entry"] - shop["exit"] != spent:
                    return {}
    except (KeyError, TypeError, AttributeError):
        return {}
    return totals


def _compact_health_gate(health_gate: Any) -> Any:
    if not isinstance(health_gate, dict):
        return health_gate
    keep = ("status", "passed", "floor", "offense_level", "damage_dealt_pct", "max_hp_pct", "reason")
    compact = {k: health_gate[k] for k in keep if k in health_gate}
    if isinstance(health_gate.get("violations"), list):
        compact["violations"] = [v[:100] for v in health_gate["violations"][:5] if isinstance(v, str)]
    return compact


def _battle_deadlines(summary: dict[str, Any]) -> int | None:
    battles = summary.get("battle_events")
    if not isinstance(battles, list) or not battles:
        return None
    if any(not isinstance(e, dict) or type(e.get("deadline_reached")) is not bool for e in battles):
        return None
    return sum(e["deadline_reached"] for e in battles)


def _casualty_coverage(summary: dict[str, Any]) -> str | None:
    data = summary.get("telemetry")
    if not isinstance(data, dict):
        return None
    samples, total = data.get("casualty_samples"), data.get("battles_count")
    if type(samples) is int and type(total) is int and 0 <= samples < total:
        return f"{samples}/{total}"
    return None


def _visible_roster(summary: dict[str, Any]) -> tuple[int, int, int] | None:
    """At most one sample per timed segment. A visible bar gives a lower bound, never a death count."""
    events = summary.get("battle_events")
    if not isinstance(events, list):
        return None
    peaks = []
    for event in events:
        if not isinstance(event, dict) or not event.get("wave_rosters") or not valid_wave_rosters(event):
            continue
        peaks.append(max(max(row["first_visible"], row["last_visible"]) for row in event["wave_rosters"]))
    return (len(peaks), len(events), max(peaks)) if peaks else None


def _understated_roster(text: str, visible: int) -> bool:
    """Reject claims about the size of our team, not counts of injured or remaining sinners."""
    counts = {"单": 1, "一": 1, "双": 2, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    number = r"(\d{1,2}|[单一双二两三四五六七八九十])"
    claims = (
        rf"(?<![\d十]){number}人(?:队(?!友)|小队|阵容|编队)",
        rf"(?:队伍|编队|阵容|[一二三123]队)(?:仅有|只有|仅|总共|共|为){number}"
        r"(?:个?人|名(?:队员|罪人|成员))(?=$|[，、。；,.！：])",
    )
    unrelated = ("不是", "非", "敌方", "敌人", "对方", "敌方的", "敌人的", "对方的",
                 "仅剩", "只剩", "减员后", "阵亡后")
    for pattern in claims:
        for match in re.finditer(pattern, text):
            if text.endswith(unrelated, 0, match.start()):
                continue
            token = match[1]
            if (int(token) if token.isdecimal() else counts[token]) < visible:
                return True
    return False


def _unsupported_health(text: str, waves: dict) -> bool:
    """A headcount cannot establish an absolute low-HP reading."""
    if not waves:
        return False
    known = {row["最低可见体力"] for row in waves.values() if "最低可见体力" in row}
    for row in waves.values():
        for snap in row.get("frontline", ()):
            for key in ("entry_hp", "after_two_hp"):
                known.update(v for v in snap.get(key, ()) if type(v) is int)
    numbers = re.findall(
        r"(?:最低(?:可见|在场|观测)?(?:血量|体力|HP)(?:读数)?(?:降至|为|仅有|仅|是|[:：])?"
        r"|(?:血量|血线|体力|HP)(?:一度)?(?:跌至|降至|压到|降到|只剩|仅剩|低至))"
        r"(\d{1,4})(?![\d.%％人])", text, re.I)
    numbers.extend(re.findall(r"(?:仅剩|只剩|最低)(\d{1,4})血", text))
    return any(not known or int(n) < min(known) for n in numbers)


def _unverified_claim(summary: dict[str, Any], proposal: dict[str, Any]) -> bool:
    """Veto known contradictions, never use prose as a positive signal to apply a change."""
    text = re.sub(r"\s", "", "\n".join([proposal["diagnosis"], *proposal["root_causes"]]))
    if observed := _visible_roster(summary):
        # Recommendations have also mistaken the team ID for its size.
        prose = "。".join([proposal["diagnosis"], *proposal["root_causes"], *proposal.get("notes", [])])
        if _understated_roster(re.sub(r"\s", "", prose), observed[2]):
            return True
    if _unsupported_health(text, summary.get("final_waves") or {}):
        return True
    warnings = _compact_health_gate(summary.get("health_gate"))
    if isinstance(warnings, dict) and warnings.get("violations") and all(
        note.startswith("单场战斗耗时过长") for note in warnings["violations"]
    ):
        if re.search(r"(?<!未)(?<!没有)触发(?:了)?(?:血线|血量|残血|低血量)(?:警告|告警|警报)", text):
            return True
    if _casualty_coverage(summary) and re.search(
            r"(?:零|0|没有|无)(?:人|次)?(?:阵亡|减员|战损)(?!数据|统计|样本|读数|记录)", text):
        return True
    # The last map counter precedes the reward. It cannot substantiate a net return.
    if summary.get("starlight_after") is None and re.search(
            r"星[光芒][^。！？\n]{0,10}净(?:损失?|亏损?|收益|增|赚|消耗)(?:为|约|了|共计)?[+−-]?\d"
            r"|净(?:收益|增|损失?|亏损?|消耗)(?:为|约|了|共计)?[+−-]?\d+(?:\.\d+)?星[光芒]", text):
        return True
    if summary.get("boss_timing") and re.search(
            r"(?<!非)(?<!不是)(?<!并非)(?:两|[二三四五六七八九]|[2-9])场(?:独立)?战斗", text):
        return True
    if linked := summary.get("linked_run"):
        share = linked["battle_sec"] / linked["elapsed_sec"] * 100
        for value in re.findall(r"(?:战斗(?:时间|耗时)?占整局|整局战斗占比)(\d{1,3}(?:\.\d{1,3})?)%", text):
            # Permit rounding at the precision the model actually used.
            if abs(share-float(value)) > .5 * 10**-len(value.partition(".")[2]) + 1e-6:
                return True
    return _battle_deadlines(summary) == 0 and bool(re.search(
        r"(?<!未)(?<!没有)(?<!未曾)(?:发生|出现|触发|导致|连续|[一二两三四五六七八九1-9]场)(?:战斗)?超时", text))


def _trim_summary(summary: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "mode",
        "start_floor",
        "max_floor",
        "outcome",
        "error_detail",
        "elapsed_sec",
        "battle_total_time",
        "shop_total_time",
        "event_total_time",
        "telemetry",
    )
    trimmed = {k: summary[k] for k in keys if k in summary}
    if summary.get("gift_systems") == ["charge", "tremor"]:
        trimmed["饰品路线"] = "充能、震颤"
    elif summary.get("gift_systems") == ["bleed", "charge"]:
        trimmed["饰品路线"] = "流血、充能"
    # Legacy farm ID 1 can deploy physical row 3. Neither number says how many are fighting.
    if observed := _visible_roster(summary):
        samples, total, peak = observed
        trimmed["在场观测"] = {"计时段覆盖": f"{samples}/{total}", "最多同时可见": f"{peak}人"}
    if (deadlines := _battle_deadlines(summary)) is not None:
        trimmed["battle_deadlines_reached"] = deadlines
    telemetry = summary.get("telemetry")
    if isinstance(telemetry, dict) and not telemetry.get("extreme_battles_count"):
        # These counters are measured only by the extreme battle controller.
        trimmed["telemetry"] = {k: v for k, v in telemetry.items()
                                if k not in {"proactive_heals", "proactive_sp_egos", "ego_overrides"}}
    if coverage := _casualty_coverage(summary):
        trimmed["telemetry"] = dict(trimmed["telemetry"])
        partial = trimmed["telemetry"].pop("casualties", None)
        if partial is not None:
            trimmed["telemetry"]["casualties_in_observed_subset_only"] = partial
        if not telemetry.get("casualty_samples"):
            trimmed["telemetry"].pop("casualties_in_observed_subset_only", None)
        trimmed["战损观测不完整"] = coverage
    if "health_gate" in summary:
        trimmed["health_gate"] = _compact_health_gate(summary["health_gate"])
    gifts = summary.get("owned_gifts")
    if isinstance(gifts, list):
        trimmed["owned_gifts_count"] = len(gifts)
        trimmed["owned_gifts_sample"] = [str(g)[:32] for g in gifts[-12:]]
    trials = summary.get("trial_ledger")
    if isinstance(trials, dict):
        trimmed["trial_ledger_count"] = len(trials)
        trimmed["trial_ledger"] = dict(list(trials.items())[:12])
    battles = summary.get("battle_events")
    if isinstance(battles, list):
        trimmed["battle_events_count"] = len(battles)
        trimmed["battle_events_tail"] = [
            {
                k: ev[k]
                for k in ("floor", "elapsed_sec", "stalled", "exit_scene", "deadline_reached")
                if isinstance(ev, dict) and k in ev
            }
            for ev in battles[-5:]
        ]
    decisions = summary.get("floor_decisions")
    if isinstance(decisions, list):
        titles = {}
        for row in decisions:
            if not isinstance(row, dict) or type(row.get("floor")) is not int:
                continue
            pack = row.get("pack_exit")
            title = pack.get("title") if isinstance(pack, dict) and pack.get("left_screen") is True else row.get("chosen_pack")
            if isinstance(title, str) and title:
                titles[row["floor"]] = title[:32]
        if titles:
            trimmed["pack_screen_titles"] = titles
    elif isinstance(decisions, dict):
        trimmed["floor_decisions"] = dict(list(decisions.items())[-8:])
    return trimmed


def _extract_kb_queries(summary: dict[str, Any]) -> list[str]:
    queries: list[str] = []
    err = str(summary.get("error_detail") or "").strip()
    if err:
        queries.append(err[:120])
    queries.extend(list(_enemy_modifiers(summary))[:3])
    decisions = summary.get("floor_decisions")
    if isinstance(decisions, list):
        for item in reversed(decisions[-6:]):
            if isinstance(item, dict):
                for field in ("chosen_pack", "pack", "event", "title", "trial"):
                    val = str(item.get(field) or "").strip()
                    if val:
                        queries.append(val)
                        break
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        if q not in seen:
            seen.add(q)
            unique.append(q)
        if len(unique) >= 4:
            break
    return unique


class LocalCoach:
    """用本地 Qwen4 分析镜牢运行日志并生成待审策略提案（不直接改写线上记忆）。"""

    def __init__(
        self,
        *,
        client: LocalLLMClient | None = None,
        memory_path: Path | str | None = None,
        memory_dir: Path | str | None = None,
        kb: Any | None = None,
        kb_path: Path | str | None = None,
        model: str = DEFAULT_COACH_MODEL,
    ) -> None:
        self.model = model
        self.client = client if client is not None else LocalLLMClient(default_model=model)
        if memory_path is not None:
            self.memory_path = Path(memory_path)
            self.memory_dir = self.memory_path.parent
        elif memory_dir is not None:
            self.memory_dir = Path(memory_dir)
            self.memory_path = self.memory_dir / "learned_memory.json"
        else:
            self.memory_path = DEFAULT_LEARNED_MEMORY_PATH
            self.memory_dir = self.memory_path.parent
        if kb is False:
            self._kb = None
            self._kb_loaded = True
        else:
            self._kb = kb
            self._kb_loaded = kb is not None
        self._kb_path = kb_path
        self.last_status: str = "idle"
        self.last_finish_reason: str | None = None
        self.last_raw_reply_len: int = 0
        self.last_retried_nothink: bool = False

    def _get_kb(self) -> Any | None:
        if not self._kb_loaded:
            self._kb = _try_load_game_kb(self._kb_path)
            self._kb_loaded = True
        return self._kb

    def _gather_kb_snippets(self, summary: dict[str, Any]) -> list[dict[str, Any]]:
        kb = self._get_kb()
        if kb is None:
            return []
        snippets: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for query in _extract_kb_queries(summary):
            try:
                hits = kb.search(query, kinds=None, limit=3) or []
            except Exception:
                continue
            for hit in hits:
                if not isinstance(hit, dict):
                    continue
                kind = str(hit.get("kind") or "")
                name = str(hit.get("name") or hit.get("id") or "")
                key = (kind, name)
                if key in seen:
                    continue
                seen.add(key)
                text = str(hit.get("text") or "").strip()
                snippets.append(
                    {
                        "kind": kind,
                        "name": name,
                        "text": text[:220],
                    }
                )
                if len(snippets) >= 5:
                    return snippets
        return snippets

    def _gather_log_tail(self, run_dir: Path) -> str:
        parts: list[str] = []
        log_files = sorted(
            (p for p in run_dir.glob("*.log") if p.name != "postmortem.log"),
            key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            reverse=True,
        )
        if log_files:
            tail = _tail_text(log_files[0], 1800)
            if tail:
                parts.append(f"[{log_files[0].name}]\n{tail}")
        # The shared telemetry file can already contain the next run.
        # cycle_summary.telemetry was computed from this runner's start offset.
        return "\n".join(parts)

    def _build_messages(
        self,
        summary: dict[str, Any],
        current_memory: dict[str, Any],
        log_tail: str,
        kb_snippets: list[dict[str, Any]],
    ) -> list[dict[str, str]]:
        trimmed_summary = _trim_summary(summary)
        if summary.get("boss_timing"):
            trimmed_summary["boss_timing"] = summary["boss_timing"]
            trimmed_summary.pop("battle_events_tail", None)
            trimmed_summary.pop("battle_events_count", None)
            warnings = trimmed_summary.get("health_gate")
            if isinstance(warnings, dict) and warnings.get("violations"):
                labels = warnings.pop("violations")
                other = [note for note in labels if not note.startswith("单场战斗耗时过长")]
                if other:
                    warnings["violations"] = other
                if len(labels) > len(other):
                    trimmed_summary["slow_timing_warnings"] = len(labels) - len(other)
            if "telemetry" in trimmed_summary:
                # These are per-dispatch counts, not independent encounters.
                trimmed_summary["telemetry"] = {k: v for k, v in trimmed_summary["telemetry"].items() if k not in (
                    "battles_count", "extreme_battles_count", "avg_battle_sec", "max_battle_sec")}
        if summary.get("linked_run"):
            trimmed_summary["linked_run"] = summary["linked_run"]
        if summary.get("recovery") and not _settlement_only(summary):
            keys = ("elapsed_sec", "battle_total_time", "shop_total_time", "event_total_time")
            trimmed_summary["resumed_segment"] = {k: trimmed_summary.pop(k) for k in keys if k in trimmed_summary}
        if summary.get("final_waves"):
            trimmed_summary["final_waves"] = summary["final_waves"]
        if _settlement_only(summary):
            trimmed_summary["settlement_only"] = True
            if "elapsed_sec" in trimmed_summary:
                trimmed_summary["settlement_segment_sec"] = trimmed_summary.pop("elapsed_sec")
            if summary.get("prior_combat"):
                trimmed_summary["prior_combat"] = summary["prior_combat"]
            for key in ("battle_events_count", "battle_deadlines_reached", "telemetry", "battle_total_time",
                        "battle_events_tail", "health_gate", "shop_total_time", "event_total_time", "start_floor"):
                trimmed_summary.pop(key, None)
        trimmed_summary.pop("trial_ledger", None)
        trimmed_summary.pop("trial_ledger_count", None)
        if "health_gate" in trimmed_summary:
            trimmed_summary["run_warnings"] = trimmed_summary.pop("health_gate")
        effects = _enemy_modifiers(summary)
        stalled, missing = _stalled_rejoin(summary)
        if stalled:
            trimmed_summary["续局核验"] = stalled
        if missing:
            trimmed_summary.pop("owned_gifts_count", None)
            trimmed_summary.pop("owned_gifts_sample", None)
            effects = {}
        else:
            trimmed_summary["enemy_trial_modifiers"] = effects
        if summary.get("confirmed_shop_debits"):
            trimmed_summary["confirmed_shop_debits"] = summary["confirmed_shop_debits"]
        cur_overrides = {
            "pack_danger_overrides": dict(
                list((current_memory.get("pack_danger_overrides") or {}).items())[:20]
            ),
            "trial_keyword_overrides": dict(
                (k, v) for k, v in (current_memory.get("trial_keyword_overrides") or {}).items() if k in effects
            ),
        }

        # Drop optional detail at field boundaries instead of cutting a JSON object mid-key.
        for key in ("floor_decisions", "battle_events_tail", "owned_gifts_sample", "error_detail"):
            if len(json.dumps(trimmed_summary, ensure_ascii=False)) <= 2400:
                break
            trimmed_summary.pop(key, None)
        summary_json = json.dumps(trimmed_summary, ensure_ascii=False)
        overrides_json = json.dumps(cur_overrides, ensure_ascii=False)[:800]
        kb_json = json.dumps(kb_snippets, ensure_ascii=False)[:1000] if kb_snippets else "[]"

        system_prompt = (
            "You are a Limbus Company Mirror Dungeon offline tactical coach. "
            "Analyze the run summary and logs concisely and output ONLY one valid JSON object "
            "with no markdown explanation outside JSON:\n"
            "{\n"
            '  "diagnosis": "简短中文根因诊断",\n'
            '  "root_causes": ["根因1"],\n'
            '  "pack_danger_overrides": {"主题包关键词": 0.0},\n'
            '  "trial_keyword_overrides": {"苦难关键词": 0.0},\n'
            '  "notes": ["可执行改进建议1"]\n'
            "}\n"
            "Constraints:\n"
            "- Keep root_causes <= 4 concise items and notes <= 4 concise items.\n"
            "- Only propose numeric overrides in [0, 60] with |delta| <= 15 from current overrides.\n"
            "- Durability trial keywords (体力上限/最大体力/防御等级) are capped at 25 so they cannot outrank clash power threats.\n"
            "- Max 8 keys in pack_danger_overrides and max 8 keys in trial_keyword_overrides.\n"
            "- enemy_trial_modifiers 只描述敌方苦难。体力上限、造成伤害、受到伤害为敌方百分比修正。"
            "队员血量仅以各波最低可见体力和已读体力栏为准，人数不代表血量。输出占比未知。只按 run_warnings.violations 原文说明告警。\n"
            "- 饰品路线只表示目标，不证明持有或激活。编队编号不代表人数。在场观测仅统计本段各波首尾可读人数，不能推断编队规模、全程存活或阵亡人数。\n"
            "- battle_deadlines_reached 是单场时限触发次数。字段缺失时未知，不能填零。"
            "结算段只看 prior_combat 内此数值，和整局时限分开。\n"
            "- proactive_heals 仅见于极难战斗，普通战斗的治疗与EGO使用次数未知。商店治疗见 confirmed_shop_debits.party_heal。"
            "未读到的战损保持未知。只用本局生效的敌方苦难名称调整苦难惩罚。\n"
            "- resumed_segment 只计续局段。整局时间只看 linked_run，其中包含接回等待。"
            "boss_timing 表示同一场首领战被战中事件分段。samples 是计时段数，不可当成独立战斗次数。"
            "slow_timing_warnings 是慢速计时段的提示次数，不代表超时。"
            "星芒净变化需另核结算，不从地图、投入或耗时推算。\n"
            "- final_waves 汇总十五层同一首领的各波记录。2/3 指第二波，共三波。各波汇总多个回合，不能当成开局或楼层。"
            "hopeless 是初始绝对劣势槽数，不能推断输拼点次数。"
            "after_hopeless 的 pairs 是初判绝对劣势主槽与次回合同一头像可比的次数，lower 为净掉血，"
            "critical 是其中降至 80 血以内的次数。不能推断实际承伤、输拼点、阵亡或具体行动效果。"
            "heal_card_search 仅为治疗轮盘找卡，located 定位到卡片，not_located 未找到卡片。"
            "两者均不能推断装填、施放、命中、空放或实际回复量。"
            "frontline 只含各次挑战第二波起首次核实的在场血量和两回合后的独立读数，空值未知。"
            "栏位会调整，不能按位置推定同一人、阵亡数或治疗量。"
            "settlement_only 仅记录结算处理，不能据此推断领取成功、未战斗、无超时或整局耗时。"
            "settlement_segment_sec 只计收尾。prior_combat 为此前战斗计时段数和秒数，不能推断独立场次。\n"
            "- Leave override maps empty {} if no weight adjustment is clearly justified."
        )

        user_prompt = (
            f"Current overrides:\n{overrides_json}\n\n"
            f"Run summary:\n{summary_json}\n\n"
            f"Game KB snippets:\n{kb_json}\n\n"
            f"Run-local log tail:\n{log_tail or '(none)'}"
        )
        if len(user_prompt) > MAX_PROMPT_CHARS:
            user_prompt = user_prompt[:MAX_PROMPT_CHARS]

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    @staticmethod
    def _render_postmortem_md(proposal: dict[str, Any], run_dir: Path, proposal_path: Path | None) -> str:
        lines = [
            f"# Mirror Run Postmortem — {run_dir.name}",
            "",
            f"- **Created**: {proposal.get('created_at', '')}",
            f"- **Model**: {proposal.get('model', '')}",
            f"- **Outcome**: {proposal.get('outcome', '')} (max_floor={proposal.get('max_floor', '')})",
            f"- **Proposal JSON**: `{proposal_path}`" if proposal_path else "- **Proposal JSON**: (dry-run, not written)",
            "",
            "## 本局记录",
            *proposal.get("verified_notes", []),
            "",
        ]
        if "rejected_analysis" in proposal:
            return "\n".join(lines)
        lines.extend(["## 模型判断（待验证）", proposal.get("diagnosis") or "(none)", "", "## 可能原因"])
        causes = proposal.get("root_causes") or []
        lines.extend(f"- {c}" for c in causes) if causes else lines.append("- (none)")
        lines.extend(["", "## Proposed Overrides", "### Pack Danger Overrides"])
        pack_ov = proposal.get("pack_danger_overrides") or {}
        if pack_ov:
            lines.extend(f"- `{k}`: {v}" for k, v in pack_ov.items())
        else:
            lines.append("- (none)")
        lines.extend(["", "### Trial Keyword Overrides"])
        trial_ov = proposal.get("trial_keyword_overrides") or {}
        if trial_ov:
            lines.extend(f"- `{k}`: {v}" for k, v in trial_ov.items())
        else:
            lines.append("- (none)")
        lines.extend(["", "## Notes"])
        notes = proposal.get("notes") or []
        lines.extend(f"- {n}" for n in notes) if notes else lines.append("- (none)")
        lines.append("")
        return "\n".join(lines)

    def postmortem(
        self,
        run_dir: Path | str,
        *,
        dry_run: bool = False,
        model: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        """分析单次 Mirror 运行目录，返回经校验钳位的提案字典（离线或失败时返回 None）。"""
        run_path = Path(run_dir)
        self.last_status = "idle"
        self.last_finish_reason = None
        self.last_raw_reply_len = 0
        self.last_retried_nothink = False

        summary_path = run_path / "cycle_summary.json"
        if not summary_path.is_file():
            self.last_status = "no_summary"
            log.warning(f"未找到 cycle_summary.json，跳过复盘: {summary_path}")
            return None

        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.last_status = "no_summary"
            log.warning(f"读取 cycle_summary.json 失败 ({summary_path}): {exc}")
            return None
        if not isinstance(summary, dict):
            self.last_status = "no_summary"
            return None

        summary.pop("boss_timing", None)
        summary.pop("linked_run", None)
        summary.pop("prior_combat", None)
        summary.pop("final_waves", None)
        summary.pop("confirmed_shop_debits", None)
        rows = _review_decisions(run_path, summary)
        if rows:
            summary["floor_decisions"] = rows
        debits = _confirmed_debits(rows)
        if debits:
            summary["confirmed_shop_debits"] = debits
        current_memory = load_learned_memory(self.memory_path)
        log_tail = self._gather_log_tail(run_path)
        kb_snippets = self._gather_kb_snippets(summary)
        messages = self._build_messages(summary, current_memory, log_tail, kb_snippets)

        effective_model = model or self.model
        budget = float(timeout) if timeout is not None else float(getattr(self.client, "timeout", 90.0))
        deadline = time.monotonic() + max(1.0, budget)

        raw_reply = self.client.chat(
            messages,
            model=effective_model,
            max_tokens=DEFAULT_MAX_TOKENS,
            temperature=0.2,
            timeout=timeout,
        )
        self.last_finish_reason = getattr(self.client, "last_finish_reason", None)
        if raw_reply is None:
            client_status = getattr(self.client, "last_status", None)
            self.last_status = "unparsed" if client_status == "empty" else "offline"
            return None

        self.last_raw_reply_len = len(raw_reply)
        parsed = extract_json_payload(raw_reply)
        validated = validate_and_clamp_proposal(parsed, current_memory) if parsed is not None else None

        if validated is None and effective_model.endswith("-think"):
            remaining = deadline - time.monotonic()
            if remaining >= 5.0:
                self.last_retried_nothink = True
                log.info(
                    f"本地教练 think 输出解析失败 (finish_reason={self.last_finish_reason}, len={len(raw_reply)})，"
                    f"切换 {DEFAULT_NOTHINK_MODEL} 重试 (剩余预算 {remaining:.1f}s)"
                )
                retry_reply = self.client.chat(
                    messages,
                    model=DEFAULT_NOTHINK_MODEL,
                    max_tokens=DEFAULT_MAX_TOKENS,
                    temperature=0.2,
                    timeout=remaining,
                )
                self.last_finish_reason = getattr(self.client, "last_finish_reason", None)
                if retry_reply is not None:
                    self.last_raw_reply_len = len(retry_reply)
                    parsed = extract_json_payload(retry_reply)
                    validated = (
                        validate_and_clamp_proposal(parsed, current_memory) if parsed is not None else None
                    )

        if parsed is None:
            self.last_status = "unparsed"
            log.warning(
                f"本地教练输出未能解析为有效 JSON (finish_reason={self.last_finish_reason}, len={self.last_raw_reply_len})"
            )
            return None

        if validated is None:
            self.last_status = "invalid_schema"
            log.warning("本地教练 JSON 未通过字段校验")
            return None

        stalled, missing = _stalled_rejoin(summary)
        effects = {} if missing else _enemy_modifiers(summary)
        requested = validated["trial_keyword_overrides"]
        validated["trial_keyword_overrides"] = {k: v for k, v in requested.items() if k in effects}
        if len(requested) != len(validated["trial_keyword_overrides"]):
            validated["notes"].append("已排除本局苦难记录不支持的关键词调权。")
        self.last_status = "ok"

        verified = []
        for name, row in summary.get("final_waves", {}).items():
            verified.append(f"- 十五层 {name} 波，绝对劣势 {row['hopeless']}/{row['slots']} 槽，"
                            f"E.G.O 装填 {row['loaded']}，预测转好 {row['favorable']}，未知 {row['unknown']}。")
            if "最低可见体力" in row:
                verified.append(f"- {name} 波最低可见体力 {row['最低可见体力']}，"
                                f"最少在场人数 {row.get('最少在场人数', '未知')}。")
            if risk := row.get("after_hopeless"):
                verified.append(f"- {name} 波初判绝对劣势后，次回合同一头像净掉血 "
                                f"{risk['lower']}/{risk['pairs']}，其中降至 80 血以内 {risk['critical']} 次。"
                                "血量变化还受治疗和其他伤害影响。")
            if search := row.get("heal_card_search"):
                verified.append(f"- {name} 波查找治疗卡，定位 {search['located']} 次，未定位 {search['not_located']} 次。"
                                "施放和回复情况需另核。")
            for snap in row.get("frontline", []):
                def show(values):
                    return "、".join(str(n) if n is not None else "?" for n in values) or "未读到"

                verified.append(f"- 第 {snap['attempt']} 次挑战，{name} 波第 {snap['first_turn']} 回合"
                                f"在场体力 {show(snap['entry_hp'])}，两回合后 {show(snap.get('after_two_hp', []))}。"
                                "仅按当时栏位展示，换位后不能逐人相减。")
        if (run_path.parent.name == "mirror_loop" and summary.get("mode") == "endless_15f"
                and summary.get("outcome") in {"timeout", "stuck_battle_timeout", "stuck_stale_heartbeat",
                                               "running", "recovery_denied", "display_lost", "game_lost"}):
            validated["trial_keyword_overrides"] = {}
            validated["pack_danger_overrides"] = {}
            verified.append("- 当前为中断片段，保留诊断，等待本局结算后统一评估。")
        if _settlement_only(summary):
            validated["trial_keyword_overrides"] = {}
            validated["pack_danger_overrides"] = {}
            verified.append("- 当前段只处理结算，不能证明已领奖，本段不重复调权。")
            if timing := summary.get("prior_combat"):
                note = f"- 此前有 {timing['samples']} 段战斗计时，合计 {timing['seconds']} 秒。"
                if "battle_deadlines_reached" in timing:
                    note += f"触发单场时限 {timing['battle_deadlines_reached']} 次。"
                verified.append(note)
        if timing := summary.get("linked_run"):
            verified.append(f"- 开局至回厅 {timing['elapsed_sec']} 秒，含接回等待 {timing['recovery_sec']} 秒。"
                            f"合并 {timing['samples']} 段战斗计时，共 {timing['battle_sec']} 秒。")
        if timing := summary.get("boss_timing"):
            verified.append(f"- 十五层同一场首领战分为 {timing['samples']} 段，"
                            f"战中事件后接回 {timing['event_returns']} 次，共 {timing['seconds']} 秒。")
        if observed := _visible_roster(summary):
            samples, total, peak = observed
            verified.append(f"- 在场人数读数覆盖 {samples}/{total} 段，波次首尾最多同时可见 {peak} 人。")
        if coverage := _casualty_coverage(summary):
            verified.append(f"- 战损观测覆盖 {coverage} 段，无法确认全局阵亡人数。")
        if stalled:
            verified.append(f"- {stalled}")
            validated["pack_danger_overrides"] = {}
            validated["trial_keyword_overrides"] = {}
        if missing or _unverified_claim(summary, validated):
            # Retain the model text for audit, not in the fields read by a later reviewer.
            validated["rejected_analysis"] = {k: validated[k] for k in ("diagnosis", "root_causes", "notes")}
            validated.update(diagnosis="", root_causes=[], notes=[])
            validated["trial_keyword_overrides"] = {}
            validated["pack_danger_overrides"] = {}
            if not missing:
                verified.append("- 模型判断包含记录不支持的结论，已拦截本轮调权。")
        if not _settlement_only(summary) and (deadlines := _battle_deadlines(summary)) is not None:
            verified.append(f"- 共 {len(summary['battle_events'])} 段战斗计时，触发战斗时限 {deadlines} 次。")
        if effects:
            percent = {"体力上限", "造成伤害", "受到伤害", "首领体力上限"}
            stats = [f"{k} {v:+g}{'%' if k in percent else ''}" for k, v in effects.items()]
            verified.append("- 敌方苦难累计修正为" + "、".join(stats) + "。")
        health = summary.get("health_gate")
        if isinstance(health, dict) and isinstance(health.get("violations"), list):
            verified.extend(f"- 触发告警的记录为{v}。" for v in health["violations"][:5] if isinstance(v, str))
        for kind, name in (("skill_replacement", "换招"), ("party_heal", "商店治疗")):
            if kind in debits:
                verified.append(f"- {name}共 {debits[kind]['count']} 次，支出 {debits[kind]['spent']}。")
        proposal: dict[str, Any] = {
            **validated,
            "verified_notes": verified or ["- 本局未提供可核实的苦难、告警或治疗记录。"],
            "run_id": run_path.name,
            "run_dir": str(run_path),
            "mode": summary.get("mode"),
            "outcome": summary.get("outcome"),
            "max_floor": summary.get("max_floor"),
            "model": self.client.last_model or effective_model,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        proposal_path: Path | None = None
        if not dry_run:
            proposals_dir = self.memory_dir / "proposals"
            proposals_dir.mkdir(parents=True, exist_ok=True)
            safe_run = re.sub(r"[^0-9A-Za-z._-]+", "_", run_path.name).strip("_") or "run"
            stamp = time.strftime("%Y%m%d_%H%M%S")
            proposal_path = proposals_dir / f"{stamp}_{safe_run}.json"
            if proposal_path.exists():
                proposal_path = proposals_dir / f"{stamp}_{int(time.time() * 1000) % 1000:03d}_{safe_run}.json"
            proposal_path.write_text(json.dumps(proposal, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            md_path = run_path / "postmortem.md"
            md_path.write_text(self._render_postmortem_md(proposal, run_path, proposal_path), encoding="utf-8")
            proposal["proposal_path"] = str(proposal_path)
            proposal["postmortem_path"] = str(md_path)

        return proposal


__all__ = [
    "DEFAULT_API_KEY",
    "DEFAULT_COACH_MODEL",
    "DEFAULT_ENDPOINTS",
    "DURABILITY_OVERRIDE_MAX",
    "DURABILITY_TRIAL_KEYWORDS",
    "FALLBACK_LLAMA_MODEL",
    "LocalCoach",
    "LocalLLMClient",
    "MAX_OVERRIDE_DELTA",
    "MAX_OVERRIDE_KEYS",
    "OVERRIDE_MAX",
    "OVERRIDE_MIN",
    "extract_json_payload",
    "validate_and_clamp_proposal",
]
