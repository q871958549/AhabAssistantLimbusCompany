"""低频本地 Qwen4 镜牢事件顾问：结合 GameKB 与缓存提供事件选项决策，异常时静默回退。"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from module.expert.local_coach import (
    LocalLLMClient,
    _try_load_game_kb,
    extract_json_payload,
)
from module.expert.self_audit import DEFAULT_LEARNED_MEMORY_PATH
from module.logger import log

DEFAULT_EVENT_MODEL = "qwen4-35b-a3b-fast"
DEFAULT_EVENT_TIMEOUT_SEC = 10.0
MAX_KB_SNIPPET_CHARS = 1600
FORBIDDEN_OPTION_KEYWORD = "放弃"

_RICH_TAG_RE = re.compile(r"<[^>]+>")
_KEY_NORM_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")

_EVENT_SYSTEM_PROMPT = (
    "你是《边狱巴士》镜牢事件决策顾问。根据事件名称、背景文本、当前队伍上下文和各选项后果，"
    "为玩家选出收益最高且风险可控的选项。\n"
    "硬性规则：\n"
    "1. 绝对不能选择包含“放弃”的选项。\n"
    "2. 若 context 中 solo_mode 为 true（单通模式），避免选择“???”或“未知”高风险诅咒选项。\n"
    "3. 优先选择能获得 E.G.O 饰品、高性价比增益或与当前流派（archetype）契合的选项。\n"
    "4. 仅输出严格 JSON：{\"choice_index\": <整数索引>, \"reason\": \"<不超过40字简短理由>\"}。"
)


def _clean_text(raw: Any) -> str:
    if raw is None:
        return ""
    text = _RICH_TAG_RE.sub("", str(raw))
    return _WS_RE.sub(" ", text).strip()


def _normalize_key_part(raw: Any) -> str:
    cleaned = _clean_text(raw)
    return _KEY_NORM_RE.sub("", cleaned).lower()


def _is_forbidden_option(text: str) -> bool:
    return FORBIDDEN_OPTION_KEYWORD in text


def _is_unknown_option(text: str, is_unknown_flag: bool = False) -> bool:
    return bool(is_unknown_flag or "???" in text or "未知" in text)


def make_event_cache_key(event_title: str, options: Sequence[str]) -> str:
    """规范化事件标题与选项文本并生成稳定的 SHA1 缓存键。"""
    norm_title = _normalize_key_part(event_title)
    norm_opts = [_normalize_key_part(opt) for opt in options]
    canonical = f"{norm_title}||{'||'.join(norm_opts)}"
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def _chat_supports_timeout(chat_fn: Any) -> bool:
    try:
        sig = inspect.signature(chat_fn)
    except (TypeError, ValueError):
        return False
    return any(
        p.name == "timeout" or p.kind == inspect.Parameter.VAR_KEYWORD
        for p in sig.parameters.values()
    )


def _try_ocr_event_title(screenshot: Any) -> str:
    """在模块已加载 OCR 且截图为标准 16:9 高清图时，轻量读取事件左侧标题区。"""
    if screenshot is None or "module.ocr" not in sys.modules:
        return ""
    try:
        import numpy as np

        ocr_mod = sys.modules["module.ocr"]
        ocr_runner = getattr(ocr_mod, "ocr", None)
        if ocr_runner is None:
            return ""
        arr = np.asarray(screenshot)
        if arr.ndim not in (2, 3) or arr.size == 0:
            return ""
        h, w = arr.shape[:2]
        if h < 720 or abs(w / h - 16 / 9) > 0.03:
            return ""
        scale = h / 1440.0
        patch = arr[round(170 * scale) : round(420 * scale), round(120 * scale) : round(1320 * scale)]
        if not patch.size:
            return ""
        result = ocr_runner.run(patch)
        txts = getattr(result, "txts", None) or []
        lines = [_clean_text(t) for t in txts if _clean_text(t)]
        return lines[0] if lines else ""
    except Exception:
        return ""


class EventAdvisor:
    """基于 GameKB + 本地 Qwen4 (`qwen4-35b-a3b-fast`) + 持久化缓存的事件选择顾问。"""

    def __init__(
        self,
        kb: Any | None = None,
        client: Any | None = None,
        cache_path: Path | str | None = None,
        timeout: float = DEFAULT_EVENT_TIMEOUT_SEC,
        *,
        model: str = DEFAULT_EVENT_MODEL,
    ) -> None:
        self.timeout = min(DEFAULT_EVENT_TIMEOUT_SEC, max(0.5, float(timeout)))
        self.model = model or DEFAULT_EVENT_MODEL
        self.client = (
            client
            if client is not None
            else LocalLLMClient(default_model=self.model, timeout=self.timeout)
        )
        self.cache_path = (
            Path(cache_path)
            if cache_path is not None
            else DEFAULT_LEARNED_MEMORY_PATH.parent / "event_cache.json"
        )
        if kb is False:
            self._kb: Any | None = None
            self._kb_loaded = True
        else:
            self._kb = kb
            self._kb_loaded = kb is not None

        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] | None = None
        self.last_cache_key: str | None = None
        self.last_decision: dict[str, Any] | None = None

    def _get_kb(self) -> Any | None:
        if not self._kb_loaded:
            self._kb = _try_load_game_kb()
            self._kb_loaded = True
        return self._kb

    def _load_cache_unlocked(self) -> dict[str, dict[str, Any]]:
        if self._cache is not None:
            return self._cache
        loaded: dict[str, dict[str, Any]] = {}
        if self.cache_path.is_file():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    loaded = {
                        str(k): v for k, v in raw.items() if isinstance(k, str) and isinstance(v, dict)
                    }
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                log.debug(f"事件缓存读取失败，使用空缓存: {exc}")
        self._cache = loaded
        return self._cache

    def _save_cache_unlocked(self, cache: dict[str, dict[str, Any]]) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=".event_cache_",
                suffix=".tmp",
                dir=str(self.cache_path.parent),
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(cache, fh, ensure_ascii=False, indent=2)
                os.replace(tmp_path, self.cache_path)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        except OSError as exc:
            log.debug(f"事件缓存写入失败（已忽略）: {exc}")

    def _lookup_kb_event(self, event_title: str, options: Sequence[str]) -> dict[str, Any] | None:
        kb = self._get_kb()
        if kb is None:
            return None

        clean_title = _clean_text(event_title)
        if clean_title and hasattr(kb, "lookup_event"):
            try:
                hit = kb.lookup_event(clean_title)
                if isinstance(hit, dict):
                    return hit
            except Exception as exc:
                log.debug(f"GameKB.lookup_event 调用失败: {exc}")

        if not hasattr(kb, "search"):
            return None

        candidates: dict[str, tuple[int, dict[str, Any]]] = {}
        norm_opts = [_normalize_key_part(opt) for opt in options if not _is_forbidden_option(opt)]
        for opt in options:
            clean_opt = _clean_text(opt)
            if len(clean_opt) < 4 or _is_forbidden_option(clean_opt):
                continue
            try:
                hits = kb.search(clean_opt, kinds=["abnormality_event"], limit=3) or []
            except Exception:
                continue
            for item in hits:
                if not isinstance(item, dict):
                    continue
                rec_id = str(item.get("id") or item.get("name") or "")
                if not rec_id:
                    continue
                haystack = _normalize_key_part(
                    f"{item.get('text', '')} {' '.join(map(str, item.get('keywords') or ()))}"
                )
                overlap = sum(1 for no in norm_opts if len(no) >= 3 and no in haystack)
                prev = candidates.get(rec_id)
                if prev is None or overlap > prev[0]:
                    candidates[rec_id] = (overlap, item)

        if not candidates:
            return None
        best_overlap, best_item = max(candidates.values(), key=lambda pair: pair[0])
        return best_item if best_overlap >= 1 else None

    @staticmethod
    def _build_messages(
        event_title: str,
        options: list[str],
        context: dict[str, Any],
        kb_event: dict[str, Any] | None,
    ) -> list[dict[str, str]]:
        opt_lines = []
        for idx, text in enumerate(options):
            tag = " [禁止:含放弃]" if _is_forbidden_option(text) else ""
            opt_lines.append(f"[{idx}]{tag} {text}")

        ctx_summary = {
            "floor": context.get("floor"),
            "archetype": context.get("archetype"),
            "hard_mode": context.get("hard_mode"),
            "avg_hp_pct": context.get("avg_hp_pct"),
            "solo_mode": bool(context.get("solo_mode", False)),
            "owned_gifts": list(context.get("owned_gifts") or [])[:10],
        }
        ctx_clean = {k: v for k, v in ctx_summary.items() if v is not None and v != []}

        parts = [
            f"事件标题: {event_title or '未知'}",
            f"当前上下文: {json.dumps(ctx_clean, ensure_ascii=False)}",
            "可选项:\n" + "\n".join(opt_lines),
        ]
        if kb_event:
            kb_name = _clean_text(kb_event.get("name"))
            kb_text = str(kb_event.get("text") or "").strip()[:MAX_KB_SNIPPET_CHARS]
            parts.append(f"知识库匹配事件 ({kb_name}):\n{kb_text}")

        return [
            {"role": "system", "content": _EVENT_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    @staticmethod
    def _validate_choice(
        raw_choice: Any,
        options: list[str],
        *,
        solo_mode: bool,
        unknown_flags: Sequence[bool] | None = None,
    ) -> int | None:
        if isinstance(raw_choice, bool) or not isinstance(raw_choice, int):
            return None
        if not (0 <= raw_choice < len(options)):
            return None
        if _is_forbidden_option(options[raw_choice]):
            return None
        is_unk_flag = bool(unknown_flags[raw_choice]) if unknown_flags and raw_choice < len(unknown_flags) else False
        if solo_mode and _is_unknown_option(options[raw_choice], is_unk_flag):
            return None
        return raw_choice

    def choose(
        self,
        event_title: str,
        options: Sequence[str],
        context: dict[str, Any] | None = None,
    ) -> int | None:
        """返回建议选项索引 (0-based)；命中缓存直接返回，否则查询 KB + 本地 Qwen4，失败返回 None。"""
        option_texts = [_clean_text(opt) for opt in (options or ())]
        if not option_texts or all(_is_forbidden_option(opt) for opt in option_texts):
            return None

        ctx = dict(context) if isinstance(context, dict) else {}
        solo_mode = bool(ctx.get("solo_mode", False))
        unknown_flags = ctx.get("option_is_unknown")
        flag_seq = unknown_flags if isinstance(unknown_flags, Sequence) else None

        clean_title = _clean_text(event_title)
        cache_key = make_event_cache_key(clean_title, option_texts)
        self.last_cache_key = cache_key

        with self._lock:
            cache = self._load_cache_unlocked()
            cached = cache.get(cache_key)
            if isinstance(cached, dict):
                valid_cached = self._validate_choice(
                    cached.get("choice"),
                    option_texts,
                    solo_mode=solo_mode,
                    unknown_flags=flag_seq,
                )
                if valid_cached is not None:
                    self.last_decision = {
                        "cache_key": cache_key,
                        "cache_hit": True,
                        **cached,
                    }
                    return valid_cached

        kb_event = self._lookup_kb_event(clean_title, option_texts)
        messages = self._build_messages(clean_title, option_texts, ctx, kb_event)

        try:
            chat_fn = self.client.chat
            if _chat_supports_timeout(chat_fn):
                raw_reply = chat_fn(
                    messages,
                    model=self.model,
                    max_tokens=200,
                    temperature=0.1,
                    timeout=self.timeout,
                )
            else:
                raw_reply = chat_fn(
                    messages,
                    model=self.model,
                    max_tokens=200,
                    temperature=0.1,
                )
        except Exception as exc:
            log.debug(f"EventAdvisor LLM 调用异常，回退原逻辑: {exc}")
            return None

        payload = extract_json_payload(raw_reply)
        if not isinstance(payload, dict):
            return None

        choice_idx = self._validate_choice(
            payload.get("choice_index"),
            option_texts,
            solo_mode=solo_mode,
            unknown_flags=flag_seq,
        )
        if choice_idx is None:
            return None

        reason = _clean_text(payload.get("reason"))[:200]
        used_model = getattr(self.client, "last_model", None) or self.model
        entry: dict[str, Any] = {
            "choice": choice_idx,
            "reason": reason,
            "model": used_model,
            "ts": round(time.time(), 3),
            "outcome": None,
            "event_title": clean_title,
            "options": option_texts,
        }

        with self._lock:
            cache = self._load_cache_unlocked()
            cache[cache_key] = entry
            self._save_cache_unlocked(cache)

        self.last_decision = {
            "cache_key": cache_key,
            "cache_hit": False,
            **entry,
        }
        log.info(
            f"[EventAdvisor] 选择 #{choice_idx} ({option_texts[choice_idx][:20]}): {reason or '无理由'}"
        )
        return choice_idx

    def record_outcome(self, key: str, outcome: Any) -> bool:
        """为已缓存的事件决策写入后续结果反馈。"""
        if not key:
            return False
        with self._lock:
            cache = self._load_cache_unlocked()
            entry = cache.get(key)
            if not isinstance(entry, dict):
                return False
            entry["outcome"] = outcome
            entry["outcome_ts"] = round(time.time(), 3)
            self._save_cache_unlocked(cache)
            return True


def install_event_advisor(
    advisor: EventAdvisor,
    target: tuple[Any, str] | None = None,
) -> Callable[[], None]:
    """在运行时包裹事件决策方法（默认 `MirrorExpertAdvisor.choose_event_option`），返回幂等还原函数。"""
    if target is None:
        from module.expert import mirror_advisor as mirror_advisor_mod

        target_obj: Any = mirror_advisor_mod.MirrorExpertAdvisor
        attr_name = "choose_event_option"
    else:
        target_obj, attr_name = target

    orig_fn = getattr(target_obj, attr_name)
    try:
        sig = inspect.signature(orig_fn)
    except (TypeError, ValueError):
        sig = None

    @functools.wraps(orig_fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            bound_args: dict[str, Any] = {}
            if sig is not None:
                bound = sig.bind_partial(*args, **kwargs)
                bound_args = dict(bound.arguments)
            else:
                bound_args = dict(kwargs)

            raw_options = bound_args.get("options")
            if isinstance(raw_options, (list, tuple)) and raw_options:
                option_texts: list[str] = []
                orig_indices: list[int] = []
                unknown_flags: list[bool] = []
                for pos, item in enumerate(raw_options):
                    if isinstance(item, dict):
                        text = _clean_text(item.get("text"))
                        raw_idx = item.get("index", pos)
                        idx = int(raw_idx) if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else pos
                        is_unk = bool(item.get("is_unknown", False))
                    else:
                        text = _clean_text(item)
                        idx = pos
                        is_unk = False
                    option_texts.append(text)
                    orig_indices.append(idx)
                    unknown_flags.append(is_unk)

                if any(option_texts):
                    self_obj = bound_args.get("self")
                    event_title = _clean_text(bound_args.get("event_title"))
                    if not event_title:
                        event_title = _try_ocr_event_title(bound_args.get("screenshot"))

                    context: dict[str, Any] = {
                        "floor": bound_args.get("floor"),
                        "avg_hp_pct": bound_args.get("avg_hp_pct", 1.0),
                        "solo_mode": bool(bound_args.get("solo_mode", False)),
                        "option_is_unknown": unknown_flags,
                    }
                    if isinstance(bound_args.get("context"), dict):
                        context.update(bound_args["context"])
                    if self_obj is not None:
                        context.setdefault("archetype", getattr(self_obj, "archetype", None))
                        context.setdefault("hard_mode", getattr(self_obj, "hard_mode", None))
                        owned = getattr(self_obj, "owned_gifts", None)
                        if owned:
                            context.setdefault("owned_gifts", list(owned))

                    choice_pos = advisor.choose(event_title, option_texts, context=context)
                    if choice_pos is not None and 0 <= choice_pos < len(orig_indices):
                        return orig_indices[choice_pos]
        except Exception as exc:
            log.debug(f"EventAdvisor 包装器异常，回退原始事件抉择: {exc}")

        return orig_fn(*args, **kwargs)

    setattr(target_obj, attr_name, _wrapped)
    restored = False

    def _restore() -> None:
        nonlocal restored
        if restored:
            return
        setattr(target_obj, attr_name, orig_fn)
        restored = True

    return _restore


__all__ = [
    "DEFAULT_EVENT_MODEL",
    "DEFAULT_EVENT_TIMEOUT_SEC",
    "EventAdvisor",
    "install_event_advisor",
    "make_event_cache_key",
]
