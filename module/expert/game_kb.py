"""《边狱巴士》本地化游戏知识库（SQLite + FTS5 trigram）构建与检索接口。"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Iterable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

DEFAULT_KB_PATH = Path.home() / ".local" / "share" / "aalc" / "game_kb.sqlite"
DEFAULT_STEAM_LANG_DIR = Path(
    "/home/timmy/Games/SteamLibrary/steamapps/common/Limbus Company/LimbusCompany_Data/Lang/LLC_zh-CN"
)

KINDS: tuple[str, ...] = (
    "ego",
    "ego_gift",
    "theme_pack",
    "abnormality_event",
    "identity",
    "status",
)

_KIND_ALIASES: dict[str, str] = {
    "keyword": "status",
    "keywords": "status",
    "status": "status",
    "event": "abnormality_event",
    "events": "abnormality_event",
    "abnormality_event": "abnormality_event",
    "gift": "ego_gift",
    "gifts": "ego_gift",
    "ego_gift": "ego_gift",
    "pack": "theme_pack",
    "packs": "theme_pack",
    "theme_pack": "theme_pack",
    "ego": "ego",
    "identity": "identity",
    "identities": "identity",
    "personality": "identity",
}

_RICH_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_OCR_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_BRACKET_TAG_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9_]*)\]")

_TAG_ZH_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("烧伤", ("[Combustion]", "烧伤", "灼伤")),
    ("流血", ("[Laceration]", "[Bleeding]", "流血")),
    ("震颤", ("[Vibration]", "震颤")),
    ("破裂", ("[Burst]", "破裂")),
    ("沉沦", ("[Sinking]", "沉沦")),
    ("呼吸", ("[Breath]", "呼吸", "暴击")),
    ("充能", ("[Charge]", "充能")),
    ("理智", ("理智", "精神")),
    ("体力", ("体力", "生命")),
    ("拼点", ("拼点", "威力")),
    ("斩击", ("斩击",)),
    ("突刺", ("突刺",)),
    ("打击", ("打击",)),
    ("傲慢", ("傲慢",)),
    ("暴怒", ("暴怒",)),
    ("色欲", ("色欲",)),
    ("怠惰", ("怠惰",)),
    ("暴食", ("暴食",)),
    ("忧郁", ("忧郁",)),
    ("嫉妒", ("嫉妒",)),
    ("反击", ("反击",)),
    ("闪避", ("闪避",)),
    ("防御", ("防御", "守备")),
)


def _clean_text(raw: Any) -> str:
    """清除 Unity 富文本标签并规范化空白字符。"""
    if raw is None:
        return ""
    text = _RICH_TAG_RE.sub("", str(raw))
    lines = [_WS_RE.sub(" ", line).strip() for line in text.replace("\r\n", "\n").split("\n")]
    return "\n".join(line for line in lines if line)


def _normalize_ocr_text(raw: Any) -> str:
    """移除空白与标点以增强对 OCR 噪声的容错匹配。"""
    cleaned = _clean_text(raw)
    return _OCR_STRIP_RE.sub("", cleaned).lower()


def _normalize_kind(kind: str) -> str:
    return _KIND_ALIASES.get(kind.strip().lower(), kind.strip().lower())


def _extract_keywords(text: str, extra: Iterable[str] = ()) -> list[str]:
    seen: set[str] = set()
    keywords: list[str] = []

    def _add(val: str) -> None:
        item = _clean_text(val)
        if item and item not in seen:
            seen.add(item)
            keywords.append(item)

    for item in extra:
        _add(item)

    for label, triggers in _TAG_ZH_HINTS:
        if any(trig in text for trig in triggers):
            _add(label)

    for match in _BRACKET_TAG_RE.finditer(text):
        _add(match.group(1))

    return keywords


def _iter_data_list(path: Path) -> list[dict[str, Any]]:
    """安全读取 LLC_zh-CN JSON 中的 dataList 条目。"""
    try:
        raw = path.read_text(encoding="utf-8-sig")
        payload = json.loads(raw)
    except (OSError, UnicodeDecodeError, ValueError):
        return []
    if isinstance(payload, dict):
        items = payload.get("dataList")
    elif isinstance(payload, list):
        items = payload
    else:
        return []
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def resolve_lang_dir(lang_dir: Path | str | None = None) -> Path:
    """解析 LLC_zh-CN 目录路径；优先使用显式参数，其次自动探测游戏目录。"""
    if lang_dir is not None:
        resolved = Path(lang_dir).expanduser()
        if not resolved.is_dir():
            raise FileNotFoundError(f"未找到本地化目录: {resolved}")
        return resolved

    try:
        from module.update.llc_localize import LLC_LANG_NAME, find_limbus_game_dir

        game_dir = find_limbus_game_dir()
        if game_dir is not None:
            candidate = game_dir / "LimbusCompany_Data" / "Lang" / LLC_LANG_NAME
            if candidate.is_dir():
                return candidate
    except Exception:
        pass

    if DEFAULT_STEAM_LANG_DIR.is_dir():
        return DEFAULT_STEAM_LANG_DIR
    raise FileNotFoundError("未找到《边狱巴士》LLC_zh-CN 本地化目录，请通过 --lang-dir 指定")


def _load_ego_skill_summaries(lang_dir: Path) -> dict[str, list[str]]:
    """按前缀索引 E.G.O 技能文本，用于补充 Egos.json 描述。"""
    by_skill_id: dict[str, str] = {}
    for path in sorted(lang_dir.glob("Skills_Ego*.json")):
        for item in _iter_data_list(path):
            sid = item.get("id")
            if sid is None:
                continue
            levels = item.get("levelList")
            if not isinstance(levels, list) or not levels:
                continue
            top_lvl = levels[-1] if isinstance(levels[-1], dict) else None
            if top_lvl is None:
                continue
            parts: list[str] = []
            desc = _clean_text(top_lvl.get("desc"))
            if desc:
                parts.append(desc)
            coin_list = top_lvl.get("coinlist")
            if isinstance(coin_list, list):
                for coin in coin_list:
                    if not isinstance(coin, dict):
                        continue
                    for cd in coin.get("coindescs") or []:
                        if isinstance(cd, dict):
                            cd_text = _clean_text(cd.get("desc"))
                            if cd_text:
                                parts.append(cd_text)
            if parts:
                by_skill_id[str(sid)] = " ".join(parts)
    return {"raw": by_skill_id}  # type: ignore[return-value]


def _parse_egos(lang_dir: Path) -> list[dict[str, Any]]:
    skill_map: dict[str, str] = _load_ego_skill_summaries(lang_dir).get("raw", {})  # type: ignore[assignment]
    skills_by_prefix: dict[str, list[str]] = {}
    for sid, summary in skill_map.items():
        for cut in (2, 1):
            if len(sid) > cut:
                skills_by_prefix.setdefault(sid[:-cut], []).append(summary)

    records_by_id: dict[str, dict[str, Any]] = {}
    for path in sorted(lang_dir.glob("Egos*.json")):
        for item in _iter_data_list(path):
            raw_id = item.get("id")
            name = _clean_text(item.get("name"))
            if raw_id is None or not name:
                continue
            eid = str(raw_id)
            desc = _clean_text(item.get("desc"))
            skill_notes = skills_by_prefix.get(eid, [])
            parts = [p for p in [desc, *skill_notes[:2]] if p]
            text = "\n".join(parts) if parts else name
            records_by_id[eid] = {
                "kind": "ego",
                "id": eid,
                "name": name,
                "text": text,
                "keywords": _extract_keywords(f"{name}\n{text}", ("E.G.O", "EGO")),
            }
    return list(records_by_id.values())


def _parse_ego_gifts(lang_dir: Path) -> list[dict[str, Any]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    for path in sorted(lang_dir.glob("EGOgift*.json")):
        for item in _iter_data_list(path):
            raw_id = item.get("id")
            name = _clean_text(item.get("name"))
            if raw_id is None or not name:
                continue
            gid = str(raw_id)
            desc = _clean_text(item.get("desc"))
            simple_parts: list[str] = []
            for entry in item.get("simpleDesc") or []:
                if isinstance(entry, dict):
                    st = _clean_text(entry.get("simpleDesc"))
                    if st and st not in desc:
                        simple_parts.append(st)
                elif isinstance(entry, str):
                    st = _clean_text(entry)
                    if st and st not in desc:
                        simple_parts.append(st)
            parts = [p for p in [desc, *simple_parts] if p]
            text = "\n".join(parts) if parts else name
            records_by_id[gid] = {
                "kind": "ego_gift",
                "id": gid,
                "name": name,
                "text": text,
                "keywords": _extract_keywords(f"{name}\n{text}", ("E.G.O饰品", "饰品")),
            }
    return list(records_by_id.values())


def _parse_theme_packs(lang_dir: Path) -> list[dict[str, Any]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    for path in sorted(lang_dir.glob("MirrorDungeonTheme*.json")):
        for item in _iter_data_list(path):
            raw_id = item.get("id")
            name = _clean_text(item.get("name"))
            if raw_id is None or not name:
                continue
            pid = str(raw_id)
            desc = _clean_text(item.get("desc"))
            text = f"{name}\n{desc}" if desc else f"镜像迷宫主题卡包: {name}"
            records_by_id[pid] = {
                "kind": "theme_pack",
                "id": pid,
                "name": name,
                "text": text,
                "keywords": _extract_keywords(text, ("主题卡包", "卡包", "镜像迷宫")),
            }
    return list(records_by_id.values())


def _fallback_event_name(*candidates: str, prefix: str, raw_id: str) -> str:
    for cand in candidates:
        if cand:
            first_line = cand.split("\n", 1)[0].strip()
            if first_line:
                return first_line[:48]
    return f"{prefix}_{raw_id}"


def _parse_events(lang_dir: Path) -> list[dict[str, Any]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    action_names_by_id: dict[str, str] = {}

    for path in sorted(lang_dir.glob("ActionEvents*.json")):
        for item in _iter_data_list(path):
            raw_id = item.get("id")
            if raw_id is None:
                continue
            rid = str(raw_id)
            raw_name = _clean_text(item.get("name"))
            sub_desc = _clean_text(item.get("subDesc"))
            desc = _clean_text(item.get("desc"))
            if raw_name:
                action_names_by_id[rid] = raw_name

            option_lines: list[str] = []
            option_msgs: list[str] = []
            for idx, opt in enumerate(item.get("options") or [], start=1):
                if not isinstance(opt, dict):
                    continue
                msg = _clean_text(opt.get("message"))
                msg_desc = _clean_text(opt.get("messageDesc"))
                res_list = [_clean_text(r) for r in (opt.get("result") or []) if _clean_text(r)]
                if msg:
                    option_msgs.append(msg)
                line = f"选项{idx}: {msg or '(无文本)'}"
                if msg_desc:
                    line += f" [{msg_desc}]"
                if res_list:
                    line += f" -> {res_list[0][:140]}"
                option_lines.append(line)

            if not raw_name and not sub_desc and not desc and not option_lines:
                continue

            name = raw_name or _fallback_event_name(sub_desc, desc, prefix="事件", raw_id=rid)
            body_parts = [p for p in [sub_desc, desc, *option_lines] if p]
            text = "\n".join(body_parts) if body_parts else name
            rec_id = f"action:{rid}"
            records_by_id[rec_id] = {
                "kind": "abnormality_event",
                "id": rec_id,
                "name": name,
                "text": text,
                "keywords": _extract_keywords(
                    f"{name}\n{text}",
                    ("事件", "异常事件", "选项事件", *option_msgs[:6]),
                ),
            }

    for path in sorted(lang_dir.glob("AbEvents*.json")):
        if "ResultLog" in path.name:
            continue
        for item in _iter_data_list(path):
            raw_id = item.get("id")
            if raw_id is None:
                continue
            rid = str(raw_id)
            raw_title = _clean_text(item.get("title"))
            prev_desc = _clean_text(item.get("prevDesc"))
            event_desc = _clean_text(item.get("eventDesc"))
            behave_desc = _clean_text(item.get("behaveDesc"))
            success_list = [_clean_text(s) for s in (item.get("successDesc") or []) if _clean_text(s)]
            failure_list = [_clean_text(s) for s in (item.get("failureDesc") or []) if _clean_text(s)]

            if (
                not raw_title
                and not prev_desc
                and not event_desc
                and not behave_desc
                and not success_list
                and not failure_list
            ):
                continue

            parent_name = action_names_by_id.get(rid[:-2], "") if len(rid) > 2 else ""
            name = raw_title or parent_name or _fallback_event_name(
                prev_desc, event_desc, behave_desc, prefix="异想体事件", raw_id=rid
            )

            parts = [p for p in [prev_desc, event_desc] if p]
            if behave_desc:
                parts.append(f"判定: {behave_desc}")
            if success_list:
                parts.append(f"成功: {success_list[0][:160]}")
            if failure_list:
                parts.append(f"失败: {failure_list[0][:160]}")
            text = "\n".join(parts) if parts else name

            rec_id = f"ab:{rid}"
            records_by_id[rec_id] = {
                "kind": "abnormality_event",
                "id": rec_id,
                "name": name,
                "text": text,
                "keywords": _extract_keywords(f"{name}\n{text}", ("事件", "异想体事件", "判定")),
            }

    return list(records_by_id.values())


def _format_personality_skill(item: dict[str, Any]) -> tuple[str, str, str] | None:
    """提取单条人格技能最高同步等级的描述与硬币效果，按前缀归属到人格 ID。"""
    sid = str(item.get("id") or "").strip()
    if len(sid) < 3:
        return None
    pid = sid[:-2]

    levels = item.get("levelList")
    best: dict[str, Any] = item
    if isinstance(levels, list):
        dict_levels = [lvl for lvl in levels if isinstance(lvl, dict)]
        if dict_levels:
            numeric = [
                (float(lvl["level"]), idx, lvl)
                for idx, lvl in enumerate(dict_levels)
                if isinstance(lvl.get("level"), (int, float)) and not isinstance(lvl.get("level"), bool)
            ]
            best = max(numeric, key=lambda row: (row[0], row[1]))[2] if numeric else dict_levels[-1]

    sname = _clean_text(best.get("name"))
    sdesc = _clean_text(best.get("desc"))
    coin_parts: list[str] = []
    coin_list = best.get("coinlist")
    if isinstance(coin_list, list):
        for c_idx, coin in enumerate(coin_list, start=1):
            if not isinstance(coin, dict) or not isinstance(coin.get("coindescs"), list):
                continue
            descs = [
                text
                for cd in coin["coindescs"]
                if isinstance(cd, dict) and (text := _clean_text(cd.get("desc")))
            ]
            if descs:
                coin_parts.append(f"[硬币{c_idx}] " + "；".join(descs))

    parts = [p for p in [sdesc, *coin_parts] if p]
    if not sname and not parts:
        return None
    header = f"技能{sid[-2:]} {sname}".strip() if sname else f"技能{sid[-2:]}"
    line = f"{header}: {' | '.join(parts)}" if parts else header
    return pid, sid, line


def _load_personality_skills(lang_dir: Path) -> dict[str, list[str]]:
    """从 Skills_personality*.json 读取所有人格技能，按人格 ID 分组并去重。"""
    grouped: dict[str, dict[str, str]] = {}
    for path in sorted(lang_dir.glob("Skills_personality*.json")):
        for item in _iter_data_list(path):
            parsed = _format_personality_skill(item)
            if parsed is None:
                continue
            pid, sid, line = parsed
            grouped.setdefault(pid, {})[sid] = line
    return {pid: [line for _, line in sorted(entries.items())] for pid, entries in grouped.items()}


def _load_personality_passives(lang_dir: Path, valid_pids: set[str]) -> dict[str, list[str]]:
    """从人格相关 Passive*.json 提取战斗被动与支援被动，过滤敌方/异想体被动。"""
    grouped: dict[str, dict[str, str]] = {}
    for path in sorted(lang_dir.glob("Passive*.json")):
        lower_name = path.name.lower()
        if any(skip in lower_name for skip in ("abnormality", "ego", "bossraid")):
            continue
        for item in _iter_data_list(path):
            raw_id = str(item.get("id") or "").strip()
            if len(raw_id) < 3:
                continue
            pid = raw_id[:-2]
            if pid not in valid_pids:
                continue
            pname = _clean_text(item.get("name"))
            pdesc = _clean_text(item.get("desc"))
            if not pname and not pdesc:
                continue
            suf = raw_id[-2:]
            label = "支援被动" if suf.isdigit() and int(suf) >= 20 else "战斗被动"
            header = f"{label} {pname}".strip()
            line = f"{header}: {pdesc}" if pdesc else header
            grouped.setdefault(pid, {})[raw_id] = line
    return {pid: [line for _, line in sorted(entries.items())] for pid, entries in grouped.items()}


def _parse_identities(lang_dir: Path) -> list[dict[str, Any]]:
    base_entries: dict[str, tuple[str, str, str, str]] = {}
    for path in sorted(lang_dir.glob("Personalities*.json")):
        for item in _iter_data_list(path):
            raw_id = item.get("id")
            base_name = _clean_text(item.get("name"))
            if raw_id is None or not base_name:
                continue
            pid = str(raw_id)
            title = _clean_text(item.get("title")).replace("\n", " ")
            name_with_title = _clean_text(item.get("nameWithTitle")).replace("\n", " ")
            desc = _clean_text(item.get("desc"))
            display_name = f"{title} {base_name}".strip() if title else base_name
            base_entries[pid] = (display_name, base_name, name_with_title, desc)

    skills_by_pid = _load_personality_skills(lang_dir)
    passives_by_pid = _load_personality_passives(lang_dir, set(base_entries))
    records: list[dict[str, Any]] = []
    for pid, (display_name, base_name, name_with_title, desc) in base_entries.items():
        text = "\n".join(
            p
            for p in [
                display_name,
                desc,
                *skills_by_pid.get(pid, ()),
                *passives_by_pid.get(pid, ()),
            ]
            if p
        )
        records.append(
            {
                "kind": "identity",
                "id": pid,
                "name": display_name,
                "text": text,
                "keywords": _extract_keywords(text, ("人格", base_name, name_with_title)),
            }
        )
    return records


def _parse_statuses(lang_dir: Path) -> list[dict[str, Any]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    candidate_files: list[Path] = []
    for pattern in (
        "Bufs*.json",
        "BattleKeywords*.json",
        "KeywordDictionary.json",
        "SynergyKeyword.json",
        "EgoGiftCategory.json",
        "ChoiceEventKeyword.json",
    ):
        candidate_files.extend(sorted(lang_dir.glob(pattern)))

    for path in candidate_files:
        for item in _iter_data_list(path):
            raw_id = item.get("id")
            name = _clean_text(item.get("name"))
            if raw_id is None or not name:
                continue
            sid = str(raw_id)
            desc = _clean_text(item.get("desc") or item.get("summary") or item.get("content"))
            text = f"{name}\n{desc}" if desc else name
            records_by_id[sid] = {
                "kind": "status",
                "id": sid,
                "name": name,
                "text": text,
                "keywords": _extract_keywords(text, ("关键词", "状态效果")),
            }
    return list(records_by_id.values())


def _parse_all_records(lang_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    records.extend(_parse_egos(lang_dir))
    records.extend(_parse_ego_gifts(lang_dir))
    records.extend(_parse_theme_packs(lang_dir))
    records.extend(_parse_events(lang_dir))
    records.extend(_parse_identities(lang_dir))
    records.extend(_parse_statuses(lang_dir))
    return records


def _create_fts_table(conn: sqlite3.Connection) -> str:
    """创建 FTS5 索引（优先 trigram 分词，不支持时降级）。"""
    for mode, ddl in (
        (
            "trigram",
            "CREATE VIRTUAL TABLE records_fts USING fts5("
            "kind, name, text, keywords_text, "
            "content='records', content_rowid='rowid', tokenize='trigram')",
        ),
        (
            "fts5",
            "CREATE VIRTUAL TABLE records_fts USING fts5("
            "kind, name, text, keywords_text, "
            "content='records', content_rowid='rowid')",
        ),
    ):
        try:
            conn.execute(ddl)
            conn.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")
            return mode
        except sqlite3.OperationalError:
            conn.execute("DROP TABLE IF EXISTS records_fts")
    return "none"


def is_kb_stale(
    lang_dir: Path | str | None = None,
    db_path: Path | str | None = None,
) -> bool:
    """判断 SQLite 知识库是否缺失或落后于任一 LLC_zh-CN JSON 文件的修改时间。"""
    target_path = Path(db_path).expanduser() if db_path is not None else DEFAULT_KB_PATH
    if not target_path.is_file():
        return True
    try:
        db_mtime = target_path.stat().st_mtime
    except OSError:
        return True
    try:
        source_dir = resolve_lang_dir(lang_dir)
    except FileNotFoundError:
        return False
    for json_path in source_dir.glob("*.json"):
        try:
            if json_path.stat().st_mtime > db_mtime:
                return True
        except OSError:
            continue
    return False


def build_game_kb(
    lang_dir: Path | str | None = None,
    out_path: Path | str | None = None,
    *,
    stats_dir: Path | str | None = None,
) -> dict[str, int]:
    """解析 LLC_zh-CN 游戏文本（可选合并社区数值包）并原子写入 SQLite 知识库，返回各分类记录数。"""
    source_dir = resolve_lang_dir(lang_dir)
    target_path = Path(out_path).expanduser() if out_path is not None else DEFAULT_KB_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    records = _parse_all_records(source_dir)
    ident_stats: dict[str, dict[str, Any]] = {}
    ego_stats: dict[str, dict[str, Any]] = {}
    resolved_stats_dir: str | None = None
    if stats_dir is not None:
        from module.expert.team_data import (
            format_ego_stats_text,
            format_identity_stats_text,
            load_community_stats,
        )

        stats_path = Path(stats_dir).expanduser()
        resolved_stats_dir = str(stats_path)
        ident_stats, ego_stats = load_community_stats(stats_path)
        for rec in records:
            if rec["kind"] == "identity" and rec["id"] in ident_stats:
                extra_text = format_identity_stats_text(ident_stats[rec["id"]])
                if extra_text:
                    rec["text"] = f"{rec['text']}\n{extra_text}"
                    rec["keywords"] = _extract_keywords(rec["text"], rec["keywords"])
            elif rec["kind"] == "ego" and rec["id"] in ego_stats:
                extra_text = format_ego_stats_text(ego_stats[rec["id"]])
                if extra_text:
                    rec["text"] = f"{rec['text']}\n{extra_text}"
                    rec["keywords"] = _extract_keywords(rec["text"], rec["keywords"])

    counts: dict[str, int] = {kind: 0 for kind in KINDS}
    for rec in records:
        counts[rec["kind"]] = counts.get(rec["kind"], 0) + 1

    fd, tmp_name = tempfile.mkstemp(prefix=".game_kb_", suffix=".sqlite.tmp", dir=str(target_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute(
                "CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE records ("
                "rowid INTEGER PRIMARY KEY, "
                "kind TEXT NOT NULL, "
                "id TEXT NOT NULL, "
                "name TEXT NOT NULL, "
                "text TEXT NOT NULL, "
                "keywords_json TEXT NOT NULL, "
                "keywords_text TEXT NOT NULL, "
                "norm_name TEXT NOT NULL, "
                "UNIQUE(kind, id))"
            )
            conn.execute("CREATE INDEX idx_records_kind_name ON records(kind, name)")
            conn.execute("CREATE INDEX idx_records_kind_norm_name ON records(kind, norm_name)")
            conn.execute(
                "CREATE TABLE combat_stats ("
                "kind TEXT NOT NULL, "
                "id TEXT NOT NULL, "
                "stats_json TEXT NOT NULL, "
                "PRIMARY KEY(kind, id))"
            )

            rows = [
                (
                    rec["kind"],
                    rec["id"],
                    rec["name"],
                    rec["text"],
                    json.dumps(rec["keywords"], ensure_ascii=False),
                    " ".join(rec["keywords"]),
                    _normalize_ocr_text(rec["name"]),
                )
                for rec in records
            ]
            conn.executemany(
                "INSERT OR REPLACE INTO records "
                "(kind, id, name, text, keywords_json, keywords_text, norm_name) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

            stats_rows = [
                ("identity", iid, json.dumps(st, ensure_ascii=False))
                for iid, st in ident_stats.items()
            ] + [
                ("ego", eid, json.dumps(st, ensure_ascii=False))
                for eid, st in ego_stats.items()
            ]
            if stats_rows:
                conn.executemany(
                    "INSERT OR REPLACE INTO combat_stats (kind, id, stats_json) VALUES (?, ?, ?)",
                    stats_rows,
                )

            fts_mode = _create_fts_table(conn)
            stats_counts = {"identity": len(ident_stats), "ego": len(ego_stats)}
            conn.executemany(
                "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
                [
                    ("fts_mode", fts_mode),
                    ("source_dir", str(source_dir)),
                    ("counts_json", json.dumps(counts, ensure_ascii=False)),
                    ("stats_dir", resolved_stats_dir or ""),
                    ("stats_counts_json", json.dumps(stats_counts, ensure_ascii=False)),
                ],
            )
            conn.commit()
        finally:
            conn.close()

        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return counts


def _char_bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i : i + 2] for i in range(len(text) - 1)}


def _bigram_jaccard(a: str, b: str) -> float:
    sa = _char_bigrams(a)
    sb = _char_bigrams(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
    try:
        keywords = json.loads(row["keywords_json"])
        if not isinstance(keywords, list):
            keywords = []
    except ValueError:
        keywords = []
    return {
        "kind": str(row["kind"]),
        "id": str(row["id"]),
        "name": str(row["name"]),
        "text": str(row["text"]),
        "keywords": keywords,
    }


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class GameKB:
    """《边狱巴士》只读 SQLite 知识库检索客户端。"""

    def __init__(self, conn: sqlite3.Connection, path: Path, fts_mode: str) -> None:
        self._conn = conn
        self.path = path
        self.fts_mode = fts_mode
        self._event_cache: list[tuple[int, str, str, str]] | None = None

    @classmethod
    def load(cls, path: Path | str | None = None) -> GameKB | None:
        """加载已构建的 SQLite 知识库；文件不存在或损坏时返回 None。"""
        resolved = Path(path).expanduser() if path is not None else DEFAULT_KB_PATH
        if not resolved.is_file():
            return None
        try:
            conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT value FROM metadata WHERE key = 'fts_mode'"
            ).fetchone()
            fts_mode = str(row["value"]) if row is not None else "none"
            conn.execute("SELECT 1 FROM records LIMIT 1").fetchone()
            return cls(conn=conn, path=resolved, fts_mode=fts_mode)
        except sqlite3.Error:
            return None

    def close(self) -> None:
        """关闭数据库连接。"""
        self._conn.close()

    def __enter__(self) -> GameKB:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def counts(self) -> dict[str, int]:
        """返回知识库中每个分类的记录数量。"""
        rows = self._conn.execute("SELECT kind, COUNT(*) AS cnt FROM records GROUP BY kind").fetchall()
        return {str(r["kind"]): int(r["cnt"]) for r in rows}

    def _normalize_kinds_filter(self, kinds: Iterable[str] | None) -> list[str] | None:
        if kinds is None:
            return None
        if isinstance(kinds, str):
            raw_list = [kinds]
        else:
            raw_list = list(kinds)
        return [_normalize_kind(k) for k in raw_list if str(k).strip()]

    def _fetch_by_rowids(self, rowids: list[int]) -> dict[int, dict[str, Any]]:
        if not rowids:
            return {}
        placeholders = ",".join("?" for _ in rowids)
        rows = self._conn.execute(
            f"SELECT rowid, kind, id, name, text, keywords_json FROM records WHERE rowid IN ({placeholders})",
            rowids,
        ).fetchall()
        return {int(r["rowid"]): _row_to_record(r) for r in rows}

    def search(
        self,
        query: str,
        kinds: Iterable[str] | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """按关键词或短语检索记录；优先使用 FTS5 trigram，短词或无 FTS5 时自动回退 LIKE。"""
        q = _clean_text(query)
        if not q or limit <= 0:
            return []

        norm_kinds = self._normalize_kinds_filter(kinds)
        if norm_kinds is not None and not norm_kinds:
            return []

        kind_clause = ""
        kind_params: list[Any] = []
        if norm_kinds is not None:
            placeholders = ",".join("?" for _ in norm_kinds)
            kind_clause = f" AND kind IN ({placeholders})"
            kind_params = list(norm_kinds)

        candidate_scores: dict[int, float] = {}
        fetch_cap = max(limit * 6, 30)

        # 1. Fast name / norm_name exact & substring matches (handles short 1-2 char queries too)
        q_norm = _normalize_ocr_text(q)
        like_q = f"%{_escape_like(q)}%"
        name_rows = self._conn.execute(
            f"SELECT rowid, name, norm_name FROM records "
            f"WHERE (name LIKE ? ESCAPE '\\' OR norm_name LIKE ? ESCAPE '\\'){kind_clause} "
            f"LIMIT ?",
            [like_q, f"%{_escape_like(q_norm or q)}%", *kind_params, fetch_cap],
        ).fetchall()
        for row in name_rows:
            rid = int(row["rowid"])
            rname = str(row["name"])
            rnorm = str(row["norm_name"])
            if rname == q:
                score = 100.0
            elif q_norm and rnorm == q_norm:
                score = 95.0
            elif rname.startswith(q):
                score = 85.0
            else:
                score = 70.0
            candidate_scores[rid] = max(candidate_scores.get(rid, 0.0), score)

        # 2. FTS5 search (trigram requires >= 3 chars for MATCH)
        q_stripped = q.replace(" ", "")
        if self.fts_mode != "none" and (self.fts_mode != "trigram" or len(q_stripped) >= 3):
            fts_kind_clause = ""
            fts_params: list[Any] = []
            if norm_kinds is not None:
                placeholders = ",".join("?" for _ in norm_kinds)
                fts_kind_clause = f" AND kind IN ({placeholders})"
                fts_params = list(norm_kinds)

            fts_phrase = '"' + q.replace('"', '""') + '"'
            try:
                fts_rows = self._conn.execute(
                    f"SELECT rowid, bm25(records_fts) AS rank FROM records_fts "
                    f"WHERE records_fts MATCH ?{fts_kind_clause} "
                    f"ORDER BY rank LIMIT ?",
                    [fts_phrase, *fts_params, fetch_cap],
                ).fetchall()
                for idx, row in enumerate(fts_rows):
                    rid = int(row["rowid"])
                    fts_score = 50.0 - min(idx, 40) * 0.5
                    candidate_scores[rid] = max(candidate_scores.get(rid, 0.0), fts_score)
            except sqlite3.OperationalError:
                pass

        # 3. LIKE fallback across keywords & text when candidates are insufficient
        if len(candidate_scores) < limit:
            like_rows = self._conn.execute(
                f"SELECT rowid, keywords_text FROM records "
                f"WHERE (keywords_text LIKE ? ESCAPE '\\' OR text LIKE ? ESCAPE '\\'){kind_clause} "
                f"LIMIT ?",
                [like_q, like_q, *kind_params, fetch_cap],
            ).fetchall()
            for row in like_rows:
                rid = int(row["rowid"])
                kw_match = q in str(row["keywords_text"])
                score = 40.0 if kw_match else 25.0
                candidate_scores[rid] = max(candidate_scores.get(rid, 0.0), score)

        ranked_ids = [
            rid for rid, _ in sorted(candidate_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        ]
        records_map = self._fetch_by_rowids(ranked_ids)
        return [records_map[rid] for rid in ranked_ids if rid in records_map]

    def get(self, kind: str, name: str) -> dict[str, Any] | None:
        """按分类与精确名称（或 ID / 规范化名称）获取单条记录。"""
        clean_name = _clean_text(name)
        if not clean_name:
            return None
        norm_kind = _normalize_kind(kind)

        row = self._conn.execute(
            "SELECT kind, id, name, text, keywords_json FROM records WHERE kind = ? AND name = ? LIMIT 1",
            (norm_kind, clean_name),
        ).fetchone()
        if row is not None:
            return _row_to_record(row)

        row = self._conn.execute(
            "SELECT kind, id, name, text, keywords_json FROM records WHERE kind = ? AND id = ? LIMIT 1",
            (norm_kind, clean_name),
        ).fetchone()
        if row is not None:
            return _row_to_record(row)

        norm_target = _normalize_ocr_text(clean_name)
        if not norm_target:
            return None
        row = self._conn.execute(
            "SELECT kind, id, name, text, keywords_json FROM records "
            "WHERE kind = ? AND norm_name = ? ORDER BY LENGTH(name) ASC LIMIT 1",
            (norm_kind, norm_target),
        ).fetchone()
        return _row_to_record(row) if row is not None else None

    def get_stats(self, kind: str, item_id: str) -> dict[str, Any] | None:
        """按分类与数字 ID 获取结构化战斗数值（若构建时已合并）。"""
        clean_id = _clean_text(item_id)
        if not clean_id:
            return None
        norm_kind = _normalize_kind(kind)
        try:
            row = self._conn.execute(
                "SELECT stats_json FROM combat_stats WHERE kind = ? AND id = ? LIMIT 1",
                (norm_kind, clean_id),
            ).fetchone()
        except sqlite3.Error:
            return None
        if row is None:
            return None
        try:
            parsed = json.loads(row["stats_json"])
        except ValueError:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _load_event_cache(self) -> list[tuple[int, str, str, str]]:
        if self._event_cache is None:
            rows = self._conn.execute(
                "SELECT rowid, name, norm_name, text FROM records WHERE kind = 'abnormality_event'"
            ).fetchall()
            self._event_cache = [
                (
                    int(r["rowid"]),
                    str(r["name"]),
                    str(r["norm_name"]),
                    _normalize_ocr_text(str(r["text"])[:240]),
                )
                for r in rows
            ]
        return self._event_cache

    def lookup_event(self, title_or_text: str) -> dict[str, Any] | None:
        """对含 OCR 噪声的事件标题或正文进行模糊匹配，返回最佳事件记录。"""
        cleaned = _clean_text(title_or_text)
        if not cleaned:
            return None

        first_line = cleaned.split("\n", 1)[0].strip()
        q_full = _normalize_ocr_text(cleaned)
        q_line = _normalize_ocr_text(first_line) or q_full
        if not q_full:
            return None

        # Fast exact normalized title lookup
        for probe in (q_line, q_full):
            row = self._conn.execute(
                "SELECT kind, id, name, text, keywords_json FROM records "
                "WHERE kind = 'abnormality_event' AND norm_name = ? LIMIT 1",
                (probe,),
            ).fetchone()
            if row is not None:
                return _row_to_record(row)

        best_rowid: int | None = None
        best_score = 0.0

        for rowid, _raw_name, ev_norm, ev_text_norm in self._load_event_cache():
            if not ev_norm:
                continue
            seq_line = SequenceMatcher(None, q_line, ev_norm).ratio()
            seq_full = SequenceMatcher(None, q_full, ev_norm).ratio() if q_full != q_line else seq_line
            bg_line = _bigram_jaccard(q_line, ev_norm)
            score = 0.55 * max(seq_line, seq_full) + 0.45 * bg_line

            if len(ev_norm) >= 3 and (ev_norm in q_line or q_line in ev_norm):
                shorter = min(len(ev_norm), len(q_line))
                longer = max(len(ev_norm), len(q_line))
                contain_score = 0.72 + 0.28 * (shorter / longer)
                score = max(score, contain_score)

            if score < 0.45 and len(q_line) >= 4 and ev_text_norm:
                if q_line in ev_text_norm:
                    score = max(score, 0.70)
                else:
                    body_slice = ev_text_norm[: max(len(q_line) * 2, 80)]
                    body_sim = _bigram_jaccard(q_line, body_slice)
                    score = max(score, 0.80 * body_sim)

            if score > best_score:
                best_score = score
                best_rowid = rowid

        if best_rowid is None or best_score < 0.45:
            return None

        records_map = self._fetch_by_rowids([best_rowid])
        return records_map.get(best_rowid)
