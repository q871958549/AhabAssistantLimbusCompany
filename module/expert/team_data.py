"""Structured Limbus Company combat stats sync, 560-bit loadout codec, and team audit."""

from __future__ import annotations

import base64
import contextlib
import fcntl
import gzip
import json
import logging
import os
import shutil
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

log = logging.getLogger(__name__)

DEFAULT_COMMUNITY_STATS_DIR = Path.home() / ".local" / "share" / "aalc" / "community_stats"
DEFAULT_ROSTER_PATH = Path.home() / ".local" / "share" / "aalc" / "account_roster.json"
ROSTER_KNOWN_KEYS: tuple[str, ...] = ("owned_identities", "owned_egos", "teams", "identity_notes")
ROSTER_BACKUP_KEEP = 10
COMMUNITY_DATA_BASE_URL = "https://limbus-assets.eldritchtools.com/data"

SINNER_NAMES_ZH: tuple[str, ...] = (
    "李箱",
    "浮士德",
    "堂吉诃德",
    "良秀",
    "默尔索",
    "鸿璐",
    "希斯克利夫",
    "以实玛利",
    "罗佳",
    "辛克莱",
    "奥提斯",
    "格里高尔",
)

SIN_ZH: dict[str, str] = {
    "wrath": "暴怒",
    "lust": "色欲",
    "sloth": "怠惰",
    "gluttony": "暴食",
    "gloom": "忧郁",
    "pride": "傲慢",
    "envy": "嫉妒",
}

DMG_ZH: dict[str, str] = {
    "slash": "斩击",
    "pierce": "突刺",
    "blunt": "打击",
    "guard": "防御",
    "evade": "闪避",
    "counter": "反击",
}

KEYWORD_ZH: dict[str, str] = {
    "Burn": "烧伤",
    "Bleed": "流血",
    "Tremor": "震颤",
    "Rupture": "破裂",
    "Sinking": "沉沦",
    "Poise": "呼吸",
    "Charge": "充能",
}


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_json(path: Path, payload: Any) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    _atomic_write_bytes(path, encoded)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _id_to_string(prefix: int, sinner_id: int, local_id: int) -> str:
    return f"{prefix}{sinner_id:02d}{local_id:02d}"


def _strip_local_id(full_id: str | int) -> int:
    text = str(full_id).strip()
    if len(text) < 4 or not text[3:].isdigit():
        raise ValueError(f"非法 ID 格式: {full_id}")
    return int(text[3:])


def parse_team_code(team_code: str) -> dict[str, Any] | None:
    """Decode an official 560-bit Limbus Company loadout code."""
    cleaned = "".join(str(team_code or "").split())
    if not cleaned:
        return None
    try:
        outer_bytes = base64.b64decode(cleaned, validate=True)
        inner_b64 = gzip.decompress(outer_bytes).decode("ascii").strip()
        core_bytes = base64.b64decode(inner_b64, validate=True)
    except Exception:
        return None

    bits = "".join(f"{byte:08b}" for byte in core_bytes)
    if len(bits) != 560:
        return None

    cursor = bits[1:]
    order_pos: list[int | None] = [None] * 12
    identities: list[str] = []
    egos: list[list[str | None]] = []

    for i in range(12):
        sinner_id = i + 1
        ident_local = int(cursor[0:7], 2)
        identities.append(_id_to_string(1, sinner_id, ident_local))
        order_idx = int(cursor[7:11], 2)
        if 1 <= order_idx <= 12:
            order_pos[order_idx - 1] = sinner_id
        sinner_egos: list[str | None] = []
        for j in range(11, 46, 7):
            ego_local = int(cursor[j : j + 7], 2)
            sinner_egos.append(_id_to_string(2, sinner_id, ego_local) if ego_local != 0 else None)
        egos.append(sinner_egos)
        cursor = cursor[46:]

    return {
        "deployment_order": [s for s in order_pos if s is not None],
        "identities": identities,
        "egos": egos,
    }


def construct_team_code(
    identity_ids: Sequence[str | None],
    ego_ids: Sequence[Sequence[str | None]] | None = None,
    deployment_order: Sequence[int] | None = None,
) -> str:
    """Encode 12 sinner identities, E.G.O slots, and deployment order into a Limbus team code."""
    deployment = [0] * 12
    for rank, sinner_id in enumerate(deployment_order or (), start=1):
        if 1 <= int(sinner_id) <= 12:
            deployment[int(sinner_id) - 1] = rank

    bits = ["0"]
    for i in range(12):
        ident_raw = identity_ids[i] if i < len(identity_ids) else None
        ident_local = _strip_local_id(ident_raw) if ident_raw else 1
        bits.append(f"{ident_local:07b}")
        bits.append(f"{deployment[i]:04b}")
        sinner_egos = ego_ids[i] if ego_ids is not None and i < len(ego_ids) else ()
        for j in range(5):
            ego_raw = sinner_egos[j] if j < len(sinner_egos) else None
            if ego_raw:
                bits.append(f"{_strip_local_id(ego_raw):07b}")
            elif j == 0:
                bits.append(f"{1:07b}")
            else:
                bits.append(f"{0:07b}")

    bit_str = "".join(bits).ljust(560, "0")
    core_bytes = bytes(int(bit_str[idx : idx + 8], 2) for idx in range(0, 560, 8))
    inner_b64 = base64.b64encode(core_bytes).decode("ascii").encode("utf-8")
    gz_bytes = bytearray(gzip.compress(inner_b64, compresslevel=9, mtime=0))
    if len(gz_bytes) >= 10:
        gz_bytes[8] = 0x00
        gz_bytes[9] = 0x0A
    return base64.b64encode(bytes(gz_bytes)).decode("ascii")


def _fetch_bytes(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "AALC-KB/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def sync_community_stats(
    out_dir: Path | str = DEFAULT_COMMUNITY_STATS_DIR,
    *,
    with_details: bool = True,
    force: bool = False,
    timeout: float = 20.0,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Download public structured identity/E.G.O combat stats JSON files."""
    target_dir = Path(out_dir).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)

    summary_payloads: dict[str, dict[str, Any]] = {}
    for name in ("identities", "egos"):
        dest = target_dir / f"{name}.json"
        if force or not dest.is_file():
            raw = _fetch_bytes(f"{COMMUNITY_DATA_BASE_URL}/{name}.json", timeout)
            parsed = json.loads(raw.decode("utf-8"))
            _atomic_write_bytes(dest, raw)
            summary_payloads[name] = parsed if isinstance(parsed, dict) else {}
        else:
            loaded = _read_json(dest)
            summary_payloads[name] = loaded if isinstance(loaded, dict) else {}

    identities_map = summary_payloads.get("identities", {})
    egos_map = summary_payloads.get("egos", {})
    detail_ok = 0
    detail_failed: list[str] = []

    if with_details and identities_map:
        details_dir = target_dir / "identities"
        details_dir.mkdir(parents=True, exist_ok=True)
        pending_ids: list[str] = []
        for ident_id in sorted(identities_map):
            dest = details_dir / f"{ident_id}.json"
            if not force and dest.is_file():
                detail_ok += 1
            else:
                pending_ids.append(str(ident_id))

        def _download_detail(ident_id: str) -> tuple[str, bool]:
            try:
                raw = _fetch_bytes(f"{COMMUNITY_DATA_BASE_URL}/identities/{ident_id}.json", timeout)
                json.loads(raw.decode("utf-8"))
                _atomic_write_bytes(details_dir / f"{ident_id}.json", raw)
                return ident_id, True
            except Exception:
                return ident_id, False

        if pending_ids:
            with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
                futures = [pool.submit(_download_detail, iid) for iid in pending_ids]
                for fut in as_completed(futures):
                    iid, ok = fut.result()
                    if ok:
                        detail_ok += 1
                    else:
                        detail_failed.append(iid)

    return {
        "identities": len(identities_map),
        "egos": len(egos_map),
        "detail_ok": detail_ok,
        "detail_failed": sorted(detail_failed),
        "out_dir": str(target_dir),
    }


def _compile_uptie_skill(detail_skill: dict[str, Any] | None, uptie: int = 4) -> dict[str, Any]:
    if not isinstance(detail_skill, dict):
        return {}
    tiers = detail_skill.get("data")
    if not isinstance(tiers, list):
        return {}
    compiled: dict[str, Any] = {}
    sortable = [t for t in tiers if isinstance(t, dict) and int(t.get("uptie", 1) or 1) <= uptie]
    sortable.sort(key=lambda t: int(t.get("uptie", 1) or 1))
    for tier in sortable:
        compiled.update(tier)
    return compiled


def _extract_passive_conditions(detail: dict[str, Any] | None, key: str, uptie: int = 4) -> list[dict[str, Any]]:
    if not isinstance(detail, dict):
        return []
    groups = detail.get(key)
    passive_data = detail.get("passiveData")
    if not isinstance(groups, list) or not isinstance(passive_data, dict):
        return []

    eligible = [g for g in groups if isinstance(g, dict) and int(g.get("uptie", 1) or 1) <= uptie]
    if not eligible:
        return []
    eligible.sort(key=lambda g: int(g.get("uptie", 1) or 1))
    pids = eligible[-1].get("passives") or []

    # Fallback condition lookup by passive name mirrors eldritchtools skills.js.
    cond_by_name: dict[str, Any] = {}
    for pv in passive_data.values():
        if isinstance(pv, dict) and pv.get("name") and isinstance(pv.get("condition"), dict):
            cond_by_name.setdefault(str(pv["name"]), pv["condition"])

    out: list[dict[str, Any]] = []
    for pid in pids:
        entry = passive_data.get(str(pid))
        if not isinstance(entry, dict):
            continue
        cond = entry.get("condition")
        if not isinstance(cond, dict) and entry.get("name"):
            cond = cond_by_name.get(str(entry["name"]))
        req_list: list[dict[str, Any]] = []
        cond_type = None
        if isinstance(cond, dict):
            cond_type = cond.get("type")
            for req in cond.get("requirement") or ():
                if isinstance(req, dict) and req.get("type"):
                    req_list.append({"sin": str(req["type"]), "value": int(req.get("value", 0) or 0)})
        out.append(
            {
                "id": str(pid),
                "name": str(entry.get("name") or ""),
                "condition_type": cond_type,
                "requirement": req_list,
            }
        )
    return out


def summarize_identity_stats(
    identity_id: str,
    meta: dict[str, Any],
    detail: dict[str, Any] | None = None,
    *, uptie: int = 4,
) -> dict[str, Any]:
    """Compile structured combat stats for one identity from summary + detail JSON."""
    speed_list = meta.get("speedList") or []
    speed_u4 = list(speed_list[-1]) if isinstance(speed_list, list) and speed_list else []
    speed = list(speed_list[min(uptie, len(speed_list))-1]) if speed_u4 else []
    hp = meta.get("hp") if isinstance(meta.get("hp"), dict) else {}
    resists = meta.get("resists") if isinstance(meta.get("resists"), dict) else {}

    sin_deck: dict[str, int] = {}
    dmg_deck: dict[str, int] = {}
    skills_detail = detail.get("skills") if isinstance(detail, dict) and isinstance(detail.get("skills"), dict) else {}

    skills_out: list[dict[str, Any]] = []
    for entry in meta.get("skillTypes") or ():
        if not isinstance(entry, dict):
            continue
        sid = str(entry.get("id") or "")
        num = int(entry.get("num", 0) or 0)
        stype = entry.get("type") if isinstance(entry.get("type"), dict) else {}
        compiled = _compile_uptie_skill(skills_detail.get(sid), uptie)
        affinity = str(compiled.get("affinity") or stype.get("affinity") or "")
        atk_type = str(compiled.get("atkType") or stype.get("type") or "")
        tier = int(stype.get("tier", 0) or 0)
        base_power = compiled.get("baseValue")
        coin_power = compiled.get("coinValue")
        coins_raw = compiled.get("coins")
        coin_count = len(coins_raw) if isinstance(coins_raw, list) else None
        atk_weight = compiled.get("atkWeight")
        offense_level = compiled.get("levelCorrection")

        if num > 0 and affinity:
            sin_deck[affinity] = sin_deck.get(affinity, 0) + num
        if num > 0 and atk_type:
            dmg_deck[atk_type] = dmg_deck.get(atk_type, 0) + num

        skills_out.append(
            {
                "id": sid,
                "num": num,
                "tier": tier,
                "affinity": affinity,
                "type": atk_type,
                "base_power": base_power,
                "coin_power": coin_power,
                "coins": coin_count,
                "atk_weight": atk_weight,
                "offense_level": offense_level,
            }
        )

    defense_out: dict[str, Any] | None = None
    def_entries = meta.get("defenseSkillTypes") or []
    if isinstance(def_entries, list) and def_entries and isinstance(def_entries[0], dict):
        d0 = def_entries[0]
        did = str(d0.get("id") or "")
        dtype = d0.get("type") if isinstance(d0.get("type"), dict) else {}
        d_compiled = _compile_uptie_skill(skills_detail.get(did), uptie)
        d_coins = d_compiled.get("coins")
        defense_out = {
            "id": did,
            "affinity": str(d_compiled.get("affinity") or dtype.get("affinity") or ""),
            "type": str(d_compiled.get("defType") or dtype.get("type") or ""),
            "clashable": bool(dtype.get("clashable", False)),
            "base_power": d_compiled.get("baseValue"),
            "coin_power": d_compiled.get("coinValue"),
            "coins": len(d_coins) if isinstance(d_coins, list) else None,
        }

    return {
        "kind": "identity",
        "id": str(identity_id),
        "sinner_id": meta.get("sinnerId"),
        "name_en": meta.get("name"),
        "rank": meta.get("rank"),
        "season": meta.get("season"),
        "hp_base": hp.get("base"),
        "hp_per_level": hp.get("level"),
        "def_correction": meta.get("defCorrection"),
        "stagger_thresholds": list(meta.get("breakSection") or []),
        "speed_uptie4": speed_u4,
        "speed": speed,
        "resists": {k: resists.get(k) for k in ("slash", "pierce", "blunt") if k in resists},
        "keywords": list(meta.get("skillKeywordList") or []),
        "tags": list(meta.get("tags") or []),
        "mech_tags": list(meta.get("mechTags") or []),
        "sin_deck": sin_deck,
        "dmg_deck": dmg_deck,
        "skills": skills_out,
        "defense": defense_out,
        "combat_passive_conditions": _extract_passive_conditions(detail, "combatPassives", uptie),
        "support_passive_conditions": _extract_passive_conditions(detail, "supportPassives", uptie),
    }


def _format_sin_map(counts: dict[str, int]) -> str:
    return " ".join(f"{SIN_ZH.get(k, k)}×{v}" for k, v in counts.items() if v)


def _format_cond(conds: Sequence[dict[str, Any]], prefix: str) -> str:
    parts: list[str] = []
    for cond in conds:
        reqs = cond.get("requirement") or []
        if not reqs:
            continue
        mode = "共鸣" if cond.get("condition_type") == "res" else "持有"
        req_str = "+".join(f"{SIN_ZH.get(r['sin'], r['sin'])}{r['value']}" for r in reqs)
        parts.append(f"{mode}{req_str}")
    return f"{prefix}: {' / '.join(parts)}" if parts else ""


def format_identity_stats_text(stats: dict[str, Any]) -> str:
    """Format compiled identity combat stats into compact Chinese KB text."""
    lines: list[str] = []
    rank = stats.get("rank")
    speed = stats.get("speed_uptie4") or []
    hp_base = stats.get("hp_base")
    hp_lvl = stats.get("hp_per_level")
    def_corr = stats.get("def_correction")
    res = stats.get("resists") or {}

    head_bits: list[str] = []
    if rank:
        head_bits.append(f"{rank}星")
    if len(speed) == 2:
        head_bits.append(f"速度{speed[0]}-{speed[1]}")
    if hp_base is not None:
        hp_str = f"体力{hp_base}+{hp_lvl}/级" if hp_lvl is not None else f"体力{hp_base}"
        head_bits.append(hp_str)
    if def_corr is not None:
        head_bits.append(f"防御修正{def_corr:+d}" if isinstance(def_corr, int) else f"防御修正{def_corr}")
    if res:
        res_str = " ".join(f"{DMG_ZH.get(k, k)}{v}x" for k, v in res.items())
        head_bits.append(f"抗性[{res_str}]")
    if head_bits:
        lines.append("数值面板: " + " | ".join(head_bits))

    kw_zh = [KEYWORD_ZH.get(k, k) for k in stats.get("keywords") or ()]
    if kw_zh or stats.get("tags"):
        tag_bits = [*kw_zh, *(stats.get("tags") or ())]
        lines.append("体系标签: " + "、".join(tag_bits))

    sin_text = _format_sin_map(stats.get("sin_deck") or {})
    dmg_text = " ".join(f"{DMG_ZH.get(k, k)}×{v}" for k, v in (stats.get("dmg_deck") or {}).items() if v)
    if sin_text or dmg_text:
        lines.append("牌组分布: " + " | ".join(p for p in [f"罪孽[{sin_text}]" if sin_text else "", f"物理[{dmg_text}]" if dmg_text else ""] if p))

    skill_bits: list[str] = []
    for sk in stats.get("skills") or ():
        tier = sk.get("tier")
        label = f"S{tier}" if tier else sk.get("id", "S?")
        if sk.get("num"):
            label += f"×{sk['num']}"
        sin_name = SIN_ZH.get(sk.get("affinity", ""), sk.get("affinity", ""))
        dmg_name = DMG_ZH.get(sk.get("type", ""), sk.get("type", ""))
        bp, cp, cc = sk.get("base_power"), sk.get("coin_power"), sk.get("coins")
        roll = f" {bp}{cp:+d}×{cc}" if isinstance(bp, int) and isinstance(cp, int) and isinstance(cc, int) else ""
        wt = f" 权重{sk['atk_weight']}" if isinstance(sk.get("atk_weight"), int) and sk["atk_weight"] > 1 else ""
        skill_bits.append(f"{label}({sin_name}{dmg_name}{roll}{wt})")
    if skill_bits:
        lines.append("技能数值: " + " | ".join(skill_bits))

    defense = stats.get("defense")
    if isinstance(defense, dict) and (defense.get("type") or defense.get("affinity")):
        d_sin = SIN_ZH.get(defense.get("affinity", ""), defense.get("affinity", ""))
        d_type = DMG_ZH.get(defense.get("type", ""), defense.get("type", ""))
        clash = "可拼点" if defense.get("clashable") else ""
        lines.append(f"守备: {d_sin}{d_type}{clash}")

    cond_parts = [
        _format_cond(stats.get("combat_passive_conditions") or (), "战斗被动条件"),
        _format_cond(stats.get("support_passive_conditions") or (), "支援被动条件"),
    ]
    cond_line = " | ".join(p for p in cond_parts if p)
    if cond_line:
        lines.append(cond_line)

    return "\n".join(lines)


def summarize_ego_stats(ego_id: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Compile structured combat stats for one E.G.O from egos.json."""
    awk = meta.get("awakeningType") if isinstance(meta.get("awakeningType"), dict) else {}
    cost = meta.get("cost") if isinstance(meta.get("cost"), dict) else {}
    resists = meta.get("resists") if isinstance(meta.get("resists"), dict) else {}
    return {
        "kind": "ego",
        "id": str(ego_id),
        "sinner_id": meta.get("sinnerId"),
        "name_en": meta.get("name"),
        "rank": meta.get("rank"),
        "season": meta.get("season"),
        "affinity": awk.get("affinity"),
        "type": awk.get("type"),
        "cost": {k: int(v) for k, v in cost.items() if v},
        "resists": {k: resists.get(k) for k in resists},
        "statuses": list(meta.get("statuses") or []),
    }


def format_ego_stats_text(stats: dict[str, Any]) -> str:
    """Format compiled E.G.O stats into compact Chinese KB text."""
    lines: list[str] = []
    rank = stats.get("rank") or ""
    sin_name = SIN_ZH.get(str(stats.get("affinity") or ""), str(stats.get("affinity") or ""))
    dmg_name = DMG_ZH.get(str(stats.get("type") or ""), str(stats.get("type") or ""))
    cost_str = _format_sin_map(stats.get("cost") or {})
    head = " | ".join(p for p in [rank, f"{sin_name}{dmg_name}" if (sin_name or dmg_name) else "", f"消耗[{cost_str}]" if cost_str else ""] if p)
    if head:
        lines.append("E.G.O数值: " + head)
    resists = stats.get("resists") or {}
    if resists:
        res_str = " ".join(f"{SIN_ZH.get(k, k)}{v}x" for k, v in resists.items())
        lines.append(f"罪孽抗性: {res_str}")
    return "\n".join(lines)


def load_community_stats(stats_dir: Path | str = DEFAULT_COMMUNITY_STATS_DIR, *, tiers: dict[str, int] | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and compile identity and E.G.O combat stats from a local stats directory."""
    root = Path(stats_dir).expanduser()
    ident_raw = _read_json(root / "identities.json")
    ego_raw = _read_json(root / "egos.json")

    identities: dict[str, dict[str, Any]] = {}
    if isinstance(ident_raw, dict):
        details_dir = root / "identities"
        for iid, meta in ident_raw.items():
            if not isinstance(meta, dict):
                continue
            detail = _read_json(details_dir / f"{iid}.json") if details_dir.is_dir() else None
            identities[str(iid)] = summarize_identity_stats(
                str(iid), meta, detail if isinstance(detail, dict) else None, uptie=(tiers or {}).get(str(iid), 4)
            )

    egos: dict[str, dict[str, Any]] = {}
    if isinstance(ego_raw, dict):
        for eid, meta in ego_raw.items():
            if isinstance(meta, dict):
                egos[str(eid)] = summarize_ego_stats(str(eid), meta)

    return identities, egos


@contextlib.contextmanager
def _roster_lock(path: Path) -> Iterator[None]:
    """Acquire an exclusive advisory lock guarding roster read-modify-write cycles."""
    lock_path = path.with_name(f"{path.name}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _backup_roster(path: Path, keep: int = ROSTER_BACKUP_KEEP) -> None:
    """Copy an existing roster file into a rotating backup directory before overwrite."""
    if not path.is_file() or keep <= 0:
        return
    backup_dir = path.parent / "roster_backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest = backup_dir / f"{path.stem}.{stamp}.json"
    suffix = 1
    while dest.exists():
        dest = backup_dir / f"{path.stem}.{stamp}-{suffix}.json"
        suffix += 1
    shutil.copy2(path, dest)
    existing = sorted(backup_dir.glob(f"{path.stem}.*.json"), key=lambda p: p.name)
    for stale in existing[:-keep]:
        stale.unlink(missing_ok=True)


def load_roster(path: Path | str = DEFAULT_ROSTER_PATH) -> dict[str, Any]:
    """Load the user's owned identity/E.G.O roster, team loadouts, notes, and unknown keys."""
    resolved = Path(path).expanduser()
    data = _read_json(resolved)
    if not isinstance(data, dict):
        data = {}
    result: dict[str, Any] = {k: v for k, v in data.items() if k not in ROSTER_KNOWN_KEYS}
    raw_notes = data.get("identity_notes")
    notes = (
        {str(k): dict(v) for k, v in raw_notes.items() if isinstance(v, dict)}
        if isinstance(raw_notes, dict)
        else {}
    )
    result["owned_identities"] = sorted({str(x) for x in data.get("owned_identities") or ()})
    result["owned_egos"] = sorted({str(x) for x in data.get("owned_egos") or ()})
    result["teams"] = dict(data.get("teams") or {})
    result["identity_notes"] = notes
    return result


def save_roster(
    roster: dict[str, Any],
    path: Path | str = DEFAULT_ROSTER_PATH,
    *,
    keep_backups: int = ROSTER_BACKUP_KEEP,
) -> None:
    """Persist the user's roster atomically outside the git repository with key-loss guard and backup."""
    resolved = Path(path).expanduser()
    merged: dict[str, Any] = dict(roster)
    existing = _read_json(resolved)
    if isinstance(existing, dict):
        dropped = [k for k in existing if k not in merged]
        if dropped:
            for key in dropped:
                merged[key] = existing[key]
            log.warning("roster save preserved dropped keys: %s", sorted(dropped))
    if keep_backups > 0:
        _backup_roster(resolved, keep=keep_backups)
    _atomic_write_json(resolved, merged)


def get_identity_notes(roster_path: Path | str = DEFAULT_ROSTER_PATH) -> dict[str, dict[str, Any]]:
    """Return per-identity metadata notes (level, uptie, source, note) from the roster."""
    return dict(load_roster(roster_path).get("identity_notes") or {})


def set_identity_notes(
    updates: dict[str, dict[str, Any]],
    *,
    roster_path: Path | str = DEFAULT_ROSTER_PATH,
    verified_at: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Shallow-merge per-identity notes under the roster lock while preserving existing fields."""
    resolved = Path(roster_path).expanduser()
    with _roster_lock(resolved):
        roster = load_roster(resolved)
        notes = dict(roster.get("identity_notes") or {})
        for iid, fields in updates.items():
            key = str(iid).strip()
            if not key or not isinstance(fields, dict):
                continue
            entry = dict(notes.get(key) or {})
            entry.update(fields)
            if verified_at is not None and "verified_at" not in fields:
                entry["verified_at"] = verified_at
            notes[key] = entry
        roster["identity_notes"] = notes
        save_roster(roster, resolved)
        return notes


def _resolve_kb_name(kb: Any, kind: str, item_id: str, fallback: str | None = None) -> str:
    if kb is not None:
        rec = kb.get(kind, str(item_id))
        if isinstance(rec, dict) and rec.get("name"):
            return str(rec["name"])
    return str(fallback or item_id)


def import_team_code_to_roster(
    team_name: str,
    code: str,
    *,
    roster_path: Path | str = DEFAULT_ROSTER_PATH,
    kb: Any = None,
    notes: str = "",
) -> dict[str, Any]:
    """Decode an official team code, save the team into the roster, and merge owned IDs."""
    decoded = parse_team_code(code)
    if decoded is None:
        raise ValueError("无法解码该编队码（请确认完整复制了游戏内的 Base64 编队码）")

    resolved = Path(roster_path).expanduser()
    names = [_resolve_kb_name(kb, "identity", iid) for iid in decoded["identities"]]
    with _roster_lock(resolved):
        roster = load_roster(resolved)
        owned_id_set = set(roster["owned_identities"])
        owned_ego_set = set(roster["owned_egos"])

        for iid in decoded["identities"]:
            if iid:
                owned_id_set.add(str(iid))
        for sinner_egos in decoded["egos"]:
            for eid in sinner_egos:
                if eid:
                    owned_ego_set.add(str(eid))

        roster["owned_identities"] = sorted(owned_id_set)
        roster["owned_egos"] = sorted(owned_ego_set)
        roster["teams"][str(team_name)] = {
            "team_code": "".join(str(code).split()),
            "deployment_order": decoded["deployment_order"],
            "identities": decoded["identities"],
            "identity_names": names,
            "egos": decoded["egos"],
            "notes": notes,
        }
        save_roster(roster, resolved)
        return roster["teams"][str(team_name)]


def add_owned_to_roster(
    identity_ids: Iterable[str],
    *,
    ego_ids: Iterable[str] = (),
    roster_path: Path | str = DEFAULT_ROSTER_PATH,
) -> dict[str, Any]:
    """Merge additional owned identity/E.G.O IDs into the account roster."""
    resolved = Path(roster_path).expanduser()
    with _roster_lock(resolved):
        roster = load_roster(resolved)
        owned_id_set = set(roster["owned_identities"])
        owned_ego_set = set(roster["owned_egos"])
        for iid in identity_ids:
            cleaned = str(iid).strip()
            if cleaned:
                owned_id_set.add(cleaned)
        for eid in ego_ids:
            cleaned = str(eid).strip()
            if cleaned:
                owned_ego_set.add(cleaned)
        roster["owned_identities"] = sorted(owned_id_set)
        roster["owned_egos"] = sorted(owned_ego_set)
        save_roster(roster, resolved)
        return roster


def analyze_team(
    identities: Sequence[str],
    *,
    deployment_order: Sequence[int] | None = None,
    egos: Sequence[Sequence[str | None]] | None = None,
    stats_dir: Path | str = DEFAULT_COMMUNITY_STATS_DIR,
    kb: Any = None,
    field_size: int = 6,
    roster_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run a deterministic Mirror Dungeon synergy, sin economy, and vulnerability audit."""
    from module.state_store import get_state_store

    roster = load_roster(roster_path or get_state_store().account_roster)
    notes = roster["identity_notes"]
    tiers = {k: n["uptie"] for k, n in notes.items() if type(n.get("uptie")) is int and 1 <= n["uptie"] <= 4}
    ego_notes = roster.get("ego_notes") or {}
    ident_stats_map, ego_stats_map = load_community_stats(stats_dir, tiers=tiers)

    local_ids = set(ident_stats_map)

    def training(iid: str, idx: int) -> dict[str, Any]:
        tier = tiers.get(iid)
        equipped = egos[idx] if egos and idx < len(egos) else []
        entry = notes.get(iid, {})
        level = entry.get("level")
        actual = ident_stats_map.get(iid, {})

        def adjusted(correction: Any) -> int | None:
            return level + correction if type(level) is int and type(correction) is int else None

        return {
            "level": level, "uptie": tier, "verified_at": entry.get("verified_at"),
            "defense_level": adjusted(actual.get("def_correction")),
            "offense_levels": {skill["id"]: adjusted(skill.get("offense_level")) for skill in actual.get("skills", [])
                               if tier and skill.get("id")} if iid in local_ids else {},
            "ego_upties": {str(e): ego_notes.get(str(e), {}).get("uptie") for e in equipped if e},
        }

    if kb is not None:
        for iid in identities:
            if iid and str(iid) not in ident_stats_map and hasattr(kb, "get_stats"):
                st = kb.get_stats("identity", str(iid))
                if isinstance(st, dict):
                    ident_stats_map[str(iid)] = st
        for sinner_egos in egos or ():
            for eid in sinner_egos:
                if eid and str(eid) not in ego_stats_map and hasattr(kb, "get_stats"):
                    st = kb.get_stats("ego", str(eid))
                    if isinstance(st, dict):
                        ego_stats_map[str(eid)] = st

    order = list(deployment_order) if deployment_order is not None else list(range(1, 13))
    frontline_sinners = [s for s in order[:field_size] if 1 <= s <= 12]
    bench_sinners = [s for s in order[field_size:] if 1 <= s <= 12]
    assigned_set = set(order)
    unassigned_sinners = [s for s in range(1, 13) if s not in assigned_set]

    sin_deck: dict[str, int] = {sin: 0 for sin in SIN_ZH}
    dmg_deck: dict[str, int] = {d: 0 for d in ("slash", "pierce", "blunt")}
    keyword_counts: dict[str, int] = {}
    weakness_counts: dict[str, int] = {"slash": 0, "pierce": 0, "blunt": 0}
    speeds_min: list[int] = []
    speeds_max: list[int] = []
    frontline_details: list[dict[str, Any]] = []
    ego_required_sins: dict[str, int] = {}

    for rank, sinner_id in enumerate(frontline_sinners, start=1):
        idx = sinner_id - 1
        iid = str(identities[idx]) if idx < len(identities) else ""
        st = ident_stats_map.get(iid, {})
        name = _resolve_kb_name(kb, "identity", iid, st.get("name_en"))
        for sin, cnt in (st.get("sin_deck") or {}).items():
            sin_deck[sin] = sin_deck.get(sin, 0) + int(cnt)
        for dmg, cnt in (st.get("dmg_deck") or {}).items():
            dmg_deck[dmg] = dmg_deck.get(dmg, 0) + int(cnt)
        for kw in st.get("keywords") or ():
            keyword_counts[kw] = keyword_counts.get(kw, 0) + 1
        for dmg, mult in (st.get("resists") or {}).items():
            if isinstance(mult, (int, float)) and float(mult) >= 2.0:
                weakness_counts[dmg] = weakness_counts.get(dmg, 0) + 1
        spd = (st.get("speed") or []) if iid in tiers and iid in local_ids else []
        if len(spd) == 2:
            speeds_min.append(int(spd[0]))
            speeds_max.append(int(spd[1]))

        if egos is not None and idx < len(egos):
            for eid in egos[idx]:
                if not eid:
                    continue
                est = ego_stats_map.get(str(eid), {})
                for sin, cost in (est.get("cost") or {}).items():
                    if cost:
                        ego_required_sins[sin] = max(ego_required_sins.get(sin, 0), int(cost))

        frontline_details.append(
            {
                "deploy_rank": rank,
                "sinner_id": sinner_id,
                "sinner": SINNER_NAMES_ZH[idx],
                "identity_id": iid,
                "name": name,
                "keywords": list(st.get("keywords") or ()),
                "speed_uptie4": st.get("speed_uptie4") or [],
                "speed": spd,
                **training(iid, idx),
            }
        )

    ego_sin_deficits = sorted(sin for sin, need in ego_required_sins.items() if need > 0 and sin_deck.get(sin, 0) == 0)

    unmet_support_passives: list[dict[str, Any]] = []
    bench_details: list[dict[str, Any]] = []
    for sinner_id in bench_sinners:
        idx = sinner_id - 1
        iid = str(identities[idx]) if idx < len(identities) else ""
        st = ident_stats_map.get(iid, {})
        name = _resolve_kb_name(kb, "identity", iid, st.get("name_en"))
        bench_details.append({"sinner_id": sinner_id, "sinner": SINNER_NAMES_ZH[idx], "identity_id": iid,
                              "name": name, **training(iid, idx)})
        for cond in st.get("support_passive_conditions") or ():
            missing = [r["sin"] for r in (cond.get("requirement") or ()) if sin_deck.get(r["sin"], 0) == 0]
            if missing:
                unmet_support_passives.append(
                    {
                        "sinner": SINNER_NAMES_ZH[idx],
                        "identity_id": iid,
                        "identity": name,
                        "passive": cond.get("name", ""),
                        "missing_sins": missing,
                    }
                )

    tier4_gift_ready = [kw for kw, cnt in sorted(keyword_counts.items()) if cnt >= 5]
    weakness_overlaps = {dmg: cnt for dmg, cnt in weakness_counts.items() if cnt >= 3}

    warnings: list[str] = []
    missing = [row["sinner"] for row in frontline_details + bench_details if not row["level"] or not row["uptie"]]
    if missing:
        warnings.append("练度缺失，技能仅供参考：" + "、".join(missing))
    if unassigned_sinners:
        missing_names = [SINNER_NAMES_ZH[s - 1] for s in unassigned_sinners]
        warnings.append(f"未满12人编制：空缺 {len(unassigned_sinners)} 个后备支援位（{'、'.join(missing_names)}）")
    if ego_sin_deficits:
        warnings.append("前排E.G.O存在零产出罪孽缺口: " + "、".join(SIN_ZH.get(s, s) for s in ego_sin_deficits))
    if weakness_overlaps:
        warnings.append(
            "前排物理弱点(2.0x)高度重叠: "
            + "、".join(f"{DMG_ZH.get(k, k)}({v}人)" for k, v in weakness_overlaps.items())
        )
    if not tier4_gift_ready and frontline_details:
        warnings.append("前排未满足任何单一体系5人四级饰品融合门槛")
    if unmet_support_passives:
        warnings.append(f"后备中有 {len(unmet_support_passives)} 条支援被动因前排零产出对应罪孽而无法触发")

    return {
        "field_size": field_size,
        "deployed_count": len(order),
        "frontline": frontline_details,
        "bench": bench_details,
        "unassigned_sinners": [SINNER_NAMES_ZH[s - 1] for s in unassigned_sinners],
        "sin_deck": sin_deck,
        "dmg_deck": dmg_deck,
        "keyword_counts": keyword_counts,
        "tier4_gift_ready": tier4_gift_ready,
        "ego_sin_deficits": ego_sin_deficits,
        "weakness_overlaps": weakness_overlaps,
        "unmet_support_passives": unmet_support_passives,
        "speed_range": [min(speeds_min), max(speeds_max)] if speeds_min and speeds_max else [],
        "warnings": warnings,
    }
