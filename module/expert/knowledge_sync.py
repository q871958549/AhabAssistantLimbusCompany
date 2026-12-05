"""从《边狱巴士》本地化资源 `LLC_zh-CN` 抽取并构建 Rust 知识库 `llc_knowledge.json`。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from module.update.llc_localize import LLC_LANG_NAME, find_limbus_game_dir

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB_OUTPUT = REPO_ROOT / "assets" / "knowledge" / "llc_knowledge.json"

_ARCHETYPE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("burn", ("[Combustion]", "烧伤", "灼伤")),
    ("bleed", ("[Laceration]", "流血")),
    ("tremor", ("[Vibration]", "震颤")),
    ("rupture", ("[Burst]", "破裂")),
    ("sinking", ("[Sinking]", "沉沦")),
    ("poise", ("[Breath]", "呼吸", "暴击")),
    ("charge", ("[Charge]", "充能")),
    ("slash", ("斩击技能", "斩击伤害", "Slash")),
    ("pierce", ("突刺技能", "突刺伤害", "Pierce")),
    ("blunt", ("打击技能", "打击伤害", "Blunt")),
)

_CURATED_RECIPES: tuple[dict[str, Any], ...] = (
    {
        "id": "recipe_lunar_memory",
        "result_name": "月之记忆",
        "result_tier": 4,
        "archetype": "universal",
        "ingredients": ["斩击记忆", "突刺记忆", "打击记忆"],
        "priority": 120,
        "min_floor": 4,
    },
    {
        "id": "recipe_clear_mirror",
        "result_name": "明镜止水",
        "result_tier": 4,
        "archetype": "poise",
        "ingredients": ["四叶草", "绿松石", "福荫"],
        "priority": 100,
        "min_floor": 1,
    },
    {
        "id": "recipe_bloody_mist",
        "result_name": "血雾",
        "result_tier": 4,
        "archetype": "bleed",
        "ingredients": ["沾血棉花", "铁丝网"],
        "priority": 100,
        "min_floor": 1,
    },
    {
        "id": "recipe_glimpse_of_flames",
        "result_name": "炎鳞",
        "result_tier": 4,
        "archetype": "burn",
        "ingredients": ["地狱蝶之梦", "灼热羽毛"],
        "priority": 98,
        "min_floor": 1,
    },
    {
        "id": "recipe_thrill",
        "result_name": "快感",
        "result_tier": 4,
        "archetype": "rupture",
        "ingredients": ["荆棘套索", "破损的护身符"],
        "priority": 96,
        "min_floor": 1,
    },
    {
        "id": "recipe_downpour",
        "result_name": "暴雨",
        "result_tier": 4,
        "archetype": "tremor",
        "ingredients": ["振荡手镯", "酸性粘液"],
        "priority": 95,
        "min_floor": 1,
    },
    {
        "id": "recipe_black_sheet_music",
        "result_name": "黑色乐谱",
        "result_tier": 4,
        "archetype": "sinking",
        "ingredients": ["残破的罗盘", "冰霜碎片"],
        "priority": 95,
        "min_floor": 1,
    },
)

_CURATED_PACK_RISK: tuple[dict[str, Any], ...] = (
    {
        "keyword": "abyss",
        "display_name": "深渊/人皮预言者",
        "base_danger": 28.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 8,
        "notes": "高层机制压制与高额惩罚，11-15层高危",
    },
    {
        "keyword": "bones",
        "display_name": "肉斩骨断/金笠",
        "base_danger": 30.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "反击与高威力拼点压力极大",
    },
    {
        "keyword": "evil",
        "display_name": "邪恶之定义/亚哈",
        "base_danger": 26.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "多目标与强制点名压力高",
    },
    {
        "keyword": "ending",
        "display_name": "终末/桑丘",
        "base_danger": 32.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 8,
        "notes": "高频不可破坏硬币与血线斩杀线极高",
    },
    {
        "keyword": "sweep",
        "display_name": "深夜清扫",
        "base_danger": 26.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "清道夫车轮战与高伤",
    },
    {
        "keyword": "time",
        "display_name": "时间杀人魔",
        "base_danger": 24.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 10,
        "notes": "时间偿付机制易拖回合",
    },
    {
        "keyword": "seismic",
        "display_name": "妖精/震动",
        "base_danger": 6.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 15,
        "notes": "15牢高层优选安全卡包",
    },
    {
        "keyword": "thunder",
        "display_name": "雷鸣/电羊",
        "base_danger": 8.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 15,
        "notes": "高层稳定性较佳",
    },
)


def _infer_archetype(text: str) -> tuple[str, list[str]]:
    tags: list[str] = []
    primary = "universal"
    for archetype, keywords in _ARCHETYPE_KEYWORDS:
        if any(kw in text for kw in keywords):
            tags.append(archetype)
            if primary == "universal":
                primary = archetype
    return primary, tags


def _infer_gift_stats(name: str, desc: str) -> tuple[int, float, float]:
    clash_bonus = 0.0
    damage_bonus = 0.0
    if any(k in desc for k in ("拼点威力", "最终威力", "硬币威力", "ParryingResultUp", "ResultUp")):
        clash_bonus = 1.0
    if any(k in desc for k in ("造成的伤害", "暴击伤害", "AttackUp")):
        damage_bonus = 1.0

    tier = 2
    if any(k in desc for k in ("合成概率固定为100%", "购买与强化费用固定为1")) or name in {
        "月之记忆",
        "明镜止水",
        "血雾",
        "炎鳞",
        "快感",
        "暴雨",
        "黑色乐谱",
        "富",
        "某种哲学",
    }:
        tier = 4
        if clash_bonus > 0:
            clash_bonus = 2.0
    elif clash_bonus > 0 and damage_bonus > 0:
        tier = 3
    return tier, clash_bonus, damage_bonus


def resolve_llc_dir(llc_dir: Path | None = None) -> Path:
    if llc_dir is not None:
        return Path(llc_dir)
    game_dir = find_limbus_game_dir()
    if game_dir is None:
        raise FileNotFoundError("未找到《边狱巴士》游戏目录，请通过 --llc-dir 手动指定 LLC_zh-CN 路径")
    resolved = game_dir / "LimbusCompany_Data" / "Lang" / LLC_LANG_NAME
    if not resolved.is_dir():
        raise FileNotFoundError(f"未找到本地化目录: {resolved}")
    return resolved


def build_knowledge_base(llc_dir: Path | None = None) -> dict[str, Any]:
    """解析 `LLC_zh-CN` 文本并生成供 Rust 核心使用的结构化知识库字典。"""
    source_dir = resolve_llc_dir(llc_dir)

    version_str = "unknown"
    version_file = source_dir / "Info" / "version.json"
    if version_file.is_file():
        try:
            ver_data = json.loads(version_file.read_text(encoding="utf-8"))
            version_str = str(ver_data.get("version") or "unknown")
        except (OSError, ValueError):
            pass

    gifts_by_id: dict[int, dict[str, Any]] = {}
    for gift_file in sorted(source_dir.glob("EGOgift_MirrorDungeon*.json")):
        try:
            payload = json.loads(gift_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for item in payload.get("dataList", []) if isinstance(payload, dict) else []:
            if not isinstance(item, dict):
                continue
            gift_id = item.get("id")
            name = str(item.get("name") or "").strip()
            if not isinstance(gift_id, int) or not name:
                continue
            desc = str(item.get("desc") or "")
            archetype, tags = _infer_archetype(desc)
            tier, clash_bonus, damage_bonus = _infer_gift_stats(name, desc)
            gifts_by_id[gift_id] = {
                "id": gift_id,
                "name": name,
                "tier": tier,
                "archetype": archetype,
                "tags": tags,
                "price": {1: 120, 2: 180, 3: 280, 4: 420}.get(tier, 180),
                "enhanceable": True,
                "clash_power_bonus": clash_bonus,
                "damage_bonus": damage_bonus,
                "summary": desc.splitlines()[0][:120] if desc else "",
            }

    gifts = sorted(gifts_by_id.values(), key=lambda g: g["id"])
    name_to_id = {g["name"]: g["id"] for g in gifts}
    recipes = []
    for rec in _CURATED_RECIPES:
        item = dict(rec)
        item["result_id"] = name_to_id.get(rec["result_name"])
        recipes.append(item)

    return {
        "version": version_str,
        "gifts": gifts,
        "recipes": recipes,
        "dangerous_packs": list(_CURATED_PACK_RISK),
    }


def sync_knowledge_to_file(output_path: Path = DEFAULT_KB_OUTPUT, llc_dir: Path | None = None) -> dict[str, Any]:
    """执行抽取并写入 JSON 知识库文件。"""
    kb = build_knowledge_base(llc_dir=llc_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(kb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return kb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="同步 LLC_zh-CN 文本生成 AALC Rust 专家知识库")
    parser.add_argument("--llc-dir", default=None, help="手动指定 LLC_zh-CN 目录")
    parser.add_argument("--output", default=str(DEFAULT_KB_OUTPUT), help="输出 JSON 路径")
    args = parser.parse_args(argv)

    kb = sync_knowledge_to_file(
        output_path=Path(args.output),
        llc_dir=Path(args.llc_dir) if args.llc_dir else None,
    )
    sys.stdout.write(
        f"知识库同步完成 (version={kb['version']}): "
        f"gifts={len(kb['gifts'])}, recipes={len(kb['recipes'])}, packs={len(kb['dangerous_packs'])} -> {args.output}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
