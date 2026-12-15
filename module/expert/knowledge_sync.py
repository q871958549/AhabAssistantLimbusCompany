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

# The locale lacks tiers. Match mirror IDs and names together because event
# gifts can share a title. Base prices never replace the in-game shop quote.
# https://blog.limbus.wiki/docs/mirror-dungeon-5/ego_gifts_list/
# https://www.limbuscompany.tools/ego-gifts
_MIRROR_GIFTS = {
    9003: ("尘归尘", 1, 148),
    9008: ("染血铁钉", 1, 147),
    9011: ("狐雨", 3, 252),
    9017: ("石版字符", 1, 165),
    9042: ("烟霾与铁丝网", 3, 261),
    9043: ("员工证", 2, 195),
    9048: ("锈蚀的美工刀", 3, 244),
    9049: ("荆棘之路", 1, 160),
    9050: ("红染棉花", 4, 382),
    9051: ("石冢", 2, 196),
    9057: ("夜视镜", 2, 184),
    9062: ("简历", 1, 155),
    9068: ("盛情款待", 3, 267),
    9069: ("护腕", 1, 161),
    9072: ("避雷针", 3, 247),
    9074: ("无头肖像", 1, 151),
    9075: ("充能式手套", 4, 394),
    9089: ("锈蚀的笼头", 1, 164),
    9090: ("血雾", 4, 418),
    9099: ("物理屏蔽力场", 3, 262),
    9100: ("第一类永动机", 4, 406),
    9106: ("被扣留的颂歌", 1, 149),
    9109: ("安息之地", 3, 255),
    9112: ("剧毒外皮", 1, 147),
    9132: ("不间断电源装置", 1, 156),
    9134: ("巡逻用手电筒", 2, 210),
    9138: ("虚饰的和平", 1, 148),
    9145: ("撕裂的弹带", 2, 190),
    9159: ("蜜拉卡", 2, 204),
    9160: ("撕裂的血囊", 3, 259),
    9161: ("虔诚", 3, 259),
    9162: ("失血性休克", 4, 405),
    9181: ("微型电线杆", 2, 205),
    9182: ("1B型八角螺栓", 2, 198),
    9183: ("绝缘子", 3, 254),
    9184: ("第五类永动机", 4, 410),
    9185: ("返利礼券", 2, 200),
    9200: ("决斗教材第三卷", 4, 407),
    9415: ("污秽", 2, 217),
    9705: ("锐利的针与线", 3, 271),
}
_CORE_TIERS = {"追忆": 3, "福袋": 4, "黑色乐谱": 4}


def _core_metadata(gift: dict[str, Any]) -> None:
    name = gift["name"].rstrip("+")
    # The two upgrade levels add 10000 and 20000 to the base ID.
    gift_id = gift["id"]
    if 0 <= gift_id < 30000 and (row := _MIRROR_GIFTS.get(gift_id % 10000)) and row[0] == name:
        gift.update(tier=row[1], price=row[2])
        if name == "物理屏蔽力场":
            gift.update(archetype="charge", tags=["charge"])
        if name in ("第一类永动机", "第五类永动机", "微型电线杆", "绝缘子"):
            gift["enhanceable"] = False
    if name in _CORE_TIERS:
        tier = _CORE_TIERS[name]
        gift.update(tier=tier, price={1: 120, 2: 180, 3: 280, 4: 420}[tier])


_CURATED_RECIPES: tuple[dict[str, Any], ...] = (
    {
        "id": "recipe_lunar_memory",
        "result_name": "月之记忆",
        "result_tier": 4,
        "archetype": "universal",
        "ingredients": ["切开的记忆", "洞穿的记忆", "粉碎的记忆"],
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
        "id": "recipe_reminiscence",
        "result_name": "追忆",
        "result_tier": 3,
        "archetype": "poise",
        "ingredients": ["追忆吊坠", "某日的记忆"],
        "priority": 101,
        "min_floor": 1,
    },
    {
        "id": "recipe_lucky_pouch",
        "result_name": "福袋",
        "result_tier": 4,
        "archetype": "poise",
        "ingredients": ["四叶草", "马蹄铁饰物", "追忆"],
        "priority": 99,
        "min_floor": 1,
    },
    {
        "id": "recipe_devotion",
        "result_name": "虔诚",
        "result_tier": 3,
        "archetype": "bleed",
        "ingredients": ["被扣留的颂歌", "蜜拉卡"],
        "priority": 101,
        "min_floor": 1,
    },
    {
        "id": "recipe_bloody_mist",
        "result_name": "血雾",
        "result_tier": 4,
        "archetype": "bleed",
        "ingredients": ["烟霾与铁丝网", "锈蚀的笼头", "虔诚"],
        "priority": 100,
        "min_floor": 1,
    },
    {
        "id": "recipe_t1_perpetual_motion",
        "result_name": "第一类永动机",
        "result_tier": 4,
        "archetype": "charge",
        "ingredients": ["护腕", "1B型八角螺栓", "物理屏蔽力场"],
        "priority": 100,
        "min_floor": 1,
    },
    {
        "id": "recipe_insulator",
        "result_name": "绝缘子",
        "result_tier": 3,
        "archetype": "charge",
        "ingredients": ["不间断电源装置", "微型电线杆"],
        "priority": 92,
        "min_floor": 1,
    },
    {
        "id": "recipe_t5_perpetual_motion",
        "result_name": "第五类永动机",
        "result_tier": 4,
        "archetype": "charge",
        "ingredients": ["简历", "避雷针", "绝缘子"],
        "priority": 91,
        "min_floor": 1,
    },
    {
        "id": "recipe_glimpse_of_flames",
        "result_name": "炎鳞",
        "result_tier": 4,
        "archetype": "burn",
        "ingredients": ["地狱蝶之梦", "炽热的羽毛"],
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
        "ingredients": ["震荡手环", "黏性淤浆"],
        "priority": 95,
        "min_floor": 1,
    },
    {
        "id": "recipe_black_sheet_music",
        "result_name": "黑色乐谱",
        "result_tier": 4,
        "archetype": "sinking",
        "ingredients": ["仲冬夜之噩梦", "无头肖像", "缠结的骨片"],
        "priority": 95,
        "min_floor": 1,
    },
)

_CURATED_PACK_RISK: tuple[dict[str, Any], ...] = (
    # --- High-danger / Lethal Unbreakable Packs (max_safe_floor 8-10) ---
    {
        "keyword": "ending/终焉/桑丘",
        "display_name": "终焉/桑丘",
        "base_danger": 32.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 8,
        "notes": "高频不可破坏硬币与血线斩杀线极高",
    },
    {
        "keyword": "witnessing/不思观望/观望/夫子/贾母",
        "display_name": "不思观望/观望",
        "base_danger": 32.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "Canto VIII 夫子/贾母机制复杂、高层伤害极高",
    },
    {
        "keyword": "four/家族/四大家族",
        "display_name": "四大家族/家族",
        "base_danger": 28.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "Canto VIII 多段不可破坏/车轮压制",
    },
    {
        "keyword": "abyss/unbound/repressed/haze/season/解放的/压抑的/盛火/摇曳/伏行/人皮",
        "display_name": "深渊/解放的暴怒/人皮预言者",
        "base_danger": 30.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "高层机制压制与高额惩罚，10-15层高危",
    },
    {
        "keyword": "bones/dicers/vain/poised/pride/骨断/斩切/虚张声势/自以为/循环呼/金笠",
        "display_name": "肉斩骨断/自以为/金笠",
        "base_danger": 30.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "反击与骨断高威力拼点压力极大",
    },
    {
        "keyword": "evil/定义为/邪恶之定义/亚哈",
        "display_name": "邪恶之定义/亚哈",
        "base_danger": 28.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "多目标与强制点名压力高",
    },
    {
        "keyword": "heartb/sunk/pitiful/corpses/心意相/沉溺的/凄惨的/血海/狼夫",
        "display_name": "凄惨的/心意相/狼夫",
        "base_danger": 28.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "高理智惩罚与爆发伤害",
    },
    {
        "keyword": "warp/谋杀/卡塞蒂",
        "display_name": "WARP快车谋杀案/卡塞蒂",
        "base_danger": 26.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "高速群体与回血拖战",
    },
    {
        "keyword": "tangling/束缚的/束缚的色欲",
        "display_name": "束缚的色欲",
        "base_danger": 21.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 10,
        "notes": "Hard 罪孽主题包（含高流血/缠斗机制，中高层优先于暴毙包但劣于常规安全包）",
    },
    {
        "keyword": "line/号线/轨道/5号线/1号线/2号线/3号线/4号线",
        "display_name": "折射轨道/号线",
        "base_danger": 34.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 5,
        "notes": "长线连战 Boss 车轮战与2号线玫瑰即死机制，6层以上高危严禁选入",
    },
    {
        "keyword": "sweep/清扫/深夜清扫",
        "display_name": "深夜清扫",
        "base_danger": 26.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "清道夫车轮战与复活高伤",
    },
    {
        "keyword": "text/blade/unsever/spring/教材/刀与作/割舍/琢春/切琢",
        "display_name": "高层重压新章包(教材/刀与作/割舍/琢春)",
        "base_danger": 26.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "高攻等与高伤害硬币密集",
    },
    {
        "keyword": "dawn/library/crying/parade/wedge/黎明/图书馆/哭泣之子/无尽的游行/某人的世界/楔子/帕梅拉/帕梅莉/奥斯卡/蜡翼",
        "display_name": "黎明事务所/哭泣之子/图书馆",
        "base_danger": 27.0,
        "lethal_unbreakable": True,
        "min_safe_floor": 1,
        "max_safe_floor": 9,
        "notes": "多波次集中遭遇战叠加高烧伤/AOE，易减员翻车",
    },
    # --- Medium-danger Packs (prefer avoiding in 11-15F) ---
    {
        "keyword": "anarchy/creed/readvent/纷繁/保存的/暴食",
        "display_name": "纷繁/保存的/暴食",
        "base_danger": 20.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 11,
        "notes": "帮派精英较多，10层+容错率偏低",
    },
    {
        "keyword": "deluge/inert/excessive/flowers/treadwheel/flood/沉沦泛/停滞的/漫溢的/破竹/落花/沉溺者/空转",
        "display_name": "沉沦泛/停滞的/山茶花/洋流",
        "base_danger": 22.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 10,
        "notes": "沉沦/麻痹或高拼点压制",
    },
    {
        "keyword": "unchanging/无改变/东朗",
        "display_name": "无改变/东朗",
        "base_danger": 20.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 11,
        "notes": "机制召唤与多部件",
    },
    {
        "keyword": "time/时间杀人/时间杀人时间",
        "display_name": "时间杀人魔",
        "base_danger": 18.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 11,
        "notes": "时间偿付机制易拖回合",
    },
    {
        "keyword": "dusk/hatred/check/黄昏/绝望/体检/体险",
        "display_name": "黄昏/绝望/体检",
        "base_danger": 22.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 10,
        "notes": "异想体特殊判定或高伤害",
    },
    # --- Safe / Preferred 15F Packs ---
    {
        "keyword": "theb/b·e/凤皇/凤·皇",
        "display_name": "凤皇",
        "base_danger": 4.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 15,
        "notes": "全游戏最安全的隐藏首选卡包",
    },
    {
        "keyword": "seismic/落泪/地震",
        "display_name": "妖精/地震",
        "base_danger": 6.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 15,
        "notes": "15牢高层优选安全卡包",
    },
    {
        "keyword": "thunder/电闪雷鸣",
        "display_name": "电闪雷鸣/电羊",
        "base_danger": 8.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 15,
        "notes": "高层稳定性较佳",
    },
    {
        "keyword": "external/sanguine/dizzying/pang/sigh/supply/破坏性/渗出的/缭乱的/沉于/叹息/动力",
        "display_name": "安全HARD常规包",
        "base_danger": 8.5,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 15,
        "notes": "无致命不可破坏机理的安全替代包",
    },
    {
        "keyword": "chick/lake/workshop/dregs/miracle/地狱鸡/湖的/工坊/宅邸/区的奇",
        "display_name": "常规安全主题包",
        "base_danger": 9.0,
        "lethal_unbreakable": False,
        "min_safe_floor": 1,
        "max_safe_floor": 15,
        "notes": "机制直观、敌方拼点压力低",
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
            _core_metadata(gifts_by_id[gift_id])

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
