"""A free, identifiable receipt after a missed Charge result. Never infer the missing item."""
from __future__ import annotations

import re
from pathlib import Path

from scripts.ops.mirror_state import read_json
from scripts.ops.mirror_teams import push_matches


def mist_stop(source: Path, saved: dict, shop: dict, last: dict, balance: int, stamp: float) -> dict:
    from scripts.ops.mirror_credit import _ocr, _opening
    from scripts.ops.mirror_recovery import RecoveryDenied
    from scripts.ops.mirror_report import _reload_chain

    chain = _reload_chain(source, saved)
    gifts, stars = saved["owned_gifts"], saved["last_map_starlight"]
    # No paid operation may be outstanding. A failed heal read is bounded on
    # both sides by identical balances on the skill receipt and next purchase.
    debits = shop["debits"]
    purchases = [d for d in debits if d["kind"] == "purchase"]
    if (saved["team"] != 3 or saved["start_floor"] != 3 or saved["opening_cost"] != 0
            or saved.get("recovery") or saved.get("trial_sources") or not chain
            or saved.get("modules_consumed") is not None or type(stars) is not int or stars < 0
            or type(balance) is not int or balance < 0 or not 0 <= stamp - saved["interrupted_at"] <= 10
            or not isinstance(gifts, list) or "烟霾与铁丝网" in gifts or "第一类永动机" in gifts
            or not {"物理屏蔽力场", "充能式手套", "1B型八角螺栓"} <= set(gifts)
            or last["last_route"].get("map_alive") != 12
            or shop.get("fusion_prompts") != [dict(method="system", recipe="charge_hard_1.png", gift=None)]
            or shop["unconfirmed"] != 1 or len(purchases) != 3 or len(debits) != 4
            or debits[0]["kind"] != "skill_replacement" or debits[0]["cost"] != 240
            or debits[0].get("selection") != dict(sinner="堂吉诃德", source="search")
            or shop["unconfirmed_actions"] != [dict(kind="party_heal", before=purchases[0]["before"], after=None)]
            or [d["gift"] for d in purchases] != ["安息之地", "1B型八角螺栓", "撕裂的血囊"]
            or any(type(d["before"]) is not int or type(d["after"]) is not int for d in debits)
            or any(d["gift"] not in gifts for d in purchases)
            or last["shops"][0]["purchase"] != dict(count=3, spent=sum(d["cost"] for d in purchases))):
        raise RecoveryDenied("四层合成中断缺少原有材料、换招或连续交易凭据")
    first = chain[0]
    opening = read_json(first / "cycle_summary.json")
    beat = read_json(first / "last_progress.json")
    pages = [first / n for n in ("starlight_entry.png", "verified_opening.png")]
    if (not push_matches(opening, exact=True) or opening["start_floor"] != 0
            or opening.get("advisor_source") or opening.get("recovery")
            or any((d / f).is_symlink() for d in [*chain, source] for f in
                   ("cycle_summary.json", "last_progress.json", "resume_before.png", "floor_decisions.json"))
            or source.is_symlink() or any(p.is_symlink() or not p.is_file() for p in pages)
            or not beat["started_at"] <= pages[0].stat().st_mtime < pages[1].stat().st_mtime <= beat["last_progress_at"]
            or not all(_opening(_ocr(p), saved["entry_starlight"]) for p in pages)):
        raise RecoveryDenied("四层无法核实原局星芒开局")
    return dict(fusion_stop=True, mist_receipt=True, paid_shop_balance=balance, pause_at=stamp,
                bonus_stars=stars, first_started_at=beat["started_at"])


def mist_panel(screen: dict, stars: int) -> bool:
    """The effect contains 回合, so the coarse classifier reports a battle."""
    if (screen.get("scene") != "battle" or screen.get("capture_error") or screen.get("danger_flags") != []
            or screen.get("image_size") != [2560, 1440] or screen.get("wave_hint") or screen.get("floor_hint")
            or type(stars) is not int or stars < 0):
        return False
    expected = {
        "合成E.G.O饰品": (1282, 212), "合成指南": (1921, 323), "按等级排序": (2148, 324),
        "获得E.G.O饰品！": (1265, 366), "预期结果": (492, 934), "确认": (1293, 1068),
        "友方单位通过技能效果使敌方单位增加的流血": (1473, 527), "强度变为2倍。": (1192, 579),
        "回合结束时，使带有流血或特殊流血的敌方单": (1474, 677), "位在下回合速度值-2。": (1257, 727),
        "烟霾与铁丝网": (821, 894),
    }
    # Full-page OCR sometimes omits the star counter. Two dedicated crops
    # must match it independently before either live confirmation frame.
    counter = False
    for item in screen.get("ocr_items") or ():
        text, x, y = item["text"], item["cx"], item["cy"]
        # The dim background shows the right half of 离开 below the
        # modal and the portrait HP/SP strip. Neither is a modal button.
        if ((1320 <= y <= 1370 and x < 2000 and re.fullmatch(r"[A-Za-z0-9-]+", text))
                or (text == "CUSTOM LANGUAGE" and x > 2300 and y > 1390)
                or (text == "开" and abs(x - 2267) <= 10 and abs(y - 1304) <= 8 and item["score"] < .65)):
            continue
        if text == str(stars) and not counter:
            pos, counter = (2072, 211), True
        else:
            pos = expected.pop(text, None)
        if (not pos or abs(x - pos[0]) > 25 or abs(y - pos[1]) > 20
                or not (.92 if text == "烟霾与铁丝网" else .94) <= (item.get("score") or 0) <= 1):
            return False
    return not expected
