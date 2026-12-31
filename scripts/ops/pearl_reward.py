"""Hand off a won Noir encounter on its earned gift. No retry, menu navigation or purchase."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from scripts.ops import managed_display, mirror_input_guard, mirror_teams
from scripts.ops.mirror_state import read_json

KIND = "pearl_gift"
GIFT = "黏性淤浆"


def panel(screen: dict, display: str, stars: int) -> tuple[int, int, int] | None:
    if (
        not display
        or screen.get("display") != display
        or screen.get("source") != "live_display"
        or not screen.get("display_alive")
        or screen.get("danger_flags") != []
        or screen.get("capture_error")
        or screen.get("image_size") != [2560, 1440]
        or screen.get("scene") not in ("unknown", "mirror_map")
        or screen.get("floor_hint") not in (None, 4)
        or not (screen.get("processes") or {}).get("limbus")
        or screen["processes"].get("ops_runners")
    ):
        return None
    try:
        rows = screen["ocr_items"]
        text = "".join(r["text"] for r in rows).replace(" ", "")
        if (
            len(rows) != screen.get("ocr_total", len(rows))
            or text.count("确认") != 1
            or any(
                w in text
                for w in (
                    "放弃",
                    "正在连接",
                    "中止",
                    "是否",
                    "狂气",
                    "支付",
                    "消耗",
                    "消费",
                    "领取",
                    "购买",
                    "合成",
                    "确定",
                    "取消",
                    "出售",
                    "强化",
                    "融合",
                    "退出",
                    "删除",
                    "选择",
                    "重试",
                    "重新连接",
                    "ERROR",
                    "CONNECTING",
                    "终止",
                )
            )
        ):
            return None
        hits = []
        for label, x, y in (
            (str(stars), 2066, 93),
            (r"[1-9]\d{0,4}", 2258, 94),
            ("异常地震带", 158, 269),
            (r"获得E\.G\.O饰品[！!]", 1266, 368),
            ("使用暴食技能或突刺技能造成伤害时，对目标施", 1474, 527),
            ("加2层防御等级降低。", 1264, 578),
            (GIFT, 821, 894),
            ("确认", 1293, 1068),
        ):
            found = [
                item
                for item in rows
                if abs(item["cx"] - x) < 32
                and abs(item["cy"] - y) < 18
                and item["score"] >= 0.87
                and re.fullmatch(label, item["text"].replace(" ", ""))
            ]
            if len(found) != 1:
                return None
            hits.append(found[0])
        return int(hits[-1]["cx"]), int(hits[-1]["cy"]), int(hits[1]["text"])
    except (TypeError, KeyError, ValueError, AttributeError):
        return None


def evidence(source: Path, s: dict, h: dict, desc: dict) -> dict | None:
    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair as rr

    if (
        desc.get("attempt") != rc.MAX_SAME_FLOOR + 1
        or desc.get("last_wave_turn") != [1, 1, 3]
        or rr._signature(s)[:5] != ("farm_hard", 1, 3, "value", 4)
        or s["gift_systems"] != ["charge", "tremor"]
        or s["noir_faust"] != mirror_teams.MAO_FAUST
        or s["noir_dyehouse"] is not True
        or s["modules_before"] < 20
        or s.get("modules_after") is not None
        or s.get("starlight_after") is not None
        or s["outcome"] != "stuck_battle_timeout"
        or s["recovery"]["attempt"] != 2
        or h["scene"] != "battle"
        or h["battle"]["last_wave_turn"] != [1, 1, 3]
        or h["battle"]["verified_advances"] != 0
        or len(s["battle_events"]) != 1
        or not 0 <= rr.now() - s["interrupted_at"] <= 1800
    ):
        return None
    history = rr._history(source, s, h, 2)
    if not history:
        return None
    origin, ledger, _, base = history
    game = rr.game_start()
    stars = base.get("last_map_starlight")
    row = base["floor_decisions"][-1]
    if (
        ledger != source
        or not game
        or not game <= read_json(origin / "last_progress.json")["started_at"]
        or type(stars) is not int
        or not s["entry_starlight"] - 30 <= stars <= s["entry_starlight"] + 250
        or row["floor"] != 4
        or row["pack_exit"] != {"title": "地震", "left_screen": True}
        or row["last_route"]["path"] != ["focused_battle"]
        or row["last_route"]["enter_clicked"] is not True
        or not s["owned_gifts"]
        or GIFT in s["owned_gifts"]
        or s["owned_gifts"] != base["owned_gifts"]
        or s["trial_ledger"] != base["trial_ledger"]
    ):
        return None
    for i, folder in enumerate((origin, source.parent / s["recovery"]["source"], source)):
        event = read_json(folder / "cycle_summary.json")["battle_events"][-1]
        if (
            event["floor"] != 4
            or event["last_wave_turn"] != [1, 1, 3]
            or event["battle_restarts"] != 0
            or event["verified_advances"] != (0 if i else 2)
            or not event["stalled"]
            or event["exit_scene"]
            or event.get("unconfirmed_wave_turn")
        ):
            return None
        proof = event["damage_fallback"]
        if (
            proof.get("start_input") != "not_attempted"
            or proof.get("ready") is not False
            or proof["marker"] != [1, 1, 3]
        ):
            return None
    return dict(kind=KIND, game=game, origin=origin.name, team=1, ledger=ledger.name, floor=4, pack="地震", stars=stars)


def live(plan: dict) -> bool:
    from scripts.ops import mirror_recovery as rc

    display = managed_display.active()
    if not display or not mirror_input_guard.idle(display) or rc.current_game_start() != plan["game"]:
        return False
    shot, code = rc.inspect_screen(display=display, no_save=True)
    return not code and bool(panel(shot, display, plan["stars"]))


def land(source: Path, out: Path, info: dict, initial: dict, display: str, minimum: int, auto: Any) -> tuple[bool, int]:
    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair as rr

    proof = info["repair"]
    point = panel(initial, display, proof["stars"])
    rr._require(point and info["modules_before"] >= max(20, minimum) and info["attempt"] == 2)

    def check(tag: str) -> None:
        auto.check_stop()
        screen, code = rc.inspect_screen(display=display, save_path=out / f"pearl_{tag}.png")
        rr._require(
            not code
            and panel(screen, display, proof["stars"]) == point
            and rr._owned(info, display)
            and mirror_input_guard.idle(display)
        )

    check("before")
    rr._reserve(source, out, info, display)
    check("confirm")
    rr._require(auto.mouse_click_settled(*point[:2], isolated=display) is True)
    auto.sleep(1.35)
    after, code = rc.inspect_screen(display=display, save_path=out / "pearl_after.png")
    rr._require(
        not code
        and not after.get("danger_flags")
        and rr._owned(info, display)
        and not any("获得E.G.O饰品" in i for i in rc._words(after))
    )
    info.update(reward_only_landing=True, map_coins=point[2], map_starlight=proof["stars"])
    rc.record_resume(info, out, "mirror_map")
    return True, info["modules_before"]


def restore(advisor: Any, source: Path, s: dict, h: dict, info: dict, expected: dict, original: dict) -> bool:
    from scripts.ops import mirror_recovery as rc

    plan = info["repair"]
    if (
        info["resumed_scene"] != "mirror_map"
        or info.get("reward_only_landing") is not True
        or original != dict(expected, attempt=2, repair=plan)
        or evidence(source, s, h, expected) != plan
        or not rc._restore_history(advisor, s)
    ):
        return False
    advisor.current_pack_name = plan["pack"]
    advisor.confirmed_pack = (4, plan["pack"])
    advisor.record_acquired_gift(GIFT, source="resume")
    return True
