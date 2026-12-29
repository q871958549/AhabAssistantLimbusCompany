"""Rejoin a verified post-boss selection without ever resubmitting the stalled battle."""

from __future__ import annotations

import re

from module.expert.battle_evidence import valid_battle_budget
from scripts.ops import managed_display
from scripts.ops.mirror_state import read_json


def panel(screen, display):
    """Only the untouched three-card offer, never a charge or an acknowledgment."""
    if (
        screen.get("source") != "live_display"
        or screen.get("display") != display
        or not display
        or screen.get("scene") != "mirror_map"
        or screen.get("image_size") != [2560, 1440]
        or screen.get("danger_flags")
        or screen.get("capture_error")
        or not screen.get("display_alive")
        or not (screen.get("processes") or {}).get("limbus")
        or screen["processes"].get("ops_runners")
    ):
        return False
    rows = screen.get("ocr_items") or []
    text = "".join(i["text"] for i in rows).replace(" ", "").lower()
    if any(
        t in text
        for t in (
            "放弃",
            "终止",
            "消费",
            "购买",
            "领取",
            "支付",
            "是否",
            "清除",
            "删除",
            "确定",
            "狂气",
            "退出",
            "迷宫进度",
            "重新连接",
            "abandon",
            "服务器",
            "错误",
            "connecting",
        )
    ):
        return False

    def one(pattern, x, y):
        hits = [r for r in rows if re.fullmatch(pattern, r["text"].replace(" ", ""))]
        return (
            len(hits) == 1
            and hits[0]["score"] >= 0.87
            and abs(hits[0]["cx"] - x) <= 30
            and abs(hits[0]["cy"] - y) <= 19
        )

    return (
        one("遭遇战奖励卡指南", 2275, 218)
        and one("选择遭遇战奖励卡", 1069, 271)
        and one("可选择0/1", 1952, 271)
        and one("获得100[~～]150经费", 906, 791)
        and one(r"最少的2种E\.G\.[0O]资源", 1317, 773)
        and one("随机获得一件1[~～]2级", 1726, 773)
        and one("[×xX]?取消", 1023, 1057)
        and one("确认", 1643, 1057)
    )


def current_panel(plan, out=None):
    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair as rr

    display = managed_display.active()
    if not display or not managed_display.enabled() or rr.game_start() != plan["game"]:
        return False
    args = dict(save_path=out / "recover_reward.png") if out else dict(no_save=True)
    live, code = rc.inspect_screen(display=display, **args)
    return not code and panel(live, display) and managed_display.matches(display) and rr.game_start() == plan["game"]


def evidence(source, s, h, desc):
    """A new stage in the exact same game. Do not infer a kill from a timer or a gear click."""
    from scripts.ops import mirror_repair as rr

    rec = s["recovery"]
    original = rec["repair"]
    if (
        original.get("kind") != "relogged_doll"
        or not re.fullmatch(r"farm_\d{8}_\d{6}", original["origin"])
        or original["game"] != rr.game_start()
        or source.is_symlink()
        or not rr._files(source, False)
        or original["pack"] != "破坏性外力"
        or original["floor"] != s["max_floor"]
        or original["team"] != s["team"]
        or desc["attempt"] != rec["attempt"] + 1
        or rec["attempt"] not in (3, 4)
        or rec != read_json(source / "recovery.json")
        or rec["resumed_scene"] != "mirror_map"
        or (s["mode"], s["team"], s["formation_number"], s["starlight_preset"], s["start_floor"], s["max_floor"])
        != ("farm_hard", 2, 2, "value", 3, 3)
        or s["outcome"] != "stuck_battle_timeout"
        or s["opening_cost"] != 0
        or s["modules_after"] is not None
        or s.get("starlight_after") is not None
        or not (s["modules_before"] == rec["landing_modules"] == h["modules_before"] >= 20)
        or rec["source"] != s["advisor_source"]
        or s["entry_starlight"] != rec["entry_starlight"]
        or s["last_map_starlight"] != original["map_stars"]
        or h["floor"] != 3
        or h["scene"] != "battle"
    ):
        return
    proof = read_json(rr._path(original))
    if (
        proof["target"] != source.name
        or proof["checkpoint"]["repair"] != original
        or any(rec.get(k) != v for k, v in proof["checkpoint"].items())
        or rr._path(original).is_symlink()
        or not (
            0
            < original["game"]
            <= proof["at"]
            <= rec["confirmed_at"]
            <= h["started_at"]
            <= h["last_progress_at"]
            <= s["interrupted_at"]
            <= rr.now()
            <= s["interrupted_at"] + 3600
        )
    ):
        return
    (event,) = s["battle_events"]
    selection = event["damage_fallback"]
    if (
        event["floor"] != 3
        or event.get("exit_scene")
        or event.get("interrupted_by")
        or not valid_battle_budget(event)
        or event["battle_restarts"]
        or event["deadline_kind"] != "progress_window"
        or event["recent_wave_turns"] != [[1, 1, 1], [1, 1, 2], [1, 1, 3]]
        or event["last_wave_turn"] != [1, 1, 3]
        or h["battle"]["last_wave_turn"] != event["last_wave_turn"]
        or selection["marker"] != event["last_wave_turn"]
        or not event["verified_advances"] == h["battle"]["verified_advances"] == 2
        or selection["start_input"] != "not_attempted"
        or selection["damage_input"] != "sent"
        or selection["ready"] is not False
    ):
        return
    base = read_json(source.parent / original["origin"] / "cycle_summary.json")
    if (
        not s["owned_gifts"]
        or not s["trial_ledger"]
        or s["trial_ledger"] != base["trial_ledger"]
        or s["owned_gifts"] != base["owned_gifts"]
    ):
        return
    return dict(
        kind="encounter_reward",
        origin=original["origin"],
        game=original["game"],
        floor=3,
        pack=original["pack"],
        team=2,
        ledger=source.name,
    )


def land(source, out, info, initial, display, minimum):
    from scripts.ops import mirror_recovery as rc
    from scripts.ops import mirror_repair as rr

    plan = info["repair"]
    if not (info["modules_before"] >= max(20, minimum) and panel(initial, display) and current_panel(plan, out)):
        raise rc.RecoveryDenied("未核实同一局首领战后未选奖励页")
    rr._reserve(source, out, info, display)
    info["reward_only_landing"] = True
    rc.record_resume(info, out, "mirror_map")
    return True, info["modules_before"]
