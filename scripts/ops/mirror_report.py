"""Local post-run analysis for both five-floor farming and longer pushes."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path

from module.expert.battle_evidence import valid_battle_budget, valid_marker
from module.expert.battle_telemetry import summarize_clashes
from module.expert.trial_text import level_total
from scripts.ops.mirror_decisions import DEBIT_KINDS, compact_decisions
from scripts.ops.mirror_farm_history import farm_history, farm_window
from scripts.ops.mirror_shop_history import fusion_history, observed_window, shop_history
from scripts.ops.mirror_state import read_json, write_json
from scripts.ops.mirror_teams import push_matches  # noqa: E402

TURN = re.compile(rb"\[ExtremeBattle F(\d+) T(\d+)\] cols=(.*?)\(wave=([\d?/]+) game_turn=([\d?]+)\)")
REJECTED = re.compile(
    rb"\[ExtremeBattle F(\d+) T(\d+)\] [^(]*\(submit_failed_streak=[1-4], game_turn=(\d{1,3}|\?)\)"
)
BLOCKED = re.compile(
    rb"\[ExtremeBattle F(\d+) T(\d+)\] [^(]*\(chain_blocked_streak=[1-4], game_turn=(\d{1,3}|\?)\)"
)
LEGACY_UNREADY = "[ExtremeBattle] 手动连线未就绪，保留等待或补链".encode()


def turn_evidence(path: Path) -> dict[int, dict]:
    """Separate recorded inputs from HUD readings, repeat assignments and battle restarts."""
    if not path.is_file():
        return {}
    counts = {}
    prior = None
    rejected = False
    unready = False
    with path.open("rb") as stream:
        for line in stream:
            # Older builds used the same warning for both outcomes. Require
            # the immediately preceding veto and a matching floor/selection.
            veto, unready = unready, line.rstrip().endswith(LEGACY_UNREADY)
            m = TURN.search(line)
            if not m:
                # An explicit failure is useful even under the alternating ENEMY
                # counter. It neither proves another turn nor a reassignment.
                if prior and not rejected and b"_streak=" in line:
                    blocked = BLOCKED.search(line)
                    failure = blocked or REJECTED.search(line)
                    if (failure and (int(failure[1]), int(failure[2])) == prior[:2]
                            and failure[3] == prior[3]):
                        bucket = counts[prior[0]]
                        if blocked or veto:
                            bucket["blocked_before_submit"] = bucket.get("blocked_before_submit", 0) + 1
                        else:
                            bucket["unconfirmed_submissions"] = bucket.get("unconfirmed_submissions", 0) + 1
                            bucket["unconfirmed_after_ego"] = bucket.get("unconfirmed_after_ego", 0) + int(prior[4])
                        rejected = True
                continue
            rejected = False
            floor, seq = int(m[1]), int(m[2])
            bucket = counts.setdefault(floor, dict(samples=0, readable=0, reassignments=0, after_ego=0))
            # Older traces also logged the alternating ENEMY fraction here.
            marker = [*m[4].split(b"/"), m[5]]
            readable = all(1 <= len(n) <= 3 and n.isdigit() for n in marker) and valid_marker(list(map(int, marker)))
            bucket["samples"] += 1
            bucket["readable"] += int(readable)
            if readable and b" retry=1 " in m[3] and prior and prior[:4] == (floor, seq - 1, m[4], m[5]):
                bucket["reassignments"] += 1
                bucket["after_ego"] += int(prior[4])
            prior = (floor, seq, m[4], m[5], bool(re.search(rb"\bego=[1-9]\d*\b", m[3])))
    return counts


def _damage_fallback_note(event: dict) -> str:
    """Describe a stalled assignment only while the same marker is still on screen."""
    proof = event.get("damage_fallback")
    marker = event.get("last_wave_turn")
    if (not isinstance(proof, dict) or event.get("stalled") is not True or event.get("exit_scene")
            or event.get("battle_restarts") != 0 or event.get("deadline_reached") is not True
            or not valid_marker(marker) or list(marker) != [1, 1, 3] or event.get("unconfirmed_wave_turn")
            or not valid_marker(proof.get("marker")) or list(proof["marker"]) != list(marker)
            or proof.get("before") != ["empty", "empty"] or type(event.get("floor")) is not int
            or not 1 <= event["floor"] <= 15):
        return ""
    damage, start = proof.get("damage_input"), proof.get("start_input")
    ready, after = proof.get("ready"), proof.get("after")
    prefix = f"第 {event['floor']} 层第 3 回合伤害选牌，"
    if "targeting" in proof:
        target = proof["targeting"]
        cards = target.get("confirmed") if isinstance(target, dict) else None
        if (damage != "sent" or not isinstance(cards, list) or len(cards) > 7
                or not all(isinstance(c, str) and c for c in cards) or len(set(cards)) != len(cards)):
            return ""
        if ready is False and start == "not_attempted":
            return prefix + f"逐槽核验通过 {len(cards)}/7，未尝试启动。"
        if ready is True and len(cards) == 7 and target.get("stage") == "start":
            if start == "sent":
                return prefix + "逐槽核验通过 7/7，已发送启动输入，未确认回合推进。"
            if start == "unconfirmed":
                return prefix + "逐槽核验通过 7/7，启动输入未确认。"
        return ""
    if ready is False and start == "not_attempted":
        if damage == "unconfirmed" and after == []:
            return prefix + "伤害输入未确认，未尝试启动。"
        if damage == "sent" and after in (["hover_empty"], ["lit", "hover_empty"]):
            return prefix + "伤害按钮高亮，复核帧齿轮未亮，未尝试启动。"
        if (damage == "sent" and isinstance(after, list) and 1 <= len(after) <= 2
                and all(s in ("missing", "unknown", "empty", "lit") for s in after)):
            return prefix + "已发送伤害输入，未确认启动齿轮亮起且盘面一致，未尝试启动。"
    if ready is True and after == ["lit", "lit"] and damage == "sent":
        if start == "sent":
            return prefix + "两帧确认齿轮亮起，已发送启动输入，未确认回合推进。"
        if start == "unconfirmed":
            return prefix + "两帧确认齿轮亮起，启动输入未确认。"
    return ""


def _slow_battle(event: dict, notes: list[str]) -> dict:
    result = {k: event.get(k) for k in ("floor", "elapsed_sec", "verified_advances", "interrupted_by")}
    # Older summaries called the heartbeat delta "turn_advances".
    result["progress_updates"] = event.get("progress_updates", event.get("turn_advances"))
    accepted = event.get("last_wave_turn")
    result["last_wave_turn"] = list(accepted) if valid_marker(accepted) else None
    raw = event.get("unconfirmed_wave_turn")
    history = event.get("recent_wave_turns")
    if raw is None and isinstance(history, (tuple, list)) and history:
        raw = history[-1]
    if valid_marker(raw) and list(raw) != result["last_wave_turn"]:
        result["unconfirmed_wave_turn"] = list(raw)
        notes.append(
            f"最慢战斗末次识别到第 {raw[0]}/{raw[1]} 波第 {raw[2]} 回合，未通过连续校验。"
            "进度上报次数不能用于推算回合数。"
        )
    return result


def settlement_timing(run: Path, summary: dict, heartbeat: dict | None = None) -> dict:
    """Measure the interval after the final fight dispatch. File times are observations, not payment proof."""
    target = {"farm_hard": 5, "farm_normal": 5, "endless_15f": 15}.get(summary.get("mode"))
    before, after = summary.get("modules_before"), summary.get("modules_after")
    if (summary.get("outcome") != "completed" or not target or summary.get("max_floor") != target
            or type(before) is not int or type(after) is not int or not 0 <= after < before):
        return {}
    h = heartbeat if heartbeat is not None else read_json(run / "last_progress.json")
    try:
        last = h["recent_transitions"][-1]
        fight = summary["battle_events"][-1]
        if (h["modules_before"] != before or last["seq"] != h["progress_seq"] or h["floor"] != target
                or last["scene"] not in ("battle", "extreme_battle") or h["scene"] != last["scene"]
                or last["detail"] != f"floor {target}" or h["detail"] != last["detail"]
                or last["floor"] != target or fight["floor"] != target
                or fight["stalled"] is not False or fight.get("deadline_reached") or fight.get("interrupted_by")):
            return {}
        dispatch = last["timestamp"]
        if dispatch != h["last_progress_at"] or dispatch != h["last_touch_at"]:
            return {}
        started, elapsed = h["started_at"], summary["elapsed_sec"]
        if not all(type(n) in (float, int) and math.isfinite(n) and n > 0 for n in (started, dispatch, elapsed)):
            return {}
        lobby = (run / "lobby_after.png").stat().st_mtime
        finished = (run / "cycle_summary.json").stat().st_mtime
        # The runner starts its timer before creating the heartbeat.
        if not started <= dispatch < lobby <= finished <= started + elapsed + 1:
            return {}
        timing = {"battle_return_to_lobby_sec": round(lobby - dispatch, 2)}
        receipts = [p for p in (run / "reward_pending_total.png", run / "verified_reward.png") if p.is_file()]
        if len(receipts) != 1:
            return timing
        receipt = receipts[0].stat().st_mtime
        if not dispatch < receipt < lobby:
            return timing
        timing["battle_return_to_receipt_sec"] = round(receipt - dispatch, 2)
        timing["receipt_to_lobby_sec"] = round(lobby - receipt, 2)
        offer = run / "reward_offer.png"
        if offer.is_file() and dispatch < (quoted := offer.stat().st_mtime) < receipt:
            timing["battle_return_to_offer_sec"] = round(quoted - dispatch, 2)
            timing["offer_to_receipt_sec"] = round(receipt - quoted, 2)
        return timing
    except (OSError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
        return {}


def _solo_tap(opening: dict) -> bool:
    return (opening["ego"] == "空洞" and opening["actions"][:-2]
            in (["wheel_probe", "hold_attempt", "overclock_tap"],
                ["opening_turn_only", "wheel_probe", "hold_attempt", "overclock_tap"]))


def _opening_frames(opening: dict) -> dict:
    """Only list frames recorded with this submission. No casting inference."""
    from module.expert.hollow_farm import HOLLOW

    ego = opening["ego"]
    actions = opening["actions"]
    tapped = _solo_tap(opening)
    if "overclock_tap" in actions:
        if not tapped:
            return {}
        actions = [a for a in actions if a != "overclock_tap"]
    if (len(actions) >= 3 and actions[-3] == "hold_attempt" and actions[-1] == "submitted"
            and actions[-2] in ("wheel_open_after_hold", "slot_unchanged")
            and actions.count("hold_attempt") == 1 and "skill_changed" not in actions):
        for index in ((0,) if ego == HOLLOW else (0, 1)):
            expected = [f"hollow_{actions[-2]}_{ego}_{index}_{stage}.png" for stage in ("assigned", "wheel", "held")]
            if opening.get("hold_frames") == expected:
                return {"hold_frames": expected}
        return {}
    samples = opening.get("playback")
    if (actions[-3:] != ["hold_attempt", "skill_changed", "submitted"]
            or not isinstance(samples, list) or not 1 <= len(samples) <= 6):
        return {}
    expected = [f"hollow_playback_{ego}_{i}.png" for i in range(6)]
    previous, last = -1, -1.
    for shot in samples:
        if not isinstance(shot, dict) or shot.get("image") not in expected:
            return {}
        position = expected.index(shot["image"])
        elapsed = shot.get("after_submit_sec")
        if (position <= previous or type(elapsed) not in (int, float)
                or not position <= elapsed <= 8 or elapsed < last):
            return {}
        previous, last = position, elapsed
    result = {"playback": samples}
    allowed = {f"hollow_selection_{name}_{ego}.png" for name in ("assigned", "held")}
    if tapped:
        allowed.add(f"hollow_selection_overclock_{ego}.png")
    allowed.update(f"hollow_selection_wheel_{ego}_{i}.png" for i in (0, 1))
    images = opening.get("selection")
    if (isinstance(images, list) and images and all(isinstance(p, str) and p in allowed for p in images)
            and len(set(images)) == len(images)):
        result["selection"] = images
    return result


def _opening_costs(events: list[dict]) -> list[dict]:
    """Only a dispatch can link an opening to a clock. Never join actions by floor."""
    from module.expert.hollow_farm import FELL_BULLET, HOLLOW

    rows = []
    for index, event in enumerate(events, 1):
        opening = event.get("farm_opening")
        if not isinstance(opening, dict):
            continue
        floor, ego = opening.get("floor"), opening.get("ego")
        elapsed, control = event.get("elapsed_sec"), opening.get("elapsed_sec")
        actions = opening.get("actions")
        if (type(floor) is not int or type(event.get("floor")) is not int or event["floor"] != floor
                or not 1 <= floor <= 5 or ego not in (HOLLOW, FELL_BULLET)
                or (ego == FELL_BULLET and floor < 4)
                or not all(type(s) in (int, float) and math.isfinite(s) and s >= 0 for s in (control, elapsed))
                or control > elapsed + .01 or not isinstance(actions, list) or not all(isinstance(a, str) for a in actions)):
            continue
        marker = event.get("last_wave_turn")
        rows.append(dict(battle=index, floor=floor, ego=ego, control_sec=control, battle_sec=elapsed,
                         actions=actions, interrupted_by=event.get("interrupted_by"),
                         last_wave_turn=list(marker) if valid_marker(marker) else None,
                         verified_advances=event.get("verified_advances"), exit_scene=event.get("exit_scene"),
                         **_opening_frames(opening)))
    return rows


def _farm_trial(summary: dict) -> dict:
    from module.expert.hollow_farm import FELL_BULLET, HOLLOW

    actions = summary.get("lineup_actions")
    if summary.get("farm_profile") != "hollow" or not isinstance(actions, list):
        return {}
    rows = [r for r in actions if isinstance(r, dict)]
    counts = {
        ego: {action: sum(r.get("action") == action and r.get("ego") == ego for r in rows)
              for action in ("hold_attempt", "skill_changed")}
        for ego in (HOLLOW, FELL_BULLET)
    }
    # Older runs did not record wheel probes. Do not report a missing measurement as zero.
    probes = [r.get("action") for r in rows if r.get("ego") == FELL_BULLET and r.get("floor") in (4, 5)]
    duo = {action: probes.count(action) for action in ("owner_left", "owner_right", "wheel_probe")}
    shortfalls = sum(r.get("action") == "fell_shortfall" and r.get("ego") == HOLLOW
                     and r.get("floor") in (4, 5) for r in rows)
    pairs = sum(r.get("action") == "boss_pair" and r.get("floor") == 1 and r.get("ego") is None for r in rows)
    retained_pairs = sum(r.get("action") == "retained_after_miss" and r.get("floor") == 2
                         and r.get("ego") is None for r in rows)
    supported = sum(r.get("action") == "support_after_retries" and r.get("floor") == 2
                    and r.get("ego") is None for r in rows)
    pride_floors = [r["floor"] for r in rows if r.get("action") == "pride_pair" and r.get("ego") is None
                    and type(r.get("floor")) is int and 1 <= r["floor"] <= 5]
    turn_only = {ego: sum(r.get("action") == "opening_turn_only" and r.get("ego") == ego for r in rows)
                 for ego in (HOLLOW, FELL_BULLET)}
    openings = _opening_costs(summary.get("battle_events") or [])
    return {**counts, "formation_number": summary.get("formation_number"),
            **({"openings": openings} if openings else {}),
            **({"opening_turn_only": turn_only} if any(turn_only.values()) else {}),
            **({"fell_shortfalls": shortfalls} if shortfalls else {}),
            **({"first_boss_pairs": pairs} if pairs else {}),
            **({"retained_after_miss": retained_pairs} if retained_pairs else {}),
            **({"support_after_retries": supported} if supported else {}),
            **({"pride_pair_floors": pride_floors} if pride_floors else {}),
            **({"duo": duo} if any(duo.values()) else {}),
            "retained": sum(r.get("action") == "retained" for r in rows),
            "bar_unconfirmed": sum(r.get("action") == "bar_unconfirmed" for r in rows)}


def analyze(summary: dict, decisions: list[dict], *, settlement: dict | None = None,
            settlement_only: bool = False) -> dict:
    elapsed = summary.get("elapsed_sec") or 0
    stale = summary.get("outcome") == "stuck_stale_heartbeat"
    stale_scene = summary.get("stalled_scene")
    if stale and not stale_scene and str(summary.get("error_detail", "")).startswith("stale_heartbeat: scene=event "):
        stale_scene = "event"
    fighting = summary.get("battle_total_time") or 0
    events = summary.get("battle_events") or []
    durations = [e.get("elapsed_sec") for e in events]
    timed = durations and all(type(t) in (int, float) and 0 <= t < math.inf for t in durations)
    slow = max(events, key=lambda e: e.get("elapsed_sec") or 0, default={})
    stalled = sum(bool(e.get("stalled") or e.get("deadline_reached")) for e in events)
    restarts = sum(e.get("battle_restarts") or 0 for e in events)
    shops = [s for row in decisions for s in row["shops"]]
    fallback = sum(row["fallbacks"] for row in decisions)
    refused = [s["skill_refusal"] for s in shops if s["unconfirmed"] and isinstance(s.get("skill_refusal"), dict)
               and s["skill_refusal"].get("reason")]
    unverified = sum(s["unconfirmed"] for s in shops) - len(refused)
    telemetry = summary.get("telemetry") or {}
    discrepancies = [
        {"floor": row["floor"], "visit": index, "delta": visit["unattributed_delta"]}
        for row in decisions for index, visit in enumerate(row["shops"], start=1)
        if visit.get("unattributed_delta")
    ]
    failed_packs = [r["floor"] for r in decisions if (r.get("pack_exit") or {}).get("left_screen") is False]
    notes = []
    slowest = _slow_battle(slow, notes)
    incomplete_timing = (summary.get("outcome") == "timeout" and not events) or (stale and not summary.get("interrupted_at"))
    partial = events[-1] if events and events[-1].get("interrupted_by") == "cycle_timeout" else None
    if partial:
        notes.append(
            f"全局时限在第 {partial['floor']} 层战斗中到达，已用 {partial['elapsed_sec']} 秒，尚未确认战斗结束。"
        )
    elif stale and incomplete_timing:
        notes.append("旧记录只保留了停滞时间，不能用它计算全程战斗占比。")
    elif incomplete_timing:
        notes.append("旧战报缺少逐战记录，全局超时可能漏计最后一战，暂不按耗时占比排序。")
    if stale and stale_scene == "event":
        notes.append(f"第 {summary.get('max_floor')} 层事件超时，核查判定面板是否迟到、是否重复返回大厅。")
    if stalled or restarts or (str(summary.get("outcome")).startswith("stuck_")
                               and (not stale or stale_scene in {"battle", "extreme_battle"})):
        notes.append(
            f"核查战斗停滞和重试，先检查第 {slow.get('floor') or summary.get('max_floor')} 层的末次回合及选牌。"
        )
    if events and (assignment := _damage_fallback_note(events[-1])):
        notes.append(assignment)
    if failed_packs:
        floors = "、".join(map(str, failed_packs))
        notes.append(f"第 {floors} 层选包后未确认离开，复核落点，避免重复刷新。")
    if fallback:
        notes.append(f"有 {fallback} 次未读清路线，复核连线和键盘方向。")
    for refusal in refused:
        notes.append(f"技能替换未提交，{refusal['reason']}。")
    for row in decisions:
        for index, shop in enumerate(row["shops"], 1):
            if party := shop.get("party_check"):
                reason = {"no_quote": "未读到报价", "no_result": "未核实恢复提示", "not_sent": "未确认输入",
                          "unreadable": "缺少有效余额", "mismatch": "报价与余额差不符"}.get(party.get("state"), "缺少回执")
                before, after = party.get("before"), party.get("shelf")
                unchanged = "，返回货架余额未变" if type(before) is int and before == after else ""
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，全队恢复{reason}{unchanged}，未计扣款。")
            if gap := shop.get("balance_gap"):
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，最后核实余额 {gap['posted']}，"
                             f"强化前读到 {gap['upgrade_entry']}，离店前读到 {gap['exit']}，差额未算作强化。")
            if blocked := shop.get("upgrade_blocked"):
                cause = {"button_refused": "按钮输入被拒", "confirm_missing": "未见确认框",
                         "confirm_refused": "确认输入被拒"}.get(blocked.get("reason"), "缺少输入凭据")
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，{cause}，强化确认未提交。")
            if any(item.get("state") in ("still_open", "interrupted")
                   for a in shop.get("unconfirmed_actions", []) if a.get("kind") == "enhance"
                   for item in a.get("upgrade_readings", [])):
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，确认后未核实强化扣款，未重复提交。")
            if delayed := (shop.get("normal_refresh") or {}).get("delayed"):
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，补读确认 {delayed} 次普通刷新，未重复点击。")
            if any(a.get("refresh_check") for a in shop.get("unconfirmed_actions", [])):
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，普通刷新未核实新货架和对应扣款，停止刷新。")
            if shop.get("missing_panel"):
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，两帧未核实购买页，未对该候选提交购买。")
            if hold := shop.get("upgrade_reserve"):
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，为怀表复刻路线预留 {hold['reserve']}。"
                             f"当时剩余 {hold['before']}，未提交报价 {hold['quote']} 的低阶强化。")
            if follow := shop.get("upgrade_followup"):
                step = "第二次" if follow["stage"] == "same_gift" else "下一件饰品的"
                reason = {"balance": "当前余额未读清", "quote": "本次报价未读清",
                          "conflict": f"当前余额读数 {follow['read_balance']} 与上次不符"}[follow["reason"]]
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，{step}强化未提交。"
                             f"上次扣款后剩余 {follow['confirmed_balance']}，{reason}。")
            if shop.get("upgrade_skip"):
                reason = "余额" if shop["upgrade_skip"]["reason"] == "balance" else "报价"
                notes.append(f"第 {row['floor']} 层第 {index} 次入店，{reason}未读清，该次未提交强化。")
    if unverified:
        notes.append(f"有 {unverified} 次商店操作未确认扣款，复核价格和离店余额。")
    if discrepancies:
        gaps = "、".join(f"第 {g['floor']} 层第 {g['visit']} 次 {g['delta']:+d}" for g in discrepancies)
        notes.append(f"离店余额与已确认扣款有差额（{gaps}），需复核收支和读数。")
    gap = (settlement or {}).get("battle_return_to_lobby_sec")
    if gap and gap > elapsed / 2:
        offer = settlement.get("battle_return_to_offer_sec")
        detail = f"其中 {offer} 秒发生在保存领奖报价之前。" if offer is not None else ""
        notes.append(f"末战流程返回到大厅截图相隔 {gap} 秒，超过本段用时一半。{detail}优先复核胜利页和领奖流程。")
    elif elapsed and fighting and not incomplete_timing:
        if fighting > elapsed / 2:
            notes.append("战斗占时过半，优先比较最慢战斗的回合数和相同楼层的选包。")
        else:
            other = {"寻路": "find_road_total_time", "商店": "shop_total_time", "事件": "event_total_time"}
            largest = max(other, key=lambda k: summary.get(other[k]) or 0)
            if summary.get(other[largest]):
                notes.append(f"已计时的非战斗环节中{largest}最慢，先排查重复识别和等待。")
    if settlement_only:
        notes.append("本段仅处理结算，战斗计时和重试见前段。结算是否成功另核。")
    elif not events and not incomplete_timing:
        notes.append("缺少逐战记录，不能据此判定未发生重试。")
    if telemetry.get("defeats"):
        notes.append(f"战斗控制器记录了 {telemetry['defeats']} 次战败，战后人数读取不改变这一结果。")
    trial = _farm_trial(summary)
    if trial:
        if pairs := trial.get("first_boss_pairs"):
            notes.append(f"一层首领已核实浮士德与李箱双人编队 {pairs} 次，采用常规选牌。")
        if retained := trial.get("retained_after_miss"):
            notes.append(f"空洞开局未选中或未见技能变化，二层普通战保留一层双人编队 {retained} 次。")
        if supported := trial.get("support_after_retries"):
            notes.append(f"二层单人战多次重试后增派李箱 {supported} 次，已核实双人编队，采用常规选牌。")
        if floors := trial.get("pride_pair_floors"):
            notes.append(f"普通战地图傲慢不足 2 点，已核实李箱和浮士德双人编队 {len(floors)} 次，资源回收待核。")
        if rows := trial.get("openings"):
            for ego in dict.fromkeys(row["ego"] for row in rows):
                attempts = [row for row in rows if row["ego"] == ego]
                seconds = sum(row["control_sec"] for row in attempts)
                notes.append(f"{ego}编队有 {len(attempts)} 段首回合操作记录，共 {seconds:.2f} 秒，已包含在战斗计时中。")
                closed = sum(row["actions"].count("wheel_not_open") for row in attempts)
                missed = sum(row["actions"].count("target_unverified") for row in attempts)
                if closed:
                    notes.append(f"{ego}按住头像后仍在选牌界面 {closed} 次，未确认打开轮盘。")
                if missed:
                    notes.append(f"{ego}轮盘未核实目标卡 {missed} 次，这些轮盘未执行卡片长按。")
                for row in attempts:
                    if _solo_tap(row):
                        result = {"wheel_open_after_hold": "轮盘仍在", "slot_unchanged": "未检测到下排技能变化",
                                  "skill_changed": "检测到技能图标变化"}.get(row["actions"][-2], "结果待核")
                        notes.append(f"第{row['battle']}场{ego}超频预览经两帧核实，点选一次后{result}，施放待核。")
                    elif row["actions"][-3:] == ["hold_attempt", "wheel_open_after_hold", "submitted"]:
                        notes.append(f"第{row['battle']}场{ego}长按后轮盘仍在，已退出轮盘。")
                    elif row["actions"][-3:] == ["hold_attempt", "slot_unchanged", "submitted"]:
                        notes.append(f"第{row['battle']}场{ego}长按后未检测到下排技能变化。")
                    elif row["actions"][-2:] == ["hold_attempt", "submitted"]:
                        notes.append(f"第{row['battle']}场{ego}长按后没有技能变化记录，原因待核。")
                    if row.get("playback"):
                        notes.append(f"第{row['battle']}场{ego}提交后留有{len(row['playback'])}帧，实际施放待核。")
        if summary.get("outcome") == "hollow_unverified":
            notes.append("困五因界面或队伍未核实而停止，保留现场。中断时长不算通关用时。")
        if openings := trial.get("opening_turn_only"):
            notes.append(f"未显示波次时核实了 {sum(openings.values())} 次首回合，不计为波次推进。")
        if misses := trial.get("fell_shortfalls"):
            notes.append(f"凶弹开战前地图资源偏低，改用空洞编队 {misses} 次。入场资源增益另核。")
        notes.append(f"沿用正确出战队列 {trial['retained']} 次，未核实操作栏 {trial['bar_unconfirmed']} 次。"
                     "长按和技能图标变化分别记录，均不计作已施放。")
    checks = {}
    offers = []
    for row in decisions:
        for status, n in (row.get("entry_checks") or {}).items():
            if type(n) is int and n > 0:
                checks[status] = checks.get(status, 0) + n
        offers.extend(dict(offer, floor=row["floor"]) for offer in row.get("noir_offers", []))
    drops = []
    enemy_levels = None
    if push_matches(summary, exact=True):
        enemy_levels = level_total(decisions)
        if enemy_levels is not None:
            notes.append(f"前十四层双选合计敌方等级 +{enemy_levels}，与攻击等级和防御等级分开记录。")
        for row in decisions:
            last = row.get("last_pack") or {}
            if (summary["team"] == 3 and row.get("floor") == 15 and last.get("candidate") == "绽放的绿林"
                    and last.get("refresh") is False and re.fullmatch(r"run_\d{8}_\d{6}", str(last.get("final_reference")))):
                notes.append("十五层参考三队上次三波通关记录，建议保留同分的绽放的绿林。实际入场另核。")
            if row.get("boss_reward"):
                drop = row["boss_reward"]
                drops.append(dict(floor=row["floor"], **drop))
                notes.append(f"第 {row['floor']} 层「{drop['pack']}」确认首领奖励「{drop['gift']}」，不计入商店或合成。")
    if offers and push_matches(summary, exact=True) and summary["team"] == 3:
        notes.extend(_offer_notes(offers))
    if checks:
        notes.append(f"隐藏战确认脱离 {checks.get('avoided', 0)} 次，"
                     f"其余入口拦截 {sum(checks.values()) - checks.get('avoided', 0)} 次，按检查次数统计。")
    partial_history = (push_matches(summary, exact=True) and type(summary.get("start_floor")) is int
                       and summary["start_floor"] > 1 and not summary.get("advisor_source")
                       and not summary.get("recovery") and not summary.get("trial_sources"))
    if partial_history:
        notes.append("续局缺少可核对的前段苦难与饰品记录，当前数值仅代表续局段。")
    cores = {}
    trial_hp = {}
    if push_matches(summary, exact=True):
        from module.expert.gift_routes import core_progress

        ledger = summary.get("trial_ledger")
        if isinstance(ledger, dict):
            normal, boss = ledger.get("max_hp_pct"), ledger.get("boss_hp_pct")
            if (type(normal) in (int, float) and 0 <= normal <= 32767
                    and type(boss) is int and 0 < boss <= 32767 and boss % 10 == 0):
                trial_hp = dict(max_hp_pct=normal, boss_hp_pct=boss)
                notes.append(f"苦难记录中体力上限累计增加 {normal:g}%，另有首领战专属加成 {boss}%。"
                             "仅统计已核到的词条，实际体力以敌方面板为准。")
        cores = core_progress(summary.get("owned_gifts") or [], include_alternative=True, noir=summary["team"] == 3)
        if summary["team"] == 3:
            from module.expert.gift_routes import RERUN_PAIRS

            seen = set(summary.get("owned_gifts") or [])
            # The system recipe image is not an ingredient list or a success receipt.
            # Only the named result can be credited to the original shop.
            tremor = "震颤耦合"
            cores[tremor] = dict(seen=tremor in seen, unseen=[] if tremor in seen else [tremor])
            for name in ("永动伺服电机", "怀表：Type E"):
                cores[name] = dict(seen=name in seen, unseen=[] if name in seen else
                                   [part for part in RERUN_PAIRS[name] if part not in seen])
        for name, info in cores.items():
            info["receipts"] = sum(1 for shop in shops for item in (shop.get("fusion_prompts") or [])
                                   if isinstance(item, dict) and item.get("gift") == name)
            checks_seen = sum(shop.get("returned") is True and shop.get("inventory_cores") == [name]
                              for shop in shops)
            if checks_seen:
                info["inventory_checks"] = checks_seen
                notes.append(f"所持饰品列表中核实{name} {checks_seen} 次，不增加合成计数。")
        notes.append("本段合成回执按实际产物计数，素材记录和配方选择均不能证明合成或战斗触发。")
    from scripts.ops.mirror_endurance import continues_after_event

    continuations = sum(continues_after_event(a, b) for a, b in zip(events, events[1:]))
    if continuations:
        notes.append(f"高层首领遇到战中事件后接续 {continuations} 次，沿用原战斗剩余时限。分段计时不代表新增战斗。")
    clashes = summarize_clashes(events)
    if clashes:
        notes.append(f"高层 {clashes['boards']} 个已核回合，初判劣势 {clashes['bad']}/{clashes['slots']} 槽，"
                     f"含绝对劣势 {clashes['hopeless']} 槽。换招后两帧转好 {clashes['switched']} 槽。")
        if clashes.get("reassigned"):
            notes.append(f"同回合重新指派 {clashes['reassigned']} 次，尝试按键 {clashes['reassigned_keys']} 次，"
                         f"核实离开选牌 {clashes['reassigned_departed']} 次。未追加回合或原技能施放次数。")
        if clashes.get("risk_pairs"):
            kinds = "、".join(f"{name} {clashes['risk_'+key+'_lower']}/{clashes['risk_'+key]}"
                             for key, name in (("switch", "换招"), ("guard", "请求守备"),
                                               ("load", "拼点装填"), ("other", "其他"))
                             if clashes.get("risk_"+key))
            notes.append(f"初判绝对劣势的主槽，次回合同一头像净掉血 {clashes['risk_lower']}/{clashes['risk_pairs']}，"
                         f"其中降至 80 血以内 {clashes['risk_critical']} 次。{kinds}。无法单独归因于拼点。")
        if clashes.get("repeat_care"):
            notes.append(f"十五层同一人连续绝对劣势且大幅掉血，提前检查治疗 {clashes['repeat_care']} 次。"
                         "计数不代表治疗已施放。")
        if clashes.get("staggered"):
            notes.append(f"高层混乱共 {clashes['staggered']} 人次，确认不高于 80 血 "
                         f"{clashes['staggered_critical']} 人次，其中补读 {clashes['staggered_recovered']} 人次。"
                         "不让混乱者行动，血量仍计入全队治疗判断。")
        if clashes.get("initially_unreadable"):
            notes.append(f"末两层已装填但首读不明的 E.G.O，原技能复核读清 "
                         f"{clashes['restored_labels']}/{clashes['initially_unreadable']} 次，"
                         f"其中转好 {clashes['restored_favorable']} 次。")
        if clashes.get("guard_checks"):
            unclear = clashes["guard_checks"] - sum(clashes["guard_" + k] for k in ("removed", "retained", "refused"))
            notes.append(f"十五层拼点 E.G.O 仍劣势后尝试守备 {clashes['guard_checks']} 次，"
                         f"输入未确认 {clashes['guard_refused']} 次，徽记消失 {clashes['guard_removed']} 次，"
                         f"徽记仍在 {clashes['guard_retained']} 次，画面未核实 {unclear} 次。不能据此确认减伤。")
        if clashes.get("link_checks"):
            notes.append(f"十五层拼点 E.G.O 保留原连线 {clashes['links_kept']}/{clashes['link_checks']} 次，"
                         f"其中复核非劣势并提交离开选牌 {clashes['kept_departed']} 次。实际拼点胜负另核。")
        if clashes.get("heal_blocked"):
            notes.append(f"十五层治疗装填后首次复核未通过 {clashes['heal_blocked']} 次，"
                         f"其中连线或控件未就绪 {clashes['heal_chain_blocked']} 次。"
                         f"补读后保留原卡并离开选牌 {clashes['heal_recovered']} 次，实际回复另核。")
        if clashes["support_targeted"]:
            notes.append(f"支援 E.G.O 已装填 {clashes['support_loaded']} 次，提交前保留并离开选牌 "
                         f"{clashes['support_departed']} 次。次回合同一头像血量上升 "
                         f"{clashes['higher_hp']}/{clashes['hp_pairs']}，无法单独归因于治疗。")
    return {
        **({"high_floor_clashes": clashes} if clashes else {}),
        **({"enemy_level_bonus": enemy_levels} if enemy_levels is not None else {}),
        **({"history_incomplete": True} if partial_history else {}),
        **({"entry_checks": checks} if checks else {}),
        **({"noir_offers": offers} if offers else {}),
        **({"boss_rewards": drops} if drops else {}),
        **({"core_gifts": cores} if cores else {}),
        **({"trial_hp": trial_hp} if trial_hp else {}),
        **({"farm_trial": trial} if trial else {}),
        **({"noir_faust": summary["noir_faust"]} if summary.get("noir_dyehouse") and summary.get("noir_faust") else {}),
        **({"gift_systems": summary["gift_systems"]} if summary.get("gift_systems") else {}),
        "outcome": summary.get("outcome"),
        "mode": summary.get("mode"),
        "team": summary.get("team"),
        "max_floor": summary.get("max_floor"),
        "elapsed_sec": elapsed,
        "battle_percent": (
            round(100 * fighting / elapsed, 1)
            if not settlement_only and not incomplete_timing and elapsed and 0 <= fighting <= elapsed
            else None
        ),
        "timings": {k: summary.get(k + "_total_time") for k in ("battle", "find_road", "shop", "event")},
        **({"settlement_timing": settlement} if settlement else {}),
        "slowest_battle": slowest,
        "battle_samples": len(events),
        **({"event_continuations": continuations} if continuations else {}),
        **({"battle_sample_sec": round(sum(durations), 2)} if timed else {}),
        "battle_observations": {
            k: telemetry.get(k) for k in ("defeats", "roster_reads", "roster_samples", "casualty_samples")
        },
        "stalls": stalled if events else None,
        "restarts": restarts if events and all("battle_restarts" in e for e in events) else None,
        "resources": {
            k: summary.get(k)
            for k in ("modules_before", "modules_after", "entry_starlight", "last_map_starlight", "starlight_after")
        },
        "route_fallbacks": fallback if decisions else None,
        "unconfirmed_debits": unverified if shops else None,
        **({"skill_refusals": len(refused)} if refused else {}),
        "shop_discrepancies": discrepancies,
        "decisions": decisions,
        "review": notes,
    }


def _reload_chain(run: Path, summary: dict) -> list[Path]:
    """Follow only adjacent, verified in-place handoffs. A save recovery has its own report."""
    from scripts.ops.mirror_recovery import _previous_run

    chain = []
    try:
        while (run.parent.name == "mirror_loop" and re.fullmatch(r"run_\d{8}_\d{6}", run.name)
               and summary.get("advisor_source") and not summary.get("recovery")
               and push_matches(summary)
               and summary.get("starlight_preset") == "full_3"):
            prior = _previous_run(run)
            if not prior or prior.is_symlink() or prior.name != summary["advisor_source"]:
                break
            saved = read_json(prior / "cycle_summary.json")
            beat = read_json(prior / "last_progress.json")
            floor, modules, stars = summary["start_floor"], summary["modules_before"], summary["entry_starlight"]
            landing = (run / "resume_before.png").stat().st_mtime
            end = beat["last_progress_at"]
            if (not push_matches(saved) or saved.get("outcome") != "running" or saved.get("modules_after") is not None
                    or saved.get("starlight_after") is not None
                    or any(saved.get(k) != summary[k] for k in (
                        "mode", "team", "starlight_preset", "modules_before", "entry_starlight"))
                    or type(modules) is not int or modules < 10 or modules != beat.get("modules_before")
                    or type(stars) is not int or stars < 1100
                    or type(floor) is not int or not 1 <= floor <= 15 or beat.get("floor") != floor
                    or beat.get("scene") not in ("theme_pack", "search_road", "shop")
                    or beat.get("progress_seq", 0) < 2 or beat.get("last_touch_at") != end
                    or not 0 < beat["started_at"] <= end <= landing <= end + 30):
                break
            chain.append(prior)
            run, summary = prior, saved
    except (OSError, TypeError, KeyError, ValueError):
        pass
    return chain[::-1]


def _event_handoff(run, summary, prior):
    """Validate a past event landing using its own files, independent of the current game."""
    receipt = summary["recovery"]
    if (receipt != read_json(run / "recovery.json") or receipt.get("event_stop") is not True
            or receipt.get("source") != prior.name or receipt.get("resumed_scene") != "event"
            or receipt.get("last_scene") != "event" or receipt.get("preset") != "full_3"):
        return None
    saved = read_json(prior / "cycle_summary.json")
    beat = read_json(prior / "last_progress.json")
    packet = read_json(prior / "handoff_packet.json")
    last = packet.get("last_progress") or {}
    floor = receipt["floor"]
    if (type(floor) is not int or not 1 <= floor <= 15 or summary.get("start_floor") != floor
            or saved.get("starlight_preset") != "full_3" or saved.get("stalled_scene") != "event"
            or any(saved.get(k) is not None for k in ("modules_after", "modules_consumed", "starlight_after"))
            or any(d.get("max_floor") != floor or d.get("mode") != "endless_15f"
                   or d.get("outcome") != "stuck_stale_heartbeat" for d in (saved, packet))
            or type(receipt["modules_before"]) is not int or receipt["modules_before"] < 10
            or type(receipt["entry_starlight"]) is not int or receipt["entry_starlight"] < 1100
            or not push_matches(summary) or not push_matches(saved)
            or any(d.get("mode") != "endless_15f" or d.get("team") != summary["team"]
                   or d.get("modules_before") != receipt["modules_before"]
                   or d.get("entry_starlight") != receipt["entry_starlight"] for d in (summary, saved, receipt))
            or last.get("is_stale") is not True or beat.get("scene") != "event" or not beat.get("progress_seq")
            or any(last.get(k) != beat[k] for k in ("floor", "scene", "progress_seq", "last_progress_at", "modules_before"))
            or any(receipt.get(k) != beat[k] for k in ("floor", "started_at", "last_progress_at", "modules_before"))):
        return None
    start, progress = beat["started_at"], beat["last_progress_at"]
    stop, confirmed = saved["interrupted_at"], receipt["confirmed_at"]
    landing = (run / "resume_before.png").stat().st_mtime
    resumed = read_json(run / "last_progress.json")["started_at"]
    if (not all(type(t) in (float, int) and math.isfinite(t) for t in (start, progress, stop, confirmed, resumed))
            or not 0 < start <= progress <= stop - 480 or not stop <= confirmed <= landing <= resumed <= confirmed + 30
            or stop != packet.get("timestamp") or stop != receipt.get("interrupted_at")
            or round(stop - progress, 2) != last.get("stale_sec")
            or round(confirmed - stop, 2) != receipt.get("recovery_sec")
            or round(confirmed - progress, 2) != receipt.get("gap_sec")):
        return None
    return dict(floor=floor, no_progress_sec=last["stale_sec"], recovery_sec=receipt["recovery_sec"])


def _quote_handoff(run, summary, prior):
    """Join a cancelled, unpaid quote only after proving the original shelf was restored."""
    from scripts.ops.mirror_recovery import RecoveryDenied, checkpoint

    receipt = summary["recovery"]
    if (receipt != read_json(run / "recovery.json") or receipt.get("resumed_scene") != "shop"
            or receipt.get("event_stop") or receipt.get("attempt") != 1):
        return None
    saved = read_json(prior / "cycle_summary.json")
    if (saved.get("modules_consumed") is not None or not _reload_chain(prior, saved)
            or compact_decisions(prior) != saved.get("floor_decisions")):
        return None
    try:
        original = checkpoint(prior, "endless_15f", summary["team"], "full_3")
    except RecoveryDenied:
        return None
    if (not original.get("paused_quote") or any(receipt.get(k) != v for k, v in original.items())
            or summary.get("start_floor") != original["floor"]
            or any(summary.get(k) != original[k] for k in ("mode", "team", "modules_before", "entry_starlight"))):
        return None
    # Do not infer a debit from a rejected offer or from a later shop visit.
    rows = compact_decisions(run, all_floors=True)
    if (not rows or rows[0]["floor"] != original["floor"] or not rows[0]["shops"]
            or rows[0]["shops"][0]["entry"] != original["skill_balance"]):
        return None
    beat = read_json(run / "last_progress.json")
    stop, confirmed = original["interrupted_at"], receipt["confirmed_at"]
    shelf = (run / "recover_skill_shelf.png").stat().st_mtime
    landing = (run / "resume_before.png").stat().st_mtime
    if (beat.get("modules_before") != original["modules_before"]
            or not stop <= shelf <= confirmed <= landing <= beat["started_at"] <= confirmed + 30
            or not 0 <= confirmed - stop <= 1800
            or round(confirmed - stop, 2) != receipt.get("recovery_sec")
            or round(confirmed - original["last_progress_at"], 2) != receipt.get("gap_sec")):
        return None
    return dict(floor=original["floor"], skill_balance=original["skill_balance"], recovery_sec=receipt["recovery_sec"])


def _early_denial(denied: Path, rejected: dict, floor: int, start: float, end: float, team: int) -> bool:
    """Accounting only: playback can stop the first probe before any HUD crop is taken."""
    from scripts.ops.mirror_review import replay_case

    path = denied / "review-case.json"
    review = denied / "cycle_review.json"
    if not path.is_file() or not review.is_file():
        return False
    case, report = read_json(path), read_json(review)
    return (start <= path.stat().st_mtime <= review.stat().st_mtime < end
            and case.get("run") == report.get("run") == denied.name
            and case.get("outcome") == report.get("outcome") == "recovery_denied"
            and case.get("previous_issue") == f"stuck_battle_timeout:F{floor}"
            and case.get("detail") == rejected["error_detail"]
            and case.get("expected") == "STALLED" and case.get("prior_strikes") == 1
            and case.get("battles") == [] and report.get("battle_samples") == 0
            and report.get("elapsed_sec") == 0 and report.get("mode") == "endless_15f"
            and report.get("team") == team and report.get("max_floor") is None
            and re.fullmatch(r"[0-9a-f]{40}", str(case.get("commit"))) is not None and replay_case(case))


def _retry_handoff(run, summary, prior):
    """Link a last-second retry only when two live HUD reads resolved the pending first turn."""
    from scripts.ops.mirror_recovery import RecoveryDenied, _previous_run, checkpoint

    receipt = summary["recovery"]
    denied = None
    if prior.name != receipt.get("source"):
        # A failed read can leave one diagnostic directory. Never search
        # across a dispatch, a different denial or a second interruption.
        rejected = read_json(prior / "cycle_summary.json")
        allowed = {"cycle_summary.json", "cycle_review.json", "review-case.json", "recover_battle_1.png"}
        if (rejected.get("outcome") != "recovery_denied" or rejected.get("mode") != "endless_15f"
                or rejected.get("team") != summary["team"] or rejected.get("error_detail") != "未确认同一局战斗或空闲大厅"
                or rejected.keys() - {"mode", "team", "outcome", "error_detail", "timestamp"}
                or any(p.name not in allowed or p.is_symlink() for p in prior.iterdir())):
            return None
        denied, prior = prior, _previous_run(prior)
    if (not prior or prior.is_symlink() or prior.name != summary.get("advisor_source")
            or receipt != read_json(run / "recovery.json") or receipt.get("resumed_scene") != "battle"
            or receipt.get("verified_hud") != ["WAVE 1/1", 2] or summary.get("opening_cost") != 0):
        return None
    saved = read_json(prior / "cycle_summary.json")
    if (saved.get("outcome") != "stuck_battle_timeout"
            or any(saved.get(k) is not None for k in ("modules_after", "modules_consumed", "starlight_after"))
            or saved.get("floor_decisions") != compact_decisions(prior)):
        return None
    try:
        original = checkpoint(prior, "endless_15f", summary["team"], "full_3")
    except RecoveryDenied:
        return None
    floor = original["floor"]
    confirmed = receipt["confirmed_at"]
    stop, progress = original["interrupted_at"], original["last_progress_at"]
    if (not original.get("pending_retry") or summary.get("start_floor") != floor
            or type(original["modules_before"]) is not int or original["modules_before"] < 10
            or type(original["entry_starlight"]) is not int or original["entry_starlight"] < 1100
            or any(summary.get(k) != original[k] for k in ("mode", "team", "modules_before", "entry_starlight"))
            or receipt != dict(original, confirmed_at=confirmed, resumed_scene="battle", verified_hud=["WAVE 1/1", 2],
                               gap_sec=round(confirmed - progress, 2), recovery_sec=round(confirmed - stop, 2))):
        return None
    packet = read_json(prior / "handoff_packet.json")
    beat = read_json(prior / "last_progress.json")
    before = saved["battle_events"][-1]
    after = summary.get("battle_events") or []
    resumed = read_json(run / "last_progress.json")
    if (not after or after[0].get("floor") != floor or not beat.get("progress_seq")
            or any(packet.get(k) != saved[k] for k in ("mode", "outcome", "max_floor"))
            or any(packet["last_progress"].get(k) != beat[k] for k in (
                "floor", "scene", "detail", "started_at", "progress_seq", "last_progress_at", "modules_before"))
            or any(packet["last_battle"].get(k) != before[k] for k in (
                "floor", "last_wave_turn", "unconfirmed_wave_turn", "battle_restarts", "deadline_kind"))
            or beat.get("modules_before") != original["modules_before"]
            or resumed.get("modules_before") != beat["modules_before"]):
        return None
    frames = sorted(run.glob("recover_battle_*.png"))
    if not 2 <= len(frames) <= 6 or any(
        p.name != f"recover_battle_{i}.png" or p.is_symlink() or not p.is_file()
        for i, p in enumerate(frames, 1)
    ):
        return None
    stamps = [p.stat().st_mtime for p in frames]
    landing = (run / "resume_before.png").stat().st_mtime
    if (not 0 < original["started_at"] <= progress <= stop <= packet["timestamp"] <= stamps[0]
            or stamps != sorted(stamps) or not stamps[-2] < stamps[-1] <= confirmed <= landing
            or not landing <= resumed["started_at"] <= confirmed + 30 or confirmed - stop > 1800):
        return None
    timing = dict(floor=floor, pack=original["confirmed_pack"], recovery_sec=receipt["recovery_sec"])
    if denied:
        shot = denied / "recover_battle_1.png"
        stop_time = (denied / "cycle_summary.json").stat().st_mtime
        if not packet["timestamp"] <= stop_time < stamps[0]:
            return None
        if shot.exists():
            if not packet["timestamp"] <= shot.stat().st_mtime <= stop_time:
                return None
        elif not _early_denial(denied, rejected, floor, stop_time, stamps[0], summary["team"]):
            return None
        timing["denied_run"] = denied.name
    return prior, timing


def _retired_summary(run: Path) -> dict:
    """A verified reload may have retired a recovery before the final cost field was written."""
    saved = read_json(run / "cycle_summary.json")
    log = run.with_suffix(".log")
    if (saved.get("outcome") == "running" and "opening_cost" not in saved
            and (saved.get("recovery") or {}).get("fusion_stop") is True and saved.get("advisor_source")
            and push_matches(saved, exact=True) and not log.is_symlink() and log.is_file()):
        text = log.read_text(encoding="utf-8")
        prefix = (f"[RECOVERY] restored advisor history from {saved['advisor_source']}\n"
                  f"[CYCLE_START] mode=endless_15f team={saved['team']} preset=full_3 opening_cost=0 "
                  f"gift_systems={'+'.join(saved['gift_systems'])} observe_gift=False "
                  f"modules_before={saved['modules_before']} max_minutes=")
        if text.count("[CYCLE_START]") == 1 and text.count(prefix) == 1:
            return dict(saved, opening_cost=0)
    return saved


def _archived_modules(path):
    """Offline crop only. Never initialize a game window for a historical report."""
    import numpy as np
    from PIL import Image

    from module.ocr import ocr
    from scripts.ops.mirror_recovery import upright_digits

    with Image.open(path) as shot:
        if shot.size != (2560, 1440):
            return None
        digits = upright_digits(ocr.engine, np.asarray(shot.crop((876, 1250, 963, 1310)).convert("RGB")))
        return int(digits) if digits and digits.isdecimal() else None


def _converted_before_return(run, prior, summary, saved):
    """A short, evidenced lobby conversion may join reports only. No restoration or credit."""
    receipt = summary["recovery"]
    first, last = saved["modules_after"], summary["modules_before"]
    log = run.with_suffix(".log")
    frames = [prior/"lobby_after.png", run/"lobby_before.png", run/"recover_lobby.png"]
    try:
        if (type(first) is not int or type(last) is not int or not 10 <= first < last
                or prior != run.parent/receipt["source"] or "landing_modules" in receipt
                or receipt.get("last_scene") != "extreme_battle" or saved["max_floor"] != 15
                or any(p.is_symlink() or not p.is_file() for p in (*frames, log, run/"last_progress.json"))):
            return False
        live = read_json(run/"last_progress.json")
        stop, menu = saved["interrupted_at"], receipt["menu_verified_at"]
        a, b, c = (p.stat().st_mtime for p in frames)
        if (live.get("modules_before") != last or not stop <= a < b < c <= menu <= receipt["confirmed_at"]
                <= live["started_at"] <= stop + 300):
            return False
        with log.open(encoding="utf-8") as stream:
            text = stream.read(65536)
        check = re.findall(r"^\[PRE_CHECK\] modules=(\d+) stamina=(\d+)/(\d+) min_modules=\d+$", text, re.M)
        before = re.fullmatch(r"(\d+)/(\d+)", saved["stamina_after"])
        if (not before or len(check) != 1 or int(check[0][0]) != last or before[2] != check[0][2]
                or not 0 <= int(check[0][1]) + 20*(last-first) - int(before[1]) <= 1
                or not 0 <= text.find("开始执行 体力换饼") < text.find("结束执行 体力换饼") < text.find("[PRE_CHECK]")):
            return False
        return [_archived_modules(path) for path in frames] == [first, last, last]
    except (AttributeError, ImportError, OSError, ValueError, TypeError, KeyError, RuntimeError):
        return False


def _review_history(run, summary):
    """Keep resumed attempts separate from uninterrupted code reloads and the final settlement."""
    from scripts.ops.mirror_recovery import _previous_run

    if summary.get("mode") == "farm_hard":
        return farm_history(run, summary), []
    from scripts.ops.mirror_endurance import previous_segment

    reloads = _reload_chain(run, summary)
    earlier = []
    try:
        if reloads:
            run = reloads[0]
            summary = _retired_summary(run)
        while (run.parent.name == "mirror_loop" and re.fullmatch(r"run_\d{8}_\d{6}", run.name)
               and summary.get("starlight_preset") == "full_3"):
            chain = _reload_chain(run, summary)
            if chain:
                earlier.extend((p, None) for p in reversed(chain))
                run = chain[0]
                summary = _retired_summary(run)
            if (not (summary.get("recovery") or {}).get("pending_retry")
                    and (matched := previous_segment(run, summary, review_conversion=_converted_before_return))):
                earlier.append((matched, None))
                run = matched
                summary = read_json(run / "cycle_summary.json")
                continue
            if not summary.get("recovery"):
                break
            prior = _previous_run(run)
            if not prior or prior.is_symlink():
                break
            receipt = summary["recovery"]
            if receipt.get("resumed_scene") == "theme_pack":
                from scripts.ops.mirror_pack_cutoff import review_handoff

                timing = review_handoff(run, summary, prior)
            elif receipt.get("fusion_stop") is True:
                link = fusion_history(run, summary)
                if not link:
                    break
                prior, timing = link
            elif receipt.get("landing_source") and ("paid_shop_balance" in receipt or receipt.get("timeout_shop_slots")):
                link = shop_history(run, summary)
                if not link:
                    break
                prior, timing = link
            elif summary["recovery"].get("pending_retry") is True:
                link = _retry_handoff(run, summary, prior)
                if not link:
                    break
                prior, timing = link
            elif summary.get("advisor_source") == prior.name:
                timing = (_quote_handoff(run, summary, prior) if summary["recovery"].get("paused_quote")
                          else _event_handoff(run, summary, prior))
            else:
                break
            if not timing:
                break
            earlier.append((prior, timing))
            run = prior
            summary = read_json(run / "cycle_summary.json")
    except (OSError, TypeError, KeyError, AttributeError, ValueError):
        pass
    return earlier[::-1], reloads


def _reload_segment(run: Path) -> dict:
    """Keep observations from a retired process separate from this run's settlement."""
    saved = read_json(run / "cycle_summary.json")
    beat = read_json(run / "last_progress.json")
    data = analyze(saved, compact_decisions(run, all_floors=True))
    segment = dict(run=run.name, through_floor=beat["floor"], **{
        k: data[k] for k in ("decisions", "route_fallbacks", "shop_discrepancies", "unconfirmed_debits")
    })
    for field in ("core_gifts", "high_floor_clashes"):
        if field in data:
            segment[field] = data[field]
    if saved.get("battle_events"):
        segment.update({k: data[k] for k in ("battle_samples", "slowest_battle", "stalls", "restarts")})
        if "battle_sample_sec" in data:
            segment["battle_sample_sec"] = data["battle_sample_sec"]
        # A cycle deadline or stale screen is not necessarily a single-fight timeout.
        if all(type(e.get("deadline_reached")) is bool for e in saved["battle_events"]):
            segment["battle_deadlines_reached"] = sum(e["deadline_reached"] for e in saved["battle_events"])
    else:
        # Legacy heartbeats retain only a suffix. Neither the first visible
        # fight nor the longest visible one is necessarily the first/longest overall.
        segment["recent_dispatches"] = [
            {"floor": t["floor"], "seconds": t["duration_sec"]}
            for t in beat.get("recent_transitions", [])
            if t.get("scene") in ("battle", "extreme_battle")
            and type(t.get("duration_sec")) in (int, float) and 0 < t["duration_sec"] < math.inf
        ]
    turns = turn_evidence(run.with_suffix(".log"))
    if turns:
        segment["turn_evidence"] = {str(f): bucket for f, bucket in turns.items()}
    return segment


def _review_sources(run_dir: Path) -> list | None:
    """Check the local files that affect decisions, turn evidence and settlement timing."""
    names = ("cycle_summary.json", "floor_decisions.json", "last_progress.json", "reward_offer.png",
             "reward_pending_total.png", "verified_reward.png", "lobby_after.png", "resume_before.png",
             "recovery.json", "handoff_packet.json", "recover_initial.png", "unverified_after.png",
             "skill_refusal_choice_frame.png", "skill_refusal_quote_frame.png", "recover_lobby.png",
             "lobby_before.png", "recover_menu.png", "recover_dialog.png", "recover_after.png",
             "recover_map.png", "verified_opening.png", "stuck_watchdog.png", "unverified_receipt.png",
             "starlight_entry.png", "hollow_controls_空洞.png", "hollow_assignment_空洞.png",
             "hollow_roster_verified.png", "recover_drive.png")
    stamps = []
    for path in [run_dir.with_suffix(".log"), *(run_dir / name for name in names),
                 *sorted(run_dir.glob("recover_battle_*.png")), *sorted(run_dir.glob("recover_skill_*.png"))]:
        try:
            s = path.stat()
        except FileNotFoundError:
            continue
        except OSError:
            return None
        stamps.append((path.name, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    return stamps


def _all_review_sources(run_dir, chain):
    stamps = _review_sources(run_dir)
    if stamps is None:
        return None
    for prior in chain:
        earlier = _review_sources(prior)
        if earlier is None:
            return None
        stamps.append((prior.name, earlier))
    return stamps


def _review_key(summary, sources, report):
    # JSON normalizes integer keys to strings when the child writes the summary.
    data = json.loads(json.dumps([summary, sources, report]))
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _linked_evidence(parts: list[dict]) -> dict:
    """Summarize verified handoffs once. Only the final segment owns settlement and resources."""
    rows = [row for part in parts for row in part["decisions"]]
    shops = [shop for row in rows for shop in row["shops"]]
    charges = [shop[k] for shop in shops for k in DEBIT_KINDS if k in shop]
    fighting = [p for p in parts if not (p.get("shop_stop") or {}).get("charge_bonus")
                and not (p.get("settlement_only") and not p.get("battle_samples"))]
    missing = [p["run"] for p in fighting if not p.get("battle_samples")]
    result = {
        "segments": len(parts),
        "battle_samples": sum(p.get("battle_samples", 0) for p in parts),
        "without_battle_samples": missing,
        "pack_screens": sum(r["pack_screens"] for r in rows) if rows else None,
        "refresh_recommendations": sum(r["refresh_recommendations"] for r in rows) if rows else None,
        "routes": sum(r["routes"] for r in rows) if rows else None,
        "route_fallbacks": sum(r["fallbacks"] for r in rows) if rows else None,
        "confirmed_debits": ({"count": sum(c["count"] for c in charges),
                              "spent": sum(c["spent"] for c in charges)} if shops else None),
        "unconfirmed_debits": sum(p.get("unconfirmed_debits") or 0 for p in parts) if shops else None,
        "shop_discrepancies": [dict(gap, run=p["run"]) for p in parts for gap in p["shop_discrepancies"]],
    }
    # Only the segment that actually saw the named grant can own it.
    # A duplicated record on both sides of a handoff is ambiguous.
    boss_grants = {}
    for part in parts:
        for row in part["decisions"]:
            if row.get("boss_reward"):
                boss_grants.setdefault(row["floor"], []).append(
                    dict(run=part["run"], floor=row["floor"], **row["boss_reward"]))
    unique = [claims[0] for claims in boss_grants.values() if len(claims) == 1]
    if unique:
        result["boss_rewards"] = unique
    observed = [part["high_floor_clashes"] for part in parts if part.get("high_floor_clashes")]
    if observed:
        fields = dict.fromkeys(key for row in observed for key in row)
        result["high_floor_clashes"] = {key: sum(row.get(key, 0) for row in observed) for key in fields}
        result["segments_with_clashes"] = len(observed)
    if fighting and not missing and all("battle_sample_sec" in p for p in fighting):
        result["battle_sample_sec"] = round(sum(p["battle_sample_sec"] for p in fighting), 2)
    for key in ("stalls", "restarts"):
        values = [p.get(key) for p in fighting]
        result[key] = sum(values) if not missing and all(type(v) is int and v >= 0 for v in values) else None
    if parts and (cores := parts[-1].get("core_gifts")):
        # A resumed advisor inherits names, never receipts. Attribute each prompt
        # to its original visit and exclude earlier runs of the legacy loadout.
        receipts = {name: [] for name in cores}
        for part in parts:
            if not part.get("core_gifts"):
                continue
            for row in part["decisions"]:
                for visit, shop in enumerate(row["shops"], 1):
                    for prompt in shop.get("fusion_prompts") or []:
                        name = prompt.get("gift") if isinstance(prompt, dict) else None
                        if isinstance(name, str) and name in receipts:
                            receipts[name].append(dict(run=part["run"], floor=row["floor"], visit=visit))
        result["core_receipts"] = receipts
    # The old controller saw turn 1 only once. The new one started at
    # turn 2, so neither controller's local counter includes this retry.
    crossings = sum("battle_stop" in part for part in parts)
    if crossings:
        result["cross_segment_restarts"] = crossings
        if result["restarts"] is not None:
            result["restarts"] += crossings

    # A legacy heartbeat may only contain the tail of a battle. Do not
    # count it as a separate fight, or let it displace timed dispatches.
    slowest = {}
    titles = {}
    for part in parts:
        for row in part["decisions"]:
            pick, exit_info = row.get("last_pack"), row.get("pack_exit")
            if not pick and not exit_info:
                continue
            title = exit_info.get("title") if isinstance(exit_info, dict) else None
            verified = (isinstance(title, str) and title.strip().lower() not in ("", "unknown")
                        and exit_info.get("left_screen") is True and isinstance(pick, dict)
                        and pick.get("refresh") is False and pick.get("candidate") == title)
            titles[row["floor"]] = title if verified else None
        fight = part.get("slowest_battle") or {}
        seconds = fight.get("elapsed_sec")
        floor = fight.get("floor")
        if (type(seconds) in (int, float) and slowest.get("elapsed_sec", 0) < seconds < math.inf
                and type(floor) is int and 1 <= floor <= 15):
            slowest = dict(fight, run=part["run"], pack_title=titles.get(floor))
    result["slowest_battle"] = slowest or None
    return result


def _victory_tail(summary: dict, prior: Path) -> bool:
    """An already linked hard-stop fight may end on its last animation. No credit or input."""
    receipt = summary.get("recovery")
    if (not isinstance(receipt, dict) or receipt.get("final_victory") is not True
            or receipt.get("source") != prior.name or receipt.get("resumed_scene") != "battle"
            or receipt.get("last_scene") != "extreme_battle" or receipt.get("floor") != 15
            or any(receipt.get(k) for k in ("pending_retry", "defeat_retry", "cycle_playback"))
            or summary.get("max_floor") != 15 or summary.get("battle_events") != []):
        return False
    telemetry = summary.get("telemetry")
    if not isinstance(telemetry, dict):
        return False
    counts = (summary.get("battle_total_time"), telemetry.get("battles_count"), telemetry.get("extreme_battles_count"))
    if any(type(n) not in (float, int) or n != 0 for n in counts):
        return False
    marker = receipt.get("last_wave_turn")
    saved = read_json(prior / "cycle_summary.json")
    fights = saved.get("battle_events")
    if (saved.get("outcome") != "stuck_battle_timeout" or saved.get("modules_after") is not None
            or not isinstance(fights, list) or not fights
            or not isinstance(fights[-1], dict) or not valid_marker(marker) or marker[0] != marker[1]):
        return False
    last = fights[-1]
    return (last.get("floor") == 15 and last.get("last_wave_turn") == marker and not last.get("exit_scene")
            and last.get("deadline_kind") == "hard_limit" and valid_battle_budget(last)
            and last.get("attempt_advances", 0) >= 2)


def review_cycle(run_dir: Path, summary: dict, *, reuse: bool = False) -> dict:
    """A supervisor may predate its child. Keep the child's review when the evidence still matches."""
    if summary.get("outcome") in (None, "running", "stopped_low_modules", "lobby_ocr_failed"):
        return {}
    try:
        dest = run_dir / "cycle_review.json"
        earlier, chain = _review_history(run_dir, summary)
        evidence = [p for p, _ in earlier] + chain
        evidence.extend(p.parent / t["denied_run"] for p, t in earlier if t and "denied_run" in t)
        evidence.extend(p.parent / name for p, t in earlier if t for name in t.get("entrance_checks", []))
        sources = _all_review_sources(run_dir, evidence)
        receipt = summary.get("recovery") or {}
        settlement_only = bool(receipt.get("settlement_only") is True and not summary.get("battle_events"))
        if receipt.get("final_victory"):
            settlement_only = bool(sources is not None and earlier and not chain and summary.get("mode") == "endless_15f"
                                   and _victory_tail(summary, earlier[-1][0]))
        previous = read_json(dest)
        if reuse and sources is not None and previous.get("run") == run_dir.name:
            key = previous.get("review_key")
            body = {k: v for k, v in previous.items() if k != "review_key"}
            if (key and body.get("settlement_only", False) is settlement_only
                    and (not evidence or "linked_evidence" in body)
                    and (not evidence or not body.get("core_gifts")
                         or "core_receipts" in body["linked_evidence"])
                    and isinstance(body.get("review"), list) and body.get("outcome") == summary["outcome"]
                    and key == _review_key(summary, sources, body)):
                return previous
        data = analyze(summary, compact_decisions(run_dir, all_floors=True),
                       settlement=settlement_timing(run_dir, summary), settlement_only=settlement_only)
        report = {"run": run_dir.name, **data}
        if settlement_only:
            report["settlement_only"] = True
        if earlier:
            try:
                parts = []
                for p, timing in earlier:
                    part = _reload_segment(p)
                    if timing and timing.get("farm_pause"):
                        part["farm_pause"] = timing
                    elif timing and "entrance_checks" in timing:
                        part["shop_stop"] = timing
                        message = (f"第 {timing['floor']} 层商店最后一次进展到续局相隔 "
                                   f"{timing['last_progress_to_resume_sec']} 秒，期间的入口核验不计作战斗。")
                        if timing.get("unattributed_drop"):
                            message += f"经费减少 {timing['unattributed_drop']}，用途未确认，未计入已核实支出。"
                        if "fusion_pause_sec" in timing:
                            message += (f"合成暂停画面至续接 {timing['fusion_pause_sec']} 秒，"
                                        f"原店经费 {timing['paid_balance']}，不重复统计扣款。")
                        report["review"].append(message)
                    elif timing and "pack_left" in timing:
                        part["pack_stop"] = timing
                        report["review"].append(
                            f"十四层苦难已确认，十五层选包中断 {timing['recovery_sec']:.2f} 秒后接回，"
                            f"剩余刷新 {timing['pack_left']}/5。中断期间不计战斗或战败重试。")
                    elif timing and "pack" in timing:
                        part["battle_stop"] = timing
                    elif timing:
                        part["skill_stop" if "skill_balance" in timing else "event_stop"] = timing
                    parts.append(part)
                report["before_recovery"] = parts
                gaps = [part["event_stop"] for part in parts if "event_stop" in part]
                if gaps:
                    stalled = sum(g["no_progress_sec"] for g in gaps)
                    recovery = sum(g["recovery_sec"] for g in gaps)
                    report["review"].append(
                        f"本局此前发生 {len(gaps)} 次事件超时，未记录进展共 {stalled:.2f} 秒，"
                        f"从中断到确认续接共 {recovery:.2f} 秒。以上时间未计入本段。"
                    )
                for part in parts:
                    if stop := part.get("battle_stop"):
                        report["review"].append(
                            f"第 {stop['floor']} 层「{stop['pack']}」中断 {stop['recovery_sec']:.2f} 秒后，"
                            "连续两帧确认重试已进入第 2 回合，跨段重试计 1 次。"
                        )
                    if stop := part.get("skill_stop"):
                        report["review"].append(
                            f"第 {stop['floor']} 层技能替换未提交，{stop['recovery_sec']:.2f} 秒后回到原店，"
                            f"余额仍为 {stop['skill_balance']}。"
                        )
            except (TypeError, ValueError, OSError, AttributeError, KeyError) as exc:
                logging.warning("无法核实中断前的记录，保留后续战报 %s", exc)
                sources = None
        if chain:
            try:
                report["before_reload"] = [_reload_segment(prior) for prior in chain]
            except (TypeError, ValueError, OSError, AttributeError, KeyError) as exc:
                logging.warning("无法核实换版前战报，仅保留当前段 %s", exc)
                sources = None
        if summary.get("mode") == "endless_15f" and summary.get("max_floor") == 15:
            from scripts.ops.mirror_endurance import final_fights, wave_review

            segments = []
            if sources is not None:
                segments = [read_json(p / "cycle_summary.json") for p, _ in earlier]
                segments.extend(read_json(p / "cycle_summary.json") for p in chain)
            fights = final_fights([*segments, summary])
            if replays := sum(e.get("map_replay") is True for e in fights):
                report["final_map_replays"] = replays
                report["review"].append(f"十五层回图后从首波重打 {replays} 次，和战败重试分开统计。")
            waves = wave_review(fights)
            if waves:
                report["final_waves"] = waves
                report["final_restarts"] = sum(e.get("battle_restarts") or 0 for e in fights)
                for wave, sample in waves.items():
                    report["review"].append(
                        f"十五层 {wave} 波，{sample['boards']} 个可读回合，绝对劣势 "
                        f"{sample['hopeless']}/{sample['slots']} 槽，拼点 E.G.O 确认装填 {sample['loaded']}，"
                        f"转好 {sample['favorable']}，仍劣势 {sample['still_bad']}，未知 {sample['unknown']}。")
                    if sample.get("risk_pairs"):
                        report["review"].append(
                            f"{wave} 波，初判绝对劣势后同一头像次回合净掉血 "
                            f"{sample['risk_lower']}/{sample['risk_pairs']}，其中降至 80 血以内 {sample['risk_critical']} 次。")
                    for board in sample.get("frontline", []):
                        before = board["entry_hp"]
                        after = board.get("after_two_hp")
                        follow = f"两回合后可见 {len(after)} 人" if after else "两回合后无同次可核画面"
                        report["review"].append(
                            f"第 {board['attempt']} 次挑战，{wave} 波首次可核为第 {board['first_turn']} 回合，"
                            f"在场 {len(before)} 人，{follow}。在场数不含后备，不能直接当作阵亡数。")
        turns = turn_evidence(run_dir.with_suffix(".log"))
        if turns:
            report["turn_evidence"] = {str(f): b for f, b in turns.items()}
            for floor, bucket in turns.items():
                if blocked := bucket.get("blocked_before_submit"):
                    report["review"].append(f"第 {floor} 层有 {blocked} 次连线未就绪，未发回车。")
                if failed := bucket.get("unconfirmed_submissions"):
                    report["review"].append(
                        f"第 {floor} 层提交后 {failed} 次未确认离开选牌界面，"
                        f"其中 {bucket['unconfirmed_after_ego']} 次记录了 E.G.O 调整。"
                    )
                if bucket["reassignments"]:
                    report["review"].append(
                        f"第 {floor} 层同回合重新选牌 {bucket['reassignments']} 次，"
                        f"其中 {bucket['after_ego']} 次紧跟 E.G.O 操作。"
                    )
        if (sources is not None and (earlier, chain) == _review_history(run_dir, summary)
                and sources == _all_review_sources(run_dir, evidence)):
            if evidence:
                parts = [*report.get("before_recovery", []), *report.get("before_reload", []), report]
                linked = report["linked_evidence"] = _linked_evidence(parts)
                for grant in linked.get("boss_rewards", []):
                    if grant["run"] != run_dir.name:
                        report["review"].append(
                            f"前段第 {grant['floor']} 层「{grant['pack']}」确认首领奖励「{grant['gift']}」。")
                if "core_receipts" in linked:
                    counts = "、".join(f"{name} {len(rows)} 次" for name, rows in linked["core_receipts"].items())
                    report["review"].append(f"已核实的双体系各段合成回执共计{counts}。战斗触发需另验。")
                if summary.get("mode") == "farm_hard" and report.get("before_recovery"):
                    openings = [p["farm_pause"] for p in parts[:-1] if "farm_pause" in p]
                    quotes = [p["skill_stop"] for p in parts[:-1] if "skill_stop" in p]
                    seconds = sum(row["runner_sec"] for row in openings + quotes)
                    linked["runner_elapsed_sec"] = round(seconds + data["elapsed_sec"], 2)
                    if openings:
                        linked["interrupted_openings"] = len(openings)
                        linked["daily_exp_modules"] = sum(row["daily_exp_modules"] for row in openings)
                        report["review"].append(
                            f"困五各段脚本共 {linked['runner_elapsed_sec']} 秒，首回合中断 {len(openings)} 次，"
                            f"期间经验本扣除 {linked['daily_exp_modules']} 模块，单独核算。"
                        )
                    if quotes:
                        linked["skill_recovery_sec"] = round(sum(t["recovery_sec"] for t in quotes), 2)
                        report["review"].append(
                            f"困五各段脚本共 {linked['runner_elapsed_sec']} 秒。取消报价未扣款，"
                            "续接与脚本计时有重叠，不重复相加。"
                        )
                    window = farm_window(evidence[0], run_dir, summary)
                else:
                    window = observed_window(evidence[0], run_dir, summary)
                if window:
                    linked["observed_window_sec"] = window
                    label = "结算大厅" if summary.get("outcome") == "completed" else "战败后回到大厅"
                    report["review"].append(f"开局心跳到{label}共 {window} 秒，包含中断。本次运行段单独计时。")
                if "battle_sample_sec" in linked:
                    report["review"].append(
                        f"合并 {linked['battle_samples']} 段战斗计时，共 {linked['battle_sample_sec']} 秒。"
                    )
                slow = linked["slowest_battle"]
                if slow:
                    notes = f"接续共 {len(parts)} 段，已记录的战斗中第 {slow['floor']} 层最慢，用时 {slow['elapsed_sec']} 秒。"
                    if linked["without_battle_samples"]:
                        notes += "部分时段缺少逐战记录，未计入比较。"
                    report["review"].append(notes)
            report["review_key"] = _review_key(summary, sources, report)
        if previous != report:
            write_json(dest, report)
        return report
    except (TypeError, ValueError, OSError, AttributeError, KeyError) as exc:
        logging.warning("无法生成本局复盘，保留原始战报 %s: %s", run_dir.name, exc)
        return {}


def _receipt_dialog(items, size, *, pending_total=False):
    """The award overlay has one central OK button above the background claim button."""
    w, h = size
    if w <= 0 or h <= 0:
        return False
    required = {
        "探索完成": (300, 175, 650, 330),
        "获得奖励": (1100, 400, 1460, 605),
        "确认": (1190, 860, 1410, 1020),
    }
    if pending_total:
        required.update({"总进度": (330, 900, 620, 1020), "100%": (330, 1020, 620, 1150)})
    seen = set()
    for item in items:
        text = item["text"].replace(" ", "")
        if any(token in text for token in ("取消", "放弃", "是否", "狂气", "购买")):
            return False
        x, y = item["cx"] * 2560 / w, item["cy"] * 1440 / h
        # A visible but inconsistent total must never fall through to the
        # animation case, even when OCR confidence is low.
        if pending_total and 1860 <= x <= 2210 and 900 <= y <= 1040 and text:
            return False
        if text not in required:
            continue
        x1, y1, x2, y2 = required[text]
        if text in seen or (item.get("score") or 0) < 0.85 or not (x1 <= x <= x2 and y1 <= y <= y2):
            return False
        seen.add(text)
    return seen == required.keys()


def receipt_balance(items, size, entry):
    """The confirmed award screen shows both signed net starlight and the resulting balance."""
    if type(entry) is not int or entry < 0 or not _receipt_dialog(items, size):
        return None
    w, h = size
    delta, remaining = [], []
    for item in items:
        if (item.get("score") or 0) < 0.75:
            continue
        x, y = item["cx"] * 2560 / w, item["cy"] * 1440 / h
        text = item["text"].replace(" ", "").replace("−", "-")
        if 2070 <= x <= 2290 and 565 <= y <= 748 and re.fullmatch(r"[+-]?[0-9]{1,5}", text):
            delta.append(int(text))
        if 1860 <= x <= 2210 and 900 <= y <= 1040 and re.fullmatch(r"=(?:[0-9]{1,5}|[1-9][0-9]?,[0-9]{3})", text):
            remaining.append(int(text[1:].replace(",", "")))
    if len(delta) == len(remaining) == 1 and entry + delta[0] == remaining[0]:
        return remaining[0]
    return None


def capture_receipt(mirror, run_dir, shot) -> bool:
    """Verify the read-only dialog. Record a balance only after reconciling both figures."""
    if shot is None:
        return False
    try:
        from scripts.ops.inspect_screen import _run_ocr_on_image

        items = _run_ocr_on_image(shot, quiet=False)
        if mirror.entry_starlight is None:
            # A reward carried over from a previous run has no starting balance.
            return _receipt_dialog(items, shot.size)
        amount = receipt_balance(items, shot.size, mirror.entry_starlight)
        if amount is None:
            # A full clear can already show the read-only award overlay while
            # the right panel is still counting up. Keep the frame for review,
            # without treating the animated number as an actual payment.
            if not _receipt_dialog(items, shot.size, pending_total=True):
                # Keep the disputed frame for review. It is never consumed
                # by the credit or recovery readers as a valid receipt.
                if not (run_dir / "unverified_receipt.png").exists():
                    shot.save(run_dir / "unverified_receipt.png")
                return False
            shot.save(run_dir / "reward_pending_total.png")
            # Even a nonzero counter can still be animating. Keep the next
            # ordinary frame for diagnosis below the boost threshold too.
            # No extra input, balance credit or retry is authorized here.
            if (getattr(mirror, "observe_offer", None) and type(mirror.entry_starlight) is int
                    and 30 <= mirror.entry_starlight < 1100
                    and (mirror.entry_starlight >= 850 or getattr(mirror, "floor", None) == 5)):
                mirror._awaiting_farm_total = True
            return True
        existing = getattr(mirror, "confirmed_starlight", None)
        if existing is not None:
            return existing == amount
        shot.save(run_dir / "verified_reward.png")
        mirror.confirmed_starlight = amount
        return True
    except Exception as exc:
        logging.warning("本局星芒到账未能存证 %s", exc)
        return False


def capture_delayed_total(mirror, run_dir, shot):
    if shot is None or not getattr(mirror, "_awaiting_farm_total", False):
        return
    mirror._awaiting_farm_total = False
    try:
        shot.save(run_dir / "reward_after_receipt.png")
    except (AttributeError, OSError, ValueError) as exc:
        logging.warning("无法保留奖励后的星芒画面 %s", exc)


def _offer_notes(offers):
    """Summarize observed vetoes once per floor. Never infer a veto from the eventual purchase."""
    from collections import Counter

    from module.expert.noir_route import track_offer

    causes = {
        "unsafe_floor": "不在安全楼层", "final_only": "仅末层优先", "outside_route": "超出目标楼层",
        "rule_unknown": "缺少对应规则", "unsafe_battle": "高危不可摧毁硬币",
        "no_clear": "缺少本层胜例", "no_shield": "未核实第一类永动机",
        "funds_unknown": "首领前预算未知", "funds_low": "首领前预算不足",
        "core_seen": "已见成品", "pair_seen": "已见配方两件材料", "history_risk": "历史风险拦截",
        "revive": "优先复活", "lower_score": "加分后仍未胜出",
    }
    counts = Counter()
    for offer in offers:
        floor, checks = offer.get("floor"), offer.get("noir_checks")
        if type(floor) is not int or not 6 <= floor <= 15 or not isinstance(checks, dict):
            continue
        for name, reason in checks.items():
            if isinstance(reason, str) and reason in causes and track_offer(name):
                counts[floor, name, reason] += 1
    return [f"第 {floor} 层「{name}」未采用专属加分 {n} 次，{causes[reason]}。"
            for (floor, name, reason), n in counts.items()]
