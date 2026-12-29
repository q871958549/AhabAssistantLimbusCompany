"""Per-run evidence for decisions before combat. Never infer purchases from a balance delta alone."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

from module.expert.battle_evidence import valid_battle_budget
from scripts.ops.mirror_state import read_json, write_json
from scripts.ops.mirror_teams import push_matches

FILE = "floor_decisions.json"
RECOVERY_KINDS = ("party_heal", "single_revive")
DEBIT_KINDS = ("purchase", "enhance", "keyword_refresh", "normal_refresh", "skill_replacement", *RECOVERY_KINDS)


def _balance(value):
    return value if type(value) is int and 0 <= value <= 99999 else None


def _upgrade_readings(folder: Path, floor: int, visit: int, samples: list, *, skipped: bool = False,
                      followup: bool = False) -> list[dict]:
    """Retain only the amount strip of existing frames, never a new screenshot or a debit."""
    result = []
    for index, (state, image) in enumerate(samples[:3]):
        item = {"state": state}
        result.append(item)
        if image is None:
            continue
        try:
            if not 720 <= image.height <= 1440 or abs(image.width / image.height - 16 / 9) > .02:
                continue
            roi = tuple(round(x * image.height / 1440) for x in (1800, 130, 2260, 280))
            data = io.BytesIO()
            image.crop(roi).convert("L").save(data, format="PNG")
            prefix = "upgrade_followup" if followup else "upgrade_skip" if skipped else "upgrade"
            path = folder / f"{prefix}_f{floor}_visit{visit}_{index}.png"
            with path.open("xb") as out:
                out.write(data.getvalue())
            item["header"] = path.name
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logging.warning("无法保存强化余额局部画面 %s", exc)
    return result


def _party_offer(folder: Path, floor: int, index: int, frame) -> dict:
    """Keep only the quote and second-row button when recovery is uncertain."""
    if getattr(frame, "size", None) != (2560, 1440):
        return {}
    path = folder / f"recovery_f{floor}_visit{index}_offer.png"
    try:
        data = io.BytesIO()
        frame.crop((2180, 518, 2454, 773)).convert("L").save(data, format="PNG")
        with path.open("xb") as stream:
            stream.write(data.getvalue())
        return {"offer": path.name}
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        logging.warning("无法留存全队恢复报价 %s", exc)
        return {}


def _shelf_gap(folder: Path, floor: int, index: int, visit: dict, sample: tuple | None, last) -> dict | None:
    """Preserve a clean chain's unexplained drop, without labeling it an upgrade."""
    if (not isinstance(sample, tuple) or len(sample) != 3 or sample[0] is not visit or visit.get("unconfirmed") != 0
            or _balance(sample[1]) is None or sample[2] is None or last is None or last is sample[2]):
        return None
    amount = _balance(visit.get("entry"))
    end = _balance(visit.get("exit"))
    for item in visit.get("debits", ()):
        before, after = _balance(item.get("before")), _balance(item.get("after"))
        if (before is None or after is None or before != amount or after >= before
                or before - after != item.get("cost") or item.get("kind") == "enhance"):
            return None
        amount = after
    if amount is None or end is None or end >= amount:
        return None
    first = sample[1]
    stage = "before" if first == end else "after" if first == amount else "mixed"
    images = {}
    for label, frame in (("entry", sample[2]), ("exit", last)):
        try:
            if not 720 <= frame.height <= 1440 or abs(frame.width/frame.height - 16/9) > .02:
                continue
            # Shelf my_money_bbox at 1440p. No inventory, profile or cursor history.
            box = tuple(round(x * frame.height / 1440) for x in (1142, 227, 1315, 321))
            data = io.BytesIO()
            frame.crop(box).convert("L").save(data, format="PNG")
            path = folder / f"balance_f{floor}_visit{index}_{label}.png"
            with path.open("xb") as out:
                out.write(data.getvalue())
            images[label] = path.name
        except (OSError, TypeError, ValueError, AttributeError) as exc:
            logging.warning("无法留存货架余额局部图 %s", exc)
    return dict(posted=amount, upgrade_entry=first, exit=end, stage=stage, images=images)


def _unnamed_purchase(folder: Path, floor: int, visit: int, index: int, frames: tuple) -> dict:
    """Two small existing nameplates at most, no new screenshot or inferred name."""
    images = {}
    if index > 2:
        return images
    for i, (label, box) in enumerate((("offer", (672, 715, 1019, 879)), ("receipt", (628, 840, 1016, 964)))):
        try:
            frame = frames[i]
            if frame is None or frame.size != (2560, 1440) or (i and frame is frames[0]):
                continue
            data = io.BytesIO()
            frame.crop(box).convert("L").save(data, format="PNG")
            path = folder / f"item_f{floor}_visit{visit}_{index}_{label}.png"
            with path.open("xb") as stream:
                stream.write(data.getvalue())
            images[label] = path.name
        except (OSError, ValueError, TypeError, AttributeError, IndexError) as exc:
            logging.warning("未能保存未具名饰品局部图 %s", exc)
    return images


def _missing_purchase_panel(folder: Path, floor: int, visit: int, fields: dict) -> dict:
    """Keep the existing shelf and two checks. No purchase was submitted here."""
    images = {}
    result = dict(before=_balance(fields.get("before")), source=fields["source"],
                  candidate=[round(float(value)) for value in fields["candidate"]], images=images)
    seen = set()
    for label in ("shelf", "first", "second"):
        frame = fields.get(label)
        if frame is None or id(frame) in seen:
            continue
        seen.add(id(frame))
        try:
            if not 720 <= frame.height <= 1440 or abs(frame.width / frame.height - 16 / 9) > .02:
                continue
            # Currency, item panel and shelf. Omit team portraits and window controls.
            box = tuple(round(v * frame.height / 1440) for v in (560, 148, 2440, 1140))
            data = io.BytesIO()
            frame.crop(box).convert("L").save(data, format="PNG", compress_level=2)
            path = folder / f"shelf_f{floor}_visit{visit}_{label}.png"
            with path.open("xb") as stream:
                stream.write(data.getvalue())
            images[label] = path.name
        except (OSError, TypeError, AttributeError, ValueError) as exc:
            logging.warning("购买页局部画面未保存 %s", exc)
    return result


class DecisionLedger:
    """Flush after each decision so even a killed runner has its own partial record."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / FILE
        self.floors: dict[int, dict] = {}
        self.last_keyword_target: str | None = None
        self._save()

    def _save(self):
        try:
            floors = list(self.floors.values())
            write_json(self.path, {"run": self.path.parent.name, "version": 1, "floors": floors,
                                   "recent": _compact(floors)})
        except (OSError, ValueError, TypeError) as exc:
            logging.warning("镜牢决策记录未能保存: %s", exc)

    def prior_noir_final(self, name: str) -> tuple[str, dict, int] | None:
        """Same session, latest Noir final only. Historical evidence never resumes a game."""
        import time

        from module.expert.noir_route import FOREST_CORES
        from scripts.ops.mirror_credit import archived_push_clear, push_clear_candidate
        from scripts.ops.mirror_endurance import continues_after_event
        from scripts.ops.mirror_recovery import current_game_start

        folder = self.path.parent
        if folder.parent.name != "mirror_loop" or not re.fullmatch(r"run_\d{8}_\d{6}", folder.name):
            return None
        try:
            # A later loss, incomplete record or changed team must not revive an older success.
            dirs = sorted(p for p in folder.parent.glob("run_*") if p.name < folder.name
                          and re.fullmatch(r"run_\d{8}_\d{6}", p.name))
            for prior in reversed(dirs[-48:]):
                if prior.is_symlink() or (prior / "cycle_summary.json").is_symlink():
                    return None
                summary = read_json(prior / "cycle_summary.json")
                if not summary:
                    return None
                if summary.get("max_floor") != 15:
                    continue
                if ((prior / FILE).is_symlink() or summary.get("team") != 3
                        or not push_clear_candidate(summary) or not isinstance(summary.get("owned_gifts"), list)
                        or not FOREST_CORES.issubset(summary["owned_gifts"])):
                    return None
                rows = compact_decisions(prior, all_floors=True)
                if not rows or rows[-1]["floor"] != 15 or _picked_title(rows[-1]) != name:
                    return None
                row = rows[-1]
                route = row.get("last_route") or {}
                if (row != summary["floor_decisions"][-1] or route.get("path") != ["boss"]
                        or route.get("enter_clicked") is not True or route.get("map_alive") != 12):
                    return None
                fights = [e for e in summary["battle_events"] if e["floor"] == 15]
                if (not fights or fights[0].get("after_battle_event") or any(e.get("map_replay") for e in fights)
                        or not all(valid_battle_budget(e) and e.get("verified_advances", 0) > 0
                                   and e.get("battle_restarts") == 0 and e.get("stalled") is False
                                   and not e.get("interrupted_by") and e.get("outcome") != "defeat"
                                   for e in fights)
                        or not all(continues_after_event(a, b) for a, b in zip(fights, fights[1:]))):
                    return None
                bars = [bar for e in fights for bar in e.get("wave_rosters", ())]
                if (any(e["last_wave_turn"][1] != 3 for e in fights)
                        or fights[-1]["last_wave_turn"][:2] != [3, 3] or {r["wave"] for r in bars} != {1, 2, 3}
                        or any(r["first_visible"] != 7 or r["last_visible"] != 7 for r in bars)):
                    return None
                started = current_game_start()
                if (started and archived_push_clear(prior, summary, dict(start=started, end=time.time()))
                        and current_game_start() == started):
                    from scripts.ops.trial_replay import final_enemy_level

                    levels = final_enemy_level(prior, summary, rows)
                    if levels is not None and current_game_start() == started:
                        return prior.name, summary["trial_ledger"], levels
                return None
        except (KeyError, TypeError, ValueError, AttributeError, IndexError, OSError, RuntimeError) as exc:
            logging.warning("上次末层战报不完整，保留原选包判断 %s", exc)
        return None

    def confirmed_boss_pack(self, floor):
        row = self.floors.get(floor) or {}
        return _boss_pack(row) if 11 <= floor <= 15 else None

    def record(self, floor, action, **fields):
        if type(floor) is not int or not 1 <= floor <= 15:
            return
        row = self.floors.setdefault(floor, {"floor": floor, "packs": [], "routes": [], "shops": []})
        if action == "pack":
            row["packs"].append(fields)
            row["packs"] = row["packs"][-12:]
        elif action == "trial_levels":
            values = fields.get("levels")
            if ("enemy_levels" not in row and isinstance(values, list) and len(values) == 2
                    and all(type(n) is int and n in (1, 2) for n in values) and floor < 15):
                row["enemy_levels"] = values.copy()
            else:
                row["enemy_levels"] = []
        elif action == "pack_exit":
            row["pack_exit"] = fields
        elif action == "route":
            row["routes"].append(fields)
            row["routes"] = row["routes"][-24:]
        elif action == "boss_reward" and row["routes"]:
            from module.expert.boss_rewards import DROPS

            pack, gift = fields.get("pack"), fields.get("gift")
            if pack in DROPS and DROPS[pack] == gift and self.confirmed_boss_pack(floor) == pack:
                row.setdefault("boss_reward", dict(pack=pack, gift=gift))
        elif action == "node_guard":
            status = fields.get("status")
            if status not in ("avoided", "warning", "unknown", "unconfirmed"):
                return
            counts = row.setdefault("entry_checks", {})
            counts[status] = counts.get(status, 0) + 1
        elif action == "boss_balance" and row["routes"]:
            last = row["routes"][-1]
            if last.get("path") != ["boss"] or last.get("enter_clicked") is not True:
                return
            last.update(post_funds=_balance(fields.get("balance")), post_alive=fields.get("alive"))
        elif action == "route_click" and row["routes"]:
            row["routes"][-1]["enter_clicked"] = fields["clicked"]
        elif action == "shop_open":
            row["shops"].append({"entry": _balance(fields["amount"]), "exit": None,
                                 "returned": False, "debits": [], "unconfirmed": 0})
            row["shops"] = row["shops"][-8:]
        elif not row["shops"] or row["shops"][-1]["returned"]:
            return
        else:
            visit = row["shops"][-1]
            if action == "empty_s1":
                index = fields.get("sinner")
                if type(index) is int and 0 <= index < 12:
                    visit["empty_s1"] = sorted(set(visit.get("empty_s1", [])) | {index})
            elif action == "shop_close":
                visit.update(exit=_balance(fields["amount"]), returned=True)
                gap = _shelf_gap(self.path.parent, floor, len(row["shops"]), visit,
                                 fields.get("upgrade_entry"), fields.get("exit_frame"))
                if gap:
                    visit["balance_gap"] = gap
                if visit.get("keyword_requests") and visit["exit"] is not None:
                    self.last_keyword_target = visit["keyword_requests"][-1]
            elif action == "inventory_core":
                if fields.get("gift") == "第一类永动机":
                    visit["inventory_cores"] = ["第一类永动机"]
            elif action == "fusion_prompt":
                # A prompt is not a debit or proof that the chosen recipe was produced.
                prompt = {key: fields.get(key) for key in ("method", "recipe", "gift")}
                visit.setdefault("fusion_prompts", []).append(prompt)
            elif action == "missing_panel" and "missing_panel" not in visit:
                visit["missing_panel"] = _missing_purchase_panel(self.path.parent, floor, len(row["shops"]), fields)
            elif action == "skill_refusal":
                # Preserve the one unresolved operation required by the resume check.
                # This exception ends the run, so retain at most one pair of frames.
                visit["unconfirmed"] += 1
                refusal = {key: fields.get(key) for key in ("reason", "slot", "before", "offer")}
                visit["skill_refusal"] = refusal
                for key in ("choice_frame", "quote_frame"):
                    frame = fields.get(key)
                    if frame is None:
                        continue
                    path = self.path.parent / f"skill_refusal_{key}.png"
                    try:
                        frame.save(path)
                        refusal[key] = path.name
                    except (OSError, ValueError, TypeError, AttributeError) as exc:
                        logging.warning("技能报价画面未保存 %s", exc)
            elif (action == "party_check" and "party_check" not in visit
                  and fields.get("state") in ("no_quote", "no_result", "not_sent", "unreadable", "mismatch")):
                visit["party_check"] = dict(state=fields["state"], before=_balance(fields.get("before")),
                                            quote=_balance(fields.get("quote")), shelf=_balance(fields.get("shelf")),
                                            result=fields.get("result") is True,
                                            images=_party_offer(self.path.parent, floor, len(row["shops"]), fields.get("frame")))
            elif action == "upgrade_reserve" and "upgrade_reserve" not in visit:
                before, quote, reserve = (_balance(fields.get(k)) for k in ("before", "quote", "reserve"))
                if (before and quote and reserve and 0 <= before - quote < reserve <= before):
                    visit["upgrade_reserve"] = dict(before=before, quote=quote, reserve=reserve)
            elif (action == "upgrade_blocked" and "upgrade_blocked" not in visit
                  and fields.get("reason") in ("button_refused", "confirm_missing", "confirm_refused")):
                visit["upgrade_blocked"] = dict(reason=fields["reason"], before=_balance(fields.get("before")),
                                                 quote=_balance(fields.get("quote")))
            elif (action == "upgrade_skip" and "upgrade_skip" not in visit
                  and fields.get("reason") in ("balance", "quote")):
                visit["upgrade_skip"] = dict(reason=fields["reason"], selection=fields.get("selection"),
                    headers=_upgrade_readings(self.path.parent, floor, len(row["shops"]), fields["samples"], skipped=True))
            elif action == "upgrade_followup" and "upgrade_followup" not in visit:
                # Only attach a later quote to a confirmed enhancement in this open shop.
                last = visit["debits"][-1] if visit["debits"] else {}
                verified = _balance(fields.get("verified"))
                current, quote = _balance(fields.get("read")), _balance(fields.get("quote"))
                same = fields.get("same_gift")
                if (verified is None or last.get("kind") != "enhance" or last.get("after") != verified
                        or type(same) is not bool or (same and last.get("selection") != fields.get("selection"))
                        or (current == verified and quote is not None)):
                    return
                reason = "balance" if current is None else "conflict" if current != verified else "quote"
                visit["upgrade_followup"] = dict(
                    stage="same_gift" if same else "next_gift", reason=reason, confirmed_balance=verified,
                    read_balance=current, quote=quote, selection=fields.get("selection"),
                    headers=_upgrade_readings(self.path.parent, floor, len(row["shops"]),
                                              fields.get("samples") or [], followup=True))
            elif action in DEBIT_KINDS:
                before, after = _balance(fields.get("before")), _balance(fields.get("after"))
                quote = fields.get("quote") if action in ("normal_refresh", "keyword_refresh", "enhance", *RECOVERY_KINDS) else None
                # Record only the requested keyword tied to a verified roll,
                # never the presence or acquisition of a corresponding gift.
                choice = fields.get("selection")
                if (action == "keyword_refresh" and isinstance(choice, dict)
                        and choice.get("requested_system") in ("bleed", "charge", "tremor", "pierce")):
                    from module.expert.gift_routes import confirmed_keyword_roll

                    if confirmed_keyword_roll(before, after, quote, fields.get("shelf_changed")):
                        visit.setdefault("keyword_requests", []).append(choice["requested_system"])
                if (action in ("normal_refresh", "keyword_refresh") and fields.get("shelf_changed") is True
                        and _balance(quote) == 0 and before is not None and after == before):
                    key = "free_keyword_refreshes" if action == "keyword_refresh" else "free_refreshes"
                    visit[key] = visit.get(key, 0) + 1
                elif (before is not None and after is not None and before > after
                      # A rejected shelf observation cannot be rescued by a matching number.
                      and not (action == "normal_refresh" and fields.get("shelf_changed") is False)
                      and ((quote is None and action not in RECOVERY_KINDS) or _balance(quote) == before - after)):
                    visit["debits"].append({"kind": action, "before": before, "after": after,
                                            "cost": before - after, "gift": str(fields.get("gift") or "")[:40],
                                            "selection": fields.get("selection")})
                    if action == "purchase" and not fields.get("gift") and fields.get("purchase_frames"):
                        missing = visit.setdefault("unnamed_purchases", [])
                        images = _unnamed_purchase(self.path.parent, floor, len(row["shops"]), len(missing) + 1,
                                                   fields["purchase_frames"])
                        missing.append(dict(before=before, after=after, cost=before - after, images=images))
                else:
                    visit["unconfirmed"] += 1
                    # An unchanged shelf balance can mean a missed input. Keep
                    # evidence separate from charges, even if the visit reconciles.
                    attempt = {"kind": action, "before": before, "after": after}
                    if quote is not None:
                        attempt["quote"] = _balance(quote)
                    if action == "normal_refresh" or (action == "keyword_refresh" and quote == 0):
                        attempt["shelf_changed"] = fields.get("shelf_changed") is True
                    if action == "normal_refresh" and isinstance(choice, dict) and "balances" in choice:
                        attempt["refresh_check"] = choice
                    if action == "purchase" and fields.get("gift"):
                        attempt["gift"] = str(fields["gift"])[:40]
                    attempts = visit.setdefault("unconfirmed_actions", [])
                    if (action == "enhance" and fields.get("upgrade_samples")
                            and not any("upgrade_readings" in a for a in attempts)):
                        attempt["upgrade_readings"] = _upgrade_readings(
                            self.path.parent, floor, len(row["shops"]), fields["upgrade_samples"])
                    attempts.append(attempt)
                    del attempts[:-12]
        self._save()


def compact_decisions(run_dir: Path, *, all_floors: bool = False) -> list[dict]:
    """Only the current directory can supply evidence. Missing balances remain unknown."""
    raw = read_json(run_dir / FILE)
    if raw.get("run") != run_dir.name or raw.get("version") != 1 or not isinstance(raw.get("floors"), list):
        return []
    return _compact(raw["floors"], all_floors=all_floors)


def recent_mass_revives(run_dir: Path, team: int) -> dict[tuple[int, str], int]:
    return recent_pack_history(run_dir, team)[0]


def _picked_title(row):
    pick, exit_info = row.get("last_pack"), row.get("pack_exit")
    if not isinstance(pick, dict) or not isinstance(exit_info, dict):
        return None
    name = exit_info.get("title")
    if (pick.get("refresh") is False and exit_info.get("left_screen") is True
            and isinstance(name, str) and name == pick.get("candidate") and name == name.strip()
            and 1 < len(name) < 48 and name.lower() not in ("unknown", "未知")):
        return name
    return None


def _boss_pack(row):
    routes, packs = row.get("routes"), row.get("packs")
    if not routes or not packs or routes[-1].get("path") != ["boss"] or routes[-1].get("enter_clicked") is not True:
        return None
    return _picked_title(dict(last_pack=packs[-1], pack_exit=row.get("pack_exit")))


def _resumed_shop_title(run, summary, floor):
    """Only link a verified pre-battle shop continuation to its original card."""
    from scripts.ops.mirror_recovery import RecoveryDenied, checkpoint

    receipt = summary.get("recovery")
    source = summary.get("advisor_source")
    if (not isinstance(receipt, dict) or receipt.get("resumed_scene") != "shop"
            or not isinstance(source, str) or not re.fullmatch(r"run_\d{8}_\d{6}", source)
            or source >= run.name or receipt.get("source") != source or receipt.get("floor") != floor
            or summary.get("start_floor") != floor or receipt != read_json(run / "recovery.json")):
        return None
    prior = run.parent / source
    if prior.is_symlink():
        return None
    saved = read_json(prior / "cycle_summary.json")
    if (saved.get("outcome") != "exception:SkillQuoteRejected" or not isinstance(saved.get("battle_events"), list)
            or any(not isinstance(e, dict) or e.get("floor") == floor for e in saved["battle_events"])):
        return None
    try:
        original = checkpoint(prior, "endless_15f", summary["team"], "full_3")
    except (RecoveryDenied, KeyError, ValueError, TypeError, AttributeError):
        return None
    if (original.get("last_scene") == "shop" and original.get("entry_starlight") == summary.get("entry_starlight")
            and all(receipt.get(k) == v for k, v in original.items())):
        return original.get("confirmed_pack")
    return None


def _record_pack_retries(history, run, summary, rows, *, long_pack_floors=None):
    events = summary.get("battle_events")
    if (summary.get("outcome") in (None, "running") or not isinstance(events, list)
            or any(not isinstance(e, dict) or type(e.get("floor")) is not int for e in events)):
        return
    picks = {r["floor"]: _picked_title(r) for r in rows}
    for row in rows:
        floor = row["floor"]
        if floor < 11:
            continue
        last = row.get("last_route")
        # Legacy resumed shops sometimes have only a direction; the
        # matching recovery receipt below remains necessary in that case.
        if (last and ("path" in last or last.get("direction") is None)
                and (last.get("path") != ["boss"] or last.get("enter_clicked") is not True)):
            continue
        fights = [e for e in events if e["floor"] == floor]
        if not fights or not all(type(e.get("verified_advances")) is int and e["verified_advances"] > 0
                                 and type(e.get("battle_restarts")) is int and valid_battle_budget(e)
                                 for e in fights):
            continue
        title = picks[floor]
        if not row.get("last_pack") and not row.get("pack_exit"):
            title = _resumed_shop_title(run, summary, floor)
        if not title:
            continue
        key = floor, title
        retries = sum(e["battle_restarts"] for e in fights)
        # Distinguish actual spend of the 30-minute battle budget from a
        # timeout elsewhere in the run. A long battle is not a recorded loss.
        if (long_pack_floors is not None and summary.get("outcome") == "stuck_battle_timeout"
                and summary.get("max_floor") == floor and picks[floor] == title
                and events[-1] is fights[-1] and fights[-1].get("deadline_kind") == "hard_limit"
                and fights[-1]["battle_restarts"] > 0 and not fights[-1].get("exit_scene")
                and type(fights[-1].get("elapsed_sec")) in (int, float)
                and 1800 <= fights[-1]["elapsed_sec"] < float("inf")):
            long_pack_floors.add(key)
        # A timeout alone is not a defeat. A neutral alternative must have
        # reached the next floor with no retry, not just reported a victory.
        if retries >= 2 or any(e["battle_restarts"] and e.get("deadline_kind") == "hard_limit" for e in fights):
            history[key] = retries
        elif (not retries and picks.get(floor + 1) and type(summary.get("max_floor")) is int
              and summary["max_floor"] > floor
              and all(e.get("stalled") is False and not e.get("interrupted_by") for e in fights)):
            history[key] = 0
            if long_pack_floors is not None:
                long_pack_floors.discard(key)
        elif retries:
            history.pop(key, None)


def recent_pack_history(
    run_dir: Path, team: int, *, long_pack_floors: set[tuple[int, str]] | None = None,
    proven_reruns: set[tuple[int, str]] | None = None,
    final_event_timeouts: set[str] | None = None,
) -> tuple[dict[tuple[int, str], int], dict[tuple[int, str], int]]:
    """Collect verified shop costs and battle retries in the same pass over recent runs."""
    if run_dir.parent.name != "mirror_loop" or type(team) is not int or team not in (1, 2, 3):
        return {}, {}
    try:
        runs = sorted(p for p in run_dir.parent.glob("run_*") if p.name < run_dir.name
                      and re.fullmatch(r"run_\d{8}_\d{6}", p.name) and not p.is_symlink())
    except OSError:
        return {}, {}
    costs, history = {}, {}
    # Handoffs and entrance checks can separate adjacent floor observations
    # by more than 48 directories. Keep the original window for other signals.
    recent = set(runs[-48:])
    for prior in runs[-96:] if long_pack_floors is not None else runs[-48:]:
        summary = read_json(prior / "cycle_summary.json")
        if (summary.get("mode") != "endless_15f" or type(summary.get("team")) is not int or summary.get("team") != team
                or (team == 3 and not push_matches(summary)) or summary.get("starlight_preset") != "full_3"):
            continue
        rows = compact_decisions(prior, all_floors=True)
        _record_pack_retries(history if prior in recent else {}, prior, summary, rows,
                             long_pack_floors=long_pack_floors)
        if prior not in recent:
            continue
        if final_event_timeouts is not None and team == 3 and rows and rows[-1].get("floor") == 15:
            from module.expert.noir_route import pack_key
            from scripts.ops.mirror_endurance import exhausted_final_events

            row = rows[-1]
            route, title = row.get("last_route") or {}, _picked_title(row)
            if title and route.get("path") == ["boss"] and route.get("enter_clicked") is True:
                key_name = pack_key(title)
                final_event_timeouts.discard(key_name)
                events = summary.get("battle_events")
                if (summary.get("outcome") == "stuck_battle_timeout" and summary.get("max_floor") == 15
                        and isinstance(events, list) and events and all(isinstance(e, dict) for e in events)
                        and events[-1].get("floor") == 15):
                    start = next(i for i, e in enumerate(events) if e.get("floor") == 15)
                    if exhausted_final_events(events[start:]):
                        final_event_timeouts.add(key_name)
        if proven_reruns is not None and team == 3:
            for row in rows:
                floor, title = row["floor"], _picked_title(row)
                if not (6 <= floor <= 9 and title == "WARP快车谋杀案复刻"):
                    continue
                key = floor, title
                proven_reruns.discard(key)
                last = row.get("last_route") or {}
                events = [e for e in summary.get("battle_events") or [] if e.get("floor") == floor]
                if (last.get("path") == ["boss"] and last.get("enter_clicked") is True and events
                        and any(r["floor"] == floor + 1 and _picked_title(r) for r in rows)
                        and all(e.get("battle_restarts") == 0 and e.get("stalled") is False
                                and not e.get("interrupted_by") and e.get("outcome") != "defeat"
                                and valid_battle_budget(e) for e in events)):
                    proven_reruns.add(key)
        for row in rows:
            choice, exited = row.get("last_pack"), row.get("pack_exit")
            if (row["floor"] < 11 or not isinstance(choice, dict) or not isinstance(exited, dict)
                    or choice.get("refresh") is not False or exited.get("left_screen") is not True):
                continue
            title = exited.get("title")
            counts = row.get("route_rosters") or []
            shops = row["shops"]
            if (not isinstance(title, str) or title.lower() in ("", "unknown") or title != choice.get("candidate")
                    or len(counts) < 3 or counts[0] != 12 or counts[-1] != 12 or None in counts
                    or len(shops) != 1 or shops[0].get("returned") is not True):
                continue
            key = row["floor"], title
            receipt = shops[0].get("single_revive")
            lost = 12 - min(counts)
            if lost >= 9 and receipt == {"count": lost, "spent": lost * 100}:
                costs[key] = receipt["spent"]
            elif lost == 0 and not receipt and not shops[0].get("unconfirmed"):
                costs.pop(key, None)
    return costs, history


def _compact(floors: list[dict], *, all_floors: bool = False) -> list[dict]:
    result = []
    for row in (floors if all_floors else floors[-3:]):
        try:
            floor = row["floor"]
            if type(floor) is not int or not 1 <= floor <= 15:
                continue
            packs, routes = row["packs"], row["routes"]
            entry = {"floor": floor, "pack_screens": len(packs),
                     "refresh_recommendations": sum(p["refresh"] is True for p in packs),
                     "last_pack": packs[-1] if packs else None,
                     "pack_exit": row.get("pack_exit"), "routes": len(routes),
                     "fallbacks": sum(r["direction"] is None for r in routes),
                     "last_route": routes[-1] if routes else None, "shops": []}
            if "enemy_levels" in row:
                entry["enemy_levels"] = row["enemy_levels"]
            if row.get("entry_checks"):
                entry["entry_checks"] = row["entry_checks"]
            if row.get("boss_reward") and routes and floor >= 11:
                from module.expert.boss_rewards import DROPS

                pack = _boss_pack(row)
                if pack in DROPS and row["boss_reward"] == dict(pack=pack, gift=DROPS[pack]):
                    entry["boss_reward"] = row["boss_reward"]
            offers = [{k: p[k] for k in ("candidate", "left", "refresh", "pack_funds", "noir_goal", "noir_checks")
                       if k in p} for p in packs if p.get("noir_checks")]
            if offers:
                entry["noir_offers"] = offers
            # Route order only. A map seen after rewards cannot fill a battle's missing post_alive
            # or stand in for a shop decision's independent second read.
            if any("map_alive" in r for r in routes):
                entry["route_rosters"] = [
                    n if type(n) is int and 1 <= n <= 12 else None for n in (r.get("map_alive") for r in routes)
                ]
            if any("grand_welcome_seen" in r for r in routes):
                # A map-to-map change includes rewards. It cannot prove which skill generated it.
                entry["route_pride"] = []
                for route in routes:
                    sins = route.get("map_sins")
                    n = sins.get("pride") if isinstance(sins, dict) else None
                    entry["route_pride"].append(n if type(n) is int and 0 <= n <= 9 else None)
            for shop in row["shops"]:
                visit = {k: shop[k] for k in ("entry", "exit", "returned", "unconfirmed")}
                if shop.get("unconfirmed_actions"):
                    visit["unconfirmed_actions"] = shop["unconfirmed_actions"]
                for key in ("free_refreshes", "free_keyword_refreshes", "keyword_requests", "empty_s1", "inventory_cores"):
                    if shop.get(key):
                        visit[key] = shop[key]
                if shop.get("fusion_prompts"):
                    visit["fusion_prompts"] = shop["fusion_prompts"]
                if shop.get("skill_refusal"):
                    visit["skill_refusal"] = shop["skill_refusal"]
                if shop.get("missing_panel"):
                    visit["missing_panel"] = shop["missing_panel"]
                for key in ("upgrade_skip", "upgrade_followup", "upgrade_reserve", "unnamed_purchases",
                            "upgrade_blocked", "balance_gap", "party_check"):
                    if shop.get(key):
                        visit[key] = shop[key]
                tracked = 0
                for action in DEBIT_KINDS:
                    charges = [d["cost"] for d in shop["debits"] if d["kind"] == action]
                    if charges or action in ("purchase", "enhance"):
                        visit[action] = {"count": len(charges), "spent": sum(charges)}
                        if action == "normal_refresh":
                            late = sum(d["kind"] == action and isinstance(d.get("selection"), dict)
                                       and d["selection"].get("state") == "confirmed" for d in shop["debits"])
                            if late:
                                visit[action]["delayed"] = late
                        tracked += sum(charges)
                if visit["returned"] and _balance(visit["entry"]) is not None and _balance(visit["exit"]) is not None:
                    # Positive residuals can include sales. Negative ones do not prove a purchase.
                    visit["unattributed_delta"] = visit["exit"] - visit["entry"] + tracked
                entry["shops"].append(visit)
            result.append(entry)
        except (KeyError, AttributeError, ValueError, TypeError, IndexError):
            continue
    return result


def recent_farm_boss_costs(run_dir: Path, team: int) -> set[tuple[int, str]]:
    """A timed-out replay with one confirmed boss restart costs time, not a defeat.

    Only observe the matching full formation. A later first-pass, paid clear
    of this same pack retires the hint. Recovery tails cannot invent a title.
    """
    if type(team) is not int or team not in (1, 2) or not re.fullmatch(r"farm_\d{8}_\d{6}", run_dir.name):
        return set()
    formation, systems = (3, ["charge", "tremor"]) if team == 1 else (2, ["bleed", "charge"])
    costs = set()
    try:
        prior = sorted(
            p
            for p in run_dir.parent.glob("farm_*")
            if p.name < run_dir.name and re.fullmatch(r"farm_\d{8}_\d{6}", p.name) and not p.is_symlink() and p.is_dir()
        )
    except OSError:
        return costs
    for folder in prior[-48:]:
        path = folder / "cycle_summary.json"
        s = read_json(path) if not path.is_symlink() else {}
        if (
            s.get("mode") != "farm_hard"
            or s.get("starlight_preset") != "value"
            or s.get("team") != team
            or s.get("farm_policy") not in ("dual-v3", "dual-v4")
            or s.get("formation_number") != formation
            or s.get("gift_systems") != systems
            or s.get("max_floor") != 5
            or s.get("outcome") not in ("stuck_battle_timeout", "completed")
        ):
            continue
        try:
            row, event = s["floor_decisions"][-1], s["battle_events"][-1]
            title = _picked_title(row)
            if (
                not title
                or row["floor"] != 5
                or row["last_route"].get("path") != ["boss"]
                or row["last_route"].get("enter_clicked") is not True
                or event["floor"] != 5
                or not valid_battle_budget(event)
                or event.get("interrupted_by")
                or type(event["verified_advances"]) is not int
                or event["verified_advances"] <= 0
                or type(event["battle_restarts"]) is not int
                or type(event["elapsed_sec"]) not in (int, float)
            ):
                continue
            if (
                s["outcome"] == "stuck_battle_timeout"
                and event["deadline_kind"] == "hard_limit"
                and event["battle_restarts"] > 0
                and not event.get("exit_scene")
                and 1800 <= event["elapsed_sec"] < float("inf")
            ):
                costs.add((5, title))
            elif (
                s["outcome"] == "completed"
                and event["battle_restarts"] == 0
                and event["deadline_reached"] is False
                and event["stalled"] is False
                and event["exit_scene"] in ("mirror_map", "reward_card", "gift_card")
                and 0 < event["elapsed_sec"] < 1800
                and type(s["modules_before"]) is int
                and type(s["modules_after"]) is int
                and 0 <= s["modules_after"] < s["modules_before"]
            ):
                costs.discard((5, title))
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            continue
    return costs
