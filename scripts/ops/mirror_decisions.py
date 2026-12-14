"""Per-run evidence for decisions before combat. Never infer purchases from a balance delta alone."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from scripts.ops.mirror_state import read_json, write_json

FILE = "floor_decisions.json"
RECOVERY_KINDS = ("party_heal", "single_revive")
DEBIT_KINDS = ("purchase", "enhance", "keyword_refresh", "normal_refresh", "skill_replacement", *RECOVERY_KINDS)


def _balance(value):
    return value if type(value) is int and 0 <= value <= 99999 else None


class DecisionLedger:
    """Flush after each decision so even a killed runner has its own partial record."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / FILE
        self.floors: dict[int, dict] = {}
        self._save()

    def _save(self):
        try:
            floors = list(self.floors.values())
            write_json(self.path, {"run": self.path.parent.name, "version": 1, "floors": floors,
                                   "recent": _compact(floors)})
        except (OSError, ValueError, TypeError) as exc:
            logging.warning("镜牢决策记录未能保存: %s", exc)

    def record(self, floor, action, **fields):
        if type(floor) is not int or not 1 <= floor <= 15:
            return
        row = self.floors.setdefault(floor, {"floor": floor, "packs": [], "routes": [], "shops": []})
        if action == "pack":
            row["packs"].append(fields)
            row["packs"] = row["packs"][-12:]
        elif action == "pack_exit":
            row["pack_exit"] = fields
        elif action == "route":
            row["routes"].append(fields)
            row["routes"] = row["routes"][-24:]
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
            if action == "shop_close":
                visit.update(exit=_balance(fields["amount"]), returned=True)
            elif action == "fusion_prompt":
                # A prompt is not a debit or proof that the chosen recipe was produced.
                prompt = {key: fields.get(key) for key in ("method", "recipe", "gift")}
                visit.setdefault("fusion_prompts", []).append(prompt)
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
            elif action in DEBIT_KINDS:
                before, after = _balance(fields.get("before")), _balance(fields.get("after"))
                quote = fields.get("quote") if action in ("normal_refresh", "keyword_refresh", "enhance", *RECOVERY_KINDS) else None
                if (action in ("normal_refresh", "keyword_refresh") and fields.get("shelf_changed") is True
                        and _balance(quote) == 0 and before is not None and after == before):
                    key = "free_keyword_refreshes" if action == "keyword_refresh" else "free_refreshes"
                    visit[key] = visit.get(key, 0) + 1
                elif (before is not None and after is not None and before > after
                      and ((quote is None and action not in RECOVERY_KINDS) or _balance(quote) == before - after)):
                    visit["debits"].append({"kind": action, "before": before, "after": after,
                                            "cost": before - after, "gift": str(fields.get("gift") or "")[:40],
                                            "selection": fields.get("selection")})
                else:
                    visit["unconfirmed"] += 1
                    # An unchanged shelf balance can mean a missed input. Keep
                    # evidence separate from charges, even if the visit reconciles.
                    attempt = {"kind": action, "before": before, "after": after}
                    if quote is not None:
                        attempt["quote"] = _balance(quote)
                    if action == "normal_refresh" or (action == "keyword_refresh" and quote == 0):
                        attempt["shelf_changed"] = fields.get("shelf_changed") is True
                    if action == "purchase" and fields.get("gift"):
                        attempt["gift"] = str(fields["gift"])[:40]
                    attempts = visit.setdefault("unconfirmed_actions", [])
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
    """A costly win is still a win. Use only same-team, same-floor shop evidence."""
    if run_dir.parent.name != "mirror_loop" or team not in (1, 2):
        return {}
    try:
        runs = sorted(p for p in run_dir.parent.glob("run_*") if p.name < run_dir.name
                      and re.fullmatch(r"run_\d{8}_\d{6}", p.name) and not p.is_symlink())
    except OSError:
        return {}
    costs = {}
    for prior in runs[-48:]:
        summary = read_json(prior / "cycle_summary.json")
        if (summary.get("mode") != "endless_15f" or summary.get("team") != team
                or summary.get("starlight_preset") != "full_3"):
            continue
        for row in compact_decisions(prior, all_floors=True):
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
    return costs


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
            # Route order only. A map seen after rewards cannot fill a battle's missing post_alive
            # or stand in for a shop decision's independent second read.
            if any("map_alive" in r for r in routes):
                entry["route_rosters"] = [
                    n if type(n) is int and 1 <= n <= 12 else None for n in (r.get("map_alive") for r in routes)
                ]
            for shop in row["shops"]:
                visit = {k: shop[k] for k in ("entry", "exit", "returned", "unconfirmed")}
                if shop.get("unconfirmed_actions"):
                    visit["unconfirmed_actions"] = shop["unconfirmed_actions"]
                for key in ("free_refreshes", "free_keyword_refreshes"):
                    if shop.get(key):
                        visit[key] = shop[key]
                if shop.get("fusion_prompts"):
                    visit["fusion_prompts"] = shop["fusion_prompts"]
                if shop.get("skill_refusal"):
                    visit["skill_refusal"] = shop["skill_refusal"]
                tracked = 0
                for action in DEBIT_KINDS:
                    charges = [d["cost"] for d in shop["debits"] if d["kind"] == action]
                    if charges or action in ("purchase", "enhance"):
                        visit[action] = {"count": len(charges), "spent": sum(charges)}
                        tracked += sum(charges)
                if visit["returned"] and _balance(visit["entry"]) is not None and _balance(visit["exit"]) is not None:
                    # Positive residuals can include sales. Negative ones do not prove a purchase.
                    visit["unattributed_delta"] = visit["exit"] - visit["entry"] + tracked
                entry["shops"].append(visit)
            result.append(entry)
        except (KeyError, AttributeError, ValueError, TypeError, IndexError):
            continue
    return result
