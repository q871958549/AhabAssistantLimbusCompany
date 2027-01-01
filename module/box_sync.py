"""Visual BOX receipts, monotone roster updates and a durable coalescing queue."""

from __future__ import annotations

import json
import re
import time
import uuid
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from module.expert.team_data import _atomic_write_json, _roster_lock, save_roster
from module.state_store import StateStore

WEEK = 7 * 86400
Json = dict[str, Any]


@dataclass(frozen=True)
class Reading:
    item_id: str
    level: int | None
    uptie: int

    def valid(self) -> bool:
        if not re.fullmatch(r"[12](?:0[1-9]|1[0-2])(?:0[1-9]|[1-9][0-9])", self.item_id):
            return False
        if type(self.uptie) is not int or not 1 <= self.uptie <= 4:
            return False
        if self.item_id.startswith("2"):
            return self.level is None
        return type(self.level) is int and 1 <= self.level <= 100


def same_pair(first: Reading | None, second: Reading | None) -> bool:
    return first is not None and first.valid() and first == second


def needs_detail(
    note: Json, level: int | None, full: bool, now: float, *, border: int | None = None, fresh_title: bool = False
) -> bool:
    age = now - float(note.get("visual_at") or 0)
    if not note.get("visual_at") or age < 0 or level is None or note.get("level") != level:
        return True
    if (full or age >= WEEK) and not fresh_title:
        return True
    # Only the old maximum-tier shortcut is safe without an observed ornament.
    return note.get("uptie") != (border if border is not None else 4)


def _strict(path: Path) -> Json:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("本地记录格式错误")
    return data


def merge_verified(store: StateStore, readings: Iterable[Reading], names: dict[str, str] | None = None) -> Json:
    """Called only after independently matching frames and a verified return to the lobby."""
    groups: dict[str, set[Reading]] = defaultdict(set)
    for r in readings:
        groups[r.item_id].add(r)
    rejected = []
    changed = 0
    accepted = []
    now = time.time()
    path = store.account_roster
    with _roster_lock(path):
        data = _strict(path)
        for key in ("identity_notes", "ego_notes", "teams"):
            if not isinstance(data.get(key, {}), dict):
                raise ValueError("名册格式异常")
        for key in ("owned_identities", "owned_egos"):
            if not isinstance(data.get(key, []), list):
                raise ValueError("持有记录格式异常")
        for k, group in groups.items():
            row = next(iter(group))
            if len(group) != 1 or not row.valid():
                rejected.append(k)
                continue
            ego = k.startswith("2")
            notes = data.setdefault("ego_notes" if ego else "identity_notes", {})
            old = notes.get(k, {})
            fields = {"uptie": row.uptie}
            if not ego:
                fields["level"] = row.level
            if not isinstance(old, dict) or any(
                old.get(f) is not None and (type(old[f]) is not int or old[f] > v) for f, v in fields.items()
            ):
                rejected.append(k)
                continue
            owner = data.setdefault("owned_egos" if ego else "owned_identities", [])
            if k not in owner or any(old.get(f) != v for f, v in fields.items()):
                changed += 1
            if k not in owner:
                owner.append(k)
            new = {
                **old,
                **fields,
                "source": "box_visual",
                "visual_at": now,
                "verified_at": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"),
            }
            if names and k in names:
                new["name"] = names[k]
            # Preserve the old explicit third-tier annotation without showing it as current.
            if row.uptie == 4 and old.get("note") == "已兑换并培养，当前3阶（非4阶）":
                new.update(previous_note=old["note"], note="已兑换并培养")
            notes[k] = new
            accepted.append(k)
        if accepted:
            save_roster(data, path)
            if _strict(path) != data:
                raise OSError("名册回读不一致")
    return {"accepted": sorted(accepted), "changed": changed, "rejected": sorted(rejected)}


def status(store: StateStore) -> Json:
    return _strict(store.box_queue)


def queue_scan(store: StateStore, reason: str, *, full: bool = False) -> Json:
    with _roster_lock(store.box_queue):
        state = status(store)
        entry = state.get("pending") or {"since": time.time(), "reasons": []}
        entry["reasons"] = sorted(set(entry["reasons"]) | {reason})
        entry["full"] = bool(full or entry.get("full"))
        state["pending"] = entry
        _atomic_write_json(store.box_queue, state)
        return state


def claim(store: StateStore) -> Json | None:
    """Caller must hold exclusive display ownership. An orphaned job is safe to retry."""
    with _roster_lock(store.box_queue):
        state = status(store)
        now = time.time()
        entry = state.pop("pending", None)
        orphan = state.pop("running", None)
        if orphan:
            if not entry:
                entry = orphan
            entry["full"] = True
        weekly = now - state.get("last_full", 0) >= WEEK and now - state.get("last_weekly_attempt", 0) >= 86400
        if not entry and not weekly:
            return None
        if not entry:
            entry = {"reasons": ["weekly"], "since": now}
        if weekly:
            state["last_weekly_attempt"] = now
        entry.update(full=bool(entry.get("full") or weekly), id=uuid.uuid4().hex, started=now)
        state["running"] = entry
        _atomic_write_json(store.box_queue, state)
        return entry


def complete_scan(store: StateStore, task: Json, result: Json) -> None:
    with _roster_lock(store.box_queue):
        state = status(store)
        if (state.get("running") or {}).get("id") != task["id"]:
            raise ValueError("同步任务已变化")
        state.pop("running")
        now = time.time()
        if task["full"] and result["state"] == "complete":
            state["last_full"] = now
        state["last"] = {**result, "finished": now, "full": task["full"], "reasons": task["reasons"]}
        _atomic_write_json(store.box_queue, state)
