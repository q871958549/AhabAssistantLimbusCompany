"""Reconcile a manually settled, interrupted dungeon without sending game input."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

from scripts.ops.inspect_screen import inspect_screen
from scripts.ops.mirror_state import read_json


def _number(screen, box, pattern):
    width, height = screen["image_size"]
    left, top, right, bottom = box
    values = []
    for item in screen["ocr_items"]:
        x, y = item["cx"] * 2560 / width, item["cy"] * 1440 / height
        if not (left <= x <= right and top <= y <= bottom and (item.get("score") or 0) >= .75):
            continue
        match = re.fullmatch(pattern, item["text"].replace(" ", "").replace("−", "-"))
        if match:
            values.append(int(match[1]))
    if len(values) != 1:
        raise ValueError("结算数字缺失或存在歧义")
    return values[0]


def _read(path, scene, floor):
    stamp = path.stat().st_mtime
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    screen, rc = inspect_screen(image_path=path, no_save=True)
    if rc or screen["scene"] != scene or screen["floor_hint"] != floor:
        raise ValueError("画面类型或结算楼层与本轮不符")
    if path.stat().st_mtime != stamp or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("核对期间证据发生变化")
    return screen, {"path": str(path.resolve()), "sha256": digest, "at": stamp}


def verify_receipt(run_dir: Path, started: float, offer: Path, received: Path) -> dict:
    """Only accept a matching offer and receipt from an unfinished floor."""
    hb = read_json(run_dir / "last_progress.json")
    floor = hb.get("floor")
    if type(floor) is not int or not 1 <= floor <= 15:
        raise ValueError("缺少明确的本轮楼层")
    last = hb.get("last_progress_at")
    if not isinstance(last, (int, float)) or not 0 < started <= last <= offer.stat().st_mtime:
        raise ValueError("结算截图早于本轮开始或最后进度")
    before, offer_ref = _read(offer, "mirror_reward_offer", floor)
    after, reward_ref = _read(received, "mirror_reward_received", floor)
    if not offer_ref["at"] < reward_ref["at"] <= time.time():
        raise ValueError("领取前后截图的时间顺序错误")
    progress = _number(after, (330, 995, 620, 1150), r"(\d{1,3})%")
    cost = _number(before, (1830, 1030, 2010, 1150), r"-(\d{1,2})")
    net = _number(before, (890, 905, 1100, 995), r"([+-]?\d{1,5})")
    reward_net = _number(after, (2070, 565, 2290, 748), r"([+-]?\d{1,5})")
    remaining = _number(after, (1860, 900, 2210, 1040), r"=(\d{1,5})")
    if not 0 < progress < 100 or cost <= 0 or net != reward_net:
        raise ValueError("不属于提前结算或两份星芒收支不一致")
    return {"run": run_dir.name, "run_started_at": started, "floor": floor, "progress_pct": progress,
            "claim_module_cost": cost, "starlight_delta": net, "starlight_after": remaining,
            "offer": offer_ref, "received": reward_ref}


def with_receipt(state: dict, summary: dict) -> dict:
    """Keep the runner's original stub intact. A real final summary always has priority."""
    receipt = state.get("manual_settlement")
    if (summary.get("outcome") != "running" or not isinstance(receipt, dict)
            or receipt.get("run") != Path(state.get("run_dir") or "").name
            or receipt.get("run_started_at") != state.get("run_started_at")):
        return summary
    return {**summary, "outcome": "forfeited", "max_floor": receipt["floor"],
            "net_starlight": receipt["starlight_delta"], "starlight_after": receipt["starlight_after"],
            "elapsed_sec": round(receipt["received"]["at"] - receipt["run_started_at"], 2),
            "manual_settlement": receipt}
