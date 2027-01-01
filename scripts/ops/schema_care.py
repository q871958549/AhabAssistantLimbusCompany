"""Use the existing daily receipts and conversion task, never the Mirror coordinator."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

from scripts.ops import daily_schedule
from scripts.ops.mirror_state import read_json, write_json


def care_due(status: str, sample: dict, now: float) -> str:
    if status == "pending":
        return "daily"
    cap, cur, seen = (sample.get(k) for k in ("cap", "stamina", "observed"))
    if not (
        type(cap) is int
        and type(cur) is int
        and 0 <= cur <= cap
        and cap >= 20
        and isinstance(seen, (float, int))
        and 0 < seen <= now
    ):
        return "measure"
    # One point per six minutes. Leave at least a module of headroom through long fights.
    if now - seen >= (cap - cur - 20) * 360:
        return "convert"
    return ""


def priority(folder: Path) -> str:
    return care_due(daily_schedule.DailyPlan().status(), read_json(folder / "stamina.json"), time.time())


def maintain(folder: Path, display: str) -> None:
    """Called only while owning the three ops locks on a verified clean lobby."""
    from scripts.ops.run_daily_once import run_daily
    from scripts.ops.run_mirror_cycle import read_lobby_resources

    path = folder / "stamina.json"

    def measure() -> int:
        modules, current, cap, _ = read_lobby_resources()
        if type(modules) is not int or type(current) is not int or type(cap) is not int or not 0 <= current <= cap:
            raise RuntimeError("无法确认体力，停止接管")
        write_json(path, dict(modules=modules, stamina=current, cap=cap, observed=time.time()))
        return current

    plan = daily_schedule.DailyPlan()
    if plan.status() == "pending":
        if daily_schedule.execute(plan) or plan.status() != "complete":
            raise RuntimeError("每日任务尚未核实")
    elif measure() >= 20:
        plan.check_day()
        args = SimpleNamespace(display=display, out_dir=str(folder / "convert"), no_refill=True, refill_only=True)
        if run_daily(args):
            raise RuntimeError("压饼未完成")
    if measure() >= 20:
        raise RuntimeError("压饼后余额未核实")
