"""Use the existing daily receipts and conversion task, never the Mirror coordinator."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image

from module.navigation.schema_types import Action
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


def resume_attendance(
    folder: Path,
    capture: Callable[[], Image.Image],
    ocr: Any,
    click: Callable[[Action], None],
    same_game: Callable[[], bool],
) -> None:
    """After an EXP clear a delayed daily award can cover the lobby before reconciliation."""
    from scripts.ops import relaunch_and_login as login

    plan = daily_schedule.DailyPlan()
    if not (
        plan.status() == "pending"
        and plan.data.get("exp_returned") is True
        and type(plan.data.get("exp_before")) is int
        and plan.data.get("exp_after") is None
    ):
        return
    path = folder / "attendance.json"
    record = read_json(path)
    sent = set(record.get("sent", [])) if record.get("day") == plan.day else set()

    def fresh() -> tuple[Image.Image, list[tuple[str, int, int]]]:
        frame = capture()
        return frame, login.ocr_pairs(ocr, frame)

    def guarded_click(x: int, y: int) -> None:
        plan.check_day()
        if (x, y) not in {(1310, 944), (2314, 327)} or not same_game():
            raise RuntimeError("签到窗口未核实")
        write_json(path, dict(day=plan.day, sent=sorted(sent)))
        click(Action("attendance", x, y))

    for _ in range(2):
        kind, _frame = login.login_attendance(*fresh(), fresh, guarded_click, sent, same_game)
        if not kind:
            return
        time.sleep(1.8)
        if kind == "close":
            return


def unchanged_experience(samples: list[tuple[int, int, int, int] | None], before: int) -> bool:
    """All three saved receipts and two current frames must independently agree."""
    if len(samples) != 5 or any(s is None for s in samples):
        return False
    readings = [s for s in samples if s is not None]
    stamina = [s[1] for s in readings]
    return (
        type(before) is int
        and before >= 3
        and all(s[0] == before for s in readings)
        and len({s[2:] for s in readings}) == 1
        and readings[0][2] >= 100
        and 0 <= min(stamina) <= max(stamina) < 20
        and stamina == sorted(stamina)
        and stamina[-1] - stamina[0] <= 4
        and readings[-2] == readings[-1]
    )


def reconcile_unpaid_exp(
    folder: Path, capture: Callable[[], Image.Image], ocr: Any, same_game: Callable[[], bool]
) -> bool:
    """Resolve one uncharged return after the delayed attendance poster.

    A single unchanged balance remains ambiguous. Require a receipted
    previous EXP, a later completed dispatch and a separate recheck in
    the same game before allowing a replacement for this slot.
    """
    from datetime import datetime

    from module.perception.schema_daily import lobby_debit_sample
    from scripts.ops import daily_refill, mirror_recovery

    plan = daily_schedule.DailyPlan()
    d = plan.data
    previous = d.get("exp_receipts") or []
    poster = read_json(folder / "attendance.json")
    if not (
        plan.status() == "pending"
        and d.get("exp_returned") is True
        and d.get("exp_after") is None
        and type(d.get("exp_before")) is int
        and previous
        and len(previous) == plan.exp_count()
        and previous[-1].get("after") == d["exp_before"]
        and previous[-1].get("number") == plan.exp_count()
        and previous[-1].get("before") == d["exp_before"] + daily_schedule.EXP_MODULES
        and d.get("thread_before") is None
        and not d.get("uncharged_exp")
        and poster.get("day") == plan.day
        and set(poster.get("sent", [])) == {"award", "close"}
    ):
        return False
    now = time.time()
    game = mirror_recovery.current_game_start()
    if not game or not same_game():
        return False
    recent = []
    for path in sorted(daily_schedule.OPS.glob("daily_????????_??????/diag_post_daily_lobby.png")):
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            continue
        stamp = path.stat().st_mtime
        if (
            game < stamp <= now
            and now - stamp <= 1800
            and daily_refill.game_day(datetime.fromtimestamp(stamp).astimezone()) == plan.day
        ):
            recent.append((path, stamp))
    if len(recent) < 3 or recent[-1][0].parent.name != d.get("run"):
        return False
    recent = recent[-3:]
    if not (120 < recent[1][1] - recent[0][1] < 900 and 30 < recent[2][1] - recent[1][1] and now - recent[2][1] > 20):
        return False
    samples = []
    for path, _ in recent:
        with Image.open(path) as image:
            samples.append(lobby_debit_sample(image, ocr.run))
    for _ in range(2):
        time.sleep(0.3)
        samples.append(lobby_debit_sample(capture(), ocr.run))
    if (
        not unchanged_experience(samples, d["exp_before"])
        or not same_game()
        or mirror_recovery.current_game_start() != game
        or read_json(plan.path) != d
    ):
        return False
    plan.check_day()
    plan.save(
        uncharged_exp=dict(
            number=plan.exp_count() + 1,
            balances=samples,
            runs=[path.parent.name for path, _ in recent],
            checked_at=now,
            exp_returned=True,
        ),
        exp_before=None,
        exp_returned=False,
    )
    return True
