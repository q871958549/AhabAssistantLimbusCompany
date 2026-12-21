"""Gate the shared door icon before a deep-floor route can send any input."""
from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable

import numpy as np

from module.logger import log
from module.ocr import ocr

ENTER = "mirror/road_in_mir/enter_assets.png"
LEGEND = "mirror/road_in_mir/legend_assets.png"
# Route helpers can be nested (including mouse recovery). Bind only for this
# call, not to the shared automation singleton or to the next dungeon.
_owner: ContextVar[Any] = ContextVar("deep_floor_mirror", default=None)


class NodeHeld(Exception):
    """Stop all fallbacks for this map dispatch. No node was entered."""


def deep_route(fn: Callable) -> Callable:
    @wraps(fn)
    def guarded(owner, *args, **kwargs):
        token = _owner.set(owner if (getattr(owner, "floor", 0) or 0) >= 11 else None)
        try:
            if getattr(owner, "_pending_hidden_exit", False):
                from module.automation import auto

                if not returned_to_map(auto):
                    return False
                owner._pending_hidden_exit = False
            return fn(owner, *args, **kwargs)
        except NodeHeld:
            return False
        finally:
            _owner.reset(token)
    return guarded


def _read(shot: Any) -> tuple[str, tuple[int, int] | None]:
    """Only the labelled exit left of the door is actionable, never a default point."""
    arr = np.asarray(shot)
    if arr.ndim not in (2, 3) or not arr.size:
        return "unknown", None
    h, w = arr.shape[:2]
    x0, y0 = w // 2, int(h * .21)
    try:
        result = ocr.run(arr[y0:int(h * .84), x0:int(w * .98)])
    except (RuntimeError, ValueError, TypeError):
        return "unknown", None
    words = ["".join(str(s).upper().split()) for s in (getattr(result, "txts", None) or [])]
    text = "".join(words)
    if any(word in text for word in ("放弃", "确认", "取消", "ABANDON", "CONFIRM", "CANCEL")):
        return "unknown", None
    warning = any(word in text for word in ("次元反转", "认知错误", "HIDDEN", "隐藏头目", "隐藏战斗"))
    exits = [i for i, word in enumerate(words) if word in ("脱离", "ESCAPE", "LEAVE")]
    if not warning and not exits and not any(s in text for s in ("警告", "脱离", "WARNING")):
        if any(s in text for s in ("进入", "入场", "遭遇战", "商店", "休息点", "事件", "ENTER", "ENCOUNTER", "SHOP")):
            return "normal", None
    boxes = getattr(result, "boxes", None)
    if not warning or len(exits) != 1 or boxes is None or len(boxes) != len(words):
        return "warning" if warning or exits else "unknown", None
    try:
        box = np.asarray(boxes[exits[0]], dtype=float)
    except (ValueError, TypeError):
        return "warning", None
    if box.ndim != 2 or box.shape[1] != 2 or len(box) < 2 or not np.isfinite(box).all():
        return "warning", None
    x, y = box.mean(axis=0) + (x0, y0)
    # Reference 2560×1440: escape at (1988,1088), door at (2200,1084).
    if .70*w <= x <= .82*w and .69*h <= y <= .81*h:
        return "warning", (int(x), int(y))
    return "warning", None


def returned_to_map(auto: Any) -> bool:
    """A late exit is not another opportunity to press the button."""
    return bool(auto.take_screenshot() is not None and not auto.find_element(ENTER)
                and auto.find_element(LEGEND) and not auto.find_element("mirror/claim_reward/claim_rewards_confirm_assets.png")
                and not auto.find_element("mirror/road_in_mir/towindow&forfeit_confirm_assets.png"))


def intercept(owner: Any, auto: Any, *, present: bool = False) -> bool:
    """True consumes the dispatch, including unclear or unconfirmed warnings."""
    if not present and not auto.find_element(ENTER):
        return False
    shot = getattr(auto, "screenshot", None)
    kind, target = _read(shot)
    if kind == "normal" and not getattr(owner, "_pending_hidden_exit", False):
        return False
    advisor = getattr(owner, "expert_advisor", None)
    floor = getattr(owner, "floor", 0) or 11
    ledger = getattr(advisor, "decision_ledger", None)
    pending = getattr(owner, "_pending_hidden_exit", False)
    if target and not pending:
        auto.sleep(.15)
        fresh = auto.take_screenshot()
        next_kind, second = _read(fresh)
        if (next_kind == kind and second and abs(target[0]-second[0]) <= 6 and abs(target[1]-second[1]) <= 6
                and auto.find_element(ENTER)):
            owner._pending_hidden_exit = True
            auto.mouse_click(*second)
            auto.sleep(1)
            if returned_to_map(auto):
                owner._pending_hidden_exit = False
                if ledger is not None:
                    ledger.record(floor, "node_guard", status="avoided")
                if hasattr(advisor, "on_hidden_encounter"):
                    advisor.on_hidden_encounter(floor=floor, avoided=True, detail="脱离后已回地图", screenshot=shot)
                return True
    if ledger is not None and not pending:
        status = "unconfirmed" if getattr(owner, "_pending_hidden_exit", False) else kind
        ledger.record(floor, "node_guard", status=status)
    if hasattr(advisor, "record_stage") and not pending:
        advisor.record_stage(f"node_held_f{floor}", {"kind": kind, "escape_attempted": bool(
            getattr(owner, "_pending_hidden_exit", False))}, screenshot=shot)
    log.warning(f"第 {floor} 层节点未核实，未进入 ({kind})")
    return True


def enter_node(auto: Any, *, take_screenshot: bool = False) -> bool:
    owner = _owner.get()
    if owner is None:
        return auto.click_element(ENTER, take_screenshot=take_screenshot)
    if not auto.find_element(ENTER, take_screenshot=take_screenshot):
        return False
    if intercept(owner, auto, present=True):
        raise NodeHeld
    return auto.click_element(ENTER)
