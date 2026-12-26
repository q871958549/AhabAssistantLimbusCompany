"""Pure perception & gate rules for Mirror Dungeon maintenance, defeat retry, and settlement.

Centralizes pure decision and OCR-validation logic in `module/perception/` so:
1. `tasks/mirror/mirror.py` never prematurely settles or forfeits `<15F` endless runs;
2. `tasks/base/retry.py` immediately raises `MirrorMaintenanceError` on Thursday maintenance
   modals (`该功能正在维护。`) instead of looping 90-second stalls;
3. `module/expert/extreme_battle.py` reads `defeat_retry_controls` from `module/perception/`
   without reverse-importing `tasks.base.back_init_menu`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from module.expert.progress_watchdog import has_defeat_markers
from module.ocr import ocr as default_ocr

MAINTENANCE_KEYWORDS: tuple[str, ...] = (
    "该功能正在维护",
    "功能正在维护",
    "正在维护中",
    "服务器维护",
    "UnderMaintenance",
)


class MirrorMaintenanceError(RuntimeError):
    """Raised when a Mirror Dungeon or server maintenance modal blocks entry."""


def match_maintenance_text(texts: Sequence[str] | None) -> str | None:
    """Return the matched maintenance phrase from OCR tokens, or `None`."""
    if not texts:
        return None
    cleaned = ["".join(str(t).split()) for t in texts if str(t).strip()]
    joined = " ".join(cleaned)
    compact = "".join(cleaned)
    low_compact = compact.lower()
    for kw in MAINTENANCE_KEYWORDS:
        if kw.isascii():
            if kw.lower() in low_compact:
                return kw
        elif kw in joined or kw in compact:
            return kw
    return None


def detect_maintenance_modal_on_frame(
    shot: Any,
    *,
    ocr_runner: Any = None,
) -> str | None:
    """Inspect the center dialog region of a screenshot for maintenance notices."""
    if shot is None:
        return None
    rgb_img = shot.convert("RGB") if hasattr(shot, "convert") else shot
    arr = np.asarray(rgb_img)
    if arr.ndim < 2 or arr.size == 0:
        return None
    h, w = arr.shape[:2]
    y1, y2 = int(round(0.26 * h)), int(round(0.68 * h))
    x1, x2 = int(round(0.22 * w)), int(round(0.78 * w))
    crop = arr[y1:y2, x1:x2] if (y2 > y1 and x2 > x1) else arr
    runner = ocr_runner or default_ocr
    try:
        res = runner.run(crop)
    except Exception:
        return None
    txts_raw = getattr(res, "txts", None)
    if txts_raw is None and isinstance(res, dict):
        txts_raw = res.get("txts")
    if not txts_raw:
        return None
    return match_maintenance_text([str(t) for t in txts_raw])


def should_allow_reward_settlement(
    *,
    endless_mode: bool,
    current_floor: int | None,
    forfeit_requested: bool,
    endless_modal_present: bool,
    has_statistics: bool,
    has_claim_rewards: bool,
    has_complete_100: bool,
    has_use_enkephalin: bool,
    target_endless_floor: int = 15,
) -> bool:
    """Decide whether the main Mirror loop may exit into reward-claim settlement.

    In `endless_15f` before floor 15 (unless an intentional hopeless forfeit was requested):
    - Never settle while a Parallel Superposition / endless continuation modal is present;
    - Never settle on a partial `has_statistics + single-template` match that can co-exist
      with post-boss continuation transitions; require both `claim_rewards` and `complete_100`
      (or an explicit `use_enkephalin` module-spend dialog).
    """
    floor_num = int(current_floor or 0)
    if endless_mode and not forfeit_requested and floor_num < target_endless_floor:
        if endless_modal_present:
            return False
        if has_use_enkephalin:
            return True
        return bool(has_claim_rewards and has_complete_100)

    return bool(
        has_use_enkephalin
        or (has_claim_rewards and has_complete_100)
        or (has_statistics and (has_claim_rewards or has_complete_100))
    )


def defeat_retry_controls(
    shot: Any,
    *,
    ocr_runner: Any = None,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Only accept the labelled `重试关卡` option and its single matching `确认` button."""
    if shot is None:
        return None
    rgb_img = shot.convert("RGB") if hasattr(shot, "convert") else shot
    arr = np.array(rgb_img)
    if arr.ndim < 2 or arr.size == 0:
        return None
    h, w = arr.shape[:2]
    runner = ocr_runner or default_ocr
    res = runner.run(arr)
    txts_raw = getattr(res, "txts", None)
    boxes_raw = getattr(res, "boxes", None)
    scores = getattr(res, "scores", None)
    txts = ["".join(str(t).split()) for t in txts_raw] if txts_raw is not None else []
    boxes = list(boxes_raw) if boxes_raw is not None else []
    joined = " ".join(txts)
    if (
        not has_defeat_markers(joined)
        or "前往关卡入场界面" not in joined
        or len(txts) != len(boxes)
        or scores is None
        or len(scores) != len(txts)
        or any(k in joined for k in ("取消", "是否", "确定", "领取", "花费", "支付", "脑啡肽"))
    ):
        return None
    points: list[tuple[int, int]] = []
    for name, low, high in (("重试关卡", 0.40, 0.52), ("确认", 0.66, 0.80)):
        if txts.count(name) != 1:
            return None
        idx = txts.index(name)
        try:
            if not 0.90 <= float(scores[idx]) <= 1:
                return None
            box = np.asarray(boxes[idx], dtype=float)
            if box.shape != (4, 2) or not np.isfinite(box).all():
                return None
            x, y = box.mean(axis=0)
        except (TypeError, ValueError, IndexError):
            return None
        if not (0.35 * w <= x <= 0.65 * w and low * h <= y <= high * h):
            return None
        points.append((round(float(x)), round(float(y))))
    return (points[0], points[1])


def apply_maintenance_pause(state: dict[str, Any], summary: dict[str, Any]) -> str:
    """Transition a `mirror_loop` coordinator state dict into maintenance `PAUSED` and send alert."""
    from module.ops_notify import send_ops_alert

    detail = str(summary.get("error_detail") or "该功能正在维护")[:140]
    reason = f"镜牢维护中（{detail}），待维护完成后恢复"[:200]
    state.pop("infra_strikes", None)
    state["phase"] = "PAUSED"
    state["paused_phase"] = "STARTING"
    state["wait_reason"] = reason
    send_ops_alert("mirror_maintenance", "AALC 镜牢维护自动挂起", reason, urgency="normal")
    return reason


__all__ = [
    "MAINTENANCE_KEYWORDS",
    "MirrorMaintenanceError",
    "apply_maintenance_pause",
    "defeat_retry_controls",
    "detect_maintenance_modal_on_frame",
    "match_maintenance_text",
    "should_allow_reward_settlement",
]
