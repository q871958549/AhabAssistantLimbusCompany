"""Clean, standalone anti-deadlock watchdog and automated-handoff core module.

Designed for high-floor Mirror Dungeon operations (Floor 8-15) and automated
handoff between Execution (执行官 / Qwen4) and Analysis (分析官 / Antigravity).

Constraints:
- Python 3.11+ clean typing.
- Zero GUI/cv2/OCR dependencies at import time for microsecond imports and unit testing.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger("aalc.progress_watchdog")

# ============================================================================
# Pure NumPy/PIL Frame Signature & Distance
# ============================================================================


def compute_frame_signature(frame: Any) -> str:
    """Compute a 32-character hexadecimal perceptual dHash signature of a frame.

    Pure-NumPy/PIL implementation (zero cv2 dependencies).
    Resizes grayscale frame to 16x9 and computes vertical gradient dHash (128 bits = 32 hex chars).
    Returns "" if frame is None or cannot be processed.
    """
    if frame is None:
        return ""
    try:
        import numpy as np
        from PIL import Image

        if isinstance(frame, Image.Image):
            img = frame
        elif isinstance(frame, np.ndarray):
            if frame.size == 0:
                return ""
            img = Image.fromarray(frame)
        else:
            return ""

        gray = img.convert("L").resize((16, 9), Image.Resampling.BILINEAR)
        arr = np.asarray(gray)
        # Vertical gradient: 8 rows x 16 cols = 128 bits
        diff = arr[1:, :] > arr[:-1, :]
        packed = np.packbits(diff.flatten())
        return packed.tobytes().hex()
    except Exception:
        return ""


def frame_signature_distance(sig_a: str, sig_b: str) -> int:
    """Compute the Hamming bit distance between two 32-character hex frame signatures.

    Returns 128 (maximum distance) if either signature is missing, invalid, or lengths mismatch.
    """
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 128
    try:
        val_a = int(sig_a, 16)
        val_b = int(sig_b, 16)
        return (val_a ^ val_b).bit_count()
    except ValueError:
        return 128


# ============================================================================
# Shared Single-Source-of-Truth Screen Marker Tuples
# ============================================================================

NON_COMBAT_REJECT_MARKERS: tuple[str, ...] = (
    "拒绝饰品",
    "追加的苦难",
    "苦难",
    "E.G.O饰品",
    "获得E.G.O",
    "选择 0/",
    "选择 1/",
    "选择 2/",
    "确认选择",
    "正在探索",
)

VICTORY_SETTLEMENT_MARKERS_EN: tuple[str, ...] = (
    "VICTORY",
    "BATTLE STATISTICS",
    "CLAIM REWARDS",
    "EXPLORATION COMPLETE",
)

VICTORY_SETTLEMENT_MARKERS_ZH: tuple[str, ...] = (
    "战斗胜利",
    "优秀员工",
    "遭遇战奖励",
    "奖励卡",
    "获得E.G.O",
    "拒绝饰品",
    "追加的苦难",
    "平行叠加",
    "战斗统计",
    "领取奖励",
    "探索完成",
    "探索成功",
)

SELECT_STRONG_MARKERS_EN: tuple[str, ...] = (
    "START",
    "WIN RATE",
    "WINRATE",
)

SELECT_STRONG_MARKERS_ZH: tuple[str, ...] = ("胜率",)


def has_defeat_markers(text: str) -> bool:
    """Skill descriptions mentioning the party or a dead unit are not a result."""
    compact = "".join(text.split())
    if any(k in compact for k in ("战斗胜利", "胜率", "伤害强化", "放弃", "购买", "消耗", "狂气")):
        return False
    if compact.upper() == "DEFEAT":
        return True
    return ("全体罪人已经死亡" in compact
            and ("前往关卡入场界面" in compact or "重试关卡" in compact))


# ============================================================================
# Atomic Persistence Helper
# ============================================================================


def _compact_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _atomic_write_json(target_path: Path, data: dict[str, Any], *, compact: bool = False) -> None:
    """Atomically write JSON data to target_path using a temporary sibling file."""
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}.{time.time_ns()}")
        content = _compact_json(data) if compact else json.dumps(data, ensure_ascii=False, indent=2)
        tmp_path.write_text(content, encoding="utf-8")
        tmp_path.replace(target_path)
    except OSError as exc:
        logger.debug("Failed atomic write to %s: %s", target_path, exc)


# ============================================================================
# Progress Heartbeat
# ============================================================================


BATTLE_HARD_LIMIT_SEC = 1800.0


def valid_marker(value: object) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 3
            and all(type(n) is int for n in value)
            and 1 <= value[0] <= value[1] <= 10 and 1 <= value[2] <= 999)


def valid_wave_rosters(event: dict) -> bool:
    """Validate optional first and last bar readings against their attempt's accepted clock."""
    if "wave_rosters" not in event:
        return True
    rows = event["wave_rosters"]
    marker = event.get("last_wave_turn")
    retries = event.get("battle_restarts")
    if not isinstance(rows, list) or not rows or not valid_marker(marker) or type(retries) is not int:
        return False
    previous = (0, 0)
    keys = ("attempt", "wave", "first_turn", "last_turn", "first_visible", "last_visible")
    for row in rows:
        if not isinstance(row, dict) or not all(type(row.get(k)) is int for k in keys):
            return False
        attempt, wave, first, last, start_n, end_n = (row[k] for k in keys)
        if not (previous < (attempt, wave) and 1 <= attempt <= retries + 1 and 1 <= wave <= marker[1]
                and 1 <= first <= last <= 999 and 1 <= start_n <= 12 and 1 <= end_n <= 12):
            return False
        if first == last and start_n != end_n:
            return False
        if attempt >= retries:
            bound = marker if attempt == retries + 1 else event.get("last_restart_from")
            if not valid_marker(bound) or (wave, last) > (bound[0], bound[2]):
                return False
        previous = (attempt, wave)
    return True


class BattleDeadlineReached(RuntimeError):
    """Stop an isolated run at the battle boundary without changing the game screen."""


@dataclass
class BattleTimeBudget:
    """Only advances of the on-screen wave/turn can extend a long 15F battle."""

    started: float
    last_marker: tuple[int, int, int] | None = None
    advances: int = 0
    last_advance: float = 0.0
    expired: bool = False
    recent_markers: list[tuple[int, int, int]] = field(default_factory=list)
    resyncs: int = 0
    _pending: tuple[int, int, int] | None = None
    exit_scene: str | None = None
    deadline_kind: str | None = None
    restarts: int = 0
    last_restart_from: tuple[int, int, int] | None = None
    _retry_armed: bool = False
    _retry_first: tuple[int, int, int] | None = None
    _before_retry: int = 0
    _retry_first_visible: int | None = None
    _wave_rosters: list[dict[str, int]] = field(default_factory=list)
    _handover_retry: tuple[int, int, int] | None = None
    _verified_handover: bool = False
    defeat_confirmed: bool = False
    clash_observations: list[dict[str, Any]] = field(default_factory=list)

    _event_clock: tuple[tuple[int, int, int], float] | None = None
    after_battle_event: tuple[int, int, int] | None = None
    event_first_turn: tuple[int, int, int] | None = None

    def expect_event_return(self, previous: BattleTimeBudget, finished: float) -> None:
        """Keep an untrusted clock hint until this dispatch reads its first HUD."""
        marker = previous.last_marker
        if (marker and marker[0] < marker[1] and previous.recent_markers[-1:] == [marker]
                and not (previous.exit_scene or previous.expired or previous.defeat_confirmed
                         or previous.restarts or previous._retry_armed or previous._handover_retry)
                and previous.started < finished <= self.started <= finished + 180
                and not self.last_marker and not self.recent_markers):
            self._event_clock = marker, finished - previous.started

    def inherit_retry(self, previous: BattleTimeBudget) -> None:
        """Carry an unanswered retry confirmation, never its clock or old HUD readings."""
        if (previous._retry_armed and not previous.expired and not previous.exit_scene
                and previous.last_marker and previous.started < self.started and not self.recent_markers):
            self._handover_retry = previous.last_marker

    def _check_handover(self, marker: tuple[int, int, int]) -> None:
        if not self._handover_retry or self.last_marker == marker:
            return
        origin, self._handover_retry = self._handover_retry, None
        first = self.last_marker
        if (not first or self.advances or self._retry_armed or first[0] != 1 or first[2] > 3
                or first[1] != origin[1] or marker[0] != 1 or not self._next(first, marker)
                or (origin[0] == 1 and first[2] >= origin[2])):
            return
        self.last_restart_from = origin
        self.restarts = 1
        self._verified_handover = True
        # The first observed roster already belonged to the new attempt.
        for row in self._wave_rosters:
            row["attempt"] = 2

    def _record_roster(self, visible: int | None) -> None:
        """First/last readable bar for an accepted wave, separate for each attempt."""
        if self.last_marker is None or type(visible) is not int or not 1 <= visible <= 12:
            return
        wave, _, turn = self.last_marker
        attempt = self.restarts + 1
        prior = self._wave_rosters[-1] if self._wave_rosters else None
        if prior and (prior["attempt"], prior["wave"]) == (attempt, wave):
            prior.update(last_turn=turn, last_visible=visible)
        else:
            self._wave_rosters.append(dict(attempt=attempt, wave=wave, first_turn=turn, first_visible=visible,
                                           last_turn=turn, last_visible=visible))

    def expect_retry(self) -> None:
        """A defeat confirmation permits a possible rollback, never a fresh time budget."""
        self._handover_retry = None
        self._retry_armed = self.last_marker is not None
        self._retry_first = None
        self._retry_first_visible = None
        self._pending = None

    def evidence(self, now: float) -> dict[str, Any]:
        """Keep unmatched observations separate from the marker used by the clock."""
        raw = self.recent_markers[-1] if self.recent_markers else None
        return {
            "last_wave_turn": self.last_marker,
            **({"after_battle_event": list(self.after_battle_event), "event_first_turn": list(self.event_first_turn)}
               if self.after_battle_event and self.event_first_turn else {}),
            **({"unconfirmed_wave_turn": raw} if raw and raw != self.last_marker else {}),
            "verified_advances": self.advances,
            "battle_restarts": self.restarts,
            "last_restart_from": self.last_restart_from,
            "attempt_advances": self.advances - self._before_retry,
            **({"wave_rosters": [dict(row) for row in self._wave_rosters]} if self._wave_rosters else {}),
            "last_advance_age_sec": round(max(0.0, now - self.last_advance), 2) if self.advances else None,
            "hard_limit_remaining_sec": round(max(0.0, self.started + BATTLE_HARD_LIMIT_SEC - now), 2),
            "deadline_kind": self.deadline_kind,
        }

    @staticmethod
    def _next(old: tuple[int, int, int], new: tuple[int, int, int]) -> bool:
        # Some encounters keep a cumulative TURN counter across waves.
        prior, count, previous = old
        index, total, number = new
        if total != count:
            return False
        if index == prior:
            return previous < number <= previous + 3
        return index == prior + 1 and (number <= 3 or previous <= number <= previous + 3)

    def observe(self, wave: str, turn: str, now: float, *, visible: int | None = None) -> None:
        prior, self._event_clock = self._event_clock, None
        try:
            index, total = map(int, wave.split("/"))
            number = int(turn)
        except (ValueError, TypeError, AttributeError):
            return
        if not (1 <= index <= total <= 10 and 1 <= number <= 999):
            return
        marker = (index, total, number)
        if not self.recent_markers or self.recent_markers[-1] != marker:
            self.recent_markers.append(marker)
            del self.recent_markers[:-12]
        if self.last_marker is None:
            if prior and not self._retry_armed and self.started <= now:
                (old_wave, old_total, old_turn), spent = prior
                if total == old_total and index in (old_wave, old_wave + 1) and number == old_turn + 1:
                    # Carry only time already spent in battle. No prior advances,
                    # portrait evidence or retry counters belong to the fresh HUD.
                    self.started -= spent
                    self.after_battle_event = prior[0]
                    self.event_first_turn = marker
            self.last_marker = marker
            self._record_roster(visible)
            return
        self._check_handover(marker)
        prior, count, previous = self.last_marker
        if self._retry_armed:
            # F13 returned from 3/4 TURN 33 to 1/4 TURN 1, then TURN 2.
            # Only a second distinct first-wave reading can confirm the retry.
            if total == count and index == 1 and (prior > 1 or number < previous):
                if marker == self._retry_first:
                    return
                if self._retry_first and self._next(self._retry_first, marker):
                    self.last_restart_from = self.last_marker
                    self.restarts += 1
                    self._before_retry = self.advances
                    self.last_marker = self._retry_first
                    self._record_roster(self._retry_first_visible)
                    prior, count, previous = self.last_marker
                elif number <= 3:
                    self._retry_first = marker
                    self._retry_first_visible = visible
                    return
            self._retry_armed = False
            self._retry_first = None
        if total != count or index < prior or (index == prior and number <= previous):
            self._pending = None
            return
        if not self._next(self.last_marker, marker):
            # A single large OCR jump can be noise. After missed turns or an
            # entire missed wave, require a second distinct advance in that
            # wave before accepting just one step of progress.
            if not (self._pending and index == self._pending[0] and self._next(self._pending, marker)):
                self._pending = marker
                return
            self.resyncs += 1
        self._pending = None
        self.last_marker = marker
        self._record_roster(visible)
        self.advances += 1
        self.last_advance = now

    def check(self, start_time: float, timeout: float, now: float) -> None:
        deadline = start_time + timeout
        if self.advances - self._before_retry >= 2:
            deadline = max(deadline, self.last_advance + 180)
        hard_limit = self.started + BATTLE_HARD_LIMIT_SEC
        if now >= min(deadline, hard_limit):
            self.expired = True
            if hard_limit <= deadline:
                self.deadline_kind = "hard_limit"
            elif deadline > start_time + timeout:
                self.deadline_kind = "progress_window"
            else:
                self.deadline_kind = "stage_timeout"
            raise BattleDeadlineReached(
                f"elapsed={now - self.started:.1f}s marker={self.last_marker} advances={self.advances}"
            )


class ProgressHeartbeat:
    """Tracks running mirror dungeon progress, scene transitions, and heartbeats.

    Provides atomic JSON persistence so external processes (systemd timer,
    watchdog monitor, or analyzer agent) can inspect live status safely.
    """

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        mirror_latest_path: Path | str | None = None,
        max_history: int = 20,
        now: float | None = None,
        modules_before: int | None = None,
    ) -> None:
        self.path: Path | None = Path(path) if path else None
        self.mirror_latest_path: Path | None = Path(mirror_latest_path) if mirror_latest_path else None
        self.max_history: int = max(1, int(max_history))

        self.progress_seq: int = 0
        self.floor: int = 0
        self.scene: str = "init"
        self.detail: str = ""
        self.last_frame_sig: str = ""
        cur_now = time.time() if now is None else float(now)
        self.started_at: float = cur_now
        self.last_progress_at: float = cur_now
        self.last_touch_at: float = cur_now
        self.transitions: deque[dict[str, Any]] = deque(maxlen=self.max_history)
        self.modules_before: int | None = modules_before

        self._current_battle_start_at: float | None = None
        self._current_battle_floor: int | None = None
        self._last_battle_turn: int = 0
        self._last_battle_sig: str = ""
        self._same_sig_streak: int = 0
        self.battle_budget: BattleTimeBudget | None = None
        self._last_turn_budget: BattleTimeBudget | None = None

    def mark_progress(
        self,
        scene: str,
        *,
        floor: int | None = None,
        detail: str = "",
        duration_sec: float | None = None,
        frame_sig: str = "",
        now: float | None = None,
    ) -> int:
        """Record a forward progress event (e.g. node cleared, floor entered).

        Increments `progress_seq`, updates timestamps, records transition, and
        persists status atomically.
        """
        t = time.time() if now is None else float(now)
        self.progress_seq += 1
        if floor is not None:
            self.floor = int(floor)
        self.scene = str(scene)
        self.detail = str(detail)
        if frame_sig:
            self.last_frame_sig = str(frame_sig)
        self.last_progress_at = t
        self.last_touch_at = t

        if self.scene not in {"battle", "extreme_battle"}:
            self._current_battle_start_at = None
            self._current_battle_floor = None
            self._last_battle_turn = 0
            self._last_turn_budget = None
            self._last_battle_sig = ""
            self._same_sig_streak = 0

        entry = {
            "seq": self.progress_seq,
            "scene": self.scene,
            "floor": self.floor,
            "detail": self.detail,
            "duration_sec": None if duration_sec is None else round(float(duration_sec), 3),
            "frame_sig": self.last_frame_sig,
            "timestamp": t,
        }
        self.transitions.append(entry)
        self._persist(t)
        return self.progress_seq

    def touch(
        self,
        scene: str,
        *,
        floor: int | None = None,
        detail: str = "",
        frame_sig: str = "",
        now: float | None = None,
    ) -> None:
        """Update heartbeat timestamp and current scene without advancing progress sequence."""
        t = time.time() if now is None else float(now)
        if floor is not None:
            self.floor = int(floor)
        self.scene = str(scene)
        if detail:
            self.detail = str(detail)
        if frame_sig:
            self.last_frame_sig = str(frame_sig)
        self.last_touch_at = t
        self._persist(t)

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        """Produce an in-memory snapshot of current progress status."""
        t = time.time() if now is None else float(now)
        snap: dict[str, Any] = {
            "progress_seq": self.progress_seq,
            "floor": self.floor,
            "scene": self.scene,
            "detail": self.detail,
            "last_frame_sig": self.last_frame_sig,
            "started_at": self.started_at,
            "last_progress_at": self.last_progress_at,
            "last_touch_at": self.last_touch_at,
            "elapsed_sec": round(t - self.started_at, 2),
            "time_since_progress_sec": round(t - self.last_progress_at, 2),
            "time_since_touch_sec": round(t - self.last_touch_at, 2),
            "history_len": len(self.transitions),
            "recent_transitions": list(self.transitions),
        }
        if self.modules_before is not None:
            snap["modules_before"] = self.modules_before
        if self.battle_budget is not None and self.scene in {"battle", "extreme_battle"}:
            snap["battle"] = self.battle_budget.evidence(t)
        return snap

    def _continued_battle(self, action: str, now: float) -> bool:
        """A fresh dispatch may restart its local counter while the same battle continues."""
        previous, current = self._last_turn_budget, self.battle_budget
        if (not previous or not current or previous is current or previous.exit_scene or previous.expired
                or current.expired or current.exit_scene or not current.advances
                or not previous.last_marker or not current.last_marker or not current.recent_markers
                or not previous.started < current.started <= current.last_advance <= now
                or current.last_advance <= self.last_progress_at):
            return False
        # A submit, a duplicated callback, or a pending OCR jump cannot rebase the counter.
        wave, total, turn = current.last_marker
        if (current.recent_markers[-1] != current.last_marker
                or action != f"observed wave={wave}/{total} game_turn={turn}"):
            return False
        if current.restarts:
            return (current.restarts == 1 and current._verified_handover
                    and previous._retry_armed and current.last_restart_from == previous.last_marker)
        return (current.recent_markers[0] == previous.last_marker
                and current._next(previous.last_marker, current.last_marker))

    def record_turn_progress(
        self,
        scene: str = "battle",
        *,
        floor: int | None = None,
        turn: int,
        action: str = "turn_submit",
        frame_sig: str = "",
        now: float | None = None,
        max_single_battle_sec: float = BATTLE_HARD_LIMIT_SEC,
    ) -> bool:
        """Record controller activity. The supplied sequence is not a HUD turn number.

        Advances progress sequence and refreshes `last_progress_at` ONLY when:
        1. Single-battle elapsed duration has not exceeded `max_single_battle_sec` (anti-infinite cap);
        2. Local counter advances, or a new dispatch proves continuity and a real HUD advance;
        3. Frame signature does not oscillate/freeze indefinitely (consecutive identical sigs < 4).

        Returns True if turn progress was recorded and persisted, False if suppressed.
        """
        t = time.time() if now is None else float(now)
        cur_floor = self.floor if floor is None else int(floor)

        if (
            self._current_battle_start_at is None
            or cur_floor != self._current_battle_floor
            or (turn <= 1 and self._last_battle_turn == 0)
        ):
            self._current_battle_start_at = t
            self._current_battle_floor = cur_floor
            self._last_battle_turn = 0
            self._last_turn_budget = None
            self._last_battle_sig = ""
            self._same_sig_streak = 0

        battle_duration = t - self._current_battle_start_at
        if battle_duration > max_single_battle_sec:
            logger.warning(
                f"[ProgressHeartbeat] Single battle duration {battle_duration:.1f}s exceeded "
                f"max cap {max_single_battle_sec}s (floor={cur_floor}, turn={turn}) -> suppressing turn progress"
            )
            return False

        if turn <= 0 or (turn <= self._last_battle_turn and not self._continued_battle(action, t)):
            logger.debug(
                f"[ProgressHeartbeat] Turn {turn} <= last recorded turn {self._last_battle_turn} -> ignoring duplicate"
            )
            return False

        if frame_sig and self._last_battle_sig:
            dist = frame_signature_distance(frame_sig, self._last_battle_sig)
            if dist < 4:
                self._same_sig_streak += 1
                if self._same_sig_streak >= 4:
                    logger.warning(
                        f"[ProgressHeartbeat] Frame signature unchanged for {self._same_sig_streak} turns "
                        f"(dist={dist}) -> potential stuck loop, suppressing turn progress"
                    )
                    return False
            else:
                self._same_sig_streak = 0

        self._last_battle_turn = turn
        self._last_turn_budget = self.battle_budget
        if frame_sig:
            self._last_battle_sig = frame_sig

        detail = f"floor {cur_floor} {action} #{turn}"
        self.mark_progress(
            scene=scene,
            floor=cur_floor,
            detail=detail,
            frame_sig=frame_sig,
            now=t,
        )
        return True

    def _persist(self, now: float) -> None:
        snap = self.snapshot(now=now)
        if self.path is not None:
            _atomic_write_json(self.path, snap)
        if self.mirror_latest_path is not None:
            _atomic_write_json(self.mirror_latest_path, snap)


# ============================================================================
# Oscillation Verdict & Breaker
# ============================================================================


@dataclass
class OscillationVerdict:
    """Verdict returned by OscillationBreaker for every dispatched scene."""

    action: Literal["ok", "recover", "abort"]
    reason: str = ""
    pattern: str = ""
    window_events: list[dict[str, Any]] = field(default_factory=list)


class OscillationBreaker:
    """Detects rapid same-scene spinning and multi-scene ping-pong deadlocks.

    Supports two-stage escalation:
    1st trip: action="recover" (clears window to give recovery action a clean slate)
    Subsequent trip: action="abort" (prevents endless loop)
    """

    def __init__(
        self,
        *,
        same_scene_max_hits: int = 5,
        same_scene_window_sec: float = 45.0,
        short_dispatch_sec: float = 5.0,
        same_scene_repeat_max: int = 4,
        same_scene_repeat_window_sec: float = 180.0,
        post_recover_repeat_max: int = 2,
        pingpong_max_hits: int = 6,
        pingpong_window_sec: float = 60.0,
        max_recoveries: int = 1,
    ) -> None:
        self.same_scene_max_hits = int(same_scene_max_hits)
        self.same_scene_window_sec = float(same_scene_window_sec)
        self.short_dispatch_sec = float(short_dispatch_sec)
        self.same_scene_repeat_max = int(same_scene_repeat_max)
        self.same_scene_repeat_window_sec = float(same_scene_repeat_window_sec)
        self.post_recover_repeat_max = int(post_recover_repeat_max)
        self.pingpong_max_hits = int(pingpong_max_hits)
        self.pingpong_window_sec = float(pingpong_window_sec)
        self.max_recoveries = int(max_recoveries)

        self.recovery_count: int = 0
        self.dispatches: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Clear all dispatches and reset recovery count."""
        self.recovery_count = 0
        self.dispatches.clear()

    def record_dispatch(
        self,
        scene: str,
        duration_sec: float,
        *,
        floor: int = 0,
        progress_advanced: bool = False,
        frame_sig: str = "",
        now: float | None = None,
    ) -> OscillationVerdict:
        """Record a dispatch execution and evaluate oscillation risk.

        Args:
            scene: Scene name of the completed dispatch.
            duration_sec: How long the dispatch action ran in seconds.
            floor: Dungeon floor number.
            progress_advanced: True if actual milestone progress was achieved.
            frame_sig: Optional 32-character hex frame signature.
            now: Optional timestamp override for deterministic testing.
        """
        now_ts = time.time() if now is None else float(now)

        if progress_advanced:
            # Clear recovery count and dispatches to mark a progress barrier
            self.recovery_count = 0
            self.dispatches.clear()

        event = {
            "scene": str(scene),
            "duration_sec": float(duration_sec),
            "floor": int(floor),
            "frame_sig": str(frame_sig),
            "timestamp": now_ts,
        }
        self.dispatches.append(event)

        # Check 1: Rapid same-scene spin
        # >= same_scene_max_hits consecutive short dispatches of identical scene
        spin_events: list[dict[str, Any]] = []
        for ev in reversed(self.dispatches):
            if now_ts - ev["timestamp"] > self.same_scene_window_sec:
                break
            if ev["scene"] == scene and ev["duration_sec"] <= self.short_dispatch_sec:
                spin_events.append(ev)
            else:
                break

        if len(spin_events) >= self.same_scene_max_hits:
            ordered_spin = list(reversed(spin_events))
            reason = (
                f"Rapid same-scene spin detected: {len(spin_events)} consecutive "
                f"dispatches of '{scene}' (<= {self.short_dispatch_sec}s) within "
                f"{self.same_scene_window_sec}s"
            )
            return self._handle_trip(
                reason=reason,
                pattern="rapid_same_scene",
                events=ordered_spin,
            )

        # Check 2: 2-scene ping-pong
        # >= pingpong_max_hits alternating short dispatches between exactly 2 distinct scenes
        pp_events: list[dict[str, Any]] = []
        for ev in reversed(self.dispatches):
            if now_ts - ev["timestamp"] > self.pingpong_window_sec:
                break
            if ev["duration_sec"] <= (self.short_dispatch_sec * 2.0):
                if not pp_events:
                    pp_events.append(ev)
                elif ev["scene"] != pp_events[-1]["scene"]:
                    pp_events.append(ev)
                else:
                    break
            else:
                break

        if len(pp_events) >= self.pingpong_max_hits:
            distinct_scenes = {e["scene"] for e in pp_events}
            if len(distinct_scenes) == 2:
                ordered_pp = list(reversed(pp_events))
                scenes_str = ", ".join(sorted(distinct_scenes))
                reason = (
                    f"2-scene ping-pong detected: {len(pp_events)} alternating "
                    f"dispatches between [{scenes_str}] within {self.pingpong_window_sec}s"
                )
                return self._handle_trip(
                    reason=reason,
                    pattern="pingpong",
                    events=ordered_pp,
                )

        # Check 3: Duration-agnostic same-scene no-progress repeat
        # Catches slow (e.g. 14-20s) loops like F9 ego_gift spinning indefinitely
        repeat_events: list[dict[str, Any]] = []
        for ev in reversed(self.dispatches):
            if now_ts - ev["timestamp"] > self.same_scene_repeat_window_sec:
                break
            if ev["scene"] == scene:
                repeat_events.append(ev)
            else:
                break

        repeat_limit = (
            self.post_recover_repeat_max
            if self.recovery_count > 0
            else self.same_scene_repeat_max
        )
        if self.same_scene_repeat_max > 0 and len(repeat_events) >= repeat_limit:
            ordered_repeats = list(reversed(repeat_events))
            reason = (
                f"Same-scene no-progress repeat detected: {len(repeat_events)} "
                f"consecutive dispatches of '{scene}' within "
                f"{self.same_scene_repeat_window_sec}s"
            )
            return self._handle_trip(
                reason=reason,
                pattern="same_scene_repeat",
                events=ordered_repeats,
            )

        return OscillationVerdict(action="ok")

    def _handle_trip(
        self,
        *,
        reason: str,
        pattern: str,
        events: list[dict[str, Any]],
    ) -> OscillationVerdict:
        if self.recovery_count < self.max_recoveries:
            self.recovery_count += 1
            # Clear dispatches window so recovery action gets a clean slate
            self.dispatches.clear()
            return OscillationVerdict(
                action="recover",
                reason=reason,
                pattern=pattern,
                window_events=events,
            )
        return OscillationVerdict(
            action="abort",
            reason=reason,
            pattern=pattern,
            window_events=events,
        )


# ============================================================================
# Staleness Check
# ============================================================================


def check_heartbeat_staleness(
    heartbeat_path: Path | str,
    *,
    now: float | None = None,
    default_stale_sec: float = 480.0,
    extreme_battle_stale_sec: float = 720.0,
) -> tuple[bool, dict[str, Any]]:
    """Check whether a heartbeat file indicates stale or deadlocked progress.

    Returns:
        (is_stale, info_dict)
    """
    path = Path(heartbeat_path)
    if not path.is_file():
        return False, {"status": "missing", "path": str(path)}

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, {"status": "corrupt", "path": str(path), "error": str(exc)}

    t = time.time() if now is None else float(now)
    last_progress_at = float(data.get("last_progress_at") or data.get("timestamp") or data.get("last_touch_at") or t)
    last_touch_at = float(data.get("last_touch_at", last_progress_at))
    scene = str(data.get("scene", "unknown"))
    floor = int(data.get("floor", 0))
    progress_seq = int(data.get("progress_seq", 0))

    threshold_sec = float(
        extreme_battle_stale_sec if (scene in {"battle", "extreme_battle"} and floor >= 8) else default_stale_sec
    )
    stale_sec = max(0.0, t - last_progress_at)
    is_stale = stale_sec >= threshold_sec

    info: dict[str, Any] = {
        "status": "ok",
        "is_stale": is_stale,
        "stale_sec": round(stale_sec, 2),
        "threshold_sec": threshold_sec,
        "floor": floor,
        "scene": scene,
        "progress_seq": progress_seq,
        "last_progress_at": last_progress_at,
        "last_touch_at": last_touch_at,
    }
    if "modules_before" in data:
        info["modules_before"] = data["modules_before"]
    return is_stale, info


# ============================================================================
# Handoff Packet Generation & Persistence
# ============================================================================


def build_handoff_packet(
    *,
    mode: str = "endless_15f",
    outcome: str = "unknown",
    reason: str = "",
    max_floor: int = 0,
    elapsed_sec: float = 0.0,
    battle_total_time: float = 0.0,
    telemetry: dict[str, Any] | None = None,
    health_gate: dict[str, Any] | None = None,
    last_progress: dict[str, Any] | None = None,
    last_battle: dict[str, Any] | None = None,
    transitions: list[dict[str, Any]] | None = None,
    forensic_image_path: str | Path | None = None,
    timestamp: float | None = None,
) -> dict[str, Any]:
    """Produce a compact structured JSON packet for Execution ↔ Analysis handoff."""
    ts = time.time() if timestamp is None else float(timestamp)
    progress = dict(last_progress or {})
    history = progress.pop("recent_transitions", None)
    # The heartbeat already contains the same history. Keep it only once.
    recent = list((transitions or history or [])[-12:])

    packet = {
        "schema_version": 1,
        "timestamp": ts,
        "mode": mode,
        "outcome": outcome,
        "reason": reason,
        "max_floor": int(max_floor),
        "elapsed_sec": round(float(elapsed_sec), 2),
        "battle_total_time": round(float(battle_total_time), 2),
        "telemetry": dict(telemetry) if telemetry else {},
        "health_gate": dict(health_gate) if health_gate else {},
        "last_progress": progress,
        "recent_transitions": recent,
        "forensic_image_path": str(forensic_image_path) if forensic_image_path else "",
    }
    if last_battle:
        # The budget has been detached by the time the final heartbeat is read.
        # Keep accepted evidence separate from raw OCR and stale health metrics.
        packet["last_battle"] = {k: v for k, v in last_battle.items() if k != "recent_wave_turns"}
    if len(_compact_json(packet).encode("utf-8")) >= 3072:
        packet["history_compacted"] = True
        packet["recent_transitions"] = [
            {key: row[key] for key in ("seq", "floor", "scene", "timestamp") if key in row}
            for row in recent if isinstance(row, dict)
        ]
        while packet["recent_transitions"] and len(_compact_json(packet).encode("utf-8")) >= 3072:
            packet["recent_transitions"].pop(0)
    return packet


def write_handoff_packet(path: Path | str, packet: dict[str, Any]) -> Path:
    """Atomically write handoff packet to path and return resolved Path."""
    target = Path(path)
    _atomic_write_json(target, packet, compact=True)
    return target
