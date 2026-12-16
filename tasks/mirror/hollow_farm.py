"""Inputs for the isolated Hard 5 trial. Unknown menus are left for review."""
from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from module.expert.hollow_farm import (
    BOSS_PAIR,
    FELL_BULLET,
    HOLLOW,
    PRIDE_PAIR,
    blocked_ui,
    exact_ego_target,
    first_attempt,
    hollow_overclock_target,
    lineup_plan,
    order_for,
    roster_matches,
    second_floor_pair,
    verified_slots,
)

# Packed 6 x 10 masks for the 1440p map counters 0..9. The top right of
# deployment shows team affinities and costs, not resources in inventory.
_MAP_DIGITS = (
    0xFF3CF3CF3CF3FFF, 0x7FF1C71C73CF3C7, 0xFF38C33FCC30E3F, 0xFF30C73C30D3FFF, 0xC30C73CFF0C30C3,
    0xFF0C30FC30C3FFF, 0xFF3C30C3FCF3FFF, 0xFC718630C30C30C, 0xFF3CF3FFFCF3FFF, 0xFF3CF3FC30D3FFF,
)


def read_map_sins(frame) -> dict[str, int]:
    """Require a centered single digit for a low reserve before Hollow or Fell Bullet."""
    if getattr(frame, "mode", None) != "RGB" or frame.size != (2560, 1440):
        return {}
    strip = np.asarray(frame.crop((830, 50, 1600, 108)), dtype=np.int16)
    r, g, b = strip.transpose(2, 0, 1)
    red = (r > 95) & (r > 3*g) & (r > 3*b)
    blue = (b > 67) & (b > r+29) & (g > r+14) & (b > g+12)
    if red[12:48, 40:68].sum() < 480 or blue[12:48, 651:679].sum() < 390:
        return {}
    gold = ((r >= 124) & (r-g >= 8) & (r-g <= 60) & (g-b >= 19) & (g-b <= 75)).astype(np.uint8)
    counts = {}
    for name, center in (("wrath", 115), ("pride", 725)):
        cell = gold[:, center-34:center+34]
        components = [s for s in cv2.connectedComponentsWithStats(cell)[2][1:] if s[4] >= 16]
        if len(components) != 1:
            continue
        x, y, w, h, area = components[0]
        if not (abs(x + w/2 - 34) <= 2 and 8 <= y <= 10 and 38 <= h <= 42 and 9 <= w <= 19 and area >= 200):
            continue
        pixels = cv2.resize(cell[y:y+h, x:x+w].astype(np.float32), (6, 10), interpolation=cv2.INTER_AREA)
        code = int.from_bytes(np.packbits(pixels > .51).tobytes(), "big") >> 4
        (best, digit), (second, _) = sorted(((code ^ v).bit_count(), i) for i, v in enumerate(_MAP_DIGITS))[:2]
        if best <= 5 and second - best >= 3 and (w <= 12 if digit == 1 else w >= 16):
            counts[name] = digit
    return counts


def _opening_without_wave(battle: Any, previous: Any, frame: np.ndarray | None,
                          layout: list[bool]) -> bool:
    """Two already captured 1440p views of TURN 1. Never infer a wave from ENEMY."""
    if previous is None or frame is None or frame.shape != (1440, 2560, 3) or frame.dtype != np.uint8:
        return False
    before = np.asarray(previous)
    if before.shape != (1440, 2560) or before.dtype != np.uint8 or battle._fielded_layout(before) != layout:
        return False
    # OCR reads the red ENEMY as ENEMT in color on the archived F4 opening.
    # Compare both HUDs in grayscale. Reject later kills and changes of denominator.
    first = before[15:195, 15:235]
    fresh = cv2.cvtColor(frame[15:195, 15:235], cv2.COLOR_BGR2GRAY)
    # The two grayscale conversions of a static HUD differ by at most one
    # level in both samples. Read the full text on the first view and
    # independently verify the isolated numeral on the new one in that case.
    stable = cv2.norm(first, fresh, cv2.NORM_INF) <= 1
    counts = []
    for crop in ((first,) if stable else (first, fresh)):
        text = battle._default_ocr_text(crop).strip().upper()
        match = re.fullmatch(r"(?:0/([1-9]\d?)\s+ENEMY|ENEMY\s+0/([1-9]\d?))\s+TURN\s+1", text)
        if match:
            counts.append(match[1] or match[2])
        elif text == "TURN 1" and crop[20:93, 8:192].max() < 100:
            # The absent upper box peaked at 88 in the captured opening.
            # A visible panel with unreadable text must not pass this branch.
            counts.append(None)
        else:
            return False
        if battle._read_turn_digits(fresh if stable else crop) != "1":
            return False
    return stable or counts[0] == counts[1]


def _wheel_target(frame: np.ndarray, rows: list[dict], ego: str, read: Callable) -> tuple[int, int] | None:
    """Recover an isolated punctuation fragment, never infer a skill from its slot."""
    target = exact_ego_target(rows, ego)
    if target or ego != HOLLOW or frame.shape != (1440, 2560, 3) or blocked_ui(rows):
        return target
    titles = [r for r in rows if 1350 <= r["cx"] <= 1790 and 661 <= r["cy"] <= 728]
    if (len(titles) != 1 or titles[0]["text"] not in ("(", "（")
            or not 0 < (titles[0].get("score") or 0) < .8):
        return None
    x, y = titles[0]["cx"], titles[0]["cy"]
    if not (isinstance(x, int) and isinstance(y, int) and 1450 <= x <= 1650 and 686 <= y <= 704):
        return None
    words = "".join(r["text"].replace(" ", "") for r in rows)
    if ("空洞" in words or "不足" in words or words.count("[无法拼点]") != 1
            or "无法" in words.replace("[无法拼点]", "")):
        return None
    for name, dx, dy in (("表象放射器", -620, 0), ("侵蚀概率", -80, -340),
                         ("更多信息", 155, -397), ("[无法拼点]", -82, 176)):
        hits = [r for r in rows if r["text"].replace(" ", "") == name and abs(r["cx"] - x - dx) <= 50]
        if (len(hits) != 1 or abs(hits[0]["cy"] - y - dy) > 15
                or not .9 <= (hits[0].get("score") or 0) <= 1):
            return None

    # Dimmed cards can still have legible names. Require bright lettering, then
    # an intact localized name and its independently segmented words on this frame.
    label = frame[y-13:y+13, x-107:x+107]
    if (label.mean(axis=2) > 150).mean() < .06:
        return None

    def matches(row, text, cx, cy):
        value = row["text"].replace(" ", "").replace("（", "(").replace("）", ")").lower()
        return (value == text and .93 <= (row.get("score") or 0) <= 1
                and abs(row["cx"] - cx) <= 8 and abs(row["cy"] - cy) <= 5)

    line = read(frame[y-36:y+36, x-165:x+165])
    if len(line) != 1 or not matches(line[0], "空洞(letrou)", 165, 36):
        return None
    pieces = read(frame[y-24:y+24, x-130:x+130])
    if (len(pieces) != 2 or not matches(pieces[0], "空洞(le", 98, 24)
            or not matches(pieces[1], "trou)", 174, 24)):
        return None
    card = dict(line[0], cx=x-165+line[0]["cx"], cy=y-36+line[0]["cy"])
    return exact_ego_target([*rows, card], ego)


class TrialStopped(RuntimeError):
    """Do not navigate away from an unverified roster or battle panel."""


class HollowFarm:
    def __init__(self, read: Callable, record: Callable, capture: Callable):
        self.read = read
        self.record = record
        self.capture = capture
        self.ego: str | None = None
        self.attempted = False
        self.floor = 0
        self._deployment: dict[int, np.ndarray] = {}
        self._restart_boss_route: dict | None = None
        self._prepared = self._fresh_opening = False
        self._sampled: set[str] = set()
        self._missed_hollow = False
        self._solo_restarts = 0
        self._hold_samples: set[tuple[str, str]] = set()
        self._hold_tags: tuple[str, ...] = ()
        self._playback: tuple[str, float, int] | None = None
        self._opening_budget = None
        self._opening: dict = {}
        self._stills: dict[str, Any] = {}

    def verify_roster(self) -> None:
        from module.automation import auto

        image = auto.take_screenshot(gray=False)
        verified = (image is not None and image.size == (2560, 1440)
                    and roster_matches(self.read(image), deployment=True))
        try:
            self.capture("roster_verified" if verified else "roster_unknown", image)
        except OSError as exc:
            logging.warning("第九编队选队画面保存失败，保留核验结果 %s", exc)
        if not verified:
            raise TrialStopped("未核实第九编队选队页、两名65级蜘蛛巢人格或基础默尔索，未提交队伍")
        self.record("roster_verified", 0, None)

    def prepare(self, floor: int, route: dict | None) -> None:
        """Verify exact selected slots. Do not clear a retained correct formation."""
        self._prepared = self._fresh_opening = False
        from module.automation import auto
        from tasks.teams.team_formation import (
            _find_selected_badges,
            _map_selected_matches_to_slots,
            read_battle_sinner_counts,
            team_formation,
        )

        if self._restart_boss_route is not None:
            # The post-login map can lose its outgoing edge. Only reuse the
            # verified entry while this board reports no conflicting route.
            if floor == 1 and (route is None or route == {"direction": None, "map_alive": 12}):
                route = self._restart_boss_route
            else:
                self._restart_boss_route = None
        plan, shortfall = lineup_plan(floor, route)
        if not plan:
            raise TrialStopped("未确认困五楼层，保留备战画面")

        def lineup() -> tuple[set[int], int | None]:
            if auto.take_screenshot() is None or not (anchor := auto.find_element("teams/identify_assets.png")):
                raise TrialStopped("未能识别困五备战界面")
            selected = _find_selected_badges(1.0)
            slots = _map_selected_matches_to_slots(selected, anchor, 1.0)
            if len(slots) != len(selected):
                raise TrialStopped("无法确认所有已选罪人")
            count, _ = read_battle_sinner_counts(1.0)
            return slots, count

        self._deployment = {}
        slots, count = lineup()
        support = plan == HOLLOW and second_floor_pair(
            floor, route, slots, count, missed=self._missed_hollow, solo_restarts=self._solo_restarts)
        if support:
            plan = BOSS_PAIR
        retained = verified_slots(slots, count, plan)
        pair = plan in (BOSS_PAIR, PRIDE_PAIR)
        if not retained:
            if pair and slots == {1} and count == 1:
                # The only deployed slot is Faust. Add Yi Sang once, then read both badges.
                team_formation([1] + [0] * 11, clear_first=False)
            else:
                team_formation(order_for(plan), clear_first=bool(slots) or count != 0)
            slots, count = lineup()
        if not verified_slots(slots, count, plan) or (support and count != 2):
            self.capture("formation_unknown", auto.screenshot)
            raise TrialStopped("实际出战位置与困五阵容不符")
        if plan == FELL_BULLET:
            from module.expert.extreme_battle import deployment_portraits

            self._deployment = deployment_portraits(auto.screenshot)
        self.floor = floor
        self.ego = None if pair else plan
        self._prepared = self.ego is not None
        if support:
            if not retained:
                self.record("support_after_retries", floor, None)
            elif not self._solo_restarts:
                self.record("retained_after_miss", floor, None)
        elif pair:
            self.record("boss_pair" if plan == BOSS_PAIR else "pride_pair", floor, None)
        elif shortfall:
            self.record("fell_shortfall", floor, plan)
        self.record("retained" if retained else "formed", floor, self.ego)

    def restore_first_boss(self, info: dict, route: dict | None) -> None:
        """Remember the actual entered node only after a verified restart to the map."""
        if (info.get("hollow_restart") is not True or info.get("resumed_scene") != "mirror_map"
                or info.get("floor") != 1 or info.get("attempt") != 2 or not info.get("confirmed_pack")
                or info.get("last_wave_turn") != [1, 1, 1] or lineup_plan(1, route)[0] != BOSS_PAIR):
            raise TrialStopped("未确认重登前的一层首领节点")
        self._restart_boss_route = route

    def restore_unassigned(self, info: dict) -> None:
        """Only after the runner rechecked the original solo battle on two fresh frames."""
        if (self.ego or self._prepared or not info.get("hollow_controls")
                or info.get("resumed_scene") != "battle" or info.get("floor") != 1
                or info.get("last_wave_turn") != [1, 1, 1]):
            raise TrialStopped("未核实九队原局首回合")
        self.floor, self.ego, self._prepared = 1, HOLLOW, True

    def start_battle(self) -> None:
        self._restart_boss_route = None
        self._solo_restarts = 0
        self._fresh_opening, self._prepared = self._prepared, False
        self.attempted = False
        self._playback = None
        self._opening_budget = None
        self._opening = {}
        self._hold_tags = ()
        self._stills.clear()

    def track_submission(self) -> None:
        """Sample the first changed submission per E.G.O, without adding a screen read."""
        if self.ego and self.ego not in self._sampled:
            self._playback = (self.ego, time.monotonic(), 0)

    def sample_playback(self, frame: Any, *, budget: Any = None) -> None:
        if self._playback is None or frame is None or budget is not self._opening_budget:
            return
        ego, start, index = self._playback
        elapsed = time.monotonic() - start
        if elapsed > 8.0 or self.ego != ego:
            self._playback = None
            return
        if elapsed < index:
            return
        tag = f"playback_{ego}_{index}"
        if self.capture(tag, frame):
            self._opening.setdefault("playback", []).append(
                dict(image=f"hollow_{tag}.png", after_submit_sec=round(elapsed, 3)))
            self._sampled.add(ego)
        self._playback = (ego, start, index+1) if index < 5 else None

    def play_turn(self, budget: Any) -> bool:
        """One opportunity per encounter. Return True only after submitting the turn."""
        # A second dispatch may see WAVE 1 TURN 1 again. Only prepare()
        # can authorize another wheel, even when the roster is retained.
        if self.attempted or not self._fresh_opening or not self.ego or not budget:
            return False
        self.attempted = True
        self._opening_budget = budget
        self._opening = dict(floor=self.floor, ego=self.ego, actions=[])
        start = time.monotonic()
        try:
            return self._play_opening(budget)
        finally:
            self._opening["elapsed_sec"] = round(time.monotonic() - start, 3)

    def _unverified_hold(self, reason: str, index: int, assigned: np.ndarray) -> None:
        """Keep one comparison per failure mode, from the exact slot held in this fight."""
        self._note(reason)
        ego = self.ego
        wheel = self._stills.get(f"wheel_{ego}_{index}")
        held = self._stills.get(f"held_{ego}")
        self._stills.clear()
        if not ego or (ego, reason) in self._hold_samples or wheel is None or held is None:
            return
        self._hold_samples.add((ego, reason))
        self._hold_tags = tuple(f"{reason}_{ego}_{index}_{stage}" for stage in ("assigned", "wheel", "held"))
        self._stills.update(zip(self._hold_tags, (assigned, wheel, held), strict=True))

    def opening_for(self, budget: Any) -> dict | None:
        if budget is not None and self._opening_budget is budget:
            if (self._opening.get("ego") == HOLLOW and self._opening.get("floor") in (1, 2)
                    and getattr(budget, "exit_scene", None) in ("mirror_map", "reward_card", "gift_card")
                    and not getattr(budget, "expired", True)):
                actions = self._opening["actions"]
                if self._opening["floor"] == 1:
                    self._missed_hollow = (len(actions) >= 2 and actions[-1] == "submitted"
                                           and actions[-2] in ("wheel_not_open", "target_unverified",
                                                               "wheel_open_after_hold", "slot_unchanged"))
                elif actions[-1:] == ["submitted"]:
                    restarts = getattr(budget, "restarts", None)
                    if type(restarts) is int and restarts >= 2:
                        self._solo_restarts = restarts
            # Flush away from the input path. The first wheel in a run may
            # belong to a different fight than the first sampled submission.
            self._playback = None
            sampled = bool(self._opening.get("playback"))
            if self._hold_tags:
                # File creation is exclusive. A partial write or an earlier file
                # must never supply a missing frame for this turn.
                if all(self.capture(tag, self._stills[tag]) for tag in self._hold_tags):
                    self._opening["hold_frames"] = [f"hollow_{tag}.png" for tag in self._hold_tags]
                self._hold_tags = ()
                self._stills.clear()
            for name, frame in self._stills.items():
                tag = f"selection_{name}" if sampled else name
                saved = self.capture(tag, frame)
                if sampled and saved:
                    self._opening.setdefault("selection", []).append(f"hollow_{tag}.png")
            self._stills.clear()
            return dict(self._opening, actions=list(self._opening["actions"]))
        return None

    def _note(self, action: str) -> None:
        self._opening["actions"].append(action)
        self.record(action, self.floor, self.ego)

    def _select_overclock(self, battle: Any, held: np.ndarray, rows: list[dict],
                          before: tuple[int, int], width: int) -> np.ndarray | None:
        """Holding may only preview the overclock. Never tap a normal card or retry this input."""
        from module.automation import auto

        if self.ego != HOLLOW or width != 1:
            return None
        target = hollow_overclock_target(held, rows, before)
        if target is None:
            return None
        started = time.monotonic()
        fresh = battle._safe_color_screenshot(retries=1)
        if fresh is None or fresh is held or np.shares_memory(fresh, held):
            raise TrialStopped("空洞超频预览缺少新画面，未点选")
        check = hollow_overclock_target(fresh, self.read(fresh), before)
        if check is None or abs(check[0] - target[0]) > 4:
            raise TrialStopped("空洞超频预览或位置改变，未点选")
        auto.check_stop()
        # Local 1440p verification took 0.6–1.1 s. Never act on a delayed
        # recognition or a frame that waited through a pause.
        if time.monotonic() - started > 2.5:
            raise TrialStopped("空洞超频复核超时，未点选")
        if auto.mouse_click(*check) is not True:
            raise TrialStopped("空洞超频点选未确认，禁止重复点击")
        self._note("overclock_tap")
        time.sleep(.4)
        result = battle._safe_color_screenshot(retries=1)
        if result is None:
            raise TrialStopped("点选空洞超频后未取得战斗画面，禁止重复点击")
        return result

    def _play_opening(self, budget: Any) -> bool:
        from module.automation import auto
        from module.expert import extreme_battle as battle

        marker = budget.last_marker
        frame = battle._safe_color_screenshot(retries=1)
        layout = battle._fielded_layout(frame)
        # A chain battle can display ENEMY or no upper panel instead of WAVE.
        # Only the first dispatch after a verified deployment can use TURN alone.
        turn_only = (marker is None and not budget.recent_markers
                     and not budget.restarts and not budget.advances and not budget._handover_retry
                     and layout == [True] * max(order_for(self.ego))
                     and _opening_without_wave(battle, auto.screenshot, frame, layout))
        if (frame is None or frame.shape[:2] != (1440, 2560)
                or not (turn_only or first_attempt(marker, layout, self.ego))):
            self._note("bar_unconfirmed")
            self.capture("bar", frame)
            return False
        width = len(layout)
        if not (battle._compact_lit_gear(frame, 1.0, opening_slots=width)
                or battle._opening_assignment_visible(frame, width)):
            self._note("bar_unconfirmed")
            self.capture(f"controls_{self.ego}", frame)
            raise TrialStopped("困五首回合未确认胜率和伤害按钮，保留当前画面")

        if turn_only:
            self._note("opening_turn_only")
        # Lock in ordinary targeting first. Replacing the lower action happens after Win Rate.
        auto.key_press("p")
        time.sleep(.35)
        current = battle._safe_color_screenshot(retries=1)
        if not battle._compact_lit_gear(current, 1.0, opening_slots=width):
            self.capture(f"assignment_{self.ego}", current)
            raise TrialStopped("自动选牌后未确认相同战斗栏")
        changed = False
        indices = list(range(width))
        if self.ego == FELL_BULLET and self._deployment:
            order = battle.paired_opening_order(self._deployment, frame, current)
            # Only skip Meursault's wheel when both are identified. The wheel
            # still needs Yi Sang's base E.G.O and the exact Fell Bullet label.
            if order in ((1, 5), (5, 1)):
                indices = [order.index(1)]
                self._note("owner_right" if indices[0] else "owner_left")
        for probe, index in enumerate(indices):
            x = round(battle._LATTICE_CENTER_1440 + (index - (len(layout) - 1) / 2) * battle._LATTICE_PITCH_1440)
            # A 650 ms press left the assigned bar visible on the first boss.
            # Use the expert controller's 950 ms duration, still one press per portrait.
            battle._long_press_portrait(x, battle._SLOT_PORTRAIT_Y_1440, .95)
            self._note("wheel_probe")
            time.sleep(.35)
            wheel = battle._safe_color_screenshot(retries=1)
            self._stills[f"wheel_{self.ego}_{index}"] = wheel
            if wheel is None:
                raise TrialStopped("未读到轮盘画面")
            rows = self.read(wheel)
            if blocked_ui(rows):
                raise TrialStopped("轮盘出现未核实的提示，保持原界面")
            if not any("侵蚀" in r["text"] or "更多信息" in r["text"] for r in rows):
                if battle._compact_lit_gear(wheel, 1.0, opening_slots=width):
                    self._note("wheel_not_open")
                    break
                raise TrialStopped("轮盘和战斗栏均未确认")
            target = _wheel_target(wheel, rows, self.ego, self.read)
            if not target:
                self._note("target_unverified")
                battle._dismiss_ego_wheel_if_open(wheel, 1.0, known_open=True)
                if probe + 1 < len(indices) and not self._ready(battle, layout):
                    raise TrialStopped("无法确认已回选牌界面")
                continue

            self._note("hold_attempt")
            battle._long_press_portrait(*target, .8)
            time.sleep(.4)
            after = battle._safe_color_screenshot(retries=1)
            self._stills[f"held_{self.ego}"] = after
            if after is None:
                raise TrialStopped("长按后未获得画面")
            if battle._is_ego_wheel_open(after)[0]:
                panel = self.read(after)
                if blocked_ui(panel):
                    raise TrialStopped("长按后出现未核实提示")
                picked = self._select_overclock(battle, after, panel, target, width)
                if picked is not None:
                    self._stills[f"overclock_{self.ego}"] = after
                    after = picked
                    self._stills[f"held_{self.ego}"] = after
                if picked is None or battle._is_ego_wheel_open(after)[0]:
                    if picked is not None and blocked_ui(self.read(after)):
                        raise TrialStopped("空洞选取后出现未核实提示，保留现场")
                    self._unverified_hold("wheel_open_after_hold", index, current)
                    battle._dismiss_ego_wheel_if_open(after, 1.0, known_open=True)
                    break
            if battle._fielded_layout(after) != layout:
                raise TrialStopped("长按后未确认原战斗栏")
            # A changed skill graphic is evidence of a change, never proof of corrosion or damage.
            if lower_slot_changed(current, after, x):
                changed = True
                if self.ego not in self._sampled:
                    self._stills[f"assigned_{self.ego}"] = current
                self._note("skill_changed")
                battle._ensure_ego_slot_chained(x, 1.0)
            else:
                self._unverified_hold("slot_unchanged", index, current)
            break
        if not self._ready(battle, layout):
            raise TrialStopped("未确认困五选牌界面，停止提交")
        auto.key_press("enter")
        self._note("submitted")
        if changed:
            self.track_submission()
        return True

    @staticmethod
    def _ready(battle: Any, layout: list[bool]) -> bool:
        frame = battle._safe_color_screenshot(retries=1)
        return bool(battle._compact_lit_gear(frame, 1.0, opening_slots=len(layout))
                    and not battle._is_ego_wheel_open(frame)[0])


def lower_slot_changed(before: np.ndarray, after: np.ndarray, x: int) -> bool:
    """Compare the lower skill art at 1440p. Ignore small animation differences."""
    if before.shape != after.shape or before.shape[:2] != (1440, 2560) or not 100 < x < 2460:
        return False
    region = np.s_[1090:1190, x-50:x+50]
    diff = cv2.absdiff(before[region], after[region])
    return bool((diff.mean(axis=2) > 32).mean() > .4)
