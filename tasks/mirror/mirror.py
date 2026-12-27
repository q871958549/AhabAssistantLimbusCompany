import re
import time
from functools import cache
from pathlib import Path

import numpy as np

from module.automation import auto
from module.automation.screenshot import ScreenShot
from module.config import TeamSetting, cfg
from module.decorator.decorator import begin_and_finish_time_log
from module.expert.mirror_advisor import MirrorExpertAdvisor
from module.expert.progress_watchdog import (
    OscillationBreaker,
    ProgressHeartbeat,
    compute_frame_signature,
    frame_signature_distance,
)
from module.logger import log
from module.my_error.my_error import (
    InputAttributeError,
    backMainWinError,
    cannotOperateGameError,
    unableToFindTeamError,
)
from module.ocr import ocr
from tasks import all_systems, observe_system, start_gift
from tasks.base.back_init_menu import back_init_menu, dismiss_battle_defeat_modal, handle_mirror_save_prompt
from tasks.base.make_enkephalin_module import make_enkephalin_module
from tasks.base.retry import retry
from tasks.battle import battle
from tasks.battle.battle import DefenseForSoloState
from tasks.event import event_handling
from tasks.event.needle import NeedleReceipt, dance_story
from tasks.mirror.get_floor import get_floor
from tasks.mirror.in_shop import Shop
from tasks.mirror.node_entry import NodeHeld, deep_route, enter_node, intercept
from tasks.mirror.reward_card import get_reward_card
from tasks.mirror.search_road import (
    MirrorMap,
    search_road_default_distance,
    search_road_farthest_distance,
    search_road_simple_keyboard,
)
from tasks.mirror.select_theme_pack import select_theme_pack, switch_theme_pack_difficulty
from tasks.teams.team_formation import check_team, load_team_code_in_game, select_battle_team, team_formation
from utils.image_utils import ImageUtils


# 输出时间统计
def to_log_with_time(msg, elapsed_time):
    # 将总秒数转换为小时、分钟和秒
    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    time_string = f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"
    log.info(f"{msg} 总耗时:{time_string}")


class Mirror:
    def __init__(self, team_setting: TeamSetting, team_num: int):
        team_setting = team_setting.model_copy(deep=True)  # 避免修改原始配置
        self.logger = log
        self.team_order = team_num
        self.sinner_team = team_setting.sinner_order  # 选择的罪人序列
        self.team_number = team_setting.team_number  # 选择的编队名
        self.shop = Shop(team_setting)
        self.system = all_systems[team_setting.team_system]  # 选择的体系
        self.avoid_skill_3 = team_setting.avoid_skill_3  # 是否避免使用3技能
        self.prioritize_skill_3 = team_setting.prioritize_skill_3  # 是否优先使用3技能
        # 开局星光加成
        self.opening_bonus = team_setting.opening_bonus
        self.use_starlight = team_setting.use_starlight
        # 自选奖励卡优先度
        self.reward_cards = team_setting.reward_cards
        self.reward_cards_select = team_setting.reward_cards_select
        # 自选开局饰品
        self.opening_items = team_setting.opening_items
        self.opening_items_select = team_setting.opening_items_select
        self.opening_items_system = team_setting.opening_items_system
        self.re_formation_each_floor = team_setting.re_formation_each_floor  # 是否每层重新配队
        self.normal_to_hard_floor = team_setting.normal_to_hard_floor
        # 第二体系
        self.second_system = team_setting.second_system  # 启用第二体系
        self.second_system_select = team_setting.second_system_select  # 选择的第二体系
        self.second_system_setting = team_setting.second_system_setting  # 第二体系策略

        self.observe_ego_gift = team_setting.observe_ego_gift  # 是否需要观测EGO饰品
        self.observe_ego_gift_selected = team_setting.observe_ego_gift_selected  # 用户选择的观测EGO饰品列表

        self.defense_first_round = team_setting.defense_first_round  # 是否第一回合全员防御
        self.defense_for_solo = team_setting.defense_for_solo  # 是否小指良单通连续防御
        self.defense_for_solo_state = (
            DefenseForSoloState(team_setting.defense_for_solo_turns) if team_setting.defense_for_solo else None
        )

        self.start_time = time.time()
        self.first_battle = True  # 判断是否首次进入战斗，如果是则重新配队
        self.hard_mode = cfg.hard_mirror
        self.hard_reward_eligible = self.hard_mode  # 第一层是否以困难模式进行
        self.use_custom_theme_pack_weight = team_setting.use_custom_theme_pack_weight  # 是否启用自定义主题包权重
        # 统计时间
        self.find_road_total_time = 0
        self.battle_total_time = 0
        self.shop_total_time = 0
        self.event_total_time = 0
        self.event_times = 0

        self.floor = 0
        self._pre_battle_map_alive: int | None = None
        self._last_hud_sample_ts: float = 0.0
        self.theme_pack_timing_start_count = 0  # 从卡包页开始计时的次数，标识完整计时的楼层数
        self.current_floor_start_time = None  # 当前层开始计时的时刻
        self.current_floor_time_complete = False  # 从卡包页开始计时是完整的一层计时
        self.floor_detect_failed = False  # 本层楼层识别已失败，进入新的层前不再重试，避免持续失败带来的卡死
        self.LOOP_COUNT = 250

        self.mirror_map = MirrorMap(hard_mode=self.hard_mode)

        self.pass_coins = None

        self.bequest_from_the_previous_game = False
        self.endless_mode = bool(getattr(cfg, "endless_15f_mode", False))
        self.expert_advisor = MirrorExpertAdvisor(archetype=self.system, hard_mode=self.hard_mode)
        self.expert_advisor.health_gate.use_starlight = bool(getattr(self.shop, "shop_fuse_use_starlight", False))
        self.shop.expert_advisor = self.expert_advisor
        self.entry_starlight: int | None = None
        self.floor1_starlight: int | None = None
        self.last_map_starlight: int | None = None
        self.settle_on_hopeless: bool = False
        self._request_forfeit_settle: bool = False
        self._forfeit_clicked: bool = False
        self._forfeit_settle_attempts: int = 0
        self._consecutive_battle_stalls: int = 0
        self._force_extreme_next_battle: bool = False
        self._last_battle_stalled: bool = False
        self._entry_starlight_shot_path: str | None = None

        self.progress_heartbeat: ProgressHeartbeat | None = None
        self.oscillation_breaker = OscillationBreaker()
        self.oscillation_abort_reason: str | None = None
        self.last_forensic_image_path: str | None = None
        self._last_scene_name: str | None = None
        self._last_floor_seen: int = 0
        self._last_frame_sig: str = ""
        self._last_gift_pick_exited: bool = False

    def _time_call(self, fn, *args, **kwargs):
        """调用 fn 并返回 (result, elapsed_time)，用于显式计时替代装饰器返回值。"""
        start = time.time()
        result = fn(*args, **kwargs)
        return result, time.time() - start

    def _save_forensic_screenshot(self) -> str | None:
        self.last_forensic_image_path = None
        try:
            # Extreme battles capture independently of auto.screenshot. That
            # cache can show a much earlier animation, even during a stall.
            capture = getattr(auto, "take_monitor_screenshot", None)
            shot = capture(gray=False, max_age=0.0) if callable(capture) else auto.take_screenshot()
            if shot is None:
                return None
            out_dir = (
                Path(self.progress_heartbeat.path).parent
                if (self.progress_heartbeat is not None and self.progress_heartbeat.path is not None)
                else Path("recordings/anomalies")
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            img_path = out_dir / f"stuck_oscillation_f{self.floor}_{int(time.time())}.jpg"
            if hasattr(shot, "convert"):
                rgb_shot = shot.convert("RGB")
            else:
                from PIL import Image

                rgb_shot = Image.fromarray(shot).convert("RGB")
            rgb_shot.save(img_path, format="JPEG", quality=85)
            self.last_forensic_image_path = str(img_path)
            return str(img_path)
        except Exception as exc:
            log.warning(f"[Watchdog] Failed to save forensic screenshot: {exc}")
            return None

    @staticmethod
    def _dedup_gift_cards(buttons, scale: float = 1.0) -> list:
        """Sort left-to-right by X and deduplicate anchors within min_dx = 180.0 * scale."""
        if not buttons:
            return []
        sorted_btns = sorted(buttons, key=lambda pt: pt[0])
        min_dx = 180.0 * float(scale)
        deduped = []
        for pt in sorted_btns:
            if not any(abs(pt[0] - kept[0]) < min_dx for kept in deduped):
                deduped.append(pt)
        return deduped

    def _record_scene_dispatch(
        self,
        scene: str,
        duration_sec: float,
        *,
        advanced: bool | None = None,
        detail: str = "",
    ) -> bool:
        """Record a scene dispatch with the heartbeat and oscillation circuit breaker.

        Returns True ONLY when OscillationBreaker triggers 'abort'.
        """
        frame_sig = compute_frame_signature(getattr(auto, "screenshot", None))
        cur_floor = self.floor or 0
        floor_advanced = cur_floor > (self._last_floor_seen or 0)
        scene_changed = (self._last_scene_name is not None and scene != self._last_scene_name)
        frame_changed = bool(
            frame_sig and self._last_frame_sig and frame_signature_distance(frame_sig, self._last_frame_sig) >= 8
        )

        if scene == "ego_gift":
            true_advanced = bool(getattr(self, "_last_gift_pick_exited", False)) or floor_advanced or frame_changed
        elif scene in {"battle", "extreme_battle"}:
            if getattr(self, "_last_battle_stalled", False):
                true_advanced = floor_advanced or scene_changed or frame_changed
            else:
                true_advanced = (duration_sec >= 8.0) or floor_advanced or scene_changed
        elif scene == "search_road":
            # Panning, overlays and repeated Enter attempts can all change the
            # image without leaving this map. Only a new scene/floor resets retries.
            true_advanced = floor_advanced or scene_changed
        elif scene == "theme_pack":
            true_advanced = floor_advanced or scene_changed or frame_changed
        else:
            true_advanced = floor_advanced or scene_changed or frame_changed
            if advanced is not None:
                true_advanced = true_advanced or advanced

        self._last_scene_name = scene
        self._last_floor_seen = cur_floor
        if frame_sig:
            self._last_frame_sig = frame_sig

        if self.progress_heartbeat is not None:
            if true_advanced:
                self.progress_heartbeat.mark_progress(
                    scene,
                    floor=self.floor,
                    detail=detail,
                    duration_sec=duration_sec,
                    frame_sig=frame_sig,
                )
            else:
                self.progress_heartbeat.touch(
                    scene,
                    floor=self.floor,
                    detail=detail,
                    frame_sig=frame_sig,
                )

        verdict = self.oscillation_breaker.record_dispatch(
            scene,
            duration_sec,
            floor=self.floor or 0,
            progress_advanced=true_advanced,
            frame_sig=frame_sig,
        )

        if verdict.action == "recover":
            log.warning(f"[Watchdog] Oscillation detected -> executing recovery: {verdict.reason}")
            self._save_forensic_screenshot()
            if scene == "search_road":
                # A generic tap can open the pause dialog behind the map legend.
                from tasks.mirror.search_road import retry_straight_shop

                ledger = getattr(self.expert_advisor, "decision_ledger", None)
                routes = getattr(ledger, "floors", {}).get(self.floor, {}).get("routes", [])
                if retry_straight_shop(routes, self):
                    ledger.record(self.floor, "route_click", clicked=True)
                    log.info("方向键未进入商店，复核唯一连线后改用鼠标，等待切换场景")
                return False
            scale = cfg.set_win_size / 1440.0
            auto.mouse_click(int(340 * scale), int(110 * scale))
            auto.sleep(1.0)
            auto.take_screenshot()
            if auto.find_element("mirror/road_in_mir/acquire_ego_gift_card.png", threshold=0.65):
                self.acquire_ego_gift()
            elif auto.find_element(
                "mirror/road_in_mir/select_encounter_reward_card_assets.png", threshold=0.65
            ):
                self.get_reward_card()
            return False

        if verdict.action == "abort":
            log.error(f"[Watchdog] Oscillation breaker tripped -> ABORT: {verdict.reason}")
            self._save_forensic_screenshot()
            self.oscillation_abort_reason = verdict.reason
            return True

        return False

    def _on_battle_turn_progress(self, turn: int, action: str = "turn_submit", frame_sig: str = "") -> None:
        """Callback from Battle.fight() or run_extreme_battle() on genuine combat forward progress."""
        if self.progress_heartbeat is not None:
            scene_name = "extreme_battle" if (self.hard_mode and (self.floor or 0) >= 8) else "battle"
            self.progress_heartbeat.record_turn_progress(
                scene=scene_name,
                floor=self.floor,
                turn=turn,
                action=action,
                frame_sig=frame_sig,
            )

    def _dispatch_fight(self) -> bool:
        """Execute _fight with heartbeat touch and oscillation tracking. Returns True if aborted."""
        self._victory_ack_at = None
        self._victory_checks = 0
        scene_name = "extreme_battle" if (self.hard_mode and (self.floor or 0) >= 8) else "battle"
        if self.progress_heartbeat is not None and not getattr(self, "_last_battle_stalled", False):
            self.progress_heartbeat.touch(scene_name, floor=self.floor)
        t0 = time.time()
        self._fight()
        dt = time.time() - t0
        return self._record_scene_dispatch(
            scene_name, dt, detail=f"floor {self.floor}"
        )

    def _dispatch_acquire_ego_gift(self, type: int = 1) -> bool:
        t0 = time.time()
        self.acquire_ego_gift(type=type)
        dt = time.time() - t0
        return self._record_scene_dispatch(
            "ego_gift", dt, detail=f"floor {self.floor}"
        )

    def get_reward_card(self) -> None:
        """Wrapper for get_reward_card using instance card settings."""
        if self.reward_cards:
            get_reward_card(self.reward_cards_select)
        else:
            get_reward_card()

    def _log_floor_time(self, end_time, floor):
        """输出当前楼层的耗时"""
        if self.current_floor_start_time is None:
            return
        msg = f"第{floor}层" if floor > 0 else "楼层未知"
        if not self.current_floor_time_complete:
            msg += "，计时不完整"
        to_log_with_time(msg, end_time - self.current_floor_start_time)

    def _capture_bar_shot(self):
        try:
            color_shot = ScreenShot.take_screenshot_x11(gray=False)
            if color_shot is not None:
                return color_shot
        except Exception:
            pass
        # Never confirm a new observation with the automation cache from a prior scene.
        return ScreenShot.take_screenshot(gray=False)

    def _read_settled_map_alive(self, *, wait_for_map: bool = False):
        """Only count portraits on a confirmed map and debounce a partial bar."""
        from module.expert.mirror_advisor import count_alive_sinners_from_bar

        def sample():
            shot = self._capture_bar_shot()
            if shot is None:
                return "unknown", None, None
            # find_element uses the automation cache. Match this frame only, then
            # restore the caller's frame for dispatch. Settings also appear in events and shops.
            previous = getattr(auto, "screenshot", None)
            try:
                auto.screenshot = shot.convert("L") if hasattr(shot, "convert") else shot
                if auto.find_element("mirror/road_in_mir/legend_assets.png", model="clam") or (
                    not wait_for_map and auto.find_element("mirror/road_in_mir/enter_assets.png", model="clam")
                ):
                    alive = count_alive_sinners_from_bar(shot, max_slots=12)
                    if wait_for_map and 5 <= (getattr(self, "floor", 0) or 0) <= 9:
                        from tasks.mirror.search_road import record_settled_funds

                        record_settled_funds(getattr(self, "expert_advisor", None), self.floor, shot, alive)
                    return "map", alive, shot
                if wait_for_map and (
                    auto.find_element("mirror/road_in_mir/select_encounter_reward_card_assets.png", model="clam")
                    or auto.find_element("mirror/road_in_mir/acquire_ego_gift_card.png", model="clam")
                ):
                    # The caller must handle the reward before the next map can appear.
                    return "reward", None, shot
                if wait_for_map and auto.find_element("mirror/road_in_mir/setting_assets.png", model="clam"):
                    # The HUD has loaded. Allow one settling check, never count this layout.
                    return "overlay", None, shot
                return "unknown", None, shot
            finally:
                auto.screenshot = previous

        scene, alive, shot = sample()
        if wait_for_map:
            for _ in range(5):
                if scene != "unknown":
                    break
                auto.sleep(0.5)
                scene, alive, shot = sample()

        if scene == "reward" or alive == 12:
            return alive, shot
        for _ in range(2):
            auto.sleep(0.8)
            previous_alive, previous_shot = alive, shot
            _, alive, shot = sample()
            if alive is None:
                break
            if alive == 12 or (alive == previous_alive and shot is not previous_shot):
                return alive, shot
        return None, shot

    def _sample_map_alive_count(self) -> int | None:
        advisor = getattr(self, "expert_advisor", None)
        if advisor is None or not advisor.is_enabled:
            return None
        from module.expert.self_audit import save_learned_memory

        alive, _ = self._read_settled_map_alive(wait_for_map=False)
        if alive is not None:
            self._pre_battle_map_alive = alive
            if alive < 12 and not advisor.watchdog.memory.get("needs_shop_revive"):
                advisor.watchdog.memory["needs_shop_revive"] = True
                save_learned_memory(advisor.watchdog.memory, advisor.memory_path)
                log.info(f"[SelfAudit] 地图底栏采样仅 {alive}/12 存活，已标记 needs_shop_revive=True")
        return alive

    @staticmethod
    def _parse_hud_int(raw: str) -> int | None:
        if not raw or "%" in raw:
            return None
        valid: list[str] = []
        for part in raw.split():
            tok = part.strip("+-*?()[]{}|:;.,")
            if tok and re.fullmatch(r"\d+(?:,\d{3})*|\d+", tok):
                valid.append(tok)
        if not valid:
            return None
        val = int(max(valid, key=len).replace(",", ""))
        return val if 0 <= val <= 99999 else None

    @staticmethod
    def _map_starlight(frame: np.ndarray) -> int | None:
        """Read only the bright balance between the two HUD icons, not the fading cost popup."""
        h, w = frame.shape[:2]
        patch = frame[h * 51 // 1440 : h * 132 // 1440, w * 1996 // 2560 : w * 2119 // 2560]
        if not patch.size:
            return None
        if patch.shape[:2] != (81, 123):
            import cv2

            # Keep the reference glyph size for orientation detection on smaller displays.
            patch = cv2.resize(patch, (123, 81), interpolation=cv2.INTER_NEAREST)
        light = patch[..., :3].mean(axis=2) if patch.ndim == 3 else patch
        visible = light >= 105
        # A lone recognized "1" is ambiguous when several digit shapes are still visible.
        columns = visible.mean(axis=0) > 0.05
        if not columns.any() or columns[0] or columns[-1]:
            return None
        groups = np.count_nonzero(columns[1:] & ~columns[:-1])
        clean = patch.copy()
        clean[~visible] = 0
        texts = getattr(ocr.run(clean), "txts", None)
        if texts is None or len(texts) != 1:
            return None
        raw = str(texts[0]).strip()
        if not re.fullmatch(r"[0-9]{1,5}|[0-9]{1,2},[0-9]{3}", raw):
            return None
        digits = raw.replace(",", "")
        return int(digits) if groups in (len(digits), len(raw)) else None

    @staticmethod
    def _watch_rerun_caption(pixels: np.ndarray, title: str) -> bool:
        """Read a complete rerun caption on the current map, including both suffix characters."""
        try:
            read = ocr.run(pixels[232:310, 55:455])
            boxes = np.asarray(getattr(read, "boxes", None), dtype=float)
            if (len(read.txts) != 1 or len(read.scores) != 1 or not .98 <= float(read.scores[0]) <= 1
                    or read.txts[0].replace(" ", "") != title or boxes.shape != (1, 4, 2)
                    or not np.isfinite(boxes).all()):
                return False
            bounds = np.r_[boxes[0].min(axis=0), boxes[0].max(axis=0)]
            return bool(np.max(np.abs(bounds - [22, 14, 270, 60])) <= 8)
        except (AttributeError, TypeError, RuntimeError, ValueError):
            return False

    def _read_map_hud_telemetry(self) -> dict[str, int | str]:
        """节流读取大地图右上角星芒/经费与左上角卡包标题，做实时门禁校验。"""
        advisor = getattr(self, "expert_advisor", None)
        if advisor is None or not advisor.is_enabled:
            return {}
        now = time.monotonic()
        if (now - float(getattr(self, "_last_hud_sample_ts", 0.0))) < 15.0:
            return {}
        self._last_hud_sample_ts = now

        shot = self._capture_bar_shot()
        if shot is None:
            return {}
        arr = np.asarray(shot)
        if arr.ndim < 2 or arr.shape[0] < 200 or arr.shape[1] < 320:
            return {}
        h, w = arr.shape[:2]

        @cache  # Floor and pack checks can share this frame, never the next one.
        def _ocr_crop_str(crop_box: tuple[int, int, int, int]) -> str:
            x1, y1, x2, y2 = crop_box
            patch = arr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
            if patch.size == 0:
                return ""
            res = ocr.run(patch)
            txts = getattr(res, "txts", None)
            return " ".join(str(t).strip() for t in txts if str(t).strip()) if txts is not None else ""

        cost_roi = (int(w * 2175 / 2560), int(h * 38 / 1440), int(w * 2345 / 2560), int(h * 142 / 1440))
        floor_roi = (int(w * 45 / 2560), int(h * 105 / 1440), int(w * 560 / 2560), int(h * 250 / 1440))
        pack_roi = (int(w * 70 / 2560), int(h * 240 / 1440), int(w * 480 / 2560), int(h * 300 / 1440))

        try:
            from tasks.mirror.get_floor import extract_floor_from_ocr_texts, has_extreme_floor_marker

            hud_floor_txt = _ocr_crop_str(floor_roi)
            hud_pack_txt = _ocr_crop_str(pack_roi)
            hud_floor = extract_floor_from_ocr_texts([hud_floor_txt, hud_pack_txt])
            if hud_floor is not None and hud_floor > (self.floor or 0):
                log.info(f"[MapHUD] 地图左上角楼层修正: floor {self.floor} -> {hud_floor}")
                self.floor = hud_floor
                self.floor_detect_failed = False
                self.mirror_map.refresh_floor(self.floor)
            elif (self.floor or 0) < 11 and has_extreme_floor_marker([hud_floor_txt, hud_pack_txt]):
                log.warning(
                    f"[MapHUD] 检测到极难高层卡包/标记 ({hud_pack_txt or hud_floor_txt})，"
                    f"修正 floor {self.floor} -> 11 以启用极难战斗"
                )
                self.floor = 11
                self.floor_detect_failed = False
                self.mirror_map.refresh_floor(self.floor)
        except Exception:
            pass

        hud: dict[str, int | str] = {}
        star_val = self._map_starlight(arr)
        if star_val is not None:
            baseline = advisor.health_gate.starlight_baseline
            if baseline is not None and not advisor.health_gate.use_starlight and star_val < baseline:
                # Require the same decrease on a new capture. A cached frame cannot confirm it.
                auto.sleep(0.6)
                shot2 = ScreenShot.take_screenshot(gray=False)
                arr2 = np.asarray(shot2)
                if shot2 is shot or arr2.shape[:2] != (h, w) or self._map_starlight(arr2) != star_val:
                    star_val = None
        if star_val is not None:
            hud["starlight"] = star_val
            self.last_map_starlight = star_val
            if self.floor1_starlight is None:
                self.floor1_starlight = star_val
            leak = advisor.health_gate.record_starlight(star_val)
            if leak:
                rep = advisor.evaluate_floor_health(self.floor or 1)
                if rep.get("status") == "halt":
                    advisor.last_health_halt = rep

        cost_val = self._parse_hud_int(_ocr_crop_str(cost_roi))
        if cost_val is not None:
            hud["cost"] = cost_val

        def read_title(box):
            return re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", _ocr_crop_str(box).strip())

        pack_raw = read_title(pack_roi)
        ledger = getattr(advisor, "decision_ledger", None)
        choice = getattr(ledger, "floors", {}).get(self.floor, {}).get("pack_exit") or {}
        key = choice.get("title") or ""
        previous = getattr(advisor, "current_pack_name", "") or ""
        # On short Chinese titles the first route icon can be mistaken for
        # part of the text. Require an independent read, never substitute a recommendation.
        missing = key not in pack_raw
        clipped = previous != pack_raw and previous.endswith(pack_raw) and key in previous
        if (choice.get("left_screen") is True and (missing or clipped)
                and re.fullmatch(r"[一-鿿]{2,7}", key) and re.fullmatch(r"[一-鿿]{0,7}", pack_raw)):
            narrow = read_title((int(w * 55 / 2560), int(h * 239 / 1440), int(w * 320 / 2560), int(h * 300 / 1440)))
            if key in narrow and re.fullmatch(r"[一-鿿]{2,7}", narrow) and (missing or narrow == previous):
                hud["pack_observed"] = pack_raw
                pack_raw = narrow
        # The F8 strip clipped 复刻 or merged two overlapping OCR boxes.
        # The exit alone cannot give the plain pack credit for a rerun.
        if ((w, h) == (2560, 1440) and key == "时间杀人时间复刻"
                and choice.get("left_screen") is True and getattr(advisor, "confirmed_pack", None) == (self.floor, key)
                and pack_raw in ("时间杀人时间", "时间杀人时时间", "时间杀时间刻")
                and self._watch_rerun_caption(arr, key)):
            hud["pack_observed"], pack_raw = pack_raw, key
        if pack_raw and 2 <= len(pack_raw) <= 20 and pack_raw.lower() != "unknown" and "%" not in pack_raw:
            hud["pack"] = pack_raw
            advisor.current_pack_name = pack_raw
        return hud

    def _confirm_endless_modal_if_present(self, *, confirmed_present: bool = False) -> bool:
        if not getattr(self, "endless_mode", False):
            return False
        w, h = battle._screenshot_size()
        if w <= 0 or h <= 0:
            return False

        modal_crop = (int(w * 0.30), int(h * 0.20), int(w * 0.70), int(h * 0.62))
        has_modal = confirmed_present or bool(auto.find_element("mirror/infinity_mirror_assets.png")) or bool(
            auto.find_text_element(["平行叠加模式", "平行叠加", "进入下一层", "极限模式"], modal_crop)
        )
        if not has_modal:
            return False

        btn_crop = (int(w * 0.46), int(h * 0.58), int(w * 0.70), int(h * 0.74))
        pos = auto.find_text_element(["确认", "Confirm"], btn_crop)
        if pos and isinstance(pos, (list, tuple)) and len(pos) >= 2:
            cx = int(round(btn_crop[0] + float(pos[0])))
            cy = int(round(btn_crop[1] + float(pos[1])))
            auto.mouse_click(cx, cy)
        else:
            auto.mouse_click(int(round(w * 1495 / 2560)), int(round(h * 935 / 1440)))
        auto.sleep(1.5)
        log.info(f"[Endless] 已自动确认平行叠加/无尽继续弹窗 (floor={self.floor})")
        return True

    def _fight(self) -> None:
        self._last_battle_stalled = False
        advisor = getattr(self, "expert_advisor", None)
        pre_alive = self._pre_battle_map_alive

        escalation_floor = (
            advisor.get_combat_escalation_floor()
            if advisor is not None and hasattr(advisor, "get_combat_escalation_floor")
            else 8
        )
        used_extreme = False
        extreme_unmitigated = 0
        battle_stalled_or_failed = False
        should_use_extreme = (
            self.hard_mode
            and advisor is not None
            and advisor.is_enabled
            and ((self.floor or 0) >= escalation_floor or bool(getattr(self, "_force_extreme_next_battle", False)))
        )
        if should_use_extreme:
            from module.expert.extreme_battle import (
                _dismiss_ego_wheel_if_open,
                _safe_color_screenshot,
                run_extreme_battle,
            )

            used_extreme = True
            extreme_summary, elapsed = self._time_call(
                run_extreme_battle,
                self.floor or escalation_floor,
                advisor=advisor,
                on_turn_progress=self._on_battle_turn_progress,
                turn_budget=getattr(self, "_battle_budget", None),
            )
            if extreme_summary is not None:
                outcome_now = str(getattr(extreme_summary, "outcome", "") or "").lower()
                turns_now = int(getattr(extreme_summary, "turns", 0) or 0)
                # The extreme controller's selection limit can expire in the
                # middle of a wave. Finish that same monitored dispatch using
                # the standard controller and the remaining battle budget.
                capped = outcome_now == "max_turns" and getattr(self, "_battle_budget", None) is not None
                if outcome_now not in {"victory", "defeat", "hopeless_abort"}:
                    if capped or turns_now == 0 or outcome_now in {"timeout", "stalled", "stall"}:
                        self._last_battle_stalled = True
                        battle_stalled_or_failed = True
                    if getattr(self, "_battle_budget", None) is not None:
                        self._save_forensic_screenshot()
                    # timeout/stalled 后画面可能仍被残留 E.G.O 轮盘或详情抽屉遮挡，先闭环清理再决定破局方式
                    try:
                        _chk_frame = _safe_color_screenshot(retries=1)
                        if _chk_frame is not None:
                            _dismiss_ego_wheel_if_open(_chk_frame, cfg.set_win_size / 1440.0)
                    except Exception:
                        pass
                    self._dismiss_battle_detail_drawer_if_present()
                if hasattr(extreme_summary, "turn_logs"):
                    extreme_unmitigated = sum(
                        len(t.get("unmitigated_bad_clashes") or [])
                        for t in (extreme_summary.turn_logs or [])
                        if isinstance(t, dict)
                    )
                if outcome_now in {"hopeless_abort", "defeat"}:
                    battle_stalled_or_failed = True
                    self._last_battle_stalled = True
                    if getattr(self, "settle_on_hopeless", False):
                        self._request_forfeit_settle = True
                        log.warning(f"[HopelessSettle] 极难战斗 outcome={outcome_now}，触发放弃镜牢直接结算")
                elif outcome_now == "stalled" or capped:
                    log.warning(
                        f"[ExtremeBattle] 第 {self.floor} 层极难控制结束({outcome_now})，退回常规 battle.fight() 破局一次"
                    )
                    # Fallback starts its counter at one. Keep the heartbeat ordinal
                    # increasing without inventing any observed wave/turn advances.
                    def fallback_progress(turn: int, action: str, sig: str) -> None:
                        self._on_battle_turn_progress(turns_now + turn, f"fallback_{action}", sig)

                    _, fb_elapsed = self._time_call(
                        battle.fight,
                        avoid_skill_3=self.avoid_skill_3,
                        prioritize_skill_3=self.prioritize_skill_3,
                        defense_first_round=self.defense_first_round,
                        defense_for_solo_state=self.defense_for_solo_state,
                        on_turn_progress=fallback_progress,
                        turn_budget=getattr(self, "_battle_budget", None),
                    )
                    elapsed += fb_elapsed
                    if getattr(battle, "timed_out", False) or getattr(battle, "fail_times", 0) >= 1:
                        battle_stalled_or_failed = True
                        self._last_battle_stalled = True
        else:
            trial = getattr(self, "farm_strategy", None)
            if trial:
                trial.start_battle()
            _, elapsed = self._time_call(
                battle.fight,
                avoid_skill_3=self.avoid_skill_3,
                prioritize_skill_3=self.prioritize_skill_3,
                defense_first_round=self.defense_first_round,
                defense_for_solo_state=self.defense_for_solo_state,
                on_turn_progress=self._on_battle_turn_progress,
                turn_budget=getattr(self, "_battle_budget", None),
                **({"opening_action": trial.play_turn} if trial else {}),
            )
            if getattr(battle, "timed_out", False) or getattr(battle, "fail_times", 0) >= 1:
                battle_stalled_or_failed = True
                self._last_battle_stalled = True
                if self.hard_mode and getattr(self, "endless_mode", False):
                    self._force_extreme_next_battle = True
                    log.warning(
                        f"[ExtremeEscalate] 第 {self.floor} 层常规战斗超时/战败"
                        f"(timed_out={getattr(battle, 'timed_out', False)}, fail_times={getattr(battle, 'fail_times', 0)})，"
                        f"下一轮强制升级至 ExtremeBattle"
                    )

        if battle_stalled_or_failed:
            self._consecutive_battle_stalls = int(getattr(self, "_consecutive_battle_stalls", 0)) + 1
            if getattr(self, "settle_on_hopeless", False) and self._consecutive_battle_stalls >= 2:
                self._request_forfeit_settle = True
                log.warning(
                    f"[HopelessSettle] 连续 {self._consecutive_battle_stalls} 场战斗超时/战败无法破局"
                    f"（floor={self.floor}），触发放弃镜牢并结算当前层奖励"
                )
        else:
            self._consecutive_battle_stalls = 0
            self._force_extreme_next_battle = False
        self.battle_total_time += elapsed
        if advisor is not None and advisor.is_enabled:
            from module.expert.self_audit import save_learned_memory

            post_alive, post_shot = self._read_settled_map_alive(wait_for_map=True)
            self._pre_battle_map_alive = post_alive
            if post_alive is not None:
                if post_alive < 12 and not advisor.watchdog.memory.get("needs_shop_revive"):
                    advisor.watchdog.memory["needs_shop_revive"] = True
                    save_learned_memory(advisor.watchdog.memory, advisor.memory_path)
                    log.info(f"[SelfAudit] 战后底栏仅 {post_alive}/12 存活，已标记 needs_shop_revive=True")
            advisor.on_battle_finished(
                floor=self.floor or 1,
                pre_alive=pre_alive,
                post_alive=post_alive,
                elapsed_sec=elapsed,
                screenshot=post_shot,
                used_extreme_battle=used_extreme,
                unmitigated_bad_clashes=extreme_unmitigated,
            )

    def _dismiss_battle_defeat_modal(self) -> bool:
        """清理极难战斗全灭(DEFEAT)退回外层后的结算弹窗，避免主循环空识死循环。"""
        return dismiss_battle_defeat_modal()

    @staticmethod
    def _victory_ack_position(shot):
        """Match the single-battle MVP screen, never a dungeon reward or purchase."""
        if shot is None:
            return None
        frame = np.asarray(shot)
        if frame.ndim not in (2, 3) or not frame.size:
            return None
        h, w = frame.shape[:2]
        expected = {
            "优秀员工": (195, 258), "累计造成伤害": (188, 330),
            "战斗胜利": (2126, 267), "确认": (2295, 1141),
        }
        conflicts = ("放弃", "取消", "确定", "是否", "购买", "消耗", "狂气", "领取", "获得奖励", "退出", "探索完成")
        result = ocr.run(frame)
        words = getattr(result, "txts", None)
        boxes = getattr(result, "boxes", None)
        scores = getattr(result, "scores", None)
        if words is None or boxes is None or scores is None or not len(words) == len(boxes) == len(scores):
            return None
        found = {}
        for text, box, score in zip(words, boxes, scores):
            text = str(text).replace(" ", "")
            if any(word in text for word in conflicts):
                return None
            if text not in expected:
                continue
            try:
                points = np.asarray(box, dtype=float)
                if text in found or not 0.90 <= float(score) <= 1 or points.shape != (4, 2):
                    return None
            except (TypeError, ValueError, OverflowError):
                return None
            x, y = points.mean(axis=0)
            x0, y0 = expected[text]
            if not (abs(x * 2560 / w - x0) < 70 and abs(y * 1440 / h - y0) < 35):
                return None
            found[text] = (round(float(x)), round(float(y)))
        return found["确认"] if found.keys() == expected.keys() else None

    def _dismiss_battle_victory(self):
        """After ExtremeBattle exits, acknowledge only the same stable MVP page once."""
        shot = auto.screenshot
        pos = self._victory_ack_position(shot)
        if pos is None:
            return False
        submitted = getattr(self, "_victory_ack_at", None)
        if submitted is not None:
            if time.monotonic() - submitted >= 12:
                raise cannotOperateGameError("战斗胜利页确认后仍未离开，停止重复提交")
            return True
        self._victory_checks = getattr(self, "_victory_checks", 0) + 1
        if self._victory_checks > 3:
            raise cannotOperateGameError("战斗胜利页多次复核不一致，未提交确认")
        fresh = auto.take_screenshot()
        if fresh is None or fresh is shot or np.shape(fresh) != np.shape(shot):
            return True
        if not auto.find_element("mirror/claim_reward/battle_statistics_assets.png"):
            return True
        check = self._victory_ack_position(fresh)
        if check is not None and max(abs(a - b) for a, b in zip(pos, check)) <= 5:
            self._victory_ack_at = time.monotonic()
            auto.mouse_click(*check)
            log.info("两帧确认战斗胜利页，已提交单场确认，等待后续界面")
        return True

    def _dismiss_battle_detail_drawer_if_present(self) -> bool:
        """检测并关闭误点敌方/角色本体弹出的详情检查抽屉（ESC 关闭），避免主循环空识死锁。"""
        import cv2

        from module.expert.screen_state import detect_battle_detail_drawer_bgr

        shot = getattr(auto, "screenshot", None)
        if shot is None or not hasattr(shot, "convert"):
            return False
        try:
            frame = cv2.cvtColor(np.asarray(shot.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:
            return False
        matched, tokens = detect_battle_detail_drawer_bgr(frame)
        if not matched:
            return False
        log.info(f"[Mirror] 检测到敌方/角色详情面板遮挡，发送 ESC 关闭详情抽屉 (tokens={tokens[:12]})")
        try:
            auto.input_handler.key_press("escape")
        except Exception:
            auto.key_press("esc")
        auto.sleep(0.4)
        return True

    def _try_escape_hidden_encounter(self) -> bool:
        if 0 < self.floor < 11:
            return False
        return intercept(self, auto)

    def _handle_challenge_constraints_if_present(self) -> bool:
        """识别高层『设置制约 / 累计制约点数 / 挑战』界面，点击「挑战」推进并上报心跳。"""
        shot = getattr(auto, "screenshot", None)
        if shot is None:
            shot = auto.take_screenshot()
        if shot is None:
            return False

        arr = np.array(shot)
        if arr.ndim < 2 or arr.size == 0:
            return False

        bgr = arr[:, :, ::-1] if arr.shape[-1] == 3 else arr
        from module.expert.screen_state import classify_mirror_screen

        state = classify_mirror_screen(bgr)
        if state.scene != "challenge_constraints":
            # 快速 OCR 兜底检测（防止模板/裁剪微小位移）
            h, w = arr.shape[:2]
            scale = h / 1440.0
            tl_crop = arr[0 : int(h * 0.20), 0 : int(w * 0.35)]
            res = ocr.run(tl_crop)
            txts = [str(t) for t in (getattr(res, "txts", None) or [])]
            joined_tl = " ".join(txts)
            if "制约" not in joined_tl:
                return False
            target_pos = (int(round(2274 * scale)), int(round(1303 * scale)))
        else:
            target_pos = state.confirm_pos or (int(round(2274 * (arr.shape[0] / 1440.0))), int(round(1303 * (arr.shape[0] / 1440.0))))

        log.info(f"[ChallengeConstraints] 识别到挑战制约配置界面，点击挑战确认位置 pos={target_pos}")
        try:
            from utils.path_manager import path_manager

            if path_manager.current_language is None:
                tokens_all = list(state.ocr_tokens or [])
                if sum(1 for t in tokens_all for ch in str(t) if "\u4e00" <= ch <= "\u9fff") >= 2 or (
                    state.scene != "challenge_constraints"
                ):
                    path_manager.set_language("zh_cn")
        except Exception:
            pass
        auto.mouse_click(target_pos[0], target_pos[1])
        auto.sleep(1.5)
        auto.take_screenshot()

        # 心跳推进
        if self.progress_heartbeat is not None:
            self.progress_heartbeat.mark_progress(
                "challenge_constraints",
                floor=self.floor or 8,
                detail=f"floor {self.floor or 8} challenge confirmed",
            )
        return True

    def _enter_hard_mode_if_needed(self):
        if self.normal_to_hard_floor > 0 and self.floor >= self.normal_to_hard_floor:
            self.hard_mode = True
            self.mirror_map.hard_mode = True
            if self.floor == 1:
                self.hard_reward_eligible = True

    def road_to_mir(self):
        loop_count = 30
        auto.model = "clam"
        self.first_battle = True
        while True:
            # 自动截图
            if auto.take_screenshot() is None:
                continue
            auto.mouse_to_blank()
            if retry() is False:
                return False
            if auto.find_element("home/first_prompt_assets.png", model="clam",threshold=0.9):
                from tasks.base.back_init_menu import safe_page_guard

                if safe_page_guard(auto, None, "click_back_template"):
                    if back_button := auto.click_element("home/back_assets.png", model="normal"):
                        auto.mouse_click(back_button[0],back_button[1])
                    elif back_button := auto.click_element("home/back2_assets.png", model="normal"):
                        auto.mouse_click(back_button[0], back_button[1])
                continue
            if auto.find_element("mirror/claim_reward/clear_assets.png"):
                self.bequest_from_the_previous_game = True
                return True
            if auto.find_element("mirror/shop/shop_coins_assets.png"):  # 防止卡死在商店
                break
            if auto.find_element("mirror/road_in_mir/legend_assets.png"):
                break
            if getattr(self, "endless_mode", False) and self._confirm_endless_modal_if_present():
                continue
            # 中途接续可能回到事件或奖励卡页，交给主循环处理。
            if auto.find_element("event/skip_assets.png") or auto.find_element(
                "mirror/road_in_mir/select_encounter_reward_card_assets.png"
            ):
                break
            if auto.click_element("mirror/road_to_mir/resume_assets.png"):
                break
            if auto.click_element("mirror/road_to_mir/enter_mirror_assets.png", threshold=0.78):
                break
            infinity_bbox = ImageUtils.get_bbox(ImageUtils.load_image("mirror/road_to_mir/infinity_mirror_bbox.png"))
            infinity_bbox = (
                infinity_bbox[2] - 70,
                infinity_bbox[1],
                infinity_bbox[2] + 100,
                infinity_bbox[3],
            )  # 临时修复措施，调整裁切大小
            is_parallel_off = bool(auto.find_text_element(["off", "ff", "of"], infinity_bbox))
            want_parallel_on = bool(getattr(self, "endless_mode", False))
            if want_parallel_on:
                if is_parallel_off:
                    toggled = bool(
                        auto.click_element("mirror/road_to_mir/infinity_mirror_enter_assets.png", take_screenshot=True)
                    )
                    if not toggled and auto.find_element("mirror/road_to_mir/enter_assets.png"):
                        orig_box = ImageUtils.get_bbox(
                            ImageUtils.load_image("mirror/road_to_mir/infinity_mirror_bbox.png")
                        )
                        scale = max(int(getattr(cfg, "set_win_size", 1440) or 1440), 720) / 1440.0
                        toggle_x = int(round((orig_box[0] + orig_box[2]) / 2))
                        toggle_y = int(round(orig_box[3] + 40 * scale))
                        auto.mouse_click(toggle_x, toggle_y)
                    auto.sleep(0.6)
                    auto.take_screenshot()
            elif not is_parallel_off:
                auto.click_element("mirror/road_to_mir/infinity_mirror_enter_assets.png", take_screenshot=True)
            if auto.click_element("mirror/road_to_mir/enter_assets.png"):
                auto.sleep(0.5)
                continue
            if auto.click_element("home/mirror_dungeons_assets.png"):
                continue
            if auto.find_element("home/inferno_bus_assets.png") and not auto.find_element(
                "home/mirror_dungeons_assets.png"
            ):
                auto.sleep(1)
                if not auto.find_element("home/mirror_dungeons_assets.png"):
                    auto.click_element("home/window_assets.png")
                    continue
            if auto.find_element("base/renew_confirm_assets.png", model="clam") and auto.find_element(
                "home/drive_assets.png", model="normal"
            ):
                auto.click_element("base/renew_confirm_assets.png")
                back_init_menu()
                continue
            # bug已修复，从这里进可能会进轨道线，先注释掉
            # if auto.click_element("mirror/road_to_mir/quick_start_assets.png"):
            #     continue
            if auto.click_element("home/drive_assets.png", model="normal"):
                auto.sleep(0.5)
                continue
            if auto.find_element("mirror/road_to_mir/select_team_stars_assets.png"):
                break
            if auto.find_element("mirror/road_to_mir/dreaming_star/coins_assets.png"):
                # 防止卡在星光选择
                break
            if auto.find_element("mirror/theme_pack/feature_theme_pack_assets.png"):
                # 防止卡死在主题包页面
                break
            loop_count -= 1
            if loop_count < 20:
                auto.model = "normal"
            if loop_count < 10:
                auto.model = "aggressive"
            if loop_count < 0:
                log.error("无法进入镜牢,尝试回到初始界面")
                back_init_menu()
                break

    def run(self):
        # 本次运行的开始时间
        run_start_time = time.time()

        if auto.click_element("home/drive_assets.png") or auto.find_element("home/window_assets.png"):
            auto.sleep(0.5)
            make_enkephalin_module()

        main_loop_count = self.LOOP_COUNT
        back_menu_count = 0
        theme_pack_active = False  # 同一卡包页选包重试时，不重复识别和重新计时。
        preparing = False  # 新镜牢的准备过程不计入某一层的耗时。

        self.observe_bbox = ImageUtils.get_bbox(ImageUtils.load_image("mirror/road_to_mir/observe_ego_gift/observe_bbox.png"))
        # 未到达奖励页不会停止
        while True:
            if main_loop_count >= 50:
                auto.model = "clam"  # 防止函数内修改后未还原
            # 自动截图
            if auto.take_screenshot() is None:
                continue

            # CONNECTING still exposes the previous start button. A timed-out
            # retry leaves that frame in the cache, so dispatch nothing from it.
            if retry() is False:
                continue

            if getattr(self, "_request_forfeit_settle", False):
                self._forfeit_settle_attempts = int(getattr(self, "_forfeit_settle_attempts", 0)) + 1
                if self._forfeit_settle_attempts > 30:
                    log.warning("[HopelessSettle] 放弃结算尝试达上限，退出镜牢主循环")
                    break
                if self._dismiss_battle_defeat_modal():
                    continue
                if auto.find_element("mirror/claim_reward/claim_rewards_assets.png") or auto.find_element(
                    "mirror/claim_reward/use_enkephalin_assets.png"
                ):
                    break
                if getattr(self, "_forfeit_clicked", False) and auto.find_element(
                    "mirror/claim_reward/battle_statistics_assets.png"
                ):
                    break
                if auto.click_element("mirror/road_in_mir/towindow&forfeit_confirm_assets.png"):
                    auto.sleep(1.2)
                    # 只有已点击「放弃探索(forfeit_assets)」后的确认弹窗，才代表整把镜牢结算完成；
                    # 若只是战斗内「放弃」确认，点完退回地图后继续点击设置->放弃探索完成结算。
                    if getattr(self, "_forfeit_clicked", False):
                        break
                    continue
                if auto.click_element("mirror/road_in_mir/forfeit_assets.png"):
                    self._forfeit_clicked = True
                    auto.sleep(0.6)
                    continue
                if auto.click_element("battle/give_up_assets.png"):
                    auto.sleep(0.5)
                    continue
                if auto.click_element("mirror/road_in_mir/setting_assets.png"):
                    auto.sleep(0.6)
                    continue
                # 若战斗超时返回大厅，主动导航至镜牢入口以便执行「放弃探索并结算」
                if auto.click_element("home/drive_assets.png"):
                    auto.sleep(0.8)
                    continue
                if auto.click_element("mirror/road_to_mir/enter_assets.png"):
                    auto.sleep(0.8)
                    continue
                if auto.click_element("mirror/road_to_mir/resume_assets.png"):
                    auto.sleep(1.0)
                    continue
                from tasks.base.back_init_menu import safe_page_guard

                if safe_page_guard(auto, None, "press_esc"):
                    auto.key_press("esc")
                auto.sleep(0.8)
                continue

            if cfg.floor_3_exit and self.floor >= 4:
                if auto.click_element("mirror/road_in_mir/towindow&forfeit_confirm_assets.png"):
                    break
                if auto.click_element("mirror/road_in_mir/forfeit_assets.png"):
                    continue
                if auto.click_element("mirror/road_in_mir/setting_assets.png"):
                    continue

            # The optional extension prompt leaves the map visible behind it.
            # Resolve extension / Parallel Superposition modals BEFORE checking reward-claim
            # templates so <15F endless runs never prematurely click claim_rewards.
            if getattr(self, "decline_extension", None) and self.decline_extension():
                log.info("已对五层加层提示点一次取消，等待结算画面")
                continue

            has_infinity_modal = bool(auto.find_element("mirror/infinity_mirror_assets.png"))
            if has_infinity_modal:
                if getattr(self, "endless_mode", False):
                    if self._confirm_endless_modal_if_present(confirmed_present=True):
                        continue
                elif getattr(self, "decline_extension", None):
                    raise cannotOperateGameError("五层加层提示未核实，保留现场")
                else:
                    auto.click_element("mirror/infinity_mirror_close_assets.png")
                    continue
            elif getattr(self, "endless_mode", False) and self._confirm_endless_modal_if_present():
                continue

            # 镜牢结束领取奖励
            # 注意：battle_statistics 图标在单场战斗胜利页也会出现，不能单靠它判整轮结束；
            # 无尽 15 牢未满 15 层（且非主动止损放弃）时，严禁单凭局部模板跳入领奖结算。
            from module.perception.mirror_gate import should_allow_reward_settlement

            has_statistics = bool(auto.find_element("mirror/claim_reward/battle_statistics_assets.png"))
            has_claim_rewards = bool(auto.find_element("mirror/claim_reward/claim_rewards_assets.png"))
            has_complete_100 = bool(auto.find_element("mirror/claim_reward/complete_mirror_100%_assets.png"))
            has_use_enk = bool(
                auto.find_element("mirror/claim_reward/use_enkephalin_assets.png", threshold=0.9, model="clam")
            )
            if should_allow_reward_settlement(
                endless_mode=bool(getattr(self, "endless_mode", False)),
                current_floor=getattr(self, "floor", 0),
                forfeit_requested=bool(getattr(self, "_request_forfeit_settle", False)),
                endless_modal_present=has_infinity_modal,
                has_statistics=has_statistics,
                has_claim_rewards=has_claim_rewards,
                has_complete_100=has_complete_100,
                has_use_enkephalin=has_use_enk,
            ):
                if (
                    getattr(self, "endless_mode", False)
                    and not getattr(self, "_request_forfeit_settle", False)
                    and (getattr(self, "floor", 0) or 0) < 15
                    and not has_use_enk
                ):
                    # Re-check on a fresh frame so a post-boss F14 transition never mis-triggers claim.
                    if auto.take_screenshot() is not None and (
                        self._confirm_endless_modal_if_present()
                        or auto.find_element("mirror/road_in_mir/select_encounter_reward_card_assets.png")
                        or auto.find_element("mirror/road_in_mir/acquire_ego_gift_card.png")
                        or auto.find_element("mirror/theme_pack/feature_theme_pack_assets.png")
                    ):
                        continue
                if has_statistics and (has_claim_rewards or has_complete_100) and not has_use_enk:
                    if auto.click_element("mirror/claim_reward/claim_rewards_assets.png") is False:
                        claim_rewards_bbox = ImageUtils.get_bbox(
                            ImageUtils.load_image("mirror/claim_reward/claim_rewards_assets.png")
                        )
                        auto.mouse_click(
                            (claim_rewards_bbox[0] + claim_rewards_bbox[2]) / 2,
                            (claim_rewards_bbox[1] + claim_rewards_bbox[3]) / 2,
                        )
                break

            if has_statistics and self._dismiss_battle_victory():
                continue

            # 离开镜牢的设置页面
            if to_window_position := auto.find_element("mirror/road_in_mir/to_window_assets.png", threshold=0.75):
                auto.mouse_click(to_window_position[0] - 200 * cfg.set_win_size / 1440, to_window_position[1])
                continue

            # 选择楼层主题包的情况
            if auto.find_element("mirror/theme_pack/feature_theme_pack_assets.png"):
                new_floor = not theme_pack_active or preparing
                if new_floor:
                    auto.sleep(2)  # 等待主题包页面加载完成再打开楼层设置
                    previous_floor = self.floor
                    self.floor = get_floor(self.floor, "mirror/theme_pack/theme_pack_setting_assets.png")
                    self.floor_detect_failed = self.floor == 0
                    self.mirror_map.refresh_floor(self.floor, reset=True)
                    if self.floor > 0:
                        self._enter_hard_mode_if_needed()
                        switch_theme_pack_difficulty(self.hard_mode)
                        if (
                            getattr(self, "expert_advisor", None) is not None
                            and self.floor != previous_floor
                        ):
                            self.expert_advisor.health_gate.reset_floor(self.floor)
                            self.expert_advisor.last_health_halt = None
                t0 = time.time()
                select_theme_pack(
                    self.hard_mode,
                    self.floor,
                    self.team_order,
                    self.use_custom_theme_pack_weight,
                    expert_advisor=self.expert_advisor,
                    secondary_reward_system=self._secondary_reward_system(),
                    managed_endless=(getattr(self, "managed_formation", False) is True
                                     and getattr(self, "endless_mode", False) is True),
                )
                tp_dt = time.time() - t0
                if self._record_scene_dispatch("theme_pack", tp_dt, detail=f"floor {self.floor}"):
                    return False
                if self.re_formation_each_floor:
                    self.first_battle = True
                if new_floor:
                    # 先输出刚结束的一层耗时，再开始新一层计时。
                    now = time.time()
                    self._log_floor_time(now, previous_floor)
                    self.current_floor_start_time = now
                    self.current_floor_time_complete = True
                    self.theme_pack_timing_start_count += 1
                    theme_pack_active = True
                    preparing = False
                    main_loop_count += 50
                continue

            # 中途启动时从脚本启动时刻计时；准备页面会清除此记录，等卡包页开始完整计时。
            if self.current_floor_start_time is None and not preparing:
                self.current_floor_start_time = run_start_time

            # 遇到选择增益事件（少见）
            if auto.click_element("mirror/road_in_mir/event_effect_button.png", threshold=0.75):
                auto.click_element("mirror/road_in_mir/select_event_effect_confirm.png")
                continue

            # 在镜牢中寻路
            if auto.find_element("mirror/road_in_mir/legend_assets.png"):
                theme_pack_active = False
                auto.mouse_to_blank()
                while auto.take_screenshot() is None:
                    continue
                from tasks.mirror.search_road import route_dialog_visible

                if route_dialog_visible():
                    # The map legend remains detectable underneath a pause prompt.
                    if (auto.take_screenshot() is not None and route_dialog_visible()
                            and auto.find_element("mirror/road_in_mir/legend_assets.png")):
                        self._last_scene_name = "search_road"
                        self.oscillation_abort_reason = "地图被确认弹窗遮挡，保留现场"
                        self._save_forensic_screenshot()
                        return False
                    continue
                map_alive = self._sample_map_alive_count()
                self._read_map_hud_telemetry()
                if auto.click_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png"):
                    continue
                if auto.find_element("teams/identify_assets.png"):
                    continue
                if auto.find_element("mirror/shop/shop_coins_assets.png", model="normal"):
                    continue
                if auto.find_element("mirror/claim_reward/claim_rewards_assets.png") and auto.find_element(
                    "mirror/claim_reward/complete_mirror_100%_assets.png"
                ):
                    break
                if retry() is False:
                    continue
                # 楼层未知且本层尚未识别失败才尝试；失败后不再重试，等进入新的层（卡包页）再识别。
                if self.floor == 0 and not self.floor_detect_failed:
                    self.floor = get_floor(self.floor)
                    self.floor_detect_failed = self.floor == 0
                    self.mirror_map.refresh_floor(self.floor)

                if cfg.floor_3_exit and self.floor >= 4:
                    continue

                while auto.take_screenshot() is None:
                    continue
                if auto.find_element("mirror/road_in_mir/legend_assets.png"):
                    _, elapsed = self._time_call(self.search_road, map_alive=map_alive)
                    self.find_road_total_time += elapsed
                    if self._record_scene_dispatch("search_road", elapsed, detail=f"floor {self.floor}"):
                        # A blocked road is not a reward page. Leave the map untouched.
                        return False
                continue

            # 隐藏 Boss『! HIDDEN ! / 次元反转区域』优先尝试脱离，禁止无脑进战
            if self._try_escape_hidden_encounter():
                continue

            # 进入节点
            if auto.find_element("mirror/road_in_mir/enter_assets.png"):
                self._sample_map_alive_count()
            if auto.click_element("mirror/road_in_mir/enter_assets.png"):
                continue

            # 选择镜牢队伍
            if auto.find_element("mirror/road_to_mir/select_team_stars_assets.png"):
                preparing = True
                self.current_floor_start_time = None
                self.select_mirror_team()
                continue

            if battle.fail_times >= (1 if getattr(self, "settle_on_hopeless", False) else 5):
                battle.fail_times = 0
                if getattr(self, "settle_on_hopeless", False):
                    self._request_forfeit_settle = True
                    log.warning("[HopelessSettle] 常规战斗失利且开启止损直接结算，跳过重开并进入结算")
                else:
                    self.re_start()
                    preparing = True
                continue

            # 战斗配队的情况
            if auto.find_element("teams/identify_assets.png"):
                # 如果第一次启动脚本，还没进行编队，就先编队
                trial = getattr(self, "farm_strategy", None)
                if trial:
                    routes = self.expert_advisor.decision_ledger.floors.get(self.floor, {}).get("routes", [])
                    trial.prepare(self.floor, routes[-1] if routes else None)
                    self.first_battle = False
                elif self.first_battle:
                    t0 = time.time()
                    team_formation(self.sinner_team)
                    tf_dt = time.time() - t0
                    self.first_battle = False
                    if self._record_scene_dispatch("team_formation", tf_dt, detail=f"floor {self.floor}"):
                        return False
                    continue
                # 战斗配队失败的情况
                if auto.click_element("teams/none_sinner_assets.png", model="clam"):
                    self.first_battle = True
                    continue
                # 如果未开启战斗直至全灭，则检测罪人幸存人数是否少于10人
                if (
                    not cfg.fight_to_last_man
                    and not self.defense_for_solo
                    and not (
                        auto.find_element("teams/12_sinner_live_assets.png",threshold=0.75)
                        or auto.find_element("teams/11_sinner_live_assets.png")
                        or auto.find_element("teams/10_sinner_live_assets.png")
                    )
                ):
                    continue_mirror = check_team()
                    # 如果还有至少5人能战斗就继续，不然就退出重开
                    if continue_mirror is False and self.first_battle is False:
                        self.re_start()
                        preparing = True
                formation = getattr(auto, "screenshot", None)
                if auto.click_element("battle/chaim_to_battle_assets.png") or auto.click_element(
                    "battle/normal_to_battle_assets.png"
                ):
                    advisor = getattr(self, "expert_advisor", None)
                    if advisor is not None and advisor.is_enabled and (self.floor or 0) >= 11:
                        from module.expert.extreme_battle import read_rouge_formation

                        advisor.rouge_formation = read_rouge_formation(formation)
                    retry()
                    continue

            # 没有配队的情况
            if auto.find_element("battle/select_none_assets.png"):
                auto.mouse_click_blank()
                self.first_battle = True
                continue

            # 极难战斗接管检测到全灭(DEFEAT)退回外层后，清理结算弹窗以免空识死循环
            if self._dismiss_battle_defeat_modal():
                continue

            # 在战斗中
            if auto.find_element("battle/more_information_assets.png") or auto.find_element(
                "battle/in_mirror_assets.png"
            ):
                if self._dispatch_fight():
                    return False
                continue
            elif battle.identify_keyword_turn and self.LOOP_COUNT - main_loop_count < 5:
                if auto.find_element("battle/turn_assets.png") or auto.find_element("battle/in_mirror_assets.png"):
                    if self._dispatch_fight():
                        return False
                    continue
            else:
                turn_bbox = ImageUtils.get_bbox(ImageUtils.load_image("battle/turn_assets.png"))
                turn_ocr_result = auto.find_text_element("turn", turn_bbox)
                if turn_ocr_result is not False:
                    if self._dispatch_fight():
                        return False
                    continue
            if auto.find_element("battle/win_rate_card.png") and auto.find_element("battle/gear_right.png"):
                if self._dispatch_fight():
                    return False
                continue
            # 如果遇到选择ego饰品的情况（置于战斗接管前，避免战后选词条/饰品被误判为战斗阶段）
            if auto.find_element("mirror/road_in_mir/acquire_ego_gift_card.png"):
                if self._dispatch_acquire_ego_gift(type=1):
                    return False
                continue
            if (
                main_loop_count < 50
                and auto.find_element("mirror/road_in_mir/acquire_ego_gift_box_assets.png", model="clam")
                and auto.find_element(
                    "mirror/road_in_mir/acquire_ego_gift_refuse_assets.png",
                    model="clam",
                )
            ):
                if self._dispatch_acquire_ego_gift(type=2):
                    return False
                continue
            if main_loop_count < 30 and auto.find_language_text("拒绝饰品", "refuse"):
                if self._dispatch_acquire_ego_gift(type=2):
                    return False
                continue

            # Keep the pre-click panel. The next frame can already be the encounter reward selection.
            reward_shot = getattr(auto, "screenshot", None)
            if auto.click_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png"):
                observer = getattr(getattr(self, "expert_advisor", None), "observe_boss_reward", None)
                if callable(observer):
                    observer(self.floor, reward_shot, final=True)
                continue

            # 选择奖励卡
            if auto.find_element("mirror/road_in_mir/select_encounter_reward_card_assets.png"):
                t0 = time.time()
                self.get_reward_card()
                rc_dt = time.time() - t0
                if self._record_scene_dispatch("reward_card", rc_dt, detail=f"floor {self.floor}"):
                    return False
                continue

            # 镜牢星光
            if auto.find_element("mirror/road_to_mir/dreaming_star/coins_assets.png", model="normal"):
                preparing = True
                self.current_floor_start_time = None
                self.enter_mir_with_star()
                continue

            # 战斗兜底：仅当未处于饰品/奖励卡选择界面时才执行 _detect_screen_phase
            if (
                auto.screenshot is not None
                and hasattr(auto.screenshot, "convert")
                and not auto.find_element("mirror/road_in_mir/acquire_ego_gift_card.png", threshold=0.68)
                and not auto.find_element("mirror/road_in_mir/select_encounter_reward_card_assets.png", threshold=0.68)
            ):
                try:
                    import cv2
                    import numpy as np

                    from module.expert.extreme_battle import _detect_screen_phase

                    bgr_chk = cv2.cvtColor(np.asarray(auto.screenshot.convert("RGB")), cv2.COLOR_RGB2BGR)
                    selecting = _detect_screen_phase(bgr_chk, cfg.set_win_size / 1440.0) == "select"
                except Exception:
                    selecting = False
                # Only perception can fall through. A stopped battle must leave
                # its screen intact and reach the same handler as a direct match.
                if selecting:
                    if self._dispatch_fight():
                        return False
                    continue

            # 遇到事件
            if skip_pos := auto.find_element("event/skip_assets.png"):
                if self._is_event_skip_button_active(auto.screenshot, skip_pos, cfg.set_win_size / 1440.0):
                    auto.click_element("event/skip_assets.png", times=6)
                t0 = time.time()
                self.event_handling()
                ev_dt = time.time() - t0
                if self._record_scene_dispatch("event", ev_dt, detail=f"floor {self.floor}"):
                    return False
                continue
            if (
                auto.find_element("event/choices_assets.png")
                or auto.find_element("event/select_first_option_assets.png")
                or auto.find_element("event/perform_the_check_feature_assets.png")
                or event_handling.check_continue_visible(auto)
            ):
                t0 = time.time()
                self.event_handling()
                ev_dt = time.time() - t0
                if self._record_scene_dispatch("event", ev_dt, detail=f"floor {self.floor}"):
                    return False
                continue

            # 挑战制约配置（高层进入特殊节点/挑战关卡时的制约面板）
            if self._handle_challenge_constraints_if_present():
                continue

            # 商店事件（兼容已在治疗/单人复活/结果子界面断线续跑）
            if (
                auto.find_element("mirror/shop/shop_coins_assets.png")
                or auto.find_element("mirror/shop/heal_sinner/heal_sinner_return_assets.png")
                or auto.find_element("选择要复活", find_type="text", model="clam")
                or auto.find_element("额外恢复", find_type="text", model="clam")
            ):
                _, elapsed = self._time_call(self.in_shop)
                self.shop_total_time += elapsed
                if self._record_scene_dispatch("shop", elapsed, detail=f"floor {self.floor}"):
                    return False
                continue

            # 在主界面时，开始进入镜牢
            if auto.click_element("home/drive_assets.png") or auto.find_element("home/window_assets.png"):
                auto.sleep(0.5)
                if self.road_to_mir() and self.bequest_from_the_previous_game:
                    break
                continue
            # 在镜牢界面，进入镜牢
            if auto.click_element("mirror/road_to_mir/enter_assets.png"):
                if self.road_to_mir() and self.bequest_from_the_previous_game:
                    break
                continue

            # 初始饰品选择
            if auto.find_element("mirror/road_to_mir/activate_gift_search_on_assets.png") or auto.find_element(
                "mirror/road_to_mir/activate_gift_search_off_assets.png"
            ):
                preparing = True
                self.current_floor_start_time = None
                self.select_init_ego_gift()
                continue

            if auto.find_element("mirror/road_to_mir/observe_ego_gift/bleed.png",my_crop=self.observe_bbox) or auto.find_element(
                    "mirror/road_to_mir/observe_ego_gift/burn.png",my_crop=self.observe_bbox):
                preparing = True
                self.current_floor_start_time = None
                self.select_observe_ego_gift()
                continue

            if auto.find_element("home/first_prompt_assets.png", model="clam", threshold=0.9):
                from tasks.base.back_init_menu import safe_page_guard

                if safe_page_guard(auto, None, "click_back_template"):
                    if back_button := auto.click_element("home/back_assets.png", model="normal"):
                        auto.mouse_click(back_button[0], back_button[1])
                    elif back_button := auto.click_element("home/back2_assets.png", model="normal"):
                        auto.mouse_click(back_button[0], back_button[1])
                continue

            # 防卡死：先排除详情抽屉遮挡（误点 Boss 本体弹出时 ESC 清理），再走常规兜底
            if self._dismiss_battle_detail_drawer_if_present():
                continue
            auto.mouse_click_blank()
            if retry() is False:
                continue
            main_loop_count -= 1
            if main_loop_count % 10 == 0:
                log.debug(f"镜牢道中识别次数剩余{main_loop_count}次")
            if main_loop_count < 75:
                auto.model = "normal"
                auto.mouse_to_blank(move_back=False)
                log.debug("识别模式切换到正常模式")
            if main_loop_count < 15:
                auto.model = "aggressive"
                log.debug("识别模式切换到激进模式，警告，道中识别可能会出错")
            if main_loop_count < 0:
                if back_menu_count > 5:
                    raise backMainWinError("镜牢道中出错,请手动操作重试")
                log.error("镜牢道中识别失败次数达到最大值,正在返回主界面")
                back_init_menu()
                back_menu_count += 1
                main_loop_count = 250

        msg = "开始进行镜牢奖励领取"
        log.info(msg)

        if self.bequest_from_the_previous_game:
            self.get_reward_in_road()

        main_loop_count = 20
        auto.model = "clam"
        failed = None
        while not self.bequest_from_the_previous_game:
            # 自动截图
            if auto.take_screenshot() is None:
                auto.mouse_to_blank()
                continue
            if auto.find_element("base/waiting_assets.png") or auto.find_element("base/waiting_2_assets.png"):
                continue
            if (
                not auto.find_element("mirror/claim_reward/complete_mirror_100%_assets.png")
                and failed is None
                and cfg.floor_3_exit is False
            ):
                failed = True
            if auto.find_element("mirror/claim_reward/complete_mirror_100%_assets.png") or auto.find_element(
                "mirror/claim_reward/clear_assets.png"
            ):
                failed = False
                log.debug("镜牢完成度100%，能够正常领取奖励")
            # 如果回到主界面，退出循环
            if auto.find_element("home/drive_assets.png"):
                break
            if auto.click_element("battle/battle_finish_confirm_assets.png"):
                if getattr(self, "observe_receipt", None) and self.observe_receipt(auto.screenshot):
                    self._receipt_submitted = True
                continue
            if self._dismiss_reward_receipt():
                continue
            if auto.click_element(
                "mirror/claim_reward/claim_rewards_confirm_assets.png",
                threshold=0.75,
                model="clam",
                take_screenshot=True,
            ):
                continue
            if failed:
                auto.mouse_click_blank()
                auto.sleep(0.5)
                complete_mirror_bbox = ImageUtils.get_bbox(
                    ImageUtils.load_image("mirror/claim_reward/complete_mirror_100%_assets.png")
                )
                if auto.find_text_element("100", complete_mirror_bbox):
                    failed = False
                    continue
                if auto.click_element("mirror/claim_reward/claim_rewards_assets.png"):
                    auto.sleep(1)
                if auto.click_element("mirror/claim_reward/claim_forfeit_assets.png", model="normal", take_screenshot=True):
                    continue
            else:
                if self.hard_reward_eligible and cfg.save_rewards:
                    auto.click_element("mirror/claim_reward/claim_rewards_assets.png")
                    auto.sleep(1)
                    pos = auto.find_element(
                        "mirror/claim_reward/use_enkephalin_assets.png",
                        take_screenshot=True,
                    )
                    if pos:
                        auto.mouse_click(pos[0] - 300 * (cfg.set_win_size / 1440), pos[1])
                        auto.sleep(1)
                    continue
                elif (not getattr(self, "_receipt_exit_attempted", False)
                      and auto.click_element("mirror/claim_reward/claim_rewards_assets.png")):
                    auto.sleep(1)
                    # The same lower-right control can still match on exit.
                    # Never re-run bonus selection or the debit after a receipt.
                    if getattr(self, "_receipt_submitted", False):
                        self._receipt_exit_attempted = True
                        continue
                    self._apply_weekly_bonus_preferences(sleep_before_single=True)
                    self._remember_pass_offer()
                    if self._claim_with_modules(take_screenshot=True):
                        auto.sleep(1)
                    retry()
                    continue
            if self._claim_with_modules(threshold=0.75):
                auto.sleep(1)
                continue
            # 处理周年活动弹出的窗口
            if auto.click_element("home/close_anniversary_event_assets.png"):
                continue
            retry()
            main_loop_count -= 1
            if main_loop_count % 3 == 0:
                log.debug(f"镜牢奖励识别次数剩余{main_loop_count}次")
            if main_loop_count < 10:
                auto.model = "normal"
                auto.mouse_to_blank(move_back=False)
                log.debug("识别模式切换到正常模式")
            if main_loop_count < 5:
                auto.model = "aggressive"
                log.debug("识别模式切换到激进模式")
            if main_loop_count < 0:
                raise cannotOperateGameError("镜牢奖励领取出错,请手动操作重试")

        if failed:
            return False
        # 计时结束
        end_time = time.time()
        elapsed_time = end_time - run_start_time

        if self.theme_pack_timing_start_count == 5:  # 五层都从卡包页开始计时，才更新完整一轮的耗时历史。
            team = cfg.config.teams.get(f"{self.team_order}")
            if team:
                team_history = {
                    "total_mirror_time_hard": team.total_mirror_time_hard,
                    "mirror_hard_count": team.mirror_hard_count,
                    "total_mirror_time_normal": team.total_mirror_time_normal,
                    "mirror_normal_count": team.mirror_normal_count,
                }
            else:
                team_history = {}

            def calculate_time(time_list, elapsed_time, count):
                """计算新的平均时间"""
                total_avr = time_list[0] if len(time_list) > 0 else 0
                last_five = time_list[1] if len(time_list) > 1 else 0
                last_ten = time_list[2] if len(time_list) > 2 else 0

                total_time = total_avr * count + elapsed_time
                total_five = last_five * min(count, 4) + elapsed_time
                total_ten = last_ten * min(count, 9) + elapsed_time

                total_avr = total_time / (count + 1)
                last_five = total_five / min(count + 1, 5)
                last_ten = total_ten / min(count + 1, 10)
                return [total_avr, last_five, last_ten]

            if self.hard_reward_eligible:
                team_total_battle_time_hard = team_history.get("total_mirror_time_hard", [0.0, 0.0, 0.0])
                team_total_battle_count = team_history.get("mirror_hard_count", 0)
                team_history["total_mirror_time_hard"] = calculate_time(
                    team_total_battle_time_hard, elapsed_time, team_total_battle_count
                )
                team_total_battle_count += 1
                team_history["mirror_hard_count"] = team_total_battle_count
            else:
                team_total_battle_time_normal = team_history.get("total_mirror_time_normal", [0.0, 0.0, 0.0])
                team_total_battle_count = team_history.get("mirror_normal_count", 0)
                team_history["total_mirror_time_normal"] = calculate_time(
                    team_total_battle_time_normal, elapsed_time, team_total_battle_count
                )
                team_total_battle_count += 1
                team_history["mirror_normal_count"] = team_total_battle_count
            if team:
                team.total_mirror_time_hard = team_history.get("total_mirror_time_hard", [0.0, 0.0, 0.0])
                team.mirror_hard_count = team_history.get("mirror_hard_count", 0)
                team.total_mirror_time_normal = team_history.get("total_mirror_time_normal", [0.0, 0.0, 0.0])
                team.mirror_normal_count = team_history.get("mirror_normal_count", 0)
            else:
                log.warning(f"无法找到编队{self.team_number}的历史记录，无法更新数据")
            log.debug(team_history)

        # 从领奖页中途启动时，同样输出启动后这一段不完整的耗时。
        if self.current_floor_start_time is None:
            self.current_floor_start_time = run_start_time
        self._log_floor_time(end_time, self.floor)

        # 输出战斗总时间
        msg = "此次镜牢在战斗"
        to_log_with_time(msg, self.battle_total_time)

        # 输出事件总时间
        msg = f"此次镜牢走的事件次数{self.event_times}"
        log.info(msg)
        # 输出事件总时间
        msg = "此次镜牢在事件"
        to_log_with_time(msg, self.event_total_time)

        # 输出商店总时间
        msg = "此次镜牢中在商店"
        to_log_with_time(msg, self.shop_total_time)

        # 输出寻路总时间
        msg = "此次镜牢中在寻路"
        to_log_with_time(msg, self.find_road_total_time)

        # debug输出时间
        log.debug(
            f"战斗时间:{self.battle_total_time} 事件时间:{self.event_total_time} 商店时间:{self.shop_total_time} 寻路时间:{self.find_road_total_time} 总时间:{elapsed_time}"
        )

        # 输出镜牢总时间
        msg = f"此次镜牢使用{self.system}体系队伍"
        to_log_with_time(msg, elapsed_time)

        return True

    def enter_mir_with_star(self):
        coins = auto.find_element("mirror/road_to_mir/dreaming_star/coins_assets.png",model="normal")
        scale = cfg.set_win_size / 1440
        entry_val = None
        if coins:
            try:
                star_shot = self._capture_bar_shot()
                if star_shot is not None:
                    shot_dest = getattr(self, "_entry_starlight_shot_path", None)
                    if shot_dest:
                        from pathlib import Path

                        Path(shot_dest).parent.mkdir(parents=True, exist_ok=True)
                        star_shot.save(shot_dest)
                    from PIL import Image as _PILImage

                    if isinstance(star_shot, _PILImage.Image):
                        pil_star = star_shot.convert("RGB")
                    else:
                        pil_star = _PILImage.fromarray(np.asarray(star_shot)).convert("RGB")
                    sw, sh = pil_star.size
                    box_scale = sh / 1440.0
                    rx1 = max(0, min(sw - 1, int(round(1560 * box_scale))))
                    ry1 = max(0, min(sh - 1, int(round(60 * box_scale))))
                    rx2 = max(rx1 + 1, min(sw, int(round(1775 * box_scale))))
                    ry2 = max(ry1 + 1, min(sh, int(round(125 * box_scale))))
                    crop_star = pil_star.crop((rx1, ry1, rx2, ry2))
                    up_star = crop_star.resize((crop_star.width * 2, crop_star.height * 2))
                    s_res = ocr.run(np.asarray(up_star))
                    s_txts = getattr(s_res, "txts", None)
                    s_raw = (
                        " ".join(str(t).strip() for t in s_txts if str(t).strip())
                        if s_txts is not None
                        else ""
                    )
                    entry_val = self._parse_hud_int(s_raw)
                    if entry_val is None and s_raw:
                        digs = re.findall(r"\d{1,5}", s_raw)
                        if digs:
                            entry_val = int(max(digs, key=len))
                    if entry_val is not None:
                        self.entry_starlight = entry_val
                        log.info(f"[Starlight] 开局加护页读取星芒余额={self.entry_starlight}")
            except Exception as exc:
                log.debug(f"[Starlight] 开局星芒余额读取跳过: {exc}")
        if getattr(self, "check_opening", None):
            self.check_opening(entry_val)
        first_starlight = [coins[0] - 1800 * scale, coins[1] + 300 * scale]
        starlights_X = [first_starlight[0] + (i % 5) * 400 * scale for i in range(10)]
        starlights_Y = [first_starlight[1] + (i // 5) * 480 * scale for i in range(10)]

        loop_count = 30
        auto.model = "clam"
        while True:
            # 自动截图
            if auto.take_screenshot() is None:
                continue

            if auto.find_element("mirror/road_to_mir/bleed_gift_assets.png"):
                break

            if self.use_starlight and auto.click_element(
                "mirror/road_to_mir/dreaming_star/no_convert_star_to_cost_assets.png"
            ):
                continue
            if not self.use_starlight and auto.click_element(
                "mirror/road_to_mir/dreaming_star/convert_star_to_cost_assets.png"
            ):
                continue

            if auto.click_element(
                "mirror/road_to_mir/dreaming_star/select_star_confirm_assets.png",
                model="normal",
            ):
                break

            bonus_num = len(self.opening_bonus)
            level_count = self.opening_bonus.count(1)
            level_plus_count = self.opening_bonus.count(2)
            level_plusplus_count = self.opening_bonus.count(3)
            if level_count == bonus_num:
                auto.click_element("mirror/road_to_mir/select_all_stars_assets.png")
            elif level_plus_count == bonus_num:
                all_pos = auto.click_element("mirror/road_to_mir/select_all_stars_assets.png")
                auto.sleep(0.4)
                if not auto.click_element(
                    "mirror/road_to_mir/dreaming_star/level_one_bonus_assets.png",
                    take_screenshot=True,
                    model="normal",
                ):
                    if isinstance(all_pos, (tuple, list)) and len(all_pos) >= 2:
                        auto.mouse_click(int(round(all_pos[0])), int(round(all_pos[1] + 105 * scale)))
                    else:
                        auto.mouse_click(int(round(2392 * scale)), int(round(1123 * scale)))
                auto.sleep(0.35)
            elif level_plusplus_count == bonus_num:
                all_pos = auto.click_element("mirror/road_to_mir/select_all_stars_assets.png")
                auto.sleep(0.4)
                if not auto.click_element(
                    "mirror/road_to_mir/dreaming_star/level_two_bonus_assets.png",
                    take_screenshot=True,
                    model="normal",
                ):
                    if isinstance(all_pos, (tuple, list)) and len(all_pos) >= 2:
                        auto.mouse_click(int(round(all_pos[0])), int(round(all_pos[1] + 165 * scale)))
                    else:
                        auto.mouse_click(int(round(2392 * scale)), int(round(1183 * scale)))
                auto.sleep(0.35)
            else:
                for i in range(bonus_num):
                    if self.opening_bonus[i] >= 1:
                        auto.mouse_action_with_pos((starlights_X[i], starlights_Y[i]))
                    if self.opening_bonus[i] == 2:
                        auto.mouse_action_with_pos(
                            (starlights_X[i] - 80 * scale, starlights_Y[i] + 320 * scale),
                        )
                    elif self.opening_bonus[i] == 3:
                        auto.mouse_action_with_pos(
                            (starlights_X[i] + 80 * scale, starlights_Y[i] + 320 * scale),
                        )

            if auto.click_element("mirror/road_to_mir/dreaming_star/dreaming_star_enter_assets.png"):
                auto.sleep(0.5)
                continue

            if retry() is False:
                return False
            loop_count -= 1
            if loop_count % 5 == 0:
                log.debug(f"进入镜牢识别次数剩余{loop_count}次")
            if loop_count < 20:
                auto.model = "normal"
                auto.mouse_to_blank(move_back=False)
                log.debug("识别模式切换到正常模式")
            if loop_count < 10:
                auto.model = "aggressive"
                log.debug("识别模式切换到激进模式")
            if loop_count < 0:
                raise cannotOperateGameError("无法进入镜牢，不能进行下一步,请手动操作重试")

    @staticmethod
    def _initial_gift_positions(gifts):
        """先核对三行位置，再按优先级选择。相似图标可能命中同一行。"""
        scale = cfg.set_win_size / 1080

        def aligned(rows):
            ordered = sorted(rows.items())
            return all(80 * scale <= (b[1] - a[1]) / (j - i) <= 240 * scale
                       for (i, a), (j, b) in zip(ordered, ordered[1:]))

        hits = {i: pos for i, target in gifts if (pos := auto.find_element(target))}
        if not hits:
            return {}
        # 沉沦图标能以 0.845 匹配流血，呼吸第二、三行互相可达 0.877。
        if len(hits) == 1 or not aligned(hits):
            hits = {i: pos for i, target in gifts if i in hits and (pos := auto.find_element(target, threshold=0.9))}
            if not hits or not aligned(hits):
                return {}
        for i, target in gifts:
            if i not in hits and (pos := auto.find_element(target, threshold=0.7)) and aligned({**hits, i: pos}):
                hits[i] = pos
        if len(hits) == 2:
            # 只有两行已定位且第三行与按钮的实测偏移一致时，才允许补齐。
            anchor = auto.find_element("mirror/road_to_mir/select_init_ego_gifts_confirm_assets.png")
            if anchor:
                missing = next(i for i, _ in gifts if i not in hits)
                dy = {1: -490, 2: -330, 3: -170}[missing]
                hits[missing] = (anchor[0] - 340 * scale, anchor[1] + dy * scale)
        return hits if len(hits) == 3 and aligned(hits) else {}

    def select_init_ego_gift(self):
        scroll = False
        tab_requested = False
        rows_requested = False
        submitted = False
        loop_count = 30
        auto.model = "clam"

        team_system = self.system
        if self.opening_items:
            team_system = all_systems[self.opening_items_system]
        start_gift_order = start_gift[self.opening_items_select] if self.opening_items else [1, 2, 3]
        gifts = [(i, f"mirror/road_to_mir/select_init_gift/{team_system}_ego_gift_{i}.png")
                 for i in start_gift_order]
        observe = self.observe_ego_gift and bool(self.observe_ego_gift_selected)
        search_on = "mirror/road_to_mir/activate_gift_search_on_assets.png"
        search_off = "mirror/road_to_mir/activate_gift_search_off_assets.png"
        log.debug("开始选择初始EGO")
        while loop_count > 0:
            loop_count -= 1
            if loop_count < 10 and auto.model != "aggressive":
                auto.model = "aggressive"
                log.debug("识别模式切换到激进模式")
            elif loop_count < 20 and auto.model == "clam":
                auto.model = "normal"
                auto.mouse_to_blank(move_back=False)
                log.debug("识别模式切换到正常模式")
            if loop_count % 5 == 0:
                log.debug(f"选择藏品识别次数剩余{loop_count}次")

            # 自动截图
            if auto.take_screenshot() is None:
                continue

            if (auto.find_element("mirror/theme_pack/feature_theme_pack_assets.png")
                    or auto.find_element("mirror/road_to_mir/observe_ego_gift/bleed.png", my_crop=self.observe_bbox)
                    or auto.find_element("mirror/road_to_mir/observe_ego_gift/burn.png", my_crop=self.observe_bbox)):
                return

            if auto.click_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png"):
                submitted = True
                auto.mouse_to_blank()
                continue

            # 确认后的旧帧不能再次点选，重复点击会取消已选中的饰品。
            toggle = not submitted and auto.find_element(search_off if observe else search_on)
            if submitted or not (toggle or auto.find_element(search_on if observe else search_off)):
                if retry() is False:
                    return False
                auto.sleep(0.2)
                continue

            if rows_requested:
                if auto.click_element("mirror/road_to_mir/select_init_ego_gifts_confirm_assets.png"):
                    submitted = True
                    auto.sleep(1)
                elif retry() is False:
                    return False
                continue

            if team_system in ("slash", "pierce", "blunt") and not scroll:
                if auto.find_element("mirror/road_to_mir/blunt_gift_1_assets.png"):
                    scroll = True
                elif slash_button := auto.find_element("mirror/road_to_mir/slash_gift_1.png"):
                    auto.mouse_drag(slash_button[0], slash_button[1], drag_time=0.2, dx=0, dy=-400)
                    auto.sleep(0.5)
                    continue

            positions = self._initial_gift_positions(gifts)
            if not positions:
                if not tab_requested and auto.click_element(f"mirror/road_to_mir/{team_system}_gift_assets.png"):
                    tab_requested = True
                    continue
                if retry() is False:
                    return False
                tab_requested = False
                continue

            # 复用同帧坐标，保留原有顺序。
            if toggle and not observe:
                auto.mouse_action_with_pos(toggle)
            for gift_id in start_gift_order:
                auto.mouse_action_with_pos(positions[gift_id])

            if toggle and observe:
                auto.mouse_action_with_pos(toggle)
            rows_requested = True
        raise cannotOperateGameError("初始饰品选择未核实，停止重复操作并保留当前画面")

    def select_observe_ego_gift(self):
        """
        观测EGO饰品选择
        """
        def _select_gift(level_p):
            first_gift = (level_p[0], level_p[1] + 80 * my_scale)
            select_gift_point = (first_gift[0] + (gift_col - 1) * 165 * my_scale,
                                 first_gift[1] + (gift_row - 1) * 160 * my_scale)
            if select_gift_point[1] < gift_box[-1]:
                auto.mouse_click(select_gift_point[0], select_gift_point[1])
            else:
                step = 300 * my_scale
                height = step
                if select_gift_point[1] - gift_box[-1] > step:
                    height = select_gift_point[1] - gift_box[-1]
                    result = [step] * int(height // step) + ([int(height % step)] if int(height % step) > 0 else [])
                else:
                    result = [step]
                for s in result:
                    auto.mouse_drag(
                        gift_box[-2] - 100 * my_scale,
                        gift_box[-1] - 100 * my_scale,
                        dy=-s,
                        drag_time=1.5,
                    )
                    auto.sleep(1.5)
                auto.mouse_click(select_gift_point[0], select_gift_point[1] - height)

        log.debug("开始选择观测EGO饰品")
        auto.model = "clam"

        my_scale = cfg.set_win_size / 1440
        first_point = None
        second_point = None
        for _ in range(3):
            if first_point and second_point:
                break
            if not second_point:
                if point := auto.find_element("mirror/road_to_mir/observe_ego_gift/bleed.png",my_crop=self.observe_bbox,take_screenshot=True):
                    second_point = point
                    auto.mouse_click(point[0], point[1])
                    auto.sleep(0.5)
            if not first_point:
                if point := auto.find_element("mirror/road_to_mir/observe_ego_gift/burn.png",my_crop=self.observe_bbox,take_screenshot=True):
                    first_point = point
                    auto.mouse_click(point[0], point[1])
                    auto.sleep(0.5)

        if not first_point or not second_point:
            return

        # 体系之间的间距
        system_distance = second_point[0] - first_point[0]
        log.debug(f"观测饰品体系间距: {system_distance}")

        gift_box = ImageUtils.get_bbox(ImageUtils.load_image("mirror/road_to_mir/observe_ego_gift/gift_box_bbox.png"))

        # 选择观测饰品
        for gift_id in self.observe_ego_gift_selected:
            # 从文件名推断体系，如 "bleed_3_3_7" -> "bleed"
            gm = re.match(r"^([a-z]+)_", gift_id)
            if not gm:
                log.warning(f"无法解析饰品体系：{gift_id}，跳过")
                continue
            file_system = gm.group(1)
            gift_information = gift_id.split("_")[1:]
            gift_level =int(gift_information[0])
            gift_row =int(gift_information[1]) # 所在行
            gift_col =int(gift_information[2]) # 所在列

            # 选择体系
            if file_system == "general":
                system_index = 10
            else:
                system_index = [k for k, v in observe_system.items() if v == file_system][0]

            log.debug(f"观测饰品体系索引: {system_index}")
            # 选择体系，先点一下其他体系，再点回来，重置页面
            auto.mouse_click(first_point[0], first_point[1])
            auto.sleep(0.5)
            auto.mouse_click(second_point[0], second_point[1])
            auto.sleep(0.5)
            auto.mouse_click(first_point[0] + system_distance * system_index, first_point[1])
            auto.sleep(0.5)

            if level_point := auto.find_element(f"mirror/road_to_mir/observe_ego_gift/Level_{"I"*gift_level}.png",threshold=0.85,take_screenshot=True):
                _select_gift(level_point)
            else:
                level_point = None
                for _ in range(5):
                    auto.mouse_drag(
                        gift_box[-2] - 100 * my_scale,
                        gift_box[-1] - 100 * my_scale,
                        dy=-(gift_box[-1]-gift_box[1])/2,
                        drag_time=1.5,
                    )
                    if p:= auto.find_element(f"mirror/road_to_mir/observe_ego_gift/Level_{"I"*gift_level}.png",threshold=0.85,take_screenshot=True):
                        level_point = p
                        break
                if level_point is None:
                    continue
                _select_gift(level_point)
                auto.sleep(0.5)


        # 观测饰品选择完毕
        for _ in range(5):
            bbox =ImageUtils.get_bbox(ImageUtils.load_image("mirror/road_to_mir/observe_ego_gift/select_gift_bbox.png"))
            ocr_result = auto.find_language_text("选择", "select",bbox )
            if ocr_result:
                auto.mouse_click((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
                auto.sleep(1)
                if auto.click_element("mirror/shop/leave_shop_confirm_assets.png",take_screenshot=True):
                    break
        for _ in range(5):
            auto.click_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png",take_screenshot=True)

        for _ in range(3):
            bbox = ImageUtils.get_bbox(
                ImageUtils.load_image("mirror/road_to_mir/observe_ego_gift/reject_gift_bbox.png"))
            ocr_result = auto.find_language_text("拒绝", "reject", bbox)
            if ocr_result:
                auto.mouse_click((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
                auto.sleep(1)
                if auto.click_element("mirror/shop/leave_shop_confirm_assets.png",take_screenshot=True):
                    return

    def select_mirror_team(self):
        trial = getattr(self, "farm_strategy", None)
        chance_to_select_team = 5
        while not select_battle_team(self.team_number):
            if trial:
                from tasks.mirror.hollow_farm import TrialStopped

                raise TrialStopped("未核实第九编队名称，未提交队伍")
            chance_to_select_team -= 1
            if chance_to_select_team < 0:
                log.error("无法寻得队伍")
                raise unableToFindTeamError("无法寻得队伍，请检查队伍名称是否为默认名称")
        # 加载编队码（如果启用）
        team_setting = cfg.config.teams.get(str(self.team_order))
        if trial:
            trial.verify_roster()
        elif (not getattr(self, "managed_formation", False) and team_setting
              and team_setting.use_team_code and team_setting.team_code):
            if not load_team_code_in_game(team_setting.team_code):
                log.warning("编队码加载失败，继续使用当前队伍配置")
        loop_count = 30
        auto.model = "clam"
        while auto.find_element("mirror/road_to_mir/dreaming_star/coins_assets.png") is None:
            if auto.take_screenshot() is None:
                continue
            loop_count -= 1
            if loop_count % 5 == 0:
                log.debug(f"选择队伍识别次数剩余{loop_count}次")
            if loop_count < 20:
                auto.model = "normal"
                auto.mouse_to_blank(move_back=False)
                log.debug("识别模式切换到正常模式")
            if loop_count < 10:
                auto.model = "aggressive"
                log.debug("识别模式切换到激进模式")
            if loop_count < 5:
                if auto.find_language_text("平均", "current"):
                    auto.click_element("mirror/road_to_mir/enter_mirror_confirm.png")
            if loop_count < 0:
                log.error("无法进入镜牢,尝试回到初始界面")
                back_init_menu()
                break
            if retry() is False:
                return False
            if auto.click_element("mirror/road_to_mir/level_confirm_assets.png"):
                continue
            if auto.click_element("mirror/road_to_mir/select_team_confirm_assets.png"):
                auto.sleep(0.5)
                loop_count -= 1
                continue

        auto.sleep(3)

    def _secondary_reward_system(self) -> str | None:
        """Match the shop and team's victory-reward toggle, both before and after fusion."""
        if not self.second_system or not self.shop.second_system_action[2]:
            return None
        if self.second_system_setting == 1 or (self.second_system_setting == 0 and self.shop.fuse_IV):
            return all_systems[self.second_system_select]
        return None

    @begin_and_finish_time_log(task_name="镜牢寻路")
    @deep_route
    def search_road(self, *, map_alive=None):
        if cfg.mirror_keyboard_simple_pathfinding:
            ledger = getattr(getattr(self, "expert_advisor", None), "decision_ledger", None)
            if getattr(self, "endless_mode", False) or ledger is not None:
                from tasks.mirror.search_road import plan_keyboard_step

                try:
                    step = plan_keyboard_step(self.expert_advisor, self.floor, map_alive=map_alive)
                except Exception as exc:
                    log.warning(f"当前地图无法规划，沿用简单键盘寻路: {exc}")
                    step = None
                if step:
                    log.info(f"第 {self.floor} 层按已确认连线选择方向 {step}")
                    clicked = self.mirror_map.enter_next_node(step)
                    if ledger is not None:
                        ledger.record(self.floor, "route_click", clicked=bool(clicked))
                    return clicked
                if ledger is not None:
                    ledger.record(self.floor, "route", direction=None, map_alive=map_alive)
            if search_road_simple_keyboard():
                return True
            log.debug("简单键盘寻路失败，回退到常规寻路")

        try:
            if next_node := self.mirror_map.get_next_step():
                if next_node is True:
                    return True
                if self.mirror_map.enter_next_node(next_node):
                    return True
            log.debug("未能构建路线图，尝试使用最近节点法重新寻路")
        except NodeHeld:
            raise
        except Exception as e:
            log.debug(f"使用onnx模型寻路出错:{e}")
        finally:
            auto.mouse_to_blank()
        try:
            for _ in range(3):
                while auto.take_screenshot() is None:
                    continue
                if search_road_default_distance():
                    auto.sleep(1)
                    return True
                if enter_node(auto):
                    return True
                if retry() is False:
                    return False
            for _ in range(3):
                if cfg.background_click:
                    continue
                while auto.take_screenshot() is None:
                    continue
                if search_road_farthest_distance():
                    auto.sleep(1)
                    return True
                if retry() is False:
                    return False
        except InputAttributeError as e:
            log.error(f"寻路出错:{e}, 尝试重进镜牢")
            pass
        except Exception as e:
            log.error(f"寻路出错:{e}")
            return False
        if enter_node(auto, take_screenshot=True):
            return True
        start_time = time.time()
        log.info("寻路出错, 尝试重进镜牢")
        save_requested = False
        while True:
            from tasks.base.retry import check_times

            # 自动截图
            if auto.take_screenshot() is None:
                continue
            if auto.get_restore_time() is not None:
                start_time = max(start_time, auto.get_restore_time())
            if check_times(start_time):
                back_init_menu()
                return False
            save_click = handle_mirror_save_prompt(auto, requested=save_requested)
            if save_click is False:
                return False
            if save_click:
                break
            auto.mouse_to_blank()
            if enter_node(auto):
                return True
            if auto.click_element("home/drive_assets.png") or auto.find_element("home/window_assets.png"):
                auto.sleep(0.5)
                break
            if auto.click_element("mirror/road_in_mir/to_window_assets.png", threshold=0.75):
                save_requested = True
                continue
            if auto.click_element("mirror/road_in_mir/setting_assets.png"):
                auto.sleep(1)
                continue
            if retry() is False:
                return False

    def re_start(self):
        while True:
            # 自动截图
            if auto.take_screenshot() is None:
                continue
            if auto.click_element("mirror/road_in_mir/towindow&forfeit_confirm_assets.png"):
                break
            if auto.click_element("mirror/road_in_mir/forfeit_assets.png"):
                continue
            if auto.click_element("battle/give_up_assets.png"):
                continue
            if auto.click_element("mirror/road_in_mir/setting_assets.png"):
                continue
            auto.key_press("esc")
            auto.sleep(1)
            if retry() is False:
                return False
        # TODO耗时
        msg = f"满 身 疮 痍 ！ 重 开 ！此次战败耗时{time.time() - self.start_time}"
        log.info(msg)
        self.first_battle = True
        self.start_time = time.time()
        self.floor = 0
        self.theme_pack_timing_start_count = 0
        self.current_floor_start_time = None
        self.current_floor_time_complete = False
        self.floor_detect_failed = False

    @staticmethod
    def _is_event_skip_button_active(screenshot, pos, scale: float) -> bool:
        """检查事件右下角 SKIP 按钮是否为亮色可点状态（选项出现时灰暗不可点返回 False）。"""
        if screenshot is None or pos is None:
            return True
        try:
            arr = np.asarray(screenshot)
            if arr.ndim < 2 or arr.size == 0:
                return True
            h, w = arr.shape[:2]
            cx, cy = int(round(pos[0])), int(round(pos[1]))
            half_w = max(24, int(round(120 * scale)))
            half_h = max(14, int(round(45 * scale)))
            x1, x2 = max(0, cx - half_w), min(w, cx + half_w)
            y1, y2 = max(0, cy - half_h), min(h, cy + half_h)
            if x2 <= x1 or y2 <= y1:
                return True
            crop = arr[y1:y2, x1:x2]
            return float(np.percentile(crop, 95)) >= 75.0 and float(crop.max()) >= 95.0
        except Exception:
            return True

    def _wait_for_event_transition(self, clock: int, scale: float, *, result: bool,
                                   allow_hint: bool = True, story=None, needle_after: int | None = None) -> tuple | None:
        """Return a page hint on a moving intro. This passive wait never sends input."""
        # One bounded wait per stage. The slowest observed REC advanced about
        # 0.14 seconds per real second. Leave early when the panel changes.
        ending_probe = None
        for step in range(36):
            auto.sleep(1.5)
            if auto.take_screenshot() is None:
                return
            skip = auto.find_element("event/skip_assets.png", model="clam")
            if not skip or self._is_event_skip_button_active(auto.screenshot, skip, scale):
                return
            if (auto.find_element("event/perform_the_check_feature_assets.png", threshold=0.75, model="clam")
                    or auto.find_element("event/select_first_option_assets.png", model="clam")):
                return
            if step % 3 == 2:
                if result and not event_handling.check_result_visible(auto):
                    return
                new_clock = event_handling.intro_clock(auto.screenshot, result=result)
                if new_clock is None or new_clock <= clock:
                    return
                # On the rabbit and bone rolls REC keeps ticking after the
                # story appears. End only the wait, never reuse this frame
                # as either of the two confirmations required for input.
                if (result and story and step in (2, 11, 23)
                        and event_handling.new_roll_story(story[0], auto.screenshot, story[1])):
                    return
                # Reuse the first two passive clock samples. A stationary
                # ending can stop this wait only, never count as a new page.
                if (result and story and story[1] in ("11", "14") and step in (2, 5)
                        and not auto.find_element("event/choices_assets.png", model="clam")):
                    if step == 2:
                        ending_probe = auto.screenshot
                    elif ending_probe is not None and event_handling.roll_ending_unchanged(
                            story[0], ending_probe, auto.screenshot, clock, new_clock, threshold=story[1],
                            prior_roll=story[2] if len(story) == 3 else None):
                        log.info("已核实判定结尾未变，结束被动等待，交回常规识别")
                        return
                # A question can appear while REC keeps moving. Reuse at most
                # three clock samples instead of waiting out all 36 captures.
                if (allow_hint and not result and step in (2, 11, 23)
                        and not auto.find_element("event/choices_assets.png", model="clam")):
                    page = event_handling.check_question(auto.screenshot)
                    if (page and type(page[2]) is int and page[2] == new_clock and
                            (needle_after is None or (new_clock > needle_after and
                             page[:2] == ("".join(event_handling.NEEDLE_LINES), "narration")))):
                        return page
                clock = new_clock

    def _record_intro_timeout(self, samples: list, extended: bool, phase: str, *, roll_source=None,
                              continuous=False) -> None:
        """Retain the last probe pair and, on a stuck story, the original roll for comparison."""
        record = getattr(getattr(self, "expert_advisor", None), "record_stage", None)
        if (not callable(record) or len(samples) != 2 or samples[0][0] + 1 != samples[1][0]
                or samples[0][1] is samples[1][1]):
            return
        if phase == "after_result" and roll_source is not None:
            iteration, result, frame = roll_source
            try:
                record(f"mirror_roll_before_f{self.floor}",
                       {"floor": self.floor, "iteration": iteration, "phase": phase, "continuous": continuous,
                        "threshold": result[0], "score": result[1], "clock": result[2]}, screenshot=frame)
            except (OSError, ValueError, RuntimeError) as exc:
                log.warning(f"判定前帧未能保存，继续保留末尾画面 {exc}")
        for iteration, image in samples:
            try:
                record(f"mirror_intro_timeout_f{self.floor}",
                       {"floor": self.floor, "iteration": iteration, "extended": extended, "phase": phase},
                       screenshot=image)
            except (OSError, ValueError, RuntimeError) as exc:
                log.warning(f"事件识别画面未能保存，继续原恢复流程 {exc}")
                return

    def _late_event_transition(self, scale):
        """Recheck an idle event without sending input or resetting its retry budget."""
        # Two F5 checks appeared about 3s after the deadline. On a bright
        # background REC may be unreadable even while the animation is moving.
        previous = None
        first_frame = auto.screenshot
        last_clock = None
        # Returning to the lobby at REC 18.42 restarted the same F3 check.
        # Its panel appeared at REC 27.12. At 0.14x, the last 12.3 REC
        # seconds took 88s. Require progress on every extension after 4s.
        delays = (2.0, 2.0, 4.0, 4.0, 4.0) + (2.0,) * 38
        # On F1 the panel appeared between REC 29.11 and 29.22, just as
        # Escape covered it. F7 was selectable at 30.54. Only a moving
        # intro near that window may use the final six read-only samples.
        normal_end = len(delays)
        delays += (2.0,) * 6
        for sample in range(len(delays) + 1):
            if (event_handling.pending_sinner_check(auto) or event_handling.check_continue_visible(auto)
                    or auto.find_element("mirror/road_in_mir/legend_assets.png")
                    or auto.find_element("battle/turn_assets.png")):
                return True
            if sample == len(delays):
                break
            if sample >= normal_end and (last_clock is None or not 2600 <= last_clock < 3100):
                break
            timer = event_handling.event_timer_region(auto.screenshot)
            if timer is None or (previous is not None and np.array_equal(timer, previous)):
                break
            skip = auto.find_element("event/skip_assets.png", model="clam", threshold=0.81)
            if not skip or self._is_event_skip_button_active(auto.screenshot, skip, scale):
                break
            if sample >= 2:
                # At 0.14x the first two teams reached REC 16.95 and 16.70
                # before the panel opened. Each extra check needs fresh progress.
                if sample == 2:
                    if first_frame is auto.screenshot:
                        break
                    last_clock = event_handling.intro_clock(first_frame)
                current = event_handling.intro_clock(auto.screenshot)
                if last_clock is None or current is None or current <= last_clock:
                    break
                if sample >= normal_end and current >= 3100:
                    break
                last_clock = current
            previous = timer.copy()
            auto.sleep(delays[sample])
            if auto.take_screenshot() is None:
                break
        return False

    def event_handling(self):
        # 遇到有SKIP的情况
        event_start_time = time.time()
        loop_count = 30
        auto.model = "clam"
        event_chance = 15
        scale = cfg.set_win_size / 1440.0
        consecutive_skip_clicks = 0
        max_iterations = 80
        iteration = 0
        intro_at = None
        extended_intro = False
        intro_hint = None
        intro_samples = []
        check_selected = False
        last_result = None
        result_advanced = False
        roll_source = None
        story_roll = story_before = story_probe = story_iteration = None
        prior_question = None
        gift_probe = None
        # The chicken receipt re-entered as an intro 130s after its story.
        # Only the next dispatch may use this hint. It never supplies a frame.
        needle_award = NeedleReceipt(getattr(self, "_pending_needle_award", None))
        self._pending_needle_award = None
        followup_iteration = None
        advanced_page = None
        teaching_story = False
        page_budget = 2
        last_idle = -1
        while iteration < max_iterations:
            iteration += 1
            # retry() already takes a fresh screenshot, including after reconnects.
            if retry() is False:
                return False

            # 如果在战斗中或回到镜牢路线图中，则跳出循环
            if auto.find_element("battle/turn_assets.png"):
                break
            if auto.find_element("mirror/road_in_mir/legend_assets.png"):
                break

            if advanced_page and advanced_page[1] == "teaching_story" and event_handling.choices_visible(auto):
                # A new set of choices starts another independent check.
                break
            if event_chance == 0:
                if key_word_position := auto.find_language_text("判定", "check"):
                    auto.mouse_action_with_pos(key_word_position, offset=False)
                    event_chance += 5
            if 5 <= event_chance < 10:
                auto.click_element("event/select_first_option_assets.png")
                event_chance -= 1
            elif 5 > event_chance > 0:
                if coordinates := auto.find_element(
                    "event/select_first_option_assets.png", find_type="image_with_multiple_targets", threshold=0.75
                ):
                    for coordinate in coordinates:
                        auto.mouse_click(coordinate[0], coordinate[1])
                    retry()
                event_chance -= 1
            if event_chance < 0:
                finishes_bbox = ImageUtils.get_bbox(ImageUtils.load_image("event/continue_assets.png"))
                if auto.find_text_element(
                    [
                        "continue",
                        "proceed",
                        "commence",
                        "choices",
                        "confirm",
                        "行判",
                        "始战",
                        "继续",
                    ],
                    finishes_bbox,
                ):
                    auto.mouse_click(
                        (finishes_bbox[0] + finishes_bbox[2]) // 2,
                        (finishes_bbox[1] + finishes_bbox[3]) // 2,
                    )
                    break
                elif coordinates := auto.find_element(
                    "event/select_first_option_assets.png", find_type="image_with_multiple_targets", threshold=0.75
                ):
                    for coordinate in coordinates:
                        auto.mouse_click(coordinate[0], coordinate[1])
                    retry()

            # 针对不同事件进行处理，优先选???与直接获取的，再选需要判定的，再选后续事件的，最后第一个事项
            if unknown_pos := auto.find_element("event/unknown_event.png"):
                if self.defense_for_solo:
                    # 小指良单通模式：不选“？？？”选项，规避诅咒饰品
                    event_handling.click_option_avoiding_unknown()
                else:
                    auto.mouse_click(unknown_pos[0], unknown_pos[1])
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                event_chance -= 1
                continue
            if positions_list := auto.find_element(
                "event/select_to_gain_ego.png",
                find_type="image_with_multiple_targets",
                threshold=0.75,
            ):
                positions_list = sorted(positions_list, key=lambda x: (x[1], x[0]))
                auto.mouse_click(positions_list[0][0], positions_list[0][1])
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                event_chance -= 1
                continue
            if auto.click_element("event/advantage_check.png"):
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                event_chance -= 1
                continue
            if auto.click_element("event/gain_a_ego_depending_on_result.png"):
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                event_chance -= 1
                continue

            # 如果需要罪人判定或选项界面（兼容 choices 模板未命中但存在选项框且 SKIP 灰暗不可点）
            has_first_option = bool(auto.find_element("event/select_first_option_assets.png"))
            has_choices_header = bool(auto.find_element("event/choices_assets.png"))
            skip_pos = auto.find_element("event/skip_assets.png")
            skip_is_active = bool(skip_pos) and self._is_event_skip_button_active(auto.screenshot, skip_pos, scale)
            if has_first_option and (has_choices_header or (skip_pos is not None and not skip_is_active)):
                option_positions = auto.find_element(
                    "event/select_first_option_assets.png",
                    find_type="image_with_multiple_targets",
                )
                if not (
                    isinstance(option_positions, list)
                    and len(option_positions) >= 2
                    and self._try_expert_event_choice(option_positions)
                ):
                    auto.click_element("event/select_first_option_assets.png")
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                event_chance -= 1
                continue
            if auto.find_element(
                "event/perform_the_check_feature_assets.png",
                threshold=0.75,
            ) and event_handling.decision_event_handling():
                if not check_selected:
                    # The result has its own animation. A repeated attempt to
                    # select the same portrait must not reset the limit again.
                    check_selected = True
                    loop_count, intro_at, extended_intro = 30, None, False
                    auto.model = "clam"
                # 输入后立即刷新画面，避免继续在已失效的判定帧上匹配其它按钮。
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                continue
            if auto.click_element("event/continue_assets.png"):
                if (result_advanced and advanced_page and advanced_page[:2] == event_handling.TEACHING_QUESTION
                        and not teaching_story):
                    # The click only enables looking for a new narration. It
                    # does not prove that the result or the event has closed.
                    teaching_story = True
                    prior_question = None
                    loop_count = 30
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                continue
            if auto.click_element("event/proceed_assets.png"):
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                continue
            if auto.click_element("event/commence_assets.png"):
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                continue
            if auto.click_element("event/commence_battle_assets.png"):
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                continue

            if auto.click_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png"):
                consecutive_skip_clicks = 0
                if self.progress_heartbeat is not None:
                    self.progress_heartbeat.touch("event", floor=self.floor)
                continue

            if skip_pos and skip_is_active and consecutive_skip_clicks < 6:
                auto.click_element("event/skip_assets.png", times=6)
                consecutive_skip_clicks += 1
                continue

            loop_count -= 1
            idle_panel = skip_pos and not skip_is_active and not has_first_option and not has_choices_header
            # Keep just the final pair from one uninterrupted idle period. An
            # input above consumes an iteration without decrementing loop_count.
            if (not idle_panel or loop_count == 6
                    or (intro_samples and iteration - intro_samples[0][0] != 6 - loop_count)):
                intro_samples.clear()
            if idle_panel and loop_count in (6, 5) and hasattr(auto.screenshot, "save"):
                intro_samples.append((iteration, auto.screenshot))
            # Any intervening action consumes an iteration without spending an idle tick.
            if (idle_panel and not check_selected and advanced_page is None and event_chance == 15
                    and needle_award.ready((receipt_frame := auto.screenshot), self.floor, iteration, 30 - loop_count, time.monotonic(),
                                           event_handling.completed_roll, event_handling.needle_award_advanced)
                    and not event_handling.pending_sinner_check(auto) and not event_handling.check_continue_visible(auto)
                    and auto.find_element("event/skip_assets.png", threshold=.81, model="clam")
                    and auto.screenshot is receipt_frame):
                intro_samples.clear()
                auto.mouse_click_blank(coordinate=(round(35 * scale), round(315 * scale)), times=1)
                log.info("核实针线饰品已获得，推进一次并重新识别")
                continue
            # Require two matching scores and the movement cue for this page.
            if check_selected and not result_advanced and loop_count in (23, 22, 21, 6, 5, 4) and idle_panel:
                teaching = bool(advanced_page and advanced_page[:2] == event_handling.TEACHING_QUESTION)
                result = (event_handling.completed_roll(auto.screenshot, teaching=True) if teaching
                          else event_handling.completed_roll(auto.screenshot))
                if (result and last_result and last_result[0] == iteration - 1
                        and event_handling.roll_advanced(last_result[1], result, teaching=teaching)
                        and not event_handling.pending_sinner_check(auto)
                        and auto.find_element("event/skip_assets.png", threshold=.81, model="clam")):
                    result_advanced = True
                    if (not teaching and result[0] in ("11", "14", "16", "22") and type(result[2]) is int
                            and int(result[1]) >= int(result[0])):
                        story_roll, story_before, story_iteration = result, auto.screenshot, iteration
                        roll_source = iteration, result, story_before
                    intro_samples.clear()
                    auto.mouse_click_blank(coordinate=(round(35 * scale), round(315 * scale)), times=1)
                    log.info("已复核判定结果和画面变化，推进结果页后重新识别")
                    continue
                last_result = (iteration, result) if result else None
            # The result can first be accepted with only four iterations left.
            # Require uninterrupted idle frames, a new story and the same successful roll.
            if story_roll and (not idle_panel or story_iteration != iteration - 1):
                story_roll = story_before = None
            if story_roll:
                story_iteration = iteration
            if story_roll and (loop_count in (19, 18, 12, 11, 6, 5, 4, 3, 2)
                               or (extended_intro and loop_count in (14, 13))):
                current = event_handling.completed_roll(auto.screenshot)
                if (current and current[:2] == story_roll[:2] and type(current[2]) is int
                        and current[2] > story_roll[2] and not current[3]
                        and event_handling.new_roll_story(story_before, auto.screenshot, current[0])):
                    if (story_probe and story_probe[0] == iteration - 1 and 0 < current[2] - story_probe[1] <= 300
                            and not event_handling.pending_sinner_check(auto)
                            and not event_handling.check_continue_visible(auto)
                            and auto.find_element("event/skip_assets.png", threshold=.81, model="clam")):
                        if current[:2] == ("14", "16"):
                            self._pending_needle_award = (self.floor, current[2], time.monotonic())
                        story_roll = story_before = None
                        intro_samples.clear()
                        auto.mouse_click_blank(coordinate=(round(35 * scale), round(315 * scale)), times=1)
                        log.info("已核实判定后的新叙述，推进一次并重新识别")
                        continue
                    story_probe = (iteration, current[2])
            # The REC timer can run indefinitely on the question. The old
            # recovery's blank click revealed the portraits, then Escape
            # immediately covered them. Only a new narration after a choice
            # can use a second advance. An input alone never proves a page turn.
            followup = (advanced_page is not None and advanced_page[1] == "narration"
                        and event_chance < advanced_page[3])
            # The needle text is followed by a separate question, before
            # the portraits. Neither the question nor a click selects anyone.
            needle = (advanced_page is not None and advanced_page[1] == "narration"
                      and advanced_page[0] == "".join(event_handling.NEEDLE_LINES))
            # A separate rose or knight question may follow the story, but never
            # bridge an intervening action, overlay or lost page.
            if followup_iteration is not None:
                followup_iteration = iteration if idle_panel and followup_iteration == iteration - 1 else None
            expected_check = event_handling.NEEDLE_QUESTION if needle else None
            if followup_iteration is not None:
                expected_check = (event_handling.KNIGHT_QUESTION if advanced_page[0] == event_handling.KNIGHT_STORY
                                  else event_handling.ROSE_QUESTION)
            early_probe = intro_hint is not None and (advanced_page is None or followup) and loop_count in (14, 13)
            # Snow can obscure one timestamp. Use up to two subsequent
            # ordinary frames, without extra waits or carrying a read across an input.
            if gift_probe and (not idle_panel or gift_probe[0] != iteration - 1 or advanced_page is not None):
                gift_probe = None
            extra_gift = gift_probe is not None and loop_count in (21, 20, 4, 3)
            probe_page = page_budget and (advanced_page is None or followup) and (
                early_probe or extra_gift or loop_count in (23, 22, 6, 5))
            probe_story = teaching_story and page_budget and loop_count in (23, 22, 21, 6, 5, 4)
            if ((probe_story or (not check_selected and (probe_page or (expected_check and loop_count in (18, 17, 3, 2)))))
                    and idle_panel):
                question = (event_handling.teaching_story(auto.screenshot) if probe_story
                            else event_handling.check_question(auto.screenshot))
                if gift_probe and question and question[:2] != gift_probe[1]:
                    gift_probe = question = None
                elif gift_probe:
                    gift_probe = (iteration, gift_probe[1]) if loop_count not in (20, 3) else None
                elif (question and loop_count in (23, 22, 6, 5) and advanced_page is None
                      and question[0] == event_handling.GIFT_QUESTION and question[1] in ("怠情/暴食有利", "怠惰/暴食有利")):
                    gift_probe = (iteration, question[:2])
                # The hint never counts as one of the two fresh readings.
                if early_probe and question and not event_handling.question_advanced(intro_hint, question):
                    question = None
                if expected_check and question:
                    if question[:2] != expected_check or question[2] <= advanced_page[2]:
                        question = None
                elif followup and question and (question[1] != "narration" or question[0] == advanced_page[0]
                                                or question[2] <= advanced_page[2]):
                    question = None
                if (question and prior_question and prior_question[0] == iteration - 1
                        and event_handling.question_advanced(prior_question[1], question)
                        and not event_handling.pending_sinner_check(auto)
                        and auto.find_element("event/skip_assets.png", threshold=.81, model="clam")):
                    advanced_page = (*question, event_chance)
                    intro_samples.clear()
                    page_budget = 0 if expected_check else page_budget - 1
                    followup_iteration = (iteration if question[1] == "narration" and page_budget
                                          and (event_handling.rose_narration(question[0])
                                               or question[0] == event_handling.KNIGHT_STORY) else None)
                    prior_question = None
                    auto.mouse_click_blank(coordinate=(round(35 * scale), round(315 * scale)), times=1)
                    log.info("已核实连续两帧，点一次空白推进当前页并重新识别")
                    continue
                prior_question = (iteration, question) if question else None
            # Park only once while consecutive frames offer no action. After
            # an input the next idle frame can clear a new hover tooltip.
            if loop_count < 20:
                if last_idle != iteration - 1 and loop_count >= 0:
                    auto.mouse_to_blank(move_back=False)
                last_idle = iteration
            # Two observations near the deadline distinguish a slow intro from a
            # frozen check. Do not spend an entire lobby recovery cycling Escape.
            if not extended_intro and loop_count in (2, -1) and skip_pos and not skip_is_active and not has_first_option:
                if check_selected:
                    clock = (event_handling.intro_clock(auto.screenshot, result=True)
                             if event_handling.check_result_visible(auto) else None)
                else:
                    clock = event_handling.intro_clock(auto.screenshot)
                if loop_count == 2:
                    intro_at = clock
                elif intro_at is not None and clock is not None and clock > intro_at:
                    extended_intro = True
                    loop_count = 15
                    auto.model = "clam"
                    log.info("事件计时仍在前进，等待判定面板出现")
                    # Only the exact new needle page can shorten a follow-up wait.
                    if story_roll:
                        self._wait_for_event_transition(clock, scale, result=True, allow_hint=False,
                                                        story=(story_before, story_roll[0], last_result[1]))
                    elif followup and page_budget and not check_selected and dance_story(advanced_page[0]):
                        intro_hint = self._wait_for_event_transition(clock, scale, result=False, needle_after=advanced_page[2])
                    else:
                        intro_hint = self._wait_for_event_transition(
                            clock, scale, result=check_selected,
                            allow_hint=not check_selected and advanced_page is None and page_budget > 0)
                    continue
            if loop_count % 3 == 0:
                log.debug(f"事件处理识别次数剩余{loop_count}次")
            if loop_count < 0:
                # The check can arrive on the first frame after the deadline.
                # Hand it back for normal dispatch without starting lobby recovery.
                if skip_pos and not skip_is_active and not has_first_option:
                    auto.model = "clam"
                    if retry() is False:
                        return False
                    if self._late_event_transition(scale):
                        log.info("事件等待结束时画面已切换，交回镜牢主循环")
                        break
                if check_selected:
                    phase = "after_result" if result_advanced else "result"
                else:
                    phase = "after_page" if advanced_page is not None else "intro"
                self._record_intro_timeout(intro_samples, extended_intro, phase, roll_source=roll_source,
                                           continuous=story_roll is not None)
                log.error("无法解决事件,尝试回到初始界面")
                back_init_menu()
                break
            if loop_count < 20:
                auto.model = "aggressive" if loop_count < 10 else "normal"

        # 统计事件处理时间
        event_end_time = time.time()
        event_elapsed_time = event_end_time - event_start_time
        self.event_total_time += event_elapsed_time
        self.event_times += 1

    @staticmethod
    def _extract_trial_card_fields(texts: list[str]) -> tuple[str, str, bool]:
        """从单张苦难/饰品卡的 OCR 行中准确分离饰品名与苦难正文。"""
        skip_tokens = {
            "已持有",
            "拒绝饰品",
            "Owned",
            "获得E.G.O饰品",
            "获得E.G.O",
            "E.G.O饰品",
            "DISCOUNT",
            "DISOOUNT",
            "I",
            "II",
            "III",
            "IV",
        }
        desc_hints = (
            "。",
            "，",
            "（",
            "(",
            "%",
            "回合",
            "关卡",
            "遭遇战奖励卡",
            "商店",
            "友方",
            "敌方",
            "技能",
            "使用",
            "施加",
            "触发",
            "战斗开始",
            "攻击力",
            "使带有",
            "使目标",
            "使其",
            "造成",
            "恢复",
            "固定伤害",
            "经费",
            "通过阶层",
            "通过技能",
            "若该",
            "均带有",
            "生效",
            "拼点",
            "单位",
            "）",
            ")",
            "层",
        )
        gift_name = ""
        trial_start_idx: int | None = None
        for idx, line in enumerate(texts):
            if trial_start_idx is None and any(tok in line for tok in ("追加的苦难", "Additional", "Mounting")):
                trial_start_idx = idx
                continue
            if trial_start_idx is None and line not in skip_tokens and not line.isdigit():
                is_desc = len(line) > 14 or any(hint in line for hint in desc_hints)
                if not gift_name and not is_desc:
                    gift_name = line

        if trial_start_idx is not None:
            return gift_name, "\n".join(texts[trial_start_idx:]), True
        return gift_name, "", False

    @staticmethod
    def _gift_card_bbox(button, scale: float):
        # Pure gifts and trials have the same title band but different
        # anchor heights (720 vs 591 at 1440p). Keep the footer outside
        # pure cards, and preserve the entire modifier block on trials.
        x, y = button
        pure = abs(y - 720 * scale) <= 24 * scale
        return (
            max(0.0, x - 50 * scale),
            max(0.0, y - (430 if pure else 300) * scale),
            min(cfg.set_win_size * 16 / 9, x + 450 * scale),
            min(float(cfg.set_win_size), y + (365 if pure else 820) * scale),
        )

    def _try_expert_trial_pick(self, acquire_card, my_scale: float) -> tuple[bool, bool]:
        """当启用 Rust 专家决策引擎时，评估各饰品与苦难词条的净收益并闭环择优选择。"""
        advisor = getattr(self, "expert_advisor", None)
        if advisor is None or not advisor.is_enabled:
            return False, True

        acquire_card = self._dedup_gift_cards(acquire_card, my_scale)
        cards = []
        for button in acquire_card:
            bbox = self._gift_card_bbox(button, my_scale)
            if cfg.not_skip_whitegossypium:
                raw_lines = auto.find_text_element("", my_crop=bbox, only_text=True)
            else:
                raw_lines = []
                ocr_white = auto.find_language_text("白棉花", ["white", "gossypium"], bbox, lines_out=raw_lines)
                if isinstance(ocr_white, list) and len(ocr_white) >= 1:
                    continue
            texts = [str(t).strip() for t in raw_lines if str(t).strip()] if isinstance(raw_lines, list) else []
            gift_name, trial_section, has_trial = self._extract_trial_card_fields(texts)
            cards.append(
                {
                    "button": button,
                    "gift_name": gift_name,
                    "trial_text": "\n".join(texts),
                    "has_trial": has_trial,
                    "gift_tier": 2,
                }
            )
        if not cards:
            return False, True

        img = ImageUtils.load_image("mirror/road_in_mir/ego_gift_get_bbox.png")
        select_bbox = ImageUtils.get_bbox(img) if img is not None else None
        if select_bbox:
            select_bbox = (
                max(select_bbox[0] - 100, 0),
                max(select_bbox[1] - 100, 0),
                min(select_bbox[2] + 100, cfg.set_win_size * 16 / 9),
                min(select_bbox[3] + 100, cfg.set_win_size),
            )

        def _read_gift_ratio() -> tuple[int, int] | None:
            if not select_bbox:
                return None
            try:
                raw_lines = auto.find_text_element("", my_crop=select_bbox, only_text=True)
                lines = [str(t).strip() for t in raw_lines if str(t).strip()] if isinstance(raw_lines, list) else []
                from module.expert.screen_state import parse_selection_ratio

                parsed = parse_selection_ratio(lines)
                if parsed is not None:
                    return parsed
                ratio_text = " ".join(lines)
                m_full = re.search(r"(\d+)\s*/\s*(\d+)", ratio_text)
                if m_full:
                    return int(m_full.group(1)), int(m_full.group(2))
                m_slash = re.search(r"/\s*(\d+)", ratio_text)
                if m_slash:
                    return 0, int(m_slash.group(1))
                # Slash forms were already checked above. Accept the OCR
                # shorthand only as a standalone counter, not part of a price.
                if any(re.fullmatch(r"(?:选择|择|select)?02", line.replace(" ", ""), re.I) for line in lines):
                    return 0, 2
            except Exception:
                pass
            return None

        ratio_init = _read_gift_ratio()
        cur_selected, req_count = ratio_init if ratio_init is not None else (0, 1)

        # An earlier attempt may already have filled the selection. Do not
        # compute a new recommendation and then credit it to that earlier input.
        already_full = 0 < cur_selected == req_count <= len(acquire_card)
        req_count = min(req_count, len(cards))
        first_page = auto.screenshot
        ordered = [] if already_full else advisor.choose_trial_gift_order(
            floor=self.floor or 1,
            cards=cards,
            pick_count=req_count,
            screenshot=auto.screenshot,
        )
        if not ordered and not already_full:
            return False, True

        picked_indices: list[int] = []
        self._last_gift_pick_exited = False
        uncounted_single = None
        last_count = ratio_init
        for idx in ordered:
            if cur_selected >= req_count:
                break
            card = cards[idx]
            auto.mouse_click(card["button"][0], card["button"][1])
            auto.sleep(cfg.mouse_action_interval)
            if auto.take_screenshot() is None:
                return True, False
            new_ratio = _read_gift_ratio()
            if new_ratio is not None:
                new_cur, _ = new_ratio
                if new_cur < cur_selected:
                    # 该卡片先前已被选中，点击导致反选 (1/2 -> 0/2)！立即补点恢复
                    auto.mouse_click(card["button"][0], card["button"][1])
                    auto.sleep(cfg.mouse_action_interval)
                    if auto.take_screenshot() is None:
                        return True, False
                    # 恢复后 cur_selected 保持不变，继续考察下一张卡
                    continue
                if (ratio_init is not None and last_count == (cur_selected, ratio_init[1])
                        and new_ratio == (cur_selected + 1, ratio_init[1]) and new_cur <= ratio_init[1]):
                    picked_indices.append(idx)
                cur_selected = new_cur
            else:
                cur_selected += 1
            if ratio_init is None and req_count == 1 and new_ratio in (None, (1, 1)):
                uncounted_single = idx
            last_count = new_ratio

        selected_page = auto.screenshot
        clicked_confirm = auto.click_element("mirror/road_in_mir/acquire_ego_gift_select_assets.png", model="normal")
        if not clicked_confirm and select_bbox:
            clicked_confirm = bool(auto.click_element(["选择", "Select"], find_type="text", my_crop=select_bbox))

        auto.sleep(1.5)
        if auto.take_screenshot() is None:
            return True, False
        page_exited = False
        receipt = auto.click_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png")
        if receipt:
            page_exited = True
        elif not auto.find_element("mirror/road_in_mir/acquire_ego_gift_card.png", threshold=0.68):
            page_exited = True

        self._last_gift_pick_exited = page_exited

        if clicked_confirm and page_exited:
            # With no counter at all, one attempted choice needs the separate
            # reward acknowledgement. A vanished card alone does not qualify.
            if uncounted_single is not None and receipt:
                picked_indices.append(uncounted_single)
            elif ratio_init is None or last_count != (ratio_init[1], ratio_init[1]):
                return True, page_exited
            for idx in picked_indices:
                card = cards[idx]
                advisor.record_picked_trial(
                    card["gift_name"],
                    card["trial_text"],
                    floor=self.floor or 1,
                    has_trial=bool(card.get("has_trial", False)),
                )

            # Other cards can show belongings missed in events. Check their
            # labels on the old selection frame only after a complete exit.
            if (ratio_init == (0, req_count) and len(picked_indices) == req_count
                    and len(cards) == len(acquire_card) and getattr(advisor, "hard_mode", None) is True
                    and getattr(advisor, "hollow_farm", None) is False
                    and (advisor.archetype, advisor.secondary_archetype) in (("charge", "tremor"), ("bleed", "charge"))):
                from tasks.mirror.gift_badges import observed_badges

                for name in observed_badges(
                        cards, picked_indices, advisor.owned_gifts, first_page, selected_page, ocr.run):
                    advisor.record_acquired_gift(name, source="owned_badge")
                    log.info(f"离开选卡页后核实原有饰品：{name}")

        return True, page_exited

    def _try_expert_event_choice(self, option_positions, my_scale: float | None = None) -> bool:
        """当启用 Rust 专家决策引擎时，结合楼层与单通状态评估事件选项。"""
        advisor = getattr(self, "expert_advisor", None)
        if advisor is None or not advisor.is_enabled:
            return False

        scale = cfg.set_win_size / 1440 if my_scale is None else my_scale
        sorted_opts = sorted(option_positions, key=lambda pos: pos[1])
        parsed_options = []
        for idx, pos in enumerate(sorted_opts):
            bbox = (
                max(0, pos[0] - 500 * scale),
                max(0, pos[1] - 45 * scale),
                min(cfg.set_win_size * 16 / 9, pos[0] + 150 * scale),
                min(cfg.set_win_size, pos[1] + 45 * scale),
            )
            raw_lines = auto.find_text_element("", my_crop=bbox, only_text=True)
            text = " ".join(str(line).strip() for line in raw_lines if str(line).strip()) if isinstance(raw_lines, list) else ""
            if text:
                parsed_options.append(
                    {
                        "index": idx,
                        "text": text,
                        "is_unknown": ("???" in text or "未知" in text),
                    }
                )

        if len(parsed_options) < 2:
            return False

        rec_idx = advisor.choose_event_option(
            floor=self.floor or 1,
            options=parsed_options,
            solo_mode=bool(getattr(self, "defense_for_solo", False)),
            screenshot=auto.screenshot,
        )
        if rec_idx is None or not (0 <= rec_idx < len(sorted_opts)):
            return False

        target_pos = sorted_opts[rec_idx]
        auto.mouse_click(target_pos[0], target_pos[1])
        return True

    def acquire_ego_gift(self, type: int = 1):
        my_scale = cfg.set_win_size / 1440
        auto.model = "clam"
        auto.mouse_to_blank()
        if type == 2:
            pos = auto.find_element("mirror/road_in_mir/acquire_ego_gift_refuse_assets.png")
            auto.mouse_click(pos[0] - 500 * my_scale, pos[1] - 500 * my_scale)
            auto.sleep(cfg.mouse_action_interval)
            auto.mouse_click(pos[0], pos[1] - 500 * my_scale)
            auto.sleep(cfg.mouse_action_interval)
            auto.click_element("mirror/road_in_mir/acquire_ego_gift_select_assets.png", model="normal")
            auto.sleep(2)
            if retry() is False:
                return False
            return
        loop_count = 60
        error_count = 0
        while loop_count > 0:
            loop_count -= 1
            if auto.take_screenshot() is None:
                continue

            if auto.click_element("mirror/road_in_mir/ego_gift_get_confirm_assets.png"):
                break
            try:
                acquire_card = auto.find_element(
                    "mirror/road_in_mir/acquire_ego_gift_card.png",
                    find_type="image_with_multiple_targets",
                    threshold=0.72,
                )
                if not acquire_card:
                    acquire_card = auto.find_element(
                        "mirror/road_in_mir/acquire_ego_gift_card.png",
                        find_type="image_with_multiple_targets",
                        threshold=0.65,
                    )
                if acquire_card:
                    acquire_card = self._dedup_gift_cards(acquire_card, my_scale)
                if acquire_card and len(acquire_card) >= 2:
                    handled, retry_ok = self._try_expert_trial_pick(acquire_card, my_scale)
                    if handled:
                        return False if not retry_ok else None
                my_list = []
                if len(acquire_card) == 2:
                    gift_candidates = []
                    for button in acquire_card:
                        bbox = (
                            button[0] - 50 * my_scale,
                            button[1] - 300 * my_scale,
                            button[0] + 450 * my_scale,
                            button[1] + 350 * my_scale,
                        )
                        if not cfg.not_skip_whitegossypium:
                            ocr_result = auto.find_language_text("白棉花", ["white", "gossypium"], bbox)
                            if isinstance(ocr_result, list):
                                if len(ocr_result) >= 2:
                                    continue
                        is_owned = bool(auto.find_language_text("已持有", "Owned", bbox))
                        gift_candidates.append((is_owned, button))

                    if gift_candidates:
                        gift_candidates.sort(key=lambda gift: gift[0])
                        button = gift_candidates[0][1]
                        auto.mouse_click(button[0], button[1])
                        auto.click_element(
                            "mirror/road_in_mir/acquire_ego_gift_select_assets.png",
                            model="normal",
                        )
                        auto.sleep(2)
                        if retry() is False:
                            return False
                        return
                elif len(acquire_card) == 1:
                    for button in acquire_card:
                        bbox = (
                            button[0] - 50 * my_scale,
                            button[1] - 300 * my_scale,
                            button[0] + 450 * my_scale,
                            button[1] + 350 * my_scale,
                        )
                        if not cfg.not_skip_whitegossypium:
                            ocr_result = auto.find_language_text("白棉花", ["white", "gossypium"], bbox)
                            if isinstance(ocr_result, list):
                                if len(ocr_result) >= 2:
                                    auto.sleep(1)
                                    auto.click_element(
                                        "mirror/road_in_mir/refuse_gift_assets.png",
                                        take_screenshot=True,
                                    )
                                    auto.sleep(1)
                                    auto.click_element(
                                        "mirror/road_in_mir/refuse_gift_confirm_assets.png",
                                        take_screenshot=True,
                                    )
                                    auto.sleep(2)
                                    if retry() is False:
                                        return False
                                    return
                        auto.mouse_click(button[0], button[1])
                        auto.sleep(1)
                        auto.click_element(
                            "mirror/road_in_mir/acquire_ego_gift_select_assets.png",
                            model="normal",
                        )
                        auto.sleep(2)
                        if retry() is False:
                            return False
                        return
                else:
                    system_nums = 0
                    secondary = self._secondary_reward_system()
                    for button in acquire_card:
                        bbox = (
                            button[0] - 50 * my_scale,
                            button[1] - 300 * my_scale,
                            button[0] + 450 * my_scale,
                            button[1] + 350 * my_scale,
                        )
                        if not cfg.not_skip_whitegossypium:
                            ocr_result = auto.find_language_text("白棉花", ["white", "gossypium"], bbox)
                            if ocr_result:
                                continue
                        is_owned = bool(auto.find_language_text("已持有", "Owned", bbox))
                        gift_candidate = (is_owned, button)
                        if auto.find_element(
                            f"mirror/road_in_mir/acquire_ego_gift/{self.system}.png",
                            my_crop=bbox,
                            threshold=0.85,
                        ):
                            my_list.insert(0, gift_candidate)
                            system_nums += 1
                        else:
                            if secondary:
                                if auto.find_element(
                                    f"mirror/road_in_mir/acquire_ego_gift/{secondary}.png",
                                    my_crop=bbox,
                                    threshold=0.85,
                                ):
                                    my_list.insert(system_nums, gift_candidate)
                                    continue
                            my_list.append(gift_candidate)
                    my_list.sort(key=lambda gift: gift[0])
                    owned_gifts = sum(gift[0] for gift in my_list)
                    my_list = [gift[1] for gift in my_list]
                    if owned_gifts:
                        log.debug(f"检测到{owned_gifts}个已持有EGO饰品，已降低选择优先级")
                select_bbox = ImageUtils.get_bbox(ImageUtils.load_image("mirror/road_in_mir/ego_gift_get_bbox.png"))
                if select_bbox:
                    select_bbox = (
                        max(select_bbox[0] - 100, 0),  # 确保左上角 x 坐标不小于 0
                        max(select_bbox[1] - 100, 0),  # 确保左上角 y 坐标不小于 0
                        min(select_bbox[2] + 100, cfg.set_win_size * 16 / 9),  # 确保右下角 x 坐标不大于 图片宽
                        min(select_bbox[3] + 100, cfg.set_win_size),  # 确保右下角 y 坐标不大于 图片高
                    )
                if auto.find_text_element(["0/2", "02", "2/2", "22", "/2"], my_crop=select_bbox):
                    for gift in my_list[:2]:
                        auto.mouse_click(gift[0], gift[1])
                        auto.sleep(cfg.mouse_action_interval)
                    auto.click_element(
                        "mirror/road_in_mir/acquire_ego_gift_select_assets.png",
                        model="normal",
                    )
                    auto.sleep(2)
                    if retry() is False:
                        return False
                    return
                elif auto.find_text_element(["0/1", "01", "1/1", "11", "1/2", "12", "/1"], my_crop=select_bbox):
                    for gift in my_list[:1]:
                        auto.mouse_click(gift[0], gift[1])
                        auto.sleep(cfg.mouse_action_interval)
                    auto.click_element(
                        "mirror/road_in_mir/acquire_ego_gift_select_assets.png",
                        model="normal",
                    )
                    auto.sleep(2)
                    if retry() is False:
                        return False
                    return
                else:
                    for gift in my_list:
                        auto.mouse_click(gift[0], gift[1])
                        auto.sleep(cfg.mouse_action_interval)
                    auto.click_element(
                        "mirror/road_in_mir/acquire_ego_gift_select_assets.png",
                        model="normal",
                    )
                    auto.sleep(2)
                    if retry() is False:
                        return False
                    return

            except Exception as e:
                error_count += 1
                log.error(e)
                if error_count >= 20:
                    log.error("获取EGO饰品连续异常过多，提前退出循环")
                    break
                continue

    @staticmethod
    def _read_pass_offer() -> int | None:
        """Read the quoted pass experience, independently of the later payment and receipt."""
        shot = auto.take_screenshot()
        if shot is None:
            return None
        frame = np.asarray(shot)

        def read(box):
            try:
                tokens = ocr.run(ImageUtils.crop(frame, box)).txts
                if tokens is None:
                    return None
                text = "".join(str(t).strip() for t in tokens)
                # OCR often joins the orange icon to the multiplier (Ox30).
                match = re.fullmatch(r"[oO0]?[xX×]([1-9][0-9]{0,3})", text)
                return int(match[1]) if match else None
            except (AttributeError, ValueError, TypeError, RuntimeError, IndexError):
                return None

        # Matching the icon does not refresh the screen. Retry only with a
        # different crop, never run the same OCR five times on a frozen image.
        fixed = ImageUtils.get_bbox(ImageUtils.load_image("mirror/claim_reward/coins_bbox.png"))
        amount = read(fixed)
        if amount is not None:
            return amount
        pos = auto.find_element("mirror/claim_reward/coins.png", take_screenshot=False)
        if not pos:
            return None
        x, y = pos
        scale = cfg.set_win_size / 1440
        fallback = tuple(round(v) for v in (x, y - 40 * scale, x + 100 * scale, y + 40 * scale))
        return read(fallback) if fallback != tuple(fixed) else None

    def _remember_pass_offer(self):
        if getattr(self, "_receipt_submitted", False):
            return
        amount = self._read_pass_offer()
        if amount is not None:
            self.pass_coins = amount
            log.info(f"镜牢奖励页显示通行证经验 {amount}")
        else:
            log.warning("本次奖励页未读到通行证经验")

    def _claim_with_modules(self, **kwargs):
        if getattr(self, "_receipt_submitted", False):
            return False
        clicked = auto.click_element("mirror/claim_reward/use_enkephalin_assets.png", **kwargs)
        if clicked and getattr(self, "observe_offer", None):
            self.observe_offer(auto.screenshot)
        return clicked

    @staticmethod
    def _is_pass_levelup_dialog(shot) -> bool:
        """Confirm a post-receipt overlay is strictly the Pass level-up confirmation."""
        size = getattr(shot, "size", None)
        if shot is None or not isinstance(size, tuple) or len(size) != 2:
            return False
        width, height = size
        if height < 720 or abs(width / height - 16 / 9) > 0.02:
            return False
        res = ocr.run(np.asarray(shot.convert("RGB")))
        boxes = getattr(res, "boxes", None)
        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)
        if boxes is None or txts is None or scores is None:
            return False
        has_title = False
        has_body = False
        has_confirm = False
        danger = ("获得奖励", "探索结束奖励", "放弃", "取消", "是否", "购买")
        for box, raw_text, raw_score in zip(boxes, txts, scores):
            score = float(raw_score or 0)
            text = str(raw_text or "").replace(" ", "")
            if score >= 0.60 and any(word in text for word in danger):
                return False
            if score < 0.85 or not len(box):
                continue
            x = (sum(pt[0] for pt in box) / len(box)) * 2560 / width
            y = (sum(pt[1] for pt in box) / len(box)) * 1440 / height
            if text == "通行证等级提升" and 1100 <= x <= 1460 and 450 <= y <= 555:
                has_title = True
            elif text in ("通行证等级", "通行证经验") and 780 <= x <= 1450 and 580 <= y <= 730:
                has_body = True
            elif text == "确认" and 1200 <= x <= 1420 and 890 <= y <= 995:
                has_confirm = True
        return has_title and has_body and has_confirm

    def _dismiss_reward_receipt(self):
        asset = "mirror/claim_reward/rewards_acquired_assets.png"
        observe = getattr(self, "observe_receipt", None)
        if not observe:
            return auto.click_element(asset)

        # The checkmark on the shifted receipt is 33px right of the template.
        # Its background claim button stays visible and must not be clicked.
        match = dict(model="normal", threshold=0.90)
        pos = auto.find_element(asset, **match)
        if not pos:
            match = dict(model="clam", threshold=0.80)
            pos = auto.find_element(asset, **match)
            if not pos:
                return False
        if getattr(self, "_receipt_submitted", False):
            if not getattr(self, "_pass_levelup_dismissed", False):
                fresh = auto.find_element(asset, take_screenshot=True, **match)
                if (
                    fresh
                    and max(abs(int(a) - int(b)) for a, b in zip(pos, fresh)) <= 5
                    and self._is_pass_levelup_dialog(auto.screenshot)
                ):
                    self._pass_levelup_dismissed = True
                    log.info("识别到通行证等级提升弹窗，确认关闭")
                    return auto.mouse_action_with_pos(fresh, offset=False)
            raise cannotOperateGameError("奖励确认后回执仍在，停止重复提交")
        first = getattr(auto, "screenshot", None)
        fresh = auto.find_element(asset, take_screenshot=True, **match)
        if not fresh or max(abs(int(a) - int(b)) for a, b in zip(pos, fresh)) > 5:
            review = getattr(self, "review_moved_award", None)
            fresh = review(first) if callable(review) else None
            if not fresh:
                raise cannotOperateGameError("奖励确认位置发生变化，保留当前画面")
        if not observe(auto.screenshot):
            raise cannotOperateGameError("无法核实奖励回执，保留当前画面")
        self._receipt_submitted = True
        return auto.mouse_action_with_pos(fresh, offset=False)

    def _apply_weekly_bonus_preferences(self, *, sleep_before_single: bool = False) -> None:
        if cfg.no_weekly_bonuses:
            bonuses = auto.find_element(
                "mirror/claim_reward/weekly_bonuses.png",
                find_type="image_with_multiple_targets",
                take_screenshot=True,
            )
            for position in reversed(bonuses):
                auto.mouse_click(position[0], position[1])
        if cfg.hard_mirror_single_bonuses:
            if sleep_before_single:
                log.debug("开启了困牢单次领取奖励，如果存在多次奖励，则将单次领取")
                auto.sleep(1)
            bonuses = sorted(
                auto.find_element(
                    "mirror/claim_reward/weekly_bonuses.png",
                    find_type="image_with_multiple_targets",
                    take_screenshot=True,
                ),
                key=lambda x: x[0],
            )
            for position in reversed(bonuses[1:]):
                auto.mouse_click(position[0], position[1])

    def get_reward_in_road(self):
        main_loop_count = 20
        auto.model = "clam"
        while True:
            if auto.take_screenshot() is None:
                auto.mouse_to_blank()
                continue
            if self._dismiss_reward_receipt():
                return True
            if auto.click_element("mirror/claim_reward/claim_rewards_confirm_assets.png", threshold=0.75, model="clam"):
                continue
            if self.hard_reward_eligible and cfg.save_rewards:
                auto.click_element("mirror/claim_reward/claim_rewards_assets.png")
                auto.sleep(1)
                pos = auto.find_element("mirror/claim_reward/use_enkephalin_assets.png", take_screenshot=True)
                if pos:
                    auto.mouse_click(pos[0] - 300 * (cfg.set_win_size / 1440), pos[1])
                    auto.sleep(1)
                continue
            elif auto.click_element("mirror/claim_reward/claim_rewards_assets.png"):
                auto.sleep(1)
                self._apply_weekly_bonus_preferences()
                if auto.click_element("mirror/claim_reward/use_enkephalin_assets.png", take_screenshot=True):
                    auto.sleep(1)
                continue
            if auto.click_element("mirror/claim_reward/use_enkephalin_assets.png", threshold=0.75):
                auto.sleep(1)
                continue
            if auto.click_element("home/close_anniversary_event_assets.png"):
                continue
            retry()
            main_loop_count -= 1
            if main_loop_count % 3 == 0:
                log.debug(f"镜牢奖励识别次数剩余{main_loop_count}次")
            if main_loop_count < 10:
                auto.model = "normal"
                auto.mouse_to_blank(move_back=False)
            if main_loop_count < 5:
                auto.model = "aggressive"
            if main_loop_count < 0:
                raise cannotOperateGameError("镜牢奖励领取出错,请手动操作重试")

    @begin_and_finish_time_log(task_name="镜牢商店")
    def in_shop(self):
        if getattr(self, "expert_advisor", None) is not None:
            self.expert_advisor.progress_heartbeat = getattr(self, "progress_heartbeat", None)
        self.shop.in_shop(self.floor)
