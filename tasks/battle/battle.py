import random
import re
import time
from dataclasses import dataclass
from time import sleep
from typing import Callable, Optional

import cv2
import numpy as np

from module.automation import auto
from module.config import cfg
from module.decorator.decorator import begin_and_finish_time_log
from module.logger import log
from module.ocr import ocr
from tasks import sins
from tasks.base.retry import retry
from tasks.event import event_handling
from utils.image_utils import ImageUtils
from utils.utils import find_skill3

DEFENSE_FOR_SOLO_TURN_LIMIT = 5


@dataclass
class DefenseForSoloState:
    """一次镜牢任务内共享的连续防御回合状态。"""

    remaining_turns: int = DEFENSE_FOR_SOLO_TURN_LIMIT

    def consume_turn(self) -> None:
        if self.remaining_turns > 0:
            self.remaining_turns -= 1


class Battle:
    def __init__(self, is_tool: bool = False):
        self.first_battle = False
        self.identify_keyword_turn = True
        self.mouse_click_rate = False
        self._mirror_gear_sent = False
        self._mirror_winrate_attempted = False
        self.INIT_CHANCE = 16
        self.running = True  # 用于外部打断战斗逻辑执行
        self.defense_all_time = False
        self.fail_times = 0
        self.timed_out = False
        self.cur_turn = 1
        self.is_tool = is_tool
        self.on_turn_progress: Optional[Callable[[int, str, str], None]] = None
        """是否由小工具初始化"""

    @staticmethod
    def to_battle():
        loop_count = 15
        auto.model = "clam"
        click = False
        while True:
            # 自动截图
            if auto.take_screenshot() is None:
                sleep(0.25)
                loop_count -= 1
                if loop_count < 0:
                    msg = "超出最大尝试次数,未能进入战斗"
                    log.error(msg)
                    return False
                continue
            if click and (
                auto.find_element("battle/normal_to_battle_assets.png")
                or auto.find_element("battle/chaim_to_battle_assets.png")
            ):
                click = False
                from tasks.teams.team_formation import deal_with_spills

                deal_with_spills()
            if auto.click_element("battle/normal_to_battle_assets.png"):
                click = True
                sleep(2)
                continue
            if auto.click_element("battle/chaim_to_battle_assets.png"):
                click = True
                sleep(2)
                continue
            loop_count -= 1
            if loop_count < 10:
                auto.model = "normal"
                log.debug("识别模式切换到正常模式")
            if loop_count < 5:
                auto.model = "aggressive"
                log.debug("识别模式切换到激进模式")
            if loop_count < 0:
                msg = "超出最大尝试次数,未能进入战斗"
                log.error(msg)
                return False
            if click:
                break

    @staticmethod
    def _update_wait_time(time: float = None, fail_flag: bool = False, total_count: int = 1):
        MAX_WAITING = 3.0  # 最大等待时间
        MIN_WAITING = 0.5  # 最小等待时间
        INIT_WAITING = 1.5  # 初始等待时间
        fail_adjust = 0.5
        success_adjust = -0.2
        if time is None:
            return INIT_WAITING

        total_count = total_count if total_count > 0 else 1  # 防止除0
        adjust = fail_adjust if fail_flag else success_adjust
        new_time = time + adjust / (total_count**0.5)  # 平方根调整

        new_time = min(new_time, MAX_WAITING)  # 防止超过最大等待时间
        new_time = max(new_time, MIN_WAITING)  # 防止低于最小等待时间
        if fail_flag:
            msg = f"匹配失败，等待时间从{time:.3f}调整为{new_time:.3f}"
            log.debug(msg)

        return new_time

    @staticmethod
    def _screenshot_size() -> tuple[int, int]:
        shot = getattr(auto, "screenshot", None)
        if shot is not None:
            size = getattr(shot, "size", None)
            if isinstance(size, tuple) and len(size) == 2 and size[0] > 0 and size[1] > 0:
                return int(size[0]), int(size[1])
            shape = getattr(shot, "shape", None)
            if isinstance(shape, tuple) and len(shape) >= 2 and shape[0] > 0 and shape[1] > 0:
                return int(shape[1]), int(shape[0])
        h = max(int(getattr(cfg, "set_win_size", 1440) or 1440), 720)
        return int(round(h * 16 / 9)), h

    @classmethod
    def _winrate_roi(cls) -> tuple[int, int, int, int]:
        """右下角『胜率 / 伤害 / START 齿轮』小区域（约占全屏 11%，兼容普通与集中战下移布局）。"""
        w, h = cls._screenshot_size()
        return (int(w * 0.66), int(h * 0.64), w, h)

    @classmethod
    def _confirm_roi(cls) -> tuple[int, int, int, int]:
        """右下角结算『确认 / Confirm』小区域。"""
        w, h = cls._screenshot_size()
        return (int(w * 0.60), int(h * 0.72), w, h)

    @classmethod
    def _detect_orange_gear_center(cls) -> tuple[int, int] | None:
        """零 OCR 像素检测右下角橙色 START 齿轮中心（仅彩色截图生效，耗时 <0.5ms）。"""
        shot = getattr(auto, "screenshot", None)
        if shot is None:
            return None
        try:
            arr = np.asarray(shot)
        except Exception:
            return None
        if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
            return None
        h, w = arr.shape[:2]
        scale = h / 1440.0
        x1 = max(0, min(w - 1, int(round(1750 * scale))))
        x2 = max(x1 + 1, min(w, int(round(2080 * scale))))
        y1 = max(0, min(h - 1, int(round(1050 * scale))))
        y2 = max(y1 + 1, min(h, int(round(1400 * scale))))
        patch = arr[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        # PIL Screenshot 为 RGB，兼容 RGBA
        rc = patch[:, :, 0].astype(np.int16)
        gc = patch[:, :, 1].astype(np.int16)
        bc = patch[:, :, 2].astype(np.int16)
        orange = (rc > 180) & (gc > 85) & (gc < 175) & (bc < 80) & ((rc - bc) > 100)
        ys, xs = np.where(orange)
        if len(xs) < max(50, int(round(600 * scale * scale))):
            return None
        return (int(round(x1 + float(xs.mean()))), int(round(y1 + float(ys.mean()))))

    @classmethod
    def _find_cropped_text_abs(
        cls, zh_text: str, en_text: str, roi: tuple[int, int, int, int]
    ) -> tuple[float, float] | None:
        """在指定 ROI 内执行局部 OCR，并将局部坐标还原为全屏绝对坐标。"""
        pos = auto.find_language_text(zh_text, en_text, my_crop=roi)
        if not pos:
            return None
        try:
            return (float(pos[0]) + roi[0], float(pos[1]) + roi[1])
        except Exception:
            return None

    @classmethod
    def _is_select_phase_active(cls, *, allow_ocr: bool = True) -> bool:
        """判断当前是否处于可操作选牌回合：优先零 OCR 模板/齿轮检测，未命中再查右下角小框 OCR。"""
        if (
            auto.find_element("battle/win_rate_card.png", threshold=0.75)
            or auto.find_element("battle/gear_right.png", threshold=0.75)
            or auto.find_element("battle/win_rate_assets.png")
            or auto.find_element("battle/more_information_assets.png")
        ):
            return True
        if cls._detect_orange_gear_center() is not None:
            return True
        if allow_ocr and cls._find_cropped_text_abs("胜率", "rate", cls._winrate_roi()) is not None:
            return True
        return False

    def _dismiss_battle_detail_drawer_if_present(self) -> bool:
        """检测并关闭误点敌方/角色本体弹出的详情检查抽屉（ESC 关闭，绝不点击 放弃）。

        抽屉遮挡全部战斗控件时 fight() 会在 HUD 存活分支里无限重置 chance 死锁，
        这里复用 screen_state 的确定性 OCR 标记规则做节流检测。
        """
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
        log.info(
            f"[Battle] 检测到敌方/角色详情面板遮挡，发送 ESC 关闭详情抽屉 (tokens={tokens[:12]})"
        )
        try:
            auto.input_handler.key_press("escape")
        except Exception:
            auto.key_press("esc")
        sleep(0.4)
        return True

    @classmethod
    def _detect_settlement_screen(cls, *, allow_text_only: bool = False) -> tuple[bool, tuple[int, int] | None]:
        """判断当前是否处于战斗结算页，兼容 12-10 更新后确认按钮模板失配场景。"""
        if auto.click_element("battle/battle_finish_confirm_assets.png", click=False):
            return (True, None)
        has_stats_or_levelup = bool(
            auto.find_element("mirror/claim_reward/battle_statistics_assets.png")
            or auto.find_element("base/leave_up_assets.png")
        )
        if has_stats_or_levelup or allow_text_only:
            confirm_pos = cls._find_cropped_text_abs("确认", "confirm", cls._confirm_roi())
            if confirm_pos is not None:
                return (True, (int(confirm_pos[0]), int(confirm_pos[1])))
        return (False, None)

    def _click_winrate_and_start_fallback(self) -> None:
        """P+Enter 未离开选牌界面时的鼠标兜底：点击胜率按钮 + 右侧 START 齿轮。"""
        my_scale = cfg.set_win_size / 1440
        if pos := auto.find_element("battle/win_rate_card.png", threshold=0.75):
            auto.mouse_click(pos[0] + 50 * my_scale, pos[1] - 50 * my_scale)
            sleep(0.25)
        elif abs_pos := self._find_cropped_text_abs("胜率", "rate", self._winrate_roi()):
            auto.mouse_click(int(abs_pos[0]), int(abs_pos[1]))
            sleep(0.25)
        if not auto.click_element("battle/gear_right.png"):
            gear_center = self._detect_orange_gear_center()
            if gear_center is not None:
                auto.mouse_click(gear_center[0], gear_center[1])
            elif abs_pos := self._find_cropped_text_abs("胜率", "rate", self._winrate_roi()):
                auto.mouse_click(int(abs_pos[0] - 195 * my_scale), int(abs_pos[1] + 50 * my_scale))
        sleep(0.2)
        auto.key_press("enter")

    @staticmethod
    def _mirror_winrate_card():
        """Use a stable button edge, never the TURN heading or the detail drawer alone."""
        scale = cfg.set_win_size / 1440
        roi = tuple(round(v * scale) for v in (1400, 980, 2450, 1380))
        pos = auto.find_element("battle/win_rate_card.png", threshold=.75, my_crop=roi)
        if pos and 0 <= pos[0] < roi[2] - roi[0] and 0 <= pos[1] < roi[3] - roi[1]:
            return int(pos[0]+roi[0]), int(pos[1]+roi[1])
        return None

    @staticmethod
    def _mirror_gear_lit(card) -> bool | None:
        """Read both labels and the adjacent hub. Orange skills elsewhere are not START."""
        frame = np.asarray(getattr(auto, "screenshot", None))
        scale = cfg.set_win_size / 1440
        if (frame.ndim != 3 or frame.shape[2] != 3 or not .5 <= scale <= 2
                or frame.shape[:2] != (cfg.set_win_size, round(2560*scale))):
            return None
        x, y = card
        if not (1450 <= x/scale <= 2400 and 1080 <= y/scale <= 1300):
            return None

        def patch(left, top, right, bottom):
            return frame[y+round(top*scale):y+round(bottom*scale), x+round(left*scale):x+round(right*scale)]

        def gold(region):
            pixels = cv2.inRange(region, (207, 135, 50), (255, 232, 181))
            return cv2.countNonZero(pixels) / pixels.size

        if not all(.10 <= gold(patch(17, dy-24, 117, dy+24)) <= .38 for dy in (-38, 42)):
            return None
        hub = patch(-144, -35, -94, 15)
        ring = patch(-208, -99, -30, 79)
        rim = cv2.inRange(ring, (180, 85, 0), (255, 175, 80))
        orange = cv2.countNonZero(rim) / rim.size
        if .50 <= gold(hub) <= .97 and .23 <= orange <= .52:
            return True
        if orange < .06 and 100 <= hub[:, :, 0].mean() <= 153 and hub.std() > 40:
            return False
        return None

    def _retry_mirror_winrate(self, original, *, marker: tuple[str, str] | None = None):
        """A mouse fallback belongs to this assignment only, not to the next turn."""
        if self._mirror_gear_sent or not original or auto.take_screenshot(gray=False) is None:
            return
        scale = cfg.set_win_size / 1440

        def current_card():
            pos = self._mirror_winrate_card()
            if not pos or any(abs(x-y) > 5 * scale for x, y in zip(original, pos)):
                return None
            if marker is not None:
                from module.expert.extreme_battle import _read_wave_turn

                if _read_wave_turn(np.asarray(auto.screenshot), scale) != marker:
                    return None
            return pos

        if not (pos := current_card()):
            return
        lit = self._mirror_gear_lit(pos)
        if lit is False and not self._mirror_winrate_attempted:
            self._mirror_winrate_attempted = True
            auto.mouse_click(round(pos[0] + 50 * scale), round(pos[1] - 50 * scale))
            sleep(.25)
            if auto.take_screenshot(gray=False) is None or not (pos := current_card()):
                return
            lit = self._mirror_gear_lit(pos)
        if lit is True:
            self._mirror_gear_sent = True
            auto.mouse_click(round(pos[0] - 119 * scale), round(pos[1] - 10 * scale))

    def _battle_operation(
        self,
        first_turn: bool,
        defense_first_round: bool,
        avoid_skill_3: bool,
        prioritize_skill_3: bool = False,
        defense_for_solo_state: DefenseForSoloState | None = None,
        defense_for_solo_used_this_turn: bool = False,
        mirror_turn: bool = False,
        mirror_marker: tuple[str, str] | None = None,
    ) -> bool:
        # The default margin overlaps the second battle sidebar icon.
        if not mirror_turn:
            auto.mouse_click_blank()
        use_limited_defense = (
            defense_for_solo_state is not None
            and defense_for_solo_state.remaining_turns > 0
            and not defense_for_solo_used_this_turn
        )
        use_first_round_defense = (
            first_turn and defense_first_round and not defense_for_solo_used_this_turn
        )
        limited_defense_succeeded = False
        if (use_limited_defense or use_first_round_defense) and auto.find_element(
            "battle/gear_left.png", threshold=0.9
        ):
            if use_limited_defense:
                msg = f"小指良单通连续防御（剩余{defense_for_solo_state.remaining_turns}回合），开始战斗"
            else:
                msg = "第一回合全员防御，开始战斗"
            if self._defense_this_round() is False:
                if use_limited_defense:
                    msg = "小指良单通连续防御失败，本回合改为P+Enter"
                else:
                    msg = "第一回合全员防御失败，本场战斗改为P+Enter"
                auto.key_press("p")
                sleep(0.35)
                auto.key_press("enter")
            elif use_limited_defense:
                defense_for_solo_state.consume_turn()
                limited_defense_succeeded = True
                log.info(f"小指良单通连续防御已执行，剩余 {defense_for_solo_state.remaining_turns} 回合")
                if defense_for_solo_state.remaining_turns == 0:
                    log.info("本次镜牢的连续防御已完成，后续回合恢复普通战斗操作")
            sleep(1.2)
            if auto.take_screenshot() is not None and self._is_select_phase_active(allow_ocr=False):
                auto.key_press("p")
                sleep(0.35)
                auto.key_press("enter")
        elif self.defense_all_time:
            if auto.find_element("battle/gear_left.png", threshold=0.9):
                msg = "使用全员防御模式开始战斗"
                self._defense_this_round()
        elif (avoid_skill_3 or prioritize_skill_3) and auto.find_element(
            "battle/gear_left.png", threshold=0.9
        ):
            use_prioritize_skill_3 = prioritize_skill_3 and not avoid_skill_3
            mode_name = "优先" if use_prioritize_skill_3 else "避免"
            msg = f"使用{mode_name}3技能模式开始战斗"
            if self._chain_battle(prioritize_skill_3=use_prioritize_skill_3) is False:
                msg = f"使用{mode_name}三技能的链接战失败，本场战斗改为P+Enter"
                auto.key_press("p")
                sleep(0.35)
                auto.key_press("enter")
            sleep(1.2)
            if auto.take_screenshot() is not None and self._is_select_phase_active(allow_ocr=False):
                auto.key_press("p")
                sleep(0.35)
                auto.key_press("enter")
        else:
            card = self._mirror_winrate_card() if mirror_turn else None
            auto.key_press("p")
            sleep(0.35)
            auto.key_press("enter")
            msg = "使用P+Enter开始战斗"
            if mirror_turn:
                self.mouse_click_rate = False
                sleep(.8)
                self._retry_mirror_winrate(card, marker=mirror_marker)
            elif self.mouse_click_rate:
                self._click_winrate_and_start_fallback()
                sleep(0.6)
                if auto.take_screenshot() is not None and not self._is_select_phase_active(allow_ocr=False):
                    self.mouse_click_rate = False
            else:
                sleep(0.8)
                if auto.take_screenshot() is not None and self._is_select_phase_active(allow_ocr=False):
                    # P+Enter 未离开选牌界面，同回合直接回退鼠标点选，避免白等一整轮
                    self.mouse_click_rate = True
                    self._click_winrate_and_start_fallback()
                else:
                    self.mouse_click_rate = False
        log.debug(msg)
        return limited_defense_succeeded

    @begin_and_finish_time_log(task_name="一次战斗")
    def fight(
        self,
        avoid_skill_3=False,
        defense_first_round=False,
        infinite_battle=False,
        defense_all_time=False,
        defense_on_turn1=False,
        choice_event_handling=True,
        combat_count=1,
        defense_for_solo_state: DefenseForSoloState | None = None,
        prioritize_skill_3=False,
        on_turn_progress: Optional[Callable[[int, str, str], None]] = None,
        turn_budget=None,
        opening_action: Callable | None = None,
    ):
        turn_cb = on_turn_progress or getattr(self, "on_turn_progress", None)
        battle_turn = 0
        # A normal mirror assignment can remain visible across several
        # captures. The Hollow opener has its own E.G.O transition protocol.
        guard_selection = turn_budget is not None and not infinite_battle and opening_action is None
        submitted_marker = None
        from module.expert import material_sheet

        handled_sheets: set[tuple[str, str]] = set()
        checked_fish = checked_doll = False
        rechecked_winrate = False
        submitted_number = ""
        repeats = 0
        repeat_since = None
        animation_frames = 0
        opening_checks = 0
        chance = self.INIT_CHANCE
        waiting = self._update_wait_time()
        total_count = 0
        fail_count = 0
        in_mirror = False
        first_battle_reward = None
        event_chance = 15
        if defense_all_time:
            self.defense_all_time = defense_all_time
        if defense_on_turn1:
            defense_first_round = True
            turn_ocr_bbox = ImageUtils.get_bbox(ImageUtils.load_image("battle/turn_ocr_assets.png"))

        first_turn = True
        defense_for_solo_used_this_turn = False
        start_time = time.time()
        restarts_at_loss: int | None = None

        def record_mirror_exit(scene: str) -> None:
            if turn_budget is None:
                return
            if self.fail_times:
                # Mirror treats a pending defeat as a request to settle. Resolve
                # it only on a real exit after the most recent confirmed retry.
                # Keep the in-battle attempt cap and the original time budget.
                if restarts_at_loss is None or turn_budget.restarts <= restarts_at_loss:
                    return
                log.info(f"[Battle] 重试后已确认离开战斗 ({scene})，保留重试记录，清除战败标记")
                self.fail_times = 0
            turn_budget.exit_scene = scene

        def perform_battle_operation() -> None:
            nonlocal defense_for_solo_used_this_turn
            limited_defense_succeeded = self._battle_operation(
                first_turn=first_turn,
                defense_first_round=defense_first_round,
                avoid_skill_3=avoid_skill_3,
                prioritize_skill_3=prioritize_skill_3,
                defense_for_solo_state=defense_for_solo_state,
                defense_for_solo_used_this_turn=defense_for_solo_used_this_turn,
                mirror_turn=turn_budget is not None,
                mirror_marker=submitted_marker if guard_selection else None,
            )
            defense_for_solo_used_this_turn = (
                defense_for_solo_used_this_turn or limited_defense_succeeded
            )

        self.fail_times = 0
        self.timed_out = False
        while self.running:
            from tasks.base.retry import check_times

            if auto.get_restore_time() is not None:
                start_time = max(start_time, auto.get_restore_time())
            if not infinite_battle and turn_budget is not None:
                # The 15F runner owns recovery. Returning to the lobby here would
                # make Mirror try to settle a battle that is no longer on screen.
                turn_budget.check(start_time, 900 + 300 * combat_count, time.time())
            elif infinite_battle is False and check_times(start_time, timeout=900 + 300 * combat_count, logs=False):
                from tasks.base.back_init_menu import back_init_menu

                self.timed_out = True
                self.fail_times += 1
                back_init_menu()
                return False

            # 自动截图（失败时短暂休眠，避免 CPU 空转且不绕过超时检查）
            turn_frame = auto.take_screenshot()
            if turn_frame is None:
                sleep(0.25)
                continue

            total_count += 1

            # 1) 优先检测已退出战斗的终态/地图/奖励/结算/团灭/事件，严禁被「动画等待」短路截胡
            if auto.find_element("mirror/road_in_mir/legend_assets.png"):
                if infinite_battle:
                    # Avoid tight PrintWindow polling spin while waiting in infinite_battle mode
                    sleep(0.5)
                    continue
                record_mirror_exit("mirror_map")
                return False

            # 战斗开始前的加载
            if auto.find_element("base/waiting_assets.png"):
                sleep(0.5)
                continue

            # 判断是否为镜牢战斗
            if in_mirror is False and auto.find_element("battle/in_mirror_assets.png", model="aggressive"):
                in_mirror = True

            if guard_selection and material_sheet.quick(turn_frame):
                from tasks.battle import mirror_sheet

                if mirror_sheet.dismiss(auto, turn_budget, handled_sheets):
                    log.info("[Battle] 已核实并关闭活体材料说明，重新识别同一回合")
                sleep(0.35)
                continue

            if view_status := auto.find_element("battle/view_status_assets.png", model="clam"):
                my_scale = cfg.set_win_size / 1440
                auto.mouse_click(view_status[0] + 100 * my_scale, view_status[1] - 500 * my_scale)
                continue

            # 2) 战斗失败重启（排在动画等待之前，避免团灭页死锁）
            if auto.find_element("battle/dead_all.png"):
                dead_select = auto.find_element("battle/dead_all.png", find_type="image_with_multiple_targets")
                if len(dead_select) == 3:
                    dead_select = sorted(dead_select, key=lambda y: y[1])
                    auto.mouse_click(dead_select[1][0], dead_select[1][1])
                else:
                    confirm_button = auto.find_element("battle/dead_all_confirm_assets.png")
                    try:
                        my_scale = cfg.set_win_size / 1440
                        auto.mouse_click(
                            confirm_button[0] + 200 * my_scale,
                            confirm_button[1] - 350 * my_scale,
                        )
                    except Exception:
                        continue

                confirmed = auto.click_element("battle/dead_all_confirm_assets.png")
                restarts_at_loss = None
                if turn_budget is not None and confirmed:
                    # A click alone is not a retry. Require fresh first-wave
                    # evidence before accepting a lower game turn.
                    restarts_at_loss = turn_budget.restarts
                    turn_budget.expect_retry()
                    submitted_marker = None
                    submitted_number = ""
                    animation_frames = 1
                sleep(1)
                start_time = time.time()
                self.fail_times += 1
                defense_for_solo_used_this_turn = False
                if self.fail_times >= 5:
                    return False
                continue

            # 3) 镜牢奖励卡 / 饰品页 / 退出战斗终态（排在动画等待之前，根治 1200s 假死）
            if auto.find_element("mirror/road_in_mir/select_encounter_reward_card_assets.png"):
                if infinite_battle:
                    sleep(0.5)
                    continue
                record_mirror_exit("reward_card")
                break

            gift_card = auto.find_element("mirror/road_in_mir/acquire_ego_gift_card.png")
            if gift_card or (chance <= (self.INIT_CHANCE // 2 + 1) and auto.find_element("teams/identify_assets.png")):
                if infinite_battle:
                    sleep(0.5)
                    continue
                if gift_card:
                    record_mirror_exit("gift_card")
                break

            # 4) 战斗结算页（兼容 12-10 更新后确认按钮模板失配：battle_statistics + 局部「确认」OCR）
            in_combat_hud = bool(
                auto.find_element("battle/in_mirror_assets.png")
                or auto.find_element("battle/pause_assets.png")
            )
            in_settlement, settlement_confirm_pos = self._detect_settlement_screen(
                allow_text_only=(not in_combat_hud and chance <= (self.INIT_CHANCE // 2))
            )
            if in_settlement:
                sleep(0.8)
                if auto.click_element("base/leave_up_assets.png"):
                    auto.click_element("base/leave_up_confirm_assets.png")
                    continue
                # 为某些人在副本战斗过程中启动脚本任务进行收尾
                if self.first_battle:
                    if (
                        auto.find_element("battle/clear_rewards_EXP_1_assets.png")
                        or auto.find_element("battle/clear_rewards_EXP_2_assets.png")
                        or auto.find_element("battle/clear_rewards_EXP_3_assets.png")
                    ):
                        first_battle_reward = "EXP"
                    if auto.find_element("battle/clear_rewards_thread_assets.png"):
                        first_battle_reward = "thread"
                if not auto.click_element("battle/battle_finish_confirm_assets.png"):
                    if settlement_confirm_pos is not None:
                        auto.mouse_click(settlement_confirm_pos[0], settlement_confirm_pos[1])
                    elif confirm_pos := self._find_cropped_text_abs("确认", "confirm", self._confirm_roi()):
                        auto.mouse_click(int(confirm_pos[0]), int(confirm_pos[1]))
                if infinite_battle:
                    continue
                break

            # 5) 战中异想体事件/选项（排在动画等待之前，避免战中事件卡死）
            if (
                choice_event_handling
                and auto.find_element("event/choices_assets.png")
                and auto.find_element("event/select_first_option_assets.png")
            ):
                if event_chance > 5:
                    auto.click_element("event/select_first_option_assets.png")
                    event_chance -= 1
                elif event_chance > 0:
                    auto.click_element(
                        "event/select_first_option_assets.png",
                        find_type="image_with_multiple_targets",
                    )
                    event_chance -= 1
                else:
                    auto.click_element(
                        "event/select_first_option_assets.png",
                        find_type="image_with_multiple_targets",
                    )
                    finishes_bbox = ImageUtils.get_bbox(ImageUtils.load_image("event/continue_assets.png"))
                    if auto.find_text_element(
                        [
                            "conti",
                            "proc",
                            "comme",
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
                        if infinite_battle:
                            continue
                        break
                    else:
                        event_chance = -1
                continue

            if choice_event_handling and auto.find_element("event/perform_the_check_feature_assets.png"):
                event_handling.decision_event_handling()
                continue
            if choice_event_handling:
                if auto.click_element("event/continue_assets.png"):
                    continue
                if auto.click_element("event/proceed_assets.png"):
                    continue
                if auto.click_element("event/commence_assets.png"):
                    continue
                if auto.click_element("event/skip_assets.png", times=6):
                    continue

            # 6) 误触暂停恢复 & 网络重试
            if auto.click_element("battle/continue_assets.png"):
                continue
            # Never reuse a frame to retry an action or during a pending E.G.O transition.
            if (turn_budget is not None and not infinite_battle and cfg.fight_to_last_man
                    and (not battle_turn or animation_frames > 0) and not opening_checks
                    and getattr(auto, "_latest_screenshot", None) is turn_frame):
                if retry(battle_frame=turn_frame) is False:
                    return False
            elif retry() is False:
                return False

            # 7) 镜牢减员放弃判定（仅在未开启 fight_to_last_man 时）
            if in_mirror and not cfg.fight_to_last_man and not infinite_battle:
                if dead_position := auto.find_element("battle/dead.png"):
                    my_scale = cfg.set_win_size / 1440
                    dead_bbox = (
                        dead_position[0] - 100 * my_scale,
                        dead_position[1] - 30 * my_scale,
                        dead_position[0] + 100 * my_scale,
                        dead_position[1] + 30 * my_scale,
                    )
                    ocr_result = auto.find_language_text("阵亡", "dead", dead_bbox)
                    if ocr_result is not False:
                        while True:
                            auto.mouse_to_blank()
                            if auto.take_screenshot() is None:
                                sleep(0.25)
                                continue
                            if auto.find_element("mirror/road_in_mir/legend_assets.png"):
                                return False
                            if auto.click_element("battle/give_up_assets.png"):
                                sleep(2)
                                return False
                            if auto.click_element("battle/setting_assets.png"):
                                continue

            # 8) 更新小工具 Turn-1 计数（仅 infinite_battle + defense_on_turn1 需要）
            if infinite_battle and defense_on_turn1:
                try:
                    sc = ImageUtils.crop(np.array(auto.screenshot), turn_ocr_bbox)
                    result = ocr.run(sc)
                    ocr_result = "".join(result.txts[i] for i in range(len(result.txts)))
                    m = re.search(r"\d+", ocr_result)
                    self.cur_turn = int(m.group()) if m else -1
                    if self.cur_turn == 1:
                        first_turn = True
                except Exception:
                    self.cur_turn = -1

            # 9) 选牌待机识别：零 OCR 快路径（齿轮/按钮模板）优先，再局部右下角 OCR，立即可用立按 P+Enter
            select_ready = self._is_select_phase_active(allow_ocr=True)
            if not select_ready and (fail_count >= 5 or chance < 5 or self.identify_keyword_turn is False):
                if not infinite_battle and chance < 5:
                    auto.mouse_to_blank()
                if auto.click_element("battle/turn_assets.png"):
                    select_ready = True
                else:
                    try:
                        turn_bbox = ImageUtils.get_bbox(ImageUtils.load_image("battle/turn_assets.png"))
                        sc = ImageUtils.crop(np.array(auto.screenshot), turn_bbox)
                        sc = cv2.inRange(sc, 50, 255)
                        result = ocr.run(sc)
                        ocr_result = "".join(result.txts[i] for i in range(len(result.txts))).lower()
                    except Exception:
                        ocr_result = ""
                    if "turn" in ocr_result:
                        select_ready = True
                        self.identify_keyword_turn = False

            if select_ready:
                is_new_turn = (battle_turn == 0) or animation_frames > 0
                if opening_checks and not is_new_turn:
                    # Allow two passive observations for a delayed E.G.O transition.
                    # Never reassign, resubmit, or publish progress during these checks.
                    opening_checks -= 1
                    sleep(.4)
                    continue
                opening_checks = 0
                marker = None
                number = ""
                if turn_budget is not None and (is_new_turn or (guard_selection and repeats >= 2)):
                    try:
                        from module.expert.extreme_battle import _read_wave_turn, count_fielded_portraits

                        frame = np.asarray(auto.screenshot)
                        wave, number = _read_wave_turn(frame, frame.shape[1] / 2560.0)
                        if wave and number:
                            marker = (wave, number)
                        advances = getattr(turn_budget, "advances", 0)
                        turn_budget.observe(wave, number, time.time(), visible=count_fielded_portraits(frame))
                        if guard_selection and getattr(turn_budget, "advances", 0) > advances:
                            # A short animation can finish between two captures.
                            is_new_turn = True
                    except Exception as exc:
                        log.debug(f"[Battle] Missing turn evidence: {exc}")
                if guard_selection and battle_turn:
                    # ENEMY can replace WAVE during an assignment. A late WAVE
                    # can update the clock without rearming the keys. A turn
                    # number alone can only veto a repeat, never prove progress.
                    masked_repeat = (animation_frames < 2 and (not marker or not submitted_marker)
                                     and number and number == submitted_number)
                    if masked_repeat or (marker and marker == submitted_marker):
                        is_new_turn = False
                    if not is_new_turn:
                        animation_frames = 0
                        repeats += 1
                        now = time.time()
                        if repeat_since is None:
                            repeat_since = now
                        # Bound a continuously visible selection with the normal
                        # recovery deadline. Never extend it by sending more keys.
                        turn_budget.check(max(repeat_since, start_time), 60, now)
                        # A delayed check may see a newly lit gear. Checking alone does not submit it.
                        if (repeats >= 3 and not rechecked_winrate and not self._mirror_gear_sent and marker
                                and marker == submitted_marker and (card := self._mirror_winrate_card())):
                            rechecked_winrate = True
                            self._retry_mirror_winrate(card, marker=marker)
                        elif (repeats >= 4 and not checked_fish and not self._mirror_gear_sent
                              and marker == submitted_marker == ("1/1", "4") and cfg.set_win_size == 1440):
                            from tasks.battle import stalled_fish

                            checked_fish = True
                            if stalled_fish.attempt(auto, turn_budget, marker, prepared=False):
                                self._mirror_gear_sent = True
                                log.info("断首鱼第四回合已核实伤害分配，提交一次并等待画面变化")
                            if getattr(turn_budget, "damage_fallback", {}).get("fish"):
                                rechecked_winrate = True
                        elif (repeats >= 4 and not checked_doll and not self._mirror_gear_sent
                                and marker == submitted_marker == ("1/1", "3") and cfg.set_win_size == 1440):
                            from tasks.battle.stalled_doll import try_doll_turn

                            checked_doll = True
                            proof = getattr(turn_budget, "damage_fallback", {})
                            if try_doll_turn(marker, evidence=proof):
                                self._mirror_gear_sent = True
                                log.info("木偶三回合已检测到亮起并发送启动输入，等待回合核验")
                            if proof.get("damage_input") in ("sent", "unconfirmed"):
                                rechecked_winrate = True
                        sleep(.4)
                        continue
                if is_new_turn:
                    rechecked_winrate = False
                    self._mirror_winrate_attempted = False
                    battle_turn += 1
                    animation_frames = 0
                    submitted_marker = marker
                    submitted_number = number
                    repeats = 0
                    repeat_since = None
                    self._mirror_gear_sent = False

                if (guard_selection and first_turn and is_new_turn
                        and getattr(turn_budget, "damage_fallback", {}).get("resume_fish")):
                    from tasks.battle import stalled_fish

                    checked_fish = rechecked_winrate = True
                    if not stalled_fish.attempt(auto, turn_budget, marker, prepared=True):
                        sleep(.4)
                        continue
                    self._mirror_gear_sent = True
                    log.info("断首鱼原伤害连线两帧匹配，仅提交启动一次")
                elif opening_action and is_new_turn and opening_action(turn_budget):
                    opening_checks = 2
                else:
                    perform_battle_operation()
                chance = self.INIT_CHANCE
                fail_count = 0
                first_turn = False
                defense_for_solo_used_this_turn = False
                waiting = self._update_wait_time(waiting, False, total_count)

                if is_new_turn and turn_cb is not None:
                    try:
                        from module.expert.progress_watchdog import compute_frame_signature

                        sig = compute_frame_signature(getattr(auto, "screenshot", None))
                        turn_cb(battle_turn, "turn_submit", sig)
                    except Exception as exc:
                        log.debug(f"[Battle] on_turn_progress error: {exc}")

                sleep(0.6)
                continue

            if battle_turn > 0:
                animation_frames += 1
                # A single missed gear must not renew the recovery timeout.
                # Still require an uninterrupted run of selections for a mouse retry.
                if animation_frames >= 2:
                    repeat_since = None
                repeats = 0

            # 10) 非选牌且非已知终态：
            #     - 先排除敌方/角色详情抽屉遮挡（F10 误点 Boss 本体 828s 死锁根因，每 3 次轮询节流检测）；
            #     - 若战斗 HUD 仍在（pause/in_mirror），说明确在交战播片期：保持 chance、短间隔静待（零全屏 OCR）；
            #     - 若战斗 HUD 已消失，说明处于未匹配结算/过场画面：轻点中心加速并正常递减 chance，绝不死锁 1200s。
            if total_count % 3 == 0 and self._dismiss_battle_detail_drawer_if_present():
                chance = self.INIT_CHANCE
                sleep(0.5)
                continue
            if in_combat_hud:
                first_turn = False
                defense_for_solo_used_this_turn = False
                chance = self.INIT_CHANCE
                sleep(min(1.5, waiting))
                continue

            if not self.is_tool:
                # 点击中心以跳过播报员播报加速结算动画
                random_number = random.randint(-10, 10)
                width = int(cfg.set_win_size * 16 / 9)
                height = cfg.set_win_size
                center_x = width // 2
                center_y = height // 2
                auto.mouse_click(center_x - random_number, center_y + random_number, times=1)
                sleep(0.15)

            chance -= 1
            sleep(waiting)
            waiting = self._update_wait_time(waiting, True, total_count)
            fail_count += 1
            if chance < 0:
                if infinite_battle:
                    continue
                break

        self.defense_all_time = False

        if total_count == 0:
            match_success_rate = 100
        else:
            # 保留最多三位小数
            match_success_rate = (1 - fail_count / total_count) * 100
        msg = f"此次战斗匹配失败次数{fail_count} 匹配总次数{total_count} 匹配成功率{match_success_rate}%"
        log.debug(msg)
        if self.first_battle:
            return first_battle_reward
        else:
            return None

    @staticmethod
    def _calculate_skills_position(
        skill_positions: list[list],
        gear_left: tuple,
        skill_nums: int,
        custom_tune: Optional[Callable[[list, int, int, float], list]] = None,
    ) -> None:
        """计算划线的技能位置(也是守备的位置)
        专门写一个方便修改
        直接修改传入的`skill_positions`, 故不返回值
        """
        scale: float = cfg.set_win_size / 1440
        skill_size: float = 161 * scale
        x_offset: float = 220 - 4.5 * skill_nums
        y_offset: float = 250

        for index in range(skill_nums):
            pos = [
                gear_left[0] + x_offset * scale + skill_size * index,
                gear_left[1] + y_offset * scale,
            ]
            if custom_tune is not None:
                pos: list = custom_tune(pos, index, skill_nums, scale)
            skill_positions.append(pos)

    @staticmethod
    def _get_lower_row_skill_indexes(
        skill_3_indexes: set[int],
        skill_nums: int,
        prioritize_skill_3: bool,
    ) -> set[int]:
        """Return slots that should use the lower skill row.

        ``find_skill3`` identifies slots whose upper option is skill 3. Avoid mode
        switches those slots to the lower row; prioritize mode switches the rest.
        """
        valid_indexes = set(range(1, skill_nums + 1))
        skill_3_indexes = skill_3_indexes & valid_indexes
        if prioritize_skill_3:
            return valid_indexes - skill_3_indexes
        return skill_3_indexes

    @staticmethod
    def _chain_battle(prioritize_skill_3: bool = False) -> bool:
        try:
            scale = cfg.set_win_size / 1440

            gear_left = auto.find_element("battle/gear_left.png")
            gear_right = auto.find_element("battle/gear_right.png")
            if gear_left is None or gear_right is None:
                return False

            gear_1 = [gear_left[0] + 94 * scale, gear_left[1] - 37 * scale]
            gear_2 = [gear_right[0] - 100 * scale, gear_right[1]]

            bbox = (gear_1[0], gear_1[1] - 15 * scale, gear_2[0], gear_1[1])

            skill_nums = int((bbox[2] - bbox[0]) / (145 * scale))
            if skill_nums <= 0:
                return False

            if skill_nums >= 10:
                bbox = (bbox[0] + 50 * scale, bbox[1], bbox[2], bbox[3])

            sc = auto.get_screenshot_crop(bbox)

            skill_3_matches = []
            for sin_color in sins.values():
                skill_3_matches.extend(find_skill3(sc, sin_color))
            skill_3_indexes = {
                round(match[0] / (145 * scale)) for match in skill_3_matches
            }
            lower_row_indexes = Battle._get_lower_row_skill_indexes(
                skill_3_indexes,
                skill_nums,
                prioritize_skill_3,
            )

            skill_list = [gear_left]

            def custom_tune(
                pos: list,
                index: int,
                skill_nums: int,
                scale: float,
                *,
                reverse: int = 1,
            ) -> list:
                """针对上方的技能位置调整, 呈三角形偏移"""
                center = skill_nums // 2

                if index <= center:
                    pos[0] += (center - index) * 8 * scale * reverse
                else:
                    pos[0] -= (index - center) * 8 * scale * reverse
                return pos

            Battle._calculate_skills_position(
                skill_list,
                (gear_left[0], gear_left[1] - 125 * scale),
                skill_nums,
                custom_tune=custom_tune,
            )
            for index in sorted(lower_row_indexes):
                skill_list[index][1] += 125 * scale
                skill_list[index] = custom_tune(skill_list[index], index, skill_nums, scale, reverse=-1)

            skill_list.append([gear_right[0] + 5 * skill_nums * scale, gear_right[1] + 150 * scale])

            auto.mouse_drag_link(skill_list)

            auto.mouse_to_blank()

            sleep(0.5)

            auto.key_press("enter")

            sleep(1)
            return True
        except Exception:
            return False

    @staticmethod
    def _defense_this_round(move_back: bool = False) -> bool:
        try:
            scale = cfg.set_win_size / 1440

            gear_left = auto.find_element("battle/gear_left.png")

            gear_1 = [gear_left[0] + 100 * scale, gear_left[1] - 35 * scale]
            gear_right = auto.find_element("battle/gear_right.png")
            gear_2 = [gear_right[0] - 100 * scale, gear_right[1]]

            bbox = (gear_1[0], gear_1[1] - 15 * scale, gear_2[0], gear_1[1])

            skill_nums = int((bbox[2] - bbox[0]) / (145 * scale))

            skill_list = []
            Battle._calculate_skills_position(skill_list, gear_left, skill_nums)

            for skill in skill_list:
                auto.mouse_click(skill[0], skill[1])
                if cfg.simulator:
                    sleep(cfg.mouse_action_interval)
                else:
                    sleep(cfg.mouse_action_interval // 1.5)

            skill_list.insert(0, gear_left)
            skill_list.append([gear_right[0] + 5 * skill_nums * scale, gear_right[1] + 150 * scale])

            auto.mouse_drag_link(skill_list)

            auto.mouse_to_blank(move_back=move_back)

            sleep(1)
            return True
        except Exception:
            return False
