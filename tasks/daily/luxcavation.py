import re
from time import sleep

import numpy as np

from module.automation import auto
from module.config import cfg
from module.logger import log

_CONTINUOUS_COUNT_MAX = 10
_CONTINUOUS_MULTIPLIER_RE = re.compile(r"[×xX*]\s*(\d+)")
_THREAD_LEVEL_RE = re.compile(r"(?:Lv\.?|LV\.?)\s*(\d+)", re.IGNORECASE)
_THREAD_DAILY_BONUS_TOTAL = 3
_THREAD_BONUS_TEXT_ROI_REF = (920, 20, 1410, 145)
_THREAD_BONUS_BAR_Y_REF = (124, 136)
_THREAD_BONUS_BAR_SLOTS_X_REF = ((975, 1079), (1108, 1213), (1241, 1346))
_THREAD_BONUS_FRACTION_RE = re.compile(r"([0-3])\s*/\s*([1-3])")
_THREAD_BONUS_OCR_NOISE_RE = re.compile(r"([0-3])\s*/?\s*月")
_THREAD_BONUS_FLIPPED_FULL_RE = re.compile(r"^(?:E\s*/\s*E|3\s*/\s*E|E\s*/\s*3)$", re.IGNORECASE)
_EXP_LEFT_TAB_ROI_REF = (60, 420, 440, 620)
_THREAD_MODAL_LIST_ROI_REF = (840, 440, 1765, 1065)
_THREAD_MODAL_CONSUME_COL_ROI_REF = (1480, 430, 1740, 1110)
_THREAD_MODAL_BOTTOM_CONSUME_ROI_REF = (1480, 840, 1740, 1110)
_THREAD_MODAL_BOTTOM_OCR_ROI_REF = (900, 840, 1730, 1090)
_THREAD_MODAL_CONT_ROI_REF = (1020, 320, 1550, 415)
_THREAD_MODAL_SHOW_ROI_REF = (1420, 320, 1560, 415)


def _scaled_roi(roi_ref, scale: float, screenshot=None) -> tuple[int, int, int, int] | None:
    shot = screenshot if screenshot is not None else getattr(auto, "screenshot", None)
    roi = (
        max(0, round(roi_ref[0] * scale)),
        max(0, round(roi_ref[1] * scale)),
        round(roi_ref[2] * scale),
        round(roi_ref[3] * scale),
    )
    size = getattr(shot, "size", None)
    if size:
        roi = (
            roi[0],
            roi[1],
            min(size[0], roi[2]),
            min(size[1], roi[3]),
        )
    if roi[2] <= roi[0] or roi[3] <= roi[1]:
        return None
    return roi


def _crop_gray_array(screenshot, roi):
    if screenshot is None or roi is None or not hasattr(screenshot, "crop"):
        return None
    cropped = screenshot.crop(roi)
    if hasattr(cropped, "convert"):
        cropped = cropped.convert("L")
    return np.asarray(cropped, dtype=np.int16)


def _frames_similar(prev_arr, curr_arr, threshold: float = 2.0) -> bool:
    if prev_arr is None or curr_arr is None or prev_arr.shape != curr_arr.shape:
        return False
    return float(np.mean(np.abs(prev_arr - curr_arr))) < threshold


def _parse_continuous_multiplier(texts) -> int | None:
    if not isinstance(texts, list):
        return None
    for text in texts:
        match = _CONTINUOUS_MULTIPLIER_RE.search(str(text))
        if match:
            return int(match.group(1))
    return None


def _read_continuous_count(roi_ref_or_center, scale: float, is_roi: bool = False) -> int | None:
    if roi_ref_or_center is None:
        return None
    if is_roi:
        roi = _scaled_roi(roi_ref_or_center, scale)
    else:
        cx, cy = roi_ref_or_center
        roi = _scaled_roi(
            (
                cx / scale - 320,
                cy / scale - 50,
                cx / scale + 60,
                cy / scale + 50,
            ),
            scale,
        )
    if roi is None:
        return None
    texts = auto.find_text_element("", my_crop=roi, only_text=True)
    return _parse_continuous_multiplier(texts)


def _locate_continuous_show_button(box_position, box_crop):
    if box_crop is not None:
        matches = auto.find_element(
            "luxcavation/thread_continuous_combat_show_box.png",
            find_type="image_with_multiple_targets",
            threshold=0.85,
            my_crop=box_crop,
        )
        if matches:
            return matches[0]
    if box_position is not None:
        return box_position
    return auto.click_element(
        "luxcavation/thread_continuous_combat_show_box.png",
        threshold=0.85,
        click=False,
    )


def _prepare_continuous_combat_count(
    combat_count: int,
    log_prefix: str,
    box_position: tuple[int, int] | None = None,
    box_crop: tuple[int, int, int, int] | None = None,
    collapse_after: bool = False,
) -> bool:
    target_count = max(1, min(int(combat_count), _CONTINUOUS_COUNT_MAX))
    if target_count <= 1:
        return True

    scale = cfg.set_win_size / 1440
    pos = _locate_continuous_show_button(box_position, box_crop)
    if not pos:
        log.debug(f"{log_prefix}未找到连续战斗设置入口")
        return False

    current_count = _read_continuous_count(pos, scale)
    if current_count is not None and current_count >= target_count:
        log.debug(f"{log_prefix}连续战斗已为 {current_count} 次，跳过重复设置")
        return True

    auto.mouse_click(pos[0], pos[1])

    up_button = None
    for attempt in range(2):
        sleep(0.35 if attempt == 0 else 0.2)
        up_button = auto.find_element(
            "luxcavation/continuous_combat_up_box.png",
            threshold=0.85,
            take_screenshot=True,
        )
        if up_button:
            break

    if not up_button:
        log.debug(f"{log_prefix}未找到连续战斗增加按钮")
        return False

    clicks_needed = target_count - (current_count or 1)
    for _ in range(max(0, clicks_needed)):
        auto.mouse_click(up_button[0], up_button[1])
        sleep(0.12)

    sleep(0.15)
    if auto.take_screenshot() is not None:
        verified = _read_continuous_count(pos, scale)
        if verified is not None and verified < target_count:
            for _ in range(target_count - verified):
                auto.mouse_click(up_button[0], up_button[1])
                sleep(0.12)

    if collapse_after:
        auto.mouse_click(pos[0], pos[1])
        sleep(0.2)

    log.debug(f"{log_prefix}连续战斗次数已设置为 {target_count} 次")
    return True


def _exp_card_continuous_crop(lv, scale: float) -> tuple[int, int, int, int] | None:
    return _scaled_roi(
        (
            lv[0] / scale - 120,
            lv[1] / scale - 580,
            lv[0] / scale + 450,
            lv[1] / scale - 320,
        ),
        scale,
    )


def _scroll_thread_modal_to_bottom(scale: float) -> None:
    """将纺锤本“选择关卡”弹窗稳定滚到底部，确保 Lv60 等最高级关卡进入视野。"""
    list_crop = _scaled_roi(_THREAD_MODAL_LIST_ROI_REF, scale)
    prev_modal = _crop_gray_array(auto.screenshot, list_crop)
    drag_x = round(1280 * scale)
    drag_y = round(920 * scale)
    swipe_dy = -round(440 * scale)

    for attempt in range(4):
        auto.mouse_swipe_for_scroll(drag_x, drag_y, dy=swipe_dy, duration=0.25)
        sleep(0.3)
        while auto.take_screenshot() is None:
            continue
        curr_modal = _crop_gray_array(auto.screenshot, list_crop)
        if _frames_similar(prev_modal, curr_modal):
            if attempt == 0:
                if scroll_bar := auto.find_element("luxcavation/thread_scroll_bar.png"):
                    auto.mouse_drag(scroll_bar[0], scroll_bar[1], drag_time=0.3, dy=round(500 * scale))
                    sleep(0.25)
                    while auto.take_screenshot() is None:
                        continue
            break
        prev_modal = curr_modal


def _parse_thread_bonus_texts(texts) -> tuple[int | None, int | None, bool]:
    """解析顶部每日加成 OCR 文本，返回 (精确剩余次数, 噪声数字提示, 是否识别到加成标签)。"""
    if not isinstance(texts, list):
        return None, None, False
    has_label = any("每日加成" in str(t) or "Daily" in str(t) for t in texts)
    hint = None
    for item in texts:
        text = str(item)
        frac = _THREAD_BONUS_FRACTION_RE.search(text)
        if frac and int(frac.group(2)) == _THREAD_DAILY_BONUS_TOTAL:
            rem = int(frac.group(1))
            return rem, rem, has_label
        noise = _THREAD_BONUS_OCR_NOISE_RE.search(text)
        if noise and hint is None:
            hint = int(noise.group(1))
        if has_label and hint is None and _THREAD_BONUS_FLIPPED_FULL_RE.match(text.strip()):
            hint = _THREAD_DAILY_BONUS_TOTAL
    return None, hint, has_label


def _count_thread_bonus_gold_bars(screenshot, scale: float) -> int | None:
    """读取每日加成下方 3 格金色进度条点亮数（须从左向右连续点亮；拒绝蓝青反色与空白过渡帧）。"""
    if screenshot is None or getattr(screenshot, "mode", None) == "L" or not hasattr(screenshot, "crop"):
        return None
    lit: list[bool] = []
    slot_lumas: list[float] = []
    for x1, x2 in _THREAD_BONUS_BAR_SLOTS_X_REF:
        roi = _scaled_roi((x1, _THREAD_BONUS_BAR_Y_REF[0], x2, _THREAD_BONUS_BAR_Y_REF[1]), scale, screenshot)
        if roi is None:
            return None
        patch = np.asarray(screenshot.crop(roi), dtype=np.int16)
        if patch.ndim != 3 or patch.shape[2] < 3:
            return None
        r, g, b = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
        gold = (r > 170) & (g > 120) & (b < 100) & (r - b > 80)
        swapped_cyan = (b > 170) & (g > 120) & (r < 100) & (b - r > 80)
        if float(swapped_cyan.mean()) >= 0.40:
            log.warning("检测到纺锤本每日加成条呈蓝青色（疑似截图红蓝通道反转），放弃进度条计数")
            return None
        slot_lumas.append(float(patch[:, :, :3].mean()))
        lit.append(float(gold.mean()) >= 0.40)
    count = sum(lit)
    if lit != [idx < count for idx in range(len(lit))]:
        return None
    if count == 0 and not all(5.0 <= luma <= 130.0 for luma in slot_lumas):
        return None
    return count


def _capture_color_screenshot():
    shot = getattr(auto, "screenshot", None)
    if shot is not None and getattr(shot, "mode", None) == "RGB":
        return shot
    take = getattr(auto, "take_screenshot", None)
    if take is None:
        return None
    try:
        color_shot = take(gray=False)
    except TypeError:
        return shot
    if color_shot is not None and getattr(color_shot, "mode", None) != "L":
        if hasattr(color_shot, "convert"):
            auto.screenshot = color_shot.convert("L")
        return color_shot
    return color_shot


def _read_thread_daily_bonus(scale: float, *, verified_only=False) -> tuple[int, int] | None:
    """读取纺锤本界面顶部的每日加成剩余次数 (remaining, total)。"""
    roi = _scaled_roi(_THREAD_BONUS_TEXT_ROI_REF, scale)
    if roi is None:
        return None
    texts = auto.find_text_element("", my_crop=roi, only_text=True)
    exact, hint, has_label = _parse_thread_bonus_texts(texts)
    if exact is not None:
        if verified_only:
            readings = {int(n) for item in texts for n, total in _THREAD_BONUS_FRACTION_RE.findall(str(item))
                        if total == "3"}
            if readings != {exact}:
                return None
        return exact, _THREAD_DAILY_BONUS_TOTAL
    if has_label or hint is not None:
        color_shot = _capture_color_screenshot()
        bars = _count_thread_bonus_gold_bars(color_shot, scale)
        if bars == 0 and hint == _THREAD_DAILY_BONUS_TOTAL:
            if verified_only:
                return None
            log.warning("每日加成 OCR('E/E')与进度条(0/3)冲突，按未耗尽处理避免误跳过日常")
            return _THREAD_DAILY_BONUS_TOTAL, _THREAD_DAILY_BONUS_TOTAL
        if bars is not None:
            return bars, _THREAD_DAILY_BONUS_TOTAL
    if not verified_only and hint is not None and has_label:
        return hint, _THREAD_DAILY_BONUS_TOTAL
    return None


def _step_luxcavation_navigation() -> bool:
    """从主界面/巴士/驾驶席导航至采光入口；有点击动作返回 True。"""
    if auto.click_element("home/luxcavation_assets.png"):
        return True
    if auto.find_element("home/inferno_bus_assets.png") and not auto.find_element("home/luxcavation_assets.png"):
        sleep(1)
        if not auto.find_element("home/luxcavation_assets.png"):
            auto.click_element("home/window_assets.png")
            return True
    if auto.find_element("base/renew_confirm_assets.png", model="clam") and auto.find_element(
        "home/drive_assets.png", model="normal"
    ):
        auto.click_element("base/renew_confirm_assets.png")
        from tasks.base.back_init_menu import back_init_menu

        back_init_menu()
        return True
    if auto.click_element("home/drive_assets.png"):
        sleep(0.5)
        return True
    return False


def query_thread_daily_bonus(max_loops: int = 20, *, verified_only=False) -> tuple[int, int] | None:
    """进入采光-纺锤页并读取顶部每日加成 (remaining, total)；无游戏画面时快速返回 None。"""
    from module.game_and_screen import screen

    # 无可用游戏窗口句柄且未注入自定义 take_screenshot 时直接跳过，避免触发底层 60s 截图重连等待
    if getattr(auto.take_screenshot, "__self__", None) is auto and getattr(screen, "handle", None) is None:
        return None
    auto.model = "clam"
    none_streak = 0
    for remaining in range(max_loops, 0, -1):
        if auto.take_screenshot() is None:
            none_streak += 1
            if none_streak >= 3:
                return None
            continue
        none_streak = 0
        if auto.find_element("teams/identify_assets.png"):
            return None
        scale = cfg.set_win_size / 1440
        if auto.find_element("luxcavation/thread_enter_up80_assets.png"):
            bonus = _read_thread_daily_bonus(scale, verified_only=verified_only)
            if bonus is not None:
                return bonus
            sleep(0.3)
            if auto.take_screenshot() is not None:
                return _read_thread_daily_bonus(scale, verified_only=verified_only)
            return None
        if auto.click_element("luxcavation/thread_assets.png"):
            sleep(0.5)
            continue
        if _step_luxcavation_navigation():
            continue
        auto.mouse_to_blank()
        if remaining <= 12:
            auto.model = "normal"
        if remaining <= 6:
            auto.model = "aggressive"
    return None


def _parse_thread_level_number(text: str) -> int:
    normalized = re.sub(r"(?i)(Lv\.?\s*[0-9])[oO]", r"\g<1>0", str(text))
    match = _THREAD_LEVEL_RE.search(normalized)
    return int(match.group(1)) if match else 0


def _looks_like_thread_row_texts(texts) -> bool:
    if not isinstance(texts, list):
        return False
    joined = " ".join(str(t) for t in texts)
    return bool(
        _parse_thread_level_number(joined) > 0
        or "推荐" in joined
        or "等级" in joined
        or "连续" in joined
        or "Rec" in joined
        or "VL" in joined
    )


def _parse_thread_row_level(cx: int | float, cy: int | float, scale: float) -> int:
    row_crop = _scaled_roi(
        (950, cy / scale - 140, 1480, cy / scale + 25),
        scale,
    )
    if row_crop is None:
        return 0
    texts = auto.find_text_element("", my_crop=row_crop, only_text=True)
    if not isinstance(texts, list):
        return 0
    for text in texts:
        lv = _parse_thread_level_number(str(text))
        if lv > 0:
            return lv
    return 0


def _collect_thread_modal_state(scale: float, *, take_screenshot: bool = True) -> tuple[list[tuple[int, int]], int]:
    """识别当前纺锤关卡弹窗中的入口，严格按屏幕自下而上排序（最下方即最高难度）。"""
    min_x = 1100 * scale
    col_roi = _scaled_roi(_THREAD_MODAL_CONSUME_COL_ROI_REF, scale)
    matches = (
        auto.find_element(
            "luxcavation/thread_consume.png",
            find_type="image_with_multiple_targets",
            my_crop=col_roi,
            take_screenshot=take_screenshot,
        )
        or []
    )
    raw_points: list[tuple[int, int]] = [(int(cx), int(cy)) for cx, cy in matches if cx >= min_x]

    bottom_y_thresh = 860 * scale
    if not any(cy >= bottom_y_thresh for _, cy in raw_points):
        bottom_col_roi = _scaled_roi(_THREAD_MODAL_BOTTOM_CONSUME_ROI_REF, scale)
        relaxed = (
            auto.find_element(
                "luxcavation/thread_consume.png",
                find_type="image_with_multiple_targets",
                threshold=0.60,
                my_crop=bottom_col_roi,
                take_screenshot=False,
            )
            or []
        )
        for cx, cy in relaxed:
            if cx >= min_x and all(abs(cy - py) >= 80 * scale for _, py in raw_points):
                raw_points.append((int(cx), int(cy)))

    highest_lv = 0
    candidates: list[tuple[int, int]] = []
    for cx, cy in raw_points:
        highest_lv = max(highest_lv, _parse_thread_row_level(cx, cy, scale))
        candidates.append((round(cx - 18 * scale), round(cy - 45 * scale)))

    if not any(cy >= bottom_y_thresh for _, cy in raw_points):
        bottom_ocr_roi = _scaled_roi(_THREAD_MODAL_BOTTOM_OCR_ROI_REF, scale)
        bottom_texts = (
            auto.find_text_element("", my_crop=bottom_ocr_roi, only_text=True)
            if bottom_ocr_roi is not None
            else None
        )
        if _looks_like_thread_row_texts(bottom_texts):
            for text in bottom_texts:
                highest_lv = max(highest_lv, _parse_thread_level_number(str(text)))
            if raw_points:
                prev_x, prev_y = max(raw_points, key=lambda p: p[1])
                synth_x = round(prev_x - 18 * scale)
                synth_y = max(
                    round(930 * scale),
                    min(round(980 * scale), round(prev_y - 45 * scale + 205 * scale)),
                )
            else:
                synth_x = round(1596 * scale)
                synth_y = round(957 * scale)
            if all(abs(synth_y - py) >= 80 * scale for _, py in candidates):
                candidates.append((synth_x, synth_y))

    candidates.sort(key=lambda pt: pt[1], reverse=True)
    return candidates, highest_lv


def _should_scroll_thread_modal(candidates: list[tuple[int, int]], highest_lv: int, scale: float) -> bool:
    if not candidates:
        return True
    if highest_lv >= 60:
        return False
    if 0 < highest_lv < 50:
        return True
    return candidates[0][1] < 880 * scale


def _collect_thread_levels(scale: float, *, take_screenshot: bool = True) -> list[tuple[int, int]]:
    candidates, _ = _collect_thread_modal_state(scale, take_screenshot=take_screenshot)
    return candidates


def EXP_luxcavation(combat_count: int = 1):
    loop_count = 30
    auto.model = "clam"
    while True:
        # 自动截图
        if auto.take_screenshot() is None:
            continue
        if auto.find_element("teams/identify_assets.png"):
            break
        scale = cfg.set_win_size / 1440
        if auto.find_element("luxcavation/thread_enter_up80_assets.png"):
            tab_roi = _scaled_roi(_EXP_LEFT_TAB_ROI_REF, scale)
            if tab_roi is not None:
                tab_pos = auto.find_language_text("经验", "EXP", my_crop=tab_roi)
                if tab_pos:
                    auto.mouse_click(tab_roi[0] + tab_pos[0], tab_roi[1] + tab_pos[1])
                    sleep(0.5)
                    continue
            auto.key_press("esc")
            continue
        if (
            auto.find_element("home/first_prompt_assets.png", model="clam")
            and (
                auto.find_element("home/back_assets.png", model="normal")
                or auto.find_element("home/back2_assets.png", model="normal")
            )
            and not auto.find_element("luxcavation/exp_enter.png", threshold=0.85)
        ):
            from tasks.base.back_init_menu import safe_page_guard

            if safe_page_guard(auto, None, "press_esc"):
                auto.key_press("esc")
            continue
        if auto.find_element("luxcavation/exp_enter.png", threshold=0.85, take_screenshot=True):
            if level := auto.find_element("luxcavation/exp_enter.png", find_type="image_with_multiple_targets"):
                level = sorted(level, key=lambda x: x[0], reverse=True)
                log.debug(f"经验本检测到 {len(level)} 个关卡入口: {level}")
                entered = False
                for lv_idx, lv in enumerate(level):
                    if combat_count > 1:
                        box_crop = _exp_card_continuous_crop(lv, scale)
                        box_position = (lv[0] + 300 * scale, lv[1] - 450 * scale)
                        if not _prepare_continuous_combat_count(
                            combat_count,
                            "EXP",
                            box_position=box_position,
                            box_crop=box_crop,
                        ):
                            log.debug(f"经验本第 {lv_idx + 1} 关连续战斗设置失败，降级尝试下一关")
                            continue

                    select_team = False
                    for retry in range(3):
                        log.debug(f"经验本尝试第 {lv_idx + 1} 关 (x={lv[0]}, y={lv[1]}), 第 {retry + 1}/3 次")
                        auto.mouse_click(lv[0], lv[1])
                        sleep(1)
                        auto.mouse_to_blank()
                        for _ in range(3):
                            if auto.find_element("teams/identify_assets.png", take_screenshot=True) or auto.find_element(
                                "home/first_prompt_assets.png",
                                model="clam",
                                take_screenshot=True,
                            ):
                                log.debug(f"经验本第 {lv_idx + 1} 关点击成功，已进入编队界面")
                                select_team = True
                                break
                        if select_team:
                            break
                    if select_team:
                        entered = True
                        break
                    log.debug(f"经验本第 {lv_idx + 1} 关 3 次尝试均未进入编队，降级尝试下一关")
                if entered:
                    break
        if _step_luxcavation_navigation():
            continue
        auto.mouse_to_blank()

        loop_count -= 1
        if loop_count < 20:
            auto.model = "normal"
        if loop_count < 10:
            auto.model = "aggressive"
        if loop_count < 0:
            log.error("无法进入经验本,不能进行下一步,此次经验本无效")
            return False


def thread_luxcavation(combat_count: int = 1):
    def _click_level_targets(level: list, log_prefix: str) -> bool:
        for lv_idx, lv in enumerate(level):
            for retry in range(3):
                log.debug(f"{log_prefix}尝试第 {lv_idx + 1} 关 (x={lv[0]}, y={lv[1]}), 第 {retry + 1}/3 次")
                auto.mouse_click(lv[0], lv[1])
                sleep(1)
                auto.mouse_to_blank()
                for _ in range(3):
                    if auto.find_element("teams/identify_assets.png", take_screenshot=True) or auto.find_element(
                            "home/first_prompt_assets.png", model="clam", take_screenshot=True
                    ):
                        log.debug(f"{log_prefix}第 {lv_idx + 1} 关点击成功，已进入编队界面")
                        return True
            log.debug(f"{log_prefix}第 {lv_idx + 1} 关 3 次尝试均未进入编队，降级尝试下一关")
        return False

    loop_count = 30
    continuous_combat_set = False
    bonus_checked = False
    auto.model = "clam"
    while True:
        # 自动截图
        if auto.take_screenshot() is None:
            continue
        if auto.find_element("teams/identify_assets.png"):
            break
        if (
            auto.find_element("home/first_prompt_assets.png", model="clam")
            and (
                auto.find_element("home/back_assets.png", model="normal")
                or auto.find_element("home/back2_assets.png", model="normal")
            )
            and not auto.find_element("luxcavation/thread_enter_up80_assets.png")
            and not auto.find_element("luxcavation/thread_consume.png")
        ):
            from tasks.base.back_init_menu import safe_page_guard

            if safe_page_guard(auto, None, "press_esc"):
                auto.key_press("esc")
            continue

        scale = cfg.set_win_size / 1440
        # 若“选择关卡”弹窗已打开，优先处理弹窗，避免误点遮罩后面的其余卡片
        modal_open = auto.find_element("luxcavation/thread_consume.png")
        if not modal_open:
            if thread_enter := auto.click_element("luxcavation/thread_enter_up80_assets.png", click=False):
                if not bonus_checked:
                    bonus_checked = True
                    bonus = _read_thread_daily_bonus(scale)
                    if bonus is not None:
                        remaining_bonus, total_bonus = bonus
                        if remaining_bonus <= 0:
                            log.info(f"纽本今日每日加成已用完 (0/{total_bonus})，跳过本次纽本")
                            return False
                        if combat_count > remaining_bonus:
                            log.info(
                                f"纽本按顶部剩余每日加成 {remaining_bonus}/{total_bonus} "
                                f"调整连续次数: {combat_count} -> {remaining_bonus}"
                            )
                            combat_count = remaining_bonus
                # 纽本连战次数框位于外层纺锤卡片，需在进入关卡列表前设置。
                if combat_count > 1 and not continuous_combat_set:
                    if not _prepare_continuous_combat_count(combat_count, "Thread"):
                        log.debug("纽本连续战斗设置失败，重新检测")
                        continue
                    continuous_combat_set = True
                auto.mouse_click(thread_enter[0], thread_enter[1] + 80 * scale)
                sleep(0.5)
                modal_open = auto.find_element("luxcavation/thread_consume.png", take_screenshot=True)
            else:
                modal_open = None

        if modal_open:
            target_count = max(1, min(int(combat_count), _CONTINUOUS_COUNT_MAX))
            modal_modified = False
            if target_count > 1:
                modal_cont = _read_continuous_count(_THREAD_MODAL_CONT_ROI_REF, scale, is_roi=True)
                if modal_cont is not None and modal_cont < target_count:
                    _prepare_continuous_combat_count(
                        target_count,
                        "Thread(Modal)",
                        box_crop=_scaled_roi(_THREAD_MODAL_SHOW_ROI_REF, scale),
                        collapse_after=True,
                    )
                    modal_modified = True

            level, highest_lv = _collect_thread_modal_state(scale, take_screenshot=modal_modified)
            if _should_scroll_thread_modal(level, highest_lv, scale):
                _scroll_thread_modal_to_bottom(scale)
                level, highest_lv = _collect_thread_modal_state(scale, take_screenshot=False)

            if level:
                log.debug(f"纽本检测到 {len(level)} 个关卡入口(自下而上): {level}, highest_lv={highest_lv}")
                if _click_level_targets(level, "纽本"):
                    break
            else:
                # 处理下方所有关卡未解锁的情况
                level = []
                slide_times = 0
                x = int(1300 * scale)
                y = int(960 * scale)
                dy = int(200 * scale)

                while not level:
                    auto.mouse_drag(x, y, drag_time=0.5, dy=dy)
                    level = _collect_thread_levels(scale, take_screenshot=True)
                    if level:
                        break
                    slide_times += 1
                    if slide_times > 10:
                        break
                if not level:
                    continue

                log.debug(f"纽本(滑动后)检测到 {len(level)} 个关卡入口: {level}")
                if _click_level_targets(level, "纽本(滑动后)"):
                    break
            continue
        if auto.click_element("luxcavation/thread_assets.png"):
            sleep(0.5)
            continue
        if _step_luxcavation_navigation():
            continue
        auto.mouse_to_blank()
        loop_count -= 1
        if loop_count < 20:
            auto.model = "normal"
        if loop_count < 10:
            auto.model = "aggressive"
        if loop_count < 0:
            log.error("无法进入纽本,不能进行下一步,此次纽本无效")
            return False
