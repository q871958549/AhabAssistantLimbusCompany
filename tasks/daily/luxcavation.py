import re
from time import sleep

import numpy as np

from module.automation import auto
from module.config import cfg
from module.logger import log

_CONTINUOUS_COUNT_MAX = 10
_CONTINUOUS_MULTIPLIER_RE = re.compile(r"[×xX*]\s*(\d+)")
_THREAD_LEVEL_RE = re.compile(r"(?:Lv\.?|LV\.?)\s*(\d+)", re.IGNORECASE)
_THREAD_MODAL_LIST_ROI_REF = (840, 440, 1765, 1065)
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
        match = _THREAD_LEVEL_RE.search(str(text))
        if match:
            return int(match.group(1))
    return 0


def _collect_thread_levels(scale: float) -> list[tuple[int, int]]:
    matches = auto.find_element(
        "luxcavation/thread_consume.png",
        find_type="image_with_multiple_targets",
        take_screenshot=True,
    ) or []
    # 只识别弹窗右侧入口，避免误匹配左侧或背景元素
    min_x = 1100 * scale
    scored: list[tuple[int, int, int, int]] = []
    for cx, cy in matches:
        if cx < min_x:
            continue
        lv_num = _parse_thread_row_level(cx, cy, scale)
        click_x = round(cx - 18 * scale)
        click_y = round(cy - 45 * scale)
        scored.append((lv_num, int(cy), click_x, click_y))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [(click_x, click_y) for _, _, click_x, click_y in scored]


def EXP_luxcavation(combat_count: int = 1):
    loop_count = 30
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
            and not auto.find_element("luxcavation/exp_enter.png", threshold=0.85)
        ):
            auto.key_press("esc")
            continue
        if auto.find_element("luxcavation/exp_enter.png", threshold=0.85, take_screenshot=True):
            if level := auto.find_element("luxcavation/exp_enter.png", find_type="image_with_multiple_targets"):
                level = sorted(level, key=lambda x: x[0], reverse=True)
                scale = cfg.set_win_size / 1440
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
        if auto.click_element("home/luxcavation_assets.png"):
            continue
        if auto.find_element("home/inferno_bus_assets.png") and not auto.find_element("home/luxcavation_assets.png"):
            sleep(1)
            if not auto.find_element("home/luxcavation_assets.png"):
                auto.click_element("home/window_assets.png")
                continue
        if auto.find_element("base/renew_confirm_assets.png", model="clam") and auto.find_element(
            "home/drive_assets.png", model="normal"
        ):
            auto.click_element("base/renew_confirm_assets.png")
            from tasks.base.back_init_menu import back_init_menu

            back_init_menu()
            continue
        if auto.click_element("home/drive_assets.png"):
            sleep(0.5)
            continue
        auto.mouse_to_blank()

        loop_count -= 1
        if loop_count < 20:
            auto.model = "normal"
        if loop_count < 10:
            auto.model = "aggressive"
        if loop_count < 0:
            log.error("无法进入经验本,不能进行下一步,此次经验本无效")
            break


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
            auto.key_press("esc")
            continue

        scale = cfg.set_win_size / 1440
        # 若“选择关卡”弹窗已打开，优先处理弹窗，避免误点遮罩后面的其余卡片
        modal_open = auto.find_element("luxcavation/thread_consume.png")
        if not modal_open:
            if thread_enter := auto.click_element("luxcavation/thread_enter_up80_assets.png", click=False):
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
            if target_count > 1:
                modal_cont = _read_continuous_count(_THREAD_MODAL_CONT_ROI_REF, scale, is_roi=True)
                if modal_cont is not None and modal_cont < target_count:
                    _prepare_continuous_combat_count(
                        target_count,
                        "Thread(Modal)",
                        box_crop=_scaled_roi(_THREAD_MODAL_SHOW_ROI_REF, scale),
                        collapse_after=True,
                    )

            _scroll_thread_modal_to_bottom(scale)
            level = _collect_thread_levels(scale)
            if level:
                log.debug(f"纽本检测到 {len(level)} 个关卡入口: {level}")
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
                    level = _collect_thread_levels(scale)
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
        if auto.click_element("home/luxcavation_assets.png"):
            continue
        if auto.find_element("home/inferno_bus_assets.png") and not auto.find_element("home/luxcavation_assets.png"):
            sleep(1)
            if not auto.find_element("home/luxcavation_assets.png"):
                auto.click_element("home/window_assets.png")
                continue
        if auto.find_element("base/renew_confirm_assets.png", model="clam") and auto.find_element(
            "home/drive_assets.png", model="normal"
        ):
            auto.click_element("base/renew_confirm_assets.png")
            from tasks.base.back_init_menu import back_init_menu

            back_init_menu()
            continue
        if auto.click_element("home/drive_assets.png"):
            sleep(0.5)
            continue
        auto.mouse_to_blank()
        loop_count -= 1
        if loop_count < 20:
            auto.model = "normal"
        if loop_count < 10:
            auto.model = "aggressive"
        if loop_count < 0:
            log.error("无法进入纽本,不能进行下一步,此次纽本无效")
            break
