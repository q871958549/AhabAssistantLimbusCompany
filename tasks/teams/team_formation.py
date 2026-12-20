import os
import re
import shutil
import subprocess
from collections.abc import Callable
from math import ceil
from time import sleep
from typing import Any

import numpy as np

from module.automation import auto
from module.config import cfg
from module.decorator.decorator import begin_and_finish_time_log
from module.logger import log

WINDOWS_ORDERED_TEAM_PAGE_SWIPE_DISTANCE = 400
NAMED_TEAM_PAGE_SWIPE_DISTANCE = 385
TEAM_LIST_RESET_BOTTOM_MARGIN = 60
ORDERED_TEAM_PAGE_SIZE = 5
ORDERED_TEAM_COUNT = 40
ORDERED_TEAM_VISIBLE_ROWS = 6
ORDERED_TEAM_ROW_HEIGHT = 72.5
SIMULATOR_ORDERED_TEAM_PAGE_SWIPE_DISTANCE = 375
ORDERED_TEAM_LAST_PAGE_INDEX = (ORDERED_TEAM_COUNT - 1) // ORDERED_TEAM_PAGE_SIZE
ORDERED_TEAM_LAST_PAGE_START = ORDERED_TEAM_COUNT - ORDERED_TEAM_VISIBLE_ROWS + 1
ORDERED_TEAM_BOTTOM_PAGE_OFFSET = ORDERED_TEAM_ROW_HEIGHT / 2
ORDERED_TEAM_PAGE_SWIPE_DISTANCE = ORDERED_TEAM_ROW_HEIGHT * ORDERED_TEAM_PAGE_SIZE
ORDERED_TEAM_LAST_PAGE_SWIPE_DISTANCE = (
    (
        ORDERED_TEAM_LAST_PAGE_START
        - 1
        - (ORDERED_TEAM_LAST_PAGE_INDEX - 1) * ORDERED_TEAM_PAGE_SIZE
    )
    * ORDERED_TEAM_ROW_HEIGHT
    - ORDERED_TEAM_BOTTOM_PAGE_OFFSET
)


# 清队
def clean_team():
    scale = cfg.set_win_size / 1440
    while True:
        # 自动截图
        if auto.take_screenshot() is None:
            continue
        if auto.click_element("teams/clear_selection_confirm_assets.png"):
            break
        if (identify_position := auto.find_element("teams/identify_assets.png")) and auto.mouse_action_with_pos(
            [identify_position[0], identify_position[1] + 600 * scale]
        ):
            sleep(0.5)
            auto.take_screenshot()
            if auto.find_element("teams/clear_selection_confirm_assets.png") is None:
                break


@begin_and_finish_time_log(task_name="罪人编队")
# 编队
def team_formation(sinner_team, clear_first: bool = True):
    scale = cfg.set_win_size / 1440

    if clear_first:
        clean_team()
    while auto.take_screenshot() is None:
        continue
    if reset_team := auto.find_element("teams/identify_assets.png"):
        first_sinner = [reset_team[0] - 1800 * scale, reset_team[1] + 130 * scale]
    else:
        log.error("无法找到罪人编队的起始位置")
        return
    sleep(0.5)

    for i in range(1, 13):
        if i in sinner_team:
            sinner = sinner_team.index(i)
        else:
            return
        if sinner <= 5:
            auto.mouse_click(first_sinner[0] + 270 * sinner * scale, first_sinner[1])
        else:
            auto.mouse_click(
                first_sinner[0] + 270 * (sinner - 6) * scale,
                first_sinner[1] + 500 * scale,
            )
        sleep(cfg.mouse_action_interval)


def _ordered_team_page_swipe_distance(page_index=None):
    if not cfg.simulator:
        return WINDOWS_ORDERED_TEAM_PAGE_SWIPE_DISTANCE
    if getattr(cfg, "simulator_type", 10) == 0:
        if page_index == ORDERED_TEAM_LAST_PAGE_INDEX:
            return ORDERED_TEAM_LAST_PAGE_SWIPE_DISTANCE
        return ORDERED_TEAM_PAGE_SWIPE_DISTANCE
    return SIMULATOR_ORDERED_TEAM_PAGE_SWIPE_DISTANCE


def _team_list_reset_swipe_distance(start_y, window_height, scale):
    """Return a downward reset distance whose endpoint stays inside the client."""
    return max(0, window_height - start_y - TEAM_LIST_RESET_BOTTOM_MARGIN * scale)


def _team_list_reset_swipe_count(reset_distance, scale):
    """Return enough reset swipes to cover all 40 rows from the bottom."""
    scroll_extent = (
        (ORDERED_TEAM_LAST_PAGE_START - 1) * ORDERED_TEAM_ROW_HEIGHT
        - ORDERED_TEAM_BOTTOM_PAGE_OFFSET
    ) * scale
    return ceil(scroll_extent / max(reset_distance, 1))


def _ordered_team_location(num):
    page_count = (num - 1) // ORDERED_TEAM_PAGE_SIZE
    logical_page_start = page_count * ORDERED_TEAM_PAGE_SIZE + 1
    visible_page_start = min(logical_page_start, ORDERED_TEAM_LAST_PAGE_START)
    return page_count, num - visible_page_start


def _ordered_team_click_offset(page_count, team_order):
    offset = ORDERED_TEAM_ROW_HEIGHT * team_order
    if page_count == ORDERED_TEAM_LAST_PAGE_INDEX:
        offset += ORDERED_TEAM_BOTTOM_PAGE_OFFSET
    return offset


_TEAM_LABEL_PATTERN_TMPL = r"(?:编队|TEAMS|TFAMS)\s*#\s*{num}(?!\d)"
_SLOT_NUMBER_RE = re.compile(r"(?:编队|TEAMS|TFAMS)\s*#\s*(\d+)\b", re.IGNORECASE)
_RESET_PROBE_MAX_DISTANCE = 200


class _TopListAnchor:
    """会话内缓存已确认的编队列表顶部特征，避免改名编队每场重复复位拖拽。"""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.scale: float | None = None
        self.top_texts: list[str] = []
        self.top_strip: np.ndarray | None = None

    def record(self, texts, top_strip, scale: float) -> None:
        normalized = [str(t).strip() for t in (texts or []) if str(t).strip()][:3]
        has_rich_pixels = top_strip is not None and float(np.std(top_strip)) > 5.0
        if not normalized and not has_rich_pixels:
            return
        self.scale = scale
        self.top_texts = normalized
        self.top_strip = top_strip if has_rich_pixels else None

    def matches(self, texts, top_strip, scale: float) -> bool:
        if self.scale != scale:
            return False
        if isinstance(texts, list):
            normalized = [str(t).strip() for t in texts if str(t).strip()]
            if normalized and self.top_texts:
                check_n = min(len(normalized), len(self.top_texts), 2)
                return normalized[:check_n] == self.top_texts[:check_n]
            if normalized:
                return False
        return _frames_similar(self.top_strip, top_strip, threshold=4.0)


_TOP_LIST_ANCHOR = _TopListAnchor()


def clear_team_list_anchor() -> None:
    """清空编队顶部位置缓存（供测试或列表变更重置使用）。"""
    _TOP_LIST_ANCHOR.reset()


def _team_dropdown_crop(position, scale, screenshot=None):
    shot = screenshot if screenshot is not None else getattr(auto, "screenshot", None)
    x1 = max(0, int(round(position[0] - 220 * scale)))
    y1 = max(0, int(round(position[1] + 30 * scale)))
    x2 = int(round(position[0] + 180 * scale))
    y2 = int(round(position[1] + 475 * scale))
    size = getattr(shot, "size", None)
    if size:
        x2 = min(size[0], x2)
        y2 = min(size[1], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _top_rows_inner_crop(first_position, scale, screenshot=None):
    shot = screenshot if screenshot is not None else getattr(auto, "screenshot", None)
    x1 = max(0, int(round(first_position[0] - 110 * scale)))
    y1 = max(0, int(round(first_position[1] - 18 * scale)))
    x2 = int(round(first_position[0] + 110 * scale))
    y2 = int(round(first_position[1] + (ORDERED_TEAM_ROW_HEIGHT + 18) * scale))
    size = getattr(shot, "size", None)
    if size:
        x2 = min(size[0], x2)
        y2 = min(size[1], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _crop_gray_array(screenshot, crop_box):
    if screenshot is None or crop_box is None or not hasattr(screenshot, "crop"):
        return None
    cropped = screenshot.crop(crop_box)
    if hasattr(cropped, "convert"):
        cropped = cropped.convert("L")
    return np.asarray(cropped, dtype=np.int16)


def _top_rows_inner_array(first_position, scale, screenshot=None):
    shot = screenshot if screenshot is not None else getattr(auto, "screenshot", None)
    return _crop_gray_array(shot, _top_rows_inner_crop(first_position, scale, shot))


def _frames_similar(prev_arr, curr_arr, threshold=2.5) -> bool:
    if prev_arr is None or curr_arr is None or prev_arr.shape != curr_arr.shape:
        return False
    return float(np.mean(np.abs(prev_arr - curr_arr))) < threshold


def _ocr_dropdown_texts(list_bbox):
    if list_bbox is None:
        return None
    result = auto.find_text_element("", my_crop=list_bbox, only_text=True)
    return result if isinstance(result, list) else None


def _extract_slot_number(text: str) -> int | None:
    match = _SLOT_NUMBER_RE.search(str(text))
    return int(match.group(1)) if match else None


def _texts_prove_top_page(texts) -> bool:
    """判断可见列表行是否可确认已位于顶部（兼容首位队伍改名或跳过序号）。"""
    if not isinstance(texts, list):
        return False
    rows = [str(t).strip() for t in texts if str(t).strip()]
    if not rows:
        return False
    slots = [_extract_slot_number(row) for row in rows]
    if slots[0] == 1:
        return True
    if slots[0] is not None and slots[0] >= 2:
        return False
    if len(slots) >= 2:
        if slots[1] == 2:
            return True
        if slots[1] == 3 and (len(slots) < 3 or slots[2] in (None, 4)):
            return True
    return False


def _configured_team_remarks(num: int) -> list[str]:
    config_obj = getattr(cfg, "config", None)
    teams = getattr(config_obj, "teams", None)
    if not isinstance(teams, dict):
        return []
    remarks: list[str] = []
    for team_setting in teams.values():
        if getattr(team_setting, "team_number", None) != num:
            continue
        remark = getattr(team_setting, "remark_name", None)
        if isinstance(remark, str) and remark.strip() and remark.strip() not in remarks:
            remarks.append(remark.strip())
    return remarks


def _find_team_label_pos(num, list_bbox, texts=None):
    if list_bbox is None:
        return None
    if texts is None:
        texts = _ocr_dropdown_texts(list_bbox)
    remarks = _configured_team_remarks(num)
    pattern = re.compile(_TEAM_LABEL_PATTERN_TMPL.format(num=num), re.IGNORECASE)

    matched_remark = None
    matched_default = False
    if isinstance(texts, list):
        stripped_rows = [str(t).strip() for t in texts if str(t).strip()]
        for remark in remarks:
            if any(row.lower() == remark.lower() for row in stripped_rows):
                matched_remark = remark
                break
        matched_default = any(pattern.search(row) for row in stripped_rows)
        if not matched_remark and not matched_default:
            return None

    if matched_remark:
        pos = auto.find_language_text(matched_remark, matched_remark, my_crop=list_bbox)
        if pos:
            return (pos[0] + list_bbox[0], pos[1] + list_bbox[1])

    pos = auto.find_language_text(
        f"编队#{num}",
        [f"TEAMS #{num}", f"TEAMS#{num}", f"TFAMS #{num}", f"TFAMS#{num}"],
        my_crop=list_bbox,
    )
    if pos:
        return (pos[0] + list_bbox[0], pos[1] + list_bbox[1])
    return None


def _is_at_top_page(texts, first_position, scale, screenshot) -> bool:
    top_strip = _top_rows_inner_array(first_position, scale, screenshot)
    if _TOP_LIST_ANCHOR.matches(texts, top_strip, scale):
        return True
    if _texts_prove_top_page(texts):
        _TOP_LIST_ANCHOR.record(texts, top_strip, scale)
        return True
    return False


def _reset_list_to_top(my_position, first_position, list_bbox, scale) -> tuple[list[str] | None, bool]:
    """未确认在顶部时先温和试探一次，仅当列表确实发生滚动时才继续大跨度复位。"""
    reset_distance = _team_list_reset_swipe_distance(my_position[1], cfg.set_win_size, scale)
    reset_swipe_count = _team_list_reset_swipe_count(reset_distance, scale)
    probe_distance = min(reset_distance, round(_RESET_PROBE_MAX_DISTANCE * scale))
    prev_crop = _crop_gray_array(auto.screenshot, list_bbox)
    texts = None
    moved = False

    max_attempts = reset_swipe_count + (1 if probe_distance < reset_distance else 0)
    for attempt in range(max_attempts):
        swipe_dy = probe_distance if attempt == 0 else reset_distance
        auto.mouse_swipe_for_team_scroll(
            my_position[0], my_position[1], dy=swipe_dy, duration=0.18 if attempt == 0 else 0.22
        )
        sleep(0.2)
        while auto.take_screenshot() is None:
            continue
        texts = _ocr_dropdown_texts(list_bbox)
        top_strip = _top_rows_inner_array(first_position, scale, auto.screenshot)
        if _TOP_LIST_ANCHOR.matches(texts, top_strip, scale) or _texts_prove_top_page(texts):
            _TOP_LIST_ANCHOR.record(texts, top_strip, scale)
            moved = True
            break
        curr_crop = _crop_gray_array(auto.screenshot, list_bbox)
        if _frames_similar(prev_crop, curr_crop):
            _TOP_LIST_ANCHOR.record(texts, top_strip, scale)
            break
        moved = True
        prev_crop = curr_crop

    if moved:
        sleep(0.2)
    return texts, moved


@begin_and_finish_time_log(task_name="寻找队伍")
# 找队
def _verified_top_rows(texts):
    rows = ["".join(str(t).split()) for t in (texts or [])]
    if len(rows) < 5 or not all(rows[:5]) or len(set(rows[:5])) != 5:
        return None
    numbers = [_extract_slot_number(t) for t in rows[:5]]
    # Two renamed rows and a deleted slot shift the first visible default number.
    if numbers in ([None, None, 4, 5, 6], [None, None, 3, 4, 5], [1, 2, 3, 4, 5]):
        return rows[:5]
    return None


def _select_managed_row(num, position):
    """Require a repeatable top anchor, then match the selected header. No drag-distance guesses."""
    x, y = map(round, position)
    box = _team_dropdown_crop(position, 1, auto.screenshot)
    if not box or not auto.find_element("teams/team_code_assets.png"):
        return False
    scroll = getattr(auto.input_handler, "mouse_scroll_at", None)
    if not callable(scroll):
        return False
    scroll(x, y + 245, 16)
    sleep(1.1)
    if auto.take_screenshot() is None:
        return False
    rows = _verified_top_rows(_ocr_dropdown_texts(box))
    if not rows or auto.take_screenshot() is None or rows != _verified_top_rows(_ocr_dropdown_texts(box)):
        return False
    auto.mouse_click(x, round(y + 70 + ORDERED_TEAM_ROW_HEIGHT * (num - 1)))
    sleep(.75)
    for _ in range(2):
        if (auto.take_screenshot() is None or not auto.find_element("teams/identify_assets.png")
                or not auto.find_element("teams/team_code_assets.png")):
            return False
        header = auto.find_text_element("", my_crop=(400, 210, 960, 290), only_text=True)
        if not isinstance(header, list) or "".join("".join(header).split()) != rows[num - 1]:
            return False
    return True


def select_battle_team(num):
    scale = cfg.set_win_size / 1440
    my_position = [0, 150 * scale]
    find = False
    while auto.take_screenshot() is None:
        continue
    if auto.find_element("home/first_prompt_assets.png", model="clam", threshold=0.9):
        if back_button := auto.click_element("home/back_assets.png", model="normal"):
            auto.mouse_click(back_button[0], back_button[1])
        elif back_button := auto.click_element("home/back2_assets.png", model="normal"):
            auto.mouse_click(back_button[0], back_button[1])
    if identify_position := auto.find_element("teams/identify_assets.png", take_screenshot=True):
        position = [identify_position[0] - 2150 * scale, identify_position[1] + 215 * scale]
        if (num in (2, 3) and scale == 1 and cfg.select_team_by_order
                and os.getenv("AALC_ISOLATED_DISPLAY") and hasattr(auto, "input_handler")):
            return _select_managed_row(num, position)
        auto.mouse_click_blank()
        my_position[0] += position[0]
        my_position[1] += position[1]
        auto.mouse_click(my_position[0], my_position[1])
        sleep(0.35)
        while auto.take_screenshot() is None:
            continue
        first_position = [position[0], position[1] + 70 * scale]
        list_bbox = _team_dropdown_crop(position, scale, auto.screenshot)
        texts = _ocr_dropdown_texts(list_bbox)

        if not cfg.select_team_by_order:
            if team_pos := _find_team_label_pos(num, list_bbox, texts=texts):
                auto.mouse_action_with_pos(team_pos, offset=False)
                log.info(f"成功找到队伍 # {num}")
                sleep(0.5)
                return True

        if not _is_at_top_page(texts, first_position, scale, auto.screenshot):
            texts, _ = _reset_list_to_top(my_position, first_position, list_bbox, scale)

        if cfg.select_team_by_order:
            team_range, team_order = _ordered_team_location(num)
            for page_index in range(1, team_range + 1):
                ordered_page_distance = _ordered_team_page_swipe_distance(page_index)
                auto.mouse_swipe_for_team_scroll(
                    first_position[0],
                    first_position[1] + 375 * scale,
                    dy=-ordered_page_distance * scale,
                    duration=0.25,
                )
                sleep(0.45)
            auto.mouse_click(
                first_position[0],
                first_position[1]
                + _ordered_team_click_offset(team_range, team_order) * scale,
            )
            log.info(f"成功找到队伍 # {num}")
            sleep(0.5)
            return True
        else:
            search_bbox = list_bbox or (0, 0, position[0] + 130 * scale, position[1] + 600 * scale)
            for page_idx in range(10):
                if page_idx > 0:
                    while auto.take_screenshot() is None:
                        continue
                    texts = _ocr_dropdown_texts(search_bbox)
                if team_pos := _find_team_label_pos(num, search_bbox, texts=texts):
                    auto.mouse_action_with_pos(team_pos, offset=False)
                    find = True
                    break
                prev_crop = _crop_gray_array(auto.screenshot, search_bbox)
                auto.mouse_swipe_for_team_scroll(
                    first_position[0],
                    first_position[1] + 375 * scale,
                    dy=-NAMED_TEAM_PAGE_SWIPE_DISTANCE * scale,
                    duration=0.25,
                )
                sleep(0.45)
                while auto.take_screenshot() is None:
                    continue
                curr_crop = _crop_gray_array(auto.screenshot, search_bbox)
                if _frames_similar(prev_crop, curr_crop):
                    break
            if find:
                msg = f"成功找到队伍 # {num}"
                log.info(msg)
                sleep(0.5)
                return True
            else:
                auto.mouse_click_blank()
                log.warning(
                    f"找不到队伍 # {num}（若已修改游戏内编队名称，请在“设置 -> 选择队伍方式”中切换为“使用队伍序号”，或为该队伍设置备注名）"
                )
                return False


def deal_with_spills():
    import cv2
    import numpy as np

    from module.ocr import ocr
    from utils.image_utils import ImageUtils

    scale = cfg.set_win_size / 1440
    sinner_nums_bbox = ImageUtils.get_bbox(ImageUtils.load_image("battle/normal_to_battle_assets.png"))
    sinner_nums_bbox = (
        sinner_nums_bbox[0],
        sinner_nums_bbox[1] - 115 * scale,
        sinner_nums_bbox[2],
        sinner_nums_bbox[3] - 115 * scale,
    )
    sc = ImageUtils.crop(np.array(auto.screenshot), sinner_nums_bbox)
    sc = cv2.bitwise_not(sc)
    mask = cv2.inRange(sc, 220, 255)
    mask = cv2.bitwise_not(mask)
    background = np.zeros((300, 300), dtype=np.uint8)
    h, w = mask.shape[:2]
    y_off = (300 - h) // 2
    x_off = (300 - w) // 2
    background[y_off : y_off + h, x_off : x_off + w] = mask
    try:
        result = ocr.run(background)
        ocr_result = [result.txts[i] for i in range(len(result.txts))]
        ocr_result = "".join(ocr_result)
        log.debug(f"对于配队人数OCR得到：{ocr_result}")
        if "/" in ocr_result:
            result = ocr_result.split("/")
            result = [i.strip() for i in result]
            import re

            now = int(re.sub(r"\D", "", result[-2]))
            max = int(re.sub(r"\D", "", result[-1]))
            if now > max:
                all_selected = auto.find_element("teams/selected.png", find_type="image_with_multiple_targets")
                kernel = np.ones((3, 3), np.uint8)
                for selected in all_selected:
                    try:
                        order_bbox = (
                            selected[0] - 40 * scale,
                            selected[1] - 120 * scale,
                            selected[0] + 40 * scale,
                            selected[1] - 30 * scale,
                        )
                        sc2 = ImageUtils.crop(np.array(auto.screenshot), order_bbox)
                        background2 = np.zeros((300, 300), dtype=np.uint8)
                        h, w = sc2.shape[:2]
                        y_off = (300 - h) // 2
                        x_off = (300 - w) // 2
                        background2[y_off : y_off + h, x_off : x_off + w] = sc2
                        result = ocr.run(background2)
                        ocr_result = [result.txts[i] for i in range(len(result.txts))]
                        ocr_result = "".join(ocr_result)
                        if ocr_result == "G":
                            ocr_result = "6"
                        if int(ocr_result) == 1:
                            # 再腐蚀 3 次
                            background2 = cv2.erode(background2, kernel, iterations=3)
                            # 再膨胀 2 次
                            background2 = cv2.dilate(background2, kernel, iterations=2)
                            result = ocr.run(background2)
                            ocr_result = [result.txts[i] for i in range(len(result.txts))]
                            ocr_result = "".join(ocr_result)
                        if int(ocr_result) > max:
                            auto.mouse_click(selected[0], selected[1])
                    except Exception:
                        continue
    except Exception:
        pass


@begin_and_finish_time_log(task_name="检查队伍剩余战斗力")
def check_team():
    # 至少还有5人可以战斗
    sinner_nums = [f"{a}/{b}" for b in range(5, 10) for a in range(5, b + 1)]
    if auto.find_element(sinner_nums, find_type="text"):
        return True
    else:
        return False


def _dismiss_team_code_modal() -> None:
    """Best-effort close of any open team-code modal back to the Team Formation screen."""
    for _ in range(3):
        shot = auto.take_screenshot()
        if auto.find_element("teams/team_code_assets.png"):
            break
        if auto.click_element("teams/team_code_cancel_button_assets.png"):
            sleep(0.4)
            continue
        close_pos = _find_close_team_code_button(shot)
        if close_pos is not None:
            auto.mouse_click(close_pos[0], close_pos[1])
            sleep(0.5)
            continue
        if hasattr(auto, "key_press"):
            auto.key_press("esc")
        sleep(0.5)


def _save_load_code_diag() -> None:
    """Save best-effort diagnostic frame when loading a team code fails."""
    try:
        shot = getattr(auto, "screenshot", None) or auto.take_screenshot()
        if shot is not None and hasattr(shot, "save"):
            diag_path = os.path.join("logs", "ops", "load_code_diag.png")
            os.makedirs(os.path.dirname(diag_path), exist_ok=True)
            shot.save(diag_path)
    except Exception:
        pass


@begin_and_finish_time_log(task_name="加载编队码")
def load_team_code_in_game(team_code: str, *, isolated_display: str | None = None) -> bool:
    """在游戏中加载编队码

    Args:
        team_code: 编队码字符串

    Returns:
        成功返回 True，失败返回 False
    """
    # 验证当前在队伍选择界面
    if not (
        auto.find_element("teams/team_code_assets.png")
        or auto.find_element("mirror/road_to_mir/select_team_confirm_assets.png")
    ):
        log.warning("未在队伍选择界面，跳过编队码加载")
        return False

    # 最多重试3次
    max_retries = 1 if isolated_display else 3
    for _ in range(1, max_retries + 1):
        while auto.take_screenshot() is None:
            continue

        if not auto.click_element("teams/team_code_assets.png"):
            continue
        sleep(0.8)

        shot = auto.take_screenshot()
        clicked_load = bool(auto.click_element("teams/load_team_code_button_assets.png"))
        if not clicked_load:
            load_pos = _find_load_team_code_button(shot)
            if load_pos is not None:
                auto.mouse_click(load_pos[0], load_pos[1])
                clicked_load = True
        if not clicked_load:
            _dismiss_team_code_modal()
            continue
        sleep(0.8)

        shot = auto.take_screenshot()
        input_open = bool(
            auto.find_element("teams/team_code_cancel_button_assets.png")
            or _find_close_team_code_button(shot)
            or _find_confirm_team_code_button(shot)
        )
        if not input_open:
            _dismiss_team_code_modal()
            continue

        if isolated_display:
            if not _paste_isolated_code(team_code, isolated_display):
                _dismiss_team_code_modal()
                return False
        else:
            auto.input_text(team_code)
        sleep(0.5)

        for _ in range(3):
            if auto.click_element("teams/team_code_confirm_button_assets.png", take_screenshot=True):
                sleep(0.8)
                continue
            shot = getattr(auto, "screenshot", None)
            confirm_pos = _find_confirm_team_code_button(shot)
            if confirm_pos is not None:
                auto.mouse_click(confirm_pos[0], confirm_pos[1])
                sleep(0.8)
            else:
                break

        if auto.find_element("teams/team_code_assets.png", take_screenshot=True):
            return True
        _save_load_code_diag()
        _dismiss_team_code_modal()

    _save_load_code_diag()
    _dismiss_team_code_modal()
    log.warning(f"加载编队码失败，已尝试{max_retries}次")
    return False


_COPY_FORBIDDEN_WORDS = ("加载", "载入", "load", "取消", "cancel", "关闭", "close", "放弃", "abandon", "删除", "delete", "重置", "reset")
_COPY_PREFERRED_WORDS = ("复制编队码", "复制队伍码", "copyloadout", "copycode")
_CLOSE_FORBIDDEN_WORDS = ("放弃", "abandon", "删除", "delete", "重置", "reset", "加载", "载入", "load", "复制", "copy")
_CLOSE_LABELS = ("关闭", "close", "取消", "cancel")
_CLOSE_PREFERRED_WORDS = ("关闭", "close")
_LOAD_LABELS = ("载入编队码", "加载编队码", "loadloadout", "loadcode", "载入", "加载", "load")
_LOAD_FORBIDDEN_WORDS = ("复制", "copy", "关闭", "close", "取消", "cancel", "放弃", "abandon", "删除", "delete", "重置", "reset")
_CONFIRM_LABELS = ("确认", "确定", "载入", "加载", "confirm", "ok", "load")
_CONFIRM_FORBIDDEN_WORDS = ("取消", "cancel", "关闭", "close", "放弃", "abandon", "复制", "copy", "删除", "delete", "重置", "reset")


def _read_x11_clipboard(display: str) -> str | None:
    """Best-effort read of the isolated X11 clipboard without touching host desktop."""
    if not shutil.which("xclip"):
        return None
    try:
        proc = subprocess.run(
            ["xclip", "-o", "-selection", "clipboard"],
            env={**os.environ, "DISPLAY": display},
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


def _clear_isolated_x11_clipboard(display: str) -> None:
    """Clear only an isolated X11 clipboard (never host :0) before clicking Copy."""
    if not display or display == ":0" or not shutil.which("xclip"):
        return
    try:
        # Avoid capturing pipes so the background clipboard selection owner never blocks wait().
        subprocess.run(
            ["xclip", "-i", "-selection", "clipboard"],
            input=b"",
            env={**os.environ, "DISPLAY": display},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=False,
        )
    except Exception:
        pass


def _ocr_text_centers(screenshot: Any) -> tuple[int, int, list[tuple[str, float, float]]] | None:
    """Run OCR once and return normalized lowercase text boxes with center coordinates."""
    if screenshot is None:
        return None
    try:
        from module.ocr import ocr

        frame = np.asarray(screenshot.convert("RGB")) if hasattr(screenshot, "convert") else np.asarray(screenshot)
        if frame.ndim < 2:
            return None
        h, w = frame.shape[:2]
        res = ocr.run(frame)
    except Exception:
        return None

    raw_txts = getattr(res, "txts", None)
    raw_boxes = getattr(res, "boxes", None)
    if raw_txts is None or raw_boxes is None:
        return None
    items: list[tuple[str, float, float]] = []
    for txt, box in zip(raw_txts, raw_boxes):
        cleaned = "".join(str(txt).split()).lower()
        if not cleaned:
            continue
        try:
            pts = np.asarray(box, dtype=float)
            cx = float(pts[:, 0].mean())
            cy = float(pts[:, 1].mean())
        except Exception:
            continue
        items.append((cleaned, cx, cy))
    return w, h, items


def _find_modal_ocr_button(
    screenshot: Any,
    *,
    include_any: tuple[str, ...],
    prefer_any: tuple[str, ...],
    forbid_any: tuple[str, ...],
    x_bounds: tuple[float, float] = (0.15, 0.85),
    y_bounds: tuple[float, float] = (0.15, 0.85),
) -> tuple[int, int] | None:
    """Locate a modal action button inside bounded screen ratios via OCR."""
    parsed = _ocr_text_centers(screenshot)
    if parsed is None:
        return None
    w, h, items = parsed
    candidates: list[tuple[int, int, int]] = []
    for lowered, cx, cy in items:
        if any(bad in lowered for bad in forbid_any):
            continue
        if not any(tok in lowered for tok in include_any):
            continue
        if not (x_bounds[0] * w <= cx <= x_bounds[1] * w and y_bounds[0] * h <= cy <= y_bounds[1] * h):
            continue
        prio = 2 if any(pref in lowered for pref in prefer_any) else 1
        candidates.append((prio, round(cx), round(cy)))

    if not candidates:
        return None
    candidates.sort(key=lambda item: -item[0])
    _, best_x, best_y = candidates[0]
    return best_x, best_y


def _find_copy_team_code_button(screenshot: Any) -> tuple[int, int] | None:
    """Locate the Copy Loadout Code button inside the center team-code dialog via OCR."""
    return _find_modal_ocr_button(
        screenshot,
        include_any=("复制", "copy"),
        prefer_any=_COPY_PREFERRED_WORDS,
        forbid_any=_COPY_FORBIDDEN_WORDS,
    )


def _find_load_team_code_button(screenshot: Any) -> tuple[int, int] | None:
    """Locate the Load Loadout Code button inside the center team-code dialog via OCR."""
    return _find_modal_ocr_button(
        screenshot,
        include_any=_LOAD_LABELS,
        prefer_any=("载入编队码", "加载编队码", "loadloadout", "loadcode"),
        forbid_any=_LOAD_FORBIDDEN_WORDS,
    )


def _find_confirm_team_code_button(screenshot: Any) -> tuple[int, int] | None:
    """Locate the Confirm/Load button inside the lower-center team-code input dialog via OCR."""
    return _find_modal_ocr_button(
        screenshot,
        include_any=_CONFIRM_LABELS,
        prefer_any=("确认", "确定", "confirm", "ok"),
        forbid_any=_CONFIRM_FORBIDDEN_WORDS,
        x_bounds=(0.25, 0.85),
        y_bounds=(0.50, 0.85),
    )


def _find_close_team_code_button(screenshot: Any) -> tuple[int, int] | None:
    """Locate the Close/Cancel button inside the lower-center team-code modal via OCR."""
    return _find_modal_ocr_button(
        screenshot,
        include_any=_CLOSE_LABELS,
        prefer_any=_CLOSE_PREFERRED_WORDS,
        forbid_any=_CLOSE_FORBIDDEN_WORDS,
        x_bounds=(0.25, 0.75),
        y_bounds=(0.55, 0.85),
    )


@begin_and_finish_time_log(task_name="采集编队码")
def capture_team_code_in_game(
    display: str | None = None,
    *,
    clipboard_reader: Callable[[str], str | None] | None = None,
    copy_button_finder: Callable[[Any], tuple[int, int] | None] | None = None,
) -> str | None:
    """On the team selection screen, OCR-locate Copy Code, validate via parse_team_code, and close."""
    try:
        from module.expert.team_data import parse_team_code

        if not (
            auto.find_element("teams/team_code_assets.png")
            or auto.find_element("mirror/road_to_mir/select_team_confirm_assets.png")
        ):
            log.warning("未在队伍选择界面，跳过编队码采集")
            return None

        target_display = display or os.environ.get("AALC_ISOLATED_DISPLAY") or os.environ.get("DISPLAY") or ":2"
        reader = clipboard_reader or _read_x11_clipboard
        finder = copy_button_finder or _find_copy_team_code_button

        if clipboard_reader is None:
            _clear_isolated_x11_clipboard(target_display)
        before_clip = reader(target_display)
        before_valid = bool(before_clip and parse_team_code(before_clip) is not None)

        if not auto.click_element("teams/team_code_assets.png"):
            log.warning("未能点击队伍代码入口按钮，跳过编队码采集")
            return None

        try:
            sleep(0.8)
            shot = auto.take_screenshot()
            copy_pos = finder(shot)
            if copy_pos is None:
                log.warning("未识别到编队码弹窗内的复制按钮，安全关闭弹窗")
                return None

            auto.mouse_click(copy_pos[0], copy_pos[1])
            for attempt in range(3):
                sleep(0.6 if attempt == 0 else 0.3)
                raw = reader(target_display)
                if not raw:
                    continue
                if before_valid and raw == before_clip:
                    continue
                if parse_team_code(raw) is not None:
                    return "".join(raw.split())
            log.warning("剪贴板中未获取到有效的 560 位编队码")
            return None
        finally:
            _dismiss_team_code_modal()
    except Exception as exc:
        log.warning(f"自动采集编队码异常（已忽略）: {exc}")
        return None


_SINNER_GRID_ROI_REF = (380, 200, 2120, 1180)
_SINNER_COUNT_FALLBACK_ROI_REF = (2109, 964, 2477, 1111)
_SINNER_COUNT_FRACTION_RE = re.compile(r"(?<![\d.+-])(\d{0,2})\s*/\s*(\d{1,2})(?![\d.])")


def _clamp_roi(roi, screenshot=None) -> tuple[int, int, int, int] | None:
    x1 = max(0, int(round(roi[0])))
    y1 = max(0, int(round(roi[1])))
    x2 = int(round(roi[2]))
    y2 = int(round(roi[3]))
    shot = screenshot if screenshot is not None else getattr(auto, "screenshot", None)
    size = getattr(shot, "size", None)
    if size:
        x2 = min(size[0], x2)
        y2 = min(size[1], y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def normalize_sinner_order(raw_order) -> list[int]:
    """标准化 12 罪人出战顺序，保留正序相对优先级并压缩为连续 1..k。"""
    if not isinstance(raw_order, (list, tuple)) or len(raw_order) != 12:
        return [0] * 12
    cleaned: list[int] = []
    for item in raw_order:
        if isinstance(item, bool):
            return [0] * 12
        try:
            val = int(item)
        except (TypeError, ValueError):
            return [0] * 12
        cleaned.append(max(0, val))

    indexed = sorted(
        ((val, idx) for idx, val in enumerate(cleaned) if val > 0),
        key=lambda pair: (pair[0], pair[1]),
    )
    normalized = [0] * 12
    for rank, (_, idx) in enumerate(indexed, start=1):
        normalized[idx] = rank
    return normalized


def find_matching_mirror_sinner_order(team_number: int) -> tuple[list[int] | None, str | None]:
    """从镜牢队伍配置中查找同编号且已配置出战顺序的队伍，优先返回已启用的队伍。"""
    config_obj = getattr(cfg, "config", None)
    teams = getattr(config_obj, "teams", None)
    if not isinstance(teams, dict):
        return None, None

    selected_flags = getattr(cfg, "teams_be_select", []) or []
    candidates: list[tuple[bool, int, str, list[int]]] = []
    for key, team_setting in teams.items():
        if getattr(team_setting, "team_number", None) != team_number:
            continue
        order = normalize_sinner_order(getattr(team_setting, "sinner_order", None))
        if not any(order):
            continue
        key_str = str(key)
        key_num = int(key_str) if key_str.isdigit() else 999
        enabled = 1 <= key_num <= len(selected_flags) and bool(selected_flags[key_num - 1])
        candidates.append((not enabled, key_num, key_str, order))

    if not candidates:
        return None, None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, matched_key, matched_order = candidates[0]
    return matched_order, matched_key


def resolve_daily_sinner_order(
    team_number: int, max_sinners: int | None = None
) -> tuple[list[int], str]:
    """解析日常任务应使用的 12 罪人出战顺序：日常自定义 > 镜牢同编号队伍 > 默认顺选。"""
    raw_daily = getattr(cfg, "daily_sinner_order", None)
    if raw_daily is None:
        raw_daily = cfg.get_value("daily_sinner_order", [0] * 12)
    daily_order = normalize_sinner_order(raw_daily)
    if any(daily_order):
        return daily_order, "daily"

    mirror_order, mirror_key = find_matching_mirror_sinner_order(team_number)
    if mirror_order is not None and mirror_key is not None:
        return mirror_order, f"mirror:{mirror_key}"

    cap = max(1, min(12, int(max_sinners))) if isinstance(max_sinners, int) and max_sinners > 0 else 12
    fallback_order = [idx + 1 if idx < cap else 0 for idx in range(12)]
    return fallback_order, "fallback"


def _parse_sinner_count_texts(texts) -> tuple[int | None, int | None]:
    """解析“参战人数 X/Y”；若红色 0 被灰度丢字仅识别出 '/12'，返回 (0, 12)。"""
    if not isinstance(texts, list):
        return None, None
    joined = " ".join(str(item) for item in texts if item is not None)
    match = _SINNER_COUNT_FRACTION_RE.search(joined)
    if joined.count("/") != 1 or not match:
        return None, None
    # Overlapping OCR boxes can repeat the numerator ("2/12", "2").
    # A different number ("12", "2/1", "12") or a fragment next to
    # "/1" cannot establish either the party size or an empty selection.
    extra = re.findall(r"\d+", joined[:match.start()] + " " + joined[match.end():])
    if extra and extra != [match[1]]:
        return None, None
    count, limit = int(match[1] or 0), int(match[2])
    return (count, limit) if 1 <= limit <= 12 and count <= limit else (None, None)


def read_battle_sinner_counts(scale: float) -> tuple[int | None, int | None]:
    """OCR 读取备战界面右下角参战人数 (current_count, max_count)。"""
    from utils.image_utils import ImageUtils

    roi = None
    anchor_img = ImageUtils.load_image("battle/normal_to_battle_assets.png")
    if anchor_img is not None:
        anchor_bbox = ImageUtils.get_bbox(anchor_img)
        if anchor_bbox:
            roi = _clamp_roi(
                (
                    # Leave enough space for the detector to keep both
                    # digits of a twelve-person limit in the same box.
                    anchor_bbox[0] - 50 * scale,
                    anchor_bbox[1] - 165 * scale,
                    anchor_bbox[2] + 50 * scale,
                    anchor_bbox[1] - 18 * scale,
                )
            )
    if roi is None:
        roi = _clamp_roi(tuple(coord * scale for coord in _SINNER_COUNT_FALLBACK_ROI_REF))
    if roi is None:
        return None, None
    texts = auto.find_text_element("", my_crop=roi, only_text=True)
    return _parse_sinner_count_texts(texts)


def dismiss_no_sinner_popup(take_screenshot: bool = False) -> bool:
    """检测并关闭“没有指定编队顺序的罪人”提示弹窗。"""
    if take_screenshot or getattr(auto, "screenshot", None) is None:
        if auto.take_screenshot() is None:
            return False
    if auto.find_element("teams/none_sinner_assets.png", model="clam"):
        auto.click_element("teams/none_sinner_assets.png", model="clam")
    elif auto.find_element("battle/select_none_assets.png", model="normal"):
        auto.mouse_click_blank()
    else:
        return False
    sleep(0.4)
    auto.take_screenshot()
    return True


def _find_selected_badges(scale: float) -> list:
    grid_roi = _clamp_roi(tuple(coord * scale for coord in _SINNER_GRID_ROI_REF))
    return (
        auto.find_element(
            "teams/selected.png",
            find_type="image_with_multiple_targets",
            threshold=0.82,
            my_crop=grid_roi,
        )
        or []
    )


def _map_selected_matches_to_slots(matches, identify_pos, scale: float) -> set[int]:
    """将 teams/selected.png 的屏幕坐标映射为 0..11 号罪人卡片槽位索引。"""
    if not matches or not identify_pos:
        return set()
    first_x = identify_pos[0] - 1800 * scale
    first_y = identify_pos[1] + 130 * scale
    col_step = 270 * scale
    row_step = 500 * scale
    slots: set[int] = set()
    for match in matches:
        mx, my = match[0], match[1]
        col = round((mx - first_x) / col_step)
        row = round((my - first_y) / row_step)
        if not (0 <= col <= 5 and 0 <= row <= 1):
            continue
        if abs(mx - (first_x + col * col_step)) <= 130 * scale and abs(my - (first_y + row * row_step)) <= 200 * scale:
            slots.add(row * 6 + col)
    return slots


def _expected_frontline_slots(sinner_order: list[int], target_count: int) -> set[int]:
    """返回前线主战位（1..7 名，对应游戏金色 SELECTED 丝带）期望占用的卡片槽位。"""
    limit = min(7, max(0, target_count))
    return {idx for idx, val in enumerate(sinner_order) if 1 <= val <= limit}


def _get_explicit_daily_sinner_order() -> list[int] | None:
    """仅当用户显式配置了日常出战顺序（非全 0）时返回标准化列表，否则返回 None。"""
    raw_daily = getattr(cfg, "daily_sinner_order", None)
    if raw_daily is None:
        raw_daily = cfg.get_value("daily_sinner_order", [0] * 12)
    order = normalize_sinner_order(raw_daily)
    return order if any(order) else None


def is_battle_team_formed(scale: float | None = None) -> tuple[bool, int | None]:
    """判断当前备战界面是否已选定罪人；已选定则返回 (True, ...)，避免重复重设。"""
    resolved_scale = scale if scale is not None else (cfg.set_win_size / 1440)
    if _find_selected_badges(resolved_scale):
        return True, None
    current_count, max_count = read_battle_sinner_counts(resolved_scale)
    if current_count is not None and current_count > 0:
        return True, max_count
    return False, max_count


def _evaluate_daily_formation_state(
    scale: float,
    identify_pos,
    explicit_order: list[int] | None,
) -> tuple[bool, bool, int | None, int | None]:
    """评估当前界面编队是否满足日常需求，返回 (是否就绪, 是否已有选中罪人, 当前人数, 关卡上限)。"""
    selected_matches = _find_selected_badges(scale)
    if explicit_order is None:
        if selected_matches:
            return True, True, len(selected_matches), None
        current_count, max_count = read_battle_sinner_counts(scale)
        if current_count is not None and current_count > 0:
            return True, True, current_count, max_count
        return False, False, current_count, max_count

    expected_total = sum(1 for val in explicit_order if val > 0)
    detected_slots = _map_selected_matches_to_slots(selected_matches, identify_pos, scale)
    full_frontline = _expected_frontline_slots(explicit_order, expected_total)
    if expected_total <= 7 and detected_slots == full_frontline:
        return True, True, expected_total, None

    current_count, max_count = read_battle_sinner_counts(scale)
    stage_target = min(expected_total, max_count) if (max_count is not None and max_count > 0) else expected_total
    stage_frontline = _expected_frontline_slots(explicit_order, stage_target)
    has_existing = bool(selected_matches) or (current_count is not None and current_count > 0)

    if stage_target <= 7:
        matches = detected_slots == stage_frontline or (
            not selected_matches and current_count is not None and current_count == stage_target
        )
    else:
        matches = (
            detected_slots == stage_frontline and (current_count is None or current_count >= stage_target)
        ) or (not selected_matches and current_count is not None and current_count >= stage_target)

    observed_count = current_count if current_count is not None else len(detected_slots)
    return matches, has_existing, observed_count, max_count


@begin_and_finish_time_log(task_name="检查并补充日常编队")
def ensure_daily_team_formation(team_number: int) -> bool:
    """确保日常出战编队与配置一致；已就绪则跳过，空编队或人数/槽位不符时自动补全或重编。"""
    shot = getattr(auto, "screenshot", None)
    for _ in range(3):
        taken = auto.take_screenshot()
        if taken is not None:
            shot = taken
            break
    if shot is None:
        return False

    scale = cfg.set_win_size / 1440
    popup_dismissed = dismiss_no_sinner_popup(take_screenshot=False)
    explicit_order = _get_explicit_daily_sinner_order()
    max_sinners: int | None = None
    clear_first = False
    observed_count: int | None = 0

    if not popup_dismissed:
        identify_pos = auto.find_element("teams/identify_assets.png")
        if not identify_pos:
            return False
        is_ready, has_existing, observed_count, max_sinners = _evaluate_daily_formation_state(
            scale, identify_pos, explicit_order
        )
        if is_ready:
            log.info("日常编队已就绪，跳过重复编队")
            return False
        clear_first = has_existing
    else:
        _, max_sinners = read_battle_sinner_counts(scale)

    sinner_order, source = resolve_daily_sinner_order(team_number, max_sinners=max_sinners)
    selected_total = sum(1 for val in sinner_order if val > 0)
    if source == "daily":
        source_label = "日常自定义编队"
    elif source.startswith("mirror:"):
        source_label = f"镜牢同编号队伍(TEAM_{source.split(':', 1)[1]})"
    else:
        source_label = "默认顺选"

    if clear_first:
        log.info(
            f"检测到当前日常编队与配置不一致（当前已选 {observed_count} 人），按{source_label}重新编队（共 {selected_total} 人）"
        )
    else:
        log.info(f"检测到当前日常编队为空（0人出战），按{source_label}自动编队（共 {selected_total} 人）")
    team_formation(sinner_order, clear_first=clear_first)
    return True


def _noir_header(display: str) -> bool:
    if (not re.fullmatch(r":[2-9]", display) or os.getenv("AALC_ISOLATED_DISPLAY") != display
            or not cfg.select_team_by_order or cfg.set_win_size != 1440
            or auto.take_screenshot() is None or not auto.find_element("teams/identify_assets.png")
            or not auto.find_element("teams/team_code_assets.png")):
        return False
    title = auto.find_text_element("", my_crop=(400, 210, 960, 290), only_text=True)
    return isinstance(title, list) and "".join("".join(title).split()) == "编队#4"


def _paste_isolated_code(code: str, display: str) -> bool:
    """Never fall back to the desktop clipboard on a managed roster change."""
    if (not re.fullmatch(r":[2-9]", display) or os.getenv("AALC_ISOLATED_DISPLAY") != display
            or not shutil.which("xclip") or not auto.input_handler._window_is_ready()):
        return False
    try:
        subprocess.run(["xclip", "-i", "-selection", "clipboard"], env={**os.environ, "DISPLAY": display},
                       input=code.encode(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=2, check=True)
    except (OSError, subprocess.SubprocessError):
        return False
    if _read_x11_clipboard(display) != code or not auto.input_handler._window_is_ready():
        return False
    auto.input_handler.backend.hotkey("ctrl", "v")
    return True


def change_noir_order(code: str, *, display: str) -> str | None:
    """Called under the managed runner lock just after reading row three."""
    if not all(_noir_header(display) for _ in range(2)):
        return None
    if not load_team_code_in_game(code, isolated_display=display):
        return None
    sleep(1)
    if not _noir_header(display):
        return None
    fresh = capture_team_code_in_game(display=display)
    return fresh if fresh and _noir_header(display) else None
