import re
from math import ceil
from time import sleep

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
def team_formation(sinner_team):
    scale = cfg.set_win_size / 1440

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


@begin_and_finish_time_log(task_name="加载编队码")
def load_team_code_in_game(team_code: str) -> bool:
    """在游戏中加载编队码

    Args:
        team_code: 编队码字符串

    Returns:
        成功返回 True，失败返回 False
    """
    # 验证当前在队伍选择界面
    if not auto.find_element("mirror/road_to_mir/select_team_confirm_assets.png"):
        log.warning("未在队伍选择界面，跳过编队码加载")
        return False

    # 最多重试3次
    max_retries = 3
    for _ in range(1, max_retries + 1):
        # 截图
        while auto.take_screenshot() is None:
            continue

        # 点击队伍代码按钮
        auto.click_element("teams/team_code_assets.png")
        sleep(1)

        # 查找并点击加载编队码按钮
        auto.click_element("teams/load_team_code_button_assets.png", take_screenshot=True)
        sleep(1)

        # 查找根据取消按钮判断输入框是否出现
        if not auto.find_element("teams/team_code_cancel_button_assets.png", take_screenshot=True):
            # 尝试点击取消按钮返回
            auto.mouse_click_blank()
            sleep(1)
            continue

        # 使用 input_text(text) 直接输入编队码
        auto.input_text(team_code)
        sleep(0.5)  # 等待输入完成

        # 点击确认按钮，最多重试 3 次
        for _ in range(3):
            if auto.click_element("teams/team_code_confirm_button_assets.png", take_screenshot=True):
                sleep(1)
            else:
                break

        # 验证返回队伍选择界面
        if auto.find_element("teams/team_code_assets.png", take_screenshot=True):
            return True
        else:
            auto.click_element("teams/team_code_cancel_button_assets.png")
            sleep(1)

    auto.mouse_click(100, 100)  # 点击左上角关闭
    log.warning(f"加载编队码失败，已重试{max_retries}次: {team_code}")
    return False
