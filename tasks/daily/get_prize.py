from time import time

import numpy as np

from module.automation import auto
from module.decorator.decorator import begin_and_finish_time_log
from module.logger import log
from tasks.base.retry import check_times, retry

# 徽章区域以 2560×1440 为基准，随截图尺寸缩放。
PASS_DAILY_DOT_ROI = (520, 365, 615, 440)
PASS_WEEKLY_DOT_ROI = (520, 650, 615, 735)
PASS_SEASONAL_DOT_ROI = (520, 935, 615, 1020)
PASS_MISSION_PAGE_HEIGHT = 5 * 174
PASS_DOT_MIN_AREA = 500


def pass_red_dot_mask(roi_rgb):
    """提取提示徽章的暗红底色，排除金框、棕色卡面和褪色 CLEAR 印章。"""
    r, g, b = np.moveaxis(roi_rgb.astype(np.int16), -1, 0)
    mask = (r >= 110) & (r - np.maximum(g, b) >= 100) & (g <= 30) & (b <= 30)
    return mask.astype(np.uint8) * 255


def _claim_pass_missions(start_time):
    """领取通行证经验"""
    while True:
        auto.check_stop()
        start_time = max(start_time, auto.get_restore_time() or start_time)
        if check_times(start_time):
            log.error("等待通行证任务截图超时")
            return False
        if auto.take_screenshot() is not None:
            break
    positions = auto.find_element("pass/pass_coin.png", find_type="image_with_multiple_targets") or []
    for x, y in sorted(positions, key=lambda position: position[1]):
        auto.mouse_click(x, y)
    return retry() is not False


def _scroll_pass_missions():
    """向上拖动五张卡片的距离，进入赛季第二页。"""
    scale = auto.screenshot.height / 1440
    auto.mouse_swipe_for_scroll(
        round(1000 * scale),
        round(1200 * scale),
        dy=-round(PASS_MISSION_PAGE_HEIGHT * scale),
    )
    auto.sleep(0.5)


_PASS_TABS_ROI_REF = (470, 360, 640, 1230)
_PASS_TABS = {
    "Daily": ("pass/daily_assets.png", "日常任务", "Daily"),
    "Weekly": ("pass/weekly_assets.png", "周常任务", "Weekly"),
    "Seasonal": ("pass/seasonal_assets.png", "赛季任务", "Seasonal"),
}


def _scaled_pass_roi(roi_ref):
    screenshot = getattr(auto, "screenshot", None)
    size = getattr(screenshot, "size", None)
    if not size:
        return None
    width, height = size
    if width <= 0 or height <= 0:
        return None
    scale = height / 1440
    roi = (
        max(0, round(roi_ref[0] * scale)),
        max(0, round(roi_ref[1] * scale)),
        min(width, round(roi_ref[2] * scale)),
        min(height, round(roi_ref[3] * scale)),
    )
    if roi[2] <= roi[0] or roi[3] <= roi[1]:
        return None
    return roi


def _find_pass_tab(tab_name):
    target, zh_text, en_text = _PASS_TABS[tab_name]
    if pos := auto.find_element(target):
        return tuple(pos)
    roi = _scaled_pass_roi(_PASS_TABS_ROI_REF)
    if roi is None:
        return None
    pos = auto.find_language_text(zh_text, en_text, my_crop=roi)
    if pos:
        return (pos[0] + roi[0], pos[1] + roi[1])
    return None


def _on_pass_missions_screen():
    if auto.find_element(_PASS_TABS["Daily"][0]):
        return True
    roi = _scaled_pass_roi(_PASS_TABS_ROI_REF)
    if roi is None:
        return False
    zh_tabs = [spec[1] for spec in _PASS_TABS.values()]
    en_tabs = [spec[2] for spec in _PASS_TABS.values()]
    return bool(auto.find_language_text(zh_tabs, en_tabs, my_crop=roi))


def _click_pass_tab(tab_name):
    pos = _find_pass_tab(tab_name)
    if not pos:
        return False
    return auto.mouse_action_with_pos(pos)


@begin_and_finish_time_log(task_name="收取任务及通行证奖励", calculate_time=False)
def get_pass_prize(*, claim_missions=True, claim_rewards=True):
    if not (claim_missions or claim_rewards):
        return True
    auto.model = "clam"
    season_position = auto.get_template_position("home/season_assets.png", "center")
    last_missions_click = 0.0
    start_time = time()
    while True:
        auto.check_stop()
        start_time = max(start_time, auto.get_restore_time() or start_time)
        if check_times(start_time):
            log.error("无法收取任务奖励：进入任务页面超时")
            return False
        if retry() is False:
            return False
        if auto.take_screenshot() is None:
            continue
        if _on_pass_missions_screen():
            break
        if time() - last_missions_click >= 2.5 and auto.click_element("pass/pass_missions_assets.png"):
            last_missions_click = time()
            auto.sleep(1.0)
            continue
        if auto.find_element("pass/pass_missions_assets.png"):
            auto.sleep(0.3)
            continue
        if auto.find_element("home/mail_assets.png", model="normal"):
            if season_position is None:
                log.error("无法收取任务奖励：赛季入口模板没有有效坐标")
                return False
            auto.mouse_click(*season_position)
            auto.sleep(0.8)
            continue
        auto.mouse_to_blank()
    for name, _target, tab_roi in (
        ("Daily", "pass/daily_assets.png", PASS_DAILY_DOT_ROI),
        ("Weekly", "pass/weekly_assets.png", PASS_WEEKLY_DOT_ROI),
        ("Seasonal", "pass/seasonal_assets.png", PASS_SEASONAL_DOT_ROI),
    ) if claim_missions else ():
        log.info(f"正在领取 {name} 任务奖励")
        start_time = time()
        while True:
            auto.check_stop()
            start_time = max(start_time, auto.get_restore_time() or start_time)
            if check_times(start_time):
                log.error(f"无法收取 {name} 任务奖励：领取超时")
                return False
            if retry() is False:
                return False
            tab_dots = auto.find_regions_by_color(tab_roi, pass_red_dot_mask, min_area=PASS_DOT_MIN_AREA, min_dist=80)
            if tab_dots is None:
                continue
            if not tab_dots:
                break
            if name == "Seasonal":
                if not _click_pass_tab("Weekly"):
                    continue
                auto.sleep(0.4)
            if not _click_pass_tab(name):
                continue
            auto.sleep(0.4)
            if not _claim_pass_missions(start_time):
                return False
            if name == "Seasonal":
                _scroll_pass_missions()
                if not _claim_pass_missions(start_time):
                    return False

    if not claim_rewards:
        return True

    log.info("正在领取通行证奖励")
    start_time = time()
    while True:
        auto.check_stop()
        start_time = max(start_time, auto.get_restore_time() or start_time)
        if check_times(start_time):
            log.error("无法收取通行证奖励：进入奖励页面超时")
            return False
        if retry() is False:
            return False
        if auto.take_screenshot() is None:
            continue
        if auto.click_element("pass/battle_pass_assets.png"):
            break
    auto.sleep(0.5)
    if retry() is False:
        return False
    if auto.click_element("pass/claim_all_assets.png"):
        if auto.click_element(
            "mirror/claim_reward/rewards_acquired_assets.png",
            model="normal",
            take_screenshot=True,
            max_retries=5,
            offset=False,
        ):
            return True
        log.error("无法确认领取通行证奖励")
        return False
    log.info("暂无可领取的通行证奖励")
    return True


def _close_mail_modal() -> bool:
    if auto.click_element("mail/close_assets.png", model="normal", take_screenshot=True):
        return True
    from tasks.base.back_init_menu import _click_ocr_text_in_region

    return _click_ocr_text_in_region("关闭", (0.50, 0.68, 0.72, 0.85))


@begin_and_finish_time_log(task_name="收取邮件奖励", calculate_time=False)
def get_mail_prize():
    auto.model = "clam"
    start_time = time()
    while True:
        auto.check_stop()
        start_time = max(start_time, auto.get_restore_time() or start_time)
        if check_times(start_time):
            log.error("无法收取邮件奖励：领取超时")
            return False
        if auto.take_screenshot() is None:
            continue
        if retry() is False:
            return False
        if auto.click_element("mail/get_mail_prize_confirm.png"):
            _close_mail_modal()
            break
        if auto.click_element("mail/claim_all_assets.png"):
            auto.sleep(3)
            if retry():
                continue
            _close_mail_modal()
            break
        if auto.click_element("home/mail_assets.png"):
            continue
        auto.mouse_to_blank()
