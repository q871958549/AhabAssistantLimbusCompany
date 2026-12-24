import re
from time import sleep

import numpy as np

from module.automation import auto
from module.logger import log

# 楼层进度条横带 ROI
FLOOR_BAND_ROI = (760, 495, 1860, 590)

# 1440p ，设置的clear图片，处理后连在一起的红色区域至少包含 300 个像素，认为匹配成功
FLOOR_CLEAR_MIN_AREA = 300

_FLOOR_TEXT_PATTERNS = (
    re.compile(r"选择\s*(\d{1,2})\s*层"),
    re.compile(r"第\s*(\d{1,2})\s*层"),
    re.compile(r"(?:^|[^0-9A-Za-z])(\d{1,2})\s*F(?:[^0-9A-Za-z]|$)", re.IGNORECASE),
    re.compile(r"FLOOR\s*(\d{1,2})", re.IGNORECASE),
)
_EXTREME_FLOOR_MARKERS = (
    "极难",
    "平行叠加",
    "制约",
    "永劫的伽锁",
    "永劫的枷锁",
    "EXTREME",
    "PARALLEL",
)


def extract_floor_from_ocr_texts(texts) -> int | None:
    """从地图/卡包/进度弹窗 OCR 文本中提取精确楼层号（1..15），彻底规避 11-15 层进度条红标计数失效。"""
    if not texts:
        return None
    best: int | None = None
    for raw in texts:
        txt = str(raw or "").strip()
        if not txt:
            continue
        for pat in _FLOOR_TEXT_PATTERNS:
            for m in pat.finditer(txt):
                try:
                    val = int(m.group(1))
                except ValueError:
                    continue
                if 1 <= val <= 15:
                    best = val if best is None else max(best, val)
    return best


def has_extreme_floor_marker(texts) -> bool:
    """判断 OCR 文本是否包含 11-15 层极难/平行叠加特征词。"""
    if not texts:
        return False
    joined = " ".join(str(t or "").strip() for t in texts if t)
    upper = joined.upper()
    return any(m in joined or m in upper for m in _EXTREME_FLOOR_MARKERS)


def _ocr_roi_texts(screenshot, rel_box: tuple[float, float, float, float]) -> list[str]:
    if screenshot is None:
        return []
    try:
        from module.ocr import ocr

        arr = np.asarray(screenshot)
        if arr.ndim < 2 or arr.size == 0:
            return []
        h, w = arr.shape[:2]
        x1 = max(0, min(w - 1, int(round(rel_box[0] * w))))
        y1 = max(0, min(h - 1, int(round(rel_box[1] * h))))
        x2 = max(x1 + 1, min(w, int(round(rel_box[2] * w))))
        y2 = max(y1 + 1, min(h, int(round(rel_box[3] * h))))
        res = ocr.run(arr[y1:y2, x1:x2])
        txts = getattr(res, "txts", None)
        return [str(t).strip() for t in txts if str(t).strip()] if txts is not None else []
    except Exception:
        return []


def clear_badge_mask(roi_rgb):
    """输入：RGB 图像区域，形状为（高，宽，3）。
    输出：同样宽高的 uint8 二维掩码，符合红色条件的像素为 255（白），其余为 0（黑）。
    """
    r = roi_rgb[:, :, 0].astype(np.int16)
    g = roi_rgb[:, :, 1].astype(np.int16)
    b = roi_rgb[:, :, 2].astype(np.int16)

    # 排除黄色，排除不够亮的红色
    red_dom_min, red_r_min = 60, 190
    m = ((r - np.maximum(g, b)) >= red_dom_min) & (r >= red_r_min)

    return m.astype(np.uint8) * 255


# 说明：
# - 优先读取当前画面（主题卡包页「选择11层主题卡包」/ 大地图左上角「第11层 / 11F」）的精确 OCR 楼层号，
#   解决 11-15 层极难无尽模式进度条红标只数到 6~7 个导致高层被误判为第 7 层的致命问题；
# - OCR 未命中时回退至设置面板红标计数，并施加极难标记（>=11）与楼层单调递增保护。


def get_floor(previous_floor=0, setting_assets="mirror/road_in_mir/setting_assets.png") -> int:
    """识别当前楼层；失败时记录错误并返回 0，表示楼层未知。"""
    prev = int(previous_floor or 0)
    current_floor = 0
    top_txts: list[str] = []

    # 1. 优先从当前页面顶部/左上角标题 OCR 直接读楼层（兼容 11-15 层卡包页与地图页，免弹设置窗）
    shot_now = getattr(auto, "screenshot", None)
    if shot_now is None and hasattr(auto, "take_screenshot"):
        try:
            shot_now = auto.take_screenshot()
        except Exception:
            shot_now = None
    if shot_now is not None:
        top_txts = _ocr_roi_texts(shot_now, (0.0, 0.0, 0.72, 0.24))
        ocr_floor = extract_floor_from_ocr_texts(top_txts)
        if ocr_floor is not None:
            current_floor = max(ocr_floor, prev) if prev > 0 else ocr_floor
            log.info(f"楼层识别结果（OCR 标题）：当前为第{current_floor}层")
            return current_floor

    setting_button = auto.find_element(setting_assets, take_screenshot=True)
    if setting_button:
        auto.mouse_action_with_pos(setting_button)
        sleep(1)  # 等待楼层设置面板展开
        if auto.find_element("mirror/road_in_mir/to_window_assets.png", threshold=0.75, take_screenshot=True):
            popup_txts = _ocr_roi_texts(getattr(auto, "screenshot", None), (0.18, 0.18, 0.82, 0.65))
            popup_floor = extract_floor_from_ocr_texts(popup_txts)
            is_extreme = has_extreme_floor_marker(popup_txts) or has_extreme_floor_marker(top_txts)

            clear_regions = auto.find_regions_by_color(
                FLOOR_BAND_ROI,
                min_area=FLOOR_CLEAR_MIN_AREA,
                min_dist=80,
                mask_fn=clear_badge_mask,
            )
            badge_floor = (len(clear_regions) + 1) if clear_regions is not None else 0

            if popup_floor is not None:
                current_floor = max(popup_floor, badge_floor)
            elif badge_floor > 0:
                if is_extreme and badge_floor < 11:
                    # 11-15 层极难段进度条仅显示 5 格或折行，避免把 11 层误算成 6/7 层
                    current_floor = (10 + badge_floor) if badge_floor <= 5 else max(11, prev)
                    log.warning(
                        f"检测到极难/平行叠加高层标记但红标计数仅 {badge_floor}，修正楼层为第{current_floor}层"
                    )
                else:
                    current_floor = badge_floor

            # 单调递增防回退保护：已知在高层（如 >=11）时，绝不被红标漏检倒退回低层
            if prev > 0 and 0 < current_floor < prev:
                log.warning(
                    f"楼层识别防倒退保护：红标读出第{current_floor}层 < 已知第{prev}层，保持第{prev}层"
                )
                current_floor = prev
            elif current_floor > 0 and current_floor != prev + 1:
                log.info(
                    f"楼层识别异常：上一层为 {prev}，预计当前为 {prev + 1}，"
                    f"实际识别为 {current_floor}，使用识别结果继续"
                )
        auto.mouse_click_blank()
        sleep(1)  # 等待设置窗口关闭
    if current_floor == 0:
        log.error("楼层识别异常：未能确认当前楼层，标记为 0（未知）")
    else:
        log.info(f"楼层识别结果：当前为第{current_floor}层")
    return current_floor
