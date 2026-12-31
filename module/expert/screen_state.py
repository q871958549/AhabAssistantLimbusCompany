"""Decoupled, deterministic visual ScreenState classifier for Mirror Dungeon.

Provides pure dataclasses, physical-scale deduplication helpers, and strict
mutual-exclusion screen classification for high-floor Mirror Dungeon operations.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from module.expert.extreme_battle import _battle_button_crop, _detect_orange_gear_center
from module.expert.progress_watchdog import (
    NON_COMBAT_REJECT_MARKERS,
    SELECT_STRONG_MARKERS_EN,
    SELECT_STRONG_MARKERS_ZH,
    VICTORY_SETTLEMENT_MARKERS_EN,
    VICTORY_SETTLEMENT_MARKERS_ZH,
    has_defeat_markers,
)

logger = logging.getLogger("aalc.screen_state")

REPO_ROOT = Path(__file__).resolve().parents[2]
GIFT_CARD_TEMPLATE_REL = "assets/images/default/share/mirror/road_in_mir/acquire_ego_gift_card.png"

_TEMPLATE_CACHE: dict[str, np.ndarray | None] = {}


def _get_template(rel_path: str) -> np.ndarray | None:
    """Retrieve and cache template image in BGR format."""
    if rel_path in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE[rel_path]
    target_path = REPO_ROOT / rel_path
    if not target_path.is_file():
        target_path = Path(rel_path)
    if target_path.is_file():
        img = cv2.imread(str(target_path))
        _TEMPLATE_CACHE[rel_path] = img
        return img
    _TEMPLATE_CACHE[rel_path] = None
    return None


@dataclass
class ScreenState:
    """Structured representation of a recognized mirror dungeon screen."""

    scene: str
    floor: int | None = None
    cards: list[tuple[int, int]] = field(default_factory=list)
    selected_count: int | None = None
    required_count: int | None = None
    confirm_pos: tuple[int, int] | None = None
    confidence: float = 0.0
    reason: str = ""
    ocr_tokens: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert screen state to JSON-serializable dictionary."""
        return {
            "scene": self.scene,
            "floor": self.floor,
            "cards": [list(c) for c in self.cards],
            "selected_count": self.selected_count,
            "required_count": self.required_count,
            "confirm_pos": list(self.confirm_pos) if self.confirm_pos else None,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
            "ocr_tokens": list(self.ocr_tokens),
        }


def dedup_card_anchors(
    points: Sequence[tuple[float, float]],
    *,
    min_dx: float = 180.0,
) -> list[tuple[int, int]]:
    """Sort and suppress horizontal duplicate card anchors within min_dx.

    Preserves the first (or highest priority when pre-sorted) anchor in each
    column and returns coordinates sorted strictly from left to right.
    """
    if not points:
        return []

    kept: list[tuple[float, float]] = []
    for pt in points:
        if not any(abs(pt[0] - k[0]) < min_dx for k in kept):
            kept.append(pt)

    kept.sort(key=lambda p: p[0])
    return [(int(round(p[0])), int(round(p[1]))) for p in kept]


def parse_selection_ratio(texts: Sequence[str]) -> tuple[int, int] | None:
    """Cleanly parse selection ratios like '0/2', '1/2', '2/2', '0/3', '择/2', '/2', '/3' into (selected, required)."""
    if not texts:
        return None

    for text in texts:
        if not text:
            continue
        cleaned = str(text).strip()
        # 1. Standard pattern: digits / digits (e.g. "0/2", "1 / 3", "已选0/2", "选择 2/2")
        m_full = re.search(r"(\d+)\s*/\s*(\d+)", cleaned)
        if m_full:
            return int(m_full.group(1)), int(m_full.group(2))

        # 2. Leading digit missing (e.g. "/2", "择/2", "选择/3") -> assumes selected=0
        m_partial = re.search(r"(?:^|[^\d])/\s*(\d+)", cleaned)
        if m_partial:
            return 0, int(m_partial.group(1))

    return None


def detect_gift_cards_bgr(
    frame_bgr: np.ndarray | None,
    *,
    threshold: float = 0.72,
) -> list[tuple[int, int]]:
    """Detect E.G.O gift card anchors using OpenCV matchTemplate + 2D box NMS + horizontal dedup.

    Guarantees clean left-to-right card centers (exactly 4 cards on 4-card Boss reward screens).
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return []

    tmpl = _get_template(GIFT_CARD_TEMPLATE_REL)
    if tmpl is None or tmpl.size == 0:
        logger.warning("E.G.O gift card template not found at %s", GIFT_CARD_TEMPLATE_REL)
        return []

    h_frame, _ = frame_bgr.shape[:2]
    scale = h_frame / 1440.0

    cur_tmpl = tmpl
    if abs(scale - 1.0) > 1e-3:
        new_w = max(1, int(round(tmpl.shape[1] * scale)))
        new_h = max(1, int(round(tmpl.shape[0] * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        cur_tmpl = cv2.resize(tmpl, (new_w, new_h), interpolation=interp)

    th, tw = cur_tmpl.shape[:2]
    res = cv2.matchTemplate(frame_bgr, cur_tmpl, cv2.TM_CCOEFF_NORMED)
    loc = np.where(res >= threshold)
    pts = list(zip(*loc[::-1], strict=False))
    if not pts:
        return []

    sorted_pts = sorted(pts, key=lambda p: float(res[p[1], p[0]]), reverse=True)
    box_pts: list[tuple[int, int]] = []
    min_dist = max(10.0, 10.0 * scale)

    for pt in sorted_pts:
        suppressed = False
        for kept in box_pts:
            if abs(pt[0] - kept[0]) < max(min_dist, tw * 0.55) and abs(pt[1] - kept[1]) < max(min_dist, th * 0.55):
                suppressed = True
                break
        if not suppressed:
            box_pts.append(pt)

    centers = [(pt[0] + tw / 2.0, pt[1] + th / 2.0) for pt in box_pts]
    return dedup_card_anchors(centers, min_dx=180.0 * scale)


def _safe_ocr(crop_bgr: np.ndarray, ocr_fn: Callable[[np.ndarray], Any] | None = None) -> tuple[list[str], list[tuple[int, int]]]:
    """Run OCR safely and return clean tokens and local center points."""
    if crop_bgr is None or crop_bgr.size == 0:
        return [], []

    try:
        if ocr_fn is not None:
            res = ocr_fn(crop_bgr)
        else:
            from module.ocr import ocr
            res = ocr.run(crop_bgr)
    except Exception as exc:
        logger.debug("OCR failed in screen classification: %s", exc)
        return [], []

    if res is None:
        return [], []

    tokens: list[str] = []
    centers: list[tuple[int, int]] = []

    if isinstance(res, str):
        return [res.strip()], []

    boxes = getattr(res, "boxes", None)
    txts = getattr(res, "txts", None)
    if txts is None and isinstance(res, dict):
        txts = res.get("txts")
        boxes = res.get("boxes")
    if txts is None and isinstance(res, (list, tuple)) and all(isinstance(x, str) for x in res):
        txts = res

    if txts is not None:
        for i, t in enumerate(txts):
            tok = str(t).strip()
            if tok:
                tokens.append(tok)
                if boxes is not None and i < len(boxes):
                    try:
                        b = np.array(boxes[i])
                        cx = int(round(float(b[:, 0].mean())))
                        cy = int(round(float(b[:, 1].mean())))
                        centers.append((cx, cy))
                    except Exception:
                        pass

    return tokens, centers


# 敌方/角色详情检查抽屉（Enemy/Unit Detail Inspection Drawer）标记：
# 误点异想体 Boss 本体后从左侧弹出的观察面板会遮挡全部战斗控件。
_BATTLE_DETAIL_EXCLUSIVE_MARKERS: tuple[str, ...] = ("浏览图鉴", "观察等级", "observation level", "story log")
_BATTLE_DETAIL_SECONDARY_MARKERS: tuple[str, ...] = ("被动技能", "抗性信息", "passives", "resistances")
_BATTLE_DETAIL_COMPANION_MARKERS: tuple[str, ...] = (
    "总览",
    "技能",
    "能力值",
    "体力",
    "overview",
    "skills",
    "defense",
    "lv",
)


def has_battle_detail_drawer_markers(texts: Sequence[str]) -> bool:
    """判断 OCR 文本是否命中敌方/角色详情检查抽屉的确定性标记。

    规则：
    1. 独占单命中：``浏览图鉴`` / ``观察等级`` / ``observation level`` / ``story log``。
    2. 共现规则（捕获无 ``浏览图鉴`` 的罪人/人形敌人详情抽屉）：
       至少一个次级独占标记（``被动技能`` / ``抗性信息`` / ``passives`` / ``resistances``）
       且至少一个伴随页签/属性标记（``总览`` / ``技能`` / ``能力值`` / ``体力`` 等）。

    普通选牌、暂停弹窗（``迷宫进度``）、商店、事件、主题卡包、E.G.O 赠礼、
    奖励卡、结算页均不会同时命中上述规则，返回 ``False``。
    """
    cleaned = [str(t).strip() for t in (texts or []) if t and str(t).strip()]
    if not cleaned:
        return False

    joined = " ".join(cleaned)
    low = joined.lower()

    if any(marker in joined for marker in _BATTLE_DETAIL_EXCLUSIVE_MARKERS[:2]):
        return True
    if any(marker in low for marker in _BATTLE_DETAIL_EXCLUSIVE_MARKERS[2:]):
        return True

    has_secondary = any(marker in joined or marker in low for marker in _BATTLE_DETAIL_SECONDARY_MARKERS)
    if not has_secondary:
        return False
    has_companion = any(marker in joined or marker in low for marker in _BATTLE_DETAIL_COMPANION_MARKERS)
    return has_companion


def _right_sinner_drawer(frame: np.ndarray, ocr_fn) -> list[str]:
    """A selected ally has tabs on the right and resistance stats at lower left."""
    h, w = frame.shape[:2]
    if h < 720 or abs(w / h - 16 / 9) > .02:
        return []
    scale = h / 1440

    def crop(x, y, right, bottom):
        return frame[round(y * scale):round(bottom * scale), round(x * scale):round(right * scale)]

    # Reject ordinary combat and dim overlays before running additional OCR.
    tabs = {"总览": 1432, "技能": 1670, "E.G.O": 1907, "理智值": 2144}
    for x in tabs.values():
        tab = crop(x - 90, 508, x + 90, 556)
        gray = cv2.cvtColor(tab, cv2.COLOR_BGR2GRAY) if tab.ndim == 3 else tab
        if not (20 <= gray.mean() <= 80 and .06 <= np.mean(gray > 155) <= .25):
            return []

    def matches(box, expected, y):
        tokens, points = _safe_ocr(crop(*box), ocr_fn=ocr_fn)
        if len(tokens) != len(points):
            return False
        for label, x in expected.items():
            if tokens.count(label) != 1:
                return False
            cx, cy = points[tokens.index(label)]
            if abs(box[0] + cx / scale - x) > 20 or abs(box[1] + cy / scale - y) > 12:
                return False
        return True

    stats = {"能力值": 173, "抗性信息": 722}
    if matches((1290, 444, 2290, 595), tabs, 532) and matches((40, 893, 851, 1016), stats, 961):
        return [*tabs, *stats]
    return []


def detect_battle_detail_drawer_bgr(
    frame_bgr: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> tuple[bool, list[str]]:
    """先检测左侧敌方详情，再核对右侧角色面板与左下方属性。

    ROI 基于 2560x1440 ``stuck_watchdog.png`` 实测：
    ``y: 8%..48%``、``x: 1%..46%`` 可稳定产出
    ``['观察等级V', 'TETH', '绅士精灵', '-03', '浏览图鉴', ..., '被动技能']``。

    Returns:
        ``(matched, texts)``：是否命中抽屉标记，以及裁剪区 OCR 文本。
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return False, []

    h, w = frame_bgr.shape[:2]
    y1 = max(0, min(h - 1, int(h * 0.08)))
    y2 = max(y1 + 1, min(h, int(h * 0.48)))
    x1 = max(0, min(w - 1, int(w * 0.01)))
    x2 = max(x1 + 1, min(w, int(w * 0.46)))
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return False, []

    texts, _centers = _safe_ocr(crop, ocr_fn=ocr_fn)
    if has_battle_detail_drawer_markers(texts):
        return True, texts
    right = _right_sinner_drawer(frame_bgr, ocr_fn)
    return bool(right), right or texts


def _match_template_presence(
    frame: np.ndarray,
    rel_path: str,
    *,
    threshold: float = 0.75,
    roi: tuple[int, int, int, int] | None = None,
) -> tuple[bool, float, tuple[int, int] | None]:
    """Check if template matches inside frame (or ROI) above threshold."""
    tmpl = _get_template(rel_path)
    if tmpl is None or tmpl.size == 0:
        return False, 0.0, None

    h_frame = frame.shape[0]
    scale = h_frame / 1440.0
    cur_tmpl = tmpl
    if abs(scale - 1.0) > 1e-3:
        new_w = max(1, int(round(tmpl.shape[1] * scale)))
        new_h = max(1, int(round(tmpl.shape[0] * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        cur_tmpl = cv2.resize(tmpl, (new_w, new_h), interpolation=interp)

    target_crop = frame
    x_offset, y_offset = 0, 0
    if roi is not None:
        x1, y1, x2, y2 = roi
        target_crop = frame[max(0, y1) : min(frame.shape[0], y2), max(0, x1) : min(frame.shape[1], x2)]
        x_offset, y_offset = max(0, x1), max(0, y1)

    if (
        target_crop.size == 0
        or target_crop.shape[0] < cur_tmpl.shape[0]
        or target_crop.shape[1] < cur_tmpl.shape[1]
    ):
        return False, 0.0, None

    res = cv2.matchTemplate(target_crop, cur_tmpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val >= threshold:
        cx = int(round(max_loc[0] + cur_tmpl.shape[1] / 2.0)) + x_offset
        cy = int(round(max_loc[1] + cur_tmpl.shape[0] / 2.0)) + y_offset
        return True, float(max_val), (cx, cy)
    return False, float(max_val), None


def charge_status_layout(frame: np.ndarray | None) -> bool:
    """The 保存 tooltip has a pale button, gold status icon and cyan consumption line."""
    if not isinstance(frame, np.ndarray) or frame.shape != (1440, 2560, 3) or frame.dtype != np.uint8:
        return False

    def fraction(roi, low, high):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        return cv2.countNonZero(cv2.inRange(hsv, low, high)) / (roi.shape[0] * roi.shape[1])

    icon = frame[468:566, 841:934]
    return (all(fraction(frame[969:1012, x:x+70], (8,38,169), (31,121,255)) > .93 for x in (1082,1400))
            and fraction(frame[724:773,938:1210], (79,135,100), (107,255,255)) > .12
            and fraction(icon, (9,38,150), (35,171,255)) > .07
            and fraction(icon, (0,0,0), (179,255,55)) > .25)


def _charge_button(tokens, centers):
    import re

    anchors = [
        ("状态效果",1280,245), ("保存",989,486), ("强度",1453,488), ("层数(?:[1-9]|1[0-9]|20)",1619,489),
        ("特殊充能",1023,543), ("最大层数：20",1055,586), ("-?本效果强度与层数的增减同样受普通充能影响",1253,627),
        ("-?回合结束时，本效果的层数减少1层",1181,669), ("累计消耗层数：[0-9]{1,3}",1069,751),
        ("将力量凝聚、集中，并加以固定。有时不改变比改变需要更",1305,817), ("大的力量。",1008,858), ("确认",1314,990),
    ]
    # The isolated strength number sometimes merges with the label's background.
    if len(tokens) == len(anchors)+1:
        anchors.append(("[0-9]{1,2}",1524,489))
    if len(tokens) != len(anchors) or len(centers) != len(tokens):
        return None
    for pattern, x, y in anchors:
        matches = [(cx+760, cy+170) for word,(cx,cy) in zip(tokens,centers) if re.fullmatch(pattern,word)]
        if len(matches) != 1 or abs(matches[0][0]-x) > 28 or abs(matches[0][1]-y) > 15:
            return None
    cx,cy = centers[tokens.index("确认")]
    return cx+760, cy+170


def trial_status_layout(frame: np.ndarray | None) -> bool:
    """Block battle controls behind the known types of status sheets, even if OCR fails."""
    from module.expert import material_sheet

    if charge_status_layout(frame) or material_sheet.layout(frame):
        return True
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return False
    h, w = frame.shape[:2]
    if h < 720 or abs(w / h - 16 / 9) > 0.02:
        return False
    scale = h / 1440

    def fraction(box, low, high):
        x1, y1, x2, y2 = (round(v * scale) for v in box)
        roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        return cv2.countNonZero(cv2.inRange(roi, low, high)) / ((x2 - x1) * (y2 - y1))

    return (fraction((1066, 951, 1494, 963), (10, 145, 195), (33, 255, 255)) > .5
            and fraction((1066, 1019, 1494, 1031), (10, 145, 195), (33, 255, 255)) > .5
            and fraction((842, 468, 933, 565), (145, 113, 140), (178, 255, 255)) > .22)


def trial_status_target(
    frame: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> tuple[int, int] | None:
    """Only the supported status sheets, never a generic confirmation."""
    from module.expert import material_sheet

    if not trial_status_layout(frame):
        return None
    scale = frame.shape[0] / 1440
    x, y = round(760 * scale), round(170 * scale)
    tokens, centers = _safe_ocr(frame[y:round(1080 * scale), x:round(1800 * scale)], ocr_fn=ocr_fn)
    if material_sheet.layout(frame):
        return material_sheet.button(tokens, centers)
    if charge_status_layout(frame):
        return _charge_button(tokens, centers)
    if len(tokens) != len(centers) or any(k in "".join(tokens) for k in ("放弃", "取消", "是否", "退出", "重试")):
        return None
    anchors = {"状态效果": (1280, 245), "追加的苦难": (1042, 485), "层数": (1616, 488), "确认": (1314, 990)}
    for name, (px, py) in anchors.items():
        if tokens.count(name) != 1:
            return None
        cx, cy = centers[tokens.index(name)]
        if abs((cx + x) / scale - px) > 32 or abs((cy + y) / scale - py) > 20:
            return None
    if [t for t, (_, cy) in zip(tokens, centers) if (y + cy) / scale > 930] != ["确认"]:
        return None
    cx, cy = centers[tokens.index("确认")]
    return x + cx, y + cy


def guided_winrate_target(
    frame: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> tuple[int, int] | None:
    """Locate the highlighted lower win-rate button, never an ordinary orange gear alone."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        return None
    h, w = frame.shape[:2]
    scale = h / 1440.0
    if h < 540 or abs(w / h - 16 / 9) > 0.02:
        return None
    # The yellow pointer covers the first character of 胜率. Its position and
    # the adjacent dimmed 伤害 button distinguish it from normal manual play.
    arrow = frame[round(1300 * scale):round(1370 * scale), round(1950 * scale):round(2010 * scale)]
    hsv = cv2.cvtColor(arrow, cv2.COLOR_BGR2HSV)
    pointer_area = cv2.countNonZero(cv2.inRange(hsv, (18, 180, 235), (40, 255, 255))) / (scale * scale)
    if pointer_area < 220:
        return None
    gear = _detect_orange_gear_center(frame, scale)
    if not gear or not (1790 <= gear[0] / scale <= 1950 and 1190 <= gear[1] / scale <= 1310):
        return None
    x, y = round(1900 * scale), round(1235 * scale)
    tokens, centers = _safe_ocr(frame[y:, x:round(2220 * scale)], ocr_fn=ocr_fn)
    if len(tokens) != len(centers) or any(m in " ".join(tokens) for m in NON_COMBAT_REJECT_MARKERS):
        return None
    rates, damage = [], []
    for token, (cx, cy) in zip(tokens, centers):
        px, py = (x + cx) / scale, (y + cy) / scale
        # On downscaled F13 frames only the second glyph survives. Require
        # a prominent pointer and the narrow right-hand part of the label.
        partial = token == "率" and pointer_area >= 500 and 2040 <= px <= 2085 and 1315 <= py <= 1350
        if partial or (token in {"胜率", "酷率"} and 2015 <= px <= 2095 and 1300 <= py <= 1365):
            rates.append((x + cx, y + cy))
        if token == "伤害" and 1970 <= px <= 2050 and 1370 <= py <= 1430:
            damage.append((x + cx, y + cy))
    if len(rates) != 1 or len(damage) != 1 or damage[0][1] - rates[0][1] < 36 * scale:
        return None
    return rates[0]


def classify_mirror_screen(
    frame_bgr: np.ndarray | None,
    *,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> ScreenState:
    """Classify mirror dungeon screen with strict mutual-exclusion priority.

    Priority order:
    1. ego_gift: Gift cards detected via template >= 1 -> parse selection ratio + confirm button.
    2. battle_select: Orange START gear present + winrate/start marker (excluding reject markers).
    3. reward_card: Encounter reward cards template/OCR.
    4. theme_pack: Theme pack selection screen.
    5. shop: Mirror shop screen.
    6. event: Mirror choice event.
    7. settlement: Combat victory/defeat settlement.
    8. map_road: Node map / exploration.
    9. unknown: Fallthrough.
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or frame_bgr.ndim < 3:
        return ScreenState(scene="unknown", confidence=0.0, reason="empty_frame")

    h, w = frame_bgr.shape[:2]
    scale = h / 1440.0

    # -------------------------------------------------------------------------
    # 1. ego_gift (Highest Certainty)
    # -------------------------------------------------------------------------
    cards = detect_gift_cards_bgr(frame_bgr, threshold=0.72)
    if cards:
        # Bottom-right ROI (x=0.80..0.98, y=0.72..0.88)
        rx1, rx2 = int(w * 0.80), int(w * 0.98)
        ry1, ry2 = int(h * 0.72), int(h * 0.88)
        select_roi = frame_bgr[ry1:ry2, rx1:rx2]

        tokens, centers = _safe_ocr(select_roi, ocr_fn=ocr_fn)
        ratio = parse_selection_ratio(tokens)
        selected_count, required_count = ratio if ratio else (0, 2)

        confirm_pos: tuple[int, int] | None = None
        for i, tok in enumerate(tokens):
            if "选择" in tok or "SELECT" in tok.upper():
                if i < len(centers):
                    confirm_pos = (centers[i][0] + rx1, centers[i][1] + ry1)
                break

        if confirm_pos is None:
            # Fallback to confirm button template
            matched, _, pos = _match_template_presence(
                frame_bgr,
                "assets/images/default/zh_cn/mirror/road_in_mir/acquire_ego_gift_select_assets.png",
                threshold=0.70,
                roi=(rx1, ry1, rx2, int(h * 0.95)),
            )
            if matched:
                confirm_pos = pos
            else:
                confirm_pos = (int(round(2264 * scale)), int(round(1158 * scale)))

        return ScreenState(
            scene="ego_gift",
            cards=cards,
            selected_count=selected_count,
            required_count=required_count,
            confirm_pos=confirm_pos,
            confidence=0.95,
            reason="gift_card_template",
            ocr_tokens=tokens,
        )

    # -------------------------------------------------------------------------
    # 2. battle_select (Orange Gear + Winrate/Start Marker)
    # -------------------------------------------------------------------------
    gear_center = _detect_orange_gear_center(frame_bgr, scale)
    if gear_center is not None:
        guided = guided_winrate_target(frame_bgr, ocr_fn=ocr_fn)
        if guided is not None:
            return ScreenState(
                scene="battle_select", confirm_pos=guided, confidence=0.95,
                reason="guided_winrate", ocr_tokens=["伤害"],
            )
        btn_crop = _battle_button_crop(frame_bgr, scale, gear_center)
        btn_tokens, _ = _safe_ocr(btn_crop, ocr_fn=ocr_fn)
        btn_text = " ".join(btn_tokens)

        is_rejected = any(m in btn_text for m in NON_COMBAT_REJECT_MARKERS)
        has_select_marker = (
            any(k in btn_text.upper() for k in SELECT_STRONG_MARKERS_EN)
            or any(k in btn_text for k in SELECT_STRONG_MARKERS_ZH)
            or "伤害" in btn_text
        )

        if not is_rejected and (has_select_marker or len(btn_tokens) == 0):
            return ScreenState(
                scene="battle_select",
                confirm_pos=gear_center,
                confidence=0.95,
                reason="orange_gear_and_select_marker",
                ocr_tokens=btn_tokens,
            )

    # -------------------------------------------------------------------------
    # 3. reward_card (Encounter Reward Card Selection)
    # -------------------------------------------------------------------------
    reward_matched, score, pos = _match_template_presence(
        frame_bgr,
        "assets/images/default/share/mirror/road_in_mir/select_encounter_reward_card_assets.png",
        threshold=0.68,
    )
    if not reward_matched:
        reward_matched, score, pos = _match_template_presence(
            frame_bgr,
            "assets/images/default/share/mirror/get_reward_card/get_reward_card_confirm_assets.png",
            threshold=0.68,
        )

    if reward_matched:
        return ScreenState(
            scene="reward_card",
            confirm_pos=pos,
            confidence=round(score, 3),
            reason="reward_card_template",
        )

    # -------------------------------------------------------------------------
    # 4. theme_pack (Theme Pack Selection)
    # -------------------------------------------------------------------------
    tp_matched, tp_score, tp_pos = _match_template_presence(
        frame_bgr,
        "assets/images/default/share/mirror/theme_pack/feature_theme_pack_assets.png",
        threshold=0.70,
    )
    if not tp_matched:
        tp_matched, tp_score, tp_pos = _match_template_presence(
            frame_bgr,
            "assets/images/default/share/mirror/theme_pack/theme_pack_setting_assets.png",
            threshold=0.70,
        )

    if tp_matched:
        return ScreenState(
            scene="theme_pack",
            confirm_pos=tp_pos,
            confidence=round(tp_score, 3),
            reason="theme_pack_template",
        )

    # -------------------------------------------------------------------------
    # 5. shop (Mirror Shop)
    # -------------------------------------------------------------------------
    # 5.0 排除「设置制约」/ 制约挑战界面（含"商店"字样被误判为 shop，需作为独立挑战配置弹窗处理）
    top_left_check = frame_bgr[0 : min(h, int(round(220 * scale))), 0 : min(w, int(round(700 * scale)))]
    tl_chk_tokens, _ = _safe_ocr(top_left_check, ocr_fn=ocr_fn)
    tl_chk_text = " ".join(tl_chk_tokens)
    if "制约" in tl_chk_text or "CONSTRAINT" in tl_chk_text.upper():
        br_x1, br_y1 = int(w * 0.78), int(h * 0.82)
        br_crop = frame_bgr[br_y1 : min(h, int(h * 0.98)), br_x1 : min(w, int(w * 0.98))]
        br_tokens, br_centers = _safe_ocr(br_crop, ocr_fn=ocr_fn)
        c_pos = None
        for i_tok, tok_val in enumerate(br_tokens):
            if any(k in tok_val for k in ("挑战", "CHALLENGE", "确定", "确认", "CONFIRM", "START")):
                if i_tok < len(br_centers):
                    c_pos = (br_centers[i_tok][0] + br_x1, br_centers[i_tok][1] + br_y1)
                break
        if c_pos is None:
            c_pos = (int(round(2274 * scale)), int(round(1303 * scale)))
        return ScreenState(
            scene="challenge_constraints",
            confirm_pos=c_pos,
            confidence=0.95,
            reason="challenge_constraints_screen",
            ocr_tokens=tl_chk_tokens + br_tokens,
        )

    shop_matched, s_score, s_pos = _match_template_presence(
        frame_bgr,
        "assets/images/default/share/mirror/shop/shop_coins_assets.png",
        threshold=0.70,
    )
    if not shop_matched:
        shop_matched, s_score, s_pos = _match_template_presence(
            frame_bgr,
            "assets/images/default/share/mirror/shop/super_shop_assets.png",
            threshold=0.70,
        )

    if shop_matched:
        return ScreenState(
            scene="shop",
            confirm_pos=s_pos,
            confidence=round(s_score, 3),
            reason="shop_template",
        )

    # -------------------------------------------------------------------------
    # 6. event / settlement / map_road via targeted OCR
    # -------------------------------------------------------------------------
    # Sample mid-screen for victory/settlement/event markers (start at y=180 to capture '选项'/'CHOICES' header at y~254)
    mid_crop = frame_bgr[
        min(h - 1, int(round(180 * scale))) : min(h, int(round(1050 * scale))),
        min(w - 1, int(round(600 * scale))) : min(w, int(round(1950 * scale))),
    ]
    mid_tokens, _ = _safe_ocr(mid_crop, ocr_fn=ocr_fn)
    mid_text = " ".join(mid_tokens)
    upper_mid = mid_text.upper()

    if any(k in upper_mid for k in VICTORY_SETTLEMENT_MARKERS_EN) or any(
        k in mid_text for k in VICTORY_SETTLEMENT_MARKERS_ZH
    ):
        return ScreenState(
            scene="settlement",
            confidence=0.88,
            reason="settlement_markers",
            ocr_tokens=mid_tokens,
        )

    if has_defeat_markers(mid_text):
        return ScreenState(
            scene="settlement",
            confidence=0.88,
            reason="defeat_settlement",
            ocr_tokens=mid_tokens,
        )

    if (
        any(k in mid_text for k in ("选项", "选择后，获得", "选择后获得", "判定", "检定", "事件", "通过", "失败"))
        or "CHOICES" in upper_mid
    ):
        return ScreenState(
            scene="event",
            confidence=0.86,
            reason="event_choice_markers",
            ocr_tokens=mid_tokens,
        )

    # Top-left exploration / floor indicator
    top_left_crop = frame_bgr[0 : min(h, int(round(180 * scale))), 0 : min(w, int(round(600 * scale)))]
    tl_tokens, _ = _safe_ocr(top_left_crop, ocr_fn=ocr_fn)
    tl_text = " ".join(tl_tokens)
    if any(k in tl_text for k in ("正在探索", "EXPLORATION", "EXPLORING")):
        return ScreenState(
            scene="map_road",
            confidence=0.85,
            reason="exploration_indicator",
            ocr_tokens=tl_tokens,
        )

    # 战斗中残留展开的 E.G.O 轮盘界面（顶部出现「侵蚀概率 / 更多信息」）：归入 battle_select 以支持原地续跑
    wheel_hdr = frame_bgr[
        min(h - 1, int(round(0.11 * h))) : min(h, int(round(0.32 * h))),
        min(w - 1, int(round(0.15 * w))) : min(w, int(round(0.85 * w))),
    ]
    wh_tokens, _ = _safe_ocr(wheel_hdr, ocr_fn=ocr_fn)
    wh_text = " ".join(wh_tokens)
    if "侵蚀" in wh_text or "更多信息" in wh_text:
        return ScreenState(
            scene="battle_select",
            confidence=0.92,
            reason="ego_wheel_overlay",
            ocr_tokens=wh_tokens,
        )

    # 敌方/角色详情检查抽屉遮挡（误点 Boss 本体弹出）：仅在其余全部场景排除后兜底识别，
    # 绝不劫持 battle_select / ego_gift / reward_card / shop / settlement / event / map_road。
    drawer_matched, drawer_texts = detect_battle_detail_drawer_bgr(frame_bgr, ocr_fn=ocr_fn)
    if drawer_matched:
        return ScreenState(
            scene="battle_detail_drawer",
            confidence=0.92,
            reason="battle_detail_drawer_ocr",
            ocr_tokens=drawer_texts,
        )

    return ScreenState(scene="unknown", confidence=0.0, reason="unrecognized_screen")
