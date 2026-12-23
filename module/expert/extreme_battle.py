"""镜牢 11–15 层极难战斗接管控制器。

在检测到『绝对劣势』或『劣势』拼点时，保留 S3 / 优势技能并用安全低侵蚀度 E.G.O
自动覆写劣势槽位；并在 13 层以上危急开局触发一次性的 MOROSITAS 攻防等均等。
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from copy import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from module.automation import auto
from module.automation.screenshot import ScreenShot
from module.config import cfg
from module.expert import battle_receipts as receipts
from module.expert.battle_telemetry import BattleObservations
from module.expert.progress_watchdog import (
    BATTLE_HARD_LIMIT_SEC,
    NON_COMBAT_REJECT_MARKERS,
    SELECT_STRONG_MARKERS_EN,
    SELECT_STRONG_MARKERS_ZH,
    VICTORY_SETTLEMENT_MARKERS_EN,
    VICTORY_SETTLEMENT_MARKERS_ZH,
    BattleTimeBudget,
    has_defeat_markers,
    valid_marker,
)
from module.logger import log
from module.ocr import ocr

# 2560x1440 基准下的 7 个罪人头像/技能槽默认坐标及动态列点阵参数
_SLOT_X_1440 = (730, 895, 1060, 1225, 1390, 1555, 1720)
_RIBBON_X_1440 = (789, 942, 1096, 1249, 1403, 1557, 1711)
_SLOT_PORTRAIT_Y_1440 = 1305
_LATTICE_CENTER_1440 = 1206.5
_LATTICE_PITCH_1440 = 162.125


@dataclass(frozen=True)
class ExtremeBattleConfig:
    """高层极难战斗控制器配置。"""

    max_turns: int = 60
    morositas_min_floor: int = 8
    morositas_min_hopeless: int = 5
    long_press_sec: float = 0.95
    turn_poll_interval_sec: float = 0.8
    turn_poll_timeout_sec: float = 165.0
    debug_dir: str | None = None
    proactive_heal_hp: int = 55
    proactive_sp_threshold: int = -5
    proactive_heal_cooldown_turns: int = 3
    enable_post_p_tactics: bool = True
    enable_resonance_toggle: bool = False
    enable_focused_redirect: bool | None = False
    combat_tier: str = "auto"


@dataclass
class ExtremeBattleSummary:
    """单场极难战斗结算摘要。"""

    floor: int
    turns: int = 0
    ego_overrides: int = 0
    morositas_used: bool = False
    outcome: str = "victory"
    proactive_heals: int = 0
    proactive_sp_egos: int = 0
    resonance_toggles: int = 0
    min_hp_seen: int | None = None
    focused_redirects: int = 0
    turn_logs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_TEAM_HEAL_EGO_KEYWORDS: tuple[str, ...] = ("液囊", "水袋", "执行", "荆棘花园", "我出剪刀")
_SELF_HEAL_EGO_KEYWORDS: tuple[str, ...] = ("提灯",)
_HEAL_EGO_KEYWORDS: tuple[str, ...] = _TEAM_HEAL_EGO_KEYWORDS + _SELF_HEAL_EGO_KEYWORDS
# Don's scissors need a clash win. Do not rely on a conditional heal on
# a losing / staggered board. Keep owner checks for all other wheels.
_DIRECT_TEAM = tuple(k for k in _TEAM_HEAL_EGO_KEYWORDS if k != "我出剪刀")
_DIRECT_HEAL = _DIRECT_TEAM + _SELF_HEAL_EGO_KEYWORDS
_SP_EGO_KEYWORDS: tuple[str, ...] = ("液囊", "水袋", "表象放射器", "太虚幻境", "空即是色", "盲目")
# 表象放射器保留回理和玫瑰清花用途。不能仅因没有其他候选就把它当作破局牌。
_CLASH_BREAK_EGO_KEYWORDS: tuple[str, ...] = (
    "永劫",
    "蔑视与敬畏",
    "盲目",
    "血肉之茧",
    "血雾",
    "黑檀",
    "黑枝",
    "狐雨",
    "魔弹",
    "拘束",
    "赤瞳",
    "第四根火柴",
    "火柴之焰",
    "三千大世界",
    "障眼把戏",
    "冰结之爪",
    "森罗炎象",
    "执行",
    "覆水难收",
    "迫近之日",
    "渴血",
    "太虚幻境",
    "空即是色",
)
_EGO_CLASH_TIER_BONUS: dict[str, float] = {
    "永劫": 40.0,
    "蔑视与敬畏": 40.0,
    "盲目": 40.0,
    "血肉之茧": 40.0,
    "血雾": 40.0,
    "狐雨": 40.0,
    "拘束": 40.0,
    "魔弹": 32.0,
    "黑檀": 30.0,
    "黑枝": 30.0,
    "赤瞳": 28.0,
    "第四根火柴": 26.0,
    "火柴之焰": 26.0,
    "三千大世界": 26.0,
    "障眼把戏": 24.0,
    "冰结之爪": 24.0,
    "执行": 22.0,
    "覆水难收": 22.0,
    "森罗炎象": 22.0,
    "渴血": 20.0,
    "迫近之日": 14.0,
    "太虚幻境": 14.0,
    "空即是色": 12.0,
}
_AOE_BURST_EGO_KEYWORDS: tuple[str, ...] = (
    "水袋",
    "液囊",
    "障眼把戏",
    "冰结之爪",
    "黑檀枝干",
    "第四根火柴",
    "火柴之焰",
    "三千大世界",
    "表象放射器",
    "太虚幻境",
    "乌瞰刀",
    "盲目",
    "黑檀",
    "黑枝",
    "拘束",
    "提灯",
    "狐雨",
    "执行",
    "荆棘花园",
    "覆水难收",
)
_ARCHETYPE_PREFERRED_SINS: dict[str, list[str]] = {
    "bleed": ["lust", "envy"],
    "burn": ["wrath", "lust"],
    "poise": ["pride", "envy"],
    "tremor": ["sloth", "wrath"],
    "rupture": ["gluttony", "gloom"],
    "sinking": ["gloom", "envy"],
    "charge": ["envy", "gloom"],
    "slash": ["lust", "wrath", "pride"],
}

_SLOT_HP_CX_1440 = (688, 849, 1010, 1174, 1336, 1500, 1660)
_SLOT_SP_CX_1440 = (762, 924, 1086, 1249, 1409, 1572, 1734)
_SIN_ORDER = ("wrath", "lust", "sloth", "gluttony", "gloom", "pride", "envy")


def _scale() -> float:
    return max(int(getattr(cfg, "set_win_size", 1440) or 1440), 720) / 1440.0


def _default_ocr_text(crop_bgr: np.ndarray, ocr_fn: Callable[[np.ndarray], Any] | None = None) -> str:
    fn = ocr_fn or ocr.run
    res = fn(crop_bgr)
    if res is None:
        return ""
    if isinstance(res, str):
        return res
    if hasattr(res, "txts"):
        txts = getattr(res, "txts", None)
        return " ".join(str(t) for t in txts) if txts is not None else ""
    if isinstance(res, dict):
        txts = res.get("txts")
        return " ".join(str(t) for t in txts) if txts is not None else ""
    return str(res)


def _safe_color_screenshot(retries: int = 5) -> np.ndarray | None:
    """获取全彩 BGR 截图，容忍过场黑屏期返回 None。"""
    for _ in range(max(1, retries)):
        try:
            pil = ScreenShot.take_screenshot(False)
        except Exception:
            pil = None
        if pil is not None:
            arr = np.array(pil)
            if arr.ndim == 3 and arr.shape[2] == 4:
                return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            if arr.ndim == 3:
                return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            if arr.ndim == 2:
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        time.sleep(0.35)
    return None


def classify_clash_badge_bgr(
    patch_bgr: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> str:
    """判定技能槽右下角的拼点预估标签。"""
    if patch_bgr is None or getattr(patch_bgr, "size", 0) == 0:
        return "unknown"

    if patch_bgr.ndim == 3 and patch_bgr.shape[2] >= 3:
        b = patch_bgr[:, :, 0].astype(np.int16)
        g = patch_bgr[:, :, 1].astype(np.int16)
        r = patch_bgr[:, :, 2].astype(np.int16)
        red_mask = (r > 165) & ((r - g) > 70) & ((r - b) > 70)
        red_count = int(red_mask.sum())
    else:
        red_count = 0

    if red_count < 12 and ocr_fn is None:
        return "favorable"

    txt = _default_ocr_text(patch_bgr, ocr_fn=ocr_fn)
    if "绝对劣势" in txt:
        return "绝对劣势"
    if "劣势" in txt:
        return "劣势"
    if "均势" in txt:
        return "均势"
    if "绝对优势" in txt:
        return "绝对优势"
    if "优势" in txt:
        return "优势"
    if red_count >= 12:
        return "劣势"
    return "favorable"


def slot_has_s3_glow(frame_bgr: np.ndarray | None, slot_x: int, scale: float = 1.0) -> bool:
    """检测技能槽外圈是否存在 S3 亮青色/金色花瓣光晕，避免误覆盖爆发 3 技能。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or frame_bgr.ndim < 3:
        return False
    h, w = frame_bgr.shape[:2]
    y1 = max(0, min(h - 1, int(round(960 * scale))))
    y2 = max(y1 + 1, min(h, int(round(1080 * scale))))
    x1 = max(0, min(w - 1, int(round((slot_x - 65) * scale))))
    x2 = max(x1 + 1, min(w, int(round((slot_x + 65) * scale))))
    crop = frame_bgr[y1:y2, x1:x2]
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    cyan_aura = (b > 180) & (g > 115) & (r < 145)
    return int(cyan_aura.sum()) >= 220


def _has_zero_corrosion(text: str) -> bool:
    return bool(re.search(r"(?<!\d)0%", text or ""))


# The alternating red ENEMY label can be dimmed or partially clipped.
# Padding that same frame cannot reveal the hidden wave.
_ENEMY_COUNTER = re.compile(r"ENEMY|\b(?:AWENE|NEM)\b", re.IGNORECASE)


def _wave_fraction(text: str) -> str:
    # ENEMY and WAVE alternate in the same box in chain battles. Even an
    # apparently valid fraction such as 7/10 can be an enemy counter.
    fractions = re.findall(r"\b([0-9]{1,2}/[0-9]{1,2})\b", text)
    if len(fractions) != 1 or _ENEMY_COUNTER.search(text):
        return ""
    current, total = map(int, fractions[0].split("/"))
    return fractions[0] if 1 <= current <= total <= 10 else ""


def _read_turn_digits(crop: np.ndarray) -> str:
    """Recognize an isolated upright TURN value when text detection skipped its box."""
    if crop.shape[0] < 90 or abs(crop.shape[1] / crop.shape[0] - 220 / 180) > 0.03:
        return ""
    # The input is the tight 15,15..235,195 HUD. Keep the entire number
    # well inside its panel, including the left edge of multi-digit turns.
    panel = cv2.resize(crop, (220, 180))[102:157, 81:175]
    if panel.ndim == 3:
        panel = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    _, _, stats, _ = cv2.connectedComponentsWithStats((panel > 150).astype(np.uint8))
    glyphs = sorted(stats[1:].tolist())
    if not 1 <= len(glyphs) <= 3:
        return ""
    if any(not (8 <= y <= 14 and 7 <= w <= 18 and 32 <= h <= 38 and 110 <= area <= 480)
           for _, y, w, h, area in glyphs):
        return ""
    if any(not 3 <= b[0] - a[0] - a[2] <= 9 for a, b in zip(glyphs, glyphs[1:])):
        return ""
    left, right = glyphs[0][0], glyphs[-1][0] + glyphs[-1][2]
    if abs((left + right) / 2 - 46) > 3:
        return ""
    # RapidOCR persists detector/classifier flags. Only bypass those stages
    # on a local copy, and require both crops to agree on every digit.
    try:
        reader = copy(ocr.engine)
        agreed = ""
        for view in (panel[7:50, left-5:right+5], 255 - panel[:, left-10:right+10]):
            result = reader(cv2.cvtColor(view, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
            if (not result.txts or len(result.txts) != 1 or result.scores is None
                    or len(result.scores) != 1 or not 0.98 <= float(result.scores[0]) <= 1):
                return ""
            value = result.txts[0]
            if (not re.fullmatch(r"[1-9][0-9]{0,2}", value) or len(value) != len(glyphs)
                    or any((g[2] <= 11) != (digit == "1") for g, digit in zip(glyphs, value))
                    or (agreed and agreed != value)):
                return ""
            agreed = value
        return agreed
    except (AttributeError, TypeError, RuntimeError, ValueError, cv2.error):
        return ""


def _read_dimmed_turn(crop: np.ndarray, wave: str, ocr_fn: Callable[[np.ndarray], Any] | None,
                      original: str, padded: str) -> str:
    """亮色战斗背景会吞掉回合数字。仅接受同一帧两档亮度都能读到的相同标记。"""
    current, total = map(int, wave.split("/"))
    if not 1 <= current <= total:
        return ""
    agreed = ""
    first_label = ""
    hud = rf"(?:WAVE\s+{re.escape(wave)}|{re.escape(wave)}\s+WAVE)\s+TURN"
    for alpha in (0.5, 0.26):
        label = _default_ocr_text(cv2.convertScaleAbs(crop, alpha=alpha), ocr_fn=ocr_fn)
        if _wave_fraction(label) != wave:
            return ""
        if not agreed and all(re.fullmatch(hud, s.strip(), re.I) for s in (original, padded, label)):
            return _read_turn_digits(crop)
        # A thin digit can disappear at 26% brightness.
        # Retry only a bare TURN, never a disagreement or an extra number.
        if agreed:
            complete = rf"{hud}\s*{agreed}"
            if re.fullmatch(hud, label.strip(), re.I) and re.fullmatch(complete, first_label.strip(), re.I):
                if crop.ndim == 3:
                    # In color the F13 TURN 4 digit survived only the 50% read.
                    # Check both isolated views instead of another full HUD scan.
                    if all(re.fullmatch(hud, s.strip(), re.I) for s in (original, padded)):
                        return agreed if _read_turn_digits(crop) == agreed else ""
                    return ""
                brighter = _default_ocr_text(cv2.convertScaleAbs(crop, alpha=0.65), ocr_fn=ocr_fn)
                return agreed if re.fullmatch(complete, brighter.strip(), re.I) else ""
        turns = re.findall(r"\bTURN\s*([1-9][0-9]{0,2})\b", label, re.IGNORECASE)
        if len(turns) != 1 or (agreed and agreed != turns[0]):
            return ""
        agreed = turns[0]
        first_label = label
    return agreed


def _read_wave_turn(
    frame_bgr: np.ndarray | None,
    scale: float = 1.0,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> tuple[str, str]:
    """识别左上角当前波次 (如 '1/3') 与回合数。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return ("", "")
    h, w = frame_bgr.shape[:2]
    crop = frame_bgr[
        max(0, min(h - 1, int(round(15 * scale)))) : max(1, min(h, int(round(195 * scale)))),
        max(0, min(w - 1, int(round(15 * scale)))) : max(1, min(w, int(round(235 * scale)))),
    ]
    txt = _default_ocr_text(crop, ocr_fn=ocr_fn)
    wave = _wave_fraction(txt)
    labeled = bool(wave and re.search(r"\bWAVE\b", txt, re.IGNORECASE))
    turn_m = re.search(r"TURN\D*(\d+)", txt, flags=re.IGNORECASE)
    number = turn_m.group(1) if turn_m else ""
    if not wave and (re.search(r"\d+/\d+", txt) or _ENEMY_COUNTER.search(txt)):
        # ENEMY can obscure a digit during the HUD transition. Read only the
        # TURN row, never borrow a wave from another frame or a previous turn.
        if (not number and not re.search(r"\bWAVE\b", txt, re.IGNORECASE)
                and re.search(r"\bTURN\b", txt, re.IGNORECASE) and h >= 184 * scale and w >= 211 * scale):
            row = frame_bgr[round(107 * scale):round(184 * scale), round(20 * scale):round(211 * scale)]
            row_text = _default_ocr_text(row, ocr_fn=ocr_fn).strip()
            match = re.fullmatch(r"TURN\s*([1-9][0-9]{0,2})", row_text, re.I)
            number = match.group(1) if match else ""
            # At 720p the red label can disappear altogether (6/12 TURN).
            # Recover digits only if neither read offered a conflicting value.
            if row_text.upper() == "TURN" and re.fullmatch(
                    r"\d{1,2}/\d{1,2}\s+TURN", _ENEMY_COUNTER.sub(" ", txt).strip(), re.I):
                number = _read_turn_digits(crop)
        return "", number
    # The tight crop can merge the WAVE digits with the left edge of the HUD.
    # Retry the same frame with its original padding. Never combine conflicting reads.
    if ((not labeled and number) or (wave and not number)) and h >= 190 * scale and w >= 235 * scale:
        padded = _default_ocr_text(frame_bgr[:round(190 * scale), :round(235 * scale)], ocr_fn=ocr_fn)
        padded_wave = _wave_fraction(padded)
        turn = re.search(r"TURN\D*(\d+)", padded, flags=re.IGNORECASE)
        if _ENEMY_COUNTER.search(padded):
            return "", number
        if (padded_wave and turn and (not wave or wave == padded_wave)
                and (labeled or re.search(r"\bWAVE\b", padded, re.IGNORECASE))
                and (not turn_m or number == turn.group(1))):
            return padded_wave, turn.group(1)
        if (labeled and wave == padded_wave and not turn_m and not turn
                and re.search(r"\bTURN\b", txt, re.IGNORECASE)
                and re.search(r"\bTURN\b", padded, re.IGNORECASE)):
            number = _read_dimmed_turn(crop, wave, ocr_fn, txt, padded)
            if not number and _fielded_bar(frame_bgr) == (1, 5):
                # A single survivor can leave TURN readable but the digit
                # undetected in both large crops. Keep the same frame.
                row = frame_bgr[round(108 * scale):round(184 * scale), round(15 * scale):round(213 * scale)]
                match = re.fullmatch(r"TURN\s*([1-9][0-9]{0,2})", _default_ocr_text(row, ocr_fn=ocr_fn).strip(), re.I)
                number = match.group(1) if match else ""
            return wave, number
    return (wave if labeled else "", number)


@dataclass
class _RoseSign:
    """A railway pack can contain several unrelated bosses. Scope the tactic to the visible wave."""

    railway: bool
    wave: str = ""
    selections: int = 0
    confirmed: bool = False

    def observe(self, frame: np.ndarray, wave: str) -> tuple[bool, bool]:
        """Return active and first confirmation. An unreadable wave needs fresh evidence."""
        if wave and wave != self.wave:
            self.wave, self.selections, self.confirmed = wave, 0, False
        if wave and self.confirmed:
            return True, False
        self.selections += 1
        # Allow for a hidden name during the opening and delayed spawns on the railway.
        if wave and self.selections > 2 and not (self.railway and self.selections % 4 == 0):
            return False, False
        if getattr(frame, "size", 0) == 0:
            return False, False
        h, w = frame.shape[:2]
        crop = frame[int(0.08 * h) : int(0.55 * h), int(0.08 * w) : int(0.92 * w)]
        if not crop.size:
            return False, False
        label = "".join(_default_ocr_text(crop).lower().split())
        if not any(token in label for token in ("玫瑰告示牌", "玫瑰指示牌", "signofroses")):
            return False, False
        if wave:
            self.confirmed = True
        return True, bool(wave) or self.selections == 1


def _save_debug_jpeg(frame_bgr: np.ndarray | None, out_path: Path) -> None:
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return
    h, w = frame_bgr.shape[:2]
    resized = cv2.resize(frame_bgr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 80])


def _perspective_ribbon_x_1440(cx_1440: float) -> float:
    """按屏幕横坐标线性透视修正技能栏右下角拼点条中心 X（1440p 基准）。"""
    return float(cx_1440) + 42.5 - 0.028 * (float(cx_1440) - _LATTICE_CENTER_1440)


def _parse_ribbon_text(txt: str, crimson_px: int = 0, scale2: float = 1.0) -> str | None:
    """解析拼点条 OCR 文本：正向词优先于负面词，容忍轻微残缺字。"""
    if not txt:
        return None
    if any(k in txt for k in ("绝对优势", "优势", "单方面", "攻击", "反击", "均势")) or (
        "优" in txt and "劣" not in txt
    ):
        return "favorable"
    if "绝对劣势" in txt:
        return "绝对劣势"
    if "劣势" in txt or ("劣" in txt and "优" not in txt):
        return "绝对劣势" if ("绝" in txt or "对" in txt) else "劣势"
    if "绝" in txt and "优" not in txt and ("对" in txt or "势" in txt or crimson_px >= int(round(120 * scale2))):
        return "绝对劣势"
    return None


def _bright_upper_skill(frame: np.ndarray, x: float, scale: float) -> bool:
    """Resolve a raised skill when the stage shines through the empty lower tile."""
    if (not .5 <= scale <= 1 or frame.shape != (round(1440*scale), round(2560*scale), 3)
            or frame.dtype != np.uint8 or not np.isfinite(x)):
        return False
    index = round((x - _LATTICE_CENTER_1440) / _LATTICE_PITCH_1440)
    if abs(index) > 3 or abs(x - (_LATTICE_CENTER_1440 + index * _LATTICE_PITCH_1440)) > 1:
        return False
    # Perspective brings the outside action icons closer to the center
    # than their portraits. Compare their painted areas, away from the seam.
    cx = 1280 + .84 * (x - 1280)
    column = frame[:, round((cx-45)*scale):round((cx+45)*scale)]
    upper = column[round(1030*scale):round(1111*scale)]
    lower = column[round(1154*scale):round(1210*scale)]

    def colored(tile):
        return cv2.inRange(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV), (0, 183, 151), (179, 255, 255)).mean() / 255

    def edges(tile):
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        return np.abs(cv2.Sobel(gray, cv2.CV_16S, 1, 0)).mean()

    if colored(lower) > .01 or colored(upper) < .06:
        return False
    strength = edges(upper)
    return bool(strength >= 55 and strength >= 1.15 * edges(lower) and _fielded_bar(frame) == (7, 7))


def _classify_ribbon_at_cx_bgr(
    frame_bgr: np.ndarray | None,
    ribbon_cx_1440: float,
    col_x_1440: float,
    scale: float = 1.0,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
    *,
    strict: bool = False,
    expected_row: int | None = None,
    unopposed_only: bool = False,
) -> str:
    """精确去斜裁剪并识别单个技能列（含上下排）的拼点标签，修复『绝』字误判与上排偏心漏检。"""
    if (
        frame_bgr is None
        or getattr(frame_bgr, "size", 0) == 0
        or frame_bgr.ndim < 3
    ):
        return "unknown"

    h, w = frame_bgr.shape[:2]
    cx = int(round(ribbon_cx_1440 * scale))
    sx = int(round(col_x_1440 * scale))

    top_box = frame_bgr[
        max(0, min(h - 1, int(round(1035 * scale)))) : max(1, min(h, int(round(1125 * scale)))),
        max(0, min(w - 1, sx - int(round(42 * scale)))) : max(1, min(w, sx + int(round(42 * scale)))),
    ]
    bot_box = frame_bgr[
        max(0, min(h - 1, int(round(1150 * scale)))) : max(1, min(h, int(round(1240 * scale)))),
        max(0, min(w - 1, sx - int(round(42 * scale)))) : max(1, min(w, sx + int(round(42 * scale)))),
    ]
    top_std = float(top_box.std()) if top_box.size else 0.0
    bot_std = float(bot_box.std()) if bot_box.size else 0.0
    top_mean = float(top_box.mean()) if top_box.size else 0.0
    bot_mean = float(bot_box.mean()) if bot_box.size else 0.0
    top_max = float(top_box.max()) if top_box.size else 0.0
    top_active = ((top_std > bot_std * 1.08 and top_mean > 40.0) or (bot_mean < 48.0 and top_max > 60.0)
                  or (expected_row is None and _bright_upper_skill(frame_bgr, col_x_1440, scale)))

    half_w = max(8, int(round(72 * scale)))
    half_h = max(8, int(round(44 * scale)))
    s_w = max(8, int(round(58 * scale)))
    s_h = max(4, int(round(14 * scale)))
    pad_y = max(8, int(round(20 * scale)))
    pad_x = max(12, int(round(28 * scale)))
    scale2 = scale * scale

    def _extract_strip(cy_1440: float) -> tuple[np.ndarray, int, int, int, int, int, float, float] | None:
        cy = int(round(cy_1440 * scale))
        x1, x2 = max(0, cx - half_w), min(w, cx + half_w)
        y1, y2 = max(0, cy - half_h), min(h, cy + half_h)
        patch = frame_bgr[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        ph, pw = patch.shape[:2]
        rot_mat = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), -28.0, 1.0)
        rot = cv2.warpAffine(patch, rot_mat, (pw, ph), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        strip = rot[
            max(0, ph // 2 - s_h) : min(ph, ph // 2 + s_h),
            max(0, pw // 2 - s_w) : min(pw, pw // 2 + s_w),
        ]
        if strip.size == 0:
            return None
        core = rot[
            max(0, ph // 2 - max(4, int(round(11 * scale)))) : min(ph, ph // 2 + max(4, int(round(11 * scale)))),
            max(0, pw // 2 - max(6, int(round(32 * scale)))) : min(pw, pw // 2 + max(8, int(round(52 * scale)))),
        ]
        if core.size == 0:
            core = strip
        cb = core[:, :, 0].astype(np.int16)
        cg = core[:, :, 1].astype(np.int16)
        cr = core[:, :, 2].astype(np.int16)
        crimson = int(((cr > 130) & (cg < 85) & ((cr - cg) > 65)).sum())
        core_mid = core[:, max(0, core.shape[1] // 6) : max(1, core.shape[1] - core.shape[1] // 6)]
        if core_mid.size == 0:
            core_mid = core
        cmb = core_mid[:, :, 0].astype(np.int16)
        cmg = core_mid[:, :, 1].astype(np.int16)
        cmr = core_mid[:, :, 2].astype(np.int16)
        crimson_mid = int(((cmr > 130) & (cmg < 85) & ((cmr - cmg) > 65) & (cmr > cmb + 40)).sum())
        gold = int(((cr > 165) & (cg >= 110) & (cb < 85) & ((cr - cb) > 95)).sum())
        indigo = int(((cb > 145) & ((cb - cg) > 55) & ((cb - cr) > 55)).sum())
        sb = strip[:, :, 0].astype(np.int16)
        sg = strip[:, :, 1].astype(np.int16)
        sr = strip[:, :, 2].astype(np.int16)
        dark_frac = float(((sr < 55) & (sg < 55) & (sb < 55)).mean())
        cdiff = np.clip(sr - np.maximum(sg, sb), 0, 255).astype(np.uint8)
        crimson_x_trans = float(np.abs(np.diff((cdiff > 60).astype(np.int8), axis=1)).sum()) / max(1, cdiff.shape[0])
        return strip, crimson, gold, indigo, crimson_mid, int(core.shape[0] * core.shape[1]), dark_frac, crimson_x_trans

    def _pad_for_ocr(img_bgr: np.ndarray, *, border_val: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
        up = cv2.resize(img_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        return cv2.copyMakeBorder(up, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=border_val)

    if expected_row is not None:
        top_active = bool(expected_row)
    if strict:
        # The fast scan treats "not red" as safe. A post-action receipt
        # requires a legible label on the active row, not the other tile.
        for cy in ((1122.0, 1106.0) if top_active else (1189.0,)):
            ext = _extract_strip(cy)
            if ext is None:
                continue
            strip, crimson = ext[:2]
            channel = cv2.cvtColor(strip[:, :, 2], cv2.COLOR_GRAY2BGR)
            text = _default_ocr_text(_pad_for_ocr(channel), ocr_fn=ocr_fn).replace(" ", "")
            if unopposed_only:
                if text.strip() == "单方面攻击":
                    return "单方面攻击"
                continue
            if "劣" in text:
                return "绝对劣势" if "绝" in text else "劣势"
            if any(word in text for word in ("优势", "均势", "单方面攻击")):
                return "favorable"
            if crimson >= round(120 * scale2):
                # On red-on-red ribbons a single channel can lose all strokes.
                b, g, r = cv2.split(strip)
                diff = cv2.subtract(r, cv2.max(b, g))
                mask = 255 - cv2.add(diff, diff)
                clean = _pad_for_ocr(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), border_val=(255, 255, 255))
                red = _default_ocr_text(clean, ocr_fn=ocr_fn).replace(" ", "")
                if "劣" in red:
                    return "绝对劣势" if "绝" in red else "劣势"
                return "unknown"
        return "unknown"

    primary_cy = 1122.0 if top_active else 1189.0
    if ocr_fn is not None:
        ext = _extract_strip(primary_cy)
        if ext is None:
            return "favorable"
        strip, crimson, _, _, _, _, _, _ = ext
        r_bgr = cv2.cvtColor(strip[:, :, 2], cv2.COLOR_GRAY2BGR)
        txt = _default_ocr_text(_pad_for_ocr(r_bgr), ocr_fn=ocr_fn)
        return _parse_ribbon_text(txt, crimson_px=crimson, scale2=scale2) or "favorable"

    cy_candidates = (1122.0, 1106.0, 1189.0) if top_active else (1189.0,)
    for idx_c, cy_cand in enumerate(cy_candidates):
        ext = _extract_strip(cy_cand)
        if ext is None:
            continue
        strip, crimson, gold, indigo, crimson_mid, core_pixels, dark_frac, crimson_x_trans = ext

        # 金色「优势/绝对优势」零 OCR 快返
        if gold >= int(round(260 * scale2)) and gold > crimson * 1.5:
            return "favorable"

        # 实证：所有真实「劣势/绝对劣势」拼点条均有明显猩红像素 (>=90*scale2)；
        # 低于 75*scale2 的「单方面攻击/守备/空槽」直接零 OCR 跳过，根治空检与耗时暴涨。
        if crimson < int(round(75 * scale2)):
            continue

        r_bgr = cv2.cvtColor(strip[:, :, 2], cv2.COLOR_GRAY2BGR)
        parsed = _parse_ribbon_text(_default_ocr_text(_pad_for_ocr(r_bgr)), crimson_px=crimson, scale2=scale2)
        if parsed is not None:
            return parsed

        # 仅当确实存在黑底拼点条且红像素较高时，才运行二次通道 OCR（过滤红背景/暴怒技能图标/气泡）
        has_dark_crimson_banner = dark_frac >= 0.15 and crimson >= int(round(200 * scale2))
        if has_dark_crimson_banner:
            sb = strip[:, :, 0].astype(np.int16)
            sg = strip[:, :, 1].astype(np.int16)
            sr = strip[:, :, 2].astype(np.int16)
            inv_cdiff = 255 - np.clip((sr - np.maximum(sg, sb)) * 2, 0, 255).astype(np.uint8)
            parsed_cdiff = _parse_ribbon_text(
                _default_ocr_text(
                    _pad_for_ocr(cv2.cvtColor(inv_cdiff, cv2.COLOR_GRAY2BGR), border_val=(255, 255, 255))
                ),
                crimson_px=crimson,
                scale2=scale2,
            )
            if parsed_cdiff is not None:
                return parsed_cdiff

            parsed_col = _parse_ribbon_text(_default_ocr_text(_pad_for_ocr(strip)), crimson_px=crimson, scale2=scale2)
            if parsed_col is not None:
                return parsed_col

            if indigo >= int(round(200 * scale2)):
                inv_b = 255 - strip[:, :, 0]
                parsed_inv_b = _parse_ribbon_text(
                    _default_ocr_text(_pad_for_ocr(cv2.cvtColor(inv_b, cv2.COLOR_GRAY2BGR))),
                    crimson_px=crimson,
                    scale2=scale2,
                )
                if parsed_inv_b is not None:
                    return parsed_inv_b

        # 严格限定像素兜底：仅主行底排(cy=1189, idx_c=0) + 存在黑底拼点条(dark_frac>=0.20)
        # + 具文字笔画密度(crimson_x_trans>=4.0)，彻底杜绝红背景/暴怒图标/对话气泡误判绝对劣势。
        if (
            idx_c == 0
            and cy_cand == 1189.0
            and dark_frac >= 0.20
            and crimson_x_trans >= 4.0
            and crimson >= int(round(350 * scale2))
            and crimson_mid >= int(round(280 * scale2))
            and gold < crimson * 0.30
            and (crimson / max(1, core_pixels)) < 0.72
        ):
            return "绝对劣势"

        if idx_c == 0 and max(crimson, gold) >= int(round(120 * scale2)):
            break

    return "favorable"


def _loaded_clash_recheck(initial, scale, marker, x, ribbon):
    """Require a second forecast on the same loaded skill before replacing or cancelling it."""
    from module.expert.screen_state import trial_status_layout

    def same_slot(board):
        return (board is not None and receipts.ego_badge(board, x, scale) and not trial_status_layout(board)
                and _selection_buttons(board, scale) and _read_wave_turn(board, scale) == marker)

    if not all(marker) or not same_slot(initial):
        return None
    time.sleep(.12)
    fresh = _safe_color_screenshot(retries=1)
    if fresh is None or np.shares_memory(initial, fresh) or not same_slot(fresh):
        return None
    if receipts.different_skill(receipts.skill_icon(initial, x, scale), receipts.skill_icon(fresh, x, scale)):
        return None
    value = _classify_ribbon_at_cx_bgr(fresh, ribbon_cx_1440=ribbon, col_x_1440=x, scale=scale, strict=True)
    return None if value == "unknown" else value


def _recover_unreadable_clash(frame: np.ndarray, scale: float, marker: tuple[str, str],
                             x: float, ribbon: float) -> str | None:
    """After a badge appeared, require two new, agreeing readings before changing the card."""
    from module.expert.screen_state import trial_status_layout

    if (not all(marker) or trial_status_layout(frame) or not receipts.ego_badge(frame, x, scale)
            or not _selection_buttons(frame, scale) or _read_wave_turn(frame, scale) != marker):
        return None
    time.sleep(.15)
    fresh = _safe_color_screenshot(retries=1)
    if (fresh is None or np.shares_memory(frame, fresh) or fresh.shape != frame.shape
            or receipts.different_skill(receipts.skill_icon(frame, x, scale), receipts.skill_icon(fresh, x, scale))):
        return None
    result = _classify_ribbon_at_cx_bgr(fresh, ribbon_cx_1440=ribbon, col_x_1440=x, scale=scale, strict=True)
    if result not in ("favorable", "绝对劣势", "劣势"):
        return None
    return result if _loaded_clash_recheck(fresh, scale, marker, x, ribbon) == result else None


def _upper_lane(col: dict) -> tuple[int, int, int] | None:
    """Seven-slot 1440p bar: idle upper tile, raised ribbon and original lower tile."""
    i, x = col.get("col_idx"), col.get("cx")
    if (type(i) is not int or i not in (0, 1, 2, 4, 5, 6) or col.get("is_portrait") is not True
            or col.get("bar_adjusted") or col.get("solo_chain") or x != col.get("owner_portrait_cx")
            or not isinstance(x, (int, float)) or not abs(x - _LATTICE_CENTER_1440 - (i-3)*_LATTICE_PITCH_1440) <= 1
            or not isinstance(col.get("ribbon_x"), (float, int))
            or not abs(col["ribbon_x"] - _perspective_ribbon_x_1440(x)) <= .1):
        return None
    # The rear row has a 125px pitch, the front 153px. An active upper
    # skill moves toward the viewer (same projection as _bright_upper_skill).
    return 1212 + (i-3)*125, round(1280 + .84*(x-1280) + 36), 1211 + (i-3)*153


def _lower_skill_visible(frame: np.ndarray, col: dict, lane: tuple[int, int, int]) -> bool:
    # The inactive upper tile is dim but still has detail. Exclude a
    # bright effect, missing tile or active upper skill behind an overlay.
    button, _, lower = lane
    thumb = frame[1011:1040, button-18:button+19]
    active = frame[1128:1170, lower-29:lower+29]
    x = col["cx"]
    return bool(thumb.std() >= 5 and 25 <= int(thumb.max()) <= 110 and active.std() >= 35
                and not classify_column_sins_bgr(frame, x, 1.)[2] and not receipts.ego_badge(frame, x, 1.))


def _missed_lower_warning(frame: np.ndarray, col: dict) -> bool:
    """A bright neighbouring tile can end the fast scan before the actual lower ribbon."""
    lane = _upper_lane(col)
    if not lane or frame.shape != (1440, 2560, 3) or frame.dtype != np.uint8:
        return False
    # F15 T5 slot six: 765 crimson pixels on the lower label. Colour alone
    # only schedules a strict read, never a toggle or E.G.O request.
    center = round(col["ribbon_x"])
    b, g, r = cv2.split(frame[1171:1207, center-40:center+41].astype(np.int16))
    red = (r > 130) & (g < 85) & (r-b > 40) & (r-g > 65)
    if (red.sum() < 600 or not _lower_skill_visible(frame, col, lane) or _fielded_bar(frame) != (7, 7)
            or receipts.staggered(frame, col["cx"], 1., _default_ocr_text)):
        return False
    return _classify_ribbon_at_cx_bgr(
        frame, ribbon_cx_1440=col["ribbon_x"], col_x_1440=col["cx"], scale=1., strict=True, expected_row=0,
    ) == "绝对劣势"


def _try_noir_upper(col: dict, before: np.ndarray, observation: dict) -> bool:
    """Try the existing free switch. Neither a changed board nor a blank ribbon is a receipt."""
    lane = _upper_lane(col)
    if (not lane or not isinstance(before, np.ndarray) or before.shape != (1440, 2560, 3)
            or before.dtype != np.uint8 or not valid_marker(observation.get("marker"))):
        return False
    wave, total, turn = observation["marker"]
    marker = f"{wave}/{total}", str(turn)
    button, banner, lower = lane
    x = col["cx"]
    result = dict(slot=col["col_idx"]+1, state="unverified")
    observation.setdefault("upper_switches", []).append(result)
    if not _lower_skill_visible(before, col, lane):
        return False
    face = _portrait_samples(before, [col])
    icon = receipts.skill_icon(before, lower, 1.)

    def original(board: np.ndarray, start: float) -> bool:
        return (isinstance(board, np.ndarray) and board.shape == before.shape and board.dtype == np.uint8
                and not np.shares_memory(before, board) and _lower_skill_visible(board, col, lane)
                and _portrait_moves(face, _portrait_samples(board, [col])).get(x) == x
                and receipts.same_skill_art(icon, receipts.skill_icon(board, lower, 1.))
                and not receipts.staggered(board, x, 1., _default_ocr_text)
                and _loaded_chain_gear(board) == gear and _read_wave_turn(board, 1.) == marker
                and _classify_ribbon_at_cx_bgr(board, ribbon_cx_1440=col["ribbon_x"], col_x_1440=x,
                                               scale=1., strict=True, expected_row=0) == "绝对劣势"
                and time.monotonic() - start <= 2.5)

    # Other portraits may already have acted since assignment. The old
    # screen locates the owner, but cannot authorize a different input.
    result["state"] = "lost_board"
    gear = _detect_orange_gear_center(before, 1.)
    if not gear:
        return False
    started = time.monotonic()
    current = _safe_color_screenshot(retries=1)
    if not original(current, started):
        return False
    auto.check_stop()
    if auto.mouse_click(button, 1025) is not True:
        result["state"] = "rejected"
        return False
    previous = current
    for delay in (.35, .12):
        time.sleep(delay)
        started = time.monotonic()
        frame = _safe_color_screenshot(retries=1)
        if (not isinstance(frame, np.ndarray) or frame.shape != before.shape or frame.dtype != np.uint8
                or np.shares_memory(before, frame) or np.shares_memory(previous, frame)
                or np.shares_memory(current, frame) or receipts.ego_badge(frame, x, 1.)
                or _portrait_moves(face, _portrait_samples(frame, [col])).get(x) != x):
            return False
        if not classify_column_sins_bgr(frame, x, 1.)[2] or not _bright_upper_skill(frame, x, 1.):
            result["state"] = "row_unconfirmed"
            result["original_confirmed"] = original(frame, started)
            return False
        if _loaded_chain_gear(frame) != gear or _read_wave_turn(frame, 1.) != marker:
            return False
        verdict = _classify_ribbon_at_cx_bgr(frame, ribbon_cx_1440=banner, col_x_1440=x,
                                              scale=1., strict=True, expected_row=1)
        if time.monotonic() - started > 2.5:
            return False
        if verdict != "favorable":
            result["state"] = verdict
            auto.check_stop()
            result["restore_sent"] = auto.mouse_click(lower, 1189) is True
            if result["restore_sent"]:
                time.sleep(.25)
                started = time.monotonic()
                restored = _safe_color_screenshot(retries=1)
                result["original_confirmed"] = bool(
                    original(restored, started) and not any(
                        np.shares_memory(restored, ref) for ref in (current, previous, frame)
                    ))
            return False
        previous = frame
    result["state"] = "favorable"
    return True


def _try_verified_toggle(col: dict, target_row: int, scale: float,
                         upper: tuple[np.ndarray, dict] | None = None) -> bool:
    """Accept only a stable, readable forecast for the requested row."""
    if (upper and target_row == 1 and scale == 1. and col.get("col_idx") != 3
            and col.get("verdict") == "绝对劣势"):
        return _try_noir_upper(col, *upper)
    x = float(col["cx"])
    y = (1145, 1025)
    auto.mouse_click(round(x * scale), round(y[target_row] * scale))
    for delay in (0.35, 0.12):
        time.sleep(delay)
        frame = _safe_color_screenshot(retries=1)
        if frame is None or int(classify_column_sins_bgr(frame, x, scale)[2]) != target_row:
            return False
        verdict = _classify_ribbon_at_cx_bgr(
            frame, ribbon_cx_1440=float(col["ribbon_x"]), col_x_1440=x,
            scale=scale, strict=True, expected_row=target_row,
        )
        if verdict != "favorable":
            # Restore only when the switch itself was visible. A blind click
            # on an unchanged tile can instead deselect it.
            auto.mouse_click(round(x * scale), round(y[1-target_row] * scale))
            time.sleep(0.25)
            return False
    return True


def _needs_clash_ego(floor: int, verdict: str, bad_count: int, hp: int | None, sp: int | None) -> bool:
    if verdict == "绝对劣势":
        return True
    if verdict != "劣势":
        return False
    return floor >= 13 or (floor >= 11 and (
        bad_count >= 2 or (hp is not None and 0 < hp <= 115) or (sp is not None and sp <= 0)
    ))


def classify_column_ribbon_bgr(
    frame_bgr: np.ndarray | None,
    col_x_1440: float,
    scale: float = 1.0,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> str:
    """按动态列横向中心识别拼点标签。"""
    return _classify_ribbon_at_cx_bgr(
        frame_bgr,
        ribbon_cx_1440=_perspective_ribbon_x_1440(float(col_x_1440)),
        col_x_1440=float(col_x_1440),
        scale=scale,
        ocr_fn=ocr_fn,
    )


def classify_slot_ribbon_bgr(
    frame_bgr: np.ndarray | None,
    slot_idx: int,
    scale: float = 1.0,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> str:
    """兼容固定槽位索引的拼点标签识别入口。"""
    if not (0 <= slot_idx < len(_RIBBON_X_1440)):
        return "unknown"
    return _classify_ribbon_at_cx_bgr(
        frame_bgr,
        ribbon_cx_1440=float(_RIBBON_X_1440[slot_idx]),
        col_x_1440=float(_SLOT_X_1440[slot_idx]),
        scale=scale,
        ocr_fn=ocr_fn,
    )


def count_fielded_portraits(frame: np.ndarray | None) -> int | None:
    """Count visible combatants, never reserves or bonus actions. Read-only telemetry."""
    bar = _fielded_bar(frame)
    return bar[0] if bar else None


def _fielded_bar(frame: np.ndarray | None) -> tuple[int, int] | None:
    """Return (portraits, actions) only for an unambiguous bar with both posts."""
    layout = _fielded_layout(frame)
    return (sum(layout), len(layout)) if layout else None


def _outer_seven_posts(frame: np.ndarray, *, two_slot_retry: bool = False) -> bool:
    """F13's two bright portraits resembled the posts of a four-slot bar."""
    if frame.ndim != 3:
        return False
    scale = frame.shape[0] / 1440

    def stripes(cx: int) -> np.ndarray:
        patch = frame[round(1244*scale):round(1395*scale), round((cx-8)*scale):round((cx+9)*scale)]
        b, g, r = cv2.split(patch.astype(np.int16))
        gold = (r >= 95) & (r >= g+17) & (g >= b+20) & (r <= 1.56*g) & (g <= 2.2*b)
        return gold.mean(axis=0)

    if two_slot_retry:
        # On the F12 retry two bright portraits also passed the grayscale
        # test for a two-slot team. Neither has a continuous gold post.
        if (not all((stripes(x) >= .85).sum() >= round(6*scale) for x in (626, 1798))
                or any(stripes(x).max() >= .55 for x in (1031, 1393))):
            return False
        for i in range(-3, 4):
            cx = round(_LATTICE_CENTER_1440 + i * _LATTICE_PITCH_1440)
            hp = frame[round(1364*scale):round(1405*scale), round((cx-67)*scale):round((cx-6)*scale)]
            sp = frame[round(1360*scale):round(1409*scale), round((cx+19)*scale):round((cx+65)*scale)]
            b, g, r = cv2.split(hp.astype(np.int16))
            orange = (r > 175) & (g > 65) & (g < 175) & (b < 85) & (r-b > 105)
            b, _, r = cv2.split(sp.astype(np.int16))
            blue = (b > 135) & (b-r > 45)
            if not (.15 <= orange.mean() <= .46 and .40 <= blue.mean() <= .65):
                return False
        return True

    # In both F13 frames the real posts have at least 3 continuous gold
    # stripes at 720p, while the false posts never reach 42% coverage.
    return (all((stripes(x) >= .75).sum() >= round(6*scale) for x in (626, 1798))
            and all(stripes(x).max() < .45 for x in (869, 1555)))


def _fielded_layout(frame: np.ndarray | None, *, check_inactive_posts: bool = False,
                    check_retry_posts: bool = False) -> list[bool] | None:
    """True marks a portrait, False an extra action in the same row."""
    if not isinstance(frame, np.ndarray) or frame.ndim not in (2, 3) or frame.dtype != np.uint8:
        return None
    h, w = frame.shape[:2]
    if h < 720 or abs(w / h - 16 / 9) > 0.02:
        return None
    # Both controllers see the same bar. The ordinary fallback captures
    # grayscale, so only luminance goes into this measurement.
    strip = frame[round(1230 * h / 1440):]
    if frame.ndim == 3:
        if frame.shape[2] != 3:
            return None
        strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    if h != 1440 or w != 2560:
        strip = cv2.resize(strip, (2560, 210), interpolation=cv2.INTER_LINEAR)
    # Gold posts at either end of the bar move half a pitch per action.
    vertical = (strip[14:165] >= 93).mean(axis=0)

    def post(x: int) -> bool:
        return int((vertical[x - 8:x + 9] >= 0.76).sum()) >= 3

    widths = []
    for width in range(1, 13):
        delta = round((width - 7) * _LATTICE_PITCH_1440 / 2)
        if post(626 - delta) and post(1798 + delta):
            widths.append(width)
    # This tie-break may only suppress input. Never infer an actionable
    # roster, targeting plan or health reading from an ambiguous layout.
    if check_inactive_posts and widths == [4, 7] and _outer_seven_posts(frame):
        widths = [7]
    # Only for the unassigned retry check. Independently verify all seven
    # colored HP/SP pairs, then retain the standard per-slot checks below.
    if check_retry_posts and widths == [2, 7] and _outer_seven_posts(frame, two_slot_retry=True):
        widths = [7]
    if len(widths) != 1:
        return None
    width = widths[0]
    layout = []
    for i in range(width):
        cx = round(_LATTICE_CENTER_1440 + (i - (width - 1) / 2) * _LATTICE_PITCH_1440)
        hp = strip[134:175, cx - 67:cx - 6]
        sanity = strip[130:179, cx + 19:cx + 65]
        strength = hp.std()
        if strength >= 28 and 53 <= sanity.mean() <= 140 and sanity.std() >= 17:
            layout.append(True)
        elif i == 0 or not (12 <= strength <= 24):
            # An obscured badge or incomplete bar cannot establish a count.
            return None
        else:
            layout.append(False)
    return layout


def _paired_hp_digits(frame: np.ndarray, cx: float, scale: float) -> np.ndarray | None:
    """Isolate two HP glyphs only when the adjacent sanity badge is also visible."""
    # F13 TURN 8: 40 HP/-38 SP and 22 HP/9 SP. Neither digit alone
    # spans the 18 px run used by the ordinary blue/orange detector.
    if scale < 0.5 or frame.shape[0] < 1410 * scale or frame.shape[1] < (cx + 65) * scale:
        return None
    badge = frame[
        round(1361 * scale):round(1408 * scale), round((cx + 20) * scale):round((cx + 65) * scale),
    ]
    if not badge.size or frame.shape[2] != 3:
        return None
    value = cv2.cvtColor(badge, cv2.COLOR_BGR2GRAY)
    if not 55 <= value.mean() <= 135 or value.std() < 18:
        return None
    left, top = round((cx - 68) * scale), round(1358 * scale)
    crop = frame[top:round(1410 * scale), left:round((cx - 5) * scale)]
    if not crop.size:
        return None
    mask = cv2.inRange(crop, (0, 60, 161), (87, 178, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    digits = []
    for i, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        if (1368.5 <= (top + y) / scale <= 1374 and 1393 <= (top + y + height) / scale <= 1399
                and 4 <= width / scale <= 14 and area >= 46 * scale**2):
            digits.append(((left + x + width / 2) / scale - cx, i))
    if len(digits) != 2:
        return None
    (x1, first), (x2, second) = sorted(digits)
    if abs(x1 + 39) > 4 or abs(x2 + 24) > 4:
        return None
    return ((labels == first) | (labels == second)).astype(np.uint8) * 255


def _read_paired_vitals(frame: np.ndarray, cx: float, scale: float) -> tuple[int, int | None] | None:
    mask = _paired_hp_digits(frame, cx, scale)
    if mask is None:
        return None
    enlarged = cv2.resize(mask, (126, 104), interpolation=cv2.INTER_CUBIC)
    text = _default_ocr_text(cv2.cvtColor(enlarged, cv2.COLOR_GRAY2BGR)).strip()
    # Values below 15 still require the ordinary tight-crop verification.
    if not re.fullmatch(r"[1-9][0-9]", text) or int(text) < 15:
        return None
    # Keep the full orb and normalize to the same OCR size. The narrow crop
    # lost the minus sign on -13 SP at 720p. Never guess a digit from a letter.
    badge = frame[
        round(1355 * scale):round(1413 * scale), round((cx + 8) * scale):round((cx + 76) * scale),
    ]
    resized = cv2.resize(badge, (204, 174), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(resized, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    raw_sp = _default_ocr_text(padded).strip()
    sp = int(raw_sp) if re.fullmatch(r"-?[0-9]{1,2}", raw_sp) and abs(int(raw_sp)) <= 45 else None
    return int(text), sp


def _one_hp_glyph(frame: np.ndarray, cx: float, scale: float) -> bool:
    """Detect the isolated hooked 1. A straight border or part of a longer value is insufficient."""
    if (frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or scale < .5
            or frame.shape[0] < 1410 * scale or not 68 < cx < frame.shape[1] / scale):
        return False
    left, top = round((cx - 68) * scale), round(1358 * scale)
    panel = frame[top:round(1410 * scale), left:round((cx - 5) * scale)]
    mask = cv2.inRange(panel, (0, 60, 161), (87, 178, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    # Ignore decoration above the number but reject adjacent digits, even
    # when they are joined to the edge of the portrait.
    hits = np.unique(labels[round(17 * scale):round(37 * scale)])
    if len(hits) != 2 or hits[0] != 0:
        return False
    x, y, width, height, area = map(int, stats[hits[1]])
    if not (abs((left + x + width / 2) / scale - cx + 32) <= 2
            and 1369 <= (top + y) / scale <= 1373 and 1395 <= (top + y + height) / scale <= 1399
            and 5 <= width / scale <= 8 and 78 <= area / scale**2 <= 120):
        return False
    glyph = labels[y:y+height, x:x+width] == hits[1]
    if not (glyph[:height//4, 0].any() and not glyph[height//3:, 0].any()
            and glyph[height//3:, -1].all()):
        return False
    # Do not translate I or l into 1, or accept a partial OCR token.
    dx, dy = round(4 * scale), round(5 * scale)
    view = panel[y-dy:y+height+dy, x-dx:x+width+dx]
    try:
        read = copy(ocr.engine)(view, use_det=False, use_cls=False)
        return (read.txts is not None and tuple(read.txts) == ("1",) and read.scores is not None
                and len(read.scores) == 1 and .99 <= float(read.scores[0]) <= 1)
    except (AttributeError, TypeError, RuntimeError, ValueError, cv2.error):
        return False


def _confirm_one_hp(frame, col, scale, marker):
    """Only fill a missing value on the same portrait and turn across two selection frames."""
    if not all(marker) or not col.get("is_portrait"):
        return False
    cx = float(col["cx"])
    if not _one_hp_glyph(frame, cx, scale):
        return False
    layout = _fielded_layout(frame)
    idx = col["col_idx"]
    if not layout or not 0 <= idx < len(layout) or not layout[idx]:
        return False
    expected = _LATTICE_CENTER_1440 + (idx - (len(layout) - 1) / 2) * _LATTICE_PITCH_1440
    if abs(expected - cx) > 1 or _detect_orange_gear_center(frame, scale) is None:
        return False
    fresh = _safe_color_screenshot(retries=1)
    return bool(fresh is not None and fresh is not frame and fresh.shape == frame.shape
                and _fielded_layout(fresh) == layout and _detect_orange_gear_center(fresh, scale) is not None
                and _read_wave_turn(fresh, scale) == marker and _one_hp_glyph(fresh, cx, scale))


def _stagger_health(frame: np.ndarray, col: dict[str, Any]) -> int | None:
    """F12 T12 read 209 minimum with a staggered 34 HP ally. Never read the adjacent SP orb."""
    idx = col.get("col_idx")
    x = col.get("cx")
    if (type(idx) is not int or not 0 <= idx < 7 or not col.get("is_portrait")
            or col.get("bar_adjusted") or col.get("paired_hp_only")
            or x is None or x != col.get("owner_portrait_cx")
            or abs(x - _LATTICE_CENTER_1440 - (idx - 3) * _LATTICE_PITCH_1440) > 1):
        return None
    mask = _paired_hp_digits(frame, x, 1.)
    if mask is None:
        return None
    # Auto-rotation misreads the orange 34 as "hE". Fixed orientation is
    # warranted only on the aligned bar. Retain the stricter 1–25 HP guards.
    raw = frame[1367:1400, round(x-51):round(x-12)]
    try:
        value = None
        for crop in (raw, mask[8:-8, 17:55]):
            result = copy(ocr.engine)(crop, use_det=False, use_cls=False)
            if (len(result.txts) != 1 or len(result.scores) != 1 or not .99 <= float(result.scores[0]) <= 1
                    or not re.fullmatch(r"[1-9][0-9]", result.txts[0])):
                return None
            hp = int(result.txts[0])
            if not 26 <= hp <= 80 or (value is not None and value != hp):
                return None
            value = hp
        return value
    except (AttributeError, TypeError, RuntimeError, ValueError, cv2.error):
        return None


def _critical_pair(frame, cx, hp):
    """The F15 3/3 board showed 10 HP. Check both orange components and the unmasked crop."""
    mask = _paired_hp_digits(frame, cx, 1.)
    if mask is None:
        return False
    try:
        enlarged = cv2.resize(mask, (126, 104), interpolation=cv2.INTER_CUBIC)
        if _default_ocr_text(cv2.cvtColor(enlarged, cv2.COLOR_GRAY2BGR)).strip() != str(hp):
            return False
        crop = frame[1361:1406, round(cx-58):round(cx-10)]
        raw = ocr.run(cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
        return (tuple(raw.txts or ()) == (str(hp),) and len(raw.scores) == 1
                and .98 <= float(raw.scores[0]) <= 1)
    except (ValueError, TypeError, RuntimeError, AttributeError, cv2.error):
        return False


def _confirm_hp_drop(frame: np.ndarray, col: dict[str, Any], hp: int, scale: float,
                     marker: tuple[str, str]) -> bool:
    """Recheck a sudden drop on a second selection frame before waiting another turn."""
    if not (10 <= hp <= 25 and all(marker) and col.get("is_portrait") and not col.get("paired_hp_only")):
        return False
    if hp < 15 and (marker[0] not in ("2/2", "3/3") or scale != 1. or col.get("bar_adjusted")
                    or frame.shape != (1440, 2560, 3) or _read_wave_turn(frame, scale) != marker):
        return False
    # Only the standard seven-person bar, with no bonus actions. Verify the
    # exact portrait position before reading the orange glyphs separately.
    index = col.get("col_idx", -1)
    cx = _LATTICE_CENTER_1440 + (index - 3) * _LATTICE_PITCH_1440
    if (not 0 <= index <= 6 or abs(col.get("cx", 0) - cx) > 1 or _fielded_bar(frame) != (7, 7)
            or _detect_orange_gear_center(frame, scale) is None):
        return False
    check = _safe_color_screenshot(retries=1)
    if (check is None or check is frame or check.shape != frame.shape or _fielded_bar(check) != (7, 7)
            or _detect_orange_gear_center(check, scale) is None or _read_wave_turn(check, scale) != marker):
        return False
    if hp < 15:
        x = col["cx"]
        if np.shares_memory(frame, check):
            return False
        moved = _portrait_moves(_portrait_samples(frame, [col]), _portrait_samples(check, [col]))
        return moved.get(x) == x and _critical_pair(frame, x, hp) and _critical_pair(check, x, hp)
    paired = _read_paired_vitals(check, cx, scale)
    return paired is not None and paired[0] == hp


def detect_battle_columns_bgr(frame_bgr: np.ndarray | None, scale: float = 1.0) -> list[dict[str, Any]]:
    """按蓝色理智圆圈与点阵节距动态定位当前回合底部全部技能列（兼容增援与多槽位伸展）。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or frame_bgr.ndim < 3:
        return []

    h, w = frame_bgr.shape[:2]
    y1 = max(0, min(h - 1, int(round(1355 * scale))))
    y2 = max(y1 + 1, min(h, int(round(1415 * scale))))
    x1 = max(0, min(w - 1, int(round(180 * scale))))
    x2 = max(x1 + 1, min(w, int(round(2260 * scale))))
    band = frame_bgr[y1:y2, x1:x2]
    if band.size == 0:
        return []

    b = band[:, :, 0].astype(np.int16)
    g = band[:, :, 1].astype(np.int16)
    r = band[:, :, 2].astype(np.int16)
    orange_sp_mask = (r > 175) & (g > 65) & (g < 175) & (b < 85) & ((r - b) > 105)
    blue_sp_mask = (b > 135) & ((b - r) > 45)

    min_run_h = max(3, int(round(8 * scale)))
    min_run_w = max(8, int(round(18 * scale)))
    max_run_w = max(24, int(round(76 * scale)))

    def _find_runs(mask: np.ndarray) -> list[tuple[int, int, float, float]]:
        col_sum = mask.sum(axis=0)
        runs: list[tuple[int, int, float, float]] = []
        in_run = False
        start = 0
        for idx_col, val in enumerate(col_sum):
            if val >= min_run_h and not in_run:
                in_run = True
                start = idx_col
            elif val < min_run_h and in_run:
                in_run = False
                run_w = idx_col - start
                if min_run_w <= run_w <= max_run_w:
                    fill = float(mask[:, start:idx_col].mean())
                    runs.append((start + x1, idx_col + x1, (start + idx_col) / 2.0 + x1, fill))
        if in_run and min_run_w <= (len(col_sum) - start) <= max_run_w:
            fill = float(mask[:, start:].mean())
            runs.append((start + x1, len(col_sum) + x1, (start + len(col_sum)) / 2.0 + x1, fill))
        return runs

    orange_runs = _find_runs(orange_sp_mask)
    blue_runs = _find_runs(blue_sp_mask)
    inv_scale = max(0.2, scale)

    def _dedup_append(centers: list[float], cand: float, tol: float = 65.0) -> None:
        if all(abs(cand - prev) > tol for prev in centers):
            centers.append(cand)

    p_cxs: list[float] = []
    if orange_runs:
        median_orange_w = float(np.median([(e - s) / inv_scale for s, e, _, _ in orange_runs]))
        wide_blue_orbs = [r for r in blue_runs if (r[1] - r[0]) / inv_scale >= 40.0 and r[3] >= 0.35]
        if wide_blue_orbs or median_orange_w < 38.0:
            # 经典双环布局：橙环窄(w~27)为左侧 HP，蓝圈宽(w~53)为右侧 SP
            for s_b, e_b, bmid, bfill in blue_runs:
                has_left_orange = any(60.0 <= (bmid - omid) / inv_scale <= 105.0 for _, _, omid, _ in orange_runs)
                if has_left_orange or (bfill >= 0.35 and (e_b - s_b) / inv_scale >= 46.0):
                    _dedup_append(p_cxs, bmid / inv_scale - 42.0)
            for _, _, omid, _ in orange_runs:
                _dedup_append(p_cxs, omid / inv_scale + 39.5)
            hp_offset = 39.5
            sp_offset = 42.0
        else:
            # Season 8 配色布局：橙圈宽(w~52)为右侧 SP，蓝圈为左侧 HP
            for _, _, omid, _ in orange_runs:
                _dedup_append(p_cxs, omid / inv_scale - 42.0)
            for _, _, bmid, bfill in blue_runs:
                if bfill >= 0.30:
                    _dedup_append(p_cxs, bmid / inv_scale + 34.0)
            hp_offset = 32.0
            sp_offset = 42.0
    else:
        paired_blue = any(
            60.0 <= (r2[2] - r1[2]) / inv_scale <= 90.0
            for i, r1 in enumerate(blue_runs)
            for r2 in blue_runs[i + 1 :]
        )
        if paired_blue:
            kept = [
                mid
                for _, _, mid, fill in blue_runs
                if fill >= 0.30
                and not any(
                    60.0 <= (o_mid - mid) / inv_scale <= 90.0 and o_fill >= 0.30
                    for _, _, o_mid, o_fill in blue_runs
                )
            ]
            if not kept:
                kept = [mid for _, _, mid, fill in blue_runs if fill >= 0.30] or [mid for _, _, mid, _ in blue_runs]
            p_cxs = [c / inv_scale - 37.0 for c in kept]
            hp_offset = 37.0
            sp_offset = 37.0
        else:
            p_cxs = [mid / inv_scale - 42.0 for _, _, mid, _ in blue_runs]
            hp_offset = 32.0
            sp_offset = 42.0

    p_cxs.sort()
    badge_anchors = bool(p_cxs)
    if not badge_anchors:
        # A lone low-HP survivor may supply neither a wide orange run nor
        # a blue orb. Use the same paired evidence to choose odd/even spacing.
        for half_step in range(-11, 12):
            cx = _LATTICE_CENTER_1440 + half_step * _LATTICE_PITCH_1440 / 2
            if _paired_hp_digits(frame_bgr, cx, scale) is not None:
                p_cxs.append(cx)
        if not p_cxs:
            return []

    err_odd = sum(abs(((x - _LATTICE_CENTER_1440) / _LATTICE_PITCH_1440) - round((x - _LATTICE_CENTER_1440) / _LATTICE_PITCH_1440)) for x in p_cxs)
    err_even = sum(abs(((x - _LATTICE_CENTER_1440 - _LATTICE_PITCH_1440 * 0.5) / _LATTICE_PITCH_1440) - round((x - _LATTICE_CENTER_1440 - _LATTICE_PITCH_1440 * 0.5) / _LATTICE_PITCH_1440)) for x in p_cxs)
    is_even = err_even < err_odd

    offsets = [k + (0.5 if is_even else 0.0) for k in range(-6, 7)]
    cands = [
        _LATTICE_CENTER_1440 + off * _LATTICE_PITCH_1440
        for off in offsets
        if 240.0 <= (_LATTICE_CENTER_1440 + off * _LATTICE_PITCH_1440) <= 2180.0
    ]

    active: list[tuple[float, bool]] = []
    paired_only: set[float] = set()
    skill_centers: set[float] = set()
    for cx in cands:
        has_sp = badge_anchors and any(abs(px - cx) <= 24.0 for px in p_cxs)
        hx1 = max(0, min(w - 1, int(round((cx - 45) * scale))))
        hx2 = max(hx1 + 1, min(w, int(round((cx + 45) * scale))))
        hy1 = max(0, min(h - 1, int(round(1255 * scale))))
        hy2 = max(hy1 + 1, min(h, int(round(1345 * scale))))
        patch = frame_bgr[hy1:hy2, hx1:hx2]

        sx1 = max(0, min(w - 1, int(round((cx - 40) * scale))))
        sx2 = max(sx1 + 1, min(w, int(round((cx + 40) * scale))))
        sy1 = max(0, min(h - 1, int(round(1110 * scale))))
        sy2 = max(sy1 + 1, min(h, int(round(1185 * scale))))
        spatch = frame_bgr[sy1:sy2, sx1:sx2]

        visible_skill = spatch.size > 0 and float(np.percentile(spatch, 90)) > 65.0
        has_skill_hex = visible_skill and patch.size > 0 and float(patch.std()) > 26.0
        if not has_sp and visible_skill and float(spatch.std()) >= 38:
            skill_centers.add(cx)
        if not has_sp and has_skill_hex and _paired_hp_digits(frame_bgr, cx, scale) is not None:
            has_sp = True
            paired_only.add(cx)
        if has_sp or has_skill_hex:
            active.append((cx, has_sp))

    sp_indices = [i for i, (_, has_sp) in enumerate(active) if has_sp]
    if not sp_indices:
        return []

    lo = sp_indices[0]
    hi = min(len(active) - 1, sp_indices[-1] + 1)
    # 尾随非头像加号槽仅当紧邻末尾头像且拥有实心技能底框时保留，避免右侧 START 齿轮误入
    if hi > sp_indices[-1]:
        tail_cx = active[hi][0]
        fy1 = max(0, min(h - 1, int(round(1215 * scale))))
        fy2 = max(fy1 + 1, min(h, int(round(1265 * scale))))
        fx1 = max(0, min(w - 1, int(round((tail_cx - 40) * scale))))
        fx2 = max(fx1 + 1, min(w, int(round((tail_cx + 40) * scale))))
        fpatch = frame_bgr[fy1:fy2, fx1:fx2]
        fpatch_mean = float(fpatch.mean()) if fpatch.size else 0.0
        if (tail_cx - active[sp_indices[-1]][0]) > _LATTICE_PITCH_1440 * 1.25 or (
            tail_cx >= 1760.0 and fpatch_mean < 45.0
        ):
            hi = sp_indices[-1]

    selected = active[lo : hi + 1]
    adjusted = False
    if len(sp_indices) > 1 and (layout := _fielded_layout(frame_bgr)):
        # A dark repeat icon can fail the portrait contrast test, while
        # the START gear outside the right post can pass it. The two
        # detectors must agree on every portrait, not just their count.
        half = (len(layout) - 1) / 2
        row = [(_LATTICE_CENTER_1440 + (i - half) * _LATTICE_PITCH_1440, face)
               for i, face in enumerate(layout)]
        if [x for x, face in row if face] == [x for x, face in selected if face]:
            existing = {x for x, _ in selected}
            checked = [(x, face) for x, face in row if x in existing or x in skill_centers]
            adjusted = checked != selected
            selected = checked
    # A single survivor can own an entire row. The dark repeat icons do
    # not meet the portrait variance cutoff. Require both end posts, one
    # matching leftmost portrait and an actual skill in every column.
    solo = False
    if len(sp_indices) == 1 and (bar := _fielded_bar(frame_bgr)) and bar[0] == 1:
        width = bar[1]
        first = _LATTICE_CENTER_1440 - (width - 1) * _LATTICE_PITCH_1440 / 2
        if width >= 3 and abs(first - selected[0][0]) < 1:
            centers = [first + i * _LATTICE_PITCH_1440 for i in range(width)]
            if all(frame_bgr[round(1110 * scale):round(1185 * scale),
                             round((x - 40) * scale):round((x + 40) * scale)].std() >= 38
                   for x in centers):
                selected = [(x, i == 0) for i, x in enumerate(centers)]
                solo = True
    cols: list[dict[str, Any]] = []
    owner_cx: float | None = None
    for idx_out, (cx, has_sp) in enumerate(selected):
        if has_sp:
            owner_cx = cx
        resolved_owner = owner_cx if owner_cx is not None else cx
        cols.append(
            {
                "col_idx": idx_out,
                "cx": round(cx, 1),
                "ribbon_x": round(_perspective_ribbon_x_1440(cx), 1),
                "hp_cx": round(cx - hp_offset, 1),
                "sp_cx": round(cx + sp_offset, 1),
                "is_portrait": has_sp,
                "solo_chain": solo,
                "bar_adjusted": adjusted,
                "paired_hp_only": cx in paired_only,
                "owner_portrait_cx": round(resolved_owner, 1),
            }
        )
    return cols


def _read_vitals_at_centers_bgr(
    frame_bgr: np.ndarray | None,
    hp_cx: float,
    sp_cx: float,
    sp_hw: int,
    max_hp_val: int,
    scale: float = 1.0,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> tuple[int | None, int | None]:
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or frame_bgr.ndim < 3:
        return (None, None)

    h, w = frame_bgr.shape[:2]
    y1 = max(0, min(h - 1, int(round(1358 * scale))))
    y2 = max(y1 + 1, min(h, int(round(1408 * scale))))

    def _ocr_int(center_x: float, half_w_1440: int, lo: int, hi: int, *, check_sp_orb: bool = False) -> int | None:
        x1 = max(0, min(w - 1, int(round((center_x - half_w_1440) * scale))))
        x2 = max(x1 + 1, min(w, int(round((center_x + half_w_1440) * scale))))
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        if check_sp_orb and ocr_fn is None and crop.ndim >= 3 and crop.shape[2] >= 3:
            c_b = crop[:, :, 0].astype(np.int16)
            c_g = crop[:, :, 1].astype(np.int16)
            c_r = crop[:, :, 2].astype(np.int16)
            orange_mask = (c_r > 175) & (c_g > 65) & (c_g < 175) & (c_b < 85) & ((c_r - c_b) > 105)
            if float(orange_mask.mean()) > 0.34:
                return None
            blue_mask = (c_b > 110) & ((c_b - c_r) > 25)
            if float(blue_mask.mean()) > 0.25:
                return None

        _trans = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "G": "6", "S": "5", "B": "8"})

        def _run_int_ocr(roi_crop: np.ndarray) -> int | None:
            if roi_crop.size == 0:
                return None
            proc = roi_crop
            if ocr_fn is None:
                proc = cv2.resize(proc, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
                proc = cv2.copyMakeBorder(proc, 16, 16, 24, 24, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            raw_orig = _default_ocr_text(proc, ocr_fn=ocr_fn).replace(",", "").strip()
            if not raw_orig:
                return None
            for part in re.split(r"[^0-9A-Za-z-]+", raw_orig):
                if not part:
                    continue
                letters = re.findall(r"[A-Za-z]", part)
                digits = re.findall(r"\d", part)
                # 过滤宽框边框/斜线导致的字母幻觉（如 "MLS"、"2L6L"）以及 HP 区单字母 'I'/'l'->1 误读
                if len(letters) >= 2:
                    continue
                if len(letters) == 1 and not digits and (check_sp_orb or part not in {"O", "o", "I", "l"}):
                    continue
                cleaned = part.translate(_trans)
                if not re.fullmatch(r"-?\d+", cleaned):
                    continue
                val = int(cleaned)
                if lo <= val <= hi:
                    return val
            return None

        val = _run_int_ocr(crop)
        if check_sp_orb and ocr_fn is None and (val is None or val < 15):
            ty1 = max(0, min(h - 1, int(round(1362 * scale))))
            ty2 = max(ty1 + 1, min(h, int(round(1406 * scale))))
            tx1 = max(0, min(w - 1, int(round((center_x - 26) * scale))))
            tx2 = max(tx1 + 1, min(w, int(round((center_x + 32) * scale))))
            tight_val = _run_int_ocr(frame_bgr[ty1:ty2, tx1:tx2])
            if tight_val is not None:
                return tight_val
            # 宽框读出极端残血 (<15，如边框杂散导致的 HP=1 幻觉) 但紧缩框无法复现时丢弃，绝不触发假残血急救
            if val is not None and val < 15:
                return None
        return val

    hp = _ocr_int(hp_cx, 38, 1, max_hp_val, check_sp_orb=True)
    sp = _ocr_int(sp_cx, sp_hw, -45, 45)
    return (hp, sp)


def read_column_vitals_bgr(
    frame_bgr: np.ndarray | None,
    col: dict[str, Any],
    scale: float = 1.0,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> tuple[int | None, int | None]:
    """根据动态列坐标读取对应罪人头像下方 (HP, SP)，非头像扩槽返回 (None, None)。"""
    if not col or not col.get("is_portrait"):
        return (None, None)
    if col.get("paired_hp_only") and frame_bgr is not None and frame_bgr.ndim == 3 and ocr_fn is None:
        paired = _read_paired_vitals(frame_bgr, float(col["cx"]), scale)
        if paired is not None:
            return paired
    return _read_vitals_at_centers_bgr(
        frame_bgr,
        hp_cx=float(col["hp_cx"]),
        sp_cx=float(col["sp_cx"]),
        sp_hw=26,
        max_hp_val=500,
        scale=scale,
        ocr_fn=ocr_fn,
    )


_ORIG_READ_COLUMN_VITALS_BGR = read_column_vitals_bgr


def _parse_int_token_strict(raw_text: str, lo: int, hi: int, *, is_hp: bool) -> int | None:
    _trans = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "G": "6", "S": "5", "B": "8"})
    cleaned_raw = raw_text.replace(",", "").strip()
    if not cleaned_raw:
        return None
    for part in re.split(r"[^0-9A-Za-z-]+", cleaned_raw):
        if not part:
            continue
        letters = re.findall(r"[A-Za-z]", part)
        digits = re.findall(r"\d", part)
        if len(letters) >= 2:
            continue
        if len(letters) == 1 and not digits and (is_hp or part not in {"O", "o", "I", "l"}):
            continue
        cleaned = part.translate(_trans)
        if not re.fullmatch(r"-?\d+", cleaned):
            continue
        val = int(cleaned)
        if lo <= val <= hi:
            return val
    return None


def read_columns_vitals_batch_bgr(
    frame_bgr: np.ndarray | None,
    cols: list[dict[str, Any]],
    scale: float = 1.0,
) -> dict[int, tuple[int | None, int | None]]:
    """一次拼接整排头像的 (HP, SP) 裁剪图，单次 RapidOCR 读取全部列，较逐列 14-18 次 OCR 提速 3-4 倍。"""
    results: dict[int, tuple[int | None, int | None]] = {}
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or frame_bgr.ndim < 3 or not cols:
        return results

    # Inserting a narrow, newly recovered HP label into the stacked OCR
    # image changed an unrelated 29 SP to 6 on TURN 12. Keep existing rows
    # pixel-identical and read only the recovered portraits separately.
    portraits = []
    for c in cols:
        if not c.get("is_portrait"):
            continue
        if c.get("paired_hp_only"):
            results[int(c["col_idx"])] = read_column_vitals_bgr(frame_bgr, c, scale)
        else:
            portraits.append(c)
    if not portraits:
        return results

    h, w = frame_bgr.shape[:2]
    y1 = max(0, min(h - 1, int(round(1358 * scale))))
    y2 = max(y1 + 1, min(h, int(round(1408 * scale))))
    pad_y = max(12, int(round(20 * scale)))
    hp_slot_w = max(80, int(round(160 * scale)))
    sp_x_off = hp_slot_w + max(40, int(round(60 * scale)))
    canvas_w = sp_x_off + max(70, int(round(140 * scale)))

    rows: list[np.ndarray] = [np.zeros((pad_y, canvas_w, 3), dtype=np.uint8)]
    row_meta: list[tuple[dict[str, Any], int, int]] = []
    y_cur = pad_y
    for col in portraits:
        hp_cx = float(col["hp_cx"])
        sp_cx = float(col["sp_cx"])
        hx1 = max(0, min(w - 1, int(round((hp_cx - 34) * scale))))
        hx2 = max(hx1 + 1, min(w, int(round((hp_cx + 34) * scale))))
        sx1 = max(0, min(w - 1, int(round((sp_cx - 26) * scale))))
        sx2 = max(sx1 + 1, min(w, int(round((sp_cx + 26) * scale))))
        hcrop = frame_bgr[y1:y2, hx1:hx2]
        scrop = frame_bgr[y1:y2, sx1:sx2]
        if hcrop.size == 0 or scrop.size == 0:
            results[int(col["col_idx"])] = (None, None)
            continue
        h_up = cv2.resize(hcrop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        s_up = cv2.resize(scrop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        rh = max(h_up.shape[0], s_up.shape[0])
        row = np.zeros((rh, canvas_w, 3), dtype=np.uint8)
        hw_fit = min(h_up.shape[1], hp_slot_w - 8)
        sw_fit = min(s_up.shape[1], canvas_w - sp_x_off - 8)
        row[: h_up.shape[0], 8 : 8 + hw_fit] = h_up[:, :hw_fit]
        row[: s_up.shape[0], sp_x_off : sp_x_off + sw_fit] = s_up[:, :sw_fit]
        rows.append(row)
        row_meta.append((col, y_cur, y_cur + rh))
        y_cur += rh + pad_y
        rows.append(np.zeros((pad_y, canvas_w, 3), dtype=np.uint8))

    if not row_meta:
        return results

    stacked = np.vstack(rows)
    try:
        res = ocr.run(stacked)
    except Exception:
        res = None
    txts_raw = getattr(res, "txts", None) if res is not None else None
    boxes_raw = getattr(res, "boxes", None) if res is not None else None
    txts = list(txts_raw) if txts_raw is not None else []
    boxes = list(boxes_raw) if boxes_raw is not None else []

    hp_map: dict[int, int | None] = {int(c["col_idx"]): None for c, _, _ in row_meta}
    sp_map: dict[int, int | None] = {int(c["col_idx"]): None for c, _, _ in row_meta}
    split_x = (hp_slot_w + sp_x_off) / 2.0

    for txt, box in zip(txts, boxes):
        try:
            xc = sum(float(pt[0]) for pt in box) / len(box)
            yc = sum(float(pt[1]) for pt in box) / len(box)
        except Exception:
            continue
        for col, ry1, ry2 in row_meta:
            if (ry1 - pad_y * 0.5) <= yc <= (ry2 + pad_y * 0.5):
                c_idx = int(col["col_idx"])
                if xc < split_x:
                    if hp_map[c_idx] is None:
                        hp_map[c_idx] = _parse_int_token_strict(str(txt), 1, 500, is_hp=True)
                else:
                    if sp_map[c_idx] is None:
                        sp_map[c_idx] = _parse_int_token_strict(str(txt), -45, 45, is_hp=False)
                break

    for col, _, _ in row_meta:
        c_idx = int(col["col_idx"])
        hp_val = hp_map[c_idx]
        sp_val = sp_map[c_idx]
        # 仅当疑似极端残血 (<15) 时触发紧缩框二次核验，彻底杜绝 HP=1 幻觉
        if hp_val is not None and hp_val < 15:
            ver_hp, ver_sp = read_column_vitals_bgr(frame_bgr, col, scale=scale)
            hp_val = ver_hp
            if sp_val is None:
                sp_val = ver_sp
        results[c_idx] = (hp_val, sp_val)
    return results


def read_slot_vitals_bgr(
    frame_bgr: np.ndarray | None,
    slot_idx: int,
    scale: float = 1.0,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> tuple[int | None, int | None]:
    """读取底部第 slot_idx 个罪人头像下方的 (HP, SP)，不可识别时返回 None。"""
    if not (0 <= slot_idx < len(_SLOT_X_1440)):
        return (None, None)
    return _read_vitals_at_centers_bgr(
        frame_bgr,
        hp_cx=float(_SLOT_HP_CX_1440[slot_idx]),
        sp_cx=float(_SLOT_SP_CX_1440[slot_idx]),
        sp_hw=34,
        max_hp_val=999,
        scale=scale,
        ocr_fn=ocr_fn,
    )


def _classify_sin_hsv_fallback(patch_bgr: np.ndarray) -> str:
    if patch_bgr.size == 0 or patch_bgr.ndim < 3:
        return "lust"
    b = float(patch_bgr[:, :, 0].mean())
    g = float(patch_bgr[:, :, 1].mean())
    r = float(patch_bgr[:, :, 2].mean())
    if b > r + 15 and b > g + 5:
        return "gloom" if g >= r + 5 else ("envy" if r > g else "pride")
    if g > r + 8 and g > b + 10:
        return "gluttony"
    if r > b + 20:
        if g > r * 0.85:
            return "sloth"
        if r - g >= 22:
            return "wrath"
        return "lust"
    return "lust"


def classify_column_sins_bgr(
    frame_bgr: np.ndarray | None,
    col_x_1440: float,
    scale: float = 1.0,
    engine: Any = None,
) -> tuple[str, str, bool]:
    """识别任意动态列下排/上排技能的罪孽属性与当前上排是否激活。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or frame_bgr.ndim < 3:
        return ("lust", "lust", False)

    h, w = frame_bgr.shape[:2]
    sx = int(round(col_x_1440 * scale))
    bot_hex = frame_bgr[
        max(0, min(h - 1, int(round(1120 * scale)))) : max(1, min(h, int(round(1170 * scale)))),
        max(0, min(w - 1, sx - int(round(25 * scale)))) : max(1, min(w, sx + int(round(25 * scale)))),
    ]
    top_hex = frame_bgr[
        max(0, min(h - 1, int(round(1005 * scale)))) : max(1, min(h, int(round(1055 * scale)))),
        max(0, min(w - 1, sx - int(round(25 * scale)))) : max(1, min(w, sx + int(round(25 * scale)))),
    ]
    bot_mean = float(bot_hex.mean()) if bot_hex.size else 0.0
    top_p90 = float(np.percentile(top_hex, 90)) if top_hex.size else 0.0
    top_active = ((bot_mean < 52.0 and top_p90 > 38.0)
                  or _bright_upper_skill(frame_bgr, col_x_1440, scale))

    if engine is not None and hasattr(engine, "classify_sin_rois"):
        try:
            # The Rust classifier reads just these two squares. Preserve its
            # original 2*half size, including fractional-scale rounding at 720p.
            half = max(4, int(round(25 * scale)))
            left = max(0, sx - half)
            y_bottom, y_top = round(1120 * scale), round(1005 * scale)
            strip = frame_bgr[y_top:y_bottom + 2 * half, left:left + 2 * half]
            height, width = strip.shape[:2]
            offset = y_bottom - y_top
            if not width or offset < 0 or height <= offset:
                return (_classify_sin_hsv_fallback(bot_hex), _classify_sin_hsv_fallback(top_hex), top_active)
            rois = [dict(x=0, y=y, w=width, h=min(height - y, 2 * half)) for y in (offset, 0)]
            rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
            res = engine.classify_sin_rois(rgb.tobytes(), width, height, rois)
            if isinstance(res, list) and len(res) == 2:
                b_sin = res[0].get("sin") or _classify_sin_hsv_fallback(bot_hex)
                t_sin = res[1].get("sin") or _classify_sin_hsv_fallback(top_hex)
                if b_sin in _SIN_ORDER and t_sin in _SIN_ORDER:
                    return (b_sin, t_sin, top_active)
        except Exception:
            pass

    return (_classify_sin_hsv_fallback(bot_hex), _classify_sin_hsv_fallback(top_hex), top_active)


def classify_slot_sins_bgr(
    frame_bgr: np.ndarray | None,
    slot_idx: int,
    scale: float = 1.0,
    engine: Any = None,
) -> tuple[str, str, bool]:
    """识别第 slot_idx 个固定槽位下排/上排技能的罪孽属性与当前上排是否激活。"""
    if not (0 <= slot_idx < len(_SLOT_X_1440)):
        return ("lust", "lust", False)
    return classify_column_sins_bgr(frame_bgr, float(_SLOT_X_1440[slot_idx]), scale=scale, engine=engine)


def _is_ego_wheel_open(frame_bgr: np.ndarray | None, ocr_fn: Callable[[np.ndarray], Any] | None = None) -> tuple[bool, str]:
    """轻量单次检测 E.G.O 轮盘是否处于展开态（仅扫顶部表头，避免重复整轮盘 OCR）。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return (False, "")
    h, w = frame_bgr.shape[:2]
    header_crop = frame_bgr[int(0.11 * h) : int(0.32 * h), int(0.15 * w) : int(0.85 * w)]
    header_txt = _default_ocr_text(header_crop, ocr_fn=ocr_fn)
    return (("侵蚀" in header_txt or "更多信息" in header_txt), header_txt)


def _inspect_ego_wheel_once(
    frame_bgr: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
    preferred_keywords: tuple[str, ...] = (),
    require_preferred_match: bool = False,
    exclude_x_centers: tuple[int, ...] = (),
    diag_out: dict[str, Any] | None = None,
    preview_target: tuple[int, int] | None = None,
) -> tuple[tuple[int, int] | None, bool, str, list[str]]:
    """单次解析展开的 E.G.O 轮盘，返回 `(target, wheel_open, header_txt, wheel_txts)`，杜绝重复 OCR。
    当命中多张卡片时按「阶位(WAW>HE>TETH) + 关键词顺位 + 卡面点数」综合择优，并跳过 exclude_x_centers 已试卡。
    """
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return (None, False, "", [])
    h, w = frame_bgr.shape[:2]

    wheel_open, header_txt = _is_ego_wheel_open(frame_bgr, ocr_fn=ocr_fn)
    if not wheel_open:
        return (None, False, header_txt, [])

    card_y = int(round(0.292 * h))  # 2560x1440 下为 420
    far_right_probe = frame_bgr[int(0.20 * h) : int(0.42 * h), int(0.72 * w) : int(0.80 * w)]
    left_probe = frame_bgr[int(0.20 * h) : int(0.42 * h), int(0.25 * w) : int(0.38 * w)]
    mid_left_probe = frame_bgr[int(0.20 * h) : int(0.42 * h), int(0.32 * w) : int(0.44 * w)]

    far_right_mean = float(far_right_probe.mean()) if far_right_probe.size else 0.0
    left_mean = float(left_probe.mean()) if left_probe.size else 0.0
    mid_left_mean = float(mid_left_probe.mean()) if mid_left_probe.size else 0.0
    wheel_txts_cache: list[str] = []
    use_clash_tier_rank = preferred_keywords == _CLASH_BREAK_EGO_KEYWORDS
    exclude_radius = max(70, int(round(0.06 * w)))

    def _is_excluded(cx_val: int) -> bool:
        return any(abs(cx_val - ex) <= exclude_radius for ex in exclude_x_centers)

    def _candidate_score(matched_kw: str, kw_idx: int, local_power: int = 0) -> tuple[bool, float]:
        kw_priority = float(max(0, len(preferred_keywords) - kw_idx)) * 2.0
        tier_bonus = _EGO_CLASH_TIER_BONUS.get(matched_kw, 0.0) if use_clash_tier_rank else 0.0
        power_bonus = float(min(max(local_power, 0), 50)) * (0.6 if use_clash_tier_rank else 0.1)
        # A personal heal is a fallback even when it has a higher roll than a party heal.
        personal = preferred_keywords in (_HEAL_EGO_KEYWORDS, _DIRECT_HEAL) and matched_kw in _SELF_HEAL_EGO_KEYWORDS
        return not personal, tier_bonus + kw_priority + power_bonus

    def _parse_local_power(texts_with_x: list[tuple[str, int]], target_cx: int) -> int:
        best_base = 0
        best_coin = 0
        x_tol = max(110, int(round(0.075 * w)))
        for t_val, tx in texts_with_x:
            if abs(tx - target_cx) > x_tol:
                continue
            for m_plus in re.finditer(r"\+\s*(\d{1,2})\b", t_val):
                v = int(m_plus.group(1))
                if 2 <= v <= 25:
                    best_coin = max(best_coin, v)
            for m_num in re.finditer(r"\b(\d{2})\b", t_val):
                v = int(m_num.group(1))
                if 16 <= v <= 42:
                    best_base = max(best_base, v)
        return best_base + best_coin

    def _pick_preferred(x_fracs: tuple[float, ...]) -> tuple[int, int] | None:
        if not preferred_keywords:
            return None
        best_choice: tuple[tuple[bool, float], tuple[int, int]] | None = None
        for frac in x_fracs:
            cx = int(round(frac * w))
            if _is_excluded(cx):
                continue
            x1 = max(0, int(round((frac - 0.09) * w)))
            x2 = min(w, int(round((frac + 0.09) * w)))
            banner = frame_bgr[int(0.14 * h) : int(0.26 * h), x1:x2]
            name_crop = frame_bgr[int(0.35 * h) : int(0.47 * h), x1:x2]
            banner_txt = _default_ocr_text(banner, ocr_fn=ocr_fn)
            name_txt = _default_ocr_text(name_crop, ocr_fn=ocr_fn)
            matched_pair = next(((idx, kw) for idx, kw in enumerate(preferred_keywords) if kw in name_txt), None)
            if matched_pair is not None:
                # 避免高侵蚀度过载风险卡（除非是 ZAYIN / 0% 侵蚀）
                pct_m = re.search(r"(\d+)\s*%", banner_txt)
                if pct_m and int(pct_m.group(1)) >= 40:
                    continue
                kw_idx, kw = matched_pair
                local_pwr = _parse_local_power([(name_txt, cx), (banner_txt, cx)], cx)
                score = _candidate_score(kw, kw_idx, local_pwr)
                if best_choice is None or score > best_choice[0]:
                    best_choice = (score, (cx, card_y))
        return best_choice[1] if best_choice is not None else None

    def _scan_full_wheel_preferred() -> tuple[int, int] | None:
        nonlocal wheel_txts_cache
        if not preferred_keywords or ocr_fn is not None:
            return None
        # One pass over titles and power values, independent of the display scale.
        # Sharpen small labels for OCR only. Brightness is read from the original.
        sx, sy = w / 2560, h / 1440
        wheel_crop = frame_bgr[round(550*sy):round(850*sy), round(240*sx):round(2320*sx)]
        if wheel_crop.size == 0:
            return None
        if wheel_crop.shape[:2] != (300, 2080):
            wheel_crop = cv2.resize(wheel_crop, (2080, 300), interpolation=cv2.INTER_CUBIC)
            blur = cv2.GaussianBlur(wheel_crop, (5, 5), 1.4)
            wheel_crop = cv2.addWeighted(wheel_crop, 2, blur, -1, 0)
        try:
            res = ocr.run(wheel_crop)
        except Exception:
            return None
        txts_raw = getattr(res, "txts", None)
        boxes_raw = getattr(res, "boxes", None)
        if txts_raw is None or boxes_raw is None:
            return None
        txts_list = [str(t).strip() for t in list(txts_raw)]
        boxes_list = list(boxes_raw)
        scores = getattr(res, "scores", None)
        texts_with_x: list[tuple[str, int]] = []
        titles: list[tuple[str, int, int]] = []
        for i, (text, box) in enumerate(zip(txts_list, boxes_list)):
            try:
                x = round((240 + sum(float(p[0]) for p in box) / len(box)) * sx)
                y = round((550 + sum(float(p[1]) for p in box) / len(box)) * sy)
                score = 1. if scores is None else float(scores[i])
            except (TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
                continue
            texts_with_x.append((text, x))
            # The 1440p wheel places titles around y=695 (712 windowed).
            # Ignore background enemies, effect descriptions and price digits.
            if (.80 <= score <= 1 and 320 <= x * 2560 / w <= 2240 and 580 <= y * 1440 / h <= 825
                    and re.search(r"[一-鿿]", text) and "攻击容量" not in text):
                titles.append((receipts.wheel_title(text), x, y))
        wheel_txts_cache = [name for name, _, _ in titles]
        names = set(wheel_txts_cache)
        support = preferred_keywords in (_TEAM_HEAL_EGO_KEYWORDS, _HEAL_EGO_KEYWORDS, _SP_EGO_KEYWORDS,
                                         _DIRECT_HEAL, _DIRECT_TEAM)
        choices = preferred_keywords
        if (diag_out or {}).get("personal_lantern") and not receipts.personal_lantern(wheel_txts_cache):
            # An incomplete or changed wheel can still show a verified party heal.
            choices = _DIRECT_TEAM
        if preferred_keywords in (_TEAM_HEAL_EGO_KEYWORDS, _DIRECT_TEAM) and receipts.group_lantern(names):
            choices += _SELF_HEAL_EGO_KEYWORDS

        best_choice: tuple[tuple[bool, float], tuple[int, int]] | None = None
        eligible: list[int] = []
        for title, abs_cx, cy in titles:
            if use_clash_tier_rank and title in (diag_out or {}).get("avoid_titles", ()):
                continue
            if _is_excluded(abs_cx) or (support and not receipts.support_card(title, names)):
                continue
            matched_pair = next(((idx, kw) for idx, kw in enumerate(choices)
                                 if kw in title and (kw not in {"执行", "提灯", "液囊", "水袋", "盲目"} or title == kw)), None)
            if matched_pair is None or not receipts.lit_title(frame_bgr, abs_cx, cy):
                continue
            bx1 = max(0, abs_cx - int(round(0.08 * w)))
            bx2 = min(w, abs_cx + int(round(0.08 * w)))
            # Include the whole percentage line even on the windowed wheel.
            banner = frame_bgr[cy-round(493*h/1440):cy-round(278*h/1440), bx1:bx2]
            banner_txt = _default_ocr_text(banner)
            pcts = re.findall(r"(\d+)\s*[%％]", banner_txt)
            zero_field = None
            if (preview_target and diag_out is not None and preview_target[1] == card_y
                    and abs(preview_target[0] - abs_cx) <= 4 and banner_txt.count("侵蚀概率") == 1
                    and re.fullmatch(r"[^%％]*侵蚀概率\s+D%", banner_txt.strip())):
                zero_field = receipts.preview_zero_field(frame_bgr, abs_cx, cy, getattr(ocr, "engine", None))
            if zero_field is None and (len(pcts) != 1 or int(pcts[0]) >= 40 or re.search(r"\d\s+\d+\s*[%％]", banner_txt)
                    or banner_txt.count("%") + banner_txt.count("％") != 1):
                continue
            kw_idx, kw = matched_pair
            eligible.append(abs_cx)
            local_pwr = _parse_local_power(texts_with_x, abs_cx)
            score = _candidate_score(kw, kw_idx, local_pwr)
            if best_choice is None or score > best_choice[0]:
                best_choice = (score, (abs_cx, card_y))
                if diag_out is not None:
                    diag_out["selected_title"] = title
                    if preview_target:
                        diag_out["zero_field"] = zero_field
        # This only warrants a new scan. Never reuse a previous target as input.
        if diag_out is not None and use_clash_tier_rank and best_choice:
            diag_out["clash_alternative"] = any(abs(x - best_choice[1][0]) > exclude_radius for x in eligible)
        return best_choice[1] if best_choice is not None else None

    # 实跑单次整轮盘扫描优先（1 次 OCR 替代 6 次逐卡 OCR）；有自定义 ocr_fn（单测）时走逐卡路径
    if preferred_keywords:
        if ocr_fn is None:
            pref = _scan_full_wheel_preferred()
            if pref is not None:
                return (pref, True, header_txt, wheel_txts_cache)
            if require_preferred_match:
                return (None, True, header_txt, wheel_txts_cache)
        else:
            x_fracs = (0.285, 0.500, 0.715) if far_right_mean > 38.0 else ((0.385, 0.615) if (left_mean > 38.0 or mid_left_mean > 38.0) else (0.500,))
            if pref := _pick_preferred(x_fracs):
                return (pref, True, header_txt, wheel_txts_cache)
            if require_preferred_match:
                return (None, True, header_txt, wheel_txts_cache)
    elif require_preferred_match:
        return (None, True, header_txt, wheel_txts_cache)

    # 3 卡轮盘（良秀/李箱）
    if far_right_mean > 38.0:
        right_banner_crop = frame_bgr[int(0.14 * h) : int(0.26 * h), int(0.62 * w) : int(0.82 * w)]
        right_banner_txt = _default_ocr_text(right_banner_crop, ocr_fn=ocr_fn)
        if _has_zero_corrosion(right_banner_txt):
            return ((int(round(0.715 * w)), card_y), True, header_txt, wheel_txts_cache)
        mid_name_crop = frame_bgr[int(0.36 * h) : int(0.46 * h), int(0.40 * w) : int(0.60 * w)]
        mid_txt = _default_ocr_text(mid_name_crop, ocr_fn=ocr_fn)
        if "第四根火柴" in mid_txt or "火柴之焰" in mid_txt:
            return ((int(round(0.500 * w)), card_y), True, header_txt, wheel_txts_cache)
        return ((int(round(0.285 * w)), card_y), True, header_txt, wheel_txts_cache)

    # 2 卡轮盘（浮士德表象放射器 / 辛克莱提灯 / 奥提斯空即是色）
    if left_mean > 38.0 or mid_left_mean > 38.0:
        return ((int(round(0.385 * w)), card_y), True, header_txt, wheel_txts_cache)

    # 1 卡轮盘
    return ((int(round(0.500 * w)), card_y), True, header_txt, wheel_txts_cache)


def detect_ego_wheel_card_target(
    frame_bgr: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
    preferred_keywords: tuple[str, ...] = (),
    require_preferred_match: bool = False,
    exclude_x_centers: tuple[int, ...] = (),
) -> tuple[int, int] | None:
    """动态识别当前开启的 E.G.O 轮盘张数与安全点击坐标 `(card_x, card_y)`；可选严格关键词匹配与排除已试卡。"""
    target, _, _, _ = _inspect_ego_wheel_once(
        frame_bgr,
        ocr_fn=ocr_fn,
        preferred_keywords=preferred_keywords,
        require_preferred_match=require_preferred_match,
        exclude_x_centers=exclude_x_centers,
    )
    return target


def _long_press_portrait(px: int, py: int, hold_sec: float) -> None:
    backend = getattr(auto.input_handler, "backend", None)
    if backend is not None and hasattr(auto.input_handler, "pos_offset"):
        pos = auto.input_handler.pos_offset(px, py)
        clamp = getattr(auto.input_handler, "_clamp_to_active_monitor", None)
        if callable(clamp):
            pos = clamp(*pos)
        backend.moveTo(pos[0], pos[1])
        time.sleep(0.08)
        backend.mouseDown()
        time.sleep(hold_sec)
        backend.mouseUp()
        return
    auto.mouse_click(px, py)


def _has_focused_slot_label(gold: np.ndarray, x: int, y: int, radius: int) -> bool:
    """部位图标和速度在槽正上方。背景、角色立绘和技能特效也可能有大片红色。"""
    r = radius
    width = round(0.4 * r)
    # 从上到下依次核对图标上方留白、图标中心、速度数字及数字与红框之间的间隙。
    band = gold[:, x - width:x + width]
    icon_half = round(0.31 * r)
    icon = gold[y - round(2.87 * r):y - round(2.30 * r), x - icon_half:x + icon_half]
    if icon.mean() < 0.40 or band[y - round(3.22 * r):y - 3 * r].mean() > 0.30:
        return False
    speed = band[y - round(1.98 * r):y - round(1.13 * r)]
    if not 0.018 < speed.mean() < 0.40 or band[y - round(1.08 * r):y - round(0.96 * r)].mean() > 0.20:
        return False
    # 避开大段金色文字或明亮背景，图标两旁不应同样高亮。
    for top, bottom, margin in ((3.0, 2.15, round(0.6 * r)), (1.98, 1.13, width)):
        row = gold[y - round(top * r):y - round(bottom * r)]
        if max(row[:, x - r:x - margin].mean(), row[:, x + margin:x + r].mean()) > 0.10:
            return False
    return True


def _focused_slot_masks(roi):
    b, g, r = cv2.split(roi)
    red = ((r > 90) & (r < 218) & (r > np.float32(1.75) * g) & (r > np.float32(1.85) * b) & (g > 22) & (g < 101))
    gold = ((r > 110) & (g > 84) & (b > 42) & (r > g) & (r < np.float32(1.45) * g) & (g > np.float32(1.08) * b))
    return red, gold


def _detect_focused_enemy_slots_bgr(frame_bgr: np.ndarray | None, scale: float = 1.0) -> list[tuple[int, int]]:
    """匹配技能槽红色外框与上方标记，返回可用于连线的槽中心。"""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3 or scale <= 0:
        return []
    # 留出槽顶图标。F13 第一波的技能槽中心接近旧裁剪上沿，截断后容易错选角色本体。
    x0, y0 = round(960 * scale), round(140 * scale)
    # In manual targeting the controls drop and the F15 row can reach y=626.
    # Keep the normal drag bounds on unshifted boards.
    bottom = 650 if _lowered_controls(frame_bgr, scale) else 595
    roi = frame_bgr[y0:round((bottom + 79) * scale), x0:round(2296 * scale), :3]
    if not roi.size:
        return []
    red, gold = _focused_slot_masks(roi)
    if not red.any() or not gold.any():
        return []

    # 左半框可随连线状态变暗，只拟合右半框。镜头远近影响图标大小。
    rim = np.array([(0.08, -0.89), (0.42, -0.89), (0.89, -0.26), (0.68, 0.53), (0.22, 0.76)])
    mask = red.astype(np.uint8)
    peaks = np.ones((17, 17), np.uint8)
    candidates: list[tuple[float, int, int]] = []
    for base_radius in (36, 43, 49, 55):
        radius = round(base_radius * scale)
        if radius < 8 or 2 * radius + 1 > min(mask.shape):
            continue
        template = np.zeros((2 * radius + 1, 2 * radius + 1), np.uint8)
        points = np.rint(rim * radius).astype(np.int32) + radius
        cv2.polylines(template, [points], False, 1, round(0.12 * radius))
        scores = cv2.matchTemplate(mask, template, cv2.TM_CCORR) / float(template.sum())
        maxima = (scores >= 0.43) & (scores == cv2.dilate(scores, peaks))
        if np.count_nonzero(maxima) > 1024:  # 大片纯色会产生平坦峰值，不能据此定位
            continue
        for top, left in np.argwhere(maxima).tolist():
            x, y = left + radius, top + radius
            if y < 3.25 * radius or not 299 * scale <= y + y0 <= bottom * scale:
                continue
            if _has_focused_slot_label(gold, x, y, radius):
                candidates.append((float(scores[top, left]), x + x0, y + y0))

    slots: list[tuple[int, int]] = []
    for _, x, y in sorted(candidates, reverse=True):
        if all(max(abs(x - px), abs(y - py)) > 48 * scale for px, py in slots):
            slots.append((x, y))
    return sorted(slots)


def _zoomed_focused_slots(frame, scale):
    """The F12 close-up moves six enemy slots down, while the player bar stays at normal height."""
    if (not isinstance(frame, np.ndarray) or scale not in (.5, .75, 1.)
            or frame.shape != (round(1440*scale), round(2560*scale), 3)
            or _fielded_bar(frame) != (7, 7)):
        return []
    gear = _detect_orange_gear_center(frame, scale)
    if not gear or abs(gear[0]/scale - 1850) > 35 or abs(gear[1]/scale - 1124) > 35:
        return []
    left, top = round(960*scale), round(560*scale)
    red, gold = _focused_slot_masks(frame[top:round(825*scale), left:round(1610*scale)])

    def ink(mask, x, x1, y1, x2, y2):
        return mask[round(y1*scale)-top:round(y2*scale)-top,
                    round((x+x1)*scale)-left:round((x+x2)*scale)-left].mean()

    clear = []
    for x in (1034, 1136, 1237, 1339, 1440, 1542):
        # All six need a part badge, speed, gap and distinct top, side and lower edges.
        if (not .50 <= ink(gold, x, -16, 617, 16, 645) <= .82
                or not .59 <= ink(gold, x, -8, 661, 8, 692) <= .91
                or ink(gold, x, -17, 697, 17, 701) > .08
                or not .56 <= ink(red, x, -21, 702, 22, 711) <= .94
                or not .36 <= ink(red, x, 34, 729, 45, 751) <= .93
                or not .60 <= ink(red, x, -45, 729, -34, 751) <= .96
                or not .18 <= ink(red, x, 5, 777, 23, 789) <= .52):
            return []
        # Background glare can hide individual labels even on a complete row.
        px, py = round(x*scale), round(746*scale)
        if _has_focused_slot_label(gold, px-left, py-top, round(49*scale)):
            clear.append((px, py))
    return clear if len(clear) >= 3 else []


def _verified_zoomed_target(frame, scale, slot_x, slots):
    """Do not extend the ordinary drag area or reuse coordinates through camera movement."""
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, guided_winrate_target

    target = min(slots, key=lambda pt: abs(pt[0] / scale - slot_x))
    if abs(target[0] / scale - slot_x) > _LATTICE_PITCH_1440 / 2:
        return None
    wave, turn = _read_wave_turn(frame, scale)
    if wave != "1/1" or not turn or _detect_screen_phase(frame, scale, check_victory_ocr=False) != "select":
        return None
    fresh = _safe_color_screenshot(retries=1)
    if (fresh is None or fresh is frame or _zoomed_focused_slots(fresh, scale) != slots
            or _read_wave_turn(fresh, scale) != (wave, turn)
            or _detect_screen_phase(fresh, scale, check_victory_ocr=False) != "select"
            or guided_winrate_target(fresh) is not None or detect_battle_detail_drawer_bgr(fresh)[0]
            or _is_ego_wheel_open(fresh)[0]):
        return None
    return target


def _drag_slot_to_enemy_target(src_x: int, src_y: int, dst_x: int, dst_y: int) -> None:
    """将聚焦战 E.G.O 槽拖拽至敌方目标槽完成连线指派。"""
    drag_fn = getattr(auto, "mouse_drag", None)
    if callable(drag_fn):
        try:
            drag_fn(src_x, src_y, drag_time=0.35, dx=dst_x - src_x, dy=dst_y - src_y)
            time.sleep(0.2)
            return
        except Exception:
            pass
    backend = getattr(auto.input_handler, "backend", None)
    if backend is not None and hasattr(auto.input_handler, "pos_offset"):
        p1 = auto.input_handler.pos_offset(src_x, src_y)
        p2 = auto.input_handler.pos_offset(dst_x, dst_y)
        clamp = getattr(auto.input_handler, "_clamp_to_active_monitor", None)
        if callable(clamp):
            p1 = clamp(*p1)
            p2 = clamp(*p2)
        backend.moveTo(p1[0], p1[1])
        time.sleep(0.06)
        backend.mouseDown()
        time.sleep(0.12)
        backend.moveTo(p2[0], p2[1])
        time.sleep(0.12)
        backend.mouseUp()
        time.sleep(0.2)
        return
    # 兜底：聚焦战先点选 E.G.O 槽再点选敌方目标槽亦可完成连线
    auto.mouse_click(src_x, src_y)
    time.sleep(0.18)
    auto.mouse_click(dst_x, dst_y)
    time.sleep(0.2)


def _ensure_ego_slot_chained(
    slot_x_1440: float,
    scale: float,
    *,
    pre_active_row: int | None = None,
) -> bool:
    """闭环校验并纠正 E.G.O 连线：
    - 聚焦遭遇战：检测到敌方头顶目标槽时，将下排 E.G.O 槽 (x, 1145) 拖拽指派至敌方目标槽，
      避免装备 E.G.O 后断链悬空导致橙色齿轮变空心无法开战；
    - 常规遭遇战：若连线仍在上排 (pre_active_row == 1 或 top_active 为 True)，点击下排 (x, 1145) 切链。
    """
    chk = _safe_color_screenshot(retries=1)
    cx_px = int(round(slot_x_1440 * scale))
    cy_px = int(round(1145 * scale))

    if chk is None:
        return False
    enemy_slots = _detect_focused_enemy_slots_bgr(chk, scale)
    if not enemy_slots and (row := _zoomed_focused_slots(chk, scale)):
        target = _verified_zoomed_target(chk, scale, slot_x_1440, row)
        if target is None:
            return False
        enemy_slots = [target]
    if enemy_slots:
        target_ex, target_ey = min(enemy_slots, key=lambda pt: abs(pt[0] - cx_px))
        _drag_slot_to_enemy_target(cx_px, cy_px, target_ex, target_ey)
        log.info(
            f"[ExtremeBattle EGO] 聚焦战检测到 {len(enemy_slots)} 个敌方目标槽，"
            f"尝试将 E.G.O 槽 ({cx_px},{cy_px}) 拖拽指派至 ({target_ex},{target_ey})"
        )
        return True

    _, _, top_active = classify_column_sins_bgr(chk, slot_x_1440, scale)
    if (pre_active_row == 1 or top_active) and not receipts.ego_badge(chk, slot_x_1440, scale):
        auto.mouse_click(cx_px, cy_px)
        time.sleep(0.25)
        log.info(
            f"[ExtremeBattle EGO] 检测到连线仍在上排 (pre_row={pre_active_row}, top_active={top_active})，"
            f"已点击下排 E.G.O 槽 cx={cx_px} 完成切链"
        )
        return True
    return False


def _send_escape_key() -> None:
    """安全发送 ESC：优先 input_handler，失败回退 auto.key_press（与现有放弃流程一致）。"""
    try:
        auto.input_handler.key_press("escape")
    except Exception:
        try:
            auto.key_press("esc")
        except Exception:
            pass


def _dismiss_battle_detail_drawer_if_present(frame: Any, scale: float) -> bool:
    """检测并关闭误点敌方/角色本体弹出的详情检查抽屉（ESC 关闭，绝不点击 放弃）。

    F10 Boss 实测：EGO 点击/关闭误中异想体本体后，左侧详情抽屉（观察等级/浏览图鉴/
    总览/技能/被动技能）会遮挡全部战斗控件，导致 stuck_stale_heartbeat 死锁。
    """
    from module.expert.screen_state import detect_battle_detail_drawer_bgr

    matched, tokens = detect_battle_detail_drawer_bgr(frame)
    if not matched:
        return False

    log.warning(
        f"[ExtremeBattle] 检测到敌方/角色详情面板遮挡，发送 ESC 关闭详情抽屉 (tokens={tokens[:12]})"
    )
    _send_escape_key()
    time.sleep(0.35)
    chk = _safe_color_screenshot(retries=1)
    still_open, _ = detect_battle_detail_drawer_bgr(chk)
    if still_open:
        _send_escape_key()
        time.sleep(0.3)
    return True


def _wheel_board_visible(frame: np.ndarray, scale: float, *, drawer_checked: bool = False) -> bool:
    """A missing wheel header alone is not evidence that the battle bar is back."""
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, trial_status_layout

    return (not trial_status_layout(frame) and _selection_buttons(frame, scale)
            and (drawer_checked or not detect_battle_detail_drawer_bgr(frame)[0]))


def _dismiss_ego_wheel_if_open(frame: Any, scale: float, *, known_open: bool = False) -> bool | None:
    """False if absent, True for a fresh selection, None for an unresolved open wheel."""
    if not known_open and (frame is None or not _is_ego_wheel_open(frame)[0]):
        return False
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        return None

    # Three established 1440p margins. A new positive wheel read is
    # required before another click. ESC cannot dismiss this overlay.
    seen = [frame]
    for x, y in ((340, 110), (2380, 1280), (760, 110)):
        if auto.mouse_click(round(x * scale), round(y * scale)) is False:
            return None
        time.sleep(.28)
        current = _safe_color_screenshot(retries=1)
        if (not isinstance(current, np.ndarray) or current.shape != frame.shape or current.dtype != frame.dtype
                or any(np.shares_memory(current, f) for f in seen)):
            return None
        if not _is_ego_wheel_open(current)[0]:
            if _dismiss_battle_detail_drawer_if_present(current, scale):
                return None
            return True if _wheel_board_visible(current, scale, drawer_checked=True) else None
        seen.append(current)
    log.warning("[ExtremeBattle EGO] 三次收起后轮盘仍可见，保留当前回合")
    return None


def _portrait_samples(frame: np.ndarray, cols: list[dict[str, Any]]) -> dict[float, np.ndarray]:
    """Read only the face inside each portrait, above the changing HP/SP labels."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        return {}
    h, w = frame.shape[:2]
    if h < 720 or abs(w / h - 16 / 9) > .02:
        return {}
    scale = h / 1440
    samples = {}
    for col in cols:
        if not col.get("is_portrait"):
            continue
        x = float(col["cx"])
        left, right = round((x - 34) * scale), round((x + 34) * scale)
        if not 0 <= left < right <= w:
            continue
        face = frame[round(1285 * scale):round(1354 * scale), left:right]
        gray = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), (68, 69))
        if gray[3:-3, 3:-3].std() >= 15:
            samples[x] = gray
    return samples


def _portrait_moves(previous: dict[float, np.ndarray], current: dict[float, np.ndarray]) -> dict[float, float]:
    """Require an unambiguous match in both directions, even for the same screen position."""
    if not previous or not current:
        return {}
    old, new = list(previous), list(current)
    scores = np.array([
        [cv2.matchTemplate(previous[x], current[y][3:-3, 3:-3], cv2.TM_CCOEFF_NORMED).max() for y in new]
        for x in old
    ])
    plausible = scores >= .85
    return {old[i]: new[j] for i, j in zip(*np.where(scores >= .93))
            if plausible[i].sum() == 1 and plausible[:, j].sum() == 1}


def _remember_liquid_sac(cache: dict[float, np.ndarray], faces: dict[float, np.ndarray],
                         x: float, names: list[str]) -> bool:
    """Keep one local portrait hint. Never retain a slot number without its image."""
    titles = {name.strip() for name in names}
    if x in faces and titles.intersection({"液囊", "水袋"}) and receipts.support_card("液囊", titles):
        cache.clear()
        cache[x] = faces[x].copy()
        return True
    return False


def _remember_group_lantern(cache: dict, faces: dict, x: float, names: list[str]) -> None:
    """Sinclair and Gregor share a title but only one wheel can heal another ally."""
    if x in faces and "提灯" in names and receipts.group_lantern(set(names)):
        cache.clear()
        cache[x] = faces[x].copy()


def _support_wheel_order(cache: dict[float, np.ndarray], faces: dict[float, np.ndarray],
                         keywords: tuple[str, ...], candidates: list[float],
                         deferred: dict[float, np.ndarray] | None = None, *,
                         lantern: dict[float, np.ndarray] | None = None,
                         loaded_turn: tuple[int, int, int] | None = None,
                         current_turn: tuple[int, int, int] | None = None) -> list[float]:
    """Hints affect probe order only. Always verify the live wheel before targeting any card."""
    if keywords not in (_SP_EGO_KEYWORDS, _TEAM_HEAL_EGO_KEYWORDS, _HEAL_EGO_KEYWORDS):
        return candidates
    owner = next(iter(_portrait_moves(cache, faces).values()), None)
    failed = next(iter(_portrait_moves(deferred, faces).values()), None) if deferred else None
    backup = (next(iter(_portrait_moves(lantern, faces).values()), None)
              if lantern and keywords != _SP_EGO_KEYWORDS else None)
    # F15 WAVE 2/3 T8–11: a blocked chain demoted a confirmed Liquid Sac behind
    # every unknown portrait. Keep a known alternative first, then recheck the caster.
    if (keywords != _SP_EGO_KEYWORDS and owner is not None and owner == failed and owner in candidates
            and loaded_turn and current_turn and len(loaded_turn) == len(current_turn) == 3
            and all(type(n) is int and n > 0 for n in (*loaded_turn, *current_turn))
            and loaded_turn[0] <= loaded_turn[1] and loaded_turn[:2] == current_turn[:2]
            and current_turn[2] == loaded_turn[2] + 1):
        return sorted(candidates, key=lambda x: (x != backup, x != owner))
    return sorted(candidates, key=lambda x: (x == failed, x != owner, x != backup))


def deployment_portraits(shot: Any) -> dict[int, np.ndarray]:
    """Read the one-based sinner strip on the confirmed deployment screen, independent of turn order."""
    try:
        if shot is None or shot.height < 720 or abs(shot.width / shot.height - 16 / 9) > .02:
            return {}
        gray = shot if shot.mode == "L" else shot.convert("L")
        strip = np.asarray(gray if gray.size == (2560, 1440) else gray.resize((2560, 1440)))
        references = {}
        for slot in range(1, 13):
            x = round(211.5 + (slot - 1) * 154.54)
            patch = cv2.resize(strip[1289:1355, x-33:x+33], (68, 69))
            if patch[3:-3, 3:-3].std() >= 15:
                references[slot] = patch
        return references
    except (AttributeError, RuntimeError, TypeError, ValueError, OSError, cv2.error):
        return {}


def paired_opening_order(references: dict[int, np.ndarray], before: np.ndarray,
                         assigned: np.ndarray) -> tuple[int, int] | None:
    """Both portraits must match the same two distinct roster slots before and after assignment."""
    if not references:
        return None
    left, right = (_LATTICE_CENTER_1440 + sign * _LATTICE_PITCH_1440 / 2 for sign in (-1, 1))
    cols = [dict(cx=x, is_portrait=True) for x in (left, right)]
    order = None
    for frame in (before, assigned):
        if _fielded_layout(frame) != [True, True]:
            return None
        matches = _portrait_moves(references, _portrait_samples(frame, cols))
        by_column = {x: slot for slot, x in matches.items()}
        if set(by_column) != {left, right}:
            return None
        current = by_column[left], by_column[right]
        if order is not None and current != order:
            return None
        order = current
    return order


def read_rouge_formation(shot):
    """Bind the four supported Rouge titles to the 12-person strip on the same deployment frame."""
    try:
        if shot is None or shot.height < 720 or abs(shot.width / shot.height - 16 / 9) > .02:
            return None
        # The deployment grid is in sinner order. Neither the numbered
        # selection order nor speed order on the combat bar is stable.
        scale = shot.height / 1440
        gray = shot.convert("L")
        region = tuple(round(n * scale) for n in (450, 925, 2054, 1059))
        result = ocr.run(np.asarray(gray.crop(region)))
        words, scores = result.txts, result.scores
        boxes = np.asarray(result.boxes)
        if (words is None or scores is None or len(words) != len(scores)
                or boxes.shape != (len(words), 4, 2) or not np.issubdtype(boxes.dtype, np.number)):
            return None
        centers = (boxes.mean(axis=1) + region[:2]) / scale

        def named(text, x, y):
            matches = [i for i, word in enumerate(words) if str(word).replace(" ", "") == text]
            if len(matches) != 1:
                return False
            index = matches[0]
            cx, cy = centers[index]
            return .95 <= float(scores[index]) <= 1 and abs(cx - x) <= 18 and abs(cy - y) <= 10

        confirmed = {slot for slot, text, x in (
            (7, "红派裁缝之王", 600), (8, "红派精品店", 884), (10, "红派赤红之神", 1394)
        ) if named(text, x, 1026)}
        if named("红派B2F线团", 1922, 994) and named("之巢", 1988, 1026):
            confirmed.add(12)
        if not confirmed:
            return None
        return deployment_portraits(gray), confirmed
    except (AttributeError, RuntimeError, TypeError, ValueError, OSError, cv2.error):
        return None


def _rouge_positions(formation, faces):
    if not formation:
        return set()
    references, confirmed = formation
    return {x for slot, x in _portrait_moves(references, faces).items() if slot in confirmed}


def _heal_probes(candidates: list[float], injured: float | None, personal: float | None = None):
    """Keep all other probes intact. Move a verified personal wheel instead of adding one."""
    if personal is not None and personal != injured and personal in candidates:
        prior = _heal_probes(candidates, injured)
        remaining = tuple((keys, [x for x in slots if x != personal]) for keys, slots in prior)
        return (*remaining, (_DIRECT_HEAL, [personal]))
    if injured is None:
        return ((_TEAM_HEAL_EGO_KEYWORDS, candidates),)
    if candidates and candidates[-1] == injured:
        return ((_TEAM_HEAL_EGO_KEYWORDS, candidates[:-1]), (_HEAL_EGO_KEYWORDS, [injured]))
    return ((_TEAM_HEAL_EGO_KEYWORDS, candidates), (_SELF_HEAL_EGO_KEYWORDS, [injured]))


def _wheel_counter_bracket(
    before: np.ndarray | None, original: np.ndarray, previous: np.ndarray, current: np.ndarray,
    turn: str, scale: float, title: str | None, keywords: tuple[str, ...],
) -> tuple[str, str] | None:
    """F14 T23 alternated NEM 9/12 and WAVE 3/3. Only accept WAVE reads around the counter."""
    if (scale != 1. or not title or not re.fullmatch(r"[1-9]\d{0,2}", turn)
            or not isinstance(before, np.ndarray) or before.shape != original.shape
            or before.dtype != np.uint8 or any(np.shares_memory(before, f) for f in (original, previous, current))
            or not (keywords == _CLASH_BREAK_EGO_KEYWORDS and any(k in title for k in keywords)
                    or title == "液囊" and keywords in (_TEAM_HEAL_EGO_KEYWORDS, _HEAL_EGO_KEYWORDS,
                                                      _DIRECT_TEAM, _DIRECT_HEAL))):
        return None
    text = _default_ocr_text(original[15:195, 15:235]).strip()
    counter = re.fullmatch(r"(?:ENEMY|NEM)\s+([1-9]\d?)/([1-9]\d?)\s+TURN\s+([1-9]\d{0,2})", text, re.I)
    if not counter or counter[3] != turn or int(counter[1]) > int(counter[2]):
        return None
    anchor = _read_wave_turn(before, scale)
    if (not anchor[0] or anchor[1] != turn or _read_wave_turn(previous, scale) != anchor
            or _read_wave_turn(current, scale) != anchor):
        return None
    return anchor


def _confirm_card_preview(
    original: np.ndarray, previous: np.ndarray | None, current: np.ndarray, target: tuple[int, int],
    scale: float, keywords: tuple[str, ...], excluded: tuple[int, ...], personal: bool = False,
    selection: dict[str, Any] | None = None, before: np.ndarray | None = None,
) -> bool:
    """Only the exact live selection may be confirmed. Record a press separately from an equip."""
    def reject(reason: str) -> bool:
        if selection is not None:
            selection["preview_check"] = reason
        return False

    if not receipts.same_card_preview(original, previous, current, target):
        return reject("card_or_owner")
    marker = _read_wave_turn(original, scale)
    title = (selection or {}).get("selected_title")
    avoid = (selection or {}).get("avoid_titles", ())
    if title and title in avoid:
        return reject("avoided")
    counter = not marker[0]
    if counter:
        marker = _wheel_counter_bracket(before, original, previous, current, marker[1], scale, title, keywords)
        if marker is None:
            return reject("unverified_counter")
    elif not marker[1] or _read_wave_turn(current, scale) != marker:
        return reject("turn")
    diagnostics = {"avoid_titles": avoid}
    if personal:
        diagnostics["personal_lantern"] = True
    checked, opened, header, _ = _inspect_ego_wheel_once(
        current, preferred_keywords=keywords, require_preferred_match=True, exclude_x_centers=excluded,
        diag_out=diagnostics, preview_target=target,
    )
    unsafe = ("确认", "超频", "取消", "放弃")
    if not opened or "侵蚀" not in header or any(k in header for k in unsafe):
        block = "header"
    elif not checked:
        block = "no_candidate"
    elif (checked[1] != target[1] or abs(checked[0]-target[0]) > 4
          or (title and diagnostics.get("selected_title") != title)):
        block = "changed_card"
    else:
        block = None
    if block:
        if selection is not None:
            selection["preview_block"] = block
        return reject("target_or_risk")
    # Reacquire after OCR. Never confirm from a saved picture, a closing
    # wheel, another turn, or a changed banner (including overclock).
    started = time.monotonic()
    fresh = _safe_color_screenshot(retries=1)
    if (not receipts.same_card_preview(original, current, fresh, target) or np.shares_memory(previous, fresh)
            or (counter and np.shares_memory(before, fresh)) or _read_wave_turn(fresh, scale) != marker):
        return reject("live_frame")
    opened, live_header = _is_ego_wheel_open(fresh)
    if not opened or any(k in live_header for k in unsafe) or (counter and "侵蚀" not in live_header):
        return reject("live_header")
    x = target[0]
    zero = diagnostics.get("zero_field")
    if zero is not None and any(cv2.absdiff(f[zero], current[zero]).max() > 3 for f in (previous, fresh)):
        return reject("changed_percent")
    for box in (np.s_[260:380, x-165:x+165], np.s_[669:720, x-132:x+132]):
        if cv2.absdiff(fresh[box], current[box]).mean() > 4:
            return reject("changed_banner")
    if time.monotonic() - started > 2.5:
        return reject("expired")
    auto.check_stop()
    if auto.mouse_click_settled(*target) is not True:
        return reject("not_pressed")
    if selection is not None:
        selection["preview_check"] = "pressed_after_counter" if counter else "pressed"
    return True


def _reveal_covered_ego(before, preview, first, last, slot, target) -> bool:
    """Select the covered lower skill once. Never reopen or confirm a card here."""
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, trial_status_layout

    x, y = target
    if (y != 420 or not 1252 <= x <= 1260 or np.shares_memory(first, last)
            or receipts.changed_sin_rows(before, preview) != ()
            or not _bright_upper_skill(before, slot, 1.) or receipts.ego_badge(before, slot, 1.)):
        return False
    try:
        title = ocr.run(preview[659:733, x-165:x+190])
        if (len(title.txts or ()) != 1 or len(title.scores or ()) != 1
                or not .95 <= float(title.scores[0]) <= 1):
            return False
    except (AttributeError, TypeError, ValueError, RuntimeError, cv2.error):
        return False
    # The hidden icon alone is not enough. Require the exact live card and
    # its resource rows, with all other counters unchanged across captures.
    expected = {"迫近之日": (0, 1), "液囊": (1, 4, 6)}.get(title.txts[0])
    if not expected or receipts.changed_sin_rows(preview, first) != expected:
        return False
    marker = _read_wave_turn(preview, 1.)
    if not all(marker) or _read_wave_turn(before, 1.) != marker:
        return False
    columns = [{"cx": round(_LATTICE_CENTER_1440 + i*_LATTICE_PITCH_1440, 1),
                "is_portrait": True} for i in range(-3, 4)]
    faces = _portrait_samples(before, columns)
    owner = round(slot, 1)

    def same_board(f):
        return (f is not None and receipts.changed_sin_rows(first, f) == ()
                and _fielded_bar(f) == (7, 7) and not trial_status_layout(f)
                and not receipts.possible_stagger(f, slot, 1.)
                and _portrait_moves(faces, _portrait_samples(f, columns)).get(owner) == owner
                and _read_wave_turn(f, 1.) == marker)

    def covered(f):
        return (same_board(f) and _bright_upper_skill(f, slot, 1.) and not receipts.ego_badge(f, slot, 1.)
                and _selection_buttons(f, 1.) and _detect_focused_enemy_slots_bgr(f, 1.))

    if not covered(first) or not covered(last):
        return False
    checked = _safe_color_screenshot(retries=1)
    if (checked is None or any(np.shares_memory(checked, old) for old in (first, last, before, preview))
            or not covered(checked) or _is_ego_wheel_open(checked)[0] or detect_battle_detail_drawer_bgr(checked)[0]):
        return False
    # OCR of the wheel and drawer can take several seconds. Reacquire
    # afterwards and veto a moved tile, changed controls or new overlay.
    started = time.monotonic()
    live = _safe_color_screenshot(retries=1)
    if (live is None or any(np.shares_memory(live, old) for old in (first, last, before, preview, checked))
            or not covered(live)):
        return False
    sx = round(slot)
    for region in (np.s_[1030:1210, sx-50:sx+50], np.s_[1060:1190, 1960:2100],
                   np.s_[445:820, 890:1610], np.s_[120:445, 70:490]):
        if cv2.absdiff(checked[region], live[region]).mean() > 6:
            return False
    if time.monotonic() - started > 2.5:
        return False
    auto.check_stop()
    if auto.mouse_click_settled(round(slot), 1145) is not True:
        return False

    # Reuse the usual lower-skill coordinate, never press Enter, and do not
    # count the resource change or the selection as a successful equip.
    log.info(f"[ExtremeBattle EGO] 上排遮挡，已单次切至下排核实 cx={slot:.1f}")
    last = live
    for delay in (.32, .18):
        time.sleep(delay)
        board = _safe_color_screenshot(retries=1)
        if (board is None or np.shares_memory(board, last) or not same_board(board)
                or _is_ego_wheel_open(board)[0] or detect_battle_detail_drawer_bgr(board)[0]
                or _bright_upper_skill(board, slot, 1.) or not receipts.ego_badge(board, slot, 1.)):
            return False
        last = board
    return True


def _equip_ego_on_slot(
    slot_x_1440: float,
    scale: float,
    cfg_obj: ExtremeBattleConfig,
    preferred_keywords: tuple[str, ...] = (),
    require_preferred_match: bool = False,
    diag_out: dict[str, Any] | None = None,
    exclude_x_centers: tuple[int, ...] = (),
) -> bool:
    if diag_out is not None:
        diag_out["confirmed"] = False
    before = _safe_color_screenshot(retries=1)
    replacing = bool(exclude_x_centers)
    if before is None or receipts.ego_badge(before, slot_x_1440, scale) != replacing:
        return False
    old_icon = receipts.skill_icon(before, slot_x_1440, scale) if replacing else None
    px = int(round(slot_x_1440 * scale))
    py = int(round(_SLOT_PORTRAIT_Y_1440 * scale))
    _long_press_portrait(px, py, cfg_obj.long_press_sec)
    time.sleep(0.35)

    def hold(reason: str) -> bool:
        if diag_out is not None:
            diag_out["wheel_hold"] = reason
        return False

    frame = _safe_color_screenshot(retries=2)
    if frame is None:
        return hold("unseen")
    target, wheel_open, header_txt, wheel_txts = _inspect_ego_wheel_once(
        frame,
        preferred_keywords=preferred_keywords,
        require_preferred_match=require_preferred_match,
        exclude_x_centers=exclude_x_centers,
        diag_out=diag_out,
    )
    if diag_out is not None:
        diag_out["wheel_open"] = wheel_open
        diag_out["header_txt"] = header_txt
        diag_out["wheel_txts"] = wheel_txts
        if target is not None:
            diag_out["target_x"] = int(target[0])

    hdr_diag = f" hdr={header_txt[:36]!r}" if (target is None and header_txt) else ""
    wheel_diag = f" wheel={wheel_txts[:8]}" if (target is None and wheel_txts) else ""
    title = (diag_out or {}).get("selected_title") if target is not None else None
    purpose = ("拼点" if preferred_keywords == _CLASH_BREAK_EGO_KEYWORDS else
               "回理" if preferred_keywords == _SP_EGO_KEYWORDS else
               "清花" if preferred_keywords == _AOE_BURST_EGO_KEYWORDS else
               "治疗" if preferred_keywords in (_HEAL_EGO_KEYWORDS, _TEAM_HEAL_EGO_KEYWORDS, _SELF_HEAL_EGO_KEYWORDS,
                                                     _DIRECT_HEAL, _DIRECT_TEAM)
               else "其他")
    log.info(
        f"[ExtremeBattle EGO] slot_x={slot_x_1440:.1f} target={target} "
        f"req_pref={require_preferred_match} kw={list(preferred_keywords[:3])}{hdr_diag}{wheel_diag} "
        f"用途={purpose} 目标={title or '未识别'}"
    )
    if target is None or not wheel_open:
        if not wheel_open and frame is not None:
            _dismiss_battle_detail_drawer_if_present(frame, scale)
        # 仅当轮盘确实已展开时才收起：点击安全空白边缘并闭环复核（游戏内 ESC 关不掉 E.G.O 轮盘）
        if wheel_open and _dismiss_ego_wheel_if_open(frame, scale, known_open=True) is not True:
            return hold("unresolved")
        return False

    if auto.mouse_click_settled(*target) is False:
        log.warning(f"[ExtremeBattle EGO] 槽位 {slot_x_1440:.1f} 选卡条件已变，未按下卡片")
        return hold("refused")
    # Wheel closure is not a receipt. A persistent, independently
    # verified preview may receive one confirmation, never another retry.
    stable = 0
    prior_badge = None
    preview = confirmed_preview = None
    covered_boards = []
    limit = 3
    for attempt, delay in enumerate((.32, .18, .32, .18, .20), start=1):
        if attempt > limit:
            break
        time.sleep(delay)
        board = _safe_color_screenshot(retries=1)
        if board is None:
            return hold("unseen")
        if _is_ego_wheel_open(board)[0]:
            stable = 0
            if (attempt == 2 and require_preferred_match and preferred_keywords
                    and _confirm_card_preview(frame, preview, board, target, scale,
                                              preferred_keywords, exclude_x_centers,
                                              bool((diag_out or {}).get("personal_lantern")),
                                              diag_out, before)):
                limit = 5
                if not replacing and scale == 1.:
                    confirmed_preview = board
                log.info(f"[ExtremeBattle EGO] 槽位 {slot_x_1440:.1f} 核实同一张高亮预览，确认一次")
            elif attempt == limit:
                log.info(f"[ExtremeBattle EGO] 槽位 {slot_x_1440:.1f} 轮盘仍打开，收起停止"
                         f" 预览={(diag_out or {}).get('preview_check', 'unverified')}")
                dismissed = _dismiss_ego_wheel_if_open(board, scale, known_open=True)
                if dismissed is not True:
                    return hold("unresolved")
                if (diag_out is not None and not replacing and scale == 1. and attempt == 3 and title
                        and preferred_keywords == _CLASH_BREAK_EGO_KEYWORDS
                        and diag_out.get("preview_check") == "target_or_risk"
                        and diag_out.get("preview_block") == "no_candidate"):
                    # Dismissal alone does not establish that the normal skill is back.
                    diag_out["dismissed_clash"] = before
            preview = board
            continue
        if _dismiss_battle_detail_drawer_if_present(board, scale):
            break
        if (not receipts.ego_badge(board, slot_x_1440, scale)
                or (replacing and not receipts.different_skill(old_icon, receipts.skill_icon(board, slot_x_1440, scale)))):
            stable = 0
            if confirmed_preview is not None:
                covered_boards.append(board)
            continue
        stable += 1
        if stable == 1 and diag_out and diag_out.get("keep_clash_frames"):
            prior_badge = board
        if stable == 2:
            if diag_out is not None:
                diag_out["confirmed"] = True
                if prior_badge is not None:
                    diag_out["clash_frames"] = (prior_badge, board)
                if diag_out.get("keep_heal_board"):
                    diag_out["heal_board"] = board
            log.info(f"[ExtremeBattle EGO] 槽位 {slot_x_1440:.1f} 两帧确认装填")
            return True
    if (len(covered_boards) == 3 and _reveal_covered_ego(
            before, confirmed_preview, covered_boards[-2], covered_boards[-1], slot_x_1440, target)):
        if diag_out is not None:
            diag_out["confirmed"] = True
        log.info(f"[ExtremeBattle EGO] 槽位 {slot_x_1440:.1f} 换行后两帧确认装填")
        return True
    log.warning(f"[ExtremeBattle EGO] 槽位 {slot_x_1440:.1f} 未核实装填，保留原计数")
    return False


_ORIG_EQUIP_EGO_ON_SLOT = _equip_ego_on_slot


def _map_clash_label_for_rust(label: str) -> str:
    if label == "绝对劣势":
        return "hopeless"
    if label == "劣势":
        return "struggling"
    if label == "均势":
        return "neutral"
    if label == "优势":
        return "dominating"
    return "favored"


def plan_post_p_board(
    slot_states: list[dict[str, Any]],
    *,
    archetype: str = "bleed",
    floor: int = 8,
    turn: int = 1,
    enemy_all_staggered: bool = False,
    proactive_heal_hp: int = 115,
    proactive_sp_threshold: int = 10,
    engine: Any = None,
) -> dict[str, Any]:
    """调用 Rust 精确棋盘求解器计算 Post-P 优化动作，不可用时回退纯 Python 规则。"""
    if not slot_states:
        return {"actions": []}

    pref = _ARCHETYPE_PREFERRED_SINS.get(str(archetype or "bleed").lower(), ["lust", "envy"])
    req = {
        "archetype": str(archetype or "bleed"),
        "preferred_sins": pref,
        "slots": slot_states,
        "enemy_all_staggered": bool(enemy_all_staggered),
        "floor": int(floor or 1),
        "turn": int(turn or 1),
        "proactive_heal_hp": int(proactive_heal_hp),
        "proactive_sp_threshold": int(proactive_sp_threshold),
    }
    if engine is not None and hasattr(engine, "solve_post_p_board"):
        try:
            return engine.solve_post_p_board(req)
        except Exception as exc:
            log.debug(f"Rust Post-P 求解失败，启用 Python 回退: {exc}")

    # 纯 Python 安全回退（仅触发劣势 EGO 与低血主动治疗）
    actions = []
    heal_picked = False
    need_heal = any((s.get("hp") or 999) <= proactive_heal_hp for s in slot_states)
    for s in slot_states:
        idx = int(s["slot_idx"])
        active_row = int(s.get("active_row", 0))
        clash = str(s.get("clash_outcome", "favored"))
        if clash in {"hopeless", "struggling"}:
            act = "use_defense" if (s.get("can_defense") and s.get("is_rouge_drain") and (s.get("hp") or 999) <= proactive_heal_hp) else "use_clash_ego"
            actions.append({"slot_idx": idx, "action": act, "target_row": active_row, "reason": "py_fallback_clash"})
        elif need_heal and not heal_picked and s.get("has_heal_ego"):
            heal_picked = True
            actions.append({"slot_idx": idx, "action": "use_heal_ego", "target_row": active_row, "reason": "py_fallback_heal"})
        else:
            actions.append({"slot_idx": idx, "action": "keep", "target_row": active_row, "reason": "keep"})
    return {"actions": actions}


def plan_focused_redirection(
    frame_bgr: np.ndarray | None,
    slot_states: list[dict[str, Any]],
    scale: float = 1.0,
    engine: Any = None,
) -> list[dict[str, Any]]:
    """Layer 3：识别敌方含红币/不可破坏硬币高危插槽，通过 Rust Beam Search 规划高速截击重连目标。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0 or not slot_states or engine is None:
        return []
    h, w = frame_bgr.shape[:2]
    enemy_count = min(5, max(2, len(slot_states)))
    x_start = int(round(650 * scale))
    x_end = min(w, int(round(1950 * scale)))
    y1 = max(0, min(h - 1, int(round(120 * scale))))
    y2 = max(y1 + 1, min(h, int(round(340 * scale))))
    band = frame_bgr[y1:y2, x_start:x_end]
    if band.size == 0:
        return []

    band_rgb = cv2.cvtColor(band, cv2.COLOR_BGR2RGB)
    slot_w = max(1, (x_end - x_start) // enemy_count)
    enemies = []
    for e_idx in range(enemy_count):
        sx1 = e_idx * slot_w
        sx2 = min(band_rgb.shape[1], (e_idx + 1) * slot_w)
        patch = band_rgb[:, sx1:sx2]
        ratio = 0.0
        if patch.size > 0 and hasattr(engine, "detect_red_coin_ratio"):
            try:
                ratio = float(engine.detect_red_coin_ratio(patch.tobytes(), patch.shape[1], patch.shape[0]))
            except Exception:
                ratio = 0.0
        unbreakable = ratio >= 0.04
        enemies.append(
            {
                "slot_id": e_idx,
                "enemy_name": f"Enemy#{e_idx}",
                "part_name": "Core" if unbreakable else "Slot",
                "speed": 4 + (e_idx % 3),
                "hp_pct": 0.85,
                "stagger_distance": 0.45,
                "is_staggered": False,
                "incoming_damage": 48.0 if unbreakable else 22.0,
                "coin_kind": "unbreakable" if unbreakable else "normal",
                "unbreakable_coins": 2 if unbreakable else 0,
                "target_ally_slot": min(e_idx, len(slot_states) - 1),
                "priority_weight": 1.6 if unbreakable else 1.0,
            }
        )

    allies = []
    for pos, s in enumerate(slot_states):
        hp = float(s.get("hp") or 200)
        mhp = float(s.get("max_hp") or max(200.0, hp))
        allies.append(
            {
                "slot_id": int(s["slot_idx"]),
                "sinner_name": str(s.get("sinner_name") or f"Slot{pos}"),
                "speed": max(2, 7 - pos),
                "hp_pct": max(0.05, min(1.0, hp / mhp)),
                "sanity": int(s.get("sp") if s.get("sp") is not None else 20),
                "is_staggered": False,
                "skills": [
                    {
                        "slot_row": 0,
                        "kind": "skill1",
                        "sin": str(s.get("bot_sin", "lust")),
                        "damage_type": "slash",
                        "clash_estimate": str(s.get("clash_outcome", "favored")),
                        "expected_damage": 26.0,
                        "power_rating": 12,
                        "attack_weight": 1,
                    },
                    {
                        "slot_row": 1,
                        "kind": "skill2",
                        "sin": str(s.get("top_sin", "lust")),
                        "damage_type": "slash",
                        "clash_estimate": str(s.get("clash_outcome", "favored")),
                        "expected_damage": 34.0,
                        "power_rating": 14,
                        "attack_weight": 1,
                    },
                ],
                "defense": (
                    {
                        "slot_row": 0,
                        "kind": "guard",
                        "sin": str(s.get("bot_sin", "lust")),
                        "damage_type": "slash",
                        "clash_estimate": "neutral",
                        "expected_damage": 0.0,
                        "power_rating": 12,
                        "attack_weight": 1,
                    }
                    if s.get("can_defense")
                    else None
                ),
                "egos": [],
            }
        )

    state = {
        "turn": 1,
        "wave": 1,
        "floor": 11,
        "mode": "focused",
        "allies": allies,
        "enemies": enemies,
        "priority_parts": ["Core"],
        "preferred_sins": ["lust", "envy"],
        "use_playbook": False,
    }
    try:
        plan = engine.solve_battle_turn(state, beam_width=6)
        unbreakable_slots = {int(e["slot_id"]) for e in enemies if e.get("coin_kind") == "unbreakable"}
        assignments = list(plan.get("assignments") or [])
        for act in assignments:
            if isinstance(act, dict) and act.get("target_enemy_slot") in unbreakable_slots:
                act["unbreakable_enemy"] = True
        return assignments
    except Exception:
        return []


def disabled_sapling_cancel(frame: np.ndarray | None) -> tuple[int, int] | None:
    """Locate Cancel on the sapling selector only when Activate is visibly disabled."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    h, w = frame.shape[:2]
    if h < 720 or abs(w / h - 16 / 9) > .02:
        return None
    scale = h / 1440
    # Ordinary battles have bright controls here. Avoid OCR in the polling loop.
    button = frame[round(1027 * scale):round(1076 * scale), round(1867 * scale):round(1970 * scale)]
    if not 35 <= int(button[:, :, 2].max()) <= 110:
        return None
    cancel = frame[round(1027 * scale):round(1076 * scale), round(1410 * scale):round(1518 * scale)]
    if int(cancel[:, :, 2].max()) < 190:
        return None
    img = frame if h == 1440 else cv2.resize(frame, (2560, 1440))
    for left, top, right, bottom, label in (
        (991, 216, 1569, 320, "选择光之树苗能力"),
        (1399, 1013, 1535, 1095, "取消"),
        (1843, 1000, 1993, 1104, "发动"),
    ):
        if _default_ocr_text(img[top:bottom, left:right]).replace(" ", "") != label:
            return None
    return round(1461 * scale), round(1052 * scale)


def close_disabled_sapling(frame, *, check_deadline=lambda: None):
    """Only cancel once. Never interpret an attempted cancel as a successful activation."""
    target = disabled_sapling_cancel(frame)
    if target is None:
        return False
    time.sleep(.25)
    fresh = _safe_color_screenshot(retries=1)
    if disabled_sapling_cancel(fresh) != target:
        return False
    check_deadline()
    auto.mouse_click(*target)
    time.sleep(.7)
    # Cancel is above a skill. Leaving the cursor there opens a tooltip
    # that hides the wave and turn even when the board has fully returned.
    scale = frame.shape[0] / 1440
    auto.input_handler.mouse_to_blank((round(340 * scale), round(110 * scale)))
    time.sleep(.35)
    log.info("两帧确认光之树苗未启用，已点取消，重新核对选牌界面")
    return True


def _try_activate_morositas(scale: float) -> bool | None:
    """None requires reacquiring the board. Do not use the pre-menu selection in that case."""
    requested = _request_morositas(scale)
    after = _safe_color_screenshot(retries=2)
    if disabled_sapling_cancel(after):
        close_disabled_sapling(after)
        return None
    if after is None or _detect_screen_phase(after, scale) != "select":
        return None
    return requested


def _request_morositas(scale: float) -> bool:
    """在 13 层+ 高压首回合尝试发动 Chesed (MOROSITAS) 拉平攻防等级。"""
    auto.mouse_click(int(round(2405 * scale)), int(round(195 * scale)))
    time.sleep(0.75)

    frame = _safe_color_screenshot(retries=3)
    if frame is None:
        return False

    h, w = frame.shape[:2]
    x1, x2 = int(round(1100 * scale)), min(w, int(round(2200 * scale)))
    y1, y2 = int(round(320 * scale)), min(h, int(round(1150 * scale)))
    res = ocr.run(frame[y1:y2, x1:x2])
    boxes = getattr(res, "boxes", None)
    txts = getattr(res, "txts", None)
    if boxes is None or txts is None:
        auto.input_handler.key_press("escape")
        return False

    moro_pt: tuple[int, int] | None = None
    act_pt: tuple[int, int] | None = None
    for box, txt in zip(boxes, txts):
        cx = x1 + int(np.mean([p[0] for p in box]))
        cy = y1 + int(np.mean([p[1] for p in box]))
        if "MOROSITAS" in str(txt).upper():
            moro_pt = (cx, cy)
        if "发动" in str(txt):
            act_pt = (cx, cy)

    if act_pt is None:
        auto.input_handler.key_press("escape")
        time.sleep(0.3)
        return False

    if moro_pt is not None:
        auto.mouse_click(*moro_pt)
        time.sleep(0.45)

    def _read_moro_panel() -> tuple[np.ndarray | None, str]:
        fr = _safe_color_screenshot(retries=3)
        if fr is None:
            return (None, "")
        r2 = ocr.run(fr[int(round(320 * scale)) : min(h, int(round(1000 * scale))), x1:x2])
        return (fr, " ".join(str(t) for t in (getattr(r2, "txts", None) or [])))

    frame2, txt2 = _read_moro_panel()
    if frame2 is None:
        auto.input_handler.key_press("escape")
        return False

    if "攻击等级" not in txt2 or "生成1次无需消耗" in txt2:
        auto.mouse_click(int(round(955 * scale)), int(round(620 * scale)))
        time.sleep(0.45)
        frame2, txt2 = _read_moro_panel()
        if frame2 is None:
            auto.input_handler.key_press("escape")
            return False

    ax, ay = act_pt
    pad_y, pad_x = int(round(25 * scale)), int(round(60 * scale))
    act_patch = frame2[max(0, ay - pad_y) : min(h, ay + pad_y), max(0, ax - pad_x) : min(w, ax + pad_x)]
    max_r = int(act_patch[:, :, 2].max()) if act_patch.size else 0
    if max_r > 180 and "攻击等级" in txt2 and "生成1次无需消耗" not in txt2:
        auto.mouse_click(*act_pt)
        time.sleep(3.0)
        log.info("已点击 MOROSITAS 发动，等待核对选牌界面")
        return True

    auto.input_handler.key_press("escape")
    time.sleep(0.3)
    return False


def _selection_buttons(frame: np.ndarray, scale: float) -> bool:
    """An orange hit effect can put a false gear over a damage caption."""
    gear = _detect_orange_gear_center(frame, scale)
    if gear is None:
        return False
    crop = _battle_button_crop(frame, scale, gear)
    if not crop.size:
        return False
    text = _default_ocr_text(crop)
    return ("胜率" in text or any(k in text.upper() for k in ("START", "WIN RATE", "WINRATE"))
            or ("伤害" in text and _fielded_bar(frame) is not None))


def _detect_screen_phase(frame: np.ndarray | None, scale: float, *, check_victory_ocr: bool = True) -> str:
    from module.expert.screen_state import trial_status_layout

    if frame is None:
        return "loading"
    # The dimmed board behind this popup still contains readable 胜率 text.
    if trial_status_layout(frame):
        return "trial_status"
    h, w = frame.shape[:2]

    if _selection_buttons(frame, scale):
        return "select"

    if not check_victory_ocr:
        return "animating"

    # Call 1: ui_crop (1100..2460, 940..1260)
    ui_crop = frame[
        min(h - 1, int(round(940 * scale))) : min(h, int(round(1260 * scale))),
        min(w - 1, int(round(1100 * scale))) : min(w, int(round(2460 * scale))),
    ]
    txt_ui = _default_ocr_text(ui_crop)

    # 战后饰品/苦难/结算特征：若 ui_crop 包含直接胜利标识，提前返回 victory
    if any(k in txt_ui for k in ("获得E.G.O", "追加的苦难", "拒绝饰品")):
        return "victory"

    is_ui_rejected = any(m in txt_ui for m in NON_COMBAT_REJECT_MARKERS)

    # 仅当未被饰品/试炼词条阻断，且明确检测到胜率/START时判为 select（无橙色齿轮时严禁将独立“伤害”无“胜率”误判为 select）
    if not is_ui_rejected and (
        any(k in txt_ui.upper() for k in SELECT_STRONG_MARKERS_EN)
        or any(k in txt_ui for k in SELECT_STRONG_MARKERS_ZH)
    ):
        return "select"

    # Call 2 (optional): card_crop 紧缩右下动作区
    card_crop = frame[
        min(h - 1, int(round(1100 * scale))) : min(h, int(round(1390 * scale))),
        min(w - 1, int(round(1950 * scale))) : min(w, int(round(2450 * scale))),
    ]
    if not is_ui_rejected and card_crop.size > 0 and float(card_crop.std()) >= 12.0:
        txt_card = _default_ocr_text(card_crop)
        if not any(m in txt_card for m in NON_COMBAT_REJECT_MARKERS) and (
            any(k in txt_card.upper() for k in SELECT_STRONG_MARKERS_EN)
            or any(k in txt_card for k in SELECT_STRONG_MARKERS_ZH)
        ):
            return "select"

    # Call 3: mid_crop 判定胜利/战后结算/失败
    mid_crop = frame[
        min(h - 1, int(round(250 * scale))) : min(h, int(round(1050 * scale))),
        min(w - 1, int(round(600 * scale))) : min(w, int(round(1950 * scale))),
    ]
    txt_mid = _default_ocr_text(mid_crop)
    upper_mid = txt_mid.upper()
    if any(k in upper_mid for k in VICTORY_SETTLEMENT_MARKERS_EN) or any(
        k in txt_mid for k in VICTORY_SETTLEMENT_MARKERS_ZH
    ):
        return "victory"
    if has_defeat_markers(txt_mid):
        return "defeat"

    map_crop = frame[
        min(h - 1, int(round(h * 0.10))) : min(h, int(round(h * 0.22))),
        0 : min(w, int(round(w * 0.28))),
    ]
    if map_crop.size > 0 and float(map_crop.std()) >= 12.0:
        txt_map = _default_ocr_text(map_crop)
        if "正在探索" in txt_map or "EXPLORING" in txt_map.upper():
            return "victory"

    return "animating"


_ORIG_DETECT_SCREEN_PHASE = _detect_screen_phase


def _evaluate_hopeless_battle_state(
    *,
    total_cols: int,
    active_portraits: int,
    bad_count: int,
    hopeless_count: int,
    consec_hopeless_turns: int,
    prev_turn_all_unmitigated: bool,
) -> str | None:
    """判定极难/常规战斗是否已毫无胜率；满足时禁止使用 E.G.O 并触发直接结算。"""
    if total_cols <= 0 or bad_count < total_cols:
        return None
    if active_portraits <= 2:
        if (total_cols >= 2 and hopeless_count >= 2) or (consec_hopeless_turns >= 2 and hopeless_count >= 1):
            return f"squad_collapsed(portraits={active_portraits},bad={bad_count}/{total_cols})"
        return None
    severe_wall = hopeless_count >= max(2, total_cols - 1)
    if total_cols >= 3 and severe_wall:
        if active_portraits <= 3:
            return f"depleted_all_hopeless(portraits={active_portraits},hopeless={hopeless_count}/{total_cols})"
        if consec_hopeless_turns >= 2 or prev_turn_all_unmitigated:
            return (
                f"sustained_all_hopeless(consec={consec_hopeless_turns},"
                f"hopeless={hopeless_count}/{total_cols})"
            )
    return None


def hopeless_settle(floor, controller, *, marker=None):
    """Approve a single monitored settlement, never an extra combat dispatch."""
    from module.expert.last_stand import HopelessSettle

    if 11 <= floor <= 15 and controller is not None:
        verified = controller.verify(floor, marker)
        if verified:
            raise HopelessSettle(floor, verified)


def _give_up_hopeless_battle(scale: float) -> bool:
    """毫无胜率时通过 ESC -> 放弃/确认快速退出战斗，交由外层直接结算。"""
    try:
        auto.input_handler.key_press("escape")
    except Exception:
        try:
            auto.key_press("esc")
        except Exception:
            return False
    time.sleep(0.6)
    triggered = False
    for _ in range(4):
        if auto.click_element("battle/give_up_assets.png") or auto.click_element(
            "放弃", find_type="text", model="clam"
        ):
            triggered = True
            time.sleep(0.45)
        if auto.click_element("mirror/road_in_mir/towindow&forfeit_confirm_assets.png") or auto.click_element(
            "确认", find_type="text", model="clam"
        ):
            triggered = True
            time.sleep(0.8)
            break
        chk = _safe_color_screenshot(retries=1)
        if chk is not None and _detect_screen_phase(chk, scale) != "select":
            break
        time.sleep(0.6)
    return triggered


def _battle_button_crop(frame: np.ndarray, scale: float, gear: tuple[int, int]) -> np.ndarray:
    # A fixed left edge at 1920 clips the first glyph on a six-slot board.
    h, w = frame.shape[:2]
    if gear[0] / scale >= 2080:
        return frame[
            max(0, round(940 * scale)) : min(h, round(1260 * scale)),
            max(0, round(gear[0] - 120 * scale)) : min(w, round(2520 * scale)),
        ]
    left = min(w - 1, round(1920 * scale), gear[0] + round(100 * scale))
    # On the five-action board the orange mask only sees the right
    # edge of the gear. A crop based on that edge cuts off both labels.
    if (1740 <= gear[0] / scale <= 1810 and 1040 <= gear[1] / scale <= 1160
            and _fielded_bar(frame) in ((1, 5), (4, 5))):
        left = round(1770 * scale)
    top = min(h - 1, round(1030 * scale))
    return frame[top:round(1405 * scale), left:round(2260 * scale)]


def _unlit_battle_gear(frame: np.ndarray, scale: float) -> tuple[int, int] | None:
    """Require the gear and both adjacent labels on a dim, stationary board."""
    from module.expert.screen_state import _match_template_presence

    # F13 TURN 25: the right gear moved to (1754, 1096). Orange alone
    # missed it both before Enter and when checking for departure afterwards.
    if frame.shape[0] < max(540, 1240 * scale) or frame.shape[1] < 2200 * scale or frame.shape[2] != 3:
        return None
    # Skip template matching on playback frames without the two gold labels.
    left, top = round(1820 * scale), round(1020 * scale)
    panel = frame[top:round(1240 * scale), left:round(2250 * scale)]
    gold = cv2.inRange(panel, (50, 135, 207), (181, 232, 255))
    min_ink = 320 * scale**2
    if cv2.countNonZero(gold) < 2 * min_ink:
        return None
    # With nine actions the dim gear is centred at 1982. The template
    # extends past 2000, and its two labels move to about 2166.
    roi = (round(1670 * scale), round(1000 * scale), round(2048 * scale), round(1200 * scale))
    _, _, gear = _match_template_presence(
        frame, "assets/images/default/share/battle/gear_right.png", threshold=0.90, roi=roi,
    )
    if gear is None:
        return None
    x, y = gear[0] - left, gear[1] - top
    for dy in (-5, 74):
        label = gold[
            y + round((dy - 26) * scale) : y + round((dy + 26) * scale),
            x + round(130 * scale) : x + round(234 * scale),
        ]
        if not label.size or not min_ink <= cv2.countNonZero(label) <= 2400 * scale**2:
            return None
    return gear


def _compact_lit_gear(
    frame: np.ndarray | None, scale: float, *, opening_slots: int | None = None,
) -> tuple[int, int] | None:
    """Locate a lit short bar. One/two slots require an explicit first-turn lineup."""
    if (frame is None or frame.ndim != 3 or scale < .5 or frame.shape[0] < 1408 * scale
            or frame.shape[1] < 2076 * scale or frame.shape[2] != 3):
        return None
    if opening_slots is not None and opening_slots not in (1, 2):
        return None

    def ink(left, top, right, bottom, *, orange=False):
        patch = frame[round(top * scale):round(bottom * scale), round(left * scale):round(right * scale)]
        low, high = ((0, 85, 180), (80, 175, 255)) if orange else ((50, 135, 207), (181, 232, 255))
        return cv2.countNonZero(cv2.inRange(patch, low, high)) / (patch.shape[0] * patch.shape[1])

    # The stack shifts by 76 px per action, including repeat slots. Require
    # both posts, a lit hub inside its orange ring and two separate labels.
    # The card's left edge on the archived two-action board is x=1558,
    # 77 px left of the three-action board. Never treat extra actions as owners.
    for width in ((opening_slots,) if opening_slots is not None else (3, 4, 5)):
        x = 1534 + (width - 3) * 76
        if not .45 <= ink(x-31, 1091, x+31, 1151) <= .85:
            continue
        if (not .23 <= ink(x-86, 1028, x+94, 1208, orange=True) <= .52
                or not all(.10 <= ink(x+127, y-26, x+225, y+26) <= .38 for y in (1090, 1170))):
            continue
        bar = _fielded_bar(frame)
        if bar and bar[1] == width and (opening_slots is None or bar[0] == opening_slots):
            return round(x * scale), round(1121 * scale)
    return None


def _opening_assignment_visible(frame: np.ndarray | None, width: int) -> bool:
    """Before Win Rate the hub can be dark. Verify the card edge and both labels at 1440p."""
    from module.expert.screen_state import _get_template, _match_template_presence

    if (width not in (1, 2) or frame is None or frame.shape != (1440, 2560, 3)
            or _fielded_bar(frame) != (width, width)):
        return False
    x = 1534 + (width - 3) * 76
    asset = "assets/images/default/share/battle/win_rate_card.png"
    _, score, card = _match_template_presence(frame, asset, threshold=.8, roi=(x + 90, 1040, x + 140, 1216))
    if not card and width == 1 and score >= .75:
        # The cyan forest shows through the edge. Verify the red channel
        # at the exact solo anchor, then still require both gold labels and OCR.
        template = _get_template(asset)
        edge = frame[1053:1202, x+100:x+128]
        if (template is not None and template.shape == edge.shape
                and cv2.matchTemplate(edge, template, cv2.TM_CCOEFF_NORMED)[0, 0] >= .75
                and cv2.matchTemplate(edge[:, :, 2], template[:, :, 2], cv2.TM_CCOEFF_NORMED)[0, 0] >= .91):
            card = (x + 114, 1127)
    if not card:
        return False
    gold = cv2.inRange(frame[1050:1210, x+127:x+225], (50, 135, 207), (181, 232, 255))
    if not all(.10 <= (gold[y-26:y+26] > 0).mean() <= .38 for y in (40, 120)):
        return False
    return _assignment_target(frame, 1.0, use_damage=False, card=card, gear=(x, 1121)) is not None


def _detect_orange_gear_center(frame: np.ndarray | None, scale: float) -> tuple[int, int] | None:
    if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim < 3:
        return None
    if compact := _compact_lit_gear(frame, scale):
        return compact
    h, w = frame.shape[:2]
    # Expanded >= 10-slot action bar shifts START gear right to ~x=2226, y=1103.
    bar = _fielded_bar(frame)
    if bar is not None and bar[1] >= 10:
        ex1 = max(0, min(w - 1, int(round(2080 * scale))))
        ex2 = max(ex1 + 1, min(w, int(round(2360 * scale))))
        ey1 = max(0, min(h - 1, int(round(950 * scale))))
        ey2 = max(ey1 + 1, min(h, int(round(1280 * scale))))
        epatch = frame[ey1:ey2, ex1:ex2]
        if epatch.size > 0:
            ebc = epatch[:, :, 0].astype(np.int16)
            egc = epatch[:, :, 1].astype(np.int16)
            erc = epatch[:, :, 2].astype(np.int16)
            eorange = (erc > 180) & (egc > 85) & (egc < 175) & (ebc < 80) & ((erc - ebc) > 100)
            eys, exs = np.where(eorange)
            if len(exs) >= max(50, int(round(600 * scale * scale))):
                return (int(round(ex1 + float(exs.mean()))), int(round(ey1 + float(eys.mean()))))
    x1 = max(0, min(w - 1, int(round(1750 * scale))))
    x2 = max(x1 + 1, min(w, int(round(2080 * scale))))
    y1 = max(0, min(h - 1, int(round(1050 * scale))))
    y2 = max(y1 + 1, min(h, int(round(1400 * scale))))
    patch = frame[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    bc = patch[:, :, 0].astype(np.int16)
    gc = patch[:, :, 1].astype(np.int16)
    rc = patch[:, :, 2].astype(np.int16)
    orange = (rc > 180) & (gc > 85) & (gc < 175) & (bc < 80) & ((rc - bc) > 100)
    ys, xs = np.where(orange)
    if len(xs) < max(50, int(round(600 * scale * scale))):
        return _unlit_battle_gear(frame, scale)
    return (int(round(x1 + float(xs.mean()))), int(round(y1 + float(ys.mean()))))


def _assignment_target(
    frame: np.ndarray, scale: float, *, use_damage: bool,
    card: tuple[int, int] | None, gear: tuple[int, int] | None,
) -> tuple[int, int] | None:
    """Locate the two-button stack without using the centroid of unrelated orange effects."""
    from module.expert.screen_state import _safe_ocr

    if gear and gear[0] / scale < 1700:
        x = gear[0] + round(80 * scale)
        y = round(1000 * scale)
        tokens, centers = _safe_ocr(frame[y:round(1280 * scale), x:x+round(310 * scale)])
        if tokens != ["胜率", "伤害"] or len(centers) != 2:
            return None
        if not all(abs(cx / scale - 96) <= 12 and abs(cy / scale - expected) <= 12
                   for (cx, cy), expected in zip(centers, (90, 170))):
            return None
        cx, cy = centers[int(use_damage)]
        return x + cx, y + cy
    if card:
        # The card template straddles the left edge of both controls.
        return round(card[0] + 50 * scale), round(card[1] + (42 if use_damage else -50) * scale)
    if gear and 1960 < gear[0] / scale <= 2000 and 1070 <= gear[1] / scale <= 1120:
        return gear[0] + round(184 * scale), gear[1] + round((74 if use_damage else -6) * scale)
    if gear and 1700 <= gear[0] / scale <= 1960 and 1040 <= gear[1] / scale <= 1160:
        # Both controls move with the matched gear. Fixed X=2048 is outside
        # the six-slot button, which ends at X=2030.
        dx, dy = (212, 74) if use_damage else (220, -11)
        return gear[0] + round(dx * scale), gear[1] + round(dy * scale)

    # Special layouts may lack both templates. Only accept a unique visible label.
    x, y = round(1900 * scale), round(1000 * scale)
    tokens, centers = _safe_ocr(frame[y:, x:round(2260 * scale)])
    if len(tokens) != len(centers):
        return None
    label = "伤害" if use_damage else "胜率"
    bands = ((1140, 1200), (1370, 1430)) if use_damage else ((1060, 1120), (1300, 1365))
    matches = [(x + cx, y + cy) for token, (cx, cy) in zip(tokens, centers)
               if token == label and 1970 <= (x + cx) / scale <= 2095
               and any(lo <= (y + cy) / scale <= hi for lo, hi in bands)]
    # The illuminated animation can hide the gear template. On the wide
    # board require both unique labels stacked in their observed positions.
    wide = [(token, x + cx, y + cy) for token, (cx, cy) in zip(tokens, centers)
            if token in ("胜率", "伤害") and 2130 <= (x + cx) / scale <= 2200]
    if wide:
        if matches or len(wide) != 2 or {row[0] for row in wide} != {"胜率", "伤害"}:
            return None
        top, bottom = sorted(wide, key=lambda row: row[2])
        if (top[0] != "胜率" or abs(top[1] - bottom[1]) > 15 * scale
                or not 1070 <= top[2] / scale <= 1110 or not 1150 <= bottom[2] / scale <= 1190):
            return None
        return bottom[1:] if use_damage else top[1:]
    return matches[0] if len(matches) == 1 else None


def _dim_five_controls(frame: np.ndarray | None, scale: float) -> bool:
    """F12 solo and F13 four survivors share a dark gear and a five-action bar."""
    from module.expert.screen_state import _match_template_presence

    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or scale < .5
            or frame.ndim != 3 or frame.shape[2] != 3
            or frame.shape[0] < 1408 * scale or frame.shape[1] < 2076 * scale):
        return False
    # The exact same frame gave (1678, 1100) at 1440p and (1677, 1099)
    # at 1080p after normalization. An alternate control style centres at 1682.
    def matches(name: str, box: tuple[int, int, int, int], x: int, y: int, threshold: float) -> bool:
        point = _match_template_presence(
            frame, f"assets/images/default/share/battle/{name}.png",
            threshold=threshold, roi=tuple(round(n * scale) for n in box),
        )[2]
        return bool(point and abs(point[0] / scale - x) <= 7 and abs(point[1] / scale - y) <= 7)

    if (not matches("gear_right", (1596, 1010, 1786, 1220), 1680, 1097, .92)
            or not matches("win_rate_card", (1776, 1040, 1826, 1216), 1801, 1128, .70)
            or _fielded_bar(frame) not in ((1, 5), (4, 5))):
        return False
    for y in (1090, 1170):
        label = frame[round((y-26)*scale):round((y+26)*scale), round(1813*scale):round(1911*scale)]
        ink = cv2.inRange(label, (50, 135, 207), (181, 232, 255))
        if not .10 <= cv2.countNonZero(ink) / ink.size <= .38:
            return False
    return True


def _inactive_full_bar(frame: np.ndarray | None, scale: float) -> bool:
    """A lit seven-slot gear can outlast START. Only suppress input, never credit a turn."""
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or not .5 <= scale <= 1
            or frame.shape != (round(1440 * scale), round(2560 * scale), 3)):
        return False
    # F11/F12/F13 paired captures, 1440p reference. The inner disc is 75-78%
    # gold when lit and under 2% on the unassigned board. Both buttons keep
    # their labels but turn dark (63-65%, versus 2-11% on the selected one).
    def coverage(left: int, top: int, right: int, bottom: int, *,
                 low: tuple[int, int, int] = (50, 135, 207),
                 high: tuple[int, int, int] = (181, 232, 255)) -> float:
        area = frame[round(top*scale):round(bottom*scale), round(left*scale):round(right*scale)]
        return cv2.countNonZero(cv2.inRange(area, low, high)) / (area.shape[0] * area.shape[1])

    if (not .60 <= coverage(1810, 1088, 1868, 1143) <= .90
            or coverage(1792, 985, 1886, 1029) > .04
            or not .25 <= coverage(1756, 1029, 1928, 1204, low=(0, 85, 180), high=(80, 175, 255)) <= .5):
        return False
    for y in (1090, 1170):
        if (not .10 <= coverage(1968, y-26, 2064, y+26) <= .34
                or not .52 <= coverage(1980, y-31, 2094, y+30, low=(0, 0, 25), high=(29, 29, 88)) <= .87):
            return False
    return _fielded_layout(frame, check_inactive_posts=True) == [True] * 7


def _click_winrate_and_start(
    scale: float,
    *,
    use_damage: bool = False,
    press_start: bool = True,
    click_winrate: bool = True,
) -> bool:
    """鼠标直点『胜率/伤害』并可选点『START 齿轮』，绕过 Focused Encounter 或 X11 失焦下的 P+Enter 死锁。
    当 click_winrate=False 时只尝试点击 START 齿轮，不追加回车。
    """
    from module.expert.screen_state import (
        _match_template_presence,
        detect_battle_detail_drawer_bgr,
        guided_winrate_target,
        trial_status_layout,
    )

    # The extreme loop captures BGR frames directly. auto.find_element would
    # instead search auto.screenshot, which can still be from a prior turn.
    def button(frame: np.ndarray, name: str) -> tuple[int, int] | None:
        roi = (round(1670 * scale), round(990 * scale), round(2270 * scale), round(1440 * scale))
        return _match_template_presence(
            frame, f"assets/images/default/share/battle/{name}.png", roi=roi,
        )[2]

    # 先轻点左上角远离敌方/Boss 本体的安全空白区（避开场中 1280,120 防止反复弹出异想体详情抽屉）
    auto.mouse_click(int(round(340 * scale)), int(round(110 * scale)))
    time.sleep(0.15)
    cur_frame = _safe_color_screenshot(retries=1)
    if (not click_winrate or press_start) and _inactive_full_bar(cur_frame, scale):
        return False
    if _dim_five_controls(cur_frame, scale):
        # Reassign only. A fresh, lit bar must be seen by the caller before Enter.
        if (press_start or not click_winrate or trial_status_layout(cur_frame)
                or guided_winrate_target(cur_frame) is not None or detect_battle_detail_drawer_bgr(cur_frame)[0]):
            return False
        target = _assignment_target(cur_frame, scale, use_damage=use_damage, card=None,
                                    gear=(round(1686 * scale), round(1121 * scale)))
        if target is None:
            return False
        auto.mouse_click(*target)
        time.sleep(.55)
        return True
    gear_center = _detect_orange_gear_center(cur_frame, scale)
    if cur_frame is None or gear_center is None or guided_winrate_target(cur_frame) is not None:
        return False
    compact = gear_center[0] / scale < 1700
    if click_winrate or compact:
        card = None if compact else button(cur_frame, "win_rate_card")
        gear = gear_center if compact else (None if card else button(cur_frame, "gear_right"))
        target = _assignment_target(cur_frame, scale, use_damage=use_damage, card=card, gear=gear)
        if target is None:
            return False
    if click_winrate:
        auto.mouse_click(*target)
        time.sleep(0.55)

    if not press_start:
        return True
    if click_winrate:
        cur_frame = _safe_color_screenshot(retries=1)
        if _inactive_full_bar(cur_frame, scale):
            return False
        previous = gear_center
        gear_center = _detect_orange_gear_center(cur_frame, scale)
        if cur_frame is None or gear_center is None or guided_winrate_target(cur_frame) is not None:
            return False
        if (compact or gear_center[0] / scale < 1700) and previous != gear_center:
            return False
    gear_pos = gear_center if compact else button(cur_frame, "gear_right") or gear_center
    auto.mouse_click(*gear_pos)
    time.sleep(0.35)
    # The click can already have started playback. Do not submit again then.
    after_click = _safe_color_screenshot(retries=1)
    if _inactive_full_bar(after_click, scale):
        return False
    remaining = _detect_orange_gear_center(after_click, scale)
    # A gear click is an attempt. The caller verifies departure and
    # bounds reassignment. Never queue an extra key after the click.
    return after_click is not None and remaining is None


def _playback_without_bar(frame: np.ndarray, scale: float) -> bool:
    """During an attack, the pause glyph replaces the selection arrow above the skills."""
    from module.expert.screen_state import _get_template

    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or not .5 <= scale <= 1
            or frame.shape != (round(1440*scale), round(2560*scale), 3)):
        return False
    # Orange chain links and hit effects can sit in the START search area.
    # Check both lit strokes and their dark gap before matching the fixed HUD.
    patch = frame[round(42*scale):round(121*scale), round(2322*scale):round(2398*scale)]
    icon = cv2.resize(patch, (76, 79))
    red = icon[18:43, :, 2]
    if min(red[:, 23:30].mean(), red[:, 45:51].mean()) < 155 or red[:, 36:39].mean() > 35:
        return False
    template = _get_template("assets/images/default/share/battle/pause_assets.png")
    return bool(template is not None and template.shape == (1440, 2560, 3)
                and cv2.matchTemplate(icon, template[42:121, 2322:2398], cv2.TM_CCOEFF_NORMED)[0, 0] >= .90
                and _fielded_bar(frame) is None and not _selection_buttons(frame, scale))


def _submission_state(frame: np.ndarray | None, scale: float, *, verify_only: bool = False) -> str:
    """Only report a departure on an unobstructed frame. Never click through a drawer."""
    from module.expert.screen_state import trial_status_layout

    if frame is None or trial_status_layout(frame) or lowered_six_targets(frame, scale):
        return "unverified"
    # The enemy info drawer hides the START gear exactly like playback. Close
    # it, then let the main loop reacquire the board before another input.
    if _dismiss_battle_detail_drawer_if_present(frame, scale):
        return "unverified"
    # A dim pair with the gear still lit also occurred in an old, stationary
    # save. Skip only the immediate repeated input, not the departure check.
    if not verify_only and _inactive_full_bar(frame, scale):
        return "dim_controls"
    if _dim_five_controls(frame, scale):
        return "pending" if verify_only else "unverified"
    if _playback_without_bar(frame, scale):
        # Departure only. The next wave, turn and any E.G.O still need their own receipts.
        return "departed"
    if verify_only:
        # After the last input we only need to check whether START vanished.
        # Do not consume the next phase or use missing button text as success.
        return "pending" if _detect_orange_gear_center(frame, scale) else "departed"
    if _detect_screen_phase is _ORIG_DETECT_SCREEN_PHASE:
        if _detect_orange_gear_center(frame, scale) is None:
            return "departed"
        phase = _detect_screen_phase(frame, scale, check_victory_ocr=False)
        # A failed button OCR while the gear remains is inconclusive.
        return "select" if phase == "select" else "unverified"
    return "select" if _detect_screen_phase(frame, scale) == "select" else "departed"


def _aim_at_probe(frame: np.ndarray, scale: float) -> bool:
    """The targeting cursor has a yellow tip and a dashed orange tail extending back to a skill."""
    def area(left, top, right, bottom, low, high):
        part = frame[round(top * scale):round(bottom * scale), round(left * scale):round(right * scale)]
        if not part.size:
            return 0
        return cv2.countNonZero(cv2.inRange(cv2.cvtColor(part, cv2.COLOR_BGR2HSV), low, high)) / scale**2

    return (area(698, 146, 822, 251, (17, 178, 222), (37, 255, 255)) >= 650
            and area(715, 250, 888, 417, (7, 188, 185), (16, 255, 255)) >= 850)


def _dominant_clash_preview(frame: np.ndarray) -> bool:
    """Both skill panels and the center prediction must be visible on the hover, before a click."""
    top = frame[:round(frame.shape[0] * 207 / 1440)]
    if not top.size:
        return False
    if top.shape[:2] != (207, 2560):
        top = cv2.resize(top, (2560, 207))
    if _default_ocr_text(top[:82, 1148:1410]).strip() != "绝对优势":
        return False
    panels = _default_ocr_text(top[:, 460:2100])
    return "绝对优势" in panels and panels.count("技能效果") == 2 and "劣势" not in panels


def _probe_cover(frame: np.ndarray, cols: list[dict], states: list[dict], blocked: set[float],
                 marker: tuple[str, str], check_deadline: Callable) -> tuple[str, float | None, np.ndarray | None]:
    """F15 only. Compare real clash previews before and during one reversible isolated drag."""
    from module.expert.cover import cover_candidate, preview_id, try_cover
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, trial_status_layout
    from module.platform_compat import get_isolated_x11_display

    offer = cover_candidate(cols, states, blocked)
    display = get_isolated_x11_display()
    drag = getattr(auto, "mouse_drag_verified", None)
    if (not offer or not display or not callable(drag) or frame.shape != (1440, 2560, 3)
            or not all(marker) or _fielded_bar(frame) != (len(cols), len(cols))):
        return "no_candidate", None, frame
    targets = _detect_focused_enemy_slots_bgr(frame, 1.)
    if not 1 <= len(targets) <= 3:
        return "ambiguous_targets", None, frame
    mapping = {round(c["cx"]): c for c in cols}
    donor = mapping[offer.source[0]]
    patient = mapping[offer.patient[0]]
    subjects = _portrait_samples(frame, [patient, donor])
    if len(subjects) != 2:
        return "unverified_portraits", None, frame

    def same_board(image: np.ndarray) -> bool:
        if (image is None or display != get_isolated_x11_display() or image.shape != frame.shape
                or trial_status_layout(image) or detect_battle_detail_drawer_bgr(image)[0]
                or _read_wave_turn(image, 1.) != marker or not _selection_buttons(image, 1.)
                or _fielded_bar(image) != (len(cols), len(cols)) or _is_ego_wheel_open(image)[0]):
            return False
        moved = _portrait_moves(subjects, _portrait_samples(image, cols))
        return all(moved.get(x) == x and not receipts.ego_badge(image, x, 1.) for x in subjects)

    def move(point: tuple[int, int]) -> None:
        check_deadline()
        if get_isolated_x11_display() == display:
            auto.mouse_to_blank(point)

    def capture() -> np.ndarray | None:
        check_deadline()
        time.sleep(.18)
        return _safe_color_screenshot(retries=1)

    def identify(image: np.ndarray, point: tuple[int, int]) -> str | None:
        # A donor must be attacking unopposed already. Never remove a duel from another ally.
        if point == offer.source:
            verdict = _classify_ribbon_at_cx_bgr(image, donor["ribbon_x"], donor["cx"], strict=True,
                                                  expected_row=int(point[1] == 1025), unopposed_only=True)
            return verdict if verdict == "单方面攻击" else None
        if point == offer.patient:
            if _classify_ribbon_at_cx_bgr(image, patient["ribbon_x"], patient["cx"], strict=True,
                                          expected_row=int(point[1] == 1025)) != "绝对劣势":
                return None
        return preview_id(image, _default_ocr_text, required="绝对劣势")

    def dominant(image: np.ndarray, key: str) -> bool:
        return preview_id(image, _default_ocr_text, required="绝对优势") == key

    def stable_drag(start: tuple, target: tuple, check: Callable, verify: Callable) -> bool:
        def offered() -> bool:
            if not check():
                return False
            board = capture()
            return bool(same_board(board) and _detect_focused_enemy_slots_bgr(board, 1.) == targets
                        and identify(board, start) == "单方面攻击")

        return drag(start, target, offered, verify)

    try:
        status = try_cover(offer, frame, targets, capture=capture, same_board=same_board,
                           move=move, identify=identify, drag=stable_drag, dominant=dominant)
    finally:
        if get_isolated_x11_display() == display:
            auto.mouse_to_blank((340, 110))
    after = capture()
    if not same_board(after):
        return "changed", None, None
    reserved = donor["cx"] if status == "released" else None
    if reserved is not None and all(_classify_ribbon_at_cx_bgr(
            after, c["ribbon_x"], c["cx"], strict=True) == "favorable" for c in (donor, patient)):
        status = "improved"
    return status, reserved, after


def _lowered_controls(frame, scale):
    gear = _detect_orange_gear_center(frame, scale)
    return bool(gear and 1790 <= gear[0] / scale <= 1950 and 1190 <= gear[1] / scale <= 1310)


def _unlit_retry_board(frame, scale):
    """Verify an unassigned seven-person board independently of the orange mask."""
    from module.expert.screen_state import _safe_ocr, guided_winrate_target, trial_status_layout

    # With the mouse over the skill under the old Confirm button, orange
    # portrait pixels can put the estimated gear at y=1230 instead of 1096.
    # Require the actual template, both labels and both ends of the roster.
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return False
    gear = _unlit_battle_gear(frame, scale)
    if not gear or abs(gear[0] / scale - 1830) > 8 or abs(gear[1] / scale - 1096) > 8:
        return False
    if trial_status_layout(frame) or guided_winrate_target(frame) is not None or _aim_at_probe(frame, scale):
        return False
    roster = _fielded_bar(frame)
    if roster != (7, 7) and (roster is not None or _fielded_layout(frame, check_retry_posts=True) != [True]*7):
        return False
    panel = frame[round(1010 * scale):round(1220 * scale), round(1940 * scale):round(2110 * scale)]
    texts, centers = _safe_ocr(panel)
    return (texts == ["胜率", "伤害"] and len(centers) == 2
            and all(abs(x / scale - 74) <= 10 and abs(y / scale - expected) <= 10
                    for (x, y), expected in zip(centers, (80, 160))))


def lowered_six_targets(frame: np.ndarray, scale: float) -> list[tuple[int, int]]:
    """Six compact part slots on the 1440p lowered board. Only return candidates for a hover."""
    if (not isinstance(frame, np.ndarray) or frame.shape != (1440, 2560, 3) or scale != 1
            or not _aim_at_probe(frame, scale) or not _lowered_controls(frame, scale)):
        return []
    # The normal detector ends at y=650. This row is lower and smaller, with arrows
    # partly covering the last label. Require icon, numeral and right rim in all six lanes.
    centers = (1069, 1149, 1228, 1307, 1387, 1466)
    for x in centers:
        b, g, r = cv2.split(frame[660:808, x-36:x+37])
        gold = (r > 110) & (g > 84) & (b > 42) & (r > g) & (r < 1.45 * g) & (g > 1.08 * b)
        red = (r > 90) & (r < 218) & (r > 1.75 * g) & (r > 1.85 * b) & (g > 22) & (g < 101)
        if (gold[15:33, 26:46].mean() < .32 or not .015 <= gold[45:73, 23:49].mean() <= .24
                or not .12 <= red[78:140, 46:72].mean() <= .5):
            return []
    return [(x, 771) for x in centers]


def _resolve_lower_pointer(frame, target, scale, check_deadline):
    """Distinguish a fixed guide from a pending skill aimed at the win-rate control."""
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, guided_winrate_target, trial_status_layout

    move = getattr(auto.input_handler, "mouse_to_blank", None)
    if not callable(move) or not isinstance(frame, np.ndarray):
        return "guide" if target else "uncertain"
    if trial_status_layout(frame):
        return "uncertain"

    def capture():
        check_deadline()
        fresh = _safe_color_screenshot(retries=1)
        if (fresh is None or fresh.shape != frame.shape or trial_status_layout(fresh)
                or detect_battle_detail_drawer_bgr(fresh)[0]):
            return None
        return fresh

    if target is None:
        # A previous probe may have left the pending skill at the neutral position.
        if not _aim_at_probe(frame, scale) or detect_battle_detail_drawer_bgr(frame)[0]:
            return "uncertain"
        first = frame
    else:
        if _aim_at_probe(frame, scale):
            return "uncertain"
        # Moving the cursor sends no click. A fixed guide must stay on the button.
        move((round(740 * scale), round(153 * scale)))
        time.sleep(.45)
        first = capture()
    if first is None or not _lowered_controls(first, scale):
        return "uncertain"
    if not _aim_at_probe(first, scale):
        still = guided_winrate_target(first)
        if target and still and max(abs(a - b) for a, b in zip(still, target)) <= 16 * scale:
            return "guide"
        return "uncertain"
    compact = lowered_six_targets(first, scale)
    if target is None and not compact:
        return "uncertain"
    detect = lowered_six_targets if compact else _detect_focused_enemy_slots_bgr
    slots = compact or detect(first, scale)
    time.sleep(.25)
    second = capture()
    if second is None or not _lowered_controls(second, scale) or not _aim_at_probe(second, scale):
        return "uncertain"
    stable = [(x, y) for x, y in detect(second, scale)
              if any(max(abs(x - a), abs(y - b)) <= 8 * scale for a, b in slots)]
    for point in (stable if compact else stable[:3]):
        check_deadline()
        move(point)
        time.sleep(.5)
        for _ in range(2):
            peek = capture()
            if peek is None or not _lowered_controls(peek, scale):
                return "uncertain"
            if not _dominant_clash_preview(peek):
                break
            time.sleep(.15)
        else:
            check_deadline()
            auto.mouse_click(*point)
            time.sleep(.8)
            for _ in range(2):
                board = capture()
                if board is None or _lowered_controls(board, scale) or count_fielded_portraits(board) is None:
                    return "uncertain"
                if _detect_screen_phase(board, scale, check_victory_ocr=False) != "select":
                    return "uncertain"
                time.sleep(.15)
            return "linked"
    return "uncertain"


def _pre_assignment_wave(before: np.ndarray, after: np.ndarray, scale: float, game_turn: str) -> str:
    """ENEMY can replace WAVE during assignment. Require both controls and the same turn."""
    if not game_turn:
        return ""
    bar = _fielded_bar(before)
    if (not bar or bar != _fielded_bar(after) or _detect_orange_gear_center(before, scale) is None
            or _detect_orange_gear_center(after, scale) is None):
        return ""
    wave, number = _read_wave_turn(before, scale)
    return wave if number == game_turn and _wave_fraction(wave) == wave else ""


def _pending_assignment_wave(assigned: np.ndarray, pending: np.ndarray, scale: float, game_turn: str) -> str:
    """A rejected seven-person chain can expose WAVE after ENEMY hid it during selection."""
    if pending is assigned or _fielded_bar(assigned) != (7, 7):
        return ""
    wave = _pre_assignment_wave(pending, assigned, scale, game_turn)
    if not wave:
        return ""
    # A new wave or a different deployment can show the same TURN. The
    # original portraits must still be in their original places.
    columns = [{"cx": _LATTICE_CENTER_1440 + i * _LATTICE_PITCH_1440, "is_portrait": True}
               for i in range(-3, 4)]
    faces = _portrait_samples(assigned, columns)
    matches = _portrait_moves(faces, _portrait_samples(pending, columns))
    return wave if len(matches) == 7 and all(x == y for x, y in matches.items()) else ""


def _same_rejected_selection(prior: dict[str, Any], before: np.ndarray, after: np.ndarray,
                             scale: float, wave: str, game_turn: str) -> bool:
    """Each assignment needs its own complete marker. Never feed a retry hint to the clock."""
    previous = prior.get("wave") or prior.get("rejected_selection_wave")
    if not game_turn or prior.get("game_turn") != game_turn or not previous:
        return False
    return previous == (wave or _pre_assignment_wave(before, after, scale, game_turn))


def _manual_chain_ready(scale: float, ready=None) -> bool:
    """Confirm the controls are back before Enter can act on a manual selection."""
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, trial_status_layout

    frame = _safe_color_screenshot(retries=1)
    if frame is None or trial_status_layout(frame) or lowered_six_targets(frame, scale):
        return False
    if _playback_without_bar(frame, scale):
        return False
    dismissed = _dismiss_battle_detail_drawer_if_present(frame, scale)
    # On the seven-slot board a portrait glow at (1837, 1244) passed the
    # orange mask while the real START gear at (1830, 1096) was still dark.
    if (not dismissed and _detect_orange_gear_center(frame, scale) is not None
            and not _dim_five_controls(frame, scale) and not _unlit_retry_board(frame, scale)
            and not _inactive_full_bar(frame, scale)):
        if ready is not None:
            ready.append(frame)
        return True

    # Enemy targeting can open its details over an already prepared chain.
    # Recheck without clicking, sending a second Escape, or reselecting skills.
    time.sleep(0.25)
    restored = _safe_color_screenshot(retries=1)
    if (restored is None or trial_status_layout(restored) or lowered_six_targets(restored, scale)
            or detect_battle_detail_drawer_bgr(restored)[0] or _playback_without_bar(restored, scale)):
        return False
    if (_detect_orange_gear_center(restored, scale) is None or _dim_five_controls(restored, scale)
            or _unlit_retry_board(restored, scale) or _inactive_full_bar(restored, scale)):
        return False
    if _detect_screen_phase(restored, scale, check_victory_ocr=False) != "select":
        return False
    if ready is not None:
        ready.append(restored)
    return True


def _retry_rescue_gear(first: np.ndarray, scale: float, marker: tuple[str, str]) -> None:
    """Retry only the original assignment. No extra key or auto-assignment."""
    from module.expert.screen_state import guided_winrate_target

    if not all(marker) or _read_wave_turn(first, scale) != marker:
        return
    gear = _detect_orange_gear_center(first, scale)
    if not gear or gear[0] < 1700 * scale:
        return
    fresh = _safe_color_screenshot(retries=1)
    if (fresh is None or fresh is first or _submission_state(fresh, scale) != "select"
            or _read_wave_turn(fresh, scale) != marker or _detect_orange_gear_center(fresh, scale) != gear
            or guided_winrate_target(fresh) is not None or _unlit_retry_board(fresh, scale)):
        return
    auto.mouse_click(*gear)


def _support_ready(scale: float, x: float, marker: tuple[str, str] | None, log_row: dict | None = None) -> bool:
    """Distinguish a blocked chain, a missing marker and a card that was no longer visible."""
    reason = "missing_marker"
    if marker and all(marker):
        for attempt in range(2):
            if attempt:
                time.sleep(.25)
            frames = []
            if not _manual_chain_ready(scale, frames) or not frames:
                reason = "chain"
                break
            frame = frames[-1]
            current = _read_wave_turn(frame, scale)
            if current != marker:
                reason = "marker_conflict" if any(a and a != b for a, b in zip(current, marker)) else "missing_marker"
                break
            if receipts.ego_badge(frame, x, scale):
                return True
            reason = "badge"
    if log_row is not None:
        log_row["support_block"] = reason
    return False


def _loaded_chain_gear(frame: np.ndarray) -> tuple[int, int] | None:
    """Require the real, lit start gear on an unobstructed seven-person selection."""
    from module.expert.screen_state import detect_battle_detail_drawer_bgr, trial_status_layout

    current = _detect_orange_gear_center(frame, 1.)
    if (not current or current[0] < 1700
            or _fielded_bar(frame) != (7, 7) or not _selection_buttons(frame, 1.)
            or trial_status_layout(frame) or lowered_six_targets(frame, 1.)
            or _playback_without_bar(frame, 1.) or _dim_five_controls(frame, 1.)
            or _unlit_retry_board(frame, 1.) or _inactive_full_bar(frame, 1.)
            or _is_ego_wheel_open(frame)[0] or detect_battle_detail_drawer_bgr(frame)[0]):
        return None
    return current


def _guard_receipt(loaded: np.ndarray | None, after: np.ndarray | None, marker: tuple[str, str],
                   x: float, check: Callable[[], None]) -> str:
    """Confirm a badge change, never the result of a defense. Do not send another input."""
    if (not isinstance(loaded, np.ndarray) or loaded.shape != (1440, 2560, 3) or loaded.dtype != np.uint8
            or not marker[0] or _wave_fraction(marker[0]) != marker[0]
            or not re.fullmatch(r"[1-9][0-9]{0,2}", marker[1])
            or not any(abs(x - _LATTICE_CENTER_1440 - i * _LATTICE_PITCH_1440) <= 1 for i in range(-3, 4))
            or not receipts.ego_badge(loaded, x, 1.) or _read_wave_turn(loaded, 1.) != marker):
        return "unclear"
    cols = [dict(cx=x, is_portrait=True)]
    face, art = _portrait_samples(loaded, cols), receipts.skill_icon(loaded, x, 1.)
    if not face:
        return "unclear"
    # The ordinary post-click frame can be a fade. Require the same live owner,
    # card art and gear on one further read, within the existing 2.5 s read budget.
    first_gear = first_badge = first_icon = None
    for i in range(2):
        check()
        if i:
            time.sleep(.12)
        start = time.monotonic()
        board = _safe_color_screenshot(retries=1) if i else after
        if (not isinstance(board, np.ndarray) or board.shape != loaded.shape or board.dtype != np.uint8
                or np.shares_memory(loaded, board) or (i and np.shares_memory(after, board))
                or _portrait_moves(face, _portrait_samples(board, cols)).get(x) != x):
            return "unclear"
        gear = _loaded_chain_gear(board)
        if not gear or _read_wave_turn(board, 1.) != marker or time.monotonic() - start > 2.5:
            return "unclear"
        badge, icon = receipts.ego_badge(board, x, 1.), receipts.skill_icon(board, x, 1.)
        if not (receipts.same_skill_art(art, icon) if badge else receipts.different_skill(art, icon)):
            return "unclear"
        if not i:
            first_gear, first_badge, first_icon = gear, badge, icon
        elif gear != first_gear or badge != first_badge or not receipts.same_skill_art(first_icon, icon):
            return "unclear"
    check()
    return "retained" if first_badge else "removed"


def _recheck_dismissed_clash(before: np.ndarray, marker: tuple[str, str], x: float, ribbon: float) -> bool:
    """After rejecting a preview, require the original lower skill and two fresh hopeless forecasts."""
    if (not isinstance(before, np.ndarray) or before.shape != (1440, 2560, 3) or before.dtype != np.uint8
            or not marker[0] or _wave_fraction(marker[0]) != marker[0]
            or not re.fullmatch(r"[1-9][0-9]{0,2}", marker[1])
            or not any(abs(x - _LATTICE_CENTER_1440 - i * _LATTICE_PITCH_1440) <= 1 for i in range(-3, 4))
            or abs(ribbon - _perspective_ribbon_x_1440(x)) > .1):
        return False
    gear = _loaded_chain_gear(before)
    if (not gear or _read_wave_turn(before, 1.) != marker or receipts.ego_badge(before, x, 1.)
            or classify_column_sins_bgr(before, x, 1.)[2]):
        return False
    cols = [dict(cx=x, is_portrait=True)]
    face, art = _portrait_samples(before, cols), receipts.skill_icon(before, x, 1.)
    previous = before
    # Each acquisition must still be fresh when its OCR finishes (same limit as _confirm_card_preview).
    # The second read must independently pass all checks. No retries after a slow or missing frame.
    for delay in (.25, .15):
        time.sleep(delay)
        started = time.monotonic()
        board = _safe_color_screenshot(retries=1)
        if (not isinstance(board, np.ndarray) or board.shape != before.shape or board.dtype != np.uint8
                or np.shares_memory(previous, board) or np.shares_memory(before, board)
                or receipts.changed_sin_rows(before, board) != () or receipts.ego_badge(board, x, 1.)
                or not receipts.same_skill_art(art, receipts.skill_icon(board, x, 1.))
                or classify_column_sins_bgr(board, x, 1.)[2]
                or _portrait_moves(face, _portrait_samples(board, cols)).get(x) != x
                or receipts.staggered(board, x, 1., _default_ocr_text)
                or _loaded_chain_gear(board) != gear or _read_wave_turn(board, 1.) != marker
                or _classify_ribbon_at_cx_bgr(board, ribbon_cx_1440=ribbon, col_x_1440=x, scale=1.,
                                               strict=True, expected_row=0) != "绝对劣势"
                or time.monotonic() - started > 2.5):
            return False
        previous = board
    return True


def _intact_clash_link(pair: tuple[np.ndarray, np.ndarray], marker: tuple[str, str],
                       x: float, ribbon: float) -> bool:
    """Reuse both post-wheel frames before dragging a skill off an already viable target."""
    first, last = pair
    if (not all(isinstance(f, np.ndarray) and f.shape == (1440, 2560, 3) for f in pair)
            or np.shares_memory(first, last)
            or not any(abs(x - _LATTICE_CENTER_1440 - i * _LATTICE_PITCH_1440) <= 1 for i in range(-3, 4))
            or not marker[0] or _wave_fraction(marker[0]) != marker[0]
            or not re.fullmatch(r"[1-9][0-9]{0,2}", marker[1])):
        return False
    gear = _loaded_chain_gear(first)
    if not gear or _loaded_chain_gear(last) != gear:
        return False
    cols = [dict(cx=x, is_portrait=True)]
    if (_portrait_moves(_portrait_samples(first, cols), _portrait_samples(last, cols)).get(x) != x
            or not receipts.same_skill_art(receipts.skill_icon(first, x, 1.), receipts.skill_icon(last, x, 1.))):
        return False
    for frame in pair:
        if (not receipts.ego_badge(frame, x, 1.) or classify_column_sins_bgr(frame, x, 1.)[2]
                or _read_wave_turn(frame, 1.) != marker
                or _classify_ribbon_at_cx_bgr(frame, ribbon_cx_1440=ribbon, col_x_1440=x, scale=1.,
                                               strict=True, expected_row=0) != "favorable"):
            return False
    return True


def _recheck_heal(ref: np.ndarray, x: float, marker: tuple[str, str], check: Callable[[], None]) -> str:
    """F15 WAVE 2/3 T8–11 lost four verified Liquid Sacs before Enter. No input in this check."""

    if (not isinstance(ref, np.ndarray) or ref.shape != (1440, 2560, 3)
            or not any(abs(x - _LATTICE_CENTER_1440 - i * _LATTICE_PITCH_1440) <= 1 for i in range(-3, 4))
            or not marker or not marker[0] or _wave_fraction(marker[0]) != marker[0]
            or not re.fullmatch(r"[1-9][0-9]{0,2}", marker[1])
            or _fielded_bar(ref) != (7, 7) or not receipts.ego_badge(ref, x, 1.)
            or _read_wave_turn(ref, 1.) != marker):
        return "unverified_load"
    # Compare against the confirmed card, never the pre-wheel assignment.
    cols = [dict(cx=x, is_portrait=True)]
    face = _portrait_samples(ref, cols)
    icon = receipts.skill_icon(ref, x, 1.)
    previous = ref
    gear = None
    for delay in (.25, .15):
        check()
        time.sleep(delay)
        frame = _safe_color_screenshot(retries=1)
        if (frame is None or frame.shape != ref.shape or np.shares_memory(frame, previous)
                or np.shares_memory(frame, ref)):
            return "stale"
        current = _loaded_chain_gear(frame)
        if not current or (gear and gear != current):
            return "chain"
        if (_read_wave_turn(frame, 1.) != marker
                or _portrait_moves(face, _portrait_samples(frame, cols)).get(x) != x):
            return "changed"
        new_icon = receipts.skill_icon(frame, x, 1.)
        if not receipts.ego_badge(frame, x, 1.) or not receipts.same_skill_art(icon, new_icon):
            return "badge"
        previous, gear = frame, current
    check()
    return "ready"


def _submit_battle_turn(
    scale: float,
    *,
    same_turn_streak: int = 0,
    preserve_manual_chain: bool = False,
    rescue_turn: tuple[str, str] | None = None,
    on_pending: Callable[[np.ndarray], None] | None = None,
    turn_log: dict[str, Any] | None = None,
    heal_reference: tuple[np.ndarray, Callable[[], None]] | None = None,
) -> bool:
    """One keyboard submit per assignment. Confirm the transition separately.

    A persistent dim board needs a new assignment, never a second Enter.
    A still interactive board can receive one verified gear fallback.
    """
    if preserve_manual_chain:
        support_x = (turn_log or {}).get("support_x")
        if support_x is not None:
            ready = _support_ready(scale, support_x, rescue_turn, turn_log)
            if (not ready and heal_reference is not None and scale == 1. and not same_turn_streak
                    and rescue_turn and turn_log.get("support_block") in {"chain", "missing_marker"}
                    and not turn_log.get("submit_key_attempted")):
                ref, check = heal_reference
                reason = _recheck_heal(ref, support_x, rescue_turn, check)
                turn_log["heal_recheck"] = reason
                ready = reason == "ready"
            turn_log["support_badge"] = ready
        else:
            ready = _manual_chain_ready(scale)
        if not ready:
            if turn_log is not None:
                turn_log["submit_key_attempted"] = False
            return False
    if turn_log is not None:
        turn_log["submit_key_attempted"] = True
    auto.input_handler.key_press("return")
    time.sleep(1.2)
    first = _safe_color_screenshot(retries=1)
    state = _submission_state(first, scale)
    if state == "unverified":
        return False
    if state == "departed":
        time.sleep(1.8)
        return True

    # Never overwrite new E.G.O / defense choices while the previous
    # activation is fading. A second Enter used to reach a new turn here.
    if state == "select":
        if rescue_turn is not None:
            _retry_rescue_gear(first, scale, rescue_turn)
        else:
            rebuild = same_turn_streak >= 2
            _click_winrate_and_start(scale, use_damage=rebuild, click_winrate=rebuild)
    time.sleep(1.8)
    last_check = _safe_color_screenshot(retries=1)
    final = _submission_state(last_check, scale, verify_only=True)
    if final == "pending" and (same_turn_streak >= 3 or _inactive_full_bar(last_check, scale)):
        time.sleep(.6)
        last_check = _safe_color_screenshot(retries=2)
        final = _submission_state(last_check, scale, verify_only=True)
    if final == "pending" and on_pending is not None and last_check is not None:
        on_pending(last_check)
    return final == "departed"


def _log_unfinished_chain(summary, turn, streak, game_turn):
    # Keep one consecutive-failure budget even when a readiness check
    # prevented input. A missing receipt only applies to an attempted key.
    prefix = f"[ExtremeBattle F{summary.floor} T{turn}]"
    if summary.turn_logs[-1].get("submit_key_attempted") is False:
        log.info(f"{prefix} 连线未就绪，未发回车 (chain_blocked_streak={streak}, game_turn={game_turn or '?'})")
    else:
        log.warning(f"{prefix} 回合提交后未确认离开选牌界面 "
                    f"(submit_failed_streak={streak}, game_turn={game_turn or '?'})")


def _record_pending_assignment(
    advisor: Any, floor: int, row: dict[str, Any], before: np.ndarray, after: np.ndarray,
    *, clash: bool = False,
) -> None:
    """Keep existing frames for diagnosis. The E.G.O list only describes attempted changes."""
    from PIL import Image

    stages = ("clash_loaded", "clash_recheck") if clash else ("assigned", "pending")
    for stage, image in zip(stages, (before, after), strict=True):
        try:
            advisor.record_stage(
                f"battle_{stage}_f{floor}",
                dict(selection=row["turn"], wave=row["wave"], game_turn=row["game_turn"], ego_slots=row["ego_equipped"]),
                screenshot=Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)),
            )
        except (OSError, ValueError, TypeError, cv2.error) as exc:
            log.debug(f"选牌记录未保存: {exc}")


def _handle_mid_battle_event_if_present() -> bool:
    """处理集中极难战斗中途弹出的异想体事件/检定与选择选项，防止 165s 卡死超时。"""
    find_fn = getattr(auto, "find_element", None)
    click_fn = getattr(auto, "click_element", None)
    if not callable(find_fn) or not callable(click_fn):
        return False
    sleep_fn = getattr(auto, "sleep", time.sleep)
    from tasks.event import event_handling

    if find_fn("event/perform_the_check_feature_assets.png"):
        event_handling.decision_event_handling()
        for btn in ("event/commence_assets.png", "event/proceed_assets.png", "event/continue_assets.png"):
            if click_fn(btn):
                break
        sleep_fn(0.5)
        return True
    if find_fn("event/choices_assets.png") or find_fn("event/select_first_option_assets.png"):
        if not event_handling.click_option_avoiding_unknown():
            (
                click_fn("event/select_first_option_assets.png")
                or click_fn("event/continue_assets.png")
                or click_fn("event/proceed_assets.png")
                or click_fn("event/commence_assets.png")
            )
        sleep_fn(0.6)
        return True
    for btn in (
        "event/commence_battle_assets.png",
        "event/commence_assets.png",
        "event/proceed_assets.png",
        "event/continue_assets.png",
    ):
        if click_fn(btn):
            sleep_fn(0.5)
            return True
    if find_fn("event/skip_assets.png") and find_fn("battle/in_mirror_assets.png"):
        click_fn("event/skip_assets.png", times=3)
        sleep_fn(0.4)
        return True
    return False


def run_extreme_battle(
    floor: int,
    *,
    advisor: Any = None,
    config: ExtremeBattleConfig | None = None,
    on_turn_progress: Callable[[int, str, str], None] | None = None,
    turn_budget: BattleTimeBudget | None = None,
) -> ExtremeBattleSummary:
    """接管 11–15 层极难战斗：P 键基线 -> S3 保护 -> 劣势 E.G.O 覆写 -> 回合推进。"""
    cfg_obj = config or ExtremeBattleConfig()
    scale = _scale()
    summary = ExtremeBattleSummary(floor=max(1, int(floor or 11)))
    morositas_attempted = getattr(advisor, "skip_morositas_floor", None) == summary.floor
    consec_hopeless_turns = 0
    prev_turn_all_unmitigated = False
    last_game_turn_sig: tuple[str, str] | None = None
    # The cycle runner and standard fallback use epoch seconds. Preserve the
    # standalone controller's monotonic clock when there is no shared budget.
    evidence_clock = time.time if turn_budget is not None else time.monotonic
    observed_turns = turn_budget if turn_budget is not None else BattleTimeBudget(evidence_clock())
    observer = BattleObservations(observed_turns.clash_observations, _portrait_moves) if (
        summary.floor >= 11 and isinstance(observed_turns, BattleTimeBudget)) else None

    def check_deadline() -> None:
        if turn_budget is not None:
            turn_budget.check(turn_budget.started, BATTLE_HARD_LIMIT_SEC, evidence_clock())

    def notify_progress(ordinal: int, action: str, screen: np.ndarray) -> None:
        turn_cb = on_turn_progress or getattr(advisor, "on_turn_progress", None)
        if turn_cb is not None:
            try:
                from module.expert.progress_watchdog import compute_frame_signature

                turn_cb(ordinal, action, compute_frame_signature(screen))
            except Exception as exc:
                log.debug(f"[ExtremeBattle] on_turn_progress error: {exc}")

    same_game_turn_streak = 0
    submit_failed_streak = 0
    pending_recorded = False
    clash_recorded = False
    wheel_hold: str | None = None
    cover_samples: set[tuple] = set()
    cover_checks: set[tuple] = set()
    ended_cleanly = False
    retry_sent = False
    retry_confirmed = False
    awaiting_retry_board = False
    last_frame: np.ndarray | None = None

    engine = None
    if bool(getattr(cfg, "experimental_rust_expert", False)):
        try:
            from module.expert import ExpertEngine

            engine = ExpertEngine()
        except Exception:
            engine = None

    tactical_params = {}
    if advisor is not None and hasattr(advisor, "get_tactical_params"):
        try:
            tactical_params = dict(advisor.get_tactical_params() or {})
        except Exception:
            tactical_params = {}
    eff_heal_hp = int(tactical_params.get("proactive_heal_hp_threshold", cfg_obj.proactive_heal_hp))
    eff_sp_thresh = int(tactical_params.get("proactive_sp_threshold", cfg_obj.proactive_sp_threshold))
    enable_toggle = bool(tactical_params.get("resonance_toggle_enabled", cfg_obj.enable_resonance_toggle)) and cfg_obj.enable_resonance_toggle
    archetype = str(getattr(advisor, "archetype", "bleed") or "bleed")
    noir = archetype == "charge" and getattr(advisor, "secondary_archetype", None) == "tremor"
    req_tier = str(getattr(cfg_obj, "combat_tier", "auto") or "auto").lower()
    if req_tier in {"guard", "extreme"}:
        tier = req_tier
    else:
        tier = "guard" if summary.floor <= 4 else "extreme"
    normal_heal_hp = min(eff_heal_hp, 70)
    eff_heal_hp = normal_heal_hp
    use_focused_redirect = (
        bool(cfg_obj.enable_focused_redirect)
        if cfg_obj.enable_focused_redirect is not None
        else (tier == "extreme" and summary.floor >= 5)
    )
    last_proactive_turn = -99
    last_heal_portrait_x: float | None = None
    from module.expert.endgame import ClashMemory, HealWheels, front_health, repeat_threat, retry_progress, wave_care

    clash_memory = ClashMemory()
    heal_wheels = HealWheels() if noir and summary.floor == 15 and tier == "extreme" else None
    previous_faces: dict[float, np.ndarray] = {}
    liquid_sac_face: dict[float, np.ndarray] = {}
    lantern_face: dict[float, np.ndarray] = {}
    deferred_healer: dict[float, np.ndarray] = {}
    blocked_heal_turn = None

    def _slot_key(px_val: float) -> int:
        return int(round(px_val / 50.0))

    no_heal_slot_keys: set[int] = set()
    no_sp_slot_keys: set[int] = set()
    no_clash_ego_slot_keys: set[int] = set()
    unopenable_slot_fails: dict[int, int] = {}
    last_valid_col_hp: dict[int, int] = {}
    low_hp_confirm_streak: dict[int, int] = {}
    last_streak_turn: dict[int, int] = {}
    pack_label = str(getattr(advisor, "current_pack_name", "") or "")
    rose = _RoseSign(railway=any(tok in pack_label.lower() for tok in ("号线", "轨道", "railway", "玫瑰", "rose")))
    aoe_portrait_cxs: list[float] = []
    normal_cooldown = 2 if summary.floor >= 8 else cfg_obj.proactive_heal_cooldown_turns

    from module.expert.screen_state import (
        detect_battle_detail_drawer_bgr,
        guided_winrate_target,
        trial_status_layout,
        trial_status_target,
    )

    for turn in range(1, cfg_obj.max_turns + 1):
        turn_t0 = time.monotonic()
        eff_heal_hp = normal_heal_hp
        guide_clicked = False
        aim_unresolved = False
        status_checks = 2
        # 等待选牌界面、胜利或失败（动画期 3/4 轮零 OCR 轮询）
        phase = "loading"
        miss_count = 0
        deadline = time.monotonic() + cfg_obj.turn_poll_timeout_sec
        while time.monotonic() < deadline:
            frame = _safe_color_screenshot(retries=2)
            if frame is not None:
                last_frame = frame
            # An unverified wheel invalidates the entire assignment. Do not
            # let controls behind it trigger a guide click, P, or Enter.
            if wheel_hold:
                check_deadline()
                if frame is None:
                    time.sleep(cfg_obj.turn_poll_interval_sec)
                    continue
                if _is_ego_wheel_open(frame)[0]:
                    if wheel_hold in ("unseen", "refused"):
                        # No close was attempted yet. Consume the one close budget.
                        wheel_hold = "unresolved"
                        _dismiss_ego_wheel_if_open(frame, scale, known_open=True)
                    time.sleep(cfg_obj.turn_poll_interval_sec)
                    continue
                if not _wheel_board_visible(frame, scale):
                    # A result may supersede a lost frame. Re-use the ordinary
                    # outcome checks (including the second defeat read) below.
                    if _detect_screen_phase(frame, scale) not in ("victory", "defeat"):
                        time.sleep(cfg_obj.turn_poll_interval_sec)
                        continue
                wheel_hold = None
            # A pending attack dragged over 胜率 can look like a mandatory guide.
            # Never send P/Enter through the lowered controls.
            if aim_unresolved and _lowered_controls(frame, scale):
                check_deadline()
                time.sleep(cfg_obj.turn_poll_interval_sec)
                continue
            if (summary.floor == 9 and not guide_clicked and not awaiting_retry_board
                    and lowered_six_targets(frame, scale)):
                check_deadline()
                guide_clicked = True
                linked = _resolve_lower_pointer(frame, None, scale, check_deadline) == "linked"
                check_deadline()
                if time.monotonic() >= deadline:
                    break
                if linked:
                    auto.input_handler.key_press("return")
                    log.info("[ExtremeBattle F9] 已核实低位目标的两次拼点预览和选牌栏复位，提交原连线")
                    time.sleep(1.8)
                else:
                    aim_unresolved = True
                continue
            target = None if awaiting_retry_board else guided_winrate_target(frame)
            if target is not None:
                check_deadline()
                if not guide_clicked:
                    time.sleep(0.2)
                    fresh = _safe_color_screenshot(retries=1)
                    confirmed = guided_winrate_target(fresh)
                    if (confirmed is not None
                            and max(abs(a - b) for a, b in zip(target, confirmed)) <= 16 * scale
                            and not detect_battle_detail_drawer_bgr(fresh)[0]):
                        check_deadline()
                        guide_clicked = True
                        resolution = _resolve_lower_pointer(fresh, confirmed, scale, check_deadline)
                        check_deadline()
                        if time.monotonic() >= deadline:
                            break
                        if resolution == "guide":
                            auto.mouse_click(*confirmed)
                            log.info(f"[ExtremeBattle F{summary.floor}] 已确认固定胜率引导，点击后重新识别")
                        elif resolution == "linked":
                            # Preserve the verified manual target. Only a fresh
                            # board or the actual battle outcome proves progress.
                            auto.input_handler.key_press("return")
                            log.info(f"[ExtremeBattle F{summary.floor}] 已核实绝对优势和选牌栏复位，提交原连线")
                            time.sleep(1.8)
                        else:
                            aim_unresolved = True
                            log.warning(f"[ExtremeBattle F{summary.floor}] 未核实连线目标，暂不提交")
                time.sleep(cfg_obj.turn_poll_interval_sec)
                continue
            if _detect_screen_phase is _ORIG_DETECT_SCREEN_PHASE:
                phase = _detect_screen_phase(frame, scale, check_victory_ocr=(miss_count % 4 == 0))
            else:
                phase = _detect_screen_phase(frame, scale)
            if phase == "defeat":
                # Never let one OCR match arm the outer dungeon settlement.
                # A DEFEAT banner can also precede a playable retry prompt.
                phase = "animating"
                check_deadline()
                time.sleep(.3)
                fresh = _safe_color_screenshot(retries=1)
                if fresh is None or _detect_screen_phase(fresh, scale) != "defeat" or awaiting_retry_board:
                    continue
                last_frame = fresh
                previous_losses = getattr(advisor, "last_floor_retries", []) if summary.floor == 15 else []
                retry_allowed = not previous_losses or retry_progress(
                    previous_losses, observed_turns.last_marker, getattr(advisor, "last_loss_boards", ()),
                    getattr(observed_turns, "clash_observations", ()),
                )
                if previous_losses and not retry_allowed:
                    log.info("十五层未核实新波次或连续两回合在场人数改善，或重试已达上限，不再申请重试")
                if turn_budget is not None and summary.floor >= 11 and not retry_sent and retry_allowed:
                    from tasks.base.back_init_menu import defeat_retry_controls

                    buttons = defeat_retry_controls(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if not buttons or defeat_retry_controls(cv2.cvtColor(fresh, cv2.COLOR_BGR2RGB)) != buttons:
                        continue
                    if hasattr(advisor, "record_stage"):
                        from PIL import Image

                        advisor.record_stage(f"defeat_retry_f{summary.floor}", {"turn": turn},
                                             screenshot=Image.fromarray(cv2.cvtColor(fresh, cv2.COLOR_BGR2RGB)))
                    check_deadline()
                    retry_sent = True
                    awaiting_retry_board = True
                    auto.mouse_click(*buttons[0])
                    time.sleep(.45)
                    confirm = _safe_color_screenshot(retries=1)
                    if confirm is not None and defeat_retry_controls(cv2.cvtColor(confirm, cv2.COLOR_BGR2RGB)) == buttons:
                        check_deadline()
                        auto.mouse_click(*buttons[1])
                        retry_confirmed = True
                        turn_budget.expect_retry()
                        # Confirm sits above a skill in the next fight. Park
                        # once so its tooltip cannot cover WAVE and TURN.
                        park = getattr(getattr(auto, "input_handler", None), "mouse_to_blank", None)
                        if callable(park):
                            park((round(340 * scale), round(110 * scale)))
                        log.info(f"[ExtremeBattle F{summary.floor}] 已申请重试，等待原时限内的新战局")
                        time.sleep(1.5)
                    continue
                phase = "defeat"
                break
            if phase == "victory":
                break
            if awaiting_retry_board:
                ready = phase == "select" and _detect_orange_gear_center(frame, scale) is not None
                if ready and _lowered_controls(frame, scale):
                    ready = retry_confirmed and _unlit_retry_board(frame, scale)
                    if ready:
                        check_deadline()
                        time.sleep(.25)
                        fresh = _safe_color_screenshot(retries=1)
                        ready = (fresh is not frame and _unlit_retry_board(fresh, scale)
                                 and _detect_screen_phase(fresh, scale, check_victory_ocr=False) == "select")
                        if ready:
                            frame = fresh
                if not ready:
                    phase = "animating"
                    check_deadline()
                    time.sleep(cfg_obj.turn_poll_interval_sec)
                    continue
                # The roster can be reordered on a retry. Old coordinates
                # must not suppress a different sinner's skills or healing.
                awaiting_retry_board = False
                clash_memory.move("", {})
                if heal_wheels:
                    heal_wheels.move("", {})
                blocked_heal_turn = None
                last_game_turn_sig = last_heal_portrait_x = None
                same_game_turn_streak = submit_failed_streak = consec_hopeless_turns = 0
                prev_turn_all_unmitigated = False
                last_proactive_turn = -99
                for cache in (previous_faces, liquid_sac_face, lantern_face, deferred_healer, no_heal_slot_keys, no_sp_slot_keys,
                              no_clash_ego_slot_keys, unopenable_slot_fails,
                              last_valid_col_hp, low_hp_confirm_streak, last_streak_turn, aoe_portrait_cxs):
                    cache.clear()
            check_deadline()
            if phase == "trial_status":
                # No Enter, P or skill toggles through a dimmed board. Keep
                # the same deadline and require a new board after one click.
                target = trial_status_target(frame) if status_checks else None
                status_checks = max(0, status_checks - 1)
                if target is not None:
                    time.sleep(0.2)
                    fresh = _safe_color_screenshot(retries=1)
                    confirmed = trial_status_target(fresh)
                    if (confirmed is not None
                            and max(abs(a - b) for a, b in zip(target, confirmed)) <= 12 * scale
                            and not detect_battle_detail_drawer_bgr(fresh)[0] and time.monotonic() < deadline):
                        check_deadline()
                        auto.mouse_click(*confirmed)
                        status_checks = 0
                        log.info(f"[ExtremeBattle F{summary.floor}] 两帧核实追加苦难状态窗，点击后重新识别")
                time.sleep(cfg_obj.turn_poll_interval_sec)
                continue
            if phase == "select":
                break
            # 残留 E.G.O 轮盘或详情抽屉遮挡时自动收起并立即恢复回合等待
            # （miss_count % 3 == 1 节流，常规回合轮询零额外开销）
            if miss_count % 3 == 1 and frame is not None:
                wheel_exit = _dismiss_ego_wheel_if_open(frame, scale)
                if wheel_exit is not False:
                    if wheel_exit is None:
                        wheel_hold = "unresolved"
                    else:
                        log.info(f"[ExtremeBattle F{summary.floor}] 已核实残留轮盘收起")
                    miss_count = 0
                    continue
                if _dismiss_battle_detail_drawer_if_present(frame, scale):
                    log.info(f"[ExtremeBattle F{summary.floor}] 详情抽屉已关闭，回合等待计时重置")
                    miss_count = 0
                    continue
            if miss_count % 2 == 0:
                take_fn = getattr(auto, "take_screenshot", None)
                if callable(take_fn):
                    take_fn()
                if _handle_mid_battle_event_if_present():
                    log.info(f"[ExtremeBattle F{summary.floor}] 检测到战中异想体事件/选项，已推进并重置回合等待计时")
                    deadline = time.monotonic() + cfg_obj.turn_poll_timeout_sec
                    miss_count = 0
                    continue
                if (
                    auto.find_element("mirror/road_in_mir/legend_assets.png")
                    or auto.find_element("mirror/road_in_mir/select_encounter_reward_card_assets.png")
                    or auto.find_element("battle/battle_finish_confirm_assets.png")
                    or auto.find_element("mirror/shop/shop_coins_assets.png")
                    or (
                        auto.find_element("event/skip_assets.png")
                        and not auto.find_element("battle/in_mirror_assets.png")
                    )
                    or auto.find_element("mirror/theme_pack/feature_theme_pack_assets.png")
                    or auto.find_element("mirror/infinity_mirror_assets.png")
                    or auto.find_element("mirror/claim_reward/battle_statistics_assets.png")
                    or auto.find_element("mirror/claim_reward/claim_rewards_assets.png")
                    or auto.find_element("mirror/claim_reward/complete_mirror_100%_assets.png")
                ):
                    phase = "victory"
                    break
            miss_count += 1
            if turn > 1 and miss_count >= 8 and miss_count % 2 == 0 and auto.find_element("battle/in_mirror_assets.png") is False:
                # 若战斗 UI 已完全退出到结算或大地图
                if auto.find_element("mirror/road_in_mir/enter_assets.png"):
                    phase = "victory"
                    break
            time.sleep(cfg_obj.turn_poll_interval_sec)

        if phase == "victory":
            summary.outcome = "victory"
            ended_cleanly = True
            break
        if phase == "defeat":
            observed_turns.defeat_confirmed = True
            summary.outcome = "defeat"
            from tasks.battle import battle as _battle_mod

            _battle_mod.fail_times = int(getattr(_battle_mod, "fail_times", 0)) + 1
            log.warning(f"第 {summary.floor} 层极难战斗检测到 DEFEAT（不放弃镜牢，交由外层重试判定）")
            ended_cleanly = True
            break
        if phase != "select":
            summary.outcome = "timeout"
            ended_cleanly = True
            break

        summary.turns = turn
        controller = getattr(advisor, "loss_controller", None)
        if controller is not None and turn_budget is not None and summary.floor >= 11:
            from module.expert.last_stand import deaths

            if deaths(frame) and count_fielded_portraits(frame) == 1:
                check_deadline()
                hopeless_settle(summary.floor, controller)
                # A failed verification must not submit from a stale selection.
                check_deadline()
                frame = _safe_color_screenshot(retries=1)
                if frame is None or _detect_screen_phase(frame, scale) != "select":
                    continue
        eff_pre_streak = max(same_game_turn_streak, submit_failed_streak)
        preserved = getattr(advisor, "resume_assigned_turn", None)
        if preserved and summary.floor == 15:
            advisor.resume_assigned_turn = None
            if (turn == 1 and not _lowered_controls(frame, scale) and _read_wave_turn(frame, scale) == preserved
                    and count_fielded_portraits(frame) and _manual_chain_ready(scale)):
                check_deadline()
                auto.input_handler.key_press("return")
                log.info("核实原回合已完成目标指派，直接提交一次，不重排胜率")
                time.sleep(1.8)
                continue
        selection = frame
        rebuilding_rejected = submit_failed_streak > 0
        assigned = False
        if eff_pre_streak == 0:
            auto.input_handler.key_press("p")
            time.sleep(0.8)
        else:
            assigned = _click_winrate_and_start(scale, use_damage=(eff_pre_streak >= 2), press_start=False)
        frame = _safe_color_screenshot(retries=3)
        if frame is None:
            check_deadline()
            # A lost assignment frame gives no evidence that input is safe.
            submit_failed_streak += 1
            if submit_failed_streak >= 4:
                summary.outcome = "stalled"
                ended_cleanly = True
                break
            continue

        if trial_status_layout(frame):
            continue
        assigned_frame = frame
        wave_str, game_turn_str = _read_wave_turn(frame, scale)
        # Playback may start between selection detection and the post-P
        # capture. Do not manufacture slots from attack artwork or queue
        # another Enter when both the HUD and the action bar disappeared.
        if (turn_budget is not None and not wave_str and not game_turn_str
                and _fielded_bar(frame) is None and not _selection_buttons(frame, scale)):
            check_deadline()
            log.info(f"[ExtremeBattle F{summary.floor}] 指派后未见回合、行动栏或选牌按钮，跳过提交")
            continue
        reported_advance = False
        visible = None
        if game_turn_str:
            before = observed_turns.advances
            visible = count_fielded_portraits(frame) if turn_budget is not None else None
            observed_turns.observe(wave_str, game_turn_str, evidence_clock(), visible=visible)
            if getattr(observed_turns, "after_battle_event", None):
                check_deadline()
            if observed_turns.advances > before:
                submit_failed_streak = 0
                # The previous turn already advanced, even if the next input
                # gets obstructed. Do not require a second successful submit.
                if turn_budget is not None:
                    notify_progress(turn, f"observed wave={wave_str} game_turn={game_turn_str}", frame)
                    reported_advance = True
            turn_sig = (wave_str, game_turn_str)
            if turn_sig == last_game_turn_sig:
                same_game_turn_streak += 1
            else:
                same_game_turn_streak = 0
                last_game_turn_sig = turn_sig
            if same_game_turn_streak >= 4:
                log.warning(
                    f"[ExtremeBattle F{summary.floor} T{turn}] 连续 {same_game_turn_streak} 轮停滞在 "
                    f"wave={wave_str or '?'} game_turn={game_turn_str}，判定回合卡死并交回外层常规破局"
                )
                summary.outcome = "stalled"
                ended_cleanly = True
                break
        rose_gimmick_active, rose_opening = rose.observe(frame, wave_str) if tier == "extreme" else (False, False)
        if rose_opening:
            aoe_portrait_cxs.clear()
            log.info(f"[ExtremeBattle F{summary.floor} T{turn}] 识别到玫瑰告示牌，启用本波清花 (wave={wave_str or '?'})")
        eff_proactive_cooldown = 1 if rose_gimmick_active else normal_cooldown
        debug_path: Path | None = None
        if cfg_obj.debug_dir:
            debug_path = Path(cfg_obj.debug_dir)
            debug_path.mkdir(parents=True, exist_ok=True)
            _save_debug_jpeg(frame, debug_path / f"turn_{turn:02d}_p.jpg")

        def _col_hp_key(col_dict: dict[str, Any]) -> int:
            if "owner_portrait_cx" in col_dict:
                return int(round(float(col_dict["owner_portrait_cx"]) / 50.0))
            if "cx" in col_dict:
                return int(round(float(col_dict["cx"]) / 50.0))
            return int(col_dict.get("col_idx", 0))

        had_vitals = bool(last_valid_col_hp)

        def _filter_col_hp(col_dict: dict[str, Any], raw_hp: int | None, num_cols: int, num_bad: int) -> int | None:
            if raw_hp is None:
                return None
            k = _col_hp_key(col_dict)
            prev_hp = last_valid_col_hp.get(k)
            # An unreadable or new portrait cannot inherit a previous HP
            # value. Still recheck the low range supported by the paired read.
            untracked = had_vitals and prev_hp is None and num_cols == 7 and 15 <= raw_hp <= 25
            is_suspicious = raw_hp <= 25 and (num_cols >= 9 or (num_bad == 0 and (untracked or (prev_hp or 0) >= 100)))
            if is_suspicious:
                if last_streak_turn.get(k) != turn:
                    last_streak_turn[k] = turn
                    low_hp_confirm_streak[k] = low_hp_confirm_streak.get(k, 0) + 1
                streak = low_hp_confirm_streak[k]
                if streak < 2:
                    if (num_cols == 7 and not submit_failed_streak and (summary.floor == 15 or raw_hp >= 15)
                            and _confirm_hp_drop(frame, col_dict, raw_hp, scale, (wave_str, game_turn_str))):
                        low_hp_confirm_streak[k] = 0
                        last_valid_col_hp[k] = raw_hp
                        log.info(f"[ExtremeBattle F{summary.floor} T{turn}] 同回合二次核实残血 cx={col_dict['cx']} HP={raw_hp}")
                        return raw_hp
                    log.info(
                        f"[ExtremeBattle F{summary.floor} T{turn}] 疑似多槽/单帧低血离群值"
                        f"(cx={col_dict.get('cx')}, hp={raw_hp}, prev={prev_hp}, cols={num_cols})，"
                        f"暂跳过主动治疗等待下回合复核"
                    )
                    return None
                last_valid_col_hp[k] = raw_hp
                return raw_hp
            low_hp_confirm_streak[k] = 0
            last_valid_col_hp[k] = raw_hp
            return raw_hp

        # A confirmed rebuild uses only the current clash and health readings.
        # Never reuse the old board to infer progress or plan a new turn.
        prior = summary.turn_logs[-1] if summary.turn_logs else {}
        retry_assignment = bool(rebuilding_rejected and miss_count == 0 and not guide_clicked
                                and prior.get("turn") == turn - 1
                                and _same_rejected_selection(prior, selection, frame, scale, wave_str, game_turn_str))

        reserved: set[float] = set()

        def _active_columns_info(
            img: np.ndarray, *, scan_vitals: bool = True
        ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int | None, int]:
            nonlocal previous_faces, last_heal_portrait_x
            cols = detect_battle_columns_bgr(img, scale)
            known = observed_turns.last_marker
            check_lower = (
                noir and summary.floor == 15 and tier == "extreme" and scale == 1. and not guide_clicked
                and not retry_assignment and not rebuilding_rejected and not same_game_turn_streak
                and not rose_gimmick_active and visible == len(cols) == 7
                and all(c.get("is_portrait") and not c.get("bar_adjusted") for c in cols)
                and known and (wave_str, game_turn_str) == (f"{known[0]}/{known[1]}", str(known[2]))
            )
            if not cols:
                # 兜底：若无法定位蓝 SP 圈，退回 7 个固定槽位布局
                h_i, w_i = img.shape[:2]
                for idx_fb, slot_x in enumerate(_SLOT_X_1440):
                    px1 = max(0, min(w_i - 1, int(round((slot_x - 45) * scale))))
                    px2 = max(px1 + 1, min(w_i, int(round((slot_x + 45) * scale))))
                    py1 = max(0, min(h_i - 1, int(round(1245 * scale))))
                    py2 = max(py1 + 1, min(h_i, int(round(1355 * scale))))
                    portrait = img[py1:py2, px1:px2]
                    if portrait.size == 0 or float(portrait.std()) < 22.0:
                        continue
                    cols.append(
                        {
                            "col_idx": idx_fb,
                            "cx": float(slot_x),
                            "ribbon_x": float(_RIBBON_X_1440[idx_fb]),
                            "hp_cx": float(_SLOT_HP_CX_1440[idx_fb]),
                            "sp_cx": float(_SLOT_SP_CX_1440[idx_fb]),
                            "is_portrait": True,
                            "owner_portrait_cx": float(slot_x),
                        }
                    )

            # Turn order changes even with seven survivors. Move every hint
            # from the same snapshot, before filtering a new low-HP reading.
            faces = _portrait_samples(img, cols)
            rouge_positions = (set() if retry_assignment
                               else _rouge_positions(getattr(advisor, "rouge_formation", None), faces))
            moved = _portrait_moves(previous_faces, faces)
            reserved.update(receipts.repeated_edits(
                prior, turn, wave_str, game_turn_str, moved,
                rejected=rebuilding_rejected and miss_count == 0 and not guide_clicked,
            ))
            clash_memory.move(wave_str, moved)
            if heal_wheels:
                heal_wheels.move(wave_str, moved)
            previous_faces = faces
            keys = {_slot_key(old): _slot_key(new) for old, new in moved.items()}
            last_heal_portrait_x = moved.get(last_heal_portrait_x)
            aoe_portrait_cxs[:] = [moved[x] for x in aoe_portrait_cxs if x in moved]
            for excluded in (no_heal_slot_keys, no_sp_slot_keys, no_clash_ego_slot_keys):
                kept = {keys[k] for k in excluded if k in keys}
                excluded.clear()
                excluded.update(kept)
            for history in (unopenable_slot_fails, last_valid_col_hp, low_hp_confirm_streak, last_streak_turn):
                retained = {keys[k]: value for k, value in history.items() if k in keys}
                history.clear()
                history.update(retained)

            bad_cols: list[dict[str, Any]] = []
            hopeless_count = 0
            slot_states: list[dict[str, Any]] = []
            turn_min_hp: int | None = None
            proactive_ready = (turn - last_proactive_turn) >= eff_proactive_cooldown
            batch_vitals: dict[int, tuple[int | None, int | None]] | None = None
            if scan_vitals and (read_column_vitals_bgr is _ORIG_READ_COLUMN_VITALS_BGR):
                batch_vitals = read_columns_vitals_batch_bgr(img, cols, scale)
            for col in cols:
                c_idx = int(col["col_idx"])
                col_x = float(col["cx"])
                verdict = _classify_ribbon_at_cx_bgr(
                    img,
                    ribbon_cx_1440=float(col["ribbon_x"]),
                    col_x_1440=col_x,
                    scale=scale,
                )
                if check_lower and verdict == "favorable" and _missed_lower_warning(img, col):
                    verdict = "绝对劣势"
                    col["lower_warning"] = True
                col["verdict"] = verdict
                if verdict in {"绝对劣势", "劣势"}:
                    bad_cols.append(col)
                    if verdict == "绝对劣势":
                        hopeless_count += 1
                if not scan_vitals:
                    hp, sp = (None, None)
                elif batch_vitals is not None:
                    hp, sp = batch_vitals.get(c_idx, (None, None))
                else:
                    hp, sp = read_column_vitals_bgr(img, col, scale)
                hp = _filter_col_hp(col, hp, len(cols), len(bad_cols))
                if hp is not None:
                    if turn_min_hp is None or hp < turn_min_hp:
                        turn_min_hp = hp
                    if summary.min_hp_seen is None or hp < summary.min_hp_seen:
                        summary.min_hp_seen = hp
                if retry_assignment:
                    slot_states.append({"slot_idx": c_idx, "hp": hp, "sp": sp})
                    continue
                bot_sin, top_sin, top_active = classify_column_sins_bgr(img, col_x, scale, engine=engine)
                s3_glow = slot_has_s3_glow(img, int(round(col_x)), scale)
                slot_states.append(
                    {
                        "slot_idx": c_idx,
                        "sinner_name": f"Col{c_idx}",
                        "active_row": 1 if top_active else 0,
                        "bot_sin": bot_sin,
                        "top_sin": top_sin,
                        "bot_is_s3": (not top_active) and s3_glow,
                        "top_is_s3": top_active and s3_glow,
                        "clash_outcome": _map_clash_label_for_rust(verdict),
                        "hp": hp,
                        "max_hp": None,
                        "sp": sp,
                        "can_defense": True,
                        "has_heal_ego": bool(col.get("is_portrait") and proactive_ready),
                        "has_sp_ego": bool(col.get("is_portrait") and proactive_ready),
                        "is_rouge_drain": bool(col.get("is_portrait") and col_x in rouge_positions),
                    }
                )
            return cols, bad_cols, slot_states, turn_min_hp, hopeless_count

        if tier == "guard":
            want_vitals = turn % 3 == 1
        else:
            want_vitals = (
                summary.floor >= 11
                or (turn == 1)
                or (turn % 2 == 1)
                or bool(low_hp_confirm_streak and any(v == 1 for v in low_hp_confirm_streak.values()))
                or (summary.min_hp_seen is not None and summary.min_hp_seen <= eff_heal_hp + 45)
            )
        cols, bad_cols, slot_states, turn_min_hp, hopeless_count = _active_columns_info(
            frame, scan_vitals=want_vitals
        )
        if not want_vitals and bad_cols:
            bad_owners = {float(c["owner_portrait_cx"]) for c in bad_cols}
            state_by_idx = {int(s["slot_idx"]): s for s in slot_states}
            for col in cols:
                if col.get("is_portrait") and float(col["owner_portrait_cx"]) in bad_owners:
                    hp, sp = read_column_vitals_bgr(frame, col, scale)
                    hp = _filter_col_hp(col, hp, len(cols), len(bad_cols))
                    c_idx = int(col["col_idx"])
                    if c_idx in state_by_idx:
                        state_by_idx[c_idx]["hp"] = hp
                        state_by_idx[c_idx]["sp"] = sp
                    if hp is not None:
                        if turn_min_hp is None or hp < turn_min_hp:
                            turn_min_hp = hp
                        if summary.min_hp_seen is None or hp < summary.min_hp_seen:
                            summary.min_hp_seen = hp

        if tier == "extreme" and not submit_failed_streak and wave_str and game_turn_str:
            for col, state in zip(cols, slot_states):
                if state["hp"] is None and _confirm_one_hp(frame, col, scale, (wave_str, game_turn_str)):
                    state["hp"] = turn_min_hp = summary.min_hp_seen = 1

        # Do not reapply manual edits after rebuilding the same rejected turn.
        if retry_assignment or (tier == "guard" and not bad_cols and (turn_min_hp is None or turn_min_hp > eff_heal_hp)):
            turn_elapsed = round(time.monotonic() - turn_t0, 2)
            summary.turn_logs.append(
                {
                    "turn": turn,
                    "tier": tier,
                    "wave": wave_str,
                    "game_turn": game_turn_str,
                    "cols": len(cols),
                    "min_hp": turn_min_hp,
                    "bad_cols": [float(c["cx"]) for c in bad_cols],
                    "retry_assignment": retry_assignment,
                    "ego_equipped": [],
                    "defense_fallbacks": [],
                    "toggled_slots": [],
                    "unmitigated_bad_clashes": [],
                    "elapsed_sec": turn_elapsed,
                }
            )
            log.info(
                f"[ExtremeBattle F{summary.floor} T{turn}] cols={len(cols)} min_hp={turn_min_hp} "
                f"bad={len(bad_cols)} ego=0 def=0 dt={turn_elapsed:.1f}s tier={tier} retry={int(retry_assignment)} "
                f"(wave={wave_str or '?'} game_turn={game_turn_str or '?'})"
            )
            eff_streak = max(same_game_turn_streak, submit_failed_streak, int(retry_assignment))
            check_deadline()
            if retry_assignment and (not assigned or not _manual_chain_ready(scale)):
                submitted_fast = False
                summary.turn_logs[-1]["submit_key_attempted"] = False
            else:
                # Even a rebuilt chain belongs to its original HUD. A new
                # selection may already have appeared after the first Enter.
                submitted_fast = _submit_battle_turn(
                    scale, same_turn_streak=eff_streak, rescue_turn=(wave_str, game_turn_str),
                    turn_log=summary.turn_logs[-1],
                )
            if retry_assignment:
                rebuilt = summary.turn_logs[-1]
                rebuilt["submit_departed"] = rebuilt.get("submit_key_attempted") is True and submitted_fast is True
                if observer is not None:
                    observer.reassigned(observed_turns.restarts, rebuilt, submitted_fast)
            if submitted_fast is False:
                submit_failed_streak += 1
                _log_unfinished_chain(summary, turn, submit_failed_streak, game_turn_str)
                if submit_failed_streak >= 4:
                    log.warning(
                        f"[ExtremeBattle F{summary.floor} T{turn}] 连续 {submit_failed_streak} 次未能确认离开选牌界面，判定回合卡死"
                    )
                    summary.outcome = "stalled"
                    ended_cleanly = True
                    break
            else:
                submit_failed_streak = 0
            prev_turn_all_unmitigated = False
            continue

        if (
            tier == "extreme"
            and not morositas_attempted
            and summary.floor >= cfg_obj.morositas_min_floor
            and turn == 1
            and len(bad_cols) >= cfg_obj.morositas_min_hopeless
        ):
            morositas_attempted = True
            requested = _try_activate_morositas(scale)
            check_deadline()
            if requested is None:
                continue
            if requested:
                summary.morositas_used = True
                auto.input_handler.key_press("p")
                time.sleep(0.85)
                frame2 = _safe_color_screenshot(retries=2)
                if frame2 is not None:
                    frame = frame2
                    cols, bad_cols, slot_states, turn_min_hp, hopeless_count = _active_columns_info(
                        frame, scan_vitals=True
                    )

        active_portraits = sum(1 for c in cols if c.get("is_portrait"))
        # A correction to the action count must never supply new evidence
        # for an early settlement, including on the following turn.
        adjusted_bar = any(c.get("bar_adjusted") for c in cols)
        consec_hopeless_turns = (consec_hopeless_turns + 1) if (
            not adjusted_bar and cols and len(bad_cols) == len(cols)
        ) else 0
        hopeless_reason = _evaluate_hopeless_battle_state(
            total_cols=len(cols),
            active_portraits=active_portraits,
            bad_count=len(bad_cols),
            hopeless_count=hopeless_count,
            consec_hopeless_turns=consec_hopeless_turns,
            prev_turn_all_unmitigated=prev_turn_all_unmitigated,
        )
        # On the final floor, one obstructed board can look like a collapse.
        # Keep playing to a real result under the existing battle deadlines.
        # Several poor actions from one survivor aren't independent evidence
        # of a lost fight. Keep the real result and existing timeout guards.
        allow_prediction = summary.floor != 15 and not adjusted_bar and not any(c.get("solo_chain") for c in cols)
        if hopeless_reason is not None and allow_prediction:
            log.warning(
                f"[ExtremeBattle F{summary.floor} T{turn}] 判定毫无胜率({hopeless_reason})，"
                "禁止使用E.G.O垂死挣扎，直接放弃并结算"
            )
            summary.outcome = "hopeless_abort"
            ended_cleanly = True
            summary.turn_logs.append(
                {
                    "turn": turn,
                    "tier": tier,
                    "wave": wave_str,
                    "game_turn": game_turn_str,
                    "cols": len(cols),
                    "min_hp": turn_min_hp,
                    "bad_cols": [float(c["cx"]) for c in bad_cols],
                    "ego_equipped": [],
                    "defense_fallbacks": [],
                    "toggled_slots": [],
                    "unmitigated_bad_clashes": [],
                    "hopeless_abort": True,
                    "hopeless_reason": hopeless_reason,
                    "elapsed_sec": round(time.monotonic() - turn_t0, 2),
                }
            )
            _give_up_hopeless_battle(scale)
            break

        ego_equipped: list[float] = []
        toggled_slots: list[float] = []
        tried_rows: set[int] = set()
        defense_fallbacks: list[float] = []
        proactive_used = False
        unmitigated_bad_clashes: list[float] = []
        col_lookup = {int(c["col_idx"]): c for c in cols}

        inactive = {float(c["owner_portrait_cx"]) for c in cols if c.get("is_portrait")
                    and receipts.staggered(frame, float(c["owner_portrait_cx"]), scale, _default_ocr_text)}
        staggered_count = len(inactive)
        staggered_hp = []
        recovered_hp = 0
        if staggered_count and summary.floor >= 11:
            for c, state in zip(cols, slot_states):
                if not c.get("is_portrait") or c["owner_portrait_cx"] not in inactive:
                    continue
                if (state.get("hp") is None and tier == "extreme" and scale == 1. and len(cols) == 7
                        and not adjusted_bar and not submit_failed_streak and wave_str and game_turn_str
                        and _fielded_bar(frame) == (7, 7) and (hp := _stagger_health(frame, c)) is not None):
                    state["hp"] = hp
                    recovered_hp += 1
                    turn_min_hp = min(turn_min_hp or hp, hp)
                    summary.min_hp_seen = min(summary.min_hp_seen or hp, hp)
                staggered_hp.append(state.get("hp"))
        inactive.update(reserved)
        inactive.update(float(c["owner_portrait_cx"]) for c in cols
                        if c.get("is_portrait") and receipts.ego_badge(frame, float(c["cx"]), scale))
        if tier == "extreme":
            eff_heal_hp = receipts.rescue_threshold(
                summary.floor, normal_heal_hp,
                [s.get("hp") for c, s in zip(cols, slot_states) if c.get("is_portrait")], len(bad_cols),
                noir=noir, staggered=staggered_count,
            )
            eff_heal_hp, critical = wave_care(
                summary.floor, wave_str, game_turn_str,
                [s.get("hp") for c, s in zip(cols, slot_states) if c.get("is_portrait")],
                eff_heal_hp, len(bad_cols),
            )
            if turn > last_proactive_turn and (critical or (
                    noir and eff_heal_hp > normal_heal_hp and turn_min_hp is not None and 0 < turn_min_hp <= 40)):
                # On the next turn only, let an emergency heal preempt the normal cooldown.
                eff_proactive_cooldown = 1
                for c, s in zip(cols, slot_states):
                    if c.get("is_portrait") and c["owner_portrait_cx"] not in inactive:
                        s["has_heal_ego"] = True
        for c, s in zip(cols, slot_states):
            if c["owner_portrait_cx"] in inactive:
                s.update(has_heal_ego=False, has_sp_ego=False, can_defense=False)

        observation = None
        if observer is not None:
            marker = observed_turns.last_marker
            if marker and (wave_str, game_turn_str) != (f"{marker[0]}/{marker[1]}", str(marker[2])):
                marker = None
            observation = observer.start(marker, observed_turns.restarts, cols, slot_states, previous_faces)
            if recovered := [c["col_idx"]+1 for c in cols if c.get("lower_warning")]:
                observation["lower_warnings"] = recovered
            if staggered_hp:
                observation.update(staggered_hp=staggered_hp, staggered_recovered=recovered_hp)
            if summary.floor == 15:
                observation.update(min_hp=turn_min_hp, heal_threshold=eff_heal_hp,
                                   fielded=sum(bool(c.get("is_portrait")) for c in cols))
                if marker and not adjusted_bar and (hp_bar := front_health(cols, slot_states, visible)):
                    observation["front_hp"] = hp_bar
                    if (noir and tier == "extreme" and not rebuilding_rejected and not rose_gimmick_active
                            and not guide_clicked and turn - last_proactive_turn >= eff_proactive_cooldown
                            and any(s.get("has_heal_ego") for s in slot_states)):
                        earlier = repeat_threat(observer.matched_front, observation, cols, inactive, eff_heal_hp)
                        if earlier is not None:
                            eff_heal_hp = earlier
                            observation.update(heal_threshold=earlier, repeat_care=True)

        if (summary.floor == 15 and observation and observation.get("marker") and not adjusted_bar
                and scale == 1. and turn_budget is not None and not rebuilding_rejected
                and isinstance(frame, np.ndarray) and wave_str == "2/2"):
            key = (observed_turns.restarts, wave_str, game_turn_str)
            if key not in cover_checks and bad_cols and not rose_gimmick_active:
                cover_checks.add(key)
                if (len(cover_samples) < 2 and getattr(cfg, "experimental_record_keyframes", False)
                        and callable(getattr(advisor, "record_stage", None))):
                    from PIL import Image

                    cover_samples.add(key)
                    try:
                        advisor.record_stage("final_wave_assignment", dict(wave=wave_str, turn=game_turn_str,
                                             fielded=active_portraits, bad=len(bad_cols)),
                                             screenshot=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    except OSError as exc:
                        log.warning(f"末波预览未能保存，继续当前战斗 {exc}")
                if (len(bad_cols) >= 2 and turn_min_hp is not None and 0 < turn_min_hp <= 145
                        and callable(getattr(controller, "check", None))):
                    def guard_preview() -> None:
                        check_deadline()
                        controller.check()

                    guard_preview()
                    status, donor, fresh = _probe_cover(frame, cols, slot_states, inactive,
                                                        (wave_str, game_turn_str), guard_preview)
                    observation["cover"] = status
                    if fresh is None:
                        continue
                    if fresh is not frame:
                        frame = fresh
                        cols, bad_cols, slot_states, turn_min_hp, hopeless_count = _active_columns_info(
                            frame, scan_vitals=True)
                        if ([(c["col_idx"], c["cx"], c["owner_portrait_cx"]) for c in cols]
                                != [(i, c["cx"], c["owner_portrait_cx"]) for i, c in col_lookup.items()]):
                            continue
                        col_lookup = {c["col_idx"]: c for c in cols}
                        if donor is not None:
                            inactive.add(donor)
                        for c, s in zip(cols, slot_states):
                            if c["owner_portrait_cx"] in inactive:
                                s.update(has_heal_ego=False, has_sp_ego=False, can_defense=False)

        aligned_upper = None
        if (noir and summary.floor == 15 and tier == "extreme" and scale == 1. and not adjusted_bar
                and not rose_gimmick_active and not rebuilding_rejected and not guide_clicked
                and not same_game_turn_streak and observation and observation.get("marker")
                and visible == len(cols) == 7 and all(c.get("is_portrait") for c in cols)):
            aligned_upper = frame, observation

        def switch_row(col: dict, target_row: int) -> bool:
            if not aligned_upper:
                return _try_verified_toggle(col, target_row, scale)
            prior_checks = len(observation.get("upper_switches", ()))
            switched = _try_verified_toggle(col, target_row, scale, aligned_upper)
            checks = observation.get("upper_switches", ())
            if not switched and len(checks) > prior_checks:
                # A rejected click, lost screen or unverified restoration
                # cannot authorize another wheel or defense on this slot.
                if checks[-1]["state"] != "unverified" and not checks[-1].get("original_confirmed"):
                    inactive.add(col["owner_portrait_cx"])
            return switched

        heal_reference = None

        def _try_proactive_ego(start_portrait_x: float, keywords: tuple[str, ...], counter_attr: str) -> None:
            nonlocal heal_reference, blocked_heal_turn, wheel_hold
            nonlocal last_proactive_turn, last_heal_portrait_x, proactive_used
            # Extra action columns have neither a separate wheel nor independent HP.
            hp_by_owner = {
                float(c["owner_portrait_cx"]): state.get("hp")
                for c, state in zip(cols, slot_states) if c.get("is_portrait")
            }
            # The Rose Sign can hide a portrait. Retain its wider group
            # search without assigning the missing portrait anyone else's HP.
            if rose_gimmick_active:
                for c in cols:
                    x = float(c["cx"])
                    if (c["owner_portrait_cx"] not in defense_fallbacks
                            and not c.get("solo_chain") and all(abs(x - px) >= 90 for px in hp_by_owner)):
                        hp_by_owner[x] = None
            healing = counter_attr == "proactive_heals"
            cached = last_heal_portrait_x if healing else None
            proactive_used = True
            # 过滤掉本场已确认不含对应 EGO 或连续两次无法展开轮盘的槽位，杜绝每回合盲扫全队
            skip_set = no_heal_slot_keys if healing else no_sp_slot_keys
            # A morale-only request must not claim a losing caster before
            # its clash or defense check. Emergency HP support stays available.
            sp_blocked = {float(c["owner_portrait_cx"]) for c in bad_cols
                          if not healing and summary.floor >= 11 and c.get("verdict") == "绝对劣势"}
            cand_portraits = [
                px for px in hp_by_owner
                if px not in sp_blocked and px not in inactive and px not in defense_fallbacks and _slot_key(px) not in skip_set
                and unopenable_slot_fails.get(_slot_key(px), 0) < 2
            ]
            if not cand_portraits:
                last_proactive_turn = turn
                return

            cand_portraits.sort(key=lambda px: (px != cached, px != start_portrait_x))
            # In F13 a conditional heal captured four successive attempts
            # despite an earlier clash wheel showing Faust and Liquid Sac.
            if cached not in cand_portraits or (healing and (deferred_healer or eff_heal_hp > normal_heal_hp)):
                cand_portraits = _support_wheel_order(
                    liquid_sac_face, previous_faces, keywords, cand_portraits,
                    deferred_healer if healing else None, lantern=lantern_face,
                    loaded_turn=blocked_heal_turn if healing and not submit_failed_streak else None,
                    current_turn=observation.get("marker") if observation else None,
                )
            if healing:
                deferred_healer.clear()
                blocked_heal_turn = None
            # An unavailable cached healer must not exclude every other
            # caster in an emergency. Stop as soon as we have a receipt.
            urgent = healing and tier == "extreme" and summary.floor >= 11 and (
                eff_heal_hp > normal_heal_hp or (turn_min_hp is not None and 0 < turn_min_hp <= 25)
            )
            max_probes = 1 if cached in cand_portraits and not urgent else (7 if tier == "extreme" else 2)
            direct = healing and summary.floor >= 11 and (urgent or bool(bad_cols) or staggered_count > 0)
            matched_wheels = (heal_wheels if not rose_gimmick_active and not adjusted_bar and not rebuilding_rejected
                              and observation and observation.get("marker") else None)
            personal = None
            if matched_wheels and direct:
                skipped = matched_wheels.conditional.intersection(cand_portraits)
                if skipped:
                    observation["conditional_heal_skipped"] = len(skipped)
                    cand_portraits = [x for x in cand_portraits if x not in skipped]
            candidates = cand_portraits[:max_probes]
            if healing and keywords == _HEAL_EGO_KEYWORDS:
                # The planner nominates a caster, often a healthy non-S3 slot.
                # A personal heal can only help a confirmed injured owner.
                injured = min(
                    (px for px in (cand_portraits if tier == "extreme" else candidates)
                     if 0 < (hp_by_owner[px] or 0) <= eff_heal_hp),
                    key=hp_by_owner.get, default=None,
                )
                if tier == "guard" and injured is not None:
                    # Keep the two-wheel budget even when the first slot is hurt.
                    candidates.sort(key=lambda px: px == injured)
                if matched_wheels and urgent:
                    losing = {float(c["owner_portrait_cx"]) for c in bad_cols}
                    personal = matched_wheels.fallback(candidates, hp_by_owner, eff_heal_hp, losing, injured)
                probe_passes = _heal_probes(candidates, injured, personal)
            else:
                probe_passes = ((keywords, candidates),)

            found_ego = False
            unreadable_team_wheels = set()
            for pass_kw, pass_cands in probe_passes:
                # An injured Faust's first wheel had no titles. Her existing personal
                # fallback then showed Liquid Sac but searched only for Lantern.
                if (pass_kw == _SELF_HEAL_EGO_KEYWORDS and len(pass_cands) == 1
                        and pass_cands[0] in unreadable_team_wheels):
                    pass_kw = _DIRECT_HEAL
                if direct:
                    if pass_kw == _TEAM_HEAL_EGO_KEYWORDS:
                        pass_kw = _DIRECT_TEAM
                    elif pass_kw == _HEAL_EGO_KEYWORDS:
                        pass_kw = _DIRECT_HEAL
                for px_try in pass_cands:
                    check_deadline()
                    if _slot_key(px_try) in skip_set or unopenable_slot_fails.get(_slot_key(px_try), 0) >= 2:
                        continue
                    if any(abs(px_try - ex) < 45.0 for ex in ego_equipped):
                        continue
                    diag: dict[str, Any] = {}
                    if personal is not None and px_try == personal:
                        diag["personal_lantern"] = True
                        observation["personal_lantern_probe"] = True
                    if (healing and summary.floor == 15 and scale == 1. and turn_budget is not None
                            and observation and observation.get("marker") and not adjusted_bar
                            and not retry_assignment and not rebuilding_rejected):
                        diag["keep_heal_board"] = True
                    if _equip_ego_on_slot is _ORIG_EQUIP_EGO_ON_SLOT:
                        ok_eq = _equip_ego_on_slot(
                            px_try,
                            scale,
                            cfg_obj,
                            preferred_keywords=pass_kw,
                            require_preferred_match=True,
                            diag_out=diag,
                        )
                    else:
                        ok_eq = _equip_ego_on_slot(
                            px_try,
                            scale,
                            cfg_obj,
                            preferred_keywords=pass_kw,
                            require_preferred_match=True,
                        )
                    if diag.get("wheel_hold"):
                        wheel_hold = diag["wheel_hold"]
                        return
                    if matched_wheels and px_try in previous_faces:
                        matched_wheels.see(px_try, diag)
                    if (healing and summary.floor in (14, 15) and not ok_eq
                            and pass_kw in (_DIRECT_TEAM, _TEAM_HEAL_EGO_KEYWORDS)
                            and diag.get("target_x") is None and not diag.get("wheel_txts")):
                        unreadable_team_wheels.add(px_try)
                    if observer is not None:
                        observer.support(px_try, diag, healing)
                        if observation is not None and healing:
                            tag = "heal_target" if diag.get("target_x") is not None else "heal_miss"
                            observation[tag] = observation.get(tag, 0) + 1
                    if diag.get("wheel_open"):
                        titles = diag.get("wheel_txts") or []
                        _remember_liquid_sac(liquid_sac_face, previous_faces, px_try, titles)
                        if summary.floor == 15:
                            _remember_group_lantern(lantern_face, previous_faces, px_try, titles)
                    if ok_eq:
                        if (diag.get("keep_heal_board") and diag.get("confirmed") is True
                                and diag.get("heal_board") is not None):
                            heal_reference = diag.pop("heal_board"), check_deadline
                        matching_row = None
                        for s in slot_states:
                            c = col_lookup.get(int(s["slot_idx"]))
                            if c is not None and abs(float(c.get("owner_portrait_cx", c["cx"])) - px_try) < 45.0:
                                matching_row = s.get("active_row")
                                break
                        _ensure_ego_slot_chained(px_try, scale, pre_active_row=matching_row)
                        setattr(summary, counter_attr, getattr(summary, counter_attr) + 1)
                        ego_equipped.append(px_try)
                        found_ego = True
                        # Only a group-only match can identify a healer for other portraits.
                        if healing and pass_kw in (_TEAM_HEAL_EGO_KEYWORDS, _DIRECT_TEAM):
                            last_heal_portrait_x = px_try
                        break
                    # 缓存未命中结果，防止后续回合对同一非治疗/仅带基础 ZAYIN/不可开轮盘罪人反复长按空扫
                    sk = _slot_key(px_try)
                    if diag.get("target_x") is not None:
                        # A late selection may still appear. Do not open
                        # another wheel or toggle the same portrait over it.
                        inactive.add(px_try)
                        if healing and px_try in previous_faces:
                            deferred_healer[px_try] = previous_faces[px_try].copy()
                            if px_try == last_heal_portrait_x:
                                last_heal_portrait_x = None
                        log.info(f"[ExtremeBattle] 治疗或理智技能尚未确认，保留槽位 {px_try:.1f}")
                        return
                    if diag:
                        if diag.get("wheel_open") and diag.get("wheel_txts"):
                            wheel_joined = " ".join(diag.get("wheel_txts") or [])
                            if not any(kw in wheel_joined for kw in _HEAL_EGO_KEYWORDS):
                                no_heal_slot_keys.add(sk)
                            if not any(kw in wheel_joined for kw in _SP_EGO_KEYWORDS):
                                no_sp_slot_keys.add(sk)
                            if not any(kw in wheel_joined for kw in _CLASH_BREAK_EGO_KEYWORDS):
                                no_clash_ego_slot_keys.add(sk)
                        elif diag.get("wheel_open") is False:
                            unopenable_slot_fails[sk] = unopenable_slot_fails.get(sk, 0) + 1
                if found_ego:
                    break
            if found_ego:
                last_proactive_turn = turn
            else:
                last_proactive_turn = turn - max(0, eff_proactive_cooldown - 1)

        if cfg_obj.enable_post_p_tactics and slot_states:
            post_plan = plan_post_p_board(
                slot_states,
                archetype=archetype,
                floor=summary.floor,
                turn=turn,
                enemy_all_staggered=False,
                proactive_heal_hp=eff_heal_hp,
                proactive_sp_threshold=eff_sp_thresh,
                engine=engine,
            )
            slot_lookup = {s["slot_idx"]: s for s in slot_states}
            # Reserve defenses first. A heal may use a different portrait
            # from the nominated caster, so row changes must come last.
            actions = list(post_plan.get("actions") or [])
            if (eff_heal_hp > normal_heal_hp and not any(d.get("action") == "use_heal_ego" for d in actions)
                    and turn - last_proactive_turn >= eff_proactive_cooldown):
                caster = next((s for s in slot_states if s.get("has_heal_ego")), None)
                if caster:
                    actions.append(dict(slot_idx=caster["slot_idx"], action="use_heal_ego"))
            priority = {"use_defense": 0, "use_heal_ego": 1, "use_sp_ego": 2}
            for dec in sorted(actions, key=lambda d: priority.get(d.get("action"), 3)):
                if wheel_hold:
                    break
                s_idx = int(dec.get("slot_idx", -1))
                act = str(dec.get("action") or "keep")
                target_row = int(dec.get("target_row", 0))
                col = col_lookup.get(s_idx)
                if col is None:
                    continue
                col_x = float(col["cx"])
                portrait_x = float(col["owner_portrait_cx"])
                if portrait_x in inactive and act not in ("use_heal_ego", "use_sp_ego"):
                    continue
                if act == "toggle_row" and enable_toggle:
                    if portrait_x in ego_equipped or portrait_x in defense_fallbacks:
                        continue
                    if col.get("solo_chain") and not col.get("is_portrait"):
                        continue
                    if (target_row not in (0, 1) or s_idx in tried_rows
                            or target_row == slot_lookup[s_idx]["active_row"]):
                        continue
                    tried_rows.add(s_idx)
                    if switch_row(col, target_row):
                        summary.resonance_toggles += 1
                        toggled_slots.append(col_x)
                elif act == "use_heal_ego" and not proactive_used:
                    _try_proactive_ego(portrait_x, _HEAL_EGO_KEYWORDS, "proactive_heals")
                elif act == "use_sp_ego" and not proactive_used:
                    _try_proactive_ego(portrait_x, _SP_EGO_KEYWORDS, "proactive_sp_egos")
                elif act == "use_defense" and slot_lookup.get(s_idx, {}).get("is_rouge_drain"):
                    if portrait_x not in defense_fallbacks:
                        auto.mouse_click(int(round(portrait_x * scale)), int(round(_SLOT_PORTRAIT_Y_1440 * scale)))
                        time.sleep(0.25)
                        defense_fallbacks.append(portrait_x)

        if not wheel_hold and tier == "extreme" and rose_gimmick_active and cols:
            rose_needs_heal = rose_opening or (turn_min_hp is not None and turn_min_hp <= eff_heal_hp)
            if (not proactive_used) and rose_needs_heal:
                _try_proactive_ego(
                    float(cols[0].get("owner_portrait_cx", cols[0]["cx"])),
                    _HEAL_EGO_KEYWORDS,
                    "proactive_heals",
                )
            if not wheel_hold and len(ego_equipped) < 3 and (rose_opening or bool(bad_cols)):
                aoe_candidates: list[float] = []

                def _push_aoe(val: float, min_dist: float) -> None:
                    if not any(abs(val - existing) < min_dist for existing in aoe_candidates):
                        aoe_candidates.append(val)

                for ax in aoe_portrait_cxs:
                    _push_aoe(float(ax), 45.0)
                for c in cols:
                    if c.get("is_portrait"):
                        _push_aoe(float(c["owner_portrait_cx"]), 45.0)
                for c in cols:
                    _push_aoe(float(c["cx"]), 90.0)

                filtered_aoe = [
                    px_try
                    for px_try in aoe_candidates
                    if px_try not in inactive and not any(abs(px_try - ex) < 45.0 for ex in ego_equipped)
                    and not any(abs(px_try - dx) < 45.0 for dx in defense_fallbacks)
                ]
                probe_cap = 6 if turn <= 2 else 4
                for px_try in filtered_aoe[:probe_cap]:
                    check_deadline()
                    if len(ego_equipped) >= 3:
                        break
                    aoe_diag: dict[str, Any] = {}
                    if _equip_ego_on_slot(
                        px_try,
                        scale,
                        cfg_obj,
                        preferred_keywords=_AOE_BURST_EGO_KEYWORDS,
                        require_preferred_match=True,
                        **({"diag_out": aoe_diag} if _equip_ego_on_slot is _ORIG_EQUIP_EGO_ON_SLOT else {}),
                    ):
                        matching_row = None
                        for s in slot_states:
                            c = col_lookup.get(int(s["slot_idx"]))
                            if c is not None and abs(float(c.get("owner_portrait_cx", c["cx"])) - px_try) < 45.0:
                                matching_row = s.get("active_row")
                                break
                        _ensure_ego_slot_chained(px_try, scale, pre_active_row=matching_row)
                        ego_equipped.append(px_try)
                        if not any(abs(px_try - ax) < 45.0 for ax in aoe_portrait_cxs):
                            aoe_portrait_cxs.append(px_try)
                        summary.ego_overrides += 1
                        log.info(
                            f"[ExtremeBattle F{summary.floor} T{turn}] 玫瑰清花群体E.G.O装填 "
                            f"cx={px_try:.1f} (本回合EGO总数={len(ego_equipped)})"
                        )
                    elif aoe_diag.get("wheel_hold"):
                        wheel_hold = aoe_diag["wheel_hold"]
                        break

        if not wheel_hold and use_focused_redirect and slot_states and engine is not None:
            redir = plan_focused_redirection(frame, slot_states, scale=scale, engine=engine)
            summary.focused_redirects += len(redir)
            redir_def_slots = {
                int(a["ally_slot_id"])
                for a in redir
                if isinstance(a, dict)
                and a.get("unbreakable_enemy")
                and str(a.get("action") or "").lower() in {"guard", "evade", "defense", "counter"}
            }
            bad_portrait_cxs = {float(c["owner_portrait_cx"]) for c in bad_cols}
            for s in slot_states:
                s_idx = int(s["slot_idx"])
                col = col_lookup.get(s_idx)
                if col is None:
                    continue
                portrait_x = float(col["owner_portrait_cx"])
                low_hp_facing_bad = (
                    s.get("hp") is not None
                    and int(s["hp"]) <= eff_heal_hp + 35
                    and portrait_x in bad_portrait_cxs
                )
                if (s_idx in redir_def_slots or low_hp_facing_bad) and (
                    portrait_x not in inactive and portrait_x not in ego_equipped and portrait_x not in defense_fallbacks
                ):
                    auto.mouse_click(int(round(portrait_x * scale)), int(round(_SLOT_PORTRAIT_Y_1440 * scale)))
                    time.sleep(0.25)
                    defense_fallbacks.append(portrait_x)
                    log.info(f"[ExtremeBattle F{summary.floor} T{turn}] 红币/低血先手切守备 cx={portrait_x}")

        if not wheel_hold and tier == "extreme":
            crit_hp_cap = 80 if summary.floor >= 6 else 65
            for s in slot_states:
                if s.get("hp") is None or not (1 <= int(s["hp"]) <= crit_hp_cap):
                    continue
                col = col_lookup.get(int(s["slot_idx"]))
                if col is None or not col.get("is_portrait"):
                    continue
                portrait_x = float(col["owner_portrait_cx"])
                if portrait_x not in inactive and portrait_x not in ego_equipped and portrait_x not in defense_fallbacks:
                    auto.mouse_click(int(round(portrait_x * scale)), int(round(_SLOT_PORTRAIT_Y_1440 * scale)))
                    time.sleep(0.25)
                    defense_fallbacks.append(portrait_x)
                    log.info(f"[ExtremeBattle F{summary.floor} T{turn}] 残血(HP={s['hp']})切守备保命 cx={portrait_x}")

        state_by_idx = {int(s["slot_idx"]): s for s in slot_states}
        # The initial full red bar is stale once a slot improves, is reserved
        # or cannot be checked after an action. A failed wheel is not a clash.
        all_bad_intact = not (toggled_slots or defense_fallbacks or ego_equipped or inactive)
        ego_failed_streak = 0
        aborted_hopeless_midturn = False
        clash_sample = None
        for bad_col in bad_cols:
            if wheel_hold:
                break
            check_deadline()
            col_x = float(bad_col["cx"])
            portrait_x = float(bad_col["owner_portrait_cx"])
            if portrait_x in inactive:
                continue
            # 保护已装填主动群奶/回理智/群体 E.G.O 或已切守备的槽位，严禁被后续“试切上排普攻”顶掉！
            if any(abs(portrait_x - ex) < 45.0 for ex in ego_equipped) or any(
                abs(portrait_x - dx) < 45.0 for dx in defense_fallbacks
            ):
                continue
            if any(abs(col_x - tx) < 45.0 for tx in toggled_slots):
                continue
            # On a verified single-survivor chain switching a secondary
            # row can drop its assigned target and lower the entire bar.
            # Keep the native assignment. The owner's EGO remains available.
            if bad_col.get("solo_chain") and not bad_col.get("is_portrait"):
                continue

            # 开 E.G.O 前先试切该列另一行技能（0 消耗避开第一行劣势），转优则直接跳过 E.G.O
            c_idx = int(bad_col["col_idx"])
            active_row = int(state_by_idx.get(c_idx, {}).get("active_row", 0))
            if c_idx not in tried_rows and switch_row(bad_col, 1 - active_row):
                summary.resonance_toggles += 1
                toggled_slots.append(col_x)
                all_bad_intact = False
                log.info(f"[ExtremeBattle F{summary.floor} T{turn}] 列 cx={col_x} 换招后两帧确认，保留 E.G.O")
                continue

            if portrait_x in inactive:
                all_bad_intact = False
                ego_failed_streak = 0
                continue

            # 多槽位回合：非头像额外行动槽不再强行长按主头像，避免覆写处于优势的主槽技能
            if (not bad_col.get("is_portrait", True)) and abs(col_x - portrait_x) > 45.0:
                log.info(
                    f"[ExtremeBattle F{summary.floor} T{turn}] 列 cx={col_x} 为额外行动槽，"
                    f"切行后保留主头像 cx={portrait_x} 不覆写"
                )
                continue

            state = state_by_idx.get(c_idx, {})
            hp, sp = state.get("hp"), state.get("sp")
            if not _needs_clash_ego(summary.floor, bad_col["verdict"], len(bad_cols), hp, sp):
                continue

            if portrait_x in ego_equipped or portrait_x in defense_fallbacks:
                continue
            sk_clash = _slot_key(portrait_x)
            avoid = clash_memory.avoid(portrait_x) if summary.floor in (14, 15) else ()
            clash_diag: dict[str, Any] = {"avoid_titles": avoid} if avoid else {}
            # Six solo clash loads on the last Green Forest fight lost their
            # readable forecast after a drag and never reached a key attempt.
            if (noir and summary.floor == 15 and tier == "extreme" and scale == 1. and len(cols) == 7
                    and len(bad_cols) == 1 and col_x == portrait_x and bad_col.get("is_portrait")
                    and observation and observation.get("marker") and not adjusted_bar
                    and not rebuilding_rejected and not retry_assignment and not guide_clicked
                    and not (ego_equipped or defense_fallbacks or toggled_slots or inactive)):
                clash_diag["keep_clash_frames"] = True
            depleted = sp is not None and sp <= 0
            skip_probe = depleted or sk_clash in no_clash_ego_slot_keys or unopenable_slot_fails.get(sk_clash, 0) >= 2
            if skip_probe:
                log.debug(
                    f"[ExtremeBattle F{summary.floor} T{turn}] 槽位 cx={portrait_x:.1f} 理智不足或无可用拼点 E.G.O，跳过掀盘"
                )
                equipped = False
            else:
                if _equip_ego_on_slot is _ORIG_EQUIP_EGO_ON_SLOT:
                    equipped = _equip_ego_on_slot(
                        portrait_x,
                        scale,
                        cfg_obj,
                        preferred_keywords=_CLASH_BREAK_EGO_KEYWORDS,
                        require_preferred_match=True,
                        diag_out=clash_diag,
                    )
                else:
                    equipped = _equip_ego_on_slot(
                        portrait_x,
                        scale,
                        cfg_obj,
                        preferred_keywords=_CLASH_BREAK_EGO_KEYWORDS,
                        require_preferred_match=True,
                    )
                if clash_diag.get("wheel_hold"):
                    wheel_hold = clash_diag["wheel_hold"]
                    break
                if heal_wheels and portrait_x in previous_faces:
                    heal_wheels.see(portrait_x, clash_diag)
                if summary.floor == 15 and clash_diag.get("wheel_open"):
                    _remember_group_lantern(lantern_face, previous_faces, portrait_x, clash_diag.get("wheel_txts") or [])
                if clash_diag.get("wheel_open") and _remember_liquid_sac(
                        liquid_sac_face, previous_faces, portrait_x, clash_diag.get("wheel_txts") or []):
                    no_heal_slot_keys.discard(sk_clash)
                if not equipped and clash_diag:
                    if clash_diag.get("wheel_open") and clash_diag.get("wheel_txts"):
                        wheel_joined = " ".join(clash_diag.get("wheel_txts") or [])
                        if not any(kw in wheel_joined for kw in _CLASH_BREAK_EGO_KEYWORDS):
                            no_clash_ego_slot_keys.add(sk_clash)
                        if not any(kw in wheel_joined for kw in _HEAL_EGO_KEYWORDS):
                            no_heal_slot_keys.add(sk_clash)
                        if not any(kw in wheel_joined for kw in _SP_EGO_KEYWORDS):
                            no_sp_slot_keys.add(sk_clash)
                    elif clash_diag.get("wheel_open") is False:
                        unopenable_slot_fails[sk_clash] = unopenable_slot_fails.get(sk_clash, 0) + 1
            action = None
            if observation is not None and clash_diag.get("target_x") is not None:
                action = dict(x=portrait_x, before=bad_col["verdict"], title=clash_diag.get("selected_title"),
                              loaded=clash_diag.get("confirmed") is True)
                if "preview_check" in clash_diag:
                    action["preview_check"] = clash_diag["preview_check"]
                if "preview_block" in clash_diag:
                    action["preview_block"] = clash_diag["preview_block"]
                observation.setdefault("clash_cards", []).append(action)
            if not equipped and clash_diag.get("target_x") is not None:
                # F15 Green Forest T1: slot two was reserved without a guard request (355 -> 233).
                # Reconsider only a dismissed preview. Never try the card again or count an E.G.O.
                original = clash_diag.pop("dismissed_clash", None)
                if (original is not None and action and not action["loaded"]
                        and action.get("preview_check") == "target_or_risk"
                        and action.get("preview_block") == "no_candidate" and action["before"] == "绝对劣势"
                        and noir and summary.floor == 15 and tier == "extreme" and scale == 1.
                        and len(cols) == 7 and col_x == portrait_x and bad_col.get("is_portrait")
                        and observation.get("marker") and not adjusted_bar and not same_game_turn_streak
                        and not rebuilding_rejected and not retry_assignment and not guide_clicked
                        and not rose_gimmick_active):
                    check_deadline()
                    verified = _recheck_dismissed_clash(
                        original, (wave_str, game_turn_str), col_x, float(bad_col["ribbon_x"]),
                    )
                    check_deadline()
                    action["ordinary_hopeless"] = verified
                    if verified:
                        auto.check_stop()
                        sent = auto.mouse_click_settled(round(portrait_x), _SLOT_PORTRAIT_Y_1440) is True
                        action["defense_requested"] = sent
                        if sent:
                            defense_fallbacks.append(portrait_x)
                            time.sleep(.25)
                    log.info(f"[ExtremeBattle F15 T{turn}] 预览收起后复核 {action}")
                original = None
                inactive.add(portrait_x)
                all_bad_intact = False
                ego_failed_streak = 0
                continue
            pair = clash_diag.pop("clash_frames", None)
            if equipped:
                if pair is not None and clash_diag.get("keep_clash_frames") and action and action["loaded"]:
                    action["kept_link"] = _intact_clash_link(
                        pair, (wave_str, game_turn_str), col_x, float(bad_col["ribbon_x"]),
                    )
                    check_deadline()
                if not (action and action.get("kept_link")):
                    _ensure_ego_slot_chained(col_x, scale, pre_active_row=active_row)
                summary.ego_overrides += 1
                ego_equipped.append(portrait_x)
            chk_after = _safe_color_screenshot(retries=1)
            if pair is not None and action and "kept_link" in action and chk_after is not None and not clash_recorded:
                clash_sample = (pair[-1], chk_after)
            pair = None
            after_verdict: str | None = None
            if chk_after is not None:
                after_verdict = _classify_ribbon_at_cx_bgr(
                    chk_after,
                    ribbon_cx_1440=float(bad_col["ribbon_x"]),
                    col_x_1440=col_x,
                    scale=scale, strict=True,
                )

            # 二级止损 Step 1：首次装填 E.G.O 后依然劣势/绝对劣势时，排除已试卡尝试换本角色另一张高阶 E.G.O（限 1 次）
            if equipped and after_verdict in {"绝对劣势", "劣势"}:
                after_verdict = _loaded_clash_recheck(
                    chk_after, scale, (wave_str, game_turn_str), col_x, float(bad_col["ribbon_x"]),
                )
            elif (equipped and summary.floor in (14, 15) and after_verdict == "unknown"
                  and chk_after is not None and clash_diag.get("confirmed") is True):
                after_verdict = _recover_unreadable_clash(
                    chk_after, scale, (wave_str, game_turn_str), col_x, float(bad_col["ribbon_x"]),
                )
                # An alternative may overwrite the final verdict. Keep the original card separate.
                if action is not None and not adjusted_bar:
                    action.update(initially_unreadable=True, recovered_forecast=after_verdict)
            guard_reference = chk_after
            first_target_x = clash_diag.get("target_x") if (equipped and sk_clash not in no_clash_ego_slot_keys) else None
            if (
                equipped
                and after_verdict in {"绝对劣势", "劣势"}
                and clash_diag.get("clash_alternative") is True
                and isinstance(first_target_x, int)
                and _equip_ego_on_slot is _ORIG_EQUIP_EGO_ON_SLOT
            ):
                retry_diag: dict[str, Any] = {"avoid_titles": avoid} if avoid else {}
                alt_equipped = _equip_ego_on_slot(
                    portrait_x,
                    scale,
                    cfg_obj,
                    preferred_keywords=_CLASH_BREAK_EGO_KEYWORDS,
                    require_preferred_match=True,
                    diag_out=retry_diag,
                    exclude_x_centers=(first_target_x,),
                )
                if retry_diag.get("wheel_hold"):
                    wheel_hold = retry_diag["wheel_hold"]
                    break
                if action is not None and retry_diag.get("target_x") is not None:
                    if "preview_check" in retry_diag:
                        action["alternative_preview"] = retry_diag["preview_check"]
                    action.update(alternative=retry_diag.get("selected_title"),
                                  alternative_loaded=retry_diag.get("confirmed") is True)
                if not alt_equipped and retry_diag.get("target_x") is not None:
                    inactive.add(portrait_x)
                    all_bad_intact = False
                    ego_failed_streak = 0
                    continue
                if alt_equipped:
                    _ensure_ego_slot_chained(col_x, scale, pre_active_row=active_row)
                # Even if the second wheel had no target, the old forecast
                # predates that interaction. Never use it to cancel the skill.
                chk_retry = _safe_color_screenshot(retries=1)
                guard_reference = chk_retry
                after_verdict = None
                if chk_retry is not None:
                    ribbon = float(bad_col["ribbon_x"])
                    after_verdict = _classify_ribbon_at_cx_bgr(
                        chk_retry, ribbon_cx_1440=ribbon, col_x_1440=col_x, scale=scale, strict=True,
                    )
                    if after_verdict in {"绝对劣势", "劣势"}:
                        after_verdict = _loaded_clash_recheck(
                            chk_retry, scale, (wave_str, game_turn_str), col_x, ribbon,
                        )
                    log.info(f"[ExtremeBattle F{summary.floor} T{turn}] 次选装填={alt_equipped} 复核={after_verdict}")

            if (observation is not None and equipped and not adjusted_bar
                    and clash_diag.get("confirmed") and after_verdict in ("绝对劣势", "劣势", "favorable")):
                observation.setdefault("ego_rechecks", []).append(after_verdict)
            chk_def = None
            # 二级止损 Step 2：连次优高阶 E.G.O 都仍为「绝对劣势 / 劣势」时立刻切守备退掉 E.G.O，止损省资源；
            # 绝不因轮盘未能展开且拼点已转优/未知而误切守备自废输出。
            need_def_fallback = (
                (after_verdict == "绝对劣势")
                or (after_verdict == "劣势" and (
                    equipped or depleted or (hp is not None and 0 < hp <= 115)
                ))
            )
            if action is not None and action["loaded"]:
                action.update(recheck=after_verdict, defense_requested=False)
            if need_def_fallback:
                verify_guard = (noir and summary.floor == 15 and tier == "extreme" and scale == 1.
                                and len(cols) == 7 and not adjusted_bar and col_x == portrait_x
                                and bad_col.get("is_portrait") and action is not None and action["loaded"])
                if portrait_x not in defense_fallbacks:
                    check_deadline()
                    sent = auto.mouse_click(int(round(portrait_x * scale)), int(round(_SLOT_PORTRAIT_Y_1440 * scale)))
                    if sent is False or (verify_guard and sent is not True):
                        if verify_guard:
                            action["guard_result"] = "refused"
                        inactive.add(portrait_x)
                        all_bad_intact = False
                        ego_failed_streak = 0
                        log.warning(f"[ExtremeBattle F{summary.floor} T{turn}] 守备输入未确认，保留槽位 {portrait_x}")
                        continue
                    if action is not None and action["loaded"]:
                        action["defense_requested"] = True
                    time.sleep(0.25)
                    defense_fallbacks.append(portrait_x)
                # The pre-defense label is no longer evidence for ending a run.
                after_verdict = None
                chk_def = _safe_color_screenshot(retries=1)
                if verify_guard:
                    action["guard_result"] = _guard_receipt(
                        guard_reference, chk_def, (wave_str, game_turn_str), portrait_x, check_deadline,
                    )
                if chk_def is not None:
                    if (equipped and portrait_x in ego_equipped
                            and (action["guard_result"] == "removed" if verify_guard
                                 else not receipts.ego_badge(chk_def, portrait_x, scale))):
                        ego_equipped.remove(portrait_x)
                        if action is not None:
                            action["badge_gone"] = True
                            if (summary.floor in (14, 15) and observation.get("marker")
                                    and not action.get("alternative_loaded")):
                                clash_memory.observe(portrait_x, game_turn_str, action)
                    if not verify_guard or action["guard_result"] != "unclear":
                        after_verdict = _classify_ribbon_at_cx_bgr(
                            chk_def,
                            ribbon_cx_1440=float(bad_col["ribbon_x"]),
                            col_x_1440=col_x,
                            scale=scale,
                            strict=True,
                        )
            if action is not None and action["loaded"]:
                log.info(f"[ExtremeBattle F{summary.floor} T{turn}] 拼点复核 {action}")
            still_bad = after_verdict in {"绝对劣势", "劣势"}
            if not still_bad:
                all_bad_intact = False
            ego_failed_streak = ego_failed_streak + 1 if still_bad and not skip_probe else 0
            if still_bad:
                unmitigated_bad_clashes.append(col_x)
                log.warning(
                    f"[ExtremeBattle F{summary.floor} T{turn}] 列 cx={col_x} 拼点仍为 {after_verdict or 'unknown'} "
                    f"(equipped={equipped}, def={portrait_x in defense_fallbacks})"
                )
                forensic_frame = chk_def if chk_def is not None else (chk_after if chk_after is not None else frame)
                anom_dir = (
                    (advisor.memory_path.parent / "anomalies")
                    if (advisor is not None and hasattr(advisor, "memory_path"))
                    else Path("recordings/anomalies")
                )
                anom_dir.mkdir(parents=True, exist_ok=True)
                _save_debug_jpeg(
                    forensic_frame,
                    anom_dir / f"unmitigated_clash_f{summary.floor}_t{turn}_{int(time.time())}.jpg",
                )
            if allow_prediction and all_bad_intact and len(bad_cols) == len(cols) >= 4 and ego_failed_streak >= 2:
                log.warning(
                    f"[ExtremeBattle F{summary.floor} T{turn}] 全槽初判劣势且连续{ego_failed_streak}槽复核仍劣势，"
                    "中止垂死挣扎，直接放弃并结算"
                )
                summary.outcome = "hopeless_abort"
                summary.turn_logs.append(
                    {
                        "turn": turn,
                        "tier": tier,
                        "wave": wave_str,
                        "game_turn": game_turn_str,
                        "cols": len(cols),
                        "min_hp": turn_min_hp,
                        "bad_cols": [float(c["cx"]) for c in bad_cols],
                        "ego_equipped": ego_equipped,
                        "defense_fallbacks": defense_fallbacks,
                        "toggled_slots": toggled_slots,
                        "unmitigated_bad_clashes": unmitigated_bad_clashes,
                        "hopeless_abort": True,
                        "hopeless_reason": f"ego_futility(failed={ego_failed_streak})",
                        "elapsed_sec": round(time.monotonic() - turn_t0, 2),
                    }
                )
                check_deadline()
                _give_up_hopeless_battle(scale)
                aborted_hopeless_midturn = True
                break

        if aborted_hopeless_midturn:
            ended_cleanly = True
            break

        if debug_path is not None and (ego_equipped or toggled_slots or defense_fallbacks):
            post_frame = _safe_color_screenshot(retries=2)
            _save_debug_jpeg(post_frame, debug_path / f"turn_{turn:02d}_post.jpg")

        turn_elapsed = round(time.monotonic() - turn_t0, 2)
        summary.turn_logs.append(
            {
                "turn": turn,
                "tier": tier,
                "wave": wave_str,
                "game_turn": game_turn_str,
                "cols": len(cols),
                "min_hp": turn_min_hp,
                "bad_cols": [float(c["cx"]) for c in bad_cols],
                "ego_equipped": ego_equipped,
                "reserved_portraits": sorted(inactive),
                "defense_fallbacks": defense_fallbacks,
                "toggled_slots": toggled_slots,
                "unmitigated_bad_clashes": unmitigated_bad_clashes,
                "elapsed_sec": turn_elapsed,
            }
        )
        log.info(
            f"[ExtremeBattle F{summary.floor} T{turn}] cols={len(cols)} min_hp={turn_min_hp} "
            f"bad={len(bad_cols)} ego={len(ego_equipped)} def={len(defense_fallbacks)} "
            f"dt={turn_elapsed:.1f}s tier={tier} (wave={wave_str or '?'} game_turn={game_turn_str or '?'})"
        )

        if wheel_hold:
            all_bad_intact = False
            summary.turn_logs[-1].update(wheel_hold=wheel_hold, submit_key_attempted=False)
            if observation is not None:
                observation["wheel_hold"] = wheel_hold
            log.warning(f"[ExtremeBattle F{summary.floor} T{turn}] 轮盘退出未核实，跳过剩余操作与提交 ({wheel_hold})")
        if not all_bad_intact:
            consec_hopeless_turns = 0
        prev_turn_all_unmitigated = bool(
            all_bad_intact and not adjusted_bar and cols and len(unmitigated_bad_clashes) >= max(3, len(cols) - 1)
        )
        preserve_chain = bool(ego_equipped or defense_fallbacks or toggled_slots or inactive)
        check_deadline()
        eff_streak = max(same_game_turn_streak, submit_failed_streak)
        pending = []
        trace = (not pending_recorded and ego_equipped and summary.floor >= 11 and turn_budget is not None
                 and getattr(cfg, "experimental_record_keyframes", False)
                 and callable(getattr(advisor, "record_stage", None)))
        check_rejection = (ego_equipped and summary.floor >= 11 and turn_budget is not None
                           and not wave_str and game_turn_str and not guide_clicked and frame is assigned_frame)
        if observation and (support := observation.get("support")) and support["loaded"]:
            summary.turn_logs[-1]["support_x"] = support["x"]
        submitted = False if wheel_hold else _submit_battle_turn(
            scale, same_turn_streak=eff_streak, preserve_manual_chain=preserve_chain,
            rescue_turn=(wave_str, game_turn_str),
            on_pending=pending.append if trace or check_rejection else None,
            turn_log=summary.turn_logs[-1], heal_reference=heal_reference,
        )
        if observer is not None:
            observer.finish(observation, summary.turn_logs[-1], submitted, toggled_slots)
            care = observation.get("support") or {}
            if care.get("healing") and care.get("loaded"):
                confirmed = bool(observation["departed"] and care["retained"])
                summary.turn_logs[-1]["heal_submitted"] = confirmed
                if not confirmed:
                    # An unverified cast cannot consume the next turn's heal
                    # cooldown or identify a reliable healer. Preserve this
                    # turn's submission/slot guards.
                    summary.proactive_heals = max(0, summary.proactive_heals - 1)
                    last_proactive_turn = turn - max(0, normal_cooldown - 1)
                    x = care["x"]
                    if x == last_heal_portrait_x:
                        last_heal_portrait_x = None
                    if x in previous_faces:
                        deferred_healer[x] = previous_faces[x]
                        if (summary.floor == 15 and care.get("title") in ("液囊", "水袋")
                                and care.get("block") in ("chain", "missing_marker")
                                and care.get("recheck") == "chain" and observation.get("key") is False):
                            blocked_heal_turn = observation.get("marker")
        if (clash_sample is not None and not clash_recorded and submitted is False
                and summary.turn_logs[-1].get("submit_key_attempted") is False
                and getattr(cfg, "experimental_record_keyframes", False)
                and callable(getattr(advisor, "record_stage", None))):
            clash_recorded = True
            _record_pending_assignment(advisor, summary.floor, summary.turn_logs[-1], *clash_sample, clash=True)
        clash_sample = None
        if trace and pending:
            pending_recorded = True
            _record_pending_assignment(advisor, summary.floor, summary.turn_logs[-1], assigned_frame, pending[-1])

        if submitted is False:
            submit_failed_streak += 1
            # Only a rejected selection needs this extra read of the saved frame.
            # Preserve the original HUD fields and progress counters verbatim.
            if not wave_str and game_turn_str and not guide_clicked and frame is assigned_frame:
                verified = _pre_assignment_wave(selection, assigned_frame, scale, game_turn_str)
                if pending and ego_equipped:
                    hint = _pending_assignment_wave(assigned_frame, pending[-1], scale, game_turn_str)
                    if hint:
                        verified = hint if verified in ("", hint) else ""
                if verified:
                    summary.turn_logs[-1]["rejected_selection_wave"] = verified
            pending.clear()
            _log_unfinished_chain(summary, turn, submit_failed_streak, game_turn_str)
            if submit_failed_streak >= 4:
                log.warning(
                    f"[ExtremeBattle F{summary.floor} T{turn}] 连续 {submit_failed_streak} 次未能确认离开选牌界面，判定回合卡死"
                )
                summary.outcome = "stalled"
                ended_cleanly = True
                break
        else:
            submit_failed_streak = 0

        if not reported_advance and same_game_turn_streak <= 1 and submitted is not False:
            notify_progress(turn, "turn_submit", frame)

    if not ended_cleanly and summary.outcome == "victory":
        summary.outcome = "max_turns"

    if advisor is not None and hasattr(advisor, "on_extreme_battle_finished"):
        if summary.outcome == "defeat" and isinstance(last_frame, np.ndarray) and last_frame.ndim == 3:
            # GameplayRecorder accepts PIL images. A raw BGR array silently
            # produced metadata without the frame that determined the loss.
            from PIL import Image

            last_frame = Image.fromarray(cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB))
        # The outer mirror dispatcher also takes over at a mid-battle event.
        # Keep its control flow intact without teaching the advisor that the
        # pack was won when the last verified HUD was still on an early wave.
        report = summary.to_dict()
        marker = observed_turns.last_marker
        if summary.outcome == "victory" and marker and marker[0] < marker[1]:
            report.update(outcome="unknown", controller_outcome=summary.outcome, last_wave_turn=marker)
        advisor.on_extreme_battle_finished(
            floor=summary.floor,
            summary=report,
            screenshot=last_frame,
        )
    return summary


__all__ = [
    "ExtremeBattleConfig",
    "ExtremeBattleSummary",
    "_ensure_ego_slot_chained",
    "_evaluate_hopeless_battle_state",
    "_give_up_hopeless_battle",
    "classify_clash_badge_bgr",
    "classify_column_ribbon_bgr",
    "classify_slot_ribbon_bgr",
    "detect_battle_columns_bgr",
    "detect_ego_wheel_card_target",
    "read_column_vitals_bgr",
    "run_extreme_battle",
    "slot_has_s3_glow",
]
