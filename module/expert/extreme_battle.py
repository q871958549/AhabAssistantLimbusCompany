"""镜牢 11–15 层极难战斗接管控制器。

在检测到『绝对劣势』或『劣势』拼点时，保留 S3 / 优势技能并用安全低侵蚀度 E.G.O
自动覆写劣势槽位；并在 13 层以上危急开局触发一次性的 MOROSITAS 攻防等均等。
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from module.automation import auto
from module.automation.screenshot import ScreenShot
from module.config import cfg
from module.logger import log
from module.ocr import ocr

# 2560x1440 基准下的 7 个罪人头像/技能槽横向中心坐标与斜向拼点标签中心
_SLOT_X_1440 = (730, 895, 1060, 1225, 1390, 1555, 1720)
_RIBBON_X_1440 = (789, 942, 1096, 1249, 1403, 1557, 1711)
_SLOT_PORTRAIT_Y_1440 = 1305


@dataclass(frozen=True)
class ExtremeBattleConfig:
    """高层极难战斗控制器配置。"""

    max_turns: int = 25
    morositas_min_floor: int = 8
    morositas_min_hopeless: int = 5
    long_press_sec: float = 0.95
    turn_poll_interval_sec: float = 1.5
    turn_poll_timeout_sec: float = 240.0
    debug_dir: str | None = None


@dataclass
class ExtremeBattleSummary:
    """单场极难战斗结算摘要。"""

    floor: int
    turns: int = 0
    ego_overrides: int = 0
    morositas_used: bool = False
    outcome: str = "victory"
    turn_logs: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        return " ".join(str(t) for t in txts) if txts else ""
    if isinstance(res, dict):
        txts = res.get("txts")
        return " ".join(str(t) for t in txts) if txts else ""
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
                return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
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
    wave_m = re.search(r"\b(\d+/\d+)\b", txt)
    turn_m = re.search(r"TURN\D*(\d+)", txt, flags=re.IGNORECASE)
    return (wave_m.group(1) if wave_m else "", turn_m.group(1) if turn_m else "")


def _save_debug_jpeg(frame_bgr: np.ndarray | None, out_path: Path) -> None:
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return
    h, w = frame_bgr.shape[:2]
    resized = cv2.resize(frame_bgr, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), resized, [cv2.IMWRITE_JPEG_QUALITY, 80])


def classify_slot_ribbon_bgr(
    frame_bgr: np.ndarray | None,
    slot_idx: int,
    scale: float = 1.0,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> str:
    """精确去斜裁剪并识别单个技能槽（含上下排）的拼点标签，避免红框误判与斜字漏判。"""
    if (
        frame_bgr is None
        or getattr(frame_bgr, "size", 0) == 0
        or frame_bgr.ndim < 3
        or not (0 <= slot_idx < len(_RIBBON_X_1440))
    ):
        return "unknown"

    h, w = frame_bgr.shape[:2]
    cx = int(round(_RIBBON_X_1440[slot_idx] * scale))
    sx = int(round(_SLOT_X_1440[slot_idx] * scale))

    bot_hex = frame_bgr[
        max(0, min(h - 1, int(round(1115 * scale)))) : max(1, min(h, int(round(1175 * scale)))),
        max(0, min(w - 1, sx - int(round(35 * scale)))) : max(1, min(w, sx + int(round(35 * scale)))),
    ]
    top_hex = frame_bgr[
        max(0, min(h - 1, int(round(985 * scale)))) : max(1, min(h, int(round(1085 * scale)))),
        max(0, min(w - 1, sx - int(round(50 * scale)))) : max(1, min(w, sx + int(round(50 * scale)))),
    ]
    bot_mean = float(bot_hex.mean()) if bot_hex.size else 0.0
    top_p90 = float(np.percentile(top_hex, 90)) if top_hex.size else 0.0
    top_active = (bot_mean < 52.0) and (top_p90 > 38.0)

    cy = int(round((1096 if top_active else 1189) * scale))
    half_w = max(8, int(round(70 * scale)))
    half_h = max(8, int(round(45 * scale)))
    x1, x2 = max(0, cx - half_w), min(w, cx + half_w)
    y1, y2 = max(0, cy - half_h), min(h, cy + half_h)
    patch = frame_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return "unknown"

    ph, pw = patch.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), -28.0, 1.0)
    rot = cv2.warpAffine(patch, rot_mat, (pw, ph), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    s_w = max(8, int(round(54 * scale)))
    s_h = max(4, int(round((10 if top_active else 12) * scale)))
    strip = rot[
        max(0, ph // 2 - s_h) : min(ph, ph // 2 + s_h),
        max(0, pw // 2 - s_w) : min(pw, pw // 2 + s_w),
    ]
    if strip.size == 0:
        return "favorable"

    b = strip[:, :, 0].astype(np.int16)
    g = strip[:, :, 1].astype(np.int16)
    r = strip[:, :, 2].astype(np.int16)
    red_px = int(((r > 155) & (g < 85) & ((r - g) > 85)).sum())
    gold_px = int(((r > 165) & (g > 125) & (b < 110) & ((r - b) > 75)).sum())
    scale2 = scale * scale

    if top_active:
        r_bgr = cv2.cvtColor(strip[:, :, 2], cv2.COLOR_GRAY2BGR)
        up = cv2.resize(r_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        txt = _default_ocr_text(up, ocr_fn=ocr_fn)
        if "劣" in txt or "绝" in txt:
            return "绝对劣势"
        if (
            red_px >= int(round(45 * scale2))
            and gold_px < int(round(20 * scale2))
            and not any(k in txt for k in ("单方面", "攻击", "优势", "反击"))
        ):
            return "绝对劣势"
        return "favorable"

    if red_px >= int(round(140 * scale2)) and red_px > gold_px * 1.5:
        r_bgr = cv2.cvtColor(strip[:, :, 2], cv2.COLOR_GRAY2BGR)
        up = cv2.resize(r_bgr, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        txt = _default_ocr_text(up, ocr_fn=ocr_fn)
        if any(k in txt for k in ("单方面", "攻击", "优势", "反击")):
            return "favorable"
        return "绝对劣势"
    return "favorable"


def detect_ego_wheel_card_target(
    frame_bgr: np.ndarray | None,
    ocr_fn: Callable[[np.ndarray], Any] | None = None,
) -> tuple[int, int] | None:
    """动态识别当前开启的 E.G.O 轮盘张数与低侵蚀安全点击坐标 `(card_x, card_y)`。"""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    h, w = frame_bgr.shape[:2]

    header_crop = frame_bgr[int(0.11 * h) : int(0.32 * h), int(0.15 * w) : int(0.85 * w)]
    header_txt = _default_ocr_text(header_crop, ocr_fn=ocr_fn)
    if "侵蚀" not in header_txt and "更多信息" not in header_txt:
        return None

    card_y = int(round(0.292 * h))  # 2560x1440 下为 420
    far_right_probe = frame_bgr[int(0.20 * h) : int(0.42 * h), int(0.72 * w) : int(0.80 * w)]
    left_probe = frame_bgr[int(0.20 * h) : int(0.42 * h), int(0.25 * w) : int(0.38 * w)]
    mid_left_probe = frame_bgr[int(0.20 * h) : int(0.42 * h), int(0.32 * w) : int(0.44 * w)]

    far_right_mean = float(far_right_probe.mean()) if far_right_probe.size else 0.0
    left_mean = float(left_probe.mean()) if left_probe.size else 0.0
    mid_left_mean = float(mid_left_probe.mean()) if mid_left_probe.size else 0.0

    # 3 卡轮盘（良秀/李箱）
    if far_right_mean > 38.0:
        right_banner_crop = frame_bgr[int(0.14 * h) : int(0.26 * h), int(0.62 * w) : int(0.82 * w)]
        right_banner_txt = _default_ocr_text(right_banner_crop, ocr_fn=ocr_fn)
        if _has_zero_corrosion(right_banner_txt):
            return (int(round(0.715 * w)), card_y)
        mid_name_crop = frame_bgr[int(0.36 * h) : int(0.46 * h), int(0.40 * w) : int(0.60 * w)]
        mid_txt = _default_ocr_text(mid_name_crop, ocr_fn=ocr_fn)
        if "第四根火柴" in mid_txt or "火柴之焰" in mid_txt:
            return (int(round(0.500 * w)), card_y)
        return (int(round(0.285 * w)), card_y)

    # 2 卡轮盘（浮士德表象放射器 / 奥提斯覆水难收）
    if left_mean > 38.0 or mid_left_mean > 38.0:
        return (int(round(0.385 * w)), card_y)

    # 1 卡轮盘
    return (int(round(0.500 * w)), card_y)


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


def _equip_ego_on_slot(
    slot_x_1440: int,
    scale: float,
    cfg_obj: ExtremeBattleConfig,
) -> bool:
    px = int(round(slot_x_1440 * scale))
    py = int(round(_SLOT_PORTRAIT_Y_1440 * scale))
    _long_press_portrait(px, py, cfg_obj.long_press_sec)
    time.sleep(0.4)

    frame = _safe_color_screenshot(retries=2)
    target = detect_ego_wheel_card_target(frame)
    if target is None:
        # 收尾以防轮盘边缘点击未识别，点安全空白收起
        auto.mouse_click(int(round(1280 * scale)), int(round(200 * scale)))
        time.sleep(0.25)
        return False

    auto.mouse_click(target[0], target[1])
    time.sleep(0.35)

    frame2 = _safe_color_screenshot(retries=2)
    if detect_ego_wheel_card_target(frame2) is not None:
        auto.mouse_click(target[0], target[1])
        time.sleep(0.35)

    frame3 = _safe_color_screenshot(retries=1)
    if detect_ego_wheel_card_target(frame3) is not None:
        auto.mouse_click(int(round(1280 * scale)), int(round(200 * scale)))
        time.sleep(0.25)
        return False
    return True


def _try_activate_morositas(scale: float) -> bool:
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
        log.info("极难战斗触发 MOROSITAS 攻防等级均等成功")
        return True

    auto.input_handler.key_press("escape")
    time.sleep(0.3)
    return False


def _detect_screen_phase(frame: np.ndarray | None, scale: float) -> str:
    if frame is None:
        return "loading"
    h, w = frame.shape[:2]
    ui_crop = frame[
        min(h - 1, int(round(960 * scale))) : min(h, int(round(1260 * scale))),
        min(w - 1, int(round(1840 * scale))) : min(w, int(round(2460 * scale))),
    ]
    txt_ui = _default_ocr_text(ui_crop)
    if "START" in txt_ui.upper() or "胜率" in txt_ui:
        return "select"

    mid_crop = frame[
        min(h - 1, int(round(250 * scale))) : min(h, int(round(1050 * scale))),
        min(w - 1, int(round(600 * scale))) : min(w, int(round(1950 * scale))),
    ]
    txt_mid = _default_ocr_text(mid_crop)
    if "VICTORY" in txt_mid.upper():
        return "victory"
    if "DEFEAT" in txt_mid.upper() or any(
        k in txt_mid for k in ("全体罪人", "已经死亡", "前往关卡入场界面", "接受结果")
    ):
        return "defeat"

    return "animating"


def run_extreme_battle(
    floor: int,
    *,
    advisor: Any = None,
    config: ExtremeBattleConfig | None = None,
) -> ExtremeBattleSummary:
    """接管 11–15 层极难战斗：P 键基线 -> S3 保护 -> 劣势 E.G.O 覆写 -> 回合推进。"""
    cfg_obj = config or ExtremeBattleConfig()
    scale = _scale()
    summary = ExtremeBattleSummary(floor=max(1, int(floor or 11)))
    morositas_attempted = False
    last_frame: np.ndarray | None = None

    for turn in range(1, cfg_obj.max_turns + 1):
        # 等待选牌界面、胜利或失败
        phase = "loading"
        miss_count = 0
        deadline = time.monotonic() + cfg_obj.turn_poll_timeout_sec
        while time.monotonic() < deadline:
            frame = _safe_color_screenshot(retries=2)
            if frame is not None:
                last_frame = frame
            phase = _detect_screen_phase(frame, scale)
            if phase in {"select", "victory", "defeat"}:
                break
            if miss_count % 4 == 0 and (
                auto.find_element("mirror/in_mirror_assets.png", take_screenshot=True)
                or auto.find_element("mirror/road_in_mir/select_encounter_reward_card_assets.png")
                or auto.find_element("battle/battle_finish_confirm_assets.png")
            ):
                phase = "victory"
                break
            miss_count += 1
            if turn > 1 and miss_count >= 12 and miss_count % 4 == 0 and auto.find_element("battle/in_mirror_assets.png") is False:
                # 若战斗 UI 已完全退出到结算或大地图
                if auto.find_element("mirror/road_in_mir/enter_assets.png"):
                    phase = "victory"
                    break
            time.sleep(cfg_obj.turn_poll_interval_sec)

        if phase == "victory":
            summary.outcome = "victory"
            break
        if phase == "defeat":
            summary.outcome = "defeat"
            from tasks.battle import battle as _battle_mod

            _battle_mod.fail_times = int(getattr(_battle_mod, "fail_times", 0)) + 1
            log.warning(f"第 {summary.floor} 层极难战斗检测到 DEFEAT（不放弃镜牢，交由外层重试判定）")
            break
        if phase != "select":
            summary.outcome = "timeout"
            break

        summary.turns = turn
        auto.input_handler.key_press("p")
        time.sleep(0.8)
        frame = _safe_color_screenshot(retries=3)
        if frame is None:
            auto.input_handler.key_press("return")
            time.sleep(6.0)
            continue

        wave_str, game_turn_str = _read_wave_turn(frame, scale)
        debug_path: Path | None = None
        if cfg_obj.debug_dir:
            debug_path = Path(cfg_obj.debug_dir)
            debug_path.mkdir(parents=True, exist_ok=True)
            _save_debug_jpeg(frame, debug_path / f"turn_{turn:02d}_p.jpg")

        def _scan_bad_slots(img: np.ndarray) -> list[int]:
            bad: list[int] = []
            h_i, w_i = img.shape[:2]
            for slot_idx, slot_x in enumerate(_SLOT_X_1440):
                px1 = max(0, min(w_i - 1, int(round((slot_x - 45) * scale))))
                px2 = max(px1 + 1, min(w_i, int(round((slot_x + 45) * scale))))
                py1 = max(0, min(h_i - 1, int(round(1245 * scale))))
                py2 = max(py1 + 1, min(h_i, int(round(1355 * scale))))
                portrait = img[py1:py2, px1:px2]
                if portrait.size == 0 or float(portrait.std()) < 22.0:
                    continue
                verdict = classify_slot_ribbon_bgr(img, slot_idx, scale)
                if verdict in {"绝对劣势", "劣势"}:
                    bad.append(slot_x)
            return bad

        bad_slots = _scan_bad_slots(frame)
        if (
            not morositas_attempted
            and summary.floor >= cfg_obj.morositas_min_floor
            and turn == 1
            and len(bad_slots) >= cfg_obj.morositas_min_hopeless
        ):
            morositas_attempted = True
            if _try_activate_morositas(scale):
                summary.morositas_used = True
                auto.input_handler.key_press("p")
                time.sleep(0.85)
                frame2 = _safe_color_screenshot(retries=2)
                if frame2 is not None:
                    frame = frame2
                    bad_slots = _scan_bad_slots(frame)

        ego_equipped: list[int] = []
        for slot_x in bad_slots:
            if _equip_ego_on_slot(slot_x, scale, cfg_obj):
                summary.ego_overrides += 1
                ego_equipped.append(slot_x)

        if debug_path is not None and ego_equipped:
            post_frame = _safe_color_screenshot(retries=2)
            _save_debug_jpeg(post_frame, debug_path / f"turn_{turn:02d}_post.jpg")

        summary.turn_logs.append(
            {
                "turn": turn,
                "wave": wave_str,
                "game_turn": game_turn_str,
                "bad_slots": bad_slots,
                "ego_equipped": ego_equipped,
            }
        )
        log.info(
            f"第 {summary.floor} 层极难战斗 Turn {turn} (wave={wave_str or '?'} game_turn={game_turn_str or '?'}): "
            f"bad_slots={bad_slots}, ego_equipped={ego_equipped}"
        )

        auto.input_handler.key_press("return")
        time.sleep(1.5)
        check_frame = _safe_color_screenshot(retries=1)
        if _detect_screen_phase(check_frame, scale) == "select":
            auto.input_handler.key_press("return")
        time.sleep(5.5)

    if advisor is not None and hasattr(advisor, "on_extreme_battle_finished"):
        advisor.on_extreme_battle_finished(
            floor=summary.floor,
            summary=summary.to_dict(),
            screenshot=last_frame,
        )
    return summary


__all__ = [
    "ExtremeBattleConfig",
    "ExtremeBattleSummary",
    "classify_clash_badge_bgr",
    "classify_slot_ribbon_bgr",
    "detect_ego_wheel_card_target",
    "run_extreme_battle",
    "slot_has_s3_glow",
]
