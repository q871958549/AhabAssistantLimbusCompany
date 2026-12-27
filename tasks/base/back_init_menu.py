from time import monotonic

import numpy as np

from module.automation import auto
from module.config import cfg as cfg  # Shared display settings exposed by this module.
from module.decorator.decorator import begin_and_finish_time_log
from module.logger import log
from module.navigation import ReturnPlan, is_return_action_allowed, plan_return_action
from module.ocr import ocr
from module.platform_compat import get_isolated_x11_display
from tasks.base import update_model_for_retry
from tasks.base.retry import click_title_screen_safely, ensure_simulator_game_started, get_task_stall_timeout, retry
from tasks.event import event_handling
from tasks.mirror.reward_card import get_reward_card

LOOP_COUNT = 30


def _is_real_image(shot) -> bool:
    if shot is None:
        return False
    if hasattr(shot, "convert") and hasattr(shot, "size"):
        return True
    return bool(hasattr(shot, "shape") and getattr(shot, "ndim", 0) >= 2 and getattr(shot, "size", 0) > 0)


def _observe_page_plan(auto_obj=None, ocr_obj=None) -> ReturnPlan | None:
    """Classify the current screenshot before any return click or Escape key."""
    target_auto = auto if auto_obj is None else auto_obj
    target_ocr = ocr if ocr_obj is None else ocr_obj
    shot = getattr(target_auto, "screenshot", None)
    if not _is_real_image(shot) or target_ocr is None:
        return None
    try:
        arr = np.asarray(shot.convert("RGB") if hasattr(shot, "convert") else shot)
        if arr.ndim < 2 or arr.size == 0:
            return None
        res = target_ocr.run(arr)
        raw_txts = getattr(res, "txts", None)
        if raw_txts is None:
            return None
        texts = [str(t).strip() for t in raw_txts if str(t).strip()]
    except Exception:
        return None
    if not texts:
        return None
    return plan_return_action(texts)


def safe_page_guard(auto_obj, ocr_obj, action: str) -> bool:
    """Return False when OCR confirms `action` is unsafe on the current page."""
    plan = _observe_page_plan(auto_obj, ocr_obj)
    if plan is None:
        return True
    allowed = is_return_action_allowed(plan.page, action, is_settings=plan.is_settings)
    if not allowed:
        log.warning(f"[PageNavGuard] skip {action} on page={plan.page} matched={plan.matched}")
    return allowed


def _click_template_in_region(target: str, region: tuple[float, float, float, float]) -> bool:
    pos = auto.find_element(target, take_screenshot=False)
    shot = getattr(auto, "screenshot", None)
    if not pos or len(pos) < 2 or not _is_real_image(shot):
        return False
    if hasattr(shot, "shape") and getattr(shot, "ndim", 0) >= 2:
        height, width = int(shot.shape[0]), int(shot.shape[1])
    else:
        width, height = shot.size
    px, py = int(pos[0]), int(pos[1])
    x0, y0, x1, y1 = region
    if not (x0 * width <= px <= x1 * width and y0 * height <= py <= y1 * height):
        return False
    auto.mouse_click(px, py)
    return True


def _mirror_save_button(shot) -> tuple[int, int] | None:
    """Only the labelled save-and-return dialog may take us back to the lobby."""
    if not hasattr(shot, "crop") or not shot.height or abs(shot.width / shot.height - 16 / 9) > .02:
        return None
    scale = shot.height / 1440

    def labels(rect, expected):
        left, top, right, bottom = (round(v * scale) for v in rect)
        result = ocr.run(shot.crop((left, top, right, bottom)).convert("L"))
        # Low-confidence fragments from the dialog frame (e.g. "EOL" at .76) are
        # not labels; every expected label must still read at >= .90 below.
        kept = [(t, s, b) for t, s, b in zip(result.txts, result.scores, result.boxes, strict=True)
                if float(s) >= .85]
        texts = ["".join(t.split()).replace("?", "？") for t, _, _ in kept]
        if texts != [name for name, _, _ in expected]:
            return None
        shift = None
        for (_, cx, cy), (_, score, box) in zip(expected, kept, strict=True):
            points = np.asarray(box, dtype=float)
            if not .90 <= float(score) <= 1 or points.shape != (4, 2) or not np.isfinite(points).all():
                return None
            x, y = points.mean(axis=0) + (left, top)
            # The whole dialog may sit up to 80px higher or lower between client
            # builds; every label must share the same vertical shift.
            dy = y / scale - cy
            shift = dy if shift is None else shift
            if abs(x / scale - cx) > 65 or abs(dy) > 80 or abs(dy - shift) > 25:
                return None
        return round(float(x)), round(float(y))

    try:
        if not labels((968, 164, 1592, 300), [("暂停探索", 1280, 230)]):
            return None
        return labels((774, 456, 1786, 1112), [
            ("要保存探索进度", 1280, 717), ("并回到主菜单吗？", 1280, 778),
            ("取消", 1072, 1037), ("确认", 1556, 1037),
        ])
    except (AttributeError, TypeError, ValueError, RuntimeError, OverflowError):
        return None


def handle_mirror_save_prompt(controller, *, requested: bool = False) -> bool | None:
    """None means no prompt. False means stop recovery without any fallback input."""
    # Both tick icons also appear when ending a run without rewards. They
    # can miss the actual save dialog, so always check after a return request.
    if not (requested or controller.find_element("mirror/road_in_mir/towindow&forfeit_confirm_assets.png")
            or controller.find_element("mirror/claim_reward/claim_rewards_confirm_assets.png")):
        return None
    first = _mirror_save_button(getattr(controller, "screenshot", None))
    second = _mirror_save_button(controller.take_screenshot()) if first else None
    if not second or not np.allclose(first, second, atol=5, rtol=0):
        log.warning("[Mirror] 未核实保存探索进度弹窗，停止返回大厅")
        return False
    controller.mouse_click(*second)
    return True


def dismiss_battle_defeat_modal() -> bool:
    """检测并收尾战斗全灭(DEFEAT)弹窗，优先选择中间返回关卡入场界面/重试关卡。"""
    if auto.find_element("battle/dead_all.png") and auto.find_element("battle/dead_all_confirm_assets.png"):
        dead_select = auto.find_element("battle/dead_all.png", find_type="image_with_multiple_targets")
        if isinstance(dead_select, (list, tuple)) and len(dead_select) == 3:
            dead_select = sorted(dead_select, key=lambda pt: pt[1])
            auto.mouse_click(dead_select[1][0], dead_select[1][1])
            auto.click_element("battle/dead_all_confirm_assets.png", take_screenshot=True)
            auto.sleep(1)
            return True

    shot = getattr(auto, "screenshot", None)
    if shot is None:
        take_fn = getattr(auto, "take_screenshot", None)
        if callable(take_fn):
            shot = take_fn()
    if shot is None:
        return False

    buttons = defeat_retry_controls(shot)
    if buttons is None:
        return False
    retry_pos, confirm_pos = buttons
    auto.mouse_click(*retry_pos)
    auto.sleep(0.45)
    if defeat_retry_controls(auto.take_screenshot()) != buttons:
        return False
    auto.mouse_click(*confirm_pos)
    auto.sleep(1.5)
    log.info("[DefeatModal] 已核实全灭弹窗，点击重试并确认")
    return True


def defeat_retry_controls(shot):
    """Only accept the labelled retry option and the single matching confirm."""
    from module.perception.mirror_gate import defeat_retry_controls as _defeat_retry_controls

    return _defeat_retry_controls(shot, ocr_runner=ocr)


from module.expert.battle_hooks import register_battle_hooks as _register_battle_hooks  # noqa: E402

_register_battle_hooks(on_defeat_retry_controls=lambda shot: defeat_retry_controls(shot))

def _handle_patch_or_download_overlay_ocr(
    p_txts: list[str],
    p_boxes: list,
    width: int,
    height: int,
) -> str:
    """识别返回主界面过程中的客户端版本过旧、资源确认弹窗与包体下载中状态。"""
    joined = " ".join(p_txts)
    low = joined.lower()
    if (
        "当前游戏客户端不是最新版本" in joined
        or "请更新客户端" in joined
        or ("client" in low and "latest version" in low)
    ):
        log.warning("检测到客户端版本过旧弹窗，需先完成 Steam 更新，中止返回主界面")
        return "outdated_client"
    if "downloading update" in low or "正在下载" in joined or ("mb/s" in low and "%" in joined):
        return "downloading"
    if (
        "需要下载" in joined
        or "下载追加" in joined
        or ("下载" in joined and "数据" in joined)
        or ("download" in low and "gb" in low)
    ) and ("放弃" not in joined and "abandon" not in low):
        for t_item, b_item in zip(p_txts, p_boxes):
            if str(t_item).strip() not in ("确认", "确定", "Confirm", "OK"):
                continue
            try:
                cx_b = int(round(sum(float(p[0]) for p in b_item) / len(b_item)))
                cy_b = int(round(sum(float(p[1]) for p in b_item) / len(b_item)))
            except Exception:
                continue
            if cy_b < 0.90 * height:
                auto.mouse_click(cx_b, cy_b)
                auto.sleep(1.5)
                log.info(f"检测到热更新资源下载确认弹窗，已点击「{t_item}」({cx_b},{cy_b})")
                return "confirm_download"
    return "none"


def _dismiss_settings_menu_ocr(shot) -> bool:
    """检测大厅中央「设置」弹窗并优先点击「返回」，防止返回大厅误把设置弹窗当正常大厅或用 ESC 反复开关。"""
    if shot is None:
        return False
    rgb_img = shot.convert("RGB") if hasattr(shot, "convert") else shot
    arr = np.asarray(rgb_img)
    if arr.ndim < 2 or arr.size == 0:
        return False
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = int(w * 0.28), int(h * 0.22), int(w * 0.72), int(h * 0.78)
    if x2 <= x1 or y2 <= y1:
        return False
    res = ocr.run(arr[y1:y2, x1:x2])
    txts_raw = getattr(res, "txts", None)
    boxes_raw = getattr(res, "boxes", None)
    txts = [str(t).strip() for t in txts_raw] if txts_raw is not None else []
    boxes = list(boxes_raw) if boxes_raw is not None else []
    joined = " ".join(txts)
    low = joined.lower()
    is_settings = (
        "退出游戏" in joined and any(k in joined for k in ("PC快捷键", "输入兑换码", "返回", "设置"))
    ) or (
        "exit game" in low and any(k in low for k in ("shortcut", "redeem", "return", "settings"))
    )
    if not is_settings:
        return False

    clicked = False
    for t_item, b_item in zip(txts, boxes):
        t_clean = t_item.strip()
        if t_clean in ("返回", "Return", "Back") or t_clean.lower() in ("return", "back"):
            try:
                cx_b = int(round(sum(float(p[0]) for p in b_item) / len(b_item)))
                cy_b = int(round(sum(float(p[1]) for p in b_item) / len(b_item)))
            except Exception:
                continue
            auto.mouse_click(x1 + cx_b, y1 + cy_b)
            clicked = True
            break
    if not clicked:
        auto.key_press("esc")
    auto.sleep(0.6)
    log.info("检测到主界面设置弹窗，已关闭返回大厅")
    return True


@begin_and_finish_time_log(task_name="返回主界面")
def _click_ocr_text_in_region(target_text: str, region: tuple[float, float, float, float]) -> bool:
    shot = getattr(auto, "screenshot", None)
    if shot is None:
        return False
    arr = np.asarray(shot.convert("RGB")) if hasattr(shot, "convert") else np.asarray(shot)
    if arr.ndim < 2 or arr.size == 0:
        return False
    h, w = arr.shape[:2]
    x0 = max(0, int(round(region[0] * w)))
    y0 = max(0, int(round(region[1] * h)))
    x1 = min(w, int(round(region[2] * w)))
    y1 = min(h, int(round(region[3] * h)))
    if x1 <= x0 or y1 <= y0:
        return False
    res = ocr.run(arr[y0:y1, x0:x1])
    txts_raw = getattr(res, "txts", None)
    boxes_raw = getattr(res, "boxes", None)
    if txts_raw is None or boxes_raw is None:
        return False
    for txt, box in zip(list(txts_raw), list(boxes_raw)):
        if target_text not in str(txt).replace(" ", ""):
            continue
        pts = np.asarray(box, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
            continue
        mx, my = pts.mean(axis=0)
        auto.mouse_click(int(round(x0 + mx)), int(round(y0 + my)))
        return True
    return False


def back_init_menu(*, allow_restart: bool = True, preserve_mirror_checks: bool = False):
    loop_count = LOOP_COUNT
    recovery_started_at = monotonic()
    recovery_timeout = get_task_stall_timeout()
    ego_gift_consecutive_count = 0
    save_requested = False
    auto.model = "clam"
    while True:
        auto.check_stop()
        find_fn = getattr(auto, "find_element", None)
        if (not allow_restart or get_isolated_x11_display()) and callable(find_fn) and find_fn(
            "mirror/road_in_mir/acquire_ego_gift_card.png", threshold=0.68
        ):
            ego_gift_consecutive_count += 1
            if ego_gift_consecutive_count >= 3:
                log.warning("[BackInitMenu] 检测到镜牢饰品/苦难页锁死ESC，提前返回False交由上层原地续跑")
                return False
        else:
            ego_gift_consecutive_count = 0

        # 次数只用于升级识别模式，重启由实际等待时间决定。
        loop_count = max(0, loop_count - 1)
        update_model_for_retry(loop_count, normal_at=20, aggressive_at=10)
        if monotonic() - recovery_started_at >= recovery_timeout:
            if not allow_restart or get_isolated_x11_display():
                log.warning("无法返回主界面，隔离模式或禁用内部重启配置已跳过杀进程重启，返回失败")
                return False
            from tasks.base.retry import kill_game, restart_game

            log.error(f"返回主界面等待超过{recovery_timeout}秒，尝试重启游戏")
            kill_game()
            restart_game()
            recovery_started_at = monotonic()
            loop_count = LOOP_COUNT
            auto.model = "clam"
            auto.sleep(1)
            continue
        if ensure_simulator_game_started():
            recovery_started_at = monotonic()
            continue
        if retry() is False:
            return False

        save_click = handle_mirror_save_prompt(auto, requested=save_requested)
        if save_click is False:
            return False
        if save_click:
            save_requested = False
            auto.sleep(.8)
            continue

        # The mirror controller can re-dispatch this event. Escape would just
        # toggle the dungeon pause overlay until the lobby recovery deadline.
        if preserve_mirror_checks and event_handling.pending_sinner_check(auto):
            auto.sleep(0.3)
            if auto.take_screenshot() is not None and event_handling.pending_sinner_check(auto):
                log.info("[BackInitMenu] 仍在选择判定罪人，交回镜牢事件处理")
                return False
            continue
        if preserve_mirror_checks and event_handling.check_continue_visible(auto):
            log.info("[BackInitMenu] 已确认判定结果，交回镜牢事件处理")
            return False
        if preserve_mirror_checks and event_handling.choices_visible(auto):
            log.info("[BackInitMenu] 选项已经出现，交回镜牢事件处理")
            return False

        page_plan = _observe_page_plan(auto, ocr)
        if page_plan is not None:
            if page_plan.page == "lobby":
                log.info("[PageNavGuard] 已确认大厅，直接完成返回")
                return True
            if page_plan.page == "danger" and not page_plan.is_settings:
                log.warning(f"[PageNavGuard] 检测到危险弹窗 {page_plan.matched}，停止自动返回")
                return False
            if page_plan.page == "event_popup":
                if _click_template_in_region("home/event_close_x_assets.png", (0.8, 0.1, 0.98, 0.35)):
                    auto.sleep(0.8)
                    continue
                log.warning("[PageNavGuard] 检测到活动签到弹窗但未命中右上角X，停止以免误点")
                return False
            if page_plan.page in ("sinners", "drive_menu"):
                if auto.find_element("home/window_assets.png") and auto.click_element("home/window_assets.png"):
                    auto.sleep(0.6)
                    continue
                log.warning(f"[PageNavGuard] {page_plan.page} 页未找到底栏玻璃窗，跳过误点与ESC")
                continue
            if page_plan.page == "mail_modal":
                if auto.click_element("mail/close_assets.png", model="normal") or _click_ocr_text_in_region(
                    "关闭", (0.50, 0.68, 0.72, 0.85)
                ):
                    auto.sleep(0.6)
                    continue
                log.warning("[PageNavGuard] 邮箱弹窗未找到关闭按钮，跳过误点与ESC")
                continue
            if page_plan.page == "identity_list":
                if _click_template_in_region("home/back_list_assets.png", (0.0, 0.0, 0.25, 0.2)):
                    auto.sleep(0.6)
                    continue
                log.warning("[PageNavGuard] 全人格列表页未命中专用返回按钮，跳过ESC")
                continue

        if (page_plan is None or page_plan.allow_window) and auto.find_element("home/window_assets.png"):
            if _dismiss_settings_menu_ocr(getattr(auto, "screenshot", None)):
                continue
            if auto.click_element("home/window_assets.png") and auto.find_element("home/mail_assets.png", model="normal"):
                return True

        if auto.find_element("base/notification_close_assets.png"):
            if not allow_restart or get_isolated_x11_display():
                log.warning("检测到维护或系统弹窗提示，隔离模式或禁用内部重启配置已跳过杀进程重启，返回失败")
                return False
            from datetime import datetime
            from zoneinfo import ZoneInfo

            from tasks.base.retry import kill_game, restart_game
            from utils.utils import get_day_of_week

            kill_game()
            if get_day_of_week() == 4:
                seoul_tz = ZoneInfo("Asia/Seoul")
                now_time = datetime.now(seoul_tz)
                today_10am = now_time.replace(hour=10, minute=0, second=0, microsecond=0)
                today_12pm = now_time.replace(hour=12, minute=0, second=0, microsecond=0)

                if today_10am <= now_time <= today_12pm:
                    time_remaining = today_12pm - now_time
                    total_seconds = int(time_remaining.total_seconds())
                    msg = f"当前时间为Limbus周常维护时间，距离正常维护时间结束还有{total_seconds}秒，脚本程序将暂停同样时间"
                    log.info(msg)
                    auto.sleep(total_seconds)
            if not allow_restart:
                log.warning("检测到维护提示且本次调用禁用内部重启，返回失败")
                return False
            restart_game()
            recovery_started_at = monotonic()
            loop_count = LOOP_COUNT
            continue

        if (page_plan is None or page_plan.allow_to_window) and auto.click_element(
            "mirror/road_in_mir/to_window_assets.png", threshold=0.75
        ):
            save_requested = True
            continue
        if loop_count % 3 == 0 and getattr(auto, "screenshot", None) is not None:
            pause_shot = auto.screenshot
            pause_arr = (
                np.asarray(pause_shot.convert("RGB"))
                if hasattr(pause_shot, "convert")
                else np.asarray(pause_shot)
            )
            if pause_arr.ndim >= 2 and pause_arr.size > 0:
                pause_res = ocr.run(pause_arr)
                p_txts_raw = getattr(pause_res, "txts", None)
                p_boxes_raw = getattr(pause_res, "boxes", None)
                p_txts = [str(t).strip() for t in p_txts_raw] if p_txts_raw is not None else []
                p_boxes = list(p_boxes_raw) if p_boxes_raw is not None else []
                p_joined = " ".join(p_txts)
                patch_state = _handle_patch_or_download_overlay_ocr(
                    p_txts,
                    p_boxes,
                    int(pause_arr.shape[1]),
                    int(pause_arr.shape[0]),
                )
                if patch_state == "outdated_client":
                    return False
                if patch_state == "downloading":
                    recovery_started_at = monotonic()
                    loop_count = LOOP_COUNT
                    auto.sleep(2.0)
                    continue
                if patch_state == "confirm_download":
                    recovery_started_at = monotonic()
                    loop_count = LOOP_COUNT
                    continue
                if "迷宫进度" in p_joined or "Dungeon Progress" in p_joined:
                    clicked_win = False
                    for t_item, b_item in zip(p_txts, p_boxes):
                        if any(k in t_item for k in ("返回玻璃", "返回主", "Window")):
                            try:
                                cx_b = int(round(sum(float(p[0]) for p in b_item) / len(b_item)))
                                cy_b = int(round(sum(float(p[1]) for p in b_item) / len(b_item)))
                                auto.mouse_click(cx_b, cy_b)
                                auto.sleep(0.8)
                                clicked_win = True
                                break
                            except Exception:
                                continue
                    if clicked_win:
                        save_requested = True
                        continue
        if auto.find_element("mirror/road_in_mir/legend_assets.png"):
            auto.click_element("mirror/road_in_mir/setting_assets.png")
            continue

        if auto.find_element("mirror/road_in_mir/select_encounter_reward_card_assets.png"):
            get_reward_card()

        if dismiss_battle_defeat_modal():
            continue

        # 在剧情中
        if auto.click_element("scenes/story_skip_confirm_assets.png"):
            continue
        if auto.click_element("scenes/story_skip_assets.png"):
            continue
        if auto.click_element("scenes/story_meun_assets.png"):
            continue

        # 等待加载情况
        if auto.find_element("base/waiting_assets.png") or auto.find_element("base/waiting_2_assets.png"):
            continue

        # 左上角有后退键
        if (page_plan is None or page_plan.allow_back_template) and (
            auto.click_element("home/back_assets.png") or auto.click_element("home/back2_assets.png")
        ):
            continue
        if page_plan is not None and not page_plan.allow_back_template:
            log.debug(f"[PageNavGuard] skip click_back_template on page={page_plan.page}")

        # Lobby recovery has no authority to abandon a mirror battle.
        if preserve_mirror_checks and auto.find_element("battle/setting_assets.png"):
            return False
        if not preserve_mirror_checks and auto.click_element("battle/setting_assets.png"):
            auto.sleep(1)
            auto.click_element("battle/give_up_assets.png", take_screenshot=True)
            auto.click_element("battle/normal_give_up_assets.png")
            continue

        # 周年活动弹出的窗口
        if auto.click_element("home/close_anniversary_event_assets.png"):
            continue

        # 在刚进入游戏界面时
        if auto.find_element("base/clear_all_caches_assets.png", model="clam"):
            if auto.click_element("base/update_confirm_assets.png"):
                continue
            click_title_screen_safely()
            loop_count = LOOP_COUNT
            continue

        if auto.click_element("base/only_option_assets.png", model="clam"):
            continue

        if auto.find_element("home/drive_assets.png", model="normal"):
            if _dismiss_settings_menu_ocr(getattr(auto, "screenshot", None)):
                continue
            auto.mouse_click_blank()
            continue

        was_event = preserve_mirror_checks and auto.find_element("event/skip_assets.png", threshold=.81, model="clam")
        auto.mouse_click_blank()
        if was_event:
            # The existing blank click can reveal the check. Do not cover it
            # with Escape before the next iteration confirms it a second time.
            for _ in range(4):
                auto.sleep(.65)
                if auto.take_screenshot() is None:
                    break
                if (event_handling.pending_sinner_check(auto) or event_handling.check_continue_visible(auto)
                        or event_handling.choices_visible(auto)):
                    break
                if not auto.find_element("event/skip_assets.png", threshold=.81, model="clam"):
                    break
            else:
                if page_plan is None or page_plan.allow_esc:
                    auto.key_press("esc")
                else:
                    log.warning(f"[PageNavGuard] skip press_esc on page={page_plan.page}")
            continue
        if page_plan is None or page_plan.allow_esc:
            auto.key_press("esc")
        else:
            log.warning(f"[PageNavGuard] skip press_esc on page={page_plan.page}")
