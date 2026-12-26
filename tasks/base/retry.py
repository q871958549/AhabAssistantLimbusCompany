import time

import psutil

from module.automation import auto
from module.config import cfg
from module.game_and_screen import screen
from module.logger import log
from module.platform_compat import IS_WINDOWS, get_isolated_x11_display, kill_pid
from utils.path_manager import path_manager
from utils.utils import check_game_running

_last_title_screen_tap_time = 0.0
_last_simulator_alive_check_time = 0.0
DEFAULT_TASK_STALL_TIMEOUT = 90
MIN_TASK_STALL_TIMEOUT = 30


def ensure_simulator_game_started() -> bool:
    """模拟器模式下确认游戏仍在前台，不在时尝试拉起游戏。"""
    global _last_simulator_alive_check_time
    if not cfg.simulator:
        return False

    now = time.time()
    if now - _last_simulator_alive_check_time < 5:
        return False
    _last_simulator_alive_check_time = now

    if cfg.simulator_type == 0 and IS_WINDOWS:
        from module.automation.input_handlers.simulator.mumu_control import (
            MumuControl,
        )

        connection_device = MumuControl.connection_device
    else:
        from module.automation.input_handlers.simulator.simulator_control import (
            SimulatorControl,
        )

        connection_device = SimulatorControl.connection_device

    if connection_device is None:
        return False

    if connection_device.check_game_alive():
        return False

    log.info("检测到游戏未运行或不在前台，尝试自动启动游戏")
    connection_device.start_game()
    auto.sleep(3)
    return True


def click_title_screen_safely() -> None:
    """标题页点击入口，避开账号、清缓存和中间弹窗区域。"""
    global _last_title_screen_tap_time
    if not cfg.simulator:
        auto.mouse_click_blank()
        return

    now = time.time()
    if now - _last_title_screen_tap_time < 15:
        return
    _last_title_screen_tap_time = now

    height = int(cfg.set_win_size or 1080)
    width = int(height * 16 / 9)
    tap_points = ((0.86, 0.80), (0.74, 0.83), (0.91, 0.58))
    index = int(now // 10) % len(tap_points)
    x_ratio, y_ratio = tap_points[index]
    auto.mouse_click(int(width * x_ratio), int(height * y_ratio))


def kill_game():
    """关闭游戏"""
    if cfg.simulator:
        if cfg.simulator_type == 0 and IS_WINDOWS:
            from module.automation.input_handlers.simulator.mumu_control import (
                MumuControl,
            )

            connection_device = MumuControl.connection_device
        else:
            from module.automation.input_handlers.simulator.simulator_control import (
                SimulatorControl,
            )

            connection_device = SimulatorControl.connection_device
        if connection_device is None:
            log.warning("模拟器连接当前不可用，跳过关闭游戏；后续初始化将重建连接")
            return
        connection_device.close_current_app()
        return
    # 通过窗口句柄/进程名关闭游戏进程（Windows 与 Linux 通用逻辑）
    pid = getattr(screen.handle, "pid", 0)
    if pid:
        kill_pid(pid)
    else:
        from module.platform_compat import kill_process_by_name

        kill_process_by_name(cfg.game_process_name)
    auto.sleep(10)
    wait_start = time.time()
    while True:
        auto.check_stop()
        game_running = False
        for proc in psutil.process_iter(["name"]):
            try:
                # 获取进程的可执行文件名（如 "notepad.exe"）
                proc_name = proc.info["name"]
                # 仅当遍历后找不到任何游戏进程时，才认为游戏已退出
                if proc_name and cfg.game_process_name.lower() in proc_name.lower():
                    game_running = True
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                # 忽略已终止、无权限或僵尸进程
                continue
        if not game_running:
            break
        if time.time() - wait_start > 30:
            log.warning("等待游戏进程退出超时(30s)，继续后续流程")
            break
        auto.sleep(1)


def get_task_stall_timeout() -> int:
    """读取页面卡死等待时间，并为异常配置提供安全下限。"""
    try:
        configured_timeout = int(cfg.get_value("task_stall_timeout", DEFAULT_TASK_STALL_TIMEOUT))
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_TASK_STALL_TIMEOUT
    return max(MIN_TASK_STALL_TIMEOUT, configured_timeout)


def check_times(start_time, timeout=None, logs=True):
    """检查是否卡死超时，若是则尝试关闭重启游戏"""
    if timeout is None:
        timeout = get_task_stall_timeout()
    now_time = time.time()
    if logs and int(now_time - start_time) > 9 and int(now_time - start_time) % 10 == 0:
        log.info(
            f"初始时间为{time.strftime('%H:%M:%S', time.localtime(start_time))}，"
            f"此刻时间为{time.strftime('%H:%M:%S', time.localtime(now_time))}，"
            f"已卡死{int(now_time - start_time)}秒"
        )
        auto.sleep(1)
    if now_time - start_time > timeout:
        if get_isolated_x11_display():
            log.warning(f"已卡死超过{timeout}秒，隔离显示模式下跳过杀进程重启，交由上层处理")
            return True
        log.info(f"已卡死超过{timeout}秒，尝试关闭重启游戏")
        kill_game()
        restart_game()
        return True
    else:
        return False


def _handle_retry_prompt() -> bool:
    """Inspect the current frame after the countdown was already ruled out."""
    # During theme/language discovery, matching at a lower threshold first
    # can change which template wins. Preserve the original order there.
    stable = (path_manager.current_theme is not None and path_manager.current_language is not None
              and get_isolated_x11_display() == ":2")
    if stable and not auto.find_element("base/retry.png", threshold=0.8):
        # A miss at .8 also excludes .9 on this frame. Message alone means
        # wait for the next screenshot, never click a different button.
        return bool(auto.find_element("base/try_again.png"))
    if auto.click_element("base/retry.png", threshold=0.9):
        auto.mouse_to_blank()
        return True
    if stable:
        return True  # Weak match. The next iteration gets a fresh frame.
    if (auto.find_element("base/retry_countdown.png")
            or auto.find_element("base/retry.png")
            or auto.find_element("base/try_again.png")):
        auto.click_element("base/retry.png", threshold=0.9)
        return True
    return False


def _clean_turn(frame) -> bool:
    """Use a recent, unchanged selection frame only to rule out a connection prompt."""
    if (get_isolated_x11_display() != ":2" or path_manager.current_theme is None
            or path_manager.current_language is None or getattr(frame, "mode", None) != "L"):
        return False

    width, height = frame.size
    if height < 720 or abs(width / height - 16 / 9) > .02:
        return False
    roi = tuple(round(v * height / 1440) for v in (1400, 980, 2450, 1380))

    def current(max_age):
        captured = auto.last_screenshot_time
        stamp = auto._latest_screenshot_monotonic
        return (frame is auto.screenshot is auto._latest_screenshot
                and stamp > 0 and 0 <= time.monotonic() - stamp <= max_age
                and 0 <= time.time() - captured <= max_age
                and max(auto.last_click_time, auto.get_restore_time() or 0) < captured)

    if not (current(.25) and auto.find_element("battle/turn_assets.png", model="clam")
            and auto.find_element("battle/win_rate_card.png", model="clam", threshold=.8, my_crop=roi)):
        return False
    if (auto.find_element("base/connecting_assets.png", threshold=.74)
            or auto.find_element("base/retry_countdown.png")
            or auto.find_element("base/retry.png", threshold=.8)
            or auto.find_element("base/try_again.png")
            or auto.find_element("base/clear_all_caches_assets.png", model="clam")
            or auto.find_element("base/only_option_assets.png", model="clam")):
        return False
    auto.check_stop()
    return current(.35)


def retry(*, battle_frame=None):
    """重试连接。仅首轮可用刚确认的选牌画面排除弹窗，实际重试始终重新截图。"""
    start_time = time.time()
    is_windows = not cfg.config.simulator
    if is_windows:
        saved_hwnd = screen.handle.hwnd
    while True:
        candidate, battle_frame = battle_frame, None
        auto.check_stop()
        if ensure_simulator_game_started():
            start_time = time.time()
            continue
        if is_windows and screen.handle.hwnd != saved_hwnd:
            # 句柄发生变化则重置初始时间, 以免误判卡死
            saved_hwnd = screen.handle.hwnd
            start_time = time.time()
            candidate = None
        if auto.get_restore_time() is not None:
            start_time = max(start_time, auto.get_restore_time())
        if check_times(start_time):
            return False
        if is_windows and candidate is not None and _clean_turn(candidate):
            return
        shot = auto.take_screenshot()
        if shot is None:
            continue
        if auto.find_element("base/connecting_assets.png", threshold=0.74):
            continue
        if position := auto.find_element("base/retry_countdown.png"):
            auto.sleep(5)
            auto.mouse_click(position[0], position[1], times=3)
            continue
        if _handle_retry_prompt():
            continue
        if auto.find_element("base/clear_all_caches_assets.png", model="clam"):
            if auto.click_element("base/update_confirm_assets.png"):
                continue
            click_title_screen_safely()
            continue
        if auto.find_element("base/only_option_assets.png", model="clam"):
            from module.perception.mirror_gate import MirrorMaintenanceError, detect_maintenance_modal_on_frame

            maint_msg = detect_maintenance_modal_on_frame(
                shot if shot is not None else getattr(auto, "screenshot", None)
            )
            auto.click_element("base/only_option_assets.png", model="clam")
            if maint_msg:
                log.warning(f"[Maintenance] 检测到维护弹窗（{maint_msg}），立即中止重试并交由调度层挂起")
                raise MirrorMaintenanceError(f"镜牢入口维护中：{maint_msg}")
            auto.sleep(5)
            if not check_game_running():
                log.debug("检测到游戏未运行，调用 init_game() 重新初始化")
                from tasks.base.script_task_scheme import init_game

                init_game()
            continue
        break


def restart_game():
    """重启游戏"""
    from tasks.base.back_init_menu import back_init_menu
    from tasks.base.script_task_scheme import init_game

    init_game()
    auto.sleep(3)
    back_init_menu()
