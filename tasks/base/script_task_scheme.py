import ctypes
import random
import threading
from datetime import datetime
from threading import Event
from time import time

from playsound3 import playsound
from PySide6.QtCore import QT_TRANSLATE_NOOP, QMutex, QThread

from app import mediator
from app.windows_toast import TemplateToast, send_toast
from module.automation import auto
from module.config import TeamSetting, cfg
from module.decorator.decorator import begin_and_finish_time_log
from module.game_and_screen import game_process, screen
from module.logger import log
from module.my_error.my_error import (
    ScriptStopInterrupt,
    backMainWinError,
    cannotOperateGameError,
    netWorkUnstableError,
    notWaitError,
    unableToFindTeamError,
    unexpectNumError,
    userStopError,
    withOutAdminError,
    withOutGameWinError,
    withOutPicError,
)
from module.platform_compat import IS_LINUX, IS_WINDOWS
from module.system_actions import (
    apply_power_keep_awake,
    execute_after_completion,
    get_after_completion_config,
)
from tasks.base.back_init_menu import back_init_menu
from tasks.base.make_enkephalin_module import (
    lunacy_to_enkephalin,
    make_enkephalin_module,
)
from tasks.base.retry_monitor import retry_monitor
from tasks.battle import battle
from tasks.daily.get_prize import get_mail_prize, get_pass_prize
from tasks.daily.luxcavation import EXP_luxcavation, query_thread_daily_bonus, thread_luxcavation
from tasks.mirror.mirror import Mirror
from tasks.teams.team_formation import (
    dismiss_no_sinner_popup,
    ensure_daily_team_formation,
    resolve_daily_sinner_order,
    select_battle_team,
    team_formation,
)
from utils.path_manager import path_manager
from utils.utils import calculate_the_teams, check_hard_mirror_time, get_day_of_week


def _enter_daily_battle(team: int) -> bool:
    """进入日常战斗前检查是否已编队；未编队时自动编队，并在开战弹窗兜底重试一次。"""
    ensure_daily_team_formation(team)
    if battle.to_battle() is False:
        return False
    if dismiss_no_sinner_popup(take_screenshot=False):
        log.warning("点击开始战斗后仍弹出未编队提示，自动补编队并重试开战")
        sinner_order, _ = resolve_daily_sinner_order(team)
        team_formation(sinner_order, clear_first=False)
        if battle.to_battle() is False:
            return False
    return True


@begin_and_finish_time_log(task_name="一次经验本")
# 一次经验本的过程
def onetime_EXP_process(combat_count: int = 1):
    if cfg.targeted_teaming_EXP:
        team = cfg.get_value(f"EXP_day_{calculate_the_teams()}")
    else:
        team = cfg.daily_teams
    if EXP_luxcavation(combat_count) is False:
        return False
    select_battle_team(team)
    if _enter_daily_battle(team) is False:
        return False
    battle.fight(combat_count=combat_count)
    back_init_menu()
    make_enkephalin_module()


@begin_and_finish_time_log(task_name="一次纽本")
# 一次纽本的过程
def onetime_thread_process(combat_count: int = 1):
    if cfg.targeted_teaming_thread:
        team = cfg.get_value(f"thread_day_{get_day_of_week()}")
    else:
        team = cfg.daily_teams
    if thread_luxcavation(combat_count) is False:
        return False
    select_battle_team(team)
    if _enter_daily_battle(team) is False:
        return False
    battle.fight(combat_count=combat_count)
    back_init_menu()
    make_enkephalin_module()


@begin_and_finish_time_log(task_name="一次镜牢")
# 一次镜牢的过程
def onetime_mir_process(team_setting: TeamSetting, team_num: int):
    # 实时检查是否需要切换到困难镜牢
    if cfg.auto_hard_mirror and check_hard_mirror_time():
        log.info("检测到新的困牢周期，实时切换困难镜牢，设置困牢次数为3")
        cfg.set_value("last_auto_change", datetime.now().timestamp())
        cfg.set_value("hard_mirror", True)
        cfg.set_value("hard_mirror_chance", 3)

    # 进行一次镜牢
    try:
        mirror_adventure = Mirror(team_setting, team_num)
        if mirror_adventure.run():
            del mirror_adventure
            mirror_adventure = None
            back_init_menu()
            make_enkephalin_module()
            return True
        else:
            return False
    except Exception as e:
        log.exception(f"镜牢行动出错: {e}")
        return False


def to_get_reward():
    if not (cfg.claim_mission_rewards or cfg.claim_battle_pass_rewards or cfg.claim_mail_rewards):
        return True
    if back_init_menu() is False:
        return False
    if cfg.claim_mission_rewards or cfg.claim_battle_pass_rewards:
        if not get_pass_prize(claim_missions=cfg.claim_mission_rewards, claim_rewards=cfg.claim_battle_pass_rewards):
            return False
        if back_init_menu() is False:
            return False
    if cfg.claim_mail_rewards:
        claimed = get_mail_prize()
        return back_init_menu() is not False and claimed is not False
    return True


def init_game():
    log.debug("初始化游戏")
    if cfg.simulator:
        if cfg.simulator_type == 0 and IS_WINDOWS:
            mumu_instance_number = 0
            if cfg.simulator_port == 0 and cfg.mumu_instance_number == -1:
                log.info("未设置模拟器端口或实例编号，使用默认mumu模拟器")
            elif cfg.simulator_port != 0:
                if cfg.simulator_port == 16384 or (cfg.simulator_port - 16384) % 32 == 0:
                    mumu_instance_number = 0 if cfg.simulator_port == 16384 else (cfg.simulator_port - 16384) // 32
                    log.debug(f"使用mumu模拟器实例号为 {mumu_instance_number}")
                else:
                    log.info("设置的模拟器端口非常用默认端口，使用默认mumu模拟器")
            elif cfg.mumu_instance_number != -1:
                mumu_instance_number = cfg.mumu_instance_number
            log.debug(
                f"init_game: 模拟器类型=Mumu, 实例编号={mumu_instance_number}, "
                f"simulator_port={cfg.simulator_port}, mumu_instance_number={cfg.mumu_instance_number}"
            )
            from module.automation.input_handlers.simulator.mumu_control import (
                MumuControl,
            )

            MumuControl(instance_number=mumu_instance_number)
        else:
            from module.automation.input_handlers.simulator.simulator_control import (
                SimulatorControl,
            )

            # 启动时先清理旧连接
            SimulatorControl.clean_connect()
            SimulatorControl()
    auto.init_input()
    if cfg.simulator:
        if cfg.simulator_type == 0 and IS_WINDOWS:
            from module.automation.input_handlers.simulator.mumu_control import (
                MumuControl,
            )

            MumuControl.connection_device.start_game()
        else:
            from module.automation.input_handlers.simulator.simulator_control import (
                SimulatorControl,
            )

            SimulatorControl.connection_device.start_game()
    else:
        if IS_LINUX:
            # Linux/Proton 的启动链可能在数秒后才出现进程；由
            # screen.init_handle() 统一负责首次启动，避免这里先启动一次、
            # init_handle() 再因暂时看不到进程而重复拉起 Steam。
            while not screen.init_handle():
                auto.sleep(10)
            auto.prepare_input()
            if cfg.set_windows:
                screen.set_win()
            return
        game_process.start_game()
        while not screen.init_handle():
            auto.sleep(10)
        if cfg.set_windows:
            screen.set_win()


def _warn_if_game_monitor_hdr_enabled() -> None:
    if not IS_WINDOWS or cfg.simulator or not bool(cfg.get_value("experimental_hdr_warning", True)):
        return

    import win32api
    import win32con

    from module.game_and_screen.hdr import get_monitor_hdr_info

    hwnd = screen.handle.hwnd
    if not hwnd:
        log.warning("游戏窗口句柄无效，跳过 HDR 检测")
        return

    try:
        hmonitor = win32api.MonitorFromWindow(
            hwnd,
            win32con.MONITOR_DEFAULTTONEAREST,
        )
        info = get_monitor_hdr_info(int(hmonitor))
    except Exception as exc:
        log.warning(f"检测游戏显示器 HDR 状态失败: {exc}")
        return

    if info is None or not info.hdr_enabled:
        return

    acknowledged = Event()
    log.warning("检测到游戏所在显示器已开启 HDR，可能导致图像识别问题")
    mediator.hdr_warning.emit(acknowledged)
    acknowledged.wait()


def Resonate_with_Ahab():
    random_number = random.randint(1, 4)
    playsound(f"assets/audio/This_is_all_your_fault_{random_number}.mp3", block=False)


def _get_game_rendering_scale() -> int | None:
    """读取非模拟器模式下 Limbus 的渲染比例设置。"""
    if not IS_WINDOWS:
        return None
    try:
        import json
        import winreg

        root = winreg.HKEY_CURRENT_USER
        sub_key = r"Software\ProjectMoon\LimbusCompany"
        value_name = "LocalSave.LocalGameOptionData_h467498167"
        with winreg.OpenKey(root, sub_key, 0, winreg.KEY_READ) as key:
            raw_data, reg_type = winreg.QueryValueEx(key, value_name)

        if reg_type != winreg.REG_BINARY:
            log.debug(f"游戏设置注册表值类型为 {reg_type}，预期为 REG_BINARY")
            return None

        json_str = raw_data.rstrip(b"\x00").decode("utf-8")
        game_config = json.loads(json_str)
        return game_config.get("_renderingScale")
    except FileNotFoundError:
        log.debug(r"游戏设置注册表路径不存在: HKEY_CURRENT_USER\Software\ProjectMoon\LimbusCompany")
    except PermissionError:
        log.debug("读取游戏设置注册表时权限不足")
    except Exception as e:
        log.debug(f"读取游戏渲染比例失败: {e}")
    return None


def _batch_combat(process_fn, times, max_times):
    """按 max_times 分批执行战斗"""
    if times <= 0:
        return
    if times > max_times:
        once = max_times
        total = times // max_times
        last = times % max_times
    else:
        once = times
        total = 0
        last = times
    for _ in range(total):
        process_fn(once)
    if last > 0:
        process_fn(last)


def _single_combat_run(exp_times, thread_times):
    for _ in range(exp_times):
        onetime_EXP_process()
    for _ in range(thread_times):
        onetime_thread_process()


def resolve_daily_luxcavation_counts(exp_times: int, thread_times: int) -> tuple[int, int]:
    """根据纺锤本每日加成剩余次数调整纽本次数，并决定是否跳过前置经验本。"""
    exp_times = max(0, exp_times)
    thread_times = max(0, thread_times)
    if thread_times <= 0:
        return exp_times, 0
    bonus = query_thread_daily_bonus()
    if bonus is None:
        return exp_times, thread_times
    remaining_bonus, total_bonus = bonus
    if remaining_bonus <= 0:
        log.info(f"纺锤本今日每日加成已用完 (0/{total_bonus})，跳过经验本与纽本")
        return 0, 0
    if remaining_bonus < total_bonus and exp_times > 0:
        log.info(f"检测到纺锤本今日剩余每日加成 {remaining_bonus}/{total_bonus}（已刷过前置日常），跳过经验本")
        exp_times = 0
    if thread_times > remaining_bonus:
        log.info(f"纺锤本按剩余每日加成调整次数: {thread_times} -> {remaining_bonus}")
        thread_times = remaining_bonus
    return exp_times, thread_times


def _convert_post_daily_stamina() -> None:
    """每日采光（经验本/纺锤本）结束后补做一次零狂气自然体力压饼，消化升级回满的溢出体力。"""
    back_init_menu()
    try:
        make_enkephalin_module(cancel=True, skip=False, task_name="日常后补压饼")
    except TypeError:
        # 兼容单测中无参 make_enkephalin_module stub
        make_enkephalin_module()


def Daily_task_wrapper(get_reward=None, *, convert_after=True):
    def wrapper():
        back_init_menu()
        make_enkephalin_module()
        exp_times = cfg.set_EXP_count
        if get_reward and get_reward == "EXP":
            exp_times -= 1
        thread_times = cfg.set_thread_count
        if get_reward and get_reward == "thread":
            thread_times -= 1
        had_planned_runs = exp_times > 0 or thread_times > 0
        exp_times, thread_times = resolve_daily_luxcavation_counts(exp_times, thread_times)
        if had_planned_runs and exp_times == 0 and thread_times == 0:
            back_init_menu()
            return
        if cfg.config.use_continuous_combat:
            configured = getattr(cfg, "use_continuous_combat_select", 1)
            # 选项值为 1 表示按设定日常次数自动合并（单场上限 10 次）
            max_times = 10 if configured <= 1 else configured
            _batch_combat(onetime_EXP_process, exp_times, max_times)
            _batch_combat(onetime_thread_process, thread_times, max_times)
        else:
            _single_combat_run(exp_times, thread_times)
        if convert_after and (exp_times > 0 or thread_times > 0):
            _convert_post_daily_stamina()

    return wrapper


def build_script_task_plan(get_reward=None) -> list:
    """编排单次脚本任务执行顺序：狂气换体 -> 日常任务 -> 领取奖励 -> 坐牢镜牢。

    先执行狂气换体（同步合成脑啡肽模块），再执行日常刷本，最后统一领取奖励，
    可避免日常缺饼，并确保“制作脑啡肽模块1次”等通行证任务在领奖前已完成、不漏领。
    """
    task_list = []
    if cfg.buy_enkephalin:
        task_list.append(Buy_enkephalin)
    if cfg.daily_task:
        task_list.append(Daily_task_wrapper(get_reward=get_reward))
    if cfg.get_reward:
        task_list.append(to_get_reward)
    if cfg.mirror:
        task_list.append(Mirror_task)
    return task_list


def Buy_enkephalin():
    times = cfg.set_lunacy_to_enkephalin
    back_init_menu()
    lunacy_to_enkephalin(times=times)


def Mirror_task():
    # 判断执行镜牢任务的次数
    mir_times = cfg.set_mirror_count
    if cfg.infinite_dungeons:
        mir_times = 9999
    if cfg.save_rewards and cfg.hard_mirror:
        mir_times = 1
        log.info("启用了保存困牢奖励，将只执行一次困牢，并且不结算")
    finish_times = 0
    mediator.mirror_signal.emit(0, mir_times)
    cfg.normalize_and_sync_team_state(persist=False)
    # 开始执行镜牢任务
    while mir_times > 0:
        # 检测配置的队伍能否顺利执行
        useful = False
        hard = bool(cfg.hard_mirror)
        teams_be_select = cfg.get_value("teams_be_select")
        for index in (i for i, t in enumerate(teams_be_select) if t is True):
            team_setting = cfg.config.teams[f"{index + 1}"]
            if team_setting.fixed_team_use is False:
                useful = True
                break
            if team_setting.fixed_team_use_select == 1 and hard is False:
                useful = True
                break
            if team_setting.fixed_team_use_select == 0 and hard is True:
                useful = True
                break
        if useful is False:
            break

        if not cfg.teams_active_queue:
            break

        team_num = cfg.teams_active_queue[0]
        team_setting = cfg.config.teams[f"{team_num}"]
        # 如果该队伍固定了用途，且用途不符合当前情况，将队首队伍轮转到队尾
        if team_setting.fixed_team_use:
            if (team_setting.fixed_team_use_select == 0 and not cfg.hard_mirror) or (
                team_setting.fixed_team_use_select == 1 and cfg.hard_mirror
            ):
                cfg.rotate_team_queue()
                continue
        # 执行一次镜牢任务，根据执行结果进行处理
        mirror_result = onetime_mir_process(team_setting, team_num)
        if mirror_result:
            cfg.rotate_team_queue()
            mir_times -= 1
            if cfg.hard_mirror and cfg.auto_hard_mirror:
                chance = cfg.hard_mirror_chance - 1
                cfg.set_value("hard_mirror_chance", chance)
                if chance == 0:
                    cfg.set_value("hard_mirror", False)

            # 更新进度条
            finish_times += 1
            mediator.mirror_signal.emit(finish_times, mir_times)
            msg = f"已完成 {finish_times} 次镜牢"
            log.info(msg)
            if finish_times == 1 and cfg.re_claim_rewards:  # 完成第一次镜牢后重新领取奖励
                to_get_reward()

    mediator.mirror_bar_kill_signal.emit()
    if cfg.re_claim_rewards and finish_times > 1:
        to_get_reward()


def script_task() -> None | int:
    start_time = time()
    # 获取（启动）游戏对游戏窗口进行设置
    init_game()
    _warn_if_game_monitor_hdr_enabled()

    if cfg.skip_enkephalin:
        log.info("设置了跳过合成脑啡肽，将不会自动合成\nSet to skip make enkephalin, it will not to do")
    if not cfg.simulator:
        if _get_game_rendering_scale() == 2:
            log.warning("当前游戏渲染比例为低, 可能会导致识别错误, 建议设置为中或更高")
        if cfg.set_win_size == 720:
            log.warning("当前游戏分辨率为1280*720, 可能会导致识别错误或卡死, 建议设置为更高分辨率")

    path_manager.initialize_paths()
    auto.clear_img_cache()
    log.debug(f"初始化图片路径: {path_manager.pic_path}")
    retry_monitor.start()

    if cfg.resonate_with_Ahab:
        Resonate_with_Ahab()

    # 如果是战斗中，先处理战斗
    get_reward = None
    if auto.click_element("battle/turn_assets.png", take_screenshot=True):
        get_reward = battle.fight()

    task_list = build_script_task_plan(get_reward=get_reward)

    for task in task_list:
        task()

    if cfg.set_reduce_miscontact and not cfg.simulator:
        # 任务已结束，这里只恢复游戏窗口样式，避免把前台重新切回游戏。
        screen.reset_win(activate=False)

    log.info("脚本任务已经完成")
    QT_TRANSLATE_NOOP("WindowsToast", "AALC 运行结束")
    QT_TRANSLATE_NOOP("WindowsToast", "所有任务已完成")
    dt_start = datetime.fromtimestamp(start_time)
    dt_end = datetime.fromtimestamp(time())
    duration = dt_end - dt_start
    secends = duration.total_seconds()
    minutes, seconds = divmod(secends, 60)
    hours, minutes = divmod(minutes, 60)
    run_time = f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"
    send_toast(
        "AALC 运行结束",
        ["所有任务已完成", run_time],
        template=TemplateToast.NormalTemplate,
    )
    if cfg.resonate_with_Ahab:
        Resonate_with_Ahab()

    should_exit_aalc = False
    if IS_WINDOWS or IS_LINUX:
        # 收尾动作可能主动关闭游戏或模拟器。先停止截图监控，避免设备消失
        # 被误判为断链并触发自动恢复，重新拉起刚关闭的模拟器。
        retry_monitor.stop()
        actions, power_action = get_after_completion_config()
        try:
            should_exit_aalc = execute_after_completion(actions, power_action)
        except Exception:
            log.exception("脚本结束后的操作失败")

    if cfg.simulator:
        if cfg.simulator_type == 0 and IS_WINDOWS:
            from module.automation.input_handlers.simulator.mumu_control import (
                MumuControl,
            )

            MumuControl.clean_connect()

    if should_exit_aalc:
        return 0


def _inject_async_exception(thread_id: int | None, exc_type: type[BaseException]) -> bool:
    """向仍在运行的目标 Python 线程注入异步异常，促使阻塞逻辑安全展开退出。"""
    if not thread_id:
        return False
    res = ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread_id),
        ctypes.py_object(exc_type),
    )
    if res == 0:
        return False
    if res > 1:
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread_id), ctypes.c_void_p(0))
        log.error(f"向线程 {thread_id} 注入急停异常返回异常计数: {res}")
        return False
    return True


class my_script_task(QThread):
    def __init__(self):
        # 初始化，构造函数
        super().__init__()
        self.mutex = QMutex()
        self.exception = None
        self._state_lock = threading.Lock()
        self._py_tid: int | None = None
        self._allow_async_interrupt = False
        self._stop_requested = False

    def run(self):
        self.mutex.lock()
        self.exception = None
        try:
            with self._state_lock:
                if self._stop_requested:
                    self.exception = userStopError("用户手动急停")
                    log.info("脚本启动前已收到急停请求，已安全退出")
                    return
                auto.clear_stop()
                battle.running = True
                self._py_tid = threading.get_ident()
                self._allow_async_interrupt = True

            self._run()
        except ScriptStopInterrupt as e:
            self.exception = userStopError(str(e))
            log.info("脚本已响应急停并安全退出")
        except (
            ConnectionError,
            userStopError,
            unableToFindTeamError,
            unexpectNumError,
            cannotOperateGameError,
            netWorkUnstableError,
            backMainWinError,
            withOutGameWinError,
            notWaitError,
            withOutPicError,
            withOutAdminError,
        ) as e:
            self.exception = e
        except Exception as e:
            if self._stop_requested or auto.is_stop_requested():
                self.exception = userStopError("用户手动急停")
                log.info("脚本已响应急停并安全退出")
            else:
                self.exception = e
                log.exception("脚本线程执行失败")
        except BaseException as e:
            if self._stop_requested or auto.is_stop_requested():
                self.exception = userStopError("用户手动急停")
                log.info("脚本已响应急停并安全退出")
            else:
                self.exception = e
                log.exception("脚本线程异常中断")
        finally:
            with self._state_lock:
                self._allow_async_interrupt = False
                self._py_tid = None
            retry_monitor.stop()
            auto.clear_stop()
            self.mutex.unlock()

    def nudge_stop(self) -> bool:
        """向仍在退出途中的脚本线程补发异步急停中断，绝不强杀线程。"""
        with self._state_lock:
            if not self._allow_async_interrupt or self._py_tid is None:
                return False
            tid = self._py_tid
        return _inject_async_exception(tid, ScriptStopInterrupt)

    def request_stop(self) -> None:
        """以协作标志 + 异步异常安全停止脚本线程，彻底避免强杀导致的 RLock 死锁。"""
        with self._state_lock:
            self._stop_requested = True
            battle.running = False
            auto.request_stop()
        retry_monitor.stop(wait=False)
        self.nudge_stop()

    def terminate(self):
        """覆盖 QThread.terminate：改用安全急停替代危险的线程强杀。"""
        self.request_stop()

    def _run(self):
        keep_awake_enabled = bool(cfg.get_value("experimental_keep_screen_awake", False))
        try:
            if keep_awake_enabled:
                apply_power_keep_awake(True)
            ret = script_task()
            if ret == 0:
                mediator.kill_signal.emit()
        finally:
            with self._state_lock:
                self._allow_async_interrupt = False
            if keep_awake_enabled:
                if not (self._stop_requested or auto.is_stop_requested()):
                    # 先切回 AALC 再释放线程级防息屏，避免游戏仍持有前台时继续阻止息屏。
                    mediator.request_focus.emit()
                    self.msleep(800)  # 覆盖 WinRT toast 异步归还焦点（延迟约 600ms），再释放防息屏
                apply_power_keep_awake(False)
            auto.clear_img_cache()
